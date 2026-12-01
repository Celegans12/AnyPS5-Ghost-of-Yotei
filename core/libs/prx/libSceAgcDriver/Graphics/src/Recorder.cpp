#include "prx/libSceAgcDriver/Execution/include/AsyncLog.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileWindows.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GpuTimingUnion.hpp"
#include "prx/libSceAgcDriver/Execution/include/CaptureTrace.hpp"
#include "prx/libSceAgcDriver/Execution/include/Mutex.hpp"
#include "prx/libc/include/HostThreadLocal.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libkernel/Time/include/SleepWake.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Resources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ParallelCompare.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DeferredDestruction.hpp"
#include "prx/libSceAgcDriver/Graphics/shaders/MeshArguments_spv.h"
#include "prx/libSceAgcDriver/Graphics/shaders/StagingDiffCopyBack_spv.h"
#include "prx/libSceAgcDriver/Graphics/shaders/SampleCounter_spv.h"
#include "prx/libSceAgcDriver/Graphics/shaders/SampleDumps_spv.h"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceOverlay.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceTimer.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4Opcodes.hpp"
#include "prx/libc/include/CpuTopology.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libSceAgcDriver/Graphics/shaders/DispatchArguments_spv.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <unordered_map>
#include "prx/libc/include/general/AtomicSharedPtr.hpp"

namespace AgcDriver::Graphics {

namespace {

std::atomic<bool> laneOwnFamily{false};

Recorder* activeRecorder = nullptr;

bool DrawProfiled() {
    static const bool profiled = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    return profiled;
}

struct ThreadWriteOrigin {
    std::uint64_t program = 0;
    std::uint32_t mask = 0;
    std::uint32_t value = 0;
    bool kernel = false;
};
thread_local ThreadWriteOrigin threadWriteOrigin;

struct WriteOriginRing {
    std::mutex mutex;
    std::array<Recorder::WriteOrigin, 16384> entries{};
};

WriteOriginRing& writeOrigins() {
    static auto* ring = new WriteOriginRing();
    return *ring;
}

// APS5_TRACE_LABEL_CLOBBER (Recorder::NoteRecentLabel): the latest label dwords by address, oldest first in `order`
// for eviction, and the ring of writes noted over one of them.
struct RecentLabel {
    std::uint32_t value = 0;
    std::uint32_t queue = 0;
    std::uint64_t serial = 0;
    std::chrono::steady_clock::time_point at{};
};
struct LabelClobberState {
    std::mutex mutex;
    std::map<std::uint64_t, RecentLabel> labels;
    std::deque<std::pair<std::uint64_t, std::uint64_t>> order;
    std::uint64_t serial = 0;
    std::array<Recorder::LabelClobber, 1024> clobbers{};
    std::size_t next = 0;
    std::uint64_t skipped = 0;
};
// A write notes the most recently stored labels under it, up to this many; the rest count as skipped.
constexpr std::size_t ClobbersPerWrite = 8;

LabelClobberState& labelClobbers() {
    static auto* state = new LabelClobberState();
    return *state;
}

void noteWriteOrigin(std::uint64_t note, std::uint64_t begin, std::uint64_t end) {
    if (!DrawProfiled()) return;
    const auto tag = GuestMemory::CurrentPacket();
    const auto& origin = threadWriteOrigin;
    auto& ring = writeOrigins();
    std::lock_guard lock(ring.mutex);
    ring.entries[note % ring.entries.size()] = {note, begin, end, origin.program, tag.opcode, tag.queue, origin.mask, origin.value, origin.kernel};
}

std::uint64_t syncCounts[5] = {};
// Fence wait time by sync source (APS5_PROFILE_DRAW), and the source CountSync announced for the
// Sync/SyncThrough that follows it on this thread.
double syncWaitedMs[5] = {};
thread_local int announcedSource = 4;
// The call site CountSync named for that sync (nullptr: none; the sync's own return address is
// taken then), and the fence-wait table per (source, site) it feeds (APS5_PROFILE_DRAW, under the
// GpuMutex like finish()): which caller's syncs wait, when the source alone does not say (source
// 0 is every WaitIdle and drain). `activeSyncSite` is the entry of the sync in progress on this
// thread (an index: a nested sync from a completion replaces and restores it), so finish() charges
// each batch's wait to it.
thread_local const void* announcedSite = nullptr;
struct SyncSiteWaits {
    int source;
    const void* site;
    std::uint64_t syncs;
    std::uint64_t batches;
    double waitedMs;
};
std::vector<SyncSiteWaits> syncSites;
constexpr std::size_t NoSyncSite = static_cast<std::size_t>(-1);
constexpr std::size_t SyncSiteLimit = 48;
thread_local std::size_t activeSyncSite = NoSyncSite;

bool SyncSitesProfiled() {
    // APS5_NO_SYNC_SITES=1 leaves only the per-source and per-thread counts.
    static const bool profiled = std::getenv("APS5_PROFILE_DRAW") != nullptr && std::getenv("APS5_NO_SYNC_SITES") == nullptr;
    return profiled;
}

// Begins a sync's attribution: returns the previous active entry for the caller to restore, after
// counting the sync under (source, site). Beyond the table's limit every further site shares the
// last entry (a nullptr site), so the table stays small.
std::size_t BeginSyncSite(int source, const void* site) {
    const auto previous = activeSyncSite;
    if (!SyncSitesProfiled()) return previous;
    auto it = std::find_if(syncSites.begin(), syncSites.end(), [&](const SyncSiteWaits& entry) { return entry.source == source && entry.site == site; });
    if (it == syncSites.end()) {
        if (syncSites.size() >= SyncSiteLimit) {
            it = std::find_if(syncSites.begin(), syncSites.end(), [&](const SyncSiteWaits& entry) { return entry.source == source && entry.site == nullptr; });
            if (it == syncSites.end()) it = syncSites.insert(syncSites.end(), SyncSiteWaits{source, nullptr, 0, 0, 0});
        } else {
            it = syncSites.insert(syncSites.end(), SyncSiteWaits{source, site, 0, 0, 0});
        }
    }
    ++it->syncs;
    activeSyncSite = static_cast<std::size_t>(it - syncSites.begin());
    return previous;
}

void CountSiteWait(double ms) {
    if (activeSyncSite == NoSyncSite || activeSyncSite >= syncSites.size()) return;
    auto& entry = syncSites[activeSyncSite];
    ++entry.batches;
    entry.waitedMs += ms;
}

// The sites by wait, longest first, as "source@+offset syncs/batches/wait" (offsets symbolize with
// nm against the driver's image like the [guestmem] callers; +0x0 is the overflow entry).
std::string SyncSiteReport() {
    static const char* const names[5] = {"idle", "pending-write", "recorded-store", "address-based", "other"};
    std::vector<const SyncSiteWaits*> order;
    for (const auto& entry : syncSites) order.push_back(&entry);
    std::sort(order.begin(), order.end(), [](const SyncSiteWaits* a, const SyncSiteWaits* b) { return a->waitedMs > b->waitedMs; });
    std::string report;
    for (std::size_t i = 0; i < order.size() && i < 8; ++i) {
        char text[96];
        std::snprintf(text, sizeof(text), " %s@+0x%llx %llu/%llu/%.1fs", names[order[i]->source], order[i]->site != nullptr ? GuestMemory::CodeOffset(order[i]->site) : 0ull, static_cast<unsigned long long>(order[i]->syncs), static_cast<unsigned long long>(order[i]->batches), order[i]->waitedMs / 1000);
        report += text;
    }
    return report;
}
// Fence waits by thread and source (APS5_PROFILE_DRAW), keyed by the thread's GpuMutex queue tag:
// a sync waits for the GPU under the mutex, so which worker's syncs (and which kind) hold it against
// queue 0 has to be visible. Its own mutex: the table is read while the report line is printed.
struct ThreadSyncs {
    std::uint32_t tag;
    std::array<std::uint64_t, 5> counts;
    std::array<double, 5> waitedMs;
};
std::vector<ThreadSyncs> threadSyncs;
AgcDriver::Mutex threadSyncsMutex;

// This thread's fence and timeline waits in total (Recorder::ThreadWaitedMs): a caller times a span
// of its own work and reads the difference to learn how much of it was waiting for the GPU.
thread_local double threadWaitedMs = 0;

void CountThreadSync(int source, double ms) {
    threadWaitedMs += ms;
    const auto tag = GuestMemory::GpuLockThreadTag();
    std::lock_guard lock(threadSyncsMutex);
    auto it = std::find_if(threadSyncs.begin(), threadSyncs.end(), [&](const ThreadSyncs& thread) { return thread.tag == tag; });
    if (it == threadSyncs.end()) it = threadSyncs.insert(threadSyncs.end(), ThreadSyncs{tag, {}, {}});
    ++it->counts[source];
    it->waitedMs[source] += ms;
}

std::string ThreadSyncReport() {
    static const char* const names[5] = {"idle", "pending-write", "recorded-store", "address-based", "other"};
    std::string report;
    std::lock_guard lock(threadSyncsMutex);
    for (const auto& thread : threadSyncs) {
        char text[64];
        if (thread.tag == 0xffffffffu) std::snprintf(text, sizeof(text), " untagged:");
        else std::snprintf(text, sizeof(text), " queue 0x%x:", thread.tag);
        report += text;
        for (int source = 0; source < 5; ++source) {
            if (thread.counts[source] == 0) continue;
            std::snprintf(text, sizeof(text), " %s %llu/%.1fs", names[source], static_cast<unsigned long long>(thread.counts[source]), thread.waitedMs[source] / 1000);
            report += text;
        }
    }
    return report;
}
// Unlocked timeline waits (WaitSerial): count and time, for the [recorder] line.
std::atomic<std::uint64_t> unlockedWaits{0}, unlockedWaitedUs{0};
// vkQueueSubmit calls and their time (APS5_PROFILE_DRAW; Submit runs under the GpuMutex).
std::uint64_t submitCount = 0;
double submitUs = 0, submitMaxUs = 0;
// Threads inside a timeline wait with the GpuMutex released (WaitSerial, syncThroughUnlocked): a
// recorder's teardown, after its Sync() made every wait satisfiable, waits until they left the
// semaphore before destroying it. Counted per recorder id (a small fixed array; the waiter cannot
// touch a recorder that may be dying, so it is keyed by the id it copied out), so a replaced
// device's old recorder does not spin on the new device's in-flight waits.
constexpr std::size_t WaiterSlots = 16;
std::atomic<int> unlockedWaiters[WaiterSlots]{};
std::atomic<int>& WaitersOf(std::uint64_t id) { return unlockedWaiters[id % WaiterSlots]; }
// Recorders alive, by id (own mutex, taken under the GpuMutex or with nothing held): a thread that
// released the GpuMutex around a wait learns whether its recorder still exists before touching it.
AgcDriver::Mutex liveRecordersMutex;
std::vector<std::uint64_t> liveRecorders;
std::atomic<std::uint64_t> nextRecorderId{1};
std::atomic<std::uint64_t> samplesPassed{0};
constexpr std::uint32_t SampleFoldCapacity = 64;
constexpr std::uint32_t SampleCounterPushBytes = 24;
constexpr std::uint32_t SegmentSlots = 128;
constexpr std::uint32_t SegmentFoldCapacity = 1024;
constexpr std::uint32_t DumpFoldCapacity = 1024;
constexpr std::uint32_t SampleDumpBytes = 15 * 16 + 8;
constexpr VkDeviceSize DumpListOffset = 16 + 8 * SegmentFoldCapacity;
constexpr std::uint32_t SampleDumpPushBytes = 40;
std::atomic<std::uint64_t> dumpsQueued{0}, dumpsQueuedInPass{0}, dumpsAtOnce{0}, segmentsClosed{0}, dumpFolds{0};

struct SamplePoolCache {
    VkDevice device;
    PFN_vkDestroyQueryPool destroy;
    AgcDriver::Mutex mutex;
    std::vector<VkQueryPool> free;
    bool closed = false;
    void put(VkQueryPool pool) {
        {
            std::lock_guard lock(mutex);
            if (!closed && free.size() < 256) {
                free.push_back(pool);
                return;
            }
        }
        destroy(device, pool, nullptr);
    }
    VkQueryPool take() {
        std::lock_guard lock(mutex);
        if (free.empty()) return VK_NULL_HANDLE;
        const auto pool = free.back();
        free.pop_back();
        return pool;
    }
    void close() {
        std::lock_guard lock(mutex);
        closed = true;
        for (const auto pool : free) destroy(device, pool, nullptr);
        free.clear();
    }
};

struct SamplePool {
    SamplePool(std::shared_ptr<SamplePoolCache> cache, VkQueryPool pool) : cache(std::move(cache)), pool(pool) {}
    SamplePool(const SamplePool&) = delete;
    SamplePool& operator=(const SamplePool&) = delete;
    ~SamplePool() { cache->put(pool); }
    std::shared_ptr<SamplePoolCache> cache;
    VkQueryPool pool;
};

bool RecorderAlive(std::uint64_t id) {
    std::lock_guard lock(liveRecordersMutex);
    return std::find(liveRecorders.begin(), liveRecorders.end(), id) != liveRecorders.end();
}

// Completion actions in progress on this thread (finish()): a pending-write sync the flush hook
// makes from inside one (a copied buffer's write-back store) is skipped, see SyncThrough.
thread_local int completionDepth = 0;
// This thread's hook syncs that waited for an unsignaled target (Recorder::ThreadHookWaits).
thread_local std::uint64_t hookRealWaits = 0;

}

bool Recorder::InCompletion() {
    return completionDepth != 0;
}

namespace {

// APS5_NO_HOOK_COMPLETION_GUARD=1: the flush hook records the accessing worker's queued labels
// even from inside a completion action, as before (see FlushForAccess).
bool HookCompletionGuard() {
    static const bool guard = std::getenv("APS5_NO_HOOK_COMPLETION_GUARD") == nullptr;
    return guard;
}

// APS5_COMPLETION_STORE_SYNC=1: a store made by a completion action waits for later batches that
// note its range, as before (the wait runs under whichever hold reaped the batch).
bool CompletionStoreSyncs() {
    static const bool enabled = std::getenv("APS5_COMPLETION_STORE_SYNC") != nullptr;
    return enabled;
}

// APS5_HOOK_LOCKED_WAIT=1: the flush hook's pending-write wait stays under the GpuMutex as before.
bool HookLockedWait() {
    static const bool locked = std::getenv("APS5_HOOK_LOCKED_WAIT") != nullptr;
    return locked;
}

// APS5_HOOK_FULL_SYNC=1: the flush hook's recorded-store wait is a full Sync() under the GpuMutex
// (every batch in flight) as before, instead of SyncThrough's targeted, unlocked wait (H1).
bool HookFullSync() {
    static const bool hookFullSync = std::getenv("APS5_HOOK_FULL_SYNC") != nullptr;
    return hookFullSync;
}

// APS5_HOOK_FLUSH_CPU_BLOCKS=0: an access whose every 64 KiB block the CPU wrote since the
// overlapping pending images' generations flushes them as before, instead of the C4 skip (H2:
// StorageTexture::AccessKeptByCpu).
bool HookFlushCpuBlocks() {
    static const bool hookFlushCpuBlocks = [] {
        const char* text = std::getenv("APS5_HOOK_FLUSH_CPU_BLOCKS");
        return text != nullptr && text[0] == '0';
    }();
    return hookFlushCpuBlocks;
}

// What the holds spend on the recorder (APS5_PROFILE_DRAW, all under the GpuMutex, printed at the
// end of the [recorder] line): completions and their time (of which releasing the kept objects),
// pending-write syncs from inside completions (skipped, or waited with the kill switch), reaps and
// the batches they retired, and the flush hook's unlocked waits (with those that found the
// recorder torn down when they retook the mutex, and those that had to wait locked).
struct HoldCounters {
    std::uint64_t completions = 0;
    double completionMs = 0;
    double keptReleaseMs = 0;
    std::uint64_t completionSyncsSkipped = 0;
    std::uint64_t completionSyncsWaited = 0;
    double completionSyncWaitMs = 0;
    std::uint64_t reaps = 0;
    std::uint64_t reapsWithWork = 0;
    std::uint64_t reapBatches = 0;
    double reapMs = 0;
    std::uint64_t hookUnlockedWaits = 0;
    // The GPU wait alone (timeline wait with the mutex released) and, separately, the relock's
    // own wait for the GpuMutex (also counted by the [lock] line under 'hook'), so the two
    // remaining costs, GPU latency and hold contention, stay apart.
    double hookUnlockedWaitMs = 0;
    double hookRelockMs = 0;
    // The same by sync source (1 pending write, 2 recorded store).
    std::array<std::uint64_t, 5> hookUnlockedWaitsBySource{};
    std::array<double, 5> hookUnlockedWaitMsBySource{};
    std::uint64_t hookUnlockedTornDown = 0;
    // Genuine nested hooks (depth >= 2 outside a completion action) that had to wait locked.
    std::uint64_t hookLockedWaits = 0;
};
HoldCounters holdCounters;

// Deferred release of a finished batch's kept objects (and its completion actions, whose captures
// hold some of the same objects): finish() moves them to this list of the finishing thread instead
// of destroying them under the mutex, and the GpuMutex unlock hook (ReleaseDeferredKeeps, set by
// the constructor) hands the list to the release thread once the thread gave up its outermost
// hold. Destroying a ShaderResources with its buffers, descriptor set, textures and pipelines cost
// ~1.5 ms per reap with work, inside whichever hold reaped ('kept objects released', 15.9 s per
// 200 s run), and most reaps are queue 0's own (ReapRecorded before its dispatches), so a release
// on the unlocking thread would still be the frame's time. The destructors touch only their own
// caches' mutexes and the device, never the recorder or GpuMutex, so they need no hold and no
// particular thread (every Vulkan object is externally synchronized per object, and its cache's
// mutex covers its pool); they need the device alive, which ~Recorder guarantees by draining its
// own thread's list, stopping and joining the release thread (it drains the queue before it
// leaves) and waiting for every release still in progress on another thread (`deferredPending`:
// counted up under the mutex, down after each batch's objects are gone) before the device goes.
// The queue is bounded (APS5_RELEASE_QUEUE_MAX batches, default 256): a thread whose hand-off
// would exceed it destroys its batches itself, as it did before the release thread, so memory
// cannot grow behind a release thread that falls behind.
// APS5_RELEASE_UNDER_LOCK=1 destroys them in finish() as before; APS5_RELEASE_ON_UNLOCK=1 destroys
// them on the unlocking thread (no release thread).
struct DeferredBatch {
    std::vector<std::shared_ptr<void>> kept;
    std::vector<std::function<void()>> completions;
};
struct DeferredBatchesTag {};
auto& DeferredBatches() { return HostThreadLocal<std::vector<DeferredBatch>, DeferredBatchesTag>(); }
struct DeferredBytesTag {};
auto& DeferredBytes() { return HostThreadLocal<std::size_t, DeferredBytesTag>(); }
std::vector<DeferredBatch> TakeDeferred() {
    auto taken = std::move(DeferredBatches());
    DeferredBatches().clear();
    DeferredBytes() = 0;
    return taken;
}
std::atomic<std::uint64_t> deferredPending{0};
std::atomic<std::uint64_t> threadReleases{0}, threadObjects{0}, threadReleaseUs{0};
std::atomic<std::uint64_t> inlineReleases{0}, inlineObjects{0}, inlineReleaseUs{0}, inlineOverBound{0};
std::atomic<std::uint64_t> releaseQueueMax{0};

bool ReleaseUnderLock() {
    static const bool locked = std::getenv("APS5_RELEASE_UNDER_LOCK") != nullptr;
    return locked;
}

bool ReleaseOnUnlock() {
    static const bool onUnlock = std::getenv("APS5_RELEASE_ON_UNLOCK") != nullptr;
    return onUnlock;
}

std::size_t ReleaseQueueBound() {
    static const std::size_t bound = [] {
        const char* value = std::getenv("APS5_RELEASE_QUEUE_MAX");
        const auto parsed = value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull;
        return parsed != 0 ? static_cast<std::size_t>(parsed) : std::size_t{256};
    }();
    return bound;
}

// Destroys deferred batches, on the release thread (`onThread`) or on the thread that deferred
// them, and counts each batch off `deferredPending` only once its objects are gone: ~Recorder
// waits for that count.
void DestroyDeferred(std::vector<DeferredBatch> releasing, bool onThread) {
    if (releasing.empty()) return;
    const bool profile = DrawProfiled();
    const auto start = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto count = releasing.size();
    std::uint64_t objects = 0;
    for (auto& batch : releasing) {
        objects += batch.kept.size();
        // The completions first (their captures hold some of the objects), then the objects.
        batch.completions.clear();
        batch.kept.clear();
        deferredPending.fetch_sub(1, std::memory_order_acq_rel);
    }
    releasing.clear();
    if (profile) {
        const auto us = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
        (onThread ? threadReleases : inlineReleases).fetch_add(count, std::memory_order_relaxed);
        (onThread ? threadObjects : inlineObjects).fetch_add(objects, std::memory_order_relaxed);
        (onThread ? threadReleaseUs : inlineReleaseUs).fetch_add(us, std::memory_order_relaxed);
    }
}

// The release thread's queue: one for the process. The thread is started at the first hand-off and
// stopped and joined by ~Recorder (JoinReleaseThread), after which the next hand-off starts it
// again (a device replacement makes a new recorder). The queue object is leaked so that a static
// destructor never races the thread: at process exit the thread is idle on its condition variable
// (every ~Recorder joined it) or, when no ~Recorder ran, mid-release like any worker thread. Nothing
// is done under `mutex` but the hand-off and the take; `joinMutex` serializes joiners and orders
// before `mutex`; neither is ever taken by a kept object's destructor.
struct ReleaseQueue {
    std::mutex mutex;
    std::condition_variable wake;
    std::vector<DeferredBatch> items;
    std::thread thread;
    bool started = false;
    // Set by a joiner under `mutex` until the thread was joined: the thread leaves once the queue
    // is empty, and hand-offs meanwhile destroy inline (nothing may be queued without a taker).
    bool stop = false;
    AgcDriver::Mutex joinMutex;
};

ReleaseQueue& ReleaseThreadQueue() {
    static ReleaseQueue* const queue = new ReleaseQueue;
    return *queue;
}

void ReleaseThreadMain() {
    CpuTopology::PinHelperThread("release thread");
    auto& queue = ReleaseThreadQueue();
    std::unique_lock lock(queue.mutex);
    for (;;) {
        queue.wake.wait(lock, [&] { return !queue.items.empty() || queue.stop; });
        if (queue.items.empty()) return;
        auto items = std::move(queue.items);
        queue.items.clear();
        lock.unlock();
        DestroyDeferred(std::move(items), true);
        lock.lock();
    }
}

// Stops the release thread once it emptied the queue and joins it (~Recorder, before its device
// goes). Hand-offs made while the thread stops destroy inline, so nothing can sit in the queue
// without a taker; a later hand-off starts the thread again.
void JoinReleaseThread() {
    auto& queue = ReleaseThreadQueue();
    std::lock_guard joining(queue.joinMutex);
    std::thread worker;
    {
        std::lock_guard lock(queue.mutex);
        if (!queue.started) return;
        queue.stop = true;
        worker = std::move(queue.thread);
    }
    queue.wake.notify_all();
    worker.join();
    std::lock_guard lock(queue.mutex);
    queue.started = false;
    queue.stop = false;
}

// The unlock hook: hands what this thread deferred to the release thread, or destroys it here
// (APS5_RELEASE_ON_UNLOCK=1, the queue is full or stopping, or the hand-off cannot be made).
void ReleaseDeferredKeeps() {
    if (DeferredBatches().empty()) return;
    // Taken off the thread's list first: a destructor that took and released the mutex (none is
    // known to) would re-enter here and must find nothing.
    auto releasing = TakeDeferred();
    if (ReleaseOnUnlock()) {
        DestroyDeferred(std::move(releasing), false);
        return;
    }
    auto& queue = ReleaseThreadQueue();
    const bool profile = DrawProfiled();
    bool handedOff = false;
    bool overBound = false;
    try {
        std::lock_guard lock(queue.mutex);
        if (queue.items.size() + releasing.size() > ReleaseQueueBound()) {
            overBound = true;
        } else if (!queue.stop) {
            // The thread before the items: items queued with no thread to take them would keep
            // `deferredPending` up and ~Recorder waiting forever.
            if (!queue.started) {
                queue.thread = std::thread(&ReleaseThreadMain);
                queue.started = true;
            }
            // The allocation before any move: a failure here leaves `releasing` intact for the
            // fallback below, and the moves cannot throw.
            queue.items.reserve(queue.items.size() + releasing.size());
            for (auto& batch : releasing) queue.items.push_back(std::move(batch));
            handedOff = true;
            if (profile) {
                const auto queued = static_cast<std::uint64_t>(queue.items.size());
                auto seen = releaseQueueMax.load(std::memory_order_relaxed);
                while (queued > seen && !releaseQueueMax.compare_exchange_weak(seen, queued, std::memory_order_relaxed)) {
                }
            }
        }
    } catch (...) {
    }
    if (!handedOff) {
        if (profile && overBound) inlineOverBound.fetch_add(releasing.size(), std::memory_order_relaxed);
        DestroyDeferred(std::move(releasing), false);
        return;
    }
    queue.wake.notify_one();
}
// Lock-free state of the active recorder's open batch, read by the queue workers between packets
// and inside WAIT_REG_MEM polls (see the static readers in Recorder.hpp). Written under the mutex.
constexpr std::int64_t NoPendingLabel = std::numeric_limits<std::int64_t>::min();
constexpr BarrierMask PassEndBarrier{VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
constexpr BarrierMask LabelLeadingBarrier{VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
std::atomic<std::int64_t> pendingLabelSince{NoPendingLabel};
std::atomic<std::uint64_t> writeGeneration{0};
std::atomic<std::uint64_t> publishGeneration{0};
std::atomic<std::uint64_t> completionLabels{0};
std::atomic<std::uint64_t> completionStores{0};
std::atomic<std::uint64_t> writeBackCompletions{0};
std::atomic<std::uint64_t> completionStoresSkipped{0};
std::atomic<std::uint64_t> completionStoresRun{0};
// Write-backs noted over a tracked label dword (NoteWrittenBack): a CPU store over a GPU label.
std::atomic<std::uint64_t> writeBacksOverLabels{0};
// Completion labels that entered the pending count at a write-back (see NoteWrittenBack).
std::atomic<std::uint64_t> completionLabelsCountedLate{0};
std::atomic<std::uint64_t> workSinceSubmit{0};

// APS5_COUNT_ALL_COMPLETION_LABELS=1: a completion label also stored on the GPU counts as pending
// from its registration, as before (see Recorder::AfterCompletions).
bool CountAllCompletionLabels() {
    static const bool all = std::getenv("APS5_COUNT_ALL_COMPLETION_LABELS") != nullptr;
    return all;
}

// APS5_NO_PROC_TABLE=1: the recorder resolves its Vulkan entry points per call, as before.
bool ProcTable() {
    static const bool table = std::getenv("APS5_NO_PROC_TABLE") == nullptr;
    return table;
}
// The pending-label table's own mutex: every mutation of a recorder's `labels` holds it (under the
// GPU mutex), so a WAIT_REG_MEM looks a label up with this small lock alone (Recorder::LookupLabel)
// instead of queueing behind a dispatch. `labelTableOwner` is the active recorder while it lives,
// set and cleared under this mutex, so a lookup never touches a table being destroyed. Nothing
// under this mutex takes the GPU mutex (no lock-order cycle).
AgcDriver::Mutex labelTableMutex;
Recorder* labelTableOwner = nullptr;
// The ranges of the calling worker's queued labels (NoteQueuedLabel, cleared by
// ForgetQueuedLabels): the flush hook, on the same thread, has them recorded before an access that
// overlaps one, through the function the driver installed.
struct QueuedLabelRangesTag {};
auto& QueuedLabelRanges() { return HostThreadLocal<std::vector<std::pair<std::uint64_t, std::uint64_t>>, QueuedLabelRangesTag>(); }
std::atomic<void (*)()> queuedLabelRecorder{nullptr};
// The dwords (with their stamps) this thread noted since its last CloseLabelGroup (see Recorder::CloseLabelGroup).
struct LabelGroupDwordsTag {};
auto& LabelGroupDwords() { return HostThreadLocal<std::vector<std::pair<std::uint64_t, std::uint64_t>>, LabelGroupDwordsTag>(); }
// Late-rule counters (Recorder::LateCounts), per thread: lookups run on the waiting worker.
thread_local Recorder::LateStatistics lateCounts{};

// APS5_LABEL_TRUST_LATE=1 trusts entries with stamp <= afterStamp under the late rule; off by
// default until the frame-rate collapse it produced at the video stage (lt_on: 119 -> 25 presents
// per 10 s with 0 late-trusted waits) is understood.
bool LateTrustEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_LABEL_TRUST_LATE");
        return value != nullptr && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}
// Store-run and queued-label counters (Recorder::StoreCounts), relaxed: they are only reported.
std::atomic<std::uint64_t> storeCount{0}, storeRuns{0}, storesJoined{0}, storesReplaced{0}, storeWawBarriers{0}, storeJoinsRefused{0};
std::atomic<std::uint64_t> keyStoreCount{0}, keyStoreRuns{0}, keyStoreRunsForWriter{0}, keyStoresJoined{0};

// Debug aid: APS5_DCC_KEYS_EACH=1 records every DCC key store at once (see Recorder::QueueKeyStore).
bool KeyStoresEach() {
    static const bool each = std::getenv("APS5_DCC_KEYS_EACH") != nullptr;
    return each;
}
std::atomic<std::uint64_t> queuedLabelsNoted{0}, queuedLabelsOverRecorded{0}, queuedLabelHits{0}, queuedLabelHookRecords{0}, queuedLabelHookInCompletion{0};
// Read-tracking counters (Recorder::ReadCounts), relaxed: they are only reported.
constexpr std::size_t ReadKinds = static_cast<std::size_t>(Recorder::ReadKind::Count);
std::atomic<std::uint64_t> readsNoted{0}, readQueries{0}, readStaleIgnored{0};
std::atomic<std::uint64_t> readHits[ReadKinds]{};

bool ReadTrackingEnabled() {
    // APS5_COPY_READ_TRACKING=0: no in-place reads are noted; the copy HLE's CPU path then requires
    // an idle recorder (VulkanDevice::CopyBuffer), never less.
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_COPY_READ_TRACKING");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool LabelRunsEnabled() {
    // Debug aid: APS5_NO_LABEL_RUNS=1 records every store between a barrier pair of its own
    // (APS5_NO_LABEL_BATCHING=1 turns off every label-batching change of Driver.cpp too).
    static const bool enabled = std::getenv("APS5_NO_LABEL_RUNS") == nullptr && std::getenv("APS5_NO_LABEL_BATCHING") == nullptr;
    return enabled;
}

// One store run per batch, recorded at Submit (see Recorder::RecordStore). Debug aid:
// APS5_LABEL_RUNS_INLINE=1 records the stores at once and closes the run at the next command.
bool LabelRunsPerBatch() {
    static const bool perBatch = LabelRunsEnabled() && std::getenv("APS5_LABEL_RUNS_INLINE") == nullptr;
    return perBatch;
}
std::atomic<std::uint64_t> storeRunsAtSubmit{0}, storeRunsForced{0};

// APS5_NO_JOIN_WAW_CHECK=1: a contiguous store joins the pending one without the check against
// the run's recorded stores, as before (see RecordStore).
bool JoinWawCheck() {
    static const bool check = std::getenv("APS5_NO_JOIN_WAW_CHECK") == nullptr;
    return check;
}

// APS5_NO_SEPARATE_QUEUED_LABELS=1: a queued label enters the recorded table and replaces a
// recorded entry of its dword, as before (see NoteQueuedLabel).
bool SeparateQueuedLabels() {
    static const bool separate = std::getenv("APS5_NO_SEPARATE_QUEUED_LABELS") == nullptr;
    return separate;
}

bool QueuedLabelOverlaps(std::uint64_t address, std::size_t bytes) {
    const auto end = address + bytes;
    for (const auto& [begin, finish] : QueuedLabelRanges()) {
        if (address < finish && begin < end) return true;
    }
    return false;
}
// Flush hook statistics: calls, calls whose snapshot check overlapped (the GpuMutex was taken),
// targeted syncs and the batches they left in flight.
std::atomic<std::uint64_t> hookCalls{0}, hookLocks{0}, targetedSyncs{0}, batchesLeftInFlight{0};
// Snapshot maintenance (under the GpuMutex): notes whose range the snapshot already covered (no
// rebuild), rebuilds, and the time the rebuilds took (APS5_PROFILE_DRAW), so their cost is visible.
std::uint64_t snapshotCovered = 0, snapshotRebuilds = 0;
double snapshotRebuildMs = 0;

using WriteRanges = Recorder::WriteRanges;
// The sorted, merged union of the guest ranges every unfinished batch will write. Rebuilt under
// GuestMemory::GpuMutex (the only writer) and read by the flush hook without it: the lock is the
// graphics worker's main stall, so a no-overlap access must not wait for another queue's device
// work. A range leaves the snapshot only after its batch's completions (CPU write-backs) ran, so a
// reader that sees no overlap either precedes the note (the queues are unordered then, as on the
// GPU) or follows the write-back.
AtomicSharedPtr<const WriteRanges> pendingWrites;

bool HookSnapshotEnabled() {
    // Debug aid: APS5_NO_HOOK_SNAPSHOT=1 takes the GpuMutex on every access as before.
    static const bool enabled = std::getenv("APS5_NO_HOOK_SNAPSHOT") == nullptr;
    return enabled;
}

bool SnapshotOverlaps(const WriteRanges* snapshot, std::uint64_t address, std::size_t bytes) {
    if (bytes == 0 || snapshot == nullptr || snapshot->empty()) return false;
    // Merged ranges are ordered by both bounds: the first one ending past the access decides.
    const auto it = std::partition_point(snapshot->begin(), snapshot->end(), [&](const auto& range) { return range.second <= address; });
    return it != snapshot->end() && it->first < address + bytes;
}

bool SnapshotOverlaps(std::uint64_t address, std::size_t bytes) {
    if (bytes == 0) return false;
    const auto snapshot = pendingWrites.load(std::memory_order_acquire);
    return SnapshotOverlaps(snapshot.get(), address, bytes);
}

// Whether one merged range of the snapshot contains [address, end) entirely.
bool SnapshotCovers(const WriteRanges* snapshot, std::uint64_t address, std::uint64_t end) {
    if (snapshot == nullptr || snapshot->empty()) return false;
    const auto it = std::partition_point(snapshot->begin(), snapshot->end(), [&](const auto& range) { return range.second <= address; });
    return it != snapshot->end() && it->first <= address && end <= it->second;
}

bool SnapshotCovers(std::uint64_t address, std::uint64_t end) {
    const auto snapshot = pendingWrites.load(std::memory_order_acquire);
    return SnapshotCovers(snapshot.get(), address, end);
}

// Attribution of the pending-write syncs the hook makes (the [hooksync] line every 10 s, under
// APS5_PROFILE_DRAW; APS5_NO_HOOKSYNC_PROFILE=1 leaves only the plain counts). Every sync is charged
// to the packet the accessing thread executes and the read site it named (or, when it named none,
// its return addresses), together with the noted range it hit, the batch that noted it and the
// time waited. A small read (up to 64 KiB) has its bytes compared before and after the wait: a
// sync whose bytes come out unchanged although its target batch had not run yet was not needed
// for that read (the noted range was larger than what the GPU wrote, or the GPU wrote the same
// values), which separates false overlaps from real producer/consumer dependencies; see
// HookSyncOutcomes for the cases that prove nothing. All state lives under the GpuMutex, which
// the hook holds.
// Debug aid: APS5_NO_SYNC_THROUGH=1 makes every pending-write sync a full Sync (SyncThrough and
// the attribution's DescribePendingWrite read the same switch).
bool SyncThroughEnabled() {
    static const bool enabled = std::getenv("APS5_NO_SYNC_THROUGH") == nullptr;
    return enabled;
}

// Six frames: whether the hook's constructor and FlushGpuWrites are inlined into the GuestMemory
// entry decides at which frame the driver caller sits, so enough are kept to see its own caller.
constexpr std::size_t HookSyncFrames = 6;

struct HookSyncKey {
    std::uint32_t queue;
    std::uint32_t opcode;
    GuestMemory::ReadSite site;
    std::array<unsigned long long, HookSyncFrames> frames;
    bool operator<(const HookSyncKey& other) const {
        return std::tie(queue, opcode, site, frames) < std::tie(other.queue, other.opcode, other.site, other.frames);
    }
};

// Whether the bytes of a small access changed over the wait, split by the state of the target
// batch: only an unchanged access whose target had not run yet (open, or in flight with its fence
// unsignaled) shows the sync was not needed; against a signaled fence the copy made before the
// wait already held the GPU's values, so unchanged proves nothing. A store (ReadSite::Store) is
// counted apart: its sync orders a CPU write after the GPU's, whatever the bytes do.
struct HookSyncOutcomes {
    std::uint64_t unchangedOpen = 0;
    std::uint64_t unchangedPending = 0;
    std::uint64_t unchangedSignaled = 0;
    std::uint64_t changed = 0;
    std::uint64_t stores = 0;
    std::uint64_t unchecked = 0;
};

struct HookSyncTotals {
    std::uint64_t count = 0;
    HookSyncOutcomes outcomes;
    std::uint64_t rangeBytes = 0;
    std::uint64_t accessBytes = 0;
    double waitedMs = 0;
};

// Size buckets for the noted ranges and the accesses: <=4K, <=64K, <=1M, <=16M, <=256M, larger.
constexpr std::size_t SizeBuckets = 6;
constexpr const char* SizeBucketNames[SizeBuckets] = {"<=4K", "<=64K", "<=1M", "<=16M", "<=256M", ">256M"};

std::size_t SizeBucket(std::uint64_t bytes) {
    if (bytes <= 4096) return 0;
    if (bytes <= 65536) return 1;
    if (bytes <= (1u << 20u)) return 2;
    if (bytes <= (16u << 20u)) return 3;
    if (bytes <= (256u << 20u)) return 4;
    return 5;
}

struct HookSyncStats {
    std::map<HookSyncKey, HookSyncTotals> byKey;
    std::uint64_t count = 0, openTargets = 0, signaledTargets = 0, batchesFinished = 0;
    HookSyncOutcomes outcomes;
    double waitedMs = 0;
    std::array<std::uint64_t, SizeBuckets> rangeBuckets{};
    std::array<std::uint64_t, SizeBuckets> accessBuckets{};
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

HookSyncStats& HookSyncs() {
    static HookSyncStats stats;
    return stats;
}

bool HookSyncProfiled() {
    static const bool profiled = std::getenv("APS5_PROFILE_DRAW") != nullptr && std::getenv("APS5_NO_HOOKSYNC_PROFILE") == nullptr;
    return profiled;
}

std::string PacketName(std::uint32_t opcode) {
    if (opcode == GuestMemory::NoPacket) return "no-packet";
    if (opcode == 0xffffu) return "flip";
    // 0xfffd is reserved for the deferred-label stores (recordDeferredLabels), once its owner
    // brackets them with SetCurrentPacket; until then they are charged to the following packet.
    if (opcode == 0xfffdu) return "deferred-labels";
    for (const auto& entry : Pm4::Opcodes) {
        if (entry.value == opcode) return std::string(entry.name);
    }
    char text[24];
    std::snprintf(text, sizeof(text), "op 0x%x", opcode);
    return text;
}

void ReportHookSyncs(HookSyncStats& stats) {
    std::vector<std::pair<const HookSyncKey*, const HookSyncTotals*>> hot;
    hot.reserve(stats.byKey.size());
    for (const auto& [key, totals] : stats.byKey) hot.emplace_back(&key, &totals);
    std::sort(hot.begin(), hot.end(), [](const auto& a, const auto& b) { return a.second->waitedMs > b.second->waitedMs; });
    std::string report;
    char text[512];
    const auto count = [](std::uint64_t value) { return static_cast<unsigned long long>(value); };
    const auto& o = stats.outcomes;
    std::snprintf(text, sizeof(text), "[hooksync] %llu pending-write syncs waited %.0f ms (10 s); read bytes after the wait: unchanged %llu (target open %llu, in flight unsignaled %llu, signaled %llu), changed %llu; stores %llu, unchecked %llu; targets: %llu open, %llu already signaled, %llu batches finished; noted range:", count(stats.count), stats.waitedMs, count(o.unchangedOpen + o.unchangedPending + o.unchangedSignaled), count(o.unchangedOpen), count(o.unchangedPending), count(o.unchangedSignaled), count(o.changed), count(o.stores), count(o.unchecked), count(stats.openTargets), count(stats.signaledTargets), count(stats.batchesFinished));
    report += text;
    for (std::size_t i = 0; i < SizeBuckets; ++i) {
        if (stats.rangeBuckets[i] == 0) continue;
        std::snprintf(text, sizeof(text), " %s %llu", SizeBucketNames[i], static_cast<unsigned long long>(stats.rangeBuckets[i]));
        report += text;
    }
    report += "; access:";
    for (std::size_t i = 0; i < SizeBuckets; ++i) {
        if (stats.accessBuckets[i] == 0) continue;
        std::snprintf(text, sizeof(text), " %s %llu", SizeBucketNames[i], static_cast<unsigned long long>(stats.accessBuckets[i]));
        report += text;
    }
    report += "; top by wait (queue packet site frames: count/ms, unchanged open/unsignaled/signaled, changed, stores, avg range/access):";
    for (std::size_t i = 0; i < hot.size() && i < 10; ++i) {
        const auto& key = *hot[i].first;
        const auto& totals = *hot[i].second;
        const auto& k = totals.outcomes;
        std::snprintf(text, sizeof(text), " [0x%x %s %s +0x%llx/+0x%llx/+0x%llx/+0x%llx/+0x%llx/+0x%llx: %llu/%.0fms u%llu/%llu/%llu c%llu s%llu %.0fK/%.0fK]", key.queue, PacketName(key.opcode).c_str(), GuestMemory::ReadSiteName(key.site), key.frames[0], key.frames[1], key.frames[2], key.frames[3], key.frames[4], key.frames[5], count(totals.count), totals.waitedMs, count(k.unchangedOpen), count(k.unchangedPending), count(k.unchangedSignaled), count(k.changed), count(k.stores), totals.rangeBytes / 1024.0 / totals.count, totals.accessBytes / 1024.0 / totals.count);
        report += text;
    }
    AgcDriver::ProfilePrint_nid_no_patch("%s\n", report.c_str());
    stats = HookSyncStats{};
}

// Wraps one pending-write sync (constructed before it, under the GpuMutex): gathers what the sync
// waits for and, in the destructor, the time it took and whether the bytes changed.
class HookSyncScope {
public:
    HookSyncScope(const Recorder& recorder, std::uint64_t address, std::size_t bytes) : enabled(HookSyncProfiled()), address(address), bytes(bytes) {
        if (!enabled) return;
        info = recorder.DescribePendingWrite(address, bytes);
        const auto packet = GuestMemory::CurrentPacket();
        key = HookSyncKey{packet.queue, packet.opcode, GuestMemory::CurrentReadSite(), {}};
        // Frame 0 is the hook's caller (the GuestMemory entry, or the driver code when the entry
        // was inlined); the driver code that made the access is one of the next frames.
        GuestMemory::CaptureCallerOffsets(key.frames, 1);
        // The access's bytes are copied raw: a Read here would re-enter the hook. The same access
        // check the accessing code makes guards the copy; a range that fails it is left unchecked.
        // A store's bytes are not compared (counted as a store instead).
        if (key.site != GuestMemory::ReadSite::Store && bytes <= CompareLimit && GuestMemory::Accessible(reinterpret_cast<const void*>(address), bytes)) {
            before.resize(bytes);
            std::memcpy(before.data(), reinterpret_cast<const void*>(address), bytes);
        }
        start = std::chrono::steady_clock::now();
    }
    ~HookSyncScope() {
        if (!enabled) return;
        const auto now = std::chrono::steady_clock::now();
        const auto ms = std::chrono::duration<double, std::milli>(now - start).count();
        auto& stats = HookSyncs();
        auto& totals = stats.byKey[key];
        ++totals.count;
        totals.waitedMs += ms;
        totals.accessBytes += bytes;
        ++stats.count;
        stats.waitedMs += ms;
        stats.accessBuckets[SizeBucket(bytes)] += 1;
        if (info.has_value()) {
            const auto rangeBytes = info->rangeEnd - info->rangeBegin;
            totals.rangeBytes += rangeBytes;
            stats.rangeBuckets[SizeBucket(rangeBytes)] += 1;
            if (info->open) ++stats.openTargets;
            if (info->signaled) ++stats.signaledTargets;
            stats.batchesFinished += info->batchesToFinish;
        }
        // One outcome per sync, on both the key's and the interval's counters.
        const auto outcome = [&]() -> std::uint64_t HookSyncOutcomes::* {
            if (key.site == GuestMemory::ReadSite::Store) return &HookSyncOutcomes::stores;
            if (before.empty() || !GuestMemory::Accessible(reinterpret_cast<const void*>(address), bytes)) return &HookSyncOutcomes::unchecked;
            if (std::memcmp(before.data(), reinterpret_cast<const void*>(address), bytes) != 0) return &HookSyncOutcomes::changed;
            // A target already signaled (or no target found: the batch is finishing) had run
            // before the copy, so its unchanged bytes are not evidence of a false overlap.
            if (!info.has_value() || info->signaled) return &HookSyncOutcomes::unchangedSignaled;
            return info->open ? &HookSyncOutcomes::unchangedOpen : &HookSyncOutcomes::unchangedPending;
        }();
        ++(totals.outcomes.*outcome);
        ++(stats.outcomes.*outcome);
        if (now - stats.lastReport > std::chrono::seconds(10)) ReportHookSyncs(stats);
    }
    HookSyncScope(const HookSyncScope&) = delete;
    HookSyncScope& operator=(const HookSyncScope&) = delete;

private:
    static constexpr std::size_t CompareLimit = 65536;
    bool enabled;
    std::uint64_t address;
    std::size_t bytes;
    std::optional<Recorder::PendingWriteInfo> info;
    HookSyncKey key{};
    std::vector<std::byte> before;
    std::chrono::steady_clock::time_point start;
};

// Attribution of the hook's recorded-store syncs (source 2: a pending image's write-back or a unit
// publish was recorded for the access and SyncThrough waits for it), the [hooksync] recorded-store
// line every 10 s under the same switch as HookSyncScope: per (queue, packet, read site), the syncs,
// their wait, the batches in flight at the sync, the C4 classification of the access (every 64 KiB
// block CPU-written since the overlapping images' generations: the store would not change a byte
// the CPU reads), whether the bytes changed over the wait, whether the images overlapped had a
// consumer proof within StorageTexture::DeadImagePresents presents, and the accesses the C4 skip
// took instead of a flush (with the images that left the registry there as an empty write-back
// would have left them). The skips are counted without the GpuMutex (their own mutex); the syncs
// under it.
struct RecordedStoreTotals {
    std::uint64_t count = 0;
    double waitedMs = 0;
    std::uint64_t batchesFinished = 0;
    std::uint64_t cpuWrittenYes = 0, cpuWrittenNo = 0, unclassified = 0, publishOnly = 0;
    std::uint64_t changed = 0, unchanged = 0, unchecked = 0;
    std::uint64_t imagesDead = 0, imagesLive = 0;
    std::uint64_t skipped = 0, flushed = 0, evicted = 0;
};

struct RecordedStoreStats {
    AgcDriver::Mutex mutex;
    std::map<HookSyncKey, RecordedStoreTotals> byKey;
    RecordedStoreTotals totals;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

RecordedStoreStats& RecordedStoreSyncs() {
    static RecordedStoreStats stats;
    return stats;
}

void ReportRecordedStoreSyncs(RecordedStoreStats& stats) {
    std::vector<std::pair<const HookSyncKey*, const RecordedStoreTotals*>> hot;
    for (const auto& [key, totals] : stats.byKey) hot.emplace_back(&key, &totals);
    std::sort(hot.begin(), hot.end(), [](const auto& a, const auto& b) { return std::tie(a.second->waitedMs, a.second->skipped) > std::tie(b.second->waitedMs, b.second->skipped); });
    const auto count = [](std::uint64_t value) { return static_cast<unsigned long long>(value); };
    const auto& t = stats.totals;
    const auto skips = StorageTexture::TakeHookSkipCounts();
    char text[640];
    std::snprintf(text, sizeof(text), "[hooksync] recorded-store syncs (10 s): %llu waited %.0f ms, %llu batches in flight at them; skipped (cpu-written blocks) %llu / flushed %llu / evicted stale %llu; flushed later after a skip %llu (by the same site %llu); C4 every block CPU-written: yes %llu / no %llu / unclassified %llu (publish only %llu); bytes after the wait: changed %llu, unchanged %llu, unchecked %llu; images overlapped: dead %llu / live %llu (no consumer proof for %llu presents); by queue packet site (count/ms, skipped, cpu-written yes/no, changed/unchanged, dead/live):", count(t.count), t.waitedMs, count(t.batchesFinished), count(t.skipped), count(t.flushed), count(t.evicted), count(skips.flushedAfterSkip), count(skips.flushedAfterSkipSameSite), count(t.cpuWrittenYes), count(t.cpuWrittenNo), count(t.unclassified), count(t.publishOnly), count(t.changed), count(t.unchanged), count(t.unchecked), count(t.imagesDead), count(t.imagesLive), count(StorageTexture::DeadImagePresents));
    std::string report = text;
    for (std::size_t i = 0; i < hot.size() && i < 10; ++i) {
        const auto& key = *hot[i].first;
        const auto& k = *hot[i].second;
        std::snprintf(text, sizeof(text), " [0x%x %s %s +0x%llx/+0x%llx/+0x%llx: %llu/%.0fms k%llu y%llu/n%llu c%llu/u%llu d%llu/l%llu]", key.queue, PacketName(key.opcode).c_str(), GuestMemory::ReadSiteName(key.site), key.frames[0], key.frames[1], key.frames[2], count(k.count), k.waitedMs, count(k.skipped), count(k.cpuWrittenYes), count(k.cpuWrittenNo), count(k.changed), count(k.unchanged), count(k.imagesDead), count(k.imagesLive));
        report += text;
    }
    AgcDriver::ProfilePrint_nid_no_patch("%s\n", report.c_str());
    stats.byKey.clear();
    stats.totals = {};
}

// The key of the access the hook handles now: always inlined into FlushForAccess so that frame 0
// is the hook's caller for the skip counters and the sync scope alike, whatever the inliner does
// with the scope's constructor.
[[gnu::always_inline]] inline HookSyncKey RecordedStoreKey() {
    const auto packet = GuestMemory::CurrentPacket();
    HookSyncKey key{packet.queue, packet.opcode, GuestMemory::CurrentReadSite(), {}};
    GuestMemory::CaptureCallerOffsets(key.frames, 1);
    return key;
}

void CountRecordedStoreSkip(const HookSyncKey& key, std::size_t evicted) {
    auto& stats = RecordedStoreSyncs();
    std::lock_guard lock(stats.mutex);
    for (auto* totals : {&stats.byKey[key], &stats.totals}) {
        ++totals->skipped;
        totals->evicted += evicted;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - stats.lastReport > std::chrono::seconds(10)) {
        stats.lastReport = now;
        ReportRecordedStoreSyncs(stats);
    }
}

class RecordedStoreSyncScope {
public:
    RecordedStoreSyncScope(const Recorder& recorder, std::uint64_t address, std::size_t bytes, const StorageTexture::AccessClassification& classification, bool stored, const HookSyncKey& key) : enabled(HookSyncProfiled()), address(address), bytes(bytes), classification(classification), stored(stored), key(key) {
        if (!enabled) return;
        batchesInFlight = recorder.InFlightBatches();
        if (key.site != GuestMemory::ReadSite::Store && bytes <= CompareLimit && GuestMemory::Accessible(reinterpret_cast<const void*>(address), bytes)) {
            before.resize(bytes);
            std::memcpy(before.data(), reinterpret_cast<const void*>(address), bytes);
        }
        start = std::chrono::steady_clock::now();
    }
    ~RecordedStoreSyncScope() {
        if (!enabled) return;
        const auto now = std::chrono::steady_clock::now();
        const auto ms = std::chrono::duration<double, std::milli>(now - start).count();
        auto& stats = RecordedStoreSyncs();
        std::lock_guard lock(stats.mutex);
        const auto add = [&](RecordedStoreTotals& totals) {
            ++totals.count;
            totals.waitedMs += ms;
            totals.batchesFinished += batchesInFlight;
            if (stored) ++totals.flushed;
            if (classification.images == 0) ++totals.publishOnly;
            else if (!classification.checked) ++totals.unclassified;
            else ++(classification.allCpuWritten ? totals.cpuWrittenYes : totals.cpuWrittenNo);
            totals.imagesDead += classification.dead;
            totals.imagesLive += classification.live;
            if (before.empty() || !GuestMemory::Accessible(reinterpret_cast<const void*>(address), bytes)) ++totals.unchecked;
            else if (std::memcmp(before.data(), reinterpret_cast<const void*>(address), bytes) != 0) ++totals.changed;
            else ++totals.unchanged;
        };
        add(stats.byKey[key]);
        add(stats.totals);
        if (now - stats.lastReport > std::chrono::seconds(10)) {
            stats.lastReport = now;
            ReportRecordedStoreSyncs(stats);
        }
    }
    RecordedStoreSyncScope(const RecordedStoreSyncScope&) = delete;
    RecordedStoreSyncScope& operator=(const RecordedStoreSyncScope&) = delete;

private:
    static constexpr std::size_t CompareLimit = 65536;
    bool enabled;
    std::uint64_t address;
    std::size_t bytes;
    StorageTexture::AccessClassification classification;
    bool stored;
    HookSyncKey key;
    std::size_t batchesInFlight = 0;
    std::vector<std::byte> before;
    std::chrono::steady_clock::time_point start;
};

// GuestMemory flush hook: a CPU access to memory that recorded GPU work will write waits for that
// work first; then storage image results pending for the range are stored. The recorder is only
// dereferenced under the GpuMutex (it is destroyed with its device under that lock).
void FlushForAccess(std::uint64_t address, std::size_t bytes) {
    hookCalls.fetch_add(1, std::memory_order_relaxed);
    // A label this worker queued but has not recorded writes the range: in queue order the label
    // precedes this access, so the group is recorded first (it then notes the range as a pending
    // write of the open batch, and the check below syncs on it like any recorded store). Not from
    // inside a completion action (a write-back store made while a batch is reaped): the record
    // would reap nested in the reap in progress, landing later batches' write-backs before the
    // rest of this one's, and this queue's queued label follows every batch of its own in flight
    // anyway, so the write-back landing first is the order the hardware gives.
    if (!QueuedLabelRanges().empty() && QueuedLabelOverlaps(address, bytes)) {
        if (completionDepth != 0 && HookCompletionGuard()) {
            queuedLabelHookInCompletion.fetch_add(1, std::memory_order_relaxed);
        } else if (auto* record = queuedLabelRecorder.load(std::memory_order_acquire); record != nullptr) {
            queuedLabelHookRecords.fetch_add(1, std::memory_order_relaxed);
            record();
        }
    }
    if (!HookSnapshotEnabled() || SnapshotOverlaps(address, bytes)) {
        hookLocks.fetch_add(1, std::memory_order_relaxed);
        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Hook);
        std::lock_guard gpu(GuestMemory::GpuMutex());
        if (auto* recorder = Recorder::Active(); recorder != nullptr && recorder->PendingWriteOverlaps(address, bytes)) {
            const HookSyncScope attribution(*recorder, address, bytes);
            Recorder::CountSync(1);
            // The wait runs without the mutex when this acquisition is the outermost one (a stage-A
            // read, a game thread); the recorder is not dereferenced after the call.
            recorder->SyncThrough(address, bytes, true);
        }
    }
    const auto site = GuestMemory::CurrentReadSite();
    const auto scope = site != GuestMemory::ReadSite::Store ? PublishScope::Whole : PublishScope::PartialUnits;
    const bool waited = completionDepth != 0;
    bool published = false;
    // The classification is made before the store (the store changes what it measures); profile only.
    StorageTexture::AccessClassification classification{};
    if (HookSyncProfiled()) StorageTexture::ClassifyAccess(address, bytes, classification);
    // C4: an access whose every 64 KiB block the CPU wrote since the overlapping images' generations
    // reads the same bytes with or without their store (the store keeps those blocks), so the
    // images stay pending (short of the layers the store would have left empty-handed anyway) and
    // only the unit shadows over the range are published; with no image over the range that
    // publish is all FlushPending would do (one registry scan, not two).
    bool stored = false;
    std::size_t images = 0, evicted = 0;
    const bool kept = !HookFlushCpuBlocks() && StorageTexture::AccessKeptByCpu(address, bytes, &images, &evicted);
    if (kept || (images == 0 && !HookFlushCpuBlocks())) {
        stored = StorageTexture::WaitForFlushing(address, bytes);
        published = StorageTexture::PublishShadowsOnly(address, bytes, scope, "memory access", waited);
        if (kept && HookSyncProfiled()) CountRecordedStoreSkip(RecordedStoreKey(), evicted);
    } else {
        stored = StorageTexture::FlushPending(address, bytes, nullptr, "memory access", scope, &published, waited);
    }
    if (stored || published || (completionDepth == 0 && SnapshotOverlaps(address, bytes))) {
        // Stores into imported memory were only recorded; the CPU is about to read them. The wait
        // targets the batch holding them (the open one: SyncThrough submits it) and runs with the
        // mutex released when this acquisition is the outermost; a nested hook waits locked through
        // that batch ([lock] 'locked GPU waits'). Inside a completion action the store must land
        // before the completing batch's CPU write-back (an older result under a newer one), which
        // only the full Sync() gives there.
        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Hook);
        std::lock_guard gpu(GuestMemory::GpuMutex());
        if (auto* recorder = Recorder::Active(); recorder != nullptr) {
            const RecordedStoreSyncScope attribution(*recorder, address, bytes, classification, stored, HookSyncProfiled() ? RecordedStoreKey() : HookSyncKey{});
            Recorder::CountSync(2);
            if (HookFullSync() || completionDepth != 0) recorder->Sync();
            else recorder->SyncThrough(address, bytes, true);
        }
    }
}

}

struct Recorder::ProgressWatcher {
    std::mutex mutex;
    std::condition_variable wake;
    std::uint64_t submitted = 0;
    bool stop = false;
    std::thread thread;

    ProgressWatcher(VkDevice device, VkSemaphore timeline, PFN_vkWaitSemaphoresKHR waitSemaphores, PFN_vkGetSemaphoreCounterValueKHR counterValue) {
        thread = std::thread([this, device, timeline, waitSemaphores, counterValue] {
            CpuTopology::PinHelperThread("GPU progress watcher");
            std::uint64_t seen = 0;
            for (;;) {
                {
                    std::unique_lock lock(mutex);
                    wake.wait(lock, [&] { return stop || submitted > seen; });
                    if (stop) return;
                }
                const std::uint64_t target = seen + 1;
                VkSemaphoreWaitInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO_KHR};
                info.semaphoreCount = 1;
                info.pSemaphores = &timeline;
                info.pValues = &target;
                const auto result = waitSemaphores(device, &info, 50'000'000ull);
                if (result == VK_TIMEOUT) continue;
                if (result != VK_SUCCESS) {
                    std::fprintf(stderr, "[gpu] progress watcher: vkWaitSemaphoresKHR failed (%d), watcher stops\n", static_cast<int>(result));
                    return;
                }
                std::uint64_t value = target;
                if (counterValue(device, timeline, &value) != VK_SUCCESS) value = target;
                seen = std::max(target, value);
                KernelWakeSleepers_nid_no_patch();
            }
        });
    }

    void Submitted(std::uint64_t serial) {
        {
            std::lock_guard lock(mutex);
            submitted = serial;
        }
        wake.notify_one();
    }

    ~ProgressWatcher() {
        {
            std::lock_guard lock(mutex);
            stop = true;
        }
        wake.notify_one();
        thread.join();
    }
};

Recorder::Recorder(const Context& context, bool timelineSemaphores) : context(context), id(nextRecorderId.fetch_add(1)) {
    laneOwnFamily.store(context.asyncPool != VK_NULL_HANDLE, std::memory_order_relaxed);
    {
        std::lock_guard lock(liveRecordersMutex);
        liveRecorders.push_back(id);
    }
    // Idempotent: the same hook for every recorder (the deferred lists are per thread, not per recorder).
    GuestMemory::SetGpuUnlockHook(&ReleaseDeferredKeeps);
    if (ProcTable() && context.deviceProc != nullptr) {
        getFenceStatus = context.Function<PFN_vkGetFenceStatus>("vkGetFenceStatus");
        resetFences = context.Function<PFN_vkResetFences>("vkResetFences");
        waitForFences = context.Function<PFN_vkWaitForFences>("vkWaitForFences");
        cmdUpdateBuffer = context.Function<PFN_vkCmdUpdateBuffer>("vkCmdUpdateBuffer");
        beginCommandBuffer = context.Function<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer");
        endCommandBuffer = context.Function<PFN_vkEndCommandBuffer>("vkEndCommandBuffer");
        queueSubmit = context.Function<PFN_vkQueueSubmit>("vkQueueSubmit");
        cmdPipelineBarrier = context.Function<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier");
        cmdBeginQuery = context.Function<PFN_vkCmdBeginQuery>("vkCmdBeginQuery");
        cmdEndQuery = context.Function<PFN_vkCmdEndQuery>("vkCmdEndQuery");
        cmdResetQueryPool = context.Function<PFN_vkCmdResetQueryPool>("vkCmdResetQueryPool");
        cmdCopyQueryPoolResults = context.Function<PFN_vkCmdCopyQueryPoolResults>("vkCmdCopyQueryPoolResults");
        cmdBindPipeline = context.Function<PFN_vkCmdBindPipeline>("vkCmdBindPipeline");
        cmdPushConstants = context.Function<PFN_vkCmdPushConstants>("vkCmdPushConstants");
        cmdDispatch = context.Function<PFN_vkCmdDispatch>("vkCmdDispatch");
    }
    if (!timelineSemaphores) return;
    // The timeline starts at 0 and every Submit signals its serial (1, 2, ...): a value that only
    // grows, so a thread waiting for it outside the mutex can never observe a reset or a reused
    // handle (the batch fences are pooled and reset in release()). A failure here only disables the
    // unlocked waits; the locked Sync path still works.
    VkSemaphoreTypeCreateInfoKHR type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO_KHR};
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE_KHR;
    type.initialValue = 0;
    VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
    const auto result = context.Function<PFN_vkCreateSemaphore>("vkCreateSemaphore")(context.device, &info, nullptr, &timeline);
    if (result != VK_SUCCESS) {
        std::fprintf(stderr, "[gpu] timeline semaphore creation failed (Vulkan result %d); drains wait under the GPU mutex\n", static_cast<int>(result));
        timeline = VK_NULL_HANDLE;
    }
    if (timeline != VK_NULL_HANDLE && AsyncLaneRing() != 0) {
        if (context.asyncQueue == VK_NULL_HANDLE) {
            std::fprintf(stderr, "[gpu] APS5_ASYNC_LANE=%x is ignored: the device has no third queue in the graphics family\n", AsyncLaneRing());
        } else if (context.Function<PFN_vkCreateSemaphore>("vkCreateSemaphore")(context.device, &info, nullptr, &asyncTimeline) != VK_SUCCESS) {
            asyncTimeline = VK_NULL_HANDLE;
            std::fprintf(stderr, "[gpu] APS5_ASYNC_LANE: timeline semaphore creation failed; one lane\n");
        } else {
            std::fprintf(stderr, "[gpu] async compute lane: queue 0x%x records into its own batches on a second VkQueue (APS5_ASYNC_LANE)\n", AsyncLaneRing());
        }
    }
}

Recorder::~Recorder() {
    try {
        Sync();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[gpu] recorder teardown: %s\n", error.what());
    }
    progressWatcher.reset();
    holdKept.clear();
    if (activeRecorder == this) {
        activeRecorder = nullptr;
        pendingWrites.store(nullptr, std::memory_order_release);
        publishGeneration.fetch_add(1, std::memory_order_release);
        pendingLabelSince.store(NoPendingLabel, std::memory_order_release);
        completionLabels.store(0, std::memory_order_release);
        completionStores.store(0, std::memory_order_release);
        writeBackCompletions.store(0, std::memory_order_release);
        workSinceSubmit.store(0, std::memory_order_release);
    }
    {
        // A thread that released the mutex around a wait on this recorder re-checks the id when it
        // retakes the mutex and touches nothing then. That check is only sound while the device
        // (and so this destructor) is torn down under the GpuMutex, as the driver's drain and
        // failure paths do; a worker dropping the last device reference after releasing its lock
        // would run this without the mutex, concurrently with a relocked waiter.
        std::lock_guard lock(liveRecordersMutex);
        liveRecorders.erase(std::remove(liveRecorders.begin(), liveRecorders.end(), id), liveRecorders.end());
    }
    // Sync() above completed every batch, so every timeline wait in progress on this recorder
    // returns now; the semaphore is destroyed only once they all left it.
    while (WaitersOf(id).load(std::memory_order_acquire) != 0) std::this_thread::yield();
    // The kept objects of every batch this thread finished (Sync() above included) belong to the
    // device that is going away: destroyed now, here (no hand-off: nothing should stay in flight
    // behind this thread); the release thread is then stopped and joined (it drains its queue
    // first, holding no mutex this thread holds: the destructors take only their caches' own
    // mutexes, which order after the GpuMutex), and the releases still in progress inline on
    // other threads (an unlock hook that found the queue stopping or full) are waited for before
    // the caller destroys the device. The count is global: a newer recorder's batches (device
    // replacement) are waited for too, which only prolongs the spin.
    if (!DeferredBatches().empty()) DestroyDeferred(TakeDeferred(), false);
    JoinReleaseThread();
    while (deferredPending.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    {
        // Unlocked lookups stop before `labels` is destroyed (after this body).
        std::lock_guard tableLock(labelTableMutex);
        if (labelTableOwner == this) labelTableOwner = nullptr;
    }
    if (meshArgumentPipeline != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipeline>("vkDestroyPipeline")(context.device, meshArgumentPipeline, nullptr);
    if (meshArgumentLayout != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, meshArgumentLayout, nullptr);
    if (stagingDiffPipeline != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipeline>("vkDestroyPipeline")(context.device, stagingDiffPipeline, nullptr);
    if (stagingDiffLayout != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, stagingDiffLayout, nullptr);
    if (sampleCounterState > 0) {
        samplesPassed.store(SamplesTotal(), std::memory_order_release);
        if (samplePools != nullptr) std::static_pointer_cast<SamplePoolCache>(samplePools)->close();
        if (segmentPools != nullptr) std::static_pointer_cast<SamplePoolCache>(segmentPools)->close();
        context.Function<PFN_vkDestroyPipeline>("vkDestroyPipeline")(context.device, samplePipeline, nullptr);
        context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, sampleLayout, nullptr);
        context.Function<PFN_vkDestroyPipeline>("vkDestroyPipeline")(context.device, dumpPipeline, nullptr);
        context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, dumpLayout, nullptr);
        sampleCounter.reset();
    }
    if (dispatchArgumentPipeline != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipeline>("vkDestroyPipeline")(context.device, dispatchArgumentPipeline, nullptr);
    if (dispatchArgumentLayout != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, dispatchArgumentLayout, nullptr);
    for (int lane = 0; lane < 2; ++lane) {
    for (auto& [commands, fence] : spare[static_cast<std::size_t>(lane)]) {
        context.Function<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers")(context.device, poolOf(lane), 1, &commands);
        context.Function<PFN_vkDestroyFence>("vkDestroyFence")(context.device, fence, nullptr);
    }
    spare[static_cast<std::size_t>(lane)].clear();
    for (auto chunk : spareChunks[static_cast<std::size_t>(lane)]) context.Function<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers")(context.device, poolOf(lane), 1, &chunk);
    spareChunks[static_cast<std::size_t>(lane)].clear();
    }
    for (const auto pool : sparePools) context.Function<PFN_vkDestroyQueryPool>("vkDestroyQueryPool")(context.device, pool, nullptr);
    sparePools.clear();
    // Sync() above waited for every batch, so no submission still signals the timeline.
    if (timeline != VK_NULL_HANDLE) context.Function<PFN_vkDestroySemaphore>("vkDestroySemaphore")(context.device, timeline, nullptr);
    timeline = VK_NULL_HANDLE;
    if (asyncTimeline != VK_NULL_HANDLE) context.Function<PFN_vkDestroySemaphore>("vkDestroySemaphore")(context.device, asyncTimeline, nullptr);
    asyncTimeline = VK_NULL_HANDLE;
}

std::optional<std::chrono::steady_clock::time_point> Recorder::PendingLabelSince() {
    const auto since = pendingLabelSince.load(std::memory_order_acquire);
    if (since == NoPendingLabel) return std::nullopt;
    return std::chrono::steady_clock::time_point(std::chrono::steady_clock::duration(since));
}

std::uint64_t Recorder::WriteGeneration() {
    return writeGeneration.load(std::memory_order_acquire);
}

std::uint64_t Recorder::PublishGeneration() {
    return publishGeneration.load(std::memory_order_acquire);
}

std::uint64_t Recorder::PendingCompletionLabels() {
    return completionLabels.load(std::memory_order_acquire);
}

std::uint64_t Recorder::PendingCompletionStores() {
    return completionStores.load(std::memory_order_acquire);
}

std::uint64_t Recorder::PendingWriteBackCompletions() {
    return writeBackCompletions.load(std::memory_order_acquire);
}

std::uint64_t Recorder::RecordedWorkSinceSubmit() {
    return workSinceSubmit.load(std::memory_order_relaxed);
}

void Recorder::CountRecordedWork() {
    workSinceSubmit.fetch_add(1, std::memory_order_relaxed);
}

Recorder* Recorder::Active() {
    return activeRecorder;
}

namespace {

thread_local int threadLane = 0;

struct ConsumedLabel {
    std::uint64_t address;
    std::size_t bytes;
    int lane;
};

struct ConsumedLabelsTag {};
auto& ConsumedLabels() { return HostThreadLocal<std::vector<ConsumedLabel>, ConsumedLabelsTag>(); }

}

namespace {

std::mutex pendingCommandsMutex;
std::unordered_map<VkCommandBuffer, std::pair<std::uint64_t, int>> pendingCommands;
std::uint64_t pendingCommandGenerations = 0;

void NotePendingCommands(VkCommandBuffer commands, int lane) {
    if (!Recorder::PendingCommandsTracked() || commands == VK_NULL_HANDLE) return;
    std::lock_guard lock(pendingCommandsMutex);
    pendingCommands[commands] = {++pendingCommandGenerations, lane};
}

void ForgetPendingCommands(VkCommandBuffer commands) {
    if (!Recorder::PendingCommandsTracked() || commands == VK_NULL_HANDLE) return;
    std::lock_guard lock(pendingCommandsMutex);
    pendingCommands.erase(commands);
}

}

bool Recorder::LaneOwnFamily() {
    return laneOwnFamily.load(std::memory_order_relaxed);
}

void Recorder::FilterLaneBarrier(VkPipelineStageFlags& sourceStage, VkPipelineStageFlags& destinationStage, VkAccessFlags& sourceAccess, VkAccessFlags& destinationAccess) {
    if (threadLane != 1 || !laneOwnFamily.load(std::memory_order_relaxed)) return;
    constexpr VkAccessFlags graphicsAccess = VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkPipelineStageFlags graphicsStages = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT | VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT | VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
    sourceAccess &= ~graphicsAccess;
    destinationAccess &= ~graphicsAccess;
    sourceStage &= ~graphicsStages;
    destinationStage &= ~graphicsStages;
    if (sourceStage == 0) sourceStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    if (destinationStage == 0) destinationStage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
}

bool Recorder::PendingCommandsTracked() {
    static const bool tracked = std::getenv("APS5_FAULT_ADDRESSES") != nullptr;
    return tracked;
}

std::uint64_t Recorder::CommandBufferGeneration(VkCommandBuffer commands) {
    std::lock_guard lock(pendingCommandsMutex);
    const auto found = pendingCommands.find(commands);
    return found != pendingCommands.end() ? found->second.first : 0;
}

bool Recorder::CommandBufferPending(VkCommandBuffer commands, std::uint64_t generation, int* lane) {
    std::lock_guard lock(pendingCommandsMutex);
    const auto found = pendingCommands.find(commands);
    if (found == pendingCommands.end() || found->second.first != generation) return false;
    if (lane != nullptr) *lane = found->second.second;
    return true;
}

std::uint32_t Recorder::AsyncLaneRing() {
    static const std::uint32_t ring = [] {
        const char* value = std::getenv("APS5_ASYNC_LANE");
        return value != nullptr ? static_cast<std::uint32_t>(std::strtoul(value, nullptr, 16)) : 0u;
    }();
    return ring;
}

int Recorder::LaneOfQueue(std::uint32_t queue) {
    return AsyncLaneRing() != 0 && queue == AsyncLaneRing() ? 1 : 0;
}

Recorder::LaneScope::LaneScope(int lane) : previous(threadLane) {
    threadLane = lane;
}

Recorder::LaneScope::~LaneScope() {
    threadLane = previous;
}

int Recorder::currentLane() const {
    return asyncTimeline != VK_NULL_HANDLE ? threadLane : 0;
}

int Recorder::ThreadLane() {
    return threadLane;
}

namespace {

std::atomic<std::uint64_t> laneHeldCompletions{0}, laneTemplateEdges[2]{}, laneSerialWaits{0}, laneHeldRetires{0}, laneForwardEdges[2]{}, laneOpenWaitSubmits{0}, laneOpenWaitsInHand{0};

}

void Recorder::switchEdge(int from, int to, bool retroactive) {
    submitLane(from);
    const auto serial = laneSubmitted[static_cast<std::size_t>(from)];
    if (serial == 0) return;
    addEdge(to, serial, retroactive);
}

void Recorder::addEdge(int lane, std::uint64_t serial, bool retroactive) {
    auto& owed = laneOwed[static_cast<std::size_t>(lane)];
    auto* batch = lanes[static_cast<std::size_t>(lane)].get();
    if (batch == nullptr) {
        owed = std::max(owed, serial);
    } else if (retroactive || !batch->handedOut || RuntimeSwitches::Set(RuntimeSwitch::NoLaneForwardEdge)) {
        batch->waitOther = std::max(batch->waitOther, serial);
    } else if (lane != currentLane()) {
        laneForwardEdges[0].fetch_add(1, std::memory_order_relaxed);
        submitLane(lane);
        owed = std::max(owed, serial);
    } else {
        laneForwardEdges[1].fetch_add(1, std::memory_order_relaxed);
        batch->edgeOwed = std::max(batch->edgeOwed, serial);
    }
}

void Recorder::takeOwedEdge() {
    if (open == nullptr || open->edgeOwed == 0) return;
    const auto serial = std::exchange(open->edgeOwed, 0);
    const int lane = currentLane();
    Submit();
    laneOwed[static_cast<std::size_t>(lane)] = std::max(laneOwed[static_cast<std::size_t>(lane)], serial);
    ensureOpen();
}

std::uint64_t Recorder::CompletedThrough() const {
    auto through = inFlight.empty() ? submissions : inFlight.front()->serial - 1;
    if (asyncTimeline == VK_NULL_HANDLE || RuntimeSwitches::Set(RuntimeSwitch::NoLaneOpenSerial)) return through;
    const auto plain = through;
    for (const auto& batch : lanes) {
        if (batch != nullptr) through = std::min(through, batch->openedAt - 1);
    }
    for (const auto& batch : inFlight) through = std::min(through, batch->openedAt - 1);
    if (through != plain) laneHeldCompletions.fetch_add(1, std::memory_order_relaxed);
    return through;
}

void Recorder::OrderAfterLane(int from) {
    GuestMemory::AssertGpuLockHeld("Recorder::OrderAfterLane");
    const int to = currentLane();
    if (!AsyncLaneActive() || from == to) return;
    switchEdge(from, to, true);
}

void Recorder::CountTemplateEdge(bool beforeRefresh) {
    laneTemplateEdges[beforeRefresh ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
}

std::string Recorder::LaneOrderReport() {
    char text[1024];
    std::snprintf(text, sizeof(text), "[lane-order] (cumulative) completed-through answers / retired-serial updates lowered by a batch opened before the other lane's submission %llu / %llu (APS5_NO_LANE_OPEN_SERIAL %s); cached-template data edges to the other lane: after its refresh %llu, before a refresh over its reads %llu (APS5_NO_LANE_TEMPLATE_EDGE %s); batches given a wait for the other lane by APS5_LANE_SERIALIZE %llu (%s); cross-lane edges kept off recorded work (APS5_NO_LANE_FORWARD_EDGE %s): other lane submitted first %llu, own lane split at its next command %llu; open batches of the other lane submitted before a blocking wait (APS5_NO_LANE_OPEN_WAIT %s) %llu, left open because this thread held its command buffer %llu", static_cast<unsigned long long>(laneHeldCompletions.load()), static_cast<unsigned long long>(laneHeldRetires.load()), RuntimeSwitches::Set(RuntimeSwitch::NoLaneOpenSerial) ? "set" : "unset", static_cast<unsigned long long>(laneTemplateEdges[1].load()), static_cast<unsigned long long>(laneTemplateEdges[0].load()), RuntimeSwitches::Set(RuntimeSwitch::NoLaneTemplateEdge) ? "set" : "unset", static_cast<unsigned long long>(laneSerialWaits.load()), RuntimeSwitches::Set(RuntimeSwitch::LaneSerialize) ? "set" : "unset", RuntimeSwitches::Set(RuntimeSwitch::NoLaneForwardEdge) ? "set" : "unset", static_cast<unsigned long long>(laneForwardEdges[0].load()), static_cast<unsigned long long>(laneForwardEdges[1].load()), RuntimeSwitches::Set(RuntimeSwitch::NoLaneOpenWait) ? "set" : "unset", static_cast<unsigned long long>(laneOpenWaitSubmits.load()), static_cast<unsigned long long>(laneOpenWaitsInHand.load()));
    return text;
}

Recorder::LaneSwitch::LaneSwitch(Recorder* recorder, int lane) : recorder(recorder), from(threadLane), to(lane) {
    if (recorder != nullptr && recorder->AsyncLaneActive() && from != to) {
        GuestMemory::AssertGpuLockHeld("Recorder::LaneSwitch");
        recorder->switchEdge(from, to);
    }
    threadLane = to;
}

Recorder::LaneSwitch::~LaneSwitch() noexcept(false) {
    threadLane = from;
    if (recorder != nullptr && recorder->AsyncLaneActive() && from != to && std::uncaught_exceptions() == 0) recorder->switchEdge(to, from);
}

void Recorder::NoteConsumedLabel(std::uint64_t address, std::size_t bytes) {
    if (AsyncLaneRing() == 0 || bytes == 0) return;
    ConsumedLabels().push_back({address, bytes, threadLane});
}

void Recorder::applyConsumedLabels() {
    auto& pending = ConsumedLabels();
    if (pending.empty() || open == nullptr) return;
    const int lane = currentLane();
    std::vector<ConsumedLabel> consumed;
    if (RuntimeSwitches::Set(RuntimeSwitch::NoLaneLabelScope)) {
        consumed = std::move(pending);
        pending.clear();
    } else {
        const auto mine = std::stable_partition(pending.begin(), pending.end(), [&](const ConsumedLabel& label) { return label.lane != lane; });
        consumed.assign(mine, pending.end());
        pending.erase(mine, pending.end());
        if (consumed.empty()) return;
    }
    const int other = 1 - lane;
    bool otherOpen = false;
    std::uint64_t serial = 0;
    {
        std::lock_guard tableLock(labelTableMutex);
        for (const auto& [address, bytes, noted] : consumed) {
            for (auto it = labels.lower_bound(address & ~std::uint64_t{3}); it != labels.end() && it->first < address + bytes; ++it) {
                const Batch* batch = it->second.batch;
                if (batch == nullptr || batch->lane != other) continue;
                if (!batch->submitted) otherOpen = true;
                else serial = std::max(serial, batch->serial);
            }
        }
    }
    if (otherOpen) {
        submitLane(other);
        serial = std::max(serial, laneSubmitted[static_cast<std::size_t>(other)]);
    }
    if (serial != 0) addEdge(lane, serial);
}

void Recorder::submitLane(int lane) {
    if (lanes[static_cast<std::size_t>(lane)] == nullptr) return;
    const LaneScope scope(lane);
    Submit();
}

void Recorder::submitOtherLaneBeforeWait(const Batch& awaited) {
    if (asyncTimeline == VK_NULL_HANDLE || awaited.lane < 0 || awaited.lane > 1) return;
    const int other = 1 - awaited.lane;
    if (lanes[static_cast<std::size_t>(other)] == nullptr || RuntimeSwitches::Set(RuntimeSwitch::NoLaneOpenWait)) return;
    if (fenceStatus(awaited.fence) == VK_SUCCESS) return;
    if (other == currentLane() && CommandBufferInHand()) {
        // This thread records into that batch's buffer next (CommandInHand): submitting it would
        // end the buffer under the caller. Counted; the wait goes ahead as before.
        laneOpenWaitsInHand.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    laneOpenWaitSubmits.fetch_add(1, std::memory_order_relaxed);
    submitLane(other);
}

void Recorder::submitOtherLaneBeforeWait(int lane, std::uint64_t serial) {
    if (asyncTimeline == VK_NULL_HANDLE || serial == 0 || lanes[static_cast<std::size_t>(1 - lane)] == nullptr) return;
    for (const auto& batch : inFlight) {
        if (batch->serial == serial) {
            submitOtherLaneBeforeWait(*batch);
            return;
        }
    }
}

Recorder::Token Recorder::CallerToken() const {
    const auto lane = ThreadLane();
    Require(lane >= 0 && static_cast<std::size_t>(lane) < LaneStreams, "the calling thread's lane has no token stream");
    Token token{};
    token[static_cast<std::size_t>(lane)] = OpenSerial();
    return token;
}

Recorder::Token Recorder::AllToken() const {
    Token token{};
    for (std::size_t stream = 0; stream < LaneStreams; ++stream) token[stream] = OpenSerial();
    return token;
}

std::uint64_t Recorder::TokenThrough(const Token& token) {
    std::uint64_t through = 0;
    for (std::size_t stream = 0; stream < LaneStreams; ++stream) through = std::max(through, token[stream]);
    for (std::size_t stream = LaneStreams; stream < MaxStreams; ++stream) Require(token[stream] == 0, "a recorder token names a stream past the recorder's lanes");
    return through;
}

bool Recorder::TokenReached(const Token& token) const {
    return TokenThrough(token) <= CompletedThrough();
}

namespace {
thread_local int commandsInHand = 0;
}

Recorder::CommandInHand::CommandInHand() {
    ++commandsInHand;
}

Recorder::CommandInHand::~CommandInHand() {
    --commandsInHand;
}

bool Recorder::CommandBufferInHand() {
    return commandsInHand != 0;
}

void Recorder::FinishToken(const Token& token) {
    if (TokenReached(token)) return;
    Require(commandsInHand == 0, "a recorder token was finished while this thread holds a command buffer for a command it has not recorded yet (finishing would submit that buffer under it)");
    SubmitAllLanes();
    const auto submitted = UseSerial() - 1;
    WaitSerial(submitted);
    FinishUpTo(submitted);
    Require(TokenReached(token), "a recorder token was not reached after every submitted batch completed");
}

void Recorder::SubmitAllLanes() {
    submitLane(1 - currentLane());
    Submit();
}

Recorder::Batch* Recorder::newestInFlight(int lane) const {
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
        if ((*it)->lane == lane) return it->get();
    }
    return nullptr;
}

std::uint64_t Recorder::laneTargetAtOrBefore(int lane, std::uint64_t serial) const {
    std::lock_guard logLock(laneLogMutex);
    std::uint64_t target = 0;
    for (const auto& [submitted, submittedLane] : laneLog) {
        if (submitted > serial) break;
        if (submittedLane == lane) target = submitted;
    }
    return target;
}

void Recorder::finishLaneThrough(int lane, std::uint64_t target, bool wait, int source) {
    while (true) {
        // In serial order; a completion can finish batches re-entrantly, so the list is searched anew.
        auto it = std::find_if(inFlight.begin(), inFlight.end(), [&](const auto& batch) { return batch->lane == lane; });
        if (it == inFlight.end() || (*it)->serial > target) return;
        if (const auto dependency = (*it)->waitOther; dependency != 0) {
            // The other lane's batches this one waited for on the GPU complete first on the CPU too
            // (their completions, e.g. write-backs, precede this batch's in program order).
            finishLaneThrough(1 - lane, dependency, wait, source);
            it = std::find_if(inFlight.begin(), inFlight.end(), [&](const auto& batch) { return batch->lane == lane; });
            if (it == inFlight.end() || (*it)->serial > target) return;
        }
        auto batch = std::move(*it);
        inFlight.erase(it);
        finish(std::move(batch), wait, source);
    }
}

void Recorder::Activate() {
    activeRecorder = this;
    {
        std::lock_guard tableLock(labelTableMutex);
        labelTableOwner = this;
    }
    GuestMemory::SetFlushHook(&FlushForAccess);
}

std::optional<Recorder::LabelHit> Recorder::LookupLabel(std::uint64_t address, std::size_t bytes, std::uint64_t afterStamp, LabelRefusal* refusal) {
    std::lock_guard tableLock(labelTableMutex);
    if (labelTableOwner == nullptr) return std::nullopt;
    return labelTableOwner->lookupLabel(address, bytes, afterStamp, refusal);
}

bool Recorder::WideLabelIn(std::uint64_t address, std::size_t bytes) {
    std::lock_guard tableLock(labelTableMutex);
    return labelTableOwner != nullptr && labelTableOwner->wideLabelInLocked(address, bytes);
}

bool Recorder::wideLabelInLocked(std::uint64_t address, std::size_t bytes) const {
    if (wideLabels.empty() || bytes == 0) return false;
    const auto end = address + bytes;
    for (auto it = wideLabels.lower_bound(address >= wideLabelBytes ? address - wideLabelBytes + 1 : 0); it != wideLabels.end() && it->first < end; ++it) {
        if (it->second > address) return true;
    }
    return false;
}

std::optional<std::uint64_t> Recorder::LookupLabelValue(std::uint64_t address, std::size_t bytes, std::uint64_t afterStamp) {
    const auto hit = LookupLabel(address, bytes, afterStamp);
    if (!hit.has_value()) return std::nullopt;
    return hit->value;
}

bool Recorder::LateTrust() {
    return LateTrustEnabled();
}

Recorder::LateStatistics Recorder::LateCounts() {
    return lateCounts;
}

void Recorder::CloseLabelGroup(std::uint64_t trackerGeneration) {
    if (LabelGroupDwords().empty()) return;
    auto group = std::move(LabelGroupDwords());
    LabelGroupDwords().clear();
    if (trackerGeneration == 0) return;
    std::lock_guard tableLock(labelTableMutex);
    if (labelTableOwner == nullptr) return;
    auto& recorded = labelTableOwner->labels;
    for (const auto& [dword, stamp] : group) {
        // Only an entry still ours (stamps are unique): a later note of the dword has its own group.
        // And only while its batch is unsubmitted: a submitted one (a drain or APS5_LABEL_SUBMIT_NOW
        // inside the group) may have landed the value already, and a CPU store between that and
        // this close is not newer than the generation.
        const auto found = recorded.find(dword);
        if (found != recorded.end() && found->second.stamp == stamp && found->second.batch != nullptr && !found->second.batch->submitted) found->second.generation = trackerGeneration;
    }
    // A poller that refused the group as unclosed re-consults the table on the next generation.
    writeGeneration.fetch_add(1, std::memory_order_release);
}

void Recorder::NoteQueuedLabel(std::uint64_t address, std::span<const std::byte> bytes, std::uint64_t stamp, std::uint32_t queue) {
    if (bytes.size() < 4 || address % 4 != 0) return;
    // The range before the table: the hook covers the group whether or not a table exists to
    // enter it in (no owner: the callback records it outright, by a CPU store when need be).
    QueuedLabelRanges().emplace_back(address, address + bytes.size());
    queuedLabelsNoted.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard tableLock(labelTableMutex);
    if (labelTableOwner == nullptr) return;
    auto& recorded = labelTableOwner->labels;
    auto& table = SeparateQueuedLabels() ? labelTableOwner->queuedLabels : recorded;
    for (std::size_t offset = 0; offset + 4 <= bytes.size(); offset += 4) {
        std::uint32_t value = 0;
        std::memcpy(&value, bytes.data() + offset, 4);
        if (const auto found = recorded.find(address + offset); found != recorded.end() && found->second.batch != nullptr) queuedLabelsOverRecorded.fetch_add(1, std::memory_order_relaxed);
        table.insert_or_assign(address + offset, LabelEntry{value, queue, stamp, nullptr});
    }
    labelTableOwner->recordedLabels.store(recorded.size(), std::memory_order_relaxed);
}

void Recorder::ForgetQueuedLabels() {
    if (QueuedLabelRanges().empty()) return;
    auto ranges = std::move(QueuedLabelRanges());
    QueuedLabelRanges().clear();
    std::lock_guard tableLock(labelTableMutex);
    if (labelTableOwner == nullptr) return;
    auto& recorded = labelTableOwner->labels;
    auto& queued = labelTableOwner->queuedLabels;
    const auto tag = GuestMemory::GpuLockThreadTag();
    for (const auto& [begin, end] : ranges) {
        for (auto dword = begin; dword + 4 <= end; dword += 4) {
            if (const auto own = queued.find(dword); own != queued.end() && own->second.queue == tag) queued.erase(own);
            const auto found = recorded.find(dword);
            if (found != recorded.end() && found->second.batch == nullptr) recorded.erase(found);
        }
    }
    labelTableOwner->recordedLabels.store(recorded.size(), std::memory_order_relaxed);
}

void Recorder::SetQueuedLabelRecorder(void (*recorder)()) {
    queuedLabelRecorder.store(recorder, std::memory_order_release);
}

Recorder::StoreStatistics Recorder::StoreCounts() {
    return StoreStatistics{storeCount.load(std::memory_order_relaxed), storeRuns.load(std::memory_order_relaxed), storesJoined.load(std::memory_order_relaxed), storesReplaced.load(std::memory_order_relaxed), storeWawBarriers.load(std::memory_order_relaxed), storeJoinsRefused.load(std::memory_order_relaxed), queuedLabelsNoted.load(std::memory_order_relaxed), queuedLabelsOverRecorded.load(std::memory_order_relaxed), queuedLabelHits.load(std::memory_order_relaxed), queuedLabelHookRecords.load(std::memory_order_relaxed), queuedLabelHookInCompletion.load(std::memory_order_relaxed), keyStoreCount.load(std::memory_order_relaxed), keyStoreRuns.load(std::memory_order_relaxed), keyStoreRunsForWriter.load(std::memory_order_relaxed), keyStoresJoined.load(std::memory_order_relaxed), storeRunsAtSubmit.load(std::memory_order_relaxed), storeRunsForced.load(std::memory_order_relaxed)};
}

std::uint64_t Recorder::ThreadHookWaits() {
    return hookRealWaits;
}

bool Recorder::SnapshotWriteOverlaps(std::uint64_t address, std::size_t bytes) {
    return AgcDriver::Graphics::SnapshotOverlaps(address, bytes);
}

std::shared_ptr<const Recorder::WriteRanges> Recorder::PendingWriteSnapshot() {
    return pendingWrites.load(std::memory_order_acquire);
}

bool Recorder::SnapshotOverlaps(const WriteRanges* snapshot, std::uint64_t address, std::size_t bytes) {
    return AgcDriver::Graphics::SnapshotOverlaps(snapshot, address, bytes);
}

void Recorder::CountSync(int source, const void* site) {
    if (source < 0 || source >= 5) return;
    ++syncCounts[source];
    announcedSource = source;
    announcedSite = site;
}

void Recorder::AnnounceSyncSite(const void* site) {
    announcedSite = site;
}

double Recorder::ThreadWaitedMs() {
    return threadWaitedMs;
}

std::uint64_t Recorder::ReapsWithWork() {
    return holdCounters.reapsWithWork;
}

namespace {

struct DispatchOrder {
    std::uint32_t queueKey = 0;
    bool unordered = false;
};

thread_local DispatchOrder nextDispatchOrder;

std::array<std::atomic<std::uint64_t>, Recorder::DeferredFlushSites> deferredFlushes{};

// Batched staging and lost-overlap counts (Recorder::BatchedStagingCounts).
struct BatchedCounters {
    std::atomic<std::uint64_t> splits{0}, preludes{0}, preludeCopies{0}, pristineCopies{0}, mergedCopyBacks{0}, copyBackConflicts{0};
    std::atomic<std::uint64_t> lostNoRun{0}, lostOtherQueue{0}, lostRenderPass{0}, lostStoreRun{0}, lostOwner{0};
};
BatchedCounters batchedCounters;
std::mutex runCloseMutex;
std::map<std::tuple<std::string, std::size_t, std::uint32_t, std::uint32_t>, std::uint64_t> runCloses;
std::map<std::uint32_t, std::array<std::uint64_t, 3>> overlapByRing;
std::array<std::uint64_t, 12> runConflicts{};
std::uint64_t runJoinsChecked = 0, runJoinsConflicting = 0;
std::map<std::tuple<std::uint64_t, std::uint64_t, int>, std::uint64_t> runConflictPairs;
std::array<std::uint64_t, 3> owedCopyBacks{};
std::atomic<std::uint64_t> atomicGuardRefusals{0}, owedRunsClosed{0}, stagedReadRefusals{0}, rangeRefusals{0}, rangeConflictsUnchecked{0}, runDeferredCount{0}, runJoinedCount{0};
bool DrawOrGpuProfiled();
constexpr bool CopiedAtomic(std::uint64_t flags) {
    return (flags & (Recorder::RunAccessCopied | Recorder::RunAccessAtomic)) == (Recorder::RunAccessCopied | Recorder::RunAccessAtomic);
}

}

std::array<std::uint64_t, Recorder::DeferredFlushSites> Recorder::DeferredFlushCounts() {
    std::array<std::uint64_t, DeferredFlushSites> counts{};
    for (std::size_t site = 0; site < DeferredFlushSites; ++site) counts[site] = deferredFlushes[site].load(std::memory_order_relaxed);
    return counts;
}

bool Recorder::DispatchOverlapEnabled() {
    return !RuntimeSwitches::Set(RuntimeSwitch::NoDispatchOverlap);
}

bool Recorder::BatchedStagingEnabled() {
    return !RuntimeSwitches::Set(RuntimeSwitch::NoBatchedStaging);
}

bool Recorder::StagedOverlapEnabled() {
    return !RuntimeSwitches::Set(RuntimeSwitch::NoStagedOverlap);
}

void Recorder::NoteRunAccess(std::uint64_t program, std::span<const std::array<std::uint64_t, 3>> accesses) {
    if (open == nullptr || open->deferredDispatchQueue == 0) return;
    for (const auto& access : accesses) {
        open->runAccess.push_back({access[0], access[1], access[2], program});
        if (CopiedAtomic(access[2])) open->runCopiedAtomic.emplace_back(access[0], access[1]);
    }
}

bool Recorder::RunAtomicConflict(std::span<const std::array<std::uint64_t, 3>> accesses) const {
    if (open == nullptr || open->deferredDispatchQueue == 0 || accesses.empty()) return false;
    const auto overlaps = [](std::uint64_t begin, std::uint64_t end, std::uint64_t otherBegin, std::uint64_t otherEnd) { return begin < otherEnd && otherBegin < end; };
    bool conflict = false;
    const bool atomicGuard = !RuntimeSwitches::Set(RuntimeSwitch::NoRunAtomicGuard);
    for (const auto& access : accesses) {
        if (!atomicGuard) break;
        if (conflict) break;
        for (const auto& [begin, end] : open->runCopiedAtomic) {
            if (!overlaps(access[0], access[1], begin, end)) continue;
            conflict = true;
            break;
        }
        if (conflict || !CopiedAtomic(access[2])) continue;
        for (const auto& member : open->runAccess) {
            if ((member[2] & RunAccessImage) != 0) continue;
            if (!overlaps(access[0], access[1], member[0], member[1])) continue;
            conflict = true;
            break;
        }
    }
    if (conflict) {
        atomicGuardRefusals.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    if (RuntimeSwitches::Set(RuntimeSwitch::NoRunStagedReadGuard)) return false;
    for (const auto& access : accesses) {
        if ((access[2] & (RunAccessWritten | RunAccessImage)) != 0) continue;
        for (const auto& member : open->runAccess) {
            if ((member[2] & RunAccessImage) != 0) continue;
            if ((member[2] & RunAccessWritten) == 0 || ((access[2] | member[2]) & RunAccessCopied) == 0) continue;
            if (!overlaps(access[0], access[1], member[0], member[1])) continue;
            stagedReadRefusals.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }
    return false;
}

bool Recorder::RunRangeConflict(std::span<const std::array<std::uint64_t, 3>> accesses) const {
    if (open == nullptr || open->deferredDispatchQueue == 0) return false;
    bool conflict = false;
    for (const auto& access : accesses) {
        for (const auto& member : open->runAccess) {
            if (((access[2] ^ member[2]) & RunAccessImage) != 0) continue;
            if (!(access[0] < member[1] && member[0] < access[1])) continue;
            if (((access[2] | member[2]) & RunAccessWritten) == 0) continue;
            conflict = true;
            break;
        }
        if (conflict) break;
    }
    if (!conflict) return false;
    if (RuntimeSwitches::Set(RuntimeSwitch::NoOverlapRangeCheck)) {
        rangeConflictsUnchecked.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    rangeRefusals.fetch_add(1, std::memory_order_relaxed);
    return true;
}

std::array<std::uint64_t, 2> Recorder::RangeCheckCounts() {
    return {rangeRefusals.load(std::memory_order_relaxed), rangeConflictsUnchecked.load(std::memory_order_relaxed)};
}

void Recorder::CheckRunConflicts(std::uint64_t program, std::span<const std::array<std::uint64_t, 3>> accesses) const {
    if (open == nullptr || open->deferredDispatchQueue == 0) return;
    std::lock_guard lock(runCloseMutex);
    ++runJoinsChecked;
    bool any = false;
    for (const auto& joiner : accesses) {
        for (const auto& member : open->runAccess) {
            if (((joiner[2] | member[2]) & RunAccessImage) != 0) continue;
            if (!(joiner[0] < member[1] && member[0] < joiner[1])) continue;
            const bool joinerWrites = (joiner[2] & RunAccessWritten) != 0;
            const bool memberWrites = (member[2] & RunAccessWritten) != 0;
            if (!joinerWrites && !memberWrites) continue;
            const int kind = joinerWrites && memberWrites ? 0 : memberWrites ? 1 : 2;
            const auto both = joiner[2] | member[2];
            ++runConflicts[static_cast<std::size_t>(kind * 4 + ((both & RunAccessCopied) != 0 ? 2 : 0) + ((both & RunAccessAtomic) != 0 ? 1 : 0))];
            const int detail = kind * 4 + ((joiner[2] & RunAccessCopied) != 0 ? 2 : 0) + ((member[2] & RunAccessCopied) != 0 ? 1 : 0);
            ++runConflictPairs[{member[3], program, detail}];
            any = true;
        }
    }
    if (any) ++runJoinsConflicting;
}

std::string Recorder::RunConflictReport() {
    static constexpr std::array<const char*, 3> kinds{"WW", "RAW", "WAR"};
    std::lock_guard lock(runCloseMutex);
    char head[512];
    std::snprintf(head, sizeof(head), "[run-conflicts] (cumulative) joins checked %llu, with an overlapping access %llu; by kind (plain/atomic/copied/copied+atomic):", static_cast<unsigned long long>(runJoinsChecked), static_cast<unsigned long long>(runJoinsConflicting));
    std::string text = head;
    for (std::size_t kind = 0; kind < kinds.size(); ++kind) {
        char row[128];
        std::snprintf(row, sizeof(row), " %s %llu/%llu/%llu/%llu", kinds[kind], static_cast<unsigned long long>(runConflicts[kind * 4]), static_cast<unsigned long long>(runConflicts[kind * 4 + 1]), static_cast<unsigned long long>(runConflicts[kind * 4 + 2]), static_cast<unsigned long long>(runConflicts[kind * 4 + 3]));
        text += row;
    }
    std::vector<std::pair<std::tuple<std::uint64_t, std::uint64_t, int>, std::uint64_t>> pairs(runConflictPairs.begin(), runConflictPairs.end());
    std::sort(pairs.begin(), pairs.end(), [](const auto& left, const auto& right) { return left.second > right.second; });
    text += "; top (member, joiner, kind, joiner copied, member copied):";
    for (std::size_t index = 0; index < pairs.size() && index < 16; ++index) {
        const auto& [key, count] = pairs[index];
        const auto& [member, joiner, detail] = key;
        char row[160];
        std::snprintf(row, sizeof(row), " 0x%llx 0x%llx %s%s%s %llu;", static_cast<unsigned long long>(member), static_cast<unsigned long long>(joiner), kinds[static_cast<std::size_t>(detail / 4)], (detail & 2) != 0 ? " Jc" : "", (detail & 1) != 0 ? " Mc" : "", static_cast<unsigned long long>(count));
        text += row;
    }
    return text;
}

void Recorder::NoteOwedCopyBack(const void* owner) {
    std::size_t where = 2;
    for (int lane = 0; lane < 2; ++lane) {
        const auto* batch = lanes[static_cast<std::size_t>(lane)].get();
        if (batch == nullptr || batch->deferredDispatchQueue == 0) continue;
        if (std::find(batch->deferredRun.begin(), batch->deferredRun.end(), owner) == batch->deferredRun.end()) continue;
        where = lane == currentLane() ? 0 : 1;
    }
    std::lock_guard lock(runCloseMutex);
    ++owedCopyBacks[where];
}

bool Recorder::CloseRunOwing(const void* owner, std::source_location where) {
    if (RuntimeSwitches::Set(RuntimeSwitch::NoOwedRunClose)) return false;
    GuestMemory::AssertGpuLockHeld("Recorder::CloseRunOwing");
    const int lane = currentLane();
    bool closed = false;
    for (int holder = 0; holder < 2; ++holder) {
        const auto* batch = lanes[static_cast<std::size_t>(holder)].get();
        if (batch == nullptr || batch->deferredDispatchQueue == 0) continue;
        if (std::find(batch->deferredRun.begin(), batch->deferredRun.end(), owner) == batch->deferredRun.end()) continue;
        if (holder == lane) flushDeferredDispatch(0, where);
        else switchEdge(holder, lane);
        closed = true;
    }
    if (closed) owedRunsClosed.fetch_add(1, std::memory_order_relaxed);
    return closed;
}

std::string Recorder::OwedCopyBackReport() {
    std::lock_guard lock(runCloseMutex);
    char text[512];
    std::snprintf(text, sizeof(text), "[run-owed] (cumulative) reused builds whose previous use still owed copy-backs: run on this lane %llu, on the other lane %llu, no open run %llu; runs closed for them %llu (APS5_NO_OWED_RUN_CLOSE %s); joins refused by the atomic guard %llu (APS5_NO_RUN_ATOMIC_GUARD %s), by the staged read guard %llu (APS5_NO_RUN_STAGED_READ_GUARD %s)", static_cast<unsigned long long>(owedCopyBacks[0]), static_cast<unsigned long long>(owedCopyBacks[1]), static_cast<unsigned long long>(owedCopyBacks[2]), static_cast<unsigned long long>(owedRunsClosed.load()), RuntimeSwitches::Set(RuntimeSwitch::NoOwedRunClose) ? "set" : "unset", static_cast<unsigned long long>(atomicGuardRefusals.load()), RuntimeSwitches::Set(RuntimeSwitch::NoRunAtomicGuard) ? "set" : "unset", static_cast<unsigned long long>(stagedReadRefusals.load()), RuntimeSwitches::Set(RuntimeSwitch::NoRunStagedReadGuard) ? "set" : "unset");
    return text;
}

std::string Recorder::OverlapByRing() {
    std::string text;
    std::lock_guard lock(runCloseMutex);
    for (const auto& [queue, counts] : overlapByRing) {
        char row[128];
        std::snprintf(row, sizeof(row), "%s0x%x %llu overlapped / %llu no open run / %llu other", text.empty() ? "" : "; ", queue - 1u, static_cast<unsigned long long>(counts[0]), static_cast<unsigned long long>(counts[1]), static_cast<unsigned long long>(counts[2]));
        text += row;
    }
    return text;
}

std::vector<std::pair<std::string, std::uint64_t>> Recorder::RunCloseSites(std::size_t limit, std::uint32_t ring) {
    static constexpr std::array<const char*, DeferredFlushSites> paths{"commands", "draw pass", "key stores", "label store", "store run", "samples", "submit"};
    std::vector<std::pair<std::string, std::uint64_t>> sites;
    {
        std::lock_guard lock(runCloseMutex);
        for (const auto& [key, count] : runCloses) {
            const auto& [where, site, queue, thread] = key;
            if (ring != ~0u && queue - 1u != ring) continue;
            char text[256];
            std::snprintf(text, sizeof(text), "%s %s run 0x%x by 0x%x", where.c_str(), site < paths.size() ? paths[site] : "?", queue - 1u, thread);
            sites.emplace_back(text, count);
        }
    }
    std::sort(sites.begin(), sites.end(), [](const auto& left, const auto& right) { return left.second > right.second; });
    if (sites.size() > limit) sites.resize(limit);
    return sites;
}

Recorder::BatchedStagingStats Recorder::BatchedStagingCounts() {
    const auto& c = batchedCounters;
    constexpr auto relaxed = std::memory_order_relaxed;
    return {c.splits.load(relaxed), c.preludes.load(relaxed), c.preludeCopies.load(relaxed), c.pristineCopies.load(relaxed), c.mergedCopyBacks.load(relaxed), c.copyBackConflicts.load(relaxed), c.lostNoRun.load(relaxed), c.lostOtherQueue.load(relaxed), c.lostRenderPass.load(relaxed), c.lostStoreRun.load(relaxed), c.lostOwner.load(relaxed)};
}

VkCommandBuffer Recorder::beginChunk() {
    VkCommandBuffer commands = VK_NULL_HANDLE;
    const int chunkLane = currentLane();
    auto& chunks = spareChunks[static_cast<std::size_t>(chunkLane)];
    if (!chunks.empty()) {
        commands = chunks.back();
        chunks.pop_back();
    } else {
        VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocation.commandPool = poolOf(chunkLane);
        allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocation.commandBufferCount = 1;
        Check(context.Function<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers")(context.device, &allocation, &commands), "vkAllocateCommandBuffers recorder chunk");
    }
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    const auto result = function(beginCommandBuffer, "vkBeginCommandBuffer")(commands, &begin);
    if (result != VK_SUCCESS) {
        context.Function<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers")(context.device, poolOf(chunkLane), 1, &commands);
        Check(result, "vkBeginCommandBuffer recorder chunk");
    }
    NotePendingCommands(commands, currentLane());
    return commands;
}

VkCommandBuffer Recorder::SplitForRun() {
    Require(open != nullptr, "a run split has no batch");
    GuestMemory::AssertGpuLockHeld("Recorder::SplitForRun");
    // A query begun in the batch's command buffer must end in it (sample counting); an open render
    // pass or store run cannot span command buffers either (Commands() closed them).
    if (open->sampleActive || open->segmentActive || open->renderPass.open || open->run.open) return open->commands;
    sealPrelude();
    const auto next = beginChunk();
    const auto ended = function(endCommandBuffer, "vkEndCommandBuffer")(open->commands);
    if (ended != VK_SUCCESS) {
        context.Function<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers")(context.device, poolOf(currentLane()), 1, &next);
        Check(ended, "vkEndCommandBuffer recorder split");
    }
    open->chunks.push_back(open->commands);
    open->commands = next;
    open->prelude.armed = true;
    batchedCounters.splits.fetch_add(1, std::memory_order_relaxed);
    return next;
}

VkCommandBuffer Recorder::PreludeCommands() {
    if (open == nullptr || !open->prelude.armed || open->deferredDispatchQueue == 0) return VK_NULL_HANDLE;
    auto& prelude = open->prelude;
    if (prelude.commands == VK_NULL_HANDLE) {
        // Submitted right after the command buffer the split ended, before the run's dispatches:
        // ordered after everything before the run (its own first command), unordered with the
        // run's dispatches, as the title leaves the dispatches whose copies it takes.
        prelude.commands = beginChunk();
        open->chunks.push_back(prelude.commands);
        recordBarrier(prelude.commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        CountBarriers(CommandClass::StagingIn);
        batchedCounters.preludes.fetch_add(1, std::memory_order_relaxed);
    }
    batchedCounters.preludeCopies.fetch_add(1, std::memory_order_relaxed);
    return prelude.commands;
}

void Recorder::PreludePristine(VkBuffer shadow, VkBuffer pristine, VkDeviceSize bytes) {
    Require(open != nullptr && open->prelude.commands != VK_NULL_HANDLE, "a pristine copy has no prelude");
    open->prelude.pristine.push_back({shadow, pristine, bytes});
}

void Recorder::sealPrelude() {
    if (open == nullptr) return;
    auto& prelude = open->prelude;
    prelude.armed = false;
    if (prelude.commands == VK_NULL_HANDLE) return;
    const auto commands = std::exchange(prelude.commands, VK_NULL_HANDLE);
    if (!prelude.pristine.empty()) {
        // The pristine copies read the filled shadows (as recordGpuCopies' inline path does).
        recordBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        CountBarriers(CommandClass::StagingIn);
        for (const auto& copy : prelude.pristine) CopyBuffer(context, commands, copy.shadow, 0, copy.pristine, 0, copy.bytes);
        batchedCounters.pristineCopies.fetch_add(prelude.pristine.size(), std::memory_order_relaxed);
        prelude.pristine.clear();
    }
    // The copied bytes are visible to every stage of the run and after it (as the inline path's
    // trailing barrier), the pristine copies to the copy-backs' diff kernels.
    recordBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    CountBarriers(CommandClass::StagingIn);
    Check(function(endCommandBuffer, "vkEndCommandBuffer")(commands), "vkEndCommandBuffer recorder prelude");
}

bool Recorder::AfterRunWrite(std::uint64_t begin, std::uint64_t end) {
    Require(open != nullptr && open->afterRunMerging, "a merged copy-back outside a run's end");
    auto& written = open->afterRunWritten;
    const bool overlaps = std::any_of(written.begin(), written.end(), [&](const auto& range) { return begin < range.second && range.first < end; });
    if (overlaps) {
        written.clear();
        batchedCounters.copyBackConflicts.fetch_add(1, std::memory_order_relaxed);
    }
    written.emplace_back(begin, end);
    open->afterRunWrote = true;
    batchedCounters.mergedCopyBacks.fetch_add(1, std::memory_order_relaxed);
    return overlaps;
}

namespace {

struct HandoverCounters {
    std::atomic<std::uint64_t> deferred{0}, deferredBytes{0}, taken{0}, sameBuffer{0}, otherBuffer{0}, notCopiedBytes{0}, forwardedBytes{0}, merged{0}, mergedBytes{0}, landed{0}, landedBytes{0}, refreshed{0};
    std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(Recorder::HandoverMiss::Count)> misses{};
    std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(Recorder::DeferMiss::Count)> notDeferred{};
    std::atomic<std::uint64_t> verified{0}, verifySkipped{0}, inputDisagreements{0}, finalDisagreements{0};
};

AgcDriver::Mutex landingSiteMutex;
std::map<std::string, std::uint64_t> landingSites;

HandoverCounters& Handovers() {
    static HandoverCounters counters;
    return counters;
}

std::uint64_t WrittenBytes(const std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges) {
    std::uint64_t bytes = 0;
    for (const auto& [begin, end] : ranges) bytes += end - begin;
    return bytes;
}

void CompareHandover(const Recorder::HandoverVerify& verify) {
    const auto words = static_cast<std::size_t>((verify.end - verify.begin) / 4u);
    const auto load = [](const std::shared_ptr<Buffer>& buffer, std::size_t index) {
        std::uint32_t word = 0;
        std::memcpy(&word, buffer->Bytes().data() + index * 4u, 4);
        return word;
    };
    std::uint64_t input = 0;
    for (std::size_t index = 0; index < words; ++index) {
        const auto first = load(verify.first, index);
        if (first == load(verify.pristine, index) && load(verify.import, index) != first) ++input;
    }
    std::uint64_t final = 0;
    for (const auto& [from, to] : verify.written) {
        const auto alignedFrom = (from + 3u) & ~std::uint64_t{3};
        const auto alignedTo = to & ~std::uint64_t{3};
        for (auto at = alignedFrom; at < alignedTo; at += 4u) {
            const auto index = static_cast<std::size_t>((at - verify.begin) / 4u);
            const auto first = load(verify.first, index);
            const auto pristine = load(verify.pristine, index);
            const auto changedFirst = first != pristine;
            const auto oldInput = changedFirst ? first : load(verify.import, index);
            const auto result = load(verify.result, index);
            const auto oldFinal = result != oldInput ? result : (changedFirst ? first : load(verify.before, index));
            if (oldFinal != load(verify.after, index)) ++final;
        }
    }
    auto& counters = Handovers();
    counters.verified.fetch_add(1, std::memory_order_relaxed);
    counters.inputDisagreements.fetch_add(input, std::memory_order_relaxed);
    counters.finalDisagreements.fetch_add(final, std::memory_order_relaxed);
    if ((input != 0 || final != 0) && counters.inputDisagreements.load(std::memory_order_relaxed) + counters.finalDisagreements.load(std::memory_order_relaxed) <= 4096u) {
        std::fprintf(stderr, "[staging-handover] verify 0x%llx-0x%llx: %llu input dwords and %llu final dwords differ from the copy-back sequence\n", static_cast<unsigned long long>(verify.begin), static_cast<unsigned long long>(verify.end), static_cast<unsigned long long>(input), static_cast<unsigned long long>(final));
    }
}

}

bool Recorder::StagingDiffHandover() {
    return RuntimeSwitches::Set(RuntimeSwitch::StagingDiffHandover);
}

std::uint64_t Recorder::VerifyStagingHandover() {
    static const std::uint64_t every = [] {
        const char* value = std::getenv("APS5_VERIFY_STAGING_DIFF_HANDOVER");
        if (value == nullptr) return std::uint64_t{0};
        const std::uint64_t parsed = std::strtoull(value, nullptr, 10);
        return parsed != 0 ? parsed : std::uint64_t{1};
    }();
    return every;
}

Recorder::HandoverStatistics Recorder::HandoverCounts() {
    auto& counters = Handovers();
    HandoverStatistics statistics{};
    statistics.deferred = counters.deferred.load(std::memory_order_relaxed);
    statistics.deferredBytes = counters.deferredBytes.load(std::memory_order_relaxed);
    statistics.taken = counters.taken.load(std::memory_order_relaxed);
    statistics.sameBuffer = counters.sameBuffer.load(std::memory_order_relaxed);
    statistics.otherBuffer = counters.otherBuffer.load(std::memory_order_relaxed);
    statistics.notCopiedBytes = counters.notCopiedBytes.load(std::memory_order_relaxed);
    statistics.forwardedBytes = counters.forwardedBytes.load(std::memory_order_relaxed);
    statistics.merged = counters.merged.load(std::memory_order_relaxed);
    statistics.mergedBytes = counters.mergedBytes.load(std::memory_order_relaxed);
    statistics.landed = counters.landed.load(std::memory_order_relaxed);
    statistics.landedBytes = counters.landedBytes.load(std::memory_order_relaxed);
    statistics.refreshed = counters.refreshed.load(std::memory_order_relaxed);
    for (std::size_t index = 0; index < statistics.misses.size(); ++index) statistics.misses[index] = counters.misses[index].load(std::memory_order_relaxed);
    for (std::size_t index = 0; index < statistics.notDeferred.size(); ++index) statistics.notDeferred[index] = counters.notDeferred[index].load(std::memory_order_relaxed);
    statistics.verified = counters.verified.load(std::memory_order_relaxed);
    statistics.verifySkipped = counters.verifySkipped.load(std::memory_order_relaxed);
    statistics.inputDisagreements = counters.inputDisagreements.load(std::memory_order_relaxed);
    statistics.finalDisagreements = counters.finalDisagreements.load(std::memory_order_relaxed);
    return statistics;
}

void Recorder::CountHandover(bool sameBuffer, std::uint64_t bytes) {
    auto& counters = Handovers();
    counters.taken.fetch_add(1, std::memory_order_relaxed);
    (sameBuffer ? counters.sameBuffer : counters.otherBuffer).fetch_add(1, std::memory_order_relaxed);
    (sameBuffer ? counters.notCopiedBytes : counters.forwardedBytes).fetch_add(bytes, std::memory_order_relaxed);
}

void Recorder::CountHandoverMiss(HandoverMiss reason) {
    Handovers().misses[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
}

void Recorder::CountDeferMiss(DeferMiss reason) {
    Handovers().notDeferred[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
}

void Recorder::CountVerifySkipped() {
    Handovers().verifySkipped.fetch_add(1, std::memory_order_relaxed);
}

const char* Recorder::HandoverMissName(HandoverMiss reason) {
    constexpr std::array<const char*, static_cast<std::size_t>(HandoverMiss::Count)> names{"range", "written", "region", "reach", "storage", "run", "early", "late"};
    return names[static_cast<std::size_t>(reason)];
}

const char* Recorder::DeferMissName(DeferMiss reason) {
    constexpr std::array<const char*, static_cast<std::size_t>(DeferMiss::Count)> names{"merging", "lease", "resident", "overlay", "no-diff", "unaligned", "validate"};
    return names[static_cast<std::size_t>(reason)];
}

void Recorder::DeferCopyBack(StagedCopyBack entry) {
    GuestMemory::AssertGpuLockHeld("Recorder::DeferCopyBack");
    Require(entry.shadow != nullptr && entry.pristine != nullptr && !entry.written.empty() && entry.targetAddress != 0, "a deferred copy-back has no shadow, pristine copy, written range or target address");
    ensureOpen();
    Keep(entry.shadow);
    Keep(entry.pristine);
    auto& counters = Handovers();
    counters.deferred.fetch_add(1, std::memory_order_relaxed);
    counters.deferredBytes.fetch_add(WrittenBytes(entry.written), std::memory_order_relaxed);
    entry.claim = 0;
    entry.dispatched = false;
    open->copyBacks.push_back(std::move(entry));
}

bool Recorder::PendingCopyBackOverlaps(std::uint64_t address, std::size_t bytes) const {
    if (open == nullptr || bytes == 0) return false;
    const auto end = address + bytes;
    return std::any_of(open->copyBacks.begin(), open->copyBacks.end(), [&](const StagedCopyBack& held) { return address < held.end && held.begin < end; });
}

Recorder::StagedCopyBack* Recorder::PendingCopyBack(std::uint64_t begin, std::uint64_t end, VkBuffer target, std::uint64_t targetBase) {
    if (open == nullptr) return nullptr;
    for (auto& held : open->copyBacks) {
        if (held.claim == 0 && held.begin == begin && held.end == end && held.target == target && held.targetBase == targetBase) return &held;
    }
    return nullptr;
}

Recorder::StagedCopyBack* Recorder::ClaimedCopyBack(std::uint64_t token, std::uint64_t begin, std::uint64_t end) {
    if (open == nullptr || token == 0) return nullptr;
    for (auto& held : open->copyBacks) {
        if (held.claim == token && held.begin == begin && held.end == end) return &held;
    }
    return nullptr;
}

void Recorder::ReleaseClaims(std::uint64_t token) {
    if (open == nullptr || token == 0) return;
    for (auto& held : open->copyBacks) {
        if (held.claim != token) continue;
        held.claim = 0;
        held.dispatched = false;
        if (held.verify != nullptr) {
            held.verify.reset();
            CountVerifySkipped();
        }
    }
}

void Recorder::MarkClaimsDispatched(std::uint64_t token) {
    if (open == nullptr || token == 0) return;
    for (auto& held : open->copyBacks) {
        if (held.claim == token) held.dispatched = true;
    }
}

std::vector<Recorder::StagedCopyBack> Recorder::TakeClaims(std::uint64_t token) {
    std::vector<StagedCopyBack> taken;
    if (open == nullptr || token == 0) return taken;
    auto& pending = open->copyBacks;
    const auto kept = std::stable_partition(pending.begin(), pending.end(), [&](const StagedCopyBack& held) { return held.claim != token; });
    taken.assign(std::make_move_iterator(kept), std::make_move_iterator(pending.end()));
    pending.erase(kept, pending.end());
    auto& counters = Handovers();
    for (const auto& held : taken) {
        counters.merged.fetch_add(1, std::memory_order_relaxed);
        counters.mergedBytes.fetch_add(WrittenBytes(held.written), std::memory_order_relaxed);
    }
    return taken;
}

void Recorder::flushCopyBacks(const std::source_location& where) {
    if (open == nullptr || open->copyBacks.empty() || open->landingCopyBacks || keptClaims[static_cast<std::size_t>(currentLane())] == KeepAllClaims) return;
    NoteLandingSite(where);
    LandCopyBacks();
}

void Recorder::NoteLandingSite(const std::source_location& where) {
    if (open == nullptr || open->copyBacks.empty()) return;
    std::string_view file = where.file_name();
    if (const auto slash = file.find_last_of("/\\"); slash != std::string_view::npos) file.remove_prefix(slash + 1);
    std::lock_guard lock(landingSiteMutex);
    landingSites[std::string(file) + ":" + std::to_string(where.line())] += open->copyBacks.size();
}

std::string Recorder::TakeLandingSites(std::size_t limit) {
    std::vector<std::pair<std::uint64_t, std::string>> sorted;
    {
        std::lock_guard lock(landingSiteMutex);
        for (const auto& [site, count] : landingSites) sorted.emplace_back(count, site);
        landingSites.clear();
    }
    std::sort(sorted.rbegin(), sorted.rend());
    std::string text;
    for (std::size_t index = 0; index < sorted.size() && index < limit; ++index) text += (text.empty() ? "" : ", ") + sorted[index].second + " " + std::to_string(sorted[index].first);
    return text;
}

void Recorder::LandCopyBacks(VkAccessFlags* coveredAccess) {
    if (open == nullptr || open->copyBacks.empty() || open->landingCopyBacks) return;
    auto& pending = open->copyBacks;
    std::vector<StagedCopyBack> landing;
    const auto kept = keptClaims[static_cast<std::size_t>(currentLane())];
    if (kept == 0 || kept == KeepAllClaims) {
        landing = std::move(pending);
        pending.clear();
    } else {
        const auto held = std::stable_partition(pending.begin(), pending.end(), [&](const StagedCopyBack& entry) { return entry.claim != 0 && entry.claim == kept; });
        landing.assign(std::make_move_iterator(held), std::make_move_iterator(pending.end()));
        pending.erase(held, pending.end());
    }
    landCopyBacks(std::move(landing), coveredAccess);
}

void Recorder::landCopyBacks(std::vector<StagedCopyBack> landing, VkAccessFlags* coveredAccess) {
    if (landing.empty()) return;
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    struct Landing {
        Batch& batch;
        explicit Landing(Batch& landingBatch) : batch(landingBatch) { batch.landingCopyBacks = true; }
        ~Landing() { batch.landingCopyBacks = false; }
    } guard{*open};
    if (open->renderPass.open) endOpenRenderPass();
    const auto commands = open->commands;
    const auto timing = beginTiming(ClassKey(CommandClass::StagingOut));
    const VkAccessFlags covered = coveredAccess != nullptr ? *coveredAccess : open->coveredAccess;
    constexpr BarrierMask leading{VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT};
    if (!ElideCovered(CommandClass::StagingOut, leading, covered)) {
        recordBarrier(commands, leading.srcStage, leading.dstStage, leading.srcAccess, leading.dstAccess);
        CountBarriers(CommandClass::StagingOut);
    }
    auto& counters = Handovers();
    for (auto& entry : landing) {
        if (entry.claim == 0 || entry.verify == nullptr) continue;
        entry.verify.reset();
        CountVerifySkipped();
    }
    for (const auto& entry : landing) {
        if (entry.verify == nullptr) continue;
        CopyBuffer(context, commands, entry.shadow->Handle(), 0, entry.verify->result->Handle(), 0, entry.end - entry.begin);
        CopyBuffer(context, commands, entry.target, entry.begin - entry.targetBase, entry.verify->before->Handle(), 0, entry.end - entry.begin);
    }
    std::vector<std::pair<std::uint64_t, std::uint64_t>> landed;
    bool diffed = false;
    bool refresh = false;
    std::uint64_t bytes = 0;
    for (const auto& entry : landing) {
        if (std::any_of(landed.begin(), landed.end(), [&](const auto& range) { return entry.begin < range.second && range.first < entry.end; })) {
            recordBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
            CountBarriers(CommandClass::StagingOut);
            landed.clear();
        }
        for (const auto& [from, to] : entry.written) {
            Checkpoint(commands, CheckpointKind::CopyBack, from);
            const auto alignedFrom = (from + 3u) & ~std::uint64_t{3};
            const auto alignedTo = to & ~std::uint64_t{3};
            bool whole = true;
            if (alignedFrom < alignedTo && (alignedTo - alignedFrom) / 4u <= std::numeric_limits<std::uint32_t>::max()) {
                const auto at = alignedFrom - entry.begin;
                if (RecordStagingDiff(commands, entry.shadow->DeviceAddress() + at, entry.pristine->DeviceAddress() + at, entry.targetAddress + (alignedFrom - entry.targetBase), static_cast<std::uint32_t>((alignedTo - alignedFrom) / 4u), profile)) {
                    diffed = true;
                    whole = false;
                    if (from < alignedFrom) CopyBuffer(context, commands, entry.shadow->Handle(), from - entry.begin, entry.target, from - entry.targetBase, alignedFrom - from);
                    if (alignedTo < to) CopyBuffer(context, commands, entry.shadow->Handle(), alignedTo - entry.begin, entry.target, alignedTo - entry.targetBase, to - alignedTo);
                }
            }
            if (whole) CopyBuffer(context, commands, entry.shadow->Handle(), from - entry.begin, entry.target, from - entry.targetBase, to - from);
            bytes += to - from;
        }
        Keep(entry.shadow);
        Keep(entry.pristine);
        landed.emplace_back(entry.begin, entry.end);
        if (entry.claim != 0) {
            refresh = true;
            CountHandoverMiss(entry.dispatched ? HandoverMiss::Late : HandoverMiss::Early);
        }
    }
    if (refresh) {
        recordBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        CountBarriers(CommandClass::StagingOut);
        for (const auto& entry : landing) {
            if (entry.claim == 0) continue;
            for (const auto& [from, to] : entry.written) CopyBuffer(context, commands, entry.shadow->Handle(), from - entry.begin, entry.pristine->Handle(), from - entry.begin, to - from);
            counters.refreshed.fetch_add(1, std::memory_order_relaxed);
        }
    }
    constexpr VkAccessFlags copiedAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    recordBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT | (diffed ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : 0u), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | (diffed ? VK_ACCESS_SHADER_WRITE_BIT : 0u), copiedAccess);
    CountBarriers(CommandClass::StagingOut);
    for (auto& entry : landing) {
        if (entry.verify == nullptr) continue;
        CopyBuffer(context, commands, entry.target, entry.begin - entry.targetBase, entry.verify->after->Handle(), 0, entry.end - entry.begin);
        FinishHandoverVerify(commands, std::move(entry.verify), entry, true);
    }
    if (coveredAccess != nullptr) *coveredAccess = copiedAccess;
    else open->coveredAccess = copiedAccess;
    EndGpuTiming(timing, bytes);
    counters.landed.fetch_add(landing.size(), std::memory_order_relaxed);
    counters.landedBytes.fetch_add(bytes, std::memory_order_relaxed);
}

void Recorder::FinishHandoverVerify(VkCommandBuffer commands, std::shared_ptr<HandoverVerify> verify, const StagedCopyBack& entry, bool landed) {
    static_cast<void>(commands);
    if (verify == nullptr) return;
    if (!landed) {
        CountVerifySkipped();
        return;
    }
    verify->written = entry.written;
    Keep(verify->import);
    Keep(verify->first);
    Keep(verify->pristine);
    Keep(verify->result);
    Keep(verify->before);
    Keep(verify->after);
    OnComplete([verify] { CompareHandover(*verify); });
}

void Recorder::SetDispatchOrder(std::uint32_t queueKey, bool unordered) {
    nextDispatchOrder = {queueKey, unordered};
}

std::uint32_t Recorder::PeekUnorderedDispatch() {
    return nextDispatchOrder.unordered ? nextDispatchOrder.queueKey : 0u;
}

std::uint32_t Recorder::TakeDispatchOrder(bool& unordered) {
    const auto order = std::exchange(nextDispatchOrder, DispatchOrder{});
    unordered = order.unordered;
    return order.queueKey;
}

void Recorder::flushDeferredDispatch(std::size_t site, const std::source_location& where) {
    if (open == nullptr || open->deferredDispatchQueue == 0) return;
    if (DrawOrGpuProfiled()) {
        std::string_view file = where.file_name();
        if (const auto slash = file.find_last_of("/\\"); slash != std::string_view::npos) file.remove_prefix(slash + 1);
        std::lock_guard lock(runCloseMutex);
        ++runCloses[{std::string(file) + ":" + std::to_string(where.line()), site, open->deferredDispatchQueue, GuestMemory::GpuLockThreadTag()}];
    }
    open->deferredDispatchQueue = 0;
    open->deferredRun.clear();
    open->runAccess.clear();
    open->runCopiedAtomic.clear();
    auto after = std::move(open->afterRun);
    open->afterRun.clear();
    deferredFlushes[site].fetch_add(1, std::memory_order_relaxed);
    // The trailing barrier recordDispatch (VulkanDevice.cpp) leaves out of an overlapping run.
    constexpr VkAccessFlags dispatchedAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
    recordBarrier(open->commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT, dispatchedAccess);
    CountBarriers(CommandClass::DispatchTrailing);
    open->coveredAccess = dispatchedAccess;
    // The run's prelude takes no more copies: what follows is no longer unordered with them.
    sealPrelude();
    // The run's staged copy-backs, after every dispatch of it finished; with batched staging they
    // share one trailing barrier (AfterRunMerging).
    const bool merge = BatchedStagingEnabled() && !BarrierValidate() && after.size() > 1;
    open->afterRunMerging = merge;
    open->afterRunWrote = false;
    open->afterRunWritten.clear();
    struct EndMerge {
        Recorder& recorder;
        ~EndMerge() {
            if (recorder.open != nullptr) recorder.open->afterRunMerging = false;
        }
    } endMerge{*this};
    for (auto& work : after) work(*this);
    if (merge && open->afterRunWrote) {
        // As each copy-back's own: visible to everything recorded after and to the host.
        constexpr VkAccessFlags copiedAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        recordBarrier(open->commands, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, copiedAccess);
        CountBarriers(CommandClass::StagingOut);
        open->coveredAccess = copiedAccess;
    }
    open->afterRunWritten.clear();
}

VkCommandBuffer Recorder::RunCommands(std::uint32_t queueKey, const void* owner, bool& inRun, VkAccessFlags* coveredAccess, std::span<const std::array<std::uint64_t, 3>> accesses) {
    inRun = queueKey != 0 && open != nullptr && open->edgeOwed == 0 && open->deferredDispatchQueue == queueKey && !open->renderPass.open && !open->run.open && std::find(open->deferredRun.begin(), open->deferredRun.end(), owner) == open->deferredRun.end() && !RunAtomicConflict(accesses) && !RunRangeConflict(accesses);
    if (!inRun) return Commands(coveredAccess);
    GuestMemory::AssertGpuLockHeld("Recorder::RunCommands");
    if (coveredAccess != nullptr) *coveredAccess = 0;
    return open->commands;
}

void Recorder::AfterRun(std::function<void(Recorder&)> work) {
    Require(RunOpen(), "work after a dispatch run without an open run");
    open->afterRun.push_back(std::move(work));
}

VkCommandBuffer Recorder::OverlapCommands(std::uint32_t queueKey, std::span<const void* const> owners, VkAccessFlags* coveredAccess, bool& overlapped, std::span<const std::array<std::uint64_t, 3>> accesses) {
    overlapped = queueKey != 0 && open != nullptr && open->edgeOwed == 0 && open->deferredDispatchQueue == queueKey && !open->renderPass.open && !open->run.open && std::none_of(owners.begin(), owners.end(), [&](const void* owner) { return std::find(open->deferredRun.begin(), open->deferredRun.end(), owner) != open->deferredRun.end(); }) && !RunAtomicConflict(accesses) && !RunRangeConflict(accesses);
    if (queueKey != 0 && DrawOrGpuProfiled()) {
        std::lock_guard lock(runCloseMutex);
        ++overlapByRing[queueKey][overlapped ? 0 : open == nullptr || open->deferredDispatchQueue == 0 ? 1 : 2];
    }
    if (!overlapped && queueKey != 0 && DrawOrGpuProfiled()) {
        auto& c = batchedCounters;
        auto& counter = open == nullptr || open->deferredDispatchQueue == 0 ? c.lostNoRun : open->deferredDispatchQueue != queueKey ? c.lostOtherQueue : open->renderPass.open ? c.lostRenderPass : open->run.open ? c.lostStoreRun : c.lostOwner;
        counter.fetch_add(1, std::memory_order_relaxed);
    }
    if (!overlapped) return Commands(coveredAccess);
    GuestMemory::AssertGpuLockHeld("Recorder::OverlapCommands");
    if (coveredAccess != nullptr) *coveredAccess = 0;
    // The barrier stays owed (any other command recorded before this dispatch's own still records
    // it first); the dispatch then defers its own trailing barrier, which covers both.
    return open->commands;
}

Recorder::OverlapStatistics Recorder::OverlapCounts() {
    return {runDeferredCount.load(std::memory_order_relaxed), runJoinedCount.load(std::memory_order_relaxed)};
}

void Recorder::DeferDispatchBarrier(std::uint32_t queueKey, std::span<const void* const> owners) {
    Require(open != nullptr && queueKey != 0, "a deferred dispatch barrier has no batch");
    runDeferredCount.fetch_add(1, std::memory_order_relaxed);
    if (open->deferredDispatchQueue == 0) {
        open->deferredRun.clear();
        open->runAccess.clear();
        open->runCopiedAtomic.clear();
    } else {
        runJoinedCount.fetch_add(1, std::memory_order_relaxed);
    }
    open->deferredRun.insert(open->deferredRun.end(), owners.begin(), owners.end());
    open->deferredDispatchQueue = queueKey;
    open->coveredAccess = 0;
}

VkCommandBuffer Recorder::Commands(VkAccessFlags* coveredAccess, std::source_location where) {
    ensureOpen();
    takeOwedEdge();
    open->handedOut = true;
    flushDeferredDispatch(0, where);
    flushCopyBacks(where);
    // Work recorded after a draw's render pass or an inline store run must see their writes: the
    // pass's end and the run's trailing barrier go in first (a per-batch run waits for Submit, or
    // for a caller whose ranges overlap a queued store: FlushStores).
    if (open->renderPass.open) endOpenRenderPass();
    if (open->run.open && !LabelRunsPerBatch()) closeStoreRun();
    if (coveredAccess != nullptr) *coveredAccess = open->coveredAccess;
    open->coveredAccess = 0;
    return open->commands;
}

void Recorder::MarkCovered(VkAccessFlags access) {
    if (open != nullptr) open->coveredAccess = access;
}

Recorder::DrawPassStart Recorder::StartDrawPass(std::uint64_t key, bool forced, bool fenced, const PassAccess& access, std::source_location where) {
    ensureOpen();
    takeOwedEdge();
    open->handedOut = true;
    flushDeferredDispatch(1, where);
    flushCopyBacks(where);
    auto& pass = open->renderPass;
    if (!pass.open || forced || (countingSamples && segmentMode() && !segmentSlotReady(*open))) {
        const auto commands = Commands();
        open->passHazards.Clear();
        open->passHazards.BeginPass();
        return {commands, false, true};
    }
    const auto hazard = open->passHazards.Check(access, pass.key == key);
    if (hazard == PassHazard::None && pass.key == key) return {open->commands, true, false};
    const bool merge = MergeBarriers() && !fenced && !pass.fenced && !pass.afterPass;
    const bool elide = merge && hazard == PassHazard::None;
    endOpenRenderPass(!merge);
    const auto commands = Commands();
    if (!elide) open->passHazards.Clear();
    open->passHazards.BeginPass();
    return {commands, false, !elide};
}

void Recorder::LeaveRenderPassOpen(std::uint64_t key, std::uint32_t timing, bool fenced, const PassAccess& access, std::function<void(VkCommandBuffer)> afterPass) {
    Require(open != nullptr, "no batch is open for the render pass");
    auto& pass = open->renderPass;
    if (!pass.open) {
        pass.timing = timing;
        pass.afterPass = std::move(afterPass);
    }
    pass.open = true;
    pass.key = key;
    pass.fenced = pass.fenced || fenced;
    open->passHazards.Add(access);
}

PassBinding& Recorder::PassBound() {
    Require(open != nullptr, "no batch is open for the render pass");
    return open->renderPass.bound;
}

void Recorder::SealPassWriteOnly() {
    if (open != nullptr) open->passHazards.SealWriteOnly();
}

void Recorder::endOpenRenderPass(bool barrier) {
    auto& pass = open->renderPass;
    if (open->segmentActive) endSegment(*open);
    EndRenderPass(context, open->commands);
    // The pass's attachment and shader writes are visible to everything recorded after it (the
    // host sees them at the batch's fence).
    if (barrier) {
        recordBarrier(open->commands, PassEndBarrier.srcStage, PassEndBarrier.dstStage, PassEndBarrier.srcAccess, PassEndBarrier.dstAccess);
        CountBarriers(CommandClass::Draw);
    }
    if (pass.afterPass) pass.afterPass(open->commands);
    EndGpuTiming(pass.timing);
    open->coveredAccess = barrier ? VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT : 0;
    open->hostReadOwed = true;
    pass = {};
}

void Recorder::QueueKeyStore(VkBuffer buffer, VkDeviceSize first, VkDeviceSize last, std::shared_ptr<void> seed, std::uint64_t begin, std::uint64_t end) {
    ensureOpen();
    // A queued label store over the keys lands first (program order: the key store is later).
    FlushStoresOverlapping(begin, static_cast<std::size_t>(end - begin));
    keyStoreCount.fetch_add(1, std::memory_order_relaxed);
    if (seed != nullptr) open->kept.push_back(seed);
    // The same range queued twice lands once: nothing wrote over it in between, or the writer
    // would have recorded the first store first.
    for (const auto& store : open->keyStores) {
        if (store.buffer == buffer && store.first == first && store.last == last) {
            keyStoresJoined.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    open->keyStores.push_back({buffer, first, last, std::move(seed), begin, end});
    if (KeyStoresEach()) recordKeyStores(false);
}

bool Recorder::QueuedKeyStoreOverlaps(std::uint64_t address, std::size_t bytes) const {
    if (open == nullptr || bytes == 0) return false;
    const auto end = address + bytes;
    return std::any_of(open->keyStores.begin(), open->keyStores.end(), [&](const Batch::KeyStore& store) { return address < store.end && store.begin < end; });
}

bool Recorder::AnyQueuedKeyStore(const std::function<bool(std::uint64_t, std::uint64_t)>& overlaps) const {
    if (open == nullptr) return false;
    return std::any_of(open->keyStores.begin(), open->keyStores.end(), [&](const Batch::KeyStore& store) { return overlaps(store.begin, store.end); });
}

void Recorder::FlushKeyStores(std::source_location where) {
    if (open == nullptr || open->keyStores.empty()) return;
    flushDeferredDispatch(2, where);
    flushCopyBacks(where);
    recordKeyStores(true);
}

void Recorder::recordKeyStores(bool forWriter) {
    auto stores = std::move(open->keyStores);
    open->keyStores.clear();
    if (stores.empty()) return;
    const auto commands = Commands();
    const auto timing = beginTiming(ClassKey(CommandClass::DccKeyStore));
    // Ordered behind every earlier recorded read or write of the ranges (the title's DCC clear or
    // decompress kernel storing keys through a V#), and visible to the work after and to the host.
    recordBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
    const auto fill = context.Resolved(&DeviceFunctions::cmdFillBuffer, "vkCmdFillBuffer");
    const auto copy = context.Resolved(&DeviceFunctions::cmdCopyBuffer, "vkCmdCopyBuffer");
    std::uint64_t bytes = 0;
    for (const auto& store : stores) {
        const VkDeviceSize fillBegin = std::min((store.first + 3) & ~VkDeviceSize{3}, store.last);
        const VkDeviceSize fillEnd = std::max(store.last & ~VkDeviceSize{3}, fillBegin);
        if (fillEnd > fillBegin) fill(commands, store.buffer, fillBegin, fillEnd - fillBegin, 0xffffffffu);
        if (store.seed != nullptr) {
            VkBufferCopy copies[2];
            std::uint32_t copyCount = 0;
            if (fillBegin > store.first) copies[copyCount++] = {0, store.first, fillBegin - store.first};
            if (store.last > fillEnd) copies[copyCount++] = {0, fillEnd, store.last - fillEnd};
            if (copyCount != 0) copy(commands, static_cast<Buffer*>(store.seed.get())->Handle(), store.buffer, copyCount, copies);
        }
        bytes += store.last - store.first;
    }
    recordBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
    CountBarriers(CommandClass::DccKeyStore, 2);
    EndGpuTiming(timing, bytes);
    open->coveredAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
    keyStoreRuns.fetch_add(1, std::memory_order_relaxed);
    if (forWriter) keyStoreRunsForWriter.fetch_add(1, std::memory_order_relaxed);
}

void Recorder::ensureOpen() {
    GuestMemory::AssertGpuLockHeld("Recorder::Commands");
    if (open == nullptr) {
        auto batch = std::make_unique<Batch>();
        batch->lane = currentLane();
        try {
            auto& spares = spare[static_cast<std::size_t>(currentLane())];
            if (!spares.empty()) {
                // The pool resets command buffers on begin; the fence was reset when the batch completed.
                std::tie(batch->commands, batch->fence) = spares.back();
                spares.pop_back();
            } else {
                VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                allocation.commandPool = poolOf(currentLane());
                allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                allocation.commandBufferCount = 1;
                Check(context.Function<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers")(context.device, &allocation, &batch->commands), "vkAllocateCommandBuffers recorder");
                VkFenceCreateInfo info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                Check(context.Function<PFN_vkCreateFence>("vkCreateFence")(context.device, &info, nullptr, &batch->fence), "vkCreateFence recorder");
            }
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            Check(function(beginCommandBuffer, "vkBeginCommandBuffer")(batch->commands, &begin), "vkBeginCommandBuffer recorder");
        } catch (...) {
            release(*batch);
            throw;
        }
        batch->queue = GuestMemory::GpuLockThreadTag();
        batch->lane = currentLane();
        if (batch->lane == 1) {
            // Everything lane 0 recorded before this batch completes before it on the GPU.
            submitLane(0);
            batch->waitOther = laneSubmitted[0];
        }
        batch->waitOther = std::max(batch->waitOther, std::exchange(laneOwed[static_cast<std::size_t>(batch->lane)], 0));
        batch->openedAt = OpenSerial();
        NotePendingCommands(batch->commands, batch->lane);
        Checkpoint(batch->commands, CheckpointKind::BatchBegin, (static_cast<std::uint64_t>(batch->lane) << 48u) | batch->openedAt);
        if (countingSamples && !segmentMode()) beginSamples(*batch);
        dropStaleHoldKept();
        batch->kept.insert(batch->kept.end(), holdKept.begin(), holdKept.end());
        open.slot() = std::move(batch);
        if (PerformanceTrace::Recording()) {
            static std::atomic<std::uint64_t> traceIds{0};
            open->traceId = traceIds.fetch_add(1, std::memory_order_relaxed) + 1;
        }
        TraceBatchTag = open->traceId;
        // The whole-batch range: its start stamp waits for the previous batches like any
        // bottom-of-pipe stamp, so it marks when this batch's execution began.
        if (BatchStampsEnabled()) open->batchTiming = beginTiming(BatchTimingKey);
    }
    if (!ConsumedLabels().empty()) applyConsumedLabels();
}

void Recorder::RecordStore(VkBuffer buffer, VkDeviceSize offset, std::span<const std::byte> bytes, std::uint64_t address, std::source_location where) {
    if (bytes.empty()) return;
    ensureOpen();
    takeOwedEdge();
    open->handedOut = true;
    flushDeferredDispatch(3, where);
    flushCopyBacks(where);
    auto& run = open->run;
    const VkDeviceSize end = offset + bytes.size();
    storeCount.fetch_add(1, std::memory_order_relaxed);
    if (LabelRunsPerBatch()) {
        // Queued for the batch's run: a store inside the last queued one replaces its bytes, a
        // contiguous one joins it (a joined range overlapping an earlier queued store takes the
        // WAW barrier when the run is recorded, so no join is refused).
        if (run.queued.empty()) storeRuns.fetch_add(1, std::memory_order_relaxed);
        else if (auto& last = run.queued.back(); last.buffer == buffer) {
            const VkDeviceSize lastEnd = last.offset + last.bytes.size();
            if (offset >= last.offset && end <= lastEnd) {
                std::memcpy(last.bytes.data() + (offset - last.offset), bytes.data(), bytes.size());
                storesReplaced.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (offset == lastEnd && last.bytes.size() + bytes.size() <= 65536) {
                last.bytes.insert(last.bytes.end(), bytes.begin(), bytes.end());
                storesJoined.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
        run.queued.push_back({buffer, offset, std::vector<std::byte>(bytes.begin(), bytes.end()), address});
        return;
    }
    // A label says the work before it is done: the queued key stores (results of that work) land
    // ahead of every store of the run.
    if (!open->keyStores.empty()) recordKeyStores(true);
    if (open->renderPass.open) endOpenRenderPass();
    open->coveredAccess = 0;
    // Two transfers to the same bytes have no order of their own within the run.
    const auto overlapsRecorded = [&] { return std::any_of(run.recorded.begin(), run.recorded.end(), [&](const auto& store) { return std::get<0>(store) == buffer && offset < std::get<2>(store) && std::get<1>(store) < end; }); };
    if (!run.open) {
        run.timing = beginTiming(ClassKey(CommandClass::LabelRun));
        run.storedBytes = 0;
        // The run's leading barrier: every earlier write of the range (a shader's, a transfer's, a
        // color attachment's) lands before the stores of the run.
        recordBarrier(open->commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        CountBarriers(CommandClass::LabelRun);
        run.open = true;
        storeRuns.fetch_add(1, std::memory_order_relaxed);
    } else if (run.buffer == buffer && !run.bytes.empty()) {
        const VkDeviceSize pendingEnd = run.offset + run.bytes.size();
        if (offset >= run.offset && end <= pendingEnd) {
            std::memcpy(run.bytes.data() + (offset - run.offset), bytes.data(), bytes.size());
            storesReplaced.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (offset == pendingEnd && run.bytes.size() + bytes.size() <= 65536) {
            // A joined store shares the pending vkCmdUpdateBuffer, which no barrier precedes: one
            // that overlaps a store the run already recorded takes the WAW barrier below instead.
            if (!JoinWawCheck() || !overlapsRecorded()) {
                run.bytes.insert(run.bytes.end(), bytes.begin(), bytes.end());
                storesJoined.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            storeJoinsRefused.fetch_add(1, std::memory_order_relaxed);
        }
    }
    flushPendingStore();
    const bool waw = overlapsRecorded();
    if (waw) {
        recordBarrier(open->commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        CountBarriers(CommandClass::LabelRun);
        storeWawBarriers.fetch_add(1, std::memory_order_relaxed);
    }
    run.buffer = buffer;
    run.offset = offset;
    run.bytes.assign(bytes.begin(), bytes.end());
    if (!LabelRunsEnabled()) closeStoreRun();
}

void Recorder::recordBarrier(VkCommandBuffer commands, VkPipelineStageFlags sourceStage, VkPipelineStageFlags destinationStage, VkAccessFlags sourceAccess, VkAccessFlags destinationAccess) const {
    FilterLaneBarrier(sourceStage, destinationStage, sourceAccess, destinationAccess);
    if (cmdPipelineBarrier == nullptr) {
        RecordMemoryBarrier(context, commands, sourceStage, destinationStage, sourceAccess, destinationAccess);
        return;
    }
    const VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, sourceAccess, destinationAccess};
    cmdPipelineBarrier(commands, sourceStage, destinationStage, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void Recorder::flushPendingStore() {
    auto& run = open->run;
    if (run.bytes.empty()) return;
    function(cmdUpdateBuffer, "vkCmdUpdateBuffer")(open->commands, run.buffer, run.offset, run.bytes.size(), run.bytes.data());
    run.recorded.emplace_back(run.buffer, run.offset, run.offset + run.bytes.size());
    run.storedBytes += run.bytes.size();
    run.bytes.clear();
}

bool Recorder::closeStoreRun(bool atSubmit) {
    auto& run = open->run;
    if (LabelRunsPerBatch()) {
        auto stores = std::move(run.queued);
        run.queued.clear();
        open->queuedDumps = 0;
        if (stores.empty()) return false;
        // A label says the work before it is done: the queued key stores (results of that work)
        // land ahead of every store of the run, and the pass a draw left open ends.
        if (!open->keyStores.empty()) recordKeyStores(true);
        const bool passEndLast = open->renderPass.open && !open->renderPass.afterPass;
        if (open->renderPass.open) endOpenRenderPass();
        const auto commands = open->commands;
        run.timing = beginTiming(ClassKey(CommandClass::LabelRun));
        if (BarrierValidate()) {
            std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
            for (const auto& store : stores) ranges.emplace_back(store.address, store.End());
            NoteAccess(CommandClass::LabelRun, Access{{}, ranges, {}, VK_PIPELINE_STAGE_TRANSFER_BIT});
        }
        // At Submit every result of the batch reaches the host before the stores (the title's
        // pollers read results after the label); in place, later work sees the stores as well.
        std::uint32_t barriers = 2;
        if (atSubmit) {
            recordBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
        } else if (passEndLast && BarrierBatch() && Covers(PassEndBarrier, LabelLeadingBarrier)) {
            CountMerged(CommandClass::LabelRun);
            barriers = 1;
        } else {
            recordBarrier(commands, LabelLeadingBarrier.srcStage, LabelLeadingBarrier.dstStage, LabelLeadingBarrier.srcAccess, LabelLeadingBarrier.dstAccess);
        }
        std::uint64_t storedBytes = 0;
        const auto update = function(cmdUpdateBuffer, "vkCmdUpdateBuffer");
        std::vector<QueuedWrite> writes;
        writes.reserve(stores.size());
        for (const auto& store : stores) writes.push_back({store.address, store.End(), store.dumpTarget != 0});
        if (const auto order = QueuedWriteOrder(writes); !std::is_sorted(order.begin(), order.end())) {
            std::vector<Batch::StoreRun::Queued> ordered;
            std::vector<QueuedWrite> orderedWrites;
            ordered.reserve(stores.size());
            orderedWrites.reserve(writes.size());
            for (const auto index : order) {
                ordered.push_back(std::move(stores[index]));
                orderedWrites.push_back(writes[index]);
            }
            stores = std::move(ordered);
            writes = std::move(orderedWrites);
        }
        const bool dumps = std::any_of(writes.begin(), writes.end(), [](const QueuedWrite& write) { return write.computed; });
        if (dumps) recordQueuedDumps(commands, stores);
        std::size_t first = 0;
        std::uint32_t dumpIndex = 0, consumed = 0;
        for (const auto end : QueuedWriteGroups(writes)) {
            if (first != 0) {
                recordBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                ++barriers;
                run.recorded.clear();
            }
            for (std::size_t i = first; i < end; ++i) {
                const auto& store = stores[i];
                if (store.dumpTarget != 0) continue;
                const VkDeviceSize storeEnd = store.offset + store.bytes.size();
                if (std::any_of(run.recorded.begin(), run.recorded.end(), [&](const auto& earlier) { return std::get<0>(earlier) == store.buffer && store.offset < std::get<2>(earlier) && std::get<1>(earlier) < storeEnd; })) {
                    recordBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                    ++barriers;
                    storeWawBarriers.fetch_add(1, std::memory_order_relaxed);
                }
                update(commands, store.buffer, store.offset, store.bytes.size(), store.bytes.data());
                run.recorded.emplace_back(store.buffer, store.offset, storeEnd);
                storedBytes += store.bytes.size();
            }
            const auto before = dumpIndex;
            foldQueuedDumps(commands, stores, first, end, dumpIndex, consumed);
            if (dumpIndex != before) barriers += 3;
            first = end;
        }
        if (dumps) {
            retireSegments(consumed);
            dumpFolds.fetch_add(1, std::memory_order_relaxed);
        }
        const VkPipelineStageFlags written = VK_PIPELINE_STAGE_TRANSFER_BIT | (dumps ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : 0u);
        const VkAccessFlags writtenAccess = VK_ACCESS_TRANSFER_WRITE_BIT | (dumps ? VK_ACCESS_SHADER_WRITE_BIT : 0u);
        if (atSubmit) {
            recordBarrier(commands, written, VK_PIPELINE_STAGE_HOST_BIT, writtenAccess, VK_ACCESS_HOST_READ_BIT);
            open->coveredAccess = 0;
            storeRunsAtSubmit.fetch_add(1, std::memory_order_relaxed);
        } else {
            recordBarrier(commands, written, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, writtenAccess, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            open->coveredAccess = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            storeRunsForced.fetch_add(1, std::memory_order_relaxed);
        }
        CountBarriers(CommandClass::LabelRun, barriers);
        EndGpuTiming(run.timing, storedBytes);
        run.timing = NoTiming;
        run.recorded.clear();
        return atSubmit;
    }
    flushPendingStore();
    // The run's stores are visible to the host and to everything recorded after them.
    recordBarrier(open->commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    CountBarriers(CommandClass::LabelRun);
    EndGpuTiming(run.timing, run.storedBytes);
    run.timing = NoTiming;
    open->coveredAccess = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    run.open = false;
    run.buffer = VK_NULL_HANDLE;
    run.recorded.clear();
    return false;
}

bool Recorder::QueuedStoreOverlaps(std::uint64_t address, std::size_t bytes) const {
    if (open == nullptr || bytes == 0) return false;
    const auto end = address + bytes;
    return std::any_of(open->run.queued.begin(), open->run.queued.end(), [&](const Batch::StoreRun::Queued& store) { return address < store.End() && store.address < end; });
}

bool Recorder::AnyQueuedStore(const std::function<bool(std::uint64_t, std::uint64_t)>& overlaps) const {
    if (open == nullptr) return false;
    return std::any_of(open->run.queued.begin(), open->run.queued.end(), [&](const Batch::StoreRun::Queued& store) { return overlaps(store.address, store.End()); });
}

void Recorder::FlushStores(std::source_location where) {
    if (open == nullptr || open->run.queued.empty()) return;
    flushDeferredDispatch(4, where);
    flushCopyBacks(where);
    closeStoreRun(false);
}

namespace {

constexpr std::uint32_t MaxTimedRanges = 512;
constexpr std::size_t CommandClasses = static_cast<std::size_t>(Recorder::CommandClass::Count);
constexpr const char* CommandClassNames[CommandClasses] = {"dispatch-lead", "dispatch-trail", "indirect-args", "label-run", "fill", "fill-clear", "copy", "staging-in", "staging-out", "draw", "storage-upload", "storage-writeback", "dcc-clear", "dcc-keys", "present-blit", "shadow-publish", "template-refresh"};
// [barriers] counters by class (relaxed: only reported) and the [gputime] totals, which the
// presenter's thread adds to without the GPU mutex (AddGpuTiming).
std::atomic<std::uint64_t> classBarriers[CommandClasses]{};
std::atomic<std::uint64_t> classMerged[CommandClasses]{};
// The hazard tracker's counts (APS5_BARRIER_VALIDATE=1): simulated barriers by class and by
// hazard kind, leading barriers it would have skipped by class, batch-end barriers, and the
// APS5_TRACE_BARRIERS budget left.
constexpr std::size_t HazardKinds = 5;
constexpr const char* HazardNames[HazardKinds] = {"raw", "waw", "war", "image", "conservative"};
std::atomic<std::uint64_t> validateEmitted[CommandClasses]{}, validateSkipped[CommandClasses]{}, validateKinds[HazardKinds]{};
std::atomic<std::uint64_t> validateBatchEnds{0};
std::atomic<std::int64_t> traceBarriersLeft{[] {
    const char* text = std::getenv("APS5_TRACE_BARRIERS");
    return text != nullptr ? static_cast<std::int64_t>(std::strtoll(text, nullptr, 10)) : std::int64_t{0};
}()};
std::atomic<std::uint64_t> timingPresents{0};
std::atomic<std::uint64_t> presentSerial{0};
std::atomic<std::uint64_t> timingDropped{0};
struct TimingTotals { std::uint64_t count = 0; double ms = 0; std::uint64_t bytes = 0; };
AgcDriver::Mutex timingMutex;
std::map<std::uint64_t, TimingTotals> timingByKey;
double timingProgramMs = 0, timingClassMs = 0, timingUnionMs = 0, timingBatchMs = 0;
std::uint64_t timingBatches = 0;
// [gputime-union]: the window's timed ranges (class and program ranges, not the whole-batch spans) per
// lane, and those of the APS5_PROFILE_GPU_FAMILY programs per family, in device timestamp ticks (one
// device clock for both lanes' queues), so the union sees overlap across batches and lanes.
std::array<std::vector<GpuTimingUnion::Interval>, 2> timingLaneIntervals;
const std::vector<GpuTimingUnion::Family>& TimingFamilies() {
    static const auto families = [] {
        const char* text = std::getenv("APS5_PROFILE_GPU_FAMILY");
        return text != nullptr ? GpuTimingUnion::ParseFamilies(text) : std::vector<GpuTimingUnion::Family>{};
    }();
    return families;
}
const std::unordered_map<std::uint64_t, std::size_t>& TimingFamilyIndex() {
    static const auto index = GpuTimingUnion::FamilyIndex(TimingFamilies());
    return index;
}
std::vector<std::vector<GpuTimingUnion::Interval>> timingFamilyIntervals;
double timingPeriodNs = 1.0;

bool DrawOrGpuProfiled() {
    static const bool profiled = std::getenv("APS5_PROFILE_DRAW") != nullptr || Recorder::GpuTimingEnabled();
    return profiled;
}

void printGpuTiming(const char* window);

void reportBarriers() {
    if (!DrawOrGpuProfiled()) return;
    static auto lastReport = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - lastReport < std::chrono::seconds(10)) return;
    lastReport = now;
    std::uint64_t total = 0, merged = 0;
    std::string line, mergedLine;
    for (std::size_t i = 0; i < CommandClasses; ++i) {
        const auto count = classBarriers[i].exchange(0, std::memory_order_relaxed);
        total += count;
        char text[64];
        std::snprintf(text, sizeof(text), " %s %llu", CommandClassNames[i], static_cast<unsigned long long>(count));
        line += text;
        const auto mergedCount = classMerged[i].exchange(0, std::memory_order_relaxed);
        if (mergedCount == 0) continue;
        merged += mergedCount;
        std::snprintf(text, sizeof(text), " %s %llu", CommandClassNames[i], static_cast<unsigned long long>(mergedCount));
        mergedLine += text;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[barriers] %llu recorded (10 s) by class:%s; merged %llu:%s", static_cast<unsigned long long>(total), line.c_str(), static_cast<unsigned long long>(merged), mergedLine.c_str());
    if (Recorder::BarrierValidate()) {
        std::uint64_t emitted = 0, skipped = 0;
        std::string classes, kinds;
        for (std::size_t i = 0; i < CommandClasses; ++i) {
            const auto emittedCount = validateEmitted[i].exchange(0, std::memory_order_relaxed);
            const auto skippedCount = validateSkipped[i].exchange(0, std::memory_order_relaxed);
            emitted += emittedCount;
            skipped += skippedCount;
            if (emittedCount == 0 && skippedCount == 0) continue;
            char text[96];
            std::snprintf(text, sizeof(text), " %s %llu/%llu", CommandClassNames[i], static_cast<unsigned long long>(emittedCount), static_cast<unsigned long long>(skippedCount));
            classes += text;
        }
        for (std::size_t i = 0; i < HazardKinds; ++i) {
            char text[64];
            std::snprintf(text, sizeof(text), " %s %llu", HazardNames[i], static_cast<unsigned long long>(validateKinds[i].exchange(0, std::memory_order_relaxed)));
            kinds += text;
        }
        AgcDriver::ProfilePrint_nid_no_patch("; validate: would emit %llu (%s) + %llu batch ends, would skip %llu; emitted/skipped by class:%s", static_cast<unsigned long long>(emitted), kinds.c_str() + 1, static_cast<unsigned long long>(validateBatchEnds.exchange(0, std::memory_order_relaxed)), static_cast<unsigned long long>(skipped), classes.c_str());
    }
    AgcDriver::ProfilePrint_nid_no_patch("\n");
    AgcDriver::ProfilePrint_nid_no_patch("[samples] occlusion dumps (cumulative): %llu queued (%llu inside an open pass), %llu recorded at once; %llu segments closed; %llu folds of queued dumps\n", static_cast<unsigned long long>(dumpsQueued.load(std::memory_order_relaxed)), static_cast<unsigned long long>(dumpsQueuedInPass.load(std::memory_order_relaxed)), static_cast<unsigned long long>(dumpsAtOnce.load(std::memory_order_relaxed)), static_cast<unsigned long long>(segmentsClosed.load(std::memory_order_relaxed)), static_cast<unsigned long long>(dumpFolds.load(std::memory_order_relaxed)));
}

}

bool Recorder::GpuTimingEnabled() {
    // APS5_PROFILE_GPU=0 is off (a later --env of a run script can then clear an earlier =1).
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_PROFILE_GPU");
        return value != nullptr && std::string_view(value) != "0" && *value != '\0';
    }();
    return enabled;
}

bool Recorder::BatchStampsEnabled() {
    return GpuTimingEnabled() || DrawProfiled() || PerformanceTrace::Configured();
}

void Recorder::CountBarriers(CommandClass which, std::uint32_t count) {
    if (!DrawOrGpuProfiled()) return;
    classBarriers[static_cast<std::size_t>(which)].fetch_add(count, std::memory_order_relaxed);
}

bool Recorder::MergeBarriers() {
    static const bool merge = std::getenv("APS5_FULL_BARRIERS") == nullptr && std::getenv("APS5_NO_BARRIER_ELISION") == nullptr;
    return merge;
}

bool Recorder::BarrierBatch() {
    return MergeBarriers() && !RuntimeSwitches::Set(RuntimeSwitch::NoBarrierBatch);
}

bool Recorder::ElideCovered(CommandClass which, const BarrierMask& wanted, VkAccessFlags covered) {
    if (!BarrierBatch() || !OrderedByTrailing(covered, wanted)) return false;
    CountMerged(which);
    return true;
}

void Recorder::CountMerged(CommandClass which) {
    if (!DrawOrGpuProfiled()) return;
    classMerged[static_cast<std::size_t>(which)].fetch_add(1, std::memory_order_relaxed);
}

bool Recorder::BarrierValidate() {
    static const bool validate = std::getenv("APS5_BARRIER_VALIDATE") != nullptr;
    return validate;
}

void Recorder::NoteAccess(CommandClass which, const Access& access) {
    if (!BarrierValidate()) return;
    ensureOpen();
    auto& tracker = open->tracker;
    const auto overlapsAny = [](const auto& ranges, const std::pair<std::uint64_t, std::uint64_t>& range) {
        return std::any_of(ranges.begin(), ranges.end(), [&](const auto& other) { return range.first < other.end && other.begin < range.second; });
    };
    std::size_t kind = HazardKinds;
    if (access.conservative) kind = 4;
    for (const auto& range : access.reads) {
        if (kind != HazardKinds) break;
        if (overlapsAny(tracker.writes, range)) kind = 0;
    }
    for (const auto& range : access.writes) {
        if (kind != HazardKinds) break;
        if (overlapsAny(tracker.writes, range)) kind = 1;
        else if (overlapsAny(tracker.reads, range)) kind = 2;
    }
    for (const auto& [image, written] : access.images) {
        if (kind != HazardKinds) break;
        if (std::any_of(tracker.images.begin(), tracker.images.end(), [&](const auto& seen) { return seen.image == image && (seen.written || written); })) kind = 3;
    }
    const auto index = static_cast<std::size_t>(which);
    if (kind != HazardKinds) {
        validateEmitted[index].fetch_add(1, std::memory_order_relaxed);
        validateKinds[kind].fetch_add(1, std::memory_order_relaxed);
        tracker.reads.clear();
        tracker.writes.clear();
        tracker.images.clear();
    } else {
        validateSkipped[index].fetch_add(1, std::memory_order_relaxed);
        if (traceBarriersLeft.load(std::memory_order_relaxed) > 0 && traceBarriersLeft.fetch_sub(1, std::memory_order_relaxed) > 0) {
            const auto first = [](const auto& ranges) { return ranges.empty() ? std::pair<std::uint64_t, std::uint64_t>{0, 0} : std::pair<std::uint64_t, std::uint64_t>{ranges.front().first, ranges.front().second}; };
            const auto reads = first(access.reads);
            const auto writes = first(access.writes);
            std::fprintf(stderr, "[barriers] would skip %s: reads %zu (first 0x%llx+0x%llx), writes %zu (first 0x%llx+0x%llx), images %zu; since the last barrier: %zu reads, %zu writes, %zu images\n", CommandClassNames[index], access.reads.size(), static_cast<unsigned long long>(reads.first), static_cast<unsigned long long>(reads.second - reads.first), access.writes.size(), static_cast<unsigned long long>(writes.first), static_cast<unsigned long long>(writes.second - writes.first), access.images.size(), tracker.reads.size(), tracker.writes.size(), tracker.images.size());
        }
    }
    for (const auto& [begin, end] : access.reads) tracker.reads.push_back({begin, end, access.stages});
    for (const auto& [begin, end] : access.writes) tracker.writes.push_back({begin, end, access.stages});
    for (const auto& [image, written] : access.images) tracker.images.push_back({image, written, access.stages});
}

void Recorder::CountPresent() {
    timingPresents.fetch_add(1, std::memory_order_relaxed);
    presentSerial.fetch_add(1, std::memory_order_relaxed);
    // Diagnostic: APS5_WATCH_BYTES=<hex address>+<hex bytes> hashes that guest range at every present and prints
    // [watch-bytes] when its bytes changed, with whether any write stamp (CPU collect or driver MarkWritten) moved
    // over it since the previous check: a change without a stamp is a writer the tracking does not see.
    static const std::pair<std::uint64_t, std::uint64_t> watched = [] {
        const char* text = std::getenv("APS5_WATCH_BYTES");
        if (text == nullptr) return std::pair<std::uint64_t, std::uint64_t>{0, 0};
        char* end = nullptr;
        const auto address = std::strtoull(text, &end, 16);
        const auto bytes = end != nullptr && *end == '+' ? std::strtoull(end + 1, nullptr, 16) : 0ull;
        return std::pair<std::uint64_t, std::uint64_t>{address, bytes};
    }();
    if (watched.second == 0) return;
    static std::vector<std::byte> previous;
    static std::uint64_t generation = 0;
    static std::uint64_t changes = 0, unstamped = 0;
    std::vector<std::byte> current(static_cast<std::size_t>(watched.second));
    std::memcpy(current.data(), reinterpret_cast<const void*>(watched.first), current.size());
    GuestMemory::CollectWrites(watched.first, static_cast<std::size_t>(watched.second));
    const bool stamped = generation != 0 && !GuestMemory::UnchangedSince(watched.first, static_cast<std::size_t>(watched.second), generation);
    if (!previous.empty() && previous != current) {
        ++changes;
        if (!stamped) ++unstamped;
        std::size_t first = 0;
        while (first < current.size() && current[first] == previous[first]) ++first;
        if (changes <= 40 || changes % 100 == 0) std::fprintf(stderr, "[watch-bytes] present %llu: 0x%llx+0x%llx changed from +0x%zx, stamped %d (changes %llu, unstamped %llu)\n", static_cast<unsigned long long>(presentSerial.load(std::memory_order_relaxed)), static_cast<unsigned long long>(watched.first), static_cast<unsigned long long>(watched.second), first, stamped ? 1 : 0, static_cast<unsigned long long>(changes), static_cast<unsigned long long>(unstamped));
    }
    previous = std::move(current);
    generation = GuestMemory::TrackerGeneration();
}

std::uint64_t Recorder::Presents() {
    return presentSerial.load(std::memory_order_relaxed);
}

void Recorder::AddGpuTiming(CommandClass which, double nanoseconds, std::uint64_t bytes) {
    std::lock_guard lock(timingMutex);
    auto& totals = timingByKey[ClassKey(which)];
    ++totals.count;
    totals.ms += nanoseconds / 1e6;
    totals.bytes += bytes;
    timingClassMs += nanoseconds / 1e6;
}

std::uint32_t Recorder::BeginGpuTiming(std::uint64_t key) {
    if (!GpuTimingEnabled()) return NoTiming;
    Commands();
    return beginTiming(key);
}

std::uint32_t Recorder::beginTiming(std::uint64_t key) {
    const bool full = GpuTimingEnabled();
    if (!full && !(key == BatchTimingKey && BatchStampsEnabled())) return NoTiming;
    const auto commands = open->commands;
    const std::uint32_t queryCount = full ? MaxTimedRanges * 2 : 2;
    if (open->queries == VK_NULL_HANDLE) {
        if (!full && !sparePools.empty()) {
            open->queries = sparePools.back();
            sparePools.pop_back();
        } else {
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = queryCount;
            if (context.Function<PFN_vkCreateQueryPool>("vkCreateQueryPool")(context.device, &info, nullptr, &open->queries) != VK_SUCCESS) {
                open->queries = VK_NULL_HANDLE;
                return NoTiming;
            }
        }
        function(cmdResetQueryPool, "vkCmdResetQueryPool")(commands, open->queries, 0, queryCount);
    }
    if (open->timedKeys.size() >= queryCount / 2) {
        timingDropped.fetch_add(1, std::memory_order_relaxed);
        return NoTiming;
    }
    const auto index = static_cast<std::uint32_t>(open->timedKeys.size());
    open->timedKeys.push_back(key);
    open->timedBytes.push_back(0);
    // Both stamps wait for everything before them to complete, so the range is the timed work alone
    // (a top-of-pipe stamp is not held back by the barrier that precedes the work).
    context.Function<PFN_vkCmdWriteTimestamp>("vkCmdWriteTimestamp")(commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, open->queries, index * 2);
    return index;
}

void Recorder::EndGpuTiming(std::uint32_t index, std::uint64_t bytes) {
    if (index == NoTiming || open == nullptr || open->queries == VK_NULL_HANDLE) return;
    if (index < open->timedBytes.size()) open->timedBytes[index] += bytes;
    context.Function<PFN_vkCmdWriteTimestamp>("vkCmdWriteTimestamp")(open->commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, open->queries, index * 2 + 1);
}

bool Recorder::RecordDispatchArguments(VkCommandBuffer commands, VkDeviceAddress source, VkDeviceAddress arguments, const std::array<std::uint32_t, 3>* threadGroup) {
    constexpr std::uint32_t PushBytes = 48;
    if (dispatchArgumentState == 0) {
        dispatchArgumentState = -1;
        VkShaderModule module = VK_NULL_HANDLE;
        try {
            const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, PushBytes};
            VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            layoutInfo.pushConstantRangeCount = 1;
            layoutInfo.pPushConstantRanges = &push;
            Check(context.Function<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(context.device, &layoutInfo, nullptr, &dispatchArgumentLayout), "vkCreatePipelineLayout dispatch arguments");
            module = CreateShaderModule(context, DISPATCH_ARGUMENTS_SPV, sizeof(DISPATCH_ARGUMENTS_SPV), "vkCreateShaderModule dispatch arguments");
            VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pipelineInfo.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pipelineInfo.stage.module = module;
            pipelineInfo.stage.pName = "main";
            pipelineInfo.layout = dispatchArgumentLayout;
            Check(context.Function<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(context.device, context.pipelineCache, 1, &pipelineInfo, nullptr, &dispatchArgumentPipeline), "vkCreateComputePipelines dispatch arguments");
            context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
            dispatchArgumentState = 1;
        } catch (const std::exception& error) {
            if (module != VK_NULL_HANDLE) context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
            std::fprintf(stderr, "[gpu] indirect dispatches read their group counts unchecked: %s\n", error.what());
        }
    }
    if (dispatchArgumentState < 0) return false;
    recordBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    function(cmdBindPipeline, "vkCmdBindPipeline")(commands, VK_PIPELINE_BIND_POINT_COMPUTE, dispatchArgumentPipeline);
    const auto* limit = context.limits.maxComputeWorkGroupCount;
    struct {
        VkDeviceAddress source;
        VkDeviceAddress arguments;
        std::array<std::uint32_t, 4> limits;
        std::array<std::uint32_t, 4> group;
    } parameters{source, arguments, {limit[0], limit[1], limit[2], threadGroup != nullptr ? 1u : 0u}, {1u, 1u, 1u, 0u}};
    if (threadGroup != nullptr) std::copy(threadGroup->begin(), threadGroup->end(), parameters.group.begin());
    static_assert(sizeof(parameters) == PushBytes);
    function(cmdPushConstants, "vkCmdPushConstants")(commands, dispatchArgumentLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, PushBytes, &parameters);
    function(cmdDispatch, "vkCmdDispatch")(commands, 1, 1, 1);
    const VkPipelineStageFlags readers = VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | (threadGroup != nullptr ? VK_PIPELINE_STAGE_TRANSFER_BIT : 0u);
    const VkAccessFlags reads = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | (threadGroup != nullptr ? VK_ACCESS_TRANSFER_READ_BIT : 0u);
    recordBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, readers, VK_ACCESS_SHADER_WRITE_BIT, reads);
    CountBarriers(CommandClass::DispatchLeading, 2);
    return true;
}

void Recorder::CountSamples() {
    GuestMemory::AssertGpuLockHeld("Recorder::CountSamples");
    gpuSampleCounter();
    countingSamples = true;
    if (segmentMode() || open == nullptr || open->samples != VK_NULL_HANDLE) return;
    if (open->renderPass.open) endOpenRenderPass();
    beginSamples(*open);
}

std::uint64_t Recorder::SamplesTotal() {
    if (sampleCounterState <= 0) return samplesPassed.load(std::memory_order_acquire);
    if (segmentMode() && !Idle()) Sync();
    std::uint64_t total = 0;
    std::memcpy(&total, sampleCounter->Bytes().data(), sizeof(total));
    for (const auto& segment : pendingSamples) {
        std::uint64_t samples = 0;
        Check(context.Function<PFN_vkGetQueryPoolResults>("vkGetQueryPoolResults")(context.device, segment.handle, segment.slot, 1, sizeof(samples), &samples, sizeof(samples), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults occlusion");
        total += samples;
    }
    pendingSamples.clear();
    std::memcpy(sampleCounter->Bytes().data(), &total, sizeof(total));
    return total;
}

void Recorder::NoteSampledDraw(VkCommandBuffer commands) {
    if (open == nullptr) return;
    if (segmentMode()) {
        if (countingSamples && commands == open->commands && !open->segmentActive) beginSegment(*open);
        return;
    }
    if (open->sampleActive) open->samplesDrawn = true;
}

void Recorder::NoteDrawTraceToken(std::uint64_t token) noexcept {
    if (token == 0 || open == nullptr) return;
    try {
        auto inserted = open->drawTraceTokenSet.insert(token);
        if (!inserted.second) return;
        try {
            open->drawTraceTokens.push_back(token);
        } catch (...) {
            open->drawTraceTokenSet.erase(inserted.first);
            throw;
        }
    } catch (...) {
        AgcDriver::CaptureTrace::Log("draw-token-note-failed token=%llu", static_cast<unsigned long long>(token));
    }
}

bool Recorder::gpuSampleCounter() {
    if (sampleCounterState != 0) return sampleCounterState > 0;
    sampleCounterState = -1;
    if (!context.bufferDeviceAddress) return false;
    VkShaderModule module = VK_NULL_HANDLE;
    try {
        sampleCounter = std::make_unique<Buffer>(context, DumpListOffset + 16 * DumpFoldCapacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        std::memset(sampleCounter->Bytes().data(), 0, sampleCounter->Bytes().size());
        const auto initial = samplesPassed.load(std::memory_order_acquire);
        std::memcpy(sampleCounter->Bytes().data(), &initial, sizeof(initial));
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, SampleCounterPushBytes};
        VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &push;
        Check(context.Function<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(context.device, &layoutInfo, nullptr, &sampleLayout), "vkCreatePipelineLayout sample counter");
        module = CreateShaderModule(context, SAMPLE_COUNTER_SPV, sizeof(SAMPLE_COUNTER_SPV), "vkCreateShaderModule sample counter");
        VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipelineInfo.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipelineInfo.stage.module = module;
        pipelineInfo.stage.pName = "main";
        pipelineInfo.layout = sampleLayout;
        {
            auto pipelineCacheLock = context.LockPipelineCacheForUse();
            Check(context.Function<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(context.device, context.pipelineCache, 1, &pipelineInfo, nullptr, &samplePipeline), "vkCreateComputePipelines sample counter");
        }
        context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
        module = VK_NULL_HANDLE;
        const VkPushConstantRange dumpPush{VK_SHADER_STAGE_COMPUTE_BIT, 0, SampleDumpPushBytes};
        layoutInfo.pPushConstantRanges = &dumpPush;
        Check(context.Function<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(context.device, &layoutInfo, nullptr, &dumpLayout), "vkCreatePipelineLayout sample dumps");
        module = CreateShaderModule(context, SAMPLE_DUMPS_SPV, sizeof(SAMPLE_DUMPS_SPV), "vkCreateShaderModule sample dumps");
        pipelineInfo.stage.module = module;
        pipelineInfo.layout = dumpLayout;
        {
            auto pipelineCacheLock = context.LockPipelineCacheForUse();
            Check(context.Function<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(context.device, context.pipelineCache, 1, &pipelineInfo, nullptr, &dumpPipeline), "vkCreateComputePipelines sample dumps");
        }
        context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
        module = VK_NULL_HANDLE;
    } catch (const std::exception& error) {
        if (module != VK_NULL_HANDLE) context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
        if (samplePipeline != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipeline>("vkDestroyPipeline")(context.device, samplePipeline, nullptr);
        if (dumpLayout != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, dumpLayout, nullptr);
        if (sampleLayout != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, sampleLayout, nullptr);
        samplePipeline = VK_NULL_HANDLE;
        dumpLayout = VK_NULL_HANDLE;
        sampleLayout = VK_NULL_HANDLE;
        sampleCounter.reset();
        std::fprintf(stderr, "[gpu] occlusion counter dumps drain the device: %s\n", error.what());
        return false;
    }
    sampleCounterState = 1;
    return true;
}

std::uint64_t Recorder::Batch::StoreRun::Queued::End() const {
    return address + (dumpTarget != 0 ? SampleDumpBytes : bytes.size());
}

std::vector<std::size_t> Recorder::QueuedWriteOrder(std::span<const QueuedWrite> writes) {
    std::vector<std::size_t> order(writes.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::vector<bool> coveredLater(writes.size()), overLater(writes.size());
    std::map<std::uint64_t, std::uint64_t> later;
    for (auto i = writes.size(); i-- > 0;) {
        const auto& write = writes[i];
        if (!write.computed) {
            const auto after = later.upper_bound(write.begin);
            coveredLater[i] = after != later.begin() && std::prev(after)->second >= write.end;
            const auto last = later.lower_bound(write.end);
            overLater[i] = last != later.begin() && std::prev(last)->second > write.begin;
            continue;
        }
        auto begin = write.begin, end = write.end;
        auto at = later.lower_bound(begin);
        if (at != later.begin() && std::prev(at)->second >= begin) --at;
        while (at != later.end() && at->first <= end) {
            begin = std::min(begin, at->first);
            end = std::max(end, at->second);
            at = later.erase(at);
        }
        later.emplace(begin, end);
    }
    std::vector<std::size_t> before, dumps, after;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> earlier, delayed;
    for (std::size_t i = 0; i < writes.size(); ++i) {
        const auto& write = writes[i];
        const auto over = [&](const std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges) {
            return std::any_of(ranges.begin(), ranges.end(), [&](const auto& range) { return write.begin < range.second && range.first < write.end; });
        };
        if (write.computed) {
            dumps.push_back(i);
            earlier.emplace_back(write.begin, write.end);
        } else if (dumps.empty()) {
            before.push_back(i);
        } else if (overLater[i]) {
            if (over(delayed) || (!coveredLater[i] && over(earlier))) return order;
            before.push_back(i);
        } else {
            after.push_back(i);
            delayed.emplace_back(write.begin, write.end);
        }
    }
    order = std::move(before);
    order.insert(order.end(), dumps.begin(), dumps.end());
    order.insert(order.end(), after.begin(), after.end());
    return order;
}

std::vector<std::size_t> Recorder::QueuedWriteGroups(std::span<const QueuedWrite> writes) {
    std::vector<std::size_t> ends;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> computed;
    for (std::size_t i = 0; i < writes.size(); ++i) {
        const auto& write = writes[i];
        if (!write.computed && !computed.empty()) {
            ends.push_back(i);
            computed.clear();
        }
        if (write.computed) computed.emplace_back(write.begin, write.end);
    }
    if (!writes.empty()) ends.push_back(writes.size());
    return ends;
}

bool Recorder::segmentMode() const {
    return sampleCounterState > 0;
}

bool Recorder::QueuesSampleDumps() const {
    return segmentMode() && LabelRunsPerBatch();
}

Recorder::SampleDumpStatistics Recorder::SampleDumpCounts() {
    return SampleDumpStatistics{dumpsQueued.load(std::memory_order_relaxed), dumpsQueuedInPass.load(std::memory_order_relaxed), dumpsAtOnce.load(std::memory_order_relaxed), segmentsClosed.load(std::memory_order_relaxed), dumpFolds.load(std::memory_order_relaxed)};
}

bool Recorder::segmentSlotReady(const Batch& batch) const {
    return batch.segmentActive || (batch.segments != VK_NULL_HANDLE && batch.segmentNext < SegmentSlots);
}

void Recorder::PrepareSampleSlot() {
    GuestMemory::AssertGpuLockHeld("Recorder::PrepareSampleSlot");
    if (!countingSamples || !segmentMode()) return;
    ensureOpen();
    flushDeferredDispatch(5);
    flushCopyBacks();
    Require(!open->renderPass.open, "a sample slot is prepared inside a render pass");
    if (!segmentSlotReady(*open)) takeSegmentPool(*open);
}

void Recorder::EndPassSamples() {
    if (open != nullptr && open->segmentActive) endSegment(*open);
}

void Recorder::RecordUncounted(const std::function<void(VkCommandBuffer)>& record) {
    const auto commands = Commands();
    if (open->segmentActive) endSegment(*open);
    const bool counted = open->sampleActive;
    if (counted) {
        open->endedSamples.reserve(open->endedSamples.size() + 1);
        endSamples(*open);
        open->endedSamples.push_back(open->samples);
        open->samples = VK_NULL_HANDLE;
    }
    record(commands);
    if (counted) beginSamples(*open);
}

void Recorder::takeSegmentPool(Batch& batch) {
    auto cache = std::static_pointer_cast<SamplePoolCache>(segmentPools);
    if (cache == nullptr) {
        cache = std::make_shared<SamplePoolCache>();
        cache->device = context.device;
        cache->destroy = context.Function<PFN_vkDestroyQueryPool>("vkDestroyQueryPool");
        segmentPools = cache;
    }
    if (batch.segmentPool != nullptr) batch.kept.push_back(std::move(batch.segmentPool));
    batch.segmentPool.reset();
    batch.segments = cache->take();
    if (batch.segments == VK_NULL_HANDLE) {
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_OCCLUSION;
        info.queryCount = SegmentSlots;
        Check(context.Function<PFN_vkCreateQueryPool>("vkCreateQueryPool")(context.device, &info, nullptr, &batch.segments), "vkCreateQueryPool occlusion segments");
    }
    try {
        batch.segmentPool = std::make_shared<SamplePool>(cache, batch.segments);
    } catch (...) {
        cache->put(batch.segments);
        batch.segments = VK_NULL_HANDLE;
        throw;
    }
    batch.segmentNext = 0;
    function(cmdResetQueryPool, "vkCmdResetQueryPool")(batch.commands, batch.segments, 0, SegmentSlots);
}

void Recorder::beginSegment(Batch& batch) {
    Require(batch.segments != VK_NULL_HANDLE && batch.segmentNext < SegmentSlots, "an occlusion segment begins without a reset query slot");
    batch.segmentSlot = batch.segmentNext++;
    function(cmdBeginQuery, "vkCmdBeginQuery")(batch.commands, batch.segments, batch.segmentSlot, context.occlusionQueryPrecise ? VK_QUERY_CONTROL_PRECISE_BIT : 0u);
    batch.segmentActive = true;
}

void Recorder::endSegment(Batch& batch) {
    function(cmdEndQuery, "vkCmdEndQuery")(batch.commands, batch.segments, batch.segmentSlot);
    batch.segmentActive = false;
    pendingSamples.push_back({batch.segmentPool, batch.segments, batch.segmentSlot});
    segmentsClosed.fetch_add(1, std::memory_order_relaxed);
}

void Recorder::copySegments(VkCommandBuffer commands, std::uint32_t count) {
    Require(count <= pendingSamples.size() && count <= SegmentFoldCapacity, "occlusion segments exceed the fold capacity");
    const auto copy = function(cmdCopyQueryPoolResults, "vkCmdCopyQueryPoolResults");
    for (std::uint32_t i = 0; i < count;) {
        const auto& first = pendingSamples[i];
        std::uint32_t run = 1;
        while (i + run < count && pendingSamples[i + run].handle == first.handle && pendingSamples[i + run].slot == first.slot + run) ++run;
        copy(commands, first.handle, first.slot, run, sampleCounter->Handle(), 16 + 8 * static_cast<VkDeviceSize>(i), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        i += run;
    }
}

void Recorder::retireSegments(std::uint32_t count) {
    for (std::uint32_t i = 0; i < count; ++i) {
        if (pendingSamples[i].pool != nullptr) open->kept.push_back(std::move(pendingSamples[i].pool));
    }
    pendingSamples.erase(pendingSamples.begin(), pendingSamples.begin() + count);
}

void Recorder::recordQueuedDumps(VkCommandBuffer commands, std::span<const Batch::StoreRun::Queued> writes) {
    std::uint32_t segments = 0;
    std::vector<std::uint32_t> list;
    for (const auto& write : writes) {
        if (write.dumpTarget == 0) continue;
        segments = write.dumpSegments;
        list.insert(list.end(), {static_cast<std::uint32_t>(write.dumpTarget), static_cast<std::uint32_t>(write.dumpTarget >> 32u), write.dumpSegments, 0u});
    }
    Require(list.size() <= 4u * DumpFoldCapacity, "queued occlusion dumps exceed the fold capacity");
    copySegments(commands, segments);
    function(cmdUpdateBuffer, "vkCmdUpdateBuffer")(commands, sampleCounter->Handle(), DumpListOffset, list.size() * sizeof(std::uint32_t), list.data());
}

void Recorder::dispatchDumps(VkCommandBuffer commands, std::uint32_t firstDump, std::uint32_t dumps, std::uint32_t firstSegment, std::uint32_t lastSegment) {
    recordBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    function(cmdBindPipeline, "vkCmdBindPipeline")(commands, VK_PIPELINE_BIND_POINT_COMPUTE, dumpPipeline);
    struct {
        VkDeviceAddress counter;
        VkDeviceAddress list;
        std::uint32_t firstDump;
        std::uint32_t dumps;
        std::uint32_t firstSegment;
        std::uint32_t lastSegment;
        std::uint32_t phase;
    } parameters{sampleCounter->DeviceAddress(), sampleCounter->DeviceAddress() + DumpListOffset, firstDump, dumps, firstSegment, lastSegment, 0u};
    static_assert(sizeof(parameters) == SampleDumpPushBytes);
    const auto push = function(cmdPushConstants, "vkCmdPushConstants");
    const auto dispatch = function(cmdDispatch, "vkCmdDispatch");
    push(commands, dumpLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, SampleDumpPushBytes, &parameters);
    dispatch(commands, 1, 1, 1);
    if (dumps == 0) return;
    const auto publish = [&](std::uint32_t phase) {
        recordBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
        parameters.phase = phase;
        push(commands, dumpLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, SampleDumpPushBytes, &parameters);
        dispatch(commands, 1, 1, 1);
    };
    publish(1u);
    publish(2u);
}

void Recorder::foldQueuedDumps(VkCommandBuffer commands, std::span<const Batch::StoreRun::Queued> writes, std::size_t first, std::size_t end, std::uint32_t& dumpIndex, std::uint32_t& consumed) {
    std::uint32_t count = 0, segments = consumed;
    for (std::size_t i = first; i < end; ++i) {
        if (writes[i].dumpTarget == 0) continue;
        ++count;
        segments = writes[i].dumpSegments;
    }
    if (count == 0) return;
    dispatchDumps(commands, dumpIndex, count, consumed, segments);
    dumpIndex += count;
    consumed = segments;
}

void Recorder::foldSegments() {
    const auto commands = open->commands;
    const auto count = static_cast<std::uint32_t>(std::min<std::size_t>(pendingSamples.size(), SegmentFoldCapacity));
    recordBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    copySegments(commands, count);
    dispatchDumps(commands, 0, 0, 0, count);
    recordBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
    CountBarriers(CommandClass::Copy, 3);
    retireSegments(count);
}

void Recorder::endSamples(Batch& batch) {
    if (!batch.sampleActive) return;
    function(cmdEndQuery, "vkCmdEndQuery")(batch.commands, batch.samples, 0);
    batch.sampleActive = false;
    if (sampleCounterState > 0 && batch.samplesDrawn) pendingSamples.push_back({batch.samplePool, batch.samples});
    batch.samplesDrawn = false;
}

void Recorder::foldSamples(Batch& batch, VkDeviceAddress target) {
    const auto commands = batch.commands;
    const auto copy = function(cmdCopyQueryPoolResults, "vkCmdCopyQueryPoolResults");
    const auto bind = function(cmdBindPipeline, "vkCmdBindPipeline");
    const auto push = function(cmdPushConstants, "vkCmdPushConstants");
    const auto dispatch = function(cmdDispatch, "vkCmdDispatch");
    std::size_t done = 0;
    do {
        const auto count = static_cast<std::uint32_t>(std::min<std::size_t>(SampleFoldCapacity, pendingSamples.size() - done));
        if (done != 0) recordBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto& segment = pendingSamples[done + i];
            copy(commands, segment.handle, segment.slot, 1, sampleCounter->Handle(), 16 + 8 * i, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            if (segment.pool != nullptr) batch.kept.push_back(segment.pool);
        }
        done += count;
        const bool last = done == pendingSamples.size();
        recordBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        bind(commands, VK_PIPELINE_BIND_POINT_COMPUTE, samplePipeline);
        struct {
            VkDeviceAddress counter;
            VkDeviceAddress target;
            std::uint32_t count;
            std::uint32_t store;
        } parameters{sampleCounter->DeviceAddress(), target, count, last && target != 0 ? 1u : 0u};
        static_assert(sizeof(parameters) == SampleCounterPushBytes);
        push(commands, sampleLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, SampleCounterPushBytes, &parameters);
        dispatch(commands, 1, 1, 1);
        if (parameters.store == 1u) {
            const auto publish = [&](std::uint32_t store) {
                recordBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
                parameters.store = store;
                push(commands, sampleLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, SampleCounterPushBytes, &parameters);
                dispatch(commands, 1, 1, 1);
            };
            publish(3u);
            publish(2u);
        }
    } while (done < pendingSamples.size());
    recordBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_HOST_READ_BIT);
    CountBarriers(CommandClass::Copy, target != 0 ? 4u : 2u);
    pendingSamples.clear();
}

bool Recorder::DumpSamples(VkDeviceAddress target, std::uint64_t address) {
    GuestMemory::AssertGpuLockHeld("Recorder::DumpSamples");
    if (target == 0 || !gpuSampleCounter()) return false;
    countingSamples = true;
    flushDeferredDispatch(5);
    flushCopyBacks();
    if (segmentMode()) {
        ensureOpen();
        if (address != 0 && LabelRunsPerBatch() && pendingSamples.size() < SegmentFoldCapacity && open->queuedDumps < DumpFoldCapacity) {
            if (open->segmentActive) endSegment(*open);
            if (open->renderPass.open) dumpsQueuedInPass.fetch_add(1, std::memory_order_relaxed);
            if (open->run.queued.empty()) storeRuns.fetch_add(1, std::memory_order_relaxed);
            auto& queued = open->run.queued.emplace_back();
            queued.address = address;
            queued.dumpTarget = target;
            queued.dumpSegments = static_cast<std::uint32_t>(pendingSamples.size());
            ++open->queuedDumps;
            dumpsQueued.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        FlushStores();
        Commands();
        foldSamples(*open, target);
        dumpsAtOnce.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    Commands();
    endSamples(*open);
    foldSamples(*open, target);
    if (open->samplePool != nullptr) open->kept.push_back(std::move(open->samplePool));
    open->samplePool.reset();
    open->samples = VK_NULL_HANDLE;
    beginSamples(*open);
    return true;
}

bool Recorder::RecordMeshArguments(VkCommandBuffer commands, VkDeviceAddress record, VkDeviceAddress arguments, std::span<const std::uint32_t, 7> rules) {
    constexpr std::uint32_t PushBytes = 48;
    if (meshArgumentState == 0) {
        meshArgumentState = -1;
        VkShaderModule module = VK_NULL_HANDLE;
        try {
            const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, PushBytes};
            VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            layoutInfo.pushConstantRangeCount = 1;
            layoutInfo.pPushConstantRanges = &push;
            Check(context.Function<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(context.device, &layoutInfo, nullptr, &meshArgumentLayout), "vkCreatePipelineLayout mesh arguments");
            module = CreateShaderModule(context, MESH_ARGUMENTS_SPV, sizeof(MESH_ARGUMENTS_SPV), "vkCreateShaderModule mesh arguments");
            VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pipelineInfo.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pipelineInfo.stage.module = module;
            pipelineInfo.stage.pName = "main";
            pipelineInfo.layout = meshArgumentLayout;
            {
                auto pipelineCacheLock = context.LockPipelineCacheForUse();
                Check(context.Function<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(context.device, context.pipelineCache, 1, &pipelineInfo, nullptr, &meshArgumentPipeline), "vkCreateComputePipelines mesh arguments");
            }
            context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
            meshArgumentState = 1;
        } catch (const std::exception& error) {
            if (module != VK_NULL_HANDLE) context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
            std::fprintf(stderr, "[gpu] mesh indirect draws read their records on the CPU: %s\n", error.what());
        }
    }
    if (meshArgumentState < 0) return false;
    recordBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    function(cmdBindPipeline, "vkCmdBindPipeline")(commands, VK_PIPELINE_BIND_POINT_COMPUTE, meshArgumentPipeline);
    struct {
        VkDeviceAddress record;
        VkDeviceAddress arguments;
        std::array<std::uint32_t, 8> rules;
    } parameters{record, arguments, {rules[0], rules[1], rules[2], rules[3], rules[4], rules[5], rules[6], 0u}};
    static_assert(sizeof(parameters) == PushBytes);
    function(cmdPushConstants, "vkCmdPushConstants")(commands, meshArgumentLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, PushBytes, &parameters);
    function(cmdDispatch, "vkCmdDispatch")(commands, 1, 1, 1);
    recordBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
    CountBarriers(CommandClass::Draw, 2);
    return true;
}

bool Recorder::RecordStagingDiff(VkCommandBuffer commands, VkDeviceAddress result, VkDeviceAddress pristine, VkDeviceAddress target, std::uint32_t dwords, bool count) {
    constexpr std::uint32_t PushBytes = 40;
    constexpr std::uint32_t GroupSize = 64;
    if (stagingDiffState == 0) {
        stagingDiffState = -1;
        VkShaderModule module = VK_NULL_HANDLE;
        try {
            const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, PushBytes};
            VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            layoutInfo.pushConstantRangeCount = 1;
            layoutInfo.pPushConstantRanges = &push;
            Check(context.Function<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(context.device, &layoutInfo, nullptr, &stagingDiffLayout), "vkCreatePipelineLayout staging diff");
            VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            moduleInfo.codeSize = sizeof(STAGING_DIFF_COPY_BACK_SPV);
            moduleInfo.pCode = STAGING_DIFF_COPY_BACK_SPV;
            Check(context.Function<PFN_vkCreateShaderModule>("vkCreateShaderModule")(context.device, &moduleInfo, nullptr, &module), "vkCreateShaderModule staging diff");
            VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pipelineInfo.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pipelineInfo.stage.module = module;
            pipelineInfo.stage.pName = "main";
            pipelineInfo.layout = stagingDiffLayout;
            {
                auto pipelineCacheLock = context.LockPipelineCacheForUse();
                Check(context.Function<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(context.device, context.pipelineCache, 1, &pipelineInfo, nullptr, &stagingDiffPipeline), "vkCreateComputePipelines staging diff");
            }
            context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
            module = VK_NULL_HANDLE;
            stagingDiffState = 1;
            // The statistics counter in device-local, host-visible memory (the kernels' atomics stay
            // in VRAM); none to be had: the copy-backs run uncounted.
            try {
                stagingDiffCounter = std::make_unique<Buffer>(context, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                std::memset(stagingDiffCounter->Bytes().data(), 0, 16);
            } catch (const std::exception&) {
                stagingDiffCounter.reset();
            }
        } catch (const std::exception& error) {
            if (module != VK_NULL_HANDLE) context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
            std::fprintf(stderr, "[gpu] staged copy-backs copy their whole written ranges (APS5_STAGING_DIFF unavailable): %s\n", error.what());
        }
    }
    if (stagingDiffState < 0 || dwords == 0) return stagingDiffState > 0;
    function(cmdBindPipeline, "vkCmdBindPipeline")(commands, VK_PIPELINE_BIND_POINT_COMPUTE, stagingDiffPipeline);
    const VkDeviceAddress counter = count && stagingDiffCounter != nullptr ? stagingDiffCounter->DeviceAddress() : 0;
    const auto perDispatch = static_cast<std::uint32_t>(std::min<std::uint64_t>(std::uint64_t{context.limits.maxComputeWorkGroupCount[0]} * GroupSize, std::uint64_t{1} << 30u));
    for (std::uint32_t done = 0; done < dwords;) {
        const auto step = std::min(dwords - done, perDispatch);
        struct {
            VkDeviceAddress result;
            VkDeviceAddress pristine;
            VkDeviceAddress target;
            VkDeviceAddress counter;
            std::uint32_t count;
            std::uint32_t unused;
        } parameters{result + VkDeviceAddress{done} * 4u, pristine + VkDeviceAddress{done} * 4u, target + VkDeviceAddress{done} * 4u, counter, step, 0u};
        static_assert(sizeof(parameters) == PushBytes);
        function(cmdPushConstants, "vkCmdPushConstants")(commands, stagingDiffLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, PushBytes, &parameters);
        function(cmdDispatch, "vkCmdDispatch")(commands, (step + GroupSize - 1) / GroupSize, 1, 1);
        done += step;
    }
    return true;
}

std::uint64_t Recorder::StagingDiffStoredDwords() {
    // The kernel's 32-bit counter, widened here: read at most every 10 s, far less than 2^32 dwords
    // (16 GiB) apart. Racy against kernels in flight (statistics only).
    if (stagingDiffState <= 0 || stagingDiffCounter == nullptr) return 0;
    std::uint32_t now = 0;
    std::memcpy(&now, stagingDiffCounter->Bytes().data(), sizeof(now));
    stagingDiffStored += static_cast<std::uint32_t>(now - stagingDiffSeen);
    stagingDiffSeen = now;
    return stagingDiffStored;
}

void Recorder::beginSamples(Batch& batch) {
    auto cache = std::static_pointer_cast<SamplePoolCache>(samplePools);
    if (sampleCounterState > 0 && cache == nullptr) {
        cache = std::make_shared<SamplePoolCache>();
        cache->device = context.device;
        cache->destroy = context.Function<PFN_vkDestroyQueryPool>("vkDestroyQueryPool");
        samplePools = cache;
    }
    batch.samples = sampleCounterState > 0 ? cache->take() : VK_NULL_HANDLE;
    if (batch.samples == VK_NULL_HANDLE) {
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_OCCLUSION;
        info.queryCount = 1;
        Check(context.Function<PFN_vkCreateQueryPool>("vkCreateQueryPool")(context.device, &info, nullptr, &batch.samples), "vkCreateQueryPool occlusion");
    }
    if (sampleCounterState > 0) {
        try {
            batch.samplePool = std::make_shared<SamplePool>(cache, batch.samples);
        } catch (...) {
            cache->put(batch.samples);
            batch.samples = VK_NULL_HANDLE;
            throw;
        }
    }
    function(cmdResetQueryPool, "vkCmdResetQueryPool")(batch.commands, batch.samples, 0, 1);
    function(cmdBeginQuery, "vkCmdBeginQuery")(batch.commands, batch.samples, 0, context.occlusionQueryPrecise ? VK_QUERY_CONTROL_PRECISE_BIT : 0u);
    batch.sampleActive = true;
    batch.samplesDrawn = false;
}

void Recorder::readSamples(Batch& batch) {
    if (sampleCounterState > 0) return;
    if (batch.samples == VK_NULL_HANDLE || !batch.submitted) return;
    std::uint64_t total = 0;
    for (const auto pool : batch.endedSamples) {
        std::uint64_t samples = 0;
        Check(context.Function<PFN_vkGetQueryPoolResults>("vkGetQueryPoolResults")(context.device, pool, 0, 1, sizeof(samples), &samples, sizeof(samples), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults occlusion");
        total += samples;
    }
    std::uint64_t samples = 0;
    Check(context.Function<PFN_vkGetQueryPoolResults>("vkGetQueryPoolResults")(context.device, batch.samples, 0, 1, sizeof(samples), &samples, sizeof(samples), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults occlusion");
    samplesPassed.fetch_add(total + samples, std::memory_order_acq_rel);
}

std::string Recorder::runningRanges(const Batch& batch) {
    if (batch.queries == VK_NULL_HANDLE || batch.timedKeys.empty()) return "no timed ranges (APS5_PROFILE_GPU=1 names the running program)";
    const auto count = batch.timedKeys.size();
    std::vector<std::uint64_t> values(count * 4);
    const auto result = context.Function<PFN_vkGetQueryPoolResults>("vkGetQueryPoolResults")(context.device, batch.queries, 0, static_cast<std::uint32_t>(count * 2), values.size() * sizeof(std::uint64_t), values.data(), 2 * sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (result != VK_SUCCESS && result != VK_NOT_READY) return "timed ranges unreadable (Vulkan result " + std::to_string(result) + ")";
    const auto name = [&](std::size_t index) {
        const auto key = batch.timedKeys[index];
        char text[48];
        if (key == BatchTimingKey) std::snprintf(text, sizeof(text), "batch");
        else if (key >= ClassKey(CommandClass::DispatchLeading) && key < ClassKey(CommandClass::Count)) std::snprintf(text, sizeof(text), "%s", CommandClassNames[key - ClassKey(CommandClass::DispatchLeading)]);
        else std::snprintf(text, sizeof(text), "0x%llx", static_cast<unsigned long long>(key));
        return std::string(text);
    };
    std::string running;
    std::string waiting;
    std::size_t finished = 0, started = 0, pending = 0;
    std::optional<std::size_t> lastFinished;
    std::string whole;
    for (std::size_t index = 0; index < count; ++index) {
        if (index == batch.batchTiming) {
            whole = std::string("; batch range ") + (values[index * 4 + 1] != 0 ? "started" : "not started") + (values[index * 4 + 3] != 0 ? ", ended" : ", not ended");
            continue;
        }
        const bool begun = values[index * 4 + 1] != 0;
        const bool ended = values[index * 4 + 3] != 0;
        if (begun && ended) {
            ++finished;
            lastFinished = index;
        } else if (begun) {
            if (started++ < 8) running += " " + name(index) + " (range " + std::to_string(index) + ")";
        } else if (pending++ < 8) {
            waiting += " " + name(index);
        }
    }
    return std::to_string(count) + " timed ranges; started, not finished:" + (running.empty() ? std::string(" none") : running) + "; finished " + std::to_string(finished) + (lastFinished ? " (last " + name(*lastFinished) + ")" : std::string()) + "; not started " + std::to_string(pending) + (waiting.empty() ? std::string() : " (first:" + waiting + ")") + whole;
}

std::string Recorder::laneState(const Batch& batch) const {
    std::array<std::uint64_t, 2> reached{};
    const auto counter = context.Function<PFN_vkGetSemaphoreCounterValueKHR>("vkGetSemaphoreCounterValueKHR");
    const std::array<VkSemaphore, 2> semaphores{timeline, asyncTimeline};
    for (std::size_t lane = 0; lane < 2; ++lane) {
        if (semaphores[lane] != VK_NULL_HANDLE && counter != nullptr) counter(context.device, semaphores[lane], &reached[lane]);
    }
    char text[320];
    std::snprintf(text, sizeof(text), "lane %d, opened at %llu, waits for the other lane's serial %llu; timelines reached lane 0 %llu / lane 1 %llu, submitted lane 0 %llu / lane 1 %llu; open batches lane 0 %s / lane 1 %s; %zu in flight", batch.lane, static_cast<unsigned long long>(batch.openedAt), static_cast<unsigned long long>(batch.waitOther), static_cast<unsigned long long>(reached[0]), static_cast<unsigned long long>(reached[1]), static_cast<unsigned long long>(laneSubmitted[0]), static_cast<unsigned long long>(laneSubmitted[1]), lanes[0] != nullptr ? "yes" : "no", lanes[1] != nullptr ? "yes" : "no", inFlight.size());
    return text;
}

void Recorder::readGpuTiming(Batch& batch) {
    if (batch.queries == VK_NULL_HANDLE || batch.timedKeys.empty()) return;
    std::vector<std::uint64_t> stamps(batch.timedKeys.size() * 2);
    const auto result = context.Function<PFN_vkGetQueryPoolResults>("vkGetQueryPoolResults")(context.device, batch.queries, 0, static_cast<std::uint32_t>(stamps.size()), stamps.size() * sizeof(std::uint64_t), stamps.data(), sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT);
    if (result != VK_SUCCESS) return;
    const auto period = context.limits.timestampPeriod;
    if (!GpuTimingEnabled()) {
        if (batch.batchTiming == 0 && stamps[1] >= stamps[0]) {
            batch.gpuStartNs = static_cast<double>(stamps[0]) * period;
            batch.gpuEndNs = static_cast<double>(stamps[1]) * period;
            PerformanceTrace::GpuRange("batch", batch.gpuStartNs, batch.gpuEndNs, batch.traceId);
        }
        return;
    }
    static auto lastReport = std::chrono::steady_clock::now();
    // The union of the timed ranges (class ranges nest program ranges: a copy's transfer inside
    // its class range) against the batch span gives what no range covers.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> intervals;
    intervals.reserve(batch.timedKeys.size());
    std::unique_lock lock(timingMutex);
    for (std::size_t i = 0; i < batch.timedKeys.size(); ++i) {
        const auto ns = static_cast<double>(stamps[i * 2 + 1] - stamps[i * 2]) * period;
        if (i == batch.batchTiming) {
            // The whole batch: apart from the per-program totals it contains.
            batch.gpuStartNs = static_cast<double>(stamps[i * 2]) * period;
            batch.gpuEndNs = static_cast<double>(stamps[i * 2 + 1]) * period;
            PerformanceTrace::GpuRange("batch", batch.gpuStartNs, batch.gpuEndNs, batch.traceId);
            timingBatchMs += ns / 1e6;
            AgcDriver::PerformanceCounters::AddGpuNanoseconds(static_cast<std::uint64_t>(ns));
            continue;
        }
        const auto key = batch.timedKeys[i];
        if (key >= ClassKey(CommandClass::DispatchLeading) && key < ClassKey(CommandClass::Count)) PerformanceTrace::GpuRange(CommandClassNames[key - ClassKey(CommandClass::DispatchLeading)], static_cast<double>(stamps[i * 2]) * period, static_cast<double>(stamps[i * 2 + 1]) * period, batch.traceId);
        auto& totals = timingByKey[key];
        ++totals.count;
        totals.ms += ns / 1e6;
        totals.bytes += batch.timedBytes[i];
        (key >= ClassKey(CommandClass::DispatchLeading) && key < ClassKey(CommandClass::Count) ? timingClassMs : timingProgramMs) += ns / 1e6;
        intervals.emplace_back(stamps[i * 2], stamps[i * 2 + 1]);
        timingLaneIntervals[batch.lane == 1 ? 1 : 0].emplace_back(stamps[i * 2], stamps[i * 2 + 1]);
        if (const auto& families = TimingFamilyIndex(); !families.empty()) {
            if (const auto found = families.find(key); found != families.end()) {
                if (timingFamilyIntervals.size() < TimingFamilies().size()) timingFamilyIntervals.resize(TimingFamilies().size());
                timingFamilyIntervals[found->second].emplace_back(stamps[i * 2], stamps[i * 2 + 1]);
            }
        }
    }
    std::sort(intervals.begin(), intervals.end());
    std::uint64_t coveredTicks = 0, unionEnd = 0;
    for (const auto& [begin, end] : intervals) {
        const auto from = std::max(begin, unionEnd);
        if (end > from) coveredTicks += end - from;
        unionEnd = std::max(unionEnd, end);
    }
    timingUnionMs += static_cast<double>(coveredTicks) * period / 1e6;
    timingPeriodNs = period;
    ++timingBatches;
    if (!ProfileWindows::ClockDue(lastReport)) return;
    printGpuTiming("10 s");
    lock.unlock();
    reportBarriers();
}

void Recorder::CloseGpuTimingWindow(const char* label) {
    if (!GpuTimingEnabled()) return;
    {
        std::lock_guard lock(timingMutex);
        printGpuTiming(label);
    }
    reportBarriers();
}

namespace {

// The [gputime] line of the window so far, under timingMutex; resets the window's totals.
void printGpuTiming(const char* window) {
    const auto presents = timingPresents.exchange(0, std::memory_order_relaxed);
    const double perPresent = presents != 0 ? 1.0 / static_cast<double>(presents) : 0.0;
    std::vector<std::pair<std::uint64_t, TimingTotals>> hot;
    std::string classes;
    for (const auto& [key, totals] : timingByKey) {
        if (key >= Recorder::ClassKey(Recorder::CommandClass::DispatchLeading) && key < Recorder::ClassKey(Recorder::CommandClass::Count)) {
            char text[160];
            std::snprintf(text, sizeof(text), " %s x%llu %.1fms %.1fMiB (per present x%.1f %.2fms %.2fMiB)", CommandClassNames[key - Recorder::ClassKey(Recorder::CommandClass::DispatchLeading)], static_cast<unsigned long long>(totals.count), totals.ms, totals.bytes / 1048576.0, static_cast<double>(totals.count) * perPresent, totals.ms * perPresent, totals.bytes / 1048576.0 * perPresent);
            classes += text;
        } else {
            hot.emplace_back(key, totals);
        }
    }
    std::sort(hot.begin(), hot.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    // The first field stays the program sum: the measure scripts match on it.
    AgcDriver::ProfilePrint_nid_no_patch("[gputime] %.0f ms of GPU time in %llu batches over %s (batch %.0f ms first to last command; classes %.0f ms, all ranges %.0f ms, untimed %.0f ms outside every range; %llu presents; %llu ranges dropped at the %u cap); by program:", timingProgramMs, static_cast<unsigned long long>(timingBatches), window, timingBatchMs, timingClassMs, timingUnionMs, timingBatchMs - timingUnionMs, static_cast<unsigned long long>(presents), static_cast<unsigned long long>(timingDropped.exchange(0, std::memory_order_relaxed)), MaxTimedRanges);
    for (std::size_t i = 0; i < hot.size() && i < 12; ++i) AgcDriver::ProfilePrint_nid_no_patch(" 0x%llx x%llu %.0fms", static_cast<unsigned long long>(hot[i].first), static_cast<unsigned long long>(hot[i].second.count), hot[i].second.ms);
    AgcDriver::ProfilePrint_nid_no_patch("; by class:%s\n", classes.c_str());
    // Across batches and lanes: what the per-batch "all ranges" union cannot see.
    const auto ms = [](std::uint64_t ticks) { return static_cast<double>(ticks) * timingPeriodNs / 1e6; };
    const auto lane0 = GpuTimingUnion::UnionTicks(timingLaneIntervals[0]);
    const auto lane1 = GpuTimingUnion::UnionTicks(timingLaneIntervals[1]);
    auto both = timingLaneIntervals[0];
    both.insert(both.end(), timingLaneIntervals[1].begin(), timingLaneIntervals[1].end());
    const auto busy = GpuTimingUnion::UnionTicks(both);
    std::string families;
    for (std::size_t index = 0; index < TimingFamilies().size(); ++index) {
        const auto* ranges = index < timingFamilyIntervals.size() ? &timingFamilyIntervals[index] : nullptr;
        std::uint64_t sum = 0;
        if (ranges != nullptr) {
            for (const auto& [begin, end] : *ranges) sum += end > begin ? end - begin : 0;
        }
        char text[192];
        std::snprintf(text, sizeof(text), "; family %s: %zu ranges, sum %.1f ms, union %.1f ms", TimingFamilies()[index].name.c_str(), ranges != nullptr ? ranges->size() : std::size_t{0}, ms(sum), ranges != nullptr ? ms(GpuTimingUnion::UnionTicks(*ranges)) : 0.0);
        families += text;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[gputime-union] over %s: GPU busy (union of every timed range of both lanes) %.1f ms; lane 0 %.1f ms, lane 1 %.1f ms, overlap %.1f ms%s\n", window, ms(busy), ms(lane0), ms(lane1), ms(lane0 + lane1 - busy), families.c_str());
    for (auto& lane : timingLaneIntervals) lane.clear();
    for (auto& family : timingFamilyIntervals) family.clear();
    timingByKey.clear();
    timingProgramMs = timingClassMs = timingUnionMs = timingBatchMs = 0;
    timingBatches = 0;
}

}

bool Recorder::FlipReadCheck() {
    static const bool enabled = std::getenv("APS5_FLIP_READ_CHECK") != nullptr;
    return enabled;
}

std::vector<Recorder::Completed> Recorder::CompletedBatches(std::uint64_t afterSerial, std::uint64_t throughSerial, std::size_t& missing) const {
    std::vector<Completed> found;
    missing = 0;
    if (throughSerial <= afterSerial) return found;
    std::lock_guard lock(completedMutex);
    for (auto serial = afterSerial + 1; serial <= throughSerial; ++serial) {
        const auto& entry = completed[serial % completed.size()];
        if (entry.serial == serial) found.push_back(entry);
        else ++missing;
    }
    return found;
}

std::uint64_t Recorder::NewestSubmitted(std::chrono::steady_clock::time_point* submittedAt) const {
    std::lock_guard lock(completedMutex);
    if (submittedAt != nullptr) *submittedAt = newestSubmittedAt;
    return newestSubmitted;
}

std::size_t Recorder::UnsignaledBatches() const {
    return static_cast<std::size_t>(std::count_if(inFlight.begin(), inFlight.end(), [&](const auto& batch) { return !signaled(*batch); }));
}

void Recorder::Keep(std::shared_ptr<void> object, std::size_t bytes) {
    ensureOpen();
    if (asyncTimeline != VK_NULL_HANDLE) {
        // Held until the other lane's work recorded so far finished as well: an object retired by
        // one lane (an import's buffer, a pool's) may still be used by the other lane's batches.
        const int other = 1 - currentLane();
        if (auto* batch = lanes[static_cast<std::size_t>(other)].get(); batch != nullptr) batch->kept.push_back(object);
        else if (auto* flight = newestInFlight(other); flight != nullptr) flight->kept.push_back(object);
    }
    open->kept.push_back(std::move(object));
    open->keptBytes += bytes;
}

void Recorder::KeepThroughHold(std::shared_ptr<void> object) {
    GuestMemory::AssertGpuLockHeld("Recorder::KeepThroughHold");
    if (const auto hold = GuestMemory::GpuHoldSerial(); hold != holdKeptSerial) {
        holdKept.clear();
        holdKeptSerial = hold;
    }
    Keep(object);
    holdKept.push_back(std::move(object));
}

void Recorder::dropStaleHoldKept() {
    if (!holdKept.empty() && holdKeptSerial != GuestMemory::GpuHoldSerial() && GuestMemory::GpuMutex().HeldByThisThread()) holdKept.clear();
}

void Recorder::KeepBytes(const void* owner, std::size_t bytes) {
    if (owner == nullptr || bytes == 0) return;
    ensureOpen();
    if (open->keptOwners.insert(owner).second) open->keptBytes += bytes;
}

bool Recorder::RetireOldest() {
    if (!GuestMemory::GpuMutex().HeldByThisThread()) return false;
    if (inFlight.empty() && open != nullptr) Submit();
    if (inFlight.empty()) return false;
    auto batch = std::move(inFlight.front());
    inFlight.pop_front();
    finish(std::move(batch), true, 4, true);
    return true;
}

void Recorder::BoundKeptBytes() {
    if (!GuestMemory::GpuMutex().HeldByThisThread()) return;
    if (open != nullptr && open->keptBytes >= KeptBytesBudget) Submit();
    if (DeferredBytes() != 0 && inFlightKeptBytes + DeferredBytes() > 2 * KeptBytesBudget) DestroyDeferred(TakeDeferred(), false);
    while (!inFlight.empty() && inFlightKeptBytes > 2 * KeptBytesBudget) {
        auto batch = std::move(inFlight.front());
        inFlight.pop_front();
        finish(std::move(batch), true, 4, true);
    }
}

namespace {
std::size_t SnapshotPool(Recorder::SnapshotUse use) {
    return use == Recorder::SnapshotUse::Storage ? 0 : 1;
}
}

void Recorder::eraseDrawSnapshot(std::map<DrawSnapshotKey, DrawSnapshot>::iterator entry) {
    auto& pool = drawSnapshotPools[SnapshotPool(std::get<1>(entry->first))];
    pool.bytes -= std::get<2>(entry->first);
    pool.recency.erase(entry->second.recent);
    drawSnapshots.erase(entry);
}

Recorder::UploadSlice Recorder::DrawUpload(std::size_t bytes) {
    const VkDeviceSize alignment = std::max<VkDeviceSize>(context.limits.minStorageBufferOffsetAlignment, 16);
    auto offset = (drawUploadUsed + alignment - 1) & ~(alignment - 1);
    if (drawUpload == nullptr || offset + bytes > drawUpload->Bytes().size()) {
        drawUpload = std::make_shared<Buffer>(context, std::max(DrawUploadChunk, bytes), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        offset = 0;
    }
    drawUploadUsed = offset + bytes;
    return {drawUpload, offset, drawUpload->Bytes().data() + offset};
}

void Recorder::retireUnwrittenSnapshots(const std::array<std::uint64_t, 3>& stamp) {
    if (stamp == unwrittenStamp) return;
    unwrittenSnapshots.clear();
    unwrittenBytes = 0;
    unwrittenStamp = stamp;
}

std::shared_ptr<Buffer> Recorder::UnwrittenDrawSnapshot(std::uint64_t address, std::size_t bytes, const std::array<std::uint64_t, 3>& stamp, VkDeviceSize* offset) {
    retireUnwrittenSnapshots(stamp);
    const auto found = unwrittenSnapshots.find(address);
    if (found == unwrittenSnapshots.end() || found->second.bytes != bytes) return {};
    if (offset != nullptr) *offset = found->second.offset;
    return found->second.buffer;
}

void Recorder::NoteUnwrittenDrawSnapshot(std::uint64_t address, std::size_t bytes, const std::array<std::uint64_t, 3>& stamp, std::shared_ptr<Buffer> buffer, VkDeviceSize offset) {
    retireUnwrittenSnapshots(stamp);
    if (const auto found = unwrittenSnapshots.find(address); found != unwrittenSnapshots.end()) {
        unwrittenBytes -= found->second.bytes;
        unwrittenSnapshots.erase(found);
    }
    if (unwrittenSnapshots.size() >= UnwrittenSnapshotEntries || bytes > DrawSnapshotBudget - unwrittenBytes) return;
    unwrittenSnapshots.emplace(address, UnwrittenSnapshot{bytes, std::move(buffer), offset});
    unwrittenBytes += bytes;
}

std::shared_ptr<Buffer> Recorder::ReusableDrawSnapshot(std::uint64_t address, std::size_t bytes, SnapshotUse use, std::uint32_t* derived, std::uint64_t generation, VkDeviceSize* offset) {
    auto found = use == SnapshotUse::Vertex ? drawSnapshots.lower_bound({address, use, bytes}) : drawSnapshots.find({address, use, bytes});
    if (found == drawSnapshots.end() || std::get<0>(found->first) != address || std::get<1>(found->first) != use) {
        if (use != SnapshotUse::Storage || offset == nullptr) return {};
        return containingDrawSnapshot(address, bytes, offset);
    }
    if (offset != nullptr) *offset = 0;
    const bool sameRegistry = found->second.registryGeneration == GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    if (!sameRegistry || !GuestMemory::UnchangedSince(address, bytes, found->second.generation)) {
        if (!sameRegistry || generation == 0 || use != SnapshotUse::Storage || !refreshDrawSnapshot(found->second, address, bytes)) {
            eraseDrawSnapshot(found);
            return {};
        }
        found->second.generation = generation;
    }
    auto& recency = drawSnapshotPools[SnapshotPool(use)].recency;
    recency.splice(recency.end(), recency, found->second.recent);
    if (derived != nullptr) *derived = found->second.derived;
    return found->second.buffer;
}

std::shared_ptr<Buffer> Recorder::containingDrawSnapshot(std::uint64_t address, std::size_t bytes, VkDeviceSize* offset) {
    const VkDeviceSize alignment = std::max<VkDeviceSize>(context.limits.minStorageBufferOffsetAlignment, 4);
    const auto registry = GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    auto entry = drawSnapshots.upper_bound({address, SnapshotUse::Storage, std::numeric_limits<std::size_t>::max()});
    for (std::size_t probe = 0; probe < ContainingSnapshotProbes && entry != drawSnapshots.begin(); ++probe) {
        --entry;
        const auto& [start, use, held] = entry->first;
        if (use != SnapshotUse::Storage || start + held < address + bytes || (address - start) % alignment != 0) continue;
        if (entry->second.registryGeneration != registry || !GuestMemory::UnchangedSince(address, bytes, entry->second.generation)) continue;
        auto& recency = drawSnapshotPools[SnapshotPool(use)].recency;
        recency.splice(recency.end(), recency, entry->second.recent);
        *offset = address - start;
        return entry->second.buffer;
    }
    return {};
}

bool Recorder::DrawSnapshotGpuWrittenOnly(std::uint64_t address, std::size_t bytes) const {
    const auto found = drawSnapshots.find({address, SnapshotUse::Storage, bytes});
    if (found == drawSnapshots.end() || found->second.registryGeneration != GuestAllocations::GuestAllocationsGeneration_nid_postfix()) return false;
    const auto generation = found->second.generation;
    if (generation == 0 || GuestMemory::UnchangedSince(address, bytes, generation)) return false;
    const auto count = static_cast<std::size_t>((address + bytes - 1) / GuestMemory::HashBlockBytes - address / GuestMemory::HashBlockBytes + 1);
    struct Scratch {
        std::vector<std::uint64_t> generations;
        std::vector<std::uint8_t> changed;
        std::vector<std::uint8_t> cpu;
    };
    auto& scratch = HostThreadLocal<Scratch, Scratch>();
    scratch.generations.assign(count, generation);
    scratch.changed.assign(count, GuestMemory::BlockWritten);
    scratch.cpu.assign(count, 1);
    if (!GuestMemory::ChangedBlocks(address, bytes, scratch.generations, scratch.changed, scratch.cpu)) return false;
    return std::none_of(scratch.cpu.begin(), scratch.cpu.end(), [](std::uint8_t cpu) { return cpu != 0; });
}

bool Recorder::refreshDrawSnapshot(DrawSnapshot& entry, std::uint64_t address, std::size_t bytes) {
    const auto held = entry.buffer->Bytes();
    if (held.size() != bytes || bytes == 0) return false;
    constexpr std::uint64_t block = 65536;
    const auto aligned = address / block * block;
    const auto end = address + bytes;
    const auto count = static_cast<std::size_t>((end - 1) / block - address / block + 1);
    struct Scratch {
        std::vector<std::uint64_t> generations;
        std::vector<std::uint8_t> changed;
        std::vector<std::pair<std::size_t, std::size_t>> differing;
        std::vector<CompareSpan> spans;
        std::vector<std::uint8_t> equal;
    };
    auto& scratch = HostThreadLocal<Scratch, Scratch>();
    auto& generations = scratch.generations;
    auto& changed = scratch.changed;
    auto& differing = scratch.differing;
    auto& spans = scratch.spans;
    auto& equal = scratch.equal;
    generations.assign(count, entry.generation);
    changed.assign(count, GuestMemory::BlockWritten);
    differing.clear();
    spans.clear();
    const bool sole = entry.buffer.use_count() == 1;
    GuestMemory::ChangedBlocks(address, bytes, generations, changed);
    for (std::size_t k = 0; k < count; ++k) {
        if (changed[k] == GuestMemory::BlockUnchanged) continue;
        const auto from = std::max(address, aligned + k * block);
        const auto to = std::min(end, aligned + (k + 1) * block);
        const auto offset = static_cast<std::size_t>(from - address);
        spans.push_back({held.data() + offset, reinterpret_cast<const void*>(from), static_cast<std::size_t>(to - from)});
    }
    equal.assign(spans.size(), 0);
    static const bool profileRefresh = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    const auto compareStart = profileRefresh ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    CompareSpans(spans, equal);
    if (profileRefresh) {
        // Diagnostic (APS5_PROFILE_DRAW): draw snapshots refreshed by comparing their stamped blocks, by buffer: calls,
        // bytes compared, bytes found different, compare time; [draw-snapshot-refresh] every 10 s, top 6 by time.
        struct Refreshes { std::uint64_t calls = 0, compared = 0, different = 0, cpuBlocks = 0, cpuDifferent = 0, driverBlocks = 0, driverDifferent = 0; double ms = 0; };
        static std::mutex refreshMutex;
        static std::map<std::pair<std::uint64_t, std::size_t>, Refreshes> refreshes;
        static auto refreshReport = std::chrono::steady_clock::now();
        // Which stamps moved the compared blocks: a collect (CPU store) or only the driver's MarkWritten (GPU writes).
        std::vector<std::uint8_t> cpu(count, 1), unused(count, 0);
        GuestMemory::ChangedBlocks(address, bytes, generations, unused, cpu);
        std::uint64_t compared = 0, different = 0, cpuBlocks = 0, cpuDifferent = 0, driverBlocks = 0, driverDifferent = 0;
        for (std::size_t k = 0, s = 0; k < count && s < spans.size(); ++k) {
            if (changed[k] == GuestMemory::BlockUnchanged) continue;
            compared += spans[s].bytes;
            if (equal[s] == 0) different += spans[s].bytes;
            (cpu[k] != 0 ? cpuBlocks : driverBlocks) += 1;
            if (equal[s] == 0) (cpu[k] != 0 ? cpuDifferent : driverDifferent) += 1;
            ++s;
        }
        std::lock_guard refreshLock(refreshMutex);
        auto& entryStats = refreshes[{address, bytes}];
        ++entryStats.calls;
        entryStats.compared += compared;
        entryStats.different += different;
        entryStats.cpuBlocks += cpuBlocks;
        entryStats.cpuDifferent += cpuDifferent;
        entryStats.driverBlocks += driverBlocks;
        entryStats.driverDifferent += driverDifferent;
        entryStats.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compareStart).count();
        if (std::chrono::steady_clock::now() - refreshReport >= std::chrono::seconds(10)) {
            refreshReport = std::chrono::steady_clock::now();
            std::vector<std::pair<double, std::pair<std::uint64_t, std::size_t>>> order;
            for (const auto& [key, stats] : refreshes) order.emplace_back(stats.ms, key);
            std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            std::string line;
            for (std::size_t i = 0; i < order.size() && i < 6; ++i) {
                const auto& stats = refreshes[order[i].second];
                char item[320];
                std::snprintf(item, sizeof(item), "\n  0x%llx+%zu: %llu calls, compared %.1f MiB, different %.1f MiB, %.0f ms; blocks cpu %llu (different %llu), driver-only %llu (different %llu)", static_cast<unsigned long long>(order[i].second.first), order[i].second.second, static_cast<unsigned long long>(stats.calls), stats.compared / 1048576.0, stats.different / 1048576.0, stats.ms, static_cast<unsigned long long>(stats.cpuBlocks), static_cast<unsigned long long>(stats.cpuDifferent), static_cast<unsigned long long>(stats.driverBlocks), static_cast<unsigned long long>(stats.driverDifferent));
                line += item;
            }
            AgcDriver::ProfilePrint_nid_no_patch("[draw-snapshot-refresh] (10 s) %zu buffers:%s\n", refreshes.size(), line.c_str());
            refreshes.clear();
        }
    }
    for (std::size_t k = 0; k < spans.size(); ++k) {
        if (equal[k] != 0) continue;
        const auto offset = static_cast<std::size_t>(static_cast<const std::byte*>(spans[k].first) - held.data());
        const auto length = spans[k].bytes;
        if (!sole) return false;
        if (!differing.empty() && differing.back().first + differing.back().second == offset) differing.back().second += length;
        else differing.emplace_back(offset, length);
    }
    for (const auto& [offset, length] : differing) std::memcpy(held.data() + offset, reinterpret_cast<const void*>(address + offset), length);
    return true;
}

void Recorder::KeepDrawSnapshot(std::uint64_t address, std::size_t bytes, std::uint64_t generation, std::uint64_t registryGeneration, std::shared_ptr<Buffer> buffer, SnapshotUse use, std::uint32_t derived) {
    const bool storage = use == SnapshotUse::Storage;
    const auto budget = storage ? DrawSnapshotBudget : DrawInputBudget;
    const auto maxEntries = storage ? DrawSnapshotEntries : DrawInputEntries;
    auto& pool = drawSnapshotPools[SnapshotPool(use)];
    if (generation == 0 || bytes > budget) return;
    if (use == SnapshotUse::Vertex) {
        for (auto it = drawSnapshots.lower_bound({address, use, 0}); it != drawSnapshots.end() && std::get<0>(it->first) == address && std::get<1>(it->first) == use && std::get<2>(it->first) <= bytes;) eraseDrawSnapshot(it++);
    } else if (const auto found = drawSnapshots.find({address, use, bytes}); found != drawSnapshots.end()) {
        eraseDrawSnapshot(found);
    }
    while (!pool.recency.empty() && (pool.bytes + bytes > budget || pool.recency.size() >= maxEntries)) eraseDrawSnapshot(drawSnapshots.find(pool.recency.front()));
    const DrawSnapshotKey key{address, use, bytes};
    pool.recency.push_back(key);
    try {
        drawSnapshots.emplace(key, DrawSnapshot{generation, registryGeneration, std::prev(pool.recency.end()), std::move(buffer), derived});
    } catch (...) {
        pool.recency.pop_back();
        throw;
    }
    pool.bytes += bytes;
}

Recorder::OwnedSnapshot& Recorder::ownedSnapshotEntry(const OwnedSnapshotKey& key) {
    if (const auto found = ownedSnapshots.find(key); found != ownedSnapshots.end()) {
        ownedSnapshotRecency.splice(ownedSnapshotRecency.end(), ownedSnapshotRecency, found->second.recent);
        return found->second;
    }
    while (!ownedSnapshotRecency.empty() && ownedSnapshots.size() >= OwnedSnapshotEntries) {
        const auto oldest = ownedSnapshots.find(ownedSnapshotRecency.front());
        dropOwnedSnapshotBuffer(oldest->second);
        ownedSnapshotRecency.pop_front();
        ownedSnapshots.erase(oldest);
    }
    ownedSnapshotRecency.push_back(key);
    auto& entry = ownedSnapshots[key];
    entry.recent = std::prev(ownedSnapshotRecency.end());
    return entry;
}

void Recorder::dropOwnedSnapshotBuffer(OwnedSnapshot& entry) {
    if (entry.buffer == nullptr) return;
    ownedSnapshotBytes -= entry.buffer->Bytes().size();
    entry.buffer.reset();
    entry.words.clear();
}

namespace {

std::atomic<std::uint64_t> ownedVerified{0}, ownedVerifyDiffering{0}, ownedVerifyTurns{0};
std::atomic<std::int64_t> ownedVerifyWindow{0};

bool ownedVerifyTurn() {
    static const std::uint64_t perWindow = [] {
        const char* value = std::getenv("APS5_VERIFY_OWNED_SNAPSHOTS");
        return value != nullptr ? static_cast<std::uint64_t>(std::strtoull(value, nullptr, 10)) : std::uint64_t{0};
    }();
    if (perWindow == 0) return false;
    const auto window = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count() / 10;
    auto seen = ownedVerifyWindow.load(std::memory_order_relaxed);
    if (seen != window && ownedVerifyWindow.compare_exchange_strong(seen, window)) ownedVerifyTurns.store(0, std::memory_order_relaxed);
    return ownedVerifyTurns.fetch_add(1, std::memory_order_relaxed) < perWindow;
}

}

std::array<std::uint64_t, 2> Recorder::OwnedSnapshotVerifyCounts() {
    return {ownedVerified.load(std::memory_order_relaxed), ownedVerifyDiffering.load(std::memory_order_relaxed)};
}

std::shared_ptr<Buffer> Recorder::OwnedDrawSnapshot(std::uint64_t address, std::size_t bytes, bool& arm, OwnedSnapshotMiss& miss, SnapshotUse use, std::uint32_t* derived) {
    arm = true;
    miss = OwnedSnapshotMiss::Absent;
    const auto found = ownedSnapshots.find({address, bytes, use});
    if (found == ownedSnapshots.end()) return {};
    auto& entry = found->second;
    ownedSnapshotRecency.splice(ownedSnapshotRecency.end(), ownedSnapshotRecency, entry.recent);
    if (entry.buffer != nullptr) {
        if (entry.registryGeneration != GuestAllocations::GuestAllocationsGeneration_nid_postfix() || entry.forgetSerial != GuestMemory::ForgetSerial()) {
            miss = OwnedSnapshotMiss::Mapping;
        } else if (!GuestMemory::OwnedWordsHold(address, bytes, entry.words)) {
            miss = OwnedSnapshotMiss::WordsMoved;
            entry.backoff = static_cast<std::uint8_t>(std::min<unsigned>(entry.backoff + 1u, 6u));
            entry.skip = static_cast<std::uint16_t>((1u << entry.backoff) - 1u);
        } else if (!GuestMemory::OwnedProofHolds(address, bytes, entry.words, entry.since, true)) {
            miss = OwnedSnapshotMiss::StampsMoved;
        } else {
            miss = OwnedSnapshotMiss::None;
            entry.backoff = 0;
            if (ownedVerifyTurn()) {
                const auto held = entry.buffer->Bytes();
                const bool same = held.size() >= bytes && std::memcmp(held.data(), reinterpret_cast<const void*>(address), bytes) == 0;
                ownedVerified.fetch_add(1, std::memory_order_relaxed);
                if (!same) {
                    ownedVerifyDiffering.fetch_add(1, std::memory_order_relaxed);
                    std::fprintf(stderr, "[draw-snapshots] owned verify: 0x%llx+0x%zx (use %u, since %llu): the proof held and the copy differs from guest memory\n", static_cast<unsigned long long>(address), bytes, static_cast<unsigned>(use), static_cast<unsigned long long>(entry.since));
                }
            }
            if (derived != nullptr) *derived = entry.derived;
            return entry.buffer;
        }
        dropOwnedSnapshotBuffer(entry);
        if (miss != OwnedSnapshotMiss::WordsMoved) return {};
    }
    if (entry.skip != 0) {
        --entry.skip;
        arm = false;
        if (miss == OwnedSnapshotMiss::Absent) miss = OwnedSnapshotMiss::BackingOff;
    }
    return {};
}

void Recorder::KeepOwnedDrawSnapshot(std::uint64_t address, std::size_t bytes, std::vector<std::uint64_t> words, std::uint64_t since, std::uint64_t registryGeneration, std::uint64_t forgetSerial, std::shared_ptr<Buffer> buffer, SnapshotUse use, std::uint32_t derived) {
    if (since == 0 || (forgetSerial & 1u) != 0 || buffer == nullptr || bytes > OwnedSnapshotBudget) return;
    const OwnedSnapshotKey key{address, bytes, use};
    auto& entry = ownedSnapshotEntry(key);
    dropOwnedSnapshotBuffer(entry);
    for (auto it = ownedSnapshotRecency.begin(); it != ownedSnapshotRecency.end() && ownedSnapshotBytes + bytes > OwnedSnapshotBudget;) {
        auto& other = ownedSnapshots.find(*it)->second;
        ++it;
        if (&other != &entry) dropOwnedSnapshotBuffer(other);
    }
    entry.words = std::move(words);
    entry.since = since;
    entry.registryGeneration = registryGeneration;
    entry.forgetSerial = forgetSerial;
    entry.derived = derived;
    ownedSnapshotBytes += buffer->Bytes().size();
    entry.buffer = std::move(buffer);
}

void Recorder::RefuseOwnedDrawSnapshot(std::uint64_t address, std::size_t bytes, SnapshotUse use) {
    auto& entry = ownedSnapshotEntry({address, bytes, use});
    dropOwnedSnapshotBuffer(entry);
    entry.backoff = static_cast<std::uint8_t>(std::min<unsigned>(entry.backoff + 1u, 6u));
    entry.skip = static_cast<std::uint16_t>((1u << entry.backoff) - 1u);
}

std::optional<std::optional<std::uint32_t>> Recorder::GpuWrittenHighestIndex(std::uint64_t address, std::size_t bytes, SnapshotUse use) const {
    const auto found = indexRanges.find({address, use, bytes});
    if (found == indexRanges.end() || found->second.registryGeneration != GuestAllocations::GuestAllocationsGeneration_nid_postfix()) return std::nullopt;
    const auto generation = found->second.generation;
    if (generation == 0 || GuestMemory::UnchangedSince(address, bytes, generation)) return std::nullopt;
    const auto count = static_cast<std::size_t>((address + bytes - 1) / GuestMemory::HashBlockBytes - address / GuestMemory::HashBlockBytes + 1);
    struct Scratch {
        std::vector<std::uint64_t> generations;
        std::vector<std::uint8_t> changed;
        std::vector<std::uint8_t> cpu;
    };
    auto& scratch = HostThreadLocal<Scratch, Scratch>();
    scratch.generations.assign(count, generation);
    scratch.changed.assign(count, GuestMemory::BlockWritten);
    scratch.cpu.assign(count, 1);
    if (!GuestMemory::ChangedBlocks(address, bytes, scratch.generations, scratch.changed, scratch.cpu)) return std::nullopt;
    for (std::size_t k = 0; k < count; ++k) {
        if (scratch.changed[k] != GuestMemory::BlockUnchanged && scratch.cpu[k] != 0) return std::nullopt;
    }
    return found->second.highest;
}

std::uint64_t Recorder::KeptHighestIndexGeneration(std::uint64_t address, std::size_t bytes, SnapshotUse use) const {
    const auto found = indexRanges.find({address, use, bytes});
    return found != indexRanges.end() ? found->second.generation : 0;
}

bool Recorder::KnownHighestIndex(std::uint64_t address, std::size_t bytes, SnapshotUse use, std::optional<std::uint32_t>& highest) {
    const auto found = indexRanges.find({address, use, bytes});
    if (found == indexRanges.end()) return false;
    if (found->second.registryGeneration != GuestAllocations::GuestAllocationsGeneration_nid_postfix() || !GuestMemory::UnchangedSince(address, bytes, found->second.generation)) {
        indexRangeRecency.erase(found->second.recent);
        indexRanges.erase(found);
        return false;
    }
    indexRangeRecency.splice(indexRangeRecency.end(), indexRangeRecency, found->second.recent);
    highest = found->second.highest;
    return true;
}

void Recorder::KeepHighestIndex(std::uint64_t address, std::size_t bytes, SnapshotUse use, std::uint64_t generation, std::uint64_t registryGeneration, std::optional<std::uint32_t> highest) {
    Require(use != SnapshotUse::Storage && use != SnapshotUse::Vertex, "a highest index belongs to an index buffer");
    if (generation == 0) return;
    const DrawSnapshotKey key{address, use, bytes};
    if (const auto found = indexRanges.find(key); found != indexRanges.end()) {
        indexRangeRecency.erase(found->second.recent);
        indexRanges.erase(found);
    }
    while (indexRanges.size() >= IndexRangeEntries) {
        indexRanges.erase(indexRangeRecency.front());
        indexRangeRecency.pop_front();
    }
    indexRangeRecency.push_back(key);
    try {
        indexRanges.emplace(key, IndexRange{generation, registryGeneration, std::prev(indexRangeRecency.end()), highest});
    } catch (...) {
        indexRangeRecency.pop_back();
        throw;
    }
}

void Recorder::OweHostRead() {
    ensureOpen();
    open->hostReadOwed = true;
}

void Recorder::OnComplete(std::function<void()> action) {
    ensureOpen();
    open->completions.push_back(std::move(action));
    ++open->writeBackCompletionCount;
    writeBackCompletions.fetch_add(1, std::memory_order_acq_rel);
}

bool Recorder::noteWrite(std::uint64_t address, std::size_t bytes, bool ownLabel, int value, std::int64_t word) {
    CaptureTrace::Log("buffer-write batch=%llu address=%llx bytes=%zu label=%d", static_cast<unsigned long long>(submissions + 1), static_cast<unsigned long long>(address), bytes, ownLabel);
    if (bytes == 0) return false;
    ensureOpen();
    const auto end = address + bytes;
    open->writes.emplace_back(address, end);
    open->writeNotes.push_back(++writeNoteCount);
    noteWriteOrigin(writeNoteCount, address, end);
    if (!ownLabel) NoteWriteOverLabels(address, end, writeNoteCount);
    if (published != nullptr && !SnapshotCovers(published.get(), address, end)) published = nullptr;
    open->writeValues.push_back(static_cast<std::int16_t>(value));
    open->writeWords.push_back(word);
    if (!ownLabel) markOverwritten(address, end);
    // A poller waiting on this range learns that the open batch may now hold its producer.
    if (activeRecorder == this) writeGeneration.fetch_add(1, std::memory_order_release);
    // Consecutive dispatches write the same output buffers: a range the snapshot already contains
    // leaves the published union unchanged, so the O(N log N) rebuild is skipped.
    if (SnapshotCovers(address, end)) {
        ++snapshotCovered;
        return false;
    }
    return true;
}

void Recorder::noteWriteOn(Batch& batch, std::uint64_t address, std::size_t bytes, bool ownLabel) {
    if (bytes == 0) return;
    if (&batch == open.get()) {
        if (!noteWrite(address, bytes, ownLabel)) return;
        const std::array ranges{std::pair{address, address + bytes}};
        publishPendingWrites(ranges);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return;
    }
    // An in-flight batch: its range joins the snapshot at once (the completion that stores it runs
    // when the batch finishes, and the hook must sync for a CPU read until then). The generation
    // moves as well, so a poller re-consults the label table for a completion label.
    batch.writes.emplace_back(address, address + bytes);
    batch.writeNotes.push_back(++writeNoteCount);
    noteWriteOrigin(writeNoteCount, address, address + bytes);
    if (!ownLabel) NoteWriteOverLabels(address, address + bytes, writeNoteCount);
    if (published != nullptr && !SnapshotCovers(published.get(), address, address + bytes)) published = nullptr;
    batch.writeValues.push_back(-1);
    batch.writeWords.push_back(-1);
    if (!ownLabel) markOverwritten(address, address + bytes);
    if (activeRecorder == this) writeGeneration.fetch_add(1, std::memory_order_release);
    if (!SnapshotCovers(address, address + bytes)) {
        const std::array ranges{std::pair{address, address + bytes}};
        publishPendingWrites(ranges);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void Recorder::markOverwritten(std::uint64_t address, std::uint64_t end) {
    if (recordedLabels.load(std::memory_order_relaxed) == 0) return;
    std::lock_guard tableLock(labelTableMutex);
    // A dword overlaps the range when it starts before the end and ends after the start.
    for (auto it = labels.lower_bound(address >= 3 ? address - 3 : 0); it != labels.end() && it->first < end; ++it) it->second.overwritten = true;
}

void Recorder::NotePendingWrite(std::uint64_t address, std::size_t bytes) {
    if (!noteWrite(address, bytes)) return;
    const std::array ranges{std::pair{address, address + bytes}};
    publishPendingWrites(ranges);
    // The note precedes this thread's vkQueueSubmit and the label another queue polls for; the
    // fence makes that order hold without relying on x86 store ordering.
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void Recorder::NotePendingFill(std::uint64_t address, std::size_t bytes, std::uint8_t value) {
    if (!noteWrite(address, bytes, false, value, value * std::int64_t{0x01010101})) return;
    const std::array ranges{std::pair{address, address + bytes}};
    publishPendingWrites(ranges);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void Recorder::NotePendingWordFill(std::uint64_t address, std::size_t bytes, std::uint32_t word) {
    const int value = word == (word & 0xffu) * 0x01010101u ? static_cast<int>(word & 0xffu) : -1;
    if (!noteWrite(address, bytes, false, value, word)) return;
    const std::array ranges{std::pair{address, address + bytes}};
    publishPendingWrites(ranges);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void Recorder::NotePendingWrites(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges) {
    bool publish = false;
    for (const auto& [begin, end] : ranges) {
        if (end > begin && noteWrite(begin, static_cast<std::size_t>(end - begin))) publish = true;
    }
    if (!publish) return;
    publishPendingWrites(ranges);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void Recorder::publishPendingWrites(std::span<const std::pair<std::uint64_t, std::uint64_t>> additions) const {
    static_cast<void>(additions);
    if (activeRecorder != this) return;
    const auto started = DrawProfiled() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::vector<::AgcDriver::Graphics::PendingWriteRanges::Source> sources;
    sources.reserve(lanes.size() + inFlight.size() + finishing.size());
    const auto add = [&](const Batch& batch) { sources.push_back({&batch, batch.writes, batch.writeNotes}); };
    forEachOpen(add);
    for (const auto& batch : inFlight) add(*batch);
    for (const auto* batch : finishing) add(*batch);
    auto incremental = pendingWriteRanges.Publish(sources, pendingWrites.load(std::memory_order_acquire));
    published = incremental.snapshot;
    pendingWrites.store(std::move(incremental.snapshot), std::memory_order_release);
    publishGeneration.fetch_add(1, std::memory_order_release);
    if (incremental.rebuilt) ++snapshotRebuilds;
    if (DrawProfiled()) snapshotRebuildMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
}

bool Recorder::overlaps(const Batch& batch, std::uint64_t address, std::uint64_t end) {
    for (const auto& [begin, finish] : batch.writes) {
        if (address < finish && begin < end) return true;
    }
    return false;
}

bool Recorder::PendingWriteOverlaps(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return false;
    if (published != nullptr && !SnapshotOverlaps(published.get(), address, bytes)) return false;
    const auto end = address + bytes;
    if (anyOpen([&](const Batch& batch) { return overlaps(batch, address, end); })) return true;
    for (const auto& batch : inFlight) {
        if (overlaps(*batch, address, end)) return true;
    }
    return false;
}

bool Recorder::PendingWriteOtherLane(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return false;
    const auto end = address + bytes;
    const int lane = currentLane();
    for (std::size_t index = 0; index < lanes.size(); ++index) {
        if (static_cast<int>(index) != lane && lanes[index] != nullptr && overlaps(*lanes[index], address, end)) return true;
    }
    for (const auto& batch : inFlight) {
        if (batch->lane != lane && overlaps(*batch, address, end)) return true;
    }
    return false;
}

bool Recorder::OpenWriteOverlaps(std::uint64_t address, std::size_t bytes) const {
    return bytes != 0 && anyOpen([&](const Batch& batch) { return overlaps(batch, address, address + bytes); });
}

std::uint64_t Recorder::PendingWriterSerial(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return 0;
    const auto end = address + bytes;
    const auto writes = [&](const Batch& batch) { return overlaps(batch, address, end) || readOverlap(batch, address, end, ReadKind::AddressBased).has_value(); };
    if (anyOpen(writes)) return OpenSerial();
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
        if (writes(**it)) return (*it)->serial;
    }
    return 0;
}

std::uint64_t Recorder::PendingLeaseSerial(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return 0;
    const auto end = address + bytes;
    const auto leases = [&](const Batch& batch) { return readOverlap(batch, address, end, ReadKind::AddressBased).has_value(); };
    if (open != nullptr && leases(*open)) return OpenSerial();
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
        if (leases(**it)) return (*it)->serial;
    }
    return 0;
}

bool Recorder::LaneWriterOverlaps(int lane, std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return false;
    const auto end = address + bytes;
    const auto writes = [&](const Batch& batch) { return batch.lane == lane && (overlaps(batch, address, end) || readOverlap(batch, address, end, ReadKind::AddressBased).has_value()); };
    return anyOpen(writes) || std::any_of(inFlight.begin(), inFlight.end(), [&](const auto& batch) { return writes(*batch); });
}

std::uint64_t Recorder::PendingWriterSerial(std::uint64_t address, std::size_t bytes, std::span<const std::uint64_t> exceptNotes) const {
    if (exceptNotes.empty()) return PendingWriterSerial(address, bytes);
    if (bytes == 0) return 0;
    const auto end = address + bytes;
    const auto writes = [&](const Batch& batch) {
        for (std::size_t index = 0; index < batch.writes.size(); ++index) {
            const auto& [begin, finish] = batch.writes[index];
            if (address >= finish || begin >= end) continue;
            if (index < batch.writeNotes.size() && std::find(exceptNotes.begin(), exceptNotes.end(), batch.writeNotes[index]) != exceptNotes.end()) continue;
            return true;
        }
        return readOverlap(batch, address, end, ReadKind::AddressBased).has_value();
    };
    if (anyOpen(writes)) return OpenSerial();
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
        if (writes(**it)) return (*it)->serial;
    }
    return 0;
}

bool Recorder::signaled(const Batch& batch) const {
    return batch.submitted && fenceStatus(batch.fence) == VK_SUCCESS;
}

bool Recorder::PendingWriteSettled(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return true;
    const auto end = address + bytes;
    if (anyOpen([&](const Batch& batch) { return overlaps(batch, address, end); })) return false;
    for (const auto& batch : inFlight) {
        if (overlaps(*batch, address, end) && !signaled(*batch)) return false;
    }
    return true;
}

std::uint64_t Recorder::LastWriteNote(std::uint64_t address, std::size_t bytes) const {
    if (open == nullptr || open->writes.empty() || open->writeNotes.size() != open->writes.size()) return 0;
    if (open->writes.back() != std::pair<std::uint64_t, std::uint64_t>{address, address + bytes}) return 0;
    return open->writeNotes.back() == writeNoteCount ? writeNoteCount : 0;
}

std::uint64_t Recorder::NewestWriteNote(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return 0;
    const auto end = address + bytes;
    std::uint64_t newest = 0;
    const auto scan = [&](const Batch& batch) {
        for (std::size_t i = 0; i < batch.writes.size(); ++i) {
            if (address < batch.writes[i].second && batch.writes[i].first < end) newest = std::max(newest, batch.writeNotes[i]);
        }
    };
    forEachOpen(scan);
    for (const auto& batch : inFlight) scan(*batch);
    return newest;
}

std::vector<Recorder::PendingWrite> Recorder::PendingWritesOver(std::uint64_t address, std::size_t bytes) const {
    std::vector<PendingWrite> found;
    if (bytes == 0) return found;
    const auto end = address + bytes;
    const auto scan = [&](const Batch& batch) {
        for (std::size_t i = 0; i < batch.writes.size(); ++i) {
            if (address < batch.writes[i].second && batch.writes[i].first < end) found.push_back({batch.writes[i].first, batch.writes[i].second, batch.writeNotes[i], batch.writeValues[i], batch.writeWords[i]});
        }
    };
    forEachOpen(scan);
    for (const auto& batch : inFlight) scan(*batch);
    return found;
}

void Recorder::PendingWriteRanges(std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges) const {
    ranges.clear();
    forEachOpen([&](const Batch& batch) { ranges.insert(ranges.end(), batch.writes.begin(), batch.writes.end()); });
    for (const auto& batch : inFlight) ranges.insert(ranges.end(), batch->writes.begin(), batch->writes.end());
}

bool Recorder::ReadTracking() {
    return ReadTrackingEnabled();
}

void Recorder::NotePendingRead(std::uint64_t address, std::size_t bytes, ReadKind kind) {
    CaptureTrace::Log("buffer-read batch=%llu address=%llx bytes=%zu kind=%d", static_cast<unsigned long long>(submissions + 1), static_cast<unsigned long long>(address), bytes, static_cast<int>(kind));
    if (bytes == 0 || !ReadTrackingEnabled()) return;
    ensureOpen();
    open->reads.push_back({address, address + bytes, kind});
    readsNoted.fetch_add(1, std::memory_order_relaxed);
}

void Recorder::NotePendingReads(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, ReadKind kind) {
    if (ranges.empty() || !ReadTrackingEnabled()) return;
    ensureOpen();
    for (const auto& [begin, end] : ranges) {
        CaptureTrace::Log("buffer-read batch=%llu address=%llx bytes=%llu kind=%d", static_cast<unsigned long long>(submissions + 1), static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end - begin), static_cast<int>(kind));
        if (end > begin) open->reads.push_back({begin, end, kind});
    }
    readsNoted.fetch_add(ranges.size(), std::memory_order_relaxed);
}

bool Recorder::ValidReadList(const ReadList& ranges) {
    for (std::size_t index = 0; index < ranges.size(); ++index) {
        if (ranges[index].second <= ranges[index].first) return false;
        if (index != 0 && ranges[index].first < ranges[index - 1].second) return false;
    }
    return true;
}

void Recorder::NotePendingReadList(std::shared_ptr<const ReadList> ranges, ReadKind kind) {
    if (ranges == nullptr || ranges->empty() || !ReadTrackingEnabled()) return;
    if (CaptureTrace::Enabled() || FlipReadCheck()) {
        NotePendingReads(*ranges, kind);
        return;
    }
    ensureOpen();
    readsNoted.fetch_add(ranges->size(), std::memory_order_relaxed);
    for (const auto& note : open->readLists) {
        if (note.ranges == ranges && note.kind == kind) return;
    }
    open->readLists.push_back({std::move(ranges), open->reads.size(), kind});
}

std::optional<Recorder::ReadKind> Recorder::readOverlap(const Batch& batch, std::uint64_t address, std::uint64_t end, std::optional<ReadKind> only) {
    const auto listOverlaps = [&](const Batch::ReadListNote& note) {
        if (only.has_value() && note.kind != *only) return false;
        const auto& list = *note.ranges;
        const auto found = std::partition_point(list.begin(), list.end(), [&](const auto& range) { return range.second <= address; });
        return found != list.end() && found->first < end;
    };
    std::size_t next = 0;
    for (std::size_t index = 0; index < batch.reads.size(); ++index) {
        for (; next < batch.readLists.size() && batch.readLists[next].position == index; ++next) {
            if (listOverlaps(batch.readLists[next])) return batch.readLists[next].kind;
        }
        const auto& read = batch.reads[index];
        if ((!only.has_value() || read.kind == *only) && address < read.end && read.begin < end) return read.kind;
    }
    for (; next < batch.readLists.size(); ++next) {
        if (listOverlaps(batch.readLists[next])) return batch.readLists[next].kind;
    }
    return std::nullopt;
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> Recorder::notedReads(const Batch& batch) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> result;
    std::size_t next = 0;
    const auto expand = [&](std::size_t position) {
        for (; next < batch.readLists.size() && batch.readLists[next].position == position; ++next) result.insert(result.end(), batch.readLists[next].ranges->begin(), batch.readLists[next].ranges->end());
    };
    for (std::size_t index = 0; index < batch.reads.size(); ++index) {
        expand(index);
        result.emplace_back(batch.reads[index].begin, batch.reads[index].end);
    }
    expand(batch.reads.size());
    return result;
}

bool Recorder::PendingReadOverlaps(std::uint64_t address, std::size_t bytes, bool ignoreSignaled) const {
    if (bytes == 0) return false;
    readQueries.fetch_add(1, std::memory_order_relaxed);
    const auto end = address + bytes;
    for (const auto& lane : lanes) {
        if (lane == nullptr) continue;
        if (const auto kind = readOverlap(*lane, address, end)) {
            readHits[static_cast<std::size_t>(*kind)].fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }
    // Newest first: the batch most likely still running decides without a status query per batch.
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
        const auto kind = readOverlap(**it, address, end);
        if (!kind.has_value()) continue;
        if (ignoreSignaled && signaled(**it)) {
            readStaleIgnored.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        readHits[static_cast<std::size_t>(*kind)].fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

std::optional<Recorder::PendingReadInfo> Recorder::DescribePendingRead(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return std::nullopt;
    const auto end = address + bytes;
    if (open != nullptr) {
        if (const auto kind = readOverlap(*open, address, end)) return PendingReadInfo{submissions + 1, open->queue, *kind, true, false};
    }
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
        if (const auto kind = readOverlap(**it, address, end)) return PendingReadInfo{(*it)->serial, (*it)->queue, *kind, false, signaled(**it)};
    }
    return std::nullopt;
}

Recorder::ReadStatistics Recorder::ReadCounts() {
    ReadStatistics counts{readsNoted.load(std::memory_order_relaxed), readQueries.load(std::memory_order_relaxed), readStaleIgnored.load(std::memory_order_relaxed), {}};
    for (std::size_t kind = 0; kind < ReadKinds; ++kind) counts.hits[kind] = readHits[kind].load(std::memory_order_relaxed);
    return counts;
}

void Recorder::SetWriteOrigin(std::uint64_t program) {
    threadWriteOrigin = {program, 0, 0, false};
}

std::uint64_t Recorder::CurrentWriteOrigin() {
    return threadWriteOrigin.program;
}

bool Recorder::LabelClobberTraced() {
    static const bool traced = std::getenv("APS5_TRACE_LABEL_CLOBBER") != nullptr;
    return traced;
}

void Recorder::NoteRecentLabel(std::uint64_t address, std::span<const std::byte> bytes, std::uint32_t queue) {
    if (!LabelClobberTraced() || bytes.size() % 4 != 0) return;
    auto& state = labelClobbers();
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard lock(state.mutex);
    for (std::size_t offset = 0; offset < bytes.size(); offset += 4) {
        RecentLabel label{0, queue, ++state.serial, now};
        std::memcpy(&label.value, bytes.data() + offset, 4);
        state.labels[address + offset] = label;
        state.order.emplace_back(address + offset, label.serial);
    }
    while (state.order.size() > LabelClobberRecentLimit) {
        const auto [dword, serial] = state.order.front();
        state.order.pop_front();
        if (const auto found = state.labels.find(dword); found != state.labels.end() && found->second.serial == serial) state.labels.erase(found);
    }
}

void Recorder::NoteWriteOverLabels(std::uint64_t begin, std::uint64_t end, std::uint64_t note) {
    if (!LabelClobberTraced() || end <= begin) return;
    auto& state = labelClobbers();
    const auto now = std::chrono::steady_clock::now();
    const auto packet = GuestMemory::CurrentPacket();
    std::lock_guard lock(state.mutex);
    // A dword overlaps the range when it starts before the end and ends after the start.
    std::vector<decltype(state.labels)::const_iterator> under;
    for (auto it = state.labels.lower_bound(begin >= 3 ? begin - 3 : 0); it != state.labels.end() && it->first < end; ++it) under.push_back(it);
    if (under.size() > ClobbersPerWrite) {
        std::partial_sort(under.begin(), under.begin() + ClobbersPerWrite, under.end(), [](const auto& a, const auto& b) { return a->second.serial > b->second.serial; });
        state.skipped += under.size() - ClobbersPerWrite;
        under.resize(ClobbersPerWrite);
    }
    for (const auto& it : under) {
        state.clobbers[state.next++ % state.clobbers.size()] = {it->first, it->second.value, it->second.queue, begin, end, note, threadWriteOrigin.program, packet.opcode, packet.queue,
                                                                 StorageTexture::CurrentFlushReason(), std::chrono::duration<double, std::milli>(now - it->second.at).count()};
    }
}

std::uint64_t Recorder::LabelClobbersSkipped() {
    auto& state = labelClobbers();
    std::lock_guard lock(state.mutex);
    return state.skipped;
}

std::vector<Recorder::LabelClobber> Recorder::LabelClobbers(std::uint64_t address, std::size_t bytes) {
    std::vector<LabelClobber> found;
    if (!LabelClobberTraced() || bytes == 0) return found;
    auto& state = labelClobbers();
    std::lock_guard lock(state.mutex);
    // Oldest first.
    for (std::size_t i = 0; i < state.clobbers.size(); ++i) {
        const auto& clobber = state.clobbers[(state.next + i) % state.clobbers.size()];
        if (clobber.end != 0 && clobber.label < address + bytes && address < clobber.label + 4) found.push_back(clobber);
    }
    return found;
}

namespace {
std::atomic<PFN_vkCmdSetCheckpointNV> checkpointFunction{nullptr};
}

void Recorder::SetCheckpointFunction(PFN_vkCmdSetCheckpointNV function) {
    checkpointFunction.store(function, std::memory_order_release);
}

bool Recorder::CheckpointsOn() {
    return checkpointFunction.load(std::memory_order_acquire) != nullptr;
}

void Recorder::Checkpoint(VkCommandBuffer commands, CheckpointKind kind, std::uint64_t value) {
    const auto function = checkpointFunction.load(std::memory_order_acquire);
    if (function == nullptr || commands == VK_NULL_HANDLE) return;
    static const std::string_view mode = [] {
        const char* value = std::getenv("APS5_GPU_CHECKPOINTS");
        return value != nullptr ? std::string_view(value) : std::string_view();
    }();
    const bool batchKind = kind == CheckpointKind::BatchBegin || kind == CheckpointKind::BatchEnd;
    if (mode == "batch" && !batchKind) return;
    if (mode == "batch+async" && !batchKind && kind != CheckpointKind::AsyncDispatch) return;
    const auto marker = (static_cast<std::uint64_t>(kind) << 56u) | (value & ((std::uint64_t{1} << 56u) - 1u));
    function(commands, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(marker)));
}

void Recorder::SetWriteOriginKernel(std::uint32_t mask, std::uint32_t value) {
    threadWriteOrigin.mask = mask;
    threadWriteOrigin.value = value;
    threadWriteOrigin.kernel = true;
}

std::optional<Recorder::WriteOrigin> Recorder::OriginOfNote(std::uint64_t note) {
    if (note == 0 || !DrawProfiled()) return std::nullopt;
    auto& ring = writeOrigins();
    std::lock_guard lock(ring.mutex);
    const auto& entry = ring.entries[note % ring.entries.size()];
    if (entry.note != note) return std::nullopt;
    return entry;
}

std::optional<Recorder::PendingWriteInfo> Recorder::DescribePendingWrite(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return std::nullopt;
    const auto end = address + bytes;
    // The same choice SyncThrough makes: the open batch forces a full Sync, otherwise the newest
    // overlapping in-flight batch is the target. Of that batch's ranges the first overlapping one
    // is reported (a dispatch notes each written V# once, so it is the range the access hit).
    const auto firstOverlap = [&](const Batch& batch) -> const std::pair<std::uint64_t, std::uint64_t>* {
        for (const auto& range : batch.writes) {
            if (address < range.second && range.first < end) return &range;
        }
        return nullptr;
    };
    // With SyncThrough disabled every hit is a full Sync: the open batch (if any) is submitted and
    // everything in flight finishes, whichever batch noted the range.
    const bool syncAll = !SyncThroughEnabled();
    const auto allBatches = inFlight.size() + (open != nullptr ? 1 : 0);
    if (open != nullptr) {
        if (const auto* range = firstOverlap(*open)) return PendingWriteInfo{submissions + 1, true, false, range->first, range->second, inFlight.size() + 1};
    }
    std::size_t finished = inFlight.size();
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it, --finished) {
        const auto* range = firstOverlap(**it);
        if (range == nullptr) continue;
        // In flight means submitted, so the fence is live; signaled = the GPU already ran it.
        const bool signaled = fenceStatus((*it)->fence) == VK_SUCCESS;
        if (syncAll) return PendingWriteInfo{submissions + (open != nullptr ? 1 : 0), open != nullptr, signaled, range->first, range->second, allBatches};
        return PendingWriteInfo{(*it)->serial, false, signaled, range->first, range->second, finished};
    }
    return std::nullopt;
}

bool Recorder::HasCompletions() const {
    if (anyOpen([](const Batch& batch) { return !batch.completions.empty(); })) return true;
    for (const auto& batch : inFlight) {
        if (!batch->completions.empty()) return true;
    }
    return false;
}

void Recorder::noteLabelOn(Batch& batch, std::uint64_t address, std::span<const std::byte> bytes, std::uint64_t stamp, std::uint32_t queue, bool behindCompletion) {
    // One entry per dword; a label overlapping older entries (a 4-byte store inside an 8-byte one or
    // the reverse) replaces exactly the dwords it stores, so a lookup composes what memory will hold.
    std::lock_guard tableLock(labelTableMutex);
    for (std::size_t offset = 0; offset + 4 <= bytes.size(); offset += 4) {
        std::uint32_t value = 0;
        std::memcpy(&value, bytes.data() + offset, 4);
        const auto dword = address + offset;
        labels.insert_or_assign(dword, LabelEntry{value, queue, stamp, &batch, 0, false, behindCompletion});
        batch.labelDwords.push_back(dword);
        LabelGroupDwords().emplace_back(dword, stamp);
    }
    recordedLabels.store(labels.size(), std::memory_order_relaxed);
}

void Recorder::markBehindCompletion(const Batch& batch, std::uint64_t begin, std::uint64_t end) {
    std::lock_guard tableLock(labelTableMutex);
    for (auto it = labels.lower_bound(begin); it != labels.end() && it->first < end; ++it) {
        if (it->second.batch == &batch) it->second.behindCompletion = true;
    }
}

void Recorder::NoteLabel(std::uint64_t address, std::span<const std::byte> bytes, std::uint64_t stamp, std::uint32_t queue) {
    ensureOpen();
    // The table entry before the write note: the note bumps the write generation a poller
    // watches, and a poller that sees the bump then finds the label without the GPU mutex.
    const bool tabled = bytes.size() <= LabelTableBytes;
    if (tabled) {
        noteLabelOn(*open, address, bytes, stamp, queue);
    } else {
        std::lock_guard tableLock(labelTableMutex);
        labels.erase(labels.lower_bound(address), labels.lower_bound(address + bytes.size()));
        recordedLabels.store(labels.size(), std::memory_order_relaxed);
        open->wideLabels.push_back(wideLabels.emplace(address, address + bytes.size()));
        wideLabelBytes = std::max<std::uint64_t>(wideLabelBytes, bytes.size());
    }
    if (activeRecorder == this && pendingLabelSince.load(std::memory_order_relaxed) == NoPendingLabel) {
        pendingLabelSince.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_release);
    }
    noteWriteOn(*open, address, bytes.size(), true);
}

std::optional<Recorder::LabelHit> Recorder::PendingLabel(std::uint64_t address, std::size_t bytes, std::uint64_t afterStamp, LabelRefusal* refusal) const {
    // Under the GPU mutex; the table mutex is taken too so this one path serves both lock regimes.
    std::lock_guard tableLock(labelTableMutex);
    return lookupLabel(address, bytes, afterStamp, refusal);
}

std::size_t Recorder::PendingLabels() const {
    std::lock_guard tableLock(labelTableMutex);
    return labels.size();
}

bool Recorder::PendingLabelIn(std::uint64_t address, std::size_t bytes) const {
    std::lock_guard tableLock(labelTableMutex);
    if (bytes == 0) return false;
    const auto end = address + bytes;
    if (const auto first = labels.lower_bound(address); first != labels.end() && first->first < end) return true;
    if (wideLabelInLocked(address, bytes)) return true;
    // A queued label of another queue is unordered against the caller on hardware (nothing that
    // queue recorded could have satisfied a wait yet); it is still reported, since the table mutex
    // is held anyway and a caller deciding a CPU store wants the conservative answer.
    if (const auto first = queuedLabels.lower_bound(address); first != queuedLabels.end() && first->first < end) return true;
    return false;
}

bool Recorder::CompletionLabelIn(std::uint64_t address, std::size_t bytes) const {
    std::lock_guard tableLock(labelTableMutex);
    if (bytes == 0) return false;
    const auto end = address + bytes;
    for (auto it = labels.lower_bound(address); it != labels.end() && it->first < end; ++it) {
        if (it->second.behindCompletion) return true;
    }
    if (const auto first = queuedLabels.lower_bound(address); first != queuedLabels.end() && first->first < end) return true;
    return false;
}

std::optional<Recorder::LabelHit> Recorder::lookupLabel(std::uint64_t address, std::size_t bytes, std::uint64_t afterStamp, LabelRefusal* refusal) const {
    if (refusal != nullptr) *refusal = LabelRefusal::None;
    if ((labels.empty() && queuedLabels.empty()) || (bytes != 4 && bytes != 8) || address % 4 != 0) return std::nullopt;
    LabelHit hit{0, 0, 0, false, std::numeric_limits<std::uint64_t>::max()};
    bool queued = false;
    bool candidate = false;
    const auto tag = GuestMemory::GpuLockThreadTag();
    const auto refuse = [&](LabelRefusal reason, std::uint64_t LateStatistics::*counter, const LabelEntry& entry) {
        if (refusal != nullptr) *refusal = entry.behindCompletion ? LabelRefusal::BehindCompletion : reason;
        if (counter != nullptr) ++(lateCounts.*counter);
        return std::nullopt;
    };
    for (std::size_t offset = 0; offset < bytes; offset += 4) {
        const auto dword = address + offset;
        const LabelEntry* entry = nullptr;
        // A queued label is only good for its own queue's wait (see NoteQueuedLabel), where it is
        // that queue's newest store of the dword; everyone else sees the recorded entry.
        if (const auto own = queuedLabels.find(dword); own != queuedLabels.end() && own->second.queue == tag) {
            entry = &own->second;
            queued = true;
        } else if (const auto found = labels.find(dword); found != labels.end()) {
            entry = &found->second;
            if (entry->batch == nullptr) {
                if (entry->queue != tag) return std::nullopt;
                queued = true;
            }
        }
        if (entry == nullptr) return std::nullopt;
        if (entry->stamp <= afterStamp) {
            // The late rule (see NoteLabel): counted in both modes, so a control run shows the population.
            if (!candidate) ++lateCounts.candidates;
            candidate = true;
            if (!LateTrustEnabled()) return refuse(LabelRefusal::TrustOff, nullptr, *entry);
            if (entry->batch == nullptr) return refuse(LabelRefusal::Queued, &LateStatistics::queued, *entry);
            if (entry->overwritten) return refuse(LabelRefusal::Overwritten, &LateStatistics::overwritten, *entry);
            if (entry->generation == 0) return refuse(LabelRefusal::Unclosed, &LateStatistics::unclosed, *entry);
            hit.late = true;
            hit.generation = std::min(hit.generation, entry->generation);
        }
        hit.value |= static_cast<std::uint64_t>(entry->value) << (offset * 8u);
        if (offset == 0) {
            hit.queue = entry->queue;
            hit.stamp = entry->stamp;
        }
    }
    if (!hit.late) hit.generation = 0;
    if (queued) queuedLabelHits.fetch_add(1, std::memory_order_relaxed);
    return hit;
}

bool Recorder::unsignaled(std::uint64_t serial) const {
    for (const auto& batch : inFlight) {
        if (batch->serial == serial) return fenceStatus(batch->fence) != VK_SUCCESS;
    }
    return false;
}

void Recorder::AfterCompletions(std::uint64_t address, std::span<const std::byte> bytes, std::uint64_t stamp, std::uint32_t queue, bool storedOnGpu) {
    Batch* newest = open != nullptr ? open.get() : newestInFlight(currentLane());
    // With the async lane the work this label must follow (a copied writer, an earlier completion store) can sit in
    // the other lane alone while this lane holds no batch: the label then follows that lane's open batch, else the
    // newest batch in flight, so its completion still runs after theirs.
    if (newest == nullptr) {
        for (const auto& lane : lanes) {
            if (lane != nullptr) newest = lane.get();
        }
        if (newest == nullptr && !inFlight.empty()) newest = inFlight.back().get();
    }
    Require(newest != nullptr, "no batch to append a completion label to");
    Batch& batch = *newest;
    std::vector<std::byte> copy(bytes.begin(), bytes.end());
    // The store bypasses the flush hook: it runs inside finish() under the mutex, and the hook would
    // find this very range noted (or a later label to it) and sync re-entrantly. Stamped like every
    // driver store so a collect memoized for the packet sees it.
    static const bool always = std::getenv("APS5_LABEL_STORE_ALWAYS") != nullptr;
    const auto sequence = [&] {
        std::lock_guard ringLock(writtenBackMutex);
        return writtenBackSequence;
    }();
    batch.completions.push_back([this, address, copy = std::move(copy), sequence, storedOnGpu] {
        if (storedOnGpu && !always && !writtenBackSince(sequence, address, address + copy.size())) {
            completionStoresSkipped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        completionStoresRun.fetch_add(1, std::memory_order_relaxed);
        GuestMemory::CheckRange(reinterpret_cast<const void*>(address), copy.size(), 4, true);
        GuestMemory::StoreOwnBytes(address, copy);
    });
    // Counted per batch and counted down when the batch finishes, on every exit path of finish()
    // (a label whose range became unmapped is reported there, and a lost device throws before the
    // completions run): a label that will never land must not leave the workers reaping forever.
    // One stored on the GPU already needs no reap unless a write-back overlaps it (the store above
    // is skipped otherwise), so it enters the count at that write-back (NoteWrittenBack).
    const bool behindCompletion = !(storedOnGpu && !always && !CountAllCompletionLabels());
    if (!behindCompletion) {
        batch.completionLabelRanges.push_back({address, address + bytes.size(), false});
    } else {
        ++batch.completionLabelCount;
        completionLabels.fetch_add(1, std::memory_order_acq_rel);
        ++batch.completionStoreCount;
        completionStores.fetch_add(1, std::memory_order_acq_rel);
        GuestMemory::BreakProofs();
    }
    // The table entry before the write note: the note bumps the generation a poller watches, and a
    // poller that sees the bump then finds the label without the GPU mutex.
    noteLabelOn(batch, address, bytes, stamp, queue, behindCompletion);
    noteWriteOn(batch, address, bytes.size(), true);
    if (activeRecorder == this && std::ranges::any_of(lanes, [&batch](const auto& lane) { return lane.get() == &batch; }) && pendingLabelSince.load(std::memory_order_relaxed) == NoPendingLabel) {
        pendingLabelSince.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_release);
    }
}

bool Recorder::AfterRecordedWork(std::function<void()> action) {
    // After this lane's recorded work (the caller's queue's).
    Batch* newest = open != nullptr ? open.get() : newestInFlight(currentLane());
    if (newest == nullptr) return false;
    Batch& batch = *newest;
    batch.completions.push_back(std::move(action));
    ++batch.completionLabelCount;
    completionLabels.fetch_add(1, std::memory_order_acq_rel);
        GuestMemory::BreakProofs();
    if (&batch == open.get() && activeRecorder == this && pendingLabelSince.load(std::memory_order_relaxed) == NoPendingLabel) {
        pendingLabelSince.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_release);
    }
    return true;
}

void Recorder::NoteWrittenBack(std::uint64_t address, std::size_t bytes) {
    Recorder* recorder = activeRecorder;
    if (recorder == nullptr || bytes == 0) return;
    GuestMemory::AssertGpuLockHeld("Recorder::NoteWrittenBack");
    const auto end = address + bytes;
    {
        std::lock_guard ringLock(recorder->writtenBackMutex);
        recorder->writtenBack.push_back({++recorder->writtenBackSequence, address, end});
        while (recorder->writtenBack.size() > 16384) recorder->writtenBack.pop_front();
    }
    if (recorder->recordedLabels.load(std::memory_order_relaxed) != 0 && recorder->PendingLabelIn(address, bytes)) writeBacksOverLabels.fetch_add(1, std::memory_order_relaxed);
    // The GPU-stored completion labels this write-back overlaps now need their completion store,
    // so they enter the pending count (once each; finish() subtracts the batch's count). Batches
    // in `finishing` run their own completions in the same finish(), so only open and in-flight
    // ones are scanned.
    const auto count = [&](Batch& batch) {
        for (auto& label : batch.completionLabelRanges) {
            if (label.counted || label.begin >= end || address >= label.end) continue;
            label.counted = true;
            ++batch.completionLabelCount;
            completionLabels.fetch_add(1, std::memory_order_acq_rel);
        GuestMemory::BreakProofs();
            completionLabelsCountedLate.fetch_add(1, std::memory_order_relaxed);
            ++batch.completionStoreCount;
            completionStores.fetch_add(1, std::memory_order_acq_rel);
            recorder->markBehindCompletion(batch, label.begin, label.end);
        }
    };
    recorder->forEachOpen(count);
    for (auto& batch : recorder->inFlight) count(*batch);
}

bool Recorder::writtenBackSince(std::uint64_t sequence, std::uint64_t begin, std::uint64_t end) {
    std::lock_guard ringLock(writtenBackMutex);
    if (writtenBack.empty() || writtenBack.back()[0] <= sequence) return false;
    if (writtenBack.front()[0] > sequence + 1) return true;
    for (auto it = writtenBack.rbegin(); it != writtenBack.rend() && (*it)[0] > sequence; ++it) {
        if ((*it)[1] < end && begin < (*it)[2]) return true;
    }
    return false;
}

void Recorder::HoldNextSubmit(VkSemaphore semaphore, std::uint64_t value) {
    submitHold = semaphore;
    submitHoldValue = value;
}

void Recorder::Submit() {
    PerformanceTimer frameTiming("Recorder.Submit");
    // The work count is cleared even when nothing is open: the driver counts a dispatch after its
    // call returns (outside the mutex), so a submit by another thread in between leaves a stale
    // count behind, and the callers that act on it would otherwise take the mutex for nothing at
    // every packet or submission end until a real batch is next submitted.
    if (activeRecorder == this) workSinceSubmit.store(0, std::memory_order_relaxed);
    dropStaleHoldKept();
    if (open == nullptr) return;
    GuestMemory::AssertGpuLockHeld("Recorder::Submit");
    flushDeferredDispatch(6);
    if (!open->copyBacks.empty()) {
        const ClaimKeep all(*this, 0);
        NoteLandingSite();
        LandCopyBacks();
    }
    sealPrelude();
    if (!open->keyStores.empty()) recordKeyStores(false);
    if (open->renderPass.open) endOpenRenderPass();
    const bool segments = segmentMode();
    if (!segments) {
        endSamples(*open);
        if (pendingSamples.size() >= SampleFoldCapacity) foldSamples(*open, 0);
    }
    const bool hostReadCovered = (open->run.open || !open->run.queued.empty()) && closeStoreRun(true);
    if (segments && pendingSamples.size() >= SampleFoldCapacity) foldSegments();
    if (BarrierValidate()) validateBatchEnds.fetch_add(1, std::memory_order_relaxed);
    if (open->hostReadOwed && !hostReadCovered) {
        // A fence makes nothing visible to the host: a lean draw's writes (no download barrier of
        // its own) get the batch's one here.
        recordBarrier(open->commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
        CountBarriers(CommandClass::Draw);
    }
    EndGpuTiming(open->batchTiming);
    Checkpoint(open->commands, CheckpointKind::BatchEnd, (static_cast<std::uint64_t>(open->lane) << 48u) | (submissions + 1));
    if (!GpuTimingEnabled()) reportBarriers();
    if (FlipReadCheck()) {
        // A CPU write into a noted read after this collect (and so possibly before the GPU read
        // it) fails UnchangedSince at the presenter's check (VulkanDevice RetirePresents).
        for (const auto& [begin, end] : notedReads(*open)) open->readGeneration = std::max(open->readGeneration, GuestMemory::CollectWrites(begin, end - begin));
    }
    auto batch = std::move(open.slot());
    struct DiscardUnsubmitted {
        Recorder& recorder;
        std::unique_ptr<Batch>& batch;
        ~DiscardUnsubmitted() {
            if (batch != nullptr && !batch->submitted) recorder.discard(std::move(batch));
        }
    } discardUnsubmitted{*this, batch};
    Check(function(endCommandBuffer, "vkEndCommandBuffer")(batch->commands), "vkEndCommandBuffer recorder");
    VkSubmitInfo submission{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    // The command buffers the batch split into (SplitForRun), in recording order.
    std::vector<VkCommandBuffer> commandBuffers;
    if (!batch->chunks.empty()) {
        commandBuffers = batch->chunks;
        commandBuffers.push_back(batch->commands);
    }
    submission.commandBufferCount = commandBuffers.empty() ? 1u : static_cast<std::uint32_t>(commandBuffers.size());
    submission.pCommandBuffers = commandBuffers.empty() ? &batch->commands : commandBuffers.data();
    // The timeline reaches this batch's serial when it completes (see WaitSerial).
    const std::uint64_t serial = submissions + 1;
    std::string tokensStr = "[";
    for (std::size_t i = 0; i < batch->drawTraceTokens.size(); ++i) {
        if (i > 0) tokensStr += ",";
        tokensStr += std::to_string(batch->drawTraceTokens[i]);
    }
    tokensStr += "]";
    CaptureTrace::Log("submit batch=%llu tokens=%s", static_cast<unsigned long long>(serial), tokensStr.c_str());
    VkTimelineSemaphoreSubmitInfoKHR timelineInfo{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO_KHR};
    // Each lane signals its own timeline with the global serials of its batches (growing per lane);
    // a batch waits for the other lane's timeline at the serial it depends on (see AsyncLaneRing).
    const bool asyncLane = batch->lane == 1;
    VkSemaphore signal = asyncLane ? asyncTimeline : timeline;
    VkSemaphore waitOn = asyncLane ? timeline : asyncTimeline;
    // APS5_LANE_SERIALIZE=1 (diagnostic, an APS5_AB switch): every batch also waits for everything
    // the other lane submitted before it, so the GPU runs the two lanes in submission order.
    std::uint64_t waitValue = batch->waitOther;
    if (asyncTimeline != VK_NULL_HANDLE && RuntimeSwitches::Set(RuntimeSwitch::LaneSerialize)) {
        const auto other = laneSubmitted[static_cast<std::size_t>(1 - batch->lane)];
        if (other > waitValue) laneSerialWaits.fetch_add(1, std::memory_order_relaxed);
        waitValue = std::max(waitValue, other);
    }
    const VkSemaphore hold = std::exchange(submitHold, VK_NULL_HANDLE);
    const std::uint64_t holdValue = submitHoldValue;
    std::array<VkSemaphore, 2> waitSemaphores{};
    std::array<std::uint64_t, 2> waitValues{};
    std::array<VkPipelineStageFlags, 2> waitStages{};
    std::uint32_t waits = 0;
    if (hold != VK_NULL_HANDLE) {
        waitSemaphores[waits] = hold;
        waitValues[waits] = holdValue;
        waitStages[waits++] = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    }
    if (signal != VK_NULL_HANDLE) {
        timelineInfo.signalSemaphoreValueCount = 1;
        timelineInfo.pSignalSemaphoreValues = &serial;
        submission.signalSemaphoreCount = 1;
        submission.pSignalSemaphores = &signal;
        if (waitValue != 0 && waitOn != VK_NULL_HANDLE) {
            waitSemaphores[waits] = waitOn;
            waitValues[waits] = waitValue;
            waitStages[waits++] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        }
    }
    if (waits != 0) {
        timelineInfo.waitSemaphoreValueCount = waits;
        timelineInfo.pWaitSemaphoreValues = waitValues.data();
        submission.waitSemaphoreCount = waits;
        submission.pWaitSemaphores = waitSemaphores.data();
        submission.pWaitDstStageMask = waitStages.data();
    }
    if (hold != VK_NULL_HANDLE || signal != VK_NULL_HANDLE) submission.pNext = &timelineInfo;
    DestroyDeferredAtIdle(context);
    const auto submitStart = std::chrono::steady_clock::now();
    const auto result = function(queueSubmit, "vkQueueSubmit")(asyncLane ? context.asyncQueue : context.queue, 1, &submission, batch->fence);
    if (result == VK_ERROR_DEVICE_LOST) {
        const auto idle = context.Function<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle")(context.device);
        if (idle != VK_SUCCESS && idle != VK_ERROR_DEVICE_LOST) std::terminate();
    }
    Check(result, "vkQueueSubmit recorder");
    batch->submitted = true;
    batch->serial = ++submissions;
    laneSubmitted[static_cast<std::size_t>(batch->lane)] = batch->serial;
    // A forward edge owed to the lane's next command (takeOwedEdge) moves to the lane's next batch
    // when this one is submitted by another path (Sync, a wait submitting the other lane first).
    if (batch->edgeOwed != 0) laneOwed[static_cast<std::size_t>(batch->lane)] = std::max(laneOwed[static_cast<std::size_t>(batch->lane)], std::exchange(batch->edgeOwed, 0));
    if (asyncTimeline != VK_NULL_HANDLE) {
        std::lock_guard logLock(laneLogMutex);
        laneLog.emplace_back(batch->serial, batch->lane);
    }
    submittedSerial.store(submissions, std::memory_order_release);
    batch->submittedAt = std::chrono::steady_clock::now();
    CaptureTrace::Log("submit-confirmed batch=%llu tokens=%s", static_cast<unsigned long long>(batch->serial), tokensStr.c_str());
    if (DrawProfiled()) {
        const auto us = std::chrono::duration<double, std::micro>(batch->submittedAt - submitStart).count();
        ++submitCount;
        submitUs += us;
        submitMaxUs = std::max(submitMaxUs, us);
        if (auto* frame = PerformanceContext::Current()) frame->Add(frame->Get("Recorder", "submit"), batch->submittedAt - submitStart);
    }
    {
        std::lock_guard lock(completedMutex);
        newestSubmitted = batch->serial;
        newestSubmittedAt = batch->submittedAt;
    }
    if (timeline != VK_NULL_HANDLE) {
        if (!progressWatcher) {
            progressWatcher = std::make_unique<ProgressWatcher>(context.device, timeline, context.Function<PFN_vkWaitSemaphoresKHR>("vkWaitSemaphoresKHR"),
                                                                context.Function<PFN_vkGetSemaphoreCounterValueKHR>("vkGetSemaphoreCounterValueKHR"));
        }
        progressWatcher->Submitted(batch->serial);
    }
    inFlight.push_back(std::move(batch));
    inFlightKeptBytes += inFlight.back()->keptBytes;
    // The other lane's open batch may still hold labels of its own.
    if (activeRecorder == this && lanes[static_cast<std::size_t>(1 - currentLane())] == nullptr) pendingLabelSince.store(NoPendingLabel, std::memory_order_release);
}

std::uint64_t Recorder::SubmitAndEpoch() {
    Submit();
    return inFlight.empty() ? 0 : submissions;
}

std::uint64_t Recorder::OpenBatchSerial() {
    return open != nullptr ? submissions + 1 : 0;
}

namespace {

// One thread's registration as a timeline waiter (see `unlockedWaiters`): constructed while the
// caller still holds the mutex (or the device), so a teardown that starts after the mutex is
// released sees it and keeps the semaphore until the wait returned.
struct UnlockedWaiter {
    std::atomic<int>& count;
    explicit UnlockedWaiter(std::uint64_t recorderId) : count(WaitersOf(recorderId)) { count.fetch_add(1, std::memory_order_acq_rel); }
    ~UnlockedWaiter() { count.fetch_sub(1, std::memory_order_acq_rel); }
    UnlockedWaiter(const UnlockedWaiter&) = delete;
    UnlockedWaiter& operator=(const UnlockedWaiter&) = delete;
};

// Restores the thread's active sync-site entry on every exit path (a Check throw on a lost device
// included), so the next sync on the thread is not attributed to this one's site.
struct RestoreSyncSite {
    std::size_t site;
    ~RestoreSyncSite() { activeSyncSite = site; }
};

// The timeline wait itself, on handles copied out of the recorder: the caller holds no mutex, and
// the recorder may be torn down meanwhile (its destructor waits for the registered waiters to
// leave after completing every batch, so the handles stay valid until this returns).
VkResult WaitTimeline(VkDevice device, VkSemaphore timeline, PFN_vkWaitSemaphoresKHR waitSemaphores, std::uint64_t serial) {
    VkSemaphoreWaitInfoKHR wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO_KHR};
    wait.semaphoreCount = 1;
    wait.pSemaphores = &timeline;
    wait.pValues = &serial;
    auto result = waitSemaphores(device, &wait, 5'000'000'000ull);
    for (int waited = 5; result == VK_TIMEOUT; waited += 5) {
        // As for the fence wait in finish(): a hung batch is reported every 5 s.
        std::fprintf(stderr, "[gpu] recorded batch %llu still running on the GPU after %d s (timeline wait)\n", static_cast<unsigned long long>(serial), waited);
        result = waitSemaphores(device, &wait, 5'000'000'000ull);
    }
    return result;
}

}

void Recorder::WaitSerial(std::uint64_t serial) {
    PerformanceTimer frameTiming("Recorder.WaitSerial");
    if (timeline == VK_NULL_HANDLE || serial == 0) return;
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    const auto start = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const UnlockedWaiter waiter{id};
    auto result = VK_SUCCESS;
    if (asyncTimeline == VK_NULL_HANDLE) {
        result = WaitTimeline(context.device, timeline, context.Function<PFN_vkWaitSemaphoresKHR>("vkWaitSemaphoresKHR"), serial);
    } else {
        // Every batch up to the serial, in both lanes (each lane's timeline at its newest serial <= it).
        for (int lane = 0; lane < 2 && result == VK_SUCCESS; ++lane) {
            if (const auto target = laneTargetAtOrBefore(lane, serial); target != 0) result = WaitTimeline(context.device, lane == 1 ? asyncTimeline : timeline, context.Function<PFN_vkWaitSemaphoresKHR>("vkWaitSemaphoresKHR"), target);
        }
    }
    if (profile) {
        unlockedWaits.fetch_add(1, std::memory_order_relaxed);
        unlockedWaitedUs.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count()), std::memory_order_relaxed);
    }
    Check(result, "vkWaitSemaphoresKHR recorder");
}

bool Recorder::WaitSerialFor(std::uint64_t serial, std::uint64_t timeoutNanos) {
    PerformanceTimer frameTiming("Recorder.WaitSerialFor");
    if (timeline == VK_NULL_HANDLE || serial == 0) return false;
    const UnlockedWaiter waiter{id};
    VkSemaphoreWaitInfoKHR wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO_KHR};
    wait.semaphoreCount = 1;
    wait.pSemaphores = &timeline;
    wait.pValues = &serial;
    const auto result = context.Function<PFN_vkWaitSemaphoresKHR>("vkWaitSemaphoresKHR")(context.device, &wait, timeoutNanos);
    if (result == VK_TIMEOUT) return false;
    Check(result, "vkWaitSemaphoresKHR submission progress");
    return true;
}

void Recorder::FinishUpTo(std::uint64_t serial) {
    // A drain: the wait already happened (unlocked), the fences are signaled, so the source-0 wait
    // recorded here is the bookkeeping only (a caller that did not wait first, WaitForLeases, shows
    // up in the site table by its own address).
    ++syncCounts[0];
    announcedSource = 4;
    const void* site = std::exchange(announcedSite, nullptr);
    const auto previousSite = inFlight.empty() || inFlight.front()->serial > serial ? activeSyncSite : BeginSyncSite(0, site != nullptr ? site : __builtin_return_address(0));
    while (!inFlight.empty() && inFlight.front()->serial <= serial) {
        auto batch = std::move(inFlight.front());
        inFlight.pop_front();
        finish(std::move(batch), true, 0);
    }
    activeSyncSite = previousSite;
}

void Recorder::FinishThroughOpened(std::uint64_t serial) {
    if (asyncTimeline == VK_NULL_HANDLE || RuntimeSwitches::Set(RuntimeSwitch::NoLaneLeaseWait)) {
        if (serial >= OpenSerial()) Submit();
        FinishUpTo(serial);
        return;
    }
    if (anyOpen([&](const Batch& batch) { return batch.openedAt <= serial; })) SubmitAllLanes();
    auto bound = serial;
    for (const auto& batch : inFlight) {
        if (batch->openedAt <= serial) bound = std::max(bound, batch->serial);
    }
    FinishUpTo(bound);
}

void Recorder::Sync() {
    PerformanceTimer frameTiming("Recorder.Sync");
    const auto source = std::exchange(announcedSource, 4);
    const void* site = std::exchange(announcedSite, nullptr);
    SubmitAllLanes();
    // Counted only when something is waited for: an idle recorder's Sync is free and would only
    // swamp the site table with the callers that check nothing first.
    const auto previousSite = inFlight.empty() ? activeSyncSite : BeginSyncSite(source, site != nullptr ? site : __builtin_return_address(0));
    while (!inFlight.empty()) {
        auto batch = std::move(inFlight.front());
        inFlight.pop_front();
        finish(std::move(batch), true, source);
    }
    activeSyncSite = previousSite;
}

void Recorder::FlushDeferredReleases() {
    holdKept.clear();
    ReleaseDeferredKeeps();
}

void Recorder::SyncThrough(std::uint64_t address, std::size_t bytes, bool waitUnlocked) {
    if (bytes == 0) return;
    const auto end = address + bytes;
    if (completionDepth != 0 && !CompletionStoreSyncs()) {
        // A store made by a completion action (a copied buffer's write-back, GuestBufferMemory::
        // WriteBack) reached the flush hook, and a batch still in flight notes the range. Every
        // batch in flight now was recorded after the completing one (finish runs front to back),
        // so in program order this store precedes their writes: landing it before them is the
        // order the hardware gives; waiting for them first (what the hook would do) lands the
        // completing batch's bytes over the later batch's, which is wrong, and does so under the
        // hold of whoever reaped (the [hooksync] 'store' entries, up to tens of ms per reap). The
        // later batch's own ordering against this write-back is its recorder's business at record
        // time (FillBuffer and DispatchIndirect consult copiedWriters; a later copied writer's
        // write-back runs after this one in finish order; a label behind completions lands after).
        announcedSource = 4;
        announcedSite = nullptr;
        ++holdCounters.completionSyncsSkipped;
        return;
    }
    if (completionDepth != 0) ++holdCounters.completionSyncsWaited;
    const auto completionWaitStart = completionDepth != 0 && DrawProfiled() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    struct CompletionWait {
        std::chrono::steady_clock::time_point start;
        ~CompletionWait() {
            if (start != std::chrono::steady_clock::time_point{}) holdCounters.completionSyncWaitMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
    } completionWait{completionWaitStart};
    if (waitUnlocked) {
        // The hook's wait without the mutex: its own acquisition is the outermost on this thread.
        const auto source = announcedSource;
        const void* site = announcedSite != nullptr ? announcedSite : __builtin_return_address(0);
        if (syncThroughUnlocked(address, end, source, site)) return;
        // A completion-store wait (kill switch above) is already counted as 'waited'.
        if (completionDepth == 0) ++holdCounters.hookLockedWaits;
    }
    if (!SyncThroughEnabled() || anyOpen([&](const Batch& batch) { return overlaps(batch, address, end); })) {
        // The announced site (or this call's caller) names the sync, not this function.
        if (announcedSite == nullptr) announcedSite = __builtin_return_address(0);
        // The open batch's work has not run; without one the newest in flight is the target.
        if (open != nullptr || (!inFlight.empty() && unsignaled(inFlight.back()->serial))) ++hookRealWaits;
        Sync();
        return;
    }
    const auto source = std::exchange(announcedSource, 4);
    const void* site = std::exchange(announcedSite, nullptr);
    // The newest overlapping batch per lane: a lane's writer is waited for, not the other lane's work.
    std::array<std::uint64_t, 2> targets{};
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
        auto& target = targets[static_cast<std::size_t>((*it)->lane)];
        if (target == 0 && overlaps(**it, address, end)) target = (*it)->serial;
    }
    if (targets[0] == 0 && targets[1] == 0) return;
    if (unsignaled(targets[0]) || unsignaled(targets[1])) ++hookRealWaits;
    targetedSyncs.fetch_add(1, std::memory_order_relaxed);
    const RestoreSyncSite restoreSite{BeginSyncSite(source, site != nullptr ? site : __builtin_return_address(0))};
    // Per lane in serial order. A completion's own guest access can sync re-entrantly and finish
    // the target first (and a new batch may reuse its allocation, so the serial, not the pointer,
    // identifies it); the loop stops then, and later batches stay in flight either way.
    for (int lane = 0; lane < 2; ++lane) {
        if (targets[static_cast<std::size_t>(lane)] != 0) finishLaneThrough(lane, targets[static_cast<std::size_t>(lane)], true, source);
    }
    batchesLeftInFlight.fetch_add(inFlight.size(), std::memory_order_relaxed);
}

bool Recorder::writesOver(const Batch& batch, std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, std::uint64_t leaseBegin, std::uint64_t leaseEnd, bool leasesOnly) {
    if (leaseEnd > leaseBegin && readOverlap(batch, leaseBegin, leaseEnd, ReadKind::AddressBased).has_value()) return true;
    for (const auto& [begin, end] : ranges) {
        if (end > begin && ((!leasesOnly && overlaps(batch, begin, end)) || readOverlap(batch, begin, end, ReadKind::AddressBased).has_value())) return true;
    }
    return false;
}

Recorder::WriterWait Recorder::FinishWritersByLane(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, std::uint64_t leaseBegin, std::uint64_t leaseEnd, bool leasesOnly) {
    const auto source = std::exchange(announcedSource, 4);
    const void* site = std::exchange(announcedSite, nullptr);
    const auto writes = [&](const Batch& batch) { return writesOver(batch, ranges, leaseBegin, leaseEnd, leasesOnly); };
    WriterWait wait;
    for (int lane = 0; lane < 2; ++lane) {
        const auto& slot = lanes[static_cast<std::size_t>(lane)];
        if (slot == nullptr || !writes(*slot)) continue;
        submitLane(lane);
        wait.targets[static_cast<std::size_t>(lane)] = laneSubmitted[static_cast<std::size_t>(lane)];
    }
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
        auto& target = wait.targets[static_cast<std::size_t>((*it)->lane)];
        if (target == 0 && writes(**it)) target = (*it)->serial;
    }
    if (wait.targets[0] == 0 && wait.targets[1] == 0) return wait;
    if (unsignaled(wait.targets[0]) || unsignaled(wait.targets[1])) ++hookRealWaits;
    targetedSyncs.fetch_add(1, std::memory_order_relaxed);
    const RestoreSyncSite restoreSite{BeginSyncSite(source, site != nullptr ? site : __builtin_return_address(0))};
    for (int lane = 0; lane < 2; ++lane) {
        if (wait.targets[static_cast<std::size_t>(lane)] != 0) finishLaneThrough(lane, wait.targets[static_cast<std::size_t>(lane)], true, source);
    }
    wait.leftInFlight = inFlight.size();
    for (const auto& batch : lanes) {
        if (batch != nullptr) ++wait.leftOpen;
    }
    batchesLeftInFlight.fetch_add(inFlight.size(), std::memory_order_relaxed);
    return wait;
}

bool Recorder::WritersPendingOver(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, std::uint64_t leaseBegin, std::uint64_t leaseEnd, bool leasesOnly) const {
    const auto writes = [&](const Batch& batch) { return writesOver(batch, ranges, leaseBegin, leaseEnd, leasesOnly); };
    if (anyOpen(writes)) return true;
    return std::any_of(inFlight.begin(), inFlight.end(), [&](const auto& batch) { return writes(*batch); });
}

namespace {

// What the unlocked hook waits waited for, per read site (the [syncwait] line every 10 s under
// APS5_PROFILE_DRAW): the batches up to the target, how many of them the GPU had not finished when
// the wait began, and whether the target was the newest submission. APS5_TRACE_CAPSYNC=1 prints
// every such wait ([capsync] sync lines).
struct SyncWaitSite {
    std::uint64_t count = 0;
    std::uint64_t batchesToTarget = 0;
    std::uint64_t unsignaledAtStart = 0;
    std::uint64_t newest = 0;
    double waitedMs = 0;
    // The target batch's submit -> wait-end latency: what the wait's length is made of when the
    // batches ahead of it carry little GPU work (submission latency, not throughput).
    double targetAgeMs = 0;
};

struct SyncWaitStats {
    std::array<SyncWaitSite, static_cast<std::size_t>(GuestMemory::ReadSite::Count)> bySite{};
    // Batches up to the targets, by the queue that opened them: whether a wait for one queue's
    // producer is really a wait for the other queues' batches ahead of it on the one timeline.
    std::map<std::uint32_t, std::uint64_t> aheadByQueue;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

SyncWaitStats& SyncWaits() {
    static SyncWaitStats stats;
    return stats;
}

bool TraceCapSync() {
    static const bool trace = std::getenv("APS5_TRACE_CAPSYNC") != nullptr;
    return trace;
}

void ReportSyncWaits(SyncWaitStats& stats) {
    std::string report = "[syncwait] unlocked hook waits by read site (10 s; count/GPU wait, avg batches up to the target, avg of them unsignaled at the start, target was the newest submission, avg target submit-to-signal ms):";
    for (std::size_t site = 0; site < stats.bySite.size(); ++site) {
        const auto& entry = stats.bySite[site];
        if (entry.count == 0) continue;
        char text[160];
        std::snprintf(text, sizeof(text), " %s %llu/%.0fms %.1f %.1f %.0f%% %.1f", GuestMemory::ReadSiteName(static_cast<GuestMemory::ReadSite>(site)), static_cast<unsigned long long>(entry.count), entry.waitedMs, static_cast<double>(entry.batchesToTarget) / entry.count, static_cast<double>(entry.unsignaledAtStart) / entry.count, entry.newest * 100.0 / entry.count, entry.targetAgeMs / entry.count);
        report += text;
    }
    report += "; batches ahead by queue:";
    for (const auto& [queue, count] : stats.aheadByQueue) {
        char text[48];
        if (queue == 0xffffffffu) std::snprintf(text, sizeof(text), " untagged %llu", static_cast<unsigned long long>(count));
        else std::snprintf(text, sizeof(text), " 0x%x %llu", queue, static_cast<unsigned long long>(count));
        report += text;
    }
    AgcDriver::ProfilePrint_nid_no_patch("%s\n", report.c_str());
    stats = SyncWaitStats{};
}

}

bool Recorder::syncThroughUnlocked(std::uint64_t address, std::uint64_t end, int source, const void* site) {
    // Only for the outermost acquisition: a nested hook (inside a dispatch's hold) must not give
    // up the caller's mutex, and a thread that waits here holds nothing the relock could invert
    // (the hook took the mutex from a depth of 0 with the same locks held).
    if (HookLockedWait() || timeline == VK_NULL_HANDLE || GuestMemory::GpuMutex().DepthOnThisThread() != 1) return false;
    // The target as SyncThrough chooses it: the open batch (submitted here, so the GPU can reach
    // it) makes everything the target, else the newest overlapping in-flight batch; with
    // SyncThrough disabled everything is the target as well.
    // Per lane: the open batch when it overlaps (submitted here, so the GPU can reach it), else the
    // newest overlapping in-flight batch of the lane; with SyncThrough disabled everything.
    std::array<std::uint64_t, 2> targets{};
    if (!SyncThroughEnabled()) {
        SubmitAllLanes();
        targets = laneSubmitted;
    } else {
        for (int lane = 0; lane < 2; ++lane) {
            const auto& slot = lanes[static_cast<std::size_t>(lane)];
            if (slot != nullptr && overlaps(*slot, address, end)) {
                submitLane(lane);
                targets[static_cast<std::size_t>(lane)] = laneSubmitted[static_cast<std::size_t>(lane)];
            }
        }
        for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
            auto& target = targets[static_cast<std::size_t>((*it)->lane)];
            if (target == 0 && overlaps(**it, address, end)) target = (*it)->serial;
        }
    }
    // The single-lane form of the profile below names the newer of the two targets.
    const std::uint64_t targetSerial = std::max(targets[0], targets[1]);
    announcedSource = 4;
    announcedSite = nullptr;
    if (targetSerial == 0) return true;
    // The mutex is released for the wait, but the other lane's open batch could still be left for
    // no thread to submit (see submitOtherLaneBeforeWait).
    for (int lane = 0; lane < 2; ++lane) submitOtherLaneBeforeWait(lane, targets[static_cast<std::size_t>(lane)]);
    if (unsignaled(targets[0]) || unsignaled(targets[1])) ++hookRealWaits;
    // Everything the wait needs is copied out: the recorder may be torn down while the mutex is
    // released (its destructor completes every batch and waits for the semaphore to be left, see
    // WaitTimeline), after which `this` must not be touched. The id re-check below relies on the
    // teardown running under the GpuMutex (the driver's drain and failure paths reset the device
    // under it; a worker dropping its last device reference outside its lock would not).
    const auto myId = id;
    const auto device = context.device;
    const auto semaphore = timeline;
    const auto asyncSemaphore = asyncTimeline;
    const auto waitSemaphores = context.Function<PFN_vkWaitSemaphoresKHR>("vkWaitSemaphoresKHR");
    // The site entry is taken under the mutex (the table is only touched under it; entries are
    // appended, never removed, so the index stays valid across the release).
    const RestoreSyncSite restoreSite{BeginSyncSite(source, site)};
    const bool profile = DrawProfiled();
    const bool trace = TraceCapSync();
    const auto readSite = GuestMemory::CurrentReadSite();
    const auto newestSerial = submissions;
    std::size_t batchesToTarget = 0, unsignaledAtStart = 0, targetRanges = 0;
    std::pair<std::uint64_t, std::uint64_t> hit{0, 0};
    std::chrono::steady_clock::time_point targetSubmittedAt{};
    std::map<std::uint32_t, std::uint64_t> aheadByQueue;
    if (profile || trace) {
        const auto status = context.Function<PFN_vkGetFenceStatus>("vkGetFenceStatus");
        for (const auto& batch : inFlight) {
            if (batch->serial > targetSerial) break;
            ++batchesToTarget;
            ++aheadByQueue[batch->queue];
            if (status(context.device, batch->fence) != VK_SUCCESS) ++unsignaledAtStart;
            if (batch->serial != targetSerial) continue;
            targetSubmittedAt = batch->submittedAt;
            targetRanges = batch->writes.size();
            for (const auto& range : batch->writes) {
                if (address < range.second && range.first < end) {
                    hit = range;
                    break;
                }
            }
        }
    }
    const auto start = profile || trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto waited = start;
    auto& mutex = GuestMemory::GpuMutex();
    VkResult result = VK_SUCCESS;
    {
        // Registered before the release: a teardown can only start once the mutex is free.
        const UnlockedWaiter waiter{myId};
        mutex.unlock();
        if (targets[0] != 0) result = WaitTimeline(device, semaphore, waitSemaphores, targets[0]);
        if (targets[1] != 0 && result == VK_SUCCESS) result = WaitTimeline(device, asyncSemaphore, waitSemaphores, targets[1]);
        // Read before the relock: the GPU wait, not the wait for the mutex behind it.
        if (profile || trace) waited = std::chrono::steady_clock::now();
    }
    GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Hook);
    mutex.lock();
    const auto ms = std::chrono::duration<double, std::milli>(waited - start).count();
    if (profile) {
        // The GPU wait is charged like a locked wait, so the per-source, per-thread and per-site
        // totals of the [recorder] line keep their meaning; the unlocked count says how many were
        // not held. The relock's wait for the mutex is kept apart (the [lock] line also counts it
        // under 'hook' waits, for a cross-check).
        syncWaitedMs[source] += ms;
        CountThreadSync(source, ms);
        CountSiteWait(ms);
        ++holdCounters.hookUnlockedWaits;
        holdCounters.hookUnlockedWaitMs += ms;
        if (source >= 0 && source < 5) {
            ++holdCounters.hookUnlockedWaitsBySource[source];
            holdCounters.hookUnlockedWaitMsBySource[source] += ms;
        }
        holdCounters.hookRelockMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - waited).count();
        auto& stats = SyncWaits();
        auto& siteStats = stats.bySite[static_cast<std::size_t>(readSite)];
        ++siteStats.count;
        siteStats.waitedMs += ms;
        siteStats.batchesToTarget += batchesToTarget;
        siteStats.unsignaledAtStart += unsignaledAtStart;
        if (targetSerial == newestSerial) ++siteStats.newest;
        if (targetSubmittedAt != std::chrono::steady_clock::time_point{}) siteStats.targetAgeMs += std::chrono::duration<double, std::milli>(waited - targetSubmittedAt).count();
        for (const auto& [queue, count] : aheadByQueue) stats.aheadByQueue[queue] += count;
        if (std::chrono::steady_clock::now() - stats.lastReport > std::chrono::seconds(10)) ReportSyncWaits(stats);
    }
    if (trace) {
        static std::atomic<int> lines{0};
        if (lines.fetch_add(1) < 600) {
            const auto packet = GuestMemory::CurrentPacket();
            std::fprintf(stderr, "[capsync] sync q0x%x %s %s 0x%llx+0x%llx: target %llu (newest %llu), %zu batches up to it (%zu unsignaled at the start), target noted %zu ranges, hit 0x%llx+0x%llx, GPU wait %.1f ms\n", packet.queue, PacketName(packet.opcode).c_str(), GuestMemory::ReadSiteName(readSite), static_cast<unsigned long long>(address), static_cast<unsigned long long>(end - address), static_cast<unsigned long long>(targetSerial), static_cast<unsigned long long>(newestSerial), batchesToTarget, unsignaledAtStart, targetRanges, static_cast<unsigned long long>(hit.first), static_cast<unsigned long long>(hit.second - hit.first), ms);
        }
    }
    if (!RecorderAlive(myId)) {
        // Torn down meanwhile: its destructor's Sync() ran every completion, nothing is pending.
        ++holdCounters.hookUnlockedTornDown;
        Check(result, "vkWaitSemaphoresKHR recorder");
        return true;
    }
    Check(result, "vkWaitSemaphoresKHR recorder");
    // The completions up to the target, under the mutex again; the fences are signaled, so the
    // waits inside finish() return at once (charged to the same site entry). Another thread may
    // have finished some meanwhile.
    targetedSyncs.fetch_add(1, std::memory_order_relaxed);
    for (int lane = 0; lane < 2; ++lane) {
        if (targets[static_cast<std::size_t>(lane)] != 0) finishLaneThrough(lane, targets[static_cast<std::size_t>(lane)], true, source);
    }
    batchesLeftInFlight.fetch_add(inFlight.size(), std::memory_order_relaxed);
    return true;
}

bool Recorder::Reap() {
    PerformanceTimer frameTiming("Recorder.Reap");
    dropStaleHoldKept();
    const bool profile = DrawProfiled();
    const auto start = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::uint64_t retired = 0;
    if (asyncTimeline == VK_NULL_HANDLE) {
        while (!inFlight.empty()) {
            if (fenceStatus(inFlight.front()->fence) != VK_SUCCESS) break;
            auto batch = std::move(inFlight.front());
            inFlight.pop_front();
            finish(std::move(batch), false, 4);
            ++retired;
        }
    } else {
        // Each lane's oldest batch once signaled (after the other lane's batches it waited for), so
        // one lane's completions do not wait behind the other lane's running work.
        for (bool progressed = true; progressed;) {
            progressed = false;
            for (int lane = 0; lane < 2; ++lane) {
                const auto it = std::find_if(inFlight.begin(), inFlight.end(), [&](const auto& batch) { return batch->lane == lane; });
                if (it == inFlight.end() || fenceStatus((*it)->fence) != VK_SUCCESS) continue;
                const auto serial = (*it)->serial;
                finishLaneThrough(lane, serial, true, 4);
                progressed = true;
                ++retired;
            }
        }
    }
    if (profile) {
        ++holdCounters.reaps;
        if (retired != 0) ++holdCounters.reapsWithWork;
        holdCounters.reapBatches += retired;
        holdCounters.reapMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    return inFlight.empty();
}

void Recorder::finish(std::unique_ptr<Batch> batch, bool wait, int source, bool releaseNow) {
    inFlightKeptBytes -= batch->keptBytes;
    // The batch's writes stay published until its completions ran, on every exit path.
    struct Finishing {
        Recorder& recorder;
        const Batch* batch;
        ~Finishing() {
            auto& list = recorder.finishing;
            list.erase(std::remove(list.begin(), list.end(), batch), list.end());
            // The batch's completion labels have landed, or never will (fence failure below).
            if (batch->completionLabelCount != 0) completionLabels.fetch_sub(batch->completionLabelCount, std::memory_order_acq_rel);
            if (batch->completionStoreCount != 0) completionStores.fetch_sub(batch->completionStoreCount, std::memory_order_acq_rel);
            if (batch->writeBackCompletionCount != 0) writeBackCompletions.fetch_sub(batch->writeBackCompletionCount, std::memory_order_acq_rel);
            // This also runs while the fence-failure throw unwinds: an allocation failure in the
            // rebuild keeps the previous snapshot, which is a superset (a stale entry only causes a
            // false hit, never a miss) rather than terminating.
            try {
                recorder.publishPendingWrites();
            } catch (...) {
            }
        }
    } finishingScope{*this, batch.get()};
    finishing.push_back(batch.get());
    if (wait) {
        // APS5_PROFILE_DRAW: how long the CPU waits for recorded GPU work, reported every 10 s.
        static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
        static double waitedMs = 0;
        static std::uint64_t waits = 0;
        static auto lastReport = std::chrono::steady_clock::now();
        const auto waitStart = std::chrono::steady_clock::now();
        // A fence still unsignaled here makes this a real GPU wait under the mutex (finish runs
        // under it): the [lock] line's 'locked GPU waits'.
        const bool signaledAtStart = !profile || context.Function<PFN_vkGetFenceStatus>("vkGetFenceStatus")(context.device, batch->fence) == VK_SUCCESS;
        struct Report {
            bool enabled;
            int source;
            std::chrono::steady_clock::time_point start;
            const Recorder& recorder;
            bool signaledAtStart;
            ~Report() {
                if (!enabled) return;
                const auto now = std::chrono::steady_clock::now();
                const auto ms = std::chrono::duration<double, std::milli>(now - start).count();
                waitedMs += ms;
                syncWaitedMs[source] += ms;
                ++waits;
                CountThreadSync(source, ms);
                CountSiteWait(ms);
                if (!signaledAtStart) GuestMemory::NoteLockedGpuWait(ms);
                if (now - lastReport > std::chrono::seconds(10)) {
                    lastReport = now;
                    const auto& h = holdCounters;
                    AgcDriver::ProfilePrint_nid_no_patch("[recorder] %llu syncs waited %.1f s for the GPU in total (sources, count/wait: idle %llu/%.1fs, pending write %llu/%.1fs, recorded store %llu/%.1fs, address-based %llu/%.1fs, other %llu/%.1fs); hook %llu calls, %llu locked; %llu targeted syncs left %llu batches in flight; snapshot %llu rebuilds %.0f ms, %llu notes covered; %llu unlocked timeline waits %.1f s; %llu submissions, %zu label entries, %llu completion labels pending; fence waits by thread (count/wait):%s; top sync sites (source@caller syncs/batches/wait):%s; under holds (cumulative): %llu completions ran %.0f ms (kept objects released %.0f ms), pending-write syncs from completions: %llu skipped, %llu waited %.0f ms; %llu reaps (%llu with work) retired %llu batches in %.0f ms; hook waits unlocked %llu / %.0f ms GPU (pending write %llu / %.0f ms, recorded store %llu / %.0f ms) + %.0f ms relock (%llu found the recorder torn down), locked %llu; deferred releases: on the release thread %llu batches (%llu objects) in %.0f ms, inline %llu batches (%llu objects) in %.0f ms (%llu batches over the queue bound of %zu), queue max %llu batches, %llu pending\n",static_cast<unsigned long long>(waits), waitedMs / 1000, static_cast<unsigned long long>(syncCounts[0]), syncWaitedMs[0] / 1000, static_cast<unsigned long long>(syncCounts[1]), syncWaitedMs[1] / 1000, static_cast<unsigned long long>(syncCounts[2]), syncWaitedMs[2] / 1000, static_cast<unsigned long long>(syncCounts[3]), syncWaitedMs[3] / 1000, static_cast<unsigned long long>(syncCounts[4]), syncWaitedMs[4] / 1000, static_cast<unsigned long long>(hookCalls.load()), static_cast<unsigned long long>(hookLocks.load()), static_cast<unsigned long long>(targetedSyncs.load()), static_cast<unsigned long long>(batchesLeftInFlight.load()), static_cast<unsigned long long>(snapshotRebuilds), snapshotRebuildMs, static_cast<unsigned long long>(snapshotCovered), static_cast<unsigned long long>(unlockedWaits.load()), unlockedWaitedUs.load() / 1e6, static_cast<unsigned long long>(recorder.submissions), recorder.PendingLabels(), static_cast<unsigned long long>(completionLabels.load()), ThreadSyncReport().c_str(), SyncSiteReport().c_str(), static_cast<unsigned long long>(h.completions), h.completionMs, h.keptReleaseMs, static_cast<unsigned long long>(h.completionSyncsSkipped), static_cast<unsigned long long>(h.completionSyncsWaited), h.completionSyncWaitMs, static_cast<unsigned long long>(h.reaps), static_cast<unsigned long long>(h.reapsWithWork), static_cast<unsigned long long>(h.reapBatches), h.reapMs, static_cast<unsigned long long>(h.hookUnlockedWaits), h.hookUnlockedWaitMs, static_cast<unsigned long long>(h.hookUnlockedWaitsBySource[1]), h.hookUnlockedWaitMsBySource[1], static_cast<unsigned long long>(h.hookUnlockedWaitsBySource[2]), h.hookUnlockedWaitMsBySource[2], h.hookRelockMs, static_cast<unsigned long long>(h.hookUnlockedTornDown), static_cast<unsigned long long>(h.hookLockedWaits), static_cast<unsigned long long>(threadReleases.load()), static_cast<unsigned long long>(threadObjects.load()), threadReleaseUs.load() / 1000.0, static_cast<unsigned long long>(inlineReleases.load()), static_cast<unsigned long long>(inlineObjects.load()), inlineReleaseUs.load() / 1000.0, static_cast<unsigned long long>(inlineOverBound.load()), ReleaseQueueBound(), static_cast<unsigned long long>(releaseQueueMax.load()), static_cast<unsigned long long>(deferredPending.load()));
                    AgcDriver::ProfilePrint_nid_no_patch("[recorder] completion label stores: %llu run, %llu skipped (no CPU write-back overlapped them); %llu counted pending at a write-back; %llu write-backs over a tracked label; %llu write-back completions pending\n", static_cast<unsigned long long>(completionStoresRun.load()), static_cast<unsigned long long>(completionStoresSkipped.load()), static_cast<unsigned long long>(completionLabelsCountedLate.load()), static_cast<unsigned long long>(writeBacksOverLabels.load()), static_cast<unsigned long long>(writeBackCompletions.load()));
                    AgcDriver::ProfilePrint_nid_no_patch("[recorder] submits %llu, vkQueueSubmit mean %.1f us, max %.1f us\n", static_cast<unsigned long long>(submitCount), submitCount != 0 ? submitUs / static_cast<double>(submitCount) : 0.0, submitMaxUs);
                    const auto reads = Recorder::ReadCounts();
                    AgcDriver::ProfilePrint_nid_no_patch("[recorder] in-place reads: %llu noted, %llu queries, hits by reader: dispatch element %llu, gpu copy %llu, address-based %llu, indirect %llu, storage upload %llu, copy source %llu, draw input %llu, address-based read-only %llu; %llu hits on signaled batches ignored\n", static_cast<unsigned long long>(reads.noted), static_cast<unsigned long long>(reads.queries), static_cast<unsigned long long>(reads.hits[0]), static_cast<unsigned long long>(reads.hits[1]), static_cast<unsigned long long>(reads.hits[2]), static_cast<unsigned long long>(reads.hits[3]), static_cast<unsigned long long>(reads.hits[4]), static_cast<unsigned long long>(reads.hits[5]), static_cast<unsigned long long>(reads.hits[6]), static_cast<unsigned long long>(reads.hits[7]), static_cast<unsigned long long>(reads.staleIgnored));
                }
            }
        } report{profile, source, waitStart, *this, signaledAtStart};
        submitOtherLaneBeforeWait(*batch);
        const auto waitFences = function(waitForFences, "vkWaitForFences");
        auto result = waitFences(context.device, 1, &batch->fence, VK_TRUE, 5'000'000'000ull);
        for (int waited = 5; result == VK_TIMEOUT; waited += 5) {
            // A batch still running after 5 s is reported (every 5 s) so a GPU-side hang is visible.
            std::fprintf(stderr, "[gpu] recorded batch still running on the GPU after %d s\n", waited);
            if (waited == 10) std::fprintf(stderr, "[gpu] recorded batch %llu still running: %s; %s\n", static_cast<unsigned long long>(batch->serial), runningRanges(*batch).c_str(), laneState(*batch).c_str());
            result = waitFences(context.device, 1, &batch->fence, VK_TRUE, 5'000'000'000ull);
        }
        if (result != VK_SUCCESS && result != VK_ERROR_DEVICE_LOST) {
            const auto idle = context.Function<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle")(context.device);
            Check(idle, "vkDeviceWaitIdle after recorder fence failure");
        }
        if (result != VK_SUCCESS) {
            release(*batch);
            Check(result, "vkWaitForFences recorder");
        }
    }
    // Every batch <= the retired serial has finished: with two lanes a batch can finish before an
    // older one of the other lane, so the bound is the oldest still in flight.
    // With the async lane a use recorded into an open (or later-submitted) batch of one lane carries
    // the serial the other lane's batch may get first (UseSerial), so the bound also stays below
    // every open or in-flight batch's opening serial (APS5_NO_LANE_OPEN_SERIAL=1: as before).
    ForgetPendingCommands(batch->commands);
    for (const auto chunk : batch->chunks) ForgetPendingCommands(chunk);
    auto retiredBound = inFlight.empty() ? batch->serial : std::min(batch->serial, inFlight.front()->serial - 1);
    if (asyncTimeline != VK_NULL_HANDLE && !RuntimeSwitches::Set(RuntimeSwitch::NoLaneOpenSerial)) {
        const auto plain = retiredBound;
        for (const auto& open : lanes) {
            if (open != nullptr) retiredBound = std::min(retiredBound, open->openedAt - 1);
        }
        for (const auto& flying : inFlight) retiredBound = std::min(retiredBound, flying->openedAt - 1);
        if (retiredBound != plain) laneHeldRetires.fetch_add(1, std::memory_order_relaxed);
    }
    for (auto seen = retiredSerial.load(std::memory_order_relaxed); seen < retiredBound && !retiredSerial.compare_exchange_weak(seen, retiredBound, std::memory_order_acq_rel);) {
    }
    if (asyncTimeline != VK_NULL_HANDLE) {
        // Batches at or below the retired serial need no wait any more.
        const auto retired = retiredSerial.load(std::memory_order_acquire);
        std::lock_guard logLock(laneLogMutex);
        while (!laneLog.empty() && laneLog.front().first <= retired) laneLog.pop_front();
    }
    readGpuTiming(*batch);
    readSamples(*batch);
    if (batch->serial != 0) {
        std::lock_guard ringLock(completedMutex);
        auto& entry = completed[batch->serial % completed.size()];
        entry.serial = batch->serial;
        entry.gpuStartNs = batch->gpuStartNs;
        entry.gpuEndNs = batch->gpuEndNs;
        entry.lane = batch->lane;
        entry.submittedAt = batch->submittedAt;
        entry.fenceSeenAt = std::chrono::steady_clock::now();
        entry.readGeneration = batch->readGeneration;
        entry.reads.clear();
        if (FlipReadCheck()) {
            entry.reads = notedReads(*batch);
        }
    }
    // Completions store GPU results to guest memory; a failing one is reported, the rest still run.
    // Timed (APS5_PROFILE_DRAW) with the release of the kept objects: both run under whichever hold
    // reaped or synced the batch. Inside them the flush hook makes no pending-write wait (SyncThrough).
    const bool profile = DrawProfiled();
    const auto completionStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    {
        struct InCompletion {
            InCompletion() { ++completionDepth; }
            ~InCompletion() { --completionDepth; }
        } inCompletion;
        for (auto& action : batch->completions) {
            try {
                action();
            } catch (const BdaUnalignedAccess& error) {
                static std::mutex failuresMutex;
                static std::unordered_map<std::uint32_t, std::uint64_t> failures;
                constexpr std::uint64_t kDeferredFailureFirst = 8, kDeferredFailureEvery = 1024;
                const auto count = [&] {
                    std::lock_guard lock(failuresMutex);
                    return ++failures[error.instruction];
                }();
                if (count <= kDeferredFailureFirst) std::fprintf(stderr, "[gpu] deferred write-back failed: %s\n", error.what());
                else if (count % kDeferredFailureEvery == 0) std::fprintf(stderr, "[gpu] deferred write-back failed with an unaligned BDA access at pc 0x%x %llu times so far; latest: %s\n", error.instruction, static_cast<unsigned long long>(count), error.what());
            } catch (const std::exception& error) {
                AgcDriver::LogCoalescedStderr_nid_no_patch("[gpu] deferred write-back failed: %s\n", error.what());
            }
        }
    }
    if (!batch->completions.empty()) KernelWakeSleepers_nid_no_patch();
    if (profile) holdCounters.completions += batch->completions.size();
    const auto keptStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // Deferred only from inside a hold: the unlock that releases the list is this thread's own, and
    // a caller finishing batches without the mutex (a test) might never make one.
    if (releaseNow || ReleaseUnderLock() || !GuestMemory::GpuMutex().HeldByThisThread()) {
        batch->completions.clear();
        batch->kept.clear();
    } else {
        // To this thread's unlock (see ReleaseDeferredKeeps); the completions go with the objects,
        // their captures hold the same ones. The push comes first: a failed one (the list's growth)
        // destroys the batch's objects here, under the mutex, counts nothing the destructor would
        // wait for and must not escape (the rest of finish() releases the fence and command buffer).
        try {
            DeferredBatches().push_back({std::move(batch->kept), std::move(batch->completions)});
            deferredPending.fetch_add(1, std::memory_order_acq_rel);
            DeferredBytes() += batch->keptBytes;
        } catch (...) {
        }
        batch->completions.clear();
        batch->kept.clear();
    }
    if (profile) {
        const auto now = std::chrono::steady_clock::now();
        holdCounters.keptReleaseMs += std::chrono::duration<double, std::milli>(now - keptStart).count();
        holdCounters.completionMs += std::chrono::duration<double, std::milli>(now - completionStart).count();
    }
    // The batch's label entries leave the table (a later label to the same dword already replaced
    // its entry and belongs to another batch). Correctness never depended on this removal.
    removeLabels(*batch);
    release(*batch);
}

void Recorder::discard(std::unique_ptr<Batch> batch) noexcept {
    removeLabels(*batch);
    if (batch->completionLabelCount != 0) completionLabels.fetch_sub(batch->completionLabelCount, std::memory_order_acq_rel);
    if (batch->completionStoreCount != 0) completionStores.fetch_sub(batch->completionStoreCount, std::memory_order_acq_rel);
    if (batch->writeBackCompletionCount != 0) writeBackCompletions.fetch_sub(batch->writeBackCompletionCount, std::memory_order_acq_rel);
    if (activeRecorder == this) pendingLabelSince.store(NoPendingLabel, std::memory_order_release);
    release(*batch);
    try {
        publishPendingWrites();
    } catch (...) {
    }
}

void Recorder::removeLabels(Batch& batch) {
    if (!batch.labelDwords.empty() || !batch.wideLabels.empty()) {
        std::lock_guard tableLock(labelTableMutex);
        for (const auto dword : batch.labelDwords) {
            const auto found = labels.find(dword);
            if (found != labels.end() && found->second.batch == &batch) labels.erase(found);
        }
        for (const auto entry : batch.wideLabels) wideLabels.erase(entry);
        recordedLabels.store(labels.size(), std::memory_order_relaxed);
    }
    batch.labelDwords.clear();
    batch.wideLabels.clear();
}

void Recorder::release(Batch& batch) noexcept {
    if (PendingCommandsTracked()) {
        try {
            ForgetPendingCommands(batch.commands);
            for (const auto chunk : batch.chunks) ForgetPendingCommands(chunk);
        } catch (...) {
        }
    }
    if (batch.queries != VK_NULL_HANDLE) {
        if (!GpuTimingEnabled() && sparePools.size() < 64) {
            try {
                sparePools.push_back(batch.queries);
                batch.queries = VK_NULL_HANDLE;
            } catch (...) {
            }
        }
        if (batch.queries != VK_NULL_HANDLE) context.Function<PFN_vkDestroyQueryPool>("vkDestroyQueryPool")(context.device, batch.queries, nullptr);
    }
    batch.queries = VK_NULL_HANDLE;
    if (batch.samples != VK_NULL_HANDLE && batch.samplePool == nullptr) context.Function<PFN_vkDestroyQueryPool>("vkDestroyQueryPool")(context.device, batch.samples, nullptr);
    batch.samples = VK_NULL_HANDLE;
    batch.samplePool.reset();
    for (const auto pool : batch.endedSamples) context.Function<PFN_vkDestroyQueryPool>("vkDestroyQueryPool")(context.device, pool, nullptr);
    batch.endedSamples.clear();
    batch.segments = VK_NULL_HANDLE;
    batch.segmentPool.reset();
    // Split-off command buffers: a submitted (so completed) batch's are reused; a discarded one's
    // may still be recording (an open prelude) and are freed.
    for (auto chunk : batch.chunks) {
        if (batch.submitted && spareChunks[static_cast<std::size_t>(batch.lane)].size() < 256) {
            try {
                spareChunks[static_cast<std::size_t>(batch.lane)].push_back(chunk);
                continue;
            } catch (...) {
            }
        }
        context.Function<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers")(context.device, poolOf(batch.lane), 1, &chunk);
    }
    batch.chunks.clear();
    batch.prelude = {};
    // A completed (or never submitted) batch's objects are kept for reuse: the fence is signaled or
    // untouched, so resetting it cannot block, and the command buffer is no longer pending.
    if (batch.commands != VK_NULL_HANDLE && batch.fence != VK_NULL_HANDLE && spare[static_cast<std::size_t>(batch.lane)].size() < 64 && function(resetFences, "vkResetFences")(context.device, 1, &batch.fence) == VK_SUCCESS) {
        spare[static_cast<std::size_t>(batch.lane)].emplace_back(batch.commands, batch.fence);
        batch.commands = VK_NULL_HANDLE;
        batch.fence = VK_NULL_HANDLE;
        return;
    }
    if (batch.commands != VK_NULL_HANDLE) context.Function<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers")(context.device, poolOf(batch.lane), 1, &batch.commands);
    if (batch.fence != VK_NULL_HANDLE) context.Function<PFN_vkDestroyFence>("vkDestroyFence")(context.device, batch.fence, nullptr);
    batch.commands = VK_NULL_HANDLE;
    batch.fence = VK_NULL_HANDLE;
}

}
