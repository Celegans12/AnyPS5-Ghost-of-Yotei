#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_RECORDER_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_RECORDER_HPP

#include "prx/libSceAgcDriver/Graphics/include/PendingWriteRanges.hpp"
#include "prx/libSceAgcDriver/Graphics/include/BarrierBatch.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Context.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PassHazards.hpp"
#include "prx/libSceAgcDriver/Execution/include/Mutex.hpp"
#include <unordered_map>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <array>
#include <deque>
#include <mutex>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <source_location>
#include <span>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace AgcDriver::Graphics {

class Buffer;

struct PassLibraryState {
    VkCullModeFlags cullMode;
    VkFrontFace frontFace;
    std::array<float, 3> depthBias;
    std::array<float, 2> depthBounds;
    VkBool32 depthTest;
    VkBool32 depthWrite;
    VkCompareOp depthCompare;
    VkBool32 boundsTest;
    VkBool32 stencilTest;
    VkStencilOpState stencilFront;
    VkStencilOpState stencilBack;
};

struct PassBinding {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkViewport viewport{};
    VkRect2D scissor{};
    std::array<float, 3> depthBias{};
    std::array<float, 2> depthBounds{};
    bool hasLibrary = false;
    PassLibraryState library{};
};

// Accumulates GPU work across guest commands so the CPU does not wait for each one. Dispatches and the
// copies that feed them record into one open batch; Submit sends it to the queue without waiting and
// Sync waits for every batch, then runs its completion actions (write-backs) in order. Objects handed
// to Keep live until the batch that recorded them completed. Guest memory ranges the recorded work
// will write are noted, so a CPU access to such a range (the GuestMemory flush hook) syncs first.
// Every call happens under GuestMemory::GpuMutex, except WaitSerial and the static lock-free readers
// below. The noted ranges are also published as an immutable snapshot (rebuilt under the mutex at
// every note and after a batch's completions ran) that the flush hook reads without the mutex, so
// accesses overlapping nothing never wait behind device work.
//
// Submissions are numbered (serials) and, when the device has timeline semaphores, every Submit
// signals a timeline semaphore with its serial: a thread can then wait for "everything submitted
// up to serial S" WITHOUT the mutex (WaitSerial), because the monotonic value cannot be reset or
// recycled the way the pooled batch fences are, and afterwards run the completions under the mutex
// (FinishUpTo). Without timeline semaphores callers use the locked Sync as before.
class Recorder {
public:
    // `timelineSemaphores`: the device enabled VK_KHR_timeline_semaphore (WaitSerial is usable).
    explicit Recorder(const Context& context, bool timelineSemaphores = false);
    ~Recorder();
    Recorder(const Recorder&) = delete;
    Recorder& operator=(const Recorder&) = delete;

    // The open batch's command buffer, starting a batch when none is open. `coveredAccess`, when
    // given, receives the destination access mask of the last recorded command's trailing barrier
    // when that barrier had ALL_COMMANDS as its destination stage (MarkCovered), else 0: every
    // write recorded so far is then available and visible to those accesses of any later stage,
    // so a dispatch, fill or copy whose leading barrier asks for a subset of them may skip it
    // (the [barriers] line counts the merges). The call clears the mask (whatever the caller
    // records is assumed uncovered until it marks); a new batch starts uncovered.
    VkCommandBuffer Commands(VkAccessFlags* coveredAccess = nullptr, std::source_location where = std::source_location::current());
    // After a trailing barrier with ALL_COMMANDS as its destination stage: `access` is its
    // destination access mask.
    void MarkCovered(VkAccessFlags access);
    void MarkShaderReadsCovered() { MarkCovered(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT); }
    // Dispatch overlap (APS5_NO_DISPATCH_OVERLAP=1 off). A guest compute ring may run two of its
    // dispatches at once unless the title orders them (a CS partial flush, a cache action, a release
    // event, a wait, or any other packet between them); the packet loop says so per dispatch
    // (SetDispatchOrder, thread-local, read once by the next recorded dispatch of the thread). A
    // dispatch that may overlap the next one leaves its trailing barrier deferred
    // (DeferDispatchBarrier, keyed by its guest queue); the next dispatch of the same queue that the
    // title left unordered records into the same batch without a leading barrier (OverlapCommands),
    // and every other path that records a command (Commands, StartDrawPass, the label and key store
    // runs, sample dumps, Submit) records the deferred barrier first, so nothing else ever sees the
    // dispatches' writes unordered. The leading barrier of the first dispatch of such a run orders
    // everything recorded before the run, for all of them.
    // Async compute lane (APS5_ASYNC_LANE=<ring>, hex, e.g. 51; off by default). The work a guest
    // compute ring records goes to a second open batch (lane 1) submitted to its own VkQueue with
    // its own timeline, so queue 0's later batches and the CPU waits for them do not queue behind
    // it on the GPU. One global serial per batch; each batch knows its lane. GPU order between the
    // lanes: a lane-1 batch waits for everything lane 0 submitted before it opened (the main open
    // batch is submitted first), and a lane consuming a label the other lane stored (a WAIT_REG_MEM
    // answered from the label table, NoteConsumedLabel) waits for that batch. Everything else the two
    // lanes do is unordered, as two rings are on the hardware unless the title synchronizes them.
    // Scans of pending work (writes, reads, labels) cover both lanes; prefix waits (Sync,
    // WaitSerial, FinishUpTo) wait for both lanes up to the serial; the flush hook's targeted waits
    // (SyncThrough) and Reap progress per lane. Keep() holds an object for both lanes' batches.
    static std::uint32_t AsyncLaneRing();
    static bool PendingCommandsTracked();
    static bool LaneOwnFamily();
    static void FilterLaneBarrier(VkPipelineStageFlags& sourceStage, VkPipelineStageFlags& destinationStage, VkAccessFlags& sourceAccess, VkAccessFlags& destinationAccess);
    static bool CommandBufferPending(VkCommandBuffer commands, std::uint64_t generation, int* lane);
    static std::uint64_t CommandBufferGeneration(VkCommandBuffer commands);
    static int LaneOfQueue(std::uint32_t queue);
    struct LaneScope {
        int previous;
        explicit LaneScope(int lane);
        ~LaneScope();
        LaneScope(const LaneScope&) = delete;
        LaneScope& operator=(const LaneScope&) = delete;
    };
    // A WAIT_REG_MEM of the calling thread answered from the label table: the thread's lane's next
    // GPU work waits for the other lane's batches that stored those dwords (applied at the next
    // batch open or command, under the mutex).
    static void NoteConsumedLabel(std::uint64_t address, std::size_t bytes);
    // Records the calling thread's work into `lane` until destroyed, with the GPU edges a switch
    // needs: the lane left is submitted and the lane entered waits for it, and back at the end
    // (a dispatch of the async ring that touches images goes to the main lane this way).
    struct LaneSwitch {
        Recorder* recorder;
        int from;
        int to;
        LaneSwitch(Recorder* recorder, int lane);
        ~LaneSwitch() noexcept(false);
        LaneSwitch(const LaneSwitch&) = delete;
        LaneSwitch& operator=(const LaneSwitch&) = delete;
    };
    // The calling thread's lane as LaneScope set it (0 unless the async lane runs it).
    static int ThreadLane();
    bool AsyncLaneActive() const { return asyncTimeline != VK_NULL_HANDLE; }
    // Submits the open batches of both lanes (a deadline flush, a drain).
    void SubmitAllLanes();
    static bool DispatchOverlapEnabled();
    static void SetDispatchOrder(std::uint32_t queueKey, bool unordered);
    // The order the packet loop set for this thread's next dispatch, cleared: the queue key (0 =
    // none) and whether the title left it unordered after the queue's previous dispatch.
    static std::uint32_t TakeDispatchOrder(bool& unordered);
    // The order set for this thread's next dispatch without taking it: its queue key when the title
    // left it unordered, else 0 (a build's copy-ins recorded before that dispatch, see RunCommands).
    static std::uint32_t PeekUnorderedDispatch();
    // `owner`: the dispatch's resources object; a run never takes the same one twice (a template's
    // data refresh would overwrite words an earlier dispatch of the run may still read).
    // `accesses`: the dispatch's guest ranges as GuestBufferMemory::RunAccesses gives them (see
    // RunAtomicConflict).
    VkCommandBuffer OverlapCommands(std::uint32_t queueKey, std::span<const void* const> owners, VkAccessFlags* coveredAccess, bool& overlapped, std::span<const std::array<std::uint64_t, 3>> accesses = {});
    void DeferDispatchBarrier(std::uint32_t queueKey, std::span<const void* const> owners);
    struct OverlapStatistics {
        std::uint64_t deferred, overlapped;
    };
    static OverlapStatistics OverlapCounts();
    // The copy-ins of an unordered dispatch joining an open run of its ring (GuestBufferMemory::
    // recordGpuCopies): the command buffer without recording the deferred barrier when a run of
    // `queueKey` is open and `owner` (the build's guest memory, whose shadows the copies fill) takes
    // no part in it yet; `inRun` then says the copies need no leading barrier (the run's first
    // dispatch ordered everything before the run for transfers too). Else Commands(coveredAccess).
    VkCommandBuffer RunCommands(std::uint32_t queueKey, const void* owner, bool& inRun, VkAccessFlags* coveredAccess = nullptr, std::span<const std::array<std::uint64_t, 3>> accesses = {});
    // Atomics in a staged shadow (APS5_NO_RUN_ATOMIC_GUARD=1 off; an APS5_AB switch). The dispatches of
    // a run may update the same guest dwords atomically, which the hardware keeps coherent; a region
    // copied into a shadow for one of them is not: its copy-in reads the memory before the run's
    // other dispatches ran (a prelude copy-in even before the first), and its copy-back stores its
    // own count over theirs. So a dispatch does not join the open run when one of its ranges overlaps
    // a copied region with atomics of a dispatch of the run, or a copied region with atomics of its
    // own overlaps any range of one (the run is closed first, as for an owner it holds already).
    // Reads across a shadow (APS5_NO_RUN_STAGED_READ_GUARD=1 off; an APS5_AB switch). On the hardware a
    // dispatch reading what an earlier unordered one writes mostly sees its results: the earlier one
    // starts first. A shadow hides them for the whole run: a copied region of the joining dispatch is
    // filled before the run (or before the run's first dispatch, a prelude), and a dispatch of the run
    // that writes a copied region stores into memory only at the run's end. So a dispatch does not
    // join when a range it reads (in place or copied) overlaps a range a dispatch of the run writes and
    // either side of the overlap is a copied region (the run is closed first). Writes over writes stay
    // (the copy-backs store only the dwords that changed), as do accesses both in place.
    bool RunAtomicConflict(std::span<const std::array<std::uint64_t, 3>> accesses) const;
    bool RunRangeConflict(std::span<const std::array<std::uint64_t, 3>> accesses) const;
    static std::array<std::uint64_t, 2> RangeCheckCounts();
    // Opens a batch when none is open, recording nothing (no deferred dispatch barrier either).
    void OpenBatch() { ensureOpen(); }
    // Work an overlapping dispatch owes after itself (its staged copy-backs): recorded right after
    // the deferred barrier, wherever that is recorded. Only while a run is open.
    void AfterRun(std::function<void(Recorder&)> work);
    bool RunOpen() const { return open != nullptr && open->deferredDispatchQueue != 0; }
    // Batched staging (APS5_NO_BATCHED_STAGING=1 turns it off; an APS5_AB switch). NVIDIA drains the
    // GPU at every transfer and barrier recorded between two dispatches, so the staged copy-ins of
    // the dispatches that join a run go to a prelude command buffer submitted ahead of the run
    // (one barrier before it, one after), and the run's copy-backs share one trailing barrier.
    static bool BatchedStagingEnabled();
    // At a run's first dispatch (VulkanDevice::recordDispatch: overlap capable, not joining a run,
    // with staged copies of its own): ends the batch's command buffer and continues in a new one,
    // the run's prelude (PreludeCommands) going between the two. Returns the command buffer to
    // record into (the old one when the batch cannot split: a sample query is active).
    VkCommandBuffer SplitForRun();
    // The copy-ins of a dispatch joining the open run (RunCommands said inRun): the run's prelude,
    // begun with the barrier that orders it after everything before the run; VK_NULL_HANDLE when
    // the run has none (its first dispatch did not split), and the copies go inline.
    VkCommandBuffer PreludeCommands();
    // A pristine copy (APS5_STAGING_DIFF) of a shadow the prelude fills: recorded at the prelude's
    // end, after one transfer barrier for all of them.
    void PreludePristine(VkBuffer shadow, VkBuffer pristine, VkDeviceSize bytes);
    // The copy-backs a run's deferred barrier records after itself (AfterRun work) while batched
    // staging is on: they record no barriers of their own, and the run records one after all of
    // them. AfterRunWrite notes a guest range one writes and returns true when an earlier one of
    // the run wrote an overlapping range: the caller then records a barrier first (it orders every
    // earlier copy-back, so the noted ranges restart).
    bool AfterRunMerging() const { return open != nullptr && open->afterRunMerging; }
    bool AfterRunWrite(std::uint64_t begin, std::uint64_t end);
    // APS5_PROFILE_DRAW: batched staging and lost-overlap counts, cumulative.
    struct BatchedStagingStats {
        std::uint64_t splits, preludes, preludeCopies, pristineCopies, mergedCopyBacks, copyBackConflicts;
        std::uint64_t lostNoRun, lostOtherQueue, lostRenderPass, lostStoreRun, lostOwner;
    };
    static BatchedStagingStats BatchedStagingCounts();
    struct HandoverVerify {
        std::uint64_t begin = 0;
        std::uint64_t end = 0;
        std::shared_ptr<Buffer> import;
        std::shared_ptr<Buffer> first;
        std::shared_ptr<Buffer> pristine;
        std::shared_ptr<Buffer> result;
        std::shared_ptr<Buffer> before;
        std::shared_ptr<Buffer> after;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> written;
    };
    struct StagedCopyBack {
        std::uint64_t begin = 0;
        std::uint64_t end = 0;
        VkBuffer target = VK_NULL_HANDLE;
        std::uint64_t targetBase = 0;
        VkDeviceAddress targetAddress = 0;
        std::shared_ptr<Buffer> shadow;
        std::shared_ptr<Buffer> pristine;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> written;
        std::uint64_t claim = 0;
        bool dispatched = false;
        std::shared_ptr<HandoverVerify> verify;
    };
    enum class HandoverMiss : std::uint8_t { Range, Written, Region, Reach, Storage, Run, Early, Late, Count };
    enum class DeferMiss : std::uint8_t { Merging, Lease, Resident, Overlay, NoDiff, Unaligned, Validate, Count };
    struct HandoverStatistics {
        std::uint64_t deferred, deferredBytes, taken, sameBuffer, otherBuffer, notCopiedBytes, forwardedBytes, merged, mergedBytes, landed, landedBytes, refreshed;
        std::array<std::uint64_t, static_cast<std::size_t>(HandoverMiss::Count)> misses;
        std::array<std::uint64_t, static_cast<std::size_t>(DeferMiss::Count)> notDeferred;
        std::uint64_t verified, verifySkipped, inputDisagreements, finalDisagreements;
    };
    static constexpr std::uint64_t KeepAllClaims = ~std::uint64_t{0};
    static bool StagingDiffHandover();
    static std::uint64_t VerifyStagingHandover();
    static HandoverStatistics HandoverCounts();
    static void CountHandover(bool sameBuffer, std::uint64_t bytes);
    static void CountHandoverMiss(HandoverMiss reason);
    static void CountDeferMiss(DeferMiss reason);
    static void CountVerifySkipped();
    static const char* HandoverMissName(HandoverMiss reason);
    static const char* DeferMissName(DeferMiss reason);
    void DeferCopyBack(StagedCopyBack entry);
    bool HasPendingCopyBacks() const { return open != nullptr && !open->copyBacks.empty(); }
    bool PendingCopyBackOverlaps(std::uint64_t address, std::size_t bytes) const;
    StagedCopyBack* PendingCopyBack(std::uint64_t begin, std::uint64_t end, VkBuffer target, std::uint64_t targetBase);
    std::uint64_t NewClaimToken() { return ++claimTokens; }
    StagedCopyBack* ClaimedCopyBack(std::uint64_t token, std::uint64_t begin, std::uint64_t end);
    void ReleaseClaims(std::uint64_t token);
    void MarkClaimsDispatched(std::uint64_t token);
    std::vector<StagedCopyBack> TakeClaims(std::uint64_t token);
    void LandCopyBacks(VkAccessFlags* coveredAccess = nullptr);
    void NoteLandingSite(const std::source_location& where = std::source_location::current());
    static std::string TakeLandingSites(std::size_t limit);
    void FinishHandoverVerify(VkCommandBuffer commands, std::shared_ptr<HandoverVerify> verify, const StagedCopyBack& entry, bool landed);
    class ClaimKeep {
    public:
        ClaimKeep(Recorder& recorder, std::uint64_t token) : recorder(recorder), lane(static_cast<std::size_t>(recorder.currentLane())), previous(std::exchange(recorder.keptClaims[lane], token)) {}
        ~ClaimKeep() { recorder.keptClaims[lane] = previous; }
        void Set(std::uint64_t token) { recorder.keptClaims[lane] = token; }
        ClaimKeep(const ClaimKeep&) = delete;
        ClaimKeep& operator=(const ClaimKeep&) = delete;
    private:
        Recorder& recorder;
        std::size_t lane;
        std::uint64_t previous;
    };
    // APS5_PROFILE_DRAW: the call sites that closed open runs, cumulative, most frequent first: one
    // text per site (file:line, flush path, run ring, closing thread's ring) and its count.
    // `ring`: only runs of that guest queue (~0u: all).
    static std::vector<std::pair<std::string, std::uint64_t>> RunCloseSites(std::size_t limit, std::uint32_t ring = ~0u);
    // APS5_PROFILE_DRAW: unordered dispatches by guest queue: overlapped, and not (no open run, other).
    static std::string OverlapByRing();
    // Staged dispatches in runs (APS5_NO_STAGED_OVERLAP=1 off; an APS5_AB switch): a dispatch with
    // buffers copied out of their imports joins and opens runs like any other.
    static bool StagedOverlapEnabled();
    // APS5_PROFILE_DRAW: the guest ranges the dispatches of the open run access, {begin, end, flags}
    // with RunAccessWritten / RunAccessCopied / RunAccessAtomic (NoteRunAccess, after each
    // DeferDispatchBarrier), and those of a dispatch joining the run checked against them
    // (CheckRunConflicts); RunConflictReport is the cumulative tally.
    static constexpr std::uint64_t RunAccessWritten = 1, RunAccessCopied = 2, RunAccessAtomic = 4, RunAccessImage = 8;
    void NoteRunAccess(std::uint64_t program, std::span<const std::array<std::uint64_t, 3>> accesses);
    void CheckRunConflicts(std::uint64_t program, std::span<const std::array<std::uint64_t, 3>> accesses) const;
    static std::string RunConflictReport();
    // APS5_PROFILE_DRAW: a reused build whose previous use still owes its copy-backs (staged regions
    // not copied back yet): where the run holding them is (this lane, the other lane, none).
    void NoteOwedCopyBack(const void* owner);
    static std::string OwedCopyBackReport();
    // A build reused while an open run still owes the copy-backs of its previous use (staged regions
    // of `owner`, the build's guest memory, see AfterRun): that run is closed first, so its
    // copy-backs are recorded from the shadows before the reuse's copy-ins refill them, and the
    // reuse records its own after its work. A run of the other lane is submitted, and this lane's
    // open batch waits for it on the GPU. APS5_NO_OWED_RUN_CLOSE=1 (an APS5_AB switch) leaves the
    // run open as before: the previous use's copy-backs then copy the refilled shadows and the
    // reuse's own are skipped. Returns whether a run was closed.
    bool CloseRunOwing(const void* owner, std::source_location where = std::source_location::current());
    // APS5_PROFILE_DRAW: deferred barriers recorded, by the path that recorded them (Commands, a draw
    // pass, key stores, a label store, the store run, sample dumps, Submit), cumulative.
    static constexpr std::size_t DeferredFlushSites = 7;
    static std::array<std::uint64_t, DeferredFlushSites> DeferredFlushCounts();
    struct DrawPassStart {
        VkCommandBuffer commands = VK_NULL_HANDLE;
        bool continued = false;
        bool barrier = true;
    };
    DrawPassStart StartDrawPass(std::uint64_t key, bool forced, bool fenced, const PassAccess& access, std::source_location where = std::source_location::current());
    void LeaveRenderPassOpen(std::uint64_t key, std::uint32_t timing, bool fenced, const PassAccess& access, std::function<void(VkCommandBuffer)> afterPass = {});
    PassBinding& PassBound();
    void SealPassWriteOnly();
    // DCC "uncompressed" key stores (DccMetadata.cpp StoreUncompressedOnGpu): queued on the open
    // batch and recorded as one run (one barrier pair for every queued fill) at Submit, before a
    // label store (RecordStore), or before a command that writes or reads a queued range (the
    // fill must precede a later key writer or reader in the batch: FlushKeyStores by the callers
    // that know their ranges). `seed` (kept) supplies an
    // unaligned head or tail; [begin, end) is the guest range. Debug aid: APS5_DCC_KEYS_EACH=1
    // records every store at once, as before (QueueKeyStore then records and returns).
    void QueueKeyStore(VkBuffer buffer, VkDeviceSize first, VkDeviceSize last, std::shared_ptr<void> seed, std::uint64_t begin, std::uint64_t end);
    bool HasQueuedKeyStores() const { return open != nullptr && !open->keyStores.empty(); }
    bool QueuedKeyStoreOverlaps(std::uint64_t address, std::size_t bytes) const;
    // Whether `overlaps(begin, end)` holds for a queued store's range.
    bool AnyQueuedKeyStore(const std::function<bool(std::uint64_t, std::uint64_t)>& overlaps) const;
    void FlushKeyStores(std::source_location where = std::source_location::current());
    void FlushKeyStoresOverlapping(std::uint64_t address, std::size_t bytes) { if (HasQueuedKeyStores() && QueuedKeyStoreOverlaps(address, bytes)) FlushKeyStores(); }
    bool Recording() const { return open != nullptr; }
    bool Idle() const { return lanes[0] == nullptr && lanes[1] == nullptr && inFlight.empty(); }
    std::uint64_t OpenSerial() const { return submissions + 1; }
    // The newest serial S such that every batch that may hold work recorded while OpenSerial() was
    // <= S has completed (a resource retired at OpenSerial() is free to reuse once it is <= this).
    // One lane: the oldest in-flight batch's serial - 1. With the async lane both lanes' open
    // batches report the same OpenSerial() and the one submitted later gets a higher serial, so
    // every open or in-flight batch also caps it at the serial it was opened at - 1.
    // APS5_NO_LANE_OPEN_SERIAL=1 (an APS5_AB switch) leaves the open batches and the opening serials
    // out as before: a slot retired in one lane's open batch could then be reused once the other
    // lane's earlier-opened batch completed, while the first one still read it.
    // RetiredSerial() (a use noted at UseSerial()) is capped the same way when a batch finishes.
    std::uint64_t CompletedThrough() const;
    static constexpr std::size_t MaxStreams = 16;
    using Token = std::array<std::uint64_t, MaxStreams>;
    static constexpr std::size_t LaneStreams = 2;
    Token CallerToken() const;
    Token AllToken() const;
    static std::uint64_t TokenThrough(const Token& token);
    bool TokenReached(const Token& token) const;
    void FinishToken(const Token& token);
    class CommandInHand {
    public:
        CommandInHand();
        ~CommandInHand();
        CommandInHand(const CommandInHand&) = delete;
        CommandInHand& operator=(const CommandInHand&) = delete;
    };
    static bool CommandBufferInHand();
    // Under the mutex, async lane only: the calling thread's lane's open (or next) batch waits on the
    // GPU for everything lane `from` recorded so far (its open batch is submitted first).
    void OrderAfterLane(int from);
    // APS5_PROFILE_DRAW: the [lane-order] line (CompletedThrough answers lowered by the opening
    // serials, cached-template data edges between the lanes).
    static std::string LaneOrderReport();
    static void CountTemplateEdge(bool beforeRefresh);
    // Whether recorded work still has completion actions (write-backs the CPU must see) to run.
    bool HasCompletions() const;
    void Keep(std::shared_ptr<void> object, std::size_t bytes = 0);
    void KeepThroughHold(std::shared_ptr<void> object);
    void KeepBytes(const void* owner, std::size_t bytes);
    std::size_t OpenKeptBytes() const { return open != nullptr ? open->keptBytes : 0; }
    void FlushDeferredReleases();
    static constexpr std::size_t KeptBytesBudget = std::size_t{512} << 20u;
    void BoundKeptBytes();
    // Waits for the oldest submitted batch (submitting the open one first when none is in flight)
    // and runs its completion, releasing what it kept; false when there is nothing to wait for or
    // the GPU mutex is not held by this thread.
    bool RetireOldest();
    std::size_t InFlightKeptBytes() const { return inFlightKeptBytes; }
    enum class SnapshotUse : std::uint8_t { Storage, Vertex, Index16, Index32, Index16Restart, Index32Restart };
    static constexpr std::size_t DrawSnapshotBudget = std::size_t{1024} << 20u;
    static constexpr std::size_t DrawSnapshotEntries = 1024;
    static constexpr std::size_t UnwrittenSnapshotEntries = 4096;
    static constexpr std::size_t DrawInputBudget = std::size_t{1024} << 20u;
    static constexpr std::size_t DrawInputEntries = 16384;
    std::shared_ptr<Buffer> UnwrittenDrawSnapshot(std::uint64_t address, std::size_t bytes, const std::array<std::uint64_t, 3>& stamp, VkDeviceSize* offset = nullptr);
    void NoteUnwrittenDrawSnapshot(std::uint64_t address, std::size_t bytes, const std::array<std::uint64_t, 3>& stamp, std::shared_ptr<Buffer> buffer, VkDeviceSize offset = 0);
    std::shared_ptr<Buffer> ReusableDrawSnapshot(std::uint64_t address, std::size_t bytes, SnapshotUse use = SnapshotUse::Storage, std::uint32_t* derived = nullptr, std::uint64_t generation = 0, VkDeviceSize* offset = nullptr);
    static constexpr std::size_t ContainingSnapshotProbes = 16;
    void KeepDrawSnapshot(std::uint64_t address, std::size_t bytes, std::uint64_t generation, std::uint64_t registryGeneration, std::shared_ptr<Buffer> buffer, SnapshotUse use = SnapshotUse::Storage, std::uint32_t derived = 0);
    // Owned draw snapshots (APS5_NO_OWNED_DRAW_SNAPSHOTS=1 off; an APS5_AB switch). A read-only draw
    // input outside the write watch (CollectWrites 0: host imports compared, not watched) had no
    // proof that it was unchanged, so every draw copied it whole into a new buffer. Its blocks are
    // armed with owned words (GuestMemory::ArmOwnedBlocks) before the copy; the copy is current
    // while OwnedProofHolds at the tracker generation read before the copy (no CPU store since the
    // arming, no stamp or untracked hint newer), the registry and the forget serial are unchanged.
    // The caller checks the pending writes first, as for every draw snapshot. An entry whose
    // words moved backs off arming (2^n - 1 misses, n <= 6); a hit clears the back-off.
    // `arm`: whether the caller should arm and keep its copy.
    static constexpr std::size_t OwnedSnapshotBudget = std::size_t{1024} << 20u;
    // Vertex and index inputs (CopyDrawInput, APS5_NO_OWNED_VERTEX_INPUTS=1 off) share the cache, keyed
    // by their use as well and keeping the derived word (an index buffer's highest index).
    // APS5_VERIFY_OWNED_SNAPSHOTS=<n>: the first n hits per 10 s also compare the copy with guest
    // memory (counted, a difference printed).
    static constexpr std::size_t OwnedSnapshotEntries = 16384;
    enum class OwnedSnapshotMiss : std::uint8_t { None, Absent, BackingOff, WordsMoved, StampsMoved, Mapping, Count };
    std::shared_ptr<Buffer> OwnedDrawSnapshot(std::uint64_t address, std::size_t bytes, bool& arm, OwnedSnapshotMiss& miss, SnapshotUse use = SnapshotUse::Storage, std::uint32_t* derived = nullptr);
    void KeepOwnedDrawSnapshot(std::uint64_t address, std::size_t bytes, std::vector<std::uint64_t> words, std::uint64_t since, std::uint64_t registryGeneration, std::uint64_t forgetSerial, std::shared_ptr<Buffer> buffer, SnapshotUse use = SnapshotUse::Storage, std::uint32_t derived = 0);
    void RefuseOwnedDrawSnapshot(std::uint64_t address, std::size_t bytes, SnapshotUse use = SnapshotUse::Storage);
    static std::array<std::uint64_t, 2> OwnedSnapshotVerifyCounts();
    std::size_t OwnedSnapshotBytes() const { return ownedSnapshotBytes; }
    // Whether the storage snapshot held for the range is stale only through the driver's stamps (GPU writes, its own
    // in-order stores), with no CPU store collected since: the caller collected the range first. Then the draw binds the
    // range in place (its reads are noted pending, so a CPU-side store over them waits or goes to the GPU in order) and
    // the snapshot is left as it is, neither refreshed nor dropped.
    bool DrawSnapshotGpuWrittenOnly(std::uint64_t address, std::size_t bytes) const;
    static constexpr std::size_t DrawUploadChunk = std::size_t{1} << 20u;
    struct UploadSlice {
        std::shared_ptr<Buffer> buffer;
        VkDeviceSize offset = 0;
        std::byte* bytes = nullptr;
    };
    UploadSlice DrawUpload(std::size_t bytes);
    static constexpr std::size_t IndexRangeEntries = 16384;
    static constexpr std::size_t KeptIndexRangeIndices = 4096;
    // C68: the kept highest index of the range when it is stale only through the driver's stamps (GPU writes; the
    // caller collected the range's CPU stores first); the entry stays as it is. Nothing when none is kept, the
    // registry moved, it is current, or a CPU store stamped a changed block.
    std::optional<std::optional<std::uint32_t>> GpuWrittenHighestIndex(std::uint64_t address, std::size_t bytes, SnapshotUse use) const;
    // The generation the kept highest index of the range was read at (0 when none is kept).
    std::uint64_t KeptHighestIndexGeneration(std::uint64_t address, std::size_t bytes, SnapshotUse use) const;
    bool KnownHighestIndex(std::uint64_t address, std::size_t bytes, SnapshotUse use, std::optional<std::uint32_t>& highest);
    void KeepHighestIndex(std::uint64_t address, std::size_t bytes, SnapshotUse use, std::uint64_t generation, std::uint64_t registryGeneration, std::optional<std::uint32_t> highest);
    void OnComplete(std::function<void()> action);
    void OweHostRead();
    void NotePendingWrite(std::uint64_t address, std::size_t bytes);
    void NotePendingFill(std::uint64_t address, std::size_t bytes, std::uint8_t value);
    void NotePendingWordFill(std::uint64_t address, std::size_t bytes, std::uint32_t word);
    // Notes several [begin, end) ranges and publishes the snapshot once (a dispatch writes many buffers).
    void NotePendingWrites(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges);
    bool PendingWriteOverlaps(std::uint64_t address, std::size_t bytes) const;
    // Whether a pending write over the range is in a batch of the other lane than the calling
    // thread's (open, or in flight): this lane's own pending writers run before what it records next.
    bool PendingWriteOtherLane(std::uint64_t address, std::size_t bytes) const;
    // Whether no unfinished batch writes the range any more: no open-batch overlap, and every
    // overlapping in-flight batch's fence has signaled (its in-place GPU stores are final in host
    // memory; its completion stores are the caller's business, see VulkanDevice::CopyBuffer).
    bool PendingWriteSettled(std::uint64_t address, std::size_t bytes) const;
    std::uint64_t LastWriteNote(std::uint64_t address, std::size_t bytes) const;
    std::uint64_t NewestWriteNote(std::uint64_t address, std::size_t bytes) const;
    struct PendingWrite {
        std::uint64_t begin;
        std::uint64_t end;
        std::uint64_t note;
        int value;
        std::int64_t word = -1;
    };
    std::vector<PendingWrite> PendingWritesOver(std::uint64_t address, std::size_t bytes) const;
    void PendingWriteRanges(std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges) const;
    // Batch read tracking: the guest ranges the recorded work reads IN PLACE through a host import
    // and the GPU has not executed yet (a V# element bound in place, a region the GPU copies out of
    // an import, an address-based build's leased heaps, indirect arguments, a GPU-direct storage
    // upload, the copy HLE's source). A CPU store into such a range before the batch ran would be
    // seen by the reader early (WAR); VulkanDevice::CopyBuffer refuses its CPU path on a hit. Noted
    // on the open batch, no snapshot: the only reader holds the mutex. `kind` names the reader for
    // the [recorder] hit counters. APS5_COPY_READ_TRACKING=0 notes nothing (ReadTracking() is then
    // false and the CPU copy falls back to Idle()).
    // AddressBasedReadOnly: the lease of an address-based build whose shaders never store through
    // BDA, so it marks no guest page at its completion; PendingWriterSerial does not wait for it
    // (APS5_NO_READ_ONLY_LEASE_SKIP=1 notes such leases as AddressBased, as before).
    enum class ReadKind : std::uint8_t { DispatchElement = 0, GpuCopy, AddressBased, Indirect, StorageUpload, CopySource, DrawInput, AddressBasedReadOnly, Count };
    static bool ReadTracking();
    void NotePendingRead(std::uint64_t address, std::size_t bytes, ReadKind kind);
    void NotePendingReads(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, ReadKind kind);
    using ReadList = std::vector<std::pair<std::uint64_t, std::uint64_t>>;
    void NotePendingReadList(std::shared_ptr<const ReadList> ranges, ReadKind kind);
    static bool ValidReadList(const ReadList& ranges);
    // Whether an unexecuted batch (open, or in flight with its fence unsignaled) reads the range in
    // place. A hit in an in-flight batch whose fence signaled meanwhile is a miss (one status
    // query per hit). `ignoreSignaled` false: every in-flight batch counts, whatever its fence.
    bool PendingReadOverlaps(std::uint64_t address, std::size_t bytes, bool ignoreSignaled = true) const;
    // The newest batch whose noted read overlaps the range (for the [copyhle] trace and the verify
    // switch): its serial (the open batch reports the serial it will get), recording queue, reader
    // kind, and whether its fence has signaled. Nullopt: no overlap.
    struct PendingReadInfo {
        std::uint64_t serial;
        std::uint32_t queue;
        ReadKind kind;
        bool open;
        bool signaled;
    };
    std::optional<PendingReadInfo> DescribePendingRead(std::uint64_t address, std::size_t bytes) const;
    // Counters of the read tracking (cumulative, for the [recorder] line): ranges noted, overlap
    // queries, hits by reader kind, and hits ignored because the reader's fence had signaled.
    struct ReadStatistics {
        std::uint64_t noted, queries, staleIgnored;
        std::array<std::uint64_t, static_cast<std::size_t>(ReadKind::Count)> hits;
    };
    static ReadStatistics ReadCounts();
    // Whether the OPEN (unsubmitted) batch writes the range: a wait on such a range must submit it.
    bool OpenWriteOverlaps(std::uint64_t address, std::size_t bytes) const;
    std::uint64_t PendingWriterSerial(std::uint64_t address, std::size_t bytes) const;
    std::uint64_t PendingWriterSerial(std::uint64_t address, std::size_t bytes, std::span<const std::uint64_t> exceptNotes) const;
    std::uint64_t PendingLeaseSerial(std::uint64_t address, std::size_t bytes) const;
    // Whether a batch of `lane` (open or in flight) holds a writer PendingWriterSerial would find over the range: a
    // noted write or an address-based lease. The GPU-ordered storage write-backs' lane condition (Texture.cpp).
    bool LaneWriterOverlaps(int lane, std::uint64_t address, std::size_t bytes) const;
    // A storage flush's writer wait (FinishWritersByLane): `leasesOnly` counts only address-based leases (the lease
    // wait of a GPU-ordered write-back, Texture.cpp), not noted writes.
    struct WriterWait {
        std::array<std::uint64_t, 2> targets{};
        std::size_t leftInFlight = 0;
        std::size_t leftOpen = 0;
    };
    WriterWait FinishWritersByLane(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, std::uint64_t leaseBegin, std::uint64_t leaseEnd, bool leasesOnly = false);
    bool WritersPendingOver(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, std::uint64_t leaseBegin, std::uint64_t leaseEnd, bool leasesOnly = false) const;
    // What SyncThrough(address, bytes) would wait for, for the [hooksync] attribution: the newest
    // batch whose noted range overlaps the access (the open batch counts first, with the serial it
    // will get), whether that batch's fence has already signaled (its GPU work is done, so the
    // access's bytes are already final; never for the open batch), that noted range, and how many
    // batches the wait finishes. Nullopt: no overlap.
    struct PendingWriteInfo {
        std::uint64_t serial;
        bool open;
        bool signaled;
        std::uint64_t rangeBegin;
        std::uint64_t rangeEnd;
        std::size_t batchesToFinish;
    };
    std::optional<PendingWriteInfo> DescribePendingWrite(std::uint64_t address, std::size_t bytes) const;
    // APS5_PROFILE_DRAW attribution of pending-write notes (the [htile] writer list): the thread
    // that notes a write names the program it records (SetWriteOrigin, 0 = none) and, for a
    // dispatch of the HTILE mask kernel's code, its mask and value words; each note keeps the
    // packet tag, the origin and its range in a ring that OriginOfNote reads back.
    struct WriteOrigin {
        std::uint64_t note = 0;
        std::uint64_t begin = 0;
        std::uint64_t end = 0;
        std::uint64_t program = 0;
        std::uint32_t opcode = 0;
        std::uint32_t queue = 0;
        std::uint32_t mask = 0;
        std::uint32_t value = 0;
        bool kernel = false;
    };
    static void SetWriteOrigin(std::uint64_t program);
    static void SetWriteOriginKernel(std::uint32_t mask, std::uint32_t value);
    static std::uint64_t CurrentWriteOrigin();
    // APS5_TRACE_LABEL_CLOBBER=1: the dwords of the latest 8192 label stores (NoteRecentLabel, every label path)
    // and each later write over one of them (NoteWriteOverLabels: every noted non-label write and every storage
    // write-back's stored ranges), with the write's origin, in a ring of 1024 that LabelClobbers reads back: a wait
    // that times out on a label reading another value than was stored names the writes that landed over it.
    struct LabelClobber {
        std::uint64_t label = 0;
        std::uint32_t labelValue = 0;
        std::uint32_t labelQueue = 0;
        std::uint64_t begin = 0;
        std::uint64_t end = 0;
        // The write note (0: a storage write-back's stored range), the recording program and packet, the
        // write-back reason on the thread (StorageTexture::CurrentFlushReason), and how long after the label.
        std::uint64_t note = 0;
        std::uint64_t program = 0;
        std::uint32_t opcode = 0;
        std::uint32_t queue = 0;
        const char* reason = nullptr;
        double afterMs = 0;
    };
    static constexpr std::size_t LabelClobberRecentLimit = 8192;
    static bool LabelClobberTraced();
    static void NoteRecentLabel(std::uint64_t address, std::span<const std::byte> bytes, std::uint32_t queue);
    static void NoteWriteOverLabels(std::uint64_t begin, std::uint64_t end, std::uint64_t note);
    static std::vector<LabelClobber> LabelClobbers(std::uint64_t address, std::size_t bytes);
    // Label dwords under a write that noted only its ClobbersPerWrite most recent labels (Recorder.cpp): a timed-out
    // wait with no clobber line may have lost its writer here when this is not 0.
    static std::uint64_t LabelClobbersSkipped();
    enum class CheckpointKind : std::uint64_t { Draw = 0x1, CopyIn = 0xf1, CopyBack = 0xf2, DiffCopyBack = 0xf3, BindlessPublish = 0xf4, DmaCopy = 0xf5, GpuCopies = 0xf6, BatchBegin = 0xb0, BatchEnd = 0xb1, AsyncDispatch = 0xb2 };
    static void SetCheckpointFunction(PFN_vkCmdSetCheckpointNV function);
    static bool CheckpointsOn();
    static void Checkpoint(VkCommandBuffer commands, CheckpointKind kind, std::uint64_t value);
    static std::optional<WriteOrigin> OriginOfNote(std::uint64_t note);
    // Ends and submits the open batch without waiting.
    void Submit();
    void HoldNextSubmit(VkSemaphore semaphore, std::uint64_t value);
    // Submits the open batch and returns the serial of the newest submitted batch (0 when nothing was
    // ever submitted); WaitSerial(serial) then covers all recorded work.
    std::uint64_t SubmitAndEpoch();
    std::uint64_t OpenBatchSerial();
    bool HasTimeline() const { return timeline != VK_NULL_HANDLE; }
    bool RecordDispatchArguments(VkCommandBuffer commands, VkDeviceAddress source, VkDeviceAddress arguments, const std::array<std::uint32_t, 3>* threadGroup = nullptr);
    // Waits until every batch up to `serial` completed on the GPU. Called WITHOUT GuestMemory::GpuMutex:
    // it touches only the immutable timeline semaphore (the caller keeps the device alive). Requires
    // HasTimeline(); the debug switch APS5_NO_TIMELINE makes the device create the recorder without one.
    void WaitSerial(std::uint64_t serial);
    bool WaitSerialFor(std::uint64_t serial, std::uint64_t timeoutNanos);
    // Under the mutex: finishes (completions, release) the in-flight batches up to `serial`, from the
    // front only; tolerates batches another thread finished meanwhile. Later batches stay in flight.
    void FinishUpTo(std::uint64_t serial);
    void FinishThroughOpened(std::uint64_t serial);
    // Submits and waits for every batch, running completions in order.
    void Sync();
    void CountSamples();
    bool CountingSamples() const { return countingSamples; }
    bool RecordMeshArguments(VkCommandBuffer commands, VkDeviceAddress record, VkDeviceAddress arguments, std::span<const std::uint32_t, 7> rules);
    // APS5_STAGING_DIFF=1 (GuestBufferMemory::RecordCopyBacks): stores into `target` the dwords of
    // `result` that differ from `pristine` (all three device addresses, `dwords` long), with the
    // stored count added to StagingDiffStoredDwords when `count`. False when the kernel is unavailable.
    bool RecordStagingDiff(VkCommandBuffer commands, VkDeviceAddress result, VkDeviceAddress pristine, VkDeviceAddress target, std::uint32_t dwords, bool count);
    std::uint64_t StagingDiffStoredDwords();
    std::uint64_t SamplesTotal();
    bool DumpSamples(VkDeviceAddress target, std::uint64_t address = 0);
    void NoteSampledDraw(VkCommandBuffer commands);
    void NoteDrawTraceToken(std::uint64_t token) noexcept;
    bool QueuesSampleDumps() const;
    void PrepareSampleSlot();
    void EndPassSamples();
    void RecordUncounted(const std::function<void(VkCommandBuffer)>& record);
    struct SampleDumpStatistics {
        std::uint64_t queued;
        std::uint64_t queuedInPass;
        std::uint64_t recordedAtOnce;
        std::uint64_t segments;
        std::uint64_t folds;
    };
    static SampleDumpStatistics SampleDumpCounts();
    struct QueuedWrite {
        std::uint64_t begin;
        std::uint64_t end;
        bool computed;
    };
    static std::vector<std::size_t> QueuedWriteOrder(std::span<const QueuedWrite> writes);
    static std::vector<std::size_t> QueuedWriteGroups(std::span<const QueuedWrite> writes);
    // Waits only for the batches up to the newest one that writes the range (submitting the open
    // batch when it is that one); later batches stay in flight. Fences of one queue signal in
    // submission order, so completions still run in order. Debug aid: APS5_NO_SYNC_THROUGH=1 syncs all.
    // `waitUnlocked` (the flush hook): when the caller's GpuMutex acquisition is the outermost one
    // on this thread and the device has a timeline, the GPU wait runs WITHOUT the mutex (released
    // and retaken here; the caller must hold nothing else that orders after it) and only the
    // completions run under it, so other queues do not queue behind a CPU read's wait. Inside a
    // batch's completion action no wait is made at all: every batch still in flight was recorded
    // after the completing one, and its store is that batch's in-order write (see Recorder.cpp).
    void SyncThrough(std::uint64_t address, std::size_t bytes, bool waitUnlocked = false);
    // Completes batches that already finished; returns whether nothing is in flight.
    bool Reap();
    std::uint64_t Submissions() const { return submissions; }
    // Lock-free: the serial the work recorded now will carry (the open batch's, or the next one's),
    // and the newest serial whose batch and every earlier one finished (their GPU work is done).
    std::uint64_t UseSerial() const { return submittedSerial.load(std::memory_order_acquire) + 1; }
    std::uint64_t RetiredSerial() const { return retiredSerial.load(std::memory_order_acquire); }
    // Batches submitted and not yet finished (what a full Sync() waits for); under GuestMemory::GpuMutex.
    std::size_t InFlightBatches() const { return inFlight.size(); }
    // Reaps that retired at least one batch so far (the [recorder] line's 'with work' count).
    static std::uint64_t ReapsWithWork();

    // A store of `bytes` into a host import (a label, or a COPY_DATA/DMA_DATA/DUMP_CONST_RAM store
    // of up to 64 KiB; `address` is its guest address) recorded into the open batch: ordered
    // after everything recorded before it and visible to the host and to later work. The stores
    // of a batch form one run recorded as the batch's last commands at Submit: one barrier
    // (everything so far -> transfer and host: every result of the batch reaches host memory
    // before any label of it lands, the order the title's pollers rely on), the
    // vkCmdUpdateBuffers, one transfer -> host barrier. A later command of the batch that writes
    // over a queued store's bytes or reads them in place must find the store recorded (the
    // callers that know their ranges call FlushStoresOverlapping, or FlushStores when they do
    // not, before recording): the run is then recorded in place, with a trailing barrier toward
    // the later work, and the next store starts a new run. Within a run a store contiguous with
    // the last queued one joins its vkCmdUpdateBuffer, one inside it replaces its bytes (the
    // later store wins, as in program order), and one overlapping a store queued earlier gets a
    // transfer-to-transfer barrier first (WAW). Debug aids: APS5_LABEL_RUNS_INLINE=1 records the
    // stores at once and closes the run at the next command (Commands()) or at Submit, as
    // before; APS5_NO_LABEL_RUNS=1 gives every store barriers of its own.
    void RecordStore(VkBuffer buffer, VkDeviceSize offset, std::span<const std::byte> bytes, std::uint64_t address, std::source_location where = std::source_location::current());
    bool HasQueuedStores() const { return open != nullptr && !open->run.queued.empty(); }
    bool QueuedStoreOverlaps(std::uint64_t address, std::size_t bytes) const;
    // Whether `overlaps(begin, end)` holds for a queued store's guest range.
    bool AnyQueuedStore(const std::function<bool(std::uint64_t, std::uint64_t)>& overlaps) const;
    void FlushStores(std::source_location where = std::source_location::current());
    void FlushStoresOverlapping(std::uint64_t address, std::size_t bytes) { if (HasQueuedStores() && QueuedStoreOverlaps(address, bytes)) FlushStores(); }

    // Pending-label table. A GPU label (RELEASE_MEM/WRITE_DATA recorded as a store into the batch)
    // is noted per 4-byte dword with the value it will store and a record-order stamp (the driver's
    // event serial, taken when the label is recorded). A WAIT_REG_MEM whose submission was received
    // (stamped) BEFORE the label was recorded may take the value from the table instead of waiting
    // for the GPU: any CPU store the game ordered before that submit call precedes the label in
    // program order exactly as on hardware, and later recorded work follows the label in queue
    // order. Entries recorded before the submission (the previous frame's label at the same address)
    // are trusted only under the late rule below (APS5_LABEL_TRUST_LATE=0 never trusts them).
    // Entries leave the table with their batch (a memory bound only). The note also enters the
    // label's range as a pending write of the open batch (the flush hook syncs CPU reads), marked
    // as the label's own so it does not count as an overwrite of the entry.
    static constexpr std::size_t LabelTableBytes = 64;
    void NoteLabel(std::uint64_t address, std::span<const std::byte> bytes, std::uint64_t stamp, std::uint32_t queue);
    // Late rule: an entry whose stamp is not newer than the wait's submission is still the value
    // memory will hold, unless a CPU store touched the dword since it was recorded (the table
    // cannot see CPU stores; the title recycles label slots by CPU writes) or a later recorded
    // non-label GPU write covers it. The table refuses a queued entry, one flagged `overwritten`
    // (noteWrite), and one whose record group has not closed (generation 0); the caller checks the
    // CPU side with GuestMemory::UnchangedSinceCollected against the hit's generation. Labels are
    // noted in groups (a worker's deferred labels recorded back to back, or one immediate label
    // or store): CloseLabelGroup, called by the recording thread after the group's last
    // MarkWritten, stamps the group's entries with the write tracker's generation at that point;
    // per-entry capture would fail, as the next label of the group stamps the shared 64 KiB block
    // newer. A generation of 0 leaves the entries unclosed (a failed record), as does a batch
    // already submitted at the close (its value may have landed before the generation was taken).
    static void CloseLabelGroup(std::uint64_t trackerGeneration);
    static bool LateTrust();
    struct LabelHit {
        std::uint64_t value;
        // The recording queue of the first dword, and its record stamp.
        std::uint32_t queue;
        std::uint64_t stamp;
        // Taken under the late rule: `generation` is the oldest group generation of the dwords.
        bool late;
        std::uint64_t generation;
    };
    // Why a lookup refused a late candidate (an entry with stamp <= afterStamp), for the trace.
    // BehindCompletion replaces the other reasons when the refused entry's value reaches memory
    // only through a completion action of its batch (AfterCompletions: the GPU has no view of the
    // range, or a write-back overwrote the GPU's store): a poller must reap that batch to converge.
    enum class LabelRefusal : std::uint8_t { None = 0, TrustOff, Queued, Overwritten, Unclosed, BehindCompletion };
    // Per calling thread (lookups run on the waiting worker): late candidates seen, in both modes,
    // and the refusals by reason ([packets] line deltas).
    struct LateStatistics {
        std::uint64_t candidates, queued, overwritten, unclosed;
    };
    static LateStatistics LateCounts();
    // The 4- or 8-byte value the table holds for `address` when every dword is present with a stamp
    // newer than `afterStamp`, or trustable under the late rule.
    std::optional<LabelHit> PendingLabel(std::uint64_t address, std::size_t bytes, std::uint64_t afterStamp, LabelRefusal* refusal = nullptr) const;
    std::size_t PendingLabels() const;
    // Whether any tracked label dword (recorded, or queued by a worker and not recorded yet) lies
    // inside [address, address + bytes): a range query for large ranges (a fill of megabytes),
    // where a per-dword lookup would not do.
    bool PendingLabelIn(std::uint64_t address, std::size_t bytes) const;
    bool CompletionLabelIn(std::uint64_t address, std::size_t bytes) const;
    // PendingLabel of the active recorder WITHOUT GuestMemory::GpuMutex: the table has a small mutex
    // of its own (every mutation holds both), so a WAIT_REG_MEM consults it without queueing behind
    // device work. Nothing is done under the table mutex but the lookup (it never takes the GPU mutex).
    static std::optional<LabelHit> LookupLabel(std::uint64_t address, std::size_t bytes, std::uint64_t afterStamp, LabelRefusal* refusal = nullptr);
    // The value alone, for callers asking whether any label is pending in a dword (afterStamp 0).
    static std::optional<std::uint64_t> LookupLabelValue(std::uint64_t address, std::size_t bytes, std::uint64_t afterStamp);
    static bool WideLabelIn(std::uint64_t address, std::size_t bytes);
    // A label a queue worker decoded but has not recorded yet (Driver.cpp DeferredLabels): it
    // enters the table with no batch, and only a lookup made on the noting thread (a WAIT_REG_MEM
    // of the same queue) takes its value, since that queue's later work follows the label in queue
    // order whenever the group is recorded; other queues and the CPU see it once it is recorded.
    // The range is also kept per thread, so a CPU access of it by the same worker (the flush hook)
    // has the group recorded first through the function SetQueuedLabelRecorder installed. Takes
    // the table mutex only. The queued entries live apart from the recorded ones: a recorded
    // label of the same dword (an older store still pending on the GPU) keeps serving the other
    // queues' waits and the driver's pending-label checks until the queued one is recorded.
    // Debug aid: APS5_NO_SEPARATE_QUEUED_LABELS=1 lets a queued entry replace the recorded one.
    static void NoteQueuedLabel(std::uint64_t address, std::span<const std::byte> bytes, std::uint64_t stamp, std::uint32_t queue);
    // After the calling worker recorded (or dropped) its queued labels: its ranges are cleared and
    // the entries of its dwords still without a batch (stored by the CPU, or dropped) leave the table.
    static void ForgetQueuedLabels();
    // The function the flush hook calls, on the accessing thread (which may hold the GPU mutex),
    // when an access overlaps one of that thread's queued labels; it records them. Set once.
    static void SetQueuedLabelRecorder(void (*recorder)());
    // Whether the lock-free pending-write snapshot (open, in-flight and finishing batches) overlaps
    // the range: false means no recorded work writes it, so a wait on it has nothing to submit.
    static bool SnapshotWriteOverlaps(std::uint64_t address, std::size_t bytes);
    // The snapshot itself (the sorted, merged union of the pending ranges; null when none), for a
    // reader that tests many ranges against one loaded snapshot: one atomic shared_ptr load per
    // validation instead of one per run, and every test sees the same snapshot (design13 R1's p0).
    using WriteRanges = std::vector<std::pair<std::uint64_t, std::uint64_t>>;
    static std::shared_ptr<const WriteRanges> PendingWriteSnapshot();
    static bool SnapshotOverlaps(const WriteRanges* snapshot, std::uint64_t address, std::size_t bytes);
    // A label behind pending completions (CPU write-backs the label must not precede): stored to
    // guest memory by a completion action appended to the open batch, or to the newest in-flight
    // batch when none is open (no empty submission), so it runs after every earlier write-back in
    // submission order. The range is noted as a pending write of that batch so CPU reads through the
    // flush hook still sync, and the label enters the table like a GPU one.
    // `storedOnGpu`: the same bytes were also recorded into the open batch (a host import), so the
    // completion re-stores them only when a CPU write-back noted by NoteWrittenBack overlapped the
    // range since; the plain store of a label the GPU has no view of always runs. An unconditional
    // completion store would land on memory the game may have reused by then (a stale label value
    // over a fresh command buffer). Debug aid: APS5_LABEL_STORE_ALWAYS=1 stores unconditionally.
    void AfterCompletions(std::uint64_t address, std::span<const std::byte> bytes, std::uint64_t stamp, std::uint32_t queue, bool storedOnGpu);
    bool AfterRecordedWork(std::function<void()> action);
    // A CPU store of GPU results into guest memory (GuestBufferMemory::WriteBack): recorded so a
    // completion label store can tell whether its bytes were overwritten. Under GuestMemory::
    // GpuMutex (every write-back runs inside finish() or a synchronous draw's wait): the first
    // write-back overlapping a completion label stored on the GPU is what makes that label's
    // completion store necessary, so it is counted into PendingCompletionLabels here rather than
    // at registration (APS5_COUNT_ALL_COMPLETION_LABELS=1 counts every one at registration, as
    // before). A write-back over any tracked label dword is counted on the [recorder] line (must
    // stay 0: it would mean a CPU store landed over a label recorded on the GPU).
    static void NoteWrittenBack(std::uint64_t address, std::size_t bytes);

    // Lock-free readers for the queue workers' packet loops and WAIT_REG_MEM polls (values of the
    // active recorder; a torn-down recorder never publishes):
    // when the open batch received its first label (nullopt: none pending), so the label's
    // submission can be bounded (APS5_LABEL_FLUSH_US) without taking the mutex to look;
    static std::optional<std::chrono::steady_clock::time_point> PendingLabelSince();
    // bumped by every note of a pending write into the open batch, so a poller learns that the
    // producer may have recorded the label it waits for;
    static std::uint64_t WriteGeneration();
    // bumped right AFTER every store of the pending-write snapshot (the generation above moves
    // before the store), so a reader that loads it before and after a set of in-place reads knows
    // the snapshot it consulted in between was the one in force for all of them;
    static std::uint64_t PublishGeneration();
    // labels waiting in completion actions (the CPU must reap their batch for them to land);
    static std::uint64_t PendingCompletionLabels();
    static std::uint64_t PendingCompletionStores();
    // write-back completions (OnComplete) of unfinished batches: a reaper retires them when every
    // worker sleeps, as for the labels above;
    static std::uint64_t PendingWriteBackCompletions();
    // dispatches and draws recorded since the last submit (the driver counts them: CountRecordedWork),
    // so a batch is submitted after a bounded amount of work (APS5_BATCH_CAP).
    static std::uint64_t RecordedWorkSinceSubmit();
    static void CountRecordedWork();

    // The recorder of the current device, for code that only has guest addresses (the flush hook)
    // and for helpers that must not recycle resources the recorded work still uses.
    static Recorder* Active();
    VkDevice Device() const { return context.device; }
    // Whether the calling thread runs inside a batch's completion action (finish()): a store made
    // there must not have a publish recorded for it (UnitShadow), see SyncThrough.
    static bool InCompletion();
    void Activate();
    // APS5_PROFILE_DRAW: syncs by source (0 device idle, 1 CPU access to pending writes, 2 CPU read
    // after a recorded store, 3 address-based dispatch, 4 other). Contract: the call announces the
    // source for the Sync/SyncThrough this thread makes NEXT, which consumes it (a sync without a
    // preceding CountSync counts as "other"); call it right before the sync and never without one,
    // or the announcement attributes an unrelated later wait. `site` names the call site for the
    // [recorder] "top sync sites" table (a return address, printed as a module offset like the
    // [guestmem] callers): a caller that syncs on behalf of others (VulkanDevice::WaitIdle) passes
    // its own return address, so the table names the driver site, not the wrapper; without it the
    // return address of the Sync/SyncThrough call itself is taken, so an unannounced sync still
    // names its real caller.
    static void CountSync(int source, const void* site = nullptr);
    // Names only the site for the sync or drain this thread makes next (its source stays as
    // announced, or as the drain counts it): for a wrapper (VulkanDevice::ReapRecorded) whose
    // FinishUpTo counts the drain itself, so a CountSync there would count it twice.
    static void AnnounceSyncSite(const void* site);
    // APS5_PROFILE_DRAW: the calling thread's fence and timeline waits so far, in milliseconds (0
    // when not profiling): a caller reads it around a span of its own work to learn how much of
    // that span waited for the GPU (a resource build's nested flush-hook waits, a draw's).
    static double ThreadWaitedMs();
    // The calling thread's flush-hook syncs (SyncThrough) that waited for a target batch whose
    // fence had not signaled when the wait began: a read whose bytes are compared around such a
    // sync observed the GPU's work; one that found the fence signaled already read the GPU's bytes
    // both times and observed nothing (Driver.cpp's dword evidence reads it before and after).
    static std::uint64_t ThreadHookWaits();
    // Cumulative counts for the [labels] line (APS5_PROFILE_DRAW): stores recorded (RecordStore),
    // the runs they formed (one barrier pair each), stores joined to a pending contiguous one,
    // stores that replaced pending bytes, WAW barriers inside runs, joins refused because the
    // joined store would overlap one the run already recorded, queued labels noted (of which
    // over a recorded entry of the same dword), lookups a queued label satisfied on its own
    // queue, flush-hook accesses that had queued labels recorded first, and hook accesses made
    // by a completion action whose queued-label record was skipped.
    struct StoreStatistics {
        std::uint64_t stores, runs, joined, replaced, wawBarriers, joinsRefused, queuedNoted, queuedOverRecorded, queuedHits, queuedHookRecords, queuedHookInCompletion;
        // DCC key stores queued, the runs that recorded them (at Submit, or before a writer of a
        // queued range), and the queued stores a duplicate range joined.
        std::uint64_t keyStores, keyStoreRuns, keyStoreRunsForWriter, keyStoresJoined;
        // Store runs recorded at Submit, and in place before a later writer or reader of a queued
        // store's bytes (FlushStores).
        std::uint64_t runsAtSubmit, runsForced;
    };
    static StoreStatistics StoreCounts();
    // APS5_PROFILE_GPU=1: GPU time of recorded work by key (a guest program address), from timestamp
    // queries around each timed range; the totals per key are reported every 10 s. Begin returns the
    // range index to pass to End, or NoTiming when timing is off or the batch's queries are used up.
    static constexpr std::uint32_t NoTiming = 0xffffffffu;
    static bool GpuTimingEnabled();
    static bool BatchStampsEnabled();
    std::uint32_t BeginGpuTiming(std::uint64_t key);
    // `bytes`: what the range moved (a fill's, a copy's), summed per key on the [gputime] line.
    void EndGpuTiming(std::uint32_t index, std::uint64_t bytes = 0);
    // The key of the whole-batch range (first to last command; reported as "batch" on the [gputime]
    // line, apart from the per-program totals).
    static constexpr std::uint64_t BatchTimingKey = 0x3;
    // The driver's own command classes: their [gputime] ranges take the reserved keys 0x10 + class
    // (printed by name, with counts and bytes, per 10 s and per present) and their barriers are
    // counted on the [barriers] line (CountBarriers, printed every 10 s under APS5_PROFILE_DRAW
    // or APS5_PROFILE_GPU). A class range covers the command with its own barriers (a dispatch's
    // barriers are classes of their own, its program range stays keyed by the program), so the
    // union of every range of a batch and the batch span differ by what no class times ('untimed').
    enum class CommandClass : std::uint8_t { DispatchLeading = 0, DispatchTrailing, IndirectArguments, LabelRun, Fill, FillClear, Copy, StagingIn, StagingOut, Draw, StorageUpload, StorageWriteBack, DccClear, DccKeyStore, PresentBlit, ShadowPublish, TemplateDataRefresh, Count };
    static constexpr std::uint64_t ClassKey(CommandClass which) { return 0x10 + static_cast<std::uint64_t>(which); }
    std::uint32_t BeginGpuTiming(CommandClass which) { return BeginGpuTiming(ClassKey(which)); }
    static void CountBarriers(CommandClass which, std::uint32_t count = 1);
    // A leading barrier a command left out because the previous trailing barrier covered its
    // accesses (see Commands), on the [barriers] line as 'merged'. Debug aid: APS5_FULL_BARRIERS=1
    // (or APS5_NO_BARRIER_ELISION=1) records every leading barrier, as before.
    static bool MergeBarriers();
    static void CountMerged(CommandClass which);
    static bool BarrierBatch();
    static bool ElideCovered(CommandClass which, const BarrierMask& wanted, VkAccessFlags covered);
    // Hazard tracker, counting mode (APS5_BARRIER_VALIDATE=1): every command tells the tracker
    // what it reads and writes (guest ranges through host imports, images) with its stage before
    // it is recorded; the tracker simulates barriers emitted only on a hazard against the accesses
    // since its last simulated barrier (RAW, WAW, WAR, an image written; a command whose ranges are
    // unknown, an address-based build or a BDA draw, is a hazard by itself) and counts, per class,
    // the leading barriers a hazard-driven recorder would have emitted and skipped, on the
    // [barriers] line; the real barriers are recorded as before. APS5_TRACE_BARRIERS=<n> prints
    // the first n skipped decisions with their ranges. Costs nothing when off.
    struct Access {
        std::span<const std::pair<std::uint64_t, std::uint64_t>> reads;
        std::span<const std::pair<std::uint64_t, std::uint64_t>> writes;
        // (image, written)
        std::span<const std::pair<VkImage, bool>> images;
        VkPipelineStageFlags stages;
        bool conservative = false;
    };
    static bool BarrierValidate();
    void NoteAccess(CommandClass which, const Access& access);
    // A range timed outside the recorder's batches (the presenter's blit, stamped into its own
    // pool and read after its fence): enters the class totals like a recorded one.
    static void AddGpuTiming(CommandClass which, double nanoseconds, std::uint64_t bytes);
    // Presentations, so the [gputime] class totals can be given per present.
    static void CountPresent();
    // APS5_PROFILE_GPU: prints the [gputime] line of the batches read so far as the window `label`
    // and starts the next window (ProfileWindows::Close; nothing when the timing is off).
    static void CloseGpuTimingWindow(const char* label);
    // Presentations so far (never reset): a frame clock for policies that count per frame, such as
    // StorageTexture's write-back hysteresis.
    static std::uint64_t Presents();

    // What the presenter learns about finished batches (Driver::Present's [present] line and the
    // frame record): finish() writes an entry per submitted batch into a ring of the last 128,
    // under GuestMemory::GpuMutex and the ring's own mutex; the readers below take only the ring
    // mutex, so the presenter reads them WITHOUT the GpuMutex. gpuStartNs/gpuEndNs are the
    // whole-batch stamps (0 unless BatchStampsEnabled); `reads` and `readGeneration` (the
    // write-watch generation collected over the noted in-place reads at submit) are filled with
    // APS5_FLIP_READ_CHECK=1 only.
    struct Completed {
        std::uint64_t serial = 0;
        double gpuStartNs = 0;
        double gpuEndNs = 0;
        // The batch's lane (1: the async compute lane, see AsyncLaneRing).
        int lane = 0;
        std::chrono::steady_clock::time_point submittedAt{};
        std::chrono::steady_clock::time_point fenceSeenAt{};
        std::uint64_t readGeneration = 0;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> reads;
    };
    // The entries with serial in (afterSerial, throughSerial], oldest first; `missing` counts the
    // serials of that range not in the ring (not finished yet, or overwritten by newer batches).
    // An entry is overwritten once the batch CompletedRingSize serials later finishes.
    static constexpr std::size_t CompletedRingSize = 512;
    std::vector<Completed> CompletedBatches(std::uint64_t afterSerial, std::uint64_t throughSerial, std::size_t& missing) const;
    // The newest submitted serial and its vkQueueSubmit time (ring mutex only).
    std::uint64_t NewestSubmitted(std::chrono::steady_clock::time_point* submittedAt = nullptr) const;
    // In-flight batches whose fence has not signaled (one status query each); under the mutex.
    std::size_t UnsignaledBatches() const;
    static bool FlipReadCheck();

private:
    struct Batch {
        VkCommandBuffer commands = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        std::vector<std::shared_ptr<void>> kept;
        std::size_t keptBytes = 0;
        std::unordered_set<const void*> keptOwners;
        std::vector<std::function<void()>> completions;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> writes;
        std::vector<std::uint64_t> writeNotes;
        std::vector<std::int16_t> writeValues;
        std::vector<std::int64_t> writeWords;
        // In-place reads (see NotePendingRead), dying with the batch: a finished batch's reads are done.
        struct Read {
            std::uint64_t begin;
            std::uint64_t end;
            ReadKind kind;
        };
        std::vector<Read> reads;
        struct ReadListNote {
            std::shared_ptr<const ReadList> ranges;
            std::size_t position;
            ReadKind kind;
        };
        std::vector<ReadListNote> readLists;
        // Submission number (1-based): identifies a batch after its allocation may have been reused.
        std::uint64_t serial = 0;
        // OpenSerial() when the batch was opened: its serial is at least this (see CompletedThrough).
        std::uint64_t openedAt = 0;
        // Its lane (see AsyncLaneRing), and the other lane's serial it waits for on the GPU (0: none).
        int lane = 0;
        std::uint64_t waitOther = 0;
        bool handedOut = false;
        std::uint64_t edgeOwed = 0;
        std::uint64_t traceId = 0;
        bool submitted = false;
        // The GpuMutex queue tag of the thread that opened the batch, and when it was submitted
        // (the [syncwait] line reports what a wait's target and the batches ahead of it were).
        std::uint32_t queue = 0xffffffffu;
        std::chrono::steady_clock::time_point submittedAt{};
        VkQueryPool queries = VK_NULL_HANDLE;
        VkQueryPool samples = VK_NULL_HANDLE;
        std::shared_ptr<void> samplePool;
        std::vector<VkQueryPool> endedSamples;
        bool sampleActive = false;
        bool samplesDrawn = false;
        VkQueryPool segments = VK_NULL_HANDLE;
        std::shared_ptr<void> segmentPool;
        std::uint32_t segmentNext = 0;
        std::uint32_t segmentSlot = 0;
        bool segmentActive = false;
        std::uint32_t queuedDumps = 0;
        std::vector<std::uint64_t> timedKeys;
        std::vector<std::uint64_t> timedBytes;
        // The whole-batch timed range (BatchTimingKey) and its stamps once read (see Completed).
        std::uint32_t batchTiming = NoTiming;
        double gpuStartNs = 0;
        double gpuEndNs = 0;
        std::uint64_t readGeneration = 0;
        // Dword addresses this batch noted in the label table (removed when it finishes).
        std::vector<std::uint64_t> labelDwords;
        std::vector<std::multimap<std::uint64_t, std::uint64_t>::iterator> wideLabels;
        // Labels stored by this batch's completion actions (see AfterCompletions); subtracted from
        // the lock-free pending count when the batch finishes, whether or not its completions ran.
        std::uint32_t completionLabelCount = 0;
        std::uint32_t completionStoreCount = 0;
        // Write-back completions (OnComplete), likewise.
        std::uint32_t writeBackCompletionCount = 0;
        // The ranges of the completion labels also stored on the GPU, and whether each entered the
        // pending count (NoteWrittenBack counts one the first time a write-back overlaps it).
        struct CompletionLabel {
            std::uint64_t begin;
            std::uint64_t end;
            bool counted;
        };
        std::vector<CompletionLabel> completionLabelRanges;
        // The store run in progress (RecordStore): whether its leading barrier was recorded and
        // the trailing one is still owed, the store not yet recorded (joined by contiguous ones),
        // and the [buffer, offset, end) of the stores already recorded (the WAW check).
        struct StoreRun {
            bool open = false;
            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceSize offset = 0;
            std::vector<std::byte> bytes;
            std::vector<std::tuple<VkBuffer, VkDeviceSize, VkDeviceSize>> recorded;
            // The run's [gputime] range (leading barrier to trailing barrier) and its stored bytes.
            std::uint32_t timing = NoTiming;
            std::uint64_t storedBytes = 0;
            // The stores queued for the batch's run (per-batch runs; see RecordStore), in order.
            struct Queued {
                VkBuffer buffer;
                VkDeviceSize offset;
                std::vector<std::byte> bytes;
                std::uint64_t address;
                VkDeviceAddress dumpTarget = 0;
                std::uint32_t dumpSegments = 0;
                std::uint64_t End() const;
            };
            std::vector<Queued> queued;
        } run;
        // See Commands(): the accesses the last recorded command's trailing barrier covers.
        VkAccessFlags coveredAccess = 0;
        // See DeferDispatchBarrier: the guest queue key of the dispatch whose trailing barrier is
        // still owed (0: none).
        std::uint32_t deferredDispatchQueue = 0;
        // The resources objects of the dispatches of the open run (see OverlapCommands).
        std::vector<const void*> deferredRun;
        // See AfterRun.
        std::vector<std::function<void(Recorder&)>> afterRun;
        // See NoteRunAccess: {begin, end, flags, program} of the open run's dispatches, and the copied
        // regions with atomics among them (RunAtomicConflict).
        std::vector<std::array<std::uint64_t, 4>> runAccess;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> runCopiedAtomic;
        // Command buffers recorded before `commands`, in submission order (SplitForRun): ended, but
        // for an open prelude, which sealPrelude ends.
        std::vector<VkCommandBuffer> chunks;
        // See SplitForRun: `armed` from a split until the run closes; `commands` once a copy-in used
        // it (also in `chunks`); the pristine copies it owes at its end.
        struct Prelude {
            bool armed = false;
            VkCommandBuffer commands = VK_NULL_HANDLE;
            struct Pristine {
                VkBuffer shadow;
                VkBuffer pristine;
                VkDeviceSize bytes;
            };
            std::vector<Pristine> pristine;
        } prelude;
        // See AfterRunMerging: while the run's copy-backs record, the guest ranges they wrote since
        // the last barrier, and whether any wrote.
        bool afterRunMerging = false;
        bool afterRunWrote = false;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> afterRunWritten;
        std::vector<StagedCopyBack> copyBacks;
        bool landingCopyBacks = false;
        // The hazard tracker's accesses since its last simulated barrier (see NoteAccess).
        struct Tracker {
            struct Range {
                std::uint64_t begin;
                std::uint64_t end;
                VkPipelineStageFlags stages;
            };
            std::vector<Range> reads;
            std::vector<Range> writes;
            struct Image {
                VkImage image;
                bool written;
                VkPipelineStageFlags stages;
            };
            std::vector<Image> images;
        } tracker;
        struct RenderPass {
            bool open = false;
            bool fenced = false;
            std::uint64_t key = 0;
            std::uint32_t timing = NoTiming;
            PassBinding bound;
            std::function<void(VkCommandBuffer)> afterPass;
        } renderPass;
        PassHazards passHazards;
        // A pass ended in this batch: Submit records the host-read barrier its draws left out.
        bool hostReadOwed = false;
        // Queued DCC key stores (see QueueKeyStore).
        struct KeyStore {
            VkBuffer buffer;
            VkDeviceSize first;
            VkDeviceSize last;
            std::shared_ptr<void> seed;
            std::uint64_t begin;
            std::uint64_t end;
        };
        std::vector<KeyStore> keyStores;
        std::vector<std::uint64_t> drawTraceTokens;
        std::unordered_set<std::uint64_t> drawTraceTokenSet;
    };
    struct LabelEntry {
        std::uint32_t value;
        std::uint32_t queue;
        std::uint64_t stamp;
        // Null for a queued label (NoteQueuedLabel): not recorded yet, so no batch removes it.
        const Batch* batch;
        // Write-tracker generation at the close of the entry's record group (CloseLabelGroup);
        // 0 while the group is open. A recorded non-label GPU write over the dword noted after the
        // entry sets `overwritten`: memory will not end with `value`. Both serve the late rule only.
        std::uint64_t generation = 0;
        bool overwritten = false;
        // The value lands in memory only when the batch's completion actions run (LabelRefusal::BehindCompletion).
        bool behindCompletion = false;
    };
    void readGpuTiming(Batch& batch);
    std::string runningRanges(const Batch& batch);
    std::string laneState(const Batch& batch) const;
    void beginSamples(Batch& batch);
    void readSamples(Batch& batch);
    bool gpuSampleCounter();
    void endSamples(Batch& batch);
    void foldSamples(Batch& batch, VkDeviceAddress target);
    bool segmentMode() const;
    bool segmentSlotReady(const Batch& batch) const;
    void takeSegmentPool(Batch& batch);
    void beginSegment(Batch& batch);
    void endSegment(Batch& batch);
    void copySegments(VkCommandBuffer commands, std::uint32_t count);
    void retireSegments(std::uint32_t count);
    void recordQueuedDumps(VkCommandBuffer commands, std::span<const Batch::StoreRun::Queued> writes);
    void dispatchDumps(VkCommandBuffer commands, std::uint32_t firstDump, std::uint32_t dumps, std::uint32_t firstSegment, std::uint32_t lastSegment);
    void foldSegments();
    void foldQueuedDumps(VkCommandBuffer commands, std::span<const Batch::StoreRun::Queued> writes, std::size_t first, std::size_t end, std::uint32_t& dumpIndex, std::uint32_t& consumed);
    struct SampleSegment {
        std::shared_ptr<void> pool;
        VkQueryPool handle;
        std::uint32_t slot = 0;
    };
    std::vector<SampleSegment> pendingSamples;
    bool countingSamples = false;
    int meshArgumentState = 0;
    VkPipelineLayout meshArgumentLayout = VK_NULL_HANDLE;
    VkPipeline meshArgumentPipeline = VK_NULL_HANDLE;
    int stagingDiffState = 0;
    VkPipelineLayout stagingDiffLayout = VK_NULL_HANDLE;
    VkPipeline stagingDiffPipeline = VK_NULL_HANDLE;
    std::unique_ptr<Buffer> stagingDiffCounter;
    std::uint64_t stagingDiffStored = 0;
    std::uint32_t stagingDiffSeen = 0;
    std::uint64_t claimTokens = 0;
    std::array<std::uint64_t, 2> keptClaims{};
    int sampleCounterState = 0;
    std::unique_ptr<Buffer> sampleCounter;
    VkPipelineLayout sampleLayout = VK_NULL_HANDLE;
    VkPipeline samplePipeline = VK_NULL_HANDLE;
    std::shared_ptr<void> samplePools;
    VkPipelineLayout dumpLayout = VK_NULL_HANDLE;
    VkPipeline dumpPipeline = VK_NULL_HANDLE;
    std::shared_ptr<void> segmentPools;
    int dispatchArgumentState = 0;
    VkPipelineLayout dispatchArgumentLayout = VK_NULL_HANDLE;
    VkPipeline dispatchArgumentPipeline = VK_NULL_HANDLE;
    // BeginGpuTiming on the open batch without Commands() (RecordStore times its own run, which
    // Commands() would close).
    std::uint32_t beginTiming(std::uint64_t key);
    // Vulkan entry points resolved once (constructor): the loader's vkGetDeviceProcAddr is a name
    // lookup per call, paid by every reap, store and submit otherwise. APS5_NO_PROC_TABLE=1 leaves
    // them null and resolves per call as before; vkWaitSemaphoresKHR stays a lazy lookup (timeline
    // semaphores are optional).
    PFN_vkGetFenceStatus getFenceStatus = nullptr;
    PFN_vkResetFences resetFences = nullptr;
    PFN_vkWaitForFences waitForFences = nullptr;
    PFN_vkCmdUpdateBuffer cmdUpdateBuffer = nullptr;
    PFN_vkBeginCommandBuffer beginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer endCommandBuffer = nullptr;
    PFN_vkQueueSubmit queueSubmit = nullptr;
    PFN_vkCmdPipelineBarrier cmdPipelineBarrier = nullptr;
    PFN_vkCmdBeginQuery cmdBeginQuery = nullptr;
    PFN_vkCmdEndQuery cmdEndQuery = nullptr;
    PFN_vkCmdResetQueryPool cmdResetQueryPool = nullptr;
    PFN_vkCmdCopyQueryPoolResults cmdCopyQueryPoolResults = nullptr;
    PFN_vkCmdBindPipeline cmdBindPipeline = nullptr;
    PFN_vkCmdPushConstants cmdPushConstants = nullptr;
    PFN_vkCmdDispatch cmdDispatch = nullptr;
    template<typename TFunction>
    TFunction function(TFunction resolved, const char* name) const {
        return resolved != nullptr ? resolved : context.Function<TFunction>(name);
    }
    VkResult fenceStatus(VkFence fence) const { return function(getFenceStatus, "vkGetFenceStatus")(context.device, fence); }
    void recordBarrier(VkCommandBuffer commands, VkPipelineStageFlags sourceStage, VkPipelineStageFlags destinationStage, VkAccessFlags sourceAccess, VkAccessFlags destinationAccess) const;
    // Opens a batch when none is open, without closing a store run (Commands() does both).
    void ensureOpen();
    // Records a deferred dispatch trailing barrier (see DeferDispatchBarrier), if any.
    // `where`: the caller that closes the run (APS5_PROFILE_DRAW: [run-close] counts by call site).
    void flushDeferredDispatch(std::size_t site, const std::source_location& where = std::source_location::current());
    void flushCopyBacks(const std::source_location& where = std::source_location::current());
    void landCopyBacks(std::vector<StagedCopyBack> landing, VkAccessFlags* coveredAccess);
    void dropStaleHoldKept();
    // Records the run's pending store (vkCmdUpdateBuffer), if any.
    void flushPendingStore();
    // Records the pending store and the run's trailing barrier; the next store starts a new run.
    // Per-batch runs: records the queued stores with their barriers (`atSubmit`: the batch-end
    // form, toward the host only); returns whether the batch's host-read barrier was included.
    bool closeStoreRun(bool atSubmit = false);
    // Ends the render pass a draw left open (vkCmdEndRenderPass, the pass's trailing barrier).
    void endOpenRenderPass(bool barrier = true);
    // Records the queued key stores as one run (`forWriter`: before a command writing, reading or
    // labelling over one, not at Submit).
    void recordKeyStores(bool forWriter);

    // The unlocked wait of SyncThrough(waitUnlocked): the target batch (submitting the open one when
    // it is the target), the timeline wait with the mutex released, then the completions up to it.
    // Returns false when the locked path must run instead (no timeline, nested acquisition, off).
    bool syncThroughUnlocked(std::uint64_t address, std::uint64_t end, int source, const void* site);
    // `source` is the CountSync source the wait is attributed to.
    void finish(std::unique_ptr<Batch> batch, bool wait, int source, bool releaseNow = false);
    void discard(std::unique_ptr<Batch> batch) noexcept;
    void removeLabels(Batch& batch);
    void release(Batch& batch) noexcept;
    static bool overlaps(const Batch& batch, std::uint64_t address, std::uint64_t end);
    static bool writesOver(const Batch& batch, std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, std::uint64_t leaseBegin, std::uint64_t leaseEnd, bool leasesOnly);
    static std::optional<ReadKind> readOverlap(const Batch& batch, std::uint64_t address, std::uint64_t end, std::optional<ReadKind> only = std::nullopt);
    static std::vector<std::pair<std::uint64_t, std::uint64_t>> notedReads(const Batch& batch);
    bool signaled(const Batch& batch) const;
    // Rebuilds the lock-free snapshot of pending writes from open, inFlight and finishing.
    void publishPendingWrites(std::span<const std::pair<std::uint64_t, std::uint64_t>> additions = {}) const;
    // Appends one range to the open batch; returns whether the snapshot must be rebuilt for it.
    // `ownLabel`: the range is a label's own store (NoteLabel, AfterCompletions), which does not
    // overwrite the table entries it covers; any other range flags them (table mutex, briefly).
    bool noteWrite(std::uint64_t address, std::size_t bytes, bool ownLabel = false, int value = -1, std::int64_t word = -1);
    // Appends one range to `batch` (open or in flight) and publishes the snapshot if needed.
    void noteWriteOn(Batch& batch, std::uint64_t address, std::size_t bytes, bool ownLabel = false);
    void noteLabelOn(Batch& batch, std::uint64_t address, std::span<const std::byte> bytes, std::uint64_t stamp, std::uint32_t queue, bool behindCompletion = false);
    // Flags the recorded entries of `batch` over [begin, end) as stored by a completion action.
    void markBehindCompletion(const Batch& batch, std::uint64_t begin, std::uint64_t end);
    // Flags the recorded entries of the dwords overlapping [address, end) as overwritten.
    void markOverwritten(std::uint64_t address, std::uint64_t end);
    // Whether a write-back noted after `sequence` overlapped [begin, end); true when the ring no
    // longer reaches back to `sequence` (conservative: the store runs as before).
    bool writtenBackSince(std::uint64_t sequence, std::uint64_t begin, std::uint64_t end);
    AgcDriver::Mutex writtenBackMutex;
    std::deque<std::array<std::uint64_t, 3>> writtenBack;
    std::uint64_t writtenBackSequence = 0;
    // PendingLabel without the table mutex (the caller holds it, or the GPU mutex).
    std::optional<LabelHit> lookupLabel(std::uint64_t address, std::size_t bytes, std::uint64_t afterStamp, LabelRefusal* refusal) const;
    // Whether the in-flight batch with that serial has not signaled its fence (false when it is
    // not in flight any more): what makes a wait for it a real GPU wait (ThreadHookWaits).
    bool unsignaled(std::uint64_t serial) const;

    Context context;
    VkSemaphore timeline = VK_NULL_HANDLE;
    VkSemaphore submitHold = VK_NULL_HANDLE;
    std::uint64_t submitHoldValue = 0;
    struct ProgressWatcher;
    std::unique_ptr<ProgressWatcher> progressWatcher;
    // Identity for a thread that released the mutex around a wait (syncThroughUnlocked): the
    // recorder may have been torn down meanwhile, so it is looked up by this id, not by pointer.
    std::uint64_t id = 0;
    // Every access holds the table mutex (Recorder.cpp): the recorded entries are mutated under
    // GuestMemory::GpuMutex as well, the queued ones (NoteQueuedLabel) under the table mutex alone.
    // Ordered, so a range (a noted write, PendingLabelIn) finds its dwords by lower_bound.
    std::map<std::uint64_t, LabelEntry> labels;
    // The queued entries (batch always null), by dword; a lookup on the noting queue's thread
    // prefers them (its newest store in program order), every other lookup sees `labels` alone.
    std::map<std::uint64_t, LabelEntry> queuedLabels;
    std::multimap<std::uint64_t, std::uint64_t> wideLabels;
    std::uint64_t wideLabelBytes = 0;
    bool wideLabelInLocked(std::uint64_t address, std::size_t bytes) const;
    // labels.size(), readable without the table mutex: a noted write skips the mutex while the
    // table is empty (most of the time between label groups).
    std::atomic<std::size_t> recordedLabels{0};
    // The open batch of each lane, and `open`: the calling thread's lane's slot (the thread's lane,
    // see LaneScope, while the async lane is active; else lane 0), used like the one open batch.
    std::array<std::unique_ptr<Batch>, 2> lanes;
    int currentLane() const;
    struct OpenSlot {
        Recorder* owner;
        std::unique_ptr<Batch>& slot() const { return owner->lanes[static_cast<std::size_t>(owner->currentLane())]; }
        Batch* get() const { return slot().get(); }
        Batch* operator->() const { return get(); }
        Batch& operator*() const { return *get(); }
        explicit operator bool() const { return get() != nullptr; }
        bool operator==(std::nullptr_t) const { return get() == nullptr; }
        bool operator!=(std::nullptr_t) const { return get() != nullptr; }
    };
    OpenSlot open{this};
    template<typename TFunction>
    bool anyOpen(TFunction&& function) const {
        for (const auto& batch : lanes) {
            if (batch != nullptr && function(*batch)) return true;
        }
        return false;
    }
    template<typename TFunction>
    void forEachOpen(TFunction&& function) const {
        for (const auto& batch : lanes) {
            if (batch != nullptr) function(*batch);
        }
    }
    VkSemaphore asyncTimeline = VK_NULL_HANDLE;
    // The newest serial submitted to each lane.
    std::array<std::uint64_t, 2> laneSubmitted{};
    // The other lane's serial the next batch of each lane must wait for (LaneSwitch).
    std::array<std::uint64_t, 2> laneOwed{};
    void switchEdge(int from, int to, bool retroactive = false);
    void addEdge(int lane, std::uint64_t serial, bool retroactive = false);
    void takeOwedEdge();
    // Submits `lane`'s open batch (from any thread's lane).
    void submitLane(int lane);
    // Before a blocking CPU wait for `awaited` (in flight, fence unsignaled): submits the other
    // lane's open batch. The two rings run side by side on the hardware, so the awaited work may
    // wait on the GPU for (spin on memory written by) the other ring's later work; left open, that
    // work reaches the GPU only through a submit by this thread, which holds the GPU mutex every
    // other driver thread queues on (the #675 lane-1 freeze: FinishWritersByLane -> finish on a
    // lane-1 batch, lane 0 open). Async lane only (APS5_NO_LANE_OPEN_WAIT=1: as before).
    void submitOtherLaneBeforeWait(const Batch& awaited);
    void submitOtherLaneBeforeWait(int lane, std::uint64_t serial);
    // The edges this thread's consumed labels owe (NoteConsumedLabel), applied to the open batch.
    void applyConsumedLabels();
    // The newest in-flight batch of `lane`, or null.
    Batch* newestInFlight(int lane) const;
    // Finishes, in serial order, the in-flight batches of `lane` with serial <= `target` (first the
    // other lane's batches each of them waits for), waiting for their fences when `wait`.
    void finishLaneThrough(int lane, std::uint64_t target, bool wait, int source);
    // The newest serial of `lane` <= `serial` not yet retired (0: none). Callable without the GPU
    // mutex (WaitSerial waits unlocked): it reads `laneLog` under its own mutex.
    std::uint64_t laneTargetAtOrBefore(int lane, std::uint64_t serial) const;
    // (serial, lane) of every submitted batch not yet below the retired serial (async lane only).
    mutable std::mutex laneLogMutex;
    std::deque<std::pair<std::uint64_t, int>> laneLog;
    std::vector<std::shared_ptr<void>> holdKept;
    std::uint64_t holdKeptSerial = 0;
    std::deque<std::unique_ptr<Batch>> inFlight;
    // Batches popped from inFlight whose completions have not run yet: their writes stay in the
    // snapshot (a rebuild from inside a completion must not drop them) until finish returns.
    std::vector<const Batch*> finishing;
    mutable std::shared_ptr<const WriteRanges> published;
    mutable ::AgcDriver::Graphics::PendingWriteRanges pendingWriteRanges;
    std::uint64_t submissions = 0;
    std::atomic<std::uint64_t> submittedSerial{0};
    std::atomic<std::uint64_t> retiredSerial{0};
    std::size_t inFlightKeptBytes = 0;
    std::uint64_t writeNoteCount = 0;
    std::shared_ptr<Buffer> drawUpload;
    VkDeviceSize drawUploadUsed = 0;
    // Command buffers and fences of completed batches, reused by later ones (hundreds of batches per
    // frame would otherwise allocate and free their objects each time).
    std::array<std::vector<std::pair<VkCommandBuffer, VkFence>>, 2> spare;
    VkCommandPool poolOf(int lane) const { return lane == 1 && context.asyncPool != VK_NULL_HANDLE ? context.asyncPool : context.pool; }
    // Extra command buffers of completed batches (SplitForRun, preludes), reused likewise.
    std::array<std::vector<VkCommandBuffer>, 2> spareChunks;
    VkCommandBuffer beginChunk();
    void sealPrelude();
    std::vector<VkQueryPool> sparePools;
    mutable AgcDriver::Mutex completedMutex;
    std::array<Completed, CompletedRingSize> completed;
    std::uint64_t newestSubmitted = 0;
    std::chrono::steady_clock::time_point newestSubmittedAt{};
    using DrawSnapshotKey = std::tuple<std::uint64_t, SnapshotUse, std::size_t>;
    struct DrawSnapshot {
        std::uint64_t generation;
        std::uint64_t registryGeneration;
        std::list<DrawSnapshotKey>::iterator recent;
        std::shared_ptr<Buffer> buffer;
        std::uint32_t derived;
    };
    struct DrawSnapshotPool {
        std::list<DrawSnapshotKey> recency;
        std::size_t bytes = 0;
    };
    std::map<DrawSnapshotKey, DrawSnapshot> drawSnapshots;
    struct UnwrittenSnapshot {
        std::size_t bytes;
        std::shared_ptr<Buffer> buffer;
        VkDeviceSize offset = 0;
    };
    std::unordered_map<std::uint64_t, UnwrittenSnapshot> unwrittenSnapshots;
    using OwnedSnapshotKey = std::tuple<std::uint64_t, std::size_t, SnapshotUse>;
    struct OwnedSnapshot {
        std::vector<std::uint64_t> words;
        std::uint64_t since = 0;
        std::uint64_t registryGeneration = 0;
        std::uint64_t forgetSerial = 0;
        std::shared_ptr<Buffer> buffer;
        std::list<OwnedSnapshotKey>::iterator recent;
        std::uint8_t backoff = 0;
        std::uint16_t skip = 0;
        std::uint32_t derived = 0;
    };
    std::map<OwnedSnapshotKey, OwnedSnapshot> ownedSnapshots;
    std::list<OwnedSnapshotKey> ownedSnapshotRecency;
    std::size_t ownedSnapshotBytes = 0;
    OwnedSnapshot& ownedSnapshotEntry(const OwnedSnapshotKey& key);
    void dropOwnedSnapshotBuffer(OwnedSnapshot& entry);
    std::array<std::uint64_t, 3> unwrittenStamp{};
    std::size_t unwrittenBytes = 0;
    void retireUnwrittenSnapshots(const std::array<std::uint64_t, 3>& stamp);
    std::array<DrawSnapshotPool, 2> drawSnapshotPools;
    void eraseDrawSnapshot(std::map<DrawSnapshotKey, DrawSnapshot>::iterator entry);
    struct IndexRange {
        std::uint64_t generation;
        std::uint64_t registryGeneration;
        std::list<DrawSnapshotKey>::iterator recent;
        std::optional<std::uint32_t> highest;
    };
    std::map<DrawSnapshotKey, IndexRange> indexRanges;
    std::list<DrawSnapshotKey> indexRangeRecency;
    bool refreshDrawSnapshot(DrawSnapshot& entry, std::uint64_t address, std::size_t bytes);
    std::shared_ptr<Buffer> containingDrawSnapshot(std::uint64_t address, std::size_t bytes, VkDeviceSize* offset);
};

}

#endif
