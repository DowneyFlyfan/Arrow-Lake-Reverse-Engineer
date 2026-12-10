#ifndef __CPU_O3_ARROW_LAKE_FRONTEND_HH__
#define __CPU_O3_ARROW_LAKE_FRONTEND_HH__

#include <array>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "base/statistics.hh"
#include "base/types.hh"
#include "cpu/static_inst.hh"
#include "params/ArrowLakeFrontend.hh"
#include "sim/sim_object.hh"

namespace gem5
{

namespace o3
{

/**
 * Hardware-calibrated instruction frontend model for Intel Arrow Lake:
 *  - Lion Cove (P-core): 64 KiB 16-way GF(2)-hashed L1I, 256-entry 8-way
 *    LRU-BIP L1 iTLB, 2048-entry STLB, 64x12 DSB (32 uops/64B window,
 *    2048 total uops, LRU-BIP eviction, 4 taken/cyc L0 stream), 160-uop LSD,
 *    8-wide DSB/MITE, 6-ALU, 3-branch, LCP/DSB2MITE penalties, macro-fusion.
 *  - Skymont (E-core): 64 KiB 8-way direct L1I + way-predictor, 128-entry FA
 *    L1 iTLB, 640-entry STLB, no DSB/LSD, 8-wide MITE (30B/cyc, 5.04 1B/cyc),
 *    4.1 ALU/cyc, 3-branch, LRU-BIP L1 BTB, backward loop-redirect bubble.
 */
class ArrowLakeFrontend : public SimObject
{
  public:
    explicit ArrowLakeFrontend(const ArrowLakeFrontendParams &p);

    bool hasPendingStall(ThreadID tid) const;
    bool consumeFetchStall(ThreadID tid);
    void squashThread(ThreadID tid);

    void beginFetchCycle(ThreadID tid);
    void recordFetchLine(ThreadID tid, Addr line_pc, const uint8_t *data,
                         unsigned size);
    void onFetchInst(ThreadID tid, Addr pc, unsigned inst_bytes,
                     const StaticInstPtr &inst, bool predicted_taken,
                     Addr target_pc);
    bool tryDsbStreamTarget(ThreadID tid, Addr target_pc, uint8_t *fetch_buf,
                            unsigned fetch_buf_size, Addr &fetch_buf_pc,
                            bool &fetch_buf_valid);
    bool trySeqLineContinue(ThreadID tid, Addr next_line_pc,
                            uint8_t *fetch_buf, unsigned fetch_buf_size,
                            Addr &fetch_buf_pc, bool &fetch_buf_valid);
    bool isZeroIdiomPC(ThreadID tid, Addr pc) const;
    bool cycleBudgetExhausted(ThreadID tid) const;
    void endFetchCycle(ThreadID tid);

  private:
    struct CacheWay
    {
        bool valid = false;
        Addr tag = 0;
        uint64_t lru = 0;
    };

    struct DsbWindowEntry
    {
        bool valid = false;
        Addr tag = 0;  // win_pc >> 6
        unsigned uops = 0;
        uint64_t lru = 0;
    };

    struct ThreadFeState
    {
        uint64_t pendingStallCycles = 0ULL;
        uint64_t stallFracAccum = 0ULL;

        Addr lastLinePc = 0ULL;
        bool hasLastLine = false;
        bool lastL1iHit = true;
        Addr lastMissL1iIdx = 0ULL;
        bool hasLastMissL1i = false;

        Addr lastPage = 0ULL;
        bool hasLastPage = false;
        bool lastItlbHit = true;
        unsigned consecutiveItlbHits = 4U;

        // Recent 64B fetch-line bytes for cross-line byte lookup
        std::array<Addr, 2> recentLinePC{0ULL, 0ULL};
        std::array<bool, 2> recentLineValid{false, false};
        std::array<std::array<uint8_t, 64>, 2> recentLineBytes{};
        unsigned recentLineNextSlot = 0U;

        // DSB / MITE / LSD / Fusion / LCP state
        bool inDsb = false;
        bool prevWasFuseableAlu = false;
        Addr prevAluEndPc = 0ULL;
        bool prevInstWasLcp = false;
        unsigned lcpFracAccum = 0U;

        Addr loopBackPc = 0ULL;
        Addr loopTargetPc = 0ULL;
        unsigned loopRepeatCount = 0U;
        unsigned currLoopUops = 0U;
        bool loopHasInternalTaken = false;
        bool lsdLocked = false;

        Addr currentWindowPc = 0ULL;
        unsigned currentWindowOps = 0U;

        // Fractional resource accumulators (carried across saturated cycles)
        unsigned aluFracAccum = 0U;
        unsigned oneBFracAccum = 0U;
        unsigned cycleAluLimit = 0U;
        unsigned cycle1BLimit = 0U;

        // Per-basic-block & per-cycle accumulators
        uint64_t blockDecodeCycles = 0ULL;
        unsigned cycleUops = 0U;
        unsigned cycleBytes = 0U;
        unsigned cycleAluOps = 0U;
        unsigned cycleBranchOps = 0U;
        unsigned cycleCondBranchOps = 0U;
        unsigned cycle1BOps = 0U;
        unsigned cycleMacroOps = 0U;
        unsigned cycleTakenBranches = 0U;
        bool cycleAnyDsbOrLsd = false;
        bool cycleHasBaclear = false;
        bool cycleLoopBackBubble = false;
        bool lastServedByDsb = false;
        bool lastServedByLsd = false;
        bool lastTakenWasCond = false;
        unsigned lastBtbTier = 3U;

        uint64_t cycleL1iStallNum = 0ULL;
        uint64_t cycleItlbStallNum = 0ULL;
        uint64_t cycleBtbStallNum = 0ULL;
        uint64_t cyclePredecStallNum = 0ULL;
        uint64_t cycleDsb2MiteStallNum = 0ULL;
        uint64_t cycleExtraWholeStalls = 0ULL;
    };

    // Configuration parameters
    const unsigned numThreads;
    const unsigned l1iSets;
    const unsigned l1iWays;
    const unsigned l1iLineBytes;
    const unsigned l1iHashBits;
    const unsigned l1iMissLatNum;
    const unsigned l1iConflictMissLatNum;
    const unsigned l1iWayPredEntries;
    const unsigned l1iWayPredMissNum;
    const bool btbOverlapsL1iMiss;

    const unsigned itlbSets;
    const unsigned itlbWays;
    const unsigned itlbBipMruPct;
    const unsigned stlbSets;
    const unsigned stlbWays;
    const unsigned stlbHitLat;
    const unsigned walkLat;

    const bool hasDsb;
    const unsigned dsbSets;
    const unsigned dsbWays;
    const unsigned dsbWindowBytes;
    const unsigned dsbMaxUopsPerWindow;
    const unsigned dsbMaxTotalUops;
    const unsigned dsb2MitePenalty;
    const unsigned dsbBipMruPct;
    const unsigned dsbMaxTakenPerCycle;

    const bool hasLsd;
    const unsigned lsdMaxUops;

    const unsigned miteWidth;
    const unsigned dsbWidth;
    const unsigned aluWidthNum;
    const unsigned branchWidth;
    const unsigned miteFetchBytes;
    const unsigned mite1BWidthNum;
    const unsigned lcpPenaltyNum;
    const bool lcpBackToBackOnly;
    const unsigned lcpStatMult;

    const bool macroFusion;
    const bool macroFusionCountsOneUop;
    const bool microFusion;

    const unsigned takenL0LatNum;
    const unsigned takenL1LatNum;
    const unsigned takenL2LatNum;
    const unsigned takenLoopBackLatNum;
    const unsigned baClearLat;

    const unsigned btbL0Entries;
    const unsigned btbL1Sets;
    const unsigned btbL1Ways;
    const unsigned btbL1SetShift;
    const unsigned btbL1BipMruPct;
    const unsigned btbL2Sets;
    const unsigned btbL2Ways;
    const unsigned btbL2SetShift;

    // Shadow tables
    uint64_t accessClock = 10ULL;
    uint64_t dummyBipCtr = 0ULL;
    uint64_t itlbBipCtr = 0ULL;
    uint64_t btbL1BipCtr = 0ULL;
    uint64_t dsbBipCtr = 0ULL;
    std::vector<std::vector<CacheWay>> l1iTable;
    std::vector<CacheWay> l1iWayPredTable;
    std::vector<std::vector<CacheWay>> itlbTable;
    std::vector<std::vector<CacheWay>> stlbTable;
    std::vector<std::vector<DsbWindowEntry>> dsbTable;
    std::vector<CacheWay> btbL0Table;
    std::vector<std::vector<CacheWay>> btbL1Table;
    std::vector<std::vector<CacheWay>> btbL2Table;
    unsigned totalDsbUopsResident = 0U;
    std::unordered_set<Addr> dsbPoisonedWindows;
    std::unordered_map<Addr, std::array<uint8_t, 64>> knownLineBytes;

    std::vector<ThreadFeState> tstate;

    bool accessSetAssocBip(std::vector<std::vector<CacheWay>> &tbl,
                           unsigned sets, unsigned ways,
                           unsigned bip_mru_pct, uint64_t &bip_ctr, Addr idx,
                           Addr tag);
    bool accessFullyAssoc(std::vector<CacheWay> &tbl, unsigned entries,
                          Addr tag);
    bool lookupOnlySetAssoc(std::vector<std::vector<CacheWay>> &tbl,
                            unsigned sets, unsigned ways, Addr idx, Addr tag);
    bool isL1iLineResident(Addr line_pc) const;
    unsigned lookupAndUpdateBtbTier(Addr pc);
    void poisonDsbWindow(Addr win_pc);
    bool lookupDsbWindow(Addr win_pc, unsigned ops_in_win);
    void insertDsbWindow(Addr win_pc, unsigned ops_in_win);
    void readInstBytes(ThreadID tid, Addr pc, uint8_t &b0, uint8_t &b1) const;
    void resetCycleState(ThreadFeState &st);

    struct FeStats : public statistics::Group
    {
        FeStats(statistics::Group *parent);
        statistics::Scalar l1iAccesses;
        statistics::Scalar l1iMisses;
        statistics::Scalar itlbAccesses;
        statistics::Scalar itlbStlbHits;
        statistics::Scalar itlbWalks;
        statistics::Scalar dsbUops;
        statistics::Scalar miteUops;
        statistics::Scalar lsdUops;
        statistics::Scalar dsb2MiteSwitches;
        statistics::Scalar dsb2MitePenCycles;
        statistics::Scalar decodeLcp;
        statistics::Scalar uopsIssued;
        statistics::Scalar baclearCount;
        statistics::Scalar injectedStallCycles;
    } feStats;
};

} // namespace o3
} // namespace gem5

#endif // __CPU_O3_ARROW_LAKE_FRONTEND_HH__
