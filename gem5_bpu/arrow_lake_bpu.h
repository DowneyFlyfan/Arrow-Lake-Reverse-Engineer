/*
 * Arrow Lake Branch Prediction Unit (BPU) model for gem5.
 * Models both Lion Cove (Performance core / P-core) and
 * Skymont (Efficient core / E-core) based on hardware reverse engineering.
 */

#ifndef __CPU_PRED_ARROW_LAKE_BPU_HH__
#define __CPU_PRED_ARROW_LAKE_BPU_HH__

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

#include "arch/generic/pcstate.hh"
#include "base/random.hh"
#include "base/statistics.hh"
#include "base/types.hh"
#include "cpu/inst_seq.hh"
#include "cpu/pred/branch_type.hh"
#include "cpu/pred/btb.hh"
#include "cpu/pred/conditional.hh"
#include "cpu/pred/indirect.hh"
#include "cpu/static_inst.hh"
#include "params/ArrowLakeBTB.hh"
#include "params/ArrowLakeCondPred.hh"
#include "params/ArrowLakeIndirectPred.hh"

namespace gem5
{
namespace branch_prediction
{

/**
 * Multi-tier Arrow Lake Branch Target Buffer (BTB) modeling L0/L1/L2 tiers,
 * exact linear PC indexing, partial PC tag matching, Skymont 64B chunk density
 * limits (max 4 taken branches per 64B chunk), and Skymont far-target paired
 * L2 ways.
 */
class ArrowLakeBTB : public BranchTargetBuffer
{
  public:
    typedef ArrowLakeBTBParams Params;

    explicit ArrowLakeBTB(const Params &p);

    void memInvalidate() override;
    bool valid(ThreadID tid, Addr instPC) override;

    const BTBLookupResult lookup(
        ThreadID tid, Addr instPC,
        BranchType type = BranchType::NoBranch) override;

    const StaticInstPtr getInst(ThreadID tid, Addr instPC) override;

    void update(ThreadID tid, Addr inst_pc, const PCStateBase &target_pc,
                BranchType type = BranchType::NoBranch,
                StaticInstPtr inst = nullptr) override;

    void commitBranch(ThreadID tid, Addr inst_pc, const PCStateBase &target_pc,
                      BranchType type, bool taken, bool used_btb) override;

  private:
    struct Entry
    {
        bool valid = false;
        ThreadID tid = 0;
        Addr fullPC = 0;
        std::unique_ptr<PCStateBase> target;
        StaticInstPtr inst;
        uint64_t lruSeq = 0;
        unsigned wayCost = 1;

        Entry() = default;
        Entry(const Entry &o);
        Entry &operator=(const Entry &o);
    };

    struct Level
    {
        bool enabled = false;
        unsigned numSets = 0;
        unsigned ways = 0;
        unsigned setShift = 4;
        unsigned setMask = 0;
        Addr tagMask = 0;
        Cycles hitLatency = Cycles(0);
        unsigned maxPer64B = 0;
        bool pairFarTargets = false;
        Addr farTargetThresh = 0;
        std::vector<std::vector<Entry>> sets;

        void init(bool en, unsigned sets_cnt, unsigned assoc,
                  unsigned shift, unsigned tag_bits, Cycles lat,
                  unsigned max_64b, bool pair_far, unsigned far_bits);
        unsigned setIdx(Addr pc) const;
        Entry *find(ThreadID tid, Addr pc, bool touch, uint64_t &clk);
        bool insert(ThreadID tid, Addr pc, const PCStateBase &target_pc,
                    StaticInstPtr inst, uint64_t &clk,
                    unsigned &out_evictions, unsigned &out_chunk_evict,
                    unsigned &out_far_evict);
        void clear();
    };

    Level l0;
    Level l1;
    Level l2;
    const bool l0Inclusive;
    const bool l1Inclusive;
    const uint64_t farTargetDecayPeriod;
    const unsigned farDecayL0Weight;
    const unsigned farDecayL1Weight;
    const unsigned farDecayCallRetWeight;
    const unsigned farDecayFarWeight;
    uint64_t lruClock = 1;
    uint64_t farDecayClock = 0;
    uint64_t farCommitSeq = 0;

    struct FarSlot
    {
        bool allocated = false;
        bool valid = false;
        Addr hiPage = 0;
        uint64_t lastSeq = 0;
    };
    std::array<FarSlot, 2> farSlots{};
    unsigned farVictimCursor = 0;
    std::array<bool, 4096> recentL0Hit{};
    std::unique_ptr<PCStateBase> farTruncTarget;

    struct ArrowLakeBTBStats : public statistics::Group
    {
        explicit ArrowLakeBTBStats(statistics::Group *parent);

        statistics::Scalar l0Hits;
        statistics::Scalar l1Hits;
        statistics::Scalar l2Hits;
        statistics::Scalar btbMisses;
        statistics::Scalar btClear;
        statistics::Scalar baClear;
        statistics::Scalar l1ChunkEvictions;
        statistics::Scalar farTargetEvictions;
    } arlStats;
};

/**
 * Exact Arrow Lake hardware Shift-XOR Path History Register (PHR) engine.
 * Supports:
 *  - Mode 0 (Lion Cove P-core): 194 steps x 2 bits (388b), advancing both on
 *    taken branches AND every 512 bytes of straight-line code without a taken
 *    branch, folding B[15:0] and T[19:0].
 *  - Mode 1 (Skymont E-core): 2 bits/taken-branch using LastBytePC[15:2] ^ T[4:0]
 *    (336b for TAGE = 168 branches; 68b for IBP = 34 branches), zero straight-line shift.
 */
struct ArrowLakePhrState
{
    static constexpr unsigned kWords = 7; // 448 bits max (>= 388)
    std::array<uint64_t, kWords> bits{};
    Addr lastTakenTarget = 0;
    bool hasLastTarget = false;
    Addr lastTakenPc = 0;
    unsigned samePcRunLen = 0;

    void clear()
    {
        bits.fill(0);
        lastTakenTarget = 0;
        hasLastTarget = false;
        lastTakenPc = 0;
        samePcRunLen = 0;
    }

    void shiftLeft(unsigned shift_bits, uint64_t inject, unsigned max_bits);
    uint64_t fold(unsigned hist_branches, unsigned shift_per_br,
                  unsigned max_bits, unsigned out_width,
                  unsigned rot_salt) const;
};

/**
 * Arrow Lake Conditional Branch Predictor:
 * Exact Shift-XOR Path History Register (PHR), Bimodal base predictor,
 * Geometric Tagged (TAGE) tables, Bias Statistical Corrector (SC),
 * and hardware-matched Loop Predictor.
 */
class ArrowLakeCondPred : public ConditionalPredictor
{
  public:
    typedef ArrowLakeCondPredParams Params;

    explicit ArrowLakeCondPred(const Params &p);

    Prediction lookup(ThreadID tid, Addr pc, void *&bp_history) override;

    void updateHistories(ThreadID tid, Addr pc, bool uncond, bool taken,
                         Addr target, const StaticInstPtr &inst,
                         void *&bp_history) override;

    void squash(ThreadID tid, void *&bp_history) override;

    void update(ThreadID tid, Addr pc, bool taken, void *&bp_history,
                bool squashed, const StaticInstPtr &inst, Addr target) override;

    void branchPlaceholder(ThreadID tid, Addr pc, bool uncond,
                           void *&bp_history) override;

  private:
    struct TageEntry
    {
        bool valid = false;
        int8_t ctr = 0;
        uint16_t tag = 0;
        uint8_t u = 0;
        uint64_t lru = 0;
    };

    struct BimodalEntry
    {
        uint8_t pred = 2;
    };

    struct LoopEntry
    {
        bool valid = false;
        uint32_t tag = 0;
        uint32_t numIter = 0;
        uint32_t currentIter = 0;
        uint32_t specIter = 0;
        uint8_t confidence = 0;
        uint8_t age = 0;
        bool dir = true;
    };

    struct BranchInfo
    {
        Addr pc = 0;
        bool condBranch = false;
        bool predTaken = false;
        bool tagePred = false;
        bool longestMatchPred = false;
        bool altTaken = false;
        bool pseudoNewAlloc = false;
        bool loopValid = false;
        bool loopPred = false;
        int loopIdx = -1;
        uint32_t savedSpecIter = 0;
        int hitBank = -1;
        int hitWay = 0;
        int altBank = -1;
        int altWay = 0;
        std::vector<uint32_t> indices;
        std::vector<uint16_t> tags;

        bool phrModified = false;
        ArrowLakePhrState savedPhr;
    };

    const unsigned phrMode;
    const unsigned phrMaxLen;
    const unsigned phrShiftBits;
    const unsigned phrStraightLineBytes;
    const unsigned phrSelfLoopCap;
    const unsigned bimodalSize;
    const unsigned bimodalMask;
    const unsigned nTables;
    const unsigned tableWays;
    const unsigned maxAlloc;
    const std::vector<unsigned> tableHistLens;
    const std::vector<unsigned> tableLogSets;
    const std::vector<unsigned> tableTagWidths;
    const int8_t ctrMin;
    const int8_t ctrMax;
    const uint8_t uMax;
    const unsigned uResetPeriod;

    // Loop predictor parameters
    const bool useLoopPred;
    const unsigned loopMaxIter;
    const unsigned loopWin2Lo;
    const unsigned loopWin2Hi;
    const unsigned loopSets;
    const unsigned loopWays;

    // Statistical corrector (per-PC bias SC verified on silicon 3A-2)
    const bool useSC;
    const int scThresh;
    const unsigned pcIdxShift;
    const unsigned allocProbPct;
    const bool useAltOnNaEnable;

    std::vector<BimodalEntry> bimodal;
    // [bank][set * tableWays + way]
    std::vector<std::vector<TageEntry>> gtable;
    std::vector<int8_t> useAltOnNa;
    std::vector<LoopEntry> loopTable;
    std::vector<int8_t> scBias;
    int loopUseCtr = 0;
    uint64_t lruClock = 1;
    uint64_t allocClock = 0;
    uint64_t allocLfsr = 0x9E3779B97F4A7C15ULL;

    uint64_t nextAllocRng()
    {
        uint64_t x = allocLfsr;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        allocLfsr = x;
        return x;
    }

    std::vector<ArrowLakePhrState> threads;
    Random::RandomPtr rng = Random::genRandom();

    void advancePhr(ArrowLakePhrState &st, Addr pc, bool taken, Addr target,
                    size_t inst_bytes) const;
    void computeHashes(ThreadID tid, Addr pc, BranchInfo *bi) const;
    bool lookupBimodal(Addr pc) const;
    void updateBimodal(Addr pc, bool taken);
    bool lookupLoop(Addr pc, BranchInfo *bi);
    void updateLoop(Addr pc, bool taken, BranchInfo *bi);
    void squashLoop(BranchInfo *bi);

    struct CondStats : public statistics::Group
    {
        explicit CondStats(statistics::Group *parent, unsigned n_tables);

        statistics::Scalar tageLongestCorrect;
        statistics::Scalar tageLongestWrong;
        statistics::Scalar tageAltCorrect;
        statistics::Scalar tageAltWrong;
        statistics::Scalar bimodalCorrect;
        statistics::Scalar bimodalWrong;
        statistics::Scalar loopCorrect;
        statistics::Scalar loopWrong;
        statistics::Vector providerHits;
    } cStats;
};

/**
 * Arrow Lake Indirect Branch Predictor (IBP / ITTAGE):
 * Uses exact Shift-XOR PHR (shared 388b on Lion Cove; 68b LastBytePC[15:2]^T[4:0]
 * on Skymont), configurable PC index aliasing boundary, and set-associative
 * geometric target tables.
 */
class ArrowLakeIndirectPred : public IndirectPredictor
{
  public:
    typedef ArrowLakeIndirectPredParams Params;

    explicit ArrowLakeIndirectPred(const Params &p);

    void reset() override;

    const PCStateBase *lookup(ThreadID tid, InstSeqNum sn, Addr pc,
                              void *&i_history) override;

    void update(ThreadID tid, InstSeqNum sn, Addr pc, bool squash, bool taken,
                const PCStateBase &target, BranchType br_type,
                void *&i_history) override;

    void squash(ThreadID tid, InstSeqNum sn, void *&i_history) override;

    void commit(ThreadID tid, InstSeqNum sn, void *&i_history) override;

  private:
    struct IbpEntry
    {
        bool valid = false;
        uint32_t tag = 0;
        uint8_t ctr = 0;
        uint8_t u = 0;
        bool isCall = false;
        uint64_t lru = 0;
        std::unique_ptr<PCStateBase> target;

        IbpEntry() = default;
        IbpEntry(const IbpEntry &o);
        IbpEntry &operator=(const IbpEntry &o);
    };

    struct IbpBranchInfo
    {
        Addr pc = 0;
        BranchType type = BranchType::NoBranch;
        bool isIndirect = false;
        bool taken = false;
        bool squashed = false;
        int hitBank = -1;
        int hitWay = -1;
        int altBank = -1;
        int altWay = -1;
        Addr longestMatchTarget = MaxAddr;
        Addr altTarget = MaxAddr;
        std::vector<uint32_t> indices;
        std::vector<uint32_t> tags;
        std::unique_ptr<PCStateBase> predTarget;
        std::unique_ptr<PCStateBase> corrTarget;

        bool phrModified = false;
        ArrowLakePhrState savedPhr;
    };

    const unsigned numThreads;
    const unsigned phrMode;
    const unsigned phrMaxLen;
    const unsigned phrShiftBits;
    const unsigned phrStraightLineBytes;
    const Addr pcIndexMask;
    const Addr pcTagMask;
    const unsigned nTables;
    const unsigned tableWays;
    const std::vector<unsigned> tableHistLens;
    const std::vector<unsigned> tableLogSets;
    const std::vector<unsigned> tableTagWidths;
    const unsigned maxAlloc;
    const uint8_t ctrMax;
    const uint8_t allocInitCtr;
    const bool altUpdateOnZero;
    const bool noSkipOnMultiAlloc;
    const unsigned allocProbPct;
    const uint64_t farTargetDecayPeriod;

    // 3D: [bank][set][way]
    std::vector<std::vector<std::vector<IbpEntry>>> tables;
    std::vector<ArrowLakePhrState> threads;
    uint64_t lruClock = 1;
    uint64_t allocClock = 0;
    uint64_t farDecayClock = 0;
    bool farTargetValid = true;
    Addr farHiPage = 0;
    std::unique_ptr<PCStateBase> farTruncTarget;
    uint64_t allocLfsr = 0xD1B54A32D192ED03ULL;

    struct MonoCallEntry
    {
        Addr pc = 0;
        Addr target = 0;
        bool valid = false;
        bool polymorphic = false;
    };
    std::array<MonoCallEntry, 64> monoCallFilter{};
    Random::RandomPtr rng = Random::genRandom();

    uint64_t nextAllocRng()
    {
        uint64_t x = allocLfsr;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        allocLfsr = x;
        return x;
    }

    void advancePhr(ArrowLakePhrState &st, Addr pc, bool taken, Addr target,
                    BranchType br_type) const;
    void computeHashes(ThreadID tid, Addr pc, IbpBranchInfo *bi) const;

    struct IbpStats : public statistics::Group
    {
        explicit IbpStats(statistics::Group *parent);

        statistics::Scalar lookups;
        statistics::Scalar hits;
        statistics::Scalar misses;
        statistics::Scalar indirectCommits;
        statistics::Scalar indirectMispredicts;
    } ibpStats;
};

} // namespace branch_prediction
} // namespace gem5

#endif // __CPU_PRED_ARROW_LAKE_BPU_HH__
