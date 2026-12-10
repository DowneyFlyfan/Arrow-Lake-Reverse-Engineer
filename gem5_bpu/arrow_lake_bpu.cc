/*
 * Arrow Lake Branch Prediction Unit (BPU) implementation for gem5.
 */

#include "cpu/pred/arrow_lake_bpu.hh"

#include <algorithm>
#include <cstdlib>
#include <limits>

#include "base/intmath.hh"
#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/BTB.hh"
#include "debug/Branch.hh"
#include "debug/Indirect.hh"
#include "debug/Tage.hh"

namespace gem5
{
namespace branch_prediction
{

namespace
{

inline Addr
makeMask(unsigned bits)
{
    if (bits >= 64) {
        return ~Addr(0);
    }
    if (bits == 0) {
        return Addr(0);
    }
    return (Addr(1) << bits) - Addr(1);
}

inline bool
isIndirectNoReturnBranch(BranchType t)
{
    return t == BranchType::CallIndirect ||
           t == BranchType::IndirectCond ||
           t == BranchType::IndirectUncond;
}

inline uint64_t
rotl64(uint64_t x, unsigned r)
{
    if (r == 0U) {
        return x;
    }
    return (x << r) | (x >> (64U - r));
}

inline int8_t
satUpdateSigned(int8_t val, bool inc, int8_t lo, int8_t hi)
{
    if (inc) {
        return (val < hi) ? static_cast<int8_t>(val + 1) : hi;
    }
    return (val > lo) ? static_cast<int8_t>(val - 1) : lo;
}

inline uint8_t
satUpdateUnsigned(uint8_t val, bool inc, uint8_t hi)
{
    if (inc) {
        return (val < hi) ? static_cast<uint8_t>(val + 1) : hi;
    }
    return (val > 0) ? static_cast<uint8_t>(val - 1) : 0;
}

} // namespace

// ============================================================================
// ArrowLakeBTB
// ============================================================================

ArrowLakeBTB::Entry::Entry(const Entry &o)
    : valid(o.valid),
      tid(o.tid),
      fullPC(o.fullPC),
      inst(o.inst),
      lruSeq(o.lruSeq),
      wayCost(o.wayCost)
{
    if (o.target) {
        set(target, *o.target);
    }
}

ArrowLakeBTB::Entry &
ArrowLakeBTB::Entry::operator=(const Entry &o)
{
    if (this == &o) {
        return *this;
    }
    valid = o.valid;
    tid = o.tid;
    fullPC = o.fullPC;
    inst = o.inst;
    lruSeq = o.lruSeq;
    wayCost = o.wayCost;
    if (o.target) {
        set(target, *o.target);
    } else {
        target.reset();
    }
    return *this;
}

void
ArrowLakeBTB::Level::init(bool en, unsigned sets_cnt, unsigned assoc,
                          unsigned shift, unsigned tag_bits, Cycles lat,
                          unsigned max_64b, bool pair_far, unsigned far_bits)
{
    enabled = en && sets_cnt > 0 && assoc > 0;
    numSets = sets_cnt;
    ways = assoc;
    setShift = shift;
    setMask = (sets_cnt > 0) ? (sets_cnt - 1U) : 0U;
    tagMask = makeMask(tag_bits);
    hitLatency = lat;
    maxPer64B = max_64b;
    pairFarTargets = pair_far;
    farTargetThresh = (far_bits > 0 && far_bits < 63)
                          ? (Addr(1) << far_bits)
                          : Addr(0);
    sets.clear();
    if (enabled) {
        fatal_if(!isPowerOf2(numSets),
                 "ArrowLakeBTB numSets (%u) must be a power of 2!", numSets);
        sets.resize(numSets);
        for (auto &s : sets) {
            s.resize(ways);
        }
    }
}

unsigned
ArrowLakeBTB::Level::setIdx(Addr pc) const
{
    return static_cast<unsigned>((pc >> setShift) & setMask);
}

ArrowLakeBTB::Entry *
ArrowLakeBTB::Level::find(ThreadID tid, Addr pc, bool touch, uint64_t &clk)
{
    if (!enabled) {
        return nullptr;
    }
    auto &way_set = sets[setIdx(pc)];
    const Addr pc_tag = pc & tagMask;
    for (auto &e : way_set) {
        if (e.valid && e.tid == tid && ((e.fullPC & tagMask) == pc_tag)) {
            if (touch) {
                e.lruSeq = ++clk;
            }
            return &e;
        }
    }
    return nullptr;
}

bool
ArrowLakeBTB::Level::insert(ThreadID tid, Addr pc, const PCStateBase &target_pc,
                            StaticInstPtr inst, uint64_t &clk,
                            unsigned &out_evictions,
                            unsigned &out_chunk_evict,
                            unsigned &out_far_evict)
{
    if (!enabled) {
        return false;
    }
    auto &way_set = sets[setIdx(pc)];
    const Addr pc_tag = pc & tagMask;
    const Addr tgt_addr = target_pc.instAddr();
    const Addr dist = (tgt_addr >= pc) ? (tgt_addr - pc) : (pc - tgt_addr);
    const unsigned new_cost =
        (pairFarTargets && farTargetThresh > 0 && dist >= farTargetThresh) ? 2U
                                                                           : 1U;

    // Hit / update in place
    for (auto &e : way_set) {
        if (e.valid && e.tid == tid && ((e.fullPC & tagMask) == pc_tag)) {
            e.fullPC = pc;
            gem5::set(e.target, target_pc);
            e.inst = inst;
            e.lruSeq = ++clk;
            e.wayCost = new_cost;

            // Enforce capacity if wayCost increased from 1 -> 2
            auto calc_used = [&]() {
                unsigned u = 0;
                for (const auto &slot : way_set) {
                    if (slot.valid) {
                        u += slot.wayCost;
                    }
                }
                return u;
            };
            while (calc_used() > ways) {
                Entry *victim = nullptr;
                for (auto &slot : way_set) {
                    if (&slot != &e && slot.valid &&
                        (!victim || slot.lruSeq < victim->lruSeq)) {
                        victim = &slot;
                    }
                }
                if (!victim) {
                    break;
                }
                victim->valid = false;
                victim->target.reset();
                victim->inst = nullptr;
                ++out_evictions;
                if (new_cost == 2U) {
                    ++out_far_evict;
                }
            }
            return false;
        }
    }

    // Skymont L1 max-branches-per-64B-chunk enforcement
    if (maxPer64B > 0) {
        const Addr chunk = pc >> 6;
        while (true) {
            unsigned chunk_cnt = 0;
            Entry *chunk_victim = nullptr;
            for (auto &e : way_set) {
                if (e.valid && e.tid == tid && ((e.fullPC >> 6) == chunk)) {
                    ++chunk_cnt;
                    if (!chunk_victim || e.lruSeq < chunk_victim->lruSeq) {
                        chunk_victim = &e;
                    }
                }
            }
            if (chunk_cnt < maxPer64B || !chunk_victim) {
                break;
            }
            chunk_victim->valid = false;
            chunk_victim->target.reset();
            chunk_victim->inst = nullptr;
            ++out_evictions;
            ++out_chunk_evict;
        }
    }

    // Evict LRU entries until enough ways are free for new_cost
    auto calc_used = [&]() {
        unsigned u = 0;
        for (const auto &slot : way_set) {
            if (slot.valid) {
                u += slot.wayCost;
            }
        }
        return u;
    };
    while (calc_used() + new_cost > ways) {
        Entry *victim = nullptr;
        for (auto &slot : way_set) {
            if (slot.valid && (!victim || slot.lruSeq < victim->lruSeq)) {
                victim = &slot;
            }
        }
        if (!victim) {
            break;
        }
        victim->valid = false;
        victim->target.reset();
        victim->inst = nullptr;
        ++out_evictions;
        if (new_cost == 2U) {
            ++out_far_evict;
        }
    }

    // Insert into first free slot
    for (auto &slot : way_set) {
        if (!slot.valid) {
            slot.valid = true;
            slot.tid = tid;
            slot.fullPC = pc;
            gem5::set(slot.target, target_pc);
            slot.inst = inst;
            slot.lruSeq = ++clk;
            slot.wayCost = new_cost;
            return true;
        }
    }
    return false;
}

void
ArrowLakeBTB::Level::clear()
{
    for (auto &s : sets) {
        for (auto &e : s) {
            e.valid = false;
            e.target.reset();
            e.inst = nullptr;
            e.lruSeq = 0;
            e.wayCost = 1;
        }
    }
}

ArrowLakeBTB::ArrowLakeBTB(const Params &p)
    : BranchTargetBuffer(p),
      l0Inclusive(p.l0Inclusive),
      l1Inclusive(p.l1Inclusive),
      farTargetDecayPeriod(p.farTargetDecayPeriod),
      farDecayL0Weight(p.farDecayL0Weight),
      farDecayL1Weight(p.farDecayL1Weight),
      farDecayCallRetWeight(p.farDecayCallRetWeight),
      farDecayFarWeight(p.farDecayFarWeight),
      arlStats(this)
{
    l0.init(p.hasL0, p.l0Sets, p.l0Ways, p.l0SetShift, p.l0TagBits,
            p.l0Latency, 0, false, 0);
    l1.init(true, p.l1Sets, p.l1Ways, p.l1SetShift, p.l1TagBits,
            p.l1Latency, p.l1MaxPer64B, false, 0);
    l2.init(true, p.l2Sets, p.l2Ways, p.l2SetShift, p.l2TagBits,
            p.l2Latency, 0, p.l2PairFarTargets, p.l2FarTargetBits);
}

void
ArrowLakeBTB::memInvalidate()
{
    l0.clear();
    l1.clear();
    l2.clear();
    farDecayClock = 0;
    farCommitSeq = 0;
    farSlots.fill(FarSlot{});
    farVictimCursor = 0;
    recentL0Hit.fill(false);
}

bool
ArrowLakeBTB::valid(ThreadID tid, Addr instPC)
{
    return l0.find(tid, instPC, false, lruClock) != nullptr ||
           l1.find(tid, instPC, false, lruClock) != nullptr ||
           l2.find(tid, instPC, false, lruClock) != nullptr;
}

const StaticInstPtr
ArrowLakeBTB::getInst(ThreadID tid, Addr instPC)
{
    if (auto *e = l0.find(tid, instPC, false, lruClock)) {
        return e->inst;
    }
    if (auto *e = l1.find(tid, instPC, false, lruClock)) {
        return e->inst;
    }
    if (auto *e = l2.find(tid, instPC, false, lruClock)) {
        return e->inst;
    }
    return nullptr;
}

const BTBLookupResult
ArrowLakeBTB::lookup(ThreadID tid, Addr instPC, BranchType type)
{
    stats.lookups[type]++;

    auto make_res = [&](const PCStateBase *tgt, Cycles lat,
                        bool is_l0_hit) -> BTBLookupResult {
        recentL0Hit[(instPC >> 4) & 4095U] = is_l0_hit;
        if (farTargetDecayPeriod > 0ULL && tgt &&
            (type == BranchType::CallIndirect || type == BranchType::Return) &&
            ((tgt->instAddr() >> 32) != (instPC >> 32))) {
            const Addr tgt_hi = tgt->instAddr() >> 32;
            for (const auto &slot : farSlots) {
                if (slot.allocated && slot.hiPage == tgt_hi) {
                    if (!slot.valid) {
                        gem5::set(farTruncTarget, *tgt);
                        farTruncTarget->set(tgt->instAddr() ^ (Addr(1) << 32));
                        return BTBLookupResult(farTruncTarget.get(), lat);
                    }
                    break;
                }
            }
        }
        return BTBLookupResult(tgt, lat);
    };

    if (auto *e0 = l0.find(tid, instPC, true, lruClock)) {
        ++arlStats.l0Hits;
        return make_res(e0->target.get(), l0.hitLatency, true);
    }

    unsigned ev = 0, ch_ev = 0, far_ev = 0;
    if (auto *e1 = l1.find(tid, instPC, true, lruClock)) {
        ++arlStats.l1Hits;
        if (l0.enabled && l0Inclusive) {
            l0.insert(tid, instPC, *e1->target, e1->inst, lruClock, ev, ch_ev,
                      far_ev);
        }
        return make_res(e1->target.get(), l1.hitLatency, false);
    }

    if (auto *e2 = l2.find(tid, instPC, true, lruClock)) {
        ++arlStats.l2Hits;
        ++arlStats.btClear;
        Entry hit_copy(*e2);
        if (l1Inclusive) {
            l1.insert(tid, instPC, *hit_copy.target, hit_copy.inst, lruClock,
                      ev, ch_ev, far_ev);
            stats.evictions += ev;
            arlStats.l1ChunkEvictions += ch_ev;
        }
        if (l0.enabled && l0Inclusive) {
            unsigned ev0 = 0, ch0 = 0, far0 = 0;
            l0.insert(tid, instPC, *hit_copy.target, hit_copy.inst, lruClock,
                      ev0, ch0, far0);
        }
        if (auto *e1_refill = l1.find(tid, instPC, false, lruClock)) {
            return make_res(e1_refill->target.get(), l2.hitLatency, false);
        }
        if (auto *e2_again = l2.find(tid, instPC, false, lruClock)) {
            return make_res(e2_again->target.get(), l2.hitLatency, false);
        }
        return BTBLookupResult();
    }

    stats.misses[type]++;
    ++arlStats.btbMisses;
    return BTBLookupResult();
}

void
ArrowLakeBTB::update(ThreadID tid, Addr inst_pc, const PCStateBase &target_pc,
                     BranchType type, StaticInstPtr inst)
{
    stats.updates[type]++;

    if (farTargetDecayPeriod > 0ULL &&
        (type == BranchType::CallIndirect ||
         type == BranchType::IndirectCond ||
         type == BranchType::IndirectUncond ||
         type == BranchType::Return)) {
        const Addr tgt_hi = target_pc.instAddr() >> 32;
        if (tgt_hi != (inst_pc >> 32)) {
            bool found = false;
            for (auto &slot : farSlots) {
                if (slot.allocated && slot.hiPage == tgt_hi) {
                    slot.valid = true;
                    slot.lastSeq = farCommitSeq;
                    found = true;
                    break;
                }
            }
            if (!found && type != BranchType::Return) {
                bool placed = false;
                for (auto &slot : farSlots) {
                    if (!slot.allocated) {
                        slot.allocated = true;
                        slot.valid = true;
                        slot.hiPage = tgt_hi;
                        slot.lastSeq = farCommitSeq;
                        placed = true;
                        break;
                    }
                }
                if (!placed) {
                    auto &victim = farSlots[farVictimCursor];
                    victim.allocated = true;
                    victim.valid = true;
                    victim.hiPage = tgt_hi;
                    victim.lastSeq = farCommitSeq;
                }
            }
        }
    }

    const bool known = (l0.find(tid, inst_pc, false, lruClock) != nullptr) ||
                       (l1.find(tid, inst_pc, false, lruClock) != nullptr) ||
                       (l2.find(tid, inst_pc, false, lruClock) != nullptr);
    if (!known) {
        ++arlStats.baClear;
    }

    unsigned ev = 0, ch_ev = 0, far_ev = 0;
    if (l0.enabled) {
        l0.insert(tid, inst_pc, target_pc, inst, lruClock, ev, ch_ev, far_ev);
    }
    l1.insert(tid, inst_pc, target_pc, inst, lruClock, ev, ch_ev, far_ev);
    l2.insert(tid, inst_pc, target_pc, inst, lruClock, ev, ch_ev, far_ev);

    stats.evictions += ev;
    arlStats.l1ChunkEvictions += ch_ev;
    arlStats.farTargetEvictions += far_ev;
}

void
ArrowLakeBTB::commitBranch(ThreadID tid, Addr inst_pc,
                           const PCStateBase &target_pc, BranchType type,
                           bool taken, bool used_btb)
{
    (void)tid;
    if (farTargetDecayPeriod == 0ULL || !taken) {
        return;
    }
    ++farCommitSeq;

    for (auto &s : farSlots) {
        if (s.allocated && (farCommitSeq - s.lastSeq) > 50000ULL) {
            s = FarSlot{};
        }
    }

    const Addr tgt_hi = target_pc.instAddr() >> 32;
    const bool is_far = (tgt_hi != (inst_pc >> 32));
    if (!is_far &&
        (type == BranchType::CallIndirect ||
         type == BranchType::IndirectCond ||
         type == BranchType::IndirectUncond)) {
        for (auto &s : farSlots) {
            if (s.allocated && s.hiPage == tgt_hi) {
                s.valid = true;
                s.lastSeq = farCommitSeq;
                farDecayClock = 0;
                return;
            }
        }
    }

    const bool is_far_btb =
        is_far &&
        (type == BranchType::CallIndirect ||
         type == BranchType::IndirectCond ||
         type == BranchType::IndirectUncond ||
         (type == BranchType::Return && used_btb));
    if (is_far_btb) {
        bool found = false;
        for (auto &s : farSlots) {
            if (s.allocated && s.hiPage == tgt_hi) {
                s.lastSeq = farCommitSeq;
                found = true;
                break;
            }
        }
        if (!found) {
            for (auto &s : farSlots) {
                if (!s.allocated) {
                    s.allocated = true;
                    s.valid = true;
                    s.hiPage = tgt_hi;
                    s.lastSeq = farCommitSeq;
                    break;
                }
            }
        }
    }

    uint64_t weight = 0ULL;
    if (is_far_btb) {
        weight = farDecayFarWeight;
    } else if (type == BranchType::CallDirect || type == BranchType::Return) {
        weight = farDecayCallRetWeight;
    } else if (recentL0Hit[(inst_pc >> 4) & 4095U]) {
        weight = farDecayL0Weight;
    } else {
        weight = farDecayL1Weight;
    }
    farDecayClock += weight;

    while (farDecayClock >= farTargetDecayPeriod) {
        farDecayClock -= farTargetDecayPeriod;
        unsigned alloc_cnt = 0;
        for (const auto &s : farSlots) {
            if (s.allocated) {
                ++alloc_cnt;
            }
        }
        if (alloc_cnt > 0U) {
            for (unsigned attempt = 0; attempt < farSlots.size(); ++attempt) {
                const unsigned idx =
                    (farVictimCursor + attempt) % farSlots.size();
                if (farSlots[idx].allocated) {
                    farSlots[idx].valid = false;
                    farVictimCursor = (idx + 1U) % farSlots.size();
                    break;
                }
            }
        }
    }
}

ArrowLakeBTB::ArrowLakeBTBStats::ArrowLakeBTBStats(statistics::Group *parent)
    : statistics::Group(parent),
      ADD_STAT(l0Hits, statistics::units::Count::get(), "L0 BTB hits"),
      ADD_STAT(l1Hits, statistics::units::Count::get(), "L1 BTB hits"),
      ADD_STAT(l2Hits, statistics::units::Count::get(), "L2 BTB hits"),
      ADD_STAT(btbMisses, statistics::units::Count::get(),
               "Full BTB lookup misses"),
      ADD_STAT(btClear, statistics::units::Count::get(),
               "L1 miss / L2 BTB hit early clears"),
      ADD_STAT(baClear, statistics::units::Count::get(),
               "Missing-BTB allocation clears"),
      ADD_STAT(l1ChunkEvictions, statistics::units::Count::get(),
               "L1 64B chunk density evictions"),
      ADD_STAT(farTargetEvictions, statistics::units::Count::get(),
               "L2 far-target paired-way evictions")
{}

// ============================================================================
// ArrowLakePhrState
// ============================================================================

void
ArrowLakePhrState::shiftLeft(unsigned shift_bits, uint64_t inject,
                             unsigned max_bits)
{
    if (max_bits == 0) {
        return;
    }
    const unsigned cap_bits = std::min<unsigned>(max_bits, kWords * 64U);
    if (shift_bits >= cap_bits) {
        bits.fill(0);
    } else if (shift_bits > 0) {
        const unsigned word_shift = shift_bits / 64U;
        const unsigned bit_shift = shift_bits % 64U;
        for (int w = static_cast<int>(kWords) - 1; w >= 0; --w) {
            const int src = w - static_cast<int>(word_shift);
            uint64_t v = (src >= 0) ? bits[src] : 0ULL;
            if (bit_shift != 0U) {
                v <<= bit_shift;
                if (src - 1 >= 0) {
                    v |= (bits[src - 1] >> (64U - bit_shift));
                }
            }
            bits[w] = v;
        }
    }
    bits[0] ^= inject;

    const unsigned top_word = (cap_bits - 1U) / 64U;
    const unsigned rem_bits = cap_bits % 64U;
    if (rem_bits != 0U) {
        bits[top_word] &= (uint64_t(1) << rem_bits) - uint64_t(1);
    }
    for (unsigned w = top_word + 1U; w < kWords; ++w) {
        bits[w] = 0ULL;
    }
}

uint64_t
ArrowLakePhrState::fold(unsigned hist_branches, unsigned shift_per_br,
                        unsigned max_bits, unsigned out_width,
                        unsigned rot_salt) const
{
    if (hist_branches == 0 || out_width == 0) {
        return 0ULL;
    }
    const unsigned active_bits = std::min<unsigned>(
        hist_branches * shift_per_br + 14U,
        std::min<unsigned>(max_bits, kWords * 64U));
    if (active_bits == 0) {
        return 0ULL;
    }
    const unsigned n_words = (active_bits + 63U) / 64U;
    const unsigned rem = active_bits % 64U;

    uint64_t acc = 0ULL;
    for (unsigned w = 0; w < n_words; ++w) {
        uint64_t v = bits[w];
        if (w + 1U == n_words && rem != 0U) {
            v &= (uint64_t(1) << rem) - uint64_t(1);
        }
        const unsigned rot = (w * rot_salt) & 63U;
        acc ^= rotl64(v, rot);
    }

    const uint64_t out_mask = makeMask(out_width);
    uint64_t folded = 0ULL;
    while (acc != 0ULL) {
        folded ^= (acc & out_mask);
        acc >>= out_width;
    }
    return folded;
}

namespace
{

inline uint64_t
computeLionCoveFootprint(Addr pc, Addr target)
{
    const uint64_t b16 = (pc & 0x1FFULL) ^ (((pc >> 9) & 0x7FULL) << 2);
    const uint64_t t_lo = target & 0xFFFFULL;
    uint64_t t_rev = 0ULL;
    for (unsigned b = 0; b < 16U; ++b) {
        if ((t_lo >> b) & 1ULL) {
            t_rev |= (uint64_t(1) << (15U - b));
        }
    }
    const uint64_t t16 = t_rev ^ (((target >> 16) & 0xFULL) << 2);
    return (b16 ^ t16) & 0xFFFFULL;
}

inline uint64_t
computeSkymontFootprint(Addr last_byte_pc, Addr target)
{
    return ((last_byte_pc >> 2) & 0x3FFFULL) ^ (target & 0x1FULL);
}

inline size_t
estimateX86BranchSize(Addr pc, Addr target, BranchType br_type)
{
    const int64_t diff =
        static_cast<int64_t>(target) - static_cast<int64_t>(pc + 2ULL);
    switch (br_type) {
        case BranchType::DirectCond:
            return (diff >= -128 && diff <= 127) ? 2U : 6U;
        case BranchType::DirectUncond:
            return (diff >= -128 && diff <= 127) ? 2U : 5U;
        case BranchType::CallDirect:
            return 5U;
        case BranchType::Return:
            return 1U;
        case BranchType::CallIndirect:
        case BranchType::IndirectCond:
        case BranchType::IndirectUncond:
            return 3U;
        default:
            return 5U;
    }
}

} // namespace

// ============================================================================
// ArrowLakeCondPred
// ============================================================================

ArrowLakeCondPred::ArrowLakeCondPred(const Params &p)
    : ConditionalPredictor(p),
      phrMode(p.phrMode),
      phrMaxLen(p.phrMaxLen),
      phrShiftBits(p.phrShiftBits),
      phrStraightLineBytes(p.phrStraightLineBytes),
      phrSelfLoopCap(p.phrSelfLoopCap),
      bimodalSize(1U << p.logBimodalSize),
      bimodalMask((1U << p.logBimodalSize) - 1U),
      nTables(p.tableHistLens.size()),
      tableWays(p.tableWays),
      maxAlloc(p.maxAlloc),
      tableHistLens(p.tableHistLens),
      tableLogSets(p.tableLogSets),
      tableTagWidths(p.tableTagWidths),
      ctrMin(-static_cast<int8_t>(1U << (p.ctrBits - 1U))),
      ctrMax(static_cast<int8_t>((1U << (p.ctrBits - 1U)) - 1U)),
      uMax(3),
      uResetPeriod(1U << p.logUResetPeriod),
      useLoopPred(p.useLoopPred),
      loopMaxIter(p.loopMaxIter),
      loopWin2Lo(p.loopWin2Lo),
      loopWin2Hi(p.loopWin2Hi),
      loopSets(p.loopSets),
      loopWays(p.loopWays),
      useSC(p.useSC),
      scThresh(p.scThresh),
      pcIdxShift(p.pcIdxShift),
      allocProbPct(std::max(1U, std::min(100U, p.allocProbPct))),
      useAltOnNaEnable(p.useAltOnNaEnable),
      threads(p.numThreads),
      cStats(this, p.tableHistLens.size())
{
    fatal_if(p.ctrBits < 2 || p.ctrBits > 4,
             "ArrowLakeCondPred ctrBits (%u) must be in [2, 4]", p.ctrBits);
    fatal_if(tableLogSets.size() != nTables || tableTagWidths.size() != nTables,
             "ArrowLakeCondPred table parameter vector sizes must match");
    fatal_if(tableWays == 0, "ArrowLakeCondPred tableWays must be >= 1");
    bimodal.resize(bimodalSize);
    gtable.resize(nTables);
    for (unsigned t = 0; t < nTables; ++t) {
        gtable[t].resize((size_t(1) << tableLogSets[t]) * tableWays);
    }
    const int8_t ua_init = static_cast<int8_t>(
        std::clamp<int>(p.useAltInit, -8, 7));
    useAltOnNa.assign(16, ua_init);
    if (useLoopPred && loopSets > 0 && loopWays > 0) {
        loopTable.resize(loopSets * loopWays);
    }
    if (useSC) {
        scBias.assign(4096, 0);
    }
}

void
ArrowLakeCondPred::advancePhr(ArrowLakePhrState &st, Addr pc, bool taken,
                              Addr target, size_t inst_bytes) const
{
    const unsigned max_bits = phrMaxLen * phrShiftBits;

    if (phrMode == 0 && phrStraightLineBytes > 0 && st.hasLastTarget &&
        pc > st.lastTakenTarget) {
        const Addr gap = pc - st.lastTakenTarget;
        const unsigned sl_steps = std::min<unsigned>(
            static_cast<unsigned>(gap / phrStraightLineBytes), phrMaxLen);
        if (sl_steps > 0U) {
            st.shiftLeft(sl_steps * phrShiftBits, 0ULL, max_bits);
        }
    }

    if (!taken) {
        return;
    }

    st.lastTakenTarget = target;
    st.hasLastTarget = true;

    if (pc == st.lastTakenPc) {
        ++st.samePcRunLen;
    } else {
        st.lastTakenPc = pc;
        st.samePcRunLen = 1U;
    }
    if (phrSelfLoopCap > 0U && st.samePcRunLen > phrSelfLoopCap) {
        return;
    }

    uint64_t fp = 0ULL;
    if (phrMode == 1U) {
        const Addr last_byte =
            (inst_bytes > 0U) ? (pc + inst_bytes - Addr(1)) : pc;
        fp = computeSkymontFootprint(last_byte, target);
    } else {
        fp = computeLionCoveFootprint(pc, target);
    }
    st.shiftLeft(phrShiftBits, fp, max_bits);
}

void
ArrowLakeCondPred::computeHashes(ThreadID tid, Addr pc, BranchInfo *bi) const
{
    bi->indices.assign(nTables, 0);
    bi->tags.assign(nTables, 0);

    const auto &st = threads[tid];
    const unsigned max_bits = phrMaxLen * phrShiftBits;

    for (unsigned t = 0; t < nTables; ++t) {
        const unsigned log_sz = tableLogSets[t];
        const unsigned tag_w = tableTagWidths[t];
        const uint32_t idx_mask = (1U << log_sz) - 1U;
        const uint32_t tag_mask = (1U << tag_w) - 1U;

        const uint64_t f_idx =
            st.fold(tableHistLens[t], phrShiftBits, max_bits, log_sz, 7U + t);
        const uint64_t f_tag1 =
            st.fold(tableHistLens[t], phrShiftBits, max_bits, tag_w, 11U + t);
        const uint64_t f_tag2 =
            st.fold(tableHistLens[t], phrShiftBits, max_bits,
                    std::max(1U, tag_w - 1U), 19U + t);

        const Addr idx_pc = pc >> pcIdxShift;
        const uint64_t pc_i =
            (idx_pc ^ (idx_pc >> log_sz) ^ (idx_pc >> (2U * log_sz)));
        const uint64_t pc_t = ((pc >> 1) ^ (pc >> (tag_w + 1U)));

        bi->indices[t] = static_cast<uint32_t>(pc_i ^ f_idx) & idx_mask;
        bi->tags[t] =
            static_cast<uint16_t>((pc_t ^ f_tag1 ^ (f_tag2 << 1)) & tag_mask);
    }
}

bool
ArrowLakeCondPred::lookupBimodal(Addr pc) const
{
    const uint32_t idx =
        static_cast<uint32_t>((pc >> instShiftAmt) ^ (pc >> 14)) & bimodalMask;
    return bimodal[idx].pred >= 2;
}

void
ArrowLakeCondPred::updateBimodal(Addr pc, bool taken)
{
    const uint32_t idx =
        static_cast<uint32_t>((pc >> instShiftAmt) ^ (pc >> 14)) & bimodalMask;
    auto &b = bimodal[idx];
    if (taken) {
        if (b.pred < 3) {
            ++b.pred;
        }
    } else {
        if (b.pred > 0) {
            --b.pred;
        }
    }
}

bool
ArrowLakeCondPred::lookupLoop(Addr pc, BranchInfo *bi)
{
    bi->loopValid = false;
    bi->loopIdx = -1;
    bi->savedSpecIter = 0;
    if (!useLoopPred || loopTable.empty()) {
        return false;
    }
    const uint32_t set_idx = static_cast<uint32_t>((pc >> instShiftAmt) % loopSets);
    const uint32_t tag = static_cast<uint32_t>((pc >> 4) & 0x3FFFU);
    const uint32_t base = set_idx * loopWays;
    for (unsigned w = 0; w < loopWays; ++w) {
        auto &e = loopTable[base + w];
        if (e.valid && e.tag == tag) {
            bi->loopIdx = static_cast<int>(base + w);
            bi->savedSpecIter = e.specIter;
            ++e.specIter;
            const bool in_horizon =
                (e.numIter > 0 && e.numIter <= loopMaxIter) ||
                (loopWin2Lo > 0 && e.numIter >= loopWin2Lo &&
                 e.numIter <= loopWin2Hi);
            if (e.confidence >= 2 && in_horizon) {
                bi->loopValid = (loopUseCtr >= 0);
                bi->loopPred =
                    (e.specIter > e.numIter) ? (!e.dir) : e.dir;
                if (e.specIter > e.numIter) {
                    e.specIter = 0;
                }
                return bi->loopPred;
            }
            if (e.numIter > 0 && e.specIter > e.numIter) {
                e.specIter = 0;
            }
            return false;
        }
    }
    return false;
}

void
ArrowLakeCondPred::squashLoop(BranchInfo *bi)
{
    if (!bi || bi->loopIdx < 0 ||
        static_cast<size_t>(bi->loopIdx) >= loopTable.size()) {
        return;
    }
    auto &e = loopTable[bi->loopIdx];
    if (e.valid) {
        e.specIter = bi->savedSpecIter;
    }
}

void
ArrowLakeCondPred::updateLoop(Addr pc, bool taken, BranchInfo *bi)
{
    if (!useLoopPred || loopTable.empty()) {
        return;
    }
    const uint32_t set_idx = static_cast<uint32_t>((pc >> instShiftAmt) % loopSets);
    const uint32_t tag = static_cast<uint32_t>((pc >> 4) & 0x3FFFU);
    const uint32_t base = set_idx * loopWays;

    LoopEntry *hit = nullptr;
    for (unsigned w = 0; w < loopWays; ++w) {
        if (loopTable[base + w].valid && loopTable[base + w].tag == tag) {
            hit = &loopTable[base + w];
            break;
        }
    }

    if (hit) {
        if (bi->loopValid && bi->loopPred != bi->tagePred) {
            if (bi->loopPred == taken && loopUseCtr < 63) {
                ++loopUseCtr;
            } else if (bi->loopPred != taken && loopUseCtr > -64) {
                --loopUseCtr;
            }
        }
        if (taken == hit->dir) {
            ++hit->currentIter;
        } else {
            if (hit->currentIter == hit->numIter && hit->numIter > 0) {
                if (hit->confidence < 3) {
                    ++hit->confidence;
                }
            } else {
                if (hit->currentIter > 0) {
                    hit->numIter = hit->currentIter;
                }
                hit->confidence = 0;
            }
            hit->currentIter = 0;
        }
        hit->age = 7;
        return;
    }

    // Allocate when mispredicted
    if (bi->tagePred != taken) {
        LoopEntry *victim = nullptr;
        for (unsigned w = 0; w < loopWays; ++w) {
            auto &e = loopTable[base + w];
            if (!e.valid) {
                victim = &e;
                break;
            }
            if (!victim || e.age < victim->age) {
                victim = &e;
            }
        }
        if (victim) {
            if (victim->valid && victim->age > 0) {
                for (unsigned w = 0; w < loopWays; ++w) {
                    if (loopTable[base + w].age > 0) {
                        --loopTable[base + w].age;
                    }
                }
                return;
            }
            victim->valid = true;
            victim->tag = tag;
            // Loop misprediction occurs at exit; loop body iterates in !taken
            victim->dir = !taken;
            victim->numIter = 0;
            victim->currentIter = 0;
            victim->specIter = 0;
            victim->confidence = 0;
            victim->age = 7;
        }
    }
}

Prediction
ArrowLakeCondPred::lookup(ThreadID tid, Addr pc, void *&bp_history)
{
    auto *bi = new BranchInfo();
    bi->pc = pc;
    bi->condBranch = true;
    computeHashes(tid, pc, bi);

    bi->hitBank = -1;
    bi->hitWay = 0;
    bi->altBank = -1;
    bi->altWay = 0;
    for (int t = static_cast<int>(nTables) - 1; t >= 0; --t) {
        const size_t base = static_cast<size_t>(bi->indices[t]) * tableWays;
        for (unsigned w = 0; w < tableWays; ++w) {
            const auto &e = gtable[t][base + w];
            if (e.valid && e.tag == bi->tags[t]) {
                if (bi->hitBank < 0) {
                    bi->hitBank = t;
                    bi->hitWay = static_cast<int>(w);
                } else if (bi->altBank < 0) {
                    bi->altBank = t;
                    bi->altWay = static_cast<int>(w);
                    break;
                }
            }
        }
        if (bi->altBank >= 0) {
            break;
        }
    }

    const bool bim_pred = lookupBimodal(pc);
    bi->altTaken =
        (bi->altBank >= 0)
            ? (gtable[bi->altBank][static_cast<size_t>(bi->indices[bi->altBank]) *
                                       tableWays +
                                   bi->altWay]
                   .ctr >= 0)
            : bim_pred;

    if (bi->hitBank >= 0) {
        auto &he = gtable[bi->hitBank][static_cast<size_t>(bi->indices[bi->hitBank]) *
                                           tableWays +
                                       bi->hitWay];
        he.lru = ++lruClock;
        bi->longestMatchPred = (he.ctr >= 0);
        bi->pseudoNewAlloc = (std::abs(2 * he.ctr + 1) <= 1);
        const unsigned ua_idx = static_cast<unsigned>(pc >> 1) & 15U;
        if (!useAltOnNaEnable || !bi->pseudoNewAlloc ||
            useAltOnNa[ua_idx] < 0) {
            bi->tagePred = bi->longestMatchPred;
        } else {
            bi->tagePred = bi->altTaken;
        }
    } else {
        bi->longestMatchPred = bim_pred;
        bi->tagePred = bim_pred;
    }

    bool final_pred = bi->tagePred;
    bool used_loop = false;
    if (useLoopPred) {
        const bool lp = lookupLoop(pc, bi);
        if (bi->loopValid) {
            final_pred = lp;
            used_loop = true;
        }
    }
    if (!used_loop && useSC) {
        const int tage_ctr =
            (bi->hitBank >= 0)
                ? (2 * static_cast<int>(
                           gtable[bi->hitBank]
                                 [static_cast<size_t>(bi->indices[bi->hitBank]) *
                                      tableWays +
                                  bi->hitWay]
                                     .ctr) +
                   1)
                : (bim_pred ? 1 : -1);
        if (std::abs(tage_ctr) <= 1) {
            const uint32_t b_idx =
                static_cast<uint32_t>((pc >> 1) ^ (pc >> 14)) & 4095U;
            const int sc_sum =
                2 * static_cast<int>(scBias[b_idx]) + 3 * tage_ctr;
            if (std::abs(sc_sum) >= scThresh) {
                final_pred = (sc_sum >= 0);
            }
        }
    }
    bi->predTaken = final_pred;
    bp_history = static_cast<void *>(bi);
    return predictWithDefaultLatency(final_pred);
}

void
ArrowLakeCondPred::branchPlaceholder(ThreadID tid, Addr pc, bool uncond,
                                     void *&bp_history)
{
    auto *bi = new BranchInfo();
    bi->pc = pc;
    bi->condBranch = !uncond;
    bi->savedPhr = threads[tid];
    bp_history = static_cast<void *>(bi);
}

void
ArrowLakeCondPred::updateHistories(ThreadID tid, Addr pc, bool uncond,
                                   bool taken, Addr target,
                                   const StaticInstPtr &inst,
                                   void *&bp_history)
{
    if (bp_history == nullptr) {
        auto *bi = new BranchInfo();
        bi->pc = pc;
        bi->condBranch = !uncond;
        bp_history = static_cast<void *>(bi);
    }

    auto *bi = static_cast<BranchInfo *>(bp_history);
    auto &th = threads[tid];
    bi->savedPhr = th;
    bi->phrModified = true;

    const size_t ibytes = inst ? inst->size() : 0U;
    advancePhr(th, pc, taken, target, ibytes);
}

void
ArrowLakeCondPred::squash(ThreadID tid, void *&bp_history)
{
    if (bp_history == nullptr) {
        return;
    }
    auto *bi = static_cast<BranchInfo *>(bp_history);
    if (bi->phrModified) {
        threads[tid] = bi->savedPhr;
        bi->phrModified = false;
    }
    squashLoop(bi);
    delete bi;
    bp_history = nullptr;
}

void
ArrowLakeCondPred::update(ThreadID tid, Addr pc, bool taken, void *&bp_history,
                          bool squashed, const StaticInstPtr &inst,
                          Addr target)
{
    if (bp_history == nullptr) {
        return;
    }
    auto *bi = static_cast<BranchInfo *>(bp_history);

    if (squashed) {
        auto &th = threads[tid];
        if (bi->phrModified) {
            th = bi->savedPhr;
        } else {
            bi->savedPhr = th;
            bi->phrModified = true;
        }
        const size_t ibytes = inst ? inst->size() : 0U;
        advancePhr(th, pc, taken, target, ibytes);

        if (bi->loopIdx >= 0 &&
            static_cast<size_t>(bi->loopIdx) < loopTable.size()) {
            auto &e = loopTable[bi->loopIdx];
            if (e.valid) {
                e.specIter = (taken == e.dir) ? (bi->savedSpecIter + 1U) : 0U;
            }
        }
        return;
    }

    if (bi->condBranch && bi->indices.size() == nTables) {
        cStats.providerHits[bi->hitBank + 1]++;

        if (bi->loopValid) {
            if (bi->predTaken == taken) {
                ++cStats.loopCorrect;
            } else {
                ++cStats.loopWrong;
            }
        } else if (bi->hitBank < 0) {
            if (bi->predTaken == taken) {
                ++cStats.bimodalCorrect;
            } else {
                ++cStats.bimodalWrong;
            }
        } else if (bi->tagePred == bi->longestMatchPred) {
            if (bi->predTaken == taken) {
                ++cStats.tageLongestCorrect;
            } else {
                ++cStats.tageLongestWrong;
            }
        } else {
            if (bi->predTaken == taken) {
                ++cStats.tageAltCorrect;
            } else {
                ++cStats.tageAltWrong;
            }
        }

        if (useLoopPred) {
            updateLoop(pc, taken, bi);
        }

        bool need_alloc = (bi->tagePred != taken) &&
                          (bi->hitBank < static_cast<int>(nTables) - 1);

        if (bi->hitBank >= 0) {
            if (bi->pseudoNewAlloc) {
                if (bi->longestMatchPred == taken) {
                    need_alloc = false;
                }
                if (bi->longestMatchPred != bi->altTaken) {
                    const unsigned ua_idx =
                        static_cast<unsigned>(pc >> 1) & 15U;
                    useAltOnNa[ua_idx] = satUpdateSigned(
                        useAltOnNa[ua_idx], bi->altTaken == taken, -8, 7);
                }
            }
        }

        if (need_alloc &&
            (allocProbPct >= 100U || (nextAllocRng() % 100ULL) < allocProbPct)) {
            int start_bank = (bi->hitBank >= 0) ? (bi->hitBank + 1) : 0;
            if (start_bank + 1 < static_cast<int>(nTables) &&
                (nextAllocRng() & 1ULL) == 0ULL) {
                ++start_bank;
            }
            if (start_bank + 1 < static_cast<int>(nTables) &&
                (nextAllocRng() & 3ULL) == 0ULL) {
                ++start_bank;
            }
            unsigned num_alloc = 0;
            int last_alloc = -10;
            for (int t = start_bank; t < static_cast<int>(nTables); ++t) {
                if (maxAlloc > 1U && (t - last_alloc) < 2) {
                    continue;
                }
                const size_t base = static_cast<size_t>(bi->indices[t]) * tableWays;
                TageEntry *victim = nullptr;
                for (unsigned w = 0; w < tableWays; ++w) {
                    auto &cand = gtable[t][base + w];
                    if (!cand.valid) {
                        victim = &cand;
                        break;
                    }
                    if (cand.u == 0) {
                        if (!victim || cand.lru < victim->lru) {
                            victim = &cand;
                        }
                    }
                }
                if (victim) {
                    victim->valid = true;
                    victim->tag = bi->tags[t];
                    victim->ctr = taken ? 0 : -1;
                    victim->u = 0;
                    victim->lru = ++lruClock;
                    last_alloc = t;
                    if (++num_alloc >= maxAlloc) {
                        break;
                    }
                }
            }
            if (num_alloc == 0) {
                for (int t = start_bank; t < static_cast<int>(nTables); ++t) {
                    const size_t base =
                        static_cast<size_t>(bi->indices[t]) * tableWays;
                    for (unsigned w = 0; w < tableWays; ++w) {
                        auto &e = gtable[t][base + w];
                        e.u = satUpdateUnsigned(e.u, false, uMax);
                    }
                }
            }
        }

        if (useSC) {
            const uint32_t b_idx =
                static_cast<uint32_t>((pc >> 1) ^ (pc >> 14)) & 4095U;
            scBias[b_idx] = satUpdateSigned(scBias[b_idx], taken, -32, 31);
        }

        // Update provider counters
        if (bi->hitBank >= 0) {
            auto &he = gtable[bi->hitBank][static_cast<size_t>(bi->indices[bi->hitBank]) *
                                               tableWays +
                                           bi->hitWay];
            he.ctr = satUpdateSigned(he.ctr, taken, ctrMin, ctrMax);
            if (he.u == 0) {
                if (bi->altBank >= 0) {
                    auto &ae =
                        gtable[bi->altBank]
                              [static_cast<size_t>(bi->indices[bi->altBank]) *
                                   tableWays +
                               bi->altWay];
                    ae.ctr = satUpdateSigned(ae.ctr, taken, ctrMin, ctrMax);
                } else {
                    updateBimodal(pc, taken);
                }
            }
            if (bi->tagePred != bi->altTaken) {
                he.u = satUpdateUnsigned(he.u, bi->tagePred == taken, uMax);
            }
        } else {
            updateBimodal(pc, taken);
        }

        ++allocClock;
        if ((allocClock & (uResetPeriod - 1U)) == 0U) {
            for (unsigned t = 0; t < nTables; ++t) {
                for (auto &e : gtable[t]) {
                    e.u >>= 1;
                }
            }
        }
    }

    delete bi;
    bp_history = nullptr;
}

ArrowLakeCondPred::CondStats::CondStats(statistics::Group *parent,
                                        unsigned n_tables)
    : statistics::Group(parent),
      ADD_STAT(tageLongestCorrect, statistics::units::Count::get(),
               "TAGE longest match correct"),
      ADD_STAT(tageLongestWrong, statistics::units::Count::get(),
               "TAGE longest match wrong"),
      ADD_STAT(tageAltCorrect, statistics::units::Count::get(),
               "TAGE alt match correct"),
      ADD_STAT(tageAltWrong, statistics::units::Count::get(),
               "TAGE alt match wrong"),
      ADD_STAT(bimodalCorrect, statistics::units::Count::get(),
               "Bimodal base correct"),
      ADD_STAT(bimodalWrong, statistics::units::Count::get(),
               "Bimodal base wrong"),
      ADD_STAT(loopCorrect, statistics::units::Count::get(),
               "Loop predictor correct"),
      ADD_STAT(loopWrong, statistics::units::Count::get(),
               "Loop predictor wrong"),
      ADD_STAT(providerHits, statistics::units::Count::get(),
               "Committed conditional branches per provider bank (0=bimodal)")
{
    providerHits.init(n_tables + 1).flags(statistics::total);
}

// ============================================================================
// ArrowLakeIndirectPred
// ============================================================================

ArrowLakeIndirectPred::IbpEntry::IbpEntry(const IbpEntry &o)
    : valid(o.valid), tag(o.tag), ctr(o.ctr), u(o.u), isCall(o.isCall), lru(o.lru)
{
    if (o.target) {
        set(target, *o.target);
    }
}

ArrowLakeIndirectPred::IbpEntry &
ArrowLakeIndirectPred::IbpEntry::operator=(const IbpEntry &o)
{
    if (this == &o) {
        return *this;
    }
    valid = o.valid;
    tag = o.tag;
    ctr = o.ctr;
    u = o.u;
    isCall = o.isCall;
    lru = o.lru;
    if (o.target) {
        set(target, *o.target);
    } else {
        target.reset();
    }
    return *this;
}

ArrowLakeIndirectPred::ArrowLakeIndirectPred(const Params &p)
    : IndirectPredictor(p),
      numThreads(p.numThreads),
      phrMode(p.phrMode),
      phrMaxLen(p.phrMaxLen),
      phrShiftBits(p.phrShiftBits),
      phrStraightLineBytes(p.phrStraightLineBytes),
      pcIndexMask(makeMask(p.pcIndexBits)),
      pcTagMask(makeMask(p.pcTagBits)),
      nTables(p.tableHistLens.size()),
      tableWays(p.tableWays),
      tableHistLens(p.tableHistLens),
      tableLogSets(p.tableLogSets),
      tableTagWidths(p.tableTagWidths),
      maxAlloc(std::max(1U, p.maxAlloc)),
      ctrMax(static_cast<uint8_t>(p.ctrMax)),
      allocInitCtr(static_cast<uint8_t>(std::min<unsigned>(p.allocInitCtr, p.ctrMax))),
      altUpdateOnZero(p.altUpdateOnZero),
      noSkipOnMultiAlloc(p.noSkipOnMultiAlloc),
      allocProbPct(std::max(1U, std::min(100U, p.allocProbPct))),
      farTargetDecayPeriod(p.farTargetDecayPeriod),
      threads(p.numThreads),
      ibpStats(this)
{
    fatal_if(tableLogSets.size() != nTables || tableTagWidths.size() != nTables,
             "ArrowLakeIndirectPred vector parameter lengths must match");
    tables.resize(nTables);
    for (unsigned t = 0; t < nTables; ++t) {
        const unsigned sets_cnt = 1U << tableLogSets[t];
        tables[t].resize(sets_cnt);
        for (unsigned s = 0; s < sets_cnt; ++s) {
            tables[t][s].resize(tableWays);
        }
    }
}

void
ArrowLakeIndirectPred::reset()
{
    for (auto &bank : tables) {
        for (auto &set : bank) {
            for (auto &e : set) {
                e.valid = false;
                e.target.reset();
            }
        }
    }
    for (auto &th : threads) {
        th.clear();
    }
    farDecayClock = 0;
    farTargetValid = true;
    farHiPage = 0;
    for (auto &mc : monoCallFilter) {
        mc = MonoCallEntry{};
    }
}

void
ArrowLakeIndirectPred::advancePhr(ArrowLakePhrState &st, Addr pc, bool taken,
                                  Addr target, BranchType br_type) const
{
    const unsigned max_bits = phrMaxLen * phrShiftBits;

    if (phrMode == 0 && phrStraightLineBytes > 0 && st.hasLastTarget &&
        pc > st.lastTakenTarget) {
        const Addr gap = pc - st.lastTakenTarget;
        const unsigned sl_steps = std::min<unsigned>(
            static_cast<unsigned>(gap / phrStraightLineBytes), phrMaxLen);
        if (sl_steps > 0U) {
            st.shiftLeft(sl_steps * phrShiftBits, 0ULL, max_bits);
        }
    }

    if (!taken) {
        return;
    }

    st.lastTakenTarget = target;
    st.hasLastTarget = true;

    uint64_t fp = 0ULL;
    if (phrMode == 1U) {
        const size_t len = estimateX86BranchSize(pc, target, br_type);
        const Addr last_byte = (len > 0U) ? (pc + len - Addr(1)) : pc;
        fp = computeSkymontFootprint(last_byte, target);
    } else {
        fp = computeLionCoveFootprint(pc, target);
    }
    st.shiftLeft(phrShiftBits, fp, max_bits);
}

void
ArrowLakeIndirectPred::computeHashes(ThreadID tid, Addr pc,
                                     IbpBranchInfo *bi) const
{
    bi->indices.assign(nTables, 0);
    bi->tags.assign(nTables, 0);

    const Addr idx_pc = pc & pcIndexMask;
    const Addr tag_pc = pc & pcTagMask;
    const auto &st = threads[tid];
    const unsigned max_bits = phrMaxLen * phrShiftBits;

    for (unsigned t = 0; t < nTables; ++t) {
        const unsigned sm_bits = tableLogSets[t];
        const unsigned tm_bits = tableTagWidths[t];
        const uint32_t sm = (1U << sm_bits) - 1U;
        const uint32_t tm = (1U << tm_bits) - 1U;

        const uint64_t f_idx =
            st.fold(tableHistLens[t], phrShiftBits, max_bits, sm_bits, 5U + t);
        const uint64_t f_tag1 =
            st.fold(tableHistLens[t], phrShiftBits, max_bits, tm_bits, 13U + t);
        const uint64_t f_tag2 =
            st.fold(tableHistLens[t], phrShiftBits, max_bits,
                    std::max(1U, tm_bits - 1U), 23U + t);

        bi->indices[t] = static_cast<uint32_t>(
            idx_pc ^ (idx_pc >> sm_bits) ^ f_idx) & sm;
        bi->tags[t] = static_cast<uint32_t>(
            (tag_pc >> 1) ^ (tag_pc >> (tm_bits + 1U)) ^ f_tag1 ^
            (f_tag2 << 1)) & tm;
    }
}

const PCStateBase *
ArrowLakeIndirectPred::lookup(ThreadID tid, InstSeqNum sn, Addr pc,
                              void *&i_history)
{
    (void)sn;
    assert(i_history == nullptr);
    ++ibpStats.lookups;

    auto *bi = new IbpBranchInfo();
    bi->pc = pc;
    bi->isIndirect = true;
    computeHashes(tid, pc, bi);

    for (int t = static_cast<int>(nTables) - 1; t >= 0; --t) {
        const auto &way_set = tables[t][bi->indices[t]];
        for (unsigned w = 0; w < tableWays; ++w) {
            const auto &e = way_set[w];
            if (e.valid && e.tag == bi->tags[t] && e.target) {
                if (bi->hitBank < 0) {
                    bi->hitBank = t;
                    bi->hitWay = static_cast<int>(w);
                    bi->longestMatchTarget = e.target->instAddr();
                } else if (bi->altBank < 0) {
                    bi->altBank = t;
                    bi->altWay = static_cast<int>(w);
                    bi->altTarget = e.target->instAddr();
                    break;
                }
            }
        }
        if (bi->altBank >= 0) {
            break;
        }
    }

    if (bi->hitBank >= 0) {
        const auto &he = tables[bi->hitBank][bi->indices[bi->hitBank]][bi->hitWay];
        const IbpEntry *chosen = &he;
        if (he.ctr == 0 && bi->altBank >= 0) {
            const auto &ae = tables[bi->altBank][bi->indices[bi->altBank]][bi->altWay];
            if (ae.ctr >= 2 && ae.target) {
                chosen = &ae;
            }
        }
        gem5::set(bi->predTarget, *chosen->target);
        if (farTargetDecayPeriod > 0ULL && chosen->isCall &&
            !farTargetValid &&
            ((chosen->target->instAddr() >> 32) != (pc >> 32))) {
            bi->predTarget->set(chosen->target->instAddr() ^ (Addr(1) << 32));
        }
        i_history = static_cast<void *>(bi);
        ++ibpStats.hits;
        return bi->predTarget.get();
    }

    i_history = static_cast<void *>(bi);
    ++ibpStats.misses;
    return nullptr;
}

void
ArrowLakeIndirectPred::update(ThreadID tid, InstSeqNum sn, Addr pc, bool squash,
                              bool taken, const PCStateBase &target,
                              BranchType br_type, void *&i_history)
{
    (void)sn;
    if (!taken && i_history == nullptr) {
        return;
    }
    if (farTargetDecayPeriod > 0ULL && taken) {
        if (br_type == BranchType::CallIndirect ||
            br_type == BranchType::IndirectCond ||
            br_type == BranchType::IndirectUncond) {
            const Addr tgt_hi = target.instAddr() >> 32;
            if (tgt_hi != (pc >> 32) || tgt_hi == farHiPage) {
                farHiPage = tgt_hi;
                farTargetValid = true;
                farDecayClock = 0;
            }
        } else {
            ++farDecayClock;
            if (farDecayClock >= farTargetDecayPeriod) {
                farDecayClock = 0;
                farTargetValid = false;
            }
        }
    }

    if (i_history == nullptr) {
        auto *nb = new IbpBranchInfo();
        nb->pc = pc;
        nb->type = br_type;
        nb->isIndirect = isIndirectNoReturnBranch(br_type);
        i_history = static_cast<void *>(nb);
    }

    auto *bi = static_cast<IbpBranchInfo *>(i_history);
    bi->type = br_type;
    bi->isIndirect = isIndirectNoReturnBranch(br_type);
    bi->taken = taken;
    set(bi->corrTarget, target);
    if (bi->isIndirect && bi->predTarget == nullptr) {
        set(bi->predTarget, target);
    }
    if (squash) {
        bi->squashed = true;
    }

    auto &th = threads[tid];
    if (bi->phrModified) {
        th = bi->savedPhr;
    } else {
        bi->savedPhr = th;
        bi->phrModified = true;
    }

    if (bi->isIndirect && bi->indices.size() != nTables) {
        computeHashes(tid, pc, bi);
    }

    advancePhr(th, pc, taken, target.instAddr(), br_type);
}

void
ArrowLakeIndirectPred::squash(ThreadID tid, InstSeqNum sn, void *&i_history)
{
    (void)sn;
    if (i_history == nullptr) {
        return;
    }
    auto *bi = static_cast<IbpBranchInfo *>(i_history);
    if (bi->phrModified) {
        threads[tid] = bi->savedPhr;
        bi->phrModified = false;
    }
    delete bi;
    i_history = nullptr;
}

void
ArrowLakeIndirectPred::commit(ThreadID tid, InstSeqNum sn, void *&i_history)
{
    (void)tid;
    (void)sn;
    if (i_history == nullptr) {
        return;
    }
    auto *bi = static_cast<IbpBranchInfo *>(i_history);

    if (bi->isIndirect && bi->taken && bi->corrTarget &&
        bi->indices.size() == nTables) {
        ++ibpStats.indirectCommits;
        const Addr corr_addr = bi->corrTarget->instAddr();
        const bool wrong = bi->squashed ||
                           (bi->hitBank < 0 && bi->predTarget == nullptr) ||
                           (bi->predTarget &&
                            bi->predTarget->instAddr() != corr_addr);
        if (wrong) {
            ++ibpStats.indirectMispredicts;
        }

        if (bi->hitBank >= 0 && bi->hitWay >= 0) {
            auto &he =
                tables[bi->hitBank][bi->indices[bi->hitBank]][bi->hitWay];
            he.lru = ++lruClock;
            he.isCall = (bi->type == BranchType::CallIndirect);
            const bool match = (he.target && he.target->instAddr() == corr_addr);
            he.ctr = satUpdateUnsigned(he.ctr, match, ctrMax);
            if (!match && he.ctr == 0) {
                gem5::set(he.target, *bi->corrTarget);
                if (altUpdateOnZero) {
                    he.ctr = allocInitCtr;
                }
            }
            if (altUpdateOnZero && he.u == 0 && bi->altBank >= 0 &&
                bi->altWay >= 0) {
                auto &ae =
                    tables[bi->altBank][bi->indices[bi->altBank]][bi->altWay];
                const bool ae_match =
                    (ae.target && ae.target->instAddr() == corr_addr);
                ae.ctr = satUpdateUnsigned(ae.ctr, ae_match, ctrMax);
            }
            if (bi->altBank < 0 || bi->longestMatchTarget != bi->altTarget) {
                he.u = satUpdateUnsigned(he.u, match, 3);
            }
        }
        ++allocClock;
        if ((allocClock & 0xFFFFULL) == 0ULL) {
            for (auto &bank : tables) {
                for (auto &way_set : bank) {
                    for (auto &e : way_set) {
                        e.u >>= 1;
                    }
                }
            }
        }

        bool allow_alloc = (bi->hitBank < static_cast<int>(nTables) - 1);
        if (allow_alloc && bi->type == BranchType::CallIndirect) {
            auto &mc = monoCallFilter[((bi->pc >> 2) ^ (bi->pc >> 10)) & 63U];
            if (!mc.valid || mc.pc != bi->pc) {
                mc.pc = bi->pc;
                mc.target = corr_addr;
                mc.valid = true;
                mc.polymorphic = false;
                allow_alloc = false;
            } else if (mc.target != corr_addr) {
                mc.polymorphic = true;
            } else if (!mc.polymorphic) {
                allow_alloc = false;
            }
        }

        if (wrong && allow_alloc &&
            (allocProbPct >= 100U || (nextAllocRng() % 100ULL) < allocProbPct)) {
            int start_bank = (bi->hitBank >= 0) ? (bi->hitBank + 1) : 0;
            const bool no_skip = (noSkipOnMultiAlloc && maxAlloc > 1U);
            if (!no_skip && start_bank + 1 < static_cast<int>(nTables) &&
                (nextAllocRng() & 1ULL) == 0ULL) {
                ++start_bank;
            }
            unsigned num_alloc = 0;
            int last_alloc = -10;
            for (int t = start_bank; t < static_cast<int>(nTables); ++t) {
                if (!no_skip && maxAlloc > 1U && (t - last_alloc) < 2) {
                    continue;
                }
                auto &set_vec = tables[t][bi->indices[t]];
                IbpEntry *victim = nullptr;
                for (unsigned w = 0; w < tableWays; ++w) {
                    if (!set_vec[w].valid || set_vec[w].u == 0) {
                        if (!victim || !set_vec[w].valid ||
                            set_vec[w].lru < victim->lru) {
                            victim = &set_vec[w];
                        }
                    }
                }
                if (victim) {
                    victim->valid = true;
                    victim->tag = bi->tags[t];
                    victim->ctr = allocInitCtr;
                    victim->u = 0;
                    victim->isCall = (bi->type == BranchType::CallIndirect);
                    victim->lru = ++lruClock;
                    gem5::set(victim->target, *bi->corrTarget);
                    last_alloc = t;
                    if (++num_alloc >= maxAlloc) {
                        break;
                    }
                }
            }
            if (num_alloc == 0) {
                for (int t = start_bank; t < static_cast<int>(nTables); ++t) {
                    auto &set_vec = tables[t][bi->indices[t]];
                    for (unsigned w = 0; w < tableWays; ++w) {
                        if (set_vec[w].u > 0) {
                            --set_vec[w].u;
                        }
                    }
                }
            }
        }
    }

    delete bi;
    i_history = nullptr;
}

ArrowLakeIndirectPred::IbpStats::IbpStats(statistics::Group *parent)
    : statistics::Group(parent),
      ADD_STAT(lookups, statistics::units::Count::get(), "IBP lookups"),
      ADD_STAT(hits, statistics::units::Count::get(), "IBP hits"),
      ADD_STAT(misses, statistics::units::Count::get(), "IBP misses"),
      ADD_STAT(indirectCommits, statistics::units::Count::get(),
               "Committed taken indirect branches"),
      ADD_STAT(indirectMispredicts, statistics::units::Count::get(),
               "Mispredicted indirect branches observed by IBP")
{}

} // namespace branch_prediction
} // namespace gem5
