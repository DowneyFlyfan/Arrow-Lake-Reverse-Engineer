#include "cpu/o3/arrow_lake_frontend.hh"

#include <algorithm>
#include <cstring>
#include <limits>

namespace gem5
{

namespace o3
{

ArrowLakeFrontend::ArrowLakeFrontend(const ArrowLakeFrontendParams &p)
    : SimObject(p),
      numThreads(p.numThreads),
      l1iSets(std::max(1U, p.l1iSets)),
      l1iWays(std::max(1U, p.l1iWays)),
      l1iLineBytes(std::max(16U, p.l1iLineBytes)),
      l1iHashBits(p.l1iHashBits),
      l1iMissLatNum(p.l1iMissLatNum),
      l1iConflictMissLatNum(p.l1iConflictMissLatNum),
      l1iWayPredEntries(p.l1iWayPredEntries),
      l1iWayPredMissNum(p.l1iWayPredMissNum),
      btbOverlapsL1iMiss(p.btbOverlapsL1iMiss),
      itlbSets(std::max(1U, p.itlbSets)),
      itlbWays(std::max(1U, p.itlbWays)),
      itlbBipMruPct(p.itlbBipMruPct),
      stlbSets(std::max(1U, p.stlbSets)),
      stlbWays(std::max(1U, p.stlbWays)),
      stlbHitLat(p.stlbHitLat),
      walkLat(p.walkLat),
      hasDsb(p.hasDsb),
      dsbSets(std::max(1U, p.dsbSets)),
      dsbWays(std::max(1U, p.dsbWays)),
      dsbWindowBytes(std::max(32U, p.dsbWindowBytes)),
      dsbMaxUopsPerWindow(p.dsbMaxUopsPerWindow),
      dsbMaxTotalUops(p.dsbMaxTotalUops),
      dsb2MitePenalty(p.dsb2MitePenalty),
      dsbBipMruPct(p.dsbBipMruPct),
      dsbMaxTakenPerCycle(std::max(1U, p.dsbMaxTakenPerCycle)),
      hasLsd(p.hasLsd),
      lsdMaxUops(p.lsdMaxUops),
      miteWidth(std::max(1U, p.miteWidth)),
      dsbWidth(std::max(1U, p.dsbWidth)),
      aluWidthNum(std::max(100U, p.aluWidthNum)),
      branchWidth(std::max(1U, p.branchWidth)),
      miteFetchBytes(p.miteFetchBytes),
      mite1BWidthNum(p.mite1BWidthNum),
      lcpPenaltyNum(p.lcpPenaltyNum),
      lcpBackToBackOnly(p.lcpBackToBackOnly),
      lcpStatMult(p.lcpStatMult),
      macroFusion(p.macroFusion),
      macroFusionCountsOneUop(p.macroFusionCountsOneUop),
      microFusion(p.microFusion),
      takenL0LatNum(p.takenL0LatNum),
      takenL1LatNum(p.takenL1LatNum),
      takenL2LatNum(p.takenL2LatNum),
      takenLoopBackLatNum(p.takenLoopBackLatNum),
      baClearLat(p.baClearLat),
      btbL0Entries(p.btbL0Entries),
      btbL1Sets(std::max(1U, p.btbL1Sets)),
      btbL1Ways(std::max(1U, p.btbL1Ways)),
      btbL1SetShift(p.btbL1SetShift),
      btbL1BipMruPct(p.btbL1BipMruPct),
      btbL2Sets(std::max(1U, p.btbL2Sets)),
      btbL2Ways(std::max(1U, p.btbL2Ways)),
      btbL2SetShift(p.btbL2SetShift),
      l1iTable(l1iSets, std::vector<CacheWay>(l1iWays)),
      l1iWayPredTable(std::max(1U, p.l1iWayPredEntries)),
      itlbTable(itlbSets, std::vector<CacheWay>(itlbWays)),
      stlbTable(stlbSets, std::vector<CacheWay>(stlbWays)),
      dsbTable(dsbSets, std::vector<DsbWindowEntry>(dsbWays)),
      btbL0Table(std::max(1U, p.btbL0Entries)),
      btbL1Table(btbL1Sets, std::vector<CacheWay>(btbL1Ways)),
      btbL2Table(btbL2Sets, std::vector<CacheWay>(btbL2Ways)),
      tstate(numThreads),
      feStats(this)
{
    (void)microFusion;
}

void
ArrowLakeFrontend::resetCycleState(ThreadFeState &st)
{
    st.cycleUops = 0U;
    st.cycleBytes = 0U;
    st.cycleAluOps = 0U;
    st.cycleBranchOps = 0U;
    st.cycleCondBranchOps = 0U;
    st.cycle1BOps = 0U;
    st.cycleMacroOps = 0U;
    st.cycleTakenBranches = 0U;
    st.cycleAnyDsbOrLsd = false;
    st.cycleHasBaclear = false;
    st.cycleLoopBackBubble = false;
    st.cycleL1iStallNum = 0ULL;
    st.cycleItlbStallNum = 0ULL;
    st.cycleBtbStallNum = 0ULL;
    st.cyclePredecStallNum = 0ULL;
    st.cycleDsb2MiteStallNum = 0ULL;
    st.cycleExtraWholeStalls = 0ULL;
}

bool
ArrowLakeFrontend::hasPendingStall(ThreadID tid) const
{
    if (tid >= tstate.size()) {
        return false;
    }
    return tstate[tid].pendingStallCycles > 0ULL;
}

bool
ArrowLakeFrontend::consumeFetchStall(ThreadID tid)
{
    if (tid >= tstate.size()) {
        return false;
    }
    auto &st = tstate[tid];
    if (st.pendingStallCycles > 0ULL) {
        --st.pendingStallCycles;
        return true;
    }
    return false;
}

void
ArrowLakeFrontend::squashThread(ThreadID tid)
{
    if (tid >= tstate.size()) {
        return;
    }
    auto &st = tstate[tid];
    st.prevWasFuseableAlu = false;
    st.prevAluEndPc = 0ULL;
    st.prevInstWasLcp = false;
    st.lsdLocked = false;
    st.loopRepeatCount = 0U;
    st.currLoopUops = 0U;
    st.loopHasInternalTaken = false;
    st.blockDecodeCycles = 0ULL;
    resetCycleState(st);
}

void
ArrowLakeFrontend::beginFetchCycle(ThreadID tid)
{
    if (tid >= tstate.size()) {
        return;
    }
    auto &st = tstate[tid];
    resetCycleState(st);

    st.cycleAluLimit = (aluWidthNum / 100U) +
                       ((st.aluFracAccum + (aluWidthNum % 100U) >= 100U) ? 1U : 0U);
    if (mite1BWidthNum > 0U) {
        st.cycle1BLimit =
            (mite1BWidthNum / 100U) +
            ((st.oneBFracAccum + (mite1BWidthNum % 100U) >= 100U) ? 1U : 0U);
    } else {
        st.cycle1BLimit = 0U;
    }
}

void
ArrowLakeFrontend::recordFetchLine(ThreadID tid, Addr line_pc,
                                   const uint8_t *data, unsigned size)
{
    if (tid >= tstate.size() || data == nullptr || size < 64U) {
        return;
    }
    const Addr aligned = line_pc & ~63ULL;
    auto &st = tstate[tid];

    for (unsigned i = 0U; i < 2U; ++i) {
        if (st.recentLineValid[i] && st.recentLinePC[i] == aligned) {
            if (knownLineBytes.size() < 8192U &&
                knownLineBytes.find(aligned) == knownLineBytes.end()) {
                knownLineBytes.emplace(aligned, st.recentLineBytes[i]);
            }
            return;
        }
    }

    const unsigned slot = st.recentLineNextSlot;
    st.recentLineNextSlot ^= 1U;
    st.recentLinePC[slot] = aligned;
    st.recentLineValid[slot] = true;
    std::memcpy(st.recentLineBytes[slot].data(), data, 64ULL);

    if (knownLineBytes.size() < 8192U) {
        knownLineBytes.emplace(aligned, st.recentLineBytes[slot]);
    }
}

void
ArrowLakeFrontend::readInstBytes(ThreadID tid, Addr pc, uint8_t &b0,
                                 uint8_t &b1) const
{
    b0 = 0U;
    b1 = 0U;
    if (tid >= tstate.size()) {
        return;
    }
    const auto &st = tstate[tid];
    auto read_byte = [&](Addr addr, uint8_t &out) {
        const Addr line = addr & ~63ULL;
        const unsigned off = static_cast<unsigned>(addr & 63ULL);
        for (unsigned i = 0U; i < 2U; ++i) {
            if (st.recentLineValid[i] && st.recentLinePC[i] == line) {
                out = st.recentLineBytes[i][off];
                return;
            }
        }
        const auto it = knownLineBytes.find(line);
        if (it != knownLineBytes.end()) {
            out = it->second[off];
        }
    };
    read_byte(pc, b0);
    read_byte(pc + 1ULL, b1);
}

bool
ArrowLakeFrontend::accessSetAssocBip(std::vector<std::vector<CacheWay>> &tbl,
                                     unsigned sets, unsigned ways,
                                     unsigned bip_mru_pct, uint64_t &bip_ctr,
                                     Addr idx, Addr tag)
{
    auto &set = tbl[idx % sets];
    for (unsigned w = 0U; w < ways; ++w) {
        if (set[w].valid && set[w].tag == tag) {
            set[w].lru = ++accessClock;
            return true;
        }
    }
    unsigned vic = 0U;
    uint64_t best_lru = set[0].lru;
    for (unsigned w = 0U; w < ways; ++w) {
        if (!set[w].valid) {
            vic = w;
            break;
        }
        if (set[w].lru < best_lru) {
            best_lru = set[w].lru;
            vic = w;
        }
    }
    set[vic].valid = true;
    set[vic].tag = tag;
    ++bip_ctr;
    const bool insert_mru =
        (bip_mru_pct >= 100U) || (((bip_ctr * 37ULL) % 100ULL) < bip_mru_pct);
    set[vic].lru = insert_mru ? (++accessClock) : 1ULL;
    return false;
}

bool
ArrowLakeFrontend::accessFullyAssoc(std::vector<CacheWay> &tbl,
                                    unsigned entries, Addr tag)
{
    if (entries == 0U) {
        return false;
    }
    for (unsigned w = 0U; w < entries; ++w) {
        if (tbl[w].valid && tbl[w].tag == tag) {
            tbl[w].lru = ++accessClock;
            return true;
        }
    }
    unsigned vic = 0U;
    uint64_t best_lru = tbl[0].lru;
    for (unsigned w = 0U; w < entries; ++w) {
        if (!tbl[w].valid) {
            vic = w;
            break;
        }
        if (tbl[w].lru < best_lru) {
            best_lru = tbl[w].lru;
            vic = w;
        }
    }
    tbl[vic] = {true, tag, ++accessClock};
    return false;
}

bool
ArrowLakeFrontend::lookupOnlySetAssoc(std::vector<std::vector<CacheWay>> &tbl,
                                      unsigned sets, unsigned ways, Addr idx,
                                      Addr tag)
{
    auto &set = tbl[idx % sets];
    for (unsigned w = 0U; w < ways; ++w) {
        if (set[w].valid && set[w].tag == tag) {
            set[w].lru = ++accessClock;
            return true;
        }
    }
    return false;
}

bool
ArrowLakeFrontend::isL1iLineResident(Addr line_pc) const
{
    Addr idx = (line_pc >> 6) & (l1iSets - 1ULL);
    if (l1iHashBits > 0U) {
        const Addr hi_nibble = (line_pc >> 12) & 0xFULL;
        idx ^= (hi_nibble << 2);
        idx &= (l1iSets - 1ULL);
    }
    const Addr tag = line_pc >> 6;
    const auto &set = l1iTable[idx % l1iSets];
    for (unsigned w = 0U; w < l1iWays; ++w) {
        if (set[w].valid && set[w].tag == tag) {
            return true;
        }
    }
    return false;
}

void
ArrowLakeFrontend::poisonDsbWindow(Addr win_pc)
{
    if (!hasDsb) {
        return;
    }
    const Addr tag = win_pc >> 6;
    if (dsbPoisonedWindows.size() >= 16384U) {
        dsbPoisonedWindows.clear();
    }
    dsbPoisonedWindows.insert(tag);
    const unsigned s = static_cast<unsigned>(tag % dsbSets);
    auto &set = dsbTable[s];
    for (unsigned w = 0U; w < dsbWays; ++w) {
        if (set[w].valid && set[w].tag == tag) {
            if (totalDsbUopsResident >= set[w].uops) {
                totalDsbUopsResident -= set[w].uops;
            } else {
                totalDsbUopsResident = 0U;
            }
            set[w].valid = false;
            set[w].uops = 0U;
        }
    }
}

bool
ArrowLakeFrontend::lookupDsbWindow(Addr win_pc, unsigned ops_in_win)
{
    if (!hasDsb || ops_in_win > dsbMaxUopsPerWindow) {
        return false;
    }
    const Addr tag = win_pc >> 6;
    if (dsbPoisonedWindows.count(tag) != 0U) {
        return false;
    }
    const unsigned s = static_cast<unsigned>(tag % dsbSets);
    auto &set = dsbTable[s];
    for (unsigned w = 0U; w < dsbWays; ++w) {
        if (set[w].valid && set[w].tag == tag) {
            set[w].lru = ++accessClock;
            return ops_in_win <= set[w].uops ||
                   totalDsbUopsResident + (ops_in_win - set[w].uops) <=
                       dsbMaxTotalUops;
        }
    }
    return false;
}

void
ArrowLakeFrontend::insertDsbWindow(Addr win_pc, unsigned ops_in_win)
{
    if (!hasDsb || ops_in_win > dsbMaxUopsPerWindow) {
        return;
    }
    const Addr tag = win_pc >> 6;
    if (dsbPoisonedWindows.count(tag) != 0U) {
        return;
    }
    const unsigned s = static_cast<unsigned>(tag % dsbSets);
    auto &set = dsbTable[s];

    auto evict_for_budget = [&](unsigned needed_uops) {
        while (totalDsbUopsResident + needed_uops > dsbMaxTotalUops) {
            unsigned best_s = 0U;
            unsigned best_w = 0U;
            uint64_t best_lru = std::numeric_limits<uint64_t>::max();
            bool found = false;
            for (unsigned si = 0U; si < dsbSets; ++si) {
                for (unsigned wi = 0U; wi < dsbWays; ++wi) {
                    if (dsbTable[si][wi].valid &&
                        dsbTable[si][wi].lru < best_lru) {
                        best_lru = dsbTable[si][wi].lru;
                        best_s = si;
                        best_w = wi;
                        found = true;
                    }
                }
            }
            if (!found) {
                break;
            }
            if (totalDsbUopsResident >= dsbTable[best_s][best_w].uops) {
                totalDsbUopsResident -= dsbTable[best_s][best_w].uops;
            } else {
                totalDsbUopsResident = 0U;
            }
            dsbTable[best_s][best_w].valid = false;
            dsbTable[best_s][best_w].uops = 0U;
        }
    };

    for (unsigned w = 0U; w < dsbWays; ++w) {
        if (set[w].valid && set[w].tag == tag) {
            if (ops_in_win > set[w].uops) {
                const unsigned delta = ops_in_win - set[w].uops;
                evict_for_budget(delta);
                set[w].uops = ops_in_win;
                totalDsbUopsResident += delta;
            }
            set[w].lru = ++accessClock;
            return;
        }
    }

    evict_for_budget(ops_in_win);

    unsigned vic = 0U;
    uint64_t best_lru = set[0].lru;
    for (unsigned w = 0U; w < dsbWays; ++w) {
        if (!set[w].valid) {
            vic = w;
            break;
        }
        if (set[w].lru < best_lru) {
            best_lru = set[w].lru;
            vic = w;
        }
    }
    if (set[vic].valid) {
        if (totalDsbUopsResident >= set[vic].uops) {
            totalDsbUopsResident -= set[vic].uops;
        } else {
            totalDsbUopsResident = 0U;
        }
        set[vic].valid = false;
        set[vic].uops = 0U;
    }
    set[vic].valid = true;
    set[vic].tag = tag;
    set[vic].uops = ops_in_win;
    ++dsbBipCtr;
    const bool insert_mru =
        (dsbBipMruPct >= 100U) ||
        (((dsbBipCtr * 37ULL) % 100ULL) < dsbBipMruPct);
    set[vic].lru = insert_mru ? (++accessClock) : 1ULL;
    totalDsbUopsResident += ops_in_win;
}

unsigned
ArrowLakeFrontend::lookupAndUpdateBtbTier(Addr pc)
{
    if (btbL0Entries > 0U &&
        accessFullyAssoc(btbL0Table, btbL0Entries, pc)) {
        return 0U;
    }
    const Addr l1_idx = (pc >> btbL1SetShift) & (btbL1Sets - 1ULL);
    if (lookupOnlySetAssoc(btbL1Table, btbL1Sets, btbL1Ways, l1_idx, pc)) {
        if (btbL0Entries > 0U) {
            accessFullyAssoc(btbL0Table, btbL0Entries, pc);
        }
        return 1U;
    }
    const Addr l2_idx = (pc >> btbL2SetShift) & (btbL2Sets - 1ULL);
    if (lookupOnlySetAssoc(btbL2Table, btbL2Sets, btbL2Ways, l2_idx, pc)) {
        accessSetAssocBip(btbL1Table, btbL1Sets, btbL1Ways, btbL1BipMruPct,
                          btbL1BipCtr, l1_idx, pc);
        return 2U;
    }
    // BTB miss -> BACLEAR + allocate in L2 / L1 / L0
    accessSetAssocBip(btbL2Table, btbL2Sets, btbL2Ways, 100U, dummyBipCtr,
                      l2_idx, pc);
    accessSetAssocBip(btbL1Table, btbL1Sets, btbL1Ways, btbL1BipMruPct,
                      btbL1BipCtr, l1_idx, pc);
    if (btbL0Entries > 0U) {
        accessFullyAssoc(btbL0Table, btbL0Entries, pc);
    }
    return 3U;
}

void
ArrowLakeFrontend::onFetchInst(ThreadID tid, Addr pc, unsigned inst_bytes,
                               const StaticInstPtr &inst, bool predicted_taken,
                               Addr target_pc)
{
    if (tid >= tstate.size() || !inst) {
        return;
    }
    auto &st = tstate[tid];
    ++st.cycleMacroOps;

    uint8_t b0 = 0U;
    uint8_t b1 = 0U;
    readInstBytes(tid, pc, b0, b1);

    // 1. L1I Cache shadow access
    const Addr line_pc = pc & ~static_cast<Addr>(l1iLineBytes - 1ULL);
    if (!st.hasLastLine || line_pc != st.lastLinePc) {
        st.hasLastLine = true;
        st.lastLinePc = line_pc;
        ++feStats.l1iAccesses;

        Addr idx = (pc >> 6) & (l1iSets - 1ULL);
        if (l1iHashBits > 0U) {
            const Addr hi_nibble = (pc >> 12) & 0xFULL;
            idx ^= (hi_nibble << 2);
            idx &= (l1iSets - 1ULL);
        }
        const bool l1i_hit = accessSetAssocBip(l1iTable, l1iSets, l1iWays,
                                               100U, dummyBipCtr, idx,
                                               line_pc >> 6);
        st.lastL1iHit = l1i_hit;
        if (!l1i_hit) {
            ++feStats.l1iMisses;
            const uint64_t lat_num =
                (st.hasLastMissL1i && idx == st.lastMissL1iIdx)
                    ? l1iConflictMissLatNum
                    : l1iMissLatNum;
            st.cycleL1iStallNum = std::max<uint64_t>(st.cycleL1iStallNum, lat_num);
            st.lastMissL1iIdx = idx;
            st.hasLastMissL1i = true;
        } else if (l1iWayPredEntries > 0U) {
            if (!accessFullyAssoc(l1iWayPredTable, l1iWayPredEntries,
                                  line_pc >> 6)) {
                st.cycleL1iStallNum = std::max<uint64_t>(
                    st.cycleL1iStallNum, static_cast<uint64_t>(l1iWayPredMissNum));
            }
        }
    }

    // 2. L1 iTLB + L2 STLB shadow lookup on page change
    const Addr page = pc >> 12;
    if (!st.hasLastPage || page != st.lastPage) {
        st.hasLastPage = true;
        st.lastPage = page;
        ++feStats.itlbAccesses;

        const Addr itlb_idx =
            (itlbSets == 1U) ? 0ULL : (page & (itlbSets - 1ULL));
        if (accessSetAssocBip(itlbTable, itlbSets, itlbWays, itlbBipMruPct,
                              itlbBipCtr, itlb_idx, page)) {
            st.lastItlbHit = true;
            ++st.consecutiveItlbHits;
        } else {
            st.lastItlbHit = false;
            st.consecutiveItlbHits = 0U;
            const Addr stlb_idx = page % stlbSets;
            if (accessSetAssocBip(stlbTable, stlbSets, stlbWays, 100U,
                                  dummyBipCtr, stlb_idx, page)) {
                ++feStats.itlbStlbHits;
                st.cycleItlbStallNum = std::max<uint64_t>(
                    st.cycleItlbStallNum,
                    static_cast<uint64_t>(stlbHitLat) * 100ULL);
            } else {
                ++feStats.itlbWalks;
                st.cycleItlbStallNum = std::max<uint64_t>(
                    st.cycleItlbStallNum,
                    static_cast<uint64_t>(walkLat) * 100ULL);
            }
        }
    }

    // 3. Macro-fusion check (respects 64B DSB window boundary)
    const bool is_nop =
        (b0 == 0x90U) || (b0 == 0x0FU && b1 == 0x1FU) ||
        (b0 == 0x66U && b1 == 0x90U);
    const bool is_zero_idiom =
        (b0 == 0x31U || b0 == 0x33U) && ((b1 & 0xC0U) == 0xC0U) &&
        (((b1 >> 3) & 7U) == (b1 & 7U));
    const bool is_mov_imm = (b0 >= 0xB8U && b0 <= 0xBFU);
    const bool is_branch = inst->isControl();
    const bool is_rmw_alu =
        inst->isInteger() && !is_branch && !is_nop && !is_zero_idiom &&
        !is_mov_imm && !inst->isLoad() && !inst->isStore();

    bool fused_pair = false;
    if (macroFusion && st.prevWasFuseableAlu && inst->isCondCtrl() &&
        !inst->isUncondCtrl() && pc == st.prevAluEndPc && (pc & 63ULL) != 0ULL) {
        fused_pair = true;
        st.prevWasFuseableAlu = false;
        st.prevAluEndPc = 0ULL;
    } else {
        st.prevWasFuseableAlu = is_rmw_alu;
        st.prevAluEndPc = pc + inst_bytes;
    }

    const unsigned uop_cost = (fused_pair && macroFusionCountsOneUop) ? 0U : 1U;
    if (uop_cost > 0U) {
        ++feStats.uopsIssued;
    }

    // 4. Window / DSB / LSD / MITE classification
    const bool dsb_ok =
        st.lastL1iHit && st.lastItlbHit && (st.consecutiveItlbHits >= 4U);
    const Addr win_pc = pc & ~static_cast<Addr>(dsbWindowBytes - 1ULL);
    if (win_pc != st.currentWindowPc) {
        if (st.currentWindowPc != 0ULL && hasDsb && dsb_ok) {
            insertDsbWindow(st.currentWindowPc, st.currentWindowOps);
        }
        st.currentWindowPc = win_pc;
        st.currentWindowOps = 1U;
    } else {
        ++st.currentWindowOps;
        if (hasDsb && st.currentWindowOps > dsbMaxUopsPerWindow) {
            poisonDsbWindow(win_pc);
        }
    }

    bool served_by_lsd = false;
    bool served_by_dsb = false;

    if (hasLsd && st.lsdLocked) {
        ++feStats.lsdUops;
        served_by_lsd = true;
    } else if (hasDsb && dsb_ok &&
               lookupDsbWindow(win_pc, st.currentWindowOps)) {
        ++feStats.dsbUops;
        served_by_dsb = true;
        st.inDsb = true;
    } else {
        if (hasDsb && st.inDsb && dsb2MitePenalty > 0U) {
            ++feStats.dsb2MiteSwitches;
            feStats.dsb2MitePenCycles += dsb2MitePenalty;
            st.cycleDsb2MiteStallNum +=
                static_cast<uint64_t>(dsb2MitePenalty) * 100ULL;
        }
        st.inDsb = false;
        ++feStats.miteUops;
    }
    st.lastServedByDsb = served_by_dsb;
    st.lastServedByLsd = served_by_lsd;

    // 5. Backward-branch Loop Stream Detector (LSD) tracking
    if (hasLsd) {
        st.currLoopUops += uop_cost;
        if (st.lsdLocked && st.currLoopUops > lsdMaxUops) {
            st.lsdLocked = false;
            st.loopRepeatCount = 0U;
        }
        if (predicted_taken && inst->isCondCtrl() && target_pc < pc) {
            if (!st.loopHasInternalTaken && st.loopBackPc == pc &&
                st.loopTargetPc == target_pc &&
                st.currLoopUops <= lsdMaxUops) {
                ++st.loopRepeatCount;
                if (st.loopRepeatCount >= 2U) {
                    st.lsdLocked = true;
                }
            } else {
                st.loopBackPc = pc;
                st.loopTargetPc = target_pc;
                st.loopRepeatCount = 1U;
                st.lsdLocked = false;
            }
            st.currLoopUops = 0U;
            st.loopHasInternalTaken = false;
        } else if (predicted_taken) {
            st.loopHasInternalTaken = true;
            st.lsdLocked = false;
            st.loopRepeatCount = 0U;
        }
    }

    // 6. Per-cycle resource accounting
    st.cycleUops += uop_cost;
    st.cycleBytes += inst_bytes;
    if (is_rmw_alu) {
        ++st.cycleAluOps;
    }
    if (is_branch) {
        ++st.cycleBranchOps;
        if (inst->isCondCtrl()) {
            ++st.cycleCondBranchOps;
        }
    }
    if (inst_bytes == 1U && !served_by_dsb && !served_by_lsd) {
        ++st.cycle1BOps;
    }
    st.cycleAnyDsbOrLsd |= (served_by_dsb || served_by_lsd);

    // 7. LCP detection on MITE instructions (0x66 + immediate opcode)
    const bool is_lcp =
        (b0 == 0x66U) &&
        (b1 == 0x81U || b1 == 0x05U || b1 == 0x83U ||
         (b1 >= 0xB8U && b1 <= 0xBFU));
    if (is_lcp && !served_by_dsb && !served_by_lsd) {
        if (!lcpBackToBackOnly) {
            feStats.decodeLcp += lcpStatMult;
            st.cyclePredecStallNum += lcpPenaltyNum;
        } else {
            if (st.prevInstWasLcp) {
                st.cyclePredecStallNum += 100ULL;
                ++feStats.decodeLcp;
            } else {
                st.lcpFracAccum += lcpPenaltyNum;
                while (st.lcpFracAccum >= 100U) {
                    st.lcpFracAccum -= 100U;
                    ++st.cycleExtraWholeStalls;
                    ++feStats.decodeLcp;
                }
            }
        }
    }
    st.prevInstWasLcp = is_lcp;

    // 8. Taken-branch BTB tier bubble & BACLEAR resteer penalty
    if (predicted_taken) {
        const unsigned btb_tier = lookupAndUpdateBtbTier(pc);
        st.lastBtbTier = btb_tier;
        st.lastTakenWasCond = inst->isCondCtrl();
        ++st.cycleTakenBranches;

        uint64_t btb_stall_num = 0ULL;
        if (btb_tier >= 3U) {
            ++feStats.baclearCount;
            st.cycleHasBaclear = true;
            btb_stall_num = static_cast<uint64_t>(baClearLat) * 100ULL;
        } else if (btb_tier == 0U) {
            btb_stall_num = takenL0LatNum;
        } else if (btb_tier == 1U) {
            btb_stall_num = takenL1LatNum;
        } else {
            btb_stall_num = takenL2LatNum;
        }

        if (!served_by_lsd && inst->isCondCtrl() && target_pc < pc &&
            takenLoopBackLatNum > 0U && st.cycleMacroOps > 1U) {
            st.cycleBtbStallNum += takenLoopBackLatNum;
            st.cycleLoopBackBubble = true;
        } else {
            st.cycleBtbStallNum =
                std::max<uint64_t>(st.cycleBtbStallNum, btb_stall_num);
        }
    }
}

bool
ArrowLakeFrontend::tryDsbStreamTarget(ThreadID tid, Addr target_pc,
                                        uint8_t *fetch_buf,
                                        unsigned fetch_buf_size,
                                        Addr &fetch_buf_pc,
                                        bool &fetch_buf_valid)
{
    if (tid >= tstate.size() || !hasDsb || dsbMaxTakenPerCycle <= 1U ||
        fetch_buf == nullptr || fetch_buf_size < 64U) {
        return false;
    }
    const auto &st = tstate[tid];
    const bool can_lsd_stream =
        st.lastServedByLsd && (st.cycleTakenBranches < dsbMaxTakenPerCycle);
    const bool can_dsb_stream =
        st.lastServedByDsb && !st.lastTakenWasCond && st.lastBtbTier == 0U &&
        (st.cycleTakenBranches < dsbMaxTakenPerCycle);
    if (!can_lsd_stream && !can_dsb_stream) {
        return false;
    }
    if (cycleBudgetExhausted(tid)) {
        return false;
    }
    if (st.cycleL1iStallNum > 0ULL || st.cycleItlbStallNum > 0ULL ||
        st.cycleBtbStallNum > 0ULL || st.cyclePredecStallNum > 0ULL ||
        st.cycleDsb2MiteStallNum > 0ULL || st.cycleExtraWholeStalls > 0ULL) {
        return false;
    }
    const Addr target_line = target_pc & ~63ULL;
    const auto it = knownLineBytes.find(target_line);
    if (it == knownLineBytes.end()) {
        return false;
    }
    std::memcpy(fetch_buf, it->second.data(), 64ULL);
    fetch_buf_pc = target_line;
    fetch_buf_valid = true;
    return true;
}

bool
ArrowLakeFrontend::trySeqLineContinue(ThreadID tid, Addr next_line_pc,
                                      uint8_t *fetch_buf,
                                      unsigned fetch_buf_size,
                                      Addr &fetch_buf_pc,
                                      bool &fetch_buf_valid)
{
    if (tid >= tstate.size() || fetch_buf == nullptr || fetch_buf_size < 64U) {
        return false;
    }
    if (cycleBudgetExhausted(tid)) {
        return false;
    }
    const auto &st = tstate[tid];
    if (st.cycleL1iStallNum > 0ULL || st.cycleItlbStallNum > 0ULL ||
        st.cycleBtbStallNum > 0ULL || st.cyclePredecStallNum > 0ULL ||
        st.cycleDsb2MiteStallNum > 0ULL || st.cycleExtraWholeStalls > 0ULL) {
        return false;
    }
    const Addr next_line = next_line_pc & ~63ULL;
    if (!isL1iLineResident(next_line)) {
        return false;
    }
    const auto it = knownLineBytes.find(next_line);
    if (it == knownLineBytes.end()) {
        return false;
    }
    std::memcpy(fetch_buf, it->second.data(), 64ULL);
    fetch_buf_pc = next_line;
    fetch_buf_valid = true;
    return true;
}

bool
ArrowLakeFrontend::isZeroIdiomPC(ThreadID tid, Addr pc) const
{
    uint8_t b0 = 0U;
    uint8_t b1 = 0U;
    readInstBytes(tid, pc, b0, b1);
    return (b0 == 0x31U || b0 == 0x33U) && ((b1 & 0xC0U) == 0xC0U) &&
           (((b1 >> 3) & 7U) == (b1 & 7U));
}

bool
ArrowLakeFrontend::cycleBudgetExhausted(ThreadID tid) const
{
    if (tid >= tstate.size()) {
        return false;
    }
    const auto &st = tstate[tid];
    const unsigned uop_cap = st.cycleAnyDsbOrLsd ? dsbWidth : miteWidth;
    if (st.cycleUops >= uop_cap) {
        return true;
    }
    if (st.cycleAluOps >= st.cycleAluLimit) {
        return true;
    }
    if (st.cycleCondBranchOps >= branchWidth) {
        return true;
    }
    if (!st.cycleAnyDsbOrLsd && miteFetchBytes > 0U &&
        st.cycleBytes >= miteFetchBytes) {
        return true;
    }
    if (!st.cycleAnyDsbOrLsd && mite1BWidthNum > 0U &&
        st.cycle1BOps >= st.cycle1BLimit) {
        return true;
    }
    return false;
}

void
ArrowLakeFrontend::endFetchCycle(ThreadID tid)
{
    if (tid >= tstate.size()) {
        return;
    }
    auto &st = tstate[tid];
    if (st.cycleMacroOps == 0U) {
        return;
    }

    ++st.blockDecodeCycles;
    if (st.cycleAluOps >= st.cycleAluLimit && (aluWidthNum % 100U) > 0U) {
        st.aluFracAccum = (st.aluFracAccum + (aluWidthNum % 100U)) % 100U;
    }
    if (!st.cycleAnyDsbOrLsd && mite1BWidthNum > 0U &&
        st.cycle1BOps >= st.cycle1BLimit && (mite1BWidthNum % 100U) > 0U) {
        st.oneBFracAccum =
            (st.oneBFracAccum + (mite1BWidthNum % 100U)) % 100U;
    }

    uint64_t effective_btb_stall = st.cycleBtbStallNum;
    if (st.cycleTakenBranches > 0U && !st.cycleHasBaclear &&
        !st.cycleLoopBackBubble && st.blockDecodeCycles > 1ULL) {
        const uint64_t hidden = (st.blockDecodeCycles - 1ULL) * 100ULL;
        effective_btb_stall = (effective_btb_stall > hidden)
                                  ? (effective_btb_stall - hidden)
                                  : 0ULL;
    }
    if (st.cycleTakenBranches > 0U) {
        st.blockDecodeCycles = 0ULL;
    }

    uint64_t fe_stall_num = 0ULL;
    if (btbOverlapsL1iMiss) {
        fe_stall_num = std::max<uint64_t>(
            {st.cycleL1iStallNum, st.cycleItlbStallNum, effective_btb_stall});
    } else {
        fe_stall_num = std::max<uint64_t>(
            st.cycleItlbStallNum, st.cycleL1iStallNum + effective_btb_stall);
    }

    const uint64_t total_stall_num =
        fe_stall_num + st.cyclePredecStallNum + st.cycleDsb2MiteStallNum;
    st.stallFracAccum += total_stall_num;
    const uint64_t whole =
        (st.stallFracAccum / 100ULL) + st.cycleExtraWholeStalls;
    st.stallFracAccum %= 100ULL;
    if (whole > 0ULL) {
        st.pendingStallCycles += whole;
        feStats.injectedStallCycles += whole;
    }
}

ArrowLakeFrontend::FeStats::FeStats(statistics::Group *parent)
    : statistics::Group(parent),
      ADD_STAT(l1iAccesses, statistics::units::Count::get(),
               "Shadow L1I cache-line accesses"),
      ADD_STAT(l1iMisses, statistics::units::Count::get(),
               "Shadow L1I cache-line misses"),
      ADD_STAT(itlbAccesses, statistics::units::Count::get(),
               "Shadow L1 iTLB page accesses"),
      ADD_STAT(itlbStlbHits, statistics::units::Count::get(),
               "Shadow L1 iTLB misses hitting STLB"),
      ADD_STAT(itlbWalks, statistics::units::Count::get(),
               "Shadow STLB misses triggering page walks"),
      ADD_STAT(dsbUops, statistics::units::Count::get(),
               "Uops delivered from DSB"),
      ADD_STAT(miteUops, statistics::units::Count::get(),
               "Uops delivered from MITE legacy decode"),
      ADD_STAT(lsdUops, statistics::units::Count::get(),
               "Uops delivered from LSD"),
      ADD_STAT(dsb2MiteSwitches, statistics::units::Count::get(),
               "DSB to MITE switch events"),
      ADD_STAT(dsb2MitePenCycles, statistics::units::Count::get(),
               "DSB to MITE switch penalty cycles"),
      ADD_STAT(decodeLcp, statistics::units::Count::get(),
               "Length-changing prefix stalls in MITE"),
      ADD_STAT(uopsIssued, statistics::units::Count::get(),
               "Frontend-accounted uops issued"),
      ADD_STAT(baclearCount, statistics::units::Count::get(),
               "Frontend BACLEAR events"),
      ADD_STAT(injectedStallCycles, statistics::units::Count::get(),
               "Cycle stalls injected into O3 Fetch by ArrowLakeFrontend")
{}

} // namespace o3
} // namespace gem5
