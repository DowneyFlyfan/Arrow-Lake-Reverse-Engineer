#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="${ROOT_DIR}/gem5_bpu"
GEM5_PRED_DIR="${ROOT_DIR}/.cache/gem5/src/cpu/pred"

if [[ ! -d "${GEM5_PRED_DIR}" ]]; then
    echo "Error: ${GEM5_PRED_DIR} not found. Clone gem5 into .cache/gem5 first." >&2
    exit 1
fi

cp "${SRC_DIR}/arrow_lake_bpu.h" "${GEM5_PRED_DIR}/arrow_lake_bpu.hh"
cp "${SRC_DIR}/arrow_lake_bpu.cc" "${GEM5_PRED_DIR}/arrow_lake_bpu.cc"
cp "${SRC_DIR}/ArrowLakeBP.py" "${GEM5_PRED_DIR}/ArrowLakeBP.py"

python3 - "${GEM5_PRED_DIR}" <<'PY'
import pathlib
import sys

pred = pathlib.Path(sys.argv[1])

def patch_once(path: pathlib.Path, marker: str, old: str, new: str):
    text = path.read_text()
    if marker in text:
        return
    if old not in text:
        raise RuntimeError(f"Expected anchor not found in {path}:\n{old}")
    path.write_text(text.replace(old, new, 1))

# 1. SConscript: register ArrowLakeBP.py and arrow_lake_bpu.cc
patch_once(
    pred / "SConscript",
    "ArrowLakeBP.py",
    "Source('multi_level_btb.cc')",
    """Source('multi_level_btb.cc')
SimObject('ArrowLakeBP.py',
    sim_objects=[
        'ArrowLakeBTB',
        'ArrowLakeCondPred',
        'ArrowLakeIndirectPred',
    ])
Source('arrow_lake_bpu.cc')""",
)

# 2. BranchPredictor.py: fallbackOnEmpty (RAS) and ignoreCallZero (BPredUnit)
patch_once(
    pred / "BranchPredictor.py",
    "fallbackOnEmpty",
    '    numEntries = Param.Unsigned(16, "Number of RAS entries")',
    '    numEntries = Param.Unsigned(16, "Number of RAS entries")\n'
    '    fallbackOnEmpty = Param.Bool(\n'
    '        False, "Return nullptr on empty/underflow RAS pop to fall back to BTB"\n'
    '    )\n'
    '    foldRecursion = Param.Bool(\n'
    '        False, "Fold consecutive identical return PCs (recursion counter)"\n'
    '    )',
)

patch_once(
    pred / "BranchPredictor.py",
    "foldSquashSlip",
    '    foldRecursion = Param.Bool(\n'
    '        False, "Fold consecutive identical return PCs (recursion counter)"\n'
    '    )',
    '    foldRecursion = Param.Bool(\n'
    '        False, "Fold consecutive identical return PCs (recursion counter)"\n'
    '    )\n'
    '    foldSquashSlip = Param.Unsigned(\n'
    '        0,\n'
    '        "Slip 1 folded recursion count per N squashed overflow pushes",\n'
    '    )',
)

patch_once(
    pred / "BranchPredictor.py",
    "foldSpecPushSlip",
    '    foldSquashSlip = Param.Unsigned(\n'
    '        0,\n'
    '        "Slip 1 folded recursion count per N squashed overflow pushes",\n'
    '    )',
    '    foldSquashSlip = Param.Unsigned(\n'
    '        0,\n'
    '        "Slip 1 folded recursion count per N squashed overflow pushes",\n'
    '    )\n'
    '    foldSpecPushSlip = Param.Unsigned(\n'
    '        0,\n'
    '        "Slip 1 folded recursion count per N squashed folded pushes when repeatCounts > 0",\n'
    '    )',
)

patch_once(
    pred / "BranchPredictor.py",
    "ignoreCallZero",
    '    takenOnlyHistory = Param.Bool(',
    '    ignoreCallZero = Param.Bool(\n'
    '        False, "Suppress RAS push on call +0 (target == fallthrough PC)"\n'
    '    )\n'
    '    takenOnlyHistory = Param.Bool(',
)

# 3. ras.hh / ras.cc: fallbackOnEmpty and foldRecursion
patch_once(
    pred / "ras.hh",
    "repeatCounts",
    "      std::vector<std::unique_ptr<PCStateBase>> addrStack;",
    "      std::vector<std::unique_ptr<PCStateBase>> addrStack;\n"
    "      std::vector<uint8_t> repeatCounts;",
)

patch_once(
    pred / "ras.hh",
    "wasFoldedPush",
    "        bool pushed = false;\n        bool poped = false;",
    "        bool pushed = false;\n        bool poped = false;\n"
    "        bool wasFoldedPush = false;\n        bool wasFoldedPop = false;",
)

patch_once(
    pred / "ras.hh",
    "fallbackOnEmpty",
    "    /** The number of threads */\n    unsigned numThreads;",
    "    /** The number of threads */\n    unsigned numThreads;\n"
    "    /** Return nullptr instead of stale stack entry when empty. */\n"
    "    bool fallbackOnEmpty;\n"
    "    /** Fold consecutive identical return PCs (recursion counter). */\n"
    "    bool foldRecursion;",
)

patch_once(
    pred / "ras.hh",
    "foldSquashSlip",
    "    /** Fold consecutive identical return PCs (recursion counter). */\n"
    "    bool foldRecursion;",
    "    /** Fold consecutive identical return PCs (recursion counter). */\n"
    "    bool foldRecursion;\n"
    "    /** Slip period on squashed overflow pushes (0=disabled). */\n"
    "    unsigned foldSquashSlip;\n"
    "    uint64_t foldSlipCtr = 0;",
)

patch_once(
    pred / "ras.hh",
    "foldSpecPushSlip",
    "    unsigned foldSquashSlip;\n"
    "    uint64_t foldSlipCtr = 0;",
    "    unsigned foldSquashSlip;\n"
    "    uint64_t foldSlipCtr = 0;\n"
    "    unsigned foldSpecPushSlip;\n"
    "    uint64_t foldSpecSlipCtr = 0;",
)

patch_once(
    pred / "ras.cc",
    "repeatCounts.assign",
    "    addrStack.resize(numEntries);",
    "    addrStack.resize(numEntries);\n    repeatCounts.assign(numEntries, 0);",
)
ras_cc_path = pred / "ras.cc"
ras_cc_lines = ras_cc_path.read_text().splitlines(keepends=True)
cleaned_lines = []
seen_rc_assign = False
for ln in ras_cc_lines:
    if "repeatCounts.assign(numEntries, 0);" in ln:
        if seen_rc_assign:
            continue
        seen_rc_assign = True
    cleaned_lines.append(ln)
ras_cc_path.write_text("".join(cleaned_lines))

patch_once(
    pred / "ras.cc",
    "repeatCounts.begin",
    "    usedEntries = 0;\n    tos = 0;",
    "    usedEntries = 0;\n    tos = 0;\n"
    "    std::fill(repeatCounts.begin(), repeatCounts.end(), 0);",
)

patch_once(
    pred / "ras.cc",
    "repeatCounts[tos] = 0;",
    "    set(addrStack[tos], return_addr);",
    "    set(addrStack[tos], return_addr);\n    repeatCounts[tos] = 0;",
)

patch_once(
    pred / "ras.cc",
    "fallbackOnEmpty(p.fallbackOnEmpty)",
    "      numThreads(p.numThreads),\n      stats(this)",
    "      numThreads(p.numThreads),\n"
    "      fallbackOnEmpty(p.fallbackOnEmpty),\n"
    "      foldRecursion(p.foldRecursion),\n"
    "      stats(this)",
)

patch_once(
    pred / "ras.cc",
    "foldSquashSlip(p.foldSquashSlip)",
    "      fallbackOnEmpty(p.fallbackOnEmpty),\n"
    "      foldRecursion(p.foldRecursion),\n"
    "      stats(this)",
    "      fallbackOnEmpty(p.fallbackOnEmpty),\n"
    "      foldRecursion(p.foldRecursion),\n"
    "      foldSquashSlip(p.foldSquashSlip),\n"
    "      stats(this)",
)

patch_once(
    pred / "ras.cc",
    "foldSpecPushSlip(p.foldSpecPushSlip)",
    "      foldSquashSlip(p.foldSquashSlip),\n"
    "      stats(this)",
    "      foldSquashSlip(p.foldSquashSlip),\n"
    "      foldSpecPushSlip(p.foldSpecPushSlip),\n"
    "      stats(this)",
)

patch_once(
    pred / "ras.cc",
    "wasFoldedPush = true",
    """    RASHistory *history = static_cast<RASHistory*>(ras_history);
    stats.pushes++;
    history->pushed = true;""",
    """    RASHistory *history = static_cast<RASHistory*>(ras_history);
    stats.pushes++;
    if (foldRecursion && !addrStacks[tid].empty() &&
        addrStacks[tid].top() != nullptr &&
        addrStacks[tid].top()->instAddr() == pc.instAddr() &&
        addrStacks[tid].repeatCounts[addrStacks[tid].tos] < 15) {
        if (foldSpecPushSlip > 0 &&
            addrStacks[tid].repeatCounts[addrStacks[tid].tos] == 1 &&
            foldSpecSlipCtr >= foldSpecPushSlip) {
            foldSpecSlipCtr -= foldSpecPushSlip;
            return;
        }
        ++addrStacks[tid].repeatCounts[addrStacks[tid].tos];
        history->wasFoldedPush = true;
        return;
    }
    history->pushed = true;""",
)

patch_once(
    pred / "ras.cc",
    "if (fallbackOnEmpty && addrStacks[tid].empty())",
    """const PCStateBase*
ReturnAddrStack::pop(ThreadID tid, void * &ras_history)
{
    // Note: The RAS may be both popped and pushed to
    //       support coroutines.
    if (ras_history == nullptr) {
        makeRASHistory(ras_history);
    }
    RASHistory *history = static_cast<RASHistory*>(ras_history);
    stats.pops++;

    history->poped = true;
    history->tos = addrStacks[tid].tos;""",
    """const PCStateBase*
ReturnAddrStack::pop(ThreadID tid, void * &ras_history)
{
    if (fallbackOnEmpty && addrStacks[tid].empty()) {
        stats.pops++;
        return nullptr;
    }

    // Note: The RAS may be both popped and pushed to
    //       support coroutines.
    if (ras_history == nullptr) {
        makeRASHistory(ras_history);
    }
    RASHistory *history = static_cast<RASHistory*>(ras_history);
    stats.pops++;

    if (foldRecursion && !addrStacks[tid].empty() &&
        addrStacks[tid].repeatCounts[addrStacks[tid].tos] > 0) {
        --addrStacks[tid].repeatCounts[addrStacks[tid].tos];
        history->wasFoldedPop = true;
        history->tos = addrStacks[tid].tos;
        set(history->ras_entry, addrStacks[tid].top());
        return history->ras_entry.get();
    }

    history->poped = true;
    history->tos = addrStacks[tid].tos;""",
)

patch_once(
    pred / "ras.cc",
    "if (history->wasFoldedPop)",
    """    if (history->pushed) {
        stats.pops++;""",
    """    if (history->wasFoldedPush) {
        auto &st = addrStacks[tid];
        if (!st.empty() && st.repeatCounts[st.tos] > 0) {
            --st.repeatCounts[st.tos];
        }
    }
    if (history->wasFoldedPop) {
        auto &st = addrStacks[tid];
        if (!st.empty() && st.repeatCounts[st.tos] < 15) {
            ++st.repeatCounts[st.tos];
        }
    }
    if (history->pushed) {
        stats.pops++;""",
)

patch_once(
    pred / "ras.cc",
    "foldSlipCtr",
    """    if (history->pushed) {
        stats.pops++;
        addrStacks[tid].pop();""",
    """    if (history->pushed) {
        stats.pops++;
        addrStacks[tid].pop();
        if (foldRecursion && foldSquashSlip > 0 &&
            !addrStacks[tid].empty() &&
            addrStacks[tid].repeatCounts[addrStacks[tid].tos] == 15) {
            if (foldSquashSlip >= 100U) {
                foldSlipCtr += 100ULL;
                if (foldSlipCtr >= foldSquashSlip) {
                    foldSlipCtr -= foldSquashSlip;
                    --addrStacks[tid].repeatCounts[addrStacks[tid].tos];
                }
            } else if ((++foldSlipCtr % foldSquashSlip) == 0) {
                --addrStacks[tid].repeatCounts[addrStacks[tid].tos];
            }
        } else if (foldRecursion && foldSpecPushSlip > 0) {
            ++foldSpecSlipCtr;
        }""",
)

# 4. bpred_unit.hh / bpred_unit.cc: ignoreCallZero
patch_once(
    pred / "bpred_unit.hh",
    "ignoreCallZero",
    "    /** Number of bits to shift instructions by for predictor addresses. */\n"
    "    const unsigned instShiftAmt;",
    "    /** Suppress RAS push on call +0 (target == fallthrough PC). */\n"
    "    const bool ignoreCallZero;\n\n"
    "    /** Number of bits to shift instructions by for predictor addresses. */\n"
    "    const unsigned instShiftAmt;",
)

patch_once(
    pred / "bpred_unit.cc",
    "ignoreCallZero(params.ignoreCallZero)",
    "      updateBTBAtSquash(params.updateBTBAtSquash),\n"
    "      instShiftAmt(params.instShiftAmt),",
    "      updateBTBAtSquash(params.updateBTBAtSquash),\n"
    "      ignoreCallZero(params.ignoreCallZero),\n"
    "      instShiftAmt(params.instShiftAmt),",
)

patch_once(
    pred / "bpred_unit.cc",
    "is_call_zero_pred",
    """        if (inst->isCall()) {
            // In case of a call build the return address and
            // push it to the RAS.
            auto return_addr = inst->buildRetPC(pc, pc);
            ras->push(tid, *return_addr, hist->rasHistory);""",
    """        if (inst->isCall()) {
            // In case of a call build the return address and
            // push it to the RAS.
            auto return_addr = inst->buildRetPC(pc, pc);
            const bool is_call_zero_pred =
                ignoreCallZero && hist->btbHit && btb_target &&
                (btb_target->instAddr() == return_addr->instAddr());
            if (!is_call_zero_pred) {
                ras->push(tid, *return_addr, hist->rasHistory);
            }""",
)

patch_once(
    pred / "bpred_unit.cc",
    "is_call_zero_squash",
    """                    ras->push(tid, *return_addr, hist->rasHistory);""",
    """                    const bool is_call_zero_squash =
                        ignoreCallZero &&
                        (corr_target.instAddr() == return_addr->instAddr());
                    if (!is_call_zero_squash) {
                        ras->push(tid, *return_addr, hist->rasHistory);
                    }""",
)

# 5. bpred_unit.cc: x86 decode detects Return after BTB miss (BACLEAR + RSB pop)
patch_once(
    pred / "bpred_unit.cc",
    "decode_ret_on_btb_miss",
    """        else if (inst->isReturn()) {

            // If it's a return from a function call, then look up the
            // RETURN address in the RAS.
            const PCStateBase *return_addr = ras->pop(tid, hist->rasHistory);
            if (return_addr) {

                // Set the target to the return address
                set(hist->target, *return_addr);
                hist->targetProvider = TargetProvider::RAS;

                DPRINTF(Branch, "[tid:%i] [sn:%llu] Instr. %s is a "
                        "return, RAS poped return addr: %s\\n",
                        tid, seqNum, pc, *hist->target);
            }
        }
    }""",
    """        else if (inst->isReturn()) {

            // If it's a return from a function call, then look up the
            // RETURN address in the RAS.
            const PCStateBase *return_addr = ras->pop(tid, hist->rasHistory);
            if (return_addr) {

                // Set the target to the return address
                set(hist->target, *return_addr);
                hist->targetProvider = TargetProvider::RAS;

                DPRINTF(Branch, "[tid:%i] [sn:%llu] Instr. %s is a "
                        "return, RAS poped return addr: %s\\n",
                        tid, seqNum, pc, *hist->target);
            }
        }
    } else if (ras && inst->isReturn() && ignoreCallZero) {
        // decode_ret_on_btb_miss: x86 decoder identifies `ret` after BTB miss
        stats.earlyResteers[tid][brType]++;
        const PCStateBase *return_addr = ras->pop(tid, hist->rasHistory);
        if (return_addr) {
            set(hist->target, *return_addr);
            hist->targetProvider = TargetProvider::RAS;
        }
    }""",
)

patch_once(
    pred / "bpred_unit.cc",
    "commit_btb_on_ret_miss",
    """    // Correct BTB (at commit) -------------------------------------
    // Update the BTB for all committed taken branches.
    if (hist->actuallyTaken && !updateBTBAtSquash) { updateBTB(tid, hist); }""",
    """    // Correct BTB (at commit) -------------------------------------
    if (btb && hist->target) {
        btb->commitBranch(tid, hist->pc, *hist->target, hist->type,
                          hist->actuallyTaken,
                          hist->targetProvider == TargetProvider::BTB);
    }
    // Update the BTB for all committed taken branches.
    if (hist->actuallyTaken &&
        (!updateBTBAtSquash ||
         (!hist->btbHit && !hist->mispredict &&
          hist->type == BranchType::Return))) {
        // commit_btb_on_ret_miss
        updateBTB(tid, hist);
    }""",
)

# 6. btb.hh / bpred_unit.cc: notify BTB of committed branches for far-target decay
patch_once(
    pred / "btb.hh",
    "commitBranch(",
    """    virtual void incorrectTarget(Addr inst_pc,
                                  BranchType type = BranchType::NoBranch)
    {
      stats.mispredict[type]++;
    }""",
    """    virtual void commitBranch(ThreadID tid, Addr inst_pc,
                              const PCStateBase &target_pc,
                              BranchType type, bool taken, bool used_btb)
    {}

    /** Update BTB statistics
     */
    virtual void incorrectTarget(Addr inst_pc,
                                  BranchType type = BranchType::NoBranch)
    {
      stats.mispredict[type]++;
    }""",
)

patch_once(
    pred / "bpred_unit.cc",
    "btb->commitBranch(",
    """    if (ras) {
        ras->commit(tid, hist->mispredict,
                         hist->type,
                         hist->rasHistory);
    }""",
    """    if (ras) {
        ras->commit(tid, hist->mispredict,
                         hist->type,
                         hist->rasHistory);
    }

    if (btb && hist->target) {
        btb->commitBranch(tid, hist->pc, *hist->target, hist->type,
                          hist->actuallyTaken,
                          hist->targetProvider == TargetProvider::BTB);
    }""",
)

print("Integrated ArrowLake BPU sources into", pred)
PY

GEM5_O3_DIR="${ROOT_DIR}/.cache/gem5/src/cpu/o3"
cp "${SRC_DIR}/arrow_lake_frontend.h" "${GEM5_O3_DIR}/arrow_lake_frontend.hh"
cp "${SRC_DIR}/arrow_lake_frontend.cc" "${GEM5_O3_DIR}/arrow_lake_frontend.cc"
cp "${SRC_DIR}/ArrowLakeFrontend.py" "${GEM5_O3_DIR}/ArrowLakeFrontend.py"

if ! grep -q "arrow_lake_frontend_seq_line" "${GEM5_O3_DIR}/fetch.cc"; then
    git -C "${ROOT_DIR}/.cache/gem5" checkout -- src/cpu/o3/fetch.cc
fi

python3 - "${GEM5_O3_DIR}" <<'PY2'
import pathlib
import sys

o3 = pathlib.Path(sys.argv[1])

def patch_once(path: pathlib.Path, marker: str, old: str, new: str):
    text = path.read_text()
    if marker in text:
        return
    if old not in text:
        raise RuntimeError(f"Expected anchor not found in {path}:\n{old}")
    path.write_text(text.replace(old, new, 1))

# 1. cpu/o3/SConscript
patch_once(
    o3 / "SConscript",
    "ArrowLakeFrontend.py",
    "    SimObject('BaseO3CPU.py', sim_objects=['BaseO3CPU'])",
    """    SimObject('ArrowLakeFrontend.py', sim_objects=['ArrowLakeFrontend'])
    SimObject('BaseO3CPU.py', sim_objects=['BaseO3CPU'])
    Source('arrow_lake_frontend.cc')""",
)

# 2. cpu/o3/BaseO3CPU.py
patch_once(
    o3 / "BaseO3CPU.py",
    "arrowLakeFrontend",
    """    branchPred = Param.BranchPredictor(
        BranchPredictor(
            conditionalBranchPred=TournamentBP(numThreads=Parent.numThreads)
        ),
        "Branch Predictor",
    )""",
    """    branchPred = Param.BranchPredictor(
        BranchPredictor(
            conditionalBranchPred=TournamentBP(numThreads=Parent.numThreads)
        ),
        "Branch Predictor",
    )
    arrowLakeFrontend = Param.ArrowLakeFrontend(
        NULL, "Optional Arrow Lake instruction frontend model"
    )""",
)

# 3. cpu/o3/cpu.hh & cpu/o3/cpu.cc
patch_once(
    o3 / "cpu.hh",
    "arrow_lake_frontend.hh",
    '#include "cpu/o3/bac.hh"',
    '#include "cpu/o3/arrow_lake_frontend.hh"\n#include "cpu/o3/bac.hh"',
)

patch_once(
    o3 / "cpu.hh",
    "arrowLakeFrontend;",
    "    BaseMMU *mmu;",
    "    BaseMMU *mmu;\n    ArrowLakeFrontend *arrowLakeFrontend;",
)

patch_once(
    o3 / "cpu.cc",
    "arrowLakeFrontend(params.arrowLakeFrontend)",
    "      mmu(params.mmu),",
    "      mmu(params.mmu),\n      arrowLakeFrontend(params.arrowLakeFrontend),",
)

# 4. cpu/o3/fetch.cc: stall pacing, squash reset, and per-inst frontend hook
patch_once(
    o3 / "fetch.cc",
    "arrow_lake_frontend_squash",
    "    decoder[tid]->reset();",
    "    decoder[tid]->reset();\n    if (cpu->arrowLakeFrontend) {\n        cpu->arrowLakeFrontend->squashThread(tid);\n    } /* arrow_lake_frontend_squash */",
)

patch_once(
    o3 / "fetch.cc",
    "arrow_lake_frontend_tick",
    """    for (threadFetched = 0; threadFetched < numFetchingThreads;
         threadFetched++) {
        // Fetch each of the actively fetching threads.
        fetch(status_change);
    }""",
    """    /* arrow_lake_frontend_tick */
    for (ThreadID atid : *activeThreads) {
        if (cpu->arrowLakeFrontend &&
            cpu->arrowLakeFrontend->hasPendingStall(atid)) {
            wroteToTimeBuffer = true;
        }
    }
    for (threadFetched = 0; threadFetched < numFetchingThreads;
         threadFetched++) {
        // Fetch each of the actively fetching threads.
        fetch(status_change);
    }""",
)

patch_once(
    o3 / "fetch.cc",
    "arrow_lake_frontend_stall",
    """    if (tid == InvalidThreadID) {
        // Breaks looping condition in tick()
        threadFetched = numFetchingThreads;

        if (numThreads == 1) {  // @todo Per-thread stats
            profileStall(0);
        }

        return;
    }""",
    """    if (tid == InvalidThreadID) {
        // Breaks looping condition in tick()
        threadFetched = numFetchingThreads;

        if (numThreads == 1) {  // @todo Per-thread stats
            profileStall(0);
        }

        return;
    }

    /* arrow_lake_frontend_stall */
    if (cpu->arrowLakeFrontend) {
        if (cpu->arrowLakeFrontend->consumeFetchStall(tid)) {
            return;
        }
        cpu->arrowLakeFrontend->beginFetchCycle(tid);
    }""",
)

patch_once(
    o3 / "fetch.cc",
    "arrow_lake_frontend_budget",
    """    while (numInst < fetchWidth && fetchQueue[tid].size() < fetchQueueSize
           && !predictedBranch && !quiesce) {""",
    """    /* arrow_lake_frontend_budget */
    while (numInst < fetchWidth && fetchQueue[tid].size() < fetchQueueSize
           && !predictedBranch && !quiesce
           && !(cpu->arrowLakeFrontend &&
                cpu->arrowLakeFrontend->cycleBudgetExhausted(tid))) {""",
)

patch_once(
    o3 / "fetch.cc",
    "arrow_lake_frontend_seq_line",
    """        if (needMem) {
            // If buffer is no longer valid or fetchAddr has moved to point
            // to the next cache block then start fetch from icache.
            if (!fetchBufferValid[tid] ||
                fetchBufferBlockPC != fetchBufferPC[tid])
                break;""",
    """        if (needMem) {
            /* arrow_lake_frontend_seq_line */
            if (cpu->arrowLakeFrontend && !FullSystem && !decoupledFrontEnd &&
                (!fetchBufferValid[tid] ||
                 fetchBufferBlockPC != fetchBufferPC[tid] ||
                 blkOffset >= numInsts)) {
                if (cpu->arrowLakeFrontend->trySeqLineContinue(
                        tid, fetchBufferBlockPC, fetchBuffer[tid],
                        fetchBufferSize, fetchBufferPC[tid],
                        fetchBufferValid[tid])) {
                    blkOffset = (fetchAddr - fetchBufferPC[tid]) / instSize;
                }
            }
            // If buffer is no longer valid or fetchAddr has moved to point
            // to the next cache block then start fetch from icache.
            if (!fetchBufferValid[tid] ||
                fetchBufferBlockPC != fetchBufferPC[tid])
                break;""",
)

patch_once(
    o3 / "fetch.cc",
    "arrow_lake_frontend_line",
    """            if (blkOffset >= numInsts) {
                // We need to process more memory, but we've run out of the
                // current block.
                break;
            }""",
    """            if (blkOffset >= numInsts) {
                // We need to process more memory, but we've run out of the
                // current block.
                break;
            }

            /* arrow_lake_frontend_line */
            if (cpu->arrowLakeFrontend && fetchBufferValid[tid]) {
                cpu->arrowLakeFrontend->recordFetchLine(
                    tid, fetchBufferPC[tid], fetchBuffer[tid],
                    fetchBufferSize);
            }""",
)

patch_once(
    o3 / "fetch.cc",
    "arrow_lake_frontend_on_inst",
    """            // Get the next PC from the BAC stage.
            predictedBranch |= bac->updatePC(instruction, *next_pc, curFT);""",
    """            // Get the next PC from the BAC stage.
            predictedBranch |= bac->updatePC(instruction, *next_pc, curFT);

            /* arrow_lake_frontend_on_inst */
            if (cpu->arrowLakeFrontend &&
                (!staticInst->isMicroop() || staticInst->isLastMicroop())) {
                const Addr inst_pc = this_pc.instAddr();
                if (fetchBufferValid[tid]) {
                    cpu->arrowLakeFrontend->recordFetchLine(
                        tid, fetchBufferPC[tid], fetchBuffer[tid],
                        fetchBufferSize);
                }
                const unsigned ibytes =
                    (!predictedBranch && next_pc->instAddr() > inst_pc &&
                     next_pc->instAddr() - inst_pc <= 15)
                        ? static_cast<unsigned>(next_pc->instAddr() - inst_pc)
                        : ((!inRom && staticInst->size() > 0 &&
                            staticInst->size() <= 15)
                               ? static_cast<unsigned>(staticInst->size())
                               : 5U);
                cpu->arrowLakeFrontend->onFetchInst(
                    tid, inst_pc, ibytes, staticInst,
                    predictedBranch, next_pc->instAddr());
                if (predictedBranch && !FullSystem && !decoupledFrontEnd &&
                    cpu->arrowLakeFrontend->tryDsbStreamTarget(
                        tid, next_pc->instAddr(), fetchBuffer[tid],
                        fetchBufferSize, fetchBufferPC[tid],
                        fetchBufferValid[tid])) {
                    decoder[tid]->reset();
                    predictedBranch = false;
                }
            }""",
)

patch_once(
    o3 / "fetch.cc",
    "arrow_lake_frontend_end_cycle",
    """        inRom = isRomMicroPC(this_pc.microPC());
    }

    if (predictedBranch) {""",
    """        inRom = isRomMicroPC(this_pc.microPC());
    }

    /* arrow_lake_frontend_end_cycle */
    if (cpu->arrowLakeFrontend) {
        cpu->arrowLakeFrontend->endFetchCycle(tid);
    }

    if (predictedBranch) {""",
)

# 5. cpu/o3/rename.cc: break false RAW dependencies on zero-idioms (xor r32, r32)
patch_once(
    o3 / "rename.cc",
    "arrow_lake_frontend_zero_idiom",
    """    // Get the architectual register numbers from the source and
    // operands, and redirect them to the right physical register.
    for (int src_idx = 0; src_idx < num_src_regs; src_idx++) {""",
    """    /* arrow_lake_frontend_zero_idiom */
    const bool zero_idiom =
        cpu->arrowLakeFrontend &&
        cpu->arrowLakeFrontend->isZeroIdiomPC(tid, inst->pcState().instAddr());

    // Get the architectual register numbers from the source and
    // operands, and redirect them to the right physical register.
    for (int src_idx = 0; src_idx < num_src_regs; src_idx++) {""",
)

patch_once(
    o3 / "rename.cc",
    "arrow_lake_frontend_zero_ready",
    """        // See if the register is ready or not.
        if (scoreboard->getReg(renamed_reg)) {""",
    """        // See if the register is ready or not.
        if (zero_idiom || scoreboard->getReg(renamed_reg)) { /* arrow_lake_frontend_zero_ready */""",
)

print("Integrated ArrowLake Frontend sources into", o3)
PY2
