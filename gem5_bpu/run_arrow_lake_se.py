#!/usr/bin/env python3
"""
Run an X86 binary under gem5 Syscall Emulation (SE) using X86O3CPU with
either LionCoveBP (P-core, core 4) or SkymontBP (E-core, core 8), then
summarize BPU statistics comparable to Arrow Lake PMCs.
"""

import argparse
import os
import re
import shlex

import m5
from m5.objects import *
from m5.objects.ArrowLakeBP import LionCoveBP, SkymontBP
from m5.objects.ArrowLakeFrontend import LionCoveFrontend, SkymontFrontend


def parse_args():
    p = argparse.ArgumentParser(description="Arrow Lake gem5 SE runner")
    p.add_argument(
        "--core",
        choices=["lioncove", "skymont"],
        default="lioncove",
        help="Microarchitecture preset",
    )
    p.add_argument("--cmd", required=True, help="Target x86-64 executable")
    p.add_argument(
        "--options", default="", help="Command-line arguments passed to --cmd"
    )
    p.add_argument(
        "--max-insts",
        type=int,
        default=0,
        help="Optional instruction cap (0 = run to exit)",
    )
    p.add_argument(
        "--roi",
        action="store_true",
        help="Select first m5_dump_stats block (ROI) instead of final teardown",
    )
    p.add_argument(
        "--frontend",
        action="store_true",
        help="Attach calibrated ArrowLakeFrontend (LionCoveFrontend/SkymontFrontend)",
    )
    return p.parse_args()


def build_cache_hierarchy(system, core_name, frontend_mode=False):
    class L1ICache(Cache):
        size = "256KiB" if frontend_mode else "64KiB"
        assoc = 16 if (frontend_mode or core_name == "lioncove") else 8
        tag_latency = 1
        data_latency = 1
        response_latency = 1
        mshrs = 8
        tgts_per_mshr = 20

    class L1DCache(Cache):
        size = "48KiB" if core_name == "lioncove" else "32KiB"
        assoc = 12 if core_name == "lioncove" else 8
        tag_latency = 2
        data_latency = 2
        response_latency = 2
        mshrs = 16
        tgts_per_mshr = 20

    class L2Cache(Cache):
        size = "2MiB"
        assoc = 16
        tag_latency = 12
        data_latency = 12
        response_latency = 12
        mshrs = 32
        tgts_per_mshr = 12

    cpu = system.cpu
    cpu.addPrivateSplitL1Caches(L1ICache(), L1DCache())
    cpu.createInterruptController()

    system.l2bus = L2XBar()
    system.l2cache = L2Cache()
    system.l2cache.cpu_side = system.l2bus.mem_side_ports
    system.l2cache.mem_side = system.membus.cpu_side_ports

    cpu.connectAllPorts(
        system.l2bus.cpu_side_ports,
        system.membus.cpu_side_ports,
        system.membus.mem_side_ports,
    )


def parse_stats_summary(stats_path: str, prefer_roi: bool):
    if not os.path.exists(stats_path):
        return
    txt = open(stats_path).read()
    raw_blocks = re.split(r"-+\s*Begin Simulation Statistics\s*-+", txt)
    blocks = [b for b in raw_blocks if b.strip()]
    if not blocks:
        return
    roi = blocks[0] if (prefer_roi and len(blocks) >= 1) else blocks[-1]

    def get_val(pat: str, default: float = 0.0) -> float:
        m = re.search(pat, roi, re.MULTILINE)
        return float(m.group(1)) if m else default

    insts = get_val(r"system\.cpu\.commitStats0\.numInsts\s+([0-9eE.+-]+)")
    if insts == 0.0:
        insts = get_val(r"simInsts\s+([0-9eE.+-]+)")
    cond_pred = get_val(
        r"system\.cpu\.branchPred\.condPredicted\s+([0-9eE.+-]+)"
    )
    cond_commit = get_val(
        r"system\.cpu\.branchPred\.committed(?:_0)?::DirectCond\s+([0-9eE.+-]+)"
    )
    cond_misp = get_val(
        r"system\.cpu\.branchPred\.mispredicted(?:_0)?::DirectCond\s+([0-9eE.+-]+)"
    )
    ind_commit = get_val(
        r"system\.cpu\.branchPred\.indirectBranchPred\.indirectCommits\s+([0-9eE.+-]+)"
    )
    ind_misp = get_val(
        r"system\.cpu\.branchPred\.indirectBranchPred\.indirectMispredicts\s+([0-9eE.+-]+)"
    )
    ret_commit = get_val(
        r"system\.cpu\.branchPred\.committed(?:_0)?::Return\s+([0-9eE.+-]+)"
    )
    ret_misp = get_val(
        r"system\.cpu\.branchPred\.mispredicted(?:_0)?::Return\s+([0-9eE.+-]+)"
    )
    total_commit = get_val(
        r"system\.cpu\.branchPred\.committed(?:_0)?::total\s+([0-9eE.+-]+)"
    )
    raw_total_misp = get_val(
        r"system\.cpu\.branchPred\.mispredicted(?:_0)?::total\s+([0-9eE.+-]+)"
    )
    early_uncond = get_val(
        r"system\.cpu\.branchPred\.earlyResteers(?:_0)?::DirectUncond\s+([0-9eE.+-]+)"
    )
    early_call = get_val(
        r"system\.cpu\.branchPred\.earlyResteers(?:_0)?::CallDirect\s+([0-9eE.+-]+)"
    )
    # Match Intel BR_MISP_RETIRED.ALL_BRANCHES (excludes decode-time direct BACLEAR)
    total_misp = max(0.0, raw_total_misp - early_uncond - early_call)
    btb_lookups = get_val(
        r"system\.cpu\.branchPred\.BTBLookups\s+([0-9eE.+-]+)"
    )
    ba_clear = get_val(
        r"system\.cpu\.branchPred\.btb\.baClear\s+([0-9eE.+-]+)"
    )
    bt_clear = get_val(
        r"system\.cpu\.branchPred\.btb\.btClear\s+([0-9eE.+-]+)"
    )

    cond_denom = cond_commit if cond_commit > 0 else cond_pred
    cond_pct = (100.0 * cond_misp / cond_denom) if cond_denom > 0 else 0.0
    ind_pct = (100.0 * ind_misp / ind_commit) if ind_commit > 0 else 0.0
    ret_pct = (100.0 * ret_misp / ret_commit) if ret_commit > 0 else 0.0
    tot_pct = (100.0 * total_misp / total_commit) if total_commit > 0 else 0.0
    ba_pct = (100.0 * ba_clear / btb_lookups) if btb_lookups > 0 else 0.0
    bt_pct = (100.0 * bt_clear / btb_lookups) if btb_lookups > 0 else 0.0
    mpki = (1000.0 * total_misp / insts) if insts > 0 else 0.0

    print(
        f"[gem5-summary] insts={int(insts)} brCommit={int(total_commit)} "
        f"brMisp={int(total_misp)} totalMisp={tot_pct:.3f}% MPKI={mpki:.3f} | "
        f"cond={int(cond_misp)}/{int(cond_denom)} ({cond_pct:.3f}%) | "
        f"indir={int(ind_misp)}/{int(ind_commit)} ({ind_pct:.3f}%) | "
        f"ret={int(ret_misp)}/{int(ret_commit)} ({ret_pct:.3f}%) | "
        f"baClear={int(ba_clear)} ({ba_pct:.3f}%) btClear={int(bt_clear)} ({bt_pct:.3f}%)"
    )

    fe_cyc = get_val(r"system\.cpu\.numCycles\s+([0-9eE.+-]+)")
    if "arrowLakeFrontend" in roi:
        l1m = get_val(r"system\.cpu\.arrowLakeFrontend\.l1iMisses\s+([0-9eE.+-]+)")
        stlb = get_val(r"system\.cpu\.arrowLakeFrontend\.itlbStlbHits\s+([0-9eE.+-]+)")
        walk = get_val(r"system\.cpu\.arrowLakeFrontend\.itlbWalks\s+([0-9eE.+-]+)")
        dsb = get_val(r"system\.cpu\.arrowLakeFrontend\.dsbUops\s+([0-9eE.+-]+)")
        mite = get_val(r"system\.cpu\.arrowLakeFrontend\.miteUops\s+([0-9eE.+-]+)")
        lsd = get_val(r"system\.cpu\.arrowLakeFrontend\.lsdUops\s+([0-9eE.+-]+)")
        lcp = get_val(r"system\.cpu\.arrowLakeFrontend\.decodeLcp\s+([0-9eE.+-]+)")
        uops = get_val(r"system\.cpu\.arrowLakeFrontend\.uopsIssued\s+([0-9eE.+-]+)")
        feba = get_val(r"system\.cpu\.arrowLakeFrontend\.baclearCount\s+([0-9eE.+-]+)")
        ipc = (insts / fe_cyc) if fe_cyc > 0 else 0.0
        utot = dsb + mite + lsd
        dsb_f = (dsb / utot) if utot > 0 else 0.0
        mite_f = (mite / utot) if utot > 0 else 0.0
        lsd_f = (lsd / utot) if utot > 0 else 0.0
        u_inst = (uops / insts) if insts > 0 else 0.0
        print(
            f"[gem5-frontend] insts={int(insts)} cyc={int(fe_cyc)} IPC={ipc:.3f} | "
            f"l1m={int(l1m)} stlb={int(stlb)} walk={int(walk)} | "
            f"dsb={dsb_f:.3f} mite={mite_f:.3f} lsd={lsd_f:.3f} | "
            f"lcp={int(lcp)} u/inst={u_inst:.3f} feBa={int(feba)}"
        )


def main():
    args = parse_args()

    system = System()
    system.clk_domain = SrcClockDomain()
    system.clk_domain.clock = "5.0GHz" if args.core == "lioncove" else "4.6GHz"
    system.clk_domain.voltage_domain = VoltageDomain()

    system.mem_mode = "timing"
    system.mem_ranges = [AddrRange("2GiB")]

    system.cpu = X86O3CPU()
    if args.core == "lioncove":
        system.cpu.branchPred = LionCoveBP()
        system.cpu.fetchWidth = 8
        system.cpu.decodeWidth = 8
        system.cpu.renameWidth = 8
        system.cpu.dispatchWidth = 8
        system.cpu.issueWidth = 12
        system.cpu.wbWidth = 12
        system.cpu.commitWidth = 8
        system.cpu.numROBEntries = 576
    else:
        system.cpu.branchPred = SkymontBP()
        system.cpu.fetchWidth = 8
        system.cpu.decodeWidth = 8
        system.cpu.renameWidth = 8
        system.cpu.dispatchWidth = 8
        system.cpu.issueWidth = 10
        system.cpu.wbWidth = 10
        system.cpu.commitWidth = 8
        system.cpu.numROBEntries = 416

    if args.frontend:
        class WideIntALU(IntALU):
            count = 12

        class FrontendFUPool(DefaultFUPool):
            FUList = [
                WideIntALU(),
                IntMultDiv(),
                FP_ALU(),
                FP_MultDiv(),
                ReadPort(),
                SIMD_Unit(),
                Matrix_Unit(),
                System_Unit(),
                PredALU(),
                WritePort(),
                RdWrPort(),
            ]

        system.cpu.fetchWidth = 12
        system.cpu.decodeWidth = 12
        system.cpu.renameWidth = 12
        system.cpu.dispatchWidth = 12
        system.cpu.issueWidth = 16
        system.cpu.wbWidth = 16
        system.cpu.commitWidth = 12
        system.cpu.instQueues = [
            IQUnit(numEntries=256, fuPool=FrontendFUPool())
        ]
        system.cpu.numPhysIntRegs = 4096
        system.cpu.numPhysFloatRegs = 512
        system.cpu.fetchQueueSize = 64
        if args.core == "lioncove":
            system.cpu.arrowLakeFrontend = LionCoveFrontend()
            system.cpu.mmu.itb.size = 256
        else:
            system.cpu.arrowLakeFrontend = SkymontFrontend()
            system.cpu.mmu.itb.size = 128

    if args.max_insts > 0:
        system.cpu.max_insts_any_thread = args.max_insts

    system.membus = SystemXBar()
    system.system_port = system.membus.cpu_side_ports

    build_cache_hierarchy(system, args.core, args.frontend)

    system.mem_ctrl = MemCtrl()
    system.mem_ctrl.dram = DDR4_2400_8x8()
    system.mem_ctrl.dram.range = system.mem_ranges[0]
    system.mem_ctrl.port = system.membus.mem_side_ports

    argv = [args.cmd] + (shlex.split(args.options) if args.options else [])
    system.workload = SEWorkload.init_compatible(args.cmd)
    process = Process()
    process.cmd = argv
    system.cpu.workload = process
    system.cpu.createThreads()

    root = Root(full_system=False, system=system)
    m5.instantiate()

    exit_event = m5.simulate()
    print(f"[gem5-exit] tick={m5.curTick()} cause='{exit_event.getCause()}'")
    m5.stats.dump()

    out_dir = m5.options.outdir
    parse_stats_summary(os.path.join(out_dir, "stats.txt"), args.roi)


if __name__ in ("__main__", "__m5_main__"):
    main()
