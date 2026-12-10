# Arrow Lake Branch Prediction Unit (BPU) SimObjects for gem5.
# Presets: LionCoveBP (P-core, core 4) and SkymontBP (E-core, core 8).

from m5.objects.BranchPredictor import (
    BranchPredictor,
    BranchTargetBuffer,
    ConditionalPredictor,
    IndirectPredictor,
    ReturnAddrStack,
)
from m5.params import *
from m5.proxy import *


class ArrowLakeBTB(BranchTargetBuffer):
    type = "ArrowLakeBTB"
    cxx_class = "gem5::branch_prediction::ArrowLakeBTB"
    cxx_header = "cpu/pred/arrow_lake_bpu.hh"

    hasL0 = Param.Bool(True, "Enable L0 micro-BTB tier")
    l0Sets = Param.Unsigned(32, "L0 BTB set count")
    l0Ways = Param.Unsigned(8, "L0 BTB ways per set")
    l0SetShift = Param.Unsigned(4, "L0 BTB PC shift for set index")
    l0TagBits = Param.Unsigned(22, "L0 BTB partial PC tag bits [tagBits-1:0]")
    l0Latency = Param.Cycles(0, "L0 BTB hit latency in cycles")
    l0Inclusive = Param.Bool(True, "Refill L0 on lower-level hits")

    l1Sets = Param.Unsigned(256, "L1 BTB set count")
    l1Ways = Param.Unsigned(8, "L1 BTB ways per set")
    l1SetShift = Param.Unsigned(4, "L1 BTB PC shift for set index")
    l1TagBits = Param.Unsigned(22, "L1 BTB partial PC tag bits [tagBits-1:0]")
    l1Latency = Param.Cycles(1, "L1 BTB hit latency in cycles")
    l1Inclusive = Param.Bool(True, "Refill L1 on L2 hits")
    l1MaxPer64B = Param.Unsigned(
        0, "Max taken branches tracked per 64B chunk in L1 (0=unlimited)"
    )

    l2Sets = Param.Unsigned(512, "L2 BTB set count")
    l2Ways = Param.Unsigned(24, "L2 BTB ways per set")
    l2SetShift = Param.Unsigned(4, "L2 BTB PC shift for set index")
    l2TagBits = Param.Unsigned(22, "L2 BTB partial PC tag bits [tagBits-1:0]")
    l2Latency = Param.Cycles(3, "L2 BTB hit latency in cycles")
    l2PairFarTargets = Param.Bool(
        False, "Consume 2 L2 ways for far targets (Skymont)"
    )
    l2FarTargetBits = Param.Unsigned(
        18, "Distance threshold log2 bytes for paired far-target ways"
    )
    farTargetDecayPeriod = Param.Unsigned(
        0,
        "Weighted committed-branch decay period for far (>=4GiB) upper-target extension (0=disabled)",
    )
    farDecayL0Weight = Param.Unsigned(
        36, "Far-target decay ticks per committed L0-hit taken branch"
    )
    farDecayL1Weight = Param.Unsigned(
        40, "Far-target decay ticks per committed L0-miss taken branch"
    )
    farDecayCallRetWeight = Param.Unsigned(
        108, "Far-target decay ticks per committed near call/ret"
    )
    farDecayFarWeight = Param.Unsigned(
        75, "Far-target decay ticks per committed far BTB branch"
    )


class ArrowLakeCondPred(ConditionalPredictor):
    type = "ArrowLakeCondPred"
    cxx_class = "gem5::branch_prediction::ArrowLakeCondPred"
    cxx_header = "cpu/pred/arrow_lake_bpu.hh"

    phrMode = Param.Unsigned(0, "0=LionCove (512B + B/T fold), 1=Skymont (LastByteIP^T)")
    phrMaxLen = Param.Unsigned(194, "Taken-only PHR horizon in steps")
    phrShiftBits = Param.Unsigned(2, "Shift width per PHR update in bits")
    phrStraightLineBytes = Param.Unsigned(
        512, "Straight-line fallthrough step bytes for PHR advance (0=disabled)"
    )
    phrSelfLoopCap = Param.Unsigned(
        0, "Max consecutive identical taken-PC PHR shifts (0=unlimited)"
    )

    logBimodalSize = Param.Unsigned(14, "Log2 bimodal base table size")
    tableWays = Param.Unsigned(2, "Associativity per TAGE table")
    maxAlloc = Param.Unsigned(1, "Max TAGE entries allocated per misprediction")
    tableHistLens = VectorParam.Unsigned(
        [2, 4, 8, 12, 18, 26, 36, 52, 76, 108, 148, 194],
        "Geometric TAGE taken-branch history lengths",
    )
    tableLogSets = VectorParam.Unsigned(
        [10, 10, 9, 9, 9, 9, 8, 8, 8, 7, 7, 6],
        "Log2 set count for each TAGE table",
    )
    tableTagWidths = VectorParam.Unsigned(
        [8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13],
        "Tag bit width for each TAGE table",
    )
    logUResetPeriod = Param.Unsigned(18, "Log2 u-bit aging reset period")

    useLoopPred = Param.Bool(True, "Enable hardware-bounded loop predictor")
    loopMaxIter = Param.Unsigned(
        37, "Primary maximum exact loop trip count predicted"
    )
    loopWin2Lo = Param.Unsigned(
        0, "Optional secondary exact loop window low trip count"
    )
    loopWin2Hi = Param.Unsigned(
        0, "Optional secondary exact loop window high trip count"
    )
    loopSets = Param.Unsigned(64, "Loop predictor sets")
    loopWays = Param.Unsigned(4, "Loop predictor ways per set")

    useSC = Param.Bool(True, "Enable Bias Statistical Corrector")
    scThresh = Param.Int(12, "SC override magnitude threshold")
    ctrBits = Param.Unsigned(
        3, "Signed TAGE counter bit width (2=[-2..1], 3=[-4..3])"
    )
    useAltInit = Param.Int(0, "Initial value of useAltOnNa counters [-8..7]")
    pcIdxShift = Param.Unsigned(
        0, "PC bit shift for TAGE set indexing (0=byte, 6=64B fetch block)"
    )
    allocProbPct = Param.Unsigned(
        100, "Allocation probability percentage [1..100] on misprediction"
    )
    useAltOnNaEnable = Param.Bool(
        True,
        "Use altPred on newly allocated weak TAGE entries when useAltOnNa >= 0",
    )


class ArrowLakeIndirectPred(IndirectPredictor):
    type = "ArrowLakeIndirectPred"
    cxx_class = "gem5::branch_prediction::ArrowLakeIndirectPred"
    cxx_header = "cpu/pred/arrow_lake_bpu.hh"

    phrMode = Param.Unsigned(0, "0=LionCove (512B + B/T fold), 1=Skymont (LastByteIP^T)")
    phrMaxLen = Param.Unsigned(194, "Taken-only IBP PHR horizon")
    phrShiftBits = Param.Unsigned(2, "Shift width per IBP PHR update in bits")
    phrStraightLineBytes = Param.Unsigned(
        512, "Straight-line fallthrough step bytes for PHR advance (0=disabled)"
    )

    pcIndexBits = Param.Unsigned(14, "Lower PC bits used in IBP set indexing")
    pcTagBits = Param.Unsigned(22, "Lower PC bits used in IBP tag check")
    tableWays = Param.Unsigned(4, "Associativity per IBP table")

    tableHistLens = VectorParam.Unsigned(
        [0, 2, 4, 8, 12, 16, 24, 34, 48, 64, 96, 144, 194],
        "IBP geometric taken-branch history lengths",
    )
    tableLogSets = VectorParam.Unsigned(
        [7, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 3, 3],
        "Log2 sets per IBP table",
    )
    tableTagWidths = VectorParam.Unsigned(
        [10, 10, 10, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13],
        "Tag bit width per IBP table",
    )
    farTargetDecayPeriod = Param.Unsigned(
        0,
        "Periodic IBP lookup decay for far (>=4GiB) indirect call upper-target extension (0=disabled)",
    )
    maxAlloc = Param.Unsigned(
        1, "Max IBP entries allocated per misprediction"
    )
    ctrMax = Param.Unsigned(3, "IBP saturating confidence counter max")
    allocInitCtr = Param.Unsigned(
        0, "Initial confidence counter on newly allocated IBP entry"
    )
    altUpdateOnZero = Param.Bool(
        False,
        "Restore allocInitCtr on target overwrite and update altBank ctr when u==0",
    )
    noSkipOnMultiAlloc = Param.Bool(
        False, "Disable bank skipping and 2-bank stride when maxAlloc > 1"
    )
    allocProbPct = Param.Unsigned(
        100,
        "Allocation probability percentage [1..100] on indirect misprediction",
    )


class LionCoveBP(BranchPredictor):
    """Intel Arrow Lake Performance Core (Lion Cove, Core 4) BPU."""

    instShiftAmt = 0
    requiresBTBHit = True
    updateBTBAtSquash = True
    takenOnlyHistory = True
    ignoreCallZero = True

    btb = ArrowLakeBTB(
        hasL0=True,
        l0Sets=32,
        l0Ways=8,
        l0SetShift=4,
        l0TagBits=22,
        l0Latency=0,
        l0Inclusive=True,
        l1Sets=256,
        l1Ways=8,
        l1SetShift=4,
        l1TagBits=22,
        l1Latency=1,
        l1Inclusive=True,
        l1MaxPer64B=0,
        l2Sets=512,
        l2Ways=24,
        l2SetShift=4,
        l2TagBits=22,
        l2Latency=3,
        l2PairFarTargets=False,
        l2FarTargetBits=0,
        farTargetDecayPeriod=264000,
        farDecayL0Weight=35,
        farDecayL1Weight=40,
        farDecayCallRetWeight=117,
        farDecayFarWeight=96,
    )

    conditionalBranchPred = ArrowLakeCondPred(
        phrMode=0,
        phrMaxLen=194,
        phrShiftBits=2,
        phrStraightLineBytes=512,
        phrSelfLoopCap=37,
        logBimodalSize=14,
        tableWays=2,
        maxAlloc=1,
        tableHistLens=[2, 4, 8, 12, 18, 26, 36, 52, 76, 108, 148, 194],
        tableLogSets=[8, 9, 9, 6, 8, 5, 5, 8, 7, 6, 4, 4],
        tableTagWidths=[8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13],
        logUResetPeriod=18,
        useLoopPred=True,
        loopMaxIter=37,
        loopWin2Lo=0,
        loopWin2Hi=0,
        loopSets=64,
        loopWays=4,
        useSC=True,
        scThresh=62,
        ctrBits=3,
        useAltInit=0,
        pcIdxShift=0,
        allocProbPct=28,
        useAltOnNaEnable=False,
    )

    indirectBranchPred = ArrowLakeIndirectPred(
        phrMode=0,
        phrMaxLen=194,
        phrShiftBits=2,
        phrStraightLineBytes=512,
        pcIndexBits=14,
        pcTagBits=22,
        tableWays=4,
        tableHistLens=[0, 2, 4, 8, 14, 24, 42, 76, 128, 194],
        tableLogSets=[4, 4, 4, 4, 5, 5, 5, 5, 4, 4],
        tableTagWidths=[10, 10, 10, 11, 11, 12, 12, 12, 13, 13],
        farTargetDecayPeriod=0,
        maxAlloc=1,
        ctrMax=3,
        allocInitCtr=1,
        altUpdateOnZero=True,
        noSkipOnMultiAlloc=False,
        allocProbPct=70,
    )

    ras = ReturnAddrStack(
        numEntries=16,
        fallbackOnEmpty=True,
        foldRecursion=True,
        foldSquashSlip=865,
        foldSpecPushSlip=1080,
    )


class SkymontBP(BranchPredictor):
    """Intel Arrow Lake Efficient Core (Skymont, Core 8) BPU."""

    instShiftAmt = 0
    requiresBTBHit = True
    updateBTBAtSquash = True
    takenOnlyHistory = True
    ignoreCallZero = True

    btb = ArrowLakeBTB(
        hasL0=False,
        l1Sets=256,
        l1Ways=4,
        l1SetShift=6,
        l1TagBits=23,
        l1Latency=1,
        l1Inclusive=True,
        l1MaxPer64B=4,
        l2Sets=1024,
        l2Ways=8,
        l2SetShift=6,
        l2TagBits=26,
        l2Latency=2,
        l2PairFarTargets=True,
        l2FarTargetBits=18,
        farTargetDecayPeriod=0,
    )

    conditionalBranchPred = ArrowLakeCondPred(
        phrMode=1,
        phrMaxLen=168,
        phrShiftBits=2,
        phrStraightLineBytes=0,
        phrSelfLoopCap=169,
        logBimodalSize=14,
        tableWays=2,
        maxAlloc=1,
        tableHistLens=[2, 4, 8, 12, 18, 28, 42, 64, 96, 134, 168],
        tableLogSets=[8, 8, 8, 7, 4, 4, 3, 3, 3, 3, 3],
        tableTagWidths=[8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13],
        logUResetPeriod=18,
        useLoopPred=True,
        loopMaxIter=131,
        loopWin2Lo=161,
        loopWin2Hi=169,
        loopSets=64,
        loopWays=4,
        useSC=True,
        scThresh=42,
        ctrBits=3,
        useAltInit=1,
        pcIdxShift=6,
        allocProbPct=72,
        useAltOnNaEnable=True,
    )

    indirectBranchPred = ArrowLakeIndirectPred(
        phrMode=1,
        phrMaxLen=34,
        phrShiftBits=2,
        phrStraightLineBytes=0,
        pcIndexBits=15,
        pcTagBits=26,
        tableWays=4,
        tableHistLens=[0, 2, 4, 8, 14, 24, 34],
        tableLogSets=[3, 3, 4, 4, 5, 5, 4],
        tableTagWidths=[10, 10, 11, 11, 12, 12, 13],
        farTargetDecayPeriod=0,
        maxAlloc=2,
        ctrMax=2,
        allocInitCtr=1,
        altUpdateOnZero=True,
        noSkipOnMultiAlloc=False,
        allocProbPct=100,
    )

    ras = ReturnAddrStack(
        numEntries=128, fallbackOnEmpty=False, foldRecursion=False
    )
