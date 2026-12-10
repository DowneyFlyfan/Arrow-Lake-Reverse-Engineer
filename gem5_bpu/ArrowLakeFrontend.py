# Arrow Lake instruction frontend SimObjects for gem5 O3CPU.
# Presets: LionCoveFrontend (Core 4) and SkymontFrontend (Core 8).

from m5.params import *
from m5.SimObject import SimObject


class ArrowLakeFrontend(SimObject):
    type = "ArrowLakeFrontend"
    cxx_class = "gem5::o3::ArrowLakeFrontend"
    cxx_header = "cpu/o3/arrow_lake_frontend.hh"

    numThreads = Param.Unsigned(1, "Number of hardware threads")

    l1iSets = Param.Unsigned(64, "L1I shadow set count")
    l1iWays = Param.Unsigned(16, "L1I shadow associativity")
    l1iLineBytes = Param.Unsigned(64, "L1I cache-line size in bytes")
    l1iHashBits = Param.Unsigned(10, "Hashed PC bits beyond line offset (0=direct)")
    l1iMissLatNum = Param.Unsigned(300, "Streaming L1I miss extra cycles * 100")
    l1iConflictMissLatNum = Param.Unsigned(
        300, "Same-set conflict L1I miss extra cycles * 100"
    )
    l1iWayPredEntries = Param.Unsigned(
        0, "Fast L1I way-predictor line capacity (0=none)"
    )
    l1iWayPredMissNum = Param.Unsigned(
        0, "Extra cycles * 100 on L1I way-predictor miss"
    )
    btbOverlapsL1iMiss = Param.Bool(
        True, "True if BTB latency overlaps L1I miss (max vs sum)"
    )

    itlbSets = Param.Unsigned(32, "L1 iTLB set count (1=fully associative)")
    itlbWays = Param.Unsigned(8, "L1 iTLB associativity")
    itlbBipMruPct = Param.Unsigned(
        100, "LRU-BIP MRU insertion percent for L1 iTLB (100=pure LRU)"
    )
    stlbSets = Param.Unsigned(128, "L2 STLB set count")
    stlbWays = Param.Unsigned(16, "L2 STLB associativity")
    stlbHitLat = Param.Unsigned(17, "Extra cycles on L1 iTLB miss / STLB hit")
    walkLat = Param.Unsigned(45, "Extra cycles on STLB miss page walk")

    hasDsb = Param.Bool(True, "Enable Decoded Stream Buffer (uop cache)")
    dsbSets = Param.Unsigned(64, "DSB set count")
    dsbWays = Param.Unsigned(12, "DSB associativity")
    dsbWindowBytes = Param.Unsigned(64, "DSB window size in bytes")
    dsbMaxUopsPerWindow = Param.Unsigned(32, "Max DSB uops per 64B window")
    dsbMaxTotalUops = Param.Unsigned(2048, "Total resident DSB uop budget")
    dsb2MitePenalty = Param.Unsigned(4, "Penalty cycles on DSB->MITE switch")
    dsbBipMruPct = Param.Unsigned(
        100, "LRU-BIP MRU insertion percent for DSB (100=pure LRU)"
    )
    dsbMaxTakenPerCycle = Param.Unsigned(
        1, "Max taken branches/cycle when hitting L0 BTB + DSB"
    )

    hasLsd = Param.Bool(True, "Enable Loop Stream Detector (LSD)")
    lsdMaxUops = Param.Unsigned(160, "Max uops in an LSD-eligible loop")

    miteWidth = Param.Unsigned(8, "MITE decode/rename uops/cycle")
    dsbWidth = Param.Unsigned(8, "DSB/LSD delivery uops/cycle")
    aluWidthNum = Param.Unsigned(
        600, "Non-eliminated RMW IntALU ops/cycle * 100"
    )
    branchWidth = Param.Unsigned(3, "Max conditional/uncond branches/cycle")
    miteFetchBytes = Param.Unsigned(
        32, "MITE fetch/predecode byte budget/cycle (0=unlimited)"
    )
    mite1BWidthNum = Param.Unsigned(
        0, "MITE 1B-instruction decode rate * 100 (0=use miteWidth)"
    )
    lcpPenaltyNum = Param.Unsigned(
        200, "LCP net stall cycles * 100 per MITE LCP"
    )
    lcpBackToBackOnly = Param.Bool(
        False, "Only stall heavily on back-to-back LCPs (Skymont)"
    )
    lcpStatMult = Param.Unsigned(
        3, "PMC DECODE.LCP cycles counted per MITE LCP stall"
    )

    macroFusion = Param.Bool(True, "Enable ALU+Jcc macro-fusion")
    macroFusionCountsOneUop = Param.Bool(
        True, "Count macro-fused ALU+Jcc as 1 uop in uopsIssued"
    )
    microFusion = Param.Bool(True, "Enable load-op micro-fusion")

    takenL0LatNum = Param.Unsigned(
        0, "Extra fetch bubble * 100 on L0 BTB taken hit"
    )
    takenL1LatNum = Param.Unsigned(
        109, "Extra fetch bubble * 100 on L1 BTB taken hit"
    )
    takenL2LatNum = Param.Unsigned(
        300, "Extra fetch bubble * 100 on L2 BTB taken hit"
    )
    takenLoopBackLatNum = Param.Unsigned(
        0, "Extra bubble * 100 on non-LSD backward loop redirect"
    )
    baClearLat = Param.Unsigned(14, "Extra fetch bubble on BTB BACLEAR")

    btbL0Entries = Param.Unsigned(20, "Shadow L0 BTB capacity (0=disabled)")
    btbL1Sets = Param.Unsigned(256, "Shadow L1 BTB sets")
    btbL1Ways = Param.Unsigned(8, "Shadow L1 BTB ways")
    btbL1SetShift = Param.Unsigned(4, "Shadow L1 BTB PC shift")
    btbL1BipMruPct = Param.Unsigned(
        100, "LRU-BIP MRU insertion percent for L1 BTB (100=pure LRU)"
    )
    btbL2Sets = Param.Unsigned(512, "Shadow L2 BTB sets")
    btbL2Ways = Param.Unsigned(24, "Shadow L2 BTB ways")
    btbL2SetShift = Param.Unsigned(4, "Shadow L2 BTB PC shift")


class LionCoveFrontend(ArrowLakeFrontend):
    """Intel Arrow Lake Performance Core (Lion Cove, Core 4) frontend."""

    l1iSets = 64
    l1iWays = 16
    l1iLineBytes = 64
    l1iHashBits = 10
    l1iMissLatNum = 300
    l1iConflictMissLatNum = 300
    l1iWayPredEntries = 0
    l1iWayPredMissNum = 0
    btbOverlapsL1iMiss = True

    itlbSets = 32
    itlbWays = 8
    itlbBipMruPct = 72
    stlbSets = 128
    stlbWays = 16
    stlbHitLat = 17
    walkLat = 45

    hasDsb = True
    dsbSets = 64
    dsbWays = 12
    dsbWindowBytes = 64
    dsbMaxUopsPerWindow = 32
    dsbMaxTotalUops = 2048
    dsb2MitePenalty = 1
    dsbBipMruPct = 41
    dsbMaxTakenPerCycle = 4

    hasLsd = True
    lsdMaxUops = 160

    miteWidth = 8
    dsbWidth = 8
    aluWidthNum = 600
    branchWidth = 3
    miteFetchBytes = 30
    mite1BWidthNum = 0
    lcpPenaltyNum = 198
    lcpBackToBackOnly = False
    lcpStatMult = 3

    macroFusion = True
    macroFusionCountsOneUop = True
    microFusion = True

    takenL0LatNum = 0
    takenL1LatNum = 106
    takenL2LatNum = 300
    takenLoopBackLatNum = 0
    baClearLat = 14

    btbL0Entries = 20
    btbL1Sets = 256
    btbL1Ways = 8
    btbL1SetShift = 6
    btbL1BipMruPct = 100
    btbL2Sets = 512
    btbL2Ways = 24
    btbL2SetShift = 4


class SkymontFrontend(ArrowLakeFrontend):
    """Intel Arrow Lake Efficient Core (Skymont, Core 8) frontend."""

    l1iSets = 128
    l1iWays = 8
    l1iLineBytes = 64
    l1iHashBits = 0
    l1iMissLatNum = 105
    l1iConflictMissLatNum = 512
    l1iWayPredEntries = 384
    l1iWayPredMissNum = 20
    btbOverlapsL1iMiss = False

    itlbSets = 1
    itlbWays = 128
    itlbBipMruPct = 100
    stlbSets = 64
    stlbWays = 10
    stlbHitLat = 14
    walkLat = 30

    hasDsb = False
    hasLsd = False
    dsbMaxTakenPerCycle = 1

    miteWidth = 8
    dsbWidth = 8
    aluWidthNum = 414
    branchWidth = 3
    miteFetchBytes = 30
    mite1BWidthNum = 504
    lcpPenaltyNum = 2
    lcpBackToBackOnly = True
    lcpStatMult = 0

    macroFusion = True
    macroFusionCountsOneUop = False
    microFusion = True

    takenL0LatNum = 0
    takenL1LatNum = 3
    takenL2LatNum = 205
    takenLoopBackLatNum = 60
    baClearLat = 18

    btbL0Entries = 0
    btbL1Sets = 256
    btbL1Ways = 4
    btbL1SetShift = 6
    btbL1BipMruPct = 20
    btbL2Sets = 1024
    btbL2Ways = 8
    btbL2SetShift = 6
