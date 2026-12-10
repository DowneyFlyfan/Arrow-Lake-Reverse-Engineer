#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/.cache/build"

usage() {
    cat <<EOF
Usage: $0 [--all | <benchmark> [args...]]

Benchmarks:
  btb_characterize  Measure BTB capacity, associativity, tiers, and hash
  bpu_units         Measure RSB depth, IBP PHR length, and TAGE history
  bpu_deep_probe    Deconfounded deep BPU structure probes (BTB/PHR/IBP/TAGE/RSB)
  btb_index_assoc   Sweep BTB index bits, associativity, or bit-pair folding
  ibp_associativity Sweep indirect branch count with identical PHR
  btb_hit           Measure IBP hit/miss under BTB hit
  btb_miss          Measure branch/data/next_inst under BTB eviction

Options:
  --all             Build (if needed) and run all benchmarks with default core 4
  --core <id>       Override default core ID (only used with --all)
EOF
}

if [[ $# -lt 1 || "$1" == "--help" || "$1" == "-h" ]]; then
    usage
    exit 0
fi

PARANOID=4
if [[ -r /proc/sys/kernel/perf_event_paranoid ]]; then
    PARANOID="$(cat /proc/sys/kernel/perf_event_paranoid)"
fi

if [[ "${EUID}" -ne 0 ]] && [[ "${PARANOID}" -gt 2 ]] && [[ ! -r /dev/MSRdrv ]]; then
    echo "Error: Linux perf_event_paranoid=${PARANOID} blocks unprivileged PMCs (and /dev/MSRdrv is absent)." >&2
    echo "Enable native Linux PMCs safely (no kernel module needed):" >&2
    echo "  sudo sysctl -w kernel.perf_event_paranoid=2" >&2
    exit 1
fi

if [[ ! -x "${BUILD_DIR}/btb_index_assoc" ]] ||
   [[ ! -x "${BUILD_DIR}/ibp_associativity" ]] ||
   [[ ! -x "${BUILD_DIR}/btb_hit" ]] ||
   [[ ! -x "${BUILD_DIR}/btb_miss" ]] ||
   [[ ! -x "${BUILD_DIR}/btb_characterize" ]] ||
   [[ ! -x "${BUILD_DIR}/bpu_units" ]] ||
   [[ ! -x "${BUILD_DIR}/bpu_deep_probe" ]]; then
    "${SCRIPT_DIR}/build.sh"
fi

if [[ "$1" == "--all" ]]; then
    shift
    CORE_ID=4
    if [[ $# -ge 2 && "$1" == "--core" ]]; then
        CORE_ID="$2"
        shift 2
    fi
    echo "=== 1/4: btb_index_assoc (sweep) ==="
    taskset -c "${CORE_ID}" "${BUILD_DIR}/btb_index_assoc" --mode sweep --core "${CORE_ID}" --min-bit 7 --max-bit 20 --num-evict 64
    echo ""
    echo "=== 2/4: btb_index_assoc (assoc) ==="
    taskset -c "${CORE_ID}" "${BUILD_DIR}/btb_index_assoc" --mode assoc --core "${CORE_ID}" --split-bit 15 --min-evict 16 --max-evict 72 --step 8
    echo ""
    echo "=== 3/4: ibp_associativity ==="
    taskset -c "${CORE_ID}" "${BUILD_DIR}/ibp_associativity" --core "${CORE_ID}" --min-branches 1 --max-branches 10
    echo ""
    echo "=== 4/4: btb_hit & btb_miss ==="
    taskset -c "${CORE_ID}" "${BUILD_DIR}/btb_hit" --core "${CORE_ID}" --evict-ibp both
    taskset -c "${CORE_ID}" "${BUILD_DIR}/btb_miss" --core "${CORE_ID}" --evict-ibp both --measure all
    exit 0
fi

BENCH="$1"
shift
BIN="${BUILD_DIR}/${BENCH}"
if [[ ! -x "${BIN}" ]]; then
    echo "Error: unknown benchmark '${BENCH}'" >&2
    usage
    exit 1
fi

exec "${BIN}" "$@"
