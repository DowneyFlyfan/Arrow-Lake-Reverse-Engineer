#include "code_emitter.h"
#include "pmc_driver.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using arrow_lake::CodeBuffer;
using arrow_lake::FixedPageMapper;
using arrow_lake::PmcSample;
using arrow_lake::PmcSession;

using RingFn = void (*)(uint64_t);

constexpr uintptr_t kSparseBase = 0x10000000ULL;
constexpr size_t kMaxContigBytes = 32ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxSparsePages = 512;
constexpr int64_t kMaxRel32 = 0x7EFE0000LL;

enum class CharMode { kCapacity, kMatrix, kAssoc, kTiers, kHash, kAll };

struct Config {
    CharMode mode = CharMode::kAll;
    int core_id = 4;
    std::string counters_csv;
    int min_k = 4;
    int max_k = 25;
    int cap_stride = 16;
    int max_assoc_n = 48;
    int repeats = 3;
};

struct RingMetrics {
    double cycles_per_br = 0.0;
    double tsc_per_br = 0.0;
    double baclear_pct = 0.0;
    double taken_ratio = 0.0;
    bool valid = false;
};

void write_jmp_rel32(uint8_t* dst, int32_t disp) {
    dst[0] = 0xE9;
    std::memcpy(dst + 1, &disp, sizeof(disp));
}

void write_loop_tail(uint8_t* slot, int32_t jnz_disp) {
    // slot + 0..2: dec rdi (48 FF CF)
    // slot + 3..8: jnz rel32 (0F 85 <disp32>)
    // slot + 9:    ret (C3)
    slot[0] = 0x48;
    slot[1] = 0xFF;
    slot[2] = 0xCF;
    slot[3] = 0x0F;
    slot[4] = 0x85;
    std::memcpy(slot + 5, &jnz_disp, sizeof(jnz_disp));
    slot[9] = 0xC3;
}

RingMetrics run_ring_once(PmcSession& pmc,
                          size_t num_branches,
                          size_t stride,
                          int repeats) {
    RingMetrics out{};
    if (num_branches == 0 || stride < 16) {
        return out;
    }

    const size_t last_idx = num_branches - 1;
    const uint64_t span = static_cast<uint64_t>(last_idx) * stride;

    std::unique_ptr<CodeBuffer> contig;
    std::unique_ptr<FixedPageMapper> sparse;
    RingFn entry = nullptr;

    if (stride <= 2048) {
        const uint64_t needed = span + 64ULL;
        if (needed > kMaxContigBytes) {
            return out;
        }
        contig = std::make_unique<CodeBuffer>(static_cast<size_t>(needed));
        uint8_t* base = contig->data();
        const int32_t step_disp = static_cast<int32_t>(stride) - 5;
        for (size_t i = 0; i < last_idx; ++i) {
            write_jmp_rel32(base + 16 + i * stride, step_disp);
        }
        const int64_t back_disp = -static_cast<int64_t>(span + 9ULL);
        write_loop_tail(base + 16 + span, static_cast<int32_t>(back_disp));
        contig->finalize_rx();
        entry = reinterpret_cast<RingFn>(base + 16);
    } else {
        if (num_branches > kMaxSparsePages) {
            return out;
        }
        sparse = std::make_unique<FixedPageMapper>();
        const uintptr_t a0 = kSparseBase + 16ULL;
        const int32_t step_disp = static_cast<int32_t>(stride) - 5;
        uint8_t jmp_buf[5]{};
        write_jmp_rel32(jmp_buf, step_disp);

        for (size_t i = 0; i < last_idx; ++i) {
            sparse->write_bytes(a0 + i * stride, jmp_buf, sizeof(jmp_buf));
        }

        const uintptr_t a_last = a0 + span;
        uint8_t tail_buf[10]{};
        if (static_cast<int64_t>(span + 9ULL) <= kMaxRel32) {
            const int32_t back_disp = -static_cast<int32_t>(span + 9ULL);
            write_loop_tail(tail_buf, back_disp);
            sparse->write_bytes(a_last, tail_buf, sizeof(tail_buf));
        } else {
            // Two direct rel32 hops via a midpoint page (+256 offset avoids slot +16)
            const uintptr_t mid_addr = kSparseBase + (span / 2ULL) + 256ULL;
            const int64_t to_mid = static_cast<int64_t>(mid_addr) -
                                   static_cast<int64_t>(a_last + 9ULL);
            const int64_t to_a0 = static_cast<int64_t>(a0) -
                                  static_cast<int64_t>(mid_addr + 5ULL);
            if (std::abs(to_mid) > kMaxRel32 || std::abs(to_a0) > kMaxRel32) {
                return out;
            }
            write_loop_tail(tail_buf, static_cast<int32_t>(to_mid));
            sparse->write_bytes(a_last, tail_buf, sizeof(tail_buf));
            write_jmp_rel32(jmp_buf, static_cast<int32_t>(to_a0));
            sparse->write_bytes(mid_addr, jmp_buf, sizeof(jmp_buf));
        }
        sparse->finalize_rx();
        entry = reinterpret_cast<RingFn>(a0);
    }

    const uint64_t warmup_rounds =
        std::max<uint64_t>(8ULL, 2000ULL / num_branches);
    const uint64_t rounds =
        std::max<uint64_t>(50ULL, 200000ULL / num_branches);
    const double expected_br =
        static_cast<double>(rounds) * static_cast<double>(num_branches);
    const bool use_fast = pmc.can_fast_rdpmc();

    entry(warmup_rounds);

    std::vector<double> cyc_samples;
    std::vector<double> tsc_samples;
    std::vector<double> bac_samples;
    std::vector<double> tak_samples;
    cyc_samples.reserve(static_cast<size_t>(repeats));

    for (int r = 0; r < repeats; ++r) {
        const PmcSample start =
            use_fast ? pmc.sample_start_fast_3() : pmc.sample_start();
        entry(rounds);
        const PmcSample delta =
            use_fast ? pmc.sample_end_fast_3(start) : pmc.sample_end(start);

        cyc_samples.push_back(static_cast<double>(delta.counters[0]) /
                              expected_br);
        tsc_samples.push_back(static_cast<double>(delta.cycles) / expected_br);
        bac_samples.push_back(100.0 * static_cast<double>(delta.counters[1]) /
                              expected_br);
        tak_samples.push_back(static_cast<double>(delta.counters[2]) /
                              expected_br);
    }

    auto median_of = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    out.cycles_per_br = median_of(cyc_samples);
    out.tsc_per_br = median_of(tsc_samples);
    out.baclear_pct = median_of(bac_samples);
    out.taken_ratio = median_of(tak_samples);
    out.valid = true;
    return out;
}

std::string format_stride(size_t stride) {
    if (stride >= 1024ULL * 1024ULL) {
        return std::to_string(stride / (1024ULL * 1024ULL)) + "M";
    }
    if (stride >= 1024ULL) {
        return std::to_string(stride / 1024ULL) + "K";
    }
    return std::to_string(stride) + "B";
}

void run_capacity_sweep(PmcSession& pmc, size_t stride, int repeats) {
    static constexpr size_t kBranchCounts[] = {
        16,   32,   64,    96,    128,   160,   192,   224,   256,   288,
        320,  384,  512,   768,   1024,  1536,  2048,  3072,  4096,  5120,
        5632, 6144, 6656,  7168,  8192,  9216,  10240, 11264, 12288, 13312,
        14336, 16384, 20480, 24576,
    };

    std::cout << "\n=== BTB Capacity Sweep (stride=" << format_stride(stride)
              << ") ===\n";
    std::cout << std::setw(8) << "N" << std::setw(11) << "Cyc/Br"
              << std::setw(11) << "TSC/Br" << std::setw(12) << "BAClear%"
              << std::setw(11) << "Taken/Exp" << "\n";

    for (size_t n : kBranchCounts) {
        const RingMetrics m = run_ring_once(pmc, n, stride, repeats);
        if (!m.valid) {
            continue;
        }
        std::cout << std::setw(8) << n << std::setw(11) << std::fixed
                  << std::setprecision(2) << m.cycles_per_br << std::setw(11)
                  << m.tsc_per_br << std::setw(11) << m.baclear_pct << "%"
                  << std::setw(11) << std::setprecision(3) << m.taken_ratio
                  << "\n";
    }
}

void run_matrix_sweep(PmcSession& pmc, int min_k, int max_k, int repeats) {
    static constexpr size_t kGrid[] = {
        2,    3,    4,    5,    6,    7,    8,    9,    10,   12,    14,
        16,   18,   20,   24,   28,   32,   40,   48,   56,   64,    80,
        96,   112,  128,  192,  256,  384,  512,  768,  1024, 1536,  2048,
        3072, 4096, 6144, 8192, 12288, 16384,
    };

    std::cout << "\n=== BTB Stride-vs-Branches Matrix (k=" << min_k << ".."
              << max_k << ") ===\n";
    std::cout << std::setw(9) << "Stride" << std::setw(7) << "2^k"
              << std::setw(11) << "MaxFitN" << std::setw(11) << "FirstEvN"
              << std::setw(11) << "Cyc(fit)" << std::setw(11) << "Cyc(ev)"
              << std::setw(12) << "BAClr(ev)" << "\n";

    for (int k = min_k; k <= max_k; ++k) {
        const size_t stride = 1ULL << k;
        size_t max_fit = 0;
        size_t first_evict = 0;
        double fit_cyc = 0.0;
        double ev_cyc = 0.0;
        double ev_bac = 0.0;

        for (size_t n : kGrid) {
            const RingMetrics m = run_ring_once(pmc, n, stride, repeats);
            if (!m.valid) {
                break;
            }
            if (m.baclear_pct > 25.0) {
                first_evict = n;
                ev_cyc = m.cycles_per_br;
                ev_bac = m.baclear_pct;
                break;
            }
            max_fit = n;
            fit_cyc = m.cycles_per_br;
        }

        // Binary refinement between max_fit and first_evict
        if (first_evict > max_fit + 1 && max_fit > 0) {
            size_t lo = max_fit;
            size_t hi = first_evict;
            while (lo + 1 < hi) {
                const size_t mid = lo + (hi - lo) / 2;
                const RingMetrics m = run_ring_once(pmc, mid, stride, repeats);
                if (!m.valid) {
                    break;
                }
                if (m.baclear_pct > 25.0) {
                    hi = mid;
                    ev_cyc = m.cycles_per_br;
                    ev_bac = m.baclear_pct;
                } else {
                    lo = mid;
                    fit_cyc = m.cycles_per_br;
                }
            }
            max_fit = lo;
            first_evict = hi;
        }

        std::cout << std::setw(9) << format_stride(stride) << std::setw(7) << k
                  << std::setw(11) << max_fit << std::setw(11)
                  << (first_evict ? std::to_string(first_evict) : "none")
                  << std::setw(11) << std::fixed << std::setprecision(2)
                  << fit_cyc << std::setw(11) << ev_cyc << std::setw(11)
                  << ev_bac << "%\n";
    }
}

void run_assoc_sweep(PmcSession& pmc, int max_assoc_n, int repeats) {
    static constexpr int kStrides[] = {16, 18, 20, 22, 24, 25};

    std::cout << "\n=== BTB Single-Set Associativity Sweep (N=1.."
              << max_assoc_n << ") ===\n";

    for (int k : kStrides) {
        const size_t stride = 1ULL << k;
        std::cout << "\n-- Stride = " << format_stride(stride) << " (2^" << k
                  << ") --\n";
        std::cout << std::setw(6) << "N" << std::setw(11) << "Cyc/Br"
                  << std::setw(12) << "BAClear%" << std::setw(11) << "Taken/Exp"
                  << "\n";

        int assoc_cliff = -1;
        for (int n = 1; n <= max_assoc_n; ++n) {
            const RingMetrics m =
                run_ring_once(pmc, static_cast<size_t>(n), stride, repeats);
            if (!m.valid) {
                break;
            }
            std::cout << std::setw(6) << n << std::setw(11) << std::fixed
                      << std::setprecision(2) << m.cycles_per_br
                      << std::setw(11) << m.baclear_pct << "%" << std::setw(11)
                      << std::setprecision(3) << m.taken_ratio << "\n";
            if (assoc_cliff < 0 && m.baclear_pct > 50.0) {
                assoc_cliff = n - 1;
            }
        }
        if (assoc_cliff > 0) {
            std::cout << ">>> Measured ways before >50% BAClear at 2^" << k
                      << ": " << assoc_cliff << "\n";
        }
    }
}

RingMetrics run_addr_ring(PmcSession& pmc,
                          const std::vector<uintptr_t>& addrs,
                          int repeats) {
    RingMetrics out{};
    const size_t n = addrs.size();
    if (n < 2 || n > kMaxSparsePages) {
        return out;
    }

    FixedPageMapper sparse;
    uint8_t jmp_buf[5]{};
    for (size_t i = 0; i + 1 < n; ++i) {
        const int64_t disp = static_cast<int64_t>(addrs[i + 1]) -
                             static_cast<int64_t>(addrs[i] + 5ULL);
        if (std::abs(disp) > kMaxRel32) {
            return out;
        }
        write_jmp_rel32(jmp_buf, static_cast<int32_t>(disp));
        sparse.write_bytes(addrs[i], jmp_buf, sizeof(jmp_buf));
    }

    const int64_t back_disp = static_cast<int64_t>(addrs[0]) -
                              static_cast<int64_t>(addrs[n - 1] + 9ULL);
    if (std::abs(back_disp) > kMaxRel32) {
        return out;
    }
    uint8_t tail_buf[10]{};
    write_loop_tail(tail_buf, static_cast<int32_t>(back_disp));
    sparse.write_bytes(addrs[n - 1], tail_buf, sizeof(tail_buf));
    sparse.finalize_rx();

    const RingFn entry = reinterpret_cast<RingFn>(addrs[0]);
    const uint64_t warmup_rounds = std::max<uint64_t>(16ULL, 2000ULL / n);
    const uint64_t rounds = std::max<uint64_t>(100ULL, 150000ULL / n);
    const double expected_br =
        static_cast<double>(rounds) * static_cast<double>(n);
    const bool use_fast = pmc.can_fast_rdpmc();

    entry(warmup_rounds);

    std::vector<double> cyc_samples;
    std::vector<double> bac_samples;
    std::vector<double> tak_samples;
    cyc_samples.reserve(static_cast<size_t>(repeats));

    for (int r = 0; r < repeats; ++r) {
        const PmcSample start =
            use_fast ? pmc.sample_start_fast_3() : pmc.sample_start();
        entry(rounds);
        const PmcSample delta =
            use_fast ? pmc.sample_end_fast_3(start) : pmc.sample_end(start);

        cyc_samples.push_back(static_cast<double>(delta.counters[0]) /
                              expected_br);
        bac_samples.push_back(100.0 * static_cast<double>(delta.counters[1]) /
                              expected_br);
        tak_samples.push_back(static_cast<double>(delta.counters[2]) /
                              expected_br);
    }

    auto median_of = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    out.cycles_per_br = median_of(cyc_samples);
    out.baclear_pct = median_of(bac_samples);
    out.taken_ratio = median_of(tak_samples);
    out.valid = true;
    return out;
}

void run_tiers_sweep(PmcSession& pmc, bool is_atom, int repeats) {
    static constexpr size_t kTierGrid[] = {
        16,   24,   32,   48,   64,   80,   96,   112,  128,  160,
        192,  224,  256,  288,  320,  384,  448,  512,  640,  768,
        1024, 1280, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 7168,
        8192, 10240, 12288, 14336,
    };

    std::cout << "\n=== BTB L0/L1/L2 Tier Latency Knees (k=4..16) ===\n";
    if (!is_atom) {
        std::cout << std::setw(8) << "Stride" << std::setw(10) << "L0->L1"
                  << std::setw(10) << "L1->L2" << std::setw(10) << "L2_Evict"
                  << "\n";
    } else {
        std::cout << std::setw(8) << "Stride" << std::setw(10) << "L1->L2"
                  << std::setw(10) << "L2_Evict" << "\n";
    }

    for (int k = 4; k <= 16; ++k) {
        const size_t stride = 1ULL << k;
        size_t l0_knee = 0;
        size_t l1_knee = 0;
        size_t l2_evict = 0;

        for (size_t n : kTierGrid) {
            const RingMetrics m = run_ring_once(pmc, n, stride, repeats);
            if (!m.valid) {
                break;
            }
            if (!is_atom) {
                if (l0_knee == 0 && n >= 16 && m.cycles_per_br > 1.45 &&
                    m.baclear_pct < 5.0) {
                    l0_knee = n;
                }
                if (l1_knee == 0 && m.cycles_per_br > 2.55 &&
                    m.baclear_pct < 5.0) {
                    l1_knee = n;
                }
            } else {
                if (l1_knee == 0 && m.cycles_per_br > 1.35 &&
                    m.baclear_pct < 5.0) {
                    l1_knee = n;
                }
            }
            if (l2_evict == 0 && m.baclear_pct > 10.0) {
                l2_evict = n;
                break;
            }
        }

        if (!is_atom) {
            std::cout << std::setw(8) << format_stride(stride) << std::setw(10)
                      << l0_knee << std::setw(10) << l1_knee << std::setw(10)
                      << l2_evict << "\n";
        } else {
            std::cout << std::setw(8) << format_stride(stride) << std::setw(10)
                      << l1_knee << std::setw(10) << l2_evict << "\n";
        }
    }

    static constexpr int kFineStrides[] = {10, 11, 12, 13, 14, 15, 16};
    const int fine_max_n = is_atom ? 20 : 32;
    std::cout << "\n=== Fine Latency Sweep (N=1.." << fine_max_n << ") ===\n";
    for (int k : kFineStrides) {
        const size_t stride = 1ULL << k;
        std::cout << "\n-- Stride " << format_stride(stride) << " (2^" << k
                  << ") --\n";
        for (int n = 1; n <= fine_max_n; ++n) {
            const RingMetrics m =
                run_ring_once(pmc, static_cast<size_t>(n), stride, repeats);
            if (!m.valid) {
                break;
            }
            std::cout << "  N=" << std::setw(2) << n
                      << "  Cyc/Br=" << std::fixed << std::setprecision(2)
                      << std::setw(6) << m.cycles_per_br
                      << "  BAClear=" << std::setw(6) << m.baclear_pct << "%\n";
        }
    }
}

bool build_hash_ring_addrs(uintptr_t base,
                           size_t ways,
                           size_t probes,
                           size_t same_set_stride,
                           int tag_bits,
                           uint64_t mask,
                           std::vector<uintptr_t>& out_addrs) {
    const uint64_t tag_mask = (1ULL << tag_bits) - 1ULL;
    std::vector<uintptr_t> evicts;
    std::vector<uint64_t> used_tags;
    evicts.reserve(ways);
    used_tags.reserve(ways + probes);

    for (size_t i = 0; i < ways; ++i) {
        const uintptr_t addr = base + i * same_set_stride;
        evicts.push_back(addr);
        used_tags.push_back(addr & tag_mask);
    }

    auto fits = [&](uintptr_t candidate, const std::vector<uintptr_t>& pvec) {
        if (candidate < 0x1000000ULL || candidate > 0x70000000ULL) {
            return false;
        }
        const uint64_t cand_tag = candidate & tag_mask;
        for (uint64_t t : used_tags) {
            if (cand_tag == t) {
                return false;
            }
        }
        for (uintptr_t e : evicts) {
            const uintptr_t diff =
                (candidate > e) ? (candidate - e) : (e - candidate);
            if (diff < 16ULL) {
                return false;
            }
        }
        for (uintptr_t p : pvec) {
            const uintptr_t diff =
                (candidate > p) ? (candidate - p) : (p - candidate);
            if (diff < 8ULL) {
                return false;
            }
        }
        return true;
    };

    std::vector<uintptr_t> probe_addrs;
    probe_addrs.reserve(probes);
    for (size_t m = ways + 8; probe_addrs.size() < probes && m < 4096; ++m) {
        const uintptr_t cand = (base + m * same_set_stride) ^ mask;
        if (fits(cand, probe_addrs)) {
            probe_addrs.push_back(cand);
            used_tags.push_back(cand & tag_mask);
        }
    }
    if (probe_addrs.size() < probes) {
        return false;
    }

    // Order: probes first (5B jmp each), evicts last (final eviction has 10B tail)
    out_addrs.clear();
    out_addrs.insert(out_addrs.end(), probe_addrs.begin(), probe_addrs.end());
    out_addrs.insert(out_addrs.end(), evicts.begin(), evicts.end());
    return true;
}

void run_hash_sweep(PmcSession& pmc, bool is_atom, int repeats) {
    constexpr uintptr_t kHashBase = 0x10000020ULL;
    const size_t ways = is_atom ? 8 : 24;
    const size_t probes = is_atom ? 4 : 8;
    const size_t same_set_stride = is_atom ? 65536ULL : 8192ULL;
    const int tag_bits = is_atom ? 26 : 22;

    std::cout << "\n=== BTB Set-Index Hash & XOR-Fold Scan ===\n";
    std::cout << "  ways=" << ways << ", probes=" << probes
              << ", same_set_stride=" << format_stride(same_set_stride)
              << ", tag_bits=" << tag_bits << "\n";

    std::vector<uintptr_t> addrs;
    if (!build_hash_ring_addrs(kHashBase, ways, probes, same_set_stride,
                               tag_bits, 0ULL, addrs)) {
        throw std::runtime_error("Failed to build baseline hash ring");
    }
    const RingMetrics base_m = run_addr_ring(pmc, addrs, repeats);
    std::cout << "  Baseline (mask=0): BAClear=" << std::fixed
              << std::setprecision(2) << base_m.baclear_pct
              << "%, Cyc/Br=" << base_m.cycles_per_br
              << ", Taken/Exp=" << std::setprecision(3) << base_m.taken_ratio
              << "\n";

    std::cout << "\n-- Phase 1: Single-Bit Scan (a = 3..25) --\n";
    std::cout << std::setw(6) << "Bit" << std::setw(11) << "Cyc/Br"
              << std::setw(12) << "BAClear%" << "  Role\n";

    std::vector<int> index_bits;
    for (int a = 3; a <= 25; ++a) {
        const uint64_t mask = 1ULL << a;
        if (!build_hash_ring_addrs(kHashBase, ways, probes, same_set_stride,
                                   tag_bits, mask, addrs)) {
            std::cout << std::setw(6) << a << "  SKIP (address conflict)\n";
            continue;
        }
        const RingMetrics m = run_addr_ring(pmc, addrs, repeats);
        const char* role = (m.baclear_pct < 5.0)
                               ? "INDEX"
                               : ((m.baclear_pct > 20.0) ? "SAME-SET"
                                                         : "PARTIAL");
        if (m.baclear_pct < 20.0) {
            index_bits.push_back(a);
        }
        std::cout << std::setw(6) << a << std::setw(11) << std::fixed
                  << std::setprecision(2) << m.cycles_per_br << std::setw(11)
                  << m.baclear_pct << "%  " << role << "\n";
    }

    std::cout << "\n-- Phase 2: Pairwise XOR-Fold Scan --\n";
    std::vector<std::pair<int, int>> folds;
    for (size_t i = 0; i < index_bits.size(); ++i) {
        const int a = index_bits[i];
        for (int b = a + 1; b <= 25; ++b) {
            const uint64_t mask = (1ULL << a) | (1ULL << b);
            if (!build_hash_ring_addrs(kHashBase, ways, probes, same_set_stride,
                                       tag_bits, mask, addrs)) {
                continue;
            }
            const RingMetrics m = run_addr_ring(pmc, addrs, repeats);
            if (m.baclear_pct > 15.0) {
                folds.emplace_back(a, b);
                std::cout << "  FOLD (" << std::setw(2) << a << ", "
                          << std::setw(2) << b << "): BAClear=" << std::fixed
                          << std::setprecision(2) << m.baclear_pct
                          << "%, Cyc/Br=" << m.cycles_per_br << "\n";
            }
        }
    }
    if (folds.empty()) {
        std::cout << "  No pairwise XOR folds detected across bits 3..25 "
                     "(linear index bits confirmed).\n";
    }
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --mode capacity|matrix|assoc|tiers|hash|all  (default: all)\n"
              << "  --core <id>                       CPU core ID (default: 4)\n"
              << "  --counters <c0,c1,c2>             Override cycles,baclear,taken IDs\n"
              << "  --stride <bytes>                  Capacity sweep stride (default: 16)\n"
              << "  --min-k <k>                       Matrix min stride log2 (default: 4)\n"
              << "  --max-k <k>                       Matrix max stride log2 (default: 25)\n"
              << "  --max-assoc-n <N>                 Max N for assoc sweep (default: 48)\n"
              << "  --repeats <R>                     Repeats per point (default: 3)\n";
}

Config parse_args(int argc, char* argv[]) {
    Config cfg;
    auto next_arg = [&](int& i, const std::string& flag) -> std::string {
        if (i + 1 >= argc) {
            throw std::invalid_argument("Missing value for " + flag);
        }
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--mode") {
            const std::string m = next_arg(i, arg);
            if (m == "capacity") {
                cfg.mode = CharMode::kCapacity;
            } else if (m == "matrix") {
                cfg.mode = CharMode::kMatrix;
            } else if (m == "assoc") {
                cfg.mode = CharMode::kAssoc;
            } else if (m == "tiers") {
                cfg.mode = CharMode::kTiers;
            } else if (m == "hash") {
                cfg.mode = CharMode::kHash;
            } else if (m == "all") {
                cfg.mode = CharMode::kAll;
            } else {
                throw std::invalid_argument("Unknown mode: " + m);
            }
        } else if (arg == "--core") {
            cfg.core_id = std::stoi(next_arg(i, arg));
        } else if (arg == "--counters") {
            cfg.counters_csv = next_arg(i, arg);
        } else if (arg == "--stride") {
            cfg.cap_stride = std::stoi(next_arg(i, arg));
        } else if (arg == "--min-k") {
            cfg.min_k = std::stoi(next_arg(i, arg));
        } else if (arg == "--max-k") {
            cfg.max_k = std::stoi(next_arg(i, arg));
        } else if (arg == "--max-assoc-n") {
            cfg.max_assoc_n = std::stoi(next_arg(i, arg));
        } else if (arg == "--repeats") {
            cfg.repeats = std::stoi(next_arg(i, arg));
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }
    return cfg;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        Config cfg = parse_args(argc, argv);
        const bool is_atom = arrow_lake::is_atom_core(cfg.core_id);
        if (cfg.counters_csv.empty()) {
            cfg.counters_csv = is_atom ? "100,212,226" : "100,211,224";
        }
        const auto counter_ids = arrow_lake::parse_counter_ids(cfg.counters_csv);
        if (counter_ids.size() < 3) {
            throw std::invalid_argument(
                "Need 3 counters: cycles,baclear,near_taken");
        }

        PmcSession pmc(cfg.core_id, counter_ids);
        arrow_lake::set_high_priority();
        arrow_lake::warmup_cpu();

        std::cout << "BTB Characterization (core=" << cfg.core_id << " ["
                  << (is_atom ? "E-core/Skymont" : "P-core/Lion Cove")
                  << "], counters=" << cfg.counters_csv << ")\n";

        if (cfg.mode == CharMode::kCapacity || cfg.mode == CharMode::kAll) {
            run_capacity_sweep(pmc, static_cast<size_t>(cfg.cap_stride),
                               cfg.repeats);
            if (cfg.mode == CharMode::kAll) {
                run_capacity_sweep(pmc, 32, cfg.repeats);
            }
        }
        if (cfg.mode == CharMode::kMatrix || cfg.mode == CharMode::kAll) {
            run_matrix_sweep(pmc, cfg.min_k, cfg.max_k, cfg.repeats);
        }
        if (cfg.mode == CharMode::kAssoc || cfg.mode == CharMode::kAll) {
            run_assoc_sweep(pmc, cfg.max_assoc_n, cfg.repeats);
        }
        if (cfg.mode == CharMode::kTiers) {
            run_tiers_sweep(pmc, is_atom, cfg.repeats);
        }
        if (cfg.mode == CharMode::kHash) {
            run_hash_sweep(pmc, is_atom, cfg.repeats);
        }

        arrow_lake::restore_normal_priority();
        return 0;
    } catch (const std::exception& ex) {
        arrow_lake::restore_normal_priority();
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
