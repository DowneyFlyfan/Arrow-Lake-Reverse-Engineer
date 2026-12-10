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
#include <utility>
#include <vector>

namespace {

using arrow_lake::CodeBuffer;
using arrow_lake::CodeEmitter;
using arrow_lake::FixedPageMapper;
using arrow_lake::MeasuredCallFn;
using arrow_lake::PmcSample;
using arrow_lake::PmcSession;

using RingFn = void (*)(uint64_t);
using PatCondFn = void (*)(uint64_t id_sel, const uint8_t* outcomes,
                           uint64_t* out_deltas, const uint32_t* hw_idx);

constexpr uintptr_t kSparseBase = 0x10000000ULL;
constexpr size_t kMaxContigBytes = 32ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxSparsePages = 512;
constexpr int64_t kMaxRel32 = 0x7EFE0000LL;

enum class ProbeMode { kBtbTiers, kBtbHash, kPhr, kIbp, kTage, kRsb, kAll };

struct Config {
    ProbeMode mode = ProbeMode::kAll;
    int core_id = 4;
    int repeats = 3;
    int iters = 1000;
};

struct RingMetrics {
    double cyc_per_br = 0.0;
    double m1_per_br = 0.0;
    double m2_per_br = 0.0;
    bool valid = false;
};

double median_of(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void write_jmp_rel32(uint8_t* dst, int32_t disp) {
    dst[0] = 0xE9;
    std::memcpy(dst + 1, &disp, sizeof(disp));
}

void write_indirect_tail(uint8_t* slot, uintptr_t slot_addr,
                         uintptr_t loop_start) {
    // dec rdi (3B); lea r11, [rip+loop] (7B); lea r9, [rip+exit] (7B);
    // cmovz r11, r9 (4B); jmp r11 (3B); exit: ret (1B) => total 25B
    slot[0] = 0x48;
    slot[1] = 0xFF;
    slot[2] = 0xCF;

    slot[3] = 0x4C;
    slot[4] = 0x8D;
    slot[5] = 0x1D;
    const int32_t disp_loop =
        static_cast<int32_t>(static_cast<int64_t>(loop_start) -
                             static_cast<int64_t>(slot_addr + 10ULL));
    std::memcpy(slot + 6, &disp_loop, sizeof(disp_loop));

    slot[10] = 0x4C;
    slot[11] = 0x8D;
    slot[12] = 0x0D;
    const int32_t disp_exit = 7;  // exit is at slot_addr + 24, next rip = +17
    std::memcpy(slot + 13, &disp_exit, sizeof(disp_exit));

    slot[17] = 0x4D;
    slot[18] = 0x0F;
    slot[19] = 0x44;
    slot[20] = 0xD9;  // cmovz r11, r9
    slot[21] = 0x41;
    slot[22] = 0xFF;
    slot[23] = 0xE3;  // jmp r11
    slot[24] = 0xC3;  // ret
}

void write_jnz_tail(uint8_t* slot, int32_t jnz_disp) {
    slot[0] = 0x48;
    slot[1] = 0xFF;
    slot[2] = 0xCF;  // dec rdi
    slot[3] = 0x0F;
    slot[4] = 0x85;
    std::memcpy(slot + 5, &jnz_disp, sizeof(jnz_disp));
    slot[9] = 0xC3;  // ret
}

void write_jnz_tail_padded(uint8_t* slot, int32_t jnz_disp, int add_uops) {
    size_t pos = 0;
    for (int i = 0; i < add_uops; ++i) {
        // add r8d, 1 (41 83 C0 01)
        slot[pos++] = 0x41;
        slot[pos++] = 0x83;
        slot[pos++] = 0xC0;
        slot[pos++] = 0x01;
    }
    slot[pos++] = 0x48;
    slot[pos++] = 0xFF;
    slot[pos++] = 0xCF;  // dec rdi
    slot[pos++] = 0x0F;
    slot[pos++] = 0x85;
    const int32_t adj = jnz_disp - static_cast<int32_t>(add_uops * 4);
    std::memcpy(slot + pos, &adj, sizeof(adj));
    pos += 4;
    slot[pos++] = 0xC3;
}

RingMetrics run_ring_custom(PmcSession& pmc, size_t num_branches, size_t stride,
                            bool indirect_tail, int repeats,
                            int pad_uops = 0) {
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
        const uint64_t needed = span + static_cast<uint64_t>(pad_uops) * 4ULL + 128ULL;
        if (needed > kMaxContigBytes) {
            return out;
        }
        contig = std::make_unique<CodeBuffer>(static_cast<size_t>(needed));
        uint8_t* base = contig->data();
        const uintptr_t base_addr = contig->base_addr();
        const int32_t step_disp = static_cast<int32_t>(stride) - 5;
        for (size_t i = 0; i < last_idx; ++i) {
            write_jmp_rel32(base + 16 + i * stride, step_disp);
        }
        if (indirect_tail) {
            write_indirect_tail(base + 16 + span, base_addr + 16ULL + span,
                                base_addr + 16ULL);
        } else if (pad_uops > 0) {
            const int64_t back_disp = -static_cast<int64_t>(span + 9ULL);
            write_jnz_tail_padded(base + 16 + span,
                                  static_cast<int32_t>(back_disp), pad_uops);
        } else {
            const int64_t back_disp = -static_cast<int64_t>(span + 9ULL);
            write_jnz_tail(base + 16 + span, static_cast<int32_t>(back_disp));
        }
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
        if (indirect_tail && static_cast<int64_t>(span + 10ULL) <= kMaxRel32) {
            uint8_t tail[25]{};
            write_indirect_tail(tail, a_last, a0);
            sparse->write_bytes(a_last, tail, sizeof(tail));
        } else if (!indirect_tail &&
                   static_cast<int64_t>(span + 9ULL) <= kMaxRel32) {
            uint8_t tail[10]{};
            write_jnz_tail(tail, -static_cast<int32_t>(span + 9ULL));
            sparse->write_bytes(a_last, tail, sizeof(tail));
        } else {
            const uintptr_t mid = kSparseBase + (span / 2ULL) + 256ULL;
            const int64_t to_mid =
                static_cast<int64_t>(mid) - static_cast<int64_t>(a_last + 9ULL);
            const int64_t to_a0 =
                static_cast<int64_t>(a0) - static_cast<int64_t>(mid + 5ULL);
            if (std::abs(to_mid) > kMaxRel32 || std::abs(to_a0) > kMaxRel32) {
                return out;
            }
            uint8_t tail[10]{};
            write_jnz_tail(tail, static_cast<int32_t>(to_mid));
            sparse->write_bytes(a_last, tail, sizeof(tail));
            write_jmp_rel32(jmp_buf, static_cast<int32_t>(to_a0));
            sparse->write_bytes(mid, jmp_buf, sizeof(jmp_buf));
        }
        sparse->finalize_rx();
        entry = reinterpret_cast<RingFn>(a0);
    }

    const uint64_t warmup = std::max<uint64_t>(8ULL, 2000ULL / num_branches);
    const uint64_t rounds = std::max<uint64_t>(40ULL, 160000ULL / num_branches);
    const double expected_br =
        static_cast<double>(rounds) * static_cast<double>(num_branches);
    const bool use_fast = pmc.can_fast_rdpmc();

    entry(warmup);
    std::vector<double> c0, c1, c2;
    for (int r = 0; r < repeats; ++r) {
        const PmcSample s =
            use_fast ? pmc.sample_start_fast_3() : pmc.sample_start();
        entry(rounds);
        const PmcSample d =
            use_fast ? pmc.sample_end_fast_3(s) : pmc.sample_end(s);
        c0.push_back(static_cast<double>(d.counters[0]) / expected_br);
        c1.push_back(100.0 * static_cast<double>(d.counters[1]) / expected_br);
        c2.push_back(100.0 * static_cast<double>(d.counters[2]) / expected_br);
    }
    out.cyc_per_br = median_of(c0);
    out.m1_per_br = median_of(c1);
    out.m2_per_br = median_of(c2);
    out.valid = true;
    return out;
}

RingMetrics run_addr_list(PmcSession& pmc, const std::vector<uintptr_t>& addrs,
                          int repeats) {
    RingMetrics out{};
    if (addrs.size() < 2) {
        return out;
    }
    FixedPageMapper sparse;
    const size_t n = addrs.size();
    for (size_t i = 0; i + 1 < n; ++i) {
        const int64_t disp = static_cast<int64_t>(addrs[i + 1]) -
                             static_cast<int64_t>(addrs[i] + 5ULL);
        if (std::abs(disp) > kMaxRel32) {
            return out;
        }
        uint8_t jmp_buf[5]{};
        write_jmp_rel32(jmp_buf, static_cast<int32_t>(disp));
        sparse.write_bytes(addrs[i], jmp_buf, sizeof(jmp_buf));
    }
    const int64_t back_disp = static_cast<int64_t>(addrs[0]) -
                              static_cast<int64_t>(addrs[n - 1] + 9ULL);
    if (std::abs(back_disp) > kMaxRel32) {
        return out;
    }
    uint8_t tail_buf[10]{};
    write_jnz_tail(tail_buf, static_cast<int32_t>(back_disp));
    sparse.write_bytes(addrs[n - 1], tail_buf, sizeof(tail_buf));
    sparse.finalize_rx();

    auto entry = reinterpret_cast<RingFn>(addrs[0]);
    const uint64_t warmup = std::max<uint64_t>(16ULL, 2000ULL / n);
    const uint64_t rounds = std::max<uint64_t>(100ULL, 160000ULL / n);
    const double expected_br = static_cast<double>(rounds * n);
    const bool use_fast = pmc.can_fast_rdpmc();

    entry(warmup);
    std::vector<double> c0, c1, c2;
    for (int r = 0; r < repeats; ++r) {
        const PmcSample s =
            use_fast ? pmc.sample_start_fast_3() : pmc.sample_start();
        entry(rounds);
        const PmcSample d =
            use_fast ? pmc.sample_end_fast_3(s) : pmc.sample_end(s);
        c0.push_back(static_cast<double>(d.counters[0]) / expected_br);
        c1.push_back(100.0 * static_cast<double>(d.counters[1]) / expected_br);
        c2.push_back(100.0 * static_cast<double>(d.counters[2]) / expected_br);
    }
    out.cyc_per_br = median_of(c0);
    out.m1_per_br = median_of(c1);
    out.m2_per_br = median_of(c2);
    out.valid = true;
    return out;
}

std::string fmt_bytes(size_t b) {
    if (b >= (1ULL << 20)) {
        return std::to_string(b >> 20) + "M";
    }
    if (b >= (1ULL << 10)) {
        return std::to_string(b >> 10) + "K";
    }
    return std::to_string(b) + "B";
}

// ---------- Mode 1: btb-tiers (LSD-defeated tiers, DSB/L1I, sub-block, target width) ----------

void run_subblock_probe(int core_id, bool is_atom, int repeats) {
    const auto ids =
        arrow_lake::parse_counter_ids(is_atom ? "100,231,212" : "100,211,224");
    PmcSession pmc(core_id, ids);

    std::cout << "\n=== BTB Sub-Block Capacity (Branches inside 64B line, core="
              << core_id << ") ===\n";
    for (int step : {5, 8, 16, 32}) {
        std::cout << "-- Spacing = " << step << "B --\n"
                  << std::setw(4) << "K" << std::setw(10) << "Cyc/Br"
                  << std::setw(12) << (is_atom ? "BtClear%" : "BAClear%")
                  << std::setw(12) << (is_atom ? "BAClear%" : "Taken%")
                  << "\n";
        for (int k = 1; k <= 12; ++k) {
            const int total_bytes = (k - 1) * step + 25;
            if (total_bytes > 64) {
                break;
            }
            CodeBuffer buf(4096);
            uint8_t* base = buf.data();
            const uintptr_t entry_addr = buf.base_addr() + 64ULL;  // 64B aligned
            uint8_t* p = base + 64ULL;
            for (int i = 0; i + 1 < k; ++i) {
                write_jmp_rel32(p + static_cast<size_t>(i * step),
                                step - 5);
            }
            write_indirect_tail(p + static_cast<size_t>((k - 1) * step),
                                entry_addr + static_cast<size_t>((k - 1) * step),
                                entry_addr);
            buf.finalize_rx();
            auto fn = reinterpret_cast<RingFn>(entry_addr);
            const uint64_t rounds = 100000ULL / static_cast<uint64_t>(k);
            const double exp_br = static_cast<double>(rounds * k);
            fn(100);
            std::vector<double> c0, c1, c2;
            for (int r = 0; r < repeats; ++r) {
                const PmcSample s = pmc.sample_start_fast_3();
                fn(rounds);
                const PmcSample d = pmc.sample_end_fast_3(s);
                c0.push_back(static_cast<double>(d.counters[0]) / exp_br);
                c1.push_back(100.0 * static_cast<double>(d.counters[1]) /
                             exp_br);
                c2.push_back(100.0 * static_cast<double>(d.counters[2]) /
                             exp_br);
            }
            std::cout << std::setw(4) << k << std::setw(10) << std::fixed
                      << std::setprecision(2) << median_of(c0) << std::setw(11)
                      << median_of(c1) << "%" << std::setw(11)
                      << median_of(c2) << "%\n";
        }
    }
}

void run_target_offset_width(int core_id, bool is_atom, int repeats) {
    const auto ids =
        arrow_lake::parse_counter_ids(is_atom ? "100,231,212" : "100,211,224");
    PmcSession pmc(core_id, ids);

    std::cout << "\n=== BTB Target-Offset Compression Width Check (core="
              << core_id << ") ===\n";
    // N=2 ping-pong across distance D = 2^8 .. 2^30
    std::cout << "-- 2-Branch Ping-Pong Across Offset D = 2^k --\n"
              << std::setw(6) << "log2D" << std::setw(10) << "Cyc/Br"
              << std::setw(12) << (is_atom ? "BtClear%" : "BAClear%")
              << std::setw(12) << (is_atom ? "BAClear%" : "Taken%") << "\n";
    for (int k = 8; k <= 30; ++k) {
        const size_t dist = 1ULL << k;
        std::vector<uintptr_t> addrs = {kSparseBase + 16ULL,
                                        kSparseBase + 16ULL + dist};
        if (dist < 4096ULL) {
            CodeBuffer buf(8192);
            uint8_t* p = buf.data();
            const int32_t fwd = static_cast<int32_t>(dist) - 5;
            write_jmp_rel32(p + 16, fwd);
            write_jnz_tail(p + 16 + dist, -static_cast<int32_t>(dist + 9ULL));
            buf.finalize_rx();
            auto fn = reinterpret_cast<RingFn>(buf.base_addr() + 16ULL);
            fn(500);
            std::vector<double> c0, c1, c2;
            const double exp_br = 160000.0;
            for (int r = 0; r < repeats; ++r) {
                const PmcSample s = pmc.sample_start_fast_3();
                fn(80000);
                const PmcSample d = pmc.sample_end_fast_3(s);
                c0.push_back(static_cast<double>(d.counters[0]) / exp_br);
                c1.push_back(100.0 * static_cast<double>(d.counters[1]) /
                             exp_br);
                c2.push_back(100.0 * static_cast<double>(d.counters[2]) /
                             exp_br);
            }
            std::cout << std::setw(6) << k << std::setw(10) << std::fixed
                      << std::setprecision(2) << median_of(c0) << std::setw(11)
                      << median_of(c1) << "%" << std::setw(11)
                      << median_of(c2) << "%\n";
        } else {
            const RingMetrics m = run_addr_list(pmc, addrs, repeats);
            if (!m.valid) {
                continue;
            }
            std::cout << std::setw(6) << k << std::setw(10) << std::fixed
                      << std::setprecision(2) << m.cyc_per_br << std::setw(11)
                      << m.m1_per_br << "%" << std::setw(11) << m.m2_per_br
                      << "%\n";
        }
    }

    // Same-set associativity when each branch's target differs by +D
    // Keep same-set sources at stride_set = 8K (P) / 64K (E), alternating to
    // target stubs at source + D so high target-offset bits must be stored.
    const size_t set_stride = is_atom ? 65536ULL : 8192ULL;
    const size_t max_w = is_atom ? 10 : 28;
    std::cout << "\n-- Single-Set Ways vs Far-Target Displacement D (core="
              << core_id << ") --\n";
    for (int log_d : {14, 18, 22, 26, 30}) {
        const size_t disp_d = (1ULL << log_d) + 32ULL;
        size_t max_ok = 0;
        for (size_t w = 2; w <= max_w; ++w) {
            std::vector<uintptr_t> seq;
            seq.reserve(w * 2);
            bool ok = true;
            for (size_t i = 0; i < w; ++i) {
                const uintptr_t src = kSparseBase + 16ULL + i * set_stride;
                const uintptr_t dst = src + disp_d;
                if (dst > 0x70000000ULL) {
                    ok = false;
                    break;
                }
                seq.push_back(src);
                seq.push_back(dst);
            }
            if (!ok) {
                break;
            }
            const RingMetrics m = run_addr_list(pmc, seq, repeats);
            if (!m.valid) {
                break;
            }
            const double bac = is_atom ? m.m2_per_br : m.m1_per_br;
            if (bac < 10.0) {
                max_ok = w;
            } else {
                std::cout << "  log2(D)=" << std::setw(2) << log_d
                          << " -> MaxCleanSetPairs=" << max_ok << " (at W=" << w
                          << ": Cyc/Br=" << std::fixed << std::setprecision(2)
                          << m.cyc_per_br << ", BAClr=" << bac << "%)\n";
                max_ok = std::numeric_limits<size_t>::max();
                break;
            }
        }
        if (max_ok != std::numeric_limits<size_t>::max()) {
            std::cout << "  log2(D)=" << std::setw(2) << log_d
                      << " -> MaxCleanSetPairs>=" << max_ok << "\n";
        }
    }
}

void run_btb_tiers(int core_id, int repeats) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    std::cout << "\n=== Deep BTB Tiers & L0/L1/L2 Deconfounding (core=" << core_id
              << " [" << (is_atom ? "E-core/Skymont" : "P-core/Lion Cove")
              << "]) ===\n";

    if (!is_atom) {
        const std::vector<size_t> strides = {
            16ULL,   32ULL,   64ULL,   128ULL,  256ULL,   512ULL,  1024ULL,
            2048ULL, 4096ULL, 8192ULL, 16384ULL, 32768ULL, 65536ULL};
        std::vector<size_t> n_list;
        for (size_t n = 1; n <= 36; ++n) {
            if (n <= 12 || n % 2 == 0 || (n >= 20 && n <= 34)) {
                n_list.push_back(n);
            }
        }
        for (size_t n : {40ULL, 48ULL, 64ULL, 80ULL, 96ULL, 112ULL, 128ULL,
                         160ULL, 192ULL, 224ULL, 256ULL, 320ULL, 384ULL,
                         512ULL, 768ULL, 1024ULL, 1536ULL, 2048ULL,
                         3072ULL, 4096ULL, 5120ULL, 6144ULL, 7168ULL,
                         8192ULL, 10240ULL, 12288ULL, 13312ULL}) {
            n_list.push_back(n);
        }
        std::vector<std::vector<RingMetrics>> pass_a(
            strides.size(), std::vector<RingMetrics>(n_list.size()));
        std::vector<std::vector<RingMetrics>> pass_b(
            strides.size(), std::vector<RingMetrics>(n_list.size()));
        {
            PmcSession pmc_a(core_id,
                             arrow_lake::parse_counter_ids("100,232,233"));
            for (size_t si = 0; si < strides.size(); ++si) {
                for (size_t ni = 0; ni < n_list.size(); ++ni) {
                    const size_t n = n_list[ni];
                    pass_a[si][ni] = run_ring_custom(pmc_a, n, strides[si],
                                                     n <= 40, repeats);
                    if (!pass_a[si][ni].valid) {
                        break;
                    }
                }
            }
        }
        {
            PmcSession pmc_b(core_id,
                             arrow_lake::parse_counter_ids("100,211,224"));
            for (size_t si = 0; si < strides.size(); ++si) {
                for (size_t ni = 0; ni < n_list.size(); ++ni) {
                    if (!pass_a[si][ni].valid) {
                        break;
                    }
                    const size_t n = n_list[ni];
                    pass_b[si][ni] = run_ring_custom(pmc_b, n, strides[si],
                                                     n <= 40, repeats);
                }
            }
        }
        for (size_t si = 0; si < strides.size(); ++si) {
            std::cout << "\n-- Stride " << fmt_bytes(strides[si])
                      << " (LSD-defeated indirect tail) --\n"
                      << std::setw(6) << "N" << std::setw(9) << "Cyc/Br"
                      << std::setw(11) << "DsbUop%/B" << std::setw(12)
                      << "I$Stall%/B" << std::setw(10) << "BAClr%" << "\n";
            for (size_t ni = 0; ni < n_list.size(); ++ni) {
                const auto& ma = pass_a[si][ni];
                const auto& mb = pass_b[si][ni];
                if (!ma.valid) {
                    break;
                }
                std::cout << std::setw(6) << n_list[ni] << std::setw(9)
                          << std::fixed << std::setprecision(2) << mb.cyc_per_br
                          << std::setw(10) << (ma.m1_per_br / 100.0)
                          << std::setw(11) << ma.m2_per_br << "%"
                          << std::setw(9) << mb.m1_per_br << "%\n";
            }
        }

        PmcSession pmc_l0(core_id,
                          arrow_lake::parse_counter_ids("100,232,233"));
        std::cout << "\n=== Lion Cove L0 BTB Probe (96-uop tail defeats LSD "
                     "for N=1..36) ===\n";
        for (size_t stride : {64ULL, 128ULL, 256ULL, 512ULL, 1024ULL}) {
            std::cout << "\n-- Stride " << fmt_bytes(stride) << " (No-LSD) --\n"
                      << std::setw(6) << "N" << std::setw(9) << "Cyc/Br"
                      << std::setw(11) << "DsbUop/Br" << "\n";
            for (size_t n : {1ULL, 2ULL, 4ULL, 6ULL, 8ULL, 9ULL, 10ULL, 12ULL,
                             14ULL, 16ULL, 17ULL, 18ULL, 20ULL, 24ULL, 25ULL,
                             28ULL, 32ULL, 36ULL}) {
                const RingMetrics ma =
                    run_ring_custom(pmc_l0, n, stride, false, repeats, 96);
                if (!ma.valid) {
                    break;
                }
                std::cout << std::setw(6) << n << std::setw(9) << std::fixed
                          << std::setprecision(2) << ma.cyc_per_br
                          << std::setw(11) << (ma.m1_per_br / 100.0) << "\n";
            }
        }
    } else {
        const std::vector<size_t> strides = {
            16ULL,   32ULL,   64ULL,   128ULL,  256ULL,   512ULL,  1024ULL,
            2048ULL, 4096ULL, 8192ULL, 16384ULL, 32768ULL, 65536ULL};
        const std::vector<size_t> n_list = {
            1ULL,    2ULL,    3ULL,    4ULL,    5ULL,    6ULL,    7ULL,
            8ULL,    9ULL,    10ULL,   12ULL,   14ULL,   16ULL,   17ULL,
            18ULL,   20ULL,   24ULL,   32ULL,   40ULL,   48ULL,   64ULL,
            80ULL,   96ULL,   128ULL,  160ULL,  192ULL,  256ULL,  384ULL,
            512ULL,  640ULL,  768ULL,  896ULL,  1024ULL, 1280ULL, 1536ULL,
            2048ULL, 3072ULL, 4096ULL, 6144ULL, 8192ULL, 9216ULL};

        std::vector<std::vector<RingMetrics>> pass_a(
            strides.size(), std::vector<RingMetrics>(n_list.size()));
        std::vector<std::vector<RingMetrics>> pass_b(
            strides.size(), std::vector<RingMetrics>(n_list.size()));
        {
            PmcSession pmc_a(core_id,
                             arrow_lake::parse_counter_ids("100,231,212"));
            for (size_t si = 0; si < strides.size(); ++si) {
                for (size_t ni = 0; ni < n_list.size(); ++ni) {
                    const size_t n = n_list[ni];
                    pass_a[si][ni] = run_ring_custom(pmc_a, n, strides[si],
                                                     n <= 24, repeats);
                    if (!pass_a[si][ni].valid) {
                        break;
                    }
                }
            }
        }
        {
            PmcSession pmc_b(core_id,
                             arrow_lake::parse_counter_ids("100,234,226"));
            for (size_t si = 0; si < strides.size(); ++si) {
                for (size_t ni = 0; ni < n_list.size(); ++ni) {
                    if (!pass_a[si][ni].valid) {
                        break;
                    }
                    const size_t n = n_list[ni];
                    pass_b[si][ni] = run_ring_custom(pmc_b, n, strides[si],
                                                     n <= 24, repeats);
                }
            }
        }
        for (size_t si = 0; si < strides.size(); ++si) {
            std::cout << "\n-- Stride " << fmt_bytes(strides[si])
                      << " (Skymont L1 BtClear vs L2 BAClear) --\n"
                      << std::setw(6) << "N" << std::setw(9) << "Cyc/Br"
                      << std::setw(11) << "BtClear%" << std::setw(11)
                      << "BAClear%" << std::setw(11) << "ICacheMs%" << "\n";
            for (size_t ni = 0; ni < n_list.size(); ++ni) {
                const auto& ma = pass_a[si][ni];
                const auto& mb = pass_b[si][ni];
                if (!ma.valid) {
                    break;
                }
                std::cout << std::setw(6) << n_list[ni] << std::setw(9)
                          << std::fixed << std::setprecision(2) << ma.cyc_per_br
                          << std::setw(10) << ma.m1_per_br << "%"
                          << std::setw(10) << ma.m2_per_br << "%"
                          << std::setw(10) << mb.m1_per_br << "%\n";
            }
        }
    }

    run_subblock_probe(core_id, is_atom, repeats);
    run_target_offset_width(core_id, is_atom, repeats);
}

// ---------- Mode 2: btb-hash (disjoint-bit hash, Skymont L1/L2, VA Tag scan) ----------

bool build_disjoint_hash_addrs(uintptr_t base, size_t ways, size_t probes,
                               int min_hi_bit, int tag_bits, uint64_t mask,
                               std::vector<uintptr_t>& out_addrs) {
    std::vector<int> avail_bits;
    for (int b = min_hi_bit; b <= 29; ++b) {
        if (((mask >> b) & 1ULL) == 0) {
            avail_bits.push_back(b);
        }
    }
    if (avail_bits.size() < 7) {
        return false;
    }

    const uint64_t tag_mask =
        (tag_bits >= 64) ? ~0ULL : ((1ULL << tag_bits) - 1ULL);
    auto encode_idx = [&](size_t m) -> uintptr_t {
        uintptr_t off = 0;
        for (size_t bit = 0; bit < avail_bits.size() && (1ULL << bit) <= m;
             ++bit) {
            if ((m >> bit) & 1ULL) {
                off |= (1ULL << avail_bits[bit]);
            }
        }
        return off;
    };

    std::vector<uintptr_t> evicts;
    std::vector<uintptr_t> pvec;
    std::vector<uint64_t> used_tags;
    for (size_t i = 0; i < ways; ++i) {
        const uintptr_t addr = base + encode_idx(i);
        if (addr < 0x1000000ULL || addr > 0x70000000ULL) {
            return false;
        }
        evicts.push_back(addr);
        used_tags.push_back(addr & tag_mask);
    }

    auto ok_cand = [&](uintptr_t cand) -> bool {
        if (cand < 0x1000000ULL || cand > 0x70000000ULL) {
            return false;
        }
        const uint64_t ct = cand & tag_mask;
        for (uint64_t t : used_tags) {
            if (ct == t) {
                return false;
            }
        }
        for (uintptr_t e : evicts) {
            const uintptr_t diff = (cand > e) ? (cand - e) : (e - cand);
            if (diff < 16ULL) {
                return false;
            }
        }
        for (uintptr_t p : pvec) {
            const uintptr_t diff = (cand > p) ? (cand - p) : (p - cand);
            if (diff < 16ULL) {
                return false;
            }
        }
        return true;
    };

    for (size_t m = ways; pvec.size() < probes && m < 128; ++m) {
        const uintptr_t cand = (base + encode_idx(m)) ^ mask;
        if (ok_cand(cand)) {
            pvec.push_back(cand);
            used_tags.push_back(cand & tag_mask);
        }
    }
    if (pvec.size() < probes) {
        return false;
    }

    out_addrs.clear();
    out_addrs.insert(out_addrs.end(), pvec.begin(), pvec.end());
    out_addrs.insert(out_addrs.end(), evicts.begin(), evicts.end());
    return true;
}

void run_btb_hash(int core_id, int repeats) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const auto ids =
        arrow_lake::parse_counter_ids(is_atom ? "100,212,231" : "100,211,224");
    PmcSession pmc(core_id, ids);

    constexpr uintptr_t kHashBase = 0x10000020ULL;
    const size_t ways = is_atom ? 8 : 24;
    const size_t probes = is_atom ? 4 : 8;
    const int min_hi_bit = is_atom ? 16 : 13;
    const int tag_bits = is_atom ? 26 : 22;

    std::cout << "\n=== Disjoint-Bit BTB Set-Index Hash Scan (core=" << core_id
              << ", ways=" << ways << ", probes=" << probes
              << ", min_hi_bit=" << min_hi_bit << ") ===\n";

    std::vector<uintptr_t> addrs;
    if (!build_disjoint_hash_addrs(kHashBase, ways, probes, min_hi_bit,
                                   tag_bits, 0ULL, addrs)) {
        throw std::runtime_error("Failed to build baseline disjoint hash ring");
    }
    const RingMetrics base_m = run_addr_list(pmc, addrs, repeats);
    std::cout << "  Baseline (mask=0): Cyc/Br=" << std::fixed
              << std::setprecision(2) << base_m.cyc_per_br
              << ", BAClear=" << base_m.m1_per_br << "%"
              << (is_atom ? ", BtClear=" : ", Taken=") << base_m.m2_per_br
              << "%\n";

    std::cout << "\n-- Phase 1: Single-Bit Scan (a = 3..28) --\n"
              << std::setw(5) << "Bit" << std::setw(10) << "Cyc/Br"
              << std::setw(11) << "BAClear%" << std::setw(11)
              << (is_atom ? "BtClear%" : "Taken%") << "  Role\n";

    std::vector<int> cand_bits;
    for (int a = 3; a <= 28; ++a) {
        if (!build_disjoint_hash_addrs(kHashBase, ways, probes, min_hi_bit,
                                       tag_bits, 1ULL << a, addrs)) {
            std::cout << std::setw(5) << a << "  SKIP\n";
            continue;
        }
        const RingMetrics m = run_addr_list(pmc, addrs, repeats);
        const char* role = (m.m1_per_br < 5.0)
                               ? "INDEX"
                               : ((m.m1_per_br > 50.0) ? "SAME-SET"
                                                       : "PARTIAL");
        if (m.m1_per_br < 50.0) {
            cand_bits.push_back(a);
        }
        std::cout << std::setw(5) << a << std::setw(10) << std::fixed
                  << std::setprecision(2) << m.cyc_per_br << std::setw(10)
                  << m.m1_per_br << "%" << std::setw(10) << m.m2_per_br
                  << "%  " << role << "\n";
    }

    std::cout << "\n-- Phase 2: Pairwise XOR-Fold Scan (all cand x 3..28) --\n";
    std::vector<std::pair<int, int>> folds;
    for (int a : cand_bits) {
        for (int b = 3; b <= 28; ++b) {
            if (b <= a) {
                continue;
            }
            if (!build_disjoint_hash_addrs(kHashBase, ways, probes, min_hi_bit,
                                           tag_bits, (1ULL << a) | (1ULL << b),
                                           addrs)) {
                continue;
            }
            const RingMetrics m = run_addr_list(pmc, addrs, repeats);
            if (m.m1_per_br > 20.0) {
                folds.emplace_back(a, b);
                std::cout << "  FOLD (" << std::setw(2) << a << ", "
                          << std::setw(2) << b << "): BAClear=" << std::fixed
                          << std::setprecision(2) << m.m1_per_br
                          << "%, Cyc/Br=" << m.cyc_per_br << "\n";
            }
        }
    }
    if (folds.empty()) {
        std::cout << "  No pairwise XOR folds detected across bits 3..28.\n";
    }

    if (is_atom) {
        std::cout << "\n-- Skymont L1 BTB Hash Scan (ways=4, probes=2, "
                     "BtClear%) --\n"
                  << std::setw(5) << "Bit" << std::setw(10) << "Cyc/Br"
                  << std::setw(11) << "BtClear%" << std::setw(11)
                  << "BAClear%\n";
        for (int a = 3; a <= 22; ++a) {
            if (!build_disjoint_hash_addrs(kHashBase, 4, 2, 16, 26, 1ULL << a,
                                           addrs)) {
                continue;
            }
            const RingMetrics m = run_addr_list(pmc, addrs, repeats);
            std::cout << std::setw(5) << a << std::setw(10) << std::fixed
                      << std::setprecision(2) << m.cyc_per_br << std::setw(10)
                      << m.m2_per_br << "%" << std::setw(10) << m.m1_per_br
                      << "%\n";
        }
    }

    // High-VA Tag Aliasing Scan (b = 13..45)
    std::unique_ptr<PmcSession> pcore_tag_pmc;
    if (!is_atom) {
        pcore_tag_pmc = std::make_unique<PmcSession>(
            core_id, arrow_lake::parse_counter_ids("100,211,210"));
    }
    PmcSession& tag_pmc = is_atom ? pmc : *pcore_tag_pmc;

    std::cout << "\n=== BTB Tag-Width & High-VA Fold Scan (b = 13..45, target "
                 "mismatch) ===\n"
              << std::setw(5) << "Bit" << std::setw(10) << "Cyc/Iter"
              << std::setw(12) << "BAClr/Stub" << std::setw(12)
              << (is_atom ? "BtClr/Stub" : "BrMis/Stub") << "  Alias?\n";

    constexpr uintptr_t kTagBase = 0x1000000020ULL;
    for (int b = 13; b <= 45; ++b) {
        try {
            const uintptr_t a0 = kTagBase;
            const uintptr_t a1 = kTagBase ^ (1ULL << b);
            FixedPageMapper mapper;
            // stub 0: jmp +8 (EB 08), 8x NOP, ret (C3)
            uint8_t s0[11] = {0xEB, 0x08, 0x90, 0x90, 0x90, 0x90,
                              0x90, 0x90, 0x90, 0x90, 0xC3};
            // stub 1: jmp +40 (EB 28), 40x NOP, ret (C3)
            uint8_t s1[43]{};
            s1[0] = 0xEB;
            s1[1] = 0x28;
            std::memset(s1 + 2, 0x90, 40);
            s1[42] = 0xC3;
            mapper.write_bytes(a0, s0, sizeof(s0));
            mapper.write_bytes(a1, s1, sizeof(s1));
            mapper.finalize_rx();

            CodeBuffer driver(4096);
            CodeEmitter e(driver);
            const size_t loop_off = e.offset();
            // movabs rax, a0; call rax
            e.emit_u8(0x48);
            e.emit_u8(0xB8);
            for (int k = 0; k < 8; ++k) {
                e.emit_u8(static_cast<uint8_t>((a0 >> (8 * k)) & 0xFF));
            }
            e.emit_u8(0xFF);
            e.emit_u8(0xD0);
            // movabs rax, a1; call rax
            e.emit_u8(0x48);
            e.emit_u8(0xB8);
            for (int k = 0; k < 8; ++k) {
                e.emit_u8(static_cast<uint8_t>((a1 >> (8 * k)) & 0xFF));
            }
            e.emit_u8(0xFF);
            e.emit_u8(0xD0);
            e.emit_u8(0x48);
            e.emit_u8(0xFF);
            e.emit_u8(0xCF);  // dec rdi
            const size_t jnz_p = e.emit_jne_rel32_placeholder();
            e.patch_rel32(jnz_p, loop_off);
            e.emit_ret();
            driver.finalize_rx();

            auto fn = reinterpret_cast<RingFn>(driver.base_addr());
            const uint64_t rounds = 20000ULL;
            fn(500);
            std::vector<double> c0, c1, c2;
            for (int r = 0; r < repeats; ++r) {
                const PmcSample s = tag_pmc.sample_start_fast_3();
                fn(rounds);
                const PmcSample d = tag_pmc.sample_end_fast_3(s);
                c0.push_back(static_cast<double>(d.counters[0]) /
                             static_cast<double>(rounds));
                c1.push_back(100.0 * static_cast<double>(d.counters[1]) /
                             static_cast<double>(rounds * 2ULL));
                c2.push_back(100.0 * static_cast<double>(d.counters[2]) /
                             static_cast<double>(rounds * 2ULL));
            }
            const double bac = median_of(c1);
            const double m2 = median_of(c2);
            std::cout << std::setw(5) << b << std::setw(10) << std::fixed
                      << std::setprecision(2) << median_of(c0) << std::setw(11)
                      << bac << "%" << std::setw(11) << m2 << "%  "
                      << ((bac > 50.0 || (!is_atom && m2 > 50.0))
                              ? "TAG-ALIAS (OUTSIDE TAG)"
                              : "TAGGED/DIFF-SET")
                      << "\n";
        } catch (const std::exception&) {
            std::cout << std::setw(5) << b << "  SKIP (mmap conflict)\n";
        }
    }
}

// ---------- Mode 3: phr (NT effect, active B[i]/T[j] bits, cancellation & lifetime) ----------

void emit_unrolled_taken_jcc(CodeEmitter& e, int count) {
    if (count <= 0) {
        return;
    }
    e.emit_u8(0x31);
    e.emit_u8(0xC0);  // xor eax, eax (ZF=1)
    for (int i = 0; i < count; ++i) {
        e.emit_u8(0x0F);
        e.emit_u8(0x84);
        e.emit_i32(10);
        e.emit_nops(10);
    }
}

void emit_unrolled_nottaken_jcc(CodeEmitter& e, int count) {
    if (count <= 0) {
        return;
    }
    e.emit_u8(0xB8);
    e.emit_i32(1);  // mov eax, 1
    e.emit_u8(0x85);
    e.emit_u8(0xC0);  // test eax, eax (ZF=0)
    for (int i = 0; i < count; ++i) {
        e.emit_u8(0x0F);
        e.emit_u8(0x84);
        e.emit_i32(10);
        e.emit_nops(10);
    }
}

void emit_sel_encoder(CodeEmitter& e) {
    e.emit_cmp_rdx_1();
    const size_t je_p = e.emit_je_rel32_placeholder();
    e.emit_nops(64);
    const size_t jmp_p = e.emit_jmp_rel32_placeholder();
    e.emit_nops(64);
    e.patch_rel32(je_p, e.offset());
    e.emit_nops(64);
    e.patch_rel32(jmp_p, e.offset());
    e.emit_nops(64);
}

void emit_abs_jmp_rax(CodeEmitter& e, uintptr_t dst) {
    e.emit_u8(0x48);
    e.emit_u8(0xB8);  // movabs rax, dst
    for (int k = 0; k < 8; ++k) {
        e.emit_u8(static_cast<uint8_t>((dst >> (8 * k)) & 0xFF));
    }
    e.emit_u8(0xFF);
    e.emit_u8(0xE0);  // jmp rax
}

double measure_nt_indir(PmcSession& pmc, int nt_count, int repeats, int iters) {
    CodeBuffer buf(512ULL * 1024ULL);
    CodeEmitter e(buf);
    const size_t entry = e.offset();
    e.emit_mov_rdx_rdi();
    const size_t lea0 = e.emit_lea_r10_rip_placeholder();
    const size_t lea1 = e.emit_lea_r9_rip_placeholder();
    e.emit_cmp_rdx_1();
    e.emit_cmove_r10_r9();
    e.emit_mfence();
    emit_unrolled_taken_jcc(e, 300);
    emit_sel_encoder(e);
    emit_unrolled_nottaken_jcc(e, nt_count);
    e.align_to(64);
    e.emit_jmp_r10();
    e.emit_nops(64);
    e.patch_rel32(lea0, e.offset());
    e.emit_nops(64);
    e.emit_ret();
    e.patch_rel32(lea1, e.offset());
    e.emit_nops(64);
    e.emit_ret();
    MeasuredCallFn fn = e.emit_measured_call_wrapper(entry, 2);
    buf.finalize_rx();

    uint64_t deltas[3]{};
    for (int w = 0; w < 64; ++w) {
        fn(w & 1ULL, nullptr, deltas, pmc.hw_indices());
    }
    uint64_t ind = 0, misp = 0;
    for (int r = 0; r < repeats; ++r) {
        for (int it = 0; it < iters; ++it) {
            const uint64_t sel = arrow_lake::rdrand_bit();
            arrow_lake::mfence();
            fn(sel, nullptr, deltas, pmc.hw_indices());
            ind += deltas[1] & pmc.counter_mask();
            misp += deltas[2] & pmc.counter_mask();
        }
    }
    return (ind > 0) ? (100.0 * static_cast<double>(misp) / ind) : 0.0;
}

double measure_nt_cond(PmcSession& pmc, int nt_count, int repeats, int iters) {
    CodeBuffer buf(512ULL * 1024ULL);
    CodeEmitter e(buf);
    const size_t entry = e.offset();
    e.emit_u8(0x53);
    e.emit_u8(0x41);
    e.emit_u8(0x54);
    e.emit_u8(0x41);
    e.emit_u8(0x55);
    e.emit_u8(0x41);
    e.emit_u8(0x56);
    e.emit_u8(0x41);
    e.emit_u8(0x57);
    e.emit_u8(0x55);
    e.emit_u8(0x48);
    e.emit_u8(0x83);
    e.emit_u8(0xEC);
    e.emit_u8(0x38);
    e.emit_u8(0x49);
    e.emit_u8(0x89);
    e.emit_u8(0xFC);  // r12=sel
    e.emit_u8(0x49);
    e.emit_u8(0x89);
    e.emit_u8(0xF6);  // r14=deltas
    e.emit_u8(0x49);
    e.emit_u8(0x89);
    e.emit_u8(0xD7);  // r15=hw
    e.emit_u8(0x4C);
    e.emit_u8(0x89);
    e.emit_u8(0xE2);  // mov rdx, r12
    emit_unrolled_taken_jcc(e, 300);
    e.emit_u8(0x4C);
    e.emit_u8(0x89);
    e.emit_u8(0xE2);
    emit_sel_encoder(e);
    emit_unrolled_nottaken_jcc(e, nt_count);

    auto emit_cpuid = [&]() {
        e.emit_u8(0x31);
        e.emit_u8(0xC0);
        e.emit_u8(0x0F);
        e.emit_u8(0xA2);
    };
    auto emit_rdpmc_k = [&](uint8_t k) {
        e.emit_u8(0x41);
        e.emit_u8(0x8B);
        e.emit_u8(0x4C);
        e.emit_u8(0x27);
        e.emit_u8(static_cast<uint8_t>(4U * k));
        e.emit_u8(0x0F);
        e.emit_u8(0x33);
        e.emit_u8(0x48);
        e.emit_u8(0xC1);
        e.emit_u8(0xE2);
        e.emit_u8(0x20);
        e.emit_u8(0x48);
        e.emit_u8(0x09);
        e.emit_u8(0xD0);
    };
    e.align_to(64);
    emit_cpuid();
    for (uint8_t k = 0; k < 2; ++k) {
        emit_rdpmc_k(k);
        e.emit_u8(0x48);
        e.emit_u8(0x89);
        e.emit_u8(0x44);
        e.emit_u8(0x24);
        e.emit_u8(static_cast<uint8_t>(8U * k));
    }
    emit_cpuid();
    e.emit_u8(0x49);
    e.emit_u8(0x83);
    e.emit_u8(0xFC);
    e.emit_u8(0x01);
    const size_t je_p = e.emit_je_rel32_placeholder();
    e.emit_nops(64);
    e.patch_rel32(je_p, e.offset());
    e.emit_nops(64);
    emit_cpuid();
    for (uint8_t k = 0; k < 2; ++k) {
        emit_rdpmc_k(k);
        e.emit_u8(0x48);
        e.emit_u8(0x2B);
        e.emit_u8(0x44);
        e.emit_u8(0x24);
        e.emit_u8(static_cast<uint8_t>(8U * k));
        e.emit_u8(0x49);
        e.emit_u8(0x89);
        e.emit_u8(0x46);
        e.emit_u8(static_cast<uint8_t>(8U * (k + 1U)));
    }
    e.emit_u8(0x48);
    e.emit_u8(0x83);
    e.emit_u8(0xC4);
    e.emit_u8(0x38);
    e.emit_u8(0x5D);
    e.emit_u8(0x41);
    e.emit_u8(0x5F);
    e.emit_u8(0x41);
    e.emit_u8(0x5E);
    e.emit_u8(0x41);
    e.emit_u8(0x5D);
    e.emit_u8(0x41);
    e.emit_u8(0x5C);
    e.emit_u8(0x5B);
    e.emit_ret();
    buf.finalize_rx();

    using Cfn = void (*)(uint64_t, uint64_t*, const uint32_t*);
    auto fn = reinterpret_cast<Cfn>(e.ptr_at(entry));
    uint64_t deltas[3]{};
    for (int w = 0; w < 64; ++w) {
        fn(w & 1ULL, deltas, pmc.hw_indices());
    }
    uint64_t con = 0, misp = 0;
    for (int r = 0; r < repeats; ++r) {
        for (int it = 0; it < iters; ++it) {
            const uint64_t sel = arrow_lake::rdrand_bit();
            arrow_lake::mfence();
            fn(sel, deltas, pmc.hw_indices());
            con += deltas[1] & pmc.counter_mask();
            misp += deltas[2] & pmc.counter_mask();
        }
    }
    return (con > 0) ? (100.0 * static_cast<double>(misp) / con) : 0.0;
}

void build_flush_pad(FixedPageMapper& mapper, uintptr_t va_base,
                     size_t jmp_off, uintptr_t jmp_target_va,
                     bool use_cond_je = false) {
    CodeBuffer body(jmp_off + 64ULL);
    CodeEmitter e(body);
    emit_unrolled_taken_jcc(e, 300);
    if (e.offset() > jmp_off) {
        throw std::runtime_error("jmp_off too small for 300-branch flush");
    }
    e.emit_nops(jmp_off - e.offset());
    if (use_cond_je) {
        e.emit_u8(0x0F);
        e.emit_u8(0x84);  // je rel32 (ZF=1 preserved from xor eax, eax + NOPs)
    } else {
        e.emit_u8(0xE9);
    }
    e.emit_i32(static_cast<int32_t>(
        static_cast<int64_t>(jmp_target_va) -
        static_cast<int64_t>(va_base + e.offset() + 4ULL)));
    mapper.write_bytes(va_base, body.data(), e.offset());
}

void build_mid_pad(FixedPageMapper& mapper, uintptr_t va_base, int taken_cnt,
                   size_t jmp_off, uintptr_t jmp_target_va) {
    CodeBuffer body(jmp_off + 64ULL);
    CodeEmitter e(body);
    emit_unrolled_taken_jcc(e, taken_cnt);
    if (e.offset() > jmp_off) {
        throw std::runtime_error("mid jmp_off too small");
    }
    e.emit_nops(jmp_off - e.offset());
    e.emit_u8(0xE9);
    e.emit_i32(static_cast<int32_t>(
        static_cast<int64_t>(jmp_target_va) -
        static_cast<int64_t>(va_base + e.offset() + 4ULL)));
    mapper.write_bytes(va_base, body.data(), e.offset());
}

double measure_phr_dual(PmcSession& pmc, bool test_cond, uintptr_t va0,
                        uintptr_t va1, size_t b0_off, size_t b1_off,
                        size_t t0_off, size_t t1_off, size_t t_slide_end,
                        int dummy_br, int repeats, int iters,
                        bool use_cond_je = false) {
    FixedPageMapper mapper;
    constexpr uintptr_t kCommonVa = 0x28000000ULL;
    constexpr uintptr_t kDispatchVa = 0x28040000ULL;

    build_flush_pad(mapper, va0, b0_off, kCommonVa + t0_off, use_cond_je);
    build_flush_pad(mapper, va1, b1_off, kCommonVa + t1_off, use_cond_je);

    // Common landing pad (0..t_slide_end NOPs + dummy_br + final branch)
    CodeBuffer comm(t_slide_end + 16384ULL);
    CodeEmitter ce(comm);
    ce.emit_nops(t_slide_end);
    ce.align_to(64);
    emit_unrolled_taken_jcc(ce, dummy_br);
    ce.align_to(64);

    if (!test_cond) {
        ce.emit_jmp_r10();
        ce.emit_nops(64);
        const uintptr_t targ0_va = kCommonVa + ce.offset();
        ce.emit_nops(64);
        ce.emit_ret();
        const uintptr_t targ1_va = kCommonVa + ce.offset();
        ce.emit_nops(64);
        ce.emit_ret();
        mapper.write_bytes(kCommonVa, comm.data(), ce.offset());

        // Dispatch stub at kDispatchVa sets r10 = sel ? targ1_va : targ0_va,
        // then branches BEFORE the 300-branch flush to va0 vs va1.
        CodeBuffer disp(4096);
        CodeEmitter de(disp);
        de.emit_mov_rdx_rdi();
        de.emit_u8(0x4C);
        de.emit_u8(0x8D);
        de.emit_u8(0x15);  // lea r10, [rip + targ0]
        de.emit_i32(static_cast<int32_t>(
            static_cast<int64_t>(targ0_va) -
            static_cast<int64_t>(kDispatchVa + de.offset() + 4ULL)));
        de.emit_u8(0x4C);
        de.emit_u8(0x8D);
        de.emit_u8(0x0D);  // lea r9, [rip + targ1]
        de.emit_i32(static_cast<int32_t>(
            static_cast<int64_t>(targ1_va) -
            static_cast<int64_t>(kDispatchVa + de.offset() + 4ULL)));
        de.emit_cmp_rdx_1();
        de.emit_cmove_r10_r9();
        de.emit_mfence();
        de.emit_cmp_rdx_1();
        de.emit_u8(0x0F);
        de.emit_u8(0x84);  // je va1
        de.emit_i32(static_cast<int32_t>(
            static_cast<int64_t>(va1) -
            static_cast<int64_t>(kDispatchVa + de.offset() + 4ULL)));
        de.emit_u8(0xE9);  // jmp va0
        de.emit_i32(static_cast<int32_t>(
            static_cast<int64_t>(va0) -
            static_cast<int64_t>(kDispatchVa + de.offset() + 4ULL)));
        mapper.write_bytes(kDispatchVa, disp.data(), de.offset());
        mapper.finalize_rx();

        CodeBuffer wrap(4096);
        CodeEmitter we(wrap);
        const size_t entry = we.offset();
        emit_abs_jmp_rax(we, kDispatchVa);
        MeasuredCallFn fn = we.emit_measured_call_wrapper(entry, 2);
        wrap.finalize_rx();

        uint64_t deltas[3]{};
        for (int w = 0; w < 64; ++w) {
            fn(w & 1ULL, nullptr, deltas, pmc.hw_indices());
        }
        uint64_t ind = 0, misp = 0;
        for (int r = 0; r < repeats; ++r) {
            for (int it = 0; it < iters; ++it) {
                const uint64_t sel = arrow_lake::rdrand_bit();
                arrow_lake::mfence();
                fn(sel, nullptr, deltas, pmc.hw_indices());
                ind += deltas[1] & pmc.counter_mask();
                misp += deltas[2] & pmc.counter_mask();
            }
        }
        return (ind > 0) ? (100.0 * static_cast<double>(misp) / ind) : 0.0;
    }

    // Conditional isolated-branch mode at kCommonVa
    auto emit_cpuid = [&]() {
        ce.emit_u8(0x31);
        ce.emit_u8(0xC0);
        ce.emit_u8(0x0F);
        ce.emit_u8(0xA2);
    };
    auto emit_rdpmc_k = [&](uint8_t k) {
        ce.emit_u8(0x41);
        ce.emit_u8(0x8B);
        ce.emit_u8(0x4C);
        ce.emit_u8(0x27);
        ce.emit_u8(static_cast<uint8_t>(4U * k));
        ce.emit_u8(0x0F);
        ce.emit_u8(0x33);
        ce.emit_u8(0x48);
        ce.emit_u8(0xC1);
        ce.emit_u8(0xE2);
        ce.emit_u8(0x20);
        ce.emit_u8(0x48);
        ce.emit_u8(0x09);
        ce.emit_u8(0xD0);
    };
    emit_cpuid();
    for (uint8_t k = 0; k < 2; ++k) {
        emit_rdpmc_k(k);
        ce.emit_u8(0x48);
        ce.emit_u8(0x89);
        ce.emit_u8(0x44);
        ce.emit_u8(0x24);
        ce.emit_u8(static_cast<uint8_t>(8U * k));
    }
    emit_cpuid();
    ce.emit_u8(0x49);
    ce.emit_u8(0x83);
    ce.emit_u8(0xFC);
    ce.emit_u8(0x01);  // cmp r12, 1
    const size_t je_t = ce.emit_je_rel32_placeholder();
    ce.emit_nops(64);
    ce.patch_rel32(je_t, ce.offset());
    ce.emit_nops(64);
    emit_cpuid();
    for (uint8_t k = 0; k < 2; ++k) {
        emit_rdpmc_k(k);
        ce.emit_u8(0x48);
        ce.emit_u8(0x2B);
        ce.emit_u8(0x44);
        ce.emit_u8(0x24);
        ce.emit_u8(static_cast<uint8_t>(8U * k));
        ce.emit_u8(0x49);
        ce.emit_u8(0x89);
        ce.emit_u8(0x46);
        ce.emit_u8(static_cast<uint8_t>(8U * (k + 1U)));
    }
    ce.emit_u8(0x48);
    ce.emit_u8(0x83);
    ce.emit_u8(0xC4);
    ce.emit_u8(0x38);
    ce.emit_u8(0x5D);
    ce.emit_u8(0x41);
    ce.emit_u8(0x5F);
    ce.emit_u8(0x41);
    ce.emit_u8(0x5E);
    ce.emit_u8(0x41);
    ce.emit_u8(0x5D);
    ce.emit_u8(0x41);
    ce.emit_u8(0x5C);
    ce.emit_u8(0x5B);
    ce.emit_ret();
    mapper.write_bytes(kCommonVa, comm.data(), ce.offset());

    CodeBuffer disp(4096);
    CodeEmitter de(disp);
    de.emit_u8(0x53);
    de.emit_u8(0x41);
    de.emit_u8(0x54);
    de.emit_u8(0x41);
    de.emit_u8(0x55);
    de.emit_u8(0x41);
    de.emit_u8(0x56);
    de.emit_u8(0x41);
    de.emit_u8(0x57);
    de.emit_u8(0x55);
    de.emit_u8(0x48);
    de.emit_u8(0x83);
    de.emit_u8(0xEC);
    de.emit_u8(0x38);
    de.emit_u8(0x49);
    de.emit_u8(0x89);
    de.emit_u8(0xFC);  // r12=sel
    de.emit_u8(0x49);
    de.emit_u8(0x89);
    de.emit_u8(0xF6);  // r14=deltas
    de.emit_u8(0x49);
    de.emit_u8(0x89);
    de.emit_u8(0xD7);  // r15=hw
    de.emit_u8(0x49);
    de.emit_u8(0x83);
    de.emit_u8(0xFC);
    de.emit_u8(0x01);  // cmp r12, 1
    de.emit_u8(0x0F);
    de.emit_u8(0x84);  // je va1
    de.emit_i32(static_cast<int32_t>(
        static_cast<int64_t>(va1) -
        static_cast<int64_t>(kDispatchVa + de.offset() + 4ULL)));
    de.emit_u8(0xE9);  // jmp va0
    de.emit_i32(static_cast<int32_t>(
        static_cast<int64_t>(va0) -
        static_cast<int64_t>(kDispatchVa + de.offset() + 4ULL)));
    mapper.write_bytes(kDispatchVa, disp.data(), de.offset());
    mapper.finalize_rx();

    using Cfn = void (*)(uint64_t, uint64_t*, const uint32_t*);
    auto fn = reinterpret_cast<Cfn>(kDispatchVa);
    uint64_t deltas[3]{};
    for (int w = 0; w < 64; ++w) {
        fn(w & 1ULL, deltas, pmc.hw_indices());
    }
    uint64_t con = 0, misp = 0;
    for (int r = 0; r < repeats; ++r) {
        for (int it = 0; it < iters; ++it) {
            const uint64_t sel = arrow_lake::rdrand_bit();
            arrow_lake::mfence();
            fn(sel, deltas, pmc.hw_indices());
            con += deltas[1] & pmc.counter_mask();
            misp += deltas[2] & pmc.counter_mask();
        }
    }
    return (con > 0) ? (100.0 * static_cast<double>(misp) / con) : 0.0;
}

double measure_cancel_pair(PmcSession& pmc, int bit_i1, int bit_i2, int dist_d,
                           int hi_unhashed, int repeats, int iters) {
    FixedPageMapper mapper;
    constexpr uintptr_t kVa0 = 0x20000000ULL;
    const uintptr_t va1 = kVa0 ^ (1ULL << hi_unhashed);
    constexpr uintptr_t kMid0 = 0x22000000ULL;
    const uintptr_t mid1 = kMid0 ^ (1ULL << hi_unhashed);
    constexpr uintptr_t kCommonVa = 0x28000000ULL;
    constexpr uintptr_t kDispatchVa = 0x28040000ULL;

    const size_t b0_off = 0x10000ULL;  // 64K-aligned, low 16 bits == 0
    if (dist_d == 0) {
        const size_t b1_off =
            b0_off ^ (1ULL << bit_i1) ^ (1ULL << bit_i2);
        return measure_phr_dual(pmc, false, kVa0, va1, b0_off, b1_off, 0, 0, 0,
                                0, repeats, iters);
    }
    const size_t b1_a_off = b0_off ^ (1ULL << bit_i1);
    const size_t b1_b_off = b0_off ^ (1ULL << bit_i2);
    build_flush_pad(mapper, kVa0, b0_off, kMid0);
    build_flush_pad(mapper, va1, b1_a_off, mid1);
    build_mid_pad(mapper, kMid0, dist_d - 1, b0_off, kCommonVa);
    build_mid_pad(mapper, mid1, dist_d - 1, b1_b_off, kCommonVa);

    CodeBuffer comm(4096);
    CodeEmitter ce(comm);
    ce.emit_jmp_r10();
    ce.emit_nops(64);
    const uintptr_t targ0_va = kCommonVa + ce.offset();
    ce.emit_nops(64);
    ce.emit_ret();
    const uintptr_t targ1_va = kCommonVa + ce.offset();
    ce.emit_nops(64);
    ce.emit_ret();
    mapper.write_bytes(kCommonVa, comm.data(), ce.offset());

    CodeBuffer disp(4096);
    CodeEmitter de(disp);
    de.emit_mov_rdx_rdi();
    de.emit_u8(0x4C);
    de.emit_u8(0x8D);
    de.emit_u8(0x15);
    de.emit_i32(static_cast<int32_t>(
        static_cast<int64_t>(targ0_va) -
        static_cast<int64_t>(kDispatchVa + de.offset() + 4ULL)));
    de.emit_u8(0x4C);
    de.emit_u8(0x8D);
    de.emit_u8(0x0D);
    de.emit_i32(static_cast<int32_t>(
        static_cast<int64_t>(targ1_va) -
        static_cast<int64_t>(kDispatchVa + de.offset() + 4ULL)));
    de.emit_cmp_rdx_1();
    de.emit_cmove_r10_r9();
    de.emit_mfence();
    de.emit_cmp_rdx_1();
    de.emit_u8(0x0F);
    de.emit_u8(0x84);
    de.emit_i32(static_cast<int32_t>(
        static_cast<int64_t>(va1) -
        static_cast<int64_t>(kDispatchVa + de.offset() + 4ULL)));
    de.emit_u8(0xE9);
    de.emit_i32(static_cast<int32_t>(
        static_cast<int64_t>(kVa0) -
        static_cast<int64_t>(kDispatchVa + de.offset() + 4ULL)));
    mapper.write_bytes(kDispatchVa, disp.data(), de.offset());
    mapper.finalize_rx();

    CodeBuffer wrap(4096);
    CodeEmitter we(wrap);
    const size_t entry = we.offset();
    emit_abs_jmp_rax(we, kDispatchVa);
    MeasuredCallFn fn = we.emit_measured_call_wrapper(entry, 2);
    wrap.finalize_rx();

    uint64_t deltas[3]{};
    for (int w = 0; w < 64; ++w) {
        fn(w & 1ULL, nullptr, deltas, pmc.hw_indices());
    }
    uint64_t ind = 0, misp = 0;
    for (int r = 0; r < repeats; ++r) {
        for (int it = 0; it < iters; ++it) {
            const uint64_t sel = arrow_lake::rdrand_bit();
            arrow_lake::mfence();
            fn(sel, nullptr, deltas, pmc.hw_indices());
            ind += deltas[1] & pmc.counter_mask();
            misp += deltas[2] & pmc.counter_mask();
        }
    }
    return (ind > 0) ? (100.0 * static_cast<double>(misp) / ind) : 0.0;
}

void run_phr(int core_id, int repeats, int iters) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const auto ind_ids =
        arrow_lake::parse_counter_ids(is_atom ? "216,215" : "205,206");
    const auto con_ids =
        arrow_lake::parse_counter_ids(is_atom ? "227,219" : "203,207");
    PmcSession pmc_ind(core_id, ind_ids);
    PmcSession pmc_con(core_id, con_ids);

    std::cout << "\n=== 3A. Not-Taken Conditional Branches Effect on PHR & TAGE (core="
              << core_id << ") ===\n"
              << std::setw(8) << "NT_Br" << std::setw(12) << "IBP_Misp%"
              << std::setw(12) << "TAGE_Misp%\n";
    for (int nt : {0, 16, 32, 64, 128, 194, 256, 384, 512, 1024}) {
        std::cout << std::setw(8) << nt << std::setw(11) << std::fixed
                  << std::setprecision(2)
                  << measure_nt_indir(pmc_ind, nt, repeats, iters) << "%"
                  << std::setw(11)
                  << measure_nt_cond(pmc_con, nt, repeats, iters) << "%\n";
    }

    constexpr uintptr_t kVa0 = 0x20000000ULL;
    std::cout << "\n=== 3B-Anchor. High-Bit PHR Exclusion Scan (va1 = va0 ^ (1<<h)) ===\n"
              << std::setw(6) << "h" << std::setw(12) << "IBP_Misp%"
              << std::setw(12) << "TAGE_Misp%" << "  Status\n";
    int h_clean = -1;
    for (int h : {28, 26, 24, 22, 20, 19, 18, 17, 16, 15}) {
        const double r_ind = measure_phr_dual(
            pmc_ind, false, kVa0, kVa0 ^ (1ULL << h), 4802, 4802, 0, 0, 0, 0,
            repeats, iters);
        const double r_con = measure_phr_dual(
            pmc_con, true, kVa0, kVa0 ^ (1ULL << h), 4802, 4802, 0, 0, 0, 0,
            repeats, iters);
        if (h_clean < 0 && r_ind > 30.0) {
            h_clean = h;
        }
        std::cout << std::setw(6) << h << std::setw(11) << std::fixed
                  << std::setprecision(2) << r_ind << "%" << std::setw(11)
                  << r_con << "%  "
                  << ((r_ind > 30.0) ? "UNHASHED_IN_PHR" : "ENTERS_PHR")
                  << "\n";
    }
    if (h_clean < 0) {
        h_clean = 26;
    }
    const uintptr_t va1 = kVa0 ^ (1ULL << h_clean);

    std::cout << "\n=== 3B. Branch-Source B[i] Bits Entering PHR (i = 0..15, "
                 "h_clean="
              << h_clean << ") ===\n"
              << std::setw(6) << "B[i]" << std::setw(12) << "IBP_Misp%"
              << std::setw(12) << "TAGE_Misp%" << "  Status\n";
    std::vector<int> active_b;
    constexpr size_t kBaseOff = 0x10000ULL;  // 64K-aligned: low 16 bits == 0
    for (int i = 0; i <= 15; ++i) {
        const size_t b1_off = kBaseOff ^ (1ULL << i);
        const double r_ind = measure_phr_dual(
            pmc_ind, false, kVa0, va1, kBaseOff, b1_off, 0, 0, 0, 0, repeats,
            iters);
        const double r_con = measure_phr_dual(
            pmc_con, true, kVa0, va1, kBaseOff, b1_off, 0, 0, 0, 0, repeats,
            iters);
        const bool in_ibp = (r_ind < 15.0);
        if (in_ibp) {
            active_b.push_back(i);
        }
        std::cout << std::setw(6) << i << std::setw(11) << std::fixed
                  << std::setprecision(2) << r_ind << "%" << std::setw(11)
                  << r_con << "%  "
                  << (in_ibp ? "ENTERS_IBP_PHR" : "IGNORED_BY_IBP") << "\n";
    }

    std::cout << "\n=== 3B-Cond. Taken Jcc (je) Source B[i] Bits Entering PHR "
                 "(i = 0..15, h_clean="
              << h_clean << ") ===\n"
              << std::setw(6) << "B[i]" << std::setw(12) << "IBP_Misp%"
              << std::setw(12) << "TAGE_Misp%" << "  Status\n";
    for (int i = 0; i <= 15; ++i) {
        const size_t base_off = (i < 13) ? 0x2000ULL : 0x10000ULL;
        const size_t b1_off = base_off ^ (1ULL << i);
        const double r_ind = measure_phr_dual(
            pmc_ind, false, kVa0, va1, base_off, b1_off, 0, 0, 0, 0, repeats,
            iters, true);
        const double r_con = measure_phr_dual(
            pmc_con, true, kVa0, va1, base_off, b1_off, 0, 0, 0, 0, repeats,
            iters, true);
        std::cout << std::setw(6) << i << std::setw(11) << std::fixed
                  << std::setprecision(2) << r_ind << "%" << std::setw(11)
                  << r_con << "%  "
                  << ((r_ind < 15.0) ? "ENTERS_IBP_PHR" : "IGNORED_BY_IBP")
                  << "\n";
    }

    std::cout << "\n=== 3C. Target T[j] Bits Entering IBP PHR (j = 0..15, "
                 "h_clean="
              << h_clean << ") ===\n"
              << std::setw(6) << "T[j]" << std::setw(12) << "IBP_Misp%"
              << "  Status\n";
    std::vector<int> active_t;
    for (int j = 0; j <= 15; ++j) {
        const double r_t = measure_phr_dual(
            pmc_ind, false, kVa0, va1, 8192, 8192, 0, 1ULL << j, 0x10000ULL, 0,
            repeats, iters);
        if (r_t < 15.0) {
            active_t.push_back(j);
        }
        std::cout << std::setw(6) << j << std::setw(11) << std::fixed
                  << std::setprecision(2) << r_t << "%  "
                  << ((r_t < 15.0) ? "ENTERS_IBP_PHR" : "IGNORED") << "\n";
    }

    std::cout << "\n=== 3D-1. Intra-Branch B[i] vs T[j] Collision (d=0) ===\n"
              << std::setw(6) << "B[i]" << std::setw(6) << "T[j]"
              << std::setw(12) << "IBP_Misp%" << "  Relation\n";
    for (int bi : active_b) {
        for (int tj : active_t) {
            const double r = measure_phr_dual(
                pmc_ind, false, kVa0, va1, kBaseOff, kBaseOff ^ (1ULL << bi), 0,
                1ULL << tj, 0x10000ULL, 0, 2, std::min(iters, 600));
            if (r > 25.0) {
                std::cout << std::setw(6) << bi << std::setw(6) << tj
                          << std::setw(11) << std::fixed
                          << std::setprecision(2) << r << "%  B[i]==T[j](XOR)\n";
            }
        }
    }

    std::cout << "\n=== 3D-2. Pairwise PHR Shift/Cancellation (B[i1]@0 vs B[i2]@d) ===\n"
              << std::setw(6) << "i1" << std::setw(6) << "i2" << std::setw(6)
              << "d" << std::setw(12) << "IBP_Misp%" << "  Relation\n";
    for (int i1 : active_b) {
        for (int i2 : active_b) {
            for (int d : {0, 1, 2, 3, 4}) {
                if (d == 0 && i2 <= i1) {
                    continue;
                }
                const double r = measure_cancel_pair(
                    pmc_ind, i1, i2, d, h_clean, 2, std::min(iters, 600));
                if (r > 25.0) {
                    std::cout << std::setw(6) << i1 << std::setw(6) << i2
                              << std::setw(6) << d << std::setw(11) << std::fixed
                              << std::setprecision(2) << r
                              << "%  COLLIDE_IN_PHR\n";
                }
            }
        }
    }

    std::cout << "\n=== 3E. PHR Lifetime L_max for Active B[i] & T[j] Bits ===\n";
    for (int bi : active_b) {
        int lo = 0;
        int hi = is_atom ? 48 : 220;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) / 2;
            const double r = measure_phr_dual(
                pmc_ind, false, kVa0, va1, kBaseOff, kBaseOff ^ (1ULL << bi), 0,
                0, 0, mid, repeats, iters);
            if (r > 25.0) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        std::cout << "  B[" << std::setw(2) << bi << "] drops at DummyBr=" << hi
                  << " (last active=" << lo << ")\n";
    }
    for (int tj : active_t) {
        int lo = 0;
        int hi = is_atom ? 48 : 220;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) / 2;
            const double r = measure_phr_dual(
                pmc_ind, false, kVa0, va1, 8192, 8192, 0, 1ULL << tj,
                0x10000ULL, mid, repeats, iters);
            if (r > 25.0) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        std::cout << "  T[" << std::setw(2) << tj << "] drops at DummyBr=" << hi
                  << " (last active=" << lo << ")\n";
    }
}

// ---------- Mode 4: ibp (total PHR patterns capacity, set assoc, PC index) ----------

double measure_ibp_patterns(PmcSession& pmc, int num_patterns, int repeats,
                            int iters) {
    int k_bits = 1;
    while ((1 << k_bits) < num_patterns) {
        ++k_bits;
    }
    std::vector<uint8_t> targets(static_cast<size_t>(num_patterns), 0);
    for (int id = 0; id < num_patterns; ++id) {
        uint64_t x = static_cast<uint64_t>(id) * 0x9E3779B97F4A7C15ULL + 1ULL;
        x ^= x >> 30;
        targets[static_cast<size_t>(id)] = static_cast<uint8_t>(x & 1ULL);
    }

    CodeBuffer buf(512ULL * 1024ULL);
    CodeEmitter e(buf);
    const size_t entry = e.offset();
    // arg0 (rdi) = pattern id, arg1 (rsi) = targets ptr
    e.emit_mov_rdx_rdi();  // rdx = id
    // Branchless load of target bit: movzx r8d, byte ptr [rsi + rdx] (44 0F B6 04 16)
    e.emit_u8(0x44);
    e.emit_u8(0x0F);
    e.emit_u8(0xB6);
    e.emit_u8(0x04);
    e.emit_u8(0x16);
    const size_t lea0 = e.emit_lea_r10_rip_placeholder();
    const size_t lea1 = e.emit_lea_r9_rip_placeholder();
    e.emit_u8(0x49);
    e.emit_u8(0x83);
    e.emit_u8(0xF8);
    e.emit_u8(0x01);  // cmp r8, 1
    e.emit_cmove_r10_r9();
    e.emit_mfence();

    emit_unrolled_taken_jcc(e, 260);
    // Encode k_bits of rdx into distinct PHR branch paths
    for (int b = 0; b < k_bits; ++b) {
        // bt rdx, b (48 0F BA E2 b); jc taken_b
        e.emit_u8(0x48);
        e.emit_u8(0x0F);
        e.emit_u8(0xBA);
        e.emit_u8(0xE2);
        e.emit_u8(static_cast<uint8_t>(b));
        const size_t jc_b = e.offset();
        e.emit_u8(0x0F);
        e.emit_u8(0x82);
        e.emit_i32(0);  // jc rel32
        e.emit_nops(64);
        const size_t jmp_join = e.emit_jmp_rel32_placeholder();
        e.emit_nops(64);
        e.patch_rel32(jc_b + 2ULL, e.offset());
        e.emit_nops(64);
        e.patch_rel32(jmp_join, e.offset());
        e.emit_nops(32);
    }

    e.align_to(64);
    e.emit_jmp_r10();
    e.emit_nops(64);
    e.patch_rel32(lea0, e.offset());
    e.emit_nops(64);
    e.emit_ret();
    e.patch_rel32(lea1, e.offset());
    e.emit_nops(64);
    e.emit_ret();

    MeasuredCallFn fn = e.emit_measured_call_wrapper(entry, 2);
    buf.finalize_rx();

    uint64_t deltas[3]{};
    const int train_rounds = std::max(4, 2000 / num_patterns);
    for (int tr = 0; tr < train_rounds; ++tr) {
        for (int id = 0; id < num_patterns; ++id) {
            fn(static_cast<uint64_t>(id), targets.data(), deltas,
               pmc.hw_indices());
        }
    }

    uint64_t sum_ind = 0, sum_misp = 0;
    const int sweep_rounds = std::max(2, std::min(repeats * iters / num_patterns, 200));
    uint64_t rng = 0x123456789ABCDEFULL;
    for (int sr = 0; sr < sweep_rounds; ++sr) {
        for (int s = 0; s < num_patterns; ++s) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            const uint64_t id = (rng >> 32) % static_cast<uint64_t>(num_patterns);
            arrow_lake::mfence();
            fn(id, targets.data(), deltas, pmc.hw_indices());
            sum_ind += deltas[1] & pmc.counter_mask();
            sum_misp += deltas[2] & pmc.counter_mask();
        }
    }
    return (sum_ind > 0) ? (100.0 * static_cast<double>(sum_misp) / sum_ind)
                         : 0.0;
}

double measure_ibp_chain_stride(PmcSession& pmc, int num_br, size_t stride,
                                int repeats, int iters) {
    // Emit num_br indirect branches placed at high stride with IDENTICAL local
    // PHR before each jmp r10 (using 300 unrolled taken jcc + sel encoder).
    if (stride <= 8192) {
        CodeBuffer buf(static_cast<size_t>(num_br + 1) * std::max<size_t>(stride, 8192ULL) +
                       65536ULL);
        CodeEmitter e(buf);
        const size_t entry = e.offset();
        e.emit_mov_rdx_rdi();

        std::vector<size_t> t0_p, t1_p;
        for (int k = 0; k < num_br; ++k) {
            e.align_to(stride);
            const size_t lea0 = e.emit_lea_r10_rip_placeholder();
            const size_t lea1 = e.emit_lea_r9_rip_placeholder();
            t0_p.push_back(lea0);
            t1_p.push_back(lea1);
            e.emit_cmp_rdx_1();
            e.emit_cmove_r10_r9();
            e.emit_mfence();
            emit_unrolled_taken_jcc(e, 260);
            e.emit_mov_rdx_rdi();
            emit_sel_encoder(e);
            e.align_to(64);
            // Place jmp r10 at offset k * stride + fixed? Wait: align_to(stride)
            // before flush puts flush at k*stride, which is identical modulo
            // stride as long as flush size is constant!
            e.emit_jmp_r10();
            e.emit_nops(64);
            e.patch_rel32(lea0, e.offset());
            e.emit_nops(64);
            e.patch_rel32(lea1, e.offset());
            e.emit_nops(64);
        }
        e.emit_ret();
        MeasuredCallFn fn = e.emit_measured_call_wrapper(entry, 2);
        buf.finalize_rx();

        uint64_t deltas[3]{};
        for (int w = 0; w < 64; ++w) {
            fn(w & 1ULL, nullptr, deltas, pmc.hw_indices());
        }
        uint64_t ind = 0, misp = 0;
        for (int r = 0; r < repeats; ++r) {
            for (int it = 0; it < iters; ++it) {
                const uint64_t sel = arrow_lake::rdrand_bit();
                arrow_lake::mfence();
                fn(sel, nullptr, deltas, pmc.hw_indices());
                ind += deltas[1] & pmc.counter_mask();
                misp += deltas[2] & pmc.counter_mask();
            }
        }
        return (ind > 0) ? (100.0 * static_cast<double>(misp) / ind) : 0.0;
    }

    // Large stride (>=16K) via FixedPageMapper: place k copies of identical
    // PHR-flush + jmp r10 block at kSparseBase + k*stride!
    FixedPageMapper mapper;
    const uintptr_t base = 0x20000000ULL;
    const int kFlushBr = 210;  // 210*16 + 300 < 4096B -> fits in ONE 4KiB page per slot!
    for (int k = 0; k < num_br; ++k) {
        CodeBuffer tmp(8192);
        CodeEmitter te(tmp);
        te.emit_u8(0x4C);
        te.emit_u8(0x8D);
        te.emit_u8(0x15);  // lea r10, [rip+t0]
        const size_t p_lea0 = te.offset();
        te.emit_i32(0);
        te.emit_u8(0x4C);
        te.emit_u8(0x8D);
        te.emit_u8(0x0D);  // lea r9, [rip+t1]
        const size_t p_lea1 = te.offset();
        te.emit_i32(0);
        te.emit_cmp_rdx_1();
        te.emit_cmove_r10_r9();
        te.emit_mfence();
        emit_unrolled_taken_jcc(te, kFlushBr);
        emit_sel_encoder(te);
        te.align_to(64);
        te.emit_jmp_r10();
        te.emit_nops(16);
        te.patch_rel32(p_lea0, te.offset());
        te.emit_nops(16);
        const size_t p_j0 = te.emit_jmp_rel32_placeholder();
        te.patch_rel32(p_lea1, te.offset());
        te.emit_nops(16);
        te.patch_rel32(p_j0, te.offset());
        if (k + 1 < num_br) {
            const uintptr_t cur_va = base + static_cast<uintptr_t>(k) * stride;
            const uintptr_t next_va =
                base + static_cast<uintptr_t>(k + 1) * stride;
            te.emit_u8(0xE9);
            te.emit_i32(static_cast<int32_t>(
                static_cast<int64_t>(next_va) -
                static_cast<int64_t>(cur_va + te.offset() + 4ULL)));
        } else {
            te.emit_ret();
        }
        mapper.write_bytes(base + static_cast<uintptr_t>(k) * stride,
                           tmp.data(), te.offset());
    }
    mapper.finalize_rx();

    CodeBuffer wrap(4096);
    CodeEmitter we(wrap);
    const size_t entry = we.offset();
    we.emit_mov_rdx_rdi();
    emit_abs_jmp_rax(we, base);
    MeasuredCallFn fn = we.emit_measured_call_wrapper(entry, 2);
    wrap.finalize_rx();

    uint64_t deltas[3]{};
    for (int w = 0; w < 64; ++w) {
        fn(w & 1ULL, nullptr, deltas, pmc.hw_indices());
    }
    uint64_t ind = 0, misp = 0;
    for (int r = 0; r < repeats; ++r) {
        for (int it = 0; it < iters; ++it) {
            const uint64_t sel = arrow_lake::rdrand_bit();
            arrow_lake::mfence();
            fn(sel, nullptr, deltas, pmc.hw_indices());
            ind += deltas[1] & pmc.counter_mask();
            misp += deltas[2] & pmc.counter_mask();
        }
    }
    return (ind > 0) ? (100.0 * static_cast<double>(misp) / ind) : 0.0;
}

void run_ibp(int core_id, int repeats, int iters) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const auto ids =
        arrow_lake::parse_counter_ids(is_atom ? "216,215" : "205,206");
    PmcSession pmc(core_id, ids);

    std::cout << "\n=== IBP Total Entry Capacity Sweep (1 jmp r10, M PHR patterns, core="
              << core_id << ") ===\n"
              << std::setw(10) << "Patterns" << std::setw(12) << "BrMispInd%\n";
    for (int m : {4, 8, 16, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048,
                  3072, 4096, 6144, 8192}) {
        const double rate = measure_ibp_patterns(pmc, m, repeats, iters);
        std::cout << std::setw(10) << m << std::setw(11) << std::fixed
                  << std::setprecision(2) << rate << "%\n";
    }

    std::cout << "\n=== IBP Same-PHR Single-Set Associativity (stride=256K, core="
              << core_id << ") ===\n"
              << std::setw(10) << "Branches" << std::setw(12) << "BrMispInd%\n";
    for (int n = 1; n <= 12; ++n) {
        const double rate =
            measure_ibp_chain_stride(pmc, n, 262144ULL, repeats, iters);
        std::cout << std::setw(10) << n << std::setw(11) << std::fixed
                  << std::setprecision(2) << rate << "%\n";
    }

    std::cout << "\n=== IBP PC-Index Bits Scan (N=6, stride=2^k, core="
              << core_id << ") ===\n"
              << std::setw(8) << "Stride" << std::setw(12) << "BrMispInd%\n";
    for (int k = 12; k <= 20; ++k) {
        const size_t st = 1ULL << k;
        const double rate =
            measure_ibp_chain_stride(pmc, 6, st, repeats, std::min(iters, 600));
        std::cout << std::setw(8) << fmt_bytes(st) << std::setw(11)
                  << std::fixed << std::setprecision(2) << rate << "%\n";
    }
}

// ---------- Mode 5: tage (table capacities vs history L, Loop Predictor) ----------

double measure_tage_table(PmcSession& pmc, int hist_len, int patterns_half,
                          int repeats, int iters) {
    // patterns_half * 2 total patterns: K = ceil(log2(patterns_half)) varying
    // branches + `filler` unrolled taken branches to place `sel` at `hist_len`.
    int k_bits = 0;
    while ((1 << k_bits) < patterns_half) {
        ++k_bits;
    }
    const int filler = std::max(0, hist_len - k_bits - 1);
    const int total_patterns = 2 * patterns_half;
    std::vector<uint8_t> outcomes(static_cast<size_t>(total_patterns), 0);
    for (int id = 0; id < patterns_half; ++id) {
        uint64_t x = static_cast<uint64_t>(id) * 0xBF58476D1CE4E5B9ULL + 3ULL;
        const uint8_t b = static_cast<uint8_t>((x >> 27) & 1ULL);
        // sel=0 -> b, sel=1 -> 1-b so short-history tables cannot predict
        outcomes[static_cast<size_t>(id * 2)] = b;
        outcomes[static_cast<size_t>(id * 2 + 1)] = static_cast<uint8_t>(1U - b);
    }

    CodeBuffer buf(512ULL * 1024ULL);
    CodeEmitter e(buf);
    const size_t entry = e.offset();
    // Prologue matching bpu_units PhrCondFn(uint64_t id_sel, const uint8_t* out, uint64_t* deltas, uint32_t* hw)
    e.emit_u8(0x53);
    e.emit_u8(0x41);
    e.emit_u8(0x54);
    e.emit_u8(0x41);
    e.emit_u8(0x55);
    e.emit_u8(0x41);
    e.emit_u8(0x56);
    e.emit_u8(0x41);
    e.emit_u8(0x57);
    e.emit_u8(0x55);
    e.emit_u8(0x48);
    e.emit_u8(0x83);
    e.emit_u8(0xEC);
    e.emit_u8(0x38);

    // r12 = rdi (id_sel = id*2 + sel), r13 = rsi (outcomes), r14 = rdx (deltas),
    // r15 = rcx (hw_idx)
    e.emit_u8(0x49);
    e.emit_u8(0x89);
    e.emit_u8(0xFC);
    e.emit_u8(0x49);
    e.emit_u8(0x89);
    e.emit_u8(0xF5);
    e.emit_u8(0x49);
    e.emit_u8(0x89);
    e.emit_u8(0xD6);
    e.emit_u8(0x49);
    e.emit_u8(0x89);
    e.emit_u8(0xCF);

    emit_unrolled_taken_jcc(e, 260);
    // Bit 0 of r12 (sel) at distance `hist_len`
    e.emit_u8(0x4C);
    e.emit_u8(0x89);
    e.emit_u8(0xE2);  // mov rdx, r12
    e.emit_u8(0x48);
    e.emit_u8(0x83);
    e.emit_u8(0xE2);
    e.emit_u8(0x01);  // and rdx, 1
    emit_sel_encoder(e);
    emit_unrolled_taken_jcc(e, filler);
    for (int b = 1; b <= k_bits; ++b) {
        // bt r12, b (49 0F BA E4 b)
        e.emit_u8(0x49);
        e.emit_u8(0x0F);
        e.emit_u8(0xBA);
        e.emit_u8(0xE4);
        e.emit_u8(static_cast<uint8_t>(b));
        const size_t jc_p = e.offset();
        e.emit_u8(0x0F);
        e.emit_u8(0x82);
        e.emit_i32(0);
        e.emit_nops(64);
        const size_t jmp_j = e.emit_jmp_rel32_placeholder();
        e.emit_nops(64);
        e.patch_rel32(jc_p + 2ULL, e.offset());
        e.emit_nops(64);
        e.patch_rel32(jmp_j, e.offset());
        e.emit_nops(32);
    }

    // Load outcome r11d = outcomes[r12] so cpuid never clobbers it:
    // movzx r11d, byte ptr [r13 + r12 + 0] = 47 0F B6 5C 25 00
    e.emit_u8(0x47);
    e.emit_u8(0x0F);
    e.emit_u8(0xB6);
    e.emit_u8(0x5C);
    e.emit_u8(0x25);
    e.emit_u8(0x00);

    auto emit_cpuid = [&]() {
        e.emit_u8(0x31);
        e.emit_u8(0xC0);
        e.emit_u8(0x0F);
        e.emit_u8(0xA2);
    };
    auto emit_rdpmc_k = [&](uint8_t k) {
        e.emit_u8(0x41);
        e.emit_u8(0x8B);
        e.emit_u8(0x4C);
        e.emit_u8(0x27);
        e.emit_u8(static_cast<uint8_t>(4U * k));
        e.emit_u8(0x0F);
        e.emit_u8(0x33);
        e.emit_u8(0x48);
        e.emit_u8(0xC1);
        e.emit_u8(0xE2);
        e.emit_u8(0x20);
        e.emit_u8(0x48);
        e.emit_u8(0x09);
        e.emit_u8(0xD0);
    };

    e.align_to(64);
    emit_cpuid();
    for (uint8_t k = 0; k < 2; ++k) {
        emit_rdpmc_k(k);
        e.emit_u8(0x48);
        e.emit_u8(0x89);
        e.emit_u8(0x44);
        e.emit_u8(0x24);
        e.emit_u8(static_cast<uint8_t>(8U * k));
    }
    emit_cpuid();

    // cmp r11d, 1 (41 83 FB 01); je taken
    e.emit_u8(0x41);
    e.emit_u8(0x83);
    e.emit_u8(0xFB);
    e.emit_u8(0x01);
    const size_t je_p = e.emit_je_rel32_placeholder();
    e.emit_nops(64);
    e.patch_rel32(je_p, e.offset());
    e.emit_nops(64);

    emit_cpuid();
    for (uint8_t k = 0; k < 2; ++k) {
        emit_rdpmc_k(k);
        e.emit_u8(0x48);
        e.emit_u8(0x2B);
        e.emit_u8(0x44);
        e.emit_u8(0x24);
        e.emit_u8(static_cast<uint8_t>(8U * k));
        e.emit_u8(0x49);
        e.emit_u8(0x89);
        e.emit_u8(0x46);
        e.emit_u8(static_cast<uint8_t>(8U * (k + 1U)));
    }
    e.emit_u8(0x48);
    e.emit_u8(0x83);
    e.emit_u8(0xC4);
    e.emit_u8(0x38);
    e.emit_u8(0x5D);
    e.emit_u8(0x41);
    e.emit_u8(0x5F);
    e.emit_u8(0x41);
    e.emit_u8(0x5E);
    e.emit_u8(0x41);
    e.emit_u8(0x5D);
    e.emit_u8(0x41);
    e.emit_u8(0x5C);
    e.emit_u8(0x5B);
    e.emit_ret();
    buf.finalize_rx();

    auto fn = reinterpret_cast<PatCondFn>(e.ptr_at(entry));
    uint64_t deltas[3]{};
    const int train_r = std::max(4, 2000 / total_patterns);
    for (int tr = 0; tr < train_r; ++tr) {
        for (int p = 0; p < total_patterns; ++p) {
            fn(static_cast<uint64_t>(p), outcomes.data(), deltas,
               pmc.hw_indices());
        }
    }

    uint64_t sum_con = 0, sum_misp = 0;
    const int sweep_r = std::max(2, std::min(repeats * iters / total_patterns, 200));
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (int sr = 0; sr < sweep_r; ++sr) {
        for (int s = 0; s < total_patterns; ++s) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            const uint64_t p =
                (rng >> 32) % static_cast<uint64_t>(total_patterns);
            arrow_lake::mfence();
            fn(p, outcomes.data(), deltas, pmc.hw_indices());
            sum_con += deltas[1] & pmc.counter_mask();
            sum_misp += deltas[2] & pmc.counter_mask();
        }
    }
    return (sum_con > 0) ? (100.0 * static_cast<double>(sum_misp) / sum_con)
                         : 0.0;
}

double measure_loop_predictor(PmcSession& pmc, uint64_t trip_k, int outer_runs) {
    CodeBuffer buf(4096);
    CodeEmitter e(buf);
    const size_t entry = e.offset();
    // arg0 (rdi) = trip count K
    e.emit_u8(0x48);
    e.emit_u8(0x85);
    e.emit_u8(0xFF);  // test rdi, rdi
    const size_t jz_exit = e.emit_je_rel32_placeholder();
    e.align_to(16);
    const size_t loop_top = e.offset();
    e.emit_nops(4);
    e.emit_u8(0x48);
    e.emit_u8(0xFF);
    e.emit_u8(0xCF);  // dec rdi
    const size_t jnz = e.emit_jne_rel32_placeholder();
    e.patch_rel32(jnz, loop_top);
    e.patch_rel32(jz_exit, e.offset());
    e.emit_ret();
    MeasuredCallFn fn = e.emit_measured_call_wrapper(entry, 2);
    buf.finalize_rx();

    uint64_t deltas[3]{};
    for (int w = 0; w < 64; ++w) {
        fn(trip_k, nullptr, deltas, pmc.hw_indices());
    }
    uint64_t sum_misp = 0;
    for (int r = 0; r < outer_runs; ++r) {
        fn(trip_k, nullptr, deltas, pmc.hw_indices());
        sum_misp += deltas[2] & pmc.counter_mask();
    }
    return static_cast<double>(sum_misp) / static_cast<double>(outer_runs);
}

void run_tage(int core_id, int repeats, int iters) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const auto ids =
        arrow_lake::parse_counter_ids(is_atom ? "227,219" : "203,207");
    PmcSession pmc(core_id, ids);

    std::cout << "\n=== 5A. TAGE Capacity vs Correlation Distance L (core="
              << core_id << ") ===\n";
    std::cout << std::setw(6) << "L" << " | P=8    P=32   P=128  P=512  P=1024 "
                                   "P=2048 P=4096\n";
    for (int l : {4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 168, 180, 194}) {
        std::cout << std::setw(6) << l << " | ";
        for (int ph : {4, 16, 64, 256, 512, 1024, 2048}) {
            const double rate =
                measure_tage_table(pmc, l, ph, repeats, iters);
            std::cout << std::setw(5) << std::fixed << std::setprecision(1)
                      << rate << "% ";
        }
        std::cout << "\n";
    }

    std::cout << "\n=== 5B. Loop Predictor Max Trip Count (core=" << core_id
              << ") ===\n"
              << std::setw(10) << "Trip_K" << std::setw(14) << "MispCon/Loop\n";
    uint64_t last_low = 0;
    uint64_t first_high = 0;
    for (uint64_t k : {8ULL,   16ULL,   32ULL,   64ULL,   128ULL,  192ULL,
                       255ULL, 256ULL,  257ULL,  384ULL,  511ULL,  512ULL,
                       513ULL, 1023ULL, 1024ULL, 1025ULL, 2047ULL, 2048ULL,
                       2049ULL, 4095ULL, 4096ULL, 4097ULL, 8192ULL, 16384ULL}) {
        const double mpl = measure_loop_predictor(pmc, k, 200);
        std::cout << std::setw(10) << k << std::setw(14) << std::fixed
                  << std::setprecision(3) << mpl << "\n";
        if (first_high == 0 && mpl >= 0.50) {
            first_high = k;
        } else if (first_high == 0 && mpl < 0.25) {
            last_low = k;
        }
    }
    if (first_high > last_low && (first_high - last_low) <= 256) {
        std::cout << "-- Fine Scan K=" << last_low << ".." << first_high << " --\n";
        for (uint64_t k = last_low; k <= first_high; ++k) {
            const double mpl = measure_loop_predictor(pmc, k, 200);
            std::cout << std::setw(10) << k << std::setw(14) << std::fixed
                      << std::setprecision(3) << mpl << "\n";
        }
    }
}

// ---------- Mode 6: rsb (depth + Cyc/Call tiers + call+0 suppression) ----------

void measure_rsb_point(PmcSession& pmc_ret, PmcSession& pmc_cyc, int depth,
                       int call_zero_cnt, int repeats, int iters,
                       double& out_cyc_ret, double& out_misp_call,
                       double& out_bac_call) {
    CodeBuffer buf(std::max<size_t>(16384ULL,
                                    static_cast<size_t>(depth) * 32ULL + 12288ULL));
    CodeEmitter e(buf);
    std::vector<size_t> fn_offs(static_cast<size_t>(depth), 0);
    std::vector<size_t> call_patches;
    for (int k = 0; k < depth; ++k) {
        e.align_to(16);
        fn_offs[static_cast<size_t>(k)] = e.offset();
        if (k + 1 < depth) {
            e.emit_u8(0xE8);
            call_patches.push_back(e.offset());
            e.emit_i32(0);
        } else {
            for (int z = 0; z < call_zero_cnt; ++z) {
                e.emit_u8(0xE8);
                e.emit_i32(0);  // call +0
                e.emit_u8(0x58);  // pop rax
            }
            emit_unrolled_taken_jcc(e, 256);
        }
        e.emit_ret();
    }
    for (size_t k = 0; k < call_patches.size(); ++k) {
        e.patch_rel32(call_patches[k], fn_offs[k + 1]);
    }
    e.align_to(16);
    const size_t entry = e.offset();
    e.emit_mov_rdx_rdi();
    e.emit_cmp_rdx_1();
    const size_t je_b = e.emit_je_rel32_placeholder();
    e.align_to(16);
    e.emit_u8(0xE8);
    const size_t ca = e.offset();
    e.emit_i32(0);
    e.emit_ret();
    e.align_to(64);
    e.patch_rel32(je_b, e.offset());
    e.emit_u8(0xE8);
    const size_t cb = e.offset();
    e.emit_i32(0);
    e.emit_ret();
    e.patch_rel32(ca, fn_offs[0]);
    e.patch_rel32(cb, fn_offs[0]);

    MeasuredCallFn fn = e.emit_measured_call_wrapper(entry, 2);
    buf.finalize_rx();

    uint64_t d1[3]{}, d2[3]{};
    for (int w = 0; w < 32; ++w) {
        fn(w & 1ULL, nullptr, d1, pmc_ret.hw_indices());
    }
    uint64_t sum_ret = 0, sum_misp = 0, sum_cyc = 0, sum_bac = 0;
    for (int r = 0; r < repeats; ++r) {
        for (int it = 0; it < iters; ++it) {
            const uint64_t sel = arrow_lake::rdrand_bit();
            arrow_lake::mfence();
            fn(sel, nullptr, d1, pmc_ret.hw_indices());
            fn(sel, nullptr, d2, pmc_cyc.hw_indices());
            sum_ret += d1[1] & pmc_ret.counter_mask();
            sum_misp += d1[2] & pmc_ret.counter_mask();
            sum_cyc += d2[1] & pmc_cyc.counter_mask();
            sum_bac += d2[2] & pmc_cyc.counter_mask();
        }
    }
    const double calls = static_cast<double>(repeats) * iters;
    out_misp_call = static_cast<double>(sum_misp) / calls;
    out_cyc_ret =
        (sum_ret > 0) ? (static_cast<double>(sum_cyc) / sum_ret) : 0.0;
    out_bac_call = static_cast<double>(sum_bac) / calls;
}

void run_rsb(int core_id, int repeats, int iters) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    PmcSession pmc_ret(core_id,
                       arrow_lake::parse_counter_ids(is_atom ? "229,230"
                                                             : "228,214"));
    PmcSession pmc_cyc(core_id,
                       arrow_lake::parse_counter_ids(is_atom ? "100,212"
                                                             : "100,211"));

    std::cout << "\n=== 6A. RSB Depth & Latency Tiers (core=" << core_id
              << ") ===\n"
              << std::setw(6) << "Depth" << std::setw(10) << "Cyc/Ret"
              << std::setw(12) << "Misp/Call" << std::setw(12)
              << "BAClr/Call\n";

    std::vector<int> depths;
    if (!is_atom) {
        for (int d = 1; d <= 24; ++d) {
            depths.push_back(d);
        }
        for (int d : {28, 32, 48, 64}) {
            depths.push_back(d);
        }
    } else {
        for (int d : {1,  4,  8,  12, 16, 17, 20, 24, 31, 32,  33,  48,
                      63, 64, 65, 96, 125, 126, 127, 128, 129, 130, 132}) {
            depths.push_back(d);
        }
    }
    for (int d : depths) {
        double cyc_ret = 0, misp_c = 0, bac_c = 0;
        measure_rsb_point(pmc_ret, pmc_cyc, d, 0, repeats, iters, cyc_ret,
                          misp_c, bac_c);
        std::cout << std::setw(6) << d << std::setw(10) << std::fixed
                  << std::setprecision(2) << cyc_ret << std::setw(12)
                  << std::setprecision(3) << misp_c << std::setw(12)
                  << bac_c << "\n";
    }

    const int boundary_d = is_atom ? 127 : 16;
    std::cout << "\n=== 6B. call +0 RSB Push/Suppression Test (base D="
              << boundary_d << ") ===\n"
              << std::setw(8) << "Call+0s" << std::setw(12) << "Misp/Call\n";
    for (int z : {0, 1, 2, 4}) {
        double cyc_ret = 0, misp_c = 0, bac_c = 0;
        measure_rsb_point(pmc_ret, pmc_cyc, boundary_d, z, repeats, iters,
                          cyc_ret, misp_c, bac_c);
        std::cout << std::setw(8) << z << std::setw(12) << std::fixed
                  << std::setprecision(3) << misp_c << "\n";
    }
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --mode btb-tiers|btb-hash|phr|ibp|tage|rsb|all\n"
              << "  --core <id>      CPU core ID (default: 4)\n"
              << "  --repeats <R>    Repeats (default: 3)\n"
              << "  --iters <I>      Iterations (default: 1000)\n";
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
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (a == "--mode") {
            const std::string m = next_arg(i, a);
            if (m == "btb-tiers") {
                cfg.mode = ProbeMode::kBtbTiers;
            } else if (m == "btb-hash") {
                cfg.mode = ProbeMode::kBtbHash;
            } else if (m == "phr") {
                cfg.mode = ProbeMode::kPhr;
            } else if (m == "ibp") {
                cfg.mode = ProbeMode::kIbp;
            } else if (m == "tage") {
                cfg.mode = ProbeMode::kTage;
            } else if (m == "rsb") {
                cfg.mode = ProbeMode::kRsb;
            } else if (m == "all") {
                cfg.mode = ProbeMode::kAll;
            } else {
                throw std::invalid_argument("Unknown mode: " + m);
            }
        } else if (a == "--core") {
            cfg.core_id = std::stoi(next_arg(i, a));
        } else if (a == "--repeats") {
            cfg.repeats = std::stoi(next_arg(i, a));
        } else if (a == "--iters") {
            cfg.iters = std::stoi(next_arg(i, a));
        } else {
            throw std::invalid_argument("Unknown argument: " + a);
        }
    }
    return cfg;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const Config cfg = parse_args(argc, argv);
        arrow_lake::pin_to_core(cfg.core_id);
        arrow_lake::set_high_priority();
        arrow_lake::warmup_cpu();

        switch (cfg.mode) {
            case ProbeMode::kBtbTiers:
                run_btb_tiers(cfg.core_id, cfg.repeats);
                break;
            case ProbeMode::kBtbHash:
                run_btb_hash(cfg.core_id, cfg.repeats);
                break;
            case ProbeMode::kPhr:
                run_phr(cfg.core_id, cfg.repeats, cfg.iters);
                break;
            case ProbeMode::kIbp:
                run_ibp(cfg.core_id, cfg.repeats, cfg.iters);
                break;
            case ProbeMode::kTage:
                run_tage(cfg.core_id, cfg.repeats, cfg.iters);
                break;
            case ProbeMode::kRsb:
                run_rsb(cfg.core_id, cfg.repeats, cfg.iters);
                break;
            case ProbeMode::kAll:
                run_btb_tiers(cfg.core_id, cfg.repeats);
                run_btb_hash(cfg.core_id, cfg.repeats);
                run_phr(cfg.core_id, cfg.repeats, cfg.iters);
                run_ibp(cfg.core_id, cfg.repeats, cfg.iters);
                run_tage(cfg.core_id, cfg.repeats, cfg.iters);
                run_rsb(cfg.core_id, cfg.repeats, cfg.iters);
                break;
        }
        arrow_lake::restore_normal_priority();
    } catch (const std::exception& ex) {
        arrow_lake::restore_normal_priority();
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
