#include "code_emitter.h"
#include "pmc_driver.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using arrow_lake::CodeBuffer;
using arrow_lake::CodeEmitter;
using arrow_lake::MeasuredCallFn;
using arrow_lake::PmcSample;
using arrow_lake::PmcSession;

using PhrCondFn = void (*)(uint64_t, uint64_t*, const uint32_t*);

enum class UnitMode { kRsb, kPhrIndir, kPhrCond, kAll };

struct Config {
    UnitMode mode = UnitMode::kAll;
    int core_id = 4;
    int repeats = 3;
    int iters = 1000;
    int max_rsb = 64;
};

// Emits a 1-taken-branch selector encoder (PC differs between sel=0 and sel=1,
// while taken-branch count is identically 1 in both paths).
void emit_sel_branch_encoder(CodeEmitter& e) {
    e.emit_cmp_rdx_1();
    const size_t je_t1 = e.emit_je_rel32_placeholder();
    e.emit_nops(64);
    const size_t jmp_t0 = e.emit_jmp_rel32_placeholder();
    e.emit_nops(64);
    e.patch_rel32(je_t1, e.offset());
    e.emit_nops(64);
    e.patch_rel32(jmp_t0, e.offset());
    e.emit_nops(64);
}

// Emits `count` distinct taken conditional jumps at 16-byte PCs so the BPU
// records unique history entries (avoiding loop compression on Lion Cove).
void emit_unrolled_taken_jcc(CodeEmitter& e, int count) {
    if (count <= 0) {
        return;
    }
    e.emit_u8(0x31);
    e.emit_u8(0xC0);  // xor eax, eax (ZF = 1)
    for (int i = 0; i < count; ++i) {
        // je rel32 (+10 bytes) = 6 bytes, followed by 10 bytes NOP -> 16B stride
        e.emit_u8(0x0F);
        e.emit_u8(0x84);
        e.emit_i32(10);
        e.emit_nops(10);
    }
}

void run_rsb_depth(int core_id, int max_rsb, int repeats, int iters) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const auto ids = arrow_lake::parse_counter_ids(
        is_atom ? "229,230" : "228,214");
    PmcSession pmc(core_id, ids);
    if (!pmc.can_fast_rdpmc()) {
        throw std::runtime_error("RSB test requires fast user-space RDPMC");
    }

    std::cout << "\n=== RSB Depth Sweep (core=" << core_id << " ["
              << (is_atom ? "E-core/Skymont" : "P-core/Lion Cove")
              << "], D=1.." << max_rsb << ") ===\n";
    std::cout << std::setw(6) << "Depth" << std::setw(12) << "BrRet"
              << std::setw(12) << "RetMisp" << std::setw(12) << "Misp/Call"
              << std::setw(12) << "MispRate%" << "\n";

    int rsb_limit = -1;
    for (int d = 1; d <= max_rsb; ++d) {
        CodeBuffer buffer(std::max<size_t>(
            16384ULL, static_cast<size_t>(d) * 32ULL + 8192ULL));
        CodeEmitter e(buffer);

        std::vector<size_t> fn_offsets(static_cast<size_t>(d), 0);
        std::vector<size_t> call_patches;
        call_patches.reserve(static_cast<size_t>(d));

        for (int k = 0; k < d; ++k) {
            e.align_to(16);
            fn_offsets[static_cast<size_t>(k)] = e.offset();
            if (k + 1 < d) {
                e.emit_u8(0xE8);  // call rel32
                call_patches.push_back(e.offset());
                e.emit_i32(0);
            } else {
                // Flush PHR in leaf so fallback predictor cannot guess site_A/B.
                emit_unrolled_taken_jcc(e, 256);
            }
            e.emit_ret();
        }
        for (size_t k = 0; k < call_patches.size(); ++k) {
            e.patch_rel32(call_patches[k], fn_offsets[k + 1]);
        }

        // Entry with two alternating call sites calling f_0 (sel=0 vs sel=1).
        e.align_to(16);
        const size_t entry_off = e.offset();
        e.emit_mov_rdx_rdi();
        e.emit_cmp_rdx_1();
        const size_t je_site_b = e.emit_je_rel32_placeholder();
        e.align_to(16);
        e.emit_u8(0xE8);  // site_A: call f_0
        const size_t call_a = e.offset();
        e.emit_i32(0);
        e.emit_ret();
        e.align_to(64);
        e.patch_rel32(je_site_b, e.offset());
        e.emit_u8(0xE8);  // site_B: call f_0
        const size_t call_b = e.offset();
        e.emit_i32(0);
        e.emit_ret();
        e.patch_rel32(call_a, fn_offsets[0]);
        e.patch_rel32(call_b, fn_offsets[0]);

        MeasuredCallFn measured_fn = e.emit_measured_call_wrapper(entry_off, 2);
        buffer.finalize_rx();

        uint64_t deltas[3] = {0, 0, 0};
        // Warmup alternating call sites
        for (int w = 0; w < 32; ++w) {
            measured_fn(w & 1ULL, nullptr, deltas, pmc.hw_indices());
        }

        uint64_t sum_ret = 0;
        uint64_t sum_misp = 0;
        for (int r = 0; r < repeats; ++r) {
            for (int it = 0; it < iters; ++it) {
                const uint64_t sel = arrow_lake::rdrand_bit();
                arrow_lake::mfence();
                measured_fn(sel, nullptr, deltas, pmc.hw_indices());
                sum_ret += deltas[1] & pmc.counter_mask();
                sum_misp += deltas[2] & pmc.counter_mask();
            }
        }
        const double total_calls =
            static_cast<double>(repeats) * static_cast<double>(iters);
        const double misp_per_call =
            (total_calls > 0.0) ? (static_cast<double>(sum_misp) / total_calls)
                                : 0.0;
        const double rate =
            (sum_ret > 0) ? (100.0 * static_cast<double>(sum_misp) /
                             static_cast<double>(sum_ret))
                          : 0.0;
        if (rsb_limit < 0 && misp_per_call > 0.10) {
            rsb_limit = d - 1;
        }
        std::cout << std::setw(6) << d << std::setw(12)
                  << (sum_ret / static_cast<uint64_t>(repeats))
                  << std::setw(12)
                  << (sum_misp / static_cast<uint64_t>(repeats))
                  << std::setw(12) << std::fixed << std::setprecision(3)
                  << misp_per_call << std::setw(11) << std::setprecision(2)
                  << rate << "%\n";
    }
    if (rsb_limit > 0) {
        std::cout << ">>> Measured RSB depth (>0.10 Misp/Call onset at D="
                  << (rsb_limit + 1) << "): " << rsb_limit << " entries\n";
    }
}

double measure_phr_indir_point(PmcSession& pmc,
                               int dummy_branches,
                               int repeats,
                               int iters) {
    CodeBuffer buffer(1024ULL * 1024ULL);
    CodeEmitter e(buffer);

    const size_t entry_off = e.offset();
    e.emit_mov_rdx_rdi();
    const size_t lea0 = e.emit_lea_r10_rip_placeholder();
    const size_t lea1 = e.emit_lea_r9_rip_placeholder();
    e.emit_cmp_rdx_1();
    e.emit_cmove_r10_r9();
    e.emit_mfence();

    // Flush prior PHR, encode 1 bit from sel, then shift by dummy_branches
    emit_unrolled_taken_jcc(e, 300);
    emit_sel_branch_encoder(e);
    emit_unrolled_taken_jcc(e, dummy_branches);

    e.align_to(64);
    e.emit_jmp_r10();
    e.emit_nops(64);
    e.patch_rel32(lea0, e.offset());
    e.emit_nops(64);
    e.emit_ret();
    e.patch_rel32(lea1, e.offset());
    e.emit_nops(64);
    e.emit_ret();

    MeasuredCallFn measured_fn = e.emit_measured_call_wrapper(entry_off, 2);
    buffer.finalize_rx();

    uint64_t deltas[3] = {0, 0, 0};
    for (int w = 0; w < 64; ++w) {
        measured_fn(w & 1ULL, nullptr, deltas, pmc.hw_indices());
    }

    uint64_t sum_indir = 0;
    uint64_t sum_misp = 0;
    for (int r = 0; r < repeats; ++r) {
        for (int it = 0; it < iters; ++it) {
            const uint64_t sel = arrow_lake::rdrand_bit();
            arrow_lake::mfence();
            measured_fn(sel, nullptr, deltas, pmc.hw_indices());
            sum_indir += deltas[1] & pmc.counter_mask();
            sum_misp += deltas[2] & pmc.counter_mask();
        }
    }
    return (sum_indir > 0) ? (100.0 * static_cast<double>(sum_misp) /
                              static_cast<double>(sum_indir))
                           : 0.0;
}

void run_phr_indir(int core_id, int repeats, int iters) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const auto ids = arrow_lake::parse_counter_ids(
        is_atom ? "216,215" : "205,206");
    PmcSession pmc(core_id, ids);
    if (!pmc.can_fast_rdpmc()) {
        throw std::runtime_error("phr-indir requires fast user-space RDPMC");
    }

    std::cout << "\n=== IBP Path History Register (PHR) Length (core=" << core_id
              << " [" << (is_atom ? "E-core/Skymont" : "P-core/Lion Cove")
              << "]) ===\n";
    std::cout << std::setw(10) << "DummyBr" << std::setw(12) << "BrMispInd%\n";

    int first_high = -1;
    int last_low = 0;
    for (int l = 0; l <= 512; l += 16) {
        const double rate = measure_phr_indir_point(pmc, l, repeats, iters);
        std::cout << std::setw(10) << l << std::setw(11) << std::fixed
                  << std::setprecision(2) << rate << "%\n";
        if (first_high < 0 && rate > 25.0) {
            first_high = l;
        } else if (first_high < 0) {
            last_low = l;
        }
    }

    if (first_high > 0) {
        std::cout << "\n-- Fine Scan around L=" << last_low << ".."
                  << first_high << " --\n";
        int exact_len = -1;
        for (int l = std::max(0, last_low - 4); l <= first_high + 4; ++l) {
            const double rate = measure_phr_indir_point(pmc, l, repeats, iters);
            std::cout << std::setw(10) << l << std::setw(11) << std::fixed
                      << std::setprecision(2) << rate << "%\n";
            if (exact_len < 0 && rate > 25.0) {
                exact_len = l;
            }
        }
        if (exact_len > 0) {
            std::cout << ">>> IBP PHR capacity cliff (DummyBr): "
                      << exact_len << " (+1 selector branch)\n";
        }
    }
}

PhrCondFn build_phr_cond_fn(CodeBuffer& buffer, int dummy_branches) {
    CodeEmitter e(buffer);
    const size_t entry_off = e.offset();

    // Prologue: save callee-saved regs (48B) + 56B frame => rsp % 16 == 0
    e.emit_u8(0x53);                  // push rbx
    e.emit_u8(0x41); e.emit_u8(0x54);   // push r12
    e.emit_u8(0x41); e.emit_u8(0x55);   // push r13
    e.emit_u8(0x41); e.emit_u8(0x56);   // push r14
    e.emit_u8(0x41); e.emit_u8(0x57);   // push r15
    e.emit_u8(0x55);                  // push rbp
    e.emit_u8(0x48); e.emit_u8(0x83); e.emit_u8(0xEC); e.emit_u8(0x38);

    // r12 = rdi (sel), r14 = rsi (out_deltas), r15 = rdx (hw_indices)
    e.emit_u8(0x49); e.emit_u8(0x89); e.emit_u8(0xFC);  // mov r12, rdi
    e.emit_u8(0x49); e.emit_u8(0x89); e.emit_u8(0xF6);  // mov r14, rsi
    e.emit_u8(0x49); e.emit_u8(0x89); e.emit_u8(0xD7);  // mov r15, rdx

    // Flush prior PHR with distinct taken PCs, encode 1 bit from sel, then shift
    e.emit_u8(0x4C); e.emit_u8(0x89); e.emit_u8(0xE2);  // mov rdx, r12
    emit_unrolled_taken_jcc(e, 300);
    e.emit_u8(0x4C); e.emit_u8(0x89); e.emit_u8(0xE2);  // mov rdx, r12
    emit_sel_branch_encoder(e);
    emit_unrolled_taken_jcc(e, dummy_branches);

    auto emit_cpuid_ser = [&]() {
        e.emit_u8(0x31); e.emit_u8(0xC0);  // xor eax, eax
        e.emit_u8(0x0F); e.emit_u8(0xA2);  // cpuid
    };
    auto emit_rdtsc_rax = [&]() {
        e.emit_u8(0x0F); e.emit_u8(0x31);
        e.emit_u8(0x48); e.emit_u8(0xC1); e.emit_u8(0xE2); e.emit_u8(0x20);
        e.emit_u8(0x48); e.emit_u8(0x09); e.emit_u8(0xD0);
    };
    auto emit_rdpmc_k = [&](uint8_t k) {
        e.emit_u8(0x41); e.emit_u8(0x8B); e.emit_u8(0x4C); e.emit_u8(0x27);
        e.emit_u8(static_cast<uint8_t>(4U * k));
        e.emit_u8(0x0F); e.emit_u8(0x33);
        e.emit_u8(0x48); e.emit_u8(0xC1); e.emit_u8(0xE2); e.emit_u8(0x20);
        e.emit_u8(0x48); e.emit_u8(0x09); e.emit_u8(0xD0);
    };

    e.align_to(64);
    // Measure ONLY the single final conditional branch (cmp r12, 1; je)
    emit_cpuid_ser();
    for (uint8_t k = 0; k < 2; ++k) {
        emit_rdpmc_k(k);
        e.emit_u8(0x48); e.emit_u8(0x89); e.emit_u8(0x44); e.emit_u8(0x24);
        e.emit_u8(static_cast<uint8_t>(8U * k));
    }
    emit_cpuid_ser();
    emit_rdtsc_rax();
    e.emit_u8(0x48); e.emit_u8(0x89); e.emit_u8(0x44); e.emit_u8(0x24);
    e.emit_u8(0x20);

    // cmp r12, 1 (49 83 FC 01); je cond_taken
    e.emit_u8(0x49); e.emit_u8(0x83); e.emit_u8(0xFC); e.emit_u8(0x01);
    const size_t je_patch = e.emit_je_rel32_placeholder();
    e.emit_nops(64);
    e.patch_rel32(je_patch, e.offset());
    e.emit_nops(64);

    emit_cpuid_ser();
    emit_rdtsc_rax();
    e.emit_u8(0x48); e.emit_u8(0x2B); e.emit_u8(0x44); e.emit_u8(0x24);
    e.emit_u8(0x20);
    e.emit_u8(0x49); e.emit_u8(0x89); e.emit_u8(0x06);
    emit_cpuid_ser();
    for (uint8_t k = 0; k < 2; ++k) {
        emit_rdpmc_k(k);
        e.emit_u8(0x48); e.emit_u8(0x2B); e.emit_u8(0x44); e.emit_u8(0x24);
        e.emit_u8(static_cast<uint8_t>(8U * k));
        e.emit_u8(0x49); e.emit_u8(0x89); e.emit_u8(0x46);
        e.emit_u8(static_cast<uint8_t>(8U * (k + 1U)));
    }

    e.emit_u8(0x48); e.emit_u8(0x83); e.emit_u8(0xC4); e.emit_u8(0x38);
    e.emit_u8(0x5D);
    e.emit_u8(0x41); e.emit_u8(0x5F);
    e.emit_u8(0x41); e.emit_u8(0x5E);
    e.emit_u8(0x41); e.emit_u8(0x5D);
    e.emit_u8(0x41); e.emit_u8(0x5C);
    e.emit_u8(0x5B);
    e.emit_ret();

    buffer.finalize_rx();
    return reinterpret_cast<PhrCondFn>(e.ptr_at(entry_off));
}

double measure_phr_cond_point(PmcSession& pmc,
                              int dummy_branches,
                              int repeats,
                              int iters) {
    CodeBuffer buffer(1024ULL * 1024ULL);
    PhrCondFn fn = build_phr_cond_fn(buffer, dummy_branches);

    uint64_t deltas[3] = {0, 0, 0};
    for (int w = 0; w < 64; ++w) {
        fn(w & 1ULL, deltas, pmc.hw_indices());
    }

    uint64_t sum_cond = 0;
    uint64_t sum_misp = 0;
    for (int r = 0; r < repeats; ++r) {
        for (int it = 0; it < iters; ++it) {
            const uint64_t sel = arrow_lake::rdrand_bit();
            arrow_lake::mfence();
            fn(sel, deltas, pmc.hw_indices());
            sum_cond += deltas[1] & pmc.counter_mask();
            sum_misp += deltas[2] & pmc.counter_mask();
        }
    }
    return (sum_cond > 0) ? (100.0 * static_cast<double>(sum_misp) /
                             static_cast<double>(sum_cond))
                          : 0.0;
}

void run_phr_cond(int core_id, int repeats, int iters) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const auto ids = arrow_lake::parse_counter_ids(
        is_atom ? "227,219" : "203,207");
    PmcSession pmc(core_id, ids);
    if (!pmc.can_fast_rdpmc()) {
        throw std::runtime_error("phr-cond requires fast user-space RDPMC");
    }

    std::cout << "\n=== Conditional Predictor (TAGE) History Length (core="
              << core_id << " ["
              << (is_atom ? "E-core/Skymont" : "P-core/Lion Cove")
              << "]) ===\n";
    std::cout << std::setw(10) << "DummyBr" << std::setw(12) << "BrMispCon%\n";

    static constexpr int kCondGrid[] = {
        0,   16,  32,  48,  64,  80,  96,  112,  128,  144,  160,  176,  192,
        224, 256, 288, 320, 352, 384, 448, 512,  640,  768,  1024, 1280, 1536,
        2048,
    };

    int first_high = -1;
    int last_low = 0;
    for (int l : kCondGrid) {
        const double rate = measure_phr_cond_point(pmc, l, repeats, iters);
        std::cout << std::setw(10) << l << std::setw(11) << std::fixed
                  << std::setprecision(2) << rate << "%\n";
        if (first_high < 0 && rate > 25.0) {
            first_high = l;
        } else if (first_high < 0) {
            last_low = l;
        }
    }

    if (first_high > 0) {
        std::cout << "\n-- Fine Scan around L=" << last_low << ".."
                  << first_high << " --\n";
        int exact_len = -1;
        for (int l = std::max(0, last_low - 4); l <= first_high + 4; ++l) {
            const double rate = measure_phr_cond_point(pmc, l, repeats, iters);
            std::cout << std::setw(10) << l << std::setw(11) << std::fixed
                      << std::setprecision(2) << rate << "%\n";
            if (exact_len < 0 && rate > 25.0) {
                exact_len = l;
            }
        }
        if (exact_len > 0) {
            std::cout << ">>> Conditional PHR/history cliff (DummyBr): "
                      << exact_len << " (+1 selector branch)\n";
        }
    }
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --mode rsb|phr-indir|phr-cond|all  (default: all)\n"
              << "  --core <id>                        CPU core ID (default: 4)\n"
              << "  --repeats <R>                      Repeats (default: 3)\n"
              << "  --iters <I>                        Iterations (default: 1000)\n"
              << "  --max-rsb <D>                      Max RSB depth (default: 64)\n";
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
            if (m == "rsb") {
                cfg.mode = UnitMode::kRsb;
            } else if (m == "phr-indir") {
                cfg.mode = UnitMode::kPhrIndir;
            } else if (m == "phr-cond") {
                cfg.mode = UnitMode::kPhrCond;
            } else if (m == "all") {
                cfg.mode = UnitMode::kAll;
            } else {
                throw std::invalid_argument("Unknown mode: " + m);
            }
        } else if (arg == "--core") {
            cfg.core_id = std::stoi(next_arg(i, arg));
        } else if (arg == "--repeats") {
            cfg.repeats = std::stoi(next_arg(i, arg));
        } else if (arg == "--iters") {
            cfg.iters = std::stoi(next_arg(i, arg));
        } else if (arg == "--max-rsb") {
            cfg.max_rsb = std::stoi(next_arg(i, arg));
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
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

        if (cfg.mode == UnitMode::kRsb || cfg.mode == UnitMode::kAll) {
            run_rsb_depth(cfg.core_id, cfg.max_rsb, cfg.repeats, cfg.iters);
        }
        if (cfg.mode == UnitMode::kPhrIndir || cfg.mode == UnitMode::kAll) {
            run_phr_indir(cfg.core_id, cfg.repeats, cfg.iters);
        }
        if (cfg.mode == UnitMode::kPhrCond || cfg.mode == UnitMode::kAll) {
            run_phr_cond(cfg.core_id, cfg.repeats, cfg.iters);
        }

        arrow_lake::restore_normal_priority();
        return 0;
    } catch (const std::exception& ex) {
        arrow_lake::restore_normal_priority();
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
