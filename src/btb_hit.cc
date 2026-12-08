#include "code_emitter.h"
#include "pmc_driver.h"

#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using arrow_lake::CodeBuffer;
using arrow_lake::CodeEmitter;
using arrow_lake::MeasuredCallFn;
using arrow_lake::PmcSample;
using arrow_lake::PmcSession;

using SelFn = void (*)(uint64_t);

enum class EvictOption { kFalse, kTrue, kBoth };

struct Config {
    EvictOption evict_ibp = EvictOption::kBoth;
    int core_id = 4;
    std::string counters_csv = "205,206";
    int repeats = 5;
    int iters = 1000;
};

struct GeneratedFns {
    SelFn test_fn = nullptr;
    MeasuredCallFn measured_test_fn = nullptr;
    SelFn evict_fn = nullptr;
};

GeneratedFns build_btb_hit_code(CodeBuffer &buffer) {
    CodeEmitter e(buffer);

    // 1. start_test_ibranch
    const size_t test_off = e.offset();
    e.emit_mov_rdx_rdi();
    const size_t t_lea0 = e.emit_lea_r10_rip_placeholder();
    const size_t t_lea1 = e.emit_lea_r9_rip_placeholder();
    e.emit_cmp_rdx_1();
    e.emit_cmove_r10_r9();
    e.emit_mfence();

    e.emit_shift_phr(195);
    e.emit_set_phr_chain(50);
    e.emit_shift_phr(1);

    e.align_to(65536);
    e.emit_nops(64 * 77);
    e.emit_jmp_r10();
    e.emit_nops(512);

    e.patch_rel32(t_lea0, e.offset());
    e.emit_nops(512);
    e.emit_ret();

    e.patch_rel32(t_lea1, e.offset());
    e.emit_nops(512);
    e.emit_ret();

    // 2. start_eviction_ibranch (6 indirect branches, k = 2..7)
    e.align_to(64);
    const size_t evict_off = e.offset();
    e.emit_mov_rdx_rdi();
    for (int k = 2; k <= 7; ++k) {
        const size_t lea0 = e.emit_lea_r10_rip_placeholder();
        const size_t lea1 = e.emit_lea_r9_rip_placeholder();
        e.emit_cmp_rdx_1();
        e.emit_cmove_r10_r9();
        e.emit_mfence();

        e.emit_shift_phr(195);
        e.emit_set_phr_chain(50);
        e.emit_shift_phr(1);

        e.emit_nops(static_cast<size_t>(64 * k));
        e.emit_jmp_r10();
        e.emit_nops(512);

        e.patch_rel32(lea0, e.offset());
        e.emit_nops(512);

        e.patch_rel32(lea1, e.offset());
        e.emit_nops(512);
    }
    e.emit_ret();

    MeasuredCallFn measured_test_fn = e.emit_measured_call_wrapper(test_off, 2);
    buffer.finalize_rx();
    return GeneratedFns{
        reinterpret_cast<SelFn>(e.ptr_at(test_off)),
        measured_test_fn,
        reinterpret_cast<SelFn>(e.ptr_at(evict_off)),
    };
}

void run_mode(PmcSession &pmc, const GeneratedFns &fns, bool evict_ibp,
              int repeats, int iters) {
    // Train both targets of test_ibranch
    const uint64_t init_sel = arrow_lake::rdrand_bit();
    arrow_lake::mfence();
    arrow_lake::serialize();
    fns.test_fn(init_sel);
    arrow_lake::mfence();
    arrow_lake::serialize();
    fns.test_fn(init_sel ^ 1ULL);
    arrow_lake::mfence();
    arrow_lake::serialize();

    std::cout << "\n[BTB Hit | evict_ibp=" << (evict_ibp ? "true" : "false")
              << "]\n";
    std::cout << std::setw(10) << "Clock" << std::setw(12) << "BrIndir"
              << std::setw(12) << "BrMispInd" << std::setw(12) << "MispRate%"
              << "\n";

    uint64_t total_indir = 0;
    uint64_t total_misp = 0;

    for (int r = 0; r < repeats; ++r) {
        uint64_t rep_clock = 0;
        uint64_t rep_indir = 0;
        uint64_t rep_misp = 0;

        for (int it = 0; it < iters; ++it) {
            if (evict_ibp) {
                for (int e = 0; e < 5; ++e) {
                    const uint64_t esel = arrow_lake::rdrand_bit();
                    arrow_lake::mfence();
                    arrow_lake::serialize();
                    fns.evict_fn(esel);
                    arrow_lake::mfence();
                    arrow_lake::serialize();
                    fns.evict_fn(esel ^ 1ULL);
                }
            }

            arrow_lake::mfence();
            arrow_lake::serialize();

            const uint64_t sel = arrow_lake::rdrand_bit();
            arrow_lake::mfence();
            arrow_lake::serialize();

            if (pmc.can_fast_rdpmc()) {
                uint64_t deltas[3] = {0, 0, 0};
                fns.measured_test_fn(sel, nullptr, deltas, pmc.hw_indices());
                rep_clock += deltas[0];
                rep_indir += deltas[1] & pmc.counter_mask();
                rep_misp += deltas[2] & pmc.counter_mask();
            } else {
                const PmcSample start = pmc.sample_start();
                fns.test_fn(sel);
                const PmcSample delta = pmc.sample_end(start);
                rep_clock += delta.cycles;
                rep_indir += delta.counters[0];
                rep_misp += delta.counters[1];
            }
        }

        total_indir += rep_indir;
        total_misp += rep_misp;
        const double rep_rate = (rep_indir > 0)
                                    ? (100.0 * static_cast<double>(rep_misp) /
                                       static_cast<double>(rep_indir))
                                    : 0.0;
        std::cout << std::setw(10) << rep_clock << std::setw(12) << rep_indir
                  << std::setw(12) << rep_misp << std::setw(11) << std::fixed
                  << std::setprecision(2) << rep_rate << "%\n";
    }

    const double overall_rate = (total_indir > 0)
                                    ? (100.0 * static_cast<double>(total_misp) /
                                       static_cast<double>(total_indir))
                                    : 0.0;
    std::cout << "Indirect branch misprediction rate: " << std::fixed
              << std::setprecision(2) << overall_rate << "%\n";
}

void print_usage(const char *prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --evict-ibp true|false|both  IBP eviction mode (default: both)\n"
        << "  --core <id>                  CPU core ID (default: 4)\n"
        << "  --counters <c0,c1>           PMC IDs: indir,misp (default: "
           "205,206)\n"
        << "  --repeats <R>                Outer repetitions (default: 5)\n"
        << "  --iters <I>                  Inner iterations per repeat "
           "(default: 1000)\n";
}

Config parse_args(int argc, char *argv[]) {
    Config cfg;
    auto next_arg = [&](int &i, const std::string &flag) -> std::string {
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
        } else if (arg == "--evict-ibp") {
            const std::string v = next_arg(i, arg);
            if (v == "true") {
                cfg.evict_ibp = EvictOption::kTrue;
            } else if (v == "false") {
                cfg.evict_ibp = EvictOption::kFalse;
            } else if (v == "both") {
                cfg.evict_ibp = EvictOption::kBoth;
            } else {
                throw std::invalid_argument("Invalid --evict-ibp: " + v);
            }
        } else if (arg == "--core") {
            cfg.core_id = std::stoi(next_arg(i, arg));
        } else if (arg == "--counters") {
            cfg.counters_csv = next_arg(i, arg);
        } else if (arg == "--repeats") {
            cfg.repeats = std::stoi(next_arg(i, arg));
        } else if (arg == "--iters") {
            cfg.iters = std::stoi(next_arg(i, arg));
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }
    return cfg;
}

} // namespace

int main(int argc, char *argv[]) {
    try {
        const Config cfg = parse_args(argc, argv);
        const auto counter_ids =
            arrow_lake::parse_counter_ids(cfg.counters_csv);
        if (counter_ids.size() < 2) {
            throw std::invalid_argument(
                "Need at least 2 counters (indir,misp)");
        }

        PmcSession pmc(cfg.core_id, counter_ids);
        arrow_lake::set_high_priority();
        arrow_lake::warmup_cpu();

        // 4 MiB buffer is ample for test_fn + 6-branch eviction_fn
        CodeBuffer buffer(4ULL * 1024ULL * 1024ULL);
        const GeneratedFns fns = build_btb_hit_code(buffer);

        if (cfg.evict_ibp == EvictOption::kFalse ||
            cfg.evict_ibp == EvictOption::kBoth) {
            run_mode(pmc, fns, false, cfg.repeats, cfg.iters);
        }
        if (cfg.evict_ibp == EvictOption::kTrue ||
            cfg.evict_ibp == EvictOption::kBoth) {
            run_mode(pmc, fns, true, cfg.repeats, cfg.iters);
        }

        arrow_lake::restore_normal_priority();
        return 0;
    } catch (const std::exception &ex) {
        arrow_lake::restore_normal_priority();
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
