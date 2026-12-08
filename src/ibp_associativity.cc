#include "code_emitter.h"
#include "pmc_driver.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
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

using SelFn = void (*)(uint64_t);

struct GeneratedChain {
    SelFn raw_fn = nullptr;
    MeasuredCallFn measured_fn = nullptr;
};

struct Config {
    int min_branches = 1;
    int max_branches = 10;
    int core_id = 4;
    std::string counters_csv = "205,206";
    int repeats = 5;
    int iters = 1000;
    std::string csv_path;
};

GeneratedChain build_ibp_chain(CodeBuffer &buffer, int num_ibranch) {
    CodeEmitter e(buffer);
    const size_t entry_off = e.offset();

    // sel passed in rdi -> copy to rdx for SET_PHR_EVEN / cmove
    e.emit_mov_rdx_rdi();

    for (int k = 0; k < num_ibranch; ++k) {
        const size_t lea_t0 = e.emit_lea_r10_rip_placeholder();
        const size_t lea_t1 = e.emit_lea_r9_rip_placeholder();
        e.emit_cmp_rdx_1();
        e.emit_cmove_r10_r9();
        e.emit_mfence();

        e.emit_shift_phr(195);
        e.emit_set_phr_even();
        e.emit_shift_phr(20);

        e.emit_nops(static_cast<size_t>(64 * k));
        e.emit_jmp_r10();
        e.emit_nops(64);

        e.patch_rel32(lea_t0, e.offset());
        e.emit_nops(64);

        e.patch_rel32(lea_t1, e.offset());
        e.emit_nops(512);
    }

    e.emit_ret();
    MeasuredCallFn measured_fn = e.emit_measured_call_wrapper(entry_off, 2);
    buffer.finalize_rx();
    return GeneratedChain{reinterpret_cast<SelFn>(e.ptr_at(entry_off)),
                          measured_fn};
}

void print_usage(const char *prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --min-branches <N>   Min indirect branches (default: 1)\n"
        << "  --max-branches <N>   Max indirect branches (default: 10)\n"
        << "  --core <id>          CPU core ID (default: 4)\n"
        << "  --counters <c0,c1>   PMC IDs: indir,misp (default: 205,206)\n"
        << "  --repeats <R>        Outer repetitions (default: 5)\n"
        << "  --iters <I>          Inner iterations per repeat (default: "
           "1000)\n"
        << "  --csv <path>         Optional CSV output path\n";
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
        } else if (arg == "--min-branches") {
            cfg.min_branches = std::stoi(next_arg(i, arg));
        } else if (arg == "--max-branches") {
            cfg.max_branches = std::stoi(next_arg(i, arg));
        } else if (arg == "--core") {
            cfg.core_id = std::stoi(next_arg(i, arg));
        } else if (arg == "--counters") {
            cfg.counters_csv = next_arg(i, arg);
        } else if (arg == "--repeats") {
            cfg.repeats = std::stoi(next_arg(i, arg));
        } else if (arg == "--iters") {
            cfg.iters = std::stoi(next_arg(i, arg));
        } else if (arg == "--csv") {
            cfg.csv_path = next_arg(i, arg);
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

        std::ofstream csv;
        if (!cfg.csv_path.empty()) {
            csv.open(cfg.csv_path);
            csv << "num_ibranch,repeat,clock,br_indir,br_misp_ind,misp_rate\n";
        }

        std::cout << "IBP Associativity Microbenchmark (core=" << cfg.core_id
                  << ", branches=" << cfg.min_branches << ".."
                  << cfg.max_branches << ")\n";
        std::cout << std::setw(8) << "Branches" << std::setw(12) << "Clock"
                  << std::setw(12) << "BrIndir" << std::setw(12) << "BrMispInd"
                  << std::setw(12) << "MispRate%" << "\n";

        for (int n = cfg.min_branches; n <= cfg.max_branches; ++n) {
            const size_t buf_bytes = static_cast<size_t>(n * 3 + 2) * 131072ULL;
            CodeBuffer buffer(buf_bytes);
            const GeneratedChain chain = build_ibp_chain(buffer, n);
            const bool use_fast = pmc.can_fast_rdpmc();
            const uint32_t *hw_idx = pmc.hw_indices();
            const uint64_t mask = pmc.counter_mask();

            uint64_t sum_clock = 0;
            uint64_t sum_indir = 0;
            uint64_t sum_misp = 0;

            for (int r = 0; r < cfg.repeats; ++r) {
                uint64_t rep_clock = 0;
                uint64_t rep_indir = 0;
                uint64_t rep_misp = 0;

                for (int it = 0; it < cfg.iters; ++it) {
                    const uint64_t sel = arrow_lake::rdrand_bit();
                    arrow_lake::mfence();

                    if (use_fast) {
                        uint64_t deltas[3] = {0, 0, 0};
                        chain.measured_fn(sel, nullptr, deltas, hw_idx);
                        rep_clock += deltas[0];
                        rep_indir += deltas[1] & mask;
                        rep_misp += deltas[2] & mask;
                    } else {
                        const PmcSample start = pmc.sample_start();
                        chain.raw_fn(sel);
                        const PmcSample delta = pmc.sample_end(start);
                        rep_clock += delta.cycles;
                        rep_indir += delta.counters[0];
                        rep_misp += delta.counters[1];
                    }
                }

                sum_clock += rep_clock;
                sum_indir += rep_indir;
                sum_misp += rep_misp;

                if (csv.is_open()) {
                    const double rep_rate =
                        (rep_indir > 0)
                            ? (100.0 * static_cast<double>(rep_misp) /
                               static_cast<double>(rep_indir))
                            : 0.0;
                    csv << n << "," << r << "," << rep_clock << "," << rep_indir
                        << "," << rep_misp << "," << std::fixed
                        << std::setprecision(2) << rep_rate << "\n";
                }
            }

            const uint64_t avg_clock =
                sum_clock / static_cast<uint64_t>(cfg.repeats);
            const uint64_t avg_indir =
                sum_indir / static_cast<uint64_t>(cfg.repeats);
            const uint64_t avg_misp =
                sum_misp / static_cast<uint64_t>(cfg.repeats);
            const double rate = (sum_indir > 0)
                                    ? (100.0 * static_cast<double>(sum_misp) /
                                       static_cast<double>(sum_indir))
                                    : 0.0;

            std::cout << std::setw(8) << n << std::setw(12) << avg_clock
                      << std::setw(12) << avg_indir << std::setw(12) << avg_misp
                      << std::setw(11) << std::fixed << std::setprecision(2)
                      << rate << "%\n";
        }

        arrow_lake::restore_normal_priority();
        return 0;
    } catch (const std::exception &ex) {
        arrow_lake::restore_normal_priority();
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
