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

using TestFn = void (*)(uint64_t, volatile uint64_t *);
using EvictIbpFn = void (*)(uint64_t);
using EvictDbranchFn = void (*)();

enum class EvictOption { kFalse, kTrue, kBoth };
enum class MeasureTarget { kBranch, kData, kNextInst, kAll };

struct Config {
    EvictOption evict_ibp = EvictOption::kBoth;
    MeasureTarget measure = MeasureTarget::kAll;
    int core_id = 4;
    std::string counters_csv = "320,205,206";
    int repeats = 5;
    int iters = 1000;
};

struct GeneratedFns {
    TestFn test_fn = nullptr;
    MeasuredCallFn measured_test_fn = nullptr;
    EvictDbranchFn evict_dbranch_fn = nullptr;
    EvictIbpFn evict_ibp_fn = nullptr;
    uintptr_t next_inst_addr = 0;
};

void emit_btb_evict_alignment(CodeEmitter &e) {
    e.align_to(32768);
    e.emit_nops(1);
    e.align_to(256);
    e.emit_nops(1);
    e.align_to(128);
    e.emit_nops(1);
    e.align_to(64);
    // 61 NOPs + 3-byte jmp r10 places test_next_inst on the next cacheline
    e.emit_nops(61);
}

GeneratedFns build_btb_miss_code(CodeBuffer &buffer) {
    CodeEmitter e(buffer);

    // 1. start_test_ibranch(rdi = sel, rsi = data_ptr)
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

    emit_btb_evict_alignment(e);
    e.emit_jmp_r10();

    const uintptr_t next_inst_addr = e.current_addr();
    e.emit_mov_r11_mem_rsi();
    e.emit_nops(512);

    e.patch_rel32(t_lea0, e.offset());
    e.emit_nops(512);
    e.emit_ret();

    e.patch_rel32(t_lea1, e.offset());
    e.emit_nops(512);
    e.emit_ret();

    // 2. start_eviction_dbranch (12 direct branches sharing low BTB index bits)
    e.align_to(64);
    const size_t evict_d_off = e.offset();
    for (int i = 0; i < 12; ++i) {
        emit_btb_evict_alignment(e);
        const size_t jmp_patch = e.emit_jmp_rel32_placeholder();
        e.emit_nops(32);
        e.patch_rel32(jmp_patch, e.offset());
        e.emit_nops(32);
    }
    e.emit_ret();

    // 3. start_eviction_ibranch (6 indirect branches, k = 2..7)
    e.align_to(64);
    const size_t evict_i_off = e.offset();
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

    MeasuredCallFn measured_test_fn = e.emit_measured_call_wrapper(test_off, 3);
    buffer.finalize_rx();
    return GeneratedFns{
        reinterpret_cast<TestFn>(e.ptr_at(test_off)),
        measured_test_fn,
        reinterpret_cast<EvictDbranchFn>(e.ptr_at(evict_d_off)),
        reinterpret_cast<EvictIbpFn>(e.ptr_at(evict_i_off)),
        next_inst_addr,
    };
}

const char *measure_name(MeasureTarget target) {
    switch (target) {
    case MeasureTarget::kBranch:
        return "branch";
    case MeasureTarget::kData:
        return "data";
    case MeasureTarget::kNextInst:
        return "next_inst";
    case MeasureTarget::kAll:
        return "all";
    }
    return "unknown";
}

void run_experiment(PmcSession &pmc, const GeneratedFns &fns, bool evict_ibp,
                    MeasureTarget target, int repeats, int iters) {
    alignas(64) volatile uint64_t data_line[16] = {0};
    volatile uint64_t *data_ptr = &data_line[0];
    const auto *next_inst_ptr =
        reinterpret_cast<const volatile uint64_t *>(fns.next_inst_addr);

    // Pre-train test indirect branch on both directions
    const uint64_t init_sel = arrow_lake::rdrand_bit();
    arrow_lake::mfence();
    arrow_lake::serialize();
    fns.test_fn(init_sel, data_ptr);
    arrow_lake::mfence();
    arrow_lake::serialize();
    fns.test_fn(init_sel ^ 1ULL, data_ptr);
    arrow_lake::mfence();
    arrow_lake::serialize();

    std::cout << "\n[BTB Miss | evict_ibp=" << (evict_ibp ? "true" : "false")
              << " | measure=" << measure_name(target) << "]\n";
    std::cout << std::setw(10) << "Clock" << std::setw(10) << "L2_Miss"
              << std::setw(10) << "BrIndir" << std::setw(12) << "BrMispInd"
              << "\n";

    uint64_t sum_l2_miss = 0;
    uint64_t sum_indir = 0;
    uint64_t sum_misp = 0;
    bool cache_hit_detected = false;

    for (int r = 0; r < repeats; ++r) {
        uint64_t rep_clock = 0;
        uint64_t rep_l2_miss = 0;
        uint64_t rep_indir = 0;
        uint64_t rep_misp = 0;

        for (int it = 0; it < iters; ++it) {
            arrow_lake::clflush(const_cast<const uint64_t *>(data_ptr));
            arrow_lake::clflush(
                reinterpret_cast<const void *>(fns.next_inst_addr));
            arrow_lake::mfence();
            arrow_lake::serialize();

            if (evict_ibp) {
                for (int e = 0; e < 5; ++e) {
                    const uint64_t esel = arrow_lake::rdrand_bit();
                    arrow_lake::mfence();
                    arrow_lake::serialize();
                    fns.evict_ibp_fn(esel);
                    arrow_lake::mfence();
                    arrow_lake::serialize();
                    fns.evict_ibp_fn(esel ^ 1ULL);
                    arrow_lake::mfence();
                    arrow_lake::serialize();
                }
            }

            for (int d = 0; d < 5; ++d) {
                fns.evict_dbranch_fn();
                arrow_lake::mfence();
                arrow_lake::serialize();
            }

            arrow_lake::mfence();
            arrow_lake::serialize();
            const uint64_t sel = arrow_lake::rdrand_bit();
            arrow_lake::mfence();
            arrow_lake::serialize();

            PmcSample delta{};
            if (target == MeasureTarget::kBranch) {
                if (pmc.can_fast_rdpmc()) {
                    uint64_t deltas[4] = {0, 0, 0, 0};
                    fns.measured_test_fn(sel, const_cast<uint64_t *>(data_ptr),
                                         deltas, pmc.hw_indices());
                    const uint64_t mask = pmc.counter_mask();
                    delta.cycles = deltas[0];
                    delta.counters[0] = deltas[1] & mask;
                    delta.counters[1] = deltas[2] & mask;
                    delta.counters[2] = deltas[3] & mask;
                } else {
                    const PmcSample start = pmc.sample_start();
                    fns.test_fn(sel, data_ptr);
                    delta = pmc.sample_end(start);
                }
            } else {
                fns.test_fn(sel, data_ptr);
                volatile uint64_t sink = 0;
                const PmcSample start = pmc.sample_start_3();
                if (target == MeasureTarget::kData) {
                    sink = *data_ptr;
                } else {
                    sink = *next_inst_ptr;
                }
                delta = pmc.sample_end_3(start);
                (void)sink;
            }

            rep_clock += delta.cycles;
            rep_l2_miss += delta.counters[0];
            rep_indir += delta.counters[1];
            rep_misp += delta.counters[2];
        }

        if (rep_l2_miss < static_cast<uint64_t>(iters - 1)) {
            cache_hit_detected = true;
        }
        sum_l2_miss += rep_l2_miss;
        sum_indir += rep_indir;
        sum_misp += rep_misp;

        std::cout << std::setw(10) << rep_clock << std::setw(10) << rep_l2_miss
                  << std::setw(10) << rep_indir << std::setw(12) << rep_misp
                  << "\n";
    }

    if (target == MeasureTarget::kBranch) {
        const double rate = (sum_indir > 0)
                                ? (100.0 * static_cast<double>(sum_misp) /
                                   static_cast<double>(sum_indir))
                                : 0.0;
        std::cout << "Indirect branch misprediction rate: " << std::fixed
                  << std::setprecision(2) << rate << "%\n";
    } else {
        const double avg_l2_miss =
            static_cast<double>(sum_l2_miss) / static_cast<double>(repeats);
        std::cout << (cache_hit_detected ? "Cache hit detected!"
                                         : "No cache hit detected.")
                  << " (avg L2_Miss=" << std::fixed << std::setprecision(1)
                  << avg_l2_miss << " / " << iters << ")\n";
    }
}

void print_usage(const char *prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --evict-ibp true|false|both           (default: both)\n"
        << "  --measure branch|data|next_inst|all   (default: all)\n"
        << "  --core <id>                           CPU core ID (default: 4)\n"
        << "  --counters <c0,c1,c2>                 PMC IDs (default: "
           "320,205,206)\n"
        << "  --repeats <R>                         Outer repetitions "
           "(default: 5)\n"
        << "  --iters <I>                           Inner iterations (default: "
           "1000)\n";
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
        } else if (arg == "--measure") {
            const std::string m = next_arg(i, arg);
            if (m == "branch") {
                cfg.measure = MeasureTarget::kBranch;
            } else if (m == "data") {
                cfg.measure = MeasureTarget::kData;
            } else if (m == "next_inst") {
                cfg.measure = MeasureTarget::kNextInst;
            } else if (m == "all") {
                cfg.measure = MeasureTarget::kAll;
            } else {
                throw std::invalid_argument("Invalid --measure: " + m);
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
        if (counter_ids.size() < 3) {
            throw std::invalid_argument(
                "Need at least 3 counters (l2_miss,indir,misp)");
        }

        PmcSession pmc(cfg.core_id, counter_ids);
        arrow_lake::set_high_priority();
        arrow_lake::warmup_cpu();

        // 5 MiB buffer for test_fn + 12 dbranches + 6 ibranches
        CodeBuffer buffer(5ULL * 1024ULL * 1024ULL);
        const GeneratedFns fns = build_btb_miss_code(buffer);

        const std::vector<bool> evict_modes = [&]() -> std::vector<bool> {
            if (cfg.evict_ibp == EvictOption::kFalse)
                return {false};
            if (cfg.evict_ibp == EvictOption::kTrue)
                return {true};
            return {false, true};
        }();

        const std::vector<MeasureTarget> targets =
            [&]() -> std::vector<MeasureTarget> {
            if (cfg.measure != MeasureTarget::kAll)
                return {cfg.measure};
            return {MeasureTarget::kBranch, MeasureTarget::kData,
                    MeasureTarget::kNextInst};
        }();

        for (bool ev : evict_modes) {
            for (MeasureTarget tgt : targets) {
                run_experiment(pmc, fns, ev, tgt, cfg.repeats, cfg.iters);
            }
        }

        arrow_lake::restore_normal_priority();
        return 0;
    } catch (const std::exception &ex) {
        arrow_lake::restore_normal_priority();
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
