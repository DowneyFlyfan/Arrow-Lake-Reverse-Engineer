#include "code_emitter.h"
#include "pmc_driver.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using arrow_lake::FixedPageMapper;
using arrow_lake::PmcSample;
using arrow_lake::PmcSession;
using arrow_lake::VoidFn;

constexpr uintptr_t kBaseAddr = 0x10000000ULL;
constexpr uintptr_t kMaxUserAddr = (1ULL << 47) - 4096ULL;

enum class BenchMode { kSweep, kAssoc, kFold };

struct Config {
    BenchMode mode = BenchMode::kSweep;
    int core_id = 4;
    std::string counters_csv = "203,211";
    int num_evict = 64;
    int min_bit = 7;
    int max_bit = 24;
    int split_bit = 15;
    int min_evict = 8;
    int max_evict = 72;
    int step = 8;
    int repeats = 5;
    int iters = 1000;
    std::string pairs_spec = "0-6,1-7,2-8,3-9,4-10,5-11";
    std::string csv_path;
};

struct TrialResult {
    double miss_rate = 0.0;
    uint64_t total_branches = 0;
    uint64_t total_misses = 0;
    uint64_t avg_cycles = 0;
};

inline void call_with_zf(VoidFn fn) {
    __asm__ __volatile__("xorl %%eax, %%eax\n\t"
                         "call *%0\n\t"
                         :
                         : "r"(fn)
                         : "rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10",
                           "r11", "cc", "memory");
}

inline void nop_barrier_512() {
    __asm__ __volatile__(".rept 512\n\tnop\n\t.endr\n\t" : : : "memory");
}

inline void nop_barrier_64() {
    __asm__ __volatile__(".rept 64\n\tnop\n\t.endr\n\t" : : : "memory");
}

TrialResult run_btb_trial(PmcSession &pmc, uintptr_t target_addr,
                          const std::vector<uintptr_t> &evict_addrs,
                          int repeats, int iters) {
    FixedPageMapper mapper;
    VoidFn target_fn = mapper.emit_cond_je_stub(target_addr);
    std::vector<VoidFn> evict_fns;
    evict_fns.reserve(evict_addrs.size());
    for (uintptr_t addr : evict_addrs) {
        evict_fns.push_back(mapper.emit_cond_je_stub(addr));
    }
    mapper.finalize_rx();

    std::vector<double> repeat_rates;
    repeat_rates.reserve(static_cast<size_t>(repeats));
    uint64_t sum_total = 0;
    uint64_t sum_miss = 0;
    uint64_t sum_cycles = 0;

    for (int r = 0; r < repeats; ++r) {
        uint64_t rep_total = 0;
        uint64_t rep_miss = 0;
        uint64_t rep_cycles = 0;

        for (int it = 0; it < iters; ++it) {
            call_with_zf(target_fn);
            nop_barrier_512();

            for (VoidFn evict_fn : evict_fns) {
                call_with_zf(evict_fn);
                nop_barrier_64();
            }

            nop_barrier_512();

            const PmcSample start = pmc.sample_start_2();
            call_with_zf(target_fn);
            const PmcSample delta = pmc.sample_end_2(start);

            nop_barrier_512();

            rep_cycles += delta.cycles;
            rep_total += delta.counters[0];
            rep_miss += delta.counters[1];
        }

        const double rate = (rep_total > 0)
                                ? (100.0 * static_cast<double>(rep_miss) /
                                   static_cast<double>(rep_total))
                                : 0.0;
        repeat_rates.push_back(rate);
        sum_total += rep_total;
        sum_miss += rep_miss;
        sum_cycles += rep_cycles;
    }

    std::sort(repeat_rates.begin(), repeat_rates.end());
    const double median_rate =
        repeat_rates.empty() ? 0.0 : repeat_rates[repeat_rates.size() / 2];

    TrialResult res{};
    res.miss_rate = median_rate;
    res.total_branches = sum_total;
    res.total_misses = sum_miss;
    res.avg_cycles = (repeats > 0 && iters > 0)
                         ? (sum_cycles / static_cast<uint64_t>(repeats * iters))
                         : 0;
    return res;
}

std::vector<std::pair<int, int>> parse_pairs(const std::string &spec) {
    std::vector<std::pair<int, int>> out;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) {
            continue;
        }
        const size_t dash = item.find('-');
        if (dash == std::string::npos) {
            throw std::invalid_argument("Invalid pair format (expected a-b): " +
                                        item);
        }
        int a = std::stoi(item.substr(0, dash));
        int b = std::stoi(item.substr(dash + 1));
        out.emplace_back(a, b);
    }
    return out;
}

void print_usage(const char *prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --mode sweep|assoc|fold    Experiment mode (default: sweep)\n"
        << "  --core <id>                CPU core ID (default: 4)\n"
        << "  --counters <c0,c1>         PMC IDs: total,miss (default: "
           "203,211)\n"
        << "  --num-evict <N>            Eviction branches for sweep/fold "
           "(default: 64)\n"
        << "  --min-bit <B>              Sweep start split_bit (default: 7)\n"
        << "  --max-bit <B>              Sweep end split_bit (default: 24)\n"
        << "  --split-bit <B>            Shared low bits for assoc/fold "
           "(default: 15)\n"
        << "  --min-evict <N>            Assoc sweep min branches (default: "
           "8)\n"
        << "  --max-evict <N>            Assoc sweep max branches (default: "
           "72)\n"
        << "  --step <S>                 Assoc sweep step (default: 8)\n"
        << "  --pairs <a-b,c-d,...>      Bit pairs for fold mode\n"
        << "  --repeats <R>              Outer repetitions (default: 5)\n"
        << "  --iters <I>                Inner iterations per repeat (default: "
           "1000)\n"
        << "  --csv <path>               Optional CSV output path\n";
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
        } else if (arg == "--mode") {
            const std::string m = next_arg(i, arg);
            if (m == "sweep") {
                cfg.mode = BenchMode::kSweep;
            } else if (m == "assoc") {
                cfg.mode = BenchMode::kAssoc;
            } else if (m == "fold") {
                cfg.mode = BenchMode::kFold;
            } else {
                throw std::invalid_argument("Unknown mode: " + m);
            }
        } else if (arg == "--core") {
            cfg.core_id = std::stoi(next_arg(i, arg));
        } else if (arg == "--counters") {
            cfg.counters_csv = next_arg(i, arg);
        } else if (arg == "--num-evict") {
            cfg.num_evict = std::stoi(next_arg(i, arg));
        } else if (arg == "--min-bit") {
            cfg.min_bit = std::stoi(next_arg(i, arg));
        } else if (arg == "--max-bit") {
            cfg.max_bit = std::stoi(next_arg(i, arg));
        } else if (arg == "--split-bit") {
            cfg.split_bit = std::stoi(next_arg(i, arg));
        } else if (arg == "--min-evict") {
            cfg.min_evict = std::stoi(next_arg(i, arg));
        } else if (arg == "--max-evict") {
            cfg.max_evict = std::stoi(next_arg(i, arg));
        } else if (arg == "--step") {
            cfg.step = std::stoi(next_arg(i, arg));
        } else if (arg == "--repeats") {
            cfg.repeats = std::stoi(next_arg(i, arg));
        } else if (arg == "--iters") {
            cfg.iters = std::stoi(next_arg(i, arg));
        } else if (arg == "--pairs") {
            cfg.pairs_spec = next_arg(i, arg);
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
                "Need at least 2 counters (total,miss)");
        }

        PmcSession pmc(cfg.core_id, counter_ids);
        arrow_lake::set_high_priority();
        arrow_lake::warmup_cpu();

        std::ofstream csv;
        if (!cfg.csv_path.empty()) {
            csv.open(cfg.csv_path);
        }

        if (cfg.mode == BenchMode::kSweep) {
            std::cout << "BTB Index Sweep (core=" << cfg.core_id
                      << ", num_evict=" << cfg.num_evict
                      << ", split_bit=" << cfg.min_bit << ".." << cfg.max_bit
                      << ")\n";
            if (csv.is_open()) {
                csv << "split_bit,miss_rate,total,miss,avg_cycles\n";
            }
            int highest_index_bit = -1;
            for (int bit = cfg.min_bit; bit <= cfg.max_bit; ++bit) {
                const uintptr_t step = 1ULL << (bit + 1);
                const uintptr_t max_needed =
                    kBaseAddr + static_cast<uintptr_t>(cfg.num_evict) * step;
                if (max_needed > kMaxUserAddr) {
                    std::cout << "  split_bit=" << std::setw(2) << bit
                              << "  SKIP (address exceeds canonical limit)\n";
                    continue;
                }
                std::vector<uintptr_t> evicts;
                evicts.reserve(static_cast<size_t>(cfg.num_evict));
                for (int i = 0; i < cfg.num_evict; ++i) {
                    evicts.push_back(kBaseAddr +
                                     static_cast<uintptr_t>(i + 1) * step);
                }
                const auto res = run_btb_trial(pmc, kBaseAddr, evicts,
                                               cfg.repeats, cfg.iters);
                std::cout << "  split_bit=" << std::setw(2) << bit
                          << "  miss_rate=" << std::fixed
                          << std::setprecision(1) << std::setw(6)
                          << res.miss_rate << "%  (" << res.total_misses << "/"
                          << res.total_branches << ", cycles=" << res.avg_cycles
                          << ")\n";
                if (csv.is_open()) {
                    csv << bit << "," << std::fixed << std::setprecision(2)
                        << res.miss_rate << "," << res.total_branches << ","
                        << res.total_misses << "," << res.avg_cycles << "\n";
                }
                if (highest_index_bit < 0 && res.miss_rate > 90.0) {
                    highest_index_bit = bit;
                }
            }
            if (highest_index_bit >= 0) {
                std::cout << "\n>>> Highest index bit = " << highest_index_bit
                          << " (PC[" << highest_index_bit << ":0])\n";
            }
        } else if (cfg.mode == BenchMode::kAssoc) {
            std::cout << "BTB Associativity Sweep (core=" << cfg.core_id
                      << ", split_bit=" << cfg.split_bit
                      << ", num_evict=" << cfg.min_evict << ".."
                      << cfg.max_evict << " step " << cfg.step << ")\n";
            if (csv.is_open()) {
                csv << "num_evict,miss_rate,total,miss,avg_cycles\n";
            }
            const uintptr_t tag_step = 1ULL << (cfg.split_bit + 1);
            for (int n = cfg.min_evict; n <= cfg.max_evict; n += cfg.step) {
                std::vector<uintptr_t> evicts;
                evicts.reserve(static_cast<size_t>(n));
                for (int i = 0; i < n; ++i) {
                    evicts.push_back(kBaseAddr +
                                     static_cast<uintptr_t>(i + 1) * tag_step);
                }
                const auto res = run_btb_trial(pmc, kBaseAddr, evicts,
                                               cfg.repeats, cfg.iters);
                std::cout << "  num_evict=" << std::setw(3) << n
                          << "  miss_rate=" << std::fixed
                          << std::setprecision(1) << std::setw(6)
                          << res.miss_rate << "%  (" << res.total_misses << "/"
                          << res.total_branches << ", cycles=" << res.avg_cycles
                          << ")\n";
                if (csv.is_open()) {
                    csv << n << "," << std::fixed << std::setprecision(2)
                        << res.miss_rate << "," << res.total_branches << ","
                        << res.total_misses << "," << res.avg_cycles << "\n";
                }
            }
        } else {
            const auto pairs = parse_pairs(cfg.pairs_spec);
            std::cout << "BTB Fold Test (core=" << cfg.core_id
                      << ", split_bit=" << cfg.split_bit
                      << ", num_evict=" << cfg.num_evict << ")\n";
            if (csv.is_open()) {
                csv << "bit_a,bit_b,miss_rate,total,miss,avg_cycles\n";
            }
            const uintptr_t tag_step = 1ULL << (cfg.split_bit + 1);
            std::vector<uintptr_t> evicts;
            evicts.reserve(static_cast<size_t>(cfg.num_evict));
            for (int i = 0; i < cfg.num_evict; ++i) {
                evicts.push_back(kBaseAddr +
                                 static_cast<uintptr_t>(i + 1) * tag_step);
            }
            for (const auto &[a, b] : pairs) {
                const uintptr_t mask = (1ULL << a) | (1ULL << b);
                const uintptr_t target_addr = kBaseAddr ^ mask;
                if (target_addr < 0x10000ULL || target_addr > kMaxUserAddr) {
                    std::cout << "  (" << std::setw(2) << a << ","
                              << std::setw(2) << b << "): SKIP invalid addr\n";
                    continue;
                }
                const auto res = run_btb_trial(pmc, target_addr, evicts,
                                               cfg.repeats, cfg.iters);
                const char *marker =
                    (res.miss_rate > 90.0) ? " ***FOLD***" : "";
                std::cout << "  (" << std::setw(2) << a << "," << std::setw(2)
                          << b << "): miss_rate=" << std::fixed
                          << std::setprecision(1) << std::setw(6)
                          << res.miss_rate << "%  (" << res.total_misses << "/"
                          << res.total_branches << ")" << marker << "\n";
                if (csv.is_open()) {
                    csv << a << "," << b << "," << std::fixed
                        << std::setprecision(2) << res.miss_rate << ","
                        << res.total_branches << "," << res.total_misses << ","
                        << res.avg_cycles << "\n";
                }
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
