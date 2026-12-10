#include "code_emitter.h"
#include "pmc_driver.h"

#include <linux/perf_event.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using arrow_lake::CodeBuffer;
using arrow_lake::CodeEmitter;
using arrow_lake::PmcSample;
using arrow_lake::PmcSession;

using JitLoopFn = uint64_t (*)(uint64_t);

inline void gem5_reset_stats() {
    uint64_t rdi = 0;
    uint64_t rsi = 0;
    asm volatile(".byte 0x0F, 0x04; .word 0x0040"
                 : "+D"(rdi), "+S"(rsi)
                 :
                 : "rax", "memory");
}

inline void gem5_dump_stats() {
    uint64_t rdi = 0;
    uint64_t rsi = 0;
    asm volatile(".byte 0x0F, 0x04; .word 0x0041"
                 : "+D"(rdi), "+S"(rsi)
                 :
                 : "rax", "memory");
}

class FixedInstCounter {
  public:
    explicit FixedInstCounter(int core_id) {
        const char* dev = arrow_lake::is_atom_core(core_id)
                              ? "/sys/bus/event_source/devices/cpu_atom/type"
                              : "/sys/bus/event_source/devices/cpu_core/type";
        uint32_t pmu_type = PERF_TYPE_RAW;
        std::ifstream f(dev);
        if (f >> pmu_type) {
            perf_event_attr pe{};
            pe.type = pmu_type;
            pe.size = sizeof(pe);
            pe.config = 0xC0ULL;  // INST_RETIRED.ANY
            pe.disabled = 0;
            pe.exclude_kernel = 1;
            pe.exclude_hv = 1;
            fd_ = static_cast<int>(
                syscall(__NR_perf_event_open, &pe, 0, -1, -1, 0));
        }
    }

    ~FixedInstCounter() {
        if (fd_ >= 0) {
            close(fd_);
        }
    }

    FixedInstCounter(const FixedInstCounter&) = delete;
    FixedInstCounter& operator=(const FixedInstCounter&) = delete;

    uint64_t read() const {
        if (fd_ < 0) {
            return 0;
        }
        uint64_t val = 0;
        if (::read(fd_, &val, sizeof(val)) !=
            static_cast<ssize_t>(sizeof(val))) {
            return 0;
        }
        return val;
    }

  private:
    int fd_ = -1;
};

volatile uint64_t g_sink = 0;
alignas(64) uint64_t g_mem_var = 0;

struct BuiltWorkload {
    std::unique_ptr<CodeBuffer> buf;
    JitLoopFn fn = nullptr;
    uint64_t units_per_iter = 1;
    uint64_t iter_mult = 1;
};

void align_virtual(CodeEmitter& e, size_t alignment) {
    if (alignment <= 65536ULL) {
        e.align_to(alignment);
        return;
    }
    const uintptr_t cur = e.current_addr();
    const uintptr_t aligned = (cur + alignment - 1ULL) & ~(alignment - 1ULL);
    if (aligned > cur) {
        e.emit_nops(static_cast<size_t>(aligned - cur));
    }
}

void emit_alu_of_len(CodeEmitter& e, size_t len, size_t idx) {
    static constexpr uint8_t reg_code[6] = {0, 1, 2, 6, 7, 0};
    const size_t slot = idx % 6;
    const bool r8 = (slot == 5);
    const uint8_t rc = reg_code[slot];

    if (len == 1) {
        e.emit_u8(0x90);
        return;
    }
    if (len == 2) {
        const uint8_t rc2 = reg_code[idx % 5];
        e.emit_u8(0x31);
        e.emit_u8(static_cast<uint8_t>(0xC0U | (rc2 << 3) | rc2));
        return;
    }
    if (len == 4) {
        e.emit_u8(r8 ? 0x49 : 0x48);
        e.emit_u8(0x83);
        e.emit_u8(static_cast<uint8_t>(0xC0U | rc));
        e.emit_u8(0x01);
        return;
    }
    if (len == 5) {
        const uint8_t rc2 = reg_code[idx % 5];
        e.emit_u8(static_cast<uint8_t>(0xB8U + rc2));
        e.emit_u32(1U);
        return;
    }
    e.emit_u8(r8 ? 0x49 : 0x48);
    e.emit_u8(0x83);
    e.emit_u8(static_cast<uint8_t>(0xC0U | rc));
    e.emit_u8(0x01);
}

struct LoopScaffold {
    size_t body_start = 0;
    size_t fn_entry = 0;
};

LoopScaffold emit_loop_prologue(CodeEmitter& e, bool setup_fusion = false) {
    e.align_to(64);
    const size_t entry = e.offset();
    e.emit_u8(0x49);
    e.emit_u8(0x89);
    e.emit_u8(0xFB);  // mov r11, rdi
    e.emit_u8(0x31);
    e.emit_u8(0xC0);  // xor eax, eax
    if (setup_fusion) {
        const uintptr_t mv = reinterpret_cast<uintptr_t>(&g_mem_var);
        e.emit_u8(0x48);
        e.emit_u8(0xBE);
        e.emit_u32(static_cast<uint32_t>(mv & 0xFFFFFFFFULL));
        e.emit_u32(static_cast<uint32_t>(mv >> 32));
        e.emit_u8(0xB8);
        e.emit_u32(1U);  // mov eax, 1
        e.emit_u8(0x45);
        e.emit_u8(0x31);
        e.emit_u8(0xD2);  // xor r10d, r10d
    }
    e.align_to(64);
    return {e.offset(), entry};
}

void emit_loop_epilogue(CodeEmitter& e, size_t loop_top) {
    e.emit_u8(0x49);
    e.emit_u8(0xFF);
    e.emit_u8(0xCB);  // dec r11
    e.emit_u8(0x0F);
    e.emit_u8(0x85);  // jnz rel32
    const size_t disp = e.offset();
    e.emit_i32(0);
    e.patch_rel32(disp, loop_top);
    e.emit_ret();
}

BuiltWorkload build_strided_jmp(size_t n_blocks,
                                size_t stride,
                                bool rotate_l1i_sets,
                                uint64_t iter_mult,
                                bool no_thp = false) {
    auto buf = std::make_unique<CodeBuffer>(
        static_cast<size_t>(n_blocks + 5) * stride);
    if (no_thp) {
        (void)madvise(buf->data(), buf->capacity(), MADV_NOHUGEPAGE);
    }
    CodeEmitter e(*buf);
    const auto sc = emit_loop_prologue(e);
    size_t prev = e.emit_jmp_rel32_placeholder();
    for (size_t i = 0; i < n_blocks; ++i) {
        align_virtual(e, stride);
        if (rotate_l1i_sets) {
            const size_t set_off = (i & 63U) * 64ULL;
            if (set_off > 0) {
                e.emit_nops(set_off);
            }
        }
        e.patch_rel32(prev, e.offset());
        if (i + 1 < n_blocks) {
            prev = e.emit_jmp_rel32_placeholder();
        }
    }
    emit_loop_epilogue(e, sc.body_start);
    buf->finalize_rx();
    auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
    return {std::move(buf), fn, static_cast<uint64_t>(n_blocks), iter_mult};
}

BuiltWorkload build_workload(const std::string& name) {
    if (name == "fe_l1i_hit") {
        return build_strided_jmp(512, 64ULL, false, 1ULL);
    }
    if (name == "fe_l1i_miss") {
        return build_strided_jmp(1536, 64ULL, false, 1ULL);
    }
    if (name == "fe_l1i_assoc") {
        return build_strided_jmp(12, 8192ULL, false, 50ULL);
    }
    if (name == "fe_itlb_192") {
        return build_strided_jmp(192, 4096ULL, true, 2ULL, true);
    }
    if (name == "fe_itlb_384") {
        return build_strided_jmp(384, 4096ULL, true, 1ULL, true);
    }
    if (name == "fe_btb_l2") {
        return build_strided_jmp(2048, 64ULL, false, 1ULL);
    }
    if (name == "fe_dsb_hit") {
        const size_t n = 1024;
        auto buf = std::make_unique<CodeBuffer>(n * 4ULL + 4096ULL);
        CodeEmitter e(*buf);
        const auto sc = emit_loop_prologue(e);
        for (size_t i = 0; i < n; ++i) {
            emit_alu_of_len(e, 4, i);
        }
        emit_loop_epilogue(e, sc.body_start);
        buf->finalize_rx();
        return {std::move(buf), reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry)), 1ULL, 1ULL};
    }
    if (name == "fe_dsb_bust") {
        const size_t n_blk = 64;
        auto buf = std::make_unique<CodeBuffer>((n_blk + 4) * 64ULL);
        CodeEmitter e(*buf);
        const auto sc = emit_loop_prologue(e);
        size_t prev = e.emit_jmp_rel32_placeholder();
        for (size_t b = 0; b < n_blk; ++b) {
            e.align_to(64);
            e.patch_rel32(prev, e.offset());
            for (int k = 0; k < 40; ++k) {
                e.emit_u8(0x90);
            }
            if (b + 1 < n_blk) {
                prev = e.emit_jmp_rel32_placeholder();
            }
        }
        emit_loop_epilogue(e, sc.body_start);
        buf->finalize_rx();
        return {std::move(buf), reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry)), 1ULL, 1ULL};
    }
    if (name == "fe_lsd_loop") {
        const size_t n = 96;
        auto buf = std::make_unique<CodeBuffer>(4096ULL);
        CodeEmitter e(*buf);
        const auto sc = emit_loop_prologue(e);
        for (size_t i = 0; i < n; ++i) {
            emit_alu_of_len(e, 4, i);
        }
        emit_loop_epilogue(e, sc.body_start);
        buf->finalize_rx();
        return {std::move(buf), reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry)), 1ULL, 10ULL};
    }
    if (name == "fe_lcp_mite") {
        const size_t total = 4096;
        auto buf = std::make_unique<CodeBuffer>(total * 8ULL + 4096ULL);
        CodeEmitter e(*buf);
        const auto sc = emit_loop_prologue(e);
        for (size_t i = 0; i < total; ++i) {
            if ((i & 3U) == 0U) {
                // 66 81 C1 01 00 : add cx, 1 (5B LCP)
                e.emit_u8(0x66);
                e.emit_u8(0x81);
                e.emit_u8(0xC1);
                e.emit_u8(0x01);
                e.emit_u8(0x00);
            } else {
                emit_alu_of_len(e, 5, i);
            }
        }
        emit_loop_epilogue(e, sc.body_start);
        buf->finalize_rx();
        return {std::move(buf), reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry)), 1ULL, 1ULL};
    }
    if (name == "fe_cluster_blk") {
        const size_t blks = 512;
        auto buf = std::make_unique<CodeBuffer>((blks + 4) * 32ULL);
        CodeEmitter e(*buf);
        const auto sc = emit_loop_prologue(e);
        size_t prev = e.emit_jmp_rel32_placeholder();
        for (size_t b = 0; b < blks; ++b) {
            e.align_to(32);
            e.patch_rel32(prev, e.offset());
            for (size_t j = 0; j < 7; ++j) {
                emit_alu_of_len(e, 2, j);
            }
            if (b + 1 < blks) {
                prev = e.emit_jmp_rel32_placeholder();
            }
        }
        emit_loop_epilogue(e, sc.body_start);
        buf->finalize_rx();
        return {std::move(buf), reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry)), static_cast<uint64_t>(blks), 1ULL};
    }
    if (name == "fe_fusion") {
        const size_t n_pairs = 64;
        auto buf = std::make_unique<CodeBuffer>(4096ULL);
        CodeEmitter e(*buf);
        const auto sc = emit_loop_prologue(e, true);
        for (size_t i = 0; i < n_pairs; ++i) {
            // cmp r10d, 0 + jne +0 (always not taken)
            e.emit_u8(0x41);
            e.emit_u8(0x83);
            e.emit_u8(0xFA);
            e.emit_u8(0x00);
            e.emit_u8(0x75);
            e.emit_u8(0x00);
        }
        emit_loop_epilogue(e, sc.body_start);
        buf->finalize_rx();
        return {std::move(buf), reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry)), static_cast<uint64_t>(n_pairs), 10ULL};
    }
    throw std::invalid_argument("Unknown frontend workload: " + name);
}

struct HwFeRow {
    uint64_t insts = 0;
    uint64_t cycles = 0;
    uint64_t l1i_miss = 0;
    uint64_t stlb_hit = 0;
    uint64_t walk = 0;
    uint64_t dsb_uops = 0;
    uint64_t mite_uops = 0;
    uint64_t lsd_uops = 0;
    uint64_t lcp = 0;
    uint64_t uops_issued = 0;
    uint64_t baclear = 0;
    uint64_t total_units = 1;
};

HwFeRow measure_hw(int core_id,
                   int base_iters,
                   const BuiltWorkload& bw) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const uint64_t iters = static_cast<uint64_t>(base_iters) * bw.iter_mult;
    HwFeRow row{};
    row.total_units = iters * bw.units_per_iter;

    auto run_pass = [&](const std::vector<int>& cids,
                        std::array<uint64_t, 4>& out,
                        uint64_t& inst_out) {
        PmcSession pmc(core_id, cids);
        FixedInstCounter ic(core_id);
        g_sink ^= bw.fn(std::min<uint64_t>(iters, 64ULL));
        const uint64_t i0 = ic.read();
        const PmcSample s0 = pmc.sample_start();
        const uint64_t rv = bw.fn(iters);
        const PmcSample d = pmc.sample_end(s0);
        const uint64_t i1 = ic.read();
        g_sink ^= rv;
        for (size_t k = 0; k < cids.size() && k < 4; ++k) {
            out[k] = d.counters[k];
        }
        if (i1 >= i0) {
            inst_out = i1 - i0;
        }
    };

    if (!is_atom) {
        std::array<uint64_t, 4> a{}, b{}, c{};
        uint64_t inst_dummy = 0;
        run_pass({100, 249, 247, 248}, a, row.insts);
        run_pass({232, 241, 245, 244}, b, inst_dummy);
        run_pass({246, 211, 233, 243}, c, inst_dummy);
        row.cycles = a[0];
        row.l1i_miss = a[1];
        row.stlb_hit = a[2];
        row.walk = a[3];
        row.dsb_uops = b[0];
        row.mite_uops = b[1];
        row.lsd_uops = b[2];
        row.lcp = b[3];
        row.uops_issued = c[0];
        row.baclear = c[1];
    } else {
        std::array<uint64_t, 4> a{}, b{}, c{};
        uint64_t inst_dummy = 0;
        run_pass({100, 234, 262, 263}, a, row.insts);
        run_pass({264, 266, 267, 212}, b, inst_dummy);
        run_pass({265, 269, 271, 273}, c, inst_dummy);
        row.cycles = a[0];
        row.l1i_miss = a[1];
        row.stlb_hit = a[2];
        row.walk = a[3];
        row.uops_issued = b[0];
        row.lsd_uops = b[1];
        row.lcp = b[2];
        row.baclear = b[3];
        row.mite_uops = b[0];
    }
    return row;
}

void print_hw_row(const std::string& name, int core_id, const HwFeRow& r) {
    const double ipc =
        (r.cycles > 0) ? (static_cast<double>(r.insts) / r.cycles) : 0.0;
    const double cyc_u =
        static_cast<double>(r.cycles) / static_cast<double>(r.total_units);
    const double l1m_u =
        static_cast<double>(r.l1i_miss) / static_cast<double>(r.total_units);
    const double stlb_u =
        static_cast<double>(r.stlb_hit) / static_cast<double>(r.total_units);
    const double walk_u =
        static_cast<double>(r.walk) / static_cast<double>(r.total_units);
    const double uop_tot =
        static_cast<double>(r.dsb_uops + r.mite_uops + r.lsd_uops);
    const double dsb_f = (uop_tot > 0.0) ? (r.dsb_uops / uop_tot) : 0.0;
    const double mite_f = (uop_tot > 0.0) ? (r.mite_uops / uop_tot) : 0.0;
    const double lsd_f = (uop_tot > 0.0) ? (r.lsd_uops / uop_tot) : 0.0;
    const double uop_inst =
        (r.insts > 0) ? (static_cast<double>(r.uops_issued) / r.insts) : 0.0;
    const double ba_u =
        static_cast<double>(r.baclear) / static_cast<double>(r.total_units);

    std::cout << "[fe-hw core=" << core_id << " ("
              << (arrow_lake::is_atom_core(core_id) ? "skymont" : "lioncove")
              << ")] wl=" << std::setw(14) << std::left << name << std::right
              << " insts=" << r.insts << " cyc=" << r.cycles << " IPC="
              << std::fixed << std::setprecision(3) << ipc
              << " cyc/u=" << cyc_u << " | l1m/u=" << l1m_u
              << " stlb/u=" << stlb_u << " walk/u=" << walk_u
              << " | dsb=" << dsb_f << " mite=" << mite_f << " lsd=" << lsd_f
              << " | lcp=" << r.lcp << " u/inst=" << uop_inst
              << " ba/u=" << ba_u << "\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        bool hw_mode = false;
        bool sim_mode = false;
        bool use_m5ops = false;
        int core_id = 4;
        int iters = 200;
        std::string workload = "all";

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--hw") {
                hw_mode = true;
            } else if (a == "--sim") {
                sim_mode = true;
            } else if (a == "--m5ops") {
                use_m5ops = true;
            } else if (a == "--core" && i + 1 < argc) {
                core_id = std::stoi(argv[++i]);
            } else if (a == "--workload" && i + 1 < argc) {
                workload = argv[++i];
            } else if (a == "--iters" && i + 1 < argc) {
                iters = std::stoi(argv[++i]);
            } else if (a == "--help" || a == "-h") {
                std::cout
                    << "Usage: " << argv[0]
                    << " --hw|--sim [--m5ops] [--core 4|8] [--workload all|<name>] "
                       "[--iters N]\n";
                return 0;
            } else {
                throw std::invalid_argument("Unknown option: " + a);
            }
        }
        if (!hw_mode && !sim_mode) {
            sim_mode = true;
        }

        const std::vector<std::string> all_wls = {
            "fe_l1i_hit",    "fe_l1i_miss",   "fe_l1i_assoc",
            "fe_itlb_192",   "fe_itlb_384",   "fe_dsb_hit",
            "fe_dsb_bust",   "fe_lsd_loop",   "fe_lcp_mite",
            "fe_cluster_blk","fe_fusion",     "fe_btb_l2",
        };
        const std::vector<std::string> list =
            (workload == "all") ? all_wls : std::vector<std::string>{workload};

        if (hw_mode) {
            arrow_lake::pin_to_core(core_id);
            arrow_lake::warmup_cpu(150000);
        }

        for (const auto& name : list) {
            const BuiltWorkload bw = build_workload(name);
            if (hw_mode) {
                const HwFeRow r = measure_hw(core_id, iters, bw);
                print_hw_row(name, core_id, r);
            } else {
                const uint64_t total_iters =
                    static_cast<uint64_t>(iters) * bw.iter_mult;
                g_sink ^= bw.fn(std::min<uint64_t>(total_iters, 64ULL));
                if (use_m5ops) {
                    gem5_reset_stats();
                }
                const uint64_t rv = bw.fn(total_iters);
                if (use_m5ops) {
                    gem5_dump_stats();
                }
                g_sink ^= rv;
                std::cout << "[fe-sim] wl=" << name << " iters=" << iters
                          << " mult=" << bw.iter_mult
                          << " units=" << (total_iters * bw.units_per_iter)
                          << " checksum=" << rv << "\n";
            }
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
