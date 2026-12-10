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
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using arrow_lake::CodeBuffer;
using arrow_lake::CodeEmitter;
using arrow_lake::PmcSample;
using arrow_lake::PmcSession;

using JitLoopFn = uint64_t (*)(uint64_t);

// Read hardware fixed instruction counter (INST_RETIRED.ANY) without consuming
// a programmable general-purpose PMC slot.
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

struct ProbeResult {
    double cycles = 0.0;
    double insts = 0.0;
    std::array<double, 4> ctrs{};
};

volatile uint64_t g_sink = 0;

// Measure median across `trials` repetitions using 3-4 programmable PMCs +
// FixedInstCounter (event 100 = core clock cycles MUST be in cids[0]).
ProbeResult measure_fn(int core_id,
                       JitLoopFn fn,
                       uint64_t iters,
                       const std::vector<int>& cids,
                       int trials = 7) {
    PmcSession pmc(core_id, cids);
    FixedInstCounter ic(core_id);

    // Warm up once before timing.
    g_sink ^= fn(std::min<uint64_t>(iters, 64ULL));

    std::vector<ProbeResult> samples;
    samples.reserve(static_cast<size_t>(trials));
    for (int t = 0; t < trials; ++t) {
        const uint64_t i0 = ic.read();
        const PmcSample s0 = pmc.sample_start();
        const uint64_t rv = fn(iters);
        const PmcSample d = pmc.sample_end(s0);
        const uint64_t i1 = ic.read();
        g_sink ^= rv;

        ProbeResult r{};
        r.cycles = static_cast<double>(d.counters[0]);
        r.insts = (i1 >= i0) ? static_cast<double>(i1 - i0) : 0.0;
        for (size_t k = 1; k < cids.size() && k < 4; ++k) {
            r.ctrs[k] = static_cast<double>(d.counters[k]);
        }
        samples.push_back(r);
    }

    auto med = [&](auto getter) {
        std::vector<double> v;
        v.reserve(samples.size());
        for (const auto& s : samples) {
            v.push_back(getter(s));
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    ProbeResult out{};
    out.cycles = med([](const ProbeResult& s) { return s.cycles; });
    out.insts = med([](const ProbeResult& s) { return s.insts; });
    for (size_t k = 1; k < cids.size() && k < 4; ++k) {
        out.ctrs[k] = med([k](const ProbeResult& s) { return s.ctrs[k]; });
    }
    return out;
}

// ============================================================================
// Low-level x86-64 Instruction Emitters
// ============================================================================

void emit_exact_raw_nop_len(CodeEmitter& e, size_t len) {
    // Emit prefix + 1B NOP or 0F 1F ModRM forms using benign 0x2E (CS) / 0x66?
    // Wait: avoid 0x66 for plain decode width tests so LCP cannot interfere.
    // Standard Intel multi-byte NOPs without 0x66 up to 9B, plus CS prefixes.
    static constexpr uint8_t n1[] = {0x90};
    static constexpr uint8_t n3[] = {0x0F, 0x1F, 0x00};
    static constexpr uint8_t n4[] = {0x0F, 0x1F, 0x40, 0x00};
    static constexpr uint8_t n5[] = {0x0F, 0x1F, 0x44, 0x00, 0x00};
    static constexpr uint8_t n7[] = {0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00};
    static constexpr uint8_t n8[] = {0x0F, 0x1F, 0x84, 0x00,
                                     0x00, 0x00, 0x00, 0x00};
    auto emit_arr = [&](const uint8_t* p, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            e.emit_u8(p[i]);
        }
    };
    if (len == 1) {
        emit_arr(n1, 1);
    } else if (len == 2) {
        e.emit_u8(0x2E);
        e.emit_u8(0x90);
    } else if (len == 3) {
        emit_arr(n3, 3);
    } else if (len == 4) {
        emit_arr(n4, 4);
    } else if (len == 5) {
        emit_arr(n5, 5);
    } else if (len == 6) {
        e.emit_u8(0x2E);
        emit_arr(n5, 5);
    } else if (len == 7) {
        emit_arr(n7, 7);
    } else if (len == 8) {
        emit_arr(n8, 8);
    } else {
        const size_t pad = (len >= 8) ? (len - 8) : 0;
        for (size_t i = 0; i < pad; ++i) {
            e.emit_u8(0x2E);
        }
        emit_arr(n8, 8);
    }
}

// Emit one independent ALU instruction on register slot `idx % 6`
// ({eax, ecx, edx, esi, edi, r8d}) of exact byte length `len` (1..15).
// Uses `nop` for len==1 since x86-64 has no 1B register ALU op.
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
        // add r32, r32? Use independent xor r32, r32 (breaking dependency in MITE/rename)
        if (r8) {
            // 4B REX needed for r8, so for 2B fall back to slot % 5 (eax..edi)
            const uint8_t rc2 = reg_code[idx % 5];
            e.emit_u8(0x31);
            e.emit_u8(static_cast<uint8_t>(0xC0U | (rc2 << 3) | rc2));
        } else {
            e.emit_u8(0x31);
            e.emit_u8(static_cast<uint8_t>(0xC0U | (rc << 3) | rc));
        }
        return;
    }
    if (len == 3) {
        // add r32, 1 : 83 C0+rc 01
        if (r8) {
            const uint8_t rc2 = reg_code[idx % 5];
            e.emit_u8(0x83);
            e.emit_u8(static_cast<uint8_t>(0xC0U | rc2));
            e.emit_u8(0x01);
        } else {
            e.emit_u8(0x83);
            e.emit_u8(static_cast<uint8_t>(0xC0U | rc));
            e.emit_u8(0x01);
        }
        return;
    }
    if (len == 4) {
        // 41 83 C0 01 (add r8d, 1) or 48 83 C0+rc 01 (add r64, 1)
        e.emit_u8(r8 ? 0x49 : 0x48);
        e.emit_u8(0x83);
        e.emit_u8(static_cast<uint8_t>(0xC0U | rc));
        e.emit_u8(0x01);
        return;
    }
    if (len == 5) {
        // mov r32, imm32 (B8+rc imm32), using slot % 5 to stay 5B
        const uint8_t rc2 = reg_code[idx % 5];
        e.emit_u8(static_cast<uint8_t>(0xB8U + rc2));
        e.emit_u32(1U);
        return;
    }
    if (len == 6) {
        // 81 C0+rc imm32 (slot % 5)
        const uint8_t rc2 = reg_code[idx % 5];
        e.emit_u8(0x81);
        e.emit_u8(static_cast<uint8_t>(0xC0U | rc2));
        e.emit_u32(1U);
        return;
    }
    if (len == 7) {
        // 48/49 81 C0+rc imm32
        e.emit_u8(r8 ? 0x49 : 0x48);
        e.emit_u8(0x81);
        e.emit_u8(static_cast<uint8_t>(0xC0U | rc));
        e.emit_u32(1U);
        return;
    }
    if (len >= 10 && len <= 15) {
        // (len - 10)x 0x2E prefix + REX.W (0x48/0x49) + mov r64, imm64
        for (size_t p = 0; p < len - 10; ++p) {
            e.emit_u8(0x2E);
        }
        e.emit_u8(r8 ? 0x49 : 0x48);
        e.emit_u8(static_cast<uint8_t>(0xB8U + rc));
        e.emit_u32(1U);
        e.emit_u32(0U);
        return;
    }
    // len == 8 or 9: (len - 7)x 0x2E + 48 81 C0+rc imm32
    for (size_t p = 0; p < len - 7; ++p) {
        e.emit_u8(0x2E);
    }
    e.emit_u8(r8 ? 0x49 : 0x48);
    e.emit_u8(0x81);
    e.emit_u8(static_cast<uint8_t>(0xC0U | rc));
    e.emit_u32(1U);
}

// Emit loop header (ABI arg0 = rdi -> r11) + backward dec r11 / jnz loop_top +
// return rax. Note: uses r11 as loop counter so rax/rcx/rdx/rsi/rdi/r8 remain free.
struct LoopScaffold {
    size_t body_start = 0;
    size_t fn_entry = 0;
};

LoopScaffold emit_loop_prologue(CodeEmitter& e) {
    e.align_to(64);
    const size_t entry = e.offset();
    // mov r11, rdi : 49 89 FB
    e.emit_u8(0x49);
    e.emit_u8(0x89);
    e.emit_u8(0xFB);
    // xor eax, eax : 31 C0
    e.emit_u8(0x31);
    e.emit_u8(0xC0);
    e.align_to(64);
    return {e.offset(), entry};
}

void emit_loop_epilogue(CodeEmitter& e, size_t loop_top_off) {
    // dec r11 : 49 FF CB
    e.emit_u8(0x49);
    e.emit_u8(0xFF);
    e.emit_u8(0xCB);
    // jnz rel32 : 0F 85 rel32
    e.emit_u8(0x0F);
    e.emit_u8(0x85);
    const size_t disp_pos = e.offset();
    e.emit_i32(0);
    e.patch_rel32(disp_pos, loop_top_off);
    e.emit_ret();
}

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

// ============================================================================
// Probe 1: Level-1 Instruction Cache (L1I)
// ============================================================================
void run_l1i_probe(int core_id) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const std::vector<int> cids =
        is_atom ? std::vector<int>{100, 261, 234, 269}
                : std::vector<int>{100, 249, 233, 251};

    std::cout << "\n=== PROBE 1: L1 Instruction Cache (L1I) [core=" << core_id
              << "] ===\n";

    // 1A: Total capacity via 64B-strided JMP chain
    std::cout << "-- 1A. L1I Capacity Sweep (64B stride) --\n";
    for (int n : {128, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1536, 2048}) {
        CodeBuffer buf(static_cast<size_t>(n + 4) * 64ULL);
        CodeEmitter e(buf);
        const auto sc = emit_loop_prologue(e);
        size_t first_jmp = e.emit_jmp_rel32_placeholder();
        size_t prev_jmp = first_jmp;
        for (int i = 0; i < n; ++i) {
            e.align_to(64);
            e.patch_rel32(prev_jmp, e.offset());
            if (i + 1 < n) {
                prev_jmp = e.emit_jmp_rel32_placeholder();
            }
        }
        emit_loop_epilogue(e, sc.body_start);
        buf.finalize_rx();
        auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
        const uint64_t iters = std::max<uint64_t>(500, 400000ULL / n);
        const auto res = measure_fn(core_id, fn, iters, cids);
        const double total_lines = static_cast<double>(iters) * n;
        std::cout << "  L1I_cap N=" << std::setw(4) << n << " (" << std::setw(4)
                  << (n * 64 / 1024) << " KiB): Cyc/line=" << std::fixed
                  << std::setprecision(3) << (res.cycles / total_lines)
                  << " | ctr1/line=" << (res.ctrs[1] / total_lines)
                  << " ctr2/line=" << (res.ctrs[2] / total_lines)
                  << " ctr3/line=" << (res.ctrs[3] / total_lines) << "\n";
    }

    // 1B: Set & Associativity sweep (strides 4 KiB, 8 KiB, 16 KiB)
    std::cout << "-- 1B. L1I Associativity Sweep (4 KiB / 8 KiB / 16 KiB strides) --\n";
    for (size_t stride : {4096ULL, 8192ULL, 16384ULL}) {
        std::cout << "  Stride=" << (stride / 1024) << " KiB:\n";
        for (int n = 2; n <= 20; ++n) {
            CodeBuffer buf(static_cast<size_t>(n + 3) * stride);
            CodeEmitter e(buf);
            const auto sc = emit_loop_prologue(e);
            size_t prev_jmp = e.emit_jmp_rel32_placeholder();
            for (int i = 0; i < n; ++i) {
                e.align_to(stride);
                e.patch_rel32(prev_jmp, e.offset());
                if (i + 1 < n) {
                    prev_jmp = e.emit_jmp_rel32_placeholder();
                }
            }
            emit_loop_epilogue(e, sc.body_start);
            buf.finalize_rx();
            auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
            const uint64_t iters = 10000ULL;
            const auto res = measure_fn(core_id, fn, iters, cids);
            const double total_lines = static_cast<double>(iters) * n;
            std::cout << "    N=" << std::setw(2) << n
                      << " Cyc/line=" << std::fixed << std::setprecision(3)
                      << (res.cycles / total_lines)
                      << " | miss_metric=" << (res.ctrs[is_atom ? 2 : 1] / total_lines)
                      << " stall=" << (res.ctrs[is_atom ? 3 : 2] / total_lines)
                      << "\n";
        }
    }

    // 1C: L1I Index bit probe (fixed N=18 blocks @ stride 2^b, b=6..18)
    std::cout << "-- 1C. L1I Index Bits Sweep (N=18 @ stride 2^b) --\n";
    for (int b = 6; b <= 18; ++b) {
        const size_t stride = 1ULL << b;
        const int n = 18;
        CodeBuffer buf(static_cast<size_t>(n + 4) * stride);
        CodeEmitter e(buf);
        const auto sc = emit_loop_prologue(e);
        size_t prev_jmp = e.emit_jmp_rel32_placeholder();
        for (int i = 0; i < n; ++i) {
            align_virtual(e, stride);
            e.patch_rel32(prev_jmp, e.offset());
            if (i + 1 < n) {
                prev_jmp = e.emit_jmp_rel32_placeholder();
            }
        }
        emit_loop_epilogue(e, sc.body_start);
        buf.finalize_rx();
        auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
        const uint64_t iters = 8000ULL;
        const auto res = measure_fn(core_id, fn, iters, cids);
        const double total_lines = static_cast<double>(iters) * n;
        std::cout << "  b=" << std::setw(2) << b << " (stride=" << std::setw(6)
                  << stride << " B): Cyc/line=" << std::fixed
                  << std::setprecision(3) << (res.cycles / total_lines)
                  << " miss_metric="
                  << (res.ctrs[is_atom ? 2 : 1] / total_lines) << "\n";
    }
}

// ============================================================================
// Probe 2: Instruction TLB (iTLB) & STLB
// ============================================================================
void run_itlb_probe(int core_id) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const std::vector<int> cids =
        is_atom ? std::vector<int>{100, 262, 263, 270}
                : std::vector<int>{100, 247, 248, 233};

    std::cout << "\n=== PROBE 2: Instruction TLB (iTLB & STLB) [core=" << core_id
              << "] ===\n";

    // 2A: Total L1 iTLB & L2 STLB capacity (jittered 64B offsets across L1I sets)
    std::cout << "-- 2A. iTLB / STLB Capacity Sweep (4 KiB pages, rotated L1I sets) --\n";
    for (int n : {16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 192, 224, 256,
                  320, 384, 512, 768, 1024, 1536, 2048, 3072, 4096}) {
        CodeBuffer buf(static_cast<size_t>(n + 4) * 4096ULL);
        (void)madvise(buf.data(), buf.capacity(), MADV_NOHUGEPAGE);
        CodeEmitter e(buf);
        const auto sc = emit_loop_prologue(e);
        size_t prev_jmp = e.emit_jmp_rel32_placeholder();
        for (int i = 0; i < n; ++i) {
            e.align_to(4096);
            // Spread cache lines uniformly across 64 sets (bits [11:6]) so L1I does not conflict
            const size_t set_off = static_cast<size_t>(i & 63) * 64ULL;
            if (set_off > 0) {
                e.emit_nops(set_off);
            }
            e.patch_rel32(prev_jmp, e.offset());
            if (i + 1 < n) {
                prev_jmp = e.emit_jmp_rel32_placeholder();
            }
        }
        emit_loop_epilogue(e, sc.body_start);
        buf.finalize_rx();
        auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
        const uint64_t iters = std::max<uint64_t>(200, 200000ULL / n);
        const auto res = measure_fn(core_id, fn, iters, cids);
        const double total_pg = static_cast<double>(iters) * n;
        std::cout << "  iTLB_cap N=" << std::setw(4) << n
                  << " pg: Cyc/pg=" << std::fixed << std::setprecision(3)
                  << (res.cycles / total_pg)
                  << " | stlbHit/pg=" << (res.ctrs[1] / total_pg)
                  << " walk/pg=" << (res.ctrs[2] / total_pg)
                  << " stall/pg=" << (res.ctrs[3] / total_pg) << "\n";
    }

    // 2B: L1 iTLB Associativity sweep (strides 64 KiB, 128 KiB, 256 KiB, 512 KiB)
    std::cout << "-- 2B. L1 iTLB Associativity Sweep --\n";
    for (size_t stride : {65536ULL, 131072ULL, 262144ULL, 524288ULL}) {
        std::cout << "  Stride=" << (stride / 4096) << " pages ("
                  << (stride / 1024) << " KiB):\n";
        for (int n = 2; n <= 18; ++n) {
            CodeBuffer buf(static_cast<size_t>(n + 3) * stride);
            (void)madvise(buf.data(), buf.capacity(), MADV_NOHUGEPAGE);
            CodeEmitter e(buf);
            const auto sc = emit_loop_prologue(e);
            size_t prev_jmp = e.emit_jmp_rel32_placeholder();
            for (int i = 0; i < n; ++i) {
                align_virtual(e, stride);
                const size_t set_off = static_cast<size_t>(i & 63) * 64ULL;
                if (set_off > 0) {
                    e.emit_nops(set_off);
                }
                e.patch_rel32(prev_jmp, e.offset());
                if (i + 1 < n) {
                    prev_jmp = e.emit_jmp_rel32_placeholder();
                }
            }
            emit_loop_epilogue(e, sc.body_start);
            buf.finalize_rx();
            auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
            const uint64_t iters = 6000ULL;
            const auto res = measure_fn(core_id, fn, iters, cids);
            const double total_pg = static_cast<double>(iters) * n;
            std::cout << "    N=" << std::setw(2) << n
                      << " Cyc/pg=" << std::fixed << std::setprecision(3)
                      << (res.cycles / total_pg)
                      << " | stlbHit/pg=" << (res.ctrs[1] / total_pg)
                      << " walk/pg=" << (res.ctrs[2] / total_pg) << "\n";
        }
    }
}

// ============================================================================
// Probe 3: Decoded Stream Buffer (DSB / uop Cache)
// ============================================================================
void run_dsb_probe(int core_id) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const std::vector<int> cids =
        is_atom ? std::vector<int>{100, 264, 271, 265}
                : std::vector<int>{100, 232, 241, 243};

    std::cout << "\n=== PROBE 3: DSB (uop Cache) [core=" << core_id << "] ===\n";

    // 3A: Footprint capacity (contiguous 4B independent ALU ops)
    std::cout << "-- 3A. DSB Total Footprint Sweep (4B independent ALU ops) --\n";
    for (int n : {128, 256, 512, 768, 1024, 1536, 2048, 2560, 3072, 3584, 4096,
                  4608, 5120, 6144, 7168, 8192}) {
        CodeBuffer buf(static_cast<size_t>(n) * 4ULL + 4096ULL);
        CodeEmitter e(buf);
        const auto sc = emit_loop_prologue(e);
        for (int i = 0; i < n; ++i) {
            emit_alu_of_len(e, 4, static_cast<size_t>(i));
        }
        emit_loop_epilogue(e, sc.body_start);
        buf.finalize_rx();
        auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
        const uint64_t iters = std::max<uint64_t>(500, 600000ULL / n);
        const auto res = measure_fn(core_id, fn, iters, cids);
        const double total_inst = std::max(1.0, res.insts);
        std::cout << "  DSB_cap N=" << std::setw(4) << n
                  << " uops (" << std::setw(5) << (n * 4)
                  << " B): IPC=" << std::fixed << std::setprecision(3)
                  << (total_inst / res.cycles)
                  << " | c1/inst=" << (res.ctrs[1] / total_inst)
                  << " c2/inst=" << (res.ctrs[2] / total_inst)
                  << " c3/inst=" << (res.ctrs[3] / total_inst) << "\n";
    }

    if (is_atom) {
        std::cout << "  (Skymont has no DSB; skipping DSB set/way/window probes.)\n";
        return;
    }

    // 3B: DSB set/way associativity sweep on Lion Cove (strides 1K, 2K, 4K, 8K, 16K)
    std::cout << "-- 3B. DSB Associativity Sweep (5x 4B ALU + JMP per block) --\n";
    for (size_t stride : {1024ULL, 2048ULL, 4096ULL, 8192ULL, 16384ULL}) {
        std::cout << "  Stride=" << stride << " B:\n";
        for (int n = 2; n <= 16; ++n) {
            CodeBuffer buf(static_cast<size_t>(n + 2) * stride);
            CodeEmitter e(buf);
            const auto sc = emit_loop_prologue(e);
            size_t prev_jmp = e.emit_jmp_rel32_placeholder();
            for (int i = 0; i < n; ++i) {
                e.align_to(stride);
                e.patch_rel32(prev_jmp, e.offset());
                for (int k = 0; k < 5; ++k) {
                    emit_alu_of_len(e, 4, static_cast<size_t>(k));
                }
                if (i + 1 < n) {
                    prev_jmp = e.emit_jmp_rel32_placeholder();
                }
            }
            emit_loop_epilogue(e, sc.body_start);
            buf.finalize_rx();
            auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
            const uint64_t iters = 8000ULL;
            const auto res = measure_fn(core_id, fn, iters, cids);
            const double tot_uop = std::max(1.0, res.ctrs[1] + res.ctrs[2]);
            std::cout << "    N=" << std::setw(2) << n
                      << " dsb_frac=" << std::fixed << std::setprecision(3)
                      << (res.ctrs[1] / tot_uop)
                      << " mite_frac=" << (res.ctrs[2] / tot_uop)
                      << " swPen/iter=" << (res.ctrs[3] / iters) << "\n";
        }
    }

    // 3C: Single-window density test: Kx 1B NOPs inside one 64B (or 32B) window
    std::cout << "-- 3C. Single-Window (64B) DSB uop Capacity (Kx 1B NOPs + 5B JMP) --\n";
    for (int k : {4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 40, 48, 56}) {
        // Place 64 replicated 64B blocks in a tight loop to isolate per-window behavior cleanly
        const int n_blk = 64;
        CodeBuffer buf(static_cast<size_t>(n_blk + 4) * 64ULL);
        CodeEmitter e(buf);
        const auto sc = emit_loop_prologue(e);
        size_t prev_jmp = e.emit_jmp_rel32_placeholder();
        for (int b = 0; b < n_blk; ++b) {
            e.align_to(64);
            e.patch_rel32(prev_jmp, e.offset());
            for (int j = 0; j < k; ++j) {
                e.emit_u8(0x90);
            }
            if (b + 1 < n_blk) {
                prev_jmp = e.emit_jmp_rel32_placeholder();
            }
        }
        emit_loop_epilogue(e, sc.body_start);
        buf.finalize_rx();
        auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
        const uint64_t iters = 4000ULL;
        const auto res = measure_fn(core_id, fn, iters, cids);
        const double tot_uop = std::max(1.0, res.ctrs[1] + res.ctrs[2]);
        std::cout << "  K=" << std::setw(2) << k
                  << " NOPs/64B: dsb_frac=" << std::fixed << std::setprecision(3)
                  << (res.ctrs[1] / tot_uop)
                  << " mite_frac=" << (res.ctrs[2] / tot_uop)
                  << " IPC=" << (res.insts / res.cycles) << "\n";
    }
}

// ============================================================================
// Probe 4: Decode / Fetch Bandwidth & Skymont 3x3 Clustering
// ============================================================================
void run_decode_probe(int core_id) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const std::vector<int> cids =
        is_atom ? std::vector<int>{100, 264, 271, 272}
                : std::vector<int>{100, 232, 241, 246};

    std::cout << "\n=== PROBE 4: Decode & Fetch Width / Clustering [core="
              << core_id << "] ===\n";

    // 4A: DSB-resident (N=256) vs MITE-resident (L1I fit, DSB overflow on P-core via K=20 NOPs/64B or large N=24576 B)
    std::cout << "-- 4A. Straight-line Instruction Length Sweep (MITE-forced via 12 KiB blocks @ <= 48 KiB L1I) --\n";
    for (int len : {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15}) {
        // Choose instruction count so code spans ~24 KiB (fits 64 KiB L1I, overflows P-core DSB!)
        const int n = std::max(1536, 24576 / len);
        CodeBuffer buf(static_cast<size_t>(n) * static_cast<size_t>(len) + 4096ULL);
        CodeEmitter e(buf);
        const auto sc = emit_loop_prologue(e);
        for (int i = 0; i < n; ++i) {
            emit_alu_of_len(e, static_cast<size_t>(len), static_cast<size_t>(i));
        }
        emit_loop_epilogue(e, sc.body_start);
        buf.finalize_rx();
        auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
        const uint64_t iters = std::max<uint64_t>(200, 300000ULL / n);
        const auto res = measure_fn(core_id, fn, iters, cids);
        const double ipc = res.insts / res.cycles;
        const double bytes_per_cyc = ipc * static_cast<double>(len);
        std::cout << "  MITE len=" << std::setw(2) << len
                  << " B (N=" << std::setw(5) << n
                  << "): IPC=" << std::fixed << std::setprecision(3) << ipc
                  << " B/cyc=" << std::setw(6) << bytes_per_cyc
                  << " | uops/cyc=" << ((is_atom ? res.ctrs[1] : res.ctrs[3]) / res.cycles)
                  << " dsb_uop/inst=" << (res.ctrs[1] / res.insts) << "\n";
    }

    // 4B: Small DSB-resident loop length sweep (N=256 ops)
    std::cout << "-- 4B. Small Tight Loop Length Sweep (N=256 ops) --\n";
    for (int len : {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15}) {
        const int n = 256;
        CodeBuffer buf(static_cast<size_t>(n) * static_cast<size_t>(len) + 4096ULL);
        CodeEmitter e(buf);
        const auto sc = emit_loop_prologue(e);
        for (int i = 0; i < n; ++i) {
            emit_alu_of_len(e, static_cast<size_t>(len), static_cast<size_t>(i));
        }
        emit_loop_epilogue(e, sc.body_start);
        buf.finalize_rx();
        auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
        const uint64_t iters = 4000ULL;
        const auto res = measure_fn(core_id, fn, iters, cids);
        std::cout << "  TIGHT len=" << std::setw(2) << len
                  << " B: IPC=" << std::fixed << std::setprecision(3)
                  << (res.insts / res.cycles)
                  << " | uops/cyc=" << ((is_atom ? res.ctrs[1] : res.ctrs[3]) / res.cycles)
                  << " c1/inst=" << (res.ctrs[1] / res.insts)
                  << " c2/inst=" << (res.ctrs[2] / res.insts) << "\n";
    }

    // 4C: Taken basic-block clustering test (512 blocks of k ALU+JMP, MITE-forced)
    std::cout << "-- 4C. Clustered Taken Basic-Block Throughput (512 blocks of k ops + JMP) --\n";
    for (int k = 0; k <= 12; ++k) {
        const int n_blk = 512;
        // Stride 64B ensures blocks fit in 64 KiB L1I (32 KiB total) while overflowing P-core DSB (512 lines < 512 sets*ways? Wait: 512*64B=32KiB; use 1024 blocks @ 32B = 32 KiB if needed)
        const int blks = 1024;
        CodeBuffer buf(static_cast<size_t>(blks + 4) * 32ULL);
        CodeEmitter e(buf);
        const auto sc = emit_loop_prologue(e);
        size_t prev_jmp = e.emit_jmp_rel32_placeholder();
        for (int b = 0; b < blks; ++b) {
            e.align_to(32);
            e.patch_rel32(prev_jmp, e.offset());
            for (int j = 0; j < k; ++j) {
                emit_alu_of_len(e, 2, static_cast<size_t>(j));
            }
            if (b + 1 < blks) {
                prev_jmp = e.emit_jmp_rel32_placeholder();
            }
        }
        emit_loop_epilogue(e, sc.body_start);
        buf.finalize_rx();
        auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
        const uint64_t iters = 400ULL;
        const auto res = measure_fn(core_id, fn, iters, cids);
        const double tot_blk = static_cast<double>(iters) * blks;
        (void)n_blk;
        std::cout << "  blk_ops=" << std::setw(2) << (k + 1)
                  << " (k=" << std::setw(2) << k << "+jmp): Cyc/blk=" << std::fixed
                  << std::setprecision(3) << (res.cycles / tot_blk)
                  << " | IPC=" << (res.insts / res.cycles)
                  << " | feDecode=" << (res.ctrs[2] / tot_blk) << "\n";
    }
}

// ============================================================================
// Probe 5: LCP & DSB2MITE Switch Penalty
// ============================================================================
void run_lcp_probe(int core_id) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const std::vector<int> cids =
        is_atom ? std::vector<int>{100, 267, 272, 264}
                : std::vector<int>{100, 244, 243, 241};

    std::cout << "\n=== PROBE 5: LCP & DSB2MITE Switch Penalties [core="
              << core_id << "] ===\n";

    // 5A: LCP stall in MITE-forced 32 KiB loop
    std::cout << "-- 5A. LCP Penalty in 32 KiB MITE Loop --\n";
    for (int stride_ops : {0, 8, 4, 2, 1}) {
        const int total_ops = 4096;
        CodeBuffer buf(static_cast<size_t>(total_ops) * 8ULL + 4096ULL);
        CodeEmitter e(buf);
        const auto sc = emit_loop_prologue(e);
        int lcp_cnt = 0;
        for (int i = 0; i < total_ops; ++i) {
            if (stride_ops > 0 && (i % stride_ops) == 0) {
                // 66 81 C1 01 00 : add cx, 1 (5B LCP instruction)
                e.emit_u8(0x66);
                e.emit_u8(0x81);
                e.emit_u8(0xC1);
                e.emit_u8(0x01);
                e.emit_u8(0x00);
                ++lcp_cnt;
            } else {
                // 48 81 C0 01 00 00 00 -> use 5B mov eax, 1 for matched size
                emit_alu_of_len(e, 5, static_cast<size_t>(i));
            }
        }
        emit_loop_epilogue(e, sc.body_start);
        buf.finalize_rx();
        auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
        const uint64_t iters = 400ULL;
        const auto res = measure_fn(core_id, fn, iters, cids);
        std::cout << "  LCP_every=" << stride_ops
                  << " (lcp_in_body=" << std::setw(4) << lcp_cnt
                  << "): Cyc/iter=" << std::fixed << std::setprecision(1)
                  << (res.cycles / iters)
                  << " | Cyc/inst=" << std::setprecision(3) << (res.cycles / res.insts)
                  << " lcp_ctr/iter=" << (res.ctrs[1] / iters)
                  << " fePredec=" << (res.ctrs[2] / iters) << "\n";
    }

    // 5B: LCP inside small DSB-resident loop (128 ops)
    std::cout << "-- 5B. LCP inside Tight Loop (128 ops, DSB-hit on P-core) --\n";
    for (int stride_ops : {0, 4, 1}) {
        const int total_ops = 128;
        CodeBuffer buf(4096ULL);
        CodeEmitter e(buf);
        const auto sc = emit_loop_prologue(e);
        for (int i = 0; i < total_ops; ++i) {
            if (stride_ops > 0 && (i % stride_ops) == 0) {
                e.emit_u8(0x66);
                e.emit_u8(0x81);
                e.emit_u8(0xC1);
                e.emit_u8(0x01);
                e.emit_u8(0x00);
            } else {
                emit_alu_of_len(e, 5, static_cast<size_t>(i));
            }
        }
        emit_loop_epilogue(e, sc.body_start);
        buf.finalize_rx();
        auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
        const uint64_t iters = 8000ULL;
        const auto res = measure_fn(core_id, fn, iters, cids);
        std::cout << "  Tight_LCP_every=" << stride_ops
                  << ": Cyc/iter=" << std::fixed << std::setprecision(2)
                  << (res.cycles / iters)
                  << " lcp_ctr/iter=" << (res.ctrs[1] / iters) << "\n";
    }

    if (!is_atom) {
        // 5C: DSB -> MITE switch penalty on Lion Cove
        std::cout << "-- 5C. DSB <-> MITE Switch Penalty (Lion Cove) --\n";
        for (int mode : {0, 1}) {
            // mode=0: pure DSB (256 4B ops); mode=1: 8x(DSB 32 ops -> DSB-bust 56x1B NOPs -> DSB 32 ops...)
            const int segs = 8;
            CodeBuffer buf(16384ULL);
            CodeEmitter e(buf);
            const auto sc = emit_loop_prologue(e);
            for (int s = 0; s < segs; ++s) {
                e.align_to(64);
                for (int i = 0; i < 16; ++i) {
                    emit_alu_of_len(e, 4, static_cast<size_t>(i));
                }
                e.align_to(64);
                if (mode == 1) {
                    // Bust DSB for this 64B window with 40x 1B NOPs (overflows DSB ways per window)
                    for (int i = 0; i < 40; ++i) {
                        e.emit_u8(0x90);
                    }
                } else {
                    for (int i = 0; i < 8; ++i) {
                        emit_exact_raw_nop_len(e, 5);
                    }
                }
            }
            emit_loop_epilogue(e, sc.body_start);
            buf.finalize_rx();
            auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
            const uint64_t iters = 4000ULL;
            const auto res = measure_fn(core_id, fn, iters, cids);
            std::cout << "  mode=" << (mode == 0 ? "all_DSB   " : "alt_DSB_MITE")
                      << ": Cyc/iter=" << std::fixed << std::setprecision(2)
                      << (res.cycles / iters)
                      << " dsb2mitePen/iter=" << (res.ctrs[2] / iters)
                      << " miteUops/iter=" << (res.ctrs[3] / iters) << "\n";
        }
    }
}

// ============================================================================
// Probe 6: Loop Stream Detector (LSD) & IDQ
// ============================================================================
void run_lsd_probe(int core_id) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const std::vector<int> cids =
        is_atom ? std::vector<int>{100, 266, 265, 271}
                : std::vector<int>{100, 245, 232, 241};

    std::cout << "\n=== PROBE 6: Loop Stream Detector (LSD) & IDQ [core="
              << core_id << "] ===\n";
    for (int n : {4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 72, 80, 96, 112, 128,
                  144, 160, 192, 224, 256}) {
        CodeBuffer buf(static_cast<size_t>(n) * 4ULL + 4096ULL);
        CodeEmitter e(buf);
        const auto sc = emit_loop_prologue(e);
        for (int i = 0; i < n; ++i) {
            emit_alu_of_len(e, 4, static_cast<size_t>(i));
        }
        emit_loop_epilogue(e, sc.body_start);
        buf.finalize_rx();
        auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
        const uint64_t iters = 10000ULL;
        const auto res = measure_fn(core_id, fn, iters, cids);
        std::cout << "  LSD N=" << std::setw(3) << n
                  << ": IPC=" << std::fixed << std::setprecision(3)
                  << (res.insts / res.cycles)
                  << " | lsd/inst=" << (res.ctrs[1] / res.insts)
                  << " c2/inst=" << (res.ctrs[2] / res.insts)
                  << " c3/inst=" << (res.ctrs[3] / res.insts) << "\n";
    }
}

// ============================================================================
// Probe 7: Macro-Fusion & Micro-Fusion
// ============================================================================
void run_fusion_probe(int core_id) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const std::vector<int> cids =
        is_atom ? std::vector<int>{100, 264, 265, 271}
                : std::vector<int>{100, 246, 232, 241};

    std::cout << "\n=== PROBE 7: Macro-Fusion & Micro-Fusion [core=" << core_id
              << "] ===\n";

    enum class PairKind { kCmpJne, kTestJne, kAddJne, kSubJne, kIncJne, kAndJne,
                          kCmpJbe, kAddMem, kAddMemSplit };
    struct Case {
        const char* name;
        PairKind kind;
    };
    const std::vector<Case> cases = {
        {"cmp+jne(nt) ", PairKind::kCmpJne},
        {"test+jne(nt)", PairKind::kTestJne},
        {"add+jne(nt) ", PairKind::kAddJne},
        {"sub+jne(nt) ", PairKind::kSubJne},
        {"inc+jne(nt) ", PairKind::kIncJne},
        {"and+jne(nt) ", PairKind::kAndJne},
        {"cmp+jbe(nt) ", PairKind::kCmpJbe},
        {"add_reg_mem ", PairKind::kAddMem},
        {"mov+add     ", PairKind::kAddMemSplit},
    };

    alignas(64) uint64_t mem_var = 0;

    for (const auto& cs : cases) {
        const int n_pairs = 64;
        CodeBuffer buf(8192ULL);
        CodeEmitter e2(buf);
        e2.align_to(64);
        const size_t fn_entry = e2.offset();
        // mov r11, rdi : 49 89 FB
        e2.emit_u8(0x49);
        e2.emit_u8(0x89);
        e2.emit_u8(0xFB);
        // mov rsi, &mem_var : 48 BE imm64
        const uintptr_t mv = reinterpret_cast<uintptr_t>(&mem_var);
        e2.emit_u8(0x48);
        e2.emit_u8(0xBE);
        e2.emit_u32(static_cast<uint32_t>(mv & 0xFFFFFFFFULL));
        e2.emit_u32(static_cast<uint32_t>(mv >> 32));
        // mov eax, 1 : B8 01 00 00 00 (zero=0 -> jne/jbe are not taken as needed)
        e2.emit_u8(0xB8);
        e2.emit_u32(1U);
        // xor r10d, r10d : 45 31 D2 (zero=1 -> ZF=1 so jne is ALWAYS NOT TAKEN)
        e2.emit_u8(0x45);
        e2.emit_u8(0x31);
        e2.emit_u8(0xD2);
        e2.align_to(64);
        const size_t loop_top = e2.offset();

        for (int i = 0; i < n_pairs; ++i) {
            if (cs.kind == PairKind::kCmpJne) {
                // cmp r10d, 0 (41 83 FA 00) -> ZF=1 -> jne +0 (75 00) is NOT TAKEN
                e2.emit_u8(0x41);
                e2.emit_u8(0x83);
                e2.emit_u8(0xFA);
                e2.emit_u8(0x00);
                e2.emit_u8(0x75);
                e2.emit_u8(0x00);
            } else if (cs.kind == PairKind::kTestJne) {
                // test r10d, 1 (41 F7 C2 01 00 00 00) -> ZF=1 -> jne +0 (75 00)
                e2.emit_u8(0x41);
                e2.emit_u8(0xF7);
                e2.emit_u8(0xC2);
                e2.emit_u32(1U);
                e2.emit_u8(0x75);
                e2.emit_u8(0x00);
            } else if (cs.kind == PairKind::kAddJne) {
                // add ecx, 0 (83 C1 00) wait set rcx=0 in prologue? Better: add edx, eax vs add r10d, 0 (41 83 C2 00 -> ZF=1)
                e2.emit_u8(0x41);
                e2.emit_u8(0x83);
                e2.emit_u8(0xC2);
                e2.emit_u8(0x00);
                e2.emit_u8(0x75);
                e2.emit_u8(0x00);
            } else if (cs.kind == PairKind::kSubJne) {
                e2.emit_u8(0x41);
                e2.emit_u8(0x83);
                e2.emit_u8(0xEA);
                e2.emit_u8(0x00);
                e2.emit_u8(0x75);
                e2.emit_u8(0x00);
            } else if (cs.kind == PairKind::kIncJne) {
                // inc r8d (41 FF C0) -> r8d!=0 unless wrapping; use je +0 (74 00) so NOT TAKEN!
                e2.emit_u8(0x41);
                e2.emit_u8(0xFF);
                e2.emit_u8(0xC0);
                e2.emit_u8(0x74);
                e2.emit_u8(0x00);
            } else if (cs.kind == PairKind::kAndJne) {
                // and r10d, 0 (41 83 E2 00 -> ZF=1) + jne +0 (75 00)
                e2.emit_u8(0x41);
                e2.emit_u8(0x83);
                e2.emit_u8(0xE2);
                e2.emit_u8(0x00);
                e2.emit_u8(0x75);
                e2.emit_u8(0x00);
            } else if (cs.kind == PairKind::kCmpJbe) {
                // cmp eax, 0 (83 F8 00 -> eax=1 > 0, CF=0 ZF=0) + jbe +0 (76 00)
                e2.emit_u8(0x83);
                e2.emit_u8(0xF8);
                e2.emit_u8(0x00);
                e2.emit_u8(0x76);
                e2.emit_u8(0x00);
            } else if (cs.kind == PairKind::kAddMem) {
                // add ecx, [rsi] : 03 0E (micro-fused ld+alu = 1 issued uop, 2 executed uops)
                e2.emit_u8(0x03);
                e2.emit_u8(0x0E);
            } else if (cs.kind == PairKind::kAddMemSplit) {
                // mov edx, [rsi] (8B 16) + add ecx, edx (01 D1)
                e2.emit_u8(0x8B);
                e2.emit_u8(0x16);
                e2.emit_u8(0x01);
                e2.emit_u8(0xD1);
            }
        }
        emit_loop_epilogue(e2, loop_top);
        buf.finalize_rx();
        auto fn = reinterpret_cast<JitLoopFn>(e2.ptr_at(fn_entry));
        const uint64_t iters = 10000ULL;
        const auto res = measure_fn(core_id, fn, iters, cids);
        const double uops_issued = res.ctrs[1];
        std::cout << "  " << cs.name << ": insts=" << std::setw(7)
                  << static_cast<uint64_t>(res.insts)
                  << " uopsIssued/inst=" << std::fixed << std::setprecision(3)
                  << (uops_issued / res.insts)
                  << " uops/pair=" << (uops_issued / (iters * n_pairs))
                  << " IPC=" << (res.insts / res.cycles) << "\n";
    }
}

// ============================================================================
// Probe 8: Taken-Branch Bubble / BTB Resteer & FTQ Runahead
// ============================================================================
void run_resteer_probe(int core_id) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    const std::vector<int> cids =
        is_atom ? std::vector<int>{100, 212, 231, 273}
                : std::vector<int>{100, 211, 253, 252};

    std::cout << "\n=== PROBE 8: Taken-Branch Bubbles (L0/L1/L2 BTB) & BACLEAR [core="
              << core_id << "] ===\n";

    // 8A: Taken JMP chains fitting L0 BTB -> L1 BTB -> L2 BTB
    std::cout << "-- 8A. Taken-JMP Throughput (stride 16B & 64B) --\n";
    for (size_t stride : {16ULL, 64ULL}) {
        std::cout << "  Stride=" << stride << " B:\n";
        for (int n : {8, 16, 32, 64, 128, 256, 512, 1024, 1536, 2048, 3072,
                      4096, 6144}) {
            CodeBuffer buf(static_cast<size_t>(n + 4) * stride);
            CodeEmitter e(buf);
            const auto sc = emit_loop_prologue(e);
            size_t prev_jmp = e.emit_jmp_rel32_placeholder();
            for (int i = 0; i < n; ++i) {
                e.align_to(stride);
                e.patch_rel32(prev_jmp, e.offset());
                if (i + 1 < n) {
                    prev_jmp = e.emit_jmp_rel32_placeholder();
                }
            }
            emit_loop_epilogue(e, sc.body_start);
            buf.finalize_rx();
            auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
            const uint64_t iters = std::max<uint64_t>(400, 300000ULL / n);
            const auto res = measure_fn(core_id, fn, iters, cids);
            const double tot_br = static_cast<double>(iters) * n;
            std::cout << "    N=" << std::setw(4) << n
                      << " Cyc/taken=" << std::fixed << std::setprecision(3)
                      << (res.cycles / tot_br)
                      << " | ba/br=" << (res.ctrs[1] / tot_br)
                      << " bt_lat/br=" << (res.ctrs[2] / tot_br)
                      << " fe_bub/br=" << (res.ctrs[3] / tot_br) << "\n";
        }
    }

    // 8B: BACLEAR penalty (Skymont N=20 @ 64 KiB stride; Lion Cove N=28 @ 8 KiB stride)
    std::cout << "-- 8B. BTB Eviction (BACLEAR) Penalty --\n";
    for (int n : {16, 20, 26, 30}) {
        const size_t stride = 65536ULL;
        CodeBuffer buf(static_cast<size_t>(n + 2) * stride);
        CodeEmitter e(buf);
        const auto sc = emit_loop_prologue(e);
        size_t prev_jmp = e.emit_jmp_rel32_placeholder();
        for (int i = 0; i < n; ++i) {
            e.align_to(stride);
            e.patch_rel32(prev_jmp, e.offset());
            if (i + 1 < n) {
                prev_jmp = e.emit_jmp_rel32_placeholder();
            }
        }
        emit_loop_epilogue(e, sc.body_start);
        buf.finalize_rx();
        auto fn = reinterpret_cast<JitLoopFn>(e.ptr_at(sc.fn_entry));
        const uint64_t iters = 5000ULL;
        const auto res = measure_fn(core_id, fn, iters, cids);
        const double tot_br = static_cast<double>(iters) * n;
        std::cout << "  BTB_thrash N=" << std::setw(2) << n
                  << " @64KiB: Cyc/br=" << std::fixed << std::setprecision(3)
                  << (res.cycles / tot_br)
                  << " ba/br=" << (res.ctrs[1] / tot_br)
                  << " lat/br=" << (res.ctrs[2] / tot_br)
                  << " stall/br=" << (res.ctrs[3] / tot_br) << "\n";
    }
}

void print_usage(const char* argv0) {
    std::cout
        << "Usage: " << argv0
        << " --core <4|8> [--probe "
           "all|l1i|itlb|dsb|decode|lcp|lsd|fusion|resteer]\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        int core_id = 4;
        std::string probe = "all";
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--core" && i + 1 < argc) {
                core_id = std::stoi(argv[++i]);
            } else if (a == "--probe" && i + 1 < argc) {
                probe = argv[++i];
            } else if (a == "--help" || a == "-h") {
                print_usage(argv[0]);
                return 0;
            } else {
                throw std::invalid_argument("Unknown argument: " + a);
            }
        }

        arrow_lake::pin_to_core(core_id);
        arrow_lake::warmup_cpu(150000);

        std::cout << "Arrow Lake Frontend Hardware Probe [core=" << core_id
                  << " (" << (arrow_lake::is_atom_core(core_id) ? "skymont"
                                                                 : "lioncove")
                  << "), probe=" << probe << "]\n";

        auto want = [&](const char* name) {
            return probe == "all" || probe == name;
        };
        if (want("l1i")) run_l1i_probe(core_id);
        if (want("itlb")) run_itlb_probe(core_id);
        if (want("dsb")) run_dsb_probe(core_id);
        if (want("decode")) run_decode_probe(core_id);
        if (want("lcp")) run_lcp_probe(core_id);
        if (want("lsd")) run_lsd_probe(core_id);
        if (want("fusion")) run_fusion_probe(core_id);
        if (want("resteer")) run_resteer_probe(core_id);

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
