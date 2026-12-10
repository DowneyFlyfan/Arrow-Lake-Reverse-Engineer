#include "code_emitter.h"
#include "pmc_driver.h"

#include <linux/perf_event.h>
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

using JitFn = uint64_t (*)(uint64_t);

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

inline uint64_t xorshift64(uint64_t& state) {
    uint64_t x = state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state = x;
    return x;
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
        if (::read(fd_, &val, sizeof(val)) != static_cast<ssize_t>(sizeof(val))) {
            return 0;
        }
        return val;
    }

  private:
    int fd_ = -1;
};

struct Config {
    bool hw_mode = false;
    bool sim_mode = false;
    bool use_m5ops = false;
    int core_id = 4;
    std::string workload = "all";
    int iters = 2000;
};

volatile uint64_t g_sink = 0;

// ============================================================================
// Deterministic JIT Code Generators (Identical across HW and gem5 SE)
// ============================================================================

void emit_unrolled_taken_jcc(CodeEmitter& e, int count) {
    if (count <= 0) {
        return;
    }
    e.emit_u8(0x31);
    e.emit_u8(0xC0);  // xor eax, eax (ZF = 1)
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
    e.emit_u8(0xC0);  // test eax, eax (ZF = 0)
    for (int i = 0; i < count; ++i) {
        e.emit_u8(0x0F);
        e.emit_u8(0x84);
        e.emit_i32(10);
        e.emit_nops(10);
    }
}

inline void emit_cmp_rdi_1(CodeEmitter& e) {
    e.emit_u8(0x48);
    e.emit_u8(0x83);
    e.emit_u8(0xFF);
    e.emit_u8(0x01);  // cmp rdi, 1
}

inline size_t emit_lea_r11_rip_placeholder(CodeEmitter& e) {
    e.emit_u8(0x4C);
    e.emit_u8(0x8D);
    e.emit_u8(0x1D);
    const size_t disp_off = e.offset();
    e.emit_i32(0);
    return disp_off;
}

inline size_t emit_lea_rax_rip_placeholder(CodeEmitter& e) {
    e.emit_u8(0x48);
    e.emit_u8(0x8D);
    e.emit_u8(0x05);
    const size_t disp_off = e.offset();
    e.emit_i32(0);
    return disp_off;
}

// Encodes bit0 of rdi via 1 taken branch whose PC differs between sel=0 and sel=1
void emit_sel_branch_encoder(CodeEmitter& e) {
    emit_cmp_rdi_1(e);
    const size_t je_t1 = e.emit_je_rel32_placeholder();
    e.emit_nops(64);
    const size_t jmp_t0 = e.emit_jmp_rel32_placeholder();
    e.emit_nops(64);
    e.patch_rel32(je_t1, e.offset());
    e.emit_nops(64);
    e.patch_rel32(jmp_t0, e.offset());
    e.emit_nops(64);
}

struct BuiltKernel {
    std::unique_ptr<CodeBuffer> buf;
    JitFn fn = nullptr;
};

// Workload 1: BTB associativity conflict (N=20 taken branches @ 64 KiB stride)
// Aligns both Lion Cove PC[12:4] (24 ways -> fits) and Skymont PC[15:6] (8 ways -> thrashes)
BuiltKernel build_btb_assoc_kernel() {
    constexpr int kBranches = 20;
    constexpr size_t kStride = 65536ULL;
    auto buf = std::make_unique<CodeBuffer>(
        static_cast<size_t>(kBranches + 2) * kStride);
    CodeEmitter e(*buf);
    const size_t entry = e.offset();
    const size_t first_jmp = e.emit_jmp_rel32_placeholder();
    std::vector<size_t> patches;
    patches.reserve(kBranches);
    for (int i = 0; i < kBranches; ++i) {
        e.align_to(kStride);
        const size_t site = e.offset();
        if (i == 0) {
            e.patch_rel32(first_jmp, site);
        } else {
            e.patch_rel32(patches.back(), site);
        }
        patches.push_back(e.emit_jmp_rel32_placeholder());
    }
    e.align_to(kStride);
    e.patch_rel32(patches.back(), e.offset());
    e.emit_u8(0x48);
    e.emit_u8(0x89);
    e.emit_u8(0xF8);  // mov rax, rdi
    e.emit_ret();
    buf->finalize_rx();
    return {std::move(buf), reinterpret_cast<JitFn>(e.ptr_at(entry))};
}

// Workload 2: RSB depth D=24 nested call chain + call+0
// Overflows Lion Cove (16 entries -> BTB fallback misses) while fitting Skymont (128 entries -> 0%)
BuiltKernel build_rsb_depth_kernel() {
    constexpr int kDepth = 24;
    auto buf = std::make_unique<CodeBuffer>(32768ULL);
    CodeEmitter e(*buf);

    std::vector<size_t> fn_offs(static_cast<size_t>(kDepth), 0);
    std::vector<size_t> call_patches;
    for (int k = 0; k < kDepth; ++k) {
        e.align_to(16);
        fn_offs[static_cast<size_t>(k)] = e.offset();
        if (k + 1 < kDepth) {
            e.emit_u8(0xE8);
            call_patches.push_back(e.offset());
            e.emit_i32(0);
        } else {
            // call +0 idiom at leaf (must not corrupt RSB), then flush PHR so IBP
            // cannot rescue RSB underflow via je_b history
            e.emit_u8(0xE8);
            e.emit_i32(0);
            e.emit_u8(0x58);  // pop rax
            emit_unrolled_taken_jcc(e, 256);
            e.emit_u8(0xB8);
            e.emit_i32(1);  // mov eax, 1
        }
        e.emit_ret();
    }
    for (size_t k = 0; k < call_patches.size(); ++k) {
        e.patch_rel32(call_patches[k], fn_offs[k + 1]);
    }

    e.align_to(16);
    const size_t entry = e.offset();
    emit_cmp_rdi_1(e);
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

    buf->finalize_rx();
    return {std::move(buf), reinterpret_cast<JitFn>(e.ptr_at(entry))};
}

// Workload 3: Conditional TAGE taken-only history horizon (L=180 taken + 32 NT)
// 180 < Lion Cove 194 (~0% misp), 180 >= Skymont 168 (~50% misp on final cond branch)
BuiltKernel build_tage_hist_kernel() {
    auto buf = std::make_unique<CodeBuffer>(128ULL * 1024ULL);
    CodeEmitter e(*buf);
    const size_t entry = e.offset();
    emit_unrolled_taken_jcc(e, 220);  // clear older PHR
    emit_sel_branch_encoder(e);
    emit_unrolled_taken_jcc(e, 180);
    emit_unrolled_nottaken_jcc(e, 32);
    e.align_to(64);
    emit_cmp_rdi_1(e);
    const size_t je_probe = e.emit_je_rel32_placeholder();
    e.emit_u8(0xB8);
    e.emit_i32(0);
    e.emit_ret();
    e.emit_nops(32);
    e.patch_rel32(je_probe, e.offset());
    e.emit_u8(0xB8);
    e.emit_i32(1);
    e.emit_ret();
    buf->finalize_rx();
    return {std::move(buf), reinterpret_cast<JitFn>(e.ptr_at(entry))};
}

// Workload 4: Indirect Branch Predictor PHR horizon (L=48 taken)
// 48 < Lion Cove 194 (~0% indir misp), 48 >= Skymont 34 (~50% indir misp)
BuiltKernel build_ibp_phr_kernel() {
    auto buf = std::make_unique<CodeBuffer>(128ULL * 1024ULL);
    CodeEmitter e(*buf);
    const size_t entry = e.offset();
    // Compute targets in r10/r9 based on rdi & 1 (with different low bits T[4:0])
    const size_t lea0 = e.emit_lea_r10_rip_placeholder();
    const size_t lea1 = e.emit_lea_r9_rip_placeholder();
    emit_cmp_rdi_1(e);
    e.emit_cmove_r10_r9();
    emit_unrolled_taken_jcc(e, 220);  // clear older PHR
    // Encode rdi into PHR using two targets differing in T[4:0]
    const size_t e_lea0 = emit_lea_r11_rip_placeholder(e);
    const size_t e_lea1 = emit_lea_rax_rip_placeholder(e);
    emit_cmp_rdi_1(e);
    // cmove r11, rax (REX.WR=0x4C, 0F 44 /r, ModRM=0xD8: reg=r11, rm=rax)
    e.emit_u8(0x4C);
    e.emit_u8(0x0F);
    e.emit_u8(0x44);
    e.emit_u8(0xD8);
    e.emit_u8(0x41);
    e.emit_u8(0xFF);
    e.emit_u8(0xE3);  // jmp r11 (pushes different target low bits into IBP PHR!)

    e.align_to(32);
    e.emit_nops(3);  // shift target LSB offset
    e.patch_rel32(e_lea0, e.offset());
    const size_t ej0 = e.emit_jmp_rel32_placeholder();
    e.align_to(32);
    e.emit_nops(19);  // different T[4:0]
    e.patch_rel32(e_lea1, e.offset());
    e.patch_rel32(ej0, e.offset());

    emit_unrolled_taken_jcc(e, 48);
    e.align_to(64);
    e.emit_jmp_r10();

    e.align_to(32);
    e.emit_nops(5);
    e.patch_rel32(lea0, e.offset());
    e.emit_u8(0xB8);
    e.emit_i32(10);
    e.emit_ret();

    e.align_to(32);
    e.emit_nops(21);
    e.patch_rel32(lea1, e.offset());
    e.emit_u8(0xB8);
    e.emit_i32(20);
    e.emit_ret();

    buf->finalize_rx();
    return {std::move(buf), reinterpret_cast<JitFn>(e.ptr_at(entry))};
}

// Workload 5: Tight Loop Exit Predictor (K=48 iterations)
// 48 > Lion Cove 37 (misses exit ~2%), 48 <= Skymont 131 (~0% exit misp)
BuiltKernel build_loop_exit_kernel() {
    auto buf = std::make_unique<CodeBuffer>(4096ULL);
    CodeEmitter e(*buf);
    const size_t entry = e.offset();
    e.emit_u8(0xB8);
    e.emit_i32(48);  // mov eax, 48
    e.align_to(16);
    const size_t loop_top = e.offset();
    e.emit_nops(4);
    e.emit_u8(0xFF);
    e.emit_u8(0xC8);  // dec eax
    const size_t jnz = e.emit_jne_rel32_placeholder();
    e.patch_rel32(jnz, loop_top);
    e.emit_u8(0x48);
    e.emit_u8(0x01);
    e.emit_u8(0xF8);  // add rax, rdi
    e.emit_ret();
    buf->finalize_rx();
    return {std::move(buf), reinterpret_cast<JitFn>(e.ptr_at(entry))};
}

// Workload 6: Joint (B, T) PHR test — fixed indirect jmp r11 to T0 vs T1 (T[0]^T[3])
// correlates a downstream conditional branch je ONLY if T[4:0] enters TAGE PHR.
BuiltKernel build_phr_poly_kernel() {
    auto buf = std::make_unique<CodeBuffer>(65536ULL);
    CodeEmitter e(*buf);
    const size_t entry = e.offset();
    emit_unrolled_taken_jcc(e, 220);  // clear older PHR
    const size_t lea0 = emit_lea_r11_rip_placeholder(e);
    const size_t lea1 = emit_lea_rax_rip_placeholder(e);
    emit_cmp_rdi_1(e);
    e.emit_u8(0x4C);
    e.emit_u8(0x0F);
    e.emit_u8(0x44);
    e.emit_u8(0xD8);  // cmove r11, rax
    e.emit_u8(0x41);
    e.emit_u8(0xFF);
    e.emit_u8(0xE3);  // single fixed-PC indirect jmp r11

    // Pad so T0 lands on 32B boundary (bits [4:0] == 0) and T1 at +9 (T[0]^T[3])
    e.align_to(32);
    e.patch_rel32(lea0, e.offset());
    e.emit_nops(9);
    e.patch_rel32(lea1, e.offset());
    e.emit_nops(32);

    emit_unrolled_taken_jcc(e, 2);
    e.align_to(64);
    emit_cmp_rdi_1(e);
    const size_t je_probe = e.emit_je_rel32_placeholder();
    e.emit_u8(0xB8);
    e.emit_i32(0);
    e.emit_ret();
    e.emit_nops(32);
    e.patch_rel32(je_probe, e.offset());
    e.emit_u8(0xB8);
    e.emit_i32(1);
    e.emit_ret();
    buf->finalize_rx();
    return {std::move(buf), reinterpret_cast<JitFn>(e.ptr_at(entry))};
}

// Workload 7: Realistic compiled C++ mixed control flow (-O3) and sub-components
// Combines virtual/fnptr indirect dispatch, recursive tree traversal,
// data-dependent binary search/branches, and bounded loops.
struct Evaluator {
    virtual ~Evaluator() = default;
    virtual uint64_t eval(uint64_t x, uint64_t s) const = 0;
};

struct OpAdd final : Evaluator {
    uint64_t eval(uint64_t x, uint64_t s) const override {
        return x + (s & 0xFFULL) + 17ULL;
    }
};

struct OpXorRot final : Evaluator {
    uint64_t eval(uint64_t x, uint64_t s) const override {
        uint64_t v = x ^ (s * 0x9E3779B1ULL);
        return (v << 7) | (v >> 57);
    }
};

struct OpBranchy final : Evaluator {
    uint64_t eval(uint64_t x, uint64_t s) const override {
        uint64_t acc = x;
        if ((s & 3ULL) == 0ULL) {
            acc += 31ULL;
        } else if ((s & 7ULL) == 5ULL) {
            acc ^= 0xA5A5ULL;
        }
        if ((x & 16ULL) != 0ULL) {
            acc = (acc >> 1) ^ 0x1337ULL;
        }
        return acc;
    }
};

struct OpLoop final : Evaluator {
    uint64_t eval(uint64_t x, uint64_t s) const override {
        const uint64_t n = 4ULL + (s & 15ULL);
        uint64_t v = x;
        for (uint64_t i = 0; i < n; ++i) {
            v = v * 33ULL ^ (i + s);
            if ((v & 0x40ULL) != 0ULL) {
                v += 3ULL;
            }
        }
        return v;
    }
};

__attribute__((noinline))
uint64_t recursive_combine(int depth, uint64_t seed) {
    if (depth <= 0) {
        return (seed ^ 0x5555ULL) & 0xFFFFULL;
    }
    uint64_t h = recursive_combine(depth - 1, seed * 1103515245ULL + 12345ULL);
    if ((seed & 4ULL) != 0ULL) {
        h ^= (seed >> 3);
    }
    return h + static_cast<uint64_t>(depth);
}

enum class MixedPart { kIndir, kBsearch, kRec, kFull };

template <MixedPart Part>
__attribute__((noinline))
uint64_t run_mixed_part(int iters, uint64_t& rng) {
    static const OpAdd op0;
    static const OpXorRot op1;
    static const OpBranchy op2;
    static const OpLoop op3;
    const Evaluator* ops[4] = {&op0, &op1, &op2, &op3};

    std::array<uint32_t, 64> sorted{};
    if constexpr (Part == MixedPart::kBsearch || Part == MixedPart::kFull) {
        for (size_t i = 0; i < sorted.size(); ++i) {
            sorted[i] = static_cast<uint32_t>(i * 19U + 7U);
        }
    }

    uint64_t acc = 0x123456789ABCDEF0ULL;
    uint32_t fsm = 0;
    for (int i = 0; i < iters; ++i) {
        const uint64_t r = xorshift64(rng);
        if constexpr (Part == MixedPart::kIndir || Part == MixedPart::kFull) {
            fsm = (fsm * 3U + ((r & 7ULL) == 0ULL ? 1U : 0U) + 1U) & 7U;
            const size_t op_idx = (fsm + static_cast<uint32_t>(i & 3)) & 3ULL;
            acc ^= ops[op_idx]->eval(acc, r);
        }
        if constexpr (Part == MixedPart::kBsearch || Part == MixedPart::kFull) {
            const uint32_t pat =
                ((i & 15) * 73U + static_cast<uint32_t>((r & 31ULL) * 3U)) %
                1200U;
            size_t lo = 0;
            size_t hi = sorted.size();
            while (lo < hi) {
                const size_t mid = lo + ((hi - lo) >> 1);
                if (sorted[mid] < pat) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            acc += lo;
        }
        if constexpr (Part == MixedPart::kRec || Part == MixedPart::kFull) {
            if ((i & 7) == 0) {
                const int d = 6 + static_cast<int>((r ^ (r >> 5)) & 15ULL);
                acc ^= recursive_combine(d, r);
            }
        }
    }
    return acc;
}

bool is_mixed_workload(const std::string& name) {
    return name == "mixed_real" || name == "mixed_indir" ||
           name == "mixed_bsearch" || name == "mixed_rec";
}

uint64_t run_mixed_by_name(const std::string& name, int iters, uint64_t& rng) {
    if (name == "mixed_indir") {
        return run_mixed_part<MixedPart::kIndir>(iters, rng);
    }
    if (name == "mixed_bsearch") {
        return run_mixed_part<MixedPart::kBsearch>(iters, rng);
    }
    if (name == "mixed_rec") {
        return run_mixed_part<MixedPart::kRec>(iters, rng);
    }
    return run_mixed_part<MixedPart::kFull>(iters, rng);
}

std::pair<std::unique_ptr<CodeBuffer>, JitFn> build_bpu_thrash_flush() {
    constexpr int kBranches = 16384;
    auto buf = std::make_unique<CodeBuffer>(
        static_cast<size_t>(kBranches + 4) * 16ULL);
    CodeEmitter e(*buf);
    const size_t entry = e.offset();
    for (int i = 0; i < kBranches; ++i) {
        e.align_to(16);
        e.emit_u8(0xE9);
        e.emit_i32(11);
        e.emit_nops(11);
    }
    e.align_to(16);
    e.emit_u8(0x48);
    e.emit_u8(0x89);
    e.emit_u8(0xF8);
    e.emit_ret();
    buf->finalize_rx();
    return {std::move(buf), reinterpret_cast<JitFn>(e.ptr_at(entry))};
}

std::pair<std::unique_ptr<CodeBuffer>, JitFn> build_tage_thrash_flush() {
    constexpr int kCondBranches = 8192;
    auto buf = std::make_unique<CodeBuffer>(
        static_cast<size_t>(kCondBranches + 8) * 16ULL);
    CodeEmitter e(*buf);
    const size_t entry = e.offset();
    // Deterministic 64-bit xorshift state in rax, initialized from rdi
    e.emit_u8(0x48);
    e.emit_u8(0x89);
    e.emit_u8(0xF8);  // mov rax, rdi
    uint64_t s = 0x123456789ABCDEF0ULL;
    for (int i = 0; i < kCondBranches; ++i) {
        s = xorshift64(s);
        e.align_to(16);
        e.emit_u8(0x48);
        e.emit_u8(0xC1);
        e.emit_u8(0xC8);
        e.emit_u8(0x01);  // ror rax, 1
        e.emit_u8(0xA8);
        e.emit_u8(static_cast<uint8_t>((s & 1ULL) ? 0x01U : 0x02U));  // test al, 1|2
        e.emit_u8(0x75);
        e.emit_u8(0x03);  // jnz +3
        e.emit_u8(0x48);
        e.emit_u8(0xFF);
        e.emit_u8(0xC0);  // inc rax
    }
    e.align_to(16);
    e.emit_ret();
    buf->finalize_rx();
    return {std::move(buf), reinterpret_cast<JitFn>(e.ptr_at(entry))};
}

__attribute__((noinline))
uint64_t flush_rec_rsb(int d, uint64_t s) {
    if (d <= 0) {
        return s ^ 0xA5A5ULL;
    }
    return flush_rec_rsb(d - 1, s * 6364136223846793005ULL + 1ULL) + 1ULL;
}

__attribute__((noinline))
uint64_t flush_tables_full(JitFn btb_flush_fn, JitFn tage_flush_fn) {
    uint64_t acc = btb_flush_fn(1ULL);
    if (tage_flush_fn) {
        uint64_t tseed = acc ^ 0x9E3779B97F4A7C15ULL;
        for (int pass = 0; pass < 24; ++pass) {
            tseed = xorshift64(tseed);
            acc ^= tage_flush_fn(tseed ^ static_cast<uint64_t>(pass));
        }
    }
    static const OpAdd f0;
    static const OpXorRot f1;
    static const OpBranchy f2;
    static const OpLoop f3;
    const Evaluator* fops[4] = {&f0, &f1, &f2, &f3};
    uint64_t rng = 0x5555AAAA12345678ULL;
    for (int i = 0; i < 4096; ++i) {
        const uint64_t r = xorshift64(rng);
        if ((r & 1ULL) != 0ULL) {
            acc += 3ULL;
        } else {
            acc ^= 7ULL;
        }
        if ((r & 2ULL) != 0ULL) {
            acc += 5ULL;
        }
        if ((r & 4ULL) != 0ULL) {
            acc ^= 11ULL;
        }
        if ((r & 8ULL) != 0ULL) {
            acc += 13ULL;
        }
        acc ^= fops[r & 3ULL]->eval(acc, r);
    }
    acc ^= flush_rec_rsb(128, rng);
    return acc;
}

template <typename Fn1, typename Fn2>
uint64_t execute_workload(const std::string& name, int iters,
                          const BuiltKernel* kernel, JitFn btb_flush_fn,
                          JitFn tage_flush_fn, Fn1&& sim_hooks_begin,
                          Fn2&& sim_hooks_end) {
    if (btb_flush_fn) {
        g_sink ^= flush_tables_full(btb_flush_fn, tage_flush_fn);
    }
    if (is_mixed_workload(name)) {
        uint64_t warm_rng = 0x9E3779B97F4A7C15ULL;
        g_sink ^= run_mixed_by_name(name, 200, warm_rng);
        uint64_t roi_rng = 0xCAFEBABEDEADBEEFULL;
        sim_hooks_begin();
        const uint64_t res = run_mixed_by_name(name, iters, roi_rng);
        sim_hooks_end();
        g_sink ^= res;
        return res;
    }

    // Warmup JIT code identically on both HW and gem5 SE
    uint64_t warm_rng = 0x1111222233334444ULL;
    uint64_t sum = 0;
    for (int w = 0; w < 128; ++w) {
        const uint64_t sel = xorshift64(warm_rng) & 1ULL;
        sum += kernel->fn(sel);
    }

    uint64_t roi_rng = 0x9E3779B97F4A7C15ULL;
    sim_hooks_begin();
    for (int it = 0; it < iters; ++it) {
        const uint64_t sel = xorshift64(roi_rng) & 1ULL;
        sum += kernel->fn(sel);
    }
    sim_hooks_end();
    g_sink ^= sum;
    return sum;
}

struct HwMetrics {
    uint64_t insts = 0;
    uint64_t br_retired = 0;
    uint64_t cond = 0;
    uint64_t cond_misp = 0;
    uint64_t indir = 0;
    uint64_t indir_misp = 0;
    uint64_t ret = 0;
    uint64_t ret_misp = 0;
    uint64_t ba_clear = 0;
    uint64_t bt_clear = 0;
    uint64_t all_misp = 0;
};

HwMetrics measure_hw_workload(const std::string& name, int core_id, int iters,
                              const BuiltKernel* kernel, JitFn btb_flush_fn,
                              JitFn tage_flush_fn) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    HwMetrics m{};

    auto run_body = [&](size_t n_pmc, PmcSession* pmc,
                        std::array<uint64_t, 4>& outs, FixedInstCounter* ic,
                        uint64_t& out_i) {
        g_sink ^= flush_tables_full(btb_flush_fn, tage_flush_fn);
        if (is_mixed_workload(name)) {
            uint64_t wr = 0x9E3779B97F4A7C15ULL;
            g_sink ^= run_mixed_by_name(name, 200, wr);
            uint64_t rr = 0xCAFEBABEDEADBEEFULL;
            const uint64_t i0 = ic ? ic->read() : 0;
            if (pmc && n_pmc > 0) {
                const PmcSample s0 = pmc->sample_start();
                g_sink ^= run_mixed_by_name(name, iters, rr);
                const PmcSample d = pmc->sample_end(s0);
                for (size_t k = 0; k < n_pmc; ++k) {
                    outs[k] = d.counters[k];
                }
            } else {
                g_sink ^= run_mixed_by_name(name, iters, rr);
            }
            const uint64_t i1 = ic ? ic->read() : 0;
            if (ic && i1 >= i0) {
                out_i = i1 - i0;
            }
        } else {
            uint64_t wr = 0x1111222233334444ULL;
            for (int w = 0; w < 128; ++w) {
                g_sink ^= kernel->fn(xorshift64(wr) & 1ULL);
            }
            uint64_t rr = 0x9E3779B97F4A7C15ULL;
            uint64_t sum = 0;
            const uint64_t i0 = ic ? ic->read() : 0;
            if (pmc && n_pmc > 0) {
                const PmcSample s0 = pmc->sample_start();
                for (int it = 0; it < iters; ++it) {
                    sum += kernel->fn(xorshift64(rr) & 1ULL);
                }
                const PmcSample d = pmc->sample_end(s0);
                for (size_t k = 0; k < n_pmc; ++k) {
                    outs[k] = d.counters[k];
                }
            } else {
                for (int it = 0; it < iters; ++it) {
                    sum += kernel->fn(xorshift64(rr) & 1ULL);
                }
            }
            const uint64_t i1 = ic ? ic->read() : 0;
            g_sink ^= sum;
            if (ic && i1 >= i0) {
                out_i = i1 - i0;
            }
        }
    };

    {
        PmcSession pm_misp(core_id, arrow_lake::parse_counter_ids(
                                        is_atom ? "219,215,230,220"
                                                : "207,206,214,210"));
        std::array<uint64_t, 4> outs{};
        uint64_t dummy_i = 0;
        run_body(4, &pm_misp, outs, nullptr, dummy_i);
        m.cond_misp = outs[0];
        m.indir_misp = outs[1];
        m.ret_misp = outs[2];
        m.all_misp = outs[3];
    }
    {
        arrow_lake::PmcSession pin_only(core_id, {100});
        (void)pin_only;
        FixedInstCounter ic(core_id);
        std::array<uint64_t, 4> dummy{};
        run_body(0, nullptr, dummy, &ic, m.insts);
    }
    {
        PmcSession pm_cnt(core_id, arrow_lake::parse_counter_ids(
                                       is_atom ? "227,216,229,221"
                                               : "203,205,228,204"));
        std::array<uint64_t, 4> outs{};
        uint64_t dummy_i = 0;
        run_body(4, &pm_cnt, outs, nullptr, dummy_i);
        m.cond = outs[0];
        m.indir = outs[1];
        m.ret = outs[2];
        m.br_retired = outs[3];
    }
    {
        PmcSession pm_clr(core_id, arrow_lake::parse_counter_ids(
                                       is_atom ? "212,231" : "211,210"));
        std::array<uint64_t, 4> outs{};
        uint64_t dummy_i = 0;
        run_body(2, &pm_clr, outs, nullptr, dummy_i);
        m.ba_clear = outs[0];
        if (is_atom) {
            m.bt_clear = outs[1];
        }
    }
    return m;
}

void print_hw_row(const std::string& name, int core_id, const HwMetrics& m) {
    const double cond_pct =
        (m.cond > 0) ? (100.0 * static_cast<double>(m.cond_misp) / m.cond) : 0.0;
    const double indir_pct =
        (m.indir > 0) ? (100.0 * static_cast<double>(m.indir_misp) / m.indir) : 0.0;
    const double ret_pct =
        (m.ret > 0) ? (100.0 * static_cast<double>(m.ret_misp) / m.ret) : 0.0;
    const double tot_pct =
        (m.br_retired > 0)
            ? (100.0 * static_cast<double>(m.all_misp) / m.br_retired)
            : 0.0;
    const double mpki =
        (m.insts > 0) ? (1000.0 * static_cast<double>(m.all_misp) / m.insts) : 0.0;

    std::cout << "[hw core=" << core_id << " ("
              << (arrow_lake::is_atom_core(core_id) ? "skymont" : "lioncove")
              << ")] workload=" << std::setw(10) << std::left << name << std::right
              << " insts=" << m.insts
              << " | br=" << m.all_misp << "/" << m.br_retired << " ("
              << std::fixed << std::setprecision(3) << tot_pct
              << "%) MPKI=" << mpki
              << " | cond=" << m.cond_misp << "/" << m.cond << " (" << cond_pct << "%)"
              << " | indir=" << m.indir_misp << "/" << m.indir << " (" << indir_pct << "%)"
              << " | ret=" << m.ret_misp << "/" << m.ret << " (" << ret_pct << "%)"
              << " | baClear=" << m.ba_clear
              << " btClear=" << m.bt_clear << "\n";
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
        if (a == "--hw") {
            cfg.hw_mode = true;
        } else if (a == "--sim") {
            cfg.sim_mode = true;
        } else if (a == "--m5ops") {
            cfg.use_m5ops = true;
        } else if (a == "--core") {
            cfg.core_id = std::stoi(next_arg(i, a));
        } else if (a == "--workload") {
            cfg.workload = next_arg(i, a);
        } else if (a == "--iters") {
            cfg.iters = std::stoi(next_arg(i, a));
        } else if (a == "--help" || a == "-h") {
            std::cout
                << "Usage: " << argv[0]
                << " --hw|--sim [--m5ops] [--core 4|8] [--workload "
                   "btb_assoc|rsb_depth|tage_hist|ibp_phr|loop_exit|phr_poly|"
                   "mixed_indir|mixed_bsearch|mixed_rec|mixed_real|all] "
                   "[--iters N]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown option: " + a);
        }
    }
    if (!cfg.hw_mode && !cfg.sim_mode) {
        cfg.sim_mode = true;
    }
    return cfg;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const Config cfg = parse_args(argc, argv);

        std::vector<std::string> list;
        if (cfg.workload == "all") {
            list = {"btb_assoc",    "rsb_depth",   "tage_hist",  "ibp_phr",
                    "loop_exit",    "phr_poly",    "mixed_indir",
                    "mixed_bsearch", "mixed_rec",  "mixed_real"};
        } else {
            list = {cfg.workload};
        }

        std::unique_ptr<CodeBuffer> flush_buf;
        std::unique_ptr<CodeBuffer> tage_flush_buf;
        JitFn btb_flush_fn = nullptr;
        JitFn tage_flush_fn = nullptr;
        {
            auto f = build_bpu_thrash_flush();
            flush_buf = std::move(f.first);
            btb_flush_fn = f.second;
            auto tf = build_tage_thrash_flush();
            tage_flush_buf = std::move(tf.first);
            tage_flush_fn = tf.second;
        }

        for (const auto& name : list) {
            BuiltKernel k;
            const BuiltKernel* kp = nullptr;
            if (name == "btb_assoc") {
                k = build_btb_assoc_kernel();
                kp = &k;
            } else if (name == "rsb_depth") {
                k = build_rsb_depth_kernel();
                kp = &k;
            } else if (name == "tage_hist") {
                k = build_tage_hist_kernel();
                kp = &k;
            } else if (name == "ibp_phr") {
                k = build_ibp_phr_kernel();
                kp = &k;
            } else if (name == "loop_exit") {
                k = build_loop_exit_kernel();
                kp = &k;
            } else if (name == "phr_poly") {
                k = build_phr_poly_kernel();
                kp = &k;
            } else if (!is_mixed_workload(name)) {
                throw std::invalid_argument("Unknown workload: " + name);
            }

            if (cfg.hw_mode) {
                const HwMetrics m = measure_hw_workload(
                    name, cfg.core_id, cfg.iters, kp, btb_flush_fn,
                    tage_flush_fn);
                print_hw_row(name, cfg.core_id, m);
            } else {
                auto noop = []() {};
                const uint64_t res = execute_workload(
                    name, cfg.iters, kp, btb_flush_fn, tage_flush_fn,
                    [&]() {
                        if (cfg.use_m5ops) {
                            gem5_reset_stats();
                        }
                    },
                    [&]() {
                        if (cfg.use_m5ops) {
                            gem5_dump_stats();
                        }
                    });
                if (cfg.use_m5ops) {
                    (void)noop;
                }
                std::cout << "[sim] workload=" << name
                          << " iters=" << cfg.iters << " checksum=" << res
                          << "\n";
            }
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
