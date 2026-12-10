#include "code_emitter.h"
#include "pmc_driver.h"

#include <linux/perf_event.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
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
using arrow_lake::FixedPageMapper;
using arrow_lake::PmcSample;
using arrow_lake::PmcSession;

struct Config {
    int core_id = 4;
    std::string suite = "all";
    int repeats = 3;
    int iters = 800;
    bool debug = false;
};
bool g_debug = false;

volatile uint64_t g_sink = 0;

inline uint64_t xorshift64(uint64_t& s) {
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s = x;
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
            pe.config = 0xC0ULL;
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

// ============================================================================
// Low-level x86-64 JIT helpers
// ============================================================================

void emit_long_nops(CodeEmitter& e, size_t count) {
    static constexpr uint8_t kNop9[9] = {
        0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00};
    while (count >= 9) {
        for (uint8_t b : kNop9) {
            e.emit_u8(b);
        }
        count -= 9;
    }
    e.emit_nops(count);
}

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

void emit_unrolled_direct_jmp(CodeEmitter& e, int count) {
    for (int i = 0; i < count; ++i) {
        e.emit_u8(0xE9);
        e.emit_i32(11);
        e.emit_nops(11);
    }
}

void emit_unrolled_direct_call(CodeEmitter& e, int count) {
    for (int i = 0; i < count; ++i) {
        e.emit_u8(0xE8);
        e.emit_i32(11);
        e.emit_nops(11);
        e.emit_u8(0x48);
        e.emit_u8(0x83);
        e.emit_u8(0xC4);
        e.emit_u8(0x08);  // add rsp, 8
    }
}

void emit_unrolled_isolated_ret(CodeEmitter& e, int count) {
    for (int i = 0; i < count; ++i) {
        // lea rax, [rip + 7]; push rax; ret -> jumps to +7 (skipping push+ret + 5 NOPs)
        e.emit_u8(0x48);
        e.emit_u8(0x8D);
        e.emit_u8(0x05);
        e.emit_i32(7);
        e.emit_u8(0x50);
        e.emit_u8(0xC3);
        e.emit_nops(14);
    }
}

void emit_unrolled_ind_jmp(CodeEmitter& e, int count) {
    for (int i = 0; i < count; ++i) {
        // lea r11, [rip + 10]; jmp r11; 7 NOPs (total 7 + 3 + 7 = 17, 10 - 3 = 7B skip)
        e.emit_u8(0x4C);
        e.emit_u8(0x8D);
        e.emit_u8(0x1D);
        e.emit_i32(10);
        e.emit_u8(0x41);
        e.emit_u8(0xFF);
        e.emit_u8(0xE3);
        e.emit_nops(10);
    }
}

void emit_unrolled_ind_call(CodeEmitter& e, int count) {
    for (int i = 0; i < count; ++i) {
        // lea r11, [rip + 10]; call r11; 7 NOPs; add rsp, 8
        e.emit_u8(0x4C);
        e.emit_u8(0x8D);
        e.emit_u8(0x1D);
        e.emit_i32(10);
        e.emit_u8(0x41);
        e.emit_u8(0xFF);
        e.emit_u8(0xD3);
        e.emit_nops(10);
        e.emit_u8(0x48);
        e.emit_u8(0x83);
        e.emit_u8(0xC4);
        e.emit_u8(0x08);
    }
}

enum class FillerKind {
    kTakenJe,
    kDirectJmp,
    kDirectCall,
    kIsolatedRet,
    kIndJmp,
    kIndCall,
    kNotTakenJe
};

void emit_filler(CodeEmitter& e, FillerKind kind, int count) {
    switch (kind) {
        case FillerKind::kTakenJe:
            emit_unrolled_taken_jcc(e, count);
            break;
        case FillerKind::kDirectJmp:
            emit_unrolled_direct_jmp(e, count);
            break;
        case FillerKind::kDirectCall:
            emit_unrolled_direct_call(e, count);
            break;
        case FillerKind::kIsolatedRet:
            emit_unrolled_isolated_ret(e, count);
            break;
        case FillerKind::kIndJmp:
            emit_unrolled_ind_jmp(e, count);
            break;
        case FillerKind::kIndCall:
            emit_unrolled_ind_call(e, count);
            break;
        case FillerKind::kNotTakenJe:
            emit_unrolled_nottaken_jcc(e, count);
            break;
    }
}

inline void emit_cpuid(CodeEmitter& e) {
    e.emit_u8(0x31);
    e.emit_u8(0xC0);
    e.emit_u8(0x0F);
    e.emit_u8(0xA2);
}

inline void emit_rdpmc_k(CodeEmitter& e, uint8_t k) {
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
}

inline void emit_sel_encoder(CodeEmitter& e) {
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

void emit_probe_prologue(CodeEmitter& e) {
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
    e.emit_u8(0xFC);  // r12 = rdi (sel)
    e.emit_u8(0x49);
    e.emit_u8(0x89);
    e.emit_u8(0xF5);  // r13 = rsi (extra / seed / outcomes ptr)
    e.emit_u8(0x49);
    e.emit_u8(0x89);
    e.emit_u8(0xD6);  // r14 = rdx (deltas)
    e.emit_u8(0x49);
    e.emit_u8(0x89);
    e.emit_u8(0xCF);  // r15 = rcx (hw indices)
}

void emit_probe_epilogue_and_ret(CodeEmitter& e) {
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
}

enum class ProbeKind { kCondJe, kIndJmp, kIndCall };

void emit_isolated_probe_tail(CodeEmitter& e, ProbeKind kind,
                              bool start_outside = false) {
    e.align_to(64);
    if (kind == ProbeKind::kCondJe) {
        emit_cpuid(e);
        for (uint8_t k = 0; k < 2; ++k) {
            emit_rdpmc_k(e, k);
            e.emit_u8(0x48);
            e.emit_u8(0x89);
            e.emit_u8(0x44);
            e.emit_u8(0x24);
            e.emit_u8(static_cast<uint8_t>(8U * k));
        }
        emit_cpuid(e);
        e.emit_u8(0x49);
        e.emit_u8(0x83);
        e.emit_u8(0xFC);
        e.emit_u8(0x01);  // cmp r12, 1
        const size_t je_p = e.emit_je_rel32_placeholder();
        e.emit_nops(64);
        e.patch_rel32(je_p, e.offset());
        e.emit_nops(64);
        emit_cpuid(e);
        for (uint8_t k = 0; k < 2; ++k) {
            emit_rdpmc_k(e, k);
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
        emit_probe_epilogue_and_ret(e);
        return;
    }

    const size_t lea0 = e.emit_lea_r10_rip_placeholder();
    const size_t lea1 = e.emit_lea_r9_rip_placeholder();
    e.emit_u8(0x49);
    e.emit_u8(0x83);
    e.emit_u8(0xFC);
    e.emit_u8(0x01);  // cmp r12, 1
    e.emit_cmove_r10_r9();
    e.emit_mfence();

    if (!start_outside) {
        emit_cpuid(e);
        for (uint8_t k = 0; k < 2; ++k) {
            emit_rdpmc_k(e, k);
            e.emit_u8(0x48);
            e.emit_u8(0x89);
            e.emit_u8(0x44);
            e.emit_u8(0x24);
            e.emit_u8(static_cast<uint8_t>(8U * k));
        }
        emit_cpuid(e);
    }

    if (kind == ProbeKind::kIndCall) {
        e.emit_u8(0x41);
        e.emit_u8(0xFF);
        e.emit_u8(0xD2);  // call r10
    } else {
        e.emit_jmp_r10();
    }
    const size_t ret_land = e.offset();
    e.emit_nops(16);

    emit_cpuid(e);
    for (uint8_t k = 0; k < 2; ++k) {
        emit_rdpmc_k(e, k);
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
    emit_probe_epilogue_and_ret(e);

    e.align_to(64);
    e.patch_rel32(lea0, e.offset());
    e.emit_nops(32);
    if (kind == ProbeKind::kIndCall) {
        // add rsp, 8; jmp ret_land (isolates ind call without measuring ret!)
        e.emit_u8(0x48);
        e.emit_u8(0x83);
        e.emit_u8(0xC4);
        e.emit_u8(0x08);
    }
    const size_t j0 = e.emit_jmp_rel32_placeholder();
    e.patch_rel32(j0, ret_land);

    e.align_to(64);
    e.patch_rel32(lea1, e.offset());
    e.emit_nops(32);
    if (kind == ProbeKind::kIndCall) {
        e.emit_u8(0x48);
        e.emit_u8(0x83);
        e.emit_u8(0xC4);
        e.emit_u8(0x08);
    }
    const size_t j1 = e.emit_jmp_rel32_placeholder();
    e.patch_rel32(j1, ret_land);
}

using IsolatedFn = void (*)(uint64_t sel, uint64_t extra, uint64_t* deltas,
                            const uint32_t* hw_idx);

double run_probe_fn(PmcSession& pmc, IsolatedFn fn, int repeats, int iters) {
    uint64_t deltas[3]{};
    for (int w = 0; w < 64; ++w) {
        fn(w & 1ULL, 0, deltas, pmc.hw_indices());
    }
    uint64_t tot = 0, misp = 0;
    for (int r = 0; r < repeats; ++r) {
        for (int it = 0; it < iters; ++it) {
            const uint64_t sel = arrow_lake::rdrand_bit();
            arrow_lake::mfence();
            fn(sel, 0, deltas, pmc.hw_indices());
            const uint64_t d1 = deltas[1] & pmc.counter_mask();
            const uint64_t d2 = deltas[2] & pmc.counter_mask();
            if (g_debug && r == 0 && it < 8) {
                std::cerr << "  [dbg sel=" << sel << " d1=" << d1 << " d2=" << d2 << "]\n";
            }
            tot += d1;
            misp += d2;
        }
    }
    return (tot > 0) ? (100.0 * static_cast<double>(misp) / tot) : 0.0;
}

void align_probe_btb_disjoint(CodeEmitter& ce) {
    const size_t cur = ce.offset();
    const size_t mod = cur & 0xFFFFULL;
    const size_t pad =
        (mod <= 0x5E00ULL) ? (0x5E00ULL - mod) : (0x15E00ULL - mod);
    emit_long_nops(ce, pad);
}

// Emits a rel32 branch from src_va to dst_va inside tmp buffer written at page_va
void emit_cross_va_branch(CodeEmitter& e, uintptr_t cur_va, uintptr_t dst_va,
                          uint8_t opcode_type /* 0=jmp, 1=je, 2=call */) {
    if (opcode_type == 1) {
        e.emit_u8(0x0F);
        e.emit_u8(0x84);
    } else if (opcode_type == 2) {
        e.emit_u8(0xE8);
    } else {
        e.emit_u8(0xE9);
    }
    const int64_t disp =
        static_cast<int64_t>(dst_va) -
        static_cast<int64_t>(cur_va + e.offset() + 4ULL);
    e.emit_i32(static_cast<int32_t>(disp));
}

// ============================================================================
// Fixed-VA Generalized PHR Dual-Path Engine
// ============================================================================
// Places two entry pads (va0, va1) with 240-branch PHR flush, branch at
// va0+b0_off vs va1+b1_off (direct jmp / direct je / direct call / ind jmp / ind call)
// targeting kCommonVa + t0_off vs kCommonVa + t1_off, NOP-sliding to t_slide_end
// (NO merging branch!), then dummy_br taken branches, then isolated probe.

enum class SrcOp { kDirJmp, kDirJe, kDirCall, kIndJmp, kIndCall };

void build_src_pad_exact(FixedPageMapper& mapper, uintptr_t va_base,
                         size_t b_off, uintptr_t target_va, SrcOp op) {
    CodeBuffer body(b_off + 256ULL);
    CodeEmitter e(body);
    emit_unrolled_taken_jcc(e, 220);
    size_t reserve = 0;
    if (op == SrcOp::kIndJmp || op == SrcOp::kIndCall) {
        reserve = 10;  // movabs r11, imm64
    } else if (op == SrcOp::kDirJe) {
        reserve = 2;   // xor eax, eax (preserve ZF=1)
    }
    if (e.offset() + reserve > b_off) {
        throw std::runtime_error("b_off too small for 220-branch flush + setup");
    }
    emit_long_nops(e, b_off - e.offset() - reserve);
    if (op == SrcOp::kIndJmp || op == SrcOp::kIndCall) {
        e.emit_u8(0x49);
        e.emit_u8(0xBB);
        for (int b = 0; b < 8; ++b) {
            e.emit_u8(static_cast<uint8_t>((target_va >> (8 * b)) & 0xFFU));
        }
        // Now e.offset() == b_off: exact branch PC = va_base + b_off
        e.emit_u8(0x41);
        e.emit_u8(0xFF);
        e.emit_u8((op == SrcOp::kIndCall) ? 0xD3 : 0xE3);
    } else if (op == SrcOp::kDirJe) {
        e.emit_u8(0x31);
        e.emit_u8(0xC0);  // xor eax, eax right before je at b_off
        emit_cross_va_branch(e, va_base, target_va, 1);
    } else if (op == SrcOp::kDirCall) {
        emit_cross_va_branch(e, va_base, target_va, 2);
    } else {
        emit_cross_va_branch(e, va_base, target_va, 0);
    }
    mapper.write_bytes(va_base, body.data(), e.offset());
}

double measure_dual_va(PmcSession& pmc, ProbeKind probe_kind, SrcOp src_op,
                       uintptr_t va0, uintptr_t va1, size_t b0_off,
                       size_t b1_off, size_t t0_off, size_t t1_off,
                       size_t t_slide_end, int dummy_br, FillerKind filler_kind,
                       int filler_br, int repeats, int iters) {
    FixedPageMapper mapper;
    constexpr uintptr_t kCommonVa = 0x28000000ULL;
    constexpr uintptr_t kDispatchVa = 0x28400000ULL;

    build_src_pad_exact(mapper, va0, b0_off, kCommonVa + t0_off, src_op);
    build_src_pad_exact(mapper, va1, b1_off, kCommonVa + t1_off, src_op);

    CodeBuffer comm(t_slide_end + static_cast<size_t>(dummy_br + filler_br) * 32ULL + 81920ULL);
    CodeEmitter ce(comm);
    const size_t lo_t = std::min(t0_off, t1_off);
    const size_t hi_t = std::max(t0_off, t1_off);
    emit_long_nops(ce, lo_t);
    emit_long_nops(ce, hi_t - lo_t);
    emit_long_nops(ce, t_slide_end - hi_t);
    ce.align_to(64);
    if (src_op == SrcOp::kDirCall || src_op == SrcOp::kIndCall) {
        ce.emit_u8(0x48);
        ce.emit_u8(0x83);
        ce.emit_u8(0xC4);
        ce.emit_u8(0x08);  // discard return address so ret doesn't interfere
    }
    if (filler_br > 0) {
        emit_filler(ce, filler_kind, filler_br);
    }
    const bool is_dir_src = (src_op == SrcOp::kDirJmp ||
                             src_op == SrcOp::kDirJe ||
                             src_op == SrcOp::kDirCall);
    const bool start_outside =
        (probe_kind == ProbeKind::kIndJmp || probe_kind == ProbeKind::kIndCall) &&
        is_dir_src && (filler_br == 0 || (filler_kind != FillerKind::kIndJmp &&
                                          filler_kind != FillerKind::kIndCall));
    emit_unrolled_taken_jcc(ce, dummy_br);
    if (probe_kind != ProbeKind::kCondJe) {
        align_probe_btb_disjoint(ce);
    }
    emit_isolated_probe_tail(ce, probe_kind, start_outside);
    mapper.write_bytes(kCommonVa, comm.data(), ce.offset());

    CodeBuffer disp(4096);
    CodeEmitter de(disp);
    emit_probe_prologue(de);
    if (start_outside) {
        emit_cpuid(de);
        for (uint8_t k = 0; k < 2; ++k) {
            emit_rdpmc_k(de, k);
            de.emit_u8(0x48);
            de.emit_u8(0x89);
            de.emit_u8(0x44);
            de.emit_u8(0x24);
            de.emit_u8(static_cast<uint8_t>(8U * k));
        }
        emit_cpuid(de);
    }
    de.emit_u8(0x49);
    de.emit_u8(0x83);
    de.emit_u8(0xFC);
    de.emit_u8(0x01);  // cmp r12, 1
    emit_cross_va_branch(de, kDispatchVa, va1, 1);
    emit_cross_va_branch(de, kDispatchVa, va0, 0);
    mapper.write_bytes(kDispatchVa, disp.data(), de.offset());
    mapper.finalize_rx();

    auto fn = reinterpret_cast<IsolatedFn>(kDispatchVa);
    return run_probe_fn(pmc, fn, repeats, iters);
}

// Fixed-PC indirect branch target bit tester (zero B difference!).
double measure_single_pc_target_bit(PmcSession& pmc, ProbeKind probe_kind,
                                    SrcOp src_op, int bit_j, int dummy_br,
                                    int repeats, int iters) {
    FixedPageMapper mapper;
    constexpr uintptr_t kEntryVa = 0x24000000ULL;
    constexpr uintptr_t kTargVa = 0x28000000ULL;  // 8 MiB aligned: [22:0]==0
    const size_t shift_sz = (bit_j >= 0) ? (1ULL << bit_j) : 0ULL;
    const size_t slide_end = shift_sz + 128ULL;

    CodeBuffer eb(16384);
    CodeEmitter ee(eb);
    emit_probe_prologue(ee);
    emit_unrolled_taken_jcc(ee, 240);
    // Compute r11 = kTargVa vs kTargVa + shift_sz
    ee.emit_u8(0x49);
    ee.emit_u8(0xBB);
    for (int b = 0; b < 8; ++b) {
        ee.emit_u8(static_cast<uint8_t>((kTargVa >> (8 * b)) & 0xFFU));
    }
    const uintptr_t t1_va = kTargVa + shift_sz;
    ee.emit_u8(0x48);
    ee.emit_u8(0xB8);
    for (int b = 0; b < 8; ++b) {
        ee.emit_u8(static_cast<uint8_t>((t1_va >> (8 * b)) & 0xFFU));
    }
    ee.emit_u8(0x49);
    ee.emit_u8(0x83);
    ee.emit_u8(0xFC);
    ee.emit_u8(0x01);  // cmp r12, 1
    ee.emit_u8(0x4C);
    ee.emit_u8(0x0F);
    ee.emit_u8(0x44);
    ee.emit_u8(0xD8);  // cmove r11, rax
    ee.emit_mfence();
    ee.align_to(64);
    ee.emit_u8(0x41);
    ee.emit_u8(0xFF);
    ee.emit_u8((src_op == SrcOp::kIndCall) ? 0xD3 : 0xE3);
    mapper.write_bytes(kEntryVa, eb.data(), ee.offset());

    CodeBuffer comm(slide_end + static_cast<size_t>(dummy_br) * 24ULL + 81920ULL);
    CodeEmitter ce(comm);
    emit_long_nops(ce, shift_sz);
    emit_long_nops(ce, slide_end - shift_sz);
    ce.align_to(64);
    if (src_op == SrcOp::kIndCall) {
        ce.emit_u8(0x48);
        ce.emit_u8(0x83);
        ce.emit_u8(0xC4);
        ce.emit_u8(0x08);
    }
    emit_unrolled_taken_jcc(ce, dummy_br);
    if (probe_kind != ProbeKind::kCondJe) {
        align_probe_btb_disjoint(ce);
    }
    emit_isolated_probe_tail(ce, probe_kind);
    mapper.write_bytes(kTargVa, comm.data(), ce.offset());
    mapper.finalize_rx();

    auto fn = reinterpret_cast<IsolatedFn>(kEntryVa);
    return run_probe_fn(pmc, fn, repeats, iters);
}

// ============================================================================
// Suite 1: Bits (T[j] into TAGE/IBP, B[i] into TAGE/IBP, Branch-Type weights)
// ============================================================================

void run_suite_bits(int core_id, int repeats, int iters) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    PmcSession pmc_ind(core_id,
                       arrow_lake::parse_counter_ids(is_atom ? "216,215" : "205,206"));
    PmcSession pmc_con(core_id,
                       arrow_lake::parse_counter_ids(is_atom ? "227,219" : "203,207"));

    constexpr uintptr_t kVa0 = 0x14000000ULL;

    std::cout << "\n=== 1.0 High-Bit PHR Exclusion Scan (va1 = va0 ^ (1<<h), core="
              << core_id << ") ===\n"
              << std::setw(5) << "h" << std::setw(12) << "IBP_Misp%"
              << std::setw(12) << "TAGE_Misp%" << "  Status\n";
    int h_clean = -1;
    for (int h : {29, 28, 26, 24, 22, 20, 19, 18, 17, 16, 15, 14, 13}) {
        const uintptr_t va1 = kVa0 ^ (1ULL << h);
        const size_t scan_off = 4000ULL;  // fits in [0, 4096): disjoint for h >= 13
        const double ri = measure_dual_va(
            pmc_ind, ProbeKind::kIndJmp, SrcOp::kDirJmp, kVa0, va1,
            scan_off, scan_off, 0, 0, 0, 0, FillerKind::kTakenJe, 0, repeats,
            std::min(iters, 600));
        const double rc = measure_dual_va(
            pmc_con, ProbeKind::kCondJe, SrcOp::kDirJmp, kVa0, va1,
            scan_off, scan_off, 0, 0, 0, 0, FillerKind::kTakenJe, 0, repeats,
            std::min(iters, 600));
        if (h_clean < 0 && ri > 35.0 && rc > 35.0) {
            h_clean = h;
        }
        std::cout << std::setw(5) << h << std::setw(11) << std::fixed
                  << std::setprecision(2) << ri << "%" << std::setw(11) << rc
                  << "%  "
                  << ((ri > 35.0 && rc > 35.0) ? "CLEAN_BOTH" : "HASHED")
                  << "\n";
    }
    if (h_clean < 0) {
        h_clean = 29;
    }
    const uintptr_t va1 = kVa0 ^ (1ULL << h_clean);

    std::cout << "\n=== 1A. Target T[j] into TAGE & IBP via SINGLE Fixed-PC IndJmp & IndCall (core="
              << core_id << ") ===\n"
              << std::setw(5) << "T[j]" << std::setw(13) << "IndJmp->TAGE"
              << std::setw(13) << "IndCall->TAGE" << std::setw(13)
              << "IndJmp->IBP" << std::setw(13) << "IndCall->IBP" << "\n";
    const int max_t_1a = is_atom ? 16 : 22;
    for (int j = 0; j <= max_t_1a; ++j) {
        const int it = (j >= 19) ? std::min(iters, 200)
                                 : ((j >= 16) ? std::min(iters, 350)
                                              : std::min(iters, 600));
        const double jc = measure_single_pc_target_bit(
            pmc_con, ProbeKind::kCondJe, SrcOp::kIndJmp, j, 0, 2, it);
        const double cc = measure_single_pc_target_bit(
            pmc_con, ProbeKind::kCondJe, SrcOp::kIndCall, j, 0, 2, it);
        const double ji = measure_single_pc_target_bit(
            pmc_ind, ProbeKind::kIndJmp, SrcOp::kIndJmp, j, 0, 2, it);
        const double ci = measure_single_pc_target_bit(
            pmc_ind, ProbeKind::kIndJmp, SrcOp::kIndCall, j, 0, 2, it);
        std::cout << std::setw(5) << j << std::setw(12) << std::fixed
                  << std::setprecision(2) << jc << "%" << std::setw(12) << cc
                  << "%" << std::setw(12) << ji << "%" << std::setw(12) << ci
                  << "%\n";
    }

    std::cout << "\n=== 1A-Dir. Target T[j] into TAGE & IBP via Direct Jmp & Taken Je (h_clean="
              << h_clean << ", core=" << core_id << ") ===\n"
              << std::setw(5) << "T[j]" << std::setw(13) << "DirJmp->TAGE"
              << std::setw(13) << "DirJe->TAGE" << std::setw(13)
              << "DirJmp->IBP" << std::setw(13) << "DirJe->IBP\n";
    for (int j = 0; j <= 16; ++j) {
        const size_t slide = (1ULL << j) + 128ULL;
        const size_t b_t = 4000ULL;
        const int it = std::min(iters, 600);
        const double dj_c = measure_dual_va(
            pmc_con, ProbeKind::kCondJe, SrcOp::kDirJmp, kVa0, va1,
            b_t, b_t, 0, 1ULL << j, slide, 0, FillerKind::kTakenJe,
            0, 2, it);
        const double je_c = measure_dual_va(
            pmc_con, ProbeKind::kCondJe, SrcOp::kDirJe, kVa0, va1,
            b_t, b_t, 0, 1ULL << j, slide, 0, FillerKind::kTakenJe,
            0, 2, it);
        const double dj_i = measure_dual_va(
            pmc_ind, ProbeKind::kIndJmp, SrcOp::kDirJmp, kVa0, va1,
            b_t, b_t, 0, 1ULL << j, slide, 0, FillerKind::kTakenJe,
            0, 2, it);
        const double je_i = measure_dual_va(
            pmc_ind, ProbeKind::kIndJmp, SrcOp::kDirJe, kVa0, va1,
            b_t, b_t, 0, 1ULL << j, slide, 0, FillerKind::kTakenJe,
            0, 2, it);
        std::cout << std::setw(5) << j << std::setw(12) << std::fixed
                  << std::setprecision(2) << dj_c << "%" << std::setw(12)
                  << je_c << "%" << std::setw(12) << dj_i << "%"
                  << std::setw(12) << je_i << "%\n";
    }

    std::cout << "\n=== 1B. Source B[i] into TAGE & IBP across DirJmp / DirJe / DirCall / IndJmp / IndCall (h_clean="
              << h_clean << ", core=" << core_id << ") ===\n"
              << std::setw(5) << "B[i]" << std::setw(11) << "Jmp->TAGE"
              << std::setw(11) << "Je->TAGE" << std::setw(11) << "Call->TAGE"
              << std::setw(11) << "IndJ->TAGE" << std::setw(11) << "Jmp->IBP"
              << std::setw(11) << "Je->IBP" << std::setw(11) << "Call->IBP"
              << std::setw(11) << "IndJ->IBP\n";
    for (int i = 0; i <= 18; ++i) {
        size_t b0 = 0x1000ULL;
        if (i == 12) {
            b0 = 0x2400ULL;
        } else if (i == 13) {
            b0 = 0x4400ULL;
        } else if (i == 14) {
            b0 = 0x8400ULL;
        } else if (i == 15) {
            b0 = 0x14000ULL;
        } else if (i >= 16) {
            b0 = 0x104000ULL;
        }
        const size_t b1 = b0 ^ (1ULL << i);
        const int it = std::min(iters, 500);
        auto p = [&](PmcSession& pm, ProbeKind pk, SrcOp op) {
            return measure_dual_va(pm, pk, op, kVa0, va1, b0, b1, 0, 0, 0, 0,
                                   FillerKind::kTakenJe, 0, 2, it);
        };
        std::cout << std::setw(5) << i << std::setw(10) << std::fixed
                  << std::setprecision(2) << p(pmc_con, ProbeKind::kCondJe, SrcOp::kDirJmp) << "%"
                  << std::setw(10) << p(pmc_con, ProbeKind::kCondJe, SrcOp::kDirJe) << "%"
                  << std::setw(10) << p(pmc_con, ProbeKind::kCondJe, SrcOp::kDirCall) << "%"
                  << std::setw(10) << p(pmc_con, ProbeKind::kCondJe, SrcOp::kIndJmp) << "%"
                  << std::setw(10) << p(pmc_ind, ProbeKind::kIndJmp, SrcOp::kDirJmp) << "%"
                  << std::setw(10) << p(pmc_ind, ProbeKind::kIndJmp, SrcOp::kDirJe) << "%"
                  << std::setw(10) << p(pmc_ind, ProbeKind::kIndJmp, SrcOp::kDirCall) << "%"
                  << std::setw(10) << p(pmc_ind, ProbeKind::kIndJmp, SrcOp::kIndJmp) << "%\n";
    }

    std::cout << "\n=== 1C. Branch-Type PHR Shift Weight (inserting 16 branches of type X, cliff scan, core="
              << core_id << ") ===\n";
    const struct {
        const char* name;
        FillerKind kind;
    } kTypes[] = {
        {"TakenJe", FillerKind::kTakenJe},
        {"DirectJmp", FillerKind::kDirectJmp},
        {"DirectCall", FillerKind::kDirectCall},
        {"IsolatedRet", FillerKind::kIsolatedRet},
        {"IndJmp", FillerKind::kIndJmp},
        {"IndCall", FillerKind::kIndCall},
        {"NotTakenJe", FillerKind::kNotTakenJe},
    };
    const int base_hi = is_atom ? 185 : 210;
    const int ibp_hi = is_atom ? 50 : 210;
    const size_t cliff_b0 = 0x1000ULL;
    // Measure exact baseline cliff for B[5] (taken je encoder) -> TAGE and IBP
    auto find_cliff = [&](PmcSession& pm, ProbeKind pk, FillerKind fk, int fcnt,
                          int max_l) {
        int lo = -1, hi = max_l;
        // Coarse step 8 first to save time, then binary search
        int c_hi = max_l;
        for (int l = 0; l <= max_l; l += 8) {
            const double r = measure_dual_va(
                pm, pk, SrcOp::kDirJe, kVa0, va1, cliff_b0,
                cliff_b0 ^ (1ULL << 5), 0, 0, 0, l, fk, fcnt, 2,
                std::min(iters, 500));
            if (r > 25.0) {
                c_hi = l;
                break;
            }
            lo = l;
        }
        hi = c_hi;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) / 2;
            const double r = measure_dual_va(
                pm, pk, SrcOp::kDirJe, kVa0, va1, cliff_b0,
                cliff_b0 ^ (1ULL << 5), 0, 0, 0, mid, fk, fcnt, 2,
                std::min(iters, 500));
            if (r > 25.0) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        return hi;  // first dummy_br count where bit B[5] drops out
    };

    const int base_tage_cliff =
        find_cliff(pmc_con, ProbeKind::kCondJe, FillerKind::kTakenJe, 0, base_hi);
    const int base_ibp_cliff =
        find_cliff(pmc_ind, ProbeKind::kIndJmp, FillerKind::kTakenJe, 0, ibp_hi);
    const int base_icall_cliff =
        find_cliff(pmc_ind, ProbeKind::kIndCall, FillerKind::kTakenJe, 0, ibp_hi);
    std::cout << "  Baseline cliffs (0 filler, B[5] drops at): TAGE="
              << base_tage_cliff << " IndJmp=" << base_ibp_cliff
              << " IndCall=" << base_icall_cliff << "\n";
    for (const auto& t : kTypes) {
        const int tc =
            find_cliff(pmc_con, ProbeKind::kCondJe, t.kind, 16, base_hi);
        const int ic =
            find_cliff(pmc_ind, ProbeKind::kIndJmp, t.kind, 16, ibp_hi);
        std::cout << "  16x " << std::setw(12) << std::left << t.name << std::right
                  << ": TAGE_drop=" << std::setw(3) << tc
                  << " (shift=" << std::setw(3) << (base_tage_cliff - tc) << "/16)"
                  << " | IBP_drop=" << std::setw(3) << ic
                  << " (shift=" << std::setw(3) << (base_ibp_cliff - ic) << "/16)\n";
    }
}

// ============================================================================
// Suite 2: Poly (Per-Bit Lifetimes & Exact Cancellation Matrix for (B, T))
// ============================================================================

double measure_cancel_general(PmcSession& pmc, ProbeKind probe_kind,
                              uintptr_t va0, uintptr_t va1, size_t b0,
                              size_t b1, size_t t0_d0, size_t t1_d0,
                              int dist_d, size_t bm0, size_t bm1,
                              size_t tm0, size_t tm1, int repeats, int iters) {
    constexpr uintptr_t kMid0 = 0x22000000ULL;
    const uintptr_t kMid1 = kMid0 ^ (va0 ^ va1);
    constexpr uintptr_t kCommonVa = 0x28000000ULL;
    constexpr uintptr_t kDispatchVa = 0x28400000ULL;

    if (dist_d == 0) {
        const size_t slide = std::max(t0_d0, t1_d0) + 128ULL;
        return measure_dual_va(pmc, probe_kind, SrcOp::kDirJmp, va0, va1, b0,
                               b1, t0_d0, t1_d0, slide, 0, FillerKind::kTakenJe,
                               0, repeats, iters);
    }

    FixedPageMapper mapper;
    const size_t mid_slide = std::max(t0_d0, t1_d0) + 128ULL;
    const size_t final_slide = std::max(tm0, tm1) + 128ULL;
    const size_t base_mid_off =
        ((mid_slide + 512ULL + 0x1FFFULL) & ~size_t(0x1FFFULL)) + 0x2000ULL;
    const size_t m0_off = base_mid_off ^ bm0;
    const size_t m1_off = base_mid_off ^ bm1;

    build_src_pad_exact(mapper, va0, b0, kMid0 + t0_d0, SrcOp::kDirJmp);
    build_src_pad_exact(mapper, va1, b1, kMid1 + t1_d0, SrcOp::kDirJmp);

    auto build_mid = [&](uintptr_t mva, size_t branch_off, size_t entry_slide,
                         uintptr_t dst_va) {
        CodeBuffer body(branch_off + 256ULL);
        CodeEmitter me(body);
        emit_long_nops(me, entry_slide);
        emit_long_nops(me, mid_slide - entry_slide);
        me.align_to(64);
        emit_unrolled_taken_jcc(me, dist_d - 1);
        if (me.offset() > branch_off) {
            throw std::runtime_error("base_mid_off too small");
        }
        emit_long_nops(me, branch_off - me.offset());
        emit_cross_va_branch(me, mva, dst_va, 0);
        mapper.write_bytes(mva, body.data(), me.offset());
    };
    build_mid(kMid0, m0_off, t0_d0, kCommonVa + tm0);
    build_mid(kMid1, m1_off, t1_d0, kCommonVa + tm1);

    const bool start_outside =
        (probe_kind == ProbeKind::kIndJmp || probe_kind == ProbeKind::kIndCall);
    CodeBuffer comm(final_slide + 81920ULL);
    CodeEmitter ce(comm);
    const size_t lo_tm = std::min(tm0, tm1);
    const size_t hi_tm = std::max(tm0, tm1);
    emit_long_nops(ce, lo_tm);
    emit_long_nops(ce, hi_tm - lo_tm);
    emit_long_nops(ce, final_slide - hi_tm);
    if (probe_kind != ProbeKind::kCondJe) {
        align_probe_btb_disjoint(ce);
    }
    emit_isolated_probe_tail(ce, probe_kind, start_outside);
    mapper.write_bytes(kCommonVa, comm.data(), ce.offset());

    CodeBuffer disp(4096);
    CodeEmitter de(disp);
    emit_probe_prologue(de);
    if (start_outside) {
        emit_cpuid(de);
        for (uint8_t k = 0; k < 2; ++k) {
            emit_rdpmc_k(de, k);
            de.emit_u8(0x48);
            de.emit_u8(0x89);
            de.emit_u8(0x44);
            de.emit_u8(0x24);
            de.emit_u8(static_cast<uint8_t>(8U * k));
        }
        emit_cpuid(de);
    }
    de.emit_u8(0x49);
    de.emit_u8(0x83);
    de.emit_u8(0xFC);
    de.emit_u8(0x01);
    emit_cross_va_branch(de, kDispatchVa, va1, 1);
    emit_cross_va_branch(de, kDispatchVa, va0, 0);
    mapper.write_bytes(kDispatchVa, disp.data(), de.offset());
    mapper.finalize_rx();

    auto fn = reinterpret_cast<IsolatedFn>(kDispatchVa);
    return run_probe_fn(pmc, fn, repeats, iters);
}

void run_suite_poly(int core_id, int repeats, int iters) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    PmcSession pmc_ind(core_id,
                       arrow_lake::parse_counter_ids(is_atom ? "216,215" : "205,206"));
    PmcSession pmc_con(core_id,
                       arrow_lake::parse_counter_ids(is_atom ? "227,219" : "203,207"));

    constexpr uintptr_t kVa0 = 0x14000000ULL;
    constexpr size_t kScanOff = 4000ULL;

    int h_clean = 29;
    for (int h : {29, 28, 27, 26, 25, 24, 22, 20}) {
        const uintptr_t va1 = kVa0 ^ (1ULL << h);
        const double ri = measure_dual_va(
            pmc_ind, ProbeKind::kIndJmp, SrcOp::kDirJmp, kVa0, va1, kScanOff,
            kScanOff, 0, 0, 0, 0, FillerKind::kTakenJe, 0, 2, 400);
        const double rc = measure_dual_va(
            pmc_con, ProbeKind::kCondJe, SrcOp::kDirJmp, kVa0, va1, kScanOff,
            kScanOff, 0, 0, 0, 0, FillerKind::kTakenJe, 0, 2, 400);
        if (ri > 35.0 && rc > 35.0) {
            h_clean = h;
            break;
        }
    }
    const uintptr_t va1 = kVa0 ^ (1ULL << h_clean);

    auto test_b_single = [&](PmcSession& pm, ProbeKind pk, int bit_i, int dummy,
                             int it) {
        if (bit_i <= 12) {
            constexpr size_t b0 = 0x2000ULL;
            return measure_dual_va(pm, pk, SrcOp::kDirJmp, kVa0, va1, b0,
                                   b0 ^ (1ULL << bit_i), 0, 0, 0, dummy,
                                   FillerKind::kTakenJe, 0, 2, it);
        }
        return measure_dual_va(pm, pk, SrcOp::kDirJmp, kVa0,
                               va1 ^ (1ULL << bit_i), kScanOff, kScanOff, 0, 0,
                               0, dummy, FillerKind::kTakenJe, 0, 2, it);
    };

    // Collect active B[i] and T[j] separately for TAGE and IBP
    std::vector<int> b_tage, t_tage, b_ibp, t_ibp;
    const int fast_it = std::min(iters, 450);
    for (int i = 0; i <= 16; ++i) {
        if (test_b_single(pmc_con, ProbeKind::kCondJe, i, 0, fast_it) < 15.0) {
            b_tage.push_back(i);
        }
        if (test_b_single(pmc_ind, ProbeKind::kIndJmp, i, 0, fast_it) < 15.0) {
            b_ibp.push_back(i);
        }
    }
    const int max_t_poly = is_atom ? 8 : 20;
    for (int j = 0; j <= max_t_poly; ++j) {
        const int it = (j >= 18) ? std::min(fast_it, 250) : fast_it;
        if (measure_single_pc_target_bit(pmc_con, ProbeKind::kCondJe,
                                         SrcOp::kIndJmp, j, 0, 2, it) < 15.0) {
            t_tage.push_back(j);
        }
        if (measure_single_pc_target_bit(pmc_ind, ProbeKind::kIndJmp,
                                         SrcOp::kIndJmp, j, 0, 2, it) < 15.0) {
            t_ibp.push_back(j);
        }
    }

    auto analyze_phr = [&](const char* label, PmcSession& pm, ProbeKind pk,
                           const std::vector<int>& bs,
                           const std::vector<int>& ts, int max_l) {
        std::cout << "\n=== 2. PHR Polynomial & Lifetimes for " << label
                  << " (core=" << core_id << ", h_clean=" << h_clean << ") ===\n";
        std::cout << "  Active B bits:";
        for (int b : bs) {
            std::cout << " " << b;
        }
        std::cout << "\n  Active T bits:";
        for (int t : ts) {
            std::cout << " " << t;
        }
        std::cout << "\n\n  [A] Exact Single-Bit Lifetimes (first DummyBr causing miss >25%):\n";
        for (int b : bs) {
            int lo = 0, hi = max_l;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) / 2;
                const double r = test_b_single(pm, pk, b, mid, fast_it);
                if (r > 25.0) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            std::cout << "    B[" << std::setw(2) << b << "] drops at " << hi
                      << " (last_active=" << lo << ")\n";
        }
        for (int t : ts) {
            int lo = 0, hi = max_l;
            const int it = (t >= 18) ? std::min(fast_it, 250) : fast_it;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) / 2;
                const double r = measure_single_pc_target_bit(
                    pm, pk, SrcOp::kIndJmp, t, mid, 2, it);
                if (r > 25.0) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            std::cout << "    T[" << std::setw(2) << t << "] drops at " << hi
                      << " (last_active=" << lo << ")\n";
        }

        // Cross-cancellation restricted to compact bits <= 12 (keeps NOP pads <= 9 KiB!)
        std::vector<int> bs_lo, ts_lo;
        for (int b : bs) {
            if (b <= 12) {
                bs_lo.push_back(b);
            }
        }
        for (int t : ts) {
            if (t <= 12) {
                ts_lo.push_back(t);
            }
        }
        auto base_for_b = [](int) -> size_t {
            return 0x2000ULL;
        };

        std::cout << "\n  [B] Intra-Branch Collisions (d=0, misp >25%):\n";
        for (int b : bs_lo) {
            const size_t bz = base_for_b(b);
            for (int t : ts_lo) {
                const double r = measure_cancel_general(
                    pm, pk, kVa0, va1, bz, bz ^ (1ULL << b), 0, 1ULL << t, 0,
                    0, 0, 0, 0, 2, fast_it);
                if (r > 25.0) {
                    std::cout << "    d=0: B[" << std::setw(2) << b
                              << "] == T[" << std::setw(2) << t << "]  ("
                              << std::fixed << std::setprecision(1) << r
                              << "%)\n";
                }
            }
        }
        for (size_t i = 0; i < bs_lo.size(); ++i) {
            constexpr size_t bz = 0x2000ULL;
            for (size_t j = i + 1; j < bs_lo.size(); ++j) {
                const double r = measure_cancel_general(
                    pm, pk, kVa0, va1, bz,
                    bz ^ (1ULL << bs_lo[i]) ^ (1ULL << bs_lo[j]), 0, 0, 0,
                    0, 0, 0, 0, 2, fast_it);
                if (r > 25.0) {
                    std::cout << "    d=0: B[" << bs_lo[i] << "] == B["
                              << bs_lo[j] << "]  (" << std::fixed
                              << std::setprecision(1) << r << "%)\n";
                }
            }
        }
        for (size_t i = 0; i < ts_lo.size(); ++i) {
            for (size_t j = i + 1; j < ts_lo.size(); ++j) {
                const double r = measure_cancel_general(
                    pm, pk, kVa0, va1, kScanOff, kScanOff, 0,
                    (1ULL << ts_lo[i]) ^ (1ULL << ts_lo[j]), 0, 0, 0, 0, 0, 2,
                    fast_it);
                if (r > 25.0) {
                    std::cout << "    d=0: T[" << ts_lo[i] << "] == T["
                              << ts_lo[j] << "]  (" << std::fixed
                              << std::setprecision(1) << r << "%)\n";
                }
            }
        }

        std::cout << "\n  [C] Cross-Branch Cancellation Matrix (d=1..4, misp >25%):\n";
        for (int d : {1, 2, 3, 4}) {
            for (int b1 : bs_lo) {
                const size_t bz = base_for_b(b1);
                for (int b2 : bs_lo) {
                    if (b2 > 11) {
                        continue;
                    }
                    const double r = measure_cancel_general(
                        pm, pk, kVa0, va1, bz, bz ^ (1ULL << b1), 0, 0, d, 0,
                        1ULL << b2, 0, 0, 2, fast_it);
                    if (r > 25.0) {
                        std::cout << "    d=" << d << ": B[" << b1
                                  << "]@0 == B[" << b2 << "]@" << d << " ("
                                  << std::fixed << std::setprecision(1) << r
                                  << "%)\n";
                    }
                }
            }
            for (int t1 : ts_lo) {
                for (int t2 : ts_lo) {
                    const double r = measure_cancel_general(
                        pm, pk, kVa0, va1, kScanOff, kScanOff, 0, 1ULL << t1,
                        d, 0, 0, 0, 1ULL << t2, 2, fast_it);
                    if (r > 25.0) {
                        std::cout << "    d=" << d << ": T[" << t1
                                  << "]@0 == T[" << t2 << "]@" << d << " ("
                                  << std::fixed << std::setprecision(1) << r
                                  << "%)\n";
                    }
                }
            }
            for (int b1 : bs_lo) {
                const size_t bz = base_for_b(b1);
                for (int t2 : ts_lo) {
                    const double r = measure_cancel_general(
                        pm, pk, kVa0, va1, bz, bz ^ (1ULL << b1), 0, 0, d, 0,
                        0, 0, 1ULL << t2, 2, fast_it);
                    if (r > 25.0) {
                        std::cout << "    d=" << d << ": B[" << b1
                                  << "]@0 == T[" << t2 << "]@" << d << " ("
                                  << std::fixed << std::setprecision(1) << r
                                  << "%)\n";
                    }
                }
            }
            for (int t1 : ts_lo) {
                for (int b2 : bs_lo) {
                    if (b2 > 11) {
                        continue;
                    }
                    const double r = measure_cancel_general(
                        pm, pk, kVa0, va1, kScanOff, kScanOff, 0, 1ULL << t1,
                        d, 0, 1ULL << b2, 0, 0, 2, fast_it);
                    if (r > 25.0) {
                        std::cout << "    d=" << d << ": T[" << t1
                                  << "]@0 == B[" << b2 << "]@" << d << " ("
                                  << std::fixed << std::setprecision(1) << r
                                  << "%)\n";
                    }
                }
            }
        }
        (void)repeats;
    };

    analyze_phr("TAGE", pmc_con, ProbeKind::kCondJe, b_tage, t_tage,
                is_atom ? 180 : 210);
    analyze_phr("IBP", pmc_ind, ProbeKind::kIndJmp, b_ibp, t_ibp,
                is_atom ? 48 : 210);
}

// ============================================================================
// Suite 3: Tables (Local History / Bias SC / IMLI, TAGE & IBP Geometry)
// ============================================================================

using RandNoiseFn = void (*)(uint64_t outcome, uint64_t seed, uint64_t* deltas,
                             const uint32_t* hw_idx);

std::pair<std::unique_ptr<CodeBuffer>, RandNoiseFn>
build_rand_phr_probe(int noise_stages) {
    auto buf = std::make_unique<CodeBuffer>(static_cast<size_t>(noise_stages) * 96ULL + 8192ULL);
    CodeEmitter e(*buf);
    const size_t entry = e.offset();
    emit_probe_prologue(e);

    // r13 holds seed; mix via xorshift64 every 64 stages and pick taken branch
    // per bit without ever leaking outcome (r12) into the path!
    e.emit_u8(0x4C);
    e.emit_u8(0x89);
    e.emit_u8(0xE8);  // mov rax, r13
    for (int st = 0; st < noise_stages; ++st) {
        if ((st & 63) == 0) {
            // xorshift64(rax) using rcx:
            // mov rcx, rax; shl rcx, 13; xor rax, rcx
            e.emit_u8(0x48); e.emit_u8(0x89); e.emit_u8(0xC1);
            e.emit_u8(0x48); e.emit_u8(0xC1); e.emit_u8(0xE1); e.emit_u8(13);
            e.emit_u8(0x48); e.emit_u8(0x31); e.emit_u8(0xC8);
            // mov rcx, rax; shr rcx, 7; xor rax, rcx
            e.emit_u8(0x48); e.emit_u8(0x89); e.emit_u8(0xC1);
            e.emit_u8(0x48); e.emit_u8(0xC1); e.emit_u8(0xE9); e.emit_u8(7);
            e.emit_u8(0x48); e.emit_u8(0x31); e.emit_u8(0xC8);
            // mov rcx, rax; shl rcx, 17; xor rax, rcx
            e.emit_u8(0x48); e.emit_u8(0x89); e.emit_u8(0xC1);
            e.emit_u8(0x48); e.emit_u8(0xC1); e.emit_u8(0xE1); e.emit_u8(17);
            e.emit_u8(0x48); e.emit_u8(0x31); e.emit_u8(0xC8);
        }
        e.emit_u8(0xA8);
        e.emit_u8(0x01);  // test al, 1
        const size_t jnz_t = e.emit_jne_rel32_placeholder();
        e.emit_nops(16);
        const size_t jmp_j = e.emit_jmp_rel32_placeholder();
        e.emit_nops(16);
        e.patch_rel32(jnz_t, e.offset());
        e.emit_nops(16);
        e.patch_rel32(jmp_j, e.offset());
        e.emit_u8(0x48);
        e.emit_u8(0xD1);
        e.emit_u8(0xE8);  // shr rax, 1
    }

    emit_isolated_probe_tail(e, ProbeKind::kCondJe);
    buf->finalize_rx();
    return {std::move(buf), reinterpret_cast<RandNoiseFn>(e.ptr_at(entry))};
}

using PatFn = void (*)(uint64_t id_sel, const uint8_t* arr, uint64_t* deltas,
                       const uint32_t* hw_idx);

double measure_tage_table(PmcSession& pmc, int hist_len, int patterns_half,
                          int repeats, int iters) {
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
        outcomes[static_cast<size_t>(id * 2)] = b;
        outcomes[static_cast<size_t>(id * 2 + 1)] = static_cast<uint8_t>(1U - b);
    }

    CodeBuffer buf(512ULL * 1024ULL);
    CodeEmitter e(buf);
    const size_t entry = e.offset();
    emit_probe_prologue(e);
    emit_unrolled_taken_jcc(e, 240);

    // Bit 0 of r12 at distance hist_len
    e.emit_u8(0x4C);
    e.emit_u8(0x89);
    e.emit_u8(0xE2);  // mov rdx, r12
    e.emit_u8(0x48);
    e.emit_u8(0x83);
    e.emit_u8(0xE2);
    e.emit_u8(0x01);
    emit_sel_encoder(e);
    emit_unrolled_taken_jcc(e, filler);
    for (int b = 1; b <= k_bits; ++b) {
        e.emit_u8(0x49);
        e.emit_u8(0x0F);
        e.emit_u8(0xBA);
        e.emit_u8(0xE4);
        e.emit_u8(static_cast<uint8_t>(b));  // bt r12, b
        const size_t jc_p = e.offset();
        e.emit_u8(0x0F);
        e.emit_u8(0x82);
        e.emit_i32(0);
        e.emit_nops(32);
        const size_t jmp_j = e.emit_jmp_rel32_placeholder();
        e.emit_nops(32);
        e.patch_rel32(jc_p + 2ULL, e.offset());
        e.emit_nops(32);
        e.patch_rel32(jmp_j, e.offset());
        e.emit_nops(16);
    }

    // Load r12 = outcomes[r12] BEFORE isolated probe!
    e.emit_u8(0x47);
    e.emit_u8(0x0F);
    e.emit_u8(0xB6);
    e.emit_u8(0x64);
    e.emit_u8(0x25);
    e.emit_u8(0x00);  // movzx r12d, byte ptr [r13 + r12 + 0]

    emit_isolated_probe_tail(e, ProbeKind::kCondJe);
    buf.finalize_rx();

    auto fn = reinterpret_cast<PatFn>(e.ptr_at(entry));
    uint64_t deltas[3]{};
    const int train_r = std::max(4, 1600 / total_patterns);
    for (int tr = 0; tr < train_r; ++tr) {
        for (int p = 0; p < total_patterns; ++p) {
            fn(static_cast<uint64_t>(p), outcomes.data(), deltas,
               pmc.hw_indices());
        }
    }
    uint64_t sum_con = 0, sum_misp = 0;
    const int sweep_r =
        std::max(2, std::min(repeats * iters / total_patterns, 120));
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (int sr = 0; sr < sweep_r; ++sr) {
        for (int s = 0; s < total_patterns; ++s) {
            const uint64_t p =
                (xorshift64(rng) >> 32) % static_cast<uint64_t>(total_patterns);
            arrow_lake::mfence();
            fn(p, outcomes.data(), deltas, pmc.hw_indices());
            sum_con += deltas[1] & pmc.counter_mask();
            sum_misp += deltas[2] & pmc.counter_mask();
        }
    }
    return (sum_con > 0) ? (100.0 * static_cast<double>(sum_misp) / sum_con)
                         : 0.0;
}

double measure_ibp_hist_patterns(PmcSession& pmc, bool use_ind_call,
                                 int hist_len, int num_patterns, int repeats,
                                 int iters) {
    int k_bits = 1;
    while ((1 << k_bits) < num_patterns) {
        ++k_bits;
    }
    const int filler = std::max(0, hist_len - k_bits);
    std::vector<uint8_t> targets(static_cast<size_t>(num_patterns), 0);
    for (int id = 0; id < num_patterns; ++id) {
        uint64_t x = static_cast<uint64_t>(id) * 0x9E3779B97F4A7C15ULL + 1ULL;
        x ^= x >> 30;
        targets[static_cast<size_t>(id)] = static_cast<uint8_t>(x & 1ULL);
    }

    CodeBuffer buf(512ULL * 1024ULL);
    CodeEmitter e(buf);
    const size_t entry = e.offset();
    emit_probe_prologue(e);
    emit_unrolled_taken_jcc(e, 240);

    // Encode r12 (id) bits at distance hist_len down to k_bits..0
    // Place earliest bit (b=0) first, followed by filler, then remaining bits
    for (int b = 0; b < k_bits; ++b) {
        e.emit_u8(0x49);
        e.emit_u8(0x0F);
        e.emit_u8(0xBA);
        e.emit_u8(0xE4);
        e.emit_u8(static_cast<uint8_t>(b));  // bt r12, b
        const size_t jc_b = e.offset();
        e.emit_u8(0x0F);
        e.emit_u8(0x82);
        e.emit_i32(0);
        e.emit_nops(32);
        const size_t jmp_j = e.emit_jmp_rel32_placeholder();
        e.emit_nops(32);
        e.patch_rel32(jc_b + 2ULL, e.offset());
        e.emit_nops(32);
        e.patch_rel32(jmp_j, e.offset());
        e.emit_nops(16);
        if (b == 0 && filler > 0) {
            emit_unrolled_taken_jcc(e, filler);
        }
    }

    // Load r12 = targets[r12] BEFORE isolated indirect probe
    e.emit_u8(0x47);
    e.emit_u8(0x0F);
    e.emit_u8(0xB6);
    e.emit_u8(0x64);
    e.emit_u8(0x25);
    e.emit_u8(0x00);

    emit_isolated_probe_tail(
        e, use_ind_call ? ProbeKind::kIndCall : ProbeKind::kIndJmp);
    buf.finalize_rx();

    auto fn = reinterpret_cast<PatFn>(e.ptr_at(entry));
    uint64_t deltas[3]{};
    const int train_r = std::max(4, 1600 / num_patterns);
    for (int tr = 0; tr < train_r; ++tr) {
        for (int p = 0; p < num_patterns; ++p) {
            fn(static_cast<uint64_t>(p), targets.data(), deltas,
               pmc.hw_indices());
        }
    }
    uint64_t sum_ind = 0, sum_misp = 0;
    const int sweep_r =
        std::max(2, std::min(repeats * iters / num_patterns, 120));
    uint64_t rng = 0x123456789ABCDEFULL;
    for (int sr = 0; sr < sweep_r; ++sr) {
        for (int s = 0; s < num_patterns; ++s) {
            const uint64_t p =
                (xorshift64(rng) >> 32) % static_cast<uint64_t>(num_patterns);
            arrow_lake::mfence();
            fn(p, targets.data(), deltas, pmc.hw_indices());
            sum_ind += deltas[1] & pmc.counter_mask();
            sum_misp += deltas[2] & pmc.counter_mask();
        }
    }
    return (sum_ind > 0) ? (100.0 * static_cast<double>(sum_misp) / sum_ind)
                         : 0.0;
}

void run_suite_tables(int core_id, int repeats, int iters) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    PmcSession pmc_con(core_id,
                       arrow_lake::parse_counter_ids(is_atom ? "227,219" : "203,207"));
    PmcSession pmc_ind(core_id,
                       arrow_lake::parse_counter_ids(is_atom ? "216,215" : "205,206"));

    // --- 3A. Local History, Bias SC, & IMLI under 256-stage RANDOMIZED PHR ---
    std::cout << "\n=== 3A-1. Per-PC Local History Test (256 random PHR branches before every probe, core="
              << core_id << ") ===\n";
    auto [rand_buf, rand_fn] = build_rand_phr_probe(256);
    uint64_t deltas[3]{};

    auto eval_pattern = [&](const std::vector<uint8_t>& pat, const char* label) {
        uint64_t rng = 0x9E3779B97F4A7C15ULL;
        const size_t P = pat.size();
        for (size_t w = 0; w < 256; ++w) {
            rand_fn(pat[w % P], xorshift64(rng), deltas, pmc_con.hw_indices());
        }
        uint64_t c = 0, m = 0;
        const size_t total_evals = static_cast<size_t>(iters) * 3ULL;
        for (size_t i = 0; i < total_evals; ++i) {
            rand_fn(pat[i % P], xorshift64(rng), deltas, pmc_con.hw_indices());
            c += deltas[1] & pmc_con.counter_mask();
            m += deltas[2] & pmc_con.counter_mask();
        }
        const double rate = (c > 0) ? (100.0 * static_cast<double>(m) / c) : 0.0;
        std::cout << "  " << std::setw(20) << std::left << label << std::right
                  << " Misp=" << std::fixed << std::setprecision(2) << rate << "%\n";
    };

    // Balanced 50/50 patterns of length k = 2, 4, 6, 8, 10, 12, 16, 20
    eval_pattern({1, 0}, "Period 2  (10)");
    eval_pattern({1, 1, 0, 0}, "Period 4  (1100)");
    eval_pattern({1, 1, 0, 1, 0, 0}, "Period 6  (110100)");
    eval_pattern({1, 1, 1, 0, 1, 0, 0, 0}, "Period 8  (balanced)");
    eval_pattern({1, 1, 1, 1, 0, 0, 1, 0, 0, 0}, "Period 10 (balanced)");
    eval_pattern({1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0}, "Period 12 (balanced)");
    eval_pattern({1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0}, "Period 14 (balanced)");
    eval_pattern({1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0}, "Period 16 (balanced)");
    eval_pattern({1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0}, "Period 20 (balanced)");

    std::cout << "\n=== 3A-2. Bias Statistical Corrector (SC) Test (256 random PHR branches, core="
              << core_id << ") ===\n";
    for (int pct_taken : {50, 75, 85, 90, 95, 98}) {
        uint64_t rng = 0x12345678ABCDEF01ULL ^ static_cast<uint64_t>(pct_taken);
        for (int w = 0; w < 256; ++w) {
            const uint64_t bit = ((xorshift64(rng) % 100ULL) < static_cast<uint64_t>(pct_taken)) ? 1ULL : 0ULL;
            rand_fn(bit, xorshift64(rng), deltas, pmc_con.hw_indices());
        }
        uint64_t c = 0, m = 0;
        const int evals = iters * 3;
        for (int i = 0; i < evals; ++i) {
            const uint64_t bit = ((xorshift64(rng) % 100ULL) < static_cast<uint64_t>(pct_taken)) ? 1ULL : 0ULL;
            rand_fn(bit, xorshift64(rng), deltas, pmc_con.hw_indices());
            c += deltas[1] & pmc_con.counter_mask();
            m += deltas[2] & pmc_con.counter_mask();
        }
        const double rate = (c > 0) ? (100.0 * static_cast<double>(m) / c) : 0.0;
        std::cout << "  Biased p=" << std::setw(2) << pct_taken
                  << "% -> Ideal=" << std::setw(5) << (100 - pct_taken)
                  << ".00% | HW_Misp=" << std::fixed << std::setprecision(2)
                  << rate << "%\n";
    }

    // --- 3A-3. Genuine Innermost Loop Iteration (IMLI) Test ---
    // Put a real backward conditional loop (for j = J down to 1) whose body executes
    // 256 random PHR branches, followed by probe branch P depending ONLY on (j % 4 == 0)
    // vs (j > J/2) when loop resets repeatedly. Wait: using a fixed long pattern (J=32,
    // half < 16 -> long period 32 beyond local history!) cleanly separates IMLI from local hist!
    {
        std::vector<uint8_t> imli_like(32, 0);
        for (int j = 0; j < 16; ++j) {
            imli_like[static_cast<size_t>(j)] = 1;
        }
        std::cout << "\n=== 3A-3. Period-32 Half-Loop (beyond local hist, checks SC/IMLI vs Local, core="
                  << core_id << ") ===\n";
        eval_pattern(imli_like, "Period 32 (16x1,16x0)");
    }

    // --- 3B. TAGE Bank History Lengths & Capacity ---
    std::cout << "\n=== 3B. TAGE Capacity vs History L (core=" << core_id << ") ===\n"
              << std::setw(6) << "L" << " | " << std::setw(8) << "P=16"
              << std::setw(8) << "P=64" << std::setw(8) << "P=256"
              << std::setw(8) << "P=512" << std::setw(8) << "P=1024"
              << std::setw(8) << "P=2048" << std::setw(8) << "P=4096\n";
    for (int l : {4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 168, 180, 194}) {
        std::cout << std::setw(6) << l << " | ";
        for (int ph : {8, 32, 128, 256, 512, 1024, 2048}) {
            const double r =
                measure_tage_table(pmc_con, l, ph, 2, std::min(iters, 500));
            std::cout << std::setw(7) << std::fixed << std::setprecision(1) << r
                      << "%";
        }
        std::cout << "\n";
    }

    // --- 3C. IBP History Lengths & Capacity (IndJmp vs IndCall) ---
    std::cout << "\n=== 3C. IBP Capacity vs History L (IndJmp & IndCall, core="
              << core_id << ") ===\n"
              << std::setw(6) << "L" << " | " << std::setw(8) << "Jmp-P16"
              << std::setw(8) << "Jmp-P64" << std::setw(8) << "Jmp-256"
              << std::setw(8) << "Jmp-1K" << std::setw(9) << "Call-P16"
              << std::setw(9) << "Call-P64" << std::setw(9) << "Call-256\n";
    for (int l : {2, 4, 8, 16, 24, 32, 34, 48, 64, 96, 128, 160, 194}) {
        std::cout << std::setw(6) << l << " | ";
        for (int p : {16, 64, 256, 1024}) {
            const double r = measure_ibp_hist_patterns(
                pmc_ind, false, l, p, 2, std::min(iters, 500));
            std::cout << std::setw(7) << std::fixed << std::setprecision(1) << r
                      << "%";
        }
        for (int p : {16, 64, 256}) {
            const double r = measure_ibp_hist_patterns(
                pmc_ind, true, l, p, 2, std::min(iters, 500));
            std::cout << std::setw(8) << std::fixed << std::setprecision(1) << r
                      << "%";
        }
        std::cout << "\n";
    }
    (void)repeats;
}

// ============================================================================
// Suite 4: Decomposed mixed_real on Real Silicon (flushed per pass!)
// ============================================================================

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

__attribute__((noinline))
uint64_t run_mixed_part(int iters, uint64_t& rng, MixedPart part) {
    static const OpAdd op0;
    static const OpXorRot op1;
    static const OpBranchy op2;
    static const OpLoop op3;
    const Evaluator* ops[4] = {&op0, &op1, &op2, &op3};

    std::array<uint32_t, 64> sorted{};
    for (size_t i = 0; i < sorted.size(); ++i) {
        sorted[i] = static_cast<uint32_t>(i * 19U + 7U);
    }

    uint64_t acc = 0x123456789ABCDEF0ULL;
    uint32_t fsm = 0;
    for (int i = 0; i < iters; ++i) {
        const uint64_t r = xorshift64(rng);
        if (part == MixedPart::kIndir || part == MixedPart::kFull) {
            fsm = (fsm * 3U + ((r & 7ULL) == 0ULL ? 1U : 0U) + 1U) & 7U;
            const size_t op_idx = (fsm + static_cast<uint32_t>(i & 3)) & 3ULL;
            acc ^= ops[op_idx]->eval(acc, r);
        }
        if (part == MixedPart::kBsearch || part == MixedPart::kFull) {
            const uint32_t pat =
                ((i & 15) * 73U + static_cast<uint32_t>((r & 31ULL) * 3U)) % 1200U;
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
        if (part == MixedPart::kRec || part == MixedPart::kFull) {
            if ((i & 7) == 0) {
                const int d = 6 + static_cast<int>((r ^ (r >> 5)) & 15ULL);
                acc ^= recursive_combine(d, r);
            }
        }
    }
    return acc;
}

using FlushFn = uint64_t (*)(uint64_t);

std::pair<std::unique_ptr<CodeBuffer>, FlushFn> build_bpu_thrash_flush() {
    // 16384 distinct taken branches @ 16B stride to flush L0/L1/L2 BTB
    constexpr int kBranches = 16384;
    auto buf = std::make_unique<CodeBuffer>(static_cast<size_t>(kBranches + 4) * 16ULL);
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
    e.emit_u8(0xF8);  // mov rax, rdi
    e.emit_ret();
    buf->finalize_rx();
    return {std::move(buf), reinterpret_cast<FlushFn>(e.ptr_at(entry))};
}

__attribute__((noinline))
uint64_t flush_rec_rsb(int d, uint64_t s) {
    if (d <= 0) {
        return s ^ 0xA5A5ULL;
    }
    return flush_rec_rsb(d - 1, s * 6364136223846793005ULL + 1ULL) + 1ULL;
}

__attribute__((noinline))
uint64_t flush_tables_full(FlushFn btb_flush_fn) {
    uint64_t acc = btb_flush_fn(1ULL);
    static const OpAdd f0;
    static const OpXorRot f1;
    static const OpBranchy f2;
    static const OpLoop f3;
    const Evaluator* fops[4] = {&f0, &f1, &f2, &f3};
    uint64_t rng = 0x5555AAAA12345678ULL;
    for (int i = 0; i < 1024; ++i) {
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

void run_suite_mixed_iso(int core_id, int roi_iters) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    auto [flush_buf, flush_fn] = build_bpu_thrash_flush();
    (void)flush_buf;

    const struct {
        const char* name;
        MixedPart part;
    } kParts[] = {
        {"mixed_indir", MixedPart::kIndir},
        {"mixed_bsearch", MixedPart::kBsearch},
        {"mixed_rec", MixedPart::kRec},
        {"mixed_full", MixedPart::kFull},
    };

    std::cout << "\n=== 4. Decomposed mixed_real on Real Silicon (full-BPU flush + single-pass 4-PMC, iters="
              << roi_iters << ", core=" << core_id << ") ===\n";

    for (const auto& p : kParts) {
        uint64_t insts = 0, cond = 0, cond_m = 0, ind = 0, ind_m = 0;
        uint64_t ret = 0, ret_m = 0, br = 0, all_m = 0;

        auto do_pass4 = [&](PmcSession* pmc,
                            std::array<uint64_t, 4>& outs,
                            FixedInstCounter* ic, uint64_t& o_inst) {
            g_sink ^= flush_tables_full(flush_fn);
            uint64_t wr = 0x9E3779B97F4A7C15ULL;
            g_sink ^= run_mixed_part(200, wr, p.part);
            uint64_t rr = 0xCAFEBABEDEADBEEFULL;
            const uint64_t i0 = ic ? ic->read() : 0;
            if (pmc) {
                const PmcSample s0 = pmc->sample_start();
                g_sink ^= run_mixed_part(roi_iters, rr, p.part);
                const PmcSample d = pmc->sample_end(s0);
                for (size_t k = 0; k < 4; ++k) {
                    outs[k] = d.counters[k];
                }
            } else {
                g_sink ^= run_mixed_part(roi_iters, rr, p.part);
            }
            const uint64_t i1 = ic ? ic->read() : 0;
            if (ic && i1 >= i0) {
                o_inst = i1 - i0;
            }
        };

        {
            PmcSession pin(core_id, {100});
            (void)pin;
            FixedInstCounter ic(core_id);
            std::array<uint64_t, 4> dummy{};
            do_pass4(nullptr, dummy, &ic, insts);
        }
        {
            // Simultaneous mispredictions: BrMispCon, BrMispInd, RetMis, BrMisAll
            PmcSession pm_misp(core_id, arrow_lake::parse_counter_ids(
                                            is_atom ? "219,215,230,220"
                                                    : "207,206,214,210"));
            std::array<uint64_t, 4> misp_outs{};
            uint64_t dummy_i = 0;
            do_pass4(&pm_misp, misp_outs, nullptr, dummy_i);
            cond_m = misp_outs[0];
            ind_m = misp_outs[1];
            ret_m = misp_outs[2];
            all_m = misp_outs[3];
        }
        {
            // Simultaneous retired branch counts: BrCond, BrIndir, BrRet, BrRetired
            PmcSession pm_cnt(core_id, arrow_lake::parse_counter_ids(
                                           is_atom ? "227,216,229,221"
                                                   : "203,205,228,204"));
            std::array<uint64_t, 4> cnt_outs{};
            uint64_t dummy_i = 0;
            do_pass4(&pm_cnt, cnt_outs, nullptr, dummy_i);
            cond = cnt_outs[0];
            ind = cnt_outs[1];
            ret = cnt_outs[2];
            br = cnt_outs[3];
        }

        const double tot_p = br > 0 ? 100.0 * all_m / br : 0.0;
        const double mpki = insts > 0 ? 1000.0 * all_m / insts : 0.0;
        const double cp = cond > 0 ? 100.0 * cond_m / cond : 0.0;
        const double ip = ind > 0 ? 100.0 * ind_m / ind : 0.0;
        const double rtp = ret > 0 ? 100.0 * ret_m / ret : 0.0;
        std::cout << "  " << std::setw(14) << std::left << p.name << std::right
                  << " insts=" << insts << " | br=" << all_m << "/" << br
                  << " (" << std::fixed << std::setprecision(3) << tot_p
                  << "%) MPKI=" << mpki << " | cond=" << cond_m << "/" << cond
                  << " (" << cp << "%) | indir=" << ind_m << "/" << ind << " ("
                  << ip << "%) | ret=" << ret_m << "/" << ret << " (" << rtp
                  << "%) | sumParts=" << (cond_m + ind_m + ret_m) << "\n";
    }
}

void run_suite_phr_exact(int core_id, int iters) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    PmcSession pmc_con(core_id,
                       arrow_lake::parse_counter_ids(is_atom ? "227,219" : "203,207"));
    constexpr uintptr_t kVa0 = 0x14000000ULL;
    constexpr uintptr_t va1 = kVa0 ^ (1ULL << 29);
    const int fit = std::min(iters, 450);

    std::cout << "\n=== E1. Straight-Line NOP Bytes PHR Shift Quantum on TAGE (core="
              << core_id << ") ===\n";
    for (int extra_bytes : {0, 128, 256, 512, 1024, 2048, 4096, 8192, 16384}) {
        // Measure B[5] lifetime when dummy_br=d and extra_bytes straight-line NOPs follow b0
        // Note: dummy_br * 16 bytes is AFTER extra_bytes in t_slide_end!
        int lo = 100, hi = 210;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) / 2;
            const double r = measure_dual_va(
                pmc_con, ProbeKind::kCondJe, SrcOp::kDirJe, kVa0, va1,
                0x1000ULL, 0x1000ULL ^ (1ULL << 5), 0, 0,
                static_cast<size_t>(extra_bytes), mid, FillerKind::kTakenJe, 0,
                2, fit);
            if (r > 25.0) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        std::cout << "  extra_nops=" << std::setw(5) << extra_bytes
                  << "B -> B[5] drops at " << hi << " (last_active=" << lo
                  << ")\n";
    }

    if (is_atom) {
        std::cout << "\n=== E3. Skymont EndIP Verification (d=0 multi-bit cancel, core=8) ===\n";
        // DirJmp (5B): 0x2000+5=0x2005 vs 0x2004+5=0x2009 -> EndIP diff = 0b1100 -> PHR bits [1:0] == T[1:0]
        const double dj_single = measure_cancel_general(
            pmc_con, ProbeKind::kCondJe, kVa0, va1, 0x2000ULL,
            0x2000ULL ^ (1ULL << 2), 0, 1ULL << 0, 0, 0, 0, 0, 0, 2, fit);
        const double dj_endip = measure_cancel_general(
            pmc_con, ProbeKind::kCondJe, kVa0, va1, 0x2000ULL,
            0x2000ULL ^ (1ULL << 2), 0, (1ULL << 0) ^ (1ULL << 1), 0, 0, 0, 0,
            0, 2, fit);
        // DirJe (6B): 0x2000+6=0x2006 vs 0x2004+6=0x200A -> EndIP diff = 0b1100 -> T[1:0]
        const double je_endip = measure_dual_va(
            pmc_con, ProbeKind::kCondJe, SrcOp::kDirJe, kVa0, va1, 0x2000ULL,
            0x2000ULL ^ (1ULL << 2), 0, (1ULL << 0) ^ (1ULL << 1), 64, 0,
            FillerKind::kTakenJe, 0, 2, fit);
        // DirJmp (5B) with base 0x2001 (0x2001+5=0x2006 vs 0x2005+5=0x200A -> diff = 0b1100) vs base 0x2003 (0x2008 vs 0x200C -> diff = 0b0100 ONLY!)
        const double dj_0x2003_t0 = measure_cancel_general(
            pmc_con, ProbeKind::kCondJe, kVa0, va1, 0x2003ULL,
            0x2003ULL ^ (1ULL << 2), 0, 1ULL << 0, 0, 0, 0, 0, 0, 2, fit);
        std::cout << "  DirJmp(0x2000) B[2]^T[0]      = " << std::fixed
                  << std::setprecision(2) << dj_single << "%\n"
                  << "  DirJmp(0x2000) B[2]^T[0]^T[1] = " << dj_endip << "% (LastByteIP match if ~50%)\n"
                  << "  DirJe (0x2000) B[2]^T[0]^T[1] = " << je_endip << "% (LastByteIP match if ~50%)\n"
                  << "  DirJmp(0x2003) B[2]^T[0]      = " << dj_0x2003_t0 << "% (LastByte 0x2007^0x200B=0xC -> needs T[0]^T[1])\n";
    }
}

void run_suite_dynamics(int core_id, int iters) {
    (void)iters;
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    auto [flush_buf, flush_fn] = build_bpu_thrash_flush();
    (void)flush_buf;

    // ------------------------------------------------------------------------
    // 4A. Constant-target indirect call misprediction trigger
    // ------------------------------------------------------------------------
    std::cout << "\n=== 4A. Constant-Target Indirect Call Probe (20k iters, core="
              << core_id << ") ===\n";
    {
        using CalleeFn = uint64_t (*)(uint64_t);
        auto make_callee = [&](void* fixed_va, int k_branches, bool rand_cond,
                               bool alt_indir) -> std::pair<void*, size_t> {
            constexpr size_t kSz = 16384ULL;
            void* mem = mmap(fixed_va, kSz, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS |
                                 (fixed_va ? MAP_FIXED_NOREPLACE : 0),
                             -1, 0);
            if (mem == MAP_FAILED) {
                return {nullptr, 0};
            }
            auto* b = static_cast<uint8_t*>(mem);
            size_t off = 0;
            // rdi carries random seed bit; rax starts at rdi
            b[off++] = 0x48;
            b[off++] = 0x89;
            b[off++] = 0xF8;  // mov rax, rdi
            if (k_branches > 0) {
                b[off++] = 0x31;
                b[off++] = 0xC9;  // xor ecx, ecx
                for (int i = 0; i < k_branches; ++i) {
                    // je +4 (always taken since xor ecx,ecx set ZF=1 before loop)
                    b[off++] = 0x74;
                    b[off++] = 0x02;
                    b[off++] = 0x90;
                    b[off++] = 0x90;
                }
            }
            if (rand_cond) {
                // test dil, 1; je +5
                b[off++] = 0x40;
                b[off++] = 0xF6;
                b[off++] = 0xC7;
                b[off++] = 0x01;
                b[off++] = 0x74;
                b[off++] = 0x04;
                b[off++] = 0x48;
                b[off++] = 0xFF;
                b[off++] = 0xC0;
                b[off++] = 0x90;
            }
            if (alt_indir) {
                // lea r11, [rip+13]; lea r9, [rip+14]; test dil,1; cmove r11,r9; jmp r11
                // Use 4-byte rip-relative: lea r11, [rip + 15]; lea r9, [rip + 16]
                // Offset from end of 7B insn:
                // lea r11 (7) + lea r9 (7) + test dil,1 (4) + cmove r11,r9 (4) + jmp r11 (3)
                // -> landing 0 (2x nop) is at +18 from lea r11; landing 1 is at +13 from lea r9
                b[off++] = 0x4C;
                b[off++] = 0x8D;
                b[off++] = 0x1D;
                int32_t d1 = 18;
                std::memcpy(b + off, &d1, 4);
                off += 4;
                b[off++] = 0x4C;
                b[off++] = 0x8D;
                b[off++] = 0x0D;
                int32_t d2 = 13;
                std::memcpy(b + off, &d2, 4);
                off += 4;
                b[off++] = 0x40;
                b[off++] = 0xF6;
                b[off++] = 0xC7;
                b[off++] = 0x01;
                b[off++] = 0x4D;
                b[off++] = 0x0F;
                b[off++] = 0x44;
                b[off++] = 0xD9;  // cmove r11, r9
                b[off++] = 0x41;
                b[off++] = 0xFF;
                b[off++] = 0xE3;  // jmp r11
                b[off++] = 0x90;
                b[off++] = 0x90;
                b[off++] = 0x48;
                b[off++] = 0xFF;
                b[off++] = 0xC0;
            }
            b[off++] = 0x48;
            b[off++] = 0x83;
            b[off++] = 0xC0;
            b[off++] = 0x01;  // add rax, 1
            b[off++] = 0xC3;  // ret
            mprotect(mem, kSz, PROT_READ | PROT_EXEC);
            return {mem, kSz};
        };

        // Build caller via CodeBuffer and map near callees relative to it
        auto make_caller = [&](bool mem_indirect)
            -> std::pair<std::unique_ptr<CodeBuffer>, uint64_t (*)(CalleeFn, int)> {
            auto buf = std::make_unique<CodeBuffer>(4096ULL);
            CodeEmitter e(*buf);
            const size_t entry = e.offset();
            // rdi = CalleeFn f, esi = iters
            // push rbx; push r12; push r13; sub rsp, 16; mov [rsp], rdi
            e.emit_u8(0x53);
            e.emit_u8(0x41);
            e.emit_u8(0x54);
            e.emit_u8(0x41);
            e.emit_u8(0x55);
            e.emit_u8(0x48);
            e.emit_u8(0x83);
            e.emit_u8(0xEC);
            e.emit_u8(0x10);
            e.emit_u8(0x48);
            e.emit_u8(0x89);
            e.emit_u8(0x3C);
            e.emit_u8(0x24);  // mov [rsp], rdi
            e.emit_u8(0x49);
            e.emit_u8(0x89);
            e.emit_u8(0xFC);  // mov r12, rdi (callee ptr)
            e.emit_u8(0x89);
            e.emit_u8(0xF3);  // mov ebx, esi (iters)
            // mov r13, 0x123456789ABCDEFULL (rng)
            e.emit_u8(0x49);
            e.emit_u8(0xBD);
            uint64_t seed = 0x123456789ABCDEFULL;
            for (int i = 0; i < 8; ++i) {
                e.emit_u8(static_cast<uint8_t>((seed >> (8 * i)) & 0xFF));
            }
            e.align_to(16);
            const size_t loop = e.offset();
            // xorshift64(r13) simplified LCG: r13 = r13 * 0x41C64E6D + 12345
            e.emit_u8(0x4D);
            e.emit_u8(0x69);
            e.emit_u8(0xED);
            e.emit_i32(0x41C64E6D);
            e.emit_u8(0x49);
            e.emit_u8(0x81);
            e.emit_u8(0xC5);
            e.emit_i32(12345);
            e.emit_u8(0x4C);
            e.emit_u8(0x89);
            e.emit_u8(0xEF);  // mov rdi, r13
            e.emit_u8(0x48);
            e.emit_u8(0xC1);
            e.emit_u8(0xEF);
            e.emit_u8(0x10);  // shr rdi, 16
            if (mem_indirect) {
                // call qword ptr [rsp]
                e.emit_u8(0xFF);
                e.emit_u8(0x14);
                e.emit_u8(0x24);
            } else {
                // mov rax, r12; call rax
                e.emit_u8(0x4C);
                e.emit_u8(0x89);
                e.emit_u8(0xE0);
                e.emit_u8(0xFF);
                e.emit_u8(0xD0);
            }
            e.emit_u8(0x49);
            e.emit_u8(0x01);
            e.emit_u8(0xC5);  // add r13, rax
            e.emit_u8(0xFF);
            e.emit_u8(0xCB);  // dec ebx
            const size_t jnz = e.emit_jne_rel32_placeholder();
            e.patch_rel32(jnz, loop);
            e.emit_u8(0x4C);
            e.emit_u8(0x89);
            e.emit_u8(0xE8);  // mov rax, r13
            e.emit_u8(0x48);
            e.emit_u8(0x83);
            e.emit_u8(0xC4);
            e.emit_u8(0x10);
            e.emit_u8(0x41);
            e.emit_u8(0x5D);
            e.emit_u8(0x41);
            e.emit_u8(0x5C);
            e.emit_u8(0x5B);
            e.emit_ret();
            buf->finalize_rx();
            using RunFn = uint64_t (*)(CalleeFn, int);
            return {std::move(buf), reinterpret_cast<RunFn>(e.ptr_at(entry))};
        };

        auto [cbuf_reg, caller_reg] = make_caller(false);
        auto [cbuf_mem, caller_mem] = make_caller(true);
        (void)cbuf_reg;
        (void)cbuf_mem;

        const uintptr_t near_base =
            (cbuf_reg->base_addr() + 0x100000ULL) & ~uintptr_t(0xFFFULL);
        struct Case4A {
            const char* label;
            void* fixed_va;
            int k_br;
            bool rand_cond;
            bool alt_indir;
            bool mem_ind;
        } cases[] = {
            {"near_call_reg_K0", reinterpret_cast<void*>(near_base + 0x10000ULL), 0, false, false, false},
            {"far_mmap_reg_K0", reinterpret_cast<void*>(0x3F0010000000ULL), 0, false, false, false},
            {"far_hi44_reg_K0", reinterpret_cast<void*>(0x5A0010000000ULL), 0, false, false, false},
            {"near_call_mem_K0", reinterpret_cast<void*>(near_base + 0x20000ULL), 0, false, false, true},
            {"near_reg_K20", reinterpret_cast<void*>(near_base + 0x30000ULL), 20, false, false, false},
            {"near_reg_K64", reinterpret_cast<void*>(near_base + 0x40000ULL), 64, false, false, false},
            {"near_reg_K256", reinterpret_cast<void*>(near_base + 0x50000ULL), 256, false, false, false},
            {"near_reg_K400", reinterpret_cast<void*>(near_base + 0x60000ULL), 400, false, false, false},
            {"near_reg_randCond", reinterpret_cast<void*>(near_base + 0x70000ULL), 4, true, false, false},
            {"near_reg_altIndir", reinterpret_cast<void*>(near_base + 0x80000ULL), 4, false, true, false},
            {"far_reg_K256", reinterpret_cast<void*>(0x3F0020000000ULL), 256, false, false, false},
            {"far_reg_randCond", reinterpret_cast<void*>(0x3F0030000000ULL), 4, true, false, false},
            {"far_mem_K0", reinterpret_cast<void*>(0x3F0040000000ULL), 0, false, false, true},
            {"far_mem_K400", reinterpret_cast<void*>(0x3F0050000000ULL), 400, false, false, true},
        };

        PmcSession pmc(core_id,
                       arrow_lake::parse_counter_ids(
                           is_atom ? "216,215,230,212" : "205,206,213,211"));
        for (const auto& c : cases) {
            auto [mem, sz] = make_callee(c.fixed_va, c.k_br, c.rand_cond, c.alt_indir);
            if (!mem) {
                std::cout << "  " << c.label << " [mmap skipped]\n";
                continue;
            }
            auto fn_callee = reinterpret_cast<CalleeFn>(mem);
            auto run_fn = c.mem_ind ? caller_mem : caller_reg;
            g_sink ^= flush_tables_full(flush_fn);
            g_sink ^= run_fn(fn_callee, 100);
            const PmcSample s0 = pmc.sample_start();
            g_sink ^= run_fn(fn_callee, 20000);
            const PmcSample d = pmc.sample_end(s0);
            std::cout << "  " << std::setw(20) << std::left << c.label
                      << std::right << " ind=" << d.counters[0]
                      << " indMisp=" << d.counters[1] << " ("
                      << std::fixed << std::setprecision(2)
                      << (d.counters[0] > 0 ? 100.0 * d.counters[1] / d.counters[0] : 0.0)
                      << "%)"
                      << (is_atom ? " retMisp=" : " callMisp=") << d.counters[2]
                      << " baClear=" << d.counters[3] << "\n";
            munmap(mem, sz);
        }
    }

    // ------------------------------------------------------------------------
    // 4B-1 & 4B-2. TAGE Counter Hysteresis & Cold-Start Learning Rate
    // ------------------------------------------------------------------------
    std::cout << "\n=== 4B-1. TAGE Counter Hysteresis under Fixed PHR (core="
              << core_id << ") ===\n";
    {
        PmcSession pmc_con(core_id,
                           arrow_lake::parse_counter_ids(is_atom ? "227,219" : "203,207"));
        CodeBuffer buf(65536ULL);
        CodeEmitter e(buf);
        const size_t entry = e.offset();
        emit_probe_prologue(e);
        emit_unrolled_taken_jcc(e, 220);
        emit_isolated_probe_tail(e, ProbeKind::kCondJe);
        buf.finalize_rx();
        auto fn = reinterpret_cast<PatFn>(e.ptr_at(entry));
        uint64_t deltas[3]{};

        const struct {
            int k_t;
            int m_nt;
        } seqs[] = {{1, 1}, {2, 2}, {3, 3}, {4, 4},
                    {8, 1}, {8, 2}, {8, 3}, {8, 4}};
        for (const auto& sq : seqs) {
            std::vector<uint8_t> pat;
            for (int i = 0; i < sq.k_t; ++i) {
                pat.push_back(1);
            }
            for (int i = 0; i < sq.m_nt; ++i) {
                pat.push_back(0);
            }
            const int len = static_cast<int>(pat.size());
            const int cyc = 2000 / len;
            uint64_t sum_con = 0, sum_misp = 0;
            for (int c = 0; c < 40 + cyc; ++c) {
                for (int j = 0; j < len; ++j) {
                    uint8_t outcome = pat[static_cast<size_t>(j)];
                    fn(outcome, &outcome, deltas, pmc_con.hw_indices());
                    if (c >= 40) {
                        sum_con += deltas[1] & pmc_con.counter_mask();
                        sum_misp += deltas[2] & pmc_con.counter_mask();
                    }
                }
            }
            std::cout << "  T^" << sq.k_t << ",NT^" << sq.m_nt << " (period="
                      << len << ") -> Misp=" << std::fixed << std::setprecision(2)
                      << (sum_con > 0 ? 100.0 * sum_misp / sum_con : 0.0) << "% ("
                      << sum_misp << "/" << sum_con << ")\n";
        }

        std::cout << "\n=== 4B-2. TAGE Cold-Start Learning Curve (L=16, core="
                  << core_id << ") ===\n";
        for (int n_pat : {64, 256}) {
            int k_bits = 1;
            while ((1 << k_bits) < n_pat) {
                ++k_bits;
            }
            std::vector<uint8_t> outs(static_cast<size_t>(n_pat), 0);
            for (int p = 0; p < n_pat; ++p) {
                uint64_t x = static_cast<uint64_t>(p) * 0x9E3779B97F4A7C15ULL + 3ULL;
                x ^= x >> 31;
                outs[static_cast<size_t>(p)] = static_cast<uint8_t>(x & 1ULL);
            }
            CodeBuffer pbuf(256ULL * 1024ULL);
            CodeEmitter pe(pbuf);
            const size_t pentry = pe.offset();
            emit_probe_prologue(pe);
            emit_unrolled_taken_jcc(pe, 220);
            for (int b = 0; b < k_bits; ++b) {
                pe.emit_u8(0x49);
                pe.emit_u8(0x0F);
                pe.emit_u8(0xBA);
                pe.emit_u8(0xE4);
                pe.emit_u8(static_cast<uint8_t>(b));
                const size_t jc_p = pe.offset();
                pe.emit_u8(0x0F);
                pe.emit_u8(0x82);
                pe.emit_i32(0);
                pe.emit_nops(32);
                const size_t jmp_j = pe.emit_jmp_rel32_placeholder();
                pe.emit_nops(32);
                pe.patch_rel32(jc_p + 2ULL, pe.offset());
                pe.emit_nops(32);
                pe.patch_rel32(jmp_j, pe.offset());
                pe.emit_nops(16);
                if (b == 0) {
                    emit_unrolled_taken_jcc(pe, std::max(0, 16 - k_bits));
                }
            }
            pe.emit_u8(0x47);
            pe.emit_u8(0x0F);
            pe.emit_u8(0xB6);
            pe.emit_u8(0x64);
            pe.emit_u8(0x25);
            pe.emit_u8(0x00);
            emit_isolated_probe_tail(pe, ProbeKind::kCondJe);
            pbuf.finalize_rx();
            auto pfn = reinterpret_cast<PatFn>(pe.ptr_at(pentry));

            std::array<double, 16> visit_misp{};
            constexpr int kTrials = 8;
            for (int tr = 0; tr < kTrials; ++tr) {
                g_sink ^= flush_tables_full(flush_fn);
                for (int v = 0; v < 16; ++v) {
                    uint64_t vc = 0, vm = 0;
                    for (int p = 0; p < n_pat; ++p) {
                        pfn(static_cast<uint64_t>(p), outs.data(), deltas,
                            pmc_con.hw_indices());
                        vc += deltas[1] & pmc_con.counter_mask();
                        vm += deltas[2] & pmc_con.counter_mask();
                    }
                    visit_misp[static_cast<size_t>(v)] +=
                        (vc > 0 ? 100.0 * vm / vc : 0.0) / kTrials;
                }
            }
            std::cout << "  P=" << std::setw(3) << n_pat << " visits [1,2,3,4,8,16]:";
            for (int v : {0, 1, 2, 3, 7, 15}) {
                std::cout << " v" << (v + 1) << "=" << std::fixed
                          << std::setprecision(1) << visit_misp[static_cast<size_t>(v)]
                          << "%";
            }
            std::cout << "\n";
        }
    }

    // ------------------------------------------------------------------------
    // 4B-3. Pairwise mixed_real Interference Isolation (20k iters)
    // ------------------------------------------------------------------------
    std::cout << "\n=== 4B-3. Pairwise mixed_real Interference (20k iters, core="
              << core_id << ") ===\n";
    {
        auto run_pair = [&](const char* label, bool do_indir, bool do_bsearch,
                            bool do_rec, bool loop_only) {
            static const OpAdd op0;
            static const OpXorRot op1;
            static const OpBranchy op2;
            static const OpLoop op3;
            const Evaluator* ops[4] = {&op0, &op1, &op2, &op3};
            std::array<uint32_t, 64> sorted{};
            for (size_t i = 0; i < sorted.size(); ++i) {
                sorted[i] = static_cast<uint32_t>(i * 19U + 7U);
            }
            auto body = [&](int n_it, uint64_t& rng) -> uint64_t {
                uint64_t acc = 0x123456789ABCDEF0ULL;
                uint32_t fsm = 0;
                for (int i = 0; i < n_it; ++i) {
                    const uint64_t r = xorshift64(rng);
                    if (do_indir) {
                        fsm = (fsm * 3U + ((r & 7ULL) == 0ULL ? 1U : 0U) + 1U) & 7U;
                        const size_t oi = (fsm + static_cast<uint32_t>(i & 3)) & 3ULL;
                        acc ^= ops[loop_only ? 3ULL : oi]->eval(acc, r);
                    } else if (loop_only) {
                        acc ^= op3.eval(acc, r);
                    }
                    if (do_bsearch) {
                        const uint32_t pat =
                            ((i & 15) * 73U + static_cast<uint32_t>((r & 31ULL) * 3U)) %
                            1200U;
                        size_t lo = 0, hi = sorted.size();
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
                    if (do_rec && (i & 7) == 0) {
                        const int d = 6 + static_cast<int>((r ^ (r >> 5)) & 15ULL);
                        acc ^= recursive_combine(d, r);
                    }
                }
                return acc;
            };
            PmcSession pm_m(core_id, arrow_lake::parse_counter_ids(
                                         is_atom ? "219,215,220" : "207,206,210"));
            PmcSession pm_c(core_id, arrow_lake::parse_counter_ids(
                                         is_atom ? "227,216,221" : "203,205,204"));
            g_sink ^= flush_tables_full(flush_fn);
            uint64_t wr = 0x9E3779B97F4A7C15ULL;
            g_sink ^= body(200, wr);
            uint64_t rr = 0xCAFEBABEDEADBEEFULL;
            const PmcSample s0 = pm_m.sample_start();
            g_sink ^= body(20000, rr);
            const PmcSample dm = pm_m.sample_end(s0);

            g_sink ^= flush_tables_full(flush_fn);
            wr = 0x9E3779B97F4A7C15ULL;
            g_sink ^= body(200, wr);
            rr = 0xCAFEBABEDEADBEEFULL;
            const PmcSample c0 = pm_c.sample_start();
            g_sink ^= body(20000, rr);
            const PmcSample dc = pm_c.sample_end(c0);

            std::cout << "  " << std::setw(20) << std::left << label << std::right
                      << " cond=" << dm.counters[0] << "/" << dc.counters[0]
                      << " (" << std::fixed << std::setprecision(2)
                      << (dc.counters[0] > 0 ? 100.0 * dm.counters[0] / dc.counters[0] : 0.0)
                      << "%) | ind=" << dm.counters[1] << "/" << dc.counters[1]
                      << " ("
                      << (dc.counters[1] > 0 ? 100.0 * dm.counters[1] / dc.counters[1] : 0.0)
                      << "%)\n";
        };
        run_pair("bsearch_only", false, true, false, false);
        run_pair("bsearch+OpLoopDir", false, true, false, true);
        run_pair("bsearch+indirOps", true, true, false, false);
        run_pair("bsearch+rec", false, true, true, false);
        run_pair("bsearch+indir+rec", true, true, true, false);
    }

    // ------------------------------------------------------------------------
    // 4C. IBP Confidence Counter & Cold-Start Learning Curve
    // ------------------------------------------------------------------------
    std::cout << "\n=== 4C-1. IBP Confidence/Hysteresis under Fixed PHR (core="
              << core_id << ") ===\n";
    {
        PmcSession pmc_ind(core_id,
                           arrow_lake::parse_counter_ids(is_atom ? "216,215" : "205,206"));
        CodeBuffer buf(65536ULL);
        CodeEmitter e(buf);
        const size_t entry = e.offset();
        emit_probe_prologue(e);
        emit_unrolled_taken_jcc(e, 220);
        emit_isolated_probe_tail(e, ProbeKind::kIndJmp);
        buf.finalize_rx();
        auto fn = reinterpret_cast<PatFn>(e.ptr_at(entry));
        uint64_t deltas[3]{};

        const struct {
            int k0;
            int m1;
        } seqs[] = {{4, 1}, {4, 2}, {4, 3}, {8, 1}, {8, 2}, {8, 3}};
        for (const auto& sq : seqs) {
            std::vector<uint8_t> pat;
            for (int i = 0; i < sq.k0; ++i) {
                pat.push_back(0);
            }
            for (int i = 0; i < sq.m1; ++i) {
                pat.push_back(1);
            }
            const int len = static_cast<int>(pat.size());
            const int cyc = 2000 / len;
            uint64_t sum_ind = 0, sum_misp = 0;
            for (int c = 0; c < 40 + cyc; ++c) {
                for (int j = 0; j < len; ++j) {
                    uint8_t outcome = pat[static_cast<size_t>(j)];
                    fn(outcome, &outcome, deltas, pmc_ind.hw_indices());
                    if (c >= 40) {
                        sum_ind += deltas[1] & pmc_ind.counter_mask();
                        sum_misp += deltas[2] & pmc_ind.counter_mask();
                    }
                }
            }
            std::cout << "  T0^" << sq.k0 << ",T1^" << sq.m1 << " (period="
                      << len << ") -> IndMisp=" << std::fixed
                      << std::setprecision(2)
                      << (sum_ind > 0 ? 100.0 * sum_misp / sum_ind : 0.0) << "% ("
                      << sum_misp << "/" << sum_ind << ")\n";
        }

        std::cout << "\n=== 4C-2. IBP Cold-Start Learning Curve (core=" << core_id
                  << ") ===\n";
        for (int hlen : {8, 24}) {
            for (int n_pat : {16, 32, 64}) {
                int k_bits = 1;
                while ((1 << k_bits) < n_pat) {
                    ++k_bits;
                }
                std::vector<uint8_t> tgts(static_cast<size_t>(n_pat), 0);
                for (int p = 0; p < n_pat; ++p) {
                    uint64_t x = static_cast<uint64_t>(p) * 0x9E3779B97F4A7C15ULL + 1ULL;
                    x ^= x >> 30;
                    tgts[static_cast<size_t>(p)] = static_cast<uint8_t>(x & 1ULL);
                }
                CodeBuffer pbuf(256ULL * 1024ULL);
                CodeEmitter pe(pbuf);
                const size_t pentry = pe.offset();
                emit_probe_prologue(pe);
                emit_unrolled_taken_jcc(pe, 240);
                for (int b = 0; b < k_bits; ++b) {
                    pe.emit_u8(0x49);
                    pe.emit_u8(0x0F);
                    pe.emit_u8(0xBA);
                    pe.emit_u8(0xE4);
                    pe.emit_u8(static_cast<uint8_t>(b));
                    const size_t jc_b = pe.offset();
                    pe.emit_u8(0x0F);
                    pe.emit_u8(0x82);
                    pe.emit_i32(0);
                    pe.emit_nops(32);
                    const size_t jmp_j = pe.emit_jmp_rel32_placeholder();
                    pe.emit_nops(32);
                    pe.patch_rel32(jc_b + 2ULL, pe.offset());
                    pe.emit_nops(32);
                    pe.patch_rel32(jmp_j, pe.offset());
                    pe.emit_nops(16);
                    if (b == 0) {
                        emit_unrolled_taken_jcc(pe, std::max(0, hlen - k_bits));
                    }
                }
                pe.emit_u8(0x47);
                pe.emit_u8(0x0F);
                pe.emit_u8(0xB6);
                pe.emit_u8(0x64);
                pe.emit_u8(0x25);
                pe.emit_u8(0x00);
                emit_isolated_probe_tail(pe, ProbeKind::kIndJmp);
                pbuf.finalize_rx();
                auto pfn = reinterpret_cast<PatFn>(pe.ptr_at(pentry));

                std::array<double, 16> visit_misp{};
                constexpr int kTrials = 8;
                for (int tr = 0; tr < kTrials; ++tr) {
                    g_sink ^= flush_tables_full(flush_fn);
                    for (int v = 0; v < 16; ++v) {
                        uint64_t vi = 0, vm = 0;
                        for (int p = 0; p < n_pat; ++p) {
                            pfn(static_cast<uint64_t>(p), tgts.data(), deltas,
                                pmc_ind.hw_indices());
                            vi += deltas[1] & pmc_ind.counter_mask();
                            vm += deltas[2] & pmc_ind.counter_mask();
                        }
                        visit_misp[static_cast<size_t>(v)] +=
                            (vi > 0 ? 100.0 * vm / vi : 0.0) / kTrials;
                    }
                }
                std::cout << "  L=" << std::setw(2) << hlen << " P=" << std::setw(2)
                          << n_pat << " visits [1,2,3,4,8,16]:";
                for (int v : {0, 1, 2, 3, 7, 15}) {
                    std::cout << " v" << (v + 1) << "=" << std::fixed
                              << std::setprecision(1)
                              << visit_misp[static_cast<size_t>(v)] << "%";
                }
                std::cout << "\n";
            }
        }
    }

    // ------------------------------------------------------------------------
    // 4D. RSB Recursion Folding Depth
    // ------------------------------------------------------------------------
    std::cout << "\n=== 4D. RSB Recursion Folding Depth (core=" << core_id
              << ") ===\n";
    {
        CodeBuffer rbuf(8192ULL);
        CodeEmitter re(rbuf);
        const size_t entry = re.offset();
        // uint64_t rec_jit(int depth_edi): if (edi <= 1) return 1; edi--; rax = rec_jit(edi); return rax + 1;
        re.emit_u8(0x83);
        re.emit_u8(0xFF);
        re.emit_u8(0x01);  // cmp edi, 1
        re.emit_u8(0x0F);
        re.emit_u8(0x8E);
        const size_t jle = re.offset();
        re.emit_i32(0);
        re.emit_u8(0xFF);
        re.emit_u8(0xCF);  // dec edi
        re.emit_u8(0xE8);  // call rel32 -> entry
        const size_t call_off = re.offset();
        re.emit_i32(0);
        re.patch_rel32(call_off, entry);
        re.emit_u8(0x48);
        re.emit_u8(0x83);
        re.emit_u8(0xC0);
        re.emit_u8(0x01);  // add rax, 1
        re.emit_ret();
        re.patch_rel32(jle, re.offset());
        re.emit_u8(0xB8);
        re.emit_i32(1);
        re.emit_ret();
        rbuf.finalize_rx();
        using RecFn = uint64_t (*)(int);
        auto rec_fn = reinterpret_cast<RecFn>(re.ptr_at(entry));

        PmcSession pm_ret(core_id,
                          arrow_lake::parse_counter_ids(is_atom ? "229,230" : "228,214"));
        for (int depth : {8, 12, 16, 17, 18, 20, 21, 24, 32, 48, 64}) {
            g_sink ^= flush_tables_full(flush_fn);
            for (int w = 0; w < 64; ++w) {
                g_sink ^= rec_fn(depth);
            }
            const PmcSample s0 = pm_ret.sample_start();
            for (int it = 0; it < 2000; ++it) {
                g_sink ^= rec_fn(depth);
            }
            const PmcSample d = pm_ret.sample_end(s0);
            std::cout << "  D=" << std::setw(2) << depth
                      << " ret=" << d.counters[0] << " retMisp=" << d.counters[1]
                      << " (" << std::fixed << std::setprecision(2)
                      << (d.counters[0] > 0 ? 100.0 * d.counters[1] / d.counters[0] : 0.0)
                      << "%)\n";
        }
    }
}

void run_suite_alloc(int core_id) {
    const bool is_atom = arrow_lake::is_atom_core(core_id);
    auto [flush_buf, flush_fn] = build_bpu_thrash_flush();
    (void)flush_buf;

    // ------------------------------------------------------------------------
    // 5A. Exact TAGE Cold-Entry Learning Curve (L = 4, 12, 32, 64)
    // ------------------------------------------------------------------------
    std::cout << "\n=== 5A. TAGE Cold-Entry Learning Curve (core=" << core_id
              << ", kTrials=8) ===\n";
    {
        PmcSession pmc_con(
            core_id, arrow_lake::parse_counter_ids(is_atom ? "227,219" : "203,207"));
        for (int hlen : {4, 12, 32, 64}) {
            constexpr int kPatBits = 6;   // 64 test patterns (b=0..5)
            constexpr int kTotalBits = 7; // b=6 selects disjoint base (1) vs target (0)
            constexpr int kPats = 1 << kPatBits;
            CodeBuffer pbuf(512ULL * 1024ULL);
            CodeEmitter pe(pbuf);
            const size_t entry = pe.offset();
            emit_probe_prologue(pe);
            emit_unrolled_taken_jcc(pe, 240);
            for (int b = 0; b < kTotalBits; ++b) {
                pe.emit_u8(0x49);
                pe.emit_u8(0x0F);
                pe.emit_u8(0xBA);
                pe.emit_u8(0xE4);
                pe.emit_u8(static_cast<uint8_t>(b));  // bt r12, b
                const size_t jc_p = pe.offset();
                pe.emit_u8(0x0F);
                pe.emit_u8(0x82);
                pe.emit_i32(0);
                pe.emit_nops(32);
                const size_t jmp_j = pe.emit_jmp_rel32_placeholder();
                pe.emit_nops(32);
                pe.patch_rel32(jc_p + 2ULL, pe.offset());
                pe.emit_nops(32);
                pe.patch_rel32(jmp_j, pe.offset());
                pe.emit_nops(16);
            }
            // Place filler AFTER all kTotalBits so bits 0..5 sit at depth hlen+2..hlen+7
            emit_unrolled_taken_jcc(pe, hlen);
            pe.emit_u8(0x47);
            pe.emit_u8(0x0F);
            pe.emit_u8(0xB6);
            pe.emit_u8(0x64);
            pe.emit_u8(0x25);
            pe.emit_u8(0x00);  // movzx r12d, byte ptr [r13 + r12 + 0]
            emit_isolated_probe_tail(pe, ProbeKind::kCondJe);
            pbuf.finalize_rx();
            auto pfn = reinterpret_cast<PatFn>(pe.ptr_at(entry));

            uint64_t deltas[3]{};
            std::array<double, 24> visit_misp{};
            constexpr int kTrials = 8;
            for (int tr = 0; tr < kTrials; ++tr) {
                const uint8_t base_out = static_cast<uint8_t>(tr & 1);
                const uint8_t pat_out = static_cast<uint8_t>(1U - base_out);
                std::array<uint8_t, 128> outs{};
                outs.fill(base_out);
                for (int p = 0; p < kPats; ++p) {
                    outs[static_cast<size_t>(p)] = pat_out;
                }
                g_sink ^= flush_tables_full(flush_fn);
                // 512 base executions on b=6 (64..127)
                for (int w = 0; w < 512; ++w) {
                    pfn(static_cast<uint64_t>(64 + (w & 63)), outs.data(),
                        deltas, pmc_con.hw_indices());
                }
                for (int v = 0; v < 24; ++v) {
                    uint64_t vc = 0, vm = 0;
                    for (int p = 0; p < kPats; ++p) {
                        pfn(static_cast<uint64_t>(p), outs.data(), deltas,
                            pmc_con.hw_indices());
                        vc += deltas[1] & pmc_con.counter_mask();
                        vm += deltas[2] & pmc_con.counter_mask();
                    }
                    visit_misp[static_cast<size_t>(v)] +=
                        (vc > 0 ? 100.0 * vm / vc : 0.0) / kTrials;
                }
            }
            std::cout << "  L=" << std::setw(2) << hlen << " P=" << kPats << ":";
            for (int v : {0, 1, 2, 3, 4, 5, 7, 11, 15, 23}) {
                std::cout << " v" << (v + 1) << "=" << std::fixed
                          << std::setprecision(1)
                          << visit_misp[static_cast<size_t>(v)] << "%";
            }
            std::cout << "\n";
        }

        // 5A-bias: Low-rate minority outcome (P=1/16 vs P=1/(16-d)) across 16 depths
        std::cout << "\n=== 5A-bias. Minority Outcome Override (core=" << core_id
                  << ") ===\n";
        {
            CodeBuffer bbuf(128ULL * 1024ULL);
            CodeEmitter be(bbuf);
            const size_t entry = be.offset();
            emit_probe_prologue(be);
            emit_unrolled_taken_jcc(be, 240);
            for (int b = 0; b < 4; ++b) {
                be.emit_u8(0x49);
                be.emit_u8(0x0F);
                be.emit_u8(0xBA);
                be.emit_u8(0xE4);
                be.emit_u8(static_cast<uint8_t>(b));
                const size_t jc_p = be.offset();
                be.emit_u8(0x0F);
                be.emit_u8(0x82);
                be.emit_i32(0);
                be.emit_nops(32);
                const size_t jmp_j = be.emit_jmp_rel32_placeholder();
                be.emit_nops(32);
                be.patch_rel32(jc_p + 2ULL, be.offset());
                be.emit_nops(32);
                be.patch_rel32(jmp_j, be.offset());
                be.emit_nops(16);
            }
            be.emit_u8(0x47);
            be.emit_u8(0x0F);
            be.emit_u8(0xB6);
            be.emit_u8(0x64);
            be.emit_u8(0x25);
            be.emit_u8(0x00);
            emit_isolated_probe_tail(be, ProbeKind::kCondJe);
            bbuf.finalize_rx();
            auto bfn = reinterpret_cast<PatFn>(be.ptr_at(entry));

            for (int mode = 0; mode < 2; ++mode) {
                g_sink ^= flush_tables_full(flush_fn);
                uint64_t rng = 0x123456789ABCDEF0ULL;
                uint64_t deltas[3]{};
                uint64_t tot_c = 0, tot_m = 0, tot_t = 0;
                for (int it = 0; it < 20000; ++it) {
                    const uint64_t d = static_cast<uint64_t>(it & 15);
                    const uint64_t r = xorshift64(rng);
                    uint8_t out = 0;
                    if (mode == 0) {
                        out = ((r & 15ULL) == 0ULL) ? 1U : 0U;
                    } else {
                        const uint64_t denom = 16ULL - d;
                        out = (((r >> 8) % denom) == 0ULL) ? 1U : 0U;
                    }
                    std::array<uint8_t, 16> arr{};
                    arr[d] = out;
                    bfn(d, arr.data(), deltas, pmc_con.hw_indices());
                    if (it >= 2000) {
                        tot_c += deltas[1] & pmc_con.counter_mask();
                        tot_m += deltas[2] & pmc_con.counter_mask();
                        tot_t += out;
                    }
                }
                std::cout << "  "
                          << (mode == 0 ? "const_1_of_16 " : "depth_1_of_16-d")
                          << " -> Taken=" << tot_t << "/18000 (" << std::fixed
                          << std::setprecision(2) << (100.0 * tot_t / 18000.0)
                          << "%) Misp=" << tot_m << "/" << tot_c << " ("
                          << (tot_c > 0 ? 100.0 * tot_m / tot_c : 0.0) << "%)\n";
            }
        }
    }

    // ------------------------------------------------------------------------
    // 5B. Exact IBP Cold-Entry Learning Curve (L = 4, 12, 24, 48)
    // ------------------------------------------------------------------------
    std::cout << "\n=== 5B. IBP Cold-Entry Learning Curve (core=" << core_id
              << ", kTrials=8) ===\n";
    {
        PmcSession pmc_ind(
            core_id, arrow_lake::parse_counter_ids(is_atom ? "216,215" : "205,206"));
        for (int hlen : {4, 12, 24, 48}) {
            constexpr int kPatBits = 5;   // 32 patterns (b=0..4)
            constexpr int kTotalBits = 6; // b=5 selects disjoint base (1) vs target (0)
            constexpr int kPats = 1 << kPatBits;
            CodeBuffer pbuf(512ULL * 1024ULL);
            CodeEmitter pe(pbuf);
            const size_t entry = pe.offset();
            emit_probe_prologue(pe);
            emit_unrolled_taken_jcc(pe, 240);
            for (int b = 0; b < kTotalBits; ++b) {
                pe.emit_u8(0x49);
                pe.emit_u8(0x0F);
                pe.emit_u8(0xBA);
                pe.emit_u8(0xE4);
                pe.emit_u8(static_cast<uint8_t>(b));
                const size_t jc_p = pe.offset();
                pe.emit_u8(0x0F);
                pe.emit_u8(0x82);
                pe.emit_i32(0);
                pe.emit_nops(32);
                const size_t jmp_j = pe.emit_jmp_rel32_placeholder();
                pe.emit_nops(32);
                pe.patch_rel32(jc_p + 2ULL, pe.offset());
                pe.emit_nops(32);
                pe.patch_rel32(jmp_j, pe.offset());
                pe.emit_nops(16);
            }
            emit_unrolled_taken_jcc(pe, hlen);
            pe.emit_u8(0x47);
            pe.emit_u8(0x0F);
            pe.emit_u8(0xB6);
            pe.emit_u8(0x64);
            pe.emit_u8(0x25);
            pe.emit_u8(0x00);
            emit_isolated_probe_tail(pe, ProbeKind::kIndJmp);
            pbuf.finalize_rx();
            auto pfn = reinterpret_cast<PatFn>(pe.ptr_at(entry));

            uint64_t deltas[3]{};
            std::array<double, 24> visit_misp{};
            constexpr int kTrials = 8;
            for (int tr = 0; tr < kTrials; ++tr) {
                const uint8_t base_tgt = static_cast<uint8_t>(tr & 1);
                const uint8_t pat_tgt = static_cast<uint8_t>(1U - base_tgt);
                std::array<uint8_t, 64> tgts{};
                tgts.fill(base_tgt);
                for (int p = 0; p < kPats; ++p) {
                    tgts[static_cast<size_t>(p)] = pat_tgt;
                }
                g_sink ^= flush_tables_full(flush_fn);
                for (int w = 0; w < 512; ++w) {
                    pfn(static_cast<uint64_t>(32 + (w & 31)), tgts.data(),
                        deltas, pmc_ind.hw_indices());
                }
                for (int v = 0; v < 24; ++v) {
                    uint64_t vi = 0, vm = 0;
                    for (int p = 0; p < kPats; ++p) {
                        pfn(static_cast<uint64_t>(p), tgts.data(), deltas,
                            pmc_ind.hw_indices());
                        vi += deltas[1] & pmc_ind.counter_mask();
                        vm += deltas[2] & pmc_ind.counter_mask();
                    }
                    visit_misp[static_cast<size_t>(v)] +=
                        (vi > 0 ? 100.0 * vm / vi : 0.0) / kTrials;
                }
            }
            std::cout << "  L=" << std::setw(2) << hlen << " P=" << kPats << ":";
            for (int v : {0, 1, 2, 3, 4, 5, 7, 11, 15, 23}) {
                std::cout << " v" << (v + 1) << "=" << std::fixed
                          << std::setprecision(1)
                          << visit_misp[static_cast<size_t>(v)] << "%";
            }
            std::cout << "\n";
        }
    }

    // ------------------------------------------------------------------------
    // 5C. recursive_combine Cond vs RSB Folded-Leak Decomposition (20k outer)
    // ------------------------------------------------------------------------
    std::cout << "\n=== 5C. Recursive Cond vs RSB Leak Decomposition (20k outer, core="
              << core_id << ") ===\n";
    {
        PmcSession pm_m(core_id, arrow_lake::parse_counter_ids(
                                     is_atom ? "219,230" : "207,214"));
        PmcSession pm_c(core_id, arrow_lake::parse_counter_ids(
                                     is_atom ? "227,229" : "203,228"));
        const struct {
            const char* label;
            int mode;
        } modes[] = {{"d_unif_6_15", 0},  {"d_unif_16_21", 1},
                     {"d_unif_6_21", 2},  {"d_fixed_18", 3},
                     {"d_fixed_21", 4}};
        for (const auto& md : modes) {
            auto run_md = [&](uint64_t& rng) -> uint64_t {
                uint64_t acc = 0x123456789ABCDEF0ULL;
                for (int i = 0; i < 20000; ++i) {
                    const uint64_t r = xorshift64(rng);
                    if ((i & 7) == 0) {
                        int d = 18;
                        if (md.mode == 0) {
                            d = 6 + static_cast<int>((r ^ (r >> 5)) % 10ULL);
                        } else if (md.mode == 1) {
                            d = 16 + static_cast<int>((r ^ (r >> 5)) % 6ULL);
                        } else if (md.mode == 2) {
                            d = 6 + static_cast<int>((r ^ (r >> 5)) & 15ULL);
                        } else if (md.mode == 4) {
                            d = 21;
                        }
                        acc ^= recursive_combine(d, r);
                    }
                }
                return acc;
            };
            g_sink ^= flush_tables_full(flush_fn);
            uint64_t wr = 0x9E3779B97F4A7C15ULL;
            g_sink ^= run_md(wr);
            uint64_t rr = 0xCAFEBABEDEADBEEFULL;
            const PmcSample s0 = pm_m.sample_start();
            g_sink ^= run_md(rr);
            const PmcSample dm = pm_m.sample_end(s0);

            g_sink ^= flush_tables_full(flush_fn);
            wr = 0x9E3779B97F4A7C15ULL;
            g_sink ^= run_md(wr);
            rr = 0xCAFEBABEDEADBEEFULL;
            const PmcSample c0 = pm_c.sample_start();
            g_sink ^= run_md(rr);
            const PmcSample dc = pm_c.sample_end(c0);

            std::cout << "  " << std::setw(14) << std::left << md.label
                      << std::right << " cond=" << dm.counters[0] << "/"
                      << dc.counters[0] << " (" << std::fixed
                      << std::setprecision(2)
                      << (dc.counters[0] > 0 ? 100.0 * dm.counters[0] / dc.counters[0] : 0.0)
                      << "%) | ret=" << dm.counters[1] << "/" << dc.counters[1]
                      << " ("
                      << (dc.counters[1] > 0 ? 100.0 * dm.counters[1] / dc.counters[1] : 0.0)
                      << "%)\n";
        }
    }

    // ------------------------------------------------------------------------
    // 5D. Far Indirect Call Decay Trigger Isolation (20k calls)
    // ------------------------------------------------------------------------
    std::cout << "\n=== 5D. Far Indirect Call Decay Trigger (20k calls, core="
              << core_id << ") ===\n";
    {
        using CalleeFn = uint64_t (*)(uint64_t);
        auto make_far_callee = [&](int kind, int n) -> std::pair<void*, size_t> {
            constexpr size_t kSz = 16384ULL;
            void* mem = mmap(reinterpret_cast<void*>(0x3F0060000000ULL), kSz,
                             PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
                             -1, 0);
            if (mem == MAP_FAILED) {
                return {nullptr, 0};
            }
            auto* b = static_cast<uint8_t*>(mem);
            size_t off = 0;
            // mov rax, rdi; xor ecx, ecx; cmp ecx, 1 (ZF=0)
            b[off++] = 0x48;
            b[off++] = 0x89;
            b[off++] = 0xF8;
            b[off++] = 0x31;
            b[off++] = 0xC9;
            b[off++] = 0x83;
            b[off++] = 0xF9;
            b[off++] = 0x01;
            if (kind == 0) {
                // taken_jmp: n x (jmp +2; nop; nop)
                for (int i = 0; i < n; ++i) {
                    b[off++] = 0xEB;
                    b[off++] = 0x02;
                    b[off++] = 0x90;
                    b[off++] = 0x90;
                }
            } else if (kind == 1) {
                // nottaken_je: ZF=0 so je +2 never taken
                for (int i = 0; i < n; ++i) {
                    b[off++] = 0x74;
                    b[off++] = 0x02;
                    b[off++] = 0x90;
                    b[off++] = 0x90;
                }
            } else if (kind == 2) {
                // call_ret: n pairs of (call +2; jmp +1; ret) = 2*n taken branches
                for (int i = 0; i < n; ++i) {
                    b[off++] = 0xE8;
                    b[off++] = 0x02;
                    b[off++] = 0x00;
                    b[off++] = 0x00;
                    b[off++] = 0x00;  // call +2 (lands on ret)
                    b[off++] = 0xEB;
                    b[off++] = 0x01;  // jmp +1 (skips ret)
                    b[off++] = 0xC3;  // ret
                }
            } else {
                // nops_only: n nop bytes
                for (int i = 0; i < n; ++i) {
                    b[off++] = 0x90;
                }
            }
            b[off++] = 0x48;
            b[off++] = 0x83;
            b[off++] = 0xC0;
            b[off++] = 0x01;
            b[off++] = 0xC3;
            mprotect(mem, kSz, PROT_READ | PROT_EXEC);
            return {mem, kSz};
        };

        // Build simple indirect caller
        CodeBuffer cbuf(4096ULL);
        CodeEmitter ce(cbuf);
        const size_t entry = ce.offset();
        // rdi = fn, esi = iters
        ce.emit_u8(0x53);
        ce.emit_u8(0x41);
        ce.emit_u8(0x54);
        ce.emit_u8(0x41);
        ce.emit_u8(0x55);
        ce.emit_u8(0x49);
        ce.emit_u8(0x89);
        ce.emit_u8(0xFC);  // r12 = fn
        ce.emit_u8(0x89);
        ce.emit_u8(0xF3);  // ebx = iters
        ce.emit_u8(0x45);
        ce.emit_u8(0x31);
        ce.emit_u8(0xED);  // xor r13d, r13d
        ce.align_to(16);
        const size_t lp = ce.offset();
        ce.emit_u8(0x4C);
        ce.emit_u8(0x89);
        ce.emit_u8(0xEF);  // mov rdi, r13
        ce.emit_u8(0x4C);
        ce.emit_u8(0x89);
        ce.emit_u8(0xE0);  // mov rax, r12
        ce.emit_u8(0xFF);
        ce.emit_u8(0xD0);  // call rax
        ce.emit_u8(0x49);
        ce.emit_u8(0x01);
        ce.emit_u8(0xC5);  // add r13, rax
        ce.emit_u8(0xFF);
        ce.emit_u8(0xCB);  // dec ebx
        const size_t jnz = ce.emit_jne_rel32_placeholder();
        ce.patch_rel32(jnz, lp);
        ce.emit_u8(0x4C);
        ce.emit_u8(0x89);
        ce.emit_u8(0xE8);
        ce.emit_u8(0x41);
        ce.emit_u8(0x5D);
        ce.emit_u8(0x41);
        ce.emit_u8(0x5C);
        ce.emit_u8(0x5B);
        ce.emit_ret();
        cbuf.finalize_rx();
        using Run5D = uint64_t (*)(CalleeFn, int);
        auto run_fn = reinterpret_cast<Run5D>(ce.ptr_at(entry));

        PmcSession pmc(core_id,
                       arrow_lake::parse_counter_ids(
                           is_atom ? "216,215,212" : "205,206,211"));
        const struct {
            const char* label;
            int kind;
            int n;
            int br_per_iter;
        } cases5d[] = {
            {"taken_jmp_50", 0, 50, 53},
            {"taken_jmp_200", 0, 200, 203},
            {"taken_jmp_400", 0, 400, 403},
            {"nottaken_je_50", 1, 50, 53},
            {"nottaken_je_200", 1, 200, 203},
            {"nottaken_je_400", 1, 400, 403},
            {"call_ret_25", 2, 25, 78},
            {"call_ret_100", 2, 100, 303},
            {"nops_200", 3, 200, 3},
            {"nops_1000", 3, 1000, 3},
        };
        for (const auto& c : cases5d) {
            auto [mem, sz] = make_far_callee(c.kind, c.n);
            if (!mem) {
                std::cout << "  " << c.label << " [mmap skipped]\n";
                continue;
            }
            auto fptr = reinterpret_cast<CalleeFn>(mem);
            g_sink ^= flush_tables_full(flush_fn);
            g_sink ^= run_fn(fptr, 100);
            const PmcSample s0 = pmc.sample_start();
            g_sink ^= run_fn(fptr, 20000);
            const PmcSample d = pmc.sample_end(s0);
            const double misp_pct =
                d.counters[0] > 0 ? 100.0 * d.counters[1] / d.counters[0] : 0.0;
            const double br_per_misp =
                d.counters[1] > 0
                    ? (20000.0 * c.br_per_iter) / static_cast<double>(d.counters[1])
                    : 0.0;
            std::cout << "  " << std::setw(18) << std::left << c.label
                      << std::right << " ind=" << d.counters[0]
                      << " indMisp=" << d.counters[1] << " (" << std::fixed
                      << std::setprecision(2) << misp_pct << "%) br/misp="
                      << std::setprecision(0) << br_per_misp
                      << " baClear=" << d.counters[2] << "\n";
            munmap(mem, sz);
        }
    }
}

Config parse_args(int argc, char* argv[]) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--core" && i + 1 < argc) {
            cfg.core_id = std::stoi(argv[++i]);
        } else if (a == "--suite" && i + 1 < argc) {
            cfg.suite = argv[++i];
        } else if (a == "--repeats" && i + 1 < argc) {
            cfg.repeats = std::stoi(argv[++i]);
        } else if (a == "--iters" && i + 1 < argc) {
            cfg.iters = std::stoi(argv[++i]);
        } else if (a == "--debug") {
            cfg.debug = true;
        } else if (a == "--help" || a == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " [--core 4|8] [--suite all|bits|poly|tables|mixed_iso|dynamics|alloc]"
                         " [--repeats N] [--iters M]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown arg: " + a);
        }
    }
    return cfg;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const Config cfg = parse_args(argc, argv);
        g_debug = cfg.debug;
        if (cfg.suite == "bits" || cfg.suite == "all") {
            run_suite_bits(cfg.core_id, cfg.repeats, cfg.iters);
        }
        if (cfg.suite == "poly" || cfg.suite == "all") {
            run_suite_poly(cfg.core_id, cfg.repeats, cfg.iters);
        }
        if (cfg.suite == "tables" || cfg.suite == "all") {
            run_suite_tables(cfg.core_id, cfg.repeats, cfg.iters);
        }
        if (cfg.suite == "mixed_iso" || cfg.suite == "all") {
            run_suite_mixed_iso(cfg.core_id, 2000);
        }
        if (cfg.suite == "phr_exact") {
            run_suite_phr_exact(cfg.core_id, cfg.iters);
        }
        if (cfg.suite == "dynamics" || cfg.suite == "all") {
            run_suite_dynamics(cfg.core_id, cfg.iters);
        }
        if (cfg.suite == "alloc" || cfg.suite == "all") {
            run_suite_alloc(cfg.core_id);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
