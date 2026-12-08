#include "code_emitter.h"

#include <sys/mman.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>

namespace arrow_lake {

namespace {

constexpr uintptr_t kPageSize = 4096;
constexpr size_t kAlign64K = 65536;

}  // namespace

FixedPageMapper::~FixedPageMapper() {
    for (uintptr_t page : mapped_pages_) {
        munmap(reinterpret_cast<void*>(page), kPageSize);
    }
}

void FixedPageMapper::ensure_page_mapped(uintptr_t page_addr) {
    if (mapped_pages_.count(page_addr) != 0) {
        return;
    }
    void* mapped = mmap(reinterpret_cast<void*>(page_addr), kPageSize,
                        PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (mapped == MAP_FAILED) {
        throw std::runtime_error("mmap(MAP_FIXED_NOREPLACE) failed at page 0x" +
                                 std::to_string(page_addr) + ": " +
                                 std::strerror(errno));
    }
    mapped_pages_.insert(page_addr);
}

void FixedPageMapper::write_bytes(uintptr_t addr,
                                  const uint8_t* data,
                                  size_t len) {
    if (finalized_) {
        throw std::logic_error("Cannot write to finalized FixedPageMapper");
    }
    const uintptr_t end = addr + len;
    for (const auto& span : placed_spans_) {
        if (addr < span.second && end > span.first) {
            throw std::runtime_error("Stub address overlap detected");
        }
    }
    const uintptr_t first_page = addr & ~(kPageSize - 1);
    const uintptr_t last_page = (end - 1) & ~(kPageSize - 1);
    for (uintptr_t page = first_page; page <= last_page; page += kPageSize) {
        ensure_page_mapped(page);
    }
    std::memcpy(reinterpret_cast<void*>(addr), data, len);
    placed_spans_.emplace_back(addr, end);
}

VoidFn FixedPageMapper::emit_cond_je_stub(uintptr_t addr) {
    // je +8 (74 08), 8x nop (90), ret (c3)
    static constexpr uint8_t kStub[11] = {
        0x74, 0x08,
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0xC3,
    };
    write_bytes(addr, kStub, sizeof(kStub));
    return reinterpret_cast<VoidFn>(addr);
}

VoidFn FixedPageMapper::emit_direct_jmp_stub(uintptr_t addr) {
    // jmp +8 (eb 08), 8x nop (90), ret (c3)
    static constexpr uint8_t kStub[11] = {
        0xEB, 0x08,
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0xC3,
    };
    write_bytes(addr, kStub, sizeof(kStub));
    return reinterpret_cast<VoidFn>(addr);
}

void FixedPageMapper::finalize_rx() {
    if (finalized_) {
        return;
    }
    for (uintptr_t page : mapped_pages_) {
        if (mprotect(reinterpret_cast<void*>(page), kPageSize,
                     PROT_READ | PROT_EXEC) != 0) {
            throw std::runtime_error(std::string("mprotect RX failed: ") +
                                     std::strerror(errno));
        }
        __builtin___clear_cache(reinterpret_cast<char*>(page),
                                reinterpret_cast<char*>(page + kPageSize));
    }
    finalized_ = true;
}

CodeBuffer::CodeBuffer(size_t min_usable_bytes) {
    alloc_size_ = min_usable_bytes + kAlign64K;
    raw_base_ = mmap(nullptr, alloc_size_, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw_base_ == MAP_FAILED) {
        raw_base_ = nullptr;
        throw std::runtime_error(std::string("CodeBuffer mmap failed: ") +
                                 std::strerror(errno));
    }
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_base_);
    aligned_start_ = (raw_addr + kAlign64K - 1) & ~(kAlign64K - 1);
    capacity_ = alloc_size_ - static_cast<size_t>(aligned_start_ - raw_addr);
}

CodeBuffer::~CodeBuffer() {
    if (raw_base_ != nullptr) {
        munmap(raw_base_, alloc_size_);
        raw_base_ = nullptr;
    }
}

void CodeBuffer::finalize_rx() {
    if (finalized_) {
        return;
    }
    if (mprotect(raw_base_, alloc_size_, PROT_READ | PROT_EXEC) != 0) {
        throw std::runtime_error(std::string("CodeBuffer mprotect RX failed: ") +
                                 std::strerror(errno));
    }
    __builtin___clear_cache(
        reinterpret_cast<char*>(raw_base_),
        reinterpret_cast<char*>(raw_base_) + alloc_size_);
    finalized_ = true;
}

void CodeEmitter::ensure_space(size_t bytes) const {
    if (offset_ + bytes > buffer_.capacity()) {
        throw std::runtime_error("CodeBuffer capacity exceeded");
    }
}

void CodeEmitter::emit_u8(uint8_t byte) {
    ensure_space(1);
    buffer_.data()[offset_++] = byte;
}

void CodeEmitter::emit_u32(uint32_t val) {
    ensure_space(4);
    std::memcpy(buffer_.data() + offset_, &val, sizeof(val));
    offset_ += 4;
}

void CodeEmitter::emit_i32(int32_t val) {
    ensure_space(4);
    std::memcpy(buffer_.data() + offset_, &val, sizeof(val));
    offset_ += 4;
}

void CodeEmitter::emit_nops(size_t count) {
    ensure_space(count);
    std::memset(buffer_.data() + offset_, 0x90, count);
    offset_ += count;
}

void CodeEmitter::align_to(size_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0 ||
        alignment > kAlign64K) {
        throw std::invalid_argument("Unsupported alignment");
    }
    const size_t aligned = (offset_ + alignment - 1) & ~(alignment - 1);
    if (aligned > offset_) {
        emit_nops(aligned - offset_);
    }
}

void CodeEmitter::emit_ret() {
    emit_u8(0xC3);
}

void CodeEmitter::emit_mfence() {
    emit_u8(0x0F);
    emit_u8(0xAE);
    emit_u8(0xF0);
}

void CodeEmitter::emit_mov_rdx_rdi() {
    emit_u8(0x48);
    emit_u8(0x89);
    emit_u8(0xFA);
}

void CodeEmitter::emit_cmp_rdx_1() {
    emit_u8(0x48);
    emit_u8(0x83);
    emit_u8(0xFA);
    emit_u8(0x01);
}

void CodeEmitter::emit_cmove_r10_r9() {
    emit_u8(0x4D);
    emit_u8(0x0F);
    emit_u8(0x44);
    emit_u8(0xD1);
}

void CodeEmitter::emit_jmp_r10() {
    emit_u8(0x41);
    emit_u8(0xFF);
    emit_u8(0xE2);
}

void CodeEmitter::emit_mov_r11_mem_rsi() {
    emit_u8(0x4C);
    emit_u8(0x8B);
    emit_u8(0x1E);
}

size_t CodeEmitter::emit_lea_r10_rip_placeholder() {
    emit_u8(0x4C);
    emit_u8(0x8D);
    emit_u8(0x15);
    const size_t patch_off = offset_;
    emit_i32(0);
    return patch_off;
}

size_t CodeEmitter::emit_lea_r9_rip_placeholder() {
    emit_u8(0x4C);
    emit_u8(0x8D);
    emit_u8(0x0D);
    const size_t patch_off = offset_;
    emit_i32(0);
    return patch_off;
}

size_t CodeEmitter::emit_jmp_rel32_placeholder() {
    emit_u8(0xE9);
    const size_t patch_off = offset_;
    emit_i32(0);
    return patch_off;
}

size_t CodeEmitter::emit_je_rel32_placeholder() {
    emit_u8(0x0F);
    emit_u8(0x84);
    const size_t patch_off = offset_;
    emit_i32(0);
    return patch_off;
}

size_t CodeEmitter::emit_jne_rel32_placeholder() {
    emit_u8(0x0F);
    emit_u8(0x85);
    const size_t patch_off = offset_;
    emit_i32(0);
    return patch_off;
}

void CodeEmitter::patch_rel32(size_t patch_offset, size_t target_offset) {
    const int64_t rel =
        static_cast<int64_t>(target_offset) -
        static_cast<int64_t>(patch_offset + 4);
    const int32_t rel32 = static_cast<int32_t>(rel);
    std::memcpy(buffer_.data() + patch_offset, &rel32, sizeof(rel32));
}

void CodeEmitter::emit_shift_phr(uint32_t count) {
    // mov eax, count
    emit_u8(0xB8);
    emit_u32(count);
    const size_t jmp_patch = emit_jmp_rel32_placeholder();

    align_to(kAlign64K);
    emit_nops(kAlign64K - 64);

    const size_t loop_label = offset_;
    patch_rel32(jmp_patch, loop_label);

    // 55 NOPs + dec rax (3) + cmp rax, 0 (4) + jg rel8 (2) = 64 bytes
    emit_nops(55);
    emit_u8(0x48);
    emit_u8(0xFF);
    emit_u8(0xC8);  // dec rax
    emit_u8(0x48);
    emit_u8(0x83);
    emit_u8(0xF8);
    emit_u8(0x00);  // cmp rax, 0
    emit_u8(0x7F);
    emit_u8(0xC0);  // jg loop_label (-64)
}

void CodeEmitter::emit_set_phr_even() {
    emit_cmp_rdx_1();
    emit_nops(50);
    const size_t je_patch = emit_je_rel32_placeholder();
    align_to(64);
    patch_rel32(je_patch, offset_);
    emit_nops(0x77);
}

void CodeEmitter::emit_set_phr_chain(size_t count) {
    emit_cmp_rdx_1();
    for (size_t i = 0; i < count; ++i) {
        const size_t je_patch = emit_je_rel32_placeholder();
        emit_nops(64);
        patch_rel32(je_patch, offset_);
        emit_nops(64);
    }
    emit_cmp_rdx_1();
    for (size_t i = 0; i < count; ++i) {
        const size_t jne_patch = emit_jne_rel32_placeholder();
        emit_nops(64);
        patch_rel32(jne_patch, offset_);
        emit_nops(64);
    }
}

MeasuredCallFn CodeEmitter::emit_measured_call_wrapper(size_t target_offset,
                                                         size_t num_counters) {
    if (num_counters < 1 || num_counters > 4) {
        throw std::invalid_argument(
            "emit_measured_call_wrapper supports 1..4 counters");
    }

    align_to(64);
    const size_t entry_off = offset_;

    // Prologue: save callee-saved regs (48B) + 56B frame => rsp % 16 == 0.
    emit_u8(0x53);                  // push rbx
    emit_u8(0x41); emit_u8(0x54);   // push r12
    emit_u8(0x41); emit_u8(0x55);   // push r13
    emit_u8(0x41); emit_u8(0x56);   // push r14
    emit_u8(0x41); emit_u8(0x57);   // push r15
    emit_u8(0x55);                  // push rbp
    emit_u8(0x48); emit_u8(0x83); emit_u8(0xEC); emit_u8(0x38);  // sub rsp, 56

    // Save args: r12=rdi, r13=rsi, r14=rdx, r15=rcx
    emit_u8(0x49); emit_u8(0x89); emit_u8(0xFC);  // mov r12, rdi
    emit_u8(0x49); emit_u8(0x89); emit_u8(0xF5);  // mov r13, rsi
    emit_u8(0x49); emit_u8(0x89); emit_u8(0xD6);  // mov r14, rdx
    emit_u8(0x49); emit_u8(0x89); emit_u8(0xCF);  // mov r15, rcx

    auto emit_cpuid_serialize = [this]() {
        emit_u8(0x31); emit_u8(0xC0);  // xor eax, eax
        emit_u8(0x0F); emit_u8(0xA2);  // cpuid
    };
    auto emit_rdtsc_rax = [this]() {
        emit_u8(0x0F); emit_u8(0x31);                  // rdtsc
        emit_u8(0x48); emit_u8(0xC1); emit_u8(0xE2); emit_u8(0x20);  // shl rdx, 32
        emit_u8(0x48); emit_u8(0x09); emit_u8(0xD0);   // or rax, rdx
    };
    auto emit_rdpmc_k_rax = [this](uint8_t k) {
        // mov ecx, dword ptr [r15 + 4*k]
        emit_u8(0x41); emit_u8(0x8B); emit_u8(0x4C); emit_u8(0x27);
        emit_u8(static_cast<uint8_t>(4U * k));
        emit_u8(0x0F); emit_u8(0x33);                  // rdpmc
        emit_u8(0x48); emit_u8(0xC1); emit_u8(0xE2); emit_u8(0x20);  // shl rdx, 32
        emit_u8(0x48); emit_u8(0x09); emit_u8(0xD0);   // or rax, rdx
    };

    // Start: serialize -> rdpmc[0..n-1] -> serialize -> rdtsc
    emit_cpuid_serialize();
    for (size_t k = 0; k < num_counters; ++k) {
        emit_rdpmc_k_rax(static_cast<uint8_t>(k));
        // mov qword ptr [rsp + 8*k], rax
        emit_u8(0x48); emit_u8(0x89); emit_u8(0x44); emit_u8(0x24);
        emit_u8(static_cast<uint8_t>(8U * k));
    }
    emit_cpuid_serialize();
    emit_rdtsc_rax();
    // mov qword ptr [rsp + 32], rax
    emit_u8(0x48); emit_u8(0x89); emit_u8(0x44); emit_u8(0x24); emit_u8(0x20);

    // Restore arg0 (rdi), arg1 (rsi) and direct call target_offset
    emit_u8(0x4C); emit_u8(0x89); emit_u8(0xE7);  // mov rdi, r12
    emit_u8(0x4C); emit_u8(0x89); emit_u8(0xEE);  // mov rsi, r13
    emit_u8(0xE8);                                // call rel32
    const size_t call_patch = offset_;
    emit_i32(0);
    patch_rel32(call_patch, target_offset);

    // End: serialize -> rdtsc -> serialize -> rdpmc[0..n-1]
    emit_cpuid_serialize();
    emit_rdtsc_rax();
    // sub rax, qword ptr [rsp + 32]
    emit_u8(0x48); emit_u8(0x2B); emit_u8(0x44); emit_u8(0x24); emit_u8(0x20);
    // mov qword ptr [r14], rax
    emit_u8(0x49); emit_u8(0x89); emit_u8(0x06);

    emit_cpuid_serialize();
    for (size_t k = 0; k < num_counters; ++k) {
        emit_rdpmc_k_rax(static_cast<uint8_t>(k));
        // sub rax, qword ptr [rsp + 8*k]
        emit_u8(0x48); emit_u8(0x2B); emit_u8(0x44); emit_u8(0x24);
        emit_u8(static_cast<uint8_t>(8U * k));
        // mov qword ptr [r14 + 8*(k+1)], rax
        emit_u8(0x49); emit_u8(0x89); emit_u8(0x46);
        emit_u8(static_cast<uint8_t>(8U * (k + 1U)));
    }

    // Epilogue
    emit_u8(0x48); emit_u8(0x83); emit_u8(0xC4); emit_u8(0x38);  // add rsp, 56
    emit_u8(0x5D);                  // pop rbp
    emit_u8(0x41); emit_u8(0x5F);   // pop r15
    emit_u8(0x41); emit_u8(0x5E);   // pop r14
    emit_u8(0x41); emit_u8(0x5D);   // pop r13
    emit_u8(0x41); emit_u8(0x5C);   // pop r12
    emit_u8(0x5B);                  // pop rbx
    emit_ret();

    return reinterpret_cast<MeasuredCallFn>(ptr_at(entry_off));
}

}  // namespace arrow_lake
