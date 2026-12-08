#ifndef ARROW_LAKE_SRC_CODE_EMITTER_H_
#define ARROW_LAKE_SRC_CODE_EMITTER_H_

#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>

namespace arrow_lake {

using VoidFn = void (*)();
// Direct-call wrapper: calls emitted target_offset directly (rel32) inside a
// branch-free RDPMC/RDTSC window; writes cycles to out_deltas[0] and counter
// deltas to out_deltas[1..num_counters].
using MeasuredCallFn = void (*)(uint64_t arg0, void *arg1, uint64_t *out_deltas,
                                const uint32_t *hw_indices);

// Maps 4 KiB pages at exact virtual addresses for BTB index/tag/associativity
// microbenchmarks. Deduplicates shared pages and enforces RX permissions.
class FixedPageMapper {
  public:
    FixedPageMapper() = default;
    ~FixedPageMapper();

    FixedPageMapper(const FixedPageMapper &) = delete;
    FixedPageMapper &operator=(const FixedPageMapper &) = delete;

    void write_bytes(uintptr_t addr, const uint8_t *data, size_t len);
    VoidFn emit_cond_je_stub(uintptr_t addr);
    VoidFn emit_direct_jmp_stub(uintptr_t addr);
    void finalize_rx();

  private:
    void ensure_page_mapped(uintptr_t page_addr);

    std::unordered_set<uintptr_t> mapped_pages_;
    std::vector<std::pair<uintptr_t, uintptr_t>> placed_spans_;
    bool finalized_ = false;
};

// Contiguous 64 KiB-aligned executable buffer allocated via mmap.
class CodeBuffer {
  public:
    explicit CodeBuffer(size_t min_usable_bytes);
    ~CodeBuffer();

    CodeBuffer(const CodeBuffer &) = delete;
    CodeBuffer &operator=(const CodeBuffer &) = delete;

    uint8_t *data() { return reinterpret_cast<uint8_t *>(aligned_start_); }
    const uint8_t *data() const {
        return reinterpret_cast<const uint8_t *>(aligned_start_);
    }
    size_t capacity() const { return capacity_; }
    uintptr_t base_addr() const { return aligned_start_; }

    void finalize_rx();

  private:
    void *raw_base_ = nullptr;
    size_t alloc_size_ = 0;
    uintptr_t aligned_start_ = 0;
    size_t capacity_ = 0;
    bool finalized_ = false;
};

// Minimal x86-64 machine-code emitter targeting a 64 KiB-aligned CodeBuffer.
class CodeEmitter {
  public:
    explicit CodeEmitter(CodeBuffer &buffer) : buffer_(buffer) {}

    size_t offset() const { return offset_; }
    uintptr_t current_addr() const { return buffer_.base_addr() + offset_; }
    void *ptr_at(size_t off) const {
        return reinterpret_cast<void *>(buffer_.base_addr() + off);
    }

    void emit_u8(uint8_t byte);
    void emit_u32(uint32_t val);
    void emit_i32(int32_t val);
    void emit_nops(size_t count);
    void align_to(size_t alignment);

    void emit_ret();
    void emit_mfence();
    void emit_mov_rdx_rdi();
    void emit_cmp_rdx_1();
    void emit_cmove_r10_r9();
    void emit_jmp_r10();
    void emit_mov_r11_mem_rsi();

    size_t emit_lea_r10_rip_placeholder();
    size_t emit_lea_r9_rip_placeholder();
    size_t emit_jmp_rel32_placeholder();
    size_t emit_je_rel32_placeholder();
    size_t emit_jne_rel32_placeholder();
    void patch_rel32(size_t patch_offset, size_t target_offset);

    void emit_shift_phr(uint32_t count);
    void emit_set_phr_even();
    void emit_set_phr_chain(size_t count);
    MeasuredCallFn emit_measured_call_wrapper(size_t target_offset,
                                              size_t num_counters);

  private:
    void ensure_space(size_t bytes) const;

    CodeBuffer &buffer_;
    size_t offset_ = 0;
};

} // namespace arrow_lake

#endif // ARROW_LAKE_SRC_CODE_EMITTER_H_
