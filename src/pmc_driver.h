#ifndef ARROW_LAKE_SRC_PMC_DRIVER_H_
#define ARROW_LAKE_SRC_PMC_DRIVER_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <sys/ioctl.h>

struct perf_event_mmap_page;

namespace arrow_lake {

// Commands shared with the optional /dev/MSRdrv kernel module (Agner Fog
// MSRDriver.h).
enum class MsrCommand : uint32_t {
    kMsrIgnore = 0,
    kMsrStop = 1,
    kMsrRead = 2,
    kMsrWrite = 3,
    kCrRead = 4,
    kCrWrite = 5,
    kPmcEnable = 6,
    kPmcDisable = 7,
    kProcGet = 8,
    kProcSet = 9,
    kUnused1 = 0x7fffffffU,
};

// Binary-compatible queue entry for /dev/MSRdrv IOCTL_PROCESS_LIST.
struct MsrInOut {
    uint32_t msr_command;
    uint32_t register_number;
    union {
        int64_t value;
        uint32_t val[2];
    };
};

static_assert(sizeof(MsrInOut) == 16, "MsrInOut must be 16 bytes");
static_assert(offsetof(MsrInOut, value) == 8,
              "MsrInOut::value offset must be 8");

inline constexpr unsigned int kMsrDevMajor = 249;
inline constexpr unsigned long kIoctlProcessList = _IO(kMsrDevMajor, 1);
inline constexpr size_t kMaxPmcCounters = 8;

enum class PmcBackend { kPerfEvent, kMsrDriver };

struct PmcEvent {
    int id;
    uint32_t event;
    uint32_t umask;
    uint32_t umask_ext;
    const char *name;
};

struct PmcSample {
    uint64_t cycles = 0;
    std::array<uint64_t, kMaxPmcCounters> counters{};
};

std::optional<PmcEvent> lookup_pmc_event(int id);
std::vector<int> parse_counter_ids(const std::string &csv);
bool is_atom_core(int core_id);

// Low-level x86-64 inline assembly primitives.
inline void cpuid(uint32_t leaf, uint32_t subleaf, uint32_t &eax, uint32_t &ebx,
                  uint32_t &ecx, uint32_t &edx) {
    __asm__ __volatile__("cpuid"
                         : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
                         : "a"(leaf), "c"(subleaf));
}

inline void serialize() {
    __asm__ __volatile__("xorl %%eax, %%eax\n\tcpuid"
                         :
                         :
                         : "%eax", "%ebx", "%ecx", "%edx", "memory");
}

inline void mfence() { __asm__ __volatile__("mfence" : : : "memory"); }

inline void clflush(const void *addr) {
    __asm__ __volatile__("clflush (%0)" : : "r"(addr) : "memory");
}

inline uint64_t rdtsc() {
    uint32_t lo = 0;
    uint32_t hi = 0;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

inline uint64_t rdpmc(uint32_t counter_idx) {
    uint32_t lo = 0;
    uint32_t hi = 0;
    __asm__ __volatile__("rdpmc" : "=a"(lo), "=d"(hi) : "c"(counter_idx));
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

inline uint64_t rdrand_bit() {
    uint64_t val = 0;
    unsigned char ok = 0;
    do {
        __asm__ __volatile__("rdrand %0\n\tsetc %1" : "=r"(val), "=qm"(ok));
    } while (!ok);
    return val & 1ULL;
}

void pin_to_core(int core_id);
void set_high_priority();
void restore_normal_priority();
void warmup_cpu(uint64_t iterations = 100000);

// RAII session that configures Intel general-purpose PMCs via Linux
// perf_event_open (with optional /dev/MSRdrv fallback) and reads samples via
// RDPMC / RDTSC.
class PmcSession {
  public:
    PmcSession(int core_id, const std::vector<int> &counter_ids);
    ~PmcSession();

    PmcSession(const PmcSession &) = delete;
    PmcSession &operator=(const PmcSession &) = delete;

    PmcBackend backend() const { return backend_; }
    bool can_fast_rdpmc() const { return fast_rdpmc_; }
    const uint32_t *hw_indices() const { return hw_indices_.data(); }
    uint64_t counter_mask() const { return counter_mask_; }
    size_t num_counters() const { return events_.size(); }
    const std::vector<PmcEvent> &events() const { return events_; }

    PmcSample sample_start() const;
    PmcSample sample_end(const PmcSample &start) const;

    // Unconditionally branch-free 2-counter and 3-counter RDPMC helpers
    // (caller must check can_fast_rdpmc() outside the measured window).
    inline PmcSample sample_start_fast_2() const {
        PmcSample s{};
        const uint32_t i0 = hw_indices_[0];
        const uint32_t i1 = hw_indices_[1];
        serialize();
        s.counters[0] = rdpmc(i0);
        s.counters[1] = rdpmc(i1);
        serialize();
        s.cycles = rdtsc();
        return s;
    }

    inline PmcSample sample_end_fast_2(const PmcSample &start) const {
        PmcSample delta{};
        const uint32_t i0 = hw_indices_[0];
        const uint32_t i1 = hw_indices_[1];
        serialize();
        const uint64_t end_cycles = rdtsc();
        serialize();
        const uint64_t c0 = rdpmc(i0);
        const uint64_t c1 = rdpmc(i1);
        delta.cycles = end_cycles - start.cycles;
        delta.counters[0] = (c0 - start.counters[0]) & counter_mask_;
        delta.counters[1] = (c1 - start.counters[1]) & counter_mask_;
        return delta;
    }

    inline PmcSample sample_start_fast_3() const {
        PmcSample s{};
        const uint32_t i0 = hw_indices_[0];
        const uint32_t i1 = hw_indices_[1];
        const uint32_t i2 = hw_indices_[2];
        serialize();
        s.counters[0] = rdpmc(i0);
        s.counters[1] = rdpmc(i1);
        s.counters[2] = rdpmc(i2);
        serialize();
        s.cycles = rdtsc();
        return s;
    }

    inline PmcSample sample_end_fast_3(const PmcSample &start) const {
        PmcSample delta{};
        const uint32_t i0 = hw_indices_[0];
        const uint32_t i1 = hw_indices_[1];
        const uint32_t i2 = hw_indices_[2];
        serialize();
        const uint64_t end_cycles = rdtsc();
        serialize();
        const uint64_t c0 = rdpmc(i0);
        const uint64_t c1 = rdpmc(i1);
        const uint64_t c2 = rdpmc(i2);
        delta.cycles = end_cycles - start.cycles;
        delta.counters[0] = (c0 - start.counters[0]) & counter_mask_;
        delta.counters[1] = (c1 - start.counters[1]) & counter_mask_;
        delta.counters[2] = (c2 - start.counters[2]) & counter_mask_;
        return delta;
    }

    // Inline, branch-free 2-counter and 3-counter sampling paths when
    // fast_rdpmc_ is enabled (zero branches inside the measured window).
    inline PmcSample sample_start_2() const {
        if (!fast_rdpmc_) {
            return sample_start();
        }
        return sample_start_fast_2();
    }

    inline PmcSample sample_end_2(const PmcSample &start) const {
        if (!fast_rdpmc_) {
            return sample_end(start);
        }
        return sample_end_fast_2(start);
    }

    inline PmcSample sample_start_3() const {
        if (!fast_rdpmc_) {
            return sample_start();
        }
        return sample_start_fast_3();
    }

    inline PmcSample sample_end_3(const PmcSample &start) const {
        if (!fast_rdpmc_) {
            return sample_end(start);
        }
        return sample_end_fast_3(start);
    }

  private:
    bool try_init_perf_event(int &last_errno);
    bool try_init_msr_driver(std::string &err_msg);
    void cleanup_perf_event();
    uint64_t read_perf_counter(size_t idx) const;

    PmcBackend backend_ = PmcBackend::kPerfEvent;
    int core_id_ = 0;
    std::vector<PmcEvent> events_;
    bool fast_rdpmc_ = false;
    std::array<uint32_t, kMaxPmcCounters> hw_indices_{};

    // Linux perf_event_open state
    std::vector<int> perf_fds_;
    std::vector<perf_event_mmap_page *> perf_mmaps_;
    size_t mmap_len_ = 0;

    // Optional /dev/MSRdrv fallback state
    int msr_fd_ = -1;
    uint32_t num_hw_pmcs_ = 0;
    uint32_t num_fixed_pmcs_ = 0;
    uint32_t bit_width_ = 48;
    uint64_t counter_mask_ = (1ULL << 48) - 1ULL;
};

} // namespace arrow_lake

#endif // ARROW_LAKE_SRC_PMC_DRIVER_H_
