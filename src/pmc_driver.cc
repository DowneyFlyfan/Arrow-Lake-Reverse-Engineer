#include "pmc_driver.h"

#include <fcntl.h>
#include <linux/perf_event.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace arrow_lake {

namespace {

// Arrow Lake P-core (INTEL_GOLDCV, S_ID5) and E-core PMC event definitions
// derived from Agner Fog's PMCTestA.cpp (IDs 201..221, 320).
constexpr PmcEvent kPmcEvents[] = {
    {100, 0x3C, 0x00, 0x00, "CpuCycles"},
    {201, 0xC4, 0x01, 0x01, "BrTaken_P"},
    {202, 0xC4, 0x10, 0x00, "BrNTaken"},
    {203, 0xC4, 0x11, 0x01, "BrCond"},
    {204, 0xC4, 0x00, 0x00, "BrRetired"},
    {205, 0xC4, 0x80, 0x00, "BrIndir"},
    {206, 0xC5, 0x80, 0x00, "BrMispInd"},
    {207, 0xC5, 0x11, 0x01, "BrMispCon"},
    {208, 0xC5, 0x01, 0x01, "BrMisTak"},
    {209, 0xC5, 0x10, 0x00, "BrMisNTak"},
    {210, 0xC5, 0x00, 0x00, "BrMisAll"},
    {211, 0x60, 0x01, 0x00, "BrClear_P"},
    {212, 0xE6, 0x01, 0x00, "BrClear_E"},
    {213, 0xC5, 0x02, 0x00, "CallMis"},
    {214, 0xC5, 0x08, 0x00, "RetMis"},
    {215, 0xC5, 0xEB, 0x00, "BrMispInd_E"},
    {216, 0xC4, 0xEB, 0x00, "BrIndir_E"},
    {219, 0xC5, 0x7E, 0x00, "BrMispCon_E"},
    {220, 0xC5, 0x00, 0x00, "BrMisAll_E"},
    {221, 0xC4, 0x00, 0x00, "BrRetired_E"},
    {224, 0xC4, 0x20, 0x00, "BrNearTak_P"},
    {225, 0xE6, 0x04, 0x00, "BrClearUnc_E"},
    {226, 0xC4, 0xC0, 0x00, "BrNearTak_E"},
    {227, 0xC4, 0x7E, 0x00, "BrCond_E"},
    {228, 0xC4, 0x08, 0x00, "BrRet_P"},
    {229, 0xC4, 0xF7, 0x00, "BrRet_E"},
    {230, 0xC5, 0xF7, 0x00, "BrRetMisp_E"},
    {231, 0xE8, 0x00, 0x00, "BtClear_E"},
    {232, 0x79, 0x08, 0x00, "DsbUops_P"},
    {233, 0x80, 0x04, 0x00, "IcacheStalls_P"},
    {234, 0x80, 0x02, 0x00, "IcacheMiss_E"},
    {236, 0xC4, 0x10, 0x00, "BrCondNT_P"},
    {237, 0xC4, 0x7F, 0x00, "BrCondNT_E"},
    // Arrow Lake frontend events (P-core Lion Cove)
    {241, 0x79, 0x04, 0x00, "MiteUops_P"},
    {242, 0x79, 0x20, 0x00, "MsUops_P"},
    {243, 0x61, 0x02, 0x00, "Dsb2MitePen_P"},
    {244, 0x87, 0x01, 0x00, "DecodeLcp_P"},
    {245, 0xA8, 0x01, 0x00, "LsdUops_P"},
    {246, 0xAE, 0x01, 0x00, "UopsIssued_P"},
    {247, 0x11, 0x20, 0x01, "ItlbStlbHit_P"},
    {248, 0x11, 0x0E, 0x00, "ItlbWalk_P"},
    {249, 0x24, 0x44, 0x00, "L2CodeHit_P"},
    {250, 0x24, 0x24, 0x00, "L2CodeMiss_P"},
    {251, 0x83, 0x04, 0x00, "IcacheTagStall_P"},
    {252, 0x9C, 0x01, 0x00, "IdqBubbles_P"},
    {253, 0x9C, 0x04, 0x00, "IdqFetchLat_P"},
    {254, 0x76, 0x01, 0x00, "Dec0Uops_P"},
    // Arrow Lake frontend events (E-core Skymont)
    {260, 0x80, 0x03, 0x00, "IcacheAcc_E"},
    {261, 0x80, 0x01, 0x00, "IcacheHit_E"},
    {262, 0x85, 0x20, 0x00, "ItlbStlbHit_E"},
    {263, 0x85, 0x0E, 0x00, "ItlbWalk_E"},
    {264, 0x0E, 0x00, 0x00, "UopsIssued_E"},
    {265, 0xC2, 0x00, 0x00, "UopsRetAll_E"},
    {266, 0xC2, 0x04, 0x00, "UopsRetLsd_E"},
    {267, 0xE9, 0x01, 0x00, "PredecWrong_E"},
    {268, 0xE7, 0x01, 0x00, "MsEntry_E"},
    {269, 0x71, 0x20, 0x00, "FeIcache_E"},
    {270, 0x71, 0x10, 0x00, "FeItlb_E"},
    {271, 0x71, 0x08, 0x00, "FeDecode_E"},
    {272, 0x71, 0x04, 0x00, "FePredec_E"},
    {273, 0x71, 0x40, 0x00, "FeResteer_E"},
    {320, 0x24, 0x21, 0x00, "L2_Miss"},
};

// MSRdrv.c always copies MAX_QUE_ENTRIES (512) * 16 = 8192 bytes from/to user
// space, so caller buffers must have at least 512 entries.
constexpr size_t kMsrQueueCapacity = 513;

MsrInOut make_cmd(MsrCommand cmd,
                  uint32_t reg = 0,
                  uint32_t lo = 0,
                  uint32_t hi = 0) {
    MsrInOut entry{};
    entry.msr_command = static_cast<uint32_t>(cmd);
    entry.register_number = reg;
    entry.val[0] = lo;
    entry.val[1] = hi;
    return entry;
}

bool cpulist_contains(const std::string& path, int target_cpu) {
    std::ifstream in(path);
    if (!in.is_open()) {
        return false;
    }
    std::string spec;
    std::getline(in, spec);
    std::stringstream ss(spec);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) {
            continue;
        }
        const size_t dash = token.find('-');
        if (dash == std::string::npos) {
            if (std::stoi(token) == target_cpu) {
                return true;
            }
        } else {
            const int lo = std::stoi(token.substr(0, dash));
            const int hi = std::stoi(token.substr(dash + 1));
            if (target_cpu >= lo && target_cpu <= hi) {
                return true;
            }
        }
    }
    return false;
}

uint32_t detect_pmu_type(int core_id) {
    const char* candidates[] = {"cpu_core", "cpu_atom", "cpu"};
    for (const char* dev : candidates) {
        const std::string base =
            std::string("/sys/bus/event_source/devices/") + dev;
        if (std::string(dev) == "cpu" ||
            cpulist_contains(base + "/cpus", core_id)) {
            std::ifstream type_in(base + "/type");
            uint32_t pmu_type = 0;
            if (type_in >> pmu_type) {
                return pmu_type;
            }
        }
    }
    return PERF_TYPE_RAW;
}

int perf_event_open_sys(struct perf_event_attr* attr,
                        pid_t pid,
                        int cpu,
                        int group_fd,
                        unsigned long flags) {
    return static_cast<int>(
        syscall(SYS_perf_event_open, attr, pid, cpu, group_fd, flags));
}

}  // namespace

std::optional<PmcEvent> lookup_pmc_event(int id) {
    for (const auto& ev : kPmcEvents) {
        if (ev.id == id) {
            return ev;
        }
    }
    return std::nullopt;
}

bool is_atom_core(int core_id) {
    return cpulist_contains("/sys/bus/event_source/devices/cpu_atom/cpus",
                            core_id);
}

std::vector<int> parse_counter_ids(const std::string& csv) {
    std::vector<int> ids;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) {
            continue;
        }
        size_t pos = 0;
        int val = std::stoi(item, &pos);
        if (pos != item.size()) {
            throw std::invalid_argument("Invalid counter ID: " + item);
        }
        ids.push_back(val);
    }
    if (ids.empty()) {
        throw std::invalid_argument("Counter list must not be empty");
    }
    if (ids.size() > kMaxPmcCounters) {
        throw std::invalid_argument("Too many counters requested (max 8)");
    }
    return ids;
}

void pin_to_core(int core_id) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(core_id, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) != 0) {
        throw std::runtime_error("sched_setaffinity failed for core " +
                                 std::to_string(core_id) + ": " +
                                 std::strerror(errno));
    }
    sched_yield();
}

void set_high_priority() {
    setpriority(PRIO_PROCESS, 0, PRIO_MIN);
}

void restore_normal_priority() {
    setpriority(PRIO_PROCESS, 0, 0);
}

void warmup_cpu(uint64_t iterations) {
    volatile uint64_t acc = 1;
    for (uint64_t i = 0; i < iterations; ++i) {
        acc = acc * 6364136223846793005ULL + 1ULL;
    }
    (void)acc;
}

PmcSession::PmcSession(int core_id, const std::vector<int>& counter_ids)
    : core_id_(core_id) {
    if (counter_ids.empty() || counter_ids.size() > kMaxPmcCounters) {
        throw std::invalid_argument("Invalid counter count");
    }

    for (int id : counter_ids) {
        auto ev = lookup_pmc_event(id);
        if (!ev) {
            throw std::invalid_argument("Unknown PMC counter ID: " +
                                        std::to_string(id));
        }
        events_.push_back(*ev);
    }

    // Pin before querying PMU topology or opening per-thread perf events.
    pin_to_core(core_id_);

    int perf_errno = 0;
    if (try_init_perf_event(perf_errno)) {
        backend_ = PmcBackend::kPerfEvent;
        return;
    }

    std::string msr_err;
    if (try_init_msr_driver(msr_err)) {
        backend_ = PmcBackend::kMsrDriver;
        return;
    }

    throw std::runtime_error(
        "Unable to initialize PMCs.\n"
        "  perf_event_open failed: " +
        std::string(std::strerror(perf_errno)) +
        "\n"
        "  /dev/MSRdrv fallback failed: " +
        msr_err +
        "\n"
        "Recommended safe fix (no kernel module needed):\n"
        "  sudo sysctl -w kernel.perf_event_paranoid=2\n"
        "To persist across reboots:\n"
        "  echo 'kernel.perf_event_paranoid = 2' | sudo tee "
        "/etc/sysctl.d/99-perf.conf");
}

PmcSession::~PmcSession() {
    if (backend_ == PmcBackend::kPerfEvent) {
        if (!perf_fds_.empty()) {
            (void)ioctl(perf_fds_[0], PERF_EVENT_IOC_DISABLE,
                        PERF_IOC_FLAG_GROUP);
        }
        cleanup_perf_event();
        return;
    }

    if (msr_fd_ < 0) {
        return;
    }
    std::array<MsrInOut, kMsrQueueCapacity> queue{};
    size_t idx = 0;
    queue[idx++] = make_cmd(MsrCommand::kProcSet, 0,
                            static_cast<uint32_t>(core_id_), 0);
    queue[idx++] = make_cmd(MsrCommand::kPmcDisable, 0, 0, 0);
    queue[idx++] = make_cmd(MsrCommand::kMsrWrite, 0x38F, 0, 0);
    for (size_t k = 0; k < events_.size(); ++k) {
        const uint32_t reg_idx = static_cast<uint32_t>(k);
        queue[idx++] = make_cmd(MsrCommand::kMsrWrite, 0x186U + reg_idx, 0, 0);
        queue[idx++] = make_cmd(MsrCommand::kMsrWrite, 0xC1U + reg_idx, 0, 0);
    }
    queue[idx++] = make_cmd(MsrCommand::kMsrStop);
    (void)ioctl(msr_fd_, kIoctlProcessList, queue.data());
    close(msr_fd_);
    msr_fd_ = -1;
}

bool PmcSession::try_init_perf_event(int& last_errno) {
    const uint32_t pmu_type = detect_pmu_type(core_id_);
    const long page_sz = sysconf(_SC_PAGESIZE);
    mmap_len_ = (page_sz > 0) ? static_cast<size_t>(page_sz) : 4096ULL;

    int group_fd = -1;
    for (size_t k = 0; k < events_.size(); ++k) {
        const auto& ev = events_[k];
        struct perf_event_attr attr{};
        attr.size = sizeof(attr);
        attr.type = pmu_type;
        // Arrow Lake PMU format: event=config[0:7], umask=config[8:15,40:47]
        attr.config = (static_cast<uint64_t>(ev.event) & 0xFFULL) |
                      ((static_cast<uint64_t>(ev.umask) & 0xFFULL) << 8) |
                      ((static_cast<uint64_t>(ev.umask_ext) & 0xFFULL) << 40);
        attr.disabled = (k == 0) ? 1U : 0U;
        attr.pinned = (k == 0) ? 1U : 0U;
        attr.exclude_kernel = 1U;
        attr.exclude_hv = 1U;

        const int fd = perf_event_open_sys(&attr, 0, -1, group_fd, 0);
        if (fd < 0) {
            last_errno = errno;
            cleanup_perf_event();
            return false;
        }
        if (k == 0) {
            group_fd = fd;
        }
        perf_fds_.push_back(fd);

        void* page = mmap(nullptr, mmap_len_, PROT_READ, MAP_SHARED, fd, 0);
        if (page == MAP_FAILED) {
            perf_mmaps_.push_back(nullptr);
        } else {
            perf_mmaps_.push_back(
                static_cast<perf_event_mmap_page*>(page));
        }
    }

    if (ioctl(perf_fds_[0], PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP) != 0 ||
        ioctl(perf_fds_[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP) != 0) {
        last_errno = errno;
        cleanup_perf_event();
        return false;
    }

    // Cache direct RDPMC register indices for branch-free user-space reads.
    bool all_rdpmc = true;
    uint16_t width = 48;
    for (size_t k = 0; k < events_.size(); ++k) {
        const perf_event_mmap_page* pc = perf_mmaps_[k];
        if (pc == nullptr || pc->cap_user_rdpmc == 0 || pc->index == 0) {
            all_rdpmc = false;
            break;
        }
        hw_indices_[k] = pc->index - 1U;
        width = pc->pmc_width;
    }
    fast_rdpmc_ = all_rdpmc;
    if (all_rdpmc) {
        bit_width_ = width;
        counter_mask_ = (width == 0 || width >= 64)
                            ? ~0ULL
                            : ((1ULL << width) - 1ULL);
    }
    return true;
}

void PmcSession::cleanup_perf_event() {
    fast_rdpmc_ = false;
    for (perf_event_mmap_page* page : perf_mmaps_) {
        if (page != nullptr) {
            munmap(page, mmap_len_);
        }
    }
    perf_mmaps_.clear();
    for (int fd : perf_fds_) {
        if (fd >= 0) {
            close(fd);
        }
    }
    perf_fds_.clear();
}

bool PmcSession::try_init_msr_driver(std::string& err_msg) {
    uint32_t eax = 0;
    uint32_t ebx = 0;
    uint32_t ecx = 0;
    uint32_t edx = 0;
    cpuid(0x0A, 0, eax, ebx, ecx, edx);

    const uint32_t version = eax & 0xFFU;
    if (version == 0) {
        err_msg = "Architectural PMU not reported by CPUID 0x0A";
        return false;
    }
    num_hw_pmcs_ = (eax >> 8) & 0xFFU;
    bit_width_ = (eax >> 16) & 0xFFU;
    num_fixed_pmcs_ = edx & 0x1FU;
    if (bit_width_ == 0 || bit_width_ >= 64) {
        counter_mask_ = ~0ULL;
    } else {
        counter_mask_ = (1ULL << bit_width_) - 1ULL;
    }

    if (events_.size() > num_hw_pmcs_) {
        err_msg = "Requested " + std::to_string(events_.size()) +
                  " counters, core " + std::to_string(core_id_) +
                  " supports " + std::to_string(num_hw_pmcs_);
        return false;
    }

    msr_fd_ = open("/dev/MSRdrv", O_RDONLY);
    if (msr_fd_ < 0) {
        err_msg = std::strerror(errno);
        return false;
    }

    std::array<MsrInOut, kMsrQueueCapacity> queue{};
    size_t idx = 0;
    queue[idx++] = make_cmd(MsrCommand::kProcSet, 0,
                            static_cast<uint32_t>(core_id_), 0);
    queue[idx++] = make_cmd(MsrCommand::kPmcEnable, 0, 0, 0);

    const uint32_t pmc_enable_mask =
        (num_hw_pmcs_ >= 32) ? 0xFFFFFFFFU : ((1U << num_hw_pmcs_) - 1U);
    const uint32_t fixed_enable_mask =
        (num_fixed_pmcs_ >= 32) ? 0xFFFFFFFFU : ((1U << num_fixed_pmcs_) - 1U);

    queue[idx++] = make_cmd(MsrCommand::kMsrWrite, 0x38F, pmc_enable_mask,
                            fixed_enable_mask);

    for (size_t k = 0; k < events_.size(); ++k) {
        const auto& ev = events_[k];
        const uint32_t evtsel_lo =
            ev.event | (ev.umask << 8) | (1U << 16) | (1U << 22);
        const uint32_t evtsel_hi = ev.umask_ext;
        const uint32_t reg_idx = static_cast<uint32_t>(k);
        queue[idx++] = make_cmd(MsrCommand::kMsrWrite, 0x186U + reg_idx,
                                evtsel_lo, evtsel_hi);
        queue[idx++] = make_cmd(MsrCommand::kMsrWrite, 0xC1U + reg_idx, 0, 0);
        hw_indices_[k] = reg_idx;
    }
    queue[idx++] = make_cmd(MsrCommand::kMsrStop);

    if (ioctl(msr_fd_, kIoctlProcessList, queue.data()) < 0) {
        err_msg = std::string("ioctl failed: ") + std::strerror(errno);
        close(msr_fd_);
        msr_fd_ = -1;
        return false;
    }
    fast_rdpmc_ = true;
    return true;
}

uint64_t PmcSession::read_perf_counter(size_t idx) const {
    const perf_event_mmap_page* pc = perf_mmaps_[idx];
    if (pc != nullptr && pc->cap_user_rdpmc) {
        uint32_t seq = 0;
        uint32_t index = 0;
        int64_t offset = 0;
        uint16_t width = 0;
        uint64_t pmc_val = 0;
        do {
            seq = __atomic_load_n(&pc->lock, __ATOMIC_ACQUIRE);
            __asm__ __volatile__("" : : : "memory");
            index = pc->index;
            offset = pc->offset;
            width = pc->pmc_width;
            if (index != 0) {
                pmc_val = rdpmc(index - 1U);
            }
            __asm__ __volatile__("" : : : "memory");
        } while (__atomic_load_n(&pc->lock, __ATOMIC_RELAXED) != seq ||
                 (seq & 1U) != 0);

        if (index != 0) {
            if (width > 0 && width < 64) {
                const uint32_t shift = 64U - width;
                pmc_val = static_cast<uint64_t>(
                    static_cast<int64_t>(pmc_val << shift) >> shift);
            }
            return static_cast<uint64_t>(offset) + pmc_val;
        }
    }

    uint64_t val = 0;
    const ssize_t n = read(perf_fds_[idx], &val, sizeof(val));
    return (n == sizeof(val)) ? val : 0;
}

PmcSample PmcSession::sample_start() const {
    PmcSample s{};
    serialize();
    for (size_t k = 0; k < events_.size(); ++k) {
        s.counters[k] = (backend_ == PmcBackend::kPerfEvent)
                            ? read_perf_counter(k)
                            : rdpmc(static_cast<uint32_t>(k));
    }
    serialize();
    s.cycles = rdtsc();
    return s;
}

PmcSample PmcSession::sample_end(const PmcSample& start) const {
    PmcSample delta{};
    serialize();
    const uint64_t end_cycles = rdtsc();
    serialize();
    delta.cycles = end_cycles - start.cycles;
    for (size_t k = 0; k < events_.size(); ++k) {
        if (backend_ == PmcBackend::kPerfEvent) {
            const uint64_t end_cnt = read_perf_counter(k);
            delta.counters[k] = end_cnt - start.counters[k];
        } else {
            const uint64_t end_cnt = rdpmc(static_cast<uint32_t>(k));
            delta.counters[k] = (end_cnt - start.counters[k]) & counter_mask_;
        }
    }
    return delta;
}

}  // namespace arrow_lake
