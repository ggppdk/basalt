// src/models/deepseek41/prefill_diagnostics.hpp - opt-in prompt memory and host-stage diagnostics.
#pragma once

#include "basalt/core/diag.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>

namespace basalt::models::deepseek41::prefill_diag {

inline bool enabled() { return core::diagnostics().prefill_memory; }

template <class T>
double mib(T bytes) {
    return static_cast<double>(bytes) / 1048576.0;
}

// The caller does not need to set the device; the query is read-only and restores it.
inline void log_memory(int device, const char* stage) {
    if (!enabled()) return;
    core::OnDevice here(device);
    size_t cuda_free = 0, cuda_total = 0;
    const cudaError_t cuda_status = cudaMemGetInfo(&cuda_free, &cuda_total);
    size_t nvml_free = 0, nvml_total = 0;
    const bool nvml_ok = core::nvml_device_memory(nvml_free, nvml_total);
    uint64_t capped_free = 0, capped_total = 0;
    std::string why;
    const bool capped_ok = core::device_memory(device, capped_free, capped_total, why);
    basalt::log::info("basalt deepseek41",
                      "PREFILL-DIAG %s dev=%d cuda_status=%d cuda_free=%.3fMiB cuda_total=%.3fMiB "
                      "nvml=%d nvml_free=%.3fMiB nvml_total=%.3fMiB capped=%d capped_free=%.3fMiB "
                      "capped_total=%.3fMiB",
                      stage, device, (int) cuda_status, mib(cuda_free), mib(cuda_total), nvml_ok ? 1 : 0,
                      mib(nvml_free), mib(nvml_total), capped_ok ? 1 : 0, mib(capped_free), mib(capped_total));
    if (!capped_ok)
        basalt::log::info("basalt deepseek41", "PREFILL-DIAG %s memory_query=%s", stage, why.c_str());
}

inline void log_host(const char* stage, int layer, int64_t detail, double ms) {
    if (!enabled()) return;
    basalt::log::info("basalt deepseek41", "PREFILL-HOST %s layer=%d detail=%lld ms=%.3f", stage, layer,
                      (long long) detail, ms);
}

// Aggregates non-STQ synchronous expert-blob reads without one log line per read. The caller logs after its existing joins.
struct ReadStats {
    void record(uint64_t bytes, double queue_ms, double read_ms, bool ok);
    void merge(const ReadStats& other);
    void log(const char* path, int layer, int chunk, const core::trace::Clock::time_point& group_start);

private:
    uint64_t reads_ = 0, bytes_ = 0, failed_ = 0;
    double queue_ms_ = 0, read_ms_ = 0, max_read_ms_ = 0;
};

// Times one pread_all call. The referenced result is set by the caller before this object leaves scope. With
// diagnostics off the constructor and destructor do not read the clock or touch NVTX.
class ReadTimer {
public:
    ReadTimer(ReadStats& stats, uint64_t bytes, const core::trace::Clock::time_point& group_start, const bool& ok)
        : stats_(&stats), bytes_(bytes), group_start_(group_start), ok_(ok), enabled_(prefill_diag::enabled()) {
        if (enabled_) t0_ = core::trace::Clock::now();
    }
    ReadTimer(const ReadTimer&) = delete;
    ReadTimer& operator=(const ReadTimer&) = delete;
    ~ReadTimer() {
        if (!enabled_) return;
        const core::trace::Clock::time_point t1 = core::trace::Clock::now();
        const double read_ms = std::chrono::duration<double, std::milli>(t1 - t0_).count();
        const double queue_ms = std::chrono::duration<double, std::milli>(t0_ - group_start_).count();
        stats_->record(bytes_, queue_ms, read_ms, ok_);
    }

private:
    ReadStats* stats_;
    uint64_t bytes_;
    core::trace::Clock::time_point group_start_;
    const bool& ok_;
    bool enabled_;
    core::trace::Clock::time_point t0_{};
};

#if BASALT_TRACE_NVTX
inline nvtxStringHandle_t host_label(const char* stage) {
    static const char* names[] = {"layer", "chunk", "attention", "ffn", "ffn_routed", "ffn_ahead",
                                  "ids", "stage", "ahead_start", "join", "run", "loan", "workspace",
                                  "kv", "reclaim", "engram", "peer"};
    static nvtxStringHandle_t handles[sizeof(names) / sizeof(names[0])] = {};
    static const bool init = [] {
        for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i)
            handles[i] = nvtxDomainRegisterStringA(core::trace::domain(), names[i]);
        return true;
    }();
    (void) init;
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i)
        if (std::strcmp(stage, names[i]) == 0) return handles[i];
    return handles[0];
}
#endif

// A host-only timer. With diagnostics off it does not read the clock or touch NVTX. Stage is a string literal.
class HostTimer {
public:
    HostTimer(const char* stage, int layer, int64_t detail)
        : stage_(stage), layer_(layer), detail_(detail), enabled_(prefill_diag::enabled()) {
        if (!enabled_) return;
        t0_ = core::trace::Clock::now();
#if BASALT_TRACE_NVTX
        auto a = core::trace::attrs(core::trace::Site::kGeneric, layer_);
        a.message.registered = host_label(stage_);
        nvtxDomainRangePushEx(core::trace::domain(), &a);
        pushed_ = true;
#endif
    }
    HostTimer(const HostTimer&) = delete;
    HostTimer& operator=(const HostTimer&) = delete;
    ~HostTimer() {
        if (!enabled_) return;
        const core::trace::Clock::time_point t1 = core::trace::Clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0_).count();
#if BASALT_TRACE_NVTX
        if (pushed_) {
            nvtxDomainRangePop(core::trace::domain());
            pushed_ = false;
        }
#endif
        log_host(stage_, layer_, detail_, ms);
    }

private:
    const char* stage_;
    int layer_;
    int64_t detail_;
    bool enabled_;
    core::trace::Clock::time_point t0_{};
    bool pushed_ = false;
};

}  // namespace basalt::models::deepseek41::prefill_diag
