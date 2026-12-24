// src/core/expert_tier_diag.cpp - read-only memory and residency diagnostics for prompt investigation.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::core {
namespace {

template <class T>
double mib(T bytes) {
    return static_cast<double>(bytes) / 1048576.0;
}

}  // namespace

void ExpertTier::diagnostic_log(const char* stage, bool layers) const {
    if (!diagnostics().prefill_memory) return;

    size_t cuda_free = 0, cuda_total = 0;
    const cudaError_t cuda_status = cudaMemGetInfo(&cuda_free, &cuda_total);
    size_t nvml_free = 0, nvml_total = 0;
    const bool nvml_ok = nvml_device_memory(nvml_free, nvml_total);
    uint64_t capped_free = 0, capped_total = 0;
    std::string why;
    const bool capped_ok = device_memory(-1, capped_free, capped_total, why);
    int current_device = -1;
    (void) cudaGetDevice(&current_device);

    basalt::log::info(s_.area.c_str(),
                      "PREFILL-DIAG %s dev=%d cuda_status=%d cuda_free=%.3fMiB cuda_total=%.3fMiB "
                      "nvml=%d nvml_free=%.3fMiB nvml_total=%.3fMiB capped=%d capped_free=%.3fMiB "
                      "capped_total=%.3fMiB floor=%.3fMiB",
                      stage, current_device, (int) cuda_status, mib(cuda_free), mib(cuda_total), nvml_ok ? 1 : 0,
                      mib(nvml_free), mib(nvml_total), capped_ok ? 1 : 0, mib(capped_free), mib(capped_total),
                      mib(free_floor_));
    if (!capped_ok)
        basalt::log::info(s_.area.c_str(), "PREFILL-DIAG %s memory_query=%s", stage, why.c_str());

    int64_t owners = 0, busy = 0;
    for (const int32_t o : owner_) owners += o >= 0;
    for (const uint8_t b : busy_) busy += b != 0;
    basalt::log::info(s_.area.c_str(),
                      "PREFILL-DIAG %s tier slots=%lld live=%lld base=%lld full_slots=%lld ext=%lld "
                      "resident=%lld ext_resident=%lld mapped=%.3fMiB full=%.3fMiB ext_mapped=%.3fMiB",
                      stage, (long long) slots(), (long long) live_base(), (long long) base_slots(),
                      (long long) cache_.full_slots(), (long long) ext_.slots(), (long long) cache_.resident(),
                      (long long) ext_.resident(), mib(cache_.mapped_bytes()), mib(cache_.full_bytes()),
                      mib(ext_.mapped_bytes()));
    basalt::log::info(s_.area.c_str(),
                      "PREFILL-DIAG %s loan lent=%.3fMiB lent_per_layer=%lld planned=%lld per_layer=%lld "
                      "partial=%d decode=%d failed=%d valid=%d ext_valid=%d seg=%lld ext_seg=%lld "
                      "fetch_scratch=%.3fMiB owner=%lld busy=%lld reserve=%.3fMiB modules=%.3fMiB",
                      stage, mib(lent_bytes_), (long long) lent_per_layer_, (long long) planned_per_layer_,
                      (long long) per_layer_, partial_lend() ? 1 : 0, decode_expanded() ? 1 : 0,
                      tier_failed_ ? 1 : 0, cache_.valid() ? 1 : 0, ext_.valid() ? 1 : 0,
                      (long long) cache_.segment_bytes(), (long long) ext_.segment_bytes(),
                      mib((uint64_t) fetch_scratch_banks_ * fetch_scratch_bank_bytes_), (long long) owners,
                      (long long) busy, mib(reserve_), mib(modules_));
    basalt::log::info(s_.area.c_str(),
                      "PREFILL-DIAG %s counters hits=%lld cpu=%lld fetched=%lld peer=%lld file=%lld reads=%lld "
                      "duplicate_evictions=%lld promoted=%lld dropped=%lld",
                      stage, (long long) hits_, (long long) cpu_, (long long) fetched_, (long long) peer_hits_,
                      (long long) file_hits_, (long long) read_, (long long) duplicate_evictions_,
                      (long long) promoted_, (long long) dropped_);

    const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
    if (!layers || res_.size() < total || ram_idx_.size() < total || base_lo_.size() < (size_t) n_layers_ + 1) return;
    for (int l = 0; l < n_layers_; ++l) {
        int dev_count = 0, peer = 0, ram = 0, file = 0, main_only = 0;
        for (int e = 0; e < n_expert_; ++e) {
            const Source src = locate(l, e);
            if (src.dev) {
                ++dev_count;
                if (!src.pinned && !src.peer) ++main_only;
            } else if (src.peer) {
                ++peer;
            } else if (src.pinned) {
                ++ram;
            } else {
                ++file;
            }
        }
        basalt::log::info(s_.area.c_str(),
                          "PREFILL-DIAG %s layer=%d live=%lld base=%lld dev=%d peer=%d ram=%d file=%d main_only=%d",
                          stage, l, (long long) live_n(l), (long long) base_n(l), dev_count, peer, ram, file,
                          main_only);
    }
}

}  // namespace basalt::core
