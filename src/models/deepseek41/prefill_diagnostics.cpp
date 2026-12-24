// src/models/deepseek41/prefill_diagnostics.cpp - Session entry points for opt-in prompt diagnostics.
#include "models/deepseek41/session_internal.hpp"

#include "models/deepseek41/prefill_diagnostics.hpp"

namespace basalt::models::deepseek41 {

void prefill_diag::ReadStats::record(uint64_t bytes, double queue_ms, double read_ms, bool ok) {
    ++reads_;
    bytes_ += bytes;
    failed_ += ok ? 0 : 1;
    queue_ms_ += queue_ms;
    read_ms_ += read_ms;
    if (read_ms > max_read_ms_) max_read_ms_ = read_ms;
}

void prefill_diag::ReadStats::merge(const ReadStats& other) {
    reads_ += other.reads_;
    bytes_ += other.bytes_;
    failed_ += other.failed_;
    queue_ms_ += other.queue_ms_;
    read_ms_ += other.read_ms_;
    if (other.max_read_ms_ > max_read_ms_) max_read_ms_ = other.max_read_ms_;
}

void prefill_diag::ReadStats::log(const char* path, int layer, int chunk,
                                  const core::trace::Clock::time_point& group_start) {
    if (!prefill_diag::enabled() || !reads_) return;
    const double wall_ms = std::chrono::duration<double, std::milli>(core::trace::Clock::now() - group_start).count();
    basalt::log::info("basalt deepseek41",
                      "PREFILL-DIAG file_reads path=%s layer=%d chunk=%d reads=%llu requested_bytes=%llu failed=%llu "
                      "wall_ms=%.3f read_ms=%.3f mean_read_ms=%.3f max_read_ms=%.3f queue_ms=%.3f",
                      path, layer, chunk, (unsigned long long) reads_, (unsigned long long) bytes_,
                      (unsigned long long) failed_, wall_ms, read_ms_, read_ms_ / (double) reads_, max_read_ms_, queue_ms_);
}

void Session::diag_tier(int card, const char* stage, bool layers) {
    if (!prefill_diag::enabled() || card < 0 || card >= nc_ || !op_[(size_t) card]) return;
    core::OnDevice here(cs_[(size_t) card].dev);
    // Do not call LayerOps::expert_tier(): its lazy getter can allocate staging and open the tier.
    if (core::ExpertTier* t = m_.shared_tier(card).tier.get()) t->diagnostic_log(stage, layers);
}

}  // namespace basalt::models::deepseek41
