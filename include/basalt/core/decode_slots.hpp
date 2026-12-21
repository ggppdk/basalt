// Optional decode copies, sized after the first window has loaded its kernels.
#pragma once

#include "basalt/core/alloc_granule.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace basalt::core::policy {

// The device and process limits overlap. Keep the signed difference so a caller
// below either floor also returns enough segments to restore that floor.
constexpr int64_t decode_room(int64_t runtime, int64_t card, int64_t runtime_floor, int64_t card_floor,
                              int64_t reserve, int64_t growth, int64_t held) {
    return std::min(runtime - runtime_floor, card - card_floor) - reserve - std::max<int64_t>(0, growth - held);
}

// ExpertCache::shrink rounds up. Round down here to return at least the deficit,
// including when the last segment is shorter than the others.
constexpr int64_t decode_keep_bytes(int64_t mapped, int64_t segment, int64_t deficit) {
    if (deficit <= 0) return mapped;
    return deficit >= mapped || segment <= 0 ? 0 : (mapped - deficit) / segment * segment;
}

// Layer boundaries index the mapped prefix. Retiring a suffix must not renumber survivors.
inline void clip_decode_slots(std::vector<int64_t>& lo, int64_t live) {
    for (auto& end : lo) end = std::min(end, live);
}

// A partial round favours layers with more slots in the startup profile. Pack by
// layer so lookup and eviction use the same contiguous ranges as ordinary copies.
template<class Base, class Bytes>
std::vector<int64_t> decode_slots(uint64_t budget, uint64_t padding, int layers, int experts,
                                  Base base, Bytes bytes, std::vector<int64_t>& sizes) {
    sizes.clear();
    if (budget <= padding || layers <= 0) return {};
    std::vector<int> order((size_t) layers);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return base(a) > base(b); });
    std::vector<int64_t> lo((size_t) layers + 1, 0);
    uint64_t used = padding;
    for (;;) {
        const uint64_t before = used;
        for (int l : order) {
            int64_t& count = lo[(size_t) l + 1];
            if (base(l) + count >= experts) continue;
            const uint64_t slot = (bytes(l) + 255) / 256 * 256;
            if (!slot || slot > budget - used || cuda_malloc_bytes(used + slot) > budget) continue;
            used += slot;
            ++count;
        }
        if (used == before) break;
    }
    for (int l = 0; l < layers; ++l) {
        sizes.insert(sizes.end(), (size_t) lo[(size_t) l + 1], (int64_t) bytes(l));
        lo[(size_t) l + 1] += lo[(size_t) l];
    }
    return lo;
}

}  // namespace basalt::core::policy
