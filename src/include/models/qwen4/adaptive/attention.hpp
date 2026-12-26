/// \file attention.hpp
/// \brief Absolute Qwen4 cache addresses and causal visibility for one attention tile.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>

namespace flm::qwen4::adaptive {

inline constexpr int attention_capacity = 2048;

namespace detail {
inline constexpr size_t pool_width = 4, kept_pools = 512;
} // namespace detail

/// Every query below this position sees at most 512 complete pools, so dense
/// attention is exact. A longer context needs the learned indexer.
inline constexpr size_t dense_positions = detail::pool_width * detail::kept_pools + detail::pool_width - 1;
inline constexpr size_t indexed_capacity_limit = 131072; // descriptor bound, not a device-verified one
inline constexpr bool needs_indexer(size_t capacity) { return capacity > dense_positions; }

/// The admitted 2K window, or an indexed window within the bound. HIP EP
/// groups the attention's query heads only for a multiple of 256 key rows.
inline constexpr bool valid_context(size_t capacity) {
    return capacity == attention_capacity ||
           (needs_indexer(capacity) && capacity <= indexed_capacity_limit && capacity % 256 == 0);
}

/// HIP EP bounds the keys a multi-row tile reads by its mask, but a single
/// query reads every row of the bound cache. A one-row step past 2K therefore
/// binds the smallest of these cache prefixes that holds its `end` keys.
inline constexpr size_t row_window(size_t end, size_t capacity) {
    size_t window = 4096;
    while (window < capacity && window < end) window *= 2;
    return std::min(window, capacity);
}

/// Pools formed at once by a generation of tiles up to `width` rows: the tile's
/// keys after a carry of up to three.
inline constexpr size_t index_pools_per_tile(size_t width) { return width <= 33 ? 9 : (width + 6) / 4; }

namespace detail {

// The tile was validated before writing any row.
constexpr void prepare_attention_row(std::span<uint16_t> row, size_t visible, std::span<const float> scores) {
    constexpr uint16_t blocked = 0xfc00; // binary16 -infinity
    const size_t complete = visible / pool_width;
    if (complete <= kept_pools) {
        const auto split = std::fill_n(row.begin(), visible, uint16_t{0});
        std::fill(split, row.end(), blocked);
        return;
    }
    // Bounded top-k: the worst retained pool is at the root. Writing
    // original key positions preserves chronological order without a sort.
    std::array<size_t, kept_pools> best{};
    std::iota(best.begin(), best.end(), size_t{0});
    const auto better = [&](size_t a, size_t b) {
        return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
    };
    std::make_heap(best.begin(), best.end(), better);
    for (size_t i = kept_pools; i < complete; ++i) {
        if (!better(i, best.front())) continue;
        std::pop_heap(best.begin(), best.end(), better);
        best.back() = i;
        std::push_heap(best.begin(), best.end(), better);
    }
    std::fill(row.begin(), row.end(), blocked);
    for (size_t i : best) std::fill_n(row.data() + i * pool_width, pool_width, uint16_t{0});
    std::fill(row.data() + complete * pool_width, row.data() + visible, uint16_t{0});
}
} // namespace detail

/// One layer, one span of absolute pool scores per query. Only a dense
/// tile can omit the indexer and share the resulting mask across layers.
/// `past` counts consumed IDs; capacity is the mask stride, not tile width.
constexpr void prepare_attention(size_t past, size_t capacity, std::span<int32_t> positions,
                                 std::span<int64_t> slots, std::span<uint16_t> mask,
                                 std::span<const std::span<const float>> scores = {}) {
    const auto rows = positions.size();
    if (!rows || capacity > std::numeric_limits<int32_t>::max() || past >= capacity ||
        rows > capacity - past || slots.size() != rows || mask.size() / rows != capacity ||
        mask.size() % rows || (!scores.empty() && scores.size() != rows))
        throw std::invalid_argument("invalid Qwen4 attention window");
    const auto query = [&](size_t i) { return scores.empty() ? std::span<const float>{} : scores[i]; };
    // Validate the selective suffix before publishing any output. The
    // dense prefix needs no scores, even if a pool closes later in the tile.
    for (size_t end = rows; end; --end) {
        const size_t complete = (past + end) / detail::pool_width;
        if (complete <= detail::kept_pools) break;
        const auto values = query(end - 1);
        if (values.size() < complete || std::ranges::any_of(values.first(complete), [](float x) {
                return !(x >= 0 && x <= std::numeric_limits<float>::max());
            }))
            throw std::invalid_argument("missing or invalid Qwen4 indexer scores");
    }
    for (size_t i = 0; i < rows; ++i) {
        const auto position = static_cast<int32_t>(past + i);
        positions[i] = position; // text: t = h = w for all rotary pairs
        slots[i] = position;
        detail::prepare_attention_row(mask.subspan(i * capacity, capacity), past + i + 1, query(i));
    }
}

/// Device-indexer inputs for one tile. Row i at position P = past + i may score
/// its floor((P + 1) / 4) complete pools only (F16 additive mask, [rows][pools]).
/// The incomplete pool's tokens stay visible whatever the indexer picks
/// ([rows][3] cells, -1 is outside the mask and dropped).
constexpr void prepare_pool_window(size_t past, std::span<uint16_t> visible, std::span<int32_t> tail) {
    const size_t rows = tail.size() / (detail::pool_width - 1);
    if (!rows || tail.size() % (detail::pool_width - 1) || visible.empty() || visible.size() % rows ||
        (past + rows) / detail::pool_width > visible.size() / rows)
        throw std::invalid_argument("invalid Qwen4 pool window");
    const size_t pools = visible.size() / rows;
    for (size_t i = 0; i < rows; ++i) {
        const size_t last = past + i, complete = (last + 1) / detail::pool_width;
        const auto row = visible.subspan(i * pools, pools);
        std::fill_n(row.begin(), complete, uint16_t{0});
        std::fill(row.begin() + complete, row.end(), uint16_t{0xfc00});
        for (size_t j = 0; j + 1 < detail::pool_width; ++j) {
            const size_t cell = complete * detail::pool_width + j;
            tail[i * (detail::pool_width - 1) + j] = cell <= last ? static_cast<int32_t>(cell) : -1;
        }
    }
}

} // namespace flm::qwen4::adaptive
