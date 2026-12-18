/// \file attention.hpp
/// \brief Causal inputs shared by the Qwen4 full-attention layers of a text step.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace flm::qwen4::adaptive {

inline constexpr int attention_capacity = 2048;

/// Fill separate reserved buffers for exactly one contiguous chunk. `past`
/// counts consumed IDs, not sampled tokens or the length of the HTTP history.
inline void prepare_attention(int past, std::span<int32_t> positions, std::span<int64_t> slots,
                              std::span<uint16_t> mask) {
    const auto rows = positions.size();
    if (past < 0 || past >= attention_capacity || !rows ||
        rows > static_cast<std::size_t>(attention_capacity - past) || slots.size() != rows ||
        mask.size() != rows * attention_capacity)
        throw std::invalid_argument("invalid Qwen4 attention window");
    for (std::size_t i = 0; i < rows; ++i) {
        const int position = past + static_cast<int>(i);
        positions[i] = position; // text: t = h = w for all rotary pairs
        slots[i] = position;
        const auto row = mask.subspan(i * attention_capacity, attention_capacity);
        const auto split = std::fill_n(row.begin(), position + 1, uint16_t{0});
        std::fill(split, row.end(), uint16_t{0xfc00}); // binary16 -infinity
    }
}

} // namespace flm::qwen4::adaptive
