/// \file readout.hpp
/// \brief Keep Qwen4 storage padding out of FLM sampling and raw logprobs.
#pragma once

#include "models/qwen4/adaptive/vocabulary.hpp"
#include "typedef.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace flm::qwen4::adaptive {

/// Byte offset within the current chunk, not within the entire KV history.
inline size_t last_residual_offset(int rows) {
    if (rows < 1 || rows > 2048) throw std::invalid_argument("invalid Qwen4 readout rows");
    return static_cast<size_t>(rows - 1) * 4 * 2048 * sizeof(float);
}

/// The head emits one full F32 row. The existing frontend consumes a separate,
/// preallocated BF16 row and must construct its Sampler with kTextRows.
inline void write_sampling_logits(std::span<const float> raw, buffer<bf16>& row) {
    if (raw.size() != kStoredRows || row.size() != kTextRows || !row.data())
        throw std::invalid_argument("invalid Qwen4 logits buffers");
    const auto text = raw.first(kTextRows);
    // Validate before writing. At this halfway value RNE rounds to BF16
    // infinity. Comparing the magnitude bits also rejects infinities and NaNs.
    for (float x : text)
        if ((std::bit_cast<uint32_t>(x) & 0x7fffffffU) >= 0x7f7f8000U)
            throw std::domain_error("non-finite Qwen4 sampling logit");
    size_t peak = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        row[i] = bf16{text[i]};
        if (text[i] > text[peak]) peak = i;
    }
    // FLM breaks BF16 ties by lowest ID. If rounding alone put a smaller ID
    // level with the F32 winner, move the winner up one step to keep its rank.
    const float top = row[peak];
    if (std::any_of(row.data(), row.data() + peak, [top](bf16 x) { return float(x) == top; })) {
        const auto bits = std::bit_cast<uint16_t>(row[peak]);
        const auto up = static_cast<uint16_t>(!(bits & 0x7fffU) ? 1 : bits & 0x8000U ? bits - 1 : bits + 1);
        if (up != 0x7f80U) row[peak] = std::bit_cast<bf16>(up); // no finite step above the maximum
    }
}

} // namespace flm::qwen4::adaptive
