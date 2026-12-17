/// \file iq4_rows.hpp
/// \brief Stage a bounded selection of IQ4_NL blocks for HIP EP, not a dense table.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace flm::qwen4::adaptive {

/// One token embedding or sixteen gathered PLE rows in logical order. Only
/// unpack the wire representation here; lookup and scaling belong to the split.
struct Iq4Rows {
    std::array<int32_t, 2048> codes;
    std::array<float, 64> scales;

    explicit Iq4Rows(std::span<const uint8_t> packed) {
        if (packed.size() != scales.size() * 18)
            throw std::invalid_argument("expected 64 selected IQ4_NL blocks");
        for (size_t block = 0; block < scales.size(); ++block) {
            const auto bytes = packed.subspan(block * 18, 18);
            const unsigned bits = bytes[0] | (bytes[1] << 8);
            const int exponent = (bits >> 10) & 31;
            if (exponent == 31) throw std::invalid_argument("non-finite IQ4_NL scale");
            // Exact little-endian binary16 widening, including signed zero
            // and subnormals; no alignment assumptions or host ISA requirement.
            const auto mantissa = static_cast<float>((bits & 1023) + (exponent ? 1024 : 0));
            scales[block] = std::ldexp(bits & 0x8000 ? -mantissa : mantissa, exponent ? exponent - 25 : -24);
            for (size_t j = 0; j < 16; ++j) {
                codes[32 * block + j] = bytes[j + 2] & 15;
                codes[32 * block + 16 + j] = bytes[j + 2] >> 4;
            }
        }
    }
};

} // namespace flm::qwen4::adaptive
