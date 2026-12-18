/// \file iq4_reference.hpp
/// \brief Test oracle for the packed IQ4_NL path; never a runtime fallback.
#pragma once

#ifdef FLM_TEST_HIPEP_DESCRIPTORS
#include "models/qwen4/adaptive/hipep_ir.hpp"
#endif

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

#ifdef FLM_TEST_HIPEP_DESCRIPTORS
/// Historical F32 codebook graph, for comparison only.
inline auto lower_iq4_rows() {
    using detail::tensor;
    std::array<hipep_backend_tensor_desc, 6> graph{};
    graph[0] = tensor("iq4_nl_levels", 1, 16, 1);
    graph[0].role = HIPEP_BACKEND_ROLE_WEIGHT;
    graph[0].flags = 0;
    graph[1] = tensor("codes", 2048, 1, 1);
    graph[1].type = 26; // I32
    graph[2] = tensor("levels", 1, 2048, 1, "GET_ROWS", 0, 1);
    graph[3] = tensor("blocks", 32, 64, 1, "RESHAPE", 2);
    graph[3].view_src = 2;
    graph[4] = tensor("scales", 1, 64, 1);
    graph[5] = tensor("values", 32, 64, 1, "MUL", 3, 4);
    graph[5].exported = 1;
    graph[5].flags |= 2;
    return graph;
}
#endif

} // namespace flm::qwen4::adaptive
