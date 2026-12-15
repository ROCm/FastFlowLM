/// \file layout.hpp
/// \brief Packed GGUF rows for the six encodings in the frozen directory.
#pragma once
#include "storage.hpp"

namespace flm::hybrid::storage::detail {
struct Block { Bytes elements, bytes; };
constexpr Block block(Encoding e) {
    switch (e) {
    case Encoding::f32:    return {1, 4};
    case Encoding::q4_k:   return {256, 144};
    case Encoding::q5_k:   return {256, 176};
    case Encoding::q8_0:   return {32, 34};
    case Encoding::iq4_xs: return {256, 136};
    case Encoding::q6_k:   return {256, 210};
    }
    return {};
}
inline std::optional<Codec> codec(Encoding e) {
    switch (e) {
    case Encoding::f32: return Codec::f32;
    case Encoding::q4_k: return Codec::q4_k;
    case Encoding::q5_k: return Codec::q5_k;
    case Encoding::q8_0: return Codec::q8_0;
    default: return {};
    }
}
constexpr Bytes prefix = 32; // weight root only; request-local storage starts at zero
constexpr bool fits(Bytes offset, Bytes size, Bytes limit) {
    return offset <= limit && size <= limit - offset;
}
} // namespace flm::hybrid::storage::detail
