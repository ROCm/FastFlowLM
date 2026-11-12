/// \file cpu_ref.hpp
/// \brief What the std_ops tests share on the CPU: bf16 conversions. Each op's
///        test writes its own reference with the op's rounding points.
/// \note Activations are raw bf16 bits (uint16_t) throughout.
#pragma once
#include <cstdint>
#include <cstring>

namespace cpux {

// -- bf16 ------------------------------------------------------------------------
inline float from_bf16(uint16_t bf16) {
    uint32_t bits = (uint32_t)bf16 << 16;
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}
/// round to nearest even; NaN stays NaN
inline uint16_t to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((bits >> 16) | 0x40);
    bits += 0x7fffu + ((bits >> 16) & 1);
    return (uint16_t)(bits >> 16);
}
inline float round_to_bf16(float value) { return from_bf16(to_bf16(value)); }
inline bool finite_f32(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    return (bits & 0x7f800000u) != 0x7f800000u;
}

} // namespace cpux
