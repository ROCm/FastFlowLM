/// \file vocabulary.hpp
/// \brief Pinned Qwen4 token IDs and the padded embedding/projection width.
#pragma once

#include <cstdint>

namespace flm::qwen4::adaptive {

inline constexpr int32_t kTextRows = 248077;
inline constexpr int32_t kStoredRows = 248320;

} // namespace flm::qwen4::adaptive
