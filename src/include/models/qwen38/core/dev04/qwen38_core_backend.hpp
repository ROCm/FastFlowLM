/// \file qwen38_core_backend.hpp
/// \brief The ryzenai-corelib backend for Qwen3.8-27B text
/// \note Compiled only when FLM_ENABLE_CORE is on.
#pragma once

#include "AutoModel/model_backend.hpp"

#include <cstdint>

namespace flm::qwen38 {

/// \note The model's own context, the most corelib pages it to; corelib
///       rounds a context up to whole 4096-row pages.
inline constexpr std::uint32_t kCoreContextLimit = 262144;

inline flm::backend::BackendTraits core_traits() {
    return flm::backend::make_core_traits(kCoreContextLimit);
}

flm::backend::BackendFactory core_factory();

}  // namespace flm::qwen38
