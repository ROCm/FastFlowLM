/// \file qwen36_core_backend.hpp
/// \brief The ryzenai-corelib backend for Qwen3.6-35B-A3B text
/// \note Compiled only when FLM_ENABLE_CORE is on.
#pragma once

#include "AutoModel/model_backend.hpp"

#include <cstdint>

namespace flm::qwen36 {

/// \note The model's own context, the most corelib pages it to.
inline constexpr std::uint32_t kCoreContextLimit = 262144;

inline flm::backend::BackendTraits core_traits() {
    return flm::backend::make_core_traits(kCoreContextLimit);
}

flm::backend::BackendFactory core_factory();

}  // namespace flm::qwen36
