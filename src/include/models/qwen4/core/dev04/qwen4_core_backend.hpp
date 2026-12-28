/// \file qwen4_core_backend.hpp
/// \brief The ryzenai-corelib backend for Qwen4-35B-A3B text
/// \note Compiled only when FLM_ENABLE_CORE is on.
#pragma once

#include "AutoModel/model_backend.hpp"

#include <cstdint>

namespace flm::qwen4 {

/// \note corelib's limit for the 35B-A3B; its native 1048576 is open work there.
inline constexpr std::uint32_t kCoreContextLimit = 262144;

inline flm::backend::BackendTraits core_traits() {
    return flm::backend::make_core_traits(kCoreContextLimit);
}

flm::backend::BackendFactory core_factory();

}  // namespace flm::qwen4
