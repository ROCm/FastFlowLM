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
    flm::backend::BackendTraits traits;
    traits.needs_npu_xclbin = false;
    traits.supports_preemption = false;
    traits.max_context_length = kCoreContextLimit;
    return traits;
}

flm::backend::BackendFactory core_factory();

}  // namespace flm::qwen4
