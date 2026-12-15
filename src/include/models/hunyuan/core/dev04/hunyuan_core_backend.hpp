/// \file hunyuan_core_backend.hpp
/// \brief The ryzenai-corelib backend for Hy-MT3-1.8B (hunyuan-dense)
/// \note Compiled only when FLM_ENABLE_CORE is on.
#pragma once

#include "AutoModel/model_backend.hpp"

#include <cstdint>

namespace flm::hunyuan {

/// \brief the largest context this backend can hold
/// \note corelib's hunyuan_dense pages its KV cache at 4096 rows and holds 32 pages.
inline constexpr std::uint32_t kCoreContextLimit = 131072;

/// \brief what the frontend must know before building this backend
/// \note Inline so the registry can reject a request before the engine exists.
inline flm::backend::BackendTraits core_traits() {
    flm::backend::BackendTraits traits;
    traits.needs_npu_xclbin = false;
    traits.supports_preemption = false;
    traits.max_context_length = kCoreContextLimit;
    return traits;
}

/// \brief a factory building the core backend
flm::backend::BackendFactory core_factory();

}  // namespace flm::hunyuan
