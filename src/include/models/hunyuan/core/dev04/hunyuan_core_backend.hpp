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
    return flm::backend::make_core_traits(kCoreContextLimit);
}

/// \brief a factory building the core backend
flm::backend::BackendFactory core_factory();

}  // namespace flm::hunyuan
