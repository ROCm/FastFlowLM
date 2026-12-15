/// \file lfm2_core_backend.hpp
/// \brief The ryzenai-corelib backend for LFM2.5-2.6B
/// \note Compiled only when FLM_ENABLE_CORE is on.
#pragma once

#include "AutoModel/model_backend.hpp"

#include <cstdint>

namespace flm::lfm2 {

/// \note corelib's Lfm2 pages its cache 4096 rows at a time, at most 32 pages,
///       which is also the GGUF's lfm2.context_length.
inline constexpr std::uint32_t kCoreContextLimit = 131072;

inline flm::backend::BackendTraits core_traits() {
    flm::backend::BackendTraits traits;
    traits.needs_npu_xclbin = false;
    traits.supports_preemption = false;
    traits.max_context_length = kCoreContextLimit;
    return traits;
}

flm::backend::BackendFactory core_factory();

}  // namespace flm::lfm2
