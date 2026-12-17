/// \file hunyuan_core_backend.cpp
/// \brief Hy-MT3-1.8B on corelib's "hunyuan_dense" model
#include "models/hunyuan/core/dev04/hunyuan_core_backend.hpp"

#include "core/corelib_model_backend.hpp"

#include <string>

namespace flm::hunyuan {

/// \note An attention-only KV cache in 4096-row pages, and a rewind states its
///       position. corelib's hunyuan_dense links no DD kernels, so its prefill
///       has no page grid: a pass may start anywhere and runs only its own rows
///       (PrefillPlan::PastZero::PageEnd), and corelib splits a pass that would
///       cross a page. A prompt after the pinned system turn therefore runs only
///       its new tokens. The chat template writes the BOS token itself.
flm::backend::BackendFactory core_factory() {
    return core::Factory({
        .model = {"hunyuan_dense", "Hy-MT3", kCoreContextLimit, core::Continuation::kAnywhere,
                  core::Rewind::kSeek},
        .context_rule = "1.." + std::to_string(kCoreContextLimit),
        // generation_config.json's eos_token_id (hy_place_holder_no_2)
        .eos_ids = {120020},
        // tencent/Hy-MT3-1.8B's tokenizer_config.json names its bos_token but
        // states no bos_token_id
        .read_bos = true,
    });
}

}  // namespace flm::hunyuan
