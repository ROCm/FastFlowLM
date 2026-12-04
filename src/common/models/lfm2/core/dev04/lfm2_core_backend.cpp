/// \file lfm2_core_backend.cpp
/// \brief LFM2.5-2.6B on corelib's "lfm2" model
#include "models/lfm2/core/dev04/lfm2_core_backend.hpp"

#include "core/corelib_model_backend.hpp"

#include <string>

namespace flm::lfm2 {

/// \note corelib pads a pass past position 0 to its page's end, so a prompt
///       continues anywhere. The short-conv state sits in model state slots:
///       going back is a snapshot restore at the checkpoint and a replay
///       anywhere else.
flm::backend::BackendFactory core_factory() {
    return core::Factory({
        .model = {"lfm2", "LFM2.5", kCoreContextLimit, core::Continuation::kAnywhere,
                  core::Rewind::kSnapshot},
        .context_rule = "1.." + std::to_string(kCoreContextLimit),
        // <|im_end|>, <|endoftext|>
        .eos_ids = {124900, 124895},
        // tokenizer_config.json names <|startoftext|> but states no bos_token_id
        .read_bos = true,
    });
}

}  // namespace flm::lfm2
