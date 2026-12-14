/// \file qwen4_core_backend.cpp
/// \brief Qwen4-35B-A3B text on corelib's "qwen4" model
#include "models/qwen4/core/dev04/qwen4_core_backend.hpp"

#include "core/corelib_model_backend.hpp"

#include <string>

namespace flm::qwen4 {

/// \note The GGUF is amd's ONNX export converted by corelib's OnnxToGguf.py:
///       Q4_0 matrices, an F16 embedding and the FP8 n-gram table.
/// \note The linear-attention and n-gram conv state can neither rewind nor
///       skip, so going back is a snapshot restore at the checkpoint and a
///       replay anywhere else.
flm::backend::BackendFactory core_factory() {
    return core::Factory({
        .model = {"qwen4", "Qwen4", kCoreContextLimit, core::Continuation::kAnywhere,
                  core::Rewind::kSnapshot},
        .context_rule = "1.." + std::to_string(kCoreContextLimit),
        // <|im_end|>, <|endoftext|>
        .eos_ids = {248046, 248044},
    });
}

}  // namespace flm::qwen4
