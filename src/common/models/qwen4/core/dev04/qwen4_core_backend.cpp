/// \file qwen4_core_backend.cpp
/// \brief Qwen4-35B-A3B text on corelib's "qwen4" model
#include "models/qwen4/core/dev04/qwen4_core_backend.hpp"

#include "core/corelib_model_backend.hpp"

#include <string>

namespace flm::qwen4 {

/// \note The package is amd's ONNX export, read as corelib reads it: text.onnx
///       with embedding.onnx and engram.onnx (the n-gram table), each with its
///       .data beside it; vision.onnx is left out, as corelib runs no vision.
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
        .weight_files = {"text.onnx", "embedding.onnx", "engram.onnx"},
    });
}

}  // namespace flm::qwen4
