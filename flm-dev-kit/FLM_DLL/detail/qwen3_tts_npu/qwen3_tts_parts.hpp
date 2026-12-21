// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_tts_parts.hpp
/// \brief The two model parts the frame loop calls. Each has a host and an NPU implementation, picked per part at
///        load time (QWEN3_TTS_TALKER=host|npu, QWEN3_TTS_CP=host|npu), so either can fall back to the host alone.
#pragma once
#include <functional>
#include <memory>
#include <string>

namespace qwen3_tts {

/// The talker: 28 Qwen3 layers over the prompt rows, then one row per frame; codec_head logits (vocab 3072).
class talker_part {
public:
    virtual ~talker_part() = default;
    virtual const char* where() const = 0;
    virtual void set_threads(int) {}
    virtual void reset() = 0;
    /// the prompt (rows x hidden); hidden / logits of its last row
    virtual void prefill(const float* rows, int count, float* hidden, float* logits) = 0;
    /// one frame input row (frame_input()); hidden / logits of that row
    virtual void step(const float* row, float* hidden, float* logits) = 0;
    virtual int position() const = 0;
};

/// The code predictor: codes 1..15 of a frame from the talker's hidden row and code 0. pick(group, logits) draws
/// code group (1..15) from its head's logits (vocab 2048) and returns it.
class code_predictor_part {
public:
    virtual ~code_predictor_part() = default;
    virtual const char* where() const = 0;
    virtual void set_threads(int) {}
    virtual void frame(const float* talker_hidden, int code0, const std::function<int(int, const float*)>& pick,
                       int* codes15) = 0;
};

}  // namespace qwen3_tts
