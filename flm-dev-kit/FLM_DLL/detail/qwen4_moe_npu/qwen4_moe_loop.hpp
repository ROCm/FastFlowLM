// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_loop.hpp
/// \brief Optional Open-Channel recurrent-depth ("Looped-Qwen4") sidecar adapter for Qwen4-35B-A3B (`q4m`).
///
/// Supports pure-recurrence zero-LoRA safetensors sidecars (e.g. `sliderforthewin/Looped-Qwen4-35B-A3B`,
/// `loop_adapter_mlx.safetensors`, ~22.8 MiB) without modifying `model.q4nx` or any NPU xclbins:
///   - Prelude: layers `[0, core_start)` run once -> saves 4-stream `anchor`
///   - Core:    layers `[core_start, core_end)` run `num_passes` times (`T = 2` or `3`):
///       - Pass `p >= 1` enters via `HCWorkspaceEntry(anchor, m_prev)` (per-stream RMS-matched blend + low-rank delta)
///       - Before each configured mixer layer (`{15, 19, 23, 27}`), applies `HCCrossPassMixer(x, m_prev)`
///       - Each pass `p` keeps its own KV cache (core attention layers) and GDN recurrent state (core GDN layers)
///   - Optional LoopCD-Hidden extrapolation (`FLM_QWEN4_LOOP_CD_OMEGA`, default `0.0`)
///   - Coda:    layers `[core_end, NL)` run once
///
/// Silently inactive (zero overhead, zero extra memory) unless explicitly opted in via environment variables
/// (`FLM_QWEN4_LOOP_ADAPTER` or `FLM_QWEN4_LOOP_PASSES > 1`) or `LM_Config` (`loop_adapter` / `loop_passes > 1`).
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "qwen4_moe_host.hpp"

namespace q4m {

class loop_adapter {
public:
    loop_adapter();
    ~loop_adapter();
    loop_adapter(const loop_adapter&) = delete;
    loop_adapter& operator=(const loop_adapter&) = delete;

    /// \brief Try loading an explicit opt-in sidecar from `FLM_QWEN4_LOOP_ADAPTER`, `explicit_path`,
    ///        `<model_dir>/looped.safetensors`, or `<model_dir>/loop/loop_adapter_mlx.safetensors`.
    ///        Returns false cleanly unless opted in via env vars (`FLM_QWEN4_LOOP_ADAPTER` /
    ///        `FLM_QWEN4_LOOP_PASSES > 1`) or explicit arguments (`explicit_path` / `explicit_passes > 1`),
    ///        or if `FLM_QWEN4_LOOP_PASSES <= 1`.
    bool load(const std::string& model_dir, const std::string& explicit_path = "", int explicit_passes = 0);

    bool active() const;
    int num_passes() const;
    int core_start() const;
    int core_end() const;
    bool has_mixer(int layer_idx) const;
    float cd_omega() const;
    bool cd_ref_is_prev() const;

    /// \brief Pass `p >= 1` workspace entry: blends `anchor[T][HCD]` and `s_prev[T][HCD]` into `out[T][HCD]`.
    void workspace_entry(int pass_idx, const float* anchor, const float* s_prev, float* out, int T) const;

    /// \brief Pass `p >= 1` cross-pass mixer applied right before `layer_idx`: updates `x[T][HCD]` in place.
    void cross_pass_mix(int pass_idx, int layer_idx, float* x, const float* m_prev, int T) const;

    /// \brief Optional per-stream RMS-matched LoopCD-Hidden extrapolation after the final core pass.
    void apply_loop_cd(float* m_prev, const float* m_ref, int T) const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace q4m
