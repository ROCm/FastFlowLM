// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_prefill.hpp
/// \brief Batched prefill of Muse-Glimmer-1.5-30B: a chunk of prompt tokens through
///        all 52 layers at once, writing the decode KV cache as it goes
/// \note Per layer:
///         x -> rms_norm -> dequant_mm(k|v|q|gate) -> q/k norms -> rope (RoPE layers)
///           -> store_kv -> attention (full, or a 2048-token window)
///           -> * sigmoid(gate) -> dequant_mm(o) -> post rms_norm -> +x
///           -> rms_norm -> up|gate -> silu glu -> down -> post rms_norm -> +x
///       The heavy steps are dequant_mm and attention. With a prefill overlay
///       (set_overlay) they run on the NPU (muse_glimmer_prefill_overlay.hpp), else
///       on the host (muse_glimmer_prefill_ops.hpp); the host-only engine
///       (MUSE_HOST=1) also runs its decode through this, one token at a time.
///
///       With mm_acc16s.xclbin (or mm_acc16.xclbin) as well (set_acc16) the four matmuls
///       run on the acc16 unit instead (muse_glimmer_acc16.hpp); when muse_prefill.switches
///       is loaded inside mm_acc16s's hw context (XRT), attention also runs inside that
///       context via control-packet switching instead of swapping to the overlay's hw
///       context. The norms, the attention gate and the residuals are fused with the
///       packs of the next matmul's bfp16 x (_acc16_layer).
///
///       Environment (overlay only): MUSE_MM_HOST=1 keeps the dequant_mm on the host,
///       MUSE_ATTN_HOST=1 the attention; MUSE_MM_CHECK=1 runs every NPU dequant_mm
///       on the host too and prints the cosine of the two (slow). MUSE_NO_ACC16=1
///       keeps the matmuls on the overlay; MUSE_ACC16_MIN_L=n only from n tokens;
///       MUSE_NO_ACC16_SHARE=1 uses mm_acc16.xclbin; MUSE_ACC16_RM_OUTER=1 uses
///       rm-outer tiling; MUSE_PREFILL_NO_SWITCH=1 runs attention on the overlay's
///       hw context; MUSE_NO_HOST_OPT=1 disables host packing/sync optimizations;
///       MUSE_NO_OVERLAP=1 disables async host/NPU chunk pipelining.
#pragma once
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "muse_glimmer_model_def.hpp"
#include "muse_glimmer_prefill_ops.hpp"
#include "muse_glimmer_cpu_functions.hpp"
#include "muse_glimmer_prefill_overlay.hpp"
#include "muse_glimmer_acc16.hpp"

/// \brief the decode buffers of one layer, which the prefill reads (weights) and
///        writes (KV cache) in place
struct muse_glimmer_layer_buffers {
    buffer<u8>* proj;
    buffer<bf16>* rms;
    buffer<bf16>* rope_rms;
    buffer<bf16>* kv_cache;
};

class muse_glimmer_prefill_context {
public:
    explicit muse_glimmer_prefill_context(muse_glimmer_desc& desc) : desc(desc) {}

    /// \brief L tokens at positions pos0 .. pos0 + L - 1 through every layer
    /// \param x in: the normed embeddings [L][D]; out: the last layer's output [L][D]
    /// \param layers the decode buffers, one entry per layer
    /// \param MAX_L the KV cache length the caches were allocated with
    void forward(bf16* x, int L, int pos0, std::vector<muse_glimmer_layer_buffers>& layers, uint32_t MAX_L);

    /// \brief when set, called by forward() after each layer with that layer's output x [L][D] (the residual stream,
    ///        bf16) of positions pos0 .. pos0 + L - 1: the DFlash2 drafter's taps
    std::function<void(int layer, const bf16* x, int L, int pos0)> on_layer;

    /// \brief at load: the scratch and the host pool's threads of a first forward()
    void prewarm(int L);

    /// \brief run dequant_mm and attention on the NPU through this overlay
    void set_overlay(std::unique_ptr<muse_glimmer_prefill_overlay> o) { overlay = std::move(o); }
    bool has_overlay() const { return overlay != nullptr; }

    /// \brief run the matmuls on the acc16 unit (with the overlay's attention)
    void set_acc16(std::unique_ptr<muse_glimmer_acc16> a) { acc16 = std::move(a); }

    // ---- where each weight is in a layer's proj buffer (see muse_glimmer_model_def.cpp) ----
    muse_cpu::q4k_matrix kvqg(const buffer<u8>& proj) const;      // k | v | q | gate
    muse_cpu::q4k_matrix o(const buffer<u8>& proj) const;
    muse_cpu::q4k_matrix up_gate(const buffer<u8>& proj) const;   // [up 256 | gate 256] ...
    muse_cpu::q4k_matrix down(const buffer<u8>& proj) const;

private:
    muse_glimmer_desc& desc;
    std::unique_ptr<muse_glimmer_prefill_overlay> overlay;
    std::unique_ptr<muse_glimmer_acc16> acc16;
    bool npu_mm = false, npu_attn = false, use_acc16 = false;   // this forward()'s choice

    /// \brief y = x W^T on the NPU (npu_mm) or the host; glu_piece: y = silu(gate) * up
    ///        of W's [up piece | gate piece] rows, [L][N / 2], else [L][N]
    void _mm(bf16* y, const muse_cpu::q4k_matrix& w, buffer<u8>& proj, const bf16* x, int L, int glu_piece = 0);

    // scratch, grown to the largest chunk seen
    int capacity = 0;
    std::vector<bf16> xn, kvqg_out, attn_out, proj_out, fused, hid;
    muse_cpu::rope_table rope;   // this chunk's positions, every RoPE layer
    void _reserve(int L);

    void _attention_block(int layer, bf16* x, int L, int pos0, muse_glimmer_layer_buffers& buf, uint32_t MAX_L);
    void _mlp(int layer, bf16* x, int L, muse_glimmer_layer_buffers& buf);
    /// \brief one layer on acc16 + the overlay's attention: x_d holds the layer's packed input
    ///        norm on entry, and the next layer's on exit (next_in_norm, nullptr for the last)
    void _acc16_layer(int layer, bf16* x, int L, int pos0, muse_glimmer_layer_buffers& buf,
                      const bf16* next_in_norm, uint32_t MAX_L);
    /// \brief overlapped 2-way chunk pipeline on acc16: runs host packing/norms/RoPE/KV-sync
    ///        and on_layer concurrently with NPU matmuls and switched attention
    void _acc16_layer_ovl(int layer, bf16* x, int L, int pos0, muse_glimmer_layer_buffers& buf,
                          buffer<u8>* next_proj, const bf16* next_in_norm, uint32_t MAX_L,
                          std::optional<muse_glimmer_acc16::run_handle> pending_kvqg[2]);

    // MUSE_TIME_HOST=1: time per stage, summed over a forward() and printed at its end
    enum stage_t { S_NORM, S_MM_ATTN, S_ROPE_KV, S_ATTN, S_MM_MLP, S_GLU_ADD, S_SYNC, S_COUNT };
    double stage_us[S_COUNT] = {};
};
