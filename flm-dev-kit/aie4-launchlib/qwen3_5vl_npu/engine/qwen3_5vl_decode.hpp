//===- qwen3_5vl_decode.hpp - decode: one token a runlist ------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// build() declares the "decode" runlist on the model's npu manager (graph.md
// section 4): per layer five calls, then the final norm and lm_head.
//   linear layer (4a)                         full-attention layer (4b)
//   mvm norm + qkv | z (2 segments)           mvm norm + q | gate | k | v
//   gdn_decode (conv, a/b, delta rule,        attn_fused_s (q/k norm, M-RoPE, K/V row,
//                     gated norm)                        attention, sigmoid gate)
//   mvm out_proj                              mvm o_proj
//   mvm_glu norm + gate|up + SiLU-mul (act)   mvm_glu norm + gate|up + SiLU-mul (act)
//   mvm down                                  mvm down
// forward() writes the token's embedding and pos, runs it, reads the logits.
//
// The residual stream: xh_in = [x | h] = norm(h + mlp_r) at the start of a
// layer; xh_post = [x | h] = norm(h + attn_r) after the mixer. Layer 0's h is
// the embedding, written into xh_post's h with mlp_r zero.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "qwen3_5vl_model.hpp"

#include "attn_fused_seq.hpp"
#include "mvm_seq.hpp"

// The packages are built from config/<op>.toml. Their numbers must be the model's.
static_assert(attn_fused_s::HEAD_DIM == qwen3_5vl_spec::head_dim &&
                  attn_fused_s::Q_HEADS == qwen3_5vl_spec::num_attention_heads &&
                  attn_fused_s::KV_HEADS == qwen3_5vl_spec::num_key_value_heads &&
                  attn_fused_s::ROPE_DIM == qwen3_5vl_spec::rope_dim && attn_fused_s::EPS == qwen3_5vl_spec::rms_norm_eps &&
                  attn_fused_s::HAS_QK_NORM && attn_fused_s::HAS_GATE,
              "config/attn_fused.toml: a number is not the model's");
static_assert(mvm::D == qwen3_5vl_spec::hidden_size && mvm::X_K >= qwen3_5vl_spec::intermediate_size &&
                  mvm::X_K >= qwen3_5vl_spec::lin_v_dim && mvm::EPS == qwen3_5vl_spec::rms_norm_eps &&
                  mvm_glu::D == qwen3_5vl_spec::hidden_size && mvm_glu::EPS == qwen3_5vl_spec::rms_norm_eps,
              "config/mvm.toml: D or EPS is not the model's, or X_K is smaller than a projection's K");

class qwen3_5vl_decoding {
public:
  explicit qwen3_5vl_decoding(qwen3_5vl_model &model) : model(model) {
    // every intermediate of a token, row 0 of each part
    activations.reserve("xh_in", 2 * ROW_BYTES);                          // [x | h]
    activations.reserve("xh_post", 2 * ROW_BYTES);                        // [x | h]
    activations.reserve("qkvz", (size_t)std::max(LIN_QKV + LIN_V, ATT_QKV) * 2); // linear qkv | z; full q | gate | k | v
    activations.reserve("mix", (size_t)4 * DQ * 2);                       // gdn y or attention [Q heads][256] (4 rows: spare)
    activations.reserve("attn_r", ROW_BYTES);
    activations.reserve("act", (size_t)MLP_I * 2);
    activations.reserve("mlp_r", ROW_BYTES);
    activations.reserve("xh_final", 2 * ROW_BYTES); // the final norm's [x | h]
    activations.reserve("logits", (size_t)VOCAB * 2);
    activations.allocate(model.device);
  }

  /// The decode runlist on the model's (new) npu manager, before its build().
  void build() {
    auto activation = [&](const char *part, size_t at = 0) { return activations.bind(kArgActivations, part, at); };
    const Bind xh_post_h = activation("xh_post", ROW_BYTES), xh_in_h = activation("xh_in", ROW_BYTES);
    const Bind mlp_r = activation("mlp_r"), attn_r = activation("attn_r"), mix = activation("mix");
    const Bind pos = model.params.bind(kArgParams, "pos");
    const arena &lin_weights = model.layer_weights[kLinearLayer], &lin_tables = model.layer_tables[kLinearLayer];
    const arena &lin_cache = model.caches[kLinearLayer];
    const arena &full_weights = model.layer_weights[kFullLayer], &full_tables = model.layer_tables[kFullLayer];
    const arena &full_cache = model.caches[kFullLayer];
    auto create = [&](std::unique_ptr<npu_utils::npu_metadata> meta) { return model.npu->create_app(std::move(meta)); };

    // linear layer (graph.md 4a), made against kLinearLayer
    const std::vector<npu_utils::npu_app> linear_apps = {
        // 4a #1 mvm_decode: input norm + residual add, qkv and z projections
        create(std::make_unique<mvm::norm_metadata>(
            D, xh_post_h, mlp_r, lin_tables.bind(kArgTables, "input_norm"), activation("xh_in"),
            std::vector<mvm::Segment>{{lin_weights.bind(kArgWeights, "lin_qkv"), activation("qkvz"), LIN_QKV},
                                      {lin_weights.bind(kArgWeights, "lin_z"), activation("qkvz", LIN_QKV * 2), LIN_V}})),
        // 4a #2 gdn_decode: conv1d + SiLU + state shift, a/b, gated delta rule, gated RMSNorm (z at Z_OFFSET in qkvz)
        create(std::make_unique<gdn_decode::metadata>(
            activation("qkvz"), lin_tables.bind(kArgTables, "conv_w"), lin_cache.bind(kArgCache, "conv_state"),
            activation("xh_in"), lin_tables.bind(kArgTables, "ab_w"), lin_cache.bind(kArgCache, "S"),
            lin_tables.bind(kArgTables, "ssm_norm"), mix)),
        // 4a #3 mvm_decode: out_proj
        create(std::make_unique<mvm::metadata>(
            LIN_V, mix, std::vector<mvm::Segment>{{lin_weights.bind(kArgWeights, "lin_out"), attn_r, D}})),
        // 4a #4 mvm_decode (glu): post norm + residual add, gate|up, SiLU-mul
        create(std::make_unique<mvm::norm_metadata>(
            D, xh_in_h, attn_r, lin_tables.bind(kArgTables, "post_norm"), activation("xh_post"),
            std::vector<mvm::Segment>{{lin_weights.bind(kArgWeights, "gate_up"), activation("act"), 2 * MLP_I}}, true,
            mvm::ACT_SILU)),
        // 4a #5 mvm_decode: down_proj
        create(std::make_unique<mvm::metadata>(
            MLP_I, activation("act"), std::vector<mvm::Segment>{{lin_weights.bind(kArgWeights, "down"), mlp_r, D}}))};

    // full-attention layer (graph.md 4b), made against kFullLayer
    const std::vector<npu_utils::npu_app> full_apps = {
        // 4b #1 mvm_decode: input norm + residual add, q | gate | k | v projection
        create(std::make_unique<mvm::norm_metadata>(
            D, xh_post_h, mlp_r, full_tables.bind(kArgTables, "input_norm"), activation("xh_in"),
            std::vector<mvm::Segment>{{full_weights.bind(kArgWeights, "att_qkv"), activation("qkvz"), ATT_QKV}})),
        // 4b #2 attn_decode: q/k norm, M-RoPE (the rope row in the pos block), K/V at pos, attention 0..pos, sigmoid gate
        create(std::make_unique<attn_fused_s::metadata>(model.kv_rows, pos, activation("qkvz"),
                                                        full_tables.bind(kArgTables, "qk_norm"),
                                                        full_cache.bind(kArgCache, "k"), full_cache.bind(kArgCache, "v"), mix)),
        // 4b #3 mvm_decode: o_proj
        create(std::make_unique<mvm::metadata>(
            DQ, mix, std::vector<mvm::Segment>{{full_weights.bind(kArgWeights, "att_o"), attn_r, D}})),
        // 4b #4 mvm_decode (glu): post norm + residual add, gate|up, SiLU-mul
        create(std::make_unique<mvm::norm_metadata>(
            D, xh_in_h, attn_r, full_tables.bind(kArgTables, "post_norm"), activation("xh_post"),
            std::vector<mvm::Segment>{{full_weights.bind(kArgWeights, "gate_up"), activation("act"), 2 * MLP_I}}, true,
            mvm::ACT_SILU)),
        // 4b #5 mvm_decode: down_proj
        create(std::make_unique<mvm::metadata>(
            MLP_I, activation("act"), std::vector<mvm::Segment>{{full_weights.bind(kArgWeights, "down"), mlp_r, D}}))};

    token_runlist = &model.npu->runlist("decode");
    for (int layer = 0; layer < LAYERS; ++layer)
      for (const npu_utils::npu_app &app : qwen3_5vl_spec::is_full(layer) ? full_apps : linear_apps)
        model.call(*token_runlist, app, layer, activations);
    // 4c #1 mvm_decode: final norm (h + mlp_r) + tied lm_head into "logits"
    const npu_utils::npu_app final_norm_lm_head = create(std::make_unique<mvm::norm_metadata>(
        D, xh_post_h, mlp_r, model.head.bind(kArgWeights, "final_norm"), activation("xh_final"),
        std::vector<mvm::Segment>{{model.head.bind(kArgWeights, "lm_head"), activation("logits"), VOCAB}}));
    token_runlist->add(final_norm_lm_head, {model.head.bo(), activations.bo()});
  }

  /// `token` at cache row `position`, rope row position + rope_offset; returns
  /// its logits [VOCAB] bf16. `embedding_row`: the token's embedding when not
  /// the table's (an image token's).
  const uint16_t *forward(int token, int position, int rope_offset = 0, const uint16_t *embedding_row = nullptr) {
    uint16_t *h = activations.ptr<uint16_t>("xh_post") + D;
    if (embedding_row)
      std::memcpy(h, embedding_row, ROW_BYTES);
    else
      model.embed(token, h);
    std::memset(activations.ptr("mlp_r"), 0, ROW_BYTES);
    activations.sync_to_device("xh_post", ROW_BYTES, ROW_BYTES);
    activations.sync_to_device("mlp_r", ROW_BYTES);
    model.set_position(position, rope_offset);
    run_ms = token_runlist->run_ms();
    activations.sync_from_device("logits", (size_t)VOCAB * 2);
    return activations.ptr<uint16_t>("logits");
  }

  qwen3_5vl_model &model;
  arena activations;
  npu_utils::npu_runlist *token_runlist = nullptr; // build()'s
  double run_ms = 0;                               // the last forward()'s runlist
};
