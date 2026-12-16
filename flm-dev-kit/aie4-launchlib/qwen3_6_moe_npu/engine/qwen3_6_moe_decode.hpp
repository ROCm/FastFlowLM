//===- qwen3_6_moe_decode.hpp - decode: one token a runlist -----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// build() declares the "decode" runlist on the model's npu manager: per layer
// four calls, then the final norm and lm_head (161 calls a token).
//   linear (30)    mvm norm + qkv | z, gdn_decode (conv1d, a|b, gated delta
//                  rule, gated norm; state in the cache), mvm out, moe_norm
//   attention (10) mvm norm + qkv, attn_fused_mx (q/k norm, rope, K/V into the
//                  cache at pos, attention up to pos, sigmoid gate; one program
//                  for every pos; the token's rope row comes in the pos block), mvm out, moe_norm
// forward() writes the token's embedding and pos, runs it, reads the logits.
//
// The residual stream: input_norm = [x | h] = rms_add(h, moe_out) at the start
// of a layer (folded into its first projection, eng_ops::mvm::sequence_norm);
// post_attn_norm = rms_add(h, attn_out) after the attention (folded into the
// MoE call, which writes moe_out from its x). Layer 0's h is the embedding,
// written into post_attn_norm's h with moe_out zero.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "qwen3_6_moe_model.hpp"


// The packages are built from config/<op>.toml. Their numbers must be the model's.
static_assert(eng_ops::attn_fused::HEAD_DIM == qwen3_5_spec::head_dim &&
                  eng_ops::attn_fused::Q_HEADS == qwen3_5_spec::num_attention_heads &&
                  eng_ops::attn_fused::KV_HEADS == qwen3_5_spec::num_key_value_heads &&
                  eng_ops::attn_fused::ROPE_DIM == qwen3_5_spec::rope_dim,
              "config/attn_fused_mxint8.toml: a head number is not the model's");
static_assert(eng_ops::attn_fused::HAS_QK_NORM && eng_ops::attn_fused::HAS_GATE,
              "config/attn_fused_mxint8.toml: Qwen3.6 has the q / k norm and the gate (HAS_QK_NORM, HAS_GATE = true)");
static_assert(eng_ops::gdn_decode::D == qwen3_5_spec::hidden_size &&
                  eng_ops::gdn_decode::V_HEADS == qwen3_5_spec::linear_num_value_heads &&
                  eng_ops::gdn_decode::QK_HEADS == qwen3_5_spec::linear_num_key_heads &&
                  eng_ops::gdn_decode::DK == qwen3_5_spec::linear_key_head_dim &&
                  eng_ops::gdn_decode::DV == qwen3_5_spec::linear_value_head_dim &&
                  eng_ops::gdn_decode::TAPS == qwen3_5_spec::linear_conv_kernel_dim,
              "config/gdn_decode.toml: a number is not the model's");
static_assert(eng_ops::moe::D == qwen3_5_spec::hidden_size && eng_ops::moe::INTER == qwen3_5_spec::moe_intermediate_size &&
                  eng_ops::moe::EXPERTS == qwen3_5_spec::num_experts && eng_ops::moe::TOP_K == qwen3_5_spec::num_experts_per_tok,
              "config/moe.toml: a number is not the model's");
static_assert(eng_ops::mvm::D == qwen3_5_spec::hidden_size && eng_ops::mvm::X_K >= qwen3_5_spec::q_dim &&
                  eng_ops::mvm::X_K >= qwen3_5_spec::linear_v_dim,
              "config/mvm.toml: D is not the model's, or X_K is too small");

class qwen3_6_moe_decoding {
public:
  explicit qwen3_6_moe_decoding(qwen3_6_moe_model &model) : model(model) {
    // every intermediate of a token, row 0 of each part
    activations.reserve("input_norm", 2 * ROW_BYTES);     // [x | h]
    activations.reserve("post_attn_norm", 2 * ROW_BYTES); // [x | h]
    activations.reserve("attn_out", ROW_BYTES);
    activations.reserve("moe_out", ROW_BYTES);
    activations.reserve("qkv", (size_t)ATT_QKV * 2); // attention: q | gate | k | v; linear: q | k | v
    activations.reserve("z", (size_t)LIN_O * 2);     // gdn_decode reads it inside the qkv Bind, at Z_OFFSET
    activations.reserve("conv", (size_t)LIN_QKV * 2);
    activations.reserve("o", (size_t)LIN_O * 2);
    activations.reserve("y", (size_t)LIN_O * 2);
    activations.reserve("q", (size_t)4 * DQ * 2); // qk_norm_rope's q (4 rows: its round-up)
    activations.reserve("gated_attn", (size_t)4 * DQ * 2);
    activations.reserve("final", 2 * ROW_BYTES); // the final norm's [x | h]
    activations.reserve("logits", (size_t)VOCAB * 2);
    // gdn_decode takes z inside its qkv Bind: z must lie Z_OFFSET bf16 after qkv (parts are 4 KiB aligned, in reserve order)
    if (activations.offset("z") - activations.offset("qkv") != (size_t)eng_ops::gdn_decode::Z_OFFSET * 2)
      throw std::logic_error("decode arena: z is not Z_OFFSET (config/gdn_decode.toml) bf16 after qkv");
    activations.allocate(model.device);
  }

  /// The decode runlist on the model's (new) npu manager, before its build().
  void build() {
    apps_of = nullptr; // a new manager may sit where the last one was
    token_runlist = &model.npu->runlist("decode");
    // Fuse one 4-layer period (3 linear + 1 attention = 16 ops) per CERT launch.
    token_runlist->set_chain_group(16);
    for (int layer = 0; layer < model.layers; ++layer)
      if (is_attn_layer(layer))
        add_attention_layer(*token_runlist, layer);
      else
        add_linear_layer(*token_runlist, layer);
    add_final(*token_runlist, activations.bind(kArgActivations, "post_attn_norm", ROW_BYTES),
              activations.bind(kArgActivations, "moe_out"));
    // soft registers' decode without lm_head (qwen3_6_moe_registers.h): only once asked for, so FLM's ELF is as before
    hidden_runlist = nullptr;
    if (want_hidden) {
      hidden_runlist = &model.npu->runlist("decode_hidden");
      for (int layer = 0; layer < model.layers; ++layer)
        if (is_attn_layer(layer))
          add_attention_layer(*hidden_runlist, layer);
        else
          add_linear_layer(*hidden_runlist, layer);
    }
  }

  /// `token` at cache row `position`, rope row position + rope_offset; returns
  /// its logits [VOCAB] bf16. `embedding_row`: the token's embedding when not
  /// the table's (an image token's). `final` false: the layers only, when
  /// decode_hidden is built (nullptr back; h' = h + moe_out in the activations).
  const uint16_t *forward(int token, int position, int rope_offset = 0, const uint16_t *embedding_row = nullptr,
                          bool final = true) {
    uint16_t *dst = reinterpret_cast<uint16_t *>(activations.ptr("post_attn_norm") + ROW_BYTES);
    if (embedding_row)
      std::memcpy(dst, embedding_row, ROW_BYTES);
    else
      model.embed(token, dst);
    std::memset(activations.ptr("moe_out"), 0, ROW_BYTES);
    activations.sync_to_device("post_attn_norm", ROW_BYTES, ROW_BYTES);
    activations.sync_to_device("moe_out", ROW_BYTES);
    model.set_position(position, rope_offset);
    if (!final && hidden_runlist) {
      run_ms = hidden_runlist->run_ms();
      return nullptr;
    }
    run_ms = token_runlist->run_ms();
    activations.sync_from_device("logits", (size_t)VOCAB * 2);
    return activations.ptr<uint16_t>("logits");
  }

  /// A full-attention layer: input_norm folded into the qkv projection; q / k
  /// normed and roped, k, v into the cache at pos and the attention up to pos
  /// in one call; the out projection; the MoE.
  void add_attention_layer(npu_utils::npu_runlist &runlist, int layer) {
    create_layer_apps();
    for (const npu_utils::npu_app &app : attention_apps)
      model.call(runlist, app, layer, activations);
  }

  /// A linear-attention layer: input_norm folded into the qkv | z projection;
  /// conv1d (state in the cache), the gated delta rule (alpha / beta from x on
  /// the device, S in the cache) and the gated norm in one call; the out
  /// projection; the MoE.
  void add_linear_layer(npu_utils::npu_runlist &runlist, int layer) {
    create_layer_apps();
    for (const npu_utils::npu_app &app : linear_apps)
      model.call(runlist, app, layer, activations);
  }

  /// The final norm of residual + moe_out, then lm_head into "logits".
  void add_final(npu_utils::npu_runlist &runlist, Bind residual, Bind moe_out) {
    const Bind final_x = activations.bind(kArgActivations, "final");
    const Bind norm = model.final_norm.bind(kArgTables, "norm");
    const Bind lm_head = model.lm_head.bind(kArgWeights, "lm_head");
    const Bind logits = activations.bind(kArgActivations, "logits");
    const npu_utils::npu_app final_norm_lm_head = model.npu->create_app(std::make_unique<eng_ops::mvm::norm_metadata>(
        D, residual, moe_out, norm, final_x, std::vector<eng_ops::mvm::Segment>{{lm_head, logits, VOCAB}}));
    runlist.add(final_norm_lm_head, {model.lm_head.bo(), activations.bo(), model.final_norm.bo()});
  }

  qwen3_6_moe_model &model;
  arena activations;
  npu_utils::npu_runlist *token_runlist = nullptr; // build()'s
  bool want_hidden = false;                         // build() adds decode_hidden (soft registers set it)
  npu_utils::npu_runlist *hidden_runlist = nullptr; // decode_hidden: the layers without the final norm and lm_head
  double run_ms = 0;                              // the last forward()'s runlist

private:
  /// Each kind's four apps, in call order, made once per npu manager: every
  /// layer of a kind shares them (its parts at kAttentionLayer's / kLinearLayer's offsets).
  std::vector<npu_utils::npu_app> attention_apps, linear_apps;
  const npu_utils::npu_app_manager *apps_of = nullptr; // the manager they were made on

  void create_layer_apps() {
    if (apps_of == model.npu.get())
      return;
    apps_of = model.npu.get();
    const Bind residual = activations.bind(kArgActivations, "post_attn_norm", ROW_BYTES);
    const Bind moe_out = activations.bind(kArgActivations, "moe_out");
    const Bind input_norm = activations.bind(kArgActivations, "input_norm");
    const Bind input_residual = activations.bind(kArgActivations, "input_norm", ROW_BYTES);
    const Bind post_attn_norm = activations.bind(kArgActivations, "post_attn_norm");
    const Bind qkv = activations.bind(kArgActivations, "qkv"), z = activations.bind(kArgActivations, "z");
    const Bind y = activations.bind(kArgActivations, "y"), gated_attn = activations.bind(kArgActivations, "gated_attn");
    const Bind attn_out = activations.bind(kArgActivations, "attn_out");
    // the MoE both kinds end with: post_attn_norm = rms_add(h, attn_out) folded into
    // the router, top 8, experts and shared expert, which write moe_out
    auto norm_moe = [&](int like) {
      const arena &weights = model.layer_weights[like];
      return model.npu->create_app(std::make_unique<eng_ops::moe::norm_metadata>(
          input_residual, attn_out, model.layer_tables[like].bind(kArgTables, "norm_post"), post_attn_norm,
          weights.bind(kArgWeights, "router_lb"), weights.bind(kArgWeights, "experts_lb"),
          weights.bind(kArgWeights, "shared_lb"), moe_out));
    };
    {
      const arena &weights = model.layer_weights[kAttentionLayer], &tables = model.layer_tables[kAttentionLayer];
      const arena &cache = model.caches[kAttentionLayer];
      const Bind norm_in = tables.bind(kArgTables, "norm_in"), qk_norm = tables.bind(kArgTables, "qk_norm");
      const Bind position = model.params.bind(kArgParams, "pos");
      attention_apps = {
          model.npu->create_app(std::make_unique<eng_ops::mvm::norm_metadata>(
              D, residual, moe_out, norm_in, input_norm,
              std::vector<eng_ops::mvm::Segment>{{weights.bind(kArgWeights, "qkv"), qkv, ATT_QKV}})),
          model.npu->create_app(std::make_unique<eng_ops::attn_fused::metadata>(
              model.kv_rows, position, qkv, qk_norm, cache.bind(kArgCache, "k"), cache.bind(kArgCache, "v"), gated_attn)),
          model.npu->create_app(std::make_unique<eng_ops::mvm::metadata>(
              DQ, gated_attn, std::vector<eng_ops::mvm::Segment>{{weights.bind(kArgWeights, "out"), attn_out, D}})),
          norm_moe(kAttentionLayer)};
    }
    {
      const arena &weights = model.layer_weights[kLinearLayer], &tables = model.layer_tables[kLinearLayer];
      const arena &cache = model.caches[kLinearLayer];
      linear_apps = {
          model.npu->create_app(std::make_unique<eng_ops::mvm::norm_metadata>(
              D, residual, moe_out, tables.bind(kArgTables, "norm_in"), input_norm,
              std::vector<eng_ops::mvm::Segment>{{weights.bind(kArgWeights, "qkv"), qkv, LIN_QKV},
                                        {weights.bind(kArgWeights, "z"), z, LIN_O}})),
          model.npu->create_app(std::make_unique<eng_ops::gdn_decode::metadata>(
              qkv, weights.bind(kArgWeights, "conv_w"), cache.bind(kArgCache, "conv"), input_norm,
              weights.bind(kArgWeights, "ab_w"), cache.bind(kArgCache, "S"), tables.bind(kArgTables, "ssm_norm"), y)),
          model.npu->create_app(std::make_unique<eng_ops::mvm::metadata>(
              LIN_O, y, std::vector<eng_ops::mvm::Segment>{{weights.bind(kArgWeights, "out"), attn_out, D}})),
          norm_moe(kLinearLayer)};
    }
  }
};
