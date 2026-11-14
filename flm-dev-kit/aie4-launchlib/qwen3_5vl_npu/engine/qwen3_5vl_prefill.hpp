//===- qwen3_5vl_prefill.hpp - prefill: prompt chunks of L tokens ----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// forward() cuts a prompt into chunks of the built sizes, largest first, and
// decodes what is left below the smallest one token by token (the recurrent
// ops must not see padding rows: their state would advance).
//
// A chunk is exactly L tokens at cache row pos (pos is on the device, the pos
// block; L is built into the sequences, so each chunk size has its own
// runlist). build() declares per chunk size one runlist of every layer, then
// the final norm and lm_head of row L - 1 (graph.md section 5):
//   linear layer (5a)                          full-attention layer (5b)
//   rms_norm input norm + residual add         rms_norm input norm + residual add
//   q4k_dequant + gemm  qkv                    q4k_dequant + gemm  q | gate | k | v
//   q4k_dequant + gemm  z                      qk_norm_rope (K/V into the cache)
//   gemm alpha | beta (bf16 weight)            attn_prefill (causal, gated)
//   conv1d (+ SiLU, conv state)                q4k_dequant + gemm  o_proj
//   gdn_prefill_group (delta rule, S)          rms_norm post norm + residual add
//   rms_gated (gated RMSNorm)                  MLP as on the left
//   q4k_dequant + gemm  out_proj
//   rms_norm post norm + residual add
//   q4k_dequant + gemm  gate | up (GLU panels)
//   silu_mul (panel 32)
//   q4k_dequant + gemm  down
// No host step inside a chunk. Every chunk takes its rope rows per token from
// the spare rows after kv_rows (qk_norm_rope's rope_per_chunk): the host copies
// them from the table, mixing t / h / w for image tokens, so text and image
// chunks share one runlist.
//
// The activations hold MAX_CHUNK rows of everything; xh_in and xh_post are
// [x rows | h rows] (h from row L on). "wb" is the dequantized W of the
// projection in flight (the largest: gate | up).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "qwen3_5vl_decode.hpp"
#include "qwen3_5vl_model.hpp"

#include "attn_prefill_seq.hpp"
#include "conv1d_seq.hpp"
#include "gdn_prefill_group_seq.hpp"
#include "gemm_seq.hpp"
#include "q4k_dequant_seq.hpp"
#include "qk_norm_rope_seq.hpp"
#include "rms_gated_seq.hpp"
#include "rms_norm_seq.hpp"
#include "silu_mul_seq.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>

// The packages are built from config/<op>.toml. Their numbers must be the model's.
static_assert(attn_prefill::HEAD_DIM == qwen3_5vl_spec::head_dim &&
                  attn_prefill::Q_HEADS == qwen3_5vl_spec::num_attention_heads &&
                  attn_prefill::KV_HEADS == qwen3_5vl_spec::num_key_value_heads,
              "config/attn_prefill.toml: a head number is not the model's");
static_assert(qk_norm_rope::HEAD_DIM == qwen3_5vl_spec::head_dim &&
                  qk_norm_rope::Q_HEADS == qwen3_5vl_spec::num_attention_heads &&
                  qk_norm_rope::KV_HEADS == qwen3_5vl_spec::num_key_value_heads &&
                  qk_norm_rope::ROPE_DIM == qwen3_5vl_spec::rope_dim && qk_norm_rope::EPS == qwen3_5vl_spec::rms_norm_eps,
              "config/qk_norm_rope.toml: a number is not the model's");
static_assert(conv1d::D == qwen3_5vl_spec::lin_qkv_dim && conv1d::TAPS == qwen3_5vl_spec::linear_conv_kernel_dim,
              "config/conv1d.toml: a number is not the model's");
static_assert(gdn_prefill_group::D == qwen3_5vl_spec::hidden_size &&
                  gdn_prefill_group::V_HEADS == qwen3_5vl_spec::linear_num_value_heads &&
                  gdn_prefill_group::QK_HEADS == qwen3_5vl_spec::linear_num_key_heads &&
                  gdn_prefill_group::DK == qwen3_5vl_spec::linear_key_head_dim &&
                  gdn_prefill_group::DV == qwen3_5vl_spec::linear_value_head_dim &&
                  gdn_prefill_group::ABW_WORDS == gdn_decode_group::ABW_WORDS &&
                  gdn_prefill_group::ABW_A == gdn_decode_group::ABW_A &&
                  gdn_prefill_group::ABW_DT == gdn_decode_group::ABW_DT && MAX_CHUNK <= gdn_prefill_group::MAX_L,
              "config/gdn_prefill_group.toml: a number is not the model's, or not gdn_decode_group's");
static_assert(rms_gated::HEAD == qwen3_5vl_spec::linear_value_head_dim &&
                  rms_gated::HEADS == qwen3_5vl_spec::linear_num_value_heads &&
                  rms_gated::EPS == qwen3_5vl_spec::rms_norm_eps,
              "config/rms_gated.toml: a number is not the model's");

class qwen3_5vl_prefilling {
public:
  /// `chunk_sizes`: the chunk sizes to build (each a runlist in the ELF); a
  /// prompt's tail below the smallest runs on `decoding`.
  qwen3_5vl_prefilling(qwen3_5vl_model &model, qwen3_5vl_decoding &decoding, std::vector<int> chunk_sizes)
      : model(model), decoding(decoding), chunk_sizes(std::move(chunk_sizes)) {
    std::sort(this->chunk_sizes.rbegin(), this->chunk_sizes.rend());
    constexpr size_t rows = MAX_CHUNK;
    activations.reserve("xh_in", 2 * rows * ROW_BYTES);   // [x rows | h rows]
    activations.reserve("xh_post", 2 * rows * ROW_BYTES); // [x rows | h rows]
    activations.reserve("qkv", rows * std::max(LIN_QKV, ATT_QKV) * 2);
    activations.reserve("z", rows * LIN_V * 2);
    activations.reserve("ab", rows * qwen3_5vl_spec::lin_ab_row * 2);
    activations.reserve("qkvc", rows * LIN_QKV * 2);
    activations.reserve("o", rows * LIN_V * 2);
    activations.reserve("mix", rows * std::max(LIN_V, DQ) * 2); // rms_gated out; full: q [L][Q heads][256]
    activations.reserve("att", rows * DQ * 2);
    activations.reserve("attn_r", rows * ROW_BYTES);
    activations.reserve("gu", rows * 2 * MLP_I * 2);
    activations.reserve("act", rows * MLP_I * 2);
    activations.reserve("mlp_r", rows * ROW_BYTES);
    activations.reserve("xh_final", 2 * ROW_BYTES);
    activations.reserve("logits", (size_t)VOCAB * 2);
    // the largest W a projection dequantizes: gate | up
    activations.reserve("wb", q4k_dequant::wb_bytes(std::max({2 * MLP_I, LIN_QKV, ATT_QKV}), D));
    activations.allocate(model.device);
  }

  /// Every chunk size's runlist, on the model's (new) npu manager before its build().
  void build() {
    chunk_runlists.clear();
    for (int length : chunk_sizes)
      add_chunk(length);
  }

  /// A prompt `ids` [count] at cache rows position .. position + count - 1; token t
  /// takes rope position `rope[t]` and, when `rows` and rows[t] are given, that
  /// embedding (an image token's). Returns the last token's logits [VOCAB] bf16.
  const uint16_t *forward(const int *ids, int count, int position, const rope_position *rope,
                          const uint16_t *const *rows = nullptr) {
    const uint16_t *logits = nullptr;
    for (int done = 0; done < count;) {
      int length = 1;
      for (int size : chunk_sizes)
        if (size <= count - done) {
          length = size;
          break;
        }
      if (chunk_runlists.count(length)) {
        forward_chunk(ids + done, length, position + done, rope + done, rows ? rows + done : nullptr);
        logits = activations.ptr<uint16_t>("logits");
      } else {
        // decode: text takes table row rope_t (offset rope_t - cache row); an image token its own row at kv_rows
        const rope_position &p = rope[done];
        int rope_offset = p[0] - (position + done);
        if (p[1] != p[0] || p[2] != p[0]) {
          model.write_rope_row(model.kv_rows, p);
          model.params.sync_to_device("rope", qwen3_5vl_spec::rope_dim * 2, (size_t)model.kv_rows * qwen3_5vl_spec::rope_dim * 2);
          rope_offset = model.kv_rows - (position + done);
        }
        logits = decoding.forward(ids[done], position + done, rope_offset, rows ? rows[done] : nullptr);
      }
      done += length;
    }
    return logits;
  }

  /// Tokens `ids` [length] at cache rows position .. position + length - 1 in
  /// one chunk of a built size; the last token's logits are in "logits".
  void forward_chunk(const int *ids, int length, int position, const rope_position *rope,
                     const uint16_t *const *rows) {
    if (!chunk_runlists.count(length))
      throw std::invalid_argument("prefill: no chunk size " + std::to_string(length));
    uint16_t *h = activations.ptr<uint16_t>("xh_post") + (size_t)length * D;
    for (int token = 0; token < length; ++token) {
      if (rows && rows[token])
        std::memcpy(h + (size_t)token * D, rows[token], ROW_BYTES);
      else
        model.embed(ids[token], h + (size_t)token * D);
      model.write_rope_row(model.kv_rows + token, rope[token]);
    }
    std::memset(activations.ptr("mlp_r"), 0, (size_t)length * ROW_BYTES);
    activations.sync_to_device("xh_post", (size_t)length * ROW_BYTES, (size_t)length * ROW_BYTES);
    activations.sync_to_device("mlp_r", (size_t)length * ROW_BYTES);
    model.params.sync_to_device("rope", (size_t)length * qwen3_5vl_spec::rope_dim * 2,
                                (size_t)model.kv_rows * qwen3_5vl_spec::rope_dim * 2);
    model.set_position(position, 0);
    npu_ms += chunk_runlists[length]->run_ms();
    activations.sync_from_device("logits", (size_t)VOCAB * 2);
  }

  qwen3_5vl_model &model;
  qwen3_5vl_decoding &decoding;
  std::vector<int> chunk_sizes; // largest first
  arena activations;
  std::map<int, npu_utils::npu_runlist *> chunk_runlists; // [length]
  double npu_ms = 0;                                      // summed over forward_chunk()s

private:
  /// The runlist of a chunk of `length` tokens: every layer, then the final norm and lm_head.
  void add_chunk(int length) {
    const size_t h_rows = (size_t)length * ROW_BYTES; // where the h rows start in [x | h]
    constexpr float eps = qwen3_5vl_spec::rms_norm_eps;
    auto activation = [&](const char *part, size_t at = 0) { return activations.bind(kArgActivations, part, at); };
    auto create = [&](std::unique_ptr<npu_utils::npu_metadata> meta) { return model.npu->create_app(std::move(meta)); };
    const Bind wb = activation("wb");
    const Bind pos = model.params.bind(kArgParams, "pos");
    const Bind xh_in = activation("xh_in"), xh_post = activation("xh_post");
    const Bind attn_r = activation("attn_r"), mlp_r = activation("mlp_r");
    const arena &lin_weights = model.layer_weights[kLinearLayer], &lin_tables = model.layer_tables[kLinearLayer];
    const arena &lin_cache = model.caches[kLinearLayer];
    const arena &full_weights = model.layer_weights[kFullLayer], &full_tables = model.layer_tables[kFullLayer];
    const arena &full_cache = model.caches[kFullLayer];

    // linear layer (graph.md 5a), made against kLinearLayer
    const std::vector<npu_utils::npu_app> linear_apps = {
        // 5a #1 std:rms_norm: input norm + residual add
        create(std::make_unique<rms_norm::metadata>(length, D, eps, activation("xh_post", h_rows), mlp_r,
                                                    lin_tables.bind(kArgTables, "input_norm"), xh_in,
                                                    activation("xh_in", h_rows))),
        // 5a #2-3 std:q4k_dequant + std:gemm: qkv projection
        create(std::make_unique<q4k_dequant::metadata>(LIN_QKV, D, lin_weights.bind(kArgWeights, "lin_qkv"), wb)),
        create(std::make_unique<gemm::metadata>(length, D, LIN_QKV, xh_in, wb, activation("qkv"))),
        // 5a #4-5 std:q4k_dequant + std:gemm: z projection
        create(std::make_unique<q4k_dequant::metadata>(LIN_V, D, lin_weights.bind(kArgWeights, "lin_z"), wb)),
        create(std::make_unique<gemm::metadata>(length, D, LIN_V, xh_in, wb, activation("z"))),
        // 5a #6 std:gemm: alpha | beta projection, bf16 weight
        create(std::make_unique<gemm::metadata>(length, D, qwen3_5vl_spec::lin_ab_row, xh_in,
                                                lin_weights.bind(kArgWeights, "ab_gemm"), activation("ab"))),
        // 5a #7 conv1d_prefill: causal conv + SiLU, conv state in place
        create(std::make_unique<conv1d::metadata>(length, activation("qkv"), lin_tables.bind(kArgTables, "conv_w"),
                                                  lin_cache.bind(kArgCache, "conv_state"), activation("qkvc"),
                                                  lin_cache.bind(kArgCache, "conv_state"))),
        // 5a #8 gdn_prefill: gated delta rule over the chunk, S in place
        create(std::make_unique<gdn_prefill_group::metadata>(length, qwen3_5vl_spec::lin_ab_row, activation("qkvc"),
                                                             activation("ab"), lin_tables.bind(kArgTables, "ab_w"),
                                                             lin_cache.bind(kArgCache, "S"), activation("o"))),
        // 5a #9 rms_gated_prefill: gated RMSNorm
        create(std::make_unique<rms_gated::metadata>(length, activation("o"), activation("z"),
                                                     lin_tables.bind(kArgTables, "ssm_norm"), activation("mix"))),
        // 5a #10-11 std:q4k_dequant + std:gemm: out_proj
        create(std::make_unique<q4k_dequant::metadata>(D, LIN_V, lin_weights.bind(kArgWeights, "lin_out"), wb)),
        create(std::make_unique<gemm::metadata>(length, LIN_V, D, activation("mix"), wb, attn_r)),
        // 5a #12 std:rms_norm: post norm + residual add
        create(std::make_unique<rms_norm::metadata>(length, D, eps, activation("xh_in", h_rows), attn_r,
                                                    lin_tables.bind(kArgTables, "post_norm"), xh_post,
                                                    activation("xh_post", h_rows))),
        // 5a #13-14 std:q4k_dequant + std:gemm: gate | up, GLU panels
        create(std::make_unique<q4k_dequant::metadata>(2 * MLP_I, D, lin_weights.bind(kArgWeights, "gate_up"), wb)),
        create(std::make_unique<gemm::metadata>(length, D, 2 * MLP_I, xh_post, wb, activation("gu"))),
        // 5a #15 std:silu_mul: panel 32 (mvm_glu's rounding)
        create(std::make_unique<silu_mul::metadata>(length, MLP_I, 2 * MLP_I, MLP_I, activation("gu"),
                                                    activation("gu", 64), activation("act"), 32)),
        // 5a #16-17 std:q4k_dequant + std:gemm: down_proj
        create(std::make_unique<q4k_dequant::metadata>(D, MLP_I, lin_weights.bind(kArgWeights, "down"), wb)),
        create(std::make_unique<gemm::metadata>(length, MLP_I, D, activation("act"), wb, mlp_r))};

    // full-attention layer (graph.md 5b), made against kFullLayer
    const Bind k_cache = full_cache.bind(kArgCache, "k"), v_cache = full_cache.bind(kArgCache, "v");
    const std::vector<npu_utils::npu_app> full_apps = {
        // 5b #1 std:rms_norm: input norm + residual add
        create(std::make_unique<rms_norm::metadata>(length, D, eps, activation("xh_post", h_rows), mlp_r,
                                                    full_tables.bind(kArgTables, "input_norm"), xh_in,
                                                    activation("xh_in", h_rows))),
        // 5b #2-3 std:q4k_dequant + std:gemm: q | gate | k | v projection
        create(std::make_unique<q4k_dequant::metadata>(ATT_QKV, D, full_weights.bind(kArgWeights, "att_qkv"), wb)),
        create(std::make_unique<gemm::metadata>(length, D, ATT_QKV, xh_in, wb, activation("qkv"))),
        // 5b #4 qk_norm_rope_prefill: q/k norm, M-RoPE from the chunk's rows (after kv_rows), K/V into the cache
        create(std::make_unique<qk_norm_rope::metadata>(
            length, model.kv_rows, pos, activation("qkv"), full_tables.bind(kArgTables, "qk_norm"),
            model.params.bind(kArgParams, "rope", (size_t)model.kv_rows * qwen3_5vl_spec::rope_dim * 2),
            activation("mix"), k_cache, v_cache, true)),
        // 5b #5 attn_prefill: causal gated attention against cache rows 0..pos+L-1
        create(std::make_unique<attn_prefill::metadata>(length, model.kv_rows, ATT_QKV, pos, activation("mix"),
                                                        activation("qkv", (size_t)qwen3_5vl_spec::attn_gate_at * 2),
                                                        k_cache, v_cache, activation("att"))),
        // 5b #6-7 std:q4k_dequant + std:gemm: o_proj
        create(std::make_unique<q4k_dequant::metadata>(D, DQ, full_weights.bind(kArgWeights, "att_o"), wb)),
        create(std::make_unique<gemm::metadata>(length, DQ, D, activation("att"), wb, attn_r)),
        // 5b #8 std:rms_norm: post norm + residual add
        create(std::make_unique<rms_norm::metadata>(length, D, eps, activation("xh_in", h_rows), attn_r,
                                                    full_tables.bind(kArgTables, "post_norm"), xh_post,
                                                    activation("xh_post", h_rows))),
        // 5b #9-13 the MLP, as 5a #13-17
        create(std::make_unique<q4k_dequant::metadata>(2 * MLP_I, D, full_weights.bind(kArgWeights, "gate_up"), wb)),
        create(std::make_unique<gemm::metadata>(length, D, 2 * MLP_I, xh_post, wb, activation("gu"))),
        create(std::make_unique<silu_mul::metadata>(length, MLP_I, 2 * MLP_I, MLP_I, activation("gu"),
                                                    activation("gu", 64), activation("act"), 32)),
        create(std::make_unique<q4k_dequant::metadata>(D, MLP_I, full_weights.bind(kArgWeights, "down"), wb)),
        create(std::make_unique<gemm::metadata>(length, MLP_I, D, activation("act"), wb, mlp_r))};

    npu_utils::npu_runlist &runlist = model.npu->runlist("p" + std::to_string(length));
    for (int layer = 0; layer < LAYERS; ++layer)
      for (const npu_utils::npu_app &app : qwen3_5vl_spec::is_full(layer) ? full_apps : linear_apps)
        model.call(runlist, app, layer, activations);
    // 5c #1 mvm_decode: final norm of row L - 1 (h + mlp_r) + tied lm_head
    const size_t last = (size_t)(length - 1) * ROW_BYTES;
    const npu_utils::npu_app head = create(std::make_unique<mvm::norm_metadata>(
        D, activation("xh_post", h_rows + last), activation("mlp_r", last), model.head.bind(kArgWeights, "final_norm"),
        activation("xh_final"),
        std::vector<mvm::Segment>{{model.head.bind(kArgWeights, "lm_head"), activation("logits"), VOCAB}}));
    runlist.add(head, {model.head.bo(), activations.bo()});
    chunk_runlists[length] = &runlist;
  }
};
