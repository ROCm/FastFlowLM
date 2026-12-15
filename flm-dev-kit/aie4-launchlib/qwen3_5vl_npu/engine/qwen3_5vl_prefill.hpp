//===- qwen3_5vl_prefill.hpp - prefill: prompt chunks of L tokens ----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// forward() runs a prompt as steps from the front: a chunk of a built size, a
// decoded token, or a padded last chunk (the rest in a larger built size), the
// least time by the measured chunk_ms / decode_ms.
//
// A chunk is L tokens at cache row pos (pos is on the device, the pos block; L
// is built into the sequences, so each chunk size has its own runlists), of
// which the first `valid` are the prompt's (the rest: the last token again).
// The recurrent state must not see the padding: gdn_prefill takes the valid
// rows from word ABW_VALID of each linear layer's ab_w, and the host sets the
// conv state from the last valid qkv rows after each linear layer (conv1d took
// the padded ones). Their K/V rows go past the prompt (the next tokens write
// them again); the host moves row valid - 1 to row L - 1 for the final norm.
// build() declares per chunk size one runlist a layer, then one of the final
// norm and lm_head of row L - 1 (graph.md section 5):
//   linear layer (5a)                          full-attention layer (5b)
//   rms_add input norm + residual add          rms_add input norm + residual add
//   dqmm qkv                                   dqmm q | gate | k | v
//   dqmm z                                     qk_norm_rope (K/V into the cache)
//   dqmm_ab alpha | beta (bf16 panel)          attn_prefill_row (causal, gated)
//   conv1d (+ SiLU, conv state)                dqmm o_proj
//   gdn_prefill (delta rule, S)                rms_add post norm + residual add
//   rms_gated (gated RMSNorm)                  MLP as on the left
//   dqmm out_proj
//   rms_add post norm + residual add
//   dqmm gate | up with GLU: act = silu(gate) up
//   dqmm down
// A projection is one call dqmm::linear_metadata(K, L, N, glu, x, w, y) on the
// Q4_K weights as they are (the same ones decode's mvm reads): the op picks its
// program by K, L, N and glu.
// The host steps between the layers: only a padded chunk's conv state. Every chunk takes its rope rows per token from
// the spare rows after kv_rows (qk_norm_rope's rope_per_chunk): the host copies
// them from the table, mixing t / h / w for image tokens, so text and image
// chunks share one runlist.
//
// The activations (made in build(): attn_prefill_row's scratch follows the
// model's K/V rows) hold MAX_CHUNK rows of everything; xh_in and xh_post are
// [x rows | h rows] (h from row L on; rms_add's out). attn_prefill_row reads
// pos and the key blocks from "attn_hdr" (forward_chunk() writes it).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "qwen3_5vl_decode.hpp"
#include "qwen3_5vl_model.hpp"

#include "attn_prefill_seq.hpp"
#include "conv1d_seq.hpp"
#include "dqmm_seq.hpp"
#include "gdn_prefill_seq.hpp"
#include "mm_seq.hpp"
#include "qk_norm_rope_seq.hpp"
#include "rms_add_seq.hpp"
#include "rms_gated_seq.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>

// The packages are built from config/<op>.toml. Their numbers must be the model's.
static_assert(attn_prefill_row::HEAD_DIM == qwen3_5vl_spec::head_dim &&
                  attn_prefill_row::Q_HEADS == qwen3_5vl_spec::num_attention_heads &&
                  attn_prefill_row::KV_HEADS == qwen3_5vl_spec::num_key_value_heads && attn_prefill_row::HAS_GATE,
              "config/attn_prefill.toml: a head number is not the model's");
static_assert(2 * qwen3_5vl_spec::linear_num_value_heads <= 64,
              "ab_mm panel has 64 columns");
static_assert(rms_add::D == qwen3_5vl_spec::hidden_size && rms_add::EPS == qwen3_5vl_spec::rms_norm_eps,
              "config/rms_add.toml: a number is not the model's");
static_assert(qk_norm_rope::HEAD_DIM == qwen3_5vl_spec::head_dim &&
                  qk_norm_rope::Q_HEADS == qwen3_5vl_spec::num_attention_heads &&
                  qk_norm_rope::KV_HEADS == qwen3_5vl_spec::num_key_value_heads &&
                  qk_norm_rope::ROPE_DIM == qwen3_5vl_spec::rope_dim && qk_norm_rope::EPS == qwen3_5vl_spec::rms_norm_eps,
              "config/qk_norm_rope.toml: a number is not the model's");
static_assert(conv1d::D == qwen3_5vl_spec::lin_qkv_dim && conv1d::TAPS == qwen3_5vl_spec::linear_conv_kernel_dim,
              "config/conv1d.toml: a number is not the model's");
static_assert(gdn_prefill::D == qwen3_5vl_spec::hidden_size &&
                  gdn_prefill::V_HEADS == qwen3_5vl_spec::linear_num_value_heads &&
                  gdn_prefill::QK_HEADS == qwen3_5vl_spec::linear_num_key_heads &&
                  gdn_prefill::DK == qwen3_5vl_spec::linear_key_head_dim &&
                  gdn_prefill::DV == qwen3_5vl_spec::linear_value_head_dim &&
                  gdn_prefill::ABW_WORDS == gdn_decode::ABW_WORDS && gdn_prefill::ABW_A == gdn_decode::ABW_A &&
                  gdn_prefill::ABW_DT == gdn_decode::ABW_DT,
              "config/gdn_prefill.toml: a number is not the model's, or not gdn_decode's");
static_assert(rms_gated::HEAD == qwen3_5vl_spec::linear_value_head_dim &&
                  rms_gated::HEADS == qwen3_5vl_spec::linear_num_value_heads &&
                  rms_gated::EPS == qwen3_5vl_spec::rms_norm_eps,
              "config/rms_gated.toml: a number is not the model's");

class qwen3_5vl_prefilling {
public:
  /// `chunk_ms`: the chunk sizes to build (each its runlists in the ELF) and the ms of a chunk of each;
  /// `decode_ms`: a token on `decoding` (forward()'s schedule).
  qwen3_5vl_prefilling(qwen3_5vl_model &model, qwen3_5vl_decoding &decoding, std::map<int, double> chunk_ms,
                       double decode_ms)
      : model(model), decoding(decoding), chunk_ms(std::move(chunk_ms)), decode_ms(decode_ms) {
    for (const auto &[size, ms] : this->chunk_ms)
      chunk_sizes.push_back(size);
    std::sort(chunk_sizes.rbegin(), chunk_sizes.rend());
  }

  /// Every chunk size's runlist, on the model's (new) npu manager before its build().
  void build() {
    layer_runlists.clear();
    final_runlists.clear();
    // new with each build(): attn_prefill_row's scratch has the size of the model's K/V rows (resize())
    activations = arena();
    constexpr size_t rows = MAX_CHUNK;
    activations.reserve("xh_in", 2 * rows * ROW_BYTES);   // [x rows | h rows]
    activations.reserve("xh_post", 2 * rows * ROW_BYTES); // [x rows | h rows]
    activations.reserve("qkv", rows * std::max(LIN_QKV, ATT_QKV) * 2);
    activations.reserve("z", rows * LIN_V * 2);
    activations.reserve("ab", rows * 64 * 2); // mm's y [L][64]: [a NV | b NV | 0] a row
    activations.reserve("qkvc", rows * LIN_QKV * 2);
    activations.reserve("o", rows * LIN_V * 2);
    activations.reserve("mix", rows * std::max(LIN_V, DQ) * 2); // rms_gated out; full: q [L][Q heads][256]
    activations.reserve("att", rows * DQ * 2);
    activations.reserve("attn_r", rows * ROW_BYTES);
    activations.reserve("act", rows * MLP_I * 2);
    activations.reserve("mlp_r", rows * ROW_BYTES);
    activations.reserve("xh_final", 2 * ROW_BYTES);
    activations.reserve("logits", (size_t)VOCAB * 2);
    activations.reserve("attn_hdr", (size_t)attn_prefill_row::HDR_WORDS * 4);
    activations.reserve("attn_scratch", attn_prefill_row::scratch_elems(model.kv_rows / attn_prefill_row::BLK) * 2);
    activations.allocate(model.device);
    for (int length : chunk_sizes)
      add_chunk(length);
  }

  /// A prompt `ids` [count] at cache rows position .. position + count - 1; token t
  /// takes rope position `rope[t]` and, when `rows` and rows[t] are given, that
  /// embedding (an image token's). Returns the last token's logits [VOCAB] bf16.
  const uint16_t *forward(const int *ids, int count, int position, const rope_position *rope,
                          const uint16_t *const *rows = nullptr) {
    // the schedule: step[rest] with rest tokens to go (0: a decoded token, else the chunk size; past rest: padded,
    // at least lin_conv_state_rows valid and its K/V rows in the cache), ms[rest] the time from there
    std::vector<double> ms(count + 1, 0);
    std::vector<int> step(count + 1, 0);
    for (int rest = 1; rest <= count; ++rest) {
      ms[rest] = decode_ms + ms[rest - 1];
      for (int size : chunk_sizes) { // largest first: a tie keeps the larger chunk
        const bool fits =
            size <= rest || (rest >= qwen3_5vl_spec::lin_conv_state_rows &&
                             attn_prefill_row::key_blocks(position + count - rest, size) * attn_prefill_row::BLK <=
                                 model.kv_rows);
        const double total = chunk_ms.at(size) + (size <= rest ? ms[rest - size] : 0);
        // full chunks of the largest size first (4096 tokens: 2 chunks of 2048), else the least time
        if (rest >= size && size == chunk_sizes.front()) {
          ms[rest] = total;
          step[rest] = size;
          break;
        }
        if (fits && total < ms[rest]) {
          ms[rest] = total;
          step[rest] = size;
        }
      }
    }
    const uint16_t *logits = nullptr;
    for (int done = 0; done < count;) {
      const int length = step[count - done] ? step[count - done] : 1, valid = std::min(length, count - done);
      if (step[count - done]) {
        forward_chunk(ids + done, length, position + done, rope + done, rows ? rows + done : nullptr, valid);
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
      done += valid;
    }
    return logits;
  }

  /// Tokens `ids` [valid] at cache rows position .. position + valid - 1 in
  /// one chunk of a built size `length` (valid 0: length; the rows after are
  /// the last token again); the last token's logits are in "logits".
  void forward_chunk(const int *ids, int length, int position, const rope_position *rope,
                     const uint16_t *const *rows, int valid = 0) {
    if (!valid)
      valid = length;
    if (!final_runlists.count(length) || valid < 1 || valid > length ||
        (valid < length && valid < qwen3_5vl_spec::lin_conv_state_rows))
      throw std::invalid_argument("prefill: no chunk size " + std::to_string(length) + ", or " +
                                  std::to_string(valid) + " valid rows");
    uint16_t *h = activations.ptr<uint16_t>("xh_post") + (size_t)length * D;
    for (int token = 0; token < length; ++token) {
      const int from = std::min(token, valid - 1);
      if (rows && rows[from])
        std::memcpy(h + (size_t)token * D, rows[from], ROW_BYTES);
      else
        model.embed(ids[from], h + (size_t)token * D);
      model.write_rope_row(model.kv_rows + token, rope[from]);
    }
    std::memset(activations.ptr("mlp_r"), 0, (size_t)length * ROW_BYTES);
    activations.sync_to_device("xh_post", (size_t)length * ROW_BYTES, (size_t)length * ROW_BYTES);
    activations.sync_to_device("mlp_r", (size_t)length * ROW_BYTES);
    model.params.sync_to_device("rope", (size_t)length * qwen3_5vl_spec::rope_dim * 2,
                                (size_t)model.kv_rows * qwen3_5vl_spec::rope_dim * 2);
    model.set_position(position, 0);
    // attn_prefill_row's header block: this chunk's pos and key blocks (whole groups of BLK cache rows)
    const int blocks = attn_prefill_row::key_blocks(position, length);
    if (blocks * attn_prefill_row::BLK > model.kv_rows)
      throw std::invalid_argument("prefill: a chunk of " + std::to_string(length) + " at " + std::to_string(position) +
                                  " is past the " + std::to_string(model.kv_rows) + " K/V rows");
    attn_prefill_row::pack_header(activations.ptr<int32_t>("attn_hdr"), position, length, blocks);
    activations.sync_to_device("attn_hdr", (size_t)attn_prefill_row::HDR_WORDS * 4);
    // gdn_prefill's valid rows (0: all), in each linear layer's ab_w
    for (int layer = 0; layer < LAYERS; ++layer)
      if (!qwen3_5vl_spec::is_full(layer)) {
        int32_t &word = model.layer_tables[layer].ptr<int32_t>("ab_w")[gdn_prefill::ABW_VALID];
        if (word != (valid < length ? valid : 0)) {
          word = valid < length ? valid : 0;
          model.layer_tables[layer].sync_to_device("ab_w", 4, (size_t)gdn_prefill::ABW_VALID * 4);
        }
      }
    const std::vector<npu_utils::npu_runlist *> &runlists = layer_runlists.at(length);
    for (int layer = 0; layer < LAYERS; ++layer) {
      npu_ms += runlists[layer]->run_ms();
      if (valid < length && !qwen3_5vl_spec::is_full(layer)) { // the conv state: the last valid rows of conv1d's x
        constexpr int R = qwen3_5vl_spec::lin_conv_state_rows;
        const size_t at = (size_t)(valid - R) * LIN_QKV, bytes = (size_t)R * LIN_QKV * 2;
        activations.sync_from_device("qkv", bytes, at * 2);
        std::memcpy(model.caches[layer].ptr("conv_state"), activations.ptr<uint16_t>("qkv") + at, bytes);
        model.caches[layer].sync_to_device("conv_state", bytes);
      }
    }
    if (valid < length) { // the final norm reads row length - 1 (h + mlp_r): the last valid row's
      uint16_t *mlp_r = activations.ptr<uint16_t>("mlp_r");
      activations.sync_from_device("xh_post", ROW_BYTES, (size_t)(length + valid - 1) * ROW_BYTES);
      activations.sync_from_device("mlp_r", ROW_BYTES, (size_t)(valid - 1) * ROW_BYTES);
      std::memcpy(h + (size_t)(length - 1) * D, h + (size_t)(valid - 1) * D, ROW_BYTES);
      std::memcpy(mlp_r + (size_t)(length - 1) * D, mlp_r + (size_t)(valid - 1) * D, ROW_BYTES);
      activations.sync_to_device("xh_post", ROW_BYTES, (size_t)(2 * length - 1) * ROW_BYTES);
      activations.sync_to_device("mlp_r", ROW_BYTES, (size_t)(length - 1) * ROW_BYTES);
    }
    npu_ms += final_runlists[length]->run_ms();
    activations.sync_from_device("logits", (size_t)VOCAB * 2);
  }

  qwen3_5vl_model &model;
  qwen3_5vl_decoding &decoding;
  std::map<int, double> chunk_ms; // [length]: a chunk's ms (forward()'s schedule)
  double decode_ms;
  std::vector<int> chunk_sizes; // largest first
  arena activations;
  std::map<int, std::vector<npu_utils::npu_runlist *>> layer_runlists; // [length][layer]
  std::map<int, npu_utils::npu_runlist *> final_runlists;              // [length]
  double npu_ms = 0;                                                   // summed over forward_chunk()s

private:
  /// The runlists of a chunk of `length` tokens: one a layer, then the final norm and lm_head.
  void add_chunk(int length) {
    const size_t h_rows = (size_t)length * ROW_BYTES; // where the h rows start in [x | h]
    auto activation = [&](const char *part, size_t at = 0) { return activations.bind(kArgActivations, part, at); };
    // `rerun`: the op's program allows a call right after a call of the same program to run only its sequence
    auto create = [&](std::unique_ptr<npu_utils::npu_metadata> meta, bool rerun = false) {
      meta->rerun = rerun;
      return model.npu->create_app(std::move(meta));
    };
    // y = x W^T on Q4_K W (glu: y = silu(gate) up, N / 2 wide): the op picks the program of K, length, N and glu
    auto project = [&](int k, bool glu, int N, Bind x, Bind w, Bind y) {
      auto op = std::make_unique<dqmm::linear_metadata>(k, length, N, glu, x, w, y);
      const bool rerun = op->rerun; // the op knows which of its programs allow it
      return create(std::move(op), rerun);
    };
    // y = rmsnorm(h + r) w into [x | h] of `out` (y rows, then h rows)
    auto norm_add = [&](Bind h, Bind r, Bind w, Bind out) {
      return create(std::make_unique<rms_add::metadata>(length, h, r, w, out), true);
    };
    const Bind pos = model.params.bind(kArgParams, "pos");
    const Bind xh_in = activation("xh_in"), xh_post = activation("xh_post");
    const Bind attn_r = activation("attn_r"), mlp_r = activation("mlp_r");
    const arena &lin_weights = model.layer_weights[kLinearLayer], &lin_tables = model.layer_tables[kLinearLayer];
    const arena &lin_cache = model.caches[kLinearLayer];
    const arena &full_weights = model.layer_weights[kFullLayer], &full_tables = model.layer_tables[kFullLayer];
    const arena &full_cache = model.caches[kFullLayer];

    // linear layer (graph.md 5a), made against kLinearLayer
    const std::vector<npu_utils::npu_app> linear_apps = {
        // 5a #1 rms_add: input norm + residual add
        norm_add(activation("xh_post", h_rows), mlp_r, lin_tables.bind(kArgTables, "input_norm"), xh_in),
        // 5a #2-3 dqmm: qkv and z projections
        project(D, false, LIN_QKV, xh_in, lin_weights.bind(kArgWeights, "lin_qkv"), activation("qkv")),
        project(D, false, LIN_V, xh_in, lin_weights.bind(kArgWeights, "lin_z"), activation("z")),
        // 5a #4 mm: alpha | beta on the bf16 N=64 panel, y row [a NV | b NV]
        [&] {
          auto op = std::make_unique<mm::metadata>(D, length, 64, mm::Act::none, xh_in,
                                                   lin_weights.bind(kArgWeights, "ab_mm"), activation("ab"));
          const bool rerun = op->rerun;
          return create(std::move(op), rerun);
        }(),
        // 5a #5 conv1d: causal conv + SiLU, conv state in place
        create(std::make_unique<conv1d::metadata>(length, activation("qkv"), lin_tables.bind(kArgTables, "conv_w"),
                                                  lin_cache.bind(kArgCache, "conv_state"), activation("qkvc"),
                                                  lin_cache.bind(kArgCache, "conv_state")),
               true),
        // 5a #6 gdn_prefill: gated delta rule over the chunk (32-token chunks, any length), S in place
        create(std::make_unique<gdn_prefill::metadata>(length, 64, activation("qkvc"), activation("ab"),
                                                       lin_tables.bind(kArgTables, "ab_w"),
                                                       lin_cache.bind(kArgCache, "S"), activation("o"))),
        // 5a #7 rms_gated: gated RMSNorm
        create(std::make_unique<rms_gated::metadata>(length, activation("o"), activation("z"),
                                                     lin_tables.bind(kArgTables, "ssm_norm"), activation("mix")),
               true),
        // 5a #8 dqmm: out_proj
        project(LIN_V, false, D, activation("mix"), lin_weights.bind(kArgWeights, "lin_out"), attn_r),
        // 5a #9 rms_add: post norm + residual add
        norm_add(activation("xh_in", h_rows), attn_r, lin_tables.bind(kArgTables, "post_norm"), xh_post),
        // 5a #10-11 dqmm: gate | up with GLU (act = silu(gate) up), then down
        project(D, true, 2 * MLP_I, xh_post, lin_weights.bind(kArgWeights, "gate_up"), activation("act")),
        project(MLP_I, false, D, activation("act"), lin_weights.bind(kArgWeights, "down"), mlp_r)};

    // full-attention layer (graph.md 5b), made against kFullLayer
    const Bind k_cache = full_cache.bind(kArgCache, "k"), v_cache = full_cache.bind(kArgCache, "v");
    const std::vector<npu_utils::npu_app> full_apps = {
        // 5b #1 rms_add: input norm + residual add
        norm_add(activation("xh_post", h_rows), mlp_r, full_tables.bind(kArgTables, "input_norm"), xh_in),
        // 5b #2 dqmm: q | gate | k | v projection
        project(D, false, ATT_QKV, xh_in, full_weights.bind(kArgWeights, "att_qkv"), activation("qkv")),
        // 5b #3 qk_norm_rope: q/k norm, M-RoPE from the chunk's rows (after kv_rows), K/V into the cache
        create(std::make_unique<qk_norm_rope::metadata>(
                   length, model.kv_rows, pos, activation("qkv"), full_tables.bind(kArgTables, "qk_norm"),
                   model.params.bind(kArgParams, "rope", (size_t)model.kv_rows * qwen3_5vl_spec::rope_dim * 2),
                   activation("mix"), k_cache, v_cache, true),
               true),
        // 5b #4 attn_prefill_row: causal gated attention against cache rows 0..pos+L-1 (pos, key blocks: attn_hdr)
        create(std::make_unique<attn_prefill_row::metadata>(
                   length, model.kv_rows, ATT_QKV, activation("attn_hdr"), activation("mix"),
                   activation("qkv", (size_t)qwen3_5vl_spec::attn_gate_at * 2), k_cache, v_cache,
                   activation("attn_scratch"), activation("att")),
               true),
        // 5b #5 dqmm: o_proj
        project(DQ, false, D, activation("att"), full_weights.bind(kArgWeights, "att_o"), attn_r),
        // 5b #6 rms_add: post norm + residual add
        norm_add(activation("xh_in", h_rows), attn_r, full_tables.bind(kArgTables, "post_norm"), xh_post),
        // 5b #7-8 the MLP, as 5a #10-11
        project(D, true, 2 * MLP_I, xh_post, full_weights.bind(kArgWeights, "gate_up"), activation("act")),
        project(MLP_I, false, D, activation("act"), full_weights.bind(kArgWeights, "down"), mlp_r)};

    for (int layer = 0; layer < LAYERS; ++layer) {
      npu_utils::npu_runlist &runlist = model.npu->runlist("p" + std::to_string(length) + "_l" + std::to_string(layer));
      for (const npu_utils::npu_app &app : qwen3_5vl_spec::is_full(layer) ? full_apps : linear_apps)
        model.call(runlist, app, layer, activations);
      layer_runlists[length].push_back(&runlist);
    }
    // 5c #1 mvm_decode: final norm of row L - 1 (h + mlp_r) + tied lm_head
    const size_t last = (size_t)(length - 1) * ROW_BYTES;
    const npu_utils::npu_app head = create(std::make_unique<mvm::norm_metadata>(
        D, activation("xh_post", h_rows + last), activation("mlp_r", last), model.head.bind(kArgWeights, "final_norm"),
        activation("xh_final"),
        std::vector<mvm::Segment>{{model.head.bind(kArgWeights, "lm_head"), activation("logits"), VOCAB}}));
    npu_utils::npu_runlist &final_runlist = model.npu->runlist("p" + std::to_string(length) + "_final");
    final_runlist.add(head, {model.head.bo(), activations.bo()});
    final_runlists[length] = &final_runlist;
  }
};
