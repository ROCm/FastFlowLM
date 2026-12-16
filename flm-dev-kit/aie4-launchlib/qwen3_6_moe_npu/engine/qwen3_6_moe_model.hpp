//===- qwen3_6_moe_model.hpp - what decode, prefill and vision share -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The model on the device: every weight resident in BOs (~20 GB), the caches,
// the position and rope tables, and the one npu_utils app manager whose ELF holds
// every module's runlists (decode, prefill, vision). Every op is a call of an
// app that owns the whole array. A layer's calls take the same five buffers,
// as the old engine's dispatches did:
//   kArgWeights      the layer's weights (lm_head for the final calls)
//   kArgActivations  the module's activations, shared by every layer
//   kArgTables       the layer's norms and small tables (the final norm for the final calls)
//   kArgParams       tables shared by every layer (pos block, rope)
//   kArgCache        the layer's recurrent state or K/V
// so one kernel (one sequence) serves every layer of a kind: the sequences are
// written against kLinearLayer and kAttentionLayer, whose parts have the
// offsets of every layer of their kind (an arena keeps parts in reserve order).
//
// The weights keep the old engine's layout (qwen3_6_moe_model_def.cpp), so
// model.q4nx is read as it is:
//   layer_weights: "qkv" ["z" "conv_w"] "out" "shared_lb" "router_lb" "experts_lb" ["ab_w" "ab_mm"]
//   layer_tables:  "norm_in" "norm_post" ["ssm_norm" "alpha" "beta" "A" "dt_bias"] | ["qk_norm": q_norm | k_norm]
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/aie4/arena.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "npu_utils/aie4/quiet_output.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"
#include "q4nx/aie4/q4nx_file.hpp"
#include "engine_ops.hpp"
#include "qwen_model.hpp"



#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

/// A layer call's buffers, in the order model.call() passes them.
constexpr unsigned kArgWeights = 0, kArgActivations = 1, kArgTables = 2, kArgParams = 3, kArgCache = 4;
/// The layers the sequences are written against: every layer of a kind has their part offsets.
constexpr int kLinearLayer = 0, kAttentionLayer = 3;
static_assert(!is_attn_layer(kLinearLayer) && is_attn_layer(kAttentionLayer));


/// One row of ggml Q4_K blocks (d, dmin fp16, scales[12], qs[128]: 144 B per 256 values) into `values` bf16.
inline void q4k_row_to_bf16(const uint8_t *block, int values, uint16_t *row) {
  auto half = [](const uint8_t *at) {
    const uint32_t h = at[0] | at[1] << 8, sign = (h & 0x8000u) << 16, exponent = h >> 10 & 31, mantissa = h & 1023;
    float value = exponent == 0    ? std::ldexp((float)mantissa, -24)
                  : exponent == 31 ? (mantissa ? NAN : INFINITY)
                                   : std::ldexp((float)(mantissa | 1024), (int)exponent - 25);
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    bits |= sign;
    std::memcpy(&value, &bits, 4);
    return value;
  };
  for (int at = 0; at < values; at += 256, block += 144) {
    const float d = half(block), dmin = half(block + 2);
    const uint8_t *scales = block + 4, *qs = block + 16;
    for (int group = 0; group < 8; ++group) {
      const int scale = group < 4 ? scales[group] & 63 : (scales[group + 4] & 15) | (scales[group - 4] >> 6) << 4;
      const int min = group < 4 ? scales[group + 4] & 63 : (scales[group + 4] >> 4) | (scales[group] >> 6) << 4;
      const float factor = d * (float)scale, offset = dmin * (float)min;
      for (int l = 0; l < 32; ++l) {
        const int q = group % 2 ? qs[group / 2 * 32 + l] >> 4 : qs[group / 2 * 32 + l] & 15;
        const volatile float product = factor * (float)q;
        row[at + group * 32 + l] = q4kc::float_to_bf16(product - offset);
      }
    }
  }
}

class qwen3_6_moe_model {
public:
  /// max_length: the longest context (a multiple of 64); the K/V caches hold
  /// kv_cache_rows(max_length) rows a head.
  qwen3_6_moe_model(xrt::device &device, const std::string &model_path, const std::string &package,
                    int layers = LAYERS, int max_length = 4096)
      : device(device), package(package), layers(layers) {
    start = std::chrono::steady_clock::now();
    resize(max_length);
    const auto file = std::make_shared<const q4nx_file>(model_path);
    layer_weights.resize(layers);
    layer_tables.resize(layers);
    for (int layer = 0; layer < layers; ++layer) {
      arena &weights = layer_weights[layer], &tables = layer_tables[layer];
      const bool attention = is_attn_layer(layer);
      if (attention) {
        weights.reserve("qkv", q4kc::chunk_bytes(ATT_QKV, D));
      } else {
        weights.reserve("qkv", q4kc::chunk_bytes(LIN_QKV, D));
        weights.reserve("z", q4kc::chunk_bytes(LIN_O, D));
        weights.reserve("conv_w", (size_t)qwen3_5_spec::linear_conv_kernel_dim * LIN_QKV * 2);
      }
      weights.reserve("out", q4kc::chunk_bytes(D, attention ? DQ : LIN_O));
      weights.reserve("shared_lb", (size_t)PAIR_BYTES + EXPERT_BYTES); // a header chunk (the shared gate vector), then the expert
      weights.reserve("router_lb", q4kc::chunk_bytes(MOE_ROUTER_ROWS, D));
      weights.reserve("experts_lb", (size_t)EXPERTS * EXPERT_BYTES);
      if (!attention) { // gdn_decode's alpha | beta per head, with A and dt_bias; prefill's bf16 panel (mm N = 64)
        weights.reserve("ab_w", (size_t)eng_ops::gdn_decode::V_HEADS * eng_ops::gdn_decode::ABW_WORDS * 4);
        weights.reserve("ab_mm", (size_t)D * 64 * 2);
      }
      tables.reserve("norm_in", D * 2);
      tables.reserve("norm_post", D * 2);
      if (attention) {
        tables.reserve("qk_norm", 2 * HEAD_DIM * 2);
      } else {
        tables.reserve("ssm_norm", LIN_DV * 2);
        tables.reserve("alpha", (size_t)D * LIN_V_HEADS * 2);
        tables.reserve("beta", (size_t)D * LIN_V_HEADS * 2);
        tables.reserve("A", LIN_V_HEADS * 4);
        tables.reserve("dt_bias", LIN_V_HEADS * 4);
      }
      weights.allocate(device, false);
      tables.allocate(device, false);
    }
    // the layers on 4 threads: the file reads overlap, and with build()'s ELF (wait_loaded())
    for (int reader = 0; reader < 4; ++reader)
      readers.emplace_back([this, file, reader] {
        for (int layer = reader; layer < this->layers; layer += 4) {
          arena &weights = layer_weights[layer], &tables = layer_tables[layer];
          // tensor `name` of this layer into `part` from byte `at` on (`bytes` 0: the rest of the part)
          auto read = [&](arena &into, const std::string &part, const char *name, size_t at = 0, size_t bytes = 0) {
            file->read("model.layer." + std::to_string(layer) + "." + name, into.ptr(part) + at,
                      bytes ? bytes : into.bytes(part) - at);
          };
          if (is_attn_layer(layer)) {
            // q_proj rows are [16 q heads | 16 gate heads], then k, v: one q|gate|k|v row
            read(weights, "qkv", "self_attn.q_proj.weight", 0, q4kc::chunk_bytes(2 * DQ, D));
            read(weights, "qkv", "self_attn.k_proj.weight", q4kc::chunk_bytes(2 * DQ, D), q4kc::chunk_bytes(DK, D));
            read(weights, "qkv", "self_attn.v_proj.weight", q4kc::chunk_bytes(2 * DQ + DK, D), q4kc::chunk_bytes(DV, D));
            read(weights, "out", "self_attn.o_proj.weight");
            read(tables, "qk_norm", "self_attn.q_norm.weight", 0, HEAD_DIM * 2);
            read(tables, "qk_norm", "self_attn.k_norm.weight", HEAD_DIM * 2, HEAD_DIM * 2);
          } else {
            read(weights, "qkv", "linear_attn.qkv_proj.weight");
            read(weights, "z", "self_attn.gate_proj.weight");
            read(weights, "out", "linear_attn.ssm_out_proj.weight");
            read(weights, "conv_w", "linear_attn.ssm_conv1d.weight");
            read(tables, "ssm_norm", "linear_attn.ssm_norm.weight");
            read(tables, "alpha", "linear_attn.ssm_alpha_proj.weight");
            read(tables, "beta", "linear_attn.ssm_beta_proj.weight");
            read(tables, "A", "linear_attn.ssm_a");
            read(tables, "dt_bias", "linear_attn.ssm_dt.bias");
            // mm's N = 64 panel: [K / 256][8 groups][64 columns][32 k] bf16, column < 32 alpha's, else beta's column - 32
            const uint16_t *alpha = tables.ptr<uint16_t>("alpha"), *beta = tables.ptr<uint16_t>("beta");
            uint16_t *panel = weights.ptr<uint16_t>("ab_mm");
            for (int row = 0; row < D; ++row)
              for (int column = 0; column < 64; ++column)
                panel[(((size_t)(row / 256) * 8 + row % 256 / 32) * 64 + column) * 32 + row % 32] =
                    column < 32 ? alpha[(size_t)row * LIN_V_HEADS + column] : beta[(size_t)row * LIN_V_HEADS + column - 32];
            eng_ops::gdn_decode::pack_ab_w(weights.ptr<uint32_t>("ab_w"), alpha, beta, tables.ptr<float>("A"),
                                  tables.ptr<float>("dt_bias"));
          }
          read(tables, "norm_in", "input_layernorm.weight");
          read(tables, "norm_post", "post_attention_layernorm.weight");
          std::memset(weights.ptr("shared_lb"), 0, PAIR_BYTES);
          read(weights, "shared_lb", "shared_expert_gate.weight", 0, D * 2);
          read(weights, "shared_lb", "mlp.shared_expert.weight", PAIR_BYTES);
          read(weights, "router_lb", "moe_router.weight", 0, q4kc::chunk_bytes(EXPERTS, D));
          if constexpr (MOE_ROUTER_ROWS > EXPERTS) // padding rows, zero
            std::memset(weights.ptr("router_lb") + q4kc::chunk_bytes(EXPERTS, D), 0,
                        q4kc::chunk_bytes(MOE_ROUTER_ROWS - EXPERTS, D));
          read(weights, "experts_lb", "mlp.experts.weight");
          weights.sync_to_device();
          tables.sync_to_device();
        }
      });
    lm_head.reserve("lm_head", q4kc::chunk_bytes(VOCAB, D));
    lm_head.allocate(device, false);
    file->read("lm_head.q4k.weight", lm_head.ptr("lm_head"), lm_head.bytes("lm_head"));
    lm_head.sync_to_device();
    final_norm.reserve("norm", ROW_BYTES);
    final_norm.allocate(device, false);
    file->read("model.norm.weight", final_norm.ptr("norm"), ROW_BYTES);
    final_norm.sync_to_device();
#if QWEN_Q4K_EMBEDDING
    embedding.resize((size_t)VOCAB * kEmbeddingRowBytes);
    file->read("model.embed_tokens.weight", embedding.data(), embedding.size());
#else
    embedding.resize((size_t)VOCAB * D);
    file->read("model.embed_tokens.weight", embedding.data(), embedding.size() * 2);
#endif
  }
  ~qwen3_6_moe_model() { wait_loaded(); }

  /// The layers' reads done (build() waits for them): load_seconds set.
  void wait_loaded() {
    if (readers.empty())
      return;
    for (std::thread &reader : readers)
      reader.join();
    readers.clear();
    load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }

  /// Rope rows past the positions' table: M-RoPE rows of image tokens (set_rope_rows), a chunk's worth.
  static constexpr int kSpareRopeRows = MAX_CHUNK + 64;

  xrt::device &device;
  std::string package;
  int layers;
  int max_length = 0, kv_rows = 0; // the longest context; the K/V rows a head (kv_cache_rows)
  /// New with every resize(): the modules declare their apps and runlists on it again, then build().
  std::unique_ptr<npu_utils::npu_app_manager> npu;
  std::vector<arena> layer_weights, layer_tables, caches;
  // "pos": this call's cache row and rope offset, then its rope row (attn_fused_mx; the device reads it); "rope"
  arena params;
  arena lm_head, final_norm;
  static constexpr size_t kQ4KBlockBytes = 144, kEmbeddingRowBytes = D / 256 * kQ4KBlockBytes;
  using EmbeddingElem = std::conditional_t<eng_cfg::kQ4KEmbedding, uint8_t, uint16_t>;
  std::vector<EmbeddingElem> embedding;

  /// Token `token`'s embedding into `row` [D] bf16.
  void embed(int token, uint16_t *row) const {
#if QWEN_Q4K_EMBEDDING
    q4k_row_to_bf16(embedding.data() + (size_t)token * kEmbeddingRowBytes, D, row);
#else
    std::memcpy(row, embedding.data() + (size_t)token * D, ROW_BYTES);
#endif
  }
  double load_seconds = 0;
  std::chrono::steady_clock::time_point start;
  std::vector<std::thread> readers;

  /// What depends on the longest context: the rope table, the K/V caches (the
  /// rows they hold kept) and a new npu manager, whose runlists the modules
  /// declare again before build().
  void resize(int max_length) {
    npu.reset();
    const int old_rows = kv_rows;
    this->max_length = max_length;
    kv_rows = kv_cache_rows(max_length);
    params = arena();
    params.reserve("pos", eng_ops::attn_fused::POS_WORDS * 4);
    params.reserve("rope", (size_t)(kv_rows + kSpareRopeRows) * 64 * 2);
    params.allocate(device);
    uint16_t *rope = params.ptr<uint16_t>("rope");
    for (int position = 0; position < kv_rows; ++position)
      for (int frequency = 0; frequency < 32; ++frequency) { // HF: fp32 angle, cos | sin rounded to bf16
        const float angle =
            (float)position * (1.0f / std::pow(qwen3_5_spec::rope_theta, (float)(2 * frequency) / 64.0f));
        rope[position * 64 + frequency] = q4kc::float_to_bf16((float)std::cos((double)angle));
        rope[position * 64 + 32 + frequency] = q4kc::float_to_bf16((float)std::sin((double)angle));
      }
    params.sync_to_device();
    // an attention layer's K / V (new size, old rows copied); a linear one's conv and DeltaNet state, made once
    caches.resize(layers);
    for (int layer = 0; layer < layers; ++layer) {
      if (!is_attn_layer(layer)) {
        if (!caches[layer].total()) {
          caches[layer].reserve("conv", (size_t)qwen3_5_spec::linear_conv_state * LIN_QKV * 2);
          caches[layer].reserve("S", (size_t)LIN_V_HEADS * LIN_DK * LIN_DV * 4);
          caches[layer].allocate(device);
        }
        continue;
      }
      arena cache;
      cache.reserve("k", kv_byte_at(kv_rows, ATT_KV_HEADS, 0));
      cache.reserve("v", kv_byte_at(kv_rows, ATT_KV_HEADS, 0));
      cache.allocate(device);
      if (old_rows) {
        const size_t bytes = (size_t)std::min(old_rows, kv_rows) * KV_ROW_BYTES; // only the rows copied
        for (const char *part : {"k", "v"})
          for (int head = 0; head < ATT_KV_HEADS; ++head) {
            caches[layer].sync_from_device(part, bytes, kv_byte_at(old_rows, head, 0));
            std::memcpy(cache.ptr<uint8_t>(part) + kv_byte_at(kv_rows, head, 0),
                        caches[layer].ptr<uint8_t>(part) + kv_byte_at(old_rows, head, 0), bytes);
            cache.sync_to_device(part, bytes, kv_byte_at(kv_rows, head, 0));
          }
      }
      caches[layer] = std::move(cache);
    }
    npu = std::make_unique<npu_utils::npu_app_manager>(device, package);
  }

  /// Rows kv_rows .. kv_rows + count - 1 of the rope table for `count` M-RoPE
  /// positions [count][3] (t, h, w): frequency j turns by positions[j % 3]
  /// (Qwen3.5's interleaved sections 11, 11, 10). A call reads them with
  /// rope_offset = kv_rows - its first cache row.
  void set_rope_rows(const int32_t *positions, int count) {
    if (count > kSpareRopeRows)
      throw std::invalid_argument("set_rope_rows: more rows than a chunk");
    uint16_t *rope = params.ptr<uint16_t>("rope") + (size_t)kv_rows * 64;
    for (int row = 0; row < count; ++row)
      for (int frequency = 0; frequency < 32; ++frequency) { // resize()'s formula
        const float angle = (float)positions[row * 3 + frequency % 3] *
                            (1.0f / std::pow(qwen3_5_spec::rope_theta, (float)(2 * frequency) / 64.0f));
        rope[row * 64 + frequency] = q4kc::float_to_bf16((float)std::cos((double)angle));
        rope[row * 64 + 32 + frequency] = q4kc::float_to_bf16((float)std::sin((double)angle));
      }
    params.sync_to_device("rope", (size_t)count * 64 * 2, (size_t)kv_rows * 64 * 2);
  }

  /// The pos block the next run reads: its first cache row, and rope row - cache row; then the
  /// rope row of that cache row (attn_fused_mx reads it there, not in the table).
  void set_position(int cache_row, int rope_offset) {
    int32_t *pos = params.ptr<int32_t>("pos");
    pos[eng_ops::attn_fused::PARAM_IDX_POS] = cache_row;
    pos[eng_ops::attn_fused::PARAM_IDX_ROPE_OFFSET] = rope_offset;
    const int rope_row = cache_row + rope_offset;
    if (rope_row < 0 || rope_row >= kv_rows + kSpareRopeRows)
      throw std::invalid_argument("set_position: no rope row " + std::to_string(rope_row));
    std::memcpy(pos + eng_ops::attn_fused::PARAM_IDX_ROPE, params.ptr<uint16_t>("rope") + (size_t)rope_row * eng_ops::attn_fused::ROPE_DIM,
                eng_ops::attn_fused::ROPE_DIM * 2);
    params.sync_to_device("pos", eng_ops::attn_fused::POS_WORDS * 4);
  }

  /// A call of `app` for `layer` on its five buffers, `activations` the module's.
  void call(npu_utils::npu_runlist &runlist, const npu_utils::npu_app &app, int layer, arena &activations) {
    runlist.add(app, {layer_weights[layer].bo(), activations.bo(), layer_tables[layer].bo(), params.bo(),
                      caches[layer].bo()});
  }

  /// The ELF of every declared runlist, its hw_context and runs. The ELF
  /// patcher prints a line per patched argument: kept off the console.
  void build() {
    {
      const npu_utils::quiet_output quiet;
      npu->build();
    }
    wait_loaded();
  }

  /// Every cache back to zeros: an empty context.
  void clear_caches() {
    for (int layer = 0; layer < layers; ++layer) {
      std::memset(caches[layer].ptr(is_attn_layer(layer) ? "k" : "conv"), 0, caches[layer].total());
      caches[layer].sync_to_device();
    }
  }
};
