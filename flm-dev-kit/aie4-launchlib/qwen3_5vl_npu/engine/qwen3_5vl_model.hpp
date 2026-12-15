//===- qwen3_5vl_model.hpp - what decode and prefill share -----------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The language model on the device: every weight resident in BOs, the caches
// (K/V of the full layers, conv state and DeltaNet state of the linear
// layers), the position and rope tables, and the one npu_utils app manager
// whose ELF holds every module's runlists (decode, prefill, vision). Every op
// is a call of an app that owns the whole array. A layer's calls take the same
// five buffers:
//   kArgWeights      the layer's weights (the head's for the final call)
//   kArgActivations  the module's activations, shared by every layer
//   kArgTables       the layer's norms and small tables
//   kArgParams       tables shared by every layer (pos block, rope)
//   kArgCache        the layer's caches
// Two layer kinds (qwen3_5vl_spec::is_full): each kind's apps are made against
// its first layer (kLinearLayer, kFullLayer), and every layer of a kind
// reserves the same parts in the same order, so one app serves the kind.
//
// Device layout (reserve order; Q4_K = 64 x 256 chunks of 9472 B; NV = v heads):
//   weights, linear: lin_qkv [LIN_QKV x D] | lin_z [LIN_V x D] | lin_out [D x LIN_V] |
//                    gate_up [2 MLP_I x D] ([32 gate | 32 up] panels) | down [D x MLP_I] |
//                    ab_mm bf16 [D / 256][8][64][32] (mm's N=64 panel: column c < NV alpha's c,
//                    NV <= c < 2 NV beta's c - NV, the rest zero)
//   weights, full:   att_qkv [ATT_QKV x D] (q | gate | k | v) | att_o | gate_up | down
//   tables, linear:  input_norm | post_norm | conv_w bf16 [4][LIN_QKV] | ab_w (pack_ab_w) | ssm_norm [128]
//   tables, full:    input_norm | post_norm | qk_norm [q_norm 256 | k_norm 256]
//   caches, linear:  conv_state bf16 [3][LIN_QKV] | S fp32 [NV][4][128][32]
//   caches, full:    k, v bf16 [KV_HEADS][kv_rows][256]
//   head:            lm_head Q4_K [248320 x D] | final_norm
//   params:          pos int32 [attn_fused_s::POS_WORDS] (param, then the token's rope row) |
//                    rope bf16 [kv_rows + ROPE_SPARE_ROWS][64]
// The embedding stays on the host as ggml Q6_K blocks; a token's row is
// dequantized when it is used.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/aie4/arena.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "npu_utils/aie4/quiet_output.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"
#include "q4nx/aie4/q4nx_file.hpp"
#include "qwen3_5vl_layout.hpp"

#include "attn_fused_seq.hpp"
#include "gdn_decode_seq.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

/// A layer call's buffers, in the order model.call() passes them.
constexpr unsigned kArgWeights = 0, kArgActivations = 1, kArgTables = 2, kArgParams = 3, kArgCache = 4;
using qwen3_5vl_spec::kFullLayer;
using qwen3_5vl_spec::kLinearLayer;

static_assert(gdn_decode::D == qwen3_5vl_spec::hidden_size &&
                  gdn_decode::V_HEADS == qwen3_5vl_spec::linear_num_value_heads &&
                  gdn_decode::QK_HEADS == qwen3_5vl_spec::linear_num_key_heads &&
                  gdn_decode::DK == qwen3_5vl_spec::linear_key_head_dim &&
                  gdn_decode::DV == qwen3_5vl_spec::linear_value_head_dim &&
                  gdn_decode::TAPS == qwen3_5vl_spec::linear_conv_kernel_dim &&
                  gdn_decode::STATE_ROWS == qwen3_5vl_spec::lin_conv_state_rows &&
                  gdn_decode::Z_OFFSET == LIN_QKV,
              "config/gdn_decode.toml: a number is not the model's (Z_OFFSET: z right after the qkv row)");
static_assert(2 * qwen3_5vl_spec::linear_num_value_heads <= 64 && qwen3_5vl_spec::hidden_size % 256 == 0,
              "dqmm_ab's panel: 64 columns (alpha | beta), K a multiple of 256");

/// A rope position (t, h, w): equal for text, an image token's own (M-RoPE).
using rope_position = std::array<int, 3>;

class qwen3_5vl_model {
public:
  /// The linear layers' recurrent state: conv state bf16 [3][LIN_QKV], S fp32 [V_HEADS][DV][DK].
  static constexpr size_t kConvStateBytes = (size_t)qwen3_5vl_spec::lin_conv_state_rows * LIN_QKV * 2;
  static constexpr size_t kStateBytes = (size_t)qwen3_5vl_spec::linear_num_value_heads *
                                        qwen3_5vl_spec::linear_key_head_dim * qwen3_5vl_spec::linear_value_head_dim * 4;
  static constexpr int kAbW = qwen3_5vl_spec::linear_num_value_heads; // alpha / beta columns

  /// max_length: the longest context; the K/V caches hold kv_cache_rows(max_length) rows a head.
  qwen3_5vl_model(xrt::device &device, const std::string &model_path, const std::string &package, int max_length)
      : device(device), package(package) {
    start = std::chrono::steady_clock::now();
    const auto file = std::make_shared<const q4nx_file>(model_path);
    layer_weights.resize(LAYERS);
    layer_tables.resize(LAYERS);
    caches.resize(LAYERS);
    for (int layer = 0; layer < LAYERS; ++layer) {
      // the reserve order is the device layout: the same for every layer of a kind
      arena &weights = layer_weights[layer], &tables = layer_tables[layer];
      if (qwen3_5vl_spec::is_full(layer)) {
        weights.reserve("att_qkv", q4kc::chunk_bytes(ATT_QKV, D));
        weights.reserve("att_o", q4kc::chunk_bytes(D, DQ));
      } else {
        weights.reserve("lin_qkv", q4kc::chunk_bytes(LIN_QKV, D));
        weights.reserve("lin_z", q4kc::chunk_bytes(LIN_V, D));
        weights.reserve("lin_out", q4kc::chunk_bytes(D, LIN_V));
      }
      weights.reserve("gate_up", q4kc::chunk_bytes(2 * MLP_I, D));
      weights.reserve("down", q4kc::chunk_bytes(D, MLP_I));
      tables.reserve("input_norm", ROW_BYTES);
      tables.reserve("post_norm", ROW_BYTES);
      if (qwen3_5vl_spec::is_full(layer)) {
        tables.reserve("qk_norm", 2 * HEAD_DIM * 2);
      } else {
        weights.reserve("ab_mm", (size_t)D * 64 * 2); // prefill's alpha | beta (dqmm_ab)
        tables.reserve("conv_w", (size_t)qwen3_5vl_spec::linear_conv_kernel_dim * LIN_QKV * 2);
        tables.reserve("ab_w", (size_t)gdn_decode::V_HEADS * gdn_decode::ABW_WORDS * 4);
        tables.reserve("ssm_norm", (size_t)qwen3_5vl_spec::linear_value_head_dim * 2);
        // the recurrent state does not depend on max_length: made once, here
        caches[layer].reserve("conv_state", kConvStateBytes);
        caches[layer].reserve("S", kStateBytes);
        caches[layer].allocate(device);
      }
      weights.allocate(device, false);
      tables.allocate(device, true); // ab_w's pad
    }
    resize(max_length);
    // the layers on 4 threads: the file reads overlap each other and build()'s ELF (wait_loaded())
    for (int reader = 0; reader < 4; ++reader)
      readers.emplace_back([this, file, reader] {
        for (int layer = reader; layer < LAYERS; layer += 4) {
          arena &weights = layer_weights[layer], &tables = layer_tables[layer];
          // tensor `name` of this layer into `part` from byte `at` on (`bytes` 0: the rest of the part)
          auto read = [&](arena &into, const std::string &part, const char *name, size_t at = 0, size_t bytes = 0) {
            file->read("model.layers." + std::to_string(layer) + "." + name, into.ptr(part) + at,
                       bytes ? bytes : into.bytes(part) - at);
          };
          if (qwen3_5vl_spec::is_full(layer)) {
            // q_proj's rows are [q heads | gate heads] (the converter's order), then k, v: one q | gate | k | v row
            read(weights, "att_qkv", "self_attn.q_proj.weight", 0, q4kc::chunk_bytes(2 * DQ, D));
            read(weights, "att_qkv", "self_attn.k_proj.weight", q4kc::chunk_bytes(2 * DQ, D), q4kc::chunk_bytes(DKV, D));
            read(weights, "att_qkv", "self_attn.v_proj.weight", q4kc::chunk_bytes(2 * DQ + DKV, D),
                 q4kc::chunk_bytes(DKV, D));
            read(weights, "att_o", "self_attn.o_proj.weight");
          } else {
            read(weights, "lin_qkv", "linear_attn.qkv_proj.weight");
            read(weights, "lin_z", "self_attn.gate_proj.weight");
            read(weights, "lin_out", "linear_attn.ssm_out_proj.weight");
          }
          read(weights, "gate_up", "mlp.gate_up_proj.weight");
          read(weights, "down", "mlp.down_proj.weight");
          read(tables, "input_norm", "input_layernorm.weight");
          read(tables, "post_norm", "post_attention_layernorm.weight");
          if (qwen3_5vl_spec::is_full(layer)) {
            read(tables, "qk_norm", "self_attn.q_norm.weight", 0, HEAD_DIM * 2);
            read(tables, "qk_norm", "self_attn.k_norm.weight", HEAD_DIM * 2, HEAD_DIM * 2);
          } else {
            read(tables, "conv_w", "linear_attn.ssm_conv1d.weight");
            read(tables, "ssm_norm", "linear_attn.ssm_norm.weight");
            // alpha / beta bf16 [D][NV]; A (= -exp(A_log)) and dt_bias fp32 [NV]
            const std::string prefix = "model.layers." + std::to_string(layer) + ".linear_attn.";
            std::vector<uint16_t> alpha((size_t)D * kAbW), beta((size_t)D * kAbW);
            float A[kAbW], dt_bias[kAbW];
            file->read(prefix + "ssm_alpha_proj.weight", alpha.data(), alpha.size() * 2);
            file->read(prefix + "ssm_beta_proj.weight", beta.data(), beta.size() * 2);
            file->read(prefix + "ssm_a", A, sizeof(A));
            file->read(prefix + "ssm_dt.bias", dt_bias, sizeof(dt_bias));
            gdn_decode::pack_ab_w(tables.ptr<uint32_t>("ab_w"), alpha.data(), beta.data(), A, dt_bias);
            // dqmm_ab's panel [K / 256][8 groups][64 columns][32 k] bf16: column c < NV alpha's, NV <= c < 2 NV
            // beta's c - NV, the rest zero; y row = [a NV | b NV | 0]
            uint16_t *panel = weights.ptr<uint16_t>("ab_mm");
            std::memset(panel, 0, weights.bytes("ab_mm"));
            for (int row = 0; row < D; ++row)
              for (int column = 0; column < 2 * kAbW; ++column)
                panel[(((size_t)(row / 256) * 8 + row % 256 / 32) * 64 + column) * 32 + row % 32] =
                    column < kAbW ? alpha[(size_t)row * kAbW + column] : beta[(size_t)row * kAbW + column - kAbW];
          }
          weights.sync_to_device();
          tables.sync_to_device();
        }
      });
    head.reserve("lm_head", q4kc::chunk_bytes(VOCAB, D));
    head.reserve("final_norm", ROW_BYTES);
    head.allocate(device, false);
    file->read("lm_head.weight", head.ptr("lm_head"), head.bytes("lm_head"));
    file->read("model.norm.weight", head.ptr("final_norm"), ROW_BYTES);
    head.sync_to_device();
    embedding.resize((size_t)VOCAB * EMBED_ROW_BYTES);
    file->read("model.embed_tokens.weight", embedding.data(), embedding.size());
  }
  ~qwen3_5vl_model() { wait_loaded(); }

  /// The layers' reads done (build() waits for them): load_seconds set.
  void wait_loaded() {
    if (readers.empty())
      return;
    for (std::thread &reader : readers)
      reader.join();
    readers.clear();
    load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }

  xrt::device &device;
  std::string package;
  int max_length = 0, kv_rows = 0; // the longest context; the K/V rows a head (kv_cache_rows)
  /// New with every resize(): the modules declare their apps and runlists on it again, then build().
  std::unique_ptr<npu_utils::npu_app_manager> npu;
  std::vector<arena> layer_weights, layer_tables, caches;
  arena params; // "pos": this call's first cache row, rope offset, then its rope row (the device reads it); "rope"
  arena head;   // "lm_head", "final_norm"
  std::vector<uint8_t> embedding; // [VOCAB][EMBED_ROW_BYTES] ggml Q6_K, on the host
  double load_seconds = 0;
  std::chrono::steady_clock::time_point start;
  std::vector<std::thread> readers;

  /// What depends on the longest context: the rope table, the full layers' K/V
  /// caches (the rows they hold kept) and a new npu manager, whose runlists the
  /// modules declare again before build().
  void resize(int max_length) {
    npu.reset();
    const int old_rows = kv_rows;
    this->max_length = max_length;
    kv_rows = kv_cache_rows(max_length);
    constexpr int R = qwen3_5vl_spec::rope_dim, F = R / 2; // a rope row: cos [F] | sin [F]
    params = arena();
    params.reserve("pos", attn_fused_s::POS_WORDS * 4);
    params.reserve("rope", (size_t)(kv_rows + ROPE_SPARE_ROWS) * R * 2);
    params.allocate(device);
    uint16_t *rope = params.ptr<uint16_t>("rope");
    for (int position = 0; position < kv_rows; ++position)
      for (int frequency = 0; frequency < F; ++frequency) { // HF: fp32 angle, cos | sin rounded to bf16
        const float inv_freq = 1.0f / std::pow(qwen3_5vl_spec::rope_theta, (float)(2 * frequency) / R);
        const float angle = (float)position * inv_freq;
        rope[(size_t)position * R + frequency] = q4kc::float_to_bf16((float)std::cos((double)angle));
        rope[(size_t)position * R + F + frequency] = q4kc::float_to_bf16((float)std::sin((double)angle));
      }
    params.sync_to_device();
    // every full layer's K / V at the new size, the old rows copied
    for (int layer = kFullLayer; layer < LAYERS; layer += qwen3_5vl_spec::full_attention_interval) {
      arena cache;
      cache.reserve("k", kv_at(kv_rows, KV_HEADS, 0) * 2);
      cache.reserve("v", kv_at(kv_rows, KV_HEADS, 0) * 2);
      cache.allocate(device);
      if (old_rows) {
        const size_t bytes = (size_t)std::min(old_rows, kv_rows) * HEAD_DIM * 2; // only the rows copied
        for (const char *part : {"k", "v"})
          for (int head_index = 0; head_index < KV_HEADS; ++head_index) {
            caches[layer].sync_from_device(part, bytes, kv_at(old_rows, head_index, 0) * 2);
            std::memcpy(cache.ptr<uint16_t>(part) + kv_at(kv_rows, head_index, 0),
                        caches[layer].ptr<uint16_t>(part) + kv_at(old_rows, head_index, 0), bytes);
            cache.sync_to_device(part, bytes, kv_at(kv_rows, head_index, 0) * 2);
          }
      }
      caches[layer] = std::move(cache);
    }
    npu = std::make_unique<npu_utils::npu_app_manager>(device, package);
  }

  /// The pos block the next run reads: its first cache row, rope row - cache row, then that rope row (attn_fused_s).
  void set_position(int cache_row, int rope_offset) {
    int32_t *pos = params.ptr<int32_t>("pos");
    pos[attn_fused_s::PARAM_IDX_POS] = cache_row;
    pos[attn_fused_s::PARAM_IDX_ROPE_OFFSET] = rope_offset;
    const int rope_row = cache_row + rope_offset;
    if (rope_row < 0 || rope_row >= kv_rows + ROPE_SPARE_ROWS)
      throw std::invalid_argument("set_position: no rope row " + std::to_string(rope_row));
    std::memcpy(pos + attn_fused_s::PARAM_IDX_ROPE,
                params.ptr<uint16_t>("rope") + (size_t)rope_row * attn_fused_s::ROPE_DIM, attn_fused_s::ROPE_DIM * 2);
    params.sync_to_device("pos", attn_fused_s::POS_WORDS * 4);
  }

  /// Rope row `row` of the table (spare rows included) for `position`: frequency j from
  /// table row position[j % 3] (M-RoPE interleaved), so no new trigonometry. Not synced.
  void write_rope_row(int row, const rope_position &position) {
    constexpr int R = qwen3_5vl_spec::rope_dim, F = R / 2;
    uint16_t *rope = params.ptr<uint16_t>("rope");
    for (int frequency = 0; frequency < F; ++frequency) {
      const uint16_t *from = rope + (size_t)position[frequency % 3] * R;
      rope[(size_t)row * R + frequency] = from[frequency];
      rope[(size_t)row * R + F + frequency] = from[F + frequency];
    }
  }

  /// Token `token`'s embedding row into `out` [D] bf16: ggml's dequantize_row_q6_K, then RNE.
  void embed(int token, uint16_t *out) const {
    const uint8_t *block = embedding.data() + (size_t)token * EMBED_ROW_BYTES;
    for (int at = 0; at < D; at += Q6K_BLOCK, block += Q6K_BLOCK_BYTES) {
      const uint8_t *ql = block, *qh = block + 128;
      const int8_t *scale = reinterpret_cast<const int8_t *>(block + 192);
      uint16_t d_half;
      std::memcpy(&d_half, block + 208, 2);
      const float d = half_to_float(d_half);
      uint16_t *y = out + at;
      for (int half = 0; half < 2; ++half, y += 128, ql += 64, qh += 32, scale += 8)
        for (int l = 0; l < 32; ++l) {
          const int is = l / 16;
          const int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
          const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
          const int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
          const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
          y[l] = q4kc::float_to_bf16(d * scale[is] * q1);
          y[l + 32] = q4kc::float_to_bf16(d * scale[is + 2] * q2);
          y[l + 64] = q4kc::float_to_bf16(d * scale[is + 4] * q3);
          y[l + 96] = q4kc::float_to_bf16(d * scale[is + 6] * q4);
        }
    }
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

  /// The linear layers' recurrent state back to zeros: an empty context. K/V
  /// rows past the context are never read unmasked, so they stay.
  void clear_caches() {
    for (int layer = 0; layer < LAYERS; ++layer)
      if (!qwen3_5vl_spec::is_full(layer)) {
        std::memset(caches[layer].ptr("conv_state"), 0, caches[layer].total());
        caches[layer].sync_to_device();
      }
  }

private:
  static float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16, exponent = (h >> 10) & 0x1F, mantissa = h & 0x3FF;
    uint32_t bits;
    if (exponent == 0x1F)
      bits = sign | 0x7F800000 | (mantissa << 13);
    else if (exponent)
      bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
    else if (mantissa) { // subnormal half: normalize
      int shift = 0;
      uint32_t m = mantissa;
      while (!(m & 0x400)) {
        m <<= 1;
        ++shift;
      }
      bits = sign | ((uint32_t)(113 - shift) << 23) | ((m & 0x3FF) << 13);
    } else
      bits = sign;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  }
};
