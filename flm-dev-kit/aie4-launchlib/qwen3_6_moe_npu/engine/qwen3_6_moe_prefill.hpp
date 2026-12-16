//===- qwen3_6_moe_prefill.hpp - prefill: prompt chunks of L tokens -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// forward() cuts a prompt into chunks of the built sizes, largest first, and
// decodes what is left below the smallest one token by token.
//
// A chunk is exactly L tokens at cache row pos (pos is on the device, the pos
// block; L is built into the sequences, so each chunk size has its own: conv
// and gdn state and K/V must not see padding rows). build() declares per chunk
// size one runlist a layer, every op on the whole array (MX = the MX33 edge, 33 B for 32 values):
//   linear:    norm_in (bf16 and MX), a|b (mm N=64, bf16 x), qkv and z (dqmm_mxint8, MX in and out), conv1d_mxint8,
//              gdn_prefill_mxint8 (o MX), rms_gated_mxint8 (y MX), out (dqmm_mxint8, MX out)
//   attention: norm_in (MX), qkv (dqmm_mxint8, MX x, MX33 y: the q/k/v source and the gate), qk_norm_rope_mxint8 (q MX,
//              K/V MXINT8 into the cache), attn_prefill_mxint8 (o MX), out (dqmm_mxint8, MX out)
//   both:      norm_post (rms_post_mxint8: MX33 r, MX33 y, bf16 h), the shared expert weight sw of each row (mm_dot / mvm_dot), router
//              (dqmm_mxint8, MX x, bf16 y: moe_route reads bf16 logits), moe_route, the shared expert
//              (dqmm_mxint8 gate|up GLU, down; MX)
// (the shared expert in a runlist of its own: it runs while the host plans the
// routed experts), then the batched MoE (run_moe), all on the NPU but the plan: the host groups
// the (token, slot) pairs by expert into jobs of 64 rows (32 when the rest fits),
// cuts them into rounds of at most kPoolRows rows (the token pool) and writes
// each round's tables; per round one dynamic list runs moe_gather_mxint8 (the jobs' MX x
// rows from post_attn_norm into the pool), the dqmm_mxint8 gate|up and down jobs (y over x, MX),
// and moe_combine_mxint8 (the round's weighted sum into an fp32 row a token; the first
// round starts from the shared expert's term with sw from the device, the last writes moe_out bf16).
// After the last layer the final norm of row L - 1 and lm_head.
//
// The attention is attn_prefill_row (64 q rows a core): one app a chunk length
// serves every pos. The key count is a run-time value: forward_chunk() writes
// the header block "attn_hdr" (pos, the key blocks, the BD lengths) before
// the chunk's runlists. The op keeps the V^T of the keys in "attn_scratch"
// (the size of a V cache; the engine never reads it).
//
// A projection is one call dqmm_mxint8::linear_metadata(K, L, N, glu, x, w, y) on the
// Q4_K weights as they are. The op picks its program (a stream-fed one from the length where it
// is faster, else the L1-fed ones); the engine names no program and no limit.
// The gate|up (GLU) is the same call with glu = true. No call needs bf16 weights.
//
// The activations (made in build(): the scratch follows the model's K/V rows)
// hold MAX_CHUNK rows of everything; input_norm is [x rows | h rows] (h from row L on; linear layers only); input_norm_mx and
// post_attn_norm are [y MX rows | h rows] (post_attn_norm's h is the residual of the next layer). dqmm and dqmm_mxint8
// pad L to their L block or group (rows past L are read and written), gdn_prefill_mxint8 to 32, moe_route to 32.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "qwen3_6_moe_decode.hpp"
#include "qwen3_6_moe_model.hpp"
#include "qwen3_6_moe_vision.hpp"


#include <algorithm>
#include <array>
#include <bit>
#include <format>
#include <map>
#include <string_view>
#include <tuple>

// The packages are built from config/<op>.toml. Their numbers must be the model's.
static_assert(eng_ops::attn_prefill::HEAD_DIM == qwen3_5_spec::head_dim &&
                  eng_ops::attn_prefill::Q_HEADS == qwen3_5_spec::num_attention_heads &&
                  eng_ops::attn_prefill::KV_HEADS == qwen3_5_spec::num_key_value_heads,
              "config/attn_prefill_mxint8.toml: a head number is not the model's");
static_assert(eng_ops::conv1d::D == qwen3_5_spec::linear_qkv_dim && eng_ops::conv1d::TAPS == qwen3_5_spec::linear_conv_kernel_dim,
              "config/conv1d_mxint8.toml: D or TAPS is not the model's");
static_assert(eng_ops::conv1d::STATE_ROWS == qwen3_5_spec::linear_conv_state, "config/conv1d_mxint8.toml: STATE_ROWS is not the model's");
static_assert(2 * qwen3_5_spec::linear_num_value_heads <= 64, "ab_mm panel has 64 columns");
static_assert(eng_ops::gdn_prefill::D == qwen3_5_spec::hidden_size &&
                  eng_ops::gdn_prefill::V_HEADS == qwen3_5_spec::linear_num_value_heads &&
                  eng_ops::gdn_prefill::QK_HEADS == qwen3_5_spec::linear_num_key_heads &&
                  eng_ops::gdn_prefill::DK == qwen3_5_spec::linear_key_head_dim &&
                  eng_ops::gdn_prefill::DV == qwen3_5_spec::linear_value_head_dim,
              "config/gdn_prefill_mxint8.toml: a number is not the model's");
static_assert(eng_ops::moe_gather::D == qwen3_5_spec::hidden_size, "config/moe_gather_mxint8.toml: D is not the model's");
static_assert(eng_ops::moe_combine::D == qwen3_5_spec::hidden_size &&
                  eng_ops::moe_combine::TOPK == qwen3_5_spec::num_experts_per_tok,
              "config/moe_combine_mxint8.toml: D or TOPK is not the model's");
// moe_combine's fp32 sums live in activations "q" (free from the attention's end to the next layer)
static_assert((size_t)DQ * 2 >= (size_t)D * 4, "activations q holds a fp32 row a token");
static_assert(eng_ops::moe_route::EXPERTS == qwen3_5_spec::num_experts &&
                  eng_ops::moe_route::TOP_K == qwen3_5_spec::num_experts_per_tok,
              "config/moe_route.toml: EXPERTS or TOP_K is not the model's");
static_assert(eng_ops::qk_norm_rope::HEAD_DIM == qwen3_5_spec::head_dim &&
                  eng_ops::qk_norm_rope::Q_HEADS == qwen3_5_spec::num_attention_heads &&
                  eng_ops::qk_norm_rope::KV_HEADS == qwen3_5_spec::num_key_value_heads &&
                  eng_ops::qk_norm_rope::ROPE_DIM == qwen3_5_spec::rope_dim,
              "config/qk_norm_rope_mxint8.toml: a head number is not the model's");
static_assert(eng_ops::rms_bf16::D == qwen3_5_spec::hidden_size, "config/rms_add.toml: D is not the model's");
static_assert(eng_ops::rms_norm::D == qwen3_5_spec::hidden_size, "config/rms_add_mxint8.toml: D is not the model's");
static_assert(eng_ops::mm_dot::K == qwen3_5_spec::hidden_size && eng_ops::mm_dot::N == 1 &&
                  eng_ops::mvm_dot::K == qwen3_5_spec::hidden_size && eng_ops::mvm_dot::N == 1,
              "mm_dot / mvm_dot config: K is not the model's hidden size or N is not 1");
static_assert(eng_ops::rms_gated::HEAD == qwen3_5_spec::linear_value_head_dim &&
                  eng_ops::rms_gated::HEADS == qwen3_5_spec::linear_num_value_heads,
              "config/rms_gated_mxint8.toml: HEAD or HEADS is not the model's");
#ifndef QWEN_Q8_PREFILL
#define QWEN_Q8_PREFILL 0
#endif
#define QWEN_QUANT_PREFILL (QWEN_MX_PREFILL || QWEN_Q8_PREFILL)

// Quantized prefill edge byte stride: Q8_1 (288 B / 256 vals), MX33 (33 B / 32 vals), or bf16 (2 B / val)
constexpr size_t edge_bytes(size_t elems) {
  return eng_cfg::kQ8Prefill ? elems / 256 * 288 : (eng_cfg::kMxPrefill ? elems / 32 * 33 : elems * 2);
}
constexpr bool kQuantPrefill = eng_cfg::kMxPrefill || eng_cfg::kQ8Prefill;
constexpr size_t X33_ROW = edge_bytes(D), H33_ROW = edge_bytes(MOE_I);
constexpr size_t POOL_XY_ROW = kQuantPrefill ? X33_ROW : ROW_BYTES;
constexpr size_t POOL_H_ROW = kQuantPrefill ? H33_ROW : (size_t)MOE_I * 2;


// config/moe_route.toml ROUTER_X: the router reads the MX33 post norm (dqmm_mxint8) or a bf16 post norm (dqmm).
// router_lb has the same Q4_K chunk bytes for both ops.
constexpr bool kRouterBf16 = std::string_view(eng_ops::moe_route::ROUTER_X) == "bf16";

/// A soft-register pass through prefilling.forward() (qwen3_6_moe_registers.h); FLM's own calls pass none.
struct reg_pass {
  const uint16_t *table = nullptr; // ids [base, base + count) take row id - base [D] of it
  int base = 0, count = 0;
  const uint16_t *rows = nullptr;  // else, when set: token t takes row t [D] (every token of the call)
  int capture = 0;                 // the last `capture` tokens' h' into hidden [capture][D]
  uint16_t *hidden = nullptr;
  bool skip_final = false;         // chunks run no final norm / lm_head (forward() may return nullptr)
  int path = 0;                    // 0 the fastest schedule, 1 chunks only (count >= kConvRows), 2 decode only
};

class qwen3_6_moe_prefilling {
public:
  /// `chunk_sizes`: the chunk sizes to build (each a set of sequences in the
  /// ELF); a prompt's tail below the smallest runs on `decoding`.
  qwen3_6_moe_prefilling(qwen3_6_moe_model &model, qwen3_6_moe_decoding &decoding, std::vector<int> chunk_sizes)
      : model(model), decoding(decoding), chunk_sizes(std::move(chunk_sizes)) {
    std::sort(this->chunk_sizes.rbegin(), this->chunk_sizes.rend());
    // every buffer holds MAX_CHUNK rows (a larger chunk overran them: SIGBUS in run_moe); forward() splits a prompt
    for (int length : this->chunk_sizes)
      if (length < 1 || length > MAX_CHUNK)
        throw std::invalid_argument(std::format("prefill: chunk size {} not in 1 .. {}", length, MAX_CHUNK));
    // the token pool: a round's rows (x in, y over it) and a scratch set; h; each round's tables
    pool.reserve("xy", (size_t)(kPoolRows + eng_ops::moe_gather::SET_ROWS) * POOL_XY_ROW);
    pool.reserve("h", (size_t)kPoolRows * POOL_H_ROW);
    pool.reserve("gather_tab", kMaxRounds * kGatherTabBytes);
    pool.reserve("combine_tab", kMaxRounds * kCombineTabBytes);
    pool.allocate(model.device);
    for (int r = 0; r < kMaxRounds; ++r) {
      gather_tab_bos[r] = xrt::bo(pool.bo(), kGatherTabBytes, pool.offset("gather_tab") + (size_t)r * kGatherTabBytes);
      combine_tab_bos[r] =
          xrt::bo(pool.bo(), kCombineTabBytes, pool.offset("combine_tab") + (size_t)r * kCombineTabBytes);
    }
    pairs_buf.resize(kMaxPairs);
    pair_round_buf.resize(kMaxPairs);
    pair_row_buf.resize(kMaxPairs);
    for (int setup = 0; setup < kJobSetups; ++setup)
      jobs_buf[setup].resize(kMaxJobs);
    host_gtab.resize((size_t)eng_ops::moe_gather::COLS * eng_ops::moe_gather::TAB_COL_WORDS);
  }

  /// the token pool's rows: one moe_gather call (COLS x SETS sets of 8 rows); a chunk's jobs go through it in rounds
  static constexpr int kPoolRows = eng_ops::moe_gather::COLS * eng_ops::moe_gather::SETS * eng_ops::moe_gather::SET_ROWS;
  /// job setups: 32-, 64-, and (BF16/MX33) 128-row jobs; MX33 uses 128 for left >= 65, BF16 for left >= 97
  static constexpr int kJobSetups = eng_cfg::kQ8Prefill ? 2 : 3;
  static constexpr int kJobRows[3] = {32, 64, 128};
  static constexpr int kJobMaxRows = kJobRows[kJobSetups - 1];
  static constexpr int kJob128Min = eng_cfg::kMxPrefill ? 65 : 97;
  /// the most rounds of a chunk: its pairs and each expert's padding (< 64 rows), a round filled to kPoolRows - kJobMaxRows + 1
  static constexpr int kMaxRounds =
      (MAX_CHUNK * TOPK + EXPERTS * 63 + kPoolRows - kJobMaxRows) / (kPoolRows - kJobMaxRows + 1);
  /// a round's moe_gather table and moe_combine table, 4 KiB aligned (a sub-BO each)
  static constexpr size_t kGatherTabBytes =
      ((size_t)eng_ops::moe_gather::COLS * eng_ops::moe_gather::TAB_COL_WORDS * 4 + 4095) / 4096 * 4096;
  static constexpr size_t kCombineTabBytes =
      ((size_t)(MAX_CHUNK + eng_ops::moe_combine::COLS) * eng_ops::moe_combine::TAB_WORDS * 4 + 4095) / 4096 * 4096;
  /// the rows of the conv state (conv1d's STATE_ROWS): a padded chunk has at least these valid rows (forward_chunk())
  static constexpr int kConvRows = qwen3_5_spec::linear_conv_state;
  /// a chunk's ms by its size, 40 layers (synth on the model's first 4 layers x 10, warm: 512 .. 2048 2026-11-19,
  /// the others 2026-11-18), and a decoded token's: forward()'s schedule
  struct ChunkMs {
    int size;
    double ms;
  };
  static constexpr ChunkMs kChunkMs[] = {{8, 120}, {16, 145}, {32, 180}, {128, 345}, {512, 555}, {1024, 815}, {2048, 1275}};
  static constexpr double kDecodeMs = 19;
  static constexpr int kJobsPerCall[] = {64, 32, 16, 8, 4, 2, 1}; // the job apps' job counts, largest first
  static constexpr int kJobCallSizes = sizeof(kJobsPerCall) / sizeof(kJobsPerCall[0]);

  /// Every chunk size's runlists and the expert jobs' dynamic apps, on the
  /// model's (new) npu manager before its build().
  void build() {
    layer_runlists.clear();
    shared_runlists.clear();
    final_runlists.clear();
    expert_weights.clear();
    // the activations, new with each build(): the attention's scratch has the size of the model's K/V rows (resize())
    activations = arena();
    // rows of a part: MAX_CHUNK, or more where a projection reads x or writes y past L (dqmm and dqmm_mxint8 round L up)
    size_t rows = MAX_CHUNK;
    for (int length : chunk_sizes) {
      for (const auto &[k, n, glu] : {std::tuple{D, LIN_QKV, false}, {D, LIN_O, false}, {D, ATT_QKV, false}, {DQ, D, false}, {LIN_O, D, false},
                                      {D, 2 * MOE_I, true}, {MOE_I, D, false}, {D, MOE_ROUTER_ROWS, false}})
        rows = std::max<size_t>(rows, eng_ops::dqmm_proj::linear_rows(k, length, n, glu));
#if QWEN_QUANT_PREFILL && !QWEN_ROUTER_BF16
      rows = std::max<size_t>(rows, eng_ops::dqmm_proj::linear_rows(D, length, MOE_ROUTER_ROWS, false, true));
#endif
#if QWEN_QUANT_PREFILL && QWEN_ROUTER_BF16
      rows = std::max<size_t>(rows, eng_ops::dqmm_router::linear_rows(D, length, MOE_ROUTER_ROWS));
#endif
    }
#if QWEN_QUANT_PREFILL
      activations.reserve("input_norm", rows * ROW_BYTES);
      activations.reserve("input_norm_mx", rows * X33_ROW);
      activations.reserve("input_h", rows * ROW_BYTES);
      activations.reserve("post_norm_y", rows * X33_ROW);
      activations.reserve("post_attn_norm", 2 * rows * ROW_BYTES);
#if QWEN_ROUTER_BF16
      activations.reserve("router_x", rows * ROW_BYTES);
#endif
      activations.reserve("shared_sw", rows * 4);
      activations.reserve("attn_out_mx", rows * X33_ROW);
      activations.reserve("moe_out", rows * ROW_BYTES);
      activations.reserve("qkv", rows * edge_bytes(std::max(ATT_QKV, LIN_QKV)));
      activations.reserve("z", rows * LIN_O * 2);
      activations.reserve("conv", rows * (size_t)eng_ops::conv1d::Y_ROW_BYTES);
#else
      activations.reserve("input_norm", 2 * rows * ROW_BYTES);
      activations.reserve("post_attn_norm", 2 * rows * ROW_BYTES);
      activations.reserve("attn_out", rows * ROW_BYTES);
      activations.reserve("moe_out", rows * ROW_BYTES);
      activations.reserve("qkv", rows * ATT_QKV * 2);
      activations.reserve("z", rows * LIN_O * 2);
      activations.reserve("conv", rows * LIN_QKV * 2);
#endif
    activations.reserve("ab_y", rows * 64 * 2);
    activations.reserve("o", rows * LIN_O * 2);
    activations.reserve("y", rows * LIN_O * 2);
    activations.reserve("q", rows * DQ * 2);
    activations.reserve("gated_attn", rows * DQ * 2);
    activations.reserve("logits", rows * MOE_ROUTER_ROWS * 2);
    activations.reserve("top", (rows + 256) * 16 * 4);
    activations.reserve("shared_h", rows * MOE_I * 2);
    activations.reserve("shared_y", rows * ROW_BYTES);
#if !QWEN_QUANT_PREFILL
    activations.reserve("shared_sw", rows * 4);
#endif
    activations.reserve("final", 2 * ROW_BYTES);
    activations.reserve("final_logits", (size_t)VOCAB * 2);
    activations.reserve("attn_hdr", (size_t)eng_ops::attn_prefill::HDR_WORDS * 4);
    activations.reserve("attn_scratch", eng_ops::attn_prefill::scratch_elems(model.kv_rows / eng_ops::attn_prefill::BLK) * 2);
    activations.allocate(model.device);
    for (int length : chunk_sizes)
      add_chunk(length);
    // the expert jobs: gate|up (GLU) and down, 64- and 32-row jobs (the two-pass dequant programs),
    // kJobsPerCall jobs a call; buffers x, y, then each job's expert
    const Bind x{0, 0}, y{1, 0};
    for (int stage = 0; stage < 2; ++stage)
      for (int setup = 0; setup < kJobSetups; ++setup)
        for (int index = 0; index < kJobCallSizes; ++index)
          // gate|up (K D, GLU) and down (K MOE_I); a setup is the rows of a job: 128, 64, or 32
          job_apps[stage][setup][index] = model.npu->create_dynamic_app(std::make_unique<eng_ops::dqmm_proj::jobs_metadata>(
              stage ? MOE_I : D, !stage, kJobRows[setup], kJobsPerCall[index], stage ? D : 2 * MOE_I, x,
              Bind{2, stage ? EXPERT_DOWN_AT : 0}, y));
    // the gather: buffers activations (x), a round's gather table, the pool
    const size_t xy = pool.offset("xy"), scratch = xy + (size_t)kPoolRows * POOL_XY_ROW;
    gather_app = model.npu->create_dynamic_app(
        std::make_unique<eng_ops::moe_gather::metadata>(
            Bind{0, activations.offset(kQuantPrefill ? "post_norm_y" : "post_attn_norm")}, Bind{1, 0}, Bind{2, xy}));
    // per chunk size the combine of each mode (first round: kShared with sw from shared_sw, last: kBf16): buffers the
    // pool (y, the scratch row), activations (shared_y, shared_sw, the fp32 sums in q, moe_out), a round's combine table
    combine_apps.clear();
    for (int length : chunk_sizes)
      for (int mode = 0; mode < 4; ++mode)
        combine_apps[length][mode] = model.npu->create_dynamic_app(std::make_unique<eng_ops::moe_combine::metadata>(
            length, mode | (mode & eng_ops::moe_combine::kShared ? eng_ops::moe_combine::kSwDev : 0), Bind{0, xy},
            Bind{1, activations.offset(mode & eng_ops::moe_combine::kShared ? "shared_y" : "q")}, Bind{2, 0},
            Bind{1, activations.offset(mode & eng_ops::moe_combine::kBf16 ? "moe_out" : "q")}, Bind{0, scratch},
            Bind{1, activations.offset("shared_sw")}));
  }

  /// A prompt `ids` [count] at cache rows position .. position + count - 1;
  /// returns the last token's logits [VOCAB] bf16. Text tokens take rope row
  /// cache row + rope_offset. `images`, in order, give the image tokens
  /// (ids == image_token_id) their embeddings and (t, h, w) M-RoPE positions as
  /// HF's get_rope_index: the text after an image goes on at its start +
  /// max(merged rows, columns), so rope_offset comes back changed. `pass`: a
  /// soft-register pass (rows, h' capture, no final; nullptr for FLM's calls).
  const uint16_t *forward(const int *ids, int count, int position, int &rope_offset,
                          const std::vector<qwen3_6_moe_vision::image> &images = {}, const reg_pass *pass = nullptr) {
    std::vector<const uint16_t *> embedding_rows(count);
    std::vector<int32_t> mrope; // [count][3]: every token's (t, h, w), with images only
    int text_position = position + rope_offset;
#if QWEN_Q4K_EMBEDDING
    std::vector<uint16_t> q4k_text_emb((size_t)count * D);
    auto text_emb_of = [&](int token) -> const uint16_t * {
      uint16_t *dst = q4k_text_emb.data() + (size_t)token * D;
      model.embed(ids[token], dst);
      return dst;
    };
#else
    auto text_emb_of = [&](int token) -> const uint16_t * {
      return model.embedding.data() + (size_t)ids[token] * D;
    };
#endif
    if (images.empty()) {
      for (int token = 0; token < count; ++token)
        embedding_rows[token] = text_emb_of(token);
    } else {
      mrope.resize((size_t)count * 3);
      size_t image = 0, seen = 0;
      int image_start = 0;
      for (int token = 0; token < count; ++token) {
        if (ids[token] == qwen3_5_spec::image_token_id && image < images.size()) {
          if (seen == 0)
            image_start = text_position;
          embedding_rows[token] = images[image].embeddings.data() + seen * D;
          for (int axis = 0; axis < 3; ++axis)
            mrope[token * 3 + axis] = image_start + images[image].positions[seen * 3 + axis];
          if (++seen == (size_t)images[image].tokens) {
            text_position = image_start + std::max(images[image].grid_h, images[image].grid_w) / 2;
            seen = 0;
            ++image;
          }
        } else {
          embedding_rows[token] = text_emb_of(token);
          mrope[token * 3] = mrope[token * 3 + 1] = mrope[token * 3 + 2] = text_position++;
        }
      }
      size_t image_tokens = 0;
      for (const qwen3_6_moe_vision::image &each : images)
        image_tokens += each.tokens;
      if (image < images.size() || (size_t)std::count(ids, ids + count, qwen3_5_spec::image_token_id) != image_tokens)
        throw std::runtime_error(std::format("image tokens in the prompt ({}) do not match the images' ({})",
                                             std::count(ids, ids + count, qwen3_5_spec::image_token_id), image_tokens));
    }
    if (pass) { // soft registers: the pass's rows in place of their embeddings
      for (int token = 0; token < count; ++token) {
        if (pass->rows)
          embedding_rows[token] = pass->rows + (size_t)token * D;
        else if (ids[token] >= pass->base && ids[token] < pass->base + pass->count)
          embedding_rows[token] = pass->table + (size_t)(ids[token] - pass->base) * D;
      }
    }
    if (!mrope.empty()) // the rows of a padded last chunk: the positions go on
      for (int row = count; row < count + MAX_CHUNK; ++row)
        for (int axis = 0; axis < 3; ++axis)
          mrope.push_back(mrope[(size_t)(count - 1) * 3 + axis] + row - count + 1);
    // The schedule: from the front, each step a chunk of a built size, a decoded token, or a padded last chunk (the
    // rest, at least kConvRows tokens, in a larger chunk: the ops take its valid rows, forward_chunk()). A chunk costs
    // about the same for any rows it has (each expert's weights once, the runlists): the least time by kChunkMs.
    // step[rest]: the step with rest tokens to go (0: a decoded token, else the chunk size); ms[rest]: the time from there
    std::vector<double> ms(count + 1, 0);
    std::vector<int> step(count + 1, 0);
    // a pass's path: chunks only (a decoded token priced out), or decode only (no chunk tried)
    const bool chunks_only = pass && pass->path == 1 && count >= kConvRows, decode_only = pass && pass->path == 2;
    for (int rest = 1; rest <= count; ++rest) {
      ms[rest] = (chunks_only ? 1e9 : kDecodeMs) + ms[rest - 1];
      if (decode_only)
        continue;
      for (int size : chunk_sizes) { // largest first: a tie keeps the larger chunk
        const ChunkMs &last = kChunkMs[std::size(kChunkMs) - 1];
        double chunk_ms = last.ms * size / last.size; // past the table: linear in the rows
        for (size_t at = 1; at < std::size(kChunkMs); ++at)
          if (size <= kChunkMs[at].size) {
            const ChunkMs &low = kChunkMs[at - 1], &high = kChunkMs[at];
            chunk_ms = size <= low.size ? low.ms : low.ms + (high.ms - low.ms) * (size - low.size) / (high.size - low.size);
            break;
          }
        const int at_row = position + count - rest;
        const bool fits = size <= rest || (rest >= kConvRows && eng_ops::attn_prefill::key_blocks(at_row, size) *
                                                                        eng_ops::attn_prefill::BLK <= model.kv_rows);
        const double total = chunk_ms + (size <= rest ? ms[rest - size] : 0);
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
      // plain text: one offset; else the rope rows of the chunk's own positions
      int chunk_rope_offset = rope_offset;
      if (!mrope.empty()) {
        bool plain = true;
        for (int token = done; token < done + valid; ++token)
          for (int axis = 0; axis < 3; ++axis)
            plain &= mrope[token * 3 + axis] == mrope[done * 3] + token - done;
        if (plain) {
          chunk_rope_offset = mrope[done * 3] - (position + done);
        } else {
          model.set_rope_rows(mrope.data() + done * 3, length);
          chunk_rope_offset = model.kv_rows - (position + done);
        }
      }
      if (step[count - done]) {
        const bool final = !(pass && pass->skip_final);
        forward_chunk(ids + done, length, position + done, chunk_rope_offset, embedding_rows.data() + done, valid, final);
        logits = final ? activations.ptr<uint16_t>("final_logits") : nullptr;
      } else {
        logits = decoding.forward(ids[done], position + done, chunk_rope_offset, embedding_rows[done],
                                  !(pass && pass->skip_final));
      }
      // the pass's captured rows in this step: h' = bf16(h + moe_out) after the last layer, as the final norm
      // makes it (rms_add / the mvm norm: fp32 add, round to nearest even); a decoded token's in decode's activations
      for (int token = std::max(done, count - (pass ? pass->capture : 0)); pass && token < done + valid; ++token) {
        uint16_t *out = pass->hidden + (size_t)(token - (count - pass->capture)) * D;
        const bool decoded = !step[count - done];
        arena &step_activations = decoded ? decoding.activations : activations;
        const size_t row = (size_t)(token - done), h_at = (decoded ? 1 : length + row) * ROW_BYTES;
        step_activations.sync_from_device("post_attn_norm", ROW_BYTES, h_at);
        step_activations.sync_from_device("moe_out", ROW_BYTES, row * ROW_BYTES);
        const uint16_t *h = step_activations.ptr<uint16_t>("post_attn_norm") + h_at / 2;
        const uint16_t *moe_out = step_activations.ptr<uint16_t>("moe_out") + row * D;
        for (int i = 0; i < D; ++i)
          out[i] = q4kc::float_to_bf16(q4kc::bf16_to_float(h[i]) + q4kc::bf16_to_float(moe_out[i]));
      }
      done += valid;
    }
    if (!images.empty())
      rope_offset = text_position - (position + count);
    return logits;
  }

  /// Tokens `ids` [valid] at cache rows position .. position + valid - 1 in
  /// one chunk of a built size `length` (valid 0: length); the last token's
  /// logits are in "final_logits". The rows from valid on are padding (the
  /// last token again): gdn_prefill takes the valid rows (word ABW_VALID of
  /// ab_w), the host sets the conv state, the MoE runs on the valid rows; their
  /// K/V rows are written past the context (overwritten by the next tokens).
  /// `embedding_rows`: each token's embedding, when not the table's (image
  /// tokens). `final` false: no final norm and lm_head (a soft-register pass).
  /// Returns the chunk's ms.
  double forward_chunk(const int *ids, int length, int position, int rope_offset = 0,
                       const uint16_t *const *embedding_rows = nullptr, int valid = 0, bool final = true) {
    if (!valid)
      valid = length;
    if (!final_runlists.count(length) || valid < 1 || valid > length || (valid < length && valid < kConvRows))
      throw std::invalid_argument(std::format("prefill: no chunk size {}, or {} valid rows", length, valid));
    const auto start = std::chrono::steady_clock::now();
    uint16_t *residual = activations.ptr<uint16_t>("post_attn_norm") + (size_t)length * D;
    uint8_t *moe_zero = activations.ptr("moe_out");
    for (int token = 0; token < length; ++token) {
      const int from = std::min(token, valid - 1);
      if (embedding_rows)
        std::memcpy(residual + (size_t)token * D, embedding_rows[from], ROW_BYTES);
      else
        model.embed(ids[from], residual + (size_t)token * D);
      std::memset(moe_zero + (size_t)token * ROW_BYTES, 0, ROW_BYTES);
    }
    activations.sync_to_device("post_attn_norm", (size_t)length * ROW_BYTES, (size_t)length * ROW_BYTES);
    activations.sync_to_device("moe_out", (size_t)length * ROW_BYTES);
    model.set_position(position, rope_offset);
    // attn_prefill_mx's header block: this chunk's pos and key blocks (whole groups of 256 cache rows)
    const int blocks = eng_ops::attn_prefill::key_blocks(position, length);
    if (blocks * eng_ops::attn_prefill::BLK > model.kv_rows)
      throw std::invalid_argument(std::format("prefill: a chunk of {} at {} is past the {} K/V rows", length, position,
                                              model.kv_rows));
    eng_ops::attn_prefill::pack_header(activations.ptr<int32_t>("attn_hdr"), position, length, blocks);
    activations.sync_to_device("attn_hdr", (size_t)eng_ops::attn_prefill::HDR_WORDS * 4);
    // gdn_prefill's valid rows (0: all), in each linear layer's ab_w
    for (int layer = 0; layer < model.layers; ++layer)
      if (!is_attn_layer(layer)) {
        int32_t &word = model.layer_weights[layer].ptr<int32_t>("ab_w")[eng_ops::gdn_prefill::ABW_VALID];
        if (word != (valid < length ? valid : 0)) {
          word = valid < length ? valid : 0;
          model.layer_weights[layer].sync_to_device("ab_w", 4, (size_t)eng_ops::gdn_prefill::ABW_VALID * 4);
        }
      }
    const std::vector<npu_utils::npu_runlist *> &runlists = layer_runlists.at(length);
    layer_ms.assign(model.layers, 0);
    for (int layer = 0; layer < model.layers; ++layer) {
      npu_ms += layer_ms[layer] = runlists[layer]->run_ms();
      run_moe(layer, valid, length, *shared_runlists.at(length)[layer]);
      if (valid < length && !is_attn_layer(layer)) { // the conv state: the last kConvRows valid rows of conv1d's x
#if QWEN_Q8_PREFILL
          const size_t row_b = edge_bytes(LIN_QKV);
          const size_t at = (size_t)(valid - kConvRows) * row_b, blks = (size_t)kConvRows * LIN_QKV / 256;
          activations.sync_from_device("qkv", blks * 288, at);
          const uint8_t *blk = activations.ptr<uint8_t>("qkv") + at;
          uint16_t *state = model.caches[layer].ptr<uint16_t>("conv");
          for (size_t b = 0; b < blks; ++b, blk += 288) {
            uint16_t d[8];
            std::memcpy(d, blk + 256, 16);
            for (int s = 0; s < 8; ++s) {
              const float df = q4kc::bf16_to_float(d[s]);
              for (int i = 0; i < 32; ++i)
                state[b * 256 + s * 32 + i] = q4kc::float_to_bf16((float)(int8_t)blk[s * 32 + i] * df);
            }
          }
          model.caches[layer].sync_to_device("conv", (size_t)kConvRows * LIN_QKV * 2);
#elif QWEN_MX_PREFILL
          const size_t at = (size_t)(valid - kConvRows) * (LIN_QKV / 32 * 33), units = (size_t)kConvRows * LIN_QKV / 32;
          activations.sync_from_device("qkv", units * 33, at);
          const uint8_t *unit = activations.ptr<uint8_t>("qkv") + at;
          uint16_t *state = model.caches[layer].ptr<uint16_t>("conv");
          for (size_t u = 0; u < units; ++u, unit += 33)
            for (int i = 0; i < 32; ++i)
              state[u * 32 + i] = unit[0] == 0xFF ? 0x7FC0
                                                  : q4kc::float_to_bf16(std::ldexp((float)(int8_t)unit[1 + i], (int)unit[0] - 133));
          model.caches[layer].sync_to_device("conv", (size_t)kConvRows * LIN_QKV * 2);
#else
          const size_t at = (size_t)(valid - kConvRows) * LIN_QKV, bytes = (size_t)kConvRows * LIN_QKV * 2;
          activations.sync_from_device("qkv", bytes, at * 2);
          std::memcpy(model.caches[layer].ptr("conv"), activations.ptr<uint16_t>("qkv") + at, bytes);
          model.caches[layer].sync_to_device("conv", bytes);
#endif
      }
    }
    if (!final)
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (valid < length) { // the final norm reads row length - 1: the last valid row's h and moe_out
      uint16_t *h = activations.ptr<uint16_t>("post_attn_norm") + (size_t)length * D;
      uint16_t *moe_out = activations.ptr<uint16_t>("moe_out");
      activations.sync_from_device("post_attn_norm", ROW_BYTES, (size_t)(length + valid - 1) * ROW_BYTES);
      activations.sync_from_device("moe_out", ROW_BYTES, (size_t)(valid - 1) * ROW_BYTES);
      std::memcpy(h + (size_t)(length - 1) * D, h + (size_t)(valid - 1) * D, ROW_BYTES);
      std::memcpy(moe_out + (size_t)(length - 1) * D, moe_out + (size_t)(valid - 1) * D, ROW_BYTES);
      activations.sync_to_device("post_attn_norm", ROW_BYTES, (size_t)(2 * length - 1) * ROW_BYTES);
      activations.sync_to_device("moe_out", ROW_BYTES, (size_t)(length - 1) * ROW_BYTES);
    }
    npu_ms += final_runlists[length]->run_ms();
    activations.sync_from_device("final_logits", (size_t)VOCAB * 2);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  }

  qwen3_6_moe_model &model;
  qwen3_6_moe_decoding &decoding;
  std::vector<int> chunk_sizes; // largest first
  arena activations, pool;
  std::map<int, std::vector<npu_utils::npu_runlist *>> layer_runlists; // [length][layer]: up to moe_route
  std::map<int, std::vector<npu_utils::npu_runlist *>> shared_runlists; // [length][layer]: the shared expert
  std::map<int, npu_utils::npu_runlist *> final_runlists;              // [length]
  double npu_ms = 0, moe_host_ms = 0, moe_jobs_ms = 0;    // summed over forward_chunk()s
  std::vector<double> layer_ms;                           // [layer]: the last forward_chunk()'s layer runlists

private:
  static constexpr int kMaxPairs = MAX_CHUNK * TOPK;
  static constexpr int kMaxJobs = kMaxPairs / 32 + EXPERTS;
  static constexpr int kPoolBlocks = kPoolRows / 32;
  static constexpr int kCallBlockSlots = 9;
  static_assert(kMaxRounds <= 255 && kPoolRows <= 65535);
  static_assert(kJobsPerCall[0] * kJobMaxRows / 32 <= (1 << (kCallBlockSlots - 1)));
  struct job {
    int expert, first, real;
  };
  struct round {
    size_t first[kJobSetups] = {}, count[kJobSetups] = {};
    int rows = 0;
  };
  std::array<std::array<xrt::bo, kCallBlockSlots>, kPoolBlocks> xy_bos{}, h_bos{};
  std::array<xrt::bo, kMaxRounds> gather_tab_bos{}, combine_tab_bos{};
  std::vector<std::vector<xrt::bo>> expert_weights; // [layer][expert]
  std::vector<uint32_t> pairs_buf;
  std::vector<uint8_t> pair_round_buf;
  std::vector<uint16_t> pair_row_buf;
  std::vector<job> jobs_buf[kJobSetups];
  std::vector<int32_t> host_gtab;
  /// the expert jobs' dynamic apps: [stage: gate|up, down][setup: 32-, 64-, 128-row jobs][kJobsPerCall index]
  npu_utils::npu_app job_apps[2][kJobSetups][kJobCallSizes];
  npu_utils::npu_app gather_app;                                    // moe_gather: a round's x rows into the pool
  std::map<int, std::array<npu_utils::npu_app, 4>> combine_apps;   // [length][mode]: moe_combine of a round

  /// Every layer's runlist for chunks of `length` tokens, and the final one.
  void add_chunk(int length) {
    const size_t residual_at = (size_t)length * ROW_BYTES; // where the h rows start in [x | h]
    auto activation = [&](const char *part, size_t at = 0) { return activations.bind(kArgActivations, part, at); };
    // `rerun`: the op's program allows a call right after a call of the same program to run only its sequence
    auto create = [&](std::unique_ptr<npu_utils::npu_metadata> meta, bool rerun = false) {
      meta->rerun = rerun;
      return model.npu->create_app(std::move(meta));
    };
    const Bind position = model.params.bind(kArgParams, "pos"), rope = model.params.bind(kArgParams, "rope");
    std::vector<npu_utils::npu_app> layer_apps[2];
    for (int like : {kLinearLayer, kAttentionLayer}) {
      const bool attention = is_attn_layer(like);
      std::vector<npu_utils::npu_app> &apps = layer_apps[attention];
      const arena &weights = model.layer_weights[like], &tables = model.layer_tables[like], &cache = model.caches[like];
      const Bind qkv_weights = weights.bind(kArgWeights, "qkv"), out_weights = weights.bind(kArgWeights, "out");
#if QWEN_QUANT_PREFILL
        auto project_mx = [&](int k, bool glu, int N, Bind x, Bind w, Bind y, bool y_bf16 = false) {
          auto op = std::make_unique<eng_ops::dqmm_proj::linear_metadata>(k, length, N, glu, x, w, y, false, y_bf16);
          const bool rerun = op->rerun;
          apps.push_back(create(std::move(op), rerun));
        };
        const Bind input_norm = activation("input_norm");
        const Bind input_norm_mx = activation("input_norm_mx"), input_h = activation("input_h");
        const Bind post_norm_y = activation("post_norm_y"), post_h = activation("post_attn_norm", residual_at);
        apps.push_back(create(std::make_unique<eng_ops::rms_norm::metadata>(
                                  length, post_h, activation("moe_out"),
                                  tables.bind(kArgTables, "norm_in"), input_norm_mx, input_h),
                              true));
        if (attention) {
          const Bind k_cache = cache.bind(kArgCache, "k"), v_cache = cache.bind(kArgCache, "v");
          project_mx(D, false, ATT_QKV, input_norm_mx, qkv_weights, activation("qkv"));
          apps.push_back(create(std::make_unique<eng_ops::qk_norm_rope::metadata>(
                                    length, model.kv_rows, position, activation("qkv"), tables.bind(kArgTables, "qk_norm"),
                                    rope, activation("q"), k_cache, v_cache),
                                true));
          static_assert(qwen3_5_spec::attn_gate_at % 256 == 0, "the gate starts at a quantized block");
          const Bind gate = activation("qkv", edge_bytes(qwen3_5_spec::attn_gate_at));
          apps.push_back(create(std::make_unique<eng_ops::attn_prefill::metadata>(
                                    length, model.kv_rows, ATT_QKV, activation("attn_hdr"), activation("q"), gate, k_cache,
                                    v_cache, activation("attn_scratch"), activation("gated_attn")),
                                true));
          project_mx(DQ, false, D, activation("gated_attn"), out_weights, activation("attn_out_mx"));
        } else {
          const Bind conv_state = cache.bind(kArgCache, "conv");
          apps.push_back(create(std::make_unique<eng_ops::rms_bf16::metadata>(
                                    length, post_h, activation("moe_out"),
                                    tables.bind(kArgTables, "norm_in"), input_norm, input_h),
                                true));
          auto ab_op = std::make_unique<eng_ops::mm::metadata>(
              D, length, 64, eng_ops::mm::Act::none, input_norm, weights.bind(kArgWeights, "ab_mm"), activation("ab_y"));
          const bool ab_rerun = ab_op->rerun;
          apps.push_back(create(std::move(ab_op), ab_rerun));
          project_mx(D, false, LIN_QKV, input_norm_mx, qkv_weights, activation("qkv"));
          project_mx(D, false, LIN_O, input_norm_mx, weights.bind(kArgWeights, "z"), activation("z"));
          apps.push_back(create(std::make_unique<eng_ops::conv1d::metadata>(
                                    length, activation("qkv"), weights.bind(kArgWeights, "conv_w"), conv_state,
                                    activation("conv"), conv_state),
                                true));
          const Bind ab_y = activation("ab_y"), ab_w = weights.bind(kArgWeights, "ab_w"), state = cache.bind(kArgCache, "S");
          apps.push_back(create(std::make_unique<eng_ops::gdn_prefill::metadata>(
                                    length, 64, activation("conv"), ab_y, ab_w, state, activation("o")),
                                true));
          apps.push_back(create(std::make_unique<eng_ops::rms_gated::metadata>(
                                    length, activation("o"), activation("z"), tables.bind(kArgTables, "ssm_norm"),
                                    activation("y")),
                                true));
          project_mx(LIN_O, false, D, activation("y"), out_weights, activation("attn_out_mx"));
        }
        const Bind shared = weights.bind(kArgWeights, "shared_lb");
        apps.push_back(create(std::make_unique<eng_ops::rms_post::metadata>(
                                  length, input_h, activation("attn_out_mx"),
                                  tables.bind(kArgTables, "norm_post"), post_norm_y, post_h),
                              true));
        apps.push_back(length == 1
                           ? create(std::make_unique<eng_ops::mvm_dot::metadata>(
                                        eng_ops::mvm_dot::ACT_SIGMOID, post_norm_y, shared,
                                        activation("shared_sw")),
                                    true)
                           : create(std::make_unique<eng_ops::mm_dot::metadata>(
                                        length, eng_ops::mm_dot::ACT_SIGMOID, post_norm_y, shared,
                                        activation("shared_sw")),
                                    true));
        project_mx(D, false, MOE_ROUTER_ROWS, post_norm_y, weights.bind(kArgWeights, "router_lb"),
                   activation("logits"), true);
        apps.push_back(create(std::make_unique<eng_ops::moe_route::metadata>(length, MOE_ROUTER_ROWS,
                                                                             activation("logits"), activation("top"))));
        project_mx(D, true, 2 * MOE_I, post_norm_y, shared.at(PAIR_BYTES), activation("shared_h"));
        project_mx(MOE_I, false, D, activation("shared_h"), shared.at(PAIR_BYTES + EXPERT_DOWN_AT),
                   activation("shared_y"));
#else
        const Bind input_norm = activation("input_norm"), post_attn_norm = activation("post_attn_norm");
        auto project_bf16 = [&](int k, bool glu, int N, Bind x, Bind w, Bind y) {
          auto op = std::make_unique<eng_ops::dqmm_proj::linear_metadata>(k, length, N, glu, x, w, y);
          const bool rerun = op->rerun;
          apps.push_back(create(std::move(op), rerun));
        };
        apps.push_back(create(std::make_unique<eng_ops::rms_norm::metadata>(
                                  length, activation("post_attn_norm", residual_at), activation("moe_out"),
                                  tables.bind(kArgTables, "norm_in"), input_norm),
                              true));
        if (attention) {
          const Bind k_cache = cache.bind(kArgCache, "k"), v_cache = cache.bind(kArgCache, "v");
          project_bf16(D, false, ATT_QKV, input_norm, qkv_weights, activation("qkv"));
          apps.push_back(create(std::make_unique<eng_ops::qk_norm_rope::metadata>(
                                    length, model.kv_rows, position, activation("qkv"), tables.bind(kArgTables, "qk_norm"),
                                    rope, activation("q"), k_cache, v_cache),
                                true));
          const Bind gate = activation("qkv", (size_t)qwen3_5_spec::attn_gate_at * 2);
          apps.push_back(create(std::make_unique<eng_ops::attn_prefill::metadata>(
                                    length, model.kv_rows, ATT_QKV, activation("attn_hdr"), activation("q"), gate, k_cache,
                                    v_cache, activation("attn_scratch"), activation("gated_attn")),
                                true));
          project_bf16(DQ, false, D, activation("gated_attn"), out_weights, activation("attn_out"));
        } else {
          const Bind conv_state = cache.bind(kArgCache, "conv");
          auto ab_op = std::make_unique<eng_ops::mm::metadata>(
              D, length, 64, eng_ops::mm::Act::none, input_norm, weights.bind(kArgWeights, "ab_mm"), activation("ab_y"));
          const bool ab_rerun = ab_op->rerun;
          apps.push_back(create(std::move(ab_op), ab_rerun));
          project_bf16(D, false, LIN_QKV, input_norm, qkv_weights, activation("qkv"));
          project_bf16(D, false, LIN_O, input_norm, weights.bind(kArgWeights, "z"), activation("z"));
          apps.push_back(create(std::make_unique<eng_ops::conv1d::metadata>(
                                    length, activation("qkv"), weights.bind(kArgWeights, "conv_w"), conv_state,
                                    activation("conv"), conv_state),
                                true));
          const Bind ab_y = activation("ab_y"), ab_w = weights.bind(kArgWeights, "ab_w"), state = cache.bind(kArgCache, "S");
          apps.push_back(create(std::make_unique<eng_ops::gdn_prefill::metadata>(
                                    length, 64, activation("conv"), ab_y, ab_w, state, activation("o")),
                                true));
          apps.push_back(create(std::make_unique<eng_ops::rms_gated::metadata>(
                                    length, activation("o"), activation("z"), tables.bind(kArgTables, "ssm_norm"),
                                    activation("y")),
                                true));
          project_bf16(LIN_O, false, D, activation("y"), out_weights, activation("attn_out"));
        }
        const Bind shared = weights.bind(kArgWeights, "shared_lb");
        apps.push_back(create(std::make_unique<eng_ops::rms_norm::metadata>(
                                  length, activation("input_norm", residual_at), activation("attn_out"),
                                  tables.bind(kArgTables, "norm_post"), post_attn_norm),
                              true));
        apps.push_back(length == 1
                           ? create(std::make_unique<eng_ops::mvm_dot::metadata>(
                                        eng_ops::mvm_dot::ACT_SIGMOID, post_attn_norm, shared,
                                        activation("shared_sw")),
                                    true)
                           : create(std::make_unique<eng_ops::mm_dot::metadata>(
                                        length, eng_ops::mm_dot::ACT_SIGMOID, post_attn_norm, shared,
                                        activation("shared_sw")),
                                    true));
        project_bf16(D, false, MOE_ROUTER_ROWS, post_attn_norm, weights.bind(kArgWeights, "router_lb"),
                     activation("logits"));
        apps.push_back(create(std::make_unique<eng_ops::moe_route::metadata>(length, MOE_ROUTER_ROWS,
                                                                             activation("logits"), activation("top"))));
        project_bf16(D, true, 2 * MOE_I, post_attn_norm, shared.at(PAIR_BYTES), activation("shared_h"));
        project_bf16(MOE_I, false, D, activation("shared_h"), shared.at(PAIR_BYTES + EXPERT_DOWN_AT),
                     activation("shared_y"));
#endif
    }
    // a layer's runlist up to moe_route, and the shared expert's (its last two apps): it runs while the host plans
    // the routed experts (run_moe)
    for (int layer = 0; layer < model.layers; ++layer) {
      npu_utils::npu_runlist &runlist = model.npu->runlist(std::format("p{}_layer{}", length, layer));
      npu_utils::npu_runlist &shared = model.npu->runlist(std::format("p{}_shared{}", length, layer));
      // Fuse each layer's static prefill sequence (and shared-expert pair) into one CERT launch.
      runlist.set_chain_group(16);
      shared.set_chain_group(16);
      const std::vector<npu_utils::npu_app> &apps = layer_apps[is_attn_layer(layer)];
      for (size_t index = 0; index < apps.size(); ++index)
        model.call(index + 2 < apps.size() ? runlist : shared, apps[index], layer, activations);
      layer_runlists[length].push_back(&runlist);
      shared_runlists[length].push_back(&shared);
    }
    // the final norm of row length - 1 (h + moe_out), lm_head
    const npu_utils::npu_app final_norm = create(
        std::make_unique<eng_ops::rms_bf16::metadata>(
            1, activation("post_attn_norm", residual_at + (size_t)(length - 1) * ROW_BYTES),
            activation("moe_out", (size_t)(length - 1) * ROW_BYTES), model.final_norm.bind(kArgTables, "norm"),
            activation("final")),
        true);
    const npu_utils::npu_app lm_head = create(std::make_unique<eng_ops::mvm::metadata>(
        D, activation("final"),
        std::vector<eng_ops::mvm::Segment>{{model.lm_head.bind(kArgWeights, "lm_head"), activation("final_logits"), VOCAB}}));
    npu_utils::npu_runlist &final_runlist = model.npu->runlist(std::format("p{}_final", length));
    for (const npu_utils::npu_app &app : {final_norm, lm_head})
      final_runlist.add(app, {model.lm_head.bo(), activations.bo(), model.final_norm.bo()});
    final_runlists[length] = &final_runlist;
  }

  /// A cached sub-BO of the pool's `h` (`is_h` true) or `xy`, rows first_row .. first_row + rows - 1.
  const xrt::bo &pool_slice(bool is_h, size_t first_row, size_t rows) {
    xrt::bo &bo = (is_h ? h_bos : xy_bos)[first_row >> 5][std::countr_zero(rows >> 5)];
    if (!bo) {
      const size_t row_bytes = is_h ? POOL_H_ROW : POOL_XY_ROW;
      bo = xrt::bo(pool.bo(), rows * row_bytes, pool.offset(is_h ? "h" : "xy") + first_row * row_bytes);
    }
    return bo;
  }

  /// Layer `layer`'s routed experts on the `valid` rows of a chunk of `length`, after its runlist: moe_out = the
  /// shared expert's term + the top 8's weighted sum, all on the NPU in rounds through the token pool; the host
  /// only plans (the jobs, the rounds, their tables).
  /// `shared`: the shared expert's runlist, started here and queued ahead of the routed experts' calls.
  void run_moe(int layer, int valid, int length, npu_utils::npu_runlist &shared) {
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    shared.execute();
    activations.sync_from_device("top", (size_t)valid * 64);
    const uint32_t *top = activations.ptr<uint32_t>("top"); // per token [16]: 8 experts, 8 fp32 weights
    // each expert's pairs in token order (pair = token * TOPK + slot)
    int first_pair[EXPERTS + 1] = {}, cursor[EXPERTS];
    for (int token = 0; token < valid; ++token) {
      const uint32_t *te = top + (size_t)token * 16;
      for (int slot = 0; slot < TOPK; ++slot)
        ++first_pair[te[slot] + 1];
    }
    for (int expert = 0; expert < EXPERTS; ++expert) {
      cursor[expert] = first_pair[expert];
      first_pair[expert + 1] += first_pair[expert];
    }
    uint32_t *pairs = pairs_buf.data();
    for (int token = 0, pair = 0; token < valid; ++token) {
      const uint32_t *te = top + (size_t)token * 16;
      for (int slot = 0; slot < TOPK; ++slot, ++pair)
        pairs[cursor[te[slot]]++] = (uint32_t)pair;
    }
    // the jobs: an expert's pairs in 128- (when enabled), 64-, or 32-row jobs; then rounds of <= kPoolRows rows
    size_t job_count[kJobSetups] = {};
    for (int expert = 0; expert < EXPERTS; ++expert)
      for (int first = first_pair[expert]; first < first_pair[expert + 1];) {
        const int left = first_pair[expert + 1] - first;
        const int setup = (kJobSetups == 3 && left >= kJob128Min) ? 2 : (left > 32 ? 1 : 0);
        const int take = std::min(left, kJobRows[setup]);
        jobs_buf[setup][job_count[setup]++] = {expert, first, take};
        first += take;
      }
    round rounds[kMaxRounds];
    size_t n_rounds = 1;
    rounds[0] = {};
    for (int setup = kJobSetups - 1; setup >= 0; --setup)
      for (size_t index = 0; index < job_count[setup]; ++index) {
        const int add_rows = kJobRows[setup];
        if (rounds[n_rounds - 1].rows + add_rows > kPoolRows) {
          if (n_rounds == (size_t)kMaxRounds)
            throw std::logic_error(std::format("prefill MoE: more than {} rounds", kMaxRounds));
          rounds[n_rounds++] = {};
        }
        round &rd = rounds[n_rounds - 1];
        if (!rd.count[setup])
          rd.first[setup] = index;
        ++rd.count[setup];
        rd.rows += add_rows;
      }
    // per round the gather table; as soon as round 0's table is ready, queue round 0's gather + gate|up + down calls
    // right behind `shared` so the NPU stays busy while the host builds the remaining tables and call bindings
    if (expert_weights.empty())
      expert_weights.resize(model.layers);
    if (expert_weights[layer].empty()) {
      expert_weights[layer].reserve(EXPERTS);
      const size_t base_off = model.layer_weights[layer].offset("experts_lb");
      for (int expert = 0; expert < EXPERTS; ++expert)
        expert_weights[layer].emplace_back(model.layer_weights[layer].bo(), EXPERT_BYTES,
                                           base_off + (size_t)expert * EXPERT_BYTES);
    }
    const std::vector<xrt::bo> &layer_experts = expert_weights[layer];
    const xrt::bo *act_bo = &activations.bo(), *pool_bo = &pool.bo();
    npu_utils::npu_dynamic_list &calls = model.npu->dynamic_list();
    calls.clear();
    int first_setup = 0;
    for (int setup = kJobSetups - 1; setup >= 0; --setup)
      if (rounds[0].count[setup]) {
        first_setup = setup;
        break;
      }
    int first_call_size = kJobCallSizes - 1;
    for (int index = 0; index < kJobCallSizes; ++index)
      if ((size_t)kJobsPerCall[index] <= rounds[0].count[first_setup]) {
        first_call_size = index;
        break;
      }
    const int first_jobs = kJobsPerCall[first_call_size];
    auto add_round_jobs = [&](size_t r, bool skip_first) {
      const xrt::bo *jargs[2 + 64];
      for (int stage = 0; stage < 2; ++stage) {
        size_t setup_row = 0;
        for (int setup = kJobSetups - 1; setup >= 0; --setup) {
          const int job_rows = kJobRows[setup];
          const size_t setup_jobs = rounds[r].count[setup];
          size_t first_job = (skip_first && stage == 0 && setup == first_setup) ? (size_t)first_jobs : 0;
          while (first_job < setup_jobs) {
            int call_size = kJobCallSizes - 1;
            for (int index = 0; index < kJobCallSizes; ++index)
              if ((size_t)kJobsPerCall[index] <= setup_jobs - first_job) {
                call_size = index;
                break;
              }
            const int jobs_in_call = kJobsPerCall[call_size];
            const size_t first_row = setup_row + first_job * job_rows, call_rows = (size_t)jobs_in_call * job_rows;
            jargs[0] = &pool_slice(stage != 0, first_row, call_rows);
            jargs[1] = &pool_slice(stage == 0, first_row, call_rows);
            const job *jptr = &jobs_buf[setup][rounds[r].first[setup] + first_job];
            for (int index = 0; index < jobs_in_call; ++index)
              jargs[2 + index] = &layer_experts[jptr[index].expert];
            calls.add_ptrs(job_apps[stage][setup][call_size], jargs, (size_t)(2 + jobs_in_call));
            first_job += jobs_in_call;
          }
          setup_row += setup_jobs * job_rows;
        }
      }
    };

    uint8_t *pair_round = pair_round_buf.data();
    uint16_t *pair_row = pair_row_buf.data();
    constexpr int kSetRows = eng_ops::moe_gather::SET_ROWS, kSetWords = eng_ops::moe_gather::SET_WORDS,
                  kCols = eng_ops::moe_gather::COLS, kHdrWords = eng_ops::moe_gather::HDR_WORDS,
                  kTabColWords = eng_ops::moe_gather::TAB_COL_WORDS;
    int32_t *gtab = host_gtab.data();
    for (size_t r = 0; r < n_rounds; ++r) {
      int32_t *col_cur[kCols];
      for (int c = 0; c < kCols; ++c)
        col_cur[c] = gtab + (size_t)c * kTabColWords + kHdrWords;
      int count = 0, col_idx = 0, setup_row = 0;
      for (int setup = kJobSetups - 1; setup >= 0; --setup) {
        const int job_rows = kJobRows[setup];
        for (size_t index = 0; index < rounds[r].count[setup]; ++index) {
          const job &j = jobs_buf[setup][rounds[r].first[setup] + index];
          const int row0 = setup_row + (int)index * job_rows;
          const uint32_t *jp = pairs + j.first;
          for (int k = 0; k < j.real; ++k) {
            const uint32_t p = jp[k];
            pair_round[p] = (uint8_t)r;
            pair_row[p] = (uint16_t)(row0 + k);
          }
          const int32_t pad_tok = (int32_t)(jp[0] / TOPK);
          for (int k0 = 0; k0 < j.real; k0 += kSetRows) {
            int32_t *dst = col_cur[col_idx];
            dst[0] = (row0 + k0) / kSetRows;
            if (k0 + kSetRows <= j.real) {
              for (int s = 0; s < kSetRows; ++s)
                dst[1 + s] = (int32_t)(jp[k0 + s] / TOPK);
            } else {
              for (int s = 0; s < kSetRows; ++s)
                dst[1 + s] = k0 + s < j.real ? (int32_t)(jp[k0 + s] / TOPK) : pad_tok;
            }
            col_cur[col_idx] = dst + kSetWords;
            ++count;
            if (++col_idx == kCols)
              col_idx = 0;
          }
        }
        setup_row += (int)rounds[r].count[setup] * job_rows;
      }
      while (count < kCols) {
        int32_t *dst = col_cur[col_idx];
        dst[0] = kPoolRows / kSetRows;
        std::memset(dst + 1, 0, kSetRows * sizeof(int32_t));
        col_cur[col_idx] = dst + kSetWords;
        ++count;
        if (++col_idx == kCols)
          col_idx = 0;
      }
      int32_t *dev_tab = reinterpret_cast<int32_t *>(pool.ptr("gather_tab") + r * kGatherTabBytes);
      for (int c = 0; c < kCols; ++c) {
        const int n_col = (count - c + kCols - 1) / kCols;
        eng_ops::moe_gather::table_column(gtab, c, n_col, kPoolRows / kSetRows);
        std::memcpy(dev_tab + (size_t)c * kTabColWords, gtab + (size_t)c * kTabColWords,
                    (size_t)(kHdrWords + n_col * kSetWords) * sizeof(int32_t));
      }
      if (r == 0) {
        pool.sync_to_device("gather_tab", kGatherTabBytes);
        const xrt::bo *g0_args[3] = {act_bo, &gather_tab_bos[0], pool_bo};
        calls.add_ptrs(gather_app, g0_args, 3);
        const size_t first_rows = (size_t)first_jobs * kJobRows[first_setup];
        const xrt::bo *j0_args[2 + 64];
        j0_args[0] = &pool_slice(false, 0, first_rows);
        j0_args[1] = &pool_slice(true, 0, first_rows);
        const job *jptr = &jobs_buf[first_setup][rounds[0].first[first_setup]];
        for (int index = 0; index < first_jobs; ++index)
          j0_args[2 + index] = &layer_experts[jptr[index].expert];
        calls.add_ptrs(job_apps[0][first_setup][first_call_size], j0_args, (size_t)(2 + first_jobs));
        calls.start_part();
      }
    }
    if (n_rounds > 1)
      pool.sync_to_device("gather_tab", (n_rounds - 1) * kGatherTabBytes, kGatherTabBytes);

    // per round the combine table: one pass over each column's token range in slot order
    constexpr int kCombCols = eng_ops::moe_combine::COLS, kCombWords = eng_ops::moe_combine::TAB_WORDS;
    uint8_t *combine_base = pool.ptr("combine_tab");
    int32_t *ctab_round[kMaxRounds];
    for (size_t r = 0; r < n_rounds; ++r)
      ctab_round[r] = reinterpret_cast<int32_t *>(combine_base + r * kCombineTabBytes);
    for (int c = 0; c < kCombCols; ++c) {
      const auto range = eng_ops::moe_combine::column_tokens(length, c);
      const int t0 = range.first, t_end = t0 + range.count, valid_end = std::min(t_end, valid);
      for (int token = t0; token < valid_end; ++token) {
        const size_t trow = (size_t)(token + c) * kCombWords;
        uint8_t cnt[kMaxRounds] = {};
        const uint32_t *tw = top + (size_t)token * 16 + 8;
        const uint8_t *pr = pair_round + (size_t)token * TOPK;
        const uint16_t *prow = pair_row + (size_t)token * TOPK;
        for (int slot = 0; slot < TOPK; ++slot) {
          const uint8_t r = pr[slot];
          const uint8_t n = cnt[r]++;
          int32_t *row = ctab_round[r] + trow;
          row[eng_ops::moe_combine::TAB_IDX_ROW + n] = prow[slot];
          row[eng_ops::moe_combine::TAB_IDX_W + n] = (int32_t)tw[slot];
        }
        for (size_t r = 0; r < n_rounds; ++r)
          ctab_round[r][trow + eng_ops::moe_combine::TAB_IDX_N] = cnt[r];
      }
      for (int token = std::max(t0, valid); token < t_end; ++token) {
        const size_t trow = (size_t)(token + c) * kCombWords;
        for (size_t r = 0; r < n_rounds; ++r)
          ctab_round[r][trow + eng_ops::moe_combine::TAB_IDX_N] = 0;
      }
    }
    const size_t active_ctab_bytes = (size_t)(length + kCombCols) * kCombWords * sizeof(int32_t);
    pool.sync_to_device("combine_tab", (n_rounds - 1) * kCombineTabBytes + active_ctab_bytes);

    // bind round 0's combine and rounds 1..n_rounds-1, then submit
    const auto &comb_apps = combine_apps.at(length);
    const xrt::bo *args[3];
    for (size_t r = 0; r < n_rounds; ++r) {
      if (r > 0) {
        args[0] = act_bo;
        args[1] = &gather_tab_bos[r];
        args[2] = pool_bo;
        calls.add_ptrs(gather_app, args, 3);
      }
      add_round_jobs(r, r == 0);
      const int mode = (r == 0 ? eng_ops::moe_combine::kShared : 0) | (r + 1 == n_rounds ? eng_ops::moe_combine::kBf16 : 0);
      args[0] = pool_bo;
      args[1] = act_bo;
      args[2] = &combine_tab_bos[r];
      calls.add_ptrs(comb_apps[mode], args, 3);
    }
    const auto jobs_start = clock::now(); // the host added the last call
    calls.execute();
    shared.wait();
    calls.wait();
    moe_host_ms += std::chrono::duration<double, std::milli>(jobs_start - start).count();
    moe_jobs_ms += std::chrono::duration<double, std::milli>(clock::now() - jobs_start).count();
  }
};
