//===- qwen3_6_moe_vision.hpp - the vision tower ----------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Qwen3.6's vision tower (vision_weight.q4nx): an image's patches through the
// patch embedding, 27 blocks and the merger into merged tokens [tokens][2048]
// bf16, the text model's embeddings, and each merged token's M-RoPE (t, h, w).
// As the old engine (qwen3_6_moe_vision.cpp) but for the patch embedding (here
// a projection too): positions, layer norms, rope, the attention's packing and
// the residuals on the CPU; every projection on the run-time op mm (K, N, rows and the
// row strides are numbers of the call: mm::metadata), the attention on
// vision_attn_row. Runlists: the patch embedding; per block qkv | attention |
// proj | fc1, fc2; the merger.
//
// One image a forward(). The sequences are built for row counts (multiples of
// 256): an image of grid_h x grid_w patches runs on the smallest one that holds
// it (rows past it are padding, keys past it masked); a bigger image throws.
// The row counts are the engine's choice (build time and ELF size), not a limit of
// an op: mm and vision_attn_row take each row count. The attention
// sequence depends on the image's key block count (patches / 64 rounded up), so
// each row count has one attention app and runlist for each key block count
// of the patch counts that run on it (the blocks share them: the attention
// has no weights). Each row count costs ~0.23 s of build and ~0.65 MB of ELF
// (the attention apps: see the test's "ELF:" line). Every call takes
// two arguments: kArgWeights the block's (or the merger's) weights,
// kArgActivations the activations.
//
//   qwen3_6_moe_vision vision(device, dir + "/vision_weight.q4nx", {256, 512, 1024, 2048, 4096});
//   vision.build(npu);  // before npu.build()
//   qwen3_6_moe_vision::image image = vision.forward(pixels, grid_h, grid_w);
//   // image.embeddings [image.tokens][2048] bf16, the image tokens' embeddings in order;
//   // image.positions [image.tokens][3] (t, h, w): add the image's start position (the
//   // text position of its first token) to all three; the text after the image goes
//   // on at start + max(grid_h, grid_w) / 2 (HF get_rope_index).
//
// pixels: bf16 [grid_h grid_w][3 * 2 * 16 * 16] as FLM's preprocess_image
// writes them (smart_resize to multiples of 32, (x / 255 - 0.5) / 0.5, both
// temporal frames the same, patches in 2 x 2 merge-block order).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/aie4/arena.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"
#include "q4nx/aie4/q4nx_file.hpp"
#include "qwen_model.hpp"
#include "mm_seq.hpp"
#include "vision_attn_seq.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <map>
#include <thread>
#include <vector>

class qwen3_6_moe_vision {
public:
  // the model's dims (qwen3_5_spec::vision), and vision_mm's padding of them to 256
  static constexpr int kHidden = qwen3_5_spec::vision::hidden_size, kHeads = qwen3_5_spec::vision::num_heads;
  static constexpr int kHeadDim = qwen3_5_spec::vision::head_dim, kDepth = qwen3_5_spec::vision::depth;
  static constexpr int kMerge = qwen3_5_spec::vision::spatial_merge_size;
  static constexpr int kMergedDim = qwen3_5_spec::vision::merged_dim;
  static constexpr int kIntermediate = qwen3_5_spec::vision::intermediate_size;
  static constexpr int kPatchInput = 3 * qwen3_5_spec::vision::temporal_patch_size *
                                     qwen3_5_spec::vision::patch_size * qwen3_5_spec::vision::patch_size; // 1536
  static constexpr int kPositionSide = 48; // sqrt(num_position_embeddings)
  // the file's output sizes (N padded to 256), also the row lengths of the outputs' buffers
  static constexpr int kHiddenPadded = 1280, kQkvPadded = 3584, kIntermediatePadded = 4352;
  static constexpr int kInputPadded = 1536; // the row length of the buffers "x" and "att" (K 1152 in front)
  static constexpr int kQkv = 3 * kHidden;  // the outputs a projection computes: a multiple of 64 (fc1: kIntermediatePadded)
  static constexpr unsigned kArgWeights = 0, kArgActivations = 1; // a call's buffers
  static_assert(kHidden * kMerge * kMerge == kMergedDim &&
                kPositionSide * kPositionSide == qwen3_5_spec::vision::num_position_embeddings);
  // The packages are built from config/<op>.toml. Their numbers must be the model's.
  static_assert(vision_attn_row::HEADS == kHeads && vision_attn_row::HEAD_DIM == kHeadDim,
                "config/vision_attn.toml: HEADS or HEAD_DIM is not the model's");
  // runlists of a tower: the patch embedding, then for each block qkv, attention, proj, fc1 | fc2, then the merger
  static constexpr int kStagesPerBlock = 4;
  // K is an argument of mm::metadata (the host pads it to mm::K_PAD with zeros; the buffers keep their strides). mm::plan
  // picks a resident image up to config/mm.toml X_K (the merger's 4608 is the largest) and mm_k above it.

  struct image {
    int grid_h = 0, grid_w = 0, tokens = 0, rows = 0; // rows: the row count of the sequences it ran on
    std::vector<uint16_t> embeddings;                // [tokens][2048] bf16
    std::vector<int32_t> positions;                  // [tokens][3]: t, h, w (the caller adds the image's start)
    double ms = 0, npu_ms = 0, embed_ms = 0; // npu_ms: the runlists; embed_ms: patch embedding and positions
  };

  /// `row_counts`: the row counts to build sequences for (multiples of 256;
  /// the largest sets the activations' size).
  qwen3_6_moe_vision(xrt::device &device, const std::string &path, std::vector<int> row_counts)
      : row_counts(std::move(row_counts)) {
    std::sort(this->row_counts.begin(), this->row_counts.end());
    for (int rows : this->row_counts)
      if (rows <= 0 || rows % 256)
        throw std::invalid_argument(std::format("qwen3_6_moe_vision: rows {} is not a multiple of 256", rows));
    const auto start = std::chrono::steady_clock::now();
    const int max_rows = this->row_counts.back();
    const int max_merged_rows = max_rows / 4;
    const q4nx_file file(path);
    const std::string prefix = "model.visual.";
    patch_weight = file.vec<uint16_t>(prefix + "patch_embed.proj.weight");
    patch_bias = file.vec<uint16_t>(prefix + "patch_embed.proj.bias");
    position_embedding = file.vec<uint16_t>(prefix + "pos_embed.weight");
    merger_norm_weight = file.vec<uint16_t>(prefix + "merger.norm.weight");
    merger_norm_bias = file.vec<uint16_t>(prefix + "merger.norm.bias");
    if (patch_weight.size() != (size_t)kHidden * kPatchInput ||
        position_embedding.size() != (size_t)kPositionSide * kPositionSide * kHidden)
      throw std::runtime_error("vision_weight.q4nx: unexpected patch / position embedding size");
    for (int block = 0; block < kDepth; ++block)
      for (const char *name : {"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"})
        block_norms.push_back(file.vec<uint16_t>(std::format("{}blocks.{}.{}", prefix, block, name)));
    // the projections, packed as mm streams them (one pack serves GELU or not); [kDepth] is the
    // merger's (and the patch embedding). k: the real K; columns: the outputs computed; file_columns: the file's N
    struct projection {
      int block;
      const char *part, *name;
      int k, columns, file_columns;
    };
    std::vector<projection> projections;
    for (int block = 0; block < kDepth; ++block) {
      projections.push_back({block, "qkv", "attn.qkv", kHidden, kQkv, kQkvPadded});
      projections.push_back({block, "proj", "attn.proj", kHidden, kHidden, kHiddenPadded});
      projections.push_back({block, "fc1", "mlp.linear_fc1", kHidden, kIntermediatePadded, kIntermediatePadded});
      projections.push_back({block, "fc2", "mlp.linear_fc2", kIntermediate, kHidden, kHiddenPadded});
    }
    projections.push_back({kDepth, "fc1", "linear_fc1", kMergedDim, kMergedDim, kMergedDim});
    projections.push_back({kDepth, "fc2", "linear_fc2", kMergedDim, D, D});
    weights.resize(kDepth + 1);
    weights[kDepth].reserve("patch", mm::weight_bytes(kPatchInput, kHidden, true));
    for (const projection &entry : projections)
      weights[entry.block].reserve(entry.part, mm::weight_bytes(entry.k, entry.columns, true));
    for (arena &block_weights : weights)
      block_weights.allocate(device, false);
    std::vector<std::thread> readers;
    for (int reader = 0; reader < 4; ++reader)
      readers.emplace_back([&, reader] {
        for (size_t index = reader; index < projections.size(); index += 4) {
          const projection &entry = projections[index];
          const std::string name = entry.block < kDepth ? std::format("{}blocks.{}.{}", prefix, entry.block, entry.name)
                                                    : std::format("{}merger.{}", prefix, entry.name);
          const std::vector<uint16_t> matrix = file.vec<uint16_t>(name + ".weight"); // [N/64][K/256][64][256], K padded to 256
          const std::vector<uint16_t> bias = file.vec<uint16_t>(name + ".bias");
          if (matrix.size() != (size_t)entry.file_columns * ((entry.k + 255) / 256 * 256))
            throw std::runtime_error(name + ": unexpected size");
          mm::pack_weights(entry.k, weights[entry.block].ptr(entry.part), matrix.data(), bias.data(), (int)bias.size(),
                           entry.columns);
        }
      });
    // the patch embedding's [1152][1536] as the q4nx's projections are: [N/64][K/256][64][256]
    {
      std::vector<uint16_t> blocks((size_t)kHidden * kPatchInput, 0);
      for (int column = 0; column < kHidden; ++column)
        for (int k = 0; k < kPatchInput; ++k)
          blocks[(((size_t)(column / 64) * (kPatchInput / 256) + k / 256) * 64 + column % 64) * 256 + k % 256] =
              patch_weight[(size_t)column * kPatchInput + k];
      mm::pack_weights(kPatchInput, weights[kDepth].ptr("patch"), blocks.data(), patch_bias.data(), kHidden, kHidden);
    }
    for (std::thread &reader : readers)
      reader.join();
    for (arena &block_weights : weights)
      block_weights.sync_to_device();
    // the activations, for the largest row count; padding columns stay 0
    activations.reserve("px", (size_t)max_rows * kPatchInput * 2);
    activations.reserve("patch", (size_t)max_rows * kHiddenPadded * 2);
    activations.reserve("x", (size_t)max_rows * kInputPadded * 2);
    activations.reserve("qkv", (size_t)max_rows * kQkvPadded * 2);
    activations.reserve("q", vision_attn_row::q_bytes(max_rows));
    activations.reserve("kv", vision_attn_row::kv_bytes(max_rows));
    activations.reserve("att", (size_t)max_rows * kInputPadded * 2);
    activations.reserve("proj", (size_t)max_rows * kHiddenPadded * 2);
    activations.reserve("h", (size_t)max_rows * kIntermediatePadded * 2);
    activations.reserve("mlp", (size_t)max_rows * kHiddenPadded * 2);
    activations.reserve("m_in", (size_t)max_merged_rows * kMergedDim * 2);
    activations.reserve("m_h", (size_t)max_merged_rows * kMergedDim * 2);
    activations.reserve("m_out", (size_t)max_merged_rows * D * 2);
    activations.allocate(device);
    load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }

  /// The apps (every block shares them: the same offsets in each block's
  /// arena) and the runlists of every row count, on `npu` before its build().
  void build(npu_utils::npu_app_manager &npu) {
    runlists.clear();
    auto activation = [&](const char *part) { return activations.bind(kArgActivations, part); };
    const Bind qkv_weights = weights[0].bind(kArgWeights, "qkv"), proj_weights = weights[0].bind(kArgWeights, "proj");
    const Bind fc1_weights = weights[0].bind(kArgWeights, "fc1"), fc2_weights = weights[0].bind(kArgWeights, "fc2");
    const Bind patch_weights = weights[kDepth].bind(kArgWeights, "patch");
    const Bind merger_fc1 = weights[kDepth].bind(kArgWeights, "fc1"), merger_fc2 = weights[kDepth].bind(kArgWeights, "fc2");
    int smaller_rows = 0; // the next smaller row count: the patch counts of `rows` are smaller_rows + 1 .. rows
    for (int rows : row_counts) {
      const int merged_rows = rows / 4;
      // y [rows_in][columns] = act(x [rows_in][k] W^T + b); x_row, y_row: the row lengths of the two buffers
      auto projection = [&](int k, bool gelu, int rows_in, int columns, Bind x, int x_row, Bind matrix, Bind y,
                            int y_row) {
        return npu.create_app(
            std::make_unique<mm::metadata>(k, rows_in, columns, gelu ? mm::Act::gelu : mm::Act::none, x, matrix, y, x_row,
                                           y_row, true));
      };
      const npu_utils::npu_app patch_embedding = projection(kPatchInput, false, rows, kHidden, activation("px"), kPatchInput,
                                                            patch_weights, activation("patch"), kHiddenPadded);
      const npu_utils::npu_app qkv = projection(kHidden, false, rows, kQkv, activation("x"), kInputPadded, qkv_weights,
                                                activation("qkv"), kQkvPadded);
      const npu_utils::npu_app proj = projection(kHidden, false, rows, kHidden, activation("att"), kInputPadded,
                                                 proj_weights, activation("proj"), kHiddenPadded);
      const npu_utils::npu_app fc1 = projection(kHidden, true, rows, kIntermediatePadded, activation("x"), kInputPadded,
                                                fc1_weights, activation("h"), kIntermediatePadded);
      const npu_utils::npu_app fc2 = projection(kIntermediate, false, rows, kHidden, activation("h"), kIntermediatePadded,
                                                fc2_weights, activation("mlp"), kHiddenPadded);
      const npu_utils::npu_app merger1 = projection(kMergedDim, true, merged_rows, kMergedDim, activation("m_in"),
                                                    kMergedDim, merger_fc1, activation("m_h"), kMergedDim);
      const npu_utils::npu_app merger2 = projection(kMergedDim, false, merged_rows, D, activation("m_h"), kMergedDim,
                                                    merger_fc2, activation("m_out"), D);
      // The attention of an image of `patches` patches: the sequence depends on key_blocks(patches) (the call's S
      // only through it). One app and one runlist for each count of the patch counts of this row count; the
      // attention reads and writes the activations only, so the 27 blocks run the same runlist.
      const Bind q = activation("q"), kv = activation("kv"), attention_out = activation("att");
      std::map<int, npu_utils::npu_runlist *> attention_runlists;
      for (int blocks = vision_attn_row::key_blocks(smaller_rows + 1); blocks <= rows / vision_attn_row::BLK; ++blocks) {
        auto meta = std::make_unique<vision_attn_row::metadata>(blocks * vision_attn_row::BLK, rows, q, kv,
                                                                  attention_out, kInputPadded);
        meta->rerun = true;
        npu_utils::npu_runlist &attention = npu.runlist(std::format("v{}_k{}_attention", rows, blocks));
        attention.add(npu.create_app(std::move(meta)), {weights[0].bo(), activations.bo()});
        attention_runlists[blocks] = &attention;
      }
      // the runlists that do not depend on the key block count: [0] patch, [1 + 4 block + {0, 2, 3}], the merger
      std::vector<npu_utils::npu_runlist *> common(1 + kDepth * kStagesPerBlock + 1, nullptr);
      npu_utils::npu_runlist &patch = npu.runlist(std::format("v{}_patch", rows));
      patch.add(patch_embedding, {weights[kDepth].bo(), activations.bo()});
      common[0] = &patch;
      auto stage = [&](int block, int index, std::initializer_list<npu_utils::npu_app> apps) {
        npu_utils::npu_runlist &runlist = npu.runlist(std::format("v{}_b{}_{}", rows, block, index));
        for (const npu_utils::npu_app &each : apps)
          runlist.add(each, {weights[block].bo(), activations.bo()});
        common[1 + block * kStagesPerBlock + (block < kDepth ? index : 0)] = &runlist;
      };
      for (int block = 0; block < kDepth; ++block) {
        stage(block, 0, {qkv});
        stage(block, 2, {proj});
        stage(block, 3, {fc1, fc2});
      }
      stage(kDepth, 0, {merger1, merger2});
      for (const auto &[blocks, attention] : attention_runlists) {
        std::vector<npu_utils::npu_runlist *> &stages = runlists[{rows, blocks}] = common;
        for (int block = 0; block < kDepth; ++block)
          stages[1 + block * kStagesPerBlock + 1] = attention;
      }
      smaller_rows = rows;
    }
  }

  /// The tower on one image: pixels [grid_h grid_w][1536] bf16 (see the top).
  /// `blocks` < kDepth stops early (tests: `hidden` holds the stream; no merger, no embeddings).
  image forward(const uint16_t *pixels, int grid_h, int grid_w, int blocks = kDepth) {
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    image out;
    const int patches = grid_h * grid_w, tokens = patches / (kMerge * kMerge);
    if (grid_h <= 0 || grid_w <= 0 || grid_h % kMerge || grid_w % kMerge)
      throw std::invalid_argument(std::format("qwen3_6_moe_vision: grid {} x {}", grid_h, grid_w));
    const auto fit = std::find_if(row_counts.begin(), row_counts.end(), [&](int rows) { return rows >= patches; });
    if (fit == row_counts.end())
      throw std::invalid_argument(
          std::format("qwen3_6_moe_vision: {} patches, more than the {} rows built", patches, row_counts.back()));
    const int rows = *fit;
    const std::vector<npu_utils::npu_runlist *> &stages = stages_for(patches);
    out.grid_h = grid_h, out.grid_w = grid_w, out.tokens = tokens, out.rows = rows;
    auto run = [&](npu_utils::npu_runlist *stage) { out.npu_ms += stage->run_ms(); };

    // the patch embedding on the NPU, + the interpolated position on the CPU: the residual stream
    std::memcpy(activations.ptr("px"), pixels, (size_t)patches * kPatchInput * 2);
    activations.sync_to_device("px", (size_t)patches * kPatchInput * 2);
    run(stages[0]);
    activations.sync_from_device("patch", (size_t)patches * kHiddenPadded * 2);
    hidden.resize((size_t)patches * kHidden);
    const uint16_t *patch = activations.ptr<uint16_t>("patch");
#pragma omp parallel for num_threads(CPU_THREADS) schedule(static)
    for (int token = 0; token < patches; ++token) {
      float position[kHidden];
      interpolated_position(token, grid_h, grid_w, position);
#pragma omp simd
      for (int column = 0; column < kHidden; ++column)
        hidden[(size_t)token * kHidden + column] =
            q4kc::float_to_bf16(q4kc::bf16_to_float(patch[(size_t)token * kHiddenPadded + column]) +
                                q4kc::bf16_to_float(q4kc::float_to_bf16(position[column])));
    }
    out.embed_ms = std::chrono::duration<double, std::milli>(clock::now() - start).count();
    std::vector<float> cosines, sines;
    rope_table(grid_h, grid_w, cosines, sines);
    uint16_t *x = activations.ptr<uint16_t>("x"), *qkv = activations.ptr<uint16_t>("qkv");
    const size_t x_bytes = (size_t)patches * kInputPadded * 2, out_bytes = (size_t)patches * kHiddenPadded * 2;
    // hidden += an NPU output (rows kHiddenPadded apart; none: hidden as it is), then
    // normed = norm(hidden), rows `stride` apart
    auto add_and_norm = [&](const char *added_part, const std::vector<uint16_t> &norm_weight,
                            const std::vector<uint16_t> &norm_bias, uint16_t *normed, size_t stride) {
      const uint16_t *added = added_part ? activations.ptr<uint16_t>(added_part) : nullptr;
      if (added_part)
        activations.sync_from_device(added_part, out_bytes);
#pragma omp parallel for num_threads(CPU_THREADS) schedule(static)
      for (int token = 0; token < patches; ++token) {
        uint16_t *row = hidden.data() + (size_t)token * kHidden;
        if (added) {
#pragma omp simd
          for (int column = 0; column < kHidden; ++column)
            row[column] = q4kc::float_to_bf16(q4kc::bf16_to_float(row[column]) +
                                              q4kc::bf16_to_float(added[(size_t)token * kHiddenPadded + column]));
        }
        layer_norm(row, norm_weight.data(), norm_bias.data(), normed + (size_t)token * stride);
      }
    };
    for (int block = 0; block < blocks; ++block) {
      const std::vector<uint16_t> *norms = &block_norms[(size_t)block * 4];
      // q | k | v of norm1(hidden); every head packed for vision_attn, q and k roped on the way
      add_and_norm(block ? "mlp" : nullptr, norms[0], norms[1], x, kInputPadded);
      activations.sync_to_device("x", x_bytes);
      run(stages[1 + block * kStagesPerBlock]);
      activations.sync_from_device("qkv", (size_t)patches * kQkvPadded * 2);
      // one job a (head, q block); one flat loop, as MSVC's OpenMP has no collapse
      const int q_blocks = rows / vision_attn_row::QROWS;
#pragma omp parallel for num_threads(CPU_THREADS) schedule(static)
      for (int job = 0; job < kHeads * q_blocks; ++job) {
        const int head = job / q_blocks, q_block = job % q_blocks;
        vision_attn_row::pack_block(patches, rows, head, q_block, qkv, kQkvPadded, 0, kHidden, 2 * kHidden,
                                    cosines.data(), sines.data(), activations.ptr<uint8_t>("q"),
                                    activations.ptr<uint8_t>("kv"));
      }
      activations.sync_to_device("q", vision_attn_row::q_bytes(rows));
      activations.sync_to_device("kv", vision_attn_row::kv_bytes(patches));
      // hidden += proj(attention); hidden += fc2(gelu(fc1(norm2(hidden)))) (the next add_and_norm)
      run(stages[1 + block * kStagesPerBlock + 1]);
      run(stages[1 + block * kStagesPerBlock + 2]);
      add_and_norm("proj", norms[2], norms[3], x, kInputPadded);
      activations.sync_to_device("x", x_bytes);
      run(stages[1 + block * kStagesPerBlock + 3]);
    }
    if (blocks > 0 && blocks < kDepth) { // hidden += the last block's mlp, for the tests
      std::vector<uint16_t> scratch((size_t)patches * kHidden);
      add_and_norm("mlp", merger_norm_weight, merger_norm_bias, scratch.data(), kHidden);
    }
    if (blocks == kDepth) {
      // the merger: each token's norm, a merge block's 4 tokens a row (token t at t kHidden), fc1 (GELU), fc2
      add_and_norm("mlp", merger_norm_weight, merger_norm_bias, activations.ptr<uint16_t>("m_in"), kHidden);
      activations.sync_to_device("m_in", (size_t)tokens * kMergedDim * 2);
      run(stages[1 + kDepth * kStagesPerBlock]);
      activations.sync_from_device("m_out", (size_t)tokens * D * 2);
      out.embeddings.assign(activations.ptr<uint16_t>("m_out"), activations.ptr<uint16_t>("m_out") + (size_t)tokens * D);
      // M-RoPE of an image token: t 0, (h, w) its merge block (Qwen3-VL get_rope_index)
      out.positions.resize((size_t)tokens * 3);
      for (int token = 0; token < tokens; ++token) {
        out.positions[(size_t)token * 3] = 0;
        out.positions[(size_t)token * 3 + 1] = token / (grid_w / kMerge);
        out.positions[(size_t)token * 3 + 2] = token % (grid_w / kMerge);
      }
    }
    out.ms = std::chrono::duration<double, std::milli>(clock::now() - start).count();
    return out;
  }

  /// The runlists of an image of `patches` patches (the tests too): the row count that holds it and the key block
  /// count of its attention. Throws for more patches than the largest row count.
  const std::vector<npu_utils::npu_runlist *> &stages_for(int patches) const {
    const auto fit = std::find_if(row_counts.begin(), row_counts.end(), [&](int rows) { return rows >= patches; });
    if (fit == row_counts.end())
      throw std::invalid_argument(
          std::format("qwen3_6_moe_vision: {} patches, more than the {} rows built", patches, row_counts.back()));
    return runlists.at({*fit, vision_attn_row::key_blocks(patches)});
  }

  /// out = bf16((x - mean) / sqrt(var + eps) weight + bias) over 1152, fp32 sums (the old engine's layernorm).
  static void layer_norm(const uint16_t *x, const uint16_t *weight, const uint16_t *bias, uint16_t *out) {
    float sum = 0, square_sum = 0;
#pragma omp simd reduction(+ : sum)
    for (int i = 0; i < kHidden; ++i)
      sum += q4kc::bf16_to_float(x[i]);
    const float mean = sum / kHidden;
#pragma omp simd reduction(+ : square_sum)
    for (int i = 0; i < kHidden; ++i)
      square_sum += (q4kc::bf16_to_float(x[i]) - mean) * (q4kc::bf16_to_float(x[i]) - mean);
    const float inverse_std = 1.0f / std::sqrt(square_sum / kHidden + qwen3_5_spec::vision::layer_norm_eps);
#pragma omp simd
    for (int i = 0; i < kHidden; ++i)
      out[i] = q4kc::float_to_bf16((q4kc::bf16_to_float(x[i]) - mean) * inverse_std * q4kc::bf16_to_float(weight[i]) +
                                   q4kc::bf16_to_float(bias[i]));
  }

  /// cos | sin of each token's rotary angles, [patches][36] each: d < 18 the
  /// row's, the rest the column's (vision_attn::pack_block ropes q and k with them).
  static void rope_table(int grid_h, int grid_w, std::vector<float> &cosines, std::vector<float> &sines) {
    const int patches = grid_h * grid_w, half = kHeadDim / 2, quarter = half / 2;
    cosines.resize((size_t)patches * half);
    sines.resize((size_t)patches * half);
    for (int token = 0; token < patches; ++token) {
      const int merge_block = token / 4;
      const int row = merge_block / (grid_w / 2) * 2 + token % 4 / 2, column = merge_block % (grid_w / 2) * 2 + token % 2;
      for (int i = 0; i < quarter; ++i) {
        const float inverse_frequency = 1.0f / std::pow(10000.0f, (float)(2 * i) / (float)half); // the tower's theta 1e4
        const float row_angle = (float)row * inverse_frequency, column_angle = (float)column * inverse_frequency;
        cosines[(size_t)token * half + i] = std::cos(row_angle), sines[(size_t)token * half + i] = std::sin(row_angle);
        cosines[(size_t)token * half + quarter + i] = std::cos(column_angle);
        sines[(size_t)token * half + quarter + i] = std::sin(column_angle);
      }
    }
  }

  /// Token `token`'s interpolated learned position (fast_pos_embed_interpolate:
  /// bilinear over the 48 x 48 grid) into position[1152] as fp32 sums of the 4
  /// corners; tokens come in 2 x 2 merge blocks.
  void interpolated_position(int token, int grid_h, int grid_w, float *position) const {
    const int merge_block = token / 4;
    const int row = merge_block / (grid_w / 2) * 2 + token % 4 / 2, column = merge_block % (grid_w / 2) * 2 + token % 2;
    const float grid_row = (float)row * (kPositionSide - 1) / std::max(grid_h - 1, 1);
    const float grid_column = (float)column * (kPositionSide - 1) / std::max(grid_w - 1, 1);
    const int row0 = (int)grid_row, column0 = (int)grid_column;
    const int row1 = std::min(row0 + 1, kPositionSide - 1), column1 = std::min(column0 + 1, kPositionSide - 1);
    const float row_fraction = grid_row - row0, column_fraction = grid_column - column0;
    const int corners[4] = {row0 * kPositionSide + column0, row0 * kPositionSide + column1,
                            row1 * kPositionSide + column0, row1 * kPositionSide + column1};
    const float corner_weights[4] = {(1 - row_fraction) * (1 - column_fraction), (1 - row_fraction) * column_fraction,
                                     row_fraction * (1 - column_fraction), row_fraction * column_fraction};
    std::fill(position, position + kHidden, 0.0f);
    for (int corner = 0; corner < 4; ++corner) {
      const uint16_t *embedding = position_embedding.data() + (size_t)corners[corner] * kHidden;
#pragma omp simd
      for (int column = 0; column < kHidden; ++column)
        position[column] += q4kc::bf16_to_float(embedding[column]) * corner_weights[corner];
    }
  }

  std::vector<int> row_counts;
  std::vector<uint16_t> patch_weight, patch_bias, position_embedding, merger_norm_weight, merger_norm_bias;
  std::vector<std::vector<uint16_t>> block_norms; // [block * 4 + {norm1 weight, bias, norm2 weight, bias}]
  std::vector<arena> weights;                     // [kDepth] blocks, [kDepth] the merger and the patch embedding
  arena activations;
  /// [{rows, key blocks of the attention}]: the patch embedding, [1 + block * kStagesPerBlock + stage], the merger
  std::map<std::pair<int, int>, std::vector<npu_utils::npu_runlist *>> runlists;
  std::vector<uint16_t> hidden; // the residual stream [patches][1152] after the last forward's blocks (tests)
  double load_seconds = 0;
};
