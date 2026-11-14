//===- qwen3_5vl_vision.hpp - the vision tower: an image's tokens ----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One image of S = gh x gw patches (FLM's rows [S][1536], HF's processor order:
// (c, t, ph, pw) in a row, 2 x 2 merge blocks row-major) -> S / 4 embeddings
// [S/4][2048] that replace the image tokens' rows (graph.md section 5v).
// Rows R = S rounded up to 256; one set of apps per R in kRows, an image runs
// on the smallest R that holds it (rows past S: padding, keys past S masked).
//
//   patch embed              vision_mm k1536 (bias)                  NPU
//   + bilinear pos_embed     48 x 48 grid, 4 taps                    host
//   per block (24):
//     norm1                  LayerNorm                               host
//     qkv                    vision_mm k1024 (bias)                  NPU
//     2-D rope + pack        vision_attn::pack_block                 host
//     attention              vision_attn (non-causal)                NPU
//     proj                   vision_mm k1024 (bias)                  NPU
//     residual, norm2        x += proj; LayerNorm                    host
//     fc1 + GELU, fc2        vision_mm k1024 (GELU), k4096           NPU
//     residual               x += fc2                                host
//   merger: LayerNorm, 4 patches -> a row, fc1 + GELU, fc2            host, NPU
//
// The NPU calls are dynamic apps (each loads its program itself), made per R
// against block 0's weights; a block runs them on its own weights BO. The host
// steps between them are why the tower is not one runlist.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "qwen3_5vl_model.hpp"

#include "vision_attn_seq.hpp"
#include "vision_mm_seq.hpp"

#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace qv = qwen3_5vl_spec::vision;

// vision_mm's program shapes: fixed names from another model, K from config/vision_mm.toml
static_assert(vision_mm::kK1536.k == qv::patch_dim && vision_mm::kK4352.k == qv::intermediate_size &&
                  vision_mm::kK4608.k == qv::hidden_size && qv::merge_rows * qv::hidden_size == qv::intermediate_size,
              "config/vision_mm.toml: a K is not the model's");
static_assert(vision_attn::HEADS == qv::num_heads && vision_attn::HEAD_DIM == qv::head_dim,
              "config/vision_attn.toml: a number is not the model's");

class qwen3_5vl_vision {
public:
  /// The row counts an image runs on (each a set of apps); the largest is the most patches an image may have.
  static constexpr std::array<int, 5> kRows = {256, 512, 1024, 2048, 4096};
  static constexpr int kMaxRows = kRows.back();
  static constexpr unsigned kWeights = 0, kActivations = 1; // a projection call's buffers

  qwen3_5vl_vision(qwen3_5vl_model &model, const std::string &vision_path) : model(model) {
    const q4nx_file file(vision_path);
    const std::string prefix = "model.visual.";
    auto host = [&](const std::string &name, size_t count) {
      std::vector<uint16_t> out(count);
      file.read(prefix + name, out.data(), count * 2);
      return out;
    };
    // a projection: q4nx blocks [N/64][K/512][64][512] + bias -> vision_mm's stream order in `into`.`part`
    auto project = [&](arena &into, const char *part, const std::string &name, const vision_mm::Shape &shape, int N,
                       bool gelu) {
      const std::vector<uint16_t> w = host(name + ".weight", (size_t)N * shape.k), bias = host(name + ".bias", N);
      vision_mm::pack_weights(shape, into.ptr(part), w.data(), bias.data(), N, N, gelu, 512);
    };
    patch.reserve("proj", vision_mm::weight_bytes(vision_mm::kK1536, qv::hidden_size));
    patch.allocate(model.device, false);
    project(patch, "proj", "patch_embed.proj", vision_mm::kK1536, qv::hidden_size, false);
    patch.sync_to_device();
    pos_embed = host("pos_embed.weight", (size_t)qv::num_position_embeddings * qv::hidden_size);
    blocks.resize(qv::depth);
    norms.resize(qv::depth);
    for (int block = 0; block < qv::depth; ++block) {
      arena &weights = blocks[block];
      weights.reserve("qkv", vision_mm::weight_bytes(vision_mm::kK4608, 3 * qv::hidden_size));
      weights.reserve("proj", vision_mm::weight_bytes(vision_mm::kK4608, qv::hidden_size));
      weights.reserve("fc1", vision_mm::weight_bytes(vision_mm::kK4608, qv::intermediate_size));
      weights.reserve("fc2", vision_mm::weight_bytes(vision_mm::kK4352, qv::hidden_size));
      weights.allocate(model.device, false);
      const std::string at = "blocks." + std::to_string(block) + ".";
      project(weights, "qkv", at + "attn.qkv", vision_mm::kK4608, 3 * qv::hidden_size, false);
      project(weights, "proj", at + "attn.proj", vision_mm::kK4608, qv::hidden_size, false);
      project(weights, "fc1", at + "mlp.linear_fc1", vision_mm::kK4608, qv::intermediate_size, true);
      project(weights, "fc2", at + "mlp.linear_fc2", vision_mm::kK4352, qv::hidden_size, false);
      weights.sync_to_device();
      for (const char *norm : {"norm1", "norm2"})
        for (const char *what : {"weight", "bias"})
          norms[block].push_back(host(at + norm + "." + what, qv::hidden_size));
    }
    merger.reserve("fc1", vision_mm::weight_bytes(vision_mm::kK4352, qv::intermediate_size));
    merger.reserve("fc2", vision_mm::weight_bytes(vision_mm::kK4352, qv::out_hidden_size));
    merger.allocate(model.device, false);
    project(merger, "fc1", "merger.linear_fc1", vision_mm::kK4352, qv::intermediate_size, true); // HF: erf-GELU; the op's tanh form is within 1e-3
    project(merger, "fc2", "merger.linear_fc2", vision_mm::kK4352, qv::out_hidden_size, false);
    merger.sync_to_device();
    merger_norm = {host("merger.norm.weight", qv::hidden_size), host("merger.norm.bias", qv::hidden_size)};

    const size_t rows = kMaxRows, merged = vision_mm::padded_rows(vision_mm::kK4352, kMaxRows / qv::merge_rows);
    activations.reserve("pixels", rows * qv::patch_dim * 2);
    activations.reserve("ln", rows * qv::hidden_size * 2);
    activations.reserve("qkv", rows * 3 * qv::hidden_size * 2);
    activations.reserve("q", vision_attn::q_bytes(kMaxRows));
    activations.reserve("kv", vision_attn::kv_bytes(kMaxRows));
    activations.reserve("attn", rows * qv::hidden_size * 2);
    activations.reserve("y", rows * qv::hidden_size * 2); // patch embed, proj and fc2 out
    activations.reserve("fc", rows * qv::intermediate_size * 2);
    activations.reserve("merged", merged * qv::intermediate_size * 2);
    activations.reserve("merger_fc", merged * qv::intermediate_size * 2);
    activations.reserve("out", merged * qv::out_hidden_size * 2);
    activations.allocate(model.device); // zero: padding rows read are finite
  }

  /// Every R's dynamic apps, on the model's (new) npu manager before its build().
  void build() {
    apps.clear();
    auto activation = [&](const char *part) { return activations.bind(kActivations, part); };
    auto create = [&](std::unique_ptr<npu_utils::npu_metadata> meta) {
      return model.npu->create_dynamic_app(std::move(meta));
    };
    const arena &block = blocks[0];
    for (int R : kRows) {
      const int merged = R / qv::merge_rows;
      apps.emplace(R, std::vector<npu_utils::npu_app>{
          // 1 patch embed (+ bias)
          create(std::make_unique<vision_mm::metadata>(vision_mm::kK1536, R, qv::hidden_size,
                                                       activation("pixels"), patch.bind(kWeights, "proj"), activation("y"))),
          // b2 qkv (+ bias)
          create(std::make_unique<vision_mm::metadata>(vision_mm::kK4608, R, 3 * qv::hidden_size, activation("ln"),
                                                       block.bind(kWeights, "qkv"), activation("qkv"))),
          // b4 attention, non-causal (its buffers only: the activations as buffer 0)
          create(std::make_unique<vision_attn::metadata>(R, activations.bind(0, "q"), activations.bind(0, "kv"),
                                                         activations.bind(0, "attn"), qv::hidden_size)),
          // b5 proj (+ bias)
          create(std::make_unique<vision_mm::metadata>(vision_mm::kK4608, R, qv::hidden_size, activation("attn"),
                                                       block.bind(kWeights, "proj"), activation("y"))),
          // b7 fc1 + bias + GELU
          create(std::make_unique<vision_mm::metadata>(vision_mm::kK4608, R, qv::intermediate_size, activation("ln"),
                                                       block.bind(kWeights, "fc1"), activation("fc"))),
          // b8 fc2 + bias
          create(std::make_unique<vision_mm::metadata>(vision_mm::kK4352, R, qv::hidden_size, activation("fc"),
                                                       block.bind(kWeights, "fc2"), activation("y"))),
          // m2 merger fc1 + bias + GELU
          create(std::make_unique<vision_mm::metadata>(vision_mm::kK4352, merged, qv::intermediate_size,
                                                       activation("merged"), merger.bind(kWeights, "fc1"),
                                                       activation("merger_fc"))),
          // m3 merger fc2 + bias
          create(std::make_unique<vision_mm::metadata>(vision_mm::kK4352, merged, qv::out_hidden_size,
                                                       activation("merger_fc"), merger.bind(kWeights, "fc2"),
                                                       activation("out")))});
    }
  }

  /// The tokens of one image: `pixels` [gh * gw][1536] bf16 -> `out` [gh * gw / 4][2048] bf16.
  void forward(const uint16_t *pixels, int gh, int gw, uint16_t *out) {
    const int S = gh * gw, merge = qv::spatial_merge_size;
    if (gh % merge || gw % merge || S <= 0 || S > kMaxRows)
      throw std::invalid_argument("vision: an image of " + std::to_string(gh) + " x " + std::to_string(gw) +
                                  " patches (at most " + std::to_string(kMaxRows) + ", even sides)");
    int R = kRows[0];
    while (R < S)
      R *= 2;
    const std::vector<npu_utils::npu_app> &app = apps.at(R);
    enum { kPatch, kQkv, kAttn, kProj, kFc1, kFc2, kMergerFc1, kMergerFc2 };
    npu_utils::npu_dynamic_list &list = model.npu->dynamic_list();
    auto run = [&](std::initializer_list<std::pair<int, arena *>> calls) {
      list.clear();
      for (const auto &[index, weights] : calls)
        list.add(app[index], weights ? std::vector<xrt::bo>{weights->bo(), activations.bo()}
                                     : std::vector<xrt::bo>{activations.bo()});
      list.execute();
      list.wait();
    };
    constexpr int H = qv::hidden_size;
    const auto start = std::chrono::steady_clock::now();

    // patch (h, w) in merge-block order, as the rows come
    std::vector<int> ph(S), pw(S);
    for (int index = 0; index < S; ++index) {
      const int block = index / qv::merge_rows, in_block = index % qv::merge_rows;
      ph[index] = block / (gw / merge) * merge + in_block / merge;
      pw[index] = block % (gw / merge) * merge + in_block % merge;
    }
    // 1 patch embed
    std::memcpy(activations.ptr("pixels"), pixels, (size_t)S * qv::patch_dim * 2);
    std::memset(activations.ptr("pixels") + (size_t)S * qv::patch_dim * 2, 0, (size_t)(R - S) * qv::patch_dim * 2);
    activations.sync_to_device("pixels", (size_t)R * qv::patch_dim * 2);
    run({{kPatch, &patch}});
    activations.sync_from_device("y", (size_t)S * H * 2);
    // 2 + pos_embed: bilinear over the 48 x 48 grid (HF fast_pos_embed_interpolate, bf16 taps and sums)
    std::vector<float> x((size_t)S * H);
    {
      auto linspace = [](int i, int steps) { // torch.linspace(0, side - 1, steps)[i] in fp32
        const float end = (float)(qv::grid_side - 1);
        if (steps == 1)
          return 0.0f;
        const float step = end / (float)(steps - 1);
        return i < steps / 2 ? step * (float)i : end - step * (float)(steps - 1 - i);
      };
      const uint16_t *y = activations.ptr<uint16_t>("y");
#pragma omp parallel for
      for (int index = 0; index < S; ++index) {
        const float fh = linspace(ph[index], gh), fw = linspace(pw[index], gw);
        const int h0 = (int)fh, w0 = (int)fw, h1 = std::min(h0 + 1, qv::grid_side - 1),
                  w1 = std::min(w0 + 1, qv::grid_side - 1);
        const float dh = fh - (float)h0, dw = fw - (float)w0;
        const int tap[4] = {h0 * qv::grid_side + w0, h0 * qv::grid_side + w1, h1 * qv::grid_side + w0,
                            h1 * qv::grid_side + w1};
        const float weight[4] = {bf((1 - dh) * (1 - dw)), bf((1 - dh) * dw), bf(dh * (1 - dw)), bf(dh * dw)};
        for (int c = 0; c < H; ++c) {
          float sum = 0;
          for (int t = 0; t < 4; ++t)
            sum = bf(sum + bf(q4kc::bf16_to_float(pos_embed[(size_t)tap[t] * H + c]) * weight[t]));
          x[(size_t)index * H + c] = bf(q4kc::bf16_to_float(y[(size_t)index * H + c]) + sum);
        }
      }
    }
    // 3 rope cos / sin [S][32] = [16 h-frequencies | 16 w-frequencies], fp32
    constexpr int F = qv::head_dim / 4; // 16 frequencies an axis
    std::vector<float> cs((size_t)S * 2 * F), sn((size_t)S * 2 * F);
    for (int index = 0; index < S; ++index)
      for (int j = 0; j < F; ++j) {
        const float inv_freq = 1.0f / std::pow(qv::rope_theta, (float)(2 * j) / (2 * F));
        const float angle_h = (float)ph[index] * inv_freq, angle_w = (float)pw[index] * inv_freq;
        cs[(size_t)index * 2 * F + j] = (float)std::cos((double)angle_h);
        sn[(size_t)index * 2 * F + j] = (float)std::sin((double)angle_h);
        cs[(size_t)index * 2 * F + F + j] = (float)std::cos((double)angle_w);
        sn[(size_t)index * 2 * F + F + j] = (float)std::sin((double)angle_w);
      }

    // a LayerNorm of x's S rows (fp32, eps 1e-6) into `part`, bf16 rows of `row` values from `column` on
    auto layer_norm = [&](const std::vector<uint16_t> &w, const std::vector<uint16_t> &b, const char *part, int row,
                          int rows_per) {
      uint16_t *dst = activations.ptr<uint16_t>(part);
#pragma omp parallel for
      for (int index = 0; index < S; ++index) {
        const float *v = x.data() + (size_t)index * H;
        float mean = 0, var = 0;
        for (int c = 0; c < H; ++c)
          mean += v[c];
        mean /= H;
        for (int c = 0; c < H; ++c)
          var += (v[c] - mean) * (v[c] - mean);
        const float inv = 1.0f / std::sqrt(var / H + qv::layer_norm_eps);
        uint16_t *o = dst + (size_t)(index / rows_per) * row + (size_t)(index % rows_per) * H;
        for (int c = 0; c < H; ++c)
          o[c] = q4kc::float_to_bf16((v[c] - mean) * inv * q4kc::bf16_to_float(w[c]) + q4kc::bf16_to_float(b[c]));
      }
    };
    // x += y (bf16 round after the add, as the reference)
    auto residual = [&]() {
      activations.sync_from_device("y", (size_t)S * H * 2);
      const uint16_t *y = activations.ptr<uint16_t>("y");
#pragma omp parallel for
      for (int index = 0; index < S * H; ++index)
        x[index] = bf(x[index] + q4kc::bf16_to_float(y[index]));
    };

    for (int block = 0; block < qv::depth; ++block) {
      arena *weights = &blocks[block];
      const std::vector<std::vector<uint16_t>> &norm = norms[block]; // norm1 w, b, norm2 w, b
      // b1 norm1, b2 qkv
      layer_norm(norm[0], norm[1], "ln", H, 1);
      activations.sync_to_device("ln", (size_t)S * H * 2);
      run({{kQkv, weights}});
      activations.sync_from_device("qkv", (size_t)S * 3 * H * 2);
      // b3 rope on q, k and the op's packing
      const uint16_t *qkv = activations.ptr<uint16_t>("qkv");
      uint8_t *q_buf = activations.ptr("q"), *kv_buf = activations.ptr("kv");
#pragma omp parallel for
      for (int head = 0; head < qv::num_heads; ++head)
        for (int b = 0; b < R / vision_attn::BLK; ++b)
          vision_attn::pack_block(S, R, head, b, qkv, 3 * H, 0, H, 2 * H, cs.data(), sn.data(), q_buf, kv_buf);
      activations.sync_to_device("q", vision_attn::q_bytes(R));
      activations.sync_to_device("kv", vision_attn::kv_bytes(R));
      // b4 attention, b5 proj
      run({{kAttn, nullptr}, {kProj, weights}});
      // b6 residual, norm2; b7 fc1 + GELU, b8 fc2; b9 residual
      residual();
      layer_norm(norm[2], norm[3], "ln", H, 1);
      activations.sync_to_device("ln", (size_t)S * H * 2);
      run({{kFc1, weights}, {kFc2, weights}});
      residual();
    }
    // m1 merger LayerNorm per patch, 4 patches a row; m2 fc1 + GELU, m3 fc2
    layer_norm(merger_norm[0], merger_norm[1], "merged", qv::merge_rows * H, qv::merge_rows);
    activations.sync_to_device("merged", (size_t)S * H * 2);
    run({{kMergerFc1, &merger}, {kMergerFc2, &merger}});
    activations.sync_from_device("out", (size_t)S / qv::merge_rows * qv::out_hidden_size * 2);
    std::memcpy(out, activations.ptr("out"), (size_t)S / qv::merge_rows * qv::out_hidden_size * 2);
    last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  }

  qwen3_5vl_model &model;
  arena patch, merger, activations;
  std::vector<arena> blocks;                          // [depth]: qkv, proj, fc1, fc2
  std::vector<std::vector<std::vector<uint16_t>>> norms; // [depth]: norm1 w, b, norm2 w, b (host)
  std::array<std::vector<uint16_t>, 2> merger_norm;
  std::vector<uint16_t> pos_embed;                    // [2304][1024] bf16 (host)
  std::map<int, std::vector<npu_utils::npu_app>> apps; // [R]: build()'s, in the order forward() names them
  double last_ms = 0;                                 // the last image's tower

private:
  static float bf(float value) { return q4kc::bf16_to_float(q4kc::float_to_bf16(value)); }
};
