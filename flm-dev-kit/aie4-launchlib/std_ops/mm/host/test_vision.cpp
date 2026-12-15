//===- test_vision.cpp - the whole vision tower on the engine's header -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//   test_vision.exe --package DIR [--tower WxH,..] [--ppm FILE] [--iters N] [--full-ref 1] [--rows R,..] [--stress N]
//
// No model file: the weights are random. --tower and --ppm give the engine's tower a
// vision_weight.q4nx of random bf16 in the system temp folder (every tensor it
// reads, in the converter's layouts), removed at the end. With no option: --tower 256x256.
//
// --tower WxH: a synthetic WxH image (and --ppm, a real one) preprocessed as FLM does
//              (smart_resize to multiples of 32, bilinear here, (x / 255 - 0.5) / 0.5),
//              through engine/qwen3_6_moe_vision.hpp (ops mm and vision_attn, program vision_attn_row): the embedding, blocks 0 and 1 against a
//              CPU fp32 reference fed the NPU's stream, the merger against the CPU from the
//              NPU's last stream, ms per image; --full-ref 1 also the whole tower on
//              the CPU (slow above ~1000 patches); --rows: more row counts to build (ELF size, build time);
//              --stress N: then the last image's runlists (no CPU work between) N times over: the hang check
//
// Each projection alone (each L, K, N, bias, activation): test_mm.cpp. The tests of the 26 static programs (mm_xr*, replaced by the run-time
// images on 2026-11-13) are in deprecated/mm_static/host/ (removed in 01b1d046a, git history).
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "npu_utils/npu_utils.hpp"
#include "qwen3_6_moe_vision.hpp" // the engine's tower: it includes mm_seq.hpp and vision_attn_seq.hpp

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

using bf16_t = uint16_t;
static float bf(uint16_t h) { return cpux::from_bf16(h); }
static uint16_t tobf(float f) { return cpux::to_bf16(f); }

static std::vector<int> ints(const std::string &list, char sep = ',') {
  std::vector<int> v;
  std::stringstream ss(list);
  for (std::string s; std::getline(ss, s, sep);)
    if (!s.empty())
      v.push_back(std::stoi(s));
  return v;
}

/// (rel L2, max |a - b| / rms(b), NaNs) of a against b over n values.
struct err {
  double rel = 0, max_rms = 0;
  size_t nan = 0;
};
static err compare(const uint16_t *a, const uint16_t *b, size_t n, size_t stride = 0, size_t width = 0) {
  double num = 0, den = 0, mx = 0;
  err e;
  for (size_t i = 0; i < n; ++i) {
    const size_t at = stride ? i / width * stride + i % width : i;
    const double x = bf(a[at]), y = bf(b[at]);
    if (!std::isfinite(x)) {
      e.nan++;
      continue;
    }
    num += (x - y) * (x - y);
    den += y * y;
    mx = std::max(mx, std::fabs(x - y));
  }
  e.rel = std::sqrt(num / std::max(den, 1e-30));
  e.max_rms = mx / std::sqrt(std::max(den / n, 1e-30));
  return e;
}

/// y[L][N] = bf16(act(x[L][K] W[N][K]^T + b)) in fp32, rows `rows` only (all when empty).
static void cpu_mm(const uint16_t *x, size_t x_stride, int L, int K, const float *W, const float *b, int N, bool g,
                   uint16_t *y, size_t y_stride, const std::vector<int> &rows = {}, float *yf = nullptr) {
  std::vector<int> rs = rows;
  if (rs.empty())
    for (int t = 0; t < L; ++t)
      rs.push_back(t);
#pragma omp parallel for num_threads(CPU_THREADS) schedule(dynamic, 4)
  for (size_t i = 0; i < rs.size(); ++i) {
    const int t = rs[i];
    std::vector<float> xf(K);
    for (int k = 0; k < K; ++k)
      xf[k] = bf(x[(size_t)t * x_stride + k]);
    for (int n = 0; n < N; ++n) {
      const float *wr = W + (size_t)n * K;
      float s = 0;
#pragma omp simd reduction(+ : s)
      for (int k = 0; k < K; ++k)
        s += xf[k] * wr[k];
      s += b[n];
      // GELU, tanh form
      const float v = g ? (float)(0.5 * s * (1 + std::tanh(0.7978845608028654 * (s + 0.044715 * s * s * s)))) : s;
      y[(size_t)t * y_stride + n] = tobf(v);
      if (yf)
        yf[(size_t)t * y_stride + n] = v;
    }
  }
}

/// out[t][72 h + d] = bf16(softmax(q k^T / sqrt(72)) v) per head, fp64, rows `rows`; row r of
/// `qkv` is q | k | v (1152 each, stride `stride`).
static void cpu_attn(const uint16_t *qkv, size_t stride, int S, uint16_t *out, size_t o_stride,
                     const std::vector<int> &rows) {
  constexpr int VD = qwen3_6_moe_vision::kHidden, HD = qwen3_6_moe_vision::kHeadDim;
  const int R = (int)rows.size(); // a plain bound: MSVC's collapse takes no call
#pragma omp parallel for num_threads(CPU_THREADS) schedule(dynamic, 1) collapse(2)
  for (int h = 0; h < qwen3_6_moe_vision::kHeads; ++h)
    for (int i = 0; i < R; ++i) {
      const int t = rows[i];
      std::vector<double> p(S);
      double m = -1e300, l = 0;
      for (int j = 0; j < S; ++j) {
        double s = 0;
        for (int d = 0; d < HD; ++d)
          s += (double)bf(qkv[(size_t)t * stride + h * HD + d]) * bf(qkv[(size_t)j * stride + VD + h * HD + d]);
        p[j] = s / std::sqrt((double)HD);
        m = std::max(m, p[j]);
      }
      for (int j = 0; j < S; ++j)
        l += (p[j] = std::exp(p[j] - m));
      for (int d = 0; d < HD; ++d) {
        double y = 0;
        for (int j = 0; j < S; ++j)
          y += p[j] * bf(qkv[(size_t)j * stride + 2 * VD + h * HD + d]);
        out[(size_t)t * o_stride + h * HD + d] = tobf((float)(y / l));
      }
    }
}

/// A vision_weight.q4nx at `path` (safetensors layout) of random bf16: every tensor
/// that engine/qwen3_6_moe_vision.hpp reads. A projection is [N/64][K/256][64][256]
/// with K its k rounded up to 256, the padding 0, as the converter writes it.
static void write_random_vision_weights(const std::string &path) {
  using V = qwen3_6_moe_vision;
  constexpr int VD = V::kHidden, IR = V::kIntermediate, MD = V::kMergedDim;
  struct tensor {
    std::string name;
    size_t count;
    int n, k, N; // a projection: n x k real values in N padded columns; else n = 0
    float mean, sd;
  };
  std::vector<tensor> ts;
  const std::string pre = "model.visual.";
  auto vec = [&](const std::string &name, size_t count, float mean, float sd) { ts.push_back({name, count, 0, 0, 0, mean, sd}); };
  auto projection = [&](const std::string &name, int n, int k, int N) {
    const int K = (k + 255) / 256 * 256;
    ts.push_back({name + ".weight", (size_t)N * K, n, k, N, 0, 1.0f / std::sqrt((float)k)});
    vec(name + ".bias", n, 0, 0.5f);
  };
  vec(pre + "patch_embed.proj.weight", (size_t)VD * V::kPatchInput, 0, 1.0f / std::sqrt((float)V::kPatchInput));
  vec(pre + "patch_embed.proj.bias", VD, 0, 0.5f);
  vec(pre + "pos_embed.weight", (size_t)V::kPositionSide * V::kPositionSide * VD, 0, 0.5f);
  for (int b = 0; b < V::kDepth; ++b) {
    const std::string bp = std::format("{}blocks.{}.", pre, b);
    for (const char *norm : {"norm1", "norm2"}) {
      vec(bp + norm + ".weight", VD, 1, 0.1f);
      vec(bp + norm + ".bias", VD, 0, 0.1f);
    }
    projection(bp + "attn.qkv", 3 * VD, VD, V::kQkvPadded);
    projection(bp + "attn.proj", VD, VD, V::kHiddenPadded);
    projection(bp + "mlp.linear_fc1", IR, VD, V::kIntermediatePadded);
    projection(bp + "mlp.linear_fc2", VD, IR, V::kHiddenPadded);
  }
  vec(pre + "merger.norm.weight", VD, 1, 0.1f);
  vec(pre + "merger.norm.bias", VD, 0, 0.1f);
  projection(pre + "merger.linear_fc1", MD, MD, MD);
  projection(pre + "merger.linear_fc2", D, MD, D);

  nlohmann::ordered_json header;
  uint64_t at = 0;
  for (const tensor &t : ts) {
    header[t.name] = {{"dtype", "BF16"}, {"shape", {t.count}}, {"data_offsets", {at, at + 2 * t.count}}};
    at += 2 * t.count;
  }
  const std::string text = header.dump();
  const uint64_t n = text.size();
  std::ofstream f(path, std::ios::binary);
  f.write((const char *)&n, 8);
  f.write(text.data(), (std::streamsize)n);
  for (size_t i = 0; i < ts.size(); ++i) {
    const tensor &t = ts[i];
    // uniform with the tensor's mean and sd, a splitmix64 stream a row (fast, repeatable)
    std::vector<uint16_t> data(t.count, 0);
    const size_t rows = t.n ? (size_t)t.n : 1, cols = t.n ? (size_t)t.k : t.count;
    const int K = (t.k + 255) / 256 * 256;
#pragma omp parallel for num_threads(CPU_THREADS)
    for (size_t r = 0; r < rows; ++r) {
      uint64_t z = (i << 32) + r * 0x9E3779B97F4A7C15ull;
      for (size_t c = 0; c < cols; ++c) {
        z += 0x9E3779B97F4A7C15ull;
        uint64_t v = z;
        v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
        v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
        v ^= v >> 31;
        const float u = (float)(v >> 40) / (float)(1ull << 24) * 2 - 1; // [-1, 1)
        const uint16_t x = tobf(t.mean + t.sd * 1.7320508f * u);
        if (t.n)
          data[(((size_t)(r / 64) * (K / 256) + c / 256) * 64 + r % 64) * 256 + c % 256] = x;
        else
          data[c] = x;
      }
    }
    f.write((const char *)data.data(), (std::streamsize)(2 * t.count));
  }
  if (!f)
    throw std::runtime_error("cannot write " + path);
}

int main(int argc, char **argv) {
  std::string package, ppm, tower_list, rows_list;
  int iters = 10;
  bool full_ref = false;
  int stress = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--tower") tower_list = argv[i + 1];
    else if (o == "--rows") rows_list = argv[i + 1];
    else if (o == "--ppm") ppm = argv[i + 1];
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
    else if (o == "--stress") stress = std::atoi(argv[i + 1]);
    else if (o == "--full-ref") full_ref = std::atoi(argv[i + 1]);
  }
  if (tower_list.empty() && ppm.empty()) // `make test`: the engine's tower
    tower_list = "256x256";
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  int fails = 0;

  // -- the tower: images, their preprocessing as FLM's --------------------------------
  struct picture {
    std::string name;
    int width, height;
    std::vector<uint8_t> rgb; // HWC
  };
  std::vector<picture> pics;
  for (const std::string &wh : [&] {
         std::vector<std::string> v;
         std::stringstream ss(tower_list);
         for (std::string s; std::getline(ss, s, ',');)
           if (!s.empty())
             v.push_back(s);
         return v;
       }()) {
    const std::vector<int> d = ints(wh, 'x');
    picture p{"synthetic " + wh, d.at(0), d.at(1), {}};
    p.rgb.resize((size_t)p.width * p.height * 3);
    for (int y = 0; y < p.height; ++y)
      for (int x = 0; x < p.width; ++x) { // gradients, a ring and a checker: some structure at every scale
        const double r = std::hypot(x - p.width / 2.0, y - p.height / 2.0);
        p.rgb[((size_t)y * p.width + x) * 3 + 0] = (uint8_t)(255.0 * x / p.width);
        p.rgb[((size_t)y * p.width + x) * 3 + 1] = (uint8_t)(127.5 + 127.5 * std::sin(r / 9.0));
        p.rgb[((size_t)y * p.width + x) * 3 + 2] = ((x / 24 + y / 24) % 2) ? 220 : 30;
      }
    pics.push_back(std::move(p));
  }
  if (!ppm.empty()) {
    std::ifstream f(ppm, std::ios::binary);
    std::string magic;
    int maxv = 0;
    picture p{ppm, 0, 0, {}};
    f >> magic >> p.width >> p.height >> maxv;
    f.get();
    if (magic != "P6" || maxv != 255)
      throw std::runtime_error(ppm + ": not a binary 8-bit PPM");
    p.rgb.resize((size_t)p.width * p.height * 3);
    f.read((char *)p.rgb.data(), (std::streamsize)p.rgb.size());
    pics.push_back(std::move(p));
  }
  struct prepared {
    int gh, gw;
    std::vector<uint16_t> px; // [S][1536]
  };
  std::vector<prepared> preps;
  for (const picture &p : pics) {
    // smart_resize (factor 32, 65536 .. 16777216 pixels), then bilinear (FLM: bicubic antialias)
    constexpr int f = 32;
    int hb = (int)std::lround((double)p.height / f) * f, wb = (int)std::lround((double)p.width / f) * f;
    if ((long long)hb * wb > 16777216) {
      const double beta = std::sqrt((double)p.height * p.width / 16777216);
      hb = std::max(f, (int)std::floor(p.height / beta / f) * f), wb = std::max(f, (int)std::floor(p.width / beta / f) * f);
    } else if ((long long)hb * wb < 65536) {
      const double beta = std::sqrt(65536.0 / ((double)p.height * p.width));
      hb = (int)std::ceil(p.height * beta / f) * f, wb = (int)std::ceil(p.width * beta / f) * f;
    }
    std::vector<float> img((size_t)3 * hb * wb); // CHW, normalized
    for (int y = 0; y < hb; ++y)
      for (int x = 0; x < wb; ++x) {
        const double sy = std::clamp((y + 0.5) * p.height / hb - 0.5, 0.0, p.height - 1.0);
        const double sx = std::clamp((x + 0.5) * p.width / wb - 0.5, 0.0, p.width - 1.0);
        const int y0 = (int)sy, x0 = (int)sx, y1 = std::min(y0 + 1, p.height - 1), x1 = std::min(x0 + 1, p.width - 1);
        const double fy = sy - y0, fx = sx - x0;
        for (int c = 0; c < 3; ++c) {
          auto at = [&](int yy, int xx) { return (double)p.rgb[((size_t)yy * p.width + xx) * 3 + c]; };
          const double v = (1 - fy) * ((1 - fx) * at(y0, x0) + fx * at(y0, x1)) + fy * ((1 - fx) * at(y1, x0) + fx * at(y1, x1));
          img[((size_t)c * hb + y) * wb + x] = (float)((std::round(v) / 255.0 - 0.5) / 0.5);
        }
      }
    prepared pr{hb / 16, wb / 16, {}};
    pr.px.resize((size_t)pr.gh * pr.gw * qwen3_6_moe_vision::kPatchInput);
    // patches in 2 x 2 merge-block order, each [c][t][16][16] (both frames the image)
    size_t o = 0;
    for (int bh = 0; bh < pr.gh / 2; ++bh)
      for (int bw = 0; bw < pr.gw / 2; ++bw)
        for (int mh = 0; mh < 2; ++mh)
          for (int mw = 0; mw < 2; ++mw)
            for (int c = 0; c < 3; ++c)
              for (int t = 0; t < 2; ++t)
                for (int py = 0; py < 16; ++py)
                  for (int px = 0; px < 16; ++px)
                    pr.px[o++] = tobf(img[((size_t)c * hb + (bh * 2 + mh) * 16 + py) * wb + (bw * 2 + mw) * 16 + px]);
    std::printf("image %s: %d x %d -> %d x %d px, %d x %d patches (%d)\n", p.name.c_str(), p.width, p.height, wb, hb,
                pr.gw, pr.gh, pr.gh * pr.gw);
    preps.push_back(std::move(pr));
  }
  std::unique_ptr<qwen3_6_moe_vision> tower;
  // the random weights' file, removed at the end (also on an exception)
  struct temp_file {
    std::string path;
    ~temp_file() {
      if (!path.empty())
        std::filesystem::remove(path);
    }
  } weights_file;
  if (!preps.empty()) {
    weights_file.path = (std::filesystem::temp_directory_path() / std::format("test_vision_{}.q4nx", ::getpid())).string();
    const auto t0 = std::chrono::steady_clock::now();
    write_random_vision_weights(weights_file.path);
    std::printf("random vision_weight.q4nx written in %.1f s\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::vector<int> rows = ints(rows_list);
    for (const prepared &p : preps)
      if (std::find(rows.begin(), rows.end(), vision_attn_row::padded_rows(p.gh * p.gw)) == rows.end())
        rows.push_back(vision_attn_row::padded_rows(p.gh * p.gw));
    tower = std::make_unique<qwen3_6_moe_vision>(device, weights_file.path, rows);
    tower->build(npu);
    std::printf("vision_weight.q4nx loaded in %.1f s\n", tower->load_seconds);
  }

  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(),
              npu.build_ms());

  if (tower) {
    // the CPU reference's weights: fp32 [n][k] of the q4nx blocks, and the biases
    q4nx_file f(weights_file.path);
    struct ref_w {
      std::vector<float> W, b;
    };
    auto load = [&](const std::string &name, int n, int k, int K) {
      ref_w r;
      const std::vector<uint16_t> blocks = f.vec<uint16_t>(name + ".weight"), b = f.vec<uint16_t>(name + ".bias");
      r.W.resize((size_t)n * k);
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < k; ++j)
          r.W[(size_t)i * k + j] = bf(blocks[(((size_t)(i / 64) * (K / 256) + j / 256) * 64 + i % 64) * 256 + j % 256]);
      for (int i = 0; i < n; ++i)
        r.b.push_back(bf(b[i]));
      return r;
    };
    constexpr int VD = qwen3_6_moe_vision::kHidden, IR = qwen3_6_moe_vision::kIntermediate, MD = qwen3_6_moe_vision::kMergedDim;
    // block l on the CPU: h (bf16 [S][1152]) in place, the old engine's rounding points
    auto cpu_block = [&](int l, int S, int gh, int gw, std::vector<uint16_t> &h) {
      const std::string pre = std::format("model.visual.blocks.{}.", l);
      const ref_w qkv = load(pre + "attn.qkv", 3 * VD, VD, 1280), proj = load(pre + "attn.proj", VD, VD, 1280);
      const ref_w fc1 = load(pre + "mlp.linear_fc1", IR, VD, 1280), fc2 = load(pre + "mlp.linear_fc2", VD, IR, 4352);
      const std::vector<uint16_t> *nm = &tower->block_norms[(size_t)l * 4];
      std::vector<uint16_t> x((size_t)S * VD), q((size_t)S * 3 * VD), att((size_t)S * VD), y((size_t)S * VD),
          hid((size_t)S * IR);
      std::vector<int> all(S);
      for (int t = 0; t < S; ++t)
        all[t] = t;
      std::vector<float> cs, sn;
      qwen3_6_moe_vision::rope_table(gh, gw, cs, sn);
      for (int t = 0; t < S; ++t)
        qwen3_6_moe_vision::layer_norm(h.data() + (size_t)t * VD, nm[0].data(), nm[1].data(), x.data() + (size_t)t * VD);
      cpu_mm(x.data(), VD, S, VD, qkv.W.data(), qkv.b.data(), 3 * VD, false, q.data(), 3 * VD);
      for (int t = 0; t < S; ++t) // rotate-half over each head's 72, q and k
        for (int part = 0; part < 2; ++part)
          for (int hh = 0; hh < qwen3_6_moe_vision::kHeads; ++hh) {
            uint16_t *xr = q.data() + (size_t)t * 3 * VD + part * VD + hh * 72;
            const float *c = cs.data() + (size_t)t * 36, *sn_ = sn.data() + (size_t)t * 36;
            for (int d = 0; d < 36; ++d) {
              const float x1 = bf(xr[d]), x2 = bf(xr[d + 36]);
              xr[d] = tobf(x1 * c[d] - x2 * sn_[d]);
              xr[d + 36] = tobf(x2 * c[d] + x1 * sn_[d]);
            }
          }
      cpu_attn(q.data(), 3 * VD, S, att.data(), VD, all);
      cpu_mm(att.data(), VD, S, VD, proj.W.data(), proj.b.data(), VD, false, y.data(), VD);
      for (size_t i = 0; i < h.size(); ++i)
        h[i] = tobf(bf(h[i]) + bf(y[i]));
      for (int t = 0; t < S; ++t)
        qwen3_6_moe_vision::layer_norm(h.data() + (size_t)t * VD, nm[2].data(), nm[3].data(), x.data() + (size_t)t * VD);
      cpu_mm(x.data(), VD, S, VD, fc1.W.data(), fc1.b.data(), IR, true, hid.data(), IR);
      cpu_mm(hid.data(), IR, S, IR, fc2.W.data(), fc2.b.data(), VD, false, y.data(), VD);
      for (size_t i = 0; i < h.size(); ++i)
        h[i] = tobf(bf(h[i]) + bf(y[i]));
    };
    auto cpu_merger = [&](int S, const std::vector<uint16_t> &h) {
      const ref_w m1 = load("model.visual.merger.linear_fc1", MD, MD, MD), m2 = load("model.visual.merger.linear_fc2", D, MD, MD);
      const int M = S / 4;
      std::vector<uint16_t> m_in((size_t)M * MD), m_h((size_t)M * MD), out((size_t)M * D);
      for (int t = 0; t < S; ++t)
        qwen3_6_moe_vision::layer_norm(h.data() + (size_t)t * VD, tower->merger_norm_weight.data(), tower->merger_norm_bias.data(),
                                m_in.data() + (size_t)(t / 4) * MD + (t % 4) * VD);
      cpu_mm(m_in.data(), MD, M, MD, m1.W.data(), m1.b.data(), MD, true, m_h.data(), MD);
      cpu_mm(m_h.data(), MD, M, MD, m2.W.data(), m2.b.data(), D, false, out.data(), D);
      return out;
    };
    for (size_t i = 0; i < preps.size(); ++i) {
      const prepared &p = preps[i];
      const int S = p.gh * p.gw;
      std::printf("-- %s: %d patches\n", pics[i].name.c_str(), S);
      // blocks 0 and 1: the NPU's stream against the CPU's from the same start
      // the residual stream before block 0 (patch embedding on the NPU + positions) against the CPU
      tower->forward(p.px.data(), p.gh, p.gw, 0);
      std::vector<uint16_t> h0 = tower->hidden, ref = h0;
      {
        std::vector<float> pw(tower->patch_weight.size()), pb(VD);
        for (size_t j = 0; j < pw.size(); ++j)
          pw[j] = bf(tower->patch_weight[j]);
        for (int c = 0; c < VD; ++c)
          pb[c] = bf(tower->patch_bias[c]);
        std::vector<uint16_t> pe((size_t)S * VD), want((size_t)S * VD);
        cpu_mm(p.px.data(), qwen3_6_moe_vision::kPatchInput, S, qwen3_6_moe_vision::kPatchInput, pw.data(), pb.data(), VD, false, pe.data(), VD);
        std::vector<float> pos(VD);
        for (int t = 0; t < S; ++t) {
          tower->interpolated_position(t, p.gh, p.gw, pos.data());
          for (int c = 0; c < VD; ++c)
            want[(size_t)t * VD + c] = tobf(bf(pe[(size_t)t * VD + c]) + bf(tobf(pos[c])));
        }
        const err e = compare(h0.data(), want.data(), want.size());
        const bool ok = e.rel < 4e-3 && !e.nan;
        fails += !ok;
        std::printf("  embedding vs CPU: rel L2 %.2e (max/rms %.3f)  %s\n", e.rel, e.max_rms, ok ? "PASS" : "FAIL");
      }
      for (int l = 0; l < 2; ++l) {
        tower->forward(p.px.data(), p.gh, p.gw, l + 1);
        std::vector<uint16_t> before = ref;
        cpu_block(l, S, p.gh, p.gw, ref);
        const err e = compare(tower->hidden.data(), ref.data(), ref.size());
        // the block's own contribution (h_out - h_in) too: the residual hides it
        std::vector<uint16_t> dn(ref.size()), dc(ref.size());
        for (size_t j = 0; j < ref.size(); ++j)
          dn[j] = tobf(bf(tower->hidden[j]) - bf(before[j])), dc[j] = tobf(bf(ref[j]) - bf(before[j]));
        const err ed = compare(dn.data(), dc.data(), dn.size());
        const bool ok = e.rel < 1e-2 && ed.rel < 3e-2 && !e.nan;
        fails += !ok;
        std::printf("  block %d vs CPU: h rel L2 %.2e (max/rms %.3f), block delta rel L2 %.2e  %s\n", l, e.rel,
                    e.max_rms, ed.rel, ok ? "PASS" : "FAIL");
        ref = tower->hidden; // the next block from the NPU's stream
      }
      // the whole tower, timed; the merger against the CPU from the NPU's last stream
      qwen3_6_moe_vision::image img;
      double best = 1e9;
      for (int it = 0; it < std::max(1, iters / 3); ++it) {
        img = tower->forward(p.px.data(), p.gh, p.gw);
        best = std::min(best, img.ms);
      }
      const std::vector<uint16_t> mref = cpu_merger(S, tower->hidden);
      const err em = compare(img.embeddings.data(), mref.data(), mref.size());
      const bool ok = em.rel < 1e-2 && !em.nan;
      fails += !ok;
      std::printf("  merger vs CPU: rel L2 %.2e (max/rms %.3f)  %s\n", em.rel, em.max_rms, ok ? "PASS" : "FAIL");
      std::printf("  tower: %d patches (rows %d) -> %d tokens, %.1f ms (best of %d; the last: NPU %.1f ms, embedding %.1f ms), pos[last] (%d, %d, %d)\n",
                  S, img.rows, img.tokens, best, std::max(1, iters / 3), img.npu_ms, img.embed_ms, img.positions[(img.tokens - 1) * 3],
                  img.positions[(img.tokens - 1) * 3 + 1], img.positions[(img.tokens - 1) * 3 + 2]);
      if (full_ref) {
        std::vector<uint16_t> h = h0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int l = 0; l < qwen3_6_moe_vision::kDepth; ++l)
          cpu_block(l, S, p.gh, p.gw, h);
        const err eh = compare(tower->hidden.data(), h.data(), h.size());
        const std::vector<uint16_t> out = cpu_merger(S, h);
        const err eo = compare(img.embeddings.data(), out.data(), out.size());
        double dot = 0, na = 0, nb = 0;
        for (size_t j = 0; j < out.size(); ++j)
          dot += (double)bf(img.embeddings[j]) * bf(out[j]), na += (double)bf(img.embeddings[j]) * bf(img.embeddings[j]),
              nb += (double)bf(out[j]) * bf(out[j]);
        std::printf("  whole tower vs CPU (%.0f s): last stream rel L2 %.2e, merged tokens rel L2 %.2e, cos %.5f\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), eh.rel, eo.rel,
                    dot / std::sqrt(na * nb));
      }
    }
  }
  if (tower && stress > 0) {
    const std::vector<npu_utils::npu_runlist *> &rl = tower->stages_for(preps.back().gh * preps.back().gw);
    double ms = 0;
    for (int i = 0; i < stress; ++i) {
      for (npu_utils::npu_runlist *r : rl)
        ms += r->run_ms();
      if (i % 10 == 9)
        std::printf("stress: %d towers of runlists, %.1f ms each\n", i + 1, ms / (i + 1));
    }
  }
  std::printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
