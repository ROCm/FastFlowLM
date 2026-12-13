// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_vision.cpp
/// \brief The vision tower + projector (d1o_vision, see d1o_vision.hpp).
#include "d1o_vision.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "d1o_simd.hpp"

using namespace d1o;

namespace {

constexpr int C = 768, HEADS = 12, HD = 64, FF = 3072, GRID = 16, PROJ_HID = 2048, OUT_DIM = 1024;
constexpr int PATCH_DIM = 3 * 16 * 16, MAX_PATCHES = 1024;
constexpr float EPS = 1e-6f;
static_assert(PATCH_DIM == C, "the patch embedding is square");

}  // namespace

d1o_vision::d1o_vision(st_file& st, int layers, d1o_gemm& gemm, d1o_attn& attn, const std::string& dump_dir, bool prof)
    : gemm_(gemm), attn_(attn), dump_dir_(dump_dir), prof_(prof) {
    // Which products keep A in bf16 (exact_a, twice the rows): out_proj by default (the precision study's pick);
    // D1O_VEXACT=patch,qkv,out,fc1,fc2,proj1,proj2 (or none) for A/B runs.
    std::string exact = "out";
    if (const char* e = std::getenv("D1O_VEXACT")) exact = e;
    auto is_exact = [&](const char* what) { return ("," + exact + ",").find("," + std::string(what) + ",") != std::string::npos; };
    // the weights as bf16 [N][K], or as package_d1_omni.py --bfp16 stores them: <name>.weight.bfp16, bfp16 [N][K / 8 * 9]
    const bool enc = st.has("vision.projector.linear_2.weight.bfp16");
    auto rows = [&](const std::string& name, int N, int K) {   // the weight's bytes
        if (enc) return st.read<uint8_t>(name + ".weight.bfp16", "U8", {N, K / 8 * 9});
        const auto w = st.read<uint16_t>(name + ".weight", "BF16", {N, K});
        return std::vector<uint8_t>((const uint8_t*)w.data(), (const uint8_t*)(w.data() + w.size()));
    };
    auto add = [&](const std::vector<uint8_t>& w, int N, int K, const float* b, const char* what) {
        return enc ? gemm_.add_weight_bfp16(w.data(), N, K, b, nullptr, is_exact(what))
                   : gemm_.add_weight((const uint16_t*)w.data(), N, K, b, nullptr, is_exact(what));
    };
    auto weight = [&](const std::string& name, int N, int K, const char* what) {
        return add(rows(name, N, K), N, K, st.read<float>(name + ".bias", "F32", {N}).data(), what);
    };
    const std::string t = "vision.tower.vision_model.";
    patch_ = weight(t + "embeddings.patch_embedding", C, PATCH_DIM, "patch");
    pos_ = st.read<float>(t + "embeddings.position_embedding.weight", "F32", {GRID * GRID, C});
    layers_.resize(layers);
    for (int l = 0; l < layers; ++l) {
        layer_t& L = layers_[l];
        const std::string p = t + "encoder.layers." + std::to_string(l) + ".";
        L.n1w = st.read<float>(p + "layer_norm1.weight", "F32", {C});
        L.n1b = st.read<float>(p + "layer_norm1.bias", "F32", {C});
        L.n2w = st.read<float>(p + "layer_norm2.weight", "F32", {C});
        L.n2b = st.read<float>(p + "layer_norm2.bias", "F32", {C});
        std::vector<uint8_t> w;
        std::vector<float> b;
        for (const char* m : {"q_proj", "k_proj", "v_proj"}) {
            const auto wm = rows(p + "self_attn." + m, C, C);
            const auto bm = st.read<float>(p + "self_attn." + m + ".bias", "F32", {C});
            w.insert(w.end(), wm.begin(), wm.end());
            b.insert(b.end(), bm.begin(), bm.end());
        }
        L.qkv = add(w, 3 * C, C, b.data(), "qkv");
        L.out = weight(p + "self_attn.out_proj", C, C, "out");
        L.fc1 = weight(p + "mlp.fc1", FF, C, "fc1");
        L.fc2 = weight(p + "mlp.fc2", C, FF, "fc2");
    }
    post_w_ = st.read<float>(t + "post_layernorm.weight", "F32", {C});
    post_b_ = st.read<float>(t + "post_layernorm.bias", "F32", {C});
    proj1_ = weight("vision.projector.linear_1", PROJ_HID, 4 * C, "proj1");
    proj2_ = weight("vision.projector.linear_2", OUT_DIM, PROJ_HID, "proj2");
    qkv_raw_ = !is_exact("qkv");
    mlp_fused_ = !is_exact("fc2");
    proj_fused_ = !is_exact("proj2");
}

/// upstream's resize of the position grid (F.interpolate bilinear, align_corners=False, antialias=True, in fp32), done as
/// the columns, then the rows
void d1o_vision::add_positions(int ph, int pw, float* h) const {
    auto weights = [](int n) {   // [n][GRID]
        std::vector<float> w((size_t)n * GRID, 0.f);
        const float scale = (float)GRID / n, support = std::max(scale, 1.f);
        for (int i = 0; i < n; ++i) {
            const float center = (i + 0.5f) * scale - 0.5f;
            float total = 0;
            for (int s = 0; s < GRID; ++s) total += w[(size_t)i * GRID + s] = std::max(0.f, 1.f - std::abs((float)s - center) / support);
            for (int s = 0; s < GRID; ++s) w[(size_t)i * GRID + s] /= total;
        }
        return w;
    };
    const auto wr = weights(ph), wc = weights(pw);
    std::vector<float> cols((size_t)GRID * pw * C, 0.f);   // [grid row][output column][C]
#pragma omp parallel for num_threads(d1o_simd::threads())
    for (int a = 0; a < GRID; ++a)
        for (int j = 0; j < pw; ++j) {
            float* o = &cols[((size_t)a * pw + j) * C];
            for (int b = 0; b < GRID; ++b) {
                const float wt = wc[(size_t)j * GRID + b];
                if (wt == 0.f) continue;
                const float* src = &pos_[((size_t)a * GRID + b) * C];
                for (int k = 0; k < C; ++k) o[k] += wt * src[k];
            }
        }
#pragma omp parallel for num_threads(d1o_simd::threads())
    for (int i = 0; i < ph; ++i)
        for (int a = 0; a < GRID; ++a) {
            const float wt = wr[(size_t)i * GRID + a];
            if (wt == 0.f) continue;
            for (int j = 0; j < pw; ++j) {
                float* o = h + ((size_t)i * pw + j) * C;
                const float* src = &cols[((size_t)a * pw + j) * C];
                for (int k = 0; k < C; ++k) o[k] += wt * src[k];
            }
        }
}

std::vector<float> d1o_vision::encode(const std::vector<d1o_crop>& crops) {
    const int n = (int)crops.size();
    if (!n) return {};
    std::vector<int> r0(n + 1, 0);   // crop c: tower rows [r0[c], r0[c + 1]), prefix rows from r0[c] / 4
    for (int c = 0; c < n; ++c) {
        const d1o_crop& k = crops[c];
        if (k.ph < 2 || k.pw < 2 || k.ph % 2 || k.pw % 2 || k.ph * k.pw > MAX_PATCHES || k.pixels.size() != (size_t)k.ph * k.pw * PATCH_DIM)
            throw std::invalid_argument("d1o: bad image crop");
        r0[c + 1] = r0[c] + k.ph * k.pw;
    }
    const int M = r0[n];
    std::map<std::string, double> stage;
    auto t = clk::now();
    auto lap = [&](const char* name) {
        if (prof_) stage[name] += ms_since(t);
        t = clk::now();
    };
    auto grow = [](std::vector<float>& v, size_t sz) {
        if (v.size() < sz) v.resize(sz);
        return v.data();
    };

    // embeddings: the resized positions, then the patch embedding added onto them
    float* h = grow(h_, (size_t)M * C);
    std::memset(h, 0, (size_t)M * C * sizeof(float));
    for (int c = 0; c < n; ++c) add_positions(crops[c].ph, crops[c].pw, h + (size_t)r0[c] * C);
    std::vector<const float*> pix(M);
    for (int c = 0; c < n; ++c)
        for (int r = r0[c]; r < r0[c + 1]; ++r) pix[r] = &crops[c].pixels[(size_t)(r - r0[c]) * PATCH_DIM];
    lap("vision host");
    gemm_.run([&](int r, float*) { return pix[r]; }, M, {{patch_, h, C, d1o_gemm::epi::add}});
    lap("vision gemm");

    // one attention sequence per crop
    attn_layout lay;
    std::vector<std::pair<int, int>> at(n);
    for (int c = 0; c < n; ++c) at[c] = lay.add(r0[c + 1] - r0[c], r0[c + 1] - r0[c]);
    std::vector<int> qrow(M), kvrow(M);
    for (int c = 0; c < n; ++c)
        for (int r = r0[c]; r < r0[c + 1]; ++r) {
            qrow[r] = at[c].first + r - r0[c];
            kvrow[r] = at[c].second + r - r0[c];
        }

    float* xs = grow(x_, (size_t)M * C);
    for (const layer_t& L : layers_) {
#pragma omp parallel for num_threads(d1o_simd::threads())
        for (int r = 0; r < M; ++r) layernorm(h + (size_t)r * C, L.n1w.data(), L.n1b.data(), EPS, xs + (size_t)r * C, C);
        lap("vision host");
        attn_.reserve(lay.q_rows, lay.kv_rows);
        uint16_t *q = attn_.q(), *k = attn_.k(), *v = attn_.v();
        // row r's q|k|v (3 x 768 bf16) -> columns [0, 768) of its attention rows (the kernel runs heads 0-11 only)
        auto to_rows = [&](int r, auto value) {
            uint16_t* dst[3] = {q + (size_t)qrow[r] * d1o_attn::D, k + (size_t)kvrow[r] * d1o_attn::D, v + (size_t)kvrow[r] * d1o_attn::D};
            for (int m = 0; m < 3; ++m)
                for (int i = 0; i < C; ++i) dst[m][i] = value(m * C + i);
        };
        if (qkv_raw_) {   // the cores' bf16 (bias added) is the value unpack would round back to
            gemm_.run(xs, C, M, {{L.qkv, nullptr, 0, d1o_gemm::epi::raw, [&](int r, const uint16_t* y) { to_rows(r, [y](int i) { return y[i]; }); }}});
            lap("vision gemm");
        } else {
            float* bs = grow(buf_, (size_t)M * 3 * C);
            gemm_.run(xs, C, M, {{L.qkv, bs, 3 * C}});
            lap("vision gemm");
#pragma omp parallel for num_threads(d1o_simd::threads())
            for (int r = 0; r < M; ++r) to_rows(r, [src = bs + (size_t)r * 3 * C](int i) { return to_bf16(src[i]); });
        }
        zero_pads(attn_, lay);
        lap("vision host");
        attn_.run(lay.seqs, HEADS);
        lap("vision attn");
        const uint16_t* o = attn_.o();
        gemm_.run(
            [&](int r, float* tmp) {
                const uint16_t* src = o + (size_t)qrow[r] * d1o_attn::D;
                for (int i = 0; i < C; ++i) tmp[i] = from_bf16(src[i]);
                return (const float*)tmp;
            },
            M, {{L.out, h, C, d1o_gemm::epi::add}});
        lap("vision gemm");
#pragma omp parallel for num_threads(d1o_simd::threads())
        for (int r = 0; r < M; ++r) layernorm(h + (size_t)r * C, L.n2w.data(), L.n2b.data(), EPS, xs + (size_t)r * C, C);
        lap("vision host");
        if (mlp_fused_) {
            gemm_.run_mlp(xs, C, M, L.fc1, d1o_gemm::epi::gelu_tanh, L.fc2, h, C);
        } else {
            float* hid = grow(hid_, (size_t)M * FF);
            gemm_.run(xs, C, M, {{L.fc1, hid, FF, d1o_gemm::epi::gelu_tanh}});
            gemm_.run(hid, FF, M, {{L.fc2, h, C, d1o_gemm::epi::add}});
        }
        lap("vision gemm");
    }
#pragma omp parallel for num_threads(d1o_simd::threads())
    for (int r = 0; r < M; ++r) layernorm(h + (size_t)r * C, post_w_.data(), post_b_.data(), EPS, h + (size_t)r * C, C);
    if (!dump_dir_.empty()) std::ofstream(dump_dir_ + "/vision_tower.f32", std::ios::binary).write((const char*)h, (std::streamsize)((size_t)M * C * 4));

    // projector: prefix row (i, j) of a crop reads its 2 x 2 tower rows; block 2b + a of its 4 x 768 is row (2i + b, 2j + a)
    const int P = M / 4;
    std::vector<int> src0(P), src_pw(P);   // the prefix row's top-left tower row, and its crop's row length
    for (int c = 0; c < n; ++c) {
        const int pw = crops[c].pw, w2 = pw / 2;
        for (int p = r0[c] / 4; p < r0[c + 1] / 4; ++p) {
            const int i = (p - r0[c] / 4) / w2, j = (p - r0[c] / 4) % w2;
            src0[p] = r0[c] + 2 * i * pw + 2 * j;
            src_pw[p] = pw;
        }
    }
    lap("vision host");
    auto unshuffled = [&](int p, float* tmp) {
        for (int b = 0; b < 2; ++b)
            for (int a = 0; a < 2; ++a) std::memcpy(tmp + (2 * b + a) * C, h + (size_t)(src0[p] + b * src_pw[p] + a) * C, C * sizeof(float));
        return (const float*)tmp;
    };
    std::vector<float> out((size_t)P * OUT_DIM, 0.f);   // run_mlp adds into it
    if (proj_fused_) {
        gemm_.run_mlp(unshuffled, P, proj1_, d1o_gemm::epi::gelu_erf, proj2_, out.data(), OUT_DIM);
    } else {
        float* mid = grow(hid_, (size_t)P * PROJ_HID);
        gemm_.run(unshuffled, P, {{proj1_, mid, PROJ_HID, d1o_gemm::epi::gelu_erf}});
        gemm_.run(mid, PROJ_HID, P, {{proj2_, out.data(), OUT_DIM}});
    }
    lap("vision gemm");
    if (!dump_dir_.empty()) std::ofstream(dump_dir_ + "/vision_prefix.f32", std::ios::binary).write((const char*)out.data(), (std::streamsize)(out.size() * 4));
    if (prof_) {
        double total = 0;
        for (const auto& [name, ms] : stage) total += ms;
        std::fprintf(stderr, "[d1o] vision %d crops, %d patches -> %d rows: %.2f ms\n", n, M, P, total);
        for (const auto& [name, ms] : stage) std::fprintf(stderr, "[d1o]   %-22s %8.2f ms\n", name.c_str(), ms);
    }
    return out;
}
