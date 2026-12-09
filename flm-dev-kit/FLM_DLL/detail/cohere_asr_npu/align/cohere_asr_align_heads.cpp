// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_align_heads.cpp
/// \brief transformers' CohereAsrV2AlignmentHead in bf16: every op's result rounded to bf16 as the reference's bf16 run does.
#include "cohere_asr_align_heads.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "../audio/cohere_asr_common.hpp"
#include "../npu/cohere_asr_gemm.hpp"

namespace {
using namespace cohere_asr_cpu;

constexpr int D = 768, H = 256, MELS = 128, KS = 5, SUB = 8;
constexpr int DILATIONS[] = {1, 2, 4, 8};
constexpr int MAX_COLS = 8192;   // the backend's widest call (the bfp16 GEMM's y row pitch), W's rest counted
constexpr float GN_EPS = 1e-5f;

struct mode {
    bool dev = true, exact_a = false, exact_w = false;
};

mode mode_from_env(const char* var, mode dflt) {
    const char* e = std::getenv(var);
    if (!e || !*e) return dflt;
    const std::string m = e;
    if (m == "host") return {false, false, false};
    if (m == "npu") return {true, false, false};
    if (m == "npu_a") return {true, true, false};
    if (m == "npu_w") return {true, false, true};
    if (m == "npu_aw") return {true, true, true};
    throw std::runtime_error(std::string(var) + ": host, npu, npu_a, npu_w or npu_aw, not " + m);
}

/// one product's weights, on the backend (in parts of at most MAX_COLS columns) or packed for the host
struct lin {
    struct part {
        int id, n0, n;
    };
    std::vector<part> parts;
    packed_w w;
    std::vector<float> b;
    int N = 0, K = 0;
};

/// W [N][K] and bias [N], N a multiple of 32
lin make(cohere_asr_gemm* gemm, const std::vector<float>& W, int N, int K, std::vector<float> b, mode m) {
    lin L;
    L.N = N;
    L.K = K;
    if (gemm && m.dev) {
        const int per = (MAX_COLS / (m.exact_w ? 2 : 1)) / 16 * 16;
        for (int n0 = 0; n0 < N; n0 += per) {
            const int n = std::min(per, N - n0);
            L.parts.push_back({gemm->add_weight(W.data() + (size_t)n0 * K, n, K, b.data() + n0, m.exact_a, m.exact_w), n0, n});
        }
    } else {
        L.w = pack_bf16(W, N, K);
        L.b = std::move(b);
    }
    return L;
}

/// C [M][N] = rbf(A W^T + b), then rbf(GELU) when asked; A's rows from `rows`
void run(cohere_asr_gemm* gemm, const lin& L, const cohere_asr_gemm::rows_fn& rows, int M, float* C, bool gelu) {
    if (M <= 0) return;
    if (!L.parts.empty()) {
        if (L.parts.size() == 1) return gemm->run(L.parts[0].id, rows, M, C, gelu);
        std::vector<float> cols;
        for (const auto& p : L.parts) {
            cols.resize((size_t)M * p.n);
            gemm->run(p.id, rows, M, cols.data(), gelu);
#pragma omp parallel for num_threads(threads())
            for (int r = 0; r < M; r++) std::memcpy(C + (size_t)r * L.N + p.n0, cols.data() + (size_t)r * p.n, sizeof(float) * p.n);
        }
        return;
    }
    std::vector<float> A((size_t)M * L.K);
#pragma omp parallel for num_threads(threads())
    for (int r = 0; r < M; r++) {
        float* dst = A.data() + (size_t)r * L.K;
        const float* src = rows(r, dst);
        if (src != dst) std::memcpy(dst, src, sizeof(float) * L.K);
    }
    gemm_bias(A.data(), M, L.K, L.w, L.b.data(), L.N, C, gelu);
}

/// a Conv1d weight [out][in][k] as a product's [out][k][in]: an im2col row is then k slices of `in` contiguous inputs
std::vector<float> conv_as_product(const st_tensor& t) {
    const int O = (int)t.shape[0], I = (int)t.shape[1], K = (int)t.shape[2];
    const std::vector<float> w = to_f32(t);
    std::vector<float> r(w.size());
    for (int o = 0; o < O; o++)
        for (int i = 0; i < I; i++)
            for (int k = 0; k < K; k++) r[((size_t)o * K + k) * I + i] = w[((size_t)o * I + i) * K + k];
    return r;
}

/// im2col row t of a "same" Conv1d (kernel KS, `dilation`) over x [frames][C]: KS slices of C, zero outside the frames
const float* conv_row(const float* x, int frames, int C, int dilation, int t, float* tmp) {
    for (int k = 0; k < KS; k++) {
        const int s = t + (k - KS / 2) * dilation;
        float* d = tmp + (size_t)k * C;
        if (s < 0 || s >= frames) std::memset(d, 0, sizeof(float) * C);
        else std::memcpy(d, x + (size_t)s * C, sizeof(float) * C);
    }
    return tmp;
}
}  // namespace

struct cohere_asr_align_heads::Impl {
    cohere_asr_gemm* gemm = nullptr;
    int classes = 0, stride = 0;
    lin ctc;
    lin enc_proj, mel_proj;
    std::vector<float> sub;   // [SUB][H]
    struct block {
        std::vector<float> norm_w, norm_b;
        lin conv, pw;
    };
    std::vector<block> blocks;
    std::vector<float> out_w, out_b;   // [2][H], [2]
};

cohere_asr_align_heads::cohere_asr_align_heads(const std::string& path, cohere_asr_gemm* gemm) : impl_(std::make_unique<Impl>()) {
    Impl& I = *impl_;
    I.gemm = gemm;
    const mode ctc_mode = mode_from_env("COHERE_ASR_CTC_MODE", {false, false, false});
    const mode bnd_mode = mode_from_env("COHERE_ASR_BOUNDARY_MODE", {false, false, false});
    safetensors_file f(path);

    const std::string ctc = "aux_ctc.heads." + std::to_string(timestamp_block) + ".net.1.";
    const st_tensor& cw = f.get(ctc + "weight");
    I.classes = (int)cw.shape[0];
    I.stride = (I.classes + 31) / 32 * 32;
    {
        std::vector<float> W = to_f32(cw), b = to_f32(f.get(ctc + "bias"));
        W.resize((size_t)I.stride * D, 0.f);
        b.resize(I.stride, 0.f);
        I.ctc = make(gemm, W, I.stride, D, std::move(b), ctc_mode);
    }

    const std::string bh = "aux_ctc.boundary_head.";
    I.enc_proj = make(gemm, to_f32(f.get(bh + "enc_proj.weight")), H, D, to_f32(f.get(bh + "enc_proj.bias")), bnd_mode);
    I.mel_proj = make(gemm, conv_as_product(f.get(bh + "mel_proj.weight")), H, KS * MELS, to_f32(f.get(bh + "mel_proj.bias")), bnd_mode);
    I.sub = to_f32(f.get(bh + "sub"));
    for (int i = 0; i < (int)std::size(DILATIONS); i++) {
        const std::string b = bh + "blocks." + std::to_string(i) + ".";
        Impl::block B;
        B.norm_w = to_f32(f.get(b + "norm.weight"));
        B.norm_b = to_f32(f.get(b + "norm.bias"));
        B.conv = make(gemm, conv_as_product(f.get(b + "conv.weight")), H, KS * H, to_f32(f.get(b + "conv.bias")), bnd_mode);
        B.pw = make(gemm, to_f32(f.get(b + "pw.weight")), H, H, to_f32(f.get(b + "pw.bias")), bnd_mode);
        I.blocks.push_back(std::move(B));
    }
    I.out_w = to_f32(f.get(bh + "out.weight"));
    I.out_b = to_f32(f.get(bh + "out.bias"));
}

cohere_asr_align_heads::~cohere_asr_align_heads() = default;

int cohere_asr_align_heads::classes() const { return impl_->classes; }
int cohere_asr_align_heads::stride() const { return impl_->stride; }

void cohere_asr_align_heads::timestamp_logits(const float* hs, int n, std::vector<float>& out) {
    Impl& I = *impl_;
    out.resize((size_t)n * I.stride);
    run(I.gemm, I.ctc, [hs](int r, float*) { return hs + (size_t)r * D; }, n, out.data(), false);
}

void cohere_asr_align_heads::boundary_logits(const float* hs, int n, const float* mel, int F, std::vector<float>& out) {
    Impl& I = *impl_;
    out.assign((size_t)F * 2, 0.f);
    if (F <= 0) return;
    // projector: encoder states to H per encoder frame, plus a learned embedding per spectrogram frame of it, plus the
    // log-mel features' Conv1d (the model reads the features in bf16)
    std::vector<float> P((size_t)n * H), x((size_t)F * H), y((size_t)F * H);
    run(I.gemm, I.enc_proj, [hs](int r, float*) { return hs + (size_t)r * D; }, n, P.data(), false);
    std::vector<float> melb((size_t)F * MELS);
    for (size_t i = 0; i < melb.size(); i++) melb[i] = rbf(mel[i]);
    run(I.gemm, I.mel_proj, [&](int t, float* tmp) { return conv_row(melb.data(), F, MELS, 1, t, tmp); }, F, y.data(), false);
#pragma omp parallel for num_threads(threads())
    for (int t = 0; t < F; t++)
        for (int c = 0; c < H; c++) {
            const float p = t / SUB < n ? rbf(P[(size_t)(t / SUB) * H + c] + I.sub[(size_t)(t % SUB) * H + c]) : 0.f;
            x[(size_t)t * H + c] = rbf(p + y[(size_t)t * H + c]);
        }
    boundary_from_input(x.data(), F, out);
}

void cohere_asr_align_heads::boundary_from_input(const float* x0, int F, std::vector<float>& out) {
    Impl& I = *impl_;
    out.assign((size_t)F * 2, 0.f);
    if (F <= 0) return;
    std::vector<float> x(x0, x0 + (size_t)F * H), y((size_t)F * H), xn((size_t)F * H);
    const size_t count = (size_t)F * H;
    for (size_t b = 0; b < I.blocks.size(); b++) {
        const Impl::block& B = I.blocks[b];
        // GroupNorm(1 group) over the valid frames, as torch.masked's bf16 mean and biased variance
        double s = 0;
#pragma omp parallel for reduction(+ : s) num_threads(threads())
        for (int64_t i = 0; i < (int64_t)count; i++) s += x[i];   // signed: MSVC's OpenMP
        const float mean = rbf(rbf((float)s) / (float)count);
        double q = 0;
#pragma omp parallel for reduction(+ : q) num_threads(threads())
        for (int64_t i = 0; i < (int64_t)count; i++) {
            const float d = rbf(x[i] - mean);
            q += rbf(d * d);
        }
        const float var = rbf(rbf((float)q) / (float)count);
        const float den = rbf(std::sqrt(rbf(var + GN_EPS)));
#pragma omp parallel for num_threads(threads())
        for (int t = 0; t < F; t++)
            for (int c = 0; c < H; c++) {
                const size_t i = (size_t)t * H + c;
                xn[i] = rbf(rbf(rbf(rbf(x[i] - mean) / den) * B.norm_w[c]) + B.norm_b[c]);
            }
        const int dil = DILATIONS[b];
        run(I.gemm, B.conv, [&](int t, float* tmp) { return conv_row(xn.data(), F, H, dil, t, tmp); }, F, y.data(), true);
        run(I.gemm, B.pw, [&](int t, float*) { return y.data() + (size_t)t * H; }, F, xn.data(), false);
#pragma omp parallel for num_threads(threads())
        for (int64_t i = 0; i < (int64_t)count; i++) x[i] = rbf(x[i] + xn[i]);
    }
    // classifier: Conv1d(H, 2, 1)
#pragma omp parallel for num_threads(threads())
    for (int t = 0; t < F; t++)
        for (int j = 0; j < 2; j++) {
            float a = 0;
            const float* w = I.out_w.data() + (size_t)j * H;
            const float* v = x.data() + (size_t)t * H;
            for (int c = 0; c < H; c++) a += v[c] * w[c];
            out[(size_t)t * 2 + j] = rbf(a + I.out_b[j]);
        }
}
