// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_vision.cpp
/// \brief the Muse-Glimmer-1.5 vision tower on the host (see muse_glimmer_vision.hpp)
#include "muse_glimmer_vision.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "nlohmann/json.hpp"
#include "tensor_utils/mapped_file.hpp"

namespace muse_vision {

namespace {

constexpr float LN_EPS = 1e-5f;
constexpr float ROPE_THETA = 10000.f;
constexpr int ROT = HDIM / 2;   // 48: value j of a head turns with value j + 48

inline int round_up(int v, int m) { return (v + m - 1) / m * m; }

inline float bf2f(u16 v) {
    const uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/// \brief fp32 -> bf16, round to nearest even (finite values)
inline u16 f2bf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (u16)(u >> 16);
}

void widen_row(float* d, const u16* s, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16)
        _mm512_storeu_ps(d + i, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(s + i))), 16)));
    for (; i < n; i++) d[i] = bf2f(s[i]);
}

std::vector<float> to_f32(const u16* p, size_t n) {
    std::vector<float> v(n);
    widen_row(v.data(), p, (int)n);
    return v;
}

/// \brief the dot product of n fp32 pairs
inline float dot(const float* a, const float* b, int n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    int k = 0;
    for (; k + 32 <= n; k += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 16), _mm512_loadu_ps(b + k + 16), s1);
    }
    for (; k + 16 <= n; k += 16) s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), s0);
    if (k < n) {
        const __mmask16 m = (__mmask16)((1u << (n - k)) - 1);
        s1 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, a + k), _mm512_maskz_loadu_ps(m, b + k), s1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
}

// ---- vision_weight.q4nx: a safetensors file, mapped whole ----------------------------------------------------------
class st_file {
public:
    struct tensor {
        std::string dtype;
        std::vector<int64_t> shape;
        const uint8_t* data = nullptr;
    };

    void open(const std::string& path) {
        path_ = path;
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("muse vision: cannot open " + path);
        uint64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 8);
        std::string header(n, '\0');
        f.read(header.data(), (std::streamsize)n);
        if (!f) throw std::runtime_error("muse vision: truncated header in " + path);
        const size_t size = std::filesystem::file_size(path);
        if (!map_.open(path, 0, size)) throw std::runtime_error("muse vision: cannot map " + path);
        const uint8_t* base = map_.data() + 8 + n;
        const auto j = nlohmann::json::parse(header);
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            tensor t;
            t.dtype = it.value()["dtype"].get<std::string>();
            t.shape = it.value()["shape"].get<std::vector<int64_t>>();
            const auto off = it.value()["data_offsets"].get<std::vector<size_t>>();
            if (8 + n + off[1] > size) throw std::runtime_error("muse vision: tensor " + it.key() + " past the end of the file");
            t.data = base + off[0];
            tensors_[it.key()] = t;
        }
    }

    const u16* bf16(const std::string& name, const std::vector<int64_t>& shape) const {
        const auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("muse vision: " + path_ + " has no " + name);
        if (it->second.dtype != "BF16" || it->second.shape != shape) {
            std::string s;
            for (auto d : it->second.shape) s += std::to_string(d) + ",";
            throw std::runtime_error("muse vision: " + name + " is " + it->second.dtype + " (" + s + "), expected BF16");
        }
        return reinterpret_cast<const u16*>(it->second.data);
    }

private:
    std::string path_;
    mapped_file map_;
    std::map<std::string, tensor> tensors_;
};

/// \brief y = x W^T + bias for a row-major bf16 W [N][K]
struct linear {
    const u16* w = nullptr;
    const u16* bias_bf16 = nullptr;
    int N = 0, K = 0;
    std::vector<float> bias;   // N values, empty for none
};

linear make_linear(const st_file& f, const std::string& name, int N, int K, bool bias) {
    linear l;
    l.N = N;
    l.K = K;
    l.w = f.bf16(name + ".weight", {N, K});
    if (bias) {
        l.bias_bf16 = f.bf16(name + ".bias", {N});
        l.bias = to_f32(l.bias_bf16, N);
    }
    return l;
}

/// \brief y[T][N] = x[T][K] W^T + bias (rows ldx and ldy floats apart); a block of 16 weight rows is widened once
///        per 64-token chunk
void linear_fwd(const linear& l, const float* x, int ldx, int T, float* y, int ldy) {
    constexpr int NB = 16, TB = 64;
    const int nb = (l.N + NB - 1) / NB, nt = (T + TB - 1) / TB;
#pragma omp parallel
    {
        std::vector<float> wf((size_t)NB * l.K);
#pragma omp for schedule(dynamic)   // flat: MSVC's OpenMP 2.0 ignores collapse
        for (int ibt = 0; ibt < nb * nt; ibt++) {
            const int ib = ibt / nt, it = ibt % nt;
            const int t0 = it * TB, t1 = std::min(T, t0 + TB), n0 = ib * NB, n1 = std::min(l.N, n0 + NB);
            for (int n = n0; n < n1; n++) widen_row(wf.data() + (size_t)(n - n0) * l.K, l.w + (size_t)n * l.K, l.K);
            for (int t = t0; t < t1; t++) {
                const float* xr = x + (size_t)t * ldx;
                float* yr = y + (size_t)t * ldy;
                for (int n = n0; n < n1; n++)
                    yr[n] = (l.bias.empty() ? 0.f : l.bias[n]) + dot(xr, wf.data() + (size_t)(n - n0) * l.K, l.K);
            }
        }
    }
}

void layer_norm(const float* x, const float* w, const float* b, int rows, float* out) {
#pragma omp parallel for schedule(static)
    for (int t = 0; t < rows; t++) {
        const float* xr = x + (size_t)t * DIM;
        float* o = out + (size_t)t * DIM;
        double s = 0;
        for (int i = 0; i < DIM; i++) s += xr[i];
        const float mean = (float)(s / DIM);
        double v = 0;
        for (int i = 0; i < DIM; i++) v += (double)(xr[i] - mean) * (xr[i] - mean);
        const float inv = 1.f / std::sqrt((float)(v / DIM) + LN_EPS);
        for (int i = 0; i < DIM; i++) o[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}

inline float gelu(float v) { return 0.5f * v * (1.f + std::erf(v * 0.70710678118654752f)); }

void gelu_rows(float* x, int rows, int cols) {
#pragma omp parallel for schedule(static)
    for (int t = 0; t < rows; t++) {
        float* r = x + (size_t)t * cols;
        for (int i = 0; i < cols; i++) r[i] = gelu(r[i]);
    }
}

/// \brief the taps and weights of one axis of the bilinear resample of the 32-entry position grid to n entries
///        (half-pixel centres); a tap outside the table weighs 0, or (clamp) is moved to the edge
void axis_taps(int i, int n, bool clamp, int tap[2], float w[2]) {
    const float src = ((float)i + 0.5f) * (float)POS_SIDE / (float)n - 0.5f;
    const float fl = std::floor(src);
    for (int o = 0; o < 2; o++) {
        const int raw = (int)fl + o;
        w[o] = std::max(1.f - std::fabs(src - fl - (float)o), 0.f);
        tap[o] = std::min(std::max(raw, 0), POS_SIDE - 1);
        if (!clamp && (raw < 0 || raw > POS_SIDE - 1)) w[o] = 0.f;
    }
}

// ---- Pillow's Lanczos resample (libImaging/Resample.c) ------------------------------------------------------------
constexpr int PRECISION_BITS = 32 - 8 - 2;

double lanczos(double x) {
    auto sinc = [](double v) {
        if (v == 0.0) return 1.0;
        v *= 3.14159265358979323846;
        return std::sin(v) / v;
    };
    return (-3.0 <= x && x < 3.0) ? sinc(x) * sinc(x / 3.0) : 0.0;
}

/// \brief the fixed-point taps of every output entry: bounds (first, count) and ksize coefficients each
int precompute(int in_size, int out_size, std::vector<int>& bounds, std::vector<int>& kk) {
    const double scale = (double)in_size / out_size;
    const double filterscale = std::max(scale, 1.0);
    const double support = 3.0 * filterscale;
    const int ksize = (int)std::ceil(support) * 2 + 1;
    std::vector<double> pre((size_t)out_size * ksize, 0.0);
    bounds.assign((size_t)out_size * 2, 0);
    for (int xx = 0; xx < out_size; xx++) {
        const double center = (xx + 0.5) * scale;
        const double ss = 1.0 / filterscale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double* k = pre.data() + (size_t)xx * ksize;
        double ww = 0.0;
        for (int x = 0; x < xmax; x++) {
            const double w = lanczos((x + xmin - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; x++)
            if (ww != 0.0) k[x] /= ww;
        bounds[(size_t)xx * 2] = xmin;
        bounds[(size_t)xx * 2 + 1] = xmax;
    }
    kk.resize(pre.size());
    for (size_t i = 0; i < pre.size(); i++)
        kk[i] = pre[i] < 0 ? (int)(-0.5 + pre[i] * (1 << PRECISION_BITS)) : (int)(0.5 + pre[i] * (1 << PRECISION_BITS));
    return ksize;
}

inline uint8_t clip8(int v) {
    v >>= PRECISION_BITS;
    return (uint8_t)std::min(std::max(v, 0), 255);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
namespace {

/// \brief the model's smart resize: cells of unit pixels, at most cap of them, the floor / ceil grid closest to the
///        aspect ratio (a tie takes more cells), else the rounded one
grid smart_grid(int height, int width, double unit, int cap) {
    if (height <= 0 || width <= 0) throw std::runtime_error("muse vision: empty image");
    double ih = height / unit, iw = width / unit;
    const double r = iw / ih;
    if (ih * iw > cap) {
        ih = std::sqrt(cap / r);
        iw = ih * r;
    }
    const double want = (double)height / width;
    grid best;
    double best_d = 1e300;
    for (int a : {(int)std::floor(ih), (int)std::ceil(ih)})
        for (int b : {(int)std::floor(iw), (int)std::ceil(iw)}) {
            if (a < 1 || b < 1 || a * b > cap) continue;
            const double d = std::fabs((double)a / b - want);
            if (d < best_d || (d == best_d && a * b > best.tokens())) {
                best_d = d;
                best.gh = a;
                best.gw = b;
            }
        }
    if (best.gh == 0) {
        best.gh = std::max(1, (int)std::nearbyint(ih));
        best.gw = std::max(1, (int)std::nearbyint(iw));
    }
    return best;
}

}  // namespace

grid image_grid(int height, int width, int max_tokens) {
    return smart_grid(height, width, IMAGE_UNIT, std::clamp(max_tokens, 1, MAX_IMAGE_TOKENS));
}

grid video_grid(int height, int width) {
    grid g = smart_grid(height, width, VIDEO_UNIT, VIDEO_PAIR_TOKENS);
    g.video = true;
    return g;
}

void resize_lanczos(const uint8_t* src, int h, int w, uint8_t* dst, int oh, int ow) {
    if (h == oh && w == ow) {
        memcpy(dst, src, (size_t)h * w * 3);
        return;
    }
    std::vector<int> bh, kh, bv, kv;
    const int ksh = precompute(w, ow, bh, kh);
    const int ksv = precompute(h, oh, bv, kv);
    // horizontal pass over the source rows the vertical pass reads (all of them when only the width changes)
    const int y_first = (oh != h) ? bv[0] : 0;
    const int y_last = (oh != h) ? bv[(size_t)oh * 2 - 2] + bv[(size_t)oh * 2 - 1] : h;
    const uint8_t* mid = src;
    int mid_rows = h;
    std::vector<uint8_t> tmp;
    if (ow != w) {
        mid_rows = y_last - y_first;
        tmp.resize((size_t)mid_rows * ow * 3);
#pragma omp parallel for schedule(static)
        for (int y = 0; y < mid_rows; y++) {
            const uint8_t* in = src + (size_t)(y + y_first) * w * 3;
            uint8_t* out = tmp.data() + (size_t)y * ow * 3;
            for (int xx = 0; xx < ow; xx++) {
                const int xmin = bh[(size_t)xx * 2], xmax = bh[(size_t)xx * 2 + 1];
                const int* k = kh.data() + (size_t)xx * ksh;
                for (int c = 0; c < 3; c++) {
                    int ss = 1 << (PRECISION_BITS - 1);
                    for (int x = 0; x < xmax; x++) ss += in[(size_t)(x + xmin) * 3 + c] * k[x];
                    out[(size_t)xx * 3 + c] = clip8(ss);
                }
            }
        }
        mid = tmp.data();
    }
    if (oh == h) {
        memcpy(dst, mid, (size_t)oh * ow * 3);
        return;
    }
    const int shift = (ow != w) ? y_first : 0;
#pragma omp parallel for schedule(static)
    for (int yy = 0; yy < oh; yy++) {
        const int ymin = bv[(size_t)yy * 2] - shift, ymax = bv[(size_t)yy * 2 + 1];
        const int* k = kv.data() + (size_t)yy * ksv;
        uint8_t* out = dst + (size_t)yy * ow * 3;
        for (int xx = 0; xx < ow * 3; xx++) {
            int ss = 1 << (PRECISION_BITS - 1);
            for (int y = 0; y < ymax; y++) ss += mid[(size_t)(y + ymin) * ow * 3 + xx] * k[y];
            out[xx] = clip8(ss);
        }
    }
    (void)mid_rows;
}

void patchify(const uint8_t* f0, const uint8_t* f1, const grid& g, float* patches) {
    const int H = g.H(), W = g.W(), wpx = g.width_px();
    const uint8_t* fr[2] = {f0, f1 ? f1 : f0};
#pragma omp parallel for schedule(static)
    for (int n = 0; n < H * W; n++) {
        const int pr = n / W, pc = n % W;
        float* o = patches + (size_t)n * PATCH_K;
        for (int t = 0; t < TPATCH; t++)
            for (int c = 0; c < 3; c++)
                for (int py = 0; py < PATCH; py++) {
                    const uint8_t* s = fr[t] + ((size_t)(pr * PATCH + py) * wpx + pc * PATCH) * 3 + c;
                    float* d = o + ((t * 3 + c) * PATCH + py) * PATCH;
                    for (int px = 0; px < PATCH; px++) d[px] = ((float)s[px * 3] - 127.5f) / 127.5f;
                }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
struct tower::impl {
    st_file file;

    struct layer {
        std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b;
        linear q, k, v, proj, fc1, fc2;
    };
    std::vector<layer> layers;
    linear patch, adapter1, adapter2, out;
    const u16* pos = nullptr;   // [32 * 32][DIM] bf16
    std::vector<float> ln_pre_w, ln_pre_b, ln_post_w, ln_post_b;
    std::vector<float> inv_freq;   // [HDIM / 4]
    bool pos_clamp = false;
    std::unique_ptr<accel> dev;

    void set_accel(std::unique_ptr<accel> a) {
        dev = std::move(a);
        if (!dev) return;
        auto m = [](const linear& l) { return accel::mat{l.w, l.N, l.K, l.bias_bf16}; };
        std::vector<accel::layer_mats> lm(layers.size());
        for (size_t i = 0; i < layers.size(); i++) {
            const layer& y = layers[i];
            lm[i] = {m(y.q), m(y.k), m(y.v), m(y.proj), m(y.fc1), m(y.fc2)};
        }
        dev->bind(m(patch), lm, m(adapter1), m(adapter2), m(out));
    }

    void load(const std::string& path) {
        file.open(path);
        const std::string B = "model.vision_tower.";
        patch = make_linear(file, B + "patch_embedder.patch_embedding", DIM, PATCH_K, false);
        pos = file.bf16(B + "patch_embedder.position_embedding_table.weight", {POS_SIDE * POS_SIDE, DIM});
        auto vec = [&](const std::string& n) { return to_f32(file.bf16(n, {DIM}), DIM); };
        ln_pre_w = vec(B + "ln_pre.weight");
        ln_pre_b = vec(B + "ln_pre.bias");
        ln_post_w = vec(B + "ln_post.weight");
        ln_post_b = vec(B + "ln_post.bias");
        layers.resize(NLAYER);
        for (int i = 0; i < NLAYER; i++) {
            const std::string L = B + "layers." + std::to_string(i) + ".";
            layer& l = layers[i];
            l.ln1_w = vec(L + "norm1.weight");
            l.ln1_b = vec(L + "norm1.bias");
            l.ln2_w = vec(L + "norm2.weight");
            l.ln2_b = vec(L + "norm2.bias");
            l.q = make_linear(file, L + "attn.q_proj", DIM, DIM, true);
            l.k = make_linear(file, L + "attn.k_proj", DIM, DIM, true);
            l.v = make_linear(file, L + "attn.v_proj", DIM, DIM, true);
            l.proj = make_linear(file, L + "attn.proj", DIM, DIM, true);
            l.fc1 = make_linear(file, L + "mlp.fc1", FFN, DIM, true);
            l.fc2 = make_linear(file, L + "mlp.fc2", DIM, FFN, true);
        }
        adapter1 = make_linear(file, "model.vision_adapter.fc1", ADAPT, MERGED, false);
        adapter2 = make_linear(file, "model.vision_adapter.fc2", ADAPT, ADAPT, false);
        out = make_linear(file, "model.vision_projection", OUT_DIM, ADAPT, false);
        inv_freq.resize(HDIM / 4);
        for (int i = 0; i < HDIM / 4; i++) inv_freq[i] = 1.f / std::pow(ROPE_THETA, (float)(2 * i) / (float)(HDIM / 2));
        // MUSE_VISION_POS_CLAMP=1: clamp the position taps at the table's edge (llama.cpp) instead of weighing them 0
        const char* pc = std::getenv("MUSE_VISION_POS_CLAMP");
        pos_clamp = pc && pc[0] == '1';
    }

    void encode(const float* patches, const grid& g, u16* out_bf16, float* out_f32,
                const std::function<void(const char*, const float*, int, int)>& trace) const;
};

tower::tower() : p_(new impl) {}
tower::~tower() = default;

void tower::load(const std::string& vision_q4nx) { p_->load(vision_q4nx); }
void tower::set_accel(std::unique_ptr<accel> a) { p_->set_accel(std::move(a)); }
bool tower::has_accel() const { return p_->dev != nullptr; }

void tower::encode(const float* patches, const grid& g, u16* out_bf16, float* out_f32) const {
    p_->encode(patches, g, out_bf16, out_f32, trace);
}

void tower::impl::encode(const float* patches, const grid& g, u16* out_bf16, float* out_f32,
                         const std::function<void(const char*, const float*, int, int)>& trace) const {
    const int H = g.H(), W = g.W(), L = H * W;

    // ---- patch + position embedding (raster)
    std::vector<float> x((size_t)L * DIM), h((size_t)L * DIM);
    if (dev) dev->embed(patches, L, h.data());
    else linear_fwd(patch, patches, PATCH_K, L, h.data(), DIM);
#pragma omp parallel for schedule(static)
    for (int n = 0; n < L; n++) {
        int ty[2], tx[2];
        float wy[2], wx[2];
        axis_taps(n / W, H, pos_clamp, ty, wy);
        axis_taps(n % W, W, pos_clamp, tx, wx);
        float* r = h.data() + (size_t)n * DIM;
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++) {
                const float wt = wy[a] * wx[b];
                if (wt == 0.f) continue;
                const u16* p = pos + (size_t)(ty[a] * POS_SIDE + tx[b]) * DIM;
                for (int i = 0; i < DIM; i++) r[i] += wt * bf2f(p[i]);
            }
    }
    if (trace) trace("embed", h.data(), L, DIM);

    // ---- window order: 32 x 32 patch windows row-major, raster inside (edge windows partial)
    std::vector<int> win(L), seg_win{0};
    {
        int i = 0;
        for (int wr = 0; wr < (H + WINDOW - 1) / WINDOW; wr++)
            for (int wc = 0; wc < (W + WINDOW - 1) / WINDOW; wc++) {
                for (int r = wr * WINDOW; r < std::min(H, (wr + 1) * WINDOW); r++)
                    for (int c = wc * WINDOW; c < std::min(W, (wc + 1) * WINDOW); c++) win[i++] = r * W + c;
                seg_win.push_back(i);
            }
    }
    const std::vector<int> seg_full{0, L};
    layer_norm(h.data(), ln_pre_w.data(), ln_pre_b.data(), L, h.data());
#pragma omp parallel for schedule(static)
    for (int i = 0; i < L; i++) memcpy(x.data() + (size_t)i * DIM, h.data() + (size_t)win[i] * DIM, DIM * sizeof(float));

    // ---- rotary angles of every row (window order): values j < 24 turn with the column, 24..47 with the row, 1-based
    std::vector<float> cs((size_t)L * ROT), sn((size_t)L * ROT);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < L; i++) {
        const float pw = (float)(win[i] % W + 1), ph = (float)(win[i] / W + 1);
        for (int j = 0; j < ROT; j++) {
            const float a = (j < ROT / 2 ? pw : ph) * inv_freq[j % (ROT / 2)];
            cs[(size_t)i * ROT + j] = std::cos(a);
            sn[(size_t)i * ROT + j] = std::sin(a);
        }
    }

    const int Lp = round_up(L, 16) + 16;
    std::vector<float> qkv, att, ff, kt, vv;
    if (!dev) {
        qkv.resize((size_t)L * 3 * DIM);
        att.resize((size_t)L * DIM);
        ff.resize((size_t)L * FFN);
        kt.assign((size_t)NHEAD * HDIM * Lp, 0.f);
        vv.resize((size_t)NHEAD * L * HDIM);
    }
    const float scale = 1.f / std::sqrt((float)HDIM);

    for (int il = 0; il < NLAYER; il++) {
        const layer& ly = layers[il];
        const std::vector<int>& seg = full_layer(il) ? seg_full : seg_win;

        // ---- attention
        if (!dev || !dev->attention_block(il, x.data(), ly.ln1_w.data(), ly.ln1_b.data(), L, cs.data(), sn.data(), seg)) {
            layer_norm(x.data(), ly.ln1_w.data(), ly.ln1_b.data(), L, h.data());
            if (dev) {
                dev->attention(il, h.data(), L, cs.data(), sn.data(), seg, h.data());
            } else {
                linear_fwd(ly.q, h.data(), DIM, L, qkv.data(), 3 * DIM);
                linear_fwd(ly.k, h.data(), DIM, L, qkv.data() + DIM, 3 * DIM);
                linear_fwd(ly.v, h.data(), DIM, L, qkv.data() + 2 * DIM, 3 * DIM);
                // rotate q and k (rotate-half), then lay k out [head][d][position] and v [head][position][d]
#pragma omp parallel for schedule(static)
                for (int t = 0; t < L; t++) {
                    float* q = qkv.data() + (size_t)t * 3 * DIM;
                    const float* c = cs.data() + (size_t)t * ROT;
                    const float* s = sn.data() + (size_t)t * ROT;
                    for (int part = 0; part < 2; part++)
                        for (int hd = 0; hd < NHEAD; hd++) {
                            float* v = q + part * DIM + hd * HDIM;
                            for (int j = 0; j < ROT; j++) {
                                const float a = v[j], b = v[j + ROT];
                                v[j] = a * c[j] - b * s[j];
                                v[j + ROT] = b * c[j] + a * s[j];
                            }
                        }
                    const float* k = q + DIM;
                    const float* vsrc = q + 2 * DIM;
                    for (int hd = 0; hd < NHEAD; hd++) {
                        for (int d = 0; d < HDIM; d++) kt[((size_t)hd * HDIM + d) * Lp + t] = k[hd * HDIM + d];
                        memcpy(vv.data() + ((size_t)hd * L + t) * HDIM, vsrc + hd * HDIM, HDIM * sizeof(float));
                    }
                }
                std::vector<int> seg_of(L);
                for (size_t s = 0; s + 1 < seg.size(); s++)
                    for (int t = seg[s]; t < seg[s + 1]; t++) seg_of[t] = (int)s;
#pragma omp parallel
                {
                    std::vector<float> sc(Lp);
#pragma omp for schedule(dynamic, 8)
                    for (int ht = 0; ht < NHEAD * L; ht++) {
                        const int hd = ht / L, t = ht % L;
                        const int s0 = seg[seg_of[t]], s1 = seg[seg_of[t] + 1], n = s1 - s0, np = round_up(n, 16);
                        const float* q = qkv.data() + (size_t)t * 3 * DIM + hd * HDIM;
                        const float* K = kt.data() + (size_t)hd * HDIM * Lp + s0;
                        std::fill(sc.begin(), sc.begin() + np, 0.f);
                        for (int d = 0; d < HDIM; d++) {
                            const __m512 qd = _mm512_set1_ps(q[d] * scale);
                            for (int j = 0; j < np; j += 16)
                                _mm512_storeu_ps(&sc[j], _mm512_fmadd_ps(qd, _mm512_loadu_ps(K + (size_t)d * Lp + j), _mm512_loadu_ps(&sc[j])));
                        }
                        float mx = -INFINITY;
                        for (int j = 0; j < n; j++) mx = std::max(mx, sc[j]);
                        float den = 0.f;
                        for (int j = 0; j < n; j++) {
                            sc[j] = std::exp(sc[j] - mx);
                            den += sc[j];
                        }
                        const float* V = vv.data() + ((size_t)hd * L + s0) * HDIM;
                        __m512 a[HDIM / 16];
                        for (int i = 0; i < HDIM / 16; i++) a[i] = _mm512_setzero_ps();
                        for (int j = 0; j < n; j++) {
                            const __m512 p = _mm512_set1_ps(sc[j]);
                            const float* v = V + (size_t)j * HDIM;
                            for (int i = 0; i < HDIM / 16; i++) a[i] = _mm512_fmadd_ps(p, _mm512_loadu_ps(v + 16 * i), a[i]);
                        }
                        const __m512 inv = _mm512_set1_ps(1.f / den);
                        float* o = att.data() + (size_t)t * DIM + hd * HDIM;
                        for (int i = 0; i < HDIM / 16; i++) _mm512_storeu_ps(o + 16 * i, _mm512_mul_ps(a[i], inv));
                    }
                }
                linear_fwd(ly.proj, att.data(), DIM, L, h.data(), DIM);
            }
#pragma omp parallel for schedule(static)
            for (int t = 0; t < L; t++)
                for (int i = 0; i < DIM; i++) x[(size_t)t * DIM + i] += h[(size_t)t * DIM + i];
        }

        // ---- MLP
        if (!dev || !dev->mlp_block(il, x.data(), ly.ln2_w.data(), ly.ln2_b.data(), L)) {
            layer_norm(x.data(), ly.ln2_w.data(), ly.ln2_b.data(), L, h.data());
            if (dev) {
                dev->mlp(il, h.data(), L, h.data());
            } else {
                linear_fwd(ly.fc1, h.data(), DIM, L, ff.data(), FFN);
                gelu_rows(ff.data(), L, FFN);
                linear_fwd(ly.fc2, ff.data(), FFN, L, h.data(), DIM);
            }
#pragma omp parallel for schedule(static)
            for (int t = 0; t < L; t++)
                for (int i = 0; i < DIM; i++) x[(size_t)t * DIM + i] += h[(size_t)t * DIM + i];
        }
        if (trace) {
            const std::string tag = "layer" + std::to_string(il);
            trace(tag.c_str(), x.data(), L, DIM);
        }
    }

    // ---- back to raster, ln_post, the video pool
#pragma omp parallel for schedule(static)
    for (int i = 0; i < L; i++) memcpy(h.data() + (size_t)win[i] * DIM, x.data() + (size_t)i * DIM, DIM * sizeof(float));
    layer_norm(h.data(), ln_post_w.data(), ln_post_b.data(), L, h.data());
    int Hs = H, Ws = W;
    if (g.video) {
        Hs = H / 2;
        Ws = W / 2;
#pragma omp parallel for schedule(static)
        for (int n = 0; n < Hs * Ws; n++) {
            const int r = n / Ws, c = n % Ws;
            float* o = x.data() + (size_t)n * DIM;
            const float* a = h.data() + ((size_t)(2 * r) * W + 2 * c) * DIM;
            const float* b = a + DIM;
            const float* e = a + (size_t)W * DIM;
            const float* f = e + DIM;
            for (int i = 0; i < DIM; i++) o[i] = (a[i] + b[i] + e[i] + f[i]) * 0.25f;
        }
        std::swap(x, h);
    }
    if (trace) trace("ln_post", h.data(), Hs * Ws, DIM);

    // ---- cells: the 4 rows of a cell, channel-major (value d * 4 + k)
    const int N = g.tokens();
    std::vector<float> y((size_t)N * MERGED);
#pragma omp parallel for schedule(static)
    for (int u = 0; u < N; u++) {
        const int R = u / g.gw, C = u % g.gw;
        float* o = y.data() + (size_t)u * MERGED;
        for (int k = 0; k < 4; k++) {
            const float* s = h.data() + ((size_t)(2 * R + k / 2) * Ws + 2 * C + k % 2) * DIM;
            for (int d = 0; d < DIM; d++) o[d * 4 + k] = s[d];
        }
    }
    std::vector<float> o((size_t)N * OUT_DIM);
    if (dev) {
        dev->merge(y.data(), N, o.data());
    } else {
        std::vector<float> m1((size_t)N * ADAPT), m2((size_t)N * ADAPT);
        linear_fwd(adapter1, y.data(), MERGED, N, m1.data(), ADAPT);
        gelu_rows(m1.data(), N, ADAPT);
        linear_fwd(adapter2, m1.data(), ADAPT, N, m2.data(), ADAPT);
        gelu_rows(m2.data(), N, ADAPT);
        linear_fwd(out, m2.data(), ADAPT, N, o.data(), OUT_DIM);
    }
    if (out_f32) memcpy(out_f32, o.data(), o.size() * sizeof(float));
    if (out_bf16)
        for (size_t i = 0; i < o.size(); i++) out_bf16[i] = f2bf(o[i]);
}

}  // namespace muse_vision
