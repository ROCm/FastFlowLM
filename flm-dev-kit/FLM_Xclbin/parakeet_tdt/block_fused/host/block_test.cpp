// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Parakeet-TDT fused block products test: the 8 products of a Conformer block (ff1_up, ff1_down, qkv, o, pw1, pw2,
// ff2_up, ff2_down) with their activations kept in the memtiles (host/seq_gen.hpp).
//   checks:   o (bf16 y) vs an fp64 product of the same bfp16 operands; qkv bfp16 y vs the host packing of its bf16
//             y (bit-identical); ff1_up with SiLU (act 3) vs the host SiLU of the fp64 product
//   accuracy: --inputs <dir of <chunk>.npz with in0 / in11 / in23>, --goldens <fp32 dir>: one block, its products in
//             runs on the NPU (ff_up + SiLU + ff_down in one run), LN / attention / GLU + conv / residuals on the host
//             in the NPU kernels' numerics, against the fp32 golden
//   timing:   --time_T 63,375: the 8 products in one run (block input loaded once, block output read back once),
//             medians; each product alone in a run, and 4 times in one run (its cost inside a run)
//   ./run.exe --model <package> [--inputs <dir> --goldens <dir>] [--layers 0,11,23] [--iters 10]

#include <boost/program_options.hpp>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "audio/parakeet_tdt_common.hpp"
#include "audio/parakeet_tdt_encoder.hpp"
#include "npu_utils/npu_utils.hpp"
#include "typedef.hpp"
#include "npz.hpp"
#include "pack_w.hpp"
#include "seq_gen.hpp"

namespace po = boost::program_options;
using clk = std::chrono::steady_clock;
using namespace parakeet_block;
namespace bf = block_fused;

constexpr int D = 1024, FF = 4096, HEADS = 8, DH = 128;
enum { FF1U, FF1D, QKV, O, PW1, PW2, FF2U, FF2D, NPROD };
struct prod_info_t {
    const char* name;
    int K, N;
};
static const prod_info_t PRODS[NPROD] = {{"ff1_up", D, FF}, {"ff1_down", FF, D}, {"qkv", D, 3 * D}, {"o", D, D},
                                         {"pw1", D, 2 * D},  {"pw2", D, D},       {"ff2_up", D, FF},  {"ff2_down", FF, D}};

// read-back and load pitches per memtile (bytes)
constexpr size_t IN_PITCH = bf::MT_BIG - bf::MT_XA, OUT_PITCH = bf::MT_JUNK - bf::MT_XA;

static double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
static uint32_t strips_for(int T) { return (uint32_t)((T + 63) / 64); }

/// product p in the block flow: its x and y regions and y format
static bf::prod_t flow_prod(int p, uint32_t act_up = 3) {
    bf::prod_t c;
    c.k = PRODS[p].K;
    c.n = PRODS[p].N;
    const bool up = p == FF1U || p == FF2U, down = p == FF1D || p == FF2D;
    c.x_at = down ? bf::MT_BIG : bf::MT_XA;
    c.y_at = up || p == QKV || p == PW1 ? bf::MT_BIG : bf::MT_Y;
    c.act = up ? act_up : 0;
    return c;
}
static size_t chunks_of(int p) { return (size_t)PRODS[p].N / 512 * (PRODS[p].K / 128); }

struct layer_t {
    std::vector<float> W[NPROD], Wpos;
    std::vector<float> ln_g[5], ln_b[5];   // ff1, att, conv, ff2, out
    std::vector<float> u, v, dw, bn_scale, bn_shift;
    buffer<u8> wbo;
};

static void load_layer(layer_t& L, const parakeet_tdt_cpu::safetensors_file& st, int i) {
    const std::string p = "encoder.layers." + std::to_string(i) + ".";
    auto f = [&](const std::string& n) { return st.f32(p + n); };
    L.W[FF1U] = f("feed_forward1.linear1.weight");
    L.W[FF1D] = f("feed_forward1.linear2.weight");
    L.W[QKV] = f("self_attn.q_proj.weight");
    for (const char* n : {"self_attn.k_proj.weight", "self_attn.v_proj.weight"}) {
        const auto w = f(n);
        L.W[QKV].insert(L.W[QKV].end(), w.begin(), w.end());
    }
    L.Wpos = f("self_attn.relative_k_proj.weight");
    L.W[O] = f("self_attn.o_proj.weight");
    L.W[PW1] = f("conv.pointwise_conv1.weight");
    L.W[PW2] = f("conv.pointwise_conv2.weight");
    L.W[FF2U] = f("feed_forward2.linear1.weight");
    L.W[FF2D] = f("feed_forward2.linear2.weight");
    const char* lns[5] = {"norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"};
    for (int k = 0; k < 5; k++) {
        L.ln_g[k] = f(std::string(lns[k]) + ".weight");
        L.ln_b[k] = f(std::string(lns[k]) + ".bias");
    }
    L.u = f("self_attn.bias_u");
    L.v = f("self_attn.bias_v");
    L.dw = f("conv.depthwise_conv.weight");
    const auto g = f("conv.norm.weight"), b = f("conv.norm.bias"), m = f("conv.norm.running_mean"), var = f("conv.norm.running_var");
    L.bn_scale.resize(D);
    L.bn_shift.resize(D);
    for (int c = 0; c < D; c++) {
        L.bn_scale[c] = g[c] / std::sqrt(var[c] + 1e-5f);
        L.bn_shift[c] = b[c] - m[c] * L.bn_scale[c];
    }
}

struct err_t {
    double rel, cos;
};
static err_t compare(const float* a, const float* r, size_t n) {
    double se = 0, sr = 0, sa = 0, dot = 0;
    for (size_t i = 0; i < n; i++) {
        se += ((double)a[i] - r[i]) * ((double)a[i] - r[i]);
        sr += (double)r[i] * r[i];
        sa += (double)a[i] * a[i];
        dot += (double)a[i] * r[i];
    }
    return {std::sqrt(se / std::max(sr, 1e-30)), dot / std::max(std::sqrt(sr * sa), 1e-30)};
}

static int g_wait_mode = 0;   // 0: run.wait(timeout); 2: poll run.state()
static double g_last_start_ms = 0;   // start() -> completion of the last run

static void run_wait(xrt::run& r, const char* what) {
    const auto t0 = clk::now();
    r.start();
    ert_cmd_state st;
    if (g_wait_mode == 2) {
        while (true) {
            st = r.state();
            if (st == ERT_CMD_STATE_COMPLETED || st == ERT_CMD_STATE_ERROR || st == ERT_CMD_STATE_ABORT) break;
            if (clk::now() - t0 > std::chrono::milliseconds(10000)) break;
        }
    } else {
        st = r.wait(std::chrono::milliseconds(10000));
    }
    g_last_start_ms = ms_since(t0);
    if (st == ERT_CMD_STATE_COMPLETED) return;
    std::fprintf(stderr, "%s: run did not complete; holding the context 90 s\n", what);
    std::this_thread::sleep_for(std::chrono::seconds(90));
    std::exit(3);
}

struct npu_t {
    npu_app_manager* mgr;
    std::unique_ptr<npu_app> io;
    buffer<u8> in, out;
    std::map<std::string, std::unique_ptr<npu_app>> apps;
    bool merge = true;
    size_t g0[NPROD + 1] = {}, stream_chunks = 0;   // the products' first chunk in every column's stream

    /// products [p0, p0 + prods.size()) of the block, in a run of S strips
    bf::run_t run_of(int p0, const std::vector<bf::prod_t>& prods, uint32_t S) const {
        bf::run_t r;
        r.strips = S;
        r.prods = prods;
        r.w_words = g0[p0] / 2 * bf::CHUNK_WORDS;
        r.w_stream_chunks = stream_chunks;
        r.fence_words = 8 * OUT_PITCH / 4;
        r.in_pitch = IN_PITCH;
        r.out_pitch = OUT_PITCH;
        if (getenv("BF_PROBE")) r.probe_n = std::atoi(getenv("BF_PROBE"));
        r.timer = getenv("BF_PROF") != nullptr;
        return r;
    }
    npu_app& app(const std::string& key, const bf::run_t& r) {
        auto it = apps.find(key);
        if (it != apps.end()) return *it->second;
        auto a = std::make_unique<npu_app>(mgr->create_app());
        bf::gen_run(a->seq(), r, merge);
        return *apps.emplace(key, std::move(a)).first->second;
    }
    double run(npu_app& a, layer_t& L, const char* what) {
        const auto t0 = clk::now();
        xrt::run r = a.create_run(out, in, L.wbo);
        run_wait(r, what);
        return ms_since(t0);
    }
    /// one run with a load of x (bf16 [T][K]) into the XA region and a read-back of `read`; returns the out buffer
    const u8* run_io(layer_t& L, const std::string& key, bf::run_t r, const u16* x, int T, int K, uint32_t read_at, uint32_t read_bytes) {
        pack_l2(in.data(), IN_PITCH, x, T, K, K, r.strips);
        r.load_at = bf::MT_XA;
        r.load_bytes = bf::bfp16_bytes(K, r.strips);
        r.read_at = read_at;
        r.read_bytes = read_bytes;
        in.sync_to_device();
        run(app(key, r), L, key.c_str());
        out.sync_from_device();
        return out.data();
    }
};

/// profile builds (GEMM_PROF): cycle sums of the last run, from the last y strip of every core of a last product with
/// a bf16 y in the Y region (ys strips per y channel), read back from out
static void print_prof(const u8* out, uint32_t ys, const char* what) {
    const char* names[8] = {"call", "W wait", "X wait", "Y wait", "passes", "epilogue", "n pass", "calls"};
    double sum[8] = {}, mx[8] = {};
    for (uint32_t r = 0; r < 4; r++)
        for (uint32_t c = 0; c < 8; c++) {
            const uint32_t m = 2 * r + c / 4, k = c % 4;
            const uint32_t* q = (const uint32_t*)(out + m * OUT_PITCH + 4 * ((size_t)k * bf::YCORE_WORDS + (size_t)(ys - 1) * 4 * bf::YCORE_WORDS));
            for (int i = 0; i < 8; i++) sum[i] += q[i] / 32.0, mx[i] = std::max(mx[i], (double)q[i]);
            if (getenv("BF_PROF_ALL"))
                std::printf("  prof core (%u, %u): call %u W %u X %u Y %u pass %u epi %u n %u calls %u\n", r, c, q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
        }
    std::printf("  prof %s (mean over 32 cores, max):", what);
    for (int i = 0; i < 8; i++) std::printf(" %s %.0f (%.0f)", names[i], sum[i], mx[i]);
    const double np = std::max(sum[6], 1.0);
    std::printf("\n  per pass: call %.0f = pass %.0f + W wait %.0f + X wait %.0f + Y wait %.0f + epilogue %.0f + rest %.0f cycles\n", sum[0] / np, sum[4] / np,
                sum[1] / np, sum[2] / np, sum[3] / np, sum[5] / np, (sum[0] - sum[1] - sum[2] - sum[3] - sum[4] - sum[5]) / np);
}

/// weights of blocks [b0, b0 + K) in one buffer: every (column, parity) stream holds the blocks one after another
static buffer<u8> pack_blocks(npu_t& npu, const parakeet_tdt_cpu::safetensors_file& st, int b0, int K) {
    const size_t per_block = npu.g0[NPROD], stream = (size_t)K * per_block / 2;
    buffer<u8> bo = npu.io->create_bo_buffer<u8>(8 * 2 * stream * bf::CHUNK_WORDS * 4);
    for (int b = 0; b < K; b++) {
        layer_t l;
        load_layer(l, st, b0 + b);
        for (int p = 0; p < NPROD; p++) pack_w(bo.data(), l.W[p].data(), PRODS[p].N, PRODS[p].K, b * per_block + npu.g0[p], stream);
    }
    bo.sync_to_device();
    return bo;
}

// --- host row operations, in the NPU kernels' numerics (bf16 outputs)

static void layer_norm(const float* x, int T, const std::vector<float>& g, const std::vector<float>& b, u16* out, size_t pitch) {
#pragma omp parallel for
    for (int t = 0; t < T; t++) {
        const float* r = x + (size_t)t * D;
        double s = 0;
        for (int c = 0; c < D; c++) s += r[c];
        const float mu = (float)(s / D);
        double v = 0;
        for (int c = 0; c < D; c++) v += (double)(r[c] - mu) * (r[c] - mu);
        const float inv = 1.f / std::sqrt((float)(v / D) + 1e-5f);
        for (int c = 0; c < D; c++) out[(size_t)t * pitch + c] = f2bf((r[c] - mu) * inv * g[c] + b[c]);
    }
}

static float sigm(float x) { return 1.f / (1.f + std::exp(-x)); }

static void residual(float* x, const u16* y, int T, float s) {
#pragma omp parallel for
    for (int t = 0; t < T; t++)
        for (int c = 0; c < D; c++) x[(size_t)t * D + c] = rbf(x[(size_t)t * D + c] + s * bf2f(y[(size_t)t * D + c]));
}

/// rel_pos attention as in ../block_proto (bfp16 operands, bf16 scores, fp32 softmax); R [2T-1][1024] bf16
static void attention(const u16* qkv, const u16* Rb, const layer_t& L, int T, u16* out) {
    const int T8 = (T + 7) / 8 * 8, P = 2 * T - 1;
    const float scale = 1.f / std::sqrt((float)DH);
#pragma omp parallel for
    for (int h = 0; h < HEADS; h++) {
        std::vector<float> qu((size_t)T * DH), qv((size_t)T * DH), k((size_t)T * DH), R((size_t)P * DH), vt((size_t)DH * T8, 0.f),
            s(T8), p(T8);
        for (int t = 0; t < T; t++)
            for (int d = 0; d < DH; d++) {
                const float q = bf2f(qkv[(size_t)t * 3 * D + h * DH + d]);
                qu[(size_t)t * DH + d] = rbf(q + L.u[h * DH + d]);
                qv[(size_t)t * DH + d] = rbf(q + L.v[h * DH + d]);
                k[(size_t)t * DH + d] = bf2f(qkv[(size_t)t * 3 * D + D + h * DH + d]);
                vt[(size_t)d * T8 + t] = bf2f(qkv[(size_t)t * 3 * D + 2 * D + h * DH + d]);
            }
        for (int r = 0; r < P; r++)
            for (int d = 0; d < DH; d++) R[(size_t)r * DH + d] = bf2f(Rb[(size_t)r * D + h * DH + d]);
        for (size_t i = 0; i < qu.size(); i += 8) bfp16_round8(&qu[i]), bfp16_round8(&qv[i]), bfp16_round8(&k[i]);
        for (size_t i = 0; i < R.size(); i += 8) bfp16_round8(&R[i]);
        for (size_t i = 0; i < vt.size(); i += 8) bfp16_round8(&vt[i]);
        for (int i = 0; i < T; i++) {
            float mx = -1e30f;
            for (int j = 0; j < T; j++) {
                const float* a = &qu[(size_t)i * DH];
                const float* b = &k[(size_t)j * DH];
                const float* c = &qv[(size_t)i * DH];
                const float* r = &R[(size_t)(T - 1 - i + j) * DH];
                float ac = 0, bd = 0;
                for (int d = 0; d < DH; d++) ac += a[d] * b[d], bd += c[d] * r[d];
                s[j] = rbf((ac + bd) * scale);
                mx = std::max(mx, s[j]);
            }
            double sum = 0;
            for (int j = 0; j < T; j++) sum += (p[j] = std::exp(s[j] - mx));
            for (int j = 0; j < T8; j++) p[j] = j < T ? rbf((float)(p[j] / sum)) : 0.f;
            for (int j = 0; j < T8; j += 8) bfp16_round8(&p[j]);
            for (int d = 0; d < DH; d++) {
                const float* vv = &vt[(size_t)d * T8];
                float o = 0;
                for (int j = 0; j < T; j++) o += p[j] * vv[j];
                out[(size_t)i * D + h * DH + d] = f2bf(o);
            }
        }
    }
}

/// GLU, depthwise conv 9 ('same', zero padding), BatchNorm (folded), SiLU: G [T][2048] -> C [T][1024] bf16
static void conv_core(const u16* G, const layer_t& L, int T, u16* C) {
    std::vector<float> g((size_t)T * D);
#pragma omp parallel for
    for (int t = 0; t < T; t++)
        for (int c = 0; c < D; c++)
            g[(size_t)t * D + c] = rbf(bf2f(G[(size_t)t * 2 * D + c]) * sigm(bf2f(G[(size_t)t * 2 * D + D + c])));
#pragma omp parallel for
    for (int t = 0; t < T; t++)
        for (int c = 0; c < D; c++) {
            float a = 0;
            for (int k = 0; k < 9; k++) {
                const int tt = t + k - 4;
                if (tt >= 0 && tt < T) a += g[(size_t)tt * D + c] * L.dw[c * 9 + k];
            }
            const float v = rbf(a * L.bn_scale[c] + L.bn_shift[c]);
            C[(size_t)t * D + c] = f2bf(v * sigm(v));
        }
}

/// the block with its products on the NPU; x [T][1024] fp32 in place (bf16 residual). The products work row by row:
/// more than 384 rows go through them in pieces of up to 384 rows (one run each), the host glue sees all T rows.
static void npu_block(npu_t& npu, layer_t& L, float* x, int T, const std::vector<float>& pe) {
    const std::string tag = "/" + std::to_string((uintptr_t)&L);
    std::vector<u16> tmp((size_t)T * FF), y((size_t)T * 3 * D), piece((size_t)64 * bf::MAX_STRIPS * 3 * D);
    for (size_t i = 0; i < (size_t)T * D; i++) x[i] = rbf(x[i]);
    // runs of products p0.. whose first x is `xin`; the last product's bf16 y (N columns) -> y
    auto seg = [&](int p0, int count, const u16* xin, int N) {
        std::vector<bf::prod_t> prods;
        for (int p = p0; p < p0 + count; p++) prods.push_back(flow_prod(p));
        const uint32_t at = prods.back().y_at;
        for (int r0 = 0; r0 < T; r0 += 64 * (int)bf::MAX_STRIPS) {
            const int n = std::min(T - r0, 64 * (int)bf::MAX_STRIPS);
            const uint32_t S = strips_for(n);
            const u8* o = npu.run_io(L, "acc/" + std::to_string(p0) + "/" + std::to_string(n) + tag, npu.run_of(p0, prods, S),
                                     xin + (size_t)r0 * D, n, D, at, bf::bf16_bytes(N, S));
            unpack_l2_bf16(piece.data(), o, OUT_PITCH, n, N, S);
            std::copy(piece.begin(), piece.begin() + (size_t)n * N, y.begin() + (size_t)r0 * N);
        }
    };
    auto residual_y = [&](float s) { residual(x, y.data(), T, s); };
    auto ffn = [&](int ln, int up) {
        layer_norm(x, T, L.ln_g[ln], L.ln_b[ln], tmp.data(), D);
        seg(up, 2, tmp.data(), D);
        residual_y(0.5f);
    };
    ffn(0, FF1U);
    layer_norm(x, T, L.ln_g[1], L.ln_b[1], tmp.data(), D);
    seg(QKV, 1, tmp.data(), 3 * D);
    // positions: cached per T in the engine design (DESIGN.md 2.2); here fp32 on the host, rounded to bf16
    const int P = 2 * T - 1;
    std::vector<u16> Rb((size_t)P * D);
#pragma omp parallel for
    for (int r = 0; r < P; r++)
        for (int o = 0; o < D; o++) {
            float a = 0;
            for (int k = 0; k < D; k++) a += pe[(size_t)r * D + k] * L.Wpos[(size_t)o * D + k];
            Rb[(size_t)r * D + o] = f2bf(a);
        }
    std::vector<u16> ao((size_t)T * D);
    attention(y.data(), Rb.data(), L, T, ao.data());
    seg(O, 1, ao.data(), D);
    residual_y(1.f);
    layer_norm(x, T, L.ln_g[2], L.ln_b[2], tmp.data(), D);
    seg(PW1, 1, tmp.data(), 2 * D);
    std::vector<u16> cv((size_t)T * D);
    conv_core(y.data(), L, T, cv.data());
    seg(PW2, 1, cv.data(), D);
    residual_y(1.f);
    ffn(3, FF2U);
    std::vector<u16> o((size_t)T * D);
    layer_norm(x, T, L.ln_g[4], L.ln_b[4], o.data(), D);
    for (size_t i = 0; i < o.size(); i++) x[i] = bf2f(o[i]);
}

/// bfp16 (as the weights are packed) of W [N][K], decoded
static std::vector<float> w_bfp16(const std::vector<float>& W) {
    std::vector<float> wf(W.size());
    for (size_t i = 0; i < wf.size(); i += 8) {
        uint16_t b[8];
        uint8_t blk[9];
        for (int q = 0; q < 8; q++) b[q] = f2bf(W[i + q]);
        encode_block(blk, b);
        decode_block(&wf[i], blk);
    }
    return wf;
}
/// fp64 product of x [T][K] and w [N][K]
static std::vector<float> host_product(const std::vector<float>& xf, const std::vector<float>& wf, int T, int K, int N) {
    std::vector<float> y((size_t)T * N);
#pragma omp parallel for
    for (int t = 0; t < T; t++)
        for (int n = 0; n < N; n++) {
            double a = 0;
            for (int k = 0; k < K; k++) a += (double)xf[(size_t)t * K + k] * wf[(size_t)n * K + k];
            y[(size_t)t * N + n] = (float)a;
        }
    return y;
}

/// 9-byte blocks of rows < T that differ between two sets of bfp16 memtile images (K columns)
static size_t diff_blocks(const u8* a, const u8* b, size_t pitch, int T, int K, uint32_t S) {
    size_t n = 0;
    for (uint32_t r = 0; r < 4; r++)
        for (uint32_t kc = 0; kc < (uint32_t)K / 128; kc++) {
            const uint32_t m = 2 * r + (kc / 2) % 2;
            for (uint32_t s = 0; s < S; s++) {
                const size_t off = m * pitch + l2_strip_off(S, kc) + (size_t)s * 2 * 2304;
                for (int kt = 0; kt < 16; kt++)
                    for (int i = 0; i < 16; i++) {
                        if ((int)strip_row(S, r, s, i) >= T) continue;
                        const size_t o = off + ((kt * 2 + i / 8) * 8 + i % 8) * 9;
                        if (std::memcmp(a + o, b + o, 9)) n++;
                    }
            }
        }
    return n;
}

#include "glue_test.hpp"

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "glue") return glue_test::glue_main(argc - 1, argv + 1);
    std::string model, inputs, goldens, chunks_arg, layers_arg, time_arg, xclbin;
    uint32_t iters, threads, time_layer, merge, check_T, split_runs, idle_ms;
    std::string kblocks_arg;
    po::options_description desc("parakeet_tdt block_fused test");
    desc.add_options()("help,h", "help")
        ("model", po::value<std::string>(&model)->default_value(""), "model package dir (model.safetensors)")
        ("inputs", po::value<std::string>(&inputs)->default_value(""), "dir of <chunk>.npz: in<k>")
        ("goldens", po::value<std::string>(&goldens)->default_value(""), "fp32 goldens dir (block<k>)")
        ("chunks", po::value<std::string>(&chunks_arg)->default_value("longmax_test-clean_5639-40744__c0,long40_test-other_533-131562__c0,fleurs_en-short-10"), "chunk files")
        ("layers", po::value<std::string>(&layers_arg)->default_value("0,11,23"), "blocks")
        ("time_T", po::value<std::string>(&time_arg)->default_value("63,375"), "timing: frames (empty: no timing)")
        ("time_layer", po::value<uint32_t>(&time_layer)->default_value(11), "timing: the block whose weights are used")
        ("check_T", po::value<uint32_t>(&check_T)->default_value(375), "checks: frames (0: skip)")
        ("iters", po::value<uint32_t>(&iters)->default_value(10), "timed repeats")
        ("split", po::value<uint32_t>(&split_runs)->default_value(1), "1: per-product split (alone, 4 in a run)")
        ("merge", po::value<uint32_t>(&merge)->default_value(1), "1: register writes merged into blockwrites")
        ("threads", po::value<uint32_t>(&threads)->default_value(6), "host threads")
        ("wait", po::value<int>(&g_wait_mode)->default_value(0), "0: run.wait(timeout), 2: poll run.state()")
        ("kblocks", po::value<std::string>(&kblocks_arg)->default_value(""), "timing: K blocks per run (real weights of blocks 0..K-1), e.g. 1,2,4,24")
        ("idle_ms", po::value<uint32_t>(&idle_ms)->default_value(0), "timing: host idle gap before each timed run (ms)")
        ("xclbin", po::value<std::string>(&xclbin)->default_value("build/xclbins/block_fused.xclbin"), "block_fused xclbin");
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    if (vm.count("help")) {
        std::cout << desc << "\n";
        return 0;
    }
    if (model.empty()) {
        std::cerr << "--model is required\n";
        return 1;
    }
    auto split = [](const std::string& s) {
        std::vector<std::string> v;
        std::stringstream ss(s);
        for (std::string t; std::getline(ss, t, ',');)
            if (!t.empty()) v.push_back(t);
        return v;
    };
    omp_set_num_threads(threads);
    setenv("PARAKEET_THREADS", std::to_string(threads).c_str(), 0);

    const parakeet_tdt_cpu::safetensors_file st(model + "/model.safetensors");
    parakeet_tdt_encoder host_enc(st);

    xrt::device device(0);
    npu_xclbin_manager xmgr(npu_device::device_npu2, &device, false);
    npu_t npu;
    npu.mgr = xmgr.register_xclbin(xclbin);
    npu.io = std::make_unique<npu_app>(npu.mgr->create_app());
    npu.in = npu.io->create_bo_buffer<u8>(8 * IN_PITCH);
    npu.out = npu.io->create_bo_buffer<u8>(8 * OUT_PITCH + 8 * bf::FENCE_WORDS * 4);
    npu.merge = merge != 0;
    std::fill(npu.out.data(), npu.out.data() + 8 * OUT_PITCH, (u8)0);
    npu.out.sync_to_device();
    for (int p = 0; p < NPROD; p++) npu.g0[p + 1] = npu.g0[p] + chunks_of(p);
    npu.stream_chunks = npu.g0[NPROD] / 2;

    std::vector<int> layers;
    for (auto& s : split(layers_arg)) layers.push_back(std::stoi(s));
    if (std::find(layers.begin(), layers.end(), (int)time_layer) == layers.end()) layers.push_back((int)time_layer);
    std::map<int, std::unique_ptr<layer_t>> L;
    const size_t wbytes = 8 * 2 * npu.stream_chunks * bf::CHUNK_WORDS * 4;
    for (int i : layers) {
        auto l = std::make_unique<layer_t>();
        load_layer(*l, st, i);
        l->wbo = npu.io->create_bo_buffer<u8>(wbytes);
        for (int p = 0; p < NPROD; p++) pack_w(l->wbo.data(), l->W[p].data(), PRODS[p].N, PRODS[p].K, npu.g0[p], npu.stream_chunks);
        l->wbo.sync_to_device();
        L[i] = std::move(l);
    }
    std::printf("block_fused: 8 products with the activations in the memtiles (bfp16 x and weights); weights %.2f MB per block\n", wbytes / 1e6);

    // --- checks
    if (check_T) {
        layer_t& TL = *L[(int)time_layer];
        const int T = (int)check_T;
        const uint32_t S = strips_for(T);
        std::vector<u16> xr((size_t)T * D);
        const float xs = getenv("BF_XSCALE") ? (float)std::atof(getenv("BF_XSCALE")) : 1.f;
        for (size_t i = 0; i < xr.size(); i++) xr[i] = f2bf(xs * std::sin(0.37f * (float)i) * (1.f + (float)(i % 97) / 13.f));
        std::vector<float> xf((size_t)T * D);
        {
            std::vector<u8> img(8 * IN_PITCH);
            pack_l2(img.data(), IN_PITCH, xr.data(), T, D, D, S);
            unpack_l2(xf.data(), img.data(), IN_PITCH, T, D, S);
        }
        // o: bf16 y vs fp64
        {
            const u8* o = npu.run_io(TL, "chk/o", npu.run_of(O, {flow_prod(O)}, S), xr.data(), T, D, bf::MT_Y, bf::bf16_bytes(D, S));
            std::vector<u16> y((size_t)T * D);
            unpack_l2_bf16(y.data(), o, OUT_PITCH, T, D, S);
            const auto yr = host_product(xf, w_bfp16(TL.W[O]), T, D, D);
            std::vector<float> yn(y.size()), yrb(y.size());
            for (size_t i = 0; i < y.size(); i++) yn[i] = bf2f(y[i]), yrb[i] = rbf(yr[i]);
            const err_t e = compare(yn.data(), yr.data(), yn.size()), eb = compare(yrb.data(), yr.data(), yn.size());
            std::printf("check T %d (S %u): o bf16 y vs fp64 product of the same bfp16 operands rel %.2e cos %.7f (bf16 rounding alone rel %.2e)\n",
                        T, S, e.rel, e.cos, eb.rel);
            if (getenv("BF_DIAG")) {
                // relative error per (16-row strip, 64-column block): '.' < 1e-2, 'o' < 0.3, 'X' otherwise
                for (int r0 = 0; r0 < T; r0 += 16) {
                    std::printf("  rows %3d ", r0);
                    for (int c0 = 0; c0 < D; c0 += 64) {
                        double se = 0, sr = 0;
                        for (int t = r0; t < std::min(T, r0 + 16); t++)
                            for (int n = c0; n < c0 + 64; n++) {
                                const double d = yn[(size_t)t * D + n] - yr[(size_t)t * D + n];
                                se += d * d;
                                sr += (double)yr[(size_t)t * D + n] * yr[(size_t)t * D + n];
                            }
                        const double rel = std::sqrt(se / std::max(sr, 1e-30));
                        std::printf("%c", rel < 1e-2 ? '.' : rel < 0.3 ? 'o' : 'X');
                    }
                    std::printf("\n");
                }
                // which row / column of the reference best matches a few npu values
                for (int t : {0, 1, 16, 96}) {
                    int bn = -1, bt = -1;
                    for (int tt = 0; tt < T && bn < 0; tt++)
                        for (int n = 0; n < D; n++)
                            if (std::fabs(yr[(size_t)tt * D + n] - yn[(size_t)t * D + 0]) < 1e-3f * std::fabs(yr[(size_t)tt * D + n]) + 1e-6f) {
                                bn = n;
                                bt = tt;
                                break;
                            }
                    std::printf("  npu y[%d][0] = %g ref y[%d][0] = %g; first ref match at [%d][%d]\n", t, yn[(size_t)t * D], t, yr[(size_t)t * D], bt, bn);
                }
            }
        }
        // qkv: bfp16 y (act 2) vs the host packing of its bf16 y (act 0)
        {
            bf::prod_t c0 = flow_prod(QKV), c2 = c0;
            c2.act = 2;
            const u8* o = npu.run_io(TL, "chk/qkv0", npu.run_of(QKV, {c0}, S), xr.data(), T, D, bf::MT_BIG, bf::bf16_bytes(3 * D, S));
            std::vector<u16> y((size_t)T * 3 * D);
            unpack_l2_bf16(y.data(), o, OUT_PITCH, T, 3 * D, S);
            std::vector<u8> ref(8 * OUT_PITCH);
            pack_l2(ref.data(), OUT_PITCH, y.data(), T, 3 * D, 3 * D, S);
            o = npu.run_io(TL, "chk/qkv2", npu.run_of(QKV, {c2}, S), xr.data(), T, D, bf::MT_BIG, bf::bfp16_bytes(3 * D, S));
            const size_t nd = diff_blocks(o, ref.data(), OUT_PITCH, T, 3 * D, S);
            std::vector<float> a((size_t)T * 3 * D), b((size_t)T * 3 * D);
            unpack_l2(a.data(), o, OUT_PITCH, T, 3 * D, S);
            unpack_l2(b.data(), ref.data(), OUT_PITCH, T, 3 * D, S);
            const err_t e = compare(a.data(), b.data(), a.size());
            std::printf("check: qkv bfp16 y vs host packing of its bf16 y: 9-byte blocks differing %zu of %zu; decoded rel %.2e\n", nd,
                        (size_t)T * 3 * D / 8, e.rel);
        }
        // ff1_up with SiLU (act 3) vs the host SiLU of the fp64 product
        {
            const u8* o = npu.run_io(TL, "chk/up3", npu.run_of(FF1U, {flow_prod(FF1U)}, S), xr.data(), T, D, bf::MT_BIG, bf::bfp16_bytes(FF, S));
            std::vector<float> a((size_t)T * FF);
            unpack_l2(a.data(), o, OUT_PITCH, T, FF, S);
            const auto yr = host_product(xf, w_bfp16(TL.W[FF1U]), T, D, FF);
            std::vector<float> ref(yr.size());
            std::vector<u16> refb(yr.size());
            for (size_t i = 0; i < yr.size(); i++) {
                const float h = rbf(yr[i]);
                ref[i] = h / (1.f + std::exp(-h));
                refb[i] = f2bf(ref[i]);
            }
            std::vector<u8> img(8 * OUT_PITCH);
            pack_l2(img.data(), OUT_PITCH, refb.data(), T, FF, FF, S);
            std::vector<float> floor_v(yr.size());
            unpack_l2(floor_v.data(), img.data(), OUT_PITCH, T, FF, S);
            const err_t e = compare(a.data(), ref.data(), a.size()), ef = compare(floor_v.data(), ref.data(), a.size());
            const size_t nd = diff_blocks(o, img.data(), OUT_PITCH, T, FF, S);
            if (getenv("BF_DIAG")) {
                // error of the npu SiLU by |h| range (h = the bf16 product)
                const float edges[] = {0.f, 0.5f, 1.f, 2.f, 4.f, 8.f, 1e30f};
                for (int b = 0; b + 1 < 7; b++) {
                    double se = 0, sr = 0, sb = 0;
                    size_t cnt = 0;
                    for (size_t i = 0; i < yr.size(); i++) {
                        const float h = std::fabs(rbf(yr[i]));
                        if (h < edges[b] || h >= edges[b + 1]) continue;
                        cnt++;
                        se += ((double)a[i] - ref[i]) * ((double)a[i] - ref[i]);
                        sb += ((double)floor_v[i] - ref[i]) * ((double)floor_v[i] - ref[i]);
                        sr += (double)ref[i] * ref[i];
                    }
                    std::printf("  |h| in [%g, %g): %zu values, npu rel %.2e, host packing rel %.2e\n", edges[b], edges[b + 1], cnt,
                                std::sqrt(se / std::max(sr, 1e-30)), std::sqrt(sb / std::max(sr, 1e-30)));
                }
            }
            std::printf("check: ff1_up + SiLU (bfp16 y) vs host SiLU of the fp64 product rel %.2e cos %.7f (host bfp16 packing alone rel %.2e); "
                        "9-byte blocks differing from the host packing %zu of %zu\n", e.rel, e.cos, ef.rel, nd, (size_t)T * FF / 8);
        }
        std::fflush(stdout);
    }

    // --- accuracy
    if (!inputs.empty())
        for (const auto& cid : split(chunks_arg)) {
            const auto in = npz::load(inputs + "/" + cid + ".npz");
            const auto gold = npz::load(goldens + "/" + cid + ".npz");
            for (int k : layers) {
                if (!in.count("in" + std::to_string(k))) continue;
                auto x = in.at("in" + std::to_string(k)).as<float>();
                const int T = (int)(x.size() / D);
                std::vector<float> pe;
                host_enc.positions(T, pe);
                std::vector<float> xh = x;
                host_enc.block(k, xh.data(), T, pe.data());
                npu_block(npu, *L[k], x.data(), T, pe);
                const auto g = gold.at("block" + std::to_string(k)).as<float>();
                const err_t eg = compare(x.data(), g.data(), x.size()), eh = compare(x.data(), xh.data(), x.size()),
                            hg = compare(xh.data(), g.data(), x.size());
                std::printf("%-40s T %3d block %2d | npu vs golden rel %.2e cos %.7f | vs host rel %.2e cos %.7f | host vs golden %.2e\n",
                            cid.c_str(), T, k, eg.rel, eg.cos, eh.rel, eh.cos, hg.rel);
                std::fflush(stdout);
            }
        }

    // --- timing on block time_layer's weights
    layer_t& TL = *L[(int)time_layer];
    for (size_t i = 0; i < 8 * IN_PITCH; i++) npu.in.data()[i] = (u8)(i * 2654435761u >> 24);
    npu.in.sync_to_device();
    for (const auto& ts : split(time_arg)) {
        const int T = std::stoi(ts);
        const uint32_t S = strips_for(T);
        if (S > bf::MAX_STRIPS) {
            std::printf("T %d: %u strips per core > %u, not supported by this flow (one round only)\n", T, S, bf::MAX_STRIPS);
            continue;
        }
        auto timed = [&](const std::string& key, const bf::run_t& r) {
            npu_app& a = npu.app(key, r);
            std::vector<double> t;
            for (uint32_t i = 0; i <= iters; i++) {
                if (idle_ms) std::this_thread::sleep_for(std::chrono::milliseconds(idle_ms));
                const double ms = npu.run(a, TL, key.c_str());
                if (i) t.push_back(ms);
            }
            return t;
        };
        double gf_all = 0;
        for (int p = 0; p < NPROD; p++) gf_all += 2.0 * T * PRODS[p].K * PRODS[p].N * 1e-9;
        std::printf("T %d (S %u: %u rows computed), block %u weights, medians of %u runs:\n", T, S, 64 * S, time_layer, iters);
        std::vector<bf::prod_t> chain;
        for (int p = 0; p < NPROD; p++) chain.push_back(flow_prod(p));
        if (split_runs) {
            double sum_in = 0;
            for (int p = 0; p < NPROD; p++) {
                const bf::prod_t c = flow_prod(p);
                const auto t1 = timed("one/" + std::to_string(p) + "/" + ts, npu.run_of(p, {c}, S));
                bf::run_t r4 = npu.run_of(p, {c, c, c, c}, S);
                r4.w_words = 0;
                r4.w_stream_chunks = npu.stream_chunks;
                const auto t4 = timed("four/" + std::to_string(p) + "/" + ts, r4);
                const double m1 = median(t1), in_run = (median(t4) - m1) / 3;
                sum_in += in_run;
                const double gf = 2.0 * T * PRODS[p].K * PRODS[p].N * 1e-9;
                const double wmb = chunks_of(p) * 8 * bf::CHUNK_WORDS * 4 / 1e6;
                std::printf("  %-9s %4d x %4d x %4d  alone %7.3f ms | inside a run %7.3f ms = %5.2f TFLOPS, %5.1f GB/s of weights\n", PRODS[p].name,
                            T, PRODS[p].K, PRODS[p].N, m1, in_run, gf / in_run, wmb / in_run);
            }
            std::printf("  sum inside a run %.3f ms\n", sum_in);
        }
        for (int xw = 1; xw >= 0; xw--) {
            bf::run_t r = npu.run_of(0, chain, S);
            r.x_wait = xw != 0;
            r.load_at = bf::MT_XA;
            r.load_bytes = bf::bfp16_bytes(D, S);
            r.read_at = bf::MT_Y;
            r.read_bytes = bf::bf16_bytes(D, S);
            const auto tc = timed("chain/" + std::to_string(xw) + "/" + ts, r);
            const double m = median(tc);
            const double io = 8.0 * (r.load_bytes + r.read_bytes);
            std::printf("  all 8 in one run (%s) %.3f ms (min %.3f max %.3f) = %.2f TFLOPS (real rows); DDR %.2f MB (weights %.2f, in %.2f, out %.2f) = %.1f GB/s\n",
                        xw ? "down x waits for up y" : "no wait", m, *std::min_element(tc.begin(), tc.end()), *std::max_element(tc.begin(), tc.end()),
                        gf_all / m, (wbytes + io) / 1e6, wbytes / 1e6, 8.0 * r.load_bytes / 1e6, 8.0 * r.read_bytes / 1e6, (wbytes + io) / m * 1e-6);
            if (getenv("BF_PROF")) {
                npu.out.sync_from_device();
                print_prof(npu.out.data(), 2 * S, "chain");
            }
        }
        std::fflush(stdout);
    }

    // --- K blocks per run: the 8-product chain K times (blocks 0..K-1), block input loaded once, last block's y read once.
    // Glue is not on chip: products after glue read the block-input region (stand-in), as in the one-block chain.
    if (!kblocks_arg.empty())
        for (const auto& ts : split(time_arg)) {
            const int T = std::stoi(ts);
            const uint32_t S = strips_for(T);
            if (S > bf::MAX_STRIPS) continue;
            for (const auto& ks : split(kblocks_arg)) {
                const int K = std::stoi(ks);
                const auto tp = clk::now();
                buffer<u8> wk = pack_blocks(npu, st, 0, K);
                const double pack_ms = ms_since(tp);
                std::vector<bf::prod_t> chain;
                for (int b = 0; b < K; b++)
                    for (int p = 0; p < NPROD; p++) chain.push_back(flow_prod(p));
                bf::run_t r = npu.run_of(0, chain, S);
                r.w_words = 0;
                r.w_stream_chunks = (size_t)K * npu.g0[NPROD] / 2;
                r.seg_prods = NPROD;
                r.load_at = bf::MT_XA;
                r.load_bytes = bf::bfp16_bytes(D, S);
                r.read_at = bf::MT_Y;
                r.read_bytes = bf::bf16_bytes(D, S);
                const std::string key = "k/" + ks + "/" + ts;
                npu_app& a = npu.app(key, r);
                std::vector<double> t, ts_only;
                for (uint32_t i = 0; i <= iters; i++) {
                    if (idle_ms) std::this_thread::sleep_for(std::chrono::milliseconds(idle_ms));
                    const auto t0 = clk::now();
                    xrt::run run = a.create_run(npu.out, npu.in, wk);
                    run_wait(run, key.c_str());
                    const double ms = ms_since(t0);
                    if (i) t.push_back(ms), ts_only.push_back(g_last_start_ms);
                }
                // the last block's output must be bit-identical to a one-block run on block K-1's weights
                npu.out.sync_from_device();
                if (getenv("BF_PROF")) print_prof(npu.out.data(), 2 * S, key.c_str());
                std::vector<u8> yk(npu.out.data(), npu.out.data() + 8 * OUT_PITCH);
                buffer<u8> w1 = pack_blocks(npu, st, K - 1, 1);
                std::vector<bf::prod_t> one;
                for (int p = 0; p < NPROD; p++) one.push_back(flow_prod(p));
                bf::run_t r1 = npu.run_of(0, one, S);
                r1.load_at = r.load_at;
                r1.load_bytes = r.load_bytes;
                r1.read_at = r.read_at;
                r1.read_bytes = r.read_bytes;
                npu_app& a1 = npu.app("k1ref/" + ts, r1);
                xrt::run run1 = a1.create_run(npu.out, npu.in, w1);
                run_wait(run1, "k1ref");
                npu.out.sync_from_device();
                size_t ndiff = 0;
                for (uint32_t m = 0; m < 8; m++)
                    for (size_t i = 0; i < r.read_bytes; i++) ndiff += yk[m * OUT_PITCH + i] != npu.out.data()[m * OUT_PITCH + i];
                const double m = median(t), m_s = median(ts_only);
                const double wmb = (double)K * 8 * 2 * npu.stream_chunks * bf::CHUNK_WORDS * 4 / 1e6, io = 8.0 * (r.load_bytes + r.read_bytes) / 1e6;
                std::printf("T %d K %2d blocks in one run (wait %d): run %.3f ms (min %.3f max %.3f; start->done %.3f) = %.3f ms per block; "
                            "DDR %.2f MB = %.1f GB/s; last block y vs one-block run: %zu bytes differ (pack %.0f ms)\n",
                            T, K, g_wait_mode, m, *std::min_element(t.begin(), t.end()), *std::max_element(t.begin(), t.end()), m_s, m / K,
                            wmb + io, (wmb + io) / m, ndiff, pack_ms);
                std::fflush(stdout);
            }
        }
    return 0;
}
