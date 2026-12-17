// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Test of the Qwen4 prefill overlay: bfp16 dequant_mm (runtime m, fused GLU) of the weight units
// the decode engine keeps (FLM_DLL/detail/qwen4_moe_npu/qwen4_moe_decode.cpp), Q4_K and Q8_0.
//
//   1. Qwen4-35B-A3B's products on random q4nx weights, packed as the engine packs them:
//      routed experts (Q4_K gate | up GLU, down), the dense rounds (Q8_0: mHC down / up,
//      shared expert gate | up GLU and down, out, in_proj of both mixers). Row counts 64 .. 2048:
//      fp64 error, rows bit for bit against the case's 2048-row run, nothing past covered.
//   2. expert batches: several experts with different row counts (several m) in one run,
//      bit for bit against the single-expert runs
//   3. soak: random cases and row counts, each bit for bit against its first run
//   4. speed: every case at 2048 rows; one layer's experts at 2048 tokens (top 8 of 256)
//
//   run.exe [--iters N] [--soak N] [--experts N]

#include <bits/stdc++.h>
#include <boost/program_options.hpp>
#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "overlay_host.hpp"

namespace po = boost::program_options;
using clk = std::chrono::steady_clock;
using overlay::UNIT;

static constexpr uint32_t LMAX = 2048;
static const bf16 SENTINEL = bf16(12345.0f);
static constexpr int FMT_Q4K = overlay::DQ_FMT_Q4K, FMT_Q8 = overlay::DQ_FMT_Q8;
static constexpr size_t Q4K_BYTES = 4736, Q80_BYTES = 8704;
// Qwen4-35B-A3B
static constexpr int D = 2048, HC = 4, HCD = 8192, HC_RANK = 256, FF = 512, SFF = 512, QD = 4096;
static constexpr int IN_GDN = 12352, IN_ATTN = 9216, NE = 256, TOPK = 8;

template <typename F>
static double time_us(F&& f, int iters) {
    for (int i = 0; i < 2; i++) f();
    clk::time_point t0 = clk::now();
    for (int i = 0; i < iters; i++) f();
    return std::chrono::duration<double, std::micro>(clk::now() - t0).count() / iters;
}

static uint16_t f2bf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}
static float bf2f(uint16_t v) {
    const uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// ---- q4nx matrices: [row block 32][column block 256] blocks --------------------------
struct qm {
    int fmt = FMT_Q4K;
    int N = 0, K = 0;
    std::vector<u8> data;
    std::vector<float> W;        // dequantized, [N][K]

    size_t bb() const { return fmt == FMT_Q4K ? Q4K_BYTES : Q80_BYTES; }
    const u8* block(int rb, int cb) const { return data.data() + ((size_t)rb * (K / 256) + cb) * bb(); }

    qm(int fmt, int N, int K, uint32_t seed) : fmt(fmt), N(N), K(K) {
        const int RB = N / 32, CB = K / 256;
        data.resize((size_t)RB * CB * bb());
        W.resize((size_t)N * K);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < RB * CB; i++) {
            std::mt19937 rng(seed * 7919u + i);
            std::uniform_int_distribution<int> byte(0, 255), six(0, 63), q8(-127, 127);
            std::uniform_real_distribution<float> uni(0.0f, 1.0f);
            u8* b = data.data() + (size_t)i * bb();
            const int rb = i / CB, cb = i % CB;
            if (fmt == FMT_Q4K) {
                // s8[8][32], m8[8][32], qs[256][16], bf16 S[32], bf16 M[32] (negated): w ~ +-0.02
                for (int k = 0; k < 256; k++) { b[k] = (u8)six(rng); b[256 + k] = (u8)six(rng); }
                for (int k = 0; k < 4096; k++) b[512 + k] = (u8)byte(rng);
                uint16_t* S = reinterpret_cast<uint16_t*>(b + 4608);
                uint16_t* M = reinterpret_cast<uint16_t*>(b + 4672);
                for (int r = 0; r < 32; r++) { S[r] = f2bf(4e-5f + 8e-5f * uni(rng)); M[r] = f2bf(-3e-4f - 6e-4f * uni(rng)); }
                for (int c = 0; c < 256; c++)
                    for (int r = 0; r < 32; r++) {
                        const int g = c / 32, byt = b[512 + c * 16 + r / 2];
                        const int q = r % 2 ? byt >> 4 : byt & 15;
                        W[(size_t)(32 * rb + r) * K + 256 * cb + c] = (float)q * (bf2f(S[r]) * b[g * 32 + r]) + bf2f(M[r]) * b[256 + g * 32 + r];
                    }
            } else {
                // bf16 d[8][32], int8 q[256][32]
                uint16_t* d = reinterpret_cast<uint16_t*>(b);
                for (int k = 0; k < 256; k++) d[k] = f2bf(1e-4f + 4e-4f * uni(rng));
                for (int k = 0; k < 8192; k++) b[512 + k] = (u8)(int8_t)q8(rng);
                for (int c = 0; c < 256; c++)
                    for (int r = 0; r < 32; r++)
                        W[(size_t)(32 * rb + r) * K + 256 * cb + c] = (float)(int8_t)b[512 + c * 32 + r] * bf2f(d[(c / 32) * 32 + r]);
            }
        }
    }
};

// ---- the decode engine's packers (copies: qwen4_moe_decode.cpp) ----------------------
static void q8_to_npu(u8* dst, const u8* src, int h, float ds) {
    for (int g = 0; g < 8; g++)
        for (int i = 0; i < 16; i++) {
            uint16_t d;
            memcpy(&d, src + 2 * (g * 32 + 16 * h + i), 2);
            if (ds != 1.0f) d = f2bf(bf2f(d) * ds);
            memcpy(dst + 2 * (16 * g + i), &d, 2);
        }
    for (int hp = 0; hp < 2; hp++)
        for (int kt = 0; kt < 32; kt++)
            for (int r = 0; r < 8; r++) {
                const int row = 16 * h + 8 * hp + r;
                u8* d = dst + 256 + 2048 * hp + 64 * kt + 8 * r;
                for (int k = 0; k < 8; k++) d[k] = src[512 + (8 * kt + k) * 32 + row];
            }
    memset(dst + 4352, 0, UNIT - 4352);
}

static void q4k_to_npu(u8* dst, const u8* src) {
    for (int H = 0; H < 2; H++)
        for (int par = 0; par < 2; par++) {
            const int hp = 2 * H + par;
            for (int r = 0; r < 8; r++) {
                const int row = 16 * H + 2 * r + par;
                for (int g = 0; g < 8; g++) {
                    dst[hp * 64 + g * 8 + r] = src[g * 32 + row];
                    dst[256 + hp * 64 + g * 8 + r] = src[256 + g * 32 + row];
                }
                memcpy(dst + 4608 + hp * 16 + 2 * r, src + 4608 + 2 * row, 2);
                memcpy(dst + 4672 + hp * 16 + 2 * r, src + 4672 + 2 * row, 2);
            }
        }
    for (int H = 0; H < 2; H++)
        for (int kt = 0; kt < 32; kt++) {
            u8* d0 = dst + 512 + 2048 * H + 32 * kt;
            u8* d1 = d0 + 1024;
            for (int r = 0; r < 8; r++)
                for (int k = 0; k < 8; k += 2) {
                    const u8 a = src[512 + (8 * kt + k) * 16 + 8 * H + r], b = src[512 + (8 * kt + k + 1) * 16 + 8 * H + r];
                    d0[(r * 8 + k) / 2] = (u8)((a & 0x0F) | (b << 4));
                    d1[(r * 8 + k) / 2] = (u8)((a >> 4) | (b & 0xF0));
                }
        }
}

/// a dense decode round (plan()), as the overlay addresses it; force_nb: the unit count per group
static overlay::dq_weights plan(int N, int K, int force_nb = 0) {
    overlay::dq_weights w;
    w.fmt = FMT_Q8;
    w.U = N / 16;
    const int cols = K / 256;
    int S = (cols + 15) / 16;
    while (cols % S || 16 % S) S++;
    w.S = S;
    w.nc = cols / S;
    const int per = (int)(w.U + 16 / S - 1) / (16 / S);
    int best = 1 << 30;
    for (int nb = 1; nb <= 6; nb++) {
        const int G = (per + nb - 1) / nb, cost = G * (nb + 1);
        if (force_nb ? nb == force_nb : cost <= best) { best = cost; w.nb = nb; w.G = G; }
    }
    w.w_ch = (size_t)w.G * w.nc * w.nb * UNIT;
    return w;
}

/// the stacked Q8_0 matrices of a round into buf (pack())
static void pack(const overlay::dq_weights& r, const std::vector<const qm*>& parts, u8* buf, float ds = 1.0f) {
    std::vector<int> first(parts.size() + 1, 0);
    for (size_t p = 0; p < parts.size(); p++) first[p + 1] = first[p] + parts[p]->N / 16;
    const int cps = 16 / r.S;
    const int64_t n = (int64_t)16 * r.G * r.nc * r.nb;
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        const int b = (int)(i % r.nb), cb = (int)(i / r.nb % r.nc), g = (int)(i / ((int64_t)r.nb * r.nc) % r.G);
        const int c = (int)(i / ((int64_t)r.nb * r.nc * r.G));
        const int s = c / cps, u = ((c % cps) * r.G + g) * r.nb + b;
        u8* dst = buf + r.base + c * r.w_ch + (((size_t)g * r.nc + cb) * r.nb + b) * UNIT;
        if (u >= (int)r.U) { memset(dst, 0, UNIT); continue; }
        size_t p = 0;
        while (u >= first[p + 1]) p++;
        const int lu = u - first[p];
        q8_to_npu(dst, parts[p]->block(lu / 2, s * r.nc + cb), lu % 2, ds);
    }
}

// ---- cases ----------------------------------------------------------------------------
/// one product: its weights on the device, fp64 truth from the dequantized rows
struct dq_case {
    std::string name;
    int fmt, act;
    uint32_t Din;                  // x columns (K, or 512 for K 256: zero padded)
    uint32_t Dy;                   // output columns of interest
    uint32_t groups, pitch;        // per job
    overlay::dq_weights w;
    buffer<u8>* wbo = nullptr;     // weights
    buffer<bf16>* xbo = nullptr;   // x [LMAX..][Din]
    buffer<u8>* xbb = nullptr;     // dqx: xbo in the xbfp.hpp layout, xb_nb blocks per k tile
    uint32_t xb_nb = 0;
    // output column n: row a (plain), silu(row a) * row b (GLU) of W (K columns, scaled by ds)
    const qm* m = nullptr;
    const qm* m2 = nullptr;        // GLU up, if not m
    int off_a = 0, off_b = 0;      // row offsets
    float ds = 1.0f;

    bool glu() const { return act == overlay::DQ_ACT_GLU; }
    overlay::dq_job job(uint32_t row, uint32_t rows, size_t y_off = 0) const {
        overlay::dq_job j;
        j.row = row; j.rows = rows; j.groups = groups; j.y_off = y_off; j.y_pitch = pitch; j.w = w;
        j.xb_off = (size_t)(row / 16) * overlay::XB_BLOCK; j.xb_nb = xb_nb;
        return j;
    }
    double truth(const bf16* x, uint32_t n) const {
        const int K = m->K;
        auto dot = [&](const qm* q, int r) {
            double a = 0;
            const float* wr = q->W.data() + (size_t)r * K;
            for (int k = 0; k < K; k++) a += (double)(float)x[k] * wr[k];
            return a * ds;
        };
        if (!glu()) return dot(m, off_a + n);
        const double g = dot(m, off_a + n), u = dot(m2 ? m2 : m, off_b + n);
        return g / (1.0 + std::exp(-g)) * u;
    }
};

static double rel_rms(const dq_case& c, const bf16* y, const bf16* x, const std::vector<uint32_t>& rows, size_t y_row0 = 0) {
    std::vector<double> e(rows.size()), r(rows.size());
    #pragma omp parallel for
    for (size_t i = 0; i < rows.size(); i++)
        for (uint32_t n = 0; n < c.Dy; n++) {
            const double t = c.truth(x + (size_t)rows[i] * c.Din, n);
            const double d = (double)(float)y[(y_row0 + rows[i]) * c.pitch + n] - t;
            e[i] += d * d;
            r[i] += t * t;
        }
    double E = 0, R = 0;
    for (size_t i = 0; i < rows.size(); i++) { E += e[i]; R += r[i]; }
    return std::sqrt(E / R);
}

/// rows [from, from + n) of y that differ from ref (both pitch wide, the first `width` columns)
static size_t rows_differing(const bf16* y, const bf16* ref, uint32_t from, uint32_t n, uint32_t pitch, uint32_t width) {
    size_t d = 0;
    for (uint32_t l = from; l < from + n; l++) d += memcmp(y + (size_t)l * pitch, ref + (size_t)l * pitch, width * sizeof(bf16)) != 0;
    return d;
}

/// rows in [from, to) no longer all SENTINEL
static size_t rows_written(const bf16* y, uint32_t from, uint32_t to, uint32_t pitch) {
    size_t n = 0;
    for (uint32_t l = from; l < to; l++)
        for (uint32_t i = 0; i < pitch; i++)
            if (std::bit_cast<uint16_t>(y[(size_t)l * pitch + i]) != std::bit_cast<uint16_t>(SENTINEL)) { n++; break; }
    return n;
}

int main(int argc, char** argv) {
    po::options_description desc("Allowed options");
    desc.add_options()("iters,i", po::value<int>()->default_value(20), "timing iterations")
        ("soak", po::value<int>()->default_value(200), "soak dispatches per case")
        ("experts", po::value<int>()->default_value(NE), "experts in the timed layer (weights of 8 repeated)")
        ("quick", po::bool_switch()->default_value(false), "checks only: no soak, no timing")
        ("xbfp", po::bool_switch()->default_value(false), "the dqx op (x as bfp16 A tiles), checked bit for bit against dq first")
        ("sx", po::bool_switch()->default_value(false), "the sx op on the dense Q8_0 products: checks and speed only");
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    const int ITERS = vm["iters"].as<int>();
    const int SOAK = vm["soak"].as<int>();
    const int NEX = std::max(8, vm["experts"].as<int>());
    const bool QUICK = vm["quick"].as<bool>();
    const bool XB = vm["xbfp"].as<bool>();
    const bool SX = vm["sx"].as<bool>();
    const int OPX = XB ? overlay::OP_DQX : overlay::OP_DQ;   // the op the array is left in by the checks' runs
    std::cout << std::fixed;

    xrt::device device(0);
    npu_xclbin_manager mgr(device_npu2, &device, false);
    npu_app_manager* ovl = mgr.register_xclbin("build/xclbins/overlay.xclbin");
    npu_app first = ovl->create_app();

    // ---- weights -------------------------------------------------------------------------
    const clk::time_point tw = clk::now();
    // 8 experts (the timed layer repeats them)
    const int NB = 8;
    qm gate_e(FMT_Q4K, NB * FF, D, 11), up_e(FMT_Q4K, NB * FF, D, 12), down_e(FMT_Q4K, NB * D, FF, 13);
    // dense, Q8_0
    qm hcd(FMT_Q8, HC_RANK, HCD, 21), hcu(FMT_Q8, HCD, HC_RANK, 22), shg(FMT_Q8, SFF, D, 23), shu(FMT_Q8, SFF, D, 24);
    qm shd(FMT_Q8, D, SFF, 25), outm(FMT_Q8, D, QD, 26), ing(FMT_Q8, IN_GDN, D, 27), ina(FMT_Q8, IN_ATTN, D, 28);
    std::cout << "[setup] random q4nx weights in " << std::setprecision(1) << std::chrono::duration<double>(clk::now() - tw).count() << " s" << std::endl;

    // experts: the decode layout (gate_up [id][h 2][g 8][cb 8][gate, up], down [id][h 2][g 16][cb 2][2])
    const size_t GU_E = (size_t)2 * 8 * 8 * 2 * UNIT, DN_E = (size_t)2 * 16 * 2 * 2 * UNIT;
    buffer<u8> gub = first.create_bo_buffer<u8>((size_t)NEX * GU_E), dnb = first.create_bo_buffer<u8>((size_t)NEX * DN_E);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)NB * 256; i++) {
        const int b = (int)(i % 2), cb = (int)(i / 2 % 8), g = (int)(i / 16 % 8), h = (int)(i / 128 % 2), id = (int)(i / 256);
        q4k_to_npu(gub.data() + i * UNIT, (b ? up_e : gate_e).block(id * 16 + 8 * h + g, cb));
    }
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)NB * 128; i++) {
        const int b = (int)(i % 2), cb = (int)(i / 2 % 2), g = (int)(i / 4 % 16), h = (int)(i / 64 % 2), id = (int)(i / 128);
        q4k_to_npu(dnb.data() + i * UNIT, down_e.block(id * 64 + 32 * h + 2 * g + b, cb));
    }
    for (int e = NB; e < NEX; e++) {
        memcpy(gub.data() + e * GU_E, gub.data() + (e % NB) * GU_E, GU_E);
        memcpy(dnb.data() + e * DN_E, dnb.data() + (e % NB) * DN_E, DN_E);
    }
    gub.sync_to_device();
    dnb.sync_to_device();

    // dense rounds, each in a buffer of its own; in_g with 4 units per group (nb 5 is not streamable)
    overlay::dq_weights p_hcd = plan(HC_RANK, HCD), p_hcu = plan(HCD, HC_RANK), p_shgu = plan(2 * SFF, D), p_shd = plan(D, SFF);
    overlay::dq_weights p_out = plan(D, QD), p_ing = plan(IN_GDN, D, 4), p_ina = plan(IN_ATTN, D, SX ? 4 : 0);
    p_hcu.reps = 2;
    std::vector<std::unique_ptr<buffer<u8>>> wbos;
    auto dense_bo = [&](const overlay::dq_weights& p, std::vector<const qm*> parts, float ds) {
        wbos.push_back(std::make_unique<buffer<u8>>(first.create_bo_buffer<u8>(16 * p.w_ch)));
        pack(p, parts, wbos.back()->data(), ds);
        wbos.back()->sync_to_device();
        return wbos.back().get();
    };
    buffer<u8>* w_hcd = dense_bo(p_hcd, {&hcd}, 1.0f / HC);
    buffer<u8>* w_hcu = dense_bo(p_hcu, {&hcu}, 1.0f);
    buffer<u8>* w_shgu = dense_bo(p_shgu, {&shg, &shu}, 1.0f);
    buffer<u8>* w_shd = dense_bo(p_shd, {&shd}, 1.0f);
    buffer<u8>* w_out = dense_bo(p_out, {&outm}, 1.0f);
    buffer<u8>* w_ing = dense_bo(p_ing, {&ing}, 1.0f);
    buffer<u8>* w_ina = dense_bo(p_ina, {&ina}, 1.0f);
    for (auto* p : {&p_hcd, &p_hcu, &p_shgu, &p_shd, &p_out, &p_ing, &p_ina})
        std::cout << "[plan] U " << p->U << " S " << p->S << " nc " << p->nc << " nb " << p->nb << " G " << p->G << std::endl;

    // x per width, rows to LMAX (and the expert batches' rows), N(0, 1); K 256: zero past 256
    const uint32_t XROWS = 3 * LMAX;
    std::vector<std::unique_ptr<buffer<bf16>>> xs;
    std::vector<std::unique_ptr<buffer<u8>>> xbs;
    std::map<buffer<bf16>*, buffer<u8>*> xb_of;   // dqx: each x in the xbfp.hpp layout
    auto pack_x = [&](buffer<bf16>& b, uint32_t rows, uint32_t Din) {
        xbs.push_back(std::make_unique<buffer<u8>>(first.create_bo_buffer<u8>(overlay::xbfp_bytes(Din, rows / 16))));
        overlay::xbfp_pack((const uint16_t*)b.data(), rows, Din, Din, rows / 16, xbs.back()->data());
        xbs.back()->sync_to_device();
        xb_of[&b] = xbs.back().get();
        return xbs.back().get();
    };
    // dqx with many jobs (the experts): each job's rows packed on their own (NB = its dq_rows / 16), one after another,
    // so no k-tile stride exceeds the shim's; returns the buffer and sets the jobs' xb_off / xb_nb
    auto pack_jobs = [&](buffer<bf16>& b, uint32_t Din, std::vector<overlay::dq_job>& jobs) {
        size_t bytes = 0;
        for (const auto& j : jobs) bytes += overlay::xbfp_bytes(Din, overlay::dq_rows(j.rows) / 16);
        xbs.push_back(std::make_unique<buffer<u8>>(first.create_bo_buffer<u8>(bytes)));
        size_t off = 0;
        for (auto& j : jobs) {
            const uint32_t nb = overlay::dq_rows(j.rows) / 16;
            overlay::xbfp_pack((const uint16_t*)b.data() + (size_t)j.row * Din, j.rows, Din, Din, nb, xbs.back()->data() + off);
            j.xb_off = off; j.xb_nb = nb;
            off += overlay::xbfp_bytes(Din, nb);
        }
        xbs.back()->sync_to_device();
        return xbs.back().get();
    };
    auto x_of = [&](uint32_t Din, uint32_t valid, uint32_t seed) {
        xs.push_back(std::make_unique<buffer<bf16>>(first.create_bo_buffer<bf16>((size_t)XROWS * Din)));
        buffer<bf16>& b = *xs.back();
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (size_t i = 0; i < b.size(); i++) b[i] = i % Din < valid ? bf16(nd(rng)) : bf16(0.0f);
        b.sync_to_device();
        pack_x(b, XROWS, Din);
        return &b;
    };
    buffer<bf16>* x2048 = x_of(D, D, 1);
    buffer<bf16>* x512 = x_of(512, 512, 2);
    buffer<bf16>* x256 = x_of(512, 256, 3);
    buffer<bf16>* x4096 = x_of(QD, QD, 4);
    buffer<bf16>* x8192 = x_of(HCD, HCD, 5);
    const uint32_t YMAX = 13312;   // pitch of the widest case (in_g: 193 groups -> 25 passes x 512; sx: 13 x 1024)
    buffer<bf16> y = first.create_bo_buffer<bf16>((size_t)XROWS * YMAX);
    buffer<bf16> y2 = first.create_bo_buffer<bf16>((size_t)XROWS * YMAX);

    auto pitch_of = [](uint32_t groups, bool glu) { return (groups + 7) / 8 * (glu ? 256 : 512); };
    std::vector<dq_case> cases;
    auto add = [&](std::string name, int fmt, int act, uint32_t Din, uint32_t Dy, uint32_t groups, overlay::dq_weights w, buffer<u8>* wbo,
                   buffer<bf16>* xbo, const qm* m, const qm* m2, int off_a, int off_b, float ds) {
        dq_case c;
        c.name = name; c.fmt = fmt; c.act = act; c.Din = Din; c.Dy = Dy; c.groups = groups; c.w = w; c.wbo = wbo; c.xbo = xbo;
        c.xbb = xb_of.at(xbo); c.xb_nb = XROWS / 16;
        c.m = m; c.m2 = m2; c.off_a = off_a; c.off_b = off_b; c.ds = ds;
        c.pitch = pitch_of(groups, act == overlay::DQ_ACT_GLU);
        cases.push_back(c);
    };
    const int GLU = overlay::DQ_ACT_GLU;
    {
        overlay::dq_weights e3;   // expert 3's gate | up: 16 groups of 16 units
        e3.fmt = FMT_Q4K; e3.base = 3 * GU_E; e3.gunits = 16;
        add("expert gate|up GLU Q4_K 2048 -> 512", FMT_Q4K, GLU, D, FF, 16, e3, &gub, x2048, &gate_e, &up_e, 3 * FF, 3 * FF, 1.0f);
        overlay::dq_weights d5;   // expert 5's down: 32 groups of 4 units
        d5.fmt = FMT_Q4K; d5.base = 5 * DN_E; d5.gunits = 4;
        add("expert down Q4_K 512 -> 2048", FMT_Q4K, 0, 512, D, 32, d5, &dnb, x512, &down_e, nullptr, 5 * D, 0, 1.0f);
    }
    add("mHC down Q8 8192 -> 256 (S 2, 1/HC)", FMT_Q8, 0, HCD, HC_RANK, p_hcd.groups(false), p_hcd, w_hcd, x8192, &hcd, nullptr, 0, 0, 1.0f / HC);
    add("mHC up Q8 256 -> 8192 (x2)", FMT_Q8, 0, 512, HCD, p_hcu.groups(false), p_hcu, w_hcu, x256, &hcu, nullptr, 0, 0, 1.0f);
    add("shexp gate|up GLU Q8 2048 -> 512", FMT_Q8, GLU, D, SFF, p_shgu.groups(true), p_shgu, w_shgu, x2048, &shg, &shu, 0, 0, 1.0f);
    add("shexp down Q8 512 -> 2048", FMT_Q8, 0, 512, D, p_shd.groups(false), p_shd, w_shd, x512, &shd, nullptr, 0, 0, 1.0f);
    add("out Q8 4096 -> 2048", FMT_Q8, 0, QD, D, p_out.groups(false), p_out, w_out, x4096, &outm, nullptr, 0, 0, 1.0f);
    add("in_proj GDN Q8 2048 -> 12352 (nb 4)", FMT_Q8, 0, D, IN_GDN, p_ing.groups(false), p_ing, w_ing, x2048, &ing, nullptr, 0, 0, 1.0f);
    add("in_proj attn Q8 2048 -> 9216 (nb 6)", FMT_Q8, 0, D, IN_ATTN, p_ina.groups(false), p_ina, w_ina, x2048, &ina, nullptr, 0, 0, 1.0f);
    for (auto& c : cases)
        if (c.pitch > YMAX) { std::cout << c.name << ": pitch " << c.pitch << " > " << YMAX << std::endl; return 1; }

    // ---- --sx: the dense Q8_0 products on the sx op ----------------------------------------
    if (SX) {
        bool pass = true;
        struct sx_case {
            std::string name;
            overlay::dq_weights w;
            buffer<u8>* wbo;
            buffer<bf16>* xbo;
            uint32_t ld, K;
            std::vector<const qm*> parts;   // stacked rows
            float ds;
            buffer<u8>* xs = nullptr;       // x in the sx layout
            uint32_t pitch = 0, N = 0;
            uint32_t cmp_cols() const { return (w.S - 1) * pitch / w.S + N; }   // S 2: both partials
            double at(const bf16* y, uint32_t r, uint32_t n) const {   // y[r][n], the partials added
                double v = 0;
                for (uint32_t s = 0; s < w.S; s++) v += (double)(float)y[(size_t)r * pitch + s * pitch / w.S + n];
                return v;
            }
        };
        std::vector<sx_case> sc = {
            {"mHC up Q8 256 -> 8192", p_hcu, w_hcu, x256, 512, HC_RANK, {&hcu}, 1.0f},
            {"shexp gate|up (plain) Q8 2048 -> 1024", p_shgu, w_shgu, x2048, D, D, {&shg, &shu}, 1.0f},
            {"shexp down Q8 512 -> 2048", p_shd, w_shd, x512, 512, SFF, {&shd}, 1.0f},
            {"out Q8 4096 -> 2048", p_out, w_out, x4096, QD, QD, {&outm}, 1.0f},
            {"in_proj GDN Q8 2048 -> 12352", p_ing, w_ing, x2048, D, D, {&ing}, 1.0f},
            {"in_proj attn Q8 2048 -> 9216 (nb 4)", p_ina, w_ina, x2048, D, D, {&ina}, 1.0f},
            {"mHC down Q8 8192 -> 256 (S 2)", p_hcd, w_hcd, x8192, HCD, HCD, {&hcd}, 1.0f / HC},
        };
        // SX_HCDT=<tokens>: mHC down transposed, the tokens as the Q8_0 rows (all columns) and its 256 rows as x; a
        // round of 8 units a group, G = the passes (a column's 8 units one group)
        std::unique_ptr<qm> hcdt;
        if (getenv("SX_HCDT")) {
            const int NT = std::max(256, std::atoi(getenv("SX_HCDT")));
            hcdt = std::make_unique<qm>(FMT_Q8, NT, HCD, 29);
            overlay::dq_weights p;
            p.fmt = FMT_Q8; p.U = NT / 16; p.S = 2; p.nc = HCD / 512; p.nb = 8; p.G = (p.U + 63) / 64;
            p.w_ch = (size_t)p.G * p.nc * p.nb * UNIT;
            sc.push_back({"mHC down^T Q8 8192 -> " + std::to_string(NT) + " tok", p, dense_bo(p, {hcdt.get()}, 1.0f), x8192, HCD, HCD, {hcdt.get()}, 1.0f});
        }
        const uint32_t G8 = XROWS / 8;
        for (auto& c : sc) {
            for (const qm* q : c.parts) c.N += q->N;
            c.pitch = c.w.S * ((c.w.U + 63) / 64) * 1024;
            xbs.push_back(std::make_unique<buffer<u8>>(first.create_bo_buffer<u8>(overlay::sx_x_bytes(c.K, G8))));
            overlay::sx_pack_x((const uint16_t*)c.xbo->data(), XROWS, c.ld, c.K, G8, xbs.back()->data());
            xbs.back()->sync_to_device();
            c.xs = xbs.back().get();
        }
        auto truth = [&](const sx_case& c, const bf16* x, uint32_t n) {
            size_t p = 0;
            while (n >= (uint32_t)c.parts[p]->N) n -= c.parts[p++]->N;
            const qm* q = c.parts[p];
            double a = 0;
            const float* wr = q->W.data() + (size_t)n * q->K;
            for (int k = 0; k < q->K; k++) a += (double)(float)x[k] * wr[k];
            return a * c.ds;
        };
        int cfg_sx = -1;
        auto make_sx = [&](const sx_case& c, uint32_t rows, int act = 0) {
            auto app = std::make_unique<npu_app>(ovl->create_app());
            overlay::sx_job j;
            j.row = 0; j.rows = rows; j.y_pitch = c.pitch; j.w = c.w; j.x_groups = G8;
            overlay::gen_sx_seq(app->seq(), cfg_sx, j, c.K, act);
            return app;
        };
        auto run_sx = [&](npu_app& app, const sx_case& c, buffer<bf16>& yb) {
            std::fill(yb.data(), yb.data() + yb.size(), SENTINEL);
            yb.sync_to_device();
            ert_cmd_state st;
            try { st = app(yb, *c.xs, *c.wbo); }
            catch (const std::exception& e) { std::cout << "[sx] " << c.name << ": " << e.what() << std::endl; return false; }
            yb.sync_from_device();
            return st == ERT_CMD_STATE_COMPLETED;
        };
        std::vector<uint32_t> sample;
        for (uint32_t i = 0; i < 24; i++) sample.push_back(i * 89 % LMAX);
        std::vector<std::unique_ptr<npu_app>> big;
        for (const auto& c : sc) {
            std::cout << "[sx] " << c.name << ": U " << c.w.U << " nb " << c.w.nb << " G " << c.w.G << " pitch " << c.pitch << std::endl;
            // the first sequence switches from an unknown state; later ones are made with cfg_sx = OP_SX
            big.push_back(make_sx(c, LMAX));
            if (!run_sx(*big.back(), c, y)) { std::cout << "[sx] " << c.name << ": run failed  FAIL" << std::endl; return 1; }
            std::vector<bf16> ref(y.data(), y.data() + (size_t)LMAX * c.pitch);
            // fp64 on sampled rows, all N columns
            double E = 0, R = 0;
            for (uint32_t r : sample)
                for (uint32_t n = 0; n < c.N; n++) {
                    const double t = truth(c, c.xbo->data() + (size_t)r * c.ld, n);
                    const double d = c.at(y.data(), r, n) - t;
                    E += d * d; R += t * t;
                }
            const double e = std::sqrt(E / R);
            const bool eok = e < 0.025 && std::isfinite(e);
            std::cout << "[sx-fp64] " << std::left << std::setw(40) << c.name << " rel-rms " << std::setprecision(3) << 100 * e << " %"
                      << (eok ? "  OK" : "  FAIL") << std::endl;
            pass &= eok;
            for (uint32_t rows : {64u, 200u, 520u, 1032u, 2048u}) {
                auto app = make_sx(c, rows);
                const bool st = run_sx(*app, c, y);
                const size_t bad = rows_differing(y.data(), ref.data(), 0, rows, c.pitch, c.cmp_cols());
                const size_t over = rows_written(y.data(), overlay::sx_rows(rows), XROWS, c.pitch);
                const bool ok = st && bad == 0 && over == 0;
                std::cout << "[sx-check] " << std::left << std::setw(40) << c.name << " rows " << std::setw(5) << rows << " (" << overlay::sx_rows(rows)
                          << ") rows != 2048-row run " << bad << ", written past covered " << over << (ok ? "  OK" : "  FAIL") << std::endl;
                pass &= ok;
            }
        }
        {
            // silu in the kernel: against silu of the plain run (bf16 rounding apart)
            const sx_case& c = sc[3];
            auto plain = make_sx(c, LMAX), act = make_sx(c, LMAX, 1);
            bool ok = run_sx(*plain, c, y2) && run_sx(*act, c, y);
            double E = 0, R = 0;
            for (uint32_t r : sample)
                for (uint32_t n = 0; n < c.N; n++) {
                    const double v = (double)(float)y2[(size_t)r * c.pitch + n], t = v / (1.0 + std::exp(-v));
                    const double d = c.at(y.data(), r, n) - t;
                    E += d * d; R += t * t;
                }
            ok &= std::sqrt(E / R) < 0.01;
            std::cout << "[sx-check] silu " << c.name << " rel-rms vs silu(plain) " << std::setprecision(3) << 100 * std::sqrt(E / R) << " %"
                      << (ok ? "  OK" : "  FAIL") << std::endl;
            pass &= ok;
        }
        if (getenv("SX_SWTIME")) {
            // what a switch costs on sx: a 64 / 512-row out run with no switch, from dqx, from an unknown state
            const sx_case& c = sc[3];
            for (uint32_t rows : {64u, 512u, 2048u}) {
                overlay::sx_job j;
                j.row = 0; j.rows = rows; j.y_pitch = c.pitch; j.w = c.w; j.x_groups = G8;
                auto mk = [&](int from) {
                    auto app = std::make_unique<npu_app>(ovl->create_app());
                    int f = from;
                    overlay::gen_sx_seq(app->seq(), f, j, c.K, 0);
                    return app;
                };
                auto same = mk(overlay::OP_SX), other = mk(overlay::OP_DQX), full = mk(-1);
                auto go1 = [&](npu_app& a) { a(y, *c.xs, *c.wbo); };
                go1(*full);
                const double t0 = time_us([&] { go1(*same); }, 50), t1 = time_us([&] { go1(*other); }, 50), t2 = time_us([&] { go1(*full); }, 50);
                std::cout << "[swtime] sx rows " << rows << ": no switch " << std::setprecision(0) << t0 << " us, from dqx " << t1 << " us, full " << t2
                          << " us; switch writes " << overlay::switch_writes(overlay::OP_SX) << std::endl;
            }
        }
        if (getenv("SX_MIX")) {
            // transitions with no full switch: dq / dqx from sx, then sx from dq / dqx; each bit for bit against a run from a full switch
            auto mk_dq = [&](int from, const dq_case& c, uint32_t rows, bool xb) {
                auto app = std::make_unique<npu_app>(ovl->create_app());
                int f = from;
                overlay::gen_dq_seq(app->seq(), f, {c.job(0, rows)}, c.Din, c.fmt, c.act, xb);
                return app;
            };
            auto run_dq = [&](npu_app& app, const dq_case& c, buffer<bf16>& yb, bool xb) {
                std::fill(yb.data(), yb.data() + yb.size(), SENTINEL);
                yb.sync_to_device();
                ert_cmd_state st;
                try { st = xb ? app(yb, *c.xbb, *c.wbo) : app(yb, *c.xbo, *c.wbo); }
                catch (const std::exception& e) { std::cout << "[mix] " << c.name << ": " << e.what() << std::endl; return false; }
                yb.sync_from_device();
                return st == ERT_CMD_STATE_COMPLETED;
            };
            auto mk_sx = [&](int from, const sx_case& c, uint32_t rows) {
                auto app = std::make_unique<npu_app>(ovl->create_app());
                overlay::sx_job j;
                j.row = 0; j.rows = rows; j.y_pitch = c.pitch; j.w = c.w; j.x_groups = G8;
                int f = from;
                overlay::gen_sx_seq(app->seq(), f, j, c.K, 0);
                return app;
            };
            for (size_t si : {0u, 3u, 4u})
                for (size_t di : {2u, 4u, 6u})
                    for (int xb : {0, 1}) {
                        const sx_case& s = sc[si];
                        const dq_case& d = cases[di];
                        const uint32_t rows = 520;
                        auto dfull = mk_dq(-1, d, rows, xb), dfrom = mk_dq(overlay::OP_SX, d, rows, xb);
                        auto sfull = mk_sx(-1, s, rows), sfrom = mk_sx(xb ? overlay::OP_DQX : overlay::OP_DQ, s, rows);
                        bool ok = run_dq(*dfull, d, y2, xb);
                        std::vector<bf16> dref(y2.data(), y2.data() + y2.size());
                        ok = ok && run_sx(*sfull, s, y2);
                        std::vector<bf16> sref(y2.data(), y2.data() + y2.size());
                        // sx (full) -> dq from sx -> sx from dq -> dq from sx
                        bool a = ok && run_sx(*sfull, s, y) && run_dq(*dfrom, d, y, xb);
                        const size_t bd = a ? rows_differing(y.data(), dref.data(), 0, overlay::dq_rows(rows), d.pitch, d.pitch) : rows;
                        bool b = a && run_sx(*sfrom, s, y);
                        const size_t bs = b ? rows_differing(y.data(), sref.data(), 0, rows, s.pitch, s.N) : rows;
                        bool c2 = b && run_dq(*dfrom, d, y, xb);
                        const size_t bd2 = c2 ? rows_differing(y.data(), dref.data(), 0, overlay::dq_rows(rows), d.pitch, d.pitch) : rows;
                        const bool good = ok && a && b && c2 && bd == 0 && bs == 0 && bd2 == 0;
                        std::cout << "[mix] sx " << std::left << std::setw(36) << s.name << " <-> " << (xb ? "dqx " : "dq  ") << std::setw(40) << d.name
                                  << " st " << ok << a << b << c2 << " bad dq " << bd << " sx " << bs << " dq " << bd2 << (good ? "  OK" : "  FAIL") << std::endl;
                        pass &= good;
                        if (!(ok && a && b && c2)) {
                            // back to a known state before the next case
                            auto r = mk_dq(-1, d, 64, xb);
                            run_dq(*r, d, y, xb);
                        }
                    }
        }
        std::cout << "[sx-check] " << (pass ? "PASSED" : "FAILED") << std::endl;
        if (!pass) return 1;
        if (QUICK) return 0;
        {
            // soak: the 2048-row runs in random order, each bit for bit against its first output
            std::vector<std::vector<bf16>> refs;
            for (size_t i = 0; i < sc.size(); i++) {
                run_sx(*big[i], sc[i], y);
                refs.emplace_back(y.data(), y.data() + (size_t)LMAX * sc[i].pitch);
            }
            std::mt19937 rng(9);
            size_t fails = 0;
            for (int k = 0; k < SOAK; k++) {
                const size_t i = rng() % sc.size();
                const bool ok = run_sx(*big[i], sc[i], y) && rows_differing(y.data(), refs[i].data(), 0, LMAX, sc[i].pitch, sc[i].N) == 0;
                fails += !ok;
            }
            std::cout << "[sx-soak] " << SOAK << " runs: " << fails << " failed" << (fails ? "  FAIL" : "  OK") << std::endl;
            if (fails) return 1;
        }
        std::cout << std::setprecision(0);
        for (size_t i = 0; i < sc.size(); i++) {
            const sx_case& c = sc[i];
            const double t = time_us([&] { (*big[i])(y, *c.xs, *c.wbo); }, ITERS);
            std::cout << "[sx-speed] " << std::left << std::setw(40) << c.name << " 2048 rows " << std::setw(6) << t << " us  " << std::setprecision(2)
                      << 2.0 * LMAX * c.K * c.N / t / 1e6 << " TOPS" << std::setprecision(0) << std::endl;
        }
        if (hcdt) {
            // the engine's shape: 256 x rows (mHC down's rows) against the 2048 token rows
            const sx_case& c = sc.back();
            auto app = make_sx(c, HC_RANK);
            const double t = time_us([&] { (*app)(y, *c.xs, *c.wbo); }, ITERS);
            std::cout << "[sx-speed] " << std::left << std::setw(40) << c.name << " " << HC_RANK << " rows " << std::setw(6) << t << " us  "
                      << std::setprecision(2) << 2.0 * HC_RANK * c.K * c.N / t / 1e6 << " TOPS" << std::setprecision(0) << std::endl;
            // against mHC down as it is, over as many token rows
            const sx_case& d = sc[6];
            auto old = make_sx(d, c.N);
            const double t0 = time_us([&] { (*old)(y, *d.xs, *d.wbo); }, ITERS);
            std::cout << "[sx-speed] " << std::left << std::setw(40) << d.name << " " << c.N << " rows " << std::setw(6) << t0 << " us" << std::endl;
        }
        return 0;
    }

    const std::vector<uint32_t> rowsets = {64, 128, 200, 264, 520, 1032, 2048};
    bool pass = true;
    int cfg = -1;

    auto make = [&](int from, const dq_case& c, std::vector<overlay::dq_job> jobs, int xb = -1) {
        auto app = std::make_unique<npu_app>(ovl->create_app());
        int f = from;
        overlay::gen_dq_seq(app->seq(), f, jobs, c.Din, c.fmt, c.act, xb < 0 ? XB : xb != 0);
        return app;
    };
    auto run = [&](npu_app& app, const dq_case& c, buffer<bf16>& yb, int xb = -1) {
        std::fill(yb.data(), yb.data() + yb.size(), SENTINEL);
        yb.sync_to_device();
        ert_cmd_state st;
        try { st = (xb < 0 ? XB : xb != 0) ? app(yb, *c.xbb, *c.wbo) : app(yb, *c.xbo, *c.wbo); }
        catch (const std::exception& e) { std::cout << "[run] " << c.name << ": " << e.what() << std::endl; return false; }
        yb.sync_from_device();
        return st == ERT_CMD_STATE_COMPLETED;
    };

    // ---- 0. dqx: bit for bit the dq op's output (each run from a full switch: dq <-> dqx) ----
    if (XB) {
        for (const dq_case& c : cases)
            for (uint32_t rows : {(uint32_t)LMAX, 200u}) {
                auto a = make(-1, c, {c.job(0, rows)}, 0), b = make(-1, c, {c.job(0, rows)}, 1);
                const bool st = run(*a, c, y2, 0) && run(*b, c, y, 1);
                const size_t bad = st ? rows_differing(y.data(), y2.data(), 0, overlay::dq_rows(rows), c.pitch, c.pitch) : rows;
                const bool ok = st && bad == 0;
                std::cout << "[dqx] " << std::left << std::setw(42) << c.name << " rows " << std::setw(5) << rows << " rows != dq " << bad
                          << (ok ? "  OK" : "  FAIL") << std::endl;
                pass &= ok;
            }
        if (!pass) { std::cout << "[dqx] FAILED" << std::endl; return 1; }
    }
    // DQ_SWTIME=1: what a switch costs: a 64-row out run with no switch, from the other op, from an unknown state
    if (getenv("DQ_SWTIME")) {
        const dq_case& c = cases[6];
        for (int xb : {0, 1}) {
            auto same = make(xb ? overlay::OP_DQX : overlay::OP_DQ, c, {c.job(0, 64)}, xb);
            auto other = make(xb ? overlay::OP_DQ : overlay::OP_DQX, c, {c.job(0, 64)}, xb);
            auto full = make(-1, c, {c.job(0, 64)}, xb);
            auto go1 = [&](npu_app& a) { if (xb) a(y, *c.xbb, *c.wbo); else a(y, *c.xbo, *c.wbo); };
            go1(*full);   // the array in this op first: `same` does not switch
            const double t0 = time_us([&] { go1(*same); }, 50), t1 = time_us([&] { go1(*other); }, 50), t2 = time_us([&] { go1(*full); }, 50);
            std::cout << "[swtime] " << (xb ? "dqx" : "dq ") << " no switch " << t0 << " us, from the other op " << t1 << " us, full " << t2
                      << " us" << std::endl;
        }
    }

    // ---- 1. cases x row counts ---------------------------------------------------------
    std::vector<std::vector<std::unique_ptr<npu_app>>> apps(cases.size());
    std::vector<std::vector<bf16>> ref(cases.size());
    for (size_t ci = 0; ci < cases.size(); ci++)
        for (uint32_t rows : rowsets) apps[ci].push_back(make(OPX, cases[ci], {cases[ci].job(0, rows)}));
    {
        // a full switch (fresh xclbin) first
        auto sw = make(-1, cases[6], {cases[6].job(0, LMAX)});
        const bool ok = run(*sw, cases[6], y);
        std::cout << "[check] " << cases[6].name << " (full switch): " << (ok ? "completed  OK" : "FAIL") << std::endl;
        if (!ok) return 1;
    }
    std::vector<uint32_t> sample;
    for (uint32_t i = 0; i < 24; i++) sample.push_back(i * 89 % LMAX);
    for (size_t ci = 0; ci < cases.size(); ci++) {
        const dq_case& c = cases[ci];
        // the 2048-row run: fp64, then the reference of every row count
        if (!run(*apps[ci].back(), c, y)) { std::cout << "[check] " << c.name << ": run failed  FAIL" << std::endl; pass = false; continue; }
        ref[ci].assign(y.data(), y.data() + (size_t)LMAX * c.pitch);
        const double e = rel_rms(c, y.data(), c.xbo->data(), sample);
        const bool eok = e < (c.glu() ? 0.035 : 0.025) && std::isfinite(e);
        std::cout << "[fp64] " << std::left << std::setw(42) << c.name << " rel-rms " << std::setprecision(3) << 100 * e << " %"
                  << (eok ? "  OK" : "  FAIL") << std::endl;
        pass &= eok;
        for (size_t ri = 0; ri < rowsets.size(); ri++) {
            const uint32_t rows = rowsets[ri], covered = overlay::dq_rows(rows);
            const bool st = run(*apps[ci][ri], c, y);
            const size_t bad = rows_differing(y.data(), ref[ci].data(), 0, rows, c.pitch, c.Dy);
            const size_t over = rows_written(y.data(), covered, XROWS, c.pitch);
            const bool ok = st && bad == 0 && over == 0;
            if (!ok || ri == 0)
                std::cout << "[check] " << std::left << std::setw(42) << c.name << " rows " << std::setw(5) << rows << " rows != 2048-row run " << bad
                          << ", written past covered " << over << (ok ? "  OK" : "  FAIL") << std::endl;
            pass &= ok;
        }
    }

    // ---- 2. expert batches: several m in one run ----------------------------------------
    // rows per expert (the first 8: one of each), at rows spaced by covered
    const std::vector<uint32_t> ex_rows = {300, 16, 100, 64, 7, 520, 33, 128};
    auto batch = [&](const dq_case& c, bool gu, std::vector<uint32_t>& at) {
        std::vector<overlay::dq_job> jobs;
        uint32_t row = 0;
        at.clear();
        for (int e = 0; e < NB; e++) {
            overlay::dq_job j = c.job(row, ex_rows[e]);
            j.w.base = e * (gu ? GU_E : DN_E);
            jobs.push_back(j);
            at.push_back(row);
            row += overlay::dq_rows(ex_rows[e]);
        }
        return jobs;
    };
    for (int k = 0; k < 2; k++) {
        const dq_case& c = cases[k];
        std::vector<uint32_t> at;
        auto app = make(OPX, c, batch(c, k == 0, at));
        bool ok = run(*app, c, y);
        size_t bad = 0, gaps = 0;
        double e_max = 0;
        // each expert against a 2048-row run of its own (the same x rows)
        for (int e = 0; e < NB && ok; e++) {
            overlay::dq_job j = c.job(0, LMAX);
            j.w.base = e * (k == 0 ? GU_E : DN_E);
            auto single = make(OPX, c, {j});
            ok &= run(*single, c, y2);
            bad += rows_differing(y.data(), y2.data(), at[e], ex_rows[e], c.pitch, c.Dy);
            const uint32_t end = at[e] + ex_rows[e], next = e + 1 < NB ? at[e + 1] : XROWS;
            gaps += rows_written(y.data(), at[e] + overlay::dq_rows(ex_rows[e]), next, c.pitch);
            (void)end;
            dq_case ce = c;
            ce.off_a = e * (k == 0 ? FF : D);
            ce.off_b = ce.off_a;
            std::vector<uint32_t> rs;
            for (uint32_t i = 0; i < std::min(ex_rows[e], 6u); i++) rs.push_back(at[e] + i * ex_rows[e] / 6);
            e_max = std::max(e_max, rel_rms(ce, y.data(), c.xbo->data(), rs));
        }
        ok &= bad == 0 && gaps == 0 && e_max < (c.glu() ? 0.035 : 0.025);
        std::cout << "[check] " << std::left << std::setw(42) << ("batch of 8: " + c.name) << " rows != single runs " << bad << ", written between "
                  << gaps << ", worst fp64 " << std::setprecision(3) << 100 * e_max << " %" << (ok ? "  OK" : "  FAIL") << std::endl;
        pass &= ok;
    }
    std::cout << "[check] " << (pass ? "PASSED" : "FAILED") << std::endl;
    if (!pass) return 1;
    if (QUICK) return 0;

    // ---- 3. soak ---------------------------------------------------------------------------
    {
        std::mt19937 rng(5);
        std::vector<std::pair<size_t, size_t>> order;
        for (size_t ci = 0; ci < cases.size(); ci++)
            for (int k = 0; k < SOAK; k++) order.push_back({ci, k % rowsets.size()});
        std::shuffle(order.begin(), order.end(), rng);
        size_t fails = 0;
        const clk::time_point t0 = clk::now();
        for (auto [ci, ri] : order) {
            const dq_case& c = cases[ci];
            const bool ok = run(*apps[ci][ri], c, y) && rows_differing(y.data(), ref[ci].data(), 0, rowsets[ri], c.pitch, c.Dy) == 0
                            && rows_written(y.data(), overlay::dq_rows(rowsets[ri]), XROWS, c.pitch) == 0;
            if (!ok) std::cout << "[soak] " << c.name << " rows " << rowsets[ri] << "  FAIL" << std::endl;
            fails += !ok;
        }
        std::cout << "[soak] " << order.size() << " dispatches in " << std::setprecision(1) << std::chrono::duration<double>(clk::now() - t0).count()
                  << " s: " << fails << " failed" << (fails ? "  FAIL" : "  OK") << std::endl;
        if (fails) return 1;
    }

    // ---- 4. speed ----------------------------------------------------------------------------
    std::cout << std::setprecision(0);
    std::vector<double> t2k(cases.size());
    for (size_t ci = 0; ci < cases.size(); ci++) {
        const dq_case& c = cases[ci];
        npu_app& a = *apps[ci].back();
        t2k[ci] = XB ? time_us([&] { a(y, *c.xbb, *c.wbo); }, ITERS) : time_us([&] { a(y, *c.xbo, *c.wbo); }, ITERS);
        const double macs = 2.0 * LMAX * c.Din * (c.glu() ? 2 * c.Dy : c.Dy);
        std::cout << "[speed] " << std::left << std::setw(42) << c.name << " 2048 rows " << std::setw(6) << t2k[ci] << " us  "
                  << std::setprecision(2) << macs / t2k[ci] / 1e6 << " TOPS" << std::setprecision(0) << std::endl;
    }
    {
        // one layer's routed experts at 2048 tokens: top 8 of NEX, uniform routing
        std::mt19937 rng(17);
        std::vector<uint32_t> cnt(NEX, 0);
        for (uint32_t t = 0; t < LMAX; t++) {
            std::vector<int> ids(NEX);
            std::iota(ids.begin(), ids.end(), 0);
            for (int k = 0; k < TOPK; k++) { std::uniform_int_distribution<int> u(k, NEX - 1); std::swap(ids[k], ids[u(rng)]); cnt[ids[k]]++; }
        }
        std::vector<overlay::dq_job> gj, dj;
        uint32_t row = 0, used = 0;
        for (int e = 0; e < NEX; e++) {
            if (!cnt[e]) continue;
            overlay::dq_job g = cases[0].job(row, cnt[e]), d = cases[1].job(row, cnt[e]);
            g.w.base = e * GU_E;
            d.w.base = e * DN_E;
            gj.push_back(g);
            dj.push_back(d);
            row += overlay::dq_rows(cnt[e]);
            used++;
        }
        // x [rows][2048] -> h [rows][512] -> y [rows][2048]
        buffer<bf16> ex = first.create_bo_buffer<bf16>((size_t)row * D), eh = first.create_bo_buffer<bf16>((size_t)row * FF);
        buffer<bf16> ey = first.create_bo_buffer<bf16>((size_t)row * D);
        for (size_t i = 0; i < ex.size(); i++) ex[i] = (*x2048)[i % x2048->size()];
        ex.sync_to_device();
        for (size_t i = 0; i < eh.size(); i++) eh[i] = (*x512)[i % x512->size()];
        eh.sync_to_device();
        // dqx: the experts' x of the timed runs packed (the timing reads them only)
        buffer<u8>* exb = pack_jobs(ex, D, gj);
        buffer<u8>* ehb = pack_jobs(eh, FF, dj);
        auto ga = make(OPX, cases[0], gj), da = make(OPX, cases[1], dj);
        auto go = [&](npu_app& a, buffer<bf16>& y_, buffer<bf16>& x_, buffer<u8>* xb_, buffer<u8>& w_) {
            if (XB) a(y_, *xb_, w_); else a(y_, x_, w_);
        };
        const double tg = time_us([&] { go(*ga, eh, ex, exb, gub); }, ITERS);
        const double td = time_us([&] { go(*da, ey, eh, ehb, dnb); }, ITERS);
        std::cout << "[speed] experts, 2048 tokens x top " << TOPK << " over " << used << " experts (" << row << " computed rows): gate|up "
                  << tg << " us, down " << td << " us" << std::endl;
        // per expert time against its row count (64 experts of r rows each in one run)
        for (int r : {16, 32, 64, 96, 128, 192, 256}) {
            if (!getenv("DQ_SWEEP")) break;
            std::vector<overlay::dq_job> sg, sd;
            uint32_t rr = 0;
            for (int e = 0; e < 64; e++) {
                overlay::dq_job g = cases[0].job(rr, r), d = cases[1].job(rr, r);
                g.w.base = e * GU_E;
                d.w.base = e * DN_E;
                sg.push_back(g);
                sd.push_back(d);
                rr += overlay::dq_rows(r);
            }
            if (rr > row) break;
            buffer<u8>* sxb = pack_jobs(ex, D, sg);
            buffer<u8>* shb = pack_jobs(eh, FF, sd);
            auto sga = make(OPX, cases[0], sg), sda = make(OPX, cases[1], sd);
            const double a1 = time_us([&] { go(*sga, eh, ex, sxb, gub); }, ITERS), a2 = time_us([&] { go(*sda, ey, eh, shb, dnb); }, ITERS);
            std::cout << "[sweep] rows " << r << " (" << overlay::dq_rows(r) << "): gate|up " << std::setprecision(1) << a1 / 64
                      << " us/expert, down " << a2 / 64 << std::setprecision(0) << std::endl;
        }
        // a layer: 2 mHC mixers, in_proj, out, shared expert, experts
        const double hc = 2 * (t2k[2] + t2k[3]);
        const double dense_g = hc + t2k[7] + t2k[6] + t2k[4] + t2k[5], dense_a = hc + t2k[8] + t2k[6] + t2k[4] + t2k[5];
        std::cout << "[speed] per layer at 2048 tokens (NPU products only): GDN " << (dense_g + tg + td) / 1000 << " ms, attention "
                  << (dense_a + tg + td) / 1000 << " ms; 40 layers " << (30 * (dense_g + tg + td) + 10 * (dense_a + tg + td)) / 1000 << " ms" << std::endl;
    }
    return 0;
}
