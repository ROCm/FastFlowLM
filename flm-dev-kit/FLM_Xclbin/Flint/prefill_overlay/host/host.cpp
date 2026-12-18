// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Test of the Flint prefill overlay: bfp16 dequant_mm (runtime m, fused GLU) and
// attention in ONE xclbin.
//
//   1. dequant_mm, Flint's shapes, row counts 64 .. 2048: bit for bit against the
//      standalone dequant_mm_bfp16_rtm2_glu_512x512x512 at 2048 rows (m = 128). That
//      kernel does the same arithmetic on plain-order blocks; the overlay reads the
//      relaid blocks the engine keeps for decode. Also against an fp64 reference.
//      Fused GLU: the overlay gathers [up | gate] from the engine's piece layout
//      (glu_gather_dma); its sigmoid (exp2) is not the standalone's (tanh), so row counts
//      are bit for bit against the overlay's own 2048-row run, and both are scored against
//      fp64 beside plain dispatch + host GLU (the engine's fallback).
//   2. switches dq <-> attn in both directions (dq at reduced m and GLU next to a switch):
//      dq bit for bit as above, attention (--attn-l rows = keys, learned sinks; window
//      --attn-window and causal) against the CPU reference (cos >= 0.999) and its first run
//   3. soak: --soak dispatches per shape, row counts and shapes in random order, each
//      bit for bit against its first run
//   4. speed: overlay vs standalone per shape
//
//   run.exe [--iters N] [--soak N] [--attn-l L] [--attn-window W]

#include <bits/stdc++.h>
#include <boost/program_options.hpp>
#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "metrices.hpp"
#include "cpu_q4_k.hpp"          // dequant_mm_bfp16_rtm2_glu_512x512x512/host
#include "util.hpp"              // reorder_cpy
#include "seq_gen.hpp"           // gen_dequant_mm_rtm, glu_repack (standalone)
#include "attn_ref.hpp"          // attn_cpu_ref
#include "overlay_host.hpp"

namespace po = boost::program_options;
using clk = std::chrono::steady_clock;

static constexpr uint32_t LMAX = 2048;
static const bf16 SENTINEL = bf16(12345.0f);

template <typename F>
static double time_us(F&& f, int iters) {
    for (int i = 0; i < 2; i++) f();
    clk::time_point t0 = clk::now();
    for (int i = 0; i < iters; i++) f();
    return std::chrono::duration<double, std::micro>(clk::now() - t0).count() / iters;
}

/// @brief every 32 x 256 block into the decode kernel's order, in place
/// @note Mirrors q4k_relayout_for_mmul in
///       FLM_DLL/detail/minicpm5_moe_npu/minicpm5_moe_model_def.cpp, which lays out
///       MiniCPM5's weights. The overlay's dequant_mm reads this order
///       (kernel/dq/q4_core.h), the standalone the plain one.
static void relayout_for_mmul(u8* data, size_t bytes) {
    constexpr size_t BLOCK = 4736, SCALES = 0, QS = 512;
    assert(bytes % BLOCK == 0);
    for (size_t b = 0; b < bytes / BLOCK; b++) {
        u8* blk = data + b * BLOCK;
        std::array<u8, BLOCK> old;
        memcpy(old.data(), blk, BLOCK);
        for (int k = 0; k < 16; k++)                 // 16 columns per k step
            for (int t = 0; t < 2; t++)              // rows 16t .. 16t+15
                for (int c = 0; c < 16; c++)
                    memcpy(blk + QS + (k * 2 + t) * 128 + c * 8,
                           old.data() + QS + (k * 16 + c) * 16 + t * 8, 8);
        for (int h = 0; h < 2; h++)
            for (int t = 0; t < 2; t++)
                for (int a = 0; a < 4; a++)
                    memcpy(blk + SCALES + ((h * 2 + t) * 4 + a) * 16,
                           old.data() + SCALES + (4 * h + a) * 32 + 16 * t, 16);
    }
}

/// @brief one MiniCPM5 dequant_mm shape: random q4_k weights, the standalone's and
///        the overlay's copies of them, and the dequantized weights for fp64 references.
///        GLU shapes (act 3) are one expert's up|gate: canonical rows [up 512 | gate 512]
///        (glu_repack's slab); the engine keeps them as [up piece | gate piece] repeated
///        (interleave_up_gate in minicpm5_moe_model_def.cpp), the same 32-row blocks moved.
struct dq_case {
    const char* name;
    uint32_t Din, Dout;
    int act;
    uint32_t piece;              // GLU: rows per [up | gate] piece of the engine layout
    uint32_t Dy;
    std::vector<bf16> w_deq;     // [Dout][Din], canonical row order
    buffer<u8> plain;            // packed q4_k, canonical row order, [row block][column block]

    dq_case(const char* name, uint32_t Din, uint32_t Dout, int act, uint32_t piece, uint32_t seed)
        : name(name), Din(Din), Dout(Dout), act(act), piece(piece), Dy(act == overlay::DQ_ACT_GLU ? Dout / 2 : Dout) {
        buffer<bf16> w((size_t)Dout * Din), wd((size_t)Dout * Din);
        plain = buffer<u8>(q4_k_size((size_t)Din * Dout));
        std::mt19937 rng(seed);
        std::normal_distribution<float> dist(0.0f, 0.02f);
        for (size_t i = 0; i < w.size(); i++) w[i] = bf16(dist(rng));
        q4_k_quantize_pack(plain.data(), wd.data(), w.data(), Dout, Din);
        w_deq.assign(wd.data(), wd.data() + wd.size());
    }
    bool glu() const { return act == overlay::DQ_ACT_GLU; }
    size_t bytes() const { return plain.size(); }

    /// the standalone's weights: pairs layout, glu_repack()ed for the GLU
    void fill_standalone(u8* dst) {
        if (!glu()) { reorder_cpy(dst, plain, Din, 2); return; }
        std::vector<u8> pairs(bytes());
        reorder_cpy(pairs.data(), plain, Din, 2);
        ::glu_repack(dst, pairs.data(), Din, Dout);
    }
    /// the overlay's weights: what the engine keeps (engine row order, pairs layout, relaid)
    void fill_overlay(u8* dst) {
        buffer<u8> eng(bytes());
        const size_t rb_bytes = bytes() / (Dout / QXNX_ROW_BLOCK_SIZE);
        if (!glu()) {
            memcpy(eng.data(), plain.data(), bytes());
        } else {
            const uint32_t half = Dout / 2 / QXNX_ROW_BLOCK_SIZE, pb = piece / QXNX_ROW_BLOCK_SIZE;
            assert(Dout == 1024 && piece % QXNX_ROW_BLOCK_SIZE == 0);
            u8* o = eng.data();
            for (uint32_t q = 0; q < half / pb; q++)
                for (uint32_t g = 0; g < 2; g++)            // up, then gate
                    for (uint32_t b = 0; b < pb; b++, o += rb_bytes)
                        memcpy(o, plain.data() + (size_t)(g * half + q * pb + b) * rb_bytes, rb_bytes);
        }
        reorder_cpy(dst, eng, Din, 2);
        relayout_for_mmul(dst, bytes());
    }
    /// fp64 truth of the first `rows` rows: y (plain) or silu(gate) * up (GLU)
    std::vector<double> truth(const bf16* x, int rows) const {
        std::vector<double> t((size_t)rows * Dy);
        #pragma omp parallel for collapse(2)
        for (int l = 0; l < rows; l++)
            for (uint32_t n = 0; n < Dy; n++) {
                auto dot = [&](uint32_t r) {
                    double a = 0;
                    for (uint32_t k = 0; k < Din; k++) a += (double)(float)x[(size_t)l * Din + k] * (float)w_deq[(size_t)r * Din + k];
                    return a;
                };
                if (!glu()) { t[(size_t)l * Dy + n] = dot(n); continue; }
                const double up = dot(n), gate = dot(Dout / 2 + n);
                t[(size_t)l * Dy + n] = up * gate / (1.0 + std::exp(-gate));
            }
        return t;
    }
};

static double rel_rms(const bf16* got, const std::vector<double>& truth) {
    double e = 0, r = 0;
    for (size_t i = 0; i < truth.size(); i++) {
        const double d = (double)(float)got[i] - truth[i];
        e += d * d;
        r += truth[i] * truth[i];
    }
    return std::sqrt(e / r);
}

/// rows of `got` (pitch width) that differ from `ref` in the first `rows`
static size_t rows_differing(const bf16* got, const bf16* ref, uint32_t rows, uint32_t width) {
    size_t n = 0;
    for (uint32_t l = 0; l < rows; l++) n += memcmp(got + (size_t)l * width, ref + (size_t)l * width, width * sizeof(bf16)) != 0;
    return n;
}

/// rows in [from, to) that are no longer all SENTINEL
static size_t rows_written(const bf16* y, uint32_t from, uint32_t to, uint32_t width) {
    size_t n = 0;
    for (uint32_t l = from; l < to; l++)
        for (uint32_t i = 0; i < width; i++)
            if (std::bit_cast<uint16_t>(y[(size_t)l * width + i]) != std::bit_cast<uint16_t>(SENTINEL)) { n++; break; }
    return n;
}

int main(int argc, char** argv) {
    po::options_description desc("Allowed options");
    desc.add_options()("iters,i", po::value<int>()->default_value(20), "timing iterations")
        ("soak", po::value<int>()->default_value(400), "soak dispatches per shape")
        ("attn-l", po::value<int>()->default_value(1024), "attention query rows = keys (multiple of 128)")
        ("attn-window", po::value<int>()->default_value(513), "sliding window of the SWA checks (q - k < window)");
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    const int ITERS = vm["iters"].as<int>();
    const int SOAK = vm["soak"].as<int>();
    const int AL = vm["attn-l"].as<int>();
    const int AW = vm["attn-window"].as<int>();

    xrt::device device(0);
    npu_xclbin_manager mgr(device_npu2, &device, false);
    npu_app_manager* std_mgr = mgr.register_xclbin("../../dequant_mm_bfp16_rtm2_glu_512x512x512/build/xclbins/dequant_mm.xclbin");
    npu_app_manager* ovl_mgr = mgr.register_xclbin("build/xclbins/overlay.xclbin");

    // ---- Flint's dequant_mm shapes (0 .. 4 are the ones section 2 switches between) ------
    std::vector<std::unique_ptr<dq_case>> cases;
    cases.push_back(std::make_unique<dq_case>("k|v|q 2048 -> 5120", 2048, 5120, 0, 0, 1));
    cases.push_back(std::make_unique<dq_case>("o 4096 -> 2048", 4096, 2048, 0, 0, 2));
    cases.push_back(std::make_unique<dq_case>("expert down 512 -> 2048", 512, 2048, 0, 0, 3));
    cases.push_back(std::make_unique<dq_case>("expert up|gate GLU (pieces 64)", 2048, 1024, 3, 64, 4));
    cases.push_back(std::make_unique<dq_case>("expert up|gate GLU (pieces 256)", 2048, 1024, 3, 256, 5));
    // shared expert (1024) and dense layers 0, 1 (6144): plain, GLU on the host
    cases.push_back(std::make_unique<dq_case>("shared up|gate 2048 -> 2048", 2048, 2048, 0, 0, 6));
    cases.push_back(std::make_unique<dq_case>("shared down 1024 -> 2048", 1024, 2048, 0, 0, 7));
    cases.push_back(std::make_unique<dq_case>("dense up|gate 2048 -> 12288", 2048, 12288, 0, 0, 8));
    cases.push_back(std::make_unique<dq_case>("dense down 6144 -> 2048", 6144, 2048, 0, 0, 9));
    const std::vector<uint32_t> rowsets = {64, 128, 200, 264, 512, 520, 1032, 1536, 2048};
    const uint32_t DIN_MAX = 6144, DY_MAX = 12288;

    buffer<bf16> x_host((size_t)LMAX * DIN_MAX);
    {
        std::mt19937 rng(99);
        std::normal_distribution<float> xd(0.0f, 1.0f);
        for (size_t i = 0; i < x_host.size(); i++) x_host[i] = bf16(xd(rng));
    }
    // x is [LMAX][Din] for every shape: the first LMAX * Din values of x_host

    // ---- attention data (32 q / 4 kv heads, dh 128, decode KV layout) ------------------
    if (AL % 128 != 0 || AL <= 0) { std::cout << "--attn-l must be a positive multiple of 128" << std::endl; return 1; }
    const int MAX_L = std::max(1024, AL), HEADS = 32, KV_HEADS = 4, DH = 128, PER_COL = 2;
    if (AW < 1) { std::cout << "--attn-window must be positive" << std::endl; return 1; }
    const int DQ = HEADS * DH, DK = KV_HEADS * DH;
    const int KV_CACHE_SIZE = MAX_L * 2 * DK;
    buffer<bf16> q_host((size_t)AL * DQ), k_host((size_t)AL * DK), v_host((size_t)AL * DK);
    {
        std::mt19937 rng(32);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (size_t i = 0; i < q_host.size(); i++) q_host[i] = (bf16)dist(rng);
        for (size_t i = 0; i < k_host.size(); i++) k_host[i] = (bf16)dist(rng);
        for (size_t i = 0; i < v_host.size(); i++) v_host[i] = (bf16)dist(rng);
    }
    // learned sinks around the scores' range, bf16 like the kernel holds them
    std::vector<float> sinks(HEADS);
    {
        std::mt19937 rng(7);
        std::normal_distribution<float> dist(1.0f, 2.0f);
        for (float& s : sinks) s = (float)(bf16)dist(rng);
    }
    buffer<bf16> kv_host(KV_CACHE_SIZE);
    for (int i = 0; i < KV_CACHE_SIZE; i++) kv_host[i] = (bf16)((i & 1) ? 64.0f : -64.0f);   // finite junk past L
    for (int j = 0; j < AL; j++) {
        for (int h = 0; h < KV_HEADS; h++) {
            const size_t row = (size_t)j * PER_COL * DH + (size_t)(h % PER_COL) * DH;
            const size_t kb = (size_t)(h / PER_COL) * MAX_L * PER_COL * DH;           // [K col0][K col1]
            const size_t vb = (size_t)(2 + h / PER_COL) * MAX_L * PER_COL * DH;       // [V col0][V col1]
            memcpy(kv_host.data() + kb + row, k_host.data() + (size_t)j * DK + h * DH, DH * sizeof(bf16));
            memcpy(kv_host.data() + vb + row, v_host.data() + (size_t)j * DK + h * DH, DH * sizeof(bf16));
        }
    }
    // [0]: causal (full-attention layers), [1]: window AW (sliding layers); both with sinks
    buffer<bf16> o_cpu[2] = {buffer<bf16>((size_t)AL * DQ), buffer<bf16>((size_t)AL * DQ)};
    for (int swa = 0; swa < 2; swa++) {
        attn_ref_config cfg;
        cfg.dh = DH;
        cfg.n_q_heads = HEADS;
        cfg.n_kv_heads = KV_HEADS;
        cfg.window_size = swa ? AW : MAX_L;
        cfg.scale = 1.0f / std::sqrt((float)DH);
        cfg.sinks = sinks;
        attn_cpu_ref(o_cpu[swa], q_host, k_host, v_host, AL, 0, cfg);
    }

    bool pass = true;
    std::cout << std::fixed;

    // ---- standalone references, all first: the overlay must start from a full
    //      switch after another xclbin ran ------------------------------------------------
    std::vector<std::vector<bf16>> ref(cases.size());
    std::vector<double> t_std(cases.size());
    {
        npu_app std0 = std_mgr->create_app();
        buffer<bf16> s_x = std0.create_bo_buffer<bf16>((size_t)LMAX * DIN_MAX);
        buffer<bf16> s_y = std0.create_bo_buffer<bf16>((size_t)LMAX * DY_MAX);
        s_x.copy_from(x_host.data(), x_host.size());
        s_x.sync_to_device();
        for (size_t ci = 0; ci < cases.size(); ci++) {
            dq_case& c = *cases[ci];
            npu_app app = std_mgr->create_app();
            gen_dequant_mm_rtm(app.seq(), LMAX, c.Din, c.Dout, 0, 0, c.act);
            buffer<u8> s_w = std0.create_bo_buffer<u8>(c.bytes());
            c.fill_standalone(s_w.data());
            s_w.sync_to_device();
            s_y.memset(SENTINEL);
            s_y.sync_to_device();
            ert_cmd_state st = app(s_y, s_x, s_w);
            s_y.sync_from_device();
            if (st != ERT_CMD_STATE_COMPLETED) { std::cout << "[ref] " << c.name << ": state " << app.cmd_state_map[st] << std::endl; return 1; }
            ref[ci].assign(s_y.data(), s_y.data() + (size_t)LMAX * c.Dy);
            t_std[ci] = time_us([&] { app(s_y, s_x, s_w); }, ITERS);
        }
    }

    // ---- overlay buffers and apps --------------------------------------------------------
    int cfg = -1;
    npu_app first = ovl_mgr->create_app();
    overlay::gen_dq_run(first.seq(), cfg, LMAX, cases[0]->Din, cases[0]->Dout, 0, 0, 0);   // full switch (fresh xclbin)
    buffer<bf16> o_x = first.create_bo_buffer<bf16>((size_t)LMAX * DIN_MAX);
    buffer<bf16> o_y = first.create_bo_buffer<bf16>((size_t)LMAX * DY_MAX);
    o_x.copy_from(x_host.data(), x_host.size());
    o_x.sync_to_device();
    std::vector<buffer<u8>> o_w;
    for (auto& c : cases) {
        o_w.push_back(first.create_bo_buffer<u8>(c->bytes()));
        c->fill_overlay(o_w.back().data());
        o_w.back().sync_to_device();
    }
    buffer<bf16> o_o = first.create_bo_buffer<bf16>((size_t)AL * DQ);
    buffer<bf16> o_q = first.create_bo_buffer<bf16>((size_t)AL * DQ);
    buffer<bf16> o_kv = first.create_bo_buffer<bf16>(KV_CACHE_SIZE);
    o_q.copy_from(q_host.data(), q_host.size());
    o_kv.copy_from(kv_host.data(), kv_host.size());
    o_q.sync_to_device();
    o_kv.sync_to_device();

    // a dq app that expects the array configured as `from`
    auto make_dq = [&](int from, size_t ci, uint32_t rows) {
        auto app = std::make_unique<npu_app>(ovl_mgr->create_app());
        const dq_case& c = *cases[ci];
        overlay::gen_dq_run(app->seq(), from, rows, c.Din, c.Dout, 0, 0, c.act, c.glu() ? c.piece : 0);
        return app;
    };
    auto make_attn = [&](int from, bool swa = true) {
        auto app = std::make_unique<npu_app>(ovl_mgr->create_app());
        overlay::gen_attn_run(app->seq(), from, 0, AL, MAX_L, AW, 16, DH, HEADS, KV_HEADS, PER_COL, KV_CACHE_SIZE,
                              swa, sinks.data());
        return app;
    };
    // run a dq app; bit for bit against the standalone on `rows` rows, nothing past `covered` written
    auto run_dq = [&](npu_app& app, size_t ci, uint32_t rows, const std::string& label, bool quiet = false) {
        const dq_case& c = *cases[ci];
        const uint32_t covered = overlay::rtm_pick_geometry(rows).covered;
        std::fill(o_y.data(), o_y.data() + (size_t)LMAX * c.Dy, SENTINEL);
        o_y.sync_to_device();
        ert_cmd_state st = app(o_y, o_x, o_w[ci]);
        o_y.sync_from_device();
        const size_t bad = rows_differing(o_y.data(), ref[ci].data(), rows, c.Dy);
        const size_t over = rows_written(o_y.data(), covered, LMAX, c.Dy);
        const bool ok = st == ERT_CMD_STATE_COMPLETED && bad == 0 && over == 0;
        if (!ok || !quiet)
            std::cout << "[check] " << std::left << std::setw(44) << label << " rows " << std::setw(5) << rows
                      << (st == ERT_CMD_STATE_COMPLETED ? "" : " state " + std::string(app.cmd_state_map[st]))
                      << " rows != ref " << bad << ", written past covered " << over << (ok ? "  OK" : "  FAIL") << std::endl;
        return ok;
    };
    std::vector<bf16> attn_first[2];
    auto run_at = [&](npu_app& app, const std::string& label, bool swa = true) {
        o_o.memset((bf16)-1.0f);
        o_o.sync_to_device();
        ert_cmd_state st = app(o_o, o_q, o_kv);
        o_o.sync_from_device();
        buffer<bf16> g((size_t)AL * DQ), c((size_t)AL * DQ);
        g.copy_from(o_o.data(), g.size());
        c.copy_from(o_cpu[swa].data(), c.size());
        error_metrics m = get_error_metrics(g, c);
        if (attn_first[swa].empty()) attn_first[swa].assign(o_o.data(), o_o.data() + g.size());
        const size_t diff = rows_differing(o_o.data(), attn_first[swa].data(), AL, DQ);
        const bool ok = st == ERT_CMD_STATE_COMPLETED && m.CosineSimilarity >= 0.999f && diff == 0;
        std::cout << "[check] " << std::left << std::setw(44) << (label + (swa ? " w " + std::to_string(AW) : " causal"))
                  << " cos vs CPU " << std::setprecision(6)
                  << m.CosineSimilarity << ", rows != first run " << diff << (ok ? "  OK" : "  FAIL") << std::endl;
        return ok;
    };

    // ---- 1. shapes x row counts, bit for bit; fp64 error ------------------------------
    // apps[ci][ri]: built for an array configured for dq (they run back to back)
    std::vector<std::vector<std::unique_ptr<npu_app>>> apps(cases.size());
    for (size_t ci = 0; ci < cases.size(); ci++)
        for (uint32_t rows : rowsets) apps[ci].push_back(make_dq(overlay::OP_DQ, ci, rows));
    pass &= run_dq(first, 0, LMAX, std::string(cases[0]->name) + " (full switch)");
    const int NT = 32;     // rows scored against fp64
    for (size_t ci = 0; ci < cases.size(); ci++) {
        dq_case& c = *cases[ci];
        const std::vector<double> t = c.truth(x_host.data(), NT);
        double e_std = 0;
        if (c.glu()) {
            // the overlay's GLU takes sigmoid from exp2, the standalone's from tanh: the overlay's
            // own m = 128 run (LMAX rows) is the reference every row count matches bit for bit
            e_std = rel_rms(ref[ci].data(), t);
            std::fill(o_y.data(), o_y.data() + (size_t)LMAX * c.Dy, SENTINEL);
            o_y.sync_to_device();
            (*apps[ci].back())(o_y, o_x, o_w[ci]);
            o_y.sync_from_device();
            ref[ci].assign(o_y.data(), o_y.data() + (size_t)LMAX * c.Dy);
        }
        for (size_t ri = 0; ri < rowsets.size(); ri++) pass &= run_dq(*apps[ci][ri], ci, rowsets[ri], c.name);
        const double e = rel_rms(ref[ci].data(), t);
        std::cout << "[fp64] " << std::left << std::setw(45) << c.name << " rel-rms " << std::setprecision(4) << 100 * e << " %";
        if (c.glu()) std::cout << "  (standalone, tanh silu " << 100 * e_std << " %)";
        bool ok = e < (c.glu() ? 0.035 : 0.025);
        if (c.glu()) {
            // the engine's fallback: plain dispatch on the same weights, host GLU (silu
            // rounded to bf16, then * up: minicpm5_moe_cpu_functions.hpp silu_glu_row)
            npu_app plain = ovl_mgr->create_app();
            int from = overlay::OP_DQ;
            overlay::gen_dq_run(plain.seq(), from, LMAX, c.Din, c.Dout, 0, 0, 0);
            o_y.sync_to_device();
            plain(o_y, o_x, o_w[ci]);
            o_y.sync_from_device();
            std::vector<bf16> hid((size_t)NT * c.Dy);
            for (int l = 0; l < NT; l++) {
                const bf16* f = o_y.data() + (size_t)l * c.Dout;
                for (uint32_t s = 0; s < c.Dy / c.piece; s++)
                    for (uint32_t i = 0; i < c.piece; i++) {
                        const float up = (float)f[s * 2 * c.piece + i], g = (float)f[s * 2 * c.piece + c.piece + i];
                        const float silu = (float)(bf16)(g / (1.0f + std::exp(-g)));
                        hid[(size_t)l * c.Dy + s * c.piece + i] = (bf16)(silu * up);
                    }
            }
            std::cout << "  (plain + host GLU " << 100 * rel_rms(hid.data(), t) << " %)";
        }
        std::cout << (ok ? "  OK" : "  FAIL") << std::endl;
        pass &= ok;
    }

    // ---- 2. switches dq <-> attn ---------------------------------------------------------
    {
        auto at_sw = make_attn(overlay::OP_DQ);
        auto at_ns = make_attn(overlay::OP_ATTN);
        auto glu_from_attn = make_dq(overlay::OP_ATTN, 3, 264);     // GLU, m 80, right after attention
        auto kvqg_from_attn = make_dq(overlay::OP_ATTN, 0, 520);    // m 48
        auto down_from_attn = make_dq(overlay::OP_ATTN, 2, LMAX);   // m 128
        auto o_full = make_dq(-1, 1, 1032);                          // full switch, from attention
        auto at_causal = make_attn(overlay::OP_ATTN, false);
        pass &= run_at(*at_sw, "attn (switch from dq GLU)");        // the array is on dq, last run: GLU
        pass &= run_at(*at_ns, "attn (no switch)");
        pass &= run_at(*at_causal, "attn (no switch)", false);
        pass &= run_at(*at_ns, "attn (no switch, after causal)");
        pass &= run_dq(*glu_from_attn, 3, 264, "dq GLU (switch from attn)");
        pass &= run_at(*at_sw, "attn (switch from dq GLU m 80)");
        pass &= run_dq(*kvqg_from_attn, 0, 520, "dq kvqg (switch from attn)");
        pass &= run_dq(*apps[4][3], 4, rowsets[3], "dq GLU (no switch)");
        pass &= run_dq(*apps[1][0], 1, rowsets[0], "dq o m 16 (no switch)");
        pass &= run_at(*at_sw, "attn (switch from dq m 16)");
        pass &= run_dq(*down_from_attn, 2, LMAX, "dq down (switch from attn)");
        pass &= run_at(*at_sw, "attn (switch from dq m 128)");
        // a resumed prompt: a chunk off a 128 boundary gives the rows the whole run gave, bit for
        // bit (the full switch after it puts the array back on dq for the soak)
        // (with --attn-l 2048 the window starts past key 0 for all three)
        const std::pair<int, int> resumes[] = {{AL / 2 + 37, 256}, {AL / 2 + 161, 128}, {AL - 348, 128}};
        for (const auto& [R, RL] : resumes) {
            if (R + RL + 128 > AL) continue;
            buffer<bf16> r_q = first.create_bo_buffer<bf16>((size_t)RL * DQ);
            r_q.copy_from(q_host.data() + (size_t)R * DQ, (size_t)RL * DQ);
            r_q.sync_to_device();
            int from = overlay::OP_ATTN;   // after the attention run above
            for (int swa = 1; swa >= 0; swa--) {
                npu_app app = ovl_mgr->create_app();
                overlay::gen_attn_run(app.seq(), from, R, RL, MAX_L, AW, 16, DH, HEADS, KV_HEADS, PER_COL, KV_CACHE_SIZE,
                                      swa, sinks.data());
                o_o.memset((bf16)-1.0f);
                o_o.sync_to_device();
                ert_cmd_state st = app(o_o, r_q, o_kv);
                o_o.sync_from_device();
                const size_t diff = rows_differing(o_o.data(), attn_first[swa].data() + (size_t)R * DQ, RL, DQ);
                const bool ok = st == ERT_CMD_STATE_COMPLETED && diff == 0;
                std::cout << "[check] " << std::left << std::setw(44)
                          << ("attn resumed at " + std::to_string(R) + (swa ? " w " + std::to_string(AW) : " causal"))
                          << " rows " << RL << ", rows != whole run " << diff << (ok ? "  OK" : "  FAIL") << std::endl;
                pass &= ok;
            }
        }
        // a prompt (a chunk, a cached prefix) that ends inside an 8-key group: the keys and
        // queries after its end are zero here and real in the whole run, and no row before the
        // end may see the difference (ends 2 and 9 past a 16-key block: both row halves)
        for (const int n : {93, 100}) {
            const int R = AL / 2 + 37, RL = 128, E = R + n;
            if (R + RL + 128 > AL) continue;
            buffer<bf16> e_kv = first.create_bo_buffer<bf16>(KV_CACHE_SIZE);
            e_kv.copy_from(kv_host.data(), kv_host.size());
            for (int c = 0; c < 4; c++)   // [K col0][K col1][V col0][V col1]
                std::fill(e_kv.data() + ((size_t)c * MAX_L + E) * PER_COL * DH,
                          e_kv.data() + (size_t)(c + 1) * MAX_L * PER_COL * DH, (bf16)0.0f);
            e_kv.sync_to_device();
            buffer<bf16> r_q = first.create_bo_buffer<bf16>((size_t)RL * DQ);
            std::fill(r_q.data(), r_q.data() + (size_t)RL * DQ, (bf16)0.0f);
            r_q.copy_from(q_host.data() + (size_t)R * DQ, (size_t)n * DQ);
            r_q.sync_to_device();
            int from = overlay::OP_ATTN;
            for (int swa = 1; swa >= 0; swa--) {
                npu_app app = ovl_mgr->create_app();
                overlay::gen_attn_run(app.seq(), from, R, RL, MAX_L, AW, 16, DH, HEADS, KV_HEADS, PER_COL, KV_CACHE_SIZE,
                                      swa, sinks.data());
                o_o.memset((bf16)-1.0f);
                o_o.sync_to_device();
                ert_cmd_state st = app(o_o, r_q, e_kv);
                o_o.sync_from_device();
                const size_t diff = rows_differing(o_o.data(), attn_first[swa].data() + (size_t)R * DQ, n, DQ);
                const bool ok = st == ERT_CMD_STATE_COMPLETED && diff == 0;
                std::cout << "[check] " << std::left << std::setw(44)
                          << ("attn ending at " + std::to_string(E) + (swa ? " w " + std::to_string(AW) : " causal"))
                          << " rows " << n << ", rows != whole run " << diff << (ok ? "  OK" : "  FAIL") << std::endl;
                pass &= ok;
            }
        }
        pass &= run_dq(*o_full, 1, 1032, "dq o (full switch from attn)");
        pass &= run_dq(*apps[3][8], 3, rowsets[8], "dq GLU (no switch)");
    }
    std::cout << "[check] " << (pass ? "PASSED" : "FAILED") << std::endl;
    if (!pass) return 1;

    // ---- 3. soak -------------------------------------------------------------------------
    {
        std::mt19937 rng(5);
        std::vector<std::pair<size_t, size_t>> order;
        for (size_t ci = 0; ci < cases.size(); ci++)
            for (int k = 0; k < SOAK; k++) order.push_back({ci, k % rowsets.size()});
        std::shuffle(order.begin(), order.end(), rng);
        size_t fails = 0;
        const clk::time_point t0 = clk::now();
        for (auto [ci, ri] : order) fails += !run_dq(*apps[ci][ri], ci, rowsets[ri], cases[ci]->name, true);
        std::cout << "[soak] " << order.size() << " dispatches (" << SOAK << " per shape, random shapes and row counts) in "
                  << std::setprecision(1) << std::chrono::duration<double>(clk::now() - t0).count() << " s: "
                  << fails << " failed" << (fails ? "  FAIL" : "  OK") << std::endl;
        if (fails) return 1;
    }

    // ---- 4. speed --------------------------------------------------------------------------
    std::cout << std::setprecision(0);
    for (size_t ci = 0; ci < cases.size(); ci++) {
        const dq_case& c = *cases[ci];
        auto& a2048 = *apps[ci].back();
        auto& a264 = *apps[ci][3];
        const double t_full = time_us([&] { a2048(o_y, o_x, o_w[ci]); }, ITERS);
        const double t_264 = time_us([&] { a264(o_y, o_x, o_w[ci]); }, ITERS);
        std::cout << "[speed] " << std::left << std::setw(40) << c.name << " 2048 rows: standalone " << t_std[ci]
                  << " us, overlay " << t_full << " us; 264 rows: overlay " << t_264 << " us" << std::endl;
    }
    {
        // the array is on dq after the timings above; dq GLU 264 rows <-> attention
        auto at_sw = make_attn(overlay::OP_DQ), at_ns = make_attn(overlay::OP_ATTN);
        auto dq_sw = make_dq(overlay::OP_ATTN, 3, 264);
        npu_app& dq_ns = *apps[3][3];
        const double t_dq = time_us([&] { dq_ns(o_y, o_x, o_w[3]); }, ITERS);
        (*at_sw)(o_o, o_q, o_kv);
        const double t_at = time_us([&] { (*at_ns)(o_o, o_q, o_kv); }, ITERS);
        const double t_pair = time_us([&] { (*dq_sw)(o_y, o_x, o_w[3]); (*at_sw)(o_o, o_q, o_kv); }, ITERS);
        std::cout << "[speed] attention L " << AL << ": " << t_at << " us; switch dq <-> attn: "
                  << (t_pair - t_at - t_dq) / 2 << " us each way (pair " << t_pair << " us)" << std::endl;
    }
    return 0;
}
