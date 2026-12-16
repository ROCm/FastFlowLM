// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// dequant_mm.xclbin against a CPU reference on random Q4_K weights and bf16 activations, then timing.
//   run.exe [xclbin=build/xclbins/dequant_mm.xclbin] [L=512] [Din=2560] [Dout=1024] [act=0] [iters=10] [w16=0]
// w16 1: the VISION build (bf16 weights + bias, act 0 / 2 / 4); 2: the TEXT_W16 build (bf16 weights + bias, x in
// bfp16 as TEXT, act 0 / 1 / 2 / 3 / 5)
// act 0 none, 1 silu, 2 gelu, 3 GLU (Dout weight rows in slabs [up 512 | gate 512] -> Dout / 2 channels)
// act 5: chain_test, a GLU mm into bfp16 hid and a down mm to [Dn=2560] (argument 8) reading it; argument 9 = 2:
// the TEXT_W16 build
// An xclbin path containing "SHARE" selects the SHARE build's sequences (gen_dequant_mm_acc16 share); one containing
// "GEGLU" (the TEXT_W16_GEGLU build) checks the GLU acts with tanh GELU as the gate activation.
// The reference multiplies the bfp16-rounded x (exactly what the cores see) by the dequantised weights in fp32,
// so the reported error is the kernel's own: bfp16 weights and the bf16 partial sums between 256 k slices.
#include <bits/stdc++.h>
#include <stdfloat>
#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/utils.hpp"
#include "seq_gen.hpp"
#include "cpu_q4_k.hpp"

using clk = std::chrono::steady_clock;
static bool g_share = false;
static int g_glu_act = 1;   // the GLU gate activation of act_ref: 1 silu, 2 tanh GELU (GEGLU build)

// row-block-major Q4_K chunks -> the device layout (pairs of row blocks interleaved along the column blocks)
static void device_layout(uint8_t* dst, const uint8_t* src, uint32_t Dout, uint32_t Din) {
    const size_t bb = q4_k_block::BYTES;
    const uint32_t bpr = Din / q4_k_block::COLS;
    for (uint32_t rb = 0; rb < Dout / q4_k_block::ROWS; rb++)
        for (uint32_t cb = 0; cb < bpr; cb++)
            memcpy(dst + ((size_t)(rb / 2) * 2 * bpr + (size_t)cb * 2 + rb % 2) * bb, src + ((size_t)rb * bpr + cb) * bb, bb);
}

static float act_ref(float v, int act) {
    if (act == 1) return v / (1.0f + std::exp(-v));
    if (act == 2) return 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
    if (act == 4) return v / (1.0f + std::exp(-1.702f * v));
    return v;
}

static void suspect(const char* why) {
    if (const char* f = getenv("NPU_SUSPECT_FILE")) { FILE* fp = fopen(f, "w"); if (fp) { fprintf(fp, "%s\n", why); fclose(fp); } }
}

struct err_stats {
    double se = 0, sr = 0, dot = 0, sy = 0; float max_err = 0, max_ref = 0; size_t bad = 0;
    void add(float y, float r) {
        if (!std::isfinite(y)) { bad++; return; }
        se += (double)(y - r) * (y - r); sr += (double)r * r; dot += (double)y * r; sy += (double)y * y;
        max_err = std::max(max_err, std::fabs(y - r)); max_ref = std::max(max_ref, std::fabs(r));
    }
    double rel() const { return std::sqrt(se / sr); }
    void print(const char* what) const {
        printf("%s: rel_l2 %.5f  cos %.7f  max_err %.4f (max |ref| %.3f)  nonfinite %zu\n", what, rel(),
               dot / std::sqrt(sr * sy), max_err, max_ref, bad);
    }
};

static double time_min_us(npu_app& app, buffer<bf16>* y, buffer<uint8_t>* y8, buffer<uint8_t>& x, buffer<uint8_t>& w, int iters) {
    double best = 1e30;
    for (int i = 0; i < iters; i++) {
        auto a = clk::now();
        ert_cmd_state st = y ? app(*y, x, w) : app(*y8, x, w);
        auto b = clk::now();
        if (st != ERT_CMD_STATE_COMPLETED) { printf("run state %d: FAILED\n", (int)st); suspect("acc16 run.exe timing run did not complete"); exit(1); }
        best = std::min(best, std::chrono::duration<double, std::micro>(b - a).count());
    }
    return best;
}

// act 5 chain: x (L x Din) -> GLU mm (Dout weight rows, act 5) -> hid (Dout / 2 channels, bfp16 regions) -> down mm
// (Dout / 2 -> Dn) reading hid as x_hid. hid is checked against the fp32 GLU, y against the down mm of the decoded
// NPU hid (the down kernel's own error) and of the fp32 GLU (end to end).
static int chain_test(const std::string& xclbin, uint32_t L, uint32_t Din, uint32_t Dout, uint32_t Dn, int iters, bool w16) {
    const uint32_t H = Dout / 2;
    printf("dequant_mm acc16%s act 5 chain: L %u Din %u -> GLU %u -> hid %u -> %u\n", w16 ? " w16" : "", L, Din, Dout, H, Dn);
    std::mt19937 rng(1);
    std::normal_distribution<float> wdist(0.f, 0.02f), xdist(0.f, 1.f);
    std::vector<bf16> w((size_t)Dout * Din), wd((size_t)Dout * Din), w2((size_t)Dn * H), w2d((size_t)Dn * H), x((size_t)L * Din);
    for (auto& v : w) v = bf16(wdist(rng));
    for (auto& v : w2) v = bf16(wdist(rng));
    for (auto& v : x) v = bf16(xdist(rng));
    for (uint32_t k = 0; k < Din; k += 97) for (uint32_t l = 0; l < L; l++) x[(size_t)l * Din + k] = bf16(20.f * xdist(rng));
    std::vector<uint8_t> wq, w2q;
    if (w16) {
        // the reference weights are the bfp16 values the cores multiply
        wq.resize(acc16::w16_bytes(Din, Dout));
        w2q.resize(acc16::w16_bytes(H, Dn));
        acc16::acc16_pack_w16_glu(wq.data(), w.data(), Din, Dout);
        acc16::acc16_pack_w16(w2q.data(), w2.data(), (const bf16*)nullptr, H, Dn);
        std::vector<uint8_t> wp(acc16::w16_bytes(Din, Dout));
        acc16::acc16_pack_w16(wp.data(), w.data(), (const bf16*)nullptr, Din, Dout);
#pragma omp parallel for
        for (uint32_t n = 0; n < Dout; n++)
            for (uint32_t k = 0; k < Din; k++) wd[(size_t)n * Din + k] = bf16(acc16::w16_value(wp.data(), Din, n, k));
#pragma omp parallel for
        for (uint32_t n = 0; n < Dn; n++)
            for (uint32_t k = 0; k < H; k++) w2d[(size_t)n * H + k] = bf16(acc16::w16_value(w2q.data(), H, n, k));
    } else {
        wq.resize(q4_k_block::BYTES * (size_t)Dout / 32 * Din / 256);
        w2q.resize(q4_k_block::BYTES * (size_t)Dn / 32 * H / 256);
        q4_k_quantize_pack(wq.data(), wd.data(), w.data(), Dout, Din);
        q4_k_quantize_pack(w2q.data(), w2d.data(), w2.data(), Dn, H);
    }

    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    npu_app_manager* mm = mgr.register_xclbin(xclbin);
    npu_app up = mm->create_app(), down = mm->create_app();
    acc16::gen_dequant_mm_acc16(up.seq(), L, Din, Dout, 0, 0, 5, 0, 0, false, w16, g_share);
    acc16::gen_dequant_mm_acc16(down.seq(), L, H, Dn, 0, 0, 0, 0, 0, true, w16, g_share);
    buffer<uint8_t> hb = up.create_bo_buffer<uint8_t>(acc16::hid_bytes(L, H));
    buffer<uint8_t> xb = up.create_bo_buffer<uint8_t>(acc16::x_bytes(L, Din));
    buffer<uint8_t> wb = up.create_bo_buffer<uint8_t>(wq.size());
    buffer<uint8_t> w2b = down.create_bo_buffer<uint8_t>(w2q.size());
    buffer<bf16> yb = down.create_bo_buffer<bf16>((size_t)L * Dn);
    if (w16) {
        memcpy(wb.data(), wq.data(), wq.size());
        memcpy(w2b.data(), w2q.data(), w2q.size());
    } else {
        device_layout(wb.data(), wq.data(), Dout, Din);
        device_layout(w2b.data(), w2q.data(), Dn, H);
    }
    std::vector<uint8_t> xq(acc16::x_bytes(L, Din));
    acc16::acc16_pack_x(xq.data(), x.data(), L, Din);
    memcpy(xb.data(), xq.data(), xq.size());
    memset(hb.data(), 0xA5, hb.size());
    yb.memset(bf16(-777.f));
    wb.sync_to_device(); w2b.sync_to_device(); xb.sync_to_device(); hb.sync_to_device(); yb.sync_to_device();

    ert_cmd_state st = up(hb, xb, wb);
    if (st != ERT_CMD_STATE_COMPLETED) { printf("GLU run state %d: FAILED\n", (int)st); suspect("acc16 act 5 run did not complete"); return 1; }
    st = down(yb, hb, w2b);
    if (st != ERT_CMD_STATE_COMPLETED) { printf("down run state %d: FAILED\n", (int)st); suspect("acc16 x_hid run did not complete"); return 1; }
    hb.sync_from_device(); yb.sync_from_device();

    std::vector<float> xf((size_t)L * Din), hn((size_t)L * H), hr((size_t)L * H);
    for (uint32_t l = 0; l < L; l++)
        for (uint32_t k = 0; k < Din; k++)
            xf[(size_t)l * Din + k] = acc16::unpack_value(xq.data() + ((size_t)(l / 8) * (Din / 8) + k / 8) * acc16::TILE_BYTES + (l % 8) * 9, k % 8);
    auto dot = [](const float* a, const bf16* b, uint32_t n) { float s = 0; for (uint32_t k = 0; k < n; k++) s += a[k] * (float)b[k]; return s; };
    err_stats eh, ey, ee;
#pragma omp parallel for
    for (uint32_t l = 0; l < L; l++)
        for (uint32_t n = 0; n < H; n++) {
            const uint32_t upr = 1024 * (n / 512) + n % 512;
            const float u = dot(&xf[(size_t)l * Din], &wd[(size_t)upr * Din], Din), g = dot(&xf[(size_t)l * Din], &wd[(size_t)(upr + 512) * Din], Din);
            hr[(size_t)l * H + n] = act_ref(g, g_glu_act) * u;
            const size_t off = g_share ? acc16::hid_tile_offset_share(l / 8, n / 8, H) : acc16::hid_tile_offset(l / 8, n / 8, H);
            hn[(size_t)l * H + n] = acc16::unpack_value(hb.data() + off + (l % 8) * 9, n % 8);
        }
    for (size_t i = 0; i < hn.size(); i++) eh.add(hn[i], hr[i]);
    std::vector<float> yr((size_t)L * Dn), ye((size_t)L * Dn);
#pragma omp parallel for
    for (uint32_t l = 0; l < L; l++)
        for (uint32_t n = 0; n < Dn; n++) {
            yr[(size_t)l * Dn + n] = dot(&hn[(size_t)l * H], &w2d[(size_t)n * H], H);
            ye[(size_t)l * Dn + n] = dot(&hr[(size_t)l * H], &w2d[(size_t)n * H], H);
        }
    size_t unwritten = 0;
    for (size_t i = 0; i < yr.size(); i++) {
        const float y = (float)yb[i];
        if (y == (float)bf16(-777.f)) unwritten++;
        ey.add(y, yr[i]);
        ee.add(y, ye[i]);
    }
    eh.print("hid vs fp32 GLU");
    ey.print("y vs down(NPU hid)");
    ee.print("y vs down(fp32 GLU)");
    if (unwritten) printf("unwritten outputs %zu\n", unwritten);
    for (int i = 0; i < 4; i++) {
        const size_t l = i * (L / 4) + 3, n = i * (H / 4) + 5, m = i * (Dn / 4) + 5;
        printf("  hid[%zu][%zu] npu %.4f ref %.4f   y[%zu][%zu] npu %.4f ref %.4f\n", l, n, hn[l * H + n], hr[l * H + n],
               l, m, (float)yb[l * Dn + m], yr[l * Dn + m]);
    }
    const bool pass = eh.bad == 0 && ey.bad == 0 && unwritten == 0 && eh.rel() < 0.03 && ey.rel() < 0.03 && ee.rel() < 0.05;

    if (iters > 0) {
        const double tu = time_min_us(up, nullptr, &hb, xb, wb, iters), td = time_min_us(down, &yb, nullptr, hb, w2b, iters);
        printf("GLU  min %.1f us -> %.2f TOPS\n", tu, 2.0 * L * Din * Dout / tu / 1e6);
        printf("down min %.1f us -> %.2f TOPS\n", td, 2.0 * L * H * Dn / td / 1e6);
    }
    if (iters > 0 && getenv("CHAIN_PIPE") && L % acc16::ROUND_M == 0 && L > acc16::ROUND_M) {
        // the engine's MLP: per 512 rows an up and a down run, all queued at once; output must equal the whole runs'
        const uint32_t R = acc16::ROUND_M, C = L / R;
        std::vector<npu_app> ups, downs;
        for (uint32_t c = 0; c < C; c++) { ups.push_back(mm->create_app()); downs.push_back(mm->create_app()); }
        for (uint32_t c = 0; c < C; c++) {
            const size_t hoff = (size_t)c * acc16::hid_bytes(R, H);
            acc16::gen_dequant_mm_acc16(ups[c].seq(), R, Din, Dout, 0, hoff / 2, 5, (size_t)c * acc16::x_bytes(R, Din), 0, false, w16, g_share);
            acc16::gen_dequant_mm_acc16(downs[c].seq(), R, H, Dn, 0, (size_t)c * R * Dn, 0, hoff, 0, true, w16, g_share);
        }
        std::vector<bf16> ywhole(yb.data(), yb.data() + yb.size());
        yb.memset(bf16(-777.f)); yb.sync_to_device();
        std::vector<xrt::run> runs;
        for (uint32_t c = 0; c < C; c++) { runs.push_back(ups[c].create_run(hb, xb, wb)); runs.push_back(downs[c].create_run(yb, hb, w2b)); }
        std::vector<double> tp, tw;
        for (int i = 0; i < iters; i++) {
            auto a = clk::now();
            for (auto& r : runs) r.start();
            for (auto& r : runs) r.wait();
            auto b = clk::now();
            up(hb, xb, wb); down(yb, hb, w2b);
            auto d = clk::now();
            tp.push_back(std::chrono::duration<double, std::micro>(b - a).count());
            tw.push_back(std::chrono::duration<double, std::micro>(d - b).count());
        }
        for (auto& r : runs) r.start();
        for (auto& r : runs) r.wait();
        yb.sync_from_device();
        const bool same = memcmp(ywhole.data(), yb.data(), ywhole.size() * sizeof(bf16)) == 0;
        std::sort(tp.begin(), tp.end()); std::sort(tw.begin(), tw.end());
        printf("pipe %u x 512: med %.1f min %.1f us   whole up+down: med %.1f min %.1f us   y %s\n", C,
               tp[tp.size() / 2], tp.front(), tw[tw.size() / 2], tw.front(), same ? "identical" : "DIFFERS");
    }
    printf("%s\n", pass ? "PASSED" : "FAILED");
    return pass ? 0 : 1;
}

// act 6 (SHARE): projection + causal conv1d (4 taps, history rows -3..-1) + silu, l2 per 128 channels for the
// first l2r x 1024 channels; L rows, L % 512 in 1 .. 509 (x rows L .. L + 2 repeat rows L - 3 .. L - 1, so output
// rows L .. L + 2 must be the raw projection of rows L - 3 .. L - 1)
static int conv_test(const std::string& xclbin, uint32_t L, uint32_t Din, uint32_t Dout, uint32_t l2r, int iters) {
    if (L < 3 || L % 512 == 0 || L % 512 > 509) { printf("act 6 needs L %% 512 in 1 .. 509 and L >= 3\n"); return 1; }
    const uint32_t rows = (L + 511) / 512 * 512, valid = L - (rows - 512);
    printf("dequant_mm acc16 act 6 conv: L %u (rows %u, valid %u) Din %u Dout %u l2 rounds %u\n", L, rows, valid, Din, Dout, l2r);
    std::mt19937 rng(1);
    std::normal_distribution<float> wdist(0.f, 0.02f), xdist(0.f, 1.f), tdist(0.f, 0.4f);
    std::vector<bf16> w((size_t)Dout * Din), wd((size_t)Dout * Din), x((size_t)rows * Din);
    for (auto& v : w) v = bf16(wdist(rng));
    for (auto& v : x) v = bf16(xdist(rng));
    for (uint32_t k = 0; k < Din; k += 97) for (uint32_t l = 0; l < rows; l++) x[(size_t)l * Din + k] = bf16(20.f * xdist(rng));
    for (uint32_t l = L; l < L + 3; l++) memcpy(&x[(size_t)l * Din], &x[(size_t)(l - 3) * Din], Din * sizeof(bf16));
    std::vector<uint8_t> wq(q4_k_block::BYTES * (size_t)Dout / 32 * Din / 256);
    q4_k_quantize_pack(wq.data(), wd.data(), w.data(), Dout, Din);
    std::vector<bf16> tap((size_t)4 * Dout), hist((size_t)3 * Dout);
    for (auto& v : tap) v = bf16(tdist(rng));
    for (auto& v : hist) v = bf16(xdist(rng));

    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    npu_app_manager* mm = mgr.register_xclbin(xclbin);
    npu_app app = mm->create_app();
    acc16::gen_dequant_mm_conv(app.seq(), rows, valid, Din, Dout, l2r, 0, 0, 0);
    buffer<bf16> yb = app.create_bo_buffer<bf16>((size_t)rows * Dout);
    buffer<uint8_t> xb = app.create_bo_buffer<uint8_t>(acc16::x_bytes(rows, Din));
    buffer<uint8_t> wb = app.create_bo_buffer<uint8_t>(wq.size());
    buffer<uint8_t> tb = app.create_bo_buffer<uint8_t>(acc16::conv_tap_bytes(Dout));
    device_layout(wb.data(), wq.data(), Dout, Din);
    std::vector<uint8_t> xq(acc16::x_bytes(rows, Din));
    acc16::acc16_pack_x(xq.data(), x.data(), rows, Din);
    memcpy(xb.data(), xq.data(), xq.size());
    memset(tb.data(), 0, tb.size());
    for (uint32_t rn = 0; rn < Dout / 1024; rn++)
        for (uint32_t c = 0; c < 8; c++)
            for (uint32_t r = 0; r < 4; r++) {
                bf16* p = (bf16*)(tb.data() + acc16::conv_tap_offset(rn, c, r));
                const uint32_t ch0 = 1024 * rn + 128 * c + 64 * (r % 2);
                for (uint32_t t = 0; t < 8; t++)
                    for (uint32_t n = 0; n < 8; n++) {
                        const uint32_t ch = ch0 + 8 * t + n;
                        for (uint32_t j = 0; j < 4; j++) p[(t * 4 + j) * 8 + n] = bf16(0.5f * (float)tap[(size_t)j * Dout + ch]);
                        if (r < 2)
                            for (uint32_t h = 0; h < 3; h++) p[256 + (t * 3 + h) * 8 + n] = hist[(size_t)h * Dout + ch];
                    }
            }
    yb.memset(bf16(-777.f));
    wb.sync_to_device(); xb.sync_to_device(); yb.sync_to_device(); tb.sync_to_device();

    ert_cmd_state st = app(yb, xb, wb, tb);
    if (st != ERT_CMD_STATE_COMPLETED) { printf("run state %d: FAILED\n", (int)st); suspect("acc16 act 6 run did not complete"); return 1; }
    yb.sync_from_device();
    std::vector<bf16> y1(yb.data(), yb.data() + yb.size());

    std::vector<float> xf((size_t)(L + 3) * Din), p((size_t)(L + 3) * Dout), ref((size_t)L * Dout);
    for (uint32_t l = 0; l < L + 3; l++)
        for (uint32_t k = 0; k < Din; k++)
            xf[(size_t)l * Din + k] = acc16::unpack_value(xq.data() + ((size_t)(l / 8) * (Din / 8) + k / 8) * acc16::TILE_BYTES + (l % 8) * 9, k % 8);
#pragma omp parallel for
    for (uint32_t l = 0; l < L + 3; l++)
        for (uint32_t n = 0; n < Dout; n++) {
            float s = 0;
            const float* a = &xf[(size_t)l * Din];
            const bf16* b = &wd[(size_t)n * Din];
            for (uint32_t k = 0; k < Din; k++) s += a[k] * (float)b[k];
            p[(size_t)l * Dout + n] = (float)bf16(s);
        }
#pragma omp parallel for
    for (uint32_t l = 0; l < L; l++)
        for (uint32_t n = 0; n < Dout; n++) {
            float s = 0;
            for (int j = 0; j < 4; j++) {
                const int src = (int)l - 3 + j;
                const float v = src < 0 ? (float)hist[(size_t)(src + 3) * Dout + n] : p[(size_t)src * Dout + n];
                s += (float)tap[(size_t)j * Dout + n] * v;
            }
            ref[(size_t)l * Dout + n] = s / (1.0f + std::exp(-s));
        }
#pragma omp parallel for
    for (uint32_t l = 0; l < L; l++)
        for (uint32_t h = 0; h < l2r * 8; h++) {
            float* r = &ref[(size_t)l * Dout + 128 * h];
            double ss = 0;
            for (int i = 0; i < 128; i++) ss += (double)r[i] * r[i];
            const float sc = 1.0f / std::sqrt((float)ss + 1e-6f);
            for (int i = 0; i < 128; i++) r[i] *= sc;
        }
    err_stats e, eraw;
    size_t unwritten = 0;
    for (uint32_t l = 0; l < L; l++)
        for (uint32_t n = 0; n < Dout; n++) {
            const float y = (float)yb[(size_t)l * Dout + n];
            if (y == (float)bf16(-777.f)) unwritten++;
            e.add(y, ref[(size_t)l * Dout + n]);
        }
    for (uint32_t l = L; l < L + 3; l++)
        for (uint32_t n = 0; n < Dout; n++) eraw.add((float)yb[(size_t)l * Dout + n], p[(size_t)(l - 3) * Dout + n]);
    e.print("conv out");
    eraw.print("raw rows L..L+2 vs projection of L-3..L-1");
    // worst row block per 64 rows x 1024 channels (localises a broken core / round)
    {
        double worst = 0; uint32_t wl = 0, wn = 0;
        for (uint32_t l0 = 0; l0 < L; l0 += 64)
            for (uint32_t n0 = 0; n0 < Dout; n0 += 64) {
                double se = 0, sr = 0;
                for (uint32_t l = l0; l < std::min(L, l0 + 64); l++)
                    for (uint32_t n = n0; n < n0 + 64; n++) {
                        const float y = (float)yb[(size_t)l * Dout + n], r = ref[(size_t)l * Dout + n];
                        se += (double)(y - r) * (y - r); sr += (double)r * r;
                    }
                const double rel = std::sqrt(se / std::max(sr, 1e-30));
                if (rel > worst) { worst = rel; wl = l0; wn = n0; }
            }
        printf("worst 64x64 block: rows %u.. ch %u.. rel %.4f\n", wl, wn, worst);
    }
    if (unwritten) printf("unwritten outputs %zu\n", unwritten);
    for (int i = 0; i < 6; i++) {
        const size_t l = i == 0 ? 0 : i == 1 ? 256 : i == 2 ? 512 : i == 3 ? L - 1 : i == 4 ? 3 : 255, n = i * 1361 % Dout;
        if (l < L) printf("  y[%zu][%zu] npu %.4f ref %.4f\n", l, n, (float)yb[l * Dout + n], ref[l * Dout + n]);
    }
    bool pass = e.bad == 0 && unwritten == 0 && e.rel() < 0.03 && eraw.rel() < 0.03;

    std::vector<double> t;
    for (int i = 0; i < iters; i++) {
        auto a = clk::now();
        st = app(yb, xb, wb, tb);
        auto b = clk::now();
        if (st != ERT_CMD_STATE_COMPLETED) { printf("run state %d: FAILED\n", (int)st); suspect("acc16 act 6 timing run did not complete"); return 1; }
        t.push_back(std::chrono::duration<double, std::micro>(b - a).count());
    }
    if (!t.empty()) {
        yb.sync_from_device();
        const bool same = memcmp(y1.data(), yb.data(), (size_t)(L + 3) * Dout * sizeof(bf16)) == 0;
        if (!same) pass = false;
        std::sort(t.begin(), t.end());
        printf("time med %.1f us min %.1f us  -> %.2f TOPS (min); repeat output %s\n", t[t.size() / 2], t.front(),
               2.0 * rows * Din * Dout / t.front() / 1e6, same ? "identical" : "DIFFERS");
    }
    printf("%s\n", pass ? "PASSED" : "FAILED");
    return pass ? 0 : 1;
}

int main(int argc, char** argv) {
    const std::string xclbin = argc > 1 ? argv[1] : "build/xclbins/dequant_mm.xclbin";
    const uint32_t L = argc > 2 ? atoi(argv[2]) : 512;
    const uint32_t Din = argc > 3 ? atoi(argv[3]) : 2560;
    const uint32_t Dout = argc > 4 ? atoi(argv[4]) : 1024;
    const int act = argc > 5 ? atoi(argv[5]) : 0;
    const int iters = argc > 6 ? atoi(argv[6]) : 10;
    g_share = xclbin.find("SHARE") != std::string::npos;
    if (g_share) printf("SHARE build\n");
    g_glu_act = xclbin.find("GEGLU") != std::string::npos ? 2 : 1;
    if (getenv("ACC16_NO_GROUP")) acc16::group_rounds = false;   // A/B: one BD set per round
    if (act == 5) return chain_test(xclbin, L, Din, Dout, argc > 8 ? atoi(argv[8]) : 2560, iters, argc > 9 && atoi(argv[9]) == 2);
    if (act == 6) return conv_test(xclbin, L, Din, Dout, argc > 7 ? atoi(argv[7]) : 4, iters);
    const int wmode = argc > 7 ? atoi(argv[7]) : 0;
    const bool w16 = wmode != 0, xbf16 = wmode == 1;   // xbf16: the VISION build's bf16 x
    printf("dequant_mm acc16%s: L %u Din %u Dout %u act %d\n", wmode == 1 ? " w16" : wmode == 2 ? " text_w16" : "", L, Din, Dout, act);

    std::mt19937 rng(1);
    std::normal_distribution<float> wdist(0.f, 0.02f), xdist(0.f, 1.f);
    std::vector<bf16> w((size_t)Dout * Din), wd((size_t)Dout * Din), x((size_t)L * Din);
    for (auto& v : w) v = bf16(wdist(rng));
    for (auto& v : x) v = bf16(xdist(rng));
    // a few large activation channels, as in real prompts
    for (uint32_t k = 0; k < Din; k += 97) for (uint32_t l = 0; l < L; l++) x[(size_t)l * Din + k] = bf16(20.f * xdist(rng));
    std::vector<uint8_t> wq;
    std::vector<bf16> bias(Dout);
    for (auto& v : bias) v = bf16(0.5f * xdist(rng));
    // reference weights for TEXT_W16 GLU (rows reordered on the device): the plain packing's values
    std::vector<uint8_t> wref;
    if (wmode == 2 && act == 3) {
        wq.resize(acc16::w16_bytes(Din, Dout));
        acc16::acc16_pack_w16_glu(wq.data(), w.data(), Din, Dout);
        wref.resize(wq.size());
        acc16::acc16_pack_w16(wref.data(), w.data(), (const bf16*)nullptr, Din, Dout);
        for (auto& v : bias) v = bf16(0.0f);
    } else if (w16) {
        wq.resize(acc16::w16_bytes(Din, Dout));
        acc16::acc16_pack_w16(wq.data(), w.data(), bias.data(), Din, Dout);
    } else {
        wq.resize(q4_k_block::BYTES * (size_t)Dout / 32 * Din / 256);
        q4_k_quantize_pack(wq.data(), wd.data(), w.data(), Dout, Din);
    }

    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    npu_app_manager* mm = mgr.register_xclbin(xclbin);
    npu_app app = mm->create_app();
    if (xbf16) acc16::gen_mm_acc16_w16(app.seq(), L, Din, Dout, 0, 0, act);
    else acc16::gen_dequant_mm_acc16(app.seq(), L, Din, Dout, 0, 0, act, 0, 0, false, w16, g_share);
    buffer<bf16> yb = app.create_bo_buffer<bf16>((size_t)L * Dout);
    buffer<uint8_t> xb = app.create_bo_buffer<uint8_t>(xbf16 ? (size_t)L * Din * 2 : acc16::x_bytes(L, Din));
    buffer<uint8_t> wb = app.create_bo_buffer<uint8_t>(wq.size());
    if (w16) memcpy(wb.data(), wq.data(), wq.size());
    else device_layout(wb.data(), wq.data(), Dout, Din);
    // the bfp16 x the cores multiply (w16: what their conversion of the bf16 x should give)
    std::vector<uint8_t> xq(acc16::x_bytes(L, Din));
    acc16::acc16_pack_x(xq.data(), x.data(), L, Din);
    if (xbf16) memcpy(xb.data(), x.data(), (size_t)L * Din * 2);
    else memcpy(xb.data(), xq.data(), xq.size());
    yb.memset(bf16(-777.f));
    wb.sync_to_device(); xb.sync_to_device(); yb.sync_to_device();

    ert_cmd_state st = app(yb, xb, wb);
    if (st != ERT_CMD_STATE_COMPLETED) { printf("run state %d: FAILED\n", (int)st); suspect("acc16 run.exe did not complete"); return 1; }
    yb.sync_from_device();
    if (const char* f = getenv("ACC16_DUMP")) {
        FILE* fp = fopen(f, "wb");
        if (fp) { fwrite(yb.data(), 2, (size_t)L * Dout, fp); fclose(fp); }
    }

    // reference on the decoded bfp16 x
    std::vector<float> xf((size_t)L * Din), wf((size_t)Dout * Din);
    for (uint32_t l = 0; l < L; l++)
        for (uint32_t k = 0; k < Din; k++) {
            const uint8_t* blk = xq.data() + ((size_t)(l / 8) * (Din / 8) + k / 8) * acc16::TILE_BYTES + (l % 8) * 9;
            xf[(size_t)l * Din + k] = acc16::unpack_value(blk, k % 8);
        }
    if (w16) {
        const uint8_t* wv = wref.empty() ? wq.data() : wref.data();
#pragma omp parallel for
        for (uint32_t n = 0; n < Dout; n++)
            for (uint32_t k = 0; k < Din; k++) wf[(size_t)n * Din + k] = acc16::w16_value(wv, Din, n, k);
    } else {
        for (size_t i = 0; i < wf.size(); i++) wf[i] = (float)wd[i];
    }
    // act 3: Dout / 2 hidden channels, channel n of slab s = up row 1024 s + n % 512, gate row + 512, in column
    // glu_col(n)
    const uint32_t Nc = act == 3 ? Dout / 2 : Dout;
    auto col = [&](uint32_t n) { return act == 3 ? (g_share ? acc16::glu_col_share(n) : acc16::glu_col(n)) : n; };
    auto dotw = [&](size_t l, size_t row) {
        const float* a = &xf[l * Din];
        const float* b = &wf[row * Din];
        float s = 0;
        for (uint32_t k = 0; k < Din; k++) s += a[k] * b[k];
        return s;
    };
    auto ref = [&](size_t l, uint32_t n) {
        if (w16 && act != 3) return act_ref(dotw(l, n) + (float)bias[n], act);
        if (act != 3) return act_ref(dotw(l, n), act);
        const uint32_t up = 1024 * (n / 512) + n % 512;
        return act_ref(dotw(l, up + 512), g_glu_act) * dotw(l, up);
    };
    double se = 0, sr = 0, dot = 0, sy = 0; float max_err = 0, max_ref = 0; size_t bad = 0, first_bad = SIZE_MAX;
#pragma omp parallel for reduction(+ : se, sr, dot, sy, bad) reduction(max : max_err, max_ref)
    for (uint32_t l = 0; l < L; l++)
        for (uint32_t n = 0; n < Nc; n++) {
            const float r = ref(l, n), y = (float)yb[(size_t)l * Dout + col(n)];
            if (!std::isfinite(y)) { bad++; continue; }
            se += (double)(y - r) * (y - r); sr += (double)r * r; dot += (double)y * r; sy += (double)y * y;
            max_err = std::max(max_err, std::fabs(y - r)); max_ref = std::max(max_ref, std::fabs(r));
        }
    for (size_t i = 0; i < (size_t)L * Dout && first_bad == SIZE_MAX; i++)
        if ((float)yb[i] == (float)bf16(-777.f)) first_bad = i;
    const double rel = std::sqrt(se / sr), cos = dot / std::sqrt(sr * sy);
    printf("rel_l2 %.5f  cos %.7f  max_err %.4f (max |ref| %.3f)  nonfinite %zu\n", rel, cos, max_err, max_ref, bad);
    if (first_bad != SIZE_MAX) printf("unwritten output at row %zu col %zu\n", first_bad / Dout, first_bad % Dout);
    for (int i = 0; i < 4; i++) {
        const size_t l = i * (L / 4) + 3, n = i * (Nc / 4) + 5;
        printf("  y[%zu][%zu] npu %.4f ref %.4f\n", l, n, (float)yb[l * Dout + col(n)], ref(l, n));
    }
    const bool pass = bad == 0 && first_bad == SIZE_MAX && rel < 0.03;

    // ACC16_DIAG (act 0 / 1 / 2): map of the 8 x 8 output tiles, '.' right, 'u' unwritten, 'r' / 'c' equal to the
    // reference tile of another row / column group (first examples printed), 'x' neither
    if (getenv("ACC16_DIAG") && act != 3 && !w16) {
        const uint32_t G = L / 8, T = Dout / 8;
        std::vector<float> R((size_t)L * Dout);
#pragma omp parallel for
        for (uint32_t l = 0; l < L; l++) for (uint32_t n = 0; n < Dout; n++) R[(size_t)l * Dout + n] = ref(l, n);
        if (const char* f = getenv("ACC16_REF_DUMP")) {   // float32 reference, L x Dout
            FILE* fp = fopen(f, "wb");
            if (fp) { fwrite(R.data(), 4, R.size(), fp); fclose(fp); }
        }
        auto tile_err = [&](uint32_t g, uint32_t t, uint32_t rg, uint32_t rt) {
            double e = 0, s = 0;
            for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) {
                const float y = (float)yb[(size_t)(8 * g + i) * Dout + 8 * t + j], r = R[(size_t)(8 * rg + i) * Dout + 8 * rt + j];
                e += (y - r) * (y - r); s += r * r;
            }
            return std::sqrt(e / s);
        };
        std::vector<char> map((size_t)G * T);
        std::vector<std::string> notes((size_t)G * T);
#pragma omp parallel for
        for (uint32_t g = 0; g < G; g++)
            for (uint32_t t = 0; t < T; t++) {
                char c = 'x';
                if ((float)yb[(size_t)(8 * g) * Dout + 8 * t] == (float)bf16(-777.f)) c = 'u';
                else if (tile_err(g, t, g, t) < 0.05) c = '.';
                else {
                    for (uint32_t rg = 0; rg < G && c == 'x'; rg++)
                        if (rg != g && tile_err(g, t, rg, t) < 0.05) { c = 'r'; notes[(size_t)g * T + t] = "g" + std::to_string(rg); }
                    for (uint32_t rt = 0; rt < T && c == 'x'; rt++)
                        if (rt != t && tile_err(g, t, g, rt) < 0.05) { c = 'c'; notes[(size_t)g * T + t] = "t" + std::to_string(rt); }
                }
                map[(size_t)g * T + t] = c;
            }
        printf("tile map: rows = m8 groups 0..%u, columns = n8 tiles 0..%u\n", G - 1, T - 1);
        for (uint32_t g = 0; g < G; g++) {
            printf("%3u ", g);
            for (uint32_t t = 0; t < T; t++) putchar(map[(size_t)g * T + t]);
            putchar('\n');
        }
        int shown = 0;
        for (size_t i = 0; i < map.size() && shown < 40; i++)
            if (map[i] == 'r' || map[i] == 'c') { printf("  (g%zu,t%zu)=%s", i / T, i % T, notes[i].c_str()); if (++shown % 8 == 0) putchar('\n'); }
        putchar('\n');
    }

    std::vector<double> t;
    for (int i = 0; i < iters; i++) {
        auto a = clk::now();
        st = app(yb, xb, wb);
        auto b = clk::now();
        if (st != ERT_CMD_STATE_COMPLETED) { printf("run state %d: FAILED\n", (int)st); suspect("acc16 run.exe timing run did not complete"); return 1; }
        t.push_back(std::chrono::duration<double, std::micro>(b - a).count());
    }
    if (!t.empty()) {
        std::sort(t.begin(), t.end());
        const double ops = 2.0 * L * Din * Dout;
        printf("time med %.1f us min %.1f us  -> %.2f TOPS (min)\n", t[t.size() / 2], t.front(), ops / t.front() / 1e6);
    }
    printf("%s\n", pass ? "PASSED" : "FAILED");
    return pass ? 0 : 1;
}
