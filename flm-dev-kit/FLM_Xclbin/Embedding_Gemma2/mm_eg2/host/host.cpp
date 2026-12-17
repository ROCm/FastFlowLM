// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// dequant_mm.xclbin (TEXT_W16_GEGLU) against a CPU reference on random bf16 weights and activations, then timing.
//   run.exe [xclbin=build/TEXT_W16_GEGLU/xclbins/dequant_mm.xclbin] [L=512] [Din=2560] [Dout=1024] [act=0] [iters=10]
// act 0 none, 1 silu, 2 tanh GELU, 4 x sigmoid(1.702 x) (with a bias); 3 GLU (Dout weight rows in slabs
// [up 512 | gate 512] -> Dout / 2 channels, tanh GELU gate)
// act 5: chain_test, a GLU mm into bfp16 x hid and a down mm to [Dn=2560] (argument 8) reading it
// act 6: y as bfp16 x; act 7: as act 6, of clamp(silu(clamp(y, B7[0], B7[1])), B7[2], B7[3])
// The reference multiplies the bfp16-rounded x (exactly what the cores see) by the bfp16 weights in fp32, so the
// reported error is the kernel's own: the bf16 partial sums between 256 k slices.
#include <bits/stdc++.h>
#include <stdfloat>
#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/utils.hpp"
#include "seq_gen.hpp"

using clk = std::chrono::steady_clock;
static constexpr int GLU_ACT = 2;   // the GLU gate activation of act_ref: tanh GELU
static constexpr float B7[4] = {-2.0f, 2.5f, -0.25f, 1.5f};   // act 7's bounds: both clamps cut real values

static float act_ref(float v, int act) {
    if (act == 1) return v / (1.0f + std::exp(-v));
    if (act == 2) return 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
    if (act == 4) return v / (1.0f + std::exp(-1.702f * v));
    if (act == 7) {
        v = std::min(std::max(v, B7[0]), B7[1]);
        return std::min(std::max(v / (1.0f + std::exp(-v)), B7[2]), B7[3]);
    }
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

// act 5 chain: x (L x Din) -> GLU mm (Dout weight rows, act 5) -> hid (Dout / 2 channels, bfp16 x) -> down mm
// (Dout / 2 -> Dn) reading hid as x. hid is checked against the fp32 GLU, y against the down mm of the decoded
// NPU hid (the down kernel's own error) and of the fp32 GLU (end to end).
static int chain_test(const std::string& xclbin, uint32_t L, uint32_t Din, uint32_t Dout, uint32_t Dn, int iters) {
    const uint32_t H = Dout / 2;
    printf("dequant_mm acc16 act 5 chain: L %u Din %u -> GLU %u -> hid %u -> %u\n", L, Din, Dout, H, Dn);
    std::mt19937 rng(1);
    std::normal_distribution<float> wdist(0.f, 0.02f), xdist(0.f, 1.f);
    std::vector<bf16> w((size_t)Dout * Din), wd((size_t)Dout * Din), w2((size_t)Dn * H), w2d((size_t)Dn * H), x((size_t)L * Din);
    for (auto& v : w) v = bf16(wdist(rng));
    for (auto& v : w2) v = bf16(wdist(rng));
    for (auto& v : x) v = bf16(xdist(rng));
    for (uint32_t k = 0; k < Din; k += 97) for (uint32_t l = 0; l < L; l++) x[(size_t)l * Din + k] = bf16(20.f * xdist(rng));
    // the reference weights are the bfp16 values the cores multiply
    std::vector<uint8_t> wq(acc16::w16_bytes(Din, Dout)), w2q(acc16::w16_bytes(H, Dn));
    acc16::acc16_pack_w16_glu(wq.data(), w.data(), Din, Dout);
    acc16::acc16_pack_w16(w2q.data(), w2.data(), (const bf16*)nullptr, H, Dn);
    {
        std::vector<uint8_t> wp(acc16::w16_bytes(Din, Dout));
        acc16::acc16_pack_w16(wp.data(), w.data(), (const bf16*)nullptr, Din, Dout);
#pragma omp parallel for
        for (uint32_t n = 0; n < Dout; n++)
            for (uint32_t k = 0; k < Din; k++) wd[(size_t)n * Din + k] = bf16(acc16::w16_value(wp.data(), Din, n, k));
#pragma omp parallel for
        for (uint32_t n = 0; n < Dn; n++)
            for (uint32_t k = 0; k < H; k++) w2d[(size_t)n * H + k] = bf16(acc16::w16_value(w2q.data(), H, n, k));
    }

    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    npu_app_manager* mm = mgr.register_xclbin(xclbin);
    npu_app up = mm->create_app(), down = mm->create_app();
    acc16::gen_mm(up.seq(), L, Din, Dout, 0, 0, 5);
    acc16::gen_mm(down.seq(), L, H, Dn, 0, 0, 0);
    buffer<uint8_t> hb = up.create_bo_buffer<uint8_t>(acc16::x_bytes(L, H));
    buffer<uint8_t> xb = up.create_bo_buffer<uint8_t>(acc16::x_bytes(L, Din));
    buffer<uint8_t> wb = up.create_bo_buffer<uint8_t>(wq.size());
    buffer<uint8_t> w2b = down.create_bo_buffer<uint8_t>(w2q.size());
    buffer<bf16> yb = down.create_bo_buffer<bf16>((size_t)L * Dn);
    memcpy(wb.data(), wq.data(), wq.size());
    memcpy(w2b.data(), w2q.data(), w2q.size());
    std::vector<uint8_t> xq(acc16::x_bytes(L, Din));
    acc16::acc16_pack_x(xq.data(), x.data(), L, Din);
    memcpy(xb.data(), xq.data(), xq.size());
    memset(hb.data(), 0xA5, hb.size());
    yb.memset(bf16(-777.f));
    wb.sync_to_device(); w2b.sync_to_device(); xb.sync_to_device(); hb.sync_to_device(); yb.sync_to_device();

    ert_cmd_state st = up(hb, xb, wb);
    if (st != ERT_CMD_STATE_COMPLETED) { printf("GLU run state %d: FAILED\n", (int)st); suspect("acc16 act 5 run did not complete"); return 1; }
    st = down(yb, hb, w2b);
    if (st != ERT_CMD_STATE_COMPLETED) { printf("down run state %d: FAILED\n", (int)st); suspect("acc16 down run did not complete"); return 1; }
    hb.sync_from_device(); yb.sync_from_device();

    std::vector<float> xf((size_t)L * Din), hn((size_t)L * H), hr((size_t)L * H);
    for (uint32_t l = 0; l < L; l++)
        for (uint32_t k = 0; k < Din; k++)
            xf[(size_t)l * Din + k] = acc16::x_value(xq.data(), Din, l, k);
    auto dot = [](const float* a, const bf16* b, uint32_t n) { float s = 0; for (uint32_t k = 0; k < n; k++) s += a[k] * (float)b[k]; return s; };
    err_stats eh, ey, ee;
#pragma omp parallel for
    for (uint32_t l = 0; l < L; l++)
        for (uint32_t n = 0; n < H; n++) {
            const uint32_t upr = 1024 * (n / 512) + n % 512;
            const float u = dot(&xf[(size_t)l * Din], &wd[(size_t)upr * Din], Din), g = dot(&xf[(size_t)l * Din], &wd[(size_t)(upr + 512) * Din], Din);
            hr[(size_t)l * H + n] = act_ref(g, GLU_ACT) * u;
            hn[(size_t)l * H + n] = acc16::x_value(hb.data(), H, l, n);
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
            const size_t hoff = (size_t)c * acc16::x_bytes(R, H);
            acc16::gen_mm(ups[c].seq(), R, Din, Dout, 0, hoff / 2, 5, (size_t)c * acc16::x_bytes(R, Din));
            acc16::gen_mm(downs[c].seq(), R, H, Dn, 0, (size_t)c * R * Dn, 0, hoff);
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
    bool fused_same = true;
    if (getenv("CHAIN_FUSE")) {
        // the GLU and the down projection in one sequence (mm_next between): y must equal the two runs'
        npu_app f = mm->create_app();
        uint32_t round = 0;
        acc16::mm_begin(f.seq(), Din, 5);
        acc16::mm_body(f.seq(), round, L, Din, Dout, 0, 0, 5, 0, 0, 0, {3, 1, 2});
        acc16::mm_next(f.seq(), round, H, 0);
        acc16::mm_body(f.seq(), round, L, H, Dn, 0, 0, 0, 0, 0, 0, {0, 3, 4});
        acc16::mm_end(f.seq());
        std::vector<bf16> ywhole(yb.data(), yb.data() + yb.size());
        yb.memset(bf16(-777.f)); yb.sync_to_device();
        memset(hb.data(), 0xA5, hb.size()); hb.sync_to_device();
        st = f(yb, xb, wb, hb, w2b);
        if (st != ERT_CMD_STATE_COMPLETED) { printf("fused run state %d: FAILED\n", (int)st); suspect("acc16 fused GLU+down did not complete"); return 1; }
        yb.sync_from_device();
        fused_same = memcmp(ywhole.data(), yb.data(), ywhole.size() * sizeof(bf16)) == 0;
        std::vector<double> tf, ts;
        for (int i = 0; i < std::max(iters, 1); i++) {
            auto a = clk::now();
            f(yb, xb, wb, hb, w2b);
            auto b = clk::now();
            up(hb, xb, wb); down(yb, hb, w2b);
            auto c = clk::now();
            tf.push_back(std::chrono::duration<double, std::micro>(b - a).count());
            ts.push_back(std::chrono::duration<double, std::micro>(c - b).count());
        }
        std::sort(tf.begin(), tf.end()); std::sort(ts.begin(), ts.end());
        printf("fused GLU+down: min %.1f us   two runs: min %.1f us   y %s\n", tf.front(), ts.front(),
               fused_same ? "identical" : "DIFFERS");
    }
    printf("%s\n", pass && fused_same ? "PASSED" : "FAILED");
    return pass && fused_same ? 0 : 1;
}

int main(int argc, char** argv) {
    const std::string xclbin = argc > 1 ? argv[1] : "build/xclbins/dequant_mm.xclbin";
    const uint32_t L = argc > 2 ? atoi(argv[2]) : 512;
    const uint32_t Din = argc > 3 ? atoi(argv[3]) : 2560;
    const uint32_t Dout = argc > 4 ? atoi(argv[4]) : 1024;
    const int act = argc > 5 ? atoi(argv[5]) : 0;
    const int iters = argc > 6 ? atoi(argv[6]) : 10;
    if (getenv("ACC16_NO_GROUP")) acc16::group_rounds = false;   // A/B: one BD set per round
    if (act == 5) return chain_test(xclbin, L, Din, Dout, argc > 8 ? atoi(argv[8]) : 2560, iters);
    printf("dequant_mm acc16: L %u Din %u Dout %u act %d\n", L, Din, Dout, act);

    std::mt19937 rng(1);
    std::normal_distribution<float> wdist(0.f, 0.02f), xdist(0.f, 1.f);
    std::vector<bf16> w((size_t)Dout * Din), x((size_t)L * Din);
    for (auto& v : w) v = bf16(wdist(rng));
    for (auto& v : x) v = bf16(xdist(rng));
    // a few large activation channels, as in real prompts
    for (uint32_t k = 0; k < Din; k += 97) for (uint32_t l = 0; l < L; l++) x[(size_t)l * Din + k] = bf16(20.f * xdist(rng));
    std::vector<uint8_t> wq;
    std::vector<bf16> bias(Dout);
    for (auto& v : bias) v = bf16(0.5f * xdist(rng));
    // reference weights for GLU (rows reordered on the device): the plain packing's values
    std::vector<uint8_t> wref;
    if (act == 3) {
        wq.resize(acc16::w16_bytes(Din, Dout));
        acc16::acc16_pack_w16_glu(wq.data(), w.data(), Din, Dout);
        wref.resize(wq.size());
        acc16::acc16_pack_w16(wref.data(), w.data(), (const bf16*)nullptr, Din, Dout);
        for (auto& v : bias) v = bf16(0.0f);
    } else {
        wq.resize(acc16::w16_bytes(Din, Dout));
        acc16::acc16_pack_w16(wq.data(), w.data(), bias.data(), Din, Dout);
    }

    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    npu_app_manager* mm = mgr.register_xclbin(xclbin);
    npu_app app = mm->create_app();
    acc16::gen_mm(app.seq(), L, Din, Dout, 0, 0, act, 0, 0, act == 7 ? B7 : nullptr);
    buffer<bf16> yb = app.create_bo_buffer<bf16>((size_t)L * Dout);
    buffer<uint8_t> xb = app.create_bo_buffer<uint8_t>(acc16::x_bytes(L, Din));
    buffer<uint8_t> wb = app.create_bo_buffer<uint8_t>(wq.size());
    memcpy(wb.data(), wq.data(), wq.size());
    // the bfp16 x the cores multiply
    std::vector<uint8_t> xq(acc16::x_bytes(L, Din));
    acc16::acc16_pack_x(xq.data(), x.data(), L, Din);
    memcpy(xb.data(), xq.data(), xq.size());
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
        for (uint32_t k = 0; k < Din; k++) xf[(size_t)l * Din + k] = acc16::x_value(xq.data(), Din, l, k);
    {
        const uint8_t* wv = wref.empty() ? wq.data() : wref.data();
#pragma omp parallel for
        for (uint32_t n = 0; n < Dout; n++)
            for (uint32_t k = 0; k < Din; k++) wf[(size_t)n * Din + k] = acc16::w16_value(wv, Din, n, k);
    }
    // act 3: Dout / 2 hidden channels, channel n of slab s = up row 1024 s + n % 512, gate row + 512, in column
    // glu_col(n)
    const uint32_t Nc = act == 3 ? Dout / 2 : Dout;
    auto col = [&](uint32_t n) { return act == 3 ? acc16::glu_col(n) : n; };
    auto dotw = [&](size_t l, size_t row) {
        const float* a = &xf[l * Din];
        const float* b = &wf[row * Din];
        float s = 0;
        for (uint32_t k = 0; k < Din; k++) s += a[k] * b[k];
        return s;
    };
    auto ref = [&](size_t l, uint32_t n) {
        if (act != 3) return act_ref(dotw(l, n) + (float)bias[n], act);
        const uint32_t up = 1024 * (n / 512) + n % 512;
        return act_ref(dotw(l, up + 512), GLU_ACT) * dotw(l, up);
    };
    // acts 6 / 7: y is the bfp16 x of Dout channels (x_bytes(L, Dout) at the start of yb)
    auto yv = [&](size_t l, uint32_t n) {
        return act >= 6 ? acc16::x_value((const uint8_t*)yb.data(), Dout, l, n) : (float)yb[l * Dout + col(n)];
    };
    double se = 0, sr = 0, dot = 0, sy = 0; float max_err = 0, max_ref = 0; size_t bad = 0, first_bad = SIZE_MAX;
#pragma omp parallel for reduction(+ : se, sr, dot, sy, bad) reduction(max : max_err, max_ref)
    for (uint32_t l = 0; l < L; l++)
        for (uint32_t n = 0; n < Nc; n++) {
            const float r = ref(l, n), y = yv(l, n);
            if (!std::isfinite(y)) { bad++; continue; }
            se += (double)(y - r) * (y - r); sr += (double)r * r; dot += (double)y * r; sy += (double)y * y;
            max_err = std::max(max_err, std::fabs(y - r)); max_ref = std::max(max_ref, std::fabs(r));
        }
    if (act >= 6) {   // a block exponent byte still of the -777 fill (0x42 / 0xC4: far below / above any real y)
        const uint8_t* yq = (const uint8_t*)yb.data();
        for (size_t i = 0; i < acc16::x_bytes(L, Dout) && first_bad == SIZE_MAX; i += 9)
            if (yq[i] == 0x42 || yq[i] == 0xC4) {
                const size_t t = i / acc16::TILE_BYTES;   // [L / 8][Dout / 8] tiles
                first_bad = (t / (Dout / 8) * 8 + i % acc16::TILE_BYTES / 9) * Dout + t % (Dout / 8) * 8;
            }
    } else {
        for (size_t i = 0; i < (size_t)L * Dout && first_bad == SIZE_MAX; i++)
            if ((float)yb[i] == (float)bf16(-777.f)) first_bad = i;
    }
    const double rel = std::sqrt(se / sr), cos = dot / std::sqrt(sr * sy);
    printf("rel_l2 %.5f  cos %.7f  max_err %.4f (max |ref| %.3f)  nonfinite %zu\n", rel, cos, max_err, max_ref, bad);
    if (first_bad != SIZE_MAX) printf("unwritten output at row %zu col %zu\n", first_bad / Dout, first_bad % Dout);
    for (int i = 0; i < 4; i++) {
        const size_t l = i * (L / 4) + 3, n = i * (Nc / 4) + 5;
        printf("  y[%zu][%zu] npu %.4f ref %.4f\n", l, n, yv(l, n), ref(l, n));
    }
    const bool pass = bad == 0 && first_bad == SIZE_MAX && rel < 0.03;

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
