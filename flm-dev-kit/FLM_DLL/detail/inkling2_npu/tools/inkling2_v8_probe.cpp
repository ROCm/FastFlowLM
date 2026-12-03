// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_v8_probe.cpp
/// \brief the NPU batched verifier (inkling2_verify8) step by step against the host model's decode trace, row by row
/// \note usage: i2v8probe model.q4nx prompt.ids mm_rtm2_glu.xclbin decode.xclbin verify.xclbin first_app last_app stages
///       The host runs the prompt, then 8 greedy tokens one at a time with its trace on (the rows of a verify batch fed
///       the host's own tokens); the NPU takes the host state from before row 0 and runs applications first..last
///       (steps `stages`, a bit mask of inkling2_verify8::ST_*; every step one run) for the 8 rows. Each output is
///       compared with the host's row (rel rms; worst over rows).
///       Env: V8_FAST (no full sync per step), V8_CHAIN, V8_ROWS / V8_SEL (per-row detail), V8_STAGE_MS (run times),
///       V8_LMH_ITERS (lm_head8 window repeats), V8_COMMIT3 (commit 3 rows, then check the block rotated by 3)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "../inkling2_fused.hpp"
#include "../inkling2_host.hpp"
#include "../inkling2_lmh8.hpp"
#include "../inkling2_prefill.hpp"
#include "../inkling2_verify8.hpp"
#include "npu_utils/npu_utils.hpp"

using namespace inkling2_host;

namespace {
std::map<std::pair<int, std::string>, std::vector<float>> trace[8];
int cur_row = 0;
float bf(u16 v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
const std::vector<float>* ref(int t, int slot, const char* tag) {
    auto it = trace[t].find({slot, tag});
    return it == trace[t].end() ? nullptr : &it->second;
}
}   // namespace

int main(int argc, char** argv) {
    if (argc < 9) {
        fprintf(stderr, "usage: %s model.q4nx prompt.ids mm_rtm2_glu.xclbin decode.xclbin verify.xclbin first_app last_app stages\n", argv[0]);
        return 2;
    }
    const int a0 = atoi(argv[6]), a1 = atoi(argv[7]), stages = atoi(argv[8]) & 63;
    const bool dz = atoi(argv[8]) & 64;
    std::vector<int> ids;
    {
        std::ifstream f(argv[2]);
        for (int t; f >> t;) ids.push_back(t);
    }
    model m;
    m.load(argv[1]);
    const int ctx = getenv("INKLING2_PROBE_CTX") ? atoi(getenv("INKLING2_PROBE_CTX")) : 2048;
    m.set_max_length(ctx);
    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    inkling2_prefill pf(&mgr, argv[3]);
    pf.load(m.w_mut());
    std::vector<float> logits(VOCAB_PAD);
    m.run(ids.data(), (int)ids.size(), logits.data());
    int tok = (int)(std::max_element(logits.begin(), logits.begin() + VOCAB) - logits.begin());
    printf("prompt %zu tokens, first %d\n", ids.size(), tok);
    std::vector<inkling2_fused::layer_src> src;
    for (int il = 0; il < NL; il++) {
        const auto d = pf.device_layer(il);
        src.push_back({d.w, d.o, d.gate_up, d.down});
    }
    inkling2_fused F(&mgr, argv[4], m.w(), src, ctx);
    F.load_state(m);
    int row_ids[8];
    decode_trace = [](int slot, const char* tag, const float* x, int n) { trace[cur_row][{slot, tag}].assign(x, x + n); };
    std::vector<std::vector<float>> hl(8);
    for (int t = 0; t < 8; t++) {
        cur_row = t;
        row_ids[t] = tok;
        m.run(&tok, 1, logits.data());
        hl[t].assign(logits.begin(), logits.begin() + VOCAB);
        tok = (int)(std::max_element(logits.begin(), logits.begin() + VOCAB) - logits.begin());
    }
    decode_trace = nullptr;
    inkling2_verify8 V(&mgr, argv[5], F);
    V.sync_full = !getenv("V8_FAST");
    if (const char* hs = getenv("INKLING2_V8_HOST")) {   // c,r: the host expert share
        int c, r;
        if (std::sscanf(hs, "%d,%d", &c, &r) == 2) V.set_host_share(c, r);
        printf("host share c %d r %d\n", V.host_c, V.host_r);
    }
    V.begin(row_ids);
    printf("rows:");
    for (int t = 0; t < 8; t++) printf(" %d", row_ids[t]);
    printf("\n");

    const int order[6] = {inkling2_verify8::ST_A, inkling2_verify8::ST_PROJ, inkling2_verify8::ST_ATTN, inkling2_verify8::ST_OPROJ,
                          inkling2_verify8::ST_F, inkling2_verify8::ST_MOE};
    const char* name[6] = {"A", "proj", "attn", "oproj", "F", "moe"};
    bool ok = true;
    struct grab_t { std::vector<float> a[8], f[8], pk[8], oy[8], xf[8]; };
    std::vector<grab_t> g1(inkling2_fused::NAPP);
    auto grab = [&](int j, grab_t& g) {
        const uint8_t* io = V.io_data();
        for (int t = 0; t < 8; t++) {
            if (j > 0) g.a[t].assign((const float*)(io + V.a_cur(j, t)), (const float*)(io + V.a_cur(j, t)) + D);
            g.f[t].assign((const float*)(io + V.f_cur(j, t)), (const float*)(io + V.f_cur(j, t)) + D);
            g.pk[t].assign((const float*)(io + V.PYV + (size_t)t * V.PYS), (const float*)(io + V.PYV + (size_t)t * V.PYS) + 2048);
            g.oy[t].assign((const float*)(io + V.OYV + (size_t)t * V.OYS), (const float*)(io + V.OYV + (size_t)t * V.OYS) + 2 * D);
            g.xf[t].assign((const float*)(io + V.R8H + 128 + (size_t)t * 0), (const float*)(io + V.R8H + 128) + 1);
        }
    };
    for (int j = a0; j <= a1; j++) {
        const auto I = inkling2_fused::info(j);
        printf("app %2d (layer %2d slot %2d %s%s):", j, I.il, I.slot, I.glob ? "global" : "swa", I.starts ? ", starts" : "");
        const auto t0 = std::chrono::steady_clock::now();
        const double moe0 = V.t_by[32];
        double st0[6];
        for (int k = 0; k < 6; k++) st0[k] = V.t_by[order[k]];
        if (getenv("V8_CHAIN")) {
            if (!V.run_app(j, stages)) { printf(" RUN FAILED\n"); return 3; }
        } else
        for (int k = 0; k < 6; k++)
            if ((stages & order[k]) && !V.run_app(j, order[k])) { printf(" %s RUN FAILED\n", name[k]); return 3; }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const uint8_t* io = V.io_data();
        auto Fp = [&](size_t at) { return (const float*)(io + at); };
        // worst over rows of the rel rms
        auto report = [&](const char* what, const char* tag, int n, auto got, double lim) {
            double worst = 0;
            int nr = 0;
            for (int t = 0; t < 8; t++) {
                const auto* r = ref(t, I.slot, tag);
                if (!r) continue;
                double e = 0, s = 0;
                for (int i = 0; i < std::min(n, (int)r->size()); i++) { const double d = (double)got(t, i) - (*r)[i]; e += d * d; s += (double)(*r)[i] * (*r)[i]; }
                worst = std::max(worst, std::sqrt(e / std::max(s, 1e-30)));
                if (getenv("V8_ROWS")) printf("[%d:%.1e]", t, std::sqrt(e / std::max(s, 1e-30)));
                nr++;
            }
            if (!nr) { printf(" %s:no-ref", what); return; }
            printf(" %s %.2e%s", what, worst, worst < lim ? "" : "!");
            ok &= worst < lim;
        };
        if ((stages & inkling2_verify8::ST_A) && j > 0)
            report("in", "in", D, [&](int t, int i) {
                return Fp(V.a_cur(j, t))[i];
            }, 1e-1);
        if (stages & inkling2_verify8::ST_PROJ) {
            report("q", "q", QD, [&](int t, int i) { return Fp(V.PYV + (size_t)t * V.PYS + 29 * 384)[i]; }, 1e-1);
            report("k", "k", KVD, [&](int t, int i) { return Fp(V.PYV + (size_t)t * V.PYS)[i]; }, 1e-1);
        }
        if (stages & inkling2_verify8::ST_OPROJ)
            report("y", "y", D, [&](int t, int i) { return Fp(V.OYV + (size_t)t * V.OYS)[i] + Fp(V.OYV + (size_t)t * V.OYS)[D + i]; }, 1e-1);
        if (stages & inkling2_verify8::ST_F)
            report("res", "res", D, [&](int t, int i) { return Fp(V.f_cur(j, t))[i]; }, 1e-1);
        if (stages & inkling2_verify8::ST_F) {
            auto xf = [&](int t, int i) {
                const uint16_t* h = (const uint16_t*)(io + V.R8H + 128 + (size_t)(i / 64) * 1024 + t * 128) + i % 64;
                const uint16_t* l = (const uint16_t*)(io + V.R8H + 128 + 36864 + (size_t)(i / 64) * 1024 + t * 128) + i % 64;
                return bf(*h) + bf(*l);
            };
            report("xf", "xf", D, xf, 1e-1);
            report("xfhi", "xf", D, [&](int t, int i) { return bf(*((const uint16_t*)(io + V.R8H + 128 + (size_t)(i / 64) * 1024 + t * 128) + i % 64)); }, 1e-1);
        }
        if (stages & inkling2_verify8::ST_MOE) {
            const int Sn = inkling2_verify8::tk_at(j + 1);
            int same = 0, nr = 0;
            for (int t = 0; t < 8; t++) {
                const auto* s = ref(t, I.slot, "sel");
                if (!s) continue;
                const int* ti = (const int*)(io + V.st(t) + (size_t)Sn * D * 4) + 8 * t;
                int sm = 0;
                for (int a = 0; a < TOPK; a++)
                    for (int b = 0; b < TOPK; b++) sm += ti[a] == (int)(*s)[b];
                same += sm;
                if (getenv("V8_SEL")) { printf("\n  row %d sm %d npu:", t, sm); for (int a = 0; a < 16; a++) printf(" %d", ti[a]); printf(" host:"); for (int b = 0; b < TOPK; b++) printf(" %d", (int)(*s)[b]); }
                nr++;
                ok &= sm >= 7;
            }
            if (nr) printf(" sel %d/%d", same, nr * TOPK);
            {
                std::vector<int> u;
                for (int t = 0; t < 8; t++) if (const auto* s = ref(t, I.slot, "sel")) for (int b = 0; b < TOPK; b++) u.push_back((int)(*s)[b]);
                std::sort(u.begin(), u.end());
                printf(" nu %d", (int)(std::unique(u.begin(), u.end()) - u.begin()));
            }
        }
        {
            // output hash of the visit (bit-exact change detection): a, f, k/v, oproj of the 8 rows
            uint64_t h = 1469598103934665603ull;
            auto fnv = [&](const void* p, size_t n) { for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t*)p)[i]) * 1099511628211ull; };
            for (int t = 0; t < 8; t++) {
                if (j > 0) fnv(io + V.a_cur(j, t), D * 4);
                fnv(io + V.f_cur(j, t), D * 4);
                fnv(io + V.PYV + (size_t)t * V.PYS, 2048 * 4);
                fnv(io + V.OYV + (size_t)t * V.OYS, 2 * D * 4);
            }
            printf(" h=%016llx", (unsigned long long)h);
        }
        printf(" | %.1f ms (moe %.2f)", ms, V.t_by[32] - moe0);
        if (getenv("V8_STAGE_MS"))   // each step's run time (start .. completion)
            for (int k = 0; k < 6; k++) if (stages & order[k]) printf(" %s %.3f", name[k], V.t_by[order[k]] - st0[k]);
        printf("\n");
        if (getenv("V8_COMMIT3")) grab(j, g1[j]);
        fflush(stdout);
    }
    if (a1 + 1 == inkling2_fused::NAPP && dz) {
        if (!V.run_app(inkling2_fused::NAPP, inkling2_verify8::ST_Z)) { printf("Z RUN FAILED\n"); return 3; }
        const uint8_t* io = V.io_data();
        double worst = 0;
        for (int t = 0; t < 8; t++) {
            const auto* r = ref(t, NSLOT, "final");
            if (!r) continue;
            double e = 0, s = 0;
            const uint16_t* x = (const uint16_t*)(io + V.XZV + (size_t)t * D * 2);
            for (int i = 0; i < D; i++) { const double d = (double)bf(x[i]) - (*r)[i]; e += d * d; s += (double)(*r)[i] * (*r)[i]; }
            printf("[%d:%.1e]", t, std::sqrt(e / s));
            worst = std::max(worst, std::sqrt(e / s));
        }
        printf(" final %.2e\n", worst);
    }
    if (a1 + 1 == inkling2_fused::NAPP && dz) {
        // the 8 rows' logits: the lm_head8 window (a guest of the verify overlay's context) vs the host's
        std::string sw = argv[5];
        sw = sw.substr(0, sw.rfind('/') + 1) + "inkling2_verify.switches";
        inkling2_lmh8 L(&mgr, argv[5], sw, m.w().lm_head);
        std::vector<float> nl((size_t)8 * VOCAB);
        const int iters = getenv("V8_LMH_ITERS") ? atoi(getenv("V8_LMH_ITERS")) : 1;
        double best = 1e9;
        for (int it = 0; it < iters; it++) {
            const auto t0 = std::chrono::steady_clock::now();
            L.start((const uint16_t*)(V.io_data() + V.XZV), 8, D);
            L.finish(nl.data(), VOCAB);
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        {
            uint64_t h = 1469598103934665603ull;
            for (size_t i = 0; i < nl.size() * 4; i++) h = (h ^ ((const uint8_t*)nl.data())[i]) * 1099511628211ull;
            printf("logits hash %016llx\n", (unsigned long long)h);
        }
        int am_ok = 0;
        double kmax = 0, kmean = 0;
        for (int t = 0; t < 8; t++) {
            const float* a = hl[t].data();
            const float* b = nl.data() + (size_t)t * VOCAB;
            const int ah = (int)(std::max_element(a, a + VOCAB) - a), bh = (int)(std::max_element(b, b + VOCAB) - b);
            double ma = a[ah], mb = b[bh], za = 0, zb = 0;
            for (int i = 0; i < VOCAB; i++) { za += std::exp(a[i] - ma); zb += std::exp(b[i] - mb); }
            double kld = 0;
            for (int i = 0; i < VOCAB; i++) {
                const double pa = std::exp(a[i] - ma) / za;
                if (pa > 1e-9) kld += pa * ((a[i] - ma - std::log(za)) - (b[i] - mb - std::log(zb)));
            }
            am_ok += ah == bh;
            kmax = std::max(kmax, kld); kmean += kld / 8;
            printf(" [%d: host %d npu %d kld %.2e]", t, ah, bh, kld);
        }
        printf("\nlogits: argmax equal %d/8, KLD mean %.3e max %.3e, window %.2f ms (x tiles %.1f, dev %.1f, decode %.1f ms per run)\n", am_ok, kmean, kmax, best,
               1e3 * L.t_x / L.n, 1e3 * L.t_dev / L.n, 1e3 * L.t_dec / L.n);
        ok &= am_ok == 8;
    }
    if (getenv("V8_COMMIT3") && a1 + 1 == inkling2_fused::NAPP) {
        // commit 3 rows, then the block rotated by 3: rows 0 .. 4 are the first block's rows 3 .. 7
        int ids2[8];
        for (int i = 0; i < 8; i++) ids2[i] = row_ids[(3 + i) % 8];
        V.commit(3);
        V.begin(ids2);
        grab_t g2;
        for (int j = 0; j < inkling2_fused::NAPP; j++) {
            for (int k = 0; k < 6; k++) if (!V.run_app(j, order[k])) { printf("commit(3) RUN FAILED\n"); return 3; }
            grab(j, g2);
            auto md = [&](std::vector<float>* x, std::vector<float>* y, int n) {
                double m = 0;
                for (int t = 0; t < 5; t++) for (int i = 0; i < n; i++) m = std::max(m, (double)std::fabs(x[t][i] - y[t + 3][i]));
                return m;
            };
            if (j >= 1 && j <= 2) for (int t = 0; t < 5; t++) {
                double ma = 0, mf = 0, va = 0;
                for (int i = 0; i < D; i++) { ma = std::max(ma, (double)std::fabs(g2.a[t][i] - g1[j].a[t + 3][i])); va = std::max(va, (double)std::fabs(g1[j].a[t + 3][i])); mf = std::max(mf, (double)std::fabs(g2.f[t][i] - g1[j].f[t + 3][i])); }
                printf("   j%d row%d: a diff %.3g (|a|max %.3g) f diff %.3g\n", j, t, ma, va, mf);
            }
            printf("commit(3) visit %2d: a %.3g k/v %.3g oproj %.3g f %.3g\n", j, j ? md(g2.a, g1[j].a, D) : 0.0, md(g2.pk, g1[j].pk, 2048), md(g2.oy, g1[j].oy, 2 * D), md(g2.f, g1[j].f, D));
        }
    }
    if (a1 + 1 == inkling2_fused::NAPP && (stages & inkling2_verify8::ST_PROJ)) {
        double dk, dv, mx;
        V.check_ring(dk, dv, mx);
        printf("ring check (rows 4..7): max |k diff| %.3g, |v diff| %.3g (max |k| %.3g)\n", dk, dv, mx);
    }
    for (int b = 0; b < 128; b++)
        if (V.n_by[b]) printf("  steps %3d: %3d runs, %.3f ms/run\n", b, V.n_by[b], V.t_by[b] / V.n_by[b]);
    printf("  host split (ms, %d runs): seq build %.1f, create_run %.1f, run %.1f, io sync %.1f\n", V.n_run, V.t_seq, V.t_create, V.t_run, V.t_sync);
    { const char* nm[6] = {"A", "PROJ", "ATTN", "OPROJ", "F", "MOE(router)"}; for (int b = 0; b < 6; b++) printf("  MB/visit %-12s %.2f\n", nm[b], V.mb_by[b] / std::max(1, (a1 - a0 + 1))); }
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
