// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_e2e_run.cpp
/// \brief end-to-end DFlash2 speculative decoding on the NPU, one process: the target (inkling2_npu: NPU prefill, NPU
///        decode, NPU verify of 8 rows with taps) and the DFlash2 drafter (its matrix products and attention on the NPU,
///        own hw context: its overlay's op ids clash with the verify overlay's) against plain greedy NPU decode
///
/// Usage:
///   inkling2_e2e_run PKG_DIR DFLASH_PKG STREAM_IDS P [--new N] [--reps R] [--depth D] [--ctx C]
///   env DFLASH2_NPU=<the drafter's xclbin> (required), DFLASH2_VOCAB_HEAD=<id list> (the pruned drafter head, required),
///       DFLASH2_HEAD_Q4K=0 (bfp16 head instead of q4_k)
/// Kernels of the target in ./xclbins/<PKG_DIR name>/ (cwd). Prompt = the first P stream ids; prefill once, checkpoint;
/// then R repetitions (ABBA order) of: restore + plain greedy (forward() N times) and restore + speculation (draft 7 ->
/// verify 8 -> accept the longest matching prefix + the bonus token -> rollback(k + 1) -> extend the drafter by the
/// accepted taps). Speculation's output must equal plain greedy; the first difference is printed with the logit gaps.
/// Exit status 1 on a difference or a host fallback.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "lm_config.hpp"
#include "models/inkling2/inkling2_npu.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"

#include "../inkling2_host.hpp"
#include "speculate/dflash2_draft.hpp"
#include "speculate/dflash2_matmul.hpp"

using clk = std::chrono::steady_clock;
static double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }
static constexpr int V = dflash2::VOCAB;
static constexpr int VPAD = 201024;
static constexpr int R = inkling2_npu::VERIFY_ROWS;
static constexpr size_t TAPROW = (size_t)inkling2_npu::NUM_TAPS * inkling2_npu::TAP_DIM;

struct top2 { int a = 0, b = 0; float va = -1e30f, vb = -1e30f; };
template <class F>
static top2 top_two(F at, int n) {
    top2 t;
    for (int i = 0; i < n; i++) {
        const float x = at(i);
        if (x > t.va) { t.b = t.a; t.vb = t.va; t.a = i; t.va = x; }
        else if (x > t.vb) { t.b = i; t.vb = x; }
    }
    return t;
}
static int argmax(const float* l, int n) {
    int a = 0;
    for (int i = 1; i < n; i++) if (l[i] > l[a]) a = i;
    return a;
}

static bool head_q4k() {
    const char* e = std::getenv("DFLASH2_HEAD_Q4K");
    return !e || std::strcmp(e, "0") != 0;
}

struct plain_run { std::vector<int> toks; std::vector<top2> t2; double sec = 0; };
struct spec_run {
    std::vector<int> toks;            // tokens produced (tok0 first)
    std::vector<float> gap_vs_plain;  // per produced token: row[spec tok] - row[plain tok] (0 when equal)
    std::vector<top2> t2;             // per produced token: the verify row's top two
    std::vector<int> lens;
    double sec = 0, prompt_ext = 0;
    double ext = 0, draft = 0, ver = 0, acc = 0, rb = 0, cyc = 0;
    std::vector<double> ver_ms, cyc_ms, draft_ms;
    dflash2::drafter::phases ph;
    bool host_fallback = false;
    struct cyc_trace { int pos, tok, drafts[7]; uint64_t h_taps, h_vlog, h_hidden; };
    std::vector<cyc_trace> trace;
};

static uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const unsigned char* c = (const unsigned char*)p;
    for (size_t i = 0; i < n; i++) { h ^= c[i]; h *= 1099511628211ull; }
    return h;
}

static double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s PKG_DIR DFLASH_PKG STREAM_IDS P [--new N] [--reps R] [--depth D] [--ctx C]\n", argv[0]);
        return 2;
    }
    const std::string pkg = argv[1], dpkg = argv[2];
    const int P = std::atoi(argv[4]);
    int n_new = 200, reps = 3, depth = R - 1, ctx = 0;
    for (int i = 5; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--new")) n_new = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--depth")) depth = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--ctx")) ctx = std::atoi(argv[i + 1]);
    }
    std::vector<int> stream;
    { std::ifstream f(argv[3]); for (int x; f >> x;) stream.push_back(x); }
    if ((int)stream.size() < P) { std::fprintf(stderr, "stream shorter than P\n"); return 2; }
    const char* dx = std::getenv("DFLASH2_NPU");
    const char* vf = std::getenv("DFLASH2_VOCAB_HEAD");
    if (!dx || !dx[0] || !vf || !vf[0]) { std::fprintf(stderr, "set DFLASH2_NPU and DFLASH2_VOCAB_HEAD\n"); return 2; }
    if (!ctx) ctx = P + n_new + 2 * R + 64;

    // ---- target
    auto t = clk::now();
    flm_rt::device device(0);
    npu_xclbin_manager npu(npu_device::device_npu2, &device, false);
    LM_Config cfg;
    cfg.model_path = pkg;
    cfg.model_name = std::filesystem::path(pkg).filename().string();
    cfg.exec_path = std::filesystem::current_path().string();
    {
        std::ifstream cf(std::filesystem::path(pkg) / "config.json");
        cfg._json_config = nlohmann::json::parse(cf);
        cfg._json_config["is_vlm"] = false;
        cfg._json_config["is_audio"] = false;
    }
    Q4NX q4nx(pkg);
    inkling2_npu e(cfg, &npu, ctx);
    e.load_weights(q4nx);
    std::printf("target load %.2f s, ctx %d\n", since(t), ctx);

    // ---- host weights for the drafter's inputs (embeddings) and its pruned head rows (mmap, no caches)
    t = clk::now();
    inkling2_host::model hm;
    hm.load((std::filesystem::path(pkg) / "model.q4nx").string());
    dflash2::drafter dr;
    dr.load(dpkg);
    {
        std::vector<int> ids;
        std::ifstream f(vf);
        for (int id; f >> id;) if (id >= 0 && id < V) ids.push_back(id);
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        const auto& q = hm.w().lm_head;
        auto row = [&q](int id, float* dst) {
            const int r = id % 32;
            for (int cb = 0; cb < q.col_blocks(); cb++) {
                const uint8_t* b = q.block(id / 32, cb);
                const uint16_t* sc = (const uint16_t*)b;
                const int8_t* qs = (const int8_t*)(b + 512);
                for (int c = 0; c < 256; c++) {
                    uint32_t u = (uint32_t)sc[(c / 32) * 32 + r] << 16;
                    float s;
                    std::memcpy(&s, &u, 4);
                    dst[256 * cb + c] = s * (float)qs[c * 32 + r];
                }
            }
        };
        dr.set_vocab(ids, row, head_q4k());
        std::printf("pruned drafter head: %zu rows%s\n", ids.size(), head_q4k() ? " (q4_k)" : "");
    }
    auto mm = std::make_unique<dflash2::npu_matmul>(&npu, dx);
    dr.set_backend(mm.get());
    std::printf("drafter load + NPU setup %.2f s (%s)\n", since(t), dx);
    std::vector<float> mask_emb(dflash2::D), anchor_emb(dflash2::D);
    inkling2_host::embed_token(hm.w(), 200056, mask_emb.data());
    const dflash2::lm_head_fn no_lm = [](const float*, int, float*) { throw std::runtime_error("lm callback called with the pruned head set"); };

    // ---- prefill (NPU), as plain decode does it
    e.enable_taps(2048);
    e.clear_context();
    std::vector<int> prompt(stream.begin(), stream.begin() + P);
    t = clk::now();
    const auto pl = e.prefill(prompt);
    const double t_pf = since(t);
    const int tok0 = top_two([&](int i) { return float(pl[i]); }, V).a;
    e.checkpoint();
    std::printf("prefill %d tok %.2f s, first token %d, decode on NPU %s\n", P, t_pf, tok0, e.decode_on_npu() ? "yes" : "NO");
    if (!e.decode_on_npu()) return 1;

    // the verify engine's kernels load on the first verify(): one untimed verify + rollback(0) here (engine setup, as a
    // server's first request would pay once; not a clock warm-up)
    {
        std::vector<float> lg((size_t)R * VPAD);
        int blk[R];
        for (int i = 0; i < R; i++) blk[i] = tok0;
        t = clk::now();
        e.verify(blk, lg.data());
        const bool on = e.last_verify_on_npu();
        e.rollback(0);
        std::printf("verify engine setup (first verify) %.2f s, on NPU %s\n", since(t), on ? "yes" : "NO");
        if (!on) return 1;
    }

    // a difference's arbiter: the host model (fp32 activations, same weights) on the prompt + the common prefix toks[0, n)
    auto host_ref = [&](const std::vector<int>& toks, int n, int a, int b) {
        std::vector<int> ids(stream.begin(), stream.begin() + P);
        ids.insert(ids.end(), toks.begin(), toks.begin() + n);
        hm.set_max_length((int)ids.size() + 16);
        hm.reset();
        std::vector<float> lg(VPAD);
        hm.run(ids.data(), (int)ids.size(), lg.data());
        const top2 h = top_two([&](int c) { return lg[c]; }, V);
        std::printf("   host fp32 reference at that position: top2 %d %.4f / %d %.4f gap %.4f; logit[plain %d] %.4f logit[spec %d] %.4f -> host picks %s\n",
                    h.a, h.va, h.b, h.vb, h.va - h.vb, a, lg[a], b, lg[b], h.a == a ? "plain's" : h.a == b ? "spec's" : "neither");
    };

    auto do_plain = [&]() {
        plain_run r;
        if (e.restore() != P) throw std::runtime_error("restore");
        int tok = tok0;
        r.toks.push_back(tok);
        const auto t0 = clk::now();
        for (int i = 0; i < n_new; i++) {
            const auto l = e.forward(tok);
            const top2 tt = top_two([&](int c) { return float(l[c]); }, V);
            r.t2.push_back(tt);
            tok = tt.a;
            r.toks.push_back(tok);
        }
        r.sec = since(t0);
        return r;
    };

    std::vector<float> vlog((size_t)R * VPAD), tbuf;
    const bool trace_on = std::getenv("E2E_TRACE") != nullptr;   // per-cycle hashes (taps, verify logits, drafter rows): where reps part
    auto do_spec = [&](const plain_run* ref) {
        spec_run r;
        if (e.restore() != P) throw std::runtime_error("restore");
        dr.reset();
        mm->reset_stats();
        // the prompt's taps into the drafter's context (as a server would right after the prefill); timed apart
        auto t0 = clk::now();
        tbuf.resize((size_t)P * TAPROW);
        if (!e.read_taps(0, P, tbuf.data())) throw std::runtime_error("prompt taps not kept");
        dr.extend(0, P, tbuf.data());
        r.prompt_ext = since(t0);
        mm->reset_stats();
        int tok = tok0, pos = P;
        r.toks.push_back(tok);
        r.gap_vs_plain.push_back(0);
        r.t2.push_back({});
        const auto ts = clk::now();
        while ((int)r.toks.size() < n_new + 1) {
            const auto c0 = clk::now();
            // the drafter's context up to the anchor: the taps of the positions accepted since its last extend
            const int have = dr.context_length();
            spec_run::cyc_trace tr{};
            tr.pos = pos; tr.tok = tok;
            if (have < pos) {
                tbuf.resize((size_t)(pos - have) * TAPROW);
                if (!e.read_taps(have, pos - have, tbuf.data())) throw std::runtime_error("taps missing at " + std::to_string(have));
                if (trace_on) tr.h_taps = fnv(tbuf.data(), tbuf.size() * 4);
                dr.extend(have, pos - have, tbuf.data());
            }
            const auto c1 = clk::now();
            inkling2_host::embed_token(hm.w(), tok, anchor_emb.data());
            int blk[R];
            blk[0] = tok;
            dr.draft(pos, tok, anchor_emb.data(), mask_emb.data(), no_lm, blk + 1);
            const auto c2 = clk::now();
            e.verify(blk, vlog.data());
            const auto c3 = clk::now();
            if (trace_on) {
                for (int j = 0; j < 7; j++) tr.drafts[j] = blk[j + 1];
                tr.h_vlog = fnv(vlog.data(), vlog.size() * 4);
                tr.h_hidden = fnv(dr.last_hidden(), (size_t)8 * dflash2::D * 4);
                r.trace.push_back(tr);
            }
            if (!e.last_verify_on_npu()) { r.host_fallback = true; std::printf("HOST FALLBACK in verify at pos %d\n", pos); }
            // accept: draft j is right iff row j - 1's argmax equals it
            int k = 0;
            top2 rt = top_two([&](int c) { return vlog[c]; }, V);
            std::vector<top2> rows{rt};
            while (k < depth && rt.a == blk[k + 1]) {
                k++;
                rt = top_two([&](int c) { return vlog[(size_t)k * VPAD + c]; }, V);
                rows.push_back(rt);
            }
            for (int j = 0; j <= k; j++) {
                const int produced = j < k ? blk[j + 1] : rows[k].a;
                const size_t idx = r.toks.size();
                r.toks.push_back(produced);
                r.t2.push_back(rows[j]);
                float g = 0;
                if (ref && idx < ref->toks.size() && ref->toks[idx] != produced)
                    g = vlog[(size_t)j * VPAD + produced] - vlog[(size_t)j * VPAD + ref->toks[idx]];
                r.gap_vs_plain.push_back(g);
            }
            const auto c4 = clk::now();
            e.rollback(k + 1);
            const auto c5 = clk::now();
            r.lens.push_back(k + 1);
            pos += k + 1;
            tok = rows[k].a;
            const auto& ph = dr.last_phases();
            r.ph.dyn += ph.dyn; r.ph.attn += ph.attn; r.ph.mm += ph.mm; r.ph.elem += ph.elem; r.ph.lm += ph.lm; r.ph.sel += ph.sel;
            auto d = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); };
            r.ext += d(c0, c1); r.draft += d(c1, c2); r.ver += d(c2, c3); r.acc += d(c3, c4); r.rb += d(c4, c5);
            const auto c6 = clk::now();
            r.cyc += d(c0, c6);
            r.ver_ms.push_back(1e3 * d(c2, c3));
            r.draft_ms.push_back(1e3 * d(c1, c2));
            r.cyc_ms.push_back(1e3 * d(c0, c6));
        }
        r.sec = since(ts);
        return r;
    };

    // E2E_PROBE=1: at the first difference of spec vs plain, the logits of the two tokens from decode (forward), from one
    // verify over a decode history with different blocks, and from the host model; then exit
    if (std::getenv("E2E_PROBE")) {
        const plain_run p = do_plain();
        const spec_run s = do_spec(&p);
        int diff = -1;
        for (int i = 0; i < n_new + 1; i++) if (s.toks[i] != p.toks[i]) { diff = i; break; }
        if (diff < 0) { std::printf("probe: no difference\n"); return 0; }
        const int A = p.toks[diff], Bt = s.toks[diff];
        std::printf("probe at generated index %d (position %d): plain %d spec %d\n", diff, P + diff, A, Bt);
        host_ref(p.toks, diff, A, Bt);
        e.restore();
        for (int i = 0; i < diff - 1; i++) e.forward(p.toks[i]);
        e.checkpoint();   // the probe point: toks[diff - 1] pending at position P + diff - 1
        {
            const auto l = e.forward(p.toks[diff - 1]);
            const top2 tt = top_two([&](int c) { return float(l[c]); }, V);
            std::printf("  decode forward:            top2 %d %.4f / %d %.4f; A %.4f B %.4f (A-B %.4f)\n", tt.a, tt.va, tt.b, tt.vb, float(l[A]), float(l[Bt]), float(l[A]) - float(l[Bt]));
        }
        auto vrow = [&](const char* name, const int* rows17) {
            e.restore();
            int blk[R];
            blk[0] = p.toks[diff - 1];
            for (int j = 1; j < R; j++) blk[j] = rows17[j - 1];
            e.verify(blk, vlog.data());
            e.rollback(0);
            const top2 tt = top_two([&](int c) { return vlog[c]; }, V);
            std::printf("  verify, block %-14s top2 %d %.4f / %d %.4f; A %.4f B %.4f (A-B %.4f)\n", name, tt.a, tt.va, tt.b, tt.vb, vlog[A], vlog[Bt], vlog[A] - vlog[Bt]);
        };
        int rows[7];
        for (int j = 0; j < 7; j++) rows[j] = p.toks[std::min(diff + j, n_new)];
        vrow("plain cont.:", rows);
        for (int j = 0; j < 7; j++) rows[j] = s.toks[std::min<size_t>(diff + j, s.toks.size() - 1)];
        vrow("spec cont.:", rows);
        for (int j = 0; j < 7; j++) rows[j] = p.toks[diff - 1];
        vrow("anchor x7:", rows);
        for (int j = 0; j < 7; j++) rows[j] = 1000 + 7919 * j;
        vrow("unrelated:", rows);
        // the spec path's own history: rerun spec up to the cycle whose verify produced the difference is what do_spec did;
        // its row is the "verify row" printed by the reps
        return 0;
    }

    // E2E_HIST=K[j]: the plain tokens fed through verify() blocks, keeping K rows each (rollback(K)); j: the rows after the
    // K kept ones are junk tokens (else the plain continuation). Every kept row against the decode's logits at that position
    if (const char* hs = std::getenv("E2E_HIST")) {
        const int K = std::clamp(std::atoi(hs), 1, R);
        const bool junk = std::strchr(hs, 'j') != nullptr;
        // decode logits per position
        std::vector<std::vector<float>> dl;
        std::vector<int> toks{tok0};
        e.restore();
        for (int i = 0; i < n_new; i++) {
            const auto l = e.forward(toks.back());
            dl.emplace_back(V);
            for (int c = 0; c < V; c++) dl.back()[c] = float(l[c]);
            toks.push_back(argmax(dl.back().data(), V));
        }
        e.restore();
        int i = 0, flips = 0;
        double worst = 0;
        const bool fwd_after = std::strchr(hs, 'f') != nullptr;   // f: verify blocks for the first half, then forward()
        const int vlimit = fwd_after ? n_new / 2 : n_new;
        while (i + R <= vlimit) {
            int blk[R];
            for (int j = 0; j < R; j++) blk[j] = (junk && j >= K) ? 1000 + 7919 * j : toks[i + j];
            e.verify(blk, vlog.data());
            for (int j = 0; j < K; j++) {
                const float* v = vlog.data() + (size_t)j * VPAD;
                const float* d = dl[i + j].data();
                double md = 0;
                for (int c = 0; c < V; c++) md = std::max(md, (double)std::fabs(v[c] - d[c]));
                const int av = argmax(v, V), ad = argmax(d, V);
                flips += av != ad;
                worst = std::max(worst, md);
                if (j == 0 && (i < 3 * K || i % 16 < K || av != ad))
                    std::printf("  pos %d row %d: max |verify - decode| %.3f, argmax %s (decode %d %.3f, verify %d %.3f)\n", P + i + j, j, md, av == ad ? "equal" : "DIFFER", ad, d[ad], av, v[av]);
            }
            e.rollback(K);
            i += K;
        }
        if (fwd_after) {
            double fw = 0;
            int ff = 0;
            for (int i2 = i; i2 < n_new; i2++) {
                const auto l = e.forward(toks[i2]);
                double md = 0;
                int a = 0;
                for (int c = 0; c < V; c++) { md = std::max(md, (double)std::fabs(float(l[c]) - dl[i2][c])); if (float(l[c]) > float(l[a])) a = c; }
                const int ad = argmax(dl[i2].data(), V);
                ff += a != ad;
                fw = std::max(fw, md);
                if (i2 < i + 4 || i2 % 16 == 0) std::printf("  forward after verify history: pos %d max |diff| %.3f argmax %s\n", P + i2, md, a == ad ? "equal" : "DIFFER");
            }
            std::printf("E2E_HIST forward part: %d positions, worst max |diff| %.3f, argmax flips %d\n", n_new - i, fw, ff);
        }
        std::printf("E2E_HIST %s: %d positions, worst max |verify - decode| %.3f, argmax flips %d\n", hs, i, worst, flips);
        return 0;
    }

    // E2E_STATE=K[j]: the decode state after verify + rollback(K) (B) against the state after plain forwards to the same
    // position (A) and against the host model's fp32 run of the same tokens from A's state at the verify position (H):
    // conv rows, sliding-window rows, global rows. Positions before the verify must match exactly (all from decode)
    if (const char* ss = std::getenv("E2E_STATE")) {
        using namespace inkling2_host;
        const int K = std::clamp(std::atoi(ss), 0, R);
        const bool junk = std::strchr(ss, 'j') != nullptr;
        const int n0 = std::getenv("E2E_STATE_N0") ? std::atoi(std::getenv("E2E_STATE_N0")) : 8;
        const int p0 = P + n0, pos = p0 + K;
        std::vector<int> toks{tok0};
        e.restore();
        for (int i = 0; i < n0 + R; i++) {
            const auto l = e.forward(toks.back());
            toks.push_back(top_two([&](int c) { return float(l[c]); }, V).a);
        }
        struct flat { std::vector<uint8_t> fx; std::vector<std::vector<uint16_t>> k, v; };
        auto from_engine = [&](const hybrid_engine_state& s, int len) {
            flat f;
            f.fx.assign((const uint8_t*)s.state[0].data(), (const uint8_t*)s.state[0].data() + model::fixed_bytes());
            for (int j = 0; j < model::NGLOBAL; j++) {
                f.k.emplace_back((const uint16_t*)s.kv_k[j].data(), (const uint16_t*)s.kv_k[j].data() + (size_t)len * KVD);
                f.v.emplace_back((const uint16_t*)s.kv_v[j].data(), (const uint16_t*)s.kv_v[j].data() + (size_t)len * KVD);
            }
            return f;
        };
        auto st = e.new_state();
        e.restore();
        for (int i = 0; i < n0; i++) e.forward(toks[i]);
        e.read_state(*st, 0);
        const flat S0 = from_engine(*st, p0);
        for (int i = n0; i < n0 + K; i++) e.forward(toks[i]);
        e.read_state(*st, 0);
        const flat A = from_engine(*st, pos);
        e.restore();
        for (int i = 0; i < n0; i++) e.forward(toks[i]);
        int blk[R];
        for (int j = 0; j < R; j++) blk[j] = (junk && j >= K) ? 1000 + 7919 * j : toks[n0 + j];
        e.verify(blk, vlog.data());
        e.rollback(K);
        e.read_state(*st, 0);
        const flat B = from_engine(*st, pos);
        // the host model from S0, the K tokens one at a time
        flat H;
        {
            hm.set_max_length(pos + 16);
            hm.reset();
            for (int j = 0; j < model::NGLOBAL; j++) hm.write_rows(j, 0, p0, S0.k[j].data(), S0.v[j].data());
            hm.load_fixed(S0.fx.data(), p0);
            std::vector<float> lg(VPAD);
            for (int i = n0; i < n0 + K; i++) hm.run(&toks[i], 1, lg.data());
            H.fx.resize(model::fixed_bytes());
            hm.save_fixed(H.fx.data());
            for (int j = 0; j < model::NGLOBAL; j++) {
                H.k.emplace_back((size_t)pos * KVD);
                H.v.emplace_back((size_t)pos * KVD);
                hm.read_rows(j, 0, pos, H.k[j].data(), H.v[j].data());
            }
        }
        std::printf("E2E_STATE keep %d%s: verify at %d, state at %d (A: plain NPU forwards, B: NPU verify + rollback, H: host fp32 from A's state at %d)\n",
                    K, junk ? " junk rows" : "", p0, pos, p0);
        auto bf = [](uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; std::memcpy(&f, &u, 4); return f; };
        static const char* const SEC[4] = {"K", "V", "attn", "ffn"};
        const int so[5] = {CONV_K, CONV_V, CONV_ATTN, CONV_FFN, CONV_CH};
        const int nsw = NSLOT - model::NGLOBAL;
        auto compare = [&](const flat& X, const flat& Y, const char* name) {
            std::printf(" %s (rel = rms(X - Y) / rms(Y), worst over slots):\n", name);
            const float* cx = (const float*)X.fx.data();
            const float* cy = (const float*)Y.fx.data();
            for (int k = 0; k < NCONV - 1; k++) {
                std::printf("  conv row q=%d:", pos - 3 + k);
                for (int s = 0; s < 4; s++) {
                    double worst = 0, mean = 0;
                    bool exact = true;
                    for (int slot = 0; slot < NSLOT; slot++) {
                        double d2 = 0, r2 = 0;
                        for (int c = so[s]; c < so[s + 1]; c++) {
                            const size_t o = ((size_t)slot * (NCONV - 1) + k) * CONV_CH + c;
                            const double d = (double)cx[o] - cy[o];
                            d2 += d * d; r2 += (double)cy[o] * cy[o];
                            exact &= cx[o] == cy[o];
                        }
                        const double rel = std::sqrt(d2 / (r2 + 1e-30));
                        worst = std::max(worst, rel);
                        mean += rel / NSLOT;
                    }
                    std::printf(" %s %s %.4f (mean %.4f)", SEC[s], exact ? "EXACT" : "", worst, mean);
                }
                std::printf("\n");
            }
            const uint16_t* wx = (const uint16_t*)(X.fx.data() + (size_t)NSLOT * (NCONV - 1) * CONV_CH * 4);
            const uint16_t* wy = (const uint16_t*)(Y.fx.data() + (size_t)NSLOT * (NCONV - 1) * CONV_CH * 4);
            auto row_rel = [&](const uint16_t* a, const uint16_t* b, bool& ex) {
                double d2 = 0, r2 = 0;
                for (int c = 0; c < KVD; c++) { const double x = bf(a[c]), y = bf(b[c]); d2 += (x - y) * (x - y); r2 += y * y; ex &= a[c] == b[c]; }
                return std::sqrt(d2 / (r2 + 1e-30));
            };
            double early_sw = 0, early_gl = 0;
            bool early_ex = true;
            for (int q = 0; q < pos; q++) {
                const int i = q - (pos - (SWA - 1));
                double sw = 0, gl = 0, swm = 0, glm = 0, swk = 0, swv = 0;
                bool ex = true;
                if (i >= 0)
                    for (int s = 0; s < nsw; s++)
                        for (int kv = 0; kv < 2; kv++) {
                            const size_t o = (((size_t)s * 2 + kv) * (SWA - 1) + i) * KVD;
                            const double r = row_rel(wx + o, wy + o, ex);
                            sw = std::max(sw, r); swm += r / (2 * nsw);
                            (kv ? swv : swk) += r / nsw;
                        }
                for (int j = 0; j < model::NGLOBAL; j++)
                    for (int kv = 0; kv < 2; kv++) {
                        const double r = row_rel((kv ? X.v : X.k)[j].data() + (size_t)q * KVD, (kv ? Y.v : Y.k)[j].data() + (size_t)q * KVD, ex);
                        gl = std::max(gl, r); glm += r / (2 * model::NGLOBAL);
                    }
                if (q < p0 - 2) { early_sw = std::max(early_sw, sw); early_gl = std::max(early_gl, gl); early_ex &= ex; }
                else std::printf("  rows q=%d: %s swa worst %.4f (mean %.4f: K %.4f V %.4f), global worst %.4f (mean %.4f)\n", q, ex ? "EXACT" : "", sw, swm, swk, swv, gl, glm);
            }
            std::printf("  rows q<%d: %s swa worst %.4f, global worst %.4f\n", p0 - 2, early_ex ? "EXACT" : "", early_sw, early_gl);
        };
        compare(B, A, "B vs A");
        compare(A, H, "A (NPU decode) vs H (host fp32)");
        compare(B, H, "B (NPU verify) vs H (host fp32)");
        return 0;
    }
    // E2E_FORCED=1: trajectory-independent acceptance. Plain greedy once (the fixed text F = tok0 .. tok_N), then cycles on
    // F: anchor F[i] at position P + i, draft 7, verify [F[i], drafts], forced accept k = the longest draft prefix equal to
    // F[i + 1 ..] (k <= depth), commit k + 1 (rollback(k + 1): the committed rows are F's tokens), next anchor F[i + k + 1].
    // Every run sees the same text; the drafter's context is the target's taps of F. Also per cycle: the verify-gated
    // length (the longest prefix whose verify row argmax equals the draft, as speculation would accept here) and the verify
    // rows that disagree with F on F's own tokens. One natural speculation run as well. E2E_DUMP=prefix writes
    // prefix.{plain,spec,lens,flens}
    if (std::getenv("E2E_FORCED")) {
        const plain_run p = do_plain();
        const spec_run s = do_spec(&p);
        const std::vector<int>& F = p.toks;   // n_new + 1 tokens
        if (e.restore() != P) throw std::runtime_error("restore");
        dr.reset();
        tbuf.resize((size_t)P * TAPROW);
        if (!e.read_taps(0, P, tbuf.data())) throw std::runtime_error("prompt taps not kept");
        dr.extend(0, P, tbuf.data());
        std::vector<int> flens, vlens;
        int vdis = 0, vrows = 0, i = 0;
        bool fallback = false;
        while (i < n_new) {
            const int pos = P + i;
            const int have = dr.context_length();
            if (have < pos) {
                tbuf.resize((size_t)(pos - have) * TAPROW);
                if (!e.read_taps(have, pos - have, tbuf.data())) throw std::runtime_error("taps missing at " + std::to_string(have));
                dr.extend(have, pos - have, tbuf.data());
            }
            inkling2_host::embed_token(hm.w(), F[i], anchor_emb.data());
            int blk[R];
            blk[0] = F[i];
            dr.draft(pos, F[i], anchor_emb.data(), mask_emb.data(), no_lm, blk + 1);
            e.verify(blk, vlog.data());
            fallback |= !e.last_verify_on_npu();
            int k = 0;
            while (k < depth && i + k + 1 <= n_new && blk[k + 1] == F[i + k + 1]) k++;
            int kv = 0;
            while (kv < depth && argmax(vlog.data() + (size_t)kv * VPAD, V) == blk[kv + 1]) kv++;
            for (int j = 0; j <= k && i + j + 1 <= n_new; j++) {
                const float* row = vlog.data() + (size_t)j * VPAD;
                const top2 rt = top_two([&](int c) { return row[c]; }, V);
                vrows++;
                if (rt.a != F[i + j + 1]) {
                    vdis++;
                    if (vdis <= 12)
                        std::printf("   forced: verify row disagrees with F at index %d: row argmax %d %.4f, F %d %.4f (gap %.4f), plain forward gap %.4f\n",
                                    i + j + 1, rt.a, rt.va, F[i + j + 1], row[F[i + j + 1]], rt.va - row[F[i + j + 1]], p.t2[i + j].va - p.t2[i + j].vb);
                }
            }
            e.rollback(k + 1);
            flens.push_back(k + 1);
            vlens.push_back(std::min(kv, k) + 1);
            i += k + 1;
        }
        double fal = 0, val = 0, sal = 0;
        for (int l : flens) fal += l;
        for (int l : vlens) val += l;
        for (int l : s.lens) sal += l;
        int sdiff = -1;
        for (int j = 0; j < n_new + 1; j++) if (s.toks[j] != p.toks[j]) { sdiff = j; break; }
        int hist[R + 1] = {0};
        for (int l : flens) hist[l]++;
        std::printf("   forced accept-length histogram:");
        for (int l = 1; l <= R; l++) std::printf(" %d:%d", l, hist[l]);
        std::printf("\nFORCED P=%d new=%d depth=%d: forced AL %.3f (%zu cycles) | verify-gated AL on F %.3f | verify rows vs F: %d/%d disagree | "
                    "natural spec AL %.3f (%zu cycles), first diff vs plain %d%s\n",
                    P, n_new, depth, fal / flens.size(), flens.size(), val / vlens.size(), vdis, vrows, sal / s.lens.size(), s.lens.size(), sdiff,
                    fallback || s.host_fallback ? " HOST FALLBACK" : "");
        if (const char* dp = std::getenv("E2E_DUMP")) {
            auto dump = [&](const char* ext, const std::vector<int>& v) {
                std::ofstream f(std::string(dp) + ext);
                for (int x : v) f << x << '\n';
            };
            dump(".plain", p.toks); dump(".spec", s.toks); dump(".lens", s.lens); dump(".flens", flens);
        }
        return fallback || s.host_fallback ? 1 : 0;
    }

    // warm-up of neither path: the first rep is reported like the others
    std::vector<double> p_tps, s_tps, s_al, s_cyc, s_ext, s_draft, s_ver, s_rb, s_glue, s_pext;
    int bad = 0;
    std::vector<int> spec0, plain0;   // rep 0's outputs: later reps must repeat them (determinism)
    std::vector<int> lens0;
    std::vector<spec_run::cyc_trace> trace0;
    for (int rep = 0; rep < reps; rep++) {
        plain_run p;
        spec_run s;
        const bool plain_first = rep % 4 == 0 || rep % 4 == 3;   // ABBA
        if (plain_first) { p = do_plain(); s = do_spec(&p); }
        else {
            s = do_spec(nullptr);
            p = do_plain();
            // the gaps against plain afterwards are not available for the verify rows; recomputed below only by index
        }
        const int n = n_new + 1;
        int diff = -1;
        for (int i = 0; i < n; i++) if (s.toks[i] != p.toks[i]) { diff = i; break; }
        const double nc = (double)s.lens.size();
        double al = 0;
        for (int l : s.lens) al += l;
        al /= nc;
        const int produced = (int)s.toks.size() - 1;
        const double ptps = n_new / p.sec, stps = produced / s.sec;
        const double glue = (s.cyc - s.ext - s.draft - s.ver - s.rb) / nc;
        std::printf("rep %d (%s): plain %d tok %.2f s = %.2f tok/s (%.1f ms/tok) | spec %d tok %.2f s = %.2f tok/s, %zu cycles, AL %.3f, cycle %.1f ms "
                    "(extend %.2f, draft %.2f, verify %.1f, rollback %.2f, glue %.2f [accept %.2f]); prompt extend %.1f ms; speedup %.3f; output %s%s\n",
                    rep, plain_first ? "plain first" : "spec first", n_new, p.sec, ptps, 1e3 * p.sec / n_new, produced, s.sec, stps, s.lens.size(), al,
                    1e3 * s.cyc / nc, 1e3 * s.ext / nc, 1e3 * s.draft / nc, 1e3 * s.ver / nc, 1e3 * s.rb / nc, 1e3 * glue, 1e3 * s.acc / nc,
                    1e3 * s.prompt_ext, stps / ptps, diff < 0 ? "== plain" : "!= plain", s.host_fallback ? " HOST FALLBACK" : "");
        std::printf("   verify ms median %.1f (min %.1f max %.1f); draft ms median %.2f (min %.2f max %.2f); cycle ms median %.1f\n", median(s.ver_ms),
                    *std::min_element(s.ver_ms.begin(), s.ver_ms.end()), *std::max_element(s.ver_ms.begin(), s.ver_ms.end()), median(s.draft_ms),
                    *std::min_element(s.draft_ms.begin(), s.draft_ms.end()), *std::max_element(s.draft_ms.begin(), s.draft_ms.end()), median(s.cyc_ms));
        std::printf("   draft phases ms/cycle: mm %.2f dyn %.2f attn %.2f elem %.2f sel %.2f lm %.2f; drafter npu: %.2f ms/cycle (prep %.2f, seq %.2f, dev %.2f), attention %.2f\n",
                    1e3 * s.ph.mm / nc, 1e3 * s.ph.dyn / nc, 1e3 * s.ph.attn / nc, 1e3 * s.ph.elem / nc, 1e3 * s.ph.sel / nc, 1e3 * s.ph.lm / nc,
                    1e3 * mm->seconds() / nc, 1e3 * mm->seconds_prep() / nc, 1e3 * mm->seconds_seq() / nc, 1e3 * mm->seconds_dev() / nc, 1e3 * mm->seconds_attn() / nc);
        {
            int hist[R + 1] = {0};
            for (int l : s.lens) hist[l]++;
            std::printf("   accept-length histogram:");
            for (int l = 1; l <= R; l++) std::printf(" %d:%d", l, hist[l]);
            std::printf("\n");
        }
        if (diff >= 0) {
            bad++;
            const top2& pt = p.t2[diff - 1];   // the forward that produced plain token diff
            const top2& st = s.t2[diff];
            std::printf("   FIRST DIFF at generated index %d (position %d): plain %d spec %d | plain forward top2 %d %.4f / %d %.4f gap %.4f | "
                        "verify row top2 %d %.4f / %d %.4f gap %.4f%s\n",
                        diff, P + diff, p.toks[diff], s.toks[diff], pt.a, pt.va, pt.b, pt.vb, pt.va - pt.vb, st.a, st.va, st.b, st.vb, st.va - st.vb,
                        plain_first ? (" | verify row[spec] - row[plain] " + std::to_string(s.gap_vs_plain[diff])).c_str() : "");
            if (!std::getenv("E2E_NO_HOSTREF")) host_ref(p.toks, diff, p.toks[diff], s.toks[diff]);
        }
        if (s.host_fallback) bad++;
        if (trace_on) {
            std::printf("   trace hashes (drafter rows) cycles 0..7:");
            for (size_t c = 0; c < std::min<size_t>(8, s.trace.size()); c++) std::printf(" %04x", (unsigned)(s.trace[c].h_hidden & 0xffff));
            std::printf("\n");
        }
        if (rep == 0) { spec0 = s.toks; plain0 = p.toks; lens0 = s.lens; trace0 = s.trace; }
        else {
            for (size_t c = 0; c < std::min(trace0.size(), s.trace.size()); c++) {
                const auto &x = trace0[c], &y = s.trace[c];
                const bool din = x.pos == y.pos && x.tok == y.tok && x.h_taps == y.h_taps;
                const bool dd = !std::memcmp(x.drafts, y.drafts, sizeof x.drafts), dh = x.h_hidden == y.h_hidden, dv = x.h_vlog == y.h_vlog;
                if (din && dd && dh && dv) continue;
                std::printf("   trace vs rep 0: first differing cycle %zu (pos %d): inputs (pos, anchor, new taps) %s, drafter rows %s, drafts %s, verify logits %s\n",
                            c, x.pos, din ? "same" : "DIFFER", dh ? "same" : "DIFFER", dd ? "same" : "DIFFER", dv ? "same" : "DIFFER");
                if (!dd) {
                    std::printf("     drafts rep0:");
                    for (int j = 0; j < 7; j++) std::printf(" %d", x.drafts[j]);
                    std::printf(" | this rep:");
                    for (int j = 0; j < 7; j++) std::printf(" %d", y.drafts[j]);
                    std::printf("\n");
                }
                break;
            }
            int ds = -1, dp = -1, dl = -1;
            for (size_t i = 0; i < std::min(spec0.size(), s.toks.size()); i++) if (spec0[i] != s.toks[i]) { ds = (int)i; break; }
            for (size_t i = 0; i < std::min(plain0.size(), p.toks.size()); i++) if (plain0[i] != p.toks[i]) { dp = (int)i; break; }
            for (size_t i = 0; i < std::min(lens0.size(), s.lens.size()); i++) if (lens0[i] != s.lens[i]) { dl = (int)i; break; }
            std::printf("   vs rep 0: spec output %s, plain output %s, accept lengths %s\n",
                        ds < 0 ? "same" : ("DIFFERS at " + std::to_string(ds)).c_str(), dp < 0 ? "same" : ("DIFFERS at " + std::to_string(dp)).c_str(),
                        dl < 0 ? "same" : ("DIFFER at cycle " + std::to_string(dl)).c_str());
        }
        p_tps.push_back(ptps); s_tps.push_back(stps); s_al.push_back(al); s_cyc.push_back(1e3 * s.cyc / nc);
        s_ext.push_back(1e3 * s.ext / nc); s_draft.push_back(1e3 * s.draft / nc); s_ver.push_back(1e3 * s.ver / nc); s_rb.push_back(1e3 * s.rb / nc);
        s_glue.push_back(1e3 * glue); s_pext.push_back(1e3 * s.prompt_ext);
        if (rep == 0) {
            int eq = 0, tot = std::min<int>(n_new, (int)stream.size() - P);
            for (int i = 0; i < tot; i++) eq += p.toks[i] == stream[P + i];
            std::printf("   plain equals the stream continuation on %d/%d tokens\n", eq, tot);
        }
        std::fflush(stdout);
    }
    auto mm_ = [](const std::vector<double>& v) {
        char b[96];
        std::snprintf(b, sizeof b, "%.3f [%.3f..%.3f]", median(v), *std::min_element(v.begin(), v.end()), *std::max_element(v.begin(), v.end()));
        return std::string(b);
    };
    std::vector<double> sp;
    for (size_t i = 0; i < p_tps.size(); i++) sp.push_back(s_tps[i] / p_tps[i]);
    std::printf("SUMMARY P=%d new=%d reps=%d: plain tok/s %s | spec tok/s %s | speedup %s | AL %s | cycle ms %s | extend %s draft %s verify %s rollback %s glue %s | prompt extend ms %s | mismatching reps %d\n",
                P, n_new, reps, mm_(p_tps).c_str(), mm_(s_tps).c_str(), mm_(sp).c_str(), mm_(s_al).c_str(), mm_(s_cyc).c_str(), mm_(s_ext).c_str(),
                mm_(s_draft).c_str(), mm_(s_ver).c_str(), mm_(s_rb).c_str(), mm_(s_glue).c_str(), mm_(s_pext).c_str(), bad);
    return bad ? 1 : 0;
}
