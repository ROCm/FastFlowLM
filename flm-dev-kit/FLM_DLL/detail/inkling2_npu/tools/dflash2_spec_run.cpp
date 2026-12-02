// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file dflash2_spec_run.cpp
/// \brief the DFlash2 drafter and the speculation loop on the host (no NPU)
///
/// Usage:
///   dflash2_spec_run check DFLASH_PKG WORK_DIR NAME      the drafter alone against the reference (scripts/g3_export.py):
///        WORK_DIR/{NAME.taps.f32, NAME.emb.f32, NAME.ref.json, NAME.hn.<a>.f32, lm_head.bf16, mask_emb.f32}
///   dflash2_spec_run spec MODEL_Q4NX DFLASH_PKG STREAM_IDS P [--new N] [--depth D] [--taps-from FILE]
///        prompt = the first P ids; plain greedy for N tokens, then the loop: draft (7) -> verify (8 rows, one token at a
///        time on the host model) -> accept the longest matching prefix (depth D of the 7, default 7) -> rollback(keep).
///        The output must equal plain greedy; prints the acceptance length and the cycle timings.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "../inkling2_host.hpp"
#include "nlohmann/json.hpp"
#include "speculate/dflash2_draft.hpp"
#include "speculate/dflash2_lmhead.hpp"
#include "speculate/dflash2_matmul.hpp"

using namespace inkling2_host;
using clk = std::chrono::steady_clock;
static double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

template <class T>
static std::vector<T> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
    std::vector<T> v(f.tellg() / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(T));
    return v;
}

/// DFLASH2_NPU=<verify.xclbin>: the drafter's matrix products on the NPU
static npu_xclbin_manager* npu_mgr() {
    static npu_xclbin_manager* m = new npu_xclbin_manager(npu_device::device_npu2, new xrt::device(0), false);
    return m;
}

static std::unique_ptr<dflash2::npu_matmul> attach_npu(dflash2::drafter& dr) {
    const char* x = std::getenv("DFLASH2_NPU");
    if (!x || !x[0]) return nullptr;
    auto t = clk::now();
    auto mm = std::make_unique<dflash2::npu_matmul>(npu_mgr(), x);
    dr.set_backend(mm.get());
    std::printf("drafter matrix products on the NPU (%s), set up %.2f s\n", x, since(t));
    return mm;
}

static int argmax(const float* l, int n) {
    int a = 0;
    for (int i = 1; i < n; i++) if (l[i] > l[a]) a = i;
    return a;
}

static int check(int argc, char** argv) {
    const std::string pkg = argv[2], dir = argv[3], name = argv[4];
    dflash2::drafter dr;
    auto t = clk::now();
    dr.load(pkg);
    auto npu = attach_npu(dr);
    std::printf("load %.2f s\n", since(t));
    const auto taps = read_bin<float>(dir + "/" + name + ".taps.f32");
    const auto emb = read_bin<float>(dir + "/" + name + ".emb.f32");
    const auto mask = read_bin<float>(dir + "/mask_emb.f32");
    const auto lmh = read_bin<uint16_t>(dir + "/lm_head.bf16");
    const int V = dflash2::VOCAB, D = dflash2::D;
    std::vector<float> lm((size_t)V * D);
    for (size_t i = 0; i < lm.size(); i++) { uint32_t u = (uint32_t)lmh[i] << 16; std::memcpy(&lm[i], &u, 4); }
    nlohmann::json ref;
    { std::ifstream f(dir + "/" + name + ".ref.json"); f >> ref; }
    // the stream ids are not exported: the anchor token is only used as the selector's first predecessor, so take it
    // from the reference run's anchor id field
    int bad = 0;
    for (auto it = ref["anchors"].begin(); it != ref["anchors"].end(); ++it) {
        const int a = std::stoi(it.key());
        const std::vector<int> want = it.value().get<std::vector<int>>();
        const int anchor = ref["ids"][a].get<int>();
        t = clk::now();
        const int n_ext = a - dr.context_length();
        dr.extend(dr.context_length(), n_ext, taps.data() + (size_t)dr.context_length() * 4 * D);
        std::printf("  extend n=%d: %.1f ms\n", n_ext, since(t) * 1e3);
        auto lmf = [&](const float* hn, int T, float* out) {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < T * V; i++) {
                const int r = i / V, c = i % V;
                float s = 0;
                const float* x = hn + (size_t)r * D;
                const float* w = &lm[(size_t)c * D];
                for (int k = 0; k < D; k++) s += x[k] * w[k];
                out[i] = s;
            }
        };
        std::vector<int> got(7);
        t = clk::now();
        dr.draft(a, anchor, emb.data() + (size_t)a * D, mask.data(), lmf, got.data());
        const double sec = since(t);
        const auto hnref = read_bin<float>(dir + "/" + name + ".hn." + it.key() + ".f32");
        double maxd = 0, maxr = 0;
        for (size_t i = 0; i < hnref.size(); i++) {
            maxd = std::max(maxd, (double)std::fabs(hnref[i] - dr.last_hidden()[i]));
            maxr = std::max(maxr, (double)std::fabs(hnref[i]));
        }
        const bool ok = got == want;
        bad += !ok;
        {
            const auto& ph = dr.last_phases();
            std::printf("  phases: mm %.1f dyn %.1f attn %.1f elem %.1f sel %.1f lm %.1f ms\n", ph.mm * 1e3, ph.dyn * 1e3, ph.attn * 1e3, ph.elem * 1e3, ph.sel * 1e3, ph.lm * 1e3);
        }
        std::printf("anchor %d: draft %.2f s, path %s, hn max |diff| %.3g (max |ref| %.3g)\n", a, sec, ok ? "equal" : "DIFFERENT", maxd, maxr);
        if (!ok) {
            for (int i = 0; i < 7; i++) std::printf("  %d: got %d want %d\n", i, got[i], want[i]);
        }
    }
    if (npu) std::printf("npu matmul: %lld runs, %.1f ms total (prep %.1f, seq %.1f, dev %.1f), %.0f MB weights, %.1f GB/s over dev\n", npu->runs(), npu->seconds() * 1e3, npu->seconds_prep() * 1e3, npu->seconds_seq() * 1e3, npu->seconds_dev() * 1e3, npu->weight_bytes() / 1e6, npu->weight_bytes() / 1e9 / npu->seconds_dev());
    return bad ? 1 : 0;
}

/// long: the NPU drafter against the host drafter (same random taps) at growing contexts, blocks of the ring partly or fully
/// in use and wrapped; a synthetic lm_head (random 64-dim map)
static int long_ctx(int argc, char** argv) {
    const std::string pkg = argv[2];
    const int V = dflash2::VOCAB, D = dflash2::D, NT = dflash2::NTAP;
    dflash2::drafter h, n;
    h.load(pkg);
    n.load(pkg);
    auto npu = attach_npu(n);
    if (!npu) { std::fprintf(stderr, "long: set DFLASH2_NPU\n"); return 2; }
    std::mt19937_64 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> taps((size_t)3300 * NT * D), emb(D), mask(D);
    // real taps / embeddings (scripts/g3_export.py), tiled to the length (synthetic noise blows the host drafter up)
    const std::string wd = argc > 3 ? argv[3] : "work/g3";
    const auto rt = read_bin<float>(wd + "/code0.taps.f32"), re = read_bin<float>(wd + "/code0.emb.f32"), rm = read_bin<float>(wd + "/mask_emb.f32");
    const size_t R0 = rt.size() / ((size_t)NT * D);
    for (size_t i = 0; i < (size_t)3300; i++) std::memcpy(&taps[i * NT * D], &rt[(i % R0) * NT * D], (size_t)NT * D * 4);
    std::memcpy(emb.data(), &re[(size_t)(100 % (re.size() / D)) * D], D * 4);
    std::memcpy(mask.data(), rm.data(), D * 4);
    const int R = 64;
    std::vector<float> W((size_t)R * D), B((size_t)V * R);
    for (auto& v : W) v = nd(rng) / std::sqrt((float)D);
    for (auto& v : B) v = nd(rng);
    auto lmf = [&](const float* hn, int T, float* out) {
        std::vector<float> pj((size_t)T * R);
        for (int t = 0; t < T; t++)
            for (int j = 0; j < R; j++) { float a = 0; for (int k = 0; k < D; k++) a += hn[(size_t)t * D + k] * W[(size_t)j * D + k]; pj[(size_t)t * R + j] = a; }
#pragma omp parallel for schedule(static)
        for (int c = 0; c < V; c++)
            for (int t = 0; t < T; t++) { float a = 0; for (int j = 0; j < R; j++) a += pj[(size_t)t * R + j] * B[(size_t)c * R + j]; out[(size_t)t * V + c] = a; }
    };
    int bad = 0;
    const int steps[] = {40, 300, 700, 1030, 1100, 1500, 2040, 2060, 2600, 3200};
    for (int a : steps) {
        if (a > 3290) break;
        const int have = h.context_length();
        h.extend(have, a - have, taps.data() + (size_t)have * NT * D);
        n.extend(have, a - have, taps.data() + (size_t)have * NT * D);
        int gh[7], gn[7];
        h.draft(a, 17, emb.data(), mask.data(), lmf, gh);
        n.draft(a, 17, emb.data(), mask.data(), lmf, gn);
        double md = 0, mr = 0;
        for (size_t i = 0; i < (size_t)8 * D; i++) { md = std::max(md, (double)std::fabs(h.last_hidden()[i] - n.last_hidden()[i])); mr = std::max(mr, (double)std::fabs(h.last_hidden()[i])); }
        std::printf("  hn[0] host %g npu %g; hn[D+5] host %g npu %g\n", h.last_hidden()[0], n.last_hidden()[0], h.last_hidden()[D + 5], n.last_hidden()[D + 5]);
        int same = 0;
        for (int i = 0; i < 7; i++) same += gh[i] == gn[i];
        std::printf("a=%d: hn max|diff| %.3g (max|ref| %.3g), drafted ids equal %d/7, attn %.2f ms\n", a, md, mr, same, n.last_phases().attn * 1e3);
        bad += md > 0.05 * mr;
    }
    return bad ? 1 : 0;
}

// the pruned head re-quantized to q4_k (default; DFLASH2_HEAD_Q4K=0: bfp16)
static bool head_q4k() {
    const char* e = std::getenv("DFLASH2_HEAD_Q4K");
    return !e || std::strcmp(e, "0") != 0;
}

static int spec(int argc, char** argv) {
    const std::string model_path = argv[2], pkg = argv[3];
    const int P = std::atoi(argv[5]);
    int n_new = 96, depth = 7;
    std::string taps_from;
    for (int i = 6; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--new")) n_new = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--depth")) depth = std::atoi(argv[i + 1]);
    }
    std::vector<int> stream;
    { std::ifstream f(argv[4]); int x; while (f >> x) stream.push_back(x); }
    const std::vector<int> prompt(stream.begin(), stream.begin() + P);

    model m;
    auto t = clk::now();
    m.load(model_path);
    m.set_max_length(P + n_new + 64);
    dflash2::drafter dr;
    dr.load(pkg);
    // DFLASH2_VOCAB_HEAD=<id list>: the drafter's own pruned lm_head (rows of the target's Q8_0 lm_head)
    if (const char* vf = std::getenv("DFLASH2_VOCAB_HEAD"); vf && vf[0]) {
        std::vector<int> ids;
        std::ifstream f(vf);
        for (int id; f >> id;) if (id >= 0 && id < VOCAB) ids.push_back(id);
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        const auto& q = m.w().lm_head;
        // q4nx Q8_0 block (32 rows x 256 columns): bf16 scales [group 8][row 32], then int8 q [column 256][row 32]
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
        {   // the row decode vs the host lm_head on one random row
            std::vector<float> x(D), ref(VOCAB), w(D);
            for (int i = 0; i < D; i++) x[i] = (float)std::sin(0.37 * i + 1.0);
            lm_head_raw(m.w(), x.data(), 1, ref.data());
            double e = 0;
            for (int id : {0, 1, 31, 32, 1000, 150000, 199999}) {
                row(id, w.data());
                double d = 0;
                for (int i = 0; i < D; i++) d += (double)w[i] * x[i];
                e = std::max(e, std::fabs(d - ref[id]) / (std::fabs(ref[id]) + 1e-3));
            }
            std::printf("pruned head: row decode vs lm_head max rel diff %.2e\n", e);
        }
        t = clk::now();
        const bool hq = head_q4k();
        dr.set_vocab(ids, row, hq);
        std::printf("pruned drafter head: %zu of %d rows (%s%s), %.2f s\n", ids.size(), VOCAB, vf, hq ? ", q4_k" : "", since(t));
    }
    auto npu = attach_npu(dr);
    std::printf("load %.2f s\n", since(t));
    if (npu && std::getenv("DFLASH2_BENCH_SEQ")) {   // the draft's run order (adyn qkv o mdyn gu down per layer), back to back
        std::vector<float> X((size_t)8 * 9216, 0.5f), Y((size_t)8 * 65536);
        const char* nm[6] = {"qkv", "o", "gu", "down", "adyn", "mdyn"};
        std::vector<double> ts[6];
        for (int it = 0; it < 20; it++) {
            for (int l = 0; l < 5; l++)
                for (int k : {4, 0, 1, 5, 2, 3}) {
                    const int c = std::getenv("DFLASH2_SEQ_SAME") ? k : 6 * l + k;   // SAME: layer 0's copies only
                    const auto t0 = clk::now();
                    npu->run(c, X.data(), 8, Y.data(), 65536);
                    ts[k].push_back(since(t0) * 1e3);
                }
            if (const char* e = std::getenv("DFLASH2_SEQ_IDLE_MS")) std::this_thread::sleep_for(std::chrono::microseconds((long)(1e3 * std::atof(e))));   // NPU idle (the host verify)
        }
        for (int k = 0; k < 6; k++) {
            std::sort(ts[k].begin(), ts[k].end());
            std::printf("bench_seq %-5s: min %.3f median %.3f ms\n", nm[k], ts[k][0], ts[k][ts[k].size() / 2]);
        }
    }
    if (npu && std::getenv("DFLASH2_BENCH")) {   // per-run latency of single matrices, back to back (min / median of 100)
        std::vector<float> X((size_t)8 * 9216, 0.5f), Y((size_t)8 * 65536);
        const char* nm[9] = {"qkv", "o", "gu", "down", "adyn", "mdyn", "fc", "kv", "head"};
        for (int ci = 0; ci < (npu->matrices() > 32 ? 9 : 8); ci++) {
            const int c = ci < 6 ? ci : 24 + ci;   // ids 30 (fc), 31 (kv), 32 (pruned head)
            std::vector<double> ts;
            const int K = npu->stats(c).K;
            (void)K;
            const double gap = std::getenv("DFLASH2_GAP_US") ? std::atof(std::getenv("DFLASH2_GAP_US")) : 0.0;
            for (int i = 0; i < 100; i++) {
                if (std::getenv("DFLASH2_THRASH")) {   // evict the caches: sweep 256 MB (DFLASH2_THRASH_MB), written (DFLASH2_THRASH_RO: read)
                    static std::vector<char> big((size_t)(std::getenv("DFLASH2_THRASH_MB") ? std::atoi(std::getenv("DFLASH2_THRASH_MB")) : 256) << 20, 1);
                    static const bool ro = std::getenv("DFLASH2_THRASH_RO") != nullptr;
                    long sum = 0;
                    const int64_t nb = (int64_t)big.size();
#pragma omp parallel for reduction(+ : sum)
                    for (int64_t j = 0; j < nb; j += 64) { sum += big[(size_t)j]; if (!ro) big[(size_t)j]++; }
                    if (sum == 42) std::printf(" ");
                }
                if (gap > 0) { const auto tg = clk::now(); while (since(tg) * 1e6 < gap) {} }   // host work between the runs
                // DFLASH2_ROT: rotate over the 5 layers' copies (weights no longer cache-resident, as in a cycle)
                const int cr = (ci < 6 && std::getenv("DFLASH2_ROT")) ? c + 6 * (i % 5) : c;
                const auto t0 = clk::now();
                npu->run(cr, X.data(), 8, Y.data(), 65536);
                ts.push_back(since(t0) * 1e3);
            }
            const double first = ts[0];
            std::sort(ts.begin(), ts.end());
            const auto st = npu->stats(c);
            std::printf("bench %-5s first run %.3f ms\n", nm[ci], first);
            std::printf("bench %-5s: min %.3f median %.3f ms (%.1f MB/run, read-back %.3f ms/run)\n", nm[ci], ts[0], ts[50], st.bytes / st.runs / 1e6, st.sync / st.runs * 1e3);
        }
    }
    if (npu) npu->reset_stats();   // the one-cycle table counts the speculation's runs only
    tap_sink taps;
    taps.resize(2048);
    m.set_tap_sink(&taps);
    const int TAPROW = NTAP * D;

    // ---- plain greedy
    std::vector<float> logits(VOCAB);
    t = clk::now();
    m.run(prompt.data(), P, logits.data());
    const double t_prefill = since(t);
    std::vector<int> plain;
    {
        // global K/V rows of the prompt stay in the cache: plain decode continues from them and spec restarts from the
        // saved prompt state (position P, same conv states), because positions are overwritten
        std::vector<u8> fixed0(model::fixed_bytes());
        m.save_fixed(fixed0.data());
        int tok = argmax(logits.data(), VOCAB);
        t = clk::now();
        for (int i = 0; i < n_new; i++) {
            plain.push_back(tok);
            m.run(&tok, 1, logits.data());
            tok = argmax(logits.data(), VOCAB);
        }
        std::printf("prefill %d tok %.2f s; plain greedy %d tok %.2f s (%.0f ms/tok)\n", P, t_prefill, n_new, since(t), 1e3 * since(t) / n_new);
        // back to the prompt state
        m.load_fixed(fixed0.data(), P);
        taps.truncate(P);
    }

    // ---- speculation
    std::vector<float> mask_emb(D), anchor_emb(D);
    embed_token(m.w(), 200056, mask_emb.data());
    std::unique_ptr<dflash2::npu_lm_head8> lmh;
    if (const char* x = std::getenv("DFLASH2_LMH"); x && x[0]) {
        t = clk::now();
        // DFLASH2_SWITCHES=<inkling2_verify.switches>: lm_head8 as a warm-switch guest of the DFLASH2_NPU context (x = that xclbin)
        const char* sw = std::getenv("DFLASH2_SWITCHES");
        if (sw && sw[0]) lmh = std::make_unique<dflash2::npu_lm_head8>(npu_mgr(), std::getenv("DFLASH2_NPU"), sw, m.w().lm_head);
        else lmh = std::make_unique<dflash2::npu_lm_head8>(npu_mgr(), x, m.w().lm_head);
        std::printf("target lm_head on the NPU, 8 rows per pass (%s%s), set up %.2f s\n", sw && sw[0] ? "warm-switch guest, " : "", x, since(t));
    }
    // DFLASH2_VOCAB=<id list>: the drafter sees only these vocabulary rows (the shipped draft_vocab.txt is such a list; verify keeps all)
    std::vector<char> vkeep;
    if (const char* vf = std::getenv("DFLASH2_VOCAB"); vf && vf[0]) {
        vkeep.assign(VOCAB, 0);
        std::ifstream f(vf);
        int id, n = 0;
        while (f >> id) if (id >= 0 && id < VOCAB) vkeep[id] = 1, n++;
        std::printf("drafter vocabulary: %d of %d rows (%s)\n", n, VOCAB, vf);
    }
    auto lmf = [&](const float* hn, int T, float* out) {
        if (lmh) lmh->run(hn, T, out, VOCAB);
        else lm_head_raw(m.w(), hn, T, out);
        if (!vkeep.empty())
            for (int r = 0; r < T; r++)
                for (int i = 0; i < VOCAB; i++) if (!vkeep[i]) out[(size_t)r * VOCAB + i] = -1e30f;
        if (lmh && std::getenv("LMHCHK")) {
            std::vector<float> ref((size_t)T * VOCAB);
            lm_head_raw(m.w(), hn, T, ref.data());
            for (int r = 0; r < T; r++) {
                double e = 0, n = 0;
                for (int i = 0; i < VOCAB; i++) { const double d = out[(size_t)r * VOCAB + i] - ref[(size_t)r * VOCAB + i]; e += d * d; n += (double)ref[(size_t)r * VOCAB + i] * ref[(size_t)r * VOCAB + i]; }
                std::printf("  lmh row %d: rel rms %.3e, argmax npu %d host %d\n", r, std::sqrt(e / n), argmax(out + (size_t)r * VOCAB, VOCAB), argmax(ref.data() + (size_t)r * VOCAB, VOCAB));
            }
        }
    };
    std::vector<int> out;
    int tok = plain[0];   // the first token comes from the prefill logits (same as plain)
    out.push_back(tok);
    std::vector<float> tbuf;
    const size_t cf = m.conv_floats();
    std::vector<float> convs(cf * 9);
    std::vector<float> vlog((size_t)8 * VOCAB);
    double t_ext = 0, t_draft = 0, t_ver = 0;
    dflash2::drafter::phases ph_sum;
    std::vector<int> lens;
    std::vector<float> cur_logits(VOCAB);
    t = clk::now();
    while ((int)out.size() < n_new) {
        const int pos = m.position();
        if (npu && std::getenv("DFLASH2_WARM")) {   // one dummy run first (the NPU idles during the host verify); not timed
            static std::vector<float> wx((size_t)8 * D, 0.f), wy((size_t)8 * 1024);
            npu->run(4, wx.data(), 8, wy.data(), 1024);
        }
        if (npu && std::getenv("DFLASH2_WARM_MS")) {   // keep the NPU busy n ms first, as the NPU verify would; not counted
            static std::vector<float> wx((size_t)8 * D, 0.f), wy((size_t)8 * 13824);   // gate+up of layer 0
            const double ms = std::atof(std::getenv("DFLASH2_WARM_MS"));
            npu->count_stats(false);
            for (const auto tw = clk::now(); since(tw) * 1e3 < ms;) npu->run(2, wx.data(), 8, wy.data(), 13824);
            npu->count_stats(true);
        }
        auto t0 = clk::now();
        // context = taps of every position below the anchor
        const int have = dr.context_length();
        int from = std::max(have, taps.lo);
        if (!taps.has(from, pos - from)) { std::fprintf(stderr, "taps %d..%d missing (lo %d hi %d)\n", from, pos, taps.lo, taps.hi); return 1; }
        tbuf.resize((size_t)(pos - from) * TAPROW);
        for (int i = from; i < pos; i++) std::memcpy(&tbuf[(size_t)(i - from) * TAPROW], taps.row(i), TAPROW * sizeof(float));
        dr.extend(from, pos - from, tbuf.data());
        t_ext += since(t0);
        t0 = clk::now();
        embed_token(m.w(), tok, anchor_emb.data());
        int blk[8];
        blk[0] = tok;
        dr.draft(pos, tok, anchor_emb.data(), mask_emb.data(), lmf, blk + 1);
        t_draft += since(t0);
        { const auto& ph = dr.last_phases(); ph_sum.dyn += ph.dyn; ph_sum.attn += ph.attn; ph_sum.mm += ph.mm; ph_sum.elem += ph.elem; ph_sum.lm += ph.lm; ph_sum.sel += ph.sel; }
        t0 = clk::now();
        for (int i = 0; i < 8; i++) {
            m.save_conv(convs.data() + cf * i);
            m.run(blk + i, 1, vlog.data() + (size_t)i * VOCAB);
        }
        m.save_conv(convs.data() + cf * 8);
        t_ver += since(t0);
        // accept: draft j (blk[j], j >= 1) is right iff row j - 1's argmax equals it
        int k = 0;
        while (k < depth && argmax(vlog.data() + (size_t)k * VOCAB, VOCAB) == blk[k + 1]) k++;
        const int bonus = argmax(vlog.data() + (size_t)k * VOCAB, VOCAB);
        for (int j = 1; j <= k; j++) out.push_back(blk[j]);
        out.push_back(bonus);
        lens.push_back(k + 1);
        // keep the anchor and k accepted drafts: rows 0..k
        m.load_conv(convs.data() + cf * (k + 1));
        m.set_position(pos + k + 1);
        taps.truncate(pos + k + 1);
        tok = bonus;
    }
    out.resize(n_new);
    double al = 0;
    for (int l : lens) al += l;
    al /= lens.size();
    int diff = -1;
    for (int i = 0; i < n_new; i++) if (out[i] != plain[i]) { diff = i; break; }
    std::printf("spec: %zu cycles, AL %.2f (depth %d), output %s plain greedy%s\n", lens.size(), al, depth, diff < 0 ? "==" : "!=",
                diff < 0 ? "" : (" (first diff at " + std::to_string(diff) + ")").c_str());
    std::printf("  per cycle: extend %.1f ms, draft %.0f ms, verify(8, host sequential) %.0f ms\n", 1e3 * t_ext / lens.size(),
                1e3 * t_draft / lens.size(), 1e3 * t_ver / lens.size());
    if (npu) std::printf("  npu matmul: %lld runs, %.1f ms/cycle (prep %.1f, seq %.1f, dev %.1f), attention %.1f ms/cycle\n", npu->runs(), npu->seconds() * 1e3 / lens.size(), npu->seconds_prep() * 1e3 / lens.size(), npu->seconds_seq() * 1e3 / lens.size(), npu->seconds_dev() * 1e3 / lens.size(), npu->seconds_attn() * 1e3 / lens.size());
    if (lmh && lmh->runs()) std::printf("  npu lm_head8: %lld runs, %.2f ms/run (dev %.2f), %.1f GB/s\n", lmh->runs(), 1e3 * lmh->seconds() / lmh->runs(), 1e3 * lmh->seconds_dev() / lmh->runs(), lmh->weight_bytes() / 1e9 / lmh->seconds_dev());
    if (npu) {
        // one-cycle drafter table: the NPU engines per matrix class (draft runs), then the host parts
        const double nc = (double)lens.size();
        struct row { const char* name; double ms, mb, runs; };
        std::vector<row> rows;
        const int NLAY = 5;
        const char* cls[6] = {"qkv (6144x2304)", "o proj (2304x4096)", "gate+up (13824x2304)", "down (2304x6912)", "attn conv kernel proj (576x2304)", "mlp conv kernel proj (576x2304)"};
        double dev_mm = 0;
        for (int c = 0; c < 6; c++) {
            row r{cls[c], 0, 0, 0};
            for (int l = 0; l < NLAY; l++) { const auto st = npu->stats(6 * l + c); r.ms += st.dev * 1e3; r.mb += st.bytes / 1e6; r.runs += st.runs; }
            r.ms /= nc; r.mb /= nc; r.runs /= nc;
            dev_mm += r.ms;
            rows.push_back(r);
        }
        { const auto a = npu->stats(6 * NLAY), b = npu->stats(6 * NLAY + 1); rows.push_back({"extend: fc + kv (context)", (a.dev + b.dev) * 1e3 / nc, (a.bytes + b.bytes) / 1e6 / nc, (double)(a.runs + b.runs) / nc}); }
        rows.push_back({"attention (K, V^T ring)", npu->seconds_attn() * 1e3 / nc, npu->attn_runs() * npu->attn_run_bytes() / 1e6 / nc, (double)npu->attn_runs() / nc});
        if (lmh && lmh->runs()) rows.push_back({"target lm_head, 8 rows (Q8_0)", 1e3 * lmh->seconds_dev() / nc, lmh->weight_bytes() / 1e6 / nc, (double)lmh->runs() / nc});
        if (npu->matrices() > 6 * NLAY + 2) {   // the drafter's pruned head (the last matrix)
            const auto v = npu->stats(6 * NLAY + 2);
            static char nm[64];
            std::snprintf(nm, sizeof nm, "pruned lm_head (%dx2304 %s)", v.N, head_q4k() ? "q4_k" : "bfp16");
            rows.push_back({nm, v.dev * 1e3 / nc, v.bytes / 1e6 / nc, (double)v.runs / nc});
        }
        double tot_dev = 0;
        for (auto& r : rows) tot_dev += r.ms;
        const double host_prep = (npu->seconds_prep() + npu->seconds_seq()) * 1e3 / nc;
        const double lm_host = lmh ? 0 : ph_sum.lm * 1e3 / nc;
        const double total = (t_draft + t_ext) * 1e3 / nc;
        std::printf("\none cycle (draft + extend, mean of %zu), NPU engines:\n  %-36s %8s %6s %8s %9s %5s\n", lens.size(), "engine", "ms", "%", "MB", "GB/s", "runs");
        for (auto& r : rows) std::printf("  %-36s %8.2f %5.1f%% %8.1f %9.1f %5.1f\n", r.name, r.ms, 100 * r.ms / total, r.mb, r.mb / r.ms, r.runs);
        const double host_other = total - tot_dev;
        std::printf("  NPU engines total %.2f ms; host side %.2f ms (run prep/sequence %.2f, attention merge + norm/rope %.2f, selector %.2f, elementwise + convs %.2f, other %.2f); cycle %.2f ms\n",
                    tot_dev, host_other, host_prep, std::max(0.0, ph_sum.attn * 1e3 / nc - npu->seconds_attn() * 1e3 / nc), ph_sum.sel * 1e3 / nc, ph_sum.elem * 1e3 / nc,
                    host_other - host_prep - std::max(0.0, ph_sum.attn * 1e3 / nc - npu->seconds_attn() * 1e3 / nc) - ph_sum.sel * 1e3 / nc - ph_sum.elem * 1e3 / nc - lm_host, total);
    }
    // for the stream's own continuation (P onward), how often the plain output equals the stream
    int eq = 0, tot = std::min<int>(n_new, (int)stream.size() - P);
    for (int i = 0; i < tot; i++) eq += plain[i] == stream[P + i];
    std::printf("  plain greedy equals the stream continuation on %d/%d tokens\n", eq, tot);
    return diff < 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc >= 5 && !std::strcmp(argv[1], "check")) return check(argc, argv);
    if (argc >= 3 && !std::strcmp(argv[1], "long")) return long_ctx(argc, argv);
    if (argc >= 6 && !std::strcmp(argv[1], "spec")) return spec(argc, argv);
    std::fprintf(stderr, "usage: %s check DFLASH_PKG WORK_DIR NAME | spec MODEL_Q4NX DFLASH_PKG STREAM_IDS P [--new N] [--depth D]\n", argv[0]);
    return 2;
}
