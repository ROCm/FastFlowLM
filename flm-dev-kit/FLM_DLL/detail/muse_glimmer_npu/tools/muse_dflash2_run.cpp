// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_dflash2_run.cpp
/// \brief the Muse-Glimmer-1.5-30B DFlash2 drafter (speculate/) alone on the host, teacher-forced on taps dumped from
///        the target: the cycle of the G0 simulation (new_muse-glimmer1.5-dflash2/g0/sim.py), on the host or the NPU
///
/// Usage:
///   muse_dflash2_run DFLASH_PKG MODEL_Q4NX TAPS_DIR [options]
///     DFLASH_PKG   the drafter package (dflash_weight.q4nx, config.json, draft_vocab.txt)
///     MODEL_Q4NX   Muse's model.q4nx: the token embedding (BF16 rows) and lm_head (Q4_K) are read from it
///     TAPS_DIR     per reply NAME: NAME.ids.i32, NAME.taps.bf16 ([L][5][D]), NAME.meta.json ({"P", "L"}) (g3/taps_to_bin.py)
///   --head full|pruned|both   (default both) full: the raw logits of all 202048 lm_head rows (an lm callback);
///                             pruned: draft_vocab.txt's ids, their Q4_K rows taken as they are (set_vocab_q4k)
///   --vocab FILE              the pruned head's ids (default DFLASH_PKG/draft_vocab.txt)
///   --ref-full / --ref-pruned DUMP.json   the sim's per-cycle drafts (sim.py --dump): the drafter then also drafts
///                             at each of the sim's anchors and the drafted ids are compared token by token
///   --dump-full / --dump-pruned OUT.json  this run's own cycles, in the sim's dump format
///   --only NAME               one reply
///   --npu XCLBIN              the matrix products and the context attention on the NPU (npu_matmul; the drafter overlay
///                             FLM_Xclbin/Qwen3_5/dflash2_layer built with ATTN_HD=128); one head per run (--head full|pruned)
///   --bench N                 then N timed drafts (and N 8-row re-extends) at the first reply's last anchor: ms by phase,
///                             with --npu the NPU time per matrix kind
///   muse_dflash2_run --mmcheck XCLBIN DFLASH_PKG   the NPU matrix layouts at D 6656 against the host: bfp16
///                             [1664][6656] (OP_GEMMB, 13 K slices of 512) and the package's Q4_K q_proj, down_proj and
///                             fc [6656][33280] (OP_PROJ8, 4, 8 and 16 K slices)
/// Per reply the first anchor is the first reply token (position P); a cycle extends the context with the taps of the
/// positions before the anchor, drafts 7 tokens, accepts the prefix matching the reply and moves the anchor to the
/// next reply token (tau + 1 tokens per cycle). The block's rows are RAW rows of Muse's token embedding (the engine's
/// decode path RMS-norms them; the drafter does not), the selector scores RAW lm_head logits (no output multiplier, no
/// soft cap).
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "speculate/dflash2_draft.hpp"
#include "speculate/dflash2_matmul.hpp"
#include "speculate/dflash2_q4nx_file.hpp"

namespace md = muse_dflash2;
using clk = std::chrono::steady_clock;
static double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

constexpr int MASK_ID = 201818;   // dflash_config.mask_token_id
constexpr int OMP_T = 8;          // host threads (the box also times NPU kernels: keep the load moderate)

template <class T>
static std::vector<T> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
    std::vector<T> v(f.tellg() / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(T));
    return v;
}

static inline float bf2f(uint16_t v) {
    const uint32_t u = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// Muse's embedding and lm_head, in place in model.q4nx
struct target {
    md::q4nx_file file;
    const uint16_t* emb = nullptr;   // BF16 [VOCAB][D]
    const uint8_t* head = nullptr;   // FLM q4_k blocks [VOCAB / 32][D / 256][4736], plain order
    int D = 0;
    explicit target(const std::string& path) {
        file.open(path);
        const auto& e = file.find("model.embed_tokens.weight");
        D = (int)e.shape.at(1);
        emb = file.bf16("model.embed_tokens.weight", {e.shape.at(0), D});
        if (e.shape.at(0) < md::VOCAB) throw std::runtime_error("model.q4nx: embedding has fewer rows than the vocabulary");
        const auto& h = file.find("lm_head.weight");
        if (h.shape.size() != 3 || h.shape[2] != 4736 || h.shape[1] != D / 256 || h.shape[0] * 32 < md::VOCAB)
            throw std::runtime_error("model.q4nx: lm_head.weight is not [VOCAB/32][D/256][4736] q4_k blocks");
        head = h.data;
    }
    /// the RAW embedding row of a token (no RMS norm)
    void emb_row(int id, float* dst) const {
        for (int k = 0; k < D; k++) dst[k] = bf2f(emb[(size_t)id * D + k]);
    }
    /// id's 32-row block of lm_head and its row in it
    const uint8_t* head_block(int id, int* r) const {
        *r = id % 32;
        return head + (size_t)(id / 32) * (D / 256) * 4736;
    }
};

static inline float dot(const float* a, const float* b, int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

/// the full head on the host: raw logits[T][VOCAB] of Muse's Q4_K lm_head (dequantized one 32-row block at a time)
struct full_head {
    const target* tg;
    void operator()(const float* hn, int T, float* out) const {
        const int D = tg->D, NCB = D / 256;
        constexpr int V = md::VOCAB;
#pragma omp parallel num_threads(OMP_T)
        {
            std::vector<float> w((size_t)32 * D);
#pragma omp for schedule(static)
            for (int rb = 0; rb < V / 32; rb++) {
                for (int cb = 0; cb < NCB; cb++) {   // value = S s8 q + M m8 (M stored negated)
                    const uint8_t* blk = tg->head + ((size_t)rb * NCB + cb) * 4736;
                    const uint16_t* S = reinterpret_cast<const uint16_t*>(blk + 4608);
                    const uint16_t* M = S + 32;
                    for (int r = 0; r < 32; r++) {
                        float* dst = &w[(size_t)r * D + 256 * cb];
                        const float s = bf2f(S[r]), m = bf2f(M[r]);
                        for (int g = 0; g < 8; g++) {
                            const float sc = s * blk[g * 32 + r], mn = m * blk[256 + g * 32 + r];
                            for (int c = 32 * g; c < 32 * g + 32; c++)
                                dst[c] = sc * (float)((blk[512 + c * 16 + r / 2] >> (4 * (r & 1))) & 15) + mn;
                        }
                    }
                }
                for (int r = 0; r < 32; r++)
                    for (int t = 0; t < T; t++) out[(size_t)t * V + rb * 32 + r] = dot(&w[(size_t)r * D], hn + (size_t)t * D, D);
            }
        }
    }
};

static npu_xclbin_manager* npu_mgr() {
    static npu_xclbin_manager* m = new npu_xclbin_manager(npu_device::device_npu2, new xrt::device(0), false);
    return m;
}

/// the backend on the NPU; after set_vocab_q4k (the pruned head is one of its matrices)
static std::unique_ptr<md::npu_matmul> attach_npu(md::drafter& dr, const std::string& xclbin) {
    auto t = clk::now();
    auto mm = std::make_unique<md::npu_matmul>(npu_mgr(), xclbin);
    dr.set_backend(mm.get());
    std::printf("drafter on the NPU (%s): %d matrices, %.1f MB on the device, set up %.2f s\n", xclbin.c_str(), mm->matrices(),
                mm->device_bytes() / 1e6, since(t));
    return mm;
}

/// the NPU's time since the last reset_stats() per matrix kind (set_backend's add() order: per layer qkv, o, gate_up,
/// down, adyn, mdyn; then fc, kv, the pruned head)
static void print_npu(const md::npu_matmul& mm, int NL, double n) {
    static const char* kind[] = {"qkv", "o", "gate_up", "down", "adyn", "mdyn"};
    std::map<std::string, md::npu_matmul::matrix_stats> by;
    for (int i = 0; i < mm.matrices(); i++) {
        const auto st = mm.stats(i);
        const std::string k = i < 6 * NL ? kind[i % 6] : i == 6 * NL ? "fc" : i == 6 * NL + 1 ? "kv" : "head";
        auto& b = by[k];
        b.runs += st.runs; b.dev += st.dev; b.prep += st.prep; b.bytes += st.bytes; b.sync += st.sync;
        b.N = st.N; b.K = st.K;
    }
    std::printf("npu per draft: %.2f ms in %.1f runs (prep %.2f, seq %.2f, dev %.2f), %.1f MB, %.1f GB/s over dev; attention %.2f ms (%.1f runs)\n",
                mm.seconds() * 1e3 / n, mm.runs() / n, mm.seconds_prep() * 1e3 / n, mm.seconds_seq() * 1e3 / n, mm.seconds_dev() * 1e3 / n,
                mm.weight_bytes() / 1e6 / n, mm.weight_bytes() / 1e9 / std::max(mm.seconds_dev(), 1e-9), mm.seconds_attn() * 1e3 / n,
                mm.attn_runs() / n);
    for (const auto& [k, b] : by) {
        if (!b.runs) continue;
        std::printf("  %-8s [%6d x %6d] %4.1f runs, dev %6.2f ms (y sync %5.2f), prep %5.2f ms, %7.1f MB, %5.1f GB/s\n", k.c_str(), b.N, b.K,
                    b.runs / n, b.dev * 1e3 / n, b.sync * 1e3 / n, b.prep * 1e3 / n, b.bytes / 1e6 / n, b.bytes / 1e9 / std::max(b.dev, 1e-9));
    }
}

static double cosine(const std::vector<float>& a, const std::vector<float>& b, double* rel) {
    double ab = 0, aa = 0, bb = 0, dd = 0;
    for (size_t i = 0; i < a.size(); i++) {
        ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; dd += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
    }
    *rel = std::sqrt(dd / std::max(bb, 1e-30));
    return ab / std::sqrt(std::max(aa * bb, 1e-30));
}

/// --mmcheck: OP_GEMMB with K = 6656 (13 slices) and OP_PROJ8 with K = 6656, 19968 and 33280 (4, 8, 16 slices: q_proj,
/// down_proj, fc) against the host on the bf16 x the NPU sees, T = 1, 3, 8; then the time of one 8-row run of each.
/// OP_PROJ8 sums bf16 products of bfp16 x (8 values per exponent) and Q4_K's min term cancels much of the scale term,
/// so its bar is cos > 0.999 (bfp16: 0.9999); a slice laid out wrong would be far below either
static int mmcheck(const std::string& xclbin, const std::string& pkg) {
    md::q4nx_file f;
    f.open(std::filesystem::is_directory(pkg) ? pkg + "/dflash_weight.q4nx" : pkg);
    constexpr int BN = 1664, BK = 6656;
    // bfp16ebs8 [BN][BK/8][9], value q 2^(e - 133)
    std::mt19937 rng(7);
    std::vector<uint8_t> bw((size_t)BN * BK / 8 * 9);
    for (size_t i = 0; i < bw.size(); i += 9) {
        bw[i] = (uint8_t)(120 + rng() % 8);
        for (int j = 1; j < 9; j++) bw[i + j] = (uint8_t)(int8_t)((int)(rng() % 255) - 127);
    }
    struct mcase { std::string name; const uint8_t* q = nullptr; int N = 0, K = 0, id = -1; };
    std::vector<mcase> cs = {{"bfp16 [1664 x 6656] (13 slices)", nullptr, BN, BK}};
    for (const char* t : {"model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.down_proj.weight", "model.fc.weight"}) {
        const auto& e = f.find(t);
        cs.push_back({std::string("q4k ") + t, e.data, (int)e.shape.at(0) * 32, (int)e.shape.at(1) * 256});
    }
    md::npu_matmul mm(npu_mgr(), xclbin);
    for (auto& c : cs) c.id = c.q ? mm.add({{c.q, c.N, true}}, c.K) : mm.add({{bw.data(), BN, false}}, BK);
    mm.commit();
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int bad = 0;
    for (const int T : {1, 3, 8}) {
        for (const auto& mc : cs) {
            const int N = mc.N, K = mc.K;
            std::vector<float> X((size_t)T * K), Y((size_t)T * N), R((size_t)T * N, 0.0f);
            for (auto& v : X) v = nd(rng);
            mm.run(mc.id, X.data(), T, Y.data(), N);
            // the host on the same bf16 x the NPU sees
            std::vector<float> xb(X.size());
            for (size_t i = 0; i < X.size(); i++) {
                uint32_t u;
                std::memcpy(&u, &X[i], 4);
                u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u;
                std::memcpy(&xb[i], &u, 4);
            }
#pragma omp parallel for num_threads(OMP_T) schedule(static)
            for (int r = 0; r < N; r++) {
                std::vector<float> w(K);
                if (!mc.q) {
                    for (int kb = 0; kb < K / 8; kb++) {
                        const uint8_t* b = &bw[((size_t)r * (K / 8) + kb) * 9];
                        const float sc = b[0] < 6 ? 0.0f : std::ldexp(1.0f, (int)b[0] - 133);
                        for (int j = 0; j < 8; j++) w[8 * kb + j] = sc * (float)(int8_t)b[1 + j];
                    }
                } else {
                    for (int cb = 0; cb < K / 256; cb++) {   // value = S s8 q + M m8 (M stored negated)
                        const uint8_t* blk = mc.q + ((size_t)(r / 32) * (K / 256) + cb) * 4736;
                        const uint16_t* S = reinterpret_cast<const uint16_t*>(blk + 4608);
                        const int rr = r % 32;
                        const float s = bf2f(S[rr]), m = bf2f(S[32 + rr]);
                        for (int g = 0; g < 8; g++) {
                            const float sc = s * blk[g * 32 + rr], mn = m * blk[256 + g * 32 + rr];
                            for (int c = 32 * g; c < 32 * g + 32; c++)
                                w[256 * cb + c] = sc * (float)((blk[512 + c * 16 + rr / 2] >> (4 * (rr & 1))) & 15) + mn;
                        }
                    }
                }
                for (int t = 0; t < T; t++) R[(size_t)t * N + r] = dot(w.data(), &xb[(size_t)t * K], K);
            }
            double rel;
            const double c = cosine(Y, R, &rel);
            const bool ok = c > (mc.q ? 0.999 : 0.9999);
            bad += !ok;
            std::printf("mmcheck %s [%d x %d] T %d: cos %.6f, rel L2 %.2e %s\n", mc.name.c_str(), N, K, T, c, rel, ok ? "OK" : "MISMATCH");
        }
    }
    for (const auto& mc : cs) {
        const int N = mc.N, K = mc.K;
        std::vector<float> X((size_t)8 * K), Y((size_t)8 * N);
        for (auto& v : X) v = nd(rng);
        for (int i = 0; i < 3; i++) mm.run(mc.id, X.data(), 8, Y.data(), N);
        mm.reset_stats();
        constexpr int R = 50;
        auto t = clk::now();
        for (int i = 0; i < R; i++) mm.run(mc.id, X.data(), 8, Y.data(), N);
        const auto st = mm.stats(mc.id);
        std::printf("mmcheck %s: %.3f ms per run (prep %.3f, dev %.3f, y sync %.3f), %.1f GB/s over dev\n", mc.name.c_str(),
                    since(t) * 1e3 / R, st.prep * 1e3 / R, st.dev * 1e3 / R, st.sync * 1e3 / R, st.bytes / 1e9 / std::max(st.dev, 1e-9));
    }
    return bad ? 1 : 0;
}

struct reply {
    std::string name;
    int P = 0, L = 0;
    std::vector<int> ids;
    std::vector<float> taps;   // [L][NTAP][D] fp32
};

static std::vector<reply> load_replies(const std::string& dir, const std::string& only, int ntap, int D) {
    std::vector<std::string> names;
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
        const std::string f = e.path().filename().string();
        const std::string suf = ".meta.json";
        if (f.size() > suf.size() && f.compare(f.size() - suf.size(), suf.size(), suf) == 0) names.push_back(f.substr(0, f.size() - suf.size()));
    }
    std::sort(names.begin(), names.end());
    std::vector<reply> out;
    for (const auto& n : names) {
        if (!only.empty() && n != only) continue;
        reply r;
        r.name = n;
        nlohmann::json m;
        { std::ifstream f(dir + "/" + n + ".meta.json"); f >> m; }
        r.P = m["P"].get<int>();
        r.L = m["L"].get<int>();
        r.ids = read_bin<int>(dir + "/" + n + ".ids.i32");
        const auto b = read_bin<uint16_t>(dir + "/" + n + ".taps.bf16");
        if ((int)r.ids.size() != r.L || b.size() != (size_t)r.L * ntap * D) throw std::runtime_error("taps of " + n + " have the wrong size");
        r.taps.resize(b.size());
        for (size_t i = 0; i < b.size(); i++) r.taps[i] = bf2f(b[i]);
        out.push_back(std::move(r));
    }
    return out;
}

/// one cycle's draft at anchor position a (the context is extended to a first)
static void draft_at(md::drafter& dr, const target& tg, const reply& r, int a, const float* mask, const md::lm_head_fn& lm,
                     int* out, double* t_ext, double* t_draft) {
    const int D = dr.dims().D, NT = dr.dims().NTAP;
    auto t = clk::now();
    if (a < dr.context_length()) dr.reset();   // a sim anchor before the context: start over
    const int have = dr.context_length();
    dr.extend(have, a - have, r.taps.data() + (size_t)have * NT * D);
    *t_ext += since(t);
    std::vector<float> ae(D);
    tg.emb_row(r.ids[a], ae.data());
    t = clk::now();
    dr.draft(a, r.ids[a], ae.data(), mask, lm, out);
    *t_draft += since(t);
}

static int accepted(const reply& r, int a, const int* d) {
    const int n = std::min(md::NDRAFT, r.L - 1 - a);
    int tau = 0;
    while (tau < n && d[tau] == r.ids[a + 1 + tau]) tau++;
    return tau;
}

/// the free-running cycle over every reply: tau per reply and overall; the cycles into `dump` (sim.py --dump's format)
static void run_free(md::drafter& dr, const target& tg, const std::vector<reply>& rs, const float* mask, const md::lm_head_fn& lm,
                     const char* head, nlohmann::json* dump) {
    long long ncyc = 0, ntau = 0;
    double t_ext = 0, t_draft = 0;
    md::drafter::phases ph;
    for (const reply& r : rs) {
        dr.reset();
        long long c = 0, s = 0;
        for (int a = r.P; a < r.L - 1;) {
            int d[md::NDRAFT];
            draft_at(dr, tg, r, a, mask, lm, d, &t_ext, &t_draft);
            const auto& p = dr.last_phases();
            ph.dyn += p.dyn; ph.attn += p.attn; ph.mm += p.mm; ph.elem += p.elem; ph.lm += p.lm; ph.sel += p.sel;
            const int tau = accepted(r, a, d);
            if (dump) dump->push_back({{"reply", r.name}, {"pos", a}, {"anchor", r.ids[a]}, {"draft", std::vector<int>(d, d + md::NDRAFT)}});
            c++;
            s += tau;
            a += tau + 1;
        }
        std::printf("[%s] %s %lld tau %.2f\n", head, r.name.c_str(), c, (double)s / std::max(1LL, c));
        ncyc += c;
        ntau += s;
    }
    const double n = (double)std::max(1LL, ncyc);
    std::printf("[%s] ALL cycles %lld tau %.3f tokens/cycle %.3f\n", head, ncyc, ntau / n, ntau / n + 1);
    std::printf("[%s] per draft %.1f ms (mm %.1f, dyn %.1f, attn %.1f, elem %.1f, lm %.1f, sel %.1f); extend %.1f ms per cycle\n",
                head, t_draft * 1e3 / n, ph.mm * 1e3 / n, ph.dyn * 1e3 / n, ph.attn * 1e3 / n, ph.elem * 1e3 / n, ph.lm * 1e3 / n,
                ph.sel * 1e3 / n, t_ext * 1e3 / n);
}

/// the drafts at the sim's own anchors (its dump), compared token by token; the tau of those cycles from our drafts
static void run_ref(md::drafter& dr, const target& tg, const std::vector<reply>& rs, const float* mask, const md::lm_head_fn& lm,
                    const char* head, const std::string& ref_path) {
    nlohmann::json ref;
    { std::ifstream f(ref_path); if (!f) { std::fprintf(stderr, "cannot open %s\n", ref_path.c_str()); std::exit(2); } f >> ref; }
    std::map<std::string, const reply*> by;
    for (const reply& r : rs) by[r.name] = &r;
    long long tok = 0, same = 0, cyc = 0, same_cyc = 0, tau_ours = 0, tau_sim = 0;
    double t_ext = 0, t_draft = 0;
    std::string cur;
    int shown = 0;
    for (const auto& c : ref) {
        const std::string name = c["reply"].get<std::string>();
        if (!by.count(name)) continue;
        const reply& r = *by[name];
        if (name != cur) { dr.reset(); cur = name; }
        const int a = c["pos"].get<int>();
        if (c["anchor"].get<int>() != r.ids[a]) throw std::runtime_error("the dump's anchor differs from the reply's id at " + name);
        const std::vector<int> want = c["draft"].get<std::vector<int>>();
        int d[md::NDRAFT];
        draft_at(dr, tg, r, a, mask, lm, d, &t_ext, &t_draft);
        int m = 0;
        for (int j = 0; j < md::NDRAFT; j++) m += d[j] == want[j];
        tok += md::NDRAFT;
        same += m;
        cyc++;
        same_cyc += m == md::NDRAFT;
        tau_ours += accepted(r, a, d);
        tau_sim += accepted(r, a, want.data());
        if (m < md::NDRAFT && shown++ < 12) {
            std::printf("[%s] diff %s pos %d:", head, name.c_str(), a);
            for (int j = 0; j < md::NDRAFT; j++) std::printf(" %d%s%d", d[j], d[j] == want[j] ? "=" : "/", want[j]);
            std::printf("\n");
        }
    }
    const double n = (double)std::max(1LL, cyc);
    std::printf("[%s] vs sim at its %lld anchors: %lld / %lld drafted ids equal (%.2f%%), %lld cycles identical; "
                "tau there: ours %.3f, sim %.3f\n",
                head, cyc, same, tok, 100.0 * same / std::max(1LL, tok), same_cyc, tau_ours / n, tau_sim / n);
}

/// --bench: n drafts and n re-extends of 8 rows at the first reply's last anchor (3 untimed warm-ups each)
static void run_bench(md::drafter& dr, const target& tg, const reply& r, const float* mask, const md::lm_head_fn& lm, const char* head,
                      md::npu_matmul* npu, int n) {
    const int D = dr.dims().D, NT = dr.dims().NTAP, a = r.L - 9;
    dr.reset();
    dr.extend(0, a, r.taps.data());
    std::vector<float> ae(D);
    tg.emb_row(r.ids[a], ae.data());
    int d[md::NDRAFT];
    for (int i = 0; i < 3; i++) dr.draft(a, r.ids[a], ae.data(), mask, lm, d);
    if (npu) npu->reset_stats();
    md::drafter::phases ph;
    auto t = clk::now();
    for (int i = 0; i < n; i++) {
        dr.draft(a, r.ids[a], ae.data(), mask, lm, d);
        const auto& p = dr.last_phases();
        ph.dyn += p.dyn; ph.attn += p.attn; ph.mm += p.mm; ph.elem += p.elem; ph.lm += p.lm; ph.sel += p.sel;
    }
    const double td = since(t) / n;
    std::printf("[%s] bench %s ctx %d: draft %.2f ms (mm %.2f, dyn %.2f, attn %.2f, elem %.2f, lm %.2f, sel %.2f)\n", head, r.name.c_str(), a,
                td * 1e3, ph.mm * 1e3 / n, ph.dyn * 1e3 / n, ph.attn * 1e3 / n, ph.elem * 1e3 / n, ph.lm * 1e3 / n, ph.sel * 1e3 / n);
    if (npu) print_npu(*npu, dr.dims().NL, n);
    for (int i = 0; i < 3; i++) dr.extend(a - 8, 8, r.taps.data() + (size_t)(a - 8) * NT * D);
    if (npu) npu->reset_stats();
    t = clk::now();
    for (int i = 0; i < n; i++) dr.extend(a - 8, 8, r.taps.data() + (size_t)(a - 8) * NT * D);
    std::printf("[%s] bench extend 8 rows: %.2f ms\n", head, since(t) * 1e3 / n);
    if (npu) print_npu(*npu, dr.dims().NL, n);
}

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[1]) == "--mmcheck") {
        try {
            return mmcheck(argv[2], argv[3]);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "error: %s\n", e.what());
            return 1;
        }
    }
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s DFLASH_PKG MODEL_Q4NX TAPS_DIR [--head full|pruned|both] [--vocab F] [--ref-full F] "
                             "[--ref-pruned F] [--dump-full F] [--dump-pruned F] [--only NAME] [--npu XCLBIN] [--bench N]\n"
                             "       %s --mmcheck XCLBIN DFLASH_PKG\n", argv[0], argv[0]);
        return 2;
    }
    const std::string pkg = argv[1], model = argv[2], taps_dir = argv[3];
    std::string heads = "both", vocab = pkg + "/draft_vocab.txt", only, xclbin;
    int bench = 0;
    std::map<std::string, std::string> ref, dump;
    for (int i = 4; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--head") heads = v;
        else if (k == "--vocab") vocab = v;
        else if (k == "--only") only = v;
        else if (k == "--npu") xclbin = v;
        else if (k == "--bench") bench = std::stoi(v);
        else if (k == "--ref-full") ref["full"] = v;
        else if (k == "--ref-pruned") ref["pruned"] = v;
        else if (k == "--dump-full") dump["full"] = v;
        else if (k == "--dump-pruned") dump["pruned"] = v;
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
    }
    if (!xclbin.empty() && heads == "both") {
        std::fprintf(stderr, "--npu: one head per run (--head full|pruned)\n");
        return 2;
    }
    try {
        auto t = clk::now();
        md::drafter dr;
        std::unique_ptr<md::npu_matmul> npu;
        dr.load(pkg);
        const md::shape& sh = dr.dims();
        std::printf("drafter: D %d, %d layers, %d heads x %d (%d kv), FF %d, %d taps, theta %g, eps %g; load %.2f s\n", sh.D, sh.NL,
                    sh.H, sh.HD, sh.KVH, sh.FF, sh.NTAP, sh.theta, sh.eps, since(t));
        t = clk::now();
        const target tg(model);
        if (tg.D != sh.D) throw std::runtime_error("model.q4nx hidden size differs from the drafter's");
        std::vector<float> mask(sh.D);
        tg.emb_row(MASK_ID, mask.data());
        const auto rs = load_replies(taps_dir, only, sh.NTAP, sh.D);
        std::printf("target embedding + lm_head mapped, %zu replies, %.2f s\n", rs.size(), since(t));
        const full_head fh{&tg};
        for (const char* head : {"full", "pruned"}) {
            if (heads != "both" && heads != head) continue;
            const bool pruned = std::string(head) == "pruned";
            if (pruned) {
                std::vector<int> ids;
                std::ifstream in(vocab);
                for (int id; in >> id;) ids.push_back(id);
                std::sort(ids.begin(), ids.end());
                ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
                t = clk::now();
                dr.set_vocab_q4k(ids, [&](int id, int* r) { return tg.head_block(id, r); });
                std::printf("pruned head: %zu ids from %s, Q4_K rows as they are, %.2f s\n", ids.size(), vocab.c_str(), since(t));
            }
            if (!xclbin.empty()) npu = attach_npu(dr, xclbin);
            const md::lm_head_fn lm = std::cref(fh);   // cref: not a copy (the pruned head does not call it)
            nlohmann::json d = nlohmann::json::array();
            run_free(dr, tg, rs, mask.data(), lm, head, dump.count(head) ? &d : nullptr);
            if (dump.count(head)) std::ofstream(dump[head]) << d.dump();
            if (ref.count(head)) run_ref(dr, tg, rs, mask.data(), lm, head, ref[head]);
            if (bench > 0 && !rs.empty()) run_bench(dr, tg, rs.front(), mask.data(), lm, head, npu.get(), bench);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
