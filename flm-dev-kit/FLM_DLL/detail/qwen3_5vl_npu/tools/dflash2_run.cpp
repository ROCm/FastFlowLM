// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file dflash2_run.cpp
/// \brief the Qwen3.5-4B DFlash2 drafter alone: on the host, or with DFLASH2_NPU=<verify.xclbin of
///        FLM_Xclbin/Qwen3_5/dflash2_layer> its matrix products and context attention on the NPU
///
/// Usage:
///   dflash2_run check DFLASH_PKG REF_DIR NAME      against the reference of the drafter's simulation:
///        REF_DIR/{NAME.taps.f32, NAME.emb.f32, NAME.ref.json, NAME.hn.<a>.f32, lm_head.bf16, mask_emb.f32}
///   dflash2_run long DFLASH_PKG REF_DIR [NAME]     NPU vs host drafter at contexts 40 .. 3200 (ring blocks partly
///        used and wrapped; NAME's taps tiled), a synthetic lm_head
///   dflash2_run bench DFLASH_PKG REF_DIR NAME [N]  N drafts (default 20) at NAME's last anchor: per-draft ms by phase and
///        the NPU engines of one draft (ms, MB, GB/s)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "speculate/dflash2_draft.hpp"
#include "speculate/dflash2_matmul.hpp"

namespace qd = qwen35_dflash2;
#ifdef DFLASH2_PROBE
namespace qwen35_dflash2 { extern double g_probe_ms[24]; }
#endif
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

static npu_xclbin_manager* npu_mgr() {
    static npu_xclbin_manager* m = new npu_xclbin_manager(npu_device::device_npu2, new xrt::device(0), false);
    return m;
}

static std::unique_ptr<qd::npu_matmul> attach_npu(qd::drafter& dr) {
    const char* x = std::getenv("DFLASH2_NPU");
    if (!x || !x[0]) return nullptr;
    auto t = clk::now();
    auto mm = std::make_unique<qd::npu_matmul>(npu_mgr(), x);
    dr.set_backend(mm.get());
    std::printf("drafter matrix products on the NPU (%s), set up %.2f s\n", x, since(t));
    return mm;
}

/// DFLASH2_VOCAB=<ids file> (one id per line, e.g. the 64k list): the drafter's pruned head (Q4_K) from REF_DIR/lm_head.bf16;
/// before attach_npu(). Returns whether it was set
static bool set_pruned_head(qd::drafter& dr, const std::string& dir) {
    const char* f = std::getenv("DFLASH2_VOCAB");
    if (!f || !f[0]) return false;
    std::vector<int> ids;
    std::ifstream in(f);
    for (int id; in >> id;) ids.push_back(id);
    const auto b = read_bin<uint16_t>(dir + "/lm_head.bf16");
    auto t = clk::now();
    dr.set_vocab(ids, [&](int id, float* dst) {
        for (int k = 0; k < qd::D; k++) { const uint32_t u = (uint32_t)b[(size_t)id * qd::D + k] << 16; std::memcpy(&dst[k], &u, 4); }
    }, true);
    std::printf("pruned head: %zu ids from %s (Q4_K), %.2f s\n", ids.size(), f, since(t));
    return true;
}

/// the full tied head on the host (fp32 copy of the bf16 rows)
struct full_head {
    std::vector<float> w;
    explicit full_head(const std::string& dir) {
        const auto b = read_bin<uint16_t>(dir + "/lm_head.bf16");
        w.resize(b.size());
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)b.size(); i++) { const uint32_t u = (uint32_t)b[(size_t)i] << 16; std::memcpy(&w[(size_t)i], &u, 4); }
    }
    void operator()(const float* hn, int T, float* out) const {
        constexpr int V = qd::VOCAB, D = qd::D;
#pragma omp parallel for schedule(static)
        for (int c = 0; c < V; c++)
            for (int r = 0; r < T; r++) {
                float s = 0;
                const float* x = hn + (size_t)r * D;
                const float* wr = &w[(size_t)c * D];
                for (int k = 0; k < D; k++) s += x[k] * wr[k];
                out[(size_t)r * V + c] = s;
            }
    }
};

static void print_npu(const qd::npu_matmul* npu, double n) {
    if (!npu) return;
    std::printf("npu: %lld matrix runs, %.2f ms per draft (prep %.2f, seq %.2f, dev %.2f), %.1f MB weights, %.1f GB/s over dev; "
                "attention %lld runs, %.2f ms per draft, %.1f MB per run\n",
                npu->runs(), npu->seconds() * 1e3 / n, npu->seconds_prep() * 1e3 / n, npu->seconds_seq() * 1e3 / n, npu->seconds_dev() * 1e3 / n,
                npu->weight_bytes() / 1e6 / n, npu->weight_bytes() / 1e9 / std::max(npu->seconds_dev(), 1e-9), npu->attn_runs(), npu->seconds_attn() * 1e3 / n,
                npu->attn_run_bytes() / 1e6);
}

static int check(char** argv) {
    const std::string pkg = argv[2], dir = argv[3], name = argv[4];
    constexpr int D = qd::D, NT = qd::NTAP;
    qd::drafter dr;
    auto t = clk::now();
    dr.load(pkg);
    set_pruned_head(dr, dir);
    auto npu = attach_npu(dr);
    std::printf("load %.2f s\n", since(t));
    const auto taps = read_bin<float>(dir + "/" + name + ".taps.f32");
    const auto emb = read_bin<float>(dir + "/" + name + ".emb.f32");
    const auto mask = read_bin<float>(dir + "/mask_emb.f32");
    const full_head lm(dir);
    nlohmann::json ref;
    { std::ifstream f(dir + "/" + name + ".ref.json"); f >> ref; }
    std::vector<int> anchors;
    for (auto it = ref["anchors"].begin(); it != ref["anchors"].end(); ++it) anchors.push_back(std::stoi(it.key()));
    std::sort(anchors.begin(), anchors.end());
    int bad = 0;
    double sum_cos = 0;
    for (const int a : anchors) {
        const std::vector<int> want = ref["anchors"][std::to_string(a)].get<std::vector<int>>();
        const int anchor = ref["ids"][a].get<int>();
        t = clk::now();
        const int have = dr.context_length();
        dr.extend(have, a - have, taps.data() + (size_t)have * NT * D);
        const double t_ext = since(t);
        std::vector<int> got(7);
        t = clk::now();
        dr.draft(a, anchor, emb.data() + (size_t)a * D, mask.data(), std::cref(lm), got.data());   // cref: not a copy of the 2.5 GB head
        const double sec = since(t);
        const auto hr = read_bin<float>(dir + "/" + name + ".hn." + std::to_string(a) + ".f32");
        // rows 1 .. 7 (the drafted ones): max |diff| and the worst cosine
        double maxd = 0, maxr = 0, wcos = 1;
        for (int r = 1; r < 8; r++) {
            double xy = 0, xx = 0, yy = 0;
            for (int k = 0; k < D; k++) {
                const double x = hr[(size_t)r * D + k], y = dr.last_hidden()[(size_t)r * D + k];
                maxd = std::max(maxd, std::fabs(x - y));
                maxr = std::max(maxr, std::fabs(x));
                xy += x * y; xx += x * x; yy += y * y;
            }
            wcos = std::min(wcos, xy / std::sqrt(xx * yy + 1e-30));
        }
        int nonfinite = 0;
        for (int i = 0; i < 8 * D; i++) {   // bit test: -ffast-math folds std::isfinite to true
            uint32_t u;
            std::memcpy(&u, &dr.last_hidden()[i], 4);
            nonfinite += (u & 0x7f800000u) == 0x7f800000u;
        }
        if (nonfinite) std::printf("  hn has %d non-finite values of %d\n", nonfinite, 8 * D);
        sum_cos += wcos;
        int same = 0;
        for (int i = 0; i < 7; i++) same += got[i] == want[i];
        bad += same != 7;
        const auto& ph = dr.last_phases();
        std::printf("anchor %d: extend %d rows %.1f ms; draft %.1f ms (mm %.1f dyn %.1f attn %.1f elem %.1f sel %.1f lm %.1f); "
                    "ids equal %d/7; hn worst cos %.6f, max |diff| %.3g (max |ref| %.3g)\n",
                    a, a - have, t_ext * 1e3, sec * 1e3, ph.mm * 1e3, ph.dyn * 1e3, ph.attn * 1e3, ph.elem * 1e3, ph.sel * 1e3, ph.lm * 1e3, same, wcos, maxd, maxr);
        if (same != 7) {
            std::printf("  got ");
            for (int i = 0; i < 7; i++) std::printf(" %d", got[i]);
            std::printf("\n  want");
            for (int i = 0; i < 7; i++) std::printf(" %d", want[i]);
            std::printf("\n");
        }
    }
    print_npu(npu.get(), (double)anchors.size());
    std::printf("check %s: %d/%zu anchors with all 7 ids equal, mean worst cos %.6f\n", name.c_str(), (int)anchors.size() - bad, anchors.size(), sum_cos / anchors.size());
    return 0;
}

static int long_ctx(int argc, char** argv) {
    const std::string pkg = argv[2], dir = argv[3], name = argc > 4 ? argv[4] : "math_01";
    constexpr int V = qd::VOCAB, D = qd::D, NT = qd::NTAP, NMAX = 3300;
    qd::drafter h, n;
    h.load(pkg);
    n.load(pkg);
    auto npu = attach_npu(n);
    if (!npu) { std::fprintf(stderr, "long: set DFLASH2_NPU\n"); return 2; }
    const auto rt = read_bin<float>(dir + "/" + name + ".taps.f32"), re = read_bin<float>(dir + "/" + name + ".emb.f32"), rm = read_bin<float>(dir + "/mask_emb.f32");
    const size_t R0 = rt.size() / ((size_t)NT * D);
    std::vector<float> taps((size_t)NMAX * NT * D);
    for (size_t i = 0; i < (size_t)NMAX; i++) std::memcpy(&taps[i * NT * D], &rt[(i % R0) * NT * D], (size_t)NT * D * 4);
    const float* emb = &re[(size_t)(R0 / 2) * D];
    // a synthetic head: a random 64-dim map
    constexpr int R = 64;
    std::mt19937_64 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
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
    for (const int a : {40, 300, 700, 1030, 1100, 1500, 2040, 2060, 2600, 3200}) {
        const int have = h.context_length();
        h.extend(have, a - have, taps.data() + (size_t)have * NT * D);
        n.extend(have, a - have, taps.data() + (size_t)have * NT * D);
        int gh[7], gn[7];
        h.draft(a, 17, emb, rm.data(), lmf, gh);
        n.draft(a, 17, emb, rm.data(), lmf, gn);
        double wcos = 1;
        for (int r = 1; r < 8; r++) {
            double xy = 0, xx = 0, yy = 0;
            for (int k = 0; k < D; k++) {
                const double x = h.last_hidden()[(size_t)r * D + k], y = n.last_hidden()[(size_t)r * D + k];
                xy += x * y; xx += x * x; yy += y * y;
            }
            wcos = std::min(wcos, xy / std::sqrt(xx * yy + 1e-30));
        }
        int same = 0;
        for (int i = 0; i < 7; i++) same += gh[i] == gn[i];
        std::printf("a=%d: hn worst cos npu vs host %.6f, drafted ids equal %d/7, npu attn %.2f ms\n", a, wcos, same, n.last_phases().attn * 1e3);
        // a differing id: how close the two ids were in the host's own logits (gap / spread of the row)
        for (int i = 0; i < 7; i++) {
            if (gh[i] == gn[i]) continue;
            std::vector<float> lg(V);
            lmf(h.last_hidden() + (size_t)(i + 1) * D, 1, lg.data());
            const float hi = *std::max_element(lg.begin(), lg.end()), lo = *std::min_element(lg.begin(), lg.end());
            std::printf("    pos %d: host %d npu %d, host logits %.3f vs %.3f (row max %.3f, spread %.3f)\n", i, gh[i], gn[i], lg[(size_t)gh[i]], lg[(size_t)gn[i]], hi, hi - lo);
        }
        bad += wcos < 0.99;
    }
    return bad ? 1 : 0;
}

static int bench(int argc, char** argv) {
    const std::string pkg = argv[2], dir = argv[3], name = argv[4];
    const int N = argc > 5 ? std::atoi(argv[5]) : 20;
    constexpr int D = qd::D, NT = qd::NTAP;
    qd::drafter dr;
    dr.load(pkg);
    const bool pruned = set_pruned_head(dr, dir);
    auto npu = attach_npu(dr);
    const auto taps = read_bin<float>(dir + "/" + name + ".taps.f32");
    const auto emb = read_bin<float>(dir + "/" + name + ".emb.f32");
    const auto mask = read_bin<float>(dir + "/mask_emb.f32");
    nlohmann::json ref;
    { std::ifstream f(dir + "/" + name + ".ref.json"); f >> ref; }
    int a = 0;
    for (auto it = ref["anchors"].begin(); it != ref["anchors"].end(); ++it) a = std::max(a, std::stoi(it.key()));
    dr.extend(0, a, taps.data());
    // the head is not timed here: a trivial callback (the real one is the target's, or the pruned head)
    auto lmf = [](const float*, int T, float* out) { std::fill(out, out + (size_t)T * qd::VOCAB, 0.0f); };
    std::vector<int> got(7);
    dr.draft(a, ref["ids"][a].get<int>(), emb.data() + (size_t)a * D, mask.data(), lmf, got.data());   // warm-up
    if (npu) npu->reset_stats();
#ifdef DFLASH2_PROBE
    std::fill(qd::g_probe_ms, qd::g_probe_ms + 24, 0.0);
#endif
    qd::drafter::phases s;
    std::vector<double> ts;
    for (int i = 0; i < N; i++) {
        const auto t = clk::now();
        dr.draft(a, ref["ids"][a].get<int>(), emb.data() + (size_t)a * D, mask.data(), lmf, got.data());
        ts.push_back(since(t) * 1e3);
        const auto& p = dr.last_phases();
        s.mm += p.mm; s.dyn += p.dyn; s.attn += p.attn; s.elem += p.elem; s.sel += p.sel; s.lm += p.lm;
    }
    std::sort(ts.begin(), ts.end());
    std::printf("bench %s a=%d: %d drafts, min %.2f median %.2f ms; mean phases mm %.2f dyn %.2f attn %.2f elem %.2f sel %.2f lm %.2f ms (%s)\n",
                name.c_str(), a, N, ts[0], ts[N / 2], s.mm * 1e3 / N, s.dyn * 1e3 / N, s.attn * 1e3 / N, s.elem * 1e3 / N, s.sel * 1e3 / N, s.lm * 1e3 / N,
                pruned ? "lm = the pruned head, counted" : "lm = a zero-fill stand-in, not a real head");
    print_npu(npu.get(), N);
#ifdef DFLASH2_PROBE
    {
        const char* nm[22] = {"rms in", "adyn run", "split+conv in", "qkv run", "qkv split+norm+rope", "attn_ctx", "attn merge",
                              "o run", "conv+resid a", "rms post", "mdyn run", "split+conv m", "gu run", "gu split", "silu",
                              "down run", "conv+resid m", "final rms", "sel proj", "head run", "top16", "correction"};
        double tot = 0;
        for (int i = 0; i < 22; i++) tot += qd::g_probe_ms[i] / N;
        std::printf("probe sections, ms per draft (sum %.3f):\n", tot);
        for (int i = 0; i < 22; i++) std::printf("  %-22s %7.3f\n", nm[i], qd::g_probe_ms[i] / N);
    }
#endif
    if (npu) {
        const char* cls[6] = {"qkv (6144x2560)", "o proj (2560x4096)", "gate+up (18432x2560)", "down (2560x9216)", "attn conv kp (640x2560)", "mlp conv kp (640x2560)"};
        std::printf("  %-26s %8s %8s %8s\n", "engine (5 layers)", "ms", "MB", "GB/s");
        for (int c = 0; c < 6; c++) {
            double ms = 0, mb = 0;
            for (int l = 0; l < 5; l++) { const auto st = npu->stats(6 * l + c); ms += st.dev * 1e3 / N; mb += st.bytes / 1e6 / N; }
            std::printf("  %-26s %8.2f %8.1f %8.1f\n", cls[c], ms, mb, mb / ms);
        }
        const char* tail[3] = {"fc (extend only)", "kv (extend only)", "pruned vocab head"};
        for (int id = 30; id < npu->matrices() && id < 33; id++) {
            const auto st = npu->stats(id);
            const double ms = st.dev * 1e3 / N, mb = st.bytes / 1e6 / N;
            if (st.runs) std::printf("  %-26s %8.2f %8.1f %8.1f\n", tail[id - 30], ms, mb, mb / std::max(ms, 1e-9));
        }
        const double am = npu->seconds_attn() * 1e3 / N, ab = npu->attn_runs() * npu->attn_run_bytes() / 1e6 / N;
        std::printf("  %-26s %8.2f %8.1f %8.1f\n", "attention (5 runs)", am, ab, ab / am);
    }
    return 0;
}

#ifdef DFLASH2_PROBE
// experiment: every matrix kind run R times back to back (T 8, random x), then R empty runs: the fixed cost of a run
static int floor_runs(int argc, char** argv) {
    const std::string pkg = argv[2], dir = argv[3];
    const int R = argc > 4 ? std::atoi(argv[4]) : 50;
    qd::drafter dr;
    dr.load(pkg);
    set_pruned_head(dr, dir);
    auto npu = attach_npu(dr);
    if (!npu) { std::fprintf(stderr, "floor needs DFLASH2_NPU\n"); return 2; }
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<int> ids = {0, 1, 2, 3, 4, 5};
    for (int id = 30; id < npu->matrices(); id++) ids.push_back(id);
    std::printf("  %-4s %-12s %8s %8s %8s %8s %8s %8s\n", "id", "N x K", "MB", "wall", "median", "dev", "sync", "prep");
    for (int id : ids) {
        const auto st0 = npu->stats(id);
        std::vector<float> X((size_t)8 * st0.K), Y((size_t)8 * st0.N);
        for (auto& v : X) v = nd(rng);
        npu->count_stats(false);
        npu->run(id, X.data(), 8, Y.data(), st0.N);
        npu->count_stats(true);
        npu->reset_stats();
        std::vector<double> w;
        for (int i = 0; i < R; i++) {
            const auto t = clk::now();
            npu->run(id, X.data(), 8, Y.data(), st0.N);
            w.push_back(since(t) * 1e3);
        }
        const auto st = npu->stats(id);
        double sum = 0;
        for (double v : w) sum += v;
        std::sort(w.begin(), w.end());
        std::printf("  %-4d %5dx%-6d %8.2f %8.3f %8.3f %8.3f %8.3f %8.3f\n", id, st.N, st.K, st.bytes / 1e6 / R, sum / R, w[R / 2],
                    st.dev * 1e3 / R, st.sync * 1e3 / R, st.prep * 1e3 / R);
    }
    // one layer's six products back to back, no host work between them
    {
        std::vector<std::vector<float>> X(6), Y(6);
        for (int c = 0; c < 6; c++) {
            const auto st = npu->stats(c);
            X[c].resize((size_t)8 * st.K);
            Y[c].resize((size_t)8 * st.N);
            for (auto& v : X[c]) v = nd(rng);
        }
        npu->reset_stats();
        std::vector<double> w;
        for (int i = 0; i < R; i++) {
            const auto t = clk::now();
            for (int c : {4, 0, 1, 5, 2, 3}) npu->run(c, X[c].data(), 8, Y[c].data(), npu->stats(c).N);
            w.push_back(since(t) * 1e3);
        }
        std::sort(w.begin(), w.end());
        std::printf("layer of 6 products back to back: median %.3f ms, min %.3f\n", w[R / 2], w[0]);
    }
    auto e = npu->probe_empty(R);
    double sum = 0;
    for (double v : e) sum += v;
    std::sort(e.begin(), e.end());
    std::printf("empty run (submit + complete): mean %.4f median %.4f min %.4f max %.4f ms\n", sum / R, e[R / 2], e[0], e.back());
    return 0;
}
#endif

int main(int argc, char** argv) {
#ifdef DFLASH2_PROBE
    if (argc >= 4 && !std::strcmp(argv[1], "floor")) return floor_runs(argc, argv);
#endif
    if (argc >= 5 && !std::strcmp(argv[1], "check")) return check(argv);
    if (argc >= 4 && !std::strcmp(argv[1], "long")) return long_ctx(argc, argv);
    if (argc >= 5 && !std::strcmp(argv[1], "bench")) return bench(argc, argv);
    std::fprintf(stderr, "usage: %s check DFLASH_PKG REF_DIR NAME | long DFLASH_PKG REF_DIR [NAME] | bench DFLASH_PKG REF_DIR NAME [N]\n", argv[0]);
    return 2;
}
