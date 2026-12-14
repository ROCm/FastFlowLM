// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen35_dflash2_e2e.cpp
/// \brief qwen3.5-dflash2:4b end to end in the engine: plain greedy decode (forward()) against speculation
///        (speculate(): the DFlash2 drafter + the 8-row verify on the NPU) on the same prompts
///
/// Usage:
///   qwen35_dflash2_e2e PKG_DIR DFLASH_PKG PROMPTS [--new N] [--skip S] [--only K] [--ctx C] [--pre K]
///   PROMPTS: one prompt per line, "name P id0 id1 ...": the first P ids are the prompt; --skip S drops the first S,
///   --only K keeps the next K. --pre K: the speculation run prefills the last K prompt tokens apart (flm's think preamble)
/// Kernels in ./xclbins/<PKG_DIR name>/ (cwd), verify.xclbin and qwen3_5_verify.switches included.
/// Per prompt: prefill + N plain forward() steps (greedy, stop at <|im_end|> / <|endoftext|>), then prefill again +
/// speculate(last, 7) until N tokens (forward() when it declines). Prints the first token where the two differ and the
/// KL(plain || verify row) over plain's top 100 + one tail bucket, for each verify row on the common prefix.
/// Timing counts only the forward() / speculate() calls; the drafter's prompt pass (prime) is reported apart.
/// Exit status 1 on a difference, a decline or an error.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "lm_config.hpp"
#include "models/qwen3_5vl/qwen3_5vl_npu.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"

using clk = std::chrono::steady_clock;
static double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }
static constexpr int TOPN = 100;
static const int STOPS[2] = {248044, 248046};
static bool is_stop(int t) { return t == STOPS[0] || t == STOPS[1]; }

// plain's distribution at one step: the top 100 log-probabilities
struct top_lp { int id[TOPN]; double lp[TOPN]; };

template <class F>
static void log_softmax(F at, int n, std::vector<double>& out) {
    out.resize(n);
    double m = -1e300;
    for (int i = 0; i < n; i++) m = std::max(m, (double)at(i));
    double s = 0;
    for (int i = 0; i < n; i++) s += std::exp((double)at(i) - m);
    const double z = m + std::log(s);
    for (int i = 0; i < n; i++) out[i] = (double)at(i) - z;
}

static top_lp top100(const std::vector<double>& lp) {
    std::vector<int> idx(lp.size());
    for (size_t i = 0; i < idx.size(); i++) idx[i] = (int)i;
    std::partial_sort(idx.begin(), idx.begin() + TOPN, idx.end(), [&](int a, int b) { return lp[a] > lp[b]; });
    top_lp t;
    for (int i = 0; i < TOPN; i++) { t.id[i] = idx[i]; t.lp[i] = lp[idx[i]]; }
    return t;
}

// KL(ref || new) over ref's top 100 + the rest as one bucket
static double kld(const top_lp& ref, const std::vector<double>& lq) {
    double kl = 0, pr = 0, qr = 0;
    for (int i = 0; i < TOPN; i++) {
        const double p = std::exp(ref.lp[i]), q = lq[ref.id[i]];
        kl += p * (ref.lp[i] - q);
        pr += p;
        qr += std::exp(q);
    }
    const double pt = std::max(0.0, 1 - pr), qt = std::max(1e-30, 1 - qr);
    if (pt > 0) kl += pt * std::log(pt / qt);
    return kl;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s PKG_DIR DFLASH_PKG PROMPTS [--new N] [--skip S] [--only K] [--ctx C] [--pre K]\n", argv[0]);
        return 2;
    }
    const std::string pkg = argv[1], dpkg = argv[2];
    int n_new = 256, skip = 0, only = 0, ctx = 0, pre = 0;
    for (int i = 4; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--new")) n_new = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--skip")) skip = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--only")) only = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--ctx")) ctx = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--pre")) pre = std::atoi(argv[i + 1]);
    }
    struct prompt { std::string name; std::vector<int> ids; };
    std::vector<prompt> prompts;
    {
        std::ifstream f(argv[3]);
        for (std::string line; std::getline(f, line);) {
            std::istringstream ss(line);
            prompt p;
            int P = 0;
            if (!(ss >> p.name >> P)) continue;
            for (int x; (int)p.ids.size() < P && ss >> x;) p.ids.push_back(x);
            if ((int)p.ids.size() != P || P <= 0) continue;
            if (skip > 0) { skip--; continue; }
            prompts.push_back(std::move(p));
            if (only && (int)prompts.size() == only) break;
        }
    }
    if (prompts.empty()) { std::fprintf(stderr, "no prompts in %s\n", argv[3]); return 2; }
    if (!ctx) {
        size_t m = 0;
        for (const auto& p : prompts) m = std::max(m, p.ids.size());
        ctx = (int)((m + n_new + 64 + 1023) / 1024 * 1024);
    }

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
        cfg._json_config["draft_model_path"] = dpkg;
    }
    Q4NX q4nx(pkg);
    qwen3_5vl_npu e(cfg, &npu, ctx);
    e.load_weights(q4nx);
    std::printf("load %.2f s, ctx %d, speculation %s\n", since(t), ctx, e.supports_speculation() ? "yes" : "NO");
    if (!e.supports_speculation()) return 1;
    e.set_stop_tokens({STOPS[0], STOPS[1]});

    // E2E_REF_OUT=<file>: plain's tokens and top-100 rows (the prefill's, then each step's) per prompt; E2E_REF_IN=<file>:
    // KL(ref || plain) per row while plain's tokens match the reference's (an engine change against a reference run)
    struct ref_run { std::vector<int> toks; std::vector<top_lp> rows; };
    std::vector<std::pair<std::string, ref_run>> refs;
    const char* ref_out = std::getenv("E2E_REF_OUT");
    const char* ref_in = std::getenv("E2E_REF_IN");
    FILE* rf_out = ref_out ? std::fopen(ref_out, "w") : nullptr;
    if (ref_in) {
        std::ifstream f(ref_in);
        std::string name;
        size_t nt, nr;
        while (f >> name >> nt >> nr) {
            ref_run r;
            r.toks.resize(nt);
            for (auto& x : r.toks) f >> x;
            r.rows.resize(nr);
            for (auto& row : r.rows) for (int i = 0; i < TOPN; i++) f >> row.id[i] >> row.lp[i];
            refs.emplace_back(name, std::move(r));
        }
    }
    double rk_sum = 0, rk_max = 0;
    long rk_n = 0, rk_big = 0;

    double pl_tok = 0, pl_s = 0, sp_tok = 0, sp_s = 0, prime_s = 0, kl_sum = 0, kl_max = 0, tps_ratio = 0, pre_ms_sum = 0;
    long kl_n = 0, kl_big = 0;
    int bad = 0, declines = 0;
    std::vector<double> lp;
    for (const auto& pr : prompts) {
        const int P = (int)pr.ids.size();
        // ---- plain
        e.clear_context();
        std::vector<int> ids = pr.ids;
        t = clk::now();
        auto l = e.prefill(ids);
        std::printf("   prefill %d tok %.1f ms\n", P, 1e3 * since(t));
        const int V = (int)l.size();
        int tok = 0;
        for (int c = 1; c < V; c++) if (float(l[c]) > float(l[tok])) tok = c;
        const int tok0 = tok;
        std::vector<int> ptoks{tok};
        std::vector<top_lp> pref;
        // reference rows: row j (j = 0 the prefill's) counts while plain's tokens 0 .. j - 1 match the reference's
        const ref_run* rr = nullptr;
        for (const auto& r : refs) if (r.first == pr.name) rr = &r.second;
        std::vector<top_lp> rows_out;
        double rk_p = 0, rk_pm = 0;
        long rk_pn = 0;
        auto ref_row = [&](size_t j) {
            if (rf_out) rows_out.push_back(top100(lp));
            if (!rr || j >= rr->rows.size()) return;
            for (size_t i = 0; i < j; i++) if (i >= rr->toks.size() || rr->toks[i] != ptoks[i]) return;
            const double k = kld(rr->rows[j], lp);
            rk_p += k; rk_pm = std::max(rk_pm, k); rk_pn++;
            rk_sum += k; rk_max = std::max(rk_max, k); rk_n++; rk_big += k > 0.01;
        };
        log_softmax([&](int c) { return float(l[c]); }, V, lp);
        ref_row(0);
        double ps = 0;
        while ((int)ptoks.size() <= n_new && !is_stop(tok)) {
            t = clk::now();
            auto lf = e.forward(tok);
            ps += since(t);
            log_softmax([&](int c) { return float(lf[c]); }, V, lp);
            pref.push_back(top100(lp));
            ref_row(ptoks.size());
            tok = pref.back().id[0];
            ptoks.push_back(tok);
        }
        const int pn = (int)ptoks.size() - 1;
        if (rr) {
            size_t same = 0;
            while (same < ptoks.size() && same < rr->toks.size() && ptoks[same] == rr->toks[same]) same++;
            std::printf("   ref: KLD mean %.6f max %.5f (%ld rows), tokens same %zu / %zu\n",
                        rk_pn ? rk_p / rk_pn : 0.0, rk_pm, rk_pn, same, ptoks.size());
        }
        if (rf_out) {
            std::fprintf(rf_out, "%s %zu %zu\n", pr.name.c_str(), ptoks.size(), rows_out.size());
            for (int x : ptoks) std::fprintf(rf_out, "%d ", x);
            std::fprintf(rf_out, "\n");
            for (const auto& row : rows_out) {
                for (int i = 0; i < TOPN; i++) std::fprintf(rf_out, "%d %.9g ", row.id[i], row.lp[i]);
                std::fprintf(rf_out, "\n");
            }
        }

        // ---- speculation
        e.clear_context();
        const int split = (pre > 0 && pre < P) ? P - pre : P;
        ids.assign(pr.ids.begin(), pr.ids.begin() + split);
        auto ls = e.prefill(ids);
        double pre_ms = 0;
        if (split < P) {
            ids.assign(pr.ids.begin() + split, pr.ids.end());
            t = clk::now();
            ls = e.prefill(ids);
            pre_ms = 1e3 * since(t);
            pre_ms_sum += pre_ms;
        }
        if (const char* ck = std::getenv("E2E_CKPT")) {
            // as flm does after every prompt; E2E_CKPT=sleep: the same pause without it (a timing probe)
            if (!std::strcmp(ck, "sleep")) std::this_thread::sleep_for(std::chrono::milliseconds(40));
            else e.checkpoint();
        }
        tok = 0;
        for (int c = 1; c < V; c++) if (float(ls[c]) > float(ls[tok])) tok = c;
        if (tok != tok0) std::printf("   split prefill: first token %d, plain %d\n", tok, tok0);
        std::vector<int> stoks{tok0};
        tok = tok0;
        double ss = 0, prime = 0, pkl = 0, pkmax = 0;
        long pkn = 0;
        int cycles = 0, dec = 0, diff = -1;
        std::string trace;   // tokens per speculate() call, '.' for a declined step
        while ((int)stoks.size() <= n_new && !is_stop(tok)) {
            t = clk::now();
            std::vector<int> out = e.speculate(tok, 7);
            const double dt = since(t);
            trace += out.empty() ? '.' : (char)('0' + std::min<size_t>(out.size(), 9));
            if (out.empty()) {
                dec++;
                t = clk::now();
                auto lf = e.forward(tok);
                ss += since(t);
                int a = 0;
                for (int c = 1; c < V; c++) if (float(lf[c]) > float(lf[a])) a = c;
                out.push_back(a);
            } else {
                const double pu = e.last_speculation_prime_us() / 1e6;
                prime += pu;
                ss += dt - pu;
                cycles++;
                int rows = 0, vv = 0;
                const float* lg = e.last_speculation_logits(rows, vv);
                const int g = (int)stoks.size() - 1;   // row j stands where plain's step g + j does
                for (int j = 0; j < rows && lg; j++) {
                    if (diff >= 0 || g + j >= (int)pref.size()) break;
                    log_softmax([&](int c) { return lg[(size_t)j * vv + c]; }, vv, lp);
                    const double k = kld(pref[g + j], lp);
                    pkl += k; pkn++; pkmax = std::max(pkmax, k);
                    kl_big += k > 0.01;
                    if (out[j] != ptoks[g + j + 1]) break;
                }
            }
            for (int x : out) {
                const int i = (int)stoks.size();
                stoks.push_back(x);
                if (diff < 0 && (i >= (int)ptoks.size() || ptoks[i] != x)) diff = i;
                if (is_stop(x)) break;
            }
            tok = stoks.back();
        }
        const int sn = (int)stoks.size() - 1;
        const double ptps = pn / std::max(1e-9, ps), stps = sn / std::max(1e-9, ss);
        std::printf("%-16s P %5d | plain %4d tok %6.2f tok/s | spec %4d tok %6.2f tok/s, %3d cycles, %.2f tok/cycle, x%.3f | prime %.1f ms | "
                    "KLD mean %.5f max %.5f (%ld rows) | %s%s%s\n",
                    pr.name.c_str(), P, pn, ptps, sn, stps, cycles, cycles ? (double)(sn - dec) / cycles : 0.0, stps / ptps, 1e3 * prime,
                    pkn ? pkl / pkn : 0.0, pkmax, pkn, diff < 0 ? "== plain" : ("DIFF at " + std::to_string(diff)).c_str(),
                    dec ? (" " + std::to_string(dec) + " DECLINED").c_str() : "",
                    pre_ms > 0 ? (" | pre " + std::to_string(pre) + " tok " + std::to_string(pre_ms) + " ms").c_str() : "");
        std::printf("   trace %s\n", trace.c_str());
        if (diff >= 0) {
            const int g = diff - 1;
            if (g < (int)pref.size())
                std::printf("   plain step %d: top2 %d %.4f / %d %.4f (gap %.4f); spec chose %d\n", g, pref[g].id[0], pref[g].lp[0], pref[g].id[1],
                            pref[g].lp[1], pref[g].lp[0] - pref[g].lp[1], stoks[diff]);
        }
        std::fflush(stdout);
        bad += diff >= 0;
        declines += dec;
        pl_tok += pn; pl_s += ps; sp_tok += sn; sp_s += ss; prime_s += prime;
        kl_sum += pkl; kl_n += pkn; kl_max = std::max(kl_max, pkmax);
        tps_ratio += stps / ptps;
    }
    std::printf("%s", e.speculation_timing().c_str());
    const double n = (double)prompts.size();
    std::printf("SUMMARY %zu prompts: plain %.0f tok %.2f tok/s pooled | spec %.0f tok %.2f tok/s pooled (x%.3f), mean ratio x%.3f | prime %.1f ms total | "
                "KLD mean %.6f max %.5f over %ld rows (%ld > 0.01) | %d differ, %d declines\n",
                prompts.size(), pl_tok, pl_tok / pl_s, sp_tok, sp_tok / sp_s, (sp_tok / sp_s) / (pl_tok / pl_s), tps_ratio / n, 1e3 * prime_s,
                kl_n ? kl_sum / kl_n : 0.0, kl_max, kl_n, kl_big, bad, declines);
    if (pre > 0) std::printf("split prefill of the last %d tokens: %.1f ms mean\n", pre, pre_ms_sum / std::max<size_t>(1, prompts.size()));
    if (ref_in) std::printf("REF KLD mean %.6f max %.5f over %ld rows (%ld > 0.01)\n", rk_n ? rk_sum / rk_n : 0.0, rk_max, rk_n, rk_big);
    if (rf_out) std::fclose(rf_out);
    return bad || declines ? 1 : 0;
}
