// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Majorana-1 (26B / 1.716 bpw) + DFlash2 (452 MB) NPU Speculative Decoding Runner
// Runs DFlash2 drafter (5 layers + attention + pruned Q4_K lm_head) on the XDNA 2 NPU
// and batched T=8 verification on Zen 5 AVX-512 (with paged INT8/Q84 KV cache).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../inkling2_host.hpp"
#include "../speculate/dflash2_draft.hpp"
#include "../speculate/dflash2_matmul.hpp"

using namespace inkling2_host;
using clk = std::chrono::steady_clock;

static double since(clk::time_point t) {
    return std::chrono::duration<double>(clk::now() - t).count();
}

static int argmax(const float* l, int n) {
    int a = 0;
    for (int i = 1; i < n; i++)
        if (l[i] > l[a]) a = i;
    return a;
}

static void read_mem_mb(double& rss_mb, double& hwm_mb) {
    rss_mb = hwm_mb = 0.0;
#ifdef __linux__
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        long kb = 0;
        if (line.rfind("VmRSS:", 0) == 0 && std::sscanf(line.c_str(), "VmRSS: %ld kB", &kb) == 1)
            rss_mb = (double)kb / 1024.0;
        if (line.rfind("VmHWM:", 0) == 0 && std::sscanf(line.c_str(), "VmHWM: %ld kB", &kb) == 1)
            hwm_mb = (double)kb / 1024.0;
    }
#endif
}

int main(int argc, char** argv) {
    std::string model_dir;
    std::string dflash_dir;
    std::string xclbin;
    std::string ids_str;
    int max_new = 220;
    int ctx = 262144;
    int eos_id = 200006;
    int depth = 7;
    int threads = 6;
    bool use_npu = true;
    bool use_pruned_vocab = true;
    bool verify_greedy = false;
    kv_fmt kv = kv_fmt::int8;
    const char* kv_name = "int8";

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--dflash") && i + 1 < argc) dflash_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--xclbin") && i + 1 < argc) xclbin = argv[++i];
        else if (!std::strcmp(argv[i], "--ids") && i + 1 < argc) ids_str = argv[++i];
        else if (!std::strcmp(argv[i], "--max-new") && i + 1 < argc) max_new = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--eos") && i + 1 < argc) eos_id = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--depth") && i + 1 < argc) depth = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--no-npu")) use_npu = false;
        else if (!std::strcmp(argv[i], "--no-pruned-vocab")) use_pruned_vocab = false;
        else if (!std::strcmp(argv[i], "--verify-greedy")) verify_greedy = true;
        else if (!std::strcmp(argv[i], "--kv") && i + 1 < argc) {
            kv_name = argv[++i];
            if (!std::strcmp(kv_name, "bf16")) kv = kv_fmt::bf16;
            else if (!std::strcmp(kv_name, "int8")) kv = kv_fmt::int8;
            else if (!std::strcmp(kv_name, "q84") || !std::strcmp(kv_name, "q8k_q4v")) kv = kv_fmt::q8k_q4v;
            else { std::fprintf(stderr, "Unknown --kv %s\n", kv_name); return 2; }
        }
    }
    if (model_dir.empty() || dflash_dir.empty() || ids_str.empty()) {
        std::fprintf(stderr, "Usage: %s --model <Majorana-1 dir> --dflash <DFlash2 dir> --ids \"1,2,3\" [--xclbin <dflash2.xclbin>] [--max-new N] [--ctx N] [--kv int8|q84|bf16] [--verify-greedy] [--no-npu]\n", argv[0]);
        return 2;
    }
    if (xclbin.empty()) use_npu = false;

#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif

    std::vector<int> prompt;
    {
        std::stringstream ss(ids_str);
        std::string item;
        while (std::getline(ss, item, ','))
            if (!item.empty()) prompt.push_back(std::stoi(item));
    }

    auto t0 = clk::now();
    model m;
    m.load_majorana1(model_dir);
    m.set_kv_fmt(kv);
    m.set_max_length(std::max(ctx, (int)prompt.size() + max_new + 64));

    dflash2::drafter dr;
    dr.load(dflash_dir);

    if (use_pruned_vocab) {
        const std::string vf = dflash_dir + "/draft_vocab.txt";
        std::vector<int> ids;
        std::ifstream f(vf);
        for (int id; f >> id;)
            if (id >= 0 && id < VOCAB) ids.push_back(id);
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        // Pad down/up to a multiple of 32 as required by set_vocab
        while (ids.size() % 32 != 0) ids.pop_back();
        if (!ids.empty()) {
            auto tv = clk::now();
            auto row_fn = [&](int id, float* dst) { decode_lm_head_row(m.w(), id, dst); };
            dr.set_vocab(ids, row_fn, true /* q4_k */);
            std::fprintf(stderr, "[dflash2] pruned head: %zu rows (Q4_K) built in %.2f s\n", ids.size(), since(tv));
        }
    }

    std::unique_ptr<flm_rt::device> xdev;
    std::unique_ptr<npu_xclbin_manager> npu_mgr;
    std::unique_ptr<dflash2::npu_matmul> npu_mm;
    if (use_npu) {
        try {
            auto tn = clk::now();
            xdev = std::make_unique<flm_rt::device>(0);
            npu_mgr = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, xdev.get(), false);
            npu_mm = std::make_unique<dflash2::npu_matmul>(npu_mgr.get(), xclbin);
            dr.set_backend(npu_mm.get());
            std::fprintf(stderr, "[dflash2] NPU drafter ready (%s) in %.2f s\n", xclbin.c_str(), since(tn));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[dflash2] NPU init failed (%s), falling back to host drafter\n", e.what());
            npu_mm.reset();
            npu_mgr.reset();
            xdev.reset();
        }
    }

    tap_sink taps;
    taps.resize(std::max(4096, (int)prompt.size() + max_new + 64));
    m.set_tap_sink(&taps);

    double rss0, hwm0;
    read_mem_mb(rss0, hwm0);
    std::fprintf(stderr, "[majorana1+dflash2] total load: %.2f s | kv=%s ctx=%d | RSS=%.1f MB HWM=%.1f MB\n",
                 since(t0), kv_name, m.max_length(), rss0, hwm0);

    // Prefill
    std::vector<float> logits(VOCAB);
    auto tp = clk::now();
    m.run(prompt.data(), (int)prompt.size(), logits.data());
    const double t_pre = since(tp);
    std::fprintf(stderr, "[majorana1+dflash2] prefill: %zu tok in %.2f s (%.2f tok/s)\n",
                 prompt.size(), t_pre, prompt.size() / std::max(t_pre, 1e-9));

    const int first_tok = argmax(logits.data(), VOCAB);
    std::vector<int> plain;

    if (verify_greedy) {
        // Save prompt state (conv + SWA rings; global KV rows up to P stay intact)
        std::vector<u8> fixed0(model::fixed_bytes());
        m.save_fixed(fixed0.data());
        int tok = first_tok;
        auto tg = clk::now();
        int gsteps = 0;
        for (int i = 0; i < max_new; ++i) {
            plain.push_back(tok);
            if (tok == eos_id || i + 1 == max_new) break;
            m.run(&tok, 1, logits.data());
            tok = argmax(logits.data(), VOCAB);
            gsteps++;
        }
        const double td = since(tg);
        std::fprintf(stderr, "[plain greedy] %d tok (%d steps) in %.2f s (%.1f ms/tok, %.2f tok/s)\n",
                     (int)plain.size(), gsteps, td, gsteps ? 1e3 * td / gsteps : 0.0, gsteps ? gsteps / td : 0.0);
        // Restore to prompt end
        m.load_fixed(fixed0.data(), (int)prompt.size());
        taps.truncate((int)prompt.size());
        dr.reset();
    }

    // Speculative decoding loop!
    std::vector<float> mask_emb(D), anchor_emb(D);
    embed_token(m.w(), 200056, mask_emb.data());
    auto lmf = [&](const float* hn, int T, float* out) { lm_head_raw(m.w(), hn, T, out); };

    const int TAPROW = NTAP * D;
    const size_t cf = m.conv_floats();
    std::vector<float> convs(cf * 9);
    std::vector<float> vlog((size_t)8 * VOCAB);
    std::vector<float> tbuf;

    std::vector<int> out;
    int tok = first_tok;
    out.push_back(tok);

    double t_ext = 0, t_draft = 0, t_ver = 0;
    int cycles = 0, accepted_total = 0;
    bool hit_eos = (tok == eos_id);
    if (npu_mm) npu_mm->reset_stats();

    auto ts = clk::now();
    while (!hit_eos && (int)out.size() < max_new) {
        const int pos = m.position();

        // 1. Extend drafter context with new target taps
        auto t1 = clk::now();
        const int have = dr.context_length();
        const int from = std::max(have, taps.lo);
        const int n_ext = pos - from;
        if (n_ext > 0) {
            tbuf.resize((size_t)n_ext * TAPROW);
            for (int i = 0; i < n_ext; ++i)
                std::memcpy(&tbuf[(size_t)i * TAPROW], taps.row(from + i), TAPROW * sizeof(float));
            dr.extend(from, n_ext, tbuf.data());
        }
        t_ext += since(t1);

        // 2. Draft 7 tokens on NPU XDNA 2 (or host fallback)
        t1 = clk::now();
        embed_token(m.w(), tok, anchor_emb.data());
        int blk[8];
        blk[0] = tok;
        dr.draft(pos, tok, anchor_emb.data(), mask_emb.data(), lmf, blk + 1);
        t_draft += since(t1);

        // 3. Batched T=(depth+1) verification on Majorana-1 Zen 5 AVX-512!
        const int vt = std::clamp(depth + 1, 2, 8);
        t1 = clk::now();
        m.run_verify(blk, vt, vlog.data(), convs.data());
        t_ver += since(t1);

        // 4. Greedy acceptance + exact rollback
        int k = 0;
        while (k < depth && argmax(vlog.data() + (size_t)k * VOCAB, VOCAB) == blk[k + 1]) k++;
        const int bonus = argmax(vlog.data() + (size_t)k * VOCAB, VOCAB);

        for (int j = 1; j <= k && (int)out.size() < max_new; ++j) {
            out.push_back(blk[j]);
            if (blk[j] == eos_id) { hit_eos = true; break; }
        }
        if (!hit_eos && (int)out.size() < max_new) {
            out.push_back(bonus);
            if (bonus == eos_id) hit_eos = true;
        }

        // Keep positions 0..k (k + 1 tokens)
        m.load_conv(convs.data() + cf * (k + 1));
        m.set_position(pos + k + 1);
        taps.truncate(pos + k + 1);
        tok = bonus;
        accepted_total += (k + 1);
        cycles++;
    }
    const double t_spec = since(ts);
    const int gen_steps = std::max(0, (int)out.size() - 1);

    // Emit token IDs to stdout
    for (size_t i = 0; i < out.size(); ++i) {
        std::printf("%d%s", out[i], (i + 1 < out.size()) ? "," : "");
    }
    std::printf("\n");

    double rss1, hwm1;
    read_mem_mb(rss1, hwm1);
    std::fprintf(stderr,
                 "[speculative] %d tok (%d steps) in %.2f s -> %.1f ms/tok (%.2f tok/s) | cycles=%d AL=%.2f\n",
                 (int)out.size(), gen_steps, t_spec,
                 gen_steps ? 1e3 * t_spec / gen_steps : 0.0,
                 gen_steps ? gen_steps / t_spec : 0.0,
                 cycles, cycles ? (double)accepted_total / cycles : 0.0);
    std::fprintf(stderr,
                 "  per cycle: extend=%.1f ms, draft(%s)=%.1f ms, verify8=%.1f ms | kv=%.1f MB | RSS=%.1f MB HWM=%.1f MB\n",
                 cycles ? 1e3 * t_ext / cycles : 0.0,
                 npu_mm ? "NPU" : "CPU",
                 cycles ? 1e3 * t_draft / cycles : 0.0,
                 cycles ? 1e3 * t_ver / cycles : 0.0,
                 (double)m.global_kv_bytes() / (1024.0 * 1024.0),
                 rss1, hwm1);

    if (verify_greedy && !plain.empty()) {
        int match = 0;
        const int lim = std::min((int)out.size(), (int)plain.size());
        while (match < lim && out[match] == plain[match]) match++;
        std::fprintf(stderr, "[parity] spec vs plain greedy: %d/%d tokens match%s\n",
                     match, lim, (match == lim) ? " (EXACT MATCH!)" : " (diverged)");
    }
    return 0;
}
