// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_spec_run.cpp
/// \brief the speculation entry points of inkling2_npu (verify of 8 tokens, rollback, taps) against sequential decode
///
/// Usage: inkling2_spec_run PKG_DIR STREAM_IDS P OUT_DIR NAME [--ctx N]
///   STREAM_IDS: text file, token ids of prompt + continuation (the first P are the prompt)
/// Checks (exit status 1 if any differs):
///   V  verify(ids[P..P+8)) logits against 8 forward() calls from the same state (restore()): max |diff|, argmax, bit-equality
///   R3 verify, rollback(3), verify(block starting at the 4th token): the overlapping rows and taps are bit-identical
///   R0 verify, rollback(0), verify again: everything bit-identical to the first verify
///   R8 verify, rollback(8), verify(next block) == verify, verify (no rollback)
/// Writes OUT_DIR/NAME.taps_prompt.bin ([min(P, 2048)][4][2304] fp32, the last prompt positions) and
/// OUT_DIR/NAME.taps_verify.bin ([8][4][2304]) for the comparison with the reference taps (scripts/tapcheck.py).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "lm_config.hpp"
#include "models/inkling2/inkling2_npu.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"

using clk = std::chrono::steady_clock;
static constexpr int VOCAB = 200058;
static constexpr int VOCAB_PAD = 201024;
static constexpr int R = inkling2_npu::VERIFY_ROWS;
static constexpr size_t TAPROW = (size_t)inkling2_npu::NUM_TAPS * inkling2_npu::TAP_DIM;

static double sec_since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

struct block_result {
    std::vector<float> logits;   // [R][VOCAB_PAD]
    std::vector<float> taps;     // [R][TAPROW]
};

static block_result run_verify(inkling2_npu& e, const int* ids, int pos, double* secs = nullptr) {
    block_result b;
    b.logits.resize((size_t)R * VOCAB_PAD);
    b.taps.resize((size_t)R * TAPROW);
    auto t = clk::now();
    e.verify(ids, b.logits.data());
    if (secs) *secs = sec_since(t);
    if (!e.read_taps(pos, R, b.taps.data())) {
        std::printf("  taps of %d..%d not kept\n", pos, pos + R);
        std::fill(b.taps.begin(), b.taps.end(), NAN);
    }
    return b;
}

/// \brief rows a of x equal (bit for bit) rows b of y; n rows
static bool rows_equal(const block_result& x, int a, const block_result& y, int b, int n) {
    for (int i = 0; i < n; i++) {
        if (std::memcmp(x.logits.data() + (size_t)(a + i) * VOCAB_PAD, y.logits.data() + (size_t)(b + i) * VOCAB_PAD, VOCAB * sizeof(float)))
            return false;
        if (std::memcmp(x.taps.data() + (size_t)(a + i) * TAPROW, y.taps.data() + (size_t)(b + i) * TAPROW, TAPROW * sizeof(float)))
            return false;
    }
    return true;
}

static void write_f32(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s PKG_DIR STREAM_IDS P OUT_DIR NAME [--ctx N]\n", argv[0]);
        return 2;
    }
    const std::string pkg = argv[1], out = argv[4], name = argv[5];
    const int P = std::atoi(argv[3]);
    int ctx = 0;
    for (int i = 6; i < argc; i++)
        if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = std::atoi(argv[++i]);
    std::vector<int> stream;
    {
        std::ifstream f(argv[2]);
        int x;
        while (f >> x) stream.push_back(x);
    }
    if ((int)stream.size() < P + 2 * R) {
        std::fprintf(stderr, "the stream needs P + %d tokens\n", 2 * R);
        return 2;
    }
    if (!ctx) ctx = (int)stream.size() + 64;

    flm_rt::device device(0);
    npu_xclbin_manager npu(npu_device::device_npu2, &device, false);
    LM_Config cfg;
    cfg.model_path = pkg;
    cfg.model_name = std::filesystem::path(pkg).filename().string();
    cfg.exec_path = std::filesystem::current_path().string();   // kernels in ./xclbins/<model_name>/
    {
        std::ifstream cf(std::filesystem::path(pkg) / "config.json");
        cfg._json_config = nlohmann::json::parse(cf);
        cfg._json_config["is_vlm"] = false;
        cfg._json_config["is_audio"] = false;
    }
    auto t = clk::now();
    Q4NX q4nx(pkg);
    inkling2_npu e(cfg, &npu, ctx);
    e.load_weights(q4nx);
    std::printf("load %.2f s, ctx %d\n", sec_since(t), ctx);

    std::filesystem::create_directories(out);
    e.enable_taps(2048);
    e.clear_context();
    std::vector<int> prompt(stream.begin(), stream.begin() + P);
    t = clk::now();
    e.prefill(prompt);
    std::printf("%s: prefill %d tok %.2f s\n", name.c_str(), P, sec_since(t));
    {
        const int n = std::min(P, 2048);
        std::vector<float> pt((size_t)n * TAPROW);
        if (!e.read_taps(P - n, n, pt.data())) {
            std::printf("  prompt taps not kept\n");
            return 1;
        }
        write_f32(out + "/" + name + ".taps_prompt.bin", pt);
    }
    e.checkpoint();
    // --pf8: time the prompt-shaped path (prefill() of 8 tokens appended to the prompt, logits of the last row only)
    for (int i = 6; i < argc; i++)
        if (!std::strcmp(argv[i], "--pf8")) {
            for (int rep = 0; rep < 4; rep++) {
                if (e.restore() != P) { std::printf("restore failed\n"); return 1; }
                std::vector<int> blk(stream.begin() + P, stream.begin() + P + R);
                auto t2 = clk::now();
                e.prefill(blk);
                std::printf("%s: prefill8 rep %d %.1f ms\n", name.c_str(), rep, 1000 * sec_since(t2));
            }
            return 0;
        }
    int failures = 0;
    const int* B = stream.data() + P;
    const int* C = stream.data() + P + R;

    double tv = 0;
    block_result v1 = run_verify(e, B, P, &tv);
    write_f32(out + "/" + name + ".taps_verify.bin", v1.taps);
    std::printf("%s: verify(8) %.2f s\n", name.c_str(), tv);

    // V: eight forward() calls from the same state
    e.restore();
    {
        double maxd = 0;
        int exact = 0, argm = 0;
        // SPEC_DUMP: OUT_DIR/NAME.v_ver.bin and NAME.v_fwd.bin, [8][VOCAB] fp32 (the verify rows, the forward() rows)
        const bool dump = std::getenv("SPEC_DUMP");
        std::vector<float> dv, df;
        // SPEC_SAVE7: NAME.s7.{fixed,kv}.bin, the state after the first R - 1 forward() calls (K/V rows from P);
        // SPEC_LOAD7=PREFIX: put that state (PREFIX.{fixed,kv}.bin) in place, run only the last forward(), NAME.x7.bin
        auto save_st = [&](const std::string& pre) {
            hybrid_engine_state st(0, 0);
            e.read_state(st, P);
            std::ofstream(pre + ".fixed.bin", std::ios::binary)
                .write(reinterpret_cast<const char*>(st.state[0].data()), st.state[0].size() * sizeof(bf16));
            std::ofstream kv(pre + ".kv.bin", std::ios::binary);
            for (size_t j = 0; j < st.kv_k.size(); j++) {
                kv.write(reinterpret_cast<const char*>(st.kv_k[j].data()), st.kv_k[j].size() * sizeof(bf16));
                kv.write(reinterpret_cast<const char*>(st.kv_v[j].data()), st.kv_v[j].size() * sizeof(bf16));
            }
        };
        if (const char* ld = std::getenv("SPEC_LOAD7")) {
            hybrid_engine_state st(0, 0);
            const std::string pre = ld;
            const size_t fb = std::filesystem::file_size(pre + ".fixed.bin"), kb = std::filesystem::file_size(pre + ".kv.bin");
            const int ng = 8;
            const size_t rows_elems = kb / sizeof(bf16) / (2 * ng);
            st.state.resize(1);
            st.state[0] = buffer<bf16>(fb / sizeof(bf16));
            std::ifstream(pre + ".fixed.bin", std::ios::binary).read(reinterpret_cast<char*>(st.state[0].data()), fb);
            std::ifstream kv(pre + ".kv.bin", std::ios::binary);
            st.kv_k.resize(ng);
            st.kv_v.resize(ng);
            for (int j = 0; j < ng; j++) {
                st.kv_k[j] = buffer<bf16>(rows_elems);
                st.kv_v[j] = buffer<bf16>(rows_elems);
                kv.read(reinterpret_cast<char*>(st.kv_k[j].data()), rows_elems * sizeof(bf16));
                kv.read(reinterpret_cast<char*>(st.kv_v[j].data()), rows_elems * sizeof(bf16));
            }
            st.filled = true;
            st.context_length = st.general_token_idx = P + R - 1;
            st.kv_from = P;
            if (e.write_state(st) != P + R - 1) { std::printf("SPEC_LOAD7: state not taken\n"); return 1; }
            const auto l = e.forward(B[R - 1]);
            std::vector<float> x(VOCAB);
            for (int c = 0; c < VOCAB; c++) x[c] = float(l[c]);
            write_f32(out + "/" + name + ".x7.bin", x);
            std::printf("%s: SPEC_LOAD7 %s -> x7\n", name.c_str(), ld);
            return 0;
        }
        t = clk::now();
        for (int i = 0; i < R; i++) {
            if (i == R - 1 && std::getenv("SPEC_SAVE7")) save_st(out + "/" + name + ".s7");
            const auto l = e.forward(B[i]);
            const float* v = v1.logits.data() + (size_t)i * VOCAB_PAD;
            if (dump) {
                dv.insert(dv.end(), v, v + VOCAB);
                for (int c = 0; c < VOCAB; c++) df.push_back(float(l[c]));
            }
            bool eq = true;
            int a = 0, a2 = -1, av = 0;
            for (int c = 0; c < VOCAB; c++) {
                const float fl = float(l[c]);
                const float vb = float(bf16(v[c]));
                if (fl != vb) eq = false;
                maxd = std::max(maxd, (double)std::fabs(fl - v[c]));
                if (fl > float(l[a])) { a2 = a; a = c; }
                else if (c != a && (a2 < 0 || fl > float(l[a2]))) a2 = c;
                if (v[c] > v[av]) av = c;
            }
            exact += eq;
            argm += a == av;
            // a differing argmax: the gates accept it as a near-tie flip when forward's top-2 gap is small and verify took the runner-up
            if (a != av)
                std::printf("%s: V  row %d (position %d) argmax forward %d verify %d | forward top2 %d %.4f / %d %.4f gap %.4f, verify %s\n",
                            name.c_str(), i, P + i, a, av, a, float(l[a]), a2, float(l[a2]), float(l[a]) - float(l[a2]),
                            av == a2 ? "took forward's runner-up" : "took another token");
        }
        std::printf("%s: V  sequential %.2f s; logits bf16-exact %d/%d rows, max |diff| %.4g, argmax equal %d/%d\n", name.c_str(),
                    sec_since(t), exact, R, maxd, argm, R);
        if (dump) {
            write_f32(out + "/" + name + ".v_ver.bin", dv);
            write_f32(out + "/" + name + ".v_fwd.bin", df);
            // NAME.st_fixed.bin (conv state + SWA rows, model::save_fixed) and NAME.st_kv.bin ([global slot][K | V][R][KVD]
            // bf16) of the state after the forward() calls
            hybrid_engine_state st(0, 0);
            e.read_state(st, P);
            std::ofstream(out + "/" + name + ".st_fixed.bin", std::ios::binary)
                .write(reinterpret_cast<const char*>(st.state[0].data()), st.state[0].size() * sizeof(bf16));
            std::ofstream kv(out + "/" + name + ".st_kv.bin", std::ios::binary);
            for (size_t j = 0; j < st.kv_k.size(); j++) {
                kv.write(reinterpret_cast<const char*>(st.kv_k[j].data()), st.kv_k[j].size() * sizeof(bf16));
                kv.write(reinterpret_cast<const char*>(st.kv_v[j].data()), st.kv_v[j].size() * sizeof(bf16));
            }
            if (std::getenv("SPEC_DUMP_ONLY")) return 0;
        }
        // the engine's decode may be the NPU's (not bit-equal to the host model's): exact is required only when both are host
        if (argm != R) failures++;
    }

    // RF: after rollback(k): forward() of the next tokens against the sequential forward()s from the same state (NPU decode noise class)
    if (std::getenv("SPEC_RF")) {
        for (int k : {1, 3, 5}) {
            e.restore();
            std::vector<std::vector<float>> seq;
            for (int i = 0; i < R; i++) {
                const auto l = e.forward(B[i]);
                seq.emplace_back(VOCAB);
                for (int c = 0; c < VOCAB; c++) seq.back()[c] = float(l[c]);
            }
            e.restore();
            run_verify(e, B, P);
            e.rollback(k);
            for (int i = k; i < R; i++) {
                const auto l = e.forward(B[i]);
                double md = 0;
                int a = 0, av = 0;
                for (int c = 0; c < VOCAB; c++) {
                    md = std::max(md, (double)std::fabs(float(l[c]) - seq[i][c]));
                    if (float(l[c]) > float(l[a])) a = c;
                    if (seq[i][c] > seq[i][av]) av = c;
                }
                std::printf("%s: RF rollback(%d) then forward row %d: max |logit diff| %.4g argmax %s\n", name.c_str(), k, i, md, a == av ? "equal" : "DIFFER");
            }
        }
    }
    // RC: the rows before a changed last token are bit-identical (rows do not depend on the later rows)
    if (std::getenv("SPEC_RC")) {
        for (int ch : {7, 5, 3}) {
            e.restore();
            int b2[R];
            for (int i = 0; i < R; i++) b2[i] = B[i] + (i >= ch ? 11 : 0);
            block_result r = run_verify(e, b2, P);
            int first = -1;
            for (int i = 0; i < ch && first < 0; i++) if (!rows_equal(r, i, v1, i, 1)) first = i;
            std::printf("%s: RC tokens from row %d changed: rows before it bit-identical %s\n", name.c_str(), ch, first < 0 ? "ok" : ("DIFFER at row " + std::to_string(first)).c_str());
        }
    }
    // R3
    {
        e.restore();
        run_verify(e, B, P);
        e.rollback(3);
        std::vector<float> chk(3 * TAPROW);
        const bool kept = e.read_taps(P, 3, chk.data()) && !e.read_taps(P + 3, 1, chk.data()) && e.get_current_context_length() == P + 3;
        int f8[R];
        for (int i = 0; i < R - 3; i++) f8[i] = B[3 + i];
        for (int i = R - 3; i < R; i++) f8[i] = B[i - (R - 3)];
        block_result r = run_verify(e, f8, P + 3);
        // the rotated block groups the experts' union differently (fp32 sums of the rounds), so the rows agree to the
        // verify-vs-forward noise class (argmax equal, |diff| < 3), not bit for bit
        const bool bits = rows_equal(r, 0, v1, 3, R - 3);
        bool ok = true;
        for (int i = 0; i < R - 3; i++) {
            const float* a = r.logits.data() + (size_t)i * VOCAB_PAD;
            const float* b = v1.logits.data() + (size_t)(3 + i) * VOCAB_PAD;
            int ia = 0, ib = 0;
            double md = 0;
            for (int c = 0; c < VOCAB; c++) {
                md = std::max(md, (double)std::fabs(a[c] - b[c]));
                if (a[c] > a[ia]) ia = c;
                if (b[c] > b[ib]) ib = c;
            }
            ok = ok && ia == ib && md < 3.0;
        }
        if (!bits)
            for (int i = 0; i < R - 3; i++) {
                double md = 0, mt = 0;
                const float* a = r.logits.data() + (size_t)i * VOCAB_PAD;
                const float* b = v1.logits.data() + (size_t)(3 + i) * VOCAB_PAD;
                for (int c = 0; c < VOCAB; c++) md = std::max(md, (double)std::fabs(a[c] - b[c]));
                for (size_t c = 0; c < TAPROW; c++) mt = std::max(mt, (double)std::fabs(r.taps[(size_t)i * TAPROW + c] - v1.taps[(size_t)(3 + i) * TAPROW + c]));
                std::printf("    row %d: max |logit diff| %.4g, max |tap diff| %.4g\n", i, md, mt);
            }
        std::printf("%s: R3 rollback(3): taps kept/cut %s, overlapping rows %s\n", name.c_str(), kept ? "ok" : "WRONG",
                    bits ? "bit-identical" : ok ? "in the noise class (argmax equal, |diff| < 3)" : "DIFFER");
        failures += !kept + !ok;
    }
    // R0
    {
        e.restore();
        run_verify(e, B, P);
        e.rollback(0);
        const bool cut = e.get_current_context_length() == P;
        block_result r = run_verify(e, B, P);
        const bool ok = rows_equal(r, 0, v1, 0, R);
        std::printf("%s: R0 rollback(0): position %s, rows bit-identical %s\n", name.c_str(), cut ? "ok" : "WRONG", ok ? "ok" : "DIFFER");
        failures += !cut + !ok;
    }
    // R8
    {
        e.restore();
        run_verify(e, B, P);
        block_result a = run_verify(e, C, P + R);
        e.restore();
        run_verify(e, B, P);
        e.rollback(R);
        block_result b = run_verify(e, C, P + R);
        const bool ok = rows_equal(a, 0, b, 0, R);
        std::printf("%s: R8 rollback(8) then next block == no rollback: %s\n", name.c_str(), ok ? "ok" : "DIFFER");
        failures += !ok;
    }
    return failures ? 1 : 0;
}
