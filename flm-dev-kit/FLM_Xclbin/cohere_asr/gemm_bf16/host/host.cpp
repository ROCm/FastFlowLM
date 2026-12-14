// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// gemm_bf16 test: the bf16-in GEMM (build/xclbins/gemm_bf16.xclbin) against the current path, the engine's host bfp16 pack
// + audio_gemm.xclbin (bfp16_gemm) + host unpack (engine_path.hpp), on the Cohere encoder's product shapes.
//   ./run.exe [--shapes gu,down] [--M 1,438,512] [--big 1] [--exact 1] [--iters 10]
// Per shape and M:
//   plain    y from bf16 X on gemm_bf16 vs y from the host-packed X on audio_gemm: bit for bit (the cores round bf16 to bfp16
//            as the host encoder does), and both against an fp32 product of the bfp16 operands
//   exact_a  gemm_bf16's (the rest of X multiplied on the cores, one fp32 sum) vs the engine's (the rest as more rows, scaled
//            by 256, combined on the host), both against an fp32 product of bf16 X and the packed W
//   times    medians: current = pack + x sync + NPU + y sync + unpack (bf16 y -> fp32 C); new = fp32 -> bf16 X + x sync + NPU
//            + y sync (+ the same unpack, for an engine that keeps fp32 activations)
// A run that does not complete in 10 s leaves ~/.npu_suspect and holds the context 90 s (test_util.hpp guarded_run).

#include <boost/program_options.hpp>
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "test_util.hpp"
#include "engine_path.hpp"
#include "seq_gen.hpp"

namespace po = boost::program_options;
using clk = std::chrono::steady_clock;
using namespace cohere_test;

static double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

struct shape_t {
    const char* name;
    int K, N;
};
static const shape_t SHAPES[] = {{"sub_pw", 256, 256}, {"sub_out", 4096, 768}, {"gu", 768, 4608}, {"down", 2304, 768},
                                 {"qkv", 768, 2304},   {"o", 768, 768},        {"pw1", 768, 1536}, {"pw2", 768, 768}};

// the values the cores multiply for W: 8 x int8 mantissa x 2^(shared exponent - 133)
static void decode_rows(std::vector<float>& dst, const std::vector<float>& src, size_t rows, int K) {
    dst.resize(rows * K);
#pragma omp parallel for
    for (size_t r = 0; r < rows; r++)
        for (int k8 = 0; k8 < K / 8; k8++) {
            uint16_t v[8];
            for (int i = 0; i < 8; i++) v[i] = f2bf(src[r * K + 8 * k8 + i]);
            uint8_t blk[9];
            pack_bfp16::encode_block(blk, v);
            for (int i = 0; i < 8; i++) dst[r * K + 8 * k8 + i] = std::ldexp((float)(int8_t)blk[1 + i], (int)blk[0] - 133);
        }
}

// bf16(A B^T + bias), fp32 sums (the products of bf16 and bfp16 values are exact)
static void reference(std::vector<float>& C, const std::vector<float>& A, const std::vector<float>& B, const std::vector<float>& bias, int M,
                      int N, int K) {
    C.resize((size_t)M * N);
#pragma omp parallel for collapse(2)
    for (int r = 0; r < M; r++)
        for (int n = 0; n < N; n++) {
            const float* a = &A[(size_t)r * K];
            const float* b = &B[(size_t)n * K];
            float s = 0;
            for (int k = 0; k < K; k++) s += a[k] * b[k];
            C[(size_t)r * N + n] = rbf(s + bias[n]);
        }
}

struct stats_t {
    double rel = 0, max_abs = 0, exact = 0;
};
static stats_t versus(const std::vector<float>& got, const std::vector<float>& ref) {
    stats_t s;
    double se = 0, sr = 0;
    size_t eq = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        const double d = (double)got[i] - ref[i];
        se += d * d;
        sr += (double)ref[i] * ref[i];
        s.max_abs = std::max(s.max_abs, std::fabs(d));
        eq += got[i] == ref[i];
    }
    s.rel = std::sqrt(se / std::max(sr, 1e-30));
    s.exact = 100.0 * eq / std::max<size_t>(ref.size(), 1);
    return s;
}

struct times_t {
    std::vector<double> pack, sx, npu, sy, unpack;
    void add(double p, double x, double n, double y, double u) {
        pack.push_back(p);
        sx.push_back(x);
        npu.push_back(n);
        sy.push_back(y);
        unpack.push_back(u);
    }
};

int main(int argc, char** argv) {
    std::string shapes_arg, m_arg, xclbin, xclbin_old;
    uint32_t iters, big, exact, seed, threads, diag;
    po::options_description desc("gemm_bf16 test");
    desc.add_options()("help,h", "help")
        ("shapes", po::value<std::string>(&shapes_arg)->default_value("sub_pw,sub_out,gu,down,qkv,o,pw1,pw2"), "products")
        ("M", po::value<std::string>(&m_arg)->default_value("1,438,512"), "rows")
        ("big", po::value<uint32_t>(&big)->default_value(1), "1: also the multi-call / multi-round cases")
        ("exact", po::value<uint32_t>(&exact)->default_value(1), "1: also exact_a")
        ("iters", po::value<uint32_t>(&iters)->default_value(10), "timed repeats")
        ("diag", po::value<uint32_t>(&diag)->default_value(0), "1: W = I (K = N), y = the cores' bfp16 x, compared with the host encoder's")
        ("seed", po::value<uint32_t>(&seed)->default_value(0), "rng seed")
        ("threads", po::value<uint32_t>(&threads)->default_value(8), "host threads (the engine: half the logical CPUs)")
        ("xclbin", po::value<std::string>(&xclbin)->default_value("build/xclbins/gemm_bf16.xclbin"), "the bf16-in GEMM")
        ("xclbin_old", po::value<std::string>(&xclbin_old)->default_value("../../bfp16_gemm/build/xclbins/gemm.xclbin"),
         "the current GEMM (bfp16_gemm)");
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    if (vm.count("help")) { std::cout << desc << "\n"; return 0; }

    std::vector<std::pair<shape_t, int>> cases;
    {
        std::vector<int> ms;
        std::stringstream ss(m_arg);
        for (std::string t; std::getline(ss, t, ',');) ms.push_back(std::stoi(t));
        std::stringstream sh(shapes_arg);
        for (std::string t; std::getline(sh, t, ',');)
            for (const auto& s : SHAPES)
                if (t == s.name) {
                    for (int m : ms) cases.push_back({s, m});
                    if (big) cases.push_back({s, std::string(s.name) == "sub_pw" ? 17500 : 4380});
                }
    }

    omp_set_num_threads(threads);
    xrt::device device(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &device, false);
    npu_app_manager* old_mgr = mgr.register_xclbin(xclbin_old);
    npu_app_manager* new_mgr = mgr.register_xclbin(xclbin);
    npu_app io = new_mgr->create_app();

    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::unique_ptr<npu_app>> old_apps;
    auto old_app = [&](uint32_t R, uint32_t KC, uint32_t NB) -> npu_app& {
        auto key = std::make_tuple(R, KC, NB);
        auto it = old_apps.find(key);
        if (it != old_apps.end()) return *it->second;
        auto app = std::make_unique<npu_app>(old_mgr->create_app());
        bfp16_gemm::call_t call{R, KC, NB, NB * bfp16_gemm::BLOCK_COLS, 0};
        bfp16_gemm::gen_gemm(app->seq(), call);
        return *old_apps.emplace(key, std::move(app)).first->second;
    };
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, bool, size_t, size_t>, std::unique_ptr<npu_app>> new_apps;
    auto new_app = [&](uint32_t R, uint32_t KC, uint32_t N, bool ex, int m0, uint32_t ldx, uint32_t ldy) -> npu_app& {
        auto key = std::make_tuple(R, KC, N, ldx, ex, (size_t)m0 * ldx, (size_t)m0 * ldy);
        auto it = new_apps.find(key);
        if (it != new_apps.end()) return *it->second;
        auto app = std::make_unique<npu_app>(new_mgr->create_app());
        gemm_bf16::call_t call{R, KC, (N + 1023) / 1024, N, ldx, ldy};
        call.exact_a = ex;
        call.x_elems = (size_t)m0 * ldx;
        call.y_elems = (size_t)m0 * ldy;
        gemm_bf16::gen_gemm(app->seq(), call);
        return *new_apps.emplace(key, std::move(app)).first->second;
    };
    auto run = [&](npu_app& app, buffer<u16>& y, buffer<u8>& x, buffer<u8>& w, const char* what) {
        xrt::run r = app.create_run(y, x, w);
        if (!guarded_run(r, what)) std::exit(3);
    };

    std::printf("plain: y bits differing from the current kernel on x rounded the cores' way / NaN; y differing from the engine's\n"
                "       path (its encoder saturates where the cores renormalize); rel L2 vs bf16 X times packed W, new / engine\n"
                "exact_a: rel L2 / %% bit-exact vs bf16 X times packed W, new | engine | NPU ms new, engine; times: medians, ms per product\n");
    std::printf("%-7s %5s %5s %5s | %-30s | %-39s | %-31s | %s\n", "shape", "M", "K", "N", "plain: hw/nan eng rel new/eng",
                "exact_a: new | engine | npu new eng", "engine: pack xs npu ys unpack", "new: cvt xs npu ys (unpack)", "");
    int failures = 0;
    std::mt19937 rng(seed);
    for (const auto& [S, M] : cases) {
        const int K = S.K, N = S.N, KC = K / 128, n_pad = (N + 1023) / 1024 * 1024, NB = n_pad / 1024;
        const bool stream = KC > (int)bfp16_gemm::KC_SINGLE;
        // operands: bf16 values; x of mixed magnitudes (2^-8 .. 2^3) with a few large channels on some rows
        std::vector<float> X((size_t)M * K), W((size_t)N * K), bias(N);
        {
            std::normal_distribution<float> nd(0.f, 1.f);
            std::uniform_int_distribution<int> ed(-8, 3), od(0, 99);
            for (int r = 0; r < M; r++) {
                const bool loud = od(rng) < 3;
                for (int k = 0; k < K; k++) {
                    float v = nd(rng) * std::ldexp(1.f, ed(rng));
                    if (loud && k % 97 == 13) v = (nd(rng) > 0 ? 1 : -1) * 800.f;
                    X[(size_t)r * K + k] = rbf(v);
                }
            }
            for (auto& v : W) v = rbf(nd(rng) * 0.03f);
            for (auto& v : bias) v = rbf(nd(rng) * 0.5f);
            if (diag) {
                std::fill(W.begin(), W.end(), 0.f);
                std::fill(bias.begin(), bias.end(), 0.f);
                for (int n = 0; n < std::min(N, K); n++) W[(size_t)n * K + n] = 1.f;
            }
        }
        buffer<u8> bw = io.create_bo_buffer<u8>(gemm_bf16::w_bytes(n_pad, K));
        engine_path::pack_w(bw.data(), W.data(), bias.data(), N, K, n_pad, K);
        bw.sync_to_device();

        // --- current path (engine_path): per call, pack rows (and their rest), run, unpack
        auto current = [&](bool split, std::vector<float>& C, times_t* tm, bool hw = false) {
            const int parts = split ? 2 : 1;
            const int cap = (int)(stream ? std::min(bfp16_gemm::MAX_ROUNDS, bfp16_gemm::MAX_QUEUE_REPEAT / KC) : bfp16_gemm::MAX_ROUNDS) * 256 / parts;
            const int calls = (M + cap - 1) / cap;
            const int per = ((M + calls - 1) / calls + 15) / 16 * 16;
            static buffer<u8> bx;
            static buffer<u16> by;
            C.assign((size_t)M * N, 0.f);
            double tp = 0, tx = 0, tn = 0, ty = 0, tu = 0;
            for (int m0 = 0; m0 < M; m0 += per) {
                const int rows = std::min(per, M - m0), rows16 = (rows + 15) / 16 * 16, R = (parts * rows16 + 255) / 256;
                const size_t xb = bfp16_gemm::x_bytes(rows16, K), xr = bfp16_gemm::x_bytes(R * 256, K), ye = (size_t)rows16 * n_pad;
                if (bx.size() < xr) bx = io.create_bo_buffer<u8>(xr);
                if (by.size() < (size_t)R * 256 * n_pad) by = io.create_bo_buffer<u16>((size_t)R * 256 * n_pad);
                npu_app& app = old_app(R, KC, NB);
                auto t0 = clk::now();
                if (hw) engine_path::pack_x_hw(bx.data(), X.data(), K, m0, rows, KC, threads);
                else engine_path::pack_x(bx.data(), split ? bx.data() + xb : nullptr, X.data(), K, m0, rows, KC, threads);
                std::memset(bx.data() + parts * xb, 0, xr - parts * xb);
                tp += ms_since(t0);
                t0 = clk::now();
                bx.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, xr, 0);
                tx += ms_since(t0);
                t0 = clk::now();
                run(app, by, bx, bw, "current");
                tn += ms_since(t0);
                t0 = clk::now();
                by.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, parts * ye * 2, 0);
                ty += ms_since(t0);
                t0 = clk::now();
                engine_path::unpack(by.data(), ye, n_pad, split, bias.data(), rows, N, C.data() + (size_t)m0 * N, threads);
                tu += ms_since(t0);
            }
            if (tm) tm->add(tp, tx, tn, ty, tu);
        };

        // --- new path: X as bf16 rows (pitch K), y dense (pitch N); calls of up to max_rounds rounds, 256-row aligned
        const int m256 = (M + 255) / 256 * 256;
        buffer<u8> bxn = io.create_bo_buffer<u8>((size_t)m256 * K * 2);
        buffer<u16> byn = io.create_bo_buffer<u16>((size_t)m256 * N);
        auto fresh = [&](bool ex, std::vector<float>& C, times_t* tm) {
            gemm_bf16::call_t probe{1, (uint32_t)KC, (uint32_t)NB, (uint32_t)N, (uint32_t)K, (uint32_t)N};
            const int cap = (int)gemm_bf16::max_rounds(probe) * 256;
            const int calls = (M + cap - 1) / cap;
            const int per = ((M + calls - 1) / calls + 255) / 256 * 256;
            auto t0 = clk::now();
            uint16_t* xb = (uint16_t*)bxn.data();
#pragma omp parallel for num_threads(threads)
            for (int r = 0; r < M; r++)
                for (int k = 0; k < K; k += 16)
                    _mm256_storeu_si256((__m256i*)(xb + (size_t)r * K + k), (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(&X[(size_t)r * K + k])));
            const double tp = ms_since(t0);
            t0 = clk::now();
            bxn.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, (size_t)m256 * K * 2, 0);
            const double tx = ms_since(t0);
            double tn = 0;
            for (int m0 = 0; m0 < M; m0 += per) {
                const int rows = std::min(per, M - m0), R = (rows + 255) / 256;
                npu_app& app = new_app(R, KC, N, ex, m0, K, N);
                t0 = clk::now();
                run(app, byn, bxn, bw, "gemm_bf16");
                tn += ms_since(t0);
            }
            t0 = clk::now();
            byn.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, (size_t)M * N * 2, 0);
            const double ty = ms_since(t0);
            t0 = clk::now();
            C.resize((size_t)M * N);
#pragma omp parallel for num_threads(threads)
            for (int r = 0; r < M; r++)
                for (int n = 0; n < N; n += 16)
                    _mm512_storeu_ps(&C[(size_t)r * N + n], engine_path::load_bf16(byn.data() + (size_t)r * N + n));
            const double tu = ms_since(t0);
            if (tm) tm->add(tp, tx, tn, ty, tu);
        };

        // plain: bit for bit against the current kernel on x packed the cores' way (encode_block_hw); the engine's own packing
        // differs where a block renormalizes (engine_path.hpp encode_block_hw): counted, and both measured against bf16 X W
        std::vector<float> c_old, c_hw, c_new, ref;
        std::fill(byn.data(), byn.data() + byn.size(), (uint16_t)0x7FC0);   // NaN: shows rows never written
        byn.sync_to_device();
        current(false, c_old, nullptr);
        current(false, c_hw, nullptr, true);
        fresh(false, c_new, nullptr);
        size_t diff = 0, diff_hw = 0, nan = 0;
        for (size_t i = 0; i < c_new.size(); i++) {
            uint32_t a, b, h;
            std::memcpy(&a, &c_new[i], 4);
            std::memcpy(&b, &c_old[i], 4);
            std::memcpy(&h, &c_hw[i], 4);
            diff += a != b;
            diff_hw += a != h;
            nan += !(c_new[i] == c_new[i]);
        }
        std::vector<float> xd, wd, tref;
        decode_rows(wd, W, N, K);
        decode_rows(xd, X, M, K);
        reference(tref, X, wd, bias, M, N, K);   // bf16 X times the packed W: what both roundings of X approximate
        const stats_t e_old = versus(c_old, tref), e_new = versus(c_new, tref);
        if (diag) {   // y = x as the cores rounded it; host: encode_block_hw
            int shown = 0;
            size_t bad = 0, bad127 = 0;
            for (int r = 0; r < M; r++)
                for (int k = 0; k < std::min(N, K); k++) {
                    uint16_t vb[8];
                    uint8_t blk[9];
                    for (int i = 0; i < 8; i++) vb[i] = f2bf(X[(size_t)r * K + k / 8 * 8 + i]);
                    engine_path::encode_block_hw(blk, vb);
                    const float h = rbf(std::ldexp((float)(int8_t)blk[1 + k % 8], (int)blk[0] - 133)), g = c_new[(size_t)r * N + k];
                    if (h == g) continue;
                    bad++;
                    const int k0 = k / 8 * 8;
                    uint16_t v[8];
                    for (int i = 0; i < 8; i++) v[i] = f2bf(X[(size_t)r * K + k0 + i]);
                    int mx = 0, im = 0;
                    for (int i = 0; i < 8; i++) if (((v[i] >> 7) & 0xFF) > mx) { mx = (v[i] >> 7) & 0xFF; im = i; }
                    bad127 += (v[im] & 0x7F) == 0x7F;
                    if (shown++ < 12) {
                        std::printf("  r %d k %d: x %.8g host %.8g npu %.8g | block:", r, k, X[(size_t)r * K + k], h, g);
                        for (int i = 0; i < 8; i++) std::printf(" %04x", v[i]);
                        std::printf("\n");
                    }
                }
            std::printf("diag: %zu of %zu values differ; %zu in blocks whose largest value has mantissa 0x7F\n", bad, (size_t)M * std::min(N, K), bad127);
        }
        reference(ref, xd, wd, bias, M, N, K);
        const bool plain_ok = diff_hw == 0 && nan == 0;
        failures += !plain_ok;
        // exact_a: both against bf16 X times the packed W
        std::string ex_txt = "-";
        bool ex_ok = true;
        if (exact) {
            std::vector<float> e_old, e_new;
            current(true, e_old, nullptr);
            fresh(true, e_new, nullptr);
            const stats_t so = versus(e_old, tref), sn = versus(e_new, tref);
            times_t xo, xn;   // npu and host times of each exact_a path
            current(true, e_old, nullptr);
            for (uint32_t i = 0; i < iters; i++) current(true, e_old, &xo);
            fresh(true, e_new, nullptr);
            for (uint32_t i = 0; i < iters; i++) fresh(true, e_new, &xn);
            char b[128];
            std::snprintf(b, sizeof b, "%.1e/%.0f%% | %.1e/%.0f%% | %5.2f %5.2f", sn.rel, sn.exact, so.rel, so.exact, median(xn.npu), median(xo.npu));
            ex_txt = b;
            ex_ok = sn.rel <= so.rel * 1.05 + 1e-4;   // no worse than the engine's
            failures += !ex_ok;
        }
        // times: each path's calls in a row (switching between the two xclbins' contexts costs milliseconds)
        times_t to, tn;
        current(false, c_old, nullptr);
        for (uint32_t i = 0; i < iters; i++) current(false, c_old, &to);
        fresh(false, c_new, nullptr);
        for (uint32_t i = 0; i < iters; i++) fresh(false, c_new, &tn);
        char a[160], b2[160], c3[96];
        std::snprintf(c3, sizeof c3, "%zu/%zu %.2f%% %.1e/%.1e", diff_hw, nan, 100.0 * diff / std::max<size_t>(c_new.size(), 1), e_new.rel, e_old.rel);
        std::snprintf(a, sizeof a, "%5.2f %5.2f %6.2f %5.2f %5.2f", median(to.pack), median(to.sx), median(to.npu), median(to.sy), median(to.unpack));
        std::snprintf(b2, sizeof b2, "%5.2f %5.2f %6.2f %5.2f (%5.2f)", median(tn.pack), median(tn.sx), median(tn.npu), median(tn.sy), median(tn.unpack));
        std::printf("%-7s %5d %5d %5d | %-30s | %-39s | %-31s | %s\n", S.name, M, K, N, c3, ex_txt.c_str(), a, b2,
                    plain_ok && ex_ok ? "ok" : "FAIL");
        std::fflush(stdout);
    }
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
