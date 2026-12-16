// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// bfp16 GEMM test: random bf16 X / W / bias, packed to bfp16 on the host, Y = act(X W^T + b) on the NPU,
// checked against an fp32 product of the packed (decoded) operands, and timed.
//   ./run.exe --M 1024 --K 1024 --N 4096 [--act 1] [--iters 20]      (GLU=1 build: --glu 1 [--act 2])
// --act 2 (SwiGLU): the N columns are N / 2 gate / up pairs, interleaved per 128 (64 gate, then their 64 up); the NPU
// writes silu(gate) * up as the bfp16 x of a next product with K = N / 2, checked against exact silu(bf16 gate) * bf16 up.
// A run that does not complete in 10 s leaves ~/.npu_suspect (or $NPU_SUSPECT_FILE) and holds the
// hardware context 90 s, so the driver's job timeout can recover the device before the process exits.

#include <boost/program_options.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <thread>
#include <vector>
#include <omp.h>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "pack_bfp16.hpp"
#include "seq_gen.hpp"

namespace po = boost::program_options;
using namespace pack_bfp16;

// x: block (row / 16, kc), then [16 k tiles][2 row halves][8 rows][9 B]
static void pack_x(uint8_t* dst, const std::vector<uint16_t>& x, uint32_t M, uint32_t m_pad, uint32_t K) {
    const uint32_t KC = K / 128;
#pragma omp parallel for
    for (uint32_t r = 0; r < m_pad; r++)
        for (uint32_t k8 = 0; k8 < K / 8; k8++) {
            const uint32_t kc = k8 / 16, kt = k8 % 16;
            uint8_t* o = dst + (((size_t)(r / 16) * KC + kc) * bfp16_gemm::X_BLOCK_WORDS * 4) + kt * 144 + ((r % 16) / 8) * 72 + (r % 8) * 9;
            if (r < M) encode_block(o, &x[(size_t)r * K + 8 * k8]);
            else std::memset(o, 0, 9);
        }
}

// w: chunk (nb, column, kc, half) = [4 jp][16 k tiles][2][8 columns][9 B], then the half's 64 bf16 biases
static void pack_w(uint8_t* dst, const std::vector<uint16_t>& w, const std::vector<uint16_t>& bias, uint32_t N, uint32_t K) {
    const uint32_t KC = K / 128;
    const size_t half_bytes = bfp16_gemm::W_HALF_WORDS * 4;
#pragma omp parallel for
    for (uint32_t n = 0; n < N; n++) {
        const uint32_t nb = n / 1024, col = (n / 128) % 8, h = (n / 64) % 2, jp = (n / 16) % 4, j = (n / 8) % 2, c8 = n % 8;
        for (uint32_t kc = 0; kc < KC; kc++) {
            uint8_t* chunk = dst + ((((size_t)nb * 8 + col) * KC + kc) * 2 + h) * half_bytes;
            for (uint32_t kt = 0; kt < 16; kt++)
                encode_block(chunk + ((jp * 16 + kt) * 2 + j) * 72 + c8 * 9, &w[(size_t)n * K + kc * 128 + kt * 8]);
            std::memcpy(chunk + 9216 + 2 * (n % 64), &bias[n], 2);
        }
    }
}

// the values the cores multiply: 8 x int8 mantissa x 2^(shared exponent - 133)
static void decode_rows(std::vector<float>& dst, const std::vector<uint16_t>& src, size_t rows, uint32_t K) {
    dst.resize(rows * K);
#pragma omp parallel for
    for (size_t r = 0; r < rows; r++)
        for (uint32_t k8 = 0; k8 < K / 8; k8++) {
            uint8_t blk[9];
            encode_block(blk, &src[r * K + 8 * k8]);
            for (int i = 0; i < 8; i++) dst[r * K + 8 * k8 + i] = std::ldexp((float)(int8_t)blk[1 + i], (int)blk[0] - 133);
        }
}

static float bf16r(float v) { return bf16_to_f32(f32_to_bf16(v)); }

// getGeluBf16_nonLUT, step by step in bf16
static float gelu_bf16(float x) {
    const float x2 = bf16r(x * x), x3 = bf16r(x * x2), inner = bf16r(x + bf16r(x3 * bf16r(0.044715f)));
    const float t = bf16r(std::tanh(inner * bf16r(0.79788456f)));
    return bf16r(x * bf16r(0.5f * bf16r(t + 1.0f)));
}


// encode_block for 8 fp32 values (the core's accfloat -> bfp16 conversion): the same shifts on all 24 mantissa bits
static void encode_block_f32(uint8_t* out, const float* v) {
    uint32_t b[8];
    std::memcpy(b, v, 32);
    int ex[8], mx = 0;
    for (int i = 0; i < 8; i++) { ex[i] = (b[i] >> 23) & 0xFF; if (ex[i] > mx) mx = ex[i]; }
    out[0] = (uint8_t)mx;
    for (int i = 0; i < 8; i++) {
        int32_t mag = (int32_t)(b[i] & 0x7FFFFFu);
        if (ex[i]) mag |= 0x800000;
        const int32_t s = (b[i] & 0x80000000u) ? -mag : mag;
        int sh = 17 + mx - ex[i]; if (sh > 31) sh = 31;
        int32_t q = s >> sh;
        const int32_t rem = s - (int32_t)((uint32_t)q << sh), half = 1 << (sh - 1);
        if (rem > half || (rem == half && (q & 1))) q++;
        if (q > 127) q = 127;
        out[1 + i] = (uint8_t)(int8_t)q;
    }
}

static float decode_lane(const uint8_t* blk, int i) { return std::ldexp((float)(int8_t)blk[1 + i], (int)blk[0] - 133); }

int main(int argc, char** argv) {
    uint32_t M, K, N, act, glu, iters, seed, xcache, reuse, stream, hybrid, ytile, ydual;
    std::string xclbin;
    po::options_description desc("bfp16 GEMM test");
    desc.add_options()("help,h", "help")
        ("M", po::value<uint32_t>(&M)->default_value(256), "rows (padded to 256)")
        ("K", po::value<uint32_t>(&K)->default_value(1024), "inner size, multiple of 128 (above 3072 or with --stream: of 512)")
        ("stream", po::value<uint32_t>(&stream)->default_value(0), "1: stream the weights even if they fit")
        ("hybrid", po::value<uint32_t>(&hybrid)->default_value(1), "K <= 1536: 0 waits for the whole weight panel")
        ("N", po::value<uint32_t>(&N)->default_value(1024), "output columns, multiple of 1024")
        ("act", po::value<uint32_t>(&act)->default_value(0), "0 none, 1 GELU, 2 SwiGLU to bfp16 (needs --glu 1)")
        ("glu", po::value<uint32_t>(&glu)->default_value(0), "1: the xclbin is the GLU=1 build (host-programmed y out)")
        ("ytile", po::value<uint32_t>(&ytile)->default_value(0), "act 0 / 1: 1 writes y tiled per column (call_t::y_tiled)")
        ("ydual", po::value<uint32_t>(&ydual)->default_value(0), "GLU=1 build: 1 sends y on two memtile / shim channels")
        ("iters", po::value<uint32_t>(&iters)->default_value(1), "timed calls")
        ("seed", po::value<uint32_t>(&seed)->default_value(0), "rng seed")
        ("xcache", po::value<uint32_t>(&xcache)->default_value(1), "x read cache hint: 0 no, 1 normal, 2 aggressive")
        ("reuse", po::value<uint32_t>(&reuse)->default_value(0), "1: one run object, started again for every call")
        ("xclbin", po::value<std::string>(&xclbin)->default_value("build/xclbins/gemm.xclbin"), "xclbin");
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    if (vm.count("help")) { std::cout << desc << "\n"; return 0; }
    const uint32_t m_pad = (M + 255) / 256 * 256, R = m_pad / 256;
    bfp16_gemm::call_t call{R, K / 128, N / 1024, N, act};
    call.stream = stream != 0;
    call.hybrid = hybrid != 0;
    call.host_y_out = glu != 0;
    call.y_tiled = ytile != 0;
    call.y_dual = ydual != 0;
    const bool gx = act == 4, to_x = act == 2 || gx;   // act 2 / 4: y is the bfp16 x of a next product
    const uint32_t H = gx ? N : N / 2;   // its K
    if (to_x) call.ldx = H / 128 * bfp16_gemm::X_BLOCK_WORDS;
    const bool streamed = bfp16_gemm::streams(call);
    if (K % 128 || N % 1024 || R > bfp16_gemm::MAX_ROUNDS || act == 3 || act > 4 || (to_x && !glu) ||
        (streamed && (K % 512 || call.kc * R > bfp16_gemm::MAX_QUEUE_REPEAT))) {
        std::cerr << "unsupported shape\n";
        return 2;
    }
    std::printf("M %u (pad %u, %u rounds)  K %u  N %u  act %u  iters %u  weights %s\n", M, m_pad, R, K, N, act, iters,
                streamed ? "streamed" : bfp16_gemm::hybrids(call) ? "resident (hybrid)" : "resident");

    std::vector<uint16_t> x((size_t)M * K), w((size_t)N * K), bias(N);
    {
        std::mt19937 rng(seed);
        std::normal_distribution<float> dx(0.0f, 1.0f), dw(0.0f, 0.03f), db(0.0f, 0.5f);
        for (auto& v : x) v = f32_to_bf16(dx(rng));
        for (auto& v : w) v = f32_to_bf16(dw(rng));
        for (auto& v : bias) v = f32_to_bf16(db(rng));
    }

    xrt::device device(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &device, false);
    npu_app_manager* gemm_mgr = mgr.register_xclbin(xclbin);
    npu_app app = gemm_mgr->create_app();
    call.x_cache = xcache == 0 ? no_cache : xcache == 1 ? normal_cache : aggressive_cache;
    bfp16_gemm::gen_gemm(app.seq(), call);

    buffer<u8> bx = app.create_bo_buffer<u8>(bfp16_gemm::x_bytes(m_pad, K));
    buffer<u8> bw = app.create_bo_buffer<u8>(bfp16_gemm::w_bytes(N, K));
    buffer<u16> by = app.create_bo_buffer<u16>(to_x ? bfp16_gemm::x_bytes(m_pad, H) / 2 : (size_t)m_pad * N);
    pack_x(bx.data(), x, M, m_pad, K);
    pack_w(bw.data(), w, bias, N, K);
    // NaN (act 2 / 4: a 0xA5 pattern no block has): shows rows / columns never written
    std::fill(by.data(), by.data() + by.size(), to_x ? (uint16_t)0xA5A5 : (uint16_t)0x7FC0);
    bx.sync_to_device();
    bw.sync_to_device();
    by.sync_to_device();

    xrt::run kept = app.create_run(by, bx, bw);
    auto run_once = [&]() -> bool {
        xrt::run run = reuse ? kept : app.create_run(by, bx, bw);
        run.start();
        const ert_cmd_state st = run.wait(std::chrono::milliseconds(10000));
        if (st == ERT_CMD_STATE_COMPLETED) return true;
        const char* f = std::getenv("NPU_SUSPECT_FILE");
        const std::string path = f ? f : std::string(std::getenv("HOME")) + "/.npu_suspect";
        std::ofstream(path) << "bfp16_gemm run.exe: run state " << (int)st << " (M " << M << " K " << K << " N " << N << ")\n";
        std::cerr << "run did not complete (state " << (int)st << "); wrote " << path << ", holding the context 90 s\n";
        std::this_thread::sleep_for(std::chrono::seconds(90));
        return false;
    };

    std::vector<double> us;
    for (uint32_t i = 0; i < std::max(iters, 1u); i++) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!run_once()) return 3;
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    by.sync_from_device();

    // reference on the operands the cores see
    std::vector<float> xd, wd;
    decode_rows(xd, x, M, K);
    decode_rows(wd, w, N, K);
    auto dot = [&](uint32_t r, uint32_t n) {
        float acc = 0;
        const float* a = &xd[(size_t)r * K];
        const float* b = &wd[(size_t)n * K];
        for (uint32_t k = 0; k < K; k++) acc += a[k] * b[k];
        return acc;
    };
    std::sort(us.begin(), us.end());
    const double med = us[us.size() / 2];
    const double flop = 2.0 * m_pad * N * K;
    std::printf("NPU: min %.1f us  median %.1f us  -> %.2f TFLOPS (padded rows), %.2f (real rows)\n", us[0], med,
                flop / med * 1e-6, flop * M / m_pad / med * 1e-6);
    if (to_x) {
        // per 8 hidden channels of a row: exact silu(bf16 gate) * bf16 up (the core's inputs; its sigmoid has bf16 steps
        // and a hardware exp2, so it is not emulated bit for bit), encoded as the core does, vs the NPU's block; and
        // both against SwiGLU of the fp32 gate / up. act 4: exact GELU (tanh form) of the bf16 sum, and of the fp32 one.
        auto gelu = [](float v) { return v / (1.0f + std::exp(-1.5957691f * (v + 0.044715f * v * v * v))); };
        const uint8_t* yb = (const uint8_t*)by.data();
        const uint32_t KC2 = H / 128;
        size_t bad = 0, unwritten = 0, exact = 0;
        double se = 0, sr = 0, se_x = 0, se_e = 0, sr_x = 0, max_err = 0;
        // GLU_DUMP=<file>: per lane bf16 gate, bf16 up, NPU value, NPU block exponent - reference's, as float32
        const char* dump_path = std::getenv("GLU_DUMP");
        std::vector<float> dump(dump_path ? (size_t)M * H * 4 : 0);
#pragma omp parallel for reduction(+ : bad, unwritten, exact, se, sr, se_x, se_e, sr_x) reduction(max : max_err)
        for (uint32_t r = 0; r < M; r++)
            for (uint32_t h8 = 0; h8 < H / 8; h8++) {
                float emu[8], ideal[8], gb[8], ub[8];
                for (int i = 0; i < 8; i++) {
                    const uint32_t h = 8 * h8 + i;
                    if (gx) {
                        const float g = dot(r, h) + bf16_to_f32(bias[h]);
                        emu[i] = gelu(bf16r(g));
                        ideal[i] = gelu(g);
                        gb[i] = bf16r(g);
                        ub[i] = 1.0f;
                        continue;
                    }
                    const uint32_t ng = h / 64 * 128 + h % 64, nu = ng + 64;
                    const float g = dot(r, ng) + bf16_to_f32(bias[ng]), u = dot(r, nu) + bf16_to_f32(bias[nu]);
                    emu[i] = bf16r(g) / (1.0f + std::exp(-bf16r(g))) * bf16r(u);
                    ideal[i] = g / (1.0f + std::exp(-g)) * u;
                    gb[i] = bf16r(g);
                    ub[i] = bf16r(u);
                }
                uint8_t ref[9];
                encode_block_f32(ref, emu);
                const uint32_t kc = h8 / 16, kt = h8 % 16;
                const uint8_t* got = yb + ((size_t)(r / 16) * KC2 + kc) * bfp16_gemm::X_BLOCK_WORDS * 4 + kt * 144 +
                                     ((r % 16) / 8) * 72 + (r % 8) * 9;
                bool fill = true;
                for (int i = 0; i < 9; i++) fill = fill && got[i] == 0xA5;
                if (fill) { unwritten++; continue; }
                if (std::memcmp(ref, got, 9) == 0) exact++;
                const double step = std::ldexp(1.0, (int)got[0] - 133);
                for (int i = 0; i < 8; i++) {
                    const double g = decode_lane(got, i), e = std::fabs(g - emu[i]);
                    if (dump_path) {
                        float* d = &dump[((size_t)r * H + 8 * h8 + i) * 4];
                        d[0] = gb[i], d[1] = ub[i], d[2] = (float)g, d[3] = (float)((int)got[0] - (int)ref[0]);
                    }
                    se += e * e;
                    sr += (double)emu[i] * emu[i];
                    se_x += (g - ideal[i]) * (g - ideal[i]);
                    se_e += ((double)decode_lane(ref, i) - ideal[i]) * ((double)decode_lane(ref, i) - ideal[i]);
                    sr_x += (double)ideal[i] * ideal[i];
                    max_err = std::max(max_err, e / (std::fabs(emu[i]) + step));
                    if (e > 0.03 * std::fabs(emu[i]) + 2 * step && ++bad <= 8) {
                        const uint32_t h = 8 * h8 + i;
#pragma omp critical
                        std::printf("  bad y[%u][%u]: npu %.5g ref %.5g (gate %.5g up %.5g, step %.3g)\n", r, h, g, emu[i],
                                    gb[i], ub[i], step);
                    }
                }
                if (r == M - 1 && h8 == H / 8 - 1)
#pragma omp critical
                    std::printf("  y[%u][%u..] npu %.5g %.5g  ref %.5g %.5g\n", r, 8 * h8, decode_lane(got, 6),
                                decode_lane(got, 7), emu[6], emu[7]);
            }
        std::printf("vs silu of the bf16 gate / up: rel L2 %.3e  max err / (|ref| + step) %.3e  blocks bit-exact %.2f%%  out of "
                    "tolerance %zu  unwritten blocks %zu\n",
                    std::sqrt(se / std::max(sr, 1e-30)), max_err, 100.0 * exact / ((double)M * H / 8), bad, unwritten);
        if (dump_path) std::ofstream(dump_path, std::ios::binary).write((const char*)dump.data(), dump.size() * sizeof(float));
        std::printf("vs fp32 SwiGLU: NPU rel L2 %.3e  exact on bf16 inputs %.3e\n", std::sqrt(se_x / std::max(sr_x, 1e-30)),
                    std::sqrt(se_e / std::max(sr_x, 1e-30)));
        const bool pass = bad == 0 && unwritten == 0;
        std::printf("%s\n", pass ? "PASSED" : "FAILED");
        return pass ? 0 : 1;
    }
    size_t bad = 0, nan = 0, exact = 0;
    double se = 0, sr = 0, max_err = 0;
#pragma omp parallel for reduction(+ : bad, nan, exact, se, sr) reduction(max : max_err)
    for (uint32_t r = 0; r < M; r++)
        for (uint32_t n = 0; n < N; n++) {
            float ref = bf16r(dot(r, n) + bf16_to_f32(bias[n]));
            if (act == 1) ref = gelu_bf16(ref);
            const uint16_t gb = by.data()[ytile ? ((size_t)(n / 128) * m_pad + r) * 128 + n % 128 : (size_t)r * N + n];
            if ((gb & 0x7FFF) > 0x7F80) { nan++; continue; }   // bit test: -ffast-math drops isnan
            const float got = bf16_to_f32(gb);
            const double e = std::fabs((double)got - ref);
            if (got == ref) exact++;
            if (r == M - 1 && n >= N - 4)
#pragma omp critical
                std::printf("  y[%u][%u] npu %.6g ref %.6g\n", r, n, got, ref);
            se += e * e;
            sr += (double)ref * ref;
            max_err = std::max(max_err, e);
            if (e > 0.02 * std::fabs(ref) + 0.02) bad++;
        }
    std::printf("vs fp32 of packed operands: rel L2 %.3e  max abs %.3e  bit-exact %.2f%%  out of tolerance %zu  unwritten %zu\n",
                std::sqrt(se / std::max(sr, 1e-30)), max_err, 100.0 * exact / ((double)M * N), bad, nan);
    const bool pass = bad == 0 && nan == 0;
    std::printf("%s\n", pass ? "PASSED" : "FAILED");
    return pass ? 0 : 1;
}
