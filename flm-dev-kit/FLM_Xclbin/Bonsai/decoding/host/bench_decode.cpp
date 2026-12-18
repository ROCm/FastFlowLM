// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bench_decode.cpp
/// \brief NPU-only decode timing at the Bonsai-8B shape, plus the accuracy checks
/// \note  Random weights, zero KV cache (timing does not depend on values). --quant picks the
///        block size of the build (q1: 1152 B, q4k: 4736 B with a Q8_0 half-pair lm_head), --kv
///        its K/V format (bf16 for a KV=bf16 build). --check-q1 needs a PROBE=rawx build: lm_head
///        logits = W x with W random 1-bit, compared with an fp64 reference in bf16 ulps.
///        --check-layer: one layer against a CPU reference at every --ctx (host/layer_check.hpp).

#include "typedef.hpp"
#include "buffer.hpp"
#include "probe_sequence.hpp"
#include "layer_check.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/vm_args.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>

static std::vector<int> parse_list(const std::string& text) {
    std::vector<int> values;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) values.push_back(std::stoi(item));
    return values;
}

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

static bool g_median = false;

template <typename RL>
static double time_runlist(RL& rl, int reps) {
    rl.execute();
    rl.wait();
    std::vector<double> times;
    for (int r = 0; r < reps; r++) {
        auto t = std::chrono::steady_clock::now();
        rl.execute();
        rl.wait();
        times.push_back(ms_since(t));
    }
    std::sort(times.begin(), times.end());
    return g_median ? times[times.size() / 2] : times.front();
}

static uint16_t bf16_bits(bf16 v) {
    uint16_t b;
    std::memcpy(&b, &v, 2);
    return b;
}

static bf16 bf16_from_bits(uint16_t b) {
    bf16 v;
    std::memcpy(&v, &b, 2);
    return v;
}

static double bf16_to_double(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static double fp16_to_double(uint16_t h) {
    const int e = (h >> 10) & 31;
    const int mant = h & 1023;
    const double sign = (h & 0x8000) ? -1.0 : 1.0;
    if (e == 0) return sign * std::ldexp((double)mant, -24);
    return sign * std::ldexp(1024.0 + mant, e - 25);
}

/// round-to-nearest-even of a double to bf16 bits (finite, normal range)
static uint16_t bf16_rne(double v) {
    if (v == 0.0) return std::signbit(v) ? 0x8000 : 0;
    int e;
    double f = std::frexp(std::fabs(v), &e);     // |v| = f 2^e, f in [0.5, 1)
    double scaled = std::ldexp(f, 8);              // 8 significant bits
    double r = std::nearbyint(scaled);             // default mode: ties to even
    if (r == 256.0) { r = 128.0; e += 1; }
    const uint32_t mant7 = (uint32_t)r - 128;
    const uint32_t exp_field = (uint32_t)(e - 1 + 127);
    return (uint16_t)((v < 0 ? 0x8000 : 0) | (exp_field << 7) | mant7);
}

/// bf16 bits -> a monotonic integer, so ulp distance = difference
static int32_t bf16_ordered(uint16_t b) {
    return (b & 0x8000) ? -(int32_t)(b & 0x7fff) : (int32_t)b;
}

/// one 32 x 256 block of Q1_0 in the kernel layout (kernels/model_spec.h, q10_block_t):
/// scales[g][row] fp16, then per quad p: words g0 q0..q3, g1 q0..q3; bit 4 i + j of word q
/// = sign of row 8 q + i, column 128 g + 4 p + j (1 = +d)
static void pack_q1_block(uint8_t* dst, const uint16_t scales[2][32], const uint8_t signs[32][256]) {
    std::memcpy(dst, scales, 128);
    uint32_t* bits = (uint32_t*)(dst + 128);
    for (int p = 0; p < 32; p++) {
        for (int g = 0; g < 2; g++) {
            for (int q = 0; q < 4; q++) {
                uint32_t word = 0;
                for (int i = 0; i < 8; i++) {
                    for (int j = 0; j < 4; j++) {
                        if (signs[8 * q + i][128 * g + 4 * p + j]) word |= 1u << (4 * i + j);
                    }
                }
                bits[p * 8 + g * 4 + q] = word;
            }
        }
    }
}

/// the engine's reorder_cpy_blocks with vertical_blocks = 2: row-block pairs interleaved by column
static void reorder_pairs(uint8_t* dst, const uint8_t* src, size_t row_blocks, size_t col_blocks, size_t blk) {
    for (size_t r = 0; r < row_blocks; r += 2) {
        for (size_t c = 0; c < col_blocks; c++) {
            for (size_t i = 0; i < 2; i++) {
                std::memcpy(dst, src + ((r + i) * col_blocks + c) * blk, blk);
                dst += blk;
            }
        }
    }
}

/// random fp16 scale, log-uniform in [1.1e-4, 0.5] (the range S0 found in the model), random sign
static uint16_t random_scale(std::mt19937& rng) {
    std::uniform_real_distribution<double> u(std::log(1.1e-4), std::log(0.5));
    double d = std::exp(u(rng));
    int e;
    double f = std::frexp(d, &e);                  // d = f 2^e
    int mant = (int)std::nearbyint(std::ldexp(f, 11)) - 1024;
    int ef = e - 1 + 15;
    if (mant == 1024) { mant = 0; ef += 1; }
    uint16_t h = (uint16_t)((ef << 10) | mant);
    if (rng() & 1) h |= 0x8000;
    return h;
}

/// random bf16, |x| log-uniform over 2^-8 .. 2^3, random sign and mantissa
static uint16_t random_x(std::mt19937& rng) {
    std::uniform_int_distribution<int> ex(127 - 8, 127 + 3);
    uint16_t b = (uint16_t)((ex(rng) << 7) | (rng() & 0x7f));
    if (rng() & 1) b |= 0x8000;
    return b;
}

template <typename MGR>
static void check_q1(probe_sequence& seq, MGR* mgr, npu_xclbin_manager& npu, uint32_t seed, int trials,
                     const std::string& dump_path, uint32_t zero_from) {
    const probe_shape& s = seq.s;
    const size_t row_blocks = s.vocab_padded / 32;
    const size_t col_blocks = s.D / 256;
    const size_t blk = 1152;
    // a weight buffer = xw consecutive 32 x 256 blocks of the same 32 rows
    const size_t xw = seq.wk / 256;
    std::mt19937 rng(seed);

    std::vector<uint8_t> logical(row_blocks * col_blocks * blk);  // [row block][col block], col fastest
    std::vector<double> dscale((size_t)s.vocab_padded * (s.D / 128));
    std::vector<uint8_t> sign_bits((size_t)s.vocab_padded * s.D / 8);
    for (size_t rb = 0; rb < row_blocks; rb++) {
        for (size_t cb = 0; cb < col_blocks; cb++) {
            uint16_t scales[2][32];
            static uint8_t signs[32][256];
            for (int g = 0; g < 2; g++) {
                for (int r = 0; r < 32; r++) {
                    scales[g][r] = random_scale(rng);
                    if (rb * 32 + r >= zero_from) scales[g][r] = 0;
                    dscale[(rb * 32 + r) * (s.D / 128) + cb * 2 + g] = fp16_to_double(scales[g][r]);
                }
            }
            for (int r = 0; r < 32; r++) {
                for (int c = 0; c < 256; c++) {
                    signs[r][c] = rng() & 1;
                    const size_t idx = (rb * 32 + r) * s.D + cb * 256 + c;
                    if (signs[r][c]) sign_bits[idx / 8] |= (uint8_t)(1u << (idx % 8));
                }
            }
            pack_q1_block(logical.data() + (rb * col_blocks + cb) * blk, scales, signs);
        }
    }

    npu_app app = mgr->create_app();
    buffer<u8> w = npu.create_bo_buffer<u8>(logical.size());
    reorder_pairs(w.data(), logical.data(), row_blocks, col_blocks / xw, blk * xw);
    w.sync_to_device();
    buffer<bf16> x = npu.create_bo_buffer<bf16>(s.D);
    buffer<bf16> norm = npu.create_bo_buffer<bf16>(s.D);
    norm.memset(bf16(1.0f));
    norm.sync_to_device();
    buffer<bf16> logits = npu.create_bo_buffer<bf16>(s.vocab_padded);
    seq.gen_lm_head_seq(app.seq());

    std::vector<int64_t> hist(5, 0);
    std::vector<double> ulp_err;
    ulp_err.reserve((size_t)trials * s.vocab_padded);
    double max_real_ulp = 0.0;
    std::ofstream dump;
    if (!dump_path.empty()) dump.open(dump_path, std::ios::binary);
    for (int t = 0; t < trials; t++) {
        std::vector<double> xd(s.D);
        for (uint32_t k = 0; k < s.D; k++) {
            uint16_t b = random_x(rng);
            x[k] = bf16_from_bits(b);
            xd[k] = bf16_to_double(b);
        }
        x.sync_to_device();
        logits.memset(bf16(0.0f));
        logits.sync_to_device();
        auto rl = mgr->create_runlist();
        rl.add(app.create_run(logits, w, x, norm));
        rl.execute();
        rl.wait();
        logits.sync_from_device();
        if (dump.is_open()) dump.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize)s.vocab_padded * 2);

        #pragma omp parallel for
        for (int64_t r = 0; r < (int64_t)s.vocab_padded; r++) {
            double y = 0.0;
            double y_abs = 0.0;
            for (uint32_t g = 0; g < s.D / 128; g++) {
                double part = 0.0;
                double part_abs = 0.0;
                for (uint32_t c = 0; c < 128; c++) {
                    const size_t idx = (size_t)r * s.D + g * 128 + c;
                    const bool pos = (sign_bits[idx / 8] >> (idx % 8)) & 1;
                    part += pos ? xd[g * 128 + c] : -xd[g * 128 + c];
                    part_abs += std::fabs(xd[g * 128 + c]);
                }
                y += part * dscale[(size_t)r * (s.D / 128) + g];
                y_abs += part_abs * std::fabs(dscale[(size_t)r * (s.D / 128) + g]);
            }
            const uint16_t ref = bf16_rne(y);
            const uint16_t got = bf16_bits(logits[r]);
            const int32_t d = std::abs(bf16_ordered(got) - bf16_ordered(ref));
            int e;
            std::frexp(std::fabs(y), &e);
            const double ulp = std::ldexp(1.0, e - 8);
            const double real = std::fabs(bf16_to_double(got) - y) / ulp;
            #pragma omp critical
            {
                if (d >= 2) {
                    std::cout << "  row " << r << ": " << d << " ulp, y " << std::setprecision(6) << y << ", npu "
                              << bf16_to_double(got) << ", sum |w x| " << y_abs << ", |err| / sum |w x| = "
                              << std::fabs(bf16_to_double(got) - y) / y_abs << std::endl;
                }
                hist[std::min(d, 4)]++;
                ulp_err.push_back(real);
                max_real_ulp = std::max(max_real_ulp, real);
            }
        }
    }
    std::sort(ulp_err.begin(), ulp_err.end());
    const size_t n = ulp_err.size();
    std::cout << "Q1 check: " << trials << " x vectors x " << s.vocab_padded << " rows, K = " << s.D << std::endl;
    std::cout << "  NPU bf16 vs RNE(fp64 ref): equal " << hist[0] << ", 1 ulp " << hist[1] << ", 2 ulp "
              << hist[2] << ", 3 ulp " << hist[3] << ", >=4 ulp " << hist[4] << std::endl;
    std::cout << std::setprecision(4) << "  |NPU - fp64| in ulps of the result: median " << ulp_err[n / 2]
              << ", p99 " << ulp_err[(size_t)(0.99 * n)] << ", p99.99 " << ulp_err[(size_t)(0.9999 * n)]
              << ", max " << ulp_err[n - 1] << std::endl;
}

int main(int argc, char** argv) {
    arg_utils::po::options_description opts("Allowed options");
    arg_utils::po::variables_map vm;
    opts.add_options()("xclbin", arg_utils::po::value<std::string>()->default_value("build/BONSAI_8B/xclbins/layer.xclbin"), "layer.xclbin");
    opts.add_options()("quant", arg_utils::po::value<std::string>()->default_value("q1"), "q1 or q4k (must match the build)");
    opts.add_options()("layers", arg_utils::po::value<int>()->default_value(36), "Layers per token");
    opts.add_options()("ctx", arg_utils::po::value<std::string>()->default_value("8,2048"), "Context lengths");
    opts.add_options()("xw", arg_utils::po::value<int>()->default_value(1), "q1: 32 x 256 blocks per weight buffer (Makefile Q1_XW)");
    opts.add_options()("reps", arg_utils::po::value<int>()->default_value(20), "Timed runs per point (best is reported)");
    opts.add_options()("median", "Report the median run instead of the best");
    opts.add_options()("check-q1", arg_utils::po::value<int>()->default_value(0), "Q1 accuracy check with N x vectors (PROBE=rawx build)");
    opts.add_options()("seed", arg_utils::po::value<uint32_t>()->default_value(1234u), "Random seed");
    opts.add_options()("kv", arg_utils::po::value<std::string>()->default_value("bfp16"), "bfp16 or bf16 (must match the build's KV)");
    opts.add_options()("check-layer", "One layer against the CPU reference at every --ctx (q1 builds)");
    opts.add_options()("share-kv", "Timing: one K/V cache BO for all layers (long contexts; same DDR traffic)");
    opts.add_options()("trials", arg_utils::po::value<int>()->default_value(1), "--check-layer: random layers");
    opts.add_options()("dump", arg_utils::po::value<std::string>()->default_value(""), "--check-layer / --check-q1: write the NPU outputs here");
    opts.add_options()("lm-first", "--check-layer: run an lm_head before every layer run");
    opts.add_options()("zero-from", arg_utils::po::value<uint32_t>()->default_value(0xffffffffu), "--check-q1: scale 0 for rows >= N (pad rows)");
    opts.add_options()("qk-w", arg_utils::po::value<double>()->default_value(2.0), "--check-layer: q/k norm weight size (softmax sharpness)");
    opts.add_options()("attn-probe", "--check-layer: FFN off, small x, o-proj near 1, so out - x shows the attention error");
    opts.add_options()("pack", arg_utils::po::value<std::string>()->default_value("rne"), "--check-layer: host K/V bfp16 packing, rne (the engine's) or floor (the old one)");
    opts.add_options()("help,h", "Show this help");
    arg_utils::po::store(arg_utils::po::parse_command_line(argc, argv, opts), vm);
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }

    const std::string xclbin = vm["xclbin"].as<std::string>();
    const bool q1 = vm["quant"].as<std::string>() == "q1";
    const int layers = vm["layers"].as<int>();
    const std::vector<int> contexts = parse_list(vm["ctx"].as<std::string>());
    const int reps = vm["reps"].as<int>();
    g_median = vm.count("median") > 0;
    const int longest = *std::max_element(contexts.begin(), contexts.end());
    const uint32_t kv_rows = (uint32_t)((longest + 1 + 127) / 128 * 128);

    probe_shape shape;
    probe_rtp rtp;
    rtp.load((std::filesystem::path(xclbin).parent_path() / "rtp_addresses.txt").string());
    probe_sequence seq;
    const int xw = q1 ? vm["xw"].as<int>() : 1;
    seq.init(shape, rtp, q1 ? 1152 * xw : 4736, q1 ? 1152 * xw : 2 * 4736, 256 * xw, kv_rows);
    seq.kv_bf16 = vm["kv"].as<std::string>() == "bf16";

    flm_rt::device device(0);
    npu_xclbin_manager npu(npu_device::device_npu2, &device, false);
    npu_app_manager* mgr = npu.register_xclbin(xclbin);

    if (vm.count("check-layer")) {
        layer_check::run(seq, mgr, npu, contexts, vm["seed"].as<uint32_t>(), vm["trials"].as<int>(),
                         vm["dump"].as<std::string>(), vm["qk-w"].as<double>(), vm.count("lm-first") > 0,
                         vm.count("attn-probe") > 0, vm["pack"].as<std::string>() != "floor");
        return 0;
    }

    const int n_check = vm["check-q1"].as<int>();
    if (n_check > 0) {
        check_q1(seq, mgr, npu, vm["seed"].as<uint32_t>(), n_check, vm["dump"].as<std::string>(),
                 vm["zero-from"].as<uint32_t>());
        return 0;
    }

    npu_app layer_app = mgr->create_app();
    npu_app rtp_app = mgr->create_app();
    npu_app lm_head_app = mgr->create_app();

    std::mt19937 rng(vm["seed"].as<uint32_t>());
    buffer<bf16> x = npu.create_bo_buffer<bf16>(shape.D);
    std::vector<buffer<u8>> proj(layers);
    std::vector<buffer<bf16>> rms(layers);
    std::vector<buffer<bf16>> rope(layers);
    std::vector<buffer<bf16>> kv(layers);
    for (int i = 0; i < layers; i++) {
        proj[i] = npu.create_bo_buffer<u8>(seq.proj_bytes);
        if (q1) {
            for (size_t b = 0; b < seq.proj_bytes; b += 1152) {  // every 32 x 256 block alike
                for (int s = 0; s < 64; s++) {
                    uint16_t h = (uint16_t)(0x2000 | (rng() & 0x3ff));
                    std::memcpy(proj[i].data() + b + 2 * s, &h, 2);
                }
                for (int w = 0; w < 256; w++) {
                    uint32_t v = (uint32_t)rng();
                    std::memcpy(proj[i].data() + b + 128 + 4 * w, &v, 4);
                }
            }
        } else {
            std::memset(proj[i].data(), 0x11, seq.proj_bytes);
        }
        rms[i] = npu.create_bo_buffer<bf16>(2 * shape.D);
        rms[i].memset(bf16(1.0f));
        rope[i] = npu.create_bo_buffer<bf16>(3 * shape.DH);
        for (uint32_t j = 0; j < 3 * shape.DH; j++) {
            rope[i][j] = bf16(j < shape.DH / 2 || j >= shape.DH ? 1.0f : 0.0f);
        }
        if (i == 0 || !vm.count("share-kv")) {
            kv[i] = npu.create_bo_buffer<bf16>(seq.kv_buffer_size);
            kv[i].memset(bf16(0.0f));
        } else {
            kv[i] = kv[0];
        }
        proj[i].sync_to_device();
        rms[i].sync_to_device();
        rope[i].sync_to_device();
        kv[i].sync_to_device();
    }
    for (uint32_t j = 0; j < shape.D; j++) x[j] = bf16(0.01f * (float)((j % 17) - 8));
    x.sync_to_device();

    buffer<u8> lm_head_w = npu.create_bo_buffer<u8>(seq.lm_head_bytes());
    std::memset(lm_head_w.data(), 0x11, lm_head_w.size());
    lm_head_w.sync_to_device();
    buffer<bf16> final_rms = npu.create_bo_buffer<bf16>(shape.D);
    final_rms.memset(bf16(1.0f));
    final_rms.sync_to_device();
    buffer<bf16> logits = npu.create_bo_buffer<bf16>(shape.vocab_padded);

    const double proj_mb = seq.proj_bytes / 1e6;
    const double lm_head_mb = seq.lm_head_bytes() / 1e6;
    std::cout << std::fixed << std::setprecision(3) << "quant " << (q1 ? "Q1_0" : "Q4_K") << ", weights per layer "
              << proj_mb << " MB, lm_head " << lm_head_mb << " MB, layers " << layers << std::endl;

    seq.gen_lm_head_seq(lm_head_app.seq());
    auto lm_head_rl = mgr->create_runlist();
    lm_head_rl.add(lm_head_app.create_run(logits, lm_head_w, x, final_rms));
    const double lm_head_ms = time_runlist(lm_head_rl, reps);
    std::cout << "lm_head: " << lm_head_ms << " ms, " << std::setprecision(1) << lm_head_mb / lm_head_ms << " GB/s"
              << std::endl;

    std::cout << std::setw(8) << "context" << std::setw(12) << "layers ms" << std::setw(12) << "per layer"
              << std::setw(10) << "W GB/s" << std::setw(10) << "KV MB" << std::setw(10) << "all GB/s"
              << std::setw(14) << "one list ms" << std::setw(10) << "tok/s" << std::endl;
    for (int L : contexts) {
        seq.gen_layer_rtp_seq(rtp_app.seq(), L + 1);
        seq.gen_layer_seq(layer_app.seq(), L + 1);
        auto rl = mgr->create_runlist();
        rl.add(rtp_app.create_run());
        for (int i = 0; i < layers; i++) rl.add(layer_app.create_run(x, proj[i], rms[i], rope[i], kv[i]));
        const double ms = time_runlist(rl, reps);

        auto fused = mgr->create_runlist();
        fused.add(rtp_app.create_run());
        for (int i = 0; i < layers; i++) fused.add(layer_app.create_run(x, proj[i], rms[i], rope[i], kv[i]));
        fused.add(lm_head_app.create_run(logits, lm_head_w, x, final_rms));
        const double fused_ms = time_runlist(fused, reps);

        const size_t rows_read = (size_t)(L + 1 + 15) / 16 * 16;
        const size_t bfp_rows = seq.kv_bf16 ? 0 : (size_t)probe_sequence::v_bfp16_chunks(L + 1) * 16;
        const double kv_bytes = bfp_rows * 2.0 * shape.DK() * 9 / 8 + (rows_read - bfp_rows) * 2.0 * shape.DK() * 2;
        const double kv_mb = kv_bytes * layers / 1e6;
        std::cout << std::setw(8) << L << std::setw(12) << std::setprecision(3) << ms << std::setw(12)
                  << std::setprecision(1) << ms * 1000.0 / layers << std::setw(10) << proj_mb * layers / ms
                  << std::setw(10) << kv_mb << std::setw(10) << (proj_mb * layers + kv_mb) / ms << std::setw(14)
                  << std::setprecision(3) << fused_ms << std::setw(10) << std::setprecision(2) << 1000.0 / fused_ms
                  << std::endl;
    }
    return 0;
}
