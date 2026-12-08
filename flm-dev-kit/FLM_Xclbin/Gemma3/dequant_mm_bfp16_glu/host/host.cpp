// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <bits/stdc++.h>
#include <boost/program_options.hpp>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdfloat>
#include "utils/debug_utils.hpp"

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/utils.hpp"
#include "utils/vm_args.hpp"
#include "lm_config.hpp"
#include <math.h>
#include "metrices.hpp"
#include "seq_gen.hpp"
#include "tensor_2d.hpp"
#include "cpu_q4_1.hpp"
#include "util.hpp"
#include "weights_desc.hpp"

namespace po = boost::program_options;

int round_up_to_multiple(int x, int multiple){
    if (multiple == 0) {
        return x; // Cannot divide by zero
    }

    return ((x + multiple - 1) / multiple) * multiple;
}

/// One block of 8 values as the NPU stores it: a shared exponent byte, then 8 two's complement mantissa bytes.  A mantissa
/// step is 2^(e - 133) for the block's largest exponent e (the largest value lands in [64, 128)); each value is rounded half
/// to even onto that grid.  When the largest value rounds up to 128 the block takes the next exponent and is redone.
static void bfp16_block8(const float* v, uint8_t* out9) {
    unsigned max_exp = 0;
    for (int e = 0; e < 8; e++) {
        unsigned bits; memcpy(&bits, v + e, 4);
        max_exp = std::max(max_exp, (bits >> 23) & 0xFFu);
    }
    for (;;) {
        const float step = std::ldexp(1.0f, (int)max_exp - 133);
        bool fits = true;
        for (int e = 0; e < 8 && fits; e++) {
            const float q = std::nearbyint(v[e] / step);
            if (q > 127.0f || q < -128.0f) { fits = false; break; }
            out9[1 + e] = (uint8_t)(int8_t)q;
        }
        if (fits) break;
        max_exp++;
    }
    out9[0] = (uint8_t)max_exp;
}

/// The same grid for a reference: every block of 8 consecutive k at a fixed row, rounded half to even (bfp16_block8).
static void bfp16_rne_k(bf16* v, size_t rows, size_t k) {
    for (size_t r = 0; r < rows; r++) {
        bf16* row = v + r * k;
        for (size_t g = 0; g < k; g += 8) {
            float vals[8];
            uint8_t blk[9];
            for (int e = 0; e < 8; e++) vals[e] = (float)row[g + e];
            bfp16_block8(vals, blk);
            const float step = std::ldexp(1.0f, (int)blk[0] - 133);
            for (int e = 0; e < 8; e++) row[g + e] = bf16((float)(int8_t)blk[1 + e] * step);
        }
    }
}

/// X as the kernel wants it: for every 128-row block, every 512-wide k slab, 1024 tiles of 8 rows x 8 k (72 B each), ordered
/// [k slice of 256 (2)][16-row group (8)][k half of 128 (2)][k tile (16)][row tile in the group (2)].  The cores then read each
/// 2304 B packet front to back, and every copy on the way (DRAM -> memtile -> core) is linear.
static void pack_x_bfp(uint8_t* out, const bf16* x, size_t rows_valid, size_t rows_padded, size_t K, size_t m = 128) {
    const size_t slab_bytes = m * 512 * 9 / 8;
    for (size_t blk = 0; blk < rows_padded / m; blk++)
    for (size_t slab = 0; slab < K / 512; slab++) {
        uint8_t* p = out + (blk * (K / 512) + slab) * slab_bytes;
        for (int j = 0; j < 2; j++) for (int i = 0; i < (int)(m / 16); i++) for (int v = 0; v < 2; v++)
        for (int kt = 0; kt < 16; kt++) for (int z = 0; z < 2; z++) {
            const size_t r0 = blk * m + i * 16 + z * 8;
            const size_t k0 = slab * 512 + j * 256 + v * 128 + kt * 8;
            for (int r = 0; r < 8; r++) {
                float vals[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (r0 + r < rows_valid) for (int e = 0; e < 8; e++) vals[e] = (float)x[(r0 + r) * K + k0 + e];
                bfp16_block8(vals, p); p += 9;
            }
        }
    }
}

static std::string env_or(const char* name, const std::string& fallback) {
    const char* v = getenv(name);
    return v ? std::string(v) : fallback;
}

static uint32_t env_u32(const char* name, uint32_t fallback) {
    const char* v = getenv(name);
    return v ? (uint32_t)atoi(v) : fallback;
}

static std::vector<uint8_t> read_file(const std::string& path, size_t bytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "cannot open " << path << std::endl; exit(1); }
    std::vector<uint8_t> data(bytes);
    f.read(reinterpret_cast<char*>(data.data()), (std::streamsize)bytes);
    if ((size_t)f.gcount() != bytes) { std::cerr << path << ": fewer than " << bytes << " bytes" << std::endl; exit(1); }
    return data;
}

static void write_file(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data), (std::streamsize)bytes);
}

/// Q4_1 blocks of a [rows, cols] matrix in q4nx order: from `path` (raw q4nx blob) or random (normal, sigma 0.02, seed `seed`)
static buffer<u8> q41_matrix(const std::string& path, int rows, int cols, unsigned seed) {
    buffer<u8> packed(q4_1_size((size_t)rows * cols));
    if (!path.empty()) {
        std::vector<uint8_t> data = read_file(path, packed.size());
        memcpy(packed.data(), data.data(), data.size());
        return packed;
    }
    buffer<bf16> w((size_t)rows * cols);
    buffer<bf16> w_deq((size_t)rows * cols);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.02f);
    for (size_t i = 0; i < w.size(); i++) w[i] = bf16(dist(rng));
    q4_1_quantize_pack(packed.data(), w_deq.data(), w.data(), rows, cols);
    return packed;
}

/// bf16 activations [rows, cols]: the first rows of `path` (raw bf16), or random (normal, sigma 1, seed `seed`)
static buffer<bf16> activations(const std::string& path, size_t rows, size_t cols, unsigned seed) {
    buffer<bf16> x(rows * cols);
    if (!path.empty()) {
        std::vector<uint8_t> data = read_file(path, x.size() * sizeof(bf16));
        memcpy(x.data(), data.data(), data.size());
        return x;
    }
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (size_t i = 0; i < x.size(); i++) x[i] = bf16(dist(rng));
    return x;
}

static uint16_t bits_of(bf16 v) {
    uint16_t b;
    memcpy(&b, &v, 2);
    return b;
}

static uint16_t bf16_rne_bits(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    return (uint16_t)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

static double median_us(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

/// KT_MODE=plain: one projection on the NPU (rtp_act KT_ACT), weights KT_W_FILE (q4nx blob) or random, X KT_X_FILE or random;
/// writes the KT_L valid output rows (raw bf16) to KT_DUMP. Run it on two xclbins (KT_XCLBIN, KT_RTP) and compare the files.
static int run_plain() {
    const uint32_t Din = env_u32("KT_DIN", 2560), Dout = env_u32("KT_DOUT", 2048), L = env_u32("KT_L", 128);
    const uint32_t m = env_u32("KT_M", 64), act = env_u32("KT_ACT", 0), iters = env_u32("KT_ITERS", 1);
    const uint32_t L_pad = round_up_to_multiple(L, 4 * m);
    xrt::device npu_device = xrt::device(0);
    npu_xclbin_manager xclbin_mgr(npu_device::device_npu2, &npu_device, false);
    npu_app_manager* mgr = xclbin_mgr.register_xclbin(env_or("KT_XCLBIN", "build/xclbins/dequant_mm.xclbin"));
    npu_app app = mgr->create_app();
    gen_bands_512(app.seq(), L_pad, Din, Dout, 0, band_bytes(Din), (int)act, 0, m);

    buffer<u8> w_q41 = q41_matrix(env_or("KT_W_FILE", ""), Dout, Din, 0);
    buffer<u8> weights = app.create_bo_buffer<u8>(w_q41.size());
    reorder_cpy(weights.data(), w_q41, Din, 2);
    buffer<bf16> x = activations(env_or("KT_X_FILE", ""), L, Din, 1);
    buffer<u8> x_packed = app.create_bo_buffer<u8>((size_t)L_pad * Din * 9 / 8);
    x_packed.memset((uint8_t)0);
    pack_x_bfp(x_packed.data(), x.data(), L, L_pad, Din, m);
    buffer<bf16> y = app.create_bo_buffer<bf16>((size_t)L_pad * Dout);
    y.memset(bf16(-1.0f));
    weights.sync_to_device();
    x_packed.sync_to_device();
    y.sync_to_device();
    std::vector<double> us;
    for (uint32_t it = 0; it < iters; it++) {
        time_utils::time_point start = time_utils::now();
        app(y, x_packed, weights);
        us.push_back(time_utils::duration_us(start, time_utils::now()).first);
    }
    y.sync_from_device();
    const std::string dump = env_or("KT_DUMP", "");
    if (!dump.empty()) write_file(dump, y.data(), (size_t)L * Dout * sizeof(bf16));
    std::cout << "PLAIN L=" << L << " Din=" << Din << " Dout=" << Dout << " act=" << act << " m=" << m << " us=" << median_us(us)
              << std::endl;
    return 0;
}

/// KT_MODE=glu: up (act 0) and gate (act 2) as two plain runs, then the GLU pair run, all on the engine's interleaved layout and
/// the same xclbin. Checks that every GLU product equals the host's gelu(gate) x up in fp32, rounded half to even, bit for bit.
static int run_glu() {
    const uint32_t Din = env_u32("KT_DIN", 2560), I = env_u32("KT_DOUT", 10240), L = env_u32("KT_L", 128);
    const uint32_t m = env_u32("KT_M", 64), iters = env_u32("KT_ITERS", 1);
    const uint32_t L_pad = round_up_to_multiple(L, 4 * m);
    const size_t band = band_bytes(Din);
    xrt::device npu_device = xrt::device(0);
    npu_xclbin_manager xclbin_mgr(npu_device::device_npu2, &npu_device, false);
    npu_app_manager* mgr = xclbin_mgr.register_xclbin(env_or("KT_XCLBIN", "build/xclbins/dequant_mm.xclbin"));
    npu_app up_app = mgr->create_app();
    npu_app gate_app = mgr->create_app();
    npu_app glu_app = mgr->create_app();
    gen_bands_512(up_app.seq(), L_pad, Din, I, 0, 2 * band, ACT_NONE, 0, m);
    gen_bands_512(gate_app.seq(), L_pad, Din, I, band, 2 * band, ACT_GELU, 0, m);
    gen_glu_512(glu_app.seq(), L_pad, Din, I, 0, band, 2 * band, 0, m);

    // the engine's layer layout: [up band 0][gate band 0][up band 1] ..., each band two 32-row blocks interleaved (reorder_cpy)
    buffer<u8> up_q41 = q41_matrix(env_or("KT_UP_FILE", ""), I, Din, 0);
    buffer<u8> gate_q41 = q41_matrix(env_or("KT_GATE_FILE", ""), I, Din, 2);
    buffer<u8> weights = up_app.create_bo_buffer<u8>(2 * up_q41.size());
    for (uint32_t j = 0; j < I / 512; j++) {
        buffer<u8> chunk(band);
        memcpy(chunk.data(), up_q41.data() + j * band, band);
        reorder_cpy(weights.data() + 2 * j * band, chunk, Din, 2);
        memcpy(chunk.data(), gate_q41.data() + j * band, band);
        reorder_cpy(weights.data() + (2 * j + 1) * band, chunk, Din, 2);
    }
    buffer<bf16> x = activations(env_or("KT_X_FILE", ""), L, Din, 1);
    buffer<u8> x_packed = up_app.create_bo_buffer<u8>((size_t)L_pad * Din * 9 / 8);
    x_packed.memset((uint8_t)0);
    pack_x_bfp(x_packed.data(), x.data(), L, L_pad, Din, m);
    buffer<bf16> y_up = up_app.create_bo_buffer<bf16>((size_t)L_pad * I);
    buffer<bf16> y_gate = up_app.create_bo_buffer<bf16>((size_t)L_pad * I);
    buffer<bf16> y_glu = up_app.create_bo_buffer<bf16>((size_t)L_pad * I);
    y_up.memset(bf16(-1.0f));
    y_gate.memset(bf16(-1.0f));
    y_glu.memset(bf16(-1.0f));
    weights.sync_to_device();
    x_packed.sync_to_device();
    y_up.sync_to_device();
    y_gate.sync_to_device();
    y_glu.sync_to_device();

    std::vector<double> us_plain, us_glu;
    for (uint32_t it = 0; it < iters; it++) {
        time_utils::time_point start = time_utils::now();
        up_app(y_up, x_packed, weights);
        gate_app(y_gate, x_packed, weights);
        time_utils::time_point mid = time_utils::now();
        glu_app(y_glu, x_packed, weights);
        us_plain.push_back(time_utils::duration_us(start, mid).first);
        us_glu.push_back(time_utils::duration_us(mid, time_utils::now()).first);
    }
    y_up.sync_from_device();
    y_gate.sync_from_device();
    y_glu.sync_from_device();

    size_t mismatches = 0, zero_products = 0, tiny_products = 0;
    for (size_t r = 0; r < L; r++) {
        for (size_t n = 0; n < I; n++) {
            const size_t at = r * I + n;
            const float product = (float)y_gate[at] * (float)y_up[at];
            const uint16_t want = bf16_rne_bits(product);
            const uint16_t got = bits_of(y_glu[at]);
            if (product == 0.0f) zero_products++;
            if (product != 0.0f && std::fabs(product) < 1.17549435e-38f) tiny_products++;
            if (want == got) continue;
            if (mismatches < 20) {
                std::cout << "MISMATCH row " << r << " channel " << n << " (band " << n / 512 << ", column " << (n % 512) / 64
                          << ", pass " << ((n % 64) < 32 ? "A" : "B") << ") up " << (float)y_up[at] << " gelu(gate) "
                          << (float)y_gate[at] << " host 0x" << std::hex << want << " npu 0x" << got << std::dec << std::endl;
            }
            mismatches++;
        }
    }
    const std::string dir = env_or("KT_DUMP_DIR", "");
    if (!dir.empty()) {
        write_file(dir + "/up.bf16", y_up.data(), (size_t)L * I * sizeof(bf16));
        write_file(dir + "/gate.bf16", y_gate.data(), (size_t)L * I * sizeof(bf16));
        write_file(dir + "/glu.bf16", y_glu.data(), (size_t)L * I * sizeof(bf16));
    }
    std::cout << "GLU L=" << L << " Din=" << Din << " I=" << I << " m=" << m << " values=" << (size_t)L * I
              << " mismatches=" << mismatches << " zero_products=" << zero_products << " subnormal_products=" << tiny_products
              << " us_up_plus_gate=" << median_us(us_plain) << " us_glu=" << median_us(us_glu) << std::endl;
    std::cout << (mismatches == 0 ? "PASSED" : "FAILED") << std::endl;
    return mismatches == 0 ? 0 : 1;
}

int main(int argc, char **argv) {
    const std::string mode = env_or("KT_MODE", "random");
    if (mode == "plain") return run_plain();
    if (mode == "glu") return run_glu();
    // Fix the seed to ensure reproducibility in CI.
    srand(0);
    // Program arguments parsing
    po::options_description desc("Allowed options");
    po::variables_map vm;
    arg_utils::add_default_options(desc);
    arg_utils::parse_options(argc, argv, desc, vm);

    // This test is self-contained: the weights and activations are generated
    // here, quantized to the FLM q4_1 block by cpu_q4_1.hpp, and the golden
    // output is the fp32 product of the *dequantized* weights, so the
    // quantization error itself cancels and what is left is the kernel's
    // arithmetic.  cpu_q4_1.hpp was checked against hardware with a one-hot x
    // (y[l] then reads back a weight row): it reproduces the dequantized
    // weights bit-for-bit, 100% of 4.19M entries, once the bfp16 grid (then floor) was applied.

 //////////////////////////// problem size  ////////////////////////////
    // Same shape as the q_proj of Qwen3.5-4B.  Constraints from
    // gen_dequant_mm_512: Din % 512 == 0, Dout % (32 * 8) == 0,
    // L % (128 * 4) == 0.
    int hidden_size = 2560;
    int num_attention_heads = 16;
    int head_dim = 256;

    int D = getenv("KT_DIN") ? atoi(getenv("KT_DIN")) : hidden_size;                       // Din
    int DQ = getenv("KT_DOUT") ? atoi(getenv("KT_DOUT")) : head_dim * num_attention_heads;   // Dout
    std::cout << "D (Din): " << D << ", DQ (Dout): " << DQ << std::endl;

    uint32_t L_in = getenv("KT_L") ? atoi(getenv("KT_L")) : 1024;
    std::cout << "[DEBUG] L_in: " << L_in << std::endl;
    // KT_M: batch rows per core row, 64 (an _M64 build) or 32 (an _M32 build); a pass is 4 m rows
    const uint32_t m_rows = getenv("KT_M") ? atoi(getenv("KT_M")) : 64;
    const uint32_t pass_rows = 4 * m_rows;
    uint32_t L_chunk = 256;
    uint32_t L_padded = round_up_to_multiple(L_in, L_chunk);
    std::cout << "[DEBUG] L_padded: " << L_padded << std::endl;
    //////////////////////////// problem size  ////////////////////////////
    //////////////////////////// setup npu xclbins  ////////////////////////////
    xrt::device npu_device = xrt::device(0); // NPU device should always be 0
    npu_xclbin_manager xclbin_mgr(npu_device::device_npu2, &npu_device, false);
    // dequantization xclbin
    std::string xclbin_name = env_or("KT_XCLBIN", "build/xclbins/dequant_mm.xclbin");
    npu_app_manager* dequant_mm = xclbin_mgr.register_xclbin(xclbin_name);

    npu_app q_proj = dequant_mm->create_app();
    // (L, Din, Dout, weight_offset, out_offset, rtp_act) -- see gen_dequant_mm_512
    gen_dequant_mm_512(q_proj.seq(), round_up_to_multiple(L_in, pass_rows), D, DQ, 0, 0, 0, m_rows);

    buffer<u8> quant_q_weights = q_proj.create_bo_buffer<u8>(q4_1_size((size_t)D * DQ));
    // X travels as bfp16ebs8 (1.125 bytes per value), packed by pack_x_bfp
    buffer<u8> buffer_x = q_proj.create_bo_buffer<u8>((size_t)round_up_to_multiple(L_padded, pass_rows) * D * 9 / 8);
    buffer<bf16> buffer_q = q_proj.create_bo_buffer<bf16>((size_t)round_up_to_multiple(L_padded, pass_rows) * DQ);

    //////////////////////////// setup npu xclbins  ////////////////////////////
    //////////////////////////// Start  ////////////////////////////
    // Generate the weights and quantize them to the q4nx q4_1 block on the CPU.
    header_print("DEBUG", "Generating and quantizing q4_1 weights on CPU");
    buffer<bf16> w((size_t)DQ * D);      // reference weights, out x in
    buffer<bf16> w_deq((size_t)DQ * D);  // what the dequant core reconstructs
    buffer<u8> w_packed(q4_1_size((size_t)D * DQ));
    {
        std::mt19937 rng(0);
        // Roughly the spread of a real projection weight; the exact scale does
        // not matter, only that groups of 32 have a non-degenerate range.
        std::normal_distribution<float> dist(0.0f, 0.02f);
        for (size_t i = 0; i < w.size(); i++) w[i] = bf16(dist(rng));
    }
    q4_1_quantize_pack(w_packed.data(), w_deq.data(), w.data(), DQ, D);

    buffer<bf16> w_bfp((size_t)DQ * D);  // ... and what the mmul then multiplies
    memcpy(w_bfp.data(), w_deq.data(), w_deq.size() * sizeof(bf16));
    bfp16_rne_k(w_bfp.data(), DQ, D);

    // Interleave adjacent 32-row blocks the way the row-pair cores consume them.
    assert(w_packed.size() == quant_q_weights.size());
    reorder_cpy(quant_q_weights.data(), w_packed, D, 2);
    quant_q_weights.sync_to_device();

    // Activations.
    buffer<bf16> x((size_t)L_in * D);
    {
        std::mt19937 rng(1);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (size_t i = 0; i < x.size(); i++) x[i] = bf16(dist(rng));
    }
    buffer_x.memset((uint8_t)0);
    pack_x_bfp(buffer_x.data(), x.data(), L_in, round_up_to_multiple(L_padded, pass_rows), D, m_rows);
    buffer_x.sync_to_device();

    buffer_q.memset(bf16(-1.0f));
    buffer_q.sync_to_device();

    header_print("DEBUG", "Computing CPU reference");
    const uint32_t L_ref = std::min<uint32_t>(L_in, 64);
    buffer<bf16> q_ref((size_t)L_ref * DQ);
    buffer<bf16> q_ref_bfp((size_t)L_ref * DQ);
    time_utils::time_point cpu_start = time_utils::now();
    cpu_matmul_nt(q_ref.data(), x.data(), w_deq.data(), L_ref, DQ, D);
    buffer<bf16> x_bfp((size_t)L_ref * D);
    memcpy(x_bfp.data(), x.data(), x_bfp.size() * sizeof(bf16));
    bfp16_rne_k(x_bfp.data(), L_ref, D);
    cpu_matmul_nt(q_ref_bfp.data(), x_bfp.data(), w_bfp.data(), L_ref, DQ, D);
    time_utils::time_point cpu_stop = time_utils::now();
    MSG_BOX_LINE(60, "CPU reference: " << time_utils::duration_us(cpu_start, cpu_stop).first / 1000.0 << " ms");

    header_print("DEBUG", "Start Dequant + q projection on NPU");
    // Warm the NPU up first (its clock ramps with load), then time every call on its own: the median is the figure to
    // trust, the minimum shows what the hardware can do when nothing disturbs it.
    const int Warmup = getenv("KT_WARMUP") ? atoi(getenv("KT_WARMUP")) : 30;
    const int Iterations = getenv("KT_ITERS") ? atoi(getenv("KT_ITERS")) : 100;
    for (int i = 0; i < Warmup; i++) q_proj(buffer_q, buffer_x, quant_q_weights);
    std::vector<double> call_us;
    for (int i = 0; i < Iterations; i++) {
        time_utils::time_point start = time_utils::now();
        q_proj(buffer_q, buffer_x, quant_q_weights);
        time_utils::time_point stop = time_utils::now();
        call_us.push_back(time_utils::duration_us(start, stop).first);
    }
    std::sort(call_us.begin(), call_us.end());
    time_utils::time_with_unit npu_time = {call_us[call_us.size() / 2], "us"};
    const double min_us = call_us.front();
    buffer_q.sync_from_device();
    // KT_DUMP=<file>: the L_in valid output rows, raw bf16, to compare builds byte for byte
    if (const char* dump_path = getenv("KT_DUMP")) {
        std::ofstream dump(dump_path, std::ios::binary);
        dump.write(reinterpret_cast<const char*>(buffer_q.data()), (std::streamsize)((size_t)L_in * DQ * sizeof(bf16)));
    }

    MSG_BONDLINE(60);
    MSG_BOX_LINE(60, "NPU time with bare call: " << npu_time.first << " us");
    MSG_BONDLINE(60);
    {
        const double flops = 2.0 * L_in * (double)D * DQ;
        std::cout << "RESULT L=" << L_in << " Din=" << D << " Dout=" << DQ << " us=" << npu_time.first
                  << " TFLOPS=" << flops / (npu_time.first * 1e-6) / 1e12 << " min_us=" << min_us << std::endl;
    }

    buffer<bf16> q((size_t)L_ref * DQ);
    q.copy_from(buffer_q.data(), q.size());

    header_print("DEBUG", "Output of dequantization + q projection");
    
    header_print("DEBUG", "CPU reference");
    

    // vs the dequantized weights: the kernel's total arithmetic error.
    header_print("DEBUG", "vs fp32 matmul of the dequantized weights");
    print_error_metrics(get_error_metrics(q, q_ref));
    // vs both operands on the bfp16 grid (rounded half to even): what is left is the accumulation order and the output
    // rounding.
    header_print("DEBUG", "vs fp32 matmul of the bfp16-rounded x and weights");
    print_error_metrics(get_error_metrics(q, q_ref_bfp));

    // A rounding bias shows as mean(err) close to mean(|err|); noise has mean(err) much smaller than mean(|err|).
    {
        double sum_err = 0.0, sum_abs = 0.0, sum_ref = 0.0;
        for (size_t i = 0; i < q.size(); i++) {
            const double err = (double)(float)q[i] - (double)(float)q_ref[i];
            sum_err += err;
            sum_abs += std::fabs(err);
            sum_ref += std::fabs((double)(float)q_ref[i]);
        }
        const double n = (double)q.size();
        std::cout << "BIAS mean_err=" << sum_err / n << " mean_abs_err=" << sum_abs / n
                  << " mean_abs_ref=" << sum_ref / n << " ratio=" << (sum_abs > 0 ? sum_err / sum_abs : 0.0) << std::endl;
    }

    return 0;
}
