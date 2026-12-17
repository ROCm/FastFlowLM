// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Test of the Gemma4-26B-A4B prefill overlay: bfp16 dequant_mm (runtime m, K in steps of
// 256, fused SiLU / GELU-tanh GLU) and attention in ONE xclbin.
//
//   1. dequant_mm, Gemma4-26B-A4B's shapes, row counts 64 .. 2048: every row count bit for
//      bit against the overlay's own 2048-row run (m = 128), and against an fp64 reference.
//      Shapes with Din % 512 == 0 and no GLU also run on the standalone
//      dequant_mm_bfp16_rtm2_glu_512x512x512 (if built). It does the same arithmetic in
//      512-wide k tiles on plain-order blocks but for the weights' rounding: the overlay
//      (kernel/dq/q4_core.h DQ_RT 1, the default) takes the fp32 dequantized weight straight
//      to bfp16, the standalone through bf16 first. With --std-exact (an overlay built with
//      EXTRA_KFLAGS=-DDQ_RT=0) the standalone is the reference every row count matches bit
//      for bit; otherwise the overlay's fp64 error must stay within 2 % of the standalone's.
//      Fused GLU: the overlay gathers [up | gate] from the engine's piece layout
//      (glu_gather_dma) and is scored against fp64 beside plain dispatch + host GLU (the
//      engine's fallback); one GELU case has gates out to |gate| ~ 50.
//      XB: every shape and row count again with x as bfp16 A tiles converted on the host
//      (to_xb, the engine's to_bfp16 / xb_tile), bit for bit the bf16 x run (the cores'
//      conversion is the same); the GELU GLU shapes also with y leaving as bfp16 A tiles
//      (YB), byte for byte to_xb of the bf16 run's y.
//   2. switches dq <-> attn in both directions (dq at reduced m, GLU and XB / YB runs next
//      to a switch): dq bit for bit as above, attention (Gemma 4 sliding: 16 q / 8 kv
//      heads, dh 256, window --window, scale 1; --attn-l query rows from kv row
//      --attn-begin, q inside q|k|v rows as the engine has it) against the CPU reference
//      (cos >= 0.998) and its first run
//   3. soak: --soak dispatches per shape and x / y mode (bf16, XB, XB + YB), row counts,
//      shapes and modes in random order, each bit for bit against its reference
//   4. speed: overlay (bf16 x, XB x) vs standalone per shape
//   --global: attention is Gemma 4's global layers instead (16 q / 2 kv heads, dh 512,
//   causal: the window covers every kv row)
//
//   run.exe [--iters N] [--soak N] [--attn-l L] [--attn-begin B] [--window W] [--global] [--attn-only]
//           [--std-exact]

#include <bits/stdc++.h>
#include <boost/program_options.hpp>
#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "metrices.hpp"
#include "cpu_q4_k.hpp"          // dequant_mm_bfp16_rtm2_glu_512x512x512/host
#include "util.hpp"              // reorder_cpy
#include "seq_gen.hpp"           // gen_dequant_mm_rtm, glu_repack (standalone)
#include "attn_ref.hpp"          // attn_cpu_ref
#include "overlay_host.hpp"

namespace po = boost::program_options;
using clk = std::chrono::steady_clock;

static constexpr uint32_t LMAX = 2048;
static const bf16 SENTINEL = bf16(12345.0f);

template <typename F>
static double time_us(F&& f, int iters) {
    for (int i = 0; i < 2; i++) f();
    clk::time_point t0 = clk::now();
    for (int i = 0; i < iters; i++) f();
    return std::chrono::duration<double, std::micro>(clk::now() - t0).count() / iters;
}

/// @brief every 32 x 256 block into the decode kernel's order, in place
/// @note Mirrors q4k_relayout_for_mmul in
///       FLM_DLL/detail/gemma4_moe_npu/gemma4_moe_npu_def.hpp, which lays out
///       Gemma4-26B-A4B's weights. The overlay's dequant_mm reads this order
///       (kernel/dq/q4_core.h), the standalone the plain one.
static void relayout_for_mmul(u8* data, size_t bytes) {
    constexpr size_t BLOCK = 4736, SCALES = 0, QS = 512;
    assert(bytes % BLOCK == 0);
    for (size_t b = 0; b < bytes / BLOCK; b++) {
        u8* blk = data + b * BLOCK;
        std::array<u8, BLOCK> old;
        memcpy(old.data(), blk, BLOCK);
        for (int k = 0; k < 16; k++)                 // 16 columns per k step
            for (int t = 0; t < 2; t++)              // rows 16t .. 16t+15
                for (int c = 0; c < 16; c++)
                    memcpy(blk + QS + (k * 2 + t) * 128 + c * 8,
                           old.data() + QS + (k * 16 + c) * 16 + t * 8, 8);
        for (int h = 0; h < 2; h++)
            for (int t = 0; t < 2; t++)
                for (int a = 0; a < 4; a++)
                    memcpy(blk + SCALES + ((h * 2 + t) * 4 + a) * 16,
                           old.data() + SCALES + (4 * h + a) * 32 + 16 * t, 16);
    }
}

/// @brief one dequant_mm shape: random q4_k weights, the standalone's and
///        the overlay's copies of them, and the dequantized weights for fp64 references.
///        GLU shapes (act 3) are one expert's up|gate: canonical rows [up 512 | gate 512]
///        (glu_repack's slab); the engine keeps them as [up piece | gate piece] repeated
///        (interleave_rows in gemma4_moe_npu_def.hpp), the same 32-row blocks moved.
static bool is_glu(int act) { return act == overlay::DQ_ACT_GLU || act == overlay::DQ_ACT_GELU_GLU; }

/// gate activation of the GLU acts (gelu_pytorch_tanh for act 4)
static double glu_act(int act, double g) {
    if (act == overlay::DQ_ACT_GELU_GLU) return 0.5 * g * (1.0 + std::tanh(std::sqrt(2.0 / M_PI) * (g + 0.044715 * g * g * g)));
    return g / (1.0 + std::exp(-g));
}

struct dq_case {
    const char* name;
    uint32_t Din, Dout;
    int act;
    uint32_t piece;              // GLU: rows per [up | gate] piece of the engine layout
    uint32_t Dy;
    std::vector<bf16> w_deq;     // [Dout][Din], canonical row order
    buffer<u8> plain;            // packed q4_k, canonical row order, [row block][column block]

    dq_case(const char* name, uint32_t Din, uint32_t Dout, int act, uint32_t piece, uint32_t seed, float w_sigma = 0.02f)
        : name(name), Din(Din), Dout(Dout), act(act), piece(piece), Dy(is_glu(act) ? Dout / 2 : Dout) {
        buffer<bf16> w((size_t)Dout * Din), wd((size_t)Dout * Din);
        plain = buffer<u8>(q4_k_size((size_t)Din * Dout));
        std::mt19937 rng(seed);
        std::normal_distribution<float> dist(0.0f, w_sigma);
        for (size_t i = 0; i < w.size(); i++) w[i] = bf16(dist(rng));
        q4_k_quantize_pack(plain.data(), wd.data(), w.data(), Dout, Din);
        w_deq.assign(wd.data(), wd.data() + wd.size());
    }
    bool glu() const { return is_glu(act); }
    /// the standalone runs the same arithmetic (K % 512, no GLU: its sigmoid differs)
    bool standalone() const { return !glu() && Din % 512 == 0; }
    size_t bytes() const { return plain.size(); }

    /// the standalone's weights: pairs layout, glu_repack()ed for the GLU
    void fill_standalone(u8* dst) {
        if (!glu()) { reorder_cpy(dst, plain, Din, 2); return; }
        std::vector<u8> pairs(bytes());
        reorder_cpy(pairs.data(), plain, Din, 2);
        ::glu_repack(dst, pairs.data(), Din, Dout);
    }
    /// the overlay's weights: what the engine keeps (engine row order, pairs layout, relaid)
    void fill_overlay(u8* dst) {
        buffer<u8> eng(bytes());
        const size_t rb_bytes = bytes() / (Dout / QXNX_ROW_BLOCK_SIZE);
        if (!glu()) {
            memcpy(eng.data(), plain.data(), bytes());
        } else {
            const uint32_t half = Dout / 2 / QXNX_ROW_BLOCK_SIZE, pb = piece / QXNX_ROW_BLOCK_SIZE;
            assert(Dout / 2 % piece == 0 && piece % QXNX_ROW_BLOCK_SIZE == 0);
            u8* o = eng.data();
            for (uint32_t q = 0; q < half / pb; q++)
                for (uint32_t g = 0; g < 2; g++)            // up, then gate
                    for (uint32_t b = 0; b < pb; b++, o += rb_bytes)
                        memcpy(o, plain.data() + (size_t)(g * half + q * pb + b) * rb_bytes, rb_bytes);
        }
        reorder_cpy(dst, eng, Din, 2);
        relayout_for_mmul(dst, bytes());
    }
    /// fp64 truth of the first `rows` rows: y (plain) or act(gate) * up (GLU)
    std::vector<double> truth(const bf16* x, int rows) const {
        std::vector<double> t((size_t)rows * Dy);
        #pragma omp parallel for collapse(2)
        for (int l = 0; l < rows; l++)
            for (uint32_t n = 0; n < Dy; n++) {
                auto dot = [&](uint32_t r) {
                    double a = 0;
                    for (uint32_t k = 0; k < Din; k++) a += (double)(float)x[(size_t)l * Din + k] * (float)w_deq[(size_t)r * Din + k];
                    return a;
                };
                if (!glu()) { t[(size_t)l * Dy + n] = dot(n); continue; }
                const double up = dot(n), gate = dot(Dout / 2 + n);
                t[(size_t)l * Dy + n] = up * glu_act(act, gate);
            }
        return t;
    }
};

static double rel_rms(const bf16* got, const std::vector<double>& truth) {
    double e = 0, r = 0;
    for (size_t i = 0; i < truth.size(); i++) {
        const double d = (double)(float)got[i] - truth[i];
        e += d * d;
        r += truth[i] * truth[i];
    }
    return std::sqrt(e / r);
}

/// rows of `got` (pitch width) that differ from `ref` in the first `rows`
static size_t rows_differing(const bf16* got, const bf16* ref, uint32_t rows, uint32_t width) {
    size_t n = 0;
    for (uint32_t l = 0; l < rows; l++) n += memcmp(got + (size_t)l * width, ref + (size_t)l * width, width * sizeof(bf16)) != 0;
    return n;
}

/// rows in [from, to) that are no longer all SENTINEL
static size_t rows_written(const bf16* y, uint32_t from, uint32_t to, uint32_t width) {
    size_t n = 0;
    for (uint32_t l = from; l < to; l++)
        for (uint32_t i = 0; i < width; i++)
            if (std::bit_cast<uint16_t>(y[(size_t)l * width + i]) != std::bit_cast<uint16_t>(SENTINEL)) { n++; break; }
    return n;
}

/// @brief one row of bf16 to bfp16 blocks (exponent, 8 int8 mantissas: value q 2^(E - 133)),
///        bit for bit the cores' round-to-nearest-even conversion (convert_x_chunk) and the
///        engine's AVX-512 overlay_t::to_bfp16: E the block's largest exponent, plus one when
///        a positive value at E with significand 0x7F would round up to 128
static void to_bfp16(uint8_t* out, const bf16* x, uint32_t Din) {
    for (uint32_t k = 0; k < Din; k += 8, out += 9) {
        uint16_t b[8], e[8], sig[8];
        uint16_t E = 0;
        for (int i = 0; i < 8; i++) {
            b[i] = std::bit_cast<uint16_t>(x[k + i]);
            e[i] = (b[i] >> 7) & 0xFF;
            sig[i] = e[i] ? (uint16_t)((b[i] & 0x7F) | 0x80) : 0;
            E = std::max(E, e[i]);
        }
        bool up = false;
        for (int i = 0; i < 8; i++) up |= e[i] && e[i] == E && (b[i] & 0x807F) == 0x7F;
        E += up;
        out[0] = (uint8_t)E;
        for (int i = 0; i < 8; i++) {
            const uint16_t sh = std::min<uint16_t>(E - e[i] + 1, 9);
            const uint16_t q = (uint16_t)(sig[i] + (1u << (sh - 1)) - 1 + ((sig[i] >> sh) & 1)) >> sh;
            out[1 + i] = (uint8_t)(int8_t)((b[i] & 0x8000) ? -(int)q : (int)q);
        }
    }
}

/// @brief byte of row r, k8 block (8 values) kb in the XB layout of `covered` rows:
///        [D / 256 k slices][covered / 16 row tiles][32 k8][16 rows][9 B]
static size_t xb_at(uint32_t covered, uint32_t r, uint32_t kb) {
    return (size_t)(kb / 32) * covered * 288 + (size_t)(r / 16) * 4608 + (size_t)(kb % 32) * 144 + (size_t)(r % 16) * 9;
}

/// @brief `covered` rows of x (D wide) in the XB layout (covered * D * 9 / 8 bytes)
static void to_xb(uint8_t* out, const bf16* x, uint32_t covered, uint32_t D) {
    #pragma omp parallel
    {
        std::vector<uint8_t> row((size_t)D / 8 * 9);
        #pragma omp for
        for (uint32_t r = 0; r < covered; r++) {
            to_bfp16(row.data(), x + (size_t)r * D, D);
            for (uint32_t kb = 0; kb < D / 8; kb++) memcpy(out + xb_at(covered, r, kb), row.data() + (size_t)kb * 9, 9);
        }
    }
}

int main(int argc, char** argv) {
    po::options_description desc("Allowed options");
    desc.add_options()("iters,i", po::value<int>()->default_value(20), "timing iterations")
        ("soak", po::value<int>()->default_value(400), "soak dispatches per shape")
        ("attn-l", po::value<int>()->default_value(512), "attention query rows (multiple of 128)")
        ("attn-begin", po::value<int>()->default_value(0), "kv row of the first query row")
        ("window", po::value<int>()->default_value(1024), "sliding window (multiple of 128)")
        ("global", "global attention (dh 512, 16 q / 2 kv heads, causal) instead of sliding")
        ("attn-only", "only the attention checks (after one dq run) and its speed")
        ("std-exact", "the overlay's dq kernels built with -DDQ_RT=0: bit for bit the standalone");
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    const int ITERS = vm["iters"].as<int>();
    const int SOAK = vm["soak"].as<int>();
    const int AL = vm["attn-l"].as<int>();
    const int AB = vm["attn-begin"].as<int>();
    const int WINDOW = vm["window"].as<int>();
    const bool ATTN_ONLY = vm.count("attn-only") > 0;
    const bool GLOBAL = vm.count("global") > 0;
    const bool STD_EXACT = vm.count("std-exact") > 0;
    const int OP_AT = GLOBAL ? overlay::OP_ATTN_G : overlay::OP_ATTN;

    xrt::device device(0);
    npu_xclbin_manager mgr(device_npu2, &device, false);
    const char* STD_XCLBIN = "../../dequant_mm_bfp16_rtm2_glu_512x512x512/build/xclbins/dequant_mm.xclbin";
    const bool have_std = std::filesystem::exists(STD_XCLBIN);
    npu_app_manager* std_mgr = have_std ? mgr.register_xclbin(STD_XCLBIN) : nullptr;
    npu_app_manager* ovl_mgr = mgr.register_xclbin("build/xclbins/overlay.xclbin");
    if (!have_std) std::cout << "[note] no standalone dequant_mm xclbin: overlay-only references" << std::endl;
    if (!have_std && STD_EXACT) { std::cout << "--std-exact needs " << STD_XCLBIN << std::endl; return 1; }

    // ---- Gemma4-26B-A4B's dequant_mm shapes (Dout padded to 512: 2816 -> 3072) ---------
    // 0 .. 4 keep the roles the switch tests below use: qkv, o, expert down, expert GLU, dense GLU
    std::vector<std::unique_ptr<dq_case>> cases;
    cases.push_back(std::make_unique<dq_case>("qkv sliding 2816 -> 8192", 2816, 8192, 0, 0, 1));
    cases.push_back(std::make_unique<dq_case>("o sliding 4096 -> 3072", 4096, 3072, 0, 0, 2));
    cases.push_back(std::make_unique<dq_case>("expert down 768 -> 3072", 768, 3072, 0, 0, 3));
    cases.push_back(std::make_unique<dq_case>("expert up|gate GELU GLU (pieces 64)", 2816, 1536, 4, 64, 4));
    cases.push_back(std::make_unique<dq_case>("dense up|gate GELU GLU (pieces 256)", 2816, 4608, 4, 256, 5));
    cases.push_back(std::make_unique<dq_case>("qk global 2816 -> 9216", 2816, 9216, 0, 0, 6));
    cases.push_back(std::make_unique<dq_case>("o global 8192 -> 3072", 8192, 3072, 0, 0, 7));
    cases.push_back(std::make_unique<dq_case>("dense down 2304 -> 3072", 2304, 3072, 0, 0, 8));
    cases.push_back(std::make_unique<dq_case>("GELU GLU, gates to |50| (w sigma 0.2)", 2816, 1536, 4, 64, 9, 0.2f));
    cases.push_back(std::make_unique<dq_case>("SiLU GLU 2048 -> 1024 (act 3)", 2048, 1024, 3, 64, 10));
    const std::vector<uint32_t> rowsets = {64, 128, 200, 264, 512, 520, 1032, 1536, 2048};
    const uint32_t DIN_MAX = 8192, DY_MAX = 9216;

    buffer<bf16> x_host((size_t)LMAX * DIN_MAX);
    {
        std::mt19937 rng(99);
        std::normal_distribution<float> xd(0.0f, 1.0f);
        for (size_t i = 0; i < x_host.size(); i++) x_host[i] = bf16(xd(rng));
    }
    // x is [LMAX][Din] for every shape: the first LMAX * Din values of x_host

    // ---- attention data (Gemma 4 sliding: 16 q / 8 kv heads, dh 256; global: 2 kv heads, dh 512) --
    // q sits in q|k|v rows (row pitch Q_STRIDE), o rows are DQ wide; kv = K then V as bfp16
    // tiles of 16 keys, head-major (kv_bfp16.hpp), KV_ROWS per head; query row r at kv row AB + r
    if (AL % 128 != 0 || AL <= 0 || AB < 0 || WINDOW % 128 != 0 || WINDOW <= 0) {
        std::cout << "--attn-l / --window must be positive multiples of 128, --attn-begin >= 0" << std::endl;
        return 1;
    }
    const int HEADS = 16, KV_HEADS = GLOBAL ? 2 : 8, DH = GLOBAL ? 512 : 256;
    const int DQ = HEADS * DH, DK = KV_HEADS * DH, Q_STRIDE = DQ + 2 * DK;
    const int KV_ROWS = (AB + AL + 128 + 15) / 16 * 16;   // the kernel reads up to AB + AL + 127
    // global: the engine passes its cache rows as the window, which covers every key
    const int AT_WINDOW = GLOBAL ? (KV_ROWS + 127) / 128 * 128 : WINDOW;
    const int KV_USED = AB + AL;
    buffer<bf16> q_host((size_t)AL * DQ), k_host((size_t)KV_USED * DK), v_host((size_t)KV_USED * DK);
    {
        // q, k ~ N(0, 0.3^2): scores ~ N(0, 1.5^2) with no 1/sqrt(dh) (Gemma's q / k norms)
        std::mt19937 rng(32);
        std::normal_distribution<float> qk(0.0f, 0.3f), vd(0.0f, 1.0f);
        for (size_t i = 0; i < q_host.size(); i++) q_host[i] = (bf16)qk(rng);
        for (size_t i = 0; i < k_host.size(); i++) k_host[i] = (bf16)qk(rng);
        for (size_t i = 0; i < v_host.size(); i++) v_host[i] = (bf16)vd(rng);
    }
    const size_t KV_HALF = kv_bfp16_bytes(KV_ROWS, DH) * KV_HEADS / sizeof(bf16);   // bf16 units of K (or V)
    buffer<bf16> kv_host(2 * KV_HALF);
    {
        uint8_t* kv8 = (uint8_t*)kv_host.data();
        std::vector<float> kt(16 * DH), vt(16 * DH);
        for (int h = 0; h < KV_HEADS; h++)
            for (int t = 0; t < KV_ROWS; t += 16) {
                for (int r = 0; r < 16; r++)
                    for (int c = 0; c < DH; c++) {
                        const size_t i = (size_t)(t + r) * DK + h * DH + c;
                        const bool used = t + r < KV_USED;   // finite junk past KV_USED
                        kt[r * DH + c] = used ? (float)k_host[i] : ((c & 1) ? 64.0f : -64.0f);
                        vt[r * DH + c] = used ? (float)v_host[i] : ((c & 1) ? -64.0f : 64.0f);
                    }
                uint8_t* tile = kv8 + kv_bfp16_bytes((size_t)h * KV_ROWS + t, DH);
                kv_pack_tile(tile, tile + KV_HALF * sizeof(bf16), kt.data(), vt.data(), DH, DH);
            }
    }
    buffer<bf16> q_rows((size_t)AL * Q_STRIDE);
    for (size_t i = 0; i < q_rows.size(); i++) q_rows[i] = (bf16)99.0f;        // k|v part of the rows: never read
    for (int r = 0; r < AL; r++) memcpy(q_rows.data() + (size_t)r * Q_STRIDE, q_host.data() + (size_t)r * DQ, DQ * sizeof(bf16));
    buffer<bf16> o_cpu((size_t)AL * DQ);
    {
        attn_ref_config cfg;
        cfg.dh = DH;
        cfg.n_q_heads = HEADS;
        cfg.n_kv_heads = KV_HEADS;
        cfg.window_size = AT_WINDOW;
        cfg.scale = 1.0f;
        attn_cpu_ref(o_cpu, q_host, k_host, v_host, AL, AB, cfg);
    }

    bool pass = true;
    std::cout << std::fixed;

    // ---- standalone references, all first: the overlay must start from a full
    //      switch after another xclbin ran ------------------------------------------------
    // ref: what every run of a shape matches bit for bit (the standalone's with --std-exact,
    // otherwise the overlay's own m = 128 run); std_ref: the standalone's
    std::vector<std::vector<bf16>> ref(cases.size()), std_ref(cases.size());
    std::vector<double> t_std(cases.size(), 0.0);
    if (have_std && !ATTN_ONLY) {
        npu_app std0 = std_mgr->create_app();
        buffer<bf16> s_x = std0.create_bo_buffer<bf16>((size_t)LMAX * DIN_MAX);
        buffer<bf16> s_y = std0.create_bo_buffer<bf16>((size_t)LMAX * DY_MAX);
        s_x.copy_from(x_host.data(), x_host.size());
        s_x.sync_to_device();
        for (size_t ci = 0; ci < cases.size(); ci++) {
            dq_case& c = *cases[ci];
            if (!c.standalone()) continue;
            npu_app app = std_mgr->create_app();
            gen_dequant_mm_rtm(app.seq(), LMAX, c.Din, c.Dout, 0, 0, c.act);
            buffer<u8> s_w = std0.create_bo_buffer<u8>(c.bytes());
            c.fill_standalone(s_w.data());
            s_w.sync_to_device();
            s_y.memset(SENTINEL);
            s_y.sync_to_device();
            ert_cmd_state st = app(s_y, s_x, s_w);
            s_y.sync_from_device();
            if (st != ERT_CMD_STATE_COMPLETED) { std::cout << "[ref] " << c.name << ": state " << app.cmd_state_map[st] << std::endl; return 1; }
            std_ref[ci].assign(s_y.data(), s_y.data() + (size_t)LMAX * c.Dy);
            if (STD_EXACT) ref[ci] = std_ref[ci];
            t_std[ci] = time_us([&] { app(s_y, s_x, s_w); }, ITERS);
        }
    }

    // ---- overlay buffers and apps --------------------------------------------------------
    int cfg = -1;
    npu_app first = ovl_mgr->create_app();
    overlay::gen_dq_run(first.seq(), cfg, LMAX, cases[0]->Din, cases[0]->Dout, 0, 0, 0);   // full switch (fresh xclbin)
    buffer<bf16> o_x = first.create_bo_buffer<bf16>((size_t)LMAX * DIN_MAX);
    buffer<bf16> o_y = first.create_bo_buffer<bf16>((size_t)LMAX * DY_MAX);
    o_x.copy_from(x_host.data(), x_host.size());
    o_x.sync_to_device();
    std::vector<buffer<u8>> o_w;
    for (auto& c : cases) {
        o_w.push_back(first.create_bo_buffer<u8>(c->bytes()));
        c->fill_overlay(o_w.back().data());
        o_w.back().sync_to_device();
    }
    buffer<bf16> o_o = first.create_bo_buffer<bf16>((size_t)AL * DQ);
    buffer<bf16> o_q = first.create_bo_buffer<bf16>((size_t)AL * Q_STRIDE);
    buffer<bf16> o_kv = first.create_bo_buffer<bf16>(kv_host.size());
    o_q.copy_from(q_rows.data(), q_rows.size());
    o_kv.copy_from(kv_host.data(), kv_host.size());
    o_q.sync_to_device();
    o_kv.sync_to_device();

    // a dq app that expects the array configured as `from`
    auto make_dq = [&](int from, size_t ci, uint32_t rows, bool xb = false, bool yb = false) {
        auto app = std::make_unique<npu_app>(ovl_mgr->create_app());
        const dq_case& c = *cases[ci];
        overlay::gen_dq_run(app->seq(), from, rows, c.Din, c.Dout, 0, 0, c.act, c.glu() ? c.piece : 0, xb, yb);
        return app;
    };
    // XB x of x_host's first `covered` rows, per (Din, covered): the layout depends on both
    std::map<std::pair<uint32_t, uint32_t>, buffer<bf16>> xb_x;
    auto xb_x_of = [&](uint32_t Din, uint32_t covered) -> buffer<bf16>& {
        auto it = xb_x.find({Din, covered});
        if (it != xb_x.end()) return it->second;
        buffer<bf16> b = first.create_bo_buffer<bf16>((size_t)covered * Din * 9 / 16);
        to_xb((uint8_t*)b.data(), x_host.data(), covered, Din);
        b.sync_to_device();
        return xb_x.emplace(std::make_pair(Din, covered), std::move(b)).first->second;
    };
    // YB: the expected y, to_xb of the reference's first `covered` rows, per (shape, covered)
    std::map<std::pair<size_t, uint32_t>, std::vector<uint8_t>> yb_ref;
    auto yb_ref_of = [&](size_t ci, uint32_t covered) -> const std::vector<uint8_t>& {
        auto it = yb_ref.find({ci, covered});
        if (it != yb_ref.end()) return it->second;
        const dq_case& c = *cases[ci];
        std::vector<uint8_t> e((size_t)covered * c.Dy * 9 / 8);
        to_xb(e.data(), ref[ci].data(), covered, c.Dy);
        return yb_ref.emplace(std::make_pair(ci, covered), std::move(e)).first->second;
    };
    auto make_attn = [&](int from) {
        auto app = std::make_unique<npu_app>(ovl_mgr->create_app());
        if (GLOBAL)
            overlay::gen_attn_g_run(app->seq(), from, AB, AL, AT_WINDOW, Q_STRIDE, DQ, KV_ROWS, KV_HALF, HEADS,
                                    KV_HEADS, DH);
        else
            overlay::gen_attn_run(app->seq(), from, AB, AL, AT_WINDOW, Q_STRIDE, DQ, KV_ROWS, KV_HALF, HEADS,
                                  KV_HEADS, DH);
        return app;
    };
    // run a dq app; bit for bit against the standalone on `rows` rows, nothing past `covered` written
    auto run_dq = [&](npu_app& app, size_t ci, uint32_t rows, const std::string& label, bool quiet = false) {
        const dq_case& c = *cases[ci];
        const uint32_t covered = overlay::rtm_pick_geometry(rows).covered;
        std::fill(o_y.data(), o_y.data() + (size_t)LMAX * c.Dy, SENTINEL);
        o_y.sync_to_device();
        ert_cmd_state st = app(o_y, o_x, o_w[ci]);
        o_y.sync_from_device();
        const size_t bad = rows_differing(o_y.data(), ref[ci].data(), rows, c.Dy);
        const size_t over = rows_written(o_y.data(), covered, LMAX, c.Dy);
        const bool ok = st == ERT_CMD_STATE_COMPLETED && bad == 0 && over == 0;
        if (!ok || !quiet)
            std::cout << "[check] " << std::left << std::setw(44) << label << " rows " << std::setw(5) << rows
                      << (st == ERT_CMD_STATE_COMPLETED ? "" : " state " + std::string(app.cmd_state_map[st]))
                      << " rows != ref " << bad << ", written past covered " << over << (ok ? "  OK" : "  FAIL") << std::endl;
        return ok;
    };
    // an XB run (x as bfp16 A tiles; yb: y too): bit for bit the bf16 x run (ref), nothing
    // past the covered rows written
    auto run_dq_xb = [&](npu_app& app, size_t ci, uint32_t rows, bool yb, const std::string& label, bool quiet = false) {
        const dq_case& c = *cases[ci];
        const uint32_t covered = overlay::rtm_pick_geometry(rows).covered;
        buffer<bf16>& xb = xb_x_of(c.Din, covered);
        std::fill(o_y.data(), o_y.data() + (size_t)LMAX * c.Dy, SENTINEL);
        o_y.sync_to_device();
        ert_cmd_state st = app(o_y, xb, o_w[ci]);
        o_y.sync_from_device();
        size_t bad = 0, over = 0;
        if (yb) {
            // rows of the XB y whose 9-byte records differ from to_xb of the reference
            const std::vector<uint8_t>& e = yb_ref_of(ci, covered);
            const uint8_t* got = (const uint8_t*)o_y.data();
            for (uint32_t r = 0; r < rows; r++)
                for (uint32_t kb = 0; kb < c.Dy / 8; kb++)
                    if (memcmp(got + xb_at(covered, r, kb), e.data() + xb_at(covered, r, kb), 9)) { bad++; break; }
            for (size_t i = (size_t)covered * c.Dy * 9 / 16; i < (size_t)LMAX * c.Dy; i++)
                over += std::bit_cast<uint16_t>(o_y[i]) != std::bit_cast<uint16_t>(SENTINEL);
        } else {
            bad = rows_differing(o_y.data(), ref[ci].data(), rows, c.Dy);
            over = rows_written(o_y.data(), covered, LMAX, c.Dy);
        }
        const bool ok = st == ERT_CMD_STATE_COMPLETED && bad == 0 && over == 0;
        if (!ok || !quiet)
            std::cout << "[check] " << std::left << std::setw(44) << label << " rows " << std::setw(5) << rows
                      << (st == ERT_CMD_STATE_COMPLETED ? "" : " state " + std::string(app.cmd_state_map[st]))
                      << " rows != ref " << bad << ", written past covered " << over << (ok ? "  OK" : "  FAIL") << std::endl;
        return ok;
    };
    std::vector<bf16> attn_first;
    auto run_at = [&](npu_app& app, const std::string& label) {
        o_o.memset((bf16)-1.0f);
        o_o.sync_to_device();
        ert_cmd_state st = app(o_o, o_q, o_kv);
        o_o.sync_from_device();
        buffer<bf16> g((size_t)AL * DQ), c((size_t)AL * DQ);
        g.copy_from(o_o.data(), g.size());
        c.copy_from(o_cpu.data(), c.size());
        error_metrics m = get_error_metrics(g, c);
        if (attn_first.empty()) attn_first.assign(o_o.data(), o_o.data() + g.size());
        const size_t diff = rows_differing(o_o.data(), attn_first.data(), AL, DQ);
        // 0.998: with every row over a full 1024-key window of random v, the bf16
        // probabilities alone leave the cosine at ~0.999 (rows over fewer keys: 0.9995)
        const bool ok = st == ERT_CMD_STATE_COMPLETED && m.CosineSimilarity >= 0.998f && diff == 0;
        // the worst (row, head) by cosine: a masking error shows as a few far-off ones
        double worst = 2.0;
        int worst_r = -1, worst_h = -1;
        for (int r = 0; r < AL; r++)
            for (int h = 0; h < HEADS; h++) {
                double gc = 0, gg = 0, cc = 0;
                for (int e = 0; e < DH; e++) {
                    const double a = (float)g[(size_t)r * DQ + h * DH + e], b = (float)c[(size_t)r * DQ + h * DH + e];
                    gc += a * b; gg += a * a; cc += b * b;
                }
                const double cs = gc / std::sqrt(gg * cc + 1e-30);
                if (cs < worst) { worst = cs; worst_r = r; worst_h = h; }
            }
        std::cout << "[check] " << std::left << std::setw(44) << label << " cos vs CPU " << std::setprecision(6)
                  << m.CosineSimilarity << " (worst row " << worst_r << " head " << worst_h << ": " << worst
                  << "), rows != first run " << diff << (ok ? "  OK" : "  FAIL") << std::endl;
        return ok;
    };

    // ---- --attn-only: a dq run (full switch), then attention after a switch and without ----
    if (ATTN_ONLY) {
        const ert_cmd_state st = first(o_y, o_x, o_w[0]);
        pass &= st == ERT_CMD_STATE_COMPLETED;
        o_y.sync_from_device();
        const std::vector<bf16> y_first(o_y.data(), o_y.data() + (size_t)LMAX * cases[0]->Dy);
        auto at_sw = make_attn(overlay::OP_DQ), at_ns = make_attn(OP_AT), at_full = make_attn(-1);
        auto dq_sw = make_dq(OP_AT, 3, 264);
        auto dq0_sw = make_dq(OP_AT, 0, LMAX);
        pass &= run_at(*at_sw, "attn (switch from dq)");
        pass &= run_at(*at_ns, "attn (no switch)");
        pass &= run_at(*at_ns, "attn (no switch, again)");
        {
            // back to dq after attention: bit for bit what the fresh full switch computed
            std::fill(o_y.data(), o_y.data() + (size_t)LMAX * cases[0]->Dy, SENTINEL);
            o_y.sync_to_device();
            const ert_cmd_state s2 = (*dq0_sw)(o_y, o_x, o_w[0]);
            o_y.sync_from_device();
            const size_t bad = rows_differing(o_y.data(), y_first.data(), LMAX, cases[0]->Dy);
            const bool ok = s2 == ERT_CMD_STATE_COMPLETED && bad == 0;
            std::cout << "[check] dq (switch from attn) rows != first dq run " << bad << (ok ? "  OK" : "  FAIL") << std::endl;
            pass &= ok;
        }
        pass &= run_at(*at_sw, "attn (switch from dq, again)");
        pass &= run_at(*at_full, "attn (full switch)");
        std::cout << "[check] " << (pass ? "PASSED" : "FAILED") << std::endl;
        if (!pass) return 1;
        std::cout << std::setprecision(0);
        const double t_at = time_us([&] { (*at_ns)(o_o, o_q, o_kv); }, ITERS);
        const double t_dq = time_us([&] { (*dq_sw)(o_y, o_x, o_w[3]); (*at_sw)(o_o, o_q, o_kv); }, ITERS);
        std::cout << "[speed] attention L " << AL << " from kv row " << AB << ", window " << AT_WINDOW << ": " << t_at
                  << " us per run (16 heads" << (GLOBAL ? ", global" : "") << "); dq GLU 264 rows + switch + attention + switch: "
                  << t_dq << " us" << std::endl;
        return 0;
    }

    // ---- 1. shapes x row counts, bit for bit; fp64 error ------------------------------
    // apps[ci][ri]: built for an array configured for dq (they run back to back)
    std::vector<std::vector<std::unique_ptr<npu_app>>> apps(cases.size()), apps_xb(cases.size()), apps_yb(cases.size());
    auto has_yb = [&](size_t ci) { return cases[ci]->act == overlay::DQ_ACT_GELU_GLU; };
    for (size_t ci = 0; ci < cases.size(); ci++)
        for (uint32_t rows : rowsets) {
            apps[ci].push_back(make_dq(overlay::OP_DQ, ci, rows));
            apps_xb[ci].push_back(make_dq(overlay::OP_DQ, ci, rows, true));
            if (has_yb(ci)) apps_yb[ci].push_back(make_dq(overlay::OP_DQ, ci, rows, true, true));
        }
    // the shapes without a bit-exact standalone reference: the overlay's own m = 128 run
    // (LMAX rows) is the reference every row count matches bit for bit
    auto own_ref = [&](size_t ci) {
        const dq_case& c = *cases[ci];
        std::fill(o_y.data(), o_y.data() + (size_t)LMAX * c.Dy, SENTINEL);
        o_y.sync_to_device();
        (*apps[ci].back())(o_y, o_x, o_w[ci]);
        o_y.sync_from_device();
        ref[ci].assign(o_y.data(), o_y.data() + (size_t)LMAX * c.Dy);
    };
    // the full-switch app (fresh xclbin) first; with no standalone reference, it is then
    // checked against the next (no switch) run of the same shape
    std::vector<bf16> first_y;
    if (ref[0].empty()) {
        std::fill(o_y.data(), o_y.data() + (size_t)LMAX * cases[0]->Dy, SENTINEL);
        o_y.sync_to_device();
        const ert_cmd_state st = first(o_y, o_x, o_w[0]);
        o_y.sync_from_device();
        first_y.assign(o_y.data(), o_y.data() + (size_t)LMAX * cases[0]->Dy);
        pass &= st == ERT_CMD_STATE_COMPLETED;
    } else {
        pass &= run_dq(first, 0, LMAX, std::string(cases[0]->name) + " (full switch)");
    }
    const int NT = 32;     // rows scored against fp64
    for (size_t ci = 0; ci < cases.size(); ci++) {
        dq_case& c = *cases[ci];
        const std::vector<double> t = c.truth(x_host.data(), NT);
        if (ref[ci].empty()) own_ref(ci);
        else std::cout << "[std] " << c.name << ": every row count against the standalone" << std::endl;
        bool std_ok = true;
        if (!std_ref[ci].empty() && !STD_EXACT) {
            // DQ_RT 1: one rounding of the weights where the standalone makes two; as accurate
            const double eo = rel_rms(ref[ci].data(), t), es = rel_rms(std_ref[ci].data(), t);
            const size_t diff = rows_differing(ref[ci].data(), std_ref[ci].data(), LMAX, c.Dy);
            std_ok = eo <= 1.02 * es;
            std::cout << "[std] " << std::left << std::setw(45) << c.name << " fp64 rel-rms " << std::setprecision(4)
                      << 100 * eo << " % vs standalone " << 100 * es << " % (rows != standalone " << diff
                      << ": weights rounded once, DQ_RT 1)" << (std_ok ? "  OK" : "  FAIL") << std::endl;
        }
        pass &= std_ok;
        if (ci == 0 && !first_y.empty()) {
            const bool ok = first_y == ref[0];
            std::cout << "[check] " << c.name << " (full switch) == next run" << (ok ? "  OK" : "  FAIL") << std::endl;
            pass &= ok;
        }
        for (size_t ri = 0; ri < rowsets.size(); ri++) pass &= run_dq(*apps[ci][ri], ci, rowsets[ri], c.name);
        const double e = rel_rms(ref[ci].data(), t);
        std::cout << "[fp64] " << std::left << std::setw(45) << c.name << " rel-rms " << std::setprecision(4) << 100 * e << " %";
        bool ok = e < (c.glu() ? 0.035 : 0.025);
        if (c.glu()) {
            // the engine's fallback: plain dispatch on the same weights, host GLU (silu
            // / gelu rounded to bf16, then * up: gemma4_moe_cpu_functions.hpp gelu_glu)
            npu_app plain = ovl_mgr->create_app();
            int from = overlay::OP_DQ;
            overlay::gen_dq_run(plain.seq(), from, LMAX, c.Din, c.Dout, 0, 0, 0);
            o_y.sync_to_device();
            plain(o_y, o_x, o_w[ci]);
            o_y.sync_from_device();
            std::vector<bf16> hid((size_t)NT * c.Dy);
            for (int l = 0; l < NT; l++) {
                const bf16* f = o_y.data() + (size_t)l * c.Dout;
                for (uint32_t s = 0; s < c.Dy / c.piece; s++)
                    for (uint32_t i = 0; i < c.piece; i++) {
                        const float up = (float)f[s * 2 * c.piece + i], g = (float)f[s * 2 * c.piece + c.piece + i];
                        const float a = (float)(bf16)glu_act(c.act, g);
                        hid[(size_t)l * c.Dy + s * c.piece + i] = (bf16)(a * up);
                    }
            }
            std::cout << "  (plain + host GLU " << 100 * rel_rms(hid.data(), t) << " %)";
        }
        std::cout << (ok ? "  OK" : "  FAIL") << std::endl;
        pass &= ok;
        for (size_t ri = 0; ri < rowsets.size(); ri++)
            pass &= run_dq_xb(*apps_xb[ci][ri], ci, rowsets[ri], false, std::string(c.name) + " XB");
        if (has_yb(ci))
            for (size_t ri = 0; ri < rowsets.size(); ri++)
                pass &= run_dq_xb(*apps_yb[ci][ri], ci, rowsets[ri], true, std::string(c.name) + " XB + YB");
    }

    // ---- 2. switches dq <-> attn ---------------------------------------------------------
    {
        auto at_sw = make_attn(overlay::OP_DQ);
        auto at_ns = make_attn(OP_AT);
        auto glu_from_attn = make_dq(OP_AT, 3, 264);     // GLU, m 80, right after attention
        auto kvqg_from_attn = make_dq(OP_AT, 0, 520);    // m 48
        auto down_from_attn = make_dq(OP_AT, 2, LMAX);   // m 128
        auto o_full = make_dq(-1, 1, 1032);                          // full switch, from attention
        pass &= run_at(*at_sw, "attn (switch from dq GLU)");        // the array is on dq, last run: GLU
        pass &= run_at(*at_ns, "attn (no switch)");
        pass &= run_dq(*glu_from_attn, 3, 264, "dq GLU (switch from attn)");
        pass &= run_at(*at_sw, "attn (switch from dq GLU m 80)");
        pass &= run_dq(*kvqg_from_attn, 0, 520, "dq kvqg (switch from attn)");
        pass &= run_dq(*apps[4][3], 4, rowsets[3], "dq GLU (no switch)");
        pass &= run_dq(*apps[1][0], 1, rowsets[0], "dq o m 16 (no switch)");
        pass &= run_at(*at_sw, "attn (switch from dq m 16)");
        pass &= run_dq(*down_from_attn, 2, LMAX, "dq down (switch from attn)");
        pass &= run_at(*at_sw, "attn (switch from dq m 128)");
        pass &= run_dq(*o_full, 1, 1032, "dq o (full switch from attn)");
        pass &= run_dq(*apps[3][8], 3, rowsets[8], "dq GLU (no switch)");
        // XB / YB runs next to switches, in the engine's order (qkv, attention, o, dense
        // up|gate, dense down), and the bf16 runs after them
        auto o_xb_from_attn = make_dq(OP_AT, 1, 1032, true);
        auto glu_yb_from_attn = make_dq(OP_AT, 4, 520, true, true);
        auto qkv_xb_from_attn = make_dq(OP_AT, 0, 2048, true);
        pass &= run_dq_xb(*apps_xb[0][6], 0, rowsets[6], false, "dq qkv XB (no switch)");
        pass &= run_at(*at_sw, "attn (switch from dq XB)");
        pass &= run_dq_xb(*o_xb_from_attn, 1, 1032, false, "dq o XB (switch from attn)");
        pass &= run_dq_xb(*apps_yb[4][6], 4, rowsets[6], true, "dq GLU XB + YB (no switch)");
        pass &= run_dq_xb(*apps_xb[7][6], 7, rowsets[6], false, "dq down XB (no switch)");
        pass &= run_dq(*apps[1][6], 1, rowsets[6], "dq o (no switch, after XB)");
        pass &= run_dq_xb(*apps_yb[3][2], 3, rowsets[2], true, "dq GLU XB + YB m 64 (no switch)");
        pass &= run_dq(*apps[3][2], 3, rowsets[2], "dq GLU (no switch, after YB)");
        pass &= run_dq_xb(*apps_yb[3][2], 3, rowsets[2], true, "dq GLU XB + YB m 64 (no switch)");
        pass &= run_at(*at_sw, "attn (switch from dq YB)");
        pass &= run_dq_xb(*glu_yb_from_attn, 4, 520, true, "dq GLU XB + YB (switch from attn)");
        pass &= run_at(*at_sw, "attn (switch from dq YB)");
        pass &= run_dq_xb(*qkv_xb_from_attn, 0, 2048, false, "dq qkv XB (switch from attn)");
        pass &= run_dq(*apps[0][8], 0, rowsets[8], "dq qkv (no switch, after XB)");
    }
    std::cout << "[check] " << (pass ? "PASSED" : "FAILED") << std::endl;
    if (!pass) return 1;

    // ---- 3. soak -------------------------------------------------------------------------
    {
        std::mt19937 rng(5);
        // (shape, row count, mode): 0 bf16 x, 1 XB x, 2 XB x + YB y (GELU GLU shapes)
        std::vector<std::tuple<size_t, size_t, int>> order;
        for (size_t ci = 0; ci < cases.size(); ci++)
            for (int mode = 0; mode < (has_yb(ci) ? 3 : 2); mode++)
                for (int k = 0; k < SOAK; k++) order.push_back({ci, k % rowsets.size(), mode});
        std::shuffle(order.begin(), order.end(), rng);
        size_t fails = 0;
        const clk::time_point t0 = clk::now();
        for (auto [ci, ri, mode] : order) {
            const std::string label = std::string(cases[ci]->name) + (mode == 0 ? "" : mode == 1 ? " XB" : " XB + YB");
            if (mode == 0) fails += !run_dq(*apps[ci][ri], ci, rowsets[ri], label, true);
            else fails += !run_dq_xb(*(mode == 1 ? apps_xb : apps_yb)[ci][ri], ci, rowsets[ri], mode == 2, label, true);
        }
        std::cout << "[soak] " << order.size() << " dispatches (" << SOAK << " per shape and mode, random shapes, modes and row counts) in "
                  << std::setprecision(1) << std::chrono::duration<double>(clk::now() - t0).count() << " s: "
                  << fails << " failed" << (fails ? "  FAIL" : "  OK") << std::endl;
        if (fails) return 1;
    }

    // ---- 4. speed --------------------------------------------------------------------------
    std::cout << std::setprecision(0);
    for (size_t ci = 0; ci < cases.size(); ci++) {
        const dq_case& c = *cases[ci];
        auto& a2048 = *apps[ci].back();
        auto& a264 = *apps[ci][3];
        const double t_full = time_us([&] { a2048(o_y, o_x, o_w[ci]); }, ITERS);
        const double t_264 = time_us([&] { a264(o_y, o_x, o_w[ci]); }, ITERS);
        auto& a128 = *apps[ci][1];
        const double t_128 = time_us([&] { a128(o_y, o_x, o_w[ci]); }, ITERS);
        buffer<bf16>& xb = xb_x_of(c.Din, LMAX);
        const double t_xb = time_us([&] { (*apps_xb[ci].back())(o_y, xb, o_w[ci]); }, ITERS);
        const double tops = 2.0 * LMAX * c.Din * c.Dout / t_full / 1e6;
        std::cout << "[speed] " << std::left << std::setw(40) << c.name << " 2048 rows: overlay " << t_full << " us ("
                  << std::setprecision(1) << tops << std::setprecision(0) << " TOPS), XB x " << t_xb << " us";
        if (t_std[ci] > 0) std::cout << ", standalone " << t_std[ci] << " us";
        std::cout << "; 264 rows: overlay " << t_264 << " us; 128 rows: " << t_128 << " us ("
                  << std::setprecision(1) << 2.0 * 128 * c.Din * c.Dout / t_128 / 1e6 << std::setprecision(0)
                  << " TOPS)" << std::endl;
    }
    {
        // the array is on dq after the timings above; dq GLU 264 rows <-> attention
        auto at_sw = make_attn(overlay::OP_DQ), at_ns = make_attn(OP_AT);
        auto dq_sw = make_dq(OP_AT, 3, 264);
        npu_app& dq_ns = *apps[3][3];
        const double t_dq = time_us([&] { dq_ns(o_y, o_x, o_w[3]); }, ITERS);
        (*at_sw)(o_o, o_q, o_kv);
        const double t_at = time_us([&] { (*at_ns)(o_o, o_q, o_kv); }, ITERS);
        const double t_pair = time_us([&] { (*dq_sw)(o_y, o_x, o_w[3]); (*at_sw)(o_o, o_q, o_kv); }, ITERS);
        std::cout << "[speed] attention L " << AL << ": " << t_at << " us; switch dq <-> attn: "
                  << (t_pair - t_at - t_dq) / 2 << " us each way (pair " << t_pair << " us)" << std::endl;
    }
    return 0;
}
