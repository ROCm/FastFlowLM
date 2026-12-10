// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "cohere_asr_dec_chain.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <vector>

#include "cohere_asr_launch.hpp"
#include "../audio/cohere_asr_common.hpp"   // safetensors_file, bf16 helpers, the host products of set_audio()

#if !defined(FLM_USE_HRX)
#include "cohere_asr_gemm_seq.hpp"          // encode_block
#include "cohere_asr_gemm4_bf16_seq.hpp"
#include "cohere_asr_dec_rows_seq.hpp"

using namespace cohere_asr_cpu;

namespace {
namespace rows = cohere_asr_dec_rows;
using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

constexpr int D = 1024, HD = 128, H = 8, FF = 3072, LAYERS = 4, VOCAB = 16384, ENC = 768;
constexpr uint32_t KEEP = 480;        // blocks of the self-attention caches a compaction keeps: more than any position
constexpr uint32_t XROWS = 256;       // rows a product reads and writes
constexpr uint32_t CROSS_SLOT = (uint32_t)cohere_asr_dec_chain::CROSS_SLOT_ELEMS;   // elements of a ring slot
constexpr float EPS = 2.44140625e-10f, THETA = 10000.f;
// device buffers: row pitches and regions, in bf16 elements (dec_chain.cpp's layout)
constexpr uint32_t RES_PITCH = 2048, XN = 1024;          // res: [x | xn or a branch's output]
constexpr uint32_t BIG_PITCH = 8192;                     // big: a product's wide output
constexpr uint32_t LOG_HI = 128 * 8192;                  // logits: columns 0-8191 of the rows, then columns 8192-16383 from here
constexpr uint32_t STEP_TAB = 0, STEP_SELF = 8192, STEP_CROSS = 12288, STEP_ELEMS = 16384;
// the RTP buffer of the dec_rows cores (every core has it at the same address; it changes only when the design does):
// FLM_Xclbin/cohere_asr/dec_one/build/xclbins/rtp_addresses.txt, rtp_dec_rows_2_4; in a package of more apps its .rtp
// line dec.rtp_dec_rows (the constructor's rows_rtp)
constexpr int DEC_ONE_RTP = 21504;

/// W [N][K] (bf16 bits, row n from row(n)) -> gemm_bf16's weights, no bias: chunk (nb, column, kc, half) =
/// [4 jp][16 k tiles][2][8 columns][9 B], then the half's 64 bf16 biases
void pack_w(uint8_t* dst, uint32_t N, uint32_t K, const std::function<const uint16_t*(uint32_t)>& row) {
    const uint32_t KC = K / 128;
    const size_t half_bytes = gemm4_bf16::W_HALF_WORDS * 4;
    std::memset(dst, 0, gemm4_bf16::w_bytes(N, K));
#pragma omp parallel for num_threads(threads())
    for (int64_t ni = 0; ni < (int64_t)N; ni++) {   // signed: MSVC's OpenMP
        const uint32_t n = (uint32_t)ni;
        const uint16_t* w = row(n);
        const uint32_t nb = n / 1024, col = (n / 128) % 8, h = (n / 64) % 2, jp = (n / 16) % 4, j = (n / 8) % 2, c8 = n % 8;
        for (uint32_t kc = 0; kc < KC; kc++) {
            uint8_t* chunk = dst + ((((size_t)nb * 8 + col) * KC + kc) * 2 + h) * half_bytes;
            for (uint32_t kt = 0; kt < 16; kt++)
                cohere_asr_gemm_seq::encode_block(chunk + ((jp * 16 + kt) * 2 + j) * 72 + c8 * 9, &w[kc * 128 + kt * 8]);
        }
    }
}
}  // namespace

struct cohere_asr_dec_chain::Impl {
    npu_app_manager* mgr;
    std::mutex own_mu;
    std::mutex& mu;
    cohere_asr_launch::switches sw;
    bool cold_first = false;          // the context has other apps: a step starts with cold_dec
    int B = 0, GS = 8, GROUPS = 0;    // GS: slots of an attention call (2 per column, 4 columns)
    int RING = 0;                     // cross slots: the decoding slots and the chunks encoded ahead of them
    uint32_t strips = 4;              // strips of 16 rows the products compute: what the slots need
    uint32_t BLK = 0, CAP = 0;
    timing t;

    std::vector<uint16_t> embed;      // [vocab][1024]
    packed_w bridge;
    struct layer_w {
        size_t qkv, o, cq, co, gu, down;                       // the products' weights: words into `w`
        uint32_t n_cross, n_ffn, n_next, qk, cqn, ckn;         // the row operations' parameter blocks: elements into `act`
                                                               // (ckn: k_norm's weight for cross_finish(), a QK norm's q weight)
        packed_w ck, cv;                                       // set_audio()'s products, on the host
        std::vector<float> ck_norm;
    };
    std::vector<layer_w> L;
    uint32_t n_first = 0;
    size_t lm = 0;
    // One buffer for what a step's calls pass to each other and one for all weights: calls that follow each other
    // without a change of sequence are then one run (a run costs about 35 us before its first byte).
    //   act: res [x | xn or a branch's output], big (a product's wide output), h (the SwiGLU's), att (an attention's),
    //        qc (the cross-attention's queries), the logits, the ids, the step's tables and ranges, the parameter blocks
    buffer<u16> act;
    buffer<u8> w;
    uint32_t A_RES = 0, A_BIG = 0, A_H = 0, A_ATT = 0, A_QC = 0, A_LOG = 0, A_IDS = 0, A_STEP = 0, A_PAR = 0;
    std::vector<buffer<u16>> kv, cross;   // cross[l]: ring() slots of CROSS_SLOT_ELEMS
    std::mutex finish_mu;                                  // cross_finish() runs on the encoder's thread
    std::map<int, std::unique_ptr<npu_app>> finish_apps;   // k_norm over a ring slot's rows, per row count

    // the runs of a step: [first, self 0, mid 0, cross 0, tail 0, self 1, ..., tail 3]
    //   first   the first norm, layer 0's q | k | v product and QK norm (into the step's block of kv[0])
    //   mid l   o, residual + norm, the cross-attention's q product and its norm
    //   tail l  o, residual + norm, gate | up, SwiGLU, down, residual + norm, then layer l + 1's q | k | v and QK norm,
    //           or the LM head and its argmax
    std::vector<std::unique_ptr<npu_app>> fixed_apps;
    flm_rt::run run_first, cold;
    std::vector<flm_rt::run> run_mid, run_tail;

    // the attentions' sequences depend on the window and on the busy slots
    struct variant {
        std::unique_ptr<npu_app> app;
        std::vector<flm_rt::run> runs;   // per layer
    };
    std::map<std::pair<uint32_t, uint64_t>, variant> self_var;   // by window length and busy slots
    variant cross_var;
    uint64_t cross_mask = ~0ull;   // the busy slots cross_var was made for
    bool cross_dirty = true;

    struct slot_t {
        int n = 0, pos = 0, ring = 0;   // ring: the ring slot of its cross keys / values
        bool loaded = false;
    };
    std::vector<slot_t> S;
    std::vector<float> inv;
    uint32_t tstep = 0;   // this step's block in the self caches

    Impl(npu_app_manager* m, std::mutex* lock) : mgr(m), mu(lock ? *lock : own_mu) {}

    int group_rows(int g) const { return std::min(GS, B - GS * g); }
    /// the row of a slot in the device buffers. The attention streams a column's two slots one after the other: the first
    /// slots of a full group of 8 go to different columns, so a few busy slots (the caller fills them in order) cost one
    /// slot's time, not two
    int row_of(int slot) const {
        const int g = slot / GS, i = slot % GS;
        return group_rows(g) == 8 ? g * GS + (i % 4) * 2 + i / 4 : slot;
    }
    buffer<u16> zeros(size_t elems) {
        buffer<u16> b = mgr->create_bo_buffer<u16>(elems);
        std::memset(b.data(), 0, elems * 2);
        b.sync_to_device();
        return b;
    }

    // ---- a sequence of calls ----
    struct seq_builder {
        npu_app* app;
        std::vector<std::function<void(bool, bool)>> calls;   // (first, last)
        void done() {
            for (size_t i = 0; i < calls.size(); i++) calls[i](i == 0, i + 1 == calls.size());
        }
    };
    /// a product: x and y in act (argument 0), the weights in w (argument 1)
    void add_gemm(seq_builder& sb, uint32_t K, uint32_t n, uint32_t ldx, size_t x_elems, uint32_t ldy, size_t y_elems, size_t w_words) {
        gemm4_bf16::call_t c{1, K / 128, (n + 511) / 512, n, ldx, ldy};
        c.exact_a = true;
        c.strips = strips;
        c.dual = true;      // two weight streams per column, x from the shim 5
        c.x_column = 5;
        c.y_host = true;    // only the computed rows come back, from the first core row
        c.y_core_rows = 1;
        c.arg_y = 0, c.arg_x = 0, c.arg_w = 1;
        c.x_elems = x_elems, c.y_elems = y_elems, c.w_words = w_words;
        npu_app* app = sb.app;
        sb.calls.push_back([app, c](bool first, bool last) { gemm4_bf16::gen_gemm(app->seq(), c, first, last); });
    }
    /// a row operation; attention = false: rows of act in (argument 0), nrows = 0: all B rows
    void add_rows(seq_builder& sb, rows::call_t c, int nrows = 0, bool attention = false) {
        c.B = nrows ? nrows : B;
        if (!attention) c.arg_in = 0;
        c.rtp_address = rows_rtp;
        c.columns = 4, c.first_column = 4, c.shared_params = true;
        npu_app* app = sb.app;
        sb.calls.push_back([app, c](bool first, bool last) { rows::gen_seq(app->seq(), c, first, last); });
    }
    int rows_rtp = DEC_ONE_RTP;
    rows::call_t resnorm(uint32_t par, bool branch) const {   // res -> res in place: x' over x, the normed row over the branch's output
        rows::call_t c;
        c.mode = rows::RESNORM;
        c.in_pitch = c.out_pitch = RES_PITCH;
        c.a_offset = A_RES, c.b_offset = A_RES + XN;
        c.y_offset = A_RES, c.y2_offset = A_RES + XN;
        if (!branch) c.has_branch = false, c.emit_x = false, c.y_offset = A_RES + XN, c.y2_offset = A_RES + XN + 2;
        c.arg_p0 = 0, c.p0_offset = par;
        c.arg_p1 = 0, c.p1_offset = A_STEP;
        return c;
    }
    void add_qkv(seq_builder& sb, int l) {   // q | k | v of the normed row, then the QK norm + RoPE into the step's block (argument 2)
        add_gemm(sb, D, 2048, RES_PITCH, A_RES + XN, BIG_PITCH, A_BIG, L[l].qkv);
        rows::call_t c;
        c.mode = rows::QKNORM;
        c.in_pitch = BIG_PITCH, c.a_offset = A_BIG, c.b_offset = A_BIG + D;
        c.arg_out = 2, c.out_pitch = D, c.y_offset = 0, c.y2_offset = B * D;
        c.arg_p0 = 0, c.p0_offset = L[l].qk;
        c.arg_p1 = 0, c.p1_offset = A_STEP + STEP_TAB;
        add_rows(sb, c);
    }

    // The self caches are indexed by the step: a call's sequence addresses them from the start of its arguments, and the
    // step binds the blocks it means as sub-buffers (so the sequences do not depend on the step).
    xrt::bo block(int l, uint32_t first_block) {
        xrt::bo& parent = kv[l].bo();
        const size_t off = (size_t)first_block * BLK * 2;
        return off ? xrt::bo(parent, parent.size() - off, off) : parent;
    }
    /// the step's queries (argument 2: its block) against a window of lw blocks (argument 1: from the window's first);
    /// slots that are not busy read 2 rows
    variant& self_for(uint32_t lw, uint64_t busy) {
        const auto key = std::make_pair(lw, busy);
        auto it = self_var.find(key);
        if (it != self_var.end()) return it->second;
        const auto t0 = clk::now();
        if (self_var.size() >= 256) self_var.clear();
        variant v;
        v.app = std::make_unique<npu_app>(mgr->create_app());
        seq_builder sb{v.app.get()};
        for (int g = 0; g < GROUPS; g++) {
            rows::call_t c;
            c.mode = rows::ATTN;
            c.arg_in = 1, c.arg_p0 = 2, c.arg_p1 = 0, c.arg_out = 0;
            c.q_pitch = D, c.p0_offset = GS * g * D, c.p1_offset = A_STEP + STEP_SELF + GS * g * 4;
            c.k_offset = c.v_offset = B * D + GS * g * D;
            c.slot_pitch = D, c.kv_pitch = BLK;
            for (int r = 0; r < group_rows(g); r++) c.rows[r] = (busy >> (GS * g + r)) & 1 ? lw : 2;
            c.out_pitch = D, c.y_offset = A_ATT + GS * g * D;
            add_rows(sb, c, group_rows(g), true);
        }
        sb.done();
        for (int l = 0; l < LAYERS; l++) v.runs.push_back(v.app->create_run(act, kv[l], kv[l]));
        t.sequences += since(t0);
        return self_var.emplace(key, std::move(v)).first->second;
    }
    void make_cross(uint64_t busy) {   // a slot has a new chunk, or the busy slots changed: their rows in the cross-attention's sequence
        const auto t0 = clk::now();
        cross_var.runs.clear();
        cross_var.app = std::make_unique<npu_app>(mgr->create_app());
        seq_builder sb{cross_var.app.get()};
        for (int g = 0; g < GROUPS; g++) {
            rows::call_t c;
            c.mode = rows::ATTN;
            c.cross = true;
            c.arg_in = 1, c.arg_p0 = 0, c.arg_p1 = 0, c.arg_out = 0;
            c.q_pitch = D, c.p0_offset = A_QC + GS * g * D, c.p1_offset = A_STEP + STEP_CROSS + GS * g * 4;
            c.slot_pitch = CROSS_SLOT, c.kv_pitch = 2 * D;
            c.k_offset = 0, c.v_offset = D;
            c.by_slot = true;   // a row's keys / values are in its slot's ring slot (an idle row's: a readable one)
            for (int r = 0; r < group_rows(g); r++) {
                const slot_t& x = S[GS * g + r];
                c.rows[r] = (busy >> (GS * g + r)) & 1 ? (x.n + 1) / 2 * 2 : 2;
                c.slot[r] = (uint32_t)x.ring;
            }
            c.out_pitch = D, c.y_offset = A_ATT + GS * g * D;
            add_rows(sb, c, group_rows(g), true);
        }
        sb.done();
        for (int l = 0; l < LAYERS; l++) cross_var.runs.push_back(cross_var.app->create_run(act, cross[l]));
        cross_dirty = false;
        cross_mask = busy;
        t.sequences += since(t0);
    }
};

cohere_asr_dec_chain::cohere_asr_dec_chain(npu_app_manager* mgr, const std::string& switches, const std::string& safetensors, int slots,
                                           std::mutex* npu_lock, int ring, int rows_rtp, bool one_app)
    : impl_(std::make_unique<Impl>(mgr, npu_lock)) {
    Impl& I = *impl_;
    if (slots < 1 || slots > MAX_SLOTS) throw std::runtime_error("cohere_asr_dec_chain: 1 ... 64 slots");
    if (ring && (ring < slots || ring > 2 * MAX_SLOTS)) throw std::runtime_error("cohere_asr_dec_chain: slots ... 128 ring slots");
    const int B = I.B = slots;
    I.RING = ring ? ring : slots;
    if (rows_rtp) I.rows_rtp = rows_rtp;
    I.sw.load_file(switches, mgr->get_device(), mgr->get_context(), mgr->get_kernel_name());
    // a package of more apps (one_app) has switches between all of them; without it, gemm_then_dec means the old package
    // of two apps
    if (!one_app && I.sw.has("gemm_then_dec"))
        throw std::runtime_error("cohere_asr_dec_chain: " + switches + " is the two-app package; this is dec_one's decoder");
    I.cold_first = I.sw.has("cold_dec");
    if (one_app && !I.cold_first) throw std::runtime_error("cohere_asr_dec_chain: " + switches + " has no cold_dec");
    I.GROUPS = (B + I.GS - 1) / I.GS;
    I.strips = (uint32_t)std::min(4, (B + 15) / 16);
    I.BLK = 2 * B * D;          // a step's block of a self cache: B query rows, then B [k | v] rows
    // steps the self caches hold before they are compacted: about 160 MB per layer, at most 1024
    I.CAP = std::min<uint32_t>(1024, std::max<uint32_t>(KEEP + 64, 80000000u / I.BLK));

    // act's regions
    uint32_t at = 0;
    auto region = [&](uint32_t elems) {
        const uint32_t r = at;
        at += (elems + 4095) / 4096 * 4096;
        return r;
    };
    I.A_RES = region(XROWS * RES_PITCH), I.A_BIG = region(XROWS * BIG_PITCH), I.A_H = region(XROWS * FF), I.A_ATT = region(XROWS * D);
    I.A_QC = region((B + 10) * D), I.A_LOG = region(LOG_HI + XROWS * 8192), I.A_IDS = region(B * D), I.A_STEP = region(STEP_ELEMS + 4096);
    I.A_PAR = region((1 + 6 * LAYERS) * 9 * D);
    I.act = I.zeros(at);
    for (int l = 0; l < LAYERS; l++) {
        I.kv.push_back(I.zeros((size_t)I.CAP * I.BLK + 4096));
        I.cross.push_back(I.zeros((size_t)I.RING * CROSS_SLOT_ELEMS + 4096));
    }

    safetensors_file f(safetensors);
    const std::string p0 = "transf_decoder._decoder.";
    auto T = [&](const std::string& n) -> const st_tensor& { return f.get(p0 + n); };
    auto F = [&](const std::string& n) { return to_f32(f.get(p0 + n)); };
    const st_tensor& emb = T("embedding.token_embedding.weight");
    if ((int)emb.shape[0] != VOCAB || (int)emb.shape[1] != D) throw std::runtime_error("cohere_asr_dec_chain: unexpected embedding shape");
    I.embed.assign(emb.data, emb.data + (size_t)VOCAB * D);

    // the weights, one buffer
    const size_t layer_bytes = gemm4_bf16::w_bytes(2048, D) + 3 * gemm4_bf16::w_bytes(D, D) + gemm4_bf16::w_bytes(2 * FF, D) + gemm4_bf16::w_bytes(D, FF);
    I.w = mgr->create_bo_buffer<u8>(LAYERS * layer_bytes + gemm4_bf16::w_bytes(VOCAB, D));
    size_t wat = 0;
    auto pack = [&](uint32_t N, uint32_t K, const std::function<const uint16_t*(uint32_t)>& row) {
        const size_t words = wat / 4;
        pack_w(I.w.data() + wat, N, K, row);
        wat += gemm4_bf16::w_bytes(N, K);
        return words;
    };
    // a dec_rows parameter block: the same row 8 times (a block is read for each of the 4 columns: rows 0, 2, 4, 6 or 0 ... 3)
    uint32_t pat = I.A_PAR;
    auto params = [&](const std::vector<const uint16_t*>& parts, const std::vector<int>& sizes) {
        const uint32_t r0 = pat;
        for (int r = 0; r < 8; r++) {
            size_t o = (size_t)r0 + (size_t)r * D;
            for (size_t i = 0; i < parts.size(); i++) std::memcpy(I.act.data() + o, parts[i], sizes[i] * 2), o += sizes[i];
        }
        pat += 9 * D;
        return r0;
    };
    I.L.resize(LAYERS);
    I.n_first = params({T("layers.0.self_norm.weight").data}, {D});
    for (int l = 0; l < LAYERS; l++) {
        const std::string p = "layers." + std::to_string(l) + ".", sa = p + "self_attention.", ca = p + "cross_attention.";
        const st_tensor &wq = T(sa + "q_proj.weight"), &wk = T(sa + "k_proj.weight"), &wv = T(sa + "v_proj.weight");
        const st_tensor &gate = T(p + "ffn.gate_proj.weight"), &up = T(p + "ffn.up_proj.weight");
        Impl::layer_w& W = I.L[l];
        // q | k | v as [q; k0; v0; k1; v1; k2; v2; k3; v3]: the QK norm's core i then has q heads 2 i, 2 i + 1 and k_i, v_i
        W.qkv = pack(2048, D, [&](uint32_t n) {
            if (n < 1024) return wq.data + (size_t)n * D;
            const uint32_t m = n - 1024, head = m / 256, i = m % 256;
            return (i < 128 ? wk : wv).data + (size_t)(head * 128 + i % 128) * D;
        });
        W.o = pack(D, D, [&](uint32_t n) { return T(sa + "o_proj.weight").data + (size_t)n * D; });
        W.cq = pack(D, D, [&](uint32_t n) { return T(ca + "q_proj.weight").data + (size_t)n * D; });
        W.co = pack(D, D, [&](uint32_t n) { return T(ca + "o_proj.weight").data + (size_t)n * D; });
        W.gu = pack(2 * FF, D, [&](uint32_t n) { return n < (uint32_t)FF ? gate.data + (size_t)n * D : up.data + (size_t)(n - FF) * D; });
        W.down = pack(D, FF, [&](uint32_t n) { return T(p + "ffn.down_proj.weight").data + (size_t)n * FF; });
        W.n_cross = params({T(p + "cross_norm.weight").data}, {D});
        W.n_ffn = params({T(p + "ffn_norm.weight").data}, {D});
        W.n_next = params({l + 1 < LAYERS ? T("layers." + std::to_string(l + 1) + ".self_norm.weight").data : T("final_norm.weight").data}, {D});
        W.qk = params({T(sa + "q_norm.weight").data, T(sa + "k_norm.weight").data}, {HD, HD});
        W.cqn = params({T(ca + "q_norm.weight").data}, {HD});
        W.ck = pack_bf16(F(ca + "k_proj.weight"), D, D);
        W.cv = pack_bf16(F(ca + "v_proj.weight"), D, D);
        W.ck_norm = F(ca + "k_norm.weight");
        W.ckn = params({T(ca + "k_norm.weight").data}, {HD});
    }
    I.lm = pack(VOCAB, D, [&](uint32_t n) { return emb.data + (size_t)n * D; });
    I.w.sync_to_device();
    I.act.sync_to_device();
    I.bridge = pack_bf16(F("encoder_bridge.weight"), D, ENC);

    // ---- the fixed runs ----
    auto new_seq = [&] {
        I.fixed_apps.push_back(std::make_unique<npu_app>(mgr->create_app()));
        return Impl::seq_builder{I.fixed_apps.back().get()};
    };
    {
        Impl::seq_builder sb = new_seq();
        I.add_rows(sb, I.resnorm(I.n_first, false));
        I.add_qkv(sb, 0);
        sb.done();
        I.run_first = sb.app->create_run(I.act, I.w, I.kv[0]);
    }
    for (int l = 0; l < LAYERS; l++) {
        const Impl::layer_w& W = I.L[l];
        {   // the self-attention's output: o, residual + norm; then the cross-attention's queries
            Impl::seq_builder sb = new_seq();
            I.add_gemm(sb, D, D, D, I.A_ATT, RES_PITCH, I.A_RES + XN, W.o);
            I.add_rows(sb, I.resnorm(W.n_cross, true));
            I.add_gemm(sb, D, D, RES_PITCH, I.A_RES + XN, BIG_PITCH, I.A_BIG, W.cq);
            rows::call_t c;
            c.mode = rows::QKNORM;
            c.q_only = true, c.rope = false;
            c.in_pitch = BIG_PITCH, c.a_offset = I.A_BIG, c.b_offset = I.A_BIG + D;
            c.out_pitch = D, c.y_offset = I.A_QC;
            c.arg_p0 = 0, c.p0_offset = W.cqn;
            c.arg_p1 = 0, c.p1_offset = I.A_STEP + STEP_TAB;
            I.add_rows(sb, c);
            sb.done();
            I.run_mid.push_back(sb.app->create_run(I.act, I.w));
        }
        {   // the cross-attention's output, the FFN, then the next layer's start or the LM head
            Impl::seq_builder sb = new_seq();
            I.add_gemm(sb, D, D, D, I.A_ATT, RES_PITCH, I.A_RES + XN, W.co);
            I.add_rows(sb, I.resnorm(W.n_ffn, true));
            I.add_gemm(sb, D, 2 * FF, RES_PITCH, I.A_RES + XN, BIG_PITCH, I.A_BIG, W.gu);
            rows::call_t c;
            c.mode = rows::GATE;      // big [gate | up] -> h
            c.in_pitch = BIG_PITCH, c.a_offset = I.A_BIG, c.b_offset = I.A_BIG + FF;
            c.out_pitch = FF, c.y_offset = I.A_H;
            I.add_rows(sb, c);
            I.add_gemm(sb, FF, D, FF, I.A_H, RES_PITCH, I.A_RES + XN, W.down);
            I.add_rows(sb, I.resnorm(W.n_next, true));
            if (l + 1 < LAYERS) {
                I.add_qkv(sb, l + 1);
                sb.done();
                I.run_tail.push_back(sb.app->create_run(I.act, I.w, I.kv[l + 1]));
            } else {
                I.add_gemm(sb, D, 8192, RES_PITCH, I.A_RES + XN, 8192, I.A_LOG, I.lm);
                I.add_gemm(sb, D, 8192, RES_PITCH, I.A_RES + XN, 8192, I.A_LOG + LOG_HI, I.lm + gemm4_bf16::w_bytes(8192, D) / 4);
                rows::call_t a;
                a.mode = rows::ARGMAX;
                a.a_offset = I.A_LOG, a.b_offset = I.A_LOG + LOG_HI;
                a.out_pitch = D, a.y_offset = I.A_IDS;
                I.add_rows(sb, a);
                sb.done();
                I.run_tail.push_back(sb.app->create_run(I.act, I.w));
            }
        }
    }
    if (I.cold_first) I.cold = I.sw.make_run("cold_dec");

    I.S.resize(B);
    for (int r = 0; r < B; r++) I.S[r].ring = r;   // until a chunk comes, a readable ring slot
    I.inv.resize(HD / 2);
    for (int i = 0; i < HD / 2; i++) I.inv[i] = 1.0f / std::pow(THETA, (float)(2 * i) / (float)HD);
}

cohere_asr_dec_chain::~cohere_asr_dec_chain() = default;
int cohere_asr_dec_chain::slots() const { return impl_->B; }
int cohere_asr_dec_chain::ring() const { return impl_->RING; }
int cohere_asr_dec_chain::position(int slot) const { return impl_->S.at(impl_->row_of(slot)).pos; }
cohere_asr_dec_chain::timing cohere_asr_dec_chain::total_timing() const { return impl_->t; }

// ring slots are not permuted (row_of()): ring slot r is the caller's, a decoding slot's row only says where it reads it
cohere_asr_dec_chain::cross_target cohere_asr_dec_chain::cross(int layer, int r) {
    Impl& I = *impl_;
    if (layer < 0 || layer >= LAYERS || r < 0 || r >= I.RING) throw std::runtime_error("cohere_asr_dec_chain: no such layer / ring slot");
    return {&I.cross[layer], (size_t)r * CROSS_SLOT_ELEMS};
}

void cohere_asr_dec_chain::cross_finish(int r, int rows, std::vector<std::pair<std::string, flm_rt::run>>& runs) {
    Impl& I = *impl_;
    if (r < 0 || r >= I.RING) throw std::runtime_error("cohere_asr_dec_chain: no such ring slot");
    if (rows < 256 || rows > CROSS_SLOT_ROWS || rows % 256) throw std::runtime_error("cohere_asr_dec_chain: cross_finish() over 256 or 512 rows");
    std::lock_guard<std::mutex> lock(I.finish_mu);
    std::unique_ptr<npu_app>& app = I.finish_apps[rows];
    if (!app) {   // k_norm: a QK norm of the rows' K (q only, no RoPE: the q weight is k_norm's), in place; V is read and left.
        // One sequence for the 4 layers, arguments: 0 act (the layers' parameter blocks; the table, read and unused without
        // RoPE, from the step's region), 1 + l layer l's ring slot (in and out)
        app = std::make_unique<npu_app>(I.mgr->create_app());
        Impl::seq_builder sb{app.get()};
        for (int l = 0; l < LAYERS; l++) {
            rows::call_t c;
            c.mode = rows::QKNORM;
            c.q_only = true, c.rope = false;
            c.arg_in = 1 + l, c.in_pitch = 2 * D, c.a_offset = 0, c.b_offset = D;
            c.arg_out = 1 + l, c.out_pitch = 2 * D, c.y_offset = 0, c.y2_offset = D;
            c.arg_p0 = 0, c.p0_offset = I.L[l].ckn;
            c.arg_p1 = 0, c.p1_offset = I.A_STEP;
            I.add_rows(sb, c, rows, true);
        }
        sb.done();
    }
    const size_t at = (size_t)r * CROSS_SLOT_ELEMS * 2;   // bytes: the run sees each layer's ring slot as its argument
    runs.emplace_back("dec", app->create_run(I.act, bound_arg{&I.cross[0], at}, bound_arg{&I.cross[1], at}, bound_arg{&I.cross[2], at},
                                             bound_arg{&I.cross[3], at}));
}

void cohere_asr_dec_chain::set_cross_rows(int slot, int n, int r) {
    Impl& I = *impl_;
    if (slot < 0 || slot >= I.B) throw std::runtime_error("cohere_asr_dec_chain: no such slot");
    if (r < 0) r = slot;
    if (r >= I.RING) throw std::runtime_error("cohere_asr_dec_chain: no such ring slot");
    if (n < 1 || n > MAX_ENC_ROWS) throw std::runtime_error("cohere_asr_dec_chain: 1 ... 448 encoder rows");
    slot = I.row_of(slot);
    I.S[slot].n = n, I.S[slot].pos = 0, I.S[slot].ring = r, I.S[slot].loaded = true;
    I.cross_dirty = true;
}

void cohere_asr_dec_chain::set_audio(int slot, const float* enc, int n) {
    Impl& I = *impl_;
    if (slot < 0 || slot >= I.B) throw std::runtime_error("cohere_asr_dec_chain: no such slot");
    if (n < 1 || n > MAX_ENC_ROWS) throw std::runtime_error("cohere_asr_dec_chain: 1 ... 448 encoder rows");
    const auto t0 = clk::now();
    std::vector<float> br((size_t)n * D), k((size_t)n * D), v((size_t)n * D);
    gemm_bias(enc, n, ENC, I.bridge, nullptr, D, br.data(), false);
    for (int l = 0; l < LAYERS; l++) {
        gemm_bias(br.data(), n, D, I.L[l].ck, nullptr, D, k.data(), false);
        gemm_bias(br.data(), n, D, I.L[l].cv, nullptr, D, v.data(), false);
        uint16_t* dst = I.cross[l].data() + (size_t)slot * CROSS_SLOT_ELEMS;   // ring slot `slot`
        std::memset(dst, 0, CROSS_SLOT_ELEMS * 2);
#pragma omp parallel for num_threads(threads())
        for (int j = 0; j < n; j++) {
            for (int h = 0; h < H; h++) rms_row(&k[(size_t)j * D + h * HD], HD, I.L[l].ck_norm.data(), EPS, &k[(size_t)j * D + h * HD]);
            for (int i = 0; i < D; i++) dst[(size_t)j * 2 * D + i] = f2bf(k[(size_t)j * D + i]), dst[(size_t)j * 2 * D + D + i] = f2bf(v[(size_t)j * D + i]);
        }
        I.cross[l].sync_range_to_device_exact((size_t)slot * CROSS_SLOT_ELEMS * 2, CROSS_SLOT_ELEMS * 2);
    }
    I.t.audio += since(t0);
    set_cross_rows(slot, n);
}

void cohere_asr_dec_chain::step(const int* tokens, int* ids) {
    Impl& I = *impl_;
    const int B = I.B;
    auto t0 = clk::now();
    if (I.tstep == I.CAP) {   // the caches are full: keep the last KEEP blocks, at the start
        for (int l = 0; l < LAYERS; l++) {
            I.kv[l].sync_from_device();
            std::memmove(I.kv[l].data(), I.kv[l].data() + (size_t)(I.CAP - KEEP) * I.BLK, (size_t)KEEP * I.BLK * 2);
            I.kv[l].sync_to_device();
        }
        I.tstep = KEEP;
    }
    const uint32_t ts = I.tstep;
    // the step's inputs: embedding rows, RoPE rows, the rows of each slot's attention windows that count.
    // The window of cache blocks every busy slot's history lies in sits on multiples of 16 (few distinct sequences).
    uint32_t max_pos = 0;
    uint64_t busy = 0;   // by row
    for (int sl = 0; sl < B; sl++) {
        if (tokens[sl] < 0) continue;
        const int r = I.row_of(sl);
        busy |= 1ull << r;
        if (tokens[sl] >= VOCAB) throw std::runtime_error("cohere_asr_dec_chain: token out of range");
        if (!I.S[r].loaded) throw std::runtime_error("cohere_asr_dec_chain: a slot steps without a chunk");
        if (I.S[r].pos >= MAX_POSITIONS) throw std::runtime_error("cohere_asr_dec_chain: more than 479 positions");
        max_pos = std::max<uint32_t>(max_pos, I.S[r].pos);
    }
    const uint32_t end = (ts + 16) / 16 * 16, ws = (ts - std::min(max_pos, ts)) / 16 * 16, lw = end - ws;
    uint16_t* step = I.act.data() + I.A_STEP;
    int* info_self = (int*)(step + STEP_SELF);
    int* info_cross = (int*)(step + STEP_CROSS);
    for (int sl = 0; sl < B; sl++) {
        const int r = I.row_of(sl);
        const bool on = tokens[sl] >= 0;
        // an idle slot runs token 0 at position 0: its result is not read
        const int token = on ? tokens[sl] : 0, pos = on ? std::min<int>(I.S[r].pos, ts) : 0;
        std::memcpy(I.act.data() + I.A_RES + (size_t)r * RES_PITCH, I.embed.data() + (size_t)token * D, D * 2);
        uint16_t* tab = step + STEP_TAB + (size_t)r * HD;
        for (int i = 0; i < HD / 2; i++) tab[i] = f2bf(std::cos((float)pos * I.inv[i])), tab[HD / 2 + i] = f2bf(std::sin((float)pos * I.inv[i]));
        // a slot that is not busy reads 2 rows of its window and of its encoder rows (what they hold does not matter)
        info_self[2 * r] = on ? (int)(ts - ws) - pos : 0, info_self[2 * r + 1] = on ? pos + 1 : 1;
        info_cross[2 * r] = 0, info_cross[2 * r + 1] = on ? I.S[r].n : 2;
    }
    I.act.sync_range_to_device_exact((size_t)I.A_RES * 2, (size_t)B * RES_PITCH * 2);
    I.act.sync_range_to_device_exact((size_t)I.A_STEP * 2, (size_t)STEP_ELEMS * 2);
    {   // runs made and freed with no other runlist of the process running (the encoder's pass shares the context)
        std::lock_guard<std::mutex> lock(I.mu);
        cohere_asr_launch::array_lock array;
        if (I.cross_dirty || busy != I.cross_mask) I.make_cross(busy);
        Impl::variant& va = I.self_for(lw, busy);
        for (int l = 0; l < LAYERS; l++) {   // the step's block and its window of the self caches
            const xrt::bo now = I.block(l, ts), window = I.block(l, ws);
            (l == 0 ? I.run_first : I.run_tail[l - 1]).set_arg(5, now);
            va.runs[l].set_arg(4, window);
            va.runs[l].set_arg(5, now);
        }

        flm_rt::runlist rl = I.mgr->create_runlist();
        if (I.cold_first) rl.add(I.cold);
        rl.add(I.run_first);
        for (int l = 0; l < LAYERS; l++) {
            rl.add(va.runs[l]);
            rl.add(I.run_mid[l]);
            rl.add(I.cross_var.runs[l]);
            rl.add(I.run_tail[l]);
        }
        I.t.host += since(t0);

        t0 = clk::now();
        rl.execute();
        if (rl.wait(std::chrono::milliseconds(20000)) == std::cv_status::timeout)
            throw std::runtime_error("cohere_asr_dec_chain: a decoding step did not complete in 20 s");
    }
    I.t.device += since(t0);

    t0 = clk::now();
    I.act.sync_range_from_device_exact((size_t)I.A_IDS * 2, (size_t)B * D * 2);
    for (int sl = 0; sl < B; sl++) {
        if (tokens[sl] < 0) continue;
        const int r = I.row_of(sl);
        std::memcpy(&ids[sl], I.act.data() + I.A_IDS + (size_t)r * D, 4);
        I.S[r].pos++;
    }
    I.tstep++;
    I.t.steps++;
    I.t.host += since(t0);
}

#else   // HRX: no runlists, no switches

struct cohere_asr_dec_chain::Impl {};
cohere_asr_dec_chain::cohere_asr_dec_chain(npu_app_manager*, const std::string&, const std::string&, int, std::mutex*, int, int, bool) {
    throw std::runtime_error("cohere_asr_dec_chain: not on HRX");
}
cohere_asr_dec_chain::~cohere_asr_dec_chain() = default;
int cohere_asr_dec_chain::slots() const { return 0; }
int cohere_asr_dec_chain::position(int) const { return 0; }
cohere_asr_dec_chain::timing cohere_asr_dec_chain::total_timing() const { return {}; }
int cohere_asr_dec_chain::ring() const { return 0; }
cohere_asr_dec_chain::cross_target cohere_asr_dec_chain::cross(int, int) { return {nullptr, 0}; }
void cohere_asr_dec_chain::cross_finish(int, int, std::vector<std::pair<std::string, flm_rt::run>>&) {}
void cohere_asr_dec_chain::set_cross_rows(int, int, int) {}
void cohere_asr_dec_chain::set_audio(int, const float*, int) {}
void cohere_asr_dec_chain::step(const int*, int*) {}

#endif
