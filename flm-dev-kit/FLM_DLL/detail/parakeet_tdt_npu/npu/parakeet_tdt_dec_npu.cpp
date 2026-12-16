// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_dec_npu.cpp
/// \brief The TDT greedy loop on the array (see the header). Layout numbers: FLM_Xclbin/parakeet_tdt/dec_loop/iron/dec_layout*.py.
#include "npu/parakeet_tdt_dec_npu.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>
#include <thread>
#include <tuple>

#include "audio/parakeet_tdt_common.hpp"
#include "npu/parakeet_tdt_lru.hpp"
#include "npu/parakeet_tdt_npu_pack.hpp"
#include "npu/parakeet_tdt_npu_seq.hpp"
#include "npu/parakeet_tdt_npu_stuck.hpp"
#include "npu_utils/npu_utils.hpp"

namespace pk = parakeet_tdt_pack;

namespace {

using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

// the resident head: NOUT rows (v2: tokens, blank, durations; v3: the "virtual" rows of tokens 0..1023, blank,
// durations); v3 streams the head rows of tokens 1024..8191 from DDR (SH_*: 60 rowtiles per shim-fed L core)
constexpr int HD = 640, NOUT = 1030, BLANK = 1024, VOCAB = 1025, COLS = 8, V3_VOCAB = 8193, V3_BLANK = 8192;
constexpr uint32_t WCHUNK = 2880, TILE = 2 * WCHUNK, REC_B = 1344, OUT_B = 4288, PAY_B = 1280;
constexpr uint32_t PRO_CH = 20, PRO_USED = 19 * WCHUNK, HUB_PRO_RECS = 39, UNITS = 40, GPAD = 64;
constexpr uint32_t E_ROW_W = 360, E_ROWS = 1027, E_ROWS_V3 = 8196, E_BD0 = 8;
constexpr uint32_t SH_BD0 = 10, SH_BASE = 1024, SH_TILES = 60, SH_ROWS = 8 * SH_TILES, PRO_SB = 54528;
constexpr uint32_t N_STATE_RECS = 8, STEPS_PER_BLOCK = 132, FREE_OUT_BLOCKS = 10, CAP_LAUNCH = 3 * STEPS_PER_BLOCK;
constexpr uint32_t CT_LOCK_BASE = 0x1F000, RTP_SYNC = 6, SHIM_BD_BASE = 0x1D000, SHIM_BD_STRIDE = 0x20;
constexpr uint32_t MT_BD_BASE = 0xA0000, MT_BD_STRIDE = 0x20, MT_OWN_WORDS = 0x80000 / 4;
constexpr uint32_t MT_S2MM0_QUEUE = 0xA0604, MT_S2MM1_QUEUE = 0xA060C, MT_LOAD_BD0 = 23, MT_LOAD_BD1 = 47;
constexpr int PKT_LOAD0 = 1, PKT_LOAD1 = 2, PKT_CORE0 = 3, PKT_CORE1 = 4;
constexpr int RK_CFG = 1, RK_STATE = 2, RK_FRAME = 3, RK_STEP = 4, RK_PAD = 5, RK_PRO = 6;
constexpr int OB_STEPS = 1, OB_STATE = 2, OB_END = 3, OB_LOGITS = 4;
constexpr int FL_LOGITS = 1, FL_CTRL = 2;
constexpr int R_END = 1, R_CAP = 2;
constexpr int FRAME_BUCKET = 16;
constexpr size_t SEQ_CACHE = 64;   // launch sequences kept (one per launch_key; path e uses at most 48)
constexpr size_t IN_RECS = 1 + parakeet_tdt_dec_npu::max_forced_steps + 16;
constexpr size_t OUT_BLOCKS = parakeet_tdt_dec_npu::max_forced_steps + 1;

/// the weight image (iron/dec_layout.py, dec_layout_e.py): [L2 image][hub prologue records][15 shim-fed L cores:
/// prologue 20 chunks, D lap][E': 15 tables of 1027 rows x 1440 B]; v3: [E': 8 tables (one per column) of 8196 rows x
/// 1440 B][15 shim-fed L cores: streamed head, 60 rowtiles]
struct layout_t {
    bool e = false, v3 = false;
    uint32_t lap = 0, res = 0, dch = 0, tbl_ch = 0, l2_chunks = 0, e_rows = 0;
    uint32_t bound[COLS + 1] = {};
    size_t hub_pro_off = 0, cores_off = 0, core_bytes = 0, core_pro_bytes = 0, e_tables_off = 0, heads_off = 0, total = 0;
    std::vector<int> res_idx, d_idx;
    std::map<std::string, std::pair<uint32_t, uint32_t>> stream_at;   // name -> (first chunk, chunks)

    layout_t(bool eprime, bool v3_) : e(eprime), v3(v3_) {
        lap = e ? 130 : 170;
        res = e ? 80 : 64;
        dch = lap - res;
        tbl_ch = e ? 0 : 34;
        for (uint32_t i = 0; i < lap; i++) {
            const bool r = e ? ((i + 1) * res) / lap > (i * res) / lap : (i >= 16 && ((i - 15) * res) / 154 > ((i - 16) * res) / 154);
            (r ? res_idx : d_idx).push_back((int)i);
        }
        if (res_idx.size() != res) throw std::logic_error("parakeet_tdt_dec_npu: layout");
        uint32_t at = 0;
        auto add = [&](const std::string& n, uint32_t len) {
            stream_at[n] = {at, len};
            at += len;
        };
        add("P1", dch);
        add("P2", res);
        for (int c = 0; c < COLS; c++) {
            add("U" + std::to_string(c), tbl_ch + res);
            if (c > 0) add("V" + std::to_string(c), res);
        }
        l2_chunks = at;
        for (uint32_t c = 0; c <= COLS; c++) bound[c] = (l2_chunks * c * 2 + COLS) / (2 * COLS);
        hub_pro_off = (size_t)l2_chunks * WCHUNK;
        cores_off = hub_pro_off + HUB_PRO_RECS * REC_B;
        core_pro_bytes = PRO_CH * WCHUNK;
        core_bytes = core_pro_bytes + (size_t)dch * WCHUNK;
        e_tables_off = cores_off + 15 * core_bytes;
        e_rows = v3 ? E_ROWS_V3 : E_ROWS;
        heads_off = e_tables_off + (e ? (v3 ? COLS : 15) * (size_t)e_rows * E_ROW_W * 4 : 0);
        total = heads_off + (v3 ? 15 * (size_t)SH_TILES * TILE : 0);
    }
    size_t core_off(uint32_t l) const { return cores_off + (l - 1) * core_bytes; }
    /// the E' table shim-fed L core l reads
    size_t e_off(uint32_t l) const { return e_tables_off + (size_t)(v3 ? l / 2 : l - 1) * e_rows * E_ROW_W * 4; }
    /// where L core l's 160 values of a token go: v2 row token + 2 of its table ((0,2) = l 0: (0,4)'s table, at 160);
    /// v3 row token + 3 of its column's table, slot 0 = (c,2) (c = 0: (0,4)), slot 1 = (c,4) (c = 0: (0,2))
    size_t e_at(int tok, int l) const {
        if (!v3) return e_off(l ? l : 1) + ((size_t)(tok + 2) * E_ROW_W + (l ? 0 : 160)) * 4;
        const int slot = l < 2 ? 1 - l : l % 2;
        return e_off(l) + ((size_t)(tok + 3) * E_ROW_W + 160 * slot) * 4;
    }
    size_t head_off(uint32_t l) const { return heads_off + (size_t)(l - 1) * SH_TILES * TILE; }
};

/// a bf16 matrix [rows][640] (bits) of the package
struct mat {
    const uint16_t* p = nullptr;
    int rows = 0;
};

/// 8 rows from row0 (rows past the end are zero) -> [80 k tiles][8 rows][9 B]
void row_tile(uint8_t* out, const mat& w, int row0) {
    static const uint16_t zero[8] = {};
    for (int kt = 0; kt < HD / 8; kt++)
        for (int r = 0; r < 8; r++) {
            const int row = row0 + r;
            pk::encode_block(out + ((size_t)kt * 8 + r) * 9, row < w.rows ? w.p + (size_t)row * HD + 8 * kt : zero);
        }
}

void head_region(uint8_t* out, const mat& hw, int row0, int n_tiles) {
    for (int t = 0; t < n_tiles; t++) row_tile(out + (size_t)t * TILE, hw, row0 + 8 * t);
}

void head_bias(uint8_t* out, const std::vector<float>& hb, int row0, int n) {
    float v[48] = {};
    const int m = std::max(0, std::min(n, (int)hb.size() - row0));
    for (int i = 0; i < m; i++) v[i] = hb[row0 + i];
    std::memcpy(out, v, sizeof(v));
}

/// the decoder's tensors as the packers need them (head / head_b: the resident rows; v3: stream_head / stream_b = the
/// real head rows of the tokens, 8192, and the real bias)
struct dec_weights {
    mat hh[2], ih[2], proj, head, emb, stream_head;
    std::vector<float> lstm_b[2], proj_b, head_b, stream_b;
};

/// [layer][gate][64] fp32: the summed LSTM biases of units [UNITS l, UNITS l + UNITS)
void lstm_biases(uint8_t* out, const dec_weights& W, int l) {
    float lb[2][4][GPAD] = {};
    for (int layer = 0; layer < 2; layer++)
        for (int g = 0; g < 4; g++)
            for (uint32_t u = 0; u < UNITS; u++) lb[layer][g][u] = W.lstm_b[layer][(size_t)g * HD + UNITS * l + u];
    std::memcpy(out, lb, sizeof(lb));
}
void proj_bias(uint8_t* out, const dec_weights& W, int l) {
    float pb[GPAD] = {};
    for (uint32_t u = 0; u < UNITS; u++) pb[u] = W.proj_b[UNITS * l + u];
    std::memcpy(out, pb, sizeof(pb));
}

/// prologue of shim-fed L core l (kernel/dec_common.h PRO_*): own head and bias, LSTM / projector biases, the head and
/// bias of the B core above; v3: then the bias of its streamed head rows (padding rows 0)
void prologue(uint8_t* out, const dec_weights& W, int l) {
    const int c = l / 2, r = l % 2 ? 4 : 2, k = 4 * c + r - 2, kb = k + 1;
    const bool extra = kb == 31;
    head_region(out + 0, W.head, 32 * k, 4);
    head_bias(out + 23040, W.head_b, 32 * k, 32);
    lstm_biases(out + 23232, W, l);
    proj_bias(out + 25280, W, l);
    head_region(out + 25536, W.head, 32 * kb, extra ? 5 : 4);
    head_bias(out + 54336, W.head_b, 32 * kb, extra ? 40 : 32);
    if (!W.stream_head.p) return;
    std::vector<float> sb(SH_ROWS, 0.f);
    for (uint32_t i = 0; i < SH_ROWS; i++) {
        const int tok = (int)(SH_BASE + SH_ROWS * (l - 1) + i);
        if (tok < W.stream_head.rows) sb[i] = W.stream_b[tok];
    }
    std::memcpy(out + PRO_SB, sb.data(), SH_ROWS * 4);
}

/// one lap of L core l: [W_hh0 40][W_hh1 40][W_ih0 40][W_ih1 40][W_p 10] chunks (E': without W_ih0)
std::vector<uint8_t> lap(const dec_weights& W, int l, bool e) {
    std::vector<uint8_t> v;
    v.reserve(170 * (size_t)WCHUNK);
    std::vector<uint8_t> t(TILE);
    const mat* ms[4] = {&W.hh[0], &W.hh[1], &W.ih[0], &W.ih[1]};
    for (int m = 0; m < 4; m++) {
        if (e && m == 2) continue;
        for (int i = 0; i < 20; i++) {
            const int g = i / 5, u = 8 * (i % 5);
            row_tile(t.data(), *ms[m], g * HD + (int)UNITS * l + u);
            v.insert(v.end(), t.begin(), t.end());
        }
    }
    for (int i = 0; i < 5; i++) {
        row_tile(t.data(), W.proj, (int)UNITS * l + 8 * i);
        v.insert(v.end(), t.begin(), t.end());
    }
    return v;
}

/// the values the cores multiply: bfp16 blocks decoded
void quant_rows(const mat& w, std::vector<float>& out) {
    out.resize((size_t)w.rows * HD);
    uint8_t b[9];
    for (int r = 0; r < w.rows; r++)
        for (int k = 0; k < HD; k += 8) {
            pk::encode_block(b, w.p + (size_t)r * HD + k);
            for (int i = 0; i < 8; i++) out[(size_t)r * HD + k + i] = (float)std::ldexp((double)(int8_t)b[1 + i], (int)b[0] - 133);
        }
}

void pack(uint8_t* img, const layout_t& L, const dec_weights& W, int threads) {
    std::memset(img, 0, L.total);
    std::vector<std::vector<uint8_t>> laps(16);
#pragma omp parallel for num_threads(threads)
    for (int l = 0; l < 16; l++) laps[l] = lap(W, l, L.e);
    auto chunk = [&](int l, int i) { return laps[l].data() + (size_t)i * WCHUNK; };
    auto put_stream = [&](const std::string& name, const std::vector<const uint8_t*>& parts, const uint8_t* head, size_t head_bytes) {
        const auto [at, n] = L.stream_at.at(name);
        uint8_t* dst = img + (size_t)at * WCHUNK;
        if (head_bytes + parts.size() * WCHUNK != (size_t)n * WCHUNK) throw std::logic_error("parakeet_tdt_dec_npu: stream " + name);
        if (head_bytes) std::memcpy(dst, head, head_bytes);
        dst += head_bytes;
        for (const uint8_t* p : parts) {
            std::memcpy(dst, p, WCHUNK);
            dst += WCHUNK;
        }
    };
    auto pick = [&](int l, const std::vector<int>& idx) {
        std::vector<const uint8_t*> v;
        for (int i : idx) v.push_back(chunk(l, i));
        return v;
    };
    // embedding table slices ((a)/(b)): rows padded to 34 x 32, column slice c = k tiles [10 c, 10 c + 10)
    std::vector<uint8_t> tbl;
    const int trows = (int)L.tbl_ch * 32;
    if (L.tbl_ch) {
        tbl.assign((size_t)trows * 80 * 9, 0);
        for (int r = 0; r < W.emb.rows; r++)
            for (int kt = 0; kt < 80; kt++) pk::encode_block(tbl.data() + ((size_t)r * 80 + kt) * 9, W.emb.p + (size_t)r * HD + 8 * kt);
    }
    put_stream("P1", pick(0, L.d_idx), nullptr, 0);
    put_stream("P2", pick(0, L.res_idx), nullptr, 0);
    std::vector<uint8_t> slice((size_t)trows * 90);
    for (int c = 0; c < COLS; c++) {
        for (int r = 0; r < trows; r++) std::memcpy(slice.data() + (size_t)r * 90, tbl.data() + ((size_t)r * 80 + 10 * c) * 9, 90);
        put_stream("U" + std::to_string(c), pick(2 * c + 1, L.res_idx), slice.data(), L.tbl_ch ? slice.size() : 0);
        if (c > 0) put_stream("V" + std::to_string(c), pick(2 * c, L.res_idx), nullptr, 0);
    }
    // the hub's records: (0,2)'s head, bias, LSTM and projector biases, then its own head and bias
    std::vector<uint8_t> p(HUB_PRO_RECS * PAY_B, 0);
    head_region(p.data() + 0, W.head, 0, 4);
    head_bias(p.data() + 23040, W.head_b, 0, 32);
    lstm_biases(p.data() + 23232, W, 0);
    proj_bias(p.data() + 25280, W, 0);
    head_region(p.data() + 25536, W.head, 32, 4);
    head_bias(p.data() + 48576, W.head_b, 32, 32);
    for (uint32_t r = 0; r < HUB_PRO_RECS; r++) {
        uint8_t* rec = img + L.hub_pro_off + (size_t)r * REC_B;
        const int32_t h[2] = {RK_PRO, (int32_t)r};
        std::memcpy(rec, h, sizeof(h));
        std::memcpy(rec + 64, p.data() + (size_t)r * PAY_B, PAY_B);
    }
#pragma omp parallel for num_threads(threads)
    for (int l = 1; l < 16; l++) {
        uint8_t* o = img + L.core_off(l);
        prologue(o, W, l);
        uint8_t* d = o + L.core_pro_bytes;
        for (int i : L.d_idx) {
            std::memcpy(d, chunk(l, i), WCHUNK);
            d += WCHUNK;
        }
        if (L.v3) head_region(img + L.head_off(l), W.stream_head, (int)(SH_BASE + SH_ROWS * (l - 1)), SH_TILES);
    }
    if (!L.e) return;
    // E'[token] = W_ih0 . emb[token] (bfp16 values, float64 sums, fp32 result): the 4 gates x 40 units of core l at
    // L.e_at(token, l)
    std::vector<float> wq, eq;
    quant_rows(W.ih[0], wq);
    quant_rows(W.emb, eq);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
    for (int tok = 0; tok < W.emb.rows; tok++) {
        const float* er = eq.data() + (size_t)tok * HD;
        for (int l = 0; l < 16; l++)
            for (int g = 0; g < 4; g++)
                for (uint32_t u = 0; u < UNITS; u++) {
                    const int j = g * HD + (int)UNITS * l + (int)u;
                    const float* wr = wq.data() + (size_t)j * HD;
                    double s = 0;
                    for (int k = 0; k < HD; k++) s += (double)er[k] * (double)wr[k];
                    const float v = (float)s;
                    const int col = g * (int)UNITS + (int)u;
                    std::memcpy(img + L.e_at(tok, l) + (size_t)col * 4, &v, 4);
                }
    }
}

struct launch_key {
    int mode, ctrl, K, n_recs, out_blocks;
    bool operator<(const launch_key& o) const {
        return std::tie(mode, ctrl, K, n_recs, out_blocks) < std::tie(o.mode, o.ctrl, o.K, o.n_recs, o.out_blocks);
    }
};

void mt_bd(npu_sequence* seq, npu_tiles mt, uint32_t bd, uint32_t words, uint32_t addr_words) {
    const uint32_t w[8] = {words, addr_words, 0, 0, 0, 0, 0, 1u << 31};
    for (uint32_t i = 0; i < 8; i++) seq->rtp_write(mt, MT_BD_BASE + MT_BD_STRIDE * bd + 4 * i, w[i]);
}

/// the launch sequence: output BD, L2 load (memtile BDs 23/47 + shim BDs 0/1), the hub's records (prologue from the
/// weights, then the inputs), every shim-fed core's prologue + lap BDs (and E' row BDs), the RTP lock, the output wait
void gen_launch(npu_sequence* seq, const layout_t& L, const launch_key& k) {
    seq->clear_cmds();
    seq->npu_dma_memcpy_nd(4, 2, S2MM, IT0, (npu_bd_id)7, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, (uint32_t)k.out_blocks * OUT_B / 4},
                           {0, 0, 0, 1}, -1, 0, true);
    for (uint32_t c = 0; c < COLS; c++) {
        const npu_tiles it = get_tile(0, c), mt = get_tile(1, c);
        const uint32_t n = L.bound[c + 1] - L.bound[c], h = n / 2, base = L.bound[c] * WCHUNK;
        mt_bd(seq, mt, MT_LOAD_BD0, h * WCHUNK / 4, MT_OWN_WORDS);
        mt_bd(seq, mt, MT_LOAD_BD1, (n - h) * WCHUNK / 4, MT_OWN_WORDS + h * WCHUNK / 4);
        seq->rtp_write(mt, MT_S2MM0_QUEUE, MT_LOAD_BD0);
        seq->rtp_write(mt, MT_S2MM1_QUEUE, MT_LOAD_BD1);
        seq->npu_dma_memcpy_nd(4, 0, MM2S, it, (npu_bd_id)0, it_channel_0, {0, 0, 0, base / 4}, {1, 1, 1, h * WCHUNK / 4}, {0, 0, 0, 1},
                               PKT_LOAD0, 0, true);
        seq->npu_dma_memcpy_nd(4, 0, MM2S, it, (npu_bd_id)1, it_channel_1, {0, 0, 0, (base + h * WCHUNK) / 4}, {1, 1, 1, (n - h) * WCHUNK / 4},
                               {0, 0, 0, 1}, PKT_LOAD1, 0, true);
        for (uint32_t ch = 0; ch < 2; ch++) {
            const npu_it_channel itc = ch ? it_channel_1 : it_channel_0;
            const int pkt = ch ? PKT_CORE1 : PKT_CORE0;
            if (c == 0 && ch == 0) {
                seq->npu_dma_memcpy_nd(4, 0, MM2S, it, (npu_bd_id)2, itc, {0, 0, 0, (uint32_t)(L.hub_pro_off / 4)},
                                       {1, 1, 1, HUB_PRO_RECS * REC_B / 4}, {0, 0, 0, 1}, pkt, 0, false);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, it, (npu_bd_id)6, itc, {0, 0, 0, 0}, {1, 1, 1, (uint32_t)k.n_recs * REC_B / 4},
                                       {0, 0, 0, 1}, pkt, 0, false);
                continue;
            }
            const uint32_t l = 2 * c + ch, off = (uint32_t)L.core_off(l);
            seq->npu_dma_memcpy_nd(4, 0, MM2S, it, (npu_bd_id)(2 + ch), itc, {0, 0, 0, off / 4}, {1, 1, 1, (uint32_t)(L.core_pro_bytes / 4)},
                                   {0, 0, 0, 1}, pkt, 0, false);
            const uint32_t lap_words = L.dch * WCHUNK / 4, lap_at = (uint32_t)((off + L.core_pro_bytes) / 4);
            if (L.e) {
                // the hub's control packets set the d1 / d2 strides per token (v3: 3 x 2 rows, else 2 x 2)
                const uint32_t ebd = E_BD0 + ch;
                seq->npu_dma_memcpy_nd(4, 0, MM2S, it, (npu_bd_id)ebd, itc, {0, 0, 0, (uint32_t)(L.e_off(l) / 4)},
                                       {1, L.v3 ? 3u : 2u, 2, E_ROW_W}, {0, E_ROW_W, E_ROW_W, 1}, pkt, 0, false, normal_cache, 15, false);
                seq->rtp_write(it, SHIM_BD_BASE + SHIM_BD_STRIDE * ebd + 28, ((4 + ch) << 27) | (1u << 26) | (1u << 25));
            }
            if (k.ctrl) {
                seq->npu_dma_memcpy_nd(4, 0, MM2S, it, (npu_bd_id)(4 + ch), itc, {0, 0, 0, lap_at}, {1, 1, 1, lap_words}, {0, 0, 0, 1}, pkt,
                                       0, false, normal_cache, 15, false);
                if (L.v3) {
                    // the streamed head rows: after the lap (chained), or alone (a joint step without a predictor step)
                    const uint32_t hbd = SH_BD0 + ch;
                    seq->rtp_write(it, SHIM_BD_BASE + SHIM_BD_STRIDE * (4 + ch) + 28, (hbd << 27) | (1u << 26) | (1u << 25));
                    seq->npu_dma_memcpy_nd(4, 0, MM2S, it, (npu_bd_id)hbd, itc, {0, 0, 0, (uint32_t)(L.head_off(l) / 4)},
                                           {1, 1, 1, SH_TILES * TILE / 4}, {0, 0, 0, 1}, pkt, 0, false, normal_cache, 15, false);
                }
            } else if (k.K > 0)
                seq->npu_dma_memcpy_nd(4, 0, MM2S, it, (npu_bd_id)(4 + ch), itc, {0, 0, 0, lap_at}, {(uint32_t)k.K, 1, 1, lap_words},
                                       {0, 0, 0, 1}, pkt, 0, false);
        }
    }
    for (uint32_t c = 0; c < COLS; c++) {
        seq->npu_dma_wait(get_tile(0, c), MM2S, it_channel_0);
        seq->npu_dma_wait(get_tile(0, c), MM2S, it_channel_1);
    }
    seq->rtp_write(get_tile(3, 0), CT_LOCK_BASE + 16 * RTP_SYNC, 1);
    seq->npu_dma_wait(IT0, S2MM, it_channel_0);
    seq->cmds2seq();
    // the memtile BD writes (8 consecutive words) become blockwrites; the 1-word writes stay write32 (HRX)
    parakeet_tdt_seq::merge_sequence(*seq);
}

int timeout_ms() {
    static const int v = [] {
        const char* e = std::getenv("PARAKEET_NPU_TIMEOUT_MS");
        const int t = e ? std::atoi(e) : 0;
        return t > 0 ? t : 5000;
    }();
    return v;
}

struct run_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct rec_writer {
    uint8_t* p;
    size_t cap;
    uint32_t n = 0;
    int32_t* hdr() { return (int32_t*)(p + (size_t)n * REC_B); }
    uint8_t* pay() { return p + (size_t)n * REC_B + 64; }
    void open(int kind) {
        if (n >= cap) throw std::logic_error("parakeet_tdt_dec_npu: input records");
        std::memset(p + (size_t)n * REC_B, 0, REC_B);
        hdr()[0] = kind;
    }
    void next() { n++; }
};

struct state_t {
    std::vector<uint8_t> parts[5];   // h0, h1 (bf16 x 640), c0, c1, dec (fp32 x 640)
};

struct end_t {
    int reason = 0, s = 0, t = 0, prev = 0, need_pred = 0, laps = 0, steps = 0, blocks = 0;
};

}  // namespace

struct parakeet_tdt_dec_npu::Impl {
    path p;
    layout_t L;
    int threads = 1;
    npu_app_manager* mgr = nullptr;
    std::unique_ptr<npu_app> io;
    buffer<uint8_t> W, in, out;
    struct seq_t {
        std::unique_ptr<npu_app> app;
#if !defined(FLM_USE_HRX)
        std::unique_ptr<xrt::run> run;
#endif
    };
    parakeet_tdt_lru::cache<launch_key, seq_t> seqs{SEQ_CACHE};
    std::vector<uint16_t> enc;   // the chunk's joint_enc, bf16
    timing t;
    long launch_count = 0, abort_launch = -1, stuck_launch = parakeet_tdt_test::stuck_at("dec");
    int abort_us = 0;
#if !defined(FLM_USE_HRX)
    seq_t stuck_seq;   // the stuck launch's app and run: out of the cache, parked with this part
#endif

    int vocab = VOCAB, blank = BLANK, nout = NOUT;   // real ids (v3: 8193, 8192, 8198)

    Impl(path p_, bool v3) : p(p_), L(p_ == path::e, v3) {
        if (v3) {
            vocab = V3_VOCAB;
            blank = V3_BLANK;
            nout = V3_VOCAB + 5;
        }
    }
    bool ctrl() const { return p != path::b; }

    seq_t& get(const launch_key& k) {
        if (seq_t* hit = seqs.find(k)) return *hit;
        const auto t0 = clk::now();
        seq_t s;
        s.app = std::make_unique<npu_app>(mgr->create_app());
        gen_launch(s.app->seq(), L, k);
#if !defined(FLM_USE_HRX)
        s.run = std::make_unique<xrt::run>(s.app->create_run(W, in, out));
#endif
        t.setup += since(t0);
        return seqs.put(k, std::move(s));
    }

    template <class Run>
    void wait(Run& r, clk::time_point t0, long id) {
#if defined(FLM_USE_HRX)
        (void)t0;
        (void)id;
        flm::npu::wait_for_completion(r, "parakeet_tdt decoder launch");
#else
        // poll (a blocking wait after an idle gap costs ~0.5 ms more); abort on a timeout. On this driver an aborted
        // launch may still complete: it counts as failed either way. Still not done 2 s after the abort: stuck, no
        // retry in this hardware context.
        const auto limit = std::chrono::milliseconds(timeout_ms()), grace = std::chrono::milliseconds(2000);
        bool aborted = false;
        clk::time_point t_abort;
        ert_cmd_state st;
        for (;;) {
            st = r.state();
            if (id == stuck_launch) st = ERT_CMD_STATE_RUNNING;
            if (st != ERT_CMD_STATE_NEW && st != ERT_CMD_STATE_QUEUED && st != ERT_CMD_STATE_RUNNING && st != ERT_CMD_STATE_SUBMITTED) break;
            const auto now = clk::now();
            const auto el = now - t0;
            const bool test_abort = (id == abort_launch && el >= std::chrono::microseconds(abort_us)) || id == stuck_launch;
            if (!aborted && (test_abort || el > limit)) {
                r.abort();
                aborted = true;
                t_abort = now;
            }
            if (aborted && now - t_abort > grace)
                throw parakeet_tdt_npu_stuck("parakeet_tdt decoder launch " + std::to_string(id) + " is still in state " + std::to_string((int)st) +
                                             " 2 s after its abort");
            std::this_thread::yield();
        }
        if (st != ERT_CMD_STATE_COMPLETED || aborted)
            throw run_error("parakeet_tdt decoder launch " + std::to_string(id) + " ended in state " + std::to_string((int)st) +
                            (aborted ? " (aborted)" : ""));
#endif
    }

    void launch(const launch_key& k, uint32_t n_recs) {
        seq_t& s = get(k);
        in.sync_to_device_bytes((size_t)n_recs * REC_B);
        const long id = launch_count++;
        const auto t0 = clk::now();
        try {
#if defined(FLM_USE_HRX)
            auto r = s.app->create_run(W, in, out);
            r.start();
            wait(r, t0, id);
#else
            s.run->start();
            wait(*s.run, t0, id);
#endif
        } catch (const run_error&) {
            seqs.erase(k);   // a fresh app and run for the retry
            throw;
        }
#if !defined(FLM_USE_HRX)
        catch (const parakeet_tdt_npu_stuck&) {
            stuck_seq = std::move(s);
            seqs.erase(k);
            throw;
        }
#endif
        const double d = since(t0);
        if (t.launches == 0) t.first = d;
        t.launch += d;
        t.launches++;
        out.sync_from_device_bytes((size_t)k.out_blocks * OUT_B);
    }

    void write_cfg(rec_writer& w, int mode, int flags, int K, int F, int t0, int n_win, int prev, int s0, int need_pred, int restore,
                   int n_pad, int cap_launch, int cap_total, int out_blocks) {
        w.open(RK_CFG);
        int32_t* h = w.hdr();
        const int v[15] = {RK_CFG, mode, flags, K, F, t0, n_win, prev, s0, need_pred, restore, n_pad, cap_launch, cap_total, out_blocks};
        for (int i = 0; i < 15; i++) h[i] = v[i];
        w.next();
    }
    void write_state(rec_writer& w, const state_t& st) {
        for (int r = 0; r < (int)N_STATE_RECS; r++) {
            const int part = r < 2 ? r : 2 + (r - 2) / 2;
            const size_t off = r < 2 ? 0 : (size_t)((r - 2) % 2) * PAY_B;
            if (st.parts[part].size() < off + PAY_B) throw run_error("parakeet_tdt decoder: state block missing");
            w.open(RK_STATE);
            w.hdr()[1] = r;
            std::memcpy(w.pay(), st.parts[part].data() + off, PAY_B);
            w.next();
        }
    }

    /// the output blocks of a free-mode launch; checks that the steps carry on from (s0, t0, prev0)
    end_t parse_free(int blocks, std::vector<int32_t>& steps, state_t& st, int F, int s0, int t0, int prev0) {
        end_t e;
        const size_t first = steps.size();
        for (int b = 0; b < blocks; b++) {
            const uint8_t* blk = out.data() + (size_t)b * OUT_B;
            const int32_t* h = (const int32_t*)blk;
            if (h[0] == OB_STEPS) {
                if (h[1] < 0 || h[1] > (int)STEPS_PER_BLOCK) throw run_error("parakeet_tdt decoder: bad step block");
                steps.insert(steps.end(), h + 16, h + 16 + 8 * h[1]);
            } else if (h[0] == OB_STATE) {
                if (h[1] < 0 || h[1] > 4 || h[2] < 0 || h[2] > (int)(OUT_B - 64)) throw run_error("parakeet_tdt decoder: bad state block");
                st.parts[h[1]].assign(blk + 64, blk + 64 + h[2]);
            } else if (h[0] == OB_END) {
                e = {h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8]};
            }
        }
        if (!e.reason) throw run_error("parakeet_tdt decoder: no end block");
        int s = s0, t = t0, prev = prev0;
        for (size_t i = first; i < steps.size(); i += 8) {
            const int32_t* q = steps.data() + i;
            if (q[0] != s || q[4] != t || q[5] != prev || q[1] < 0 || q[1] >= vocab || q[2] < 0 || q[2] > 4 || t >= F)
                throw run_error("parakeet_tdt decoder: inconsistent step " + std::to_string(s));
            const int d = (q[1] == blank && q[2] == 0) ? 1 : q[2];
            if (q[1] != blank) prev = q[1];
            t += d;
            s++;
        }
        if (e.s != s || (e.reason == R_END && t < F) || e.steps != (int)((steps.size() - first) / 8))
            throw run_error("parakeet_tdt decoder: end block does not match the steps");
        return e;
    }

    /// one chunk, free mode; may take several launches ((b) always, (a)/E' when a chunk has more than CAP_LAUNCH steps)
    std::vector<int32_t> run_free(int F, int cap_total, bool& capped) {
        std::vector<int32_t> steps;
        const bool by_ctrl = ctrl();
        int tt = 0, prev = blank, need_pred = 1, s = 0, restore = 0;
        state_t st;
        for (int n = 0;; n++) {
            if (n > 4000) throw run_error("parakeet_tdt decoder: too many launches");
            const int remaining = F - tt;
            int K = 0, n_win = remaining;
            if (!by_ctrl) {
                K = std::min(256, std::max(4, (int)std::ceil(0.35 * remaining)));
                n_win = std::min(remaining, std::max(16, (int)std::ceil(K / 0.2)));
            }
            const int n_frame_recs = (n_win + FRAME_BUCKET - 1) / FRAME_BUCKET * FRAME_BUCKET, n_pad = n_frame_recs - n_win;
            rec_writer w{in.data(), IN_RECS};
            write_cfg(w, 1, by_ctrl ? FL_CTRL : 0, K, F, tt, n_win, prev, s, need_pred, restore, n_pad, CAP_LAUNCH, cap_total, FREE_OUT_BLOCKS);
            if (restore) write_state(w, st);
            for (int f = 0; f < n_win; f++) {
                w.open(RK_FRAME);
                w.hdr()[1] = tt + f;
                std::memcpy(w.pay(), enc.data() + (size_t)(tt + f) * HD, PAY_B);
                w.next();
            }
            for (int f = 0; f < n_pad; f++) {
                w.open(RK_PAD);
                w.next();
            }
            const launch_key k{1, by_ctrl ? 1 : 0, K, (int)w.n, (int)FREE_OUT_BLOCKS};
            launch(k, w.n);
            const end_t e = parse_free(FREE_OUT_BLOCKS, steps, st, F, s, tt, prev);
            if (e.reason == R_END || e.reason == R_CAP) {
                capped = e.reason == R_CAP && e.t < F;
                return steps;
            }
            tt = e.t;
            prev = e.prev;
            need_pred = e.need_pred;
            s = e.s;
            restore = 1;
        }
    }
};

const char* parakeet_tdt_dec_npu::xclbin_name(path p, bool v3) {
    return v3 ? "dec_loop_v3.xclbin" : p == path::e ? "dec_loop_e.xclbin" : "dec_loop.xclbin";
}
const char* parakeet_tdt_dec_npu::name(path p) { return p == path::e ? "e" : p == path::a ? "a" : "b"; }

parakeet_tdt_dec_npu::parakeet_tdt_dec_npu(npu_xclbin_manager* npu, const std::string& xclbin_dir, const parakeet_tdt_cpu::safetensors_file& f,
                                           const parakeet_tdt_decoder_config& cfg, path p)
    : impl_(std::make_unique<Impl>(p, cfg.vocab == V3_VOCAB)) {
    Impl& I = *impl_;
    const bool v3 = I.L.v3;
    if (cfg.hidden != HD || cfg.layers != 2 || cfg.vocab != I.vocab || cfg.blank != I.blank || cfg.durations != std::vector<int>{0, 1, 2, 3, 4})
        throw std::runtime_error("parakeet_tdt_dec_npu: dec_loop is built for hidden 640, 2 layers, 1025 or 8193 tokens (blank last), "
                                 "durations 0..4");
    if (v3 && p != path::e) throw std::runtime_error("parakeet_tdt_dec_npu: the 8193-token dec_loop runs on path e only");
    if (!npu) throw std::runtime_error("parakeet_tdt_dec_npu: no NPU");
    const std::string xclbin = (std::filesystem::path(xclbin_dir) / xclbin_name(p, v3)).string();
    if (xclbin_dir.empty() || !std::filesystem::exists(xclbin)) throw std::runtime_error("no " + xclbin);
    I.threads = parakeet_tdt_cpu::threads();
    dec_weights W;
    auto m = [&](const std::string& n, int rows) {
        const parakeet_tdt_cpu::st_tensor& t = f.get(n);
        if (t.numel() != (size_t)rows * HD) throw std::runtime_error("parakeet_tdt_dec_npu: " + n + " has the wrong size");
        return mat{t.bits(), rows};
    };
    for (int l = 0; l < 2; l++) {
        const std::string s = std::to_string(l);
        W.hh[l] = m("decoder.lstm.weight_hh_l" + s, 4 * HD);
        W.ih[l] = m("decoder.lstm.weight_ih_l" + s, 4 * HD);
        W.lstm_b[l] = f.f32("decoder.lstm.bias_ih_l" + s);
        const std::vector<float> bh = f.f32("decoder.lstm.bias_hh_l" + s);
        if (W.lstm_b[l].size() != (size_t)4 * HD || bh.size() != (size_t)4 * HD) throw std::runtime_error("parakeet_tdt_dec_npu: LSTM bias size");
        for (int i = 0; i < 4 * HD; i++) W.lstm_b[l][i] += bh[i];
    }
    W.proj = m("decoder.decoder_projector.weight", HD);
    W.proj_b = f.f32("decoder.decoder_projector.bias");
    W.head = m("joint.head.weight", I.nout);
    W.head_b = f.f32("joint.head.bias");
    W.emb = m("decoder.embedding.weight", I.vocab);
    if (W.proj_b.size() != (size_t)HD || W.head_b.size() != (size_t)I.nout) throw std::runtime_error("parakeet_tdt_dec_npu: bias size");
    // v3: resident rows = tokens 0..1023, then blank and the durations (the real rows 8192..8197); the rest streams
    std::vector<uint16_t> vhead;
    if (v3) {
        W.stream_head = mat{W.head.p, V3_BLANK};
        W.stream_b = W.head_b;
        vhead.resize((size_t)NOUT * HD);
        std::vector<float> vb(NOUT);
        for (int v = 0; v < NOUT; v++) {
            const int r = v < BLANK ? v : V3_BLANK + (v - BLANK);
            std::memcpy(vhead.data() + (size_t)v * HD, W.head.p + (size_t)r * HD, HD * sizeof(uint16_t));
            vb[v] = W.stream_b[r];
        }
        W.head = mat{vhead.data(), NOUT};
        W.head_b = std::move(vb);
    }
    I.mgr = npu->register_xclbin(xclbin);
    I.io = std::make_unique<npu_app>(I.mgr->create_app());
    I.W = I.io->create_bo_buffer<uint8_t>(I.L.total);
    I.in = I.io->create_bo_buffer<uint8_t>(IN_RECS * REC_B);
    I.out = I.io->create_bo_buffer<uint8_t>(OUT_BLOCKS * OUT_B);
    pack(I.W.data(), I.L, W, I.threads);
    std::memset(I.in.data(), 0, IN_RECS * REC_B);
    std::memset(I.out.data(), 0, OUT_BLOCKS * OUT_B);
    I.W.sync_to_device();
    I.in.sync_to_device();
    I.out.sync_to_device();
    I.enc.resize((size_t)max_frames * HD);
}

parakeet_tdt_dec_npu::~parakeet_tdt_dec_npu() {
#if !defined(FLM_USE_HRX)
    parakeet_tdt_drop_parked_run(impl_->stuck_seq.run, "decoder");
#endif
}

parakeet_tdt_dec_npu::path parakeet_tdt_dec_npu::which() const { return impl_->p; }
const parakeet_tdt_dec_npu::timing& parakeet_tdt_dec_npu::last_timing() const { return impl_->t; }

void parakeet_tdt_dec_npu::test_abort(int launches_from_now, int us) {
    impl_->abort_launch = impl_->launch_count + launches_from_now;
    impl_->abort_us = us;
}

std::vector<parakeet_tdt_decoder::step> parakeet_tdt_dec_npu::greedy(const float* joint_enc, int frames, bool* capped) {
    Impl& I = *impl_;
    I.t = {};
    const auto t0 = clk::now();
    std::vector<parakeet_tdt_decoder::step> r;
    if (capped) *capped = false;
    if (frames <= 0) return r;
    if (frames > max_frames) throw std::logic_error("parakeet_tdt_dec_npu: more than max_frames frames");
    for (size_t i = 0; i < (size_t)frames * HD; i++) I.enc[i] = pk::f2bf(joint_enc[i]);
    std::vector<int32_t> steps;
    bool cap = false;
    for (int attempt = 0;; attempt++) {
        try {
            steps = I.run_free(frames, 10 * frames - 1, cap);
            break;
        } catch (const run_error& e) {
            if (attempt >= 1) throw;
            I.t.retries++;
            std::fprintf(stderr, "parakeet_tdt: %s; running the chunk on the array again\n", e.what());
        }
    }
    for (size_t i = 0; i < steps.size(); i += 8) {
        parakeet_tdt_decoder::step s;
        s.t = steps[i + 4];
        s.prev = steps[i + 5];
        s.token = steps[i + 1];
        s.duration = (s.token == I.blank && steps[i + 2] == 0) ? 1 : steps[i + 2];
        r.push_back(s);
        I.t.tokens += s.token != I.blank;
    }
    I.t.steps = (int)r.size();
    if (capped) *capped = cap;
    I.t.total = since(t0);
    return r;
}

void parakeet_tdt_dec_npu::forced(const float* joint_enc, int frames, const std::vector<int>& tv, const std::vector<int>& tok,
                                  std::vector<float>& logits) {
    Impl& I = *impl_;
    I.t = {};
    const auto t0 = clk::now();
    const int S = (int)tv.size();
    logits.assign((size_t)S * I.nout, 0.f);
    if (S == 0) return;
    if (S > max_forced_steps || (int)tok.size() != S || frames > max_frames) throw std::logic_error("parakeet_tdt_dec_npu: forced path too long");
    for (size_t i = 0; i < (size_t)frames * HD; i++) I.enc[i] = pk::f2bf(joint_enc[i]);
    int K = 0;
    for (int k = 0; k < S; k++) K += (k == 0 || tok[k - 1] != I.blank);
    if (!I.ctrl() && K > 256) throw std::logic_error("parakeet_tdt_dec_npu: forced path has more than 256 predictor steps");
    for (int attempt = 0;; attempt++) {
        try {
            rec_writer w{I.in.data(), IN_RECS};
            I.write_cfg(w, 0, FL_LOGITS | (I.ctrl() ? FL_CTRL : 0), K, frames, 0, S, I.blank, 0, 1, 0, 0, S, 10 * frames - 1, S + 1);
            int prev = I.blank;
            for (int k = 0; k < S; k++) {
                if (tv[k] < 0 || tv[k] >= frames) throw std::logic_error("parakeet_tdt_dec_npu: path frame out of range");
                w.open(RK_STEP);
                int32_t* h = w.hdr();
                h[1] = k;
                h[2] = (k == 0 || tok[k - 1] != I.blank);
                h[3] = tv[k];
                h[4] = prev;
                h[5] = tok[k];
                std::memcpy(w.pay(), I.enc.data() + (size_t)tv[k] * HD, PAY_B);
                w.next();
                if (tok[k] != I.blank) prev = tok[k];
            }
            const launch_key key{0, I.ctrl() ? 1 : 0, K, (int)w.n, S + 1};
            I.launch(key, w.n);
            for (int k = 0; k < S; k++) {
                const uint8_t* blk = I.out.data() + (size_t)k * OUT_B;
                const int32_t* h = (const int32_t*)blk;
                if (h[0] != OB_LOGITS || h[1] != k || h[5] != tv[k]) throw run_error("parakeet_tdt decoder: bad logits block " + std::to_string(k));
                float* lk = logits.data() + (size_t)k * I.nout;
                if (!I.L.v3) {
                    std::memcpy(lk, blk + 64, NOUT * sizeof(float));
                    continue;
                }
                // v3: the block holds the resident (virtual) rows; of the streamed tokens only the best one comes back,
                // as its index (h[2]) and its order key (h[4], the float bits made monotonic: b < 0 ? b ^ 0x7FFFFFFF : b)
                std::fill(lk, lk + I.nout, -std::numeric_limits<float>::infinity());
                const float* vl = (const float*)(blk + 64);
                for (int v = 0; v < NOUT; v++) lk[v < BLANK ? v : V3_BLANK + (v - BLANK)] = vl[v];
                if (h[2] >= BLANK && h[2] < V3_BLANK) {
                    const int32_t b = h[4] < 0 ? h[4] ^ 0x7FFFFFFF : h[4];
                    std::memcpy(lk + h[2], &b, sizeof(float));
                }
            }
            break;
        } catch (const run_error& e) {
            if (attempt >= 1) throw;
            I.t.retries++;
            std::fprintf(stderr, "parakeet_tdt: %s; running the chunk on the array again\n", e.what());
        }
    }
    I.t.steps = S;
    I.t.total = since(t0);
}
