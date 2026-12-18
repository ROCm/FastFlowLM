// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Parakeet TDT greedy loop on the array: what the core roles share. Code notes: ../README.md.
#pragma once
#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"

typedef bfloat16 bf16;

#define DEC_PERSIST __attribute__((section(".data"))) volatile int

// ---- sizes ----
constexpr int HD = 640;
constexpr int KT = 80;
constexpr int TILE_B = 72;
constexpr int ROWTILE_B = KT * TILE_B;   // 5760
constexpr int WCHUNK_B = 2880;
constexpr int HALF_KT = 40;
constexpr int UNITS = 40;
constexpr int GPAD = 64;
constexpr int MSG_B = 1344, REC_B = 1344, OUT_B = 4288, PAY_B = 1280, OUT_PAY_B = 4224;
constexpr int NLOGIT = 1056;
#ifdef DEC_V3
// v3 (8192 tokens + blank): the resident head rows are virtual: 0..1023 = tokens 0..1023, 1024 = blank, 1025..1029 =
// durations (the host packs them so); the ids the argmax gives out are the real ones
constexpr int BLANK = 8192, NTOK = 8193;
#else
constexpr int BLANK = 1024, NTOK = 1025;
#endif

// ---- the lap: 170 chunks [W_hh0 40][W_hh1 40][W_ih0 40][W_ih1 40][W_p 10]; 64 of them come from the north ring ----
#ifdef DEC_EPRIME
// E': W_ih0 . emb comes per token from DDR (2 chunks first in the shim lap stream); the lap has no W_ih0 part
#ifdef DEC_V3
// v3: 8196 E' rows need 3 dims (6 rows, the last one = the token's), 3 chunks
constexpr int E_CHUNKS = 3;
#else
constexpr int E_CHUNKS = 2;
#endif
constexpr int LAP = 130, RES = 80, DCH = LAP - RES, E_CH = E_CHUNKS, PRO_CH = 20, TBL_CH = 0, TBL_ROWS = 32, TBL_ROW_B = 90,
              FIRST_RES = -1;
constexpr int E_ROW_B = 1440, E_OWN = (2 * E_CH - 1) * E_ROW_B - (E_CH - 1) * WCHUNK_B, E_02 = E_OWN + 640, E_ROW_W = E_ROW_B / 4;
constexpr bool res_at(int i) { return ((i + 1) * RES) / LAP > (i * RES) / LAP; }
#else
constexpr int LAP = 170, RES = 64, DCH = LAP - RES, E_CH = 0, PRO_CH = 20, TBL_CH = 34, TBL_ROWS = 32, TBL_ROW_B = 90,
              FIRST_RES = 16;
constexpr bool res_at(int i) { return i >= FIRST_RES && ((i - 15) * RES) / 154 > ((i - 16) * RES) / 154; }
#endif
struct res_mask_t {
    uint32_t w[6];
    constexpr res_mask_t() : w{} {
        for (int i = 0; i < LAP; i++)
            if (res_at(i)) w[i >> 5] |= 1u << (i & 31);
    }
};
constexpr res_mask_t RES_MASK{};
static inline bool is_res(int i) { return (RES_MASK.w[i >> 5] >> (i & 31)) & 1; }

// ---- lock ids (iron/dec_loop_aie.py) ----
constexpr int W_PROD = 0, W_CONS = 1, M_PROD = 2, M_CONS = 3, O_PROD = 4, O_CONS = 5, RTP_SYNC = 6, G_FULL = 7,
              HEAD_READY = 8, Q_PROD = 9, Q_CONS = 10, RES_GO = 11, CTRL_GO = 12, CTRL_D = 13, CTRL_SENT = 14;

// ---- the common workspace ----
constexpr int V_SLOT_OFF = 0;
constexpr int V_OFF = 64;
constexpr int HEADB_OFF = 4288;
constexpr int XT_OFF = 4480;
constexpr int X0_OFF = 10240;
constexpr int X1_OFF = 11520;
constexpr int XI_OFF = 12800;
constexpr int LG_OFF = 14080;
constexpr int HEAD_OFF = 14336;
constexpr int RTP_OFF = 14272;
constexpr int WS_BYTES = HEAD_OFF + 5 * ROWTILE_B;   // 43136

// ---- L core state ----
constexpr int LB_OFF = 0, PB_OFF = 2048, G0_OFF = 2304, G1_OFF = 3328, C0_OFF = 4352, C1_OFF = 4608, HS_OFF = 4864;
#ifdef DEC_V3
// + the bias of the streamed head rows (SH_ROWS fp32)
constexpr int SB_OFF = 5120, LSTATE_BYTES = 7040;
#else
constexpr int LSTATE_BYTES = 5120;
#endif

// ---- prologue of a shim-fed L core (bytes, 20 chunks): own head, own bias, LSTM / projector biases, the head and
//      bias of the B core above ----
constexpr int PRO_HEAD = 0, PRO_HEADB = 23040, PRO_LB = 23232, PRO_PB = 25280, PRO_BHEAD = 25536,
              PRO_BHEADB = 54336, PRO_BYTES = 54528;
#ifdef DEC_V3
// v3: + the bias of the streamed head rows. The head rows past the resident ones stream from DDR every joint step to
// the 15 shim-fed L cores (shim BDs 10/11): core l gets tokens [SH_BASE + SH_ROWS (l - 1), + SH_ROWS), SH_TILES
// rowtiles of 2 chunks; rows from BLANK on are padding
constexpr int SH_BASE = 1024, SH_TILES = 60, SH_ROWS = 8 * SH_TILES, PRO_SB = PRO_BYTES, PRO_SB_END = PRO_SB + 4 * SH_ROWS;
static_assert(PRO_SB_END <= PRO_CH * WCHUNK_B && SB_OFF + 4 * SH_ROWS <= LSTATE_BYTES, "v3 prologue / L core state");
#endif
// ---- the hub's records for (0,2) and itself ----
constexpr int HP_HEAD = 0, HP_HEADB = 23040, HP_LB = 23232, HP_PB = 25280, HP_OWNHEAD = 25536, HP_OWNHEADB = 48576,
              HP_BYTES = 48768, HP_RECS = 39;

// ---- messages (hub broadcast): header int32 [type, step, flags, arg] ----
constexpr int MT_START = 1, MT_STATE = 2, MT_PRED = 3, MT_EMB = 4, MT_H0 = 5, MT_H1 = 6, MT_Z = 7, MT_SAVE = 8,
              MT_DRAIN = 9, MT_END = 10;
constexpr int FL_LOGITS = 1, FL_CTRL = 2;

// ---- records (hub input): header int32 [kind, ...] ----
constexpr int RK_CFG = 1, RK_STATE = 2, RK_FRAME = 3, RK_STEP = 4, RK_PAD = 5, RK_PRO = 6;
constexpr int N_STATE_RECS = 8;
// cfg words: 1 mode, 2 flags, 3 K, 4 F_total, 5 t0, 6 n_win, 7 prev, 8 s0, 9 need_pred, 10 restore, 11 n_pad,
//            12 cap_launch, 13 cap_total, 14 out_blocks
// step record words (forced): 1 step, 2 do_pred, 3 t, 4 prev, 5 path token, 6 path duration

// ---- output blocks: header int32 [kind, count, ...]; step entries of 8 int32 ----
constexpr int OB_PAD = 0, OB_STEPS = 1, OB_STATE = 2, OB_END = 3, OB_LOGITS = 4;
constexpr int STEPS_PER_BLOCK = 132;

// ---- lock helpers by direction: own +48, west +16, north +32, south +0 ----
enum dir_t { D_OWN = 48, D_WEST = 16, D_NORTH = 32, D_SOUTH = 0 };
static inline void acq(dir_t d, int id, int v = 1) { acquire_greater_equal(id + (int)d, v); }
static inline void rel(dir_t d, int id, int v = 1) { release(id + (int)d, v); }

using MMUL = aie::mmul<8, 8, 8, bfp16ebs8, bfp16ebs8, accauto>;

static inline void make_tiles(uint8* xt, const bf16* x) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out((bfp16ebs8*)xt);
    for (int j = 0; j < KT; j += 2) {
        const aie::vector<bf16, 16> v = aie::load_v<16>(x + 8 * j);
        aie::vector<bf16, 64> a0 = aie::zeros<bf16, 64>(), a1 = aie::zeros<bf16, 64>();
        a0.insert(0, v.extract<8>(0));
        a1.insert(0, v.extract<8>(1));
        out << aie::accum<accfloat, 64>(a0).to_vector<bfp16ebs8>();
        out << aie::accum<accfloat, 64>(a1).to_vector<bfp16ebs8>();
    }
}

static inline void mv_part(MMUL& acc, const uint8* w, const uint8* xt, int j0, int n) {
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8*)(xt + j0 * TILE_B));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8*)w);
    for (int j = 0; j < n; j++) acc.mac(xs.pop(), aie::op_transpose(ws.pop()));
}

static inline MMUL acc_init(const float* init) {
    aie::vector<float, 64> v = aie::zeros<float, 64>();
    v.insert(0, aie::load_v<8>(init));
    return MMUL(v);
}

static inline aie::vector<float, 8> acc_row0(MMUL& acc) { return acc.template to_vector<float>().template extract<8>(0); }

static inline bool better(int32_t ka, int32_t ia, int32_t kb, int32_t ib) { return ka > kb || (ka == kb && ia < ib); }

static inline void head_logits(float* lg, const uint8* head, const float* hb, const uint8* xt, int n_tiles) {
    for (int t = 0; t < n_tiles; t++) {
        MMUL acc = acc_init(hb + 8 * t);
        mv_part(acc, head + t * ROWTILE_B, xt, 0, KT);
        aie::store_v(lg + 8 * t, acc_row0(acc));
    }
}

static inline void argmax_rows(const float* lg, int n, int row0, int limit, int32_t& key, int32_t& idx) {
    const int32_t* b = (const int32_t*)lg;
    for (int i = 0; i < n; i++) {
        const int row = row0 + i;
        if (row >= limit) break;
        const int32_t k = b[i] < 0 ? (b[i] ^ 0x7FFFFFFF) : b[i];
        if (better(k, row, key, idx)) { key = k; idx = row; }
    }
}

struct best_t {
    int32_t key = INT32_MIN, idx = 0x7FFFFFFF, dkey = INT32_MIN, didx = -1;
};
static inline void merge(best_t& a, const volatile int32_t* s) {
    if (better(s[0], s[1], a.key, a.idx)) { a.key = s[0]; a.idx = s[1]; }
    if (s[3] >= 0 && (a.didx < 0 || better(s[2], s[3], a.dkey, a.didx))) { a.dkey = s[2]; a.didx = s[3]; }
}
static inline void put(volatile int32_t* s, const best_t& a) { s[0] = a.key; s[1] = a.idx; s[2] = a.dkey; s[3] = a.didx; }

static inline volatile int32_t* slot(uint8* ws, int i) { return (volatile int32_t*)(ws + V_SLOT_OFF) + 4 * i; }
static inline float* vvec(uint8* ws) { return (float*)(ws + V_OFF); }

static inline void copy_f32(float* dst, const float* src, int n) {
    for (int i = 0; i < n; i += 8) aie::store_v(dst + i, aie::load_v<8>(src + i));
}

constexpr int VEC = 32;
static inline aie::accum<accfloat, VEC> acc_f32(float c) {
    aie::accum<accfloat, VEC> a;
    a.from_vector(aie::broadcast<float, VEC>(c));
    return a;
}
static inline aie::vector<float, VEC> mul16(const aie::vector<float, VEC>& a, const aie::vector<float, VEC>& b) {
    const aie::accum<accfloat, VEC> r = ::mul_elem_32_accuracy_low(a, b);
    return r.template to_vector<float>();
}
__attribute__((noinline)) static aie::vector<float, VEC> exp2_f32(const aie::accum<accfloat, VEC>& z) {
    const aie::accum<accfloat, VEC> magic = acc_f32(12582912.0f);
    const aie::accum<accfloat, VEC> n = aie::sub(aie::add(z, magic), magic);
    const aie::vector<float, VEC> f = aie::sub(z, n).template to_vector<float>();
    constexpr float C[5] = {0.0013066170504316688f, 0.009828980080783367f, 0.05555452033877373f, 0.24016396701335907f,
                            0.693134605884552f};
    aie::vector<float, VEC> p = aie::broadcast<float, VEC>(C[0]);
    for (int i = 1; i < 5; i++) {
        aie::accum<accfloat, VEC> t;
        t.from_vector(mul16(p, f));
        p = aie::add(t, acc_f32(C[i])).template to_vector<float>();
    }
    aie::accum<accfloat, VEC> t;
    t.from_vector(mul16(p, f));
    p = aie::add(t, acc_f32(1.0f)).template to_vector<float>();
    const aie::vector<int16, VEC> ni = aie::to_fixed<int16>(n.template to_vector<bf16>(), 0);
    const aie::vector<bf16, VEC> s = aie::upshift(aie::add(ni, (int16)127), 7).template cast_to<bf16>();
    aie::accum<accfloat, VEC> sa;
    sa.from_vector(s);
    return aie::mul(p, sa.template to_vector<float>()).template to_vector<float>();
}
__attribute__((noinline)) static aie::vector<float, VEC> sigmoid_f32(aie::vector<float, VEC> x) {
    x = aie::max(aie::min(x, aie::broadcast<float, VEC>(87.0f)), aie::broadcast<float, VEC>(-87.0f));
    const aie::accum<accfloat, VEC> z = aie::mul(x, aie::broadcast<float, VEC>(-1.4426950408889634f));
    aie::accum<accfloat, VEC> den;
    den.from_vector(exp2_f32(z));
    den = aie::add(den, acc_f32(1.0f));
    const aie::vector<float, VEC> d = den.template to_vector<float>();
    const aie::vector<float, VEC> r = aie::inv(d);
    const aie::vector<float, VEC> e = aie::sub(aie::broadcast<float, VEC>(2.0f), aie::mul(d, r).template to_vector<float>());
    return aie::mul(r, e).template to_vector<float>();
}
static inline aie::vector<float, VEC> tanh_f32(aie::vector<float, VEC> x) {
    const aie::vector<float, VEC> s = sigmoid_f32(aie::mul(x, aie::broadcast<float, VEC>(2.0f)).template to_vector<float>());
    return aie::sub(aie::mul(s, aie::broadcast<float, VEC>(2.0f)).template to_vector<float>(), aie::broadcast<float, VEC>(1.0f));
}

static inline void copy_bytes(uint8* dst, const uint8* src, int n) {   // n % 64 == 0
    for (int i = 0; i < n; i += 64) aie::store_v(dst + i, aie::load_v<64>(src + i));
}
static inline void f32_to_bf16(bf16* dst, const float* src, int n) {   // n % 16 == 0
    for (int i = 0; i < n; i += 16) {
        aie::accum<accfloat, 16> a;
        a.from_vector(aie::load_v<16>(src + i));
        aie::store_v(dst + i, a.to_vector<bf16>());
    }
}
static inline void bf16_to_f32(float* dst, const bf16* src, int n) {   // n % 16 == 0
    for (int i = 0; i < n; i += 16) {
        aie::accum<accfloat, 16> a;
        a.from_vector(aie::load_v<16>(src + i));
        aie::store_v(dst + i, a.to_vector<float>());
    }
}
static inline void zero_bytes(uint8* dst, int n) {   // n % 64 == 0
    for (int i = 0; i < n; i += 64) aie::store_v(dst + i, aie::zeros<uint8, 64>());
}

/// one bfp16 value (shared exponent e, int8 mantissa m) -> fp32 bits, integer only: m * 2^(e - 133) is exact in bf16
static inline int32_t bfp_to_f32_bits(int e, int m) {
    if (m == 0) return 0;
    const int32_t sign = m < 0 ? (int32_t)0x80000000 : 0;
    int a = m < 0 ? -m : m;
    int k = 0;
    while ((a >> (k + 1)) != 0) k++;
    const int ex = e - 133 + k + 127;
    if (ex <= 0) return sign;
    const int32_t mant = (int32_t)((a << (23 - k)) & 0x7FFFFF);
    return sign | ((int32_t)ex << 23) | mant;
}
