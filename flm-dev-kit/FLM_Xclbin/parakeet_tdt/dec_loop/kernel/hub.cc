// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// The hub (0,3), free mode: runs the TDT greedy loop of a launch, sends the broadcasts, takes the gathers, writes the
// output blocks. Also 32 joint head rows (rows 32..63) and the loader of (0,2)'s head and biases.
// Input records (S2MM0): 39 prologue records, a config record, 8 state records if restore, then the frames (free mode)
// or one record per step (forced mode), then padding. Record layout: kernel/dec_common.h.
#include "dec_common.h"

AIE_PING_FLAG r_odd = false;
AIE_PING_FLAG o_odd = false;
AIE_PING_FLAG fresh = true;

namespace {

enum reason_t { R_END = 1, R_CAP = 2, R_WIN = 3, R_LAPS = 4, R_SLOTS = 5 };

struct ctx_t {
    uint8* ws;
    float* dec;
    uint8* r0;
    uint8* r1;
    uint8* o0;
    uint8* o1;
    uint8* q;
    uint8* ws02;
    uint8* ls02;
    volatile int32_t* ctrl_a;
    volatile int32_t* ctrl_b;
#ifdef DEC_V3
    volatile int32_t* ctrl_c;
    volatile int32_t* ctrl_d;
    bool just_pred;
#endif
    int flags;
    int blocks;
    int qn;
    int laps;
    uint32_t tm[8];
};

inline uint32_t now() { return 0; }

inline uint8* r_take(ctx_t& c) {
    acq(D_OWN, W_CONS);
    uint8* p = r_odd ? c.r1 : c.r0;
    r_odd = !r_odd;
    return p;
}
inline void r_done() { rel(D_OWN, W_PROD); }

inline uint8* o_take(ctx_t& c, int type, int step, int arg) {
    acq(D_OWN, O_PROD);
    uint8* p = o_odd ? c.o1 : c.o0;
    o_odd = !o_odd;
    volatile int32_t* h = (volatile int32_t*)p;
    h[0] = type;
    h[1] = step;
    h[2] = c.flags;
    h[3] = arg;
    return p;
}
inline void o_send() { rel(D_OWN, O_CONS); }
inline void bcast(ctx_t& c, int type, int step, int arg) {
    o_take(c, type, step, arg);
    o_send();
}

inline void gather(int n) { acq(D_OWN, G_FULL, n); }

inline volatile int32_t* q_open(ctx_t& c, int kind) {
    acq(D_OWN, Q_PROD);
    volatile int32_t* h = (volatile int32_t*)c.q;
    for (int i = 0; i < 16; i++) h[i] = 0;
    h[0] = kind;
    return h;
}
inline void q_close(ctx_t& c) {
    rel(D_OWN, Q_CONS);
    c.blocks++;
}

void prologue(ctx_t& c) {
    for (int r = 0; r < HP_RECS; r++) {
        const uint8* p = r_take(c) + 64;
        for (int i = 0; i < PAY_B; i += 64) {
            const int o = r * PAY_B + i;
            uint8* dst = nullptr;
            if (o < HP_HEADB) dst = c.ws02 + HEAD_OFF + o;
            else if (o < HP_LB) dst = c.ws02 + HEADB_OFF + (o - HP_HEADB);
            else if (o < HP_PB) dst = c.ls02 + LB_OFF + (o - HP_LB);
            else if (o < HP_OWNHEAD) dst = c.ls02 + PB_OFF + (o - HP_PB);
            else if (o < HP_OWNHEADB) dst = c.ws + HEAD_OFF + (o - HP_OWNHEAD);
            else if (o < HP_BYTES) dst = c.ws + HEADB_OFF + (o - HP_OWNHEADB);
            if (dst) copy_bytes(dst, p + i, 64);
        }
        r_done();
    }
    rel(D_SOUTH, HEAD_READY);
}

/// state records: h0, h1 (bf16), c0 / c1 halves, dec halves (fp32)
void restore(ctx_t& c) {
    for (int r = 0; r < N_STATE_RECS; r++) {
        const uint8* p = r_take(c) + 64;
        if (r < 6) {
            if (r < 2) copy_bytes(c.ws + (r == 0 ? X0_OFF : X1_OFF), p, PAY_B);
            uint8* o = o_take(c, MT_STATE, 0, r);
            copy_bytes(o + 64, p, PAY_B);
            o_send();
        } else {
            copy_bytes((uint8*)(c.dec + 320 * (r - 6)), p, PAY_B);
        }
        r_done();
    }
}

void pred(ctx_t& c, int s, int prev) {
    if (c.flags & FL_CTRL) {
        acq(D_NORTH, CTRL_SENT);
#if defined(DEC_V3)
        // rows 0, a, b, a + b, 2 b, a + 2 b: the last one is the token's (a <= 2732, a * E_ROW_W < 2^20)
        const uint32_t idx = (uint32_t)prev + 3, b = idx / 3, a = idx - 2 * b;
        const int32_t w4 = (int32_t)(0xC0000000u | (2u << 20) | (a * E_ROW_W - 1));
        const int32_t w5 = (int32_t)((2u << 24) | (b * E_ROW_W - 1));
        c.ctrl_a[1] = w4;
        c.ctrl_a[2] = w5;
        c.ctrl_b[1] = w4;
        c.ctrl_b[2] = w5;
        c.ctrl_c[1] = 8;
        c.ctrl_d[1] = 9;
        c.just_pred = true;
#elif defined(DEC_EPRIME)
        const uint32_t idx = (uint32_t)prev + 2, a = (idx + 1) >> 1, b = idx - a;
        const int32_t w4 = (int32_t)(0xC0000000u | (2u << 20) | (a * E_ROW_W - 1));
        const int32_t w5 = (int32_t)((2u << 24) | (b * E_ROW_W - 1));
        c.ctrl_a[1] = w4;
        c.ctrl_a[2] = w5;
        c.ctrl_b[1] = w4;
        c.ctrl_b[2] = w5;
#endif
        rel(D_NORTH, CTRL_GO);
    }
    float* v = vvec(c.ws);
    const uint32_t t0 = now();
    bcast(c, MT_PRED, s, prev);
#ifdef DEC_EPRIME
    const uint32_t t1 = now();
    uint8* o;
#else
    gather(2);
    const uint32_t t1 = now();
    uint8* o = o_take(c, MT_EMB, s, prev);
    f32_to_bf16((bf16*)(o + 64), v, HD);
    o_send();
#endif
    gather(3);
    const uint32_t t2 = now();
    o = o_take(c, MT_H0, s, 0);
    f32_to_bf16((bf16*)(o + 64), v, HD);
    copy_bytes(c.ws + X0_OFF, o + 64, PAY_B);
    o_send();
    gather(3);
    const uint32_t t3 = now();
    o = o_take(c, MT_H1, s, 0);
    f32_to_bf16((bf16*)(o + 64), v, HD);
    copy_bytes(c.ws + X1_OFF, o + 64, PAY_B);
    o_send();
    gather(3);
    copy_f32(c.dec, v, HD);
    const uint32_t t4 = now();
    c.tm[0] += t1 - t0;
    c.tm[1] += t2 - t1;
    c.tm[2] += t3 - t2;
    c.tm[3] += t4 - t3;
    c.laps++;
}

/// one joint step on the enc row (bf16); returns the merged best (token, duration index)
best_t joint(ctx_t& c, int s, const uint8* enc_row) {
    const uint32_t t0 = now();
#ifdef DEC_V3
    // the streamed head rows: chained after the lap if this step ran the predictor, else shim BDs 10/11 now (packets
    // A/B write BDs 8/9 again with the same dims: idle, the last gather is done)
    if ((c.flags & FL_CTRL) && !c.just_pred) {
        acq(D_NORTH, CTRL_SENT);
        c.ctrl_c[1] = 10;
        c.ctrl_d[1] = 11;
        rel(D_NORTH, CTRL_GO);
    }
    c.just_pred = false;
#endif
    uint8* o = o_take(c, MT_Z, s, 0);
    const bf16* enc = (const bf16*)enc_row;
    bf16* z = (bf16*)(o + 64);
    for (int i = 0; i < HD; i += 16) {
        aie::accum<accfloat, 16> a;
        a.from_vector(aie::load_v<16>(enc + i));
        a = aie::add(a, aie::load_v<16>(c.dec + i));
        aie::accum<accfloat, 16> r;
        r.from_vector(aie::max(a.template to_vector<float>(), aie::zeros<float, 16>()));
        aie::store_v(z + i, r.template to_vector<bf16>());
    }
    uint8* xt = c.ws + XT_OFF;
    make_tiles(xt, z);
    o_send();
    float* lg = (float*)(c.ws + LG_OFF);
    head_logits(lg, c.ws + HEAD_OFF, (const float*)(c.ws + HEADB_OFF), xt, 4);
    best_t b;
    argmax_rows(lg, 32, 32, NTOK, b.key, b.idx);
    gather(3);
    merge(b, slot(c.ws, 0));
    merge(b, slot(c.ws, 1));
    merge(b, slot(c.ws, 2));
    c.tm[4] += now() - t0;
    return b;
}

inline void fill_entry(volatile int32_t* e, int s, const best_t& b, int t, int prev, int did_pred) {
    e[0] = s;
    e[1] = b.idx;
    e[2] = b.didx;
    e[3] = b.key;
    e[4] = t;
    e[5] = prev;
    e[6] = did_pred;
    e[7] = b.dkey;
}

void entry(ctx_t& c, int s, const best_t& b, int t, int prev, int did_pred) {
    if (c.qn == 0) q_open(c, OB_STEPS);
    volatile int32_t* h = (volatile int32_t*)c.q;
    fill_entry((volatile int32_t*)(c.q + 64 + 32 * c.qn), s, b, t, prev, did_pred);
    c.qn++;
    h[1] = c.qn;
    if (c.qn == STEPS_PER_BLOCK) {
        q_close(c);
        c.qn = 0;
    }
}
void entries_flush(ctx_t& c) {
    if (c.qn > 0) q_close(c);
    c.qn = 0;
}

void logits_block(ctx_t& c, int s, const best_t& b, int t, int prev, int did_pred) {
    volatile int32_t* h = q_open(c, OB_LOGITS);
    fill_entry(h + 1, s, b, t, prev, did_pred);
    float* v = vvec(c.ws);
    copy_f32(v + 32, (const float*)(c.ws + LG_OFF), 32);
    copy_bytes(c.q + 64, (const uint8*)v, 4 * NLOGIT);
    q_close(c);
}

void state_block(ctx_t& c, int part, const uint8* src, int bytes) {
    volatile int32_t* h = q_open(c, OB_STATE);
    h[1] = part;
    h[2] = bytes;
    copy_bytes(c.q + 64, src, bytes);
    q_close(c);
}

void save(ctx_t& c, int s) {
    state_block(c, 0, c.ws + X0_OFF, PAY_B);
    state_block(c, 1, c.ws + X1_OFF, PAY_B);
    for (int k = 0; k < 2; k++) {
        bcast(c, MT_SAVE, s, k);
        gather(3);
        state_block(c, 2 + k, (const uint8*)vvec(c.ws), 4 * HD);
    }
    state_block(c, 4, (const uint8*)c.dec, 4 * HD);
}

inline int duration_of(const best_t& b) {
    const int d = b.didx < 0 ? 0 : b.didx;
    return (b.idx == BLANK && d == 0) ? 1 : d;
}

}  // namespace

extern "C" {

#if defined(DEC_V3)
void hub(uint8* ws, uint8* dec, uint8* r0, uint8* r1, uint8* o0, uint8* o1, uint8* q, uint8* ws02, uint8* ls02,
         int32_t* ctrl_a, int32_t* ctrl_b, int32_t* ctrl_c, int32_t* ctrl_d, int col, int row) {
#elif defined(DEC_EPRIME)
void hub(uint8* ws, uint8* dec, uint8* r0, uint8* r1, uint8* o0, uint8* o1, uint8* q, uint8* ws02, uint8* ls02,
         int32_t* ctrl_a, int32_t* ctrl_b, int col, int row) {
#else
void hub(uint8* ws, uint8* dec, uint8* r0, uint8* r1, uint8* o0, uint8* o1, uint8* q, uint8* ws02, uint8* ls02, int col,
         int row) {
    int32_t* ctrl_a = nullptr;
    int32_t* ctrl_b = nullptr;
#endif
    aie::set_rounding(aie::rounding_mode::conv_even);
#ifdef DEC_V3
    ctx_t c{ws, (float*)dec, r0, r1, o0, o1, q, ws02, ls02, ctrl_a, ctrl_b, ctrl_c, ctrl_d, false, 0, 0, 0, 0, {0, 0, 0, 0, 0, 0, 0, 0}};
#else
    ctx_t c{ws, (float*)dec, r0, r1, o0, o1, q, ws02, ls02, ctrl_a, ctrl_b, 0, 0, 0, 0, {0, 0, 0, 0, 0, 0, 0, 0}};
#endif
    const uint32_t t_begin = now();
    prologue(c);

    const uint8* cr = r_take(c);
    int cfg[16];
    for (int i = 0; i < 16; i++) cfg[i] = ((const volatile int32_t*)cr)[i];
    r_done();
    const int mode = cfg[1], K = cfg[3], F = cfg[4], t0 = cfg[5], n_win = cfg[6], n_pad = cfg[11];
    const int cap_launch = cfg[12], cap_total = cfg[13], out_blocks = cfg[14];
    int prev = cfg[7], s = cfg[8], need_pred = cfg[9];
    const bool restoring = cfg[10] != 0;
    c.flags = cfg[2];
    const bool by_ctrl = (c.flags & FL_CTRL) != 0;

    const bool was_fresh = fresh;
    if (was_fresh) acq(D_OWN, RTP_SYNC);
    fresh = false;
    if (!restoring) {
        zero_bytes(ws + X0_OFF, 2 * PAY_B);
        zero_bytes(dec, 4 * HD);
    }
    c.tm[5] = now() - t_begin;
    bcast(c, MT_START, s, restoring ? 0 : 1);
    const uint32_t t_loop = now();
    if (restoring) restore(c);

    int reason = R_END, t = t0, steps = 0, taken = 0;
    const int total_recs = n_win + n_pad;
    if (mode == 0) {
        for (; taken < n_win; taken++) {
            const uint8* rec = r_take(c);
            const volatile int32_t* rh = (const volatile int32_t*)rec;
            const int st = rh[1], do_pred = rh[2], tt = rh[3], pv = rh[4];
            if (do_pred) pred(c, st, pv);
            const best_t b = joint(c, st, rec + 64);
            if (c.flags & FL_LOGITS) logits_block(c, st, b, tt, pv, do_pred);
            else entry(c, st, b, tt, pv, do_pred);
            r_done();
            steps++;
        }
        s += steps;
    } else {
        const int win_end = t0 + n_win;
        const uint8* cur = nullptr;
        int cur_t = t0 - 1;
        while (true) {
            if (t >= F) { reason = R_END; break; }
            if (s >= cap_total) { reason = R_CAP; break; }
            if (t >= win_end) { reason = R_WIN; break; }
            if (steps >= cap_launch) { reason = R_SLOTS; break; }
            int did_pred = 0;
            if (need_pred) {
                if (!by_ctrl && c.laps >= K) { reason = R_LAPS; break; }
                pred(c, s, prev);
                need_pred = 0;
                did_pred = 1;
            }
            while (cur_t < t) {
                if (cur) r_done();
                cur = r_take(c);
                taken++;
                cur_t++;
            }
            const best_t b = joint(c, s, cur + 64);
            entry(c, s, b, t, prev, did_pred);
            s++;
            steps++;
            if (b.idx != BLANK) {
                prev = b.idx;
                need_pred = 1;
            }
            t += duration_of(b);
        }
        if (cur) r_done();
    }
    for (; taken < total_recs; taken++) {
        r_take(c);
        r_done();
    }
    c.tm[6] = now() - t_loop;
    entries_flush(c);
    if (!by_ctrl && c.laps < K) {
        bcast(c, MT_DRAIN, s, K - c.laps);
        gather(3);
    }
    if (mode != 0 && reason != R_END && reason != R_CAP) save(c, s);
    volatile int32_t* h = q_open(c, OB_END);
    h[1] = reason;
    h[2] = s;
    h[3] = t;
    h[4] = prev;
    h[5] = need_pred;
    h[6] = c.laps;
    h[7] = steps;
    h[8] = c.blocks + 1;
    for (int i = 0; i < 7; i++) h[9 + i] = c.tm[i];
    q_close(c);
    if (!was_fresh) acq(D_OWN, RTP_SYNC);
    while (c.blocks < out_blocks) {
        volatile int32_t* p = q_open(c, OB_PAD);
        p[1] = c.blocks;
        q_close(c);
    }
    bcast(c, MT_END, s, 0);
}

}  // extern "C"
