// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// L core (rows 2 and 4), free mode: 40 LSTM units of both layers, 40 projector rows, 32 joint head rows.
// A lap (one predictor step) is 170 chunks; the resident ones (is_res) come from the north B core's ring, the others
// from this core's own ring. (0,2) gets both parts from L2 (own ring and the hub's S2MM1 ring) and has no prologue
// stream (the hub writes its head and biases).
// v3: a joint step of a shim-fed core also takes its streamed head rows (head_stream) from its own ring.
#include "dec_common.h"

AIE_PING_FLAG w_odd = false;
AIE_PING_FLAG m_odd = false;
AIE_PING_FLAG fresh = true;

namespace {

struct ctx_t {
    uint8* ws;
    uint8* wsp;
    uint8* wsb;
    uint8* ls;
    uint8* w0;
    uint8* w1;
    uint8* n0;
    uint8* n1;
    uint8* m0;
    uint8* m1;
    dir_t pdir;
    int pslot;
    int col, l, k;
    bool row4;
    bool own_l2;
    bool extra_child;
    int n_prod, n_cons;
    int lap_i;
    bool n_odd;
};

inline uint8* w_take(ctx_t& c) {
    acq(D_OWN, W_CONS);
    uint8* p = w_odd ? c.w1 : c.w0;
    w_odd = !w_odd;
    return p;
}
inline void w_done() { rel(D_OWN, W_PROD); }

inline uint8* n_take(ctx_t& c) {
    acq(D_NORTH, c.n_cons);
    uint8* p = c.n_odd ? c.n1 : c.n0;
    c.n_odd = !c.n_odd;
    return p;
}
inline void n_done(ctx_t& c) { rel(D_NORTH, c.n_prod); }

inline uint8* m_take(ctx_t& c) {
    acq(D_OWN, M_CONS);
    uint8* p = m_odd ? c.m1 : c.m0;
    m_odd = !m_odd;
    return p;
}
inline void m_done() { rel(D_OWN, M_PROD); }

/// (c,4): the embedding slice from (c,5) goes on to (c,3); then the north ring is ours for this lap
void relay_emb(ctx_t& c) {
    acq(D_OWN, G_FULL);
    const int from = 80 * c.col;
    copy_f32(vvec(c.wsp) + from, vvec(c.ws) + from, 80);
    rel(c.pdir, G_FULL);
    acq(D_NORTH, RES_GO);
}

/// the next chunk of the lap; *north tells which ring to free
__attribute__((noinline)) const uint8* lap_take(ctx_t& c, bool* north) {
    const int i = c.lap_i++;
#ifndef DEC_EPRIME
    if (c.row4 && i == FIRST_RES) relay_emb(c);
#endif
    *north = is_res(i);
    return *north ? n_take(c) : w_take(c);
}
inline void lap_done(ctx_t& c, bool north) {
    if (north) n_done(c);
    else w_done();
}
void lap_begin(ctx_t& c) {
    c.lap_i = 0;
    c.n_odd = false;
}

void prologue(ctx_t& c) {
    for (int ch = 0; ch < PRO_CH; ch++) {
        const uint8* p = w_take(c);
        for (int i = 0; i < WCHUNK_B; i += 64) {
            const int o = ch * WCHUNK_B + i;
            uint8* dst = nullptr;
            if (o < PRO_HEADB) dst = c.ws + HEAD_OFF + o;
            else if (o < PRO_LB) dst = c.ws + HEADB_OFF + (o - PRO_HEADB);
            else if (o < PRO_PB) dst = c.ls + LB_OFF + (o - PRO_LB);
            else if (o < PRO_BHEAD) dst = c.ls + PB_OFF + (o - PRO_PB);
            else if (o < PRO_BHEADB) dst = c.wsb + HEAD_OFF + (o - PRO_BHEAD);
            else if (o < PRO_BYTES) dst = c.wsb + HEADB_OFF + (o - PRO_BHEADB);
#ifdef DEC_V3
            else if (o < PRO_SB_END) dst = c.ls + SB_OFF + (o - PRO_SB);
#endif
            if (dst) copy_bytes(dst, p + i, 64);
        }
        w_done();
    }
    rel(D_NORTH, HEAD_READY);
}

/// after a context load the L2 streams start before L2 is loaded: throw one lap of them away
void fresh_drain(ctx_t& c) {
    if (c.own_l2)
        for (int i = 0; i < DCH; i++) {
            w_take(c);
            w_done();
        }
#ifndef DEC_EPRIME
    if (c.row4) acq(D_NORTH, RES_GO);
#endif
    c.n_odd = false;
    for (int i = 0; i < RES; i++) {
        n_take(c);
        n_done(c);
    }
}

__attribute__((noinline)) void gates_pass(ctx_t& c, float* g, const float* init, const uint8* xt) {
    for (int t = 0; t < 20; t++) {
        const int at = (t / 5) * GPAD + 8 * (t % 5);
        MMUL acc = acc_init(init + at);
        bool na, nb;
        const uint8* a = lap_take(c, &na);
        mv_part(acc, a, xt, 0, HALF_KT);
        lap_done(c, na);
        const uint8* b = lap_take(c, &nb);
        mv_part(acc, b, xt, HALF_KT, HALF_KT);
        lap_done(c, nb);
        aie::store_v(g + at, acc_row0(acc));
    }
}

void cell(const float* g, float* cs, float* h) {
    for (int v = 0; v < GPAD; v += VEC) {
        const aie::vector<float, VEC> i = sigmoid_f32(aie::load_v<VEC>(g + v));
        const aie::vector<float, VEC> f = sigmoid_f32(aie::load_v<VEC>(g + GPAD + v));
        const aie::vector<float, VEC> gg = tanh_f32(aie::load_v<VEC>(g + 2 * GPAD + v));
        const aie::vector<float, VEC> o = sigmoid_f32(aie::load_v<VEC>(g + 3 * GPAD + v));
        aie::accum<accfloat, VEC> cn = aie::mul(f, aie::load_v<VEC>(cs + v));
        cn = aie::mac(cn, i, gg);
        const aie::vector<float, VEC> cv = cn.template to_vector<float>();
        aie::store_v(cs + v, cv);
        aie::store_v(h + v, aie::mul(o, tanh_f32(cv)).template to_vector<float>());
    }
}

#ifdef DEC_EPRIME
/// g0 = layer-0 bias + E'[token] (this core's 4 x 40 gate values); (0,4) also passes (0,2)'s slice through the hub
void e_init(ctx_t& c, float* g0, const float* lb) {
    const float* e;
    uint8* p0 = nullptr;
    uint8* p1 = nullptr;
    if (c.own_l2) {
        acq(D_NORTH, RES_GO);
        e = (const float*)(c.wsp + XI_OFF);
    } else {
#ifdef DEC_V3
        // the column's table row: [(c,2) 160][(c,4) 160] ((0,4) first at c = 0); only the last chunk is needed
        for (int i = 0; i < E_CH - 1; i++) {
            w_take(c);
            w_done();
        }
        p1 = w_take(c);
        e = (const float*)(p1 + E_OWN + (c.row4 && c.col > 0 ? 640 : 0));
#else
        p0 = w_take(c);
        p1 = w_take(c);
        e = (const float*)(p1 + E_OWN);
#endif
        if (c.col == 0) {
            copy_f32((float*)(c.wsp + XI_OFF), (const float*)(p1 + E_02), 4 * UNITS);
            rel(D_SOUTH, RES_GO);
        }
    }
    for (int g = 0; g < 4; g++)
        for (int u = 0; u < UNITS; u += 8)
            aie::store_v(g0 + g * GPAD + u, aie::add(aie::load_v<8>(lb + g * GPAD + u), aie::load_v<8>(e + g * UNITS + u)));
#ifdef DEC_V3
    if (p1) w_done();
    (void)p0;
#else
    if (p0) {
        w_done();
        w_done();
    }
#endif
}
#endif

#ifdef DEC_V3
/// the streamed head rows of this core (own ring, shim BD 10/11, 2 chunks a rowtile) into the best
__attribute__((noinline)) void head_stream(ctx_t& c, const uint8* xt, best_t& b) {
    const float* sb = (const float*)(c.ls + SB_OFF);
    float* lg = (float*)(c.ws + LG_OFF) + 32;
    const int row0 = SH_BASE + SH_ROWS * (c.l - 1);
    for (int t = 0; t < SH_TILES; t++) {
        MMUL acc = acc_init(sb + 8 * t);
        mv_part(acc, w_take(c), xt, 0, HALF_KT);
        w_done();
        mv_part(acc, w_take(c), xt, HALF_KT, HALF_KT);
        w_done();
        aie::store_v(lg, acc_row0(acc));
        argmax_rows(lg, 8, row0 + 8 * t, BLANK, b.key, b.idx);
    }
}
#endif

void gather_up(ctx_t& c, const float* hs) {
    copy_f32(vvec(c.wsp) + UNITS * c.l, hs, UNITS);
    rel(c.pdir, G_FULL);
}

void predict(ctx_t& c) {
    uint8* xt = c.ws + XT_OFF;
    bf16* x0 = (bf16*)(c.ws + X0_OFF);
    bf16* x1 = (bf16*)(c.ws + X1_OFF);
    float* lb = (float*)(c.ls + LB_OFF);
    float* g0 = (float*)(c.ls + G0_OFF);
    float* g1 = (float*)(c.ls + G1_OFF);
    float* hs = (float*)(c.ls + HS_OFF);
    lap_begin(c);
#ifdef DEC_EPRIME
    e_init(c, g0, lb);
    make_tiles(xt, x0);
    gates_pass(c, g0, g0, xt);
    make_tiles(xt, x1);
    gates_pass(c, g1, lb + 4 * GPAD, xt);
    const uint8* m;
#else
    make_tiles(xt, x0);
    gates_pass(c, g0, lb, xt);
    make_tiles(xt, x1);
    gates_pass(c, g1, lb + 4 * GPAD, xt);
    const uint8* m = m_take(c);   // EMB
    make_tiles(xt, (const bf16*)(m + 64));
    m_done();
    gates_pass(c, g0, g0, xt);
#endif
    cell(g0, (float*)(c.ls + C0_OFF), hs);
    gather_up(c, hs);

    m = m_take(c);                // H0
    copy_bytes((uint8*)x0, m + 64, PAY_B);
    m_done();
    make_tiles(xt, x0);
    gates_pass(c, g1, g1, xt);
    cell(g1, (float*)(c.ls + C1_OFF), hs);
    gather_up(c, hs);

    m = m_take(c);                // H1
    copy_bytes((uint8*)x1, m + 64, PAY_B);
    m_done();
    make_tiles(xt, x1);
    const float* pb = (const float*)(c.ls + PB_OFF);
    for (int t = 0; t < 5; t++) {
        MMUL acc = acc_init(pb + 8 * t);
        bool na, nb;
        const uint8* a = lap_take(c, &na);
        mv_part(acc, a, xt, 0, HALF_KT);
        lap_done(c, na);
        const uint8* b = lap_take(c, &nb);
        mv_part(acc, b, xt, HALF_KT, HALF_KT);
        lap_done(c, nb);
        aie::store_v(hs + 8 * t, acc_row0(acc));
    }
    gather_up(c, hs);
}

void joint(ctx_t& c, const uint8* msg) {
    const int flags = ((const volatile int32_t*)msg)[2];
    uint8* xt = c.ws + XT_OFF;
    make_tiles(xt, (const bf16*)(msg + 64));
    m_done();
    float* lg = (float*)(c.ws + LG_OFF);
    head_logits(lg, c.ws + HEAD_OFF, (const float*)(c.ws + HEADB_OFF), xt, 4);
    best_t b;
    argmax_rows(lg, 32, 32 * c.k, NTOK, b.key, b.idx);
#ifdef DEC_V3
    if (!c.own_l2) head_stream(c, xt, b);
#endif
    float* pv = vvec(c.wsp);
    if (c.row4) {
        acq(D_OWN, G_FULL);
        merge(b, slot(c.ws, 1));
        if (flags & FL_LOGITS) {
            copy_f32(pv + 32 * (c.k + 1), vvec(c.ws) + 32 * (c.k + 1), 32);
            if (c.extra_child) copy_f32(pv + 1024, vvec(c.ws) + 1024, 8);
        }
    }
    if (flags & FL_LOGITS) copy_f32(pv + 32 * c.k, lg, 32);
    put(slot(c.wsp, c.pslot), b);
    rel(c.pdir, G_FULL);
}

void zero_state(ctx_t& c) {
    zero_bytes(c.ws + X0_OFF, 2 * PAY_B);
    zero_bytes(c.ls + C0_OFF, 2 * GPAD * 4);
}

/// STATE message arg: 0 h0, 1 h1 (bf16 x 640), 2 / 3 c0 units [0, 320) / [320, 640), 4 / 5 the same for c1
void restore(ctx_t& c, const uint8* msg, int arg) {
    if (arg < 2) {
        copy_bytes(c.ws + (arg == 0 ? X0_OFF : X1_OFF), msg + 64, PAY_B);
        return;
    }
    const int half = (arg - 2) & 1;
    const int u0 = UNITS * c.l - 320 * half;
    if (u0 < 0 || u0 >= 320) return;
    float* cs = (float*)(c.ls + (arg < 4 ? C0_OFF : C1_OFF));
    copy_f32(cs, (const float*)(msg + 64) + u0, UNITS);
}

void drain(ctx_t& c, int n) {
    if (!c.own_l2)
        for (int i = 0; i < n * (DCH + E_CH); i++) {
            w_take(c);
            w_done();
        }
    rel(c.pdir, G_FULL);
}

}  // namespace

extern "C" {

void lcore(uint8* ws, uint8* wsp, uint8* wsb, uint8* ls, uint8* w0, uint8* w1, uint8* n0, uint8* n1, uint8* m0, uint8* m1,
           int col, int row) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    const bool row4 = row == 4;
    const bool own_l2 = !row4 && col == 0;
    ctx_t c{ws, wsp, wsb, ls, w0, w1, n0, n1, m0, m1, row4 ? D_SOUTH : D_NORTH, row4 ? 1 : 0, col,
            2 * col + (row4 ? 1 : 0), 4 * col + row - 2, row4, own_l2, row4 && col == 7,
            own_l2 ? M_PROD : W_PROD, own_l2 ? M_CONS : W_CONS, 0, false};
    if (!own_l2) prologue(c);
    else acq(D_OWN, HEAD_READY);
    while (true) {
        const uint8* msg = m_take(c);
        const volatile int32_t* h = (const volatile int32_t*)msg;
        const int type = h[0], arg = h[3];
        if (type == MT_PRED) {
            m_done();
            predict(c);
        } else if (type == MT_Z) {
            joint(c, msg);
        } else if (type == MT_STATE) {
            restore(c, msg, arg);
            m_done();
        } else if (type == MT_SAVE) {
            m_done();
            gather_up(c, (const float*)(ls + (arg == 0 ? C0_OFF : C1_OFF)));
        } else if (type == MT_START) {
            m_done();
            if (fresh) {
                fresh_drain(c);
                fresh = false;
            }
            if (arg & 1) zero_state(c);
        } else if (type == MT_DRAIN) {
            m_done();
            drain(c, arg);
        } else {
            m_done();
            if (type == MT_END) break;
        }
    }
}

}  // extern "C"
