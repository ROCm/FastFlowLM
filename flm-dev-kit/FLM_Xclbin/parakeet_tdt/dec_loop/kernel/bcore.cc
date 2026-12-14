// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// B core (rows 3 and 5, not the hub), free mode: 32 joint head rows ((7,5) also rows 1024..1031).
// Row 3: the tree's spine (passes every gather west). Its S2MM0 ring holds the resident chunks of (c,2).
// Row 5: its S2MM0 ring holds per lap the embedding table slice [80 c, 80 c + 80) (34 chunks, scanned for the row of
// the token), then the resident chunks of (c,4).
#include "dec_common.h"

AIE_PING_FLAG m_odd = false;
AIE_PING_FLAG fresh = true;

namespace {

struct ctx_t {
    uint8* ws;
    uint8* wsp;
    uint8* r0;
    uint8* r1;
    uint8* m0;
    uint8* m1;
    int col, row, k;
};

inline uint8* m_take(ctx_t& c) {
    acq(D_OWN, M_CONS);
    uint8* p = m_odd ? c.m1 : c.m0;
    m_odd = !m_odd;
    return p;
}
inline void m_done() { rel(D_OWN, M_PROD); }

void relay(ctx_t& c, int n) {
    acq(D_OWN, G_FULL, n);
    const int from = 80 * c.col;
    copy_bytes((uint8*)(vvec(c.wsp) + from), (const uint8*)(vvec(c.ws) + from), 4 * (HD - from));
    rel(D_WEST, G_FULL);
}
inline int kids(const ctx_t& c) { return c.col < 7 ? 3 : 2; }

void skip(ctx_t& c) {
    m_take(c);
    m_done();
}

/// row 5: the table rows of this lap; the row of `token` decoded into (c,4)'s V[80 c ..)
void scan_table(ctx_t& c, int token) {
    const int hit = token >> 5;
    const int row = token & 31;
    bool odd = false;
    for (int j = 0; j < TBL_CH; j++) {
        acq(D_OWN, W_CONS);
        const uint8* p = odd ? c.r1 : c.r0;
        odd = !odd;
        if (j == hit) {
            const uint8* src = p + row * TBL_ROW_B;
            volatile int32_t* dst = (volatile int32_t*)(vvec(c.wsp) + 80 * c.col);
            for (int b = 0; b < 10; b++) {
                const int e = src[9 * b];
                for (int i = 0; i < 8; i++) dst[8 * b + i] = bfp_to_f32_bits(e, (int8_t)src[9 * b + 1 + i]);
            }
            rel(D_SOUTH, G_FULL);
        }
        rel(D_OWN, W_PROD);
    }
    rel(D_OWN, RES_GO);
}

void fresh_drain(ctx_t& c) {
    for (int j = 0; j < TBL_CH; j++) {
        acq(D_OWN, W_CONS);
        rel(D_OWN, W_PROD);
    }
    rel(D_OWN, RES_GO);
}

void predict(ctx_t& c, int token) {
#ifdef DEC_EPRIME
    if (c.row == 3) {
        relay(c, kids(c));
        skip(c);
        relay(c, kids(c));
        skip(c);
        relay(c, kids(c));
    } else {
        skip(c);
        skip(c);
    }
    (void)token;
    return;
#endif
    if (c.row == 3) {
        relay(c, kids(c) - 1);   // embedding: (c,4) and (c+1,3)
        skip(c);                 // EMB
        relay(c, kids(c));       // h0
        skip(c);                 // H0
        relay(c, kids(c));       // h1
        skip(c);                 // H1
        relay(c, kids(c));       // projector output
    } else {
        scan_table(c, token);
        skip(c);
        skip(c);
        skip(c);
    }
}

void joint(ctx_t& c, const uint8* msg) {
    const int flags = ((const volatile int32_t*)msg)[2];
    uint8* xt = c.ws + XT_OFF;
    make_tiles(xt, (const bf16*)(msg + 64));
    m_done();
    const bool extra = c.col == 7 && c.row == 5;
    float* lg = (float*)(c.ws + LG_OFF);
    head_logits(lg, c.ws + HEAD_OFF, (const float*)(c.ws + HEADB_OFF), xt, extra ? 5 : 4);
    best_t b;
    argmax_rows(lg, 32, 32 * c.k, NTOK, b.key, b.idx);
    if (extra) {
        argmax_rows(lg + 32, 1, BLANK, NTOK, b.key, b.idx);
        int32_t dk = INT32_MIN, di = 0x7FFFFFFF;
        argmax_rows(lg + 33, 5, 0, 5, dk, di);
        b.dkey = dk;
        b.didx = di;
    }
    float* pv = vvec(c.wsp);
    if (c.row == 5) {
        if (flags & FL_LOGITS) {
            copy_f32(pv + 32 * c.k, lg, 32);
            if (extra) copy_f32(pv + 1024, lg + 32, 8);
        }
        put(slot(c.wsp, 1), b);
        rel(D_SOUTH, G_FULL);
        return;
    }
    acq(D_OWN, G_FULL, kids(c));
    merge(b, slot(c.ws, 0));
    merge(b, slot(c.ws, 1));
    if (c.col < 7) merge(b, slot(c.ws, 2));
    if (flags & FL_LOGITS) {
        float* v = vvec(c.ws);
        copy_f32(v + 32 * c.k, lg, 32);
        const int from = 128 * c.col;
        copy_bytes((uint8*)(pv + from), (const uint8*)(v + from), 4 * (NLOGIT - from));
    }
    put(slot(c.wsp, 2), b);
    rel(D_WEST, G_FULL);
}

}  // namespace

extern "C" {

void bcore(uint8* ws, uint8* wsp, uint8* r0, uint8* r1, uint8* m0, uint8* m1, int col, int row) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    ctx_t c{ws, wsp, r0, r1, m0, m1, col, row, 4 * col + row - 2};
    acq(D_OWN, HEAD_READY);
    while (true) {
        const uint8* msg = m_take(c);
        const volatile int32_t* h = (const volatile int32_t*)msg;
        const int type = h[0], arg = h[3];
        if (type == MT_Z) {
            joint(c, msg);
            continue;
        }
        m_done();
        if (type == MT_PRED) {
            predict(c, arg);
        } else if (type == MT_START) {
            if (fresh && c.row == 5 && TBL_CH > 0) fresh_drain(c);
            fresh = false;
        } else if (type == MT_SAVE || type == MT_DRAIN) {
            if (c.row == 3) relay(c, kids(c));
        } else if (type == MT_END) {
            break;
        }
    }
}

}  // extern "C"
