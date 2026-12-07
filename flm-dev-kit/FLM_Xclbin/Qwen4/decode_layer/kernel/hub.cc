// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// Hub core of the Qwen4-35B-A3B decode overlay: drives the 16 weight streams itself. Per call it waits for the
// host's start lock, reads the weight buffer's address from shim 0 BD BASE_BD (once), then points BD SHIM_BD + ch
// of every shim at the stream it chooses and pushes it.
//
// Probe call (args): [0] bytes per channel task, [1] channel stride in bytes, [2] extra offset in bytes, [3] debug: 1 push only, 2 read + push, [4] trace on, [5] channels, [6] rounds (timing), [7] absolute base in [8] lo, [9] hi.
// MoE call (args[15] = 1): reads the layer's gate_up and down experts' device addresses from shim 0 BDs GU_BD and
// DN_BD (the sequence's placeholders on its run arguments 2 and 3: no address API needed, so XRT and HRX alike).
// Waits for the router logits from core (0, 4) (tk), routes (softmax top 8, renormalized), gives the
// ids and weights back, then points shim BDs GU_BD + ch / DN_BD + ch of column e at expert e's half ch (its 8
// gate_up groups, then its 16 down groups, see OP_EXPERT) and pushes them; the header unit before them is the
// sequence's.

#include "hub_ctrl.hpp"
#include "router_math.hpp"

static constexpr int START = 10, TR_PROD = 11, TR_CONS = 12, TK_PROD = 13, TK_CONS = 14, TK_DONE = 15;
static constexpr uint32_t GU_BD = 12, DN_BD = 14;
static constexpr int NE = 256;   // experts
static constexpr uint32_t UNIT = 4736, GU_HALF = 8 * 8 * 2 * UNIT, DN_HALF = 16 * 2 * 2 * UNIT;   // bytes
static constexpr uint32_t SHIM_BD = 4, BASE_BD = 15;   // BASE_BD of shim 0: the host points it at the buffer (never started)
// control packet ids to shim j and of the read responses: must match CTRL_IDS / RESP_ID in iron/decode_aie.py
static constexpr uint32_t CTRL_ID[8] = {16, 17, 0, 8, 12, 14, 6, 7}, RESP_ID = 28;

// debug progress words on MM2S 0 (args[4] != 0, the 8-channel debug build only)
static void trace(volatile uint32_t* tr, const int32_t* args, uint32_t v) {
    if (!args[4]) return;
    _lock_acquire(TR_PROD);
    tr[0] = v;
    _lock_release(TR_CONS);
}

static volatile uint32_t* g_tr;
static void tp(uint32_t v) { _lock_acquire(TR_PROD); g_tr[0] = v; _lock_release(TR_CONS); }

// the router logits from core (0, 4)'s OP_TOPK in tk: route (softmax top 8, renormalized) into idx, give the ids
// and weights back
static void route(float* tk, int32_t* idx) {
    _lock_acquire(TK_CONS);
    __builtin_aie2p_sched_barrier();
    alignas(aie::vector_decl_align) float w[8];
    router_math::route_softmax_topk<NE, 8>(w, idx, tk);
    for (int k = 0; k < 8; k++) { ((int32_t*)tk)[NE + k] = idx[k]; tk[NE + 8 + k] = w[k]; }
    __builtin_aie2p_sched_barrier();
    _lock_release(TK_DONE);
}

static void moe(uint32_t* out, uint32_t* in, float* tk) {
    // the experts' addresses: the sequence points shim 0 BD GU_BD at the gate_up experts, DN_BD at the down ones
    // (read while the router runs, before the BDs are reprogrammed below)
    const uint32_t gu_lo = hub_ctrl::shim_read(out, in, CTRL_ID[0], RESP_ID, hub_ctrl::bd_addr(GU_BD) + 4);
    const uint32_t gu_hi = hub_ctrl::shim_read(out, in, CTRL_ID[0], RESP_ID, hub_ctrl::bd_addr(GU_BD) + 8);
    const uint32_t dn_lo = hub_ctrl::shim_read(out, in, CTRL_ID[0], RESP_ID, hub_ctrl::bd_addr(DN_BD) + 4);
    const uint32_t dn_hi = hub_ctrl::shim_read(out, in, CTRL_ID[0], RESP_ID, hub_ctrl::bd_addr(DN_BD) + 8);
    alignas(aie::vector_decl_align) int32_t idx[NE];   // partial_select_largest writes all NE
    route(tk, idx);
    for (uint32_t c = 0; c < 16; c++) {
        const uint32_t e = c & 7, ch = c >> 3;
        hub_ctrl::shim_bd(out, CTRL_ID[e], GU_BD + ch, gu_lo, gu_hi, (uint32_t)idx[e] * (2 * GU_HALF) + ch * GU_HALF, GU_HALF / 4);
        hub_ctrl::shim_push(out, CTRL_ID[e], ch, GU_BD + ch);
    }
    for (uint32_t c = 0; c < 16; c++) {
        const uint32_t e = c & 7, ch = c >> 3;
        hub_ctrl::shim_bd(out, CTRL_ID[e], DN_BD + ch, dn_lo, dn_hi, (uint32_t)idx[e] * (2 * DN_HALF) + ch * DN_HALF, DN_HALF / 4);
        hub_ctrl::shim_push(out, CTRL_ID[e], ch, DN_BD + ch);
    }
}

// Command poll (args[15] = 2, a probe of a resident run): up to args[6] times, push shim 0's S2MM 1 BD CMD_ECHO_BD
// and MM2S 1 BD CMD_POLL_BD (both the sequence's, not started): core (0, 4) reads the command descriptor (an OP_TOPK
// header, then 2 units; the host's word at the first's byte 0) into tk; echo it and the poll count back through the
// core's y. The word CMD_END (or the count) ends the loop: push MM2S 0 BD CMD_END_BD (a sink header to core (0, 3)),
// whose y the sequence waits for.
// args[8] = 1: the end's y BD CMD_TOK_BD is not started by the sequence; the hub pushes it with the token.
static constexpr uint32_t CMD_END_BD = 4, CMD_POLL_BD = 5, CMD_ECHO_BD = 6, CMD_TOK_BD = 2, CMD_END = 0xFFFFFFFFu;
static void cmd_poll(uint32_t* out, const int32_t* args, float* tk) {
    const uint32_t R = (uint32_t)args[6], extra = (uint32_t)args[7];
    for (uint32_t r = 0; r < R; r++) {
        // timing: args[7] BD writes per poll to shim j's unused BD 7 (the cost of the hub's control packets)
        for (uint32_t j = 0; j < extra; j++) hub_ctrl::shim_bd(out, CTRL_ID[j & 7], 7, 0, 0, 0, 1);
        hub_ctrl::shim_push_s2mm(out, CTRL_ID[0], 1, CMD_ECHO_BD);
        hub_ctrl::shim_push(out, CTRL_ID[0], 1, CMD_POLL_BD);
        _lock_acquire(TK_CONS);
        __builtin_aie2p_sched_barrier();
        const uint32_t s = ((volatile uint32_t*)tk)[0];
        ((volatile uint32_t*)tk)[NE] = s;
        ((volatile uint32_t*)tk)[NE + 1] = r;
        __builtin_aie2p_sched_barrier();
        _lock_release(TK_DONE);
        if (s == CMD_END) break;
    }
    if (args[8]) hub_ctrl::shim_push_s2mm_token(out, CTRL_ID[0], 0, CMD_TOK_BD);   // the sequence only wrote it
    hub_ctrl::shim_push(out, CTRL_ID[0], 0, CMD_END_BD);
}

// Address capture (args[15] = 3): the sequence points shim 0 BDs 12-15 at its run arguments 0-3 (not started); give
// their address words (lo, hi each) to core (0, 4)'s OP_TOPK, whose y unit carries them to DDR.
static void capture(uint32_t* out, uint32_t* in, float* tk) {
    uint32_t a[8];
    for (uint32_t k = 0; k < 8; k++) a[k] = hub_ctrl::shim_read(out, in, CTRL_ID[0], RESP_ID, hub_ctrl::bd_addr(12 + k / 2) + 4 + 4 * (k & 1));
    _lock_acquire(TK_CONS);
    __builtin_aie2p_sched_barrier();
    for (int k = 0; k < 8; k++) ((uint32_t*)tk)[NE + k] = a[k];
    __builtin_aie2p_sched_barrier();
    _lock_release(TK_DONE);
}

// Persistent decode (args[15] = 4): the token's products as phases the host commands through a block in DDR. The hub
// pushes shim 0's MM2S 1 BD P_POLL_BD (the block's unit, an OP_TOPK poll header) and core (0, 4) copies it into tk:
//   [4] sequence number, [5] entries n, [6] kind, [8 ..] n entries of 4 words, [1151] the sequence number again
// A block whose two sequence numbers agree and differ from the last one's is a phase: its entries are copied, tk is
// given back, then each entry {ctl, words, addr lo, addr hi} points BD ctl[8:5] of column ctl[2:0] at the address (48
// bits; E_EXPERT: plus the column's routed expert times 8 words) and pushes it on channel ctl[3] (E_S2MM: the S2MM
// queue, E_TOKEN: with the token that ends the sequence's wait; E_PACK / E_LIN: set the BD's dimensions to packed
// Q8_0 half blocks / back to linear, the host tracks which). E_ROUTE: wait for the OP_TOPK the earlier entries
// started and route. kind K_END: the run ends after the entries (one carries the token); K_END_SINK: it ends now.
// args[6] polls without a phase end it too (the host is gone): the sequence's sink header (shim 0 MM2S 0 BD
// P_SINK_BD) makes core (0, 3) write a y unit, which BD P_TOK_BD receives with the token.
// The host keeps every channel's MM2S queue at most 4 deep: it waits for a phase's y units before the next.
static constexpr uint32_t P_POLL_BD = 6, P_SINK_BD = 7, P_TOK_BD = 10;
static constexpr uint32_t CMD_SEQ = 4, CMD_N = 5, CMD_KIND = 6, CMD_E = 8, CMD_SEQ_END = 1151, MAX_E = 160;
static constexpr uint32_t E_S2MM = 1u << 4, E_TOKEN = 1u << 9, E_EXPERT = 1u << 10, E_ROUTE = 1u << 11;
static constexpr uint32_t E_PACK = 1u << 12, E_LIN = 1u << 13;   // the BD's dimensions: packed Q8_0 / linear again
static constexpr uint32_t K_END = 1, K_END_SINK = 2;
static uint32_t g_cmd[4 * MAX_E];

static void end_sink(uint32_t* out) {
    hub_ctrl::shim_push_s2mm_token(out, CTRL_ID[0], 0, P_TOK_BD);
    hub_ctrl::shim_push(out, CTRL_ID[0], 0, P_SINK_BD);
}

static void persist(uint32_t* out, const int32_t* args, float* tk) {
    const uint32_t idle_max = (uint32_t)args[6];
    volatile uint32_t* t = (volatile uint32_t*)tk;
    alignas(aie::vector_decl_align) int32_t idx[NE];
    uint32_t last = 0, idle = 0;
    for (;;) {
        hub_ctrl::shim_push(out, CTRL_ID[0], 1, P_POLL_BD);
        _lock_acquire(TK_CONS);
        __builtin_aie2p_sched_barrier();
        const uint32_t s = t[CMD_SEQ], n = t[CMD_N], kind = t[CMD_KIND];
        const bool fresh = s != last && s == t[CMD_SEQ_END] && n <= MAX_E;
        if (fresh)
            for (uint32_t i = 0; i < 4 * n; i++) g_cmd[i] = t[CMD_E + i];
        __builtin_aie2p_sched_barrier();
        _lock_release(TK_DONE);
        if (!fresh) {
            if (++idle >= idle_max) { end_sink(out); return; }
            continue;
        }
        idle = 0;
        last = s;
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t ctl = g_cmd[4 * i], words = g_cmd[4 * i + 1];
            if (ctl & E_ROUTE) { route(tk, idx); continue; }
            const uint32_t col = ctl & 7, ch = ctl >> 3 & 1, bd = ctl >> 5 & 15;
            hub_ctrl::shim_bd(out, CTRL_ID[col], bd, g_cmd[4 * i + 2], g_cmd[4 * i + 3], ctl & E_EXPERT ? (uint32_t)idx[col] * words * 8 : 0, words,
                              ctl & E_PACK ? 2 : ctl & E_LIN ? 1 : 0);
            if (ctl & E_S2MM) hub_ctrl::shim_push_s2mm(out, CTRL_ID[col], ch, bd | (ctl & E_TOKEN ? 15u << 8 | 1u << 31 : 0));
            else hub_ctrl::shim_push(out, CTRL_ID[col], ch, bd);
        }
        if (kind & K_END) return;
        if (kind & K_END_SINK) { end_sink(out); return; }
    }
}

extern "C" void hub(uint32_t* out, uint32_t* in, int32_t* args, uint32_t* tr, float* tk) {
    _lock_acquire(START);
    if (args[15] == 1) { moe(out, in, tk); return; }
    if (args[15] == 2) { cmd_poll(out, args, tk); return; }
    if (args[15] == 3) { capture(out, in, tk); return; }
    if (args[15] == 4) { persist(out, args, tk); return; }
    trace(tr, args, 1);
    static uint32_t base_lo, base_hi;
    static bool known = false;
    const int dbg = args[3];
    g_tr = tr;
    if (args[7]) {   // probe: the base is a device address the host passes (any BO, not a run argument)
        base_lo = (uint32_t)args[8];
        base_hi = (uint32_t)args[9];
    } else if (!known && dbg != 1) {
        base_lo = hub_ctrl::shim_read(out, in, CTRL_ID[0], RESP_ID, hub_ctrl::bd_addr(BASE_BD) + 4, args[4] ? tp : nullptr);
        trace(tr, args, 2);
        base_hi = hub_ctrl::shim_read(out, in, CTRL_ID[0], RESP_ID, hub_ctrl::bd_addr(BASE_BD) + 8);
        known = true;
        trace(tr, args, 3);
        trace(tr, args, base_lo);
        trace(tr, args, base_hi);
    }
    const uint32_t bytes = (uint32_t)args[0], stride = (uint32_t)args[1], extra = (uint32_t)args[2];
    const uint32_t C = (uint32_t)args[5], R = args[6] > 0 ? (uint32_t)args[6] : 1;
    for (uint32_t r = 0; r < R; r++)
    for (uint32_t c = 0; c < C; c++) {
        const uint32_t col = c % 8, ch = c / 8;
        trace(tr, args, 0x100 + c);
        if (dbg == 0) hub_ctrl::shim_bd(out, CTRL_ID[col], SHIM_BD + ch, base_lo, base_hi, c * stride + extra, bytes / 4);
        if (c == 0) trace(tr, args, 4);
        hub_ctrl::shim_push(out, CTRL_ID[col], ch, SHIM_BD + ch);
    }
    trace(tr, args, 0xD0E);
}
