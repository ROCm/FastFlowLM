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

static void moe(uint32_t* out, uint32_t* in, float* tk) {
    // the experts' addresses: the sequence points shim 0 BD GU_BD at the gate_up experts, DN_BD at the down ones
    // (read while the router runs, before the BDs are reprogrammed below)
    const uint32_t gu_lo = hub_ctrl::shim_read(out, in, CTRL_ID[0], RESP_ID, hub_ctrl::bd_addr(GU_BD) + 4);
    const uint32_t gu_hi = hub_ctrl::shim_read(out, in, CTRL_ID[0], RESP_ID, hub_ctrl::bd_addr(GU_BD) + 8);
    const uint32_t dn_lo = hub_ctrl::shim_read(out, in, CTRL_ID[0], RESP_ID, hub_ctrl::bd_addr(DN_BD) + 4);
    const uint32_t dn_hi = hub_ctrl::shim_read(out, in, CTRL_ID[0], RESP_ID, hub_ctrl::bd_addr(DN_BD) + 8);
    _lock_acquire(TK_CONS);
    __builtin_aie2p_sched_barrier();
    alignas(aie::vector_decl_align) int32_t idx[NE];   // partial_select_largest writes all NE
    alignas(aie::vector_decl_align) float w[8];
    router_math::route_softmax_topk<NE, 8>(w, idx, tk);
    for (int k = 0; k < 8; k++) { ((int32_t*)tk)[NE + k] = idx[k]; tk[NE + 8 + k] = w[k]; }
    __builtin_aie2p_sched_barrier();
    _lock_release(TK_DONE);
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
static constexpr uint32_t CMD_END_BD = 4, CMD_POLL_BD = 5, CMD_ECHO_BD = 6, CMD_END = 0xFFFFFFFFu;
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
    hub_ctrl::shim_push(out, CTRL_ID[0], 0, CMD_END_BD);
}

extern "C" void hub(uint32_t* out, uint32_t* in, int32_t* args, uint32_t* tr, float* tk) {
    _lock_acquire(START);
    if (args[15] == 1) { moe(out, in, tk); return; }
    if (args[15] == 2) { cmd_poll(out, args, tk); return; }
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
