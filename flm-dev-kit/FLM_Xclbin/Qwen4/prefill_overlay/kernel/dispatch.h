// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// The overlay's dispatcher, shared by fused_e.cc (rows 2, 4) and fused_o.cc (rows 3, 5).
//
// The host configures the array for one op (see host/overlay_host.hpp), writes
// this core's RTP block, then sets OP_LOCK to 1. The core then runs `calls`
// calls of that op -- exactly what the op's standalone core loop would have run
// in that run -- and comes back here to wait for the next one.
//
// Buffers: every op lays its buffers into the same arena (layout.py); `other` is
// the neighbour's arena of the dequant_mm pair (north for even rows, south for odd).
#pragma once

static inline void ovl_lock_acquire(int lock_id){
    acquire_greater_equal(lock_id + 48, 1);   // the core sees its own locks at id + 48
}

template <typename T>
static inline T* at_byte(bfloat16* arena, int offset){
    return (T*)((char*)arena + offset);
}

// Upstream mlir-aie names the object file on the external_func declaration,
// not on the core, and a symbol may be declared only once. The even and odd
// rows run different objects, so each exports its own name instead of both
// exporting "fused". FUSED_SYMBOL comes from fused_e.cc / fused_o.cc.
#ifndef FUSED_SYMBOL
#define FUSED_SYMBOL fused
#endif

extern "C" {
    void FUSED_SYMBOL(bfloat16* arena, bfloat16* other, int32* rtp, int row, int col){
        volatile int32* rtp_v = rtp;
        ovl_lock_acquire(OP_LOCK);
        const int op = rtp_v[RTP_OP];
        const int calls = rtp_v[RTP_CALLS];
        // After a switch the op's DMA chains start again at their ping BD,
        // so the op's own ping / pong flags must too.
        const bool switched = rtp_v[RTP_SWITCHED] != 0;
        int* rtp_i = (int*)rtp;

        if (op == OP_DQ) {
            // dequant_mm keeps its ping / pong flags local: each call starts at ping,
            // which is where a switch leaves the DMA chains too.
            // w slice 0 lives in the even core, w slice 1 and both cores' converted x
            // chunks in the odd one; the weight units arrive in the even core.
            for (int c = 0; c < calls; c++) {
#if DQ_EVEN
                dq::dequant_mm_e(
                    at_byte<bfloat16>(arena, CT_DQ_E_Y0), at_byte<bfloat16>(arena, CT_DQ_E_Y1),
                    at_byte<bfloat16>(arena, CT_DQ_E_X0), at_byte<bfloat16>(arena, CT_DQ_E_X1),
                    at_byte<uint8>(arena, CT_DQ_E_QW0), at_byte<uint8>(arena, CT_DQ_E_QW1),
                    at_byte<uint8>(arena, CT_DQ_E_WS), at_byte<uint8>(other, CT_DQ_O_WS),
                    at_byte<uint8>(other, CT_DQ_O_XCE),
                    at_byte<float>(arena, CT_DQ_E_Y_ACC),
                    rtp_i + RTP_DQ_K_DIV_K, rtp_i + RTP_DQ_ACT);
#else
                dq::dequant_mm_o(
                    at_byte<bfloat16>(arena, CT_DQ_O_Y0), at_byte<bfloat16>(arena, CT_DQ_O_Y1),
                    at_byte<bfloat16>(arena, CT_DQ_O_X0), at_byte<bfloat16>(arena, CT_DQ_O_X1),
                    at_byte<uint8>(other, CT_DQ_E_QW0), at_byte<uint8>(other, CT_DQ_E_QW1),
                    at_byte<uint8>(other, CT_DQ_E_WS), at_byte<uint8>(arena, CT_DQ_O_WS),
                    at_byte<uint8>(arena, CT_DQ_O_XCO),
                    at_byte<float>(arena, CT_DQ_O_Y_ACC),
                    rtp_i + RTP_DQ_K_DIV_K, rtp_i + RTP_DQ_ACT);
#endif
            }
        } else if (op == OP_DQX) {
            // the x ring's DMA chain starts again at its first BD after a switch; between runs of dqx it
            // carries on where the last call left it (a call's chunk count is no multiple of the ring size)
            if (switched) rtp_v[RTP_DQX_RING] = 0;
            for (int c = 0; c < calls; c++) {
#if DQ_EVEN
                dq::dequant_mm_xe(
                    at_byte<bfloat16>(arena, CT_DQ_E_Y0), at_byte<bfloat16>(arena, CT_DQ_E_Y1),
                    at_byte<bfloat16>(arena, CT_DQ_E_X0),
                    at_byte<uint8>(arena, CT_DQ_E_QW0), at_byte<uint8>(arena, CT_DQ_E_QW1),
                    at_byte<uint8>(arena, CT_DQ_E_WS), at_byte<uint8>(other, CT_DQ_O_WS),
                    at_byte<float>(arena, CT_DQ_E_Y_ACC),
                    rtp_i + RTP_DQ_K_DIV_K, rtp_i + RTP_DQ_ACT, rtp_i + RTP_DQX_RING);
#else
                dq::dequant_mm_xo(
                    at_byte<bfloat16>(arena, CT_DQ_O_Y0), at_byte<bfloat16>(arena, CT_DQ_O_Y1),
                    at_byte<bfloat16>(arena, CT_DQ_O_X0),
                    at_byte<uint8>(other, CT_DQ_E_QW0), at_byte<uint8>(other, CT_DQ_E_QW1),
                    at_byte<uint8>(other, CT_DQ_E_WS), at_byte<uint8>(arena, CT_DQ_O_WS),
                    at_byte<float>(arena, CT_DQ_O_Y_ACC),
                    rtp_i + RTP_DQ_K_DIV_K, rtp_i + RTP_DQ_ACT, rtp_i + RTP_DQX_RING);
#endif
            }
        } else if (op == OP_SX) {
            // the y chunk ring's DMA chain starts again at its first BD after a switch
            if (switched) rtp_v[RTP_SX_RING] = 0;
            for (int c = 0; c < calls; c++)
                dq::sx::sx_body<DQ_EVEN != 0>(at_byte<uint8>(arena, 0), at_byte<uint8>(other, 0), rtp_i);
        }
    }
}
