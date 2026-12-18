# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import numpy as np
import sys

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
import aie.dialects.aie as aie
import aie.dialects.aiex as aiex
from aie.helpers.dialects.scf import _for as range_
import aie.utils.trace as trace_utils
from aie.utils.trace.events import MemTilePortEvent, MemTileEvent, PortEvent
from aie.utils.trace.events import CoreEvent, MemEvent, ShimTileEvent, MemTileEvent
from aie.dialects import memref

from utils import dma_mm2s_ch, dma_s2mm_ch, flow_mm2s_ch, flow_s2mm_ch, connect_dma, generate_tile_map, mlir_context
from proj_tile import proj_tile, mvm_column
from rms_residual import rms_residual_tile
from aux_memtile import aux_memtile
from glu import glu_tile
from RoPE_Conv import RoPE_Conv
from attn import attn, attn_memtile
from proj_assemble import proj_assemble
from utils import dma_port, connect_port

def flow_arch(model_type: str = "LFM_2_6B"):
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4

    if model_type == "LFM_1_2B":
        D = 2048
        num_attn_heads = 32
        num_kv_heads = 8
        HIDDEN_SIZE = 8192
    elif model_type == "LFM_2_6B":
        D = 2048
        num_attn_heads = 32
        num_kv_heads = 8
        HIDDEN_SIZE = 10752
    elif model_type == "LFM3_1_7B":
        D = 2048
        num_attn_heads = 16
        num_kv_heads = 4
        HIDDEN_SIZE = 7680
    else:
        raise ValueError(f"Invalid model type: {model_type}")

    # conv width (taps): LFM2 3, LFM3 7. past_bx keeps CONV_K - 1 rows of history.
    CONV_K = 7 if model_type == "LFM3_1_7B" else 3
    # norm weights of a layer held by the rms tile at once (sandwich norm: operator, post_operator, ffn, post_ffn)
    NORMS_PER_LAYER = 4 if model_type == "LFM3_1_7B" else 1

    DH = D // num_attn_heads
    DV = num_kv_heads * DH
    DK = num_kv_heads * DH
    kv_groups = num_attn_heads // num_kv_heads
    # Attention cores: 4 pairs, each owns a tile of 128 K/V columns per token. LFM2 packs 2 KV heads of 64 into it (8 Q rows, all
    # real); LFM3 gives one KV head of 128 to a core (4 real Q rows padded to 8). The DDR quarter (K03/K47, V03/V47) is
    # KR = (kv heads / 2) * DH = 256 elements per token for both, so the memtile/shim DMA layouts are the same bytes.
    KC = 128                                    # K/V columns per core tile
    KR = (num_kv_heads // 2) * DH               # elements per token in one K or V quarter
    O_ROWS = 8 if DH == 64 else 4               # rows of the attention output gathered per core (512 elements)
    if model_type == "LFM3_1_7B":
        PADDED_D = 32 * DH                      # 4 cores x 8 Q rows (4 real) x DH
    else:
        PADDED_D = ((kv_groups + 4 - 1) // 4 * 4) * num_kv_heads * DH

    m = 32
    k = 256
    GLU_SLICE = 1024
    dtype = np.dtype[bfloat16]
    w_block_size = m * k * 5 // 8 // 2 


    with mlir_mod_ctx() as mctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)
            ctx = mlir_context()
            ctx.data_ty('x_ty', (D,), dtype)
            ctx.data_ty('x_slice_ty', (256,), dtype)
            ctx.data_ty('x_chunk_ty', (1024,), dtype)
            ctx.data_ty('w_ty', (D * NORMS_PER_LAYER,), dtype)
            ctx.data_ty('y_ty', (D,), dtype)
            ctx.data_ty('y_pkt_ty', (D + 16,), dtype)
            ctx.data_ty('qkv_ty', (D + DK + DV,), dtype)
            ctx.data_ty('conv_bcx_ty', (D * 3,), dtype)
            ctx.data_ty('q_ty', (PADDED_D,), dtype)
            ctx.data_ty('q_pkt_ty', (PADDED_D + 16,), dtype)
            ctx.data_ty('k_ty', (DK,), dtype)
            ctx.data_ty('v_ty', (DV,), dtype)
            ctx.data_ty('linear_w_ty', (w_block_size,), dtype)
            ctx.data_ty('linear_4w_ty', (4 * w_block_size,), dtype)
            ctx.data_ty('out_ty', (D,), dtype)
            ctx.data_ty('m_pkt_ty', (m + 16,), dtype)
            ctx.data_ty('m_ty', (m,), dtype)
            ctx.data_ty('m4_ty', (4 * m,), dtype)
            ctx.data_ty('m_col_ty', (4 * m + 2,), dtype)
            ctx.data_ty('m_full_ty', (16 * m + 2,), dtype)
            ctx.data_ty('hid_ty', (GLU_SLICE // 2,), dtype)
            ctx.data_ty('ug_ty', (GLU_SLICE,), dtype)
            ctx.data_ty('down_ty', (HIDDEN_SIZE,), dtype)
            ctx.data_ty('rope_ty', (D, max(3, CONV_K)), dtype)
            ctx.data_ty('conv_x_ty', (D,), dtype)
            ctx.data_ty('past_bx_ty', (D, CONV_K - 1), dtype)

            attn_q_ty = ctx.data_ty('attn_q_ty', (8, DH), dtype)
            attn_k_ty = ctx.data_ty('attn_k_ty', (16, KC), dtype)
            attn_s_ty = ctx.data_ty('attn_s_ty', (8 * 16 + 16 + (16 if model_type == 'LFM3_1_7B' else 0), 1), dtype)   # LFM3: + gates
            attn_v_ty = ctx.data_ty('attn_v_ty', (16, KC), dtype)
            attn_o_ty = ctx.data_ty('attn_o_ty', (8, DH), dtype)

            mem_k_ty = ctx.data_ty('mem_k_ty', (16, KR), dtype)
            mem_v_ty = ctx.data_ty('mem_v_ty', (16, KR), dtype)

            L_ty = ctx.data_ty('L_ty', (8,), np.dtype[np.int32])
            ctx.parameter("D", D)
            ctx.parameter("DH", DH)
            ctx.parameter("DV", DV)
            ctx.parameter("m", m)
            ctx.parameter("k", k)
            ctx.parameter("model_type", model_type)
            ctx.parameter("HIDDEN_SIZE", HIDDEN_SIZE)
            ctx.parameter("w_block_size", w_block_size)
            ctx.parameter("kv_groups", kv_groups)
            ctx.parameter("norms_per_layer", NORMS_PER_LAYER)
            ctx.parameter("KC", KC)
            ctx.parameter("KR", KR)
            ctx.parameter("o_rows", O_ROWS)


            # AIE Core Function declarations
            # Upstream mlir-aie names the object file on external_func, not on the core.
            ctx.func("proj", [ctx.m_pkt_ty, ctx.linear_w_ty, ctx.x_slice_ty, ctx.m_pkt_ty, ctx.linear_w_ty, ctx.x_slice_ty, ctx.L_ty], link_with = "proj.o")
            ctx.func("rms_residual", [ctx.y_pkt_ty, ctx.x_ty, ctx.x_ty, ctx.w_ty, ctx.x_ty, ctx.x_ty, ctx.L_ty], link_with = "rms_residual.o")
            ctx.func("glu", [ctx.hid_ty, ctx.hid_ty, ctx.ug_ty, ctx.ug_ty], link_with = "glu.o")
            ctx.func("rope", [ctx.q_ty, ctx.k_ty, ctx.v_ty, ctx.qkv_ty, ctx.rope_ty, ctx.conv_bcx_ty, ctx.L_ty], link_with = "rope.o")
            ctx.func("conv", [ctx.conv_x_ty, ctx.y_ty, ctx.past_bx_ty, ctx.conv_bcx_ty, ctx.rope_ty], link_with = "conv.o")
            ctx.func("attn_qk", [attn_q_ty, attn_q_ty, attn_k_ty, attn_k_ty, attn_s_ty, attn_s_ty, L_ty], link_with = "attn_qk.o")
            ctx.func("attn_kv", [attn_s_ty, attn_s_ty, attn_v_ty, attn_v_ty, attn_o_ty, attn_o_ty, L_ty], link_with = "attn_kv.o")
            # rms_residual_core = rms_core

            glu_core = CT[0][6]
            rms_core = CT[0][1]
            rop_core = CT[2][1]
            conv_core = CT[1][1]
            attn_qk_cores = [CT[0][0], CT[2][0], CT[0][7], CT[2][7]]
            attn_kv_cores = [CT[1][0], CT[3][0], CT[1][7], CT[3][7]]
            proj_col = 2
            assemble_mt = MT[1]
            aux_mt = MT[6]


            # lfm3_npu hard-codes these five RTP addresses for layer.xclbin, the
            # only slot this unit serves:
            # FLM_DLL/detail/lfm3_npu/lfm3_npu_sequence.hpp:41-45, written at
            # lfm3_npu_sequence.cpp:104-109, :142-146 and :215-224.
            # The old build kept them in place with
            # --alloc-scheme=basic-sequential, which upstream mlir-aie removed, so
            # pin them explicitly instead.
            # These are NOT the sibling LiquidAI/lfm_npu_bin's numbers: that unit is
            # driven by lfm2_npu and three of the five differ (kv, rms, rope). An
            # RTP address belongs to one artifact, never to a design shape.
            RTP_QK_ADDRESS = 5120       # lfm3_npu_sequence.hpp:41 l_qk_address
            RTP_KV_ADDRESS = 34816      # lfm3_npu_sequence.hpp:43 l_kv_address
            RTP_PROJ_ADDRESS = 33280    # lfm3_npu_sequence.hpp:42 proj_addr
            RTP_RMS_ADDRESS = 5120      # lfm3_npu_sequence.hpp:44 rms_addr
            RTP_ROPE_ADDRESS = 46080    # lfm3_npu_sequence.hpp:45 rope_addr

            L_buffers = []
            for i in range(len(attn_qk_cores)):
                L_buffers.append(ctx.buffer(f"L_attn_qk_core_{attn_qk_cores[i].row}_{attn_qk_cores[i].col}", attn_qk_cores[i], L_ty, use_write_rtp = True, address = RTP_QK_ADDRESS))
                L_buffers.append(ctx.buffer(f"L_attn_kv_core_{attn_kv_cores[i].row}_{attn_kv_cores[i].col}", attn_kv_cores[i], L_ty, use_write_rtp = True, address = RTP_KV_ADDRESS))

            IS_ATTN_PROJ_BUFFERS = []
            proj_cores_col_0 = [CT[i][proj_col] for i in range(4)]
            proj_cores_col_1 = [CT[i][proj_col + 1] for i in range(4)]
            proj_cores_col_2 = [CT[i][proj_col + 2] for i in range(4)]
            proj_cores_col_3 = [CT[i][proj_col + 3] for i in range(4)]

            for i in range(4):
                IS_ATTN_PROJ_BUFFERS.append(ctx.buffer(f"IS_ATTN_PROJ_BUFFER_{proj_cores_col_0[i].row}_{proj_cores_col_0[i].col}", proj_cores_col_0[i], L_ty, use_write_rtp = True, address = RTP_PROJ_ADDRESS))
                IS_ATTN_PROJ_BUFFERS.append(ctx.buffer(f"IS_ATTN_PROJ_BUFFER_{proj_cores_col_1[i].row}_{proj_cores_col_1[i].col}", proj_cores_col_1[i], L_ty, use_write_rtp = True, address = RTP_PROJ_ADDRESS))
                IS_ATTN_PROJ_BUFFERS.append(ctx.buffer(f"IS_ATTN_PROJ_BUFFER_{proj_cores_col_2[i].row}_{proj_cores_col_2[i].col}", proj_cores_col_2[i], L_ty, use_write_rtp = True, address = RTP_PROJ_ADDRESS))
                IS_ATTN_PROJ_BUFFERS.append(ctx.buffer(f"IS_ATTN_PROJ_BUFFER_{proj_cores_col_3[i].row}_{proj_cores_col_3[i].col}", proj_cores_col_3[i], L_ty, use_write_rtp = True, address = RTP_PROJ_ADDRESS))

            ctx.buffer("IS_ATTN_RMS_BUFFERS", rms_core, L_ty, use_write_rtp = True, address = RTP_RMS_ADDRESS)
            ctx.buffer("IS_ATTN_ROPE_BUFFERS", rop_core, L_ty, use_write_rtp = True, address = RTP_ROPE_ADDRESS)
            # Set up compute tiles
            # dataflows
            RoPE_Conv(rop_core, conv_core, ctx)
            rms_residual_tile(rms_core, ctx)
            for i in range(len(attn_qk_cores)):
                attn(attn_qk_cores[i], attn_kv_cores[i], ctx)
            attn_memtile(MT[0], ctx)
            attn_memtile(MT[7], ctx)


            proj_assemble(assemble_mt, ctx)
            aux_memtile(aux_mt, ctx)


            connect_dma(IT[1], rms_core, 0, 0, 0)
            connect_dma(IT[1], rms_core, 1, 1, 0)
            connect_dma(IT[1], rop_core, 0, 1, 1)
            connect_dma(IT[1], conv_core, 1, 0, 8)
            connect_dma(rms_core, assemble_mt, 0, 4, 0)
            connect_dma(rms_core, IT[0], 1, 1)

            

            #@ Projections
            mvm_column(proj_cores_col_0, MT[proj_col],     IT[proj_col],     assemble_mt, 1, ctx)
            mvm_column(proj_cores_col_1, MT[proj_col + 1], IT[proj_col + 1], assemble_mt, 1, ctx)
            mvm_column(proj_cores_col_2, MT[proj_col + 2], IT[proj_col + 2], assemble_mt, 1, ctx)
            mvm_column(proj_cores_col_3, MT[proj_col + 3], IT[proj_col + 3], assemble_mt, 1, ctx)
            glu_tile(glu_core, ctx)
            # fanout:
            connect_dma(MT[proj_col],     assemble_mt, 4, 0, 0, True)
            connect_dma(MT[proj_col],     assemble_mt, 4, 0, 1, True)
            connect_dma(MT[proj_col],     assemble_mt, 4, 0, 2, True)
            connect_dma(MT[proj_col + 1], assemble_mt, 4, 1, 0, False)
            connect_dma(MT[proj_col + 1], assemble_mt, 4, 1, 1, False)
            connect_dma(MT[proj_col + 1], assemble_mt, 4, 1, 2, False)
            connect_dma(MT[proj_col + 2], assemble_mt, 4, 2, 0, False)
            connect_dma(MT[proj_col + 2], assemble_mt, 4, 2, 1, False)
            connect_dma(MT[proj_col + 2], assemble_mt, 4, 2, 2, False)
            connect_dma(MT[proj_col + 3], assemble_mt, 4, 3, 0, False)
            connect_dma(MT[proj_col + 3], assemble_mt, 4, 3, 1, False)
            connect_dma(MT[proj_col + 3], assemble_mt, 4, 3, 2, False)

            connect_dma(assemble_mt, rop_core, 0, 0, 0, False)
            connect_dma(rop_core, aux_mt, 0, 1)
            connect_dma(rop_core, IT[0], 1, 0, 14)
            connect_dma(rop_core, IT[7], 1, 0, 15)

            connect_dma(conv_core, assemble_mt, 0, 4, 0, False)
            connect_dma(conv_core, IT[1], 1, 0)
            
            connect_dma(aux_mt, attn_qk_cores[0], 1, 0)
            connect_dma(aux_mt, attn_qk_cores[1], 2, 0)
            connect_dma(aux_mt, attn_qk_cores[2], 3, 0)
            connect_dma(aux_mt, attn_qk_cores[3], 4, 0)
            connect_dma(attn_kv_cores[0], aux_mt, 0, 2)
            connect_dma(attn_kv_cores[1], aux_mt, 0, 3)
            connect_dma(attn_kv_cores[2], aux_mt, 0, 4)
            connect_dma(attn_kv_cores[3], aux_mt, 0, 5)
            connect_dma(aux_mt, assemble_mt, 5, 4, 2)


            connect_dma(assemble_mt, rms_core, 0, 0, 1, False)


            connect_dma(assemble_mt, glu_core, 0, 0, 2, False)


            connect_dma(glu_core, aux_mt, 0, 0)
            connect_dma(aux_mt, assemble_mt, 0, 4, 0)
            connect_dma(rms_core, IT[1], 0, 1, 1)
            
            connect_dma(IT[0], MT[0], 0, 0)
            connect_dma(IT[0], MT[0], 1, 1)
            connect_dma(IT[7], MT[7], 0, 0)
            connect_dma(IT[7], MT[7], 1, 1)

            connect_dma(MT[0], attn_qk_cores[0], 0, 1)
            connect_dma(MT[0], attn_qk_cores[1], 1, 1)
            connect_dma(MT[0], attn_kv_cores[0], 2, 1)
            connect_dma(MT[0], attn_kv_cores[1], 3, 1)
        
            connect_dma(MT[7], attn_qk_cores[2], 0, 1)
            connect_dma(MT[7], attn_qk_cores[3], 1, 1)
            connect_dma(MT[7], attn_kv_cores[2], 2, 1)
            connect_dma(MT[7], attn_kv_cores[3], 3, 1)
            
            @aiex.runtime_sequence()
            def runtime_sequence_body():
                for buf in L_buffers:
                    buf[0] = 8

        print(mctx.module)

if __name__ == "__main__":
    model_type = "LFM_2_6B"
    if len(sys.argv) != 2:
        print("Usage: python flowArch_aie.py <model_type>, Options: LFM_1_2B, LFM_2_6B, LFM3_1_7B")
        print("Use default model type: LFM_2_6B")
    else:
        model_type = sys.argv[1]
    flow_arch(model_type)
