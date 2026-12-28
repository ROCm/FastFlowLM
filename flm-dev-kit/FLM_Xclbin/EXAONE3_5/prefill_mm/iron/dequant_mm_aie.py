# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# Q4_K x bfp16 prefill matmul, round = 512 m x 1024 n on 32 cores, core = 128 m x 128 n, y kept in bf16 between
# 256 k slices. x comes from DDR already in bfp16 tiles ([M/8][K/8][72 B]), weights in the device Q4_K layout.
# VISION (argument): bf16 weights pre-packed by the host into the cores' bfp16 half regions, plus a bias; x in bf16
# (row major [M][K]), converted to bfp16 on the cores.
# TEXT_W16 (argument): the VISION weights with the TEXT x (bfp16 tiles, act 5 / x_hid chains), for models whose
# sensitive layers need more than 4-bit weights.
# SHARE (argument): the text build with the 4 cores of a column splitting n (256 m x 64 n each), so that each Q4_K
# block is dequantised once per column (kernel/dequant_mm_share.h); memtile 2 a + p joins the core row pair p of
# columns 2 a, 2 a + 1 (256 m x 256 n).

import sys
import numpy as np

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie

from utils import connect_dma, generate_tile_map, mlir_context
from dequant_mm_tile import dequant_mm_memtile, dequant_mm_share_col, dequant_mm_tile


def flow_arch(model_type):
    vision = model_type in ("VISION", "TEXT_W16")   # pre-packed bfp16 weights + bias
    x_bf16 = model_type == "VISION"                 # x in bf16, converted on the cores
    q4_0_glu = model_type in ("SHARE_GLU", "SHARE_Q4_0_GLU")  # compact act==7 GLU-only (72-row y_out, zero scratch drain)
    q4_0 = model_type in ("SHARE_Q4_0", "SHARE_Q4_0_GLU")
    q8_0 = model_type == "SHARE_Q8_0"               # Qwen4 Q8_0 units (2 x 4736 B/core) with SHARE core split
    share = model_type in ("SHARE", "SHARE_GLU", "SHARE_Q4_0", "SHARE_Q4_0_GLU", "SHARE_Q8_0")   # 4 cores of a column split n
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4

    m_core = 128
    n_core = 128
    k_slice = 256

    tile_bytes = 72                                       # one bfp16 8x8 tile
    x_chunk_bytes = (k_slice // 8) * tile_bytes           # one m8 row group x 256 k = 2304 B
    if x_bf16:
        x_chunk_bytes = 8 * k_slice * 2                   # in bf16: 4096 B
    qw_block_bytes = 5120 if q4_0 else 4736               # one Q4_0 (5120 B) or Q4_K (4736 B) block: 32 rows x 256 k
    qw_tail_bytes = 0
    if q8_0:    # 32 rows x 256 k: a core receives scales + k 0-127, then k 128-255, into one buffer
        qw_block_bytes, qw_tail_bytes = 4608, 4096
    w_bytes = 4 * 16 * 4 * tile_bytes                     # 4 half regions [kt 16][n8 4] = 18432 B
    if vision:
        w_bytes += n_core * 2                             # + the column's 128 bf16 biases = 18688 B
    y_chunk = 9 * 8 * 64 if q4_0_glu else 4 * 16 * 64     # output chunk: 9 m8 groups (act==7) or 4/8 m8 groups

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(4 + 2, 8)

            mctx = mlir_context()
            mctx.data_ty('x_ty', (x_chunk_bytes,), np.dtype[np.uint8])
            mctx.data_ty('qw_ty', (qw_block_bytes,), np.dtype[np.uint8])
            mctx.data_ty('w_ty', (w_bytes,), np.dtype[np.uint8])
            mctx.data_ty('y_acc_ty', (m_core * n_core,), np.dtype[bfloat16])
            mctx.data_ty('y_acc_half_ty', (m_core * n_core // 2,), np.dtype[bfloat16])
            mctx.data_ty('x_mem_ty', ((m_core // 8) * x_chunk_bytes // 4,), np.dtype[np.uint32])
            # Q4_K: one k slice of the column's 4 blocks; vision: one k slice of both k halves (w + bias each)
            qw_slice_words = 2 * w_bytes // 4 if vision else 4 * (qw_block_bytes + qw_tail_bytes) // 4
            mctx.data_ty('qw_mem_ty', (qw_slice_words,), np.dtype[np.uint32])
            y_mem_shape = (72, 256) if q4_0_glu else ((256, 256) if share else (m_core, 4 * n_core))
            mctx.data_ty('y_mem_ty', y_mem_shape, np.dtype[bfloat16])
            K_div_k_ty = mctx.data_ty('K_div_k_ty', (16,), np.dtype[np.int32])

            mctx.parameter('m_core', m_core)
            mctx.parameter('n_core', n_core)
            mctx.parameter('x_chunk_bytes', x_chunk_bytes)
            mctx.parameter('qw_block_bytes', qw_block_bytes)
            mctx.parameter('qw_tail_bytes', qw_tail_bytes)
            mctx.parameter('y_chunk', y_chunk)
            mctx.parameter('x_slice_words', (m_core // 8) * x_chunk_bytes // 4)
            mctx.parameter('qw_slice_words', qw_slice_words)
            mctx.parameter('vision', vision)
            mctx.parameter('share', share)
            mctx.parameter('q4_0', q4_0)
            mctx.parameter('q8_0', q8_0)
            mctx.parameter('q4_0_glu', q4_0_glu)
            mctx.parameter('x_bf16', x_bf16)
            mctx.parameter('w_bytes', w_bytes)

            # dequant scale / min tables of one group (ping-pong pair), [8][64] bf16
            mctx.data_ty('tab_ty', (8 * 64,), np.dtype[bfloat16])
            # SHARE act 6: the conv history hand-over of a column (hU / hL, kernel/dequant_mm_share.h)
            mctx.data_ty('hx_ty', (768,), np.dtype[np.uint8])
            # vision: the biases of the 16 n8 tiles in the y_acc lane order, [16][64] bf16
            mctx.data_ty('btab_ty', (16 * 64,), np.dtype[bfloat16])
            if vision:
                args = [mctx.y_acc_ty, mctx.x_ty, mctx.x_ty, mctx.btab_ty, mctx.w_ty, mctx.w_ty,
                        mctx.K_div_k_ty, mctx.K_div_k_ty]
            else:
                args = [mctx.y_acc_ty, mctx.x_ty, mctx.x_ty, mctx.qw_ty, mctx.qw_ty, mctx.w_ty, mctx.w_ty,
                        mctx.K_div_k_ty, mctx.K_div_k_ty, mctx.tab_ty, mctx.tab_ty]
            if share:
                # y_acc0, y_acc1, x, x, x partner, x partner, qw, qw other, w read, w copy, w copy, K_div_k, act, tab, tab
                args = [mctx.y_acc_half_ty, mctx.y_acc_half_ty, mctx.x_ty, mctx.x_ty, mctx.x_ty, mctx.x_ty,
                        mctx.qw_ty, mctx.qw_ty, mctx.w_ty, mctx.w_ty, mctx.w_ty, mctx.K_div_k_ty, mctx.K_div_k_ty,
                        mctx.tab_ty, mctx.tab_ty]
                for r in range(4):
                    mctx.func(f"dequant_mm_r{r}", args)
            else:
                mctx.func("dequant_mm_e", args)
                mctx.func("dequant_mm_o", args)

            mm_core = [[CT[i][j] for j in range(total_cols)] for i in range(total_rows)]
            for i in range(total_rows):
                for j in range(total_cols):
                    c = mm_core[i][j]
                    mctx.buffer(f"K_div_k_{c.row}_{c.col}", c, K_div_k_ty, use_write_rtp = True)
                    mctx.buffer(f"rtp_act_{c.row}_{c.col}", c, K_div_k_ty, use_write_rtp = True)

            for j in range(total_cols):
                if share:
                    dequant_mm_share_col([mm_core[i][j] for i in range(total_rows)], mctx)
                else:
                    for i in range(total_rows // 2):
                        dequant_mm_tile(mm_core[2 * i][j], mm_core[2 * i + 1][j], mctx)
                dequant_mm_memtile(MT[j], mctx, has_x = (j % 2 == 0))

            # w in; blocks 0 / 2 of a k slice to the even core rows, 1 / 3 to the odd core rows (vision: k half 0
            # to the even, k half 1 to the odd core rows; SHARE: block i to core row i)
            for j in range(total_cols):
                connect_dma(IT[j], MT[j], 1, 5)
                if share:
                    for i in range(total_rows):
                        connect_dma(MT[j], mm_core[i][j], 2 + i, 1)
                    continue
                for i in range(total_rows // 2):
                    connect_dma(MT[j], mm_core[2 * i][j], 2, 1)
                    connect_dma(MT[j], mm_core[2 * i + 1][j], 3, 1)

            # x in: core row i from shim / memtile column 2 i, broadcast to its 8 cores
            for i in range(total_rows):
                connect_dma(IT[2 * i], MT[2 * i], 0, 0)
                for j in range(total_cols):
                    connect_dma(MT[2 * i], mm_core[i][j], 0, 0)

            # y out: memtile i joins core row i, columns 0-3, memtile i + 4 columns 4-7
            # (SHARE: memtile 2 a + p joins row pair p of columns 2 a, 2 a + 1)
            for i in range(total_rows):
                for j in range(total_cols):
                    if share:
                        connect_dma(mm_core[i][j], MT[2 * (j // 2) + i // 2], 0, 1 + 2 * (j % 2) + i % 2)
                    else:
                        connect_dma(mm_core[i][j], MT[i + 4 * (j // 4)], 0, 1 + j % 4)

            for j in range(total_cols):
                connect_dma(MT[j], IT[j], 1, 0)

        print(ctx.module)


if __name__ == "__main__":
    flow_arch(sys.argv[1] if len(sys.argv) > 1 else "TEXT")
