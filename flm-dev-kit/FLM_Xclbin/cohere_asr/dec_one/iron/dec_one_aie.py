# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""
The Cohere Transcribe 2 Nano decoder as one design: ../gemm_bf16's product kernel on the array columns 0 ... 3 and
../dec_rows' row operations on the columns 4 ... 7, side by side. A decoding step alternates products and row
operations 50 times; as two apps of a launchlib package every alternation is a control-packet switch (~0.12 ms), here it
is none: both halves are loaded and each call only drives its own columns.

  columns 0-3   gemm_bf16 with 4 columns: an N block is 512 output columns (column c owns 128), x from the shims 0 ... 3
                (one per core row, broadcast along the 4 columns), weights and y per column. iron/gemm_tile.py of
                ../gemm_bf16, unchanged; the packed weights are the same as for 8 columns.
  columns 4-7   dec_rows, each column on its own: iron/dec_rows_tile.py of ../dec_rows, unchanged.

Built with --alloc-scheme=basic-sequential (gemm_bf16 pins its buffers).
"""
import importlib
import os
import sys

import numpy as np
from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie
import aie.extras.types as T

HERE = os.path.dirname(os.path.abspath(__file__))


def unit(name, modules):
    """the iron modules of ../<name> (each unit has its own utils.py: loaded under the unit's own copy)"""
    path = os.path.join(HERE, "..", "..", name, "iron")
    sys.path.insert(0, path)
    sys.modules.pop("utils", None)
    loaded = [importlib.import_module(m) for m in ["utils"] + modules]
    sys.path.remove(path)
    sys.modules.pop("utils", None)
    return loaded


g_utils, g_tile = unit("gemm_bf16", ["gemm_tile"])
r_utils, r_tile = unit("dec_rows", ["dec_rows_tile"])

GEMM_COLS = 4
ROWS = 4
# Two weight streams per product column (gemm_bf16's call_t::dual): both MM2S channels of the shims 0-3 carry weights, x
# comes from MM2S 1 of the shim X_COL, broadcast to the 16 product cores, and the row operations' columns share one
# parameter stream (MM2S 1 of the shim 4). `single` as the argument: one weight stream per column, x from the shims 0-3,
# a parameter stream per column (the design before).
DUAL = "single" not in sys.argv[1:]
X_COL = 5


def flow_arch():
    with mlir_mod_ctx() as ctx:
        @aie.device(aie.AIEDevice.npu2)
        def device_body():
            IT, MT, CT = g_utils.generate_tile_map(ROWS + 2, 8)

            # ---- columns 0 ... 3: the products (gemm_bf16_aie.py with 4 columns) ----
            g = g_utils.mlir_context()
            g.data_ty('acc_ty', (8192,), np.dtype[np.float32])
            g.data_ty('x_ty', (1024,), np.dtype[np.int32])
            g.data_ty('xc_ty', (2304,), np.dtype[np.uint8])
            g.data_ty('w_ty', (9344,), np.dtype[np.uint8])
            g.data_ty('rtp_ty', (16,), np.dtype[np.int32])
            g.data_ty('y_mem_ty', (32768,), np.dtype[bfloat16])
            g.data_ty('panel_ty', (57344,), np.dtype[np.int32])
            args = [g.acc_ty, g.x_ty, g.x_ty, g.w_ty, g.w_ty, g.w_ty, g.w_ty, g.xc_ty, g.rtp_ty]
            g.func("gemm_e", args)
            g.func("gemm_o", args)
            for i in range(ROWS):
                for j in range(GEMM_COLS):
                    t = CT[i][j]
                    g.buffer(f"rtp_{t.row}_{t.col}", t, g.rtp_ty, use_write_rtp=True)
            for j in range(GEMM_COLS):
                for i in range(ROWS // 2):
                    g_tile.gemm_pair(CT[2 * i][j], CT[2 * i + 1][j], g)
                g_tile.gemm_memtile(MT[j], g, y_host = DUAL)   # y out: only the rows computed
            for j in range(GEMM_COLS):
                g_utils.connect_dma(IT[j], MT[j], 0, 0)          # weights (dual: the lo halves)
                if DUAL:
                    g_utils.connect_dma(IT[j], MT[j], 1, 5)      # the hi halves
                g_utils.connect_dma(MT[j], CT[0][j], 0, 1)
                g_utils.connect_dma(MT[j], CT[2][j], 0, 1)
                g_utils.connect_dma(MT[j], CT[1][j], 1, 1)
                g_utils.connect_dma(MT[j], CT[3][j], 1, 1)
                for i in range(ROWS):                            # y
                    g_utils.connect_dma(CT[i][j], MT[j], 0, 1 + i)
                g_utils.connect_dma(MT[j], IT[j], 2, 0)
            for i in range(ROWS):                                # x: one shim per core row, broadcast along the row
                for j in range(GEMM_COLS):                       # (dual: one shim for all)
                    g_utils.connect_dma(IT[X_COL if DUAL else i], CT[i][j], 1, 0)

            # ---- columns 4 ... 7: the row operations (dec_rows_aie.py on 4 columns) ----
            d = 256
            bf = np.dtype[bfloat16]
            r = r_utils.mlir_context()
            x_in_ty = r.data_ty('x_in_ty', (2 * d, ), bf)
            work_ty = r.data_ty('work_ty', (r_tile.WORK, ), bf)
            xs_ty = r.data_ty('xs_ty', (4, ), np.dtype[np.float32])
            r.data_ty('x_mem_ty', (1, d * 8), bf)
            w_ty = r.data_ty('w_ty', (r_tile.W_ROWS, d * 4), bf)
            r.data_ty('w_all_ty', ((8 - GEMM_COLS) * r_tile.W_ROWS, d * 4), bf)
            o_ty = r.data_ty('o_ty', (d, ), bf)
            r.data_ty('o_mem_ty', (1, d * 4), bf)
            rtp_ty = r.data_ty('rtp_ty', (16,), np.dtype[np.int32])
            r.parameter('d', d)
            r.func("dec_rows", [o_ty, o_ty, x_in_ty, x_in_ty, work_ty, w_ty, rtp_ty, xs_ty, xs_ty, T.i32()], link_with = "dec_rows.o")
            for i in range(ROWS):
                for j in range(GEMM_COLS, 8):
                    r.buffer(f"rtp_dec_rows_{CT[i][j].row}_{CT[i][j].col}", CT[i][j], rtp_ty, use_write_rtp = True, address = 21504)
            for j in range(GEMM_COLS, 8):
                xs = [aie.buffer(tile = CT[i][j].tile, datatype = xs_ty, name = f"xs_{CT[i][j].row}_{CT[i][j].col}") for i in range(ROWS)]
                for i in range(ROWS):
                    r_tile.dec_rows_cu(CT[i][j], r, xs[i], xs[max(i - 1, 0)])
                r_tile.dec_rows_memtile(MT[j], r, shared = (j - GEMM_COLS, 8 - GEMM_COLS) if DUAL else None)
            for j in range(GEMM_COLS, 8):
                r_utils.connect_dma(IT[j], MT[j], 0, 0)          # x
                r_utils.connect_dma(IT[GEMM_COLS if DUAL else j], MT[j], 1, 1)   # parameters (dual: one stream for the 4 columns)
                for i in range(ROWS):
                    r_utils.connect_dma(MT[j], CT[i][j], i, 0)
                    r_utils.connect_dma(MT[j], CT[i][j], 4, 1)
                    r_utils.connect_dma(CT[i][j], MT[j], 0, i + 2)
                r_utils.connect_dma(MT[j], IT[j], 5, 0)          # y

        print(ctx.module)


if __name__ == "__main__":
    flow_arch()
