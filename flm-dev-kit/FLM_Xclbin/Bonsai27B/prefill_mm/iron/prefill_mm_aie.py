# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""IRON design for Ternary Bonsai 2.5 27B block-prefill GEMM (2-bit t2 weights x bfp16ebs8 activations).

Single xclbin (`prefill_mm.xclbin`) serves every projection shape (N, K, W_OFFSET) at T=256 via
per-shape NPU instruction streams writing K/256 into each core's RTP buffer.
"""

from __future__ import annotations

import os
import sys

import numpy as np

import aie.iron as iron
from aie.iron import GlobalBuffer, Kernel, LocalBuffer, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.iron.placers import SequentialPlacer
from aie.helpers.taplib import TensorAccessPattern

N_AIE_ROWS = 4
N_AIE_COLS = 8
M_TILE = 64
K_TILE = 128
BAND_K = 256
T2_CHUNK_BYTES = 2176
BAND_BYTES = 2 * T2_CHUNK_BYTES  # 4352 B = 64 rows x 256 K
TILE_N = 32
T = 256
KPB = BAND_K // K_TILE           # 2


def build_mlir(n_weight: int, k: int, w_offset: int, w_bo_bytes: int):
    assert n_weight % (M_TILE * N_AIE_ROWS) == 0
    assert k % BAND_K == 0
    assert T % (TILE_N * N_AIE_COLS) == 0

    nrb = n_weight // (M_TILE * N_AIE_ROWS)
    nbg = k // BAND_K
    t_tiles = T // (TILE_N * N_AIE_COLS)  # 1

    band_ty = np.ndarray[(BAND_BYTES,), np.dtype[np.uint8]]
    scratch_ty = np.ndarray[(M_TILE * K_TILE * 9 // 8,), np.dtype[np.uint8]]
    b_l1_ty = np.ndarray[(K_TILE * TILE_N * 9 // 8,), np.dtype[np.uint8]]
    c_l2_ty = np.ndarray[(M_TILE * TILE_N * N_AIE_ROWS,), np.dtype[np.float32]]
    c_out_ty = np.ndarray[(TILE_N, M_TILE), np.dtype[np.float32]]
    c_acc_ty = np.ndarray[(M_TILE * TILE_N,), np.dtype[np.float32]]
    rtp_ty = np.ndarray[(2,), np.dtype[np.int32]]

    w_ty = np.ndarray[(w_bo_bytes,), np.dtype[np.uint8]]
    x_ty = np.ndarray[(k * T * 9 // 8,), np.dtype[np.uint8]]
    y_ty = np.ndarray[(n_weight * T,), np.dtype[np.float32]]

    obj = "prefill_mm_kernels.o"
    k_zero = Kernel("gqp_zero_c", obj, [c_acc_ty])
    k_mm = Kernel("gqp_mm_bfp", obj, [scratch_ty, b_l1_ty, c_acc_ty])
    k_ctok = Kernel("gqp_c_tok_major", obj, [c_acc_ty, c_out_ty])
    k_dq0 = Kernel("gqd_entry_k0", obj, [band_ty, scratch_ty])
    k_dq1 = Kernel("gqd_entry_k1", obj, [band_ty, scratch_ty])

    # A (weights): 1 band FIFO per row, forwarded through memtile to all 8 columns
    a_l3l2 = [ObjectFifo(band_ty, name=f"A_L3L2_{r}", depth=2) for r in range(N_AIE_ROWS)]
    a_l2l1 = [
        a_l3l2[r].cons().forward(obj_type=band_ty, name=f"A_L2L1_{r}", depth=2, placement=Tile(r, 1))
        for r in range(N_AIE_ROWS)
    ]

    # B (activations): 1 bfp16ebs8 FIFO per column, forwarded through memtile to 4 rows
    b_l3l2 = [ObjectFifo(b_l1_ty, name=f"B_L3L2_{c}", depth=2) for c in range(N_AIE_COLS)]
    b_l2l1 = [
        b_l3l2[c].cons().forward(obj_type=b_l1_ty, name=f"B_L2L1_{c}", depth=2, placement=Tile(c, 1))
        for c in range(N_AIE_COLS)
    ]

    # C (output): 4 rows join per column in memtile
    c_l2l3 = []
    c_l1l2 = [[None] * N_AIE_COLS for _ in range(N_AIE_ROWS)]
    for c in range(N_AIE_COLS):
        f = ObjectFifo(c_l2_ty, name=f"C_L2L3_{c}", depth=2)
        c_l2l3.append(f)
        parts = f.prod().join(
            [M_TILE * TILE_N * r for r in range(N_AIE_ROWS)],
            placement=Tile(c, 1),
            obj_types=[c_out_ty] * N_AIE_ROWS,
            names=[f"C_L1L2_{c}_{r}" for r in range(N_AIE_ROWS)],
            depths=[1] * N_AIE_ROWS,
        )
        for r in range(N_AIE_ROWS):
            c_l1l2[r][c] = parts[r]

    # Per-core RTP buffers (zero-initialized so the xclbin is shape-independent;
    # SequentialPlacer places each GlobalBuffer on the Worker tile that receives it)
    rtp_bufs = [
        [
            GlobalBuffer(
                rtp_ty,
                initial_value=np.zeros(2, dtype=np.int32),
                name=f"rtp_{r}_{c}",
                use_write_rtp=True,
            )
            for c in range(N_AIE_COLS)
        ]
        for r in range(N_AIE_ROWS)
    ]

    def core_fn(in_a, in_b, out_c, zero, mm, ctok, dq0, dq1, my_rtp):
        ascr = LocalBuffer(scratch_ty)
        cacc = LocalBuffer(c_acc_ty)
        zero(cacc)
        # Acquire the first weight band before reading RTP so the host RTP writes have completed.
        band = in_a.acquire(1)
        n_bandgroups = my_rtp[1]
        dq0(band, ascr)
        b0 = in_b.acquire(1)
        mm(ascr, b0, cacc)
        in_b.release(1)
        dq1(band, ascr)
        b1 = in_b.acquire(1)
        mm(ascr, b1, cacc)
        in_b.release(1)
        in_a.release(1)
        for _ in range_(n_bandgroups - 1):
            band = in_a.acquire(1)
            dq0(band, ascr)
            b0 = in_b.acquire(1)
            mm(ascr, b0, cacc)
            in_b.release(1)
            dq1(band, ascr)
            b1 = in_b.acquire(1)
            mm(ascr, b1, cacc)
            in_b.release(1)
            in_a.release(1)
        elem_c = out_c.acquire(1)
        ctok(cacc, elem_c)
        out_c.release(1)

    workers = []
    for r in range(N_AIE_ROWS):
        for c in range(N_AIE_COLS):
            workers.append(
                Worker(
                    core_fn,
                    fn_args=[
                        a_l2l1[r].cons(),
                        b_l2l1[c].cons(),
                        c_l1l2[r][c].prod(),
                        k_zero,
                        k_mm,
                        k_ctok,
                        k_dq0,
                        k_dq1,
                        rtp_bufs[r][c],
                    ],
                    placement=Tile(c, 2 + r),
                    stack_size=0x1000,
                )
            )

    row_k_bytes = nbg * BAND_BYTES
    band_idx_stride = N_AIE_ROWS * row_k_bytes

    def a_tap(row: int, rbg: int) -> TensorAccessPattern:
        off = w_offset + row * row_k_bytes + rbg * band_idx_stride
        return TensorAccessPattern((1, w_bo_bytes), off, [1, 1, 1, row_k_bytes], [0, 0, 0, 1])

    teb = K_TILE * TILE_N * 9 // 8  # 4608 B
    kb = k // K_TILE
    nb = T // TILE_N                # 8

    def b_tap(col: int) -> TensorAccessPattern:
        off = col * teb
        return TensorAccessPattern((1, k * T * 9 // 8), off, [1, kb, 8, teb // 8], [0, nb * teb, teb // 8, 1])

    def c_tap(rbg: int, col: int) -> TensorAccessPattern:
        off = (col * TILE_N) * n_weight + rbg * M_TILE * N_AIE_ROWS
        return TensorAccessPattern((1, n_weight * T), off, [1, N_AIE_ROWS, TILE_N, M_TILE], [0, M_TILE, n_weight, 1])

    def write_all_rtps(bufs, t_val, nbg_val):
        for r in range(N_AIE_ROWS):
            for c in range(N_AIE_COLS):
                bufs[r][c][0] = t_val
                bufs[r][c][1] = nbg_val

    a_prods = [a_l3l2[r].prod() for r in range(N_AIE_ROWS)]
    b_prods = [b_l3l2[c].prod() for c in range(N_AIE_COLS)]
    c_conss = [c_l2l3[c].cons() for c in range(N_AIE_COLS)]

    rt = Runtime()
    with rt.sequence(w_ty, x_ty, y_ty) as (a_w, a_x, c_y):
        rt.start(*workers)
        rt.inline_ops(write_all_rtps, [rtp_bufs, t_tiles, nbg])
        for rbg in range(nrb):
            tg = rt.task_group()
            for r in range(N_AIE_ROWS):
                rt.fill(a_prods[r], a_w, tap=a_tap(r, rbg), task_group=tg, placement=Tile(r, 0))
            for c in range(N_AIE_COLS):
                rt.fill(b_prods[c], a_x, tap=b_tap(c), task_group=tg, placement=Tile(c, 0))
            for c in range(N_AIE_COLS):
                rt.drain(c_conss[c], c_y, tap=c_tap(rbg, c), task_group=tg, wait=True, placement=Tile(c, 0))
            rt.finish_task_group(tg)

    program = Program(NPU2(), rt)
    return program.resolve_program(SequentialPlacer())


def main():
    n_weight = int(os.environ.get("GQP_N", sys.argv[1] if len(sys.argv) > 1 else 34816))
    k = int(os.environ.get("GQP_K", sys.argv[2] if len(sys.argv) > 2 else 5120))
    w_offset = int(os.environ.get("GQP_W_OFFSET", sys.argv[3] if len(sys.argv) > 3 else 0))
    w_bo_bytes = int(os.environ.get("GQP_W_BO_BYTES", sys.argv[4] if len(sys.argv) > 4 else (w_offset + n_weight * k // 8192 * T2_CHUNK_BYTES)))
    print(build_mlir(n_weight, k, w_offset, w_bo_bytes))


if __name__ == "__main__":
    main()
