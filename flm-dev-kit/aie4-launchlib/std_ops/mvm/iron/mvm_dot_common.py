# mvm/iron/mvm_dot_common.py -- shared L=1 partition planner for mvm_dot designs.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import sys

FIRST_ROW = 2
CT_S2MM_X, CT_S2MM_W = 0, 1
MT_S2MM_X, MT_S2MM_W = 0, 1
MT_S2MM_OUT = (2, 3, 6, 7)
MT_MM2S_X, MT_MM2S_W, MT_MM2S_OUT = 0, 4, 8


def choose_mvm_plan(name: str, K: int, N: int, out_bf16: bool, x_row_bytes: int):
    """Return (run_cols, run_cores, n_step, w_slots, col_batches) for L=1 projection."""
    if N < 1:
        sys.exit(f"{name}: N {N} must be >= 1")
    if out_bf16 and N % 2 != 0:
        sys.exit(f"{name}: [io].out = 'bf16' requires even N ({N})")
    if x_row_bytes > 32768:
        sys.exit(f"{name}: K {K} ({x_row_bytes} B x row) exceeds 32 KiB core L1 x budget")

    w_bank_cap = 16384 if x_row_bytes <= 16384 else 8192
    w_single_cap = 32768 if x_row_bytes <= 16384 else 16384

    # 1. Single-batch-per-core plan when N is small or uses all 3 columns cleanly
    candidates = sorted(
        [(rc, rk) for rc in (3, 2, 1) for rk in (4, 3, 2, 1)],
        key=lambda t: (t[0] * t[1], t[0]),
        reverse=True,
    )
    min_unit = 2 if out_bf16 else 1
    if N < 12 * min_unit:
        for rc, rk in candidates:
            p = rc * rk
            if N % p != 0:
                continue
            n_step = N // p
            if out_bf16 and n_step % 2 != 0:
                continue
            wb = 2 * n_step * K
            if wb > w_single_cap:
                continue
            if rk > 1 and 2 * rk * wb > 256 * 1024:
                continue
            w_slots = 2 if wb <= w_bank_cap else 1
            col_batches = tuple(1 if c < rc else 0 for c in range(3))
            return rc, rk, n_step, w_slots, col_batches

    # 2. Multi-batch streaming-W plan across up to 3 columns x 4 cores (unbounded N)
    for n_step in (16, 8, 4, 2, 1):
        if out_bf16 and n_step % 2 != 0:
            continue
        if 2 * n_step * K > w_bank_cap:
            continue
        if N % n_step != 0:
            continue
        units = N // n_step
        for rk in (4, 3, 2, 1):
            if units % rk != 0:
                continue
            total_b = units // rk
            rc = min(3, total_b)
            col_b = tuple(total_b // 3 + (1 if c < total_b % 3 else 0) for c in range(3))
            return rc, rk, n_step, 2, col_b

    # 3. Fallback single-batch for wide K where 2 * min_unit * K > w_bank_cap (e.g. K=8192, out=bf16)
    for rc, rk in candidates:
        p = rc * rk
        if N % p != 0:
            continue
        n_step = N // p
        if out_bf16 and n_step % 2 != 0:
            continue
        wb = 2 * n_step * K
        if wb <= w_single_cap and (rk == 1 or rk * wb <= 256 * 1024):
            col_batches = tuple(1 if c < rc else 0 for c in range(3))
            return rc, rk, n_step, 1, col_batches

    sys.exit(f"{name}: cannot partition K={K}, N={N} (out_bf16={out_bf16}) into L1")
