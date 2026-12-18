# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Bonsai-8B prefill overlay, base design: ../prefill_mm's design as it is, with the core program swapped.

Routes, DMA chains, locks and buffers all come from ../prefill_mm/iron unchanged, so after a load the
array is set up for the matmul. Only three things differ, all per core:

  * the core runs fused_e.o / fused_o.o (kernel/fused.cc: matmul + attention + dispatcher) instead of
    dequant_mm_e.o / dequant_mm_o.o, and calls fused_e / fused_o with the matmul kernel's arguments
    plus the dispatcher words, the core row (0..3) and the column parity (the attention's last two);
  * a 16-byte buffer for the dispatcher words, pinned at layout["words"];
  * core lock layout["op_lock"] (the go lock, init 0).

    python3 overlay_aie.py LAYOUT_JSON
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "prefill_mm", "iron"))

import aie.dialects.aie as aie  # noqa: E402
from aie.extras import types as T  # noqa: E402
import dequant_mm_aie as mm_top  # noqa: E402
import dequant_mm_tile as mm_tile  # noqa: E402
from utils import NEW_LINK_API  # noqa: E402

LAYOUT = json.load(open(sys.argv[1]))
WORDS_TY = np.ndarray[(LAYOUT["words_bytes"] // 4,), np.dtype[np.int32]]
original_pair = mm_tile.dequant_mm_tile


def fused_func(mctx, name):
    if name not in mctx.funcs:
        mm_kernel = mctx.funcs["dequant_mm_" + name[-1]]
        args = list(mm_kernel.type.inputs) + [WORDS_TY, T.i32(), T.i32()]
        link = {"link_with": f"{name}.o"} if NEW_LINK_API else {}
        mctx.funcs[name] = aie.external_func(name, args, **link)
    return mctx.funcs[name]


def overlay_core_extras(mctx, t):
    words = aie.buffer(t.tile, WORDS_TY, name=f"ovl_words_{t.row}_{t.col}", address=LAYOUT["words"])
    aie.lock(t.tile, lock_id=LAYOUT["op_lock"], init=0)
    return words


def overlay_pair(tile_e, tile_o, mctx):
    """../prefill_mm's dequant_mm_tile for one core pair, with the core calls routed to `fused`."""
    words_e = overlay_core_extras(mctx, tile_e)
    words_o = overlay_core_extras(mctx, tile_o)
    fused_e = fused_func(mctx, "fused_e")
    fused_o = fused_func(mctx, "fused_o")
    mctx.dequant_mm_e = lambda *mm_args: fused_e(*mm_args, words_e, tile_e.row - 2, tile_e.col & 1)
    mctx.dequant_mm_o = lambda *mm_args: fused_o(*mm_args, words_o, tile_o.row - 2, tile_o.col & 1)
    original_pair(tile_e, tile_o, mctx)


def link_fused(obj_name):
    return {} if NEW_LINK_API else {"link_with": obj_name.replace("dequant_mm_", "fused_")}


mm_tile.core_link_kwargs = link_fused
mm_top.dequant_mm_tile = overlay_pair

if __name__ == "__main__":
    mm_top.flow_arch()
