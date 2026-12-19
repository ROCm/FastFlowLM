# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""MiniCPM-V-4.7 q80 prefill overlay, base design: the core programs and memory of all 32 cores. See ../README.md.

No routes, locks (other than the go lock) or DMA chains: the host writes those for each op,
from the standalone designs' own configuration (host/op_configs.hpp).

Core rows 2 and 4 run fused_e.o (the matmul's even core), rows 3 and 5 fused_o.o. The two cores of a
vertical pair read each other's weight buffers, so every core also gets its pair's arena.

    python3 overlay_aie.py base | pm  LAYOUT_JSON      (pm: one pair only, to check program memory)
"""
import json
import sys

import numpy as np
from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
import aie.dialects.aie as aie
from aie.helpers.dialects.scf import _for as range_

COLS = 8
ROWS = 4


def flow_arch(variant, layout):
    with mlir_mod_ctx() as ctx:
        @aie.device(aie.AIEDevice.npu2)
        def device_body():
            arena_ty = np.ndarray[(layout["arena_bytes"],), np.dtype[np.int8]]
            # Upstream mlir-aie takes link_with on the external_func, and a symbol
            # is declared once, so the two objects export two names (kernel/fused.cc).
            fused_args = [arena_ty, arena_ty, T.i32(), T.i32()]
            fused_even = aie.external_func("fused_e", fused_args, link_with="fused_e.o")
            fused_odd = aie.external_func("fused_o", fused_args, link_with="fused_o.o")
            for col in range(COLS):
                aie.tile(col, 0)
                aie.tile(col, 1)

            def used(col, row):
                return variant == "base" or (col == 0 and row in (2, 3))

            arenas = {}
            for col in range(COLS):
                for row in range(2, 2 + ROWS):
                    if used(col, row):
                        tile = aie.tile(col, row)
                        # Pinned: the old allocator put it right after the stack; upstream also
                        # places its own core_data block, so the address must be asked for.
                        arenas[(col, row)] = aie.buffer(tile, arena_ty, name=f"arena_{row}_{col}",
                                                        address=layout["arena_base"])
                        aie.lock(tile, lock_id=layout["op_lock"], init=0)

            def make_core(col, row):
                even = row % 2 == 0
                pair = arenas[(col, row + 1 if even else row - 1)]
                own = arenas[(col, row)]
                fused = fused_even if even else fused_odd

                @aie.core(aie.tile(col, row), stack_size=layout["stack"])
                def core_body():
                    for _ in range_(0xFFFFFFFF):
                        fused(own, pair, row - 2, col & 1)

            for col in range(COLS):
                for row in range(2, 2 + ROWS):
                    if used(col, row):
                        make_core(col, row)

        print(ctx.module)


if __name__ == "__main__":
    flow_arch(sys.argv[1], json.load(open(sys.argv[2])))
