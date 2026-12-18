# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

from dataclasses import dataclass
from typing import Any, List, Tuple

import numpy as np
import aie.dialects.aie as aie
from aie.dialects.aie import WireBundle, tile


@dataclass
class tile_with_location:
    tile: tile
    row: int
    col: int


class mlir_context:
    def __init__(self):
        self.data_tys = {}
        self.funcs = {}
        self.parameters = {}

    def data_ty(self, name: str, shape: Tuple[int, ...], dtype: Any):
        d_ty = np.ndarray[shape, dtype]
        self.data_tys[name] = d_ty
        setattr(self, name, d_ty)
        return d_ty

    def func(self, name: str, inputs: List[Any], link_with: str = None):
        # Upstream mlir-aie moved link_with from aie.core() to external_func().
        this_func = aie.external_func(name, inputs, link_with = link_with)
        self.funcs[name] = this_func
        setattr(self, name, this_func)
        return this_func

    def parameter(self, name: str, value: Any):
        self.parameters[name] = value
        setattr(self, name, value)
        return value


def generate_tile_map(total_rows: int, total_cols: int):
    shims = [tile_with_location(tile(col, 0), 0, col) for col in range(total_cols)]
    mems = [tile_with_location(tile(col, 1), 1, col) for col in range(total_cols)]
    cores = [
        [tile_with_location(tile(col, row + 2), row + 2, col) for col in range(total_cols)]
        for row in range(total_rows - 2)
    ]
    return shims, mems, cores


def connect_dma(src: tile_with_location, dst: tile_with_location, src_ch: int, dst_ch: int):
    aie.flow(
        source=src.tile, source_bundle=WireBundle.DMA, source_channel=src_ch,
        dest=dst.tile, dest_bundle=WireBundle.DMA, dest_channel=dst_ch,
    )


def lock_acquire(lock: Any, value: int):
    aie.use_lock(lock, aie.LockAction.AcquireGreaterEqual, value=value)


def lock_release(lock: Any, value: int):
    aie.use_lock(lock, aie.LockAction.Release, value=value)