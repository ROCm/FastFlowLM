# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

from dataclasses import dataclass
from typing import Any, List, Tuple

import numpy as np
import aie.dialects.aie as aie


@dataclass
class tile_with_location:
    tile: Any
    row: int
    col: int


class mlir_context:
    def data_ty(self, name: str, shape: List[int], dtype: Any):
        value = np.ndarray[shape, dtype]
        setattr(self, name, value)
        return value

    def func(self, name: str, inputs: List[Any], link_with: str = None):
        # Upstream mlir-aie moved link_with from aie.core() to external_func().
        value = aie.external_func(name, inputs, link_with = link_with)
        setattr(self, name, value)
        return value

    def buffer(
        self,
        name: str,
        tile: tile_with_location,
        dtype: Any,
        use_write_rtp: bool = False,
        use_address: int | None = None,
    ):
        kwargs = {
            "name": name,
            "use_write_rtp": use_write_rtp,
        }
        if use_address is not None:
            kwargs["address"] = use_address
        value = aie.buffer(tile.tile, dtype, **kwargs)
        setattr(self, name, value)
        return value


def generate_tile_map(total_rows: int, total_cols: int) -> Tuple[list, list, list]:
    shim_tiles = []
    mem_tiles = []
    compute_tiles = []
    for col in range(total_cols):
        shim_tiles.append(tile_with_location(aie.tile(col, 0), 0, col))
        mem_tiles.append(tile_with_location(aie.tile(col, 1), 1, col))
    for row in range(total_rows - 2):
        compute_tiles.append([tile_with_location(aie.tile(col, row + 2), row + 2, col) for col in range(total_cols)])
    return shim_tiles, mem_tiles, compute_tiles


def connect_dma(src: tile_with_location, dst: tile_with_location, src_channel: int, dst_channel: int):
    aie.flow(
        source=src.tile,
        source_bundle=aie.WireBundle.DMA,
        source_channel=src_channel,
        dest=dst.tile,
        dest_bundle=aie.WireBundle.DMA,
        dest_channel=dst_channel,
    )


def lock_acquire(lock: Any, value: int):
    aie.use_lock(lock, aie.LockAction.AcquireGreaterEqual, value=value)


def lock_release(lock: Any, value: int):
    aie.use_lock(lock, aie.LockAction.Release, value=value)
