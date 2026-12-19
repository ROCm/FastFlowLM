# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Self-check for the inkling2 converter's low-bit source paths (no model, no NPU).

    python check_inkling2_lowbit.py

Checks the raw IQ2_XXS / Q2_0 tile layout the engine reads (32 rows x 256
columns per tile, the rows' GGUF blocks row after row), the Q2_0 down padding
1152 -> 1280, and the chunked decode with a per-expert scale folded in.
"""
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from gguf import GGMLQuantizationType

from q4nx.models.inkling2 import Inkling2Loop, _IQ2_XXS_BYTES, _Q2_0_BYTES


def fake(name, raw_rows, cols, qtype):
    return SimpleNamespace(name=name, data=raw_rows, shape=(cols, raw_rows.shape[0]), tensor_type=qtype)


def check_tiles(block_bytes, values_per_block, cols, pad_blocks):
    rng = np.random.default_rng(0)
    rows = 64
    nb = cols // values_per_block
    raw = rng.integers(0, 256, (rows, nb * block_bytes), dtype=np.uint8)
    t = Inkling2Loop._raw_tiles(None, fake("t", raw, cols, None), block_bytes, pad_blocks).numpy().view(np.uint8)
    per_tile = 256 // values_per_block
    padded = np.concatenate([raw, np.zeros((rows, pad_blocks * block_bytes), np.uint8)], axis=1)
    tiles = (nb + pad_blocks) // per_tile
    assert t.shape == (rows // 32, tiles, 32 * per_tile * block_bytes), t.shape
    for rb in range(rows // 32):
        for cb in range(tiles):
            want = padded[rb * 32:(rb + 1) * 32, cb * per_tile * block_bytes:(cb + 1) * per_tile * block_bytes].reshape(-1)
            assert np.array_equal(t[rb, cb], want), (rb, cb)
    if pad_blocks:
        last = t[:, -1].reshape(rows // 32, 32, per_tile * block_bytes)
        assert not last[:, :, -pad_blocks * block_bytes:].any(), "pad blocks must be zero"


def check_chunked_scale():
    rows, cols, experts = 96, 64, 3
    w = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols) / 100
    scale = SimpleNamespace(data=np.array([1.0, 0.5, 2.0], np.float32))
    conv = SimpleNamespace(_spill=tempfile.mkdtemp(prefix="inkling2-check-"))
    out = Inkling2Loop._chunked(conv, "x", fake("x", w, cols, GGMLQuantizationType.F32), scale,
                                lambda c: torch.from_numpy(c.reshape(-1, 32, cols).copy()), chunk_rows=32)
    want = w * np.repeat(scale.data, rows // experts)[:, None]
    assert np.allclose(out.numpy().reshape(rows, cols), want)


if __name__ == "__main__":
    check_tiles(_IQ2_XXS_BYTES, 256, 2304, pad_blocks=0)   # gate_up: IQ2_XXS, 256 values per block
    check_tiles(_Q2_0_BYTES, 64, 1152, pad_blocks=2)       # down: Q2_0, 64 values per block, 1152 -> 1280
    check_chunked_scale()
    print("PASS inkling2 low-bit converter checks")
