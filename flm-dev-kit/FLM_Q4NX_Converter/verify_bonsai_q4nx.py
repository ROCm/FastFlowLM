# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Round trip for a Bonsai-8B model.q4nx: decode every tensor back to fp32 and compare it bit for bit with the GGUF.

    python verify_bonsai_q4nx.py --gguf Bonsai-8B-Q1_0.gguf --q4nx <out>/model.q4nx

The 1-bit decoder here is written from the layout description (row, column) -> (block, byte, bit), not as the
inverse of q4nx/q1_npu.py's reshapes. Exit status 0 only if every tensor matches.
"""
import argparse
import json
import sys

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFReader
from safetensors import safe_open

from q4nx.constants import ModelArch, ModelArchConfigs

LM_HEAD_ROWS = 155648
CHUNK_BANDS = 64


def gguf_q1_dequant(raw):
    rows = raw.shape[0]
    groups = raw.reshape(rows, -1, 18)
    d = np.ascontiguousarray(groups[:, :, 0:2]).view(np.float16).astype(np.float32)
    bits = np.unpackbits(groups[:, :, 2:], axis=-1, bitorder="little")
    return (np.where(bits == 1, 1.0, -1.0).astype(np.float32) * d).reshape(rows, -1)


def block_maps():
    """For one 32 x 256 block: byte offset and bit of each (row, column) sign; byte offset of each (row, group) scale."""
    r = np.arange(32)[:, None]
    c = np.arange(256)[None, :]
    g, p, j = c // 128, (c % 128) // 4, c % 4
    q, i = r // 8, r % 8
    word = p * 8 + g * 4 + q
    bit_in_word = 4 * i + j
    sign_byte = 128 + word * 4 + bit_in_word // 8
    sign_bit = bit_in_word % 8
    scale_byte = (np.arange(2)[None, :] * 32 + np.arange(32)[:, None]) * 2
    return sign_byte, sign_bit, scale_byte


def file_block_index(band, col_block, col_blocks):
    return (band // 2) * col_blocks * 2 + col_block * 2 + band % 2


def decode_npu(blobs, rows, cols):
    """uint8 [blocks, 1152] in DDR order -> fp32 [rows, cols]."""
    sign_byte, sign_bit, scale_byte = block_maps()
    col_blocks = cols // 256
    out = np.empty((rows, cols), dtype=np.float32)
    for band0 in range(0, rows // 32, CHUNK_BANDS):
        bands = np.arange(band0, min(band0 + CHUNK_BANDS, rows // 32))
        idx = file_block_index(bands[:, None], np.arange(col_blocks)[None, :], col_blocks)
        blk = blobs[idx]
        signs = (blk[:, :, sign_byte] >> sign_bit) & 1
        lo = blk[:, :, scale_byte].astype(np.uint16)
        hi = blk[:, :, scale_byte + 1].astype(np.uint16)
        d = (lo | (hi << 8)).view(np.float16).astype(np.float32)
        d_per_col = np.repeat(d, 128, axis=-1)
        w = np.where(signs == 1, 1.0, -1.0).astype(np.float32) * d_per_col
        out[bands[0] * 32:(bands[-1] + 1) * 32] = w.transpose(0, 2, 1, 3).reshape(-1, cols)
    return out


def same_bits(a, b):
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--q4nx", required=True)
    a = ap.parse_args()

    name_map = {}
    config = json.load(open("configs/" + ModelArchConfigs[ModelArch.BONSAI_8B]))
    reader = GGUFReader(a.gguf)
    for entry in config["name_map"].values():
        for bid in range(36):
            name_map[entry["gguf_name"].format(bid=bid)] = entry["q4nx_name"].format(bid=bid)

    fails = 0
    seen = set()
    with safe_open(a.q4nx, "pt") as f:
        keys = set(f.keys())
        for t in reader.tensors:
            q_name = name_map[t.name]
            seen.add(q_name)
            stored = f.get_tensor(q_name)
            data = np.asarray(t.data)
            if t.tensor_type == GGMLQuantizationType.F32:
                ok = stored.dtype == torch.bfloat16 and same_bits(stored.to(torch.float32).numpy(), data.astype(np.float32))
                what = f"BF16 {list(stored.shape)}"
            elif t.name == "token_embd.weight":
                raw = stored.view(torch.uint8).numpy()
                ok = stored.dtype == torch.int8 and np.array_equal(raw, data) and same_bits(gguf_q1_dequant(raw), gguf_q1_dequant(data))
                what = f"I8 {list(stored.shape)} (Q1_0 rows)"
            else:
                rows, cols = data.shape[0], data.shape[1] // 18 * 128
                padded = LM_HEAD_ROWS if t.name == "output.weight" else rows
                blobs = stored.view(torch.uint8).numpy()
                ok = stored.dtype == torch.int8 and list(stored.shape) == [padded * cols // 8192, 1152]
                decoded = decode_npu(blobs, padded, cols)
                ok = ok and same_bits(decoded[:rows], gguf_q1_dequant(data))
                if padded > rows:
                    pad = decoded[rows:]
                    ok = ok and bool(np.all(pad.view(np.uint32) == np.float32(-0.0).view(np.uint32)))
                    what = f"I8 {list(stored.shape)} (rows {rows} + {padded - rows} pad rows: scale 0, bits 0)"
                else:
                    what = f"I8 {list(stored.shape)}"
            fails += not ok
            if not ok or t.name.startswith(("blk.0.", "token_embd", "output")):
                print(("PASS " if ok else "FAIL ") + f"{t.name} -> {q_name}: {what}")
        extra = keys - seen
        if extra:
            fails += 1
            print(f"FAIL extra tensors in q4nx: {sorted(extra)[:5]}")
        print(f"{len(seen)} tensors checked, {len(keys)} in q4nx, {fails} failed (blk.1-35 printed only on failure)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
