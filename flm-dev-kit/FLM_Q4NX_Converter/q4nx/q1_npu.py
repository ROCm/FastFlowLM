# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""GGUF Q1_0 rows -> the 1-bit NPU block layout read by FLM_Xclbin/Bonsai/decoding/kernels/q1_core.h.

One block = 32 rows x 256 columns = 1152 bytes:
    bytes 0..127    fp16 scales [g][r]: d of row r, columns 128 g .. 128 g + 127 (the GGUF d, unchanged)
    bytes 128..1151 256 little-endian uint32 words, word p * 8 + g * 4 + q,
                    bit 4 i + j = sign of row 8 q + i, column 128 g + 4 p + j (1 = +d)
Blocks are written in the decode layer's DDR order: for each pair of 32-row bands, for each
256-column block, band 0's block then band 1's block.
"""

import numpy as np

Q1_GROUP = 128
Q1_GROUP_BYTES = 18
ROWS_PER_BLOCK = 32
COLS_PER_BLOCK = 256
BLOCK_BYTES = 1152
CHUNK_ROWS = 2048


def check_normal_scales(raw: np.ndarray, name: str):
    """Every fp16 d must be normal (exponent field 1..30): the kernel reads exponent 0 as 2^-15 and has no inf/nan path."""
    groups = raw.reshape(raw.shape[0], -1, Q1_GROUP_BYTES)
    d_bits = np.ascontiguousarray(groups[:, :, 0:2]).view("<u2")[..., 0]
    exponent = (d_bits >> 10) & 0x1F
    bad = (exponent == 0) | (exponent == 31)
    if bad.any():
        row, group = (int(v[0]) for v in np.nonzero(bad))
        raise ValueError(f"{name}: {int(bad.sum())} Q1_0 scales are not normal fp16 (zero, subnormal, inf or nan), "
                         f"first at row {row}, group {group}: 0x{int(d_bits[row, group]):04x}")


def check_bf16_scales(raw: np.ndarray, name: str):
    """Every fp16 d must also be a bf16 number (low 3 mantissa bits 0): the prefill matmul's default build
    (Q1_SCALE_MACS=3) multiplies by d as one bf16 value, so any other d would silently lose accuracy."""
    groups = raw.reshape(raw.shape[0], -1, Q1_GROUP_BYTES)
    d_bits = np.ascontiguousarray(groups[:, :, 0:2]).view("<u2")[..., 0]
    bad = (d_bits & 0x7) != 0
    if bad.any():
        row, group = (int(v[0]) for v in np.nonzero(bad))
        raise ValueError(f"{name}: {int(bad.sum())} Q1_0 scales are not bf16 numbers (low 3 fp16 mantissa bits "
                         f"set), first at row {row}, group {group}: 0x{int(d_bits[row, group]):04x}")


def q1_rows_to_blocks(raw: np.ndarray) -> np.ndarray:
    """raw: uint8 [rows, K / 128 * 18] (rows % 64 == 0, K % 256 == 0) -> uint8 [rows / 32, K / 256, 1152]."""
    rows = raw.shape[0]
    groups = raw.shape[1] // Q1_GROUP_BYTES
    row_blocks = rows // ROWS_PER_BLOCK
    col_blocks = groups // 2
    grouped = raw.reshape(rows, groups, Q1_GROUP_BYTES)

    scales = np.ascontiguousarray(grouped[:, :, 0:2]).view("<u2").reshape(rows, groups)
    scales = scales.reshape(row_blocks, ROWS_PER_BLOCK, col_blocks, 2)
    scales = scales.transpose(0, 2, 3, 1)
    scale_bytes = np.ascontiguousarray(scales).view(np.uint8).reshape(row_blocks, col_blocks, 128)

    signs = np.unpackbits(grouped[:, :, 2:], axis=-1, bitorder="little")
    signs = signs.reshape(row_blocks, 4, 8, col_blocks, 2, 32, 4)
    signs = signs.transpose(0, 3, 5, 4, 1, 2, 6)
    signs = signs.reshape(row_blocks, col_blocks, 256, 32)
    word_bytes = np.packbits(signs, axis=-1, bitorder="little").reshape(row_blocks, col_blocks, 1024)

    return np.concatenate([scale_bytes, word_bytes], axis=-1)


def pair_reorder(blocks: np.ndarray) -> np.ndarray:
    """[row_blocks, col_blocks, 1152] -> [row_blocks * col_blocks, 1152] in DDR order."""
    row_blocks, col_blocks, block_bytes = blocks.shape
    pairs = blocks.reshape(row_blocks // 2, 2, col_blocks, block_bytes)
    return pairs.transpose(0, 2, 1, 3).reshape(row_blocks * col_blocks, block_bytes)


def pack_q1_npu(raw: np.ndarray, padded_rows: int | None = None) -> np.ndarray:
    """GGUF Q1_0 tensor data uint8 [rows, K / 128 * 18] -> uint8 [blocks, 1152] in DDR order.

    padded_rows: extra rows are added with scale 0 and all sign bits 0.
    """
    rows, row_bytes = raw.shape
    if padded_rows is not None and padded_rows > rows:
        raw = np.concatenate([raw, np.zeros((padded_rows - rows, row_bytes), dtype=np.uint8)])
        rows = padded_rows
    groups = row_bytes // Q1_GROUP_BYTES
    assert row_bytes == groups * Q1_GROUP_BYTES and groups % 2 == 0, f"K must be a multiple of 256 (row bytes {row_bytes})"
    assert rows % (2 * ROWS_PER_BLOCK) == 0, f"rows must be a multiple of 64 (got {rows})"

    col_blocks = groups // 2
    out = np.empty((rows // ROWS_PER_BLOCK * col_blocks, BLOCK_BYTES), dtype=np.uint8)
    for start in range(0, rows, CHUNK_ROWS):
        stop = min(start + CHUNK_ROWS, rows)
        blocks = q1_rows_to_blocks(raw[start:stop])
        first = start // ROWS_PER_BLOCK * col_blocks
        out[first:first + blocks.shape[0] * col_blocks] = pair_reorder(blocks)
    return out
