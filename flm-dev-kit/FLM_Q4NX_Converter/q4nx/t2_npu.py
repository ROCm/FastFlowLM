# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""PrismML PQ2_0 (2-bit ternary) GGUF -> NPU t2 chunk layout and streaming Q4NX writer.

One t2 chunk = 32 rows x 256 columns = 2,176 bytes (gemv_t2.h / gemm_q4_dequant.h):
    bytes 0..127     bf16 scales [2][32]: group g = k // 128, row r in 0..31
                     (GGUF fp16 scale rounded to nearest-even bf16)
    bytes 128..2175  2,048 bytes of 2-bit ternary codes in {0, 1, 2} (value = s * (code - 1)):
                     byte 128 + k * 8 + p  (k in 0..255, p in 0..7) holds
                     code(row = 8 * j + p, col = k) in bits 2*j .. 2*j+1  (j in 0..3).

Chunks are emitted in std_perm 64-row band order: for each 64-row band and each 256-col tile,
the top 32-row chunk followed by the bottom 32-row chunk. Both the decode layer kernel and the
block-prefill GEMM stream this exact layout directly from DDR.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import mmap
import os
import re
import struct
from typing import Dict, Iterator, List, Tuple

import numpy as np

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_BF16 = 30
GGML_TYPE_PQ2_0 = 142

PQ2_GROUP = 128
PQ2_GROUP_BYTES = 34
ROWS_PER_CHUNK = 32
COLS_PER_CHUNK = 256
T2_CHUNK_BYTES = 2176
CHUNK_ROWS = 2048
T2_AB_PLANES = 8

_GGUF_SCALAR_FORMATS = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<B", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


@dataclass
class _GgufField:
    name: str
    value: object

    def contents(self):
        return self.value

    @property
    def parts(self):
        if isinstance(self.value, str):
            return [self.value.encode("utf-8")]
        return [self.value]

    @property
    def data(self):
        if isinstance(self.value, list):
            return self.value
        return [0]


@dataclass
class _GgufTensorEntry:
    name: str
    dims: Tuple[int, ...]   # GGUF fastest-first order
    tensor_type: int
    offset: int             # relative to data_base
    nbytes: int
    shape: np.ndarray       # compatibility with gguf.GGUFReader (fastest-first)
    data: np.ndarray | None = None


def _gguf_tensor_nbytes(tensor_type: int, dims: Tuple[int, ...]) -> int:
    ne = 1
    for d in dims:
        ne *= int(d)
    if tensor_type == GGML_TYPE_F32:
        return ne * 4
    if tensor_type in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return ne * 2
    if tensor_type == GGML_TYPE_Q4_0:
        if dims[0] % 32 != 0:
            raise ValueError(f"Q4_0 fastest dim {dims[0]} not divisible by 32")
        return (ne // 32) * 18
    if tensor_type == GGML_TYPE_PQ2_0:
        if dims[0] % PQ2_GROUP != 0:
            raise ValueError(f"PQ2_0 fastest dim {dims[0]} not divisible by {PQ2_GROUP}")
        return (ne // PQ2_GROUP) * PQ2_GROUP_BYTES
    raise ValueError(f"Unsupported GGUF tensor type {tensor_type}")


class Pq2GgufReader:
    """Lightweight mmap-backed GGUF v3 reader supporting PrismML PQ2_0 (GGML type 142)."""

    def __init__(self, path: str):
        self.path = path
        self._fh = open(path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.fields: Dict[str, _GgufField] = {}
        self.tensors: List[_GgufTensorEntry] = []
        self._tensor_map: Dict[str, _GgufTensorEntry] = {}
        self.data_base: int = 0
        self._parse()

    def close(self):
        self._tensor_map.clear()
        self.tensors.clear()
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _parse(self):
        mm = self._mm
        if mm[:4] != b"GGUF":
            raise ValueError(f"{self.path}: invalid GGUF magic {mm[:4]!r}")
        pos = 4
        version, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, pos)
        pos += 20
        if version not in (2, 3):
            raise ValueError(f"{self.path}: unsupported GGUF version {version}")

        def read_str() -> str:
            nonlocal pos
            n = struct.unpack_from("<Q", mm, pos)[0]
            pos += 8
            s = mm[pos : pos + n].decode("utf-8", "replace")
            pos += n
            return s

        def read_val(vtype: int, keep_large_array: bool = True):
            nonlocal pos
            if vtype == 8:
                return read_str()
            if vtype in _GGUF_SCALAR_FORMATS:
                fmt, sz = _GGUF_SCALAR_FORMATS[vtype]
                val = struct.unpack_from(fmt, mm, pos)[0]
                pos += sz
                return bool(val) if vtype == 7 else val
            if vtype == 9:
                etype, count = struct.unpack_from("<IQ", mm, pos)
                pos += 12
                if etype in _GGUF_SCALAR_FORMATS:
                    fmt, sz = _GGUF_SCALAR_FORMATS[etype]
                    byte_len = count * sz
                    if keep_large_array or count <= 65536:
                        dt = np.dtype(fmt)
                        arr = np.frombuffer(mm, dtype=dt, count=count, offset=pos).copy()
                        pos += byte_len
                        return arr.tolist() if count <= 65536 else arr
                    pos += byte_len
                    return None
                if etype == 8:
                    if keep_large_array and count <= 4096:
                        return [read_str() for _ in range(count)]
                    for _ in range(count):
                        n = struct.unpack_from("<Q", mm, pos)[0]
                        pos += 8 + n
                    return None
                raise ValueError(f"{self.path}: unsupported GGUF array element type {etype}")
            raise ValueError(f"{self.path}: unsupported GGUF metadata value type {vtype}")

        for _ in range(n_kv):
            key = read_str()
            vtype = struct.unpack_from("<I", mm, pos)[0]
            pos += 4
            keep = not key.startswith("tokenizer.ggml.") or key in (
                "tokenizer.ggml.model",
                "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id",
                "tokenizer.ggml.unknown_token_id",
                "tokenizer.ggml.padding_token_id",
                "tokenizer.ggml.add_bos_token",
                "tokenizer.ggml.pre",
            )
            val = read_val(vtype, keep_large_array=keep)
            self.fields[key] = _GgufField(key, val)

        raw_entries = []
        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack_from("<I", mm, pos)[0]
            pos += 4
            dims = struct.unpack_from(f"<{nd}Q", mm, pos)
            pos += 8 * nd
            ttype, offset = struct.unpack_from("<IQ", mm, pos)
            pos += 12
            raw_entries.append((name, tuple(int(d) for d in dims), int(ttype), int(offset)))

        align = int(self.fields["general.alignment"].contents()) if "general.alignment" in self.fields else 32
        self.data_base = ((pos + align - 1) // align) * align

        for name, dims, ttype, offset in raw_entries:
            nbytes = _gguf_tensor_nbytes(ttype, dims)
            if self.data_base + offset + nbytes > len(mm):
                raise ValueError(f"{self.path}: tensor {name} exceeds file bounds")
            entry = _GgufTensorEntry(
                name=name,
                dims=dims,
                tensor_type=ttype,
                offset=offset,
                nbytes=nbytes,
                shape=np.array(dims, dtype=np.int64),
            )
            self.tensors.append(entry)
            self._tensor_map[name] = entry

    def get_entry(self, name: str) -> _GgufTensorEntry:
        return self._tensor_map[name]

    def raw_bytes(self, name: str) -> bytes:
        e = self._tensor_map[name]
        start = self.data_base + e.offset
        return bytes(self._mm[start : start + e.nbytes])

    def read_f32(self, name: str) -> np.ndarray:
        e = self._tensor_map[name]
        start = self.data_base + e.offset
        if e.tensor_type == GGML_TYPE_F32:
            arr = np.frombuffer(self._mm, dtype="<f4", count=e.nbytes // 4, offset=start).copy()
        elif e.tensor_type == GGML_TYPE_F16:
            arr = np.frombuffer(self._mm, dtype="<f2", count=e.nbytes // 2, offset=start).astype(np.float32)
        elif e.tensor_type == GGML_TYPE_BF16:
            u16 = np.frombuffer(self._mm, dtype="<u2", count=e.nbytes // 2, offset=start)
            arr = (u16.astype(np.uint32) << np.uint32(16)).view("<f4").copy()
        else:
            raise ValueError(f"{name}: expected float tensor, got type {e.tensor_type}")
        shape = tuple(reversed(e.dims))
        return arr.reshape(shape)

    def read_pq2_rows(self, name: str) -> np.ndarray:
        """Return uint8 [rows, cols // 128 * 34] copy of a 2-D PQ2_0 tensor."""
        e = self._tensor_map[name]
        if e.tensor_type != GGML_TYPE_PQ2_0 or len(e.dims) != 2:
            raise ValueError(f"{name}: expected 2-D PQ2_0 tensor, got type={e.tensor_type} dims={e.dims}")
        cols, rows = e.dims
        row_bytes = (cols // PQ2_GROUP) * PQ2_GROUP_BYTES
        start = self.data_base + e.offset
        return np.frombuffer(self._mm, dtype=np.uint8, count=rows * row_bytes, offset=start).reshape(rows, row_bytes).copy()


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round finite float32 values to nearest-even bfloat16 bit patterns (little-endian uint16)."""
    arr = np.ascontiguousarray(x, dtype="<f4")
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite float encountered during BF16 conversion")
    u = arr.view("<u4")
    odd = (u >> np.uint32(16)) & np.uint32(1)
    return ((u + np.uint32(0x7FFF) + odd) >> np.uint32(16)).astype("<u2")


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Widen bfloat16 bit patterns (uint16) to float32."""
    return (np.asarray(u16, dtype="<u2").astype("<u4") << np.uint32(16)).view("<f4")


def extract_prism_hadamard_signs(reader: Pq2GgufReader, hidden: int = 5120, og: int = 6144, ffn: int = 17408):
    """Validate and extract PrismML Hadamard sign vectors (hidden, og, ffn) as int8 arrays in {-1, +1}."""
    if "prism.hadamard.block_size" not in reader.fields:
        raise ValueError("GGUF is missing prism.hadamard.block_size")
    block = int(reader.fields["prism.hadamard.block_size"].contents())
    if block != 1024:
        raise ValueError(f"Unsupported prism.hadamard.block_size {block} (expected 1024)")
    mode_field = reader.fields.get("prism.hadamard.sign_mode")
    if mode_field is not None and str(mode_field.contents()) != "explicit":
        raise ValueError(f"Unsupported prism.hadamard.sign_mode {mode_field.contents()!r}")
    gdn_grouped = reader.fields.get("prism.hadamard.gdn_v_grouped")
    if gdn_grouped is None or not bool(gdn_grouped.contents()):
        raise ValueError("Expected prism.hadamard.gdn_v_grouped == true")

    widths = [int(w) for w in reader.fields["prism.hadamard.sign_widths"].contents()]
    values = np.asarray(reader.fields["prism.hadamard.sign_values"].contents(), dtype=np.int32)
    if not np.all((values == 1) | (values == -1)):
        raise ValueError("prism.hadamard.sign_values contains values other than +-1")

    by_width: Dict[int, np.ndarray] = {}
    off = 0
    for w in widths:
        if off + w > values.size or w % block != 0:
            raise ValueError(f"Invalid prism.hadamard sign width {w}")
        by_width[w] = values[off : off + w].astype(np.int8)
        off += w
    if off != values.size:
        raise ValueError(f"prism.hadamard.sign_values length mismatch ({values.size} vs {off})")
    for expected in (hidden, og, ffn):
        if expected not in by_width:
            raise ValueError(f"prism.hadamard.sign_widths missing expected width {expected} (got {widths})")
    return by_width[hidden], by_width[og], by_width[ffn]


def untile_v_heads(arr: np.ndarray, v0: int, kheads: int = 16, vperk: int = 3, vdim: int = 128) -> np.ndarray:
    """Undo GGUF tiled linear-attention value-head order [vperk, kheads, vdim] -> [kheads, vperk, vdim] along axis 0."""
    tail = arr[v0:]
    expected = kheads * vperk * vdim
    if tail.shape[0] != expected:
        raise ValueError(f"Expected {expected} tail rows from v0={v0}, got {tail.shape[0]}")
    rest = tail.shape[1:]
    grouped = tail.reshape(vperk, kheads, vdim, *rest).transpose(1, 0, 2, *range(3, 3 + len(rest))).reshape(expected, *rest)
    if v0 == 0:
        return np.ascontiguousarray(grouped)
    return np.ascontiguousarray(np.concatenate([arr[:v0], grouped], axis=0))


def split_q_and_gate(raw_q: np.ndarray, head_dim: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """Split GGUF interleaved [q_h | gate_h] per head into contiguous (q, gate) row matrices."""
    rows, row_bytes = raw_q.shape
    if rows % (2 * head_dim) != 0:
        raise ValueError(f"attn_q rows {rows} not divisible by 2 * head_dim ({2 * head_dim})")
    heads = rows // (2 * head_dim)
    view = raw_q.reshape(heads, 2, head_dim, row_bytes)
    return (
        np.ascontiguousarray(view[:, 0].reshape(heads * head_dim, row_bytes)),
        np.ascontiguousarray(view[:, 1].reshape(heads * head_dim, row_bytes)),
    )


def _pack_t2_blocks_from_scales_codes(scales_bf16: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Pack bf16 scales [rows, K // 128] (uint16) and ternary codes [rows, K] ({0, 1, 2} uint8)
    into std_perm 64-row band order uint8 [rows // 32 * K // 256, 2176]."""
    rows, cols = codes.shape
    if rows % (2 * ROWS_PER_CHUNK) != 0 or cols % COLS_PER_CHUNK != 0:
        raise ValueError(f"Invalid t2 matrix shape ({rows}, {cols})")
    rb = rows // ROWS_PER_CHUNK
    cb = cols // COLS_PER_CHUNK

    sc = scales_bf16.reshape(rb, ROWS_PER_CHUNK, cb, 2).transpose(0, 2, 3, 1)
    scale_bytes = np.ascontiguousarray(sc, dtype="<u2").view(np.uint8).reshape(rb, cb, 128)

    c = codes.reshape(rb, 4, 8, cb, COLS_PER_CHUNK).transpose(0, 3, 4, 2, 1)
    code_bytes = (
        c[..., 0]
        | (c[..., 1] << np.uint8(2))
        | (c[..., 2] << np.uint8(4))
        | (c[..., 3] << np.uint8(6))
    ).reshape(rb, cb, 2048)

    blocks = np.concatenate([scale_bytes, code_bytes], axis=-1)
    pairs = blocks.reshape(rb // 2, 2, cb, T2_CHUNK_BYTES).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(pairs.reshape(rb * cb, T2_CHUNK_BYTES))


def pack_pq2_to_t2(raw: np.ndarray, name: str, row_signs: np.ndarray | None = None) -> np.ndarray:
    """Pack raw GGUF PQ2_0 rows uint8 [rows, K // 128 * 34] -> uint8 [blocks, 2176] in std_perm band order."""
    rows, row_bytes = raw.shape
    if row_bytes % PQ2_GROUP_BYTES != 0:
        raise ValueError(f"{name}: row_bytes {row_bytes} not a multiple of {PQ2_GROUP_BYTES}")
    groups = row_bytes // PQ2_GROUP_BYTES
    cols = groups * PQ2_GROUP
    if rows % (2 * ROWS_PER_CHUNK) != 0 or cols % COLS_PER_CHUNK != 0:
        raise ValueError(f"{name}: shape ({rows}, {cols}) not divisible by (64, 256)")
    if row_signs is not None and row_signs.shape != (rows,):
        raise ValueError(f"{name}: row_signs shape {row_signs.shape} != ({rows},)")

    col_blocks = cols // COLS_PER_CHUNK
    out = np.empty((rows // ROWS_PER_CHUNK * col_blocks, T2_CHUNK_BYTES), dtype=np.uint8)
    for start in range(0, rows, CHUNK_ROWS):
        stop = min(start + CHUNK_ROWS, rows)
        sl = raw[start:stop].reshape(stop - start, groups, PQ2_GROUP_BYTES)
        scales_f32 = np.ascontiguousarray(sl[:, :, :2]).view("<f2")[..., 0].astype(np.float32)
        if not np.isfinite(scales_f32).all():
            raise ValueError(f"{name}: non-finite PQ2_0 scale in rows {start}..{stop}")
        scales_bf16 = f32_to_bf16_u16(scales_f32)

        q = sl[:, :, 2:]  # [chunk_rows, groups, 32]
        codes = np.empty((stop - start, groups, 32, 4), dtype=np.uint8)
        codes[..., 0] = q & np.uint8(3)
        codes[..., 1] = (q >> np.uint8(2)) & np.uint8(3)
        codes[..., 2] = (q >> np.uint8(4)) & np.uint8(3)
        codes[..., 3] = (q >> np.uint8(6)) & np.uint8(3)
        if (codes == 3).any():
            raise ValueError(f"{name}: invalid PQ2_0 code 3 in rows {start}..{stop}")
        codes = codes.reshape(stop - start, cols)

        if row_signs is not None:
            neg = row_signs[start:stop] < 0
            if neg.any():
                codes[neg] = np.uint8(2) - codes[neg]

        first = (start // ROWS_PER_CHUNK) * col_blocks
        nblocks = ((stop - start) // ROWS_PER_CHUNK) * col_blocks
        out[first : first + nblocks] = _pack_t2_blocks_from_scales_codes(scales_bf16, codes)
    return out


def fwht_1024_rows_f32(x: np.ndarray) -> np.ndarray:
    """Normalized Sylvester Walsh-Hadamard transform (block 1024, * 1/32) along axis -1 in float32."""
    w = np.ascontiguousarray(x, dtype=np.float32).copy()
    rows, cols = w.shape
    if cols % 1024 != 0:
        raise ValueError(f"FWHT width {cols} not divisible by 1024")
    v = w.reshape(rows, cols // 1024, 1024)
    h = 1
    while h < 1024:
        pairs = v.reshape(rows, cols // 1024, 1024 // (2 * h), 2, h)
        a = pairs[..., 0, :].copy()
        b = pairs[..., 1, :].copy()
        pairs[..., 0, :] = a + b
        pairs[..., 1, :] = a - b
        h <<= 1
    v *= np.float32(1.0 / 32.0)
    return w


def pack_t2ab(alpha_f32: np.ndarray, beta_f32: np.ndarray, planes: int = T2_AB_PLANES) -> np.ndarray:
    """Encode sign-folded untiled F32 alpha [lanes, hid] and beta [lanes, hid] into `planes`
    greedy residual ternary t2 planes in Hadamard space (matching block-prefill qkv|z|t2ab)."""
    lanes, hid = alpha_f32.shape
    if beta_f32.shape != (lanes, hid):
        raise ValueError(f"alpha/beta shape mismatch: {alpha_f32.shape} vs {beta_f32.shape}")
    total_rows = 2 * lanes * planes
    if total_rows % 64 != 0 or hid % 1024 != 0:
        raise ValueError(f"Invalid t2ab dimensions: lanes={lanes}, planes={planes}, hid={hid}")

    w = fwht_1024_rows_f32(np.concatenate([alpha_f32, beta_f32], axis=0))  # [2*lanes, hid]
    ng = hid // PQ2_GROUP
    res = w.reshape(2 * lanes, ng, PQ2_GROUP).astype(np.float64)

    scales = np.zeros((total_rows, ng), dtype="<u2")
    codes = np.ones((total_rows, hid), dtype=np.uint8)

    for p in range(planes):
        mx = np.max(np.abs(res), axis=-1)  # [2*lanes, ng]
        s0_u16 = f32_to_bf16_u16((mx / 1.5).astype(np.float32))
        s0 = bf16_u16_to_f32(s0_u16).astype(np.float64)
        active = s0 > 0.0
        safe_s0 = np.where(active, s0, 1.0)
        q = np.where(active[..., None], np.clip(np.rint(res / safe_s0[..., None]), -1.0, 1.0), 0.0)
        num = np.sum(q * res, axis=-1)
        den = np.sum(q * q, axis=-1)
        sb_f32 = np.where((den > 0.0) & active, num / np.where(den > 0.0, den, 1.0), 0.0).astype(np.float32)
        sb_u16 = f32_to_bf16_u16(sb_f32)
        s = bf16_u16_to_f32(sb_u16).astype(np.float64)

        row_slice = slice(p * 2 * lanes, (p + 1) * 2 * lanes)
        scales[row_slice] = sb_u16
        codes[row_slice] = (q.astype(np.int8) + np.int8(1)).astype(np.uint8).reshape(2 * lanes, hid)
        res -= q * s[..., None]

    return _pack_t2_blocks_from_scales_codes(scales, codes)


def _tensor_specs_bonsai27b(num_layers: int = 64) -> List[Tuple[str, str, List[int], int]]:
    """Return ordered list of (q4nx_name, safetensors_dtype, shape, nbytes) for Bonsai-2.5-27B."""
    specs: List[Tuple[str, str, List[int], int]] = [
        ("model.hadamard.hidden_signs", "I8", [5120], 5120),
        ("model.hadamard.og_signs", "I8", [6144], 6144),
        ("model.hadamard.ffn_signs", "I8", [17408], 17408),
        ("model.embed_tokens.pq2_0", "I8", [248320, 1360], 248320 * 1360),
        ("model.norm.weight", "BF16", [5120], 5120 * 2),
        ("lm_head.weight", "I8", [155200, T2_CHUNK_BYTES], 155200 * T2_CHUNK_BYTES),
    ]
    for l in range(num_layers):
        pre = f"model.layers.{l}."
        specs.append((pre + "input_layernorm.weight", "BF16", [5120], 5120 * 2))
        specs.append((pre + "post_attention_layernorm.weight", "BF16", [5120], 5120 * 2))
        specs.append((pre + "mlp.up_proj.weight", "I8", [10880, T2_CHUNK_BYTES], 10880 * T2_CHUNK_BYTES))
        specs.append((pre + "mlp.gate_proj.weight", "I8", [10880, T2_CHUNK_BYTES], 10880 * T2_CHUNK_BYTES))
        specs.append((pre + "mlp.down_proj.weight", "I8", [10880, T2_CHUNK_BYTES], 10880 * T2_CHUNK_BYTES))
        if l % 4 != 3:
            specs.append((pre + "linear_attn.qkv_proj.weight", "I8", [6400, T2_CHUNK_BYTES], 6400 * T2_CHUNK_BYTES))
            specs.append((pre + "linear_attn.z_proj.weight", "I8", [3840, T2_CHUNK_BYTES], 3840 * T2_CHUNK_BYTES))
            specs.append((pre + "linear_attn.ssm_out_proj.weight", "I8", [3840, T2_CHUNK_BYTES], 3840 * T2_CHUNK_BYTES))
            specs.append((pre + "linear_attn.ssm_alpha_proj.weight", "BF16", [5120, 64], 5120 * 64 * 2))
            specs.append((pre + "linear_attn.ssm_beta_proj.weight", "BF16", [5120, 64], 5120 * 64 * 2))
            specs.append((pre + "linear_attn.ssm_ab.t2", "I8", [480, T2_CHUNK_BYTES], 480 * T2_CHUNK_BYTES))
            specs.append((pre + "linear_attn.ssm_conv1d.weight", "BF16", [4, 10240], 4 * 10240 * 2))
            specs.append((pre + "linear_attn.ssm_norm.weight", "BF16", [128], 128 * 2))
            specs.append((pre + "linear_attn.ssm_a", "F32", [48], 48 * 4))
            specs.append((pre + "linear_attn.ssm_dt.bias", "F32", [48], 48 * 4))
        else:
            specs.append((pre + "self_attn.q_proj.weight", "I8", [3840, T2_CHUNK_BYTES], 3840 * T2_CHUNK_BYTES))
            specs.append((pre + "self_attn.gate_proj.weight", "I8", [3840, T2_CHUNK_BYTES], 3840 * T2_CHUNK_BYTES))
            specs.append((pre + "self_attn.k_proj.weight", "I8", [640, T2_CHUNK_BYTES], 640 * T2_CHUNK_BYTES))
            specs.append((pre + "self_attn.v_proj.weight", "I8", [640, T2_CHUNK_BYTES], 640 * T2_CHUNK_BYTES))
            specs.append((pre + "self_attn.o_proj.weight", "I8", [3840, T2_CHUNK_BYTES], 3840 * T2_CHUNK_BYTES))
            specs.append((pre + "self_attn.q_norm.weight", "BF16", [256], 256 * 2))
            specs.append((pre + "self_attn.k_norm.weight", "BF16", [256], 256 * 2))
    return specs


def _iter_bonsai27b_tensors(reader: Pq2GgufReader) -> Iterator[Tuple[str, bytes]]:
    """Yield (q4nx_name, raw_bytes) in the exact order of _tensor_specs_bonsai27b()."""
    hidden_signs, og_signs, ffn_signs = extract_prism_hadamard_signs(reader)
    hidden_f32 = hidden_signs.astype(np.float32)

    yield "model.hadamard.hidden_signs", hidden_signs.tobytes()
    yield "model.hadamard.og_signs", og_signs.tobytes()
    yield "model.hadamard.ffn_signs", ffn_signs.tobytes()

    emb_raw = reader.read_pq2_rows("token_embd.weight")
    if emb_raw.shape != (248320, 1360):
        raise ValueError(f"token_embd.weight: unexpected shape {emb_raw.shape}")
    yield "model.embed_tokens.pq2_0", emb_raw.tobytes()

    out_norm = reader.read_f32("output_norm.weight") * hidden_f32
    yield "model.norm.weight", f32_to_bf16_u16(out_norm).tobytes()

    lm_raw = reader.read_pq2_rows("output.weight")
    if lm_raw.shape != (248320, 1360):
        raise ValueError(f"output.weight: unexpected shape {lm_raw.shape}")
    yield "lm_head.weight", pack_pq2_to_t2(lm_raw, "output.weight").tobytes()

    for l in range(64):
        bp = f"blk.{l}."
        pre = f"model.layers.{l}."
        if l % 8 == 0:
            print(f"[INFO] Packing Bonsai-2.5-27B layers {l}..{min(l + 7, 63)}...")

        yield pre + "input_layernorm.weight", f32_to_bf16_u16(reader.read_f32(bp + "attn_norm.weight") * hidden_f32).tobytes()
        yield pre + "post_attention_layernorm.weight", f32_to_bf16_u16(
            reader.read_f32(bp + "post_attention_norm.weight") * hidden_f32
        ).tobytes()
        yield pre + "mlp.up_proj.weight", pack_pq2_to_t2(
            reader.read_pq2_rows(bp + "ffn_up.weight"), bp + "ffn_up.weight", row_signs=ffn_signs
        ).tobytes()
        yield pre + "mlp.gate_proj.weight", pack_pq2_to_t2(
            reader.read_pq2_rows(bp + "ffn_gate.weight"), bp + "ffn_gate.weight"
        ).tobytes()
        yield pre + "mlp.down_proj.weight", pack_pq2_to_t2(
            reader.read_pq2_rows(bp + "ffn_down.weight"), bp + "ffn_down.weight"
        ).tobytes()

        if l % 4 != 3:
            qkv_raw = untile_v_heads(reader.read_pq2_rows(bp + "attn_qkv.weight"), v0=4096)
            yield pre + "linear_attn.qkv_proj.weight", pack_pq2_to_t2(qkv_raw, bp + "attn_qkv.weight").tobytes()

            z_raw = untile_v_heads(reader.read_pq2_rows(bp + "attn_gate.weight"), v0=0)
            yield pre + "linear_attn.z_proj.weight", pack_pq2_to_t2(z_raw, bp + "attn_gate.weight").tobytes()

            # prism.hadamard.gdn_v_grouped == true: ssm_out columns are already grouped
            yield pre + "linear_attn.ssm_out_proj.weight", pack_pq2_to_t2(
                reader.read_pq2_rows(bp + "ssm_out.weight"), bp + "ssm_out.weight"
            ).tobytes()

            alpha = untile_v_heads(reader.read_f32(bp + "ssm_alpha.weight"), v0=0, vdim=1) * hidden_f32[None, :]
            beta = untile_v_heads(reader.read_f32(bp + "ssm_beta.weight"), v0=0, vdim=1) * hidden_f32[None, :]
            alpha_t = np.zeros((5120, 64), dtype=np.float32)
            alpha_t[:, :48] = alpha.T
            beta_t = np.zeros((5120, 64), dtype=np.float32)
            beta_t[:, :48] = beta.T
            yield pre + "linear_attn.ssm_alpha_proj.weight", f32_to_bf16_u16(alpha_t).tobytes()
            yield pre + "linear_attn.ssm_beta_proj.weight", f32_to_bf16_u16(beta_t).tobytes()
            yield pre + "linear_attn.ssm_ab.t2", pack_t2ab(alpha, beta, planes=T2_AB_PLANES).tobytes()

            conv = untile_v_heads(reader.read_f32(bp + "ssm_conv1d.weight"), v0=4096)  # [10240, 4]
            yield pre + "linear_attn.ssm_conv1d.weight", f32_to_bf16_u16(np.ascontiguousarray(conv.T)).tobytes()
            yield pre + "linear_attn.ssm_norm.weight", f32_to_bf16_u16(reader.read_f32(bp + "ssm_norm.weight")).tobytes()
            yield pre + "linear_attn.ssm_a", np.ascontiguousarray(
                untile_v_heads(reader.read_f32(bp + "ssm_a"), v0=0, vdim=1), dtype="<f4"
            ).tobytes()
            yield pre + "linear_attn.ssm_dt.bias", np.ascontiguousarray(
                untile_v_heads(reader.read_f32(bp + "ssm_dt.bias"), v0=0, vdim=1), dtype="<f4"
            ).tobytes()
        else:
            q_raw, gate_raw = split_q_and_gate(reader.read_pq2_rows(bp + "attn_q.weight"), head_dim=256)
            yield pre + "self_attn.q_proj.weight", pack_pq2_to_t2(q_raw, bp + "attn_q.weight[q]").tobytes()
            yield pre + "self_attn.gate_proj.weight", pack_pq2_to_t2(gate_raw, bp + "attn_q.weight[gate]").tobytes()
            yield pre + "self_attn.k_proj.weight", pack_pq2_to_t2(
                reader.read_pq2_rows(bp + "attn_k.weight"), bp + "attn_k.weight"
            ).tobytes()
            yield pre + "self_attn.v_proj.weight", pack_pq2_to_t2(
                reader.read_pq2_rows(bp + "attn_v.weight"), bp + "attn_v.weight"
            ).tobytes()
            yield pre + "self_attn.o_proj.weight", pack_pq2_to_t2(
                reader.read_pq2_rows(bp + "attn_output.weight"), bp + "attn_output.weight"
            ).tobytes()
            yield pre + "self_attn.q_norm.weight", f32_to_bf16_u16(reader.read_f32(bp + "attn_q_norm.weight")).tobytes()
            yield pre + "self_attn.k_norm.weight", f32_to_bf16_u16(reader.read_f32(bp + "attn_k_norm.weight")).tobytes()


def write_bonsai27b_q4nx(reader: Pq2GgufReader, out_dir: str, filename: str = "model.q4nx") -> str:
    """Stream all Bonsai-2.5-27B tensors from a PQ2_0 GGUF into a spec-compliant safetensors model.q4nx."""
    block_count = int(reader.fields["qwen35.block_count"].contents())
    mtp = int(reader.fields["qwen35.nextn_predict_layers"].contents()) if "qwen35.nextn_predict_layers" in reader.fields else 0
    num_layers = block_count - mtp
    if num_layers != 64:
        raise ValueError(f"Expected 64 decoder layers (block_count - nextn_predict_layers), got {num_layers}")
    if mtp > 0:
        dropped = sum(1 for t in reader.tensors if (m := re.match(r"^blk\.(\d+)\.", t.name)) and int(m.group(1)) >= num_layers)
        print(f"[INFO] Dropping {dropped} MTP tensors (blk.{num_layers}..); converting {num_layers} decoder layers")

    specs = _tensor_specs_bonsai27b(num_layers)
    header: Dict[str, object] = {
        "__metadata__": {
            "format": "pt",
            "model_arch": "bonsai-2.5-27b",
            "quant": "t2",
            "hadamard_block": "1024",
            "ab_planes": str(T2_AB_PLANES),
        }
    }
    offset = 0
    for name, dtype, shape, nbytes in specs:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, filename)
    print(f"[INFO] Streaming {len(specs)} tensors ({offset / (1 << 30):.2f} GiB) to {out_path}...")
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for (spec_name, _, _, spec_nbytes), (got_name, payload) in zip(specs, _iter_bonsai27b_tensors(reader)):
            if got_name != spec_name or len(payload) != spec_nbytes:
                raise RuntimeError(f"Stream mismatch for {spec_name}: got {got_name} ({len(payload)} vs {spec_nbytes})")
            f.write(payload)
    print(f"[INFO] Wrote {out_path} ({os.path.getsize(out_path):,} bytes)")
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Convert PrismML Ternary-Bonsai-2.5-27B PQ2_0 GGUF to model.q4nx")
    ap.add_argument("-i", "--input", required=True, help="Input PQ2_0 GGUF path")
    ap.add_argument("-o", "--output", required=True, help="Output directory (writes model.q4nx)")
    args = ap.parse_args()
    with Pq2GgufReader(args.input) as reader:
        write_bonsai27b_q4nx(reader, args.output)


if __name__ == "__main__":
    main()
