# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Shared IRON TQ mode: packed tile types, buffers and descriptor geometry.

This is the IRON-side half of the common TQ4/plane4 layer (the kernel half is
``FLM_Xclbin/common/kernel/tq4_aie_common.h``, the host half is
``FLM_DLL/include/tq4/``). It owns everything a model's IRON graph would
otherwise copy from Qwen3.8:

* **mode selection** from the build environment (``TQ4_KV`` / ``PLANE4_KV``
  -> ``base`` / ``v4`` / ``plane4``), with the ``ATTN_G == 1`` guard;
* **geometry**: the packed plane's sizes as a pure function of ``head_dim``,
  ``kv_heads``, ``keys_per_chunk``, ``heads_per_col``, ``rms_slot_bytes`` and
  ``l_tokens`` -- chunk/group/key sizes for the KV replay and per-column
  RoPE pass-buffer offsets;
* **packed tile types**: 4-bit code, word-aligned rms slot, bf16 expansion
  scratch, qk/kv LUT types;
* **buffer factories**: LUT pairs pinned to ``mem_bank`` 0/3 (a
  ``aie::parallel_lookup`` reads both in the same cycle), the CT code/rms/
  scratch pair set and the memtile column code/rms set, all allocated in the
  caller's declaration order so the address layout is unchanged;
* **descriptor helpers**: the 4096+128 chunk split, the per-CU 2048+64 split,
  word-aligned rms runs, the k/v code DMA order and 10-bit dimension splits;
* **lock chains**: the TQ-specific credit pairs/chains, by id and init.

What stays model-specific: the graph itself (tiles, columns, CUs, routing),
the adapter ``tq4_aie.h`` with its geometry constants, the host plane4 layout
and sequence descriptors, the RTP slot/xclbin and the model flags. Nothing
here builds a graph or knows about Qwen3.8.

How a new model enables TQ
--------------------------
1. Describe its packed geometry (one instance per build)::

       geom = TQGeometry(head_dim=cfg.DH, kv_heads=cfg.num_kv_heads,
                         l_tokens=L_TOKENS)

   ``num_cols`` is then ``kv_heads // heads_per_col`` (2 for Qwen3.8's
   256x4, 1 for a 256x2 hybrid such as Qwen4).
2. Select the mode from the build environment and check the ATTN_G guard::

       mode = tq_mode_from_env(ATTN_G)      # raises for TQ + ATTN_G != 1
       if mode.is_tq: ...                    # V4 slot or plane4

3. In the IRON graph use the helpers instead of local magic numbers:
   ``packed_code_ty``/``packed_rms_ty``/``packed_scratch_ty`` for CT
   arguments, ``alloc_ct_plane_buffers``/``alloc_memtile_chunk_buffers`` for
   buffers, ``alloc_lut_pair`` for the bank-0/3 LUTs, ``geom.chunk_regions()``/
   ``geom.cu_regions()`` for descriptor offsets and lengths, and the
   ``*_LOCKS`` constants for credit ids. ``self_check()`` instantiates the
   production geometries and asserts the format math.
4. Keep the model topology in its own ``iron/models/*.py`` and
   ``iron/layer_aie.py``: how many attention columns, how many CUs each, which
   shim feeds them. ``num_cols`` is a property of the packed format, not of the
   tile map.
5. On the kernel side include ``tq4_aie_common.h`` (adapter ``tq4_aie.h`` sets
   ``DH``/``ROTARY_DIM``/...), and on the host side use
   ``plane4_layout<head_dim, kv_heads>`` for sequence descriptors and the RTP
   slot for the matching xclbin. See ``TQ4_COMMON.md`` for the full checklist.
"""

from __future__ import annotations

import os
from math import prod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Mode selection
# ---------------------------------------------------------------------------

class TQMode(str, Enum):
    """Which attention KV path the build uses.

    ``BASE`` is the plain bf16 path, ``V4`` the legacy 16-bit TQ4 slot
    (``-DTQ4_KV``), ``PLANE4`` the packed 4.125-bit plane (``-DPLANE4_KV``).
    Precedence is plane4 > V4 > base, matching the kernel's dispatch.
    """
    BASE = "base"
    V4 = "v4"
    PLANE4 = "plane4"

    @property
    def is_tq(self) -> bool:
        """True for a 4-bit KV path (V4 or plane4)."""
        return self is not TQMode.BASE

    @property
    def is_plane4(self) -> bool:
        return self is TQMode.PLANE4

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None,
                 attn_g: Optional[int] = None) -> "TQMode":
        return tq_mode_from_env(attn_g=attn_g, env=env)


_FALSE_FLAGS = frozenset({"", "0", "false", "no", "off"})
_TRUE_FLAGS = frozenset({"1", "true", "yes", "on"})


def env_flag(name: str, default: bool = False,
             env: Optional[Mapping[str, str]] = None) -> bool:
    """Parse one boolean build flag.

    Keeps the historical ``== "1"`` behaviour for ``0``/``1`` and also accepts
    the usual spellings: ``true/yes/on`` (any case) are true, ``false/no/off``
    and the empty string are false. Any other non-empty value is true unless it
    parses as the number zero (so ``2`` is true, ``00`` is false).
    """
    source = os.environ if env is None else env
    raw = source.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in _FALSE_FLAGS:
        return False
    if value in _TRUE_FLAGS:
        return True
    try:
        return int(value, 0) != 0
    except ValueError:
        return True


def tq_mode_from_env(attn_g: Optional[int] = None,
                     env: Optional[Mapping[str, str]] = None) -> TQMode:
    """The build's TQ mode, with plane4 taking precedence over the V4 slot.

    ``attn_g`` is checked when given: TQ4/plane4 replay the context
    ``ATTN_G`` times per token and the kernels only implement one query group
    at a time, so anything but 1 is a build error rather than a silent hang.
    """
    plane4 = env_flag("PLANE4_KV", env=env)
    tq4 = env_flag("TQ4_KV", env=env)
    mode = TQMode.PLANE4 if plane4 else (TQMode.V4 if tq4 else TQMode.BASE)
    if attn_g is not None:
        require_attn_g1(attn_g, mode)
    return mode


def require_attn_g1(attn_g: int, mode: Optional[TQMode] = None) -> None:
    """Raise if a 4-bit KV mode is combined with ``ATTN_G != 1``.

    Same message the Qwen3.8 constants module raised before this helper
    existed, so an existing bad build command still fails the same way.
    """
    if attn_g != 1 and (mode is None or mode.is_tq):
        raise ValueError("PLANE4_KV/TQ4_KV require ATTN_G == 1")


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

class PackedRegions(NamedTuple):
    """A packed chunk split into its code and rms ``(offset, length)`` runs."""
    code: Tuple[int, int]
    rms: Tuple[int, int]

    @property
    def total(self) -> int:
        return self.code[1] + self.rms[1]


@dataclass(frozen=True)
class TQGeometry:
    """Sizes of one packed TQ plane geometry.

    The packed chunk is ``[keys_per_chunk][heads_per_col][head_dim/2 B codes]``
    followed by the rms slots ``[heads_per_col][keys_per_chunk][rms_slot B]``
    (a u16 in the low half of a 4-byte word so every DMA run stays aligned).
    A *column* owns ``heads_per_col`` KV heads; a *group* is all columns' chunks
    for one 16-key block; a *plane* is a whole K or V cache.

    Defaults describe the production format: 16 keys per chunk, 2 heads per
    column, a 4-byte rms slot, 8 query rows per pass.

    ``pack_src_heads`` is the number of KV heads whose bf16 rotated rows the
    RoPE tile keeps in front of the packed columns (``kv_heads`` by default,
    i.e. ``DK * 2`` bytes). A model that reuses a wider staging area can pass
    a larger value without changing the packed layout.

    ``rotary_dim`` is the rotated prefix of a head: ``None`` (default) keeps
    the historical staging layout, and ``0`` means no RoPE: the pass buffer
    starts directly with the packed column blocks (``rope_code_off == 0``).
    """
    head_dim: int
    kv_heads: int
    keys_per_chunk: int = 16
    heads_per_col: int = 2
    rms_slot_bytes: int = 4
    l_tokens: int = 8
    pack_src_heads: Optional[int] = None
    rotary_dim: Optional[int] = None

    def __post_init__(self) -> None:
        if self.head_dim <= 0 or self.head_dim % 2:
            raise ValueError(f"head_dim must be a positive even number, got {self.head_dim}")
        if self.head_dim % 8:
            raise ValueError(f"head_dim must be a multiple of 8 (8-wide mmul blocks), got {self.head_dim}")
        if self.head_dim & (self.head_dim - 1):
            raise ValueError(f"head_dim must be a power of two (WHT domain), got {self.head_dim}")
        if self.kv_heads <= 0:
            raise ValueError(f"kv_heads must be positive, got {self.kv_heads}")
        if self.heads_per_col <= 0:
            raise ValueError(f"heads_per_col must be positive, got {self.heads_per_col}")
        if self.kv_heads % self.heads_per_col:
            raise ValueError(
                f"kv_heads ({self.kv_heads}) must be a multiple of heads_per_col ({self.heads_per_col})")
        if self.keys_per_chunk <= 0 or self.keys_per_chunk % 2:
            raise ValueError(f"keys_per_chunk must be positive and even, got {self.keys_per_chunk}")
        if self.rms_slot_bytes < 2 or self.rms_slot_bytes % 2:
            raise ValueError(f"rms_slot_bytes must be an even number >= 2, got {self.rms_slot_bytes}")
        if self.l_tokens <= 0:
            raise ValueError(f"l_tokens must be positive, got {self.l_tokens}")
        if self.pack_src_heads is not None and self.pack_src_heads <= 0:
            raise ValueError(f"pack_src_heads must be positive, got {self.pack_src_heads}")
        if self.rotary_dim is not None:
            if self.rotary_dim < 0 or self.rotary_dim > self.head_dim:
                raise ValueError(
                    f"rotary_dim must be in [0, head_dim={self.head_dim}], got {self.rotary_dim}")
            if self.rotary_dim % 2:
                raise ValueError(f"rotary_dim must be even, got {self.rotary_dim}")

    # ---- packed format ---------------------------------------------------
    @property
    def code_bytes(self) -> int:
        """4-bit codes per key per head: ``head_dim / 2``."""
        return self.head_dim // 2

    @property
    def chunk_code_bytes(self) -> int:
        """One column chunk's codes: 16 keys x 2 heads x 128 B = 4096."""
        return self.keys_per_chunk * self.heads_per_col * self.code_bytes

    @property
    def chunk_rms_bytes(self) -> int:
        """One column chunk's rms: 2 heads x 16 keys x 4 B = 128."""
        return self.heads_per_col * self.keys_per_chunk * self.rms_slot_bytes

    @property
    def chunk_bytes(self) -> int:
        """One column chunk as the shim streams it: 4096 + 128 = 4224."""
        return self.chunk_code_bytes + self.chunk_rms_bytes

    @property
    def num_cols(self) -> int:
        """Packed columns: ``kv_heads // heads_per_col`` (2 for 256x4, 1 for 256x2)."""
        return self.kv_heads // self.heads_per_col

    @property
    def group_bytes(self) -> int:
        """All columns' chunks for one 16-key block: ``num_cols * chunk``."""
        return self.num_cols * self.chunk_bytes

    @property
    def key_bytes(self) -> int:
        """Bytes per key per plane: ``group_bytes / keys_per_chunk`` (528 at 256x4)."""
        return self.group_bytes // self.keys_per_chunk

    @property
    def layer_key_bytes(self) -> int:
        """Bytes per key for K+V: 1056 at 256x4, 528 at 256x2."""
        return 2 * self.key_bytes

    @property
    def cu_code_bytes(self) -> int:
        """One CU's codes per chunk (one head): 16 keys x 128 B = 2048."""
        return self.keys_per_chunk * self.code_bytes

    @property
    def cu_rms_bytes(self) -> int:
        """One CU's rms per chunk: 16 keys x 4 B = 64."""
        return self.keys_per_chunk * self.rms_slot_bytes

    @property
    def cu_bytes(self) -> int:
        """One CU's packed chunk: 2048 + 64 = 2112."""
        return self.cu_code_bytes + self.cu_rms_bytes

    @property
    def scratch_elems(self) -> int:
        """Per-core bf16 expansion scratch elements: 16 keys x head_dim = 4096."""
        return self.keys_per_chunk * self.head_dim

    @property
    def scratch_bytes(self) -> int:
        """Per-core bf16 expansion scratch in bytes: 16 keys x head_dim x 2 = 8192."""
        return 2 * self.scratch_elems

    # ---- RoPE pass buffer ------------------------------------------------
    @property
    def src_heads(self) -> int:
        return self.kv_heads if self.pack_src_heads is None else self.pack_src_heads

    @property
    def rope_code_off(self) -> int:
        """bf16 rotated rows kept in front of the packed columns: DK * 2 B.

        2048 for Qwen3.8 (4 heads x 256 x 2), 1024 for a 2-head model. The
        packed tail starts here, exactly as ``rope.cc``'s ``P4_CODES_OFF``.
        With ``rotary_dim == 0`` there is no RoPE staging prefix and the
        packed columns start at offset 0.
        """
        if self.rotary_dim == 0:
            return 0
        return self.src_heads * self.head_dim * 2

    @property
    def rope_col_code_bytes(self) -> int:
        """One column's codes in the pass buffer: 8 rows x 2 heads x 128 B = 2048."""
        return self.l_tokens * self.heads_per_col * self.code_bytes

    @property
    def rope_col_rms_head_bytes(self) -> int:
        """One head's rms run in a column block: 8 rows x 4 B = 32."""
        return self.l_tokens * self.rms_slot_bytes

    @property
    def rope_col_rms_bytes(self) -> int:
        """Both heads' rms run in a column block: 2 x 32 = 64."""
        return self.heads_per_col * self.rope_col_rms_head_bytes

    @property
    def rope_col_bytes(self) -> int:
        """One column block: 2048 codes + 64 rms = 2112."""
        return self.rope_col_code_bytes + self.rope_col_rms_bytes

    @property
    def rope_tail_bytes(self) -> int:
        """All column blocks (codes + rms): 2 x 2112 = 4224 at 256x4."""
        return self.num_cols * self.rope_col_bytes

    @property
    def rope_pass_bytes(self) -> int:
        """Whole RoPE pass buffer: 2048 + 4224 = 6272 at 256x4."""
        return self.rope_code_off + self.rope_tail_bytes

    def rope_column_code_offset(self, col: int) -> int:
        self._check_col(col)
        return self.rope_code_off + col * self.rope_col_bytes

    def rope_column_rms_offset(self, col: int) -> int:
        self._check_col(col)
        return self.rope_column_code_offset(col) + self.rope_col_code_bytes

    # ---- descriptor splits ----------------------------------------------
    def chunk_regions(self) -> PackedRegions:
        """The inbound 4224-B chunk split into its code and rms runs."""
        return PackedRegions((0, self.chunk_code_bytes),
                             (self.chunk_code_bytes, self.chunk_rms_bytes))

    def cu_regions(self, cu: int) -> PackedRegions:
        """One CU's slice of a column chunk: code ``cu*128``, rms ``cu*64``."""
        if not 0 <= cu < self.heads_per_col:
            raise ValueError(f"cu {cu} outside 0..{self.heads_per_col - 1}")
        return PackedRegions((cu * self.code_bytes, self.cu_code_bytes),
                             (cu * self.cu_rms_bytes, self.cu_rms_bytes))

    def code_dma_order(self, rows: Optional[int] = None) -> List[Tuple[int, int]]:
        """The k/v code BD dims for one CU's plane.

        ``[key][8 B] x [row][head_dim] x [8][1]`` -- the reference's k order
        from generic_decoding_layer with this geometry substituted. ``rows``
        defaults to ``keys_per_chunk`` (the IRON chunk length).
        """
        rows = self.keys_per_chunk if rows is None else rows
        return [(self.head_dim // 16, 8), (rows, self.head_dim), (8, 1)]

    def rms_dma_order(self) -> List[Tuple[int, int]]:
        """The k/v rms BD dims for one CU's plane: ``[key][slot B]``.

        The rms slots are contiguous per key, so the wraps multiply to
        ``cu_rms_len`` (16 x 4 = 64 at the production geometry).
        """
        return [(self.keys_per_chunk, self.rms_slot_bytes),
                (self.rms_slot_bytes, 1)]

    @property
    def cu_code_len(self) -> int:
        """Element count of one CU's code BD: 16 x 128 = 2048."""
        return self.cu_code_bytes

    @property
    def cu_rms_len(self) -> int:
        """Element count of one CU's rms BD: 16 x 4 = 64."""
        return self.cu_rms_bytes

    @property
    def rms_word_bytes(self) -> int:
        """Bytes of one rms word-aligned run unit (the slot size)."""
        return self.rms_slot_bytes

    def _check_col(self, col: int) -> None:
        if not 0 <= col < self.num_cols:
            raise ValueError(f"column {col} outside 0..{self.num_cols - 1}")

    def summary(self) -> Dict[str, int]:
        """Flat mapping for logs and host/kernel cross-checks."""
        return {
            "head_dim": self.head_dim,
            "kv_heads": self.kv_heads,
            "num_cols": self.num_cols,
            "chunk_code_bytes": self.chunk_code_bytes,
            "chunk_rms_bytes": self.chunk_rms_bytes,
            "chunk_bytes": self.chunk_bytes,
            "group_bytes": self.group_bytes,
            "key_bytes": self.key_bytes,
            "layer_key_bytes": self.layer_key_bytes,
            "cu_code_bytes": self.cu_code_bytes,
            "cu_rms_bytes": self.cu_rms_bytes,
            "cu_bytes": self.cu_bytes,
            "scratch_bytes": self.scratch_bytes,
            "rotary_dim": self.rotary_dim if self.rotary_dim is not None else self.head_dim,
            "rope_code_off": self.rope_code_off,
            "rope_col_bytes": self.rope_col_bytes,
            "rope_tail_bytes": self.rope_tail_bytes,
            "rope_pass_bytes": self.rope_pass_bytes,
        }

    def __str__(self) -> str:
        fields = ", ".join(f"{k}={v}" for k, v in self.summary().items())
        return f"TQGeometry({fields})"


def self_check() -> Dict[str, Dict[str, int]]:
    """Instantiate the production geometries and assert the format math.

    Covers the real Qwen3.8 geometry (256x4 -> 2 columns, 1056 B/key K+V) and
    the Qwen4-shaped one (256x2 -> 1 column, 528 B/key), the Inkling2
    geometry (128x8 -> 4 columns, no RoPE, 1088 B/key K+V), plus 128-dim
    synthetics. Returns each summary for logging; raises AssertionError on
    drift, so a formula change cannot silently disagree with the host codec.
    """
    cases = {
        "256x4": TQGeometry(head_dim=256, kv_heads=4),
        "256x2": TQGeometry(head_dim=256, kv_heads=2),
        "128x4": TQGeometry(head_dim=128, kv_heads=4),
        "128x2": TQGeometry(head_dim=128, kv_heads=2),
        "128x8": TQGeometry(head_dim=128, kv_heads=8, rotary_dim=0),
    }
    for name, g in cases.items():
        assert g.chunk_bytes == g.chunk_code_bytes + g.chunk_rms_bytes, name
        assert g.group_bytes == g.num_cols * g.chunk_bytes, name
        assert g.group_bytes % g.keys_per_chunk == 0, name
        assert g.key_bytes == g.group_bytes // g.keys_per_chunk, name
        assert g.layer_key_bytes == 2 * g.key_bytes, name
        assert g.cu_code_bytes * g.heads_per_col == g.chunk_code_bytes, name
        assert g.cu_rms_bytes * g.heads_per_col == g.chunk_rms_bytes, name
        assert g.cu_bytes == g.cu_code_bytes + g.cu_rms_bytes, name
        assert prod(w for w, _ in g.code_dma_order()) == g.cu_code_len, name
        assert prod(w for w, _ in g.rms_dma_order()) == g.cu_rms_len, name
        assert g.rope_tail_bytes == g.num_cols * g.rope_col_bytes, name
        assert g.rope_pass_bytes == g.rope_code_off + g.rope_tail_bytes, name
        assert g.rope_col_bytes == g.rope_col_code_bytes + g.rope_col_rms_bytes, name
        assert g.rope_col_code_bytes == g.l_tokens * g.heads_per_col * g.code_bytes, name
        assert g.scratch_bytes == 2 * g.scratch_elems, name
        regs = g.chunk_regions()
        assert regs.total == g.chunk_bytes and regs.code[1] == g.chunk_code_bytes, name
        for cu in range(g.heads_per_col):
            cur = g.cu_regions(cu)
            assert cur.code[0] == cu * g.code_bytes, name
            assert cur.rms[0] == cu * g.cu_rms_bytes, name
    # The two production shapes, spelled out.
    assert cases["256x4"].num_cols == 2
    assert cases["256x4"].chunk_bytes == 4224
    assert cases["256x4"].group_bytes == 8448
    assert cases["256x4"].layer_key_bytes == 1056
    assert cases["256x4"].rope_pass_bytes == 6272
    assert cases["256x4"].rope_tail_bytes == 4224
    assert cases["256x2"].num_cols == 1
    assert cases["256x2"].chunk_bytes == 4224
    assert cases["256x2"].group_bytes == 4224
    assert cases["256x2"].layer_key_bytes == 528
    assert cases["256x2"].rope_pass_bytes == 3136
    # Inkling2: head_dim=128, 8 KV heads (24 query heads, GQA 3:1), no RoPE.
    ink = cases["128x8"]
    assert ink.num_cols == 4
    assert ink.chunk_code_bytes == 2048 and ink.chunk_rms_bytes == 128
    assert ink.chunk_bytes == 2176
    assert ink.group_bytes == 8704
    assert ink.key_bytes == 544 and ink.layer_key_bytes == 1088
    assert ink.cu_code_bytes == 1024 and ink.cu_rms_bytes == 64
    assert ink.cu_bytes == 1088
    assert ink.scratch_elems == 2048 and ink.scratch_bytes == 4096
    assert ink.rope_col_bytes == 1088 and ink.rope_tail_bytes == 4352
    assert ink.rope_code_off == 0 and ink.rope_pass_bytes == 4352
    return {name: g.summary() for name, g in cases.items()}



# ---------------------------------------------------------------------------
# Packed tile types
# ---------------------------------------------------------------------------

def packed_code_ty(geom: TQGeometry, chunk: bool = False,
                   dtype: Any = np.int8) -> Any:
    """4-bit code buffer type: one CU's chunk (default) or a whole column."""
    n = geom.chunk_code_bytes if chunk else geom.cu_code_bytes
    return np.ndarray[(n,), np.dtype[dtype]]


def packed_rms_ty(geom: TQGeometry, chunk: bool = False,
                  dtype: Any = np.int8) -> Any:
    """Word-aligned rms slot buffer type: one CU's chunk or a whole column."""
    n = geom.chunk_rms_bytes if chunk else geom.cu_rms_bytes
    return np.ndarray[(n,), np.dtype[dtype]]


def packed_scratch_ty(geom: TQGeometry, dtype: Any = None) -> Any:
    """bf16 expansion scratch the CT unpacks a chunk into (4096 bf16, 8192 B at 256)."""
    if dtype is None:
        from ml_dtypes import bfloat16
        dtype = bfloat16
    return np.ndarray[(geom.scratch_elems,), np.dtype[dtype]]


def qk_lut_ty() -> Any:
    """The qk LUT buffer type. 32 i16 entries: a kernel ABI constant."""
    return np.ndarray[(32,), np.dtype[np.int16]]


def kv_lut_ty() -> Any:
    """The kv LUT buffer type. 64 i16 entries (16 used in M0): kernel ABI."""
    return np.ndarray[(64,), np.dtype[np.int16]]


# ---------------------------------------------------------------------------
# Buffers
# ---------------------------------------------------------------------------

# aie::parallel_lookup reads the two LUT halves in the same cycle, so they
# must sit in different banks. IRON places ab in bank 0 and cd in bank 3.
LUT_BANKS: Tuple[int, int] = (0, 3)


def set_mem_bank(buffer: Any, bank: int) -> Any:
    """Pin one allocated buffer to a memory bank."""
    from aie.ir import IntegerAttr, IntegerType
    buffer.owner.attributes["mem_bank"] = IntegerAttr.get(
        IntegerType.get_signless(32), bank)
    return buffer


def alloc_lut_pair(ctx: Any, tile: Any, stem: str, ty: Any = None,
                   banks: Tuple[int, int] = LUT_BANKS,
                   suffixes: Tuple[str, str] = ("ab", "cd")) -> Tuple[Any, Any]:
    """Allocate ``<stem>_ab`` / ``<stem>_cd`` in banks 0 and 3.

    ``ctx`` is the unit's ``mlir_context`` and ``tile`` a
    ``tile_with_location``; the names match the existing Qwen3.8 buffers
    (``lut_ab_<row>_<col>``, ``lutv_cd_<row>_<col>``) so the allocation order
    and the RTP layout are unchanged.
    """
    ty = qk_lut_ty() if ty is None else ty
    ab = ctx.buffer(tile=tile, dtype=ty,
                    name=f"{stem}_{suffixes[0]}_{tile.row}_{tile.col}")
    set_mem_bank(ab, banks[0])
    cd = ctx.buffer(tile=tile, dtype=ty,
                    name=f"{stem}_{suffixes[1]}_{tile.row}_{tile.col}")
    set_mem_bank(cd, banks[1])
    return ab, cd


@dataclass(frozen=True)
class PackedCTBuffers:
    """A CT's plane4 K (or V) code/rms double buffers plus the scratch."""
    code_0: Any
    code_1: Any
    rms_0: Any
    rms_1: Any
    scratch: Any


def alloc_ct_plane_buffers(ctx: Any, tile: Any, geom: TQGeometry,
                           plane: str) -> PackedCTBuffers:
    """Allocate one CT's plane4 ``<plane>_code_0/1``, ``<plane>_rms_0/1``, scratch.

    Declaration order is the existing one (code 0, code 1, rms 0, rms 1,
    scratch); it decides the bank placement, so callers must not reorder.
    """
    code_ty = packed_code_ty(geom)
    rms_ty = packed_rms_ty(geom)
    scratch_ty = packed_scratch_ty(geom)
    row, col = tile.row, tile.col
    return PackedCTBuffers(
        code_0=ctx.buffer(tile=tile, dtype=code_ty, name=f"{plane}_code_0_{row}_{col}"),
        code_1=ctx.buffer(tile=tile, dtype=code_ty, name=f"{plane}_code_1_{row}_{col}"),
        rms_0=ctx.buffer(tile=tile, dtype=rms_ty, name=f"{plane}_rms_0_{row}_{col}"),
        rms_1=ctx.buffer(tile=tile, dtype=rms_ty, name=f"{plane}_rms_1_{row}_{col}"),
        scratch=ctx.buffer(tile=tile, dtype=scratch_ty, name=f"{plane}_scratch_{row}_{col}"),
    )


@dataclass(frozen=True)
class PackedMemtileBuffers:
    """A memtile's plane4 column buffers, in allocation order."""
    k_code_0: Any
    k_code_1: Any
    v_code_0: Any
    v_code_1: Any
    k_rms_0: Any
    k_rms_1: Any
    v_rms_0: Any
    v_rms_1: Any


def alloc_memtile_chunk_buffers(mt: Any, geom: TQGeometry,
                               buffer_fn: Any = None) -> PackedMemtileBuffers:
    """Allocate a memtile's column code/rms double buffers.

    ``mt`` is the memtile object and ``buffer_fn`` its buffer factory
    (``aie.buffer`` by default, which needs an active MLIR context). The order
    -- all codes (K0, K1, V0, V1) then all rms (K0, K1, V0, V1) -- is the
    existing declaration order and decides the bank placement.
    """
    if buffer_fn is None:
        from aie.dialects.aie import buffer as buffer_fn
    code_ty = packed_code_ty(geom, chunk=True)
    rms_ty = packed_rms_ty(geom, chunk=True)
    name = f"{{stem}}_{{buf}}_{{row}}_{{col}}"
    row, col = mt.row, mt.col

    def alloc(stem: str, buf: str, ty: Any) -> Any:
        return buffer_fn(mt.tile, ty,
                         name=name.format(stem=stem, buf=buf, row=row, col=col))

    return PackedMemtileBuffers(
        k_code_0=alloc("k_code_mem", "0", code_ty),
        k_code_1=alloc("k_code_mem", "1", code_ty),
        v_code_0=alloc("v_code_mem", "0", code_ty),
        v_code_1=alloc("v_code_mem", "1", code_ty),
        k_rms_0=alloc("k_rms_mem", "0", rms_ty),
        k_rms_1=alloc("k_rms_mem", "1", rms_ty),
        v_rms_0=alloc("v_rms_mem", "0", rms_ty),
        v_rms_1=alloc("v_rms_mem", "1", rms_ty),
    )


# ---------------------------------------------------------------------------
# Descriptor helpers
# ---------------------------------------------------------------------------

# A BD dimension is a 10-bit field in the shim/memtile descriptor.
BD_DIM_MAX_10BIT: int = (1 << 10) - 1


def fits_10bit(*values: int) -> bool:
    """True if every value fits one 10-bit BD dimension."""
    return all(0 <= v <= BD_DIM_MAX_10BIT for v in values)


def split_run(length: int, cap: int = BD_DIM_MAX_10BIT) -> Tuple[Tuple[int, int], ...]:
    """Split a run into ``(offset, length)`` ranges of at most ``cap``.

    The plane4 append/replay descriptors use this shape: a long context is cut
    at chunk boundaries so every BD dimension stays inside the 10-bit field,
    and the two halves are replayed from the second range's offset.
    """
    if length < 0:
        raise ValueError(f"negative run length {length}")
    ranges: List[Tuple[int, int]] = []
    off = 0
    while off < length:
        n = min(cap, length - off)
        ranges.append((off, n))
        off += n
    return tuple(ranges)


def assert_word_aligned(*values: int, unit: int = 4) -> None:
    """Assert DMA offsets/lengths are whole words (the rms slot rule)."""
    for v in values:
        if v % unit:
            raise ValueError(f"{v} is not {unit}-byte word aligned")


# ---------------------------------------------------------------------------
# Credit / lock chains
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LockPair:
    """A double-buffer credit pair: ``ready`` (consumer) and ``free`` (producer)."""
    ready: int
    free: int
    ready_init: int = 0
    free_init: int = 2

    def alloc(self, tile: Any) -> Tuple[Any, Any]:
        """Allocate ``(ready, free)`` in that order on ``tile``."""
        from aie.dialects.aie import lock
        return (lock(tile, lock_id=self.ready, init=self.ready_init),
                lock(tile, lock_id=self.free, init=self.free_init))


@dataclass(frozen=True)
class LockChain:
    """An ordered credit ring ``prod -> cons_0 -> ... -> cons_n -> prod``."""
    ids: Tuple[int, ...]
    inits: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if len(self.ids) < 2:
            raise ValueError("a credit chain needs at least two locks")
        if self.inits and len(self.inits) != len(self.ids):
            raise ValueError(f"{len(self.inits)} inits for {len(self.ids)} locks")

    def init_of(self, index: int) -> int:
        if self.inits:
            return self.inits[index]
        return 2 if index == 0 else 0

    def alloc(self, tile: Any) -> Tuple[Any, ...]:
        """Allocate every lock in ring order."""
        from aie.dialects.aie import lock
        return tuple(lock(tile, lock_id=i, init=self.init_of(n))
                     for n, i in enumerate(self.ids))


# The ids are the kernels' own names, not free choices: attn_qk.cc and
# attn_kv.cc acquire these exact lock ids, and the RTP words above them were
# placed around them. Changing one changes the MLIR layout (and the RTP).

# qk CT: codes pair 2/3, rms pair 8/9.
QK_CODE_LOCKS = LockPair(2, 3)
QK_RMS_LOCKS = LockPair(8, 9)
# kv CT: codes pair 8/9, rms pair 6/7 (the qk tile's 6/7 are its own locks,
# reached only through _down_*).
KV_CODE_LOCKS = LockPair(8, 9)
KV_RMS_LOCKS = LockPair(6, 7)

# Memtile column chains, one ring per stream. Each chunk is consumed by both
# CUs, so a producer credit comes back only after the second one took it.
MT_K_CODE_LOCKS = LockChain((0, 1, 2))
MT_V_CODE_LOCKS = LockChain((3, 4, 5))
# o fills CU0's half, then CU1's, then leaves once.
MT_O_LOCKS = LockChain((6, 7, 8), inits=(1, 0, 0))
# The rms streams carry their own credit pairs (the spike's 9..14).
MT_K_RMS_LOCKS = LockChain((9, 10, 11))
MT_V_RMS_LOCKS = LockChain((12, 13, 14))
