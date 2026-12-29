# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Ternary Bonsai 2.5 27B single-context whole-layer decode + rotated ternary LM head.

One XCLBIN image (`layer.xclbin`) carries three instruction streams:
  part 0 (`lx`): linear-attention layer (RMSNorm -> QKV|Z -> glue -> DeltaNet -> post -> out -> RMSNorm -> SwiGLU FFN)
  part 1 (`ax`): full-attention layer (RMSNorm -> Q|gate|K|V -> 12-core KV-sliced G5 attention -> O -> RMSNorm -> SwiGLU FFN)
  part 2 (`lm`): final RMSNorm + rotated 2-bit ternary LM head (248,320 rows)

All projection weights use compact 2,176-byte `t2` chunks shared zero-copy with `prefill_mm.xclbin`.
"""

from __future__ import annotations

import sys
from collections import deque

import numpy as np
from ml_dtypes import bfloat16

from aie.dialects.arith import constant, index_cast
from aie.extras import types as MLIR_T
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    GlobalBuffer,
    Kernel,
    LocalBuffer,
    ObjectFifo,
    Program,
    Runtime,
    Worker,
)
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.iron.placers import SequentialPlacer

# ---- Architecture constants (Ternary Bonsai 2.5 27B) ----
HID = 5120
FF = 17408
OUT_K = 6144
VOCAB = 248320
N_CORES = 8
ELEM = 4096
BAND_ROWS = 64
TILE = 2176
ELN = HID * 2  # 10240 B
E_A = 2048
YB = BAND_ROWS * 4  # 256 B

# Band byte counts (t2: 2176 B per 32x256 chunk, 2 chunks per k-tile of 256)
BB_HID = (BAND_ROWS * HID // 8192) * TILE    # 40 * 2176 = 87,040 B
BB_OUT = (BAND_ROWS * OUT_K // 8192) * TILE  # 48 * 2176 = 104,448 B
BB_FF = (BAND_ROWS * FF // 8192) * TILE      # 136 * 2176 = 295,936 B

# Compact zero-duplicate pool layout (shared with prefill_mm)
POOL_FFN_UP = 0
POOL_FFN_GATE = 23_674_880      # 272 * BB_HID
POOL_FFN_DOWN = 47_349_760      # 272 * BB_HID + 272 * BB_HID
# Linear layer pool (94,351,360 B including trailing t2ab for prefill)
POOL_QKV = 71_024_640           # 47,349,760 + 80 * BB_FF
POOL_Z = 84_951_040             # 71,024,640 + 160 * BB_HID
# Full-attention layer pool (98,877,440 B)
POOL_Q = 71_024_640
POOL_K = 79_380_480             # + 96 * BB_HID
POOL_V = 80_773_120             # + 16 * BB_HID
POOL_GATE = 82_165_760          # + 16 * BB_HID
POOL_O = 90_521_600             # + 96 * BB_HID
POOL_BYTES = 98_877_440         # + 80 * BB_OUT

# Part 2 (LM head)
LM_BANDS = VOCAB // BAND_ROWS   # 3880
LM_BANDS_PC = LM_BANDS // N_CORES  # 485
LM_POOL = LM_BANDS * BB_HID     # 337,715,200 B
LM_ACT = 64 * 1024
LM_JUNK = 32 * 1024

# Linear consts layout (compact C_WOUT = 80 * BB_OUT = 8,355,840 B)
C_LNW = 0
C_SIDE = 10_240
SIDE_ALPHA = 0
SIDE_BETA = 655_360
SIDE_SMALL = 1_310_720
SIDE_CONV = 1_314_816
GLUE_SIDE_BYTES = 1_396_736
C_NW = 1_406_976
C_POSTLN = 1_411_072
C_WOUT = 1_421_312
C_BYTES = C_WOUT + 80 * BB_OUT  # 9,777,152 B

# Full-attention consts layout
CA_LNW = 0
CA_POSTLN = 10_240
CA_META = 20_480
CA_BYTES = 22_528

# Linear act scratch layout
A_XN = 0
A_QKV = 12_288
A_Z = 53_248
A_VEC = 77_824
A_O = 176_128
A_OG = 200_704
A_OUT = 212_992
A_RES = 233_472
A_XM = 253_952
A_H = 266_240
A_OUT2 = 335_872
A_OUT2B = 356_352
A_BYTES = 376_832

# Full-attention act scratch layout
AA_XN = 0
AA_QG = 12_288
AA_KVN = 61_440
AA_OG = 69_632
AA_OUT = 81_920
AA_RES = 102_400
AA_XM = 122_880
AA_H = 135_168
AA_OUT2 = 204_800
AA_OUT2B = 225_280
AA_BYTES = 245_760

# State / KV / PTAB layouts
S_HEAD_BYTES = 65_536
STATE_S_OFF = 61_440
STATE_BYTES = 3_207_296
KV_ROW = 4096
PTAB_ROW = 2048
MAX_CTX = 4096
KV_BYTES = MAX_CTX * KV_ROW       # 16,777,216 B
PTAB_BYTES = MAX_CTX * PTAB_ROW   # 8,388,608 B

# Merged buffer sizes (ptab appended after act scratch so rt.sequence uses 5 BO args)
CONSTS_T = max(C_BYTES, CA_BYTES)
ACT_PTAB_OFF = 393_216            # 0x60000 (> A_BYTES = 376,832)
ACT_T = ACT_PTAB_OFF + PTAB_BYTES
STATE_T = max(STATE_BYTES, KV_BYTES)

# Linear attention geometry
QKV_PC = 20
Z_PC = 12
OUT_PC = 10
XN_ELEMS = 3
OG_ELEMS = 3
XM_ELEMS = 3
NBANDS_LIN = QKV_PC + Z_PC        # 32
DN_ROWS = 4
DN_SLICES = 32
DN_SLICE = DN_ROWS * 128 * 4      # 2048 B
DN_HEADS_PC = 6
NCH = 10240
NHEAD = 48
CONV_TILE = 1024
NT = 10
G = 1024
NG = 6
CONV_ROWS = 3
KEY_TILES = 4
VALUE_TILES = 6
HEADS_PER_TILE = 8
CONVW_ELEMS = 2
AB_TILES = (64, 64, 32)
AB_LANES = 64
KEY_WIDTH = 2048
RECORD_BYTES = 2048
O_HEAD_BYTES = 512

# Full attention geometry (12 cores of 2 heads, KVSL=4, RB=4)
NH = 24
KVH = 4
HD = 256
ROT = 64
QW = 6144
KVW = 1024
Q_PC = 12
KV_PC = 2
O_PC = 10
NBANDS_FULL = 2 * Q_PC + 2 * KV_PC  # 28
ACORES = 12
NHL = 2
RB = 4
KVS = 2
MLS = 32
Q_AIN_ELEMS = 12
K_AIN_ELEMS = 2
E_W = RB * 2 * KVS * HD * 2         # 8192 B
OG_BYTES = NHL * HD * 2             # 1024 B
OG_GROUPS = (tuple(range(0, 6)), tuple(range(6, 12)))
OGJ_TILES = (Tile(3, 1), Tile(5, 1))
OGJ_COLS = (3, 6)
KW_COLS = (4, 6)

# Dense FFN geometry (down split 8192 + 9216, HPREP on Tile(7,4))
UP_PC = 34
DOWN_PC = 10
DOWN_SPLIT = (8192, 9216)
H1_K = 9216
H1_BLOCKS = H1_K // 1024            # 9
H1_X = -(-H1_K * 2 // ELEM)         # 5
TAB_BYTES = 20736
MS_FLOATS = 128
DS_FLOATS = 1280

# Runtime loop-count tables for main cores (prevents LLVM unrolling overflow)
KC = [XN_ELEMS, 40, 48, 2, OUT_PC, UP_PC, 2 * DN_ROWS, 2]  # [nx, ng_hid, ng_out, np, out_pc, up_pc, dn_2r, two]
HK = [8192, 0]                      # piece 1 uses HPREP copy (K==0)
HN = [8, H1_X]                      # [8 f32 elements, 5 table elements]
HG = [64, 72]                       # [8192/128, 9216/128]

# Side / Pin element counts when sharing side FIFO (KVSL)
SIDE_N = sum(1 + 2 * n for n in AB_TILES) + 1 + NT * CONVW_ELEMS  # 344
PIN_N = 1 + 2 * NG                                                # 13


def i32(v):
    return index_cast(MLIR_T.i32(), v)


def c32(v: int):
    return constant(MLIR_T.i32(), v)


def bt(total: int, off: int, n: int) -> TensorAccessPattern:
    return TensorAccessPattern((1, total), off, [1, 1, 1, n], [0, 0, 0, 1])


def piece_tap(off: int, band_stride: int, n: int, nbands: int) -> TensorAccessPattern:
    inner = TILE // 2  # 1088
    assert n % inner == 0, (n, inner)
    return TensorAccessPattern((1, POOL_BYTES), off, [1, nbands, n // inner, inner], [0, band_stride, inner, 1])


def rows3(t: int) -> TensorAccessPattern:
    return TensorAccessPattern((1, STATE_T), t * CONV_TILE * 2, [1, 1, CONV_ROWS, CONV_TILE * 2], [0, 0, NCH * 2, 1])


def attn_tile(c: int) -> Tile:
    return Tile(2 + c % 6, 3 if c < 6 else 5)


class Pipeline:
    """Throttled DMA issue (at most 3 in-flight tasks per shim channel)."""

    def __init__(self, rt: Runtime, inflight: int = 3):
        self.rt = rt
        self.inflight = inflight
        self.queues: dict[tuple[int, int, int], deque] = {}

    def _q(self, key) -> deque:
        return self.queues.setdefault(key, deque())

    def _issue(self, key, fn):
        q = self._q(key)
        if len(q) >= self.inflight:
            self.rt.finish_task_group(q.popleft())
        tg = self.rt.task_group()
        fn(tg)
        q.append(tg)

    def fill(self, prod, col: int, tensor, tap: TensorAccessPattern):
        key = (id(prod), col, 0)
        self._issue(key, lambda tg: self.rt.fill(prod, tensor, tap=tap, task_group=tg, wait=True, placement=Tile(col, 0)))

    def drain(self, cons, col: int, tensor, tap: TensorAccessPattern):
        key = (id(cons), col, 1)
        self._issue(key, lambda tg: self.rt.drain(cons, tensor, tap=tap, task_group=tg, wait=True, placement=Tile(col, 0)))

    def finish_oldest(self, *keys):
        for key in keys:
            q = self._q(key)
            if q:
                self.rt.finish_task_group(q.popleft())

    def finish(self, *keys):
        qs = [self._q(k) for k in keys] if keys else list(self.queues.values())
        for q in qs:
            while q:
                self.rt.finish_task_group(q.popleft())


def build_module(part: int):
    # ---- Types ----
    u8_elem = np.ndarray[(TILE,), np.dtype[np.uint8]]
    u8_4k = np.ndarray[(ELEM,), np.dtype[np.uint8]]
    u8_2k = np.ndarray[(2048,), np.dtype[np.uint8]]
    u8_ln = np.ndarray[(ELN,), np.dtype[np.uint8]]
    bf16_x = np.ndarray[(ELEM // 2,), np.dtype[bfloat16]]
    f32_y = np.ndarray[(BAND_ROWS,), np.dtype[np.float32]]
    u8_tab = np.ndarray[(TAB_BYTES,), np.dtype[np.uint8]]
    f32_ms = np.ndarray[(MS_FLOATS,), np.dtype[np.float32]]
    f32_ds = np.ndarray[(DS_FLOATS,), np.dtype[np.float32]]
    rtp_ty = np.ndarray[(4,), np.dtype[np.int32]]
    kc_ty = np.ndarray[(8,), np.dtype[np.int32]]
    kh_ty = np.ndarray[(2,), np.dtype[np.int32]]

    f32_1k = np.ndarray[(1024,), np.dtype[np.float32]]
    u8_htab = np.ndarray[(H1_X * ELEM,), np.dtype[np.uint8]]

    nw_ty = np.ndarray[(128,), np.dtype[bfloat16]]
    f32_h = np.ndarray[(NHEAD,), np.dtype[np.float32]]
    facc_ty = np.ndarray[(AB_LANES,), np.dtype[np.float32]]
    fqk_ty = np.ndarray[(2 * KEY_WIDTH,), np.dtype[np.float32]]
    fvt_ty = np.ndarray[(CONV_TILE,), np.dtype[np.float32]]

    u8_1k = np.ndarray[(E_A,), np.dtype[np.uint8]]
    b256 = np.ndarray[(HD,), np.dtype[bfloat16]]
    b512 = np.ndarray[(KVW,), np.dtype[bfloat16]]
    f64 = np.ndarray[(ROT,), np.dtype[np.float32]]
    f256 = np.ndarray[(HD,), np.dtype[np.float32]]
    fq_ty = np.ndarray[(2 * QW,), np.dtype[bfloat16]]
    fml_ty = np.ndarray[(2 * MLS,), np.dtype[np.float32]]
    foacc_ty = np.ndarray[(NHL * HD,), np.dtype[np.float32]]
    pb_ty = np.ndarray[(8,), np.dtype[np.int32]]
    og_ty = np.ndarray[(NHL * HD,), np.dtype[bfloat16]]
    ogj_tys = [np.ndarray[(len(g) * NHL * HD,), np.dtype[bfloat16]] for g in OG_GROUPS]
    kw_ty = np.ndarray[(E_W,), np.dtype[np.uint8]]

    pool_ty = np.ndarray[(LM_POOL if part == 2 else POOL_BYTES,), np.dtype[np.uint8]]
    xres_ty = np.ndarray[(HID,), np.dtype[np.float32]]
    consts_ty = np.ndarray[(CONSTS_T,), np.dtype[np.uint8]]
    state_ty = np.ndarray[(STATE_T,), np.dtype[np.uint8]]
    act_ty = np.ndarray[(ACT_T,), np.dtype[np.uint8]]

    # ---- Kernels (linked into separate per-group .o objects) ----
    # Main cores (0..7, 2)
    f_gy = Kernel("gemv_t2_gy", "main_kernels.o",
                  [u8_elem, u8_tab, f32_y, np.int32, np.int32, np.int32])
    f_gms = Kernel("gemv_t2_gms", "main_kernels.o",
                   [u8_elem, u8_tab, f32_ms, np.int32, np.int32, np.int32])
    f_act = Kernel("dense_act", "main_kernels.o", [f32_ms, f32_y])
    f_prep = Kernel("dense_prep", "main_kernels.o", [bf16_x, u8_tab, np.int32, np.int32])
    f_prepf = Kernel("dense_prep_f32", "main_kernels.o", [bf16_x, u8_tab, np.int32, np.int32])
    f_vcopy = Kernel("dnx_vcopy", "main_kernels.o", [u8_elem, f32_ds])
    f_p1 = Kernel("dnx_pass1", "main_kernels.o", [u8_elem, f32_ds, np.int32])
    f_delta = Kernel("dnx_delta", "main_kernels.o", [f32_ds])
    f_row = Kernel("dnx_row", "main_kernels.o", [u8_elem, f32_ds, f32_y, np.int32, np.int32])
    f_ofin = Kernel("dnx_ofin", "main_kernels.o", [f32_ds, f32_y, np.int32])

    # Norm helper (0, 3)
    f_ln_nr = Kernel("ln_nr", "ln_kernels.o", [u8_ln] * 4)
    f_ln_add2 = Kernel("ln_add2", "ln_kernels.o", [u8_ln] * 3)
    f_ln_add3 = Kernel("ln_add3", "ln_kernels.o", [u8_ln] * 4)

    # HPREP helper (7, 4)
    f_hblk = Kernel("dense_hblk", "hprep_kernels.o", [f32_1k, u8_htab, np.int32, np.int32])
    f_hout = Kernel("dense_hout", "hprep_kernels.o", [u8_htab, u8_4k, np.int32])

    # Post helper (1, 3)
    f_post = Kernel("post_fn", "post_kernels.o", [u8_4k, u8_4k, nw_ty, u8_2k])
    f_post_copy = Kernel("post_copy_nw", "post_kernels.o", [u8_4k, nw_ty])

    # Glue helper (2, 4)
    f_ab = Kernel("glue_ab_w", "glue_kernels.o", [u8_4k, bf16_x, facc_ty, np.int32, np.int32])
    f_small = Kernel("glue_small_fn", "glue_kernels.o", [u8_4k, facc_ty, facc_ty, f32_h, f32_h])
    f_conv = Kernel("glue_conv", "glue_kernels.o",
                    [u8_2k, u8_2k, u8_2k, u8_2k, u8_2k, u8_4k, u8_4k,
                     u8_2k, u8_2k, u8_2k, fqk_ty, fvt_ty, np.int32, np.int32])
    f_emit = Kernel("glue_emit_fn", "glue_kernels.o",
                    [fqk_ty, fvt_ty, f32_h, f32_h, u8_2k, np.int32, np.int32])
    f_copy = Kernel("glue_copy_xn_e", "glue_kernels.o", [u8_4k, bf16_x, np.int32])

    # 12 Attention cores (2..7, 3) & (2..7, 5)
    f_meta = Kernel("attn_meta", "attn_kernels.o", [u8_1k, u8_1k, b256, b256, f64, pb_ty])
    f_q = Kernel("attn_q", "attn_kernels.o", [u8_1k, b256, f64, fq_ty, np.int32])
    f_k = Kernel("attn_k", "attn_kernels.o", [u8_1k, b256, f64, f256, b512, np.int32])
    f_v = Kernel("attn_v", "attn_kernels.o", [u8_1k, b512, np.int32])
    f_init = Kernel("attn_init", "attn_kernels.o", [foacc_ty, fml_ty])
    f_stepw = Kernel("attn_stepw", "attn_kernels.o", [kw_ty, fq_ty, foacc_ty, fml_ty, pb_ty, np.int32])
    f_tailw = Kernel("attn_tailw", "attn_kernels.o", [kw_ty, fq_ty, foacc_ty, fml_ty, pb_ty, np.int32])
    f_stepn = Kernel("attn_step_new", "attn_kernels.o", [b512, b512, fq_ty, foacc_ty, fml_ty, np.int32])
    f_fin = Kernel("attn_fin", "attn_kernels.o", [foacc_ty, fml_ty, u8_1k, u8_1k, og_ty, np.int32])

    # ---- ObjectFifos ----
    of_w = [ObjectFifo(u8_elem, name=f"w{c}", depth=2) for c in range(N_CORES)]
    of_y = [ObjectFifo(f32_y, name=f"y{c}", depth=2) for c in range(N_CORES)]
    of_x = ObjectFifo(bf16_x, name="x", depth=2)
    of_lni = ObjectFifo(u8_ln, name="lni", depth=3)
    of_lno = ObjectFifo(u8_ln, name="lno", depth=1)
    of_side = ObjectFifo(u8_4k, name="side", depth=2)
    of_gact = ObjectFifo(u8_2k, name="gact", depth=5)
    of_gout = ObjectFifo(u8_2k, name="gout", depth=3)
    of_pout = ObjectFifo(u8_2k, name="pout", depth=2)
    of_ain = ObjectFifo(u8_1k, name="ain", depth=2)
    of_kw = [ObjectFifo(kw_ty, name=f"kw{g}", depth=2) for g in range(2)]
    of_aout = ObjectFifo(b512, name="aout", depth=1)
    of_hpi = ObjectFifo(f32_1k, name="hpi", depth=2)
    of_hpo = ObjectFifo(u8_4k, name="hpo", depth=2)

    of_ogjs = [ObjectFifo(ty, name="ogj" if j == 0 else f"ogj{j}", depth=2)
               for j, ty in enumerate(ogj_tys)]
    og_sub = {}
    for j, grp in enumerate(OG_GROUPS):
        subs = of_ogjs[j].prod().join(
            [k * NHL * HD for k in range(len(grp))],
            placement=OGJ_TILES[j],
            depths=[1] * len(grp),
            obj_types=[og_ty] * len(grp),
            names=[f"og{c}" for c in grp],
        )
        og_sub.update(zip(grp, subs))

    # ---- Per-core GlobalBuffers (RTP + constant count tables) ----
    rtp = [GlobalBuffer(rtp_ty, name=f"rtp{c}", initial_value=np.zeros(4, dtype=np.int32), use_write_rtp=True)
           for c in range(N_CORES)]
    kc_bufs = [GlobalBuffer(kc_ty, name=f"kc{c}", initial_value=np.array(KC, dtype=np.int32)) for c in range(N_CORES)]
    hk_bufs = [GlobalBuffer(kh_ty, name=f"hk{c}", initial_value=np.array(HK, dtype=np.int32)) for c in range(N_CORES)]
    hn_bufs = [GlobalBuffer(kh_ty, name=f"hn{c}", initial_value=np.array(HN, dtype=np.int32)) for c in range(N_CORES)]
    hg_bufs = [GlobalBuffer(kh_ty, name=f"hg{c}", initial_value=np.array(HG, dtype=np.int32)) for c in range(N_CORES)]

    # ---- Core bodies ----
    def prep_stream(xin, prep_fn, tab, kk, n_elems):
        for i in range_(n_elems):
            xe = xin.acquire(1)
            prep_fn(xe, tab, kk, i32(i))
            xin.release(1)

    def gemv_bands(win, yout, tab, gy_fn, nbands, ngroups):
        for _ in range_(nbands):
            ye = yout.acquire(1)
            for g in range_(ngroups):
                we = win.acquire(1)
                gy_fn(we, tab, ye, i32(g), ngroups, c32(2))
                win.release(1)
            yout.release(1)

    def main_body(win, xin, yout, my_rtp, kc, hk, hn, hg,
                  gy, gms, act, prep, prepf, vcopy, p1, delta, row, ofin):
        tab = LocalBuffer(u8_tab)
        ms = LocalBuffer(f32_ms)
        ds = LocalBuffer(f32_ds)
        nx = kc[0]
        ng_hid = kc[1]
        ng_out = kc[2]
        np_down = kc[3]
        n_out_pc = kc[4]
        n_up_pc = kc[5]
        n_dn_2r = kc[6]
        n_two = kc[7]

        prep_stream(xin, prep, tab, c32(HID), nx)
        # Padding x element to keep static FIFO buffer parity across the 0/1-trip `rest` loop
        _ = xin.acquire(1)
        xin.release(1)

        nbands = my_rtp[0]
        nheads = my_rtp[1]
        nslices = my_rtp[2]
        gemv_bands(win, yout, tab, gy, nbands, ng_hid)

        for _ in range_(my_rtp[3]):
            # DeltaNet (0 trips on full attention)
            for _ in range_(nheads):
                re_ = win.acquire(1)
                vcopy(re_, ds)
                win.release(1)
                for blk in range_(nslices):
                    se = win.acquire(1)
                    p1(se, ds, i32(blk))
                    win.release(1)
                delta(ds)
                for blk in range_(nslices):
                    se = win.acquire(1)
                    for j in range_(n_dn_2r):
                        ye = yout.acquire(1)
                        row(se, ds, ye, i32(blk), i32(j))
                        yout.release(1)
                    win.release(1)
                for hf in range_(n_two):
                    ye = yout.acquire(1)
                    ofin(ds, ye, i32(hf))
                    yout.release(1)

            # Padding x element
            _ = xin.acquire(1)
            xin.release(1)

            # Attention output projection (K = 6144, 10 bands/core)
            prep_stream(xin, prep, tab, c32(OUT_K), nx)
            gemv_bands(win, yout, tab, gy, n_out_pc, ng_out)

            # Dense SwiGLU FFN: up|gate -> silu(g)*u
            prep_stream(xin, prep, tab, c32(HID), nx)
            for _ in range_(n_up_pc):
                for ug in range_(n_two):
                    for g in range_(ng_hid):
                        we = win.acquire(1)
                        gms(we, tab, ms, i32(g), ng_hid, i32(ug))
                        win.release(1)
                ye = yout.acquire(1)
                act(ms, ye)
                yout.release(1)

            # Split down projection (piece 0: K=8192 f32, piece 1: HPREP table copy K=0)
            for p in range_(np_down):
                pk = hk[p]
                pn = hn[p]
                pg = hg[p]
                for i in range_(pn):
                    he = xin.acquire(1)
                    prepf(he, tab, pk, i32(i))
                    xin.release(1)
                gemv_bands(win, yout, tab, gy, n_out_pc, pg)

    def ln_split_body3(ain, aout, nr, add2, add3):
        # Stage 1: layer-entry RMSNorm
        e = ain.acquire(3)
        o = aout.acquire(1)
        nr(e[0], e[1], e[2], o)
        aout.release(1)
        ain.release(3)
        # Stage 2: residual add (2 halves) + post-attention RMSNorm
        for _ in range(2):
            e = ain.acquire(2)
            o = aout.acquire(1)
            add2(e[0], e[1], o)
            aout.release(1)
            ain.release(2)
        e = ain.acquire(3)
        o = aout.acquire(1)
        nr(e[0], e[1], e[2], o)
        aout.release(1)
        ain.release(3)
        # Stage 3: 3-way residual close (res + out2 + out2b, 2 halves)
        for _ in range(2):
            e = ain.acquire(3)
            o = aout.acquire(1)
            add3(e[0], e[1], e[2], o)
            aout.release(1)
            ain.release(3)

    def hprep_body(hin, hout, fb, fo):
        htab = LocalBuffer(u8_htab)
        for b in range_(H1_BLOCKS):
            e = hin.acquire(1)
            fb(e, htab, c32(H1_K), i32(b))
            hin.release(1)
        for g in range_(H1_X):
            o = hout.acquire(1)
            fo(htab, o, i32(g))
            hout.release(1)

    def skip_fifo(f, n: int):
        for _ in range_(n):
            f.acquire(1)
            f.release(1)

    def glue_body(sin, ain, oout, fab, fsmall, fconv, femit, fcopy):
        acc_a = LocalBuffer(facc_ty)
        acc_b = LocalBuffer(facc_ty)
        decay = LocalBuffer(f32_h)
        beta = LocalBuffer(f32_h)
        qk = LocalBuffer(fqk_ty)
        vt = LocalBuffer(fvt_ty)
        xn = LocalBuffer(bf16_x)
        for h, ntiles in enumerate(AB_TILES):
            e0 = sin.acquire(1)
            fcopy(e0, xn, c32(0))
            sin.release(1)
            for acc in (acc_a, acc_b):
                for tile in range_(ntiles):
                    ww = sin.acquire(1)
                    fab(ww, xn, acc, i32(tile), c32(1 if h == 0 else 0))
                    sin.release(1)
        sm = sin.acquire(1)
        fsmall(sm, acc_a, acc_b, decay, beta)
        sin.release(1)
        for base, ntiles in ((0, KEY_TILES), (KEY_TILES, VALUE_TILES)):
            for tt in range_(ntiles):
                ww = sin.acquire(CONVW_ELEMS)
                e = ain.acquire(2 + CONV_ROWS)
                o = oout.acquire(CONV_ROWS)
                fconv(e[0], e[1], e[2], e[3], e[4], ww[0], ww[1],
                      o[0], o[1], o[2], qk, vt, i32(tt), c32(base))
                oout.release(CONV_ROWS)
                ain.release(2 + CONV_ROWS)
                sin.release(CONVW_ELEMS)
                if base == KEY_TILES:
                    for idx in range_(HEADS_PER_TILE):
                        r = oout.acquire(1)
                        femit(qk, vt, decay, beta, r, i32(tt), i32(idx))
                        oout.release(1)
        skip_fifo(sin, PIN_N)

    def post_body(ain, aout, fp, fc):
        nwb = LocalBuffer(nw_ty)
        skip_fifo(ain, SIDE_N)
        e = ain.acquire(1)
        fc(e, nwb)
        ain.release(1)
        for _ in range_(NG):
            e = ain.acquire(2)
            r = aout.acquire(1)
            fp(e[0], e[1], nwb, r)
            aout.release(1)
            ain.release(2)

    def _attn(ain, kw, aout, ogout, fm, fq_, fk, fv, fi, fsn, ff, fsw, ftw, c: int):
        qn = LocalBuffer(b256)
        kn = LocalBuffer(b256)
        cs = LocalBuffer(f64)
        qs = LocalBuffer(fq_ty)
        tmp = LocalBuffer(f256)
        kout = LocalBuffer(b512)
        vout = LocalBuffer(b512)
        oacc = LocalBuffer(foacc_ty)
        ml = LocalBuffer(fml_ty)
        pb = LocalBuffer(pb_ty)
        h0 = c32(c * NHL)
        e = ain.acquire(2)
        fm(e[0], e[1], qn, kn, cs, pb)
        ain.release(2)
        for h in range_(Q_AIN_ELEMS):
            e = ain.acquire(1)
            fq_(e, qn, cs, qs, i32(h))
            ain.release(1)

        # Window-first walk (while main cores finish gate|k|v)
        fi(oacc, ml)
        for _ in range_(pb[4]):
            e = kw.acquire(1)
            fsw(e, qs, oacc, ml, pb, h0)
            kw.release(1)
        for _ in range_(pb[6]):
            e = kw.acquire(1)
            ftw(e, qs, oacc, ml, pb, h0)
            kw.release(1)

        # New token's K and V
        for h in range_(K_AIN_ELEMS):
            e = ain.acquire(1)
            fk(e, kn, cs, tmp, kout, i32(h))
            ain.release(1)
        for h in range_(K_AIN_ELEMS):
            e = ain.acquire(1)
            fv(e, vout, i32(h))
            ain.release(1)
        if aout is not None:
            o = aout.acquire(1)
            for j in range_(KVW):
                o[j] = kout[j]
            aout.release(1)
            o = aout.acquire(1)
            for j in range_(KVW):
                o[j] = vout[j]
            aout.release(1)

        fsn(kout, vout, qs, oacc, ml, h0)

        # Gate element for this core's 2 heads
        for _ in range(c):
            ain.acquire(1)
            ain.release(1)
        g = ain.acquire(1)
        o = ogout.acquire(1)
        ff(oacc, ml, g, g, o, c32(0))
        ogout.release(1)
        ain.release(1)
        for _ in range(ACORES - 1 - c):
            ain.acquire(1)
            ain.release(1)

    def attn_body0(ain, kw, aout, ogout, fm, fq_, fk, fv, fi, fsn, ff, fsw, ftw):
        _attn(ain, kw, aout, ogout, fm, fq_, fk, fv, fi, fsn, ff, fsw, ftw, 0)

    def make_attn_body(c: int):
        def body(ain, kw, ogout, fm, fq_, fk, fv, fi, fsn, ff, fsw, ftw):
            _attn(ain, kw, None, ogout, fm, fq_, fk, fv, fi, fsn, ff, fsw, ftw, c)
        return body

    # ---- Workers ----
    workers = [
        Worker(ln_split_body3,
               fn_args=[of_lni.cons(), of_lno.prod(), f_ln_nr, f_ln_add2, f_ln_add3],
               placement=Tile(0, 3), stack_size=0x1800),
    ]
    for c in range(N_CORES):
        workers.append(Worker(
            main_body,
            fn_args=[of_w[c].cons(), of_x.cons(), of_y[c].prod(),
                     rtp[c], kc_bufs[c], hk_bufs[c], hn_bufs[c], hg_bufs[c],
                     f_gy, f_gms, f_act, f_prep, f_prepf, f_vcopy, f_p1, f_delta, f_row, f_ofin],
            placement=Tile(c, 2), stack_size=0x1800,
        ))
    workers.append(Worker(
        hprep_body,
        fn_args=[of_hpi.cons(), of_hpo.prod(), f_hblk, f_hout],
        placement=Tile(7, 4), stack_size=0x1000,
    ))
    workers.append(Worker(
        post_body,
        fn_args=[of_side.cons(), of_pout.prod(), f_post, f_post_copy],
        placement=Tile(1, 3), stack_size=0x1800,
    ))
    workers.append(Worker(
        glue_body,
        fn_args=[of_side.cons(), of_gact.cons(), of_gout.prod(),
                 f_ab, f_small, f_conv, f_emit, f_copy],
        placement=Tile(2, 4), stack_size=0x1800,
    ))
    afns = [f_meta, f_q, f_k, f_v, f_init, f_stepn, f_fin, f_stepw, f_tailw]
    workers.append(Worker(
        attn_body0,
        fn_args=[of_ain.cons(), of_kw[0].cons(), of_aout.prod(), og_sub[0].prod()] + afns,
        placement=attn_tile(0), stack_size=0x1400,
    ))
    for c in range(1, ACORES):
        workers.append(Worker(
            make_attn_body(c),
            fn_args=[of_ain.cons(), of_kw[c // (ACORES // 2)].cons(), og_sub[c].prod()] + afns,
            placement=attn_tile(c), stack_size=0x1400,
        ))

    # ---- Runtime Sequence ----
    rt = Runtime()
    RuntimeEndpoint = rt.fill.__func__.__globals__["RuntimeEndpoint"]

    # Create each shim-side ObjectFifoHandle ONCE and reuse it everywhere
    # (calling .cons() multiple times appends new consumer slots on an ObjectFifo).
    lni_p = of_lni.prod()
    lno_c = of_lno.cons()
    w_ps = [of_w[c].prod() for c in range(N_CORES)]
    y_cs = [of_y[c].cons() for c in range(N_CORES)]
    x_p = of_x.prod()
    side_p = of_side.prod()
    gact_p = of_gact.prod()
    gout_c = of_gout.cons()
    pout_c = of_pout.cons()
    ain_p = of_ain.prod()
    aout_c = of_aout.cons()
    ogj_cs = [o.cons() for o in of_ogjs]
    kw_ps = [k.prod() for k in of_kw]
    hpi_p = of_hpi.prod()
    hpo_c = of_hpo.cons()

    def bind_shim(handle, col: int):
        handle.endpoint = RuntimeEndpoint(Tile(col, 0))
        rt._fifos.add(handle)

    # Register every shim endpoint identically across parts 0 (lx), 1 (ax), 2 (lm)
    # so all three instruction streams target the exact same layer.xclbin array graph.
    bind_shim(lni_p, 0)
    bind_shim(lno_c, 0)
    for c in range(N_CORES):
        bind_shim(w_ps[c], c)
        bind_shim(y_cs[c], c)
    bind_shim(x_p, 1)
    bind_shim(side_p, 2)
    bind_shim(gact_p, 3)
    bind_shim(gout_c, 2)
    bind_shim(pout_c, 1)
    bind_shim(ain_p, 5)
    bind_shim(aout_c, 4)
    for j, h in enumerate(ogj_cs):
        bind_shim(h, OGJ_COLS[j])
    for g_idx, h in enumerate(kw_ps):
        bind_shim(h, KW_COLS[g_idx])
    bind_shim(hpi_p, 7)
    bind_shim(hpo_c, 7)

    with rt.sequence(pool_ty, xres_ty, consts_ty, state_ty, act_ty) as (
        a_pool, c_xres, a_consts, a_state, a_act
    ):
        rt.start(*workers)

        def write_rtp(nbands: int, nheads: int, rest: int = 1):
            def _w(*rs):
                for r in rs:
                    r[0] = np.int32(nbands)
                    r[1] = np.int32(nheads)
                    r[2] = np.int32(DN_SLICES)
                    r[3] = np.int32(rest)
            rt.inline_ops(_w, list(rtp))

        def ln_split_residual_norm(a_out, a_res, a_xm, c_postln):
            hh = HID // 2
            p = Pipeline(rt, 3)
            for i in range(2):
                p.fill(lni_p, 0, c_xres, bt(HID, i * hh, hh))
                p.fill(lni_p, 0, a_act, bt(ACT_T, a_out + i * ELN, ELN))
            p.drain(lno_c, 0, a_act, bt(ACT_T, a_res, HID * 4))
            p.finish()
            p.fill(lni_p, 0, a_act, bt(ACT_T, a_res, HID * 4))
            p.fill(lni_p, 0, a_consts, bt(CONSTS_T, c_postln, ELN))
            p.drain(lno_c, 0, a_act, bt(ACT_T, a_xm, ELN))
            p.finish()

        def ln_split_close(a_res, a_out2, a_out2b):
            p = Pipeline(rt, 3)
            for i in range(2):
                p.fill(lni_p, 0, a_act, bt(ACT_T, a_res + i * ELN, ELN))
                p.fill(lni_p, 0, a_act, bt(ACT_T, a_out2 + i * ELN, ELN))
                p.fill(lni_p, 0, a_act, bt(ACT_T, a_out2b + i * ELN, ELN))
            p.drain(lno_c, 0, c_xres, bt(HID, 0, HID))
            p.finish()

        y_keys = [(id(y_cs[c]), c, 1) for c in range(N_CORES)]

        def ffn_sequence(pw, px, py, a_xm, a_h, a_out2, a_out2b, a_ht):
            px.fill(x_p, 1, a_act, bt(ACT_T, a_xm, XM_ELEMS * ELEM))
            for c in range(N_CORES):
                py.drain(y_cs[c], c, a_act, bt(ACT_T, a_h + c * UP_PC * YB, UP_PC * YB))
            for j in range(UP_PC):
                for c in range(N_CORES):
                    pw.fill(w_ps[c], c, a_pool, bt(POOL_BYTES, POOL_FFN_UP + (c * UP_PC + j) * BB_HID, BB_HID))
                    pw.fill(w_ps[c], c, a_pool, bt(POOL_BYTES, POOL_FFN_GATE + (c * UP_PC + j) * BB_HID, BB_HID))
            py.finish(*y_keys)

            # Down piece 0 (K=8192) + parallel HPREP for piece 1 (K=9216)
            px.fill(x_p, 1, a_act, bt(ACT_T, a_h, DOWN_SPLIT[0] * 4))
            ph = Pipeline(rt, 3)
            ph.fill(hpi_p, 7, a_act, bt(ACT_T, a_h + DOWN_SPLIT[0] * 4, DOWN_SPLIT[1] * 4))
            ph.drain(hpo_c, 7, a_act, bt(ACT_T, a_ht, H1_X * ELEM))
            bb_k0 = (BAND_ROWS * DOWN_SPLIT[0] // 8192) * TILE
            for c in range(N_CORES):
                pw.fill(w_ps[c], c, a_pool, piece_tap(POOL_FFN_DOWN + c * DOWN_PC * BB_FF, BB_FF, bb_k0, DOWN_PC))
                py.drain(y_cs[c], c, a_act, bt(ACT_T, a_out2 + c * DOWN_PC * YB, DOWN_PC * YB))

            # Down piece 1 (from HPREP table in act[a_ht])
            ph.finish()
            px.fill(x_p, 1, a_act, bt(ACT_T, a_ht, H1_X * ELEM))
            bb_k1 = (BAND_ROWS * DOWN_SPLIT[1] // 8192) * TILE
            for c in range(N_CORES):
                pw.fill(w_ps[c], c, a_pool, piece_tap(POOL_FFN_DOWN + c * DOWN_PC * BB_FF + bb_k0, BB_FF, bb_k1, DOWN_PC))
                py.drain(y_cs[c], c, a_act, bt(ACT_T, a_out2b + c * DOWN_PC * YB, DOWN_PC * YB))

        if part == 0:
            # ---- Linear-attention layer (lx) ----
            write_rtp(NBANDS_LIN, DN_HEADS_PC, 1)
            tg_ln = rt.task_group()
            rt.fill(lni_p, c_xres, tap=bt(HID, 0, HID), task_group=tg_ln, wait=True, placement=Tile(0, 0))
            rt.fill(lni_p, a_consts, tap=bt(CONSTS_T, C_LNW, ELN), task_group=tg_ln, wait=True, placement=Tile(0, 0))
            rt.drain(lno_c, a_act, tap=bt(ACT_T, A_XN, ELN), task_group=tg_ln, wait=True, placement=Tile(0, 0))
            pw, py, px = Pipeline(rt, 3), Pipeline(rt, 3), Pipeline(rt, 3)
            for c in range(N_CORES):
                pw.fill(w_ps[c], c, a_pool, bt(POOL_BYTES, POOL_QKV + c * QKV_PC * BB_HID, QKV_PC * BB_HID))
            rt.finish_task_group(tg_ln)
            px.fill(x_p, 1, a_act, bt(ACT_T, A_XN, (XN_ELEMS + 1) * ELEM))
            for c in range(N_CORES):
                pw.fill(w_ps[c], c, a_pool, bt(POOL_BYTES, POOL_Z + c * Z_PC * BB_HID, Z_PC * BB_HID))
                py.drain(y_cs[c], c, a_act, bt(ACT_T, A_QKV + c * QKV_PC * YB, QKV_PC * YB))
                py.drain(y_cs[c], c, a_act, bt(ACT_T, A_Z + c * Z_PC * YB, Z_PC * YB))
            ps = Pipeline(rt, 3)
            off = 0
            for h, ntiles in enumerate(AB_TILES):
                ps.fill(side_p, 2, a_act, bt(ACT_T, A_XN + h * ELEM, ELEM))
                for reg in (SIDE_ALPHA, SIDE_BETA):
                    ps.fill(side_p, 2, a_consts, bt(CONSTS_T, C_SIDE + reg + off, ntiles * ELEM))
                off += ntiles * ELEM
            ps.fill(side_p, 2, a_consts, bt(CONSTS_T, C_SIDE + SIDE_SMALL, ELEM))
            ps.fill(side_p, 2, a_consts, bt(CONSTS_T, C_SIDE + SIDE_CONV, GLUE_SIDE_BYTES - SIDE_CONV))

            py.finish_oldest(*y_keys)
            pipe = Pipeline(rt, 3)
            for tt in range(NT):
                pipe.drain(gout_c, 2, a_state, rows3(tt))
                if tt >= KEY_TILES:
                    pipe.drain(gout_c, 2, a_act,
                               bt(ACT_T, A_VEC + (tt - KEY_TILES) * HEADS_PER_TILE * RECORD_BYTES,
                                  HEADS_PER_TILE * RECORD_BYTES))
                pipe.fill(gact_p, 3, a_act, bt(ACT_T, A_QKV + tt * CONV_TILE * 4, CONV_TILE * 4))
                pipe.fill(gact_p, 3, a_state, rows3(tt))
            pipe.finish()
            ps.finish()

            # DeltaNet + overlapped post
            pp = Pipeline(rt, 3)
            pp.fill(side_p, 2, a_consts, bt(CONSTS_T, C_NW, ELEM))

            def post_group(g_idx: int):
                pp.drain(pout_c, 1, a_act, bt(ACT_T, A_OG + g_idx * G * 2, G * 2))
                pp.fill(side_p, 2, a_act, bt(ACT_T, A_O + g_idx * G * 4, G * 4))
                pp.fill(side_p, 2, a_act, bt(ACT_T, A_Z + g_idx * G * 4, G * 4))

            def s_read2(s_off: int) -> TensorAccessPattern:
                return TensorAccessPattern((1, STATE_T), s_off, [2, 1, DN_SLICES, TILE], [0, 0, DN_SLICE, 1])

            for h in range(DN_HEADS_PC):
                for c in range(N_CORES):
                    hd = h * N_CORES + c
                    s_off = STATE_S_OFF + hd * S_HEAD_BYTES
                    pw.fill(w_ps[c], c, a_act, bt(ACT_T, A_VEC + hd * RECORD_BYTES, TILE))
                    pw.fill(w_ps[c], c, a_state, s_read2(s_off))
                    py.drain(y_cs[c], c, a_state, bt(STATE_T, s_off, S_HEAD_BYTES))
                    py.drain(y_cs[c], c, a_act, bt(ACT_T, A_O + hd * O_HEAD_BYTES, O_HEAD_BYTES))
                if h:
                    py.finish_oldest(*y_keys)
                    post_group(h - 1)
            py.finish(*y_keys)
            post_group(DN_HEADS_PC - 1)
            pp.finish()

            # Output projection
            px.fill(x_p, 1, a_act, bt(ACT_T, A_OG, ELEM))
            px.fill(x_p, 1, a_act, bt(ACT_T, A_OG, OG_ELEMS * ELEM))
            for c in range(N_CORES):
                pw.fill(w_ps[c], c, a_consts, bt(CONSTS_T, C_WOUT + c * OUT_PC * BB_OUT, OUT_PC * BB_OUT))
                py.drain(y_cs[c], c, a_act, bt(ACT_T, A_OUT + c * OUT_PC * YB, OUT_PC * YB))
            py.finish()
            ln_split_residual_norm(A_OUT, A_RES, A_XM, C_POSTLN)
            ffn_sequence(pw, px, py, A_XM, A_H, A_OUT2, A_OUT2B, A_QKV)
            py.finish()
            ln_split_close(A_RES, A_OUT2, A_OUT2B)
            pw.finish()
            px.finish()

        elif part == 1:
            # ---- Full-attention layer (ax) ----
            write_rtp(NBANDS_FULL, 0, 1)

            def w_regions(c: int):
                return [
                    (POOL_Q + c * Q_PC * BB_HID, Q_PC * BB_HID),
                    (POOL_GATE + c * Q_PC * BB_HID, Q_PC * BB_HID),
                    (POOL_K + c * KV_PC * BB_HID, KV_PC * BB_HID),
                    (POOL_V + c * KV_PC * BB_HID, KV_PC * BB_HID),
                    (POOL_O + c * O_PC * BB_OUT, O_PC * BB_OUT),
                ]

            def y_regions(c: int):
                qb, kb = Q_PC * YB, KV_PC * YB
                return [
                    (AA_QG + c * qb, qb),
                    (AA_QG + QW * 4 + c * qb, qb),
                    (AA_KVN + c * kb, kb),
                    (AA_KVN + KVW * 4 + c * kb, kb),
                    (AA_OUT + c * O_PC * YB, O_PC * YB),
                ]

            tg_ln = rt.task_group()
            rt.fill(lni_p, c_xres, tap=bt(HID, 0, HID), task_group=tg_ln, wait=True, placement=Tile(0, 0))
            rt.fill(lni_p, a_consts, tap=bt(CONSTS_T, CA_LNW, ELN), task_group=tg_ln, wait=True, placement=Tile(0, 0))
            rt.drain(lno_c, a_act, tap=bt(ACT_T, AA_XN, ELN), task_group=tg_ln, wait=True, placement=Tile(0, 0))
            pw, py, px = Pipeline(rt, 3), Pipeline(rt, 3), Pipeline(rt, 3)
            for c in range(N_CORES):
                pw.fill(w_ps[c], c, a_pool, bt(POOL_BYTES, *w_regions(c)[0]))
            rt.finish_task_group(tg_ln)
            px.fill(x_p, 1, a_act, bt(ACT_T, AA_XN, (XN_ELEMS + 1) * ELEM))
            for c in range(N_CORES):
                for off, n in w_regions(c)[1:3]:
                    pw.fill(w_ps[c], c, a_pool, bt(POOL_BYTES, off, n))
                for off, n in y_regions(c)[:3]:
                    py.drain(y_cs[c], c, a_act, bt(ACT_T, off, n))
            for c in range(N_CORES):
                pw.fill(w_ps[c], c, a_pool, bt(POOL_BYTES, *w_regions(c)[3]))
                py.drain(y_cs[c], c, a_act, bt(ACT_T, *y_regions(c)[3]))

            pa_out, pa_in, pk = Pipeline(rt, 3), Pipeline(rt, 3), Pipeline(rt, 3)
            # New KV row drain (placeholder offset KV_ROW -> patched by attnpos)
            pa_out.drain(aout_c, 4, a_state, bt(STATE_T, KV_ROW, KV_ROW))
            for j, grp in enumerate(OG_GROUPS):
                pa_out.drain(ogj_cs[j], OGJ_COLS[j], a_act,
                             bt(ACT_T, AA_OG + grp[0] * OG_BYTES, len(grp) * OG_BYTES))
            pa_in.fill(ain_p, 5, a_consts, bt(CONSTS_T, CA_META, E_A))
            # Position record fill (placeholder offset ACT_PTAB_OFF + PTAB_ROW in act_bo -> patched by attnpos)
            pa_in.fill(ain_p, 5, a_act, bt(ACT_T, ACT_PTAB_OFF + PTAB_ROW, PTAB_ROW))
            # Two KV-slice window fills (compiled for 1 block of RB=4 rows -> length & base patched by attnpos)
            for g_idx in range(2):
                pk.fill(kw_ps[g_idx], KW_COLS[g_idx], a_state,
                        TensorAccessPattern((1, STATE_T), g_idx * KVS * HD * 2,
                                            [1, RB, 2, KVS * HD * 2], [0, KV_ROW, KV_ROW // 2, 1]))
            pa_in.fill(ain_p, 5, a_act, bt(ACT_T, AA_QG, QW * 4))
            py.finish(*y_keys)
            for c in range(N_CORES):
                pw.fill(w_ps[c], c, a_pool, bt(POOL_BYTES, *w_regions(c)[4]))
                py.drain(y_cs[c], c, a_act, bt(ACT_T, *y_regions(c)[4]))
            pa_in.fill(ain_p, 5, a_act, bt(ACT_T, AA_KVN, KVW * 4))
            pa_in.fill(ain_p, 5, a_act, bt(ACT_T, AA_KVN + KVW * 4, KVW * 4))
            pa_in.fill(ain_p, 5, a_act, bt(ACT_T, AA_QG + QW * 4, QW * 4))
            pa_out.finish()

            px.fill(x_p, 1, a_act, bt(ACT_T, AA_OG, ELEM))
            px.fill(x_p, 1, a_act, bt(ACT_T, AA_OG, OG_ELEMS * ELEM))
            py.finish()
            ln_split_residual_norm(AA_OUT, AA_RES, AA_XM, CA_POSTLN)
            ffn_sequence(pw, px, py, AA_XM, AA_H, AA_OUT2, AA_OUT2B, AA_QG)
            py.finish()
            ln_split_close(AA_RES, AA_OUT2, AA_OUT2B)
            pw.finish()
            px.finish()
            pa_in.finish()
            pk.finish()

        else:
            # ---- Part 2: Final RMSNorm + rotated ternary LM head (lm) ----
            write_rtp(LM_BANDS_PC, 0, 0)
            tg_ln = rt.task_group()
            rt.fill(lni_p, c_xres, tap=bt(HID, 0, HID), task_group=tg_ln, wait=True, placement=Tile(0, 0))
            rt.fill(lni_p, a_consts, tap=bt(CONSTS_T, 0, ELN), task_group=tg_ln, wait=True, placement=Tile(0, 0))
            rt.drain(lno_c, a_act, tap=bt(ACT_T, 0, ELN), task_group=tg_ln, wait=True, placement=Tile(0, 0))
            pw, py, px = Pipeline(rt, 3), Pipeline(rt, 3), Pipeline(rt, 3)
            for c in range(N_CORES):
                pw.fill(w_ps[c], c, a_pool,
                        bt(LM_POOL, c * LM_BANDS_PC * BB_HID, LM_BANDS_PC * BB_HID))
                py.drain(y_cs[c], c, a_state,
                         bt(STATE_T, c * LM_BANDS_PC * YB, LM_BANDS_PC * YB))
            rt.finish_task_group(tg_ln)
            px.fill(x_p, 1, a_act, bt(ACT_T, 0, (XN_ELEMS + 1) * ELEM))
            # Flush norm helper stages 2 & 3 on scratch so it parks back at stage 1
            pj = Pipeline(rt, 3)
            for n_in in (2, 2, 3, 3, 3):
                for _ in range(n_in):
                    pj.fill(lni_p, 0, a_act, bt(ACT_T, 0, ELN))
                pj.drain(lno_c, 0, a_act, bt(ACT_T, LM_JUNK, ELN))
            pj.finish()
            py.finish()
            pw.finish()
            px.finish()

    return Program(NPU2(), rt).resolve_program(SequentialPlacer())


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("0", "1", "2"):
        sys.exit(f"usage: {sys.argv[0]} <part: 0|1|2>")
    print(build_module(int(sys.argv[1])))


if __name__ == "__main__":
    main()
