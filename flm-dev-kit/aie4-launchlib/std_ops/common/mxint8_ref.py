#
# common/mxint8_ref.py -- the CPU reference of MXINT8 on AIE4 (npu3), bit-exact to HW.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The one CPU reference of MXINT8 for all MXINT8 ops. C++ copy: mxint8_ref.hpp.
Run `python mxint8_ref.py` for the self test (HW golden hashes).

Format. A block is 32 values: an E8M0 exponent E and 32 int8 mantissas m.
  value = m / 64 * 2^(E - 127)
  33 B block (MMAC operand, DMA moves it as plain bytes): [E][m0 .. m31].
  36 B unit (output of fifo_st_push_conv_v64mxint8_ebs32): 4 x [E][8 m].

quantize (fp32 -> MXINT8, the HW conv rule):
  - Denormal inputs are zero (DAZ).
  - E = max exponent field of the block. Inf counts as 254. A NaN in the block gives E = 255.
    An all-zero block gives E = 0.
  - m = clamp(RNE(v * 2^(133 - E)), -127, 127). No E bump when m rounds up to 128.
  - Inf -> +-127. NaN -> +-127 by its sign bit.

dequantize (MXINT8 -> fp32): m / 64 * 2^(E - 127), output denormals flush to +0 (FTZ).
  E = 255 gives NaN (OCP MX rule, not HW-tested).

mx_matmul (C = A x B^T with the MX MMAC, fp32 acc). A is (M, K), B is (N, K), both
blocked along K. Per MMAC step k (64 K = blocks 2k, 2k+1):
  - G = sums of 8 consecutive products as integers. S_b = Ea + Eb per block (E counts
    when m = 0). Smax = max over the 2 blocks.
  - lsb = 2^(Smax - 277). If acc != 0: lsb = max(lsb, ulp_fp32(acc)).
  - t = sum over groups of RNE(G * 2^(S_b - 266) / lsb) * lsb.
  - acc = FTZ(RNE_fp32(RNE(acc / lsb) * lsb + t)). The first step starts with acc = 0. Steps run in K order.
The result depends on this pairing and order: a kernel that splits K must keep it.
"""
import numpy as np

BLK = 32
NAN_E = 255


def quantize(x):
    """fp32 [..., K] -> (m int8 [..., K], E uint8 [..., K/32])."""
    x = np.ascontiguousarray(x, np.float32)
    shp = x.shape
    x = x.reshape(-1, BLK)
    b = x.view(np.uint32)
    ef = ((b >> 23) & 0xFF).astype(np.int64)
    fr = b & 0x7FFFFF
    neg = (b >> 31) != 0
    nan = (ef == 255) & (fr != 0)
    inf = (ef == 255) & (fr == 0)
    E = np.where(inf, 254, ef).max(1)
    E = np.where(nan.any(1), NAN_E, E)
    with np.errstate(invalid='ignore'):
        v = np.where((ef == 0) | (ef == 255), 0.0, np.nan_to_num(x.astype(np.float64)))
    m = np.clip(np.round(v * np.exp2(133.0 - E[:, None])), -127, 127)
    m = np.where(inf | nan, np.where(neg, -127, 127), m)
    return m.astype(np.int8).reshape(shp), E.astype(np.uint8).reshape(shp[:-1] + (shp[-1] // BLK,))


def ftz(a):
    """fp32 array: denormals -> +0."""
    a = np.asarray(a, np.float32)
    return np.where(np.abs(a) < np.float32(2.0 ** -126), np.float32(0), a).astype(np.float32)


def dequantize(m, E):
    """(m [..., K], E [..., K/32]) -> fp32 [..., K]."""
    Ef = np.repeat(np.asarray(E, np.int64), BLK, -1)
    with np.errstate(over='ignore', invalid='ignore'):
        v = (np.asarray(m, np.float64) / 64 * np.exp2(Ef - 127.0)).astype(np.float32)
    return np.where(Ef == NAN_E, np.float32(np.nan), ftz(v)).astype(np.float32)


def to_bf16(a):
    """fp32 -> bf16 bits (uint16), RNE (the HW to_v64bfloat16 on finite values)."""
    u = np.asarray(a, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def pack33(m, E):
    """(m [R, K], E [R, K/32]) -> uint8 [R*K/32, 33] blocks [E][32 m]."""
    m = np.asarray(m, np.int8).reshape(-1, BLK).view(np.uint8)
    return np.concatenate([np.asarray(E, np.uint8).reshape(-1, 1), m], 1)


def pack36(m, E):
    """(m, E) -> uint8 [nblocks, 36], the conv output unit 4 x [E][8 m]."""
    m = np.asarray(m, np.int8).reshape(-1, 4, 8).view(np.uint8)
    e = np.repeat(np.asarray(E, np.uint8).reshape(-1, 1, 1), 4, 1)
    return np.concatenate([e, m], 2).reshape(-1, 36)


def unpack36(u):
    """uint8 [nblocks*36] -> (m int8 [nblocks, 32], E uint8 [nblocks])."""
    u = np.asarray(u, np.uint8).reshape(-1, 4, 9)
    return u[:, :, 1:].reshape(-1, BLK).view(np.int8), u[:, 0, 0].copy()


def mx_matmul(Am, Ae, Bm, Be):
    """A (M, K) int8 + Ae (M, K/32); B (N, K) int8 + Be (N, K/32) -> C fp32 (M, N). K % 64 == 0."""
    Am = np.asarray(Am, np.int64); Bm = np.asarray(Bm, np.int64)
    M, K = Am.shape; N = Bm.shape[0]
    assert K % 64 == 0 and Bm.shape[1] == K
    G = (Am[:, None, :] * Bm[None, :, :]).reshape(M, N, K // 8, 8).sum(-1)
    S = np.asarray(Ae, np.int64)[:, None, :] + np.asarray(Be, np.int64)[None, :, :]
    Sg = np.repeat(S, 4, -1)
    acc = np.zeros((M, N))
    for k in range(K // 64):
        g = slice(8 * k, 8 * k + 8)
        lsb = S[:, :, 2 * k:2 * k + 2].max(-1) - 277.0
        e = np.frexp(acc)[1]
        lsb = np.where(acc == 0, lsb, np.maximum(lsb, e - 24.0))
        t = np.round(G[:, :, g] * np.exp2(Sg[:, :, g] - 266 - lsb[..., None])).sum(-1) * np.exp2(lsb)
        with np.errstate(over='ignore'):
            acc = ftz(np.round(acc / np.exp2(lsb)) * np.exp2(lsb) + t).astype(np.float64)
    return acc.astype(np.float32)


# ---- self test: portable LCG inputs (same in mxint8_ref.hpp), FNV-1a hashes of HW output ----
class Lcg:
    def __init__(self, seed):
        self.s = seed & (2 ** 64 - 1)

    def next(self):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) & (2 ** 64 - 1)
        return self.s >> 33


def fnv64(buf):
    h = 0xcbf29ce484222325
    for c in np.ascontiguousarray(buf).view(np.uint8).tobytes():
        h = ((h ^ c) * 0x100000001b3) & (2 ** 64 - 1)
    return h


def gen_quant_input(nblk=128, seed=1):
    """fp32 [nblk*32]: raw bits (NaN/Inf/denormal), tiny, scaled ints, RNE ties."""
    r = Lcg(seed); out = np.zeros((nblk, BLK), np.uint32)
    for b in range(nblk):
        kind, s = b % 4, int(r.next() % 61) - 30
        for i in range(BLK):
            u = r.next()
            if kind == 0:
                w = ((u << 1) | (r.next() & 1)) & 0xFFFFFFFF
            elif kind == 1:
                w = (u & 0x807FFFFF) | ((r.next() % 4) << 23)
            elif kind == 2:
                w = int(np.float32((int(u % 2001) - 1000) / 1000.0 * 2.0 ** s).view(np.uint32))
            else:
                w = int(np.float32(64.0 if i == 0 else (int(u % 256) - 128) + 0.5).view(np.uint32))
            out[b, i] = w
    return out.view(np.float32).reshape(-1)


def gen_mm_input(M=64, K=256, N=64, seed=2):
    """A (M, K), B (N, K): m in [-127, 127], E in [107, 147], every 7th block m = 0."""
    r = Lcg(seed)
    def mk(R):
        m = np.array([int(r.next() % 255) - 127 for _ in range(R * K)]).reshape(-1, BLK)
        e = np.array([107 + int(r.next() % 41) for _ in range(R * K // BLK)])
        m[::7] = 0
        return m.reshape(R, K), e.reshape(R, K // BLK)
    Am, Ae = mk(M); Bm, Be = mk(N)
    return Am, Ae, Bm, Be


# HW golden hashes (2026-11-19, npu3, bench in <work>/r2/mxint8/stage0/bench).
HASH_QUANT = 0x92f5e0e0eb80e002   # fnv64(pack33(quantize(gen_quant_input())))   HW: quant a4 kernel
HASH_MM = 0xf687c0daedb5981f   # fnv64(mx_matmul(*gen_mm_input()) fp32)        HW: MX MMAC asm tile
HASH_DEQ = 0x8b8bd982dcf07801   # fnv64(dequantize(A[:, :64], Ae[:, :2]) fp32)  HW: identity-MMAC deq


def self_test():
    m, E = quantize(np.array([64.0, 0.5, -0.5, 1.5, 127.5, -127.5, 1e-40, -0.0] + [0.0] * 24, np.float32))
    assert E[0] == 133 and list(m[:8]) == [64, 0, 0, 2, 127, -127, 0, 0], (E, m[:8])
    assert dequantize(m, E)[0] == 64.0
    q = pack33(*quantize(gen_quant_input()))
    Am, Ae, Bm, Be = gen_mm_input()
    res = {'quant': (fnv64(q), HASH_QUANT), 'mm': (fnv64(mx_matmul(Am, Ae, Bm, Be)), HASH_MM),
           'deq': (fnv64(dequantize(Am[:, :64], Ae[:, :2])), HASH_DEQ)}
    for k, (got, want) in res.items():
        print(f'{k:6s} {got:#018x}', 'OK' if got == want else f'FAIL want {want}')
    return all(g == w for g, w in res.values())


if __name__ == '__main__':
    raise SystemExit(0 if self_test() else 1)
