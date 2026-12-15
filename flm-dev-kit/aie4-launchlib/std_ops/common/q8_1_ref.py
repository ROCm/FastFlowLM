#
# common/q8_1_ref.py -- CPU reference of Q8_1 (288 B / 256 values, 32B-aligned) on AIE4 (npu3).
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The CPU reference of Q8_1 for all Q8_1 ops. C++ copy: q8_1_ref.hpp.

Layout of one 256-value group (288 B = 9 x 32 B = 72 int32 words, 32-byte aligned):
  bytes   0..255 : int8 qs[256]     (8 sub-blocks b=0..7 of 32 int8 values in [-127, 127])
  bytes 256..271 : uint16 d[8]      (8 bf16 scales: d[b] = to_bf16(max_i |x[32b+i]| / 127.0f))
  bytes 272..287 : uint16 s[8]      (8 bf16 sums:   s[b] = to_bf16(from_bf16(d[b]) * sum_i qs[32b+i]))
Value: y[32b + i] = float(qs[32b + i]) * from_bf16(d[b]).
"""
import numpy as np

BLK = 32
GRP = 256
SUBS = GRP // BLK
GRP_BYTES = 288


def ftz(a):
    a = np.asarray(a, np.float32)
    return np.where(np.abs(a) < np.float32(2.0 ** -126), np.float32(0.0), a).astype(np.float32)


def to_bf16(a):
    u = np.asarray(a, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def from_bf16(b):
    return (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(np.float32)


def quantize(x):
    """fp32 [..., K] (K % 32 == 0) -> (qs int8 [..., K], d uint16 [..., K/32], s uint16 [..., K/32])."""
    x = ftz(np.ascontiguousarray(x, np.float32))
    shp = x.shape
    v = x.reshape(-1, BLK)
    amax = np.max(np.abs(v), axis=1)
    d = to_bf16(amax * np.float32(1.0 / 127.0))
    df = from_bf16(d)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_d = np.where(df > 0, np.float32(1.0) / df, np.float32(0.0)).astype(np.float32)
    prod = (v * inv_d[:, None]).astype(np.float32)
    q = np.where(df[:, None] > 0, np.clip(np.rint(prod.astype(np.float64)), -127, 127), 0).astype(np.int8)
    sum_q = q.astype(np.int32).sum(axis=1).astype(np.float32)
    s = to_bf16(df * sum_q)
    bshp = shp[:-1] + (shp[-1] // BLK,)
    return q.reshape(shp), d.reshape(bshp), s.reshape(bshp)


def dequantize(qs, d):
    """(qs int8 [..., K], d uint16 [..., K/32]) -> fp32 [..., K]."""
    df = np.repeat(from_bf16(d), BLK, axis=-1)
    return ftz(np.asarray(qs, np.float32) * df)


def pack288(qs, d, s=None):
    """(qs [..., K], d [..., K/32], s [..., K/32]) with K % 256 == 0 -> uint8 [..., K/256*288]."""
    qs = np.asarray(qs, np.int8)
    assert qs.shape[-1] % GRP == 0
    out_shp = qs.shape[:-1] + (qs.shape[-1] // GRP * GRP_BYTES,)
    qb = qs.reshape(-1, GRP).view(np.uint8)
    db = np.asarray(d, np.uint16).reshape(-1, SUBS).view(np.uint8)
    sb = np.zeros_like(db) if s is None else np.asarray(s, np.uint16).reshape(-1, SUBS).view(np.uint8)
    return np.concatenate([qb, db, sb], axis=1).reshape(out_shp)


def unpack288(u):
    """uint8 [..., G*288] -> (qs int8 [..., G*256], d uint16 [..., G*8], s uint16 [..., G*8])."""
    u = np.ascontiguousarray(u, np.uint8)
    assert u.shape[-1] % GRP_BYTES == 0
    ng = u.shape[-1] // GRP_BYTES
    lead = u.shape[:-1]
    g = u.reshape(-1, GRP_BYTES)
    qs = g[:, :256].view(np.int8).copy().reshape(lead + (ng * GRP,))
    d = g[:, 256:272].view(np.uint16).copy().reshape(lead + (ng * SUBS,))
    s = g[:, 272:288].view(np.uint16).copy().reshape(lead + (ng * SUBS,))
    return qs, d, s


def round_q8_1(x):
    """fp32 [..., K] (K % 256 == 0) -> (u uint8 [..., K/256*288], y fp32 [..., K])."""
    qs, d, s = quantize(x)
    return pack288(qs, d, s), dequantize(qs, d)


if __name__ == "__main__":
    N = 16 * GRP
    st = 123456789
    xs = []
    for i in range(N):
        st = (st * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        iv = np.int32(np.uint32(st >> 33))
        v = np.float32(float(iv) / float(1 << 29))
        if 256 <= i < 288:
            v = np.float32(0.0)
        if i == 513:
            v = np.float32(v * 25.0)
        xs.append(v)
    x = np.array(xs, dtype=np.float32)
    u, y = round_q8_1(x)
    qs, d, s = unpack288(u)
    assert np.array_equal(y, dequantize(qs, d))
    h = 0xCBF29CE484222325
    for b in u.tobytes():
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    print(f"q8_1_ref.py PASS hash=0x{h:016x}")
