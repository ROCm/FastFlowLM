# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""E' layout (W_ih0 . emb precomputed per token in DDR, fetched by a hub-written shim BD; no table in L2).
Lap of an L core = 130 weight chunks [W_hh0 40][W_hh1 40][W_ih1 40][W_p 10]; RES of them from the north ring.
Shim-fed cores get 2 E' chunks first (4 rows of 1440 B by the stride trick, the last row is the token's)."""
from dec_layout import WCHUNK, COLS, REC, OUT, HUB_PRO_RECS, PRO_CH

LAP, RES, E_CH = 130, 80, 2
DCH = LAP - RES
E_ROW = 1440
E_ROWS = 1027          # row = token + 2 (the stride trick needs both offsets >= 1 row)
E_TABLE = E_ROWS * E_ROW


def res_at(i):
    return ((i + 1) * RES) // LAP > (i * RES) // LAP


RES_IDX = [i for i in range(LAP) if res_at(i)]
D_IDX = [i for i in range(LAP) if not res_at(i)]
assert len(RES_IDX) == RES

STREAMS = [("P1", DCH), ("P2", RES)]
for _c in range(COLS):
    STREAMS.append((f"U{_c}", RES))
    if _c > 0:
        STREAMS.append((f"V{_c}", RES))
STREAM_AT = {}
_at = 0
for _n, _len in STREAMS:
    STREAM_AT[_n] = (_at, _len)
    _at += _len
L2_CHUNKS = _at
MT_BOUND = [(L2_CHUNKS * c * 2 + COLS) // (2 * COLS) for c in range(COLS + 1)]
MT_CHUNKS = [MT_BOUND[c + 1] - MT_BOUND[c] for c in range(COLS)]
assert max(MT_CHUNKS) * WCHUNK <= 512 * 1024


def pieces(name):
    a, n = STREAM_AT[name]
    out = []
    while n > 0:
        m = max(c for c in range(COLS) if MT_BOUND[c] <= a)
        take = min(n, MT_BOUND[m + 1] - a)
        out.append((m, (a - MT_BOUND[m]) * WCHUNK, take * WCHUNK))
        a += take
        n -= take
    return out


def ports(c):
    return 3 if c == 0 else 2


def stream_of(c, port):
    if port == 0:
        return f"U{c}"
    if c == 0:
        return "P1" if port == 1 else "P2"
    return f"V{c}"


for _c in range(COLS):
    for _p in range(ports(_c)):
        for _m, _o, _b in pieces(stream_of(_c, _p)):
            assert abs(_m - _c) <= 1, (_c, _p, _m)

L2_BYTES = L2_CHUNKS * WCHUNK
HUB_PRO_OFF = L2_BYTES
HUB_PRO_BYTES = HUB_PRO_RECS * REC
CORE_PRO_BYTES = PRO_CH * WCHUNK
CORE_LAP_BYTES = DCH * WCHUNK
CORE_BYTES = CORE_PRO_BYTES + CORE_LAP_BYTES
CORES_OFF = HUB_PRO_OFF + HUB_PRO_BYTES
E_OFF = CORES_OFF + 15 * CORE_BYTES
WEIGHTS_BYTES = E_OFF + 15 * E_TABLE


def core_off(l):
    return CORES_OFF + (l - 1) * CORE_BYTES


def e_off(l):
    return E_OFF + (l - 1) * E_TABLE


if __name__ == "__main__":
    print("L2 chunks", L2_CHUNKS, "bounds", MT_BOUND, "sizes", MT_CHUNKS)
    for c in range(COLS):
        print(c, [pieces(stream_of(c, p)) for p in range(ports(c))])
    print("weights bytes", WEIGHTS_BYTES)
