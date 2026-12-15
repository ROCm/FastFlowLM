# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Layout of the (a)/(b) design (numbers only, no numpy needed); the engine (npu/parakeet_tdt_dec_npu.cpp) has the same numbers."""
WCHUNK = 2880
LAP, RES, PRO_CH, TBL_CH = 170, 64, 20, 34
DCH = LAP - RES
COLS = 8
REC, OUT = 1344, 4288
HUB_PRO_RECS = 39


def res_at(i):
    return i >= 16 and ((i - 15) * RES) // 154 > ((i - 16) * RES) // 154


RES_IDX = [i for i in range(LAP) if res_at(i)]
D_IDX = [i for i in range(LAP) if not res_at(i)]
assert len(RES_IDX) == RES

# L2 streams, in chunks: P1 / P2 = the D / resident chunks of (0,2); U_c = table slice c + resident chunks of (c,4); V_c = resident
# chunks of (c,2), c >= 1
STREAMS = [("P1", DCH), ("P2", RES)]
for _c in range(COLS):
    STREAMS.append((f"U{_c}", TBL_CH + RES))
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
    """the stream as (memtile, byte offset in it, bytes), split at memtile bounds"""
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
    """memtile c's MM2S0 sends U_c, MM2S1 sends V_c; memtile 0: MM2S1 P1, MM2S2 P2"""
    if port == 0:
        return f"U{c}"
    if c == 0:
        return "P1" if port == 1 else "P2"
    return f"V{c}"


for _c in range(COLS):
    for _p in range(ports(_c)):
        for _m, _o, _b in pieces(stream_of(_c, _p)):
            assert abs(_m - _c) <= 1, (_c, _p, _m)

# weights BO: [L2 image][hub prologue records][15 shim-fed L cores l = 1..15: prologue 20 chunks, D lap 106 chunks]
L2_BYTES = L2_CHUNKS * WCHUNK
HUB_PRO_OFF = L2_BYTES
HUB_PRO_BYTES = HUB_PRO_RECS * REC
CORE_PRO_BYTES = PRO_CH * WCHUNK
CORE_LAP_BYTES = DCH * WCHUNK
CORE_BYTES = CORE_PRO_BYTES + CORE_LAP_BYTES
CORES_OFF = HUB_PRO_OFF + HUB_PRO_BYTES
WEIGHTS_BYTES = CORES_OFF + 15 * CORE_BYTES


def core_off(l):
    assert 1 <= l <= 15
    return CORES_OFF + (l - 1) * CORE_BYTES


def mt_load_halves(c):
    """(DDR offset, memtile offset, bytes) for memtile c's two load channels"""
    n = MT_CHUNKS[c]
    h = n // 2
    base = MT_BOUND[c] * WCHUNK
    return [(base, 0, h * WCHUNK), (base + h * WCHUNK, h * WCHUNK, (n - h) * WCHUNK)]


if __name__ == "__main__":
    print("L2 chunks", L2_CHUNKS, "bounds", MT_BOUND, "sizes", MT_CHUNKS)
    for c in range(COLS):
        print(c, [pieces(stream_of(c, p)) for p in range(ports(c))])
    print("weights bytes", WEIGHTS_BYTES, "res idx", RES_IDX[:8], "...")
