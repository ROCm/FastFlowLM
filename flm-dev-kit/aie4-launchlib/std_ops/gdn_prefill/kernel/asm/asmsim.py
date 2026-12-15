# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""asmsim.py: cycle-accurate exposed-pipeline model for gdn_prefill hand asm leaves."""
import re
import numpy as np

VW, SW, AW = 5, 4, 1
WIN = {"acc": (1, 2), "src": (1, 2), "sc": (0, 1)}
GAP = 4

class Hazard(Exception): pass

def ftz32(v):
    v = np.asarray(v, np.float32)
    m = np.abs(v) < np.float32(2.0 ** -126)
    return np.where(m, np.copysign(np.float32(0.0), v), v).astype(np.float32)

def fma32(acc, x, s, sign):
    s64 = s.astype(np.float64) if isinstance(s, np.ndarray) else np.float64(s)
    return ftz32((acc.astype(np.float64) + sign * x.astype(np.float64) * s64).astype(np.float32))

def _rne_shift(x, sh):
    if sh <= 0: return int(x)
    if sh >= 62: return 0
    a = -x if x < 0 else x
    half = 1 << (sh - 1)
    q, r = a >> sh, a & ((1 << sh) - 1)
    if r > half or (r == half and (q & 1)): q += 1
    return -q if x < 0 else q

def mmac_bf16(vec_u16, mat_u16, acc_f32):
    vec = np.asarray(vec_u16, np.uint16).reshape(32)
    mat = np.asarray(mat_u16, np.uint16).reshape(64, 32)
    ve = ((vec >> 7) & 0xff).astype(np.int32)
    vm = np.where(ve != 0, ((vec & 0x7f) | 0x80).astype(np.int64), 0)
    vm = np.where((vec & 0x8000) != 0, -vm, vm)
    me = ((mat >> 7) & 0xff).astype(np.int32)
    mm = np.where(me != 0, ((mat & 0x7f) | 0x80).astype(np.int64), 0)
    mm = np.where((mat & 0x8000) != 0, -mm, mm)
    out = np.zeros(64, np.float32)
    ab = np.asarray(acc_f32, np.float32).view(np.uint32) if acc_f32 is not None else np.zeros(64, np.uint32)
    for n in range(64):
        sgs, sums = [], []
        for g in range(2):
            k0 = g * 16; Sg = int(np.max(ve[k0:k0 + 16] + me[n, k0:k0 + 16])); tot = 0
            for k in range(k0, k0 + 16):
                if vm[k] == 0 or mm[n, k] == 0: continue
                p = int(vm[k]) * int(mm[n, k]); d = Sg - int(ve[k]) - int(me[n, k])
                tot += (p << (9 - d)) if d <= 9 else _rne_shift(p, d - 9)
            sgs.append(Sg); sums.append(tot)
        lexp = max(sgs[0], sgs[1]) - 277; u = int(ab[n]); fa = (u >> 23) & 0xff
        if fa: lexp = max(lexp, fa - 150)
        tot = _rne_shift(sums[0], lexp - (sgs[0] - 277)) + _rne_shift(sums[1], lexp - (sgs[1] - 277))
        if fa: q = _rne_shift((u & 0x7fffff) | 0x800000, lexp - (fa - 150)); tot += -q if (u >> 31) else q
        out[n] = np.ldexp(float(tot), lexp)
    return ftz32(out)

class Sim:
    def __init__(self, mem_bytes=1 << 20):
        self.mem = np.zeros(mem_bytes // 4, np.float32)
        self.regs, self.wid, self.pend, self.stores, self.t = {}, 0, [], [], 0
        self.za = np.zeros((32, 64), np.uint16)
        self.zb = np.zeros((32, 64), np.uint16)
        self.last_za_t = -10**6

    def set(self, r, val, land, clobber=None):
        cl = land if clobber is None else clobber
        self.wid += 1
        self.regs.setdefault(r, []).append((land, val, self.wid, cl))
        m = re.fullmatch(r"y(\d+)", r)
        if m and isinstance(val, np.ndarray) and val.size == 32:
            yi = int(m[1]); u16 = val.view(np.uint16)
            self.wid += 1; self.regs.setdefault(f"x{2 * yi}", []).append((land, u16[:32].copy(), self.wid, cl))
            self.wid += 1; self.regs.setdefault(f"x{2 * yi + 1}", []).append((land, u16[32:].copy(), self.wid, cl))

    def get(self, r, t0, t1=None):
        t1 = t0 if t1 is None else t1
        ws = self.regs.get(r, [])
        def at(t):
            for land, _, _, cl in ws:
                if cl <= t < land: raise Hazard(f"cycle {self.t}: {r} read at {t} in clobber window [{cl}, {land})")
            seen = [w for w in ws if w[0] <= t]
            if not seen: raise Hazard(f"cycle {self.t}: {r} read at {t} before any write")
            last = max(w[0] for w in seen); top = [w for w in seen if w[0] == last]
            if len(top) > 1: raise Hazard(f"cycle {self.t}: two writes of {r} land at {last}")
            return top[0]
        a, b = at(t0), at(t1)
        if a[2] != b[2]: raise Hazard(f"cycle {self.t}: {r} changes in [{t0}, {t1}]")
        return a[1]

    def flush(self, t):
        keep = []
        for land, addr, vals in self.pend:
            if land <= t: self.mem[addr // 4: addr // 4 + len(vals)] = vals
            else: keep.append((land, addr, vals))
        self.pend = keep

    def load(self, addr, nw, t):
        assert addr % 4 == 0 and addr >= 0, f"cycle {t}: bad address {addr:#x}"
        for ti, lo, hi in self.stores:
            if t - ti < GAP and lo < addr + 4 * nw and addr < hi:
                raise Hazard(f"cycle {t}: load of {addr:#x} {t - ti} cycles after store")
        self.flush(t)
        return self.mem[addr // 4: addr // 4 + nw].copy()

    def store(self, addr, vals, t, align=128):
        assert addr % align == 0, f"cycle {t}: store at {addr:#x}"
        arr = np.asarray(vals, np.float32).copy()
        self.stores.append((t, addr, addr + 4 * len(arr)))
        self.pend.append((t + 1, addr, arr))

    def addr(self, a, t):
        m = re.fullmatch(r"\[(p\d)\],\s*#(-?\d+)", a)
        if m: p = self.get(m[1], t); self.set(m[1], p + int(m[2]), t + AW); return p
        m = re.fullmatch(r"\[(p\d)\],\s*(m\d)", a)
        if m: p = self.get(m[1], t); self.set(m[1], p + self.get(m[2], t), t + AW); return p
        m = re.fullmatch(r"\[(p\d),\s*#(-?\d+)\]", a)
        if m: return self.get(m[1], t) + int(m[2])
        m = re.fullmatch(r"\[(p\d),\s*(dj\d)\]", a)
        assert m, a; return self.get(m[1], t) + self.get(m[2], t)

    def run_op(self, text, t):
        parts = re.split(r"\s+", text.strip(), maxsplit=1)
        mn = parts[0]
        ar = [x.strip() for x in re.split(r",\s*(?![^\[\]]*\])", parts[1])] if len(parts) > 1 else []
        if mn.startswith("nop"): return None
        if mn in ("vldb", "vlda"):
            mz = re.fullmatch(r"za\[(i\d)(\+\+)?\]", ar[0])
            v = self.load(self.addr(", ".join(ar[1:]), t), 32, t)
            if mz:
                idx = self.get(mz[1], t)
                if mz[2]: self.set(mz[1], (idx + 1) & 31, t + AW)
                self.za[idx] = v.view(np.uint16); self.last_za_t = t
            else: self.set(ar[0], v, t + VW)
        elif mn == "vlda.conv.fp32.bf16":
            w = self.load(self.addr(", ".join(ar[1:]), t), 16, t).view(np.uint16).astype(np.uint32)
            self.set(ar[0], (w << 16).view(np.float32), t + 7, clobber=t + 5)
        elif mn == "lda":
            self.set(ar[0], self.load(self.addr(", ".join(ar[1:]), t), 1, t)[0], t + SW)
        elif mn == "st":
            self.store(self.addr(", ".join(ar[1:]), t), [self.get(ar[0], t)], t, align=4)
        elif mn == "vst":
            self.store(self.addr(", ".join(ar[1:]), t), self.get(ar[0], t), t, align=128)
        elif mn in ("vmac.f", "vmsc.f", "vmul.f"):
            if mn == "vmul.f": d, x, s, c = ar; acc = np.zeros(32, np.float32)
            else: d, a, x, s, c = ar; acc = self.get(a, t + WIN["acc"][0], t + WIN["acc"][1])
            xv = self.get(x, t + WIN["src"][0], t + WIN["src"][1])
            sv = self.get(s, t + WIN["src"][0], t + WIN["src"][1]) if s.startswith("y") else self.get(s, t + WIN["sc"][0], t + WIN["sc"][1])
            assert self.get(c, t, t + 1) == 794, f"cycle {t}: config {c}"
            self.set(d, fma32(acc, xv, sv, -1 if mn == "vmsc.f" else 1), t + VW)
        elif mn == "vmov":
            if ar == ["zb", "za"]:
                if t - self.last_za_t < 5: raise Hazard(f"cycle {t}: vmov zb, za {t - self.last_za_t} cyc after za write")
                self.zb = self.za.copy()
            elif re.fullmatch(r"za\[(i\d)\+\+\]", ar[0]):
                mz = re.fullmatch(r"za\[(i\d)\+\+\]", ar[0]); idx = self.get(mz[1], t); self.set(mz[1], (idx + 1) & 31, t + AW)
                self.za[idx] = self.get(ar[1], t).view(np.uint16).copy(); self.last_za_t = t
            else:
                assert ar[0].startswith(("cmal", "cmah")), ar
                self.set(ar[0], self.get(ar[1], t - 1, t).copy(), t + 4, clobber=t)
        elif mn == "mmac.f":
            dd, da, xs, zb, rc = ar; assert dd == da and zb == "zb" and dd.startswith("dma"), ar
            k = int(dd[3:]); zc = self.get(rc, t, t + 1); assert zc in (0, 1)
            xv = self.get(xs, t + 1, t + 2)
            acc64 = None if zc == 1 else np.concatenate([self.get(f"cmal{k}", t + 1, t + 2), self.get(f"cmah{k}", t + 1, t + 2)])
            res = mmac_bf16(xv, self.zb, acc64)
            self.set(f"cmal{k}", res[:32].copy(), t + 13, clobber=t + 2)
            self.set(f"cmah{k}", res[32:].copy(), t + 13, clobber=t + 2)
        elif mn == "vbcst.32":
            v = np.float32(self.get(ar[1], t)).view(np.uint32) if isinstance(self.get(ar[1], t), (float, np.floating)) else np.uint32(int(self.get(ar[1], t)) & 0xffffffff)
            self.set(ar[0], np.full(32, v, np.uint32).view(np.float32), t + AW)
        elif mn in ("padda", "paddb", "padds"):
            p = re.fullmatch(r"\[(p\d)\]", ar[0])[1]
            inc = int(ar[1][1:]) if ar[1].startswith("#") else self.get(ar[1], t)
            self.set(p, self.get(p, t) + inc, t + AW)
        elif mn in ("mov", "movs"):
            self.set(ar[0], int(ar[1][1:]) if ar[1].startswith("#") else self.get(ar[1], t), t + AW)
        elif mn in ("mova", "movx", "movxm"):
            if ar[0] == "crintmmode": assert ar[1] == "#2"
            elif ar[1].startswith("#") and ar[0] not in ("ls", "le"): self.set(ar[0], int(ar[1][1:], 0), t + AW)
        elif mn == "or":
            a, b = self.get(ar[1], t), self.get(ar[2], t)
            self.set(ar[0], a if ar[1] == ar[2] else (int(a) | int(b)), t + AW)
        elif mn in ("add", "add.nc"):
            self.set(ar[0], self.get(ar[1], t) + int(ar[2][1:]), t + AW)
        elif mn == "lshl":
            v, s = self.get(ar[1], t), self.get(ar[2], t)
            self.set(ar[0], v << s if s >= 0 else v >> -s, t + AW)
        elif mn in ("maxu", "max"):
            self.set(ar[0], max(self.get(ar[1], t), self.get(ar[2], t)), t + AW)
        elif mn == "jnz": return ("jnz", self.get(ar[0], t) != 0)
        elif mn == "ret": return ("ret",)
        else: raise AssertionError(f"asmsim: no model for {text}")
        return None

    def bundle(self, ops, t):
        self.t = t; res = None
        for tx in ops.values(): r = self.run_op(tx, t); res = r or res
        return res

FULL_SLOTS = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"), ("xm", "nopxm"), ("v", "nopv"), ("v2", "nopv2")]
SL8 = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"), ("x", "nopx"), ("m", "nopm"), ("v", "nopv"), ("v2", "nopv2")]
FILL = {0: [], 2: ["nop"], 4: ["nopa"], 6: ["nopa ; nopb"], 8: ["nopxm"], 10: ["nopa ; nopxm"], 12: ["nopxm ; nopv"], 14: ["nopa ; nops ; nopxm"], 16: ["nopa ; nopv ; nopv2"], 18: ["nopa ; nopb ; nops ; nopxm ; nopv"], 20: ["nopa ; nops ; nopxm ; nopv ; nopv2"]}
for _d in range(22, 32, 2): FILL[_d] = FILL[20] + FILL[_d - 20]

def text(ops, full=False):
    if not full: return " ;\t".join(ops.values()) if ops else "nop"
    assert set(ops) <= {"a", "b", "s", "v"}, ops
    return " ;\t".join(ops.get(s, n) for s, n in FULL_SLOTS)

def text8(ops, full=False):
    if not full: return " ;\t".join(ops.values()) if ops else "nop"
    return " ;\t".join(ops.get(s, n) for s, n in SL8)
