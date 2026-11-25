"""asmsim.py: a cycle model of the AIE4 asm subset of the hand leaves of gdn_prefill_mxint8 (exposed pipeline).

The generators run the dynamic trace of their code (every bundle at its cycle, loops unrolled) on random data and
compare the memory with the C loop order bit for bit. A read sees the newest landed write; a read window [t+a, t+b]
must see one write over the whole window (skill aie4-peano-hand-asm section 2). A load of bytes that a store wrote
less than GAP cycles before is a hazard.
"""
import re

import numpy as np

VW, SW, AW = 5, 4, 1  # land: vector load or vector op, scalar load, scalar / pointer / move
WIN = {"acc": (1, 2), "src": (1, 2), "sc": (0, 1)}
GAP = 4  # store -> load of the same bytes, cycles (assumed; the HW test checks it)


class Hazard(Exception):
    pass


def fma32(acc, x, s, sign):
    """fp32 fused acc + sign x s (one rounding), lane-wise."""
    return (acc.astype(np.float64) + sign * x.astype(np.float64) * np.float64(s)).astype(np.float32)


class Sim:
    def __init__(self, mem_bytes=1 << 20):
        self.mem = np.zeros(mem_bytes // 4, np.float32)
        self.regs, self.wid, self.pend, self.stores, self.t = {}, 0, [], [], 0

    def set(self, r, val, land):
        self.wid += 1
        self.regs.setdefault(r, []).append((land, val, self.wid))

    def get(self, r, t0, t1=None):
        t1 = t0 if t1 is None else t1
        ws = self.regs.get(r, [])

        def at(t):
            seen = [w for w in ws if w[0] <= t]
            if not seen:
                raise Hazard(f"cycle {self.t}: {r} read at {t} before any write")
            last = max(w[0] for w in seen)
            top = [w for w in seen if w[0] == last]
            if len(top) > 1:
                raise Hazard(f"cycle {self.t}: two writes of {r} land at {last}")
            return top[0]

        a, b = at(t0), at(t1)
        if a[2] != b[2]:
            raise Hazard(f"cycle {self.t}: {r} changes in the read window [{t0}, {t1}]")
        return a[1]

    # memory
    def flush(self, t):
        keep = []
        for land, addr, vals in self.pend:
            if land <= t:
                self.mem[addr // 4: addr // 4 + len(vals)] = vals
            else:
                keep.append((land, addr, vals))
        self.pend = keep

    def load(self, addr, nw, t):
        assert addr % 4 == 0 and addr >= 0, f"cycle {t}: bad address {addr}"
        for ti, lo, hi in self.stores:
            if t - ti < GAP and lo < addr + 4 * nw and addr < hi:
                raise Hazard(f"cycle {t}: load of {addr:#x} {t - ti} cycles after a store")
        self.flush(t)
        return self.mem[addr // 4: addr // 4 + nw].copy()

    def store(self, addr, vals, t):
        assert addr % 128 == 0, f"cycle {t}: vst at {addr:#x}"
        self.stores.append((t, addr, addr + 4 * len(vals)))
        self.pend.append((t + 1, addr, vals.copy()))

    # address operand: "[p], #i" (post-inc), "[p], m" (post-mod), "[p, #i]", "[p, dj]"
    def addr(self, a, t):
        m = re.fullmatch(r"\[(p\d)\],\s*#(-?\d+)", a)
        if m:
            p = self.get(m[1], t)
            self.set(m[1], p + int(m[2]), t + AW)
            return p
        m = re.fullmatch(r"\[(p\d)\],\s*(m\d)", a)
        if m:
            p = self.get(m[1], t)
            self.set(m[1], p + self.get(m[2], t), t + AW)
            return p
        m = re.fullmatch(r"\[(p\d),\s*#(-?\d+)\]", a)
        if m:
            return self.get(m[1], t) + int(m[2])
        m = re.fullmatch(r"\[(p\d),\s*(dj\d)\]", a)
        assert m, a
        return self.get(m[1], t) + self.get(m[2], t)

    def run_op(self, text, t):
        """Executes one op issued at t. Returns ("jnz", taken) / ("ret",) / None."""
        mn, _, rest = text.strip().partition("\t")
        ar = [x.strip() for x in re.split(r",\s*(?![^\[]*\])", rest)] if rest else []
        if mn.startswith("nop"):
            return None
        if mn in ("vldb", "vlda"):
            self.set(ar[0], self.load(self.addr(", ".join(ar[1:]), t), 32, t), t + VW)
        elif mn == "vlda.conv.fp32.bf16":
            w = self.load(self.addr(", ".join(ar[1:]), t), 16, t).view(np.uint16).astype(np.uint32)
            self.set(ar[0], (w << 16).view(np.float32), t + VW)
        elif mn == "lda":
            self.set(ar[0], self.load(self.addr(", ".join(ar[1:]), t), 1, t)[0], t + SW)
        elif mn == "vst":
            v = self.get(ar[0], t)
            self.store(self.addr(", ".join(ar[1:]), t), v, t)
        elif mn in ("vmac.f", "vmsc.f", "vmul.f"):
            if mn == "vmul.f":
                d, x, s, c = ar
                acc = np.zeros(32, np.float32)
            else:
                d, a, x, s, c = ar
                acc = self.get(a, t + WIN["acc"][0], t + WIN["acc"][1])
            xv = self.get(x, t + WIN["src"][0], t + WIN["src"][1])
            sv = self.get(s, t + WIN["sc"][0], t + WIN["sc"][1])
            assert self.get(c, t, t + 1) == 794, f"cycle {t}: config {c}"
            self.set(d, fma32(acc, xv, sv, -1 if mn == "vmsc.f" else 1), t + VW)
        elif mn in ("padda", "paddb", "padds"):
            p = re.fullmatch(r"\[(p\d)\]", ar[0])[1]
            inc = int(ar[1][1:]) if ar[1].startswith("#") else self.get(ar[1], t)
            self.set(p, self.get(p, t) + inc, t + AW)
        elif mn in ("mov", "movs"):
            self.set(ar[0], self.get(ar[1], t), t + AW)
        elif mn in ("mova", "movx", "movxm"):
            if ar[1].startswith("#") and re.fullmatch(r"#-?\d+", ar[1]):
                self.set(ar[0], int(ar[1][1:]), t + AW)
        elif mn in ("add", "add.nc"):
            self.set(ar[0], self.get(ar[1], t) + int(ar[2][1:]), t + AW)
        elif mn == "lshl":
            v, s = self.get(ar[1], t), self.get(ar[2], t)
            self.set(ar[0], v << s if s >= 0 else v >> -s, t + AW)
        elif mn == "maxu":
            self.set(ar[0], max(self.get(ar[1], t), self.get(ar[2], t)), t + AW)
        elif mn == "jnz":
            return ("jnz", self.get(ar[0], t) != 0)
        elif mn == "ret":
            return ("ret",)
        else:
            raise AssertionError(f"asmsim: no model for {text}")
        return None

    def bundle(self, ops, t):
        """ops: {slot: text}. Returns the control result of the bundle."""
        self.t = t
        res = None
        for text in ops.values():
            r = self.run_op(text, t)
            res = r or res
        return res


FULL_SLOTS = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"), ("xm", "nopxm"), ("v", "nopv"),
              ("v2", "nopv2")]
FILL = {0: [], 2: ["nop"], 4: ["nopa"], 6: ["nopa ; nopb"], 8: ["nopxm"], 10: ["nopa ; nopxm"],
        12: ["nopxm ; nopv"], 14: ["nopa ; nops ; nopxm"], 16: ["nopa ; nopv ; nopv2"],
        18: ["nopa ; nopb ; nops ; nopxm ; nopv"], 20: ["nopa ; nops ; nopxm ; nopv ; nopv2"]}
for _d in range(22, 32, 2):
    FILL[_d] = FILL[20] + FILL[_d - 20]


def text(ops, full=False):
    if not full:
        return " ;\t".join(ops.values()) if ops else "nop"
    assert set(ops) <= {"a", "b", "s", "v"}, ops
    return " ;\t".join(ops.get(s, n) for s, n in FULL_SLOTS)
