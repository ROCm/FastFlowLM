#!/usr/bin/env python3
# Copyright (c) 2026 Jakub Piwka
# Modifications Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Make the control-packet switches of a .switches file wait until their packets have arrived.

A switch sends the array's state down one shim MM2S channel per column, waits for the channels' tokens and then turns
the channels' routes back to the app's streams. The token says that the shim DMA has sent its last word, not that the
word has reached its tile: one still on the way takes the app's route and stays in front of the app's data (or is
missing from the state). Here the last packet to every tile writes a marker into a lock the apps do not use,
and the command processor polls the markers before it goes on.

patch_switches.py IN OUT [--dir] [--order 0,1,..,7] [--no-wait]   (--dir: loose files; --order / --no-wait: experiments)
"""
import argparse, os, struct, sys

WRITE, BLOCK, MASK, POLL, SYNC, PATCH = 0, 1, 3, 4, 128, 129
SIZE_AT = {WRITE: 5, BLOCK: 3, MASK: 6, POLL: 6, SYNC: 1, PATCH: 1}
MARK = 42                                                   # a lock value: 6 bits, 63 is the reset's drain
LOCKS = {"core": (0x1F000, 16), "mem": (0xC0000, 64)}       # address of the lock values, locks (0x10 apart)


def parity(w):
    w &= 0x7FFFFFFF
    return w | (0 if bin(w).count("1") % 2 else 1 << 31)


def split(blob):
    w = list(struct.unpack("<%dI" % (len(blob) // 4), blob)); at, ops = 4, []
    while at < len(w):
        op = w[at] & 0xFF
        if op not in SIZE_AT: raise ValueError(f"op {op} at word {at}")
        n = w[at + SIZE_AT[op]] // 4
        if n < 2: raise ValueError(f"op of {n} words at {at}")
        ops.append(w[at:at + n]); at += n
    if at != len(w) or len(ops) != w[2] or w[3] != len(blob): raise ValueError("header does not fit the ops")
    return w[:4], ops


def join(head, ops):
    f = [v for o in ops for v in o]
    return struct.pack("<%dI" % (len(f) + 4), *head[:2], len(ops), 4 * (len(f) + 4), *f)


def kind(o): return o[0] & 0xFF
def where(a): return a >> 25, a >> 20 & 31, a & 0xFFFFF
def addr(col, row, off): return col << 25 | row << 20 | off


def packets(words):
    out, i = [], 0
    while i < len(words):
        h, c = words[i], words[i + 1]
        if parity(h) != h or parity(c) != c or h & 0x7FFFFFE0 or c & 0x7FC00000: raise ValueError("not a write packet")
        n = (c >> 20 & 3) + 1; out.append((h & 31, c & 0xFFFFF, words[i + 2:i + 2 + n])); i += 2 + n
    if i != len(words): raise ValueError("a cut packet")
    return out


def chains(ops, packet_arg):
    """the packet chains in the order they are pushed: [column, push op, [(op of the BD's block write, word offset there, patch op)]]"""
    patch, bds, out, seen = {}, {}, [], 0
    for k, o in enumerate(ops):
        if kind(o) == BLOCK:
            for i in range(0, len(o) - 4, 8): bds[o[2] + 4 * i] = (k, 4 + i); patch.pop(o[2] + 4 * i + 4, None)
        elif kind(o) == PATCH and o[8] == packet_arg: patch[o[6]] = k; seen += 1
        elif kind(o) == WRITE:
            col, row, off = where(o[2])
            if row or off not in (0x1D214, 0x1D21C): continue
            bd, links = o[4] & 15, []
            if addr(col, 0, 0x1D004 + 32 * bd) not in patch: continue
            while True:
                at = addr(col, 0, 0x1D000 + 32 * bd); b, i = bds[at]; links.append((b, i, patch[at + 4]))
                last = ops[b][i + 7]
                if not last & 1 << 26: break
                bd = last >> 27 & 15
            out.append([col, k, links])
    if sum(len(l) for _, _, l in out) != seen: raise ValueError("a packet BD outside the chains")
    return out


def broadcast_rows(ops):
    """core rows each column's broadcast (id 13) reaches, from its lane slots (else 2..5)"""
    rows = {}
    for o in ops:
        if kind(o) == WRITE:
            c, r, off = where(o[2])
            if r >= 2 and 0x3F200 <= off < 0x3F400 and (o[4] & 0x1F1F0100) == 0x0D1F0100:
                rows.setdefault(c, set()).add(r)
        elif kind(o) == BLOCK:
            c, r, off = where(o[2])
            if r >= 2:
                for i, v in enumerate(o[4:]):
                    if 0x3F200 <= off + 4 * i < 0x3F400 and (v & 0x1F1F0100) == 0x0D1F0100:
                        rows.setdefault(c, set()).add(r)
    return {c: tuple(sorted(v)) for c, v in rows.items()}


def wait_for_arrival(txn, pkt, arg):
    head, ops = split(txn); pk = list(struct.unpack("<%dI" % (len(pkt) // 4), pkt)); ch = chains(ops, arg)
    if not ch: return txn, pkt, 0
    if any(kind(o) == POLL and o[4] == MARK for o in ops): raise ValueError("already patched")
    # behind the last push: one token per column with a chain, in a row; then the routes turn
    cols = {c for c, _, _ in ch}; last = max(k for _, k, _ in ch)
    mine = [k for k, o in enumerate(ops) if kind(o) == SYNC and k > last][-len({c for c, k, _ in ch if k > max([-1] + [j for j, o in enumerate(ops) if kind(o) == SYNC and j < last])}):]
    if {ops[k][2] >> 16 & 255 for k in mine} != cols or mine != list(range(mine[0], mine[0] + len(cols))): raise ValueError("the tokens behind the last chains are not one per column in a row")
    # locks an app uses: any the switch gives a value other than the reset's 63 and 0. The marker takes another one
    used = {"core": set(), "mem": set()}
    def use(row, off, vals):
        if row:
            for i, v in enumerate(vals):
                if v not in (0, 63): used["mem" if row == 1 else "core"].add(off + 4 * i)
    for o in ops:
        if kind(o) == WRITE: use(where(o[2])[1], where(o[2])[2], [o[4]])
        elif kind(o) == MASK: use(where(o[2])[1], where(o[2])[2], [1])
        elif kind(o) == BLOCK: use(where(o[2])[1], where(o[2])[2], o[4:])
    content, target, brows = {}, {}, broadcast_rows(ops)  # patch op -> its packets; tile -> the patch op of the last chunk for it
    for col, _, links in ch:
        for b, i, p in links:
            at = ops[p][10] // 4; content[p] = pk[at:at + ops[b][i]]
            for id_, off, vals in packets(content[p]):
                if id_ not in (8, 9, 10, 11, 12, 13): raise ValueError(f"packet id {id_}")
                use(1 if id_ == 12 else 2, off, vals)
                for row in brows.get(col, (2, 3, 4, 5)) if id_ == 13 else (1 if id_ == 12 else id_ - 6,): target[col, row] = (b, i, p)
    mark = {}
    for t, (base, count) in LOCKS.items():
        free = [base + 16 * i for i in range(count) if base + 16 * i not in used[t]]
        # every app here counts its locks from 0: the last one
        if not free or free[-1] != base + 16 * (count - 1): raise ValueError(f"the last lock of a {t} tile is in use")
        mark[t] = free[-1]
    extra = {}
    for (col, row), l in sorted(target.items()):
        extra.setdefault(l, []).extend([parity(12 if row == 1 else row + 6), parity(mark["mem" if row == 1 else "core"]), MARK])
    placed = {}
    for (b, i, p), w in extra.items():
        new = tuple(content[p] + w)
        if new not in placed: placed[new] = 4 * len(pk); pk += new
        ops[p][10] = placed[new]; ops[b][i] = len(new)
    reg = [addr(c, r, mark["mem" if r == 1 else "core"]) for c, r in sorted(target)]
    # the markers are 0 before the first chain, awaited behind the last token, and 0 again
    start = min(min(l[0][0] for _, _, l in ch), min(k for _, k, _ in ch))
    ops = (ops[:start] + [[WRITE, 0, a, 0, 0, 24] for a in reg] + ops[start:mine[-1] + 1]
           + [[POLL, 0, a, 0, MARK, 63, 32, 0] for a in reg] + [[WRITE, 0, a, 0, 0, 24] for a in reg] + ops[mine[-1] + 1:])
    return join(head, ops), struct.pack("<%dI" % len(pk), *pk), len(reg)


def reorder(txn, arg, order):
    """experiment: the chains pushed and awaited in this order of columns"""
    head, ops = split(txn); ch = {c: [k, l] for c, k, l in chains(ops, arg)}
    if len(chains(ops, arg)) != 8 or sorted(ch) != sorted(order): return txn
    push = [ch[c][0] for c in sorted(ch)]; n = push[1] - push[0]
    assert all(b - a == n for a, b in zip(push, push[1:]))
    P = {c: ops[ch[c][0] + 1 - n:ch[c][0] + 1] for c in ch}
    s = next(k for k, o in enumerate(ops) if kind(o) == SYNC and k > push[-1]); Y = {ops[s + i][2] >> 16 & 255: ops[s + i] for i in range(len(ch))}
    ops[push[0] + 1 - n:push[-1] + 1] = [o for c in order for o in P[c]]; ops[s:s + len(ch)] = [Y[c] for c in order]
    return join(head, ops)


def read(path):
    with open(path, "rb") as fh:
        b = fh.read()
    i = b.index(b"END\n"); lines = b[:i].decode().split("\n")[:-1]; pos = i + 4; out = []
    for l in lines[1:]:
        f = l.split(); t, k = int(f[-2]), int(f[-1]); out.append((f[0], int(f[1]), b[pos:pos + t], b[pos + t:pos + t + k], f[1:-2])); pos += t + k
    if pos != len(b): raise ValueError("bytes left over")
    return lines[0], out


def main():
    a = argparse.ArgumentParser(); a.add_argument("src"); a.add_argument("dst"); a.add_argument("--dir", action="store_true"); a.add_argument("--no-wait", action="store_true"); a.add_argument("--order")
    a = a.parse_args(); magic, sw = read(a.src); out = []
    for name, arg, txn, pkt, f in sw:
        if len(f) != 1: raise ValueError("fields of " + name)
        if a.order: txn = reorder(txn, arg, [int(c) for c in a.order.split(",")])
        n = 0
        if not a.no_wait: txn, pkt, n = wait_for_arrival(txn, pkt, arg)
        print(f"  {name}: {n} markers"); out.append((name, arg, txn, pkt))
    if a.dir:
        os.makedirs(a.dst, exist_ok=True)
        for n, _, t, k in out: open(f"{a.dst}/{n}.txn", "wb").write(t); open(f"{a.dst}/{n}.pkt", "wb").write(k)
        open(a.dst + "/switches.txt", "w").write("".join(f"{n} packet_arg {g}\n" for n, g, _, _ in out))
    else:
        open(a.dst, "wb").write((magic + "\n" + "".join(f"{n} {g} {len(t)} {len(k)}\n" for n, g, t, k in out) + "END\n").encode() + b"".join(t + k for _, _, t, k in out))


if __name__ == "__main__": main()
