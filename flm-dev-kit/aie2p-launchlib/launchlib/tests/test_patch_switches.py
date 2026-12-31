#!/usr/bin/env python3
# Copyright (c) 2026 Jakub Piwka
# Modifications Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Host test of patch_switches.py: test_patch_switches.py FILE.switches ... (the shipped, patched files).

Each switch is replayed: at the first route change after its chains' last tokens, every tile that got packets must have
been seen to hold the marker its last packet writes. A file as the generator writes it fails this.
"""
import os, struct, sys, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import patch_switches as P


def unawaited(txn, pkt, arg):
    """tiles that got packets and are not known to have them all when the switch goes on behind the last token"""
    _, ops = P.split(txn); pk = struct.unpack("<%dI" % (len(pkt) // 4), pkt); ch = P.chains(ops, arg); final = {}; brows = P.broadcast_rows(ops)
    for col, k, links in ch:
        for b, i, p in links:
            at = ops[p][10] // 4
            for id_, off, vals in P.packets(pk[at:at + ops[b][i]]):
                for row in brows.get(col, (2, 3, 4, 5)) if id_ == 13 else (1 if id_ == 12 else id_ - 6,):
                    final[col, row] = (P.addr(col, row, off), vals[-1] if len(vals) == 1 else None)
    if not ch: return set()
    last = max(k for _, k, _ in ch); sync = [k for k, o in enumerate(ops) if P.kind(o) == P.SYNC and k > last]
    first = min(k for _, k, _ in ch); zeroed = {o[2] for o in ops[:first] if P.kind(o) == P.WRITE and o[4] == 0}; seen = set()
    for o in ops[sync[-1] + 1:]:
        if P.kind(o) != P.POLL: break
        seen.add((o[2], o[4]))
    return {t for t, w in final.items() if w not in seen or w[0] not in zeroed}


def state(txn, pkt, arg, marks=()):
    """what the packets write per tile, in order, and every other op but the chains' BDs and patches (and the marker locks' own)"""
    _, ops = P.split(txn); pk = struct.unpack("<%dI" % (len(pkt) // 4), pkt); out = {}
    for col, k, links in P.chains(ops, arg):
        for b, i, p in links:
            at = ops[p][10] // 4
            for id_, off, vals in P.packets(pk[at:at + ops[b][i]]):
                if vals != (P.MARK,): out.setdefault((col, id_), []).append((off, vals))
    rest = [o for o in ops if not (P.kind(o) in (P.WRITE, P.POLL) and o[2] in marks) and P.kind(o) not in (P.PATCH, P.BLOCK)]
    return out, rest


def patched_keeps_state(txn, pkt, arg):
    """patching an unpatched switch adds the markers and changes nothing else"""
    t2, k2, _ = P.wait_for_arrival(txn, pkt, arg); marks = {o[2] for o in P.split(t2)[1] if P.kind(o) == P.POLL and o[4] == P.MARK}
    return not unawaited(t2, k2, arg) and state(txn, pkt, arg, marks) == state(t2, k2, arg, marks)


def main():
    bad = 0
    for f in sys.argv[1:]:
        _, sw = P.read(f)
        for name, arg, txn, pkt, _ in sw:
            left = unawaited(txn, pkt, arg)
            if left and not patched_keeps_state(txn, pkt, arg): bad += 1; print(f"FAIL {os.path.basename(f)} {name}: patch_switches.py would change its state")
            if left: bad += 1; print(f"FAIL {os.path.basename(f)} {name}: goes on without knowing that {len(left)} tiles have their packets")
    print(f"{len(sys.argv) - 1} files, {bad} switches fail"); return 1 if bad else 0


if __name__ == "__main__": sys.exit(main())
