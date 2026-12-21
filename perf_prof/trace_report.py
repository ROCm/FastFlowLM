#!/usr/bin/env python3
"""Turn a FLINT_TRACE timeline into an npu_idle attribution.

The per-stage counters (FLINT_TIME_HOST) say how much idle each stage holds. This
says the same thing from the other side -- it walks the gaps in the NPU track and
names what was running on every host track underneath each gap -- and additionally
reports what the gaps look like (how many, how long each), which is what decides
whether a gap can be filled by issuing device work into it.

Usage:  trace_report.py <trace.json> [--forward N] [--top N]
"""
import json
import sys
from collections import defaultdict


def load(path):
    ev = json.load(open(path))["traceEvents"]
    names = {e["tid"]: e["args"]["name"] for e in ev if e.get("ph") == "M"}
    tracks = defaultdict(list)
    for e in ev:
        if e.get("ph") != "X":
            continue
        tracks[names.get(e["tid"], str(e["tid"]))].append(
            (e["ts"], e["ts"] + e["dur"], e["name"])
        )
    for t in tracks.values():
        t.sort()
    return tracks


def merge(iv):
    """Union of [b, e) intervals."""
    out = []
    for b, e in sorted(iv):
        if out and b <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([b, e])
    return out


def forwards(tracks):
    """Split the timeline into forwards on the gaps between 'rms norm' runs.

    A forward starts at the first 'rms norm' after a >200 ms lull on the main
    track (prefill chunks are separated by decode / harness work).
    """
    main = tracks["main"]
    if not main:
        return []
    out, start, last_end = [], main[0][0], main[0][1]
    for b, e, _ in main[1:]:
        if b - last_end > 200_000:   # the decode / harness lull between two chunks
            out.append((start, last_end))
            start = b
        last_end = e
    out.append((start, last_end))
    return out


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def report(path, which, top):
    tracks = load(path)
    fws = forwards(tracks)
    if not fws:
        print("no main-track slices")
        return
    # default: the longest forward (the warm 1938-tok chunk)
    print("forwards (index: wall ms):",
          ", ".join(f"{i}:{(b1-b0)/1000:.0f}" for i, (b0, b1) in enumerate(fws)))
    if which is None:
        # skip the prewarm / first chunk: take the longest WARM forward
        warm = range(2, len(fws)) if len(fws) > 2 else range(len(fws))
        idx = max(warm, key=lambda i: fws[i][1] - fws[i][0])
    else:
        idx = which
    t0, t1 = fws[idx]
    wall = t1 - t0
    print(f"{path}")
    print(f"forward {idx} of {len(fws)}: wall {wall/1000:.1f} ms  [{t0/1000:.1f} .. {t1/1000:.1f} ms]")

    npu = merge([(b, e) for b, e, _ in tracks["NPU"] if e > t0 and b < t1])
    npu = [[max(b, t0), min(e, t1)] for b, e in npu]
    busy = sum(e - b for b, e in npu)
    print(f"npu_busy {busy/1000:.1f} ms, npu_idle {(wall-busy)/1000:.1f} ms "
          f"({100*(wall-busy)/wall:.1f}%), {len(npu)} device segments")

    # the gaps: where there is no device work at all
    gaps, prev = [], t0
    for b, e in npu:
        if b > prev:
            gaps.append((prev, b))
        prev = max(prev, e)
    if prev < t1:
        gaps.append((prev, t1))
    gl = sorted((e - b for b, e in gaps), reverse=True)
    print(f"{len(gaps)} idle gaps, total {sum(gl)/1000:.1f} ms; "
          f"median {gl[len(gl)//2]/1000:.3f} ms, p90 {gl[int(len(gl)*0.1)]/1000:.3f} ms, "
          f"max {gl[0]/1000:.3f} ms")

    # who owns the idle: for each host track, the time its slices overlap a gap
    for track in sorted(k for k in tracks if k != "NPU"):
        own, tot, cnt = defaultdict(float), defaultdict(float), defaultdict(int)
        for b, e, n in tracks[track]:
            if e <= t0 or b >= t1:
                continue
            tot[n] += e - b
            cnt[n] += 1
            for gb, ge in gaps:
                if ge <= b:
                    continue
                if gb >= e:
                    break
                own[n] += overlap(b, e, gb, ge)
        if not tot:
            continue
        print(f"\n  '{track}' slices:  total ms / idle-owned ms / count / mean us")
        for n, v in sorted(tot.items(), key=lambda kv: -kv[1])[:top]:
            print(f"    {v/1000:9.1f} {own[n]/1000:9.1f} {cnt[n]:7d} {v/max(cnt[n],1):9.1f}  {n}")
        print(f"    {sum(tot.values())/1000:9.1f} {sum(own.values())/1000:9.1f} "
              f"{sum(cnt.values()):7d}            (total)")

    # device segment sizes: how much a dispatch actually runs for
    seg = sorted((e - b for b, e in npu), reverse=True)
    print(f"\n  device segments: median {seg[len(seg)//2]/1000:.3f} ms, "
          f"mean {sum(seg)/len(seg)/1000:.3f} ms, max {seg[0]/1000:.3f} ms")


if __name__ == "__main__":
    args = sys.argv[1:]
    path = args[0]
    which = int(args[args.index("--forward") + 1]) if "--forward" in args else None
    top = int(args[args.index("--top") + 1]) if "--top" in args else 12
    report(path, which, top)
