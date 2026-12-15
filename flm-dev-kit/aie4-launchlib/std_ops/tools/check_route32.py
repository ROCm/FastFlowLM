#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Stop a build when a data flow is routed on the 32-bit stream network (4 B/cycle instead of 64).

  check_route32.py DESIGN.mlir ROUTED.mlir

A data flow has a DMA or Core source. A circuit flow on the 32-bit network is a
connect with DMA/Core at one end and Switch32 at the other. A packet flow on it
is a packet rule with a data id on a Switch32 slave port, or with a masterset
that sends to Switch32 (overlay flows: control, trace, use other ids or ports).
"""
import re
import sys

design, routed = (open(f).read() for f in sys.argv[1:3])
flows = re.findall(r"aie\.packet_flow\((\d+)\) \{\s*aie\.packet_source<[^,]+, (\w+) :", design)
# an id that an overlay flow (control, trace) also uses cannot be told apart: skip it
data_ids = ({int(i) for i, src in flows if src in ("DMA", "Core")}
            - {int(i) for i, src in flows if src not in ("DMA", "Core")})
bad = []
for tile, body in re.findall(r"(%\w+) = aie\.switchbox\([^)]*\) \{(.*?)\n    \}", routed, re.S):
    bad += [f"{tile} connect<{c}>" for c in re.findall(r"aie\.connect<([^>]*)>", body)
            if re.search(r"(DMA|Core) : \d+, Switch32|Switch32 : \d+, (DMA|Core) :", c)]
    to32 = {}
    for dest, amsels in re.findall(r"aie\.masterset\((\w+) : \d+, ([^)]*)\)", body):
        for a in amsels.split(","):
            to32[a.strip()] = to32.get(a.strip(), False) or dest == "Switch32"
    for port, rules in re.findall(r"aie\.packet_rules\((\w+ : \d+)\) \{(.*?)\}", body, re.S):
        for mask, pid, amsel in re.findall(r"aie\.rule\((\d+), (\d+), (%\w+)\)", rules):
            if int(pid) in data_ids and (port.startswith("Switch32") or to32.get(amsel)):
                bad.append(f"{tile} packet id {pid}: {port} -> {amsel}")
for b in bad:
    print(b)
if bad:
    sys.exit(f"{sys.argv[2]}: a data flow is routed on the 32-bit stream network (above): pick other channels or ports")
