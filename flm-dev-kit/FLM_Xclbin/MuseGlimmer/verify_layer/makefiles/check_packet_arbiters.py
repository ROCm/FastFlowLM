#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Check the packet-switch arbiters aiecc picked against the validated ones.

    check_packet_arbiters.py <prj>/input_physical.mlir <golden>
    check_packet_arbiters.py <prj>/input_physical.mlir --write <golden>

A switchbox has six arbiters, and an arbiter forwards one packet at a time
for every master port it drives.  The rms tile's switchbox carries nine
packet-switched outputs (its own DMA ports plus the proj -> rope, proj -> glu,
gate -> proj and rope K/V pass-throughs), so three of them have to share an
arbiter with another.  Which three is not deterministic: aiecc orders packet
flows by a key that ignores the channel number and breaks the ties by pointer
order, so two builds of the same source can pair the flows differently.  Some
pairings deadlock the layer (the first decode runlist times out on the NPU)
and others do not, and nothing in the build tells them apart.  The packet ids
in iron/constants.py keep the keys at the rms tile distinct, which makes the
pairing deterministic; this check catches a change that breaks that.

This prints the arbiter map with aiecc's labels dropped: for every switchbox,
one line per arbiter in use, listing each master port it drives and the
packet rules (slave port mask/value) that select it.  Two builds with the same
text configure the switches the same way.  The bitstream rule fails the
build when the text differs from the golden of the validated build, so a CI
build cannot ship a different pairing; after a change that moves the routing,
validate the layer on the NPU and regenerate the golden with --write.

Anything it cannot parse is an error, never an empty map: a check that
quietly compares nothing looks the same as one that passes.
"""

import re
import sys

SWITCHBOX = re.compile(r"^\s*%\w+ = aie\.switchbox\(%(\w+)\)")
AMSEL = re.compile(r"^\s*%(\w+) = aie\.amsel<(\d+)> \((\d+)\)")
MASTERSET = re.compile(r"^\s*%\w+ = aie\.masterset\((\w+) : (\d+), ([^)]*)\)")
PACKET_RULES = re.compile(r"^\s*aie\.packet_rules\((\w+) : (\d+)\)")
RULE = re.compile(r"^\s*aie\.rule\((\d+), (\d+), %(\w+)")


def die(msg):
    print(f"error: check_packet_arbiters.py: {msg}", file=sys.stderr)
    sys.exit(1)


def parse(path):
    """{switchbox tile: (amsels, masters, rules)} for every switchbox that
    routes packets.  amsels: name -> arbiter; masters: name -> [master port];
    rules: name -> [(slave port, mask, value)]."""
    boxes = {}
    box = None
    slave = None
    with open(path) as f:
        for line in f:
            m = SWITCHBOX.match(line)
            if m:
                box = boxes.setdefault(m.group(1), ({}, {}, {}))
                slave = None
                continue
            if box is None:
                continue
            amsels, masters, rules = box
            if (m := AMSEL.match(line)):
                amsels[m.group(1)] = int(m.group(2))
            elif (m := MASTERSET.match(line)):
                for name in re.findall(r"%(\w+)", m.group(3)):
                    masters.setdefault(name, []).append(f"{m.group(1)}:{m.group(2)}")
            elif (m := PACKET_RULES.match(line)):
                slave = f"{m.group(1)}:{m.group(2)}"
            elif (m := RULE.match(line)):
                if slave is None:
                    die(f"{path}: aie.rule outside aie.packet_rules: {line.strip()}")
                rules.setdefault(m.group(3), []).append(f"{slave} {m.group(1)}/{m.group(2)}")
    return {tile: b for tile, b in boxes.items() if b[0]}


def arbiter_map(boxes):
    lines = []
    for tile in sorted(boxes):
        amsels, masters, rules = boxes[tile]
        for name in list(masters) + list(rules):
            if name not in amsels:
                die(f"switchbox {tile}: %{name} is not an aie.amsel")
        per_arbiter = {}
        for name, arbiter in amsels.items():
            if name not in masters and name not in rules:
                continue
            per_arbiter.setdefault(arbiter, []).append(
                ", ".join(sorted(masters.get(name, []))) + " <- " + ", ".join(sorted(rules.get(name, []))))
        for v in per_arbiter.values():
            # aiecc adds a tile-control response flow (TileControl -> South:0)
            # on every shim. It only carries a packet when the host *reads* a
            # register through a control packet, which FLM never does, so the
            # data flow it happens to share an arbiter with is irrelevant -- and
            # in the 8-row verify layer that partner flips from build to build
            # on shim column 2 (seven masters there for six arbiters). Print
            # it on its own line, marked, so the rest stays compared exactly.
            ctrl = [x for x in v if x.endswith("<- TileControl:0 31/15")]
            if ctrl and len(v) > 1:
                v = [x for x in v if x not in ctrl]
                lines.append(f"{tile}: {ctrl[0]} [shares an arbiter]")
            lines.append(f"{tile}: " + " | ".join(sorted(v)))
    lines.sort()
    if not lines:
        die("no packet-switched switchbox found")
    return lines


def main(argv):
    if len(argv) == 3:
        physical, golden, write = argv[1], argv[2], False
    elif len(argv) == 4 and argv[2] == "--write":
        physical, golden, write = argv[1], argv[3], True
    else:
        die("usage: check_packet_arbiters.py <input_physical.mlir> [--write] <golden>")
    lines = arbiter_map(parse(physical))
    if write:
        with open(golden, "w") as f:
            f.write("# Packet-switch arbiters of the validated build (makefiles/check_packet_arbiters.py).\n")
            f.write("# One line per arbiter: master ports <- packet rules (slave port mask/value), msels split by |.\n")
            f.write("\n".join(lines) + "\n")
        print(f"check_packet_arbiters.py: wrote {len(lines)} arbiters to {golden}")
        return 0
    with open(golden) as f:
        want = [l.rstrip("\n") for l in f if l.strip() and not l.startswith("#")]
    if lines == want:
        print(f"check_packet_arbiters.py: {len(lines)} arbiters match {golden}")
        return 0
    print(f"check_packet_arbiters.py: arbiters differ from {golden}:")
    for l in sorted(set(want) - set(lines)):
        print(f"  - {l}")
    for l in sorted(set(lines) - set(want)):
        print(f"  + {l}")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
