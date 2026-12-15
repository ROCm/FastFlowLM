# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Test of manifest() in tools/make_package.py: the manifest has the facts of the
device and no fact of the runtime sequence.

It also tests the `route` lines: each source -> dest of an `aie.packet_flow` of the MLIR is
one line, and a control route whose id is not the controller_id of its tile stops the tool.
And it tests iron/launch_plan.py, the table that iron/launch_routes.py builds the routes of a
design from (validate, request, answer_id).

A small MLIR text (only the ops that make_package.py reads) is made in four forms: a runtime
sequence on one line, one with a signature on several lines, one with an element type that the
tool does not know, and no runtime sequence. The manifest must be the same text in all four.
A lock is named by its sym_name, else by its SSA name; its init is 0 when the MLIR has none.

    python3 tests/test_manifest.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
sys.path.insert(0, os.path.join(HERE, "..", "iron"))
import make_package as mp  # noqa: E402
import launch_plan as plan  # noqa: E402

DEVICE = """module {
  aie.device(npu9) {
    %shim_noc_tile_0_0 = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 26>}
    aie.packet_flow(26) {
      aie.packet_source<%shim_noc_tile_0_0, Control32 : 0> loc(#loc7)
      aie.packet_dest<%shim_noc_tile_0_0, Controller32 : 0> loc(#loc8)
    } loc(#loc6)
    %tile_0_2 = aie.tile(0, 2) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 27>}
    aie.packet_flow(27) {
      aie.packet_source<%shim_noc_tile_0_0, DMAControl : 0> loc(#loc33)
      aie.packet_dest<%tile_0_2, TileControl : 0> loc(#loc34)
    } {keep_pkt_header = false, priority_route = true} loc(#loc32)
    aie.packet_flow(1) {
      aie.packet_source<%tile_0_2, Control32 : 0>
      aie.packet_dest<%shim_noc_tile_0_0, DMATrace : 0>
    } {keep_pkt_header = false}
    aie.shim_dma_allocation @A_0(%shim_noc_tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @C_0(%shim_noc_tile_0_0, S2MM, 0)
    %rtp = aie.buffer(%tile_0_2) {address = 1024 : i32, mem_bank = 0 : i32, sym_name = "rtp"} : memref<16xi32>
    %lock_0_2_3 = aie.lock(%tile_0_2, 3) {init = 1 : i32}
    %lock_0_2_4 = aie.lock(%tile_0_2, 4)
    %in_cons = aie.lock(%tile_0_2, 5) {init = 2 : i32, sym_name = "in_cons_lock"}
@@TRACE@@@@SEQUENCE@@  }
}
"""


def mlir(trace, sequence):
    return DEVICE.replace("@@TRACE@@", trace).replace("@@SEQUENCE@@", sequence)

BODY = """      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 1024][0, 0, 0, 1]) {id = 0 : i64, metadata = @A_0} : memref<1024xf32>
      aiex.npu.dma_wait {symbol = @C_0}
    }
"""

SEQUENCES = {
    "one line": "    aie.runtime_sequence(%arg0: memref<1024xf32>, %arg1: memref<1024xbf16>) {\n" + BODY,
    "several lines": "    aie.runtime_sequence @sequence(\n        %arg0: memref<1024xf32>,\n"
                     "        %arg1: memref<1024xbf16>) {\n" + BODY,
    "unknown type": "    aie.runtime_sequence(%arg0: memref<1024xf32>, %arg1: memref<64xmystery>) {\n" + BODY,
    "no sequence": "",
}

EXPECT = """design t
route 26 0 0 Control32 0 0 0 Controller32 0
route 27 0 0 DMAControl 0 0 2 TileControl 0
route 1 0 2 Control32 0 0 0 DMATrace 0
core 0 2
buffer rtp 0 2 1024 64
lock lock_0_2_3 0 2 3 1
lock lock_0_2_4 0 2 4 0
lock in_cons_lock 0 2 5 2
trace 0
"""


def manifest_of(text, cores=((0, 2),)):
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "project"))
        for f in ("input_with_addresses.mlir", "input_with_symbols.mlir"):
            with open(os.path.join(d, "project", f), "w") as out:
                out.write(text)
        return mp.manifest("t", d, list(cores))


def tile_op(col, row, pkt=None):
    """An aie.tile op, with a controller_id if `pkt` is given."""
    attr = "" if pkt is None else " {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = %d>}" % pkt
    return "    %%t_%d_%d = aie.tile(%d, %d)%s\n" % (col, row, col, row, attr)


def device_of(*tiles):
    return "module {\n  aie.device(npu9) {\n" + "".join(tiles) + "  }\n}\n"


def flow(fid, src, *dests):
    """An aie.packet_flow op. `src` and each dest are (SSA name, bundle, chan)."""
    lines = ["    aie.packet_flow(%d) {\n" % fid, "      aie.packet_source<%%%s, %s : %d>\n" % src]
    lines += ["      aie.packet_dest<%%%s, %s : %d>\n" % d for d in dests]
    return "".join(lines) + "    }\n"


def route_lines(manifest):
    return [line for line in manifest.splitlines() if line.startswith("route ")]


def dies(text, *wants):
    """True if the tool stops (die) with a message that has every word of `wants`."""
    try:
        manifest_of(text)
    except SystemExit as e:
        return all(w in str(e.code) for w in wants)
    return False


def main():
    bad = 0

    def fail(*msg):
        nonlocal bad
        print(*msg)
        bad += 1

    for name, seq in SEQUENCES.items():
        got = manifest_of(mlir("", seq))
        if got != EXPECT:
            fail("form '%s': the manifest is not the expected text:\n%s" % (name, got))

    # A trace op of the device sets the trace fact.
    traced = manifest_of(mlir("    aie.trace @t(%tile_0_2) {\n    }\n", SEQUENCES["no sequence"]))
    if not traced.endswith("trace 1\n"):
        fail("a device with aie.trace has no 'trace 1':\n" + traced)

    # --- route lines: one per source -> dest of a packet flow, in the order of the MLIR
    shim, mem, core = ("t_0_0", "DMAControl", 1), ("t_0_1", "TileControl", 0), ("t_0_2", "TileControl", 0)
    text = device_of(tile_op(0, 0, 7), tile_op(1, 0), tile_op(0, 1, 26), tile_op(0, 2),
                     flow(26, shim, mem),
                     flow(5, ("t_0_2", "Control32", 1), ("t_0_0", "DMATrace", 0), ("t_1_0", "DMATrace", 0)),
                     flow(7, ("t_0_0", "Control32", 0), ("t_0_0", "Controller32", 0)),
                     flow(9, ("t_1_0", "Control32", 0), ("t_0_0", "Controller32", 0)),
                     flow(12, shim, core))
    want = ["route 26 0 0 DMAControl 1 0 1 TileControl 0",
            "route 5 0 2 Control32 1 0 0 DMATrace 0",
            "route 5 0 2 Control32 1 1 0 DMATrace 0",
            "route 7 0 0 Control32 0 0 0 Controller32 0",
            "route 9 1 0 Control32 0 0 0 Controller32 0",
            "route 12 0 0 DMAControl 1 0 2 TileControl 0"]
    got = route_lines(manifest_of(text))
    if got != want:
        fail("route lines:\n  got  %s\n  want %s" % (got, want))
    if route_lines(manifest_of(device_of(tile_op(0, 2, 27)))):
        fail("a device without packet flows got route lines")

    # A control route with another id than the controller_id of its tile stops the tool.
    if not dies(device_of(tile_op(0, 0), tile_op(0, 2, 27), flow(28, shim, core)),
                "aie.packet_flow(28)", "controller_id 27", "column 0, row 2"):
        fail("a TileControl route with another id than the controller_id must stop the tool")
    if not dies(device_of(tile_op(0, 0, 3), flow(4, ("t_0_0", "Control32", 1), ("t_0_0", "Controller32", 0))),
                "aie.packet_flow(4)", "controller_id 3", "column 0, row 0"):
        fail("a shim Control32 -> Controller32 route with another id than the controller_id must stop the tool")
    # A flow from Control32 of a shim to DMATrace is not its token route: no check.
    manifest_of(device_of(tile_op(0, 0, 3), flow(4, ("t_0_0", "Control32", 0), ("t_0_0", "DMATrace", 0))))
    if not dies(device_of(tile_op(0, 0), flow(4, ("t_9_9", "Control32", 0), ("t_0_0", "DMATrace", 0))),
                "%t_9_9 is not an aie.tile"):
        fail("a flow from an unknown tile must stop the tool")
    if not dies(device_of(tile_op(0, 0), flow(4, ("t_0_0", "Control32", 0))), "1 sources and 0 dests"):
        fail("a flow without dest must stop the tool")

    # --- iron/launch_plan.py (the table of iron/launch_routes.py)
    # The table names every tile by its COLUMN and ROW (keyword-only fields), so a line cannot mix them up.
    tiles = plan.TILE_ROUTES
    cols = sorted({t.column for t in tiles})
    if not tiles or not plan.ANSWER_ROUTES:
        fail("launch_plan.py has an empty table")
    try:
        plan.TileRoute(0, 2, 27, 0)  # positional: must not be possible
        fail("TileRoute must take keyword arguments only (column=, row=, request_id=, chan=)")
    except TypeError:
        pass

    # validate(): the table of the library is valid, and each way to break it is refused, with a message
    # that names the tile or the column.
    R, A = plan.TileRoute, plan.AnswerRoute
    good_t = [R(column=0, row=1, request_id=26, chan=0), R(column=0, row=2, request_id=27, chan=1)]
    good_a = [A(column=0, answer_id=1)]
    plan.validate(good_t, good_a)
    plan.validate(plan.TILE_ROUTES, plan.ANSWER_ROUTES)
    broken = [
        ("the same tile twice", good_t + [R(column=0, row=2, request_id=28, chan=0)], good_a, "column 0, row 2"),
        ("the shim tile", good_t + [R(column=0, row=0, request_id=28, chan=0)], good_a, "shim tile"),
        ("a negative column", [R(column=-1, row=1, request_id=26, chan=0)], good_a, "column -1"),
        ("request id 32", [R(column=0, row=1, request_id=32, chan=0)], good_a, "5 bits"),
        ("request id -1", [R(column=0, row=1, request_id=-1, chan=0)], good_a, "5 bits"),
        ("channel 2", [R(column=0, row=1, request_id=26, chan=2)], good_a, "control channel 2"),
        ("one request id in two rows", good_t + [R(column=0, row=3, request_id=27, chan=0)], good_a, "request id 27"),
        ("a column without an answer id", good_t + [R(column=2, row=2, request_id=27, chan=0)], good_a, "column 2"),
        ("two answer lines for a column", good_t, good_a + [A(column=0, answer_id=3)], "two lines in ANSWER_ROUTES"),
        ("answer id 32", good_t, [A(column=0, answer_id=32)], "5 bits"),
        ("answer id = a request id", good_t, [A(column=0, answer_id=27)], "also the request id"),
    ]
    for what, t, a, word in broken:
        try:
            plan.validate(t, a)
            fail("validate must refuse: %s" % what)
        except ValueError as e:
            if word not in str(e):
                fail("validate: '%s' is refused, but the message has no '%s': %s" % (what, word, e))

    # request() and answer_id() find a line by the tile (COLUMN, ROW) and say which tile is missing.
    for t in tiles:
        r = plan.request(t.column, t.row)
        if r is not t:
            fail("request(%d, %d) did not return the line of that tile" % (t.column, t.row))
    for c in cols:
        if plan.answer_id(c) not in [a.answer_id for a in plan.ANSWER_ROUTES if a.column == c]:
            fail("answer_id(%d) is not the id of the line of that column" % c)
    missing_col = max(cols) + 1
    for call, word in ((lambda: plan.request(missing_col, 2), "column %d, row 2" % missing_col),
                       (lambda: plan.request(0, 0), "column 0, row 0"),
                       (lambda: plan.answer_id(missing_col), "column %d" % missing_col)):
        try:
            call()
            fail("a tile or a column that is not in the table must stop: %s" % word)
        except LookupError as e:
            if word not in str(e):
                fail("the message does not name '%s': %s" % (word, e))

    print("TEST_MANIFEST_PY", "FAIL (%d)" % bad if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
