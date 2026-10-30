#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# (c) Copyright 2026 Advanced Micro Devices, Inc.
#
# The IRON side of the launch library (aie4-launchlib/launchlib). A design adds
# ONE call to its `device_body`:
#
#     import os, sys
#     sys.path.insert(0, "<path to launchlib>/iron")        # see README.md
#     from launch_routes import launch_routes
#     ...
#     launch_routes(shim, mem, computes, COL)               # after the tiles are made
#
# The call adds the routes and shim allocations that the launch library needs
# to send the state of an app (PM, DM, BDs, locks) and the PM of the next app to
# the tiles of a column with control packets, and to get the answers back:
#
#   requests (shim control DMA -> TileControl of the tile; the BD adds the header)
#   shim ctrl MM2S 0 --(id 26)--> mem tile
#                    \-(id 27)--> core row 2      \-(id 29)--> core row 3
#   shim ctrl MM2S 1 --(id 30)--> core row 4      \-(id 31)--> core row 5
#
#   answers (the response to the last packet of a stream is the barrier)
#   Control32 of the mem tile and of every core --(answer id of the column)--> DMATrace
#   of the shim = the trace S2MM channel (the design has no trace)
#   (the ids above are those of column 0 in launch_plan.py)
#
# The packets are not made here. The library makes them at run time from the CDO
# and the core ELFs of the design (include/launch/rt/packets.hpp). The ids and the
# channel plan are in ONE table, launch_plan.py. This file builds the routes from it, and
# tools/make_package.py writes it into manifest.txt, where the library reads it. So the
# routes and the packets cannot differ.
#
# Packet format (AIE4 spec 3.4.6, Table 3-26): stream header (pkt id), control
# word, up to 16 data words. The stream header is used for routing only and is
# removed at the TileControl port (keep_pkt_header = false).
#
# The packet ids are the controller ids of the rows of the tile map
# (AIETargetModel::getTileToControllerIdMap, column-wise unique). They are chosen
# so that the single-level LUT bit masking of the packet header does not deadlock.
#
# The design needs nothing else: no trace, no reset of the mem-tile DMA channels
# (the reset step of the kernel does it), no start of the cores by the runtime sequence
# beyond what its own Python sequence does. Its runtime sequence is rewritten in
# C++ (the host program's sequence.hpp). The `uC-DMA` transport of the library
# needs no route at all.
#
from aie.dialects.aie import *
from aie.ir import BoolAttr

from launch_plan import answer_id, request  # the one table of ids and channels (same folder)

MEM_ROW = 1


def ctrl_alloc_name(col, chan):
    """Name of the shim DMA allocation of a control MM2S channel (the name that
    the column control overlay of mlir-aie uses)."""
    return f"ctrlpkt_col{col}_ctrl_mm2s_chan{chan}"


def answer_alloc_name(col):
    """Name of the shim allocation of the trace S2MM channel that takes the answers."""
    return f"ctrlpkt_col{col}_answer"


def launch_routes(shim, mem, computes, col=0):
    """Add the routes and allocations of the launch library for one column.

    ``shim``, ``mem``: the shim tile and the mem tile of the column.
    ``computes``: the core tile ops (rows 2..5).
    Return {row: allocation name of its control channel}.

    The task-complete token of a control channel returns on Control32:1 (measured:
    a wait on control channel 1 hangs without that route). The designs route both
    Control32 streams to the uC in their base setup, before they call this function
    (AIEPlaceTiles.cpp, emitAIE4ControlWiring).
    """
    names = {}
    # All request routes come first, then the answers (exp5: the order of the
    # flows matters for the pathfinder).
    mem_route = request(col, MEM_ROW)
    pf = packetflow(
        mem_route.request_id,
        shim,
        WireBundle.DMAControl,
        mem_route.chan,
        [{"dest": mem, "port": WireBundle.TileControl, "channel": 0}],
        keep_pkt_header=False,
    )
    pf.operation.attributes["priority_route"] = BoolAttr.get(True)
    names[MEM_ROW] = ctrl_alloc_name(col, mem_route.chan)
    for tile in computes:
        row = int(tile.row.value)
        route = request(col, row)
        pf = packetflow(
            route.request_id,
            shim,
            WireBundle.DMAControl,
            route.chan,
            [{"dest": tile, "port": WireBundle.TileControl, "channel": 0}],
            keep_pkt_header=False,
        )
        pf.operation.attributes["priority_route"] = BoolAttr.get(True)
        names[row] = ctrl_alloc_name(col, route.chan)
    for chan in sorted({request(col, r).chan for r in names}):
        shim_dma_allocation(ctrl_alloc_name(col, chan), shim, DMAChannelDir.ControlMM2S, chan)

    # The answers of every tile of the column go to the trace S2MM channel of
    # the shim. The header word is part of the answer, so it is kept.
    for tile in [mem] + list(computes):
        packetflow(
            answer_id(col),
            tile,
            WireBundle.Control32,
            0,
            [{"dest": shim, "port": WireBundle.DMATrace, "channel": 0}],
            keep_pkt_header=True,
        )
    shim_dma_allocation(answer_alloc_name(col), shim, DMAChannelDir.TraceS2MM, 0)
    return names
