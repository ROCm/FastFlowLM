#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# (c) Copyright 2026 Advanced Micro Devices, Inc.
#
# The control plan of the launch library: THE ONE TABLE of the numbers that the
# control packets need. Nothing of it is written in C++.
#
#   TILE_ROUTES    one line for each tile that takes control packets. The line
#                  names the tile by its COLUMN and its logical ROW, and has the
#                  packet id of its request route and the shim control MM2S
#                  channel that sends the packets (the shim has two).
#   ANSWER_ROUTES  one line for each column: the packet id of the answers of the
#                  tiles of that column.
#
# A tile is named by its logical position, as in the design and in manifest.txt:
# COLUMN, and ROW (0 shim tile, 1 mem tile, 2 and up core tiles). The ids are not
# a rule of the column or of the row. A new column is a new set of lines here,
# with the ids that the tile map gives it. A tile or a column that has no line
# stops the tools (make_package.py, launch_routes.py) with the name of the tile.
#
# Two readers (this file imports no module, so both can import it):
#
#   iron/launch_routes.py     builds the routes of the design from the table
#                             (needs the `aie` module of the IRON environment).
#   tests/test_manifest.py    checks the table and launch_routes.py.
#
# tools/make_package.py does not read this file: it writes the routes of the
# built design (aie.packet_flow) into the manifest (`route` lines).
#
# So a change here reaches the design (rebuild it: the Makefiles of the designs
# depend on this file) and the library (run `make package` again). Nothing else
# has to change.
#
# The request ids are the controller ids of the tile map
# (AIETargetModel::getTileToControllerIdMap). make_package.py checks that the
# MLIR of the design has the same id for the tile, and stops if it does not.
# They are chosen so that the single-level LUT bit masking of the packet header
# does not deadlock.
#

# A packet id has 5 bits (packet header, and the answer field of a control word).
MAX_PACKET_ID = 31


class TileRoute:
    """The control route of ONE tile. The fields are keyword-only, so a line of the
    table always says which number is which."""

    def __init__(self, *, column, row, request_id, chan):
        self.column = column  # logical column of the tile
        self.row = row  # logical row of the tile: 1 mem tile, 2 and up core tiles
        self.request_id = request_id  # packet id of the requests to the tile
        self.chan = chan  # shim control MM2S channel that sends them: 0 or 1

    def __repr__(self):
        return "TileRoute(column=%r, row=%r, request_id=%r, chan=%r)" % (self.column, self.row, self.request_id, self.chan)


class AnswerRoute:
    """The answers of ONE column."""

    def __init__(self, *, column, answer_id):
        self.column = column  # logical column
        self.answer_id = answer_id  # packet id of the answers of every tile of the column

    def __repr__(self):
        return "AnswerRoute(column=%r, answer_id=%r)" % (self.column, self.answer_id)


# ---------------------------------------------------------------------------------------
# THE TABLE. One line for each tile. Column 0 only: it is the one that is built and tested.
# ---------------------------------------------------------------------------------------
TILE_ROUTES = [
    # mem tile
    TileRoute(column=0, row=1, request_id=26, chan=0),
    # core tiles
    TileRoute(column=0, row=2, request_id=27, chan=0),
    TileRoute(column=0, row=3, request_id=29, chan=0),
    TileRoute(column=0, row=4, request_id=30, chan=1),
    TileRoute(column=0, row=5, request_id=31, chan=1),
    # Columns 1 and 2: the same ids as column 0. The tile map is column-wise
    # unique (getTileToControllerIdMap(true)), and every route stays in its column
    # (shim of column c -> tiles of column c).
    TileRoute(column=1, row=1, request_id=26, chan=0),
    TileRoute(column=1, row=2, request_id=27, chan=0),
    TileRoute(column=1, row=3, request_id=29, chan=0),
    TileRoute(column=1, row=4, request_id=30, chan=1),
    TileRoute(column=1, row=5, request_id=31, chan=1),
    TileRoute(column=2, row=1, request_id=26, chan=0),
    TileRoute(column=2, row=2, request_id=27, chan=0),
    TileRoute(column=2, row=3, request_id=29, chan=0),
    TileRoute(column=2, row=4, request_id=30, chan=1),
    TileRoute(column=2, row=5, request_id=31, chan=1),
]

# One line for each column that has tile routes. (The first plan used 1 + 2 * COLUMN.)
ANSWER_ROUTES = [
    AnswerRoute(column=0, answer_id=25),
    AnswerRoute(column=1, answer_id=25),
    AnswerRoute(column=2, answer_id=25),
]


def validate(tile_routes, answer_routes):
    """Stop (ValueError) if the table cannot be used. The module runs this on its own
    table when it is imported, so a wrong line stops the design and the packager early,
    with the name of the tile."""
    seen = {}
    for t in tile_routes:
        where = "tile (column %r, row %r)" % (t.column, t.row)
        if not isinstance(t.column, int) or t.column < 0:
            raise ValueError("%s: the column must be 0 or more" % where)
        if not isinstance(t.row, int) or t.row < 1:
            raise ValueError("%s: the row must be 1 (mem tile) or more; the shim tile (row 0) takes no control packets" % where)
        if (t.column, t.row) in seen:
            raise ValueError("%s has two lines in TILE_ROUTES" % where)
        seen[(t.column, t.row)] = t
        if not isinstance(t.request_id, int) or not 0 <= t.request_id <= MAX_PACKET_ID:
            raise ValueError("%s: request id %r does not fit in 5 bits (0 to %d)" % (where, t.request_id, MAX_PACKET_ID))
        if t.chan not in (0, 1):
            raise ValueError("%s: control channel %r does not exist (the shim has 0 and 1)" % (where, t.chan))
    answers = {}
    for a in answer_routes:
        if not isinstance(a.column, int) or a.column < 0:
            raise ValueError("column %r: the column must be 0 or more" % (a.column,))
        if a.column in answers:
            raise ValueError("column %d has two lines in ANSWER_ROUTES" % a.column)
        if not isinstance(a.answer_id, int) or not 0 <= a.answer_id <= MAX_PACKET_ID:
            raise ValueError("column %d: answer id %r does not fit in 5 bits (0 to %d)" % (a.column, a.answer_id, MAX_PACKET_ID))
        answers[a.column] = a
    for column in sorted({t.column for t in seen.values()}):
        if column not in answers:
            raise ValueError("column %d has tile routes but no line in ANSWER_ROUTES" % column)
        ids = {}
        for t in seen.values():
            if t.column == column:
                if t.request_id in ids:
                    raise ValueError("column %d: the request id %d is used by row %d and by row %d" % (column, t.request_id, ids[t.request_id], t.row))
                ids[t.request_id] = t.row
        if answers[column].answer_id in ids:
            raise ValueError("column %d: the answer id %d is also the request id of row %d" % (column, answers[column].answer_id, ids[answers[column].answer_id]))


def request(column, row):
    """The TileRoute of the tile at (``column``, ``row``) (a logical position)."""
    for t in TILE_ROUTES:
        if t.column == column and t.row == row:
            return t
    raise LookupError(
        "launch_plan.py has no control route for the tile (column %d, row %d): "
        "add TileRoute(column=%d, row=%d, request_id=..., chan=...) to TILE_ROUTES" % (column, row, column, row)
    )


def answer_id(column):
    """Packet id of the answers of the tiles of column ``column``."""
    for a in ANSWER_ROUTES:
        if a.column == column:
            return a.answer_id
    raise LookupError(
        "launch_plan.py has no answer id for column %d: add AnswerRoute(column=%d, answer_id=...) to ANSWER_ROUTES"
        % (column, column)
    )


validate(TILE_ROUTES, ANSWER_ROUTES)
