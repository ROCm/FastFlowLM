# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""The facts of the npu9 device (AIE4 client) that are NOT in the register database.

tools/gen_hw.py reads this file and the register database (registers.tsv) and writes
include/launch/hw/hw_gen.hpp. Every number here has its source next to it; the generator
checks them against the database where it can (see gen_hw.py, `check_device`).

Sources:
  SPEC  AIE4 Architecture Specification v1.6 (aie4-knowledge-base/aie4-document/pdf/
        AIE4-ArchSpec-v1.6-with-highlight.pdf), section and page of the PDF.
  MEASURED  seen on the device by the launch library (vadd).
"""

# The fields of an array address.
# SPEC §3.8.1 pp.172-173: the column is bits [31:25] (7 bits), the row of the
# address space is bits [24:20] (5 bits); one address row is 1 MiB.
ADDRESS = {
    "col_shift": 25,
    "col_bits": 7,
    "row_shift": 20,
    "row_bits": 5,
}

# The tiles that exist. A column is, by logical row: the shim tile (row 0),
# mem_rows mem tiles, then core_rows core tiles (as aiecc, AIETargetModel.h
# BaseNPU3TargetModel). SPEC §2.1 p.31 ("Array Size: 4 tile rows, 3 columns,
# 1 MEM rows"); also SPEC p.418 ("entire array of 3 columns, 4 compute Tile
# rows, 1 MEM row").
# A mem tile owns mem_address_rows address rows, any other tile one.
# SPEC Table 3-49 (§3.8.1): shim = address row 0 (1 MiB); MEM = address rows
# 1 to 5 (5 MiB, one tile); compute tiles from address row 6, 1 MiB each.
ARRAY = {
    "cols": 3,
    "mem_rows": 1,
    "core_rows": 4,
    "mem_address_rows": 5,
}

# The actor of the task-complete token of each shim DMA channel:
# (direction, channel, actor). SPEC §3.4.5.2 Table 3-23 p.114, column "Shim":
# 0 S2MM0, 1 Trace_S2MM (in place of S2MM1), 2 S2MM1, 6..9 MM2S0..3,
# 16 Ctrl_MM2S0, 17 Ctrl_MM2S1. MEASURED in vadd for S2MM 0/1, MM2S 0..3 and
# the trace S2MM; the control actors 16 and 17 are SPEC only.
# (Table 3-23 also lists 3 = "S2MM3" for the shim; the shim has no S2MM 3
# channel in the register database, so it is left out.)
SHIM_ACTORS = [
    ("s2mm", 0, 0),
    ("trace_s2mm", 0, 1),
    ("s2mm", 1, 2),
    ("mm2s", 0, 6),
    ("mm2s", 1, 7),
    ("mm2s", 2, 8),
    ("mm2s", 3, 9),
    ("control_mm2s", 0, 16),
    ("control_mm2s", 1, 17),
]
