#
# mm/iron/mm_w_design.py -- M-partitioned local-x + 3-shim stream-broadcast W image of op mm, 4 cores a column.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The mm_w design: M-partitioned resident x across 3 columns + 3-shim stream-broadcast W on AXI Intf 0."""

from mm_design import main

main("mm_w")
