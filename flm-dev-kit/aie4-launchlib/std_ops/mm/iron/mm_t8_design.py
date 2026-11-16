#
# mm/iron/mm_t8_design.py -- the image mm_t8 of the op mm: 1 core a column, 1 pass, largest y group 8.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The mm_t8 design: 1 core a column, 1 pass, largest y group 8. mm_design.py has the design."""

from mm_design import main

main("mm_t8")
