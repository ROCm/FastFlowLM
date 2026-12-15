#
# mm/iron/mm_glu_design.py -- the image mm_glu of the op mm: GLU (gate | up panels, y half as wide), 4 cores a column, 1 pass, y group 6.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The mm_glu design: y = act(gate) up, 4 cores a column, 1 pass, y group <= 6, run-time K / N / L. mm_design.py has the design."""

from mm_design import main

main("mm_glu")
