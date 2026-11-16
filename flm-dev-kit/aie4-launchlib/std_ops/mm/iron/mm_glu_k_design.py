#
# mm/iron/mm_glu_k_design.py -- the GLU form of the streamed-K image (y = act(gate) up). mm_k_design.py has the design.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The mm_glu_k design: streamed K, GLU. mm_k_design.py has the design."""

from mm_k_design import main

main("mm_glu_k")
