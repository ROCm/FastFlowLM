# common/aie4_hw.py -- AIE4 hardware numbers that the IRON designs use.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# A core reads its own lock n as lock id CORE_LOCK_BASE + n.
# Form B kernels get constant(CORE_LOCK_BASE + id) as an argument.
# C++ code does not contain this number.
CORE_LOCK_BASE = 48
