#
# dqmm/iron/dqmm_q8w_s_design.py -- design q8w: the stream image dqmm_s on packed Q8_0 W (dqmm_s_design.py with q8w).
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
from dqmm_s_design import main

if __name__ == "__main__":
    main("dqmm_q8w_s", q8w=1)
