#
# common/act_codes.py -- the activation codes of the ops mvm, mm and vec_dot_proj.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The one place of the activation codes (the RTP field `act` of mvm, mvm_glu,
mm, mm_glu and vec_dot_proj). The designs import this file and write the codes into their
params headers (ACT_NONE, ACT_GELU, ACT_SILU, ACT_SIGMOID). The kernels and the hosts read
the header. Do not write a code number again in C++ or in a test.

  0 ACT_NONE   no activation: y as it is (the GLU programs: h = gate x up)
  1 ACT_GELU   GELU, tanh form
  2 ACT_SILU   silu (the GLU programs: h = silu(gate) x up)
  3 ACT_SIGMOID sigmoid (only vec_dot_proj: add_act_codes(..., sigmoid=True))

GLU is not a code. It is the program (mvm_glu, mm_glu) and, in the host, a flag.
The ops conv1d (a config key ACTIVATION) and dqmm (GLU is silu only) do not use
these codes.
"""

ACT_NONE = 0
ACT_GELU = 1
ACT_SILU = 2
ACT_SIGMOID = 3
ACT_BITS = 2  # the least bits of an RTP field that holds a code


def add_act_codes(n, field, none_note="", silu_note="", sigmoid=False):
    """Add ACT_NONE, ACT_GELU and ACT_SILU (and ACT_SIGMOID if `sigmoid`) to the
    Numbers `n`. `field`: the name of the RTP field for the comments. The notes
    end the comments of ACT_NONE and ACT_SILU."""
    assert ACT_SIGMOID < 1 << ACT_BITS
    n.add("ACT_NONE", ACT_NONE, f"Value of the {field}: no activation{none_note}.")
    n.add("ACT_GELU", ACT_GELU, f"Value of the {field}: GELU, tanh form.")
    n.add("ACT_SILU", ACT_SILU, f"Value of the {field}: silu{silu_note}.")
    if sigmoid:
        n.add("ACT_SIGMOID", ACT_SIGMOID, f"Value of the {field}: sigmoid.")
