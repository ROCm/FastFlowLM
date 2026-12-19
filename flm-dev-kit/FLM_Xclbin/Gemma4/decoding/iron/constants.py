# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

from enum import IntEnum, auto

class proj_pkt_id(IntEnum):
    to_rope = 1
    to_swa_rope = 2
    to_rms = 4
    to_glu = 8


class to_proj_x_in_pkt_id(IntEnum):
    from_rms = 0
    from_attn = 0
    from_swa_attn = 0
    from_glu = 22

class rms_pkt_id(IntEnum):
    to_proj = 0
    to_st = 5

class it1_pkt_id(IntEnum):
    to_rms  = 0
    to_rope = 1


class ModelArch(IntEnum):
    GEMMA4_E2B = auto()
    GEMMA4_E4B = auto()

ModelArchNames: dict[ModelArch, str] = {
    ModelArch.GEMMA4_E2B: "GEMMA4_E2B",
    ModelArch.GEMMA4_E4B: "GEMMA4_E4B",
}

# Addresses the host writes while the kernel runs ("RTP"s).
#
# FLM_DLL hard-codes these. The engine picks one of two books by
# intermediate_size, so this table uses the same key:
#   FLM_DLL/detail/gemma4e_flash/gemma4e_flash_sequence.cpp:26-31
#       if (INTERMEDIATE_SIZE == 6144)  -> e2b_rtp_addresses
#       else if (INTERMEDIATE_SIZE == 10240) -> e4b_rtp_addresses
# The numbers are copied from gemma4e_flash_sequence.hpp:65-95, and the four
# other gemma4e engines (npu, dflash, dflash_flash) hold the same two books.
#
# The old build kept these buffers in place with
# --alloc-scheme=basic-sequential, which upstream mlir-aie removed. Buffers
# that still land on the right address are left to the allocator; only the
# ones that moved are pinned, because a pin costs core data memory.
RTP_ADDRESS_BOOK: dict[int, dict[str, int]] = {
    6144: {   # e2b
        "l_qk": 57344,
        "l_kv": 14976,
        "swa_l_qk": 9216,
        "swa_l_kv": 40960,
        "proj_swa": 33280,
        "proj_skip": 49664,
        "rms_swa": 52224,
        "rms_skip": 25600,
        "rope_skip_kv": 33792,
        "swa_rope_skip_kv": 33280,
        "glu_skip": 34816,
    },
    10240: {  # e4b
        "l_qk": 57344,
        "l_kv": 14976,
        "swa_l_qk": 53248,
        "swa_l_kv": 57664,
        "proj_swa": 33280,
        "proj_skip": 49664,
        "rms_swa": 55328,
        "rms_skip": 55392,
        "rope_skip_kv": 34816,
        "swa_rope_skip_kv": 33792,
        "glu_skip": 30720,
    },
}

# Upstream aiecc measures each core's stack from its call graph and refuses to
# build when the declared stack_size is too small. On upstream main's Peano the
# E4B swa_attn_kv kernel needs 1728 bytes, more than the 1024 this tile used to
# declare. E2B needs only 448, so it keeps 1024: growing its stack would shift
# that tile's allocator-placed buffers for no reason.
SWA_ATTN_KV_STACK_BYTES: dict[int, int] = {
    6144: 1024,
    10240: 1728,
}
