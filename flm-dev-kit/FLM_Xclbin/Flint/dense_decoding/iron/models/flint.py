# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..model_config import ModelConfig
from ..constants import ModelArch, QuantType


class flint_40b_a2_5b_dense_config(ModelConfig, model_arch=ModelArch.FLINT_40B_A2_5B_DENSE):
    """RecursiveSI Flint 1.1 -- the dense layers (0 and 1) only.

    Layers 2-48 are MoE and run on ../moe_decoding.  Q/K norms run *before*
    RoPE, like Qwen3, so the default rope.o is right.  Every layer has learned
    attention sinks (has_sinks): see models/flint-dense.h.

    32 Q heads over 4 KV heads = 8 per group: exactly one ATTN_IMPL_1x8x1
    segment, so q_heads_padding = 8 adds no pad heads.
    """

    def __init__(self):
        super().__init__(
            name = "flint_40b_a2_5b_dense",
            num_heads = 32,
            num_kv_heads = 4,
            intermediate_size = 6144,
            hidden_size = 2048,
            glu_slice = 512,
            vocab_size = 150144,
            head_dim = 128,
            has_qk_norm = True,
            has_sinks = True,
            # ATTN_IMPL_1x8x1: 8 Q heads per group, no padding needed
            q_heads_padding = 8,
            q4nx_row_block_size = 32,
            q4nx_col_block_size = 256,
            q4nx_group_size = 32,
            # mirrors QUANT_TYPE in models/<model>.h; sets the packed block size
            quant_type = QuantType.Q4_K,
        )
