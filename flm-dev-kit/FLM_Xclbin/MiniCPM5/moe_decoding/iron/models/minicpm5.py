# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..model_config import ModelConfig
from ..constants import ModelArch, QuantType

class minicpm5_15b_a2_5b_config(ModelConfig, model_arch=ModelArch.MINICPM5_15B_A2_5B):
    def __init__(self):
        super().__init__(
            name = "minicpm5_15b_a2_5b",
            num_heads = 32,
            # 2 KV heads, duplicated to 4 on the host (see models/minicpm5-15b-a2.5b.h)
            num_kv_heads = 4,
            # experts and shared expert are 512 wide; one GLU slice = one proj round of 512
            intermediate_size = 512,
            hidden_size = 2048,
            glu_slice = 512,
            vocab_size = 130560,
            head_dim = 128,
            # 4 attention CUs (2 columns x 2), one KV head each
            kv_head_per_cu = 1,
            num_attn_cus = 4,
            rope_partial_factor = 1.0,
            has_qk_norm = False,
            PROJ_QUANT_TYPE = QuantType.Q4_K,
            num_experts = 160,
            num_active_experts = 16,
        )
