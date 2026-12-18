# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..model_config import ModelConfig
from ..constants import ModelArch, QuantType

class flint_40b_a2_5b_config(ModelConfig, model_arch=ModelArch.FLINT_40B_A2_5B):
    def __init__(self):
        super().__init__(
            name = "flint_40b_a2_5b",
            num_heads = 32,
            num_kv_heads = 4,
            # one routed slot is half an expert (see models/flint-moe.h); one GLU
            # slice = one proj round of 512
            intermediate_size = 256,
            shared_intermediate_size = 1024,
            hidden_size = 2048,
            glu_slice = 512,
            vocab_size = 150144,
            head_dim = 128,
            # 4 attention CUs (2 columns x 2), one KV head each, 8 q heads each
            kv_head_per_cu = 1,
            num_attn_cus = 4,
            q_heads_padding = 8,
            rope_partial_factor = 1.0,
            has_qk_norm = True,
            has_sinks = True,
            PROJ_QUANT_TYPE = QuantType.Q4_K,
            # router logits; the router emits 2 * 6 = 12 half-expert slots
            num_experts = 256,
            num_active_experts = 12,
        )
