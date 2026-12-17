# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..model_config import ModelConfig
from ..constants import ModelArch, QuantType

class gemma4_26b_a4b_config(ModelConfig, model_arch=ModelArch.GEMMA4_26B_A4B):
    def __init__(self):
        super().__init__(
            name = "gemma4_26b_a4b",
            num_heads = 16,
            # global layers: 2 KV heads (k_eq_v), one per attention CU
            num_kv_heads = 2,
            global_kv_head_per_round = 1,
            # sliding layers: 8 KV heads, 4 per round
            swa_num_kv_heads = 8,
            kv_head_per_round = 4,
            # routed experts are 704 wide, padded to 768; one GLU slice = one
            # proj round of 512 (see models/gemma4-26b-a4b.h)
            intermediate_size = 768,
            dense_size = 2304,
            hidden_size = 2816,
            hidden_size_padded = 3072,
            glu_slice = 512,
            vocab_size = 262144,
            head_dim = 512,
            swa_head_dim = 256,
            has_qk_norm = True,
            num_attn_cus = 1,
            q4nx_row_block_size = 32,
            q4nx_col_block_size = 256,
            PROJ_QUANT_TYPE = QuantType.Q4_K,
            num_experts = 128,
            num_active_experts = 8,
        )
