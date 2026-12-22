# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.


from ..model_config import ModelConfig
from ..constants import ModelArch, QuantType

class qwen35_4b_config(ModelConfig, model_arch=ModelArch.QWEN3_5_4B):
    def __init__(self):
        super().__init__(
            name = "qwen35_4b",
            num_heads = 16,
            num_kv_heads = 4,
            intermediate_size = 9216,
            hidden_size = 2560,
            glu_slice = 1024,
            vocab_size = 248320,
            head_dim = 256,
            kv_head_per_round=1,
            rope_partial_factor = 0.25,
            has_qk_norm = True,
            num_attn_cus = 2,
            # 16/4 = 4 q heads per group, padded to 8 for the 1x8x1 attention CU.
            q_heads_padding = 8,
            PROJ_QUANT_TYPE = QuantType.Q4_K
        )

class qwen35_9b_config(ModelConfig, model_arch=ModelArch.QWEN3_5_9B):
    def __init__(self):
        super().__init__(
            name = "qwen35_9b",
            num_heads = 16,
            num_kv_heads = 4,
            intermediate_size = 12288,
            hidden_size = 4096,
            glu_slice = 1024,
            vocab_size = 248320,
            head_dim = 256,
            kv_head_per_round=1,
            rope_partial_factor = 0.25,
            has_qk_norm = True,
            num_attn_cus = 2,
            # 16/4 = 4 q heads per group, padded to 8 for the 1x8x1 attention CU.
            q_heads_padding = 8,
            PROJ_QUANT_TYPE = QuantType.Q4_K
        )
