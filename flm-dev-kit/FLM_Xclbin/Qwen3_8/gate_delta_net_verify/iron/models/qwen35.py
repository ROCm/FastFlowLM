# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.


from ..model_config import ModelConfig
from ..constants import ModelArch, QuantType

class qwen35_4b_config(ModelConfig, model_arch=ModelArch.QWEN3_5_4B):
    def __init__(self):
        super().__init__(
            name = "qwen35_4b",
            intermediate_size = 9216,
            hidden_size = 2560,
            glu_slice = 1024,
            vocab_size = 248320,
            linear_num_heads = 32,
            linear_conv_kernel_size = 4,
            linear_qk_head_dim = 128,
            linear_v_head_dim = 128,
            linear_num_qk_heads = 16,
            num_delta_net_cts = 4,
            PROJ_QUANT_TYPE = QuantType.Q4_K,
            AB_PROJ_QUANT_TYPE = QuantType.Q8_0
        )

class qwen35_9b_config(ModelConfig, model_arch=ModelArch.QWEN3_5_9B):
    def __init__(self):
        super().__init__(
            name = "qwen35_9b",
            intermediate_size = 12288,
            hidden_size = 4096,
            glu_slice = 1024,
            vocab_size = 248320,
            linear_num_heads = 32,
            linear_conv_kernel_size = 4,
            linear_qk_head_dim = 128,
            linear_v_head_dim = 128,
            linear_num_qk_heads = 16,
            num_delta_net_cts = 4,
            PROJ_QUANT_TYPE = QuantType.Q4_K,
            AB_PROJ_QUANT_TYPE = QuantType.Q8_0
        )
