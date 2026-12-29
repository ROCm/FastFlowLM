# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..model_config import ModelConfig
from ..constants import ModelArch, QuantType


class exaone_2_4b_config(ModelConfig, model_arch=ModelArch.EXAONE_2_4B):
    """EXAONE-3.5-2.4B-Instruct: head_dim 80 (independent of hidden_size / num_heads), all Q8_0."""

    def __init__(self):
        super().__init__(
            name = "exaone_2_4b",
            num_heads = 32,
            num_kv_heads = 8,
            intermediate_size = 7168,
            hidden_size = 2560,
            glu_slice = 1024,
            vocab_size = 102400,
            head_dim = 80,
            # mirrors QUANT_TYPE in models/exaone-2.4b.h; sets the packed block size
            quant_type = QuantType.Q8_0,
        )


class exaone_2_4b_q4k_config(ModelConfig, model_arch=ModelArch.EXAONE_2_4B_Q4K):
    """EXAONE-3.5-2.4B-Instruct with Q4_K layer weights and a Q8_0 lm_head."""

    def __init__(self):
        super().__init__(
            name = "exaone_2_4b_q4k",
            num_heads = 32,
            num_kv_heads = 8,
            intermediate_size = 7168,
            hidden_size = 2560,
            glu_slice = 1024,
            vocab_size = 102400,
            head_dim = 80,
            # mirrors QUANT_TYPE in models/exaone-2.4b-q4k.h
            quant_type = QuantType.Q4_K,
        )
