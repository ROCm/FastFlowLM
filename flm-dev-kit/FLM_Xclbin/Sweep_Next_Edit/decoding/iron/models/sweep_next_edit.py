# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..model_config import ModelConfig
from ..constants import ModelArch, QuantType


class sweep_next_edit_1_5b_config(ModelConfig, model_arch=ModelArch.SWEEP_NEXT_EDIT_1_5B):
    """Sweep Next-Edit 1.5B: Qwen2 decoder, Q8_0, QKV bias, 2 KV heads repeated to 4 by the converter."""

    def __init__(self):
        super().__init__(
            name = "sweep_next_edit_1_5b",
            num_heads = 12,
            num_kv_heads = 4,
            intermediate_size = 9216,
            hidden_size = 1536,
            glu_slice = 1024,
            vocab_size = 43839,
            head_dim = 128,
            has_qk_norm = False,
            has_attn_bias = True,
            # ATTN_IMPL_1x8x1 pads each 3-head Q group to 8 (kernels/model_spec.h GQA_SEGMENT_SIZE)
            q_heads_padding = 8,
            # mirrors QUANT_TYPE in models/<model>.h; sets the packed block size
            quant_type = QuantType.Q8_0,
        )


class sweep_next_edit_0_5b_config(ModelConfig, model_arch=ModelArch.SWEEP_NEXT_EDIT_0_5B):
    """Sweep Next-Edit 0.5B: as the 1.5B, zero-padded by the converter to hidden 1024, 16 Q heads, FFN 5120."""

    def __init__(self):
        super().__init__(
            name = "sweep_next_edit_0_5b",
            num_heads = 16,
            num_kv_heads = 4,
            intermediate_size = 5120,
            hidden_size = 1024,
            glu_slice = 1024,
            vocab_size = 151936,
            head_dim = 64,
            has_qk_norm = False,
            has_attn_bias = True,
            q_heads_padding = 8,
            quant_type = QuantType.Q8_0,
        )
