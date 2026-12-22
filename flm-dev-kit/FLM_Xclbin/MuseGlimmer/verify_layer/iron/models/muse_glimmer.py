# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..model_config import ModelConfig
from ..constants import ModelArch, QuantType


class muse_glimmer_30b_config(ModelConfig, model_arch=ModelArch.MUSE_GLIMMER_30B):
    """Muse-Glimmer-1.5-30B, one decoder layer for L_TOKENS rows.

    32 q heads over 2 kv heads; the weight blob duplicates the kv heads to 4
    (dup head j = original head j // 2), so the array sees 4 kv heads with 8 q
    heads each -- one kv head per attention CU, no q padding. Full-width RoPE
    (NEOX) on the sliding-window layers; the global layers get the identity
    rotation from the host.
    """
    def __init__(self):
        super().__init__(
            name = "muse_glimmer_30b",
            num_heads = 32,
            num_kv_heads = 4,            # 2 real kv heads, duplicated
            intermediate_size = 19968,
            hidden_size = 6656,
            glu_slice = 512,
            vocab_size = 202048,
            head_dim = 128,
            kv_head_per_round = 1,
            rope_partial_factor = 1.0,
            has_qk_norm = True,
            num_attn_cus = 2,
            # 32 / 4 = 8 q heads per kv head: already the 8 rows of the 1x8x1 CU
            q_heads_padding = 8,
            PROJ_QUANT_TYPE = QuantType.Q4_K
        )
