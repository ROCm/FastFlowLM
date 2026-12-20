# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..model_config import ModelConfig
from ..constants import ModelArch, QuantType


class muse_glimmer_30b_config(ModelConfig, model_arch=ModelArch.MUSE_GLIMMER_30B):
    """Muse-Glimmer-1.5-30B text decoder, one layer per call.

    2 real kv heads are duplicated to 4 by the host, so 32 Q heads over 4 KV
    heads = 8 per group: one ATTN_IMPL_1x8x1 segment, no pad heads.  Q/K norms
    run before RoPE (default rope.o).  Phase 1 also projects the sigmoid output
    gate (DG = DQ rows), see models/muse-glimmer-30b.h.
    """

    def __init__(self):
        super().__init__(
            name = "muse_glimmer_30b",
            num_heads = 32,
            num_kv_heads = 4,
            intermediate_size = 19968,
            hidden_size = 6656,
            glu_slice = 512,
            vocab_size = 202048,
            head_dim = 128,
            has_qk_norm = True,
            has_sinks = False,
            q_heads_padding = 8,
            q4nx_row_block_size = 32,
            q4nx_col_block_size = 256,
            q4nx_group_size = 32,
            quant_type = QuantType.Q4_K,
        )
        # sigmoid output gate rows, projected right after q/k/v in phase 1
        self.DG = self.DQ
