# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import os

from ..model_config import ModelConfig
from ..constants import ModelArch, QuantType


def _bonsai_8b_args(quant_type, col_block = 256):
    return dict(
        name = "bonsai_8b",
        num_heads = 32,
        num_kv_heads = 8,
        intermediate_size = 12288,
        hidden_size = 4096,
        glu_slice = 1024,
        vocab_size = 151669,
        head_dim = 128,
        has_qk_norm = True,
        q_heads_padding = 4,
        q4nx_row_block_size = 32,
        q4nx_col_block_size = col_block,
        q4nx_group_size = 32,
        quant_type = quant_type,
    )


def _kv_bfp16():
    # Makefile KV=bf16 (kernels: DECODE_KV_BF16) is the plain bf16 K/V reference build
    return os.environ.get("KV", "bfp16") != "bf16"


class bonsai_8b_config(ModelConfig, model_arch=ModelArch.BONSAI_8B):
    def __init__(self):
        # one weight buffer = Q1_XW blocks of 32 x 256 (kernels: QMM_X_PER_W)
        xw = int(os.environ.get("Q1_XW", "1"))
        super().__init__(**_bonsai_8b_args(QuantType.Q1_0, 256 * xw))
        self.kv_bfp16 = _kv_bfp16()


class bonsai_8b_q4k_config(ModelConfig, model_arch=ModelArch.BONSAI_8B_Q4K):
    def __init__(self):
        super().__init__(**_bonsai_8b_args(QuantType.Q4_K))
        self.kv_bfp16 = _kv_bfp16()
