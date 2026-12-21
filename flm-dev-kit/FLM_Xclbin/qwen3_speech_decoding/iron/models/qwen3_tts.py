# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Qwen3-TTS-12Hz-1.7B talker (the Qwen3-ASR-1.7B mixed layer with a 3072-row codec head, models/qwen3-tts-talker.h) and
code predictor (the Qwen3-0.6B layer in Q8_0 with a 2048-row head, models/qwen3-tts-cp.h)."""
from ..model_config import ModelConfig
from ..constants import ModelArch, QuantType


class qwen3_tts_talker_config(ModelConfig, model_arch=ModelArch.QWEN3_TTS_TALKER):
    def __init__(self):
        super().__init__(
            name = "qwen3_tts_talker",
            num_heads = 16,
            num_kv_heads = 8,
            intermediate_size = 6144,
            hidden_size = 2048,
            glu_slice = 1024,
            vocab_size = 3072,
            head_dim = 128,
            has_qk_norm = True,
            quant_type = QuantType.Q41_Q80_MIX,
        )


class qwen3_tts_cp_config(ModelConfig, model_arch=ModelArch.QWEN3_TTS_CP):
    def __init__(self):
        super().__init__(
            name = "qwen3_tts_cp",
            num_heads = 16,
            num_kv_heads = 8,
            intermediate_size = 3072,
            hidden_size = 1024,
            glu_slice = 1024,
            vocab_size = 2048,
            head_dim = 128,
            has_qk_norm = True,
            quant_type = QuantType.Q8_0,
        )
