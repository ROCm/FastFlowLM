# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Bonsai-8B (prism-ml): Qwen3-8B with every linear weight in GGUF Q1_0.

    python convert.py -i Bonsai-8B-Q1_0.gguf -o <out> -f bonsai-8b

Nothing is re-quantized: signs and fp16 scales are copied bit for bit. Every Q1_0 scale must be a normal fp16
number (the kernel reads exponent 0 as 2^-15) and a bf16 number (the prefill matmul's default build multiplies by
d in bf16); any other value stops the conversion with the tensor name.
- q/k/v/o/gate/up/down, lm_head: I8 [blocks, 1152], q4nx/q1_npu.py layout; lm_head padded to 155,648 rows.
- token embedding: the GGUF Q1_0 rows unchanged, I8 [151,669, 576], named model.embed_tokens.q1_0.
- norms: BF16 (the GGUF F32 values are all bf16 numbers; any that is not stops the conversion).
"""

import json
import os

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFReader

from ..constants import ModelArch, ModelArchConfigs
from ..model_converter import __Q4NX_Converter
from ..q1_npu import check_bf16_scales, check_normal_scales, pack_q1_npu


class Bonsai8B(__Q4NX_Converter, model_arch=ModelArch.BONSAI_8B):
    lm_head_rows = 155648

    def __init__(self, gguf_reader: GGUFReader):
        self.gguf_reader = gguf_reader
        self.gguf_tensors = []
        self.initialize()

    def _load_config(self, config_file_path: str = "configs"):
        config_path = os.path.join(config_file_path, ModelArchConfigs[self.model_arch])
        print(f"[INFO] Loading Q4NX config from {config_path}")
        self.q4nx_config = json.load(open(config_path))
        blocks = self.q4nx_config["q4nx_config"]
        self.row_block_size = blocks["row_block_size"]
        self.col_block_size = blocks["col_block_size"]
        self.parallel_size = blocks["parallel_size"]
        self.keep_block_in_2D = blocks["keep_block_in_2D"]
        self.q4_0_keep_min_plane = False
        assert self.q4nx_config["default_tensor_type"] == "Q1_0"
        self.default_tensor_type = GGMLQuantizationType.Q1_0
        self.vision_MM_K = None
        self.vision_MM_N = None
        self.audio_MM_K = None
        self.audio_MM_N = None
        self._create_name_maps()

    def convert(self, q4nx_path: str, weights_type: str = 'language'):
        if weights_type != 'language':
            raise ValueError("Bonsai-8B has language weights only")
        for option in ("embed_bf16_path", "head_bf16_path", "engram_path"):
            if getattr(self, option, None):
                raise ValueError(f"{option} is not supported for Bonsai-8B (every weight comes from the Q1_0 GGUF)")

        self.q4nx_tensors = {}
        for name, gguf_tensor in self.gguf_tensors.items():
            q4nx_name = self.forward_name_map[name]
            data = np.asarray(gguf_tensor.data)
            if gguf_tensor.tensor_type == GGMLQuantizationType.F32:
                self.q4nx_tensors[q4nx_name] = self._exact_bf16(name, data)
                continue
            if gguf_tensor.tensor_type != GGMLQuantizationType.Q1_0:
                raise ValueError(f"{name}: unexpected type {gguf_tensor.tensor_type.name}")
            check_normal_scales(data, name)
            check_bf16_scales(data, name)
            if name == "token_embd.weight":
                self.q4nx_tensors[q4nx_name] = torch.from_numpy(data.copy()).view(torch.int8)
            elif name == "output.weight":
                packed = pack_q1_npu(data, padded_rows=self.lm_head_rows)
                self.q4nx_tensors[q4nx_name] = torch.from_numpy(packed).view(torch.int8)
            else:
                self.q4nx_tensors[q4nx_name] = torch.from_numpy(pack_q1_npu(data)).view(torch.int8)

        self._export_q4nx_tensors(q4nx_path)

    def _exact_bf16(self, name: str, data: np.ndarray) -> torch.Tensor:
        f32 = torch.from_numpy(data.astype(np.float32).copy())
        bf16 = f32.to(torch.bfloat16)
        changed = int((bf16.to(torch.float32).view(torch.int32) != f32.view(torch.int32)).sum())
        if changed:
            raise ValueError(f"{name}: {changed} values are not exact in bf16")
        return bf16
