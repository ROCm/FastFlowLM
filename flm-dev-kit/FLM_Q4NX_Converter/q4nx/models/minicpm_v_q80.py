# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..constants import ModelArch, ModelArchConfigs
from .minicpm_v_bf16 import MiniCPM_V_1B_BF16
from gguf import GGMLQuantizationType
import json
import os
import torch


class MiniCPM_V_1B_Q80(MiniCPM_V_1B_BF16, model_arch=ModelArch.MINICPM_V_1B_Q80):
    """MiniCPM-V-4.7-1B with Q8_0 language weights, from llama.cpp's BF16 GGUF (-f minicpm-v-4.7-1b-q80).

    The bf16 converter builds every tensor first; the ones the config marks Q8_0 (every language
    Linear and output.weight) are then quantized here, not with gguf-py, and written as I8
    [rows/32, cols/256, 8704] blocks. Everything else is written exactly as the bf16 converter
    writes it. The vision tower (-t vision) is the parent's.
    """
    Q8_GROUP = 32
    Q8_MAX = 127

    def __init__(self, gguf_reader):
        print("[INFO] Using MiniCPM_V_1B_Q80 converter")
        self.gguf_reader = gguf_reader
        self.gguf_tensors = []
        self.initialize()

    def _load_config(self, config_file_path: str = "configs"):
        config_path = os.path.join(config_file_path, ModelArchConfigs[self.model_arch])
        print(f"[INFO] Loading Q4NX config from {config_path}")
        with open(config_path) as f:
            self.q4nx_config = json.load(f)

        blocks = self.q4nx_config["q4nx_config"]
        self.row_block_size = blocks["row_block_size"]
        self.col_block_size = blocks["col_block_size"]
        self.parallel_size = blocks["parallel_size"]
        self.keep_block_in_2D = blocks["keep_block_in_2D"]
        self.q4_0_keep_min_plane = False
        if not self.keep_block_in_2D or self.col_block_size % self.Q8_GROUP != 0:
            raise ValueError(f"{config_path}: needs keep_block_in_2D and col_block_size a multiple of {self.Q8_GROUP}")

        self.default_tensor_type = self.get_ggml_type(self.q4nx_config["default_tensor_type"])
        if self.default_tensor_type != GGMLQuantizationType.Q8_0:
            raise ValueError(f"{config_path}: default_tensor_type must be Q8_0")

        vision = self.q4nx_config["vision_config"]
        self.vision_MM_K = vision["vision_MM_K"]
        self.vision_MM_N = vision["vision_MM_N"]
        self.audio_MM_K = None
        self.audio_MM_N = None
        self._create_name_maps()

    def _export_q4nx_tensors(self, q4nx_path: str, filename: str = "model.q4nx"):
        if not self.is_mmproj and filename == "model.q4nx":
            self._quantize_q8_tensors()
        super()._export_q4nx_tensors(q4nx_path, filename)

    def _quantize_q8_tensors(self):
        q8_type = GGMLQuantizationType.Q8_0
        names = [n for n in self.q4nx_tensors
                 if self.tensor_q4nx_type_map[self.backward_name_map[n]] == q8_type]
        clamped_total = 0
        zero_groups_total = 0
        for name in names:
            w = self.q4nx_tensors[name]
            q, d, clamped = self._quantize_q8_0(w)
            self.q4nx_tensors[name] = self._pack_q8_0_blocks(q, d)
            clamped_total += clamped
            zero_groups_total += int((d == 0).sum())
            print(f"Quantizing tensor: {name} {tuple(w.shape)} -> Q8_0 {tuple(self.q4nx_tensors[name].shape)}")
        print(f"[INFO] {len(names)} tensors Q8_0, {clamped_total} values clamped to +-{self.Q8_MAX}, "
              f"{zero_groups_total} all-zero groups")

    def _quantize_q8_0(self, w: torch.Tensor):
        if w.dtype != torch.bfloat16 or w.dim() != 2:
            raise ValueError(f"Q8_0 needs a 2-D bf16 tensor, got {w.dtype} {tuple(w.shape)}")
        rows, cols = w.shape
        if rows % self.row_block_size or cols % self.col_block_size:
            raise ValueError(f"{tuple(w.shape)} is not whole {self.row_block_size} x {self.col_block_size} blocks")

        groups = w.float().reshape(rows, cols // self.Q8_GROUP, self.Q8_GROUP)
        amax = groups.abs().amax(dim=-1, keepdim=True)
        d = (amax / self.Q8_MAX).to(torch.bfloat16).float()

        zero = d == 0
        safe_d = torch.where(zero, torch.ones_like(d), d)
        q = torch.round(groups / safe_d)
        clamped = int((q.abs() > self.Q8_MAX).sum())
        q = q.clamp(-self.Q8_MAX, self.Q8_MAX)
        q = torch.where(zero, torch.zeros_like(q), q)
        return q.to(torch.int8), d.to(torch.bfloat16), clamped

    def _pack_q8_0_blocks(self, q: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        rows = q.shape[0]
        cols = q.shape[1] * self.Q8_GROUP
        row_blocks = rows // self.row_block_size
        col_blocks = cols // self.col_block_size
        groups_per_block = self.col_block_size // self.Q8_GROUP

        scales = d.reshape(row_blocks, self.row_block_size, col_blocks, groups_per_block)
        scales = scales.permute(0, 2, 3, 1).contiguous()
        scales = scales.view(torch.int8).reshape(row_blocks, col_blocks, -1)

        values = q.reshape(row_blocks, self.row_block_size, col_blocks, self.col_block_size)
        values = values.permute(0, 2, 3, 1).contiguous()
        values = values.reshape(row_blocks, col_blocks, -1)

        return torch.cat([scales, values], dim=-1).contiguous()
