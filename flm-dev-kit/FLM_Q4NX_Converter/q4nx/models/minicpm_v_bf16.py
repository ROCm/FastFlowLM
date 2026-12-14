# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..constants import ModelArch, ModelArchConfigs
from ..gguf_tensor import GGUFTensor
from .minicpm_v import MiniCPM_V_1B
from gguf import GGMLQuantizationType
from einops import rearrange
import json
import os
import torch


class MiniCPM_V_1B_BF16(MiniCPM_V_1B, model_arch=ModelArch.MINICPM_V_1B_BF16):
    """MiniCPM-V-4.7-1B with no quantization, from llama.cpp's BF16 GGUF (-f minicpm-v-4.7-1b-bf16).

    Every 2-D language weight is written as plain row-major bf16 (N, K); the engine lays it
    out for the kernels at load time. ssm_{alpha,beta} stay bf16 at their logical 16 rows,
    with .bf16 twins holding the same values. output.weight is zero-padded to whole
    LM_HEAD_ROW_ROUND row rounds. The vision tower (-t vision) is the parent's.
    """
    LM_HEAD_ROW_ROUND = 512
    LANGUAGE_SOURCE_TYPES = (GGMLQuantizationType.BF16, GGMLQuantizationType.F32)

    def __init__(self, gguf_reader):
        print("[INFO] Using MiniCPM_V_1B_BF16 converter")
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

        self.default_tensor_type = self.get_ggml_type(self.q4nx_config["default_tensor_type"])
        if self.default_tensor_type != GGMLQuantizationType.BF16:
            raise ValueError(f"{config_path}: default_tensor_type must be BF16")

        vision = self.q4nx_config["vision_config"]
        self.vision_MM_K = vision["vision_MM_K"]
        self.vision_MM_N = vision["vision_MM_N"]
        self.audio_MM_K = None
        self.audio_MM_N = None
        self._create_name_maps()

    def _read_gguf_tensors(self):
        super(MiniCPM_V_1B, self)._read_gguf_tensors()

        if self.is_mmproj:
            self._fuse_vision_qkv()
            return

        self._check_language_source_types()
        for key in list(self.gguf_tensors.keys()):
            for proj in self.AB_PROJ_NAMES:
                if key.endswith(f".{proj}.weight"):
                    self._add_bf16_twin(key, proj)

    def _check_language_source_types(self):
        bad = [f"{t.name} ({t.tensor_type.name})" for t in self.gguf_tensors.values()
               if t.tensor_type not in self.LANGUAGE_SOURCE_TYPES]
        if bad:
            raise ValueError(f"{len(bad)} tensor(s) are quantized; this converter takes the BF16 GGUF "
                             f"(convert_hf_to_gguf.py --outtype bf16, no llama-quantize): {bad[:5]}")

    def _add_bf16_twin(self, key: str, proj: str):
        src = self.gguf_tensors[key]
        twin = key.replace(f".{proj}.weight", f".{proj}.bf16.weight")
        self.gguf_tensors[twin] = GGUFTensor(name=twin, shape=src.shape, data=src.data.copy(),
                                             tensor_type=src.tensor_type)

    def convert(self, q4nx_path: str, weights_type: str = 'language'):
        if weights_type != "language" or self.is_mmproj:
            return super().convert(q4nx_path, weights_type)

        self.q4nx_tensors = {}
        self._drop_mtp_tensors()
        self._check_gdn_heads_not_tiled()
        q_head_dim = self.gguf_reader.fields["qwen35.attention.value_length"].contents()

        for name, gguf_tensor in self.gguf_tensors.items():
            if name not in self.forward_name_map:
                print(f"[WARN] No name mapping for {name}, skipping")
                continue
            new_name = self.forward_name_map[name]
            w = gguf_tensor.unpack(GGMLQuantizationType.BF16)[0]

            if name.endswith((".ssm_a", ".ssm_dt.bias")):
                self.q4nx_tensors[new_name] = w.to(torch.float32).contiguous()
                print(f"Processing tensor: {name} {tuple(w.shape)} -> {new_name} F32")
                continue

            if name.endswith(".ssm_conv1d.weight"):
                w = w.T
            elif new_name.endswith("self_attn.q_proj.weight"):
                w = rearrange(w, '(g p h) c -> (p g h) c', p=2, h=q_head_dim)
            elif name == "output.weight":
                w = self._pad_lm_head_rows(w)

            w = w.to(torch.bfloat16).contiguous()
            print(f"Processing tensor: {name} {tuple(w.shape)} -> {new_name} BF16")
            self.q4nx_tensors[new_name] = w

        self._extract_tokenizer_json(q4nx_path)
        self._export_q4nx_tensors(q4nx_path)

    def _check_gdn_heads_not_tiled(self):
        fields = self.gguf_reader.fields
        n_qk_groups = fields["qwen35.ssm.group_count"].contents()
        n_v_heads = fields["qwen35.ssm.inner_size"].contents() // fields["qwen35.ssm.state_size"].contents()
        if n_v_heads != n_qk_groups:
            raise ValueError(f"{n_v_heads} v heads over {n_qk_groups} qk groups: the 1B has equal counts, "
                             f"this converter does not undo llama.cpp's head tiling")

    def _pad_lm_head_rows(self, w: torch.Tensor) -> torch.Tensor:
        rows = w.shape[0]
        pad = -rows % self.LM_HEAD_ROW_ROUND
        if pad == 0:
            return w
        print(f"[INFO] Zero-padding output.weight from {rows} to {rows + pad} rows")
        return torch.cat([w, torch.zeros((pad, w.shape[1]), dtype=w.dtype)], dim=0)
