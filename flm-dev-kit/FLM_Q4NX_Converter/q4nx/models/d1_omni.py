# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""LiquidAI d1-Omni-2B (HF safetensors) -> model.q4nx, vision_weight.q4nx and audio_weight.q4nx, all BF16.

d1 reads hidden rows, it never samples, so the package keeps every weight in BF16 and the engine lays the backbone's
linears out for its bfp16 prefill kernel at load (the bfp16 rounding happens there, once).

  * model.q4nx: the LFM3-1.7B backbone under the lfm3 q4nx names (model.token_embd.weight, model.layers.{i}.*,
    model.embedding_norm.weight); the short-convolution kernel [2048, 1, 7] is stored as [2048, 7]. The embedding is
    tied, so there is no lm_head.
  * vision_weight.q4nx: model.vision_tower.* and model.multi_modal_projector.*, HF names and layouts.
  * audio_weight.q4nx: model.audio_encoder.* and model.audio_projector.*, HF names and layouts.

The speech-output heads (codebook_embedding, depth_decoder) are not used by d1 and are dropped.
"""
from pathlib import Path

import torch
from safetensors import safe_open

from ..model_converter import __Q4NX_Converter
from ..constants import ModelArch

TEXT_PREFIX = "model.language_model."
TOWERS = {
    "vision_weight.q4nx": ("model.vision_tower.", "model.multi_modal_projector."),
    "audio_weight.q4nx": ("model.audio_encoder.", "model.audio_projector."),
}
DROPPED = ("model.codebook_embedding.", "model.depth_decoder.")


class D1Omni(__Q4NX_Converter, model_arch=ModelArch.D1_OMNI):
    """Not driven by a GGUF: build with `D1Omni(hf_dir)` and call `convert(out_dir)`."""

    def __init__(self, hf_dir):
        self.hf_dir = Path(hf_dir)
        self.gguf_tensors = {}
        self.q4nx_tensors = {}

    def _create_name_maps(self):
        self.forward_name_map = {}
        self.backward_name_map = {}
        self.tensor_q4nx_type_map = {}

    @staticmethod
    def q4nx_name(hf_name):
        name = "model." + hf_name[len(TEXT_PREFIX):]
        return "model.token_embd.weight" if name == "model.embed_tokens.weight" else name

    def convert(self, q4nx_path, weights_type="language"):
        with safe_open(self.hf_dir / "model.safetensors", "pt") as src:
            names = sorted(src.keys())
            unknown = [n for n in names if not n.startswith((TEXT_PREFIX, *DROPPED, *sum(TOWERS.values(), ())))]
            assert not unknown, unknown
            files = {"model.q4nx": [n for n in names if n.startswith(TEXT_PREFIX)]}
            files.update({f: [n for n in names if n.startswith(p)] for f, p in TOWERS.items()})
            for filename, group in files.items():
                self.q4nx_tensors = {}
                for name in group:
                    w = src.get_tensor(name).to(torch.bfloat16)
                    if filename == "model.q4nx":
                        if name.endswith("conv.conv.weight"):
                            w = w.reshape(w.shape[0], -1)
                        name = self.q4nx_name(name)
                    self.q4nx_tensors[name] = w.contiguous()
                    print(f"[BF16] {filename} {name} {tuple(w.shape)}", flush=True)
                self.q4nx_metadata = {"arch": "d1_omni", "matmul_format": "bf16"}
                self._export_q4nx_tensors(str(q4nx_path), filename=filename)
