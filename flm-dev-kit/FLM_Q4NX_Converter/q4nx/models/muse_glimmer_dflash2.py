# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Muse-Glimmer-1.5-30B DFlash-2 draft -> dflash_weight.q4nx, for the muse-glimmer1.5-dflash2:30b tag.

The draft (meta-models/Muse-Glimmer-1.5-30B-assistant) is a 5-layer Qwen3-style block-diffusion model (hidden 6656,
32 / 8 heads of 128, sliding window 2048, block 16) with two-tap dynamic convolutions and a low-rank candidate
selector, the same layout as the Qwen3.8 / Qwen3.5 / Inkling-2 drafts. It shares the target's token embedding and
lm_head, so the package carries neither.

Two sources, same output layout (big matrices in the FLM q4_k block of the base model, the rest BF16, names with a
"model." prefix):
  * the upstream QAT INT4 GGUF (dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf, --gguf): its Q4_K blocks are repacked
    as they are (no second quantization), every other tensor is taken from the GGUF too. The QAT draft is a further
    trained model, not a quantization of the BF16 release: all of its tensors differ from the BF16 ones (matrices cos
    0.75-0.96, conv kernel_projection 0.83-0.95, selector codebooks 0.955-0.99), so nothing is mixed in from the
    safetensors;
  * the BF16 release (model.safetensors): matrices quantized to Q4_K with llama.cpp's quantizer, as Qwen38DFlash2.
"""
import os

import numpy as np
import torch
from gguf import GGUFReader, dequantize

from ..constants import ModelArch
from ..gguf_tensor import GGUFTensor
from .qwen38_dflash2 import Qwen38DFlash2

# GGUF tensor name -> HF name. Per layer: blk.N.<key>[.weight] -> layers.N.<value>.
_GGUF_LAYER = {
    "attn_q": "self_attn.q_proj.weight", "attn_k": "self_attn.k_proj.weight", "attn_v": "self_attn.v_proj.weight",
    "attn_output": "self_attn.o_proj.weight", "ffn_gate": "mlp.gate_proj.weight", "ffn_up": "mlp.up_proj.weight",
    "ffn_down": "mlp.down_proj.weight", "attn_norm": "input_layernorm.weight",
    "ffn_norm": "post_attention_layernorm.weight", "attn_q_norm": "self_attn.q_norm.weight",
    "attn_k_norm": "self_attn.k_norm.weight", "attn_conv_base": "attention_conv.base_kernel",
    "attn_conv_proj": "attention_conv.kernel_projection.weight", "ffn_conv_base": "mlp_conv.base_kernel",
    "ffn_conv_proj": "mlp_conv.kernel_projection.weight",
}
_GGUF_TOP = {
    "fc.weight": "fc.weight", "enc.output_norm.weight": "hidden_norm.weight", "output_norm.weight": "norm.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
    "selector_successor.weight": "candidate_selector.successor_codebook",
}


def gguf_to_hf_name(gname):
    if gname in _GGUF_TOP:
        return _GGUF_TOP[gname]
    _, layer, kind = gname.split(".", 2)
    return f"layers.{layer}.{_GGUF_LAYER[kind.removesuffix('.weight')]}"


class MuseGlimmerDFlash2(Qwen38DFlash2, model_arch=ModelArch.MUSE_GLIMMER_DFLASH2):
    """Build with `MuseGlimmerDFlash2(hf_dir, gguf_path=...)` (QAT source) or `MuseGlimmerDFlash2(hf_dir)` (BF16
    source, needs libggml-base.so) and call `convert(out_dir)`."""

    def __init__(self, hf_dir, ggml_lib=None, gguf_path=None):
        self.gguf_path = gguf_path
        if gguf_path:                      # nothing is quantized here, so no ggml library is needed
            self.hf_dir = hf_dir
            self.gguf_tensors = {}
            self.q4nx_tensors = {}
            self._load_config()
        else:
            super().__init__(hf_dir, ggml_lib)

    def convert(self, q4nx_path, weights_type="language", only=None):
        if not self.gguf_path:
            return super().convert(q4nx_path, weights_type, only)
        for t in GGUFReader(self.gguf_path).tensors:
            name = gguf_to_hf_name(t.name)
            if only and not only(name):
                continue
            qname = self.q4nx_name(name)
            shape = tuple(int(x) for x in reversed(t.shape))        # GGUF lists ne0 (the row length) first
            if t.tensor_type.name == "Q4_K":
                assert self.is_matmul(name), name
                print(f"[Q4_K repack] {name} {shape}", flush=True)
                tq, uq, q = GGUFTensor.unpack_q4_k(np.ascontiguousarray(t.data), shape[-1])
                self.q4nx_tensors[qname] = self._pack_q4k(tq, uq, q)
            else:
                assert not self.is_matmul(name), (name, t.tensor_type.name)
                print(f"[BF16 from {t.tensor_type.name}] {name} {shape}", flush=True)
                w = np.ascontiguousarray(dequantize(t.data, t.tensor_type)).reshape(shape)
                self.q4nx_tensors[qname] = torch.from_numpy(w).float().to(torch.bfloat16).contiguous()
        self._export_q4nx_tensors(q4nx_path, filename="dflash_weight.q4nx")
