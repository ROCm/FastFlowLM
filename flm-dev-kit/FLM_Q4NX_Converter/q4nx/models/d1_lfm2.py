# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""LiquidAI d1-3B (LFM2-VL-3B backbone) -> model.q4nx and vision_weight.q4nx.

The text backbone's linears come from LiquidAI's d1-3B GGUFs and keep the Q4_K_M mix:

  * a linear that is Q4_K in the Q4_K_M GGUF is stored as the FLM q4_k block (`<name>.q4k`, int8
    [N/32, K/256, 4736], the GGUF's own Q4_K values re-fit by _pack_q4k), which the engine streams through its Q4_K
    matmul;
  * a linear that is Q6_K there (ffn_down of 14 layers, attn_v of 4 attention layers) is taken from the Q8_0 GGUF and
    stored as the engine's bfp16 tiles (`<name>.w16`, d1_omni.pack_w16 of bf16(dequantized Q8_0)). In an attention
    layer with such a v_proj, q, k and v are stored that way together as `self_attn.qkv_proj.w16` (the rows of q, k
    and v one after another), so the layer's QKV stays one matmul.

The embedding (tied: also the readout) is bf16 of the Q8_0 GGUF's token_embd. Norms and conv taps are the HF
checkpoint's bf16; the conv kernel [2048, 1, 3] is stored as [2048, 3]. Names: model.token_embd.weight,
model.embedding_norm.weight, model.layers.{i}.* (HF names below model.language_model).

vision_weight.q4nx: model.vision_tower.* and model.multi_modal_projector.*, HF names and layouts, bf16 (the engine
packs the linears into its bfp16 tiles at load).
"""
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader, GGMLQuantizationType, dequantize
from safetensors import safe_open

from ..model_converter import __Q4NX_Converter
from ..constants import ModelArch
from ..gguf_tensor import GGUFTensor
from .d1_omni import pack_w16

TEXT_PREFIX = "model.language_model."
VISION_PREFIXES = ("model.vision_tower.", "model.multi_modal_projector.")
# HF linear (below a layer) -> GGUF blk suffix
GGUF_NAME = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
             "self_attn.out_proj": "attn_output", "conv.in_proj": "shortconv.in_proj",
             "conv.out_proj": "shortconv.out_proj", "feed_forward.w1": "ffn_gate", "feed_forward.w3": "ffn_up",
             "feed_forward.w2": "ffn_down"}
QKV = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")


class D1LFM2(__Q4NX_Converter, model_arch=ModelArch.D1_LFM2):
    """Not driven by the base class's GGUF flow: build with `D1LFM2(hf_dir, q4k_gguf, q8_gguf)` and call
    `convert(out_dir)`."""

    def __init__(self, hf_dir, q4k_gguf, q8_gguf):
        self.hf_dir = Path(hf_dir)
        self.gk = {t.name: t for t in GGUFReader(str(q4k_gguf)).tensors}
        self.g8 = {t.name: t for t in GGUFReader(str(q8_gguf)).tensors}
        self.gguf_tensors = {}
        self.q4nx_tensors = {}
        self._load_config()

    def _create_name_maps(self):
        self.forward_name_map = {}
        self.backward_name_map = {}
        self.tensor_q4nx_type_map = {}

    def q4k(self, key, shape):
        t = self.gk[key]
        assert t.tensor_type == GGMLQuantizationType.Q4_K, (key, t.tensor_type)
        rows, cols = shape
        tt, u, q = GGUFTensor.unpack_q4_k(np.asarray(t.data).view(np.uint8).reshape(rows, -1), cols)
        return self._pack_q4k(tt, u, q)

    def q8_bf16(self, key, shape):
        t = self.g8[key]
        assert t.tensor_type == GGMLQuantizationType.Q8_0, (key, t.tensor_type)
        w = dequantize(t.data, t.tensor_type).reshape(shape)
        return torch.from_numpy(np.ascontiguousarray(w)).to(torch.bfloat16)

    def is_q4k(self, li, hf):
        return self.gk[f"blk.{li}.{GGUF_NAME[hf]}.weight"].tensor_type == GGMLQuantizationType.Q4_K

    def convert(self, q4nx_path, weights_type="language"):
        q4nx_path = Path(q4nx_path)
        with safe_open(self.hf_dir / "model.safetensors", "pt") as src:
            names = sorted(src.keys())
            unknown = [n for n in names if not n.startswith((TEXT_PREFIX, *VISION_PREFIXES))]
            assert not unknown, unknown
            shapes = {n: tuple(src.get_slice(n).get_shape()) for n in names}

            self.q4nx_tensors = {}
            counts = {"q4k": 0, "w16": 0, "bf16": 0}
            for name in names:
                if not name.startswith(TEXT_PREFIX):
                    continue
                rel = name[len(TEXT_PREFIX):]
                if rel == "embed_tokens.weight":
                    self.q4nx_tensors["model.token_embd.weight"] = self.q8_bf16("token_embd.weight", shapes[name])
                    counts["bf16"] += 1
                    continue
                parts = rel.split(".")
                if parts[0] == "layers" and rel.endswith(".weight") and ".".join(parts[2:-1]) in GGUF_NAME:
                    li, hf = int(parts[1]), ".".join(parts[2:-1])
                    base = f"model.layers.{li}."
                    key = f"blk.{li}.{GGUF_NAME[hf]}.weight"
                    if hf in QKV and not all(self.is_q4k(li, h) for h in QKV):
                        if hf == QKV[0]:   # the whole QKV from the Q8_0 GGUF, as one bfp16 matmul
                            rows = torch.cat([self.q8_bf16(f"blk.{li}.{GGUF_NAME[h]}.weight",
                                                           shapes[f"{TEXT_PREFIX}layers.{li}.{h}.weight"]) for h in QKV])
                            self.q4nx_tensors[base + "self_attn.qkv_proj.w16"] = pack_w16(rows)
                            counts["w16"] += 1
                            print(f"[W16 Q8_0] {base}self_attn.qkv_proj {tuple(rows.shape)}", flush=True)
                        continue
                    if self.is_q4k(li, hf):
                        self.q4nx_tensors[base + hf + ".q4k"] = self.q4k(key, shapes[name])
                        counts["q4k"] += 1
                        print(f"[Q4_K] {base}{hf} {shapes[name]}", flush=True)
                    else:
                        self.q4nx_tensors[base + hf + ".w16"] = pack_w16(self.q8_bf16(key, shapes[name]))
                        counts["w16"] += 1
                        print(f"[W16 Q8_0] {base}{hf} {shapes[name]}", flush=True)
                    continue
                w = src.get_tensor(name).to(torch.bfloat16)
                if rel.endswith("conv.conv.weight"):
                    w = w.reshape(w.shape[0], -1)
                self.q4nx_tensors["model." + rel] = w.contiguous()
                counts["bf16"] += 1
            print(f"[INFO] model.q4nx: {counts}", flush=True)
            self.q4nx_metadata = {
                "arch": "d1_lfm2", "matmul_format": "q4k+bfp16",
                "q4k": "int8 [N/32, K/256, 4736]: FLM q4_k blocks of the Q4_K_M GGUF's Q4_K tensors",
                "w16": "uint8 bfp16 tiles (d1_acc16::pack_w16) of bf16(Q8_0 GGUF) for the Q4_K_M GGUF's Q6_K tensors"}
            self._export_q4nx_tensors(str(q4nx_path), filename="model.q4nx")

            self.q4nx_tensors = {}
            for name in names:
                if name.startswith(VISION_PREFIXES):
                    self.q4nx_tensors[name] = src.get_tensor(name).to(torch.bfloat16).contiguous()
            print(f"[INFO] vision_weight.q4nx: {len(self.q4nx_tensors)} bf16 tensors", flush=True)
            self.q4nx_metadata = {"arch": "d1_lfm2", "matmul_format": "bf16"}
            self._export_q4nx_tensors(str(q4nx_path), filename="vision_weight.q4nx")
