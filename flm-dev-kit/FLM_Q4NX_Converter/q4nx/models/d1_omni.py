# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""LiquidAI d1-Omni-2B and d1-2B (HF safetensors) -> model.q4nx, vision_weight.q4nx and audio_weight.q4nx.

The engine runs every backbone and vision tower linear as a bfp16 matmul (blocks of 8 weights sharing one exponent,
int8 mantissas). weights="bf16" keeps every weight in BF16 and the engine packs the linears into its bfp16 tiles at
load. weights="bfp16" does that packing here (pack_w16, bit-exact with the engine's d1_acc16::pack_w16): each linear
of model.q4nx and vision_weight.q4nx is stored as its tiles, a U8 tensor <name>.w16, and the engine loads those as
they are. Same numbers on the NPU, 9 bytes per 8 weights instead of 16. Norms, conv taps, gates, biases, the
embedding table and the audio tower stay BF16.

  * model.q4nx: the LFM3-1.7B backbone under the lfm3 q4nx names (model.token_embd.weight, model.layers.{i}.*,
    model.embedding_norm.weight); the short-convolution kernel [2048, 1, 7] is stored as [2048, 7]. The embedding is
    tied, so there is no lm_head.
  * vision_weight.q4nx: model.vision_tower.* and model.multi_modal_projector.*, HF names and layouts.
  * audio_weight.q4nx: model.audio_encoder.* and model.audio_projector.*, HF names and layouts.

A tower the checkpoint lacks gets no file (d1-2B has no audio). The speech-output heads (codebook_embedding,
depth_decoder) are not used by d1 and are dropped.
"""
from pathlib import Path

import numpy as np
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

# bfp16 packing (weights="bfp16"): packed tensor suffix -> the source weights whose rows it stacks, and the row order
# of the engine's load_weights / load_vision ("cat": the sources one after another, "glu": d1_acc16::glu_row)
W16_GROUPS = {
    "self_attn.qkv_proj.w16": (("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"), "cat"),
    "feed_forward.w13.w16": (("feed_forward.w1.weight", "feed_forward.w3.weight"), "glu"),
}
W16_SINGLE = ("conv.in_proj.weight", "conv.out_proj.weight", "self_attn.o_proj.weight", "self_attn.out_proj.weight",
              "feed_forward.w2.weight", "patchifier.weight", "linear_1.weight", "linear_2.weight")
W16_FILES = ("model.q4nx", "vision_weight.q4nx")
K_SLICE, TILE_BYTES, W16_HALF_BYTES = 256, 72, 4 * 16 * 4 * 72 + 128 * 2


def bfp16_blocks(w):
    """bf16 [rows][k] -> uint8 [rows][k / 8][9]: per 8 weights the largest biased exponent e, then the mantissas
    round(v x 2^(133 - e)) (to nearest even) saturated to int8; a block with e < 6 is all zero (d1_acc16::pack16)."""
    u = w.contiguous().view(torch.int16).numpy().view(np.uint16).astype(np.uint32) << 16
    rows, k = u.shape
    u = u.reshape(rows, k // 8, 8)
    e = ((u >> 23) & 0xFF).max(-1)
    live = e >= 6
    scale = (np.where(live, 260 - e, 127).astype(np.uint32) << 23).view(np.float32)
    q = np.clip(np.rint(u.view(np.float32) * scale[..., None]), -128, 127).astype(np.int8)
    out = np.empty((rows, k // 8, 9), np.uint8)
    out[..., 0] = np.where(live, e, 0)
    out[..., 1:] = np.where(live[..., None], q, 0).view(np.uint8)
    return out


def pack_w16(w):
    """bf16 weight [Dout][Din] (row n = output column n) -> the tiles of d1_acc16::pack_w16, uint8 [w16_bytes]: per
    128 output columns p and 256 k slice s, two k halves of [block 4][kt 16][j 4] tiles of 8 rows x 9 bytes (row
    128 p + 32 block + 8 j + r, k 256 s + 128 half + 8 kt ..), then 128 zero bf16 biases."""
    dout, din = w.shape
    assert din % K_SLICE == 0 and dout % 128 == 0, (dout, din)
    b = bfp16_blocks(w).reshape(dout // 128, 4, 4, 8, din // K_SLICE, 2, 16, 9)   # p, block, j, r, s, half, kt, byte
    b = b.transpose(0, 4, 5, 1, 6, 2, 3, 7).reshape(dout // 128, din // K_SLICE, 2, -1)
    out = np.zeros(b.shape[:3] + (W16_HALF_BYTES,), np.uint8)
    out[..., :b.shape[-1]] = b
    return torch.from_numpy(out.reshape(-1))


def glu_rows(w1, w3):
    """[2 I][Din] rows of d1_acc16::glu_row: 128-row group 8 s + c = up (w3) channels 512 s + 64 c .. then gate (w1)."""
    r = np.arange(2 * w1.shape[0])
    g, i = r // 128, r % 128
    ch = torch.from_numpy(512 * (g // 8) + 64 * (g % 8) + i % 64)
    gate = torch.from_numpy(i >= 64)[:, None]
    return torch.where(gate, w1[ch], w3[ch])


def pack_file(tensors):
    """{name: bf16} of model.q4nx or vision_weight.q4nx -> the same with every linear replaced by its .w16 tiles."""
    out = dict(tensors)
    for name in list(tensors):
        for suffix, (sources, order) in W16_GROUPS.items():
            if name.endswith(sources[0]):
                base = name[:-len(sources[0])]
                ws = [out.pop(base + s) for s in sources]
                rows = torch.cat(ws) if order == "cat" else glu_rows(*ws)
                out[base + suffix] = pack_w16(rows)
        if name.endswith(W16_SINGLE) and name in out:
            out[name[:-len("weight")] + "w16"] = pack_w16(out.pop(name))
    return out


class D1Omni(__Q4NX_Converter, model_arch=ModelArch.D1_OMNI):
    """Not driven by a GGUF: build with `D1Omni(hf_dir)` and call `convert(out_dir)`."""

    def __init__(self, hf_dir, weights="bf16"):
        assert weights in ("bf16", "bfp16"), weights
        self.hf_dir = Path(hf_dir)
        self.weights = weights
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
                if not group:   # a tower this checkpoint does not have
                    continue
                self.q4nx_tensors = {}
                for name in group:
                    w = src.get_tensor(name).to(torch.bfloat16)
                    if filename == "model.q4nx":
                        if name.endswith("conv.conv.weight"):
                            w = w.reshape(w.shape[0], -1)
                        name = self.q4nx_name(name)
                    self.q4nx_tensors[name] = w.contiguous()
                    print(f"[BF16] {filename} {name} {tuple(w.shape)}", flush=True)
                fmt = "bfp16" if self.weights == "bfp16" and filename in W16_FILES else "bf16"
                if fmt == "bfp16":
                    self.q4nx_tensors = pack_file(self.q4nx_tensors)
                    print(f"[BFP16] {filename}: {sum(n.endswith('.w16') for n in self.q4nx_tensors)} packed linears", flush=True)
                self.q4nx_metadata = {"arch": "d1_omni", "matmul_format": fmt}
                self._export_q4nx_tensors(str(q4nx_path), filename=filename)
