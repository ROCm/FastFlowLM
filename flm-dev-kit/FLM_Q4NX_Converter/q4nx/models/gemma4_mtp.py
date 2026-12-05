# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

"""Gemma4 E2B/E4B MTP Assistant (HF BF16 safetensors) -> mtp_weight.q4nx.

The assistant is a 4-layer Gemma4-style shared-KV draft model (hidden 256, 3 sliding-attention layers +
1 full-attention layer) with a centroid-masked vocabulary head (`masked_embedding`) and pre/post
projections to the Gemma4 backbone (hidden 1536 for E2B, 2560 for E4B). All tensors keep their HF names:

  * Linear matrices (`n32_k256_kmajor`): BF16 [N, K] repacked as [N/32, K/256, 256, 32] (32-row,
    256-col K-major tiles consumed by the MTP NPU projection kernel and host dense path).
  * Tied embedding / LM head (`model.embed_tokens.weight`): BF16 [262144, 256] kept row-major for
    sparse lookup and cluster-block prepacking at load.
  * Token ordering (`masked_embedding.token_ordering`): I64 [262144] kept unchanged.
  * Norm scales and layer scalars: 1D BF16 vectors kept unchanged.
"""
import json
import os

import torch
from safetensors import safe_open

from ..constants import ModelArch
from ..model_converter import __Q4NX_Converter

ROW_BLOCK = 32
COL_BLOCK = 256


def pack_n32_k256_kmajor(w):
    """[N, K] bf16 -> bf16 [N/32, K/256, 256, 32] (32-row, 256-col K-major tiles)."""
    n, k = w.shape
    assert n % ROW_BLOCK == 0 and k % COL_BLOCK == 0, (n, k)
    return (
        w.to(torch.bfloat16)
        .reshape(n // ROW_BLOCK, ROW_BLOCK, k // COL_BLOCK, COL_BLOCK)
        .permute(0, 2, 3, 1)
        .contiguous()
    )


def unpack_n32_k256_kmajor(packed):
    """bf16 [N/32, K/256, 256, 32] -> bf16 [N, K] (inverse of pack_n32_k256_kmajor)."""
    nb, kb, k_blk, n_blk = packed.shape
    assert k_blk == COL_BLOCK and n_blk == ROW_BLOCK, packed.shape
    return packed.permute(0, 3, 1, 2).reshape(nb * n_blk, kb * k_blk).contiguous()


class Gemma4MTP(__Q4NX_Converter, model_arch=ModelArch.GEMMA4_MTP):
    """Not driven by a GGUF: build with `Gemma4MTP(hf_dir)` and call `convert(out_dir)`."""

    def __init__(self, hf_dir):
        self.hf_dir = hf_dir
        self.gguf_tensors = {}
        self.q4nx_tensors = {}
        cfg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs")
        self._load_config(cfg_dir)

    def _create_name_maps(self):
        self.forward_name_map = {}
        self.backward_name_map = {}
        self.tensor_q4nx_type_map = {}

    @staticmethod
    def is_matmul(hf_name):
        return hf_name in (
            "masked_embedding.centroids.weight",
            "pre_projection.weight",
            "post_projection.weight",
        ) or hf_name.endswith(
            ("q_proj.weight", "o_proj.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight")
        )

    def _draft_stop_token_ids(self):
        gen_path = os.path.join(self.hf_dir, "generation_config.json")
        eos = None
        if os.path.isfile(gen_path):
            with open(gen_path) as fh:
                eos = json.load(fh).get("eos_token_id")
        if eos is None:
            with open(os.path.join(self.hf_dir, "config.json")) as fh:
                eos = json.load(fh)["text_config"]["eos_token_id"]
        return eos if isinstance(eos, list) else [eos]

    def convert(self, q4nx_path, weights_type="language", only=None):
        with safe_open(os.path.join(self.hf_dir, "model.safetensors"), "pt") as f:
            for name in sorted(f.keys()):
                if only and not only(name):
                    continue
                w = f.get_tensor(name)
                if self.is_matmul(name):
                    packed = pack_n32_k256_kmajor(w)
                    print(f"[n32_k256] {name} {tuple(w.shape)} -> {tuple(packed.shape)}", flush=True)
                    self.q4nx_tensors[name] = packed
                elif w.dtype == torch.int64:
                    print(f"[I64]      {name} {tuple(w.shape)}", flush=True)
                    self.q4nx_tensors[name] = w.contiguous()
                else:
                    print(f"[BF16]     {name} {tuple(w.shape)}", flush=True)
                    self.q4nx_tensors[name] = w.to(torch.bfloat16).contiguous()
        self.q4nx_metadata = {
            "format": "gemma4-mtp-bf16-v1",
            "n32_k256_kmajor": "bf16 [N/32, K/256, 256, 32]: 32-row x 256-col K-major tiles",
            "draft_stop_token_ids": json.dumps(self._draft_stop_token_ids()),
        }
        self._export_q4nx_tensors(q4nx_path, filename="mtp_weight.q4nx")
