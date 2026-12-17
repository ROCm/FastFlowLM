# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""google/embeddinggemma-2 text backbone (HF safetensors) -> model.q4nx, matrices in bfp16 (default) or Q4_K.

The backbone is a 24-layer bidirectional Gemma (hidden 512, MLP 2048) with per-layer embeddings: sliding layers have
4 query / 2 KV heads of 256, the global layers 5/11/17/23 4 query heads and one KV head of 512. Only the language_model.*
tensors are written here; the vision and audio towers are the Gemma 4 ones and go through convert.py -t vision / -t audio
(see convert_embedding_gemma2.py).

Storage, tensor names "model." + the HF name without "language_model.":
  * matrices (q/k/v/o, gate/up/down, the PLE gate and projection, ple.per_layer_model_projection [12288, 512] and
    embedding_projection [768, 512]): bfp16 uint8 [N, K/8, 9] (inkling2_dflash2.bfp16_pack), or with matmul_format="q4k"
    the FLM q4_k block int8 [N/32, K/256, 4736] from ggml's Q4_K quantizer, weighted by an importance matrix if given;
    embedding_projection stays bfp16 in both (the engine applies it once, to the pooled vector, on the host)
  * embed_tokens [262144, 512]: BF16 (a few rows are gathered per request; the engine maps it read-only)
  * norms and layer_scalar: BF16 as in the checkpoint
"""
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from ..constants import ModelArch
from ..gguf_tensor import GGUFTensor
from .inkling2_dflash2 import Inkling2DFlash2, bfp16_pack
from .qwen38_dflash2 import GGML_TYPE_Q4_K, Q4_K_BLOCK, Q4_K_BYTES

PREFIX = "language_model."
MATMULS = ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "gate_proj.weight", "up_proj.weight",
           "down_proj.weight", "per_layer_input_gate.weight", "per_layer_projection.weight",
           "per_layer_model_projection.weight", "embedding_projection.weight")
HOST_MATMULS = ("embedding_projection.weight",)


class EmbeddingGemma2(Inkling2DFlash2, model_arch=ModelArch.EMBEDDING_GEMMA2):
    """Not driven by a GGUF: `EmbeddingGemma2(hf_dir, matmul_format=..., imatrix=...)`, then `convert(out_dir)`.

    imatrix: a safetensors file with "<HF module>.in_sum2" [K] and "<HF module>.counts" [1] per matrix, the module
    being the HF weight name without ".weight" (llama.cpp's importance: the sum of squared inputs per column and the
    number of rows seen); Q4_K is then quantized with in_sum2 / counts as llama-quantize --imatrix does.
    Without it the quantization is unweighted.
    """

    def __init__(self, hf_dir, ggml_lib=None, matmul_format="bfp16", imatrix=None):
        super().__init__(hf_dir, ggml_lib=ggml_lib, matmul_format=matmul_format)
        self.imatrix = None
        if imatrix:
            with safe_open(imatrix, "pt") as f:
                self.imatrix = {k: f.get_tensor(k) for k in f.keys()}

    def _load_config(self, config_file_path=Path(__file__).resolve().parents[2] / "configs"):
        super()._load_config(config_file_path)

    @staticmethod
    def q4nx_name(hf_name):
        return "model." + hf_name[len(PREFIX):]

    @staticmethod
    def is_matmul(hf_name):
        return hf_name.endswith(MATMULS)

    def importance(self, hf_name, k):
        if self.imatrix is None:
            return None
        base = hf_name[:-len(".weight")] if hf_name.endswith(".weight") else hf_name
        try:
            s, c = self.imatrix[base + ".in_sum2"], self.imatrix[base + ".counts"]
        except KeyError:
            raise ValueError(f"the importance matrix has no entry for {hf_name}") from None
        if s.shape != (k,) or float(c) <= 0:
            raise ValueError(f"{hf_name}: importance {tuple(s.shape)} / count {float(c)} does not fit {k} columns")
        return np.ascontiguousarray((s / c).to(torch.float32).numpy())

    def pack_q4k_weighted(self, name, w):
        n, k = w.shape
        assert k % Q4_K_BLOCK == 0 and n % self.row_block_size == 0, (n, k)
        src = np.ascontiguousarray(w.to(torch.float32).numpy())
        raw = np.empty(n * k // Q4_K_BLOCK * Q4_K_BYTES, dtype=np.uint8)
        imp = self.importance(name, k)
        got = self.ggml.ggml_quantize_chunk(GGML_TYPE_Q4_K, src.ctypes.data, raw.ctypes.data, 0, n, k,
                                            None if imp is None else imp.ctypes.data)
        assert got == raw.size, (got, raw.size)
        t, u, q = GGUFTensor.unpack_q4_k(raw, k)
        return self._pack_q4k(t, u, q)

    def convert(self, q4nx_path, weights_type="language", only=None):
        self.q4nx_tensors.clear()
        with safe_open(os.path.join(self.hf_dir, "model.safetensors"), "pt") as f:
            for name in sorted(f.keys()):
                if not name.startswith(PREFIX) or (only and not only(name)):
                    continue
                w = f.get_tensor(name)
                if self.is_matmul(name) and self.matmul_format == "q4k" and not name.endswith(HOST_MATMULS):
                    kind, packed = "Q4_K", self.pack_q4k_weighted(name, w)
                elif self.is_matmul(name):
                    kind, packed = "bfp16", bfp16_pack(w)
                else:
                    kind, packed = "BF16", w.to(torch.bfloat16).contiguous()
                print(f"[{kind}] {name} {tuple(w.shape)}", flush=True)
                self.q4nx_tensors[self.q4nx_name(name)] = packed
        self.q4nx_metadata = {"arch": "embedding_gemma2", "matmul_format": self.matmul_format,
                              "imatrix": "yes" if self.imatrix is not None else "no"}
        self._export_q4nx_tensors(q4nx_path, filename="model.q4nx")
