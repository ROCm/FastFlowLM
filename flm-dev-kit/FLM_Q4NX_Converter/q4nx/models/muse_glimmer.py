# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..constants import ModelArch
from ..gguf_tensor import GGUFTensor
from .hy_mem import HyMemory30BA3B

from gguf import GGUFReader, GGMLQuantizationType, dequantize
import torch


def _rope_rows_to_hf(n_rows: int, n_heads: int) -> torch.Tensor:
    """Row index that takes llama.cpp's interleaved (NORM rope) q/k order back to HF's rotate_half order.

    conversion/muse_glimmer.py writes gguf = hf.view(n_heads, 2, hd/2, ...).transpose(1, 2), so HF row
    (h, j, i) sits at GGUF row (h, i, j); hf = gguf[idx] inverts it.
    """
    hd = n_rows // n_heads
    return torch.arange(n_rows).view(n_heads, hd // 2, 2).transpose(1, 2).reshape(-1)


class MuseGlimmer(HyMemory30BA3B, model_arch=ModelArch.MUSE_GLIMMER):
    """Converter for the `muse-glimmer` GGUF architecture (Meta Muse Glimmer 1.5, dense 30B VLM).

    The upstream release is quantization-aware trained and ships every matmul as Q4_K, token_embd
    and output included, so nothing is re-quantized here: the Q4_K codes pass through and only the
    per-super-block metadata is re-fit by _pack (as for Hy-Memory and Flint).

    What llama.cpp's conversion changed, and is undone here so the q4nx tensors match the HF
    checkpoint the engine is written against:

    * q_proj / k_proj rows are permuted to the interleaved rope order (32 q / 2 kv heads of 128 in
      the text model, 16 heads of 96 in the vision tower, weights and biases).  The permute moves
      whole rows, so on Q4_K it is applied to the unpacked (t, u, q) rows before packing: lossless.
    * The four layer norms are stored as plain multipliers 1 + w (the final norm has no offset).
      Kept that way, in F32 -- 1 + w is not representable in bf16.
    * q_norm / k_norm do not exist in HF: llama.cpp synthesizes them to carry qk_scale_factor
      (q_norm = 3.873, k_norm = 1) after a weightless RMS norm.  Kept F32 for the engine.
    * The vision patch embedding [1536, 2*3*14*14] is split into two temporal slabs
      (v.patch_embd.weight and .1, conv kernels [1536, 3, 14, 14]); they are merged back into the
      HF [1536, 1176] linear weight in (pt, c, py, px) order.

    Storage per tensor kind:

        token_embd (Q4_K)              -> BF16 (dequantized; the host gathers rows)
        q/k/v/gate/o, mlp (Q4_K)       -> q4k blocks via _pack_q4k
        lm_head (Q4_K) [202048, 6656]  -> q4k blocks (the lm_head_q4k kernel's format)
        norms, q_norm / k_norm         -> F32
        vision tower and adapter       -> BF16, HF layout (vision_weight.q4nx)
    """

    def __init__(self, gguf_reader: GGUFReader):
        print("[INFO] Using MuseGlimmer converter")
        self.gguf_reader = gguf_reader
        self.gguf_tensors = []
        self.initialize()

    def _field(self, suffix: str):
        for field in self.gguf_reader.fields.values():
            if field.name.endswith(suffix):
                return field.contents()
        raise ValueError(f"GGUF has no *{suffix} field")

    def _pack_q4k_rope(self, gguf_tensor: GGUFTensor, n_heads: int) -> torch.Tensor:
        self._require_type(gguf_tensor, GGMLQuantizationType.Q4_K)
        t, u, q = gguf_tensor.unpack(GGMLQuantizationType.Q4_K)
        idx = _rope_rows_to_hf(q.shape[0], n_heads)
        return self._pack(t[idx].contiguous(), u[idx].contiguous(), q[idx].contiguous(),
                          tensor_type=GGMLQuantizationType.Q4_K)

    def _convert_language(self, q4nx_path: str):
        if not self._has_lm_head():
            raise ValueError("muse-glimmer GGUF has no output.weight; Muse Glimmer does not tie embeddings")
        n_head = self._field(".attention.head_count")
        n_head_kv = self._field(".attention.head_count_kv")

        self.q4nx_tensors = {}
        skipped = []
        for gguf_tensor in self.gguf_tensors.values():
            if gguf_tensor.name not in self.forward_name_map:
                skipped.append(gguf_tensor.name)
                continue

            q4nx_name = self.forward_name_map[gguf_tensor.name]
            target = self.tensor_q4nx_type_map[gguf_tensor.name]
            print(f"Processing tensor: {gguf_tensor.name} with type "
                  f"{gguf_tensor.tensor_type.name} -> {q4nx_name} with dtype {target.name}")

            if gguf_tensor.name.endswith("attn_q.weight"):
                packed = self._pack_q4k_rope(gguf_tensor, n_head)
            elif gguf_tensor.name.endswith("attn_k.weight"):
                packed = self._pack_q4k_rope(gguf_tensor, n_head_kv)
            elif target == GGMLQuantizationType.Q4_K:
                packed = self._pack_q4k_tensor(gguf_tensor)
            elif target == GGMLQuantizationType.F32:
                packed = torch.from_numpy(self._dequant_2d(gguf_tensor)).to(torch.float32).contiguous()
            else:
                packed = self._to_bf16(gguf_tensor)

            self.q4nx_tensors[q4nx_name] = packed

        # Every GGUF tensor is used by the forward pass: an unmapped one is a config bug.
        if skipped:
            raise RuntimeError(f"{len(skipped)} GGUF tensors have no mapping, e.g. {skipped[:5]}")

        self._export_q4nx_tensors(q4nx_path)
        self._extract_tokenizer_json(q4nx_path)

    def _convert_vision(self, q4nx_path: str):
        """Vision tower + adapter (llama.cpp mmproj GGUF) -> vision_weight.q4nx, BF16 in the HF layout.

        Use the BF16 mmproj (convert_hf_to_gguf.py --mmproj --outtype bf16): it is bit-exact to the
        checkpoint.  The upstream INT4 mmproj would be dequantized here as well, but then carries
        its Q4_1 / Q8_0 rounding into the bf16 file.
        """
        n_head = self._field("clip.vision.attention.head_count")
        t = {}
        for gguf_tensor in self.gguf_tensors.values():
            name = self.forward_name_map.get(gguf_tensor.name)
            if name is None:
                raise RuntimeError(f"vision GGUF tensor {gguf_tensor.name} has no mapping")
            w = torch.from_numpy(dequantize(gguf_tensor.data, gguf_tensor.tensor_type))
            if gguf_tensor.name.endswith(("attn_q.weight", "attn_q.bias", "attn_k.weight", "attn_k.bias")):
                w = w[_rope_rows_to_hf(w.shape[0], n_head)]
            t[name] = w.to(torch.bfloat16).contiguous()

        pe = "model.vision_tower.patch_embedder.patch_embedding.weight"
        s0, s1 = t.pop(pe + ".0"), t.pop(pe + ".1")
        assert s0.shape == s1.shape and s0.ndim == 4, (s0.shape, s1.shape)
        t[pe] = torch.stack([s0, s1], dim=1).reshape(s0.shape[0], -1).contiguous()

        n_layers = sum(1 for n in t if n.endswith(".attn.q_proj.weight"))
        print(f"[INFO] vision: {n_layers} layers, {len(t)} tensors")
        self.q4nx_tensors = t
        self._export_q4nx_tensors(q4nx_path, filename="vision_weight.q4nx")

    def convert(self, q4nx_path: str, weights_type: str = 'language'):
        if weights_type == 'vision':
            return self._convert_vision(q4nx_path)
        if weights_type != 'language':
            raise ValueError(f"Unsupported weights_type: {weights_type} for muse-glimmer")
        self._convert_language(q4nx_path)
