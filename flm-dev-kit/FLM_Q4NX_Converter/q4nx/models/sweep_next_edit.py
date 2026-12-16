# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..model_converter import __Q4NX_Converter
from ..constants import ModelArch
from gguf import GGUFReader, dequantize
import torch


class SweepNextEdit(__Q4NX_Converter, model_arch=ModelArch.SWEEP_NEXT_EDIT):
    """Sweep Next-Edit 1.5B / 0.5B: Qwen2 decoders shipped as Q8_0 GGUFs, for the generic decode layer.

    Weights keep their Q8_0 values. Two layout changes for the kernel:
      - KV heads 2 -> 4: the kernel splits attention over 4 cores by KV head. Each K/V head (and bias) is repeated
        once, in the order [kv0, kv0, kv1, kv1], so Q head i still reads the same K/V as before.
      - FFN padded with zero rows (up, gate) and zero columns (down) to a multiple of 512.
    """

    KV_REPEAT = 2
    FFN_MULTIPLE = 512

    def __init__(self, gguf_reader: GGUFReader):
        print("[INFO] Using SweepNextEdit converter")
        self.gguf_reader = gguf_reader
        self.gguf_tensors = []
        self.initialize()
        self.head_dim = self._metadata("qwen2.embedding_length") // self._metadata("qwen2.attention.head_count")
        self.kv_heads = self._metadata("qwen2.attention.head_count_kv")

    def _metadata(self, key):
        return int(self.gguf_reader.fields[key].contents())

    def convert(self, q4nx_path: str, weights_type: str = "language"):
        if weights_type != "language":
            raise ValueError("Sweep Next-Edit has only language weights")
        self.q4nx_tensors = {}
        self._convert_language()
        self._export_q4nx_tensors(q4nx_path)

    def _convert_language(self):
        if not self._has_lm_head():
            self._add_tied_lm_head()

        for t in self.gguf_tensors.values():
            name = t.name
            if name == "token_embd.weight":
                w = torch.from_numpy(dequantize(t.data, t.tensor_type)).contiguous().to(torch.bfloat16)
                self.q4nx_tensors[self.forward_name_map[name]] = w
                continue
            if name not in self.forward_name_map:
                print(f"[WARN] No name mapping for {name}, skipping")
                continue

            target = t.get_used_quantization_type(self.tensor_q4nx_type_map[name])
            parts = list(t.unpack(self.tensor_q4nx_type_map[name]))
            if name.endswith(("attn_k.weight", "attn_v.weight", "attn_k.bias", "attn_v.bias")):
                parts = [self._repeat_kv_heads(p) for p in parts]
            elif name.endswith(("ffn_up.weight", "ffn_gate.weight")):
                parts = [self._pad_rows(p) for p in parts]
            elif name.endswith("ffn_down.weight"):
                parts = self._pad_down_columns(parts)
            elif name == "output.weight":
                parts = [self._pad_rows(p, self.row_block_size) for p in parts]
            self.q4nx_tensors[self.forward_name_map[name]] = self._pack(*parts, tensor_type=target)

    def _add_tied_lm_head(self):
        embd = self.gguf_tensors["token_embd.weight"]
        target = embd.get_used_quantization_type(self.default_tensor_type)
        print("[INFO] Tied embedding: lm_head.weight from token_embd.weight in", target.name)
        self.q4nx_tensors["lm_head.weight"] = self._pack(*embd.unpack(self.default_tensor_type), tensor_type=target)

    def _repeat_kv_heads(self, part: torch.Tensor) -> torch.Tensor:
        """Rows (or bias entries) come in kv_heads groups of head_dim; repeat each group KV_REPEAT times."""
        rest = part.shape[1:]
        heads = part.reshape(self.kv_heads, self.head_dim, *rest)
        return heads.repeat_interleave(self.KV_REPEAT, dim=0).reshape(-1, *rest).contiguous()

    def _padded(self, size: int, multiple: int = FFN_MULTIPLE) -> int:
        return (size + multiple - 1) // multiple * multiple

    def _pad_rows(self, part: torch.Tensor, multiple: int = FFN_MULTIPLE) -> torch.Tensor:
        """Zero rows up to a multiple: the FFN (512), or the lm_head to whole 32-row blocks (vocab 43839 -> 43840)."""
        rows = part.shape[0]
        padded = torch.zeros((self._padded(rows, multiple), *part.shape[1:]), dtype=part.dtype)
        padded[:rows] = part
        return padded

    def _pad_down_columns(self, parts):
        """Q8_0 down_proj: scales [rows, cols / 32] and int8 data [rows, cols]; pad the input (column) side."""
        scales, mins, data = parts
        cols = data.shape[1]
        cols_padded = self._padded(cols)
        group = cols // scales.shape[1]

        def pad(t, new_cols):
            out = torch.zeros((t.shape[0], new_cols), dtype=t.dtype)
            out[:, :t.shape[1]] = t
            return out

        return [pad(scales, cols_padded // group), pad(mins, cols_padded // group), pad(data, cols_padded)]
