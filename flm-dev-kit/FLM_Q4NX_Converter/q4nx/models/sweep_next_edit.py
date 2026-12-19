# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import math

from ..model_converter import __Q4NX_Converter
from ..constants import ModelArch
from gguf import GGUFReader, dequantize
import torch


class SweepNextEdit(__Q4NX_Converter, model_arch=ModelArch.SWEEP_NEXT_EDIT):
    """Sweep Next-Edit 1.5B / 0.5B: Qwen2 decoders shipped as Q8_0 GGUFs, for the generic decode layer.

    Weights keep their Q8_0 values. Layout changes for the kernel, all zero-padded so the math is unchanged:
      - KV heads 2 -> 4: the kernel splits attention over 4 cores by KV head. Each K/V head (and bias) is repeated
        once, in the order [kv0, kv0, kv1, kv1], so Q head i still reads the same K/V as before.
      - FFN padded with zero rows (up, gate) and zero columns (down) to a multiple of 512.
      - Hidden size padded to a multiple of 512 (0.5B: 896 -> 1024). Norm weights are scaled by
        sqrt(hidden / padded hidden), since the kernel averages the squares over the padded size.
      - Q heads padded per KV group with empty heads at the group's end, so the Q size is a multiple of 512 and
        each repeated KV head serves the same number of Q heads (0.5B: 14 -> 16, empty slots 7 and 15).
    The 1.5B (hidden 1536, 12 heads) needs no hidden or Q-head padding.
    """

    KV_REPEAT = 2
    FFN_MULTIPLE = 512
    HIDDEN_MULTIPLE = 512
    Q8_GROUP = 32
    HIDDEN_INPUT = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "ffn_up.weight", "ffn_gate.weight")

    def __init__(self, gguf_reader: GGUFReader):
        print("[INFO] Using SweepNextEdit converter")
        self.gguf_reader = gguf_reader
        self.gguf_tensors = []
        self.initialize()
        self.hidden = self._metadata("qwen2.embedding_length")
        self.q_heads = self._metadata("qwen2.attention.head_count")
        self.kv_heads = self._metadata("qwen2.attention.head_count_kv")
        self.head_dim = self.hidden // self.q_heads
        self.hidden_padded = self._padded(self.hidden, self.HIDDEN_MULTIPLE)
        self.q_group = self.q_heads // self.kv_heads
        self.q_group_padded = self._padded_q_group()
        self.norm_scale = math.sqrt(self.hidden / self.hidden_padded)
        print(f"[INFO] hidden {self.hidden} -> {self.hidden_padded}, Q heads {self.q_heads} -> "
              f"{self.kv_heads * self.q_group_padded}, KV heads {self.kv_heads} -> {self.kv_heads * self.KV_REPEAT}")

    def _metadata(self, key):
        return int(self.gguf_reader.fields[key].contents())

    def _padded_q_group(self) -> int:
        """Smallest Q heads per original KV head that splits evenly over the repeated KV heads and gives a Q size
        that is a multiple of HIDDEN_MULTIPLE."""
        group = self.q_group
        while (group % self.KV_REPEAT != 0
               or (self.kv_heads * group * self.head_dim) % self.HIDDEN_MULTIPLE != 0):
            group += 1
        return group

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
                self.q4nx_tensors[self.forward_name_map[name]] = self._pad_last(w, self.hidden_padded)
                continue
            if name not in self.forward_name_map:
                print(f"[WARN] No name mapping for {name}, skipping")
                continue

            target = t.get_used_quantization_type(self.tensor_q4nx_type_map[name])
            parts = list(t.unpack(self.tensor_q4nx_type_map[name]))
            if name.endswith(("attn_k.weight", "attn_v.weight", "attn_k.bias", "attn_v.bias")):
                parts = [self._repeat_kv_heads(p) for p in parts]
            elif name.endswith(("attn_q.weight", "attn_q.bias")):
                parts = [self._pad_q_heads(p) for p in parts]
            elif name.endswith("attn_output.weight"):
                parts = [self._pad_rows(p, self.hidden_padded) for p in self._pad_q_head_columns(parts)]
            elif name.endswith(("ffn_up.weight", "ffn_gate.weight")):
                parts = [self._pad_rows(p) for p in parts]
            elif name.endswith("ffn_down.weight"):
                parts = [self._pad_rows(p, self.hidden_padded) for p in self._pad_columns(parts, self.FFN_MULTIPLE)]
            elif name.endswith("norm.weight"):
                parts = [self._scaled_norm(p) for p in parts]
            elif name == "output.weight":
                parts = [self._pad_rows(p, self.row_block_size) for p in parts]
                parts = self._pad_columns(parts, self.hidden_padded)
            if name.endswith(self.HIDDEN_INPUT):
                parts = self._pad_columns(parts, self.hidden_padded)
            self.q4nx_tensors[self.forward_name_map[name]] = self._pack(*parts, tensor_type=target)

    def _add_tied_lm_head(self):
        embd = self.gguf_tensors["token_embd.weight"]
        target = embd.get_used_quantization_type(self.default_tensor_type)
        print("[INFO] Tied embedding: lm_head.weight from token_embd.weight in", target.name)
        parts = [self._pad_rows(p, self.row_block_size) for p in embd.unpack(self.default_tensor_type)]
        parts = self._pad_columns(parts, self.hidden_padded)
        self.q4nx_tensors["lm_head.weight"] = self._pack(*parts, tensor_type=target)

    def _repeat_kv_heads(self, part: torch.Tensor) -> torch.Tensor:
        """Rows (or bias entries) come in kv_heads groups of head_dim; repeat each group KV_REPEAT times."""
        rest = part.shape[1:]
        heads = part.reshape(self.kv_heads, self.head_dim, *rest)
        return heads.repeat_interleave(self.KV_REPEAT, dim=0).reshape(-1, *rest).contiguous()

    def _pad_q_heads(self, part: torch.Tensor) -> torch.Tensor:
        """Rows (or bias entries) of Q: add zero heads at the end of each KV group."""
        if self.q_group_padded == self.q_group:
            return part
        rest = part.shape[1:]
        groups = part.reshape(self.kv_heads, self.q_group, -1, *rest)
        padded = torch.zeros((self.kv_heads, self.q_group_padded, *groups.shape[2:]), dtype=part.dtype)
        padded[:, :self.q_group] = groups
        return padded.reshape(-1, *rest).contiguous()

    def _pad_q_head_columns(self, parts):
        """Q8_0 o_proj: the input (column) side takes zero columns at the empty Q heads' places.
        A head is head_dim / 32 whole Q8_0 groups, so scales and int8 data move without re-quantizing."""
        if self.q_group_padded == self.q_group:
            return parts
        assert self.head_dim % self.Q8_GROUP == 0
        return [self._pad_q_heads(p.t()).t().contiguous() for p in parts]

    def _scaled_norm(self, part: torch.Tensor) -> torch.Tensor:
        """RMSNorm weight over the padded hidden size: x sqrt(hidden / padded) in fp32 (rounded to bf16 once
        when packed), zero on the pads."""
        if self.hidden_padded == self.hidden:
            return part
        scaled = part.to(torch.float32) * torch.tensor(self.norm_scale, dtype=torch.float32)
        return self._pad_last(scaled, self.hidden_padded)

    def _padded(self, size: int, multiple: int = FFN_MULTIPLE) -> int:
        return (size + multiple - 1) // multiple * multiple

    def _pad_rows(self, part: torch.Tensor, multiple: int = FFN_MULTIPLE) -> torch.Tensor:
        """Zero rows up to a multiple: the FFN (512), the hidden size, or the lm_head to whole 32-row blocks."""
        rows = part.shape[0]
        padded = torch.zeros((self._padded(rows, multiple), *part.shape[1:]), dtype=part.dtype)
        padded[:rows] = part
        return padded

    def _pad_last(self, t: torch.Tensor, size: int) -> torch.Tensor:
        if t.shape[-1] == size:
            return t
        out = torch.zeros((*t.shape[:-1], size), dtype=t.dtype)
        out[..., :t.shape[-1]] = t
        return out

    def _pad_columns(self, parts, multiple: int):
        """Q8_0: scales [rows, cols / 32] and int8 data [rows, cols]; pad the input (column) side with zeros."""
        scales, mins, data = parts
        cols = data.shape[1]
        cols_padded = self._padded(cols, multiple)
        group = cols // scales.shape[1]
        return [self._pad_last(scales, cols_padded // group), self._pad_last(mins, cols_padded // group),
                self._pad_last(data, cols_padded)]
