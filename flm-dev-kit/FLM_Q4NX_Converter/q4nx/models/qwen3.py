# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

from ..model_converter import __Q4NX_Converter
from ..constants import ModelArch
from ..utils import round_up_to_multiple
from gguf import GGUFReader, dequantize, quantize
from safetensors.torch import save_file
import torch
from gguf import dequantize
from einops import rearrange
import torch.nn.functional as F

class Qwen3(__Q4NX_Converter, model_arch=ModelArch.QWEN3):
    def __init__(self, gguf_reader: GGUFReader):
        self.gguf_reader = gguf_reader
        self.gguf_tensors = []
        self.initialize()

    def initialize(self):
        super().initialize()

    def convert(self, q4nx_path: str, weights_type: str = 'language'):
        self.q4nx_tensors = {}

        if not self._has_lm_head():
            print("[INFO] Model does not have a lm_head, use embedding weights as lm_head")
            unpacked = self.gguf_tensors["token_embd.weight"].unpack(self.default_tensor_type)
            self.q4nx_tensors["lm_head.weight"] = self._pack_q4nx(*self._pad_rows_to_block(*unpacked))

        for key, gguf_tensor in self.gguf_tensors.items():
            if "token_embd.weight" in gguf_tensor.name: # this should be bf16
                w = dequantize(gguf_tensor.data, gguf_tensor.tensor_type)
                w = torch.from_numpy(w).contiguous().to(torch.bfloat16)
                self.q4nx_tensors[self.forward_name_map[gguf_tensor.name]] = w
                continue

            unpacked = gguf_tensor.unpack(self.default_tensor_type)
            if gguf_tensor.name == "output.weight":
                unpacked = self._pad_rows_to_block(*unpacked)

            self.q4nx_tensors[self.forward_name_map[gguf_tensor.name]] = self._pack_q4nx(*unpacked)

        self._export_q4nx_tensors(q4nx_path)
        self._extract_tokenizer_json(q4nx_path)

    def _pad_rows_to_block(self, d, m=None, qw=None):
        if qw is None:
            return d, m, qw
        rows = qw.shape[0]
        pad = round_up_to_multiple(rows, self.row_block_size) - rows
        if pad == 0:
            return d, m, qw
        print(f"[INFO] Padding lm_head rows {rows} -> {rows + pad} with zeros")
        d = F.pad(d, (0, 0, 0, pad), "constant", 0)
        if m is not None:
            m = F.pad(m, (0, 0, 0, pad), "constant", 0)
        qw = F.pad(qw, (0, 0, 0, pad), "constant", 0)
        return d, m, qw
