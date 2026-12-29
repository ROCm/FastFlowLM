# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Ternary Bonsai 2.5 27B (prism-ml): Qwen3.5-27B hybrid with PQ2_0 (2-bit ternary) weights
and block-1024 Sylvester Walsh-Hadamard rotation.

    python convert.py -i Ternary-Bonsai-2.5-27B.gguf -o <out> -f bonsai-2.5-27b

Nothing is re-quantized on the PQ2_0 linear weights: 2-bit codes {0, 1, 2} are packed bit for bit
into 2,176-byte NPU t2 chunks (q4nx/t2_npu.py) with RNE-rounded bf16 per-128 scales.
- Hadamard signs (hidden 5120, og 6144, ffn 17408) are saved as I8 metadata tensors and folded
  into input/post/final layernorms, ssm_alpha/beta columns, and ffn_up row codes (code -> 2 - code).
- Token embedding is kept as raw GGUF PQ2_0 rows (model.embed_tokens.pq2_0, I8 [248320, 1360]).
- Linear-attention alpha/beta projections are also pre-encoded as 8 residual ternary t2 planes
  (linear_attn.ssm_ab.t2) in Hadamard space for block prefill.
"""

from ..constants import ModelArch
from ..model_converter import __Q4NX_Converter
from ..t2_npu import Pq2GgufReader, write_bonsai27b_q4nx


class Bonsai25_27B(__Q4NX_Converter, model_arch=ModelArch.BONSAI_2_5_27B):
    def __init__(self, gguf_reader):
        self.gguf_reader = gguf_reader
        self.gguf_tensors = {}
        self.q4nx_tensors = {}

    def convert(self, q4nx_path: str, weights_type: str = "language"):
        if weights_type != "language":
            raise ValueError("Bonsai-2.5-27B has language weights only")
        for option in ("embed_bf16_path", "head_bf16_path", "engram_path"):
            if getattr(self, option, None):
                raise ValueError(f"{option} is not supported for Bonsai-2.5-27B")
        if not isinstance(self.gguf_reader, Pq2GgufReader):
            path = getattr(getattr(self.gguf_reader, "data", None), "filename", None)
            if not path:
                raise ValueError("Bonsai-2.5-27B requires a PQ2_0 GGUF file path")
            with Pq2GgufReader(path) as reader:
                write_bonsai27b_q4nx(reader, q4nx_path)
            return
        write_bonsai27b_q4nx(self.gguf_reader, q4nx_path)
