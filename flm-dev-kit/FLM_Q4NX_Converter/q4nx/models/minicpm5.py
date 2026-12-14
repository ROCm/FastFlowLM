# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..constants import ModelArch
from .hy_mem import HyMemory30BA3B

from gguf import GGUFReader


class MiniCPM5MoE(HyMemory30BA3B, model_arch=ModelArch.MINICPM5_MOE):
    """Converter for the `minicpm5_moe` GGUF architecture (openbmb MiniCPM5-15B-A2.5B).

    The layer is Hy-Memory's (plain GQA attention on every layer, dense layer 0,
    sigmoid router with a selection-only expert bias, one shared expert), so the
    packing is inherited unchanged.  The differences are all in the name map:

    * 32 q / 2 kv heads, head_dim 128, and no per-head q/k norms.
    * A sigmoid output gate per head: HF stores it interleaved in q_proj
      ([q 128 | gate 128] rows per head); llama.cpp splits it out as
      `attn_gate` [4096, 2048], rows in head order, which is what the engine
      reads.  No RoPE row permute (HF rotate_half order, as for Hy-Memory).
    * Layers 1..27: 160 experts of width 512, top-16, plus a 512-wide shared
      expert.  Router [160, 2048] -> BF16 [2048, 160]; bias [160] -> F32.

    The GGUF must be all-Q4_K in the projections, BF16 token_embd and Q8_0
    output (the release recipe, see the model card); a stock *_K_M mix with
    Q6_K tensors is rejected rather than silently re-quantized.
    """

    def __init__(self, gguf_reader: GGUFReader):
        print("[INFO] Using MiniCPM5MoE converter")
        self.gguf_reader = gguf_reader
        self.gguf_tensors = []
        self.initialize()

    def convert(self, q4nx_path: str, weights_type: str = 'language'):
        if weights_type != 'language':
            raise ValueError(f"Unsupported weights_type: {weights_type} for minicpm5_moe")
        super().convert(q4nx_path, weights_type)
