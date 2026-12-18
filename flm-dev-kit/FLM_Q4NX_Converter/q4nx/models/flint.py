# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..constants import ModelArch
from .hy_mem import HyMemory30BA3B

from gguf import GGUFReader


class Flint(HyMemory30BA3B, model_arch=ModelArch.FLINT):
    """Converter for the `flint` GGUF architecture (RecursiveSI Flint 1.1, 40B-A2.5B).

    The layer is Hy-Memory's (GQA with per-head q/k norms, sigmoid router, one
    shared expert), so the packing is inherited.  The differences are in the
    name map and in what the engine does with the tensors:

    * 49 layers, 32 q / 4 kv heads, head_dim 128.  Layers 0-1 are dense (6144);
      layers 2..48 have 256 experts of width 512, top-6, plus a 1024-wide shared
      expert.  Router [256, 2048] -> BF16 [2048, 256].  No expert bias.
    * A learned attention sink per q head (`attn_sinks` [32]) on every layer,
      kept FP32 like Hy-Memory's expert bias.
    * Sliding-window / NoPE layers change no tensor; they are engine config.

    The GGUF must be all-Q4_K in the projections, BF16 token_embd and Q8_0
    output (the release recipe); a stock *_K_M mix is rejected.
    """

    def __init__(self, gguf_reader: GGUFReader):
        print("[INFO] Using Flint converter")
        self.gguf_reader = gguf_reader
        self.gguf_tensors = []
        self.initialize()

    def convert(self, q4nx_path: str, weights_type: str = 'language'):
        if weights_type != 'language':
            raise ValueError(f"Unsupported weights_type: {weights_type} for flint")
        super().convert(q4nx_path, weights_type)
