# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Qwen3.5 DFlash2 drafts (HF safetensors) -> dflash_weight.q4nx, for the qwen3.5-dflash2 tags.

Same tensor set and formats as the Qwen3.8 draft (qwen38_dflash2.py): fc, q/k/v/o and the MLP matrices in Q4_K;
norms, the dynamic-conv tensors, the selector projection and its two codebooks in BF16; names get a "model." prefix.
Shapes come from the checkpoint, so one converter serves every size, e.g. qwen3.5-dflash2:9b =
SpaceB-Lab/Qwen3.5-9B-DFlash2 (6 sliding-window layers, hidden 4096, 8 taps). A DFlash (v1) draft has the same
layers without the dynamic convolutions and the selector, and converts the same way: ornith1.5-dflash:9b =
ornith-ai/Ornith-1.5-9B-DFlash.
The drafts carry no token embedding or lm_head: the engine reads the target's.
"""
from ..constants import ModelArch
from .qwen38_dflash2 import Qwen38DFlash2


class Qwen35DFlash2(Qwen38DFlash2, model_arch=ModelArch.QWEN35_DFLASH2):
    """Build with `Qwen35DFlash2(hf_dir)` and call `convert(out_dir)`."""
