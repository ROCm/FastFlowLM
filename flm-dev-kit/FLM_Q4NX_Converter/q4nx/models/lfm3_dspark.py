# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

"""Convert the LFM3 DSpark draft checkpoint to dspark_weight.q4nx."""
from pathlib import Path

import torch
from safetensors import safe_open

from ..constants import ModelArch
from .inkling2_dflash2 import Inkling2DFlash2, bfp16_pack


class LFM3DSpark(Inkling2DFlash2, model_arch=ModelArch.LFM3_DSPARK):
    """Use Inkling2's matrix layouts and preserve DSpark's host weights in BF16."""

    def _load_config(self, config_file_path=Path(__file__).resolve().parents[2] / "configs"):
        super()._load_config(config_file_path)

    @staticmethod
    def is_matmul(hf_name):
        return hf_name == "lm_head.weight" or Inkling2DFlash2.is_matmul(hf_name)

    def convert(self, q4nx_path, weights_type="language", only=None):
        self.q4nx_tensors.clear()
        with safe_open(Path(self.hf_dir) / "model.safetensors", "pt") as src:
            for name in sorted(src.keys()):
                # The target id is draft_id + d2t[draft_id], so the reverse mask is redundant.
                if name == "t2d" or (only and not only(name)):
                    continue
                w = src.get_tensor(name)
                if name == "d2t":
                    kind, packed = "I32", w.to(torch.int32)
                elif self.is_matmul(name):
                    # The LM head keeps its 32000 rows on disk. The runtime pads them for the array.
                    if self.matmul_format == "q4k":
                        kind, packed = "Q4_K", self.pack_q4k(w)
                    else:
                        kind, packed = "bfp16", bfp16_pack(w)
                else:
                    kind, packed = "BF16", w.to(torch.bfloat16).contiguous()
                print(f"[{kind}] {name} {tuple(w.shape)}", flush=True)
                self.q4nx_tensors[self.q4nx_name(name)] = packed
        self.q4nx_metadata = {"arch": "lfm3_dspark", "matmul_format": self.matmul_format}
        self._export_q4nx_tensors(q4nx_path, filename="dspark_weight.q4nx")
