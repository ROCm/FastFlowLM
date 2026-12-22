# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import hashlib
import os
import re

from ..model_converter import __Q4NX_Converter
from ..constants import ModelArch
from ..gguf_tensor import GGUFTensor
from gguf import GGUFReader, dequantize, quantize, GGMLQuantizationType
import torch


class Qwen3TTS(__Q4NX_Converter, model_arch=ModelArch.QWEN3_TTS):
    """Qwen3-TTS-12Hz-1.7B (CustomVoice / Base): talker (Qwen3-1.7B layer, codec head 3072) + code predictor (5 layers, 15 heads).

    Input: the HF model.safetensors copied into a GGUF by load_safetensor_to_gguf.py (HF names, BF16). Use -f qwen3-tts.

    -t language : model.q4nx. Talker v / down and codec head (lm_head.weight) Q8_0; code predictor layers and heads Q8_0;
                  norms, embedding tables and small_to_mtp_projection BF16; Base: speaker_encoder.* BF16 under HF names.
                  Folds, computed in float64 and rounded once to bf16:
                    model.text_embedding.weight = text_projection(text_embedding) for every row;
                    code_predictor.input_embedding.<g>.weight = small_to_mtp_projection(table of code group g), the input
                    of the code predictor after code g was sampled (g 0 = model.codec_embedding, g 1..14 = the code
                    predictor's codec_embedding.<g-1>; codec_embedding.14 only feeds the talker).
    -t npu_q41  : npu_q41.q4nx, the talker's q / k / o / gate / up in the R2T2 mixed-decode Q4_1 layout (q41_npu.py).
                  --q41-calib <safetensors>: GPTQ fit (keys blk.<i>.attn_in / attn_out_in / ffn_in, mean x^T x).
    """

    TEXT_TABLE = "talker.model.text_embedding.weight"
    TEXT_PROJECTION = "talker.text_projection.linear_fc{}.{}"
    TALKER_CODEC_TABLE = "talker.model.codec_embedding.weight"
    CP_TABLE = "talker.code_predictor.model.codec_embedding.{}.weight"
    CP_PROJECTION = "talker.code_predictor.small_to_mtp_projection.{}"
    SPEAKER_ENCODER = "speaker_encoder."
    FOLD_ROWS = 8192

    _Q41_CALIB_INPUT = {"q_proj": "attn_in", "k_proj": "attn_in", "o_proj": "attn_out_in",
                        "gate_proj": "ffn_in", "up_proj": "ffn_in"}

    def __init__(self, gguf_reader: GGUFReader):
        print("[INFO] Using Qwen3TTS converter")
        self.gguf_reader = gguf_reader
        self.gguf_tensors = []
        self.initialize()

    def convert(self, q4nx_path: str, weights_type: str = "language"):
        self._check_source_is_bf16()
        self.q4nx_tensors = {}
        if weights_type == "language":
            self._convert_language()
            self._export_q4nx_tensors(q4nx_path)
        elif weights_type == "npu_q41":
            self._convert_npu_q41()
            self._export_q4nx_tensors(q4nx_path, filename="npu_q41.q4nx")
        else:
            raise ValueError(f"Unsupported weights_type {weights_type} for Qwen3-TTS (use language or npu_q41)")

    def _check_source_is_bf16(self):
        for t in self.gguf_tensors.values():
            if t.tensor_type != GGMLQuantizationType.BF16:
                raise ValueError(f"Qwen3-TTS expects the BF16 HF checkpoint, {t.name} is {t.tensor_type.name}")

    def _weight(self, name: str) -> torch.Tensor:
        t = self.gguf_tensors[name]
        return torch.from_numpy(dequantize(t.data, t.tensor_type).copy())

    def _q8_0(self, w: torch.Tensor) -> torch.Tensor:
        blocks = quantize(w.float().numpy(), GGMLQuantizationType.Q8_0)
        d, m, q = GGUFTensor.unpack_q8_0(blocks, w.shape[1])
        return self._pack(d, m, q, tensor_type=GGMLQuantizationType.Q8_0)

    # ---- -t language -----------------------------------------------------------------------------------------------

    def _convert_language(self):
        used = set()
        for name, q4nx_name in self.forward_name_map.items():
            kind = self.tensor_q4nx_type_map[name]
            used.add(name)
            if kind == GGMLQuantizationType.Q4_1:
                continue
            w = self._weight(name)
            self.q4nx_tensors[q4nx_name] = w.to(torch.bfloat16) if kind == GGMLQuantizationType.BF16 else self._q8_0(w)
        used |= self._fold_text_projection()
        used |= self._fold_cp_input_projection()
        used |= self._copy_speaker_encoder()
        unused = sorted(set(self.gguf_tensors) - used)
        if unused:
            raise ValueError(f"Qwen3-TTS: {len(unused)} tensors not converted, e.g. {unused[:5]}")
        self.q4nx_metadata = {"qwen3_tts": "text_projection folded into model.text_embedding; small_to_mtp_projection "
                                           "folded into code_predictor.input_embedding.<g> (float64, one bf16 rounding)"}

    def _fold_rows(self, table: torch.Tensor, layer) -> torch.Tensor:
        out = []
        for start in range(0, table.shape[0], self.FOLD_ROWS):
            rows = table[start:start + self.FOLD_ROWS].double()
            out.append(layer(rows).to(torch.bfloat16))
        return torch.cat(out)

    def _fold_text_projection(self):
        w1, b1, w2, b2 = (self._weight(self.TEXT_PROJECTION.format(i, p)).double()
                          for i, p in ((1, "weight"), (1, "bias"), (2, "weight"), (2, "bias")))

        def text_projection(x):
            return torch.nn.functional.silu(x @ w1.T + b1) @ w2.T + b2

        self.q4nx_tensors["model.text_embedding.weight"] = self._fold_rows(self._weight(self.TEXT_TABLE), text_projection)
        print("[INFO] model.text_embedding.weight: text_projection folded into the text table")
        return {self.TEXT_TABLE} | {self.TEXT_PROJECTION.format(i, p) for i in (1, 2) for p in ("weight", "bias")}

    def _fold_cp_input_projection(self):
        w = self._weight(self.CP_PROJECTION.format("weight")).double()
        b = self._weight(self.CP_PROJECTION.format("bias")).double()

        def projection(x):
            return x @ w.T + b

        sources = [self.TALKER_CODEC_TABLE] + [self.CP_TABLE.format(g - 1) for g in range(1, 15)]
        for g, source in enumerate(sources):
            folded = self._fold_rows(self._weight(source), projection)
            self.q4nx_tensors[f"code_predictor.input_embedding.{g}.weight"] = folded
        print(f"[INFO] code_predictor.input_embedding.0..{len(sources) - 1}: small_to_mtp_projection folded in")
        return set(sources) | {self.CP_PROJECTION.format("weight"), self.CP_PROJECTION.format("bias")}

    def _copy_speaker_encoder(self):
        names = [name for name in self.gguf_tensors if name.startswith(self.SPEAKER_ENCODER)]
        for name in names:
            self.q4nx_tensors[name] = self._weight(name).to(torch.bfloat16)
        if names:
            print(f"[INFO] speaker encoder: {len(names)} tensors kept BF16 (Base)")
        return set(names)

    # ---- -t npu_q41 ------------------------------------------------------------------------------------------------

    def _load_q41_calib(self):
        path = getattr(self, "q41_calib_path", None)
        if not path:
            return None
        from safetensors.torch import load_file
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        print(f"[INFO] Q4_1 fit: GPTQ with calibration {path} (sha256 {digest[:16]}...)")
        # one key: safetensors writes metadata in hash-map order, so several keys would make the file not reproducible
        self.q4nx_metadata = {"q41_fit": f"gptq, calibration {os.path.basename(path)} sha256 {digest}"}
        return load_file(path)

    def _q41_calib_key(self, name):
        layer, proj = re.match(r"^talker\.model\.layers\.(\d+)\.\w+\.(\w+)\.weight$", name).groups()
        return f"blk.{layer}.{self._Q41_CALIB_INPUT[proj]}"

    def _convert_npu_q41(self):
        from ..q41_npu import quantize_q41, quantize_q41_gptq, pack_q41
        calib = self._load_q41_calib()
        for name, q4nx_name in self.forward_name_map.items():
            if self.tensor_q4nx_type_map[name] != GGMLQuantizationType.Q4_1:
                continue
            w = self._weight(name).float()
            if calib is None:
                d, m, q = quantize_q41(w)
            else:
                d, m, q = quantize_q41_gptq(w, calib[self._q41_calib_key(name)])
            self.q4nx_tensors[q4nx_name] = pack_q41(d, m, q)
            print(f"[INFO] {q4nx_name}: Q4_1 for the NPU, {tuple(w.shape)}")
