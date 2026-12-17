# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..model_converter import __Q4NX_Converter
from ..constants import ModelArch
from ..gguf_tensor import GGUFTensor

from .qwen38_dflash2 import _load_ggml, GGML_TYPE_Q4_K, Q4_K_BLOCK, Q4_K_BYTES

from gguf import GGUFReader, GGMLQuantizationType, dequantize
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

GGML_TYPE_Q8_0 = 8
Q8_0_BLOCK, Q8_0_BYTES = 32, 34
LM_HEAD_ROW_BLOCK = 16   # q8nx rows per block of the lm_head kernel (16 x 256)


class Gemma4MoE(__Q4NX_Converter, model_arch=ModelArch.GEMMA4_MOE):
    """Converter for Gemma-4-26B-A4B (`gemma4` GGUF architecture with experts).

    The GGUF comes from llama-quantize --pure Q4_K with token_embd, ffn_down and
    ffn_down_exps kept BF16 (the recipe in new_gemma4-it-26b-a4b/quant).  Every
    tensor keeps its GGUF meaning: nothing is folded (router scale, D^-0.5,
    per-expert scale and norms are applied by the engine), so each q4nx tensor
    can be checked against the GGUF one by one.

    Layout notes:

    * 30 layers, hidden 2816.  25 sliding layers: q [4096], k/v [2048] (8 KV
      heads x 256).  Global layers 5, 11, 17, 23, 29: q [8192], k [1024]
      (2 KV heads x 512) and *no* v_proj -- V is taken from K (k_eq_v).
    * Every layer has a dense GeGLU MLP (2112 wide) next to the MoE: 128
      experts of width 704, top-8.  llama.cpp fuses gate and up into
      ffn_gate_up_exps [128, 1408, 2816] with the 704 gate rows first, then the
      704 up rows (build_moe_ffn views offset 0 and n_ff); they are split here
      into gate_exps_proj / up_exps_proj by whole Q4_K rows, which is lossless.
    * ffn_down [2816, 2112] and ffn_down_exps [128, 2816, 704]: K is not a
      multiple of 256, so GGUF has no Q4_K form of them.  Each row is zero-padded
      to 2304 / 768 and quantized with ggml's own Q4_K quantizer
      (ggml_quantize_chunk, libggml-base.so via GGML_BASE_LIB), one call per
      expert with that expert's importance (llama-quantize's load_imatrix rule:
      in_sum2 / counts, count 0 -> weight 1; the pad columns weigh 0).  The
      importance matrix comes from --imatrix; without it the quantization is
      unweighted.  Groups of 32 never straddle the pad, so the pad groups are
      exact zeros.
    * The model ties its head: lm_head is Q8_0 of token_embd, made with the same
      ggml call (no imatrix).  The embedding stays BF16 and unscaled; the
      engine multiplies by sqrt(2816).

    Storage per tensor kind:

        token_embd                       -> BF16 (bit copy of the GGUF table)
        lm_head [262144, 2816]           -> Q8_0 (q8nx blocks, 16 x 256)
        projections / experts (Q4_K)     -> q4k blocks via _pack_q4k
        ffn_down, ffn_down_exps (BF16)   -> padded, ggml Q4_K, q4k blocks
        norms, q/k norms                 -> BF16 (the GGUF F32 holds bf16 values; checked)
        router [128, 2816], router scale [2816], per-expert scale [128],
        layer_output_scale [1], rope_freqs [256]
                                         -> F32 as in the GGUF.  The router is kept
                                            in GGUF orientation [n_expert, D]: softmax
                                            top-8 picks are decided by near-ties, and
                                            rope_freqs holds 1e30 for the unrotated dims.
    """

    def __init__(self, gguf_reader: GGUFReader):
        print("[INFO] Using Gemma4MoE converter")
        self.gguf_reader = gguf_reader
        self.gguf_tensors = []
        self.initialize()

    def initialize(self):
        super().initialize()

    def _require_type(self, gguf_tensor: GGUFTensor, expected: GGMLQuantizationType):
        # The NPU kernels read one block format per tensor kind: a GGUF from a
        # different recipe must fail here, not turn into a silent re-quantization.
        if gguf_tensor.tensor_type != expected:
            raise ValueError(f"{gguf_tensor.name} is {gguf_tensor.tensor_type.name}, "
                             f"configs/gemma4_moe.json expects {expected.name}")

    @staticmethod
    def _np_shape(gguf_tensor: GGUFTensor) -> tuple:
        """Logical numpy shape: llama-quantize writes every tensor with 4 dims (trailing 1s),
        e.g. a norm reads back as (1, 1, 1, 2816); drop them so a norm is (2816,)."""
        ne = [int(x) for x in gguf_tensor.shape]
        while len(ne) > 1 and ne[-1] == 1:
            ne.pop()
        return tuple(reversed(ne))

    def _ggml(self):
        if not hasattr(self, "ggml"):
            self.ggml = _load_ggml(None)
        return self.ggml

    def _pack_q4k_tensor(self, gguf_tensor: GGUFTensor) -> torch.Tensor:
        self._require_type(gguf_tensor, GGMLQuantizationType.Q4_K)
        rows = int(gguf_tensor.shape[1])
        assert rows % self.row_block_size == 0, \
            f"{gguf_tensor.name}: {rows} rows do not fill whole {self.row_block_size}-row blocks"
        t, u, q = gguf_tensor.unpack(GGMLQuantizationType.Q4_K)
        return self._pack(t, u, q, tensor_type=GGMLQuantizationType.Q4_K)

    def _split_gate_up(self, gguf_tensor: GGUFTensor):
        """ffn_gate_up_exps [n_expert, 2 * n_ff, D] -> (gate, up) packed q4k, each [n_expert * n_ff, D].

        The split is on raw Q4_K rows (each row is a whole number of 144-byte blocks),
        so both halves carry the GGUF blocks bit for bit."""
        self._require_type(gguf_tensor, GGMLQuantizationType.Q4_K)
        cols = int(gguf_tensor.shape[0])
        two_ff, n_expert = int(gguf_tensor.shape[1]), int(gguf_tensor.shape[2])
        n_ff = two_ff // 2
        assert two_ff == 2 * n_ff and n_ff % self.row_block_size == 0, \
            f"{gguf_tensor.name}: {two_ff} rows do not split into two {self.row_block_size}-row aligned halves"
        raw = gguf_tensor.data.view(np.uint8).reshape(n_expert, two_ff, cols // Q4_K_BLOCK * Q4_K_BYTES)
        halves = []
        for part in (raw[:, :n_ff], raw[:, n_ff:]):
            t, u, q = GGUFTensor.unpack_q4_k(np.ascontiguousarray(part).reshape(n_expert * n_ff, -1), cols)
            halves.append(self._pack(t, u, q, tensor_type=GGMLQuantizationType.Q4_K))
        return halves

    def _importance(self, name: str, n_mat: int, cols: int, padded: int):
        """[n_mat, padded] float32 importance as llama-quantize's load_imatrix reads it (in_sum2 / counts,
        an expert with count 0 weighs 1), the pad columns 0; None without --imatrix."""
        path = getattr(self, "imatrix_path", None)
        if not path:
            return None
        if not hasattr(self, "imatrix"):
            print(f"[INFO] importance matrix {path}")
            self.imatrix = {t.name: t for t in GGUFReader(path).tensors}
        try:
            sums, counts = self.imatrix[name + ".in_sum2"], self.imatrix[name + ".counts"]
        except KeyError:
            raise ValueError(f"imatrix {path} has no entry for {name}") from None
        s = np.asarray(sums.data, dtype=np.float32)
        c = np.asarray(counts.data, dtype=np.float32)
        if s.size != n_mat * cols or c.size != n_mat:
            raise ValueError(f"{name}: imatrix shapes {s.shape} / {c.shape} do not fit {n_mat} x {cols}")
        s = s.reshape(n_mat, cols)
        c = c.reshape(n_mat, 1)
        imp = np.zeros((n_mat, padded), np.float32)
        imp[:, :cols] = np.where(c > 0, s / np.where(c > 0, c, 1), 1.0)
        return np.ascontiguousarray(imp)

    def _pack_padded_q4k(self, gguf_tensor: GGUFTensor) -> torch.Tensor:
        """BF16 [n_mat, rows, cols] -> rows zero-padded to a multiple of 256, ggml Q4_K, q4k blocks."""
        if gguf_tensor.tensor_type != GGMLQuantizationType.BF16:
            raise ValueError(f"{gguf_tensor.name} is {gguf_tensor.tensor_type.name}; the recipe must keep it "
                             f"BF16 (it is padded and quantized to Q4_K here)")
        ggml = self._ggml()
        cols, rows = int(gguf_tensor.shape[0]), int(gguf_tensor.shape[1])
        assert rows % self.row_block_size == 0, \
            f"{gguf_tensor.name}: {rows} rows do not fill whole {self.row_block_size}-row blocks"
        padded = -(-cols // Q4_K_BLOCK) * Q4_K_BLOCK
        w = dequantize(gguf_tensor.data, gguf_tensor.tensor_type).astype(np.float32).reshape(-1, rows, cols)
        n_mat = w.shape[0]
        src = np.zeros((n_mat, rows, padded), np.float32)
        src[..., :cols] = w
        del w
        raw = np.empty(src.size // Q4_K_BLOCK * Q4_K_BYTES, dtype=np.uint8)
        imp = self._importance(gguf_tensor.name, n_mat, cols, padded)

        # one call per matrix: ggml applies one importance vector to all rows of a call
        def one(e):
            return ggml.ggml_quantize_chunk(GGML_TYPE_Q4_K, src.ctypes.data, raw.ctypes.data, e * rows * padded,
                                            rows, padded, None if imp is None else imp[e].ctypes.data)
        with ThreadPoolExecutor(os.cpu_count() or 1) as ex:
            got = sum(ex.map(one, range(n_mat)))
        assert got == raw.size, (got, raw.size)
        t, u, q = GGUFTensor.unpack_q4_k(raw, padded)
        return self._pack(t, u, q, tensor_type=GGMLQuantizationType.Q4_K)

    def _pack_lm_head(self, embd: GGUFTensor) -> torch.Tensor:
        """Tied head: Q8_0 of token_embd (ggml_quantize_chunk, no imatrix), packed as q8nx."""
        self._require_type(embd, GGMLQuantizationType.BF16)
        ggml = self._ggml()
        cols, vocab = int(embd.shape[0]), int(embd.shape[1])
        assert vocab % self.row_block_size == 0, \
            f"vocab {vocab} is not a multiple of {self.row_block_size}; would need row padding"
        w = np.ascontiguousarray(dequantize(embd.data, embd.tensor_type).astype(np.float32).reshape(vocab, cols))
        raw = np.empty((vocab, cols // Q8_0_BLOCK * Q8_0_BYTES), np.uint8)
        step = 4096

        def one(r0):
            return ggml.ggml_quantize_chunk(GGML_TYPE_Q8_0, w.ctypes.data, raw.ctypes.data, r0 * cols,
                                            min(step, vocab - r0), cols, None)
        with ThreadPoolExecutor(os.cpu_count() or 1) as ex:
            got = sum(ex.map(one, range(0, vocab, step)))
        assert got == raw.nbytes, (got, raw.nbytes)
        del w
        d, _, qw = GGUFTensor.unpack_q8_0(raw, cols)
        # The head runs on Gemma4_26B_A4B/lm_head_npu_bin (the 12B Q8_0 head at dim 2816),
        # whose kernel takes 16 x 256 blocks; the Q4_K layers keep this config's 32-row blocks.
        saved = (self.row_block_size, self.parallel_size)
        self.row_block_size, self.parallel_size = LM_HEAD_ROW_BLOCK, LM_HEAD_ROW_BLOCK
        try:
            return self._pack(d, None, qw, tensor_type=GGMLQuantizationType.Q8_0)
        finally:
            self.row_block_size, self.parallel_size = saved

    def _to_bf16_exact(self, gguf_tensor: GGUFTensor) -> torch.Tensor:
        """Norm vectors: the GGUF F32 holds the checkpoint's bf16 values, so BF16 is lossless -- checked."""
        w = torch.from_numpy(dequantize(gguf_tensor.data, gguf_tensor.tensor_type).astype(np.float32)
                             .reshape(self._np_shape(gguf_tensor)))
        b = w.to(torch.bfloat16).contiguous()
        if not torch.equal(b.to(torch.float32), w):
            raise ValueError(f"{gguf_tensor.name} is not bf16-exact; it cannot be stored BF16 losslessly")
        return b

    def _record_metadata(self):
        meta = {"arch": "gemma4_moe", "padded_q4k": "ffn_down 2112->2304, ffn_down_exps 704->768",
                "lm_head": "Q8_0 of token_embd (ggml_quantize_chunk)"}
        path = getattr(self, "imatrix_path", None)
        if path:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 24), b""):
                    h.update(chunk)
            meta["imatrix"] = os.path.basename(path)
            meta["imatrix_sha256"] = h.hexdigest()
        else:
            meta["imatrix"] = "none"
        self.q4nx_metadata = meta

    # Vision linears are the B matrix of the vision_mm kernel: (N, K) -> vision_mm_weight_rearrange.
    VISION_LINEARS = ("q_proj.weight", "k_proj.weight", "v_proj.weight", "out_proj.weight",
                      "gate_proj.weight", "up_proj.weight", "down_proj.weight")

    def _convert_vision(self, q4nx_path: str):
        """mmproj GGUF -> vision_weight.q4nx, laid out like gemma4.py's E2B/E4B tower.

        The 26B tower differs from E2B/E4B in size (27 x 1152, 16 heads of 72), in its
        standardization (v.std_bias / v.std_scale, applied by the engine after the pooler) and in
        having no clippable-linear clamps.  Every tensor is stored BF16; the F32 ones (norms,
        patch / position embeddings, std_*) hold the checkpoint's bf16 values, which is checked.
        """
        self._check_vision_source_is_bf16()
        self.q4nx_tensors = {}
        for gguf_tensor in self.gguf_tensors.values():
            if gguf_tensor.name not in self.forward_name_map:
                if gguf_tensor.name.startswith(("v.", "mm.")):
                    raise ValueError(f"{gguf_tensor.name} has no name mapping in configs/gemma4_moe.json")
                continue
            name = self.forward_name_map[gguf_tensor.name]
            if gguf_tensor.tensor_type == GGMLQuantizationType.BF16:
                w = torch.from_numpy(gguf_tensor.data.copy()).view(torch.bfloat16)
                w = w.reshape(self._np_shape(gguf_tensor)).contiguous()
            elif gguf_tensor.tensor_type == GGMLQuantizationType.F32:
                w = self._to_bf16_exact(gguf_tensor)
            else:
                raise ValueError(f"{gguf_tensor.name} is {gguf_tensor.tensor_type.name}; the vision "
                                 f"tower must come from the BF16 mmproj")
            print(f"Processing tensor: {gguf_tensor.name} {gguf_tensor.tensor_type.name} "
                  f"{tuple(w.shape)} -> {name}")

            if name == "model.vision.patch_embedder.position_embedding_table":
                # [2, positions, D]: one table per axis, each the B matrix of a one-hot matmul
                assert w.ndim == 3 and w.shape[0] == 2, w.shape
                w = torch.stack([self.vision_mm_weight_rearrange(w[i].T.contiguous()) for i in range(2)])
            elif name == "model.vision.patch_embd.weight":
                # GGUF [D, C, P, P] (llama.cpp permuted it) -> [D, P * P * C], the patch order the engine builds
                assert w.ndim == 4, w.shape
                w = self.vision_mm_weight_rearrange(w.permute(0, 2, 3, 1).reshape(w.shape[0], -1).contiguous())
            elif name == "model.vision.embedding_projection.weight" or name.endswith(self.VISION_LINEARS):
                w = self.vision_mm_weight_rearrange(w)
            self.q4nx_tensors[name] = w.contiguous()

        missing = [n for g, n in self.forward_name_map.items()
                   if g.startswith(("v.", "mm.")) and n not in self.q4nx_tensors]
        if missing:
            raise RuntimeError(f"{len(missing)} vision tensors missing from the GGUF, e.g. {missing[:5]}")
        self._export_q4nx_tensors(q4nx_path, "vision_weight.q4nx")

    def convert(self, q4nx_path: str, weights_type: str = 'language'):
        if weights_type == 'vision':
            return self._convert_vision(q4nx_path)
        if weights_type != 'language':
            raise ValueError(f"Unsupported weights_type: {weights_type} for gemma4_moe")
        if self._has_lm_head():
            raise ValueError("gemma4_moe GGUF has an output.weight; this converter expects the tied head")
        if getattr(self, "imatrix_path", None) is None:
            print("[WARN] no --imatrix: ffn_down / ffn_down_exps are quantized to Q4_K unweighted")

        self.q4nx_tensors = {}

        for key, gguf_tensor in self.gguf_tensors.items():
            if gguf_tensor.name not in self.forward_name_map:
                print(f"[WARN] No name mapping for {gguf_tensor.name}, skipping")
                continue

            q4nx_name = self.forward_name_map[gguf_tensor.name]
            target = self.tensor_q4nx_type_map[gguf_tensor.name]
            print(f"Processing tensor: {gguf_tensor.name} with type "
                  f"{gguf_tensor.tensor_type.name} -> {q4nx_name} with dtype {target.name}")

            if gguf_tensor.name.endswith("ffn_gate_up_exps.weight"):
                gate, up = self._split_gate_up(gguf_tensor)
                self.q4nx_tensors[q4nx_name.replace("gate_up_exps", "gate_exps")] = gate
                self.q4nx_tensors[q4nx_name.replace("gate_up_exps", "up_exps")] = up
                continue
            if target == GGMLQuantizationType.Q4_K:
                if gguf_tensor.name.endswith(("ffn_down.weight", "ffn_down_exps.weight")):
                    packed = self._pack_padded_q4k(gguf_tensor)
                else:
                    packed = self._pack_q4k_tensor(gguf_tensor)
            elif target == GGMLQuantizationType.F32:
                # router, its scales, layer_output_scale, rope_freqs: as in the GGUF, see class docstring
                self._require_type(gguf_tensor, GGMLQuantizationType.F32)
                packed = torch.from_numpy(np.array(gguf_tensor.data, dtype=np.float32)
                                          .reshape(self._np_shape(gguf_tensor))).contiguous()
            elif gguf_tensor.name == "token_embd.weight":
                self._require_type(gguf_tensor, GGMLQuantizationType.BF16)
                packed = torch.from_numpy(gguf_tensor.data.copy()).view(torch.bfloat16)
                packed = packed.reshape(self._np_shape(gguf_tensor)).contiguous()
                self.q4nx_tensors["lm_head.weight"] = self._pack_lm_head(gguf_tensor)
            else:
                packed = self._to_bf16_exact(gguf_tensor)

            self.q4nx_tensors[q4nx_name] = packed

        # Every mapped GGUF tensor must have landed (the fused gate_up as its two halves); a silent
        # gap would only show up as garbage output on the NPU.  Global layers have no attn_v, so
        # only names whose GGUF tensor is present count.
        expected = []
        for gguf_name, q4nx_name in self.forward_name_map.items():
            if gguf_name not in self.gguf_tensors:
                continue
            if "gate_up_exps" in q4nx_name:
                expected += [q4nx_name.replace("gate_up_exps", "gate_exps"),
                             q4nx_name.replace("gate_up_exps", "up_exps")]
            else:
                expected.append(q4nx_name)
        missing = [n for n in expected + ["lm_head.weight"] if n not in self.q4nx_tensors]
        if missing:
            raise RuntimeError(f"{len(missing)} mapped tensors not written, e.g. {missing[:5]}")

        self._record_metadata()
        self._export_q4nx_tensors(q4nx_path)
        self._extract_tokenizer_json(q4nx_path)
