# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..model_converter import __Q4NX_Converter
from ..constants import ModelArch
from ..gguf_tensor import GGUFTensor

from .qwen38_dflash2 import _load_ggml, GGML_TYPE_Q4_K, Q4_K_BLOCK, Q4_K_BYTES

from gguf import GGUFReader, GGMLQuantizationType, dequantize
from gguf import quants as gguf_quants
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch


# Q2_0 is newer than some gguf-py releases; without it Q2_0 sources are not recognized
_Q2_0 = getattr(GGMLQuantizationType, "Q2_0", None)
_IQ2_XXS_BYTES, _Q2_0_BYTES = 66, 18          # bytes per GGUF block: IQ2_XXS 256 values, Q2_0 64 values


class Inkling2Loop(__Q4NX_Converter, model_arch=ModelArch.INKLING2_LOOP):
    """Converter for the `inkling2_loop` GGUF architecture (thinkingmachines Inkling-2-Mini).

    The GGUF comes from llama.cpp's convert_hf_to_gguf.py, which already
    dequantizes the NVFP4 / MXFP8 experts of the HF checkpoint, then from
    llama-quantize with the recipe in configs/inkling2_loop.json (see the
    per-tensor types there).  This converter does not re-quantize: every
    quantized tensor must arrive in the type the config asks for, except
    the expert down (below), which arrives BF16 and is quantized here.

    Layout notes:

    * 24 weight layers; layers 6..17 run three times per token with the same
      weights (the loop), so there is one set of weights per layer here.
    * Attention: q [3072, 2304], k/v [1024, 2304], o [2304, 3072], an output
      gate [3072, 2304] and the relative-position query rel [384, 2304]
      (24 heads x 16).  No RoPE.  The tiny projections (sinks [24, 2304],
      dynamic conv taps [32, 2304] on the global layers) are BF16 for the host.
    * MoE: 128 experts.  gate_up is [128, 2304, 2304] with the 1152 gate rows
      first, then the 1152 up rows (llama.cpp de-interleaves HF's w13).
      down is [128, 2304, 1152]; 1152 is not a multiple of 256, so GGUF has
      no Q4_K form of it.  The recipe keeps it BF16 and the converter zero-pads
      each row to 1280 (the engine's FF_PAD) and quantizes it with ggml's own
      Q4_K quantizer (ggml_quantize_chunk, the call llama-quantize --pure
      makes; libggml-base.so, set GGML_BASE_LIB).  Groups of 32 never straddle
      the pad, so the pad groups are exact zeros and the real ones are quantized
      as llama.cpp would.  INKLING2_IMATRIX=<file> (a llama.cpp GGUF importance
      matrix, e.g. the one used for the recipe's other tensors) weights the
      quantization per expert as llama-quantize --imatrix does; the 128 pad
      columns weigh 0.  Without it the quantization is unweighted.
    * Router, expert bias, convolution taps, block-residual queries, norms
      and the loop controllers stay F32: transformers runs them in fp32, and
      the router's sigmoid top-8 picks are decided by near-ties.

    Low-bit sources (e.g. a 2-3 bpw GGUF made with llama.cpp's own recipes):

    * A tensor the config wants as Q4_K or Q8_0 may arrive in any other type
      gguf-py can decode; it is decoded and re-quantized row chunk by row
      chunk, with ggml (Q4_K) or gguf-py (Q8_0). A non-BF16 expert down goes
      the same way (Q4_K, padded to 1280).
    * IQ2_XXS gate_up and Q2_0 down experts are kept as they are, as raw GGUF
      blocks in 32-row x 256-column tiles (_raw_tiles); down is zero-padded
      1152 -> 1280 (FF_PAD) with two zero Q2_0 blocks per row. The engine tells
      them apart from Q4_K by the block size.
    * NVFP4 experts carry a per-expert `<name>.scale`; it is folded into the
      decoded weights.
    * INKLING2_SPILL=<dir> writes each packed tensor to a memory-mapped file
      there as it goes, so a conversion fits in ~14 GB of RAM.

    Storage per tensor kind:

        token_embd                     -> BF16 (lossless, already BF16)
        projections and experts        -> per config (Q4_K / Q4_1 / Q8_0 blocks)
        lm_head [201024, 2304]         -> Q8_0 (q8nx blocks)
        sinks, dynamic conv projections -> BF16
        everything else                -> F32 as in the GGUF
    """

    _QUANTIZED = (GGMLQuantizationType.Q4_K, GGMLQuantizationType.Q4_1, GGMLQuantizationType.Q8_0)

    def __init__(self, gguf_reader: GGUFReader):
        print("[INFO] Using Inkling2Loop converter")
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
                             f"configs/inkling2_loop.json expects {expected.name}")

    def _pack_quantized(self, gguf_tensor: GGUFTensor, target: GGMLQuantizationType) -> torch.Tensor:
        self._require_type(gguf_tensor, target)
        # A 3D expert tensor [n_expert, rows, cols] unpacks as (n_expert * rows, cols); with
        # rows a multiple of row_block_size the packed experts are simply stacked.
        rows = int(gguf_tensor.shape[1])
        assert rows % self.row_block_size == 0, \
            f"{gguf_tensor.name}: {rows} rows do not fill whole {self.row_block_size}-row blocks"
        d, m, q = gguf_tensor.unpack(target)
        return self._pack(d, m, q, tensor_type=target)

    def _expert_imatrix(self, name: str, cols: int, padded: int):
        """INKLING2_IMATRIX: [n_expert, padded] float32 importance of this expert-down tensor (in_sum2 / counts per expert,
        as llama-quantize reads it; the pad columns 0), or None if no imatrix is given."""
        path = os.environ.get("INKLING2_IMATRIX")
        if not path:
            return None
        if not hasattr(self, "imatrix"):
            print(f"[INFO] importance matrix {path}")
            self.imatrix = {t.name: t for t in GGUFReader(path).tensors}
        try:
            sums, counts = self.imatrix[name + ".in_sum2"], self.imatrix[name + ".counts"]
        except KeyError:
            raise ValueError(f"INKLING2_IMATRIX {path} has no entry for {name}") from None
        s = np.asarray(sums.data, dtype=np.float32)
        c = np.asarray(counts.data, dtype=np.float32).reshape(-1, 1)
        if s.ndim != 2 or s.shape[1] != cols or c.shape[0] != s.shape[0] or (c <= 0).any():
            raise ValueError(f"{name}: imatrix shapes {s.shape} / {c.shape} do not fit {cols} columns "
                             f"(every expert needs a positive count)")
        imp = np.zeros((s.shape[0], padded), np.float32)
        imp[:, :cols] = s / c
        return np.ascontiguousarray(imp)

    def _pack_padded_q4k(self, gguf_tensor: GGUFTensor) -> torch.Tensor:
        if gguf_tensor.tensor_type != GGMLQuantizationType.BF16:
            raise ValueError(f"{gguf_tensor.name} is {gguf_tensor.tensor_type.name}; the recipe must keep "
                             f"ffn_down_exps BF16 (it is padded and quantized to Q4_K here)")
        if not hasattr(self, "ggml"):
            self.ggml = _load_ggml(None)
        cols = int(gguf_tensor.shape[0])
        padded = -(-cols // Q4_K_BLOCK) * Q4_K_BLOCK
        w = dequantize(gguf_tensor.data, gguf_tensor.tensor_type).reshape(-1, cols)
        src = np.zeros((w.shape[0], padded), np.float32)
        src[:, :cols] = w
        raw = np.empty(src.size // Q4_K_BLOCK * Q4_K_BYTES, dtype=np.uint8)
        imp = self._expert_imatrix(gguf_tensor.name, cols, padded)
        if imp is None:
            got = self.ggml.ggml_quantize_chunk(GGML_TYPE_Q4_K, src.ctypes.data, raw.ctypes.data, 0,
                                                src.shape[0], padded, None)
        else:
            # one call per expert: ggml applies one importance vector to all rows of a call
            ne = imp.shape[0]
            rows = src.shape[0] // ne
            with ThreadPoolExecutor(os.cpu_count() or 1) as ex:
                parts = list(ex.map(lambda e: self.ggml.ggml_quantize_chunk(
                    GGML_TYPE_Q4_K, src.ctypes.data, raw.ctypes.data, e * rows * padded, rows, padded,
                    imp[e].ctypes.data), range(ne)))
            got = sum(parts)
        assert got == raw.size, (got, raw.size)
        t, u, q = GGUFTensor.unpack_q4_k(raw, padded)
        return self._pack(t, u, q, tensor_type=GGMLQuantizationType.Q4_K)

    #: convert.py --verify-hf compares the written vision file with the HF checkpoint using this script
    vision_hf_verifier = "verify_inkling2_vision_q4nx.py"

    def _convert_vision(self, q4nx_path: str):
        """Image tower (mmproj GGUF from llama.cpp's convert_hf_to_gguf.py --mmproj) -> vision_weight.q4nx.

        Every tensor is stored BF16 (the checkpoint's own dtype; llama.cpp widens the small ones to F32,
        which is exact).  The matmul weights are laid out for the vision MM kernel (64-row x 512-column
        tiles, see vision_mm_weight_rearrange), zero-padded up to whole 512 x 512 tiles: the patch
        embedding [1024, 1200] gets K 1536, proj_out [2304, 4096] gets N 2560.  q, k and v are stacked
        into one [3072, 1024] qkv weight (and bias), the order the attention kernel splits them in.
        The patch embedding comes back in the checkpoint's [py, px, c] patch order (llama.cpp stores it
        as a conv kernel [c, py, px]).
        """
        if not self.vision_MM_K or not self.vision_MM_N:
            raise ValueError("configs/inkling2_loop.json has no vision_config")
        # vision_source_policy "error": the tower ships as bf16, so a source in any other dtype is another export
        self.vision_source_policy = "error"
        self._check_vision_source_is_bf16(strict_f32=True)

        t = {}
        for gguf_tensor in self.gguf_tensors.values():
            name = self.forward_name_map.get(gguf_tensor.name)
            if name is None:
                raise RuntimeError(f"vision GGUF tensor {gguf_tensor.name} has no mapping")
            w = torch.from_numpy(dequantize(gguf_tensor.data, gguf_tensor.tensor_type)).to(torch.bfloat16).contiguous()
            if name.endswith("patch_embedding.weight"):
                assert w.shape == (1024, 3, 20, 20), w.shape
                w = w.permute(0, 2, 3, 1).reshape(1024, 1200).contiguous()
            t[name] = w

        B = "model.visual.backbone."
        n_layers = sum(1 for n in t if n.endswith(".self_attn.q_proj.weight"))
        for i in range(n_layers):
            a = f"{B}layers.{i}.self_attn."
            for kind in ("weight", "bias"):
                t[f"{a}qkv_proj.{kind}"] = torch.cat([t.pop(f"{a}{x}_proj.{kind}") for x in "qkv"], dim=0).contiguous()
        mm = [n for n in t if n.endswith(("qkv_proj.weight", "out_proj.weight", "c_fc.weight", "c_proj.weight"))]
        mm += [B + "embeddings.patch_embedding.weight", "model.visual.proj_in.weight", "model.visual.proj_out.weight"]
        for n in mm:
            t[n] = self._multi_modal_mm_weight_rearrange(t[n], self.vision_MM_K, self.vision_MM_N)

        print(f"[INFO] vision: {n_layers} layers, {len(t)} tensors")
        self.q4nx_tensors = t
        self._export_q4nx_tensors(q4nx_path, filename="vision_weight.q4nx")

    # ---- low-bit sources (see the class docstring)
    def _spill_tensor(self, name, t):
        if not self._spill or getattr(t, "_spilled", False):     # already file-backed (_chunked): writing the same
            return t                                             # path again would truncate it first
        os.makedirs(self._spill, exist_ok=True)
        a = t.contiguous().view(torch.uint8).numpy() if t.dtype == torch.bfloat16 else t.contiguous().numpy()
        path = os.path.join(self._spill, name.replace("/", "_") + ".bin")
        mm = np.memmap(path, dtype=a.dtype, mode="w+", shape=a.shape)
        mm[...] = a
        mm.flush()
        out = torch.from_numpy(np.memmap(path, dtype=a.dtype, mode="r+", shape=a.shape))
        out = out.view(torch.bfloat16) if t.dtype == torch.bfloat16 else out
        out._spilled = True
        return out

    def _chunked(self, name, gguf_tensor, scale, pack, chunk_rows=2304):
        """Decode rows chunk by chunk (with an optional per-expert scale), pack each chunk with pack(w_float) and write it
        into one memory-mapped output: whole tensors in float32 do not fit in 14 GB."""
        cols = int(gguf_tensor.shape[0])
        raw = np.asarray(gguf_tensor.data)
        raw = raw.reshape(-1, raw.shape[-1])
        rows = raw.shape[0]
        s = None if scale is None else np.asarray(scale.data, np.float32).reshape(-1)
        rows_per_expert = rows // len(s) if s is not None else None
        out = None
        if not self._spill:
            self._spill = tempfile.mkdtemp(prefix="inkling2-")
        os.makedirs(self._spill, exist_ok=True)
        path = os.path.join(self._spill, name.replace("/", "_") + ".bin")
        for r0 in range(0, rows, chunk_rows):
            r1 = min(rows, r0 + chunk_rows)
            w = dequantize(raw[r0:r1], gguf_tensor.tensor_type).astype(np.float32).reshape(r1 - r0, cols)
            if s is not None:
                w *= s[np.arange(r0, r1) // rows_per_expert][:, None]
            p = pack(w).contiguous().numpy()
            if out is None:
                per_rb = p.shape[1:]
                out = np.memmap(path, dtype=p.dtype, mode="w+", shape=(rows // 32, *per_rb))
            out[r0 // 32:r0 // 32 + p.shape[0]] = p
        out.flush()
        t = torch.from_numpy(np.memmap(path, dtype=out.dtype, mode="r+", shape=out.shape))
        t._spilled = True
        return t

    def _raw_tiles(self, gguf_tensor, block_bytes, pad_blocks):
        """[rows, cols] of raw GGUF blocks -> int8 [rows / 32, cols_padded / 256, 32 rows x (256 / block) blocks]: each
        32-row x 256-column tile is the 32 rows' blocks for those columns, row after row (decode_block's iq2xxs / q20)."""
        raw = np.asarray(gguf_tensor.data).reshape(-1, np.asarray(gguf_tensor.data).shape[-1])   # [rows, bytes per row]
        rows = raw.shape[0]
        if pad_blocks:
            pad = np.zeros((rows, pad_blocks * block_bytes), np.uint8)
            raw = np.concatenate([raw, pad], axis=1)
        per_tile = 256 // (256 if block_bytes == _IQ2_XXS_BYTES else 64)   # GGUF blocks per 256 columns
        nb = raw.shape[1] // block_bytes
        t = raw.reshape(rows // 32, 32, nb // per_tile, per_tile * block_bytes).transpose(0, 2, 1, 3)
        return torch.from_numpy(np.ascontiguousarray(t).reshape(rows // 32, nb // per_tile, -1).view(np.int8))

    def _q4k_from_float(self, w, cols, name):
        if not hasattr(self, "ggml"):
            self.ggml = _load_ggml(None)
        padded = -(-cols // Q4_K_BLOCK) * Q4_K_BLOCK
        src = np.zeros((w.shape[0], padded), np.float32)
        src[:, :cols] = w
        raw = np.empty(src.size // Q4_K_BLOCK * Q4_K_BYTES, dtype=np.uint8)
        got = self.ggml.ggml_quantize_chunk(GGML_TYPE_Q4_K, src.ctypes.data, raw.ctypes.data, 0, src.shape[0], padded, None)
        assert got == raw.size, (got, raw.size)
        t, u, q = GGUFTensor.unpack_q4_k(raw, padded)
        return self._pack(t, u, q, tensor_type=GGMLQuantizationType.Q4_K)

    def convert(self, q4nx_path: str, weights_type: str = 'language'):
        if weights_type == 'vision':
            return self._convert_vision(q4nx_path)
        if weights_type != 'language':
            raise ValueError(f"Unsupported weights_type: {weights_type} for inkling2_loop")
        if not self._has_lm_head():
            raise ValueError("inkling2_loop GGUF has no output.weight; Inkling-2 does not tie embeddings")

        self.q4nx_tensors = {}
        skipped = []
        # Low-bit and mixed sources: see the class docstring.
        self._spill = os.environ.get("INKLING2_SPILL")
        scales = {t.name[:-len(".scale")]: t for t in self.gguf_tensors.values() if t.name.endswith("_exps.scale")}
        for gguf_tensor in self.gguf_tensors.values():
            if gguf_tensor.name.endswith("_exps.scale"):
                continue
            if gguf_tensor.name not in self.forward_name_map:
                skipped.append(gguf_tensor.name)
                continue
            src_t = gguf_tensor.tensor_type
            q4nx_name = self.forward_name_map[gguf_tensor.name]
            target = self.tensor_q4nx_type_map[gguf_tensor.name]
            base = gguf_tensor.name[:-len(".weight")] if gguf_tensor.name.endswith(".weight") else gguf_tensor.name
            ext = None
            if gguf_tensor.name.endswith("ffn_gate_up_exps.weight") and src_t == GGMLQuantizationType.IQ2_XXS:
                ext = self._raw_tiles(gguf_tensor, _IQ2_XXS_BYTES, pad_blocks=0)
            elif gguf_tensor.name.endswith("ffn_down_exps.weight") and _Q2_0 is not None and src_t == _Q2_0:
                ext = self._raw_tiles(gguf_tensor, _Q2_0_BYTES, pad_blocks=2)   # 1152 -> 1280 (FF_PAD): 2 zero Q2_0 blocks
            elif (gguf_tensor.name.endswith("ffn_down_exps.weight") and src_t != GGMLQuantizationType.BF16) or \
                    (target == GGMLQuantizationType.Q4_K and src_t != target):
                cols = int(gguf_tensor.shape[0])
                ext = self._chunked(q4nx_name, gguf_tensor, scales.get(base),
                                    lambda w, c=cols, n=gguf_tensor.name: self._q4k_from_float(w, c, n))
            elif target == GGMLQuantizationType.Q8_0 and src_t != target:
                cols = int(gguf_tensor.shape[0])
                def q8pack(w, c=cols, n=gguf_tensor.name):
                    q8 = gguf_quants.quantize(w, GGMLQuantizationType.Q8_0)
                    return self._pack_quantized(GGUFTensor(n, (c, w.shape[0]), q8, GGMLQuantizationType.Q8_0), target)
                ext = self._chunked(q4nx_name, gguf_tensor, None, q8pack, chunk_rows=4096)
            if ext is not None:
                print(f"[INFO] {gguf_tensor.name}: {src_t.name} -> {tuple(ext.shape)} {ext.dtype}")
                self.q4nx_tensors[q4nx_name] = self._spill_tensor(q4nx_name, ext)
                continue

            print(f"Processing tensor: {gguf_tensor.name} with type "
                  f"{gguf_tensor.tensor_type.name} -> {q4nx_name} with dtype {target.name}")

            if gguf_tensor.name.endswith("ffn_down_exps.weight"):
                packed = self._pack_padded_q4k(gguf_tensor)
            elif target in self._QUANTIZED:
                packed = self._pack_quantized(gguf_tensor, target)
            else:
                w = torch.from_numpy(dequantize(gguf_tensor.data, gguf_tensor.tensor_type))
                dtype = torch.float32 if target == GGMLQuantizationType.F32 else torch.bfloat16
                packed = w.to(dtype).contiguous()

            self.q4nx_tensors[q4nx_name] = self._spill_tensor(q4nx_name, packed)

        # Every GGUF tensor is used by the forward pass: an unmapped one is a config bug.
        if skipped:
            raise RuntimeError(f"{len(skipped)} GGUF tensors have no mapping, e.g. {skipped[:5]}")

        self._export_q4nx_tensors(q4nx_path)
        self._extract_tokenizer_json(q4nx_path)
