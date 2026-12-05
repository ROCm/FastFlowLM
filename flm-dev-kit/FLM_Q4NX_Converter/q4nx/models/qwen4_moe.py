# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import gc
import json
import os
import struct

import numpy as np
from ..model_converter import __Q4NX_Converter
from ..constants import ModelArch
from ..gguf_tensor import GGUFTensor
from ..utils import create_dir_if_not_exists
from gguf import GGUFReader, dequantize, GGMLQuantizationType
from einops import rearrange, repeat
from safetensors import safe_open
import torch


_TORCH_TO_ST_DTYPE = {
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
}


class _StreamingSafetensorsWriter:
    """Low-RAM streaming safetensors writer (< 128 MiB RSS regardless of model size).

    Streams each tensor's raw bytes sequentially into `<out_path>.body` as soon as it is
    produced so tensors never accumulate in RAM, then assembles the final `<out_path>`
    with the standard safetensors header and removes the temporary body file.
    """

    def __init__(self, out_path: str, chunk_bytes: int = 64 * 1024 * 1024):
        self.out_path = out_path
        self.body_path = out_path + ".body"
        self.chunk_bytes = chunk_bytes
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        self._body = open(self.body_path, "wb")
        self._body_fd = self._body.fileno()
        self._offset = 0
        self._last_advise_off = 0
        self._entries: dict[str, dict] = {}

    def _advise_dontneed(self, fd: int, off: int, length: int):
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(fd, off, length, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

    def _write_bytes_chunked(self, raw_u8: np.ndarray):
        flat = raw_u8.reshape(-1)
        nbytes = int(flat.nbytes)
        for pos in range(0, nbytes, self.chunk_bytes):
            end = min(nbytes, pos + self.chunk_bytes)
            chunk = np.ascontiguousarray(flat[pos:end])
            self._body.write(memoryview(chunk))
        self._offset += nbytes
        if self._offset - self._last_advise_off >= 256 * 1024 * 1024:
            self._body.flush()
            self._advise_dontneed(self._body_fd, self._last_advise_off, self._offset - self._last_advise_off)
            self._last_advise_off = self._offset

    @staticmethod
    def _tensor_to_u8(tensor: torch.Tensor) -> tuple[str, list[int], np.ndarray]:
        st_dtype = _TORCH_TO_ST_DTYPE.get(tensor.dtype)
        if st_dtype is None:
            raise ValueError(f"Unsupported torch dtype for streaming safetensors: {tensor.dtype}")
        t = tensor.detach().contiguous()
        shape = list(t.shape)
        raw_u8 = t.view(torch.uint8).numpy()
        return st_dtype, shape, raw_u8

    def write_tensor(self, name: str, tensor: torch.Tensor):
        st_dtype, shape, raw_u8 = self._tensor_to_u8(tensor)
        start = self._offset
        self._write_bytes_chunked(raw_u8)
        self._entries[name] = {
            "dtype": st_dtype,
            "shape": shape,
            "data_offsets": [start, self._offset],
        }

    def write_tensor_chunks(self, name: str, st_dtype: str, final_shape: list[int], chunk_iter):
        """Stream a large tensor made of contiguous chunks along dim 0 without concatenating in RAM."""
        start = self._offset
        for chunk in chunk_iter:
            c_dtype, _, raw_u8 = self._tensor_to_u8(chunk)
            assert c_dtype == st_dtype, f"Chunk dtype mismatch: {c_dtype} vs {st_dtype}"
            self._write_bytes_chunked(raw_u8)
        self._entries[name] = {
            "dtype": st_dtype,
            "shape": final_shape,
            "data_offsets": [start, self._offset],
        }

    def finalize(self, metadata: dict | None = None):
        self._body.flush()
        self._body.close()

        header: dict = {}
        if metadata:
            header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
        for k in sorted(self._entries.keys()):
            header[k] = self._entries[k]

        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (-len(header_bytes)) % 8
        if pad:
            header_bytes += b" " * pad

        with open(self.out_path, "wb") as out_f, open(self.body_path, "rb") as in_f:
            out_fd = out_f.fileno()
            in_fd = in_f.fileno()
            out_f.write(struct.pack("<Q", len(header_bytes)))
            out_f.write(header_bytes)
            copied = 0
            while True:
                buf = in_f.read(self.chunk_bytes)
                if not buf:
                    break
                out_f.write(buf)
                copied += len(buf)
                if copied % (256 * 1024 * 1024) == 0:
                    out_f.flush()
                    self._advise_dontneed(in_fd, 0, copied)
                    self._advise_dontneed(out_fd, 0, copied)
            out_f.flush()
            self._advise_dontneed(out_fd, 0, 0)

        try:
            os.remove(self.body_path)
        except OSError:
            pass


class QWEN4_A3B(__Q4NX_Converter, model_arch=ModelArch.QWEN4_A3B):
    """Q4NX converter for Qwen4-35B-A3B (llama.cpp GGUF arch: qwen4exp).

    Extends the Qwen3.5/3.6-MoE tensor packing with Qwen4-specific weights:
      - Hyper-Connections (attn_hyper_connection, mlp_hyper_connection, hyper_connection_mixer),
        supporting both fused `hc_{attn,ffn}_down_inject.weight` and separate
        `hc_{attn,ffn}_down.weight` / `hc_{attn,ffn}_inject.weight` GGUF tensors.
      - Fused linear-attention tensors `attn_qkv_gate.weight` (`[attn_qkv | attn_gate]`) and
        `ssm_beta_alpha.weight` (`[ssm_beta | ssm_alpha]`) emitted by llama.cpp `qwen4exp`.
      - QSA Indexer (`self_attn.indexer.{q_proj,k_proj,q_layernorm,k_layernorm}`).
      - Per-Layer N-gram Embedding (PLE) projections + mmap-friendly raw row-wise n-gram table
        (`per_layer_token_embd.weight` -> `model.ple.ngram_embedding.weight`).
      - Uniform FLM Q4_K (4736 B / 32x256 block) packing for all NPU-accelerated layer
        projections (even when the source GGUF stores them as Q8_0 or Q6_K) while keeping
        `lm_head.weight` in Q8_0 (8704 B / 32x256 block) for `lm_head.xclbin`.
      - Low-RAM streaming output (< 1 GiB RSS) for full 35B models.
    """

    PLE_STREAM_THRESHOLD_BYTES = 64 * 1024 * 1024  # 64 MiB
    STREAM_MODEL_TENSOR_THRESHOLD = 50  # Use disk-streaming writer for full models

    def __init__(self, gguf_reader: GGUFReader):
        print("[INFO] Using QWEN4_A3B converter")
        self.gguf_reader = gguf_reader
        self.gguf_tensors = {}
        self._stream_writer: _StreamingSafetensorsWriter | None = None
        self.initialize()

    def initialize(self):
        super().initialize()

    def _emit_tensor(self, name: str, tensor: torch.Tensor):
        if self._stream_writer is not None:
            self._stream_writer.write_tensor(name, tensor)
        else:
            self.q4nx_tensors[name] = tensor

    def _drop_gguf_page_cache(self):
        """Advise the kernel that mmap'd GGUF pages already read can be evicted immediately."""
        if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
            return
        data = getattr(self.gguf_reader, "data", None)
        mm = getattr(data, "_mmap", None)
        if mm is not None and hasattr(mm, "madvise"):
            import mmap as _mmap
            if hasattr(_mmap, "MADV_DONTNEED"):
                try:
                    mm.madvise(_mmap.MADV_DONTNEED)
                except OSError:
                    pass

    def _get_arch_prefix(self) -> str:
        arch_field = self.gguf_reader.fields.get("general.architecture")
        if arch_field is not None:
            return arch_field.contents()
        return "qwen4exp"

    def _get_meta(self, suffixes, default: int) -> int:
        """Read an integer GGUF metadata field across architecture prefixes and key aliases."""
        if isinstance(suffixes, str):
            suffixes = (suffixes,)
        prefix = self._get_arch_prefix()
        for suffix in suffixes:
            for key in (f"{prefix}.{suffix}", f"qwen4exp.{suffix}", f"qwen35moe.{suffix}"):
                if key in self.gguf_reader.fields:
                    return int(self.gguf_reader.fields[key].contents())
        return default

    def _is_full_attention_layer(self, layer_id: int) -> bool:
        """Identify QSA full-attention layers vs Gated DeltaNet linear-attention layers."""
        if f"blk.{layer_id}.indexer.q_proj.weight" in self.gguf_tensors:
            return True
        return super()._is_full_attention_layer(layer_id)

    def _is_host_bf16_tensor(self, new_name: str) -> bool:
        return (
            "norm.weight" in new_name
            or "layernorm.weight" in new_name
            or "hyper_connection" in new_name
            or ".indexer." in new_name
            or (".ple." in new_name and not new_name.endswith("ngram_embedding.weight"))
            or "shared_expert_gate.weight" in new_name
        )

    @staticmethod
    def _quantize_f32_to_q4k_parts(w_f32: np.ndarray):
        """Quantize a 2D float32 weight [rows, cols] into FLM Q4_K (t, u, q) components."""
        w_f32 = np.ascontiguousarray(w_f32, dtype=np.float32)
        rows, cols = w_f32.shape
        grp = w_f32.reshape(rows, cols // 32, 32)
        lo = np.minimum(grp.min(axis=-1), np.float32(0.0))
        hi = np.maximum(grp.max(axis=-1), np.float32(0.0))
        u = (-lo).astype(np.float32)
        t = ((hi - lo) / np.float32(15.0)).astype(np.float32)
        safe_t = np.where(t > np.float32(0.0), t, np.float32(1.0))
        inv_t = np.where(t > np.float32(0.0), np.float32(1.0) / safe_t, np.float32(0.0))
        q = np.clip(np.rint((grp + u[..., None]) * inv_t[..., None]), np.float32(0.0), np.float32(15.0))
        q = np.ascontiguousarray(q.reshape(rows, cols), dtype=np.float32)
        return torch.from_numpy(t), torch.from_numpy(u), torch.from_numpy(q)

    def _unpack_for_target(self, gguf_tensor: GGUFTensor, desired_dtype: GGMLQuantizationType):
        cols = int(gguf_tensor.shape[0])
        if desired_dtype == GGMLQuantizationType.Q4_K and cols % 256 == 0 and cols > 0:
            if gguf_tensor.tensor_type == GGMLQuantizationType.Q4_K:
                return gguf_tensor.unpack_q4_k(gguf_tensor.data, cols), GGMLQuantizationType.Q4_K
            w = dequantize(gguf_tensor.data, gguf_tensor.tensor_type).reshape(-1, cols)
            return self._quantize_f32_to_q4k_parts(w), GGMLQuantizationType.Q4_K
        actual_dtype = gguf_tensor.get_used_quantization_type(desired_dtype)
        return gguf_tensor.unpack(desired_dtype), actual_dtype

    def _emit_q4k_chunked_3d(self, new_name: str, gguf_tensor: GGUFTensor, chunk_experts: int = 16):
        """Pack a 3D MoE expert tensor `[num_experts, out_dim, in_dim]` to FLM Q4_K in low-RAM chunks."""
        cols = int(gguf_tensor.shape[0])
        out_dim = int(gguf_tensor.shape[1])
        num_experts = int(gguf_tensor.data.shape[0])
        total_row_blks = (num_experts * out_dim) // self.row_block_size
        col_blks = cols // self.col_block_size
        final_shape = [total_row_blks, col_blks, 4736] if self.keep_block_in_2D else [total_row_blks * col_blks, 4736]

        def _gen():
            for e0 in range(0, num_experts, chunk_experts):
                e1 = min(num_experts, e0 + chunk_experts)
                sub = gguf_tensor.data[e0:e1]
                if gguf_tensor.tensor_type == GGMLQuantizationType.Q4_K:
                    t, u, q = GGUFTensor.unpack_q4_k(sub, cols)
                else:
                    w = dequantize(sub, gguf_tensor.tensor_type).reshape(-1, cols)
                    t, u, q = self._quantize_f32_to_q4k_parts(w)
                yield self._pack_q4k(t, u, q)

        if self._stream_writer is not None:
            self._stream_writer.write_tensor_chunks(new_name, "I8", final_shape, _gen())
        else:
            self.q4nx_tensors[new_name] = torch.cat(list(_gen()), dim=0).contiguous()

    def _emit_token_embedding_chunked(self, new_name: str, gguf_tensor: GGUFTensor, chunk_rows: int = 16384):
        """Stream-dequantize `token_embd.weight` to BF16 in small row chunks (< 150 MiB peak)."""
        cols = int(gguf_tensor.shape[0])
        rows = int(gguf_tensor.data.shape[0])
        ext = self._load_bf16_embedding(rows, cols)
        if ext is not None:
            self._emit_tensor(new_name, ext)
            return

        if self._stream_writer is not None and rows > chunk_rows:
            def _gen():
                for r0 in range(0, rows, chunk_rows):
                    r1 = min(rows, r0 + chunk_rows)
                    w = dequantize(gguf_tensor.data[r0:r1], gguf_tensor.tensor_type)
                    yield torch.from_numpy(np.ascontiguousarray(w)).to(torch.bfloat16)

            self._stream_writer.write_tensor_chunks(new_name, "BF16", [rows, cols], _gen())
        else:
            w = dequantize(gguf_tensor.data, gguf_tensor.tensor_type)
            w_t = torch.from_numpy(np.ascontiguousarray(w)).to(torch.bfloat16)
            if w_t.ndim == 2 and w_t.shape[1] % 32 == 0:
                self._report_embedding_fidelity(w_t, gguf_tensor.tensor_type)
            self._emit_tensor(new_name, w_t)

    def _emit_lm_head_chunked(self, new_name: str, gguf_tensor: GGUFTensor, desired_dtype: GGMLQuantizationType, chunk_rows: int = 16384):
        """Stream-pack `lm_head.weight` (Q8_0) in row chunks divisible by 32 (< 200 MiB peak)."""
        cols = int(gguf_tensor.shape[0])
        rows = int(gguf_tensor.data.shape[0])
        if (
            self._stream_writer is not None
            and desired_dtype == GGMLQuantizationType.Q8_0
            and gguf_tensor.tensor_type == GGMLQuantizationType.Q8_0
            and rows > chunk_rows
            and rows % self.row_block_size == 0
        ):
            total_rb = rows // self.row_block_size
            col_blks = (cols + self.col_block_size - 1) // self.col_block_size
            final_shape = [total_rb, col_blks, 8704] if self.keep_block_in_2D else [total_rb * col_blks, 8704]

            def _gen():
                for r0 in range(0, rows, chunk_rows):
                    r1 = min(rows, r0 + chunk_rows)
                    d, _, qw = GGUFTensor.unpack_q8_0(gguf_tensor.data[r0:r1], cols)
                    yield self._pack_q8nx(d, None, qw)

            self._stream_writer.write_tensor_chunks(new_name, "I8", final_shape, _gen())
            return

        unpacked, target_dtype = self._unpack_for_target(gguf_tensor, desired_dtype)
        self._emit_tensor(new_name, self._pack(*unpacked, tensor_type=target_dtype))

    @staticmethod
    def _extract_raw_ngram_tensor(data, shape, tensor_type: GGMLQuantizationType):
        """Return (tensor, metadata_dict) preserving row-wise layout for mmap lookup."""
        meta = {
            "ple_ngram_ggml_type": tensor_type.name,
            "ple_ngram_shape": str(list(shape)),
        }
        if tensor_type == GGMLQuantizationType.BF16:
            raw_u16 = data.view("uint16").copy()
            t = torch.from_numpy(raw_u16).view(torch.bfloat16).contiguous()
            return t, meta
        raw_u8 = data.view("uint8").copy()
        return torch.from_numpy(raw_u8).contiguous(), meta

    @staticmethod
    def _existing_ple_matches(out_path: str, expected_nbytes: int, expected_type: str) -> bool:
        if not os.path.isfile(out_path) or os.path.getsize(out_path) < expected_nbytes:
            return False
        try:
            with safe_open(out_path, framework="numpy") as sf:
                meta = sf.metadata() or {}
                if meta.get("ple_ngram_ggml_type") != expected_type:
                    return False
                if "model.ple.ngram_embedding.weight" not in sf.keys():
                    return False
                sl = sf.get_slice("model.ple.ngram_embedding.weight")
                shape = sl.get_shape()
                dtype = sl.get_dtype()
                elem_bytes = 2 if dtype == "BF16" else 1
                total = elem_bytes
                for dim in shape:
                    total *= int(dim)
                return total == expected_nbytes
        except Exception:
            return False

    @staticmethod
    def _stream_raw_ngram_safetensors(
        out_path: str,
        data: np.ndarray,
        shape,
        tensor_type: GGMLQuantizationType,
        chunk_bytes: int = 64 * 1024 * 1024,
    ) -> dict:
        """Stream raw row-wise n-gram bytes straight to a safetensors file using <= 64 MiB RAM."""
        meta = {
            "ple_ngram_ggml_type": tensor_type.name,
            "ple_ngram_shape": str(list(shape)),
        }
        raw_u8 = data.view(np.uint8)
        nbytes = int(raw_u8.nbytes)
        if QWEN4_A3B._existing_ple_matches(out_path, nbytes, tensor_type.name):
            print(f"[INFO] Reusing verified existing {out_path} ({nbytes / (1024**3):.2f} GiB)")
            return meta

        if tensor_type == GGMLQuantizationType.BF16:
            st_dtype = "BF16"
            st_shape = list(data.view(np.uint16).shape)
        else:
            st_dtype = "U8"
            st_shape = list(raw_u8.shape)

        header = {
            "__metadata__": meta,
            "model.ple.ngram_embedding.weight": {
                "dtype": st_dtype,
                "shape": st_shape,
                "data_offsets": [0, nbytes],
            },
        }
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (-len(header_bytes)) % 8
        if pad:
            header_bytes += b" " * pad

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        flat = raw_u8.reshape(-1)
        with open(out_path, "wb") as f:
            fd = f.fileno()
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            for off in range(0, nbytes, chunk_bytes):
                end = min(nbytes, off + chunk_bytes)
                chunk = np.ascontiguousarray(flat[off:end])
                f.write(memoryview(chunk))
                if end % (256 * 1024 * 1024) == 0 and hasattr(os, "posix_fadvise"):
                    f.flush()
                    try:
                        os.posix_fadvise(fd, 0, end, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
        return meta

    def _convert_sidecar_ngram_gguf(self, q4nx_path: str):
        """Convert an external sidecar GGUF containing `per_layer_token_embd.weight` into `ple_ngram.q4nx`."""
        if not self.ngram_gguf_path:
            return
        print(f"[INFO] Reading sidecar PLE n-gram GGUF from {self.ngram_gguf_path}...")
        ngram_reader = GGUFReader(self.ngram_gguf_path)
        target = None
        for tensor in ngram_reader.tensors:
            if tensor.name == "per_layer_token_embd.weight" or "per_layer_token_embd" in tensor.name:
                target = tensor
                break
        if target is None:
            raise KeyError(
                f"No per_layer_token_embd.weight tensor found in sidecar GGUF {self.ngram_gguf_path}"
            )
        create_dir_if_not_exists(q4nx_path)
        out_path = os.path.join(q4nx_path, "ple_ngram.q4nx")
        print(
            f"[INFO] Streaming sidecar PLE n-gram table {target.name} ({target.tensor_type.name}, "
            f"bytes={target.data.nbytes}) -> {out_path}"
        )
        meta = self._stream_raw_ngram_safetensors(
            out_path, target.data, tuple(target.shape.tolist()), target.tensor_type
        )
        self.q4nx_metadata.update(meta)
        self.q4nx_metadata["ple_ngram_external"] = "ple_ngram.q4nx"

    @staticmethod
    def _reorder_linear_v_rows(unpacked, qk_dim: int, ssm_state_size: int, v_ratio: int):
        if len(unpacked) == 3:
            d, m, qw = unpacked
            split_at = qk_dim if qk_dim < d.shape[0] else d.shape[0] // 2
            d0, d1 = d[:split_at], d[split_at:]
            m0, m1 = m[:split_at], m[split_at:]
            qw0, qw1 = qw[:split_at], qw[split_at:]
            d1 = rearrange(d1, "(q g p) c -> (g q p) c", p=ssm_state_size, q=v_ratio).contiguous()
            m1 = rearrange(m1, "(q g p) c -> (g q p) c", p=ssm_state_size, q=v_ratio).contiguous()
            qw1 = rearrange(qw1, "(q g p) c -> (g q p) c", p=ssm_state_size, q=v_ratio).contiguous()
            return (
                torch.cat([d0, d1], dim=0).contiguous(),
                torch.cat([m0, m1], dim=0).contiguous(),
                torch.cat([qw0, qw1], dim=0).contiguous(),
            )
        w = unpacked[0]
        split_at = qk_dim if qk_dim < w.shape[0] else w.shape[0] // 2
        w0, w1 = w[:split_at], w[split_at:]
        w1 = rearrange(w1, "(q g p) c -> (g q p) c", p=ssm_state_size, q=v_ratio).contiguous()
        return (torch.cat([w0, w1], dim=0).contiguous(),)

    @staticmethod
    def _reorder_linear_gate_rows(unpacked, ssm_state_size: int, v_ratio: int):
        if len(unpacked) == 3:
            d, m, qw = unpacked
            d = rearrange(d, "(q g p) c -> (g q p) c", p=ssm_state_size, q=v_ratio).contiguous()
            m = rearrange(m, "(q g p) c -> (g q p) c", p=ssm_state_size, q=v_ratio).contiguous()
            qw = rearrange(qw, "(q g p) c -> (g q p) c", p=ssm_state_size, q=v_ratio).contiguous()
            return (d, m, qw)
        w = rearrange(unpacked[0], "(q g p) c -> (g q p) c", p=ssm_state_size, q=v_ratio).contiguous()
        return (w,)

    def convert(self, q4nx_path: str, weights_type: str = "language"):
        print("[INFO] Converting Qwen4-35B-A3B!")
        self.q4nx_tensors = {}
        self.q4nx_metadata = dict(getattr(self, "q4nx_metadata", None) or {})
        self._stream_writer = None

        if weights_type == "language":
            # llama.cpp qwen4exp GGUFs bake +1.0 into all (1 + w) RMSNorms and store -exp(A_log) in ssm_a
            self.q4nx_metadata["rms_norm_already_plus_one"] = "true"
            self.q4nx_metadata["ssm_a_is_neg_exp"] = "true"

            # Preserve exact checkpoint PLE hash constants from GGUF metadata (trained seed may differ from default 42)
            prefix = self._get_arch_prefix()
            for gguf_suffix, meta_key in (
                ("ple.layer_multipliers", "ple_layer_multipliers"),
                ("ple.head_offsets", "ple_head_offsets"),
                ("ple.head_vocab_sizes", "ple_head_vocab_sizes"),
            ):
                for key in (f"{prefix}.{gguf_suffix}", f"qwen4exp.{gguf_suffix}"):
                    if key in self.gguf_reader.fields:
                        vals = [int(x) for x in self.gguf_reader.fields[key].contents()]
                        self.q4nx_metadata[meta_key] = json.dumps(vals)
                        break

            self._drop_mtp_tensors()

            use_streaming = len(self.gguf_tensors) > self.STREAM_MODEL_TENSOR_THRESHOLD
            if use_streaming:
                create_dir_if_not_exists(q4nx_path)
                out_file = os.path.join(q4nx_path, "model.q4nx")
                print(f"[INFO] Using low-RAM streaming safetensors writer -> {out_file}")
                self._stream_writer = _StreamingSafetensorsWriter(out_file)

            if not self._has_lm_head():
                print("[INFO] Model does not have a lm_head, using embedding weights as lm_head")
                self._emit_lm_head_chunked("lm_head.weight", self.gguf_tensors["token_embd.weight"], GGMLQuantizationType.Q8_0)

            attn_val_len = self._get_meta(("attention.value_length", "attention.key_length"), 256)
            ssm_state_size = self._get_meta("ssm.state_size", 128)
            ssm_group_count = self._get_meta("ssm.group_count", 16)
            ssm_time_step_rank = self._get_meta("ssm.time_step_rank", 32)
            v_ratio = max(1, ssm_time_step_rank // max(ssm_group_count, 1))
            reorder_linear_required = v_ratio > 1
            qk_dim = 2 * ssm_group_count * ssm_state_size
            v_dim = ssm_time_step_rank * ssm_state_size
            qkv_dim = qk_dim + v_dim

            hc_count = self._get_meta("hyper_connection.count", 4)
            hc_lowrank = self._get_meta(("hyper_connection.low_rank", "hyper_connection.lowrank"), 256)

            last_layer_seen = -1
            for _, gguf_tensor in self.gguf_tensors.items():
                if gguf_tensor.name not in self.forward_name_map:
                    print(f"[WARN] No name mapping for {gguf_tensor.name}, skipping")
                    continue

                new_name = self.forward_name_map[gguf_tensor.name]
                desired_dtype = self.tensor_q4nx_type_map[gguf_tensor.name]
                target_dtype = (
                    GGMLQuantizationType.Q4_K
                    if (desired_dtype == GGMLQuantizationType.Q4_K and int(gguf_tensor.shape[0]) % 256 == 0)
                    else gguf_tensor.get_used_quantization_type(desired_dtype)
                )
                print(
                    f"Processing tensor: {gguf_tensor.name} ({gguf_tensor.tensor_type.name}) "
                    f"-> {new_name} ({target_dtype.name})"
                )

                # Periodically drop mmap read-ahead pages when advancing layers
                if "model.layer." in new_name:
                    cur_layer = int(new_name.split("model.layer.")[1].split(".")[0])
                    if cur_layer != last_layer_seen:
                        if last_layer_seen >= 0 and use_streaming:
                            self._drop_gguf_page_cache()
                            gc.collect()
                        last_layer_seen = cur_layer

                # Token embedding: BF16 row-wise (mappable via mapped_file)
                if "token_embd.weight" == gguf_tensor.name:
                    self._emit_token_embedding_chunked(new_name, gguf_tensor)
                    continue

                # LM head: Q8_0 (chunked for low RAM)
                if new_name == "lm_head.weight":
                    self._emit_lm_head_chunked(new_name, gguf_tensor, desired_dtype)
                    continue

                # Massive PLE N-gram table: preserve raw bytes row-wise for zero-copy mmap lookup.
                if "per_layer_token_embd.weight" == gguf_tensor.name:
                    if gguf_tensor.data.nbytes > self.PLE_STREAM_THRESHOLD_BYTES:
                        create_dir_if_not_exists(q4nx_path)
                        ple_out = os.path.join(q4nx_path, "ple_ngram.q4nx")
                        print(
                            f"[INFO] Streaming PLE n-gram table ({gguf_tensor.tensor_type.name}, "
                            f"{gguf_tensor.data.nbytes / (1024**3):.2f} GiB) -> {ple_out}"
                        )
                        ngram_meta = self._stream_raw_ngram_safetensors(
                            ple_out, gguf_tensor.data, gguf_tensor.shape, gguf_tensor.tensor_type
                        )
                        self.q4nx_metadata.update(ngram_meta)
                        self.q4nx_metadata["ple_ngram_external"] = "ple_ngram.q4nx"
                        if use_streaming:
                            self._drop_gguf_page_cache()
                    else:
                        raw_t, ngram_meta = self._extract_raw_ngram_tensor(
                            gguf_tensor.data, gguf_tensor.shape, gguf_tensor.tensor_type
                        )
                        self._emit_tensor(new_name, raw_t)
                        self.q4nx_metadata.update(ngram_meta)
                    continue

                # Fused [hc_*_down | hc_*_inject] from llama.cpp -> split into separate tensors
                if new_name.endswith(".down_inject.weight"):
                    w = dequantize(gguf_tensor.data, gguf_tensor.tensor_type)
                    w = torch.from_numpy(np.ascontiguousarray(w)).to(torch.bfloat16)
                    split_rank = hc_lowrank
                    if w.shape[0] != split_rank + hc_count:
                        if w.shape[0] > hc_count:
                            split_rank = w.shape[0] - hc_count
                            print(
                                f"[INFO] Inferred hc_lowrank={split_rank} from fused {gguf_tensor.name} "
                                f"shape {tuple(w.shape)} (hc_count={hc_count})"
                            )
                        else:
                            raise ValueError(
                                f"Cannot split {gguf_tensor.name} of shape {tuple(w.shape)} "
                                f"into hc_lowrank={hc_lowrank} + hc_count={hc_count}"
                            )
                    base = new_name[: -len(".down_inject.weight")]
                    self._emit_tensor(f"{base}.input_mix_weight_down.weight", w[:split_rank].contiguous())
                    self._emit_tensor(f"{base}.block_inject_weight.weight", w[split_rank:].contiguous())
                    continue

                # Fused [ssm_beta | ssm_alpha] from llama.cpp -> split into separate column-major BF16 tensors
                if new_name.endswith(".ssm_beta_alpha_proj.weight"):
                    w = dequantize(gguf_tensor.data, gguf_tensor.tensor_type)
                    w = torch.from_numpy(np.ascontiguousarray(w)).to(torch.bfloat16)
                    expected_rows = 2 * ssm_time_step_rank
                    split_rows = ssm_time_step_rank if w.shape[0] == expected_rows else w.shape[0] // 2
                    beta_w = w[:split_rows].contiguous()
                    alpha_w = w[split_rows:].contiguous()
                    if reorder_linear_required:
                        beta_w = rearrange(beta_w, "(q g) c -> (g q) c", q=v_ratio).contiguous()
                        alpha_w = rearrange(alpha_w, "(q g) c -> (g q) c", q=v_ratio).contiguous()
                    base = new_name[: -len(".ssm_beta_alpha_proj.weight")]
                    self._emit_tensor(f"{base}.ssm_beta_proj.weight", beta_w.clone().transpose(0, 1).contiguous())
                    self._emit_tensor(f"{base}.ssm_alpha_proj.weight", alpha_w.clone().transpose(0, 1).contiguous())
                    continue

                # Host-side BF16 tensors (norms, hyper-connections, QSA indexer, PLE projs/norms/conv, shared gate)
                if self._is_host_bf16_tensor(new_name):
                    w = dequantize(gguf_tensor.data, gguf_tensor.tensor_type)
                    t = torch.from_numpy(np.ascontiguousarray(w)).to(torch.bfloat16)
                    if ".ple.conv1d.weight" in new_name:
                        if t.ndim == 3 and t.shape[1] == 1:
                            t = t.squeeze(1).contiguous()
                        if t.ndim == 2 and t.shape[0] < t.shape[1]:
                            t = t.T.contiguous()
                    elif "shared_expert_gate.weight" in new_name and t.ndim == 2 and t.shape[0] == 1:
                        t = t.reshape(-1).contiguous()
                    self._emit_tensor(new_name, t)
                    continue

                if "moe_router.weight" in new_name:
                    w = dequantize(gguf_tensor.data, gguf_tensor.tensor_type)
                    t = torch.from_numpy(np.ascontiguousarray(w)).to(torch.bfloat16)
                    self._emit_tensor(new_name, t.clone().transpose(0, 1).contiguous())
                    continue

                layer_id = 0
                if "model.layer." in new_name:
                    layer_id = int(new_name.split("model.layer.")[1].split(".")[0])

                # Fused [attn_qkv | attn_gate] from llama.cpp -> split, reorder linear V/gate heads, pack Q4_K
                if new_name.endswith(".qkv_gate_proj.weight"):
                    unpacked, target_dtype = self._unpack_for_target(gguf_tensor, desired_dtype)
                    if len(unpacked) == 3:
                        d, m, qw = unpacked
                        total_r = d.shape[0]
                        split_r = qkv_dim if total_r == qkv_dim + v_dim else (total_r * 2) // 3
                        qkv_u = (d[:split_r].contiguous(), m[:split_r].contiguous(), qw[:split_r].contiguous())
                        gate_u = (d[split_r:].contiguous(), m[split_r:].contiguous(), qw[split_r:].contiguous())
                    else:
                        w = unpacked[0]
                        total_r = w.shape[0]
                        split_r = qkv_dim if total_r == qkv_dim + v_dim else (total_r * 2) // 3
                        qkv_u = (w[:split_r].contiguous(),)
                        gate_u = (w[split_r:].contiguous(),)
                    if reorder_linear_required:
                        qkv_u = self._reorder_linear_v_rows(qkv_u, qk_dim, ssm_state_size, v_ratio)
                        gate_u = self._reorder_linear_gate_rows(gate_u, ssm_state_size, v_ratio)
                    self._emit_tensor(
                        f"model.layer.{layer_id}.linear_attn.qkv_proj.weight",
                        self._pack(*qkv_u, tensor_type=target_dtype),
                    )
                    self._emit_tensor(
                        f"model.layer.{layer_id}.self_attn.gate_proj.weight",
                        self._pack(*gate_u, tensor_type=target_dtype),
                    )
                    continue

                # Chunked low-RAM Q4_K packing for large 3D MoE routed expert tensors
                if (
                    desired_dtype == GGMLQuantizationType.Q4_K
                    and "_exps_proj.weight" in new_name
                    and "share_" not in new_name
                    and gguf_tensor.data.ndim == 3
                    and int(gguf_tensor.shape[0]) % 256 == 0
                ):
                    self._emit_q4k_chunked_3d(new_name, gguf_tensor, chunk_experts=16)
                    continue

                unpacked, target_dtype = self._unpack_for_target(gguf_tensor, desired_dtype)

                if self._is_full_attention_layer(layer_id):
                    if "self_attn.q_proj" in new_name:
                        if len(unpacked) == 3:
                            d, m, qw = unpacked
                            d = rearrange(d, "(g p h) c -> (p g h) c", p=2, h=attn_val_len).contiguous()
                            m = rearrange(m, "(g p h) c -> (p g h) c", p=2, h=attn_val_len).contiguous()
                            qw = rearrange(qw, "(g p h) c -> (p g h) c", p=2, h=attn_val_len).contiguous()
                            unpacked = (d, m, qw)
                        else:
                            w = rearrange(unpacked[0], "(g p h) c -> (p g h) c", p=2, h=attn_val_len).contiguous()
                            unpacked = (w,)
                else:
                    if "self_attn.gate_proj" in new_name and reorder_linear_required:
                        unpacked = self._reorder_linear_gate_rows(unpacked, ssm_state_size, v_ratio)

                    if "qkv_proj" in new_name and reorder_linear_required:
                        unpacked = self._reorder_linear_v_rows(unpacked, qk_dim, ssm_state_size, v_ratio)

                    if "ssm_out_proj" in new_name and reorder_linear_required:
                        if len(unpacked) == 3:
                            d, m, qw = unpacked
                            dh_grp = ssm_state_size // 32
                            d = rearrange(d, "r (q g p) -> r (g q p)", p=dh_grp, q=v_ratio).contiguous()
                            m = rearrange(m, "r (q g p) -> r (g q p)", p=dh_grp, q=v_ratio).contiguous()
                            qw = rearrange(qw, "r (q g p) -> r (g q p)", p=dh_grp * 32, q=v_ratio).contiguous()
                            unpacked = (d, m, qw)
                        else:
                            w = rearrange(unpacked[0], "r (q g p) -> r (g q p)", p=ssm_state_size, q=v_ratio).contiguous()
                            unpacked = (w,)

                    if "ssm_alpha_proj" in new_name or "ssm_beta_proj" in new_name:
                        if len(unpacked) == 3:
                            d, m, qw = unpacked
                            w = gguf_tensor.dequantize()
                            if reorder_linear_required:
                                w = rearrange(w, "(q g) c -> (g q) c", q=v_ratio).contiguous()
                            bf16_name = new_name.replace("alpha_proj", "alpha_proj.bf16").replace(
                                "beta_proj", "beta_proj.bf16"
                            )
                            self._emit_tensor(bf16_name, w)
                            if reorder_linear_required:
                                d = rearrange(d, "(q g) c -> (g q) c", q=v_ratio).contiguous()
                                m = rearrange(m, "(q g) c -> (g q) c", q=v_ratio).contiguous()
                                qw = rearrange(qw, "(q g) c -> (g q) c", q=v_ratio).contiguous()
                            if d.shape[0] < 32 and 32 % d.shape[0] == 0:
                                rep = 32 // d.shape[0]
                                d = repeat(d, "d c -> (r d) c", r=rep).contiguous()
                                m = repeat(m, "d c -> (r d) c", r=rep).contiguous()
                                qw = repeat(qw, "d c -> (r d) c", r=rep).contiguous()
                            unpacked = (d, m, qw)
                        else:
                            w = unpacked[0].contiguous().to(torch.bfloat16)
                            if reorder_linear_required:
                                w = rearrange(w, "(q g) c -> (g q) c", q=v_ratio).contiguous()
                            self._emit_tensor(new_name, w.clone().transpose(0, 1).contiguous())
                            continue

                    if "ssm_conv1d" in new_name:
                        d = unpacked[0]
                        if reorder_linear_required:
                            split_at = qk_dim if qk_dim < d.shape[0] else d.shape[0] // 2
                            d0, d1 = d[:split_at], d[split_at:]
                            d1 = rearrange(d1, "(q g p) c -> (g q p) c", p=ssm_state_size, q=v_ratio).contiguous()
                            d = torch.cat([d0, d1], dim=0).contiguous()
                        self._emit_tensor(new_name, d.T.contiguous().to(torch.bfloat16))
                        continue

                    if gguf_tensor.name.endswith("ssm_a"):
                        val = unpacked[0].to(torch.float32).contiguous()
                        if reorder_linear_required:
                            val = rearrange(val, "(q g) -> (g q)", q=v_ratio).contiguous()
                        self._emit_tensor(new_name, val)
                        continue

                    if "ssm_dt" in gguf_tensor.name:
                        val = unpacked[0].to(torch.float32).contiguous()
                        if reorder_linear_required:
                            val = rearrange(val, "(q g) -> (g q)", q=v_ratio).contiguous()
                        self._emit_tensor(new_name, val)
                        continue

                self._emit_tensor(new_name, self._pack(*unpacked, tensor_type=target_dtype))

            self._convert_sidecar_ngram_gguf(q4nx_path)
            if not os.path.exists(os.path.join(q4nx_path, "tokenizer.json")):
                self._extract_tokenizer_json(q4nx_path)
            else:
                print(f"[INFO] Keeping existing Hugging Face tokenizer.json in {q4nx_path}")

            if self._stream_writer is not None:
                print(f"[INFO] Finalizing streaming Q4NX file {q4nx_path}/model.q4nx...")
                self._stream_writer.finalize(metadata=self.q4nx_metadata or None)
                self._stream_writer = None
                return

        elif weights_type == "vision":
            self._check_vision_source_is_bf16()
            for _, gguf_tensor in self.gguf_tensors.items():
                if gguf_tensor.name not in self.forward_name_map:
                    print(f"[WARN] No vision name mapping for {gguf_tensor.name}, skipping")
                    continue
                unpacked = gguf_tensor.unpack(GGMLQuantizationType.BF16)
                weights = unpacked[0].to(torch.bfloat16)
                new_name = self.forward_name_map[gguf_tensor.name]
                if (
                    new_name.endswith("fc2.weight")
                    or new_name.endswith("fc1.weight")
                    or new_name.endswith("attn.proj.weight")
                    or new_name.endswith("attn.qkv.weight")
                ):
                    weights = self.vision_mm_weight_rearrange(weights)
                self.q4nx_tensors[new_name] = weights

            if (
                "model.visual.patch_embed.proj.weight" in self.q4nx_tensors
                and "model.visual.patch_embed.proj.weight.1" in self.q4nx_tensors
            ):
                combined = torch.stack(
                    [
                        self.q4nx_tensors["model.visual.patch_embed.proj.weight"],
                        self.q4nx_tensors["model.visual.patch_embed.proj.weight.1"],
                    ],
                    dim=2,
                )
                del self.q4nx_tensors["model.visual.patch_embed.proj.weight"]
                del self.q4nx_tensors["model.visual.patch_embed.proj.weight.1"]
                self.q4nx_tensors["model.visual.patch_embed.proj.weight"] = combined
        else:
            raise ValueError(f"Unsupported weights_type: {weights_type} for Qwen4-35B-A3B")

        if not self.q4nx_metadata:
            self.q4nx_metadata = None
        self._export_q4nx_tensors(q4nx_path)
