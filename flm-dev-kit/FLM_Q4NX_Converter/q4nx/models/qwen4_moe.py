# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import os
import re

from ..model_converter import __Q4NX_Converter
from ..constants import ModelArch
from ..gguf_tensor import GGUFTensor
from .qwen35_moe import QWEN35_A3B

from gguf import GGUFReader, GGMLQuantizationType, dequantize
from einops import rearrange
import torch


class Qwen4_A3B(__Q4NX_Converter, model_arch=ModelArch.QWEN4_A3B):
    """Converter for the `qwen4exp` GGUF architecture (Qwen4-35B-A3B).

    The decoder is Qwen3.6-35B-A3B's (gated attention every 4th layer, gated
    delta-net elsewhere, 256 experts top-8 of width 512 plus a shared expert),
    so the Qwen3.6 q4nx names and row reorders are kept, with these changes:

    * llama.cpp merges tensors that read the same input. They are split here
      back into the Qwen3.6 tensors:
        attn_qkv_gate  [12288, 2048] -> linear_attn.qkv_proj (rows 0..8191)
                                        + self_attn.gate_proj (rows 8192..)
        ssm_beta_alpha [64, 2048]    -> ssm_beta_proj (rows 0..31)
                                        + ssm_alpha_proj (rows 32..63)
        hc_*_down_inject [260, 8192] -> hc_*.down (rows 0..255, Q8_0)
                                        + hc_*.inject (rows 256..259, F32)
    * No attn_norm / post_attention_norm / output_norm: every sublayer input
      and the head come from the 4-stream hyper-connection mixers (hc_attn,
      hc_ffn, hc_head). Their norm weights already include the +1.
    * Full-attention layers carry a sparse-attention indexer (4 x 128 q, one
      128 k) kept in BF16/F32 for the host.
    * Layer 1 carries the per-layer n-gram embedding block (ple.*). Its
      160M-row table is not copied into model.q4nx: it ships as its own file,
      and the hash constants and the table's location go into this file.
    * The MTP block (blk.40) is dropped.

    Tensor types are fixed per kind and checked, never silently re-quantized:

        routed experts                         Q4_K -> q4k blocks
        attention q/k/v/o, qkv_gate,
        beta_alpha, ssm_out, mHC down/up,
        shared expert, lm_head                 Q8_0 -> q8nx blocks
        token_embd                             any  -> BF16 (dequantized)
        router, shared-expert gate,
        ssm norm, conv1d                       -> BF16 (as Qwen3.6; exact)
        q/k norms (folded 1 + w, not exact in
        BF16), mHC / indexer / PLE norms, ssm_a,
        ssm_dt, mHC inject, ple conv1d         -> F32
        indexer and PLE projections            BF16 pass-through

    A split GGUF (`-00001-of-0000N.gguf`) is read from all of its parts that
    exist next to the first one; the engram part may be absent.
    """

    ARCH = "qwen4exp"
    SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")

    def __init__(self, gguf_reader: GGUFReader):
        print("[INFO] Using Qwen4_A3B converter")
        self.gguf_reader = gguf_reader
        self.gguf_tensors = []
        self.split_readers = []
        self.initialize()

    def initialize(self):
        super().initialize()

    # ---- input --------------------------------------------------------------
    def _read_gguf_tensors(self):
        super()._read_gguf_tensors()
        if "split.count" not in self.gguf_reader.fields:
            return
        count = int(self.gguf_reader.fields["split.count"].contents())
        first = str(self.gguf_reader.data.filename)
        m = self.SPLIT_RE.search(first)
        if count <= 1 or m is None:
            return
        for k in range(1, count):
            path = first[:m.start()] + f"-{k + 1:05d}-of-{count:05d}.gguf"
            if not os.path.exists(path):
                print(f"[INFO] split part {k + 1}/{count} not found ({os.path.basename(path)}), skipping it")
                continue
            reader = GGUFReader(path)
            self.split_readers.append(reader)  # keeps the memmap alive
            for tensor in reader.tensors:
                self.gguf_tensors[tensor.name] = GGUFTensor(
                    name=tensor.name,
                    shape=tuple(tensor.shape.tolist()),
                    data=tensor.data,
                    tensor_type=tensor.tensor_type
                )
            print(f"[INFO] read {len(reader.tensors)} tensors from split part {k + 1}/{count}")

    def _kv(self, key: str):
        return self.gguf_reader.fields[f"{self.ARCH}.{key}"].contents()

    # ---- packing helpers ----------------------------------------------------
    def _require_type(self, gguf_tensor: GGUFTensor, expected: GGMLQuantizationType):
        """The NPU kernels read one block format per tensor kind: a GGUF that
        ships another type (a Q6_K ffn_down in a *_K_M mix, say) must fail here
        instead of turning into a Q4_1 block inside a Q4_K layer."""
        if gguf_tensor.tensor_type != expected:
            raise ValueError(f"{gguf_tensor.name} is {gguf_tensor.tensor_type.name}, "
                             f"this converter expects {expected.name}")

    def _unpack_q8(self, gguf_tensor: GGUFTensor):
        self._require_type(gguf_tensor, GGMLQuantizationType.Q8_0)
        d, _, qw = gguf_tensor.unpack(GGMLQuantizationType.Q8_0)
        return d, qw

    def _pack_q8(self, d: torch.Tensor, qw: torch.Tensor) -> torch.Tensor:
        assert d.shape[0] % self.row_block_size == 0, \
            f"{d.shape[0]} rows do not fill whole {self.row_block_size}-row blocks"
        return self._pack(d.contiguous(), None, qw.contiguous(), tensor_type=GGMLQuantizationType.Q8_0)

    @staticmethod
    def _q8_dequant(d: torch.Tensor, qw: torch.Tensor) -> torch.Tensor:
        return (d.to(torch.float32).repeat_interleave(32, dim=1) * qw.to(torch.float32)).contiguous()

    def _pack_q4k_tensor(self, gguf_tensor: GGUFTensor) -> torch.Tensor:
        self._require_type(gguf_tensor, GGMLQuantizationType.Q4_K)
        # A 3D expert tensor [n_expert, rows, cols] unpacks as (n_expert * rows, cols);
        # with rows a multiple of row_block_size no block straddles two experts.
        rows_per_matrix = int(gguf_tensor.shape[1])
        assert rows_per_matrix % self.row_block_size == 0, \
            f"{gguf_tensor.name}: {rows_per_matrix} rows do not fill whole {self.row_block_size}-row blocks"
        t, u, q = gguf_tensor.unpack(GGMLQuantizationType.Q4_K)
        return self._pack(t, u, q, tensor_type=GGMLQuantizationType.Q4_K)

    def _float(self, gguf_tensor: GGUFTensor, dtype: torch.dtype) -> torch.Tensor:
        if gguf_tensor.tensor_type not in (GGMLQuantizationType.F32, GGMLQuantizationType.F16,
                                           GGMLQuantizationType.BF16):
            raise ValueError(f"{gguf_tensor.name} is {gguf_tensor.tensor_type.name}, expected an unquantized tensor")
        w = dequantize(gguf_tensor.data, gguf_tensor.tensor_type)
        return torch.from_numpy(w).to(dtype).contiguous()

    # ---- delta-net row orders (see qwen35_moe.py) ---------------------------
    # llama.cpp tiles the 32 v-heads as (q=2, g=16); the Qwen3.6 kernels want (g, q).
    def _reorder_v_rows(self, x: torch.Tensor, p: int) -> torch.Tensor:
        return rearrange(x, '(q g p) c -> (g q p) c', q=2, p=p).contiguous()

    # ---- conversion ---------------------------------------------------------
    def convert(self, q4nx_path: str, weights_type: str = 'language'):
        if weights_type == "vision":
            # The mmproj is the Qwen3-VL tower Qwen3.6 ships, under the same tensor names.
            return QWEN35_A3B.convert(self, q4nx_path, weights_type)
        if weights_type != "language":
            raise ValueError(f"Unsupported weights_type: {weights_type} for {self.ARCH}")

        self._drop_mtp_tensors()
        if not self._has_lm_head():
            raise ValueError(f"{self.ARCH} GGUF has no output.weight")

        DH_ATTN = int(self._kv("attention.value_length"))   # 256
        DH_LIN = int(self._kv("ssm.state_size"))            # 128
        n_hc = int(self._kv("hyper_connection.count"))      # 4
        n_low = int(self._kv("hyper_connection.low_rank"))  # 256
        n_v_heads = int(self._kv("ssm.time_step_rank"))     # 32

        unmapped = [k for k in self.gguf_tensors if k not in self.forward_name_map]
        if unmapped:
            raise RuntimeError(f"{len(unmapped)} GGUF tensors have no q4nx name, e.g. {unmapped[:5]}")

        self.q4nx_tensors = {}
        out = self.q4nx_tensors

        for gguf_name, gguf_tensor in self.gguf_tensors.items():
            q4nx_name = self.forward_name_map[gguf_name]
            target = self.tensor_q4nx_type_map[gguf_name]
            print(f"Processing tensor: {gguf_name} with type {gguf_tensor.tensor_type.name} "
                  f"-> {q4nx_name} with dtype {target.name}")

            if gguf_name == "token_embd.weight":
                w = dequantize(gguf_tensor.data, gguf_tensor.tensor_type)
                out[q4nx_name] = torch.from_numpy(w).to(torch.bfloat16).contiguous()

            elif target == GGMLQuantizationType.Q4_K:
                out[q4nx_name] = self._pack_q4k_tensor(gguf_tensor)

            elif gguf_name.endswith("attn_qkv_gate.weight"):
                d, qw = self._unpack_q8(gguf_tensor)
                n_qkv = d.shape[0] - n_v_heads * DH_LIN
                # qkv: q and k heads as they are, the v half reordered
                d_qk, d_v, d_z = d[:n_qkv // 2], d[n_qkv // 2:n_qkv], d[n_qkv:]
                q_qk, q_v, q_z = qw[:n_qkv // 2], qw[n_qkv // 2:n_qkv], qw[n_qkv:]
                out[q4nx_name] = self._pack_q8(
                    torch.cat([d_qk, self._reorder_v_rows(d_v, DH_LIN)]),
                    torch.cat([q_qk, self._reorder_v_rows(q_v, DH_LIN)]))
                gate_name = q4nx_name.replace("linear_attn.qkv_proj", "self_attn.gate_proj")
                out[gate_name] = self._pack_q8(self._reorder_v_rows(d_z, DH_LIN),
                                               self._reorder_v_rows(q_z, DH_LIN))

            elif gguf_name.endswith("ssm_beta_alpha.weight"):
                d, qw = self._unpack_q8(gguf_tensor)
                assert d.shape[0] == 2 * n_v_heads
                for part, rows in (("beta", slice(0, n_v_heads)), ("alpha", slice(n_v_heads, 2 * n_v_heads))):
                    name = q4nx_name.replace("ssm_beta_proj", f"ssm_{part}_proj")
                    dp = self._reorder_v_rows(d[rows], 1)
                    qp = self._reorder_v_rows(qw[rows], 1)
                    out[name.replace("_proj", "_proj.bf16")] = self._q8_dequant(dp, qp).to(torch.bfloat16)
                    out[name] = self._pack_q8(dp, qp)

            elif gguf_name.endswith("ssm_out.weight"):
                d, qw = self._unpack_q8(gguf_tensor)
                # input columns follow the v-head order: reorder in 32-wide groups
                g = DH_LIN // 32
                d = rearrange(d, 'r (q g p) -> r (g q p)', q=2, p=g)
                qw = rearrange(qw, 'r (q g p) -> r (g q p)', q=2, p=g * 32)
                out[q4nx_name] = self._pack_q8(d, qw)

            elif "_down_inject.weight" in gguf_name:
                d, qw = self._unpack_q8(gguf_tensor)
                assert d.shape[0] == n_low + n_hc
                out[q4nx_name] = self._pack_q8(d[:n_low], qw[:n_low])
                out[q4nx_name.replace(".down.", ".inject.")] = self._q8_dequant(d[n_low:], qw[n_low:])

            elif target == GGMLQuantizationType.Q8_0:
                d, qw = self._unpack_q8(gguf_tensor)
                if q4nx_name.endswith("self_attn.q_proj.weight"):
                    # [q_h | gate_h] per head -> all q heads, then all gates
                    d = rearrange(d, '(g p h) c -> (p g h) c', p=2, h=DH_ATTN)
                    qw = rearrange(qw, '(g p h) c -> (p g h) c', p=2, h=DH_ATTN)
                out[q4nx_name] = self._pack_q8(d, qw)

            elif gguf_name.endswith("ssm_conv1d.weight"):
                w = self._float(gguf_tensor, torch.float32)   # [channels, kernel]
                qk, v = w.chunk(2, dim=0)
                w = torch.cat([qk, self._reorder_v_rows(v, DH_LIN)])
                out[q4nx_name] = w.T.contiguous().to(torch.bfloat16)

            elif gguf_name.endswith((".ssm_a", "ssm_dt.bias")):
                w = self._float(gguf_tensor, torch.float32)
                out[q4nx_name] = rearrange(w, '(q g) -> (g q)', q=2).contiguous()

            elif q4nx_name.endswith("moe_router.weight"):
                # GGUF gives [n_expert, D]; the Qwen3.6 router reads [D, n_expert]
                out[q4nx_name] = self._float(gguf_tensor, torch.bfloat16).transpose(0, 1).contiguous()

            elif q4nx_name.endswith("ple.conv1d.weight"):
                # [channels, kernel] -> [kernel, channels], as the delta-net conv
                out[q4nx_name] = self._float(gguf_tensor, torch.float32).T.contiguous()

            elif target == GGMLQuantizationType.F32:
                out[q4nx_name] = self._float(gguf_tensor, torch.float32)

            else:
                assert target == GGMLQuantizationType.BF16, f"{gguf_name}: unhandled target {target.name}"
                out[q4nx_name] = self._float(gguf_tensor, torch.bfloat16)

        missing = [q for g, q in self.forward_name_map.items() if g in self.gguf_tensors and q not in out]
        if missing:
            raise RuntimeError(f"{len(missing)} mapped tensors not written, e.g. {missing[:5]}")

        self._add_ple_constants()
        self._export_q4nx_tensors(q4nx_path)
        self._extract_tokenizer_json(q4nx_path)

    def _add_ple_constants(self):
        """Hash constants of the n-gram embedding, and where its table lives.

        A token's 16 table rows are `(XOR_j ctx[j] * multipliers[j]) % head_vocab_sizes[h]
        + head_offsets[h]` (n-grams of 2 and 3 tokens, 8 heads each). The multipliers
        exceed 2^32, so all three lists are int64 tensors; the scalars go in metadata.
        """
        out = self.q4nx_tensors
        for key in ("layer_multipliers", "head_offsets", "head_vocab_sizes"):
            out[f"model.ple.{key}"] = torch.tensor([int(x) for x in self._kv(f"ple.{key}")], dtype=torch.int64)
        meta = {
            "architecture": self.ARCH,
            "ple.layers": ",".join(str(int(x)) for x in self._kv("ple.layers")),
            "ple.ngram_size": str(int(self._kv("ple.ngram_size"))),
            "ple.heads_per_ngram": str(int(self._kv("ple.heads_per_ngram"))),
            "ple.conv_kernel": str(int(self._kv("ple.conv_kernel"))),
            "ple.eos_token_id": str(int(self._kv("ple.eos_token_id"))),
            "ple.image_token_id": str(int(self._kv("ple.image_token_id"))),
            "ple.row_length": str(int(self._kv("embedding_length_per_layer_input"))),
        }
        engram = getattr(self, "engram_path", None)
        if engram:
            meta.update(self._locate_engram(engram))
        else:
            print("[WARN] no --engram given: the n-gram table location is not recorded")
        self.q4nx_metadata = meta

    def _locate_engram(self, path: str) -> dict:
        """Validate the n-gram table GGUF and record where its rows start, so the
        engine can mmap the file at that offset without parsing GGUF."""
        reader = GGUFReader(path)
        tensors = [t for t in reader.tensors if t.name == "per_layer_token_embd.weight"]
        if len(tensors) != 1:
            raise ValueError(f"{path} holds no per_layer_token_embd.weight")
        t = tensors[0]
        if t.tensor_type != GGMLQuantizationType.Q8_0:
            raise ValueError(f"per_layer_token_embd is {t.tensor_type.name}; the engine reads Q8_0 rows")
        row_len, n_rows = int(t.shape[0]), int(t.shape[1])
        assert row_len == int(self._kv("embedding_length_per_layer_input"))
        need = max(o + v for o, v in zip(self._kv("ple.head_offsets"), self._kv("ple.head_vocab_sizes")))
        assert n_rows >= need, f"table has {n_rows} rows, the hash reaches {need}"
        row_bytes = row_len // 32 * 34
        print(f"[INFO] n-gram table: {n_rows} rows x {row_bytes} B at offset {t.data_offset} of {os.path.basename(path)}")
        return {
            "ple.table_file": os.path.basename(path),
            "ple.table_type": "Q8_0",
            "ple.table_rows": str(n_rows),
            "ple.table_row_bytes": str(row_bytes),
            "ple.table_offset": str(int(t.data_offset)),
            "ple.table_file_size": str(os.path.getsize(path)),
        }
