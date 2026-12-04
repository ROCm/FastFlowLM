#!./venv/bin/python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Check a Qwen4-35B-A3B model.q4nx against the (split) GGUF it came from.

Decodes the packed q4k / q8nx blocks back to float32 and compares them with the
GGUF, after undoing llama.cpp's layout changes:

  * every expected tensor is present with the expected dtype and shape, and
    nothing else is
  * BF16 / F32 tensors are exact (after bf16 rounding where q4nx stores bf16)
  * Q4_K / Q8_0: the codes are bit-identical to the GGUF's; the values differ
    only by the bf16 scale re-fit
  * the n-gram hash constants and the engram table location in the metadata
    point at the right bytes of the engram GGUF

The row/column permutations are rebuilt here from llama.cpp's own description
(conversion/qwen.py `_reorder_v_heads`: HF groups the 32 v-heads by k-head,
llama.cpp tiles them) and from the merges in conversion/qwen4exp.py; they do not
reuse the converter's code. A wrong reorder shows as differing codes.

With --ref-gguf (the BF16 GGUF) each quantized tensor also reports its cosine
against the unquantized weight.

Usage:
    ./verify_qwen4_q4nx.py --gguf Qwen4-35B-A3B-Mx-00001-of-00003.gguf --q4nx out/model.q4nx \
        [--engram Qwen4-35B-A3B-engram-Q8_0.gguf] [--ref-gguf Qwen4-35B-A3B-BF16-00001-of-00003.gguf]
"""
import argparse
import os
import re

import numpy as np
import torch
from gguf import GGUFReader, GGMLQuantizationType, dequantize
from safetensors import safe_open

ARCH = "qwen4exp"
N_LAYERS = 40
D = 2048
N_HEADS, HEAD_DIM, N_KV = 16, 256, 2
LIN_K, LIN_V, LIN_DH = 16, 32, 128
N_EXPERTS, EXPERT_I = 256, 512
N_HC, HC_LOW = 4, 256
PLE_LAYER = 1
IDX_Q, IDX_K = 4 * 128, 128

ROWS = 32            # row_block_size
COLS = 256           # col_block_size
GROUP = 32
GROUPS = COLS // GROUP
Q4K_BLOCK_BYTES = ROWS * GROUPS * 2 + ROWS * COLS // 2 + ROWS * 2 * 2     # 4736
Q8_BLOCK_BYTES = ROWS * GROUPS * 2 + ROWS * COLS                          # 4352


# ---------------------------------------------------------------- block decoders (as verify_minicpm5_q4nx.py)
def bf16_bytes_to_f32(raw: np.ndarray) -> np.ndarray:
    u16 = np.ascontiguousarray(raw).view(np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def blocks_to_matrix(x: np.ndarray, P: int, U: int) -> np.ndarray:
    return x.reshape(P, U, ROWS, COLS).transpose(0, 2, 1, 3).reshape(P * ROWS, U * COLS)


def decode_q4k(blob: np.ndarray):
    """[P, U, 4736] int8 -> (weights, codes), both [P*32, U*256]."""
    P, U, _ = blob.shape
    b = blob.reshape(P * U, Q4K_BLOCK_BYTES).view(np.uint8)
    o = 0
    s8 = b[:, o:o + GROUPS * ROWS].reshape(-1, GROUPS, ROWS).astype(np.float32); o += GROUPS * ROWS
    m8 = b[:, o:o + GROUPS * ROWS].reshape(-1, GROUPS, ROWS).astype(np.float32); o += GROUPS * ROWS
    qb = b[:, o:o + COLS * ROWS // 2].reshape(-1, COLS, ROWS // 2);              o += COLS * ROWS // 2
    S = bf16_bytes_to_f32(b[:, o:o + ROWS * 2]);                                 o += ROWS * 2
    Mneg = bf16_bytes_to_f32(b[:, o:o + ROWS * 2]);                              o += ROWS * 2
    assert o == Q4K_BLOCK_BYTES
    q = np.stack([qb & 0x0F, qb >> 4], axis=-1).reshape(-1, COLS, ROWS).transpose(0, 2, 1)
    scale = np.repeat((S[:, None, :] * s8).transpose(0, 2, 1), GROUP, axis=2)
    minv = np.repeat((Mneg[:, None, :] * m8).transpose(0, 2, 1), GROUP, axis=2)
    w = scale * q.astype(np.float32) + minv
    return blocks_to_matrix(w, P, U), blocks_to_matrix(q, P, U)


def decode_q8(blob: np.ndarray):
    """[P, U, 4352] int8 -> (weights, codes)."""
    P, U, _ = blob.shape
    b = blob.reshape(P * U, Q8_BLOCK_BYTES)
    d = bf16_bytes_to_f32(b[:, :GROUPS * ROWS * 2].view(np.uint8)).reshape(-1, GROUPS, ROWS)
    q = b[:, GROUPS * ROWS * 2:].reshape(-1, COLS, ROWS).transpose(0, 2, 1)
    scale = np.repeat(d.transpose(0, 2, 1), GROUP, axis=2)
    return blocks_to_matrix(scale * q.astype(np.float32), P, U), blocks_to_matrix(q, P, U)


# ---------------------------------------------------------------- GGUF side
class SplitGGUF:
    """All parts of a split GGUF that exist next to the given first part."""
    def __init__(self, first: str):
        self.readers = [GGUFReader(first)]
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first)
        if m:
            n = int(m.group(2))
            for k in range(2, n + 1):
                p = first[:m.start()] + f"-{k:05d}-of-{n:05d}.gguf"
                if os.path.exists(p):
                    self.readers.append(GGUFReader(p))
        self.t = {t.name: t for r in self.readers for t in r.tensors}

    def kv(self, key):
        return self.readers[0].fields[f"{ARCH}.{key}"].contents()

    def rows(self, name: str) -> np.ndarray:
        """Raw data as [rows, bytes_per_row] (3D expert tensors are flattened over experts)."""
        t = self.t[name]
        return t.data.reshape(-1, t.data.shape[-1])

    def deq(self, name: str, r0=0, r1=None) -> np.ndarray:
        t = self.t[name]
        raw = self.rows(name)[r0:r1]
        return np.asarray(dequantize(raw, t.tensor_type), dtype=np.float32).reshape(raw.shape[0], -1)

    def codes(self, name: str, r0=0, r1=None) -> np.ndarray:
        t = self.t[name]
        raw = self.rows(name)[r0:r1].view(np.uint8)
        n = raw.shape[0]
        if t.tensor_type == GGMLQuantizationType.Q8_0:
            return raw.reshape(-1, 34)[:, 2:].view(np.int8).reshape(n, -1)
        assert t.tensor_type == GGMLQuantizationType.Q4_K
        qb = raw.reshape(-1, 144)[:, 16:].reshape(-1, 4, 32)
        return np.stack([qb & 0x0F, qb >> 4], axis=2).reshape(n, -1)


# ---------------------------------------------------------------- permutations
def tiled_from_grouped(n_k: int, v_per_k: int, head: int) -> np.ndarray:
    """llama.cpp _reorder_v_heads on an index vector: GGUF position i holds HF position idx[i]."""
    return np.arange(n_k * v_per_k * head).reshape(n_k, v_per_k, head).transpose(1, 0, 2).ravel()


def to_hf(idx: np.ndarray) -> np.ndarray:
    """Positions to gather from the GGUF so the result is in HF (grouped) order."""
    return np.argsort(idx)


V_ROWS = to_hf(tiled_from_grouped(LIN_K, LIN_V // LIN_K, LIN_DH))     # 4096 v / z / ssm_out columns
H_ROWS = to_hf(tiled_from_grouped(LIN_K, LIN_V // LIN_K, 1))          # 32 per-head values
N_QK = 2 * LIN_K * LIN_DH                                             # 4096 q + k rows of in_proj_qkv
QKV_ROWS = np.concatenate([np.arange(N_QK), N_QK + V_ROWS])           # in_proj_qkv: q, k as is, v reordered
# attn_q rows per head are [q 256 | gate 256]; q4nx wants every q head, then every gate
Q_ROWS = np.arange(N_HEADS * 2 * HEAD_DIM).reshape(N_HEADS, 2, HEAD_DIM).transpose(1, 0, 2).ravel()


# ---------------------------------------------------------------- metrics
def stats(a: np.ndarray, ref: np.ndarray) -> str:
    a = a.astype(np.float64).ravel()
    ref = ref.astype(np.float64).ravel()
    cos = a @ ref / (np.linalg.norm(a) * np.linalg.norm(ref))
    rel = np.linalg.norm(a - ref) / np.linalg.norm(ref)
    return f"cos {cos:.7f}  relRMSE {rel:.2e}  maxabs {np.abs(a - ref).max():.2e}"


def to_bf16(x: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(torch.bfloat16).float().numpy()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="first part of the split GGUF that was converted")
    ap.add_argument("--q4nx", required=True)
    ap.add_argument("--engram", default=None, help="engram GGUF: check the recorded table offset")
    ap.add_argument("--ref-gguf", default=None, help="BF16 GGUF (first part): cosine of every quantized tensor")
    ap.add_argument("--layers", default="0,1,2,3,38,39", help="layers to decode in full")
    ap.add_argument("--experts", default="0,131,255", help="experts to decode per MoE layer")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    experts = [int(x) for x in args.experts.split(",")]

    g = SplitGGUF(args.gguf)
    ref = SplitGGUF(args.ref_gguf) if args.ref_gguf else None
    nx = safe_open(args.q4nx, framework="pt")
    meta = nx.metadata() or {}
    failures = []

    def fail(msg):
        print(f"  FAIL {msg}")
        failures.append(msg)

    vocab = int(g.t["token_embd.weight"].shape[1])

    # ---- 1. inventory
    print("== inventory")

    def q4k(rows, cols):
        return ("I8", (rows // ROWS, cols // COLS, Q4K_BLOCK_BYTES))

    def q8(rows, cols):
        return ("I8", (rows // ROWS, cols // COLS, Q8_BLOCK_BYTES))

    expect = {
        "model.embed_tokens.weight": ("BF16", (vocab, D)),
        "lm_head.weight": q4k(vocab, D),
        "model.hc_head.norm.weight": ("F32", (N_HC * D,)),
        "model.hc_head.down.weight": q8(HC_LOW, N_HC * D),
        "model.hc_head.up.weight": q8(int(g.t["output_hc_up.weight"].shape[1]), HC_LOW),
        "model.ple.layer_multipliers": ("I64", (len(g.kv("ple.layer_multipliers")),)),
        "model.ple.head_offsets": ("I64", (len(g.kv("ple.head_offsets")),)),
        "model.ple.head_vocab_sizes": ("I64", (len(g.kv("ple.head_vocab_sizes")),)),
    }
    QD = N_HEADS * HEAD_DIM
    for L in range(N_LAYERS):
        p = f"model.layer.{L}."
        for hc in ("hc_attn", "hc_ffn"):
            expect[p + f"{hc}.norm.weight"] = ("F32", (N_HC * D,))
            expect[p + f"{hc}.down.weight"] = q8(HC_LOW, N_HC * D)
            expect[p + f"{hc}.inject.weight"] = ("F32", (N_HC, N_HC * D))
            expect[p + f"{hc}.up.weight"] = q8(int(g.t[f"blk.{L}.{hc}_up.weight"].shape[1]), HC_LOW)
        expect[p + "moe_router.weight"] = ("BF16", (D, N_EXPERTS))
        expect[p + "shared_expert_gate.weight"] = ("BF16", (D,))
        expect[p + "mlp.gate_exps_proj.weight"] = q4k(N_EXPERTS * EXPERT_I, D)
        expect[p + "mlp.up_exps_proj.weight"] = q4k(N_EXPERTS * EXPERT_I, D)
        expect[p + "mlp.down_exps_proj.weight"] = q4k(N_EXPERTS * D, EXPERT_I)
        expect[p + "mlp.share_gate_exps_proj.weight"] = q4k(EXPERT_I, D)
        expect[p + "mlp.share_up_exps_proj.weight"] = q4k(EXPERT_I, D)
        expect[p + "mlp.share_down_exps_proj.weight"] = q4k(D, EXPERT_I)
        if L % 4 == 3:
            expect[p + "self_attn.q_proj.weight"] = q8(2 * QD, D)
            expect[p + "self_attn.k_proj.weight"] = q8(N_KV * HEAD_DIM, D)
            expect[p + "self_attn.v_proj.weight"] = q8(N_KV * HEAD_DIM, D)
            expect[p + "self_attn.o_proj.weight"] = q8(D, QD)
            expect[p + "self_attn.q_norm.weight"] = ("BF16", (HEAD_DIM,))
            expect[p + "self_attn.k_norm.weight"] = ("BF16", (HEAD_DIM,))
            expect[p + "self_attn.indexer.q_proj.weight"] = ("BF16", (IDX_Q, D))
            expect[p + "self_attn.indexer.k_proj.weight"] = ("BF16", (IDX_K, D))
            expect[p + "self_attn.indexer.q_norm.weight"] = ("F32", (128,))
            expect[p + "self_attn.indexer.k_norm.weight"] = ("F32", (128,))
        else:
            expect[p + "linear_attn.qkv_proj.weight"] = q8(N_QK + LIN_V * LIN_DH, D)
            expect[p + "self_attn.gate_proj.weight"] = q8(LIN_V * LIN_DH, D)
            for part in ("beta", "alpha"):
                expect[p + f"linear_attn.ssm_{part}_proj.weight"] = q8(LIN_V, D)
                expect[p + f"linear_attn.ssm_{part}_proj.bf16.weight"] = ("BF16", (LIN_V, D))
            expect[p + "linear_attn.ssm_a"] = ("F32", (LIN_V,))
            expect[p + "linear_attn.ssm_dt.bias"] = ("F32", (LIN_V,))
            expect[p + "linear_attn.ssm_conv1d.weight"] = ("BF16", (4, N_QK + LIN_V * LIN_DH))
            expect[p + "linear_attn.ssm_norm.weight"] = ("BF16", (LIN_DH,))
            expect[p + "linear_attn.ssm_out_proj.weight"] = q8(D, LIN_V * LIN_DH)
        if L == PLE_LAYER:
            n_key = int(g.t[f"blk.{L}.ple_key.weight"].shape[1])
            n_val = int(g.t[f"blk.{L}.ple_value.weight"].shape[1])
            expect[p + "ple.key_proj.weight"] = ("BF16", (n_key, D))
            expect[p + "ple.value_proj.weight"] = ("BF16", (n_val, D))
            expect[p + "ple.conv1d.weight"] = ("F32", (4, n_key))
            for n in ("key", "query", "conv"):
                expect[p + f"ple.norm_{n}.weight"] = ("F32", (n_key,))

    have = set(nx.keys())
    for name in sorted(set(expect) - have):
        fail(f"missing {name}")
    for name in sorted(have - set(expect)):
        fail(f"unexpected {name}")
    for name in sorted(set(expect) & have):
        sl = nx.get_slice(name)
        dtype, shape = expect[name]
        if tuple(sl.get_shape()) != shape or sl.get_dtype() != dtype:
            fail(f"{name}: {sl.get_dtype()} {tuple(sl.get_shape())}, expected {dtype} {shape}")
    print(f"  {len(have)} tensors in file, {len(expect)} expected")
    dropped = [n for n in g.t if n.startswith(f"blk.{N_LAYERS}.")]
    print(f"  {len(dropped)} MTP tensors (blk.{N_LAYERS}) dropped")

    # ---- 2. exact tensors
    print("== BF16 / F32 tensors (must be exact)")

    def check_exact(q4nx_name, want):
        got = nx.get_tensor(q4nx_name).float().numpy()
        same = got.shape == want.shape and np.array_equal(got, want)
        print(f"  {'ok  ' if same else 'FAIL'} {q4nx_name}")
        if not same:
            fail(f"{q4nx_name} not exact" + (f", {stats(got, want)}" if got.shape == want.shape else
                                             f", shape {got.shape} vs {want.shape}"))

    def vec(name):
        return g.deq(name).ravel()

    check_exact("model.embed_tokens.weight", to_bf16(g.deq("token_embd.weight")))
    check_exact("model.hc_head.norm.weight", vec("output_hc_norm.weight"))
    for key in ("layer_multipliers", "head_offsets", "head_vocab_sizes"):
        got = nx.get_tensor(f"model.ple.{key}").numpy()
        want = np.array([int(x) for x in g.kv(f"ple.{key}")], dtype=np.int64)
        ok = np.array_equal(got, want)
        print(f"  {'ok  ' if ok else 'FAIL'} model.ple.{key} (int64, {len(want)})")
        if not ok:
            fail(f"model.ple.{key} differs from the GGUF KV")

    for L in layers:
        p, b = f"model.layer.{L}.", f"blk.{L}."
        for hc in ("hc_attn", "hc_ffn"):
            check_exact(p + f"{hc}.norm.weight", vec(b + f"{hc}_norm.weight"))
            # rows 256..259 of the merged [down | inject]: exact Q8_0 dequantization (fp16 scale)
            check_exact(p + f"{hc}.inject.weight", g.deq(b + f"{hc}_down_inject.weight")[HC_LOW:])
        check_exact(p + "moe_router.weight", to_bf16(g.deq(b + "ffn_gate_inp.weight").T))
        check_exact(p + "shared_expert_gate.weight", to_bf16(vec(b + "ffn_gate_inp_shexp.weight")))
        if L % 4 == 3:
            check_exact(p + "self_attn.q_norm.weight", to_bf16(vec(b + "attn_q_norm.weight")))
            check_exact(p + "self_attn.k_norm.weight", to_bf16(vec(b + "attn_k_norm.weight")))
            check_exact(p + "self_attn.indexer.q_proj.weight", to_bf16(g.deq(b + "indexer.q_proj.weight")))
            check_exact(p + "self_attn.indexer.k_proj.weight", to_bf16(g.deq(b + "indexer.k_proj.weight")))
            check_exact(p + "self_attn.indexer.q_norm.weight", vec(b + "indexer.q_norm.weight"))
            check_exact(p + "self_attn.indexer.k_norm.weight", vec(b + "indexer.k_norm.weight"))
        else:
            ba = g.deq(b + "ssm_beta_alpha.weight")
            for part, rows in (("beta", slice(0, LIN_V)), ("alpha", slice(LIN_V, 2 * LIN_V))):
                check_exact(p + f"linear_attn.ssm_{part}_proj.bf16.weight", to_bf16(ba[rows][H_ROWS]))
            check_exact(p + "linear_attn.ssm_a", vec(b + "ssm_a")[H_ROWS])
            check_exact(p + "linear_attn.ssm_dt.bias", vec(b + "ssm_dt.bias")[H_ROWS])
            conv = g.deq(b + "ssm_conv1d.weight")                  # [channels, kernel]
            check_exact(p + "linear_attn.ssm_conv1d.weight", to_bf16(conv[QKV_ROWS].T))
            check_exact(p + "linear_attn.ssm_norm.weight", to_bf16(vec(b + "ssm_norm.weight")))
        if L == PLE_LAYER:
            check_exact(p + "ple.key_proj.weight", to_bf16(g.deq(b + "ple_key.weight")))
            check_exact(p + "ple.value_proj.weight", to_bf16(g.deq(b + "ple_value.weight")))
            check_exact(p + "ple.conv1d.weight", g.deq(b + "ple_conv1d.weight").T.copy())
            for n in ("key", "query", "conv"):
                check_exact(p + f"ple.norm_{n}.weight", vec(b + f"ple_norm_{n}.weight"))

    # ---- 3. quantized tensors
    print("== quantized tensors (codes must match; values differ only by the bf16 scale)")

    def check_quant(q4nx_name, gguf_name, rows=None, cols=None, src_rows=None, label=None, out_rows=None):
        """rows: GGUF rows gathered, in q4nx order; cols: GGUF columns gathered (whole 32-groups);
        src_rows: (r0, r1) slice of the GGUF read first; out_rows: (r0, r1) rows of the q4nx tensor."""
        r0, r1 = src_rows or (0, None)
        want_w, want_c = g.deq(gguf_name, r0, r1), g.codes(gguf_name, r0, r1)
        ref_w = ref.deq(gguf_name, r0, r1) if ref is not None and gguf_name in ref.t else None
        if rows is not None:
            want_w, want_c = want_w[rows], want_c[rows]
            ref_w = None if ref_w is None else ref_w[rows]
        if cols is not None:
            want_w, want_c = want_w[:, cols], want_c[:, cols]
            ref_w = None if ref_w is None else ref_w[:, cols]
        blob = nx.get_slice(q4nx_name)
        o0, o1 = out_rows or (0, want_w.shape[0])
        blob = blob[o0 // ROWS:o1 // ROWS].numpy()
        is_q8 = blob.shape[-1] == Q8_BLOCK_BYTES
        w, c = decode_q8(blob) if is_q8 else decode_q4k(blob)
        ok = c.shape == want_c.shape and np.array_equal(c.astype(np.int16), want_c.astype(np.int16))
        line = f"  {'ok  ' if ok else 'FAIL'} {(label or q4nx_name):66s}"
        if c.shape == want_c.shape:
            line += f" vs GGUF {stats(w, want_w)}"
            if ref_w is not None:
                line += f" | vs BF16 cos {stats(w, ref_w).split()[1]}"
        print(line)
        if not ok:
            fail(f"{label or q4nx_name}: codes differ from the GGUF" +
                 ("" if c.shape == want_c.shape else f" (shape {c.shape} vs {want_c.shape})"))

    check_quant("lm_head.weight", "output.weight")
    check_quant("model.hc_head.down.weight", "output_hc_down.weight")
    check_quant("model.hc_head.up.weight", "output_hc_up.weight")
    for L in layers:
        p, b = f"model.layer.{L}.", f"blk.{L}."
        for hc in ("hc_attn", "hc_ffn"):
            check_quant(p + f"{hc}.down.weight", b + f"{hc}_down_inject.weight", src_rows=(0, HC_LOW))
            check_quant(p + f"{hc}.up.weight", b + f"{hc}_up.weight")
        for k in ("gate", "up", "down"):
            per = D if k == "down" else EXPERT_I
            for e in experts:
                check_quant(p + f"mlp.{k}_exps_proj.weight", b + f"ffn_{k}_exps.weight",
                            src_rows=(e * per, (e + 1) * per), out_rows=(e * per, (e + 1) * per),
                            label=f"{p}mlp.{k}_exps_proj.weight[expert {e}]")
            check_quant(p + f"mlp.share_{k}_exps_proj.weight", b + f"ffn_{k}_shexp.weight")
        if L % 4 == 3:
            check_quant(p + "self_attn.q_proj.weight", b + "attn_q.weight", rows=Q_ROWS)
            check_quant(p + "self_attn.k_proj.weight", b + "attn_k.weight")
            check_quant(p + "self_attn.v_proj.weight", b + "attn_v.weight")
            check_quant(p + "self_attn.o_proj.weight", b + "attn_output.weight")
        else:
            n_qkv = N_QK + LIN_V * LIN_DH
            check_quant(p + "linear_attn.qkv_proj.weight", b + "attn_qkv_gate.weight", rows=QKV_ROWS)
            check_quant(p + "self_attn.gate_proj.weight", b + "attn_qkv_gate.weight", rows=n_qkv + V_ROWS)
            check_quant(p + "linear_attn.ssm_beta_proj.weight", b + "ssm_beta_alpha.weight", rows=H_ROWS)
            check_quant(p + "linear_attn.ssm_alpha_proj.weight", b + "ssm_beta_alpha.weight", rows=LIN_V + H_ROWS)
            check_quant(p + "linear_attn.ssm_out_proj.weight", b + "ssm_out.weight", cols=V_ROWS)

    # ---- 4. metadata and the engram table
    print("== metadata")
    want_meta = {
        "architecture": ARCH,
        "ple.layers": ",".join(str(int(x)) for x in g.kv("ple.layers")),
        "ple.ngram_size": str(int(g.kv("ple.ngram_size"))),
        "ple.heads_per_ngram": str(int(g.kv("ple.heads_per_ngram"))),
        "ple.conv_kernel": str(int(g.kv("ple.conv_kernel"))),
        "ple.eos_token_id": str(int(g.kv("ple.eos_token_id"))),
        "ple.image_token_id": str(int(g.kv("ple.image_token_id"))),
        "ple.row_length": str(int(g.kv("embedding_length_per_layer_input"))),
    }
    for k, v in want_meta.items():
        ok = meta.get(k) == v
        print(f"  {'ok  ' if ok else 'FAIL'} {k} = {meta.get(k)}")
        if not ok:
            fail(f"metadata {k} = {meta.get(k)}, expected {v}")
    if args.engram:
        er = GGUFReader(args.engram)
        t = [t for t in er.tensors if t.name == "per_layer_token_embd.weight"][0]
        n_rows, row_bytes = int(t.shape[1]), int(t.shape[0]) // 32 * 34
        for k, v in (("ple.table_file", os.path.basename(args.engram)), ("ple.table_type", "Q8_0"),
                     ("ple.table_rows", str(n_rows)), ("ple.table_row_bytes", str(row_bytes)),
                     ("ple.table_file_size", str(os.path.getsize(args.engram)))):
            ok = meta.get(k) == v
            print(f"  {'ok  ' if ok else 'FAIL'} {k} = {meta.get(k)}")
            if not ok:
                fail(f"metadata {k} = {meta.get(k)}, expected {v}")
        # read rows the way the engine will: raw bytes at offset + row * row_bytes
        off = int(meta.get("ple.table_offset", -1))
        rng = np.random.default_rng(0)
        probe = [0, n_rows - 1] + [int(x) for x in rng.integers(0, n_rows, 6)]
        raw = np.memmap(args.engram, dtype=np.uint8, mode="r")
        table = t.data.reshape(n_rows, row_bytes)
        ok = off >= 0 and all(np.array_equal(raw[off + r * row_bytes: off + (r + 1) * row_bytes], table[r])
                              for r in probe)
        need = max(o + v for o, v in zip(g.kv("ple.head_offsets"), g.kv("ple.head_vocab_sizes")))
        print(f"  {'ok  ' if ok else 'FAIL'} ple.table_offset = {off}: rows {probe[:3]}... read back "
              f"(table {n_rows} rows, hash reaches {need})")
        if not ok or n_rows < need:
            fail("engram table offset / size")
    elif "ple.table_offset" not in meta:
        print("  (no engram location recorded)")

    print()
    if failures:
        print(f"{len(failures)} FAILURES")
        raise SystemExit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
