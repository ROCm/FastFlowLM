#!./venv/bin/python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Check a Gemma-4-26B-A4B (gemma4_moe) model.q4nx against the GGUFs it came from.

Decodes the packed q4k / q8nx blocks back to float32 and compares them with the
Q-ref GGUF (the candidate with ffn_down / ffn_down_exps replaced by the F32
dequantization of their padded ggml Q4_K, and output.weight = Q8_0 of token_embd):

  * inventory: every tensor the engine reads is present (all 30 layers) with the
    expected dtype and shape, the global layers have no v_proj, nothing extra
  * BF16 / F32 tensors (embedding, norms, router, router scale, per-expert scale,
    layer_output_scale, rope_freqs) are exact; the embedding is a bit copy
  * Q4_K body and experts: 4-bit codes bit-identical to the GGUF's; the values
    differ only by the (BF16 S', uint8 s') re-fit of GGUF's (FP16 d, uint6 s)
    super-block scales in _pack_q4k
  * gate / up experts: split from ffn_gate_up_exps in llama.cpp's order (gate =
    the first 704 rows of each expert); checked against the BF16 GGUF's fused tensor
  * ffn_down / ffn_down_exps: pad columns (2112 -> 2304, 704 -> 768) are exact
    zeros; the codes equal an independent ggml_quantize_chunk Q4_K of the
    zero-padded BF16 rows with the imatrix importance (make_qref.py's method), whose
    dequantization must equal the Q-ref values bit for bit
  * lm_head (Q8_0): codes identical to the Q-ref's, scales bf16_RNE(fp16 d)

Usage (GGML_BASE_LIB=<libggml-base.so> for the down-projection code check):
    ./verify_gemma4_moe_q4nx.py --cand cand.gguf --qref qref.gguf --q4nx out/model.q4nx \\
        [--bf16 model-BF16.gguf] [--imatrix imatrix.gguf] [--layers 0,5,29] [--experts 0,77,127]
"""
import argparse
import ctypes
import os

import numpy as np
import torch
from gguf import GGUFReader, GGMLQuantizationType, dequantize
from safetensors import safe_open

from verify_hy_mem_q4nx import (ROWS, COLS, GROUPS, Q4K_BLOCK_BYTES, Q8_BLOCK_BYTES,
                                decode_q4k, bf16_bytes_to_f32, gguf_q4k_codes, gguf_q8_codes)

QK_K, Q4K_BYTES = 256, 144
HEAD_ROWS = 16                                         # lm_head q8nx blocks are 16 x 256
HEAD_BLOCK_BYTES = HEAD_ROWS * GROUPS * 2 + HEAD_ROWS * COLS   # 4352
T_Q4_K = 12


def decode_head_q8(blob: np.ndarray):
    """lm_head [P, U, 4352] int8 -> (weights, codes): decode_q8 with 16-row blocks (bf16 scales[8][16],
    then int8 q[256 cols][16 rows])."""
    P, U, _ = blob.shape
    b = blob.reshape(P * U, HEAD_BLOCK_BYTES)
    d = bf16_bytes_to_f32(b[:, :GROUPS * HEAD_ROWS * 2].view(np.uint8)).reshape(-1, GROUPS, HEAD_ROWS)
    q = b[:, GROUPS * HEAD_ROWS * 2:].reshape(-1, COLS, HEAD_ROWS).transpose(0, 2, 1)
    w = np.repeat(d.transpose(0, 2, 1), COLS // GROUPS, axis=2) * q.astype(np.float32)

    def to_matrix(x):
        return x.reshape(P, U, HEAD_ROWS, COLS).transpose(0, 2, 1, 3).reshape(P * HEAD_ROWS, U * COLS)
    return to_matrix(w), to_matrix(q)


# ---------------------------------------------------------------- reference requantization (make_qref.py)
def load_ggml():
    lib = ctypes.CDLL(os.environ.get("GGML_BASE_LIB", "libggml-base.so"))
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                        ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    return lib


def importance(im, name, n_mat, cols, padded):
    """llama-quantize's load_imatrix: in_sum2 / counts, count 0 -> 1; pad columns 0."""
    if im is None:
        return None
    s = np.asarray(im[name + ".in_sum2"].data, np.float32).reshape(n_mat, cols)
    c = np.asarray(im[name + ".counts"].data, np.float32).reshape(n_mat, 1)
    imp = np.zeros((n_mat, padded), np.float32)
    imp[:, :cols] = np.where(c > 0, s / np.where(c > 0, c, 1), 1.0)
    return imp


def padded_q4k_one(lib, w, imp_row):
    """w [rows, cols] f32 -> raw Q4_K [rows * padded / 256 * 144] of the zero-padded rows, one ggml call."""
    rows, cols = w.shape
    padded = -(-cols // QK_K) * QK_K
    src = np.zeros((rows, padded), np.float32)
    src[:, :cols] = w
    raw = np.empty(rows * padded // QK_K * Q4K_BYTES, np.uint8)
    got = lib.ggml_quantize_chunk(T_Q4_K, src.ctypes.data, raw.ctypes.data, 0, rows, padded,
                                  None if imp_row is None else np.ascontiguousarray(imp_row).ctypes.data)
    assert got == raw.size
    return raw


# ---------------------------------------------------------------- metrics
def diff(a, ref):
    a = a.astype(np.float64).ravel()
    ref = ref.astype(np.float64).ravel()
    return float(np.abs(a - ref).max()), float(np.linalg.norm(a - ref) / np.linalg.norm(ref))


def np_shape(t) -> tuple:
    """Logical numpy shape of a GGUF tensor (llama-quantize writes 4 dims, trailing 1s dropped here)."""
    ne = [int(x) for x in t.shape]
    while len(ne) > 1 and ne[-1] == 1:
        ne.pop()
    return tuple(reversed(ne))


def bf16_rne(x: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.ascontiguousarray(x, np.float32)).to(torch.bfloat16).float().numpy()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand", required=True, help="candidate GGUF the package was converted from")
    ap.add_argument("--qref", required=True, help="Q-ref GGUF (make_qref.py)")
    ap.add_argument("--q4nx", required=True)
    ap.add_argument("--bf16", default=None, help="BF16 GGUF: checks the gate/up split order")
    ap.add_argument("--imatrix", default=None, help="imatrix used for the padded downs (code check)")
    ap.add_argument("--layers", default="0,5,29", help="layers to decode in full")
    ap.add_argument("--experts", default="0,77,127", help="experts to decode per layer")
    ap.add_argument("--no-lm-head", action="store_true", help="skip the (slow) lm_head / embedding pass")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    experts = [int(x) for x in args.experts.split(",")]

    cr = GGUFReader(args.cand)
    c = {t.name: t for t in cr.tensors}
    q = {t.name: t for t in GGUFReader(args.qref).tensors}
    b = {t.name: t for t in GGUFReader(args.bf16).tensors} if args.bf16 else None
    im = {t.name: t for t in GGUFReader(args.imatrix).tensors} if args.imatrix else None
    nx = safe_open(args.q4nx, framework="pt")
    failures = []
    rows_out = []   # (tensor, codes, maxabs, relL2, note)

    def fail(msg):
        print(f"  FAIL {msg}")
        failures.append(msg)

    def row(name, codes, maxabs, rel, note=""):
        rows_out.append((name, codes, maxabs, rel, note))
        print(f"  {'ok  ' if codes in ('same', 'exact', '-') else 'FAIL'} {name:55s} codes {codes:5s} "
              f"maxabs {maxabs:.3e} relL2 {rel:.3e} {note}")
        if codes not in ("same", "exact", "-"):
            fail(f"{name}: {codes}")

    # ---- 1. inventory
    print("== inventory")
    f = cr.fields
    n_layers = int(f["gemma4.block_count"].contents())
    D = int(f["gemma4.embedding_length"].contents())
    n_exp = int(f["gemma4.expert_count"].contents())
    ff = int(f["gemma4.feed_forward_length"].contents())
    eff = int(f["gemma4.expert_feed_forward_length"].contents())
    swa = [bool(x) for x in f["gemma4.attention.sliding_window_pattern"].contents()]
    heads = int(f["gemma4.attention.head_count"].contents())
    kv = [int(x) for x in f["gemma4.attention.head_count_kv"].contents()]
    dh, dh_swa = int(f["gemma4.attention.key_length"].contents()), int(f["gemma4.attention.key_length_swa"].contents())
    vocab = int(c["token_embd.weight"].shape[1])
    pad = lambda n: -(-n // QK_K) * QK_K  # noqa: E731
    is_global = [not swa[L] for L in range(n_layers)]
    print(f"  {n_layers} layers, D {D}, {n_exp} experts x {eff}, dense {ff}, global layers "
          f"{[L for L in range(n_layers) if is_global[L]]}")

    def q4k(rows, cols):
        return ("I8", (rows // ROWS, cols // COLS, Q4K_BLOCK_BYTES))

    expect = {
        "model.embed_tokens.weight": ("BF16", (vocab, D)),
        "model.norm.weight": ("BF16", (D,)),
        "model.rope_freqs.weight": ("F32", np_shape(c["rope_freqs.weight"])),
        "lm_head.weight": ("I8", (vocab // HEAD_ROWS, D // COLS, HEAD_BLOCK_BYTES)),
    }
    for L in range(n_layers):
        p = f"model.layer.{L}."
        hd = dh if is_global[L] else dh_swa
        expect[p + "self_attn.q_proj.weight"] = q4k(heads * hd, D)
        expect[p + "self_attn.k_proj.weight"] = q4k(kv[L] * hd, D)
        if not is_global[L]:
            expect[p + "self_attn.v_proj.weight"] = q4k(kv[L] * hd, D)
        expect[p + "self_attn.o_proj.weight"] = q4k(D, heads * hd)
        expect[p + "self_attn.q_norm.weight"] = ("BF16", (hd,))
        expect[p + "self_attn.k_norm.weight"] = ("BF16", (hd,))
        for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                  "post_feedforward_layernorm", "post_feedforward_layernorm_1",
                  "pre_feedforward_layernorm_2", "post_feedforward_layernorm_2"):
            expect[p + n + ".weight"] = ("BF16", (D,))
        expect[p + "layer_output_scale.weight"] = ("F32", (1,))
        expect[p + "mlp.gate_proj.weight"] = q4k(ff, D)
        expect[p + "mlp.up_proj.weight"] = q4k(ff, D)
        expect[p + "mlp.down_proj.weight"] = q4k(D, pad(ff))
        expect[p + "moe_router.weight"] = ("F32", (n_exp, D))
        expect[p + "moe_router.scale"] = ("F32", (D,))
        expect[p + "moe_expert_scale"] = ("F32", (n_exp,))
        expect[p + "mlp.gate_exps_proj.weight"] = q4k(n_exp * eff, D)
        expect[p + "mlp.up_exps_proj.weight"] = q4k(n_exp * eff, D)
        expect[p + "mlp.down_exps_proj.weight"] = q4k(n_exp * D, pad(eff))

    have = set(nx.keys())
    for name in sorted(set(expect) - have):
        fail(f"missing {name}")
    for name in sorted(have - set(expect)):
        fail(f"unexpected {name}")
    for name in sorted(set(expect) & have):
        sl = nx.get_slice(name)
        if (sl.get_dtype(), tuple(sl.get_shape())) != expect[name]:
            fail(f"{name}: {sl.get_dtype()} {tuple(sl.get_shape())}, expected {expect[name]}")
    print(f"  {len(have)} tensors in file, {len(expect)} expected; metadata {nx.metadata()}")

    # ---- 2. exact tensors
    print("== BF16 / F32 tensors (must be exact)")

    def gdeq(t):
        return np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)

    def check_exact(q4nx_name, gguf_name):
        got = nx.get_tensor(q4nx_name).float().numpy()
        ref = gdeq(c[gguf_name]).reshape(got.shape)
        same = np.array_equal(got, ref) and np.array_equal(ref, gdeq(q[gguf_name]).reshape(got.shape))
        row(q4nx_name, "exact" if same else "DIFF", *(diff(got, ref) if not same else (0.0, 0.0)))

    if not args.no_lm_head:
        emb = nx.get_tensor("model.embed_tokens.weight").view(torch.int16).numpy().view(np.uint16)
        same = (np.array_equal(emb, c["token_embd.weight"].data.view(np.uint16).reshape(emb.shape))
                and np.array_equal(emb, q["token_embd.weight"].data.view(np.uint16).reshape(emb.shape)))
        row("model.embed_tokens.weight", "exact" if same else "DIFF", 0.0, 0.0, "bit copy, unscaled")
    check_exact("model.norm.weight", "output_norm.weight")
    check_exact("model.rope_freqs.weight", "rope_freqs.weight")
    for L in layers:
        p, g = f"model.layer.{L}.", f"blk.{L}."
        for qn, gn in (("self_attn.q_norm.weight", "attn_q_norm.weight"),
                       ("self_attn.k_norm.weight", "attn_k_norm.weight"),
                       ("input_layernorm.weight", "attn_norm.weight"),
                       ("post_attention_layernorm.weight", "post_attention_norm.weight"),
                       ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
                       ("post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
                       ("post_feedforward_layernorm_1.weight", "post_ffw_norm_1.weight"),
                       ("pre_feedforward_layernorm_2.weight", "pre_ffw_norm_2.weight"),
                       ("post_feedforward_layernorm_2.weight", "post_ffw_norm_2.weight"),
                       ("layer_output_scale.weight", "layer_output_scale.weight"),
                       ("moe_router.weight", "ffn_gate_inp.weight"),
                       ("moe_router.scale", "ffn_gate_inp.scale"),
                       ("moe_expert_scale", "ffn_down_exps.scale")):
            check_exact(p + qn, g + gn)

    # ---- 3. quantized tensors
    print("== Q4_K body (codes must match the GGUF; values differ only by the scale re-fit)")

    def q4k_rows(q4nx_name, r0, r1):
        blob = nx.get_slice(q4nx_name)[r0 // ROWS:r1 // ROWS].numpy()
        return decode_q4k(blob)

    def check_q4k(q4nx_name, gguf_name):
        t = q[gguf_name]
        assert t.tensor_type == GGMLQuantizationType.Q4_K, gguf_name
        if not np.array_equal(t.data.reshape(-1), c[gguf_name].data.reshape(-1)):
            fail(f"{gguf_name}: Q-ref and candidate blocks differ")
        cols, rows = int(t.shape[0]), int(t.shape[1])
        w, codes = q4k_rows(q4nx_name, 0, rows)
        same = np.array_equal(codes, gguf_q4k_codes(t.data, cols))
        row(q4nx_name, "same" if same else "DIFF", *diff(w, gdeq(t).reshape(rows, cols)))

    for L in layers:
        p, g = f"model.layer.{L}.", f"blk.{L}."
        check_q4k(p + "self_attn.q_proj.weight", g + "attn_q.weight")
        check_q4k(p + "self_attn.k_proj.weight", g + "attn_k.weight")
        if not is_global[L]:
            check_q4k(p + "self_attn.v_proj.weight", g + "attn_v.weight")
        elif g + "attn_v.weight" in c:
            fail(f"global layer {L} has an attn_v in the GGUF")
        check_q4k(p + "self_attn.o_proj.weight", g + "attn_output.weight")
        check_q4k(p + "mlp.gate_proj.weight", g + "ffn_gate.weight")
        check_q4k(p + "mlp.up_proj.weight", g + "ffn_up.weight")

    print("== gate / up experts (split of ffn_gate_up_exps: gate = first n_ff rows of each expert)")
    for L in layers:
        p, g = f"model.layer.{L}.", f"blk.{L}."
        t = q[g + "ffn_gate_up_exps.weight"]
        raw = t.data.reshape(n_exp, 2 * eff, -1)
        bf = b[g + "ffn_gate_up_exps.weight"].data.reshape(n_exp, 2 * eff, -1) if b else None
        for e in experts:
            for half, part in (("gate", 0), ("up", 1)):
                src = np.ascontiguousarray(raw[e, part * eff:(part + 1) * eff])
                w, codes = q4k_rows(p + f"mlp.{half}_exps_proj.weight", e * eff, (e + 1) * eff)
                same = np.array_equal(codes, gguf_q4k_codes(src, D))
                ref = dequantize(src, GGMLQuantizationType.Q4_K).reshape(eff, D)
                note = ""
                if bf is not None:
                    def cos(x, y):
                        x, y = x.astype(np.float64).ravel(), y.astype(np.float64).ravel()
                        return x @ y / (np.linalg.norm(x) * np.linalg.norm(y))
                    own_w = gdeq_bf16(bf[e, part * eff:(part + 1) * eff])
                    own = cos(w, own_w)
                    other = cos(w, gdeq_bf16(bf[e, (1 - part) * eff:(2 - part) * eff]))
                    # the re-fit next to the Q4_K error itself: relL2 vs BF16 of the GGUF blocks and of q4nx
                    note = (f"cos vs BF16 {half} rows {own:.5f}, vs the other half {other:+.4f}; relL2 vs BF16 "
                            f"GGUF {diff(ref, own_w)[1]:.4f} q4nx {diff(w, own_w)[1]:.4f}")
                    if not (own > 0.99 and abs(other) < 0.5):
                        fail(f"{p}{half}_exps expert {e}: split order wrong ({note})")
                row(f"{p}mlp.{half}_exps_proj.weight[e{e}]", "same" if same else "DIFF", *diff(w, ref), note)

    print("== padded downs (pad columns zero; codes = make_qref's ggml Q4_K; values vs Q-ref)")
    lib = load_ggml()
    for L in layers:
        p, g = f"model.layer.{L}.", f"blk.{L}."
        for q4nx_name, gname, k, picks in ((p + "mlp.down_proj.weight", g + "ffn_down.weight", ff, [0]),
                                           (p + "mlp.down_exps_proj.weight", g + "ffn_down_exps.weight", eff,
                                            experts)):
            n_mat = 1 if gname.endswith("ffn_down.weight") else n_exp
            src_all = c[gname]
            imp = importance(im, gname, n_mat, k, pad(k))
            ref_all = q[gname].data.reshape(n_mat, D, k)
            src_bf = src_all.data.reshape(n_mat, D, -1)
            for e in picks:
                w, codes = q4k_rows(q4nx_name, e * D, (e + 1) * D)
                pad_zero = not np.any(w[:, k:] != 0)
                if not pad_zero:
                    fail(f"{q4nx_name}[{e}]: pad columns are not zero")
                rq = padded_q4k_one(lib, gdeq_bf16(src_bf[e]).reshape(D, k), None if imp is None else imp[e])
                rq_val = dequantize(rq.reshape(D, -1), GGMLQuantizationType.Q4_K).reshape(D, pad(k))
                if not np.array_equal(rq_val[:, :k].astype(np.float32), np.asarray(ref_all[e])):
                    fail(f"{gname}[{e}]: the reproduced ggml Q4_K does not dequantize to the Q-ref values "
                         f"(wrong imatrix?)")
                same = np.array_equal(codes, gguf_q4k_codes(rq, pad(k)))
                label = q4nx_name if n_mat == 1 else f"{q4nx_name}[e{e}]"
                row(label, "same" if same else "DIFF", *diff(w[:, :k], np.asarray(ref_all[e])),
                    f"pad {k}->{pad(k)} {'zero' if pad_zero else 'NONZERO'}")

    if not args.no_lm_head:
        print("== lm_head (Q8_0 of token_embd; codes = Q-ref output.weight, scale bf16_RNE(fp16 d))")
        t = q["output.weight"]
        step = 8192
        blob_all = nx.get_slice("lm_head.weight")
        mx, num, den, codes_ok, scale_ok = 0.0, 0.0, 0.0, True, True
        for r0 in range(0, vocab, step):
            r1 = min(vocab, r0 + step)
            w, codes = decode_head_q8(blob_all[r0 // HEAD_ROWS:r1 // HEAD_ROWS].numpy())
            data = t.data.reshape(vocab, -1)[r0:r1]
            gcodes = gguf_q8_codes(data, D)
            codes_ok &= np.array_equal(codes.astype(np.int8), gcodes)
            d = data.reshape(-1, 34)[:, :2].view(np.float16).astype(np.float32).reshape(r1 - r0, D // 32)
            scale_ok &= np.array_equal(w, np.repeat(bf16_rne(d), 32, axis=1) * gcodes.astype(np.float32))
            ref = np.repeat(d, 32, axis=1) * gcodes.astype(np.float32)
            dd = (w - ref).astype(np.float64)
            mx = max(mx, float(np.abs(dd).max()))
            num += float((dd ** 2).sum())
            den += float((ref.astype(np.float64) ** 2).sum())
        if not scale_ok:
            fail("lm_head scales are not bf16_RNE(fp16 d)")
        row("lm_head.weight", "same" if codes_ok else "DIFF", mx, (num / den) ** 0.5,
            "scale bf16_RNE(fp16 d)" if scale_ok else "SCALE MISMATCH")

    print("\n| tensor | codes | max abs diff | rel L2 | note |\n|---|---|---|---|---|")
    for name, codes, mxa, rel, note in rows_out:
        print(f"| {name} | {codes} | {mxa:.3e} | {rel:.3e} | {note} |")
    print()
    if failures:
        print(f"{len(failures)} FAILURES")
        raise SystemExit(1)
    print("ALL CHECKS PASSED")


def gdeq_bf16(raw: np.ndarray) -> np.ndarray:
    """GGUFReader hands BF16 data as raw bytes; widen to float32."""
    return bf16_bytes_to_f32(np.ascontiguousarray(raw).view(np.uint8)).reshape(raw.shape[0], -1)


if __name__ == "__main__":
    main()
