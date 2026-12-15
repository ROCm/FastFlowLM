#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Every tensor of Qwen/Qwen3.5-2B or -4B, one row each, for precision.md.

Reads the safetensors headers over HTTP (range requests: 8-byte length, then
the JSON header) and, when given, the local GGUF's header (gguf package).
Writes the table rows and the summary to stdout.

  <converter venv>/bin/python -I tools/list_weights.py [--size 2B|4B] [--gguf <file>] > rows.md
"""
import argparse
import fnmatch
import json
import re
import struct
import urllib.request

# Per size: Q heads, GDN qk / v heads (config.json of Qwen/Qwen3.5-<size>).
SIZES = {"2B": (8, 16, 16), "4B": (16, 16, 32)}
REV = "main"

# Rules over q4nx names, first match wins (request.md, then the plan stage).
RULES = [
    ("model.layers.*.linear_attn.ssm_alpha_proj.weight", "BF16"),
    ("model.layers.*.linear_attn.ssm_beta_proj.weight", "BF16"),
    ("model.layers.*.self_attn.*_proj.weight", "Q4_K"),
    ("model.layers.*.mlp.*_proj.weight", "Q4_K"),
    ("model.layers.*.linear_attn.qkv_proj.weight", "Q4_K"),
    ("model.layers.*.linear_attn.ssm_out_proj.weight", "Q4_K"),
    ("lm_head.weight", "Q4_K"),
    ("model.layers.*.linear_attn.ssm_a", "FP32"),
    ("model.layers.*.linear_attn.ssm_dt.bias", "FP32"),
    ("model.embed_tokens.weight", "Q6_K"),
    ("model.visual.*", "BF16"),
    ("model.*norm*", "BF16"),
    ("model.layers.*.linear_attn.ssm_conv1d.weight", "BF16"),
    ("-", "skip"),
]

BYTES = {"BF16": 2.0, "FP32": 4.0, "Q8_0": 34 / 32, "Q6_K": 210 / 256, "Q4_K": 144 / 256, "skip": 0.0}


def http_range(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req) as r:
        return r.read()


def safetensors_header(url):
    n = struct.unpack("<Q", http_range(url, 0, 7))[0]
    h = json.loads(http_range(url, 8, 8 + n - 1))
    h.pop("__metadata__", None)
    return h


def names(hf, size):
    """HF name -> (q4nx name, GGUF name, note). '-' = not converted."""
    qh, nk, nv = SIZES[size]
    t5 = nv != nk   # V heads reordered (GGUF tiled -> HF grouped) only when there are more v than qk heads
    if hf.startswith("mtp."):
        return "-", "-", "MTP head: not used (no speculative decoding)"
    if hf.startswith("model.visual."):
        return hf, "(not in GGUF)", "vision tower, from the HF checkpoint"
    m = re.match(r"model\.language_model\.(.*)", hf)
    s = m.group(1)
    if s == "embed_tokens.weight":
        return "model.embed_tokens.weight", "token_embd.weight", "tied: lm_head.weight is made from it"
    if s == "norm.weight":
        return "model.norm.weight", "output_norm.weight", "1 + w in GGUF"
    m = re.match(r"layers\.(\d+)\.(.*)", s)
    b, t = m.group(1), m.group(2)
    L = f"model.layers.{b}."
    G = f"blk.{b}."
    table = {
        "input_layernorm.weight": (L + "input_layernorm.weight", G + "attn_norm.weight", "1 + w in GGUF"),
        "post_attention_layernorm.weight": (L + "post_attention_layernorm.weight", G + "post_attention_norm.weight", "1 + w in GGUF"),
        "mlp.gate_proj.weight": (L + "mlp.gate_up_proj.weight", G + "ffn_gate.weight", "gate rows of the GLU panels (32 gate | 32 up)"),
        "mlp.up_proj.weight": (L + "mlp.gate_up_proj.weight", G + "ffn_up.weight", "up rows of the GLU panels (32 gate | 32 up)"),
        "mlp.down_proj.weight": (L + "mlp.down_proj.weight", G + "ffn_down.weight", ""),
        "self_attn.q_proj.weight": (L + "self_attn.q_proj.weight", G + "attn_q.weight", f"rows reordered to [q {qh}x256 | gate {qh}x256]"),
        "self_attn.k_proj.weight": (L + "self_attn.k_proj.weight", G + "attn_k.weight", ""),
        "self_attn.v_proj.weight": (L + "self_attn.v_proj.weight", G + "attn_v.weight", ""),
        "self_attn.o_proj.weight": (L + "self_attn.o_proj.weight", G + "attn_output.weight", ""),
        "self_attn.q_norm.weight": (L + "self_attn.q_norm.weight", G + "attn_q_norm.weight", "1 + w in GGUF"),
        "self_attn.k_norm.weight": (L + "self_attn.k_norm.weight", G + "attn_k_norm.weight", "1 + w in GGUF"),
        "linear_attn.in_proj_qkv.weight": (L + "linear_attn.qkv_proj.weight", G + "attn_qkv.weight", "v rows to grouped V-head order" if t5 else ""),
        "linear_attn.in_proj_z.weight": (L + "self_attn.gate_proj.weight", G + "attn_gate.weight", "z (gate of the gated norm)" + ("; V heads grouped order" if t5 else "")),
        "linear_attn.in_proj_a.weight": (L + "linear_attn.ssm_alpha_proj.weight", G + "ssm_alpha.weight", f"stored transposed [D][{nv}]" + ("; V heads to grouped order" if t5 else "")),
        "linear_attn.in_proj_b.weight": (L + "linear_attn.ssm_beta_proj.weight", G + "ssm_beta.weight", f"stored transposed [D][{nv}]" + ("; V heads to grouped order" if t5 else "")),
        "linear_attn.A_log": (L + "linear_attn.ssm_a", G + "ssm_a", "GGUF holds -exp(A_log)" + ("; V heads to grouped order" if t5 else "")),
        "linear_attn.dt_bias": (L + "linear_attn.ssm_dt.bias", G + "ssm_dt.bias", "V heads to grouped order" if t5 else ""),
        "linear_attn.conv1d.weight": (L + "linear_attn.ssm_conv1d.weight", G + "ssm_conv1d.weight", f"stored [TAPS 4][{(2 * nk + nv) * 128}]" + ("; v channels to grouped order" if t5 else "")),
        "linear_attn.norm.weight": (L + "linear_attn.ssm_norm.weight", G + "ssm_norm.weight", "w as is (no 1 +)"),
        "linear_attn.out_proj.weight": (L + "linear_attn.ssm_out_proj.weight", G + "ssm_out.weight", "columns to grouped V-head order" if t5 else ""),
    }
    return table[t]


def precision(q4nx):
    for pat, p in RULES:
        if fnmatch.fnmatchcase(q4nx, pat):
            return p
    raise SystemExit(f"no rule for {q4nx}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="2B", choices=sorted(SIZES))
    ap.add_argument("--gguf")
    ap.add_argument("--index", default=None, help="local model.safetensors.index.json (else fetched)")
    a = ap.parse_args()
    URL = f"https://huggingface.co/Qwen/Qwen3.5-{a.size}/resolve/{REV}/"

    if a.index:
        index = json.load(open(a.index))
    else:
        index = json.loads(urllib.request.urlopen(URL + "model.safetensors.index.json").read())
    shards = sorted(set(index["weight_map"].values()))
    hdr = {}
    for s in shards:
        hdr.update(safetensors_header(URL + s))

    gg = {}
    if a.gguf:
        from gguf import GGUFReader
        for t in GGUFReader(a.gguf).tensors:
            gg[t.name] = (t.tensor_type.name, int(t.n_elements))

    def key(n):  # layer-major, then name
        m = re.search(r"\.(\d+)\.", n)
        return (n.split(".")[1] if n.startswith("model.") else n.split(".")[0], int(m.group(1)) if m else -1, n)

    rows, total, per = [], 0, {}
    dt_bytes = {"BF16": 2, "F32": 4, "F16": 2}
    src_bytes = 0
    for i, hf in enumerate(sorted(hdr, key=key), 1):
        h = hdr[hf]
        shape = h["shape"]
        n = 1
        for d in shape:
            n *= d
        total += n
        src_bytes += n * dt_bytes[h["dtype"]]
        q4, gn, note = names(hf, a.size)
        g = gg.get(gn, ("-", 0))[0] if gn not in ("-", "(not in GGUF)") else "-"
        p = precision(q4)
        c = per.setdefault(p, [0, 0, 0])
        c[0] += 1
        c[1] += n
        c[2] += n * BYTES[p]
        if g in ("Q5_K", "Q6_K") and p == "Q4_K":
            note = (note + "; " if note else "") + f"re-quantize {g} -> Q4_K"
        if g == "Q8_0" and p == "BF16":
            note = (note + "; " if note else "") + "dequantize Q8_0 -> BF16"
        rows.append(f"| {i} | {hf} | {q4} | {'x'.join(map(str, shape))} | {n} | {h['dtype']} | {g} | {p} | {p} | {note} |")

    # Derived: lm_head (tied), not a checkpoint tensor.
    emb = hdr["model.language_model.embed_tokens.weight"]["shape"]
    n_lm = emb[0] * emb[1]
    print(f"<!-- {len(hdr)} tensors in {len(shards)} shards; {total} parameters; source bytes {src_bytes} "
          f"(index total_size {index['metadata']['total_size']}) -->")
    print("\n## Summary\n")
    print("| precision | tensors | parameters | bytes on device |")
    print("|---|---|---|---|")
    tot_b = 0
    for p in ["Q4_K", "Q6_K", "BF16", "FP32", "skip"]:
        if p in per:
            c = per[p]
            print(f"| {p} | {c[0]} | {c[1]} | {int(c[2])} |")
            tot_b += c[2]
    lm_b = n_lm * BYTES["Q4_K"]
    print(f"| Q4_K (derived lm_head.weight, tied) | 1 | {n_lm} | {int(lm_b)} |")
    print(f"| total | {len(hdr)} + 1 derived | {total} + {n_lm} | {int(tot_b + lm_b)} |")
    print("\n## Tensors (every one, every layer)\n")
    print("| # | HF name | q4nx name | shape | params | source dtype | GGUF type | proposed | chosen | note |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))
    print(f"| D1 | (tied: model.language_model.embed_tokens.weight) | lm_head.weight | {emb[0]}x{emb[1]} | {n_lm} | - | Q6_K (token_embd) | Q4_K | Q4_K | derived, not a checkpoint tensor: re-quantize token_embd Q6_K -> Q4_K |")


if __name__ == "__main__":
    main()
