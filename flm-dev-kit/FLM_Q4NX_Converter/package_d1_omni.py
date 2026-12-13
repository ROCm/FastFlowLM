# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Package the HF d1-omni-600M checkpoint (FP32) as a FastFlowLM NPU2 folder (D1-Omni-600M-NPU2).

    model.safetensors      every matmul weight (2-D Linear weights, the head's in_proj_weight, the audio 1x1
                           pointwise convs) and the token embedding as bf16 (round to nearest even of the FP32
                           value), except the audio encoder's (audio.encoder.*), which stay FP32; every other tensor
                           (norms, biases, depthwise / subsampling convs, position tables, type_emb, BatchNorm
                           statistics) kept FP32. All under their HF names, shapes unchanged.
    config.json            the HF config.json, plus "flm_version" when --flm-version is given
    tokenizer.json         copied from the HF folder
    tokenizer_config.json  copied from the HF folder

    model.safetensors also carries npu_perm.encoder.layers.{i}.{op,out,ffn,w2} (int32): the input channel order the
    engine uses for each trunk matmul (op = conv in_proj / attention q|k|v, out = conv / attention out_proj,
    ffn = w1|w3, w2 = w2). See channel_perms().

    With --bfp16 each of those NPU weights is stored already encoded instead, as <HF name>.bfp16 (uint8 [N, K / 8 * 9],
    the audio encoder's [N, 2K / 8 * 9]): the rows the engine would pack at load, bit for bit, so it only copies them
    (faster load, smaller file). The token embedding, head.scorer.1 and the audio position projection (the host
    multiplies with those) keep their bf16 / FP32 form. See npu_bfp16().

    python package_d1_omni.py --hf DIR --out DIR [--flm-version X.Y.Z] [--no-perms] [--bfp16]

Why bf16 and not q4nx: the model was trained in FP32 and its decisions sit close to 0.5 more often than an LLM's
next token; Q4 weights flip ~15 % of the answers and Q8_0 more than bf16 does, so the engine packs these bf16
weights to bfp16 once at load and multiplies with fp32 accumulation.

Why the audio encoder keeps FP32: bfp16 rounding of its weights moves a few rows of a long clip a lot, so the engine
multiplies with W plus its bfp16 rounding rest (two bfp16 terms, ~15 significant bits). That only helps if W itself
has more than bf16's 8 bits; from bf16 weights those rows still miss (+218 MB for the package).
"""
import argparse
import json
import os
import shutil

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Calibration requests for channel_perms(): plain text outside the evaluation suite, (state, questions).
CALIB = [
    ("The quarterly report shows revenue up 12% while operating costs fell, driven by lower shipping rates.",
     {"trend": {"type": "choice", "instructions": "Overall direction?", "criteria": ["improving", "flat", "worsening"]}}),
    ("Hi, my order #4411 arrived with a cracked screen. I'd like a replacement, not a refund. Thanks, Dana",
     {"intent": {"type": "choice", "instructions": "What does the customer want?", "criteria": ["refund", "replacement", "information"]},
      "urgent": {"type": "noul", "instructions": "Is this urgent?"}}),
    ({"user": "alex", "cart": [{"sku": "A-12", "qty": 2}, {"sku": "B-7", "qty": 1}], "coupon": None, "total": 54.9},
     {"valid": {"type": "noul", "instructions": "Is the cart complete enough to check out?"}}),
    ("def mean(xs):\n    return sum(xs) / len(xs)\n\nprint(mean([]))",
     {"bug": {"type": "noul", "instructions": "Does this code crash?"},
      "quality": {"type": "score", "instructions": "Rate the code quality.", "criteria": ["poor", "fair", "good", "excellent"]}}),
    ("Der Zug nach Berlin hat heute leider 40 Minuten Verspätung wegen einer Signalstörung.",
     {"lang": {"type": "choice", "instructions": "Language of the text?", "criteria": ["English", "German", "French", "Spanish"]}}),
    ("Patient reports mild headache for two days, no fever, normal blood pressure, sleeping poorly.",
     {"triage": {"type": "score", "instructions": "How serious is this?", "criteria": ["routine", "soon", "urgent", "emergency"]}}),
    ("I absolutely loved the first half of the movie, but the ending felt rushed and made no sense.",
     {"sentiment": {"type": "score", "instructions": "Overall sentiment.", "criteria": ["negative", "mixed", "positive"]}}),
    ("Step 1: preheat oven to 200C. Step 2: mix flour, sugar and eggs. Step 3: bake for 25 minutes.",
     {"topic": {"type": "choice", "instructions": "What is this?", "criteria": ["recipe", "manual", "story", "news"]},
      "complete": {"type": "noul", "instructions": "Are the instructions complete?"}}),
    ("SELECT name, COUNT(*) FROM orders GROUP BY name HAVING COUNT(*) > 5 ORDER BY 2 DESC;",
     {"kind": {"type": "choice", "instructions": "Which language?", "criteria": ["SQL", "Python", "Bash"]}}),
    ("Meeting moved to Thursday 3pm, room 4B. Please bring the signed contracts and the budget draft.",
     {"action": {"type": "noul", "instructions": "Does the reader need to do something?"},
      "tone": {"type": "choice", "instructions": "Tone?", "criteria": ["formal", "casual", "angry"]}}),
    ("Error: connection refused at 10.0.0.12:5432 after 3 retries; falling back to read-only cache.",
     {"sev": {"type": "score", "instructions": "Severity?", "criteria": ["info", "warning", "error", "critical"]}}),
    ("La reunión fue productiva: acordamos el presupuesto y el calendario del proyecto para marzo.",
     {"outcome": {"type": "noul", "instructions": "Was an agreement reached?"}}),
]

# perm name -> the HF linear whose input it orders (conv layer, attention layer); q/k/v and w1/w3 share an input
PERM_SOURCES = {"op": ("conv.in_proj", "self_attn.q_proj"), "out": ("conv.out_proj", "self_attn.out_proj"),
                "ffn": ("feed_forward.w1",) * 2, "w2": ("feed_forward.w2",) * 2}


def channel_perms(hf_dir: str) -> dict:
    """Input channel order for every trunk matmul: channels sorted by descending mean square over CALIB (FP32 model).

    The NPU packs activations and weights to bfp16, where 8 consecutive channels share one exponent. A few channels
    of the trunk carry values 10-100x larger than the rest, and a block holding one of them flushes its small
    neighbours to zero. Reordering the input channels of x and the columns of W the same way leaves x W^T unchanged
    but puts channels of like magnitude in the same block.
    """
    from transformers import AutoModel   # only the packager needs the HF (trust_remote_code) model
    model = AutoModel.from_pretrained(hf_dir, trust_remote_code=True, dtype=torch.float32).eval()
    stats, hooks = {}, []
    for i, layer in enumerate(model.encoder.layers):
        for key, srcs in PERM_SOURCES.items():
            src = srcs[0] if hasattr(layer, "conv") else srcs[1]
            lin = layer.get_submodule(src)

            def hook(mod, inp, name=f"npu_perm.encoder.layers.{i}.{key}"):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                stats[name] = stats.get(name, 0) + x.pow(2).sum(0)
            hooks.append(lin.register_forward_pre_hook(hook))
    with torch.no_grad():
        for state, qs in CALIB:   # choice criteria lists -> {name: name}, the form system_one takes
            qs = {k: {**v, "criteria": {c: c for c in v["criteria"]}} if v["type"] == "choice" else v for k, v in qs.items()}
            model.system_one(state, qs)
    for h in hooks:
        h.remove()
    return {name: torch.argsort(s, descending=True).to(torch.int32).contiguous() for name, s in stats.items()}


def is_matmul_weight(name: str, shape) -> bool:
    """True for the tensors the NPU multiplies with (stored bf16 outside the audio encoder)."""
    if name == "encoder.embed_tokens.weight":
        return True
    if "position_embedding" in name or "type_emb" in name:
        return False
    if name.endswith("in_proj_weight"):
        return True
    if not name.endswith(".weight"):
        return False
    # Linear [N, K] or a 1x1 conv [N, K, 1]; depthwise [C, 1, k] and 2-D convs [C, 1, 3, 3] stay FP32
    return len(shape) == 2 and min(shape) >= 64 or len(shape) == 3 and shape[-1] == 1 and shape[1] > 1


def bf16_bits(t: torch.Tensor) -> np.ndarray:
    """The bf16 bits of t (round to nearest even), uint16."""
    return t.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)


def encode_bfp16(v: np.ndarray) -> np.ndarray:
    """bf16 bits [N, K] -> bfp16 [N, K / 8 * 9]: each 8 consecutive values as their largest exponent byte, then 8 int8
    mantissas scaled to it (round to nearest even, 127 at most). Bit for bit the engine's seqg::encode_block."""
    N, K = v.shape
    b = v.reshape(N, K // 8, 8).astype(np.int64)
    ex = (b >> 7) & 0xFF
    mx = ex.max(axis=2, keepdims=True)
    mag = ((b & 0x7F) << 16) | np.where(ex > 0, 0x800000, 0)
    s = np.where(b & 0x8000, -mag, mag)
    sh = np.minimum(17 + mx - ex, 31)
    q = s >> sh   # arithmetic: floor, as the engine's int32 shift
    rem, half = s - (q << sh), 1 << (sh - 1)
    q = np.minimum(q + ((rem > half) | ((rem == half) & ((q & 1) == 1))), 127)
    out = np.empty((N, K // 8, 9), np.uint8)
    out[:, :, 0] = mx[:, :, 0]
    out[:, :, 1:] = q & 0xFF
    return out.reshape(N, K // 8 * 9)


def exact_bfp16(w: torch.Tensor) -> np.ndarray:
    """FP32 W [N, K] -> [N, 2K / 8 * 9]: the bfp16 of bf16(W), then of bf16(W minus that bfp16's value): W to ~15
    significant bits in two terms the engine multiplies with A twice (its add_exact_weight)."""
    w = w.float().contiguous()
    N, K = w.shape
    hi = encode_bfp16(bf16_bits(w))
    blk = hi.reshape(N, K // 8, 9)
    value = np.ldexp(blk[:, :, 1:].view(np.int8).astype(np.float32), blk[:, :, :1].astype(np.int32) - 133)
    assert value.dtype == np.float32
    rest = w.numpy().reshape(N, K // 8, 8) - value
    return np.concatenate([hi, encode_bfp16(bf16_bits(torch.from_numpy(rest.reshape(N, K))))], axis=1)


def npu_bfp16(tensors: dict, cfg: dict) -> int:
    """Replace every weight the NPU multiplies with by <name>.bfp16 (uint8 [N, K / 8 * 9], exact ones [N, 2K / 8 * 9]):
    its rows as the engine packs them, so the engine copies them instead of encoding. Each row is in the engine's
    channel order (npu_perm applied, the trunk FFN's hidden order folded into w1 / w3 rows and w2 columns), with the
    engine's load-time transforms done here: the audio feed-forward linear2 x 0.5, the subsampling output's columns as
    (frequency, channel). Returns the bytes saved."""
    before = sum(t.numel() * t.element_size() for t in tensors.values())

    def put(name, enc):
        del tensors[name]
        tensors[name + ".bfp16"] = torch.from_numpy(np.ascontiguousarray(enc))

    def bf16(name, kperm=None, rows=None, cols=None):   # a bf16 weight as is (its order changed)
        w = tensors[name]
        w = w.reshape(w.shape[0], -1)
        if rows is not None:
            w = w[rows]
        if cols is not None:
            w = w[:, cols]
        if kperm is not None:
            w = w[:, kperm.long()]
        put(name, encode_bfp16(bf16_bits(w)))

    tc = cfg["text_config"]
    for i, kind in enumerate(tc["layer_types"]):
        p = f"encoder.layers.{i}."
        perm = {k: tensors.get(f"npu_perm.{p}{k}") for k in ("op", "out", "ffn", "w2")}
        if kind == "full_attention":
            for m in ("q", "k", "v"):
                bf16(f"{p}self_attn.{m}_proj.weight", perm["op"])
            bf16(f"{p}self_attn.out_proj.weight", perm["out"])
        else:
            bf16(f"{p}conv.in_proj.weight", perm["op"])
            bf16(f"{p}conv.out_proj.weight", perm["out"])
        hid = None if perm["w2"] is None else perm["w2"].long()   # hidden unit k = checkpoint unit hid[k]
        bf16(f"{p}feed_forward.w1.weight", perm["ffn"], rows=hid)
        bf16(f"{p}feed_forward.w3.weight", perm["ffn"], rows=hid)
        bf16(f"{p}feed_forward.w2.weight", cols=hid)
    for i in range(cfg["head_layers"]):
        p = f"head.head.layers.{i}."
        for name in ("self_attn.in_proj_weight", "self_attn.out_proj.weight", "linear1.weight", "linear2.weight"):
            bf16(p + name)

    if "vision_config" in cfg:
        t = "vision.tower.vision_model."
        bf16(t + "embeddings.patch_embedding.weight")
        for i in range(cfg["vision_config"]["num_hidden_layers"]):
            p = f"{t}encoder.layers.{i}."
            for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                bf16(f"{p}self_attn.{name}.weight")
            bf16(p + "mlp.fc1.weight")
            bf16(p + "mlp.fc2.weight")
        bf16("vision.projector.linear_1.weight")
        bf16("vision.projector.linear_2.weight")

    if "audio_config" in cfg:   # the encoder's weights exact (FP32 in the bf16 package), the adapter's bf16
        def exact(name, scale=1.0, cols=None):
            w = tensors[name].float()
            w = w.reshape(w.shape[0], -1) * scale   # a power of 2: exact
            put(name, exact_bfp16(w if cols is None else w[:, cols]))

        pre = "audio.encoder.pre_encode."
        exact(pre + "conv.3.weight")
        exact(pre + "conv.6.weight")
        D, F3 = tensors[pre + "out.weight"].shape[0], 16
        CH = tensors[pre + "out.weight"].shape[1] // F3
        exact(pre + "out.weight", cols=torch.arange(CH * F3).reshape(CH, F3).t().reshape(-1))   # column f CH + c = c F3 + f
        for i in range(cfg["audio_config"]["n_layers"]):
            p = f"audio.encoder.layers.{i}."
            for ff in ("feed_forward1", "feed_forward2"):
                exact(f"{p}{ff}.linear1.weight")
                exact(f"{p}{ff}.linear2.weight", 0.5)   # x + 0.5 FF(x)
            for name in ("linear_q", "linear_k", "linear_v", "linear_out"):
                exact(f"{p}self_attn.{name}.weight")
            exact(f"{p}conv.pointwise_conv1.weight")
            exact(f"{p}conv.pointwise_conv2.weight")
        for name in ("adapter.linear_1", "adapter.linear_2", "residual.down", "residual.up"):
            bf16(f"audio.{name}.weight")
    return before - sum(t.numel() * t.element_size() for t in tensors.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", required=True, help="HF LiquidAI/d1-omni-600M folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--flm-version", default=None)
    ap.add_argument("--no-perms", action="store_true", help="skip channel_perms() (the engine then keeps HF order)")
    ap.add_argument("--bfp16", action="store_true", help="store the NPU's weights pre-encoded (npu_bfp16())")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tensors, n16, n32 = {}, 0, 0
    with safe_open(os.path.join(args.hf, "model.safetensors"), "pt") as f:
        for name in f.keys():
            t = f.get_tensor(name)
            if t.dtype == torch.int64:       # BatchNorm num_batches_tracked: unused at inference
                continue
            if is_matmul_weight(name, tuple(t.shape)) and not name.startswith("audio.encoder."):
                tensors[name] = t.to(torch.bfloat16).contiguous()
                n16 += t.numel()
            else:
                tensors[name] = t.float().contiguous()
                n32 += t.numel()
    if not args.no_perms:
        tensors.update(channel_perms(args.hf))
    with open(os.path.join(args.hf, "config.json")) as f:
        cfg = json.load(f)
    if args.bfp16:
        print(f"bfp16: {npu_bfp16(tensors, cfg) / 1e6:.1f} MB smaller")
    save_file(tensors, os.path.join(args.out, "model.safetensors"), metadata={"format": "pt"})

    cfg.pop("auto_map", None)               # no Python code ships with the NPU folder
    if args.flm_version:
        cfg["flm_version"] = args.flm_version
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(os.path.join(args.hf, name), os.path.join(args.out, name))
    size = os.path.getsize(os.path.join(args.out, "model.safetensors"))
    print(f"{len(tensors)} tensors: {n16:,} bf16 + {n32:,} fp32 values, model.safetensors {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
