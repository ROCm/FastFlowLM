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

    python package_d1_omni.py --hf DIR --out DIR [--flm-version X.Y.Z] [--no-perms]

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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", required=True, help="HF LiquidAI/d1-omni-600M folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--flm-version", default=None)
    ap.add_argument("--no-perms", action="store_true", help="skip channel_perms() (the engine then keeps HF order)")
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
    save_file(tensors, os.path.join(args.out, "model.safetensors"), metadata={"format": "pt"})

    with open(os.path.join(args.hf, "config.json")) as f:
        cfg = json.load(f)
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
