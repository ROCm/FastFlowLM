# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Reference tensors for host/host.cpp, from transformers (fp32) on the upstream GGUF.

usage: python ref_gen.py <model.gguf> <prompt.txt> [--layers 0 13 27] [--max-tokens 1024] [--hidden-pad 1024] [--out FILE]

--hidden-pad: the 0.5B package is zero-padded to hidden 1024 (896 real); its residual stream carries zeros in the
pad lanes, so the layer input / output and the LM-head input are written zero-padded to that width.
"""

import argparse
import hashlib
import os

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

# the converter repeats each KV head this many times (2 -> 4 heads), see FLM_Q4NX_Converter sweep_next_edit.py
KV_REPEAT = 2


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("prompt")
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 13, 27])
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--hidden-pad", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "SWEEP_NEXT_EDIT_1_5B_ref.safetensors"))
    args = ap.parse_args()

    folder, name = os.path.split(os.path.abspath(args.gguf))
    tokenizer = AutoTokenizer.from_pretrained(folder, gguf_file=name)
    model = AutoModelForCausalLM.from_pretrained(folder, gguf_file=name, dtype=torch.float32)
    model.eval()

    text = open(args.prompt, encoding="utf-8").read()
    print("prompt sha256:", hashlib.sha256(text.encode("utf-8")).hexdigest())
    input_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][:, : args.max_tokens]
    T = input_ids.shape[1]
    print("tokens:", T)

    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    kv_heads = cfg.num_key_value_heads

    def pad(x):
        extra = max(args.hidden_pad - x.shape[-1], 0)
        return torch.nn.functional.pad(x, (0, extra))

    captured = {}

    def keep(key):
        def hook(module, inputs, output):
            captured[key] = output[0] if isinstance(output, tuple) else output
        return hook

    def keep_input(key):
        def hook(module, args_, kwargs):
            captured[key] = args_[0] if args_ else kwargs["hidden_states"]
        return hook

    layers = model.model.layers
    last = len(layers) - 1
    for i in sorted(set(args.layers + [last])):
        layer = layers[i]
        layer.register_forward_pre_hook(keep_input(f"layer_{i}_input"), with_kwargs=True)
        layer.register_forward_hook(keep(f"layer_{i}_output"))
        layer.self_attn.k_proj.register_forward_hook(keep(f"layer_{i}_k"))
        layer.self_attn.v_proj.register_forward_hook(keep(f"layer_{i}_v"))

    with torch.no_grad():
        model(input_ids)
        position_ids = torch.arange(T).unsqueeze(0)
        cos, sin = model.model.rotary_emb(captured["layer_0_input"], position_ids)
        cos = cos[0][:, None, :]
        sin = sin[0][:, None, :]

        tensors = {"input_ids": input_ids[0].to(torch.int32).contiguous()}
        for i in args.layers:
            k = captured[f"layer_{i}_k"][0].view(T, kv_heads, head_dim)
            v = captured[f"layer_{i}_v"][0].view(T, kv_heads, head_dim)
            k = k * cos + rotate_half(k) * sin
            # the kernel stores RoPE(k + bk) - bk (kernels/rope.cc): same softmax, much smaller logits
            k = k - layers[i].self_attn.k_proj.bias.view(kv_heads, head_dim)
            k = k.repeat_interleave(KV_REPEAT, dim=1).reshape(T, -1)
            v = v.repeat_interleave(KV_REPEAT, dim=1).reshape(T, -1)
            tensors[f"layer_{i}_input"] = pad(captured[f"layer_{i}_input"][0]).to(torch.bfloat16).contiguous()
            tensors[f"layer_{i}_output"] = pad(captured[f"layer_{i}_output"][0]).to(torch.bfloat16).contiguous()
            tensors[f"layer_{i}_k_cache"] = k.to(torch.bfloat16).contiguous()
            tensors[f"layer_{i}_v_cache"] = v.to(torch.bfloat16).contiguous()

        head_x = captured[f"layer_{last}_output"][0, -1].to(torch.bfloat16)
        logits = model.lm_head(model.model.norm(head_x.float()))
        tensors["lm_head_x"] = pad(head_x).contiguous()
        tensors["lm_head_logits"] = logits.to(torch.bfloat16).contiguous()
        print("lm_head top-1:", int(logits.argmax()))

    save_file(tensors, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
