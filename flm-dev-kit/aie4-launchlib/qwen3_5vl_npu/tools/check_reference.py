#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Check reference.py against transformers' own Qwen3.5 classes (random weights, CPU).

transformers is not installed: the needed classes are exec'd from the
downloaded modeling_qwen3_5.py with stub imports.

  <converter venv>/bin/python -I tools/check_reference.py <modeling_qwen3_5.py> [2B|4B]

modeling_qwen3_5.py: transformers 46b887d9, src/transformers/models/qwen3_5/modeling_qwen3_5.py
(raw.githubusercontent.com/huggingface/transformers/46b887d9705c6107cec7ed3335cd63cf93f33a23/...).
The size (default 2B) picks reference.py's numbers (QWEN35_SIZE).

Per layer kind (linear, full attention), fp32 and bf16: prefill L = 5 from
an empty state, then one decode token on the carried state / cache, the
second prefill (L = 3) after it with M-RoPE positions; the rope rows; the
vision block, rotary and merger.
"""
import ast
import math
import os
import sys
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if len(sys.argv) > 2:
    os.environ["QWEN35_SIZE"] = sys.argv[2]   # before reference reads it
import reference as R  # noqa: E402

torch.manual_seed(0)
NEED = {
    "Qwen3_5VisionRotaryEmbedding", "Qwen3_5TextRotaryEmbedding", "Qwen3_5RMSNormGated",
    "causal_conv1d_update", "causal_conv1d_fn", "l2norm", "torch_chunk_gated_delta_rule",
    "torch_recurrent_gated_delta_rule", "Qwen3_5GatedDeltaNet", "rotate_half", "apply_rotary_pos_emb",
    "repeat_kv", "eager_attention_forward", "Qwen3_5Attention", "Qwen3_5MLP", "Qwen3_5RMSNorm",
    "Qwen3_5DecoderLayer", "Qwen3_5VisionMLP", "Qwen3_5VisionPatchEmbed", "Qwen3_5VisionPatchMerger",
    "apply_rotary_pos_emb_vision", "Qwen3_5VisionAttention", "Qwen3_5VisionBlock", "apply_mask_to_padding_states",
}


def load_hf(path):
    src = open(path).read()
    tree = ast.parse(src)
    body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in NEED]
    assert {n.name for n in body} == NEED, NEED - {n.name for n in body}

    def deco_factory(*a, **k):
        if len(a) == 1 and callable(a[0]) and not k:
            return a[0]
        return lambda f: f

    class Interfaces:
        @staticmethod
        def get_interface(impl, default):
            return default

    act = {"silu": nn.SiLU(), "gelu_pytorch_tanh": nn.GELU(approximate="tanh")}
    ns = dict(
        torch=torch, nn=nn, F=F, ACT2FN=act, Callable=object, Cache=object, Unpack=lambda *a: None,
        TransformersKwargs=dict, FlashAttentionKwargs=dict, GradientCheckpointingLayer=nn.Module,
        use_kernel_forward_from_hub=deco_factory, use_kernel_func_from_hub_with_fallback=deco_factory,
        use_kernelized_func=deco_factory, force_accelerate_hooks=deco_factory, auto_docstring=deco_factory,
        dynamic_rope_update=lambda f: f, is_torchdynamo_exporting=lambda: False,
        ALL_ATTENTION_FUNCTIONS=Interfaces, is_flash_attention_requested=lambda c: False,
        get_max_seqlen=lambda *a, **k: None, ROPE_INIT_FUNCTIONS={}, Qwen3_5Config=object,
        Qwen3_5TextConfig=object, Qwen3_5VisionConfig=object,
    )
    # Annotations referencing names we do not define are fine (not evaluated at exec).
    mod = ast.Module(body=body, type_ignores=[])
    exec(compile(mod, path, "exec"), ns)
    return types.SimpleNamespace(**{k: ns[k] for k in NEED})


def text_cfg():
    c = types.SimpleNamespace(
        hidden_size=R.D, intermediate_size=R.I, rms_norm_eps=R.EPS, num_attention_heads=R.Q_HEADS,
        num_key_value_heads=R.KV_HEADS, head_dim=R.HEAD_DIM, attention_bias=False, attention_dropout=0.0,
        hidden_act="silu", linear_conv_kernel_dim=R.TAPS, linear_key_head_dim=R.DK, linear_value_head_dim=R.DV,
        linear_num_key_heads=R.LIN_QK_HEADS, linear_num_value_heads=R.LIN_V_HEADS, max_position_embeddings=262144,
        rope_parameters={"rope_type": "default", "rope_theta": R.THETA, "partial_rotary_factor": 0.25,
                         "mrope_section": list(R.MROPE_SECTION), "mrope_interleaved": True},
        _attn_implementation="eager",
    )
    c.layer_types = ["linear_attention", "full_attention"]
    return c


class Cache:
    """Just enough of transformers' cache for one GDN layer and one attention layer."""

    def __init__(self):
        self.conv, self.rec, self.k, self.v = {}, {}, {}, {}

    def get_conv_state(self, i, state_idx=0):
        return self.conv.get(i)

    def get_recurrent_state(self, i, state_idx=0):
        return self.rec.get(i)

    def is_recording_past(self, i):
        return False

    def update_conv_state(self, x, i, conv_kernel_size):
        prev = self.conv.get(i)
        full = x if prev is None else torch.cat([prev.to(x.dtype), x], -1)
        keep = full[:, :, -conv_kernel_size:]
        if keep.shape[-1] < conv_kernel_size:
            keep = F.pad(keep, (conv_kernel_size - keep.shape[-1], 0))
        self.conv[i] = keep.clone()
        return full

    def update_recurrent_state(self, s, i):
        self.rec[i] = s

    def update(self, k, v, i):
        if i in self.k:
            self.k[i] = torch.cat([self.k[i], k], 2)
            self.v[i] = torch.cat([self.v[i], v], 2)
        else:
            self.k[i], self.v[i] = k, v
        return self.k[i], self.v[i]


def randomize(m, scale=0.02):
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("A_log"):
                p.copy_(torch.log(torch.empty_like(p).uniform_(1, 16)))
            elif n.endswith("dt_bias"):
                p.copy_(torch.randn_like(p))
            elif "norm" in n and "weight" in n:
                p.copy_(torch.randn_like(p) * 0.1 + (1.0 if n.endswith("linear_attn.norm.weight") else 0.0))
            elif "conv1d" in n:
                p.copy_(torch.randn_like(p) * 0.3)
            else:
                p.copy_(torch.randn_like(p) * scale)


def npw(t):
    return t.detach().float().numpy().copy()


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


RESULTS = []


def report(name, err, tol):
    ok = err <= tol
    RESULTS.append(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name}: rel L2 {err:.2e} (tol {tol:.0e})")


def causal_mask(L, past, dtype):
    m = torch.full((L, past + L), float("-inf"))
    m = torch.triu(m, diagonal=past + 1)
    return m[None, None].to(dtype)


def text_weights(layer, kind):
    w = {"input_norm": npw(layer.input_layernorm.weight), "post_norm": npw(layer.post_attention_layernorm.weight),
         "mlp": {"gate": npw(layer.mlp.gate_proj.weight), "up": npw(layer.mlp.up_proj.weight),
                 "down": npw(layer.mlp.down_proj.weight)}}
    if kind == "full_attention":
        a = layer.self_attn
        w["attn"] = {"q": npw(a.q_proj.weight), "k": npw(a.k_proj.weight), "v": npw(a.v_proj.weight),
                     "o": npw(a.o_proj.weight), "q_norm": npw(a.q_norm.weight), "k_norm": npw(a.k_norm.weight)}
    else:
        a = layer.linear_attn
        w["attn"] = {"qkv": npw(a.in_proj_qkv.weight), "z": npw(a.in_proj_z.weight), "a": npw(a.in_proj_a.weight),
                     "b": npw(a.in_proj_b.weight), "A_log": npw(a.A_log), "dt_bias": npw(a.dt_bias),
                     "conv": npw(a.conv1d.weight).reshape(-1, R.TAPS), "norm": npw(a.norm.weight),
                     "out": npw(a.out_proj.weight)}
    return w


def check_text(hf, dtype):
    tag = "fp32" if dtype == torch.float32 else "bf16"
    rnd = None if dtype == torch.float32 else R.bf16
    tol = 2e-5 if dtype == torch.float32 else 3e-2
    cfg = text_cfg()
    rot = hf.Qwen3_5TextRotaryEmbedding(cfg)
    for li, kind in enumerate(cfg.layer_types):
        layer = hf.Qwen3_5DecoderLayer(cfg, li)
        randomize(layer)
        layer = layer.to(dtype).eval()
        w = text_weights(layer, kind)
        cache = Cache()
        st = ({"k": np.zeros((R.KV_HEADS, 64, R.HEAD_DIM), np.float32),
               "v": np.zeros((R.KV_HEADS, 64, R.HEAD_DIM), np.float32)} if kind == "full_attention" else
              {"conv": np.zeros((R.TAPS - 1, R.CONV_CH), np.float32),
               "S": np.zeros((R.LIN_V_HEADS, R.DK, R.DV), np.float32)})
        pos = 0
        # prefill 5 text tokens, decode 1, then a 3-row chunk with distinct (t, h, w) positions
        steps = [(5, None), (1, None), (3, np.array([[6, 6, 6], [6, 7, 7], [6, 6, 7]]))]
        for L, thw in steps:
            if thw is None:
                thw = np.tile(np.arange(pos, pos + L), (3, 1))
            x = (torch.randn(1, L, R.D) * 1.0).to(dtype)
            pid = torch.tensor(thw)[:, None, :]
            cos, sin = rot(x, pid)
            with torch.no_grad():
                y_hf = layer(x, position_embeddings=(cos, sin),
                             attention_mask=causal_mask(L, pos, dtype) if kind == "full_attention" else None,
                             past_key_values=cache)
            rows = R.rope_rows(thw)
            if rnd is None:
                report(f"{tag} rope rows L {L}", rel(np.concatenate([rows[:, :32], rows[:, 32:]], -1),
                                                      np.concatenate([npw(cos[0, :, :32]), npw(sin[0, :, :32])], -1)), 1e-6)
            y = R.decoder_layer(npw(x[0]), w, kind, st, pos, rows, rnd)
            report(f"{tag} {kind} L {L} at pos {pos}", rel(y, npw(y_hf[0])), tol)
            if kind == "linear_attention":
                report(f"{tag} {kind} state S after L {L}", rel(st["S"], npw(cache.rec[li][0])), tol)
            pos += L
    # head: final norm (1 + w) + tied lm_head (small vocab slice)
    norm = hf.Qwen3_5RMSNorm(R.D, R.EPS)
    randomize(norm)
    norm = norm.to(dtype)
    emb = (torch.randn(512, R.D) * 0.02).to(dtype)
    h = torch.randn(3, R.D).to(dtype)
    with torch.no_grad():
        ref = F.linear(norm(h), emb)
    report(f"{tag} final norm + lm_head", rel(R.head(npw(h), npw(norm.weight), npw(emb), rnd), npw(ref)), tol)


def vision_cfg():
    return types.SimpleNamespace(
        hidden_size=R.V_HID, num_heads=R.V_HEADS, num_attention_heads=R.V_HEADS, intermediate_size=R.V_I,
        hidden_act="gelu_pytorch_tanh", out_hidden_size=R.V_OUT, spatial_merge_size=R.MERGE,
        patch_size=R.PATCH, temporal_patch_size=R.TPATCH, in_channels=3,
        rope_parameters={"rope_type": "axial", "rope_theta": R.V_THETA}, _attn_implementation="eager")


def check_vision(hf, dtype):
    tag = "fp32" if dtype == torch.float32 else "bf16"
    rnd = None if dtype == torch.float32 else R.bf16
    tol = 2e-5 if dtype == torch.float32 else 3e-2
    cfg = vision_cfg()
    gh, gw = 4, 6
    S = gh * gw
    hi, wi = R.vision_positions(gh, gw)
    rot = hf.Qwen3_5VisionRotaryEmbedding(cfg)
    pid = torch.tensor(np.stack([hi, wi], -1))
    x = (torch.randn(S, R.V_HID)).to(dtype)
    cos_hf, sin_hf = rot(x, pid)
    cos, sin = R.vision_rope(hi, wi)
    if rnd is None:
        report("vision rope", rel(np.concatenate([cos, cos], -1), npw(cos_hf)) + rel(np.concatenate([sin, sin], -1), npw(sin_hf)), 1e-6)
    blk = hf.Qwen3_5VisionBlock(cfg)
    randomize(blk)
    with torch.no_grad():
        for n in ("norm1", "norm2"):
            getattr(blk, n).weight.add_(1.0)
    blk = blk.to(dtype).eval()
    with torch.no_grad():
        y_hf = blk(x, cu_seqlens=torch.tensor([0, S], dtype=torch.int32), position_embeddings=(cos_hf, sin_hf))
    w = {"n1_w": npw(blk.norm1.weight), "n1_b": npw(blk.norm1.bias), "n2_w": npw(blk.norm2.weight),
         "n2_b": npw(blk.norm2.bias), "qkv_w": npw(blk.attn.qkv.weight), "qkv_b": npw(blk.attn.qkv.bias),
         "proj_w": npw(blk.attn.proj.weight), "proj_b": npw(blk.attn.proj.bias),
         "fc1_w": npw(blk.mlp.linear_fc1.weight), "fc1_b": npw(blk.mlp.linear_fc1.bias),
         "fc2_w": npw(blk.mlp.linear_fc2.weight), "fc2_b": npw(blk.mlp.linear_fc2.bias)}
    report(f"{tag} vision block S {S}", rel(R.vision_block(npw(x), w, cos, sin, rnd), npw(y_hf)), tol)
    mg = hf.Qwen3_5VisionPatchMerger(cfg, use_postshuffle_norm=False)
    randomize(mg)
    with torch.no_grad():
        mg.norm.weight.add_(1.0)
    mg = mg.to(dtype).eval()
    with torch.no_grad():
        m_hf = mg(x)
    mw = {"n_w": npw(mg.norm.weight), "n_b": npw(mg.norm.bias), "fc1_w": npw(mg.linear_fc1.weight),
          "fc1_b": npw(mg.linear_fc1.bias), "fc2_w": npw(mg.linear_fc2.weight), "fc2_b": npw(mg.linear_fc2.bias)}
    report(f"{tag} vision merger", rel(R.vision_merger(npw(x), mw, rnd), npw(m_hf)), tol)
    pe = hf.Qwen3_5VisionPatchEmbed(cfg)
    randomize(pe)
    pe = pe.to(dtype).eval()
    px = torch.randn(S, 3 * R.TPATCH * R.PATCH * R.PATCH).to(dtype)
    with torch.no_grad():
        p_hf = pe(px)
    report(f"{tag} patch embed", rel(R.patch_embed(npw(px), npw(pe.proj.weight), npw(pe.proj.bias), rnd), npw(p_hf)), tol)


def main():
    hf = load_hf(sys.argv[1])
    for dt in (torch.float32, torch.bfloat16):
        check_text(hf, dt)
        check_vision(hf, dt)
    print(f"Qwen3.5-{R.SIZE}: {sum(RESULTS)}/{len(RESULTS)} PASS")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
