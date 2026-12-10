# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Reference tensors at the kernel seams of Cohere Transcribe 2 Nano's encoder, from transformers (cohere_asr_v2) in bf16 on the CPU.

usage: python -I dump_refs.py MODEL_DIR OUT_DIR WAV[@START:END] [--layers 0,11,23] [--lang fr] [--threads N]

OUT_DIR/L<layer>/ gets float32 .npy files (C order, valid tokens only), named after the seam:
  x_in, x_out                        [n][768]   the block's input and output
  ffn1_norm, ffn1_gate, ffn1_up, ffn1_down      RMSNorm output, the two products [n][2304], down_proj output [n][768]
  ffn2_*                                        the same for the second FFN
  attn_norm                          [n][768]   norm_self_att output
  attn_qp, attn_kp                   [n][768]   q_proj / k_proj outputs (before the QK norm)
  q, k, v                            [n][768]   attention operands: q, k after the per-head RMSNorm and RoPE; v = v_proj output
  attn_o                             [n][768]   attention output (o_proj's input)
  attn_out                           [n][768]   o_proj output
  conv_norm                          [n][768]   norm_conv output
  conv_pw1                           [n][1536]  pointwise_conv1 output
  conv_dw_in, conv_dw, conv_act      [n][768]   GLU output, depthwise conv output, after BatchNorm and SiLU (pointwise_conv2's input)
  conv_out                           [n][768]   pointwise_conv2 output
  w_<parameter>                                 the block's parameters that are not 2-D product weights (norm weights, biases,
                                                depthwise taps [768][9], BatchNorm statistics), e.g. w_conv_depthwise_conv_weight
The run needs transformers main (see FLM_DLL/detail/cohere_asr_npu/README.md for the environment).
"""

import argparse
import os
import sys

import numpy as np
import soundfile as sf
import torch
import transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 as M
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


def f32(t):
    return np.ascontiguousarray(t.detach().to(torch.float32).cpu().numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("clip")
    ap.add_argument("--layers", default="0,11,23")
    ap.add_argument("--lang", default="fr")
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    path, _, cut = a.clip.partition("@")
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == 16000
    audio = audio.mean(axis=1)
    if cut:
        s, e = (float(x) for x in cut.split(":"))
        audio = audio[int(round(s * sr)) : int(round(e * sr))]
    processor = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(a.model, dtype=torch.bfloat16, use_kernels=False).to("cpu").eval()
    inputs = processor.apply_transcription_request(np.ascontiguousarray(audio), language=a.lang)
    feats = inputs["input_features"].to(model.dtype)
    mask = inputs["attention_mask"]
    layers = [int(x) for x in a.layers.split(",")]
    enc = model.model.encoder
    cap = {l: {} for l in layers}
    cur = {"layer": None}
    hooks = []

    def out_hook(l, name, rows=True):
        def fn(mod, args, out):
            cap[l][name] = out[0] if isinstance(out, tuple) else out
        return fn

    def in_hook(l, name):
        def fn(mod, args):
            cap[l][name] = args[0]
        return fn

    for l in layers:
        b = enc.layers[l]
        hooks.append(b.register_forward_pre_hook(lambda mod, args, kwargs, l=l: (cap[l].__setitem__("x_in", kwargs.get("hidden_states", args[0] if args else None)), cur.__setitem__("layer", l))[0], with_kwargs=True))
        hooks.append(b.register_forward_hook(lambda mod, args, out, l=l: (cap[l].__setitem__("x_out", out), cur.__setitem__("layer", None))[0]))
        for j, ff in ((1, b.feed_forward1), (2, b.feed_forward2)):
            hooks.append(getattr(b, f"norm_feed_forward{j}").register_forward_hook(out_hook(l, f"ffn{j}_norm")))
            hooks.append(ff.gate_proj.register_forward_hook(out_hook(l, f"ffn{j}_gate")))
            hooks.append(ff.up_proj.register_forward_hook(out_hook(l, f"ffn{j}_up")))
            hooks.append(ff.down_proj.register_forward_hook(out_hook(l, f"ffn{j}_down")))
        at = b.self_attn
        hooks.append(b.norm_self_att.register_forward_hook(out_hook(l, "attn_norm")))
        hooks.append(at.q_proj.register_forward_hook(out_hook(l, "attn_qp")))
        hooks.append(at.k_proj.register_forward_hook(out_hook(l, "attn_kp")))
        hooks.append(at.v_proj.register_forward_hook(out_hook(l, "v")))
        hooks.append(at.o_proj.register_forward_pre_hook(in_hook(l, "attn_o")))
        hooks.append(at.o_proj.register_forward_hook(out_hook(l, "attn_out")))
        cv = b.conv
        hooks.append(b.norm_conv.register_forward_hook(out_hook(l, "conv_norm")))
        hooks.append(cv.pointwise_conv1.register_forward_hook(lambda mod, args, out, l=l: cap[l].__setitem__("conv_pw1", out.transpose(1, 2))))
        hooks.append(cv.depthwise_conv.register_forward_pre_hook(lambda mod, args, l=l: cap[l].__setitem__("conv_dw_in", args[0].transpose(1, 2))))
        hooks.append(cv.depthwise_conv.register_forward_hook(lambda mod, args, out, l=l: cap[l].__setitem__("conv_dw", out.transpose(1, 2))))
        hooks.append(cv.pointwise_conv2.register_forward_pre_hook(lambda mod, args, l=l: cap[l].__setitem__("conv_act", args[0].transpose(1, 2))))
        hooks.append(cv.pointwise_conv2.register_forward_hook(lambda mod, args, out, l=l: cap[l].__setitem__("conv_out", out.transpose(1, 2))))

    rope = M.apply_rotary_pos_emb

    def rope_capture(q, k, cos, sin, *args, **kwargs):
        q2, k2 = rope(q, k, cos, sin, *args, **kwargs)
        l = cur["layer"]
        if l is not None:  # [1][heads][n][head_dim] -> [1][n][heads * head_dim]
            cap[l]["q"] = q2.transpose(1, 2).reshape(q2.shape[0], q2.shape[2], -1)
            cap[l]["k"] = k2.transpose(1, 2).reshape(k2.shape[0], k2.shape[2], -1)
        return q2, k2

    M.apply_rotary_pos_emb = rope_capture
    with torch.inference_mode():
        out = enc(feats, attention_mask=mask)
    M.apply_rotary_pos_emb = rope
    for h in hooks:
        h.remove()
    n = int(out.attention_mask[0].sum()) if out.attention_mask is not None else out.last_hidden_state.shape[1]
    for l in layers:
        d = os.path.join(a.out, f"L{l:02d}")
        os.makedirs(d, exist_ok=True)
        for name, t in cap[l].items():
            np.save(os.path.join(d, name + ".npy"), f32(t[0, :n]))
        # the block's small parameters (everything but the 2-D product weights), as w_<name with _ for .>.npy
        for name, t in enc.layers[l].state_dict().items():
            if t.dim() != 2:
                np.save(os.path.join(d, "w_" + name.replace(".", "_") + ".npy"), f32(t.reshape(t.shape[0], -1) if t.dim() > 2 else t))
        print(f"layer {l}: {n} tokens, {sorted(cap[l])}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
