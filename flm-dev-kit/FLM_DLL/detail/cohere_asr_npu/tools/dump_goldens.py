# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Golden activations of Cohere Transcribe 2 Nano from transformers (cohere_asr_v2) on the CPU.

usage: python -I dump_goldens.py MODEL_DIR OUT_DIR NAME=WAV[@START:END] [NAME=WAV[@START:END] ...]
       [--dtype bf16|fp32|both] [--lang fr] [--threads N]

Per clip, OUT_DIR/NAME/ gets (all .npy are float32, C order):
  mel.npy           [frames][128]  the feature extractor's output (the model casts it to its dtype first)
  sub.npy           [tokens][768]  subsampler output (input of block 0)
  hs_NN.npy         [tokens][768]  output of encoder block NN-1 (hidden_states[NN]; hs_09 feeds the CTC head, hs_19 the boundary head)
  enc.npy           [tokens][768]  encoder output, after the final RMSNorm
  bridge.npy        [tokens][1024] multi_modal_projector(enc): what the decoder's cross-attention reads
  logits0.npy       [16384]        decoder logits at the last prompt position (the first generated token)
  ctc.npy           [tokens][14965] word timestamp (CTC) head logits
  boundary.npy      [frames][2]    word boundary head logits
  meta.json         frames, valid frames, tokens, prompt ids, greedy ids, text
With --dtype both, the fp32 run's stage outputs are written too, with an _f32 suffix (the bf16 noise floor).
"""

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

HS = (1, 9, 19, 24)


def load_clip(spec):
    path, _, cut = spec.partition("@")
    a, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == 16000, (path, sr)
    a = a.mean(axis=1)
    if cut:
        s, e = (float(x) for x in cut.split(":"))
        a = a[int(round(s * sr)) : int(round(e * sr))]
    return np.ascontiguousarray(a)


def f32(t):
    return np.ascontiguousarray(t.detach().to(torch.float32).cpu().numpy())


def run(model, processor, audio, lang):
    inputs = processor.apply_transcription_request(audio, language=lang)
    assert len(inputs["audio_chunk_index"]) == 1, "one chunk per golden clip (<= 35 s)"
    mel = inputs["input_features"].to(torch.float32)
    feats = inputs["input_features"].to(model.dtype)
    mask = inputs["attention_mask"]
    out = {"mel": f32(mel[0])}
    captured = {}
    h = model.model.encoder.subsampler.register_forward_hook(lambda m, i, o: captured.__setitem__("sub", o))
    with torch.inference_mode():
        enc = model.model.encoder(feats, attention_mask=mask, output_hidden_states=True)
    h.remove()
    n = int(enc.attention_mask[0].sum()) if enc.attention_mask is not None else enc.last_hidden_state.shape[1]
    out["sub"] = f32(captured["sub"][0, :n])
    hs = enc.hidden_states
    for i in HS:
        out[f"hs_{i:02d}"] = f32(hs[i][0, :n])
    out["enc"] = f32(enc.last_hidden_state[0, :n])
    with torch.inference_mode():
        bridge = model.model.multi_modal_projector(enc.last_hidden_state)
        out["bridge"] = f32(bridge[0, :n])
        dec_ids = inputs["decoder_input_ids"]
        logits = model(input_features=feats, attention_mask=mask, decoder_input_ids=dec_ids).logits
        out["logits0"] = f32(logits[0, -1])
        al = model.get_alignment_logits(enc, feats, mask)
        out["ctc"] = f32(al.word_timestamp_logits[0, :n])
        out["boundary"] = f32(al.word_boundary_logits[0])
        gen = model.generate(**{k: (v.to(model.dtype) if k == "input_features" else v) for k, v in inputs.items()},
                             max_new_tokens=448)
    seq = gen[0].tolist()
    text = processor.decode(gen, skip_special_tokens=True)[0]
    meta = {
        "frames": int(mel.shape[1]),
        "valid_frames": int(mask[0].sum()),
        "tokens": n,
        "hidden_states": len(hs),
        "prompt_ids": dec_ids[0].tolist(),
        "greedy_ids": seq,
        "text": text,
    }
    return out, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--dtype", default="both", choices=["bf16", "fp32", "both"])
    ap.add_argument("--lang", default="fr")
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    processor = AutoProcessor.from_pretrained(a.model)
    dtypes = {"bf16": [torch.bfloat16], "fp32": [torch.float32], "both": [torch.bfloat16, torch.float32]}[a.dtype]
    models = {
        dt: AutoModelForSpeechSeq2Seq.from_pretrained(a.model, dtype=dt, use_kernels=False).to("cpu").eval() for dt in dtypes
    }
    print("attn:", next(iter(models.values())).config._attn_implementation, flush=True)
    for spec in a.clips:
        name, _, src = spec.partition("=")
        audio = load_clip(src)
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        meta_all = {"source": src, "seconds": len(audio) / 16000}
        for dt, model in models.items():
            out, meta = run(model, processor, audio, a.lang)
            sfx = "" if dt == dtypes[0] else "_f32"
            for k, v in out.items():
                if sfx and k == "mel":
                    continue
                np.save(os.path.join(d, k + sfx + ".npy"), v)
            meta_all["bf16" if dt == torch.bfloat16 else "fp32"] = meta
            print(f"{name} {dt}: {meta['frames']} frames, {meta['tokens']} tokens, hs={meta['hidden_states']}: {meta['text']}",
                  flush=True)
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(meta_all, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.exit(main())
