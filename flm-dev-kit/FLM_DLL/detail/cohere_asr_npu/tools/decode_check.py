# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Decode encoder outputs with transformers' bf16 decoder and compare with the goldens.

usage: python -I decode_check.py MODEL_DIR GOLDENS_DIR ENC_DIR clip [clip ...]

For each clip, ENC_DIR/<clip>_enc.npy (our encoder output, [tokens][768], written by test/encoder_test with DUMP_DIR) goes
through the reference's projector and decoder (bf16, CPU): the first-step logits are compared with goldens/<clip>/logits0.npy
and the greedy transcript with the golden's. The same with the fp32 reference encoder's output (enc_f32.npy) shows how much
the bf16 reference itself moves.
"""

import json
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2EncoderModelOutput


def run(model, enc, prompt):
    eo = CohereAsrV2EncoderModelOutput(last_hidden_state=torch.from_numpy(enc)[None].to(model.dtype))
    with torch.inference_mode():
        logits = model(encoder_outputs=eo, decoder_input_ids=prompt).logits[0, -1].float().numpy()
        gen = model.generate(encoder_outputs=eo, decoder_input_ids=prompt, max_new_tokens=448)
    return logits, gen[0].tolist()


def stats(lg, ref):
    p = np.exp(ref - ref.max())
    p /= p.sum()
    q = np.exp(lg - lg.max())
    q /= q.sum()
    kl = float((p * (np.log(p + 1e-30) - np.log(q + 1e-30))).sum())
    return float(np.abs(lg - ref).max()), int(lg.argmax() == ref.argmax()), kl


def main():
    model_dir, goldens, enc_dir, *clips = sys.argv[1:]
    processor = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, dtype=torch.bfloat16, use_kernels=False).eval()
    bad = 0
    for clip in clips:
        d = os.path.join(goldens, clip)
        meta = json.load(open(os.path.join(d, "meta.json")))["bf16"]
        prompt = torch.tensor([meta["prompt_ids"]])
        ref_logits = np.load(os.path.join(d, "logits0.npy"))
        ref_ids = meta["greedy_ids"]
        for name, path in (("ours", os.path.join(enc_dir, clip + "_enc.npy")), ("hf_fp32_enc", os.path.join(d, "enc_f32.npy"))):
            lg, ids = run(model, np.load(path), prompt)
            mx, top1, kl = stats(lg, ref_logits)
            same = ids == ref_ids
            if name == "ours":
                bad += not same
            print(f"{clip:5s} {name:12s} logits0 max|d| {mx:6.3f} top1 {'same' if top1 else 'DIFF'} KL {kl:.2e}  "
                  f"tokens {'same' if same else 'DIFFER'} ({len(ids)} vs {len(ref_ids)})", flush=True)
            if not same:
                print("      ref :", processor.decode([ref_ids], skip_special_tokens=True)[0])
                print("      this:", processor.decode([ids], skip_special_tokens=True)[0])
    print("ALL TRANSCRIPTS MATCH" if not bad else f"{bad} TRANSCRIPT(S) DIFFER")


if __name__ == "__main__":
    sys.exit(main())
