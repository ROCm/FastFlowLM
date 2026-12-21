# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Calibration statistics for the GPTQ fit of the Qwen3-TTS talker's NPU Q4_1 copies (`convert.py -t npu_q41 --q41-calib H`).

    python qwen3_asr_q41_calib.py fetch --out CAL          # FLEURS dev clips + texts (the 10 TTS languages are used)
    python qwen3_tts_q41_calib.py --clips CAL --model <Qwen3-TTS-12Hz-1.7B-CustomVoice|-Base> --kind customvoice|base --out H.safetensors

Runs the HF model (bf16, CPU, 8 threads, batch 1, seeded sampling) on every clip of the 10 TTS languages:
CustomVoice speaks the clip's text, voices in turn, an instruction on every 5th item; Base speaks it cloned from the next clip
of the same language (ICL; every 3rd item x-vector only). H = mean of x^T x at the talker's q_proj / o_proj / gate_proj inputs
over every prefill and decode row (keys blk.<i>.attn_in / attn_out_in / ffn_in, float32 [2048, 2048]). About 25 minutes per
model. Needs qwen-tts 0.1.1 (transformers 4.57.3), torch, safetensors. Keep 8 threads to get the same H.
"""
import argparse
import json
import os
import time

import torch
from safetensors.torch import save_file

LANGUAGES = {"zh": "chinese", "en": "english", "de": "german", "it": "italian", "pt": "portuguese", "es": "spanish",
             "ja": "japanese", "ko": "korean", "fr": "french", "ru": "russian"}
VOICES = ["vivian", "serena", "uncle_fu", "dylan", "eric", "ryan", "aiden", "ono_anna", "sohee"]
INSTRUCTIONS = ["Speak slowly and calmly, in a warm voice.", "用开心、兴奋的语气说。", "Whisper it, as if telling a secret."]
MAX_FRAMES = 400


class Collector:
    def __init__(self):
        self.H, self.n, self.rows = {}, {}, {}

    def hook(self, key):
        def pre(module, args):
            x = args[0]
            self.rows.setdefault(key, []).append(x.reshape(-1, x.shape[-1]).float())
        return pre

    def flush(self):
        for key, parts in self.rows.items():
            x = torch.cat(parts)
            h = (x.T @ x).double()
            self.H[key] = self.H[key] + h if key in self.H else h
            self.n[key] = self.n.get(key, 0) + x.shape[0]
        self.rows = {}

    def attach(self, talker):
        for i, layer in enumerate(talker.model.layers):
            layer.self_attn.q_proj.register_forward_pre_hook(self.hook(f"blk.{i}.attn_in"))
            layer.self_attn.o_proj.register_forward_pre_hook(self.hook(f"blk.{i}.attn_out_in"))
            layer.mlp.gate_proj.register_forward_pre_hook(self.hook(f"blk.{i}.ffn_in"))


def calib_items(clips_dir):
    with open(os.path.join(clips_dir, "manifest.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    by_language = {}
    for r in rows:
        if r["language"] in LANGUAGES:
            by_language.setdefault(r["language"], []).append(r)
    items = []
    for code, clips in by_language.items():
        for k, clip in enumerate(clips):
            ref = clips[(k + 1) % len(clips)]
            items.append(dict(id=clip["id"], text=clip["text"], language=LANGUAGES[code], ref=ref))
    return items


def run_item(tts, kind, clips_dir, index, item):
    common = dict(max_new_tokens=MAX_FRAMES)
    if kind == "customvoice":
        instruct = INSTRUCTIONS[(index // 5) % len(INSTRUCTIONS)] if index % 5 == 0 else ""
        tts.generate_custom_voice(text=[item["text"]], language=[item["language"]], speaker=[VOICES[index % len(VOICES)]],
                                  instruct=[instruct], **common)
    else:
        icl = index % 3 != 2
        tts.generate_voice_clone(text=[item["text"]], language=[item["language"]],
                                 ref_audio=os.path.join(clips_dir, item["ref"]["path"]),
                                 ref_text=item["ref"]["text"] if icl else None, x_vector_only_mode=not icl, **common)


def collect(clips_dir, model_dir, kind, out, threads):
    from qwen_tts import Qwen3TTSModel
    torch.set_num_threads(threads)
    tts = Qwen3TTSModel.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cpu", attn_implementation="sdpa")
    collector = Collector()
    collector.attach(tts.model.talker)
    items = calib_items(clips_dir)
    for index, item in enumerate(items):
        torch.manual_seed(7000 + index)
        start = time.time()
        with torch.inference_mode():
            run_item(tts, kind, clips_dir, index, item)
            collector.flush()
        print(f"{item['id']} done in {time.time() - start:.1f} s, rows {collector.n.get('blk.0.attn_in')}", flush=True)
    mean = {key: (h / collector.n[key]).float().contiguous() for key, h in collector.H.items()}
    about = {"what": f"E[x^T x] at the talker matrix inputs, HF Qwen3-TTS-12Hz-1.7B {kind} bf16, FLEURS dev",
             "counts": collector.n, "items": [it["id"] for it in items]}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    save_file(mean, out, metadata={"q41_calib": json.dumps(about, sort_keys=True)})
    print(f"{len(mean)} keys, {len(items)} items, {collector.n.get('blk.0.attn_in')} rows -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", required=True, help="the folder written by qwen3_asr_q41_calib.py fetch")
    ap.add_argument("--model", required=True, help="the HF checkpoint folder")
    ap.add_argument("--kind", choices=["customvoice", "base"], required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    collect(a.clips, a.model, a.kind, a.out, a.threads)


if __name__ == "__main__":
    main()
