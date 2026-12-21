# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Calibration statistics for the GPTQ fit of Qwen3-ASR's NPU Q4_1 copies (`convert.py -t npu_q41 --q41-calib H`).

    python qwen3_asr_q41_calib.py fetch   --out CAL
    python qwen3_asr_q41_calib.py collect --clips CAL --model Qwen3-ASR-1.7B --part K --parts 6 --out CAL/parts/part_K.safetensors
    python qwen3_asr_q41_calib.py merge   --clips CAL --parts 6 --out CAL/H.safetensors

fetch: FLEURS dev clips (never the test split), 6 calibration + 1 held-out clip for each of the 30 languages.
collect: runs the HF model (bf16, CPU, greedy, language forced) on one part of the calibration clips and sums x^T x at
the inputs of the matrices the NPU reads as Q4_1, over every prefill and decode row (head: only rows whose logits are used).
merge: H = mean of x^T x per key, float32. Needs qwen-asr 0.0.6 (transformers 4.57.6), torch, soundfile, safetensors.
"""
import argparse
import csv
import hashlib
import json
import os
import tarfile

FLEURS = "google/fleurs"
FLEURS_REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
CALIB_PER_LANGUAGE = 6
HELD_OUT_PER_LANGUAGE = 1
MAX_WAV_BYTES = 16000 * 2 * 25 + 4096
SAMPLE_RATE = 16000
CONTEXT_LENGTH = 2048

LANGUAGES = {
    "zh": ("cmn_hans_cn", "Chinese"), "en": ("en_us", "English"), "yue": ("yue_hant_hk", "Cantonese"),
    "ar": ("ar_eg", "Arabic"), "de": ("de_de", "German"), "fr": ("fr_fr", "French"), "es": ("es_419", "Spanish"),
    "pt": ("pt_br", "Portuguese"), "id": ("id_id", "Indonesian"), "it": ("it_it", "Italian"),
    "ko": ("ko_kr", "Korean"), "ru": ("ru_ru", "Russian"), "th": ("th_th", "Thai"), "vi": ("vi_vn", "Vietnamese"),
    "ja": ("ja_jp", "Japanese"), "tr": ("tr_tr", "Turkish"), "hi": ("hi_in", "Hindi"), "ms": ("ms_my", "Malay"),
    "nl": ("nl_nl", "Dutch"), "sv": ("sv_se", "Swedish"), "da": ("da_dk", "Danish"), "fi": ("fi_fi", "Finnish"),
    "pl": ("pl_pl", "Polish"), "cs": ("cs_cz", "Czech"), "tl": ("fil_ph", "Filipino"), "fa": ("fa_ir", "Persian"),
    "el": ("el_gr", "Greek"), "ro": ("ro_ro", "Romanian"), "hu": ("hu_hu", "Hungarian"),
    "mk": ("mk_mk", "Macedonian"),
}


# ---- fetch -----------------------------------------------------------------------------------------------------

def read_dev_texts(fleurs_dir, out):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(FLEURS, f"data/{fleurs_dir}/dev.tsv", repo_type="dataset", revision=FLEURS_REV,
                           local_dir=os.path.join(out, "tsv"))
    texts = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            texts[row[1]] = row[2]
    return texts


def stream_dev_wavs(fleurs_dir, wanted):
    import requests
    from huggingface_hub import hf_hub_url
    url = hf_hub_url(FLEURS, f"data/{fleurs_dir}/audio/dev.tar.gz", repo_type="dataset", revision=FLEURS_REV)
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = False
        with tarfile.open(fileobj=resp.raw, mode="r|gz") as tar:
            for member in tar:
                if not member.isfile() or not member.name.endswith(".wav") or member.size > MAX_WAV_BYTES:
                    continue
                yield os.path.basename(member.name), tar.extractfile(member).read()
                wanted -= 1
                if wanted == 0:
                    return


def fetch(out):
    os.makedirs(os.path.join(out, "audio"), exist_ok=True)
    rows = []
    for code, (fleurs_dir, _) in LANGUAGES.items():
        texts = read_dev_texts(fleurs_dir, out)
        k = 0
        for name, data in stream_dev_wavs(fleurs_dir, CALIB_PER_LANGUAGE + HELD_OUT_PER_LANGUAGE):
            if name not in texts:
                continue
            rel = f"audio/{code}-dev-{k}.wav"
            with open(os.path.join(out, rel), "wb") as f:
                f.write(data)
            rows.append(dict(id=f"{code}-dev-{k}", language=code, role="calib" if k < CALIB_PER_LANGUAGE else "proxy",
                             path=rel, fleurs_file=name, text=texts[name], sha256=hashlib.sha256(data).hexdigest(),
                             source=f"{FLEURS} rev {FLEURS_REV[:8]} data/{fleurs_dir}/audio/dev.tar.gz",
                             licence="CC-BY-4.0 (FLEURS dev split)"))
            k += 1
        print(f"{code}: {k} clips", flush=True)
    with open(os.path.join(out, "manifest.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} clips -> {out}")


# ---- collect ---------------------------------------------------------------------------------------------------

def patch_encoder_window_mask():
    import torch
    from qwen_asr.core.transformers_backend import modeling_qwen3_asr as M

    cache = {}

    def window_mask(hidden, cu_seqlens):
        key = (hidden.shape[0], hidden.dtype, tuple(cu_seqlens.tolist()))
        if key not in cache:
            cache.clear()
            n = hidden.shape[0]
            mask = torch.full([1, 1, n, n], torch.finfo(hidden.dtype).min, dtype=hidden.dtype)
            bounds = cu_seqlens.tolist()
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                mask[..., lo:hi, lo:hi] = 0
            cache[key] = mask
        return cache[key]

    original = M.Qwen3ASRAudioEncoderLayer.forward

    def forward_masked(self, hidden_states, cu_seqlens, attention_mask=None, **kwargs):
        if attention_mask is None:
            attention_mask = window_mask(hidden_states, cu_seqlens)
        return original(self, hidden_states, cu_seqlens, attention_mask=attention_mask, **kwargs)

    M.Qwen3ASRAudioEncoderLayer.forward = forward_masked


class Collector:
    def __init__(self):
        self.H = {}
        self.n = {}
        self.rows = {}
        self.enabled = True

    def add(self, key, x):
        if self.enabled:
            self.rows.setdefault(key, []).append(x.reshape(-1, x.shape[-1]).float())

    def flush(self):
        import torch
        for key, parts in self.rows.items():
            x = torch.cat(parts)
            h = (x.T @ x).double()
            self.H[key] = self.H[key] + h if key in self.H else h
            self.n[key] = self.n.get(key, 0) + x.shape[0]
        self.rows = {}

    def hook(self, key, last_row_only=False):
        def pre(module, args):
            x = args[0]
            if last_row_only and x.shape[-2] > 1:
                x = x[..., -1:, :]
            self.add(key, x)
        return pre

    def attach(self, model):
        thinker = model.thinker
        for i, layer in enumerate(thinker.model.layers):
            layer.self_attn.q_proj.register_forward_pre_hook(self.hook(f"blk.{i}.attn_in"))
            layer.self_attn.o_proj.register_forward_pre_hook(self.hook(f"blk.{i}.attn_out_in"))
            layer.mlp.gate_proj.register_forward_pre_hook(self.hook(f"blk.{i}.ffn_in"))
        thinker.lm_head.register_forward_pre_hook(self.hook("head_in", last_row_only=True))


def load_model(model_dir, threads):
    import torch
    from qwen_asr.inference import qwen3_asr as Q
    torch.set_num_threads(threads)
    patch_encoder_window_mask()
    asr = Q.Qwen3ASRModel.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cpu")
    asr.model.eval()
    asr.processor = Q.AutoProcessor.from_pretrained(model_dir)
    if asr.processor.tokenizer.encode(" mRNA", add_special_tokens=False) != [77772]:
        raise SystemExit("the processor must tokenize as the package's tokenizer.json (no fix_mistral_regex)")
    return asr


def run_clip(asr, wav, language_name):
    import numpy as np
    import torch
    if len(wav) < SAMPLE_RATE // 2:
        wav = np.pad(wav, (0, SAMPLE_RATE // 2 - len(wav)))
    prompt = asr._build_text_prompt(context="", force_language=language_name)
    inputs = asr.processor(text=[prompt], audio=[wav], return_tensors="pt", padding=True)
    inputs = inputs.to(asr.model.device).to(asr.model.dtype)
    n_prompt = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        asr.model.generate(**inputs, max_new_tokens=CONTEXT_LENGTH - n_prompt)


def read_manifest(clips_dir):
    with open(os.path.join(clips_dir, "manifest.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def collect(clips_dir, model_dir, part, parts, out, threads):
    import soundfile as sf
    from safetensors.torch import save_file
    mine = read_manifest(clips_dir)[part::parts]
    calib = [clip for clip in mine if clip["role"] == "calib"]
    asr = load_model(model_dir, threads)
    collector = Collector()
    collector.attach(asr.model)
    for clip in calib:
        wav, sr = sf.read(os.path.join(clips_dir, clip["path"]), dtype="float32")
        if sr != SAMPLE_RATE or wav.ndim != 1 or len(wav) > 60 * SAMPLE_RATE:
            raise SystemExit(f"{clip['id']}: expected mono 16 kHz audio of at most 60 s")
        run_clip(asr, wav, LANGUAGES[clip["language"]][1])
        collector.flush()
        print(f"{clip['id']} done", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tensors = {key: h.contiguous() for key, h in collector.H.items()}
    save_file(tensors, out, metadata={"counts": json.dumps(collector.n),
                                      "clips": json.dumps([clip["id"] for clip in calib])})
    print(f"part {part}: {len(calib)} calibration clips -> {out}")


# ---- merge -----------------------------------------------------------------------------------------------------

def merge(clips_dir, parts, out):
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    H, n, clips = {}, {}, []
    for part in range(parts):
        path = os.path.join(clips_dir, "parts", f"part_{part}.safetensors")
        with safe_open(path, "pt") as f:
            meta = f.metadata()
        for key, count in json.loads(meta["counts"]).items():
            n[key] = n.get(key, 0) + count
        clips += json.loads(meta["clips"])
        for key, h in load_file(path).items():
            H[key] = H[key] + h if key in H else h
    mean = {key: (h / n[key]).float().contiguous() for key, h in H.items()}
    about = {"what": "E[x^T x] (mean over rows) at matrix inputs, HF Qwen3-ASR-1.7B bf16, FLEURS dev",
             "counts": n, "clips": sorted(clips)}
    save_file(mean, out, metadata={"q41_calib": json.dumps(about, sort_keys=True)})
    print(f"merged {len(mean)} keys, {len(clips)} calibration clips, rows {n.get('blk.0.attn_in')} (layer in), "
          f"{n.get('head_in')} (head) -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--out", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--clips", required=True)
    c.add_argument("--model", required=True, help="the HF checkpoint folder (Qwen/Qwen3-ASR-1.7B)")
    c.add_argument("--part", type=int, required=True)
    c.add_argument("--parts", type=int, default=6)
    c.add_argument("--threads", type=int, default=8)
    c.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--clips", required=True)
    m.add_argument("--parts", type=int, default=6)
    m.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.step == "fetch":
        fetch(a.out)
    elif a.step == "collect":
        collect(a.clips, a.model, a.part, a.parts, a.out, a.threads)
    else:
        merge(a.clips, a.parts, a.out)


if __name__ == "__main__":
    main()
