# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Small files of a Qwen3-TTS-12Hz NPU2 package (CustomVoice or Base), next to model.q4nx and npu_q41.q4nx:

- config.json: the upstream file, the talker's shape fields copied to the top level, and flm_version
- generation_config.json, preprocessor_config.json, tokenizer_config.json, vocab.json, merges.txt: copied unchanged
- tokenizer.json: the upstream tokenizer as qwen-tts loads it (fix_mistral_regex=True: words split at case changes,
  " pH" -> " p" "H"), saved by transformers; upstream ships no tokenizer.json
- speech_tokenizer/: copied unchanged (the codec)

    python qwen3_tts_small_files.py --src <HF dir> --out <package dir> --flm-version 1.0.17 [--check-texts set.jsonl]

--check-texts: a JSON-lines file with "text" (and optional "instruct", "ref_text") per line; every prompt string the
engine builds from them must give the same ids with tokenizer.json as with the reference tokenizer.
Needs transformers (4.57) and tokenizers.
"""
import argparse
import json
import os
import shutil
import tempfile

TALKER_FIELDS = [
    "num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads",
    "head_dim", "vocab_size", "rms_norm_eps", "rope_theta", "max_position_embeddings", "hidden_act",
]
COPIED = ["generation_config.json", "preprocessor_config.json", "tokenizer_config.json", "vocab.json", "merges.txt"]
SPEECH_TOKENIZER = ["config.json", "configuration.json", "model.safetensors", "preprocessor_config.json"]


def make_config(src):
    with open(os.path.join(src, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    talker = config["talker_config"]
    for key in TALKER_FIELDS:
        config[key] = talker[key]
    return config


def reference_tokenizer(src):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(src, fix_mistral_regex=True)


def save_tokenizer_json(src, out):
    tok = reference_tokenizer(src)
    with tempfile.TemporaryDirectory(dir=os.path.abspath(out)) as tmp:
        tok.save_pretrained(tmp)
        shutil.copyfile(os.path.join(tmp, "tokenizer.json"), os.path.join(out, "tokenizer.json"))
    return tok


def prompt_strings(path):
    texts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            texts.append(f"<|im_start|>assistant\n{item['text']}<|im_end|>\n<|im_start|>assistant\n")
            if item.get("instruct"):
                texts.append(f"<|im_start|>user\n{item['instruct']}<|im_end|>\n")
            if item.get("ref_text"):
                texts.append(f"<|im_start|>assistant\n{item['ref_text']}<|im_end|>\n")
    return texts


def check_texts(tok, out, path):
    from tokenizers import Tokenizer
    fast = Tokenizer.from_file(os.path.join(out, "tokenizer.json"))
    texts = prompt_strings(path)
    bad = [t for t in texts if fast.encode(t, add_special_tokens=False).ids != tok.encode(t, add_special_tokens=False)]
    print(f"tokenizer.json vs the reference tokenizer: {len(texts) - len(bad)}/{len(texts)} prompt strings identical")
    if bad:
        raise SystemExit(f"tokenizer.json differs, e.g. {bad[0]!r}")


def build(src, out, flm_version, check):
    os.makedirs(os.path.join(out, "speech_tokenizer"), exist_ok=True)
    config = make_config(src)
    config["flm_version"] = flm_version
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    for name in COPIED:
        shutil.copyfile(os.path.join(src, name), os.path.join(out, name))
    for name in SPEECH_TOKENIZER:
        shutil.copyfile(os.path.join(src, "speech_tokenizer", name), os.path.join(out, "speech_tokenizer", name))
    tok = save_tokenizer_json(src, out)
    if check:
        check_texts(tok, out, check)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--flm-version", required=True)
    parser.add_argument("--check-texts", default="")
    args = parser.parse_args()
    build(args.src, args.out, args.flm_version, args.check_texts)


if __name__ == "__main__":
    main()
