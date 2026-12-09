# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Word-timestamp goldens: transformers' CohereAsrV2Processor.align_word_timestamps on the goldens' own head logits.

usage: python -I dump_alignment.py MODEL_DIR GOLDENS_DIR [--lang fr]

For each GOLDENS_DIR/NAME/ with ctc.npy, boundary.npy and meta.json (dump_goldens.py), writes NAME/align.json:
  text            the bf16 run's transcript
  language        as passed to the processor
  valid_frames    spectrogram frames of the audio
  words           [{"text", "labels"}] the processor's words and CTC labels (_alignment_targets), for the C++ side,
                  which gets the labels from the frontend's alignment tokenizer
  ctc_words       [{"text", "start", "end"}] the word timestamp head's times alone (no boundary logits)
  hf_words        [{"text", "start", "end"}] align_word_timestamps' words (with the boundary head)
  alignment_error its error, or null
"""

import argparse
import ast
import json
import os

import numpy as np
import torch
from transformers import AutoProcessor
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits


def words_of(result):
    return [{"text": w["text"], "start": w["timestamp"][0], "end": w["timestamp"][1]} for w in result["chunks"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("goldens")
    ap.add_argument("--lang", default="fr")
    a = ap.parse_args()
    processor = AutoProcessor.from_pretrained(a.model)
    for name in sorted(os.listdir(a.goldens)):
        d = os.path.join(a.goldens, name)
        if not os.path.exists(os.path.join(d, "ctc.npy")):
            continue
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        run = meta["bf16"]
        run = ast.literal_eval(run) if isinstance(run, str) else run
        text = run["text"]
        ctc = torch.from_numpy(np.load(os.path.join(d, "ctc.npy")))[None]
        boundary = torch.from_numpy(np.load(os.path.join(d, "boundary.npy")))[None]
        valid = int(run["valid_frames"])
        mask = torch.zeros(1, boundary.shape[1], dtype=torch.long)
        mask[0, :valid] = 1
        words, _, _ = processor._alignment_targets(text, a.lang)
        full = processor.align_word_timestamps(text, CohereAsrV2AlignmentLogits(ctc, boundary), mask, language=a.lang)
        ctc_only = processor.align_word_timestamps(text, CohereAsrV2AlignmentLogits(ctc, None), mask, language=a.lang)
        out = {
            "text": text,
            "language": a.lang,
            "valid_frames": valid,
            "words": [{"text": w, "labels": labels} for w, labels in words],
            "ctc_words": words_of(ctc_only),
            "hf_words": words_of(full),
            "alignment_error": full["alignment_error"],
        }
        with open(os.path.join(d, "align.json"), "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print(f"{name}: {len(out['hf_words'])} words, error {full['alignment_error']}")


if __name__ == "__main__":
    main()
