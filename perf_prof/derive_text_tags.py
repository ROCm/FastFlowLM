#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Derive the set of shipped **HRX text** models to profile, from the live
catalog, so the sweep is never a hardcoded list and automatically picks up text
models added since the last report.

Rule (data-driven, matches the historical report coverage):
  * start from engines.json: every engine that ships an HRX .so in src/lib/hrx
  * drop engines whose ROLE is not a text prefill+decode LLM:
      - ASR / speech           (qwen3_asr_npu, cohere_asr_npu, parakeet_tdt_npu, whisper_npu)
      - embeddings             (gemma_embedding, embedding_gemma2_npu)
      - omni (audio+vision+text, bench shape N/A)  (qwen3_5_omni_npu, d1o_npu)
      - pure vision/OCR, out of the text-bench scope (minicpm_v* / minicpm_ocr)
      - decision/util engines that are not chat LLMs (d3_npu, q4_npu_eXpress/q4nx, mha, gemm, dequant, lm_head)
  * models with no HRX engine (OGA/hipep big MoE: laguna, nemotron*-oga-hipep, step3.5) are excluded (served elsewhere, XRT/OGA only)
  * VL models that still run a text prompt through prefill+decode ARE kept (qwen2vl, qwen3vl, gemma vision, gemma4) -- exactly what the reports did
  * collapse to one representative (tag:size) per arch x size engine

Outputs (stdout): a JSON doc with the chosen tags, the alias map and the full
coverage/exclusion table. Use `--tags` to print just the space-separated tag
list for FLM_SWEEP_TAGS.
"""
import json
import os
import sys
import glob
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)  # .../FastFlowLM

# Engine ROLES that are not a text prefill+decode chat LLM.
EXCLUDE_ENGINES = {
    # speech / ASR
    "qwen3_asr_npu", "cohere_asr_npu", "parakeet_tdt_npu", "whisper_npu",
    # embeddings
    "gemma_embedding", "embedding_gemma2_npu",
    # omni (audio+vision+text) -- bench shape not applicable
    "qwen3_5_omni", "qwen3_5_omni_npu", "d1o_npu",
    # pure vision / OCR -- historically out of the text-bench scope
    "minicpm_v_4_7_npu", "minicpm_ocr_npu", "minicpm_v_4_7_moe_npu",
    "minicpm_v_4_7_bf16_npu", "minicpm_v_4_7_q80_npu", "minicpm5_moe_npu",
    # reranker -- scores, does not do prefill+decode generation
    "qwen3_rerank_npu",
    # non-LLM helper / decision units (not chat models)
    "q4_npu_eXpress", "d3_npu",
}

# Tag substrings that mark a non-HRX / out-of-scope serving path even if a
# family happens to map to an HRX engine.
EXCLUDE_TAG_SUBSTR = ("-oga-hipep", "-omni", "omni")

# Decision models (System-1/2 routers): `flm bench` refuses them
# ("is a decision model: serve it with `flm serve --decision`"), so the
# prefill+decode phase tables do not apply. Excluded by base tag.
EXCLUDE_TAG_BASE = {"d1"}

# Helper/priority build units that are not models at all.
NON_MODEL_UNITS = {"q4nx", "mha", "gemm", "dequant", "lm_head"}


def hrx_so_engines(engine_lib_dir):
    """Set of engine base-names that have an HRX .so deployed."""
    out = set()
    for p in glob.glob(os.path.join(engine_lib_dir, "*.so")):
        b = os.path.basename(p)
        if b.startswith("lib"):
            b = b[3:]
        if b.endswith(".so"):
            b = b[:-3]
        out.add(b)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.path.join(REPO, "src", "model_list.json"))
    ap.add_argument("--engines", default=os.path.join(REPO, "flm-dev-kit", "FLM_DLL", "engines.json"))
    ap.add_argument("--engine-lib-dir", default=os.path.join(REPO, "src", "lib", "hrx"))
    ap.add_argument("--tags", action="store_true", help="print only the space-separated tag list")
    args = ap.parse_args()

    models = json.load(open(args.models, encoding="utf-8"))["models"]
    engines = json.load(open(args.engines, encoding="utf-8"))["engines"]
    have_so = hrx_so_engines(args.engine_lib_dir)

    # EXACT "tag:size" -> engine, from each engine's declared models list.
    full2eng = {}
    for en, info in engines.items():
        for m in info.get("models", []):
            full2eng[m] = en

    # weights dir name + size per "tag:size", from model_list.
    def info_for(tag, sz):
        return models.get(tag, {}).get(sz, {}) if isinstance(models.get(tag), dict) else {}

    weights_root = os.path.join(os.path.expanduser("~"), ".config", "flm", "models")

    def present(name):
        return bool(name) and os.path.isdir(os.path.join(weights_root, name))

    def role_of(en):
        if "asr" in en or en in ("whisper_npu", "parakeet_tdt_npu"):
            return "asr"
        if "embed" in en:
            return "embedding"
        if "omni" in en or en == "d1o_npu":
            return "omni"
        if "minicpm" in en:
            return "vision/OCR"
        if en == "qwen3_rerank_npu":
            return "reranker"
        return "non-LLM unit"

    chosen = {}           # (engine, size) -> representative "tag:size"
    alias = {}            # "tag:size" -> representative "tag:size"
    coverage = []         # rows for the report
    skipped = []          # (tag:size, engine, reason)

    for tag, sizes in models.items():
        if not isinstance(sizes, dict):
            continue
        for sz in sizes:
            info = info_for(tag, sz)
            if not isinstance(info, dict):
                continue
            full = f"{tag}:{sz}"
            en = full2eng.get(full)
            if tag in EXCLUDE_TAG_BASE:
                skipped.append((full, en or "?", "decision model (serve via `flm serve --decision`, not benchable)"))
                continue
            if any(s in full for s in EXCLUDE_TAG_SUBSTR):
                skipped.append((full, en or "?", "excluded tag (oga-hipep / omni serving path)"))
                continue
            if not en or en in NON_MODEL_UNITS:
                skipped.append((full, en or "?", "no HRX engine for this exact tag:size (served elsewhere)"))
                continue
            if en in EXCLUDE_ENGINES:
                skipped.append((full, en, f"excluded role: {role_of(en)}"))
                continue
            if en not in have_so:
                skipped.append((full, en, "engine source present but no HRX .so deployed"))
                continue
            d = info.get("details", {}) or {}
            name = info.get("name")
            key = (en, sz)
            rec = {"engine": en, "size": sz, "tag": full, "family": d.get("family"),
                   "vlm": info.get("vlm"), "asr": info.get("asr"),
                   "weights_name": name, "weights_present": present(name),
                   "size_bytes": info.get("size")}
            if key not in chosen:
                chosen[key] = full
                coverage.append(rec)
            else:
                # prefer the representative whose weights are already local, then
                # the shortest base tag (the plain family name).
                cur = next(c for c in coverage if c["tag"] == chosen[key])
                better = (rec["weights_present"] and not cur["weights_present"]) or (
                    rec["weights_present"] == cur["weights_present"]
                    and len(tag) < len(cur["tag"].split(":")[0]))
                if better:
                    alias[cur["tag"]] = full
                    cur.update(rec)
                    chosen[key] = full
                else:
                    alias[full] = chosen[key]

    tags = [c["tag"] for c in sorted(coverage, key=lambda r: (r["engine"], r["size"]))]
    if args.tags:
        print(" ".join(tags))
        return

    doc = {
        "n_text_configs": len(tags),
        "tags": tags,
        "alias_to_representative": alias,
        "coverage": sorted(coverage, key=lambda r: (r["engine"], r["size"])),
        "skipped": sorted(skipped),
    }
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
