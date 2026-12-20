#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Re-verify every build this project has produced, one row per build.

This is the audit driver for notes/18-rtp-audit.md. It owns no logic: it just
points `verify_rtp.py` at each surviving `input_with_addresses.mlir` with the
right unit and MODEL_TYPE, and prints the outcome.

    python3 -I audit_units.py            # table
    python3 -I audit_units.py --verbose  # plus every tool message
"""

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# tools/rtp -> FLM_Xclbin, the tree of build units this walks.
PORT = os.environ.get("FLM_XCLBIN_DIR") or os.path.abspath(
    os.path.join(HERE, os.pardir, os.pardir))
EVAL = os.path.dirname(PORT)
VERIFY = os.path.join(HERE, "verify_rtp.py")

IRON = "build/bitstream/from_iron/input_with_addresses.mlir"


def at(*parts):
    return os.path.join(PORT, *parts)


# The `convb` design pins L_buffer at 49152. Only the four qwen3.5 tags ever
# load it: it lives inside the prefill_switches app, and qwen3_5vl_npu is the
# only engine with the `conv_block ? 49152 : 49664` branch. The other three
# models that share this artifact name load the plain conv design and their
# engines write 49664 only, so the check has to be told which model this build
# is for. See notes/22-shared-artifact-audit.md.
CONVB = ["--model", "qwen3.5:4b"]

# (group, unit, model_type, path to the built input_with_addresses.mlir
#  [, extra verify_rtp.py arguments])
# "group" is the step of the project the build belongs to.
BUILDS = [
    # ---- step 2: Qwen3.5-4B --------------------------------------------
    ("step2", "dequant_mm_512x512x512", None, at("dequant_mm_512x512x512", IRON)),
    ("step2", "dequant_mm_bfp16_rtm2_glu_512x512x512", None,
     at("dequant_mm_bfp16_rtm2_glu_512x512x512", IRON)),
    ("step2", "Qwen3_5/conv1d_prefill", None, at("Qwen3_5/conv1d_prefill", IRON)),
    ("step2", "Qwen3_5/gated_attention_prefill", None,
     at("Qwen3_5/gated_attention_prefill", IRON)),
    ("step2", "Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill", None,
     at("Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill", IRON)),
    ("step2", "Qwen3_5/lm_head_npu_bin", "QWEN3_5_4B_Q4K",
     at("Qwen3_5/lm_head_npu_bin/build/QWEN3_5_4B_Q4K/bitstream/from_iron",
        "input_with_addresses.mlir")),
    ("step2", "Qwen3_5/qwen3_5_decoding", "QWEN3_5_4B",
     at("Qwen3_5/qwen3_5_decoding/build/QWEN3_5_4B/bitstream/from_iron",
        "input_with_addresses.mlir")),
    ("step2", "Qwen3_8/gate_delta_net_verify", "QWEN3_5_4B",
     at("Qwen3_8/gate_delta_net_verify/build/QWEN3_5_4B/bitstream/from_iron",
        "input_with_addresses.mlir")),
    # These two units keep ONE build/ for every MODEL_TYPE, so only the last
    # build of each sweep survives. The MODEL_TYPE comes from matching the
    # file's mtime against logs/batch1/<unit>_<MODEL_TYPE>.log.
    ("step2", "MM/host7_mt_variant_bias", "GEMMA4-VISION-MM",
     at("MM/host7_mt_variant_bias", IRON)),
    ("step2", "VisionAttention/hostAttention_whoel_array", "QWEN3_5_OMNI-VISION-ATTENTION",
     at("VisionAttention/hostAttention_whoel_array", IRON)),

    # ---- the .switches leaf apps ---------------------------------------
    # build.sh names the unit each app is built from; see 15-switches-port.md.
    ("switches", "dequant_mm_bfp16_rtm2_glu_512x512x512", None,
     at("Qwen3_5/prefill_switches/build/work/mm/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/conv1d_prefill", None,
     at("Qwen3_5/prefill_switches/build/work/conv/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/conv1d_prefill", None,
     at("Qwen3_5/prefill_switches/build/work/convb/input_with_addresses.mlir"),
     CONVB),
    ("switches", "Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill", None,
     at("Qwen3_5/prefill_switches/build/work/gdn/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill", None,
     at("Qwen3_5/prefill_switches/build/work/gdn0/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/gated_attention_prefill", None,
     at("Qwen3_5/prefill_switches/build/work/attn/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/gated_attention_prefill_chunked", None,
     at("Qwen3_5/prefill_switches/build/work/attnc/input_with_addresses.mlir")),

    ("switches", "dequant_mm_bfp16_acc16_512x1024", "TEXT",
     at("Qwen3_5/prefill_switches_acc16/build/work/mm/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/conv1d_prefill", None,
     at("Qwen3_5/prefill_switches_acc16/build/work/conv/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/conv1d_prefill", None,
     at("Qwen3_5/prefill_switches_acc16/build/work/convb/input_with_addresses.mlir"),
     CONVB),
    ("switches", "Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill", None,
     at("Qwen3_5/prefill_switches_acc16/build/work/gdn/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill", None,
     at("Qwen3_5/prefill_switches_acc16/build/work/gdn0/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/gated_attention_prefill", None,
     at("Qwen3_5/prefill_switches_acc16/build/work/attn/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/gated_attention_prefill_chunked", None,
     at("Qwen3_5/prefill_switches_acc16/build/work/attnc/input_with_addresses.mlir")),

    ("switches", "dequant_mm_bfp16_acc16_512x1024", "SHARE",
     at("Qwen3_5/prefill_switches_acc16s/build/work/mm/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/conv1d_prefill", None,
     at("Qwen3_5/prefill_switches_acc16s/build/work/conv/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/conv1d_prefill", None,
     at("Qwen3_5/prefill_switches_acc16s/build/work/convb/input_with_addresses.mlir"),
     CONVB),
    ("switches", "Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill", None,
     at("Qwen3_5/prefill_switches_acc16s/build/work/gdn/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill", None,
     at("Qwen3_5/prefill_switches_acc16s/build/work/gdn0/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/gated_attention_prefill", None,
     at("Qwen3_5/prefill_switches_acc16s/build/work/attn/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/gated_attention_prefill_chunked", None,
     at("Qwen3_5/prefill_switches_acc16s/build/work/attnc/input_with_addresses.mlir")),

    ("switches", "Qwen3_5/qwen3_5_decoding", "QWEN3_5_4B",
     at("Qwen3_5/decode_switches/build/work/layer/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/lm_head_npu_bin", "QWEN3_5_4B_Q4K",
     at("Qwen3_5/decode_switches/build/work/lm/input_with_addresses.mlir")),

    ("switches", "Qwen3_8/gate_delta_net_verify", "QWEN3_5_4B",
     at("Qwen3_5/verify_switches/build/work/gdn/input_with_addresses.mlir")),
    ("switches", "Qwen3_8/gated_attention_verify", None,
     at("Qwen3_5/verify_switches/build/work/attn/input_with_addresses.mlir")),
    ("switches", "Qwen3_8/gated_attention_verify", None,
     at("Qwen3_5/verify_switches/build/work/attn2/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/lm_head8", None,
     at("Qwen3_5/verify_switches/build/work/lm8/input_with_addresses.mlir")),
    ("switches", "Qwen3_5/dflash2_layer", None,
     at("Qwen3_5/verify_switches/build/work/draft/input_with_addresses.mlir")),

    ("switches", "MM/host7_mt_variant_bias", "QWEN3_5_4B-VISION-MM",
     at("Qwen3_5/vision_switches/build/work/mm/input_with_addresses.mlir")),
    ("switches", "VisionAttention/hostAttention_whoel_array", "QWEN3_5_4B-VISION-ATTENTION",
     at("Qwen3_5/vision_switches/build/work/attn/input_with_addresses.mlir")),
    ("switches", "dequant_mm_bfp16_acc16_512x1024", "VISION",
     at("Qwen3_5/vision_switches_acc16/build/work/mm/input_with_addresses.mlir")),
    ("switches", "VisionAttention/hostAttention_whoel_array", "QWEN3_5_4B-VISION-ATTENTION",
     at("Qwen3_5/vision_switches_acc16/build/work/attn/input_with_addresses.mlir")),

    # ---- batch 1 -------------------------------------------------------
    ("batch1", "Dequant_Q4_0_w128x512", None, at("Dequant_Q4_0_w128x512", IRON)),
    ("batch1", "Dequant_Q4_1_w128x512", None, at("Dequant_Q4_1_w128x512", IRON)),
    ("batch1", "Gemma4/attention_DH_256_prefill", None,
     at("Gemma4/attention_DH_256_prefill", IRON)),
    ("batch1", "Gemma4/attention_DH_512_prefill", None,
     at("Gemma4/attention_DH_512_prefill", IRON)),
    ("batch1", "Gemma4/conv1d_prefill", None, at("Gemma4/conv1d_prefill", IRON)),
    ("batch1", "Gemma4/decoding", "GEMMA4_E4B",
     at("Gemma4/decoding/build/GEMMA4_E4B/bitstream/from_iron/input_with_addresses.mlir")),
    ("batch1", "Gemma4/lm_head_npu_bin", "GEMMA4_E4B",
     at("Gemma4/lm_head_npu_bin/build/GEMMA4_E4B/bitstream/from_iron",
        "input_with_addresses.mlir")),
    ("batch1", "LiquidAI/conv1d", None, at("LiquidAI/conv1d", IRON)),
    ("batch1", "Qwen3_5/bidirectional_attention_prefill", None,
     at("Qwen3_5/bidirectional_attention_prefill", IRON)),
    ("batch1", "generic_prefill_attention/attention_DH_128_GQA_1_4", None,
     at("generic_prefill_attention/attention_DH_128_GQA_1_4", IRON)),
    ("batch1", "generic_prefill_attention/attention_DH_64_GQA_1_4", None,
     at("generic_prefill_attention/attention_DH_64_GQA_1_4", IRON)),
    ("batch1", "MM/host7_mt_variant_bias", "QWEN2_5_3B-VISION-MM",
     at("batch1/MM/host7_mt_variant_bias", IRON)),
    ("batch1", "MM/host7_mt_variant_bias", "QWEN3_5-OMNI-VISION-MM",
     at("batch1/MM_high/MM/host7_mt_variant_bias", IRON)),
]

# generic_decoding_layer keeps one build tree per MODEL_TYPE, so all of them
# survived. That makes it the only unit whose whole sweep can be re-checked.
for model_type in ["HUNYUAN_DENSE_1_8B", "LLAMA_3_1_8B", "LLAMA_3_2_1B", "LLAMA_3_2_3B",
                   "NANBEIGE_3B", "PHI4_4B", "QWEN3_0_6B", "QWEN3_1_7B", "QWEN3_4B",
                   "QWEN3_8B", "QWEN3_ASR_1_7B", "QWEN3_ASR_1_7B_MIX"]:
    BUILDS.append(("batch1", "generic_decoding_layer", model_type,
                   at("generic_decoding_layer/build", model_type,
                      "bitstream/from_iron/input_with_addresses.mlir")))


# Directory names that are part of the build layout, never a MODEL_TYPE.
BUILD_DIRS = ("bitstream", "mlir", "kernel", "xclbins", "work", "from_iron", "insts")


def discover():
    """Every built design under port/, found by walking the tree.

    The hand-written BUILDS list above only covers step 2, the .switches apps
    and batch 1. Batches 2 and 3 were never added to it, so their builds were
    never re-checked. This walks the tree instead, so nothing is missed just
    because somebody forgot to add a row.

    Returns the same shape as BUILDS.
    """
    rows = []
    skipped = []
    for dirpath, _dirnames, filenames in os.walk(PORT):
        if "input_with_addresses.mlir" not in filenames:
            continue
        path = os.path.join(dirpath, "input_with_addresses.mlir")
        rest = os.path.relpath(dirpath, PORT).split(os.sep)
        if "build" not in rest:
            continue
        cut = rest.index("build")
        unit = "/".join(rest[:cut])
        after = rest[cut + 1:]
        # A .switches app merges several leaf designs into one xclbin. The
        # design under build/work/<name> belongs to a LEAF unit, not to the
        # app, so checking it against the app's artifact compares the wrong
        # things. Those builds are in the BUILDS list above with their real
        # leaf unit names; skip them here instead of printing a false UNKNOWN.
        if "switches" in unit and after[:1] == ["work"]:
            skipped.append(path)
            continue
        # Some units were copied under a batch folder to run a second sweep
        # in parallel. Strip that folder so the copy maps to the real unit.
        parts = unit.split("/")
        while parts and (parts[0].startswith("batch") or parts[0].endswith("_high")):
            parts.pop(0)
        unit = "/".join(parts) or unit
        model_type = after[0] if after and after[0] not in BUILD_DIRS else None
        rows.append(("disk", unit, model_type, path))
    if skipped:
        print("note: skipped %d leaf design(s) inside .switches apps; they are "
              "in the BUILDS list above under their own leaf unit names."
              % len(skipped))
    return sorted(rows)


def run(unit, model_type, path, extra=()):
    command = [sys.executable, "-I", VERIFY, "--unit", unit, "--mlir", path]
    if model_type:
        command += ["--model-type", model_type]
    command += list(extra)
    done = subprocess.run(command, capture_output=True, text=True)
    text = (done.stdout + done.stderr).strip()
    outcome = "TOOL-ERROR"
    for word in ("VERIFIED", "NO-RTPS-EXPECTED", "NO-ENGINE", "UNKNOWN", "MISMATCH"):
        if ("\n%s:" % word) in "\n" + text:
            outcome = word
            break
    return done.returncode, outcome, text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--only", default=None, help="substring filter on the unit")
    parser.add_argument("--discover", action="store_true",
                        help="walk port/ for built designs instead of using the "
                             "hand-written list, so batches 2 and 3 are covered too")
    options = parser.parse_args()
    builds = discover() if options.discover else BUILDS

    counts = {}
    print("%-9s %-54s %-28s %-16s %s"
          % ("group", "unit", "MODEL_TYPE", "outcome", "checked"))
    for row in builds:
        group, unit, model_type, path = row[:4]
        extra = row[4] if len(row) > 4 else ()
        if options.only and options.only not in unit:
            continue
        if not os.path.isfile(path):
            outcome, text, code = "NO-BUILD-TREE", "the build tree no longer exists", 0
        else:
            code, outcome, text = run(unit, model_type, path, extra)
        counts[outcome] = counts.get(outcome, 0) + 1
        checked = ""
        for line in text.splitlines():
            if "checked " in line and line.split(":")[0] in (
                    "VERIFIED", "NO-RTPS-EXPECTED", "NO-ENGINE", "UNKNOWN", "MISMATCH"):
                checked = line.split("checked ", 1)[1].rstrip(".")
                break
        print("%-9s %-54s %-28s %-16s %s"
              % (group, unit, model_type or "-", outcome, checked))
        if options.verbose and text:
            for line in text.splitlines():
                print("        | " + line)
    print()
    for outcome in sorted(counts):
        print("%-18s %d" % (outcome, counts[outcome]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
