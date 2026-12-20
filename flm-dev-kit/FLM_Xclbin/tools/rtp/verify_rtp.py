#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Check a built design's RTP addresses against what the engine hard-codes.

Run this after `make bitstream`. It reads the addresses the compiler chose out
of `input_with_addresses.mlir` and compares every load-bearing RTP with the
address the FastFlowLM engine writes. A mismatch means the kernel would read
stale data and compute wrong numbers with no error, so this exits non-zero.

THE THREE OUTCOMES
------------------
The old version of this tool had one word for "pass" and used it for two very
different things. It printed

    ok: ... : 0 load-bearing RTP buffer(s) are where the engine expects.

both when a design really had no RTP and when the map simply had nothing to
say about it. The second case is a build nobody checked, dressed up as a build
that passed. It hid a real moved RTP on `Gemma4/lm_head_npu_bin`.

So this tool now reports one of these, and never blurs them:

    VERIFIED          at least one RTP was compared, and every one matches.
                      exit 0.
    NO-RTPS-EXPECTED  this design has no RTP buffer, and a person wrote down
                      why in pins.override.json under "_no_rtps". exit 0.
    NO-ENGINE         the design has RTP buffers, but no shipped model uses
                      this artifact, so no engine reads them. exit 0.
    NO-RTPS-IN-DESIGN one build/ holds several designs (--variant names this
                      one), the records name every RTP per design, none is
                      listed for this design, and none of its buffers looks
                      like an RTP. exit 0.
    UNKNOWN           the map has no entry, or only guesses, or the build has
                      an RTP-shaped buffer nobody has accounted for.
                      NOTHING WAS CHECKED. exit 3.
    MISMATCH          an RTP is at the wrong address or has vanished. exit 1.

Exit codes:
    0  VERIFIED, NO-RTPS-EXPECTED, NO-ENGINE or NO-RTPS-IN-DESIGN - the line
       says which
    1  MISMATCH: an RTP is at the wrong address, or has disappeared
    2  the tool could not run (no built file, bad map, bad arguments)
    3  UNKNOWN: nothing was checked, and that is not a pass

Examples:
    verify_rtp.py --unit Qwen3_5/qwen3_5_decoding --model-type QWEN3_5_4B \\
        --build-dir /path/to/unit/build/QWEN3_5_4B
    verify_rtp.py --mlir build/bitstream/from_iron/input_with_addresses.mlir \\
        --unit dequant_mm_512x512x512
    verify_rtp.py --self-test        # proves the check really fails on a bad pin
"""

import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rtp_lib  # noqa: E402

VERIFIED = "VERIFIED"
NO_RTPS = "NO-RTPS-EXPECTED"
NO_ENGINE = "NO-ENGINE"
NO_RTPS_IN_DESIGN = "NO-RTPS-IN-DESIGN"
UNKNOWN = "UNKNOWN"
MISMATCH = "MISMATCH"

EXIT_CODE = {VERIFIED: 0, NO_RTPS: 0, NO_ENGINE: 0, NO_RTPS_IN_DESIGN: 0, MISMATCH: 1, UNKNOWN: 3}


class Result:
    def __init__(self):
        self.outcome = UNKNOWN
        self.checked = 0           # buffer instances actually compared
        self.families_checked = 0  # RTP families actually compared
        self.other_designs = 0     # rows skipped: they belong to another design
        self.problems = []         # wrong address, or vanished
        self.unknowns = []         # (family, why nothing could be checked)
        self.conflicts = []        # one artifact, models that need different addresses
        self.notes = []


def describe_evidence(row):
    evidence = row.get("evidence")
    if isinstance(evidence, list) and evidence:
        return evidence[0]
    if isinstance(evidence, str):
        return evidence
    if row.get("engines"):
        return "engine " + ", ".join(row["engines"])
    return "see engine_rtp_map.json"


def allowed_addresses(row):
    """Every address this row lists, first one first."""
    return rtp_lib.allowed_addresses(row)


def legal_for(row, model, variant, used, model_to_engines, rtp_map):
    """Which of the row's addresses are legal FOR THIS MODEL.

    Returns (addresses, why_not). `addresses` is None when the record does not
    let us say, and `why_not` then explains what is missing. This is the heart
    of the per-model fix: the old code compared the build against the union of
    every consumer's addresses, so a file that was right for one model passed
    for a model it was wrong for.
    """
    allowed = allowed_addresses(row)
    if not allowed:
        return None, ("the map grades this %s but records no address, so there "
                      "is nothing to compare against. Read the engine and add "
                      "it to pins.override.json." % row["status"])
    if len(allowed) == 1:
        return allowed, None

    mode = row.get("mode")
    by_variant = row.get("by_variant") or {}
    by_model = row.get("by_model") or {}

    if variant and variant in by_variant:
        legal = set(by_variant[variant])
        if model and model in by_model:
            # Both are recorded: the design narrows it, and the model narrows
            # it again. Take only what passes both.
            legal &= set(by_model[model])
        return sorted(legal), None
    if model and model in by_model:
        return sorted(by_model[model]), None
    if mode == "base":
        # The buffer sits at the first address; the rest are fields inside it.
        return [allowed[0]], None
    if mode == "all":
        return sorted(allowed), None

    if by_variant and not variant:
        return None, ("this row lists %d addresses and says which build "
                      "variant needs which (%s). Re-run with --variant naming "
                      "the one this build is."
                      % (len(allowed), ", ".join(sorted(by_variant))))
    if by_model and model and model not in by_model:
        return None, ("this row lists %d addresses per model and has no row "
                      "for '%s'. Read that model's engine and add it to "
                      "by_model in pins.override.json." % (len(allowed), model))

    # Nothing in the record says how to read the list. If the build uses every
    # address on it, nothing was chosen and there is no ambiguity to resolve.
    if used and set(used) == set(allowed):
        return sorted(allowed), None
    return None, ("the record lists %s and does not say which of them this "
                  "model needs, and this build uses only %s. A list on its own "
                  "means 'any of these will do', which is how a kernel built "
                  "for one model passes and is wrong for another. Add mode, "
                  "by_model or by_variant to pins.override.json."
                  % (allowed, sorted(used) if used else "none of them"))


def check_family(result, entry, name, row, instances, models, variant,
                 model_to_engines, rtp_map):
    """Compare one RTP family against every model that loads this artifact.

    One artifact, several models, one answer per model. If the models do not
    agree about which address is legal, that is a finding in itself: one file
    cannot serve them both and the unit needs a build per model.
    """
    used = sorted({address for address in (instances or {}).values()})
    legal_by_model = {}
    for model in models:
        legal_by_model[model] = legal_for(row, model, variant, used,
                                          model_to_engines, rtp_map)

    # Do the consumers disagree? Compare only the models we could answer for.
    answered = {m: tuple(v) for m, (v, _why) in legal_by_model.items() if v is not None}
    if len(set(answered.values())) > 1:
        groups = {}
        for model, values in answered.items():
            groups.setdefault(values, []).append(model)
        lines = ["    %s needs %s" % (", ".join(sorted(m or "(unnamed)" for m in mods)), list(values))
                 for values, mods in sorted(groups.items())]
        result.conflicts.append(
            "the models that load this artifact do not agree about '%s':\n%s\n"
            "        One file cannot be right for all of them. This unit needs "
            "a build per model, and kernel_assignment.json should point each "
            "model at its own artifact." % (name, "\n".join(lines)))

    # Nothing in the build at all.
    if not instances:
        wanted = sorted({a for v, _w in legal_by_model.values() if v for a in v})
        result.problems.append(
            "RTP family '%s' is gone from the build. The engine writes %s there "
            "(%s). A renamed or dropped RTP is as bad as a moved one."
            % (name, wanted or allowed_addresses(row), describe_evidence(row)))
        return

    # Models we cannot answer for: nothing is checked for them, so UNKNOWN.
    unresolved = [(m, why) for m, (v, why) in legal_by_model.items() if v is None]
    if unresolved:
        for model, why in unresolved:
            result.unknowns.append(
                ("%s (for %s)" % (name, model or "no shipped model"), why))
        if not answered:
            return

    result.families_checked += 1
    seen = set()
    for buffer_name, address in sorted(instances.items()):
        result.checked += 1
        wrong_for = sorted((m or "(no shipped model)")
                           for m, values in answered.items()
                           if address not in values)
        if not wrong_for or buffer_name in seen:
            continue
        seen.add(buffer_name)
        wanted = sorted({a for values in answered.values() for a in values})
        result.problems.append(
            "%s is at %d. That is NOT an address the engine of %s writes; for "
            "%s the engine writes %s.\n"
            "        engine: %s\n"
            "        fix: build this unit for that model, or pin the buffer "
            "with address = %s at its aie.buffer call."
            % (buffer_name, address,
               ", ".join(wrong_for), "that model" if len(wrong_for) == 1 else "them",
               wanted, describe_evidence(row), wanted[0]))

    # "all" means every listed address really is in use at the same time.
    if row.get("mode") == "all":
        missing = sorted(set(allowed_addresses(row)) - set(used))
        if missing:
            result.problems.append(
                "'%s' is recorded as mode \"all\": the engine writes every one "
                "of %s in a single run, but this build has no buffer at %s. "
                "Part of the design is missing or has moved."
                % (name, allowed_addresses(row), missing))


def consumers_of(entry, only_model):
    """The models that load this artifact, or just the one that was asked for."""
    models = list(entry.get("models") or [])
    if only_model:
        return [only_model]
    return models


def in_other_design(name, row, variant):
    """Does this map row belong to a design other than `variant`?

    Two ways a row names its design: a "<design>.<family>" name, as the lock
    file records the apps of a .switches build ("dec.rtp"), or by_variant in
    pins.override.json. A row that names no design belongs to every one.
    """
    if "." in name:
        return name.split(".", 1)[0] != variant
    by_variant = row.get("by_variant")
    return bool(by_variant) and variant not in by_variant


def check(entry, built, known_names=(), no_rtps_record=None, report_unbound=False,
          only_model=None, variant=None, model_to_engines=None, rtp_map=None,
          one_design=False):
    """Compare one build against one map entry. Returns a Result.

    The shape of this function is the fix. It walks the BUILD as well as the
    map, so a buffer the map forgot still gets noticed, and it keeps a running
    count of what it really compared, so "nothing" can never print as "fine".

    one_design: the build is one design out of several in one build/ (an app
    of a .switches file, say), and `variant` names it. A row that belongs to
    another design (see in_other_design) is skipped instead of being reported
    as gone.
    """
    result = Result()
    models = consumers_of(entry, only_model)
    if not models:
        # No shipped model loads this artifact, so no engine reads its RTPs.
        # The NO_ENGINE rows below already say so; keep one unnamed consumer
        # so the loops have something to walk.
        models = [None]

    by_family = collections.defaultdict(dict)
    for name, address in built.items():
        by_family[rtp_lib.family(name)][name] = address

    accounted = set()      # families the map has an opinion about
    rtp_families = set()   # families that are an RTP at all, whatever the grade

    for name, row in sorted((entry.get("rtps") or {}).items()):
        if one_design and in_other_design(name, row, variant):
            result.other_designs += 1
            continue
        if one_design:
            # This design's own buffers carry no "<design>." prefix.
            name = name.split(".", 1)[-1]
        status = row["status"]
        instances = by_family.get(name)
        rtp_families.add(name)

        if status in rtp_lib.PROVEN:
            accounted.add(name)
            check_family(result, entry, name, row, instances, models, variant,
                         model_to_engines, rtp_map)
            continue

        if status == "NO_ENGINE":
            accounted.add(name)
            result.notes.append(
                "note: '%s' is an RTP, but no shipped model uses this artifact, "
                "so no engine reads it. Left to the allocator." % name)
            continue

        if status == "LOCKED_ONLY":
            accounted.add(name)
            result.notes.append(
                "note: '%s' is in rtp_addresses.lock.txt but no engine was "
                "found that writes it. The lock file's own check covers it."
                % name)
            continue

        # CANDIDATE or UNKNOWN. A guess is not a check.
        if not instances:
            # The family is not in this build at all, so it cannot be wrong
            # here. Usually a scanner placeholder or a sibling's buffer name.
            accounted.add(name)
            result.notes.append(
                "note: the map lists '%s' as %s, but this build has no buffer "
                "in that family. Nothing to check." % (name, status))
            continue
        accounted.add(name)
        result.unknowns.append((
            name,
            "the map only grades this %s - a name match, not a reading of the "
            "engine. %d buffer(s) of this family are in the build and none was "
            "checked. Read the engine file gen_pins.py names, then record the "
            "address in pins.override.json." % (status, len(instances))))

    # Buffers the unit's own source calls an RTP. The map's family names come
    # from the same scan, so these usually line up; when they do not it is
    # because the scanner caught a variable name rather than the real buffer.
    for buffer in entry.get("source_rtp_buffers") or []:
        prefix = (buffer.get("name_prefix") or "").rstrip("_")
        if not prefix or prefix in accounted:
            continue
        rtp_families.add(prefix)
        if prefix not in by_family:
            result.notes.append(
                "note: %s:%s declares an RTP the scanner recorded as '%s', and "
                "no buffer of this build has that name. Probably a variable "
                "name, not a buffer name."
                % (buffer.get("file", "?"), buffer.get("line", "?"), prefix))
            continue
        result.unknowns.append((
            prefix,
            "the unit's own source (%s:%s) calls this an RTP and the map says "
            "nothing about it." % (buffer.get("file", "?"), buffer.get("line", "?"))))

    # The backstop. A built buffer whose name is an RTP name somewhere in the
    # fleet, that nothing above has accounted for, means the map is incomplete.
    # This is the leg that would have caught Gemma4/lm_head_npu_bin by itself.
    for name in sorted(by_family):
        if name in accounted or name in rtp_families:
            continue
        if not rtp_lib.looks_like_rtp(name, known_names):
            continue
        result.unknowns.append((
            name,
            "this build has %d buffer(s) in family '%s', which is an RTP name "
            "elsewhere in the fleet, and this artifact's map entry says "
            "nothing about it." % (len(by_family[name]), name)))

    if report_unbound:
        occupied = set(built.values())
        unbound = [a for a in entry.get("engine_addresses_not_bound_to_a_buffer", [])
                   if a not in occupied]
        if unbound:
            result.notes.append(
                "note: engines serving this unit also write %d address(es) no "
                "buffer of this build occupies: %s. Most belong to the unit's "
                "sibling xclbins, but check any that look like this design's."
                % (len(unbound), ", ".join(str(a) for a in unbound[:20])))

    result.outcome = decide(result, entry, rtp_families, no_rtps_record)
    return result


def decide(result, entry, rtp_families, no_rtps_record):
    """Turn the evidence into exactly one of the outcomes."""
    if result.problems:
        return MISMATCH
    if result.unknowns:
        return UNKNOWN
    if result.checked > 0:
        return VERIFIED

    # Nothing was compared. This is the branch that used to lie.
    if rtp_families:
        # Every RTP family belongs to an artifact no shipped model uses.
        return NO_ENGINE
    if no_rtps_record:
        return NO_RTPS
    if result.other_designs:
        # Every recorded RTP lives in another design, and the backstop above
        # found nothing RTP-shaped here. Not NO-ENGINE: an engine may read them.
        return NO_RTPS_IN_DESIGN
    result.unknowns.append((
        "(whole unit)",
        "no RTP family was checked and nothing positively establishes that "
        "this design has none. Read the engine for the slots this artifact "
        "fills. If it really has no RTP, record it under \"_no_rtps\" in "
        "pins.override.json with a `why` naming what you read."))
    return UNKNOWN


def report(result, unit, artifact, extra=(), models=()):
    """Print the outcome. The counts are always on the headline line."""
    for note in result.notes:
        print(note)
    for line in extra:
        print(line)
    for conflict in result.conflicts:
        print("CONFLICT: " + conflict, file=sys.stderr)

    who = ("for %d model(s): %s" % (len(models), ", ".join(sorted(m for m in models if m)))
           if any(models) else "no shipped model loads this artifact")
    head = "%s: %s (%s): checked %d RTP buffer(s) in %d famil%s, %s." % (
        result.outcome, unit, artifact, result.checked, result.families_checked,
        "y" if result.families_checked == 1 else "ies", who)

    if result.outcome == MISMATCH:
        print("%s %d RTP(s) are at the wrong address or missing."
              % (head, len(result.problems)), file=sys.stderr)
        for problem in result.problems:
            print("    - " + problem, file=sys.stderr)
        print("\n    The engine writes these addresses while the kernel runs. A wrong\n"
              "    address is not a build failure, it is wrong numbers with no error.\n"
              "    See notes/13-rtp-pinning-system.md.", file=sys.stderr)
        if result.unknowns:
            print("\n    Also UNKNOWN, and therefore also unchecked:", file=sys.stderr)
            for name, why in result.unknowns:
                print("    - %s: %s" % (name, why), file=sys.stderr)
        return EXIT_CODE[MISMATCH]

    if result.outcome == UNKNOWN:
        print(head, file=sys.stderr)
        print("    NOTHING WAS CHECKED. This is not a pass. %d item(s) are "
              "unaccounted for:" % len(result.unknowns), file=sys.stderr)
        for name, why in result.unknowns:
            print("    - %s: %s" % (name, why), file=sys.stderr)
        print("\n    A build in this state may have a moved RTP and no one would\n"
              "    know. See notes/18-rtp-audit.md.", file=sys.stderr)
        return EXIT_CODE[UNKNOWN]

    print(head)
    if result.outcome == NO_RTPS:
        print("    This design has no RTP buffer. That was established by "
              "reading the engine, not by the map being silent.")
    elif result.outcome == NO_ENGINE:
        print("    This design has RTP buffers, but no shipped model uses this "
              "artifact, so nothing reads them.")
    elif result.outcome == NO_RTPS_IN_DESIGN:
        print("    This design has no RTP buffer. The records list %d RTP "
              "famil%s, all for other designs of this build, and no buffer here "
              "looks like an RTP." % (result.other_designs,
                                      "y" if result.other_designs == 1 else "ies"))
    return EXIT_CODE[result.outcome]


# ---------------------------------------------------------------- self-test

def self_test():
    """Prove the check fails on a bad pin AND on a build it never looked at."""
    known = {"RTP_L_attn_qk_core", "rtp"}
    entry = {
        "unit": "fake/unit",
        "rtps": {
            "RTP_L_attn_qk_core": {
                "status": "LOAD_BEARING",
                "address": 53248,
                "evidence": ["fake_engine.cpp:1 attn_qk_addr"],
            },
            "scratch": {"status": "LOCKED_ONLY", "address": 100},
        },
        "source_rtp_buffers": [],
        "engine_addresses_not_bound_to_a_buffer": [],
    }
    good = {"RTP_L_attn_qk_core_2_3": 53248, "scratch_2_3": 999}
    bad = {"RTP_L_attn_qk_core_2_3": 6144, "scratch_2_3": 999}
    missing = {"scratch_2_3": 999}
    failures = []

    def expect(label, result, outcome, checked=None):
        ok = result.outcome == outcome and (checked is None or result.checked == checked)
        print("%-62s %s (%s, checked %d)"
              % (label, "ok" if ok else "FAILED", result.outcome, result.checked))
        if not ok:
            failures.append(label)

    expect("1 a correct pin is VERIFIED",
           check(entry, good, known), VERIFIED, 1)
    expect("2 a wrong address is MISMATCH",
           check(entry, bad, known), MISMATCH)
    expect("3 a vanished RTP is MISMATCH",
           check(entry, missing, known), MISMATCH)
    expect("4 a LOCKED_ONLY buffer moving is still VERIFIED",
           check(entry, {"RTP_L_attn_qk_core_2_3": 53248, "scratch_2_3": 7}, known),
           VERIFIED, 1)

    # The bug this tool was rewritten for.
    empty_entry = {"unit": "fake/unit", "rtps": {}, "source_rtp_buffers": [],
                   "engine_addresses_not_bound_to_a_buffer": []}
    expect("5 an empty map entry over an RTP-named build is UNKNOWN",
           check(empty_entry, {"rtp_2_0": 49152, "w_0": 0}, known), UNKNOWN, 0)
    expect("6 an empty map entry over a build with no RTP, and no _no_rtps "
           "record, is UNKNOWN",
           check(empty_entry, {"w_0": 0, "x_1": 16384}, known), UNKNOWN, 0)
    expect("7 the same build WITH a _no_rtps record is NO-RTPS-EXPECTED",
           check(empty_entry, {"w_0": 0, "x_1": 16384}, known,
                 no_rtps_record={"why": "read the engine"}), NO_RTPS, 0)

    guess_entry = {"unit": "fake/unit",
                   "rtps": {"rtp": {"status": "CANDIDATE", "addresses": [49152]}},
                   "source_rtp_buffers": [],
                   "engine_addresses_not_bound_to_a_buffer": []}
    expect("8 a CANDIDATE-grade entry is UNKNOWN, never a pass",
           check(guess_entry, {"rtp_2_0": 49152}, known), UNKNOWN, 0)

    proven_no_address = {"unit": "fake/unit",
                         "rtps": {"rtp": {"status": "LOAD_BEARING"}},
                         "source_rtp_buffers": [],
                         "engine_addresses_not_bound_to_a_buffer": []}
    expect("9 LOAD_BEARING with no address recorded is UNKNOWN",
           check(proven_no_address, {"rtp_2_0": 49152}, known), UNKNOWN, 0)

    source_says_rtp = {"unit": "fake/unit", "rtps": {},
                       "source_rtp_buffers": [{"name_prefix": "L_buffer",
                                               "file": "iron/x.py", "line": 7}],
                       "engine_addresses_not_bound_to_a_buffer": []}
    expect("10 the unit's own source naming an RTP the map misses is UNKNOWN",
           check(source_says_rtp, {"L_buffer_2_0": 49152}, known), UNKNOWN, 0)

    no_engine_entry = {"unit": "fake/unit",
                       "rtps": {"rtp": {"status": "NO_ENGINE"}},
                       "source_rtp_buffers": [],
                       "engine_addresses_not_bound_to_a_buffer": []}
    expect("11 an RTP no shipped model reads is NO-ENGINE, not VERIFIED",
           check(no_engine_entry, {"rtp_2_0": 49152}, known), NO_ENGINE, 0)

    # ---- the shared-artifact bug: one artifact, several models ----------
    # notes/22-shared-artifact-audit.md. The real case was conv.xclbin built
    # at 49152 while the engine of three of its seven models writes only 49664.
    def shared(row_extra):
        row = {"status": "CONFIRMED", "addresses": [49152, 49664],
               "evidence": ["engine.cpp:56 l_address"]}
        row.update(row_extra)
        return {"unit": "fake/conv", "models": ["qwen3.5:4b", "qwen3.6-moe:35b-a3b"],
                "rtps": {"L_buffer": row}, "source_rtp_buffers": [],
                "engine_addresses_not_bound_to_a_buffer": []}

    t16 = {"L_buffer_2_0": 49152, "L_buffer_2_1": 49152}
    t1 = {"L_buffer_2_0": 49664, "L_buffer_2_1": 49664}

    expect("15 two addresses, no breakdown, build picks one -> UNKNOWN",
           check(shared({}), t16, known), UNKNOWN, 0)

    by_model = {"by_model": {"qwen3.5:4b": [49152, 49664],
                             "qwen3.6-moe:35b-a3b": [49664]}}
    result = check(shared(by_model), t16, known)
    expect("16 a build wrong for ONE consuming model is MISMATCH", result, MISMATCH)
    ok16 = any("qwen3.6-moe:35b-a3b" in p for p in result.problems)
    print("%-62s %s" % ("16b the failing model is named", "ok" if ok16 else "FAILED"))
    if not ok16:
        failures.append("16b")
    ok16c = bool(result.conflicts)
    print("%-62s %s" % ("16c the artifact is reported as unservable by one file",
                        "ok" if ok16c else "FAILED"))
    if not ok16c:
        failures.append("16c")

    expect("17 the same bytes are VERIFIED for the model they suit",
           check(shared(by_model), t16, known, only_model="qwen3.5:4b"), VERIFIED, 2)
    expect("18 the address every model accepts is VERIFIED for all",
           check(shared(by_model), t1, known), VERIFIED, 2)

    by_variant = {"by_variant": {"conv": [49664], "convb": [49152]}}
    expect("19 a per-variant row with no --variant is UNKNOWN",
           check(shared(by_variant), t16, known), UNKNOWN, 0)
    expect("20 the same build named by --variant is VERIFIED",
           check(shared(by_variant), t16, known, variant="convb"), VERIFIED, 2)
    expect("21 the wrong variant label is MISMATCH",
           check(shared(by_variant), t16, known, variant="conv"), MISMATCH)

    # mode "all": an even-row / odd-row pair, both in use at once.
    pair = {"unit": "fake/mm", "models": ["qwen3.5:4b"],
            "rtps": {"K_div_k": {"status": "CONFIRMED", "mode": "all",
                                 "addresses": [54784, 61696],
                                 "evidence": ["seq.hpp:43 even/odd"]}},
            "source_rtp_buffers": [], "engine_addresses_not_bound_to_a_buffer": []}
    expect("22 mode all with both addresses in use is VERIFIED",
           check(pair, {"K_div_k_2_0": 54784, "K_div_k_3_0": 61696}, known), VERIFIED, 2)
    expect("23 mode all with half the design missing is MISMATCH",
           check(pair, {"K_div_k_2_0": 54784, "K_div_k_4_0": 54784}, known), MISMATCH)

    # mode "base": the extra numbers are fields inside one buffer.
    base = {"unit": "fake/acc16", "models": ["qwen3.5:4b"],
            "rtps": {"rtp_act": {"status": "CONFIRMED", "mode": "base",
                                 "addresses": [5440, 5444, 5448, 5452],
                                 "evidence": ["seq_gen.hpp:22 ACT_ADDR"]}},
            "source_rtp_buffers": [], "engine_addresses_not_bound_to_a_buffer": []}
    expect("24 mode base, buffer at the base address, is VERIFIED",
           check(base, {"rtp_act_2_0": 5440}, known), VERIFIED, 1)
    expect("25 mode base, buffer at a field offset, is MISMATCH",
           check(base, {"rtp_act_2_0": 5444}, known), MISMATCH)

    # Several designs in one build/ (the apps of a .switches file): each row
    # names its design in by_variant, and each design is checked on its own.
    apps = {"unit": "fake/switches", "models": ["qwen3.5:4b"],
            "rtps": {"K_div_k": {"status": "CONFIRMED", "address": 54784,
                                 "by_variant": {"mm": [54784]},
                                 "evidence": ["seq.hpp:43"]},
                     "L_buffer": {"status": "CONFIRMED", "address": 49664,
                                  "by_variant": {"conv": [49664]},
                                  "evidence": ["seq.cpp:56"]}},
            "source_rtp_buffers": [], "engine_addresses_not_bound_to_a_buffer": []}
    conv_app = {"L_buffer_2_0": 49664, "w_0": 0}
    expect("26 another design's row is skipped, not reported as gone",
           check(apps, conv_app, known, variant="conv", one_design=True), VERIFIED, 1)
    expect("27 a design every row skips, with no RTP-shaped buffer, is "
           "NO-RTPS-IN-DESIGN",
           check(apps, {"w_0": 0}, known, variant="lm", one_design=True),
           NO_RTPS_IN_DESIGN, 0)
    expect("28 without one_design, a missing by_variant row is still MISMATCH",
           check(apps, conv_app, known, variant="conv"), MISMATCH)

    # The lock file names the apps of a .switches build "<app>.<buffer>".
    lock_apps = {"unit": "fake/switches", "models": ["cohere-transcribe2:nano"],
                 "rtps": {"dec.rtp": {"status": "LOAD_BEARING", "address": 64000,
                                      "evidence": ["gemm_seq.hpp:120"]},
                          "gemm.rtp": {"status": "LOAD_BEARING", "address": 64000,
                                       "evidence": ["gemm_seq.hpp:120"]}},
                 "source_rtp_buffers": [], "engine_addresses_not_bound_to_a_buffer": []}
    expect("29 an '<app>.' row of another app is skipped, not reported as gone",
           check(lock_apps, {"L_attn_core_2_0": 60672}, {"rtp"}, variant="align",
                 one_design=True), NO_RTPS_IN_DESIGN, 0)
    expect("30 the app's own '<app>.' row is checked against its address",
           check(lock_apps, {"rtp_2_0": 64000}, {"rtp"}, variant="dec", one_design=True),
           VERIFIED, 1)
    expect("31 the app's own '<app>.' row still fails on a moved buffer",
           check(lock_apps, {"rtp_2_0": 63936}, {"rtp"}, variant="dec", one_design=True),
           MISMATCH)

    # The library must refuse to read a file it cannot parse.
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "input_with_addresses.mlir")
        with open(path, "w") as handle:
            handle.write("aie.buffer(%tile_0_2) {sym_name = \"x\"}\n" * 5)
        try:
            rtp_lib.scrape_addresses(path)
            print("%-62s FAILED (no error raised)"
                  % "12 an unparseable built file raises, not returns empty")
            failures.append("12")
        except rtp_lib.RtpToolError:
            print("%-62s ok" % "12 an unparseable built file raises, not returns empty")

        with open(path, "w") as handle:
            handle.write("hello\n")
        try:
            rtp_lib.scrape_addresses(path)
            print("%-62s FAILED (no error raised)" % "13 a file with no aie.buffer raises")
            failures.append("13")
        except rtp_lib.RtpToolError:
            print("%-62s ok" % "13 a file with no aie.buffer raises")

        # Two builds of one unit under one --build-dir must not merge.
        one = os.path.join(folder, "a")
        two = os.path.join(folder, "b")
        os.makedirs(one)
        os.makedirs(two)
        line = ('aie.buffer(%%tile_0_2) {address = %d : i32, sym_name = "rtp_2_0"}\n'
                'aie.buffer(%%tile_0_3) {address = 8 : i32, sym_name = "w_0_0"}\n')
        for folder_name, address in ((one, 49152), (two, 10240)):
            with open(os.path.join(folder_name, "input_with_addresses.mlir"), "w") as handle:
                handle.write(line % address)
        try:
            rtp_lib.collect_built(rtp_lib.find_addresses_files(folder))
            print("%-62s FAILED (merged silently)"
                  % "14 two disagreeing builds under one dir raise")
            failures.append("14")
        except rtp_lib.RtpToolError:
            print("%-62s ok" % "14 two disagreeing builds under one dir raise")

    print()
    if failures:
        print("SELF-TEST FAILED: %s" % ", ".join(failures))
        return 1
    print("self-test: all 31 checks pass.")
    return 0


# --------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--unit", help="build unit path, e.g. Qwen3_5/conv1d_prefill")
    parser.add_argument("--model-type", default=None)
    parser.add_argument("--model", default=None,
                        help="check against ONE model tag that loads this "
                             "artifact, e.g. qwen3.6-moe:35b-a3b. The default "
                             "is every model that loads it.")
    parser.add_argument("--variant", default=None,
                        help="which build variant this is, when one unit can "
                             "produce several designs of one artifact, e.g. "
                             "convb or VISION_MM_A. Matched against by_variant "
                             "in pins.override.json. A row whose by_variant does "
                             "not list it belongs to another design and is "
                             "skipped.")
    parser.add_argument("--build-dir", default=None, help="the unit's build/ directory")
    parser.add_argument("--mlir", default=None, help="an input_with_addresses.mlir directly")
    parser.add_argument("--map", default=None, help="engine_rtp_map.json")
    parser.add_argument("--overrides", default=None, help="pins.override.json")
    parser.add_argument("--require-map", action="store_true",
                        help="kept for old call sites; a missing map entry is "
                             "always UNKNOWN now, so this changes nothing")
    parser.add_argument("--report-unbound", action="store_true",
                        help="also list engine addresses no buffer occupies")
    parser.add_argument("--emit-lock-stanza", action="store_true",
                        help="print a rtp_addresses.lock.txt stanza for this build")
    parser.add_argument("--self-test", action="store_true")
    options = parser.parse_args()

    if options.self_test:
        return self_test()
    if not options.unit:
        parser.error("--unit is required (or use --self-test)")
    if not options.mlir and not options.build_dir:
        parser.error("give --build-dir or --mlir")

    try:
        rtp_map = rtp_lib.load_map(options.map, options.overrides)
        paths = [options.mlir] if options.mlir else rtp_lib.find_addresses_files(options.build_dir)
        if not paths:
            raise rtp_lib.RtpToolError(
                "no input_with_addresses.mlir under %s.\n"
                "       aiecc only writes it when AIECC_FLAGS has "
                "--get-input-with-addresses, and upstream puts it in the output "
                "directory, not inside the .prj." % options.build_dir)
        built = rtp_lib.collect_built(paths)
    except rtp_lib.RtpToolError as error:
        print("error: %s" % error, file=sys.stderr)
        return 2

    if rtp_map.get("_stale_warning"):
        print(rtp_map["_stale_warning"], file=sys.stderr)

    # A unit that builds several designs of one artifact names them with
    # MODEL_TYPE, so that is the variant label unless one was given.
    variant = options.variant or options.model_type
    artifact, entry, why = rtp_lib.artifact_entry_why(rtp_map, options.unit, options.model_type)
    fallback_name = rtp_lib.artifact_name(options.unit, options.model_type)

    extra = []
    if options.emit_lock_stanza:
        extra.append("[%s/rtp_addresses.txt]" % (artifact or fallback_name))
        for name, address in sorted(built.items()):
            extra.append("%s %d" % (name, address))
        extra.append("")

    no_rtps = rtp_map.get("_no_rtps_records") or {}
    record = no_rtps.get(artifact or fallback_name) or no_rtps.get(options.unit.strip("/"))

    if entry is None:
        # This used to print a warning and exit 0. That is the bug.
        result = Result()
        result.outcome = UNKNOWN
        result.unknowns.append(("(whole unit)", why))
        result.unknowns.append((
            "(whole unit)",
            "%d buffer(s) were read out of the build and NONE was compared "
            "with an engine address. Run gen_pins.py for the same unit, read "
            "the engine files it names, and record the addresses in "
            "pins.override.json." % len(built)))
        return report(result, options.unit, fallback_name, extra, models=())

    models = entry.get("models") or []
    if options.model and options.model not in models:
        print("error: '%s' does not load %s. kernel_assignment.json says the "
              "models that do are: %s"
              % (options.model, artifact, ", ".join(models) or "none"),
              file=sys.stderr)
        return 2

    try:
        model_to_engines = rtp_lib.model_engines()
    except rtp_lib.RtpToolError as error:
        print("error: %s" % error, file=sys.stderr)
        return 2

    known = rtp_lib.known_rtp_family_names(rtp_map)
    result = check(entry, built, known, record, options.report_unbound,
                   only_model=options.model, variant=variant,
                   model_to_engines=model_to_engines, rtp_map=rtp_map,
                   one_design=bool(options.variant))
    # A VERIFIED outcome with nothing compared is the bug this tool exists to
    # kill. Make it impossible rather than merely unlikely.
    assert not (result.outcome == VERIFIED and result.checked == 0)
    return report(result, entry["unit"], artifact, extra,
                  models=[options.model] if options.model else models)


if __name__ == "__main__":
    sys.exit(main())
