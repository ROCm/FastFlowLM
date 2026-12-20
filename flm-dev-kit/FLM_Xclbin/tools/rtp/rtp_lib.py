# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Shared helpers for the RTP pinning tools.

An RTP is a run-time parameter buffer: a few bytes inside an AIE core's data
memory that the host engine writes while the kernel runs. The engine writes to
a hard-coded byte address, so the compiler must put the buffer exactly there.

Rule of this file: **never fail quietly.** A helper that finds nothing says so
by raising `RtpToolError`, so the caller cannot mistake "found nothing" for
"everything was fine". That mistake is what made `verify_rtp.py` pass builds it
had never looked at.
"""

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MAP = os.path.join(HERE, "engine_rtp_map.json")
DEFAULT_OVERRIDES = os.path.join(HERE, "pins.override.json")


class RtpToolError(Exception):
    """The tool could not do its job. Never swallow one of these."""


# `aie.buffer(%tile_0_2) {address = 49664 : i32, mem_bank = 3 : i32, sym_name = "L_buffer_2_0"}`
# Upstream mlir-aie prints `mem_bank` between the two; the old fork often did
# not, so anything in between is allowed.
BUFFER_LINE = re.compile(
    r"aie\.buffer\((?P<tile>[^)]*)\)\s*\{\s*address\s*=\s*(?P<address>\d+)\s*:\s*i32"
    r"(?P<middle>(?:\s*,\s*[a-z_]+\s*=\s*[^,}]+)*)"
    r"\s*,\s*sym_name\s*=\s*\"(?P<name>[^\"]+)\""
)
# The tile a buffer sits on, out of the operand: `%tile_<col>_<row>` for a core
# tile, `%mem_tile_<col>_<row>` for a memtile.
TILE_OPERAND = re.compile(r"%(?P<kind>[a-z_]*?)tile_(?P<col>\d+)_(?P<row>\d+)")
TILE_KINDS = {"": "core", "mem_": "mem", "shim_": "shim"}
# Anything at all that declares a buffer. Used only to prove the file really is
# a built design, so a regex that stops matching cannot look like an empty one.
ANY_BUFFER = re.compile(r"aie\.buffer\(")

INSTANCE_SUFFIX = re.compile(r"_\d+_\d+$")
# Some designs put the tile numbers in the middle: `CT_2_0_K_div_k`.
INSTANCE_INFIX = re.compile(r"_\d+_\d+_")

# Grades that mean "we know where this buffer must be".
PROVEN = ("LOAD_BEARING", "CONFIRMED")
# Grades that mean "a name matched, nothing is proven". Never check against one.
GUESSED = ("CANDIDATE", "UNKNOWN")


def family(buffer_name):
    """Drop the tile numbers: `K_div_k_3_0` and `CT_3_0_K_div_k` -> one family."""
    name = INSTANCE_SUFFIX.sub("", buffer_name)
    return INSTANCE_INFIX.sub("_", name)


def tile_of(tile_operand):
    """`%tile_0_2` -> ("core", "0,2"); `%mem_tile_0_1` -> ("mem", "0,1").

    An operand of an unexpected shape comes back as ("other", <the operand>)
    rather than being dropped: a tile we cannot name is still a tile, and
    dropping it would hide buffers.
    """
    match = TILE_OPERAND.search(tile_operand or "")
    if not match:
        return "other", (tile_operand or "").strip() or "?"
    kind = TILE_KINDS.get(match.group("kind"), match.group("kind").rstrip("_"))
    return kind, "%s,%s" % (match.group("col"), match.group("row"))


def scrape_buffers(mlir_path):
    """Read a built design's buffers: [{tile, name, address}, ...].

    This is the one parser. `scrape_addresses` below is a thin view of it, so
    a tool that wants the tiles too cannot drift away from the tool that only
    wants the addresses.

    Raises instead of returning an empty list, because an empty list used to
    read as "this build has no buffers", which no real build ever is.
    """
    if not os.path.isfile(mlir_path):
        raise RtpToolError(
            "no such built file: %s\n"
            "       aiecc only writes input_with_addresses.mlir when "
            "AIECC_FLAGS contains --get-input-with-addresses, and upstream "
            "puts it in the output directory, not inside the .prj."
            % mlir_path
        )
    with open(mlir_path, errors="replace") as handle:
        text = handle.read()

    found = []
    for match in BUFFER_LINE.finditer(text):
        kind, tile = tile_of(match.group("tile"))
        found.append({
            "tile": tile,
            "tile_kind": kind,
            "name": match.group("name"),
            "address": int(match.group("address")),
        })

    declared = len(ANY_BUFFER.findall(text))
    if declared == 0:
        raise RtpToolError(
            "%s declares no aie.buffer at all (%d bytes read). That is not a "
            "built design. Check you pointed at the right file." % (mlir_path, len(text))
        )
    if not found:
        raise RtpToolError(
            "%s has %d aie.buffer declarations but the address regex matched "
            "none of them. The printed shape of aie.buffer has changed and "
            "rtp_lib.BUFFER_LINE must be updated. Until it is, this tool "
            "cannot check anything." % (mlir_path, declared)
        )
    if len(found) * 2 < declared:
        # A partial match is the dangerous middle: half the buffers invisible,
        # and the half that is visible still looks like a full answer.
        raise RtpToolError(
            "%s has %d aie.buffer declarations but the address regex matched "
            "only %d. The tool would be checking less than half the design. "
            "Update rtp_lib.BUFFER_LINE." % (mlir_path, declared, len(found))
        )
    return found


def scrape_addresses(mlir_path):
    """Read a built design's buffer addresses: {sym_name: address}.

    A view of `scrape_buffers`, kept because most callers only want this.
    """
    return {row["name"]: row["address"] for row in scrape_buffers(mlir_path)}


def find_addresses_files(build_dir):
    """Every input_with_addresses.mlir under a build tree, newest first."""
    if not os.path.isdir(build_dir):
        raise RtpToolError("no such build directory: %s" % build_dir)
    hits = []
    for dirpath, _dirnames, filenames in os.walk(build_dir):
        for name in filenames:
            if name == "input_with_addresses.mlir":
                path = os.path.join(dirpath, name)
                hits.append((os.path.getmtime(path), path))
    return [path for _mtime, path in sorted(hits, reverse=True)]


def collect_built(paths):
    """Merge the buffer addresses of one or more built files.

    The old code merged silently with the OLDEST file last, so on a unit whose
    `build/` holds one tree per MODEL_TYPE the first build's addresses quietly
    won. Now two files that disagree are an error, and the message says to
    point `--build-dir` at the MODEL_TYPE subdirectory.
    """
    if not paths:
        raise RtpToolError("no input_with_addresses.mlir to read")
    merged = {}
    source = {}
    for path in paths:
        for name, address in scrape_addresses(path).items():
            if name in merged and merged[name] != address:
                raise RtpToolError(
                    "two built files under this directory disagree about "
                    "buffer '%s': %d in\n         %s\n       and %d in\n         %s\n"
                    "       These are different builds of the same unit. Point "
                    "--build-dir at one MODEL_TYPE subdirectory, or use --mlir."
                    % (name, source[name][1], source[name][0], address, path)
                )
            merged[name] = address
            source[name] = (path, address)
    return merged


def artifact_name(unit, model_type=None):
    """`Qwen3_5/conv1d_prefill` + `CONV_T16` -> `xclbins-Qwen3_5_conv1d_prefill_CONV_T16`."""
    name = "xclbins-" + unit.strip("/").replace("/", "_")
    if model_type:
        name += "_" + model_type
    return name


def load_map(path=None, overrides=None):
    path = path or DEFAULT_MAP
    if not os.path.isfile(path):
        raise RtpToolError("no engine map at %s. Rebuild it: see "
                           "notes/13-rtp-pinning-system.md section 4." % path)
    try:
        with open(path) as handle:
            rtp_map = json.load(handle)
    except ValueError as error:
        raise RtpToolError("engine map %s is not valid JSON: %s" % (path, error))
    if not rtp_map.get("artifacts"):
        raise RtpToolError("engine map %s has no artifacts. It is empty or "
                           "truncated." % path)
    applied, no_rtps = apply_overrides(rtp_map, overrides)
    rtp_map["_overrides_applied"] = applied
    rtp_map["_no_rtps_records"] = no_rtps
    rtp_map["_stale_warning"] = stale_warning(path)
    return rtp_map


ENGINE_ROOTS = ("FLM_DLL/detail", "FLM_DLL/include")
ENGINE_SUFFIXES = (".cpp", ".hpp", ".h", ".json")


def stale_warning(map_path):
    """Is the map older than the engine sources it was built from?

    The map is a snapshot. If someone edits an engine constant, every tool
    here keeps answering from the old snapshot and nothing says so. Costs
    about 30 ms. Returns a message, or None when the map is current.
    """
    eval_root = DEVKIT_DIR
    map_time = os.path.getmtime(map_path)
    newest = 0.0
    newest_file = None
    for root in ENGINE_ROOTS:
        folder = os.path.join(eval_root, root)
        if not os.path.isdir(folder):
            return None  # no engine tree here; nothing to compare against
        for dirpath, _dirnames, filenames in os.walk(folder):
            for name in filenames:
                if not name.endswith(ENGINE_SUFFIXES):
                    continue
                path = os.path.join(dirpath, name)
                when = os.path.getmtime(path)
                if when > newest:
                    newest, newest_file = when, path
    if newest <= map_time:
        return None
    return ("warning: %s is older than the engine source %s. Every address in "
            "it may be out of date. Rebuild the map - see "
            "notes/13-rtp-pinning-system.md section 4."
            % (os.path.basename(map_path), newest_file))


def artifact_entry(rtp_map, unit, model_type=None):
    """Find this unit's entry. Returns (artifact_name, entry), or (None, None)."""
    artifact, entry, _why = artifact_entry_why(rtp_map, unit, model_type)
    return artifact, entry


def artifact_entry_why(rtp_map, unit, model_type=None):
    """Like artifact_entry, but says WHY it failed.

    "no such entry" and "several entries match, I cannot tell which" are very
    different problems and used to look identical to the caller.
    """
    artifacts = rtp_map["artifacts"]
    name = artifact_name(unit, model_type)
    if name in artifacts:
        return name, artifacts[name], "exact artifact name"

    matches = [
        (key, value)
        for key, value in artifacts.items()
        if value["unit"] == unit.strip("/")
        and (model_type is None or value["model_type"] == model_type)
    ]
    if len(matches) == 1:
        return matches[0][0], matches[0][1], "unique match on unit + MODEL_TYPE"
    if len(matches) > 1:
        return None, None, ("ambiguous: %d artifacts match unit '%s' MODEL_TYPE %s "
                            "(%s). Pass the MODEL_TYPE that names one of them."
                            % (len(matches), unit, model_type,
                               ", ".join(sorted(k for k, _v in matches)[:6])))

    # The unit may take no MODEL_TYPE even though one was passed, or the other
    # way round. Fall back to a unique match on the unit path alone.
    by_unit = [
        (key, value) for key, value in artifacts.items() if value["unit"] == unit.strip("/")
    ]
    if len(by_unit) == 1:
        return by_unit[0][0], by_unit[0][1], "unique match on unit path alone"
    if len(by_unit) > 1:
        return None, None, ("ambiguous: unit '%s' has %d artifacts (%s) and "
                            "MODEL_TYPE %s matches none of them by name."
                            % (unit, len(by_unit),
                               ", ".join(sorted(k for k, _v in by_unit)[:6]), model_type))
    return None, None, ("unit '%s' is in no artifact of the map. Either the "
                        "spelling is wrong, or build_units.json does not list "
                        "it, or it is a leaf unit built inside a .switches app."
                        % unit)


def known_rtp_family_names(rtp_map):
    """Every buffer family name that is an RTP SOMEWHERE in the fleet.

    Used as a backstop: if this build has a buffer called `rtp` or
    `L_begin_attn_core` and this artifact's entry says nothing about it, the
    map is incomplete and the answer is UNKNOWN, not "nothing to check".
    One- and two-letter names are left out; they are too common to be a signal.
    """
    names = set()
    for entry in rtp_map["artifacts"].values():
        names.update(entry.get("rtps") or {})
        for buffer in entry.get("source_rtp_buffers") or []:
            prefix = (buffer.get("name_prefix") or "").rstrip("_")
            if prefix:
                names.add(prefix)
    return {name for name in names if len(name) >= 3}


def looks_like_rtp(family_name, known_names):
    """Is this built buffer RTP-shaped? Cheap, generous, never the last word."""
    if family_name in known_names:
        return True
    return "rtp" in family_name.lower()



# ---------------------------------------------------------------- per model
#
# An artifact can be loaded by several models. Each model is driven by its own
# engine, and two engines can hard-code DIFFERENT addresses for the same
# buffer. Checking a build against the UNION of those addresses passes a file
# that is right for one model and wrong for another. So every check below is
# done once per model that actually loads the artifact.

# These tools live at flm-dev-kit/FLM_Xclbin/tools/rtp, so flm-dev-kit is
# three levels up and the engine sources are its FLM_DLL. $FLM_DEVKIT_DIR
# overrides that, for a checkout laid out differently.
DEVKIT_DIR = os.environ.get("FLM_DEVKIT_DIR") or os.path.abspath(
    os.path.join(HERE, os.pardir, os.pardir, os.pardir))
DEVKIT = os.path.join(DEVKIT_DIR, "FLM_DLL")
ENGINES_JSON = os.path.join(DEVKIT, "engines.json")
# A second place to look, for a caller that runs these files from somewhere
# else. $FLM_ENGINES_JSON names it; there is no built-in absolute path.
REPO_ENGINES_JSON = os.environ.get("FLM_ENGINES_JSON") or ENGINES_JSON

# How to read a row that lists more than one address.
#   "all"     every listed address is in use in one build at the same time,
#             usually an even-row / odd-row pair. The build must use them all.
#   "base"    the first address is where the buffer starts; the rest are field
#             offsets the engine writes INSIDE it. The buffer must be at the
#             first address and nowhere else.
#   "choice"  the build picks exactly one. Which one depends on the model or on
#             a build flag, so the row must also carry by_model or by_variant.
MODES = ("all", "base", "choice")


def load_engines_json(path=None):
    """engine -> the model tags it drives."""
    for candidate in (path, ENGINES_JSON, REPO_ENGINES_JSON):
        if candidate and os.path.isfile(candidate):
            with open(candidate) as handle:
                return json.load(handle)
    raise RtpToolError(
        "no engines.json found (looked at %s and %s). Without it this tool "
        "cannot tell which engine drives which model, and a per-model check "
        "is the only kind that is worth anything." % (ENGINES_JSON, REPO_ENGINES_JSON))


def model_engines(path=None):
    """model tag -> the set of engines that drive it."""
    data = load_engines_json(path)
    out = {}
    for engine, entry in data.get("engines", {}).items():
        for model in entry.get("models") or []:
            out.setdefault(model, set()).add(engine)
    if not out:
        raise RtpToolError("engines.json lists no model at all. It is empty or "
                           "its shape has changed.")
    return out


def engine_address_sets(rtp_map):
    """engine -> every address that engine is known to hard-code.

    Coarse: it is every address found anywhere in that engine directory, not
    per buffer. Good enough to say "this engine never writes 49152 at all",
    which is the question that matters. Never used on its own to PASS a build.
    """
    return {engine: {int(a) for a in entry.get("addresses") or {}}
            for engine, entry in (rtp_map.get("engines") or {}).items()}


# Engine directories that serve no model of their own; every engine links them.
SHARED_ENGINES = ("q4nx", "mha", "gemm", "dequant", "lm_head", "vision_common",
                  "include", "_shared")


def addresses_an_engine_writes(rtp_map, engines):
    """The union of the addresses this set of engines hard-codes."""
    sets = engine_address_sets(rtp_map)
    out = set()
    for engine in list(engines) + [e for e in SHARED_ENGINES if e in sets]:
        out |= sets.get(engine, set())
    return out


def allowed_addresses(row):
    """Every address the row lists, in the order the record gave them."""
    allowed = [row["address"]] if row.get("address") is not None else []
    for extra in (row.get("addresses") or []) + (row.get("other_addresses") or []):
        if extra not in allowed:
            allowed.append(extra)
    return allowed


def apply_overrides(rtp_map, path=None):
    """Fold hand-confirmed pins into the map.

    The map can only prove so much on its own. When a person has read the
    engine source and confirmed where an RTP belongs, they record it in
    `pins.override.json` and it becomes as binding as a lock-file entry.

    Shape:
        {"xclbins-Qwen3_5_conv1d_prefill": {
            "L_buffer": {"addresses": [49664], "why": "...:56 l_address"}},
         "_no_rtps": {
            "Dequant_Q4_1_w128x512": {"why": "read the engine, it writes none"}}}

    A key that matches no artifact, or a row with no address, used to be
    skipped in silence - so a typo in this file turned a confirmed pin back
    into an unchecked one with no sign. Both are now errors.

    Returns (pins_applied, no_rtps_records).
    """
    path = path or DEFAULT_OVERRIDES
    if not os.path.exists(path):
        return 0, {}
    try:
        with open(path) as handle:
            overrides = json.load(handle)
    except ValueError as error:
        raise RtpToolError("%s is not valid JSON: %s" % (path, error))

    no_rtps = overrides.get("_no_rtps") or {}
    for key, record in no_rtps.items():
        # A "this design has no RTP" claim is the one that silences the tool
        # completely, so it must carry its evidence or it does not count.
        if len((record or {}).get("why") or "") < 40:
            raise RtpToolError(
                "%s _no_rtps entry '%s' has no usable `why`. Saying a design "
                "has no RTP is what stops this tool checking anything, so it "
                "must name the engine functions you read and what they issue "
                "instead." % (path, key))
    applied = 0
    for key, families in overrides.items():
        if key.startswith("_"):
            continue
        if key in rtp_map["artifacts"]:
            entries = [rtp_map["artifacts"][key]]
        else:
            # A key may also name a build unit, and then it applies to every
            # MODEL_TYPE of that unit.
            entries = [e for e in rtp_map["artifacts"].values() if e["unit"] == key]
        if not entries:
            raise RtpToolError(
                "%s has an entry for '%s', which is neither an artifact name "
                "nor a build unit in the map. A typo here silently removes a "
                "confirmed pin, so this is an error. Known names look like "
                "'xclbins-Qwen3_5_conv1d_prefill' or 'MM/host7_mt_variant_bias'."
                % (path, key))
        for entry in entries:
            applied += apply_one(entry, families, key, path)
    return applied, no_rtps


def apply_one(entry, families, key, path):
    applied = 0
    for name, row in families.items():
        addresses = row.get("addresses") or ([row["address"]] if "address" in row else [])
        if not addresses:
            raise RtpToolError(
                "%s entry '%s' -> '%s' has no `address` and no `addresses`. "
                "An override with no number checks nothing." % (path, key, name))
        if len(row.get("why") or "") < 20:
            raise RtpToolError(
                "%s entry '%s' -> '%s' has no usable `why`. An override is "
                "believed without question, so it must name the engine file "
                "and line the number came from." % (path, key, name))
        mode = row.get("mode")
        by_model = row.get("by_model") or {}
        by_variant = row.get("by_variant") or {}
        check_breakdown(addresses, mode, by_model, by_variant, key, name, path)
        entry["rtps"][name] = {
            "buffer": name,
            "status": "CONFIRMED",
            "address": addresses[0] if len(addresses) == 1 else None,
            # "base" mode cares which address came first, so do not sort it.
            "addresses": addresses if mode == "base" else sorted(addresses),
            "mode": mode,
            "by_model": by_model,
            "by_variant": by_variant,
            "evidence": row.get("why", "hand-confirmed in pins.override.json"),
            "source": "pins.override.json",
        }
        applied += 1
    return applied


def check_breakdown(addresses, mode, by_model, by_variant, key, name, path):
    """A row that lists several addresses must say how to read them.

    This is the rule that stops the shared-artifact bug coming back. Listing
    two addresses and nothing else used to mean "either is fine", so a build
    that was right for one model passed for a model it is wrong for.
    """
    if mode is not None and mode not in MODES:
        raise RtpToolError(
            "%s entry '%s' -> '%s' has mode '%s'. Use one of %s."
            % (path, key, name, mode, ", ".join(MODES)))
    if len(addresses) < 2:
        if mode in ("all", "base"):
            raise RtpToolError(
                "%s entry '%s' -> '%s' has mode '%s' but only one address. "
                "Drop the mode." % (path, key, name, mode))
        return
    if mode in ("all", "base"):
        return
    if by_model or by_variant:
        for where, table in (("by_model", by_model), ("by_variant", by_variant)):
            for label, values in table.items():
                unknown = [v for v in values if v not in addresses]
                if unknown:
                    raise RtpToolError(
                        "%s entry '%s' -> '%s' %s['%s'] names address(es) %s "
                        "that the row itself does not list."
                        % (path, key, name, where, label, unknown))
        return
    raise RtpToolError(
        "%s entry '%s' -> '%s' lists %d addresses (%s) and does not say how to "
        "read them. A list on its own means 'any of these will do', which is "
        "how a kernel built for one model passed its check and was wrong for "
        "another. Add one of:\n"
        "         \"mode\": \"all\"     every address is in use in one build at "
        "once (an even-row / odd-row pair).\n"
        "         \"mode\": \"base\"    the first address is the buffer; the "
        "rest are field offsets inside it.\n"
        "         \"by_model\": {...}  which model needs which address.\n"
        "         \"by_variant\": {...} which build flag or design needs "
        "which address.\n"
        "       See notes/22-shared-artifact-audit.md."
        % (path, key, name, len(addresses), ", ".join(str(a) for a in addresses)))
