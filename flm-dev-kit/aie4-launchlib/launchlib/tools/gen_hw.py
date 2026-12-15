#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Make include/launch/hw/hw_gen.hpp: the hardware facts of npu9 that the launch library uses.

    python3 tools/gen_hw.py [--check]

Two inputs, nothing typed in the header by hand:
  - the AIE4 register database of the knowledge base (registers.tsv, variant `driver`):
    register addresses, fields, memories;
  - tools/device_npu9.py: the facts the database does not have (the fields of an array
    address, the layout of a column, the size of the array, the token actors), each with
    its source.

The header has, in order:
  1. the tile kinds, the fields of an array address, the layout of a column, the array size;
  2. the register classes (BD, lock, start queue, ...) and the address range of each class
     in each kind. The class of a register comes from its NAME in the database (RULES); a
     register that no rule names has no class, and the library stops when a design writes it;
  3. the core registers the library names;
  4. the numbered registers (BDs, locks): where register N is (RegArray);
  5. the shim DMA channels (control register, task queue, BDs, token actor) and the fields
     of a DMA control register;
  6. per kind: the registers of the reset step (LISTS), the data and program memory.

--check compares the header on disk with a fresh run and exits 1 if they differ.
"""
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import device_npu9 as dev  # noqa: E402

KB = os.environ.get("AIE4_KB_REGISTERS") or os.path.join(
    os.environ.get("MLIR_AIE_DIR", ""), "..", "aie4-knowledge-base/toc_index/output/registers/registers.tsv"
)
OUT = os.path.join(HERE, "..", "include", "launch", "hw", "hw_gen.hpp")
NAME = "hw_gen.hpp"

KINDS = ["shim", "mem", "core"]  # the order of enum class Kind
TILE = {"shim": "shim_tile", "mem": "mem_tile", "core": "tile"}  # the tile names of the database
KIND = {v: k for k, v in TILE.items()}

# The routing registers of a stream switch: every Stream_Switch_* register but the parity ones
# (Parity_Injection, Parity_Status, 32b_Parity_*, Nb_Parity_*: privileged or write-to-clear) and
# Event_Port_Selection (events, not routes). All of them are rw with reset value 0.
SW = r"^Stream_Switch_(?!.*Parity)(?!Event)"

# (tile of the database, class, regex of the register name)
RULES = [
    ("tile", "bd", r"^DMA_BD\d+_\d+$"),
    ("tile", "lock", r"^Lock\d+_value$"),
    ("tile", "start_queue", r"^DMA_(S2MM|MM2S)_\d+_Start_Queue$"),
    ("tile", "dma_ctrl", r"^DMA_(S2MM|MM2S)_\d+_Ctrl$"),
    ("tile", "sw", SW),
    ("tile", "core_ctrl", r"^Core_Control$"),
    ("tile", "core_pc", r"^Core_PC$"),
    ("tile", "core_pbus", r"^Core_Processor_Bus$"),
    ("mem_tile", "bd", r"^DMA_(S2MM|MM2S)_\d+_BD\d+_\d+$"),
    ("mem_tile", "lock", r"^Lock\d+_value$"),
    ("mem_tile", "start_queue", r"^DMA_(S2MM|MM2S)_\d+_Start_Queue$"),
    ("mem_tile", "dma_ctrl", r"^DMA_(S2MM|MM2S)_\d+_Ctrl$"),
    ("mem_tile", "sw", SW),
    ("shim_tile", "bd", r"^(DMA_BD\d+_\d+|DMA_Control_MM2S_\d+_BD\d+_\d+|DMA_Trace_S2MM_BD\d+_\d+)$"),
    ("shim_tile", "lock", r"^Lock\d+_value$"),
    ("shim_tile", "start_queue", r"_Task_Queue$"),
    ("shim_tile", "dma_ctrl", r"^DMA_(S2MM|MM2S|Control_MM2S|Trace_S2MM)(_\d+)?_Ctrl$"),
    ("shim_tile", "sw", SW),
]
# The classes, in the order of enum class Cls, with the name the library prints.
CLS = [
    ("bd", "bd"),
    ("lock", "lock"),
    ("start_queue", "start_queue"),
    ("dma_ctrl", "dma_ctrl"),
    ("sw", "switch"),
    ("core_ctrl", "core_ctrl"),
    ("core_pc", "core_pc"),
    ("core_pbus", "core_processor_bus"),
    ("dm", "dm"),
    ("pm", "pm"),
]
# Classes whose every register of a tile kind is listed (kSw_<kind>, kDmaCtrl_<kind>).
LISTS = [("sw", "Sw"), ("dma_ctrl", "DmaCtrl")]
# The memories of the array: (kind, class, name in the database). The size is in the description.
MEMS = [("core", "dm", "DataMemory"), ("core", "pm", "Program_Memory"), ("mem", "dm", "DataMemory")]
MERGE_GAP = 0x40  # registers of one class closer than this make one range

# Registers the library names: (kind, module, register name, C++ name). The
# module tells apart registers of one name in a tile (Spare_Reg is in two).
NAMED = [
    ("core", "aie4_core_module", "Core_Control", "kCoreControl"),
    ("core", "aie4_core_internal_module", "Core_PC", "kCorePc"),
    ("core", "aie4_core_module", "Core_Processor_Bus", "kCoreProcessorBus"),
]
# Fields of the core registers that the library writes: (register, field, C++ name).
CORE_FIELDS = [
    ("Core_Control", "Enable", "kCoreControlEnable"),
    ("Core_Control", "Reset", "kCoreControlReset"),
]

# The shim DMA channels, in the order of enum class DmaDir.
DIRS = ["mm2s", "s2mm", "control_mm2s", "trace_s2mm"]
DIR_OF = {"MM2S": "mm2s", "S2MM": "s2mm", "Control_MM2S": "control_mm2s", "Trace_S2MM": "trace_s2mm"}
SHIM_CHAN = re.compile(r"^DMA_(MM2S|S2MM|Control_MM2S|Trace_S2MM)(?:_(\d+))?_(Ctrl|Task_Queue)$")
# The control register and the queue of a DMA channel, in each kind.
CHAN = {
    "shim": SHIM_CHAN,
    "mem": re.compile(r"^DMA_(MM2S|S2MM)_(\d+)_(Ctrl|Start_Queue)$"),
    "core": re.compile(r"^DMA_(MM2S|S2MM)_(\d+)_(Ctrl|Start_Queue)$"),
}

# The numbered registers: (C++ name, kind, regex of the register of id N; group 1 is N).
ARRAYS = [
    ("kShimDataBds", "shim", r"^DMA_BD(\d+)_0$"),
    ("kShimCtrl0Bds", "shim", r"^DMA_Control_MM2S_0_BD(\d+)_0$"),
    ("kShimCtrl1Bds", "shim", r"^DMA_Control_MM2S_1_BD(\d+)_0$"),
    ("kShimTraceBds", "shim", r"^DMA_Trace_S2MM_BD(\d+)_0$"),
    ("kShimLocks", "shim", r"^Lock(\d+)_value$"),
    ("kMemLocks", "mem", r"^Lock(\d+)_value$"),
    ("kCoreLocks", "core", r"^Lock(\d+)_value$"),
]
LOCKS = {"shim": "kShimLocks", "mem": "kMemLocks", "core": "kCoreLocks"}
# The lock request registers of each kind, one per block of locks (in the order of the blocks of
# LOCKS). A read of one of them asks for one lock change; the address bits name the lock, the kind
# (acquire or release) and the change. The bits come from the description of the register.
LOCK_REQUESTS = [
    ("kShimLockRequests", "shim", ["Lock_Request_A", "Lock_Request_B"]),
    ("kMemLockRequests", "mem", ["Lock_Request_A", "Lock_Request_B"]),
    ("kCoreLockRequests", "core", ["Lock_Request"]),
]
LOCK_REQUEST_OF = {kind: cpp for cpp, kind, _ in LOCK_REQUESTS}
LOCK_REQ_ID = re.compile(r"Lock_Id \[(\d+):(\d+)\]")
LOCK_REQ_ACQ = re.compile(r"Acq/nRel \(Acq=1, Rel=0\) \((\d+)\)")
LOCK_REQ_VALUE = re.compile(r"Change_Value \[(\d+):(\d+)\]")
# The BDs of each shim DMA channel (by direction; %d is the channel). The data channels share theirs.
SHIM_BDS = {"mm2s": "kShimDataBds", "s2mm": "kShimDataBds", "control_mm2s": "kShimCtrl%dBds",
            "trace_s2mm": "kShimTraceBds"}
# The name the library prints for a direction, in the order of DIRS.
DIR_NAME = ["MM2S", "S2MM", "ControlMM2S", "TraceS2MM"]

# The fields of a DMA control register that the library writes: (field, C++ name, kinds that have it).
DMA_FIELDS = [
    ("Reset", "kDmaCtrlReset", ["mem", "core"]),
    ("Controller_ID", "kDmaCtrlControllerId", ["shim", "mem", "core"]),
]


def fail(msg):
    raise SystemExit("gen_hw.py: " + msg)


def load():
    return [r for r in csv.DictReader(open(KB), delimiter="\t") if r["variant"] == "driver"]


def mask_of(bits):
    hi, _, lo = bits.partition(":")
    hi = int(hi)
    lo = int(lo) if lo else hi
    return ((1 << (hi - lo + 1)) - 1) << lo


def size_of(desc):
    m = re.search(r"(\d+)\s*(kbyte|KiB|MiB)", desc)
    if not m:
        fail("no size in the description %r" % desc)
    return int(m.group(1)) * (1024 * 1024 if m.group(2) == "MiB" else 1024)


def arrays_of(ids_addrs, what):
    """Split (id, address) into runs of contiguous ids at a constant stride."""
    ids_addrs = sorted(ids_addrs)
    if not ids_addrs:
        fail("no register for %s" % what)
    for k, (i, _) in enumerate(ids_addrs):
        if i != k:
            fail("%s: the ids have a gap at %d" % (what, k))
    runs = []  # [first, count, base, stride]
    for i, a in ids_addrs:
        if runs:
            b = runs[-1]
            if b[1] == 1 and a > b[2]:
                b[3] = a - b[2]
                b[1] += 1
                continue
            if b[1] > 1 and a == b[2] + b[1] * b[3]:
                b[1] += 1
                continue
        runs.append([i, 1, a, 0])
    return runs


def window_bytes(kind):
    return (dev.ARRAY["mem_address_rows"] if kind == "mem" else 1) << dev.ADDRESS["row_shift"]


def check_device():
    a, n = dev.ADDRESS, dev.ARRAY
    if a["col_shift"] + a["col_bits"] > 32 or a["row_shift"] + a["row_bits"] > a["col_shift"]:
        fail("the address fields do not fit in 32 bits or overlap")
    if min(n.values()) < 1 or n["cols"] > 1 << a["col_bits"]:
        fail("ARRAY: every count must be at least 1 and the columns must fit the column field")
    # the last address row: the shim, the mem windows, then one per core tile
    if n["mem_rows"] * n["mem_address_rows"] + n["core_rows"] >= 1 << a["row_bits"]:
        fail("ARRAY does not fit the address row field")


def build():
    check_device()
    rows = load()
    regs = {}  # (kind, name) -> offset
    descs = {}  # (kind, name) -> description of the register
    fields = {}  # (kind, register, field) -> bits
    mems = {}  # (kind, name) -> (offset, description)
    by_module = {}  # (kind, module, name) -> offset
    for r in rows:
        if r["tile"] not in KIND:
            continue
        kind = KIND[r["tile"]]
        if r["kind"] == "register":
            regs[(kind, r["#name"])] = int(r["address"], 16)
            by_module[(kind, r["module"], r["#name"])] = int(r["address"], 16)
            descs[(kind, r["#name"])] = r["description"]
        elif r["kind"] == "field":
            fields[(kind, r["parent"], r["#name"])] = r["bits"]
        elif r["kind"] == "memory":
            mems[(kind, r["#name"])] = (int(r["address"], 16), r["description"])

    # --- 2. register classes and their ranges
    ranges = []  # (kind, lo, hi, cls)
    lists = {}  # (kind, cls) -> offsets
    for kind in KINDS:
        items = []
        for ttile, cls, pat in RULES:
            if ttile != TILE[kind]:
                continue
            rx = re.compile(pat)
            found = [a for (k, n), a in regs.items() if k == kind and rx.search(n)]
            if not found:
                fail("no register for rule %s %s" % (ttile, pat))
            items += [(a, cls) for a in found]
            lists.setdefault((kind, cls), []).extend(found)
        items.sort()
        for (a1, c1), (a2, c2) in zip(items, items[1:]):
            if a1 == a2 and c1 != c2:
                fail("register %#x has two classes: %s %s" % (a1, c1, c2))
        lo, hi, cur = items[0][0], items[0][0], items[0][1]
        for a, cls in items[1:]:
            if cls == cur and a - hi <= MERGE_GAP:
                hi = a
            else:
                ranges.append((kind, lo, hi + 3, cur))
                lo = hi = a
                cur = cls
        ranges.append((kind, lo, hi + 3, cur))
    memory = {}  # (kind, cls) -> (base, bytes)
    for kind, cls, name in MEMS:
        base, desc = mems[(kind, name)]
        memory[(kind, cls)] = (base, size_of(desc))
        ranges.append((kind, base, base + size_of(desc) - 1, cls))
    ranges.sort(key=lambda r: (KINDS.index(r[0]), r[1]))
    for a, b in zip(ranges, ranges[1:]):
        if a[0] == b[0] and a[2] >= b[1]:
            fail("overlap: %s %s" % (a, b))
    for kind, lo, hi, cls in ranges:
        if hi >= window_bytes(kind):
            fail("%s %s range %#x..%#x is outside the window of the tile" % (kind, cls, lo, hi))

    # --- 4. DMA channels: ctrl -> queue, the fields, the shim channels
    to_queue = set()
    shim_chans = {}  # (dir, n) -> {"Ctrl": off, "Task_Queue": off}
    for kind in KINDS:
        chans = {}
        for (k, n), a in regs.items():
            m = CHAN[kind].match(n) if k == kind else None
            if m:
                chans.setdefault((DIR_OF[m.group(1)], int(m.group(2) or 0)), {})[m.group(3)] = a
        if not chans:
            fail("no DMA channel in %s" % kind)
        for ch, r in sorted(chans.items()):
            if len(r) != 2:
                fail("%s channel %s has no control register or no queue: %s" % (kind, ch, r))
            ctrl = r["Ctrl"]
            queue = r.get("Task_Queue", r.get("Start_Queue"))
            to_queue.add(queue - ctrl)
        if kind == "shim":
            shim_chans = chans
    if len(to_queue) != 1:
        fail("the queue of a DMA channel is not at one distance from its control register: %s" % to_queue)
    to_queue = to_queue.pop()
    dma_masks = {}
    for field, cpp, kinds in DMA_FIELDS:
        masks = set()
        for kind in kinds:
            ctrl_re = CHAN[kind]
            for (k, reg, f), bits in fields.items():
                if k == kind and f == field and ctrl_re.match(reg) and reg.endswith("_Ctrl"):
                    masks.add(mask_of(bits))
            if not any(k == kind and f == field for (k, _, f) in fields):
                fail("%s has no DMA control field %s" % (kind, field))
        if len(masks) != 1:
            fail("the field %s is not at the same bits in every DMA control register: %s" % (field, masks))
        dma_masks[cpp] = masks.pop()
    actors = {(d, n): a for d, n, a in dev.SHIM_ACTORS}
    for ch in actors:
        if ch not in shim_chans:
            fail("device_npu9.SHIM_ACTORS: the shim has no channel %s" % (ch,))

    # --- numbered registers, and the BDs of each shim channel
    arrays = {}
    for cpp, kind, pat in ARRAYS:
        rx = re.compile(pat)
        found = [(int(rx.match(n).group(1)), a) for (k, n), a in regs.items() if k == kind and rx.match(n)]
        arrays[cpp] = arrays_of(found, cpp)
    chan_bds = {}
    for d, n in shim_chans:
        name = SHIM_BDS[d] % n if "%d" in SHIM_BDS[d] else SHIM_BDS[d]
        if name not in arrays:
            fail("shim channel %s %d: no BD list %s" % (d, n, name))
        chan_bds[(d, n)] = name

    # --- lock requests: one RegArray per block of locks; the lock id is at the stride
    lock_reqs = {}
    req_bits = set()  # (acquire bit, value shift, value bits), the same in every kind
    for cpp, kind, names in LOCK_REQUESTS:
        blocks = arrays[LOCKS[kind]]
        if len(blocks) != len(names):
            fail("%s: %d lock blocks, %d lock request registers" % (kind, len(blocks), len(names)))
        lock_reqs[cpp] = []
        for (first, count, _, _), name in zip(blocks, names):
            if (kind, name) not in regs:
                fail("%s has no register %s" % (kind, name))
            d = descs[(kind, name)]
            mi, ma, mv = LOCK_REQ_ID.search(d), LOCK_REQ_ACQ.search(d), LOCK_REQ_VALUE.search(d)
            if not (mi and ma and mv):
                fail("%s %s: the description has no Lock_Id, Acq/nRel or Change_Value bits: %r" % (kind, name, d))
            id_hi, id_lo = int(mi.group(1)), int(mi.group(2))
            if count > 1 << (id_hi - id_lo + 1):
                fail("%s %s: Lock_Id [%d:%d] cannot name %d locks" % (kind, name, id_hi, id_lo, count))
            v_hi, v_lo = int(mv.group(1)), int(mv.group(2))
            req_bits.add((int(ma.group(1)), v_lo, v_hi - v_lo + 1))
            lock_reqs[cpp].append((first, count, regs[(kind, name)], 1 << id_lo))
    if len(req_bits) != 1:
        fail("the lock request bits differ between the kinds: %s" % req_bits)
    req_acq, req_shift, req_bits = req_bits.pop()

    # --- write
    lines = []
    w = lines.append
    a = dev.ADDRESS
    w("// GENERATED by tools/gen_hw.py from the AIE4 register database (registers.tsv, variant `driver`)")
    w("// and tools/device_npu9.py (the facts the database does not have, with their sources).")
    w("// Do not edit. `python3 tools/gen_hw.py --check` compares this file with a fresh run.")
    w("#pragma once")
    w("#include <cstdint>")
    w("#include <span>")
    w("namespace launch::hw {")
    w("")
    w("// --- 1. The tile kinds and the array (device_npu9.py) ---")
    w("enum class Kind : uint8_t { %s };" % ", ".join(KINDS))
    w("inline constexpr const char *kKindName[] = {%s};" % ", ".join('"%s"' % k for k in KINDS))
    w("// The fields of an array address: column [%d:%d], address row [%d:%d]; an address row is 0x%x bytes." % (
        a["col_shift"] + a["col_bits"] - 1, a["col_shift"], a["row_shift"] + a["row_bits"] - 1, a["row_shift"],
        1 << a["row_shift"]))
    w("inline constexpr unsigned kColShift = %d;" % a["col_shift"])
    w("inline constexpr unsigned kColBits = %d;" % a["col_bits"])
    w("inline constexpr unsigned kAddressRowShift = %d;" % a["row_shift"])
    w("inline constexpr unsigned kAddressRowBits = %d;" % a["row_bits"])
    w("/// The tiles that exist. A column is, by logical row: the shim tile (row 0), kMemRows mem tiles,")
    w("/// then kCoreRows core tiles. A mem tile owns kMemAddressRows address rows, any other tile one.")
    w("inline constexpr int kCols = %d;" % dev.ARRAY["cols"])
    w("inline constexpr int kMemRows = %d;" % dev.ARRAY["mem_rows"])
    w("inline constexpr int kCoreRows = %d;" % dev.ARRAY["core_rows"])
    w("inline constexpr int kMemAddressRows = %d;" % dev.ARRAY["mem_address_rows"])
    w("")
    w("// --- 2. Register classes ---")
    w("// dma_ctrl: DMA_<dir>_<n>_Ctrl of one DMA channel.")
    w("// start_queue: DMA_<dir>_<n>_Start_Queue (Task_Queue in the shim) of the same channel.")
    w("enum class Cls : uint8_t { %s };" % ", ".join(c for c, _ in CLS))
    w("inline constexpr const char *kClsName[] = {%s};" % ", ".join('"%s"' % n for _, n in CLS))
    w("struct Range { Kind kind; uint32_t lo, hi; Cls cls; };  // offsets in the tile; hi is the last byte")
    w("inline constexpr Range kRanges[] = {")
    for kind, lo, hi, cls in ranges:
        w("    {Kind::%s, 0x%06x, 0x%06x, Cls::%s}," % (kind, lo, hi, cls))
    w("};")
    w("")
    w("// --- 3. Core registers (offsets in the core tile) ---")
    for kind, module, name, cpp in NAMED:
        if (kind, module, name) not in by_module:
            fail("no register %s in %s %s" % (name, kind, module))
        w("inline constexpr uint32_t %s = 0x%06x;  // %s" % (cpp, by_module[(kind, module, name)], name))
    for reg, field, cpp in CORE_FIELDS:
        if ("core", reg, field) not in fields:
            fail("core %s has no field %s" % (reg, field))
        w("inline constexpr uint32_t %s = 0x%x;  // %s.%s" % (cpp, mask_of(fields[("core", reg, field)]), reg, field))
    w("")
    w("// --- 4. Numbered registers (BDs, locks) ---")
    w("/// Registers numbered first..first+count-1: register `first + i` is at offset base + i * stride.")
    w("/// A list of them numbers 0..N-1 (some are in two address blocks of the tile).")
    w("struct RegArray { uint32_t first, count, base, stride; };")
    for cpp, kind, pat in ARRAYS:
        w("inline constexpr RegArray %s[] = {%s};  // %s %s" % (
            cpp, ", ".join("{%d, %d, 0x%06x, 0x%x}" % tuple(b) for b in arrays[cpp]), kind, pat))
    w("/// Lock requests: a READ of the address of lock N asks for one change of lock N (ro registers;")
    w("/// the read returns bit 0 = 1 if the request succeeded). Add to the address of the lock:")
    w("/// kLockRequestAcquire for an acquire (else a release) and the signed change, two's complement,")
    w("/// in kLockRequestValueBits bits at kLockRequestValueShift.")
    for cpp, kind, names in LOCK_REQUESTS:
        w("inline constexpr RegArray %s[] = {%s};  // %s %s" % (
            cpp, ", ".join("{%d, %d, 0x%06x, 0x%x}" % b for b in lock_reqs[cpp]), kind, " ".join(names)))
    w("inline constexpr uint32_t kLockRequestAcquire = 1u << %d;  // Acq/nRel" % req_acq)
    w("inline constexpr unsigned kLockRequestValueShift = %d;  // Change_Value" % req_shift)
    w("inline constexpr unsigned kLockRequestValueBits = %d;" % req_bits)
    w("")
    w("// --- 5. DMA channels ---")
    w("/// The direction of a shim DMA channel (the word of `aie.shim_dma_allocation`).")
    w("enum class DmaDir { %s };" % ", ".join(DIRS))
    w("inline constexpr const char *kDmaDirName[] = {%s};" % ", ".join('"%s"' % n for n in DIR_NAME))
    w("// Fields of DMA_<dir>_<n>_Ctrl, the same bits in every channel of every kind that has them.")
    for field, cpp, kinds in DMA_FIELDS:
        w("inline constexpr uint32_t %s = 0x%x;  // %s (%s)" % (cpp, dma_masks[cpp], field, ", ".join(kinds)))
    w("/// In every DMA channel of every kind, the queue is this many bytes after the control register.")
    w("inline constexpr uint32_t kDmaCtrlToQueue = %d;" % to_queue)
    w("/// A shim DMA channel: offsets of its control register and task queue, its BDs, and the")
    w("/// actor of its task-complete token (-1: none).")
    w("struct ShimChan { DmaDir dir; uint8_t n; uint32_t ctrl, queue; std::span<const RegArray> bds; int8_t actor; };")
    w("inline constexpr ShimChan kShimChans[] = {")
    for ch in sorted(shim_chans, key=lambda c: (DIRS.index(c[0]), c[1])):
        r = shim_chans[ch]
        w("    {DmaDir::%s, %d, 0x%06x, 0x%06x, %s, %d}," % (
            ch[0], ch[1], r["Ctrl"], r["Task_Queue"], chan_bds[ch], actors.get(ch, -1)))
    w("};")
    w("")
    w("// --- 6. Per kind ---")
    w("// Every register of a class in one tile kind: offsets in the tile, sorted.")
    w("// kSw_<kind>: the routing registers of the stream switch (the sw rule).")
    w("// kDmaCtrl_<kind>: the control register of each DMA channel.")
    for cls, cpp in LISTS:
        for kind in KINDS:
            offs = sorted(set(lists[(kind, cls)]))
            w("inline constexpr uint32_t k%s_%s[] = {  // %d" % (cpp, kind, len(offs)))
            for i in range(0, len(offs), 8):
                w("    " + " ".join("0x%06x," % x for x in offs[i:i + 8]))
            w("};")
    w("/// A memory of the tile: offset in the tile and size (bytes = 0: the kind has none).")
    w("struct Memory { uint32_t base, bytes; };")
    w("struct KindInfo {")
    w("  std::span<const uint32_t> sw;       ///< kSw_<kind>")
    w("  std::span<const uint32_t> dma_ctrl; ///< kDmaCtrl_<kind>")
    w("  std::span<const RegArray> locks;    ///< k<Kind>Locks")
    w("  std::span<const RegArray> lock_requests; ///< k<Kind>LockRequests")
    w("  Memory dm, pm;")
    w("};")
    w("inline constexpr KindInfo kKindInfo[] = {")
    for kind in KINDS:
        dm = memory.get((kind, "dm"), (0, 0))
        pm = memory.get((kind, "pm"), (0, 0))
        w("    {kSw_%s, kDmaCtrl_%s, %s, %s, {0x%06x, 0x%x}, {0x%06x, 0x%x}}," % (
            kind, kind, LOCKS[kind], LOCK_REQUEST_OF[kind], dm[0], dm[1], pm[0], pm[1]))
    w("};")
    w("constexpr const KindInfo &info(Kind k) { return kKindInfo[(int)k]; }")
    w("")
    w("}  // namespace launch::hw")
    return "\n".join(lines) + "\n"


def main():
    text = build()
    if "--check" in sys.argv:
        old = open(OUT).read() if os.path.exists(OUT) else ""
        if old != text:
            print(NAME, "is out of date")
            return 1
        print(NAME, "is up to date")
        return 0
    with open(OUT, "w") as f:
        f.write(text)
    print("wrote", os.path.normpath(OUT), text.count("\n"), "lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
