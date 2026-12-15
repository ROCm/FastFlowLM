#
# common/placed.py -- the shared parts of the placed-style op designs.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The shared parts of the placed-style designs (<op>/iron/<op>_design.py).

Placed (raw) style, as aie4-launchlib/pm_runtime_load_singletile: explicit
buffers, locks, DMA BD chains and flows. aiecc gives the lock ids.

  Numbers             model/design/io constants -> <program>_params.hpp
  Bd, Chain           the BDs of one DMA channel
  dma_chains          the body of @mem or @memtile_dma
  setup_array_routes  single-uC Control32 token routes + 3-col launch_routes
"""

import os
import sys
import tomllib
from dataclasses import dataclass, field

import numpy as np

from aie.dialects.aie import (
    DMAChannelDir,
    EndOp,
    LockAction,
    WireBundle,
    dma_bd,
    dma_start,
    flow,
    next_bd,
    packetflow,
    tile,
    use_lock,
)
from aie.ir import AttrBuilder

from formats import FORMAT_SPEC


# ------------------------------------------------------------ the numbers
@dataclass(frozen=True)
class Number:
    """A number (or name) that the kernel or the host uses too."""

    name: str
    value: bool | int | float | str | tuple[int, ...]
    doc: str


class Numbers:
    """The numbers of a design, in namespace `namespace` of the header."""

    RESERVED_TABLES = {"instance", "io", "params"}

    def __init__(self, namespace, source):
        ns_override = os.environ.get("STD_OPS_NS", "").strip()
        self._namespace = ns_override if ns_override else namespace
        self._default_namespace = namespace
        self._source = source
        self._items: list[Number] = []
        self.io: dict[str, str] = {}
        pkg = os.environ.get("STD_OPS_PKG", "").strip()
        if pkg:
            self.add("PKG_NAME", pkg, "Package instance name under the images/ root.")

    def add(self, name, value, doc):
        if any(n.name == name for n in self._items):
            raise ValueError(f"{name}: two times")
        self._items.append(Number(name, value, doc))
        return value

    def __getattr__(self, name):
        for n in self.__dict__.get("_items", []):
            if n.name == name:
                return n.value
        raise AttributeError(name)

    def load_config(self, path, schema, renamed=None, optional=None):
        """Read the config file at `path` (TOML) and add its numbers.

        Ignores optional `[instance]` and `[io]` metadata tables so one instance
        config file can specify op/design/io alongside model size parameters.
        `optional`: {key: (type, default_val, doc)} for backward-compatible keys."""
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        config = {k: v for k, v in raw.items() if not (k in self.RESERVED_TABLES and isinstance(v, dict))}
        if isinstance(raw.get("params"), dict):
            config.update(raw["params"])
        old = sorted(k for k in (renamed or {}) if k in config)
        if old:
            sys.exit(f"{path}: " + ", ".join(f"{k} is now {renamed[k]}" for k in old) + " (rename the key in the config)")
        opt = optional or {}
        allowed = set(schema.keys()) | set(opt.keys())
        missing = sorted(set(schema.keys()) - set(config.keys()))
        unknown = sorted(set(config.keys()) - allowed)
        if missing or unknown:
            sys.exit(f"{path}: missing keys {missing}, unknown keys {unknown}")
        for key, (kind, doc) in schema.items():
            value = config[key]
            if kind is float and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            if type(value) is not kind:
                sys.exit(f"{path}: {key} = {value!r} is not {kind.__name__}")
            self.add(key, value, doc)
        for key, (kind, default, doc) in opt.items():
            value = config.get(key, default)
            if kind is float and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            if type(value) is not kind:
                sys.exit(f"{path}: {key} = {value!r} is not {kind.__name__}")
            self.add(key, value, doc)

    def load_io(self, path, defaults: dict[str, str]):
        """Load port formats from `[io]` in `path` merged over `defaults`, and emit `FMT_<PORT>` constants."""
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        cfg_io = raw.get("io", {})
        if not isinstance(cfg_io, dict):
            sys.exit(f"{path}: [io] must be a table")
        unknown = sorted(set(cfg_io.keys()) - set(defaults.keys()))
        if unknown:
            sys.exit(f"{path}: unknown [io] ports {unknown}, allowed {sorted(defaults.keys())}")
        for port, def_fmt in defaults.items():
            fmt = cfg_io.get(port, def_fmt)
            if fmt not in FORMAT_SPEC:
                sys.exit(f"{path}: [io].{port} = {fmt!r} is not in common/formats.py")
            self.io[port] = fmt
            code, bvals, bbytes, _, _ = FORMAT_SPEC[fmt]
            p = port.upper()
            self.add(f"FMT_{p}", code, f"Format code of port {port} ({fmt}).")
            self.add(f"{p}_BLOCK_VALS", bvals, f"Values per block of port {port} ({fmt}).")
            self.add(f"{p}_BLOCK_BYTES", bbytes, f"Bytes per block of port {port} ({fmt}).")
        return self.io

    def header(self, path):
        """The text of the header: each number as a constant."""
        name = os.path.basename(path)
        lines = [
            f"// {name} -- GENERATED. READ-ONLY: DO NOT EDIT.",
            "//",
            f"// {self._source} --header makes this file from a config",
            "// file (make gen). To change a model number, change the config.",
            "// To change a design number, change the design.",
            "",
            "#pragma once",
            "",
            f"namespace {self._namespace} {{",
        ]
        for n in self._items:
            lines += ["", f"/// {n.doc}", _cxx_constant(n)]
        lines += ["", f"}} // namespace {self._namespace}", ""]
        return "\n".join(lines)

    def write_header(self, path):
        """Write the header to `path` as a read-only file (mode 0444)."""
        tmp = f"{path}.tmp"
        with open(tmp, "w") as f:
            f.write(self.header(path))
        os.chmod(tmp, 0o444)
        os.replace(tmp, path)


def _cxx_constant(n):
    if isinstance(n.value, bool):
        return f"inline constexpr bool {n.name} = {'true' if n.value else 'false'};"
    if isinstance(n.value, str):
        return f'inline constexpr char {n.name}[] = "{n.value}";'
    if isinstance(n.value, float):
        return f"inline constexpr float {n.name} = {n.value!r}f;"
    if isinstance(n.value, tuple):
        return f"inline constexpr int {n.name}[] = {{{', '.join(str(v) for v in n.value)}}};"
    return f"inline constexpr int {n.name} = {n.value};"


def core_name(prefix, c, k):
    return f"{prefix}_{c}_{k}"


def vector(n, dtype):
    return np.ndarray[(n,), np.dtype[dtype]]


# ------------------------------------------------------------ DMA & Route helpers
def acquire(lk, n=1):
    use_lock(lk, LockAction.AcquireGreaterEqual, value=n)


def release(lk, n=1):
    use_lock(lk, LockAction.Release, value=n)


@dataclass(frozen=True)
class Bd:
    buf: object
    acq: object
    rel: object
    release_count: int = 1
    offset: int = 0
    length: int | None = None
    acquire_count: int = 1
    sizes: tuple[int, ...] | None = None
    strides: tuple[int, ...] | None = None
    packet: tuple[int, int] | None = None
    iteration: tuple[int, int, int] | None = None


@dataclass(frozen=True)
class Chain:
    direction: DMAChannelDir
    channel: int
    bds: list[Bd] = field(default_factory=list)
    loop_from: int = 0


def dma_chains(block, chains):
    """Write all DMA channels of one tile (the body of @mem or @memtile_dma)."""
    at = 0
    for chain in chains:
        first, end = at + 1, at + 1 + len(chain.bds)
        if at == 0:
            dma_start(chain.direction, chain.channel, dest=block[first], chain=block[end])
        else:
            with block[at]:
                dma_start(chain.direction, chain.channel, dest=block[first], chain=block[end])
        for i, b in enumerate(chain.bds):
            with block[first + i]:
                if b.acq is not None:
                    acquire(b.acq, b.acquire_count)
                pattern = {}
                if b.length is not None:
                    pattern["transfer_len"] = b.length
                if b.sizes is not None:
                    pattern["sizes"] = list(b.sizes)
                    pattern["strides"] = list(b.strides)
                if b.packet is not None:
                    pattern["packet"] = b.packet
                if b.iteration is not None:
                    pattern["iteration"] = b.iteration
                dma_bd(b.buf, offset=b.offset, **pattern)
                if b.rel is not None:
                    release(b.rel, b.release_count)
                last = i + 1 == len(chain.bds)
                next_bd(block[first + (chain.loop_from if last else i + 1)])
        at = end
    with block[at]:
        EndOp()


def dma_flow(src, src_channel, dst, dst_channel):
    flow(src, WireBundle.DMA, src_channel, dst, WireBundle.DMA, dst_channel)


def setup_array_routes(shims, mems, cores, trace_size=0, route_cols=3, first_row=2, n_cores=4):
    """Set single-uC Control32 token routes to column 0 and add 3-column launch_routes.

    If `len(shims) < route_cols` and `not trace_size`, instantiates spare columns
    `len(shims) .. route_cols - 1` so `PacketsStrategy` can preload a 3-column
    next program's PM on this app's routes."""
    from launch_routes import launch_routes

    all_shims = list(shims)
    all_mems = list(mems)
    all_cores = list(cores)
    if not trace_size and len(all_shims) < route_cols:
        for c in range(len(all_shims), route_cols):
            all_shims.append(tile(c, 0))
            all_mems.append(tile(c, 1))
            all_cores.append([tile(c, first_row + k) for k in range(n_cores)])

    for c, sh in enumerate(all_shims):
        sh.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
    for c, sh in enumerate(all_shims):
        for channel in (0, 1):
            packetflow(c, sh, WireBundle.Control32, channel,
                       [{"dest": all_shims[0], "port": WireBundle.Controller32, "channel": 0}])
    if not trace_size:
        for c in range(len(all_shims)):
            launch_routes(all_shims[c], all_mems[c], all_cores[c], c)
