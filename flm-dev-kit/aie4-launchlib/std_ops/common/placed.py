#
# common/placed.py -- the shared parts of the placed-style op designs.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The shared parts of the placed-style designs (<op>/iron/<op>_design.py).

Placed (raw) style, as aie4-launchlib/pm_runtime_load_singletile: explicit
buffers, locks, DMA BD chains and flows. aiecc gives the lock ids.

  Numbers     the numbers of a design. The model numbers come from a config
              file (TOML). The design adds its own numbers. Numbers writes
              all of them to <op>_params.hpp (read-only).
  Bd, Chain   the BDs of one DMA channel
  dma_chains  the body of @mem or @memtile_dma

The tiles, the mem tile layout, the array flows and the command line are
in each design: they are different for each op.

The config file
---------------
A config file has the model numbers of one op, for example:

    # Hidden size: bf16 in a row.
    D = 2048

The op folder has the default config (<op>/config.toml). An engine can give
its own config (make CONFIG=PATH). The design reads the config. The config
must have each key of the design's schema and no other key. The design
checks the values (assert).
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
    use_lock,
)


# ------------------------------------------------------------ the numbers
@dataclass(frozen=True)
class Number:
    """A number (or name) that the kernel or the host uses too."""

    name: str
    value: bool | int | float | str | tuple[int, ...]
    doc: str


class Numbers:
    """The numbers of a design, in namespace `namespace` of the header.

    numbers.add("D", 2048, "doc") records a number and returns it. After
    that, numbers.D is the value."""

    def __init__(self, namespace, source):
        self._namespace = namespace
        self._source = source  # the design file, for the header comment
        self._items: list[Number] = []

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

    def load_config(self, path, schema, renamed=None):
        """Read the config file at `path` (TOML) and add its numbers.

        schema: {key: (type, doc)}. The file must have each key and no other
        key. Each value must be of the type (a float key also takes an int).
        renamed: {old key: new key}. An old key in the file stops with the
        message "<old> is now <new>"."""
        with open(path, "rb") as f:
            config = tomllib.load(f)
        old = sorted(k for k in (renamed or {}) if k in config)
        if old:
            sys.exit(f"{path}: " + ", ".join(f"{k} is now {renamed[k]}" for k in old) + " (rename the key in the config)")
        missing = sorted(schema.keys() - config.keys())
        unknown = sorted(config.keys() - schema.keys())
        if missing or unknown:
            sys.exit(f"{path}: missing keys {missing}, unknown keys {unknown}")
        for key, (kind, doc) in schema.items():
            value = config[key]
            if kind is float and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            if type(value) is not kind:
                sys.exit(f"{path}: {key} = {value!r} is not {kind.__name__}")
            self.add(key, value, doc)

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
        os.replace(tmp, path)  # the directory must be writable, not the old file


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
    """The symbol of a buffer or lock of core (c, k). The host makes the same
    name from the prefix in the params header."""
    return f"{prefix}_{c}_{k}"


def vector(n, dtype):
    return np.ndarray[(n,), np.dtype[dtype]]


# ------------------------------------------------------------ DMA helpers
def acquire(lk, n=1):
    use_lock(lk, LockAction.AcquireGreaterEqual, value=n)


def release(lk, n=1):
    use_lock(lk, LockAction.Release, value=n)


@dataclass(frozen=True)
class Bd:
    """One BD: acquire `acq` by `acquire_count`, move `length` elements of
    `buf` from element `offset` (None: all of `buf`), then release `rel` by
    `release_count`. `sizes` and `strides` (elements, outer first) give an
    access pattern; None: linear. A BD has the two locks or no lock: `acq`
    and `rel` None."""

    buf: object
    acq: object
    rel: object
    release_count: int = 1
    offset: int = 0
    length: int | None = None
    acquire_count: int = 1
    sizes: tuple[int, ...] | None = None
    strides: tuple[int, ...] | None = None
    packet: tuple[int, int] | None = None  # (type, id): send as packets of that id (MM2S)
    # (size, stride, current): use k of the BD adds ((current + k) % size) * stride elements to its
    # address (AIE4 spec 3.5.1.1): one BD runs a ring of `size` slots of `buf`
    iteration: tuple[int, int, int] | None = None


@dataclass(frozen=True)
class Chain:
    """The BDs of one DMA channel. They run in order. After the last BD, the
    channel goes back to BD `loop_from`: 0 makes a ring of all BDs; 1 runs
    the first BD one time, then makes a ring of the others."""

    direction: DMAChannelDir
    channel: int
    bds: list[Bd] = field(default_factory=list)
    loop_from: int = 0


def dma_chains(block, chains):
    """Write all DMA channels of one tile (the body of @mem or @memtile_dma)."""
    at = 0  # the block of the dma_start of this chain
    for chain in chains:
        first, end = at + 1, at + 1 + len(chain.bds)  # BD blocks; `end`: start of the next chain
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
