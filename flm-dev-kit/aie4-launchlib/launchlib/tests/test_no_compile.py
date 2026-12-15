# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Test that wrong uses of tile.hpp and rt.hpp do not compile.

  * tile.hpp: an aspect of one kind (a PM address, a shim DMA channel, a lock) exists only on
    that kind, and a view does not convert to another kind.
  * rt.hpp: `Arg` has no default element size, and a copy needs `.mem`.
  * config.hpp: each kind of `Config` has only its own fields (a cold kernel has no `next`).

Each case is a small C++ file that is only parsed (-fsyntax-only). The cases that must compile
prove that the include path and the flags are right. A case that must not compile names a word
that the error message must contain, so it fails for the reason we want and not for a typo.

    python3 tests/test_no_compile.py            (CXX = g++ if not set)
"""
import os
import subprocess
import sys

INCLUDE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "include")
CXX = os.environ.get("CXX", "g++")

TILE = '#include "launch/hw/tile.hpp"\nusing namespace launch;\n'
RT = '#include "launch/rt/rt.hpp"\nusing namespace launch;\nconstexpr ShimChannel A_0{0, DmaDir::mm2s, 0};\n'
CONFIG = '#include "launch/config.hpp"\nusing namespace launch;\n'

# (name, prefix, body, word in the error message, or None when it must compile)
CASES = [
    # tile.hpp: must compile
    ("core aspects on a core tile", TILE, "uint32_t f(const CoreTile &t) { return t.core_pc() + t.pm_addr(4) + t.addr(4) + t.lock_addr(1); }", None),
    ("shim aspects on a shim tile", TILE, "uint32_t f(const ShimTile &t) { return t.chan(DmaDir::mm2s, 0).ctrl + t.bd_addr(DmaDir::mm2s, 0, 1); }", None),
    ("mem lock on a mem tile", TILE, "uint32_t f(const MemTile &t) { return t.lock_addr(40); }", None),
    ("Tile back to its view", TILE, "uint32_t f(const Tile &t) { return t.as_core()->core_pc(); }", None),
    ("register lookups in a constant expression", TILE,
     "static_assert(*locate(6u << hw::kAddressRowShift | 0x095540).cls == Cls::core_pc && locate(6u << 20).row == 2 && "
     "locate(0x095540).kind == Kind::shim && !locate(0x095540).cls, \"constexpr\");", None),
    # tile.hpp: an aspect of another kind
    ("PM of a mem tile", TILE, "uint32_t f(const MemTile &t) { return t.pm_addr(0); }", "pm_addr"),
    ("PM of a shim tile", TILE, "uint32_t f(const ShimTile &t) { return t.pm_addr(0); }", "pm_addr"),
    ("Core_PC of a Tile", TILE, "uint32_t f(const Tile &t) { return t.core_pc(); }", "core_pc"),
    ("shim channel of a core tile", TILE, "uint32_t f(const CoreTile &t) { return t.chan(DmaDir::mm2s, 0).ctrl; }", "chan"),
    ("shim BD of a mem tile", TILE, "uint32_t f(const MemTile &t) { return t.bd_addr(DmaDir::mm2s, 0, 0); }", "bd_addr"),
    ("shim BD of a Tile", TILE, "uint32_t f(const Tile &t) { return t.bd_addr(DmaDir::mm2s, 0, 0); }", "bd_addr"),
    ("lock of a shim tile", TILE, "uint32_t f(const ShimTile &t) { return t.lock_addr(0); }", "lock_addr"),
    ("lock of a Tile", TILE, "uint32_t f(const Tile &t) { return t.lock_addr(0); }", "lock_addr"),
    # tile.hpp: conversions that lose the kind
    ("a core tile as a mem tile", TILE, "MemTile f(const CoreTile &t) { return t; }", "MemTile"),
    ("a Tile as a core tile without as_core", TILE, "CoreTile f(const Tile &t) { return t; }", "CoreTile"),
    ("a Tile with a kind that is given by hand", TILE, "Tile f() { return Tile(Kind::core, 0, 2); }", "protected"),
    ("a shim tile with a row", TILE, "ShimTile f() { return ShimTile(0, 1); }", "ShimTile"),
    # rt.hpp: must compile
    ("Arg{0, sizeof(float)}", RT, "void f(Rt &rt) { rt.npu_dma_memcpy_nd({.metadata = A_0, .mem = Arg{0, sizeof(float)}}); }", None),
    # rt.hpp: no element size, no .mem
    ("Arg{0}", RT, "void f(Rt &rt) { rt.npu_dma_memcpy_nd({.metadata = A_0, .mem = Arg{0}}); }", "Arg"),
    ("Arg a", RT, "void f() { Arg a; (void)a; }", "Arg"),
    ("Arg a{}", RT, "void f() { Arg a{}; (void)a; }", "Arg"),
    ("no .mem", RT, "void f(Rt &rt) { rt.npu_dma_memcpy_nd({.metadata = A_0}); }", "mem"),
    # config.hpp: must compile
    ("a warm kernel with next", CONFIG,
     "Config f() { return Config{Config::Warm{\"a\", {\"b\", 0}, AppBank{\"a\", 1}}, \"w\", \"\"}; }", None),
    # config.hpp: a field of another kind
    ("next of a cold kernel", CONFIG, "void f(Config::Cold c) { (void)c.next; }", "next"),
    ("prev of a chain_start kernel", CONFIG, "void f(Config::ChainStart c) { (void)c.prev; }", "prev"),
    ("run of a reset kernel", CONFIG, "void f(Config::Reset c) { (void)c.run; }", "run"),
]


def main():
    bad = 0
    for name, prefix, body, word in CASES:
        run = subprocess.run([CXX, "-std=c++20", "-fsyntax-only", "-I", INCLUDE, "-x", "c++", "-"],
                             input=prefix + body + "\n", capture_output=True, text=True)
        err = "\n   ".join(run.stderr.splitlines()[:4])
        if word is None and run.returncode != 0:
            print("FAIL '%s': it must compile\n   %s" % (name, err))
        elif word is not None and run.returncode == 0:
            print("FAIL '%s': it compiles" % name)
        elif word is not None and word not in run.stderr:
            print("FAIL '%s': the message does not name '%s'\n   %s" % (name, word, err))
        else:
            continue
        bad += 1
    print("TEST_NO_COMPILE", "FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
