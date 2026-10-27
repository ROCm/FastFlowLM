//===- formats/manifest.hpp - reader of manifest.txt --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// One of the three file formats of a package (see package.hpp). A pure
// parser: text in, structure out. It reads no file. tools/make_package.py
// writes the manifest from the MLIR of the design, so no C++ code reads MLIR.
// The only header that it needs is tile.hpp (the types of the tiles).
//
// One fact in each line. COL and ROW name a tile; ROW is the logical row
// (0 shim, 1 mem tile, 2 and up core tiles). A line with a tile that does not
// exist is a bad line.
//
//   design NAME
//   core COL ROW                    a core tile with a program
//   route ID COL ROW BUNDLE CHAN COL ROW BUNDLE CHAN
//                                   a packet route of the design: packets with
//                                   id ID (0 to 31) go from the first port (tile,
//                                   bundle, channel) to the second. One line for
//                                   each source and dest of an `aie.packet_flow(ID)`.
//                                   BUNDLE is the MLIR name (DMAControl, TileControl,
//                                   Control32, Controller32, DMATrace). The library
//                                   looks up the ids of its control packets, answers
//                                   and tokens here (Package::route_from/route_to),
//                                   so no packet id is in C++.
//   buffer NAME COL ROW ADDRESS BYTES
//   lock NAME COL ROW ID INIT
//   trace 0|1
//
// A buffer or a lock is on a mem or core tile; its name is unique in the design.
//
// The facts are those of the device. There is no fact of the Python runtime
// sequence, so a design without one has a manifest too. The shim channel of a
// transfer (`aie.shim_dma_allocation`) is a fact of the sequence: the C++
// sequence names it (`ShimChannel`, rt/rt.hpp).
//
// `Manifest` is the parse result, a list of lines. package.hpp puts each fact
// on its tile (`CoreState`, `MemState`, `ShimState`).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/hw/tile.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <utility>
#include <sstream>
#include <stdexcept>
#include <format>
#include <string>
#include <vector>

namespace launch {

/// The stream-switch bundles that the library uses (the MLIR `WireBundle` names in kBundleNames).
enum class Bundle { dma_control, tile_control, control32, controller32, dma_trace };

inline constexpr std::pair<Bundle, const char *> kBundleNames[] = {
    {Bundle::dma_control, "DMAControl"}, {Bundle::tile_control, "TileControl"}, {Bundle::control32, "Control32"},
    {Bundle::controller32, "Controller32"}, {Bundle::dma_trace, "DMATrace"}};

inline const char *bundle_name(Bundle b) {
  for (const auto &[bundle, name] : kBundleNames)
    if (bundle == b)
      return name;
  throw std::logic_error("bundle_name: unknown bundle");
}

/// One end of a packet route: a port of the stream switch of a tile.
struct Port {
  Tile tile;
  Bundle bundle;
  int chan;
  bool operator==(const Port &) const = default;
  std::string describe() const {
    return tile.describe() + " " + bundle_name(bundle) + ":" + std::to_string(chan);
  }
};

/// A packet route (a `route` line): packets with id `id` go from `src` to `dst`.
struct Route {
  Port src, dst;
  int id;
  bool operator==(const Route &) const = default;
};

/// A named buffer of a tile (`aie.buffer`): address in the data memory of the tile.
struct Buffer {
  uint32_t address = 0, bytes = 0;
};

/// A named lock of a tile (`aie.lock`).
struct Lock {
  int id = 0, init = 0;
};

/// The lines of a manifest, in the order of the file.
struct Manifest {
  struct NamedBuffer {
    std::string name;
    Tile tile;
    Buffer buffer;
  };
  struct NamedLock {
    std::string name;
    Tile tile;
    Lock lock;
  };

  std::vector<Route> routes;
  std::vector<CoreTile> cores;
  std::vector<NamedBuffer> buffers;
  std::vector<NamedLock> locks;
  bool trace = false;
};

inline Manifest parse_manifest(const std::string &text, const std::string &name) {
  Manifest m;
  bool has_design = false; // the line must be there; nothing reads the name
  std::istringstream in(text);
  std::string line;
  int no = 0;
  while (std::getline(in, line)) {
    ++no;
    if (line.empty())
      continue;
    std::istringstream ls(line);
    std::string key;
    ls >> key;
    const auto bad = [&](const std::string &why = "") {
      throw std::runtime_error(
          std::format("{}/manifest.txt:{}: bad line '{}'{}{}", name, no, line, why.empty() ? "" : ": ", why));
    };
    // The tile classes check the column and the row. Their message goes into the one of the line.
    const auto checked = [&](auto make) {
      try {
        return make();
      } catch (const std::invalid_argument &e) {
        bad(e.what());
        throw; // not reached
      }
    };
    if (key == "design") {
      std::string d;
      has_design |= bool(ls >> d);
    } else if (key == "core") {
      int c, r;
      if (!(ls >> c >> r))
        bad();
      m.cores.push_back(checked([&] { return CoreTile(c, r); }));
    } else if (key == "route") {
      const auto port = [&] {
        int c, r, chan;
        std::string b;
        if (!(ls >> c >> r >> b >> chan))
          bad();
        const Tile t = checked([&] { return Tile(c, r); });
        const auto *it = std::find_if(std::begin(kBundleNames), std::end(kBundleNames),
                                      [&](const auto &n) { return b == n.second; });
        if (it == std::end(kBundleNames))
          bad("bundle '" + b + "' is not one that the launch library knows");
        const bool shim_only = it->first != Bundle::tile_control && it->first != Bundle::control32;
        if (shim_only && t.kind() != Kind::shim)
          bad(b + " is a port of a shim tile, not of the " + t.describe());
        if (chan != 0 && chan != 1)
          bad("channel " + std::to_string(chan) + " does not exist (0 or 1)");
        return Port{t, it->first, chan};
      };
      int id;
      if (!(ls >> id))
        bad();
      if (id < 0 || id > kMaxPacketId)
        bad(std::format("packet id {} is not in 0 to {}", id, kMaxPacketId));
      const Port src = port();
      const Route r{src, port(), id};
      if (std::find(m.routes.begin(), m.routes.end(), r) != m.routes.end())
        bad("the same route twice");
      m.routes.push_back(r);
    } else if (key == "buffer" || key == "lock") {
      std::string n;
      int c, r;
      if (!(ls >> n >> c >> r))
        bad();
      const Tile t = checked([&] { return Tile(c, r); });
      if (t.kind() == Kind::shim)
        bad("a " + key + " of a shim tile is not in the package");
      if (key == "buffer") {
        uint32_t address, bytes;
        if (!(ls >> address >> bytes))
          bad();
        for (const Manifest::NamedBuffer &o : m.buffers)
          if (o.name == n)
            bad("a second buffer '" + n + "'");
        m.buffers.push_back({n, t, Buffer{address, bytes}});
      } else {
        int id, init;
        if (!(ls >> id >> init))
          bad();
        for (const Manifest::NamedLock &o : m.locks)
          if (o.name == n)
            bad("a second lock '" + n + "'");
        m.locks.push_back({n, t, Lock{id, init}});
      }
    } else if (key == "trace") {
      int t;
      if (!(ls >> t))
        bad();
      m.trace = t != 0;
    } else {
      bad();
    }
  }
  if (!has_design)
    throw std::runtime_error(name + "/manifest.txt: no design line");
  return m;
}

} // namespace launch
