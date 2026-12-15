//===- formats/package.hpp - load the package of one app ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// The build of a design (aiecc, Peano) leaves files. tools/make_package.py turns
// them into a package folder with one sub-folder for each app:
//
//   init.cdo                 formats/cdo.hpp       the register writes of the setup
//   core_<c>_<r>_b0.img      formats/image.hpp     PM and DM of a core, PM base 0
//   core_<c>_<r>_b1.img      formats/image.hpp     the same, PM base 0x4000
//   manifest.txt             formats/manifest.hpp  names, sizes, controller ids
//
// This is the one header of formats/ that touches the file system. The other
// three are pure parsers: bytes or text in, a structure out, no file access,
// no register classes. This header reads the files, hands each to its parser
// and puts the results together as a `Package` (`load_package`, which reads,
// and `assemble_package`, which reads nothing).
//
// A `Package` is by tile: each core, mem and shim tile of the app has its
// state (`CoreState`, `MemState`, `ShimState`), with its init writes
// (`TileInit`) and its facts of the manifest (program, named buffers and
// locks). The packet routes of the design are one list (`Package::routes`),
// found by one of their ends (`route_from`, `route_to`).
//
// The writes of init.cdo are sorted by tile and by register class (with
// hw/regs.hpp), one time, when the package is loaded. The kernel cannot replay
// the CDO in its order. The aiecc order (vadd) is: core_processor_bus,
// core_ctrl and locks, core BDs and start queues, mem BDs and start queues,
// then the switches. The kernel needs:
//   - the switches (reset step) before the BDs and locks (load step): the
//     control packets of the packets transport go through the routes of the app;
//   - the start queues (start step) after the switches, BDs and locks: a DMA
//     channel that starts earlier can send data on the routes of the previous app;
//   - no core_ctrl, core_pc or core_processor_bus writes: the reset and start
//     steps write their own (the Core_Processor_Bus write of the CDO must be 1,
//     the value that the reset step writes; checked here);
//   - the switch value by address (the reset step writes it or 0).
// A write that has no class, or a class or form that the launch does not
// expect, stops the load with an error that names the app.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/formats/cdo.hpp"
#include "launch/formats/image.hpp"
#include "launch/formats/manifest.hpp"
#include "launch/hw/tile.hpp"

#include <array>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <stdexcept>
#include <format>
#include <string>
#include <utility>
#include <vector>

namespace launch {

inline std::vector<uint8_t> read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot open " + path);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

/// The writes of init.cdo to one tile, by register class. Each write keeps its
/// CDO order inside its class.
struct TileInit {
  std::vector<CdoWrite> bd;          ///< block writes
  std::vector<CdoWrite> lock;        ///< one word each
  std::vector<CdoWrite> start_queue; ///< one word each
  std::map<uint32_t, uint32_t> sw;   ///< stream-switch register: address -> value
};

/// A core tile of the app. A tile with a `core` line has a program (`program`,
/// the images of both PM banks). A tile without one is here for its other
/// facts only, e.g. the switches of a route that goes through it.
struct CoreState {
  CoreTile tile;
  TileInit init{};
  bool program = false;
  std::array<std::vector<Image>, 2> bank{}; ///< empty without a program
  std::map<std::string, Buffer> buffers{};
  std::map<std::string, Lock> locks{};
};

/// A mem tile of the app.
struct MemState {
  MemTile tile;
  TileInit init{};
  std::map<std::string, Buffer> buffers{};
  std::map<std::string, Lock> locks{};
};

/// A shim tile of the app.
struct ShimState {
  ShimTile tile;
  TileInit init{};
};

/// The package of one app, read into memory, by tile. A tile is here if the
/// app has a fact of it. It holds values only: it can be copied and moved.
struct Package {
  std::string name;
  std::map<CoreTile, CoreState> cores;
  std::map<MemTile, MemState> mems;
  std::map<ShimTile, ShimState> shims;
  std::vector<Route> routes; ///< the packet routes of the design (`route` lines)

  /// The route that starts at `src`. Throws if there is none, or if two routes start there with other ids.
  const Route &route_from(const Port &src) const { return find_route(&Route::src, src, "from"); }
  /// The route that ends at `dst`. Throws if there is none, or if two routes end there with other ids.
  const Route &route_to(const Port &dst) const { return find_route(&Route::dst, dst, "to"); }

  /// The column of the Controller32 that gets the task-complete tokens of the
  /// shim of column `col` (route from its Control32:0). Throws if there is none or two.
  int token_column(int col) const {
    const Port src{ShimTile(col), Bundle::control32, 0};
    std::optional<int> found;
    for (const Route &r : routes)
      if (r.src == src && r.dst.bundle == Bundle::controller32) {
        if (found && *found != r.dst.tile.col())
          throw std::runtime_error(std::format("design {}: the {} has routes to two Controller32", name, src.describe()));
        found = r.dst.tile.col();
      }
    if (!found)
      throw std::runtime_error(std::format("design {}: no route from the {} to a Controller32", name, src.describe()));
    return *found;
  }

  /// The buffer `name` (a name is unique in the design) and its tile, or
  /// nothing if no tile of the app has it.
  std::optional<std::pair<Tile, Buffer>> buffer(const std::string &name) const { return named(&CoreState::buffers, &MemState::buffers, name); }

  /// The lock `name` (a name is unique in the design) and its tile, or
  /// nothing if no tile of the app has it.
  std::optional<std::pair<Tile, Lock>> lock(const std::string &name) const { return named(&CoreState::locks, &MemState::locks, name); }

private:
  template <class T>
  std::optional<std::pair<Tile, T>> named(std::map<std::string, T> CoreState::*core_map,
                                          std::map<std::string, T> MemState::*mem_map, const std::string &name) const {
    for (const auto &[tile, s] : cores)
      if (const auto it = (s.*core_map).find(name); it != (s.*core_map).end())
        return std::pair<Tile, T>{tile, it->second};
    for (const auto &[tile, s] : mems)
      if (const auto it = (s.*mem_map).find(name); it != (s.*mem_map).end())
        return std::pair<Tile, T>{tile, it->second};
    return std::nullopt;
  }

  const Route &find_route(Port Route::*end, const Port &at, const char *dir) const {
    const Route *found = nullptr;
    for (const Route &r : routes)
      if (r.*end == at) {
        if (found && found->id != r.id)
          throw std::runtime_error(std::format("design {}: two routes {} the {}, with ids {} and {}", name, dir,
                                               at.describe(), found->id, r.id));
        found = found ? found : &r;
      }
    if (!found)
      throw std::runtime_error(std::format("design {}: no route {} the {}", name, dir, at.describe()));
    return *found;
  }
};

/// Call `f` with the init writes of each tile of `p`: the cores, then the mem
/// tiles, then the shims, each in the order of (column, row). The aiecc CDO
/// has the same order (core writes before mem writes).
template <class F> void for_each_init(const Package &p, F &&f) {
  for (const auto &[tile, s] : p.cores)
    f(s.init);
  for (const auto &[tile, s] : p.mems)
    f(s.init);
  for (const auto &[tile, s] : p.shims)
    f(s.init);
}

/// Put the parts of a package together: the writes of init.cdo, the manifest
/// and the images of each core of a `core` line. Each fact goes on its tile.
/// Reads no file. `app` names the app in the errors.
inline Package assemble_package(const std::string &app, std::vector<CdoWrite> writes, const Manifest &m,
                                std::map<CoreTile, std::array<std::vector<Image>, 2>> images) {
  if (m.trace)
    throw std::runtime_error("design " + app + " has trace; build it without trace");
  Package p;
  p.name = app;
  const auto core_at = [&](const CoreTile &t) -> CoreState & {
    return p.cores.try_emplace(t, CoreState{.tile = t}).first->second;
  };
  const auto mem_at = [&](const MemTile &t) -> MemState & { return p.mems.try_emplace(t, MemState{.tile = t}).first->second; };
  const auto shim_at = [&](const ShimTile &t) -> ShimState & {
    return p.shims.try_emplace(t, ShimState{.tile = t}).first->second;
  };

  for (const CoreTile &t : m.cores) {
    CoreState &s = core_at(t);
    if (s.program)
      throw std::runtime_error(app + ": a second core line for the " + t.describe());
    const auto im = images.find(t);
    if (im == images.end())
      throw std::runtime_error(app + ": no images of the " + t.describe());
    s.program = true;
    s.bank = std::move(im->second);
  }
  if (p.cores.empty())
    throw std::runtime_error(app + ": no core line in the manifest");

  p.routes = m.routes;
  for (const Manifest::NamedBuffer &b : m.buffers) {
    if (const auto core = b.tile.as_core())
      core_at(*core).buffers.emplace(b.name, b.buffer);
    else
      mem_at(*b.tile.as_mem()).buffers.emplace(b.name, b.buffer);
  }
  for (const Manifest::NamedLock &l : m.locks) {
    if (const auto core = l.tile.as_core())
      core_at(*core).locks.emplace(l.name, l.lock);
    else
      mem_at(*l.tile.as_mem()).locks.emplace(l.name, l.lock);
  }

  // The writes of init.cdo, by tile and by register class.
  const auto init_at = [&](uint32_t addr) -> TileInit & {
    const Located at = locate(addr);
    std::optional<Tile> t;
    try {
      t = Tile(at.col, at.row);
    } catch (const std::invalid_argument &e) {
      throw std::runtime_error(std::format("{}: write at {:#x}: {}", app, addr, e.what()));
    }
    if (const auto core = t->as_core())
      return core_at(*core).init;
    if (const auto mem = t->as_mem())
      return mem_at(*mem).init;
    return shim_at(*t->as_shim()).init;
  };
  for (CdoWrite &w : writes) {
    const std::optional<Cls> c = locate(w.addr).cls;
    if (!c)
      throw std::runtime_error(std::format("{}: register {:#x} has no class", app, w.addr));
    switch (*c) {
    case Cls::bd:
      if (w.op != CdoWrite::block_write)
        throw std::runtime_error(std::format("{}: BD register written alone at {:#x}", app, w.addr));
      init_at(w.addr).bd.push_back(std::move(w));
      break;
    case Cls::lock:
      if (w.op != CdoWrite::write)
        throw std::runtime_error(std::format("{}: lock written with a block or mask at {:#x}", app, w.addr));
      init_at(w.addr).lock.push_back(std::move(w));
      break;
    case Cls::start_queue:
      init_at(w.addr).start_queue.push_back(std::move(w));
      break;
    case Cls::sw:
      if (w.op != CdoWrite::write)
        throw std::runtime_error(std::format("{}: switch written with a block or mask at {:#x}", app, w.addr));
      init_at(w.addr).sw[w.addr] = w.data[0];
      break;
    case Cls::core_pbus:
      if (w.op != CdoWrite::write || w.data[0] != 1)
        throw std::runtime_error(
            std::format("{}: Core_Processor_Bus at {:#x} is not one write of 1 (the reset step writes 1)", app, w.addr));
      break; // the reset step writes 1 for each core
    case Cls::core_ctrl:
    case Cls::core_pc:
      break; // the launch writes its own (reset and start steps)
    case Cls::dma_ctrl:
      if (w.op == CdoWrite::mask_write && w.data[0] == 0)
        break; // clear_dma already writes 0 to every array dma_ctrl register
      throw std::runtime_error(
          std::format("{}: non-zero dma_ctrl write at {:#x} not expected in an init CDO", app, w.addr));
    default:
      throw std::runtime_error(
          std::format("{}: write at {:#x} is of class {}, not expected in an init CDO", app, w.addr, cls_name(*c)));
    }
  }
  return p;
}

/// Read the package of the app `name` from `package_dir/name`.
inline Package load_package(const std::string &package_dir, const std::string &name) {
  const std::string dir = package_dir + "/" + name;
  const auto bytes = read_file(dir + "/manifest.txt");
  const Manifest m = parse_manifest(std::string(bytes.begin(), bytes.end()), name);
  std::map<CoreTile, std::array<std::vector<Image>, 2>> images;
  for (const CoreTile &tile : m.cores)
    for (int b = 0; b < 2; ++b) {
      const std::string f = std::format("core_{}_{}_b{}.img", tile.col(), tile.row(), b);
      images[tile][b] = parse_images(read_file(dir + "/" + f), name + "/" + f);
      // A chain loads the next app into the other bank while this one runs:
      // the code of bank b must stay in its half of the PM (16 KB).
      const uint32_t lo = b * kBank1PmBase, hi = lo + kBank1PmBase;
      for (const Image &im : images[tile][b])
        if (im.pm && (im.offset < lo || im.offset + 4 * im.words.size() > hi))
          throw std::runtime_error(std::format("{}/{}: PM {:#x}..{:#x} is not in bank {} ({:#x}..{:#x})", name, f,
                                               im.offset, im.offset + 4 * im.words.size(), b, lo, hi));
    }
  return assemble_package(name, parse_cdo(read_file(dir + "/init.cdo"), name + "/init.cdo"), m, std::move(images));
}

} // namespace launch
