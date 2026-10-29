//===- config.hpp - the list of configurations: data and JSON -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// The input of `build()` (launch.hpp) is a `ConfigList`. It is one data
// structure with two ways in:
//
//   * C++: fill the structure with `reset()`, `cold()`, `chain_start()`, `warm()`,
//     `rerun()`, `cycle()`;
//   * JSON: `config_from_json(text)` makes the same structure.
//     `config_to_json()` writes it back.
//
// The JSON form (nlohmann/json, package `nlohmann-json3-dev`, header only):
//
//   { "package_dir": "build/pkg",
//     "transport": "packets",
//     "configs": [
//       { "kind": "reset" },
//       { "kind": "cold",        "app": "vadd" },
//       { "kind": "chain_start", "run": {"app": "vadd", "bank": 0},
//                                "next": {"app": "vmul", "bank": 1} },
//       { "kind": "warm",        "prev": "vadd", "run": {...}, "next": {...}, "name": "x" },
//       { "kind": "rerun",       "app": "vmul" } ] }
//
// `package_dir` and `transport` ("packets", the default, or "ucdma") are
// optional. An entry may have a `name`; it replaces the default name. An
// entry (not reset) may have a `sequence`: the key of its runtime sequence in
// the SequenceMap (default: the app name), e.g. "vadd_big" for a second
// sequence of vadd.
//
// One entry is one kernel of the ELF. The parts of each kind are its recipe
// (kernel/pipeline.hpp, `recipe`):
//
//   kind           reset scope        PM of `run`               PM of `next`  default name
//   reset          whole array        -                         -             reset
//   cold           whole array        loaded (bank 0)           not written   cold_<app>
//   chain_start    whole array        loaded                    written       cold_<run>_b<bank>_prep_<next>
//   warm           used by prev, run  not loaded (in its bank)  written       <prev>_then_<run>_b<bank>_prep_<next>
//   warm, no next  used by prev, run  not loaded (in its bank)  -             <prev>_then_<run>_b<bank>
//   rerun          no reset           not loaded, no state      not written   rerun_<app>
//
// Bank 0 is PM base 0x0000. Bank 1 is 0x4000. `run.bank` and `next.bank` differ.
// `next` is optional in a warm kernel: without it the kernel writes no PM. It
// runs an app whose PM is already in its bank. Example: chain_start(A b0, next
// B b1), then warm(A, B b1) and warm(B, A b0) in turn: two apps take turns
// with no PM load (host_test/ping_pong.json).
//
// `reset` has no app. It resets every core, array DMA channel and switch
// routing register of the array (hw::kCols columns).
//
// `prev` (warm only) is the app of the kernel that runs just before this one.
// The host must keep that order. A warm kernel resets and clears what `prev`
// and `run` use (kernel/reset.hpp).
//
// `rerun` runs only the runtime sequence of `app`. The cores of `app` must
// still run from the kernel before it; nothing is reset or written.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <nlohmann/json.hpp>

#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace launch {

/// How the load step of a kernel moves the state of an app into the tiles.
enum class Transport {
  packets, ///< the shim DMA sends control packets from a host buffer (kernel argument Result::packet_arg)
  ucdma    ///< the uC copies the state with uC-DMA blocks that are inside the ELF
};

/// An app and the PM bank it runs from.
struct AppBank {
  std::string app;
  int bank = 0;
  bool operator==(const AppBank &) const = default;
};

/// One entry of the list: one kernel.
struct Config {
  enum class Kind { reset, cold, chain_start, warm, rerun };
  Kind kind = Kind::cold;
  AppBank run;                 ///< the app that this kernel runs (empty for reset)
  std::optional<AppBank> next; ///< the app whose PM this kernel writes (optional in warm)
  std::string prev;            ///< warm only: the app of the kernel just before this one
  std::string name;            ///< the kernel name, without `main:`
  /// The key of the runtime sequence in the SequenceMap; empty: `run.app`.
  /// One app can have several sequences (other shapes, other buffers).
  std::string sequence;
  const std::string &sequence_key() const { return sequence.empty() ? run.app : sequence; }
  bool operator==(const Config &) const = default;
};

/// Everything that `build()` needs, as data.
struct ConfigList {
  std::string package_dir;
  Transport transport = Transport::packets;
  std::vector<Config> configs;
  bool operator==(const ConfigList &) const = default;
};

//===----------------------------------------------------------------------===//
// Entries
//===----------------------------------------------------------------------===//

inline std::string default_name(const Config &c) {
  switch (c.kind) {
  case Config::Kind::reset:
    return "reset";
  case Config::Kind::rerun:
    return "rerun_" + c.run.app;
  case Config::Kind::cold:
    return "cold_" + c.run.app;
  case Config::Kind::chain_start:
    return "cold_" + c.run.app + "_b" + std::to_string(c.run.bank) + "_prep_" + c.next->app;
  case Config::Kind::warm:
    return c.prev + "_then_" + c.run.app + "_b" + std::to_string(c.run.bank) +
           (c.next ? "_prep_" + c.next->app : "");
  }
  return "";
}

/// Reset the whole array. No app.
inline Config reset(const std::string &name = "") {
  Config c;
  c.kind = Config::Kind::reset;
  c.name = name.empty() ? default_name(c) : name;
  return c;
}

/// Run only the runtime sequence of `app` again (no reset, no state, no PM).
inline Config rerun(const std::string &app, const std::string &name = "") {
  Config c;
  c.kind = Config::Kind::rerun;
  c.run = {app, 0};
  c.name = name.empty() ? default_name(c) : name;
  return c;
}

inline Config cold(const std::string &app, const std::string &name = "") {
  Config c;
  c.kind = Config::Kind::cold;
  c.run = {app, 0};
  c.name = name.empty() ? default_name(c) : name;
  return c;
}

inline Config chain_start(AppBank run, AppBank next, const std::string &name = "") {
  Config c;
  c.kind = Config::Kind::chain_start;
  c.run = std::move(run);
  c.next = std::move(next);
  c.name = name.empty() ? default_name(c) : name;
  return c;
}

/// `next` = std::nullopt: the kernel writes no PM (`run` must already be in its bank).
inline Config warm(std::string prev, AppBank run, std::optional<AppBank> next,
                   const std::string &name = "") {
  Config c;
  c.kind = Config::Kind::warm;
  c.prev = std::move(prev);
  c.run = std::move(run);
  c.next = std::move(next);
  c.name = name.empty() ? default_name(c) : name;
  return c;
}

/// The same, so that `warm(prev, {"vadd", 0}, {"vmul", 1})` compiles (a braced
/// list does not convert to std::optional).
inline Config warm(std::string prev, AppBank run, AppBank next, const std::string &name = "") {
  return warm(std::move(prev), std::move(run), std::optional<AppBank>(std::move(next)), name);
}

/// A fixed cycle of apps: one `chain_start`, then `warm` kernels. The banks
/// alternate. The state (app, bank) repeats after `period` kernels: `n` for an
/// even number of apps `n`, `2 * n` for an odd one. The list has `period + 1`
/// kernels by default: the last one writes the PM that the `next` of the first
/// one names, so the host launches kernels 2 to the last again and again.
inline std::vector<Config> cycle(const std::vector<std::string> &apps, int steps = 0) {
  const int n = (int)apps.size();
  if (n < 1)
    throw std::invalid_argument("cycle: no app");
  if (!steps)
    steps = (n % 2 ? 2 * n : n) + 1;
  std::vector<Config> out;
  for (int i = 0; i < steps; ++i) {
    AppBank run{apps[i % n], i % 2}, next{apps[(i + 1) % n], (i + 1) % 2};
    out.push_back(i == 0 ? chain_start(run, next) : warm(apps[(i - 1) % n], run, next));
  }
  return out;
}

//===----------------------------------------------------------------------===//
// Checks (no package needed)
//===----------------------------------------------------------------------===//

/// Stop with an error that names the entry. `build()` calls this first. The
/// check that every app is in the package is in `build()`.
inline void validate(const ConfigList &list) {
  if (list.configs.empty())
    throw std::invalid_argument("the configuration list is empty");
  std::set<std::string> names;
  for (const Config &c : list.configs) {
    if (c.name.empty())
      throw std::invalid_argument("a configuration has no name");
    if (!names.insert(c.name).second)
      throw std::invalid_argument("two configurations are named '" + c.name + "'");
    auto err = [&](const std::string &m) {
      throw std::invalid_argument("configuration '" + c.name + "': " + m);
    };
    auto bank_ok = [&](const AppBank &a) {
      if (a.app.empty())
        err("an app has no name");
      if (a.bank != 0 && a.bank != 1)
        err("bank must be 0 or 1");
    };
    if (c.kind == Config::Kind::reset) {
      if (!c.run.app.empty() || c.next || !c.prev.empty() || !c.sequence.empty())
        err("a reset kernel has no app and no sequence");
      continue;
    }
    bank_ok(c.run);
    if (c.kind == Config::Kind::rerun) {
      if (c.next || !c.prev.empty())
        err("a rerun kernel has no next app and no previous app");
      continue;
    }
    if (c.kind == Config::Kind::cold) {
      if (c.next)
        err("a cold kernel has no next app");
      if (c.run.bank != 0)
        err("a cold kernel runs from bank 0");
    }
    if (c.kind == Config::Kind::warm) {
      if (c.prev.empty())
        err("a warm kernel needs the previous app ('prev')");
    } else if (!c.prev.empty()) {
      err("only a warm kernel has a previous app");
    }
    if (c.kind == Config::Kind::warm && !c.next)
      continue; // no PM to write
    if (c.kind != Config::Kind::cold) {
      if (!c.next)
        err("needs a next app");
      bank_ok(*c.next);
      if (c.run.bank == c.next->bank)
        err("run and next must use different banks");
    }
  }
}

//===----------------------------------------------------------------------===//
// JSON
//===----------------------------------------------------------------------===//

/// Read a list from JSON text. The error text names the entry (`configs[2]: ...`).
inline ConfigList config_from_json(const std::string &text) {
  using nlohmann::json;
  json root;
  try {
    root = json::parse(text);
  } catch (const json::parse_error &e) {
    throw std::runtime_error(std::string("JSON error: ") + e.what());
  }
  if (!root.is_object())
    throw std::runtime_error("config: the top level must be an object");
  for (auto it = root.begin(); it != root.end(); ++it)
    if (it.key() != "package_dir" && it.key() != "transport" && it.key() != "configs")
      throw std::runtime_error("config: unknown key '" + it.key() + "'");

  ConfigList out;
  if (root.contains("package_dir")) {
    if (!root["package_dir"].is_string())
      throw std::runtime_error("config: 'package_dir' must be a string");
    out.package_dir = root["package_dir"].get<std::string>();
  }
  if (root.contains("transport")) {
    const json &t = root["transport"];
    if (t == "packets")
      out.transport = Transport::packets;
    else if (t == "ucdma")
      out.transport = Transport::ucdma;
    else
      throw std::runtime_error("config: 'transport' must be \"packets\" or \"ucdma\"");
  }
  if (!root.contains("configs") || !root["configs"].is_array())
    throw std::runtime_error("config: 'configs' must be an array");

  int idx = 0;
  for (const json &e : root["configs"]) {
    const std::string where = "configs[" + std::to_string(idx++) + "]";
    auto fail = [&](const std::string &m) {
      throw std::runtime_error("config " + where + ": " + m);
    };
    if (!e.is_object())
      fail("must be an object");
    auto str_of = [&](const json &o, const char *key) -> std::string {
      if (!o.contains(key) || !o[key].is_string())
        fail(std::string("'") + key + "' must be a string");
      return o[key].get<std::string>();
    };
    auto app_bank = [&](const char *key) {
      if (!e.contains(key) || !e[key].is_object())
        fail(std::string("'") + key + "' must be an object {\"app\", \"bank\"}");
      const json &j = e[key];
      if (!j.contains("bank") || !j["bank"].is_number_integer())
        fail(std::string("'") + key + ".bank' must be an integer");
      return AppBank{str_of(j, "app"), j["bank"].get<int>()};
    };
    for (auto it = e.begin(); it != e.end(); ++it)
      if (it.key() != "kind" && it.key() != "name" && it.key() != "app" && it.key() != "run" &&
          it.key() != "next" && it.key() != "prev" && it.key() != "sequence")
        fail("unknown key '" + it.key() + "'");
    const std::string kind = str_of(e, "kind");
    const std::string name = e.contains("name") ? str_of(e, "name") : "";
    if (kind != "warm" && e.contains("prev"))
      fail("only a warm kernel has a previous app ('prev')");
    // One key at a time, so that the first missing key is the one in the error
    // (the order of the arguments of a call is not specified).
    if (kind == "reset") {
      if (e.contains("app") || e.contains("run") || e.contains("next"))
        fail("a reset kernel has no app");
      out.configs.push_back(reset(name));
    } else if (kind == "rerun") {
      if (e.contains("run") || e.contains("next"))
        fail("a rerun kernel has only 'app'");
      out.configs.push_back(rerun(str_of(e, "app"), name));
    } else if (kind == "cold") {
      out.configs.push_back(cold(str_of(e, "app"), name));
    } else if (kind == "chain_start") {
      const AppBank run = app_bank("run"), next = app_bank("next");
      out.configs.push_back(chain_start(run, next, name));
    } else if (kind == "warm") {
      const std::string prev = str_of(e, "prev");
      const AppBank run = app_bank("run");
      std::optional<AppBank> next; // optional: no next = no PM written
      if (e.contains("next"))
        next = app_bank("next");
      out.configs.push_back(warm(prev, run, next, name));
    } else {
      fail("kind '" + kind + "' is not reset, cold, chain_start, warm or rerun");
    }
    if (e.contains("sequence"))
      out.configs.back().sequence = str_of(e, "sequence");
  }
  validate(out);
  return out;
}

/// Write a list as JSON text (the text that `config_from_json` reads back).
inline std::string config_to_json(const ConfigList &list) {
  using nlohmann::ordered_json;
  ordered_json j;
  j["package_dir"] = list.package_dir;
  j["transport"] = list.transport == Transport::packets ? "packets" : "ucdma";
  j["configs"] = ordered_json::array();
  auto ab = [](const AppBank &a) { return ordered_json{{"app", a.app}, {"bank", a.bank}}; };
  for (const Config &c : list.configs) {
    ordered_json e;
    switch (c.kind) {
    case Config::Kind::reset:
      e["kind"] = "reset";
      break;
    case Config::Kind::cold:
    case Config::Kind::rerun:
      e["kind"] = c.kind == Config::Kind::cold ? "cold" : "rerun";
      e["app"] = c.run.app;
      break;
    case Config::Kind::chain_start:
    case Config::Kind::warm:
      e["kind"] = c.kind == Config::Kind::warm ? "warm" : "chain_start";
      if (c.kind == Config::Kind::warm)
        e["prev"] = c.prev;
      e["run"] = ab(c.run);
      if (c.next)
        e["next"] = ab(*c.next);
      break;
    }
    e["name"] = c.name;
    if (!c.sequence.empty())
      e["sequence"] = c.sequence;
    j["configs"].push_back(e);
  }
  return j.dump(2);
}

} // namespace launch
