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
// `Config::spec` is a variant of one struct per kind (`Config::Reset`, `Cold`,
// `ChainStart`, `Warm`, `Rerun`). Each struct has only the fields of its kind,
// so a wrong field does not compile (tests/test_no_compile.py). In JSON a key of
// another kind is an error.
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
// `package_dir`, `transport` ("packets", the default, or "ucdma") and
// `packet_arg` (the kernel argument of the packet buffer, default 4) and
// `fill_idle_ucs` (true, the default, or false: see cert::fill_idle) are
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

#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace launch {

/// The kernel argument of the packet buffer when the list does not name one.
inline constexpr unsigned kDefaultPacketArg = 4;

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
///
/// `spec` holds one struct per kind, with only the fields of that kind, so a
/// cold kernel cannot have a `next` and a reset kernel cannot have an app.
/// `run()` and `next()` are read-only views for the code that does not care
/// about the kind.
struct Config {
  enum class Kind { reset, cold, chain_start, warm, rerun }; ///< the order of `Spec`

  struct Reset {
    bool operator==(const Reset &) const = default;
  };
  struct Cold { ///< runs from bank 0
    std::string app;
    bool operator==(const Cold &) const = default;
  };
  struct ChainStart {
    AppBank run, next;
    bool operator==(const ChainStart &) const = default;
  };
  struct Warm {
    std::string prev;            ///< the app of the kernel just before this one
    AppBank run;
    std::optional<AppBank> next; ///< nothing: the kernel writes no PM
    bool operator==(const Warm &) const = default;
  };
  struct Rerun { ///< the app that runs now; bank 0 is not used
    std::string app;
    bool operator==(const Rerun &) const = default;
  };
  using Spec = std::variant<Reset, Cold, ChainStart, Warm, Rerun>;

  Spec spec;
  std::string name; ///< the kernel name, without `main:`
  /// The key of the runtime sequence in the SequenceMap; empty: the run app.
  /// One app can have several sequences (other shapes, other buffers).
  std::string sequence;

  Kind kind() const { return static_cast<Kind>(spec.index()); }

  /// The app that this kernel runs and its bank; empty for reset.
  AppBank run() const {
    switch (kind()) {
    case Kind::reset: return {};
    case Kind::cold: return {std::get<Cold>(spec).app, 0};
    case Kind::chain_start: return std::get<ChainStart>(spec).run;
    case Kind::warm: return std::get<Warm>(spec).run;
    case Kind::rerun: return {std::get<Rerun>(spec).app, 0};
    }
    return {};
  }

  /// The app whose PM this kernel writes: chain_start, warm with next.
  std::optional<AppBank> next() const {
    if (const auto *c = std::get_if<ChainStart>(&spec))
      return c->next;
    if (const auto *w = std::get_if<Warm>(&spec))
      return w->next;
    return std::nullopt;
  }

  /// Every app that the kernel reads (run, next, prev), without repeats.
  std::set<std::string> apps() const {
    std::set<std::string> out;
    if (kind() != Kind::reset)
      out.insert(run().app);
    if (const auto n = next())
      out.insert(n->app);
    if (const auto *w = std::get_if<Warm>(&spec))
      out.insert(w->prev);
    return out;
  }

  std::string sequence_key() const { return sequence.empty() ? run().app : sequence; }
  bool operator==(const Config &) const = default;
};

static_assert(std::is_same_v<std::variant_alternative_t<size_t(Config::Kind::reset), Config::Spec>, Config::Reset> &&
                  std::is_same_v<std::variant_alternative_t<size_t(Config::Kind::cold), Config::Spec>, Config::Cold> &&
                  std::is_same_v<std::variant_alternative_t<size_t(Config::Kind::chain_start), Config::Spec>,
                                 Config::ChainStart> &&
                  std::is_same_v<std::variant_alternative_t<size_t(Config::Kind::warm), Config::Spec>, Config::Warm> &&
                  std::is_same_v<std::variant_alternative_t<size_t(Config::Kind::rerun), Config::Spec>, Config::Rerun>,
              "Config::Kind and Config::Spec must list the kinds in the same order");

/// Everything that `build()` needs, as data.
struct ConfigList {
  std::string package_dir;
  Transport transport = Transport::packets;
  std::vector<Config> configs;
  /// packets transport: the kernel argument of the packet buffer. The runtime
  /// sequences must not use it (`build` checks).
  unsigned packet_arg = kDefaultPacketArg;
  /// Give every kernel a job on every uC that any kernel uses (cert::fill_idle). Keep it true: a uC
  /// with no work in some call of a runlist can end in ERT_CMD_STATE_TIMEOUT (cert::fill_idle).
  /// Each added job makes the ELF about 8.4 KB larger.
  bool fill_idle_ucs = true;
  bool operator==(const ConfigList &) const = default;
};

//===----------------------------------------------------------------------===//
// Entries
//===----------------------------------------------------------------------===//

inline std::string default_name(const Config &c) {
  using K = Config::Kind;
  const AppBank run = c.run();
  const std::string prep = c.next() ? "_prep_" + c.next()->app : "";
  switch (c.kind()) {
  case K::reset: return "reset";
  case K::rerun: return "rerun_" + run.app;
  case K::cold: return "cold_" + run.app;
  case K::chain_start: return "cold_" + run.app + "_b" + std::to_string(run.bank) + prep;
  case K::warm:
    return std::get<Config::Warm>(c.spec).prev + "_then_" + run.app + "_b" + std::to_string(run.bank) + prep;
  }
  return "";
}

namespace detail {
/// A Config with the default name when `name` is empty.
inline Config named(Config::Spec spec, const std::string &name) {
  Config c{std::move(spec), name, ""};
  if (c.name.empty())
    c.name = default_name(c);
  return c;
}
} // namespace detail

/// Reset the whole array. No app.
inline Config reset(const std::string &name = "") { return detail::named(Config::Reset{}, name); }

/// Run only the runtime sequence of `app` again (no reset, no state, no PM).
inline Config rerun(const std::string &app, const std::string &name = "") {
  return detail::named(Config::Rerun{app}, name);
}

inline Config cold(const std::string &app, const std::string &name = "") {
  return detail::named(Config::Cold{app}, name);
}

inline Config chain_start(AppBank run, AppBank next, const std::string &name = "") {
  return detail::named(Config::ChainStart{std::move(run), std::move(next)}, name);
}

/// `next` = std::nullopt: the kernel writes no PM (`run` must already be in its bank).
inline Config warm(std::string prev, AppBank run, std::optional<AppBank> next,
                   const std::string &name = "") {
  return detail::named(Config::Warm{std::move(prev), std::move(run), std::move(next)}, name);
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
    // The fields of each kind are fixed by its struct; only the values are checked.
    auto bank_ok = [&](const AppBank &a) {
      if (a.app.empty())
        err("an app has no name");
      if (a.bank != 0 && a.bank != 1)
        err("bank must be 0 or 1");
    };
    if (c.kind() == Config::Kind::reset) {
      if (!c.sequence.empty())
        err("a reset kernel has no app and no sequence");
      continue;
    }
    bank_ok(c.run());
    if (const auto *w = std::get_if<Config::Warm>(&c.spec); w && w->prev.empty())
      err("a warm kernel needs the previous app ('prev')");
    if (const auto next = c.next()) {
      bank_ok(*next);
      if (c.run().bank == next->bank)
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
    if (it.key() != "package_dir" && it.key() != "transport" && it.key() != "packet_arg" &&
        it.key() != "fill_idle_ucs" && it.key() != "configs")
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
  if (root.contains("packet_arg")) {
    if (!root["packet_arg"].is_number_unsigned())
      throw std::runtime_error("config: 'packet_arg' must be an unsigned number");
    out.packet_arg = root["packet_arg"].get<unsigned>();
  }
  if (root.contains("fill_idle_ucs")) {
    if (!root["fill_idle_ucs"].is_boolean())
      throw std::runtime_error("config: 'fill_idle_ucs' must be true or false");
    out.fill_idle_ucs = root["fill_idle_ucs"].get<bool>();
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
    // The keys of each kind (the fields of its Config struct). A key of another
    // kind is an error, not ignored.
    static const std::map<std::string, std::set<std::string>> kKindKeys = {
        {"reset", {}},
        {"cold", {"app"}},
        {"rerun", {"app"}},
        {"chain_start", {"run", "next"}},
        {"warm", {"prev", "run", "next"}},
    };
    static const std::set<std::string> kCommonKeys = {"kind", "name", "sequence"};
    static const std::set<std::string> kSpecKeys = {"app", "run", "next", "prev"};
    for (auto it = e.begin(); it != e.end(); ++it)
      if (!kCommonKeys.count(it.key()) && !kSpecKeys.count(it.key()))
        fail("unknown key '" + it.key() + "'");
    const std::string kind = str_of(e, "kind");
    const auto keys = kKindKeys.find(kind);
    if (keys == kKindKeys.end())
      fail("kind '" + kind + "' is not reset, cold, chain_start, warm or rerun");
    for (const std::string &key : kSpecKeys)
      if (e.contains(key) && !keys->second.count(key))
        fail("a " + kind + " kernel has no '" + key + "'");
    const std::string name = e.contains("name") ? str_of(e, "name") : "";
    // One key at a time, so that the first missing key is the one in the error
    // (the order of the arguments of a call is not specified).
    if (kind == "reset") {
      out.configs.push_back(reset(name));
    } else if (kind == "rerun") {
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
  if (list.packet_arg != kDefaultPacketArg)
    j["packet_arg"] = list.packet_arg;
  if (!list.fill_idle_ucs)
    j["fill_idle_ucs"] = false;
  j["configs"] = ordered_json::array();
  auto ab = [](const AppBank &a) { return ordered_json{{"app", a.app}, {"bank", a.bank}}; };
  using K = Config::Kind;
  for (const Config &c : list.configs) {
    ordered_json e;
    switch (c.kind()) {
    case K::reset: e["kind"] = "reset"; break;
    case K::cold: e["kind"] = "cold"; break;
    case K::chain_start: e["kind"] = "chain_start"; break;
    case K::warm: e["kind"] = "warm"; break;
    case K::rerun: e["kind"] = "rerun"; break;
    }
    if (const auto *w = std::get_if<Config::Warm>(&c.spec))
      e["prev"] = w->prev;
    if (c.kind() == K::cold || c.kind() == K::rerun)
      e["app"] = c.run().app;
    if (c.kind() == K::chain_start || c.kind() == K::warm)
      e["run"] = ab(c.run());
    if (const auto next = c.next())
      e["next"] = ab(*next);
    e["name"] = c.name;
    if (!c.sequence.empty())
      e["sequence"] = c.sequence;
    j["configs"].push_back(e);
  }
  return j.dump(2);
}

} // namespace launch
