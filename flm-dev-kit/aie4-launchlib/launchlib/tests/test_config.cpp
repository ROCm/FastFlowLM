// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Test of config.hpp (C++ entries and JSON). It needs no package and no device.
//   1. a list made with the C++ calls equals the list that the JSON text makes;
//   2. a list written as JSON and read again is the same list;
//   3. cycle() makes the kernels (and the names) that the designs use;
//   4. a wrong list stops with an error that names the entry; a warm kernel without next;
//   5. package.hpp assemble_package: a Core_Processor_Bus write of the CDO other than one
//      write of 1 stops (the reset step writes 1 in its place).
#include "launch/config.hpp"
#include "launch/formats/package.hpp"
#include "check.hpp"

using namespace launch;

// The 10 kernels of the three designs: 3 cold, 1 chain start, 6 warm.
static const char *kTen = R"({
  "package_dir": "build/pkg",
  "transport": "packets",
  "configs": [
    { "kind": "cold", "app": "vadd" },
    { "kind": "cold", "app": "vmul" },
    { "kind": "cold", "app": "vminus" },
    { "kind": "chain_start", "run": {"app": "vadd",   "bank": 0}, "next": {"app": "vmul",   "bank": 1} },
    { "kind": "warm", "prev": "vadd", "run": {"app": "vmul",   "bank": 1}, "next": {"app": "vminus", "bank": 0} },
    { "kind": "warm", "prev": "vmul", "run": {"app": "vminus", "bank": 0}, "next": {"app": "vadd",   "bank": 1} },
    { "kind": "warm", "prev": "vminus", "run": {"app": "vadd",   "bank": 1}, "next": {"app": "vmul",   "bank": 0} },
    { "kind": "warm", "prev": "vadd", "run": {"app": "vmul",   "bank": 0}, "next": {"app": "vminus", "bank": 1} },
    { "kind": "warm", "prev": "vmul", "run": {"app": "vminus", "bank": 1}, "next": {"app": "vadd",   "bank": 0} },
    { "kind": "warm", "prev": "vminus", "run": {"app": "vadd",   "bank": 0}, "next": {"app": "vmul",   "bank": 1} }
  ] })";

static void bad_json(const char *what, const std::string &text, const std::string &want) {
  throws(what, [&] { config_from_json(text); }, want);
}

int main() {
  // 1. C++ calls = JSON
  ConfigList cpp;
  cpp.package_dir = "build/pkg";
  cpp.configs = {cold("vadd"), cold("vmul"), cold("vminus")};
  for (const Config &c : cycle({"vadd", "vmul", "vminus"}))
    cpp.configs.push_back(c);
  const ConfigList json = config_from_json(kTen);
  CHECK(cpp == json, "the C++ list and the JSON list differ");
  CHECK(json.configs.size() == 10, "10 kernels expected, got %zu", json.configs.size());

  // 2. round trip
  CHECK(config_from_json(config_to_json(json)) == json, "JSON written and read again is not the same list");
  ConfigList u = json;
  u.transport = Transport::ucdma;
  CHECK(config_from_json(config_to_json(u)).transport == Transport::ucdma, "transport lost in the round trip");

  // 3. the names of the kernels
  const char *names[] = {"cold_vadd",
                         "cold_vmul",
                         "cold_vminus",
                         "cold_vadd_b0_prep_vmul",
                         "vadd_then_vmul_b1_prep_vminus",
                         "vmul_then_vminus_b0_prep_vadd",
                         "vminus_then_vadd_b1_prep_vmul",
                         "vadd_then_vmul_b0_prep_vminus",
                         "vmul_then_vminus_b1_prep_vadd",
                         "vminus_then_vadd_b0_prep_vmul"};
  for (size_t i = 0; i < 10; ++i)
    CHECK(json.configs[i].name == names[i], "kernel %zu is '%s', expected '%s'", i, json.configs[i].name.c_str(),
          names[i]);
  CHECK(cycle({"a", "b"}).size() == 3, "cycle of 2 apps: 3 kernels (period 2 + 1)");
  CHECK(cycle({"a", "b", "c"}).size() == 7, "cycle of 3 apps: 7 kernels (period 6 + 1)");

  // 4. errors that name the entry
  bad_json("not JSON", "{\"configs\":[", "JSON error");
  bad_json("top level", "[]", "top level must be an object");
  bad_json("unknown top key", "{\"configs\":[],\"x\":1}", "unknown key 'x'");
  bad_json("unknown kind", R"({"configs":[{"kind":"hot","app":"vadd"}]})", "configs[0]: kind 'hot'");
  bad_json("unknown entry key", R"({"configs":[{"kind":"cold","app":"vadd","bnak":1}]})", "unknown key 'bnak'");
  bad_json("chain_start without next", R"({"configs":[{"kind":"chain_start","run":{"app":"vadd","bank":0}}]})",
           "configs[0]: 'next' must be an object");
  bad_json("warm, next not an object",
           R"({"configs":[{"kind":"warm","prev":"vmul","run":{"app":"vadd","bank":0},"next":1}]})",
           "configs[0]: 'next' must be an object");
  bad_json("missing prev", R"({"configs":[{"kind":"warm","run":{"app":"vadd","bank":0},"next":{"app":"vmul","bank":1}}]})",
           "configs[0]: 'prev' must be a string");
  bad_json("empty prev",
           R"({"configs":[{"kind":"warm","prev":"","run":{"app":"vadd","bank":0},"next":{"app":"vmul","bank":1}}]})",
           "needs the previous app");
  bad_json("prev on cold", R"({"configs":[{"kind":"cold","app":"vadd","prev":"vmul"}]})",
           "a cold kernel has no 'prev'");
  bad_json("next on cold", R"({"configs":[{"kind":"cold","app":"vadd","next":{"app":"vmul","bank":1}}]})",
           "a cold kernel has no 'next'");
  bad_json("app on warm", R"({"configs":[{"kind":"warm","prev":"a","app":"vadd","run":{"app":"vadd","bank":0}}]})",
           "a warm kernel has no 'app'");
  bad_json("app on reset", R"({"configs":[{"kind":"reset","app":"vadd"}]})", "a reset kernel has no 'app'");
  bad_json("bad transport", R"({"transport":"dma","configs":[{"kind":"cold","app":"vadd"}]})", "transport");
  bad_json("same banks",
           R"({"configs":[{"kind":"warm","prev":"vmul","run":{"app":"vadd","bank":0},"next":{"app":"vmul","bank":0}}]})",
           "different banks");
  bad_json("bank 2", R"({"configs":[{"kind":"warm","prev":"vmul","run":{"app":"vadd","bank":2},"next":{"app":"vmul","bank":0}}]})",
           "bank must be 0 or 1");
  bad_json("double name", R"({"configs":[{"kind":"cold","app":"vadd"},{"kind":"cold","app":"vadd"}]})",
           "two configurations are named 'cold_vadd'");
  bad_json("empty list", R"({"configs":[]})", "list is empty");

  // the same checks for a list that was made in C++
  ConfigList c1;
  c1.configs = {warm("b", {"a", 0}, {"b", 0})};
  throws("C++ list, same banks", [&] { validate(c1); }, "different banks");
  ConfigList c2;
  c2.configs = {cold("a"), cold("a")};
  throws("C++ list, double name", [&] { validate(c2); }, "two configurations are named 'cold_a'");

  // 4b. a warm kernel without next: no PM written, no '_prep_' in the name
  const ConfigList end_json = config_from_json(
      R"({"configs":[{"kind":"warm","prev":"vmul","run":{"app":"vminus","bank":0}}]})");
  ConfigList end_cpp;
  end_cpp.configs = {warm("vmul", {"vminus", 0}, std::nullopt)};
  CHECK(end_json == end_cpp, "warm without next: the C++ list and the JSON list differ");
  CHECK(!end_json.configs[0].next(), "warm without next: next is set");
  CHECK(end_json.configs[0].name == "vmul_then_vminus_b0", "warm without next: name '%s'",
        end_json.configs[0].name.c_str());
  CHECK(config_from_json(config_to_json(end_json)) == end_json, "warm without next: round trip");
  CHECK(config_to_json(end_json).find("\"next\"") == std::string::npos, "warm without next: 'next' written");

  // 4c. the sequence key: empty = run.app
  {
    const ConfigList s = config_from_json(
        R"({"configs":[{"kind":"cold","app":"vadd","name":"a"},)"
        R"({"kind":"rerun","app":"vadd","name":"b","sequence":"vadd_rev"}]})");
    CHECK(s.configs[0].sequence_key() == "vadd", "no sequence: key '%s'", s.configs[0].sequence_key().c_str());
    CHECK(s.configs[1].sequence_key() == "vadd_rev", "sequence: key '%s'", s.configs[1].sequence_key().c_str());
    CHECK(config_from_json(config_to_json(s)) == s, "sequence: round trip");
    CHECK(config_to_json(end_json).find("\"sequence\"") == std::string::npos, "no sequence: 'sequence' written");
    bad_json("sequence not a string", R"({"configs":[{"kind":"cold","app":"vadd","sequence":1}]})",
             "configs[0]: 'sequence' must be a string");
    bad_json("sequence on reset", R"({"configs":[{"kind":"reset","sequence":"x"}]})", "no sequence");
  }

  // 4d. packet_arg: default 4, written only when not 4
  {
    CHECK(end_json.packet_arg == kDefaultPacketArg, "packet_arg default %u", end_json.packet_arg);
    CHECK(config_to_json(end_json).find("\"packet_arg\"") == std::string::npos, "packet_arg 4 written");
    const ConfigList p = config_from_json(R"({"packet_arg":3,"configs":[{"kind":"cold","app":"vadd"}]})");
    CHECK(p.packet_arg == 3, "packet_arg read %u", p.packet_arg);
    CHECK(config_from_json(config_to_json(p)) == p, "packet_arg: round trip");
    bad_json("packet_arg not a number", R"({"packet_arg":"4","configs":[]})", "'packet_arg' must be an unsigned number");
    bad_json("packet_arg negative", R"({"packet_arg":-1,"configs":[]})", "'packet_arg' must be an unsigned number");
  }

  // 4e. fill_idle_ucs: default true, written only when false
  {
    CHECK(end_json.fill_idle_ucs, "fill_idle_ucs default is not true");
    CHECK(config_to_json(end_json).find("\"fill_idle_ucs\"") == std::string::npos, "fill_idle_ucs true written");
    const ConfigList f = config_from_json(R"({"fill_idle_ucs":false,"configs":[{"kind":"cold","app":"vadd"}]})");
    CHECK(!f.fill_idle_ucs, "fill_idle_ucs false not read");
    CHECK(config_to_json(f).find("\"fill_idle_ucs\":false") != std::string::npos ||
              config_to_json(f).find("\"fill_idle_ucs\": false") != std::string::npos,
          "fill_idle_ucs false not written");
    CHECK(config_from_json(config_to_json(f)) == f, "fill_idle_ucs: round trip");
    const ConfigList t = config_from_json(R"({"fill_idle_ucs":true,"configs":[{"kind":"cold","app":"vadd"}]})");
    CHECK(t.fill_idle_ucs, "fill_idle_ucs true not read");
    CHECK(!(f == t), "fill_idle_ucs: not part of the list equality");
    bad_json("fill_idle_ucs not a bool", R"({"fill_idle_ucs":1,"configs":[]})",
             "'fill_idle_ucs' must be true or false");
    bad_json("unknown key next to fill_idle_ucs", R"({"fill_idle_ucs":false,"fill":true,"configs":[]})",
             "unknown key 'fill'");
  }

  // 5. Core_Processor_Bus of core (0, 2): 0x006a3060
  const uint32_t pbus = 0x006a3060u;
  const Manifest one_core = parse_manifest("design app\ncore 0 2\n", "app");
  const auto sort_init = [&](std::vector<CdoWrite> w, const std::string &app) {
    return assemble_package(app, std::move(w), one_core, {{CoreTile(0, 2), {}}});
  };
  sort_init({CdoWrite{CdoWrite::write, pbus, 0xffffffffu, {1}}}, "app"); // pbus = 1 is taken
  throws("pbus = 0", [&] { sort_init({CdoWrite{CdoWrite::write, pbus, 0xffffffffu, {0}}}, "app"); },
         "app: Core_Processor_Bus");
  throws("pbus mask write", [&] { sort_init({CdoWrite{CdoWrite::mask_write, pbus, 1, {1}}}, "app"); },
         "is not one write of 1");

  return done("TEST_CONFIG");
}
