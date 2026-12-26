// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// switch_files.cpp : write the aie2p-launchlib switches of a package for the Qwen3.5 prefill (no NPU, no XRT).
//   switch_files --package DIR --out DIR --apps mm,conv,gdn,attn [--pairs a:b,c:d,...] [--y-pairs mm:mm_glu,mm_glu:mm] [--cold a,b] [--file qwen3_5.switches]
// Writes OUT/<file> (also used for the vision encoder, ../vision_switches): per kernel its instruction stream (the engine turns it into an ELF with aiebu) and
// control packets (XRT argument 3 + packet_arg). Kernels: cold_<app> for the apps of --cold (default: the first app),
// and <a>_then_<b> for every ordered pair, or for the pairs of --pairs only.
// Optional --y-pairs emits lightweight TXN-only switches (zero control packets, zero BD writes when preloaded in
// disjoint slots) for mm <-> mm_glu (compact act==7 GLU without 92 KB scratch drain).
#include "launch/launch.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<std::string> split(const std::string &s) {
  std::vector<std::string> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');) v.push_back(t);
  return v;
}

static bool same_ops(const std::vector<launch::txn::Op> &a, const std::vector<launch::txn::Op> &b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    const auto *ba = std::get_if<launch::txn::BlockWrite>(&a[i]);
    const auto *bb = std::get_if<launch::txn::BlockWrite>(&b[i]);
    const auto *wa = std::get_if<launch::txn::Write32>(&a[i]);
    const auto *wb = std::get_if<launch::txn::Write32>(&b[i]);
    if (ba && bb) { if (ba->addr != bb->addr || ba->words != bb->words) return false; }
    else if (wa && wb) { if (wa->addr != wb->addr || wa->value != wb->value) return false; }
    else return false;
  }
  return true;
}

/// Collect BD ops present in `glu` whose addresses do NOT exist in `mm` (disjoint dual-BD slots).
static std::vector<launch::txn::Op> disjoint_glu_bds(const launch::Package &mm, const launch::Package &glu) {
  using namespace launch;
  std::vector<txn::Op> out;
  for (const auto &[tile, init] : glu.tiles) {
    if (tile.kind() == hw::Kind::shim) continue;
    const auto &minit = mm.tiles.at(tile);
    std::set<uint32_t> mm_addrs;
    for (const txn::Op &op : minit.bds) mm_addrs.insert(txn::addr_of(op));
    for (const txn::Op &op : init.bds)
      if (!mm_addrs.count(txn::addr_of(op))) out.push_back(op);
  }
  return out;
}

/// Lightweight TXN-only switch between two apps that share identical core programs, routes,
/// x/qw DMA channels, AND pre-loaded disjoint y BDs (ZERO BD writes per switch!).
static launch::Kernel build_y_only_switch(const std::string &name, const launch::Package &from,
                                          const launch::Package &to, bool preloaded_bds) {
  using namespace launch;
  std::set<uint32_t> y_ctrls;
  std::vector<txn::Op> ops;

  for (const auto &[tile, init] : to.tiles) {
    auto fit = from.tiles.find(tile);
    if (fit == from.tiles.end()) throw std::runtime_error("y_only_switch: tile mismatch");
    if (!same_ops(fit->second.program, init.program))
      throw std::runtime_error("y_only_switch: program mismatch");
    if (fit->second.routes != init.routes)
      throw std::runtime_error("y_only_switch: route mismatch");
    if (tile.kind() == hw::Kind::core) {
      y_ctrls.insert(tile.addr(hw::channels(hw::Kind::core, hw::Dir::mm2s).at(0)));
    } else if (tile.kind() == hw::Kind::mem) {
      for (uint32_t ch : {1u, 2u, 3u, 4u})
        y_ctrls.insert(tile.addr(hw::channels(hw::Kind::mem, hw::Dir::s2mm).at(ch)));
      y_ctrls.insert(tile.addr(hw::channels(hw::Kind::mem, hw::Dir::mm2s).at(1)));
    }
  }

  for (uint32_t ctrl : y_ctrls) ops.push_back(txn::Write32{ctrl, hw::kDmaReset});

  std::map<uint32_t, uint32_t> run_ctrl;
  for (const auto &[tile, init] : to.tiles)
    for (const txn::Op &op : init.starts)
      if (const auto *w = std::get_if<txn::Write32>(&op); w && y_ctrls.count(w->addr))
        run_ctrl[w->addr] = w->value;
  for (uint32_t ctrl : y_ctrls) {
    auto it = run_ctrl.find(ctrl);
    ops.push_back(txn::Write32{ctrl, it == run_ctrl.end() ? 0u : it->second});
  }

  const uint32_t core_bd7_off = hw::bds(hw::Kind::core).at(7);
  for (const auto &[tile, init] : to.tiles) {
    const auto &finit = from.tiles.at(tile);
    if (tile.kind() == hw::Kind::core) {
      const uint32_t off = hw::locks(hw::Kind::core).at(4);
      auto lit = init.locks.find(off);
      ops.push_back(txn::Write32{tile.addr(off), lit != init.locks.end() ? lit->second : 0u});
    } else if (tile.kind() == hw::Kind::mem) {
      for (uint32_t id : {5u, 6u}) {
        const uint32_t off = hw::locks(hw::Kind::mem).at(id);
        auto lit = init.locks.find(off);
        ops.push_back(txn::Write32{tile.addr(off), lit != init.locks.end() ? lit->second : 0u});
      }
    } else {
      continue;
    }
    if (preloaded_bds) continue;
    std::map<uint32_t, txn::Op> f_bds;
    for (const txn::Op &op : finit.bds) f_bds[txn::addr_of(op)] = op;
    for (const txn::Op &op : init.bds) {
      const uint32_t a = txn::addr_of(op);
      if (tile.kind() == hw::Kind::core && hw::locate(a).offset >= core_bd7_off) continue;
      auto it = f_bds.find(a);
      bool same = false;
      if (it != f_bds.end()) {
        const auto *ba = std::get_if<txn::BlockWrite>(&it->second);
        const auto *bb = std::get_if<txn::BlockWrite>(&op);
        const auto *wa = std::get_if<txn::Write32>(&it->second);
        const auto *wb = std::get_if<txn::Write32>(&op);
        if (ba && bb) same = (ba->words == bb->words);
        else if (wa && wb) same = (wa->value == wb->value);
      }
      if (!same) ops.push_back(op);
    }
  }

  for (const auto &[tile, init] : to.tiles) {
    if (tile.kind() == hw::Kind::shim) continue;
    for (const txn::Op &op : init.starts) {
      const auto *w = std::get_if<txn::Write32>(&op);
      if (!w) continue;
      const uint32_t ctrl = detail::channel_ctrl_of(w->addr);
      if (y_ctrls.count(ctrl) && w->addr != ctrl) ops.push_back(op);
    }
  }

  launch::Kernel k;
  k.name = name;
  k.words = txn::encode(txn::Stream{to.header, ops});
  k.packets = {0u};  // dummy 4-byte packet buffer (TXN never reads it; keeps Q35SW1 loader uniform)
  k.packet_arg = 4;
  return k;
}

int main(int argc, char **argv) {
  std::string package, out, apps_arg = "mm,conv,gdn,attn", pairs_arg, y_pairs_arg, cold_arg, file = "qwen3_5.switches";
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--out") out = argv[i + 1];
    else if (o == "--apps") apps_arg = argv[i + 1];
    else if (o == "--pairs") pairs_arg = argv[i + 1];
    else if (o == "--y-pairs") y_pairs_arg = argv[i + 1];
    else if (o == "--cold") cold_arg = argv[i + 1];
    else if (o == "--file") file = argv[i + 1];
  }
  try {
    const auto apps = split(apps_arg);
    std::vector<launch::Config> cfg;
    for (const std::string &a : cold_arg.empty() ? std::vector<std::string>{apps[0]} : split(cold_arg))
      cfg.push_back(launch::cold(a));
    if (pairs_arg.empty()) {
      for (auto &a : apps)
        for (auto &b : apps)
          if (a != b) cfg.push_back(launch::warm(a, b));
    } else {
      for (const std::string &p : split(pairs_arg)) {
        const size_t c = p.find(':');
        if (c == std::string::npos) throw std::runtime_error("bad pair '" + p + "' (want from:to)");
        cfg.push_back(launch::warm(p.substr(0, c), p.substr(c + 1)));
      }
    }
    launch::ConfigList list{package, launch::Transport::ctrlpkt, cfg};
    list.ctrlpkt.lean_reset = true;
    const auto none = [](launch::Rt &) {};
    launch::SequenceMap seqs;
    for (auto &a : apps) seqs[a] = none;
    launch::Result r = launch::build(list, seqs);

    if (!y_pairs_arg.empty()) {
      std::map<std::string, launch::Package> pkgs;
      for (const auto &a : apps) pkgs.emplace(a, launch::load_package(package, a));
      const auto extra_glu_bds = (pkgs.count("mm") && pkgs.count("mm_glu"))
          ? disjoint_glu_bds(pkgs.at("mm"), pkgs.at("mm_glu"))
          : std::vector<launch::txn::Op>{};
      const bool preloaded = !extra_glu_bds.empty();
      if (preloaded) {
        for (launch::Kernel &k : r.kernels) {
          if (k.name == "cold_mm" || (k.name.size() > 8 && k.name.substr(k.name.size() - 8) == "_then_mm")) {
            launch::txn::Stream st = launch::txn::parse(k.words);
            st.ops.insert(st.ops.end(), extra_glu_bds.begin(), extra_glu_bds.end());
            k.words = launch::txn::encode(st);
          }
        }
      }
      for (const std::string &p : split(y_pairs_arg)) {
        const size_t c = p.find(':');
        if (c == std::string::npos) throw std::runtime_error("bad y-pair '" + p + "' (want from:to)");
        const std::string from = p.substr(0, c), to = p.substr(c + 1);
        r.kernels.push_back(build_y_only_switch(from + "_then_" + to, pkgs.at(from), pkgs.at(to), preloaded));
      }
    }

    // qwen3_5.switches: "Q35SW1\n", per kernel "name packet_arg txn_bytes pkt_bytes\n", "END\n", then the blobs in
    // that order (txn, pkt, ...); read by FLM_DLL/detail/qwen3_5vl_npu/qwen3_5vl_launch.hpp (load_file). packet_arg: XRT
    // argument 3 + packet_arg takes the packet buffer.
    std::string head = "Q35SW1\n";
    for (const launch::Kernel &k : r.kernels) {
      head += k.name + " " + std::to_string(k.packet_arg) + " " + std::to_string(k.words.size() * 4) + " " +
              std::to_string(k.packets.size() * 4) + "\n";
      std::printf("%-18s txn %6zu B packets %6zu B packet_arg %d\n", k.name.c_str(), k.words.size() * 4,
                  k.packets.size() * 4, k.packet_arg);
    }
    head += "END\n";
    std::ofstream f(out + "/" + file, std::ios::binary);
    f.write(head.data(), head.size());
    for (const launch::Kernel &k : r.kernels) {
      f.write((const char *)k.words.data(), k.words.size() * 4);
      f.write((const char *)k.packets.data(), k.packets.size() * 4);
    }
    f.close();
    if (!f) throw std::runtime_error("cannot write " + out + "/" + file);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
