// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// switch_files_lfm3.cpp : build lfm3_prefill.switches (D1SW1 format) with a lightweight
// y-DMA-only switch for mm <-> mm_glu (same core ELF, same routes, same x/qw DMAs;
// only reprograms core MM2S ch0 and memtile y S2MM ch1..4 / MM2S ch1 BDs + y locks).
#include "launch/launch.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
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

/// Lightweight TXN-only switch between two apps that share identical core programs, routes, and x DMA channels.
/// When `include_qw` is false (mm <-> mm_glu), only y DMA channels + y locks are reprogrammed (zero BDs if preloaded).
/// When `include_qw` is true (mm <-> mm_m4 / mm_glu4), MemTile qw DMA channels (S2MM ch5, MM2S ch2..5) + qw locks
/// are also reprogrammed so 288 KB MemTile-resident W switches in pure TXN with zero control packets.
static launch::Kernel build_y_only_switch(const std::string &name, const launch::Package &from,
                                          const launch::Package &to, bool preloaded_bds, bool include_qw = false) {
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
      if (include_qw) {
        y_ctrls.insert(tile.addr(hw::channels(hw::Kind::mem, hw::Dir::s2mm).at(5)));
        for (uint32_t ch : {2u, 3u, 4u, 5u})
          y_ctrls.insert(tile.addr(hw::channels(hw::Kind::mem, hw::Dir::mm2s).at(ch)));
      }
    }
  }

  // 1. Reset ONLY the y DMA channels (cores remain alive waiting on qw_cons_lock; routes & x/qw untouched)
  for (uint32_t ctrl : y_ctrls) ops.push_back(txn::Write32{ctrl, hw::kDmaReset});

  // 2. Release reset on the y DMA channels (writing target Ctrl value if present, else 0)
  std::map<uint32_t, uint32_t> run_ctrl;
  for (const auto &[tile, init] : to.tiles)
    for (const txn::Op &op : init.starts)
      if (const auto *w = std::get_if<txn::Write32>(&op); w && y_ctrls.count(w->addr))
        run_ctrl[w->addr] = w->value;
  for (uint32_t ctrl : y_ctrls) {
    auto it = run_ctrl.find(ctrl);
    ops.push_back(txn::Write32{ctrl, it == run_ctrl.end() ? 0u : it->second});
  }

  // 3. Reprogram y_prod locks (y_cons is already 0 when channels are idle).
  //    When `preloaded_bds` is true, both mm and mm_glu y BDs live in disjoint BD slots (ZERO BD writes!).
  const uint32_t core_bd7_off = hw::bds(hw::Kind::core).at(7);
  for (const auto &[tile, init] : to.tiles) {
    const auto &finit = from.tiles.at(tile);
    if (tile.kind() == hw::Kind::core) {
      const uint32_t off = hw::locks(hw::Kind::core).at(4);
      auto lit = init.locks.find(off);
      ops.push_back(txn::Write32{tile.addr(off), lit != init.locks.end() ? lit->second : 0u});
    } else if (tile.kind() == hw::Kind::mem) {
      for (uint32_t id : {5u, 6u, 7u, 8u}) {
        const uint32_t off = hw::locks(hw::Kind::mem).at(id);
        auto lit = init.locks.find(off);
        ops.push_back(txn::Write32{tile.addr(off), lit != init.locks.end() ? lit->second : 0u});
      }
      if (include_qw) {
        for (uint32_t id : {10u, 11u, 12u, 13u}) {
          const uint32_t off = hw::locks(hw::Kind::mem).at(id);
          auto lit = init.locks.find(off);
          ops.push_back(txn::Write32{tile.addr(off), lit != init.locks.end() ? lit->second : 0u});
        }
      }
    } else {
      continue;
    }
    if (preloaded_bds) continue;
    // Fallback if BDs were not pre-loaded in disjoint slots: emit only changed BDs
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

  // 4. Push Start_Queue on ONLY the y DMA channels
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
  k.packets = {0u};  // dummy 4-byte packet buffer (TXN never reads it; keeps D1SW1 loader uniform)
  k.packet_arg = 4;
  return k;
}

int main(int argc, char **argv) {
  std::string package, out, apps_arg = "mm,mm_glu,attn", pairs_arg = "mm:attn,attn:mm",
              y_pairs_arg = "mm:mm_glu,mm_glu:mm", dma_pairs_arg = "", file = "lfm3_prefill.switches";
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--out") out = argv[i + 1];
    else if (o == "--apps") apps_arg = argv[i + 1];
    else if (o == "--pairs") pairs_arg = argv[i + 1];
    else if (o == "--y-pairs") y_pairs_arg = argv[i + 1];
    else if (o == "--dma-pairs") dma_pairs_arg = argv[i + 1];
    else if (o == "--file") file = argv[i + 1];
  }
  try {
    const auto apps = split(apps_arg);
    std::vector<launch::Config> cfg;
    cfg.push_back(launch::cold(apps[0]));
    for (const std::string &p : split(pairs_arg)) {
      const size_t c = p.find(':');
      cfg.push_back(launch::warm(p.substr(0, c), p.substr(c + 1)));
    }
    launch::ConfigList list{package, launch::Transport::ctrlpkt, cfg};
    list.ctrlpkt.lean_reset = true;
    const auto none = [](launch::Rt &) {};
    launch::SequenceMap seqs;
    for (auto &a : apps) seqs[a] = none;
    launch::Result r = launch::build(list, seqs);

    // Pre-load mm_glu's disjoint y BDs into cold_mm and attn_then_mm so mm <-> mm_glu writes ZERO BDs!
    std::map<std::string, launch::Package> pkgs;
    for (const auto &a : apps) pkgs.emplace(a, launch::load_package(package, a));
    const auto extra_glu_bds = (pkgs.count("mm") && pkgs.count("mm_glu"))
        ? disjoint_glu_bds(pkgs.at("mm"), pkgs.at("mm_glu"))
        : std::vector<launch::txn::Op>{};
    const bool preloaded = !extra_glu_bds.empty();
    if (preloaded) {
      for (launch::Kernel &k : r.kernels) {
        if (k.name == "cold_mm" || k.name == "attn_then_mm") {
          launch::txn::Stream st = launch::txn::parse(k.words);
          st.ops.insert(st.ops.end(), extra_glu_bds.begin(), extra_glu_bds.end());
          k.words = launch::txn::encode(st);
        }
      }
    }
    for (const std::string &p : split(y_pairs_arg)) {
      if (p.empty()) continue;
      const size_t c = p.find(':');
      const std::string from = p.substr(0, c), to = p.substr(c + 1);
      r.kernels.push_back(build_y_only_switch(from + "_then_" + to, pkgs.at(from), pkgs.at(to), preloaded, false));
    }
    for (const std::string &p : split(dma_pairs_arg)) {
      if (p.empty()) continue;
      const size_t c = p.find(':');
      const std::string from = p.substr(0, c), to = p.substr(c + 1);
      r.kernels.push_back(build_y_only_switch(from + "_then_" + to, pkgs.at(from), pkgs.at(to), false, true));
    }

    std::string head = "D1SW1\n";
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
