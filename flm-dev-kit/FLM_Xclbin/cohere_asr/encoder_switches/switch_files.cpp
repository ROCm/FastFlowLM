// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// switch_files.cpp : the aie2p-launchlib switches of a package as one file (no NPU, no XRT).
//   switch_files --package DIR --out FILE --apps gemm,rowops,attn,sub
// Kernels: cold_<app> for every app, <a>_then_<b> for every ordered pair. Each is an instruction stream (a host turns it
// into an ELF with aiebu) and its control packets (XRT argument 3 + packet_arg). The file, as ../../r2t2_switches':
//   "R2SW1\n", per kernel "name packet_arg txn_bytes pkt_bytes\n", "END\n", then the blobs in that order (txn, pkt, ...).
// The kernels carry no runtime sequence: the hosts run each app's own sequence after the switch, in the same runlist.
#include "launch/launch.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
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

int main(int argc, char **argv) {
  std::string package, out, apps_arg;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--out") out = argv[i + 1];
    else if (o == "--apps") apps_arg = argv[i + 1];
  }
  if (package.empty() || out.empty() || apps_arg.empty()) {
    std::cerr << "usage: switch_files --package DIR --out FILE --apps a,b,...\n";
    return 2;
  }
  try {
    const auto apps = split(apps_arg);
    std::vector<launch::Config> cfg;
    for (auto &a : apps) cfg.push_back(launch::cold(a));
    for (auto &a : apps)
      for (auto &b : apps)
        if (a != b) cfg.push_back(launch::warm(a, b));
    launch::ConfigList list{package, launch::Transport::ctrlpkt, cfg};
    const auto none = [](launch::Rt &) {};
    launch::SequenceMap seqs;
    for (auto &a : apps) seqs[a] = none;
    const launch::Result r = launch::build(list, seqs);
    std::string head = "R2SW1\n";
    size_t total = 0;
    for (const launch::Kernel &k : r.kernels) {
      head += k.name + " " + std::to_string(k.packet_arg) + " " + std::to_string(k.words.size() * 4) + " " +
              std::to_string(k.packets.size() * 4) + "\n";
      std::printf("%-18s txn %7zu B packets %8zu B packet_arg %d\n", k.name.c_str(), k.words.size() * 4,
                  k.packets.size() * 4, k.packet_arg);
      total += (k.words.size() + k.packets.size()) * 4;
    }
    head += "END\n";
    std::ofstream f(out, std::ios::binary);
    f.write(head.data(), head.size());
    for (const launch::Kernel &k : r.kernels) {
      f.write((const char *)k.words.data(), k.words.size() * 4);
      f.write((const char *)k.packets.data(), k.packets.size() * 4);
    }
    f.close();
    if (!f) throw std::runtime_error("cannot write " + out);
    std::printf("%s: %zu kernels, %zu B\n", out.c_str(), r.kernels.size(), total + head.size());
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
