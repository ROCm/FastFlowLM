// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// switch_files.cpp : write the aie2p-launchlib control-packet switches for Qwen4 prefill (no NPU, no XRT).
//   switch_files --package DIR --out DIR --apps ovl,convb,gdn,attnc --cold ... --pairs ... --file q4m_prefill.switches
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
  for (std::string t; std::getline(ss, t, ',');)
    if (!t.empty()) v.push_back(t);
  return v;
}

int main(int argc, char **argv) {
  std::string package, out, apps_arg = "ovl,convb,gdn,attnc", pairs_arg, cold_arg, file = "q4m_prefill.switches";
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--out") out = argv[i + 1];
    else if (o == "--apps") apps_arg = argv[i + 1];
    else if (o == "--pairs") pairs_arg = argv[i + 1];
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
    const auto none = [](launch::Rt &) {};
    launch::SequenceMap seqs;
    for (auto &a : apps) seqs[a] = none;
    const launch::Result r = launch::build(list, seqs);

    // Format "Q4MSW1\n", per kernel "name packet_arg txn_bytes pkt_bytes\n", "END\n", then raw (txn, pkt) blobs.
    std::string head = "Q4MSW1\n";
    for (const launch::Kernel &k : r.kernels) {
      head += k.name + " " + std::to_string(k.packet_arg) + " " + std::to_string(k.words.size() * 4) + " " +
              std::to_string(k.packets.size() * 4) + "\n";
      std::printf("%-24s txn %6zu B packets %6zu B packet_arg %d\n", k.name.c_str(), k.words.size() * 4,
                  k.packets.size() * 4, k.packet_arg);
    }
    head += "END\n";
    std::ofstream f(out + "/" + file, std::ios::binary);
    f.write(head.data(), head.size());
    for (const launch::Kernel &k : r.kernels) {
      f.write(reinterpret_cast<const char *>(k.words.data()), k.words.size() * 4);
      f.write(reinterpret_cast<const char *>(k.packets.data()), k.packets.size() * 4);
    }
    f.close();
    if (!f) throw std::runtime_error("cannot write " + out + "/" + file);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
