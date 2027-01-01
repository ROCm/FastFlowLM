// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
#pragma once
/// @file gemma4e_decode_launch.hpp
/// @brief aie2p-launchlib control-packet warm switches for Gemma4-E4B decode:
///        lm_head (lm_head.xclbin) runs as a guest in the hardware context of layer.xclbin,
///        replacing two hw_context switches per decode token with warm control-packet switches.
///        Format: Q35SW1 (built by FLM_Xclbin/Gemma4/decode_switches_e4b).
///        Kill switch: FLM_GEMMA4E_NO_DECODE_SWITCH=1.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gemma4e_launch.hpp"

struct gemma4e_decode_launch {
    bool ready = false;
    std::vector<std::string> names = {"cold_layer", "layer_then_lm", "lm_then_layer"};

#if !defined(FLM_USE_HRX)
    struct Sw {
        std::unique_ptr<xrt::elf> elf;
        std::unique_ptr<xrt::module> mod;
        std::unique_ptr<xrt::ext::kernel> kernel;
        xrt::bo pkt;
        int arg = 0;
    };
    std::map<std::string, Sw> sw;

    struct hop {
        const char* to;
        std::vector<xrt::run> runs;
    };

    static std::vector<char> _read(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("gemma4e_decode_launch: cannot read " + path);
        return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }

    void _add(const std::string& name, int arg, const char* txn, size_t txn_size, const char* pkt, size_t pkt_size,
              xrt::device* dev, xrt::hw_context* ctx, const std::string& kernel_name) {
        if (std::find(names.begin(), names.end(), name) == names.end()) return;
        void* elf_buf = nullptr;
        const int elf_size = aiebu_assembler_get_elf(aiebu_assembler_buffer_type_blob_instr_transaction, txn, txn_size,
                                                     nullptr, 0, &elf_buf, nullptr, 0, "", "", nullptr, 0);
        if (elf_size <= 0 || !elf_buf) throw std::runtime_error("gemma4e_decode_launch: aiebu failed on " + name);
        Sw s;
        s.elf = std::make_unique<xrt::elf>((char*)elf_buf, (size_t)elf_size);
        free(elf_buf);
        s.mod = std::make_unique<xrt::module>(*s.elf);
        s.kernel = std::make_unique<xrt::ext::kernel>(*ctx, *s.mod, kernel_name);
        s.arg = 3 + arg;
        s.pkt = xrt::bo(*dev, std::max<size_t>(pkt_size, 4), XRT_BO_FLAGS_HOST_ONLY, s.kernel->group_id(s.arg));
        std::memcpy(s.pkt.map<void*>(), pkt, pkt_size);
        s.pkt.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        sw.emplace(name, std::move(s));
    }

    void load_file(const std::string& path, xrt::device* dev, xrt::hw_context* ctx, const std::string& kernel_name) {
        const std::vector<char> buf = _read(path);
        const std::string where = path + ": ";
        size_t pos = 0;
        auto next_line = [&]() {
            const char* nl = (const char*)std::memchr(buf.data() + pos, '\n', buf.size() - pos);
            if (!nl) throw std::runtime_error("gemma4e_decode_launch: " + where + "truncated header");
            std::string l(buf.data() + pos, nl - (buf.data() + pos));
            pos = (size_t)(nl - buf.data()) + 1;
            return l;
        };
        if (next_line() != "Q35SW1") throw std::runtime_error("gemma4e_decode_launch: " + where + "not a Q35SW1 file");
        struct Ent { std::string name; int arg; size_t txn, pkt; };
        std::vector<Ent> ents;
        for (std::string l = next_line(); l != "END"; l = next_line()) {
            std::istringstream is(l);
            Ent e{};
            if (!(is >> e.name >> e.arg >> e.txn >> e.pkt) || e.arg < 0)
                throw std::runtime_error("gemma4e_decode_launch: " + where + "bad entry '" + l + "'");
            ents.push_back(e);
        }
        for (const Ent& e : ents) {
            if (e.txn > buf.size() - pos || e.pkt > buf.size() - pos - e.txn)
                throw std::runtime_error("gemma4e_decode_launch: " + where + "truncated data");
            _add(e.name, e.arg, buf.data() + pos, e.txn, buf.data() + pos + e.txn, e.pkt, dev, ctx, kernel_name);
            pos += e.txn + e.pkt;
        }
        for (const std::string& n : names)
            if (!sw.count(n)) throw std::runtime_error("gemma4e_decode_launch: missing switch " + n + " in " + path);
        ready = true;
    }

    xrt::run make_run(const std::string& name) {
        Sw& s = sw.at(name);
        xrt::run r(*s.kernel);
        r.set_arg(0, 3);
        r.set_arg(1, 0);
        r.set_arg(2, 0);
        r.set_arg(s.arg, s.pkt);
        return r;
    }

    template <class Mgr>
    xrt::runlist build(Mgr* mgr, std::vector<hop>& hops, const char* back, bool cold = true) {
        xrt::runlist rl = mgr->create_runlist();
        if (cold) rl.add(make_run(names[0]));
        for (hop& h : hops) {
            if (h.to) rl.add(make_run(h.to));
            for (xrt::run& r : h.runs) rl.add(r);
        }
        if (back) rl.add(make_run(back));
        return rl;
    }
#endif

    template <class Mgr>
    bool ensure(Mgr* mgr, const std::string& file) {
#if !defined(FLM_USE_HRX)
        const char* off = std::getenv("FLM_GEMMA4E_NO_DECODE_SWITCH");
        if (!mgr || (off && off[0] && off[0] != '0')) return false;
        if (file.empty() || !std::ifstream(file).good()) return false;
        try {
            load_file(file, mgr->get_device(), mgr->get_context(), mgr->get_kernel_name());
        } catch (const std::exception& e) {
            sw.clear();
            ready = false;
            header_print("gemma4e", "decode control-packet switches off: " << e.what());
        }
        return ready;
#else
        (void)mgr; (void)file;
        return false;
#endif
    }
};
