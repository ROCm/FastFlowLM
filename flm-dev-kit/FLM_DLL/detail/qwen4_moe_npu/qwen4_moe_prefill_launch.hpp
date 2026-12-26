// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// qwen4_moe_prefill_launch.hpp : aie2p-launchlib control-packet warm switches for Qwen4-35B-A3B prefill:
// conv1d (convb), gated delta net (gdn), and causal attention (attnc) share prefill_overlay's hardware context.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "qwen4_moe_host.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if !defined(FLM_USE_HRX)
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_kernel.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <aiebu/aiebu.h>
#endif

namespace q4m {

/// \brief Whether each switch window prepends cold_ovl (default true).
///        Qwen4/prefill_overlay switches to OP_DQ / OP_DQX during MoE, which modifies stream-switch routing
///        outside ovl's op_sx snapshot; cold_ovl restores the clean op_sx base before warm switching.
///        Set Q4M_PF_COLD=0 for profiling only.
inline bool pf_cold() {
    static const bool v = [] {
        const char* e = std::getenv("Q4M_PF_COLD");
        return !(e && e[0] == '0');
    }();
    return v;
}

/// \brief Cross-process mutex around the 8-column AIE2P array while control-packet switches are active.
struct pf_array_lock {
#ifdef _WIN32
    HANDLE h = nullptr;
    pf_array_lock() {
        h = CreateMutexA(nullptr, FALSE, "Global\\flm_d3_array");
        if (h) WaitForSingleObject(h, INFINITE);
    }
    ~pf_array_lock() {
        if (h) {
            ReleaseMutex(h);
            CloseHandle(h);
        }
    }
#else
    int fd = -1;
    pf_array_lock() {
        const char* tmp = std::getenv("TMPDIR");
        const std::string p = std::string(tmp && *tmp ? tmp : "/tmp") + "/flm_d3_array.lock";
        mode_t prev = umask(0);
        fd = open(p.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
        umask(prev);
        if (fd >= 0) {
            while (flock(fd, LOCK_EX) < 0 && errno == EINTR) {}
        }
    }
    ~pf_array_lock() {
        if (fd >= 0) {
            flock(fd, LOCK_UN);
            close(fd);
        }
    }
#endif
    pf_array_lock(const pf_array_lock&) = delete;
    pf_array_lock& operator=(const pf_array_lock&) = delete;
};

#if !defined(FLM_USE_HRX)

struct pf_launch {
    struct sw {
        std::unique_ptr<xrt::elf> elf;
        std::unique_ptr<xrt::module> mod;
        std::unique_ptr<xrt::kernel> kernel;
        xrt::bo pkt;
        xrt::run run;
        int arg = 3;
    };
    struct hop {
        const char* to = nullptr;
        std::vector<xrt::run> runs;
    };

    bool ready = false;
    bool tried = false;
    bool use_mm8s = false;
    std::vector<std::string> names = {
        "cold_ovl",
        "ovl_then_convb",
        "convb_then_gdn",
        "gdn_then_ovl",
        "ovl_then_attnc",
        "attnc_then_ovl",
    };
    std::unordered_map<std::string, sw> switches;

    bool has(const std::string& n) const { return switches.find(n) != switches.end(); }

    template <class Mgr>
    bool ensure(Mgr* mgr, const std::string& default_path) {
        if (tried) return ready;
        tried = true;
        const char* no = std::getenv("Q4M_PF_NO_SWITCH");
        if (no && no[0] == '1') return false;
        std::string path = default_path;
        if (const char* ov = std::getenv("Q4M_PF_SWITCH_DIR"); ov && *ov) {
            path = std::string(ov);
            if (!path.empty() && path.back() != '/' && path.back() != '\\') path.push_back('/');
            path += "q4m_prefill.switches";
        }
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        std::string magic;
        if (!std::getline(f, magic)) return false;
        if (!magic.empty() && magic.back() == '\r') magic.pop_back();
        if (magic != "Q4MSW1") {
            std::fprintf(stderr, "[q4m] switch file bad magic: %s\n", path.c_str());
            return false;
        }
        struct entry {
            std::string name;
            int arg = 0;
            size_t txn_bytes = 0;
            size_t pkt_bytes = 0;
        };
        std::vector<entry> entries;
        for (std::string line; std::getline(f, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "END") break;
            if (line.empty()) continue;
            std::istringstream ss(line);
            entry e;
            if (!(ss >> e.name >> e.arg >> e.txn_bytes >> e.pkt_bytes)) {
                std::fprintf(stderr, "[q4m] switch file bad entry: %s\n", line.c_str());
                return false;
            }
            entries.push_back(std::move(e));
        }

        xrt::device* dev = mgr->get_device();
        xrt::hw_context* ctx = mgr->get_context();
        if (!dev || !ctx) return false;

        try {
            for (const entry& e : entries) {
                std::vector<uint8_t> txn(e.txn_bytes);
                std::vector<uint8_t> pkt(e.pkt_bytes);
                if (e.txn_bytes) f.read(reinterpret_cast<char*>(txn.data()), (std::streamsize)e.txn_bytes);
                if (e.pkt_bytes) f.read(reinterpret_cast<char*>(pkt.data()), (std::streamsize)e.pkt_bytes);
                if (!f) {
                    std::fprintf(stderr, "[q4m] switch file truncated at %s\n", e.name.c_str());
                    switches.clear();
                    return false;
                }
                void* elf_buf = nullptr;
                int elf_size = aiebu_assembler_get_elf(
                    aiebu_assembler_buffer_type_blob_instr_transaction,
                    reinterpret_cast<const char*>(txn.data()), txn.size(),
                    nullptr, 0,
                    &elf_buf, nullptr, 0,
                    "", "", nullptr, 0);
                if (elf_size <= 0 || !elf_buf) {
                    std::fprintf(stderr, "[q4m] aiebu failed on switch %s (%d)\n", e.name.c_str(), elf_size);
                    if (elf_buf) std::free(elf_buf);
                    switches.clear();
                    return false;
                }
                sw s;
                s.elf = std::make_unique<xrt::elf>(reinterpret_cast<const char*>(elf_buf), (size_t)elf_size);
                std::free(elf_buf);
                s.mod = std::make_unique<xrt::module>(*s.elf);
                s.kernel = std::make_unique<xrt::kernel>(xrt::ext::kernel(*ctx, *s.mod, "MLIR_AIE"));
                s.arg = 3 + e.arg;
                s.pkt = xrt::bo(*dev, std::max<size_t>(e.pkt_bytes, 4), XRT_BO_FLAGS_HOST_ONLY,
                                s.kernel->group_id(s.arg));
                if (e.pkt_bytes) std::memcpy(s.pkt.map<void*>(), pkt.data(), e.pkt_bytes);
                s.pkt.sync(XCL_BO_SYNC_BO_TO_DEVICE);
                s.run = xrt::run(*s.kernel);
                s.run.set_arg(0, 3);
                s.run.set_arg(1, 0);
                s.run.set_arg(2, 0);
                s.run.set_arg(s.arg, s.pkt);
                switches.emplace(e.name, std::move(s));
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[q4m] switch load failed: %s\n", ex.what());
            switches.clear();
            return false;
        }

        for (const std::string& req : names) {
            if (!has(req)) {
                std::fprintf(stderr, "[q4m] switch file missing required kernel %s\n", req.c_str());
                switches.clear();
                return false;
            }
        }
        ready = true;
        return true;
    }

    xrt::run& make_run(const char* name) {
        return switches.at(name).run;
    }

    template <class Mgr>
    xrt::runlist submit(Mgr* mgr, std::vector<hop>& hops, const char* back, bool cold = true) {
        try {
            xrt::runlist rl = mgr->create_runlist();
            if (cold) rl.add(make_run(names[0].c_str()));
            for (hop& h : hops) {
                if (h.to) rl.add(make_run(h.to));
                for (xrt::run& r : h.runs) rl.add(r);
            }
            if (back) rl.add(make_run(back));
            rl.execute();
            return rl;
        } catch (const npu_error&) {
            throw;
        } catch (const std::exception& e) {
            throw npu_error(e.what());
        }
    }

    static void wait(xrt::runlist& rl) {
        try {
            rl.wait();
        } catch (const npu_error&) {
            throw;
        } catch (const std::exception& e) {
            throw npu_error(e.what());
        }
    }

    template <class Mgr>
    void window(Mgr* mgr, std::vector<hop>& hops, const char* back, bool cold = true) {
        xrt::runlist rl = submit(mgr, hops, back, cold);
        wait(rl);
    }
};

#else

struct pf_launch {
    bool ready = false;
    bool tried = false;
    bool use_mm8s = false;
    template <class Mgr>
    bool ensure(Mgr*, const std::string&) {
        tried = true;
        return false;
    }
    bool has(const std::string&) const { return false; }
};

#endif

}   // namespace q4m
