// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// minicpm5_moe_decode_launch.hpp : aie2p-launchlib control-packet warm switches for
// MiniCPM5-15B-A2.5B decode: moe_layer and lm_head share moe_layer.xclbin's hw_context,
// eliminating the 2 hw_context switches (~5.4 ms) per decode token.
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

#include "npu_utils/npu_utils.hpp"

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

namespace mc5 {

/// \brief System-wide lock around the 8-column AIE2P array while control-packet switches are active.
///        Prevents another FLM process from creating/destroying hw_contexts mid-switch.
///        On POSIX, tracks the last owner (pid + instance tag) in the lock file so back-to-back
///        decode tokens from the same engine can skip redundant cold_moe (~0.5 ms/tok) safely.
struct array_lock {
    bool same_owner = false;
#ifdef _WIN32
    HANDLE h = nullptr;
    explicit array_lock(uint64_t /*owner_tag*/ = 0) {
        h = CreateMutexA(nullptr, FALSE, "Global\\flm_d3_array");
        if (h) WaitForSingleObject(h, INFINITE);
    }
    ~array_lock() {
        if (h) {
            ReleaseMutex(h);
            CloseHandle(h);
        }
    }
#else
    int fd = -1;
    explicit array_lock(uint64_t owner_tag = 0) {
        const char* tmp = std::getenv("TMPDIR");
        const std::string p = std::string(tmp && *tmp ? tmp : "/tmp") + "/flm_d3_array.lock";
        mode_t prev = umask(0);
        fd = open(p.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
        umask(prev);
        if (fd >= 0) {
            while (flock(fd, LOCK_EX) < 0 && errno == EINTR) {}
            uint64_t stamp[2] = {0, 0};
            if (owner_tag != 0 && pread(fd, stamp, sizeof(stamp), 0) == (ssize_t)sizeof(stamp)) {
                same_owner = (stamp[0] == (uint64_t)getpid() && stamp[1] == owner_tag);
            }
            stamp[0] = (uint64_t)getpid();
            stamp[1] = owner_tag;
            (void)pwrite(fd, stamp, sizeof(stamp), 0);
        }
    }
    ~array_lock() {
        if (fd >= 0) {
            flock(fd, LOCK_UN);
            close(fd);
        }
    }
#endif
    array_lock(const array_lock&) = delete;
    array_lock& operator=(const array_lock&) = delete;
};

#if !defined(FLM_USE_HRX)

struct decode_launch {
    struct sw {
        std::unique_ptr<xrt::elf> elf;
        std::unique_ptr<xrt::module> mod;
        std::unique_ptr<xrt::kernel> kernel;
        xrt::bo pkt;
        xrt::run run;
        int arg = 3;
    };

    bool ready = false;
    bool tried = false;
    std::unordered_map<std::string, sw> switches;

    bool has(const std::string& n) const { return switches.find(n) != switches.end(); }

    template <class Mgr>
    bool ensure(Mgr* mgr, const std::string& default_path) {
        if (tried) return ready;
        tried = true;
        const char* no = std::getenv("MC5_NO_DECODE_SWITCH");
        if (no && no[0] == '1') return false;
        std::string path = default_path;
        if (const char* ov = std::getenv("MC5_DECODE_SWITCH_DIR"); ov && *ov) {
            path = std::string(ov);
            if (!path.empty() && path.back() != '/' && path.back() != '\\') path.push_back('/');
            path += "minicpm5_decode.switches";
        }
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        std::string magic;
        if (!std::getline(f, magic)) return false;
        if (!magic.empty() && magic.back() == '\r') magic.pop_back();
        if (magic != "Q35SW1") {
            std::fprintf(stderr, "[minicpm5] decode switch file bad magic: %s\n", path.c_str());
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
                std::fprintf(stderr, "[minicpm5] decode switch bad entry: %s\n", line.c_str());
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
                    std::fprintf(stderr, "[minicpm5] decode switch truncated at %s\n", e.name.c_str());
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
                    std::fprintf(stderr, "[minicpm5] aiebu failed on decode switch %s (%d)\n", e.name.c_str(), elf_size);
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
            std::fprintf(stderr, "[minicpm5] decode switch load failed: %s\n", ex.what());
            switches.clear();
            return false;
        }

        if (!has("cold_moe") || !has("moe_then_lm") || !has("lm_then_moe")) {
            std::fprintf(stderr, "[minicpm5] decode switch file missing cold_moe/moe_then_lm/lm_then_moe\n");
            switches.clear();
            return false;
        }
        ready = true;
        return true;
    }

    xrt::run& run_of(const char* name) { return switches.at(name).run; }

    xrt::run create_run(const char* name) {
        auto& s = switches.at(name);
        xrt::run r(*s.kernel);
        r.set_arg(0, 3);
        r.set_arg(1, 0);
        r.set_arg(2, 0);
        r.set_arg(s.arg, s.pkt);
        return r;
    }
};

#else

struct decode_launch {
    bool ready = false;
    template <class Mgr>
    bool ensure(Mgr*, const std::string&) { return false; }
};

#endif

}  // namespace mc5
