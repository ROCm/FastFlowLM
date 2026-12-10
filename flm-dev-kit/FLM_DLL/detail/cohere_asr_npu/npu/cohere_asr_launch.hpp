// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
#pragma once
/// \file cohere_asr_launch.hpp
/// \brief aie2p-launchlib control-packet warm switches for the encoder chain: the encoder's four kernels (gemm_bf16,
///        rowops, attention, subsample) are apps of one package, cohere_enc.xclbin is its base (the gemm app's xclbin:
///        the hardware context), and the array changes app inside that context (~0.12 ms) instead of between contexts.
///
///        The switches are built offline by FLM_Xclbin/cohere_asr/encoder_switches and ship as ONE file,
///        xclbins/<folder>/cohere_enc.switches, in the format of r2t2.switches:
///            "R2SW1\n", then per kernel a line "K <packet_arg> <txn bytes> <pkt bytes>\n", a line "END\n", then the
///            blobs in that order (K.txn, K.pkt, next kernel, ...).
///        Kernels: cold_<app> for each app, <a>_then_<b> for each ordered pair; XRT argument 3 + packet_arg takes the
///        packet buffer.
///
///        Contract (launchlib/README.md §3.2): a window starts cold; a warm switch names the app the array holds; no other
///        hardware context runs inside a window. A runlist goes to the device as one chain, so one window is one runlist.
///        A copy of qwen3_asr_npu's launcher (prefill/qwen3_asr_launch.hpp) under its own namespace, loading every kernel
///        of the file: engines share no inline headers.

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

#if defined(_WIN32)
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
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <aiebu/aiebu.h>
#endif

namespace cohere_asr_launch {

/// \brief the array to this process for one window: the lock of qwen3_asr's, d3's and r2t2's switches (the same file), so
///        no other process's window on switches runs in between. flock on a file in the temp directory, a named mutex on
///        Windows; a lock that cannot be made leaves the window unlocked.
class array_lock {
#if defined(_WIN32)
    HANDLE h = nullptr;
#else
    int fd = -1;
#endif
public:
    explicit array_lock(bool on = true) {
        if (!on) return;
#if defined(_WIN32)
        h = CreateMutexA(nullptr, FALSE, "Global\\flm_d3_array");
        if (h && WaitForSingleObject(h, INFINITE) == WAIT_FAILED) { CloseHandle(h); h = nullptr; }
#else
        const char* tmp = std::getenv("TMPDIR");
        const std::string path = std::string(tmp && tmp[0] ? tmp : "/tmp") + "/flm_d3_array.lock";
        const mode_t old = umask(0);   // shared between users
        fd = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
        umask(old);
        if (fd >= 0 && flock(fd, LOCK_EX) != 0) { close(fd); fd = -1; }
#endif
    }
    ~array_lock() {
#if defined(_WIN32)
        if (h) { ReleaseMutex(h); CloseHandle(h); }
#else
        if (fd >= 0) close(fd);   // closing drops the lock
#endif
    }
    array_lock(const array_lock&) = delete;
    array_lock& operator=(const array_lock&) = delete;
};

#if !defined(FLM_USE_HRX)
struct switches {
    struct Sw {
        std::unique_ptr<xrt::elf> elf;
        std::unique_ptr<xrt::module> mod;
        std::unique_ptr<xrt::ext::kernel> kernel;
        xrt::bo pkt;
        int arg = 0;
    };
    std::map<std::string, Sw> sw;

    /// \brief load the packed switches file (see the top) into the context (throws on any failure)
    void load_file(const std::string& path, xrt::device* dev, xrt::hw_context* ctx, const std::string& kernel_name) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot read " + path);
        const std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const std::string where = path + ": ";
        size_t pos = 0;
        auto next_line = [&]() {
            const char* nl = (const char*)std::memchr(buf.data() + pos, '\n', buf.size() - pos);
            if (!nl) throw std::runtime_error(where + "truncated header");
            std::string l(buf.data() + pos, nl - (buf.data() + pos));
            pos = (size_t)(nl - buf.data()) + 1;
            return l;
        };
        if (next_line() != "R2SW1") throw std::runtime_error(where + "not an R2SW1 file");
        struct Ent { std::string name; int arg; size_t txn, pkt; };
        std::vector<Ent> ents;
        for (std::string l = next_line(); l != "END"; l = next_line()) {
            std::istringstream is(l);
            Ent e{};
            if (!(is >> e.name >> e.arg >> e.txn >> e.pkt) || e.arg < 0) throw std::runtime_error(where + "bad entry '" + l + "'");
            ents.push_back(e);
        }
        for (const Ent& e : ents) {
            if (e.txn > buf.size() - pos || e.pkt > buf.size() - pos - e.txn) throw std::runtime_error(where + "truncated data");
            void* elf_buf = nullptr;
            const int elf_size = aiebu_assembler_get_elf(aiebu_assembler_buffer_type_blob_instr_transaction, buf.data() + pos, e.txn,
                                                         nullptr, 0, &elf_buf, nullptr, 0, "", "", nullptr, 0);
            if (elf_size <= 0 || !elf_buf) throw std::runtime_error("aiebu failed on " + e.name);
            Sw s;
            s.elf = std::make_unique<xrt::elf>((char*)elf_buf, (size_t)elf_size);
            free(elf_buf);
            s.mod = std::make_unique<xrt::module>(*s.elf);
            s.kernel = std::make_unique<xrt::ext::kernel>(*ctx, *s.mod, kernel_name);
            s.arg = 3 + e.arg;
            s.pkt = xrt::bo(*dev, std::max<size_t>(e.pkt, 4), XRT_BO_FLAGS_HOST_ONLY, s.kernel->group_id(s.arg));
            std::memcpy(s.pkt.map<void*>(), buf.data() + pos + e.txn, e.pkt);
            s.pkt.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            sw.emplace(e.name, std::move(s));
            pos += e.txn + e.pkt;
        }
    }

    bool has(const std::string& name) const { return sw.count(name) != 0; }

    /// \brief one switch as a run, not started
    xrt::run make_run(const std::string& name) {
        auto it = sw.find(name);
        if (it == sw.end()) throw std::runtime_error("cohere_asr: no switch " + name);
        xrt::run r(*it->second.kernel);
        r.set_arg(0, 3);
        r.set_arg(1, 0);
        r.set_arg(2, 0);
        r.set_arg(it->second.arg, it->second.pkt);
        return r;
    }
};
#endif

}  // namespace cohere_asr_launch
