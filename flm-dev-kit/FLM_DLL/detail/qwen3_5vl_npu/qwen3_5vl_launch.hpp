// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
#pragma once
/// @file qwen3_5vl_launch.hpp
/// @brief aie2p-launchlib control-packet warm switches for the Qwen3.5 prefill: conv1d, the gated delta net and
///        gated attention run in the hardware context of the prompt matmul xclbin (mm_rtm2_glu), so the array
///        switches app inside one context (about 0.1 ms) instead of between two contexts (about 2.6 ms each, 88 per
///        prompt on the 4B).
///
///        The switches are built offline by aie2p-launchlib (flm-dev-kit/FLM_Xclbin/Qwen3_5/prefill_switches) from
///        the kernels' own configuration: per switch K its instruction stream (K.txn) and control packets (K.pkt);
///        XRT argument 3 + packet_arg takes the packet buffer. They ship as ONE file,
///        xclbins/<model>/qwen3_5.switches:
///            "Q35SW1\n", then per switch a line "K <packet_arg> <txn bytes> <pkt bytes>\n", a line
///            "END\n", then the blobs in that order (K.txn, K.pkt, next switch, ...).
///        A directory of the loose files (K.txn, K.pkt, switches.txt) loads too (rig).
///
///        Contract: the array is mm's whenever the engine is not inside a window; a window switches to one guest
///        or more, runs them, and switches back to mm, all in one submission. Needs the xclbins the switches were
///        built with (the mm xclbin is the package's base); nothing checks that, as for every dev-kit artifact.
///        On by default when the model's xclbin folder has qwen3_5.switches and the prefill matmul is
///        mm_rtm2_glu; QWEN35_NO_SWITCH=1 turns it off, QWEN35_SWITCH_DIR=<dir> loads a directory instead.
///        Without it conv.xclbin, GateDeltaNet_prefill.xclbin and attn.xclbin keep their own contexts.
///
///        The vision encoder (qwen3_5vl_image.cpp) has a second instance, switches cold_mm, mm_then_attn and
///        attn_then_mm for vision_mm.xclbin and vision_attn.xclbin (FLM_Xclbin/Qwen3_5/vision_switches), file
///        qwen3_5_vision.switches, environment QWEN35_VISION_NO_SWITCH / QWEN35_VISION_SWITCH_DIR.
///
///        The decode (qwen3_5vl_npu.cpp) has a third, switches cold_layer, layer_then_lm and lm_then_layer for
///        layer.xclbin and lm_head_q4k.xclbin (FLM_Xclbin/Qwen3_5/decode_switches), file qwen3_5_decode.switches,
///        environment QWEN35_DECODE_NO_SWITCH / QWEN35_DECODE_SWITCH_DIR: the array is the layer's outside a window,
///        and each token's lm_head is one window built once (build()) and executed again.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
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

#if defined(FLM_USE_HRX)
#include "hrx_cpp/hrx_cpp.hpp"
#else
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <aiebu/aiebu.h>
#endif

// wait_for_completion(): backend-neutral terminal-state check. On XRT builds this header is not reached through
// hrx_cpp.hpp, so include it directly for the qualified call in window() below.
#include "npu_utils/runtime_wait.hpp"

/// @brief the array to this process for a prefill on the switches (the same lock as the d3 and Inkling2 engines',
///        so they exclude each other). Warm switches rely on the array staying as the last launch left it, and
///        another process's context (a second FLM server on the same NPU) takes it at any command boundary: the
///        device hangs for every client until the commands time out. So a pass takes a system-wide lock (flock on
///        a file in the temp directory, a named mutex on Windows) from its first layer to its last; every window
///        starts from cold_mm. A lock that cannot be made leaves the pass unlocked.
class qwen3_5vl_array_lock {
#if defined(_WIN32)
    HANDLE h = nullptr;
#else
    int fd = -1;
#endif
public:
    explicit qwen3_5vl_array_lock(bool on) {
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
    ~qwen3_5vl_array_lock() {
#if defined(_WIN32)
        if (h) { ReleaseMutex(h); CloseHandle(h); }
#else
        if (fd >= 0) close(fd);   // closing drops the lock
#endif
    }
    qwen3_5vl_array_lock(const qwen3_5vl_array_lock&) = delete;
    qwen3_5vl_array_lock& operator=(const qwen3_5vl_array_lock&) = delete;
};

struct qwen3_5vl_launch {
    bool ready = false;
    /// @brief the switches to load: the cold one (mm's own state), and to and from each guest
    std::vector<std::string> names = {"cold_mm", "mm_then_conv", "conv_then_gdn", "gdn_then_mm",
                                      "mm_then_attn", "attn_then_mm"};
    /// @brief switches loaded when the file has them (see has()), not required
    std::vector<std::string> optional;
    /// @brief prefix of the instance's environment switches: <env>_NO_SWITCH, <env>_SWITCH_DIR
    std::string env = "QWEN35";

    qwen3_5vl_launch() = default;
    qwen3_5vl_launch(std::vector<std::string> n, std::string e) : names(std::move(n)), env(std::move(e)) {}

#if defined(FLM_USE_HRX)
    using dev_t = hrx::device;
    using ctx_t = hrx::hw_context;
    using run_t = hrx::run;
    using runlist_t = hrx::runlist;

    struct Sw {
        hrx::executable_owner exe;
        std::unique_ptr<hrx::ext::bo> pkt;
        int arg = 0;
    };
#else
    using dev_t = xrt::device;
    using ctx_t = xrt::hw_context;
    using run_t = xrt::run;
    using runlist_t = xrt::runlist;

    struct Sw {
        std::unique_ptr<xrt::elf> elf;
        std::unique_ptr<xrt::module> mod;
        std::unique_ptr<xrt::ext::kernel> kernel;
        xrt::bo pkt;
        int arg = 0;
        std::vector<uint32_t> raw_txn;
    };
#endif
    std::map<std::string, Sw> sw;
#if !defined(FLM_USE_HRX)
    const std::vector<uint32_t>& raw_txn(const std::string& name) const { return sw.at(name).raw_txn; }
#endif

    /// @brief one hop of a window: the switch into a guest, then the guest's runs (to null: no switch, runs of the
    ///        app the array is in, e.g. mm right after cold_mm)
    struct hop {
        const char* to;
        std::vector<run_t> runs;
    };

    static std::vector<char> _read(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("qwen3_5vl_launch: cannot read " + path);
        return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }

#if defined(FLM_USE_HRX)
    // HRX's host patch-table builder (direct_command_buffer_planning.c) records
    // one BD patch site per BLOCKWRITE at its start address. aie2p-launchlib
    // emits multi-BD BLOCKWRITEs (e.g. 6 contiguous 32-byte BDs at 0x1d140)
    // followed by per-BD DDR_PATCH ops. Splitting any multi-BD BLOCKWRITE in
    // the Shim DMA BD register range (0x1d000..0x1d1ff) into 32-byte
    // BLOCKWRITEs is semantically identical and lets every DDR_PATCH match.
    static std::vector<uint8_t> _split_multi_bd_blockwrites(const char* txn, size_t txn_size) {
        std::vector<uint8_t> out;
        if (txn_size < 16) {
            out.assign(reinterpret_cast<const uint8_t*>(txn),
                       reinterpret_cast<const uint8_t*>(txn) + txn_size);
            return out;
        }
        auto rd32 = [](const uint8_t* p) -> uint32_t {
            uint32_t v = 0;
            std::memcpy(&v, p, 4);
            return v;
        };
        auto wr32 = [](uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); };
        const uint8_t* b = reinterpret_cast<const uint8_t*>(txn);
        const uint32_t op_count = rd32(b + 8);
        out.reserve(txn_size + 4096);
        out.insert(out.end(), b, b + 16);
        uint32_t new_ops = 0;
        size_t off = 16;
        for (uint32_t i = 0; i < op_count && off < txn_size; ++i) {
            const uint8_t op = b[off];
            uint32_t sz = 4;
            if (op == 0 && off + 24 <= txn_size) sz = rd32(b + off + 20);
            else if (op == 1 && off + 16 <= txn_size) sz = rd32(b + off + 12);
            else if ((op == 3 || op == 4) && off + 28 <= txn_size) sz = rd32(b + off + 24);
            else if (op == 8 || op == 10) sz = 16;
            else if (op == 11) sz = 8;
            else if (op == 12) sz = 12;
            else if (op == 13) sz = 4;
            else if (op >= 128 && off + 8 <= txn_size) sz = rd32(b + off + 4);
            if (sz == 0 || off + sz > txn_size) {
                out.assign(b, b + txn_size);
                return out;
            }
            const uint32_t reg = (op == 1 && sz >= 16) ? rd32(b + off + 8) : 0;
            const uint32_t reg_low = reg & 0xFFFFFu;
            const uint32_t payload = (op == 1 && sz > 16) ? (sz - 16) : 0;
            if (op == 1 && sz < 28 && payload > 0 && (payload % 4 == 0)) {
                // HRX rejects BLOCKWRITE with op_size < 28; lower 1-2 word BLOCKWRITE to WRITE32 (24B each).
                const uint32_t nw = payload / 4;
                for (uint32_t j = 0; j < nw; ++j) {
                    const size_t pos = out.size();
                    out.resize(pos + 24);
                    wr32(out.data() + pos + 0, 0);
                    wr32(out.data() + pos + 4, 0);
                    wr32(out.data() + pos + 8, reg + j * 4);
                    wr32(out.data() + pos + 12, 0);
                    wr32(out.data() + pos + 16, rd32(b + off + 16 + j * 4));
                    wr32(out.data() + pos + 20, 24);
                    ++new_ops;
                }
            } else if (op == 1 && payload > 32 && (payload % 32 == 0) &&
                reg_low >= 0x1d000u && reg_low < 0x1d200u) {
                const uint32_t nbd = payload / 32;
                for (uint32_t j = 0; j < nbd; ++j) {
                    const size_t pos = out.size();
                    out.resize(pos + 48);
                    std::memcpy(out.data() + pos, b + off, 8);
                    wr32(out.data() + pos + 8, reg + j * 32);
                    wr32(out.data() + pos + 12, 48);
                    std::memcpy(out.data() + pos + 16, b + off + 16 + j * 32, 32);
                    ++new_ops;
                }
            } else {
                out.insert(out.end(), b + off, b + off + sz);
                ++new_ops;
            }
            off += sz;
        }
        wr32(out.data() + 8, new_ops);
        wr32(out.data() + 12, static_cast<uint32_t>(out.size()));
        return out;
    }
#endif

    /// @brief one switch: instruction stream + packet BO in the mm context
    void _add(const std::string& name, int arg, const char* txn, size_t txn_size, const char* pkt, size_t pkt_size,
              dev_t* dev, ctx_t* ctx, const std::string& kernel_name) {
        if (std::find(names.begin(), names.end(), name) == names.end()
            && std::find(optional.begin(), optional.end(), name) == optional.end()) return;
#if defined(FLM_USE_HRX)
        (void)kernel_name;
        if (!ctx || ctx->xclbin_bytes().empty())
            throw std::runtime_error("qwen3_5vl_launch: missing xclbin bytes for " + name);
        if (txn_size % sizeof(uint32_t) != 0)
            throw std::runtime_error("qwen3_5vl_launch: unaligned txn size for " + name);
        const std::vector<uint8_t> split_txn = _split_multi_bd_blockwrites(txn, txn_size);
        uint32_t ord = 0;
        hrx_executable_t exe = hrx::build_executable(
            ctx->xclbin_bytes(),
            reinterpret_cast<const uint32_t*>(split_txn.data()),
            split_txn.size() / sizeof(uint32_t),
            &ord);
        if (!exe) throw std::runtime_error("qwen3_5vl_launch: hrx::build_executable failed on " + name);
        Sw s;
        s.exe.replace(exe, 0, ord);
        s.arg = arg;
        s.pkt = std::make_unique<hrx::ext::bo>(*dev, std::max<size_t>(pkt_size, 4));
        if (pkt_size > 0) std::memcpy(s.pkt->map<void*>(), pkt, pkt_size);
        s.pkt->flush();
        sw.emplace(name, std::move(s));
#else
        void* elf_buf = nullptr;
        const int elf_size = aiebu_assembler_get_elf(aiebu_assembler_buffer_type_blob_instr_transaction, txn, txn_size,
                                                     nullptr, 0, &elf_buf, nullptr, 0, "", "", nullptr, 0);
        if (elf_size <= 0 || !elf_buf) throw std::runtime_error("qwen3_5vl_launch: aiebu failed on " + name);
        Sw s;
        s.elf = std::make_unique<xrt::elf>((char*)elf_buf, (size_t)elf_size);
        free(elf_buf);
        s.mod = std::make_unique<xrt::module>(*s.elf);
        s.kernel = std::make_unique<xrt::ext::kernel>(*ctx, *s.mod, kernel_name);
        s.arg = 3 + arg;
        s.pkt = xrt::bo(*dev, std::max<size_t>(pkt_size, 4), XRT_BO_FLAGS_HOST_ONLY, s.kernel->group_id(s.arg));
        std::memcpy(s.pkt.map<void*>(), pkt, pkt_size);
        s.pkt.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        if (txn_size >= 16 && (txn_size % 4) == 0) {
            s.raw_txn.resize(txn_size / 4);
            std::memcpy(s.raw_txn.data(), txn, txn_size);
        }
        sw.emplace(name, std::move(s));
#endif
    }

    void _finish(const std::string& from) {
        for (const std::string& n : names)
            if (!sw.count(n)) throw std::runtime_error("qwen3_5vl_launch: missing switch " + n + " in " + from);
        ready = true;
    }

    /// @brief load the switches of a directory (K.txn, K.pkt, switches.txt) for the mm app manager's context
    ///        (throws on any failure)
    void load(const std::string& dir, dev_t* dev, ctx_t* ctx, const std::string& kernel_name) {
        std::ifstream meta(dir + "/switches.txt");
        if (!meta) throw std::runtime_error("qwen3_5vl_launch: no switches.txt in " + dir);
        for (std::string line; std::getline(meta, line);) {
            std::istringstream is(line);
            std::string name, key;
            int arg = -1;
            is >> name >> key >> arg;
            if (name.empty() || key != "packet_arg" || arg < 0) continue;
            const std::vector<char> txn = _read(dir + "/" + name + ".txn");
            const std::vector<char> pkt = _read(dir + "/" + name + ".pkt");
            _add(name, arg, txn.data(), txn.size(), pkt.data(), pkt.size(), dev, ctx, kernel_name);
        }
        _finish(dir);
    }

    /// @brief load the packed switches file (see the top) for the mm app manager's context (throws on any failure)
    void load_file(const std::string& path, dev_t* dev, ctx_t* ctx, const std::string& kernel_name) {
        const std::vector<char> buf = _read(path);
        const std::string where = path + ": ";
        size_t pos = 0;
        auto next_line = [&]() {
            const char* nl = (const char*)std::memchr(buf.data() + pos, '\n', buf.size() - pos);
            if (!nl) throw std::runtime_error("qwen3_5vl_launch: " + where + "truncated header");
            std::string l(buf.data() + pos, nl - (buf.data() + pos));
            pos = (size_t)(nl - buf.data()) + 1;
            return l;
        };
        if (next_line() != "Q35SW1") throw std::runtime_error("qwen3_5vl_launch: " + where + "not a Q35SW1 file");
        struct Ent { std::string name; int arg; size_t txn, pkt; };
        std::vector<Ent> ents;
        for (std::string l = next_line(); l != "END"; l = next_line()) {
            std::istringstream is(l);
            Ent e{};
            if (!(is >> e.name >> e.arg >> e.txn >> e.pkt) || e.arg < 0)
                throw std::runtime_error("qwen3_5vl_launch: " + where + "bad entry '" + l + "'");
            ents.push_back(e);
        }
        for (const Ent& e : ents) {
            if (e.txn > buf.size() - pos || e.pkt > buf.size() - pos - e.txn)
                throw std::runtime_error("qwen3_5vl_launch: " + where + "truncated data");
            _add(e.name, e.arg, buf.data() + pos, e.txn, buf.data() + pos + e.txn, e.pkt, dev, ctx, kernel_name);
            pos += e.txn + e.pkt;
        }
        _finish(path);
    }

    /// @brief one switch as a run, not started
    run_t make_run(const std::string& name) {
        Sw& s = sw.at(name);
#if defined(FLM_USE_HRX)
        uint32_t ord = 0;
        hrx_executable_t exe = s.exe.acquire(&ord);
        hrx::run r(exe, ord);
        for (int i = 0; i <= s.arg; ++i)
            r.add_binding(s.pkt->handle(), s.pkt->size());
        return r;
#else
        xrt::run r(*s.kernel);
        r.set_arg(0, 3);
        r.set_arg(1, 0);
        r.set_arg(2, 0);
        r.set_arg(s.arg, s.pkt);
        return r;
#endif
    }

    /// @brief the array's turn as ONE submission: cold_mm, then per hop the switch into its guest and the guest's
    ///        runs, then the switch back to mm. Warm switches rely on the array staying as the last launch left
    ///        it; a runlist goes to the device as one chain. cold_mm first, every time: the window then starts from
    ///        mm's own state whatever ran on the array since the last one (it sets the lanes the control packets
    ///        rely on).
    template <class Mgr>
    void window(Mgr* mgr, std::vector<hop>& hops, const char* back, bool cold = true,
                const char* what = "control-packet window") {
        // keep the runlist named so wait_for_completion can observe its state: hrx::runlist::wait() returns an error
        // state instead of throwing, so a dropped result would let a failed window go unnoticed on HRX
        runlist_t rl = submit(mgr, hops, back, cold);
        flm::npu::wait_for_completion(rl, what);
    }

    /// @brief window() without the wait: the submitted runlist, for the caller to wait on
    template <class Mgr>
    runlist_t submit(Mgr* mgr, std::vector<hop>& hops, const char* back, bool cold = true) {
        runlist_t rl = build(mgr, hops, back, cold);
        rl.execute();
        return rl;
    }

    /// @brief the window's runlist, not started; one whose runs keep their arguments can be executed again.
    ///        cold false (profiling only): no cold_mm, the array must still be in mm from the previous window
    template <class Mgr>
    runlist_t build(Mgr* mgr, std::vector<hop>& hops, const char* back, bool cold = true) {
        runlist_t rl = mgr->create_runlist();
        if (cold) rl.add(make_run(names[0]));
        for (hop& h : hops) {
            if (h.to) rl.add(make_run(h.to));
            for (run_t& r : h.runs) rl.add(r);
        }
        if (back) rl.add(make_run(back));   // null: the window stays in mm
        return rl;
    }

    /// @brief whether a switch (one of names or optional) is loaded
    bool has(const std::string& name) const {
        return ready && sw.count(name) > 0;
    }

    /// @brief load the switches for the mm app manager's context: <env>_SWITCH_DIR (a directory, rig), else
    ///        `file`, unless <env>_NO_SWITCH=1. A failure is logged and leaves every kernel in its own context.
    template <class Mgr>
    bool ensure(Mgr* gemm, const std::string& file) {
        const char* off = std::getenv((env + "_NO_SWITCH").c_str());
        if (!gemm || (off && off[0] == '1')) return false;
        const char* sw_dir = std::getenv((env + "_SWITCH_DIR").c_str());
        const bool dir = sw_dir && sw_dir[0];
        if (!dir && (file.empty() || !std::ifstream(file).good())) return false;
        try {
            if (dir) load(sw_dir, gemm->get_device(), gemm->get_context(), gemm->get_kernel_name());
            else load_file(file, gemm->get_device(), gemm->get_context(), gemm->get_kernel_name());
        } catch (const std::exception& e) {
            sw.clear();
            ready = false;
            header_print("qwen3.5", env << " control-packet switches off: " << e.what());
        }
        return ready;
    }
};
