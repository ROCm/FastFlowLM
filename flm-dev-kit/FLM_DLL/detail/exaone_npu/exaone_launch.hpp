// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
#pragma once
/// \file exaone_launch.hpp
/// \brief aie2p-launchlib control-packet warm switches for the prompt prefill: the attention kernel runs in the hardware
///        context of dequant_mm.xclbin, so the array switches app inside one context (about 0.1 ms) instead of between
///        two contexts (~2.5 ms each way, per layer).
///
///        The switches are built offline by aie2p-launchlib (flm-dev-kit/FLM_Xclbin/EXAONE3_5/prefill_switches) from
///        the kernels' own configuration: per kernel K its instruction stream and control packets; XRT argument
///        3 + packet_arg takes the packet buffer (HRX: binding slot packet_arg). They ship as ONE file, xclbins/MODEL_DIR/exaone.switches:
///            "Q35SW1\n", then per kernel a line "K <packet_arg> <txn bytes> <pkt bytes>\n", a line "END\n", then the
///            blobs in that order (K.txn, K.pkt, next kernel, ...).
///        Kernels used: cold_mm, mm_then_attn, attn_then_mm.
///
///        Contract: the array is the matmul's whenever the prefill is not inside an attention call; a call switches to
///        attention, runs, and switches back, all in one submission (window), which starts from cold_mm whatever ran on
///        the array before. Needs the xclbins the switches were built with; nothing checks that, as for every dev-kit
///        artifact. EXAONE_NO_SWITCH=1 turns it off (attention then uses attn.xclbin's own context).
///
///        XRT submits the switches and the attention run as one xrt::runlist in the matmul's xrt::hw_context. HRX has no
///        context object to share: the window is one executable on the matmul's xclbin with four entry points, cold_mm
///        (CONTEXT_MODE_CREATE) and the two switches and the attention stream (CONTEXT_MODE_REUSE).
///        A copy of Qwen3-ASR's launcher under its own namespace: engines share no inline headers.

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

#include "npu_utils/runtime_wait.hpp"

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(FLM_USE_HRX)
#include <array>
#include <utility>

#include "npu_utils/npu_utils.hpp"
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

namespace exaone_launch {

/// \brief the array to this process for one window: another process on the switches (the same lock as d3 and the other
///        switch users) must not run its window in between. flock on a file in the temp directory, a named mutex on
///        Windows; a lock that cannot be made leaves the window unlocked.
class array_lock {
#if defined(_WIN32)
    HANDLE h = nullptr;
#else
    int fd = -1;
#endif
public:
    array_lock() {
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

inline std::vector<char> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

/// one kernel of the packed switches file; txn and pkt point into the file's bytes
struct entry {
    std::string name;
    int arg = 0;
    const char* txn = nullptr;
    size_t txn_size = 0;
    const char* pkt = nullptr;
    size_t pkt_size = 0;
};

/// \brief the entries of a packed switches file (see the top); throws unless all three switches are there
inline std::vector<entry> parse(const std::vector<char>& buf, const std::string& path) {
    const std::string where = path + ": ";
    size_t pos = 0;
    auto next_line = [&]() {
        const char* nl = (const char*)std::memchr(buf.data() + pos, '\n', buf.size() - pos);
        if (!nl) throw std::runtime_error(where + "truncated header");
        std::string l(buf.data() + pos, nl - (buf.data() + pos));
        pos = (size_t)(nl - buf.data()) + 1;
        return l;
    };
    if (next_line() != "Q35SW1") throw std::runtime_error(where + "not a Q35SW1 file");
    std::vector<entry> ents;
    for (std::string l = next_line(); l != "END"; l = next_line()) {
        std::istringstream is(l);
        entry e;
        if (!(is >> e.name >> e.arg >> e.txn_size >> e.pkt_size) || e.arg < 0)
            throw std::runtime_error(where + "bad entry '" + l + "'");
        ents.push_back(e);
    }
    for (entry& e : ents) {
        if (e.txn_size > buf.size() - pos || e.pkt_size > buf.size() - pos - e.txn_size)
            throw std::runtime_error(where + "truncated data");
        e.txn = buf.data() + pos;
        e.pkt = e.txn + e.txn_size;
        pos += e.txn_size + e.pkt_size;
    }
    for (const char* n : {"cold_mm", "mm_then_attn", "attn_then_mm"})
        if (std::none_of(ents.begin(), ents.end(), [&](const entry& e) { return e.name == n; }))
            throw std::runtime_error(where + "missing switch " + n);
    return ents;
}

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

    /// \brief one switch: aiebu ELF of the instruction stream, an ext kernel in the matmul context, the packet BO
    void add(const std::string& name, int arg, const char* txn, size_t txn_size, const char* pkt, size_t pkt_size,
             xrt::device* dev, xrt::hw_context* ctx, const std::string& kernel_name) {
        if (name != "cold_mm" && name != "mm_then_attn" && name != "attn_then_mm") return;
        void* elf_buf = nullptr;
        const int elf_size = aiebu_assembler_get_elf(aiebu_assembler_buffer_type_blob_instr_transaction, txn, txn_size,
                                                     nullptr, 0, &elf_buf, nullptr, 0, "", "", nullptr, 0);
        if (elf_size <= 0 || !elf_buf) throw std::runtime_error("aiebu failed on " + name);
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

    /// \brief load the switches of `path` into mgr's hardware context (throws on any failure)
    template <class Mgr>
    void load_file(const std::string& path, Mgr* mgr) {
        const std::vector<char> buf = read_file(path);
        for (const entry& e : parse(buf, path))
            add(e.name, e.arg, e.txn, e.txn_size, e.pkt, e.pkt_size, mgr->get_device(), mgr->get_context(), mgr->get_kernel_name());
    }

    /// \brief one switch as a run, not started
    xrt::run make_run(const std::string& name) {
        Sw& s = sw.at(name);
        xrt::run r(*s.kernel);
        r.set_arg(0, 3);
        r.set_arg(1, 0);
        r.set_arg(2, 0);
        r.set_arg(s.arg, s.pkt);
        return r;
    }

    /// \brief the array's turn as ONE submission: cold_mm, the switch to attention, its runs, the switch back (a runlist
    ///        goes to the device as one chain, so no other context takes the array between two of them)
    template <class Mgr>
    void window(Mgr* mgr, std::vector<xrt::run>& guest) {
        array_lock lock;
        std::unique_ptr<xrt::runlist> rl;
        try {
            rl = std::make_unique<xrt::runlist>(mgr->create_runlist());
            rl->add(make_run("cold_mm"));
            rl->add(make_run("mm_then_attn"));
            for (xrt::run& g : guest) rl->add(g);
            rl->add(make_run("attn_then_mm"));
            rl->execute();
            flm::npu::wait_for_completion(*rl, "exaone switched attention");
        } catch (const std::exception& e) {
            // freeing a runlist that is still running aborts the process: keep it instead
            if (rl) {
                try {
                    const auto st = flm::npu::to_ert_cmd_state(rl->state());
                    if (st != flm::npu::ErtCmdState::New && st != flm::npu::ErtCmdState::Queued &&
                        st != flm::npu::ErtCmdState::Running && st != flm::npu::ErtCmdState::Submitted)
                        rl.reset();
                } catch (...) {
                }
                (void)rl.release();
            }
            throw std::runtime_error(std::string("exaone switched attention failed: ") + e.what());
        }
    }
};

#else
/// \brief HRX takes a DDR patch only right after the block write of its buffer descriptor, and the switch streams write
///        several descriptors in one block and patch them afterwards: the same writes, rewritten as one block per
///        descriptor, each followed by its patch.
inline std::vector<char> block_per_patch(const char* txn, size_t size) {
    constexpr size_t HEADER = 16, BD = 32;
    constexpr uint8_t WRITE = 0, BLOCKWRITE = 1, MASKWRITE = 3, DDR_PATCH = 129;
    auto fail = []() { throw std::runtime_error("switch stream: not a transaction this loader reads"); };
    auto u32 = [&](size_t at) {
        if (at + 4 > size) fail();
        uint32_t v;
        std::memcpy(&v, txn + at, 4);
        return v;
    };
    auto op_at = [&](size_t at) { return at < size ? (uint8_t)txn[at] : (uint8_t)255; };
    auto op_size = [&](size_t at) {
        const uint8_t op = op_at(at);
        const size_t n = u32(at + (op == WRITE ? 20 : op == MASKWRITE ? 24 : op == BLOCKWRITE ? 12 : 4));
        if (n < 8 || n > size - at) fail();
        return n;
    };
    std::vector<char> out(txn, txn + std::min(size, HEADER));
    const uint32_t ops = u32(8);
    uint32_t written = 0;
    size_t at = HEADER;
    for (uint32_t i = 0; i < ops; i++) {
        const size_t n = op_size(at);
        std::vector<size_t> patches;   // of this block write
        if (op_at(at) == BLOCKWRITE) {
            const uint32_t reg = u32(at + 8);
            for (size_t p = at + n; i + 1 + patches.size() < ops && op_at(p) == DDR_PATCH; p += op_size(p)) {
                const uint32_t target = u32(p + 24);
                if (target < reg || target - reg >= n - HEADER) break;
                patches.push_back(p);
            }
        }
        if (patches.empty()) {
            out.insert(out.end(), txn + at, txn + at + n);
            written++;
            at += n;
            continue;
        }
        const uint32_t reg = u32(at + 8);
        for (size_t from = 0; from < n - HEADER; from += BD) {
            const size_t bytes = std::min(BD, n - HEADER - from);
            char head[HEADER];
            std::memcpy(head, txn + at, HEADER);
            const uint32_t at_reg = reg + (uint32_t)from, total = (uint32_t)(HEADER + bytes);
            std::memcpy(head + 8, &at_reg, 4);
            std::memcpy(head + 12, &total, 4);
            out.insert(out.end(), head, head + HEADER);
            out.insert(out.end(), txn + at + HEADER + from, txn + at + HEADER + from + bytes);
            written++;
            for (size_t p : patches)
                if (const uint32_t target = u32(p + 24); target >= at_reg && target < at_reg + bytes) {
                    out.insert(out.end(), txn + p, txn + p + op_size(p));
                    written++;
                }
        }
        at += n;
        for (size_t p : patches) at += op_size(p);
        i += (uint32_t)patches.size();
    }
    const uint32_t total = (uint32_t)out.size();
    std::memcpy(out.data() + 8, &written, 4);
    std::memcpy(out.data() + 12, &total, 4);
    return out;
}

struct switches {
    static constexpr int ENTRIES = 4, ATTENTION = 2;
    /// the window's entry points in dispatch order
    static constexpr const char* NAMES[ENTRIES] = {"cold_mm", "mm_then_attn", "attention", "attn_then_mm"};
    struct Sw {
        std::vector<char> txn;
        std::unique_ptr<hrx::ext::bo> pkt;
        int arg = 0;
    };
    std::array<Sw, ENTRIES> sw;   ///< sw[ATTENTION] stays empty: that stream is the caller's
    std::vector<uint8_t> xclbin;
    hrx::executable_owner exe;    ///< the window of one attention stream
    std::array<uint32_t, ENTRIES> ord{};

    template <class Mgr>
    void load_file(const std::string& path, Mgr* mgr) {
        const std::vector<char> buf = read_file(path);
        for (const entry& e : parse(buf, path)) {
            const auto at = std::find(NAMES, NAMES + ENTRIES, e.name);
            if (at == NAMES + ENTRIES || at == NAMES + ATTENTION) continue;
            Sw& s = sw[at - NAMES];
            s.txn = block_per_patch(e.txn, e.txn_size);
            s.arg = e.arg;
            s.pkt = std::make_unique<hrx::ext::bo>(hrx::device{}, std::max<size_t>(e.pkt_size, 4));
            std::memcpy(s.pkt->template map<void*>(), e.pkt, e.pkt_size);
            s.pkt->flush();
        }
        xclbin = hrx::xclbin(mgr->get_xclbin_name()).bytes();
    }

    /// \brief the executable of the window around this attention stream
    hrx_executable_t build(const uint32_t* att, size_t att_words) {
        std::array<hrx_amdxdna_executable_run_t, ENTRIES> runs;
        std::array<hrx_amdxdna_executable_entry_point_t, ENTRIES> points;
        for (int i = 0; i < ENTRIES; i++) {
            runs[i] = hrx_amdxdna_executable_run_default();
            runs[i].transaction = i == ATTENTION
                ? hrx_const_byte_span_t{reinterpret_cast<const uint8_t*>(att), att_words * sizeof(uint32_t)}
                : hrx_const_byte_span_t{reinterpret_cast<const uint8_t*>(sw[i].txn.data()), sw[i].txn.size()};
            points[i] = hrx_amdxdna_executable_entry_point_default();
            points[i].name = {NAMES[i], std::strlen(NAMES[i])};
            points[i].context_mode = i == 0 ? HRX_AMDXDNA_CONTEXT_MODE_CREATE : HRX_AMDXDNA_CONTEXT_MODE_REUSE;
            points[i].runs = &runs[i];
            points[i].run_count = 1;
        }
        const hrx_const_byte_span_t image = {xclbin.data(), xclbin.size()};
        hrx_amdxdna_executable_create_params_t params = hrx_amdxdna_executable_create_params_default();
        params.xclbins = &image;
        params.xclbin_count = 1;
        params.entry_points = points.data();
        params.entry_point_count = points.size();
        hrx_executable_t made = nullptr;
        if (hrx::hrx_report(hrx_amdxdna_executable_create(hrx::rt().dev, &params, &made), "exaone switch window create"))
            return nullptr;
        for (int i = 0; i < ENTRIES; i++)
            if (hrx::hrx_report(hrx_executable_lookup_export_by_name(made, NAMES[i], &ord[i]), "exaone switch window entry")) {
                hrx_executable_release(made);
                return nullptr;
            }
        return made;
    }

    /// \brief one entry of the window as a run, not started
    hrx::run entry_run(int i) { return hrx::run(exe.acquire(nullptr), ord[i]); }

    /// \brief the array's turn as ONE submission, as on XRT. `att` is the attention stream (rebuilt into the
    ///        executable when `revision` changes) and `args` its buffers.
    void window(uint64_t revision, std::pair<uint32_t*, size_t> att, const std::array<bytes*, 3>& args) {
        if (!exe.matches(revision)) {
            exe.reset();
            const hrx_executable_t made = build(att.first, att.second);
            if (!made) throw std::runtime_error("exaone switched attention: cannot build the window executable");
            exe.replace(made, revision, 0);
        }
        array_lock lock;
        hrx::runlist rl;
        for (int i = 0; i < ENTRIES; i++) {
            hrx::run r = entry_run(i);
            if (i == ATTENTION) {
                for (bytes* a : args) r.add_binding(a->bo().handle(), a->bo().size());
            } else {
                // the stream patches binding `arg` only; the slots before it just have to exist
                for (int slot = 0; slot <= sw[i].arg; slot++) r.add_binding(sw[i].pkt->handle(), sw[i].pkt->size());
            }
            rl.add(std::move(r));
        }
        rl.execute();
        flm::npu::wait_for_completion(rl, "exaone switched attention");
    }
};
#endif

/// \brief the switches of `path` for mgr's hardware context, or nullptr (EXAONE_NO_SWITCH=1, no file, or a load failure,
///        with the reason in `why`)
template <class Mgr>
std::unique_ptr<switches> load(Mgr* mgr, const std::string& path, std::string& why) {
    const char* off = std::getenv("EXAONE_NO_SWITCH");
    if (off && off[0] == '1') { why = "EXAONE_NO_SWITCH"; return nullptr; }
    {
        std::ifstream probe(path, std::ios::binary);
        if (!probe) { why = "no " + path; return nullptr; }
    }
    try {
        auto s = std::make_unique<switches>();
        s->load_file(path, mgr);
        return s;
    } catch (const std::exception& e) {
        why = e.what();
        return nullptr;
    }
}

}  // namespace exaone_launch
