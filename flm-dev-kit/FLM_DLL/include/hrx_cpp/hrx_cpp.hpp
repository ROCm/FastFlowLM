// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file hrx_cpp.hpp
/// \brief Minimal C++ `namespace hrx` providing the device/buffer/kernel/run
///        API that FastFlowLM uses, implemented directly on top of libhrx
///        (hrx_runtime.h).
///
/// NPU control code goes straight from npu_sequence::dump() into an HRX XADX
/// "direct executable"; there is no separate assembler step.
///
/// Coherence model: this amdxdna device is a single HOST_ONLY heap (cached
/// host DRAM the NPU can snoop). Buffers are allocated HOST_VISIBLE |
/// HOST_CACHED | DEVICE_VISIBLE (0x1A), mapped once (persistent). The heap
/// is not HOST_COHERENT, so FastFlowLM's sync_to_device()/sync_from_device()
/// map to hrx_buffer_flush_range()/hrx_buffer_invalidate_range(). Dispatch is
/// hrx_stream_dispatch() + hrx_stream_synchronize().
#pragma once

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <algorithm>
#include <utility>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "hrx_amdxdna.h"
#include "hrx_runtime.h"
#include "npu_utils/runtime_wait.hpp"

// ---- ert_cmd_state: command states that FLM's npu_utils returns/maps.
#ifndef FLM_ERT_CMD_STATE_DEFINED
#define FLM_ERT_CMD_STATE_DEFINED
enum ert_cmd_state {
    ERT_CMD_STATE_NEW = 1,
    ERT_CMD_STATE_QUEUED = 2,
    ERT_CMD_STATE_RUNNING = 3,
    ERT_CMD_STATE_COMPLETED = 4,
    ERT_CMD_STATE_ERROR = 5,
    ERT_CMD_STATE_ABORT = 6,
    ERT_CMD_STATE_SUBMITTED = 7,
    ERT_CMD_STATE_TIMEOUT = 8,
    ERT_CMD_STATE_NORESPONSE = 9,
    ERT_CMD_STATE_SKERROR = 10,
    ERT_CMD_STATE_SKCRASHED = 11,
    ERT_CMD_STATE_MAX = 12,
};
#endif

namespace hrx {

// ---------------------------------------------------------------------------
// Process-wide HRX runtime (one device + one stream), lazily initialized.
// ---------------------------------------------------------------------------
class Runtime {
public:
    static Runtime& get() {
        static Runtime r;
        return r;
    }
    hrx_device_t dev = nullptr;
    hrx_stream_t stream = nullptr;
    bool ok = false;

    void ensure() {
        if (ok) return;
        // Assign device/stream only after both succeed. A failed stream_create
        // used to leave `dev` non-null with `ok == false`, and `if (dev) return`
        // then wedged every later call.
        hrx_device_t d = nullptr;
        hrx_stream_t s = nullptr;
        hrx_status_t init_status = hrx_gpu_initialize(0);
        const bool initialized =
            hrx_status_is_ok(init_status) ||
            hrx_status_code(init_status) == HRX_STATUS_ALREADY_EXISTS;
        hrx_status_ignore(init_status);
        if (initialized &&
            hrx_status_is_ok(hrx_gpu_device_get(0, &d)) &&
            hrx_status_is_ok(hrx_stream_create(d, 0, &s))) {
            dev = d;
            stream = s;
            ok = true;
            if (std::getenv("HRX_DEBUG"))
                std::fprintf(stderr, "[hrx] device+stream initialized (Runtime@%p)\n",
                             (void*)this);
        } else {
            std::fprintf(stderr, "[hrx] device init FAILED\n");
            ok = false;
            dev = nullptr;
            stream = nullptr;
        }
    }

private:
    Runtime() = default;
};

inline Runtime& rt() {
    Runtime& r = Runtime::get();
    r.ensure();
    return r;
}

// ---------------------------------------------------------------------------
// Phase-tagged device-wait accounting + true device-busy (host<->device profiling).
//
// Every NPU device wait funnels through hrx_stream_wait on the single runtime
// stream (rt().stream). timed_stream_wait() wraps it, measures the host-blocked
// wall time (npu_wait), and accumulates it into the currently-active phase so the
// device (NPU) time of each phase can be separated from host work. In addition a
// device-busy "segment" (note_flush .. note_busy_done) measures the true NPU-busy
// wall so the report can split host time into host_overlap (hidden behind the NPU)
// and npu_idle (reclaimable). Shared process-wide via the same inline-singleton
// (vague linkage) mechanism as rt(); the bench harness sets the phase and reads
// the totals. Near-zero overhead (a couple of steady_clock pairs per dispatch).
//
// NOTE: this block is kept BYTE-IDENTICAL to the flm app's hrx_cpp.hpp copy
// (src/include/hrx_cpp/hrx_cpp.hpp) so the `hrx::ph_accum()` singleton
// (STB_GNU_UNIQUE on ELF; __HRX_PH_ACCUM_PTR env on Windows/PE) resolves to a
// single process-wide PhaseAccum shared by flm.exe and every engine .so. That is
// what lets the harness's set_phase() and this shim's timed waits read/write the
// same accumulator and report a real NPU-vs-host split for the shim HRX engines.
// ---------------------------------------------------------------------------
enum hrx_phase { HRX_PHASE_OTHER = 0, HRX_PHASE_PREFILL = 1, HRX_PHASE_DECODE = 2 };
// Serializes the device-busy segment state (device_running / segment_start).
// Some engines (e.g. the gemma4e family) dispatch/flush from a background
// pipeline thread while the main thread waits, so without this lock two threads
// race the single busy segment and double-count overlapping intervals, yielding
// npu_busy > wall. One shared (STB_GNU_UNIQUE) mutex keeps npu_busy a correct
// union of device-busy wall. Byte-identical in the flm app and engine copies.
// ---------------------------------------------------------------------------
// FLINT_TRACE=<path>: a chrome://tracing / Perfetto timeline of the run.
//
// The per-stage counters (FLINT_TIME_HOST) say how MUCH idle each stage holds;
// they cannot say what the host was doing while the NPU sat idle, because the
// device runs, the host stages, the sequence writer and the submitting thread
// all run at once. This records one finished slice per interval on a named
// track ("NPU", "main", "writer", "submit"), so the overlap reads off directly:
// wherever the NPU track has a gap, the track under it names the host work that
// owns that idle.
//
// Off unless FLINT_TRACE is set; then a slice is a push_back under a mutex (a
// few thousand per forward) and the JSON is written once at exit. One instance
// per process, shared by the flm exe and the engine .so exactly as PhaseAccum
// is, so device slices recorded in the shim and host slices recorded in the
// engine share one clock and one file.
// ---------------------------------------------------------------------------
struct TraceSlice {
    double ts_us, dur_us;
    const char* track;
    std::string name;
};
struct Tracer {
    bool on = false;
    bool dumped = false;
    std::string path;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    std::mutex mu;
    std::vector<TraceSlice> slices;

    /// \brief record a finished interval on `track`; nothing when tracing is off.
    ///        The literal-name overload builds no string unless tracing is on, so
    ///        call sites on the dispatch path cost one predictable branch.
    void slice(const char* track, const char* name,
               std::chrono::steady_clock::time_point b,
               std::chrono::steady_clock::time_point e) {
        if (!on) return;
        emit(track, name, b, e);
    }
    void slice(const char* track, std::string name,
               std::chrono::steady_clock::time_point b,
               std::chrono::steady_clock::time_point e) {
        if (!on) return;
        emit(track, std::move(name), b, e);
    }

    void emit(const char* track, std::string name,
              std::chrono::steady_clock::time_point b,
              std::chrono::steady_clock::time_point e) {
        TraceSlice s{std::chrono::duration<double, std::micro>(b - t0).count(),
                     std::chrono::duration<double, std::micro>(e - b).count(), track, std::move(name)};
        std::lock_guard<std::mutex> lk(mu);
        slices.push_back(std::move(s));
    }
    /// \brief write the trace once. Each track becomes a thread of one process,
    ///        in the order the tracks were first seen.
    void dump() {
        std::lock_guard<std::mutex> lk(mu);
        if (!on || dumped) return;
        dumped = true;
        FILE* f = std::fopen(path.c_str(), "w");
        if (!f) {
            std::fprintf(stderr, "[flint trace] cannot write %s\n", path.c_str());
            return;
        }
        std::vector<const char*> tracks;
        auto tid_of = [&](const char* t) {
            for (size_t i = 0; i < tracks.size(); i++)
                if (std::strcmp(tracks[i], t) == 0) return (int)i;
            tracks.push_back(t);
            return (int)tracks.size() - 1;
        };
        for (const TraceSlice& s : slices) tid_of(s.track);
        std::fprintf(f, "{\"traceEvents\":[\n");
        for (size_t i = 0; i < tracks.size(); i++)
            std::fprintf(f,
                         "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":%zu,"
                         "\"args\":{\"name\":\"%s\"}},\n",
                         i, tracks[i]);
        for (size_t i = 0; i < slices.size(); i++) {
            const TraceSlice& s = slices[i];
            std::fprintf(f,
                         "{\"name\":\"%s\",\"cat\":\"flint\",\"ph\":\"X\",\"pid\":1,\"tid\":%d,"
                         "\"ts\":%.3f,\"dur\":%.3f}%s\n",
                         s.name.c_str(), tid_of(s.track), s.ts_us, s.dur_us,
                         i + 1 == slices.size() ? "" : ",");
        }
        std::fprintf(f, "]}\n");
        std::fclose(f);
        std::fprintf(stderr, "[flint trace] %zu slices -> %s\n", slices.size(), path.c_str());
    }
};
#if defined(_WIN32)
extern "C" __declspec(dllimport) unsigned long __stdcall
    GetEnvironmentVariableA(const char*, char*, unsigned long);
extern "C" __declspec(dllimport) int __stdcall
    SetEnvironmentVariableA(const char*, const char*);
inline Tracer& tracer() {
    static Tracer& inst = *[]() -> Tracer* {
        char buf[32];
        unsigned long n = GetEnvironmentVariableA("__HRX_TRACER_PTR", buf, (unsigned long)sizeof(buf));
        if (n > 0 && n < sizeof(buf)) {
            unsigned long long v = std::strtoull(buf, nullptr, 16);
            if (v) return reinterpret_cast<Tracer*>((std::uintptr_t)v);
        }
        Tracer* np = new Tracer();
        if (const char* p = std::getenv("FLINT_TRACE")) { np->on = true; np->path = p; }
        std::snprintf(buf, sizeof(buf), "%llx", (unsigned long long)(std::uintptr_t)np);
        SetEnvironmentVariableA("__HRX_TRACER_PTR", buf);
        std::atexit([] { tracer().dump(); });
        return np;
    }();
    return inst;
}
#else
inline Tracer& tracer() {
    // vague linkage (STB_GNU_UNIQUE) gives the exe and every engine .so the same
    // instance, as it does for ph_accum(); heap-allocated so no static destructor
    // can run before the atexit dump.
    static Tracer& inst = *[]() -> Tracer* {
        Tracer* np = new Tracer();
        if (const char* p = std::getenv("FLINT_TRACE")) { np->on = true; np->path = p; }
        std::atexit([] { tracer().dump(); });
        return np;
    }();
    return inst;
}
#endif

inline std::mutex& busy_accum_mu() { static std::mutex m; return m; }
struct PhaseAccum {
    int phase = HRX_PHASE_OTHER;
    double prefill_ms = 0.0, decode_ms = 0.0, other_ms = 0.0;
    long long prefill_n = 0, decode_n = 0, other_n = 0;
    // --- true device-busy (npu_busy) accounting --------------------------------
    // npu_busy = NPU-executing wall, measured on the single in-order runtime
    // stream as the union of [flush-submit, drain-wait-return] intervals. A busy
    // segment OPENS at the first stream flush after the device went idle
    // (note_flush(), called right after hrx_stream_flush submits) and CLOSES when
    // the stream wait that drains it returns (note_busy_done(), from
    // timed_stream_wait). Unlike note()/*_ms -- which times only the host-EXPOSED
    // wait (npu_wait) -- this also counts device time hidden behind concurrent
    // host prep. Per phase the report derives host_overlap = busy - wait and
    // npu_idle (== reclaimable) = wall - busy. These fields are APPENDED at the
    // end of PhaseAccum so the struct prefix (offsets of phase / *_ms / *_n) is
    // unchanged: a module built against the older layout stays binary-compatible
    // with the shared STB_GNU_UNIQUE instance (it simply never touches this tail).
    // Kept byte-identical in the flm app and engine-shim copies.
    double prefill_busy_ms = 0.0, decode_busy_ms = 0.0, other_busy_ms = 0.0;
    bool device_running = false;
    std::chrono::steady_clock::time_point segment_start{};
    // Monotonic running total of device-busy wall (sum of all closed segments,
    // all phases), APPENDED at the very end so the struct prefix is unchanged.
    // Lets an engine snapshot device-busy at two host-code points and attribute
    // the device-busy that overlapped the interval between them (per-stage
    // npu_idle = scope_wall - busy_now_delta). Reusable by any engine for
    // fine-grained host<->device idle attribution; see busy_now() below.
    double total_busy_ms = 0.0;
    // Runs submitted and not yet drained. APPENDED after every field above so the
    // struct prefix stays binary-compatible with the shared singleton.
    int in_flight_ = 0;
    void reset() {
        prefill_ms = decode_ms = other_ms = 0.0;
        prefill_n = decode_n = other_n = 0;
        prefill_busy_ms = decode_busy_ms = other_busy_ms = 0.0;
        total_busy_ms = 0.0;
        device_running = false;
    }
    void note(double ms) {
        if (phase == HRX_PHASE_PREFILL) { prefill_ms += ms; ++prefill_n; }
        else if (phase == HRX_PHASE_DECODE) { decode_ms += ms; ++decode_n; }
        else { other_ms += ms; ++other_n; }
    }
    // Open a device-busy segment at submit time (first flush after an idle gap).
    void note_flush() {
        std::lock_guard<std::mutex> lk(busy_accum_mu());
        if (!device_running) {
            device_running = true;
            segment_start = std::chrono::steady_clock::now();
        }
    }
    // Submit-ahead: with more than one run outstanding the first drain does not mean
    // the device went idle, so the segment has to stay open until the last one lands.
    // Counted, not boolean, because note_flush() coalesces into an open segment.
    void note_submitted() {
        std::lock_guard<std::mutex> lk(busy_accum_mu());
        ++in_flight_;
    }
    bool note_drained_keep_open() {
        std::lock_guard<std::mutex> lk(busy_accum_mu());
        if (in_flight_ > 0) --in_flight_;
        return in_flight_ > 0;
    }
    // Close the current device-busy segment when its draining stream wait returns.
    void note_busy_done() {
        std::lock_guard<std::mutex> lk(busy_accum_mu());
        if (!device_running) return;
        const auto now = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(now - segment_start).count();
        if (phase == HRX_PHASE_PREFILL) prefill_busy_ms += ms;
        else if (phase == HRX_PHASE_DECODE) decode_busy_ms += ms;
        else other_busy_ms += ms;
        total_busy_ms += ms;
        device_running = false;
        // the authoritative device timeline: exactly the interval npu_busy counts
        tracer().slice("NPU", "device", segment_start, now);
    }
    // Device-busy wall accumulated so far, INCLUDING the elapsed portion of the
    // segment currently in flight. Snapshot it before and after a host region to
    // get the device-busy that overlapped that region; the host's reclaimable
    // npu_idle for the region is region_wall - (busy_now_after - busy_now_before).
    // Thread-safe (shares busy_accum_mu with the segment state).
    double busy_now() {
        std::lock_guard<std::mutex> lk(busy_accum_mu());
        double ms = total_busy_ms;
        if (device_running)
            ms += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - segment_start).count();
        return ms;
    }
    // Called from set_phase at each prefill/decode/other boundary: drop any
    // still-open device-busy segment. A segment cannot legitimately span a phase
    // boundary, and a fire-and-forget async dispatch (e.g. the decode async
    // lm_head) left running at phase end would otherwise make the next phase's
    // first wait attribute a giant cross-phase span -> npu_busy > wall. The next
    // flush opens a fresh, in-phase segment.
    void note_phase_boundary() {
        std::lock_guard<std::mutex> lk(busy_accum_mu());
        device_running = false;
    }
};
#if defined(_WIN32)
// Windows/PE does not merge inline function-local statics across DLL boundaries
// the way ELF vague linkage does: flm.exe and every engine DLL would otherwise
// each get a *separate* PhaseAccum, so the engine accumulates device time into
// its own copy while the harness reads an all-zero copy (NPU% would show 0).
// Publish the single instance's pointer through the OS process environment
// (shared by all modules in the process regardless of which CRT they link) so
// every module resolves the same accumulator. The two kernel32 entry points are
// forward-declared to avoid pulling <windows.h> into this widely-included header.
extern "C" __declspec(dllimport) unsigned long __stdcall
    GetEnvironmentVariableA(const char*, char*, unsigned long);
extern "C" __declspec(dllimport) int __stdcall
    SetEnvironmentVariableA(const char*, const char*);
inline PhaseAccum& ph_accum() {
    static PhaseAccum& inst = *[]() -> PhaseAccum* {
        char buf[32];
        unsigned long n = GetEnvironmentVariableA(
            "__HRX_PH_ACCUM_PTR", buf, (unsigned long)sizeof(buf));
        if (n > 0 && n < sizeof(buf)) {
            unsigned long long v = std::strtoull(buf, nullptr, 16);
            if (v) return reinterpret_cast<PhaseAccum*>((std::uintptr_t)v);
        }
        PhaseAccum* np = new PhaseAccum();
        std::snprintf(buf, sizeof(buf), "%llx",
                      (unsigned long long)(std::uintptr_t)np);
        SetEnvironmentVariableA("__HRX_PH_ACCUM_PTR", buf);
        return np;
    }();
    return inst;
}
#else
inline PhaseAccum& ph_accum() {
    static PhaseAccum a;
    return a;
}
#endif
inline void set_phase(int p) { ph_accum().note_phase_boundary(); ph_accum().phase = p; }

// Time hrx_stream_wait and attribute the host-blocked device time to the active
// phase. All device-wait sites (hrx::run::wait, hrx::runlist::wait) call through
// here so prefill/decode NPU time is captured uniformly for the shim engines.
inline hrx_status_t timed_stream_wait() {
    auto t0 = std::chrono::steady_clock::now();
    hrx_status_t s = hrx_stream_wait(rt().stream);
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
    ph_accum().note(ms);
    ph_accum().note_busy_done();  // close the device-busy segment this wait drained
    return s;
}

// timed_stream_wait() for ONE submitted point rather than the stream's current
// position: with submit-ahead the stream has already moved past this run, and
// waiting for the whole stream would wait for the later ones too.
//
// NOT hrx_stream_wait_on(), despite the name: that one flushes and enqueues a
// device-side barrier that waits on the point and signals the next timepoint,
// then returns on the host immediately. It is for making a stream wait on another
// stream. The host wait is hrx_semaphore_wait() on the stream's own semaphore,
// which is exactly what hrx_stream_wait() does with stream->timepoint.
inline hrx_status_t timed_stream_wait_on(hrx_timeline_point_t point, bool last) {
    auto t0 = std::chrono::steady_clock::now();
    hrx_status_t s = hrx_semaphore_wait(point.semaphore, point.value, UINT64_MAX);
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
    ph_accum().note(ms);
    // the device is still executing the runs behind this one; the segment they
    // share closes when the last of them drains
    if (last) ph_accum().note_busy_done();
    return s;
}

// Report (do not swallow) an HRX error. Returns true if status was an error.
// FLM dispatch silently ignored synchronize/dispatch failures, which turns a
// failed ERT_CMD_CHAIN (e.g. a missing host patch table) into silent no-op
// dispatches -> garbage output at full speed. Always surface these.
inline bool hrx_report(hrx_status_t s, const char* where) {
    if (hrx_status_is_ok(s)) {
        flm::npu::ert_failure_detail().clear();
        return false;
    }
    char* m = nullptr;
    size_t mn = 0;
    hrx_status_to_string(s, &m, &mn);
    const char* text = m ? m : "?";
    std::fprintf(stderr, "[hrx][ERROR] %s: %s\n", where, text);
    flm::npu::ert_failure_detail() = text;
    hrx_status_free_message(m);
    hrx_status_ignore(s);
    return true;
}

// Build one executable for an immutable control revision. npu_app owns the
// returned handle directly and releases it when that revision is replaced.
// No xclbin identities (create-parameter ABI v2) on purpose: with them, HRX's
// device-owned executable cache keeps every buffer an executable dispatched
// alive after the executable is released, until hrx_gpu_shutdown(). Whisper
// held 744 MiB that way after all its objects were gone (#1298). Without them,
// speed was the same on every engine measured.
inline hrx_executable_t build_executable(
    const std::vector<uint8_t>& xclbin_bytes,
    const uint32_t* cc, size_t n,
    uint32_t* ord_out) {
    hrx_executable_t exe = nullptr;
    uint32_t ord = 0;
    const hrx_string_view_t entry_point_name = {
        "MLIR_AIE", std::strlen("MLIR_AIE")};
    const hrx_const_byte_span_t transaction = {
        reinterpret_cast<const uint8_t*>(cc), n * sizeof(uint32_t)};
    hrx_const_byte_span_t xclbin = {xclbin_bytes.data(),
                                   xclbin_bytes.size()};
    hrx_amdxdna_executable_run_t run =
        hrx_amdxdna_executable_run_default();
    run.transaction = transaction;
    hrx_amdxdna_executable_entry_point_t entry_point =
        hrx_amdxdna_executable_entry_point_default();
    entry_point.name = entry_point_name;
    entry_point.runs = &run;
    entry_point.run_count = 1;
    hrx_amdxdna_executable_create_params_t params =
        hrx_amdxdna_executable_create_params_default();
    params.xclbins = &xclbin;
    params.xclbin_count = 1;
    params.entry_points = &entry_point;
    params.entry_point_count = 1;
    hrx_status_t create_status =
        hrx_amdxdna_executable_create(rt().dev, &params, &exe);
    if (hrx_report(create_status, "hrx_amdxdna_executable_create")) {
        exe = nullptr;
    }
    if (exe && hrx_report(hrx_executable_lookup_export_by_name(
                              exe, "MLIR_AIE", &ord),
                          "hrx_executable_lookup_export_by_name")) {
        hrx_executable_release(exe);
        exe = nullptr;
    }
    if (ord_out) *ord_out = ord;
    return exe;
}

// Owns one executable generation. Acquired handles carry an independent
// reference so in-flight run values remain valid after the owner advances to a
// newer control revision.
class executable_owner {
public:
    executable_owner() = default;
    ~executable_owner() { reset(); }

    executable_owner(const executable_owner&) = delete;
    executable_owner& operator=(const executable_owner&) = delete;

    executable_owner(executable_owner&& other) noexcept {
        move_from(std::move(other));
    }

    executable_owner& operator=(executable_owner&& other) noexcept {
        if (this != &other) {
            reset();
            move_from(std::move(other));
        }
        return *this;
    }

    bool matches(uint64_t revision) const {
        return executable_ && revision_ == revision;
    }

    void replace(hrx_executable_t executable, uint64_t revision,
                 uint32_t ordinal) {
        reset();
        executable_ = executable;
        revision_ = revision;
        ordinal_ = ordinal;
    }

    hrx_executable_t acquire(uint32_t* ordinal) const {
        if (!executable_) return nullptr;
        hrx_executable_retain(executable_);
        if (ordinal) *ordinal = ordinal_;
        return executable_;
    }

    void reset() noexcept {
        if (executable_) hrx_executable_release(executable_);
        executable_ = nullptr;
        revision_ = UINT64_MAX;
        ordinal_ = 0;
    }

private:
    void move_from(executable_owner&& other) noexcept {
        executable_ = other.executable_;
        revision_ = other.revision_;
        ordinal_ = other.ordinal_;
        other.executable_ = nullptr;
        other.revision_ = UINT64_MAX;
        other.ordinal_ = 0;
    }

    hrx_executable_t executable_ = nullptr;
    uint64_t revision_ = UINT64_MAX;
    uint32_t ordinal_ = 0;
};

// ---------------------------------------------------------------------------
// uuid / xclbin / device / hw_context
// ---------------------------------------------------------------------------
class uuid {
public:
    unsigned char m_uuid[16] = {0};
};

class xclbin {
public:
    std::shared_ptr<std::vector<uint8_t>> bytes_ =
        std::make_shared<std::vector<uint8_t>>();

    xclbin() = default;
    explicit xclbin(const std::string& path) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("hrx::xclbin: cannot open " + path);
        std::fseek(f, 0, SEEK_END);
        long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        if (n > 0) {
            bytes_->resize(static_cast<size_t>(n));
            size_t rd = std::fread(bytes_->data(), 1, bytes_->size(), f);
            (void)rd;
        }
        std::fclose(f);
    }

    // FLM searches kernels for one whose name starts with "MLIR_AIE"; the HRX
    // dispatch path always uses the "MLIR_AIE" export, so a single placeholder
    // kernel is sufficient (matches the proven interposer behavior).
    class kernel {
    public:
        std::string name = "MLIR_AIE";
        std::string get_name() const { return name; }
    };
    std::vector<kernel> get_kernels() const { return {kernel{}}; }
    uuid get_uuid() const { return uuid{}; }
    const std::vector<uint8_t>& bytes() const { return *bytes_; }
    std::shared_ptr<std::vector<uint8_t>> bytes_shared() const { return bytes_; }
};

namespace info {
// Argument to device::get_info<>(). FLM only queries the human-readable
// device name for diagnostics.
enum class device { name, architecture };
}

class device {
public:
    device() = default;
    explicit device(unsigned int /*index*/) { rt(); }
    uuid register_xclbin(const xclbin& /*xc*/) { return uuid{}; }
    void reset() {}

    // Returns a human-readable device identity string for diagnostics: the
    // IREE HAL device name (e.g. "amdxdna") via hrx_device_get_property().
    template <info::device P>
    std::string get_info() const {
        char buf[128] = {0};
        hrx_device_get_property(
            rt().dev,
            P == info::device::architecture ? HRX_DEVICE_PROPERTY_ARCHITECTURE
                                            : HRX_DEVICE_PROPERTY_NAME,
            buf, sizeof(buf));
        return std::string(buf);
    }
};

class hw_context {
public:
    std::shared_ptr<std::vector<uint8_t>> xclbin_bytes_;

    hw_context() = default;
    hw_context(const device& /*dev*/, const xclbin& xc)
        : xclbin_bytes_(xc.bytes_shared()) {}
    // The (device, uuid) form is accepted for source compatibility; it carries
    // no xclbin bytes, so prefer the (device, xclbin) form.
    hw_context(const device& /*dev*/, const uuid& /*id*/) {}

    const std::vector<uint8_t>& xclbin_bytes() const {
        static const std::vector<uint8_t> empty;
        return xclbin_bytes_ ? *xclbin_bytes_ : empty;
    }
};

// ---------------------------------------------------------------------------
// Per-buffer host<->device coherence state (dirty tracking).
//
// This path uses ONE persistent host-mapped, device-visible buffer per BO;
// coherence is kept purely with clflush-style range ops. The correctness
// comes entirely from GATING those ops per buffer:
//
//   host_dirty : the host wrote bytes that are not yet on the device. Must be
//                flushed (h2d) before any dispatch reads the buffer, and only
//                then.  Cleared by the flush.
//   dev_dirty  : a dispatch wrote bytes that are not yet visible to the host.
//                Must be invalidated (d2h) before the host reads, and only
//                then.  Cleared by the invalidate.
//
// Why gating matters (this is the multi-turn bug):
//   * Unconditional flush-before-dispatch pushes a STALE host copy over a
//     device-resident buffer (e.g. kv_caches the previous layer just wrote) ->
//     corrupts the KV cache.
//   * Unconditional invalidate-on-read DROPS the host's own not-yet-flushed
//     writes -> the device never sees them on the next turn.
// This path avoids both by only acting when the matching dirty bit is set; on a
// single turn the bits happen to line up either way, but turn>1 reuses buffers
// whose bits diverge, which is why only later turns broke.
// FLINT_SYNC_STATS=1: how many bytes the coherence bookkeeping actually hands to
// the driver, split h2d / d2h. Reported at exit; the point is that a binding's
// length is "the rest of the buffer", not the rows a run touches.
struct SyncStats {
    std::atomic<long long> h2d_bytes{0}, h2d_calls{0}, d2h_bytes{0}, d2h_calls{0};
    // per-buffer attribution, so "what is still being flushed" is answerable
    std::mutex per_mu;
    std::map<const void*, std::pair<long long, long long>> per, per_d2h;   // buffer -> {bytes, calls}
    void note(const void* b, long long n, bool h2d = true) {
        std::lock_guard<std::mutex> lk(per_mu);
        auto& e = (h2d ? per : per_d2h)[b];
        e.first += n;
        e.second++;
    }
    void dump_per(const char* tag) {
        std::lock_guard<std::mutex> lk(per_mu);
        const auto& m = std::string(tag) == "h2d" ? per : per_d2h;
        std::vector<std::pair<const void*, std::pair<long long, long long>>> v(m.begin(), m.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
        for (size_t i = 0; i < v.size() && i < 40; i++)
            std::fprintf(stderr, "[flint sync]   %s buf %p: %.2f GB over %lld calls (%.2f MB each)\n", tag,
                         v[i].first, v[i].second.first / 1e9, v[i].second.second,
                         v[i].second.first / 1e6 / (double)v[i].second.second);
    }
};
inline SyncStats& sync_stats() {
    static SyncStats& inst = *[] {
        SyncStats* s = new SyncStats();
        if (std::getenv("FLINT_SYNC_STATS"))
            std::atexit([] {
                const SyncStats& v = sync_stats();
                std::fprintf(stderr,
                             "[flint sync] h2d %lld calls, %.2f GB | d2h %lld calls, %.2f GB\n",
                             v.h2d_calls.load(), v.h2d_bytes.load() / 1e9,
                             v.d2h_calls.load(), v.d2h_bytes.load() / 1e9);
                sync_stats().dump_per("h2d");
                sync_stats().dump_per("d2h");
            });
        return s;
    }();
    return inst;
}

struct BufCoh {
    bool host_dirty = true;   // freshly-allocated content must reach the device once
    bool dev_dirty = false;
    // What host_dirty covers. A whole-buffer flush() (every existing caller) marks the whole buffer (host_all), so
    // they behave exactly as before. Only flush_range() records exact byte intervals (sorted, disjoint, merged when they
    // touch), so a buffer whose host writes were confined to a few rows is flushed for those rows, not whole, and bytes the
    // host did not write are never pushed (a stale host cache line must not overwrite device results).
    bool host_all = true;
    std::vector<std::pair<size_t, size_t>> host_ranges;   // [lo, hi) pairs, used while !host_all
};
// Add [lo, hi) to a sorted, disjoint interval list, merging overlapping or adjacent ones.
inline void coh_add_range(std::vector<std::pair<size_t, size_t>>& v, size_t lo, size_t hi) {
    std::vector<std::pair<size_t, size_t>> out;
    out.reserve(v.size() + 1);
    bool placed = false;
    for (const auto& r : v) {
        if (r.second < lo) {
            out.push_back(r);
        } else if (hi < r.first) {
            if (!placed) { out.emplace_back(lo, hi); placed = true; }
            out.push_back(r);
        } else {
            lo = (std::min)(lo, r.first);
            hi = (std::max)(hi, r.second);
        }
    }
    if (!placed) out.emplace_back(lo, hi);
    v.swap(out);
}
// Remove [lo, hi) from a sorted, disjoint interval list.
inline void coh_remove_range(std::vector<std::pair<size_t, size_t>>& v, size_t lo, size_t hi) {
    std::vector<std::pair<size_t, size_t>> out;
    out.reserve(v.size() + 1);
    for (const auto& r : v) {
        if (r.second <= lo || r.first >= hi) { out.push_back(r); continue; }
        if (r.first < lo) out.emplace_back(r.first, lo);
        if (r.second > hi) out.emplace_back(hi, r.second);
    }
    v.swap(out);
}
inline std::mutex& buf_coh_mu() {
    static std::mutex m;
    return m;
}
inline std::unordered_map<hrx_buffer_t, BufCoh>& buf_coh() {
    static std::unordered_map<hrx_buffer_t, BufCoh> m;
    return m;
}

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------
class bo {
public:
    hrx_buffer_t hbuf_ = nullptr;
    void* mapped_ = nullptr;
    size_t size_ = 0;
    bool owns_ = false;

    bo() = default;
    virtual ~bo() {
        if (owns_ && hbuf_) {
            {
                std::lock_guard<std::mutex> lk(buf_coh_mu());
                buf_coh().erase(hbuf_);
            }
            hrx_buffer_release(hbuf_);
        }
        hbuf_ = nullptr;
        mapped_ = nullptr;
    }
    bo(const bo&) = delete;
    bo& operator=(const bo&) = delete;

    template <typename T>
    T map() {
        return reinterpret_cast<T>(mapped_);
    }
    size_t size() const { return size_; }
    hrx_buffer_t handle() const { return hbuf_; }

    // sync_to_device(): the host has new data. Record it as host_dirty and defer
    // the actual h2d flush to the dispatch that consumes the buffer (matching the
    // shim). This is NOT an unconditional flush: a buffer the device owns is never
    // marked host_dirty here, so it can never be clobbered.
    void flush() {
        if (!hbuf_) return;
        std::lock_guard<std::mutex> lk(buf_coh_mu());
        BufCoh& st = buf_coh()[hbuf_];
        st.host_dirty = true;
        st.host_all = true;
        st.host_ranges.clear();
        st.dev_dirty = false;  // host is now the source of truth
    }
    // sync_to_device() for bytes [offset, offset + len) only: the host wrote just those bytes. They are recorded as
    // host_dirty and flushed by the dispatch that consumes the buffer, like flush(), but only that range goes. The rest
    // of the buffer keeps its state: dev_dirty is NOT cleared (rows outside the range may still hold device results the
    // host has not read yet), which is the one difference from flush().
    void flush_range(size_t offset, size_t len) {
        if (!hbuf_ || len == 0) return;
        std::lock_guard<std::mutex> lk(buf_coh_mu());
        BufCoh& st = buf_coh()[hbuf_];
        if (!st.host_dirty) {
            st.host_all = false;
            st.host_ranges.clear();
        }
        st.host_dirty = true;
        if (!st.host_all) coh_add_range(st.host_ranges, offset, offset + len);   // else: the whole buffer is already marked
    }
    // Like flush_range(), but does the flush HERE instead of leaving it to the
    // dispatch that consumes the buffer. The point is where the cost lands: the
    // deferred form runs the serial clflush walk inside record(), with the NPU
    // parked; a caller that is already overlapped with a run can pay it there
    // instead. Clears host_dirty, so it is only correct when the range covers
    // every byte the host has written since the last flush -- the caller asserts
    // that, which is why this is not the default.
    void flush_range_now(size_t offset, size_t len) {
        if (!hbuf_ || len == 0) return;
        std::lock_guard<std::mutex> lk(buf_coh_mu());
        BufCoh& st = buf_coh()[hbuf_];
        if (offset >= size_) return;
        if (offset + len > size_) len = size_ - offset;
        sync_stats().h2d_bytes += (long long)len;
        sync_stats().h2d_calls++;
        sync_stats().note(hbuf_, (long long)len, true);
        hrx_report(hrx_buffer_flush_range(hbuf_, offset, len), "hrx_buffer_flush_range");
        st.host_dirty = false;
        st.host_all = false;
        st.host_ranges.clear();
    }
    // sync_from_device(): the host wants to read. Only invalidate if a dispatch
    // actually produced new device data (dev_dirty); otherwise this would drop
    // the host's own writes.
    void invalidate() {
        if (!hbuf_) return;
        std::lock_guard<std::mutex> lk(buf_coh_mu());
        BufCoh& st = buf_coh()[hbuf_];
        if (st.dev_dirty) {
            sync_stats().d2h_bytes += (long long)size_;
            sync_stats().d2h_calls++;
            sync_stats().note(hbuf_, (long long)size_, false);
            hrx_report(hrx_buffer_invalidate_range(hbuf_, 0, size_),
                       "hrx_buffer_invalidate_range");
            st.dev_dirty = false;
        }
    }
    // sync_from_device() for bytes [offset, offset + len) only. dev_dirty stays set: the other rows of the buffer
    // may still hold device results that have not been read.
    void invalidate_range(size_t offset, size_t len) {
        if (!hbuf_ || len == 0) return;
        std::lock_guard<std::mutex> lk(buf_coh_mu());
        BufCoh& st = buf_coh()[hbuf_];
        if (st.dev_dirty) {
            if (offset >= size_) return;
            if (offset + len > size_) len = size_ - offset;
            sync_stats().d2h_bytes += (long long)len;
            sync_stats().d2h_calls++;
            sync_stats().note(hbuf_, (long long)len, false);
            hrx_report(hrx_buffer_invalidate_range(hbuf_, offset, len),
                       "hrx_buffer_invalidate_range");
        }
    }
};

namespace ext {
class bo : public hrx::bo {
public:
    bo(const device& /*dev*/, size_t sz) {
        Runtime& r = rt();
        size_ = sz;
        owns_ = true;
        if (!r.ok) throw std::runtime_error("hrx::ext::bo: HRX device unavailable");
        // HOST_VISIBLE | HOST_CACHED | DEVICE_VISIBLE (0x1A). This device has
        // one HOST_ONLY heap; HOST_LOCAL / HOST_COHERENT / DEVICE_LOCAL are
        // rejected. Coherence is flush after host writes and invalidate after
        // device writes. Persistent map via hrx_buffer_map_with_mode.
        hrx_status_t s = hrx_buffer_allocate(
            r.stream, sz,
            HRX_MEMORY_TYPE_HOST_VISIBLE |
                HRX_MEMORY_TYPE_HOST_CACHED |
                HRX_MEMORY_TYPE_DEVICE_VISIBLE,
            HRX_BUFFER_USAGE_DEFAULT | HRX_BUFFER_USAGE_MAPPING_PERSISTENT,
            &hbuf_);
        if (!hrx_status_is_ok(s) || !hbuf_) {
            hrx_status_ignore(s);
            throw std::runtime_error("hrx::ext::bo: hrx_buffer_allocate failed");
        }
        void* p = nullptr;
        s = hrx_buffer_map_with_mode(hbuf_, HRX_MAPPING_MODE_PERSISTENT,
                                     HRX_MAP_READ | HRX_MAP_WRITE, 0, sz, &p);
        if (!hrx_status_is_ok(s) || !p) {
            hrx_status_ignore(s);
            hrx_buffer_release(hbuf_);
            hbuf_ = nullptr;
            throw std::runtime_error("hrx::ext::bo: map_persistent failed");
        }
        mapped_ = p;
        std::memset(p, 0, sz);
        // The zeroed contents are host-side only until the first dispatch; mark
        // host_dirty so the gated h2d flushes them to the device exactly once.
        {
            std::lock_guard<std::mutex> lk(buf_coh_mu());
            buf_coh()[hbuf_] = BufCoh{};
        }
    }
};
}  // namespace ext

// ---------------------------------------------------------------------------
// run / runlist
// ---------------------------------------------------------------------------
// Gated host->device flush for a dispatch's bindings: flush only the buffers the
// host has dirtied (host_dirty), exactly once, right before the device reads
// them. Device-owned buffers (host_dirty == false) are left untouched so they
// are never clobbered. Mirrors the shim's "h2d only dirty inputs" phase.
inline void hrx_h2d_bindings(const std::vector<hrx_buffer_ref_t>& binds) {
    std::lock_guard<std::mutex> lk(buf_coh_mu());
    auto& coh = buf_coh();
    for (const auto& b : binds) {
        if (!b.buffer) continue;
        BufCoh& st = coh[b.buffer];
        if (st.host_dirty) {
            if (st.host_all) {
                // whole-buffer mark (every flush() caller): the binding's range, as before
                sync_stats().h2d_bytes += (long long)b.length;
                sync_stats().h2d_calls++;
                sync_stats().note(b.buffer, (long long)b.length);
                hrx_report(hrx_buffer_flush_range(b.buffer, b.offset, b.length),
                           "hrx_buffer_flush_range");
                // A 0-offset binding spans the whole buffer (length == size), so
                // the whole dirty buffer has now been flushed and can be cleared.
                // A non-zero offset (Shared-Executable Collapse sub-range binding)
                // flushes only [offset, offset+length); the bytes outside that
                // range are still host-dirty, so keep the flag set and let later
                // bindings flush their own ranges (re-flushing a clean range is
                // idempotent). This prevents clearing dirty bytes we never flushed.
                if (b.offset == 0) st.host_dirty = false;
            } else {
                // ranged marks (flush_range()): only the dirty bytes inside this binding go, and they are no longer dirty;
                // dirty bytes outside the binding stay marked for the dispatch that binds them
                const size_t b0 = b.offset, b1 = b.offset + b.length;
                const auto dirty = st.host_ranges;
                for (const auto& r : dirty) {
                    const size_t lo = (std::max)(b0, r.first), hi = (std::min)(b1, r.second);
                    if (lo >= hi) continue;
                    sync_stats().h2d_bytes += (long long)(hi - lo);
                    sync_stats().h2d_calls++;
                    sync_stats().note(b.buffer, (long long)(hi - lo));
                    hrx_report(hrx_buffer_flush_range(b.buffer, lo, hi - lo),
                               "hrx_buffer_flush_range");
                    coh_remove_range(st.host_ranges, lo, hi);
                }
                if (st.host_ranges.empty()) {
                    st.host_dirty = false;
                    st.host_all = true;
                }
            }
        }
    }
}

// After a dispatch completes, the device holds the freshest copy of every bound
// buffer: clear host_dirty and mark dev_dirty so the next host read invalidates
// (lazily, via sync_from_device). Mirrors the shim's post-dispatch readback
// bookkeeping. We over-approximate by treating every binding as a potential
// output; that is safe because an extra dev_dirty only triggers a redundant
// invalidate that re-reads identical bytes.
inline void hrx_mark_dispatched(const std::vector<hrx_buffer_ref_t>& binds) {
    std::lock_guard<std::mutex> lk(buf_coh_mu());
    auto& coh = buf_coh();
    for (const auto& b : binds) {
        if (!b.buffer) continue;
        BufCoh& st = coh[b.buffer];
        st.host_dirty = false;
        st.dev_dirty = true;
    }
}

class run {
public:
    hrx_executable_t exe_ = nullptr;
    uint32_t ord_ = 0;
    std::vector<hrx_buffer_ref_t> binds_;
    // where start() put this run on the stream timeline, so wait() can drain
    // exactly it even when later runs are already submitted behind it
    hrx_timeline_point_t point_{};
    bool have_point_ = false;
    bool want_point_ = false;

    run() = default;
    explicit run(hrx_executable_t exe, uint32_t ord) : exe_(exe), ord_(ord) {}
    ~run() {
        if (exe_) hrx_executable_release(exe_);
    }

    run(const run& other)
        : exe_(other.exe_), ord_(other.ord_), binds_(other.binds_),
          point_(other.point_), have_point_(other.have_point_), want_point_(other.want_point_) {
        if (exe_) hrx_executable_retain(exe_);
    }

    run& operator=(const run& other) {
        if (this == &other) return *this;
        if (other.exe_) hrx_executable_retain(other.exe_);
        if (exe_) hrx_executable_release(exe_);
        exe_ = other.exe_;
        ord_ = other.ord_;
        binds_ = other.binds_;
        point_ = other.point_;
        have_point_ = other.have_point_;
        want_point_ = other.want_point_;
        return *this;
    }

    run(run&& other) noexcept
        : exe_(other.exe_), ord_(other.ord_), binds_(std::move(other.binds_)),
          point_(other.point_), have_point_(other.have_point_), want_point_(other.want_point_) {
        other.exe_ = nullptr;
        other.have_point_ = false;
    }

    run& operator=(run&& other) noexcept {
        if (this == &other) return *this;
        if (exe_) hrx_executable_release(exe_);
        exe_ = other.exe_;
        ord_ = other.ord_;
        binds_ = std::move(other.binds_);
        point_ = other.point_;
        have_point_ = other.have_point_;
        want_point_ = other.want_point_;
        other.exe_ = nullptr;
        other.have_point_ = false;
        return *this;
    }

    /// \brief Make start() record this run's timeline position so wait() drains only
    ///        this run. For a caller that keeps more than one run in flight; everyone
    ///        else wants wait() to drain the whole stream.
    void wait_for_this_run_only() { want_point_ = true; }

    void add_binding(hrx_buffer_t b, size_t size) {
        binds_.push_back({b, 0, size});
    }

    // Shared-Executable Collapse: bind a buffer argument at a non-zero byte
    // offset. Dispatch resolves the arg address as
    // device_address(buffer) + offset + arg_offset(TXN), so supplying the
    // per-expert weight/bias base here keeps the TXN expert-independent and lets
    // all experts at a given padded length reuse one executable generation.
    void add_binding(hrx_buffer_t b, size_t offset, size_t size) {
        binds_.push_back({b, offset, size});
    }

    void record() {
        if (!exe_) {
            std::fprintf(stderr, "[hrx][ERROR] run::record with null executable\n");
            return;
        }
        // Zero bindings is valid: RTP/control-only runs such as
        // set_layer_rtp.create_run() and gemma4e layer_pre_load.create_run().
        // Opcode scalars live in the TXN stream, not as BO bindings.
        // FLINT_TRACE: the h2d side of the clflush tax -- flushing a dirty binding
        // walks its range one cache line at a time, on this thread.
        const auto _t_h2d = std::chrono::steady_clock::now();
        hrx_h2d_bindings(binds_);
        tracer().slice("dispatch", "h2d flush", _t_h2d,
                       std::chrono::steady_clock::now());
        hrx_dispatch_config_t cfg = {{1, 1, 1}, {1, 1, 1}, 0};
        // FLINT_TRACE: hrx_stream_dispatch builds the command for this run. It is
        // host work that happens BEFORE the flush opens the device-busy window, so
        // it shows up as npu_idle -- the per-dispatch tax, measured here directly.
        const auto _t_disp = std::chrono::steady_clock::now();
        hrx_status_t s = hrx_stream_dispatch(rt().stream, exe_, ord_, &cfg,
                                             nullptr, 0, binds_.data(),
                                             binds_.size(), HRX_DISPATCH_FLAG_NONE);
        tracer().slice("dispatch", "hrx_stream_dispatch", _t_disp,
                       std::chrono::steady_clock::now());
        hrx_report(s, "run::record hrx_stream_dispatch");
    }

    void start() {
        record();
        const auto _t_flush = std::chrono::steady_clock::now();
        hrx_status_t s = hrx_stream_flush(rt().stream);
        tracer().slice("dispatch", "hrx_stream_flush", _t_flush,
                       std::chrono::steady_clock::now());
        if (!hrx_report(s, "run::start hrx_stream_flush")) {
            ph_accum().note_flush();  // device starts executing at submit
            // Where this run lands on the stream's timeline, so wait() can drain
            // exactly it: hrx_stream_flush() has just set the stream's timepoint to
            // the value this submission signals. Opt-in, because hrx_stream_wait()
            // drains everything submitted and a caller that submits two runs before
            // waiting relies on that.
            if (want_point_) {
                have_point_ = hrx_status_is_ok(
                    hrx_stream_get_timeline_position(rt().stream, &point_));
                ph_accum().note_submitted();
            }
        }
    }

    ert_cmd_state wait() {
        const auto _t_w = std::chrono::steady_clock::now();
        hrx_status_t s;
        if (have_point_) {
            const bool last = !ph_accum().note_drained_keep_open();
            s = timed_stream_wait_on(point_, last);
        } else {
            s = timed_stream_wait();
        }
        // the drain closes the device-busy segment; anything after it is host-only
        const auto _t_mk = std::chrono::steady_clock::now();
        tracer().slice("dispatch", "stream wait", _t_w, _t_mk);
        bool err = hrx_report(s, "run::wait hrx_stream_wait");
        hrx_mark_dispatched(binds_);
        tracer().slice("dispatch", "mark dispatched", _t_mk,
                       std::chrono::steady_clock::now());
        return err ? ERT_CMD_STATE_ERROR : ERT_CMD_STATE_COMPLETED;
    }
};

class runlist {
public:
    std::vector<run> runs_;

    runlist() = default;
    explicit runlist(const hw_context& /*ctx*/) {}

    void add(const run& r) { runs_.push_back(r); }
    void add(run&& r) { runs_.push_back(std::move(r)); }
    void reset() { runs_.clear(); }

    void execute() {
        for (auto& r : runs_) r.record();
        hrx_status_t s = hrx_stream_flush(rt().stream);
        if (!hrx_report(s, "runlist::execute hrx_stream_flush"))
            ph_accum().note_flush();  // device starts executing at submit
    }
    ert_cmd_state wait() {
        hrx_status_t s = timed_stream_wait();
        bool err = hrx_report(s, "runlist::wait hrx_stream_wait");
        for (auto& r : runs_) hrx_mark_dispatched(r.binds_);
        return err ? ERT_CMD_STATE_ERROR : ERT_CMD_STATE_COMPLETED;
    }
};

}  // namespace hrx
