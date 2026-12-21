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
/// hrx_stream_dispatch() + hrx_stream_flush()/hrx_stream_wait().
#pragma once

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "hrx_amdxdna.h"
#include "hrx_coh_ranges.hpp"
#include "hrx_runtime.h"

#ifndef _WIN32
#include <dlfcn.h>
#endif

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

// Which module's hrx_gpu_initialize() succeeded. A member of Runtime would
// change that object's size, and on Linux an older prebuilt engine can be
// the STB_GNU_UNIQUE winner at the old size. get() touches this before
// constructing Runtime, so the flag outlives ~Runtime().
inline bool& runtime_owns_shutdown() {
    static bool owns = false;
    return owns;
}

/// \brief What Runtime::shutdown() did.
enum class shutdown_status {
    released,     ///< stream released and hrx_gpu_shutdown() called: the device memory and the accel fd are back
    not_open,     ///< nothing was open
    not_owner,    ///< another module's hrx_gpu_initialize() opened the device, so only that module may close it
    busy,         ///< executables in exe_cache() are still referenced. Only executables built through this header
                  ///< count: engines build their own and are not visible here, so in flm this never fires.
    unsupported,  ///< this Runtime is not the only one in the process (Windows, or a copy that is not GNU-unique)
    failed,       ///< hrx_gpu_shutdown() reported an error; the stream is released and the Runtime reset anyway.
                  ///< Ownership is given up too, so if HRX stayed open, later calls return not_owner until exit.
};

inline const char* shutdown_status_name(shutdown_status s) {
    switch (s) {
    case shutdown_status::released: return "released";
    case shutdown_status::not_open: return "not_open";
    case shutdown_status::not_owner: return "not_owner";
    case shutdown_status::busy: return "busy";
    case shutdown_status::unsupported: return "unsupported";
    case shutdown_status::failed: return "failed";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Process-wide HRX runtime (one device + one stream), lazily initialized.
// ---------------------------------------------------------------------------
class Runtime {
public:
    static Runtime& get() {
        runtime_owns_shutdown();
        static Runtime r;
        return r;
    }
    hrx_device_t dev = nullptr;
    hrx_stream_t stream = nullptr;
    bool ok = false;

    void ensure() {
        if (dev) return;
        hrx_status_t init_status = hrx_gpu_initialize(0);
        const bool initialized_here = hrx_status_is_ok(init_status);
        const bool initialized =
            initialized_here ||
            hrx_status_code(init_status) == HRX_STATUS_ALREADY_EXISTS;
        hrx_status_ignore(init_status);
        // Each engine module has its own Runtime. Only the call that actually
        // initialized the accelerator may shut it down.
        if (initialized_here) runtime_owns_shutdown() = true;
        if (initialized &&
            hrx_status_is_ok(hrx_gpu_device_get(0, &dev)) &&
            hrx_status_is_ok(hrx_stream_create(dev, 0, &stream))) {
            ok = true;
            if (std::getenv("HRX_DEBUG"))
                std::fprintf(stderr, "[hrx] device+stream initialized (Runtime@%p)\n",
                             (void*)this);
        } else {
            std::fprintf(stderr, "[hrx] device init FAILED\n");
            ok = false;
        }
    }

    // Runs at static destruction, after the engines owned by main are gone.
    // Releases this stream. The instance whose hrx_gpu_initialize() succeeded
    // then calls hrx_gpu_shutdown(), which destroys the device and its heap.
    ~Runtime();

    /// \brief Give the NPU device memory and the /dev/accel fd back while the process keeps running (#792).
    /// \note Call it only once every FLM model, engine, buffer and run has been destroyed, from one thread, with
    ///       nothing loading. HRX cannot report live objects, and the engines' buffer registry has a different
    ///       layout from this header's, so this cannot check for them; a model still alive would lose its device.
    ///       The next rt() opens the device again, and must come from this module (flm: require_npu_device())
    ///       before any engine runs: an engine's own ensure() re-opens it unowned, and later calls then return
    ///       shutdown_status::not_owner. Linux only: on Windows every engine DLL holds its own Runtime
    ///       and stream, which this module cannot release, so it returns shutdown_status::unsupported.
    /// \return what was done; only shutdown_status::released means the fd is closed
    shutdown_status shutdown();

private:
    Runtime() = default;
    /// \brief Release this stream and, as the owner, shut HRX down. Safe to call twice.
    /// \return false if hrx_gpu_shutdown() reported an error
    bool release();
    /// \brief Whether this object is the process-wide Runtime the engines also use.
    bool is_process_runtime() const;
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

// Report (do not swallow) an HRX error. Returns true if status was an error.
// FLM dispatch silently ignored synchronize/dispatch failures, which turns a
// failed ERT_CMD_CHAIN (e.g. a missing host patch table) into silent no-op
// dispatches -> garbage output at full speed. Always surface these.
inline bool hrx_report(hrx_status_t s, const char* where) {
    if (hrx_status_is_ok(s)) return false;
    char* m = nullptr;
    size_t mn = 0;
    hrx_status_to_string(s, &m, &mn);
    std::fprintf(stderr, "[hrx][ERROR] %s: %s\n", where, m ? m : "?");
    hrx_status_free_message(m);
    hrx_status_ignore(s);
    return true;
}

// ---------------------------------------------------------------------------
// Executable cache: build one HRX XADX executable per distinct executable
// identity (xclbin + control program + host patch table) and resolve its export
// ordinal once.
//
// Ownership / lifetime (context-exhaustion fix)
// ---------------------------------------------------------------------------
// Every executable is created with HRX_AMDXDNA_CONTEXT_MODE_CREATE, i.e. it is
// backed by its own NPU hardware context. That pool is small: on the Windows
// MCDM path the 314 driver runs out after enough distinct executables and
// hrx_stream_wait then fails with
//   D3DKMTCreateContextVirtual failed with 0xc01e0009
// (the Linux amdxdna path fails the analogous BO allocation with errno 11 /
// EAGAIN). A single long generation stays bounded because decode revisits the
// same control sequences, but a `flm serve` sweep that loads many models used
// to leak every model's executables forever: the cache was a process-wide map
// that was never pruned on model unload, so contexts accumulated across the
// sweep until the driver was exhausted -- exactly the "running out of contexts"
// failure seen at gemma4-e4b after many prior models.
//
// Executables are therefore reference counted. Each npu_app that dispatches a
// given (xclbin, ctrl_seq) holds exactly one reference for it; when the owning
// model's engine objects are destroyed (model unload / model switch in serve)
// the npu_app releases its references and, once the last owner drops, the
// executable is destroyed and its hardware context returned to the driver.
// ---------------------------------------------------------------------------
struct CachedExe {
    hrx_executable_t exe = nullptr;
    uint32_t ord = 0;
    size_t refs = 0;  // number of npu_app owners; released when it reaches 0
};

inline void append_key_bytes(std::string& key, const void* data, size_t byte_count) {
    const uint64_t length = static_cast<uint64_t>(byte_count);
    key.append(reinterpret_cast<const char*>(&length), sizeof(length));
    if (data && byte_count) {
        key.append(reinterpret_cast<const char*>(data), byte_count);
    }
}

inline std::mutex& exe_cache_mu() {
    static std::mutex m;
    return m;
}
inline std::unordered_map<std::string, CachedExe>& exe_cache() {
    static std::unordered_map<std::string, CachedExe> c;
    return c;
}
// --- xclbin content digest -------------------------------------------------
// The executable-cache key must distinguish xclbin images, but copying and
// hashing the whole (~0.5 MB) image into the key on every create_run dominated
// the HRX prefill path (thousands of create_run calls per prefill on MoE
// models). Instead each image is digested EXACTLY ONCE, when its hw_context is
// constructed, and the digest travels WITH the context (see
// hw_context::digest()); make_exe_key then just appends the small precomputed
// digest. No global registry, no address keying, no per-create_run mutex.
//
// Collision safety: the digest is TWO independent 64-bit content hashes
// (FNV-1a and Jenkins one-at-a-time, different constructions), and the key also
// pins the exact image size. A false cache hit would require a simultaneous
// collision in both 64-bit hashes AND an identical size -- a ~2^-128 event,
// far below the rate of an uncorrected memory error, so it is sound without a
// per-hit full-image byte-compare (which would reintroduce O(image) work on the
// hot per-expert loop we are optimizing). Both hashes are explicit and
// deterministic across standard libraries, so keys are reproducible.
struct xclbin_digest {
    uint64_t h1 = 0;  // FNV-1a-64
    uint64_t h2 = 0;  // Jenkins one-at-a-time (64-bit)
    bool operator==(const xclbin_digest& o) const {
        return h1 == o.h1 && h2 == o.h2;
    }
};
inline xclbin_digest compute_xclbin_digest(const std::vector<uint8_t>& b) {
    uint64_t h1 = 1469598103934665603ULL;        // FNV offset basis
    uint64_t h2 = 0xcbf29ce484222325ULL ^ b.size();
    for (uint8_t c : b) {
        h1 ^= c;
        h1 *= 1099511628211ULL;                  // FNV prime
        h2 += c;
        h2 += h2 << 10;
        h2 ^= h2 >> 6;
    }
    h2 += h2 << 3;
    h2 ^= h2 >> 11;
    h2 += h2 << 15;
    return xclbin_digest{h1, h2};
}

inline std::string make_exe_key(size_t xclbin_size, const xclbin_digest& dg,
                                const uint32_t* cc, size_t n) {
    // Identify the xclbin by its exact size + the two-hash content digest
    // computed once when its hw_context was constructed, then append the
    // control-code words. Distinct images differ in digest (and almost always
    // size) so they never share a key; the same image reuses its stored digest,
    // so repeated lookups never re-hash the (hundreds-of-KB) blob. Cache
    // hit/miss semantics are identical to hashing the full image.
    const uint64_t xsize = static_cast<uint64_t>(xclbin_size);
    std::string key;
    key.reserve(sizeof(xsize) + sizeof(dg.h1) + sizeof(dg.h2) +
                n * sizeof(uint32_t) + sizeof(uint64_t));
    key.append(reinterpret_cast<const char*>(&xsize), sizeof(xsize));
    key.append(reinterpret_cast<const char*>(&dg.h1), sizeof(dg.h1));
    key.append(reinterpret_cast<const char*>(&dg.h2), sizeof(dg.h2));
    append_key_bytes(key, cc, n * sizeof(uint32_t));
    return key;
}

// Build (or fetch the cached) executable for (xclbin, cc). Does NOT change the
// reference count; callers manage ownership with retain_executable /
// release_executable below. Returns nullptr on create failure (never cached, so
// a later call can retry instead of dispatching a silent no-op).
inline hrx_executable_t lookup_or_build_executable(
    const std::vector<uint8_t>& xclbin_bytes, const xclbin_digest& digest,
    const uint32_t* cc, size_t n, uint32_t* ord_out, std::string* key_out) {
    std::string key = make_exe_key(xclbin_bytes.size(), digest, cc, n);
    std::lock_guard<std::mutex> lk(exe_cache_mu());
    auto& cache = exe_cache();
    auto it = cache.find(key);
    if (it != cache.end()) {
        if (ord_out) *ord_out = it->second.ord;
        if (key_out) *key_out = std::move(key);
        return it->second.exe;
    }
    hrx_const_byte_span_t xclbin = {xclbin_bytes.data(), xclbin_bytes.size()};
    hrx_amdxdna_executable_run_t run = {};
    run.record_length = sizeof(run);
    run.abi_version = HRX_AMDXDNA_EXECUTABLE_RUN_ABI_VERSION_0;
    run.transaction = {reinterpret_cast<const uint8_t*>(cc),
                       n * sizeof(uint32_t)};
    hrx_amdxdna_executable_entry_point_t entry_point = {};
    entry_point.record_length = sizeof(entry_point);
    entry_point.abi_version = HRX_AMDXDNA_EXECUTABLE_ENTRY_POINT_ABI_VERSION_0;
    entry_point.name = {"MLIR_AIE", std::strlen("MLIR_AIE")};
    entry_point.context_mode = HRX_AMDXDNA_CONTEXT_MODE_CREATE;
    entry_point.runs = &run;
    entry_point.run_count = 1;
    hrx_amdxdna_executable_create_params_t params = {};
    params.record_length = sizeof(params);
    params.abi_version = HRX_AMDXDNA_EXECUTABLE_CREATE_PARAMS_ABI_VERSION_0;
    params.xclbins = &xclbin;
    params.xclbin_count = 1;
    params.entry_points = &entry_point;
    params.entry_point_count = 1;
    hrx_executable_t exe = nullptr;
    uint32_t ord = 0;
    hrx_status_t create_status = hrx_amdxdna_executable_create(
        rt().dev, &params, &exe);
    if (hrx_report(create_status, "hrx_amdxdna_executable_create")) {
        exe = nullptr;
    }
    if (exe && hrx_report(hrx_executable_lookup_export_by_name(
                              exe, "MLIR_AIE", &ord),
                          "hrx_executable_lookup_export_by_name")) {
        hrx_executable_release(exe);
        exe = nullptr;
    }
    if (exe) {
        cache.emplace(key, CachedExe{exe, ord, 0});
    }
    if (ord_out) *ord_out = ord;
    if (key_out) *key_out = std::move(key);
    return exe;
}

// Add one owner reference to the cached executable identified by key.
inline void retain_executable(const std::string& key) {
    std::lock_guard<std::mutex> lk(exe_cache_mu());
    auto& cache = exe_cache();
    auto it = cache.find(key);
    if (it != cache.end()) ++it->second.refs;
}

// Drop one owner reference; when the last owner drops the executable is
// destroyed and its hardware context is returned to the driver.
inline void release_executable(const std::string& key) {
    hrx_executable_t to_free = nullptr;
    {
        std::lock_guard<std::mutex> lk(exe_cache_mu());
        auto& cache = exe_cache();
        auto it = cache.find(key);
        if (it == cache.end()) return;
        if (it->second.refs > 0) --it->second.refs;
        if (it->second.refs == 0) {
            to_free = it->second.exe;
            cache.erase(it);
        }
    }
    if (to_free) {
        hrx_executable_release(to_free);
    }
}

// Backward-compatible entry point (no ownership tracking). Retained for any
// caller that does not manage executable lifetime; prefer the
// lookup_or_build/retain/release trio used by npu_app.
inline hrx_executable_t build_or_get_executable(
    const std::vector<uint8_t>& xclbin_bytes, const uint32_t* cc, size_t n,
    uint32_t* ord_out) {
    // Backward-compat entry: not on the hot path, so digest the image inline.
    return lookup_or_build_executable(xclbin_bytes,
                                      compute_xclbin_digest(xclbin_bytes), cc, n,
                                      ord_out, nullptr);
}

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
    // Content digest of xclbin_bytes_, computed ONCE at construction and carried
    // with the context (the default copy ctor copies it alongside the bytes, so
    // copies made in npu_app stay consistent). make_exe_key uses this instead of
    // re-hashing the blob on every create_run.
    xclbin_digest xclbin_digest_;

    hw_context() = default;
    hw_context(const device& /*dev*/, const xclbin& xc)
        : xclbin_bytes_(xc.bytes_shared()) {
        if (xclbin_bytes_) xclbin_digest_ = compute_xclbin_digest(*xclbin_bytes_);
    }
    // The (device, uuid) form is accepted for source compatibility; it carries
    // no xclbin bytes, so prefer the (device, xclbin) form.
    hw_context(const device& /*dev*/, const uuid& /*id*/) {}

    const std::vector<uint8_t>& xclbin_bytes() const {
        static const std::vector<uint8_t> empty;
        return xclbin_bytes_ ? *xclbin_bytes_ : empty;
    }
    const xclbin_digest& digest() const { return xclbin_digest_; }
};

// ---------------------------------------------------------------------------
// Per-buffer host<->device coherence state (dirty tracking).
//
// This path uses ONE persistent host-mapped, device-visible buffer per BO;
// coherence is kept purely with clflush-style range ops. The correctness
// comes entirely from GATING those ops per buffer:
//
//   host_dirty : host writes that are not yet on the device. Each entry is a
//                byte range. A dispatch flushes only the ranges it binds, and
//                leaves every other range dirty. Slices of one allocation do
//                not share a single flag.
//   dev_dirty  : device writes that are not yet visible to the host. Invalidate
//                removes only the range the host is about to read.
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
struct BufCoh {
    // Fresh allocations start with the whole buffer in host_dirty. See ext::bo.
    std::vector<coh_range> host_dirty;
    std::vector<coh_range> dev_dirty;
};
inline std::mutex& buf_coh_mu() {
    static std::mutex m;
    return m;
}
inline std::unordered_map<hrx_buffer_t, BufCoh>& buf_coh() {
    static std::unordered_map<hrx_buffer_t, BufCoh> m;
    return m;
}

inline bool Runtime::release() {
    if (!stream && !runtime_owns_shutdown()) return true;
    bool failed = false;
    // hrx_stream_create() retains the device, and hrx_gpu_shutdown() does not
    // release streams, so drop this stream first.
    if (stream) hrx_stream_release(stream);
    stream = nullptr;
    if (runtime_owns_shutdown()) {
        // No hrx_device_release(): hrx_gpu_shutdown() already owns that reference.
        failed = hrx_report(hrx_gpu_shutdown(), "hrx_gpu_shutdown");
        runtime_owns_shutdown() = false;
    }
    dev = nullptr;
    ok = false;
    if (std::getenv("HRX_DEBUG"))
        std::fprintf(stderr, "[hrx] device+stream released (Runtime@%p)\n",
                     (void*)this);
    return !failed;
}

inline Runtime::~Runtime() { release(); }

inline bool Runtime::is_process_runtime() const {
#ifdef _WIN32
    return false;
#else
    // On Linux the app and every engine library define Runtime::get()'s static as STB_GNU_UNIQUE, so the
    // dynamic linker binds them all to one object. Releasing anything else would leave the engines' stream
    // holding the device. A copy that is not exported (static link, hidden visibility, -fno-gnu-unique) is
    // not found here, and is refused.
    return dlsym(RTLD_DEFAULT, "_ZZN3hrx7Runtime3getEvE1r") == static_cast<const void*>(this);
#endif
}

inline shutdown_status Runtime::shutdown() {
    if (!stream && !dev && !runtime_owns_shutdown()) return shutdown_status::not_open;
    if (!is_process_runtime()) {
        std::fprintf(stderr, "[hrx] shutdown refused: this Runtime is not the process-wide one\n");
        return shutdown_status::unsupported;
    }
    // Only the module whose hrx_gpu_initialize() succeeded may call hrx_gpu_shutdown(). Releasing the stream
    // alone would leave the device open, so a non-owner changes nothing.
    if (!runtime_owns_shutdown()) return shutdown_status::not_owner;
    // No check of buf_coh() here: the engines are built from the dev kit's copy of this header, whose BufCoh
    // differs, and on Linux buf_coh()'s static is GNU-unique. Using it from this module would bind every
    // engine to a map of this module's BufCoh. Only exe_cache() is checked, which no engine has.
    // Nothing may be in flight once the executables go.
    if (stream) hrx_report(hrx_stream_synchronize(stream), "Runtime::shutdown hrx_stream_synchronize");
    std::vector<hrx_executable_t> unowned;
    {
        std::lock_guard<std::mutex> lk(exe_cache_mu());
        size_t owned = 0;
        for (const auto& entry : exe_cache()) owned += entry.second.refs > 0;
        if (owned) {
            std::fprintf(stderr, "[hrx] shutdown refused: %zu executables still referenced\n", owned);
            return shutdown_status::busy;
        }
        for (const auto& entry : exe_cache()) unowned.push_back(entry.second.exe);
        exe_cache().clear();
    }
    for (hrx_executable_t exe : unowned) hrx_executable_release(exe);
    return release() ? shutdown_status::released : shutdown_status::failed;
}

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------
class bo {
public:
    hrx_buffer_t hbuf_ = nullptr;
    void* mapped_ = nullptr;
    size_t size_ = 0;
    // Byte offset of this buffer within hbuf_. Slices share the parent
    // allocation; dispatches bind (handle, bind_offset_, size_).
    size_t bind_offset_ = 0;
    bool owns_ = false;

    bo() = default;

    // XRT sub-buffer shape: bo(parent, size, offset). Does not own hbuf_.
    // offset is relative to the parent slice. The range must lie inside it.
    bo(bo& parent, size_t size, size_t offset) : owns_(false) {
        if (offset > parent.size_ || size > parent.size_ - offset ||
            offset > static_cast<size_t>(-1) - parent.bind_offset_) {
            throw std::runtime_error("hrx::bo: sub-buffer is outside its parent");
        }
        hbuf_ = parent.hbuf_;
        mapped_ = parent.mapped_ == nullptr
                      ? nullptr
                      : static_cast<uint8_t*>(parent.mapped_) + offset;
        size_ = size;
        bind_offset_ = parent.bind_offset_ + offset;
    }

    // xrt::bo::get_handle() is a pointer-like object. Slices of one allocation
    // share it; bind_offset_ is what tells them apart.
    struct handle_ref {
        hrx_buffer_t h = nullptr;
        hrx_buffer_t get() const { return h; }
    };
    handle_ref get_handle() const { return {hbuf_}; }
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

    // sync_to_device(): FLM's buffer abstraction uses whole-BO syncs, matching
    // xrt::bo::sync(XCL_BO_SYNC_BO_TO_DEVICE). Record that the host has new
    // contents and defer the actual h2d flush to the dispatch that consumes the
    // buffer.
    void flush() {
        if (!hbuf_ || size_ == 0) return;
        std::lock_guard<std::mutex> lk(buf_coh_mu());
        BufCoh& st = buf_coh()[hbuf_];
        // The host owns this slice now. Drop any device-dirty cover of it
        // without invalidating: the next flush will publish the host bytes.
        coh_range_take(st.dev_dirty, bind_offset_, size_);
        coh_range_add(st.host_dirty, bind_offset_, size_);
    }
    // sync_from_device(): the host wants to read. Invalidate only the device
    // writes that overlap this slice. A sibling slice stays dev_dirty.
    void invalidate() {
        if (!hbuf_ || size_ == 0) return;
        std::lock_guard<std::mutex> lk(buf_coh_mu());
        BufCoh& st = buf_coh()[hbuf_];
        std::vector<coh_range> pending =
            coh_range_take(st.dev_dirty, bind_offset_, size_);
        for (const coh_range& range : pending) {
            hrx_status_t s =
                hrx_buffer_invalidate_range(hbuf_, range.offset, range.length);
            // Put a failed range back and keep going. Returning here would drop
            // every later range: it is already out of dev_dirty, and it has
            // not been invalidated.
            if (hrx_report(s, "bo::invalidate hrx_buffer_invalidate_range")) {
                coh_range_add(st.dev_dirty, range.offset, range.length);
            }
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
            BufCoh state;
            coh_range_add(state.host_dirty, 0, sz);
            buf_coh()[hbuf_] = std::move(state);
        }
    }
};
}  // namespace ext

// ---------------------------------------------------------------------------
// run / runlist
// ---------------------------------------------------------------------------
// Gated host->device flush for a dispatch's bindings. Each binding flushes
// only the host-dirty ranges it covers. A second slice of the same allocation
// keeps its own dirty range for a later dispatch. Device-owned ranges are not
// flushed, so a stale host copy cannot clobber them.
inline bool hrx_h2d_bindings(const std::vector<hrx_buffer_ref_t>& binds) {
    bool err = false;
    std::lock_guard<std::mutex> lk(buf_coh_mu());
    auto& coh = buf_coh();
    for (const auto& b : binds) {
        if (!b.buffer || b.length == 0) continue;
        BufCoh& st = coh[b.buffer];
        std::vector<coh_range> pending =
            coh_range_take(st.host_dirty, b.offset, b.length);
        for (const coh_range& range : pending) {
            hrx_status_t s =
                hrx_buffer_flush_range(b.buffer, range.offset, range.length);
            if (hrx_report(s, "run::record hrx_buffer_flush_range")) {
                coh_range_add(st.host_dirty, range.offset, range.length);
                err = true;
            }
        }
    }
    return err;
}

// After a dispatch completes, the device holds the freshest copy of every bound
// range. Drop that range from host_dirty and record it as dev_dirty so the next
// host read of the same range invalidates. A sibling slice is unchanged.
// Every binding is treated as a potential output. An extra dev_dirty range only
// triggers a redundant invalidate of those bytes.
inline void hrx_mark_dispatched(const std::vector<hrx_buffer_ref_t>& binds) {
    std::lock_guard<std::mutex> lk(buf_coh_mu());
    auto& coh = buf_coh();
    for (const auto& b : binds) {
        if (!b.buffer || b.length == 0) continue;
        BufCoh& st = coh[b.buffer];
        coh_range_take(st.host_dirty, b.offset, b.length);
        coh_range_add(st.dev_dirty, b.offset, b.length);
    }
}

class run {
public:
    hrx_executable_t exe_ = nullptr;
    uint32_t ord_ = 0;
    std::vector<hrx_buffer_ref_t> binds_;
    bool submitted_ = false;
    bool flushed_ = false;
    bool submit_error_ = false;

    run() = default;
    explicit run(hrx_executable_t exe, uint32_t ord) : exe_(exe), ord_(ord) {}

    void add_binding(hrx_buffer_t b, size_t size) {
        binds_.push_back({b, 0, size});
    }

    void add_binding(const bo& b) {
        binds_.push_back({b.handle(), b.bind_offset_, b.size()});
    }

    bool record() {
        submitted_ = false;
        flushed_ = false;
        submit_error_ = false;
        if (!exe_) {
            std::fprintf(stderr, "[hrx][ERROR] run::record with null executable\n");
            submit_error_ = true;
            return false;
        }
        // Zero bindings is valid: RTP/control-only runs such as
        // set_layer_rtp.create_run() and gemma4e layer_pre_load.create_run().
        // Opcode scalars live in the TXN stream, not as BO bindings.
        if (hrx_h2d_bindings(binds_)) {
            submit_error_ = true;
            return false;
        }
        hrx_dispatch_config_t cfg = {{1, 1, 1}, {1, 1, 1}, 0};
        hrx_status_t s = hrx_stream_dispatch(rt().stream, exe_, ord_, &cfg,
                                             nullptr, 0, binds_.data(),
                                             binds_.size(), HRX_DISPATCH_FLAG_NONE);
        if (hrx_report(s, "run::record hrx_stream_dispatch")) {
            submit_error_ = true;
            return false;
        }
        submitted_ = true;
        return true;
    }

    void start() {
        if (!record()) return;
        hrx_status_t s = hrx_stream_flush(rt().stream);
        if (hrx_report(s, "run::start hrx_stream_flush")) {
            submit_error_ = true;
            return;
        }
        flushed_ = true;
        ph_accum().note_flush();  // device starts executing at submit
    }

    ert_cmd_state wait() {
        if (submit_error_) return ERT_CMD_STATE_ERROR;
        if (!flushed_) {
            return submitted_ ? ERT_CMD_STATE_ERROR : ERT_CMD_STATE_COMPLETED;
        }
        hrx_status_t s = timed_stream_wait();
        bool err = hrx_report(s, "run::wait hrx_stream_wait");
        if (!err && submitted_) hrx_mark_dispatched(binds_);
        return err ? ERT_CMD_STATE_ERROR : ERT_CMD_STATE_COMPLETED;
    }
};

class runlist {
public:
    std::vector<run> runs_;
    bool flushed_ = false;
    bool submit_error_ = false;

    runlist() = default;
    explicit runlist(const hw_context& /*ctx*/) {}

    void add(const run& r) { runs_.push_back(r); }
    void add(run&& r) { runs_.push_back(std::move(r)); }
    void reset() {
        runs_.clear();
        flushed_ = false;
        submit_error_ = false;
    }

    void execute() {
        flushed_ = false;
        submit_error_ = false;
        bool any_submitted = false;
        for (auto& r : runs_) {
            if (r.record()) {
                any_submitted = true;
            } else {
                submit_error_ = true;
            }
        }
        if (!any_submitted) return;
        hrx_status_t s = hrx_stream_flush(rt().stream);
        if (hrx_report(s, "runlist::execute hrx_stream_flush")) {
            submit_error_ = true;
            return;
        }
        flushed_ = true;
        ph_accum().note_flush();  // device starts executing at submit
    }
    ert_cmd_state wait() {
        if (!flushed_) {
            return submit_error_ ? ERT_CMD_STATE_ERROR : ERT_CMD_STATE_COMPLETED;
        }
        hrx_status_t s = timed_stream_wait();
        bool err = hrx_report(s, "runlist::wait hrx_stream_wait");
        if (!err) {
            for (auto& r : runs_) {
                if (r.submitted_) hrx_mark_dispatched(r.binds_);
            }
        }
        return (submit_error_ || err) ? ERT_CMD_STATE_ERROR : ERT_CMD_STATE_COMPLETED;
    }
};

}  // namespace hrx
