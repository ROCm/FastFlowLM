/// \file npu_mem_probe.cpp
/// \brief TEMPORARY, read-only probe of how much memory the NPU can map
///        (lemonade-sdk/lemonade#839). Not part of FastFlowLM; delete with the
///        tmp-npu-memory-probe workflow.
///
/// It only reads system state and allocates/frees buffer objects in its own
/// process: no registry writes, no driver or device configuration, no reboot.
/// Every buffer is released (RAII) before it exits, and the operating system
/// reclaims anything left if it is killed.
///
/// What it does:
///   1. Prints total/available physical RAM.
///   2. (Windows) Enumerates DXCore compute/ML adapters and prints what the
///      driver *reports*: dedicated/shared memory and the per-process
///      memory budget of each segment group.
///   3. Opens xrt::device(0) and allocates buffer objects in chunks
///      (default 256 MB, halving down to 16 MB on failure) until the driver
///      refuses, a safety cap is hit, or the time limit expires. That total
///      is the *measured* NPU-mappable cap for the chosen allocation mode.
///   4. Frees everything and prints a machine-readable RESULT line.
///
/// Modes:
///   ext        xrt::ext::bo(device, size): what FLM uses for weights.
///   host_only  xrt::bo(device, size, xrt::bo::flags::host_only, 0).
///
/// Usage: npu_mem_probe [--mode ext|host_only] [--chunk-mb N] [--min-chunk-mb N]
///                      [--max-ram-frac F] [--min-free-mb N] [--time-limit-s N]
///                      [--no-touch] [--report-only]

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <initguid.h>
#  include <dxcore.h>
#else
#  include <unistd.h>
#endif

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/experimental/xrt_ext.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr uint64_t kMiB = 1024ull * 1024ull;

struct RamInfo {
    uint64_t total = 0;
    uint64_t avail = 0;
};

RamInfo query_ram() {
    RamInfo r;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        r.total = ms.ullTotalPhys;
        r.avail = ms.ullAvailPhys;
    }
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long avail = sysconf(_SC_AVPHYS_PAGES);
    long psz = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psz > 0) r.total = uint64_t(pages) * uint64_t(psz);
    if (avail > 0 && psz > 0) r.avail = uint64_t(avail) * uint64_t(psz);
#endif
    return r;
}

double gib(uint64_t b) { return double(b) / kGiB; }

#ifdef _WIN32
// Defined locally so the probe builds against older Windows SDKs too. A GUID
// unknown to the installed DXCore just enumerates no adapters.
// {b71b0d41-1088-422f-a27c-0250b7d3a988}
DEFINE_GUID(PROBE_ATTR_GENERIC_ML, 0xb71b0d41, 0x1088, 0x422f, 0xa2, 0x7c, 0x02, 0x50, 0xb7, 0xd3, 0xa9, 0x88);
// {248e2800-a793-4724-abaa-23a6de1be090}
DEFINE_GUID(PROBE_ATTR_CORE_COMPUTE, 0x248e2800, 0xa793, 0x4724, 0xab, 0xaa, 0x23, 0xa6, 0xde, 0x1b, 0xe0, 0x90);

template <typename T>
bool get_prop(IDXCoreAdapter* a, DXCoreAdapterProperty p, T& out) {
    if (!a->IsPropertySupported(p)) return false;
    return SUCCEEDED(a->GetProperty(p, sizeof(T), &out));
}

std::string get_desc(IDXCoreAdapter* a) {
    if (!a->IsPropertySupported(DXCoreAdapterProperty::DriverDescription)) return "?";
    size_t sz = 0;
    if (FAILED(a->GetPropertySize(DXCoreAdapterProperty::DriverDescription, &sz)) || sz == 0) return "?";
    std::string s(sz, '\0');
    if (FAILED(a->GetProperty(DXCoreAdapterProperty::DriverDescription, sz, s.data()))) return "?";
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

void print_budget(IDXCoreAdapter* a, const char* indent) {
    if (!a->IsQueryStateSupported(DXCoreAdapterState::AdapterMemoryBudget)) {
        std::printf("%sAdapterMemoryBudget: not supported\n", indent);
        return;
    }
    const struct { DXCoreSegmentGroup g; const char* name; } groups[] = {
        {DXCoreSegmentGroup::Local, "Local"},
        {DXCoreSegmentGroup::NonLocal, "NonLocal"},
    };
    for (const auto& g : groups) {
        DXCoreAdapterMemoryBudgetNodeSegmentGroup in{};
        in.nodeIndex = 0;
        in.segmentGroup = g.g;
        DXCoreAdapterMemoryBudget b{};
        HRESULT hr = a->QueryState(DXCoreAdapterState::AdapterMemoryBudget, sizeof(in), &in, sizeof(b), &b);
        if (FAILED(hr)) {
            std::printf("%sbudget[%s]: QueryState failed hr=0x%08lx\n", indent, g.name, (unsigned long)hr);
            continue;
        }
        std::printf("%sbudget[%s]: budget=%.2f GiB usage=%.2f GiB availForReservation=%.2f GiB reservation=%.2f GiB\n",
                    indent, g.name, gib(b.budget), gib(b.currentUsage), gib(b.availableForReservation),
                    gib(b.currentReservation));
    }
}

/// Reported (not measured) values from DXCore. phase is printed as a tag.
void report_dxcore(const char* phase) {
    IDXCoreAdapterFactory* factory = nullptr;
    if (FAILED(DXCoreCreateAdapterFactory(__uuidof(IDXCoreAdapterFactory), reinterpret_cast<void**>(&factory)))) {
        std::printf("[dxcore:%s] DXCoreCreateAdapterFactory failed\n", phase);
        return;
    }
    const struct { const GUID* g; const char* name; } attrs[] = {
        {&PROBE_ATTR_GENERIC_ML, "GENERIC_ML"},
        {&PROBE_ATTR_CORE_COMPUTE, "CORE_COMPUTE"},
    };
    for (const auto& at : attrs) {
        IDXCoreAdapterList* list = nullptr;
        if (FAILED(factory->CreateAdapterList(1, at.g, __uuidof(IDXCoreAdapterList), reinterpret_cast<void**>(&list)))) {
            std::printf("[dxcore:%s] %s: CreateAdapterList failed\n", phase, at.name);
            continue;
        }
        uint32_t n = list->GetAdapterCount();
        std::printf("[dxcore:%s] %s adapters: %u\n", phase, at.name, n);
        for (uint32_t i = 0; i < n; ++i) {
            IDXCoreAdapter* a = nullptr;
            if (FAILED(list->GetAdapter(i, __uuidof(IDXCoreAdapter), reinterpret_cast<void**>(&a)))) continue;
            uint64_t ded = 0, dsys = 0, shared = 0, drv = 0;
            DXCoreHardwareID hw{};
            get_prop(a, DXCoreAdapterProperty::DedicatedAdapterMemory, ded);
            get_prop(a, DXCoreAdapterProperty::DedicatedSystemMemory, dsys);
            get_prop(a, DXCoreAdapterProperty::SharedSystemMemory, shared);
            get_prop(a, DXCoreAdapterProperty::DriverVersion, drv);
            get_prop(a, DXCoreAdapterProperty::HardwareID, hw);
            std::printf("[dxcore:%s]   #%u \"%s\" ven=0x%04x dev=0x%04x rev=0x%02x drv=%u.%u.%u.%u\n", phase, i,
                        get_desc(a).c_str(), hw.vendorID, hw.deviceID, hw.revision,
                        unsigned((drv >> 48) & 0xffff), unsigned((drv >> 32) & 0xffff),
                        unsigned((drv >> 16) & 0xffff), unsigned(drv & 0xffff));
            std::printf("[dxcore:%s]     REPORTED dedicatedAdapter=%.2f GiB dedicatedSystem=%.2f GiB sharedSystem=%.2f GiB\n",
                        phase, gib(ded), gib(dsys), gib(shared));
            std::string indent = std::string("[dxcore:") + phase + "]     ";
            print_budget(a, indent.c_str());
            a->Release();
        }
        list->Release();
    }
    factory->Release();
}
#else
void report_dxcore(const char*) {}
#endif

struct Args {
    std::string mode = "ext";
    uint64_t chunk = 256 * kMiB;
    uint64_t min_chunk = 16 * kMiB;
    double max_ram_frac = 0.85;
    uint64_t min_free = 1536 * kMiB;
    int time_limit_s = 360;
    bool touch = true;
    bool report_only = false;
};

bool parse(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", what); std::exit(2); }
            return argv[++i];
        };
        if (s == "--mode") a.mode = next("--mode");
        else if (s == "--chunk-mb") a.chunk = std::strtoull(next("--chunk-mb"), nullptr, 10) * kMiB;
        else if (s == "--min-chunk-mb") a.min_chunk = std::strtoull(next("--min-chunk-mb"), nullptr, 10) * kMiB;
        else if (s == "--max-ram-frac") a.max_ram_frac = std::atof(next("--max-ram-frac"));
        else if (s == "--min-free-mb") a.min_free = std::strtoull(next("--min-free-mb"), nullptr, 10) * kMiB;
        else if (s == "--time-limit-s") a.time_limit_s = std::atoi(next("--time-limit-s"));
        else if (s == "--no-touch") a.touch = false;
        else if (s == "--report-only") a.report_only = true;
        else { std::fprintf(stderr, "unknown argument %s\n", s.c_str()); return false; }
    }
    if (a.mode != "ext" && a.mode != "host_only") { std::fprintf(stderr, "bad --mode\n"); return false; }
    if (a.chunk == 0 || a.min_chunk == 0 || a.min_chunk > a.chunk) { std::fprintf(stderr, "bad chunk sizes\n"); return false; }
    if (a.max_ram_frac <= 0.0 || a.max_ram_frac > 0.95) { std::fprintf(stderr, "--max-ram-frac must be in (0, 0.95]\n"); return false; }
    return true;
}

std::unique_ptr<xrt::bo> alloc_one(const xrt::device& dev, const std::string& mode, uint64_t sz) {
    if (mode == "ext") return std::make_unique<xrt::ext::bo>(dev, size_t(sz));
    // Typed flags so the xrt::device overload is chosen, not the deprecated
    // xclDeviceHandle one via implicit conversion.
    return std::make_unique<xrt::bo>(dev, size_t(sz), xrt::bo::flags::host_only, 0u);
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    if (!parse(argc, argv, args)) return 2;
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    RamInfo ram0 = query_ram();
    std::printf("RAM total=%.2f GiB available=%.2f GiB\n", gib(ram0.total), gib(ram0.avail));
    report_dxcore("before");
    if (args.report_only) return 0;
    if (ram0.total == 0) { std::fprintf(stderr, "could not read physical RAM size\n"); return 1; }

    const uint64_t cap = uint64_t(double(ram0.total) * args.max_ram_frac);
    std::printf("mode=%s chunk=%llu MiB min_chunk=%llu MiB safety_cap=%.2f GiB (%.0f%% of RAM) min_free=%llu MiB touch=%d\n",
                args.mode.c_str(), (unsigned long long)(args.chunk / kMiB), (unsigned long long)(args.min_chunk / kMiB),
                gib(cap), args.max_ram_frac * 100.0, (unsigned long long)(args.min_free / kMiB), int(args.touch));

    int rc = 0;
    uint64_t total = 0;
    std::string stop_reason = "unknown";
    std::string last_error;
    double elapsed = 0.0;
    {
        std::unique_ptr<xrt::device> dev;
        try {
            dev = std::make_unique<xrt::device>(0u);
        } catch (const std::exception& e) {
            std::printf("RESULT mode=%s status=no_device error=\"%s\"\n", args.mode.c_str(), e.what());
            return 1;
        }

        std::vector<std::unique_ptr<xrt::bo>> bos;
        uint64_t chunk = args.chunk;
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t next_report = 4ull * 1024 * kMiB;
        while (true) {
            elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed > args.time_limit_s) { stop_reason = "time_limit"; break; }
            if (total + chunk > cap) {
                if (chunk / 2 >= args.min_chunk) { chunk /= 2; continue; }
                stop_reason = "safety_cap";
                break;
            }
            RamInfo r = query_ram();
            if (r.avail != 0 && r.avail < args.min_free + chunk) {
                if (chunk / 2 >= args.min_chunk) { chunk /= 2; continue; }
                stop_reason = "low_free_ram";
                break;
            }
            std::unique_ptr<xrt::bo> bo;
            try {
                bo = alloc_one(*dev, args.mode, chunk);
                if (args.touch) {
                    // Write one byte per 4 KiB page so lazily-backed memory is
                    // actually committed and counted.
                    auto* p = bo->map<volatile uint8_t*>();
                    for (uint64_t off = 0; off < chunk; off += 4096) p[off] = uint8_t(off >> 12);
                }
            } catch (const std::exception& e) {
                last_error = e.what();
                bo.reset();
                if (chunk / 2 >= args.min_chunk) {
                    std::printf("  alloc of %llu MiB failed at total %.2f GiB (%s); halving\n",
                                (unsigned long long)(chunk / kMiB), gib(total), e.what());
                    chunk /= 2;
                    continue;
                }
                stop_reason = "driver_refused";
                break;
            }
            bos.push_back(std::move(bo));
            total += chunk;
            if (total >= next_report) {
                std::printf("  allocated %.2f GiB in %zu buffers (%.1f s)\n", gib(total), bos.size(), elapsed);
                next_report += 4ull * 1024 * kMiB;
            }
        }

        RamInfo r1 = query_ram();
        std::printf("peak: allocated %.2f GiB in %zu buffers; RAM available now %.2f GiB\n", gib(total), bos.size(),
                    gib(r1.avail));
        report_dxcore("at_peak");

        // Free everything (also done by RAII on any exit path).
        bos.clear();
        dev.reset();
    }
    RamInfo r2 = query_ram();
    std::printf("freed all buffers; RAM available now %.2f GiB\n", gib(r2.avail));
    report_dxcore("after_free");

    const double pct = ram0.total ? 100.0 * double(total) / double(ram0.total) : 0.0;
    if (total == 0) {
        // Not a cap of 0: the very first allocation never succeeded (wrong
        // overload, NPU busy, XRT error...). Report it as a failure.
        std::printf("RESULT mode=%s status=alloc_failed measured_gib=n/a visible_ram_gib=%.2f stop=%s seconds=%.1f last_error=\"%s\"\n",
                    args.mode.c_str(), gib(ram0.total), stop_reason.c_str(), elapsed, last_error.c_str());
        return 3;
    }
    std::printf("RESULT mode=%s status=ok measured_gib=%.2f visible_ram_gib=%.2f pct_of_visible_ram=%.1f stop=%s seconds=%.1f last_error=\"%s\"\n",
                args.mode.c_str(), gib(total), gib(ram0.total), pct, stop_reason.c_str(), elapsed, last_error.c_str());
    if (stop_reason == "safety_cap" || stop_reason == "low_free_ram" || stop_reason == "time_limit")
        std::printf("NOTE: stopped by the probe's own limit (%s), so the driver cap is at least %.2f GiB, not exactly that.\n",
                    stop_reason.c_str(), gib(total));
    return rc;
}
