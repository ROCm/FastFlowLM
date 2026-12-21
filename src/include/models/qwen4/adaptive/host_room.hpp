/// \file host_room.hpp
/// \brief Pre-activation Windows host counters; no driver, adapter or runtime query.
#pragma once

#include "models/qwen4/adaptive/admission.hpp"

#include <windows.h>
#include <psapi.h>

namespace flm::qwen4::adaptive {

inline Headroom host_room(uint64_t identity, uint64_t oldest_ms, const MEMORYSTATUSEX& m,
                          const PERFORMANCE_INFORMATION& p, std::optional<bool> in_job) {
    Headroom room{identity, oldest_ms, {}};
    if (m.ullTotalPhys && m.ullAvailPhys <= m.ullTotalPhys)
        room.available[static_cast<size_t>(Resource::PhysicalDdr)] = m.ullAvailPhys;
    // A single Job query cannot establish every ancestor's remaining limit.
    if (in_job == false && m.ullTotalPageFile && m.ullAvailPageFile <= m.ullTotalPageFile)
        room.available[static_cast<size_t>(Resource::ProcessCommit)] = m.ullAvailPageFile;
    if (p.PageSize && p.CommitLimit && p.CommitTotal <= p.CommitLimit &&
        p.CommitLimit <= UINT64_MAX / p.PageSize)
        room.available[static_cast<size_t>(Resource::SystemCommit)] =
            (p.CommitLimit - p.CommitTotal) * p.PageSize;
    return room;
}

inline Headroom observe_host_room(uint64_t identity) {
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    PERFORMANCE_INFORMATION perf{};
    perf.cb = sizeof(perf);
    BOOL job = FALSE;
    const auto oldest = GetTickCount64();
    if (!GlobalMemoryStatusEx(&memory)) memory = {};
    if (!GetPerformanceInfo(&perf, sizeof(perf))) perf = {};
    std::optional<bool> in_job;
    if (IsProcessInJob(GetCurrentProcess(), nullptr, &job)) in_job = job != FALSE;
    return host_room(identity, oldest, memory, perf, in_job);
}

} // namespace flm::qwen4::adaptive
