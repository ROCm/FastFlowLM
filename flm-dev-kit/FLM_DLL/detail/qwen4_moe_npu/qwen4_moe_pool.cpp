// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_pool.cpp
/// \brief where the pool's threads run (qwen4_moe_pool.hpp: pool_pin, pin_part)
#include "qwen4_moe_pool.hpp"

#include <cstdlib>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace q4m {

#ifdef _WIN32
namespace {

/// \brief the process's logical CPUs (of its processor group) one per core, then the cores' second threads
const std::vector<int>& cpu_order() {
    static const std::vector<int> order = [] {
        std::vector<int> out;
        DWORD_PTR proc = 0, sys = 0;
        if (!GetProcessAffinityMask(GetCurrentProcess(), &proc, &sys)) return out;
        USHORT group = 0, count = 1;
        if (!GetProcessGroupAffinity(GetCurrentProcess(), &count, &group)) return out;
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        std::vector<char> buf(len);
        if (!len || !GetLogicalProcessorInformationEx(RelationProcessorCore,
                                                      reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data()), &len))
            return out;
        std::vector<std::vector<int>> cores;
        for (DWORD off = 0; off < len;) {
            const auto* r = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
            off += r->Size;
            if (r->Processor.GroupMask[0].Group != group) continue;
            std::vector<int> cpus;
            for (int i = 0; i < (int)(8 * sizeof(KAFFINITY)); i++)
                if ((r->Processor.GroupMask[0].Mask & proc) >> i & 1) cpus.push_back(i);
            if (!cpus.empty()) cores.push_back(cpus);
        }
        for (size_t s = 0;; s++) {
            const size_t n = out.size();
            for (const auto& c : cores)
                if (s < c.size()) out.push_back(c[s]);
            if (out.size() == n) break;
        }
        return out;
    }();
    return order;
}

}  // namespace

bool pool_pin() {
    static const bool on = [] {
        const char* e = std::getenv("Q4M_POOL_PIN");
        if (e && std::atoi(e) == 0) return false;
        return pool_threads() <= (int)cpu_order().size();
    }();
    return on;
}

void pin_part(int p) {
    if (!pool_pin()) return;
    const std::vector<int>& order = cpu_order();
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << order[(size_t)p % order.size()]);
}

#else

bool pool_pin() { return false; }

void pin_part(int) {}

#endif

}  // namespace q4m
