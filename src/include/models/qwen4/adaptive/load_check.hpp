/// \file load_check.hpp
/// \brief The checks made once per load: runtime version, GPU architecture and free memory. No device calls.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace flm::qwen4::adaptive {

// major * 10000000 + minor * 100000 + patch, as hipRuntimeGetVersion reports it.
inline constexpr int kMinimumHip = 70200000;

inline std::string hip_version_text(int version) {
    return std::to_string(version / 10000000) + '.' + std::to_string(version / 100000 % 100) + '.' +
           std::to_string(version % 100000);
}

/// HIP appends feature flags after a colon, as in "gfx1150:xnack-". Only this
/// architecture's kernels exist.
inline bool supported_gpu(std::string_view arch) { return arch.substr(0, arch.find(':')) == "gfx1150"; }

/// Peaks measured on a Radeon 890M were 3.8 GiB of GPU memory and 0.6 GiB of
/// process memory. The estimates are a guide, not a limit.
inline constexpr uint64_t kGiB = 1ULL << 30;
inline constexpr uint64_t kLoadMargin = kGiB, kGpuNeed = 4 * kGiB + kLoadMargin, kRamNeed = kGiB + kLoadMargin;

/// An empty value is a counter that could not be read.
struct MemoryReading {
    // HIP on Windows counts only what this process allocated. On a GPU that
    // shares the PC's memory, its total also includes shared memory: RAM.
    std::optional<uint64_t> hip_free, hip_total;
    // The memory set aside for the GPU, and its use by every process.
    std::optional<uint64_t> dedicated, used, ram;
    uint64_t need = kGpuNeed;

    /// Free memory of the GPU's own, plus the shared memory that RAM can give.
    std::optional<uint64_t> gpu() const {
        if (!hip_total || !dedicated || !used) // HIP alone can prove a shortage, never enough room
            return hip_free && *hip_free < need ? hip_free : std::nullopt;
        const auto shared = *hip_total - std::min(*hip_total, *dedicated);
        const auto spare = ram ? *ram - std::min(*ram, kRamNeed) : shared;
        const auto left = *dedicated - std::min(*dedicated, *used) + std::min(shared, spare);
        return std::min(left, hip_free.value_or(left));
    }
    bool complete() const { return hip_total && dedicated && used && ram; }
    bool enough() const { return gpu().value_or(need) >= need && ram.value_or(kRamNeed) >= kRamNeed; }

    std::string text() const {
        const auto item = [](const char* name, std::optional<uint64_t> bytes, uint64_t need) {
            char line[96];
            if (bytes)
                std::snprintf(line, sizeof(line), "%s %.2f GiB free, %.0f GiB needed", name,
                              static_cast<double>(*bytes) / kGiB, static_cast<double>(need) / kGiB);
            else
                std::snprintf(line, sizeof(line), "%s unknown, %.0f GiB needed", name, static_cast<double>(need) / kGiB);
            return std::string(line);
        };
        return item("GPU memory", gpu(), need) + "; " + item("RAM", ram, kRamNeed);
    }
};

/// A reading can be low for a moment or, at first, incomplete. Read for a few
/// seconds before refusing. An unknown value never refuses.
inline MemoryReading check_load_memory(auto&& read, auto&& wait) {
    MemoryReading now = read();
    for (int left = 10; left && !(now.enough() && now.complete()); --left) {
        wait();
        now = read();
    }
    if (!now.enough()) throw std::runtime_error("adaptive-moe: not enough free memory to load the model: " + now.text());
    return now;
}

} // namespace flm::qwen4::adaptive
