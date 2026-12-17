#include "AutoModel/context_length.hpp"
#include "model_residency.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace flm::residency;
static_assert(slot_for(1, "gpu") == 0 && slot_for(1, "npu") == 0);
static_assert(slot_for(2, "gpu") == 1 && slot_for(2, "npu") == 0 && slot_for(2, "") == 0);
static_assert(!fallback_reason(22528, 16384, true)); // exactly enough
static_assert(fallback_reason(22527, 16384, true) != nullptr);
static_assert(fallback_reason(0, 16384, true) != nullptr);
static_assert(fallback_reason(65536, 0, true) != nullptr);
static_assert(fallback_reason(65536, 8192, false) != nullptr);
static_assert(fallback_reason(8192, std::numeric_limits<std::uint64_t>::max(), true) != nullptr);

namespace {
constexpr bool reason_is(const char* actual, std::string_view expected) {
    return actual != nullptr && std::string_view(actual) == expected;
}

constexpr SettingsEligibility base_settings(long long effective_ctx = 32768, long long default_ctx = 32768) {
    return SettingsEligibility{
        .max_loaded_models = 2,
        .builtin_frontend = true,
        .builtin_backend = true,
        .has_device = true,
        .effective_ctx = effective_ctx,
        .default_ctx = default_ctx,
        .prefix_slots = -1,
        .prefix_cache_mb = -1,
        .prefix_min_gain = -1,
        .prefix_min_boundary = -1,
        .prefill_chunk_len_arg = -1,
    };
}

template <class Mutate>
constexpr bool calibrated_with(Mutate mutate) {
    auto s = base_settings();
    mutate(s);
    return settings_calibrated(s);
}
}  // namespace

// Headroom boundaries and fallback reasons for Gemma 3 4B calibrated peaks (13312 NPU, 14336 GPU).
static_assert(reason_is(fallback_reason(0, 13312, true), "host headroom unavailable"));
static_assert(reason_is(fallback_reason(0, 14336, true), "host headroom unavailable"));
static_assert(reason_is(fallback_reason(13312 + 6143, 13312, true), "insufficient host headroom"));
static_assert(!fallback_reason(13312 + 6144, 13312, true));
static_assert(reason_is(fallback_reason(14336 + 6143, 14336, true), "insufficient host headroom"));
static_assert(!fallback_reason(14336 + 6144, 14336, true));
static_assert(reason_is(fallback_reason(65536, 0, true), "uncalibrated model or settings"));
static_assert(reason_is(fallback_reason(65536, 13312, false), "uncalibrated model or settings"));

// Settings eligibility: baseline and every unsupported override.
static_assert(settings_calibrated(base_settings()));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.max_loaded_models = 1; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.builtin_frontend = false; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.builtin_backend = false; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.has_device = false; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.prefix_slots = 4; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.prefix_cache_mb = 512; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.prefix_min_gain = 64; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.prefix_min_boundary = 256; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.prefill_chunk_len_arg = 2048; }));

// Context ceiling checks.
static_assert(settings_calibrated(base_settings(4096, 32768)));
static_assert(settings_calibrated(base_settings(32768, 32768)));
static_assert(!settings_calibrated(base_settings(32769, 32768)));
static_assert(!settings_calibrated(base_settings(0, 32768)));
static_assert(!settings_calibrated(base_settings(-1, 32768)));
static_assert(!settings_calibrated(base_settings(4096, 0)));

// Peer residency group compatibility.
static_assert(peers_compatible("", ""));
static_assert(peers_compatible("gemma3", "gemma3"));
static_assert(!peers_compatible("gemma3", ""));
static_assert(!peers_compatible("", "gemma3"));
static_assert(!peers_compatible("gemma3", "qwen3.5"));
static_assert(!fallback_reason(65536, 10240, true && peers_compatible("", "")));
static_assert(!fallback_reason(65536, 13312, true && peers_compatible("gemma3", "gemma3")));
static_assert(reason_is(fallback_reason(65536, 13312, true && peers_compatible("gemma3", "")), "uncalibrated model or settings"));
static_assert(reason_is(fallback_reason(65536, 10240, true && peers_compatible("", "gemma3")), "uncalibrated model or settings"));
static_assert(reason_is(fallback_reason(65536, 13312, true && peers_compatible("gemma3", "qwen3.5")), "uncalibrated model or settings"));

// Linux /proc/meminfo reading.
static_assert(mem_available_mib("MemTotal:       65536000 kB\nMemFree:        1000 kB\nMemAvailable:   58720256 kB\nSwapTotal:             0 kB\nSwapFree:              0 kB\n") == 57344);
static_assert(mem_available_mib("MemAvailable:   23068672 kB\n") == 22528); // 16384 + 6144 MiB
static_assert(mem_available_mib("MemAvailable: 23068672 kB") == 22528);     // no trailing newline
static_assert(mem_available_mib("MemAvailable:\t1024 kB\n") == 1);
static_assert(mem_available_mib("MemAvailable: 1023 kB\n") == 0);           // rounds down
static_assert(mem_available_mib("") == 0);
static_assert(mem_available_mib("MemTotal: 100 kB\nMemFree: 50 kB\n") == 0);   // field missing
static_assert(mem_available_mib("XMemAvailable: 9999999 kB\n") == 0);          // other key
static_assert(mem_available_mib("MemAvailable:\n") == 0);                      // no number
static_assert(mem_available_mib("MemAvailable: abc kB\n") == 0);
static_assert(mem_available_mib("MemAvailable: 1024\n") == 0);                 // no unit
static_assert(mem_available_mib("MemAvailable: 1024 MB\n") == 0);              // unexpected unit
static_assert(mem_available_mib("MemAvailable: 99999999999999999999999 kB\n") == 0); // overflow
// Swap does not enter the reading, so a host without swap is not seen as having no memory.
static_assert(mem_available_mib("MemAvailable: 58720256 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n") == 57344);
// The calibrated pair on a 64 GB Linux host (about 56 GiB available): either one loads next to the other.
static_assert(!fallback_reason(mem_available_mib("MemAvailable: 59000000 kB\n"), 10240, true));
static_assert(!fallback_reason(mem_available_mib("MemAvailable: 59000000 kB\n"), 16384, true));
// An unreadable meminfo still switches instead of co-loading.
static_assert(reason_is(fallback_reason(mem_available_mib("garbage"), 10240, true), "host headroom unavailable"));

int main() {
#ifdef __linux__
    {
        std::ifstream meminfo("/proc/meminfo");
        const std::string text((std::istreambuf_iterator<char>(meminfo)), std::istreambuf_iterator<char>());
        if (!mem_available_mib(text)) return 8; // the real file must parse
    }
#endif
    // Exercise production flm::context_length_for resolution against Gemma 3 4B NPU/GPU defaults.
    const nlohmann::json gemma_npu = {{"default_context_length", 65536}};
    const nlohmann::json gemma_gpu = {{"default_context_length", 32768}};
    if (!settings_calibrated(base_settings(flm::context_length_for(gemma_npu, -1), 65536))) return 10;
    if (!settings_calibrated(base_settings(flm::context_length_for(gemma_gpu, -1), 32768))) return 11;
    if (!settings_calibrated(base_settings(flm::context_length_for(gemma_gpu, 4096), 32768))) return 12;
    if (settings_calibrated(base_settings(flm::context_length_for(gemma_gpu, 65536), 32768))) return 13;
    if (settings_calibrated(base_settings(flm::context_length_for(gemma_npu, 65537), 65536))) return 14;

    int tries = 0, evictions = 0;
    auto evict = [&] { ++evictions; };
    auto once = [&] { if (++tries == 1) throw std::bad_alloc(); return 7; };
    if (load_with_peer_retry(once, true, evict) != 7 || tries != 2 || evictions != 1) return 1;
    tries = evictions = 0;
    try { load_with_peer_retry(once, false, evict); return 2; } catch (const std::bad_alloc&) {}
    if (tries != 1 || evictions) return 3;
    tries = 0;
    bool failed = false;
    try { load_with_peer_retry([&]() -> int { ++tries; throw std::logic_error("bad package"); }, true, evict); }
    catch (const std::logic_error&) { failed = true; }
    if (!failed || tries != 1 || evictions) return 5;
    tries = 0;
    failed = false;
    try { load_with_peer_retry([&]() -> int { ++tries; throw std::bad_alloc(); }, true, evict); }
    catch (const std::bad_alloc&) { failed = true; }
    return failed && tries == 2 && evictions == 1 ? 0 : 7;
}
