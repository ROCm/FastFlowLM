#include "model_residency.hpp"
#include <limits>
#include <stdexcept>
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

constexpr SettingsEligibility base_settings(long long effective_ctx = 32768, long long calibrated_max_ctx = 32768) {
    return SettingsEligibility{
        .max_loaded_models = 2,
        .builtin_frontend = true,
        .builtin_backend = true,
        .has_device = true,
        .effective_ctx = effective_ctx,
        .calibrated_max_ctx = calibrated_max_ctx,
        .prefix_slots = -1,
        .prefix_cache_mb = -1,
        .prefix_min_gain = -1,
        .prefill_chunk_len_arg = -1,
        .img_pre_resize = kDefaultImgPreResize,
    };
}

constexpr long long resolve_effective_ctx(int ctx_arg, long long default_ctx) {
    return ctx_arg >= 0 ? ctx_arg : default_ctx;
}

template <class Mutate>
constexpr bool calibrated_with(Mutate mutate) {
    auto s = base_settings();
    mutate(s);
    return settings_calibrated(s);
}
}  // namespace

// Headroom boundaries and fallback reasons for Gemma 3 4B calibrated peaks (11264 NPU, 14336 GPU).
static_assert(reason_is(fallback_reason(0, 11264, true, "gemma3", "gemma3"), "host headroom unavailable"));
static_assert(reason_is(fallback_reason(0, 14336, true, "gemma3", "gemma3"), "host headroom unavailable"));
static_assert(reason_is(fallback_reason(11264 + 6143, 11264, true, "gemma3", "gemma3"), "insufficient host headroom"));
static_assert(!fallback_reason(11264 + 6144, 11264, true, "gemma3", "gemma3"));
static_assert(reason_is(fallback_reason(14336 + 6143, 14336, true, "gemma3", "gemma3"), "insufficient host headroom"));
static_assert(!fallback_reason(14336 + 6144, 14336, true, "gemma3", "gemma3"));
static_assert(reason_is(fallback_reason(65536, 0, true, "gemma3", "gemma3"), "uncalibrated model or settings"));
static_assert(reason_is(fallback_reason(65536, 11264, false, "gemma3", "gemma3"), "uncalibrated model or settings"));

// Settings eligibility: baseline and every unsupported override.
static_assert(settings_calibrated(base_settings()));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.max_loaded_models = 1; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.builtin_frontend = false; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.builtin_backend = false; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.has_device = false; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.prefix_slots = 4; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.prefix_cache_mb = 512; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.prefix_min_gain = 64; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.prefill_chunk_len_arg = 2048; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.img_pre_resize = 0; }));
static_assert(!calibrated_with([](SettingsEligibility& s) { s.img_pre_resize = 3; }));

// Context ceiling checks, including default -1 resolving to 65536 against narrower vs matching ceiling.
static_assert(settings_calibrated(base_settings(4096, 32768)));
static_assert(settings_calibrated(base_settings(32768, 32768)));
static_assert(!settings_calibrated(base_settings(32769, 32768)));
static_assert(!settings_calibrated(base_settings(0, 32768)));
static_assert(!settings_calibrated(base_settings(-1, 32768)));
static_assert(!settings_calibrated(base_settings(4096, 0)));
static_assert(!settings_calibrated(base_settings(resolve_effective_ctx(-1, 65536), 32768)));
static_assert(settings_calibrated(base_settings(resolve_effective_ctx(-1, 65536), 65536)));

// Peer residency group compatibility.
static_assert(peers_compatible("", ""));
static_assert(peers_compatible("gemma3", "gemma3"));
static_assert(!peers_compatible("gemma3", ""));
static_assert(!peers_compatible("", "gemma3"));
static_assert(!peers_compatible("gemma3", "qwen3.5"));
static_assert(!fallback_reason(65536, 10240, true, "", ""));
static_assert(!fallback_reason(65536, 11264, true, "gemma3", "gemma3"));
static_assert(reason_is(fallback_reason(65536, 11264, true, "gemma3", ""), "uncalibrated model or settings"));
static_assert(reason_is(fallback_reason(65536, 10240, true, "", "gemma3"), "uncalibrated model or settings"));
static_assert(reason_is(fallback_reason(65536, 11264, true, "gemma3", "qwen3.5"), "uncalibrated model or settings"));

int main() {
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
