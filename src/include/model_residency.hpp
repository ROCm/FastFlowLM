/// \file model_residency.hpp
/// \brief Cold-load decisions. The caller owns serialized accelerator admission.
#pragma once
#include <cstddef>
#include <cstdint>
#include <new>
#include <string_view>

namespace flm::residency {
inline constexpr int kDefaultImgPreResize = 2;

struct SettingsEligibility {
    int max_loaded_models = 1;
    bool builtin_frontend = false;
    bool builtin_backend = false;
    bool has_device = false;
    long long effective_ctx = 0;
    long long calibrated_max_ctx = 0;
    int prefix_slots = -1;
    int prefix_cache_mb = -1;
    int prefix_min_gain = -1;
    int prefill_chunk_len_arg = -1;
    int img_pre_resize = kDefaultImgPreResize;
};

constexpr bool settings_calibrated(const SettingsEligibility& s) {
    return s.max_loaded_models == 2 && s.builtin_frontend && s.builtin_backend && s.has_device &&
           s.effective_ctx > 0 && s.calibrated_max_ctx > 0 && s.effective_ctx <= s.calibrated_max_ctx &&
           s.prefix_slots == -1 && s.prefix_cache_mb == -1 && s.prefix_min_gain == -1 &&
           s.prefill_chunk_len_arg == -1 && s.img_pre_resize == kDefaultImgPreResize;
}

constexpr bool peers_compatible(std::string_view incoming_group, std::string_view peer_group) {
    return (incoming_group.empty() && peer_group.empty()) || incoming_group == peer_group;
}

constexpr std::size_t slot_for(int limit, std::string_view device) {
    return limit == 2 && device == "gpu" ? 1 : 0;
}

// An unknown device/provider has no calibrated peak and must load alone.
constexpr const char* fallback_reason(std::uint64_t available_mib, std::uint64_t incoming_peak_mib,
                                      bool peer_calibrated, std::string_view incoming_group,
                                      std::string_view peer_group) {
    if (!incoming_peak_mib || !peer_calibrated || !peers_compatible(incoming_group, peer_group))
        return "uncalibrated model or settings";
    if (!available_mib) return "host headroom unavailable";
    constexpr std::uint64_t reserve_mib = 4096 + 2048; // resident slots and OS, respectively
    if (incoming_peak_mib > available_mib || available_mib - incoming_peak_mib < reserve_mib)
        return "insufficient host headroom";
    return nullptr;
}

constexpr const char* fallback_reason(std::uint64_t available_mib, std::uint64_t incoming_peak_mib,
                                      bool peer_calibrated) {
    return fallback_reason(available_mib, incoming_peak_mib, peer_calibrated, {}, {});
}

// Only a typed allocation failure justifies evicting a healthy peer. The failing
// attempt's local frontend has already unwound before we enter the handler.
template<class Load, class Evict>
auto load_with_peer_retry(Load load, bool has_peer, Evict evict) {
    try { return load(); }
    catch (const std::bad_alloc&) {
        if (!has_peer) throw;
    }
    evict();
    return load();
}
}  // namespace flm::residency
