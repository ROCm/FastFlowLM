/// \file model_residency.hpp
/// \brief Cold-load decisions. The caller owns serialized accelerator admission.
#pragma once
#include <cstddef>
#include <cstdint>
#include <exception>
#include <new>
#include <string>
#include <string_view>

namespace flm::residency {
struct SettingsEligibility {
    int max_loaded_models = 1;
    bool builtin_frontend = false;
    bool builtin_backend = false;
    bool has_device = false;
    long long effective_ctx = 0;
    long long default_ctx = 0;
    int prefix_slots = -1;
    int prefix_cache_mb = -1;
    int prefix_min_gain = -1;
    int prefix_min_boundary = -1;
    int prefill_chunk_len_arg = -1;
};

constexpr bool settings_calibrated(const SettingsEligibility& s) {
    return s.max_loaded_models == 2 && s.builtin_frontend && s.builtin_backend && s.has_device &&
           s.effective_ctx > 0 && s.default_ctx > 0 && s.effective_ctx <= s.default_ctx &&
           s.prefix_slots == -1 && s.prefix_cache_mb == -1 && s.prefix_min_gain == -1 &&
           s.prefix_min_boundary == -1 &&
           s.prefill_chunk_len_arg == -1;
}

// Keep co-residency restricted to verified pairs: empty group matches WP-42 Qwen3.5 pairs;
// named groups (e.g. "gemma3") prevent unverified cross-family combinations.
constexpr bool peers_compatible(std::string_view incoming_group, std::string_view peer_group) {
    return (incoming_group.empty() && peer_group.empty()) || incoming_group == peer_group;
}

constexpr std::size_t slot_for(int limit, std::string_view device) {
    return limit == 2 && device == "gpu" ? 1 : 0;
}

// Linux host memory, from the text of /proc/meminfo. MemAvailable is the kernel's estimate
// of what can be handed out without swapping. Swap is left out on purpose: Windows pairs
// physical memory with the commit limit, but Linux has no limit the kernel enforces that way,
// and a small or absent swap file would otherwise cap or zero the reading.
// Returns 0 (no measurement) if the field is missing or malformed.
constexpr std::uint64_t mem_available_mib(std::string_view meminfo) {
    constexpr std::string_view key = "MemAvailable:";
    while (!meminfo.empty()) {
        const auto eol = meminfo.find('\n');
        const auto line = meminfo.substr(0, eol);
        meminfo = eol == std::string_view::npos ? std::string_view{} : meminfo.substr(eol + 1);
        if (line.substr(0, key.size()) != key) continue;
        auto rest = line.substr(key.size());
        while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t')) rest.remove_prefix(1);
        std::uint64_t kib = 0;
        std::size_t digits = 0;
        while (digits < rest.size() && rest[digits] >= '0' && rest[digits] <= '9') {
            const auto digit = static_cast<std::uint64_t>(rest[digits] - '0');
            if (kib > (UINT64_MAX - digit) / 10) return 0;
            kib = kib * 10 + digit;
            ++digits;
        }
        rest.remove_prefix(digits);
        while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t')) rest.remove_prefix(1);
        if (!digits || rest != "kB") return 0;
        return kib >> 10;
    }
    return 0;
}

// An unknown device/provider has no calibrated peak and must load alone.
constexpr const char* fallback_reason(std::uint64_t available_mib, std::uint64_t incoming_peak_mib,
                                      bool peer_calibrated) {
    if (!incoming_peak_mib || !peer_calibrated) return "uncalibrated model or settings";
    if (!available_mib) return "host headroom unavailable";
    constexpr std::uint64_t reserve_mib = 4096 + 2048; // resident slots and OS, respectively
    if (incoming_peak_mib > available_mib || available_mib - incoming_peak_mib < reserve_mib)
        return "insufficient host headroom";
    return nullptr;
}

enum class EvictionAction : std::uint8_t {
    AllowDirect = 0,
    AllowWithSpill,
    Block,
};

enum class EvictionBlockReason : std::uint8_t {
    None = 0,
    HotContext,
};

struct EvictionPolicy {
    std::size_t hot_context_protect_tokens = 32768;
    std::uint64_t hot_context_idle_ttl_s = 3600;
    bool allow_spill = true; // a resident whose cache can be saved may be unloaded while it is protected
};

struct ResidentState {
    std::string_view tag;
    std::size_t hot_context_tokens = 0;
    std::uint64_t idle_seconds = 0;
    bool can_spill = false;
};

struct EvictionDecision {
    EvictionAction action = EvictionAction::AllowDirect;
    EvictionBlockReason reason = EvictionBlockReason::None;
    std::uint64_t retry_after_s = 0;
};

constexpr EvictionDecision evaluate_eviction(const ResidentState& r,
                                             const EvictionPolicy& p) noexcept {
    if (p.hot_context_protect_tokens == 0 ||
        r.hot_context_tokens < p.hot_context_protect_tokens) {
        return {EvictionAction::AllowDirect, EvictionBlockReason::None, 0};
    }
    if (r.idle_seconds >= p.hot_context_idle_ttl_s) {
        return {EvictionAction::AllowDirect, EvictionBlockReason::None, 0};
    }
    if (r.can_spill && p.allow_spill) {
        return {EvictionAction::AllowWithSpill, EvictionBlockReason::None, 0};
    }
    return {EvictionAction::Block, EvictionBlockReason::HotContext,
            p.hot_context_idle_ttl_s - r.idle_seconds};
}

struct SlotSnapshot {
    bool occupied = false;
    ResidentState resident{};
    bool calibrated = false;
    std::string_view residency_group{};
    std::uint64_t peak_mib = 0;
};

struct LoadEvictionPlan {
    bool blocked = false;
    bool blocked_by_peer = false;
    bool evict_peer = false;
    EvictionDecision decision{};
};

// Unified non-destructive eviction planner shared by ensure_model_loaded() and
// collect_route_snapshot(): evaluates both target and peer before any slot is evicted.
constexpr LoadEvictionPlan plan_load_eviction(const SlotSnapshot& target,
                                              const SlotSnapshot& peer,
                                              std::string_view incoming_group,
                                              std::uint64_t incoming_peak_mib,
                                              std::uint64_t available_mib,
                                              const EvictionPolicy& policy) noexcept {
    LoadEvictionPlan plan{};
    if (target.occupied) {
        const auto target_decision = evaluate_eviction(target.resident, policy);
        if (target_decision.action == EvictionAction::Block) {
            plan.blocked = true;
            plan.blocked_by_peer = false;
            plan.decision = target_decision;
            return plan;
        }
    }
    if (peer.occupied) {
        const bool peer_ok = peer.calibrated && peers_compatible(incoming_group, peer.residency_group);
        std::uint64_t effective_available = available_mib;
        if (target.occupied && effective_available > 0) {
            effective_available = (effective_available > UINT64_MAX - target.peak_mib)
                ? UINT64_MAX
                : (effective_available + target.peak_mib);
        }
        if (fallback_reason(effective_available, incoming_peak_mib, peer_ok) != nullptr) {
            plan.evict_peer = true;
            const auto peer_decision = evaluate_eviction(peer.resident, policy);
            if (peer_decision.action == EvictionAction::Block) {
                plan.blocked = true;
                plan.blocked_by_peer = true;
                plan.decision = peer_decision;
                return plan;
            }
        }
    }
    return plan;
}

// Only a typed allocation failure justifies evicting a healthy, evictable peer.
// Callers pass has_evictable_peer = (peer != nullptr && peer is not eviction-blocked).
template<class Load, class Evict>
auto load_with_peer_retry(Load load, bool has_evictable_peer, Evict evict) {
    try { return load(); }
    catch (const std::bad_alloc&) {
        if (!has_evictable_peer) throw;
    }
    evict();
    return load();
}

// An NPU has a fixed number of hardware contexts for the whole device, every process together
// (16 on XDNA2: hwctx_limit in the amdxdna driver), and each NPU kernel file (.xclbin) an engine
// opens holds one for as long as the engine lives. A chat model takes 4 to 11 of them, Whisper 5,
// embed-gemma 4, so a chat model with both sidecars can ask for more than there are. The firmware
// then refuses the next context and XRT reports only the failed ioctl, which is what is matched:
// "DRM_IOCTL_AMDXDNA_CREATE_HWCTX IOCTL failed (err=-22): Invalid argument".
// The same ioctl fails in other ways that no other model giving way can cure (no memory -12, no
// device -19, a bad address -14, not supported -95), so the error number is matched too. The
// driver has no number of its own for a full device: -22 is also its answer to a bad argument,
// which a kernel file that has loaded before does not send.
constexpr bool hw_contexts_exhausted(std::string_view what) {
    return what.find("CREATE_HWCTX") != std::string_view::npos && what.find("err=-22") != std::string_view::npos;
}

// The reason of a failed load, with the likely cause spelled out when it is the one above.
inline std::string explain_load_failure(std::string_view what) {
    std::string reason(what);
    if (hw_contexts_exhausted(what))
        reason += " (most likely the NPU is out of hardware contexts: the models loaded together, here or in"
                  " another process that uses the NPU, need more than the device has)";
    return reason;
}

// A load that fails for want of hardware contexts is tried again each time release() gives some
// back. release() unloads one idle engine and returns true, or returns false when none is left.
// As above, the failed attempt has unwound, and freed its own contexts, before release() runs.
template<class Load, class Release>
auto load_with_context_retry(Load load, Release release) {
    for (;;) {
        try { return load(); }
        catch (const std::exception& e) {
            if (!hw_contexts_exhausted(e.what()) || !release()) throw;
        }
    }
}

enum class SidecarAction { None, Lent, Unloaded };

// Borrow hardware contexts from one idle sidecar: prefer lending (weights stay loaded, parked=true)
// and fall back to unloading (released=true) when the engine cannot lend.
template<class TryLend, class Unload>
SidecarAction yield_sidecar(bool loaded, bool& parked, bool& released, TryLend try_lend, Unload unload) {
    if (!loaded || parked) return SidecarAction::None;
    if (try_lend()) {
        parked = true;
        return SidecarAction::Lent;
    }
    unload();
    released = true;
    return SidecarAction::Unloaded;
}

// Reclaim a sidecar's hardware contexts before answering a request: a parked sidecar reacquires its
// contexts (retrying by releasing another idle sidecar if needed), while an unloaded sidecar reloads.
// State flags clear only after the restore succeeds, so a failed attempt retries on the next request.
template<class Acquire, class Reload, class ReleaseOther>
void restore_sidecar(bool& parked, bool& released, Acquire acquire, Reload reload, ReleaseOther release_other) {
    if (parked) {
        load_with_context_retry([&] { acquire(); return 0; }, release_other);
        parked = false;
    } else if (released) {
        reload();
        released = false;
    }
}
}  // namespace flm::residency
