#include "AutoModel/context_length.hpp"
#include "model_residency.hpp"
#include <nlohmann/json.hpp>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <thread>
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

// WP-76 EvictionGuard boundary matrix (compile-time proof).
constexpr EvictionPolicy kDefaultEvictPolicy{32768, 3600};
static_assert(evaluate_eviction({"m", 0, 0, false}, kDefaultEvictPolicy).action == EvictionAction::AllowDirect);
static_assert(evaluate_eviction({"m", 32767, 0, false}, kDefaultEvictPolicy).action == EvictionAction::AllowDirect);
static_assert(evaluate_eviction({"m", 32768, 0, false}, kDefaultEvictPolicy).action == EvictionAction::Block);
static_assert(evaluate_eviction({"m", 32768, 0, false}, kDefaultEvictPolicy).reason == EvictionBlockReason::HotContext);
static_assert(evaluate_eviction({"m", 32768, 0, false}, kDefaultEvictPolicy).retry_after_s == 3600);
static_assert(evaluate_eviction({"m", 32768, 3599, false}, kDefaultEvictPolicy).action == EvictionAction::Block);
static_assert(evaluate_eviction({"m", 32768, 3599, false}, kDefaultEvictPolicy).retry_after_s == 1);
static_assert(evaluate_eviction({"m", 32768, 3600, false}, kDefaultEvictPolicy).action == EvictionAction::AllowDirect);
static_assert(evaluate_eviction({"m", 65536, 10, true}, kDefaultEvictPolicy).action == EvictionAction::AllowWithSpill);
static_assert(evaluate_eviction({"m", 65536, 10, false}, EvictionPolicy{0, 3600}).action == EvictionAction::AllowDirect);
static_assert(evaluate_eviction({"m", 65536, 0, false}, EvictionPolicy{32768, 0}).action == EvictionAction::AllowDirect);

// WP-83: the numbers for an auto-routed request. A cache that could be saved does not lift the protection.
constexpr EvictionPolicy kAutoEvictPolicy{8192, 900, false};
static_assert(evaluate_eviction({"m", 8191, 0, false}, kAutoEvictPolicy).action == EvictionAction::AllowDirect);
static_assert(evaluate_eviction({"m", 8192, 899, false}, kAutoEvictPolicy).action == EvictionAction::Block);
static_assert(evaluate_eviction({"m", 8192, 899, false}, kAutoEvictPolicy).retry_after_s == 1);
static_assert(evaluate_eviction({"m", 8192, 900, false}, kAutoEvictPolicy).action == EvictionAction::AllowDirect);
static_assert(evaluate_eviction({"m", 8192, 10, true}, kAutoEvictPolicy).action == EvictionAction::Block);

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
    if (!(failed && tries == 2 && evictions == 1)) return 7;


    // Hardware contexts: the Linux/XRT text of a refused context, and nothing else, starts a retry.
    const std::string refused = "DRM_IOCTL_AMDXDNA_CREATE_HWCTX IOCTL failed (err=-22): Invalid argument";
    if (!hw_contexts_exhausted(refused) || hw_contexts_exhausted("std::bad_alloc") || hw_contexts_exhausted("")) return 30;
    // the same ioctl failing for another reason is not a full device: nothing is unloaded for it
    const std::string no_device = "DRM_IOCTL_AMDXDNA_CREATE_HWCTX IOCTL failed (err=-19): No such device";
    const std::string no_memory = "DRM_IOCTL_AMDXDNA_CREATE_HWCTX IOCTL failed (err=-12): Cannot allocate memory";
    if (hw_contexts_exhausted(no_device) || hw_contexts_exhausted(no_memory)) return 31;
    if (explain_load_failure(no_device) != no_device) return 32;
    if (explain_load_failure("bad package") != "bad package") return 33;
    if (explain_load_failure(refused).find(refused) != 0 ||
        explain_load_failure(refused).find("out of hardware contexts") == std::string::npos) return 34;
    // Two idle sidecars: the load succeeds once both are gone, and each is released once.
    int idle = 2, released = 0;
    tries = 0;
    auto release = [&] { if (!idle) return false; --idle; ++released; return true; };
    auto needs_both = [&] { ++tries; if (idle) throw std::runtime_error(refused); return 9; };
    if (load_with_context_retry(needs_both, release) != 9 || tries != 3 || released != 2) return 35;
    // Nothing left to release: the refusal reaches the caller as it was.
    tries = released = 0;
    failed = false;
    try { load_with_context_retry([&]() -> int { ++tries; throw std::runtime_error(refused); }, release); }
    catch (const std::runtime_error& e) { failed = e.what() == refused; }
    if (!failed || tries != 1 || released) return 36;
    // Any other failure releases nothing.
    idle = 2;
    tries = 0;
    failed = false;
    try { load_with_context_retry([&]() -> int { ++tries; throw std::logic_error("bad package"); }, release); }
    catch (const std::logic_error&) { failed = true; }
    if (!failed || tries != 1 || released || idle != 2) return 37;
    tries = 0;
    failed = false;
    try { load_with_context_retry([&]() -> int { ++tries; throw std::runtime_error(no_device); }, release); }
    catch (const std::runtime_error& e) { failed = e.what() == no_device; }
    if (!failed || tries != 1 || released || idle != 2) return 38;
    // A load that fits releases nothing.
    if (load_with_context_retry([] { return 3; }, release) != 3 || released) return 39;

    // Sidecar context state machine: lend vs unload, parked take-back, failure keeps state, and alternation.
    {
        bool emb_loaded = true, emb_parked = false, emb_released = false;
        bool asr_loaded = true, asr_parked = false, asr_released = false;
        int emb_unloads = 0, asr_unloads = 0, emb_acquires = 0, asr_acquires = 0, asr_reloads = 0;

        // Lendable embedding sidecar parks without unloading; calling again while parked is a no-op.
        if (yield_sidecar(emb_loaded, emb_parked, emb_released, [] { return true; }, [&] { emb_loaded = false; ++emb_unloads; }) != SidecarAction::Lent) return 40;
        if (!emb_loaded || !emb_parked || emb_released || emb_unloads != 0) return 41;
        if (yield_sidecar(emb_loaded, emb_parked, emb_released, [] { return true; }, [&] { emb_loaded = false; ++emb_unloads; }) != SidecarAction::None) return 42;

        // Non-lendable ASR sidecar falls back to unloading and marks released=true; calling again while unloaded is a no-op.
        if (yield_sidecar(asr_loaded, asr_parked, asr_released, [] { return false; }, [&] { asr_loaded = false; ++asr_unloads; }) != SidecarAction::Unloaded) return 43;
        if (asr_loaded || asr_parked || !asr_released || asr_unloads != 1) return 44;
        if (yield_sidecar(asr_loaded, asr_parked, asr_released, [] { return false; }, [&] { asr_loaded = false; ++asr_unloads; }) != SidecarAction::None) return 45;

        // Restoring an unloaded ASR sidecar invokes reload() and clears released only on success.
        bool reload_fail = true;
        failed = false;
        try {
            restore_sidecar(asr_parked, asr_released,
                [&] { ++asr_acquires; },
                [&] { ++asr_reloads; if (reload_fail) throw std::runtime_error(refused); asr_loaded = true; },
                [] { return false; });
        } catch (const std::runtime_error&) { failed = true; }
        if (!failed || !asr_released || asr_loaded || asr_reloads != 1 || asr_acquires != 0) return 46;
        reload_fail = false;
        restore_sidecar(asr_parked, asr_released,
            [&] { ++asr_acquires; },
            [&] { ++asr_reloads; asr_loaded = true; },
            [] { return false; });
        if (asr_released || !asr_loaded || asr_reloads != 2 || asr_acquires != 0) return 47;

        // Restoring a parked embedding sidecar borrows contexts from the idle ASR sidecar and clears parked.
        // If borrowing fails, parked remains true so a later request retries.
        bool external_full = true;
        failed = false;
        try {
            restore_sidecar(emb_parked, emb_released,
                [&] { ++emb_acquires; if (external_full || !asr_parked) throw std::runtime_error(refused); },
                [] {},
                [&] { return yield_sidecar(asr_loaded, asr_parked, asr_released, [] { return true; }, [] {}) != SidecarAction::None; });
        } catch (const std::runtime_error&) { failed = true; }
        if (!failed || !emb_parked || !asr_parked || emb_acquires != 2) return 48;

        // Once the external holder clears, embedding reacquires cleanly; then ASR takes back by parking embedding.
        external_full = false;
        restore_sidecar(emb_parked, emb_released,
            [&] { ++emb_acquires; if (!asr_parked) throw std::runtime_error(refused); },
            [] {},
            [&] { return yield_sidecar(asr_loaded, asr_parked, asr_released, [] { return true; }, [] {}) != SidecarAction::None; });
        if (emb_parked || !asr_parked || emb_acquires != 3) return 49;

        restore_sidecar(asr_parked, asr_released,
            [&] { ++asr_acquires; if (!emb_parked) throw std::runtime_error(refused); },
            [] {},
            [&] { return yield_sidecar(emb_loaded, emb_parked, emb_released, [] { return true; }, [] {}) != SidecarAction::None; });
        if (asr_parked || !emb_parked || asr_acquires != 2) return 50;
    }

    // Composition used by RestHandler::ensure_model_loaded:
    // load_with_context_retry wrapping load_with_peer_retry with a dynamic peer check.
    {
        bool has_peer = true;
        bool sidecar_loaded = true, sidecar_parked = false, sidecar_released = false;
        int peer_evicts = 0, load_calls = 0;
        const int result = load_with_context_retry([&] {
            return load_with_peer_retry([&] {
                ++load_calls;
                if (has_peer) throw std::bad_alloc();
                if (!sidecar_parked) throw std::runtime_error(refused);
                return 77;
            }, has_peer, [&] {
                has_peer = false;
                ++peer_evicts;
            });
        }, [&] {
            return yield_sidecar(sidecar_loaded, sidecar_parked, sidecar_released, [] { return true; }, [] {}) != SidecarAction::None;
        });
        if (result != 77 || has_peer || peer_evicts != 1 || !sidecar_parked || load_calls != 3) return 51;
    }

    // Unified production plan_load_eviction() checks (shared by ensure_model_loaded and collect_route_snapshot).
    {
        const SlotSnapshot empty_slot{};
        const SlotSnapshot evictable_npu{true, {"subagent-npu", 4096, 10, false}, true, "", 4096};
        const SlotSnapshot protected_npu{true, {"parent-npu", 40000, 10, false}, true, "", 6144};
        const SlotSnapshot protected_gpu{true, {"parent-gpu", 40000, 10, false}, true, "", 13312};
        const SlotSnapshot protected_gpu_gemma{true, {"gemma-gpu", 40000, 10, false}, true, "gemma3", 8192};

        // 1. Target slot itself is protected -> blocked on target before any eviction.
        const auto p_target = plan_load_eviction(protected_npu, empty_slot, "", 6144, 65536, kDefaultEvictPolicy);
        if (!p_target.blocked || p_target.blocked_by_peer || p_target.decision.retry_after_s != 3590) return 20;

        // 2. Target evictable, incompatible peer protected -> blocked on peer before touching target.
        const auto p_incompat = plan_load_eviction(evictable_npu, protected_gpu_gemma, "", 6144, 65536, kDefaultEvictPolicy);
        if (!p_incompat.blocked || !p_incompat.blocked_by_peer || !p_incompat.evict_peer) return 21;

        // 3. Target empty, compatible calibrated peer protected, incoming model uncalibrated (peak == 0) -> blocked on peer.
        const auto p_uncal = plan_load_eviction(empty_slot, protected_gpu, "", 0, 65536, kDefaultEvictPolicy);
        if (!p_uncal.blocked || !p_uncal.blocked_by_peer || !p_uncal.evict_peer) return 22;

        // 4. Both slots occupied (evictable NPU 4096 MiB + protected compatible GPU peer), incoming 10240 MiB,
        //    only 10904 MiB free before unload -> 15000 MiB after unload < 10240 + 6144 (16384) -> blocked BEFORE target eviction!
        const auto p_headroom_fail = plan_load_eviction(evictable_npu, protected_gpu, "", 10240, 10904, kDefaultEvictPolicy);
        if (!p_headroom_fail.blocked || !p_headroom_fail.blocked_by_peer || !p_headroom_fail.evict_peer) return 27;

        // 5. Same both-slots-occupied setup with 13000 MiB free before unload -> 17096 >= 16384 -> allowed without evicting peer!
        const auto p_headroom_ok = plan_load_eviction(evictable_npu, protected_gpu, "", 10240, 13000, kDefaultEvictPolicy);
        if (p_headroom_ok.blocked || p_headroom_ok.evict_peer) return 28;

        // 6. Under std::bad_alloc with a protected peer (has_evictable_peer == false), peer must NOT be evicted.
        bool bad_alloc_caught = false;
        bool peer_evicted = false;
        const bool peer_evictable = evaluate_eviction(protected_gpu.resident, kDefaultEvictPolicy).action != EvictionAction::Block;
        try {
            load_with_peer_retry([&]() -> int { throw std::bad_alloc(); }, peer_evictable, [&] { peer_evicted = true; });
        } catch (const std::bad_alloc&) {
            bad_alloc_caught = true;
        }
        if (!bad_alloc_caught || peer_evicted) return 29;

        // 7. WP-83: a free slot is no way around the Auto policy. The model on the other device stays when the
        //    new one cannot be kept next to it, while a named request still follows the default policy.
        const SlotSnapshot gpu_in_use{true, {"gpu-in-use", 10956, 10, false}, true, "", 13312};
        const auto p_free_short = plan_load_eviction(empty_slot, gpu_in_use, "", 6144, 8000, kAutoEvictPolicy);
        if (!p_free_short.blocked || !p_free_short.blocked_by_peer || p_free_short.decision.retry_after_s != 890) return 30;
        const auto p_free_unknown = plan_load_eviction(empty_slot, gpu_in_use, "", 0, 65536, kAutoEvictPolicy);
        if (!p_free_unknown.blocked || !p_free_unknown.blocked_by_peer) return 31;
        if (plan_load_eviction(empty_slot, gpu_in_use, "", 0, 65536, kDefaultEvictPolicy).blocked) return 32;

        // 8. WP-83: a failed allocation does not take that model either.
        const bool in_use_evictable = evaluate_eviction(gpu_in_use.resident, kAutoEvictPolicy).action != EvictionAction::Block;
        bool in_use_evicted = false;
        try {
            load_with_peer_retry([&]() -> int { throw std::bad_alloc(); }, in_use_evictable, [&] { in_use_evicted = true; });
            return 33;
        } catch (const std::bad_alloc&) {}
        if (in_use_evicted) return 34;
    }

    // read_model_max_context_length(): config.json top-level, text_config nested, genai_config.json, and min().
    {
        namespace fs = std::filesystem;
        const fs::path base = fs::temp_directory_path() / "flm_wp76_ctx_limit_test";
        std::error_code ec;
        fs::remove_all(base, ec);
        fs::create_directories(base / "top");
        fs::create_directories(base / "nested");
        fs::create_directories(base / "genai");
        fs::create_directories(base / "empty");
        std::ofstream(base / "top" / "config.json") << R"({"max_position_embeddings": 32768})";
        std::ofstream(base / "nested" / "config.json") << R"({"text_config": {"max_position_embeddings": 131072}})";
        std::ofstream(base / "genai" / "genai_config.json") << R"({"model": {"context_length": 65536}})";
        std::ofstream(base / "genai" / "config.json") << R"({"max_position_embeddings": 131072})";
        if (flm::read_model_max_context_length(base / "top") != 32768) return 23;
        if (flm::read_model_max_context_length(base / "nested") != 131072) return 24;
        if (flm::read_model_max_context_length(base / "genai") != 65536) return 25;
        if (flm::read_model_max_context_length(base / "empty") != 0) return 26;
        fs::remove_all(base, ec);
    }
    return 0;
}
