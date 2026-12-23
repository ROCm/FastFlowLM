/// \file reservation.hpp
/// \brief One fixed Qwen4 allocation plan across load, prefill (including replay) and decode.
#pragma once

#include "models/qwen4/adaptive/backend.hpp"
#include "models/qwen4/adaptive/reads.hpp"
#include "models/qwen4/adaptive/state.hpp"
#include "models/qwen4/adaptive/weight_plan.hpp"

namespace flm::qwen4::adaptive {

enum class Stage : size_t { Load, Prefill, Decode };

/// Before acquiring a module, context or device allocation. The independent
/// owner must cover every path through handoff or failed-start teardown.
/// application excludes implicit runtime/driver growth. No credit for a
/// warm cache, past peaks or the fixed allocations not yet acquired.
struct Initialization {
    PhaseEnvelope application; // identity of the intended TextPlans generation
    Resources<uint64_t> runtime;
    uint64_t age_ms = 0;
    Layout layout = Layout::D1io;
    std::stop_token hard_stop;

    struct Sample {
        Headroom room;
        uint64_t now_ms = 0;
    };

    // Check independently supplied numbers, never infer a driver ceiling.
    void require(const Sample& sample) const {
        auto phase = application;
        for (size_t r = 0; r < runtime.size(); ++r) {
            auto& charge = phase.bounds[r];
            if (!charge || !runtime[r] || *runtime[r] > UINT64_MAX - charge->mandatory)
                throw TextRefused({Condition::Critical, Refusal::UnknownBound, static_cast<Resource>(r), 0, 0});
            charge->mandatory += *runtime[r];
        }
        if (!age_ms) throw TextRefused({Condition::Critical, Refusal::Stale, {}, 0, 0});
        const auto a = assess(phase, sample.room, sample.now_ms, age_ms, 0);
        if (a.pressure == Condition::Critical) throw TextRefused(a);
    }

    // A full hash pass may populate the file cache before the decoder opens.
    // Check the first-call evidence and a distinct authentication envelope
    // before requesting any asset data rights. Recheck at actual acquisition.
    void require_payload(const PhaseEnvelope& authentication, auto&& observe) const {
        require(observe(application.identity));
        const auto check = [&] { check_text_stop({}, !hard_stop.stop_possible() || hard_stop.stop_requested()); };
        check();
        if (!authentication.identity || authentication.identity == application.identity)
            throw TextRefused({Condition::Critical, Refusal::Identity, {}, 0, 0});
        const Sample sample = observe(authentication.identity);
        check();
        const auto a = assess(authentication, sample.room, sample.now_ms, age_ms, 0);
        if (a.pressure == Condition::Critical) throw TextRefused(a);
    }
};

/// All values require independent qualification for this generation. The
/// per-phase mandatory, overlap and pending fields EXCLUDE the fixed allocation
/// and retention below; they include remaining work through cancellation/drain.
struct FixedProfile {
    TextPlans plans;
    Layout layout;
    int device;
    uint64_t age_ms;
    std::array<PhaseEnvelope, 3> phases;
    Resources<uint64_t> fixed; // upper charges before adding optional retention
    // Attributed portions of device payload, not observed free bytes. On UMA
    // the dedicated/shared and local/nonlocal classifications are independent.
    std::optional<uint64_t> shared, nonlocal;
    // The load envelope must cover lookup/JIT and all permitted builds,
    // including EP-internal fallback work. No compile on a warm-only lease.
    size_t max_compile_calls = 0;
};

/// Only credit charges independently attributed to the same reservation in
/// this very sample. An eviction or a fall in aggregate usage is not evidence.
struct HeldSample {
    Headroom room;
    Resources<uint64_t> visible;
    uint64_t now_ms;
};

/// Checked arithmetic, not an OS reservation or a permit to initialize HIP.
/// An exclusive owner must retain the charge even if a fence fails.
class FixedReservation {
    using Amounts = Resources<uint64_t>;
    FixedProfile profile_;
    uint64_t oldest_ms_, prepared_ms_;
    uint32_t slots_;
    std::array<Amounts, 3> held_;

    FixedReservation(const FixedProfile& p, uint64_t now, uint32_t ceiling)
        : profile_(p), oldest_ms_(now), prepared_ms_(now), slots_(ceiling) {}

    static constexpr uint64_t arena(size_t rows) {
        return DecoderState::bytes(rows) + ActivationFrame::bytes(rows);
    }

    static Assessment critical(Refusal reason, std::optional<Resource> which = {}) {
        return {Condition::Critical, reason, which, 0, 0};
    }

    // Necessary payload floors only. Allocator rounding, compiler, driver,
    // pinned staging, metadata and other peaks still need real upper bounds.
    static void check_fixed(const FixedProfile& p) {
        const auto device = WeightPlan::bytes(p.layout) + (1ULL << 30) + arena(p.plans.rows);
        if (!p.shared || !p.nonlocal || *p.shared > device || *p.nonlocal > device)
            throw TextRefused(critical(Refusal::UnknownBound));
        constexpr uint64_t ring = kReadSlots * kReadBytes;
        const uint64_t host = ring + kReadBytes + kStoredRows * sizeof(float) + kTextRows * sizeof(bf16) +
                              p.plans.rows * attention_capacity * sizeof(uint16_t);
        const auto require = [&](Resource r, uint64_t floor) {
            const auto& amount = p.fixed[static_cast<size_t>(r)];
            if (!amount || *amount < floor) throw TextRefused(critical(Refusal::UnknownBound, r));
        };
        require(Resource::PhysicalDdr, host + *p.shared);
        require(Resource::ProcessCommit, host);
        require(Resource::SystemCommit, host);
        require(Resource::Locked, ring);
        require(Resource::ProcessDedicated, device - *p.shared);
        require(Resource::AdapterDedicated, device - *p.shared);
        require(Resource::ProcessShared, *p.shared);
        require(Resource::AdapterShared, *p.shared);
        require(Resource::LocalBudget, device - *p.nonlocal);
        require(Resource::NonLocalBudget, *p.nonlocal);
    }

public:
    // A temporary shortfall in an earlier phase cannot mask a permanent
    // refusal or missing evidence in a later one, even after allocation.
    static void require_all(auto&& check) {
        std::optional<Assessment> temporary;
        for (const auto stage : {Stage::Load, Stage::Prefill, Stage::Decode}) {
            const auto a = check(stage);
            if (a.reason == Refusal::Transient) temporary = a;
            else if (a.reason != Refusal::None || a.pressure == Condition::Critical) throw TextRefused(a);
        }
        if (temporary) throw TextRefused(*temporary);
    }

    /// Choose the tightest whole-slot ceiling, once, before allocating. Do not
    /// combine headroom from different counters or spend a future release.
    static FixedReservation prepare(const FixedProfile& p, const std::array<Headroom, 3>& before,
                                    uint64_t now, uint32_t ceiling) {
        if (!p.plans.valid() || p.device < 0 || !p.age_ms ||
            (p.layout != Layout::D1io && p.layout != Layout::Cio) ||
            p.max_compile_calls > 5 + p.plans.rows * (p.layout == Layout::Cio ? 14u : 13u) ||
            ceiling > (p.layout == Layout::Cio ? 36u : 40u) * 256)
            throw std::invalid_argument("invalid Qwen4 fixed profile");
        const auto& [load, prefill, decode] = p.phases;
        if (!load.identity || !prefill.identity || !decode.identity || load.identity == prefill.identity ||
            load.identity == decode.identity || prefill.identity == decode.identity)
            throw std::invalid_argument("invalid Qwen4 phase binding");
        check_fixed(p);
        FixedReservation result(p, now, ceiling);
        require_all([&](Stage stage) {
            const auto i = static_cast<size_t>(stage);
            auto phase = p.phases[i];
            for (size_t r = 0; r < phase.bounds.size(); ++r) {
                auto& bound = phase.bounds[r];
                if (!bound || !p.fixed[r] || *p.fixed[r] > UINT64_MAX - bound->pending)
                    throw TextRefused(critical(Refusal::UnknownBound, static_cast<Resource>(r)));
                bound->pending += *p.fixed[r];
            }
            const auto limit = assess(phase, before[i], now, p.age_ms, ceiling);
            result.oldest_ms_ = std::min(result.oldest_ms_, before[i].oldest_ms);
            result.slots_ = std::min(result.slots_, limit.retention_slots);
            return limit;
        });
        for (size_t i = 0; i < p.phases.size(); ++i) {
            for (size_t r = 0; r < p.fixed.size(); ++r) {
                // assess bounded slots by division *after* subtracting fixed
                // and pending. Their sum with slots*per_slot therefore fits.
                result.held_[i][r] = *p.fixed[r] + result.slots_ * p.phases[i].bounds[r]->per_slot;
            }
        }
        return result;
    }

    const FixedProfile& profile() const { return profile_; }
    bool postdates(uint64_t start) const { return start && oldest_ms_ > start; }
    size_t arena_bytes() const { return arena(profile_.plans.rows); }
    uint64_t retained_bytes() const { return slots_ * kHostSlotBytes; }
    const PhaseEnvelope& phase(Stage stage) const { return profile_.phases.at(static_cast<size_t>(stage)); }
    const Amounts& charge(Stage stage) const { return held_.at(static_cast<size_t>(stage)); }

    /// Every phase sample must postdate the initialization check. Preparing
    /// a reservation later does not refresh the counters that sized it.
    bool matches(const auto& b, uint64_t initialization_ms) const {
        return postdates(initialization_ms) && profile_.plans == b.plans &&
               profile_.layout == b.layout && profile_.device == b.device &&
               profile_.max_compile_calls == b.ep.max_compile_calls &&
               b.fixed.size() == WeightPlan::bytes(b.layout) && b.bank.size() == (1ULL << 30) &&
               b.arena.size() == arena_bytes() && b.staging.size() == kReadBytes &&
               b.retained.size() == retained_bytes() && b.output.size() == kStoredRows;
    }

    Assessment recheck(Stage stage, const HeldSample& sample) const {
        auto current = phase(stage);
        if (sample.room.identity != current.identity) return critical(Refusal::Identity);
        if (sample.room.oldest_ms <= prepared_ms_) return critical(Refusal::Stale);
        const auto& total = charge(stage);
        for (size_t r = 0; r < total.size(); ++r) {
            const auto& reflected = sample.visible[r];
            if (!reflected) return critical(Refusal::MissingSample, static_cast<Resource>(r));
            if (*reflected > *total[r]) return critical(Refusal::Identity, static_cast<Resource>(r));
            current.bounds[r]->pending += *total[r] - *reflected;
        }
        return assess(current, sample.room, sample.now_ms, profile_.age_ms, 0);
    }
};

} // namespace flm::qwen4::adaptive
