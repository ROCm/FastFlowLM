/// \file admission.hpp
/// \brief Compare one independently bounded phase with a fresh headroom sample.
#pragma once

#include "models/qwen4/adaptive/routed_ir.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace flm::qwen4::adaptive {

// Limits may describe the same UMA pages. Never add their available bytes.
// ProcessCommit includes the tightest applicable process/Job constraint.
enum class Resource {
    PhysicalDdr, ProcessCommit, SystemCommit, Locked,
    ProcessDedicated, ProcessShared, AdapterDedicated, AdapterShared,
    LocalBudget, NonLocalBudget, Count
};

template<class T>
using Resources = std::array<std::optional<T>, static_cast<size_t>(Resource::Count)>;

/// Byte upper bounds, not historical peaks. Split the unrealized peak into
/// disjoint charges; what the sample already reflects must not be charged again.
struct Charge {
    uint64_t reserve, mandatory, pending, overlap, cushion, per_slot;
};

struct PhaseEnvelope {
    uint64_t identity = 0; // nonzero generation binding process, adapter, package, layout and phase
    Resources<Charge> bounds;
};

struct Headroom {
    uint64_t identity = 0, oldest_ms = 0; // monotonic time of the oldest mandatory observation
    Resources<uint64_t> available;
    // Independently confirmed temporary withholdings in that same sample,
    // excluding available bytes. Never spend them, even for a single slot.
    // A low counter, an eviction plan or an old peak is not such evidence.
    Resources<uint64_t> temporary{};
};

enum class Condition { Normal, Pressure, Critical };
enum class Refusal { None, Identity, Stale, MissingSample, UnknownBound, Insufficient, Transient, HardStop };

struct Assessment {
    Condition pressure;
    Refusal reason;
    std::optional<Resource> limiting;
    uint64_t deficit;
    uint32_t retention_slots;
};

/// Arithmetic only: this cannot establish driver bounds or reserve resources.
/// Pass a validated ceiling at load, zero on subsequent checks. Soft pressure
/// freezes optional work; it does not release or resize existing allocations.
inline Assessment assess(const PhaseEnvelope& phase, const Headroom& sample,
                         uint64_t now_ms, uint64_t max_age_ms, uint32_t ceiling) {
    const auto refuse = [](Refusal why, std::optional<Resource> which = {}, uint64_t bytes = 0) {
        return Assessment{Condition::Critical, why, which, bytes, 0};
    };
    if (!phase.identity || phase.identity != sample.identity) return refuse(Refusal::Identity);
    if (!sample.oldest_ms || sample.oldest_ms > now_ms || now_ms - sample.oldest_ms > max_age_ms)
        return refuse(Refusal::Stale);

    // An incomplete observation must never be classified as a confirmed
    // transient shortage just because an earlier counter was low.
    for (size_t i = 0; i < phase.bounds.size(); ++i) {
        const auto r = static_cast<Resource>(i);
        if (!phase.bounds[i]) return refuse(Refusal::UnknownBound, r);
        if (!sample.available[i]) return refuse(Refusal::MissingSample, r);
        const auto& c = *phase.bounds[i];
        if (ceiling && (r == Resource::PhysicalDdr || r == Resource::ProcessCommit ||
                        r == Resource::SystemCommit) && c.per_slot < kHostSlotBytes)
            return refuse(Refusal::UnknownBound, r);
    }

    Assessment result{Condition::Normal, Refusal::None, {}, 0, ceiling};
    std::optional<Assessment> temporary;
    for (size_t i = 0; i < phase.bounds.size(); ++i) {
        const auto r = static_cast<Resource>(i);
        const auto& c = *phase.bounds[i];
        constexpr auto maximum = std::numeric_limits<uint64_t>::max();
        uint64_t left = *sample.available[i], deficit = 0;
        for (const auto bytes : {c.reserve, c.mandatory, c.pending, c.overlap}) {
            const auto covered = std::min(bytes, left);
            left -= covered;
            if (bytes - covered > maximum - deficit) return refuse(Refusal::Insufficient, r, maximum);
            deficit += bytes - covered;
        }
        if (deficit) {
            const auto withheld = sample.temporary[i].value_or(0);
            if (withheld < deficit || withheld > maximum - *sample.available[i])
                return refuse(Refusal::Insufficient, r, deficit);
            // A later, non-transient shortage takes precedence.
            if (!temporary) temporary = refuse(Refusal::Transient, r, deficit);
            continue;
        }
        if (left < c.cushion) {
            result = {Condition::Pressure, Refusal::None, r, 0, 0};
        } else if (c.per_slot) {
            const auto fits = (left - c.cushion) / c.per_slot;
            if (fits < result.retention_slots) {
                result.retention_slots = static_cast<uint32_t>(fits);
                result.limiting = r;
            }
        }
    }
    return temporary.value_or(result);
}

} // namespace flm::qwen4::adaptive
