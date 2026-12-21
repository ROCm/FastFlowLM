/// \file admission.cpp
/// \brief Synthetic headroom only. These tests neither authorize nor open a device.
#include "models/qwen4/adaptive/admission.hpp"
#include "../phi4_core/test_support.hpp"

#include <limits>

namespace {
using namespace flm::qwen4::adaptive;
constexpr uint64_t slot = 1253376;

struct Fixture {
    PhaseEnvelope envelope{};
    Headroom sample{};

    Fixture() {
        envelope.identity = sample.identity = 42;
        sample.oldest_ms = 900;
        for (auto& bound : envelope.bounds) bound = Charge{10, 20, 30, 40, 5, 0};
        for (auto& value : sample.available) value = 105 + 4 * slot;
        for (auto resource : {Resource::PhysicalDdr, Resource::ProcessCommit, Resource::SystemCommit})
            bound(resource).per_slot = slot;
    }
    Charge& bound(Resource r) { return *envelope.bounds[static_cast<size_t>(r)]; }
    auto& available(Resource r) { return sample.available[static_cast<size_t>(r)]; }
    auto check(uint32_t cap = 8) const { return assess(envelope, sample, 1000, 100, cap); }
};

void startup_phase_limits() {
    Fixture f;
    TEST_REQUIRE(f.check().retention_slots == 4);
    TEST_REQUIRE(f.check(0).retention_slots == 0 && f.check(0).pressure == Condition::Normal);
    for (size_t i = 0; i < f.sample.available.size(); ++i) {
        Fixture one;
        auto& available = one.sample.available[i];
        available = 105;
        TEST_REQUIRE(one.check().pressure == Condition::Normal);
        available = 100;
        TEST_REQUIRE(one.check().pressure == Condition::Pressure && one.check().retention_slots == 0);
        available = 99;
        const auto refused = one.check();
        TEST_REQUIRE(refused.pressure == Condition::Critical && refused.limiting == static_cast<Resource>(i));
        TEST_REQUIRE(refused.deficit == 1 && refused.retention_slots == 0);
        available.reset();
        TEST_REQUIRE(one.check().reason == Refusal::MissingSample);
        available = std::numeric_limits<uint64_t>::max();
        one.envelope.bounds[i].reset();
        TEST_REQUIRE(one.check().reason == Refusal::UnknownBound);
    }
    f.bound(Resource::ProcessShared).overlap = std::numeric_limits<uint64_t>::max();
    f.available(Resource::ProcessShared) = std::numeric_limits<uint64_t>::max();
    TEST_REQUIRE(f.check().pressure == Condition::Critical);
    TEST_REQUIRE(f.check().deficit == 60);
    f.available(Resource::NonLocalBudget).reset();
    TEST_REQUIRE(f.check().reason == Refusal::MissingSample);
}

void queued_resident() {
    Fixture f;
    // Do not add overlapping limits. One byte short loses a whole slot.
    f.available(Resource::SystemCommit) = 105 + 3 * slot - 1;
    TEST_REQUIRE(f.check().retention_slots == 2 && f.check().limiting == Resource::SystemCommit);
    f.bound(Resource::Locked).per_slot = 4096;
    f.available(Resource::Locked) = 105 + 4095;
    TEST_REQUIRE(f.check().retention_slots == 0 && f.check().limiting == Resource::Locked);
    // On a warm recheck, already-charged allocations are in the sample.
    // Only the still-unrealized work, including cancellation drain, remains.
    f.available(Resource::Locked) = 105;
    f.bound(Resource::Locked).pending++;
    TEST_REQUIRE(f.check(0).pressure == Condition::Pressure);
    f.bound(Resource::Locked).pending += 5;
    TEST_REQUIRE(f.check(0).pressure == Condition::Critical);
    f.bound(Resource::Locked).pending = 30;
    f.bound(Resource::PhysicalDdr).per_slot--;
    TEST_REQUIRE(f.check().reason == Refusal::UnknownBound);
    TEST_REQUIRE(f.check(0).pressure == Condition::Normal);
}

void stale_sample() {
    Fixture f;
    f.sample.identity++;
    TEST_REQUIRE(f.check().reason == Refusal::Identity);
    f.sample.identity = f.envelope.identity;
    for (const auto time : {0, 899, 1001}) {
        f.sample.oldest_ms = time;
        TEST_REQUIRE(f.check().reason == Refusal::Stale);
    }
    f.sample.oldest_ms = 999;
    f.envelope.identity = f.sample.identity = 0;
    TEST_REQUIRE(f.check().reason == Refusal::Identity);
}

void temporary_shortage() {
    Fixture f;
    const auto ddr = static_cast<size_t>(Resource::PhysicalDdr);
    const auto locked = static_cast<size_t>(Resource::Locked);
    f.sample.available[ddr] = 98;
    TEST_REQUIRE(f.check().reason == Refusal::Insufficient);
    f.sample.temporary[ddr] = 1;
    TEST_REQUIRE(f.check().reason == Refusal::Insufficient);
    f.sample.temporary[ddr] = 2;
    auto result = f.check();
    TEST_REQUIRE(result.reason == Refusal::Transient && result.deficit == 2);
    TEST_REQUIRE(result.pressure == Condition::Critical && result.retention_slots == 0);
    f.sample.available[locked] = 99;
    TEST_REQUIRE(f.check().reason == Refusal::Insufficient && f.check().limiting == Resource::Locked);
    f.sample.temporary[locked] = 1;
    TEST_REQUIRE(f.check(0).reason == Refusal::Transient);
    f.available(Resource::AdapterShared).reset();
    TEST_REQUIRE(f.check().reason == Refusal::MissingSample);
    f.available(Resource::AdapterShared) = 100;
    f.sample.oldest_ms = 1;
    TEST_REQUIRE(f.check().reason == Refusal::Stale);
    f.sample.oldest_ms = 990;
    // Even a maximum-size pending release cannot cover an overflowing sum.
    f.sample.available[ddr] = 0;
    f.sample.temporary[ddr] = f.bound(Resource::PhysicalDdr).mandatory = UINT64_MAX;
    TEST_REQUIRE(f.check().reason == Refusal::Insufficient);
}
} // namespace

int main() {
    RunTest(startup_phase_limits, "independent resource limits, one-byte and overflow boundaries");
    RunTest(queued_resident, "fixed DDR retention and queued pressure recheck");
    RunTest(stale_sample, "missing, future, stale and wrong-generation telemetry");
    RunTest(temporary_shortage, "only verified temporary bytes covering every deficit can signal a retry");
}
