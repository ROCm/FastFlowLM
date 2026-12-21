/// \file host_room.cpp
/// \brief Windows pre-HIP telemetry. All graphics and locked headroom must remain unknown.
#include "models/qwen4/adaptive/host_room.hpp"
#include "../phi4_core/test_support.hpp"

namespace {
using namespace flm::qwen4::adaptive;
constexpr size_t ddr = static_cast<size_t>(Resource::PhysicalDdr);
constexpr size_t process = static_cast<size_t>(Resource::ProcessCommit);
constexpr size_t system = static_cast<size_t>(Resource::SystemCommit);

void counters() {
    MEMORYSTATUSEX m{};
    m.ullTotalPhys = m.ullTotalPageFile = 8192;
    m.ullAvailPhys = 4095;
    PERFORMANCE_INFORMATION p{};
    p.PageSize = 4096;
    p.CommitLimit = 7;
    p.CommitTotal = 6;
    const auto sample = host_room(17, 100, m, p, false);
    TEST_REQUIRE(sample.identity == 17 && sample.oldest_ms == 100);
    TEST_REQUIRE(sample.available[ddr] == 4095 && sample.available[process] == 0 &&
                 sample.available[system] == 4096);
    for (size_t i = 3; i < sample.available.size(); ++i) TEST_REQUIRE(!sample.available[i]);
    TEST_REQUIRE(!host_room(17, 100, m, p, true).available[process]);
    TEST_REQUIRE(!host_room(17, 100, m, p, std::nullopt).available[process]);
    m.ullAvailPhys = m.ullAvailPageFile = 8193;
    p.CommitTotal = 8;
    const auto bad = host_room(17, 100, m, p, false);
    TEST_REQUIRE(!bad.available[ddr] && !bad.available[process] && !bad.available[system]);
    p.CommitLimit = SIZE_MAX;
    TEST_REQUIRE(!host_room(17, 100, m, p, false).available[system]);
    p.PageSize = 0;
    TEST_REQUIRE(!host_room(17, 100, m, p, false).available[system]);
}

void live_process() {
    const auto room = observe_host_room(19);
    TEST_REQUIRE(room.identity == 19 && room.oldest_ms && room.oldest_ms <= GetTickCount64());
    TEST_REQUIRE(room.available[ddr] && room.available[system]);
    for (size_t i = 3; i < room.available.size(); ++i) TEST_REQUIRE(!room.available[i]);
    PhaseEnvelope unknown{19, {}};
    TEST_REQUIRE(assess(unknown, room, GetTickCount64(), 500, 0).reason == Refusal::UnknownBound);
    unknown.bounds.fill(Charge{});
    TEST_REQUIRE(assess(unknown, room, GetTickCount64(), 500, 0).reason == Refusal::MissingSample);
}
}

int main() {
    RunTest(counters, "bytes, pages, zero, incomplete Job attribution and overflow");
    RunTest(live_process, "current host process cannot substitute for driver costs or adapter telemetry");
}
