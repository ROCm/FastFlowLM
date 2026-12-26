/// \file load_check.cpp
/// \brief The once-per-load checks, on made-up readings.
#include "models/qwen4/adaptive/load_check.hpp"
#include "../phi4_core/test_support.hpp"

#include <vector>

namespace {
using namespace flm::qwen4::adaptive;

uint64_t gib(double g) { return static_cast<uint64_t>(g * static_cast<double>(kGiB)); }

// This PC: 8 GiB set aside for the GPU, 24 GiB for Windows. HIP adds shared
// memory to its total, as measured on a similar GPU, and sees no other program.
MemoryReading pc(double used, double ram, double dedicated = 8, double hip = 20) {
    return {gib(hip), gib(hip), gib(dedicated), gib(used), gib(ram)};
}

struct Reader {
    std::vector<MemoryReading> script;
    size_t reads = 0, waits = 0;
    MemoryReading check() {
        return check_load_memory([&] { return script.at(std::min(reads++, script.size() - 1)); }, [&] { ++waits; });
    }
};

void device() {
    for (const char* good : {"gfx1150", "gfx1150:xnack-", "gfx1150:sramecc+:xnack-"}) TEST_REQUIRE(supported_gpu(good));
    for (const char* bad : {"", "gfx1151", "gfx115", "gfx11500", "gfx1103", ":gfx1150"}) TEST_REQUIRE(!supported_gpu(bad));
    TEST_REQUIRE(hip_version_text(70260201) == "7.2.60201" && hip_version_text(kMinimumHip) == "7.2.0");
    TEST_REQUIRE(hip_version_text(100200003) == "10.2.3");
}

void enough() {
    Reader r{{pc(2.25, 14)}};
    TEST_REQUIRE(r.check().enough() && r.reads == 1 && !r.waits);
    // Exactly the need passes; one byte less does not.
    MemoryReading edge{kGpuNeed, kGpuNeed, kGpuNeed, 0, kRamNeed};
    TEST_REQUIRE(edge.enough());
    --*edge.ram;
    TEST_REQUIRE(!edge.enough());
    ++*edge.ram;
    edge.used = 1;
    TEST_REQUIRE(!edge.enough());
}

// HIP does not see what other programs use, so its own figure alone would
// accept a full GPU.
void other_programs() {
    Reader r{{pc(8, 3)}};
    const auto text = RequireThrows<std::runtime_error>([&] { r.check(); });
    TEST_REQUIRE(r.reads == 11 && r.waits == 10);
    TEST_REQUIRE(text.find("not enough free memory") != text.npos && text.find("GPU memory 1.00 GiB free, 5 GiB needed") != text.npos);
    TEST_REQUIRE(text.find("RAM 3.00 GiB free, 2 GiB needed") != text.npos);
    TEST_REQUIRE(!pc(7, 14, 8, 8).enough());  // a HIP total without shared memory
    TEST_REQUIRE(!pc(9, 14, 8, 8).enough());  // use can exceed the size for a moment
    TEST_REQUIRE(!pc(0, 1.5).enough());
    auto held = pc(0, 14); // HIP's own figure still counts
    held.hip_free = gib(1);
    TEST_REQUIRE(!held.enough());
}

// A small set-aside is normal on a laptop. The rest comes out of RAM, and the
// same RAM must not be promised twice.
void shared_memory() {
    TEST_REQUIRE(pc(0.4, 20, 0.5, 16).enough());
    TEST_REQUIRE(!pc(0.4, 6, 0.5, 16).enough());
    TEST_REQUIRE(pc(8, 7).enough() && !pc(8, 6.9).enough());
}

void passing_shortage() {
    Reader r{{pc(8, 3), pc(8, 3), pc(2, 14)}};
    TEST_REQUIRE(r.check().enough() && r.reads == 3 && r.waits == 2);
    // The first reading of a counter can be missing.
    auto starting = pc(0, 14);
    starting.used.reset();
    Reader late{{starting, pc(8, 3)}};
    RequireThrows<std::runtime_error>([&] { late.check(); });
    TEST_REQUIRE(late.reads == 11);
}

void unknown() {
    Reader none{{MemoryReading{}}};
    const auto reading = none.check(); // never refuses on a missing counter
    TEST_REQUIRE(none.reads == 11 && reading.text() == "GPU memory unknown, 5 GiB needed; RAM unknown, 2 GiB needed");
    // Without the other programs' share, HIP's large figure is not free memory.
    for (auto missing : {&MemoryReading::used, &MemoryReading::dedicated, &MemoryReading::hip_total}) {
        auto partial = pc(0, 14);
        (partial.*missing).reset();
        TEST_REQUIRE(partial.enough() && partial.text().starts_with("GPU memory unknown"));
        partial.hip_free = gib(1);
        TEST_REQUIRE(!partial.enough());
        partial = pc(0, 1);
        (partial.*missing).reset();
        TEST_REQUIRE(!partial.enough()); // the known one still counts
    }
}
} // namespace

int main() {
    RunTest(device, "one GPU architecture, with or without feature flags; HIP version text");
    RunTest(enough, "enough memory is read once; the limits are exact");
    RunTest(other_programs, "memory used by other programs counts; the refusal names the numbers");
    RunTest(shared_memory, "memory shared with the PC counts once, not as GPU memory and RAM");
    RunTest(passing_shortage, "a short shortage or a late counter is read again before the decision");
    RunTest(unknown, "a missing counter never refuses, a known shortage still does");
}
