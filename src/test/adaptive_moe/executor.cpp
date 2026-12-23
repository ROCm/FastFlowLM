/// \file executor.cpp
/// \brief Host-only integration. No HIP or EP library linked. No tensor payload.
#include "executor_fixture.hpp"

namespace {
using namespace executor_fixture;

void fault() {
    std::vector<std::byte> staging(kReadBytes);
    Calls calls(staging);
    HipTransfers io(calls.transfers(), 3, staging);
    std::array<std::byte, 16> host{}, device{};
    calls.arena = device;
    device.fill(std::byte{33});
    calls.fail_sync = true;
    TEST_REQUIRE(io.download(host, device.data()) == Drain::Uncertain);
    TEST_REQUIRE(host[0] == std::byte{} && staging[0] == std::byte{33});
    RequireThrows<std::logic_error>([&] { io.upload(device.data(), host); });
    TEST_REQUIRE(calls.selected == 1 && calls.fences == 1 && calls.copies == 1);
    std::vector<std::byte> separate(kReadBytes);
    calls.bridge = separate.data();
    HipTransfers other(calls.transfers(), 3, separate);
    host.fill(std::byte{77});
    TEST_REQUIRE(other.upload(device.data(), host) == Drain::Uncertain);
    host.fill(std::byte{});
    TEST_REQUIRE(separate[0] == std::byte{77}); // no borrowed pointer can still be in use
}

void router_fence() {
    std::vector<std::byte> staging(kReadBytes);
    std::array<std::byte, 64> device{};
    for (bool fail : {false, true}) {
        Calls calls(staging);
        calls.arena = device;
        std::stop_source stop;
        calls.stop_on_sync = &stop;
        calls.fail_sync = fail;
        HipTransfers io(calls.transfers(), 3, staging);
        std::array<Pick, 8> picks{};
        const auto rc = download_router(io, View(device).first(32), View(device).last(32), picks, stop.get_token());
        TEST_REQUIRE(rc == (fail ? Drain::Uncertain : Drain::Cancelled));
        TEST_REQUIRE(stop.stop_requested() && calls.downloads == 1 && calls.fences == 1);
    }
}

void alias() {
    std::vector<std::byte> host(kReadBytes + 16);
    Calls calls(host);
    HipTransfers io(calls.transfers(), 3, Bytes(host).first(kReadBytes));
    std::array<std::byte, 32> device{};
    calls.arena = device;
    RequireThrows<std::invalid_argument>([&] { io.download(Bytes(host).last(32), device.data()); });
    RequireThrows<std::invalid_argument>([&] { io.upload(device.data(), View(host).subspan(64, 32)); });
    TEST_REQUIRE(!calls.selected && !calls.copies);
    TEST_REQUIRE(io.download(Bytes(host).last(16), device.data()) == Drain::Complete);
    TEST_REQUIRE(calls.copies == 1 && calls.fences == 1);
}

void spans() {
    const DeviceRange a{reinterpret_cast<void*>(kBackbone), 1024};
    const DeviceRange b{reinterpret_cast<void*>(kBackbone + 512), 1024};
    TEST_REQUIRE(a.overlaps(b) && b.overlaps(a));
    TEST_REQUIRE(a.at(1023, 1) == reinterpret_cast<void*>(kBackbone + 1023));
    RequireThrows<std::invalid_argument>([&] { a.at(1023, 2); });
    RequireThrows<std::invalid_argument>([&] { a.at(UINT64_MAX, 1); });
    RequireThrows<std::invalid_argument>([] { DeviceRange bad{reinterpret_cast<void*>(UINTPTR_MAX - 255), 512}; });
    RequireThrows<std::invalid_argument>([] { DeviceRange bad{nullptr, 512}; });
    RequireThrows<std::invalid_argument>([] { DeviceRange bad{reinterpret_cast<void*>(kBackbone + 1), 256}; });
}

void integration() {
    const auto directory = header_input::read();
    struct alignas(256) Arena { std::array<std::byte, 116659968> data; };
    auto arena = std::make_unique_for_overwrite<Arena>();
    std::vector<std::byte> bridge(kReadBytes);
    std::vector<float> logits(kStoredRows);
    for (auto layout : {Layout::D1io, Layout::Cio}) {
        WeightPlan plan(directory, layout);
        Calls calls(bridge);
        calls.arena = arena->data;
        ReadQueue<Disk> queue;
        const DeviceRange fixed{reinterpret_cast<void*>(kBackbone), WeightPlan::bytes(layout)};
        const DeviceRange bank{reinterpret_cast<void*>(kBank), 1ULL << 30};
        HipTransfers io(calls.transfers(), 3, bridge);
        std::vector<float> shared(kHostSlotBytes / sizeof(float) + kStoredRows - 1);
        const auto retained = std::as_writable_bytes(std::span(shared)).first(kHostSlotBytes);
        RequireThrows<std::invalid_argument>([&] {
            HipepDecoder bad(kPlans, plan, queue, io, fixed, bank, arena->data,
                             retained, std::span(shared).last(kStoredRows));
        });
        RequireThrows<std::invalid_argument>([&] {
            HipepDecoder bad(kPlans, plan, queue, io, fixed, bank, arena->data,
                             Bytes(arena->data).last(kHostSlotBytes), logits);
        });
        HipepDecoder decoder(kPlans, std::move(plan), queue, io, fixed, bank, arena->data, Bytes{}, logits);
        TextSequence journal(kPlans);
        const auto run = [&](const TextStep& s) { return decoder.run(s, Condition::Normal, {}); };
        const std::array<int32_t, 34> prompt{};
        const TextStep one{Phase::Prefill, 11, std::span(prompt).first(1), 0, false, true};
        RequireThrows<std::logic_error>([&] { run(one); });
        RequireThrows<std::logic_error>([&] { decoder.logits(); });
        std::stop_source stop;
        stop.request_stop();
        TEST_REQUIRE(decoder.prepare(calls.api(), Condition::Normal, stop.get_token()) == Drain::Cancelled);
        RequireThrows<std::invalid_argument>([&] { decoder.prepare(calls.api(), Condition::Critical, {}); });
        TEST_REQUIRE(!calls.copies && calls.codes.empty());
        TEST_REQUIRE(decoder.prepare(calls.api(), Condition::Normal, {}) == Drain::Complete);
        TEST_REQUIRE(calls.projections == 41 && !calls.steps);
        RequireThrows<std::logic_error>([&] { decoder.prepare(calls.api(), Condition::Normal, {}); });
        TEST_REQUIRE(journal.consume(kPlans, Phase::Prefill, prompt, true, run) == Drain::Complete);
        TEST_REQUIRE(decoder.logits()[0] == 1.0f);
        TEST_REQUIRE(journal.consume(kPlans, Phase::Decode, std::array{17}, true, run) == Drain::Complete);
        TEST_REQUIRE(decoder.logits()[0] == 2.0f);
        TEST_REQUIRE(calls.steps == 1221 && calls.routes == 120 && calls.routed == 120 && calls.heads == 2);
        TEST_REQUIRE(calls.expert_bytes == (layout == Layout::Cio ? 349437952 : 389545984));
        TEST_REQUIRE(calls.zeroes == 1 && calls.fences == calls.copies + calls.zeroes);
        std::cout << (layout == Layout::Cio ? 'C' : 'D') << " shapes=" << calls.codes.size()
                  << " tiles=" << calls.projections << " calls=" << calls.steps << " routes=" << calls.routes
                  << " cold=" << calls.expert_bytes << " fences=" << calls.fences << '\n';
        calls.fails = 121;
        TEST_REQUIRE(journal.consume(kPlans, Phase::Decode, std::array{18}, true, run) == Drain::Uncertain);
        TEST_REQUIRE(journal.poisoned() && calls.heads == 2);
        RequireThrows<std::logic_error>([&] { decoder.logits(); });
        RequireThrows<std::logic_error>([&] { run(one); });
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--headers") {
        RunTest(integration, "two layouts through substituted HIP and EP, prefill, tail, decode and failed route");
        return 0;
    }
    if (argc != 1) return 2;
    RunTest(fault, "uncertain HIP transfer keeps independent staging and never publishes readback");
    RunTest(router_fence, "stop at ID fence skips coefficients and preserves uncertain completion");
    RunTest(alias, "reject partial or complete borrow of transfer staging before submission");
    RunTest(spans, "opaque aligned device ranges, bounds, aliases and overflow");
}
