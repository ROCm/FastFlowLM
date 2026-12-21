/// \file weights.cpp
/// \brief Test unaligned packed loads and PLE widening without allocating device weights.
#include "models/qwen4/adaptive/weight_plan.hpp"
#include "header_input.hpp"

namespace {
using namespace flm::qwen4::adaptive;
using View = std::span<const std::byte>;

struct FakeDisk {
    std::vector<std::byte> page = std::vector<std::byte>(kReadBytes);
    size_t issued[2]{};
    uint64_t size(size_t shard) const { return header_input::lengths.at(shard); }
    void submit(size_t i, size_t shard, uint64_t offset, size_t n) {
        TEST_REQUIRE(shard == 0 && !(offset % 4096) && n <= kReadBytes);
        issued[i] = n;
    }
    View take(size_t i, std::stop_token) const { return {page.data(), issued[i]}; }
    bool cancel_and_drain() noexcept { return true; }
};

struct Sink {
    uint64_t written = 0, pending = 0, total = 0;
    int keys = 0, taps = 0;
    Drain result = Drain::Complete;
    Drain prepared(uint64_t dst, View data) {
        TEST_REQUIRE(dst == ((written + 255) & ~uint64_t{255}) || dst == written);
        if (!written) TEST_REQUIRE(std::ranges::equal(data, std::as_bytes(std::span(gdn_l2_scale))));
        written = dst + data.size();
        total += data.size();
        return result;
    }
    Drain stage(uint64_t dst, View data) {
        TEST_REQUIRE(dst == pending && dst + data.size() <= kReadBytes);
        pending += data.size();
        total += data.size();
        return result;
    }
    Drain widen(PleTile tile, uint64_t dst) {
        TEST_REQUIRE(dst == ((written + 255) & ~uint64_t{255}));
        TEST_REQUIRE(pending == (tile == PleTile::Taps ? 65536 : 1048576));
        written = dst + pending * 2;
        pending = 0;
        ++(tile == PleTile::Taps ? taps : keys);
        return result;
    }
};

void geometry() {
    TEST_REQUIRE(WeightPlan::bytes(Layout::D1io) == 1859193344);
    TEST_REQUIRE(WeightPlan::bytes(Layout::Cio) == 3142650368);
    RequireThrows<std::invalid_argument>([] { WeightPlan::bytes(static_cast<Layout>(99)); });
    ReadQueue<FakeDisk> q;
    Sink sink{512};
    const WeightLoad key{24737120, 33554432, 512, PleTile::Projection};
    TEST_REQUIRE(load_weight(q, key, Condition::Normal, {}, sink) == Drain::Complete);
    TEST_REQUIRE(sink.keys == 32 && !sink.pending && sink.total == 33554432);
    TEST_REQUIRE(sink.written == 67109376 && q.submitted_bytes() == 33554432 + 4096);
    const WeightLoad taps{24671584, 65536, sink.written, PleTile::Taps};
    TEST_REQUIRE(load_weight(q, taps, Condition::Pressure, {}, sink) == Drain::Complete);
    TEST_REQUIRE(sink.taps == 1 && !sink.pending && sink.written == 67240448);
    const WeightLoad raw{14457036896, 349634560, sink.written, {}};
    TEST_REQUIRE(load_weight(q, raw, Condition::Normal, {}, sink) == Drain::Complete);
    TEST_REQUIRE(sink.written == 416875008 && q.submitted_bytes() == 349634560 + 4096);
}

void interruption() {
    ReadQueue<FakeDisk> q;
    Sink sink{512};
    const WeightLoad key{24737120, 33554432, 512, PleTile::Projection};
    for (const auto& bad : std::array<WeightLoad, 5>{{
             {0, 1, 512, {}}, {24737120, 0, 512, {}}, {24737120, 1048577, 512, PleTile::Projection},
             {24737120, 1048576, 512, PleTile::Taps}, {UINT64_MAX - 31, 64, 512, {}}}})
        RequireThrows<std::invalid_argument>([&] { load_weight(q, bad, Condition::Normal, {}, sink); });
    TEST_REQUIRE(!q.submitted_bytes() && !sink.total);
    std::stop_source stop;
    stop.request_stop();
    TEST_REQUIRE(load_weight(q, key, Condition::Normal, stop.get_token(), sink) == Drain::Cancelled);
    TEST_REQUIRE(!sink.total);
    sink.result = Drain::Uncertain;
    TEST_REQUIRE(load_weight(q, key, Condition::Normal, {}, sink) == Drain::Uncertain);
    TEST_REQUIRE(sink.pending && !sink.keys);
    RequireThrows<std::logic_error>([&] { load_weight(q, key, Condition::Normal, {}, sink); });
}

void bindings() {
    const auto directory = header_input::read();
    for (const auto layout : {Layout::D1io, Layout::Cio}) {
        const WeightPlan plan(directory, layout);
        const bool cio = layout == Layout::Cio;
        ReadQueue<FakeDisk> q;
        Sink sink;
        TEST_REQUIRE(plan.prepare(q, Condition::Normal, {}, sink) == Drain::Complete);
        TEST_REQUIRE(sink.written == WeightPlan::bytes(layout));
        TEST_REQUIRE(sink.total == 1817176576ULL + 512 + (cio ? 1283457024 : 0));
        TEST_REQUIRE(sink.keys == 40 && sink.taps == 1 && !sink.pending);
        for (int layer = 0; layer < 40; ++layer)
            TEST_REQUIRE(plan.weights(layer) == routed_weights(layer));
        const char label = cio ? 'C' : 'D';
        for (const auto& load : plan.loads())
            std::cout << label << " load " << load.file << ' ' << load.bytes << ' ' << load.dest << ' '
                      << (!load.tile ? "copy" : *load.tile == PleTile::Taps ? "taps" : "projection") << '\n';
        for (const auto& [key, slots] : plan.operands()) {
            const auto [kind, layer] = key;
            for (const auto& arg : slots)
                std::cout << label << " arg " << static_cast<int>(kind) << ' ' << layer << ' '
                          << arg.index << ' ' << arg.bank << ' ' << arg.offset << ' ' << arg.bytes << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--headers") {
        RunTest(bindings, "pinned weight plans");
        return 0;
    }
    if (argc != 1) return 2;
    RunTest(geometry, "aligned load budget, unaligned projection tiles, taps and 349 MB logical readout");
    RunTest(interruption, "malformed ranges, cancellation and quarantined tile transfer");
}
