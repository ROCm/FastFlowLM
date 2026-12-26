/// \file weights.cpp
/// \brief Test unaligned packed loads and PLE widening without allocating device weights.
#include "models/qwen4/adaptive/weight_plan.hpp"
#include "synthetic_directory.hpp"

namespace {
using namespace flm::qwen4::adaptive;
using View = std::span<const std::byte>;

struct FakeDisk {
    std::vector<std::byte> page = std::vector<std::byte>(kReadBytes);
    size_t issued[kReadSlots]{};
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
    int keys = 0, taps = 0, index_keys = 0;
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
        TEST_REQUIRE(pending == (tile == PleTile::Taps ? 65536 : tile == PleTile::IndexKey ? 524288 : 1048576));
        written = dst + pending * 2;
        pending = 0;
        ++(tile == PleTile::Taps ? taps : tile == PleTile::IndexKey ? index_keys : keys);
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
    const WeightLoad index_key{24737120, 524288, sink.written, PleTile::IndexKey};
    TEST_REQUIRE(load_weight(q, index_key, Condition::Normal, {}, sink) == Drain::Complete);
    TEST_REQUIRE(sink.index_keys == 1 && !sink.pending && sink.written == 416875008 + 1048576);
}

void edit_record(std::vector<Weight>& records, std::string_view name, auto change) {
    const auto it = std::ranges::find(records, name, &Weight::name);
    TEST_REQUIRE(it != records.end());
    change(*it);
}

// Past the dense window the plan loads each full layer's indexer: K widens from
// a half tile, Q from two projection tiles, the norms copy. Wrong geometry is
// rejected; a dense plan only requires the names and never reads them.
void indexed() {
    for (const auto layout : {Layout::D1io, Layout::Cio}) {
        TEST_REQUIRE(WeightPlan::bytes(layout, 2048) == WeightPlan::bytes(layout));
        TEST_REQUIRE(WeightPlan::bytes(layout, 4096) == WeightPlan::bytes(layout) + 52439040);
    }
    const auto directory = synthetic_directory::make();
    for (const size_t bad : {size_t{0}, size_t{2049}, size_t{2051}, size_t{2054}, size_t{131076}})
        RequireThrows<std::invalid_argument>([&] { const WeightPlan plan(directory, Layout::D1io, bad); });
    const WeightPlan dense(directory, Layout::D1io), plan(directory, Layout::D1io, 4096);
    TEST_REQUIRE(dense.capacity() == 2048 && plan.capacity() == 4096);
    uint64_t totals[2]{};
    for (const auto* p : {&dense, &plan}) {
        ReadQueue<FakeDisk> q;
        Sink sink;
        TEST_REQUIRE(p->prepare(q, Condition::Normal, {}, sink) == Drain::Complete);
        TEST_REQUIRE(sink.written == WeightPlan::bytes(Layout::D1io, p->capacity()) && !sink.pending);
        TEST_REQUIRE(sink.keys == (p == &plan ? 60 : 40) && sink.index_keys == (p == &plan ? 10 : 0));
        totals[p == &plan] = sink.total;
    }
    TEST_REQUIRE(totals[1] - totals[0] == 10 * (524288 + 2097152 + 1024));

    std::vector<std::pair<uint64_t, uint64_t>> spans;
    for (int layer = 0; layer < 40; ++layer) {
        const bool full = layer % 4 == 3;
        for (const auto kind : {Split::IndexKeys, Split::IndexPool, Split::IndexSelect}) {
            TEST_REQUIRE(!dense.operands().contains({kind, layer}));
            TEST_REQUIRE(plan.operands().contains({kind, layer}) == full);
        }
        if (!full) continue;
        const auto expect = [&](Split kind, std::initializer_list<std::pair<size_t, uint64_t>> want) {
            const auto& slots = plan.operands().at({kind, layer});
            TEST_REQUIRE(slots.size() == want.size());
            auto at = want.begin();
            for (const auto& arg : slots) {
                TEST_REQUIRE(!arg.bank && arg.index == at->first && arg.bytes == at->second);
                spans.emplace_back(arg.offset, arg.bytes);
                ++at;
            }
        };
        expect(Split::IndexKeys, {{0, 1048576}});
        expect(Split::IndexPool, {{11, 512}});
        expect(Split::IndexSelect, {{0, 4194304}, {5, 512}});
    }
    std::ranges::sort(spans);
    TEST_REQUIRE(spans.size() == 40 && spans.back().first + spans.back().second <= plan.bytes(Layout::D1io, 4096));
    for (size_t i = 1; i < spans.size(); ++i)
        TEST_REQUIRE(spans[i - 1].first + spans[i - 1].second <= spans[i].first);

    const auto rejects = [&](std::string_view name, auto change, bool dense_too) {
        const auto edited = synthetic_directory::make(
            {[&](std::vector<Weight>& records) { edit_record(records, name, change); }});
        RequireThrows<std::invalid_argument>([&] { const WeightPlan bad(edited, Layout::D1io, 4096); });
        if (dense_too) RequireThrows<std::invalid_argument>([&] { const WeightPlan bad(edited, Layout::D1io); });
        else const WeightPlan good(edited, Layout::D1io);
    };
    rejects("blk.3.indexer.k_proj.weight", [](Weight& w) { w.type = 0; }, false);
    rejects("blk.39.indexer.q_proj.weight", [](Weight& w) { w.ne = {512, 2048, 1}; }, false);
    rejects("blk.7.indexer.k_proj.weight", [](Weight& w) { w.bytes = 1048576; }, false);
    rejects("blk.11.indexer.k_norm.weight", [](Weight& w) { w.type = 30; }, false);
    rejects("blk.15.indexer.q_norm.weight", [](Weight& w) { w.name = "blk.15.indexer.q_norm.bias"; }, true);
}

void interruption() {
    ReadQueue<FakeDisk> q;
    Sink sink{512};
    const WeightLoad key{24737120, 33554432, 512, PleTile::Projection};
    for (const auto& bad : std::array<WeightLoad, 5>{{
             {0, 1, 512, {}}, {24737120, 0, 512, {}}, {24737120, 1048577, 512, PleTile::Projection},
             {24737120, 1048576, 512, PleTile::Taps}, {UINT64_MAX - 31, 64, 512, {}}}})
        RequireThrows<std::invalid_argument>([&] { load_weight(q, bad, Condition::Normal, {}, sink); });
    for (const auto& bad : std::array<WeightLoad, 2>{{
             {24737120, 1048576, 512, PleTile::IndexKey}, {24737120, 524288, 512, PleTile::Projection}}})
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
    RunTest(indexed, "indexer weights: widening, slots and wrong-geometry rejection past the dense window");
}
