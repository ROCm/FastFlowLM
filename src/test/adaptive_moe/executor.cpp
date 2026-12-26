/// \file executor.cpp
/// \brief Host-only integration. No HIP or EP library linked. No tensor payload.
#include "executor_fixture.hpp"
#include "synthetic_directory.hpp"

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
    TEST_REQUIRE(io.settle() == Drain::Uncertain && calls.fences == 1);
    std::vector<std::byte> separate(kReadBytes);
    calls.bridge = separate;
    HipTransfers other(calls.transfers(), 3, separate);
    host.fill(std::byte{77});
    TEST_REQUIRE(other.upload(device.data(), host) == Drain::Complete && calls.fences == 1);
    host.fill(std::byte{});
    TEST_REQUIRE(separate[0] == std::byte{77}); // no borrowed pointer can still be in use
    TEST_REQUIRE(other.settle() == Drain::Uncertain && calls.fences == 2);
    RequireThrows<std::logic_error>([&] { other.zero(device); });
}

// Uploads share one fence. A ring without room drains before it reuses a byte
// that a pending copy may still read.
void ring() {
    std::vector<std::byte> staging(kReadBytes);
    std::vector<std::byte> device(9 * 200'000);
    Calls calls(staging);
    calls.arena = device;
    HipTransfers io(calls.transfers(), 3, staging);
    std::vector<std::byte> source(200'000);
    for (int i = 0; i < 9; ++i) {
        std::ranges::fill(source, std::byte(i + 1));
        TEST_REQUIRE(io.upload(device.data() + i * source.size(), source) == Drain::Complete);
        TEST_REQUIRE(calls.fences == i / 5);
    }
    TEST_REQUIRE(device.back() == std::byte{} && io.settle() == Drain::Complete && io.settle() == Drain::Complete);
    TEST_REQUIRE(calls.fences == 2 && calls.copies == 9);
    for (size_t i = 0; i < device.size(); ++i) TEST_REQUIRE(device[i] == std::byte(i / source.size() + 1));
    std::vector<std::byte> whole(kReadBytes, std::byte{99});
    calls.arena = whole;
    TEST_REQUIRE(io.upload(whole.data(), whole) == Drain::Complete && io.settle() == Drain::Complete);
    RequireThrows<std::invalid_argument>([&] { io.upload(whole.data(), std::vector<std::byte>(kReadBytes + 1)); });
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
        TEST_REQUIRE(picks[0].expert == 0 && picks[0].coefficient == 0);
    }
}

// Both Top-8 exports arrive in one copy, the coefficients one alignment gap
// after the ids as in the activation frame. Anything else is rejected unread.
void router_readback() {
    std::vector<std::byte> staging(kReadBytes);
    constexpr size_t spread = 2 * 32 * TextPlans::max_rows; // both exports of the widest frame
    alignas(256) std::array<std::byte, spread + 256> device{};
    Calls calls(staging);
    calls.arena = device;
    for (int i = 0; i < 8; ++i) {
        const int32_t id = 100 + i;
        const float weight = 0.5f + i;
        std::memcpy(device.data() + 4 * i, &id, 4);
        std::memcpy(device.data() + 256 + 4 * i, &weight, 4);
    }
    HipTransfers io(calls.transfers(), 3, staging);
    std::array<Pick, 8> picks{};
    const auto at = [&](size_t offset) { return View(device).subspan(offset, 32); };
    TEST_REQUIRE(download_router(io, at(0), at(256), picks, {}) == Drain::Complete);
    TEST_REQUIRE(calls.downloads == 1 && calls.fences == 1);
    for (int i = 0; i < 8; ++i) TEST_REQUIRE(picks[i].expert == 100 + i && picks[i].coefficient == 0.5f + i);
    const auto reject = [&](View ids, View coefficients) {
        RequireThrows<std::invalid_argument>([&] { download_router(io, ids, coefficients, picks, {}); });
    };
    reject(at(256), at(0));    // before the ids
    reject(at(0), at(28));     // overlapping them
    reject(at(0), at(spread - 28)); // beyond one frame's spread
    TEST_REQUIRE(calls.downloads == 1);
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

// The real decoder path past the dense window: indexer weights widen into the
// prepared arena, every indexer split binds its layer's own weights and a tile
// past 2048 selects before the wider attention. No numerics here.
void indexed() {
    constexpr size_t capacity = 8192;
    const auto directory = synthetic_directory::make();
    const WeightPlan plan(directory, Layout::D1io, capacity);
    struct alignas(256) Arena { std::array<std::byte, SerialDecoder<Disk, Calls>::bytes(33, capacity)> data; };
    auto arena = std::make_unique_for_overwrite<Arena>();
    std::vector<std::byte> bridge(kReadBytes);
    std::vector<float> logits(kStoredRows);
    Calls calls(bridge);
    calls.arena = arena->data;
    calls.reset_size = capacity * 20 * 1024 + 66158592 + 10 * (36 * 512 + (capacity / 4 + 9) * 512);
    calls.extra_zero = capacity * sizeof(uint16_t);
    ReadQueue<Disk> queue;
    const DeviceRange fixed{reinterpret_cast<void*>(kBackbone), WeightPlan::bytes(Layout::D1io, capacity)};
    const DeviceRange dense{reinterpret_cast<void*>(kBackbone), WeightPlan::bytes(Layout::D1io)};
    const DeviceRange bank{reinterpret_cast<void*>(kBank), 1ULL << 30};
    HipTransfers io(calls.transfers(), 3, bridge);
    RequireThrows<std::invalid_argument>([&] {
        HipepDecoder bad(kPlans, plan, queue, io, dense, bank, arena->data, Bytes{}, logits);
    });
    HipepDecoder decoder(kPlans, plan, queue, io, fixed, bank, arena->data, Bytes{}, logits);
    TEST_REQUIRE(decoder.prepare(calls.api(), Condition::Normal, {}) == Drain::Complete);
    TEST_REQUIRE(calls.projections == 41 + 30 && !calls.steps); // ten K tiles and twenty Q tiles more
    TextSequence journal(kPlans, capacity);
    const auto run = [&](const TextStep& s) { return decoder.run(s, Condition::Normal, {}); };
    const std::vector<int32_t> prompt(2100);
    TEST_REQUIRE(journal.consume(kPlans, Phase::Prefill, prompt, true, run) == Drain::Complete);
    // Only [2046, 2079) and [2079, 2100) reach past the dense window.
    TEST_REQUIRE(calls.selections == 2 * 10 && calls.long_attention == 2 * 10);
    TEST_REQUIRE(journal.consume(kPlans, Phase::Decode, std::array{17}, true, run) == Drain::Complete);
    TEST_REQUIRE(calls.selections == 3 * 10 && calls.long_attention == 3 * 10);
    // Multi-row tiles bind the whole window; the decode binds the 4K prefix.
    std::set<std::tuple<bool, int64_t, int64_t>> shapes;
    for (bool selection : {false, true})
        shapes.insert({{selection, 33, capacity}, {selection, 21, capacity}, {selection, 1, 4096}});
    TEST_REQUIRE(calls.long_shapes == shapes);
    const Split kinds[]{Split::IndexKeys, Split::IndexPool, Split::IndexSelect, Split::IndexSelect};
    const size_t slot[]{0, 11, 0, 5};
    for (int i = 0; i < 4; ++i) {
        std::set<uintptr_t> want;
        for (int layer = 3; layer < 40; layer += 4)
            for (const auto& arg : plan.operands().at({kinds[i], layer}))
                if (arg.index == slot[i]) want.insert(kBackbone + arg.offset);
        TEST_REQUIRE(want.size() == 10 && calls.indexer[i] == want);
    }
    TEST_REQUIRE(calls.zeroes == 2 && !calls.pending && calls.fences < calls.copies);
}

// What the kernels compute from an entry: every route of every slot, for every
// output column, exactly once.
void route_table() {
    std::vector<int32_t> slots(8 * 40);
    for (size_t i = 0; i < slots.size(); ++i) slots[i] = i % 8 == 0 ? 636 : static_cast<int32_t>(i * i % 97);
    const RouteTable table(slots);
    TEST_REQUIRE(table.members.size() == slots.size());
    for (const int spans : {4, 8}) { // the groups of one entry in either expert kernel
        std::vector<int> seen(slots.size() * spans);
        for (size_t group = 0; group < table.entries.size() * spans; ++group) {
            const auto& e = table.entries[group / spans];
            const auto unit = static_cast<int>(e.index * spans + group % spans);
            const int span = unit / e.chunks, at = unit % e.chunks * 8;
            TEST_REQUIRE(span < spans && at < e.count);
            for (int j = at; j < std::min(at + 8, e.count); ++j) {
                const auto route = table.members[e.first + j];
                TEST_REQUIRE(slots[route] == e.slot);
                ++seen[route * spans + span];
            }
        }
        TEST_REQUIRE(std::ranges::all_of(seen, [](int n) { return n == 1; }));
    }
    RequireThrows<std::invalid_argument>([] { RouteTable bad(std::vector<int32_t>{kLateSlots}); });
    RequireThrows<std::invalid_argument>([] { RouteTable bad(std::vector<int32_t>{-1}); });
}

// FLM's kernels in the real decoder: no graph is prepared for their splits,
// one fence serves a whole layer, and a wide tile reads the next layer beside
// them without touching an expert still in use.
void own_kernels() {
    constexpr TextPlans plans{9, 10, 11, 12, 512};
    const auto directory = synthetic_directory::make();
    const WeightPlan plan(directory, Layout::D1io);
    const auto bytes = decoder_arena_bytes(plans.rows);
    std::vector<std::byte> bridge(2 * kReadBytes), memory(bytes + 256);
    const auto arena = Bytes(memory).subspan(256 - reinterpret_cast<uintptr_t>(memory.data()) % 256, bytes);
    std::vector<float> logits(kStoredRows);
    enum class Variant { Normal, LaunchFailure, StopBeside, FenceFailure };
    for (const auto variant : {Variant::Normal, Variant::LaunchFailure, Variant::StopBeside, Variant::FenceFailure}) {
        Calls calls(bridge);
        calls.arena = arena;
        calls.d1io.reset();
        auto api = calls.transfers();
        api.side = Calls::side();
        api.side_fence = Calls::side_sync;
        ReadQueue<Disk> queue;
        const DeviceRange fixed{reinterpret_cast<void*>(kBackbone), WeightPlan::bytes(Layout::D1io)};
        const DeviceRange bank{reinterpret_cast<void*>(kBank), 1ULL << 30};
        HipTransfers io(api, 3, bridge);
        auto short_scratch = Calls::kernels(plans.rows / 2);
        RequireThrows<std::invalid_argument>([&] {
            HipepDecoder bad(plans, plan, queue, io, fixed, bank, arena, Bytes{}, logits, short_scratch);
        });
        HipepDecoder decoder(plans, plan, queue, io, fixed, bank, arena, Bytes{}, logits, Calls::kernels(plans.rows));
        TEST_REQUIRE(decoder.prepare(calls.api(), Condition::Normal, {}) == Drain::Complete);
        TEST_REQUIRE(calls.codes.size() == HipepProgram::compile_budget(Layout::D1io, plans, attention_capacity, true));
        for (const auto& code : calls.codes)
            TEST_REQUIRE(code.count != 18 && code.count != 26 && code.count != 16 && !code.combine);
        TextSequence journal(plans);
        const auto run = [&](const TextStep& s) { return decoder.run(s, Condition::Normal, {}); };
        const std::vector<int32_t> prompt(530); // 512 and 18
        std::stop_source stop;
        if (variant == Variant::LaunchFailure) calls.fail_launch = 500;
        if (variant == Variant::StopBeside) calls.stop_on_beside = &stop;
        if (variant == Variant::FenceFailure) calls.fail_side_sync = true;
        const auto rc = journal.consume(plans, Phase::Prefill, prompt, true, [&](const TextStep& step) {
            return decoder.run(step, Condition::Normal, stop.get_token());
        });
        if (variant == Variant::LaunchFailure || variant == Variant::FenceFailure) {
            TEST_REQUIRE(rc == Drain::Uncertain && journal.poisoned() && !calls.heads);
            if (variant == Variant::LaunchFailure) TEST_REQUIRE(calls.launched == 500);
            else TEST_REQUIRE(calls.pending && !calls.beside.empty());
            RequireThrows<std::logic_error>([&] { run({Phase::Prefill, 11, std::span(prompt).first(1), 0, false, true}); });
            continue;
        }
        if (variant == Variant::StopBeside) {
            TEST_REQUIRE(rc == Drain::Cancelled && journal.history().empty() && !calls.heads);
            TEST_REQUIRE(calls.copies_beside == 1 && !calls.pending && calls.beside.empty());
            calls.stop_on_beside = nullptr;
            TEST_REQUIRE(journal.consume(plans, Phase::Prefill, std::span(prompt).first(1), true, run) == Drain::Complete);
            TEST_REQUIRE(journal.history().size() == 1 && calls.heads == 1);
            continue;
        }
        TEST_REQUIRE(rc == Drain::Complete && calls.copies_beside > 0);
        const auto beside = calls.copies_beside;
        const auto wide_launches = calls.launched;
        TEST_REQUIRE(journal.consume(plans, Phase::Decode, std::array{17}, true, run) == Drain::Complete);
        TEST_REQUIRE(calls.copies_beside == beside && calls.launched == wide_launches / 2 * 3); // one row reads nothing ahead
        const auto count = [&](Kernel k) { return calls.launches[static_cast<size_t>(k)]; };
        TEST_REQUIRE(count(Kernel::MixUp) == 240 && count(Kernel::Combine) == 240 && count(Kernel::GdnRule) == 90);
        TEST_REQUIRE(count(Kernel::SwigluEarly) == 24 && count(Kernel::ProjectLate) == 96 && count(Kernel::RouterTop) == 120);
        TEST_REQUIRE(count(Kernel::DenseSharedIn) == 240 && !calls.pending && calls.beside.empty());
    }
}

void integration() {
    const auto directory = header_input::read();
    struct alignas(256) Arena { std::array<std::byte, 116698880> data; };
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
        TEST_REQUIRE(calls.steps == 1157 && calls.routes == 120 && calls.routed == 120 && calls.heads == 2);
        TEST_REQUIRE(calls.expert_bytes == (layout == Layout::Cio ? 349437952 : 389545984));
        TEST_REQUIRE(calls.zeroes == 1 && !calls.pending && calls.fences < calls.copies);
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
    RunTest(ring, "uploads share one fence and staging is reused only after it");
    RunTest(router_fence, "stop or uncertainty at the Top-8 fence publishes no picks");
    RunTest(router_readback, "one copy delivers both Top-8 exports and rejects a wider layout");
    RunTest(indexed, "an indexed plan through HipepDecoder: widening, weight slots and selection tiles");
    RunTest(route_table, "an expert's kernel entries cover each of its routes and columns once");
    RunTest(own_kernels, "FLM's kernels through HipepDecoder: no graph for them, reads beside them, a failed launch");
    RunTest(alias, "reject partial or complete borrow of transfer staging before submission");
    RunTest(spans, "opaque aligned device ranges, bounds, aliases and overflow");
}
