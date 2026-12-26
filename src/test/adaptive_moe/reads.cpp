/// \file reads.cpp
/// \brief Deterministic completions, including faults that a fast local disk may never expose.
#include "models/qwen4/adaptive/reads.hpp"
#include "models/qwen4/adaptive/iq4_rows.hpp"
#include "../phi4_core/test_support.hpp"

#include <cstring>

namespace {
using namespace flm::qwen4::adaptive;

struct Trace {
    int sent = 0, received = 0, outstanding = 0, peak = 0, aborted = 0;
    bool short_read = false, stuck = false, fail_take = false;
    int fail_at = 0;
    std::stop_source stop;
};

// No giant sparse file. Encode each sector by its shard and absolute sector number.
std::byte pattern(size_t shard, uint64_t offset) {
    return static_cast<std::byte>(((offset / 4096) * 17 + shard * 73) % 251);
}

struct Disk {
    Trace& t;
    std::array<std::vector<std::byte>, kReadSlots> buffers;
    std::array<bool, kReadSlots> busy{};
    explicit Disk(Trace& trace) : t(trace) {}
    uint64_t size(size_t shard) const { return shard ? 11520258240ULL : 15092736096ULL; }
    void submit(size_t slot, size_t shard, uint64_t offset, size_t bytes) {
        TEST_REQUIRE(!busy.at(slot));
        if (++t.sent == t.fail_at) throw std::runtime_error("submission failed");
        busy[slot] = true;
        t.peak = std::max(t.peak, ++t.outstanding);
        auto& data = buffers[slot];
        data.resize(bytes);
        for (size_t i = 0; i < bytes; i += 4096)
            std::memset(data.data() + i, static_cast<int>(pattern(shard, offset + i)), 4096);
    }
    std::span<const std::byte> take(size_t slot, std::stop_token) {
        TEST_REQUIRE(busy.at(slot));
        if (t.fail_take) throw std::runtime_error("completion failed");
        busy[slot] = false;
        --t.outstanding;
        ++t.received;
        auto& bytes = buffers[slot];
        return {bytes.data(), bytes.size() - (t.short_read ? 1 : 0)};
    }
    bool cancel_and_drain() noexcept {
        ++t.aborted;
        if (t.stuck) return false;
        busy.fill(false);
        t.outstanding = 0;
        return true;
    }
};

// One more than the slots, so a full queue has to be refilled.
constexpr int kSlots = kReadSlots, kReads = kSlots + 1;
const auto batch = [] {
    std::array<ReadRange, kReads> all;
    for (int i = 0; i < kSlots; ++i) all[i] = {i * 8192ULL, 4096, {}};
    all.back() = {1ULL << 33, 8192, {}};
    return all;
}();
const auto complete = [](const ReadRange&, auto) { return Drain::Complete; };

void bounds() {
    Trace t;
    ReadQueue<Disk> q(t);
    for (const auto& bad : {ReadRange{1, 4096, {}}, {0, 0, {}}, {0, 4095, {}},
                            {0, (1 << 20) + 4096, {}}, {UINT64_MAX - 4095, 4096, {}},
                            {15092736096ULL & ~4095ULL, 4096, {}}}) {
        auto ranges = batch;
        ranges.back() = bad;
        RequireThrows<std::invalid_argument>([&] { q.read(0, ranges, Condition::Normal, {}, complete); });
    }
    RequireThrows<std::invalid_argument>([&] { q.read(2, batch, Condition::Normal, {}, complete); });
    RequireThrows<std::invalid_argument>([&] { q.read(0, batch, Condition::Critical, {}, complete); });
    std::vector<ReadRange> extra(kReadBatch + 1, batch.front());
    RequireThrows<std::invalid_argument>([&] { q.read(0, extra, Condition::Normal, {}, complete); });
    TEST_REQUIRE(t.sent == 0);
    TEST_REQUIRE(q.read(0, batch, Condition::Normal, {}, [&](const ReadRange& plan, auto view) {
        TEST_REQUIRE(view.size() == plan.bytes && view.front() == pattern(0, plan.offset));
        RequireThrows<std::logic_error>([&] { q.read(0, batch, Condition::Normal, {}, complete); });
        return Drain::Complete;
    }) == Drain::Complete);
    TEST_REQUIRE(t.peak == kSlots && t.received == kReads && q.submitted_bytes() == kSlots * 4096 + 8192);
    t.peak = 0;
    TEST_REQUIRE(q.read(1, batch, Condition::Pressure, {}, complete) == Drain::Complete);
    TEST_REQUIRE(t.peak == 1 && t.outstanding == 0);
}

void faults() {
    Trace t;
    ReadQueue<Disk> q(t);
    const auto run = [&] { return q.read(0, batch, Condition::Normal, t.stop.get_token(), complete); };
    t.fail_at = 2;
    RequireContains(RequireThrows<std::runtime_error>(run), "submission");
    TEST_REQUIRE(t.aborted == 1 && t.outstanding == 0 && q.submitted_bytes() == 4096);
    t.short_read = true;
    RequireContains(RequireThrows<std::runtime_error>(run), "short");
    TEST_REQUIRE(t.aborted == 2 && t.outstanding == 0 && t.received == 1);
    t.short_read = false;
    RequireContains(RequireThrows<std::runtime_error>([&] {
        q.read(0, batch, Condition::Normal, {}, [](const auto&, auto) -> Drain {
            throw std::runtime_error("sink failed");
        });
    }), "sink");
    TEST_REQUIRE(t.aborted == 3 && t.outstanding == 0 && run() == Drain::Complete);
}

void drains() {
    Trace t;
    ReadQueue<Disk> q(t);
    t.fail_take = true;
    RequireContains(RequireThrows<std::runtime_error>([&] {
        q.read(0, batch, Condition::Normal, {}, complete);
    }), "completion");
    TEST_REQUIRE(!t.outstanding && !t.received && t.aborted == 1);
    t.fail_take = false;
    TEST_REQUIRE(q.read(0, batch, Condition::Normal, t.stop.get_token(), [&](const auto&, auto) {
        t.stop.request_stop();
        return Drain::Complete;
    }) == Drain::Cancelled);
    TEST_REQUIRE(t.sent == 2 * kSlots && t.received == 1 && t.aborted == 2 && q.submitted_bytes() == kSlots * 4096);
}

void cancellation() {
    for (const bool stuck : {false, true}) {
        Trace t;
        t.stuck = stuck;
        ReadQueue<Disk> q(t);
        const auto rc = q.read(0, batch, Condition::Normal, t.stop.get_token(), [&](const auto&, auto) {
            t.stop.request_stop();
            return Drain::Complete;
        });
        TEST_REQUIRE(rc == (stuck ? Drain::Uncertain : Drain::Cancelled));
        TEST_REQUIRE(t.sent == kSlots && t.received == 1 && t.aborted == 1);
        if (stuck) {
            TEST_REQUIRE(!q.drain_for_teardown() && t.outstanding == kSlots - 1);
            t.stuck = false;
            TEST_REQUIRE(q.drain_for_teardown() && !t.outstanding && t.aborted == 3);
            // A late completion permits destruction, never new submissions.
            RequireThrows<std::logic_error>([&] { q.read(0, batch, Condition::Normal, {}, complete); });
        } else {
            TEST_REQUIRE(t.outstanding == 0);
            TEST_REQUIRE(q.read(0, batch, Condition::Normal, t.stop.get_token(), complete) == Drain::Cancelled);
            TEST_REQUIRE(t.sent == kSlots && q.submitted_bytes() == 0);
            TEST_REQUIRE(q.read(0, batch, Condition::Normal, {}, complete) == Drain::Complete);
        }
    }
}

void windows() {
    Trace t;
    ReadQueue<Disk> q(t);
    std::array<std::byte, 1152> out;
    const auto verify = [&](const Iq4Window& w) {
        out.fill(std::byte{});
        TEST_REQUIRE(read_rows(q, w.shard(), w.reads(), out, Condition::Normal, {}) == Drain::Complete);
        size_t used = 0;
        for (const auto& r : w.reads()) {
            for (size_t i = 0; i < r.bytes; ++i)
                TEST_REQUIRE(out[r.packed_offset + i] == pattern(w.shard(), r.file_offset + i));
            used += r.bytes;
        }
        for (size_t i = used; i < out.size(); ++i) TEST_REQUIRE(out[i] == std::byte{});
    };
    // Row 54 straddles a sector, the other rows overlap it in file order
    // but not packed order. Do not reread a sector or duplicate a row.
    verify(Iq4Window::ple({57, 0, 54, 0, 57, 1}));
    TEST_REQUIRE(t.sent == 1 && q.submitted_bytes() == 8192);
    verify(Iq4Window::token(248076));
    verify(Iq4Window::ple_for(42, {}));
    TEST_REQUIRE(t.sent == 18);
    const auto end = Iq4Window::ple({160003583});
    RequireThrows<std::invalid_argument>([&] { read_rows(q, 1, end.reads(), out, Condition::Normal, {}); });
    RequireThrows<std::invalid_argument>([&] {
        read_rows(q, 0, Iq4Window::token(5).reads(), std::span(out).first(1151), Condition::Normal, {});
    });
    TEST_REQUIRE(t.sent == 18);
    t.fail_at = 21;
    RequireThrows<std::runtime_error>([&] {
        read_rows(q, 1, Iq4Window::ple_for(11, {}).reads(), out, Condition::Normal, {});
    });
    TEST_REQUIRE(t.outstanding == 0);
    // A tile of neighbouring rows: one run of sectors, cut at the slot size.
    std::vector<Iq4Window::Read> rows;
    for (int i = 0; i < 2000; ++i) {
        rows.push_back(Iq4Window::token(1999 - i).reads()[0]);
        rows.back().packed_offset = i * 1152ULL;
    }
    std::vector<std::byte> tile(2000 * 1152);
    t = {};
    TEST_REQUIRE(read_rows(q, 0, rows, tile, Condition::Normal, {}) == Drain::Complete);
    TEST_REQUIRE(t.sent == 3 && q.submitted_bytes() < tile.size() + 4 * 4096);
    for (const auto& r : rows)
        for (size_t i = 0; i < r.bytes; ++i) TEST_REQUIRE(tile[r.packed_offset + i] == pattern(0, r.file_offset + i));
}

struct Sink {
    std::vector<Pick> picks;
    std::vector<std::pair<uint64_t, std::byte>> uploads;
    size_t executions = 0;
    Drain transfer_result = Drain::Complete;
    std::stop_source* stop = nullptr;

    Drain transfer(uint64_t offset, std::span<const std::byte> data) {
        TEST_REQUIRE(offset + data.size() <= (1ULL << 30));
        TEST_REQUIRE(data.front() != data.back());
        uploads.emplace_back(offset, data.front());
        if (stop) stop->request_stop();
        return transfer_result;
    }
    Drain routed(const RoutedRegion& region) {
        TEST_REQUIRE(picks.size() == region.ids().size());
        for (size_t i = 0; i < picks.size(); ++i)
            TEST_REQUIRE(picks[i].coefficient == region.coefficients()[i]);
        for (const auto& [offset, value] : uploads) {
            const auto span = std::ranges::find(region.bindings(), offset, &Binding::device_offset);
            TEST_REQUIRE(span != region.bindings().end() && pattern(0, span->file_offset) == value);
        }
        ++executions;
        return Drain::Complete;
    }
};

void experts() {
    Trace t;
    ReadQueue<Disk> q(t);
    std::vector<std::byte> host(8 * kHostSlotBytes);
    RequireThrows<std::invalid_argument>([&] {
        RoutedStorage bad(Layout::D1io, q, std::span(host).subspan(1));
    });
    RoutedStorage bank(Layout::Cio, q, host);
    Sink sink;
    const auto run = [&](int layer, int rows, Condition pressure = Condition::Normal) {
        sink.uploads.clear();
        sink.picks.clear();
        for (int i = 0; i < rows * 8; ++i)
            sink.picks.push_back({(rows * 8 - i - 1) % 256, (i % 8 + 1) / 36.0f});
        return bank.run(layer, routed_weights(layer), sink.picks, rows == 1 ? Phase::Decode : Phase::Prefill,
                        pressure, t.stop.get_token(), sink);
    };
    sink.stop = &t.stop;
    TEST_REQUIRE(run(0, 1) == Drain::Cancelled);
    TEST_REQUIRE(sink.uploads.size() == 1 && !sink.executions && !t.outstanding);
    sink.stop = nullptr;
    t.stop = {};
    TEST_REQUIRE(run(0, 1) == Drain::Complete && sink.uploads.size() == 24);
    TEST_REQUIRE(q.submitted_bytes() > 8 * (kEarlyBytes / 256));
    TEST_REQUIRE(run(0, 1) == Drain::Complete && sink.uploads.empty() && !q.submitted_bytes());
    // Sweep every early execution slot without evicting the protected DDR hits.
    TEST_REQUIRE(run(1, 32, Condition::Pressure) == Drain::Complete && sink.uploads.size() == 768);
    TEST_REQUIRE(run(0, 1) == Drain::Complete && sink.uploads.size() == 24 && !q.submitted_bytes());
    TEST_REQUIRE(run(39, 1) == Drain::Complete && sink.uploads.empty() && !q.submitted_bytes());
    TEST_REQUIRE(sink.executions == 5);
    sink.transfer_result = Drain::Uncertain;
    TEST_REQUIRE(run(8, 1) == Drain::Uncertain && sink.executions == 5);
    RequireThrows<std::logic_error>([&] { run(0, 1); });

    // A submission the transport rejects is not an accepted read.
    Trace rejected;
    rejected.fail_at = 2;
    ReadQueue<Disk> other(rejected);
    RoutedStorage failing(Layout::Cio, other, host);
    RequireThrows<std::runtime_error>([&] {
        failing.run(0, routed_weights(0), sink.picks, Phase::Decode, Condition::Normal, {}, sink);
    });
    TEST_REQUIRE(rejected.sent == 2 && other.submitted_bytes() && !rejected.outstanding);
}
// A finished copy is not a resident expert until the graph that consumes it has drained.
void unpublished_experts() {
    struct Graph {
        Drain result = Drain::Cancelled;
        int uploads = 0;
        Drain transfer(uint64_t, std::span<const std::byte>) { ++uploads; return Drain::Complete; }
        Drain routed(const RoutedRegion&) { return result; }
    } graph;
    Trace t;
    ReadQueue<Disk> q(t);
    RoutedStorage bank(Layout::D1io, q, std::span<std::byte>{});
    std::vector<Pick> picks;
    for (int i = 0; i < 8; ++i) picks.push_back({i, 0.125f});
    const auto run = [&] {
        graph.uploads = 0;
        return bank.run(0, routed_weights(0), picks, Phase::Decode, Condition::Normal, {}, graph);
    };
    TEST_REQUIRE(run() == Drain::Cancelled && graph.uploads == 24);
    graph.result = Drain::Complete;
    TEST_REQUIRE(run() == Drain::Complete && graph.uploads == 24);
    TEST_REQUIRE(run() == Drain::Complete && !graph.uploads);
    graph.result = Drain::Uncertain;
    TEST_REQUIRE(run() == Drain::Uncertain);
    RequireThrows<std::logic_error>([&] { run(); });
}
} // namespace

int main() {
    RunTest(unpublished_experts, "publish an expert only after its consuming graph drains");
    RunTest(bounds, "preflight all ranges, 64-bit offsets, bounded concurrency and pressure");
    RunTest(faults, "submission, short completion and sink failure drain without fallback");
    RunTest(drains, "a failed completion and a stop each drain once, and a stop submits nothing more");
    RunTest(cancellation, "stop before refill and quarantine an unconfirmed late read");
    RunTest(windows, "aligned token and PLE windows, coalescing across a tile, no EOF fallback");
    RunTest(experts, "cold expert fills, cancellation, execution and DDR hits, Cio and poisoned transfer");
}
