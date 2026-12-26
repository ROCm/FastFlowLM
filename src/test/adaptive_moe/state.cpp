/// \file state.cpp
/// \brief One synthetic host arena. Check bindings against the real split slots when available.
#include "models/qwen4/adaptive/state.hpp"
#include "models/qwen4/adaptive/sequence.hpp"
#ifdef FLM_TEST_HIPEP_DESCRIPTORS
#include "models/qwen4/adaptive/hipep_ir.hpp"
#include "models/qwen4/adaptive/hipep_ple.hpp"
#include "models/qwen4/adaptive/hipep_recurrent.hpp"
#endif
#include "../phi4_core/test_support.hpp"

#include <cstring>
#include <memory>

namespace {
using namespace flm::qwen4::adaptive;
using Bytes = std::span<std::byte>;
constexpr size_t persistent = 41943040 + 62914560 + 2949120 + 294912;
constexpr size_t required = persistent + 98304 + 2097152 + 33 * (32768 + 16384);
/// Past the dense window each of the ten full layers also keeps 36 staged raw
/// keys and one 128-float pool per four positions, plus nine of slack.
constexpr size_t index_block(size_t context) { return 36 * 512 + (context / 4 + 9) * 512; }
template<size_t N = required>
struct alignas(256) Arena { std::array<std::byte, N> memory; };
constexpr TextPlans plans{1, 2, 3, 4, 33};

struct Probe {
    Bytes memory;
    size_t calls = 0, stop = 0, resets = 0;
    Drain fail = Drain::Cancelled;
    size_t past = 0, rows = 0, next_layer = 0, copies = 0;
    bool injected = false, dry = false;
    size_t plane = 2097152;
    size_t context = 0; // only past the dense window

    size_t index_offset() const { return 20 * plane + 62914560 + 2949120 + 294912; }
    size_t reset_bytes() const { return index_offset() + (context ? 10 * index_block(context) : 0); }

    Drain status() { return ++calls == stop ? fail : Drain::Complete; }

    Drain zero(Bytes area) {
        TEST_REQUIRE(!past && area.data() == memory.data() && area.size() == reset_bytes());
        if (!dry) std::memset(area.data(), 0, area.size());
        ++resets;
        return status();
    }

    Drain copy(Bytes dst, std::span<const std::byte> src) {
        TEST_REQUIRE(src.size() == dst.size() && src.data() >= memory.data() + reset_bytes());
        TEST_REQUIRE(dst.data() + dst.size() <= memory.data() + reset_bytes());
        if (!dry) std::memcpy(dst.data(), src.data(), src.size());
        ++copies;
        return status();
    }

    void check(Bytes range, size_t offset, size_t size) const {
        TEST_REQUIRE(range.size() == size && range.data() == memory.data() + offset);
        TEST_REQUIRE(offset + size <= memory.size() && offset % 256 == 0);
    }

    // Distinguish the layer, kind, and every chunk endpoint. Do not emulate a decoder.
    void mark(Bytes previous, Bytes output, size_t prefix, size_t tag) const {
        TEST_REQUIRE(output.size() == prefix + previous.size());
        if (dry) return;
        const auto stamp = [tag](size_t n) { return std::byte(n ? tag + n : 0); };
        TEST_REQUIRE(previous.front() == stamp(past) && previous.back() == stamp(past));
        std::memset(output.data(), 0xee, output.size());
        output[prefix] = output.back() = stamp(past + rows);
    }

    Drain ple(const PleState& state) {
        TEST_REQUIRE(next_layer == 1 && !injected);
        injected = true;
        check(state.history, index_offset() - 294912, 294912);
        check(state.output, reset_bytes(), rows * 32768 + 294912);
        std::array<void*, 4> conv{};
        std::array<void*, 5> join{};
        state.bind(conv, join);
        TEST_REQUIRE(conv[2] == state.history.data() && conv[3] == state.output.data());
        TEST_REQUIRE(join[1] == conv[3] && !join[0] && !conv[0]);
        mark(state.history, state.output, rows * 32768, 98);
        return status();
    }

    Drain full(int layer, const FullState& state) {
        TEST_REQUIRE(layer == static_cast<int>(next_layer++) && layer % 4 == 3);
        const auto k = static_cast<size_t>(layer / 4) * 2 * plane;
        check(state.key, k, plane);
        check(state.value, k + plane, plane);
        if (context) {
            const auto at = index_offset() + static_cast<size_t>(layer / 4) * index_block(context);
            check(state.staged, at, 36 * 512);
            check(state.pools, at + 36 * 512, index_block(context) - 36 * 512);
        } else {
            TEST_REQUIRE(state.staged.empty() && state.pools.empty());
        }
        TEST_REQUIRE((past + rows) * 1024 <= plane);
        std::array<void*, 39> attention{};
        state.bind(attention);
        TEST_REQUIRE(attention[19] == state.key.data() && attention[20] == attention[19]);
        TEST_REQUIRE(attention[23] == state.value.data() && attention[24] == attention[23]);
        TEST_REQUIRE(!attention[18] && !attention[21] && !attention[38]);
        if (!dry) {
            for (auto cache : {state.key, state.value}) {
                TEST_REQUIRE(cache[past * 1024] == std::byte{});
                if (past) TEST_REQUIRE(cache[(past - 1) * 1024] == std::byte(layer + 1));
                cache[(past + rows - 1) * 1024] = std::byte(layer + 1);
            }
        }
        return status();
    }

    Drain recurrent(int layer, const GdnState& state) {
        TEST_REQUIRE(layer == static_cast<int>(next_layer++) && layer % 4 != 3);
        TEST_REQUIRE(layer != 1 || (injected && copies == 3));
        const auto i = static_cast<size_t>(layer - layer / 4);
        check(state.history, 20 * plane + i * 98304, 98304);
        check(state.delta, 20 * plane + 2949120 + i * 2097152, 2097152);
        check(state.convolved, reset_bytes(), rows * 32768 + 98304);
        check(state.updated, reset_bytes() + state.convolved.size(), rows * 16384 + 2097152);
        std::array<void*, 6> conv{};
        std::array<void*, 33> update{};
        std::array<void*, 12> out{};
        state.bind(conv, update, out);
        TEST_REQUIRE(conv[4] == state.history.data() && conv[5] == state.convolved.data());
        TEST_REQUIRE(update[0] == conv[5] && update[31] == state.delta.data());
        TEST_REQUIRE(update[32] == state.updated.data() && out[4] == update[32]);
        TEST_REQUIRE(!conv[1] && !update[16] && !out[11]);
        mark(state.history, state.convolved, rows * 32768, i + 1);
        mark(state.delta, state.updated, rows * 16384, i + 40);
        return status();
    }

    Drain run(DecoderState& state, const TextStep& step) {
        past = step.past;
        rows = step.input().size();
        next_layer = copies = 0;
        injected = false;
        const auto result = state.layers(step, *this);
        if (result == Drain::Complete) TEST_REQUIRE(next_layer == 40 && copies == 61 && injected);
        return result;
    }
};

static_assert(DecoderState::bytes(33) == required);
static_assert(DecoderState::bytes(33, 131072) ==
              required - 41943040 + 2684354560ULL + 10 * index_block(131072));
static_assert(10 * index_block(131072) == 168002560);
// State storage only; no device allocation, activation frame or kernel scratch.
static_assert(DecoderState::bytes(2048, 65536) == 1608213504ULL);
static_assert(DecoderState::bytes(2048, 131072) == 3034276864ULL);

void capacity() {
    // Narrower scratch, six more KV rows and, past 2051, the index area.
    constexpr size_t context = 2054, width = 27;
    constexpr auto size = DecoderState::bytes(width, context);
    static_assert(size == required - 6 * 49152 + 6 * 20480 + 10 * index_block(context));
    auto arena = std::make_unique_for_overwrite<Arena<size>>();
    const auto bytes = Bytes(arena->memory).first(size);
    RequireThrows<std::invalid_argument>([&] { DecoderState bad(bytes.first(size - 1), width, context); });
    for (size_t bad : {size_t{0}, size_t{1}, std::numeric_limits<size_t>::max()})
        RequireThrows<std::invalid_argument>([&] { DecoderState::bytes(width, bad); });
    DecoderState state(bytes, width, context);
    Probe probe{bytes};
    probe.plane = context * 1024;
    probe.context = context;
    probe.dry = true; // check every binding, not the contents of the synthetic exports
    auto plan = plans;
    plan.rows = width;
    TextSequence seq(plan, context);
    const auto run = [&](const TextStep& step) { return probe.run(state, step); };
    const std::array<int, context> ids{};
    seq.consume(plan, Phase::Prefill, std::span(ids).first(2051), true, run);
    TEST_REQUIRE(seq.checkpoint() == 2051);
    seq.consume(plan, Phase::Decode, std::array{7}, true, run);
    TEST_REQUIRE(probe.past == 2051 && probe.rows == 1 && seq.restore(plan) == 2051);
    seq.consume(plan, Phase::Prefill, std::array{8, 9}, true, run);
    TEST_REQUIRE(probe.past == 2051 && probe.rows == 2 && probe.resets == 2);
    const auto calls = probe.calls;
    RequireThrows<std::invalid_argument>([&] {
        state.layers({Phase::Decode, plan.decode, ids, 2053, false, true}, probe);
    });
    TEST_REQUIRE(probe.calls == calls);
}

void stateful() {
    auto arena = std::make_unique_for_overwrite<Arena<>>();
    auto& memory = arena->memory;
    std::memset(memory.data(), 0xff, memory.size());
    DecoderState state(memory, plans.rows);
    Probe probe{memory};
    TextSequence seq(plans);
    const auto run = [&](const TextStep& step) { return probe.run(state, step); };
    seq.consume(plans, Phase::Prefill, std::array<int, 34>{}, true, run);
    TEST_REQUIRE(seq.checkpoint() == 34 && probe.resets == 1);
    seq.consume(plans, Phase::Decode, std::array{12}, true, run);
    TEST_REQUIRE(seq.restore(plans) == 34 && probe.resets == 1);
    seq.consume(plans, Phase::Prefill, std::array{13, 14}, true, run);
    TEST_REQUIRE(seq.replayed_tokens() == 34 && probe.resets == 2);
    TEST_REQUIRE(probe.calls == 6 * 102 + 2);
}

void bounds() {
    auto arena = std::make_unique_for_overwrite<Arena<>>();
    const Bytes bytes = arena->memory;
    TEST_REQUIRE(DecoderState::bytes(33) == required);
    for (size_t n : {1, 2, 26, 27, 32, 33}) {
        const auto size = DecoderState::bytes(n);
        TEST_REQUIRE(size == persistent + 2195456 + 49152 * n);
        RequireThrows([&] { DecoderState short_arena(bytes.first(size - 1), n); });
    }
    RequireThrows([&] { DecoderState bad(bytes.subspan(1), 1); });
    RequireThrows([&] { DecoderState bad(bytes, 0); });
    RequireThrows([&] { DecoderState bad(bytes, 34); });
    DecoderState state(bytes, 1);
    Probe probe{bytes};
    const std::array ids{1, 2};
    RequireThrows([&] { state.layers({Phase::Prefill, 2, ids, 0, false, true}, probe); });
    TEST_REQUIRE(!probe.calls);
}

void interrupted() {
    auto arena = std::make_unique_for_overwrite<Arena<>>();
    DecoderState state(arena->memory, plans.rows);
    Probe probe{arena->memory};
    TextSequence seq(plans);
    const auto run = [&](const TextStep& step) { return probe.run(state, step); };
    seq.consume(plans, Phase::Prefill, std::array{9}, true, run);
    TEST_REQUIRE(seq.checkpoint() == 1);
    // Layer 3 has written KV. Layer 4's QKV copy completed but not its delta.
    probe.stop = probe.calls + 14;
    TEST_REQUIRE(seq.consume(plans, Phase::Decode, std::array{11}, true, run) == Drain::Cancelled);
    TEST_REQUIRE(probe.next_layer == 5 && probe.copies == 8 && seq.restore(plans) == -1);
    TEST_REQUIRE(arena->memory[1024] == std::byte{4});
    TEST_REQUIRE(arena->memory[41943040 + 3 * 98304] == std::byte{6});
    TEST_REQUIRE(arena->memory[41943040 + 2949120 + 3 * 2097152] == std::byte{44});
    TEST_REQUIRE(seq.consume(plans, Phase::Prefill, std::array{13}, true, run) == Drain::Complete);
    TEST_REQUIRE(probe.resets == 2 && arena->memory[1024] == std::byte{});
}

void stop() {
    auto arena = std::make_unique_for_overwrite<Arena<>>();
    for (auto outcome : {Drain::Cancelled, Drain::Uncertain}) {
        for (size_t i = 1; i <= 103; ++i) {
            DecoderState state(arena->memory, 1);
            Probe probe{arena->memory, 0, i, 0, outcome};
            probe.dry = true; // exhaust all stop indices without repeatedly copying an entire arena
            TextSequence seq(plans);
            const auto rc = seq.consume(plans, Phase::Prefill, std::array{7}, true,
                [&](const TextStep& step) { return probe.run(state, step); });
            TEST_REQUIRE(rc == outcome && probe.calls == i);
            TEST_REQUIRE(seq.poisoned() == (outcome == Drain::Uncertain));
            const std::array ids{7, 8};
            if (seq.poisoned()) {
                RequireThrows([&] { state.layers({Phase::Prefill, 2, std::span{ids}.first(1), 0, false, true}, probe); });
            } else {
                TEST_REQUIRE(seq.history().empty());
                RequireThrows([&] { state.layers({Phase::Decode, 4, ids, 1, false, true}, probe); });
            }
            TEST_REQUIRE(probe.calls == i);
        }
    }
}

#ifdef FLM_TEST_HIPEP_DESCRIPTORS
void split_slots() {
    for (int n : {1, 2, 26, 27, 32, 33}) {
        const auto attention = lower_attention(n);
        for (int index : {19, 23}) {
            TEST_REQUIRE(attention[index].role == HIPEP_BACKEND_ROLE_KV_CACHE);
            TEST_REQUIRE(attention[index].nb[3] == 2097152 && attention[index + 1].view_src == index);
        }
        const auto check = [](const auto& g, int i, size_t bytes, size_t prefix) {
            TEST_REQUIRE(g[i].role == HIPEP_BACKEND_ROLE_KV_CACHE && g[i].nb[3] == bytes);
            TEST_REQUIRE(g[i + 1].exported && g[i + 1].nb[3] == prefix + bytes);
        };
        check(lower_ple_conv(n), 2, 294912, ple_plane_bytes(n));
        check(lower_gdn_conv(n), 4, 98304, gdn_conv_state_offset(n));
        check(lower_gdn_update(n), 31, 2097152, gdn_state_offset(n));
        TEST_REQUIRE(lower_ple_join(n)[1].nb[3] == ple_plane_bytes(n));
        TEST_REQUIRE(lower_gdn_update(n)[0].nb[3] == gdn_conv_state_offset(n));
        TEST_REQUIRE(lower_gdn_output(n)[4].nb[3] == gdn_state_offset(n));
    }
}
#endif
} // namespace

int main() {
    RunTest(capacity, "independent KV extent, recurrent bindings, replay reset and reserved output");
    RunTest(bounds, "exact state arena capacity, alignment and over-wide step refusal before reset");
    RunTest(stateful, "40 layers, 61 drained suffixes, donated KV, PLE first and reset on replay");
    RunTest(interrupted, "partial KV and unpaired recurrent writes must be cleared before a new prefix");
    RunTest(stop, "stop at every reset, layer and publication on cancellation or uncertainty");
#ifdef FLM_TEST_HIPEP_DESCRIPTORS
    RunTest(split_slots, "HIP EP: history, donation, export and consumer byte extents agree");
#endif
}
