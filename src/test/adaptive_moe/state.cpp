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
struct alignas(256) Arena { std::array<std::byte, required> memory; };
constexpr TextPlans plans{1, 2, 3, 4, 33};

struct Probe {
    Bytes memory;
    size_t calls = 0, stop = 0, resets = 0;
    Drain fail = Drain::Cancelled;
    size_t past = 0, rows = 0, next_layer = 0, copies = 0;
    bool injected = false, dry = false;

    Drain status() { return ++calls == stop ? fail : Drain::Complete; }

    Drain zero(Bytes area) {
        TEST_REQUIRE(!past && area.data() == memory.data() && area.size() == persistent);
        if (!dry) std::memset(area.data(), 0, area.size());
        ++resets;
        return status();
    }

    Drain copy(Bytes dst, std::span<const std::byte> src) {
        TEST_REQUIRE(src.size() == dst.size() && src.data() >= memory.data() + persistent);
        TEST_REQUIRE(dst.data() + dst.size() <= memory.data() + persistent);
        if (!dry) std::memcpy(dst.data(), src.data(), src.size());
        ++copies;
        return status();
    }

    void check(Bytes range, size_t offset, size_t size) const {
        TEST_REQUIRE(range.size() == size && range.data() == memory.data() + offset);
        TEST_REQUIRE(offset + size <= required && offset % 256 == 0);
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
        check(state.history, persistent - 294912, 294912);
        check(state.output, persistent, rows * 32768 + 294912);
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
        const auto k = static_cast<size_t>(layer / 4) * 4194304;
        check(state.key, k, 2097152);
        check(state.value, k + 2097152, 2097152);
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
        check(state.history, 41943040 + i * 98304, 98304);
        check(state.delta, 41943040 + 2949120 + i * 2097152, 2097152);
        check(state.convolved, persistent, rows * 32768 + 98304);
        check(state.updated, persistent + state.convolved.size(), rows * 16384 + 2097152);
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

void stateful() {
    auto arena = std::make_unique_for_overwrite<Arena>();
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
    auto arena = std::make_unique_for_overwrite<Arena>();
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
    auto arena = std::make_unique_for_overwrite<Arena>();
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
    auto arena = std::make_unique_for_overwrite<Arena>();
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
    RunTest(bounds, "exact state arena capacity, alignment and over-wide step refusal before reset");
    RunTest(stateful, "40 layers, 61 drained suffixes, donated KV, PLE first and reset on replay");
    RunTest(interrupted, "partial KV and unpaired recurrent writes must be cleared before a new prefix");
    RunTest(stop, "stop at every reset, layer and publication on cancellation or uncertainty");
#ifdef FLM_TEST_HIPEP_DESCRIPTORS
    RunTest(split_slots, "HIP EP: history, donation, export and consumer byte extents agree");
#endif
}
