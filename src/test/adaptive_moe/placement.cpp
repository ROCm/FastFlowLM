/// \file placement.cpp
/// \brief Fixed slot and read planning only, never load model data.
#include "models/qwen4/adaptive/placement.hpp"
#include "../phi4_core/test_support.hpp"

#include <map>

namespace {
using namespace flm::qwen4::adaptive;

Weights weights(int layer) {
    const uint64_t gate = 359859296 + 171966464ULL * layer;
    const auto prefix = "blk." + std::to_string(layer) + ".ffn_";
    return {{{prefix + "gate_exps.weight", 22, {2048, 512, 256}, gate, 85983232},
             {prefix + "up_exps.weight", 22, {2048, 512, 256}, gate + 85983232, 85983232},
             {prefix + "down_exps.weight", 18, {512, 2048, 256}, 8312259680 + 102760448ULL * layer,
              102760448}}};
}

auto picks(int rows, int first = 0) {
    std::vector<Pick> result;
    for (int i = 0; i < rows * 8; ++i)
        result.push_back({(first + i) % 256, (8 - i % 8) / 36.0f});
    return result;
}

void layout_boundaries() {
    RequireThrows<std::invalid_argument>([] { FixedBank bad(static_cast<Layout>(99), 0); });
    const auto input = picks(1, 42);
    constexpr int groups[][3] = {{0, 0, 0}, {7, 0, 0}, {8, 8, 8}, {35, 8, 8}, {36, 8, 39}, {39, 8, 39}};
    for (auto layout : {Layout::D1io, Layout::Cio}) {
        const RoutedLayout spec(layout);
        TEST_REQUIRE(spec.compile_budget(33) == (layout == Layout::Cio ? 531 : 498));
        const auto limit = layout == Layout::Cio ? 9216u : 10240u;
        FixedBank bank(layout, limit);
        RequireThrows<std::invalid_argument>([&] { FixedBank bad(layout, limit + 1); });
        for (int layer : {-1, 40})
            RequireThrows<std::invalid_argument>([&] {
                bank.begin(layer, weights(0), input, Phase::Decode, Condition::Normal);
            });
        for (const auto& [layer, d1io, cio] : groups) {
            const int expected = layout == Layout::Cio ? cio : d1io;
            TEST_REQUIRE(static_cast<int>(spec.group(layer)) == expected);
            const auto& d = bank.begin(layer, routed_weights(layer), input, Phase::Decode, Condition::Normal);
            if (expected == 39) {
                TEST_REQUIRE(d.copies.empty() && d.region.bindings().empty());
                for (size_t i = 0; i < input.size(); ++i) TEST_REQUIRE(d.region.ids()[i] == input[i].expert);
            } else {
                TEST_REQUIRE(d.copies.size() == 24);
                const auto& gate = d.copies.front().span;
                TEST_REQUIRE(gate.bytes == (expected == 0 ? 335872 : 401408));
                const auto base = expected == 0 ? 0 : 274726912;
                TEST_REQUIRE(gate.device_offset == base + d.region.ids().front() * gate.bytes);
            }
            bank.finish(d.ticket, Drain::Complete);
        }
    }
}

void sources() {
    FixedBank bank(Layout::D1io, 8);
    const auto& first = bank.begin(0, weights(0), picks(1), Phase::Decode, Condition::Normal);
    TEST_REQUIRE(first.copies.size() == 24);
    for (const auto& copy : first.copies)
        TEST_REQUIRE(copy.source == Source::File && copy.host_offset.has_value());
    bank.finish(first.ticket, Drain::Complete);
    const auto& hit = bank.begin(0, weights(0), picks(1), Phase::Decode, Condition::Normal);
    TEST_REQUIRE(hit.copies.empty());
    bank.finish(hit.ticket, Drain::Complete);
    // Displace the entire early class. Prefill must not displace recent DDR decode hits.
    const auto& sweep = bank.begin(1, weights(1), picks(33), Phase::Prefill, Condition::Normal);
    TEST_REQUIRE(sweep.copies.size() == 768 && sweep.region.ids().size() == 33 * 8);
    bank.finish(sweep.ticket, Drain::Complete);
    const auto& reuse = bank.begin(0, weights(0), picks(1, 4), Phase::Decode, Condition::Normal);
    TEST_REQUIRE(reuse.copies.size() == 24);
    for (size_t i = 0; i < 24; ++i) {
        const auto& copy = reuse.copies[i];
        TEST_REQUIRE(copy.source == (i < 12 ? Source::Ddr : Source::File));
        TEST_REQUIRE(copy.host_offset && *copy.host_offset + copy.span.bytes <= 8 * kHostSlotBytes);
        if (i < 12) TEST_REQUIRE(*copy.host_offset >= 4 * kHostSlotBytes);
        else TEST_REQUIRE(*copy.host_offset < 4 * kHostSlotBytes);
    }
    bank.finish(reuse.ticket, Drain::Complete);

    // An old decode hit is not a permanent quota. Age it by one traversal.
    for (int i = 0; i < 40; ++i) {
        const auto& step = bank.begin(1, weights(1), picks(1, 64), Phase::Prefill, Condition::Pressure);
        bank.finish(step.ticket, Drain::Complete);
    }
    const auto& aged = bank.begin(2, weights(2), picks(1, 128), Phase::Prefill, Condition::Normal);
    TEST_REQUIRE(aged.copies.size() == 24 && aged.copies.back().host_offset);
    bank.finish(aged.ticket, Drain::Complete);
}

void cold_ranges() {
    FixedBank bank(Layout::D1io, 0);
    auto input = picks(1);
    std::reverse(input.begin(), input.end());
    const auto& cold = bank.begin(0, weights(0), input, Phase::Decode, Condition::Normal);
    const auto io = cold.reads(4096, 4 << 20);
    TEST_REQUIRE(io.size() == 3 && io.front().offset == 359858176);
    TEST_REQUIRE(io.front().bytes == 8 * 335872 + 4096);
    TEST_REQUIRE(io.back().bytes == 8 * 401408 + 4096);
    for (size_t i = 0; i < input.size(); ++i) {
        TEST_REQUIRE(cold.region.coefficients()[i] == input[i].coefficient);
        TEST_REQUIRE(cold.region.ids()[i] == static_cast<int32_t>(i));
        TEST_REQUIRE(cold.copies[3 * i].span.file_offset == 359859296 + 335872ULL * input[i].expert);
        TEST_REQUIRE(!cold.copies[3 * i].host_offset);
    }
    for (const auto& read : cold.reads(4096, 512 << 10))
        TEST_REQUIRE(read.offset % 4096 == 0 && read.bytes % 4096 == 0 && read.bytes <= (512 << 10));
    RequireThrows([&] { cold.reads(4096, 32768); });
    RequireThrows([&] { cold.reads(0, 4 << 20); });
    RequireThrows([&] { cold.reads(4095, 4 << 20); });
    bank.finish(cold.ticket, Drain::Cancelled);
    const auto& again = bank.begin(0, weights(0), input, Phase::Decode, Condition::Normal);
    TEST_REQUIRE(again.copies.size() == 24);
    bank.finish(again.ticket, Drain::Complete);
}

void lifetime() {
    FixedBank bank(Layout::Cio, 8);
    auto input = picks(1);
    RequireThrows([&] { bank.begin(0, weights(0), input, Phase::Decode, Condition::Critical); });
    RequireThrows([&] { bank.begin(0, weights(0), picks(2), Phase::Decode, Condition::Normal); });
    input.back().expert = -1;
    RequireThrows([&] { bank.begin(0, weights(0), input, Phase::Decode, Condition::Normal); });
    const auto& tail = bank.begin(0, weights(0), picks(1), Phase::Prefill, Condition::Pressure);
    TEST_REQUIRE(tail.copies.size() == 24 && !tail.copies.front().host_offset);
    const auto ticket = tail.ticket;
    RequireThrows([&] { bank.begin(0, weights(0), picks(1), Phase::Decode, Condition::Normal); });
    RequireThrows([&] { bank.finish(ticket + 1, Drain::Complete); });
    bank.finish(ticket, Drain::Cancelled);
    const auto& retry = bank.begin(0, weights(0), picks(1), Phase::Decode, Condition::Normal);
    TEST_REQUIRE(retry.copies.size() == 24 && retry.copies.front().host_offset);
    RequireThrows([&] { bank.finish(ticket, Drain::Complete); });
    bank.finish(retry.ticket, Drain::Uncertain);
    RequireThrows([&] { bank.begin(0, weights(0), picks(1), Phase::Decode, Condition::Normal); });
}

void wrong_hit() {
    FixedBank bank(Layout::D1io, 8);
    const auto& first = bank.begin(0, weights(0), picks(1), Phase::Decode, Condition::Normal);
    bank.finish(first.ticket, Drain::Complete);
    auto wrong = weights(0);
    for (size_t i = 0; i < wrong.size(); ++i) wrong[i].offset = weights(1)[i].offset;
    RequireThrows<std::invalid_argument>([&] { bank.begin(0, wrong, picks(1), Phase::Decode, Condition::Normal); });
    const auto& hit = bank.begin(0, weights(0), picks(1), Phase::Decode, Condition::Normal);
    TEST_REQUIRE(hit.ticket == 2 && hit.copies.empty());
    bank.finish(hit.ticket, Drain::Complete);
}

// What the routed graph would read: apply every planned copy to a model of the
// retained DDR and of the device bank, then follow each emitted slot id. The
// model keeps the bytes copied by cancelled dispatches, as real memory does.
void bound_experts() {
    FixedBank bank(Layout::D1io, 8);
    std::map<uint64_t, uint64_t> device, host; // bank or DDR offset -> file bytes now there
    const auto run = [&](int layer, const std::vector<Pick>& input, Phase phase, Drain outcome) {
        const auto files = routed_weights(layer);
        const RoutedPlanes planes(Layout::D1io, layer, files);
        const auto& d = bank.begin(layer, files, input, phase, Condition::Normal);
        for (const auto& copy : d.copies) {
            auto content = copy.span.file_offset;
            if (copy.source == Source::Ddr) content = host.at(*copy.host_offset);
            else if (copy.host_offset) host[*copy.host_offset] = content;
            device[copy.span.device_offset] = content;
        }
        TEST_REQUIRE(d.region.ids().size() == input.size());
        for (size_t i = 0; i < input.size(); ++i) {
            TEST_REQUIRE(d.region.coefficients()[i] == input[i].coefficient);
            for (size_t p = 0; p < files.size(); ++p) {
                const auto bytes = files[p].bytes / kExpertsPerLayer;
                TEST_REQUIRE(device.at(planes.offsets[p] + d.region.ids()[i] * bytes) ==
                             files[p].offset + input[i].expert * bytes);
            }
        }
        bank.finish(d.ticket, outcome);
    };
    auto input = picks(1);
    run(0, input, Phase::Decode, Drain::Complete);
    std::reverse(input.begin(), input.end());
    run(0, input, Phase::Decode, Drain::Complete); // all hits, router order unlike slot order
    run(1, picks(1), Phase::Decode, Drain::Cancelled); // overwrites the whole retained bank
    run(1, picks(33), Phase::Prefill, Drain::Cancelled); // and every early execution slot
    run(0, input, Phase::Decode, Drain::Complete); // nothing overwritten may be reused
}
} // namespace

int main() {
    RunTest(bound_experts, "slot ids follow router order and reach the right bytes after hits and cancelled fills");
    RunTest(layout_boundaries, "D1io and Cio retention limits, cold plane offsets and resident IDs");
    RunTest(sources, "bound slots, retained DDR, direct file misses and protected decode reuse");
    RunTest(cold_ranges, "aligned bounded cold reads preserve ordered Top-8 math, zero retention");
    RunTest(lifetime, "single owner, pressure, cancellation, late completion and quarantine");
    RunTest(wrong_hit, "warm hits cannot mask a different layer's file ranges or advance a rejected ticket");
}
