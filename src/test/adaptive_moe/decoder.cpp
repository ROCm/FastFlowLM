/// \file decoder.cpp
/// \brief Check the complete serial handoff, not the arithmetic of a fake model.
#include "models/qwen4/adaptive/decoder.hpp"
#include "models/qwen4/adaptive/sequence.hpp"
#include "models/qwen4/adaptive/hipep_ir.hpp"
#include "models/qwen4/adaptive/hipep_mixer.hpp"
#include "models/qwen4/adaptive/hipep_ple.hpp"
#include "models/qwen4/adaptive/hipep_recurrent.hpp"
#include "../phi4_core/test_support.hpp"

#include <cstring>
#include <memory>

namespace {
using namespace flm::qwen4::adaptive;
using Bytes = std::span<std::byte>;
using View = std::span<const std::byte>;
constexpr TextPlans kPlans{99, 23, 24, 25, 33};
constexpr size_t kTotal = 111919104 + 4779776;
struct alignas(256) Arena { std::array<std::byte, kTotal> data; };

struct Disk {
    std::vector<std::byte> page = std::vector<std::byte>(kReadBytes);
    size_t issued[kReadSlots]{};
    uint64_t size(size_t shard) const { return shard ? 11520258240ULL : 15092736096ULL; }
    void submit(size_t i, size_t, uint64_t, size_t n) { issued[i] = n; }
    View take(size_t i, std::stop_token) const { return {page.data(), issued[i]}; }
    bool cancel_and_drain() noexcept { return true; }
};

struct Probe {
    Bytes memory;
    std::vector<Split> splits;
    size_t resets = 0, copies = 0, routes = 0, transfers = 0, heads = 0;
    void *residual = nullptr, *mixed = nullptr, *post = nullptr, *block = nullptr, *gated = nullptr;
    void *indices = nullptr, *coefficients = nullptr, *logits = nullptr;
    int cut = -1;
    Drain stop = Drain::Cancelled;
    bool invalid = false;
    Layout layout = Layout::D1io;
    size_t uploads = 0;
    std::stop_source* stop_at_head = nullptr;
    std::stop_source* stop_at_router = nullptr;
    Drain readback = Drain::Complete;
    size_t fail_transfer = 0;
    Drain transfer_failure = Drain::Cancelled;
    Weights weights(int layer) const { return routed_weights(layer); }
    Drain zero(Bytes dst) {
        TEST_REQUIRE(dst.data() == memory.data() && dst.size() == 108101632);
        ++resets;
        return Drain::Complete;
    }
    Drain copy(Bytes dst, View src) {
        TEST_REQUIRE(dst.size() == src.size() && src.data() >= memory.data() + 108101632);
        ++copies;
        return Drain::Complete;
    }
    Drain upload(Bytes dst, View src) {
        TEST_REQUIRE(dst.size() == src.size());
        std::memcpy(dst.data(), src.data(), dst.size());
        ++uploads;
        return Drain::Complete;
    }
    Drain expert(uint64_t offset, View src) {
        TEST_REQUIRE(offset + src.size() <= 1ULL << 30);
        if (++transfers == fail_transfer) return transfer_failure;
        return Drain::Complete;
    }
    Drain read_router(View ids, View weights_in, std::span<Pick> result, std::stop_token token) {
        TEST_REQUIRE(!token.stop_requested());
        TEST_REQUIRE(ids.data() == indices && weights_in.data() == coefficients);
        TEST_REQUIRE(ids.size() == weights_in.size() && ids.size() == result.size() * 4);
        for (size_t i = 0; i < result.size(); ++i)
            result[i] = {invalid ? -1 : 255 - static_cast<int>(i % 8), (i % 8 + 1) / 36.0f};
        ++routes;
        if (stop_at_router) stop_at_router->request_stop();
        return Drain::Complete;
    }
    Drain read_logits(View src) {
        TEST_REQUIRE(src.data() == logits && src.size() == 248320 * 4);
        ++heads;
        return readback;
    }

    template<class T>
    static T at(void* ptr, size_t i) {
        T value;
        std::memcpy(&value, static_cast<std::byte*>(ptr) + i * sizeof(T), sizeof(T));
        return value;
    }

    void verify(const auto& graph, std::span<void*> data, bool packed = false) const {
        TEST_REQUIRE(graph.size() == data.size());
        for (size_t i = 0; i < data.size(); ++i) {
            const auto& t = graph[i];
            const bool external = t.exported || t.role == HIPEP_BACKEND_ROLE_INPUT ||
                t.role == HIPEP_BACKEND_ROLE_KV_CACHE || (packed && !i);
            TEST_REQUIRE((data[i] != nullptr) == external);
            if (!external) continue;
            const auto* ptr = static_cast<std::byte*>(data[i]);
            TEST_REQUIRE(ptr >= memory.data() && ptr < memory.data() + memory.size());
            TEST_REQUIRE(t.nb[3] * t.ne[3] <= static_cast<size_t>(memory.data() + memory.size() - ptr));
            if (std::string_view(t.op) == "SET_ROWS") TEST_REQUIRE(data[i] == data[t.view_src]);
        }
    }

    Drain run(Split kind, int layer, const TextStep& step, std::span<void*> a) {
        using enum Split;
        const auto n = step.input().size();
        const auto bytes = n * 32768;
        splits.push_back(kind);
        switch (kind) {
        case Token:
        case Ple:
            verify(kind == Token ? lower_iq4_tile(2048, 33, 4 * n) : lower_iq4_tile(128, 16 * 33, 16 * n), a, true);
            for (size_t i = 0; i < n * (kind == Token ? 4 : 16); ++i)
                TEST_REQUIRE(at<int32_t>(a[1], i) == static_cast<int32_t>(kind == Token ? i / 4 : i));
            if (kind == Token) residual = a[2];
            else TEST_REQUIRE(a[2] == mixed);
            break;
        case PleGate:
            verify(lower_ple_gate(n), a);
            TEST_REQUIRE(layer == 1 && a[6] == residual);
            gated = a[10];
            break;
        case PleConv:
            verify(lower_ple_conv(n), a);
            TEST_REQUIRE(a[0] == static_cast<std::byte*>(gated) + bytes);
            break;
        case PleJoin:
            verify(lower_ple_join(n), a);
            TEST_REQUIRE(a[0] == gated && a[3] == residual && a[4] != residual);
            residual = a[4];
            break;
        case AttentionMix:
        case FfnMix:
            verify(lower_hc_mix(n), a);
            TEST_REQUIRE(a[0] == residual && a[14] != residual && a[17] != a[14]);
            TEST_REQUIRE(at<float>(a[16], n * 4 - 1) == 1.0f);
            mixed = a[14];
            post = a[17];
            break;
        case Attention: {
            verify(lower_attention(n), a);
            TEST_REQUIRE(layer % 4 == 3 && a[1] == mixed && a[19] != a[23]);
            for (size_t i = 0; i < n; ++i) {
                const auto position = static_cast<int32_t>(step.past + i);
                TEST_REQUIRE(at<int32_t>(a[8], i) == position && at<int64_t>(a[18], i) == position);
                TEST_REQUIRE(at<uint16_t>(a[30], 2048 * i + position) == 0);
                TEST_REQUIRE(at<uint16_t>(a[30], 2048 * i + position + 1) == 0xfc00);
            }
            block = a[38];
            break;
        }
        case GdnConv:
            verify(lower_gdn_conv(n), a);
            TEST_REQUIRE(layer % 4 != 3 && a[1] == mixed);
            break;
        case GdnUpdate:
            verify(lower_gdn_update(n), a);
            TEST_REQUIRE(a[16] == mixed && a[31] != a[32]);
            TEST_REQUIRE(at<float>(a[21], n * 32 - 1) == 1.0f);
            break;
        case GdnOutput:
            verify(lower_gdn_output(n), a);
            TEST_REQUIRE(a[1] == mixed);
            block = a[11];
            break;
        case Router:
            verify(lower_router(n), a);
            TEST_REQUIRE(a[1] == mixed && a[4] != a[9]);
            indices = a[4];
            coefficients = a[9];
            break;
        case Routed: {
            std::vector<Route> picks;
            for (size_t i = 0; i < n * 8; ++i)
                picks.push_back({int(i % 8), int(i % 8), 0.125f});
            verify(lower_routed(RoutedRegion(layout, layer, weights(layer), picks)), a);
            TEST_REQUIRE(a[1] == mixed && a[2] == indices && a[9] == coefficients);
            const bool resident = layout == Layout::Cio && layer >= 36;
            for (size_t i = 0; i < n * 8; ++i) {
                const int j = static_cast<int>(i % 8);
                const int slot = resident ? 255 - j : (layer < 8 ? layer : layer - 8) * 8 + j;
                TEST_REQUIRE(at<int32_t>(a[2], i) == slot);
            }
            block = a[25];
            break;
        }
        case Shared:
            verify(lower_shared_join(n), a);
            TEST_REQUIRE(a[1] == mixed && a[14] == block && a[15] != block);
            block = a[15];
            break;
        case Combine:
            verify(lower_hc_combine(n), a);
            TEST_REQUIRE(a[0] == block && a[1] == residual && a[2] == post && a[3] != residual);
            residual = a[3];
            break;
        case Head:
            verify(lower_output_head(), a);
            TEST_REQUIRE(a[0] == static_cast<std::byte*>(residual) + (n - 1) * 32768 && step.logits);
            logits = a[16];
            if (stop_at_head) stop_at_head->request_stop();
            break;
        }
        return static_cast<int>(splits.size()) == cut ? stop : Drain::Complete;
    }
};

void frames() {
    TEST_REQUIRE(ActivationFrame::bytes(1) == 1074176 && ActivationFrame::bytes(26) == 3765504);
    TEST_REQUIRE(ActivationFrame::bytes(27) == 3910400 && ActivationFrame::bytes(32) == 4633600);
    TEST_REQUIRE((SerialDecoder<Disk, Probe>::bytes(33) == kTotal));
    RequireThrows<std::invalid_argument>([] { ActivationFrame::bytes(0); });
    RequireThrows<std::invalid_argument>([] { ActivationFrame::bytes(TextPlans::max_rows + 1); });
    auto arena = std::make_unique_for_overwrite<Arena>();
    const Bytes memory = arena->data;
    RequireThrows<std::invalid_argument>([&] { ActivationFrame f(memory.subspan(1), 1); });
    RequireThrows<std::invalid_argument>([&] { ActivationFrame f(memory.first(1074175), 1); });
    Probe ops{memory, {}};
    ReadQueue<Disk> reader;
    const auto create = [&](TextPlans config, Bytes arena_bytes) {
        SerialDecoder d(config, Layout::Cio, reader, ops, arena_bytes, Bytes{});
    };
    RequireThrows<std::invalid_argument>([&] { create(kPlans, memory.first(kTotal - 1)); });
    RequireThrows<std::invalid_argument>([&] { create({0, 23, 24, 25, 33}, memory); });
    RequireThrows<std::invalid_argument>([&] { create({1, 23, 0, 25, 33}, memory); });
}

void ordering() {
    auto arena = std::make_unique_for_overwrite<Arena>();
    Probe ops{arena->data, {}};
    ops.layout = Layout::Cio;
    ReadQueue<Disk> reader;
    SerialDecoder decoder(kPlans, Layout::Cio, reader, ops, ops.memory, Bytes{});
    TextSequence sequence(kPlans);
    const auto step = [&](const TextStep& s) {
        ops.splits.clear();
        const auto transfers = ops.transfers;
        const auto uploads = ops.uploads;
        const auto rc = decoder.run(s, Condition::Normal, {});
        // Four step inputs, the packed rows and row IDs of both embeddings,
        // then one remapped Top-8 per layer.
        TEST_REQUIRE(ops.uploads - uploads == 4 + 4 + 40);
        using enum Split;
        std::vector<Split> want{Token};
        for (int i = 0; i < 40; ++i) {
            if (i == 1) {
                want.insert(want.end(), {Ple, PleGate, PleConv, PleJoin});
            }
            want.push_back(AttentionMix);
            if (i % 4 == 3) want.push_back(Attention);
            else want.insert(want.end(), {GdnConv, GdnUpdate, GdnOutput});
            want.insert(want.end(), {Combine, FfnMix, Router, Routed, Shared, Combine});
        }
        if (s.logits) want.push_back(Head);
        TEST_REQUIRE(ops.splits == want);
        TEST_REQUIRE(ops.transfers - transfers == (transfers ? 0 : 36 * 24));
        return rc;
    };
    std::array<int32_t, 34> input{};
    input[0] = 42;
    input[16] = 248044;
    input[32] = 248046;
    TEST_REQUIRE(sequence.consume(kPlans, Phase::Prefill, input, true, step) == Drain::Complete);
    TEST_REQUIRE(sequence.consume(kPlans, Phase::Decode, std::array{13}, true, step) == Drain::Complete);
    TEST_REQUIRE(ops.resets == 1 && ops.heads == 2 && ops.routes == 120 && ops.copies == 183);
    TEST_REQUIRE(sequence.checkpoint() == 35);
    TEST_REQUIRE(sequence.consume(kPlans, Phase::Decode, std::array{44}, true, step) == Drain::Complete);
    TEST_REQUIRE(sequence.restore(kPlans) == 35);
    TEST_REQUIRE(sequence.consume(kPlans, Phase::Prefill, std::array{45}, true, step) == Drain::Complete);
    TEST_REQUIRE(sequence.replayed_tokens() == 35 && ops.resets == 2 && ops.heads == 4 && ops.routes == 320);
}

void validation() {
    auto arena = std::make_unique_for_overwrite<Arena>();
    Probe ops{arena->data, {}};
    ReadQueue<Disk> reader;
    SerialDecoder decoder(kPlans, Layout::D1io, reader, ops, ops.memory, Bytes{});
    std::array<int32_t, 34> tokens{};
    const auto one = std::span(tokens).first(1);
    const auto reject = [&](const TextStep& s, Condition condition = Condition::Normal) {
        RequireThrows<std::invalid_argument>([&] { decoder.run(s, condition, {}); });
    };
    reject({Phase::Decode, 25, one, 0, false, true});
    reject({Phase::Prefill, 23, one, 0, false, true});
    reject({Phase::Prefill, 24, one, 0, true, true});
    reject({Phase::Prefill, 23, tokens, 0, false, true});
    reject({Phase::Prefill, 23, tokens, 1, false, true});
    reject({Phase::Prefill, 24, one, 2, false, true});
    const TextStep first{Phase::Prefill, 24, one, 0, false, true};
    reject(first, Condition::Critical);
    tokens[0] = kTextRows;
    reject(first);
    TEST_REQUIRE(!ops.uploads && !ops.resets && ops.splits.empty());
    tokens[0] = 0;
    std::stop_source stop;
    ops.stop_at_head = &stop;
    TEST_REQUIRE(decoder.run(first, Condition::Pressure, stop.get_token()) == Drain::Cancelled);
    TEST_REQUIRE(!ops.heads && ops.routes == 40 && ops.transfers == 40 * 24);
    reject({Phase::Decode, 25, std::span(tokens).first(2), 1, false, true});
    ops.splits.clear();
    ops.stop_at_head = nullptr;
    TEST_REQUIRE(decoder.run(first, Condition::Normal, {}) == Drain::Complete);
    TEST_REQUIRE(ops.heads == 1 && ops.resets == 2 && ops.transfers == 40 * 24);
}

void interruption() {
    auto arena = std::make_unique_for_overwrite<Arena>();
    Probe ops{arena->data, {}};
    ReadQueue<Disk> reader;
    SerialDecoder decoder(kPlans, Layout::D1io, reader, ops, ops.memory, Bytes{});
    const std::array<int32_t, 1> token{42};
    const TextStep first{Phase::Prefill, 24, token, 0, false, true};
    const auto run = [&] { ops.splits.clear(); return decoder.run(first, Condition::Normal, {}); };
    std::stop_source stop;
    stop.request_stop();
    TEST_REQUIRE(decoder.run(first, Condition::Normal, stop.get_token()) == Drain::Cancelled);
    TEST_REQUIRE(!ops.resets && ops.splits.empty());
    stop = {};
    ops.stop_at_router = &stop;
    TEST_REQUIRE(decoder.run(first, Condition::Normal, stop.get_token()) == Drain::Cancelled);
    TEST_REQUIRE(ops.routes == 1 && !ops.transfers);
    ops.stop_at_router = nullptr;
    for (int cut : {1, 4, 8, 9, 11, 13, 117, 384, 386}) {
        ops.cut = cut;
        TEST_REQUIRE(run() == Drain::Cancelled && static_cast<int>(ops.splits.size()) == cut && !ops.heads);
    }
    ops.cut = 8;
    ops.stop = Drain::Uncertain;
    TEST_REQUIRE(run() == Drain::Uncertain);
    RequireThrows<std::logic_error>(run);
    // The head readback can be uncertain after every layer drained. Only the decoder's
    // own claim then stands between a new step and memory the device may still use.
    Probe late{arena->data, {}};
    late.readback = Drain::Uncertain;
    SerialDecoder held(kPlans, Layout::D1io, reader, late, late.memory, Bytes{});
    TEST_REQUIRE(held.run(first, Condition::Normal, {}) == Drain::Uncertain);
    const auto uploads_before = late.uploads;
    late.splits.clear();
    RequireThrows<std::logic_error>([&] { held.run(first, Condition::Normal, {}); });
    TEST_REQUIRE(late.uploads == uploads_before && late.heads == 1);
    Probe bad{arena->data, {}};
    bad.invalid = true;
    SerialDecoder invalid(kPlans, Layout::D1io, reader, bad, bad.memory, Bytes{});
    RequireThrows<std::invalid_argument>([&] { invalid.run(first, Condition::Normal, {}); });
    RequireThrows<std::logic_error>([&] { invalid.run(first, Condition::Normal, {}); });
    TEST_REQUIRE(!bad.transfers && !bad.heads);
    // A cancelled or uncertain upload stops the step at once.
    for (const auto failure : {Drain::Cancelled, Drain::Uncertain}) {
        Probe partial{arena->data, {}};
        partial.fail_transfer = 3;
        partial.transfer_failure = failure;
        ReadQueue<Disk> fresh;
        SerialDecoder failing(kPlans, Layout::D1io, fresh, partial, partial.memory, Bytes{});
        TEST_REQUIRE(failing.run(first, Condition::Normal, {}) == failure);
        TEST_REQUIRE(partial.transfers == 3 && !partial.heads);
    }
}
} // namespace

int main() {
    RunTest(frames, "aligned activation ledger and bounded 1..33-row frames");
    RunTest(ordering, "serial 40-layer ABI handoff: 33-row prompt, tail, decode, Cio and last-row logits");
    RunTest(validation, "reject before mutation; D1io pressure stop at head forces fresh state on retry");
    RunTest(interruption, "cancel across stage boundaries, quarantine uncertainty, reject a bad router");
}
