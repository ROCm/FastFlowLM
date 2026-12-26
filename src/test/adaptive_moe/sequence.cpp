/// \file sequence.cpp
/// \brief Check the exact inputs to the single-sequence executor, without an engine.
#include "models/qwen4/adaptive/sequence.hpp"
#include "models/qwen4/adaptive/iq4_rows.hpp"
#include "prompt_reuse.hpp"
#include "../phi4_core/test_support.hpp"

#include <array>
#include <cmath>
#include <numeric>

namespace {
using namespace flm::qwen4::adaptive;
constexpr TextPlans plans{71, 101, 102, 103, 32};
constexpr auto prefill = Phase::Prefill, decode = Phase::Decode;
constexpr auto done = [](const TextStep&) { return Drain::Complete; };

void replay() {
    TextSequence seq(plans);
    std::vector<int> ids(69);
    std::iota(ids.begin(), ids.end(), 30);
    ids[31] = 248044; // history cut at a chunk boundary
    ids[64] = 248046; // not a cut
    const auto tokens = std::span{ids};
    size_t calls = 0;
    const auto check = [&](const TextStep& step) {
        // The checkpoint contains two prefill calls and a consumed decode ID,
        // not the additional output sampled from that decode or the old branch.
        constexpr size_t starts[]{0, 32, 33, 34, 66};
        constexpr size_t ends[]{32, 33, 34, 66, 67};
        constexpr uint64_t handles[]{101, 102, 103, 101, 102};
        const size_t i = calls % 5;
        TEST_REQUIRE(step.past == starts[i] && step.tokens.size() == ends[i]);
        TEST_REQUIRE(step.plan == handles[i] && step.phase == (i == 2 ? decode : prefill));
        TEST_REQUIRE(std::ranges::equal(step.tokens, tokens.first(ends[i])));
        TEST_REQUIRE(step.replay == (calls >= 5));
        TEST_REQUIRE(step.logits == (calls == 1 || calls == 2 || calls == 4));
        std::vector<int32_t> positions(step.input().size());
        std::vector<int64_t> slots(positions.size());
        std::vector<uint16_t> mask(positions.size() * attention_capacity);
        prepare_attention(step.past, attention_capacity, positions, slots, mask);
        TEST_REQUIRE(slots.front() == static_cast<int64_t>(starts[i]));
        for (size_t j = 0; j < positions.size(); ++j) {
            const auto pos = starts[i] + j;
            TEST_REQUIRE(positions[j] == static_cast<int32_t>(pos));
            const auto actual = Iq4Window::ple_for(step.input()[j], step.tokens.first(pos));
            const auto expected = Iq4Window::ple_for(ids[pos], tokens.first(pos));
            for (size_t h = 0; h < 16; ++h)
                TEST_REQUIRE(actual.reads()[actual.indices()[h]].file_offset ==
                             expected.reads()[expected.indices()[h]].file_offset);
        }
        ++calls;
        return Drain::Complete;
    };
    TEST_REQUIRE(seq.restore(plans) == -1);
    TEST_REQUIRE(seq.consume(plans, prefill, tokens.first(33), true, check) == Drain::Complete);
    TEST_REQUIRE(seq.checkpoint() == 33 && seq.history().size() == 33);
    TEST_REQUIRE(seq.consume(plans, decode, tokens.subspan(33, 1), true, check) == Drain::Complete);
    TEST_REQUIRE(!seq.should_restore(ids)); // both match, keep the longer live history
    const std::vector<int> held(seq.history().begin(), seq.history().end());
    const auto skip = plan_prompt_reuse(held, ids).skip;
    TEST_REQUIRE(skip == 34);
    seq.consume(plans, prefill, tokens.subspan(skip, 32), false, check);
    RequireThrows([&] { seq.checkpoint(); }); // between frontend chunks
    seq.consume(plans, prefill, tokens.subspan(66, 1), true, check);
    TEST_REQUIRE(seq.checkpoint() == 67 && calls == 5 && !seq.replayed_tokens());
    TEST_REQUIRE(!seq.should_restore(tokens.first(67))); // identical: must obtain logits
    seq.consume(plans, decode, std::array{900}, true, done);
    TEST_REQUIRE(!seq.should_restore(tokens.first(35))); // previous checkpoint was replaced
    TEST_REQUIRE(seq.should_restore(ids));
    TEST_REQUIRE(seq.restore(plans) == 67 && !seq.replayed_tokens());
    RequireThrows([&] { seq.checkpoint(); });
    const std::vector<int> saved(seq.history().begin(), seq.history().end());
    const auto skipped = plan_prompt_reuse(saved, ids).skip;
    const auto before = seq.replayed_tokens(); // AutoModel takes this AFTER restore()
    TEST_REQUIRE(skipped == 67 && !before);
    seq.consume(plans, prefill, tokens.subspan(skipped), true, [&](const TextStep& step) {
        if (step.replay) return check(step);
        TEST_REQUIRE(calls == 10 && step.past == 67 && step.logits && step.plan == 101);
        TEST_REQUIRE(std::ranges::equal(step.tokens, ids));
        ++calls;
        return Drain::Complete;
    });
    TEST_REQUIRE(calls == 11 && seq.replayed_tokens() - before == skipped);
    TEST_REQUIRE(std::ranges::equal(seq.history(), ids));
    seq.clear();
    TEST_REQUIRE(seq.history().empty() && seq.restore(plans) == -1 && seq.replayed_tokens() == 67);
}

void bounds() {
    auto single = plans;
    single.rows = 1;
    TextSequence seq(single);
    const std::vector<int> full(2048, kTextRows - 1);
    const auto input = std::span{full};
    size_t calls = 0;
    const auto count = [&](const TextStep& step) {
        TEST_REQUIRE(step.past == calls % 2047 && step.input().size() == 1);
        TEST_REQUIRE(step.logits == (calls == 2045 || calls == 2046 || calls == 4093));
        ++calls;
        return Drain::Complete;
    };
    RequireThrows([&] { seq.consume(single, prefill, input, true, count); });
    RequireThrows([&] { seq.consume(single, decode, input.first(1), true, count); });
    seq.consume(single, prefill, input.first(2046), true, count);
    TEST_REQUIRE(seq.checkpoint() == 2046);
    seq.consume(single, decode, input.first(1), true, count);
    RequireThrows([&] { seq.consume(single, decode, input.first(1), true, count); });
    RequireThrows([&] { seq.consume(single, prefill, input.first(1), false, done); });
    TEST_REQUIRE(seq.restore(single) == 2046);
    seq.consume(single, prefill, input.last(1), true, count);
    TEST_REQUIRE(seq.replayed_tokens() == 2046 && calls == 4094);
}

void long_journal() {
    // Journal-only capacity: no claim about the loaded model's KV, PLE or EP.
    for (size_t end : {2052u, 65535u, 65536u, 65537u, 131072u}) {
        TextSequence seq(plans, end + 1);
        const std::vector<int> prefix(end - 1, 1);
        size_t next = 0;
        auto check = [&](const TextStep& step) {
            TEST_REQUIRE(step.past == next && step.input().size() <= plans.rows && !step.input().empty());
            next = step.tokens.size();
            if (step.replay) TEST_REQUIRE(!step.logits && step.input().back() == 1);
            return Drain::Complete;
        };
        seq.consume(plans, prefill, prefix, true, check);
        TEST_REQUIRE(seq.checkpoint() == static_cast<int>(end - 1));
        seq.consume(plans, decode, std::array{2}, true, check);
        TEST_REQUIRE(next == end && seq.history().back() == 2);
        RequireThrows<std::invalid_argument>([&] { seq.consume(plans, decode, std::array{3}, true, check); });
        TEST_REQUIRE(seq.restore(plans) == static_cast<int>(end - 1));
        next = 0;
        seq.consume(plans, prefill, std::array{3}, true, check);
        TEST_REQUIRE(next == end && seq.history().back() == 3 && seq.replayed_tokens() == end - 1);
    }
    for (size_t bad : {size_t{0}, size_t{1}, size_t{1} + std::numeric_limits<int>::max()})
        RequireThrows<std::invalid_argument>([&] { TextSequence invalid(plans, bad); });
}

// The discarded PLE cut must not survive replay. Look back across two
// one-row decode calls, then across the boundary of a two-row prefill.
constexpr bool ple_branch() {
    TextSequence seq(plans, 2054);
    std::array<int, 2051> prefix{};
    prefix.back() = 17;
    seq.consume(plans, prefill, prefix, true, done);
    seq.checkpoint();
    int checked = 0;
    const auto check = [&](const TextStep& step) {
        if (step.tokens.size() == 2053) {
            const auto prior = step.tokens.first(2052);
            const auto window = Iq4Window::ple_for(step.tokens.back(), prior);
            const bool cut = checked++ == 0;
            TEST_REQUIRE(prior.back() == (cut ? 248044 : 248046));
            for (size_t i = 0; i < 16; ++i) TEST_REQUIRE(window.indices()[i] == static_cast<int32_t>(i));
            // Independent PLE vectors in routed_ir.cpp: heads 0 and 8
            // depend on one and two previous IDs respectively.
            TEST_REQUIRE(window.reads()[0].file_offset == 192 + 72ULL * (cut ? 5998820 : 420369));
            TEST_REQUIRE(window.reads()[8].file_offset == 192 + 72ULL * (cut ? 89619142 : 80622985));
        }
        return Drain::Complete;
    };
    seq.consume(plans, decode, std::array{248044}, true, check);
    seq.consume(plans, decode, std::array{42}, true, check);
    if (seq.restore(plans) != 2051) return false;
    seq.consume(plans, prefill, std::array{248046, 42}, true, check);
    return checked == 2 && seq.replayed_tokens() == 2051 && seq.history()[2051] == 248046;
}
static_assert(ple_branch());

// Synthetic projected index keys: e65 everywhere except e64 in pool 17
// and e1 in pool 512. Four query heads: e65, -e65, e64 and -e1. Complete
// means have unit norm or are zero, so the nonzero RMS and sqrt(128)
// factors are common. Only pair (1,33) rotates. This is not an EP kernel.
constexpr void pooled_branch(size_t split, float relative_cos) {
    std::array<int, 2052> ids{};
    std::fill_n(ids.begin() + 68, 4, 1);
    std::fill_n(ids.begin() + 2048, 4, 2);
    TextSequence seq(plans, ids.size() + 2);
    std::array<float, 513> scores{};
    std::array<float, 3> sum{};
    size_t position = 0;
    const auto run = [&](const TextStep& step) {
        if (!step.past) {
            position = 0;
            sum = {};
            scores.fill(-1);
        }
        TEST_REQUIRE(step.past == position);
        for (int id : step.input()) {
            sum[id == 3 ? 2 : id] += id == 3 ? -3.f : 1.f;
            if (++position % 4) continue;
            const float a = sum[0] / 4, b = sum[1] / 4, c = sum[2] / 4;
            const auto relu = [](float x) { return std::max(x, 0.f); };
            scores[position / 4 - 1] = relu(a) + relu(-a) + relu(.1f * b) + relu(-2.f * c * relative_cos);
            sum = {};
        }
        return Drain::Complete;
    };
    const auto tokens = std::span(ids);
    seq.consume(plans, prefill, tokens.first(split), true, run);
    TEST_REQUIRE(seq.checkpoint() == static_cast<int>(split) && scores[512] == -1);
    seq.consume(plans, split == 2051 ? decode : prefill, tokens.subspan(split), true, run);
    std::array<uint16_t, 2052> mask{};
    const auto select = [&] {
        std::array<int32_t, 1> pos{};
        std::array<int64_t, 1> slot{};
        const std::array<std::span<const float>, 1> query{scores};
        prepare_attention(position - 1, mask.size(), pos, slot, mask, query);
        TEST_REQUIRE(pos[0] == 2051 && slot[0] == 2051);
    };
    select();
    TEST_REQUIRE(position == 2052 && mask[68] && !mask[2051]);
    // A second layer weights the fourth head by 0.1 instead of 2.
    scores[512] *= .05f;
    select();
    TEST_REQUIRE(!mask[68] && mask[2051]);

    // Leave a partial pool on the discarded branch. Starting replay must
    // clear this raw key as well as the previously completed pools.
    seq.consume(plans, decode, std::array{0}, true, run);
    TEST_REQUIRE(position == 2053 && sum[0] == 1.f);
    ids.back() = 3; // changed closing key cancels the first three before normalization
    TEST_REQUIRE(seq.should_restore(ids) && seq.restore(plans) == static_cast<int>(split));
    seq.consume(plans, prefill, tokens.subspan(split), true, run);
    select();
    TEST_REQUIRE(seq.replayed_tokens() == split && position == 2052 && scores[0] == 1 && scores[512] == 0);
    TEST_REQUIRE(!mask[68] && mask[2051]);
}

void pool_splits() {
    const float angle = (2051 - 2048) * std::pow(1e7f, -2.f / 64);
    for (size_t split : {2048u, 2049u, 2051u}) pooled_branch(split, std::cos(angle));
}

void interrupted_prefill() {
    TextSequence seq(plans);
    // A non-final call needs at least one more prompt row AND the first sample.
    const std::vector<int> long_prompt(2047, 1);
    size_t calls = 0;
    const auto count = [&](const TextStep&) { ++calls; return Drain::Complete; };
    RequireThrows([&] { seq.consume(plans, prefill, long_prompt, false, count); });
    TEST_REQUIRE(!calls);
    seq.consume(plans, prefill, std::array{3}, true, done);
    TEST_REQUIRE(seq.checkpoint() == 1);
    seq.consume(plans, prefill, std::array{4}, false, done);
    RequireThrows([&] { seq.checkpoint(); });
    RequireThrows([&] { seq.should_restore(long_prompt); });
    RequireThrows([&] { seq.consume(plans, decode, std::array{5}, true, count); });
    TEST_REQUIRE(!calls);
    seq.clear(); // cancelled between AutoModel calls, all previous steps drained
    TEST_REQUIRE(seq.restore(plans) == -1 && seq.history().empty());
}

void invalid() {
    TextSequence seq(plans);
    seq.consume(plans, prefill, std::array{99}, true, done);
    TEST_REQUIRE(seq.checkpoint() == 1);
    for (auto bad : {TextPlans{0, 1, 2, 3, 1}, TextPlans{1, 1, 2, 0, 1},
                     TextPlans{1, 3, 3, 4, 1}, TextPlans{1, 2, 3, 2, 1}, TextPlans{1, 2, 3, 3, 1},
                     TextPlans{1, 1, 2, 3, 0}, TextPlans{1, 1, 2, 3, 34}})
        RequireThrows([&] { TextSequence unused(bad); });
    size_t calls = 0;
    const auto count = [&](const TextStep&) { ++calls; return Drain::Complete; };
    for (auto bad : {TextPlans{72, 101, 102, 103, 32}, TextPlans{71, 101, 105, 103, 32},
                     TextPlans{71, 101, 102, 103, 27}}) {
        RequireThrows([&] { seq.restore(bad); });
        RequireThrows([&] { seq.consume(bad, prefill, std::array{0}, true, count); });
    }
    TEST_REQUIRE(seq.restore(plans) == 1);
    RequireThrows([&] { seq.consume(plans, prefill, {}, true, count); });
    RequireThrows([&] { seq.consume(plans, decode, std::array{1, 2}, true, count); });
    RequireThrows([&] { seq.consume(plans, static_cast<Phase>(91), std::array{2}, true, count); });
    for (int bad : {-1, kTextRows, kStoredRows}) {
        std::array<int, 33> ids{};
        ids.back() = bad;
        RequireThrows([&] { seq.consume(plans, prefill, ids, true, count); });
    }
    TEST_REQUIRE(!calls && !seq.replayed_tokens() && seq.history().size() == 1);
    seq.consume(plans, prefill, std::array{0}, true, count);
    TEST_REQUIRE(calls == 2 && seq.replayed_tokens() == 1);
}

void cancelled() {
    for (int stop = 0; stop < 4; ++stop) {
        TextSequence seq(plans);
        const std::array<int, 33> input{};
        seq.consume(plans, prefill, input, true, done);
        TEST_REQUIRE(seq.checkpoint() == 33 && seq.restore(plans) == 33);
        int calls = 0;
        const auto result = seq.consume(plans, prefill, input, true, [&](const TextStep&) {
            RequireThrows([&] { seq.clear(); });
            RequireThrows([&] { seq.consume(plans, decode, std::array{1}, true, done); });
            return calls++ == stop ? Drain::Cancelled : Drain::Complete;
        });
        TEST_REQUIRE(result == Drain::Cancelled && calls == stop + 1 && !seq.poisoned());
        TEST_REQUIRE(seq.replayed_tokens() == (stop == 0 ? 0u : stop == 1 ? 32u : 33u));
        TEST_REQUIRE(seq.history().empty() && seq.restore(plans) == -1);
        RequireThrows([&] { seq.checkpoint(); });
        seq.consume(plans, prefill, std::array{42}, true, [](const TextStep& step) {
            TEST_REQUIRE(!step.past && !step.replay && step.input()[0] == 42);
            return Drain::Complete;
        });
    }
}

void quarantine() {
    for (bool fail : {false, true}) {
        TextSequence seq(plans);
        seq.consume(plans, prefill, std::array{1, 2}, true, done);
        TEST_REQUIRE(seq.checkpoint() == 2 && seq.restore(plans) == 2);
        const auto run = [&] {
            return seq.consume(plans, prefill, std::array{3}, true, [&](const TextStep&) {
                if (fail) throw std::runtime_error("lost completion");
                return Drain::Uncertain;
            });
        };
        if (fail) RequireContains(RequireThrows(run), "lost completion");
        else TEST_REQUIRE(run() == Drain::Uncertain);
        TEST_REQUIRE(seq.poisoned() && !seq.replayed_tokens());
        RequireThrows([&] { seq.clear(); });
        RequireThrows([&] { seq.checkpoint(); });
        RequireThrows([&] { seq.restore(plans); });
        RequireThrows([&] { seq.consume(plans, prefill, std::array{3}, true, done); });
    }
}
} // namespace

int main() {
    RunTest(replay, "live prefix first, single consumed checkpoint, exact phases, positions and replay debit");
    RunTest(bounds, "maximum one-row journal, 2047 + first sample and no extra decode");
    RunTest(long_journal, "wide journal positions, output reserve and exact replay across 65536");
    RunTest(pool_splits, "first selective pool across tiles, layer-specific scores and changed branch after replay");
    RunTest(interrupted_prefill, "reserve a final prompt row and isolate interruptions between prefill calls");
    RunTest(invalid, "refuse stale generations, changed plans, invalid IDs and shapes before replay");
    RunTest(cancelled, "cancel each replay and fresh chunk, discard partial history, restart from zero");
    RunTest(quarantine, "uncertain drain or exception poisons sequence until teardown");
}
