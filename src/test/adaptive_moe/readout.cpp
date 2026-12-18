/// \file readout.cpp
/// \brief Exercise the actual FLM sampler with synthetic padded head results.
#include "models/qwen4/adaptive/readout.hpp"
#include "modules/sampler.hpp"
#include "../phi4_core/test_support.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <vector>

namespace {
using namespace flm::qwen4::adaptive;

void vocabulary() {
    static_assert(kTextRows == 248077 && kStoredRows == 248320);
    std::vector<float> raw(kStoredRows, -10.0f);
    raw[kTextRows - 1] = 5.0f;
    std::fill(raw.begin() + kTextRows, raw.end(), 1000.0f);
    sampler_config config;
    config.top_k = 1;
    config.has_rng_seed = true;
    config.repeat_last_n = 0;
    // Negative control: using the storage width as vocab_size selects padding.
    Sampler padded(kStoredRows, config);
    TEST_REQUIRE(padded.sample(raw.data()) == kTextRows);

    raw.back() = std::numeric_limits<float>::quiet_NaN();
    buffer<bf16> row(kTextRows);
    write_sampling_logits(raw, row);
    Sampler text(kTextRows, config);
    TEST_REQUIRE(text.sample(row) == kTextRows - 1);
    sample_logprobs_t stats;
    stats.top_n = 3;
    TEST_REQUIRE(text.sample(row, nullptr, &stats) == kTextRows - 1);
    TEST_REQUIRE(stats.top.size() == 3 && stats.top[0].token_id == kTextRows - 1);
    for (const auto& pick : stats.top) TEST_REQUIRE(pick.token_id >= 0 && pick.token_id < kTextRows);
    const double expected = 5.0 + std::log1p((kTextRows - 1) * std::exp(-15.0));
    TEST_REQUIRE(std::abs(stats.log_norm - expected) < 1e-5);

    // Preserve the normal FLM bf16 narrowing and its lowest-ID tie break.
    raw[248046] = 5.001f;
    write_sampling_logits(raw, row);
    TEST_REQUIRE(static_cast<float>(row[248046]) == 5.0f && text.sample(row) == 248046);
    TEST_REQUIRE(raw[248046] == 5.001f && raw[kTextRows] == 1000.0f);
}

void invalid() {
    std::vector<float> raw(kStoredRows, -1.0f);
    buffer<bf16> row(kTextRows), oversized(kStoredRows), missing(nullptr, kTextRows);
    std::fill_n(row.data(), row.size(), bf16{7.0f});
    RequireThrows<std::invalid_argument>([&] { write_sampling_logits(raw, oversized); });
    RequireThrows<std::invalid_argument>([&] { write_sampling_logits(raw, missing); });
    RequireThrows<std::invalid_argument>([&] { write_sampling_logits(std::span{raw}.first(kStoredRows - 1), row); });
    for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::max(),
                      -std::numeric_limits<float>::max(), std::bit_cast<float>(0x7f7f8000U),
                      std::bit_cast<float>(0xff7f8000U)}) {
        raw[kTextRows - 1] = bad;
        RequireThrows<std::domain_error>([&] { write_sampling_logits(raw, row); });
        TEST_REQUIRE(std::all_of(row.data(), row.data() + row.size(), [](bf16 x) { return float(x) == 7.0f; }));
    }
    raw[kTextRows - 1] = std::bit_cast<float>(0x7f7f7fffU);
    raw.front() = -raw[kTextRows - 1];
    write_sampling_logits(raw, row);
    TEST_REQUIRE(float(row[kTextRows - 1]) == std::bit_cast<float>(0x7f7f0000U));
    TEST_REQUIRE(float(row[0]) == -float(row[kTextRows - 1]));
}

void last_token() {
    for (int n : {1, 26, 27, 32, 33, 2048})
        TEST_REQUIRE(last_residual_offset(n) == static_cast<size_t>(n - 1) * 32768);
    for (int n : {-1, 0, 2049, std::numeric_limits<int>::max()})
        RequireThrows<std::invalid_argument>([&] { last_residual_offset(n); });
}
} // namespace

int main() {
    RunTest(vocabulary, "real FLM sampler: no padded logits in argmax or logprobs; BF16 ties preserved");
    RunTest(invalid, "invalid readback and BF16 overflow refused before publishing a partial row");
    RunTest(last_token, "head binds only the last consumed token's four residual streams");
}
