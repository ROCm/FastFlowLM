/// \file attention.cpp
/// \brief CPU checks for single-sequence causal attention, with optional HIP EP metadata.
#include "models/qwen4/adaptive/attention.hpp"
#ifdef FLM_TEST_HIPEP_DESCRIPTORS
#include "models/qwen4/adaptive/hipep_ir.hpp"
#endif
#include "../phi4_core/test_support.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <vector>

namespace {
using namespace flm::qwen4::adaptive;

// The first row still sees a tail. The next two queries drop different
// pools. A future high score must not compete with either query.
constexpr bool selection() {
    constexpr size_t capacity = 2056;
    std::array<int32_t, 3> positions{};
    std::array<int64_t, 3> slots{};
    std::array<uint16_t, 3 * capacity> mask{};
    std::array<float, 514> scores{};
    scores.fill(2.f);
    scores.back() = 10.f;
    auto interior = scores;
    interior[17] = 0.f;
    std::array<std::span<const float>, 3> queries{{{}, interior, scores}};
    prepare_attention(2050, capacity, positions, slots, mask, queries);
    for (int i = 0; i < 3; ++i) {
        if (positions[i] != 2050 + i || slots[i] != positions[i]) return false;
        for (size_t k = 0; k < capacity; ++k) {
            const bool blocked = k >= 2051u + i || (i == 1 && k / 4 == 17) || (i == 2 && k / 4 == 512);
            if (mask[i * capacity + k] != (blocked ? 0xfc00 : 0)) return false;
        }
    }
    // Another layer, same positions. A tied cutoff excludes the closing key.
    queries[1] = scores;
    prepare_attention(2050, capacity, positions, slots, mask, queries);
    return !mask[capacity + 68] && mask[capacity + 2051] == 0xfc00;
}
static_assert(selection());

void invalid_tile() {
    std::array<int32_t, 2> positions{-1, -1};
    std::array<int64_t, 2> slots{-1, -1};
    std::array<uint16_t, 2 * 2053> mask{};
    mask.fill(7);
    std::array<float, 513> scores{};
    std::array<std::span<const float>, 2> queries{scores, {}};
    const auto reject = [&](std::span<const std::span<const float>> q) {
        RequireThrows<std::invalid_argument>([&] { prepare_attention(2051, 2053, positions, slots, mask, q); });
        TEST_REQUIRE(positions[0] == -1 && slots[0] == -1 && std::ranges::all_of(mask, [](auto x) { return x == 7; }));
    };
    reject({});
    reject(std::span(queries).first(1));
    reject(queries);
    auto invalid = scores;
    invalid.back() = std::numeric_limits<float>::infinity();
    queries[1] = invalid;
    reject(queries);
}

void selective() {
    std::array<float, 515> scores{};
    scores.fill(1.f);
    scores[17] = scores[29] = 0.f;
    std::array<uint16_t, 2060> mask{};
    std::array<int32_t, 1> position{};
    std::array<int64_t, 1> slot{};
    const std::array<std::span<const float>, 1> query{scores};
    for (size_t n = 2048; n <= 2060; ++n) {
        prepare_attention(n - 1, mask.size(), position, slot, mask, query);
        for (size_t k = 0; k < mask.size(); ++k) {
            const bool keep = k < n && !(n >= 2052 && k / 4 == 29) &&
                              !(n >= 2056 && k / 4 == 17) && !(n == 2060 && k / 4 == 514);
            TEST_REQUIRE(mask[k] == (keep ? 0 : 0xfc00));
        }
    }
    mask.fill(7);
    RequireThrows<std::invalid_argument>([&] { prepare_attention(2051, mask.size(), position, slot, mask); });
    RequireThrows<std::invalid_argument>([&] { prepare_attention(2060, mask.size(), position, slot, mask, query); });
    scores[3] = std::numeric_limits<float>::quiet_NaN();
    RequireThrows<std::invalid_argument>([&] { prepare_attention(2051, mask.size(), position, slot, mask, query); });
    TEST_REQUIRE(std::ranges::all_of(mask, [](auto x) { return x == 7; }));
}

void causal() {
    // Chunk boundaries must not restart RoPE, overwrite the prefix or see future rows.
    for (int count : {1, 26, 27, 32, 33, 2048}) {
        std::vector<int32_t> positions(count, -1);
        std::vector<int64_t> slots(count, -1);
        std::vector<uint16_t> mask(2048 * count, 7);
        for (int past : {0, 2048 - count}) {
            prepare_attention(past, 2048, positions, slots, mask);
            for (int row = 0; row < count; ++row) {
                TEST_REQUIRE(positions[row] == past + row && slots[row] == past + row);
                for (int key = 0; key < 2048; ++key)
                    TEST_REQUIRE(mask[2048 * row + key] == (key <= past + row ? 0 : 0xfc00));
            }
        }
    }
}

// The device indexer's inputs: each query may score exactly its complete
// pools, and the incomplete pool's tokens are listed beside them.
void pool_window() {
    constexpr size_t pools = 520, rows = 5, past = 2049; // every carry residue, both sides of pool 512
    std::array<uint16_t, rows * pools> visible{};
    std::array<int32_t, rows * 3> tail{};
    visible.fill(7);
    tail.fill(7);
    prepare_pool_window(past, visible, tail);
    for (size_t i = 0; i < rows; ++i) {
        const size_t position = past + i;
        std::vector<int> seen(position + 1);
        for (size_t p = 0; p < pools; ++p) {
            const auto value = visible[i * pools + p];
            TEST_REQUIRE(value == 0 || value == 0xfc00);
            TEST_REQUIRE((value == 0) == (4 * p + 3 <= position)); // never an open or future pool
            if (!value)
                for (size_t k = 4 * p; k < 4 * p + 4; ++k) ++seen.at(k);
        }
        for (size_t j = 0; j < 3; ++j)
            if (const auto cell = tail[3 * i + j]; cell != -1) ++seen.at(cell);
        TEST_REQUIRE(std::ranges::all_of(seen, [](int n) { return n == 1; })); // [0, position] once each
    }
    TEST_REQUIRE((tail == std::array<int32_t, 15>{2048, 2049, -1, 2048, 2049, 2050, -1, -1, -1,
                                                   2052, -1, -1, 2052, 2053, -1}));
    visible.fill(7);
    tail.fill(7);
    const auto reject = [&](size_t at, std::span<uint16_t> v, std::span<int32_t> t) {
        RequireThrows<std::invalid_argument>([&] { prepare_pool_window(at, v, t); });
    };
    reject(past, visible, std::span{tail}.first(14));
    reject(past, visible, {});
    reject(past, {}, tail);
    reject(past, std::span{visible}.first(rows * pools - 1), tail);
    reject(4 * pools - 1, visible, tail); // the last row would complete a pool past the window
    TEST_REQUIRE(std::ranges::all_of(visible, [](auto x) { return x == 7; }));
    TEST_REQUIRE(std::ranges::all_of(tail, [](auto x) { return x == 7; }));
}

void invalid() {
    std::array<int32_t, 2> positions{-1, -1};
    std::array<int64_t, 2> slots{-1, -1};
    std::array<uint16_t, 4096> mask{};
    mask.fill(7);
    for (const int past : {-1, 2047, 2048, std::numeric_limits<int>::max()})
        RequireThrows<std::invalid_argument>([&] { prepare_attention(past, 2048, positions, slots, mask); });
    RequireThrows<std::invalid_argument>([&] { prepare_attention(0, 2048, {}, {}, {}); });
    RequireThrows<std::invalid_argument>([&] { prepare_attention(0, 2048, positions, slots, std::span{mask}.first(4095)); });
    RequireThrows<std::invalid_argument>([&] { prepare_attention(0, 2048, positions, std::span{slots}.first(1), mask); });
    RequireThrows<std::invalid_argument>([&] { prepare_attention(0, 2048, std::span{positions}.first(1), slots, mask); });
    TEST_REQUIRE(positions[0] == -1 && slots[0] == -1 && std::ranges::all_of(mask, [](auto x) { return x == 7; }));
}

#ifdef FLM_TEST_HIPEP_DESCRIPTORS
void attention_graph() {
    for (int rows : {1, 26, 27, 32, 33, 2048}) {
        const auto g = lower_attention(rows);
        const auto split = describe_split(g);
        TEST_REQUIRE(split.n_tensors == 39 && split.tensors == g.data());
        for (size_t i = 0; i < g.size(); ++i) {
            const auto& t = g[i];
            const bool output = i == 20 || i == 24 || i == 38;
            TEST_REQUIRE(bool(t.exported) == output && bool(t.flags & 2) == output);
            for (int s : t.src) TEST_REQUIRE(s >= -1 && s < static_cast<int>(i));
            // Graph edges name immediate sources but all views name their storage root.
            if (t.view_src >= 0) {
                TEST_REQUIRE(t.view_src < static_cast<int>(i) && g[t.view_src].view_src == -1);
                uint64_t end = t.view_offs + t.nb[0];
                for (int d = 0; d < 4; ++d) end += (t.ne[d] - 1) * t.nb[d];
                TEST_REQUIRE(end <= g[t.view_src].nb[3]);
            }
        }
        for (int w : {0, 10, 21, 37}) {
            TEST_REQUIRE(g[w].type == 8 && g[w].role == HIPEP_BACKEND_ROLE_WEIGHT);
            TEST_REQUIRE(g[w].nb[0] == 34 && g[w].nb[1] == (w == 37 ? 4352 : 2176));
            TEST_REQUIRE(g[w].ne[1] == (w == 0 ? 8192 : w == 37 ? 2048 : 512));
        }
        TEST_REQUIRE(g[1].ne[0] == 2048 && g[1].ne[1] == rows);
        TEST_REQUIRE(g[4].view_src == 2 && g[4].ne[0] == 256 && g[4].ne[1] == 16 && g[4].ne[2] == rows);
        TEST_REQUIRE(g[33].view_src == 2 && g[33].ne[1] == 16 && g[33].ne[2] == rows);
        for (int h = 0; h < 16; ++h) {
            TEST_REQUIRE(g[4].view_offs + h * g[4].nb[1] == h * 2048u && g[4].nb[2] == 32768);
            TEST_REQUIRE(g[33].view_offs + h * g[33].nb[1] == h * 2048u + 1024 && g[33].nb[2] == 32768);
        }
        TEST_REQUIRE(g[8].type == 26 && g[8].ne[0] == rows && g[8].nb[0] == 4);
        for (int i : {9, 16}) {
            TEST_REQUIRE(std::string_view(g[i].op) == "ROPE" && g[i].src[1] == 8);
            TEST_REQUIRE(g[i].ne[0] == 256 && g[i].ne[1] == (i == 9 ? 16 : 2) && g[i].ne[2] == rows);
            const auto& p = g[i].op_params;
            TEST_REQUIRE(p[1] == 64 && p[2] == 2 && p[4] == 1048576 && std::bit_cast<float>(p[5]) == 1e7f);
            TEST_REQUIRE(p[6] == 0x3f800000 && p[8] == 0x3f800000 && !p[7] && !p[11]);
            const auto& mul = g[g[i].src[0]];
            const auto& rms = g[mul.src[0]];
            TEST_REQUIRE(std::string_view(mul.op) == "MUL" && g[mul.src[1]].ne[0] == 256);
            TEST_REQUIRE(std::string_view(rms.op) == "RMS_NORM" && std::bit_cast<float>(rms.op_params[0]) == 1e-6f);
        }
        TEST_REQUIRE(g[18].type == 27 && g[18].nb[0] == 8 && g[18].ne[0] == rows);
        for (int i : {20, 24}) {
            const auto& cache = g[i - 1];
            TEST_REQUIRE(cache.role == HIPEP_BACKEND_ROLE_KV_CACHE && !cache.flags && !cache.in_split);
            TEST_REQUIRE(cache.ne[0] == 512 && cache.ne[1] == 2048 && cache.type == 1 && cache.nb[3] == 2097152);
            TEST_REQUIRE(std::string_view(g[i].op) == "SET_ROWS" && g[i].view_src == i - 1);
            TEST_REQUIRE(g[i].src[0] == (i == 20 ? 17 : 22) && g[i].src[1] == 18 && g[i].src[2] == i - 1);
            TEST_REQUIRE(g[i].type == 1 && g[i].nb[1] == 1024 && g[i].nb[3] == cache.nb[3]);
        }
        TEST_REQUIRE(g[25].src[0] == 20 && g[26].src[0] == 24);
        for (int i : {27, 28, 29}) {
            const auto& p = g[i];
            TEST_REQUIRE(std::string_view(p.op) == "PERMUTE" && p.op_params[1] == 2 && p.op_params[2] == 1);
            TEST_REQUIRE(p.ne[0] == 256 && p.ne[1] == (i == 27 ? rows : 2048) && p.ne[2] == (i == 27 ? 16 : 2));
            TEST_REQUIRE(p.nb[1] == (i == 27 ? 16384 : 1024) && p.nb[2] == (i == 27 ? 1024 : 512));
        }
        TEST_REQUIRE(g[30].type == 1 && g[30].ne[0] == 2048 && g[30].ne[1] == rows && g[30].nb[1] == 4096);
        TEST_REQUIRE(std::string_view(g[31].op) == "FLASH_ATTN_EXT" && g[31].op_params[3] == 10);
        TEST_REQUIRE(std::bit_cast<float>(g[31].op_params[0]) == 0.0625f);
        for (int i = 0; i < 4; ++i) TEST_REQUIRE(g[31].src[i] == 27 + i);
        TEST_REQUIRE(g[34].src[0] == 33 && g[34].nb[1] == 1024 && g[34].nb[2] == 16384);
        TEST_REQUIRE(g[34].op_params[0] == 0x3f800000 && !g[34].op_params[1]);
        TEST_REQUIRE(g[32].src[0] == 31 && g[35].src[0] == 34);
        for (int i : {32, 35}) TEST_REQUIRE(g[i].ne[0] == 4096 && g[i].ne[1] == 1 && g[i].ne[2] == rows);
        TEST_REQUIRE(std::string_view(g[36].op) == "DSV4_HC_PRE" && g[36].src[0] == 32 && g[36].src[1] == 35);
        TEST_REQUIRE(g[36].op_params[0] == 0x3f800000 && g[36].op_params[1] == 1);
        TEST_REQUIRE(g[36].ne[0] == 4096 && g[36].ne[1] == rows);
        TEST_REQUIRE(g[38].src[0] == 37 && g[38].src[1] == 36 && g[38].nb[3] == 8192ULL * rows);
    }
    for (int rows : {-1, 0, 2049}) RequireThrows<std::invalid_argument>([&] { lower_attention(rows); });
}
#endif
} // namespace

int main() {
    RunTest(invalid_tile, "missing, broadcast or invalid last-query scores cannot publish a partial tile");
    RunTest(causal, "absolute positions, cache rows and F16 inclusive causal mask across chunks");
    RunTest(selective, "per-query top-512 pools, ties, causal tail and missing scores");
    RunTest(pool_window, "device indexer window: complete pools plus the open pool cover [0, position] once");
    RunTest(invalid, "invalid attention windows and buffer lengths fail before writing");
#ifdef FLM_TEST_HIPEP_DESCRIPTORS
    RunTest(attention_graph, "HIP EP: interleaved Q/gate, partial RoPE, two cache writes, GQA and projection");
#endif
}
