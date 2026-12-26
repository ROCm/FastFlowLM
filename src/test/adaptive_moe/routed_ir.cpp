/// \file routed_ir.cpp
/// \brief CPU checks for the Qwen4 routed region, including optional HIP EP metadata.
#include "models/qwen4/adaptive/routed_ir.hpp"
#include "models/qwen4/adaptive/iq4_rows.hpp"
#include "iq4_reference.hpp"
#ifdef FLM_TEST_HIPEP_DESCRIPTORS
#include "models/qwen4/adaptive/hipep_mixer.hpp"
#endif
#include "../phi4_core/test_support.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {
using namespace flm::qwen4::adaptive;

// Absolute positions in shard zero. Keep the fixture independent of plan calculations.
Weights first_layer() {
    return {{{"blk.0.ffn_gate_exps.weight", 22, {2048, 512, 256}, 359859296, 85983232},
             {"blk.0.ffn_up_exps.weight", 22, {2048, 512, 256}, 445842528, 85983232},
             {"blk.0.ffn_down_exps.weight", 18, {512, 2048, 256}, 8312259680, 102760448}}};
}

Weights last_layer() {
    return {{{"blk.39.ffn_gate_exps.weight", 18, {2048, 512, 256}, 8106738784, 102760448},
             {"blk.39.ffn_up_exps.weight", 18, {2048, 512, 256}, 8209499232, 102760448},
             {"blk.39.ffn_down_exps.weight", 21, {512, 2048, 256}, 12709987424, 115343360}}};
}

std::vector<Route> routes(int tokens, bool resident = false) {
    std::vector<Route> result;
    for (int i = 0; i < tokens * 8; ++i) {
        const int expert = 255 - (i % 256);
        result.push_back({expert, resident ? expert : 255 - expert, (8 - i % 8) / 36.0f});
    }
    return result;
}

void packed_ranges() {
    const auto input = routes(33);
    const RoutedRegion first(Layout::D1io, 0, first_layer(), input);
    TEST_REQUIRE(first.slots() == 256);
    TEST_REQUIRE(first.bindings().size() == 256 * 3);
    const auto& gate = first.bindings().front();
    TEST_REQUIRE(gate.file_offset == 359859296 + 255 * 335872);
    TEST_REQUIRE(gate.device_offset == 0 && gate.bytes == 335872);
    TEST_REQUIRE(first.bindings()[1].device_offset == 85983232);
    TEST_REQUIRE(first.bindings()[2].device_offset == 171966464);
    TEST_REQUIRE(first.bindings().back().device_offset + first.bindings().back().bytes == 274726912);
    for (size_t i = 0; i < input.size(); ++i) {
        TEST_REQUIRE(first.ids()[i] == input[i].slot);
        TEST_REQUIRE(first.coefficients()[i] == input[i].coefficient);
    }
    auto tail = routes(1);
    tail[0].slot = 636;
    const RoutedRegion last(Layout::D1io, 39, last_layer(), tail);
    TEST_REQUIRE(last.slots() == 637 && last.bindings().size() == 24);
    const auto& down = last.bindings()[2];
    TEST_REQUIRE(down.bytes == 450560);
    TEST_REQUIRE(down.file_offset + down.bytes == 12825330784ULL);
    TEST_REQUIRE(down.device_offset + down.bytes == (1ULL << 30) - 614400);
}

void placement() {
    for (const int tokens : {1, 26, 27, 32, 33}) {
        const RoutedRegion resident(Layout::Cio, 39, last_layer(), routes(tokens, true));
        TEST_REQUIRE(resident.slots() == 256 && resident.bindings().empty());
        TEST_REQUIRE(resident.ids().size() == static_cast<size_t>(8 * tokens));
        TEST_REQUIRE(resident.ids().front() == 255);
        const RoutedRegion cold(Layout::Cio, 0, first_layer(), routes(tokens));
        TEST_REQUIRE(cold.bindings().size() == 3u * std::min(256u, 8u * tokens));
    }
    RequireThrows([&] { RoutedRegion(Layout::Cio, 39, last_layer(), routes(1)); });
}

void bad_views() {
    const auto input = routes(1);
    const auto reject = [&](Weights weights) {
        RequireThrows<std::invalid_argument>([&] { RoutedRegion(Layout::D1io, 0, weights, input); });
    };
    auto fields = first_layer();
    std::swap(fields[0], fields[1]);
    reject(fields);
    fields = first_layer();
    fields[1].offset = fields[0].offset;
    reject(fields);
    fields = first_layer();
    fields[0].offset = std::numeric_limits<uint64_t>::max() - 31;
    reject(fields);
    fields = first_layer();
    fields[0].offset = 0;
    reject(fields);
    fields = first_layer();
    fields[2].offset++;
    reject(fields);
    fields = first_layer();
    fields[1].bytes--;
    reject(fields);
    fields = first_layer();
    fields[2].ne[0] = 511;
    reject(fields);
    fields = first_layer();
    fields[0].type = 15; // HIP kernel enum for IQ2_S, NOT the GGUF wire code.
    reject(fields);
    RequireThrows<std::invalid_argument>([&] { RoutedRegion(static_cast<Layout>(99), 0, first_layer(), input); });
    for (int layer : {-1, 40}) {
        RequireThrows<std::invalid_argument>([&] { RoutedRegion(Layout::D1io, layer, last_layer(), input); });
        RequireThrows<std::invalid_argument>([&] { RoutedPlanes(Layout::Cio, layer, last_layer()); });
    }
}

void swapped_ranges() {
    auto weights = first_layer();
    // Same shape and codec, valid disjoint ranges, but exchanging gate/up
    // changes SwiGLU. The pinned package stores gate immediately before up.
    std::swap(weights[0].offset, weights[1].offset);
    RequireThrows<std::invalid_argument>([&] { RoutedRegion(Layout::D1io, 0, weights, routes(1)); });
    weights = first_layer();
    weights[1].offset += 32;
    RequireThrows<std::invalid_argument>([&] { RoutedRegion(Layout::D1io, 0, weights, routes(1)); });
}

void layer_ranges() {
    auto shifted = first_layer();
    shifted[0].offset += 32;
    shifted[1].offset += 32;
    RequireThrows<std::invalid_argument>([&] { RoutedRegion(Layout::D1io, 0, shifted, routes(1)); });
    auto other_down = first_layer();
    other_down[2].offset += other_down[2].bytes; // valid layer 1 down, still after layer 0 up
    RequireThrows<std::invalid_argument>([&] { RoutedRegion(Layout::D1io, 0, other_down, routes(1)); });

    // The pinned directory stores 10..15 before 8 and 9, in BOTH groups.
    const Weights eighth{{
        {"blk.8.ffn_gate_exps.weight", 18, {2048, 512, 256}, 2968716384, 102760448},
        {"blk.8.ffn_up_exps.weight", 18, {2048, 512, 256}, 3071476832, 102760448},
        {"blk.8.ffn_down_exps.weight", 21, {512, 2048, 256}, 9826403424, 115343360}}};
    const RoutedRegion ok(Layout::D1io, 8, eighth, routes(1));
    TEST_REQUIRE(ok.bindings().front().file_offset == 2968716384ULL + 255 * 401408);
    auto tenth = eighth;
    tenth[0].offset = 1735591008;
    tenth[1].offset = 1838351456;
    tenth[2].offset = 9134343264;
    RequireThrows<std::invalid_argument>([&] { RoutedRegion(Layout::D1io, 8, tenth, routes(1)); });

    auto resident = last_layer();
    resident[2].offset -= resident[2].bytes;
    RequireThrows<std::invalid_argument>([&] { RoutedRegion(Layout::Cio, 39, resident, routes(1, true)); });
}

// Every layer, not only those named above: the shard holds the gate/up pairs and
// then the downs, each gapless in file order 0..7, 10..15, 8, 9, 16..39.
void file_order() {
    uint64_t pairs = 359859296, downs = 8312259680;
    for (int rank = 0; rank < 40; ++rank) {
        const int layer = rank < 8 || rank >= 16 ? rank : rank < 14 ? rank + 2 : rank - 6;
        const auto [gate, up, down] = routed_weights(layer);
        TEST_REQUIRE(gate.offset == pairs && up.offset == gate.offset + gate.bytes && down.offset == downs);
        pairs = up.offset + up.bytes;
        downs += down.bytes;
    }
    TEST_REQUIRE(pairs == 8312259680 && downs == 12825330784);
}

void bad_routes() {
    const auto reject = [](const auto& input) {
        RequireThrows<std::invalid_argument>([&] { RoutedRegion(Layout::D1io, 0, first_layer(), input); });
    };
    reject(routes(0));
    reject(routes(2049));
    auto input = routes(1);
    input.pop_back();
    reject(input);
    for (const auto& bad : std::vector<Route>{{-1, 0, 8 / 36.0f}, {256, 0, 8 / 36.0f},
            {255, -1, 8 / 36.0f}, {255, 256, 8 / 36.0f}, {255, 1, 8 / 36.0f},
            {254, 1, 8 / 36.0f}, {255, 0, -1.0f}, {255, 0, 0.1f},
            {255, 0, std::numeric_limits<float>::quiet_NaN()}}) {
        input = routes(1);
        input[0] = bad;
        reject(input);
    }
    input = routes(2);
    input[8].slot = 0; // different experts cannot occupy the same physical slot
    reject(input);
    input[8].expert = 255;
    input[8].slot = 8; // one expert cannot move during a dispatch
    reject(input);
}

void selected_rows() {
    // One 2048-wide token or sixteen selected 128-wide PLE rows, never a whole table.
    std::array<uint8_t, 1152> packed{};
    for (int block = 0; block < 64; ++block) {
        packed[18 * block + 1] = 0x3c; // binary16 +1
        for (int j = 0; j < 16; ++j) {
            const int code = (j + block) % 16;
            packed[18 * block + 2 + j] = static_cast<uint8_t>(((15 - code) << 4) | code);
        }
    }
    packed[19] = 0xc0; // -2
    packed[36] = 1;
    packed[37] = 0; // smallest positive subnormal
    packed[54] = 0xff;
    packed[55] = 0x7b;
    const Iq4Rows rows(packed);
    TEST_REQUIRE(rows.scales[0] == 1 && rows.scales[1] == -2);
    TEST_REQUIRE(rows.scales[2] == 0x1p-24f && rows.scales[3] == 65504);
    for (int i = 0; i < 2048; ++i) {
        const int code = (i % 16 + i / 32) % 16;
        TEST_REQUIRE(rows.codes[i] == (i % 32 < 16 ? code : 15 - code));
    }
    RequireThrows<std::invalid_argument>([&] { Iq4Rows bad(std::span{packed}.first(1151)); });
    packed[1] = 0x7c;
    RequireThrows<std::invalid_argument>([&] { Iq4Rows bad(packed); });
    packed[0] = 1;
    RequireThrows<std::invalid_argument>([&] { Iq4Rows bad(packed); });
}

void packed_windows() {
    const auto token = Iq4Window::token(248076);
    TEST_REQUIRE(token.shard() == 0 && token.width() == 2048);
    TEST_REQUIRE(token.indices().size() == 4);
    TEST_REQUIRE(std::ranges::all_of(token.indices(), [](int id) { return id == 0; }));
    TEST_REQUIRE(token.reads().size() == 1 && token.reads()[0].file_offset == 15092455008ULL);
    TEST_REQUIRE(token.reads()[0].packed_offset == 0 && token.reads()[0].bytes == 1152);
    TEST_REQUIRE(Iq4Window::token(0).reads()[0].file_offset == 14806671456ULL);
    for (int id : {-1, 248077, 248319, 248320, std::numeric_limits<int32_t>::max()})
        RequireThrows<std::invalid_argument>([&] { Iq4Window::token(id); });

    std::array<int32_t, 16> ids{160003583, 0, 7, 0, 160003583, 7};
    const auto ple = Iq4Window::ple(ids);
    TEST_REQUIRE(ple.shard() == 1 && ple.width() == 128 && ple.indices().size() == 16);
    TEST_REQUIRE(ple.reads().size() == 3 && ple.reads()[0].file_offset == 11520258168ULL);
    TEST_REQUIRE(ple.reads()[1].file_offset == 192 && ple.reads()[2].file_offset == 696);
    for (size_t i = 0; i < ple.indices().size(); ++i) {
        const auto slot = static_cast<size_t>(ple.indices()[i]);
        TEST_REQUIRE(slot < ple.reads().size());
        const auto& read = ple.reads()[slot];
        TEST_REQUIRE(read.file_offset == 192 + 72ULL * ids[i]);
        TEST_REQUIRE(read.packed_offset == 72 * slot && read.bytes == 72);
    }
    for (int i = 0; i < 16; ++i) ids[i] = 15 - i;
    const auto full = Iq4Window::ple(ids);
    TEST_REQUIRE(full.reads().size() == 16 && full.reads().back().packed_offset == 1080);
    for (int bad : {-1, 160003584, std::numeric_limits<int32_t>::max()}) {
        ids.back() = bad;
        RequireThrows<std::invalid_argument>([&] { Iq4Window::ple(ids); });
    }
}

void ple_addresses() {
    // Independent vectors from the pinned GGUF head offsets, vocabularies
    // and multipliers. Previous IDs are chronological, across chunk cuts.
    const auto check = [](int32_t id, std::initializer_list<int32_t> prior,
                          const std::array<int32_t, 16>& rows) {
        const auto window = Iq4Window::ple_for(id, prior);
        TEST_REQUIRE(window.shard() == 1 && window.reads().size() == rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            TEST_REQUIRE(window.indices()[i] == static_cast<int32_t>(i));
            TEST_REQUIRE(window.reads()[i].file_offset == 192 + 72ULL * rows[i]);
            TEST_REQUIRE(window.reads()[i].packed_offset == 72 * i && window.reads()[i].bytes == 72);
        }
    };
    const std::array<int32_t, 16> start{
        5998820, 14601799, 24612208, 37333136, 42379258, 50490979, 65956499, 74891934,
        89619142, 92046996, 108749534, 110789850, 124470921, 136329843, 141801273, 152159428};
    check(42, {}, start);
    check(42, {17, 248044}, start);
    check(42, {17, 248046},
          {420369, 17287555, 28604063, 34804632, 43330642, 57384660, 66041237, 74399108,
           80622985, 97678817, 100394598, 111816558, 122632577, 137631485, 146668574, 150195630});
    check(248076, {99, 1000, 2222},
          {4151809, 11444563, 28050819, 34638404, 49054102, 58546567, 60475107, 76465044,
           89056641, 92627613, 108583505, 118983192, 122726921, 135424557, 142588325, 153687378});
    for (int bad : {-1, 248077, 248319, std::numeric_limits<int32_t>::max()}) {
        RequireThrows<std::invalid_argument>([&] { Iq4Window::ple_for(bad, {}); });
        RequireThrows<std::invalid_argument>([&] { Iq4Window::ple_for(42, std::array{bad, 17}); });
    }
    std::vector<int32_t> prior(131071, 17);
    for (size_t length : {2047u, 2048u, 65536u, 131071u}) {
        auto history = std::span(prior).first(length);
        history.back() = 248044;
        const auto window = Iq4Window::ple_for(42, history);
        for (size_t i = 0; i < start.size(); ++i) {
            TEST_REQUIRE(window.indices()[i] == static_cast<int32_t>(i));
            TEST_REQUIRE(window.reads()[i].file_offset == 192 + 72ULL * start[i]);
        }
    }
}

#ifdef FLM_TEST_HIPEP_DESCRIPTORS
void shared_descriptors() {
    for (int rows : {1, 26, 27, 32, 33, 2047}) {
        const auto ts = lower_shared_join(rows);
        const std::array<std::string_view, 16> ops{
            "NONE", "NONE", "MUL_MAT", "NONE", "MUL_MAT", "GLU", "NONE", "MUL_MAT",
            "NONE", "MUL_MAT", "PAD", "SOFT_MAX", "VIEW", "MUL", "NONE", "ADD"};
        TEST_REQUIRE(ts.size() == ops.size());
        for (size_t i = 0; i < ts.size(); ++i) {
            TEST_REQUIRE(ops[i] == ts[i].op && bool(ts[i].exported) == (i == 15));
            for (int source : ts[i].src) TEST_REQUIRE(source < static_cast<int>(i));
            if (ts[i].role != HIPEP_BACKEND_ROLE_WEIGHT)
                TEST_REQUIRE(ts[i].ne[1] == rows && ts[i].type == 0);
        }
        for (int i : {0, 3, 6}) {
            TEST_REQUIRE(ts[i].role == HIPEP_BACKEND_ROLE_WEIGHT && ts[i].type == 13);
            TEST_REQUIRE(ts[i].ne[0] == (i == 6 ? 512 : 2048) && ts[i].ne[1] == (i == 6 ? 2048 : 512));
            TEST_REQUIRE(ts[i].nb[0] == 176 && ts[i].nb[1] == (i == 6 ? 352 : 1408) && ts[i].nb[3] == 720896);
        }
        TEST_REQUIRE(ts[2].src[0] == 0 && ts[2].src[1] == 1 && ts[4].src[0] == 3 && ts[4].src[1] == 1);
        TEST_REQUIRE(ts[5].src[0] == 2 && ts[5].src[1] == 4 && ts[5].op_params[0] == 2 && !ts[5].op_params[1]);
        TEST_REQUIRE(ts[7].src[0] == 6 && ts[7].src[1] == 5 && ts[7].ne[0] == 2048);
        TEST_REQUIRE(ts[8].role == HIPEP_BACKEND_ROLE_WEIGHT && ts[8].type == 0 && ts[8].nb[3] == 8192);
        TEST_REQUIRE(ts[9].src[0] == 8 && ts[9].src[1] == 1 && ts[9].ne[0] == 1);
        TEST_REQUIRE(ts[10].src[0] == 9 && ts[10].ne[0] == 2);
        for (int j = 0; j <= 8; ++j) TEST_REQUIRE(ts[10].op_params[j] == (j == 1));
        TEST_REQUIRE(ts[11].src[0] == 10 && ts[11].op_params[0] == 0x3f800000);
        TEST_REQUIRE(ts[12].view_src == 11 && ts[12].view_offs == 0 && ts[12].ne[0] == 1);
        TEST_REQUIRE(ts[12].nb[1] == 8 && ts[12].nb[3] == 8ULL * rows);
        TEST_REQUIRE(ts[13].src[0] == 7 && ts[13].src[1] == 12);
        TEST_REQUIRE(ts[14].role == HIPEP_BACKEND_ROLE_INPUT && ts[14].ne[0] == 2048);
        TEST_REQUIRE(ts[15].src[0] == 14 && ts[15].src[1] == 13 && ts[15].nb[3] == 8192ULL * rows);
    }
    for (int rows : {-1, 0, 2049}) RequireThrows<std::invalid_argument>([&] { lower_shared_join(rows); });
}

void router_descriptors() {
    for (int rows : {1, 26, 27, 32, 33, 2047}) {
        const auto ts = lower_router(rows);
        const auto split = describe_split(ts);
        TEST_REQUIRE(split.n_tensors == 10 && split.tensors == ts.data());
        TEST_REQUIRE(ts[0].role == HIPEP_BACKEND_ROLE_WEIGHT && ts[0].type == 0);
        TEST_REQUIRE(ts[0].ne[0] == 2048 && ts[0].ne[1] == 256 && ts[0].nb[3] == 2097152);
        TEST_REQUIRE(ts[1].role == HIPEP_BACKEND_ROLE_INPUT && ts[1].ne[0] == 2048 && ts[1].ne[1] == rows);
        const std::array<std::string_view, 10> ops{
            "NONE", "NONE", "MUL_MAT", "SOFT_MAX", "TOP_K", "RESHAPE", "GET_ROWS", "RESHAPE", "SUM_ROWS", "DIV"};
        for (size_t i = 0; i < ts.size(); ++i) {
            TEST_REQUIRE(ops[i] == ts[i].op);
            TEST_REQUIRE(bool(ts[i].exported) == (i == 4 || i == 9));
            for (int source : ts[i].src) TEST_REQUIRE(source < static_cast<int>(i));
        }
        TEST_REQUIRE(ts[2].src[0] == 0 && ts[2].src[1] == 1 && ts[2].ne[0] == 256);
        TEST_REQUIRE(ts[3].src[0] == 2 && ts[3].op_params[0] == 0x3f800000);
        TEST_REQUIRE(ts[4].src[0] == 3 && ts[4].type == 26);
        TEST_REQUIRE(ts[5].view_src == 3 && ts[5].ne[1] == 256 && ts[5].ne[2] == rows);
        TEST_REQUIRE(ts[6].src[0] == 5 && ts[6].src[1] == 4 && ts[6].ne[1] == 8 && ts[6].ne[2] == rows);
        TEST_REQUIRE(ts[7].view_src == 6 && ts[8].src[0] == 7 && ts[8].ne[0] == 1);
        TEST_REQUIRE(ts[9].src[0] == 7 && ts[9].src[1] == 8 && ts[9].type == 0);
        for (int i : {4, 9}) {
            TEST_REQUIRE(ts[i].ne[0] == 8 && ts[i].ne[1] == rows && ts[i].flags == 18);
            TEST_REQUIRE(ts[i].nb[1] == 32 && ts[i].nb[3] == 32ULL * rows);
        }
    }
    for (int rows : {-1, 0, 2049}) RequireThrows<std::invalid_argument>([&] { lower_router(rows); });
}

void window_descriptors() {
    for (const auto& window : {Iq4Window::token(42), Iq4Window::ple({})}) {
        const auto ts = lower_iq4_tile(window.width(), window.table_rows(), window.shard() ? 16 : 4);
        const auto split = describe_split(ts);
        const bool token = window.shard() == 0;
        const int64_t rows = token ? 4 : 16;
        TEST_REQUIRE(split.n_tensors == 3 && split.tensors == ts.data());
        TEST_REQUIRE(ts[0].role == HIPEP_BACKEND_ROLE_WEIGHT && !ts[0].flags && !ts[0].in_split);
        TEST_REQUIRE(ts[0].type == 20 && ts[0].ne[0] == window.width() && ts[0].ne[1] == (token ? 1 : 16));
        TEST_REQUIRE(ts[0].nb[0] == 18 && ts[0].nb[1] == window.reads()[0].bytes);
        TEST_REQUIRE(ts[0].nb[2] == 1152 && ts[0].nb[3] == 1152);
        TEST_REQUIRE(ts[1].role == HIPEP_BACKEND_ROLE_INPUT && ts[1].type == 26 && ts[1].ne[0] == rows);
        TEST_REQUIRE(std::string_view(ts[2].op) == "GET_ROWS" && ts[2].src[0] == 0 && ts[2].src[1] == 1);
        TEST_REQUIRE(ts[2].type == 0 && ts[2].ne[0] == window.width() && ts[2].ne[1] == rows);
        TEST_REQUIRE(ts[2].exported && ts[2].flags == 18 && ts[2].nb[3] == (token ? 32768u : 8192u));
        if (token) {
            for (int n : {1, 26, 27, 32, 33}) {
                const auto input = lower_hc_mix(n)[0];
                const auto tile = lower_iq4_tile(2048, 33, 4 * n);
                TEST_REQUIRE(tile[0].ne[1] == 33 && tile[0].nb[3] == 33 * 1152 && tile[2].ne[1] == 4 * n);
                TEST_REQUIRE(input.ne[0] == ts[2].ne[0] && input.ne[1] == ts[2].ne[1]);
                TEST_REQUIRE(input.nb[2] == ts[2].nb[3] && input.nb[3] == tile[2].nb[3]);
            }
        }
    }
}

void row_descriptors() {
    RequireThrows<std::invalid_argument>([] { lower_iq4_tile(2048, 1, 0); });
    RequireThrows<std::invalid_argument>([] { lower_iq4_tile(256, 1, 1); });
    const auto ts = lower_iq4_rows();
    const auto split = describe_split(ts);
    TEST_REQUIRE(split.n_tensors == 6 && split.tensors == ts.data());
    TEST_REQUIRE(ts[0].type == 0 && ts[0].ne[0] == 1 && ts[0].ne[1] == 16);
    TEST_REQUIRE(ts[1].type == 26 && ts[1].ne[0] == 2048);
    TEST_REQUIRE(std::string_view(ts[2].op) == "GET_ROWS" && ts[2].src[0] == 0 && ts[2].src[1] == 1);
    TEST_REQUIRE(ts[3].view_src == 2 && ts[3].ne[0] == 32 && ts[3].ne[1] == 64);
    TEST_REQUIRE(ts[4].ne[0] == 1 && ts[4].ne[1] == 64);
    TEST_REQUIRE(std::string_view(ts[5].op) == "MUL" && ts[5].src[0] == 3 && ts[5].src[1] == 4);
    TEST_REQUIRE(ts[5].exported && ts[5].nb[2] == 8192);
}

void check_split(const RoutedRegion& region) {
    const auto tensors = lower_routed(region);
    const auto split = describe_split(tensors);
    TEST_REQUIRE(split.abi == 6 && split.ggml_version == 10000);
    TEST_REQUIRE(split.tensor_size == sizeof(hipep_backend_tensor_desc));
    TEST_REQUIRE(split.n_tensors == 26 && split.tensors == tensors.data());
    const auto tokens = static_cast<int64_t>(region.ids().size() / 8);
    int products = 0, views = 0, adds = 0, outputs = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        for (const auto s : t.src) TEST_REQUIRE(s >= -1 && s < static_cast<int32_t>(i));
        const std::string_view op(t.op);
        if (op == "MUL_MAT_ID") {
            TEST_REQUIRE(products < 3 && t.src[0] >= 0 && t.src[1] >= 0);
            const auto& weight = tensors[t.src[0]];
            TEST_REQUIRE(weight.role == HIPEP_BACKEND_ROLE_WEIGHT && weight.ne[2] == region.slots());
            TEST_REQUIRE(weight.nb[2] * 256 == region.weights()[products].bytes);
            TEST_REQUIRE(weight.type == region.weights()[products].type);
            TEST_REQUIRE(tensors[t.src[1]].ne[1] == (products == 2 ? 8 : 1));
            TEST_REQUIRE(t.src[2] == 2 && tensors[2].type == 26 && tensors[2].ne[1] == tokens);
            TEST_REQUIRE(t.ne[0] == weight.ne[1] && t.ne[1] == 8 && t.ne[2] == tokens);
            ++products;
        } else if (op == "GLU") {
            TEST_REQUIRE(t.src[0] == 3 && t.src[1] == 5 && t.op_params[0] == 2 && t.op_params[1] == 0);
        } else if (op == "MUL") {
            TEST_REQUIRE(t.src[0] == 8 && t.src[1] == 9);
            TEST_REQUIRE(tensors[9].ne[0] == 1 && tensors[9].ne[1] == 8 && tensors[9].ne[2] == tokens);
        } else if (op == "VIEW") {
            TEST_REQUIRE(t.view_src == 10 && t.src[0] == 10);
            TEST_REQUIRE(t.view_offs == 8192u * views && t.nb[1] == 65536);
            TEST_REQUIRE(t.ne[0] == 2048 && t.ne[1] == tokens && t.ne[2] == 1);
            ++views;
        } else if (op == "ADD") {
            TEST_REQUIRE(t.src[0] == (adds ? 18 + adds : 11) && t.src[1] == 12 + adds);
            ++adds;
        } else {
            TEST_REQUIRE(op == "NONE" && !t.in_split);
        }
        if (t.exported) ++outputs;
    }
    TEST_REQUIRE(products == 3 && views == 8 && adds == 7 && outputs == 1);
    TEST_REQUIRE(tensors.back().exported && tensors.back().ne[1] == tokens);
}

void descriptors() {
    for (const int tokens : {1, 26, 27, 32, 33, 2048}) {
        check_split(RoutedRegion(Layout::D1io, 0, first_layer(), routes(tokens)));
        check_split(RoutedRegion(Layout::D1io, 39, last_layer(), routes(tokens)));
        check_split(RoutedRegion(Layout::Cio, 39, last_layer(), routes(tokens, true)));
    }
}
#endif
}  // namespace

int main() {
    RunTest(packed_ranges, "packed gate/up/down ranges, slot reuse and original Top-8 order");
    RunTest(placement, "D1io vs Cio, decode and 26/27/32/33 prompt rows");
    RunTest(bad_views, "reject malformed, overlapping or unsupported tensor views");
    RunTest(swapped_ranges, "do not swap or shift same-codec gate/up matrix ranges");
    RunTest(layer_ranges, "pin the layer even for adjacent gate/up pairs, reordered layers and resident down");
    RunTest(file_order, "all 40 layers tile the pinned pair and down regions in file order");
    RunTest(bad_routes, "reject incomplete, inconsistent or aliased routes");
    RunTest(selected_rows, "IQ4_NL selected rows: split nibbles, binary16 scales and refusals");
    RunTest(packed_windows, "IQ4_NL packed window: pad rows, shard limits and local remapping");
    RunTest(ple_addresses, "PLE file offsets: two- and three-token history, cuts and bounds");
#ifdef FLM_TEST_HIPEP_DESCRIPTORS
    RunTest(router_descriptors, "HIP EP C ABI: router exports ordered Top-8 IDs and normalized weights");
    RunTest(shared_descriptors, "HIP EP C ABI: one gated Q5_K shared expert plus one routed result");
    RunTest(window_descriptors, "HIP EP C ABI: one packed token seeds four mixer streams; PLE stays 16x128");
    RunTest(descriptors, "HIP EP C ABI: projections, SwiGLU and ordered weighted reduction");
    RunTest(row_descriptors, "HIP EP C ABI: codebook gather and per-block scale");
#endif
}
