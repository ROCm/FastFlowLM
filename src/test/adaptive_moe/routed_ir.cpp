/// \file routed_ir.cpp
/// \brief CPU checks for the Qwen4 routed region, including optional HIP EP metadata.
#include "models/qwen4/adaptive/routed_ir.hpp"
#ifdef FLM_TEST_HIPEP_DESCRIPTORS
#include "models/qwen4/adaptive/hipep_routed.hpp"
#endif
#include "../phi4_core/test_support.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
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
    RequireThrows([&] { RoutedRegion(Layout::D1io, 40, last_layer(), input); });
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

#ifdef FLM_TEST_HIPEP_DESCRIPTORS
void check_split(const RoutedRegion& region) {
    const auto tensors = lower_routed(region);
    const auto split = describe_routed(tensors);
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
    RunTest(bad_routes, "reject incomplete, inconsistent or aliased routes");
#ifdef FLM_TEST_HIPEP_DESCRIPTORS
    RunTest(descriptors, "HIP EP C ABI: projections, SwiGLU and ordered weighted reduction");
#endif
}
