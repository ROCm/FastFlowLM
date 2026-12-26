/// \file ple.cpp
/// \brief Layer 1 PLE split geometry and exported state. No device or model data.
#include "models/qwen4/adaptive/hipep_ple.hpp"
#include "../phi4_core/test_support.hpp"

#include <string_view>

namespace {
using namespace flm::qwen4::adaptive;

void prepare() {
    const auto matrix = lower_ple_prepare(PleTile::Projection);
    const auto taps = lower_ple_prepare(PleTile::Taps);
    const auto index_key = lower_ple_prepare(PleTile::IndexKey);
    for (const auto& g : {matrix, taps, index_key}) {
        TEST_REQUIRE(g[0].role == HIPEP_BACKEND_ROLE_WEIGHT && !g[0].in_split);
        TEST_REQUIRE(g[0].nb[0] == 2 && g[1].nb[0] == 4 && g[1].type == 0);
        TEST_REQUIRE(g[0].ne[0] == g[1].ne[0] && g[0].ne[1] == g[1].ne[1]);
        TEST_REQUIRE(std::string_view(g[1].op) == "HIPEP_WIDEN_F32");
        TEST_REQUIRE(g[1].src[0] == 0 && g[1].exported && g[1].nb[3] == 2 * g[0].nb[3]);
    }
    TEST_REQUIRE(matrix[0].type == 30 && matrix[0].ne[0] == 2048 && matrix[0].ne[1] == 256);
    TEST_REQUIRE(taps[0].type == 1 && taps[0].ne[0] == 4 && taps[0].ne[1] == 8192);
    TEST_REQUIRE(index_key[0].type == 30 && index_key[0].ne[0] == 2048 && index_key[0].ne[1] == 128);
    TEST_REQUIRE(index_key[0].nb[3] == widen_bytes(PleTile::IndexKey) && matrix[0].nb[3] == widen_bytes(PleTile::Projection));
    TEST_REQUIRE(taps[0].nb[3] == widen_bytes(PleTile::Taps));
    TEST_REQUIRE(matrix[0].nb[3] * 32 == 33554432 && matrix[0].nb[3] * 8 == 8388608);
    TEST_REQUIRE(taps[0].nb[3] == 65536 && taps[1].nb[1] == 16);
    RequireThrows<std::invalid_argument>([] { lower_ple_prepare(static_cast<PleTile>(3)); });
}

void layer() {
    for (int rows : {1, 2, 3, 8, 9, 10, 26, 27, 32, 33, 2048}) {
        const auto gate = lower_ple_gate(rows);
        const auto conv = lower_ple_conv(rows);
        const auto join = lower_ple_join(rows);
        const auto inspect = [](const auto& graph) {
            // The ABI walks nodes in order, assigning new IDs on first use
            // of each source. Topological order alone is insufficient.
            int next = 0;
            for (size_t i = 0; i < graph.size(); ++i) {
                const auto& t = graph[i];
                TEST_REQUIRE(t.type == 0 && t.nb[0] == 4 && t.view_offs == 0);
                TEST_REQUIRE(bool(t.exported) == (i + 1 == graph.size()));
                for (int src : t.src) {
                    TEST_REQUIRE(src >= -1 && src < static_cast<int>(i));
                    TEST_REQUIRE(src <= next);
                    if (src == next) ++next;
                }
                if (t.in_split) {
                    TEST_REQUIRE(next == static_cast<int>(i));
                    ++next;
                }
                for (int d = 1; d < 4; ++d) TEST_REQUIRE(t.nb[d] == t.nb[d - 1] * t.ne[d - 1]);
            }
        };
        inspect(gate);
        inspect(conv);
        inspect(join);
        TEST_REQUIRE(gate[1].ne[0] == 2048 && gate[1].ne[1] == rows);
        for (int i : {0, 4}) {
            TEST_REQUIRE(gate[i].role == HIPEP_BACKEND_ROLE_WEIGHT);
            TEST_REQUIRE(gate[i].nb[3] == (i == 0 ? 67108864 : 16777216));
            const auto& product = gate[i == 0 ? 2 : 5];
            TEST_REQUIRE(std::string_view(product.op) == "MUL_MAT");
            TEST_REQUIRE(product.src[0] == i && product.src[1] == 1);
        }
        TEST_REQUIRE(gate[3].view_src == 2 && gate[3].ne[0] == 2048 && gate[3].ne[1] == 4);
        TEST_REQUIRE(gate[6].ne[2] == rows && gate[6].nb[3] == gate[3].nb[3]);
        TEST_REQUIRE(std::string_view(gate[7].name) == "ple_norm_key");
        TEST_REQUIRE(std::string_view(gate[8].name) == "ple_norm_query");
        TEST_REQUIRE(std::string_view(gate[9].name) == "ple_norm_conv");
        for (int i : {7, 8, 9}) TEST_REQUIRE(gate[i].ne[0] == 2048 && gate[i].ne[1] == 4);
        const auto& out = gate.back();
        TEST_REQUIRE(std::string_view(out.op) == "HIPEP_ENGRAM_GATE");
        constexpr int sources[] = {3, 6, 5, 7, 8, 9};
        for (int j = 0; j < 6; ++j) TEST_REQUIRE(out.src[j] == sources[j]);
        TEST_REQUIRE(std::bit_cast<float>(out.op_params[0]) == 1e-6f);
        const auto span = ple_plane_bytes(rows);
        TEST_REQUIRE(out.ne[3] == 2 && out.nb[3] == span && span == 32768ULL * rows);
        TEST_REQUIRE(conv[0].nb[3] == span && conv[1].ne[0] == 4 && conv[1].ne[1] == 8192);
        TEST_REQUIRE(conv[2].role == HIPEP_BACKEND_ROLE_KV_CACHE && conv[2].nb[3] == 294912);
        TEST_REQUIRE(std::string_view(conv[3].op) == "HIPEP_CAUSAL_CONV_SILU" && conv[3].op_params[0] == 3);
        TEST_REQUIRE(conv[3].src[0] == 0 && conv[3].src[1] == 1 && conv[3].src[2] == 2);
        TEST_REQUIRE(conv[3].nb[3] == span + conv[2].nb[3]);
        for (const auto& t : join) TEST_REQUIRE(t.nb[3] == span);
        TEST_REQUIRE(std::string_view(join[3].name) == "residual");
        TEST_REQUIRE(std::string_view(join[2].op) == "ADD" && join[2].src[0] == 0 && join[2].src[1] == 1);
        TEST_REQUIRE(std::string_view(join[4].op) == "ADD" && join[4].src[0] == 3 && join[4].src[1] == 2);
    }
    for (int64_t bad : {INT64_MIN, int64_t{-1}, int64_t{0}, int64_t{2049}, INT64_MAX}) {
        RequireThrows<std::invalid_argument>([&] { lower_ple_gate(bad); });
        RequireThrows<std::invalid_argument>([&] { lower_ple_conv(bad); });
        RequireThrows<std::invalid_argument>([&] { lower_ple_join(bad); });
        RequireThrows<std::invalid_argument>([&] { ple_plane_bytes(bad); });
    }
}
} // namespace

int main() {
    RunTest(prepare, "HIP EP: bounded BF16 projection and F16 tap widening before readiness");
    RunTest(layer, "HIP EP: PLE paired gate, dilated nine-row history and ordered residual");
}
