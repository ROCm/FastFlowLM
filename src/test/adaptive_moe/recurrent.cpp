/// \file recurrent.cpp
/// \brief Inspect the recurrent split and its chunk-local handoff, without HIP.
#include "models/qwen4/adaptive/hipep_recurrent.hpp"
#include "../phi4_core/test_support.hpp"

#include <cmath>
#include <cstdint>
#include <string_view>

namespace {
using namespace flm::qwen4::adaptive;

void recurrence() {
    for (int rows : {1, 26, 27, 32, 33, 2048}) {
        const auto g = lower_gdn(rows);
        const auto split = describe_split(g);
        TEST_REQUIRE(split.n_tensors == 7 && split.tensors == g.data());
        const int64_t shape[][3] = {{128, 16, rows}, {128, 16, rows}, {128, 32, rows},
                                     {1, 32, rows}, {1, 32, rows}, {128, 128, 32}, {4096, rows + 128, 1}};
        for (int i = 0; i < 7; ++i) {
            const auto& t = g[i];
            TEST_REQUIRE(t.type == 0 && t.nb[0] == 4 && t.ne[3] == 1);
            TEST_REQUIRE(t.view_src == -1 && !t.view_offs);
            TEST_REQUIRE(bool(t.exported) == (i == 6) && bool(t.in_split) == (i == 6));
            for (int d = 0; d < 3; ++d) {
                TEST_REQUIRE(t.ne[d] == shape[i][d]);
                TEST_REQUIRE(t.nb[d + 1] == t.nb[d] * t.ne[d]);
            }
            for (int j = 0; j < 10; ++j) TEST_REQUIRE(t.src[j] == (i == 6 && j < 6 ? j : -1));
        }
        TEST_REQUIRE(std::string_view(g[3].name) == "log_decay" && std::string_view(g[4].name) == "beta");
        TEST_REQUIRE(g[5].role == HIPEP_BACKEND_ROLE_KV_CACHE && g[5].flags == 0);
        TEST_REQUIRE(std::string_view(g[6].op) == "GATED_DELTA_NET" && g[6].flags == 18);
        TEST_REQUIRE(gdn_state_offset(rows) == g[2].nb[3]);
        TEST_REQUIRE(gdn_state_offset(rows) + g[5].nb[3] == g[6].nb[3]);
        TEST_REQUIRE(g[5].nb[3] == 2097152);
    }
    for (int64_t rows : {INT64_MIN, int64_t{-1}, int64_t{0}, int64_t{2049}, INT64_MAX}) {
        RequireThrows<std::invalid_argument>([&] { lower_gdn(rows); });
        RequireThrows<std::invalid_argument>([&] { gdn_state_offset(rows); });
    }
}

void block() {
    for (float x : gdn_l2_scale) TEST_REQUIRE(x == 1.0f / std::sqrt(128.0f));
    TEST_REQUIRE(gdn_l2_scale.size() == 128);
    const auto inspect = [](const auto& g) {
        for (size_t i = 0; i < g.size(); ++i) {
            const auto& t = g[i];
            TEST_REQUIRE(bool(t.exported) == (i + 1 == g.size()));
            for (int src : t.src) TEST_REQUIRE(src >= -1 && src < static_cast<int>(i));
            if (t.view_src == -1) continue;
            const auto& root = g.at(t.view_src);
            uint64_t end = t.view_offs + t.nb[0];
            for (int d = 0; d < 4; ++d) end += (t.ne[d] - 1) * t.nb[d];
            TEST_REQUIRE(end <= root.nb[3] && root.view_src == -1);
        }
    };
    for (int rows : {1, 26, 27, 32, 33, 2048}) {
        const auto conv = lower_gdn_conv(rows);
        const auto g = lower_gdn_update(rows);
        const auto post = lower_gdn_output(rows);
        inspect(conv);
        inspect(g);
        inspect(post);
        TEST_REQUIRE(conv[0].type == 12 && conv[0].nb[0] == 144 && conv[0].nb[1] == 1152);
        TEST_REQUIRE(conv[0].nb[3] == gdn_z_offset && gdn_z_offset == 9437184);
        TEST_REQUIRE(conv[2].ne[0] == 8192 && conv[2].ne[1] == rows && conv[2].src[0] == 0);
        TEST_REQUIRE(conv[3].ne[0] == 4 && conv[3].ne[1] == 8192 && conv[3].type == 0);
        TEST_REQUIRE(conv[4].role == HIPEP_BACKEND_ROLE_KV_CACHE && conv[4].nb[3] == 98304);
        TEST_REQUIRE(std::string_view(conv[5].op) == "HIPEP_CAUSAL_CONV_SILU" && conv[5].op_params[0] == 1);
        TEST_REQUIRE(conv[5].src[0] == 2 && conv[5].src[1] == 3 && conv[5].src[2] == 4);
        TEST_REQUIRE(conv[5].nb[3] == g[0].nb[3] + conv[4].nb[3]);
        TEST_REQUIRE(g[0].nb[3] == conv[2].nb[3] && g[0].nb[3] == gdn_conv_state_offset(rows));
        for (int i : {1, 7, 12}) {
            TEST_REQUIRE(g[i].view_src == 0 && g[i].view_offs == (i == 1 ? 0 : i == 7 ? 8192 : 16384));
            TEST_REQUIRE(g[i].nb[1] == 32768 && g[i].ne[0] == (i == 12 ? 4096 : 2048));
            TEST_REQUIRE(g[i + 1].src[0] == i && std::bit_cast<float>(g[i + 1].op_params[0]) == 1.0f);
            TEST_REQUIRE(g[i + 2].ne[0] == 128 && g[i + 2].ne[2] == rows);
        }
        TEST_REQUIRE(g[5].ne[0] == 128 && g[5].role == HIPEP_BACKEND_ROLE_WEIGHT);
        for (int i : {4, 10}) {
            TEST_REQUIRE(std::bit_cast<float>(g[i].op_params[0]) == 1e-6f / 128);
            TEST_REQUIRE(g[i].ne[1] == 16 && g[i == 4 ? 6 : 11].src[1] == 5);
        }
        TEST_REQUIRE(g[15].type == 8 && g[15].ne[1] == 64 && g[15].nb[3] == 139264);
        TEST_REQUIRE(g[18].view_src == 17 && !g[18].view_offs && g[18].nb[1] == 256);
        TEST_REQUIRE(g[21].role == HIPEP_BACKEND_ROLE_INPUT && g[21].ne[0] == 32 && g[21].ne[2] == rows);
        TEST_REQUIRE(g[22].src[0] == 21 && g[22].src[1] == 20 && g[22].op_params[1] == 1);
        TEST_REQUIRE(g[24].view_src == 17 && g[24].view_offs == 128 && g[24].nb[1] == 256);
        TEST_REQUIRE(std::string_view(g[26].op) == "ADD" && g[26].src[0] == 24 && g[26].src[1] == 25);
        TEST_REQUIRE(std::string_view(g[27].op) == "HIPEP_SOFTPLUS" && g[27].src[0] == 26);
        TEST_REQUIRE(std::string_view(g[29].op) == "MUL" && g[29].src[0] == 27 && g[29].src[1] == 28);
        const auto delta = lower_gdn(rows);
        constexpr int sources[] = {6, 11, 14, 30, 23, 31};
        for (int i = 0; i < 6; ++i) {
            TEST_REQUIRE(g.back().src[i] == sources[i]);
            for (int d = 0; d < 4; ++d) TEST_REQUIRE(g[sources[i]].ne[d] == delta[i].ne[d]);
        }
        TEST_REQUIRE(g[31].role == HIPEP_BACKEND_ROLE_KV_CACHE && g.back().nb[3] == delta.back().nb[3]);
        TEST_REQUIRE(post[0].type == 12 && post[0].nb[1] == 1152 && post[0].nb[3] == 4718592);
        TEST_REQUIRE(post[4].ne[0] == 128 && post[4].ne[1] == 32 && post[4].nb[3] == gdn_state_offset(rows));
        TEST_REQUIRE(std::bit_cast<float>(post[5].op_params[0]) == 1e-6f && post[6].ne[0] == 128);
        TEST_REQUIRE(post[9].src[0] == 8 && post[9].src[1] == 3 && post[9].op_params[1] == 1);
        TEST_REQUIRE(post[10].type == 14 && post[10].nb[3] == 6881280);
        TEST_REQUIRE(post[11].ne[0] == 2048 && post[11].ne[1] == rows && post[11].src[1] == 9);
    }
    for (int rows : {-1, 0, 2049}) {
        RequireThrows<std::invalid_argument>([&] { lower_gdn_conv(rows); });
        RequireThrows<std::invalid_argument>([&] { lower_gdn_update(rows); });
        RequireThrows<std::invalid_argument>([&] { lower_gdn_output(rows); });
        RequireThrows<std::invalid_argument>([&] { gdn_conv_state_offset(rows); });
    }
}
} // namespace

int main() {
    RunTest(recurrence, "HIP EP: tiled GDN inputs, read-only initial state and single terminal state");
    RunTest(block, "HIP EP: Q4_K QKV/Z, causal carry, L2, log decay, sigmoid beta and Q6_K readout");
}
