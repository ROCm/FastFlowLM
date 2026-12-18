/// \file mixer.cpp
/// \brief Inspect the split metadata for Qwen4's residual mixers and output.
#include "models/qwen4/adaptive/hipep_mixer.hpp"
#include "../phi4_core/test_support.hpp"

#include <array>
#include <string_view>

namespace {
using namespace flm::qwen4::adaptive;

void common(const auto& g, int rows, bool head) {
    const auto split = describe_split(g);
    TEST_REQUIRE(split.n_tensors == g.size() && split.tensors == g.data());
    for (size_t i = 0; i < g.size(); ++i) {
        const auto& t = g[i];
        for (int src : t.src) TEST_REQUIRE(src >= -1 && src < static_cast<int>(i));
        TEST_REQUIRE(bool(t.exported) == (head ? i == 16 : i == 14 || i == 17));
        if (t.view_src >= 0) {
            const auto& root = g.at(t.view_src);
            TEST_REQUIRE(root.view_src == -1);
            uint64_t end = t.view_offs + t.nb[0];
            for (int d = 0; d < 4; ++d) end += (t.ne[d] - 1) * t.nb[d];
            TEST_REQUIRE(end <= root.nb[3]);
        }
    }
    TEST_REQUIRE(g[0].ne[0] == 2048 && g[0].ne[1] == 4 && g[0].ne[2] == rows);
    TEST_REQUIRE(std::string_view(g[1].op) == "RMS_NORM" && g[1].src[0] == 0);
    TEST_REQUIRE(std::bit_cast<float>(g[1].op_params[0]) == 1e-6f);
    TEST_REQUIRE(g[2].role == HIPEP_BACKEND_ROLE_WEIGHT && g[2].ne[0] == 2048 && g[2].ne[1] == 4);
    TEST_REQUIRE(g[2].type == 0 && g[2].nb[3] == 32768);
    TEST_REQUIRE(std::string_view(g[3].op) == "MUL" && g[3].src[0] == 1 && g[3].src[1] == 2);
    TEST_REQUIRE(g[4].view_src == 3 && g[4].ne[0] == 8192 && g[4].ne[1] == rows);
    TEST_REQUIRE(g[5].type == 8 && g[5].nb[1] == 8704 && g[5].nb[3] == (head ? 2228224 : 2263040));
    TEST_REQUIRE(g[6].src[0] == 5 && g[6].src[1] == 4 && g[6].ne[0] == (head ? 256 : 260));
    TEST_REQUIRE(g[7].view_src == 6 && g[7].ne[1] == 1 && g[7].ne[2] == rows);
    TEST_REQUIRE(std::string_view(g[8].op) == "SCALE" && g[8].src[0] == 7);
    TEST_REQUIRE(std::bit_cast<float>(g[8].op_params[0]) == 0.25f && !g[8].op_params[1]);
    TEST_REQUIRE(g[9].src[0] == 8 && g[9].src[1] == 8 && g[9].op_params[0] == 0x3f800000);
    TEST_REQUIRE(g[9].ne[0] == (head ? 256 : 260) && g[9].ne[1] == rows);
    TEST_REQUIRE(g[10].view_src == 9 && !g[10].view_offs && g[10].ne[0] == 256);
    TEST_REQUIRE(g[10].nb[1] == (head ? 1024 : 1040));
    TEST_REQUIRE(g[11].type == (head ? 8 : 14) && g[11].nb[3] == (head ? 2228224 : 1720320));
    TEST_REQUIRE(g[12].src[0] == 11 && g[12].src[1] == 10 && g[12].ne[0] == 8192);
    TEST_REQUIRE(g[13].view_src == 12 && g[13].ne[0] == 2048 && g[13].ne[1] == 4 && g[13].ne[2] == rows);
    for (int i : {9, 14}) TEST_REQUIRE(std::string_view(g[i].op) == "DSV4_HC_PRE" && g[i].op_params[1] == 1);
    TEST_REQUIRE(g[14].src[0] == 3 && g[14].src[1] == 13 && std::bit_cast<float>(g[14].op_params[0]) == 0.25f);
    TEST_REQUIRE(g[14].ne[0] == 2048 && g[14].ne[1] == rows);
}

void mixers() {
    for (int rows : {1, 26, 27, 32, 33, 2048}) {
        const auto g = lower_hc_mix(rows);
        common(g, rows, false);
        TEST_REQUIRE(g[15].view_src == 8 && g[15].view_offs == 1024 && g[15].nb[2] == 1040);
        TEST_REQUIRE(g[15].ne[0] == 4 && g[15].ne[2] == rows);
        TEST_REQUIRE(g[16].role == HIPEP_BACKEND_ROLE_INPUT && g[16].ne[0] == 4 && g[16].ne[2] == rows);
        TEST_REQUIRE(std::string_view(g[17].op) == "DSV4_HC_PRE" && g[17].src[0] == 16 && g[17].src[1] == 15);
        TEST_REQUIRE(std::bit_cast<float>(g[17].op_params[0]) == 2.0f && g[17].op_params[1] == 1);
        TEST_REQUIRE(g[17].ne[0] == 4 && g[17].ne[1] == rows);
        const auto post = lower_hc_combine(rows);
        const auto& result = post.back();
        TEST_REQUIRE(std::string_view(result.op) == "DSV4_HC_POST" && result.exported && result.view_src == -1);
        TEST_REQUIRE(result.src[0] == 0 && result.src[1] == 1 && result.src[2] == 2 && result.src[3] == -1);
        TEST_REQUIRE(post[0].nb[3] == g[14].nb[3] && post[1].nb[3] == g[0].nb[3] && post[2].nb[3] == g[17].nb[3]);
        TEST_REQUIRE(result.ne[0] == 2048 && result.ne[1] == 4 && result.ne[2] == rows);
    }
    for (int rows : {-1, 0, 2049}) {
        RequireThrows<std::invalid_argument>([&] { lower_hc_mix(rows); });
        RequireThrows<std::invalid_argument>([&] { lower_hc_combine(rows); });
    }
}

void head() {
    const auto g = lower_output_head();
    common(g, 1, true);
    TEST_REQUIRE(g[15].role == HIPEP_BACKEND_ROLE_WEIGHT && g[15].type == 13);
    TEST_REQUIRE(g[15].ne[0] == 2048 && g[15].ne[1] == 248320 && g[15].nb[3] == 349634560);
    TEST_REQUIRE(std::string_view(g[16].op) == "MUL_MAT" && g[16].src[0] == 15 && g[16].src[1] == 14);
    TEST_REQUIRE(g[16].ne[0] == 248320 && g[16].nb[3] == 993280);
}
} // namespace

int main() {
    RunTest(mixers, "HIP EP: grouped norm, Q8_0 down/inject, Q6_K gate and four residual updates");
    RunTest(head, "HIP EP: last-row mixer without injection and Q5_K vocabulary projection");
}
