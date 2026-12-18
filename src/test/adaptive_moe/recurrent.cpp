/// \file recurrent.cpp
/// \brief Inspect the recurrent split and its chunk-local handoff, without HIP.
#include "models/qwen4/adaptive/hipep_recurrent.hpp"
#include "../phi4_core/test_support.hpp"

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
} // namespace

int main() {
    RunTest(recurrence, "HIP EP: tiled GDN inputs, read-only initial state and single terminal state");
}
