/// \file header_input.hpp
/// \brief Optional stdin fixture. Never receive a path or open a real shard.
#pragma once

#include "models/qwen4/adaptive/directory.hpp"
#include "../phi4_core/test_support.hpp"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace header_input {
constexpr std::array<uint64_t, 2> lengths{15092736096ULL, 11520258240ULL};

inline auto read() {
#ifdef _WIN32
    TEST_REQUIRE(_setmode(_fileno(stdin), _O_BINARY) != -1);
#endif
    std::array<uint64_t, 2> next{};
    constexpr std::array<uint64_t, 2> end{11006560, 192};
    flm::qwen4::adaptive::GgufDirectory dir(lengths, [&](size_t shard, uint64_t start,
                                                       std::span<unsigned char> out) {
        TEST_REQUIRE(shard <= 1 && start == next[shard] && start + out.size() <= end[shard]);
        TEST_REQUIRE(!out.empty() && out.size() <= 65536);
        if (!std::cin.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size())))
            throw std::runtime_error("short header input");
        next[shard] += out.size();
    });
    TEST_REQUIRE(next == end && std::cin.peek() == EOF);
    TEST_REQUIRE(dir.records().size() == 912);
    return dir;
}
} // namespace header_input
