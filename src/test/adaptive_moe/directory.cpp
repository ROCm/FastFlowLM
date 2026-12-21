/// \file directory.cpp
/// \brief No files, model data or device required. Only the optional oracle
/// mode accepts bytes: exactly two padded headers on standard input.
#include "models/qwen4/adaptive/directory.hpp"
#include "../phi4_core/test_support.hpp"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
using namespace flm::qwen4::adaptive;
constexpr std::array<uint64_t, 2> lengths{15092736096ULL, 11520258240ULL};

void preflight() {
    size_t reads = 0;
    const auto reject_io = [&](size_t, uint64_t, auto) { ++reads; };
    for (size_t i : {0, 1}) {
        auto bad = lengths;
        --bad[i];
        RequireThrows<std::invalid_argument>([&] { GgufDirectory d(bad, reject_io); });
    }
    RequireThrows<std::invalid_argument>([&] {
        GgufDirectory d({lengths[1], lengths[0]}, reject_io);
    });
    std::stop_source stop;
    stop.request_stop();
    RequireContains(RequireThrows<std::runtime_error>([&] {
        GgufDirectory d(lengths, reject_io, stop.get_token());
    }), "cancel");
    TEST_REQUIRE(!reads);
}

void short_read() {
    size_t calls = 0;
    RequireContains(RequireThrows<std::runtime_error>([&] {
        GgufDirectory d(lengths, [&](size_t shard, uint64_t start, std::span<unsigned char> out) {
            TEST_REQUIRE(!shard && !start && out.size() <= 65536);
            ++calls;
            throw std::runtime_error("short header");
        });
    }), "short header");
    TEST_REQUIRE(calls == 1);
    RequireContains(RequireThrows<std::runtime_error>([&] {
        GgufDirectory d(lengths, [](size_t, uint64_t, std::span<unsigned char> out) {
            std::ranges::fill(out, static_cast<unsigned char>(0));
        });
    }), "GGUF");
}

void headers() {
#ifdef _WIN32
    TEST_REQUIRE(_setmode(_fileno(stdin), _O_BINARY) != -1);
#endif
    std::array<uint64_t, 2> next{};
    constexpr std::array<uint64_t, 2> end{11006560, 192};
    const GgufDirectory dir(lengths, [&](size_t shard, uint64_t start, std::span<unsigned char> out) {
        TEST_REQUIRE(shard <= 1 && start == next[shard] && start + out.size() <= end[shard]);
        TEST_REQUIRE(!out.empty() && out.size() <= 65536);
        if (!std::cin.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size())))
            throw std::runtime_error("short header input");
        next[shard] += out.size();
    });
    TEST_REQUIRE(next == end && std::cin.peek() == EOF);
    TEST_REQUIRE(dir.records().size() == 912);
    for (const auto& t : dir.records())
        std::cout << t.name << ' ' << t.type << ' ' << t.ne[0] << ' ' << t.ne[1] << ' '
                  << t.ne[2] << ' ' << t.offset << ' ' << t.bytes << '\n';
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--headers") {
        RunTest(headers, "pinned GGUF directory");
        return 0;
    }
    if (argc != 1) return 2;
    RunTest(preflight, "both shard lengths, order and cancellation checked before any header I/O");
    RunTest(short_read, "abort immediately on a short read or invalid GGUF prefix");
}
