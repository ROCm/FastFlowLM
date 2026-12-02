// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_caps_test.cpp
/// \brief host-only checks of the verify kernel capability detection (inkling2_caps.hpp), no NPU
///
/// Usage: inkling2_caps_test [XCLBIN=EXPECTED ...]
///   Synthetic axlf images (stamped, unstamped, malformed, truncated, byte flips) must give the expected caps, every
///   malformed one 0; then each XCLBIN file must read as EXPECTED. Exit status 1 on any mismatch.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../inkling2_caps.hpp"

#if __has_include(<xrt/detail/xclbin.h>)
#include <cstddef>
#include <xrt/detail/xclbin.h>
static_assert(offsetof(axlf, m_header) + offsetof(axlf_header, m_length) == inkling2_caps::AX_LENGTH);
static_assert(offsetof(axlf, m_header) + offsetof(axlf_header, m_numSections) == inkling2_caps::AX_NSEC);
static_assert(offsetof(axlf, m_sections) == inkling2_caps::AX_SECS);
static_assert(sizeof(axlf_section_header) == inkling2_caps::AX_SECSZ);
static_assert(offsetof(axlf_section_header, m_sectionOffset) == 24 && offsetof(axlf_section_header, m_sectionSize) == 32);
static_assert(KEYVALUE_METADATA == inkling2_caps::KIND_KEYVALUE);
#endif

namespace {

int fails = 0;

void wr(std::vector<uint8_t>& b, size_t at, uint64_t v, int n) { for (int i = 0; i < n; i++) b[at + i] = (uint8_t)(v >> (8 * i)); }

// an axlf image with one section per (kind, payload)
std::vector<uint8_t> image(const std::vector<std::pair<uint32_t, std::string>>& secs) {
    size_t at = inkling2_caps::AX_SECS + secs.size() * inkling2_caps::AX_SECSZ;
    std::vector<uint8_t> b(at, 0);
    memcpy(b.data(), "xclbin2\0", 8);
    wr(b, inkling2_caps::AX_NSEC, secs.size(), 4);
    for (size_t k = 0; k < secs.size(); k++) {
        const size_t h = inkling2_caps::AX_SECS + k * inkling2_caps::AX_SECSZ;
        wr(b, h, secs[k].first, 4);
        wr(b, h + 24, b.size(), 8);
        wr(b, h + 32, secs[k].second.size(), 8);
        b.insert(b.end(), secs[k].second.begin(), secs[k].second.end());
    }
    wr(b, inkling2_caps::AX_LENGTH, b.size(), 8);
    return b;
}

void expect(const char* name, const std::vector<uint8_t>& b, uint32_t want) {
    const char* why = "";
    const uint32_t got = inkling2_caps::parse(b.data(), b.size(), &why);
    if (got != want) fails++;
    printf("%-44s caps %u (%s)%s\n", name, got, why, got == want ? "" : "  <-- FAIL");
}

std::string kv(const std::string& body) { return "{\"key_values\":[" + body + "]}\n"; }

}   // namespace

int main(int argc, char** argv) {
    const std::string topo(88, '\0'), part(4096, 'p');
    const std::string stamped = kv("{\"key\":\"I2V8_CAPS\",\"value\":\"1\"}");
    const auto good = image({{6, topo}, {32, part}, {15, stamped}});

    expect("stamped (xclbinutil layout)", good, 1);
    expect("caps 3", image({{6, topo}, {15, kv("{\"key\":\"I2V8_CAPS\",\"value\":\"3\"}")}}), 3);
    expect("caps 0 stamped", image({{15, kv("{\"key\":\"I2V8_CAPS\",\"value\":\"0\"}")}}), 0);
    expect("spaces / newlines", image({{15, "{ \"key_values\" : [ {\n  \"key\" : \"I2V8_CAPS\" ,\n  \"value\" : \"1\"\n } ] }"}}), 1);
    expect("second key", image({{15, kv("{\"key\":\"OTHER\",\"value\":\"7\"},{\"key\":\"I2V8_CAPS\",\"value\":\"1\"}")}}), 1);
    expect("second key-value section", image({{15, kv("{\"key\":\"OTHER\",\"value\":\"7\"}")}, {15, stamped}}), 1);
    expect("unstamped (no key-value section)", image({{6, topo}, {32, part}}), 0);
    expect("other key only", image({{15, kv("{\"key\":\"OTHER\",\"value\":\"1\"}")}}), 0);
    expect("key name as another key's value", image({{15, kv("{\"key\":\"OTHER\",\"value\":\"I2V8_CAPS\"}")}}), 0);
    expect("key name in another section kind", image({{6, stamped}}), 0);
    expect("value not a number", image({{15, kv("{\"key\":\"I2V8_CAPS\",\"value\":\"x\"}")}}), 0);
    expect("value empty", image({{15, kv("{\"key\":\"I2V8_CAPS\",\"value\":\"\"}")}}), 0);
    expect("value 1x", image({{15, kv("{\"key\":\"I2V8_CAPS\",\"value\":\"1x\"}")}}), 0);
    expect("value too long", image({{15, kv("{\"key\":\"I2V8_CAPS\",\"value\":\"1234567890\"}")}}), 0);
    expect("value unquoted", image({{15, kv("{\"key\":\"I2V8_CAPS\",\"value\":1}")}}), 0);
    expect("value missing", image({{15, kv("{\"key\":\"I2V8_CAPS\"}")}}), 0);
    expect("value in the next object only", image({{15, kv("{\"key\":\"I2V8_CAPS\"},{\"key\":\"A\",\"value\":\"1\"}")}}), 0);
    expect("section cut mid value", image({{15, "{\"key_values\":[{\"key\":\"I2V8_CAPS\",\"value\":\"1"}}), 0);
    {
        auto b = good; b[0] = 'X';
        expect("bad magic", b, 0);
    }
    {
        auto b = good; wr(b, inkling2_caps::AX_LENGTH, b.size() + 1, 8);
        expect("m_length past the file", b, 0);
    }
    {
        auto b = good; wr(b, inkling2_caps::AX_NSEC, 0, 4);
        expect("0 sections", b, 0);
    }
    {
        auto b = good; wr(b, inkling2_caps::AX_NSEC, 0xffffffffu, 4);
        expect("section count 2^32-1", b, 0);
    }
    {
        auto b = good; wr(b, inkling2_caps::AX_SECS + 2 * inkling2_caps::AX_SECSZ + 24, b.size() - 10, 8);
        expect("key-value section past the end", b, 0);
    }
    {
        auto b = good; wr(b, inkling2_caps::AX_SECS + 2 * inkling2_caps::AX_SECSZ + 32, ~0ull, 8);
        expect("key-value size 2^64-1 (overflow)", b, 0);
    }
    expect("empty", {}, 0);
    expect("header only", std::vector<uint8_t>(good.begin(), good.begin() + inkling2_caps::AX_SECS - 1), 0);
    if (inkling2_caps::parse(nullptr, 100) != 0) { fails++; printf("null image  <-- FAIL\n"); }

    // every proper prefix of the stamped image (a truncated file) reads 0
    int bad = 0;
    for (size_t n = 0; n < good.size(); n++) bad += inkling2_caps::parse(good.data(), n) != 0;
    printf("%-44s %d of %zu nonzero%s\n", "truncations", bad, good.size(), bad ? "  <-- FAIL" : "");
    fails += bad != 0;
    // random byte flips: no crash (run under the sanitizers), result 0 or 1 unless the flip hit the value digit
    std::mt19937 rng(1176);
    const size_t vat = good.size() - stamped.size() + stamped.find("\"1\"") + 1;   // the digit of "value":"1"
    int odd = 0;
    for (int it = 0; it < 200000; it++) {
        auto b = good;
        const int nf = 1 + (int)(rng() % 4);
        bool hit = false;
        for (int f = 0; f < nf; f++) {
            const size_t at = rng() % b.size();
            hit |= at == vat;
            b[at] ^= (uint8_t)(1 + rng() % 255);
        }
        const uint32_t c = inkling2_caps::parse(b.data(), b.size());
        odd += !hit && c != 0 && c != 1;
    }
    printf("%-44s %d unexpected%s\n", "200000 random byte flips", odd, odd ? "  <-- FAIL" : "");
    fails += odd != 0;

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const size_t eq = a.rfind('=');
        if (eq == std::string::npos) { fprintf(stderr, "argument %s: want FILE=EXPECTED\n", argv[i]); return 2; }
        const char* why = "";
        const uint32_t want = (uint32_t)strtoul(a.c_str() + eq + 1, nullptr, 10), got = inkling2_caps::from_file(a.substr(0, eq), &why);
        if (got != want) fails++;
        printf("%s: caps %u (%s), expected %u%s\n", a.substr(0, eq).c_str(), got, why, want, got == want ? "" : "  <-- FAIL");
    }
    printf("%s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
