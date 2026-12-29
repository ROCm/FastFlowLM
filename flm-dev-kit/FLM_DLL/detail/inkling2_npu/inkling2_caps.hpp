// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_caps.hpp
/// \brief the opt-in ops a verify xclbin's kernel supports, read from the xclbin's key-value metadata (key I2V8_CAPS)
/// \note decode_switches/build.sh stamps USER:I2V8_CAPS = VERIFY_CAPS of the compiled verify_layer glue (xclbinutil
///       --key-value, UUID unchanged). An xclbin without the key, or any parse error, gives caps 0: the host then sends
///       only the ops every verify kernel has (fail closed).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace inkling2_caps {

constexpr uint32_t MIX_NU = 1;   // OP_MIX fl 32: the pre-3 gather streams header word 10 (nu) union slots per half
constexpr uint32_t PLANE4 = 4;   // bit 2: the plane4 128x8 KV format (packed 4-bit planes, rms u16 slots)

// whether a caps value carries an opt-in bit
inline bool has_plane4(uint32_t caps) { return (caps & PLANE4) != 0; }

// axlf layout (xrt/detail/xclbin.h): magic at 0, m_header.m_length at 304, m_header.m_numSections at 448, sections at 456
// (40 B each: kind at 0, offset at 24, size at 32); KEYVALUE_METADATA = 15
constexpr size_t AX_LENGTH = 304, AX_NSEC = 448, AX_SECS = 456, AX_SECSZ = 40;
constexpr uint32_t KIND_KEYVALUE = 15;

inline uint64_t rd(const uint8_t* b, size_t at, int n) {
    uint64_t v = 0;
    for (int i = n - 1; i >= 0; i--) v = v << 8 | b[at + i];
    return v;
}

// the value of key I2V8_CAPS in one key-value section ({"key_values":[{"key":"I2V8_CAPS","value":"1"}]}); false if absent or malformed
inline bool kv_caps(const char* s, size_t n, uint32_t& out) {
    static const char key[] = "\"I2V8_CAPS\"";
    const std::string j(s, n);
    auto ws = [&](size_t i) { while (i < n && (j[i] == ' ' || j[i] == '\t' || j[i] == '\r' || j[i] == '\n')) i++; return i; };
    for (size_t at = j.find(key); at != std::string::npos; at = j.find(key, at + 1)) {
        // a key's value: "key" : "I2V8_CAPS"
        size_t b = at;
        while (b > 0 && (j[b - 1] == ' ' || j[b - 1] == '\t' || j[b - 1] == '\r' || j[b - 1] == '\n')) b--;
        if (b == 0 || j[b - 1] != ':') continue;
        b--;
        while (b > 0 && (j[b - 1] == ' ' || j[b - 1] == '\t' || j[b - 1] == '\r' || j[b - 1] == '\n')) b--;
        if (b < 5 || j.compare(b - 5, 5, "\"key\"") != 0) continue;
        // its object's "value" : "<decimal>"
        const size_t end = j.find('}', at);
        const size_t v = j.find("\"value\"", at);
        if (end == std::string::npos || v == std::string::npos || v > end) return false;
        size_t i = ws(v + 7);
        if (i >= n || j[i] != ':') return false;
        i = ws(i + 1);
        if (i >= n || j[i] != '"') return false;
        uint64_t x = 0;
        int nd = 0;
        for (i++; i < n && j[i] >= '0' && j[i] <= '9' && nd < 10; i++, nd++) x = x * 10 + (uint64_t)(j[i] - '0');
        if (nd == 0 || nd > 9 || i >= n || j[i] != '"') return false;
        out = (uint32_t)x;
        return true;
    }
    return false;
}

// the caps of an xclbin image; 0 (and why) on anything unexpected
inline uint32_t parse(const uint8_t* b, size_t n, const char** why = nullptr) {
    auto fail = [&](const char* w) { if (why) *why = w; return 0u; };
    if (!b || n < AX_SECS) return fail("short file");
    if (std::memcmp(b, "xclbin2\0", 8) != 0) return fail("not an axlf");
    const uint64_t len = rd(b, AX_LENGTH, 8);
    if (len < AX_SECS || len > n) return fail("bad length");
    const uint64_t ns = rd(b, AX_NSEC, 4);
    if (ns == 0 || ns > (len - AX_SECS) / AX_SECSZ) return fail("bad section count");
    for (uint64_t k = 0; k < ns; k++) {
        const size_t h = AX_SECS + (size_t)k * AX_SECSZ;
        if (rd(b, h, 4) != KIND_KEYVALUE) continue;
        const uint64_t off = rd(b, h + 24, 8), sz = rd(b, h + 32, 8);
        if (off > len || sz > len - off) return fail("bad section bounds");
        uint32_t caps = 0;
        if (kv_caps((const char*)b + off, (size_t)sz, caps)) {
            if (why) *why = "ok";
            return caps;
        }
    }
    return fail("no I2V8_CAPS key");
}

inline uint32_t from_file(const std::string& path, const char** why = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { if (why) *why = "cannot open"; return 0; }
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return parse(b.data(), b.size(), why);
}

}   // namespace inkling2_caps
