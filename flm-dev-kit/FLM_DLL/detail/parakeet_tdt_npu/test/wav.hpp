// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file wav.hpp
/// \brief Minimal RIFF WAVE reader for the tests: 16-bit PCM or 32-bit float, channels averaged, samples as float in [-1, 1)
///        (PCM / 32768, as soundfile reads them). No resampling: the caller checks the rate.
#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

inline std::vector<float> read_wav(const std::string& path, int* rate = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.size() < 12 || std::memcmp(b.data(), "RIFF", 4) || std::memcmp(b.data() + 8, "WAVE", 4))
        throw std::runtime_error(path + ": not a RIFF WAVE file");
    auto u16 = [&](size_t o) { uint16_t v; std::memcpy(&v, b.data() + o, 2); return v; };
    auto u32 = [&](size_t o) { uint32_t v; std::memcpy(&v, b.data() + o, 4); return v; };
    int fmt = 0, ch = 0, sr = 0, bits = 0;
    size_t o = 12;
    while (o + 8 <= b.size()) {
        const uint32_t sz = u32(o + 4);
        if (!std::memcmp(b.data() + o, "fmt ", 4)) {
            fmt = u16(o + 8);
            ch = u16(o + 10);
            sr = (int)u32(o + 12);
            bits = u16(o + 22);
            if (fmt == 0xFFFE && sz >= 26) fmt = u16(o + 32);   // WAVE_FORMAT_EXTENSIBLE: the sub-format GUID's first 2 bytes
        } else if (!std::memcmp(b.data() + o, "data", 4)) {
            if (!ch) throw std::runtime_error(path + ": data before fmt");
            const size_t bytes = std::min<size_t>(sz, b.size() - o - 8);
            const char* d = b.data() + o + 8;
            std::vector<float> r;
            if (fmt == 1 && bits == 16) {
                const size_t n = bytes / 2 / ch;
                r.resize(n);
                for (size_t i = 0; i < n; i++) {
                    float s = 0;
                    for (int c = 0; c < ch; c++) {
                        int16_t v;
                        std::memcpy(&v, d + (i * ch + c) * 2, 2);
                        s += v / 32768.f;
                    }
                    r[i] = s / ch;
                }
            } else if (fmt == 3 && bits == 32) {
                const size_t n = bytes / 4 / ch;
                r.resize(n);
                for (size_t i = 0; i < n; i++) {
                    float s = 0;
                    for (int c = 0; c < ch; c++) {
                        float v;
                        std::memcpy(&v, d + (i * ch + c) * 4, 4);
                        s += v;
                    }
                    r[i] = s / ch;
                }
            } else {
                throw std::runtime_error(path + ": only 16-bit PCM or 32-bit float WAVE");
            }
            if (rate) *rate = sr;
            return r;
        }
        o += 8 + sz + (sz & 1);
    }
    throw std::runtime_error(path + ": no data chunk");
}
