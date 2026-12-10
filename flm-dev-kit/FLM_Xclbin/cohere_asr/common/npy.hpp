// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file npy.hpp
/// \brief Minimal reader / writer of C-order little-endian float32 / int32 .npy files, for the tests.
#pragma once
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct npy {
    std::vector<long> shape;
    std::vector<float> data;

    static npy load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path);
        char magic[6];
        f.read(magic, 6);
        unsigned char ver[2];
        f.read((char*)ver, 2);
        uint32_t hl = 0;
        if (ver[0] == 1) {
            uint16_t h;
            f.read((char*)&h, 2);
            hl = h;
        } else {
            f.read((char*)&hl, 4);
        }
        std::string hdr(hl, ' ');
        f.read(&hdr[0], hl);
        if (hdr.find("'<f4'") == std::string::npos || hdr.find("True") != std::string::npos)
            throw std::runtime_error("expect C-order <f4: " + path + " " + hdr);
        npy r;
        size_t i = hdr.find("'shape': (") + 10;
        while (hdr[i] != ')') {
            if (std::isdigit((unsigned char)hdr[i])) {
                long v = 0;
                while (std::isdigit((unsigned char)hdr[i])) v = v * 10 + (hdr[i++] - '0');
                r.shape.push_back(v);
            } else {
                i++;
            }
        }
        size_t n = 1;
        for (auto d : r.shape) n *= (size_t)d;
        r.data.resize(n);
        f.read((char*)r.data.data(), (std::streamsize)(n * 4));
        if (!f) throw std::runtime_error("short read: " + path);
        return r;
    }

    static void save(const std::string& path, const float* data, const std::vector<long>& shape) {
        std::string s = "{'descr': '<f4', 'fortran_order': False, 'shape': (";
        size_t n = 1;
        for (size_t i = 0; i < shape.size(); i++) {
            s += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? "," : "");
            if (i + 1 < shape.size()) s += " ";
            n *= (size_t)shape[i];
        }
        s += "), }";
        while ((10 + s.size() + 1) % 64) s += ' ';
        s += '\n';
        std::ofstream f(path, std::ios::binary);
        f.write("\x93NUMPY\x01\x00", 8);
        const uint16_t hl = (uint16_t)s.size();
        f.write((const char*)&hl, 2);
        f.write(s.data(), (std::streamsize)s.size());
        f.write((const char*)data, (std::streamsize)(n * 4));
    }
};
