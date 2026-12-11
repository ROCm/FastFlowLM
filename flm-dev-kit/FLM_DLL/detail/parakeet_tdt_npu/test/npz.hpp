// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file npz.hpp
/// \brief numpy .npz for the tests: read the arrays of an uncompressed archive (np.savez) and write one (stored entries,
///        no zip64). Little-endian, C order; dtypes <f4, <i4, <i8.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace npz {

struct array {
    std::string dtype;   ///< "<f4", "<i4" or "<i8"
    std::vector<int64_t> shape;
    std::vector<char> data;
    size_t size() const {
        size_t n = 1;
        for (auto d : shape) n *= (size_t)d;
        return n;
    }
    template <class T>
    std::vector<T> as() const {
        std::vector<T> r(size());
        if (dtype == "<f4") {
            const float* p = (const float*)data.data();
            for (size_t i = 0; i < r.size(); i++) r[i] = (T)p[i];
        } else if (dtype == "<i4") {
            const int32_t* p = (const int32_t*)data.data();
            for (size_t i = 0; i < r.size(); i++) r[i] = (T)p[i];
        } else if (dtype == "<i8") {
            const int64_t* p = (const int64_t*)data.data();
            for (size_t i = 0; i < r.size(); i++) r[i] = (T)p[i];
        } else {
            throw std::runtime_error("npz: dtype " + dtype);
        }
        return r;
    }
};

inline array parse_npy(const char* p, size_t n) {
    if (n < 10 || std::memcmp(p, "\x93NUMPY", 6)) throw std::runtime_error("npz: not an .npy entry");
    const int major = (unsigned char)p[6];
    size_t hl, off;
    if (major == 1) {
        hl = (unsigned char)p[8] | ((size_t)(unsigned char)p[9] << 8);
        off = 10;
    } else {
        uint32_t v;
        std::memcpy(&v, p + 8, 4);
        hl = v;
        off = 12;
    }
    const std::string h(p + off, hl);
    array a;
    const size_t d = h.find("'descr':");
    const size_t q1 = h.find('\'', d + 8), q2 = h.find('\'', q1 + 1);
    a.dtype = h.substr(q1 + 1, q2 - q1 - 1);
    if (h.find("'fortran_order': True") != std::string::npos) throw std::runtime_error("npz: fortran order");
    const size_t s0 = h.find('(', h.find("'shape':")), s1 = h.find(')', s0);
    const std::string sh = h.substr(s0 + 1, s1 - s0 - 1);
    size_t i = 0;
    while (i < sh.size()) {
        while (i < sh.size() && (sh[i] == ' ' || sh[i] == ',')) i++;
        if (i >= sh.size()) break;
        a.shape.push_back(std::stoll(sh.substr(i)));
        while (i < sh.size() && sh[i] != ',') i++;
    }
    const size_t esize = a.dtype == "<i8" ? 8 : 4;
    const size_t bytes = a.size() * esize;
    if (off + hl + bytes > n) throw std::runtime_error("npz: truncated entry");
    a.data.assign(p + off + hl, p + off + hl + bytes);
    return a;
}

/// all arrays of an .npz, by name without ".npy"
inline std::map<std::string, array> load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("npz: cannot open " + path);
    const std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto u16 = [&](size_t o) { uint16_t v; std::memcpy(&v, b.data() + o, 2); return (size_t)v; };
    auto u32 = [&](size_t o) { uint32_t v; std::memcpy(&v, b.data() + o, 4); return (size_t)v; };
    auto u64 = [&](size_t o) { uint64_t v; std::memcpy(&v, b.data() + o, 8); return (size_t)v; };
    size_t eocd = std::string::npos;
    for (size_t o = b.size() >= 22 ? b.size() - 22 : 0;; o--) {
        if (u32(o) == 0x06054b50) {
            eocd = o;
            break;
        }
        if (o == 0) break;
    }
    if (eocd == std::string::npos) throw std::runtime_error("npz: no end of central directory in " + path);
    size_t entries = u16(eocd + 10), cd = u32(eocd + 16);
    if (cd == 0xFFFFFFFF || entries == 0xFFFF) {   // zip64 end record
        const size_t loc = eocd - 20;
        if (u32(loc) != 0x07064b50) throw std::runtime_error("npz: bad zip64 locator");
        const size_t z = u64(loc + 8);
        entries = u64(z + 32);
        cd = u64(z + 48);
    }
    std::map<std::string, array> out;
    size_t o = cd;
    for (size_t e = 0; e < entries; e++) {
        if (u32(o) != 0x02014b50) throw std::runtime_error("npz: bad central directory");
        if (u16(o + 10) != 0) throw std::runtime_error("npz: compressed entries are not supported");
        size_t csize = u32(o + 20), lho = u32(o + 42);
        const size_t nl = u16(o + 28), xl = u16(o + 30), cl = u16(o + 32);
        std::string name(b.data() + o + 46, nl);
        for (size_t x = o + 46 + nl; x + 4 <= o + 46 + nl + xl;) {   // zip64 extra: the fields that are 0xFFFFFFFF, in order
            const size_t id = u16(x), len = u16(x + 2);
            if (id == 1) {
                size_t p = x + 4;
                if (u32(o + 24) == 0xFFFFFFFF) p += 8;
                if (csize == 0xFFFFFFFF) { csize = u64(p); p += 8; }
                if (lho == 0xFFFFFFFF) lho = u64(p);
            }
            x += 4 + len;
        }
        const size_t data = lho + 30 + u16(lho + 26) + u16(lho + 28);
        if (name.size() > 4 && name.compare(name.size() - 4, 4, ".npy") == 0) name.resize(name.size() - 4);
        out[name] = parse_npy(b.data() + data, csize);
        o += 46 + nl + xl + cl;
    }
    return out;
}

/// an .npz writer: add arrays, then write()
class writer {
public:
    template <class T>
    void add(const std::string& name, const std::vector<int64_t>& shape, const T* p) {
        const char* dt = std::is_same<T, float>::value ? "<f4" : std::is_same<T, int32_t>::value ? "<i4" : "<i8";
        static_assert(std::is_same<T, float>::value || std::is_same<T, int32_t>::value || std::is_same<T, int64_t>::value, "dtype");
        std::string sh = "(";
        size_t n = 1;
        for (size_t i = 0; i < shape.size(); i++) {
            sh += std::to_string(shape[i]) + (shape.size() == 1 ? "," : i + 1 < shape.size() ? ", " : "");
            n *= (size_t)shape[i];
        }
        sh += ")";
        std::string h = std::string("{'descr': '") + dt + "', 'fortran_order': False, 'shape': " + sh + ", }";
        while ((10 + h.size() + 1) % 64) h += ' ';
        h += '\n';
        std::vector<char> e(10 + h.size() + n * sizeof(T));
        std::memcpy(e.data(), "\x93NUMPY\x01\x00", 8);
        e[8] = (char)(h.size() & 0xff);
        e[9] = (char)(h.size() >> 8);
        std::memcpy(e.data() + 10, h.data(), h.size());
        if (n) std::memcpy(e.data() + 10 + h.size(), p, n * sizeof(T));
        entries_.push_back({name + ".npy", std::move(e)});
    }
    void write(const std::string& path) const {
        std::vector<char> out, cd;
        auto put16 = [](std::vector<char>& v, uint32_t x) { v.push_back((char)(x & 0xff)); v.push_back((char)((x >> 8) & 0xff)); };
        auto put32 = [&](std::vector<char>& v, uint32_t x) { put16(v, x & 0xffff); put16(v, x >> 16); };
        for (const auto& [name, data] : entries_) {
            const uint32_t crc = crc32(data), off = (uint32_t)out.size();
            if (out.size() + data.size() > 0xF0000000u) throw std::runtime_error("npz: too large");
            put32(out, 0x04034b50); put16(out, 20); put16(out, 0); put16(out, 0); put16(out, 0); put16(out, 0x21);
            put32(out, crc); put32(out, (uint32_t)data.size()); put32(out, (uint32_t)data.size());
            put16(out, (uint32_t)name.size()); put16(out, 0);
            out.insert(out.end(), name.begin(), name.end());
            out.insert(out.end(), data.begin(), data.end());
            put32(cd, 0x02014b50); put16(cd, 20); put16(cd, 20); put16(cd, 0); put16(cd, 0); put16(cd, 0); put16(cd, 0x21);
            put32(cd, crc); put32(cd, (uint32_t)data.size()); put32(cd, (uint32_t)data.size());
            put16(cd, (uint32_t)name.size()); put16(cd, 0); put16(cd, 0); put16(cd, 0); put16(cd, 0); put32(cd, 0); put32(cd, off);
            cd.insert(cd.end(), name.begin(), name.end());
        }
        const uint32_t cd_off = (uint32_t)out.size();
        out.insert(out.end(), cd.begin(), cd.end());
        put32(out, 0x06054b50); put16(out, 0); put16(out, 0); put16(out, (uint32_t)entries_.size()); put16(out, (uint32_t)entries_.size());
        put32(out, (uint32_t)cd.size()); put32(out, cd_off); put16(out, 0);
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("npz: cannot write " + path);
        f.write(out.data(), (std::streamsize)out.size());
    }

private:
    static uint32_t crc32(const std::vector<char>& d) {
        static uint32_t table[256];
        static bool init = false;
        if (!init) {
            for (uint32_t i = 0; i < 256; i++) {
                uint32_t c = i;
                for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
                table[i] = c;
            }
            init = true;
        }
        uint32_t c = 0xFFFFFFFFu;
        for (char ch : d) c = table[(c ^ (unsigned char)ch) & 0xff] ^ (c >> 8);
        return c ^ 0xFFFFFFFFu;
    }
    std::vector<std::pair<std::string, std::vector<char>>> entries_;
};

}  // namespace npz
