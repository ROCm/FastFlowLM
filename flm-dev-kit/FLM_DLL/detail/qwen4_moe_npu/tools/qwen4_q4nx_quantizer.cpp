// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
/// \file tools/qwen4_q4nx_quantizer.cpp
/// \brief Fast streaming AVX-512 offline pre-quantizer for `qwen4exp` `.q4nx` checkpoints.
///
/// Pre-quantizes routed MoE expert tensors into `Q3_A32_256` (3.625 bpw) and/or `Q2_A32_256` (2.625 bpw,
/// MSE-ALS group-32) with optional per-expert importance calibration (llama.cpp GGUF imatrix `*.in_sum2` /
/// `*.counts`, or FLM `IMT2`/`IMTX`), streaming all dense `Q8_0` tensors and metadata from the base
/// `model.q4nx` byte-for-byte.
///
/// Expert weights can be sourced directly from:
///   - `--iq-gguf <file_or_dir>`          (pre-quantized IQ1_S/IQ1_M/IQ2_*/IQ3_* GGUF, e.g. GSQ-RCO — lossless raw copy)
///   - `--bf16-gguf <file_or_dir>`        (BF16/F16/F32 GGUF, single or sharded — avoids Q4_K double-quant)
///   - `--bf16-safetensors <file_or_dir>` (BF16/F16/F32 HF safetensors, single or sharded)
///   - default: Q4_K experts inside `--in <model.q4nx>`

#include "qwen4_moe_vnni.hpp"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <regex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fs = std::filesystem;

namespace {

// ============================================================================
// Scalar float decoding & bit-level IEEE-754 helpers (safe under -ffast-math / /fp:fast)
// ============================================================================
inline bool is_finite_f32(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return (bits & 0x7F800000u) != 0x7F800000u;
}

inline bool is_finite_f64(double d) {
    uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    return (bits & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

enum class FloatDtype : uint8_t { F32 = 0, F16 = 1, BF16 = 2 };

inline size_t dtype_elem_bytes(FloatDtype dt) {
    return (dt == FloatDtype::F32) ? 4u : 2u;
}

inline void decode_row_to_f32(float* dst, const uint8_t* src, size_t count, FloatDtype dt) {
    if (dt == FloatDtype::BF16) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, src + i * 2, sizeof(b));
            dst[i] = q4m::vnni::bf16_to_f32(b);
        }
    } else if (dt == FloatDtype::F16) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, src + i * 2, sizeof(h));
            dst[i] = f16_to_f32(h);
        }
    } else {
        std::memcpy(dst, src, count * sizeof(float));
    }
}

inline bool read_exact(std::ifstream& ifs, void* dst, uint64_t nbytes) {
    constexpr uint64_t CHUNK = 64ull << 20;
    char* p = static_cast<char*>(dst);
    uint64_t rem = nbytes;
    while (rem > 0) {
        const uint64_t n = std::min(rem, CHUNK);
        ifs.read(p, static_cast<std::streamsize>(n));
        if (!ifs) return false;
        p += n;
        rem -= n;
    }
    return true;
}

inline bool write_exact(std::ofstream& ofs, const void* src, uint64_t nbytes) {
    constexpr uint64_t CHUNK = 64ull << 20;
    const char* p = static_cast<const char*>(src);
    uint64_t rem = nbytes;
    while (rem > 0) {
        const uint64_t n = std::min(rem, CHUNK);
        ofs.write(p, static_cast<std::streamsize>(n));
        if (!ofs) return false;
        p += n;
        rem -= n;
    }
    return true;
}

inline bool parse_u64_json(const nlohmann::json& j, uint64_t& out) {
    if (j.is_number_unsigned()) {
        out = j.get<uint64_t>();
        return true;
    }
    if (j.is_number_integer()) {
        const int64_t v = j.get<int64_t>();
        if (v < 0) return false;
        out = static_cast<uint64_t>(v);
        return true;
    }
    return false;
}

// ============================================================================
// Self-contained FIPS 180-4 SHA-256 (for imatrix traceability metadata)
// ============================================================================
struct Sha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t total_bits = 0;
    uint8_t buf[64] = {};
    size_t buf_len = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t* data, size_t len) {
        total_bits += static_cast<uint64_t>(len) * 8ull;
        size_t off = 0;
        if (buf_len > 0) {
            const size_t take = std::min(len, 64u - buf_len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            off += take;
            if (buf_len == 64) { compress(buf); buf_len = 0; }
        }
        while (off + 64 <= len) {
            compress(data + off);
            off += 64;
        }
        if (off < len) {
            buf_len = len - off;
            std::memcpy(buf, data + off, buf_len);
        }
    }

    std::string final_hex() {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) buf[56 + i] = static_cast<uint8_t>(total_bits >> (56 - i * 8));
        compress(buf);
        static constexpr char HEX[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) out[i * 8 + j] = HEX[(state[i] >> (28 - j * 4)) & 0xFu];
        }
        return out;
    }
};

bool sha256_file(const fs::path& path, std::string& hex_out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { err = "cannot open file for sha256: " + path.string(); return false; }
    std::vector<uint8_t> buf(4ull << 20);
    Sha256 h;
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = ifs.gcount();
        if (got > 0) h.update(buf.data(), static_cast<size_t>(got));
    }
    if (ifs.bad()) { err = "read error while hashing: " + path.string(); return false; }
    hex_out = h.final_hex();
    return true;
}

std::string join_basenames(const std::vector<fs::path>& paths) {
    std::string out;
    for (size_t i = 0; i < paths.size(); ++i) {
        if (i > 0) out += ",";
        out += paths[i].filename().string();
    }
    return out;
}

// ============================================================================
// Minimal GGUF v2/v3 parser (supports both BF16 weights and llama.cpp imatrix)
// ============================================================================
constexpr uint32_t GGML_TYPE_F32  = 0;
constexpr uint32_t GGML_TYPE_F16  = 1;
constexpr uint32_t GGML_TYPE_BF16 = 30;

struct GgufTensor {
    fs::path file_path;
    std::string name;
    std::vector<uint64_t> ne;  // GGUF order: ne[0] = fastest-varying (cols)
    uint32_t type = 0;
    uint64_t abs_offset = 0;   // absolute byte offset in file_path
    uint64_t file_size = 0;

    bool checked_numel(uint64_t& out) const {
        if (ne.empty()) return false;
        uint64_t n = 1;
        for (uint64_t d : ne) {
            if (d == 0 || n > (UINT64_MAX / d)) return false;
            n *= d;
        }
        out = n;
        return true;
    }
};

template <typename T>
bool read_pod(std::ifstream& ifs, T& out) {
    ifs.read(reinterpret_cast<char*>(&out), sizeof(T));
    return static_cast<bool>(ifs);
}

bool read_gguf_string(std::ifstream& ifs, uint64_t file_size, std::string& out) {
    uint64_t len = 0;
    if (!read_pod(ifs, len) || len > (64ull << 20)) return false;
    const std::streampos pos = ifs.tellg();
    if (pos < 0 || static_cast<uint64_t>(pos) > file_size || len > file_size - static_cast<uint64_t>(pos)) return false;
    out.resize(static_cast<size_t>(len));
    if (len > 0) ifs.read(out.data(), static_cast<std::streamsize>(len));
    return static_cast<bool>(ifs);
}

bool skip_gguf_value(std::ifstream& ifs, uint64_t file_size, uint32_t vtype, int depth = 0) {
    if (depth > 16) return false;
    auto skip_n = [&](uint64_t n) -> bool {
        const std::streampos pos = ifs.tellg();
        if (pos < 0) return false;
        const uint64_t cur = static_cast<uint64_t>(pos);
        if (cur > file_size || n > file_size - cur) return false;
        if (cur + n > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) return false;
        ifs.seekg(static_cast<std::streamoff>(cur + n), std::ios::beg);
        return static_cast<bool>(ifs);
    };
    switch (vtype) {
        case 0: case 1: case 7: return skip_n(1);   // UINT8, INT8, BOOL
        case 2: case 3:         return skip_n(2);   // UINT16, INT16
        case 4: case 5: case 6: return skip_n(4);   // UINT32, INT32, FLOAT32
        case 10: case 11: case 12: return skip_n(8); // UINT64, INT64, FLOAT64
        case 8: { std::string s; return read_gguf_string(ifs, file_size, s); }
        case 9: {  // ARRAY
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!read_pod(ifs, et) || !read_pod(ifs, cnt)) return false;
            auto skip_mul = [&](uint64_t elem_sz) -> bool {
                if (cnt > (UINT64_MAX / elem_sz)) return false;
                return skip_n(cnt * elem_sz);
            };
            if (et == 0 || et == 1 || et == 7) return skip_n(cnt);
            if (et == 2 || et == 3) return skip_mul(2);
            if (et == 4 || et == 5 || et == 6) return skip_mul(4);
            if (et == 10 || et == 11 || et == 12) return skip_mul(8);
            if (cnt > (16ull << 20)) return false;  // sanity cap for nested/string arrays
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!skip_gguf_value(ifs, file_size, et, depth + 1)) return false;
            }
            return true;
        }
        default: return false;
    }
}

bool parse_gguf_file(const fs::path& path, std::unordered_map<std::string, GgufTensor>& out_tensors, std::string& err,
                     std::string* out_gguf_name = nullptr) {
    std::error_code ec;
    const uint64_t file_size = fs::file_size(path, ec);
    if (ec) { err = "cannot stat GGUF: " + path.string(); return false; }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { err = "cannot open GGUF: " + path.string(); return false; }
    char magic[4] = {};
    ifs.read(magic, 4);
    if (!ifs || std::memcmp(magic, "GGUF", 4) != 0) {
        err = "not a valid GGUF file: " + path.string();
        return false;
    }
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!read_pod(ifs, version) || (version != 2 && version != 3) ||
        !read_pod(ifs, n_tensors) || !read_pod(ifs, n_kv) ||
        n_tensors > 1000000ull || n_kv > 1000000ull) {
        err = "corrupt or oversized GGUF header in " + path.string();
        return false;
    }
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!read_gguf_string(ifs, file_size, key) || !read_pod(ifs, vtype)) {
            err = "corrupt GGUF metadata in " + path.string();
            return false;
        }
        if (key == "general.alignment" && (vtype == 4 || vtype == 10)) {
            uint64_t al = 0;
            if (vtype == 4) {
                uint32_t al32 = 0;
                if (!read_pod(ifs, al32)) { err = "invalid general.alignment in " + path.string(); return false; }
                al = al32;
            } else {
                if (!read_pod(ifs, al)) { err = "invalid general.alignment in " + path.string(); return false; }
            }
            if (al == 0 || al > (64ull << 20) || (al & (al - 1)) != 0) {
                err = "invalid general.alignment in " + path.string();
                return false;
            }
            alignment = al;
        } else if (key == "general.name" && vtype == 8 && out_gguf_name != nullptr) {
            std::string gname;
            if (!read_gguf_string(ifs, file_size, gname)) {
                err = "failed reading general.name in " + path.string();
                return false;
            }
            if (out_gguf_name->empty()) *out_gguf_name = std::move(gname);
        } else {
            if (!skip_gguf_value(ifs, file_size, vtype)) {
                err = "failed skipping GGUF metadata key '" + key + "' in " + path.string();
                return false;
            }
        }
    }

    std::vector<GgufTensor> local;
    local.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor gt;
        gt.file_path = path;
        gt.file_size = file_size;
        uint32_t nd = 0;
        uint64_t rel_off = 0;
        if (!read_gguf_string(ifs, file_size, gt.name) || !read_pod(ifs, nd) || nd == 0 || nd > 4) {
            err = "corrupt GGUF tensor info in " + path.string();
            return false;
        }
        gt.ne.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            if (!read_pod(ifs, gt.ne[d]) || gt.ne[d] == 0) {
                err = "corrupt GGUF tensor dims in " + path.string();
                return false;
            }
        }
        if (!read_pod(ifs, gt.type) || !read_pod(ifs, rel_off)) {
            err = "corrupt GGUF tensor type/offset in " + path.string();
            return false;
        }
        gt.abs_offset = rel_off;
        local.push_back(std::move(gt));
    }

    const std::streampos pos = ifs.tellg();
    if (pos < 0) { err = "tellg failed in " + path.string(); return false; }
    const uint64_t cur = static_cast<uint64_t>(pos);
    const uint64_t rem = cur % alignment;
    const uint64_t pad = (rem == 0) ? 0ull : (alignment - rem);
    if (cur > file_size || pad > file_size - cur) {
        err = "GGUF data section lies past EOF in " + path.string();
        return false;
    }
    const uint64_t data_base = cur + pad;
    for (auto& gt : local) {
        if (gt.abs_offset > file_size - data_base) {
            err = "GGUF tensor offset out of bounds for " + gt.name + " in " + path.string();
            return false;
        }
        gt.abs_offset += data_base;
        out_tensors[gt.name] = std::move(gt);
    }
    return true;
}

std::vector<fs::path> expand_gguf_inputs(const std::vector<fs::path>& raw_paths) {
    std::vector<fs::path> files;
    std::regex re_shard(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)");
    for (const auto& p : raw_paths) {
        std::error_code ec;
        if (fs::is_directory(p, ec) && !ec) {
            std::vector<fs::path> dir_files;
            for (const auto& ent : fs::directory_iterator(p, ec)) {
                if (ec) break;
                if (ent.is_regular_file(ec) && !ec && ent.path().extension() == ".gguf")
                    dir_files.push_back(ent.path());
            }
            std::sort(dir_files.begin(), dir_files.end());
            files.insert(files.end(), dir_files.begin(), dir_files.end());
            continue;
        }
        const std::string fname = p.filename().string();
        std::smatch m;
        if (raw_paths.size() == 1 && std::regex_match(fname, m, re_shard)) {
            const std::string stem = m[1].str();
            const int total = std::stoi(m[3].str());
            if (total > 1 && total <= 99999) {
                std::vector<fs::path> shards;
                int missing = 0;
                for (int k = 1; k <= total; ++k) {
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", k, total);
                    fs::path sp = p.parent_path() / (stem + buf);
                    if (fs::exists(sp, ec) && !ec) shards.push_back(std::move(sp));
                    else missing++;
                }
                if (missing > 0 && !shards.empty()) {
                    std::cerr << "[WARN] Found " << shards.size() << "/" << total
                              << " GGUF shards (some optional shards may be absent); proceeding with available shards\n";
                }
                if (!shards.empty()) {
                    files.insert(files.end(), shards.begin(), shards.end());
                    continue;
                }
            }
        }
        files.push_back(p);
    }
    return files;
}

// ============================================================================
// BF16 / F16 / F32 Safetensors index (single file or sharded directory)
// ============================================================================
struct StTensor {
    fs::path file_path;
    FloatDtype dtype = FloatDtype::BF16;
    std::vector<int64_t> shape;
    uint64_t abs_begin = 0, abs_end = 0;
};

bool index_safetensors_path(const fs::path& path, std::unordered_map<std::string, StTensor>& out_map, std::string& err,
                            std::vector<fs::path>* out_files = nullptr) {
    std::vector<fs::path> files;
    std::error_code ec;
    if (fs::is_directory(path, ec) && !ec) {
        for (const auto& ent : fs::directory_iterator(path, ec)) {
            if (ec) { err = "cannot iterate directory: " + path.string(); return false; }
            if (ent.is_regular_file(ec) && !ec && ent.path().extension() == ".safetensors")
                files.push_back(ent.path());
        }
        std::sort(files.begin(), files.end());
    } else {
        files.push_back(path);
    }
    if (files.empty()) { err = "no .safetensors files found at " + path.string(); return false; }
    if (out_files) *out_files = files;

    for (const auto& fp : files) {
        const uint64_t file_size = fs::file_size(fp, ec);
        if (ec) { err = "cannot stat safetensors: " + fp.string(); return false; }
        std::ifstream ifs(fp, std::ios::binary);
        if (!ifs) { err = "cannot open safetensors: " + fp.string(); return false; }
        uint64_t hlen = 0;
        if (!read_pod(ifs, hlen) || hlen == 0 || hlen > (256ull << 20) || 8ull + hlen > file_size) {
            err = "invalid safetensors header length in " + fp.string();
            return false;
        }
        std::string hstr(static_cast<size_t>(hlen), '\0');
        if (!read_exact(ifs, hstr.data(), hlen)) { err = "failed reading safetensors header in " + fp.string(); return false; }
        nlohmann::json hdr;
        try {
            hdr = nlohmann::json::parse(hstr);
        } catch (const std::exception& e) {
            err = "invalid safetensors JSON header in " + fp.string() + ": " + e.what();
            return false;
        }
        if (!hdr.is_object()) { err = "safetensors header is not a JSON object in " + fp.string(); return false; }
        const uint64_t base = 8ull + hlen;
        for (auto& [k, v] : hdr.items()) {
            if (k == "__metadata__" || !v.is_object() || !v.contains("data_offsets")) continue;
            const std::string dt = v.value("dtype", "");
            FloatDtype fdt;
            if (dt == "BF16") fdt = FloatDtype::BF16;
            else if (dt == "F16") fdt = FloatDtype::F16;
            else if (dt == "F32") fdt = FloatDtype::F32;
            else continue;  // skip non-float metadata tensors
            if (!v.contains("shape") || !v["shape"].is_array() ||
                !v["data_offsets"].is_array() || v["data_offsets"].size() != 2) {
                err = "malformed safetensors entry '" + k + "' in " + fp.string();
                return false;
            }
            StTensor st;
            st.file_path = fp;
            st.dtype = fdt;
            try {
                st.shape = v["shape"].get<std::vector<int64_t>>();
            } catch (const std::exception&) {
                err = "invalid shape for '" + k + "' in " + fp.string();
                return false;
            }
            uint64_t b0 = 0, b1 = 0;
            if (!parse_u64_json(v["data_offsets"][0], b0) || !parse_u64_json(v["data_offsets"][1], b1) ||
                b1 < b0 || b1 > file_size - base) {
                err = "invalid data_offsets for " + k + " in " + fp.string();
                return false;
            }
            st.abs_begin = base + b0;
            st.abs_end = base + b1;
            out_map[k] = std::move(st);
        }
    }
    return true;
}

// ============================================================================
// Unified Importance Matrix (llama.cpp GGUF imatrix + FLM IMT2/IMTX)
// ============================================================================
struct ImatrixData {
    bool loaded = false;
    std::string kind = "none";  // "gguf", "imt2", "imtx"
    uint32_t num_layers = 0, D = 0, inter = 0, num_experts = 0, tokens_seen = 0;
    uint32_t loaded_layers = 0;
    bool per_expert_up = false;
    bool per_expert_gate = false;
    bool per_expert_down = false;
    // Per layer: either [num_experts * cols] (per-expert) or [cols] (layer-shared) or empty
    std::vector<std::vector<float>> up_imp, gate_imp, down_imp;

    const float* slice(const std::vector<float>& vec, int eid, uint32_t cols) const {
        if (vec.empty() || eid < 0 || static_cast<uint32_t>(eid) >= num_experts) return nullptr;
        if (vec.size() == static_cast<size_t>(num_experts) * cols)
            return vec.data() + static_cast<size_t>(eid) * cols;
        if (vec.size() == static_cast<size_t>(cols))
            return vec.data();
        return nullptr;
    }

    const float* get(int lid, int proj, int eid) const {
        if (!loaded || lid < 0 || static_cast<uint32_t>(lid) >= num_layers) return nullptr;
        if (proj == 0) {
            if (const float* p = slice(up_imp[lid], eid, D)) return p;
            return slice(gate_imp[lid], eid, D);
        }
        if (proj == 1) {
            if (const float* p = slice(gate_imp[lid], eid, D)) return p;
            return slice(up_imp[lid], eid, D);
        }
        return slice(down_imp[lid], eid, inter);
    }
};

void normalize_imatrix_vector(std::vector<float>& dst, const std::vector<float>& sum2,
                              const std::vector<float>& counts, int num_experts, int cols, bool& is_per_expert) {
    const size_t n = sum2.size();
    if (n == static_cast<size_t>(num_experts) * cols) {
        is_per_expert = true;
        dst.assign(n, 1.0f);
        std::vector<double> layer_avg(cols, 0.0);
        int seen_experts = 0;
        std::vector<uint8_t> seen(num_experts, 0);
        for (int e = 0; e < num_experts; ++e) {
            const float* s = sum2.data() + static_cast<size_t>(e) * cols;
            float cnt = 1.0f;
            if (counts.size() == static_cast<size_t>(num_experts)) cnt = counts[e];
            else if (counts.size() == 1) cnt = counts[0];
            double mean = 0.0;
            if (counts.size() == n) {
                const float* ce = counts.data() + static_cast<size_t>(e) * cols;
                for (int c = 0; c < cols; ++c) {
                    const double v = (is_finite_f32(ce[c]) && ce[c] > 0.0f && is_finite_f32(s[c]) && s[c] > 0.0f)
                                         ? (static_cast<double>(s[c]) / ce[c])
                                         : 0.0;
                    mean += v;
                }
            } else if (is_finite_f32(cnt) && cnt > 0.0f) {
                for (int c = 0; c < cols; ++c) {
                    const double v = (is_finite_f32(s[c]) && s[c] > 0.0f) ? (static_cast<double>(s[c]) / cnt) : 0.0;
                    mean += v;
                }
            }
            if (is_finite_f64(mean) && mean > 1e-12) {
                mean /= cols;
                float* d = dst.data() + static_cast<size_t>(e) * cols;
                for (int c = 0; c < cols; ++c) {
                    double val = 0.0;
                    if (counts.size() == n) {
                        const float cc = counts[static_cast<size_t>(e) * cols + c];
                        if (is_finite_f32(cc) && cc > 0.0f && is_finite_f32(s[c]) && s[c] > 0.0f)
                            val = static_cast<double>(s[c]) / cc;
                    } else if (is_finite_f32(s[c]) && s[c] > 0.0f) {
                        val = static_cast<double>(s[c]) / cnt;
                    }
                    const double norm = std::min(100.0, std::max(0.05, val / mean));
                    d[c] = static_cast<float>(norm);
                    layer_avg[c] += norm;
                }
                seen[e] = 1;
                seen_experts++;
            }
        }
        // Fallback for experts unseen during calibration: use the layer's seen-expert mean
        if (seen_experts > 0 && seen_experts < num_experts) {
            for (int c = 0; c < cols; ++c) layer_avg[c] /= seen_experts;
            for (int e = 0; e < num_experts; ++e) {
                if (seen[e]) continue;
                float* d = dst.data() + static_cast<size_t>(e) * cols;
                for (int c = 0; c < cols; ++c) d[c] = static_cast<float>(layer_avg[c]);
            }
        }
    } else if (n == static_cast<size_t>(cols)) {
        is_per_expert = false;
        dst.assign(cols, 1.0f);
        float cnt = (counts.size() == 1) ? counts[0] : 1.0f;
        double mean = 0.0;
        if (counts.size() == n) {
            for (int c = 0; c < cols; ++c) {
                if (is_finite_f32(counts[c]) && counts[c] > 0.0f && is_finite_f32(sum2[c]) && sum2[c] > 0.0f)
                    mean += static_cast<double>(sum2[c]) / counts[c];
            }
        } else if (is_finite_f32(cnt) && cnt > 0.0f) {
            for (int c = 0; c < cols; ++c) {
                if (is_finite_f32(sum2[c]) && sum2[c] > 0.0f)
                    mean += static_cast<double>(sum2[c]) / cnt;
            }
        }
        if (is_finite_f64(mean) && mean > 1e-12) {
            mean /= cols;
            for (int c = 0; c < cols; ++c) {
                double val = 0.0;
                if (counts.size() == n) {
                    if (is_finite_f32(counts[c]) && counts[c] > 0.0f && is_finite_f32(sum2[c]) && sum2[c] > 0.0f)
                        val = static_cast<double>(sum2[c]) / counts[c];
                } else if (is_finite_f32(sum2[c]) && sum2[c] > 0.0f) {
                    val = static_cast<double>(sum2[c]) / cnt;
                }
                dst[c] = static_cast<float>(std::min(100.0, std::max(0.05, val / mean)));
            }
        }
    }
}

bool read_gguf_f32_tensor(const GgufTensor& gt, std::vector<float>& out, std::string& err) {
    if (gt.type != GGML_TYPE_F32) {
        err = "expected F32 imatrix tensor for " + gt.name + ", got ggml_type=" + std::to_string(gt.type);
        return false;
    }
    uint64_t n = 0;
    if (!gt.checked_numel(n) || n > (UINT64_MAX / sizeof(float))) {
        err = "invalid element count for imatrix tensor " + gt.name;
        return false;
    }
    const uint64_t nbytes = n * sizeof(float);
    if (nbytes > gt.file_size - gt.abs_offset) {
        err = "imatrix tensor " + gt.name + " extends past EOF";
        return false;
    }
    out.resize(static_cast<size_t>(n));
    std::ifstream ifs(gt.file_path, std::ios::binary);
    if (!ifs) { err = "cannot reopen " + gt.file_path.string(); return false; }
    ifs.seekg(static_cast<std::streamoff>(gt.abs_offset), std::ios::beg);
    if (!ifs || !read_exact(ifs, out.data(), nbytes)) {
        err = "short read on imatrix tensor " + gt.name;
        return false;
    }
    return true;
}

bool load_imatrix_gguf(const fs::path& path, ImatrixData& im, int num_layers, int num_experts, int D, int inter, std::string& err) {
    std::unordered_map<std::string, GgufTensor> tensors;
    if (!parse_gguf_file(path, tensors, err)) return false;

    im.kind = "gguf";
    im.num_layers = static_cast<uint32_t>(num_layers);
    im.num_experts = static_cast<uint32_t>(num_experts);
    im.D = static_cast<uint32_t>(D);
    im.inter = static_cast<uint32_t>(inter);
    im.up_imp.assign(num_layers, {});
    im.gate_imp.assign(num_layers, {});
    im.down_imp.assign(num_layers, {});

    auto try_load_entry = [&](const std::vector<std::string>& base_names, std::vector<float>& dst,
                              int cols, bool& per_exp_flag) -> bool {
        for (const auto& base : base_names) {
            auto it = tensors.find(base + ".in_sum2");
            if (it == tensors.end()) continue;
            const GgufTensor& t_sum2 = it->second;
            uint64_t n = 0;
            if (!t_sum2.checked_numel(n) ||
                (n != static_cast<uint64_t>(cols) && n != static_cast<uint64_t>(num_experts) * cols)) {
                err = "imatrix tensor '" + t_sum2.name + "' has " + std::to_string(n) +
                      " elements; expected " + std::to_string(cols) + " or " + std::to_string((uint64_t)num_experts * cols);
                return false;
            }
            std::vector<float> sum2, counts;
            if (!read_gguf_f32_tensor(t_sum2, sum2, err)) return false;
            auto it_c = tensors.find(base + ".counts");
            if (it_c != tensors.end()) {
                uint64_t nc = 0;
                const bool valid_nc = it_c->second.checked_numel(nc) &&
                    (nc == 1 || nc == n || (n == static_cast<uint64_t>(num_experts) * cols && nc == static_cast<uint64_t>(num_experts)));
                if (!valid_nc) {
                    err = "imatrix counts tensor '" + it_c->second.name + "' has unexpected element count " + std::to_string(nc);
                    return false;
                }
                if (!read_gguf_f32_tensor(it_c->second, counts, err)) return false;
            }
            bool pe = false;
            normalize_imatrix_vector(dst, sum2, counts, num_experts, cols, pe);
            if (pe) per_exp_flag = true;
            return true;
        }
        return true;  // missing tensor is non-fatal if another matches; checked below
    };

    int loaded_tensors = 0;
    uint32_t covered_layers = 0;
    for (int l = 0; l < num_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        if (!try_load_entry({p + "ffn_up_exps.weight", p + "ffn_up_exps", p + "ffn_gate_up_exps.weight", p + "ffn_gate_up_exps"},
                            im.up_imp[l], D, im.per_expert_up)) return false;
        if (!try_load_entry({p + "ffn_gate_exps.weight", p + "ffn_gate_exps", p + "ffn_gate_up_exps.weight", p + "ffn_gate_up_exps"},
                            im.gate_imp[l], D, im.per_expert_gate)) return false;
        if (!try_load_entry({p + "ffn_down_exps.weight", p + "ffn_down_exps"},
                            im.down_imp[l], inter, im.per_expert_down)) return false;
        const bool any_l = !im.up_imp[l].empty() || !im.gate_imp[l].empty() || !im.down_imp[l].empty();
        if (any_l) covered_layers++;
        if (!im.up_imp[l].empty()) loaded_tensors++;
        if (!im.gate_imp[l].empty()) loaded_tensors++;
        if (!im.down_imp[l].empty()) loaded_tensors++;
    }
    if (loaded_tensors == 0) {
        err = "GGUF imatrix contains no matching blk.<L>.ffn_{up,gate,down}_exps*.in_sum2 tensors: " + path.string();
        return false;
    }
    if (covered_layers < static_cast<uint32_t>(num_layers)) {
        std::cerr << "[WARN] GGUF imatrix covers only " << covered_layers << "/" << num_layers
                  << " layers; remaining layers will use uniform weights\n";
    }
    im.loaded_layers = covered_layers;
    im.loaded = true;
    return true;
}

bool load_imatrix(const fs::path& path, ImatrixData& im, int num_layers, int num_experts, int D, int inter, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { err = "cannot open imatrix: " + path.string(); return false; }
    char magic[4] = {};
    ifs.read(magic, 4);
    if (!ifs) { err = "short read on imatrix header: " + path.string(); return false; }
    if (std::memcmp(magic, "GGUF", 4) == 0) {
        ifs.close();
        return load_imatrix_gguf(path, im, num_layers, num_experts, D, inter, err);
    }

    ifs.seekg(0, std::ios::beg);
    uint32_t hdr[6] = {};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || (hdr[0] != 0x58544D49u && hdr[0] != 0x32544D49u)) {
        err = "unrecognized imatrix magic (expected GGUF, IMT2, or IMTX) in " + path.string();
        return false;
    }
    const bool is_imt2 = (hdr[0] == 0x32544D49u);
    im.kind = is_imt2 ? "imt2" : "imtx";
    im.num_layers = hdr[1]; im.D = hdr[2]; im.inter = hdr[3]; im.num_experts = hdr[4]; im.tokens_seen = hdr[5];
    if (static_cast<int>(im.num_layers) != num_layers ||
        static_cast<int>(im.D) != D || static_cast<int>(im.inter) != inter ||
        (is_imt2 && static_cast<int>(im.num_experts) != num_experts)) {
        err = "imatrix dimensions mismatch: file(layers=" + std::to_string(im.num_layers) +
              ", D=" + std::to_string(im.D) + ", inter=" + std::to_string(im.inter) +
              ", E=" + std::to_string(im.num_experts) + ") vs model(layers=" + std::to_string(num_layers) +
              ", D=" + std::to_string(D) + ", inter=" + std::to_string(inter) + ", E=" + std::to_string(num_experts) + ")";
        return false;
    }
    im.num_experts = static_cast<uint32_t>(num_experts);
    im.per_expert_up = false;
    im.per_expert_gate = false;
    im.per_expert_down = is_imt2;
    im.up_imp.resize(im.num_layers);
    im.gate_imp.resize(im.num_layers);
    im.down_imp.resize(im.num_layers);
    const size_t dn_elems = is_imt2 ? (static_cast<size_t>(im.num_experts) * im.inter) : static_cast<size_t>(im.inter);
    auto sanitize_vec = [](std::vector<float>& v) {
        for (float& x : v) {
            if (!is_finite_f32(x) || x <= 0.0f) x = 1.0f;
            else x = std::min(100.0f, std::max(0.05f, x));
        }
    };
    for (uint32_t l = 0; l < im.num_layers; ++l) {
        im.up_imp[l].resize(im.D);
        im.down_imp[l].resize(dn_elems);
        if (!read_exact(ifs, im.up_imp[l].data(), static_cast<uint64_t>(im.D) * sizeof(float)) ||
            !read_exact(ifs, im.down_imp[l].data(), static_cast<uint64_t>(dn_elems) * sizeof(float))) {
            err = "truncated imatrix file at layer " + std::to_string(l) + ": " + path.string();
            return false;
        }
        sanitize_vec(im.up_imp[l]);
        sanitize_vec(im.down_imp[l]);
    }
    im.loaded_layers = im.num_layers;
    im.loaded = true;
    return true;
}

// ============================================================================
// BF16 expert tensor reader (from GGUF or Safetensors -> FP32 [E][rows][cols])
// ============================================================================
struct Bf16Source {
    enum class Mode { NONE, GGUF, SAFETENSORS } mode = Mode::NONE;
    std::unordered_map<std::string, GgufTensor> gguf;
    std::unordered_map<std::string, StTensor> st;

    /// Load expert matrix `[num_experts][rows][cols]` into `out_f32` (row-major per expert).
    bool load_experts_f32(int lid, int proj, int num_experts, int rows, int cols,
                          std::vector<float>& out_f32, std::string& err) const {
        const size_t exp_elems = static_cast<size_t>(rows) * cols;
        out_f32.resize(static_cast<size_t>(num_experts) * exp_elems);

        if (mode == Mode::GGUF) {
            const std::string p = "blk." + std::to_string(lid) + ".";
            const char* pname = (proj == 0) ? "ffn_up_exps.weight" : (proj == 1 ? "ffn_gate_exps.weight" : "ffn_down_exps.weight");
            auto it = gguf.find(p + pname);
            bool fused = false;
            if (it == gguf.end() && proj != 2) {
                it = gguf.find(p + "ffn_gate_up_exps.weight");
                fused = (it != gguf.end());
            }
            if (it == gguf.end()) {
                err = "missing BF16 GGUF tensor '" + p + pname + "'";
                return false;
            }
            const GgufTensor& gt = it->second;
            FloatDtype fdt;
            if (gt.type == GGML_TYPE_BF16) fdt = FloatDtype::BF16;
            else if (gt.type == GGML_TYPE_F16) fdt = FloatDtype::F16;
            else if (gt.type == GGML_TYPE_F32) fdt = FloatDtype::F32;
            else {
                err = "unsupported GGUF dtype (" + std::to_string(gt.type) + ") for " + gt.name + " (expected BF16/F16/F32)";
                return false;
            }
            const uint64_t want_r = fused ? static_cast<uint64_t>(2 * rows) : static_cast<uint64_t>(rows);
            if (gt.ne.size() != 3 || gt.ne[0] != static_cast<uint64_t>(cols) ||
                gt.ne[1] != want_r || gt.ne[2] != static_cast<uint64_t>(num_experts)) {
                err = "unexpected GGUF shape for " + gt.name + ": expected [" +
                      std::to_string(cols) + ", " + std::to_string(want_r) + ", " + std::to_string(num_experts) + "]";
                return false;
            }
            const size_t eb = dtype_elem_bytes(fdt);
            const size_t exp_raw_bytes = static_cast<size_t>(want_r) * cols * eb;
            const uint64_t total_raw = static_cast<uint64_t>(num_experts) * exp_raw_bytes;
            if (total_raw > gt.file_size - gt.abs_offset) {
                err = "GGUF tensor " + gt.name + " extends past EOF";
                return false;
            }
            std::vector<uint8_t> raw(static_cast<size_t>(total_raw));
            std::ifstream ifs(gt.file_path, std::ios::binary);
            if (!ifs) { err = "cannot open GGUF: " + gt.file_path.string(); return false; }
            ifs.seekg(static_cast<std::streamoff>(gt.abs_offset), std::ios::beg);
            if (!ifs || !read_exact(ifs, raw.data(), total_raw)) { err = "short read on GGUF tensor " + gt.name; return false; }

            // Fused gate_up layout in llama.cpp: rows [0..rows-1] = gate (proj==1), [rows..2*rows-1] = up (proj==0)
            const size_t row_off = (fused && proj == 0) ? (static_cast<size_t>(rows) * cols * eb) : 0u;
            #pragma omp parallel for schedule(static)
            for (int e = 0; e < num_experts; ++e) {
                const uint8_t* src = raw.data() + static_cast<size_t>(e) * exp_raw_bytes + row_off;
                float* dst = out_f32.data() + static_cast<size_t>(e) * exp_elems;
                decode_row_to_f32(dst, src, exp_elems, fdt);
            }
            return true;
        }

        if (mode == Mode::SAFETENSORS) {
            const char* psuf = (proj == 0) ? "up_proj" : (proj == 1 ? "gate_proj" : "down_proj");
            const std::vector<std::string> prefixes = {
                "model.layers." + std::to_string(lid) + ".mlp.experts.",
                "model.language_model.layers." + std::to_string(lid) + ".mlp.experts."
            };
            // Case A: stacked 3D tensor [E, rows, cols] or fused gate_up [E, 2*rows, cols]
            for (const auto& pref : prefixes) {
                std::vector<std::pair<std::string, bool>> cands = {
                    {pref + psuf + ".weight", false},
                    {pref + psuf, false},
                };
                if (proj != 2) {
                    cands.push_back({pref + "gate_up_proj.weight", true});
                    cands.push_back({pref + "gate_up_proj", true});
                }
                for (const auto& [name, fused] : cands) {
                    auto it = st.find(name);
                    if (it == st.end()) continue;
                    const StTensor& t = it->second;
                    const int64_t want_r = fused ? (2 * rows) : rows;
                    bool transposed = false;
                    if (t.shape.size() == 3 && t.shape[0] == num_experts && t.shape[1] == want_r && t.shape[2] == cols) {
                        transposed = false;
                    } else if (t.shape.size() == 3 && t.shape[0] == num_experts && t.shape[1] == cols && t.shape[2] == want_r) {
                        transposed = true;
                    } else {
                        err = "unexpected safetensors shape for " + name;
                        return false;
                    }
                    const size_t eb = dtype_elem_bytes(t.dtype);
                    const uint64_t need = static_cast<uint64_t>(num_experts) * want_r * cols * eb;
                    if (t.abs_end - t.abs_begin != need) { err = "byte size mismatch for " + name; return false; }
                    std::vector<uint8_t> raw(static_cast<size_t>(need));
                    std::ifstream ifs(t.file_path, std::ios::binary);
                    if (!ifs) { err = "cannot open " + t.file_path.string(); return false; }
                    ifs.seekg(static_cast<std::streamoff>(t.abs_begin), std::ios::beg);
                    if (!ifs || !read_exact(ifs, raw.data(), need)) { err = "short read on " + name; return false; }

                    const size_t exp_raw = static_cast<size_t>(want_r) * cols * eb;
                    const int r_base = (fused && proj == 0) ? rows : 0;  // gate first, up second
                    #pragma omp parallel for schedule(static)
                    for (int e = 0; e < num_experts; ++e) {
                        const uint8_t* src = raw.data() + static_cast<size_t>(e) * exp_raw;
                        float* dst = out_f32.data() + static_cast<size_t>(e) * exp_elems;
                        if (!transposed) {
                            decode_row_to_f32(dst, src + static_cast<size_t>(r_base) * cols * eb, exp_elems, t.dtype);
                        } else {
                            std::vector<float> tmp(static_cast<size_t>(cols) * want_r);
                            decode_row_to_f32(tmp.data(), src, static_cast<size_t>(cols) * want_r, t.dtype);
                            for (int r = 0; r < rows; ++r)
                                for (int c = 0; c < cols; ++c)
                                    dst[static_cast<size_t>(r) * cols + c] = tmp[static_cast<size_t>(c) * want_r + (r_base + r)];
                        }
                    }
                    return true;
                }
            }
            // Case B: separate per-expert 2D tensors `<pref><E>.<psuf>.weight` [rows, cols]
            for (const auto& pref : prefixes) {
                if (st.find(pref + "0." + psuf + ".weight") == st.end()) continue;
                std::map<fs::path, std::vector<int>> by_file;
                for (int e = 0; e < num_experts; ++e) {
                    const std::string nm = pref + std::to_string(e) + "." + psuf + ".weight";
                    auto it = st.find(nm);
                    if (it == st.end()) { err = "missing safetensors expert tensor " + nm; return false; }
                    if (it->second.shape.size() != 2 || it->second.shape[0] != rows || it->second.shape[1] != cols) {
                        err = "unexpected shape for " + nm;
                        return false;
                    }
                    by_file[it->second.file_path].push_back(e);
                }
                for (const auto& [fp, eids] : by_file) {
                    std::ifstream ifs(fp, std::ios::binary);
                    if (!ifs) { err = "cannot open " + fp.string(); return false; }
                    std::vector<uint8_t> raw;
                    for (int e : eids) {
                        const StTensor& t = st.at(pref + std::to_string(e) + "." + psuf + ".weight");
                        const size_t nbytes = static_cast<size_t>(t.abs_end - t.abs_begin);
                        if (nbytes != exp_elems * dtype_elem_bytes(t.dtype)) {
                            err = "byte size mismatch on expert " + std::to_string(e);
                            return false;
                        }
                        raw.resize(nbytes);
                        ifs.seekg(static_cast<std::streamoff>(t.abs_begin), std::ios::beg);
                        if (!ifs || !read_exact(ifs, raw.data(), nbytes)) {
                            err = "short read on expert " + std::to_string(e) + " in " + fp.string();
                            return false;
                        }
                        decode_row_to_f32(out_f32.data() + static_cast<size_t>(e) * exp_elems, raw.data(),
                                          exp_elems, t.dtype);
                    }
                }
                return true;
            }
            err = "missing BF16 safetensors expert weights for layer " + std::to_string(lid) + " " + psuf;
            return false;
        }
        return false;
    }
};

struct TensorEntry {
    std::string in_name, out_name, dtype;
    std::vector<int64_t> shape;
    uint64_t in_begin = 0, in_end = 0, out_begin = 0, out_end = 0;
    int quant_kind = 0;  // 0 = copy from base, 1 = Q3_A32_256, 2 = Q2_A32_256, 3 = lossless IQ* copy from --iq-gguf
    q4m::vnni::MoeWeightFmt iq_fmt = q4m::vnni::MoeWeightFmt::NONE;
    fs::path iq_file;
    uint64_t iq_abs_offset = 0;
    uint64_t iq_bytes = 0;
    int lid = -1;
    int proj = -1;       // 0 = up, 1 = gate, 2 = down
};

q4m::vnni::MoeWeightFmt ggml_type_to_iq_fmt(uint32_t ggml_type) {
    switch (ggml_type) {
        case 16: return q4m::vnni::MoeWeightFmt::IQ2_XXS;
        case 17: return q4m::vnni::MoeWeightFmt::IQ2_XS;
        case 18: return q4m::vnni::MoeWeightFmt::IQ3_XXS;
        case 19: return q4m::vnni::MoeWeightFmt::IQ1_S;
        case 21: return q4m::vnni::MoeWeightFmt::IQ3_S;
        case 22: return q4m::vnni::MoeWeightFmt::IQ2_S;
        case 29: return q4m::vnni::MoeWeightFmt::IQ1_M;
        default: return q4m::vnni::MoeWeightFmt::NONE;
    }
}

bool is_valid_profile(const std::string& p) {
    return p == "q3" || p == "q3_mid" || p == "q3_all" ||
           p == "q2_hq" || p == "q2_balanced" || p == "q2" || p == "q2_sweet" ||
           p == "iq_direct";
}

int select_quant_kind(const std::string& profile, int lid, int proj, int num_layers) {
    if (lid < 0 || lid >= num_layers) return 0;
    if (profile == "iq_direct") return 3;
    if (profile == "q3" || profile == "q3_mid") return (lid >= 4 && lid < num_layers - 4) ? 1 : 0;
    if (profile == "q3_all") return 1;
    if (profile == "q2_hq" || profile == "q2_balanced") return (lid < 4 || lid >= num_layers - 4 || proj == 2) ? 1 : 2;
    if (profile == "q2" || profile == "q2_sweet") return (lid < 4 || lid >= num_layers - 4) ? 1 : 2;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    fs::path in_path, out_path, imatrix_path, bf16_st_path;
    std::string profile;
    std::vector<fs::path> bf16_gguf_paths, iq_gguf_paths;
    int num_layers = 40, num_experts = 256, D = 2048, inter = 512;
    try {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
                return argv[++i];
            };
            if (a == "--in") in_path = next();
            else if (a == "--out") out_path = next();
            else if (a == "--profile") profile = next();
            else if (a == "--imatrix") imatrix_path = next();
            else if (a == "--iq-gguf") iq_gguf_paths.emplace_back(next());
            else if (a == "--bf16-gguf") bf16_gguf_paths.emplace_back(next());
            else if (a == "--bf16-safetensors") bf16_st_path = next();
            else if (a == "--num-layers") num_layers = std::stoi(next());
            else if (a == "--num-experts") num_experts = std::stoi(next());
            else if (a == "--d-model") D = std::stoi(next());
            else if (a == "--inter") inter = std::stoi(next());
            else throw std::invalid_argument("unknown argument: " + a);
        }
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 2;
    }
    if (profile.empty() && !iq_gguf_paths.empty()) profile = "iq_direct";
    if (in_path.empty() || out_path.empty() || profile.empty()) {
        std::cerr << "Usage: qwen4_q4nx_quantizer --in <in.q4nx> --out <out.q4nx> --profile <q3|q3_all|q2_hq|q2|iq_direct>\n"
                  << "       [--iq-gguf <file_or_dir>...] [--bf16-gguf <file_or_dir>...] [--bf16-safetensors <file_or_dir>]\n"
                  << "       [--imatrix <imatrix.gguf|imatrix.bin>] [--num-layers 40] [--num-experts 256] [--d-model 2048] [--inter 512]\n";
        return 2;
    }
    if (!is_valid_profile(profile)) {
        std::cerr << "[ERROR] Unknown --profile '" << profile << "' (valid: q3, q3_all, q2_hq, q2, iq_direct)\n";
        return 2;
    }
    const int n_ext_src = (!iq_gguf_paths.empty() ? 1 : 0) + (!bf16_gguf_paths.empty() ? 1 : 0) + (!bf16_st_path.empty() ? 1 : 0);
    if (n_ext_src > 1) {
        std::cerr << "[ERROR] Specify at most one of --iq-gguf, --bf16-gguf, or --bf16-safetensors\n";
        return 2;
    }
    if ((profile == "iq_direct") != (!iq_gguf_paths.empty())) {
        std::cerr << "[ERROR] --profile iq_direct and --iq-gguf must be used together\n";
        return 2;
    }
    if (!iq_gguf_paths.empty() && !imatrix_path.empty()) {
        std::cerr << "[ERROR] --imatrix is not used with lossless --iq-gguf import\n";
        return 2;
    }
    if (num_layers <= 0 || num_experts <= 0 || D <= 0 || (D % 256) != 0 || inter <= 0 || (inter % 256) != 0) {
        std::cerr << "[ERROR] Invalid dimensions: layers=" << num_layers << " experts=" << num_experts
                  << " D=" << D << " inter=" << inter << "\n";
        return 2;
    }
    {
        std::error_code ec;
        const fs::path pi = fs::weakly_canonical(in_path, ec);
        const fs::path po = fs::weakly_canonical(out_path, ec);
        if ((fs::exists(out_path, ec) && !ec && fs::equivalent(in_path, out_path, ec) && !ec) ||
            (!pi.empty() && pi == po)) {
            std::cerr << "[ERROR] --in and --out refer to the same file (" << in_path.string() << "); refusing to overwrite in place\n";
            return 2;
        }
    }

    std::string err;
    Bf16Source bf16_src;
    std::unordered_map<std::string, GgufTensor> iq_gguf_map;
    std::vector<fs::path> source_files;
    std::string source_gguf_name;
    if (!iq_gguf_paths.empty()) {
        source_files = expand_gguf_inputs(iq_gguf_paths);
        if (source_files.empty()) { std::cerr << "[ERROR] No IQ GGUF files found\n"; return 1; }
        for (const auto& f : source_files) {
            if (!parse_gguf_file(f, iq_gguf_map, err, &source_gguf_name)) { std::cerr << "[ERROR] " << err << "\n"; return 1; }
        }
        std::cout << "[IQ-GGUF] Indexed " << source_files.size() << " GGUF shard(s), " << iq_gguf_map.size() << " tensors\n";
    } else if (!bf16_gguf_paths.empty()) {
        source_files = expand_gguf_inputs(bf16_gguf_paths);
        if (source_files.empty()) { std::cerr << "[ERROR] No GGUF files found\n"; return 1; }
        for (const auto& f : source_files) {
            if (!parse_gguf_file(f, bf16_src.gguf, err, &source_gguf_name)) { std::cerr << "[ERROR] " << err << "\n"; return 1; }
        }
        bf16_src.mode = Bf16Source::Mode::GGUF;
        std::cout << "[BF16] Indexed " << source_files.size() << " GGUF shard(s), " << bf16_src.gguf.size() << " tensors\n";
    } else if (!bf16_st_path.empty()) {
        if (!index_safetensors_path(bf16_st_path, bf16_src.st, err, &source_files)) { std::cerr << "[ERROR] " << err << "\n"; return 1; }
        bf16_src.mode = Bf16Source::Mode::SAFETENSORS;
        std::cout << "[BF16] Indexed safetensors at " << bf16_st_path.string() << " (" << bf16_src.st.size() << " float tensors)\n";
    } else {
        source_files.push_back(in_path);
    }

    uint64_t source_total_bytes = 0;
    for (const auto& sf : source_files) {
        std::error_code sec;
        const uint64_t sz = fs::file_size(sf, sec);
        if (!sec) source_total_bytes += sz;
    }

    ImatrixData im;
    std::string imatrix_sha256;
    if (!imatrix_path.empty()) {
        if (!load_imatrix(imatrix_path, im, num_layers, num_experts, D, inter, err)) {
            std::cerr << "[ERROR] Failed to load imatrix: " << err << "\n";
            return 1;
        }
        if (!sha256_file(imatrix_path, imatrix_sha256, err)) {
            std::cerr << "[ERROR] Failed hashing imatrix: " << err << "\n";
            return 1;
        }
        std::cout << "[IMATRIX] Loaded " << imatrix_path.string() << " (format=" << im.kind
                  << ", layers=" << im.loaded_layers << "/" << im.num_layers
                  << ", per_expert[up/gate/down]=" << (im.per_expert_up ? "1" : "0") << "/"
                  << (im.per_expert_gate ? "1" : "0") << "/" << (im.per_expert_down ? "1" : "0")
                  << ", sha256=" << imatrix_sha256.substr(0, 16) << "...)\n";
    }

    std::error_code fs_ec;
    const uint64_t in_file_size = fs::file_size(in_path, fs_ec);
    if (fs_ec) { std::cerr << "[ERROR] Cannot stat " << in_path.string() << "\n"; return 1; }
    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) { std::cerr << "[ERROR] Cannot open " << in_path.string() << "\n"; return 1; }
    uint64_t in_hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&in_hdr_len), 8);
    if (!ifs || in_hdr_len == 0 || in_hdr_len > (256ull << 20) || 8ull + in_hdr_len > in_file_size) {
        std::cerr << "[ERROR] Corrupt or oversized safetensors header in " << in_path.string() << " (len=" << in_hdr_len << ")\n";
        return 1;
    }
    std::string hdr_str(static_cast<size_t>(in_hdr_len), '\0');
    if (!read_exact(ifs, hdr_str.data(), in_hdr_len)) {
        std::cerr << "[ERROR] Failed reading header of " << in_path.string() << "\n";
        return 1;
    }
    const uint64_t in_data_base = 8ull + in_hdr_len;
    nlohmann::json in_hdr;
    try {
        in_hdr = nlohmann::json::parse(hdr_str);
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Invalid JSON header in " << in_path.string() << ": " << e.what() << "\n";
        return 1;
    }
    if (!in_hdr.is_object()) {
        std::cerr << "[ERROR] Input safetensors header is not a JSON object: " << in_path.string() << "\n";
        return 1;
    }

    std::vector<TensorEntry> entries;
    nlohmann::json metadata = nlohmann::json::object();
    std::regex re_layer(R"(^model\.layer\.(\d+)\.mlp\.(up|gate|down)_exps_proj\.weight$)");

    for (auto& [k, v] : in_hdr.items()) {
        if (k == "__metadata__") {
            if (v.is_object()) metadata = v;
            continue;
        }
        if (!v.is_object() || !v.contains("data_offsets")) continue;
        if (!v.contains("shape") || !v["shape"].is_array() ||
            !v["data_offsets"].is_array() || v["data_offsets"].size() != 2) {
            std::cerr << "[ERROR] Malformed tensor entry '" << k << "' in " << in_path.string() << "\n";
            return 1;
        }
        TensorEntry te;
        te.in_name = te.out_name = k;
        te.dtype = v.value("dtype", "U8");
        try {
            te.shape = v["shape"].get<std::vector<int64_t>>();
        } catch (const std::exception&) {
            std::cerr << "[ERROR] Invalid shape for tensor " << k << "\n";
            return 1;
        }
        if (!parse_u64_json(v["data_offsets"][0], te.in_begin) ||
            !parse_u64_json(v["data_offsets"][1], te.in_end) ||
            te.in_end < te.in_begin || te.in_end > in_file_size - in_data_base) {
            std::cerr << "[ERROR] Invalid data_offsets for tensor " << k << "\n";
            return 1;
        }
        std::smatch m;
        if (std::regex_match(k, m, re_layer)) {
            te.lid = std::stoi(m[1].str());
            te.proj = (m[2].str() == "up") ? 0 : (m[2].str() == "gate" ? 1 : 2);
        }
        te.quant_kind = select_quant_kind(profile, te.lid, te.proj, num_layers);
        if (te.quant_kind == 3) {
            const int rows = (te.proj == 2) ? D : inter, cols = (te.proj == 2) ? inter : D;
            const char* pnames[3] = {"up", "gate", "down"};
            const std::string gname = "blk." + std::to_string(te.lid) + ".ffn_" + pnames[te.proj] + "_exps.weight";
            auto it = iq_gguf_map.find(gname);
            if (it == iq_gguf_map.end()) {
                std::cerr << "[ERROR] Missing IQ GGUF tensor " << gname << "\n";
                return 1;
            }
            const GgufTensor& gt = it->second;
            const q4m::vnni::MoeWeightFmt fmt = ggml_type_to_iq_fmt(gt.type);
            if (fmt == q4m::vnni::MoeWeightFmt::NONE) {
                std::cerr << "[ERROR] Unsupported ggml type " << gt.type << " for " << gname
                          << " (expected IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S)\n";
                return 1;
            }
            if (gt.ne.size() != 3 || gt.ne[0] != static_cast<uint64_t>(cols) ||
                gt.ne[1] != static_cast<uint64_t>(rows) || gt.ne[2] != static_cast<uint64_t>(num_experts)) {
                std::cerr << "[ERROR] Shape mismatch for " << gname << ": expected [" << cols << "," << rows << "," << num_experts << "]\n";
                return 1;
            }
            const uint64_t need_bytes = static_cast<uint64_t>(num_experts) * rows * (cols / 256) * q4m::vnni::moe_fmt_block_bytes(fmt);
            std::error_code sec;
            const uint64_t fsz = fs::file_size(gt.file_path, sec);
            if (sec || gt.abs_offset > fsz || need_bytes > fsz - gt.abs_offset) {
                std::cerr << "[ERROR] Tensor " << gname << " extends past EOF in " << gt.file_path.string() << "\n";
                return 1;
            }
            te.iq_fmt = fmt;
            te.iq_file = gt.file_path;
            te.iq_abs_offset = gt.abs_offset;
            te.iq_bytes = need_bytes;
            te.out_name = te.in_name.substr(0, te.in_name.size() - 7) + q4m::vnni::moe_fmt_suffix(fmt);
        } else if (te.quant_kind > 0) {
            if (bf16_src.mode == Bf16Source::Mode::NONE) {
                const int rows = (te.proj == 2) ? D : inter, cols = (te.proj == 2) ? inter : D;
                const std::vector<int64_t> expect_shape = {
                    static_cast<int64_t>(num_experts) * (rows / 32),
                    static_cast<int64_t>(cols / 256),
                    static_cast<int64_t>(q4m::vnni::Q4K_BLK_BYTES)
                };
                const uint64_t expect_q4k = (uint64_t)num_experts * (rows / 32) * (cols / 256) * q4m::vnni::Q4K_BLK_BYTES;
                if (te.dtype != "I8" || te.shape != expect_shape || (te.in_end - te.in_begin) != expect_q4k) {
                    std::cerr << "[ERROR] Unexpected Q4_K input tensor " << k << ": dtype=" << te.dtype
                              << " bytes=" << (te.in_end - te.in_begin) << " expected_bytes=" << expect_q4k
                              << " expected_shape=[" << expect_shape[0] << "," << expect_shape[1] << "," << expect_shape[2] << "]\n";
                    return 1;
                }
            }
            if (te.quant_kind == 1) te.out_name = te.in_name.substr(0, te.in_name.size() - 7) + ".q3_a32";
            else if (te.quant_kind == 2) te.out_name = te.in_name.substr(0, te.in_name.size() - 7) + ".q2_a32";
        }
        entries.push_back(std::move(te));
    }
    std::sort(entries.begin(), entries.end(), [](const TensorEntry& a, const TensorEntry& b) { return a.in_begin < b.in_begin; });

    nlohmann::json out_hdr = nlohmann::json::object();
    metadata.erase("moe_quant_source_name");
    metadata.erase("moe_quant_imatrix_file");
    metadata.erase("moe_quant_imatrix_sha256");
    metadata["moe_quant_profile"] = profile;
    metadata["moe_quant_source"] = (!iq_gguf_paths.empty()) ? "gguf_iq_direct"
                                 : (bf16_src.mode == Bf16Source::Mode::GGUF) ? "bf16_gguf"
                                 : (bf16_src.mode == Bf16Source::Mode::SAFETENSORS) ? "bf16_safetensors"
                                 : "q4k";
    metadata["moe_quant_source_files"] = join_basenames(source_files);
    metadata["moe_quant_source_bytes"] = std::to_string(source_total_bytes);
    if (!source_gguf_name.empty()) metadata["moe_quant_source_name"] = source_gguf_name;
    metadata["moe_quant_imatrix"] = im.kind;
    if (!imatrix_path.empty()) {
        metadata["moe_quant_imatrix_file"] = imatrix_path.filename().string();
        metadata["moe_quant_imatrix_sha256"] = imatrix_sha256;
    }
    out_hdr["__metadata__"] = metadata;

    uint64_t cur_off = 0;
    int n_q3 = 0, n_q2 = 0, n_iq = 0, n_copy = 0;
    for (auto& te : entries) {
        uint64_t out_bytes = te.in_end - te.in_begin;
        if (te.quant_kind == 1) {
            const int rows = (te.proj == 2) ? D : inter, cols = (te.proj == 2) ? inter : D;
            out_bytes = (uint64_t)num_experts * rows * (cols / 256) * sizeof(q4m::vnni::Q3A32SuperBlock);
            te.dtype = "U8"; te.shape = {(int64_t)out_bytes}; n_q3++;
        } else if (te.quant_kind == 2) {
            const int rows = (te.proj == 2) ? D : inter, cols = (te.proj == 2) ? inter : D;
            out_bytes = (uint64_t)num_experts * rows * (cols / 256) * sizeof(q4m::vnni::Q2A32SuperBlock);
            te.dtype = "U8"; te.shape = {(int64_t)out_bytes}; n_q2++;
        } else if (te.quant_kind == 3) {
            out_bytes = te.iq_bytes;
            te.dtype = "U8"; te.shape = {(int64_t)out_bytes}; n_iq++;
        } else { n_copy++; }
        te.out_begin = cur_off; te.out_end = cur_off + out_bytes; cur_off = te.out_end;
        out_hdr[te.out_name] = {{"dtype", te.dtype}, {"shape", te.shape}, {"data_offsets", {te.out_begin, te.out_end}}};
    }
    if (n_q3 + n_q2 + n_iq == 0) {
        std::cerr << "[ERROR] No matching Q4_K expert tensors found in " << in_path.string()
                  << " (already quantized or wrong model?)\n";
        return 1;
    }

    // Write to temporary sibling file and atomically rename on success so failures never leave a corrupt checkpoint.
    fs::path tmp_path = out_path;
    tmp_path += ".tmp";
    struct TmpCleanup {
        fs::path p;
        bool active = true;
        ~TmpCleanup() {
            if (active) {
                std::error_code ec;
                fs::remove(p, ec);
            }
        }
    } tmp_guard{tmp_path, true};

    std::string out_hdr_str = out_hdr.dump();
    out_hdr_str.append((64 - ((8 + out_hdr_str.size()) % 64)) % 64, ' ');
    const uint64_t out_hdr_len = out_hdr_str.size();
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) { std::cerr << "[ERROR] Cannot open " << tmp_path.string() << "\n"; return 1; }
    ofs.write(reinterpret_cast<const char*>(&out_hdr_len), 8);
    if (!ofs || !write_exact(ofs, out_hdr_str.data(), out_hdr_len)) {
        std::cerr << "[ERROR] Failed writing header to " << tmp_path.string() << "\n";
        return 1;
    }

    std::cout << "[PLAN] profile=" << profile << " src=" << metadata["moe_quant_source"].get<std::string>()
              << " imatrix=" << im.kind << " copy=" << n_copy << " q3_a32=" << n_q3 << " q2_a32=" << n_q2 << " iq_direct=" << n_iq
              << " out_size=" << ((8.0 + out_hdr_len + cur_off) / (1024.0 * 1024.0 * 1024.0)) << " GiB\n" << std::flush;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> copy_buf(64ull * 1024ull * 1024ull), raw_in;
    std::vector<float> bf16_f32;
    fs::path open_iq_path;
    std::ifstream iq_ifs;
    int done = 0, total = n_q3 + n_q2 + n_iq;
    for (const auto& te : entries) {
        const uint64_t in_bytes = te.in_end - te.in_begin;
        if (te.quant_kind == 0) {
            ifs.seekg(static_cast<std::streamoff>(in_data_base + te.in_begin), std::ios::beg);
            if (!ifs) { std::cerr << "[ERROR] Seek error on " << te.in_name << "\n"; return 1; }
            uint64_t rem = in_bytes;
            while (rem > 0) {
                const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, copy_buf.size()));
                if (!read_exact(ifs, copy_buf.data(), chunk)) { std::cerr << "[ERROR] Read error on " << te.in_name << "\n"; return 1; }
                if (!write_exact(ofs, copy_buf.data(), chunk)) { std::cerr << "[ERROR] Write error on " << te.out_name << "\n"; return 1; }
                rem -= chunk;
            }
            continue;
        }
        if (te.quant_kind == 3) {
            if (open_iq_path != te.iq_file) {
                iq_ifs.close();
                iq_ifs.open(te.iq_file, std::ios::binary);
                if (!iq_ifs) { std::cerr << "[ERROR] Cannot open IQ GGUF " << te.iq_file.string() << "\n"; return 1; }
                open_iq_path = te.iq_file;
            }
            iq_ifs.seekg(static_cast<std::streamoff>(te.iq_abs_offset), std::ios::beg);
            if (!iq_ifs) { std::cerr << "[ERROR] Seek error on IQ GGUF tensor " << te.out_name << "\n"; return 1; }
            uint64_t rem = te.iq_bytes;
            while (rem > 0) {
                const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, copy_buf.size()));
                if (!read_exact(iq_ifs, copy_buf.data(), chunk)) { std::cerr << "[ERROR] Read error on IQ GGUF tensor " << te.out_name << "\n"; return 1; }
                if (!write_exact(ofs, copy_buf.data(), chunk)) { std::cerr << "[ERROR] Write error on " << te.out_name << "\n"; return 1; }
                rem -= chunk;
            }
            if (++done % 15 == 0 || done == total) {
                std::cout << "  [" << done << "/" << total << "] " << te.out_name << " ("
                          << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s)\n" << std::flush;
            }
            continue;
        }

        const int rows = (te.proj == 2) ? D : inter, cols = (te.proj == 2) ? inter : D;
        const size_t stride = static_cast<size_t>(rows) * (cols / 256);
        const bool from_bf16 = (bf16_src.mode != Bf16Source::Mode::NONE);
        size_t sz_per_exp = 0;
        if (from_bf16) {
            if (!bf16_src.load_experts_f32(te.lid, te.proj, num_experts, rows, cols, bf16_f32, err)) {
                std::cerr << "[ERROR] " << err << "\n";
                return 1;
            }
        } else {
            ifs.seekg(static_cast<std::streamoff>(in_data_base + te.in_begin), std::ios::beg);
            if (!ifs) { std::cerr << "[ERROR] Seek error on " << te.in_name << "\n"; return 1; }
            raw_in.resize(static_cast<size_t>(in_bytes));
            if (!read_exact(ifs, raw_in.data(), in_bytes)) { std::cerr << "[ERROR] Read error on " << te.in_name << "\n"; return 1; }
            sz_per_exp = static_cast<size_t>(in_bytes) / static_cast<size_t>(num_experts);
        }
        const size_t f32_per_exp = static_cast<size_t>(rows) * cols;

        if (te.quant_kind == 1) {
            std::vector<q4m::vnni::Q3A32SuperBlock> out_q3(static_cast<size_t>(num_experts) * stride);
            #pragma omp parallel for schedule(static)
            for (int e = 0; e < num_experts; ++e) {
                const float* imp = im.get(te.lid, te.proj, e);
                if (from_bf16) {
                    const float* src = bf16_f32.data() + static_cast<size_t>(e) * f32_per_exp;
                    auto* dst = out_q3.data() + static_cast<size_t>(e) * stride;
                    for (int r = 0; r < rows; ++r)
                        q4m::vnni::quantize_row_q3_a32(dst + static_cast<size_t>(r) * (cols / 256),
                                                       src + static_cast<size_t>(r) * cols, cols, imp);
                } else {
                    q4m::vnni::convert_flm_q4k_to_q3_a32(out_q3.data() + static_cast<size_t>(e) * stride,
                                                         raw_in.data() + static_cast<size_t>(e) * sz_per_exp, rows, cols, imp);
                }
            }
            if (!write_exact(ofs, out_q3.data(), static_cast<uint64_t>(out_q3.size()) * sizeof(q4m::vnni::Q3A32SuperBlock))) {
                std::cerr << "[ERROR] Write error on " << te.out_name << "\n";
                return 1;
            }
        } else {
            std::vector<q4m::vnni::Q2A32SuperBlock> out_q2(static_cast<size_t>(num_experts) * stride);
            #pragma omp parallel for schedule(static)
            for (int e = 0; e < num_experts; ++e) {
                const float* imp = im.get(te.lid, te.proj, e);
                if (from_bf16) {
                    const float* src = bf16_f32.data() + static_cast<size_t>(e) * f32_per_exp;
                    auto* dst = out_q2.data() + static_cast<size_t>(e) * stride;
                    for (int r = 0; r < rows; ++r)
                        q4m::vnni::quantize_row_q2_a32(dst + static_cast<size_t>(r) * (cols / 256),
                                                       src + static_cast<size_t>(r) * cols, cols, imp);
                } else {
                    q4m::vnni::convert_flm_q4k_to_q2_a32(out_q2.data() + static_cast<size_t>(e) * stride,
                                                         raw_in.data() + static_cast<size_t>(e) * sz_per_exp, rows, cols, imp);
                }
            }
            if (!write_exact(ofs, out_q2.data(), static_cast<uint64_t>(out_q2.size()) * sizeof(q4m::vnni::Q2A32SuperBlock))) {
                std::cerr << "[ERROR] Write error on " << te.out_name << "\n";
                return 1;
            }
        }
        if (++done % 15 == 0 || done == total) {
            std::cout << "  [" << done << "/" << total << "] " << te.out_name << " ("
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s)\n" << std::flush;
        }
    }
    ofs.flush();
    ofs.close();
    if (!ofs) { std::cerr << "[ERROR] Flush/close error on " << tmp_path.string() << "\n"; return 1; }
    fs::rename(tmp_path, out_path, fs_ec);
    if (fs_ec) {
        std::cerr << "[ERROR] Failed renaming " << tmp_path.string() << " to " << out_path.string() << ": " << fs_ec.message() << "\n";
        return 1;
    }
    tmp_guard.active = false;
    std::cout << "[DONE] Wrote " << out_path.string() << " in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n";
    return 0;
}
