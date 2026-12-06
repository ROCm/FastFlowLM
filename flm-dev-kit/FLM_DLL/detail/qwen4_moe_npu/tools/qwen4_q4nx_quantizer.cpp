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
// Scalar float decoding helpers (BF16 / F16 / F32)
// ============================================================================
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

inline void decode_row_to_f32(float* dst, const uint8_t* src, int cols, FloatDtype dt) {
    if (dt == FloatDtype::BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (int i = 0; i < cols; ++i) dst[i] = q4m::vnni::bf16_to_f32(p[i]);
    } else if (dt == FloatDtype::F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (int i = 0; i < cols; ++i) dst[i] = f16_to_f32(p[i]);
    } else {
        std::memcpy(dst, src, static_cast<size_t>(cols) * sizeof(float));
    }
}

// ============================================================================
// Minimal GGUF v2/v3 parser (supports both BF16 weights and llama.cpp imatrix)
// ============================================================================
constexpr uint32_t GGML_TYPE_F32  = 0;
constexpr uint32_t GGML_TYPE_F16  = 1;
constexpr uint32_t GGML_TYPE_BF16 = 30;

struct GgufTensor {
    std::string file_path;
    std::string name;
    std::vector<uint64_t> ne;  // GGUF order: ne[0] = fastest-varying (cols)
    uint32_t type = 0;
    uint64_t abs_offset = 0;   // absolute byte offset in file_path

    uint64_t numel() const {
        uint64_t n = 1;
        for (uint64_t d : ne) n *= d;
        return n;
    }
};

template <typename T>
bool read_pod(std::ifstream& ifs, T& out) {
    ifs.read(reinterpret_cast<char*>(&out), sizeof(T));
    return static_cast<bool>(ifs);
}

bool read_gguf_string(std::ifstream& ifs, std::string& out) {
    uint64_t len = 0;
    if (!read_pod(ifs, len) || len > (64ull << 20)) return false;
    out.resize(static_cast<size_t>(len));
    if (len > 0) ifs.read(out.data(), static_cast<std::streamsize>(len));
    return static_cast<bool>(ifs);
}

bool skip_gguf_value(std::ifstream& ifs, uint32_t vtype) {
    auto skip_n = [&](uint64_t n) -> bool {
        ifs.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        return static_cast<bool>(ifs);
    };
    switch (vtype) {
        case 0: case 1: case 7: return skip_n(1);   // UINT8, INT8, BOOL
        case 2: case 3:         return skip_n(2);   // UINT16, INT16
        case 4: case 5: case 6: return skip_n(4);   // UINT32, INT32, FLOAT32
        case 10: case 11: case 12: return skip_n(8); // UINT64, INT64, FLOAT64
        case 8: { std::string s; return read_gguf_string(ifs, s); }
        case 9: {  // ARRAY
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!read_pod(ifs, et) || !read_pod(ifs, cnt)) return false;
            if (et == 0 || et == 1 || et == 7) return skip_n(cnt);
            if (et == 2 || et == 3) return skip_n(cnt * 2);
            if (et == 4 || et == 5 || et == 6) return skip_n(cnt * 4);
            if (et == 10 || et == 11 || et == 12) return skip_n(cnt * 8);
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!skip_gguf_value(ifs, et)) return false;
            }
            return true;
        }
        default: return false;
    }
}

bool parse_gguf_file(const std::string& path, std::unordered_map<std::string, GgufTensor>& out_tensors, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { err = "cannot open GGUF: " + path; return false; }
    char magic[4] = {};
    ifs.read(magic, 4);
    if (!ifs || std::memcmp(magic, "GGUF", 4) != 0) {
        err = "not a valid GGUF file: " + path;
        return false;
    }
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!read_pod(ifs, version) || (version != 2 && version != 3) ||
        !read_pod(ifs, n_tensors) || !read_pod(ifs, n_kv)) {
        err = "corrupt GGUF header in " + path;
        return false;
    }
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!read_gguf_string(ifs, key) || !read_pod(ifs, vtype)) {
            err = "corrupt GGUF metadata in " + path;
            return false;
        }
        if (key == "general.alignment" && vtype == 4) {
            uint32_t al = 32;
            if (!read_pod(ifs, al) || al == 0) { err = "invalid general.alignment in " + path; return false; }
            alignment = al;
        } else if (key == "general.alignment" && vtype == 10) {
            uint64_t al = 32;
            if (!read_pod(ifs, al) || al == 0) { err = "invalid general.alignment in " + path; return false; }
            alignment = al;
        } else {
            if (!skip_gguf_value(ifs, vtype)) {
                err = "failed skipping GGUF metadata key '" + key + "' in " + path;
                return false;
            }
        }
    }

    std::vector<GgufTensor> local;
    local.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor gt;
        gt.file_path = path;
        uint32_t nd = 0;
        uint64_t rel_off = 0;
        if (!read_gguf_string(ifs, gt.name) || !read_pod(ifs, nd) || nd == 0 || nd > 4) {
            err = "corrupt GGUF tensor info in " + path;
            return false;
        }
        gt.ne.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            if (!read_pod(ifs, gt.ne[d])) { err = "corrupt GGUF tensor dims in " + path; return false; }
        }
        if (!read_pod(ifs, gt.type) || !read_pod(ifs, rel_off)) {
            err = "corrupt GGUF tensor type/offset in " + path;
            return false;
        }
        gt.abs_offset = rel_off;
        local.push_back(std::move(gt));
    }

    const std::streampos pos = ifs.tellg();
    if (pos < 0) { err = "tellg failed in " + path; return false; }
    const uint64_t cur = static_cast<uint64_t>(pos);
    const uint64_t data_base = ((cur + alignment - 1) / alignment) * alignment;
    for (auto& gt : local) {
        gt.abs_offset += data_base;
        out_tensors[gt.name] = std::move(gt);
    }
    return true;
}

std::vector<std::string> expand_gguf_inputs(const std::vector<std::string>& raw_paths) {
    std::vector<std::string> files;
    std::regex re_shard(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)");
    for (const auto& p : raw_paths) {
        if (fs::is_directory(p)) {
            std::vector<std::string> dir_files;
            for (const auto& ent : fs::directory_iterator(p)) {
                if (ent.is_regular_file() && ent.path().extension() == ".gguf")
                    dir_files.push_back(ent.path().string());
            }
            std::sort(dir_files.begin(), dir_files.end());
            files.insert(files.end(), dir_files.begin(), dir_files.end());
            continue;
        }
        std::smatch m;
        if (raw_paths.size() == 1 && std::regex_match(p, m, re_shard)) {
            const std::string stem = m[1].str();
            const int total = std::stoi(m[3].str());
            bool all_exist = (total > 1);
            std::vector<std::string> shards;
            for (int k = 1; k <= total && all_exist; ++k) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", k, total);
                std::string sp = stem + buf;
                if (!fs::exists(sp)) all_exist = false;
                else shards.push_back(std::move(sp));
            }
            if (all_exist && !shards.empty()) {
                files.insert(files.end(), shards.begin(), shards.end());
                continue;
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
    std::string file_path;
    FloatDtype dtype = FloatDtype::BF16;
    std::vector<int64_t> shape;
    uint64_t abs_begin = 0, abs_end = 0;
};

bool index_safetensors_path(const std::string& path, std::unordered_map<std::string, StTensor>& out_map, std::string& err) {
    std::vector<std::string> files;
    if (fs::is_directory(path)) {
        for (const auto& ent : fs::directory_iterator(path)) {
            if (ent.is_regular_file() && ent.path().extension() == ".safetensors")
                files.push_back(ent.path().string());
        }
        std::sort(files.begin(), files.end());
    } else {
        files.push_back(path);
    }
    if (files.empty()) { err = "no .safetensors files found at " + path; return false; }

    for (const auto& fp : files) {
        std::ifstream ifs(fp, std::ios::binary);
        if (!ifs) { err = "cannot open safetensors: " + fp; return false; }
        uint64_t hlen = 0;
        if (!read_pod(ifs, hlen) || hlen == 0 || hlen > (256ull << 20)) {
            err = "invalid safetensors header length in " + fp;
            return false;
        }
        std::string hstr(static_cast<size_t>(hlen), '\0');
        ifs.read(hstr.data(), static_cast<std::streamsize>(hlen));
        if (!ifs) { err = "failed reading safetensors header in " + fp; return false; }
        nlohmann::json hdr = nlohmann::json::parse(hstr);
        const uint64_t base = 8ull + hlen;
        for (auto& [k, v] : hdr.items()) {
            if (k == "__metadata__" || !v.is_object() || !v.contains("data_offsets")) continue;
            const std::string dt = v.value("dtype", "");
            FloatDtype fdt;
            if (dt == "BF16") fdt = FloatDtype::BF16;
            else if (dt == "F16") fdt = FloatDtype::F16;
            else if (dt == "F32") fdt = FloatDtype::F32;
            else continue;  // skip non-float metadata tensors
            StTensor st;
            st.file_path = fp;
            st.dtype = fdt;
            st.shape = v["shape"].get<std::vector<int64_t>>();
            const uint64_t b0 = v["data_offsets"][0].get<uint64_t>();
            const uint64_t b1 = v["data_offsets"][1].get<uint64_t>();
            if (b1 < b0) { err = "invalid data_offsets for " + k + " in " + fp; return false; }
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
    bool per_expert_up = false;
    bool per_expert_gate = false;
    bool per_expert_down = false;
    // Per layer: if per_expert_* is true -> [num_experts * cols], else -> [cols] (empty if missing)
    std::vector<std::vector<float>> up_imp, gate_imp, down_imp;

    const float* get(int lid, int proj, int eid) const {
        if (!loaded || lid < 0 || static_cast<uint32_t>(lid) >= num_layers) return nullptr;
        if (proj == 0) {
            if (!up_imp[lid].empty())
                return up_imp[lid].data() + (per_expert_up ? static_cast<size_t>(eid) * D : 0u);
            if (!gate_imp[lid].empty())
                return gate_imp[lid].data() + (per_expert_gate ? static_cast<size_t>(eid) * D : 0u);
            return nullptr;
        }
        if (proj == 1) {
            if (!gate_imp[lid].empty())
                return gate_imp[lid].data() + (per_expert_gate ? static_cast<size_t>(eid) * D : 0u);
            if (!up_imp[lid].empty())
                return up_imp[lid].data() + (per_expert_up ? static_cast<size_t>(eid) * D : 0u);
            return nullptr;
        }
        if (!down_imp[lid].empty())
            return down_imp[lid].data() + (per_expert_down ? static_cast<size_t>(eid) * inter : 0u);
        return nullptr;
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
                for (int c = 0; c < cols; ++c) mean += (ce[c] > 0.0f) ? (static_cast<double>(s[c]) / ce[c]) : 0.0;
            } else if (cnt > 0.0f) {
                for (int c = 0; c < cols; ++c) mean += static_cast<double>(s[c]) / cnt;
            }
            if (mean > 1e-12) {
                mean /= cols;
                float* d = dst.data() + static_cast<size_t>(e) * cols;
                for (int c = 0; c < cols; ++c) {
                    const double val = (counts.size() == n)
                        ? ((counts[static_cast<size_t>(e) * cols + c] > 0.0f)
                               ? (static_cast<double>(s[c]) / counts[static_cast<size_t>(e) * cols + c])
                               : 0.0)
                        : (static_cast<double>(s[c]) / cnt);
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
        double mean = 0.0;
        for (int c = 0; c < cols; ++c) mean += sum2[c];
        if (mean > 1e-12) {
            mean /= cols;
            for (int c = 0; c < cols; ++c) {
                dst[c] = static_cast<float>(std::min(100.0, std::max(0.05, static_cast<double>(sum2[c]) / mean)));
            }
        }
    }
}

bool read_gguf_f32_tensor(const GgufTensor& gt, std::vector<float>& out, std::string& err) {
    if (gt.type != GGML_TYPE_F32) {
        err = "expected F32 imatrix tensor for " + gt.name + ", got ggml_type=" + std::to_string(gt.type);
        return false;
    }
    const uint64_t n = gt.numel();
    out.resize(static_cast<size_t>(n));
    std::ifstream ifs(gt.file_path, std::ios::binary);
    if (!ifs) { err = "cannot reopen " + gt.file_path; return false; }
    ifs.seekg(static_cast<std::streamoff>(gt.abs_offset), std::ios::beg);
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * sizeof(float)));
    if (!ifs) { err = "short read on imatrix tensor " + gt.name; return false; }
    return true;
}

bool load_imatrix_gguf(const std::string& path, ImatrixData& im, int num_layers, int num_experts, int D, int inter, std::string& err) {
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
            const uint64_t n = t_sum2.numel();
            if (n != static_cast<uint64_t>(cols) && n != static_cast<uint64_t>(num_experts) * cols) {
                err = "imatrix tensor '" + t_sum2.name + "' has " + std::to_string(n) +
                      " elements; expected " + std::to_string(cols) + " or " + std::to_string((uint64_t)num_experts * cols);
                return false;
            }
            std::vector<float> sum2, counts;
            if (!read_gguf_f32_tensor(t_sum2, sum2, err)) return false;
            auto it_c = tensors.find(base + ".counts");
            if (it_c != tensors.end()) {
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
    for (int l = 0; l < num_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        if (!try_load_entry({p + "ffn_up_exps.weight", p + "ffn_up_exps", p + "ffn_gate_up_exps.weight", p + "ffn_gate_up_exps"},
                            im.up_imp[l], D, im.per_expert_up)) return false;
        if (!try_load_entry({p + "ffn_gate_exps.weight", p + "ffn_gate_exps", p + "ffn_gate_up_exps.weight", p + "ffn_gate_up_exps"},
                            im.gate_imp[l], D, im.per_expert_gate)) return false;
        if (!try_load_entry({p + "ffn_down_exps.weight", p + "ffn_down_exps"},
                            im.down_imp[l], inter, im.per_expert_down)) return false;
        if (!im.up_imp[l].empty()) loaded_tensors++;
        if (!im.gate_imp[l].empty()) loaded_tensors++;
        if (!im.down_imp[l].empty()) loaded_tensors++;
    }
    if (loaded_tensors == 0) {
        err = "GGUF imatrix contains no matching blk.<L>.ffn_{up,gate,down}_exps*.in_sum2 tensors: " + path;
        return false;
    }
    im.loaded = true;
    return true;
}

bool load_imatrix(const std::string& path, ImatrixData& im, int num_layers, int num_experts, int D, int inter, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { err = "cannot open imatrix: " + path; return false; }
    char magic[4] = {};
    ifs.read(magic, 4);
    if (!ifs) { err = "short read on imatrix header: " + path; return false; }
    if (std::memcmp(magic, "GGUF", 4) == 0) {
        ifs.close();
        return load_imatrix_gguf(path, im, num_layers, num_experts, D, inter, err);
    }

    ifs.seekg(0, std::ios::beg);
    uint32_t hdr[6] = {};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || (hdr[0] != 0x58544D49u && hdr[0] != 0x32544D49u)) {
        err = "unrecognized imatrix magic (expected GGUF, IMT2, or IMTX) in " + path;
        return false;
    }
    const bool is_imt2 = (hdr[0] == 0x32544D49u);
    im.kind = is_imt2 ? "imt2" : "imtx";
    im.num_layers = hdr[1]; im.D = hdr[2]; im.inter = hdr[3]; im.num_experts = hdr[4]; im.tokens_seen = hdr[5];
    if (static_cast<int>(im.D) != D || static_cast<int>(im.inter) != inter ||
        (is_imt2 && static_cast<int>(im.num_experts) != num_experts) ||
        im.num_layers == 0 || im.num_layers > 256) {
        err = "imatrix dimensions mismatch: file(layers=" + std::to_string(im.num_layers) +
              ", D=" + std::to_string(im.D) + ", inter=" + std::to_string(im.inter) +
              ", E=" + std::to_string(im.num_experts) + ") vs model(D=" + std::to_string(D) +
              ", inter=" + std::to_string(inter) + ", E=" + std::to_string(num_experts) + ")";
        return false;
    }
    im.per_expert_up = false;
    im.per_expert_gate = false;
    im.per_expert_down = is_imt2;
    im.up_imp.resize(im.num_layers);
    im.gate_imp.resize(im.num_layers);
    im.down_imp.resize(im.num_layers);
    const size_t dn_elems = is_imt2 ? (static_cast<size_t>(im.num_experts) * im.inter) : static_cast<size_t>(im.inter);
    for (uint32_t l = 0; l < im.num_layers; ++l) {
        im.up_imp[l].resize(im.D);
        im.down_imp[l].resize(dn_elems);
        ifs.read(reinterpret_cast<char*>(im.up_imp[l].data()), static_cast<std::streamsize>(im.D * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(im.down_imp[l].data()), static_cast<std::streamsize>(dn_elems * sizeof(float)));
        if (!ifs) {
            err = "truncated imatrix file at layer " + std::to_string(l) + ": " + path;
            return false;
        }
    }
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
            std::vector<uint8_t> raw(static_cast<size_t>(num_experts) * exp_raw_bytes);
            std::ifstream ifs(gt.file_path, std::ios::binary);
            if (!ifs) { err = "cannot open GGUF: " + gt.file_path; return false; }
            ifs.seekg(static_cast<std::streamoff>(gt.abs_offset), std::ios::beg);
            ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            if (!ifs) { err = "short read on GGUF tensor " + gt.name; return false; }

            // Fused gate_up layout in llama.cpp: rows [0..rows-1] = gate (proj==1), [rows..2*rows-1] = up (proj==0)
            const size_t row_off = (fused && proj == 0) ? (static_cast<size_t>(rows) * cols * eb) : 0u;
            #pragma omp parallel for schedule(static)
            for (int e = 0; e < num_experts; ++e) {
                const uint8_t* src = raw.data() + static_cast<size_t>(e) * exp_raw_bytes + row_off;
                float* dst = out_f32.data() + static_cast<size_t>(e) * exp_elems;
                decode_row_to_f32(dst, src, static_cast<int>(exp_elems), fdt);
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
                    if (!ifs) { err = "cannot open " + t.file_path; return false; }
                    ifs.seekg(static_cast<std::streamoff>(t.abs_begin), std::ios::beg);
                    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(need));
                    if (!ifs) { err = "short read on " + name; return false; }

                    const size_t exp_raw = static_cast<size_t>(want_r) * cols * eb;
                    const int r_base = (fused && proj == 0) ? rows : 0;  // gate first, up second
                    #pragma omp parallel for schedule(static)
                    for (int e = 0; e < num_experts; ++e) {
                        const uint8_t* src = raw.data() + static_cast<size_t>(e) * exp_raw;
                        float* dst = out_f32.data() + static_cast<size_t>(e) * exp_elems;
                        if (!transposed) {
                            decode_row_to_f32(dst, src + static_cast<size_t>(r_base) * cols * eb, static_cast<int>(exp_elems), t.dtype);
                        } else {
                            std::vector<float> tmp(static_cast<size_t>(cols) * want_r);
                            decode_row_to_f32(tmp.data(), src, static_cast<int>(cols * want_r), t.dtype);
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
                std::map<std::string, std::vector<int>> by_file;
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
                    if (!ifs) { err = "cannot open " + fp; return false; }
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
                        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
                        if (!ifs) { err = "short read on expert " + std::to_string(e) + " in " + fp; return false; }
                        decode_row_to_f32(out_f32.data() + static_cast<size_t>(e) * exp_elems, raw.data(),
                                          static_cast<int>(exp_elems), t.dtype);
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
    int quant_kind = 0;  // 0 = copy, 1 = Q3_A32_256, 2 = Q2_A32_256
    int lid = -1;
    int proj = -1;       // 0 = up, 1 = gate, 2 = down
};

bool is_valid_profile(const std::string& p) {
    return p == "q3" || p == "q3_mid" || p == "q3_all" ||
           p == "q2_hq" || p == "q2_balanced" || p == "q2" || p == "q2_sweet";
}

int select_quant_kind(const std::string& profile, int lid, int proj, int num_layers) {
    if (lid < 0 || lid >= num_layers) return 0;
    if (profile == "q3" || profile == "q3_mid") return (lid >= 4 && lid < num_layers - 4) ? 1 : 0;
    if (profile == "q3_all") return 1;
    if (profile == "q2_hq" || profile == "q2_balanced") return (lid < 4 || lid >= num_layers - 4 || proj == 2) ? 1 : 2;
    if (profile == "q2" || profile == "q2_sweet") return (lid < 4 || lid >= num_layers - 4) ? 1 : 2;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string in_path, out_path, profile, imatrix_path, bf16_st_path;
    std::vector<std::string> bf16_gguf_paths;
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
            else if (a == "--bf16-gguf") bf16_gguf_paths.push_back(next());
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
    if (in_path.empty() || out_path.empty() || profile.empty()) {
        std::cerr << "Usage: qwen4_q4nx_quantizer --in <in.q4nx> --out <out.q4nx> --profile <q3|q3_all|q2_hq|q2>\n"
                  << "       [--bf16-gguf <file_or_dir>...] [--bf16-safetensors <file_or_dir>]\n"
                  << "       [--imatrix <imatrix.gguf|imatrix.bin>] [--num-layers 40] [--num-experts 256] [--d-model 2048] [--inter 512]\n";
        return 2;
    }
    if (!is_valid_profile(profile)) {
        std::cerr << "[ERROR] Unknown --profile '" << profile << "' (valid: q3, q3_all, q2_hq, q2)\n";
        return 2;
    }
    if (!bf16_gguf_paths.empty() && !bf16_st_path.empty()) {
        std::cerr << "[ERROR] Specify at most one of --bf16-gguf or --bf16-safetensors\n";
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
        if ((fs::exists(out_path, ec) && fs::equivalent(in_path, out_path, ec)) || (!pi.empty() && pi == po)) {
            std::cerr << "[ERROR] --in and --out refer to the same file (" << in_path << "); refusing to overwrite in place\n";
            return 2;
        }
    }

    std::string err;
    Bf16Source bf16_src;
    if (!bf16_gguf_paths.empty()) {
        const auto files = expand_gguf_inputs(bf16_gguf_paths);
        if (files.empty()) { std::cerr << "[ERROR] No GGUF files found\n"; return 1; }
        for (const auto& f : files) {
            if (!parse_gguf_file(f, bf16_src.gguf, err)) { std::cerr << "[ERROR] " << err << "\n"; return 1; }
        }
        bf16_src.mode = Bf16Source::Mode::GGUF;
        std::cout << "[BF16] Indexed " << files.size() << " GGUF shard(s), " << bf16_src.gguf.size() << " tensors\n";
    } else if (!bf16_st_path.empty()) {
        if (!index_safetensors_path(bf16_st_path, bf16_src.st, err)) { std::cerr << "[ERROR] " << err << "\n"; return 1; }
        bf16_src.mode = Bf16Source::Mode::SAFETENSORS;
        std::cout << "[BF16] Indexed safetensors at " << bf16_st_path << " (" << bf16_src.st.size() << " float tensors)\n";
    }

    ImatrixData im;
    if (!imatrix_path.empty()) {
        if (!load_imatrix(imatrix_path, im, num_layers, num_experts, D, inter, err)) {
            std::cerr << "[ERROR] Failed to load imatrix: " << err << "\n";
            return 1;
        }
        std::cout << "[IMATRIX] Loaded " << imatrix_path << " (format=" << im.kind
                  << ", layers=" << im.num_layers
                  << ", per_expert[up/gate/down]=" << (im.per_expert_up ? "1" : "0") << "/"
                  << (im.per_expert_gate ? "1" : "0") << "/" << (im.per_expert_down ? "1" : "0") << ")\n";
    }

    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) { std::cerr << "[ERROR] Cannot open " << in_path << "\n"; return 1; }
    uint64_t in_hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&in_hdr_len), 8);
    if (!ifs || in_hdr_len == 0 || in_hdr_len > (256ull << 20)) {
        std::cerr << "[ERROR] Corrupt or oversized safetensors header in " << in_path << " (len=" << in_hdr_len << ")\n";
        return 1;
    }
    std::string hdr_str(static_cast<size_t>(in_hdr_len), '\0');
    ifs.read(hdr_str.data(), static_cast<std::streamsize>(in_hdr_len));
    if (!ifs) { std::cerr << "[ERROR] Failed reading header of " << in_path << "\n"; return 1; }
    const uint64_t in_data_base = 8ull + in_hdr_len;
    nlohmann::json in_hdr = nlohmann::json::parse(hdr_str);

    std::vector<TensorEntry> entries;
    nlohmann::json metadata = nlohmann::json::object();
    std::regex re_layer(R"(^model\.layer\.(\d+)\.mlp\.(up|gate|down)_exps_proj\.weight$)");

    for (auto& [k, v] : in_hdr.items()) {
        if (k == "__metadata__") { metadata = v; continue; }
        if (!v.is_object() || !v.contains("data_offsets")) continue;
        TensorEntry te;
        te.in_name = te.out_name = k;
        te.dtype = v.value("dtype", "U8");
        te.shape = v["shape"].get<std::vector<int64_t>>();
        te.in_begin = v["data_offsets"][0].get<uint64_t>();
        te.in_end = v["data_offsets"][1].get<uint64_t>();
        if (te.in_end < te.in_begin) {
            std::cerr << "[ERROR] Invalid data_offsets for tensor " << k << "\n";
            return 1;
        }
        std::smatch m;
        if (std::regex_match(k, m, re_layer)) {
            te.lid = std::stoi(m[1].str());
            te.proj = (m[2].str() == "up") ? 0 : (m[2].str() == "gate" ? 1 : 2);
        }
        te.quant_kind = select_quant_kind(profile, te.lid, te.proj, num_layers);
        if (te.quant_kind > 0) {
            if (bf16_src.mode == Bf16Source::Mode::NONE) {
                const int rows = (te.proj == 2) ? D : inter, cols = (te.proj == 2) ? inter : D;
                const uint64_t expect_q4k = (uint64_t)num_experts * (rows / 32) * (cols / 256) * q4m::vnni::Q4K_BLK_BYTES;
                if (te.dtype != "I8" || (te.in_end - te.in_begin) != expect_q4k) {
                    std::cerr << "[ERROR] Unexpected Q4_K input tensor " << k << ": dtype=" << te.dtype
                              << " bytes=" << (te.in_end - te.in_begin) << " expected=" << expect_q4k << "\n";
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
    metadata["moe_quant_profile"] = profile;
    metadata["moe_quant_source"] = (bf16_src.mode == Bf16Source::Mode::GGUF) ? "bf16_gguf"
                                 : (bf16_src.mode == Bf16Source::Mode::SAFETENSORS) ? "bf16_safetensors"
                                 : "q4k";
    metadata["moe_quant_imatrix"] = im.kind;
    out_hdr["__metadata__"] = metadata;

    uint64_t cur_off = 0;
    int n_q3 = 0, n_q2 = 0, n_copy = 0;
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
        } else { n_copy++; }
        te.out_begin = cur_off; te.out_end = cur_off + out_bytes; cur_off = te.out_end;
        out_hdr[te.out_name] = {{"dtype", te.dtype}, {"shape", te.shape}, {"data_offsets", {te.out_begin, te.out_end}}};
    }

    std::string out_hdr_str = out_hdr.dump();
    out_hdr_str.append((64 - ((8 + out_hdr_str.size()) % 64)) % 64, ' ');
    const uint64_t out_hdr_len = out_hdr_str.size();
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) { std::cerr << "[ERROR] Cannot open " << out_path << "\n"; return 1; }
    ofs.write(reinterpret_cast<const char*>(&out_hdr_len), 8);
    ofs.write(out_hdr_str.data(), static_cast<std::streamsize>(out_hdr_len));
    if (!ofs) { std::cerr << "[ERROR] Failed writing header to " << out_path << "\n"; return 1; }

    std::cout << "[PLAN] profile=" << profile << " src=" << metadata["moe_quant_source"].get<std::string>()
              << " imatrix=" << im.kind << " copy=" << n_copy << " q3_a32=" << n_q3 << " q2_a32=" << n_q2
              << " out_size=" << ((8.0 + out_hdr_len + cur_off) / (1024.0 * 1024.0 * 1024.0)) << " GiB\n" << std::flush;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> copy_buf(64ull * 1024ull * 1024ull), raw_in;
    std::vector<float> bf16_f32;
    int done = 0, total = n_q3 + n_q2;
    for (const auto& te : entries) {
        const uint64_t in_bytes = te.in_end - te.in_begin;
        if (te.quant_kind == 0) {
            ifs.seekg(static_cast<std::streamoff>(in_data_base + te.in_begin), std::ios::beg);
            if (!ifs) { std::cerr << "[ERROR] Seek error on " << te.in_name << "\n"; return 1; }
            uint64_t rem = in_bytes;
            while (rem > 0) {
                const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, copy_buf.size()));
                ifs.read(reinterpret_cast<char*>(copy_buf.data()), static_cast<std::streamsize>(chunk));
                if (!ifs) { std::cerr << "[ERROR] Read error on " << te.in_name << "\n"; return 1; }
                ofs.write(reinterpret_cast<const char*>(copy_buf.data()), static_cast<std::streamsize>(chunk));
                if (!ofs) { std::cerr << "[ERROR] Write error on " << te.out_name << "\n"; return 1; }
                rem -= chunk;
            }
            continue;
        }

        const int rows = (te.proj == 2) ? D : inter, cols = (te.proj == 2) ? inter : D;
        const size_t stride = static_cast<size_t>(rows) * (cols / 256);
        const bool from_bf16 = (bf16_src.mode != Bf16Source::Mode::NONE);
        if (from_bf16) {
            if (!bf16_src.load_experts_f32(te.lid, te.proj, num_experts, rows, cols, bf16_f32, err)) {
                std::cerr << "[ERROR] " << err << "\n";
                return 1;
            }
        } else {
            ifs.seekg(static_cast<std::streamoff>(in_data_base + te.in_begin), std::ios::beg);
            if (!ifs) { std::cerr << "[ERROR] Seek error on " << te.in_name << "\n"; return 1; }
            raw_in.resize(static_cast<size_t>(in_bytes));
            ifs.read(reinterpret_cast<char*>(raw_in.data()), static_cast<std::streamsize>(in_bytes));
            if (!ifs) { std::cerr << "[ERROR] Read error on " << te.in_name << "\n"; return 1; }
        }
        const size_t sz_per_exp = static_cast<size_t>(in_bytes) / static_cast<size_t>(num_experts);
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
            ofs.write(reinterpret_cast<const char*>(out_q3.data()),
                      static_cast<std::streamsize>(out_q3.size() * sizeof(q4m::vnni::Q3A32SuperBlock)));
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
            ofs.write(reinterpret_cast<const char*>(out_q2.data()),
                      static_cast<std::streamsize>(out_q2.size() * sizeof(q4m::vnni::Q2A32SuperBlock)));
        }
        if (!ofs) { std::cerr << "[ERROR] Write error on " << te.out_name << "\n"; return 1; }
        if (++done % 15 == 0 || done == total) {
            std::cout << "  [" << done << "/" << total << "] " << te.out_name << " ("
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s)\n" << std::flush;
        }
    }
    ofs.flush();
    if (!ofs) { std::cerr << "[ERROR] Flush error on " << out_path << "\n"; return 1; }
    std::cout << "[DONE] Wrote " << out_path << " in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n";
    return 0;
}
