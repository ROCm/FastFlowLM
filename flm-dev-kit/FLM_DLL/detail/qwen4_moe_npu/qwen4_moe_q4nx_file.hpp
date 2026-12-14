// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_q4nx_file.hpp
/// \brief the safetensors container behind model.q4nx, mapped whole, tensors located in place; string metadata; every
///        tensor handed out is marked, so the loader can check that none was left over
#pragma once
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "qwen4_moe_host.hpp"
#include "tensor_utils/mapped_file.hpp"

namespace q4m {

class q4nx_file {
public:
    struct tensor {
        std::string dtype;
        std::vector<int64_t> shape;
        const u8* data = nullptr;
        size_t bytes = 0;
    };

    void open(const std::string& path) {
        path_ = path;
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("qwen4_moe: cannot open " + path);
        uint64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 8);
        std::string header(n, '\0');
        f.read(header.data(), (std::streamsize)n);
        if (!f) throw std::runtime_error("qwen4_moe: truncated header in " + path);
        const size_t size = std::filesystem::file_size(path);
        if (!map_.open(path, 0, size)) throw std::runtime_error("qwen4_moe: cannot map " + path);
        const u8* base = map_.data() + 8 + n;
        const auto j = nlohmann::json::parse(header);
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") {
                for (auto m = it.value().begin(); m != it.value().end(); ++m)
                    if (m.value().is_string()) meta_[m.key()] = m.value().get<std::string>();
                continue;
            }
            tensor t;
            t.dtype = it.value()["dtype"].get<std::string>();
            t.shape = it.value()["shape"].get<std::vector<int64_t>>();
            const auto off = it.value()["data_offsets"].get<std::vector<size_t>>();
            if (8 + n + off[1] > size) throw std::runtime_error("qwen4_moe: tensor " + it.key() + " past the end of the file");
            t.data = base + off[0];
            t.bytes = off[1] - off[0];
            tensors_[it.key()] = t;
        }
    }

    const std::string& path() const { return path_; }
    size_t count() const { return tensors_.size(); }
    bool has(const std::string& name) const { return tensors_.count(name) != 0; }

    /// \brief a `__metadata__` string (throws if missing)
    const std::string& meta(const std::string& key) const {
        const auto it = meta_.find(key);
        if (it == meta_.end()) throw std::runtime_error("qwen4_moe: " + path_ + " has no metadata " + key);
        return it->second;
    }
    int64_t meta_int(const std::string& key) const { return std::stoll(meta(key)); }

    const tensor& get(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape) const {
        const auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("qwen4_moe: " + path_ + " has no " + name);
        if (it->second.dtype != dtype || it->second.shape != shape) {
            std::string s;
            for (auto d : it->second.shape) s += std::to_string(d) + ",";
            throw std::runtime_error("qwen4_moe: " + name + " is " + it->second.dtype + " (" + s + "), expected " + dtype);
        }
        used_.insert(name);
        return it->second;
    }

    const float* f32(const std::string& name, const std::vector<int64_t>& shape) const {
        return reinterpret_cast<const float*>(get(name, "F32", shape).data);
    }
    const u16* bf16(const std::string& name, const std::vector<int64_t>& shape) const {
        return reinterpret_cast<const u16*>(get(name, "BF16", shape).data);
    }
    const int64_t* i64(const std::string& name, const std::vector<int64_t>& shape) const {
        return reinterpret_cast<const int64_t*>(get(name, "I64", shape).data);
    }
    qmat q(const std::string& name, qfmt fmt, int N, int K) const {
        qmat m{fmt, N, K, nullptr};
        m.data = get(name, "I8", {N / QROWS, K / QCOLS, (int64_t)m.block_bytes()}).data;
        return m;
    }
    const u8* raw_u8(const std::string& name, size_t expect_bytes) const {
        const auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("qwen4_moe: " + path_ + " has no " + name);
        if (it->second.bytes != expect_bytes)
            throw std::runtime_error("qwen4_moe: " + name + " has " + std::to_string(it->second.bytes) +
                                     " B, expected " + std::to_string(expect_bytes));
        used_.insert(name);
        return it->second.data;
    }

    size_t used() const { return used_.size(); }
    /// \brief tensors never handed out
    std::vector<std::string> unused() const {
        std::vector<std::string> r;
        for (const auto& kv : tensors_)
            if (!used_.count(kv.first)) r.push_back(kv.first);
        return r;
    }

private:
    std::string path_;
    mapped_file map_;
    std::map<std::string, tensor> tensors_;
    std::map<std::string, std::string> meta_;
    mutable std::set<std::string> used_;
};

}  // namespace q4m
