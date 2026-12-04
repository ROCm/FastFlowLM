// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file dflash2_q4nx_file.hpp
/// \brief the safetensors container behind dflash_weight.q4nx, mapped whole, tensors located in place; and the Q4_K block
///        reorder of the drafter overlay's OP_PROJ8 (copies of inkling2_npu's, own namespace: no inline code is shared
///        across engine libraries)
#pragma once
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "tensor_utils/mapped_file.hpp"

namespace qwen35_dflash2 {

class q4nx_file {
public:
    struct tensor {
        std::string dtype;
        std::vector<int64_t> shape;
        const uint8_t* data = nullptr;
        size_t bytes = 0;
    };

    void open(const std::string& path) {
        path_ = path;
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("qwen3.5 dflash2: cannot open " + path);
        uint64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 8);
        std::string header(n, '\0');
        f.read(header.data(), (std::streamsize)n);
        if (!f) throw std::runtime_error("qwen3.5 dflash2: truncated header in " + path);
        const size_t size = std::filesystem::file_size(path);
        if (!map_.open(path, 0, size)) throw std::runtime_error("qwen3.5 dflash2: cannot map " + path);
        const uint8_t* base = map_.data() + 8 + n;
        const auto j = nlohmann::json::parse(header);
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            tensor t;
            t.dtype = it.value()["dtype"].get<std::string>();
            t.shape = it.value()["shape"].get<std::vector<int64_t>>();
            const auto off = it.value()["data_offsets"].get<std::vector<size_t>>();
            if (8 + n + off[1] > size) throw std::runtime_error("qwen3.5 dflash2: tensor " + it.key() + " past the end of the file");
            t.data = base + off[0];
            t.bytes = off[1] - off[0];
            tensors_[it.key()] = t;
        }
    }

    bool has(const std::string& name) const { return tensors_.count(name) != 0; }

    /// \brief the tensor of this name, whatever its dtype and shape
    const tensor& find(const std::string& name) const {
        const auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("qwen3.5 dflash2: " + path_ + " has no " + name);
        return it->second;
    }

    const uint16_t* bf16(const std::string& name, const std::vector<int64_t>& shape) const {
        const tensor& t = find(name);
        if (t.dtype != "BF16" || t.shape != shape) throw std::runtime_error("qwen3.5 dflash2: " + name + " is " + t.dtype + " of another shape, expected BF16");
        return reinterpret_cast<const uint16_t*>(t.data);
    }

private:
    std::string path_;
    mapped_file map_;
    std::map<std::string, tensor> tensors_;
};

/// \brief one Q4_K block (scales u8 [8 g][32 row], mins likewise, qs [256 col][16 B] with row 2i in the low nibble of
///        byte i, S bf16 [32], M bf16 [32]) into the NPU kernel's order. The two cores of a row pair take rows
///        16 H .. 16 H + 15 each, as 8 even and 8 odd rows (par): row = 16 H + 2 r + par. Same 4736 bytes:
///        scales u8 [H][par][g][r], mins likewise, qs [H][par][kt 32][r 8][k 8] nibbles (low first, col = 8 kt + k),
///        S bf16 [H][par][r], M likewise
inline void q4k_to_npu(uint8_t* dst, const uint8_t* src) {
    for (int H = 0; H < 2; H++)
        for (int par = 0; par < 2; par++) {
            const int hp = 2 * H + par;
            for (int r = 0; r < 8; r++) {
                const int row = 16 * H + 2 * r + par;
                for (int g = 0; g < 8; g++) {
                    dst[hp * 64 + g * 8 + r] = src[g * 32 + row];
                    dst[256 + hp * 64 + g * 8 + r] = src[256 + g * 32 + row];
                }
                std::memcpy(dst + 4608 + hp * 16 + 2 * r, src + 4608 + 2 * row, 2);
                std::memcpy(dst + 4672 + hp * 16 + 2 * r, src + 4672 + 2 * row, 2);
            }
        }
    for (int H = 0; H < 2; H++)
        for (int kt = 0; kt < 32; kt++) {
            uint8_t* d0 = dst + 512 + 2048 * H + 32 * kt;   // par 0
            uint8_t* d1 = d0 + 1024;                        // par 1
            for (int r = 0; r < 8; r++)
                for (int k = 0; k < 8; k += 2) {
                    // byte 8 H + r of a column: row 16 H + 2 r (low nibble), 16 H + 2 r + 1 (high)
                    const uint8_t a = src[512 + (8 * kt + k) * 16 + 8 * H + r], b = src[512 + (8 * kt + k + 1) * 16 + 8 * H + r];
                    d0[(r * 8 + k) / 2] = (uint8_t)((a & 0x0F) | (b << 4));
                    d1[(r * 8 + k) / 2] = (uint8_t)((a >> 4) | (b & 0xF0));
                }
        }
}

}  // namespace qwen35_dflash2
