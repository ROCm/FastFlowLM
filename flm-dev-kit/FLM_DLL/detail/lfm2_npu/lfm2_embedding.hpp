// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file lfm2_embedding.hpp
/// \brief The bf16 token table, read one row per token from a read-only mapping of model.q4nx.
#pragma once

#include "typedef.hpp"
#include "buffer.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "tensor_utils/mapped_file.hpp"
#include <cstring>
#include <string>
#include <vector>

/// Only the rows of the tokens seen so far become resident, and the OS may drop them again.
class lfm2_embedding{
private:
    size_t vocab_size;
    size_t d_model;
    size_t row_bytes;
    mapped_file mapped;
    buffer<bf16> copied; // used only when the file range cannot be mapped
    const uint8_t* table = nullptr;

public:
    lfm2_embedding(size_t vocab_size, size_t d_model)
        : vocab_size(vocab_size), d_model(d_model), row_bytes(d_model * sizeof(bf16)) {}

    void init_weights(Q4NX& q4nx, const std::string& q4nx_path, const std::string& weight_name){
        const std::string name = weight_name + ".weight";
        const tensor_metadata meta = q4nx.get_tensor_metadata(name);
        const size_t table_bytes = vocab_size * row_bytes;
        if (meta.offsets[1] - meta.offsets[0] >= table_bytes && mapped.open(q4nx_path, meta.offsets[0], table_bytes)){
            table = mapped.data();
        }
        else{
            copied = buffer<bf16>(vocab_size * d_model);
            q4nx.load_weights(copied, name);
            table = reinterpret_cast<const uint8_t*>(copied.begin());
        }
    }

    /// \brief Ask the OS to read a prompt's rows in one batch rather than one page fault at a time.
    void prefetch(const std::vector<int>& ids) const{
        for (int id : ids) mapped.will_need(static_cast<size_t>(id) * row_bytes, row_bytes);
    }

    void forward(int id, buffer<bf16>& out) const{
        std::memcpy(out.data(), table + static_cast<size_t>(id) * row_bytes, row_bytes);
    }
};
