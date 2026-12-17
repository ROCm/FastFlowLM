// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file gemma4e_lora_adapter.hpp
/// \brief Gemma4-E4B LoRA adapter package loader and NPU/Host weight container.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "buffer.hpp"
#include "gemma4e_npu_def.hpp"
#include "lora/lora_types.hpp"
#include "npu_utils/npu_utils.hpp"
#include "typedef.hpp"

enum gemma4e_lora_proj_t : int {
    LORA_PROJ_Q = 0,
    LORA_PROJ_K = 1,
    LORA_PROJ_V = 2,
    LORA_PROJ_O = 3,
    LORA_PROJ_GATE = 4,
    LORA_PROJ_UP = 5,
    LORA_PROJ_DOWN = 6,
    LORA_PROJ_COUNT = 7,
};

enum gemma4e_lora_phase_t : int {
    LORA_PHASE_QKV = 0,
    LORA_PHASE_O = 1,
    LORA_PHASE_UPGATE = 2,
    LORA_PHASE_DOWN = 3,
    LORA_PHASE_COUNT = 4,
};

struct gemma4e_lora_phase_layout {
    uint32_t a_lo_offset = 0;  ///< bf16 offset of A[0..rb_lo-1] streamed on IT3 MM2S[0]
    uint32_t a_lo_elems = 0;
    uint32_t a_hi_offset = 0;  ///< bf16 offset of A[rb_lo..rb-1] streamed on IT3 MM2S[1]
    uint32_t a_hi_elems = 0;
    uint32_t b_offset = 0;     ///< bf16 offset of packed 10-block B packets
};

struct gemma4e_lora_proj_host {
    int in_features = 0;
    int out_features = 0;
    std::vector<bf16> a_rm;      ///< [rank, in_features] row-major for Host AVX-512
    std::vector<bf16> b_packed;  ///< [out_features/32, rank, 32] scaled B from adapter.bin
};

struct gemma4e_lora_layer {
    uint32_t enable_mask = 0;
    std::array<gemma4e_lora_proj_host, LORA_PROJ_COUNT> projs{};
    buffer<bf16> decode_bo;      ///< single device BO for A (1x) + compact B packets
};

class gemma4e_lora_adapter {
public:
    static constexpr int kRankBlock = 8;
    static constexpr int kKTile = 256;
    static constexpr int kNTile = 32;
    static constexpr int kWBlockElems = 2560;
    static constexpr int kBBlocksPerPkt = 10; // 10 * 256 = 2560 bf16 (zero padding across all ranks)
    static constexpr int kCores = 16;

    static int rb_lo(int rank_blocks) { return (rank_blocks + 1) >> 1; }
    static int rb_hi(int rank_blocks) { return rank_blocks - rb_lo(rank_blocks); }

    /// \brief Load and pack a fastflowlm_lora v1 directory for Gemma4-E4B.
    void load(
        const std::string& dir_path,
        const gemma4e_desc& desc,
        npu_app_manager* lora_app_manager
    );

    const lora_adapter_info& info() const { return info_; }
    int rank() const { return info_.rank; }
    int rank_blocks() const { return rank_blocks_; }
    std::size_t device_bytes() const { return device_bytes_; }

    const gemma4e_lora_layer& layer(int idx) const { return layers_[idx]; }
    buffer<bf16>& layer_bo(int idx) { return layers_[idx].decode_bo; }

    bool proj_enabled(int layer_idx, gemma4e_lora_proj_t proj) const {
        return (layers_[layer_idx].enable_mask & (1u << proj)) != 0;
    }

    /// \brief Compute deterministic phase A/B offsets for a (layer_type, rank_blocks, enable_mask) tuple.
    static std::array<gemma4e_lora_phase_layout, LORA_PHASE_COUNT> compute_phase_layouts(
        const gemma4e_desc& desc,
        gemma4e_layer_type_t type,
        int rank_blocks,
        uint32_t enable_mask,
        size_t* total_elems_out = nullptr
    );

private:
    lora_adapter_info info_{};
    int rank_blocks_ = 0;
    std::size_t device_bytes_ = 0;
    std::vector<gemma4e_lora_layer> layers_;
};
