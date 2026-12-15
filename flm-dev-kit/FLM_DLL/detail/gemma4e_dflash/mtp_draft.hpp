// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file mtp_draft.hpp
/// \brief Gemma4-E4B MTP assistant drafter (`config.json` + `mtp_weight.q4nx`) for `gemma4e_dflash{,_flash}`.

#pragma once

#include "buffer.hpp"
#include "typedef.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

class npu_xclbin_manager;

namespace flm_mtp {

inline constexpr int kDefaultDraftTokens = 3;
inline constexpr int kMaxDraftTokens = 7;
// NPU mtp_attention.xclbin hardware window (fixed probabilities[1024] in AIE SRAM).
// Full-attention layer 3 switches seamlessly to host AVX-512 attention above this length.
inline constexpr uint32_t kMaxAssistantContext = 1024;
inline constexpr uint32_t kBackboneHidden = 2560;

/// \brief Resolve runtime draft length K from FLM_MTP_K (clamped to 1..kMaxDraftTokens).
inline int resolve_mtp_k() {
    const char* env = std::getenv("FLM_MTP_K");
    if (!env || !env[0])
        return kDefaultDraftTokens;
    return std::clamp(std::atoi(env), 1, kMaxDraftTokens);
}

/// \brief Immutable view of one shared target KV producer for a single draft round.
///        When raw_k and raw_v are non-null (full-attention prefix > kMaxAssistantContext),
///        they reference the target's host-synced token-major [L][2][head_dim] planes directly.
struct shared_kv_view {
    std::shared_ptr<const buffer<bf16>> storage;
    const bf16* raw_k = nullptr;
    const bf16* raw_v = nullptr;
    uint64_t v_offset_elements = 0;
    uint32_t capacity = 0;
    uint32_t valid_length = 0;
    uint32_t head_dim = 0;
    uint32_t first_slot = 0;
};

struct mtp_prefix {
    uint32_t materialized_length = 0;
    std::vector<bf16> residual_hidden;
    std::vector<bf16> final_norm;
    shared_kv_view sliding;
    shared_kv_view full;
};

/// \brief Synchronize and copy a target KV producer's active token-major planes into an immutable assistant snapshot.
inline shared_kv_view snapshot_kv(buffer<bf16>& source, uint32_t length, uint32_t source_base, uint32_t source_v_offset,
                                  bool sliding) {
    const uint32_t capacity = sliding ? 512 : kMaxAssistantContext;
    const uint32_t dim = sliding ? 256 : 512;
    const uint32_t width = 2 * dim; // 2 KV heads for Gemma4-E4B
    const uint32_t valid = std::min(length, capacity);
    auto storage = std::make_shared<buffer<bf16>>(uint64_t(capacity) * width * 2);
    const uint32_t first = length - valid;
    const uint32_t value_offset = capacity * width;
    if (valid > 0) {
        const size_t row_bytes = size_t(width) * sizeof(bf16);
        const size_t src_first = size_t(first - source_base);
        const size_t range_bytes = size_t(valid) * row_bytes;
        source.sync_range_from_device_exact(src_first * row_bytes, range_bytes);
        source.sync_range_from_device_exact(size_t(source_v_offset) * sizeof(bf16) + src_first * row_bytes,
                                            range_bytes);
    }
    for (uint32_t pos = first; pos < length; ++pos) {
        const uint32_t dst = sliding ? pos % capacity : pos;
        const uint32_t src = pos - source_base;
        std::memcpy(storage->data() + uint64_t(dst) * width, source.data() + uint64_t(src) * width,
                    width * sizeof(bf16));
        std::memcpy(storage->data() + value_offset + uint64_t(dst) * width,
                    source.data() + source_v_offset + uint64_t(src) * width, width * sizeof(bf16));
    }
    return {std::move(storage), nullptr, nullptr, value_offset, capacity, valid, dim, sliding ? first % capacity : 0};
}

/// \brief Incrementally sync new global KV rows [synced_rows, length) from device and return
///        either a copied snapshot (<= kMaxAssistantContext, NPU path) or a zero-copy host view (> 1024).
inline shared_kv_view capture_full_kv(buffer<bf16>& source, uint32_t length, uint64_t source_v_offset,
                                      uint32_t& synced_rows) {
    constexpr uint32_t dim = 512;
    constexpr uint32_t width = 2 * dim; // 2 KV heads for Gemma4-E4B
    if (synced_rows > length)
        synced_rows = 0;
    if (length > synced_rows) {
        const size_t row_bytes = size_t(width) * sizeof(bf16);
        const size_t off_bytes = size_t(synced_rows) * row_bytes;
        const size_t len_bytes = size_t(length - synced_rows) * row_bytes;
        source.sync_range_from_device_exact(off_bytes, len_bytes);
        source.sync_range_from_device_exact(size_t(source_v_offset) * sizeof(bf16) + off_bytes, len_bytes);
        synced_rows = length;
    }
    if (length <= kMaxAssistantContext) {
        const uint32_t capacity = kMaxAssistantContext;
        const uint64_t value_offset = uint64_t(capacity) * width;
        auto storage = std::make_shared<buffer<bf16>>(value_offset * 2);
        if (length > 0) {
            const size_t copy_bytes = size_t(length) * width * sizeof(bf16);
            std::memcpy(storage->data(), source.data(), copy_bytes);
            std::memcpy(storage->data() + value_offset, source.data() + source_v_offset, copy_bytes);
        }
        return {std::move(storage), nullptr, nullptr, value_offset, capacity, length, dim, 0};
    }
    return {nullptr, source.data(), source.data() + source_v_offset, source_v_offset, length, length, dim, 0};
}

/// \brief Owns the 4-layer BF16 Gemma4-E4B MTP assistant, its NPU kernels, and sparse centroid head.
/// \note Attention, RoPE/GELU/base_head_norm ops, post_projection, and the two-stage centroid head
///       run on NPU; small dense layers, norms, and top-32 selection run on host with matching BF16
///       boundaries. Compiled with `-fno-fast-math` / `/fp:precise`.
class mtp_draft {
public:
    mtp_draft();
    ~mtp_draft();
    mtp_draft(const mtp_draft&) = delete;
    mtp_draft& operator=(const mtp_draft&) = delete;

    /// \brief Load `package_dir/{config.json,mtp_weight.q4nx}` and register `mtp_*.xclbin` in `kernel_dir`.
    bool load(npu_xclbin_manager* npu, const std::filesystem::path& package_dir,
              const std::filesystem::path& kernel_dir);
    bool loaded() const;

    /// \brief Generate up to `steps` (1..7) argmax draft tokens from the target prefix snapshot.
    std::vector<int> draft(const mtp_prefix& prefix, int pending_token, int steps,
                           const std::function<std::vector<bf16>(int)>& embed_fn);

    const std::vector<int>& stop_token_ids() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// \brief True when the target prefix can be drafted by the MTP assistant.
template <class Target> bool can_draft_mtp(const Target& target) {
    const auto& state = *target.spec;
    const uint32_t length = target.current_context_length;
    return state.mtp && state.mtp->loaded() && state.mtp_hidden.size() == size_t(target.D) && length > 0 &&
           state.rows_valid == 0;
}

/// \brief Synchronize and snapshot the target's shared sliding and full KV producers.
template <class Target> mtp_prefix capture_mtp_prefix(Target& target) {
    auto& state = *target.spec;
    const uint32_t length = target.current_context_length;
    mtp_prefix prefix;
    prefix.materialized_length = length;
    prefix.residual_hidden = state.mtp_hidden;
    prefix.final_norm = state.target_norm;

    auto& swa = target.kv_caches[target.last_swa_kv_cache_layer_idx];
    auto& full = target.kv_caches[target.last_global_kv_cache_layer_idx];

    prefix.sliding = snapshot_kv(swa, length, target.swa_base, target.swa_buffer_elems() / 2, true);
    prefix.full = capture_full_kv(full, length, target.kv_layout().v_offset, state.mtp_full_synced_rows);
    return prefix;
}

/// \brief Load the MTP assistant package and initialize the target's fused 8-row verify path.
template <class Target> bool load_mtp_assistant(Target& target, const std::string& directory) {
    auto& state = *target.spec;
    if (state.draft_loaded || target.D != int(kBackboneHidden) || target.npu->is_preemption_enabled())
        return false;

    target.spec_join_inject();
    const auto kernels = std::filesystem::path(target.config.exec_path) / "xclbins" / target.config.model_name;
    auto drafter = std::make_unique<mtp_draft>();
    if (!drafter->load(target.npu, directory, kernels))
        return false;

    state.mtp = std::move(drafter);
    state.mtp_k = resolve_mtp_k();
    state.logit_rows.assign(uint64_t(kMaxDraftTokens + 1) * target.vocab_size, bf16(0.f));
    state.target_norm.assign(target.x.data() + target.D, target.x.data() + 2 * target.D);
    state.swa_layers.clear();
    for (int i = 0; i < target.non_skip_layers; ++i)
        if (!target.attn_mask[i])
            state.swa_layers.push_back(i);

    state.draft_loaded = true;
    state.seq_forced = false;
    state.verify_check = false;
    target.set_context_length(0);

    if (!target.verify_load()) {
        target.verify_destroy();
        state.draft_loaded = false;
        state.mtp.reset();
        return false;
    }
    return true;
}

} // namespace flm_mtp
