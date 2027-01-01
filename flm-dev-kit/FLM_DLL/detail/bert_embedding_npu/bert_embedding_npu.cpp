// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bert_embedding_npu.cpp
/// \brief Fused single-dispatch int8 BERT encoder engine for AIE2P (width 384 and 768).
#include "models/bert_embedding/bert_embedding_npu.hpp"
#include "bert_embedding_seq.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace flm::bert_embed;

extern "C" int flm_bert_embedding_max_input_tokens() noexcept {
    return 512;
}

namespace {

void require_completed(ert_cmd_state st, const char* what) {
    if (st == ERT_CMD_STATE_COMPLETED) return;
    throw std::runtime_error(
        std::string("bert_embedding_npu: ") + what + " dispatch ended in state " + std::to_string(static_cast<int>(st)));
}

/// Pack [T, D] fp32 into core layout [core][k/8][token=8][8] fp32.
void pack_states_direct(const float* src, float* dst, uint32_t tokens, uint32_t d) {
    const uint32_t cores = tokens / kRows;
    const uint32_t kblocks = d / 8;
    for (uint32_t core = 0; core < cores; ++core) {
        float* c_dst = dst + static_cast<size_t>(core) * kRows * d;
        for (uint32_t kb = 0; kb < kblocks; ++kb) {
            for (uint32_t r = 0; r < kRows; ++r) {
                const float* s = src + static_cast<size_t>(core * kRows + r) * d + kb * 8;
                float* o = c_dst + static_cast<size_t>(kb * kRows + r) * 8;
                std::memcpy(o, s, 8 * sizeof(float));
            }
        }
    }
}

/// Pack [T, D] fp32 into slotted states buffer [slot*cores + core][2*osz] bytes.
void pack_states_slotted(const float* src, uint8_t* dst, uint32_t tokens, uint32_t d, uint32_t core_stride_bytes) {
    const uint32_t total_cores = tokens / kRows;
    const uint32_t kblocks = d / 8;
    std::memset(dst, 0, static_cast<size_t>(total_cores) * core_stride_bytes);
    for (uint32_t core = 0; core < total_cores; ++core) {
        float* c_dst = reinterpret_cast<float*>(dst + static_cast<size_t>(core) * core_stride_bytes);
        for (uint32_t kb = 0; kb < kblocks; ++kb) {
            for (uint32_t r = 0; r < kRows; ++r) {
                const float* s = src + static_cast<size_t>(core * kRows + r) * d + kb * 8;
                float* o = c_dst + static_cast<size_t>(kb * kRows + r) * 8;
                std::memcpy(o, s, 8 * sizeof(float));
            }
        }
    }
}

/// Unpack bert_384_256 output ([half=2][core=32][OSZ=6912 B], tokens in natural order) -> [256, 384] fp32.
void unpack_narrow_direct(const uint8_t* raw, float* dst) {
    constexpr uint32_t kOszFloats = kNarrowOsz / sizeof(float);  // 1728
    const float* fraw = reinterpret_cast<const float*>(raw);
    for (uint32_t core = 0; core < kNarrowCores; ++core) {
        for (uint32_t half = 0; half < 2; ++half) {
            const float* src = fraw + static_cast<size_t>(half * kNarrowCores + core) * kOszFloats;
            float* out = dst + static_cast<size_t>(core * kRows + half * 4) * kNarrowD;
            std::memcpy(out, src, 4 * kNarrowD * sizeof(float));
        }
    }
}

/// Unpack bert_768_128 output ([half=2][core=16][OSZ=13824 B], core layout split) -> [128, 768] fp32.
void unpack_wide_direct(const uint8_t* raw, float* dst) {
    constexpr uint32_t kCoreBytes = kRows * kWideD * sizeof(float);  // 24576
    constexpr uint32_t kRemBytes  = kCoreBytes - kWideOsz;           // 10752
    constexpr uint32_t kKblocks   = kWideD / 8;                      // 96
    std::vector<uint8_t> core_buf(kCoreBytes);
    for (uint32_t core = 0; core < kWideCores; ++core) {
        const uint8_t* h0 = raw + static_cast<size_t>(core) * kWideOsz;
        const uint8_t* h1 = raw + static_cast<size_t>(kWideCores + core) * kWideOsz;
        std::memcpy(core_buf.data(), h0, kWideOsz);
        std::memcpy(core_buf.data() + kWideOsz, h1, kRemBytes);
        const float* c_src = reinterpret_cast<const float*>(core_buf.data());
        for (uint32_t kb = 0; kb < kKblocks; ++kb) {
            for (uint32_t r = 0; r < kRows; ++r) {
                const float* s = c_src + static_cast<size_t>(kb * kRows + r) * 8;
                float* o = dst + static_cast<size_t>(core * kRows + r) * kWideD + kb * 8;
                std::memcpy(o, s, 8 * sizeof(float));
            }
        }
    }
}

/// Unpack slotted output ([total_cores][core_stride_bytes], core layout) -> [tokens, d] fp32.
void unpack_slotted(const uint8_t* raw, float* dst, uint32_t tokens, uint32_t d, uint32_t core_stride_bytes) {
    const uint32_t total_cores = tokens / kRows;
    const uint32_t kblocks = d / 8;
    for (uint32_t core = 0; core < total_cores; ++core) {
        const float* c_src = reinterpret_cast<const float*>(raw + static_cast<size_t>(core) * core_stride_bytes);
        for (uint32_t kb = 0; kb < kblocks; ++kb) {
            for (uint32_t r = 0; r < kRows; ++r) {
                const float* s = c_src + static_cast<size_t>(kb * kRows + r) * 8;
                float* o = dst + static_cast<size_t>(core * kRows + r) * d + kb * 8;
                std::memcpy(o, s, 8 * sizeof(float));
            }
        }
    }
}

}  // namespace

struct bert_embedding_npu::Impl {
    LM_Config config;
    npu_xclbin_manager* npu = nullptr;

    uint32_t hidden_size = 384;
    uint32_t num_layers  = 12;
    uint32_t vocab_size  = 30522;
    uint32_t max_pos     = 512;
    bool     wide        = false;
    bool     cls_pooling = true;

    uint32_t direct_tokens = 256;
    uint32_t slotted_tokens = 512;

    // Host embedding tables (fp32).
    buffer<f32> word_emb;
    buffer<f32> pos_emb;
    buffer<f32> type_emb;

    // NPU apps (direct short + slotted 512t).
    npu_app_manager* direct_mgr  = nullptr;
    npu_app_manager* slotted_mgr = nullptr;
    npu_app direct_app;
    npu_app slotted_app;

    // Device BOs.
    buffer<uint8_t> bo_weights;
    buffer<uint8_t> bo_mask;
    buffer<uint8_t> bo_xs_direct;
    buffer<uint8_t> bo_kv_direct;
    buffer<uint8_t> bo_out_direct;

    buffer<uint8_t> bo_ctl_slotted;
    buffer<uint8_t> bo_xs_slotted;
    buffer<uint8_t> bo_kv_slotted;

    Impl(LM_Config cfg, npu_xclbin_manager* npu_instance)
        : config(std::move(cfg)), npu(npu_instance) {
        hidden_size = config.get<uint32_t>("hidden_size", 384);
        num_layers  = config.get<uint32_t>("num_hidden_layers", 12);
        vocab_size  = config.get<uint32_t>("vocab_size", 30522);
        max_pos     = config.get<uint32_t>("max_position_embeddings", 512);
        if (max_pos > 512) max_pos = 512;

        if (hidden_size != 384 && hidden_size != 768) {
            throw std::invalid_argument(
                "bert_embedding_npu: unsupported hidden_size=" + std::to_string(hidden_size) +
                " (expected 384 or 768)");
        }
        wide = (hidden_size == 768);
        direct_tokens = wide ? kWideTokens : kNarrowTokens;
        slotted_tokens = 512;

        const std::string pool_mode = config.get<std::string>("pooling_mode", "cls");
        if (pool_mode == "cls") {
            cls_pooling = true;
        } else if (pool_mode == "mean") {
            cls_pooling = false;
        } else {
            throw std::invalid_argument("bert_embedding_npu: unsupported pooling_mode '" + pool_mode + "'");
        }

        const std::string direct_xclbin  = wide ? "bert_768_128.xclbin" : "bert_384_256.xclbin";
        const std::string slotted_xclbin = wide ? "bert_768_512.xclbin" : "bert_384_512.xclbin";

        direct_mgr = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, direct_xclbin));
        slotted_mgr = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, slotted_xclbin));
        direct_app = direct_mgr->create_app();
        slotted_app = slotted_mgr->create_app();

        // Allocate host embedding tables.
        word_emb = buffer<f32>(static_cast<size_t>(vocab_size) * hidden_size);
        pos_emb  = buffer<f32>(static_cast<size_t>(max_pos) * hidden_size);
        type_emb = buffer<f32>(hidden_size);

        // Allocate device BOs.
        const uint32_t elems_per_layer = wide ? kWideElems : kNarrowElems;
        const size_t weight_bytes = static_cast<size_t>(1 + num_layers * elems_per_layer) * kEsz;
        bo_weights = direct_mgr->create_bo_buffer<uint8_t>(weight_bytes);

        bo_mask      = direct_mgr->create_bo_buffer<uint8_t>(kEsz);
        bo_xs_direct = direct_mgr->create_bo_buffer<uint8_t>(static_cast<size_t>(direct_tokens) * hidden_size * sizeof(float));
        const size_t kv_direct_bytes = static_cast<size_t>(wide ? kWideHeads : kNarrowHeads) * 8 * 4096;
        const size_t out_direct_bytes = 2 * static_cast<size_t>(wide ? kWideCores : kNarrowCores) * (wide ? kWideOsz : kNarrowOsz);
        bo_kv_direct  = direct_mgr->create_bo_buffer<uint8_t>(kv_direct_bytes);
        bo_out_direct = direct_mgr->create_bo_buffer<uint8_t>(out_direct_bytes);

        const uint32_t slots = wide ? kWideSlots : kNarrowSlots;
        const size_t ctl_bytes = static_cast<size_t>(2 * slots) * kHsz;
        const size_t xs_slotted_bytes = static_cast<size_t>(slots) *
                                        (wide ? kWideCores * kWideCoreSlot : kNarrowCores * kNarrowCoreSlot);
        const size_t kv_slotted_bytes = static_cast<size_t>(wide ? kWideHeads : kNarrowHeads) * slots * 8 * 4096;
        bo_ctl_slotted = slotted_mgr->create_bo_buffer<uint8_t>(ctl_bytes);
        bo_xs_slotted  = slotted_mgr->create_bo_buffer<uint8_t>(xs_slotted_bytes);
        bo_kv_slotted  = slotted_mgr->create_bo_buffer<uint8_t>(kv_slotted_bytes);

        // Pre-build both control sequences once (depth is fixed for the loaded model).
        if (wide) {
            gen_bert_768_128_seq(direct_app.seq(), num_layers);
            gen_bert_768_512_seq(slotted_app.seq(), num_layers);
        } else {
            gen_bert_384_256_seq(direct_app.seq(), num_layers);
            gen_bert_384_512_seq(slotted_app.seq(), num_layers);
        }
    }

    void load_weights(Q4NX& q4nx) {
        q4nx.load_weights(word_emb, "embeddings.word");
        q4nx.load_weights(pos_emb, "embeddings.position");
        q4nx.load_weights(type_emb, "embeddings.token_type");
        q4nx.load_weights(bo_weights, "bert_fused.weights");
        bo_weights.sync_to_device();
    }

    /// Run one packed dispatch bin covering texts[begin..end), appending one pooled unit vector per text to results.
    void run_bin(const std::vector<std::vector<int>>& batch,
                 size_t begin, size_t end, bool use_slotted,
                 std::vector<std::vector<float>>& results) {
        const uint32_t capacity = use_slotted ? slotted_tokens : direct_tokens;
        std::vector<float> x_in(static_cast<size_t>(capacity) * hidden_size, 0.0f);
        std::vector<int32_t> seg(capacity, 0);
        std::vector<std::pair<uint32_t, uint32_t>> spans;
        spans.reserve(end - begin);

        uint32_t at = 0;
        const float* w_ptr = word_emb.data();
        const float* p_ptr = pos_emb.data();
        const float* t_ptr = type_emb.data();

        for (size_t idx = begin; idx < end; ++idx) {
            const auto& ids = batch[idx];
            const uint32_t len = static_cast<uint32_t>(ids.size());
            if (len == 0 || len > max_pos) {
                throw std::invalid_argument("bert_embedding_npu: sequence length out of range");
            }
            const uint32_t span_end = at + len;
            const uint32_t padded_end = ((span_end + kRows - 1) / kRows) * kRows;
            if (padded_end > capacity) {
                throw std::runtime_error("bert_embedding_npu: internal bin overflow");
            }
            const int32_t n = static_cast<int32_t>(idx - begin);
            for (uint32_t pos = 0; pos < len; ++pos) {
                const int tok = ids[pos];
                if (tok < 0 || static_cast<uint32_t>(tok) >= vocab_size) {
                    throw std::invalid_argument("bert_embedding_npu: token id out of vocabulary range");
                }
                const float* wr = w_ptr + static_cast<size_t>(tok) * hidden_size;
                const float* pr = p_ptr + static_cast<size_t>(pos) * hidden_size;
                float* dst = x_in.data() + static_cast<size_t>(at + pos) * hidden_size;
                for (uint32_t j = 0; j < hidden_size; ++j) {
                    dst[j] = wr[j] + pr[j] + t_ptr[j];
                }
                seg[at + pos] = 2 * n + 1;
            }
            for (uint32_t p = span_end; p < padded_end; ++p) {
                seg[p] = 2 * n + 2;
            }
            spans.emplace_back(at, span_end);
            at = padded_end;
        }

        std::vector<float> states(static_cast<size_t>(capacity) * hidden_size);

        if (!use_slotted) {
            std::memset(bo_mask.data(), 0, bo_mask.size());
            std::memcpy(bo_mask.data(), seg.data(), capacity * sizeof(int32_t));
            pack_states_direct(x_in.data(), reinterpret_cast<float*>(bo_xs_direct.data()), capacity, hidden_size);
            bo_mask.sync_to_device();
            bo_xs_direct.sync_to_device();

            require_completed(
                direct_app(bo_weights, bo_mask, bo_xs_direct, bo_kv_direct, bo_out_direct),
                wide ? "bert_768_128" : "bert_384_256");

            bo_out_direct.sync_from_device();
            if (wide) {
                unpack_wide_direct(bo_out_direct.data(), states.data());
            } else {
                unpack_narrow_direct(bo_out_direct.data(), states.data());
            }
        } else {
            const uint32_t slots = wide ? kWideSlots : kNarrowSlots;
            const uint32_t core_stride = wide ? kWideCoreSlot : kNarrowCoreSlot;
            std::memset(bo_ctl_slotted.data(), 0, bo_ctl_slotted.size());
            int32_t* ctl = reinterpret_cast<int32_t*>(bo_ctl_slotted.data());
            for (uint32_t first = 0; first < 2; ++first) {
                for (uint32_t slot = 0; slot < slots; ++slot) {
                    int32_t* el = ctl + static_cast<size_t>(first * slots + slot) * (kHsz / sizeof(int32_t));
                    el[0] = static_cast<int32_t>(slot);
                    el[1] = static_cast<int32_t>(first);
                    if (wide) {
                        std::memcpy(el + 16, seg.data() + slot * kWideTokens, kWideTokens * sizeof(int32_t));
                    } else {
                        std::memcpy(el + 16, seg.data(), slotted_tokens * sizeof(int32_t));
                    }
                }
            }
            pack_states_slotted(x_in.data(), bo_xs_slotted.data(), slotted_tokens, hidden_size, core_stride);
            bo_ctl_slotted.sync_to_device();
            bo_xs_slotted.sync_to_device();

            if (wide) {
                // bert_768_512 reads key segment IDs from bytes 1152..1183 of each 2048B slot in kv_scratch.
                std::memset(bo_kv_slotted.data(), 0, bo_kv_slotted.size());
                int32_t* kv32 = reinterpret_cast<int32_t*>(bo_kv_slotted.data());
                constexpr uint32_t kSegOffWords = kWideHeadBytes / sizeof(int32_t);  // 288
                for (uint32_t h = 0; h < kWideHeads; ++h) {
                    for (uint32_t slot = 0; slot < kWideSlots; ++slot) {
                        for (uint32_t core = 0; core < kWideCores; ++core) {
                            int32_t* dst = kv32 + (static_cast<size_t>((h * kWideSlots + slot) * kWideCores + core) * 512) + kSegOffWords;
                            const int32_t* src = seg.data() + slot * kWideTokens + core * kRows;
                            std::memcpy(dst, src, kRows * sizeof(int32_t));
                        }
                    }
                }
                bo_kv_slotted.sync_to_device();
            }

            require_completed(
                slotted_app(bo_weights, bo_ctl_slotted, bo_xs_slotted, bo_kv_slotted),
                wide ? "bert_768_512" : "bert_384_512");

            bo_xs_slotted.sync_from_device();
            unpack_slotted(bo_xs_slotted.data(), states.data(), slotted_tokens, hidden_size, core_stride);
        }

        // Pool (CLS or mean) and L2-normalise in fp64.
        for (const auto& [span_a, span_b] : spans) {
            std::vector<double> acc(hidden_size, 0.0);
            if (cls_pooling) {
                const float* row = states.data() + static_cast<size_t>(span_a) * hidden_size;
                for (uint32_t j = 0; j < hidden_size; ++j) acc[j] = row[j];
            } else {
                const double inv = 1.0 / static_cast<double>(span_b - span_a);
                for (uint32_t r = span_a; r < span_b; ++r) {
                    const float* row = states.data() + static_cast<size_t>(r) * hidden_size;
                    for (uint32_t j = 0; j < hidden_size; ++j) acc[j] += row[j];
                }
                for (uint32_t j = 0; j < hidden_size; ++j) acc[j] *= inv;
            }
            double sq = 0.0;
            for (double v : acc) sq += v * v;
            const double inv_norm = (sq > 0.0 && std::isfinite(sq)) ? (1.0 / std::sqrt(sq)) : 0.0;
            std::vector<float> vec(hidden_size);
            for (uint32_t j = 0; j < hidden_size; ++j) {
                vec[j] = static_cast<float>(acc[j] * inv_norm);
            }
            results.push_back(std::move(vec));
        }
    }

    std::vector<std::vector<float>> embed_batch_f32(
        const std::vector<std::vector<int>>& batch,
        const std::function<bool()>& cancelled = {}) {
        std::vector<std::vector<float>> results;
        results.reserve(batch.size());
        size_t i = 0;
        while (i < batch.size()) {
            if (cancelled && cancelled()) return {};
            auto padded = [&](size_t idx) -> uint32_t {
                const uint32_t len = static_cast<uint32_t>(batch[idx].size());
                if (len == 0 || len > max_pos) {
                    throw std::invalid_argument(
                        "bert_embedding_npu: input has " + std::to_string(len) +
                        " tokens (valid range 1.." + std::to_string(max_pos) + ")");
                }
                return ((len + kRows - 1) / kRows) * kRows;
            };

            // Measure how many consecutive texts fit in direct_tokens vs slotted_tokens (512).
            uint32_t sum_direct = 0;
            size_t end_direct = i;
            while (end_direct < batch.size()) {
                const uint32_t p = padded(end_direct);
                if (sum_direct + p > direct_tokens) break;
                sum_direct += p;
                ++end_direct;
            }

            if (end_direct == batch.size()) {
                // Entire remaining batch fits in one fast direct dispatch.
                run_bin(batch, i, end_direct, /*use_slotted=*/false, results);
                i = end_direct;
                continue;
            }

            // Pack up to 512 tokens into a slotted dispatch.
            uint32_t sum_slotted = 0;
            size_t end_slotted = i;
            while (end_slotted < batch.size()) {
                const uint32_t p = padded(end_slotted);
                if (sum_slotted + p > slotted_tokens) break;
                sum_slotted += p;
                ++end_slotted;
            }
            if (end_slotted == i) {
                throw std::invalid_argument("bert_embedding_npu: single input exceeds 512 tokens");
            }

            // If every item in [i, end_slotted) fits in direct_tokens, compare the number of
            // direct dispatches needed against the slotted-to-direct latency ratio (~4x for 768d,
            // ~2x for 384d) so short-only batches avoid the slower slotted kernel.
            bool prefer_direct = false;
            if (end_direct > i) {
                bool all_fit_direct = true;
                uint32_t direct_bins = 0;
                uint32_t cur = 0;
                for (size_t k = i; k < end_slotted; ++k) {
                    const uint32_t p = padded(k);
                    if (p > direct_tokens) {
                        all_fit_direct = false;
                        break;
                    }
                    if (cur == 0 || cur + p > direct_tokens) {
                        ++direct_bins;
                        cur = p;
                    } else {
                        cur += p;
                    }
                }
                const uint32_t slotted_cost_ratio = wide ? 4u : 2u;
                if (all_fit_direct && direct_bins <= slotted_cost_ratio) {
                    prefer_direct = true;
                }
            }

            if (prefer_direct) {
                run_bin(batch, i, end_direct, /*use_slotted=*/false, results);
                i = end_direct;
                continue;
            }

            const bool use_slotted = (sum_slotted > direct_tokens);
            run_bin(batch, i, end_slotted, use_slotted, results);
            i = end_slotted;
        }
        return results;
    }
};

bert_embedding_npu::bert_embedding_npu(LM_Config config, npu_xclbin_manager* npu_instance)
    : _impl(new Impl(std::move(config), npu_instance)) {}

bert_embedding_npu::~bert_embedding_npu() {
    delete _impl;
}

void bert_embedding_npu::load_weights(Q4NX& q4nx) {
    _impl->load_weights(q4nx);
}

buffer<bf16> bert_embedding_npu::embed(std::vector<int>& tokens) {
    auto v = _impl->embed_batch_f32({tokens});
    buffer<bf16> out(_impl->hidden_size);
    for (uint32_t i = 0; i < _impl->hidden_size; ++i) {
        out[i] = bf16(v[0][i]);
    }
    return out;
}

std::vector<float> bert_embedding_npu::embed_f32(const std::vector<int>& ids) {
    return _impl->embed_batch_f32({ids})[0];
}

std::vector<std::vector<float>> bert_embedding_npu::embed_batch_f32(
    const std::vector<std::vector<int>>& batch,
    const std::function<bool()>& cancelled) {
    return _impl->embed_batch_f32(batch, cancelled);
}

int bert_embedding_npu::max_input_tokens() const {
    return static_cast<int>(_impl->max_pos);
}

int bert_embedding_npu::embedding_dim() const {
    return static_cast<int>(_impl->hidden_size);
}
