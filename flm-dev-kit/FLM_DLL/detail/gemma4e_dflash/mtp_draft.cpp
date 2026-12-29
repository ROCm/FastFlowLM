// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file mtp_draft.cpp
/// \brief Gemma4-E4B MTP assistant execution on Host and NPU (`mtp_weight.q4nx`).

#include <array>
#include "mtp_draft.hpp"
#include "nlohmann/json.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/safe_tensors.hpp"
#if !defined(FLM_USE_HRX)
#include "launch/txn/elf.hpp"
#endif
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <span>
#include <stdexcept>
#include <tuple>
#if defined(__AVX512F__) || defined(_MSC_VER)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace flm_mtp {

namespace {

constexpr uint32_t kAssistantHidden = 256;
constexpr uint32_t kVocabSize = 262144;
// Locked RTP address matching FLM_Xclbin/Gemma4/mtp_assistant* (use_address=4096 resolves to 4128 in aie-assign-buffer-addresses).
constexpr uint32_t kDefaultRtpAddr = 4128;

// Opcodes matching FLM_Xclbin/Gemma4/mtp_assistant_ops/kernels/mtp_ops.cc.
enum class mtp_op : uint32_t {
    rope = 1,
    gelu_mul = 2,
    base_head_norm = 7,
};

// Optional local-build override when `<name>_rtp_addresses.txt` sits beside the xclbin.
std::map<std::string, uint32_t> load_rtp_overrides(const std::filesystem::path& path) {
    std::map<std::string, uint32_t> out;
    if (std::ifstream stream(path); stream) {
        std::string name;
        uint32_t addr = 0;
        while (stream >> name >> addr)
            out[name] = addr;
    }
    return out;
}

bytes load_raw_tensor(SafeTensors& sf, const std::string& name, size_t expected_bytes) {
    if (!sf.has_tensor(name))
        throw std::runtime_error("mtp_weight.q4nx missing tensor: " + name);
    if (sf.get_tensor_metadata(name).byte_size != expected_bytes)
        throw std::runtime_error("mtp_weight.q4nx size mismatch for " + name);
    bytes buf(expected_bytes);
    sf.load_weights(buf, name);
    return buf;
}

std::vector<bf16> load_bf16_vec(SafeTensors& sf, const std::string& name, size_t elems) {
    bytes buf = load_raw_tensor(sf, name, elems * sizeof(bf16));
    std::vector<bf16> out(elems);
    std::memcpy(out.data(), buf.data(), buf.size());
    return out;
}

std::vector<int> parse_stop_ids(const nlohmann::json& meta, const nlohmann::json& cfg) {
    if (meta.contains("draft_stop_token_ids") && meta["draft_stop_token_ids"].is_string()) {
        auto parsed = nlohmann::json::parse(meta["draft_stop_token_ids"].get<std::string>());
        if (parsed.is_array())
            return parsed.get<std::vector<int>>();
    }
    const auto& eos = cfg.at("text_config").at("eos_token_id");
    return eos.is_array() ? eos.get<std::vector<int>>() : std::vector<int>{eos.get<int>()};
}

// Ordered host matvec for small `n32_k256_kmajor` matrices (matches mtp_projection.cc FP32 FMA + RNE).
class host_dense {
public:
    host_dense() = default;

    host_dense(uint32_t n, uint32_t k, const bf16* packed) : n_(n), k_(k) {
        const size_t total = size_t(n) * k;
        weight_.resize(total);
        for (size_t i = 0; i < total; ++i)
            weight_[i] = float(packed[i]);
    }

    std::vector<bf16> run(std::span<const bf16> input) const {
        std::vector<bf16> result(n_);
        std::vector<float> x(k_);
        for (uint32_t i = 0; i < k_; ++i)
            x[i] = float(input[i]);

        for (uint32_t block = 0; block < n_ / 32; ++block) {
            const float* w = weight_.data() + uint64_t(block) * k_ * 32;
#if defined(__AVX512F__) || defined(_MSC_VER)
            auto a = _mm512_setzero_ps();
            auto b = _mm512_setzero_ps();
            for (uint32_t k = 0; k < k_; ++k) {
                const auto v = _mm512_set1_ps(x[k]);
                a = _mm512_fmadd_ps(_mm512_loadu_ps(w + k * 32), v, a);
                b = _mm512_fmadd_ps(_mm512_loadu_ps(w + k * 32 + 16), v, b);
            }
            alignas(64) float values[32];
            _mm512_store_ps(values, a);
            _mm512_store_ps(values + 16, b);
            for (uint32_t i = 0; i < 32; ++i)
                result[block * 32 + i] = bf16(values[i]);
#else
            float values[32] = {};
            for (uint32_t k = 0; k < k_; ++k)
                for (uint32_t i = 0; i < 32; ++i)
                    values[i] = std::fma(w[k * 32 + i], x[k], values[i]);
            for (uint32_t i = 0; i < 32; ++i)
                result[block * 32 + i] = bf16(values[i]);
#endif
        }
        return result;
    }

private:
    uint32_t n_ = 0;
    uint32_t k_ = 0;
    std::vector<float> weight_;
};

host_dense load_host_dense(SafeTensors& sf, const std::string& name, uint32_t n, uint32_t k) {
    bytes buf = load_raw_tensor(sf, name, size_t(n) * k * sizeof(bf16));
    return host_dense(n, k, reinterpret_cast<const bf16*>(buf.data()));
}

// 4-column NPU BF16 projection (`mtp_projection.xclbin`).
class npu_projection {
public:
    npu_projection(npu_xclbin_manager* npu, const std::filesystem::path& dir) {
        rtp_.fill(kDefaultRtpAddr);
        auto overrides = load_rtp_overrides(dir / "mtp_projection_rtp_addresses.txt");
        for (uint32_t col = 0; col < 4; ++col) {
            if (auto it = overrides.find("RTP_mtp_projection_2_" + std::to_string(col)); it != overrides.end())
                rtp_[col] = it->second;
        }
        manager_ = npu->register_xclbin((dir / "mtp_projection.xclbin").string());
    }

    void run(uint32_t n, uint32_t k, buffer<bf16>& input, buffer<bf16>& weights, buffer<bf16>& output) {
        auto& app = apps_[{n, k}];
        if (!app) {
            app = std::make_unique<npu_app>(manager_->create_app());
            auto* seq = app->seq();
            const uint32_t blocks = n / 128; // 4 columns x 32 output rows per block
            for (uint32_t col = 0; col < 4; ++col) {
                const auto tile = get_tile(2, col);
                seq->rtp_write(tile, rtp_[col], k / 256);
                seq->rtp_write(tile, rtp_[col] + 4, blocks);
                seq->rtp_write(tile, 0x1f000 + 16 * 6, 1); // local lock 6 doorbell
            }
            // Linear BDs avoid shim 10-bit inner-dim limits; fence each block before BD reuse.
            for (uint32_t block = 0; block < blocks; ++block) {
                for (uint32_t col = 0; col < 4; ++col) {
                    const auto shim = get_tile(0, col);
                    // BO args: 0 = input, 1 = weights, 2 = output.
                    seq->npu_dma_memcpy_nd(2, 2, S2MM, shim, bd_0, it_channel_0, {0, 0, 0, block * 128 + col * 32},
                                           {1, 1, 1, 32}, {0, 0, 0, 1});
                    seq->npu_dma_memcpy_nd(2, 1, MM2S, shim, bd_1, it_channel_1,
                                           {0, 0, 0, (block * 4 + col) * k * 32}, {1, 1, 1, k * 32}, {0, 0, 0, 1});
                    seq->npu_dma_memcpy_nd(2, 0, MM2S, shim, bd_2, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, k},
                                           {0, 0, 0, 1});
                }
                for (uint32_t col = 0; col < 4; ++col)
                    seq->npu_dma_wait(get_tile(0, col), S2MM, it_channel_0);
            }
        }
        (*app)(input, weights, output);
    }

private:
    npu_app_manager* manager_;
    std::array<uint32_t, 4> rtp_;
    std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<npu_app>> apps_;
};

// Single-core NPU vector ops (`mtp_ops.xclbin`).
class npu_ops {
public:
    npu_ops(npu_xclbin_manager* npu, const std::filesystem::path& dir) : rtp_(kDefaultRtpAddr) {
        auto overrides = load_rtp_overrides(dir / "mtp_ops_rtp_addresses.txt");
        if (auto it = overrides.find("RTP_mtp_ops_2_0"); it != overrides.end())
            rtp_ = it->second;
        manager_ = npu->register_xclbin((dir / "mtp_ops.xclbin").string());
    }

    void run(mtp_op op, uint32_t length, uint32_t dim, buffer<bf16>& x, buffer<bf16>& aux, buffer<bf16>& y) {
        auto& app = apps_[{uint32_t(op), length, dim}];
        if (!app) {
            app = std::make_unique<npu_app>(manager_->create_app());
            auto* seq = app->seq();
            seq->rtp_write(get_tile(2, 0), rtp_, uint32_t(op));
            seq->rtp_write(get_tile(2, 0), rtp_ + 4, length);
            seq->rtp_write(get_tile(2, 0), rtp_ + 8, dim);
            seq->rtp_write(get_tile(2, 0), 0x1f000 + 16 * 6, 1); // local lock 6 doorbell
            // BO args: 0 = x, 1 = aux, 2 = y (fixed 4096-BF16 packets).
            seq->npu_dma_memcpy_nd(2, 2, S2MM, get_tile(0, 0), bd_0, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, 4096},
                                   {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(2, 1, MM2S, get_tile(0, 0), bd_1, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, 4096},
                                   {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(2, 0, MM2S, get_tile(0, 0), bd_2, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, 4096},
                                   {0, 0, 0, 1});
            seq->npu_dma_wait(get_tile(0, 0), S2MM, it_channel_0);
        }
        (*app)(x, aux, y);
    }

private:
    npu_app_manager* manager_;
    uint32_t rtp_;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::unique_ptr<npu_app>> apps_;
};

// Device-derived 65536-entry BF16 GELU LUT with underflow / signed-zero NPU fallback.
class cached_gelu {
public:
    void warmup(npu_ops& ops, buffer<bf16>& x, buffer<bf16>& aux, buffer<bf16>& y) {
        if (!table_.empty())
            return;
        // Populate a temporary vector so an NPU failure mid-loop never leaves a partial table.
        std::vector<bf16> table(65536);
        for (uint32_t base = 0; base < 65536; base += 4096) {
            for (uint32_t i = 0; i < 4096; ++i) {
                const uint16_t bits = static_cast<uint16_t>(base + i);
                x[i] = (bits & 0x7fff) <= 0x4180 ? std::bit_cast<bf16>(bits) : bf16(0.f);
                aux[i] = bf16(1.f);
            }
            x.sync_to_device();
            aux.sync_to_device();
            ops.run(mtp_op::gelu_mul, 4096, 4096, x, aux, y);
            y.sync_from_device();
            std::copy_n(y.data(), 4096, table.data() + base);
        }
        table_ = std::move(table);
    }

    bool run(std::span<const bf16> gate, std::span<const bf16> up, std::vector<bf16>& output, npu_ops& ops,
             buffer<bf16>& x, buffer<bf16>& aux, buffer<bf16>& y) {
        for (size_t i = 0; i < gate.size(); ++i) {
            const uint16_t a = word(gate[i]) & 0x7fff;
            const uint16_t b = word(up[i]) & 0x7fff;
            if (a > 0x4180 || b > 0x4780 || (a < 0x80 && a != 0) || !normal_operand(b))
                return false;
        }
        warmup(ops, x, aux, y);

        output.resize(gate.size());
        std::vector<size_t> fallback;
        for (size_t i = 0; i < gate.size(); ++i) {
            const uint16_t mag = word(table_[word(gate[i])]) & 0x7fff;
            if (!mag || !normal_operand(mag) || !(word(up[i]) & 0x7fff)) {
                x[fallback.size()] = gate[i];
                aux[fallback.size()] = up[i];
                fallback.push_back(i);
            } else {
                output[i] = bf16(float(table_[word(gate[i])]) * float(up[i]));
            }
        }
        if (!fallback.empty()) {
            const uint32_t n = static_cast<uint32_t>(fallback.size());
            // Bucket into fixed fallback sizes so npu_ops stays bounded without running 4096 scalar ops.
            const uint32_t padded = n <= 64u ? 64u : (n <= 256u ? 256u : (n <= 2048u ? 2048u : 4096u));
            std::fill(x.data() + n, x.data() + padded, bf16(0.f));
            std::fill(aux.data() + n, aux.data() + padded, bf16(0.f));
            x.sync_to_device();
            aux.sync_to_device();
            ops.run(mtp_op::gelu_mul, padded, padded, x, aux, y);
            y.sync_from_device();
            for (size_t i = 0; i < fallback.size(); ++i)
                output[fallback[i]] = y[i];
        }
        return true;
    }

private:
    static uint16_t word(bf16 v) { return std::bit_cast<uint16_t>(v); }
    static bool normal_operand(uint16_t mag) { return mag == 0 || mag >= 0x2000; }
    std::vector<bf16> table_;
};

// 4-head NPU attention (`mtp_attention.xclbin`), caching packed KV tiles per prefix snapshot.
class npu_attention {
    struct cache_entry {
        buffer<bf16> weights;
        std::shared_ptr<const buffer<bf16>> storage;
    };

public:
    npu_attention(npu_xclbin_manager* npu, const std::filesystem::path& dir) {
        rtp_.fill(kDefaultRtpAddr);
        auto overrides = load_rtp_overrides(dir / "mtp_attention_rtp_addresses.txt");
        for (uint32_t col = 0; col < 4; ++col) {
            if (auto it = overrides.find("RTP_mtp_attention_2_" + std::to_string(col)); it != overrides.end())
                rtp_[col] = it->second;
        }
        manager_ = npu->register_xclbin((dir / "mtp_attention.xclbin").string());
        input_ = npu->create_bo_buffer<bf16>(4 * 512);
        output_ = npu->create_bo_buffer<bf16>(4 * 512);
        for (auto& entry : cache_)
            entry.weights = npu->create_bo_buffer<bf16>(4 * 2 * kMaxAssistantContext * 512);
    }

    std::vector<bf16> run(const std::vector<bf16>& query, const shared_kv_view& kv) {
        const uint32_t d = kv.head_dim;
        const uint32_t length = kv.valid_length;
        const uint32_t score_rows = (length + 127) / 128 * 128;
        const uint32_t width = (length + 255) / 256 * 256;
        const uint32_t per_head = (score_rows + width) * d;

        const uint32_t slot = d == 256 ? 0 : 1;
        auto& cache = cache_[slot];
        if (cache.storage != kv.storage) {
            auto* weights = cache.weights.data();
            std::fill(weights, weights + 4 * per_head, bf16(0.f));
            const auto* src = kv.storage->data();
            for (uint32_t head = 0; head < 4; ++head) {
                const uint32_t kvhead = head / 2; // 4 Q heads share 2 KV heads (GQA 2:1)
                for (uint32_t tok = 0; tok < length; ++tok) {
                    const uint32_t kv_slot = (kv.first_slot + tok) % kv.capacity;
                    for (uint32_t col = 0; col < d; ++col) {
                        const uint64_t k_idx =
                            (uint64_t(tok / 32) * (d / 256) + col / 256) * 8192 + (col % 256) * 32 + tok % 32;
                        const uint64_t v_idx =
                            (uint64_t(col / 32) * (width / 256) + tok / 256) * 8192 + (tok % 256) * 32 + col % 32;
                        weights[uint64_t(head) * per_head + k_idx] = src[(uint64_t(kv_slot) * 2 + kvhead) * d + col];
                        weights[uint64_t(head) * per_head + score_rows * d + v_idx] =
                            src[kv.v_offset_elements + (uint64_t(kv_slot) * 2 + kvhead) * d + col];
                    }
                }
            }
            cache.weights.sync_to_device();
            cache.storage = kv.storage;
        }

        auto& app = apps_[slot];
        if (!app) {
            app = std::make_unique<npu_app>(manager_->create_app());
#if !defined(FLM_USE_HRX)
            // Sequence length changes each cycle; direct ELF emission is ~7x faster than aiebu.
            app->set_elf_writer([](const uint32_t* w, size_t n) {
                return launch::txn::to_elf(std::vector<uint32_t>(w, w + n));
            });
#endif
        }
        if (app_lengths_[slot] != length) {
            auto* seq = app->seq();
            seq->clear_cmds();
            for (uint32_t head = 0; head < 4; ++head) {
                const auto tile = get_tile(2, head);
                const auto shim = get_tile(0, head);
                seq->rtp_write(tile, rtp_[head], length);
                seq->rtp_write(tile, rtp_[head] + 4, d);
                seq->rtp_write(tile, 0x1f000 + 16 * 6, 1); // local lock 6 doorbell
                // BO args: 0 = query, 1 = packed KV weights, 2 = head output.
                seq->npu_dma_memcpy_nd(2, 2, S2MM, shim, bd_0, it_channel_0, {0, 0, 0, head * 512}, {1, 1, 1, 512},
                                       {0, 0, 0, 1});
                seq->npu_dma_memcpy_nd(2, 1, MM2S, shim, bd_1, it_channel_1, {0, 0, 0, head * per_head},
                                       {1, 1, 1, per_head}, {0, 0, 0, 1});
                seq->npu_dma_memcpy_nd(2, 0, MM2S, shim, bd_2, it_channel_0, {0, 0, 0, head * 512}, {1, 1, 1, 512},
                                       {0, 0, 0, 1});
            }
            for (uint32_t head = 0; head < 4; ++head)
                seq->npu_dma_wait(get_tile(0, head), S2MM, it_channel_0);
            seq->cmds2seq();
            app_lengths_[slot] = length;
        }

        std::fill(input_.data(), input_.data() + input_.size(), bf16(0.f));
        for (uint32_t head = 0; head < 4; ++head)
            std::copy(query.begin() + head * d, query.begin() + (head + 1) * d, input_.data() + head * 512);
        input_.sync_to_device();
        (*app)(input_, cache.weights, output_);
        output_.sync_from_device();

        std::vector<bf16> result(4 * d);
        for (uint32_t head = 0; head < 4; ++head)
            std::copy(output_.data() + head * 512, output_.data() + head * 512 + d, result.begin() + head * d);
        return result;
    }

private:
    npu_app_manager* manager_;
    std::array<uint32_t, 4> rtp_;
    buffer<bf16> input_, output_;
    std::array<cache_entry, 2> cache_;
    std::array<std::unique_ptr<npu_app>, 2> apps_;
    std::array<uint32_t, 2> app_lengths_{0, 0};
};

std::vector<bf16> vec_add(const std::vector<bf16>& a, const std::vector<bf16>& b) {
    std::vector<bf16> out(a.size());
    for (size_t i = 0; i < a.size(); ++i)
        out[i] = bf16(float(a[i]) + float(b[i]));
    return out;
}

// Host 4-head full attention (GQA 2:1, d=512) over zero-copy target KV planes for prefixes > kMaxAssistantContext.
// Uses fixed static chunking and deterministic reduction order so seeded requests stay bit-reproducible.
std::vector<bf16> host_full_attention(const std::vector<bf16>& query, const shared_kv_view& kv) {
    constexpr uint32_t d = 512;
    constexpr uint32_t kStride = 2 * d; // 2 KV heads, token-major [L][2][512]
    const uint32_t length = kv.valid_length;
    const bf16* raw_k = kv.raw_k;
    const bf16* raw_v = kv.raw_v;

    alignas(64) float qf[4][d];
    for (uint32_t h = 0; h < 4; ++h)
        for (uint32_t c = 0; c < d; ++c)
            qf[h][c] = float(query[h * d + c]);

    std::vector<float> scores(size_t(4) * length);

#ifdef _OPENMP
    [[maybe_unused]] const int n_threads = std::clamp(omp_get_max_threads(), 1, 8);
#else
    [[maybe_unused]] const int n_threads = 1;
#endif

#if defined(__AVX512F__) || defined(_MSC_VER)
    auto load_bf16_16 = [](const bf16* p) -> __m512 {
        return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
    };
#endif

    // Stage 1: QK^T (each KV head row read once for its 2 query heads).
    // Signed 32-bit int loop index is required by MSVC /openmp (OpenMP 2.0).
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads) if (length >= 2048)
#endif
    for (int tok = 0; tok < static_cast<int>(length); ++tok) {
        const bf16* k_tok = raw_k + size_t(tok) * kStride;
        for (uint32_t kvh = 0; kvh < 2; ++kvh) {
            const bf16* k_row = k_tok + kvh * d;
            const float* q0 = qf[kvh * 2];
            const float* q1 = qf[kvh * 2 + 1];
#if defined(__AVX512F__) || defined(_MSC_VER)
            __m512 s0a = _mm512_setzero_ps(), s0b = _mm512_setzero_ps();
            __m512 s1a = _mm512_setzero_ps(), s1b = _mm512_setzero_ps();
            for (uint32_t c = 0; c < d; c += 32) {
                const __m512 ka = load_bf16_16(k_row + c);
                const __m512 kb = load_bf16_16(k_row + c + 16);
                s0a = _mm512_fmadd_ps(ka, _mm512_load_ps(q0 + c), s0a);
                s0b = _mm512_fmadd_ps(kb, _mm512_load_ps(q0 + c + 16), s0b);
                s1a = _mm512_fmadd_ps(ka, _mm512_load_ps(q1 + c), s1a);
                s1b = _mm512_fmadd_ps(kb, _mm512_load_ps(q1 + c + 16), s1b);
            }
            scores[size_t(kvh * 2) * length + size_t(tok)] = _mm512_reduce_add_ps(_mm512_add_ps(s0a, s0b));
            scores[size_t(kvh * 2 + 1) * length + size_t(tok)] = _mm512_reduce_add_ps(_mm512_add_ps(s1a, s1b));
#else
            float s0 = 0.f, s1 = 0.f;
            for (uint32_t c = 0; c < d; ++c) {
                const float kv_val = float(k_row[c]);
                s0 = std::fma(kv_val, q0[c], s0);
                s1 = std::fma(kv_val, q1[c], s1);
            }
            scores[size_t(kvh * 2) * length + size_t(tok)] = s0;
            scores[size_t(kvh * 2 + 1) * length + size_t(tok)] = s1;
#endif
        }
    }

    // Stage 2: Softmax over [0, length) per head.
    for (uint32_t h = 0; h < 4; ++h) {
        float* row = scores.data() + size_t(h) * length;
        float max_v = row[0];
        for (uint32_t i = 1; i < length; ++i)
            if (row[i] > max_v)
                max_v = row[i];
        float sum = 0.f;
        for (uint32_t i = 0; i < length; ++i) {
            const float diff = row[i] - max_v;
            const float e = diff < -88.f ? 0.f : std::exp(diff);
            row[i] = e;
            sum += e;
        }
        const float inv = sum > 0.f ? 1.f / sum : 0.f;
        for (uint32_t i = 0; i < length; ++i)
            row[i] *= inv;
    }

    // Stage 3: P * V with fixed chunk count and deterministic reduction order.
    constexpr int kChunks = 8;
    const int n_chunks = length >= 2048 ? kChunks : 1;
    std::vector<float> partials(size_t(n_chunks) * 4 * d, 0.f);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads) if (n_chunks > 1)
#endif
    for (int ch = 0; ch < n_chunks; ++ch) {
        const uint32_t t0 = uint32_t(uint64_t(ch) * length / n_chunks);
        const uint32_t t1 = uint32_t(uint64_t(ch + 1) * length / n_chunks);
        alignas(64) float acc[4][d] = {};
        for (uint32_t tok = t0; tok < t1; ++tok) {
            const bf16* v_tok = raw_v + size_t(tok) * kStride;
            for (uint32_t kvh = 0; kvh < 2; ++kvh) {
                const float p0 = scores[size_t(kvh * 2) * length + tok];
                const float p1 = scores[size_t(kvh * 2 + 1) * length + tok];
                if (p0 == 0.f && p1 == 0.f)
                    continue;
                const bf16* v_row = v_tok + kvh * d;
                float* a0 = acc[kvh * 2];
                float* a1 = acc[kvh * 2 + 1];
#if defined(__AVX512F__) || defined(_MSC_VER)
                const __m512 vp0 = _mm512_set1_ps(p0);
                const __m512 vp1 = _mm512_set1_ps(p1);
                for (uint32_t c = 0; c < d; c += 16) {
                    const __m512 vv = load_bf16_16(v_row + c);
                    _mm512_store_ps(a0 + c, _mm512_fmadd_ps(vv, vp0, _mm512_load_ps(a0 + c)));
                    _mm512_store_ps(a1 + c, _mm512_fmadd_ps(vv, vp1, _mm512_load_ps(a1 + c)));
                }
#else
                for (uint32_t c = 0; c < d; ++c) {
                    const float vv = float(v_row[c]);
                    a0[c] = std::fma(vv, p0, a0[c]);
                    a1[c] = std::fma(vv, p1, a1[c]);
                }
#endif
            }
        }
        std::memcpy(partials.data() + size_t(ch) * 4 * d, acc, sizeof(acc));
    }

    std::vector<bf16> result(4 * d);
    for (uint32_t idx = 0; idx < 4 * d; ++idx) {
        float sum = partials[idx];
        for (int ch = 1; ch < n_chunks; ++ch)
            sum += partials[size_t(ch) * 4 * d + idx];
        result[idx] = bf16(sum);
    }
    return result;
}

std::vector<bf16> vec_scale(const std::vector<bf16>& a, bf16 s) {
    std::vector<bf16> out(a.size());
    for (size_t i = 0; i < a.size(); ++i)
        out[i] = bf16(float(a[i]) * float(s));
    return out;
}

std::array<uint16_t, 32> top32_centroids(const std::vector<bf16>& scores) {
    std::vector<uint16_t> order(scores.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 32, order.end(), [&](uint16_t lhs, uint16_t rhs) {
        return float(scores[lhs]) != float(scores[rhs]) ? float(scores[lhs]) > float(scores[rhs]) : lhs < rhs;
    });
    std::array<uint16_t, 32> top{};
    std::copy_n(order.begin(), 32, top.begin());
    return top;
}

} // namespace

struct mtp_draft::Impl {
    std::vector<int> stop_ids;
    std::vector<int64_t> token_ordering;
    std::map<std::string, std::vector<bf16>> vectors;
    std::map<std::string, host_dense> dense;
    std::vector<bf16> cluster_head;
    cached_gelu gelu;

    // Device BOs declared before NPU app caches so apps destroy before their bound BOs.
    buffer<bf16> post_proj_weight;
    buffer<bf16> a, b, c;
    buffer<bf16> projection_x, projection_y, dynamic_weights;
    npu_projection projection;
    npu_ops ops;
    npu_attention attention;
    std::mutex mutex;

    Impl(npu_xclbin_manager* npu, const std::filesystem::path& package_dir, const std::filesystem::path& kernels)
        : projection(npu, kernels), ops(npu, kernels), attention(npu, kernels) {
        const auto cfg_path = package_dir / "config.json";
        const auto weight_path = package_dir / "mtp_weight.q4nx";
        if (!std::filesystem::is_regular_file(cfg_path) || !std::filesystem::is_regular_file(weight_path))
            throw std::runtime_error("Missing config.json or mtp_weight.q4nx in " + package_dir.string());

        nlohmann::json cfg;
        std::ifstream(cfg_path) >> cfg;
        if (cfg.value("model_type", "") != "gemma4_assistant" ||
            cfg.value("backbone_hidden_size", 0u) != kBackboneHidden)
            throw std::invalid_argument("MTP assistant requires a Gemma4-E4B package");

        SafeTensors sf(weight_path.string());
        stop_ids = parse_stop_ids(sf.get_metadata(), cfg);

        a = npu->create_bo_buffer<bf16>(4096);
        b = npu->create_bo_buffer<bf16>(4096);
        c = npu->create_bo_buffer<bf16>(4096);
        projection_x = npu->create_bo_buffer<bf16>(kAssistantHidden);
        projection_y = npu->create_bo_buffer<bf16>(kBackboneHidden);
        dynamic_weights = npu->create_bo_buffer<bf16>(2048 * kAssistantHidden);

        // Only post_projection.weight runs on NPU; the remaining 22 matrices stay on host.
        {
            bytes buf = load_raw_tensor(sf, "post_projection.weight", size_t(kBackboneHidden) * kAssistantHidden * 2);
            post_proj_weight = npu->create_bo_buffer<bf16>(size_t(kBackboneHidden) * kAssistantHidden);
            std::memcpy(post_proj_weight.data(), buf.data(), buf.size());
            post_proj_weight.sync_to_device();
        }

        dense.emplace("pre_projection.weight",
                      load_host_dense(sf, "pre_projection.weight", kAssistantHidden, 2 * kBackboneHidden));
        dense.emplace("masked_embedding.centroids.weight",
                      load_host_dense(sf, "masked_embedding.centroids.weight", 2048, kAssistantHidden));
        vectors.emplace("model.norm.weight", load_bf16_vec(sf, "model.norm.weight", kAssistantHidden));

        for (uint32_t layer = 0; layer < 4; ++layer) {
            const std::string p = "model.layers." + std::to_string(layer) + ".";
            const uint32_t q_dim = layer == 3 ? 2048 : 1024;
            const uint32_t q_norm_dim = layer == 3 ? 512 : 256;

            dense.emplace(p + "self_attn.q_proj.weight",
                          load_host_dense(sf, p + "self_attn.q_proj.weight", q_dim, kAssistantHidden));
            dense.emplace(p + "self_attn.o_proj.weight",
                          load_host_dense(sf, p + "self_attn.o_proj.weight", kAssistantHidden, q_dim));
            dense.emplace(p + "mlp.gate_proj.weight",
                          load_host_dense(sf, p + "mlp.gate_proj.weight", 2048, kAssistantHidden));
            dense.emplace(p + "mlp.up_proj.weight",
                          load_host_dense(sf, p + "mlp.up_proj.weight", 2048, kAssistantHidden));
            dense.emplace(p + "mlp.down_proj.weight",
                          load_host_dense(sf, p + "mlp.down_proj.weight", kAssistantHidden, 2048));

            vectors.emplace(p + "input_layernorm.weight",
                            load_bf16_vec(sf, p + "input_layernorm.weight", kAssistantHidden));
            vectors.emplace(p + "post_attention_layernorm.weight",
                            load_bf16_vec(sf, p + "post_attention_layernorm.weight", kAssistantHidden));
            vectors.emplace(p + "pre_feedforward_layernorm.weight",
                            load_bf16_vec(sf, p + "pre_feedforward_layernorm.weight", kAssistantHidden));
            vectors.emplace(p + "post_feedforward_layernorm.weight",
                            load_bf16_vec(sf, p + "post_feedforward_layernorm.weight", kAssistantHidden));
            vectors.emplace(p + "self_attn.q_norm.weight",
                            load_bf16_vec(sf, p + "self_attn.q_norm.weight", q_norm_dim));
            vectors.emplace(p + "layer_scalar", load_bf16_vec(sf, p + "layer_scalar", 1));
        }

        // Prepack centroid cluster blocks [8192, 256, 32] once for contiguous per-step copies.
        bytes ord_bytes = load_raw_tensor(sf, "masked_embedding.token_ordering", kVocabSize * sizeof(int64_t));
        token_ordering.resize(kVocabSize);
        std::memcpy(token_ordering.data(), ord_bytes.data(), ord_bytes.size());

        bytes emb_bytes = load_raw_tensor(sf, "model.embed_tokens.weight",
                                          size_t(kVocabSize) * kAssistantHidden * sizeof(bf16));
        const auto* table = reinterpret_cast<const bf16*>(emb_bytes.data());
        cluster_head.resize(size_t(kVocabSize) * kAssistantHidden);
        for (uint32_t row = 0; row < kVocabSize; ++row) {
            const int64_t id = token_ordering[row];
            if (id < 0 || id >= int64_t(kVocabSize))
                throw std::runtime_error("masked_embedding.token_ordering contains out-of-range token id");
            for (uint32_t col = 0; col < kAssistantHidden; ++col)
                cluster_head[uint64_t(row / 32) * 8192 + col * 32 + row % 32] =
                    table[uint64_t(id) * kAssistantHidden + col];
        }

        // Pre-build the 65536-entry device GELU LUT at load so Cycle 1 latency is not skewed.
        gelu.warmup(ops, a, b, c);
    }

    std::vector<bf16> run_op(mtp_op op, std::span<const bf16> input, std::span<const bf16> aux, uint32_t dim = 0) {
        if (op == mtp_op::gelu_mul) {
            std::vector<bf16> out;
            if (gelu.run(input, aux, out, ops, a, b, c))
                return out;
        }
        std::fill(a.data(), a.data() + 4096, bf16(0.f));
        std::fill(b.data(), b.data() + 4096, bf16(0.f));
        std::copy(input.begin(), input.end(), a.data());
        std::copy(aux.begin(), aux.end(), b.data());
        a.sync_to_device();
        b.sync_to_device();
        const uint32_t len = static_cast<uint32_t>(input.size());
        ops.run(op, len, dim ? dim : len, a, b, c);
        c.sync_from_device();
        return {c.data(), c.data() + len};
    }

    std::vector<bf16> normalize(const std::vector<bf16>& input, const std::string& weight, uint32_t dim = 0) const {
        const auto& scale = vectors.at(weight);
        if (!dim)
            dim = static_cast<uint32_t>(input.size());
        // FP64 variance avoids shifting values across BF16 midpoints during recursive drafts.
        std::vector<bf16> out(input.size());
        for (size_t start = 0; start < input.size(); start += dim) {
            double sum = 0.0;
            for (uint32_t i = 0; i < dim; ++i) {
                const double v = float(input[start + i]);
                sum += v * v;
            }
            const float inv = float(1.0 / std::sqrt(sum / dim + 1e-6));
            for (uint32_t i = 0; i < dim; ++i)
                out[start + i] = bf16((float(input[start + i]) * inv) * float(scale[i]));
        }
        return out;
    }

    std::pair<int, std::vector<bf16>> step(const mtp_prefix& state, std::span<const bf16> embedding,
                                           std::span<const bf16> feedback) {
        std::vector<bf16> combined(2 * kBackboneHidden);
        std::copy(embedding.begin(), embedding.end(), combined.begin());
        std::copy(feedback.begin(), feedback.end(), combined.begin() + kBackboneHidden);

        auto h = dense.at("pre_projection.weight").run(combined);
        for (uint32_t layer = 0; layer < 4; ++layer) {
            const std::string p = "model.layers." + std::to_string(layer) + ".";
            auto residual = h;
            auto norm = normalize(h, p + "input_layernorm.weight");
            auto q = dense.at(p + "self_attn.q_proj.weight").run(norm);
            const uint32_t d = layer == 3 ? 512 : 256;
            q = normalize(q, p + "self_attn.q_norm.weight", d);

            std::vector<bf16> rope(d, bf16(0.f));
            for (uint32_t i = 0; i < d / 2; ++i) {
                // Layer 3 uses proportional RoPE (partial_rotary_factor = 0.25, theta = 1e6).
                const double freq = layer == 3 && i >= d / 8 ? 0.0 : std::pow(layer == 3 ? 1e6 : 1e4, -2.0 * i / d);
                const double angle = freq * (state.materialized_length - 1);
                rope[i] = bf16(std::cos(angle));
                rope[d / 2 + i] = bf16(std::sin(angle));
            }
            q = run_op(mtp_op::rope, q, rope, d);

            const auto& kv = layer == 3 ? state.full : state.sliding;
            auto att = kv.raw_k ? host_full_attention(q, kv) : attention.run(q, kv);
            h = dense.at(p + "self_attn.o_proj.weight").run(att);
            h = normalize(h, p + "post_attention_layernorm.weight");
            h = vec_add(h, residual);

            residual = h;
            norm = normalize(h, p + "pre_feedforward_layernorm.weight");
            auto gate = dense.at(p + "mlp.gate_proj.weight").run(norm);
            auto up = dense.at(p + "mlp.up_proj.weight").run(norm);
            auto act = run_op(mtp_op::gelu_mul, gate, up);
            h = dense.at(p + "mlp.down_proj.weight").run(act);
            h = normalize(h, p + "post_feedforward_layernorm.weight");
            h = vec_add(h, residual);
            h = vec_scale(h, vectors.at(p + "layer_scalar")[0]);
        }

        h = normalize(h, "model.norm.weight");

        // Next-step feedback projection on NPU.
        std::copy(h.begin(), h.end(), projection_x.data());
        projection_x.sync_to_device();
        projection.run(kBackboneHidden, kAssistantHidden, projection_x, post_proj_weight, projection_y);
        projection_y.sync_from_device();
        std::vector<bf16> feedback_out(projection_y.data(), projection_y.data() + kBackboneHidden);

        // Two-stage sparse head: top-32 centroids -> two 2048-row NPU matvecs -> argmax token.
        const auto clusters = top32_centroids(dense.at("masked_embedding.centroids.weight").run(h));
        int best_token = -1;
        float best_score = -std::numeric_limits<float>::infinity();
        for (uint32_t group = 0; group < 2; ++group) {
            for (uint32_t cluster = 0; cluster < 16; ++cluster)
                std::copy_n(cluster_head.data() + uint64_t(clusters[group * 16 + cluster]) * 128 * kAssistantHidden,
                            128 * kAssistantHidden, dynamic_weights.data() + cluster * 128 * kAssistantHidden);
            dynamic_weights.sync_to_device();
            projection.run(2048, kAssistantHidden, projection_x, dynamic_weights, projection_y);
            projection_y.sync_from_device();
            for (uint32_t row = 0; row < 2048; ++row) {
                const uint16_t c_idx = clusters[group * 16 + row / 128];
                const int tok = static_cast<int>(token_ordering[size_t(c_idx) * 128 + row % 128]);
                const float score = float(projection_y[row]);
                if (score > best_score || (score == best_score && tok < best_token)) {
                    best_score = score;
                    best_token = tok;
                }
            }
        }
        return {best_token, std::move(feedback_out)};
    }
};

mtp_draft::mtp_draft() = default;
mtp_draft::~mtp_draft() = default;

bool mtp_draft::load(npu_xclbin_manager* npu, const std::filesystem::path& package_dir,
                     const std::filesystem::path& kernel_dir) {
    try {
        impl_ = std::make_unique<Impl>(npu, package_dir, kernel_dir);
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mtp_draft: load failed: %s\n", e.what());
        impl_.reset();
        return false;
    }
}

bool mtp_draft::loaded() const {
    return impl_ != nullptr;
}

std::vector<int> mtp_draft::draft(const mtp_prefix& prefix, int pending_token, int steps,
                                  const std::function<std::vector<bf16>(int)>& embed_fn) {
    std::lock_guard lock(impl_->mutex);
    steps = std::clamp(steps, 1, kMaxDraftTokens);
    auto feedback = impl_->run_op(mtp_op::base_head_norm, prefix.residual_hidden, prefix.final_norm);
    std::vector<int> tokens;
    tokens.reserve(steps);
    for (int i = 0; i < steps; ++i) {
        auto emb = embed_fn(pending_token);
        auto [tok, next_feedback] = impl_->step(prefix, emb, feedback);
        tokens.push_back(tok);
        pending_token = tok;
        feedback = std::move(next_feedback);
        if (std::find(impl_->stop_ids.begin(), impl_->stop_ids.end(), tok) != impl_->stop_ids.end())
            break;
    }
    return tokens;
}

const std::vector<int>& mtp_draft::stop_token_ids() const {
    return impl_->stop_ids;
}

} // namespace flm_mtp
