// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_npu.cpp
/// \brief Implementation of qwen4_moe_npu (Qwen4-35B-A3B engine with CPU reference path
///        and optional gated NPU xclbin hooks).

#include "qwen4_moe_npu_detail.hpp"
#include "qwen4_lm_head_q4k.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <sys/resource.h>
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

void drop_file_page_cache(const std::string& path) {
#ifdef __linux__
    if (path.empty()) return;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
    }
#else
    (void)path;
#endif
}

void pin_hot_buffer(const void* ptr, size_t bytes, bool allow_mlock) {
#ifdef __linux__
    if (!ptr || bytes == 0) return;
    static const size_t page_sz = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = addr & ~(static_cast<uintptr_t>(page_sz) - 1u);
    const size_t len = bytes + static_cast<size_t>(addr - aligned);
    (void)::madvise(reinterpret_cast<void*>(aligned), len, MADV_WILLNEED);
    if (allow_mlock) {
        (void)::mlock(reinterpret_cast<const void*>(aligned), len);
    }
#else
    (void)ptr; (void)bytes; (void)allow_mlock;
#endif
}

std::string format_layer_name(const char* fmt, int layer_idx) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), fmt, layer_idx);
    return std::string(buf);
}

bool env_flag_enabled(const char* name) {
    const char* val = std::getenv(name);
    if (!val || val[0] == '\0') return false;
    return std::string(val) != "0" && std::string(val) != "false" && std::string(val) != "FALSE";
}

bool env_flag_explicitly_disabled(const char* name) {
    const char* val = std::getenv(name);
    if (!val || val[0] == '\0') return false;
    return std::string(val) == "0" || std::string(val) == "false" || std::string(val) == "FALSE";
}

bool meta_flag_true(const nlohmann::json& meta, const char* key) {
    if (!meta.is_object() || !meta.contains(key) || meta[key].is_null()) return false;
    if (meta[key].is_boolean()) return meta[key].get<bool>();
    if (meta[key].is_string()) {
        std::string s = meta[key].get<std::string>();
        return s == "true" || s == "1" || s == "TRUE";
    }
    return false;
}

bool meta_flag_false(const nlohmann::json& meta, const char* key) {
    if (!meta.is_object() || !meta.contains(key) || meta[key].is_null()) return false;
    if (meta[key].is_boolean()) return !meta[key].get<bool>();
    if (meta[key].is_string()) {
        std::string s = meta[key].get<std::string>();
        return s == "false" || s == "0" || s == "FALSE";
    }
    return false;
}

std::vector<int64_t> meta_parse_i64_array(const nlohmann::json& meta, const char* key) {
    std::vector<int64_t> out;
    if (!meta.is_object() || !meta.contains(key) || meta[key].is_null()) return out;
    try {
        nlohmann::json arr = meta[key].is_string()
                                 ? nlohmann::json::parse(meta[key].get<std::string>())
                                 : meta[key];
        if (arr.is_array()) {
            out.reserve(arr.size());
            for (const auto& el : arr) {
                out.push_back(el.get<int64_t>());
            }
        }
    } catch (...) {
        out.clear();
    }
    return out;
}

qwen4_cpu::WeightFormat detect_quant_format(const tensor_metadata& meta, int rows, int cols) {
    if (meta.dtype == "BF16") return qwen4_cpu::WeightFormat::BF16;
    if (meta.dtype == "F32")  return qwen4_cpu::WeightFormat::F32;
    if (meta.dtype == "FP16") return qwen4_cpu::WeightFormat::FP16;

    if (meta.dtype == "I8" || meta.dtype == "U8") {
        size_t blk_bytes = 0;
        if (!meta.shape.empty()) {
            size_t last = meta.shape.back();
            if (last == qwen4_cpu::Q4K_BLK_BYTES || last == qwen4_cpu::Q80_BLK_BYTES ||
                last == qwen4_cpu::Q40_BLK_BYTES || last == qwen4_cpu::Q41_BLK_BYTES) {
                blk_bytes = last;
            }
        }
        if (blk_bytes == 0 && rows > 0 && cols > 0) {
            size_t rb = (static_cast<size_t>(rows) + qwen4_cpu::Q4NX_ROW_BLK - 1) / qwen4_cpu::Q4NX_ROW_BLK;
            size_t cb = (static_cast<size_t>(cols) + qwen4_cpu::Q4NX_COL_BLK - 1) / qwen4_cpu::Q4NX_COL_BLK;
            if (rb * cb > 0) blk_bytes = meta.byte_size / (rb * cb);
        }
        if (blk_bytes == qwen4_cpu::Q4K_BLK_BYTES) return qwen4_cpu::WeightFormat::Q4_K;
        if (blk_bytes == qwen4_cpu::Q80_BLK_BYTES) return qwen4_cpu::WeightFormat::Q8_0;
        if (blk_bytes == qwen4_cpu::Q40_BLK_BYTES) return qwen4_cpu::WeightFormat::Q4_0;
        if (blk_bytes == qwen4_cpu::Q41_BLK_BYTES) return qwen4_cpu::WeightFormat::Q4_1;
    }
    throw std::runtime_error("qwen4_moe_npu: unsupported tensor dtype '" + meta.dtype + "' for " + meta.name);
}

std::vector<float> load_f32_vector(Q4NX& q4nx, const std::string& name, size_t expected_elems, bool subtract_one = false) {
    tensor_metadata meta = q4nx.get_tensor_metadata(name);
    buffer<u8> raw;
    q4nx.load_weights(raw, name);

    std::vector<float> out(expected_elems, 0.0f);
    if (meta.dtype == "F32") {
        size_t n = std::min(expected_elems, raw.size() / sizeof(float));
        std::memcpy(out.data(), raw.data(), n * sizeof(float));
    } else if (meta.dtype == "BF16") {
        size_t n = std::min(expected_elems, raw.size() / sizeof(uint16_t));
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = qwen4_cpu::bf16_bits_to_f32(src[i]);
    } else if (meta.dtype == "FP16") {
        size_t n = std::min(expected_elems, raw.size() / sizeof(uint16_t));
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = qwen4_cpu::fp16_bits_to_f32(src[i]);
    } else {
        throw std::runtime_error("qwen4_moe_npu: unexpected dtype '" + meta.dtype + "' for vector " + name);
    }

    if (subtract_one) {
        for (float& v : out) v -= 1.0f;
    }
    return out;
}

std::vector<uint16_t> load_bf16_matrix(Q4NX& q4nx, const std::string& name, int expected_rows, int expected_cols) {
    tensor_metadata meta = q4nx.get_tensor_metadata(name);
    const size_t expected_elems = static_cast<size_t>(expected_rows) * static_cast<size_t>(expected_cols);
    if (meta.dtype == "BF16") {
        buffer<u8> raw;
        q4nx.load_weights(raw, name);
        std::vector<uint16_t> out(expected_elems, 0);
        const size_t n = std::min(expected_elems, raw.size() / sizeof(uint16_t));
        std::memcpy(out.data(), raw.data(), n * sizeof(uint16_t));
        return out;
    }
    std::vector<float> tmp = load_f32_vector(q4nx, name, expected_elems, false);
    std::vector<uint16_t> out(expected_elems, 0);
    qwen4_avx512::convert_f32_to_bf16(out.data(), tmp.data(), expected_elems);
    return out;
}

qwen4_cpu::QuantLinearWeight load_quant_matrix(Q4NX& q4nx, const std::string& name, int expected_rows, int expected_cols) {
    tensor_metadata meta = q4nx.get_tensor_metadata(name);
    qwen4_cpu::QuantLinearWeight w;
    w.format = detect_quant_format(meta, expected_rows, expected_cols);
    w.rows = expected_rows;
    w.cols = expected_cols;
    w.cols_padded = qwen4_cpu::is_packed_quant(w.format)
                        ? ((expected_cols + qwen4_cpu::Q4NX_COL_BLK - 1) / qwen4_cpu::Q4NX_COL_BLK) * qwen4_cpu::Q4NX_COL_BLK
                        : expected_cols;

    buffer<u8> raw;
    q4nx.load_weights(raw, name);
    w.raw.assign(raw.data(), raw.data() + raw.size());
    return w;
}

/// Load a 2D matrix into row-major FP32 [expected_rows, expected_cols], handling
/// BF16/F32/FP16/packed-quant AND automatically transposing if stored as [expected_cols, expected_rows].
std::vector<float> load_f32_matrix(
    Q4NX& q4nx,
    const std::string& name,
    int expected_rows,
    int expected_cols,
    bool transpose_if_square = false
) {
    tensor_metadata meta = q4nx.get_tensor_metadata(name);
    const auto fmt = detect_quant_format(meta, expected_rows, expected_cols);

    if (qwen4_cpu::is_packed_quant(fmt)) {
        auto qw = load_quant_matrix(q4nx, name, expected_rows, expected_cols);
        std::vector<float> out(static_cast<size_t>(expected_rows) * expected_cols);
        qwen4_cpu::dequantize_to_f32(qw.view(), out.data());
        return out;
    }

    const size_t total = static_cast<size_t>(expected_rows) * expected_cols;
    std::vector<float> flat = load_f32_vector(q4nx, name, total);

    bool need_transpose = false;
    if (meta.shape.size() == 2) {
        if (meta.shape[0] == static_cast<size_t>(expected_cols) &&
            meta.shape[1] == static_cast<size_t>(expected_rows)) {
            if (expected_rows != expected_cols || transpose_if_square) {
                need_transpose = true;
            }
        }
    }

    if (!need_transpose) {
        return flat;
    }

    std::vector<float> transposed(total);
    for (int c = 0; c < expected_cols; ++c) {
        for (int r = 0; r < expected_rows; ++r) {
            transposed[static_cast<size_t>(r) * expected_cols + c] =
                flat[static_cast<size_t>(c) * expected_rows + r];
        }
    }
    return transposed;
}

/// Load a depthwise conv1d weight into row-major FP32 [channels, kernel_size],
/// handling [channels, kernel_size], [channels, 1, kernel_size], and transposed [kernel_size, channels].
std::vector<float> load_conv1d_f32(Q4NX& q4nx, const std::string& name, int channels, int kernel_size) {
    tensor_metadata meta = q4nx.get_tensor_metadata(name);
    const size_t total = static_cast<size_t>(channels) * kernel_size;
    std::vector<float> flat = load_f32_vector(q4nx, name, total);

    bool need_transpose = false;
    if (meta.shape.size() == 2 &&
        meta.shape[0] == static_cast<size_t>(kernel_size) &&
        meta.shape[1] == static_cast<size_t>(channels) &&
        kernel_size != channels) {
        need_transpose = true;
    }

    if (!need_transpose) {
        return flat;
    }

    std::vector<float> out(total);
    for (int k = 0; k < kernel_size; ++k) {
        for (int ch = 0; ch < channels; ++ch) {
            out[static_cast<size_t>(ch) * kernel_size + k] =
                flat[static_cast<size_t>(k) * channels + ch];
        }
    }
    return out;
}

/// Evaluate one 32x256 Q4_K block against x[0..255] (FP32) and accumulate into acc[0..31].
inline void eval_q4k_block_avx512(const uint8_t* blk, const float* xt_blk, float* acc32) {
    const uint8_t* s8 = blk;
    const uint8_t* m8 = blk + 256;
    const uint8_t* qs = blk + 512;
    const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(blk + 4608);
    const uint16_t* M_u16 = reinterpret_cast<const uint16_t*>(blk + 4672);

    float S_f[32], M_f[32];
    for (int r = 0; r < 32; ++r) {
        S_f[r] = qwen4_cpu::bf16_bits_to_f32(S_u16[r]);
        M_f[r] = qwen4_cpu::bf16_bits_to_f32(M_u16[r]);
    }

    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    for (int g = 0; g < 8; ++g) {
        const int c_start = g * 32;
        __m512 qacc_even = _mm512_setzero_ps();
        __m512 qacc_odd = _mm512_setzero_ps();
        float x_sum = 0.0f;

        for (int c = c_start; c < c_start + 32; ++c) {
            const float xc = xt_blk[c];
            x_sum += xc;
            const __m512 vxc = _mm512_set1_ps(xc);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + static_cast<size_t>(c) * 16));
            const __m128i lo_u8 = _mm_and_si128(raw, mask_lo);
            const __m128i hi_u8 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
            const __m512 lo_f = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo_u8));
            const __m512 hi_f = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi_u8));
            qacc_even = _mm512_fmadd_ps(vxc, lo_f, qacc_even);
            qacc_odd = _mm512_fmadd_ps(vxc, hi_f, qacc_odd);
        }

        alignas(64) float qe[16], qo[16];
        _mm512_store_ps(qe, qacc_even);
        _mm512_store_ps(qo, qacc_odd);

        const uint8_t* sg = s8 + g * 32;
        const uint8_t* mg = m8 + g * 32;
        for (int b = 0; b < 16; ++b) {
            const int r0 = 2 * b;
            const int r1 = 2 * b + 1;
            acc32[r0] += (S_f[r0] * static_cast<float>(sg[r0])) * qe[b] + (M_f[r0] * static_cast<float>(mg[r0])) * x_sum;
            acc32[r1] += (S_f[r1] * static_cast<float>(sg[r1])) * qo[b] + (M_f[r1] * static_cast<float>(mg[r1])) * x_sum;
        }
    }
}

/// Single-token GEMV over an NPU-reordered Q4_K weight matrix (vertical_blocks = 2 or 4).
inline void linear_q4k_reordered_f32(
    float* y,
    const float* x,
    const uint8_t* base,
    int out_dim,
    int in_dim,
    int vertical_blocks
) {
    const int row_blocks = out_dim / qwen4_cpu::Q4NX_ROW_BLK;
    const int col_blocks = in_dim / qwen4_cpu::Q4NX_COL_BLK;
    constexpr size_t blk_bytes = qwen4_cpu::Q4K_BLK_BYTES;

    #pragma omp parallel for schedule(static) if (row_blocks >= 8)
    for (int rb = 0; rb < row_blocks; ++rb) {
        float acc[32];
        std::memset(acc, 0, sizeof(acc));
        const int band = rb / vertical_blocks;
        const int in_band = rb % vertical_blocks;
        for (int cb = 0; cb < col_blocks; ++cb) {
            const size_t blk_idx = (static_cast<size_t>(band) * col_blocks + cb) * vertical_blocks + in_band;
            eval_q4k_block_avx512(base + blk_idx * blk_bytes, x + static_cast<size_t>(cb) * 256, acc);
        }
        std::memcpy(y + static_cast<size_t>(rb) * 32, acc, sizeof(acc));
    }
}

/// Single-token GEMV over one routed expert's interleaved [up_slice, gate_slice] Q4_K layout (128-row slices, V=4).
inline void linear_q4k_interleaved_up_gate_f32(
    float* up_out,
    float* gate_out,
    const float* x,
    const uint8_t* expert_base,
    int inter_dim,
    int in_dim,
    int slice_rows = 128
) {
    const int row_blocks = inter_dim / qwen4_cpu::Q4NX_ROW_BLK;
    const int col_blocks = in_dim / qwen4_cpu::Q4NX_COL_BLK;
    const int rb_per_slice = slice_rows / qwen4_cpu::Q4NX_ROW_BLK;  // 4
    constexpr size_t blk_bytes = qwen4_cpu::Q4K_BLK_BYTES;
    const size_t slice_bytes = static_cast<size_t>(rb_per_slice) * col_blocks * blk_bytes;

    #pragma omp parallel for schedule(static) if (row_blocks >= 8)
    for (int rb = 0; rb < row_blocks; ++rb) {
        const int s = rb / rb_per_slice;
        const int r_in = rb % rb_per_slice;
        const uint8_t* up_slice = expert_base + static_cast<size_t>(2 * s) * slice_bytes;
        const uint8_t* gate_slice = up_slice + slice_bytes;

        float acc_u[32], acc_g[32];
        std::memset(acc_u, 0, sizeof(acc_u));
        std::memset(acc_g, 0, sizeof(acc_g));
        for (int cb = 0; cb < col_blocks; ++cb) {
            const size_t off = (static_cast<size_t>(cb) * rb_per_slice + r_in) * blk_bytes;
            eval_q4k_block_avx512(up_slice + off, x + static_cast<size_t>(cb) * 256, acc_u);
            eval_q4k_block_avx512(gate_slice + off, x + static_cast<size_t>(cb) * 256, acc_g);
        }
        std::memcpy(up_out + static_cast<size_t>(rb) * 32, acc_u, sizeof(acc_u));
        std::memcpy(gate_out + static_cast<size_t>(rb) * 32, acc_g, sizeof(acc_g));
    }
}

}  // namespace

// ============================================================================
// qwen4_moe_npu::Impl
// ============================================================================

qwen4_moe_npu::Impl::Impl(LM_Config config_in, npu_xclbin_manager* npu_instance, qwen4_moe_npu* parent, int max_l)
    : config(config_in), npu(npu_instance), parent_ptr(parent) {
    current_context_length = 0;
    general_token_idx = 0;
    desc.build(config);

    if (desc.DK != desc.DV) {
        throw std::runtime_error("qwen4_moe_npu: DK != DV is not supported");
    }

    if (npu != nullptr && desc.npu_layout_ready && !env_flag_enabled("FLM_QWEN4_CPU_REF")) {
        uint32_t aligned = static_cast<uint32_t>(std::max(max_l, 4096));
        aligned = ((aligned + 511u) / 512u) * 512u;
        this->MAX_L = aligned;
    } else {
        this->MAX_L = static_cast<uint32_t>(std::max(max_l, 64));
    }
    this->logits_valid = buffer<bf16>(desc.vocab_size);
    this->logits_valid.memset(static_cast<bf16>(0.0f));

    allocate_runtime_states();
    init_optional_npu_hooks();
    clear_context();
}

double detect_available_ram_gib() {
#ifdef __linux__
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            unsigned long long kb = 0;
            if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &kb) == 1 && kb > 0) {
                return static_cast<double>(kb) / (1024.0 * 1024.0);
            }
        }
    }
#endif
    return -1.0;
}

qwen4_moe_npu::Impl::~Impl() {
    if (imatrix.active && imatrix.tokens_seen > 0 && !imatrix.out_path.empty()) {
        std::ofstream ofs(imatrix.out_path, std::ios::binary | std::ios::trunc);
        if (ofs) {
            const uint32_t hdr[6] = {
                0x58544D49u,  // "IMTX"
                imatrix.num_layers,
                imatrix.D,
                imatrix.inter,
                imatrix.num_experts,
                static_cast<uint32_t>(std::min<uint64_t>(imatrix.tokens_seen, 0xFFFFFFFFull))
            };
            ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            std::vector<float> norm_ug(imatrix.D), norm_dn(imatrix.inter);
            for (uint32_t lid = 0; lid < imatrix.num_layers; ++lid) {
                double mean_ug = 0.0;
                for (uint32_t d = 0; d < imatrix.D; ++d) mean_ug += imatrix.up_gate_sq[lid][d];
                mean_ug = (mean_ug > 1e-12) ? (mean_ug / static_cast<double>(imatrix.D)) : 1.0;
                for (uint32_t d = 0; d < imatrix.D; ++d) {
                    norm_ug[d] = static_cast<float>(std::min(100.0, imatrix.up_gate_sq[lid][d] / mean_ug));
                }
                double mean_dn = 0.0;
                for (uint32_t i = 0; i < imatrix.inter; ++i) mean_dn += imatrix.down_sq[lid][i];
                mean_dn = (mean_dn > 1e-12) ? (mean_dn / static_cast<double>(imatrix.inter)) : 1.0;
                for (uint32_t i = 0; i < imatrix.inter; ++i) {
                    norm_dn[i] = static_cast<float>(std::min(100.0, imatrix.down_sq[lid][i] / mean_dn));
                }
                ofs.write(reinterpret_cast<const char*>(norm_ug.data()), norm_ug.size() * sizeof(float));
                ofs.write(reinterpret_cast<const char*>(norm_dn.data()), norm_dn.size() * sizeof(float));
            }
            ofs.close();
            std::cerr << "[QWEN4_IMATRIX] Saved " << imatrix.out_path
                      << " (" << imatrix.num_layers << " layers, " << imatrix.tokens_seen << " tokens)\n";
        }
    }
}

std::string qwen4_moe_npu::Impl::resolve_q4nx_path() const {
    if (config.model_path.empty()) return "";
    std::string p_q4nx = config.model_path + "/model.q4nx";
    if (std::filesystem::exists(p_q4nx)) return p_q4nx;
    std::string p_st = config.model_path + "/model.safetensors";
    if (std::filesystem::exists(p_st)) return p_st;
    return "";
}

void qwen4_moe_npu::Impl::init_optional_npu_hooks() {
    use_cpu_ref = true;
    use_npu_lm_head = false;
    use_npu_lm_head_q4k = false;
    use_npu_prefill = false;
    has_npu_decode_layer = false;
    npu_layer_bos_ready = false;
    npu_decode_force_full_attn = env_flag_enabled("FLM_QWEN4_DECODE_NPU_FULL_ATTN");

    if (env_flag_enabled("FLM_QWEN4_CPU_REF")) {
        return;
    }
    if (npu == nullptr || !desc.npu_layout_ready || config.exec_path.empty()) {
        return;
    }

    sequence = std::make_unique<qwen4_moe_npu_sequence>(desc, MAX_L);

    // 1. Register lm_head_q4k.xclbin (preferred: 4.625 bpw, ~1.84x less BW) or lm_head.xclbin (Q8_0 fallback)
    std::string lm_head_path;
    if (!env_flag_enabled("FLM_QWEN4_LM_HEAD_Q8")) {
        const std::string q4k_path = qwen4_prefill_cpu::resolve_xclbin_path(config, "lm_head_q4k.xclbin", false);
        if (!q4k_path.empty()) {
            lm_head_path = q4k_path;
            use_npu_lm_head_q4k = true;
        }
    }
    if (lm_head_path.empty()) {
        lm_head_path = qwen4_prefill_cpu::resolve_xclbin_path(config, "lm_head.xclbin", true);
        use_npu_lm_head_q4k = false;
    }
    if (!lm_head_path.empty()) {
        try {
            lm_head_app_manager = npu->register_xclbin(lm_head_path);
            if (lm_head_app_manager != nullptr) {
                lm_head_app = lm_head_app_manager->create_app();
            }
        } catch (const std::exception& e) {
            header_print("warning", std::string("qwen4_moe_npu: lm_head xclbin unavailable, staying on CPU lm_head: ") + e.what());
            lm_head_app_manager = nullptr;
            use_npu_lm_head_q4k = false;
        }
    }

    // 2. Register all 5 shared prefill xclbins (mm, dequant_mm, conv, GateDeltaNet_prefill, attn)
    pctx = std::make_unique<qwen4_moe_prefill_context>();
    if (pctx->init(npu, &desc, sequence.get(), config)) {
        use_npu_prefill = true;
    } else {
        pctx.reset();
        use_npu_prefill = false;
    }

    // 3. Register native Qwen4 decode layer.xclbin ONLY from xclbins/<model_name>/ (NEVER Qwen3.6!)
    if (!env_flag_explicitly_disabled("FLM_QWEN4_DECODE_NPU_LAYER")) {
        const std::string decode_layer_path = qwen4_prefill_cpu::resolve_xclbin_path(
            config, "layer.xclbin", /*allow_qwen36_fallback=*/false
        );
        if (!decode_layer_path.empty()) {
            try {
                decode_layer_app_manager = npu->register_xclbin(decode_layer_path);
                if (decode_layer_app_manager != nullptr) {
                    decode_set_ctx_app = decode_layer_app_manager->create_app();
                    decode_lin_phase1_app = decode_layer_app_manager->create_app();
                    decode_attn_phase1_app = decode_layer_app_manager->create_app();
                    decode_moe_phase2_app = decode_layer_app_manager->create_app();
                    decode_xy_bo = decode_lin_phase1_app.create_bo_buffer<bf16>(desc.D);
                    decode_xy_bo.memset(static_cast<bf16>(0.0f));
                    has_npu_decode_layer = true;
                }
            } catch (const std::exception& e) {
                header_print("warning", std::string("qwen4_moe_npu: native layer.xclbin unavailable, using host decode fallback: ") + e.what());
                decode_layer_app_manager = nullptr;
                has_npu_decode_layer = false;
            }
        }
    }

    if (lm_head_app_manager != nullptr || use_npu_prefill || has_npu_decode_layer) {
        use_cpu_ref = false;
    }

    init_mtp_xclbin();
}

void qwen4_moe_npu::Impl::allocate_runtime_states() {
    const uint32_t L = desc.num_hidden_layers;
    delta_states.resize(L);
    qsa_states.resize(L);
    ple_states.resize(L);
    k_caches.resize(L);
    v_caches.resize(L);

    for (uint32_t i = 0; i < L; ++i) {
        if (desc.is_attn_layer(static_cast<int>(i))) {
            qsa_states[i].init(
                static_cast<int>(desc.indexer_head_dim),
                static_cast<int>(desc.indexer_compress_ratio),
                static_cast<int>(desc.RoPE_DIM)
            );
            k_caches[i] = buffer<bf16>(static_cast<size_t>(MAX_L) * desc.DK);
            v_caches[i] = buffer<bf16>(static_cast<size_t>(MAX_L) * desc.DV);
            k_caches[i].memset(static_cast<bf16>(0.0f));
            v_caches[i].memset(static_cast<bf16>(0.0f));
        } else {
            delta_states[i].init(
                static_cast<int>(desc.conv_kernel_size),
                static_cast<int>(desc.Linear_DQKV),
                static_cast<int>(desc.linear_num_v_heads),
                static_cast<int>(desc.linear_qk_head_dim),
                static_cast<int>(desc.linear_v_head_dim)
            );
        }

        if (desc.is_ple_layer(static_cast<int>(i))) {
            ple_states[i].init(
                static_cast<int>(desc.ple_conv_kernel_size),
                static_cast<int>(desc.ngram_size),
                static_cast<int>(desc.hc_hidden_size),
                desc.eos_token_id
            );
        }
    }
}

void qwen4_moe_npu::Impl::allocate_npu_layer_bos() {
    npu_app_manager* bo_mgr = decode_layer_app_manager
                                  ? decode_layer_app_manager
                                  : (pctx ? pctx->gemm_app_manager : (mm8_app_manager ? mm8_app_manager : lm_head_app_manager));
    if (bo_mgr == nullptr || !desc.npu_layout_ready) return;

    const uint32_t num_layers = desc.num_hidden_layers;
    npu_proj_weights.resize(num_layers);
    npu_rms_weights.resize(num_layers);
    npu_rope_ssm_weights.resize(num_layers);
    npu_kv_caches.resize(num_layers);
    moe_q3_experts.resize(num_layers);
    moe_q2_experts.resize(num_layers);
    layer_bo_offset_delta.assign(num_layers, 0);

    const size_t kv_cache_elems = desc.get_kv_cache_size(MAX_L);
    const size_t linear_cache_elems = desc.get_linear_cache_size() / sizeof(bf16);
    const size_t attn_proj_bytes = ((desc.attn_total_proj_weights_byte_size + 4095ull) / 4096ull) * 4096ull;
    const size_t linear_proj_bytes = ((desc.linear_total_proj_weights_byte_size + 4095ull) / 4096ull) * 4096ull;
    const size_t shexp_start_off = desc.get_shexp_upgate_offset();

    for (uint32_t i = 0; i < num_layers; ++i) {
        const bool is_attn = desc.is_attn_layer(static_cast<int>(i));
        const bool q3_layer = is_layer_moe_q3(static_cast<int>(i));
        if (q3_layer && mm8_app_manager != nullptr) {
            // Compact dense+shared-only NPU BO (~28 MB instead of ~490 MB!) -> frees ~462 MB pinned kernel RAM/layer!
            const size_t full_bytes = is_attn ? attn_proj_bytes : linear_proj_bytes;
            const size_t compact_bytes = ((full_bytes - shexp_start_off + 4095ull) / 4096ull) * 4096ull;
            layer_bo_offset_delta[i] = shexp_start_off;
            npu_proj_weights[i] = mm8_app_manager->create_bo_buffer<u8>(compact_bytes);
            if (!is_attn) {
                // ssm_out Q4_K still lives inside npu_rope_ssm_weights[i]
                npu_rope_ssm_weights[i] = mm8_app_manager->create_bo_buffer<bf16>(desc.linear_ssm_weights_byte_size / sizeof(bf16));
                npu_rope_ssm_weights[i].memset(static_cast<bf16>(0.0f));
            }
            continue;
        }

        if (is_attn) {
            npu_proj_weights[i] = bo_mgr->create_bo_buffer<u8>(attn_proj_bytes);
            npu_rms_weights[i] = bo_mgr->create_bo_buffer<bf16>(desc.attn_rms_weights_byte_size / sizeof(bf16));
            npu_rope_ssm_weights[i] = bo_mgr->create_bo_buffer<bf16>(desc.RoPE_DIM + desc.DH * 2);
            npu_kv_caches[i] = bo_mgr->create_bo_buffer<bf16>(kv_cache_elems);
        } else {
            npu_proj_weights[i] = bo_mgr->create_bo_buffer<u8>(linear_proj_bytes);
            npu_rms_weights[i] = bo_mgr->create_bo_buffer<bf16>(desc.linear_rms_weights_byte_size / sizeof(bf16));
            npu_rope_ssm_weights[i] = bo_mgr->create_bo_buffer<bf16>(desc.linear_ssm_weights_byte_size / sizeof(bf16));
            npu_kv_caches[i] = bo_mgr->create_bo_buffer<bf16>(linear_cache_elems);
        }
        npu_rms_weights[i].memset(static_cast<bf16>(0.0f));
        npu_rope_ssm_weights[i].memset(static_cast<bf16>(0.0f));
        npu_kv_caches[i].memset(static_cast<bf16>(0.0f));
        npu_kv_caches[i].sync_to_device();
    }
}

void qwen4_moe_npu::Impl::pack_layer_npu_bos(int lid, Q4NX& q4nx, const Qwen4LayerData& L, bool is_attn) {
    constexpr int UP_GATE_OUTDIM_REORDER = 512;
    constexpr int EXP_UP_GATE_OUTDIM_REORDER = 128;

    const bool q3_layer = is_layer_moe_q3(lid);
    const size_t bo_delta = (static_cast<size_t>(lid) < layer_bo_offset_delta.size()) ? layer_bo_offset_delta[lid] : 0;
    u8* proj_base = npu_proj_weights[lid].data() - bo_delta;
    const qwen4_moe_layer_weight_def& base_wd = *desc.weight_desc[is_attn ? desc.attn_idx : desc.lin_idx];

    // 1. Sequence mixer Q4_K weights
    if (is_attn) {
        const auto& awd = static_cast<const qwen4_moe_attn_layer&>(base_wd);
        {
            buffer<u8> w_q, w_k, w_v;
            q4nx.load_weights(w_q, format_layer_name("model.layer.%d.self_attn.q_proj.weight", lid));
            q4nx.load_weights(w_k, format_layer_name("model.layer.%d.self_attn.k_proj.weight", lid));
            q4nx.load_weights(w_v, format_layer_name("model.layer.%d.self_attn.v_proj.weight", lid));
            const size_t half_q = w_q.size() / 2;
            qwen4_moe_desc::reorder_cpy(proj_base + awd.attn_q.offset, w_q.data(), half_q, static_cast<int>(desc.D), flm_q4k, 2);
            qwen4_moe_desc::reorder_cpy(proj_base + awd.attn_k.offset, w_k, static_cast<int>(desc.D), flm_q4k, 2);
            qwen4_moe_desc::reorder_cpy(proj_base + awd.attn_v.offset, w_v, static_cast<int>(desc.D), flm_q4k, 2);
            qwen4_moe_desc::reorder_cpy(proj_base + awd.attn_gate.offset, w_q.data() + half_q, half_q, static_cast<int>(desc.D), flm_q4k, 2);
        }
        {
            buffer<u8> w_o;
            q4nx.load_weights(w_o, format_layer_name("model.layer.%d.self_attn.o_proj.weight", lid));
            qwen4_moe_desc::reorder_cpy(proj_base + awd.attn_output.offset, w_o, static_cast<int>(desc.DQ), flm_q4k, 2);
        }

        // RoPE + Q/K RMSNorm (1 + weight baked into bf16 for both prefill and layer.xclbin decode)
        if (!q3_layer && npu_rope_ssm_weights[lid].size() > 0) {
            bf16* rope_ptr = npu_rope_ssm_weights[lid].data();
            std::memset(rope_ptr, 0, desc.RoPE_DIM * sizeof(bf16));
            for (uint32_t d = 0; d < desc.DH; ++d) {
                rope_ptr[desc.RoPE_DIM + d] = static_cast<bf16>(1.0f + L.attn_q_norm[d]);
                rope_ptr[desc.RoPE_DIM + desc.DH + d] = static_cast<bf16>(1.0f + L.attn_k_norm[d]);
            }
        }
    } else {
        const auto& lwd = static_cast<const qwen4_moe_linear_layer&>(base_wd);
        {
            buffer<u8> w_qkv, w_gate;
            q4nx.load_weights(w_qkv, format_layer_name("model.layer.%d.linear_attn.qkv_proj.weight", lid));
            q4nx.load_weights(w_gate, format_layer_name("model.layer.%d.self_attn.gate_proj.weight", lid));
            qwen4_moe_desc::reorder_cpy(proj_base + lwd.linear_attn_qkv.offset, w_qkv, static_cast<int>(desc.D), flm_q4k, 2);
            qwen4_moe_desc::reorder_cpy(proj_base + lwd.attn_gate.offset, w_gate, static_cast<int>(desc.D), flm_q4k, 2);
        }

        u8* ssm_base = reinterpret_cast<u8*>(npu_rope_ssm_weights[lid].data());
        // conv1d: [conv_kernel_size, Linear_DQKV] bf16 (transposed from L.lin_conv1d [Linear_DQKV, K])
        {
            bf16* conv_dst = reinterpret_cast<bf16*>(ssm_base + lwd.ssm_conv1d.offset);
            for (uint32_t k = 0; k < desc.conv_kernel_size; ++k) {
                for (uint32_t ch = 0; ch < desc.Linear_DQKV; ++ch) {
                    conv_dst[static_cast<size_t>(k) * desc.Linear_DQKV + ch] =
                        static_cast<bf16>(L.lin_conv1d[static_cast<size_t>(ch) * desc.conv_kernel_size + k]);
                }
            }
        }
        // ssm_norm: [linear_v_head_dim] bf16 (direct weight, NOT 1+w)
        {
            bf16* norm_dst = reinterpret_cast<bf16*>(ssm_base + lwd.ssm_norm.offset);
            for (uint32_t d = 0; d < desc.linear_v_head_dim; ++d) {
                norm_dst[d] = static_cast<bf16>(L.lin_ssm_norm[d]);
            }
        }
        // ssm_a (-exp(A_log)) and ssm_dt: [linear_num_v_heads] f32
        {
            float* a_dst = reinterpret_cast<float*>(ssm_base + lwd.ssm_a.offset);
            float* dt_dst = reinterpret_cast<float*>(ssm_base + lwd.ssm_dt.offset);
            for (uint32_t h = 0; h < desc.linear_num_v_heads; ++h) {
                a_dst[h] = L.lin_a_is_neg_exp ? L.lin_ssm_a[h] : -std::exp(L.lin_ssm_a[h]);
                dt_dst[h] = L.lin_ssm_dt[h];
            }
        }
        // ssm_alpha, ssm_beta: [D, linear_num_v_heads] bf16 (column-major for _cpu_mm_col and layer.xclbin)
        {
            bf16* alpha_dst = reinterpret_cast<bf16*>(ssm_base + lwd.ssm_alpha.offset);
            bf16* beta_dst = reinterpret_cast<bf16*>(ssm_base + lwd.ssm_beta.offset);
            for (uint32_t d = 0; d < desc.D; ++d) {
                for (uint32_t h = 0; h < desc.linear_num_v_heads; ++h) {
                    alpha_dst[static_cast<size_t>(d) * desc.linear_num_v_heads + h] =
                        static_cast<bf16>(L.lin_alpha_proj[static_cast<size_t>(h) * desc.D + d]);
                    beta_dst[static_cast<size_t>(d) * desc.linear_num_v_heads + h] =
                        static_cast<bf16>(L.lin_beta_proj[static_cast<size_t>(h) * desc.D + d]);
                }
            }
        }
        // ssm_out: Q4_K reordered with V=2 inside ssm_weights BO
        {
            buffer<u8> w_o;
            q4nx.load_weights(w_o, format_layer_name("model.layer.%d.linear_attn.ssm_out_proj.weight", lid));
            qwen4_moe_desc::reorder_cpy(ssm_base + lwd.ssm_out.offset, w_o, static_cast<int>(desc.Linear_DV), flm_q4k, 2);
        }
    }

    // 2. Shared expert Q4_K weights (V=2, 512-row slices)
    {
        buffer<u8> w_up_sh, w_gate_sh, w_down_sh;
        q4nx.load_weights(w_up_sh, format_layer_name("model.layer.%d.mlp.share_up_exps_proj.weight", lid));
        q4nx.load_weights(w_gate_sh, format_layer_name("model.layer.%d.mlp.share_gate_exps_proj.weight", lid));
        q4nx.load_weights(w_down_sh, format_layer_name("model.layer.%d.mlp.share_down_exps_proj.weight", lid));

        const int slices = static_cast<int>(desc.shared_intermediate_size) / UP_GATE_OUTDIM_REORDER;
        const size_t slice_size = w_up_sh.size() / static_cast<size_t>(slices);
        u8* dst_sh = proj_base + base_wd.ffn_up_shexp.offset;
        for (int s = 0; s < slices; ++s) {
            qwen4_moe_desc::reorder_cpy(dst_sh, w_up_sh.data() + s * slice_size, slice_size, static_cast<int>(desc.D), flm_q4k, 2);
            dst_sh += slice_size;
            qwen4_moe_desc::reorder_cpy(dst_sh, w_gate_sh.data() + s * slice_size, slice_size, static_cast<int>(desc.D), flm_q4k, 2);
            dst_sh += slice_size;
        }
        qwen4_moe_desc::reorder_cpy(proj_base + base_wd.ffn_down_shexp.offset, w_down_sh, static_cast<int>(desc.shared_intermediate_size), flm_q4k, 2);
    }

    // 3. Routed experts weights:
    //    - Q2_A32_256 (2.625 bpw, MSE-ALS group-32) with optional Q3_A64 down_proj for 16GB profiles
    //    - Q3_A64 (3.50 bpw swappable host RAM) for protected edge/middle layers
    //    - Lossless FLM Q4_K (V=4 interleaved 128-row slices) inside npu_proj_weights[lid]
    const LayerMoeFormat moe_fmt = get_layer_moe_format(lid);
    if (moe_fmt == LayerMoeFormat::Q2_A32 || moe_fmt == LayerMoeFormat::Q2_A32_DOWN_Q3) {
        auto& q2 = moe_q2_experts[lid];
        const int inter = static_cast<int>(desc.intermediate_size);
        const int D_int = static_cast<int>(desc.D);
        q2.down_is_q3 = (moe_fmt == LayerMoeFormat::Q2_A32_DOWN_Q3);
        q2.up_stride_per_exp = static_cast<size_t>(inter) * static_cast<size_t>(D_int / 256);
        q2.up.resize(static_cast<size_t>(desc.num_experts) * q2.up_stride_per_exp);
        q2.gate.resize(static_cast<size_t>(desc.num_experts) * q2.up_stride_per_exp);
        if (q2.down_is_q3) {
            q2.dn_stride_per_exp = static_cast<size_t>(D_int) * static_cast<size_t>(inter / 64);
            q2.down_q3.resize(static_cast<size_t>(desc.num_experts) * q2.dn_stride_per_exp);
        } else {
            q2.dn_stride_per_exp = static_cast<size_t>(D_int) * static_cast<size_t>(inter / 256);
            q2.down_q2.resize(static_cast<size_t>(desc.num_experts) * q2.dn_stride_per_exp);
        }
        const std::string up_q2_name = format_layer_name("model.layer.%d.mlp.up_exps_proj.q2_a32", lid);
        const std::string gt_q2_name = format_layer_name("model.layer.%d.mlp.gate_exps_proj.q2_a32", lid);
        const std::string dn_q2_name = format_layer_name("model.layer.%d.mlp.down_exps_proj.q2_a32", lid);
        const std::string dn_q3_name = format_layer_name("model.layer.%d.mlp.down_exps_proj.q3_a64", lid);
        if (q4nx.has_tensor(up_q2_name) && q4nx.has_tensor(gt_q2_name)) {
            buffer<u8> raw_u, raw_g;
            q4nx.load_weights(raw_u, up_q2_name);
            q4nx.load_weights(raw_g, gt_q2_name);
            std::memcpy(q2.up.data(), raw_u.data(), std::min(raw_u.size(), q2.up.size() * sizeof(qwen4_vnni::Q2A32SuperBlock)));
            std::memcpy(q2.gate.data(), raw_g.data(), std::min(raw_g.size(), q2.gate.size() * sizeof(qwen4_vnni::Q2A32SuperBlock)));
        } else {
            buffer<u8> w_up_exps, w_gate_exps;
            q4nx.load_weights(w_up_exps, format_layer_name("model.layer.%d.mlp.up_exps_proj.weight", lid));
            q4nx.load_weights(w_gate_exps, format_layer_name("model.layer.%d.mlp.gate_exps_proj.weight", lid));
            const size_t sz_per_exp = w_up_exps.size() / static_cast<size_t>(desc.num_experts);
            #pragma omp parallel for schedule(static) num_threads(qwen4_avx512::hc_decode_threads())
            for (int e = 0; e < desc.num_experts; ++e) {
                qwen4_vnni::convert_flm_q4k_to_q2_a32(
                    q2.up.data() + static_cast<size_t>(e) * q2.up_stride_per_exp,
                    w_up_exps.data() + static_cast<size_t>(e) * sz_per_exp,
                    inter, D_int
                );
                qwen4_vnni::convert_flm_q4k_to_q2_a32(
                    q2.gate.data() + static_cast<size_t>(e) * q2.up_stride_per_exp,
                    w_gate_exps.data() + static_cast<size_t>(e) * sz_per_exp,
                    inter, D_int
                );
            }
        }
        if (q2.down_is_q3 && q4nx.has_tensor(dn_q3_name)) {
            buffer<u8> raw_d;
            q4nx.load_weights(raw_d, dn_q3_name);
            std::memcpy(q2.down_q3.data(), raw_d.data(), std::min(raw_d.size(), q2.down_q3.size() * sizeof(qwen4_vnni::Q3A64Group)));
        } else if (!q2.down_is_q3 && q4nx.has_tensor(dn_q2_name)) {
            buffer<u8> raw_d;
            q4nx.load_weights(raw_d, dn_q2_name);
            std::memcpy(q2.down_q2.data(), raw_d.data(), std::min(raw_d.size(), q2.down_q2.size() * sizeof(qwen4_vnni::Q2A32SuperBlock)));
        } else {
            buffer<u8> w_down_exps;
            q4nx.load_weights(w_down_exps, format_layer_name("model.layer.%d.mlp.down_exps_proj.weight", lid));
            const size_t sz_per_exp = w_down_exps.size() / static_cast<size_t>(desc.num_experts);
            #pragma omp parallel for schedule(static) num_threads(qwen4_avx512::hc_decode_threads())
            for (int e = 0; e < desc.num_experts; ++e) {
                if (q2.down_is_q3) {
                    qwen4_vnni::convert_flm_q4k_to_q3_a64(
                        q2.down_q3.data() + static_cast<size_t>(e) * q2.dn_stride_per_exp,
                        w_down_exps.data() + static_cast<size_t>(e) * sz_per_exp,
                        D_int, inter
                    );
                } else {
                    qwen4_vnni::convert_flm_q4k_to_q2_a32(
                        q2.down_q2.data() + static_cast<size_t>(e) * q2.dn_stride_per_exp,
                        w_down_exps.data() + static_cast<size_t>(e) * sz_per_exp,
                        D_int, inter
                    );
                }
            }
        }
    } else if (moe_fmt == LayerMoeFormat::Q3_A64) {
        auto& q3 = moe_q3_experts[lid];
        const int inter = static_cast<int>(desc.intermediate_size);
        const int D_int = static_cast<int>(desc.D);
        q3.up_stride_per_exp = static_cast<size_t>(inter) * static_cast<size_t>(D_int / 64);
        q3.dn_stride_per_exp = static_cast<size_t>(D_int) * static_cast<size_t>(inter / 64);
        q3.up.resize(static_cast<size_t>(desc.num_experts) * q3.up_stride_per_exp);
        q3.gate.resize(static_cast<size_t>(desc.num_experts) * q3.up_stride_per_exp);
        q3.down.resize(static_cast<size_t>(desc.num_experts) * q3.dn_stride_per_exp);
        const std::string up_q3_name = format_layer_name("model.layer.%d.mlp.up_exps_proj.q3_a64", lid);
        const std::string gt_q3_name = format_layer_name("model.layer.%d.mlp.gate_exps_proj.q3_a64", lid);
        const std::string dn_q3_name = format_layer_name("model.layer.%d.mlp.down_exps_proj.q3_a64", lid);
        if (q4nx.has_tensor(up_q3_name) && q4nx.has_tensor(gt_q3_name)) {
            buffer<u8> raw_u, raw_g;
            q4nx.load_weights(raw_u, up_q3_name);
            q4nx.load_weights(raw_g, gt_q3_name);
            std::memcpy(q3.up.data(), raw_u.data(), std::min(raw_u.size(), q3.up.size() * sizeof(qwen4_vnni::Q3A64Group)));
            std::memcpy(q3.gate.data(), raw_g.data(), std::min(raw_g.size(), q3.gate.size() * sizeof(qwen4_vnni::Q3A64Group)));
        } else {
            buffer<u8> w_up_exps, w_gate_exps;
            q4nx.load_weights(w_up_exps, format_layer_name("model.layer.%d.mlp.up_exps_proj.weight", lid));
            q4nx.load_weights(w_gate_exps, format_layer_name("model.layer.%d.mlp.gate_exps_proj.weight", lid));
            const size_t sz_per_exp = w_up_exps.size() / static_cast<size_t>(desc.num_experts);
            #pragma omp parallel for schedule(static) num_threads(qwen4_avx512::hc_decode_threads())
            for (int e = 0; e < desc.num_experts; ++e) {
                qwen4_vnni::convert_flm_q4k_to_q3_a64(
                    q3.up.data() + static_cast<size_t>(e) * q3.up_stride_per_exp,
                    w_up_exps.data() + static_cast<size_t>(e) * sz_per_exp,
                    inter, D_int
                );
                qwen4_vnni::convert_flm_q4k_to_q3_a64(
                    q3.gate.data() + static_cast<size_t>(e) * q3.up_stride_per_exp,
                    w_gate_exps.data() + static_cast<size_t>(e) * sz_per_exp,
                    inter, D_int
                );
            }
        }
        if (q4nx.has_tensor(dn_q3_name)) {
            buffer<u8> raw_d;
            q4nx.load_weights(raw_d, dn_q3_name);
            std::memcpy(q3.down.data(), raw_d.data(), std::min(raw_d.size(), q3.down.size() * sizeof(qwen4_vnni::Q3A64Group)));
        } else {
            buffer<u8> w_down_exps;
            q4nx.load_weights(w_down_exps, format_layer_name("model.layer.%d.mlp.down_exps_proj.weight", lid));
            const size_t sz_per_exp = w_down_exps.size() / static_cast<size_t>(desc.num_experts);
            #pragma omp parallel for schedule(static) num_threads(qwen4_avx512::hc_decode_threads())
            for (int e = 0; e < desc.num_experts; ++e) {
                qwen4_vnni::convert_flm_q4k_to_q3_a64(
                    q3.down.data() + static_cast<size_t>(e) * q3.dn_stride_per_exp,
                    w_down_exps.data() + static_cast<size_t>(e) * sz_per_exp,
                    D_int, inter
                );
            }
        }
    } else {
        {
            buffer<u8> w_up_exps, w_gate_exps;
            q4nx.load_weights(w_up_exps, format_layer_name("model.layer.%d.mlp.up_exps_proj.weight", lid));
            q4nx.load_weights(w_gate_exps, format_layer_name("model.layer.%d.mlp.gate_exps_proj.weight", lid));

            const size_t sz_per_exp = w_up_exps.size() / static_cast<size_t>(desc.num_experts);
            const int slices = static_cast<int>(desc.intermediate_size) / EXP_UP_GATE_OUTDIM_REORDER;
            const size_t slice_size = sz_per_exp / static_cast<size_t>(slices);
            u8* dst_ug = proj_base + base_wd.ffn_up_exps.offset;
            for (int e = 0; e < desc.num_experts; ++e) {
                const u8* eu = w_up_exps.data() + static_cast<size_t>(e) * sz_per_exp;
                const u8* eg = w_gate_exps.data() + static_cast<size_t>(e) * sz_per_exp;
                for (int s = 0; s < slices; ++s) {
                    qwen4_moe_desc::reorder_cpy(dst_ug, eu + s * slice_size, slice_size, static_cast<int>(desc.D), flm_q4k, 4);
                    dst_ug += slice_size;
                    qwen4_moe_desc::reorder_cpy(dst_ug, eg + s * slice_size, slice_size, static_cast<int>(desc.D), flm_q4k, 4);
                    dst_ug += slice_size;
                }
            }
        }
        {
            buffer<u8> w_down_exps;
            q4nx.load_weights(w_down_exps, format_layer_name("model.layer.%d.mlp.down_exps_proj.weight", lid));
            const size_t sz_per_exp = w_down_exps.size() / static_cast<size_t>(desc.num_experts);
            u8* dst_dn = proj_base + base_wd.ffn_down_exps.offset;
            for (int e = 0; e < desc.num_experts; ++e) {
                qwen4_moe_desc::reorder_cpy(
                    dst_dn + static_cast<size_t>(e) * sz_per_exp,
                    w_down_exps.data() + static_cast<size_t>(e) * sz_per_exp,
                    sz_per_exp, static_cast<int>(desc.intermediate_size), flm_q4k, 4
                );
            }
        }
    }

    // 4. rms_weights BO: [0..2D) zeros, [2D..3D) shared_expert_gate, [3D..) [D, num_experts] router
    if (!q3_layer && npu_rms_weights[lid].size() > 0) {
        u8* rms_base = reinterpret_cast<u8*>(npu_rms_weights[lid].data());
        std::memset(rms_base, 0, desc.D * 2 * sizeof(bf16));
        bf16* sh_gate_dst = reinterpret_cast<bf16*>(rms_base + base_wd.ffn_gate_inp_shexp.offset);
        for (uint32_t d = 0; d < desc.D; ++d) {
            sh_gate_dst[d] = static_cast<bf16>(L.moe_shared_gate_inp[d]);
        }
        bf16* router_dst = reinterpret_cast<bf16*>(rms_base + base_wd.ffn_gate_inp.offset);
        for (uint32_t d = 0; d < desc.D; ++d) {
            for (int e = 0; e < desc.num_experts; ++e) {
                router_dst[static_cast<size_t>(d) * desc.num_experts + e] =
                    static_cast<bf16>(L.moe_router[static_cast<size_t>(e) * desc.D + d]);
            }
        }
        npu_rms_weights[lid].sync_to_device();
    }

    npu_proj_weights[lid].sync_to_device();
    if (npu_rope_ssm_weights[lid].size() > 0) {
        npu_rope_ssm_weights[lid].sync_to_device();
    }
}

void qwen4_moe_npu::Impl::load_weights(Q4NX& q4nx) {
    const std::string q4nx_path = resolve_q4nx_path();
    const nlohmann::json meta = q4nx.get_metadata();

    const bool norm_already_plus1 = env_flag_enabled("FLM_QWEN4_NORM_NO_PLUS1") ||
                                    meta_flag_true(meta, "rms_norm_already_plus_one");
    const bool q_proj_interleaved = meta_flag_true(meta, "q_proj_interleaved");
    const bool explicit_ssm_a_neg = env_flag_enabled("FLM_QWEN4_SSM_A_NEG_EXP") ||
                                    meta_flag_true(meta, "ssm_a_is_neg_exp");
    const bool explicit_ssm_a_log = meta_flag_false(meta, "ssm_a_is_neg_exp");

    // Check whether this checkpoint can run packed Q4_K weights on NPU BOs (prefill + native layer.xclbin decode)
    bool pack_npu_bos = (!use_cpu_ref && desc.npu_layout_ready && (use_npu_prefill || has_npu_decode_layer) && !q_proj_interleaved);
    if (pack_npu_bos) {
        const std::string probe_name = desc.is_attn_layer(0)
                                           ? format_layer_name("model.layer.%d.self_attn.q_proj.weight", 0)
                                           : format_layer_name("model.layer.%d.linear_attn.qkv_proj.weight", 0);
        const int probe_rows = desc.is_attn_layer(0) ? static_cast<int>(2 * desc.DQ) : static_cast<int>(desc.Linear_DQKV);
        if (q4nx.has_tensor(probe_name)) {
            const auto fmt = detect_quant_format(q4nx.get_tensor_metadata(probe_name), probe_rows, static_cast<int>(desc.D));
            if (fmt != qwen4_cpu::WeightFormat::Q4_K) {
                pack_npu_bos = false;
            }
        } else {
            pack_npu_bos = false;
        }
    }

    // Optional mixed-precision quality-preserving MoE quantization:
    //   1. If model.q4nx already contains pre-quantized `.q3_a64` / `.q2_a32` expert tensors -> direct load (~12s startup, ZERO env vars!)
    //   2. Else if `FLM_QWEN4_MOE_QUANT` is set (`none`/`q4`/`q3`/`q3_all`/`q2`/`q2_hq`/`q2_ultra`) -> honor explicit override
    //   3. Else on 35B models -> auto-select based on MemAvailable (Q4_K >= 22 GiB, q3 >= 16.5 GiB, q2_hq < 16.5 GiB)
    moe_quant_mode = MoeQuantMode::NONE;
    use_moe_q3 = false;
    has_prequant_moe = false;
    prequant_layer_formats.assign(desc.num_hidden_layers, LayerMoeFormat::Q4_K);
    if (pack_npu_bos && has_npu_mm8) {
        int n_preq_q3 = 0, n_preq_q2 = 0, n_preq_q2hq = 0;
        for (uint32_t lid = 0; lid < desc.num_hidden_layers; ++lid) {
            const bool has_u2 = q4nx.has_tensor(format_layer_name("model.layer.%d.mlp.up_exps_proj.q2_a32", static_cast<int>(lid)));
            const bool has_u3 = q4nx.has_tensor(format_layer_name("model.layer.%d.mlp.up_exps_proj.q3_a64", static_cast<int>(lid)));
            const bool has_d3 = q4nx.has_tensor(format_layer_name("model.layer.%d.mlp.down_exps_proj.q3_a64", static_cast<int>(lid)));
            if (has_u2) {
                if (has_d3) {
                    prequant_layer_formats[lid] = LayerMoeFormat::Q2_A32_DOWN_Q3;
                    n_preq_q2hq++;
                } else {
                    prequant_layer_formats[lid] = LayerMoeFormat::Q2_A32;
                    n_preq_q2++;
                }
                has_prequant_moe = true;
            } else if (has_u3) {
                prequant_layer_formats[lid] = LayerMoeFormat::Q3_A64;
                n_preq_q3++;
                has_prequant_moe = true;
            }
        }
        if (has_prequant_moe) {
            use_moe_q3 = true;
            header_print("FLM", "Pre-quantized Qwen4 MoE detected (" + std::to_string(n_preq_q3) + " Q3_A64, " +
                                std::to_string(n_preq_q2hq) + " Q2_HQ, " + std::to_string(n_preq_q2) + " Q2_A32 layers).");
        } else {
            const char* mq_env = std::getenv("FLM_QWEN4_MOE_QUANT");
            const std::string mq = (mq_env != nullptr) ? std::string(mq_env) : std::string();
            if (mq == "none" || mq == "NONE" || mq == "q4" || mq == "Q4" || mq == "q4k" || mq == "Q4K") {
                moe_quant_mode = MoeQuantMode::NONE;
                use_moe_q3 = false;
            } else if (mq == "q3" || mq == "Q3" || mq == "q3_mid" || mq == "Q3_MID") {
                moe_quant_mode = MoeQuantMode::Q3_MID;
                use_moe_q3 = true;
            } else if (mq == "q3_all" || mq == "Q3_ALL") {
                moe_quant_mode = MoeQuantMode::Q3_ALL;
                use_moe_q3 = true;
            } else if (mq == "q2" || mq == "Q2" || mq == "q2_sweet" || mq == "Q2_SWEET") {
                moe_quant_mode = MoeQuantMode::Q2_SWEET;
                use_moe_q3 = true;
            } else if (mq == "q2_hq" || mq == "Q2_HQ" || mq == "q2_balanced" || mq == "Q2_BALANCED") {
                moe_quant_mode = MoeQuantMode::Q2_HQ;
                use_moe_q3 = true;
            } else if (mq == "q2_ultra" || mq == "Q2_ULTRA") {
                moe_quant_mode = MoeQuantMode::Q2_ULTRA;
                use_moe_q3 = true;
            } else if (desc.num_hidden_layers >= 20 && desc.num_experts >= 64 &&
                       std::getenv("FLM_QWEN4_DUMP_IMATRIX") == nullptr) {
                // Auto-select mixed-precision MoE mode based on available system RAM (no swap on 16GB/24GB PCs!)
                const double avail_gib = detect_available_ram_gib();
                if (avail_gib > 0.0 && avail_gib < 16.5) {
                    moe_quant_mode = MoeQuantMode::Q2_HQ;
                    use_moe_q3 = true;
                    header_print("FLM", "Auto-selected Q2_HQ 16GB MoE mode (available RAM=" +
                                        std::to_string(static_cast<int>(avail_gib * 10.0) / 10.0).substr(0, 4) + " GiB).");
                } else if (avail_gib >= 16.5 && avail_gib < 22.0) {
                    moe_quant_mode = MoeQuantMode::Q3_MID;
                    use_moe_q3 = true;
                    header_print("FLM", "Auto-selected Q3_A64 MoE mode (available RAM=" +
                                        std::to_string(static_cast<int>(avail_gib * 10.0) / 10.0).substr(0, 4) + " GiB).");
                }
            }
        }
    }

    // Optional offline imatrix calibration collector (`FLM_QWEN4_DUMP_IMATRIX=/path/to/imatrix.bin`)
    imatrix = ImatrixCollector{};
    if (const char* im_env = std::getenv("FLM_QWEN4_DUMP_IMATRIX"); im_env != nullptr && im_env[0] != '\0') {
        imatrix.active = true;
        imatrix.out_path = im_env;
        imatrix.num_layers = desc.num_hidden_layers;
        imatrix.D = desc.D;
        imatrix.inter = desc.intermediate_size;
        imatrix.num_experts = static_cast<uint32_t>(desc.num_experts);
        imatrix.up_gate_sq.assign(desc.num_hidden_layers, std::vector<double>(desc.D, 0.0));
        imatrix.down_sq.assign(desc.num_hidden_layers, std::vector<double>(desc.intermediate_size, 0.0));
    }

    npu_layer_bos_ready = false;
    if (pack_npu_bos) {
        allocate_npu_layer_bos();
    }

    // 1. Token embeddings (zero-copy mmap with fallback to load_weights)
    token_embedding.init_weights(q4nx, q4nx_path, "model.embed_tokens.weight", desc.vocab_size, desc.D);

    // 2. Final hyper-connection mixer (quantize down/up to INT8 blk-256 by default on 35B;
    //    FLM_QWEN4_HC_QUANT=q4 enables INT4 blk-32; FLM_QWEN4_HC_QUANT=bf16 or FLM_QWEN4_HC_BF16=1 keeps BF16)
    enum class HCQuantMode { BF16, I8, Q4 };
    HCQuantMode hc_mode = HCQuantMode::BF16;
    if ((desc.hc_hidden_size % 256 == 0) && (desc.hc_lowrank % 256 == 0)) {
        const char* env_q = std::getenv("FLM_QWEN4_HC_QUANT");
        const std::string qstr = env_q ? std::string(env_q) : std::string();
        if (env_flag_enabled("FLM_QWEN4_HC_BF16") || qstr == "bf16" || qstr == "BF16") {
            hc_mode = HCQuantMode::BF16;
        } else if (qstr == "i8" || qstr == "I8" || qstr == "int8" || qstr == "INT8") {
            hc_mode = HCQuantMode::I8;
        } else {
            hc_mode = HCQuantMode::Q4;  // Default on 35B: INT4 blk-32 (faster, half RAM, cos > 0.9999)
        }
    }
    auto load_hc_weights = [&](Qwen4HCWeights& dst, const std::string& norm_name,
                               const std::string& down_name, const std::string& up_name,
                               const std::string& inject_name) {
        dst.hc_norm = load_f32_vector(q4nx, norm_name, desc.hc_hidden_size, norm_already_plus1);
        auto down_bf16 = load_bf16_matrix(q4nx, down_name, static_cast<int>(desc.hc_lowrank), static_cast<int>(desc.hc_hidden_size));
        auto up_bf16 = load_bf16_matrix(q4nx, up_name, static_cast<int>(desc.hc_hidden_size), static_cast<int>(desc.hc_lowrank));
        if (hc_mode == HCQuantMode::Q4) {
            dst.down_q4 = qwen4_avx512::Q4Block32Matrix::from_bf16(down_bf16.data(), static_cast<int>(desc.hc_lowrank), static_cast<int>(desc.hc_hidden_size));
            dst.up_q4 = qwen4_avx512::Q4Block32Matrix::from_bf16(up_bf16.data(), static_cast<int>(desc.hc_hidden_size), static_cast<int>(desc.hc_lowrank));
            dst.down_i8 = {};
            dst.up_i8 = {};
            dst.input_mix_down.clear();
            dst.input_mix_up.clear();
        } else if (hc_mode == HCQuantMode::I8) {
            dst.down_i8 = qwen4_avx512::I8Block256Matrix::from_bf16(down_bf16.data(), static_cast<int>(desc.hc_lowrank), static_cast<int>(desc.hc_hidden_size));
            dst.up_i8 = qwen4_avx512::I8Block256Matrix::from_bf16(up_bf16.data(), static_cast<int>(desc.hc_hidden_size), static_cast<int>(desc.hc_lowrank));
            dst.down_q4 = {};
            dst.up_q4 = {};
            dst.input_mix_down.clear();
            dst.input_mix_up.clear();
        } else {
            dst.input_mix_down = std::move(down_bf16);
            dst.input_mix_up = std::move(up_bf16);
            dst.down_i8 = {};
            dst.up_i8 = {};
            dst.down_q4 = {};
            dst.up_q4 = {};
        }
        if (!inject_name.empty()) {
            dst.block_inject = load_bf16_matrix(q4nx, inject_name, static_cast<int>(desc.hc_count), static_cast<int>(desc.hc_hidden_size));
        } else {
            dst.block_inject.clear();
        }
    };

    load_hc_weights(
        final_hc_mixer,
        "model.hyper_connection_mixer.hc_norm.weight",
        "model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.hyper_connection_mixer.input_mix_weight_up.weight",
        ""
    );

    // 3. Shared PLE hashed n-gram table (zero-copy mmap from model.q4nx or sibling ple_ngram.q4nx)
    const int ngram_heads = static_cast<int>((desc.ngram_size - 1) * desc.heads_per_ngram);
    const int ple_head_dim = (ngram_heads > 0) ? static_cast<int>(desc.ple_embed_dim) / ngram_heads : 0;
    const std::vector<int64_t> meta_ple_mults = meta_parse_i64_array(meta, "ple_layer_multipliers");
    const std::vector<int64_t> meta_ple_offsets = meta_parse_i64_array(meta, "ple_head_offsets");
    const std::vector<int64_t> meta_ple_vocab_sizes = meta_parse_i64_array(meta, "ple_head_vocab_sizes");

    if (!desc.ple_layer_ids.empty()) {
        const std::string tname = "model.ple.ngram_embedding.weight";
        std::string ple_file_path;
        std::unique_ptr<SafeTensors> external_ple_st;
        SafeTensors* ple_st = nullptr;
        nlohmann::json ple_meta = meta;

        if (q4nx.has_tensor(tname)) {
            ple_st = &q4nx;
            ple_file_path = q4nx_path;
        } else if (!config.model_path.empty()) {
            const std::string sibling = config.model_path + "/ple_ngram.q4nx";
            if (std::filesystem::exists(sibling)) {
                external_ple_st = std::make_unique<SafeTensors>(sibling);
                if (external_ple_st->has_tensor(tname)) {
                    ple_st = external_ple_st.get();
                    ple_file_path = sibling;
                    ple_meta = external_ple_st->get_metadata();
                }
            }
        }

        if (ple_st != nullptr) {
            tensor_metadata tmeta = ple_st->get_tensor_metadata(tname);
            const size_t nbytes = (tmeta.offsets.size() >= 2 && tmeta.offsets[1] > tmeta.offsets[0])
                                      ? (tmeta.offsets[1] - tmeta.offsets[0])
                                      : tmeta.byte_size;

            qwen4_cpu::NgramHasher ref_hasher;
            ref_hasher.init(
                desc.vocab_size,
                static_cast<int>(desc.ngram_size),
                static_cast<int>(desc.heads_per_ngram),
                desc.ngram_vocab_size_base,
                desc.ngram_vocab_divisor,
                0,
                desc.eos_token_id,
                desc.seed
            );

            std::string ggml_type_tag;
            if (ple_meta.is_object() && ple_meta.contains("ple_ngram_ggml_type") && ple_meta["ple_ngram_ggml_type"].is_string()) {
                ggml_type_tag = ple_meta["ple_ngram_ggml_type"].get<std::string>();
            } else if (meta.is_object() && meta.contains("ple_ngram_ggml_type") && meta["ple_ngram_ggml_type"].is_string()) {
                ggml_type_tag = meta["ple_ngram_ggml_type"].get<std::string>();
            }

            qwen4_cpu::MappedNgramTable::RowFormat rfmt = qwen4_cpu::MappedNgramTable::RowFormat::BF16;
            int64_t num_rows = ref_hasher.padded_vocab_size;

            if (tmeta.dtype == "F32") {
                rfmt = qwen4_cpu::MappedNgramTable::RowFormat::F32;
                num_rows = (tmeta.shape.size() >= 2) ? static_cast<int64_t>(tmeta.shape[0])
                                                     : static_cast<int64_t>(nbytes / (static_cast<size_t>(ple_head_dim) * 4));
            } else if (tmeta.dtype == "BF16") {
                rfmt = qwen4_cpu::MappedNgramTable::RowFormat::BF16;
                num_rows = (tmeta.shape.size() >= 2) ? static_cast<int64_t>(tmeta.shape[0])
                                                     : static_cast<int64_t>(nbytes / (static_cast<size_t>(ple_head_dim) * 2));
            } else if (tmeta.dtype == "U8" || tmeta.dtype == "I8") {
                const size_t q50_row_bytes = (ple_head_dim >= 32 && (ple_head_dim % 32 == 0))
                                                 ? static_cast<size_t>(ple_head_dim / 32) * 22
                                                 : 0;
                const size_t q80_row_bytes = (ple_head_dim >= 32 && (ple_head_dim % 32 == 0))
                                                 ? static_cast<size_t>(ple_head_dim / 32) * 34
                                                 : 0;
                const size_t bf16_row_bytes = static_cast<size_t>(ple_head_dim) * 2;
                if (ggml_type_tag == "Q5_0" || (tmeta.shape.size() >= 2 && q50_row_bytes > 0 && tmeta.shape.back() == q50_row_bytes)) {
                    rfmt = qwen4_cpu::MappedNgramTable::RowFormat::GGML_Q5_0;
                    num_rows = (tmeta.shape.size() >= 2) ? static_cast<int64_t>(tmeta.shape[0])
                                                         : static_cast<int64_t>(nbytes / q50_row_bytes);
                } else if (ggml_type_tag == "Q8_0" || (tmeta.shape.size() >= 2 && q80_row_bytes > 0 && tmeta.shape.back() == q80_row_bytes)) {
                    rfmt = qwen4_cpu::MappedNgramTable::RowFormat::GGML_Q8_0;
                    num_rows = (tmeta.shape.size() >= 2) ? static_cast<int64_t>(tmeta.shape[0])
                                                         : static_cast<int64_t>(nbytes / q80_row_bytes);
                } else if (q50_row_bytes > 0 && nbytes == static_cast<size_t>(ref_hasher.padded_vocab_size) * q50_row_bytes) {
                    rfmt = qwen4_cpu::MappedNgramTable::RowFormat::GGML_Q5_0;
                    num_rows = ref_hasher.padded_vocab_size;
                } else if (q80_row_bytes > 0 && nbytes == static_cast<size_t>(ref_hasher.padded_vocab_size) * q80_row_bytes) {
                    rfmt = qwen4_cpu::MappedNgramTable::RowFormat::GGML_Q8_0;
                    num_rows = ref_hasher.padded_vocab_size;
                } else if (q80_row_bytes > 0 && (nbytes % q80_row_bytes == 0) &&
                           (nbytes / q80_row_bytes >= static_cast<size_t>(ref_hasher.total_vocab_size))) {
                    rfmt = qwen4_cpu::MappedNgramTable::RowFormat::GGML_Q8_0;
                    num_rows = static_cast<int64_t>(nbytes / q80_row_bytes);
                } else {
                    rfmt = qwen4_cpu::MappedNgramTable::RowFormat::BF16;
                    num_rows = static_cast<int64_t>(nbytes / bf16_row_bytes);
                }
            }

            bool mapped_ok = !ple_file_path.empty() &&
                             ngram_table.open_mapped(ple_file_path, tmeta.offsets[0], nbytes, num_rows, ple_head_dim, rfmt);
            if (!mapped_ok) {
                buffer<u8> tmp;
                ple_st->load_weights(tmp, tname);
                ngram_table.init_from_memory(tmp.data(), tmp.size(), num_rows, ple_head_dim, rfmt);
            }
        }
    }

    // 4. Per-layer weights
    layers.clear();
    layers.resize(desc.num_hidden_layers);

    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        const int lid = static_cast<int>(i);
        auto& L = layers[i];
        L.is_attn = desc.is_attn_layer(lid);

        // Attention & MLP Hyper-Connections (INT8 blk-256 on 35B, BF16 DPBF16 fallback on tiny models)
        load_hc_weights(
            L.attn_hc,
            format_layer_name("model.layer.%d.attn_hyper_connection.hc_norm.weight", lid),
            format_layer_name("model.layer.%d.attn_hyper_connection.input_mix_weight_down.weight", lid),
            format_layer_name("model.layer.%d.attn_hyper_connection.input_mix_weight_up.weight", lid),
            format_layer_name("model.layer.%d.attn_hyper_connection.block_inject_weight.weight", lid)
        );
        load_hc_weights(
            L.mlp_hc,
            format_layer_name("model.layer.%d.mlp_hyper_connection.hc_norm.weight", lid),
            format_layer_name("model.layer.%d.mlp_hyper_connection.input_mix_weight_down.weight", lid),
            format_layer_name("model.layer.%d.mlp_hyper_connection.input_mix_weight_up.weight", lid),
            format_layer_name("model.layer.%d.mlp_hyper_connection.block_inject_weight.weight", lid)
        );

        // Optional PLE layer
        const int ple_idx = desc.get_ple_layer_index(lid);
        if (ple_idx >= 0) {
            L.ple.enabled = true;
            L.ple.ple_layer_index = ple_idx;
            L.ple.hasher.init(
                desc.vocab_size,
                static_cast<int>(desc.ngram_size),
                static_cast<int>(desc.heads_per_ngram),
                desc.ngram_vocab_size_base,
                desc.ngram_vocab_divisor,
                ple_idx,
                desc.eos_token_id,
                desc.seed
            );
            // Override hash multipliers/offsets/vocab sizes with exact GGUF checkpoint constants when present
            const size_t mult_start = static_cast<size_t>(ple_idx) * desc.ngram_size;
            if (meta_ple_mults.size() >= mult_start + desc.ngram_size) {
                L.ple.hasher.layer_multipliers.assign(
                    meta_ple_mults.begin() + static_cast<std::ptrdiff_t>(mult_start),
                    meta_ple_mults.begin() + static_cast<std::ptrdiff_t>(mult_start + desc.ngram_size)
                );
            }
            const size_t head_start = static_cast<size_t>(ple_idx) * static_cast<size_t>(ngram_heads);
            if (meta_ple_offsets.size() >= head_start + static_cast<size_t>(ngram_heads)) {
                L.ple.hasher.head_offsets.assign(
                    meta_ple_offsets.begin() + static_cast<std::ptrdiff_t>(head_start),
                    meta_ple_offsets.begin() + static_cast<std::ptrdiff_t>(head_start + ngram_heads)
                );
            }
            if (meta_ple_vocab_sizes.size() >= head_start + static_cast<size_t>(ngram_heads)) {
                L.ple.hasher.head_vocab_sizes.assign(
                    meta_ple_vocab_sizes.begin() + static_cast<std::ptrdiff_t>(head_start),
                    meta_ple_vocab_sizes.begin() + static_cast<std::ptrdiff_t>(head_start + ngram_heads)
                );
                int64_t tot = 0;
                for (int64_t v : L.ple.hasher.head_vocab_sizes) tot += v;
                L.ple.hasher.total_vocab_size = tot;
                L.ple.hasher.padded_vocab_size =
                    ((tot + desc.ngram_vocab_divisor - 1) / desc.ngram_vocab_divisor) * desc.ngram_vocab_divisor;
            }
            L.ple.key_proj_bf16 = load_bf16_matrix(q4nx, format_layer_name("model.layer.%d.ple.key_proj.weight", lid),
                                                   static_cast<int>(desc.hc_hidden_size), static_cast<int>(desc.ple_embed_dim));
            L.ple.value_proj_bf16 = load_bf16_matrix(q4nx, format_layer_name("model.layer.%d.ple.value_proj.weight", lid),
                                                     static_cast<int>(desc.D), static_cast<int>(desc.ple_embed_dim));
            L.ple.norm_key = load_f32_vector(q4nx, format_layer_name("model.layer.%d.ple.norm_key.weight", lid),
                                             desc.hc_hidden_size, norm_already_plus1);
            L.ple.norm_query = load_f32_vector(q4nx, format_layer_name("model.layer.%d.ple.norm_query.weight", lid),
                                               desc.hc_hidden_size, norm_already_plus1);
            L.ple.norm_conv = load_f32_vector(q4nx, format_layer_name("model.layer.%d.ple.norm_conv.weight", lid),
                                              desc.hc_hidden_size, norm_already_plus1);
            L.ple.conv1d = load_conv1d_f32(q4nx, format_layer_name("model.layer.%d.ple.conv1d.weight", lid),
                                           static_cast<int>(desc.hc_hidden_size), static_cast<int>(desc.ple_conv_kernel_size));
        }

        // Sequence mixer: Full Attention (QSA) vs Linear Attention (GatedDeltaNet)
        bool layer_is_packed_gguf = pack_npu_bos;
        if (L.is_attn) {
            if (!pack_npu_bos) {
                L.attn_q_proj = load_quant_matrix(q4nx, format_layer_name("model.layer.%d.self_attn.q_proj.weight", lid),
                                                  static_cast<int>(2 * desc.DQ), static_cast<int>(desc.D));
                L.attn_k_proj = load_quant_matrix(q4nx, format_layer_name("model.layer.%d.self_attn.k_proj.weight", lid),
                                                  static_cast<int>(desc.DK), static_cast<int>(desc.D));
                L.attn_v_proj = load_quant_matrix(q4nx, format_layer_name("model.layer.%d.self_attn.v_proj.weight", lid),
                                                  static_cast<int>(desc.DV), static_cast<int>(desc.D));
                L.attn_o_proj = load_quant_matrix(q4nx, format_layer_name("model.layer.%d.self_attn.o_proj.weight", lid),
                                                  static_cast<int>(desc.D), static_cast<int>(desc.DQ));
                layer_is_packed_gguf = qwen4_cpu::is_packed_quant(L.attn_q_proj.format);
            }
            L.attn_q_norm = load_f32_vector(q4nx, format_layer_name("model.layer.%d.self_attn.q_norm.weight", lid),
                                            desc.DH, norm_already_plus1);
            L.attn_k_norm = load_f32_vector(q4nx, format_layer_name("model.layer.%d.self_attn.k_norm.weight", lid),
                                            desc.DH, norm_already_plus1);
            L.attn_q_gate_interleaved = q_proj_interleaved;

            // QSA Indexer
            const std::string iq_name = format_layer_name("model.layer.%d.self_attn.indexer.q_proj.weight", lid);
            const std::string ik_name = format_layer_name("model.layer.%d.self_attn.indexer.k_proj.weight", lid);
            const std::string iqk_name = format_layer_name("model.layer.%d.self_attn.indexer.index_qk_proj.weight", lid);
            const int iq_rows = static_cast<int>(desc.indexer_n_heads * desc.indexer_head_dim);
            const int ik_rows = static_cast<int>(desc.indexer_kv_heads * desc.indexer_head_dim);

            if (q4nx.has_tensor(iq_name) && q4nx.has_tensor(ik_name)) {
                L.idx_q_proj = load_f32_matrix(q4nx, iq_name, iq_rows, static_cast<int>(desc.D));
                L.idx_k_proj = load_f32_matrix(q4nx, ik_name, ik_rows, static_cast<int>(desc.D));
            } else if (q4nx.has_tensor(iqk_name)) {
                std::vector<float> fused = load_f32_matrix(q4nx, iqk_name, iq_rows + ik_rows, static_cast<int>(desc.D));
                const size_t q_elems = static_cast<size_t>(iq_rows) * desc.D;
                L.idx_q_proj.assign(fused.begin(), fused.begin() + static_cast<std::ptrdiff_t>(q_elems));
                L.idx_k_proj.assign(fused.begin() + static_cast<std::ptrdiff_t>(q_elems), fused.end());
            }

            const std::string iqn_name = format_layer_name("model.layer.%d.self_attn.indexer.q_layernorm.weight", lid);
            const std::string ikn_name = format_layer_name("model.layer.%d.self_attn.indexer.k_layernorm.weight", lid);
            if (q4nx.has_tensor(iqn_name) && q4nx.has_tensor(ikn_name)) {
                L.idx_q_norm = load_f32_vector(q4nx, iqn_name, desc.indexer_head_dim, norm_already_plus1);
                L.idx_k_norm = load_f32_vector(q4nx, ikn_name, desc.indexer_head_dim, norm_already_plus1);
            }
        } else {
            if (!pack_npu_bos) {
                L.lin_qkv_proj = load_quant_matrix(q4nx, format_layer_name("model.layer.%d.linear_attn.qkv_proj.weight", lid),
                                                   static_cast<int>(desc.Linear_DQKV), static_cast<int>(desc.D));
                L.lin_z_proj = load_quant_matrix(q4nx, format_layer_name("model.layer.%d.self_attn.gate_proj.weight", lid),
                                                 static_cast<int>(desc.Linear_DV), static_cast<int>(desc.D));
                L.lin_out_proj = load_quant_matrix(q4nx, format_layer_name("model.layer.%d.linear_attn.ssm_out_proj.weight", lid),
                                                   static_cast<int>(desc.D), static_cast<int>(desc.Linear_DV));
                layer_is_packed_gguf = qwen4_cpu::is_packed_quant(L.lin_qkv_proj.format);
            }

            const std::string alpha_bf16 = format_layer_name("model.layer.%d.linear_attn.ssm_alpha_proj.bf16.weight", lid);
            const std::string beta_bf16 = format_layer_name("model.layer.%d.linear_attn.ssm_beta_proj.bf16.weight", lid);
            const std::string alpha_name = q4nx.has_tensor(alpha_bf16)
                                               ? alpha_bf16
                                               : format_layer_name("model.layer.%d.linear_attn.ssm_alpha_proj.weight", lid);
            const std::string beta_name = q4nx.has_tensor(beta_bf16)
                                              ? beta_bf16
                                              : format_layer_name("model.layer.%d.linear_attn.ssm_beta_proj.weight", lid);
            L.lin_alpha_proj = load_f32_matrix(q4nx, alpha_name, static_cast<int>(desc.linear_num_v_heads),
                                               static_cast<int>(desc.D), layer_is_packed_gguf);
            L.lin_beta_proj = load_f32_matrix(q4nx, beta_name, static_cast<int>(desc.linear_num_v_heads),
                                              static_cast<int>(desc.D), layer_is_packed_gguf);

            L.lin_conv1d = load_conv1d_f32(q4nx, format_layer_name("model.layer.%d.linear_attn.ssm_conv1d.weight", lid),
                                           static_cast<int>(desc.Linear_DQKV), static_cast<int>(desc.conv_kernel_size));
            L.lin_ssm_a = load_f32_vector(q4nx, format_layer_name("model.layer.%d.linear_attn.ssm_a", lid),
                                          desc.linear_num_v_heads);
            L.lin_ssm_dt = load_f32_vector(q4nx, format_layer_name("model.layer.%d.linear_attn.ssm_dt.bias", lid),
                                           desc.linear_num_v_heads);
            // Note: ssm_norm is Qwen4MoeTextRMSNormGated (plain multiply by weight, NOT 1+weight)
            L.lin_ssm_norm = load_f32_vector(q4nx, format_layer_name("model.layer.%d.linear_attn.ssm_norm.weight", lid),
                                             desc.linear_v_head_dim, false);

            if (explicit_ssm_a_neg) {
                L.lin_a_is_neg_exp = true;
            } else if (explicit_ssm_a_log || env_flag_enabled("FLM_QWEN4_SSM_A_IS_LOG")) {
                L.lin_a_is_neg_exp = false;
            } else {
                // Q4NX `linear_attn.ssm_a` stores -exp(A_log) (matching Qwen3.6 Q4NX & GGUF convention).
                L.lin_a_is_neg_exp = true;
            }
        }

        // Sparse MoE weights
        L.moe_router = load_f32_matrix(q4nx, format_layer_name("model.layer.%d.moe_router.weight", lid),
                                       desc.num_experts, static_cast<int>(desc.D), layer_is_packed_gguf);
        L.moe_shared_gate_inp = load_f32_vector(q4nx, format_layer_name("model.layer.%d.shared_expert_gate.weight", lid),
                                                desc.D);
        if (pack_npu_bos) {
            pack_layer_npu_bos(lid, q4nx, L, L.is_attn);
            // Periodically drop one-shot model.q4nx page cache so loading 21 GB doesn't push hot host weights to swap/zram
            if ((i & 3u) == 3u) {
                drop_file_page_cache(q4nx_path);
            }
        } else {
            L.moe_gate_exps = load_quant_matrix(q4nx, format_layer_name("model.layer.%d.mlp.gate_exps_proj.weight", lid),
                                                desc.num_experts * static_cast<int>(desc.intermediate_size), static_cast<int>(desc.D));
            L.moe_up_exps = load_quant_matrix(q4nx, format_layer_name("model.layer.%d.mlp.up_exps_proj.weight", lid),
                                              desc.num_experts * static_cast<int>(desc.intermediate_size), static_cast<int>(desc.D));
            L.moe_down_exps = load_quant_matrix(q4nx, format_layer_name("model.layer.%d.mlp.down_exps_proj.weight", lid),
                                                desc.num_experts * static_cast<int>(desc.D), static_cast<int>(desc.intermediate_size));
            L.moe_gate_shexp = load_quant_matrix(q4nx, format_layer_name("model.layer.%d.mlp.share_gate_exps_proj.weight", lid),
                                                 static_cast<int>(desc.shared_intermediate_size), static_cast<int>(desc.D));
            L.moe_up_shexp = load_quant_matrix(q4nx, format_layer_name("model.layer.%d.mlp.share_up_exps_proj.weight", lid),
                                               static_cast<int>(desc.shared_intermediate_size), static_cast<int>(desc.D));
            L.moe_down_shexp = load_quant_matrix(q4nx, format_layer_name("model.layer.%d.mlp.share_down_exps_proj.weight", lid),
                                                 static_cast<int>(desc.D), static_cast<int>(desc.shared_intermediate_size));
        }
    }
    npu_layer_bos_ready = pack_npu_bos;

    // 5. LM Head (NPU lm_head_q4k.xclbin [4.625 bpw] or lm_head.xclbin [Q8_0], else host CPU or tied embedding)
    use_npu_lm_head = false;
    if (q4nx.has_tensor("lm_head.weight")) {
        lm_head_tied_to_embedding = false;
        const tensor_metadata lm_meta = q4nx.get_tensor_metadata("lm_head.weight");
        const auto lm_fmt = detect_quant_format(lm_meta, static_cast<int>(desc.vocab_size), static_cast<int>(desc.D));
        const bool can_run_npu_lm = (!use_cpu_ref && lm_head_app_manager != nullptr && sequence != nullptr && desc.D == 2048) &&
                                    ((use_npu_lm_head_q4k && (lm_fmt == qwen4_cpu::WeightFormat::Q8_0 || lm_fmt == qwen4_cpu::WeightFormat::Q4_K)) ||
                                     (!use_npu_lm_head_q4k && lm_fmt == qwen4_cpu::WeightFormat::Q8_0));
        if (can_run_npu_lm) {
            buffer<u8> raw_lm;
            q4nx.load_weights(raw_lm, "lm_head.weight");
            const flm_dtype_t lm_dtype = use_npu_lm_head_q4k ? flm_q4k : flm_q80;

            if (use_npu_lm_head_q4k && lm_fmt == qwen4_cpu::WeightFormat::Q8_0) {
                namespace lq = qwen4_lm_head_q4k;
                const int64_t n_blks = static_cast<int64_t>(raw_lm.size() / lq::Q80_BLOCK);
                buffer<u8> q4k_lm(static_cast<size_t>(n_blks) * lq::Q4K_BLOCK);
                #pragma omp parallel for schedule(dynamic, 64)
                for (int64_t b = 0; b < n_blks; ++b) {
                    lq::q80_to_q4k(
                        raw_lm.data() + static_cast<size_t>(b) * lq::Q80_BLOCK,
                        q4k_lm.data() + static_cast<size_t>(b) * lq::Q4K_BLOCK
                    );
                }
                raw_lm = buffer<u8>();  // release Q8_0 staging buffer before allocating BO
                lm_head_weights_bo = lm_head_app.create_bo_buffer<u8>(desc.get_lm_head_w_size(flm_q4k));
                std::memset(lm_head_weights_bo.data(), 0, lm_head_weights_bo.size());
                qwen4_moe_desc::reorder_cpy_lm_head(lm_head_weights_bo.data(), q4k_lm, static_cast<int>(desc.D), flm_q4k, 4);
            } else {
                lm_head_weights_bo = lm_head_app.create_bo_buffer<u8>(desc.get_lm_head_w_size(lm_dtype));
                std::memset(lm_head_weights_bo.data(), 0, lm_head_weights_bo.size());
                qwen4_moe_desc::reorder_cpy_lm_head(lm_head_weights_bo.data(), raw_lm, static_cast<int>(desc.D), lm_dtype, 4);
            }
            lm_head_weights_bo.sync_to_device();

            lm_head_x_bo = lm_head_app.create_bo_buffer<bf16>(static_cast<size_t>(desc.D) * 2);
            lm_head_logits_bo = lm_head_app.create_bo_buffer<bf16>(desc.vocab_size_padded);
            lm_head_x_bo.memset(static_cast<bf16>(0.0f));
            lm_head_logits_bo.memset(static_cast<bf16>(0.0f));

            sequence->gen_lm_head_seq(lm_head_app.seq(), static_cast<int>(desc.vocab_size_padded), static_cast<int>(desc.D), lm_dtype);
            lm_head_run = lm_head_app.create_run(lm_head_logits_bo, lm_head_weights_bo, lm_head_x_bo);
            use_npu_lm_head = true;
        } else {
            lm_head_weight = load_quant_matrix(q4nx, "lm_head.weight", static_cast<int>(desc.vocab_size), static_cast<int>(desc.D));
        }
    } else {
        lm_head_tied_to_embedding = true;
    }

    // 6. Release stale model.q4nx file page cache and pin hot host HC/PLE weights against zram/swap faults
    if (pack_npu_bos) {
        drop_file_page_cache(q4nx_path);
        const bool allow_mlock = !env_flag_enabled("FLM_QWEN4_NO_MLOCK");
        auto pin_hc = [&](const Qwen4HCWeights& hc) {
            pin_hot_buffer(hc.hc_norm.data(), hc.hc_norm.size() * sizeof(float), allow_mlock);
            pin_hot_buffer(hc.block_inject.data(), hc.block_inject.size() * sizeof(uint16_t), allow_mlock);
            pin_hot_buffer(hc.down_q4.qs.data(), hc.down_q4.qs.size(), allow_mlock);
            pin_hot_buffer(hc.down_q4.scales.data(), hc.down_q4.scales.size() * sizeof(uint16_t), allow_mlock);
            pin_hot_buffer(hc.up_q4.qs.data(), hc.up_q4.qs.size(), allow_mlock);
            pin_hot_buffer(hc.up_q4.scales.data(), hc.up_q4.scales.size() * sizeof(uint16_t), allow_mlock);
            pin_hot_buffer(hc.down_i8.data.data(), hc.down_i8.data.size(), allow_mlock);
            pin_hot_buffer(hc.down_i8.scales.data(), hc.down_i8.scales.size() * sizeof(float), allow_mlock);
            pin_hot_buffer(hc.up_i8.data.data(), hc.up_i8.data.size(), allow_mlock);
            pin_hot_buffer(hc.up_i8.scales.data(), hc.up_i8.scales.size() * sizeof(float), allow_mlock);
            pin_hot_buffer(hc.input_mix_down.data(), hc.input_mix_down.size() * sizeof(uint16_t), allow_mlock);
            pin_hot_buffer(hc.input_mix_up.data(), hc.input_mix_up.size() * sizeof(uint16_t), allow_mlock);
        };
        pin_hc(final_hc_mixer);
        for (const auto& L : layers) {
            pin_hc(L.attn_hc);
            pin_hc(L.mlp_hc);
            if (L.ple.enabled) {
                pin_hot_buffer(L.ple.key_proj_bf16.data(), L.ple.key_proj_bf16.size() * sizeof(uint16_t), allow_mlock);
                pin_hot_buffer(L.ple.value_proj_bf16.data(), L.ple.value_proj_bf16.size() * sizeof(uint16_t), allow_mlock);
            }
        }
    }

    load_mtp_weights(static_cast<int>(hc_mode));

    weights_loaded = true;
    clear_context();
}

void qwen4_moe_npu::Impl::compute_logits_f32(const float* hidden_last, bf16* logits_out) {
    if (use_npu_lm_head) {
        // CRITICAL RMSNorm Neutralization for Qwen3.5/3.6 lm_head.xclbin:
        // AIE unconditionally computes rms_norm(x[0..D), x[0..D), x[D..2D)) before Q8_0 GEMV.
        // Setting x[D..2D) = bf16(r) where r = sqrt(mean(h_bf16^2) + eps) cancels the 1/r division,
        // and rescaling the output logits by (r / float(r_bf16)) keeps temperature sampling exact!
        const uint32_t D = desc.D;
        bf16* x_ptr = lm_head_x_bo.data();
        double sum_sq = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            bf16 hb = static_cast<bf16>(hidden_last[i]);
            x_ptr[i] = hb;
            const double hf = static_cast<double>(static_cast<float>(hb));
            sum_sq += hf * hf;
        }
        const float r = std::sqrt(static_cast<float>(sum_sq / static_cast<double>(D)) + desc.rms_norm_eps);
        const bf16 r_bf16 = static_cast<bf16>(r);
        std::fill(x_ptr + D, x_ptr + 2 * D, r_bf16);

        lm_head_x_bo.sync_to_device();
        lm_head_run.start();
        flm::npu::wait_for_completion(lm_head_run, "qwen4_lm_head_run");
        lm_head_logits_bo.sync_from_device();

        const float r_bf16_f = static_cast<float>(r_bf16);
        const float rescale = (r_bf16_f != 0.0f) ? (r / r_bf16_f) : 1.0f;
        const bf16* src_logits = lm_head_logits_bo.data();
        const uint32_t V = desc.vocab_size;
        if (std::fabs(rescale - 1.0f) < 1e-6f) {
            std::memcpy(logits_out, src_logits, static_cast<size_t>(V) * sizeof(bf16));
        } else {
            const __m512 vscale = _mm512_set1_ps(rescale);
            uint32_t v = 0;
            for (; v + 16 <= V; v += 16) {
                __m512 lv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_logits + v)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(logits_out + v), f32o_bf16_512(_mm512_mul_ps(lv, vscale)));
            }
            for (; v < V; ++v) {
                logits_out[v] = static_cast<bf16>(static_cast<float>(src_logits[v]) * rescale);
            }
        }
        return;
    }

    std::vector<float> logits_f32(desc.vocab_size, 0.0f);
    if (!lm_head_tied_to_embedding && lm_head_weight.valid()) {
        qwen4_cpu::linear_quant_f32(logits_f32.data(), hidden_last, lm_head_weight.view(), 1);
    } else {
        // Tied embedding fallback
        #pragma omp parallel for schedule(static) if (desc.vocab_size >= 256)
        for (int v = 0; v < static_cast<int>(desc.vocab_size); ++v) {
            std::vector<float> row(desc.D);
            token_embedding.lookup_f32(v, row.data());
            float acc = 0.0f;
            for (uint32_t d = 0; d < desc.D; ++d) acc += hidden_last[d] * row[d];
            logits_f32[static_cast<size_t>(v)] = acc;
        }
    }

    for (uint32_t v = 0; v < desc.vocab_size; ++v) {
        logits_out[v] = static_cast<bf16>(logits_f32[v]);
    }
}

buffer<bf16> qwen4_moe_npu::Impl::run_sequence_cpu(const std::vector<int>& ids) {
    if (!weights_loaded) {
        throw std::runtime_error("qwen4_moe_npu: load_weights() must be called before forward/prefill");
    }
    const int seq_len = static_cast<int>(ids.size());
    if (seq_len == 0) {
        return logits_valid;
    }

    if (current_context_length + seq_len > static_cast<int>(MAX_L)) {
        update_max_length(static_cast<uint32_t>(current_context_length + seq_len + 256));
    }

    const int D = static_cast<int>(desc.D);
    const int hc_count = static_cast<int>(desc.hc_count);
    const int hc_hidden = static_cast<int>(desc.hc_hidden_size);
    const int past_len = current_context_length;

    // 1. Token embeddings -> repeat across hc_count streams: [seq_len, hc_hidden]
    token_embedding.prefetch(ids.data(), ids.size());
    std::vector<float> hyper_states(static_cast<size_t>(seq_len) * hc_hidden);
    std::vector<float> tok_emb(D);
    std::vector<int64_t> ids_i64(seq_len);
    for (int t = 0; t < seq_len; ++t) {
        ids_i64[t] = static_cast<int64_t>(ids[t]);
        token_embedding.lookup_f32(ids[t], tok_emb.data());
        float* ht = hyper_states.data() + static_cast<size_t>(t) * hc_hidden;
        for (int c = 0; c < hc_count; ++c) {
            std::memcpy(ht + static_cast<size_t>(c) * D, tok_emb.data(), static_cast<size_t>(D) * sizeof(float));
        }
    }

    // Reusable per-layer working buffers
    std::vector<float> mixed(static_cast<size_t>(seq_len) * D);
    std::vector<float> inject_w(static_cast<size_t>(seq_len) * hc_count);
    std::vector<float> block_out(static_cast<size_t>(seq_len) * D);

    // 2. Decoder stack
    for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; ++layer_idx) {
        const auto& L = layers[layer_idx];

        // 2a. Optional PLE layer (residual add into hyper_states)
        if (L.ple.enabled && ngram_table.valid()) {
            std::vector<int64_t> ngram_ids;
            std::vector<int64_t> next_ctx;
            L.ple.hasher.compute_ids(ngram_ids, ple_states[layer_idx].token_ctx, ids_i64, &next_ctx);
            ple_states[layer_idx].token_ctx = std::move(next_ctx);

            std::vector<float> ple_embeds(static_cast<size_t>(seq_len) * desc.ple_embed_dim);
            ngram_table.lookup_batch(ngram_ids.data(), seq_len, L.ple.hasher.ngram_heads, ple_embeds.data());

            std::vector<float> ple_delta(static_cast<size_t>(seq_len) * hc_hidden);
            run_ple_layer(ple_delta.data(), hyper_states.data(), ple_embeds.data(), L.ple, ple_states[layer_idx].conv_state.data(), seq_len);
            for (size_t i = 0; i < hyper_states.size(); ++i) {
                hyper_states[i] += ple_delta[i];
            }
        }

        // 2b. Attention / Linear-Attention Hyper-Connection mix
        run_hc_mix(mixed.data(), inject_w.data(), hyper_states.data(), L.attn_hc, seq_len);

        // 2c. Sequence mixer: QSA Full Attention or Gated DeltaNet
        if (L.is_attn) {
            qwen4_cpu::QSAAttentionWeights aw;
            if (L.attn_q_gate_interleaved) {
                aw.q_proj = L.attn_q_proj.view();
                aw.q_gate_interleaved = true;
            } else {
                aw.q_proj = L.attn_q_proj.slice_rows(0, static_cast<int>(desc.DQ));
                aw.gate_proj = L.attn_q_proj.slice_rows(static_cast<int>(desc.DQ), static_cast<int>(desc.DQ));
                aw.q_gate_interleaved = false;
            }
            aw.k_proj = L.attn_k_proj.view();
            aw.v_proj = L.attn_v_proj.view();
            aw.o_proj = L.attn_o_proj.view();
            aw.q_norm = L.attn_q_norm.data();
            aw.k_norm = L.attn_k_norm.data();
            if (!L.idx_q_proj.empty() && !L.idx_k_proj.empty() && !L.idx_q_norm.empty() && !L.idx_k_norm.empty()) {
                aw.indexer_q_proj = L.idx_q_proj.data();
                aw.indexer_k_proj = L.idx_k_proj.data();
                aw.indexer_q_norm = L.idx_q_norm.data();
                aw.indexer_k_norm = L.idx_k_norm.data();
            }

            qwen4_cpu::qsa_attention_prefill(
                block_out.data(),
                mixed.data(),
                reinterpret_cast<uint16_t*>(k_caches[layer_idx].data()),
                reinterpret_cast<uint16_t*>(v_caches[layer_idx].data()),
                qsa_states[layer_idx],
                aw,
                desc.inv_freq.data(),
                seq_len,
                past_len,
                static_cast<int>(MAX_L),
                D,
                static_cast<int>(desc.num_heads),
                static_cast<int>(desc.num_kv_heads),
                static_cast<int>(desc.DH),
                static_cast<int>(desc.RoPE_DIM),
                static_cast<int>(desc.indexer_n_heads),
                static_cast<int>(desc.indexer_head_dim),
                static_cast<int>(desc.indexer_budget),
                static_cast<int>(desc.indexer_compress_ratio),
                desc.rms_norm_eps
            );
        } else {
            qwen4_cpu::GatedDeltaNetWeights dw;
            dw.qkv_proj = L.lin_qkv_proj.view();
            dw.z_proj = L.lin_z_proj.view();
            dw.out_proj = L.lin_out_proj.view();
            dw.alpha_proj = L.lin_alpha_proj.data();
            dw.beta_proj = L.lin_beta_proj.data();
            dw.conv1d_w = L.lin_conv1d.data();
            dw.ssm_a = L.lin_ssm_a.data();
            dw.dt_bias = L.lin_ssm_dt.data();
            dw.ssm_norm = L.lin_ssm_norm.data();
            dw.a_is_neg_exp = L.lin_a_is_neg_exp;
            dw.use_sigmoid_gate = (desc.output_gate_type == "sigmoid");

            qwen4_cpu::gated_deltanet_prefill(
                block_out.data(),
                mixed.data(),
                delta_states[layer_idx],
                dw,
                seq_len,
                D,
                static_cast<int>(desc.linear_num_qk_heads),
                static_cast<int>(desc.linear_num_v_heads),
                static_cast<int>(desc.linear_qk_head_dim),
                static_cast<int>(desc.linear_v_head_dim),
                static_cast<int>(desc.conv_kernel_size),
                desc.rms_norm_eps
            );
        }

        // 2d. Inject attention block output back into hyper_states
        qwen4_avx512::qwen4_gated_residual_inject_avx512(hyper_states.data(), block_out.data(), inject_w.data(), seq_len, D, hc_count);

        // 2e. MLP Hyper-Connection mix
        run_hc_mix(mixed.data(), inject_w.data(), hyper_states.data(), L.mlp_hc, seq_len);

        // 2f. Sparse MoE block
        qwen4_cpu::SparseMoeWeights mw;
        mw.router_w = L.moe_router.data();
        mw.shared_expert_gate_w = L.moe_shared_gate_inp.data();
        mw.gate_exps = &L.moe_gate_exps;
        mw.up_exps = &L.moe_up_exps;
        mw.down_exps = &L.moe_down_exps;
        mw.sh_gate = L.moe_gate_shexp.view();
        mw.sh_up = L.moe_up_shexp.view();
        mw.sh_down = L.moe_down_shexp.view();

        qwen4_cpu::moe_block_forward(
            block_out.data(),
            mixed.data(),
            mw,
            seq_len,
            D,
            static_cast<int>(desc.intermediate_size),
            static_cast<int>(desc.shared_intermediate_size),
            desc.num_experts,
            desc.num_activate_experts,
            desc.norm_topk_prob
        );

        // 2g. Inject MoE output back into hyper_states
        qwen4_avx512::qwen4_gated_residual_inject_avx512(hyper_states.data(), block_out.data(), inject_w.data(), seq_len, D, hc_count);
    }

    // 3. Final Hyper-Connection mixer (only need the last token for next-token logits)
    std::vector<float> final_hidden(D);
    run_hc_mix(final_hidden.data(), nullptr, hyper_states.data() + static_cast<size_t>(seq_len - 1) * hc_hidden, final_hc_mixer, 1);

    // 4. LM head logits
    compute_logits_f32(final_hidden.data(), logits_valid.data());

    current_context_length += seq_len;
    general_token_idx += seq_len;
    return logits_valid;
}

void qwen4_moe_npu::Impl::update_decode_rope_weights(int pos) {
    const uint32_t half_rope = desc.RoPE_DIM / 2;
    std::vector<bf16> cos_sin(desc.RoPE_DIM);
    for (uint32_t j = 0; j < half_rope; ++j) {
        const float angle = desc.inv_freq[j] * static_cast<float>(pos);
        cos_sin[j] = static_cast<bf16>(std::cos(angle));
        cos_sin[half_rope + j] = static_cast<bf16>(std::sin(angle));
    }
    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        if (!desc.is_attn_layer(static_cast<int>(i))) continue;
        std::memcpy(npu_rope_ssm_weights[i].data(), cos_sin.data(), desc.RoPE_DIM * sizeof(bf16));
        npu_rope_ssm_weights[i].sync_to_device();
    }
}

void qwen4_moe_npu::Impl::sync_host_states_to_npu_bos() {
    if (!npu_layer_bos_ready || !host_state_dirty) return;
    const size_t conv_elems = static_cast<size_t>(desc.conv_kernel_size - 1) * desc.Linear_DQKV;
    const size_t s_offset_bf16 = desc.get_s_offset();

    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        if (!desc.is_attn_layer(static_cast<int>(i))) {
            qwen4_prefill_cpu::f32_to_bf16(npu_kv_caches[i].data(), delta_states[i].conv_state.data(), conv_elems);
            std::memcpy(
                static_cast<void*>(npu_kv_caches[i].data() + s_offset_bf16),
                delta_states[i].S.data(),
                delta_states[i].S.size() * sizeof(float)
            );
            npu_kv_caches[i].sync_to_device();
        } else {
            const size_t half = npu_kv_caches[i].size() / 2;
            const size_t rows = static_cast<size_t>(std::max(0, current_context_length));
            if (rows > 0) {
                std::memcpy(npu_kv_caches[i].data(), k_caches[i].data(), rows * desc.DK * sizeof(bf16));
                std::memcpy(npu_kv_caches[i].data() + half, v_caches[i].data(), rows * desc.DV * sizeof(bf16));
            }
            if (rows < MAX_L) {
                const size_t rem = MAX_L - rows;
                std::memset(npu_kv_caches[i].data() + rows * desc.DK, 0, rem * desc.DK * sizeof(bf16));
                std::memset(npu_kv_caches[i].data() + half + rows * desc.DV, 0, rem * desc.DV * sizeof(bf16));
            }
            npu_kv_caches[i].sync_to_device();
        }
    }
    host_state_dirty = false;
}

void qwen4_moe_npu::Impl::sync_npu_bos_to_host_states() {
    if (!npu_layer_bos_ready || !npu_state_dirty) return;
    const size_t conv_elems = static_cast<size_t>(desc.conv_kernel_size - 1) * desc.Linear_DQKV;
    const size_t s_offset_bf16 = desc.get_s_offset();
    const size_t rows = static_cast<size_t>(std::max(0, current_context_length));

    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        npu_kv_caches[i].sync_from_device();
        if (!desc.is_attn_layer(static_cast<int>(i))) {
            qwen4_prefill_cpu::bf16_to_f32(delta_states[i].conv_state.data(), npu_kv_caches[i].data(), conv_elems);
            std::memcpy(
                delta_states[i].S.data(),
                npu_kv_caches[i].data() + s_offset_bf16,
                delta_states[i].S.size() * sizeof(float)
            );
        } else if (rows > 0) {
            const size_t half = npu_kv_caches[i].size() / 2;
            std::memcpy(k_caches[i].data(), npu_kv_caches[i].data(), rows * desc.DK * sizeof(bf16));
            std::memcpy(v_caches[i].data(), npu_kv_caches[i].data() + half, rows * desc.DV * sizeof(bf16));
        }
    }
    npu_state_dirty = false;
}

void qwen4_moe_npu::Impl::prefetch_ple_for_tokens(
    const std::vector<int64_t>& ids_i64,
    std::vector<std::vector<int64_t>>& cached_ngram_ids
) {
    cached_ngram_ids.assign(desc.num_hidden_layers, {});
    if (!ngram_table.valid() || ids_i64.empty()) return;
    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        if (!layers[i].ple.enabled) continue;
        std::vector<int64_t> next_ctx;
        layers[i].ple.hasher.compute_ids(cached_ngram_ids[i], ple_states[i].token_ctx, ids_i64, &next_ctx);
        ple_states[i].token_ctx = std::move(next_ctx);
        ngram_table.prefetch(cached_ngram_ids[i].data(), cached_ngram_ids[i].size());
    }
}

buffer<bf16> qwen4_moe_npu::Impl::run_prefill_npu(const std::vector<int>& ids) {
    if (!weights_loaded) {
        throw std::runtime_error("qwen4_moe_npu: load_weights() must be called before prefill");
    }
    const int total_len = static_cast<int>(ids.size());
    if (total_len == 0) return logits_valid;

    // Ensure host K/V caches & NPU BOs are coherent before prefill starts
    if (host_state_dirty) {
        sync_host_states_to_npu_bos();
    } else if (npu_state_dirty && current_context_length > 0) {
        // Sync attention K/V rows produced by prior native NPU decode into host k_caches/v_caches
        const size_t rows = static_cast<size_t>(current_context_length);
        for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
            if (!desc.is_attn_layer(static_cast<int>(i))) continue;
            npu_kv_caches[i].sync_from_device();
            const size_t half = npu_kv_caches[i].size() / 2;
            std::memcpy(k_caches[i].data(), npu_kv_caches[i].data(), rows * desc.DK * sizeof(bf16));
            std::memcpy(v_caches[i].data(), npu_kv_caches[i].data() + half, rows * desc.DV * sizeof(bf16));
        }
    }

    int chunk_limit = static_cast<int>(desc.indexer_budget);
    if (chunk_limit < 512) chunk_limit = 2048;
    chunk_limit = std::min(chunk_limit, 2048);

    const int D = static_cast<int>(desc.D);
    const int hc_count = static_cast<int>(desc.hc_count);
    const int hc_hidden = static_cast<int>(desc.hc_hidden_size);
    const bool use_sigmoid_gate = (desc.output_gate_type == "sigmoid");

    // Batch prefetch token embeddings for the entire prompt up front
    token_embedding.prefetch(ids.data(), ids.size());

    for (int offset = 0; offset < total_len; offset += chunk_limit) {
        const int seq_len = std::min(chunk_limit, total_len - offset);
        const int seq_padded = ((seq_len + 511) / 512) * 512;
        const int past_len = current_context_length;
        const bool is_last_chunk = (offset + seq_len == total_len);

        const uint32_t needed_max_l = static_cast<uint32_t>(past_len + seq_padded + 128);
        if (needed_max_l > MAX_L) {
            const uint32_t aligned = ((needed_max_l + 511u) / 512u) * 512u;
            update_max_length(aligned);
            sync_host_states_to_npu_bos();
        }

        // 1. Embeddings -> 4-stream hyper_states [seq_len, hc_hidden]
        std::vector<float> hyper_states(static_cast<size_t>(seq_len) * hc_hidden);
        std::vector<float> tok_emb(D);
        std::vector<int64_t> ids_i64(seq_len);
        for (int t = 0; t < seq_len; ++t) {
            const int tid = ids[static_cast<size_t>(offset + t)];
            ids_i64[t] = static_cast<int64_t>(tid);
            token_embedding.lookup_f32(tid, tok_emb.data());
            float* ht = hyper_states.data() + static_cast<size_t>(t) * hc_hidden;
            for (int c = 0; c < hc_count; ++c) {
                std::memcpy(ht + static_cast<size_t>(c) * D, tok_emb.data(), static_cast<size_t>(D) * sizeof(float));
            }
        }

        // Batch prefetch PLE mmap n-gram rows BEFORE layer 0 executes so NVMe I/O overlaps layer 0 on NPU!
        std::vector<std::vector<int64_t>> cached_ple_ngram_ids;
        prefetch_ple_for_tokens(ids_i64, cached_ple_ngram_ids);

        std::vector<float> mixed(static_cast<size_t>(seq_len) * D);
        std::vector<float> inject_w(static_cast<size_t>(seq_len) * hc_count);

        // 2. All 40 decoder layers on XDNA2 NPU
        for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; ++layer_idx) {
            const auto& L = layers[layer_idx];

            // 2a. Optional Layer 1 PLE (host, using prefetched mmap n-gram table)
            if (L.ple.enabled && ngram_table.valid()) {
                std::vector<float> ple_embeds(static_cast<size_t>(seq_len) * desc.ple_embed_dim);
                ngram_table.lookup_batch(
                    cached_ple_ngram_ids[layer_idx].data(), seq_len, L.ple.hasher.ngram_heads, ple_embeds.data()
                );
                std::vector<float> ple_delta(static_cast<size_t>(seq_len) * hc_hidden);
                run_ple_layer(ple_delta.data(), hyper_states.data(), ple_embeds.data(), L.ple, ple_states[layer_idx].conv_state.data(), seq_len);
                for (size_t i = 0; i < hyper_states.size(); ++i) {
                    hyper_states[i] += ple_delta[i];
                }
            }

            // 2b. Host Hyper-Connection mix (attn/linear) -> common_bufs.x BO
            run_hc_mix(mixed.data(), inject_w.data(), hyper_states.data(), L.attn_hc, seq_len);
            pctx->stage_input_f32(mixed.data(), seq_len);

            // 2c. NPU Sequence Mixer (Linear DeltaNet or Attention/QSA)
            buffer<bf16> seq_out_bf16;
            if (L.is_attn) {
                const bf16* q_norm_p1 = npu_rope_ssm_weights[layer_idx].data() + desc.RoPE_DIM;
                const bf16* k_norm_p1 = npu_rope_ssm_weights[layer_idx].data() + desc.RoPE_DIM + desc.DH;
                const float* idx_qp = L.idx_q_proj.empty() ? nullptr : L.idx_q_proj.data();
                const float* idx_kp = L.idx_k_proj.empty() ? nullptr : L.idx_k_proj.data();
                const float* idx_qn = L.idx_q_norm.empty() ? nullptr : L.idx_q_norm.data();
                const float* idx_kn = L.idx_k_norm.empty() ? nullptr : L.idx_k_norm.data();
                seq_out_bf16 = pctx->attn_block->forward(
                    seq_len, past_len, mixed.data(),
                    npu_proj_weights[layer_idx], q_norm_p1, k_norm_p1,
                    npu_kv_caches[layer_idx], k_caches[layer_idx], v_caches[layer_idx],
                    qsa_states[layer_idx], idx_qp, idx_kp, idx_qn, idx_kn
                );
            } else {
                seq_out_bf16 = pctx->linear_block->forward(
                    seq_len, npu_proj_weights[layer_idx],
                    npu_rope_ssm_weights[layer_idx], npu_kv_caches[layer_idx],
                    use_sigmoid_gate
                );
            }

            // 2d. Host Hyper-Connection inject (attn/linear) + MLP Hyper-Connection mix
            qwen4_prefill_cpu::gated_residual_inject_bf16(
                hyper_states.data(), seq_out_bf16.data(), inject_w.data(), seq_len, D, hc_count
            );
            run_hc_mix(mixed.data(), inject_w.data(), hyper_states.data(), L.mlp_hc, seq_len);
            pctx->stage_input_f32(mixed.data(), seq_len);

            // 2e. NPU Sparse MoE block (shared expert on mm.xclbin + routed experts on dequant_mm.xclbin)
            buffer<bf16> mlp_out_bf16 = pctx->moe_mlp->forward(
                static_cast<int>(layer_idx), seq_len,
                npu_proj_weights[layer_idx], npu_rms_weights[layer_idx]
            );

            // 2f. Host Hyper-Connection inject (MoE)
            qwen4_prefill_cpu::gated_residual_inject_bf16(
                hyper_states.data(), mlp_out_bf16.data(), inject_w.data(), seq_len, D, hc_count
            );
        }

        current_context_length += seq_len;
        general_token_idx += seq_len;
        npu_state_dirty = true;
        host_state_dirty = false;
        record_trunk_hidden(ids.data() + offset, hyper_states.data(), seq_len);

        // 3. Final Hyper-Connection mixer + NPU lm_head (only on the final chunk's last token)
        if (is_last_chunk) {
            std::vector<float> final_hidden(D);
            run_hc_mix(final_hidden.data(), nullptr, hyper_states.data() + static_cast<size_t>(seq_len - 1) * hc_hidden, final_hc_mixer, 1);
            compute_logits_f32(final_hidden.data(), logits_valid.data());
        }
    }

    return logits_valid;
}

buffer<bf16> qwen4_moe_npu::Impl::run_decode_npu_layer(int token_id) {
    if (!weights_loaded) {
        throw std::runtime_error("qwen4_moe_npu: load_weights() must be called before forward");
    }
    static const bool prof = env_flag_enabled("FLM_QWEN4_PROFILE");
    using clk = std::chrono::steady_clock;
    auto ms_since = [](clk::time_point t0) {
        return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    };
    const auto t_total0 = clk::now();
    struct rusage ru0{};
    if (prof) getrusage(RUSAGE_SELF, &ru0);
    double t_setup = 0, t_ple = 0, t_hc = 0, t_p1 = 0, t_p2 = 0, t_lm = 0;

    const auto t_setup0 = clk::now();
    const int past_len = current_context_length;
    const int L_new = past_len + 1;
    if (static_cast<uint32_t>(L_new + 64) > MAX_L) {
        const uint32_t aligned = ((static_cast<uint32_t>(L_new + 512) + 511u) / 512u) * 512u;
        update_max_length(aligned);
    }
    if (host_state_dirty) {
        sync_host_states_to_npu_bos();
    }

    if (!decode_static_seqs_ready) {
        sequence->gen_decode_linear_phase1(decode_lin_phase1_app.seq());
        sequence->gen_decode_moe_phase2(decode_moe_phase2_app.seq());
        decode_static_seqs_ready = true;
    }
    if (!decode_runs_ready) {
        decode_p1_lin_runs.clear();
        decode_p2_moe_runs.clear();
        decode_p1_lin_runs.resize(desc.num_hidden_layers);
        decode_p2_moe_runs.resize(desc.num_hidden_layers);
        for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
            if (!desc.is_attn_layer(static_cast<int>(i))) {
                decode_p1_lin_runs[i] = decode_lin_phase1_app.create_run(
                    npu_proj_weights[i], decode_xy_bo,
                    npu_rms_weights[i], npu_rope_ssm_weights[i],
                    npu_kv_caches[i]
                );
            }
            decode_p2_moe_runs[i] = decode_moe_phase2_app.create_run(
                npu_proj_weights[i], decode_xy_bo,
                npu_rms_weights[i], npu_rope_ssm_weights[i],
                npu_kv_caches[i]
            );
        }
        decode_runs_ready = true;
    }
    const bool defer_attn_setup =
        (desc.num_hidden_layers >= 4 &&
         !desc.is_attn_layer(0) && !desc.is_attn_layer(1) && !desc.is_attn_layer(2) &&
         desc.is_attn_layer(3));
    const bool overlap_ple_l1 =
        (desc.num_hidden_layers >= 2 &&
         !desc.is_attn_layer(0) &&
         layers[1].ple.enabled && ngram_table.valid());

    if (!defer_attn_setup) {
        if (decode_attn_seq_len != L_new) {
            sequence->gen_set_context(decode_set_ctx_app.seq(), static_cast<uint32_t>(L_new));
            sequence->gen_decode_attn_phase1(decode_attn_phase1_app.seq(), static_cast<uint32_t>(L_new));
            decode_attn_seq_len = L_new;
        }
        update_decode_rope_weights(general_token_idx);
        decode_set_ctx_app();
    }
    if (prof) t_setup = ms_since(t_setup0);

    const int D = static_cast<int>(desc.D);
    const int hc_count = static_cast<int>(desc.hc_count);
    const int hc_hidden = static_cast<int>(desc.hc_hidden_size);

    if (dec_hyper_states.size() < static_cast<size_t>(hc_hidden)) dec_hyper_states.resize(hc_hidden);
    if (dec_tok_emb.size() < static_cast<size_t>(D)) dec_tok_emb.resize(D);
    if (dec_mixed.size() < static_cast<size_t>(D)) dec_mixed.resize(D);
    if (dec_inject_w.size() < static_cast<size_t>(hc_count)) dec_inject_w.resize(hc_count);
    if (dec_final_hidden.size() < static_cast<size_t>(D)) dec_final_hidden.resize(D);
    if (dec_ple_embeds.size() < desc.ple_embed_dim) dec_ple_embeds.resize(desc.ple_embed_dim);
    if (dec_ple_delta.size() < static_cast<size_t>(hc_hidden)) dec_ple_delta.resize(hc_hidden);

    token_embedding.lookup_f32(token_id, dec_tok_emb.data());
    for (int c = 0; c < hc_count; ++c) {
        std::memcpy(dec_hyper_states.data() + static_cast<size_t>(c) * D, dec_tok_emb.data(), static_cast<size_t>(D) * sizeof(float));
    }

    std::vector<int64_t> ids_i64 = {static_cast<int64_t>(token_id)};
    std::vector<std::vector<int64_t>> cached_ple_ngram_ids;
    prefetch_ple_for_tokens(ids_i64, cached_ple_ngram_ids);

    bool ple_l1_prepped = false;

    for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; ++layer_idx) {
        const auto& L = layers[layer_idx];

        // 1. Optional PLE layer (layer 1): if Stage 1 already ran behind Layer 0 NPU, only run Stage 2!
        if (L.ple.enabled && ngram_table.valid()) {
            const auto tp0 = clk::now();
            if (layer_idx == 1 && ple_l1_prepped) {
                finish_ple_layer(dec_ple_delta.data(), dec_hyper_states.data(), L.ple, ple_states[layer_idx].conv_state.data(), 1);
            } else {
                ngram_table.lookup_batch(cached_ple_ngram_ids[layer_idx].data(), 1, L.ple.hasher.ngram_heads, dec_ple_embeds.data());
                run_ple_layer(dec_ple_delta.data(), dec_hyper_states.data(), dec_ple_embeds.data(), L.ple, ple_states[layer_idx].conv_state.data(), 1);
            }
            for (int i = 0; i < hc_hidden; ++i) dec_hyper_states[i] += dec_ple_delta[i];
            if (prof) t_ple += ms_since(tp0);
        }

        // 2. Host Hyper-Connection mix (attn/linear) -> decode_xy_bo
        const auto th0 = clk::now();
        run_hc_mix(dec_mixed.data(), dec_inject_w.data(), dec_hyper_states.data(), L.attn_hc, 1);
        qwen4_prefill_cpu::f32_to_bf16(decode_xy_bo.data(), dec_mixed.data(), static_cast<size_t>(D));
        decode_xy_bo.sync_to_device();
        if (prof) t_hc += ms_since(th0);

        // If attention setup was deferred behind layers 0..2, commit the 4 RTP context writes right before Layer 3
        if (defer_attn_setup && layer_idx == 3) {
            const auto ts0 = clk::now();
            decode_set_ctx_app();
            if (prof) t_setup += ms_since(ts0);
        }

        // 3. NPU layer.xclbin Phase 1 (Linear DeltaNet or Full Attention, Option B host-passthrough)
        const auto t10 = clk::now();
        if (!L.is_attn) {
            decode_p1_lin_runs[layer_idx].start();
            // Lossless CPU/NPU pipelining while linear Phase 1 runs on NPU:
            //   - Layer 0: Layer 1 PLE n-gram lookup + key/value projection (zero dependency on Layer 0!)
            //   - Layer 1: Attention DMA/RTP sequence build for Layer 3+ (pure CPU, zero DRAM!)
            //   - Layer 2: RoPE cos/sin table update for attention layers (tiny, zero dependency on Layer 2!)
            if (layer_idx == 0 && overlap_ple_l1) {
                ngram_table.lookup_batch(cached_ple_ngram_ids[1].data(), 1, layers[1].ple.hasher.ngram_heads, dec_ple_embeds.data());
                prepare_ple_kv(dec_ple_embeds.data(), layers[1].ple, 1);
                ple_l1_prepped = true;
            } else if (layer_idx == 1 && defer_attn_setup) {
                if (decode_attn_seq_len != L_new) {
                    sequence->gen_set_context(decode_set_ctx_app.seq(), static_cast<uint32_t>(L_new));
                    sequence->gen_decode_attn_phase1(decode_attn_phase1_app.seq(), static_cast<uint32_t>(L_new));
                    decode_attn_seq_len = L_new;
                }
            } else if (layer_idx == 2 && defer_attn_setup) {
                update_decode_rope_weights(general_token_idx);
            }
            flm::npu::wait_for_completion(decode_p1_lin_runs[layer_idx], "qwen4_decode_lin_p1");
        } else {
            auto p1_run = decode_attn_phase1_app.create_run(
                npu_proj_weights[layer_idx], decode_xy_bo,
                npu_rms_weights[layer_idx], npu_rope_ssm_weights[layer_idx],
                npu_kv_caches[layer_idx]
            );
            p1_run.start();
            // Overlap QSA indexer state update with NPU Phase 1 Attention!
            if (!L.idx_q_proj.empty() && !L.idx_k_proj.empty() && !L.idx_q_norm.empty() && !L.idx_k_norm.empty()) {
                std::vector<std::vector<int>> dummy_sel;
                qwen4_cpu::qsa_indexer_forward(
                    dummy_sel, qsa_states[layer_idx], dec_mixed.data(),
                    L.idx_q_proj.data(), L.idx_k_proj.data(),
                    L.idx_q_norm.data(), L.idx_k_norm.data(),
                    desc.inv_freq.data(), 1, past_len, D,
                    static_cast<int>(desc.indexer_n_heads), static_cast<int>(desc.indexer_head_dim),
                    static_cast<int>(desc.RoPE_DIM), static_cast<int>(desc.indexer_budget),
                    static_cast<int>(desc.indexer_compress_ratio), desc.rms_norm_eps
                );
            }
            flm::npu::wait_for_completion(p1_run, "qwen4_decode_attn_p1");
        }
        decode_xy_bo.sync_from_device();
        if (prof) t_p1 += ms_since(t10);

        // 4. Host HC inject (attn/linear) + Host MLP HC mix -> decode_xy_bo
        const auto th1 = clk::now();
        qwen4_prefill_cpu::gated_residual_inject_bf16(dec_hyper_states.data(), decode_xy_bo.data(), dec_inject_w.data(), 1, D, hc_count);
        run_hc_mix(dec_mixed.data(), dec_inject_w.data(), dec_hyper_states.data(), L.mlp_hc, 1);
        qwen4_prefill_cpu::f32_to_bf16(decode_xy_bo.data(), dec_mixed.data(), static_cast<size_t>(D));
        decode_xy_bo.sync_to_device();
        if (prof) t_hc += ms_since(th1);

        // 5. NPU layer.xclbin Phase 2 (Shared expert + top-8 routed experts)
        const auto t20 = clk::now();
        decode_p2_moe_runs[layer_idx].start();
        flm::npu::wait_for_completion(decode_p2_moe_runs[layer_idx], "qwen4_decode_moe_p2");
        decode_xy_bo.sync_from_device();
        if (prof) t_p2 += ms_since(t20);

        // 6. Host HC inject (MoE)
        const auto th2 = clk::now();
        qwen4_prefill_cpu::gated_residual_inject_bf16(dec_hyper_states.data(), decode_xy_bo.data(), dec_inject_w.data(), 1, D, hc_count);
        if (prof) t_hc += ms_since(th2);
    }

    current_context_length += 1;
    general_token_idx += 1;
    npu_state_dirty = true;
    host_state_dirty = false;
    record_trunk_hidden(&token_id, dec_hyper_states.data(), 1);

    const auto tlm0 = clk::now();
    run_hc_mix(dec_final_hidden.data(), nullptr, dec_hyper_states.data(), final_hc_mixer, 1);
    compute_logits_f32(dec_final_hidden.data(), logits_valid.data());
    if (prof) {
        t_lm = ms_since(tlm0);
        const double t_tot = ms_since(t_total0);
        struct rusage ru1{};
        getrusage(RUSAGE_SELF, &ru1);
        const long majflt = ru1.ru_majflt - ru0.ru_majflt;
        static int prof_tok = 0;
        if (prof_tok < 8 || (prof_tok % 10 == 0)) {
            std::cerr << "[QWEN4_PROF tok=" << prof_tok
                      << "] total=" << t_tot << "ms (" << (1000.0 / std::max(t_tot, 1e-3)) << " tok/s)"
                      << " setup=" << t_setup << "ms ple=" << t_ple << "ms hc=" << t_hc
                      << "ms npu_p1=" << t_p1 << "ms npu_p2=" << t_p2 << "ms lm=" << t_lm
                      << "ms majflt=" << majflt << std::endl;
        }
        ++prof_tok;
    }
    return logits_valid;
}

buffer<bf16> qwen4_moe_npu::Impl::run_decode_host_reordered(int token_id) {
    if (!weights_loaded) {
        throw std::runtime_error("qwen4_moe_npu: load_weights() must be called before forward");
    }
    if (npu_state_dirty) {
        sync_npu_bos_to_host_states();
    }
    const int past_len = current_context_length;
    if (past_len + 1 > static_cast<int>(MAX_L)) {
        update_max_length(static_cast<uint32_t>(((past_len + 512) / 512) * 512));
    }

    const int D = static_cast<int>(desc.D);
    const int hc_count = static_cast<int>(desc.hc_count);
    const int hc_hidden = static_cast<int>(desc.hc_hidden_size);
    const bool use_sigmoid_gate = (desc.output_gate_type == "sigmoid");

    std::vector<float> hyper_states(hc_hidden);
    std::vector<float> tok_emb(D);
    token_embedding.lookup_f32(token_id, tok_emb.data());
    for (int c = 0; c < hc_count; ++c) {
        std::memcpy(hyper_states.data() + static_cast<size_t>(c) * D, tok_emb.data(), static_cast<size_t>(D) * sizeof(float));
    }

    std::vector<int64_t> ids_i64 = {static_cast<int64_t>(token_id)};
    std::vector<std::vector<int64_t>> cached_ple_ngram_ids;
    prefetch_ple_for_tokens(ids_i64, cached_ple_ngram_ids);

    std::vector<float> mixed(D);
    std::vector<float> inject_w(hc_count);
    std::vector<float> block_out(D);

    for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; ++layer_idx) {
        const auto& L = layers[layer_idx];
        const uint8_t* proj_base = npu_proj_weights[layer_idx].data();

        // 1. Optional PLE
        if (L.ple.enabled && ngram_table.valid()) {
            std::vector<float> ple_embeds(desc.ple_embed_dim);
            ngram_table.lookup_batch(cached_ple_ngram_ids[layer_idx].data(), 1, L.ple.hasher.ngram_heads, ple_embeds.data());
            std::vector<float> ple_delta(hc_hidden);
            run_ple_layer(ple_delta.data(), hyper_states.data(), ple_embeds.data(), L.ple, ple_states[layer_idx].conv_state.data(), 1);
            for (int i = 0; i < hc_hidden; ++i) hyper_states[i] += ple_delta[i];
        }

        // 2. Attention / Linear HC mix
        run_hc_mix(mixed.data(), inject_w.data(), hyper_states.data(), L.attn_hc, 1);

        // 3. Sequence mixer reading directly from NPU-packed Q4_K BOs (AVX-512)
        if (L.is_attn) {
            const int DQ = static_cast<int>(desc.DQ);
            const int DK = static_cast<int>(desc.DK);
            const int DV = static_cast<int>(desc.DV);
            const int DH = static_cast<int>(desc.DH);
            const int H = static_cast<int>(desc.num_heads);
            const int KVH = static_cast<int>(desc.num_kv_heads);
            const int RoPE_DIM = static_cast<int>(desc.RoPE_DIM);

            std::vector<float> q(DQ), gate(DQ), k(DK), v(DV);
            linear_q4k_reordered_f32(q.data(), mixed.data(), proj_base + desc.get_attn_q_offset(), DQ, D, 2);
            linear_q4k_reordered_f32(gate.data(), mixed.data(), proj_base + desc.get_attn_g_offset(), DQ, D, 2);
            linear_q4k_reordered_f32(k.data(), mixed.data(), proj_base + desc.get_attn_k_offset(), DK, D, 2);
            linear_q4k_reordered_f32(v.data(), mixed.data(), proj_base + desc.get_attn_v_offset(), DV, D, 2);

            std::vector<float> q_normed(DQ), k_normed(DK);
            qwen4_cpu::qwen4_rms_norm_1plus(q_normed.data(), q.data(), L.attn_q_norm.data(), 1, DQ, DH, desc.rms_norm_eps, true);
            qwen4_cpu::qwen4_rms_norm_1plus(k_normed.data(), k.data(), L.attn_k_norm.data(), 1, DK, DH, desc.rms_norm_eps, true);

            std::vector<float> cos_h(RoPE_DIM / 2), sin_h(RoPE_DIM / 2);
            qwen4_cpu::compute_rope_cos_sin(cos_h.data(), sin_h.data(), past_len, desc.inv_freq.data(), RoPE_DIM);
            qwen4_cpu::apply_partial_rope_f32(q_normed.data(), H, DH, RoPE_DIM, cos_h.data(), sin_h.data());
            qwen4_cpu::apply_partial_rope_f32(k_normed.data(), KVH, DH, RoPE_DIM, cos_h.data(), sin_h.data());

            bf16* kc_row = k_caches[layer_idx].data() + static_cast<size_t>(past_len) * DK;
            bf16* vc_row = v_caches[layer_idx].data() + static_cast<size_t>(past_len) * DV;
            qwen4_prefill_cpu::f32_to_bf16(kc_row, k_normed.data(), DK);
            qwen4_prefill_cpu::f32_to_bf16(vc_row, v.data(), DV);

            std::vector<std::vector<int>> sel;
            if (!L.idx_q_proj.empty() && !L.idx_k_proj.empty() && !L.idx_q_norm.empty() && !L.idx_k_norm.empty()) {
                qwen4_cpu::qsa_indexer_forward(
                    sel, qsa_states[layer_idx], mixed.data(),
                    L.idx_q_proj.data(), L.idx_k_proj.data(),
                    L.idx_q_norm.data(), L.idx_k_norm.data(),
                    desc.inv_freq.data(), 1, past_len, D,
                    static_cast<int>(desc.indexer_n_heads), static_cast<int>(desc.indexer_head_dim),
                    RoPE_DIM, static_cast<int>(desc.indexer_budget),
                    static_cast<int>(desc.indexer_compress_ratio), desc.rms_norm_eps
                );
            } else {
                sel.resize(1);
                sel[0].resize(past_len + 1);
                std::iota(sel[0].begin(), sel[0].end(), 0);
            }

            std::vector<bf16> q_b(DQ), g_sig_b(DQ), attn_b(DQ);
            qwen4_prefill_cpu::f32_to_bf16(q_b.data(), q_normed.data(), DQ);
            for (int i = 0; i < DQ; ++i) g_sig_b[i] = static_cast<bf16>(qwen4_cpu::sigmoid_f32(gate[i]));
            qwen4_prefill_cpu::qsa_sparse_attention_bf16(
                attn_b.data(), q_b.data(), g_sig_b.data(),
                k_caches[layer_idx].data(), v_caches[layer_idx].data(),
                sel, 1, H, KVH, DH, static_cast<int>(MAX_L)
            );
            std::vector<float> attn_f(DQ);
            qwen4_prefill_cpu::bf16_to_f32(attn_f.data(), attn_b.data(), DQ);
            linear_q4k_reordered_f32(block_out.data(), attn_f.data(), proj_base + desc.get_attn_o_offset(), D, DQ, 2);
        } else {
            const int conv_dim = static_cast<int>(desc.Linear_DQKV);
            const int value_dim = static_cast<int>(desc.Linear_DV);
            const int key_dim = static_cast<int>(desc.Linear_DQ);
            const int HK = static_cast<int>(desc.linear_num_qk_heads);
            const int HV = static_cast<int>(desc.linear_num_v_heads);
            const int d_k = static_cast<int>(desc.linear_qk_head_dim);
            const int d_v = static_cast<int>(desc.linear_v_head_dim);
            const int K_conv = static_cast<int>(desc.conv_kernel_size);
            const int conv_state_len = K_conv - 1;
            const int group_ratio = HV / HK;

            std::vector<float> mixed_qkv(conv_dim), z(value_dim), a_raw(HV), b_raw(HV);
            linear_q4k_reordered_f32(mixed_qkv.data(), mixed.data(), proj_base + desc.get_linear_qkv_offset(), conv_dim, D, 2);
            linear_q4k_reordered_f32(z.data(), mixed.data(), proj_base + desc.get_linear_g_offset(), value_dim, D, 2);
            qwen4_cpu::linear_f32(a_raw.data(), mixed.data(), L.lin_alpha_proj.data(), 1, D, HV);
            qwen4_cpu::linear_f32(b_raw.data(), mixed.data(), L.lin_beta_proj.data(), 1, D, HV);

            auto& st = delta_states[layer_idx];
            std::vector<float> full_qkv(static_cast<size_t>(K_conv) * conv_dim);
            std::memcpy(full_qkv.data(), st.conv_state.data(), static_cast<size_t>(conv_state_len) * conv_dim * sizeof(float));
            std::memcpy(full_qkv.data() + static_cast<size_t>(conv_state_len) * conv_dim, mixed_qkv.data(), static_cast<size_t>(conv_dim) * sizeof(float));
            std::memcpy(st.conv_state.data(), full_qkv.data() + static_cast<size_t>(conv_dim), static_cast<size_t>(conv_state_len) * conv_dim * sizeof(float));

            std::vector<float> conv_out(conv_dim);
            #pragma omp parallel for schedule(static)
            for (int ch = 0; ch < conv_dim; ++ch) {
                const float* wch = L.lin_conv1d.data() + static_cast<size_t>(ch) * K_conv;
                float acc = 0.0f;
                for (int k = 0; k < K_conv; ++k) acc += wch[k] * full_qkv[static_cast<size_t>(k) * conv_dim + ch];
                conv_out[ch] = qwen4_cpu::silu_f32(acc);
            }

            const float q_scale = 1.0f / std::sqrt(static_cast<float>(d_k));
            std::vector<float> q_normed(key_dim), k_normed(key_dim);
            for (int hk = 0; hk < HK; ++hk) {
                const float* qh = conv_out.data() + hk * d_k;
                const float* kh = conv_out.data() + key_dim + hk * d_k;
                float q_sq = 0.0f, k_sq = 0.0f;
                for (int d = 0; d < d_k; ++d) { q_sq += qh[d] * qh[d]; k_sq += kh[d] * kh[d]; }
                const float q_inv = q_scale / std::sqrt(q_sq + 1e-6f);
                const float k_inv = 1.0f / std::sqrt(k_sq + 1e-6f);
                for (int d = 0; d < d_k; ++d) {
                    q_normed[hk * d_k + d] = qh[d] * q_inv;
                    k_normed[hk * d_k + d] = kh[d] * k_inv;
                }
            }

            std::vector<float> core_out(value_dim);
            const float* v_t = conv_out.data() + 2 * key_dim;
            #pragma omp parallel for schedule(static)
            for (int hv = 0; hv < HV; ++hv) {
                const int hk = hv / group_ratio;
                const float* qh = q_normed.data() + hk * d_k;
                const float* kh = k_normed.data() + hk * d_k;
                const float* vh = v_t + hv * d_v;
                float* oh = core_out.data() + hv * d_v;
                float* S_hv = st.S.data() + static_cast<size_t>(hv) * d_k * d_v;

                const float neg_exp_a = L.lin_a_is_neg_exp ? L.lin_ssm_a[hv] : -std::exp(L.lin_ssm_a[hv]);
                const float beta_hv = qwen4_cpu::sigmoid_f32(b_raw[hv]);
                const float decay_hv = std::exp(neg_exp_a * qwen4_cpu::softplus_f32(a_raw[hv] + L.lin_ssm_dt[hv]));

                std::vector<float> kv_mem(d_v, 0.0f);
                for (int dk = 0; dk < d_k; ++dk) {
                    float* S_row = S_hv + static_cast<size_t>(dk) * d_v;
                    const float kval = kh[dk];
                    for (int dv = 0; dv < d_v; ++dv) {
                        const float sd = S_row[dv] * decay_hv;
                        S_row[dv] = sd;
                        kv_mem[dv] += sd * kval;
                    }
                }
                std::vector<float> delta(d_v);
                for (int dv = 0; dv < d_v; ++dv) {
                    delta[dv] = (vh[dv] - kv_mem[dv]) * beta_hv;
                    oh[dv] = 0.0f;
                }
                for (int dk = 0; dk < d_k; ++dk) {
                    float* S_row = S_hv + static_cast<size_t>(dk) * d_v;
                    const float kval = kh[dk];
                    const float qval = qh[dk];
                    for (int dv = 0; dv < d_v; ++dv) {
                        const float sn = S_row[dv] + kval * delta[dv];
                        S_row[dv] = sn;
                        oh[dv] += sn * qval;
                    }
                }
            }

            std::vector<float> normed_out(value_dim);
            qwen4_cpu::qwen4_rms_norm_gated(normed_out.data(), core_out.data(), z.data(), L.lin_ssm_norm.data(), HV, d_v, desc.rms_norm_eps, use_sigmoid_gate);
            const uint8_t* ssm_base = reinterpret_cast<const uint8_t*>(npu_rope_ssm_weights[layer_idx].data());
            linear_q4k_reordered_f32(block_out.data(), normed_out.data(), ssm_base + desc.get_linear_o_offset(), D, value_dim, 2);
        }

        // 4. HC inject + MLP HC mix
        qwen4_avx512::qwen4_gated_residual_inject_avx512(hyper_states.data(), block_out.data(), inject_w.data(), 1, D, hc_count);
        run_hc_mix(mixed.data(), inject_w.data(), hyper_states.data(), L.mlp_hc, 1);

        // 5. MoE reading directly from NPU-packed Q4_K BOs (AVX-512)
        {
            const int inter = static_cast<int>(desc.intermediate_size);
            const int sh_inter = static_cast<int>(desc.shared_intermediate_size);
            std::vector<float> router_logits(desc.num_experts);
            qwen4_cpu::linear_f32(router_logits.data(), mixed.data(), L.moe_router.data(), 1, D, desc.num_experts);

            float max_v = router_logits[0];
            for (int e = 1; e < desc.num_experts; ++e) max_v = std::max(max_v, router_logits[e]);
            float denom = 0.0f;
            std::vector<float> probs(desc.num_experts);
            for (int e = 0; e < desc.num_experts; ++e) { probs[e] = std::exp(router_logits[e] - max_v); denom += probs[e]; }
            for (int e = 0; e < desc.num_experts; ++e) probs[e] /= denom;

            std::vector<int> idx(desc.num_experts);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + desc.num_activate_experts, idx.end(),
                              [&](int a, int b) { return (probs[a] != probs[b]) ? (probs[a] > probs[b]) : (a < b); });

            float sum_w = 0.0f;
            std::vector<float> topk_w(desc.num_activate_experts);
            for (int k = 0; k < desc.num_activate_experts; ++k) {
                topk_w[k] = probs[idx[k]];
                sum_w += topk_w[k];
            }
            if (desc.norm_topk_prob && sum_w > 0.0f) {
                for (int k = 0; k < desc.num_activate_experts; ++k) topk_w[k] /= sum_w;
            }

            // Shared expert
            std::vector<float> sh_up(sh_inter), sh_gate(sh_inter);
            linear_q4k_reordered_f32(sh_up.data(), mixed.data(), proj_base + desc.get_shexp_upgate_offset(), sh_inter, D, 2);
            linear_q4k_reordered_f32(sh_gate.data(), mixed.data(), proj_base + desc.get_shexp_gate_offset(), sh_inter, D, 2);
            for (int i = 0; i < sh_inter; ++i) sh_up[i] *= qwen4_cpu::silu_f32(sh_gate[i]);
            linear_q4k_reordered_f32(block_out.data(), sh_up.data(), proj_base + desc.get_shexp_down_offset(), D, sh_inter, 2);

            float sh_dot = 0.0f;
            for (int d = 0; d < D; ++d) sh_dot += mixed[d] * L.moe_shared_gate_inp[d];
            const float sh_scale = qwen4_cpu::sigmoid_f32(sh_dot);
            for (int d = 0; d < D; ++d) block_out[d] *= sh_scale;

            // Active top-k routed experts
            std::vector<float> e_up(inter), e_gate(inter), e_down(D);
            for (int k = 0; k < desc.num_activate_experts; ++k) {
                const int eid = idx[k];
                const float rw = topk_w[k];
                linear_q4k_interleaved_up_gate_f32(e_up.data(), e_gate.data(), mixed.data(), proj_base + desc.get_upgate_exp_offset(eid), inter, D, 128);
                for (int i = 0; i < inter; ++i) e_up[i] *= qwen4_cpu::silu_f32(e_gate[i]);
                linear_q4k_reordered_f32(e_down.data(), e_up.data(), proj_base + desc.get_down_exp_offset(eid), D, inter, 4);
                for (int d = 0; d < D; ++d) block_out[d] += rw * e_down[d];
            }
        }

        // 6. HC inject (MoE)
        qwen4_avx512::qwen4_gated_residual_inject_avx512(hyper_states.data(), block_out.data(), inject_w.data(), 1, D, hc_count);
    }

    current_context_length += 1;
    general_token_idx += 1;
    host_state_dirty = true;
    npu_state_dirty = false;

    std::vector<float> final_hidden(D);
    run_hc_mix(final_hidden.data(), nullptr, hyper_states.data(), final_hc_mixer, 1);
    compute_logits_f32(final_hidden.data(), logits_valid.data());
    return logits_valid;
}

buffer<bf16> qwen4_moe_npu::Impl::forward(int ids) {
    if ((use_moe_q3 || imatrix.active) && npu_layer_bos_ready && has_npu_mm8) {
        std::vector<int> single = {ids};
        return run_chunk8_mm8_sequence(single);
    }
    if (npu_layer_bos_ready) {
        if (has_npu_decode_layer &&
            (npu_decode_force_full_attn || (current_context_length + 1 <= static_cast<int>(desc.indexer_budget)))) {
            return run_decode_npu_layer(ids);
        }
        return run_decode_host_reordered(ids);
    }
    std::vector<int> single = {ids};
    return run_sequence_cpu(single);
}

buffer<bf16> qwen4_moe_npu::Impl::prefill(std::vector<int>& ids, void* /*payload*/) {
    if ((use_moe_q3 || imatrix.active) && npu_layer_bos_ready && has_npu_mm8 && !ids.empty()) {
        return run_chunk8_mm8_sequence(ids);
    }
    if (use_npu_prefill && npu_layer_bos_ready && !ids.empty()) {
        return run_prefill_npu(ids);
    }
    if (npu_layer_bos_ready && !ids.empty()) {
        buffer<bf16> out = logits_valid;
        for (int tid : ids) {
            out = forward(tid);
        }
        return out;
    }
    return run_sequence_cpu(ids);
}

void qwen4_moe_npu::Impl::set_context_length(int L) {
    if (L == 0) {
        clear_context();
        return;
    }
    header_print("warning", "qwen4_moe_npu: set_context_length(" + std::to_string(L) +
                            ") cannot rewind recurrent DeltaNet/PLE state; use checkpoint()/restore() instead.");
}

void qwen4_moe_npu::Impl::clear_context() {
    current_context_length = 0;
    general_token_idx = 0;
    decode_attn_seq_len = -1;
    decode_runs_ready = false;
    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        if (desc.is_attn_layer(static_cast<int>(i))) {
            qsa_states[i].reset();
            if (k_caches[i].size() > 0) k_caches[i].memset(static_cast<bf16>(0.0f));
            if (v_caches[i].size() > 0) v_caches[i].memset(static_cast<bf16>(0.0f));
        } else {
            delta_states[i].reset();
        }
        if (desc.is_ple_layer(static_cast<int>(i))) {
            ple_states[i].reset(desc.eos_token_id);
        }
        if (npu_layer_bos_ready && i < npu_kv_caches.size() && npu_kv_caches[i].size() > 0) {
            npu_kv_caches[i].memset(static_cast<bf16>(0.0f));
            npu_kv_caches[i].sync_to_device();
        }
    }
    npu_state_dirty = false;
    host_state_dirty = false;
    reset_mtp_state();
}

void qwen4_moe_npu::Impl::update_max_length(uint32_t new_max_l) {
    if (new_max_l <= MAX_L) return;
    if (npu_layer_bos_ready) {
        if (npu_state_dirty) {
            sync_npu_bos_to_host_states();
        }
        new_max_l = ((new_max_l + 511u) / 512u) * 512u;
    }
    const size_t old_rows = MAX_L;
    MAX_L = new_max_l;
    if (sequence) {
        sequence->set_max_length(MAX_L);
    }
    decode_attn_seq_len = -1;
    decode_runs_ready = false;

    npu_app_manager* bo_mgr = decode_layer_app_manager
                                  ? decode_layer_app_manager
                                  : (pctx ? pctx->gemm_app_manager : lm_head_app_manager);
    const size_t kv_cache_elems = desc.get_kv_cache_size(MAX_L);

    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        if (!desc.is_attn_layer(static_cast<int>(i))) continue;
        buffer<bf16> new_k(static_cast<size_t>(MAX_L) * desc.DK);
        buffer<bf16> new_v(static_cast<size_t>(MAX_L) * desc.DV);
        new_k.memset(static_cast<bf16>(0.0f));
        new_v.memset(static_cast<bf16>(0.0f));
        if (k_caches[i].size() >= old_rows * desc.DK) {
            std::memcpy(new_k.data(), k_caches[i].data(), old_rows * desc.DK * sizeof(bf16));
        }
        if (v_caches[i].size() >= old_rows * desc.DV) {
            std::memcpy(new_v.data(), v_caches[i].data(), old_rows * desc.DV * sizeof(bf16));
        }
        k_caches[i] = std::move(new_k);
        v_caches[i] = std::move(new_v);

        if (npu_layer_bos_ready && bo_mgr != nullptr && i < npu_kv_caches.size()) {
            npu_kv_caches[i] = bo_mgr->create_bo_buffer<bf16>(kv_cache_elems);
            npu_kv_caches[i].memset(static_cast<bf16>(0.0f));
            const size_t half = npu_kv_caches[i].size() / 2;
            const size_t rows = static_cast<size_t>(std::max(0, current_context_length));
            if (rows > 0) {
                std::memcpy(npu_kv_caches[i].data(), k_caches[i].data(), rows * desc.DK * sizeof(bf16));
                std::memcpy(npu_kv_caches[i].data() + half, v_caches[i].data(), rows * desc.DV * sizeof(bf16));
            }
            npu_kv_caches[i].sync_to_device();
        }
    }
}

buffer<bf16> qwen4_moe_npu::Impl::get_k_cache(int layer_idx, int idx) {
    if (npu_state_dirty) sync_npu_bos_to_host_states();
    buffer<bf16> out(desc.DK);
    out.memset(static_cast<bf16>(0.0f));
    if (layer_idx < 0 || static_cast<uint32_t>(layer_idx) >= desc.num_hidden_layers ||
        !desc.is_attn_layer(layer_idx) || idx < 0 || static_cast<uint32_t>(idx) >= MAX_L) {
        return out;
    }
    std::memcpy(out.data(), k_caches[layer_idx].data() + static_cast<size_t>(idx) * desc.DK, desc.DK * sizeof(bf16));
    return out;
}

buffer<bf16> qwen4_moe_npu::Impl::get_v_cache(int layer_idx, int idx) {
    if (npu_state_dirty) sync_npu_bos_to_host_states();
    buffer<bf16> out(desc.DV);
    out.memset(static_cast<bf16>(0.0f));
    if (layer_idx < 0 || static_cast<uint32_t>(layer_idx) >= desc.num_hidden_layers ||
        !desc.is_attn_layer(layer_idx) || idx < 0 || static_cast<uint32_t>(idx) >= MAX_L) {
        return out;
    }
    std::memcpy(out.data(), v_caches[layer_idx].data() + static_cast<size_t>(idx) * desc.DV, desc.DV * sizeof(bf16));
    return out;
}

int qwen4_moe_npu::Impl::get_current_context_length() {
    return current_context_length;
}

size_t qwen4_moe_npu::Impl::state_row_bytes() const {
    size_t attn_layers = 0;
    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        if (desc.is_attn_layer(static_cast<int>(i))) ++attn_layers;
    }
    return attn_layers * (static_cast<size_t>(desc.DK) + desc.DV) * sizeof(bf16);
}

size_t qwen4_moe_npu::Impl::state_fixed_bytes() const {
    size_t total = 0;
    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        if (!desc.is_attn_layer(static_cast<int>(i))) {
            total += (delta_states[i].conv_state.size() + delta_states[i].S.size()) * sizeof(float);
        } else {
            total += (qsa_states[i].tail_k.size() + qsa_states[i].tail_cos.size() + qsa_states[i].tail_sin.size()) * sizeof(float);
        }
        if (desc.is_ple_layer(static_cast<int>(i))) {
            total += ple_states[i].conv_state.size() * sizeof(float) + ple_states[i].token_ctx.size() * sizeof(int64_t);
        }
    }
    return total;
}

std::unique_ptr<hybrid_engine_state> qwen4_moe_npu::Impl::new_state() {
    return std::make_unique<qwen4_engine_state>(state_fixed_bytes(), state_row_bytes());
}

bool qwen4_moe_npu::Impl::state_fits(const qwen4_engine_state* st) const {
    if (st == nullptr || !st->filled || st->state.size() != desc.num_hidden_layers) {
        return false;
    }
    const size_t rows = (st->context_length >= st->kv_from)
                            ? static_cast<size_t>(st->context_length - st->kv_from)
                            : 0;
    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        if (desc.is_attn_layer(static_cast<int>(i))) {
            if (rows > 0 && (st->kv_k[i].size() != rows * desc.DK || st->kv_v[i].size() != rows * desc.DV)) {
                return false;
            }
        } else {
            const size_t expected_bf16 = ((delta_states[i].conv_state.size() + delta_states[i].S.size()) * sizeof(float) + 1) / 2;
            if (st->state[i].size() != expected_bf16) {
                return false;
            }
        }
    }
    return true;
}

int qwen4_moe_npu::Impl::read_state(hybrid_engine_state& base, int kv_from) {
    auto* st = dynamic_cast<qwen4_engine_state*>(&base);
    if (st == nullptr) return -1;
    if (npu_state_dirty) sync_npu_bos_to_host_states();

    const int length = current_context_length;
    kv_from = std::clamp(kv_from, 0, length);
    const size_t rows = static_cast<size_t>(length - kv_from);

    st->state.resize(desc.num_hidden_layers);
    st->kv_k.resize(desc.num_hidden_layers);
    st->kv_v.resize(desc.num_hidden_layers);
    st->qsa_compressed_k.resize(desc.num_hidden_layers);
    st->qsa_tail_k.resize(desc.num_hidden_layers);
    st->qsa_tail_cos.resize(desc.num_hidden_layers);
    st->qsa_tail_sin.resize(desc.num_hidden_layers);
    st->qsa_tail_len.assign(desc.num_hidden_layers, 0);
    st->ple_conv_state.resize(desc.num_hidden_layers);
    st->ple_token_ctx.resize(desc.num_hidden_layers);

    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        if (!desc.is_attn_layer(static_cast<int>(i))) {
            const size_t conv_bytes = delta_states[i].conv_state.size() * sizeof(float);
            const size_t s_bytes = delta_states[i].S.size() * sizeof(float);
            const size_t bf16_count = (conv_bytes + s_bytes + 1) / 2;
            if (st->state[i].size() != bf16_count) st->state[i] = buffer<bf16>(bf16_count);
            uint8_t* dst = reinterpret_cast<uint8_t*>(st->state[i].data());
            if (conv_bytes > 0) std::memcpy(dst, delta_states[i].conv_state.data(), conv_bytes);
            if (s_bytes > 0) std::memcpy(dst + conv_bytes, delta_states[i].S.data(), s_bytes);
        } else {
            if (rows > 0) {
                if (st->kv_k[i].size() != rows * desc.DK) st->kv_k[i] = buffer<bf16>(rows * desc.DK);
                if (st->kv_v[i].size() != rows * desc.DV) st->kv_v[i] = buffer<bf16>(rows * desc.DV);
                std::memcpy(st->kv_k[i].data(), k_caches[i].data() + static_cast<size_t>(kv_from) * desc.DK, rows * desc.DK * sizeof(bf16));
                std::memcpy(st->kv_v[i].data(), v_caches[i].data() + static_cast<size_t>(kv_from) * desc.DV, rows * desc.DV * sizeof(bf16));
            } else {
                st->kv_k[i] = buffer<bf16>();
                st->kv_v[i] = buffer<bf16>();
            }
            st->qsa_compressed_k[i] = qsa_states[i].compressed_k;
            st->qsa_tail_k[i] = qsa_states[i].tail_k;
            st->qsa_tail_cos[i] = qsa_states[i].tail_cos;
            st->qsa_tail_sin[i] = qsa_states[i].tail_sin;
            st->qsa_tail_len[i] = qsa_states[i].tail_len;
        }

        if (desc.is_ple_layer(static_cast<int>(i))) {
            st->ple_conv_state[i] = ple_states[i].conv_state;
            st->ple_token_ctx[i] = ple_states[i].token_ctx;
        }
    }

    st->filled = true;
    st->context_length = length;
    st->general_token_idx = general_token_idx;
    st->kv_from = kv_from;
    return length;
}

int qwen4_moe_npu::Impl::write_state_kv(const hybrid_engine_state& base) {
    const auto* st = dynamic_cast<const qwen4_engine_state*>(&base);
    if (!state_fits(st)) return -1;

    const size_t rows = static_cast<size_t>(st->context_length - st->kv_from);
    if (rows == 0) return st->context_length;
    if (static_cast<uint32_t>(st->context_length) > MAX_L) {
        update_max_length(static_cast<uint32_t>(st->context_length));
    }

    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        if (desc.is_attn_layer(static_cast<int>(i))) {
            std::memcpy(k_caches[i].data() + static_cast<size_t>(st->kv_from) * desc.DK, st->kv_k[i].data(), rows * desc.DK * sizeof(bf16));
            std::memcpy(v_caches[i].data() + static_cast<size_t>(st->kv_from) * desc.DV, st->kv_v[i].data(), rows * desc.DV * sizeof(bf16));
        }
    }
    if (npu_layer_bos_ready) host_state_dirty = true;
    return st->context_length;
}

int qwen4_moe_npu::Impl::write_state(const hybrid_engine_state& base) {
    const auto* st = dynamic_cast<const qwen4_engine_state*>(&base);
    if (!state_fits(st)) return -1;

    if (static_cast<uint32_t>(st->context_length) > MAX_L) {
        update_max_length(static_cast<uint32_t>(st->context_length));
    }
    const size_t rows = static_cast<size_t>(st->context_length - st->kv_from);

    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        if (!desc.is_attn_layer(static_cast<int>(i))) {
            const size_t conv_bytes = delta_states[i].conv_state.size() * sizeof(float);
            const size_t s_bytes = delta_states[i].S.size() * sizeof(float);
            const uint8_t* src = reinterpret_cast<const uint8_t*>(st->state[i].data());
            if (conv_bytes > 0) std::memcpy(delta_states[i].conv_state.data(), src, conv_bytes);
            if (s_bytes > 0) std::memcpy(delta_states[i].S.data(), src + conv_bytes, s_bytes);
        } else {
            if (rows > 0) {
                std::memcpy(k_caches[i].data() + static_cast<size_t>(st->kv_from) * desc.DK, st->kv_k[i].data(), rows * desc.DK * sizeof(bf16));
                std::memcpy(v_caches[i].data() + static_cast<size_t>(st->kv_from) * desc.DV, st->kv_v[i].data(), rows * desc.DV * sizeof(bf16));
            }
            const size_t from = static_cast<size_t>(st->context_length);
            if (from < MAX_L) {
                const size_t rem_k = (MAX_L - from) * desc.DK;
                const size_t rem_v = (MAX_L - from) * desc.DV;
                std::memset(k_caches[i].data() + from * desc.DK, 0, rem_k * sizeof(bf16));
                std::memset(v_caches[i].data() + from * desc.DV, 0, rem_v * sizeof(bf16));
            }
            qsa_states[i].compressed_k = st->qsa_compressed_k[i];
            qsa_states[i].tail_k = st->qsa_tail_k[i];
            qsa_states[i].tail_cos = st->qsa_tail_cos[i];
            qsa_states[i].tail_sin = st->qsa_tail_sin[i];
            qsa_states[i].tail_len = st->qsa_tail_len[i];
        }

        if (desc.is_ple_layer(static_cast<int>(i))) {
            ple_states[i].conv_state = st->ple_conv_state[i];
            ple_states[i].token_ctx = st->ple_token_ctx[i];
        }
    }

    current_context_length = st->context_length;
    general_token_idx = st->general_token_idx;
    if (npu_layer_bos_ready) {
        host_state_dirty = true;
        npu_state_dirty = false;
    }
    reset_mtp_state();
    return current_context_length;
}

// ============================================================================
// Public qwen4_moe_npu wrapper & C state API
// ============================================================================

qwen4_moe_npu::qwen4_moe_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L) {
    this->_impl = new Impl(config, npu_instance, this, MAX_L);
}

qwen4_moe_npu::~qwen4_moe_npu() {
    delete this->_impl;
}

buffer<bf16> qwen4_moe_npu::forward(int ids) {
    return this->_impl->forward(ids);
}

buffer<bf16> qwen4_moe_npu::prefill(std::vector<int>& ids, void* payload) {
    return this->_impl->prefill(ids, payload);
}

void qwen4_moe_npu::set_context_length(int L) {
    this->_impl->set_context_length(L);
}

void qwen4_moe_npu::load_weights(Q4NX& q4nx) {
    this->_impl->load_weights(q4nx);
}

void qwen4_moe_npu::update_max_length(uint32_t MAX_L) {
    this->_impl->update_max_length(MAX_L);
}

void qwen4_moe_npu::clear_context() {
    this->_impl->clear_context();
}

buffer<bf16> qwen4_moe_npu::get_k_cache(int layer_idx, int idx) {
    return this->_impl->get_k_cache(layer_idx, idx);
}

buffer<bf16> qwen4_moe_npu::get_v_cache(int layer_idx, int idx) {
    return this->_impl->get_v_cache(layer_idx, idx);
}

int qwen4_moe_npu::get_current_context_length() {
    return this->_impl->get_current_context_length();
}

int qwen4_moe_npu::checkpoint() {
    if (!this->_impl->legacy_checkpoint) {
        this->_impl->legacy_checkpoint = std::unique_ptr<qwen4_engine_state>(
            static_cast<qwen4_engine_state*>(this->_impl->new_state().release())
        );
    }
    return this->_impl->read_state(*this->_impl->legacy_checkpoint, std::numeric_limits<int>::max());
}

int qwen4_moe_npu::restore() {
    if (!this->_impl->legacy_checkpoint) {
        return -1;
    }
    return this->_impl->write_state(*this->_impl->legacy_checkpoint);
}

std::unique_ptr<hybrid_engine_state> qwen4_moe_npu::new_state() {
    return this->_impl->new_state();
}

int qwen4_moe_npu::read_state(hybrid_engine_state& state, int kv_from) {
    return this->_impl->read_state(state, kv_from);
}

int qwen4_moe_npu::write_state(const hybrid_engine_state& state) {
    return this->_impl->write_state(state);
}

int qwen4_moe_npu::write_state_kv(const hybrid_engine_state& state) {
    return this->_impl->write_state_kv(state);
}

bool qwen4_moe_npu::supports_speculation() const {
    return this->_impl->supports_speculation();
}

std::vector<int> qwen4_moe_npu::speculate(int last_token, int max_draft) {
    return this->_impl->speculate(last_token, max_draft);
}

uint64_t qwen4_moe_npu::last_speculation_prime_us() const {
    return this->_impl->last_speculation_prime_us();
}

void qwen4_moe_npu::set_stop_tokens(std::vector<int> ids) {
    this->_impl->set_stop_tokens(std::move(ids));
}

void qwen4_moe_npu::set_speculation_chooser(speculation_chooser_t chooser) {
    this->_impl->set_speculation_chooser(std::move(chooser));
}

void qwen4_moe_npu::set_speculation_sampling(speculation_sampling_params params) {
    this->_impl->set_speculation_sampling(params);
}

uint64_t qwen4_moe_npu::speculation_cycles() const {
    return this->_impl->speculation_cycles();
}

std::string qwen4_moe_npu::speculation_stats() const {
    return this->_impl->speculation_stats();
}

extern "C" const flm_state_api* qwen4_moe_state_api(void* engine) {
    return hybrid_state_api<qwen4_moe_npu>(engine);
}
