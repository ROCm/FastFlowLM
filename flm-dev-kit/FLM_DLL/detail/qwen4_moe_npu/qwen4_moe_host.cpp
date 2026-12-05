// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_host.cpp
/// \brief Qwen4-35B-A3B on the host: config check, model.q4nx loader, n-gram table
#include "qwen4_moe_host.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "qwen4_moe_q4nx_file.hpp"

namespace q4m {

// ---- config

void check_config(const nlohmann::json& t) {
    auto expect = [&](const char* key, long long want) {
        if (!t.contains(key)) throw std::runtime_error(std::string("qwen4_moe: config.json has no ") + key);
        const long long got = t[key].get<long long>();
        if (got != want)
            throw std::runtime_error(std::string("qwen4_moe: config ") + key + " = " + std::to_string(got) + ", this engine needs " +
                                     std::to_string(want));
    };
    expect("hidden_size", D);
    expect("num_hidden_layers", NL);
    expect("full_attention_interval", 4);
    expect("hc_count", HC);
    expect("hc_lowrank", HC_RANK);
    expect("num_attention_heads", NH);
    expect("num_key_value_heads", NKV);
    expect("head_dim", DH);
    expect("indexer_n_heads", IDX_NH);
    expect("indexer_head_dim", IDX_DH);
    expect("indexer_compress_ratio", IDX_POOL);
    expect("indexer_budget", IDX_TOPK * IDX_POOL);
    expect("linear_num_key_heads", GK_H);
    expect("linear_num_value_heads", GV_H);
    expect("linear_key_head_dim", GDH);
    expect("linear_value_head_dim", GDH);
    expect("linear_conv_kernel_dim", GCONV);
    expect("num_experts", NE);
    expect("num_experts_per_tok", TOPK);
    expect("moe_intermediate_size", FF);
    expect("shared_expert_intermediate_size", SFF);
    expect("vocab_size", VOCAB);
    expect("eos_token_id", EOS_ID);
    expect("ngram_size", PLE_NGRAM);
    expect("heads_per_ngram", PLE_PER_GRAM);
    expect("ple_embed_dim", PLE_DIM);
    expect("ple_conv_kernel_size", PLE_CONV);
    if (!t.contains("layer_types") || (int)t["layer_types"].size() != NL)
        throw std::runtime_error("qwen4_moe: config layer_types must list " + std::to_string(NL) + " layers");
    for (int il = 0; il < NL; ++il) {
        const std::string want = is_attn(il) ? "full_attention" : "linear_attention";
        if (t["layer_types"][il].get<std::string>() != want)
            throw std::runtime_error("qwen4_moe: config layer_types[" + std::to_string(il) + "] is not " + want);
    }
    if (t.contains("output_gate_type") && t["output_gate_type"].get<std::string>() != "sigmoid")
        throw std::runtime_error("qwen4_moe: config output_gate_type must be sigmoid");
    const auto& rp = t.contains("rope_parameters") ? t["rope_parameters"] : t;
    if (rp.contains("rope_theta") && rp["rope_theta"].get<double>() != (double)ROPE_THETA)
        throw std::runtime_error("qwen4_moe: config rope_theta must be 1e7");
    if (rp.contains("partial_rotary_factor") && rp["partial_rotary_factor"].get<double>() * DH != ROPE_DIMS)
        throw std::runtime_error("qwen4_moe: config partial_rotary_factor must be 0.25");
    if (rp.contains("mrope_section")) {
        for (int i = 0; i < 3; ++i)
            if (rp["mrope_section"][i].get<int>() != MROPE_SECTION[i]) throw std::runtime_error("qwen4_moe: config mrope_section must be 11,11,10");
    }
}

// ---- n-gram table

namespace {

float fp16_to_f32(u16 h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    const uint32_t exp = (h >> 10) & 0x1f;
    const uint32_t man = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {   // subnormal: renormalize
            int e = -1;
            uint32_t m = man;
            do { ++e; m <<= 1; } while (!(m & 0x400));
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | ((m & 0x3ff) << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

constexpr size_t GGUF_Q80_BLOCK = 34;   // fp16 d + 32 int8

}  // namespace

void ple_table::open(const std::string& path, size_t offset, size_t rows, size_t row_bytes, size_t file_size) {
    if (row_bytes != (PLE_ROW / 32) * GGUF_Q80_BLOCK)
        throw std::runtime_error("qwen4_moe: n-gram table rows are " + std::to_string(row_bytes) + " B, expected Q8_0 rows of 136 B");
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) throw std::runtime_error("qwen4_moe: n-gram table " + path + " not found (" + ec.message() + ")");
    if ((size_t)size != file_size)
        throw std::runtime_error("qwen4_moe: n-gram table " + path + " is " + std::to_string(size) + " B, model.q4nx expects " +
                                 std::to_string(file_size));
    if (!this->map.open(path, offset, rows * row_bytes)) throw std::runtime_error("qwen4_moe: cannot map the n-gram table " + path);
    this->base = this->map.data();
    this->n_rows = rows;
    this->row_bytes = row_bytes;
}

void ple_table::hash(int tok, const int prev[PLE_NGRAM - 1], int32_t rows[PLE_HEADS]) const {
    int64_t ctx[PLE_NGRAM];
    ctx[0] = tok;
    bool cut = false;
    for (int s = 1; s < PLE_NGRAM; ++s) {
        const int t = cut ? -1 : prev[s - 1];
        cut = cut || t < 0 || t == this->eos;
        ctx[s] = cut ? this->eos : t;
    }
    for (int n = 2; n <= PLE_NGRAM; ++n) {
        uint64_t mixed = (uint64_t)ctx[0] * this->mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * this->mult[j];
        const int base = (n - 2) * PLE_PER_GRAM;
        for (int g = 0; g < PLE_PER_GRAM; ++g) {
            const int h = base + g;
            rows[h] = (int32_t)(mixed % this->vocab[h] + this->offset[h]);
        }
    }
}

void ple_table::gather(const int32_t rows[PLE_HEADS], float* out) const {
    for (int h = 0; h < PLE_HEADS; ++h) {
        if (rows[h] < 0 || (size_t)rows[h] >= this->n_rows) throw std::runtime_error("qwen4_moe: n-gram row out of range");
        const u8* r = this->base + (size_t)rows[h] * this->row_bytes;
        float* o = out + h * PLE_ROW;
        for (int b = 0; b < PLE_ROW / 32; ++b, r += GGUF_Q80_BLOCK, o += 32) {
            u16 dh;
            std::memcpy(&dh, r, 2);
            const __m512 d = _mm512_set1_ps(fp16_to_f32(dh));
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r + 2));
            const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r + 18));
            _mm512_storeu_ps(o, _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0))));
            _mm512_storeu_ps(o + 16, _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1))));
        }
    }
}

void ple_table::prefetch(const int32_t* rows, int n) const {
    for (int i = 0; i < n; ++i)
        if (rows[i] >= 0 && (size_t)rows[i] < this->n_rows) this->map.will_need((size_t)rows[i] * this->row_bytes, this->row_bytes);
}

// ---- model (its state and forward pass: qwen4_moe_forward.cpp)

const weights& model::w() const { return *w_; }
const ple_table& model::ple() const { return *ple_; }
int model::tensors_located() const { return located_; }

namespace {

hc_mixer load_mixer(const q4nx_file& f, const std::string& p, bool inject) {
    hc_mixer m;
    m.down = f.q(p + ".down.weight", qfmt::q80, HC_RANK, HCD);
    m.up = f.q(p + ".up.weight", qfmt::q80, HCD, HC_RANK);
    m.norm = f.f32(p + ".norm.weight", {HCD});
    if (inject) m.inject = f.f32(p + ".inject.weight", {HC, HCD});
    return m;
}

double detect_available_ram_gib() {
#ifdef __linux__
    std::ifstream mf("/proc/meminfo");
    std::string line;
    while (std::getline(mf, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            unsigned long long kb = 0;
            if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &kb) == 1 && kb > 0)
                return static_cast<double>(kb) / (1024.0 * 1024.0);
        }
    }
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st) && st.ullAvailPhys > 0)
        return static_cast<double>(st.ullAvailPhys) / (1024.0 * 1024.0 * 1024.0);
#endif
    return -1.0;
}

enum class moe_quant_policy { NONE, Q3_MID, Q3_ALL, Q2_HQ, Q2_SWEET, Q2_ULTRA };

moe_quant_policy resolve_moe_quant_policy(bool has_prequant) {
    if (has_prequant) return moe_quant_policy::NONE;
    if (std::getenv("FLM_QWEN4_DUMP_IMATRIX") != nullptr) return moe_quant_policy::NONE;
    if (const char* env = std::getenv("FLM_QWEN4_MOE_QUANT"); env && env[0] != '\0') {
        const std::string s(env);
        if (s == "none" || s == "NONE" || s == "q4" || s == "Q4" || s == "q4k" || s == "Q4K") return moe_quant_policy::NONE;
        if (s == "q3" || s == "Q3" || s == "q3_mid" || s == "Q3_MID") return moe_quant_policy::Q3_MID;
        if (s == "q3_all" || s == "Q3_ALL") return moe_quant_policy::Q3_ALL;
        if (s == "q2_hq" || s == "Q2_HQ" || s == "q2_balanced" || s == "Q2_BALANCED") return moe_quant_policy::Q2_HQ;
        if (s == "q2" || s == "Q2" || s == "q2_sweet" || s == "Q2_SWEET") return moe_quant_policy::Q2_SWEET;
        if (s == "q2_ultra" || s == "Q2_ULTRA") return moe_quant_policy::Q2_ULTRA;
    }
    // Auto-select mixed-precision host MoE when free RAM cannot hold 25 GB Q4_K without swap
    const double avail = detect_available_ram_gib();
    if (avail > 0.0 && avail < 16.5) {
        std::fprintf(stderr, "qwen4_moe: auto-selected 16GB Q2_HQ MoE mode (available RAM=%.1f GiB)\n", avail);
        return moe_quant_policy::Q2_HQ;
    }
    if (avail >= 16.5 && avail < 23.0) {
        std::fprintf(stderr, "qwen4_moe: auto-selected 24GB Q3_A64 MoE mode (available RAM=%.1f GiB)\n", avail);
        return moe_quant_policy::Q3_MID;
    }
    return moe_quant_policy::NONE;
}

void layer_quant_flags(moe_quant_policy pol, int il, bool& use_host, bool& up_q2, bool& dn_q2) {
    use_host = false; up_q2 = false; dn_q2 = false;
    switch (pol) {
        case moe_quant_policy::NONE: break;
        case moe_quant_policy::Q3_MID:
            use_host = (il >= 4 && il < NL - 4);
            break;
        case moe_quant_policy::Q3_ALL:
            use_host = true;
            break;
        case moe_quant_policy::Q2_HQ:
            use_host = true;
            up_q2 = (il >= 4 && il < NL - 4);
            dn_q2 = false;
            break;
        case moe_quant_policy::Q2_SWEET:
            use_host = true;
            up_q2 = dn_q2 = (il >= 4 && il < NL - 4);
            break;
        case moe_quant_policy::Q2_ULTRA:
            use_host = true;
            up_q2 = dn_q2 = (il >= 1 && il < NL - 1);
            break;
    }
}

void evict_mmap_pages(const void* ptr, size_t bytes) {
#ifdef __linux__
    if (!ptr || bytes == 0) return;
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = (p0 + ps - 1) & ~(uintptr_t)(ps - 1);
    const uintptr_t end = (p0 + bytes) & ~(uintptr_t)(ps - 1);
    if (end > aligned) madvise(reinterpret_cast<void*>(aligned), end - aligned, MADV_DONTNEED);
#else
    (void)ptr; (void)bytes;
#endif
}

}  // namespace

void model::load(const std::string& q4nx_path, const std::string& table_dir) {
    file_ = std::make_unique<q4nx_file>();
    q4nx_file& f = *file_;
    f.open(q4nx_path);
    if (f.meta("architecture") != "qwen4exp")
        throw std::runtime_error("qwen4_moe: " + q4nx_path + " is a " + f.meta("architecture") + " model, not qwen4exp");

    // Detect pre-quantized `.q3_a64` / `.q2_a32` expert tensors in model.q4nx (zero-copy mmap!)
    bool has_prequant = false;
    for (int il = 0; il < NL; ++il) {
        const std::string mp = "model.layer." + std::to_string(il) + ".mlp.";
        if (f.has(mp + "up_exps_proj.q3_a64") || f.has(mp + "up_exps_proj.q2_a32")) {
            has_prequant = true;
            break;
        }
    }
    const moe_quant_policy quant_pol = resolve_moe_quant_policy(has_prequant);
    int n_host_q3 = 0, n_host_q2hq = 0, n_host_q2 = 0;

    // Optional offline imatrix collector (`FLM_QWEN4_DUMP_IMATRIX=/path/to/imatrix.bin`)
    if (const char* im_path = std::getenv("FLM_QWEN4_DUMP_IMATRIX"); im_path && im_path[0] != '\0') {
        imatrix_ = std::make_unique<imatrix_collector>();
        imatrix_->active = true;
        imatrix_->out_path = im_path;
        for (int il = 0; il < NL; ++il) {
            imatrix_->up_gate_sq[il].assign(D, 0.0);
            imatrix_->down_sq[il].assign(FF, 0.0);
        }
    }

    weights& w = *w_;
    w.embed = f.bf16("model.embed_tokens.weight", {VOCAB, D});
    w.lm_head = f.q("lm_head.weight", qfmt::q80, VOCAB, D);
    w.hc_head = load_mixer(f, "model.hc_head", false);
    for (int il = 0; il < NL; ++il) {
        layer_weights& L = w.layer[il];
        const std::string p = "model.layer." + std::to_string(il) + ".";
        L.hc_attn = load_mixer(f, p + "hc_attn", true);
        L.hc_ffn = load_mixer(f, p + "hc_ffn", true);
        if (is_attn(il)) {
            const std::string a = p + "self_attn.";
            L.q = f.q(a + "q_proj.weight", qfmt::q80, 2 * QD, D);
            L.k = f.q(a + "k_proj.weight", qfmt::q80, KVD, D);
            L.v = f.q(a + "v_proj.weight", qfmt::q80, KVD, D);
            L.o = f.q(a + "o_proj.weight", qfmt::q80, D, QD);
            L.q_norm = f.f32(a + "q_norm.weight", {DH});
            L.k_norm = f.f32(a + "k_norm.weight", {DH});
            L.idx_q = f.bf16(a + "indexer.q_proj.weight", {IDX_NH * IDX_DH, D});
            L.idx_k = f.bf16(a + "indexer.k_proj.weight", {IDX_DH, D});
            L.idx_q_norm = f.f32(a + "indexer.q_norm.weight", {IDX_DH});
            L.idx_k_norm = f.f32(a + "indexer.k_norm.weight", {IDX_DH});
        } else {
            const std::string g = p + "linear_attn.";
            L.qkv = f.q(g + "qkv_proj.weight", qfmt::q80, GCONV_CH, D);
            L.z = f.q(p + "self_attn.gate_proj.weight", qfmt::q80, GVD, D);
            L.alpha = f.q(g + "ssm_alpha_proj.weight", qfmt::q80, GV_H, D);
            L.beta = f.q(g + "ssm_beta_proj.weight", qfmt::q80, GV_H, D);
            L.alpha_bf16 = f.bf16(g + "ssm_alpha_proj.bf16.weight", {GV_H, D});
            L.beta_bf16 = f.bf16(g + "ssm_beta_proj.bf16.weight", {GV_H, D});
            L.ssm_a = f.f32(g + "ssm_a", {GV_H});
            L.dt_bias = f.f32(g + "ssm_dt.bias", {GV_H});
            L.conv = f.bf16(g + "ssm_conv1d.weight", {GCONV, GCONV_CH});
            L.ssm_norm = f.bf16(g + "ssm_norm.weight", {GDH});
            L.ssm_out = f.q(g + "ssm_out_proj.weight", qfmt::q80, D, GVD);
        }
        const std::string m = p + "mlp.";
        L.router = f.bf16(p + "moe_router.weight", {D, NE});
        L.shexp_gate = f.bf16(p + "shared_expert_gate.weight", {D});
        const bool pre_u2 = f.has(m + "up_exps_proj.q2_a32");
        const bool pre_u3 = f.has(m + "up_exps_proj.q3_a64");
        const bool pre_d2 = f.has(m + "down_exps_proj.q2_a32");
        const bool pre_d3 = f.has(m + "down_exps_proj.q3_a64");
        if (pre_u2 || pre_u3) {
            // Zero-copy mmap bind of pre-quantized experts! (0 ms conversion, 0 extra RAM copy!)
            auto& hm = L.host_moe;
            hm.up_is_q2 = pre_u2;
            hm.down_is_q2 = pre_d2;
            if (pre_u2) {
                hm.up_stride_per_exp = (size_t)FF * (D / 256);
                const size_t bytes = (size_t)NE * hm.up_stride_per_exp * sizeof(vnni::Q2A32SuperBlock);
                hm.up_q2 = reinterpret_cast<const vnni::Q2A32SuperBlock*>(f.raw_u8(m + "up_exps_proj.q2_a32", bytes));
                hm.gate_q2 = reinterpret_cast<const vnni::Q2A32SuperBlock*>(f.raw_u8(m + "gate_exps_proj.q2_a32", bytes));
            } else {
                hm.up_stride_per_exp = (size_t)FF * (D / 64);
                const size_t bytes = (size_t)NE * hm.up_stride_per_exp * sizeof(vnni::Q3A64Group);
                hm.up_q3 = reinterpret_cast<const vnni::Q3A64Group*>(f.raw_u8(m + "up_exps_proj.q3_a64", bytes));
                hm.gate_q3 = reinterpret_cast<const vnni::Q3A64Group*>(f.raw_u8(m + "gate_exps_proj.q3_a64", bytes));
            }
            if (pre_d2) {
                hm.dn_stride_per_exp = (size_t)D * (FF / 256);
                const size_t bytes = (size_t)NE * hm.dn_stride_per_exp * sizeof(vnni::Q2A32SuperBlock);
                hm.down_q2 = reinterpret_cast<const vnni::Q2A32SuperBlock*>(f.raw_u8(m + "down_exps_proj.q2_a32", bytes));
            } else if (pre_d3) {
                hm.dn_stride_per_exp = (size_t)D * (FF / 64);
                const size_t bytes = (size_t)NE * hm.dn_stride_per_exp * sizeof(vnni::Q3A64Group);
                hm.down_q3 = reinterpret_cast<const vnni::Q3A64Group*>(f.raw_u8(m + "down_exps_proj.q3_a64", bytes));
            }
            if (pre_u2 && pre_d2) n_host_q2++;
            else if (pre_u2 && pre_d3) n_host_q2hq++;
            else n_host_q3++;
        } else {
            L.gate_exps = f.q(m + "gate_exps_proj.weight", qfmt::q4k, NE * FF, D);
            L.up_exps = f.q(m + "up_exps_proj.weight", qfmt::q4k, NE * FF, D);
            L.down_exps = f.q(m + "down_exps_proj.weight", qfmt::q4k, NE * D, FF);
            bool use_host = false, up_q2 = false, dn_q2 = false;
            layer_quant_flags(quant_pol, il, use_host, up_q2, dn_q2);
            if (use_host) {
                auto& hm = L.host_moe;
                hm.up_is_q2 = up_q2;
                hm.down_is_q2 = dn_q2;
                const size_t ug_exp_bytes = (size_t)(FF / QROWS) * (D / QCOLS) * Q4K_BYTES;
                const size_t dn_exp_bytes = (size_t)(D / QROWS) * (FF / QCOLS) * Q4K_BYTES;
                if (up_q2) {
                    hm.up_stride_per_exp = (size_t)FF * (D / 256);
                    hm.owned_up_q2.resize((size_t)NE * hm.up_stride_per_exp);
                    hm.owned_gate_q2.resize((size_t)NE * hm.up_stride_per_exp);
                } else {
                    hm.up_stride_per_exp = (size_t)FF * (D / 64);
                    hm.owned_up_q3.resize((size_t)NE * hm.up_stride_per_exp);
                    hm.owned_gate_q3.resize((size_t)NE * hm.up_stride_per_exp);
                }
                if (dn_q2) {
                    hm.dn_stride_per_exp = (size_t)D * (FF / 256);
                    hm.owned_down_q2.resize((size_t)NE * hm.dn_stride_per_exp);
                } else {
                    hm.dn_stride_per_exp = (size_t)D * (FF / 64);
                    hm.owned_down_q3.resize((size_t)NE * hm.dn_stride_per_exp);
                }
                #pragma omp parallel for schedule(static)
                for (int e = 0; e < NE; ++e) {
                    if (up_q2) {
                        vnni::convert_flm_q4k_to_q2_a32(hm.owned_up_q2.data() + (size_t)e * hm.up_stride_per_exp,
                                                        L.up_exps.data + (size_t)e * ug_exp_bytes, FF, D);
                        vnni::convert_flm_q4k_to_q2_a32(hm.owned_gate_q2.data() + (size_t)e * hm.up_stride_per_exp,
                                                        L.gate_exps.data + (size_t)e * ug_exp_bytes, FF, D);
                    } else {
                        vnni::convert_flm_q4k_to_q3_a64(hm.owned_up_q3.data() + (size_t)e * hm.up_stride_per_exp,
                                                        L.up_exps.data + (size_t)e * ug_exp_bytes, FF, D);
                        vnni::convert_flm_q4k_to_q3_a64(hm.owned_gate_q3.data() + (size_t)e * hm.up_stride_per_exp,
                                                        L.gate_exps.data + (size_t)e * ug_exp_bytes, FF, D);
                    }
                    if (dn_q2) {
                        vnni::convert_flm_q4k_to_q2_a32(hm.owned_down_q2.data() + (size_t)e * hm.dn_stride_per_exp,
                                                        L.down_exps.data + (size_t)e * dn_exp_bytes, D, FF);
                    } else {
                        vnni::convert_flm_q4k_to_q3_a64(hm.owned_down_q3.data() + (size_t)e * hm.dn_stride_per_exp,
                                                        L.down_exps.data + (size_t)e * dn_exp_bytes, D, FF);
                    }
                }
                hm.bind_owned();
                // Evict now-unused Q4_K mmap pages (~465 MiB/layer) so on-the-fly quantization does not double RSS!
                evict_mmap_pages(L.up_exps.data, (size_t)NE * ug_exp_bytes);
                evict_mmap_pages(L.gate_exps.data, (size_t)NE * ug_exp_bytes);
                evict_mmap_pages(L.down_exps.data, (size_t)NE * dn_exp_bytes);
                if (up_q2 && dn_q2) n_host_q2++;
                else if (up_q2) n_host_q2hq++;
                else n_host_q3++;
            }
        }
        L.sh_gate = f.q(m + "share_gate_exps_proj.weight", qfmt::q80, SFF, D);
        L.sh_up = f.q(m + "share_up_exps_proj.weight", qfmt::q80, SFF, D);
        L.sh_down = f.q(m + "share_down_exps_proj.weight", qfmt::q80, D, SFF);
        if (il == PLE_LAYER) {
            const std::string e = p + "ple.";
            L.ple_key = f.bf16(e + "key_proj.weight", {HCD, PLE_DIM});
            L.ple_value = f.bf16(e + "value_proj.weight", {D, PLE_DIM});
            L.ple_conv = f.f32(e + "conv1d.weight", {PLE_CONV, HCD});
            L.ple_norm_key = f.f32(e + "norm_key.weight", {HCD});
            L.ple_norm_query = f.f32(e + "norm_query.weight", {HCD});
            L.ple_norm_conv = f.f32(e + "norm_conv.weight", {HCD});
        }
    }

    if (n_host_q3 + n_host_q2hq + n_host_q2 > 0) {
        std::fprintf(stderr, "qwen4_moe: host-VNNI mixed-precision MoE active (%s: %d Q3_A64, %d Q2_HQ, %d Q2_A32 layers)\n",
                     has_prequant ? "pre-quantized mmap" : "on-the-fly", n_host_q3, n_host_q2hq, n_host_q2);
    }

    // the n-gram table: constants in model.q4nx, rows in their own file
    if (f.meta("ple.table_type") != "Q8_0") throw std::runtime_error("qwen4_moe: n-gram table must be Q8_0");
    auto meta_is = [&](const char* key, long long want) {
        if (f.meta_int(key) != want)
            throw std::runtime_error(std::string("qwen4_moe: model.q4nx ") + key + " = " + f.meta(key) + ", expected " + std::to_string(want));
    };
    meta_is("ple.ngram_size", PLE_NGRAM);
    meta_is("ple.heads_per_ngram", PLE_PER_GRAM);
    meta_is("ple.row_length", PLE_ROW);
    meta_is("ple.layers", PLE_LAYER);
    meta_is("ple.conv_kernel", PLE_CONV);
    meta_is("ple.eos_token_id", EOS_ID);
    meta_is("ple.image_token_id", IMAGE_ID);
    ple_table& t = *ple_;
    const int64_t* mult = f.i64("model.ple.layer_multipliers", {PLE_NGRAM});
    const int64_t* offs = f.i64("model.ple.head_offsets", {PLE_HEADS});
    const int64_t* voc = f.i64("model.ple.head_vocab_sizes", {PLE_HEADS});
    const size_t n_rows = (size_t)f.meta_int("ple.table_rows");
    for (int i = 0; i < PLE_NGRAM; ++i) t.mult[i] = (uint64_t)mult[i];
    for (int h = 0; h < PLE_HEADS; ++h) {
        if (voc[h] <= 0 || offs[h] < 0 || (size_t)(offs[h] + voc[h]) > n_rows)
            throw std::runtime_error("qwen4_moe: n-gram head " + std::to_string(h) + " lies outside the table");
        t.offset[h] = (uint32_t)offs[h];
        t.vocab[h] = (uint32_t)voc[h];
    }

    located_ = (int)f.used();
    if (f.used() != f.count()) {
        std::string s;
        for (const auto& n : f.unused()) s += " " + n;
        throw std::runtime_error("qwen4_moe: model.q4nx has tensors this engine does not read:" + s);
    }

    const std::string dir = table_dir.empty() ? std::filesystem::path(q4nx_path).parent_path().string() : table_dir;
    const std::string table = (std::filesystem::path(dir) / f.meta("ple.table_file")).string();
    t.open(table, (size_t)f.meta_int("ple.table_offset"), n_rows, (size_t)f.meta_int("ple.table_row_bytes"),
           (size_t)f.meta_int("ple.table_file_size"));
}

void model::embed_token(int id, float* out) const {
    if (id < 0 || id >= VOCAB) throw std::runtime_error("qwen4_moe: token id out of range");
    const u16* e = w_->embed + (size_t)id * D;
    for (int i = 0; i < D; i += 16) _mm512_storeu_ps(out + i, load_bf16x16(e + i));
}

void evict_mmap_pages(const void* ptr, size_t bytes) {
#ifdef __linux__
    if (!ptr || bytes == 0) return;
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = (p0 + ps - 1) & ~(uintptr_t)(ps - 1);
    const uintptr_t end = (p0 + bytes) & ~(uintptr_t)(ps - 1);
    if (end > aligned) madvise(reinterpret_cast<void*>(aligned), end - aligned, MADV_DONTNEED);
#else
    (void)ptr; (void)bytes;
#endif
}

}  // namespace q4m
