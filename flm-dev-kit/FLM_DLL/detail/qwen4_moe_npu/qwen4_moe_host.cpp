// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_host.cpp
/// \brief Qwen4-35B-A3B on the host: config check, model.q4nx loader, n-gram table
#include "qwen4_moe_host.hpp"
#include "qwen4_moe_loop.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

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

}  // namespace

void model::load(const std::string& q4nx_path, const std::string& table_dir) {
    *w_ = weights{};
    *ple_ = ple_table{};
    imatrix_.reset();
    located_ = 0;
    file_ = std::make_unique<q4nx_file>();
    q4nx_file& f = *file_;
    f.open(q4nx_path);
    if (f.meta("architecture") != "qwen4exp")
        throw std::runtime_error("qwen4_moe: " + q4nx_path + " is a " + f.meta("architecture") + " model, not qwen4exp");

    int fmt_counts[10] = {};
    int n_host_layers = 0;

    // Optional offline imatrix collector (`FLM_QWEN4_DUMP_IMATRIX=/path/to/imatrix.bin`)
    if (const char* im_path = std::getenv("FLM_QWEN4_DUMP_IMATRIX"); im_path && im_path[0] != '\0') {
        imatrix_ = std::make_unique<imatrix_collector>();
        imatrix_->active = true;
        imatrix_->out_path = im_path;
        for (int il = 0; il < NL; ++il) {
            imatrix_->up_gate_sq[il].assign(D, 0.0);
            imatrix_->down_sq[il].assign((size_t)NE * FF, 0.0);
            imatrix_->down_cnt[il].assign(NE, 0);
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

        static constexpr vnni::MoeWeightFmt HOST_FMTS[] = {
            vnni::MoeWeightFmt::Q3_A32,  vnni::MoeWeightFmt::Q2_A32,
            vnni::MoeWeightFmt::IQ1_S,   vnni::MoeWeightFmt::IQ1_M,
            vnni::MoeWeightFmt::IQ2_XXS, vnni::MoeWeightFmt::IQ2_XS,
            vnni::MoeWeightFmt::IQ2_S,   vnni::MoeWeightFmt::IQ3_XXS,
            vnni::MoeWeightFmt::IQ3_S,
        };
        auto detect_host_fmt = [&](const std::string& stem) -> vnni::MoeWeightFmt {
            vnni::MoeWeightFmt found = vnni::MoeWeightFmt::NONE;
            for (vnni::MoeWeightFmt fmt : HOST_FMTS) {
                if (f.has(stem + vnni::moe_fmt_suffix(fmt))) {
                    if (found != vnni::MoeWeightFmt::NONE) {
                        throw std::runtime_error("qwen4_moe: layer " + std::to_string(il) +
                                                 " has multiple host formats for " + stem);
                    }
                    found = fmt;
                }
            }
            return found;
        };

        const vnni::MoeWeightFmt u_fmt = detect_host_fmt(m + "up_exps_proj");
        const vnni::MoeWeightFmt g_fmt = detect_host_fmt(m + "gate_exps_proj");
        const vnni::MoeWeightFmt d_fmt = detect_host_fmt(m + "down_exps_proj");
        const bool any_host = (u_fmt != vnni::MoeWeightFmt::NONE ||
                               g_fmt != vnni::MoeWeightFmt::NONE ||
                               d_fmt != vnni::MoeWeightFmt::NONE);
        if (any_host) {
            if (u_fmt == vnni::MoeWeightFmt::NONE || g_fmt == vnni::MoeWeightFmt::NONE || d_fmt == vnni::MoeWeightFmt::NONE) {
                throw std::runtime_error("qwen4_moe: layer " + std::to_string(il) +
                                         " has partial pre-quantized host experts (up=" + vnni::moe_fmt_name(u_fmt) +
                                         ", gate=" + vnni::moe_fmt_name(g_fmt) + ", down=" + vnni::moe_fmt_name(d_fmt) + ")");
            }
            // Zero-copy mmap bind of pre-quantized experts (0 ms conversion, 0 extra RAM copy)
            auto& hm = L.host_moe;
            hm.up_fmt   = u_fmt;
            hm.gate_fmt = g_fmt;
            hm.down_fmt = d_fmt;
            hm.up_row_bytes   = static_cast<size_t>(D / 256) * vnni::moe_fmt_block_bytes(u_fmt);
            hm.gate_row_bytes = static_cast<size_t>(D / 256) * vnni::moe_fmt_block_bytes(g_fmt);
            hm.dn_row_bytes   = static_cast<size_t>(FF / 256) * vnni::moe_fmt_block_bytes(d_fmt);
            hm.up_exp_bytes   = static_cast<size_t>(FF) * hm.up_row_bytes;
            hm.gate_exp_bytes = static_cast<size_t>(FF) * hm.gate_row_bytes;
            hm.dn_exp_bytes   = static_cast<size_t>(D) * hm.dn_row_bytes;
            hm.up_raw   = f.raw_u8(m + "up_exps_proj" + vnni::moe_fmt_suffix(u_fmt), static_cast<size_t>(NE) * hm.up_exp_bytes);
            hm.gate_raw = f.raw_u8(m + "gate_exps_proj" + vnni::moe_fmt_suffix(g_fmt), static_cast<size_t>(NE) * hm.gate_exp_bytes);
            hm.down_raw = f.raw_u8(m + "down_exps_proj" + vnni::moe_fmt_suffix(d_fmt), static_cast<size_t>(NE) * hm.dn_exp_bytes);
            vnni::validate_host_moe_dims(hm, D, FF);
            fmt_counts[static_cast<uint8_t>(u_fmt)]++;
            fmt_counts[static_cast<uint8_t>(g_fmt)]++;
            fmt_counts[static_cast<uint8_t>(d_fmt)]++;
            n_host_layers++;
        } else {
            L.gate_exps = f.q(m + "gate_exps_proj.weight", qfmt::q4k, NE * FF, D);
            L.up_exps = f.q(m + "up_exps_proj.weight", qfmt::q4k, NE * FF, D);
            L.down_exps = f.q(m + "down_exps_proj.weight", qfmt::q4k, NE * D, FF);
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

    if (n_host_layers > 0) {
        vnni::require_host_moe_cpu_support();
        std::string breakdown;
        for (int fi = 1; fi <= 9; ++fi) {
            if (fmt_counts[fi] > 0) {
                if (!breakdown.empty()) breakdown += ", ";
                breakdown += std::to_string(fmt_counts[fi]) + " " + vnni::moe_fmt_name(static_cast<vnni::MoeWeightFmt>(fi));
            }
        }
        std::fprintf(stderr, "qwen4_moe: host-VNNI MoE active (%d layers, pre-quantized mmap tensors: %s)\n",
                     n_host_layers, breakdown.c_str());
        if (imatrix_ && imatrix_->active) {
            std::fprintf(stderr, "[QWEN4_IMATRIX] WARNING: disabling imatrix collection on pre-quantized Host-MoE model (use base Q4_K model for calibration)\n");
            imatrix_->active = false;
        }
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
    if (loop_) {
        loop_->load(dir);
        if (max_length() > 0) set_max_length(max_length());
    }
}

bool model::load_loop_adapter(const std::string& model_dir, const std::string& explicit_path, int explicit_passes) {
    if (!loop_) return false;
    const bool ok = loop_->load(model_dir, explicit_path, explicit_passes);
    if (max_length() > 0) set_max_length(max_length());
    return ok;
}

void model::embed_token(int id, float* out) const {
    if (id < 0 || id >= VOCAB) throw std::runtime_error("qwen4_moe: token id out of range");
    const u16* e = w_->embed + (size_t)id * D;
    for (int i = 0; i < D; i += 16) _mm512_storeu_ps(out + i, load_bf16x16(e + i));
}

}  // namespace q4m
