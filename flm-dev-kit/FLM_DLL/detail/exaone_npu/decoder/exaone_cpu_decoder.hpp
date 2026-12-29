// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file exaone_cpu_decoder.hpp
/// \brief CPU (AVX-512) reference of the EXAONE 3.5 decoder, reading the q4nx package (Q8_0 or Q4_K).
///
/// This is the "full CPU path first" of the engine (FLM_DLL/ADDING_A_NEW_MODEL.md): every semantic question
/// (norm form, rope, rounding points) is settled here against the BF16 PyTorch reference before any NPU work.
/// It also runs the shipped engine's prompt prefill, handing the matrix products (and the attention of long prompts) to
/// the NPU through `projections`, and all of it with EXAONE_CPU_PREFILL=1.
///
/// Weight format: model.q4nx from FLM_Q4NX_Converter/configs/exaone.json, projections in 32x256 blocks: Q8_0
/// (512 B of bf16 scales [8 groups][32 rows], then 8192 B of int8 stored column major [256 cols][32 rows]) or Q4_K
/// (4736 B: u8 scales and mins [8][32], u4 [256 cols][32 rows], bf16 S and M [32]). The lm_head is Q8_0 in both.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace exaone_cpu {

struct decoder_config {
    int layers = 30;
    int hidden = 2560;
    int heads = 32;
    int kv_heads = 8;
    int head_dim = 80;          // the attention loops are written for 80 and 4 query heads per kv head
    int inter = 7168;
    int vocab = 102400;
    float rms_eps = 1e-5f;
    float rope_theta = 1000000.0f;
    // llama3 rope scaling
    float rope_factor = 8.0f;
    float rope_low_freq_factor = 1.0f;
    float rope_high_freq_factor = 4.0f;
    float rope_original_ctx = 8192.0f;
};

/// The matrix products (and optionally the attention) of a decoder layer, done elsewhere for a prompt (the NPU prefill). Inputs
/// are row-major bf16; results go, a block of rows at a time, to a sink of the decoder, which keeps the
/// norms, RoPE, the KV cache, the residual stream and the logits.
class projections {
public:
    /// rows [r0, r0 + rows) of a product's result, bf16 [rows][outputs]; may be called while the next rows are computed, so
    /// it must not write input rows it has not been given yet
    using rows_sink = std::function<void(const uint16_t* y, int r0, int rows)>;
    virtual ~projections() = default;
    /// prompts of fewer positions stay on the CPU
    virtual int min_rows() const = 0;
    /// body(i) for i in [0, n): the host's share of a prompt, between two runs
    virtual void for_rows(int n, const std::function<void(int)>& body) = 0;
    /// the threads of for_rows stay ready while the returned token lives
    virtual std::shared_ptr<void> ready() = 0;
    /// [k | v | pad | q] [n][qkv_stride()] of the normed input x [n][hidden]: k at 0, v at kv_heads * head_dim, q at q_offset()
    virtual void qkv(int layer, const uint16_t* x, int n, const rows_sink& out) = 0;
    virtual int qkv_stride() const = 0;
    virtual int q_offset() const = 0;
    /// o_proj(att [n][heads * head_dim]), [n][hidden]
    virtual void o(int layer, const uint16_t* att, int n, const rows_sink& out) = 0;
    /// down(silu(gate x) * up x) of the normed input x [n][hidden], [n][hidden]; out may write rows of x it was given
    virtual void mlp(int layer, const uint16_t* x, int n, const rows_sink& out) = 0;
    /// causal attention of the n new positions pos0 .. over the cache rows [0, pos0 + n): q [n][heads * head_dim] after norm and
    /// RoPE, k and v the layer's cache [pos0 + n][kv_heads * head_dim], all bf16. Returns att [n][heads * head_dim], valid
    /// until the next call
    virtual const uint16_t* attention(int layer, const uint16_t* q, int pos0, int n, const uint16_t* k, const uint16_t* v) = 0;
    /// the decoder wrote (or is about to write) cache rows from `from` on: copies of them held elsewhere are stale
    virtual void kv_rewritten(int /*from*/) {}
    /// the cache was released: give the memory of the copies back
    virtual void kv_release() {}
};

class decoder {
public:
    explicit decoder(const std::string& q4nx_path, decoder_config cfg = decoder_config());
    ~decoder();

    const decoder_config& cfg() const;

    /// forward() hands the projections of n >= p->min_rows() positions to p (nullptr: all on the CPU); p must outlive the
    /// decoder or be reset first
    void set_projections(projections* p);

    /// bf16-valued row of the (BF16) embedding table
    void embed(int token, float* out) const;
    /// the row itself (bf16, `hidden` values, in the mapped file)
    const uint16_t* embed_row(int token) const;
    /// the RoPE table of one position as the NPU kernel takes it: head_dim bf16 values, cos half then sin half
    void rope_row(int pos, uint16_t* out) const;

    /// drop the KV cache
    void reset();
    /// drop the KV cache and give its memory (and the attention scratch) back
    void release();
    /// the longest context (rows) since the last release()
    int peak_context_length() const;
    int context_length() const;

    /// K/V cache exchange with the NPU engine (rows of kv_heads*head_dim bf16 values, K after norm + rope).
    /// kv_data: one layer's cache from row `from` on (valid until the cache changes); import_kv: replace the layer's cache by `rows` rows (call
    /// set_context_length(rows) once all layers are in).
    void kv_data(int layer, int from, const uint16_t*& k, const uint16_t*& v) const;
    void import_kv(int layer, int rows, const uint16_t* k, const uint16_t* v);
    void set_context_length(int rows);

    /// Run `n` new positions (rows of `embeds`, hidden floats each, bf16-valued) after the current context and
    /// return the logits of the LAST one, rounded to bf16 like the reference's bf16 lm_head output.
    void forward(const float* embeds, int n, std::vector<float>& last_logits);

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

}  // namespace exaone_cpu
