// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_decoder.hpp
/// \brief Cohere Transcribe 2 Nano's decoder on the host (AVX-512 bf16): bridge 768 -> 1024, 4 pre-RMSNorm layers (causal GQA
///        self-attention 8 q / 4 kv heads x 128 with QK RMSNorm and RoPE; cross-attention 8 heads x 128 with QK RMSNorm, no RoPE;
///        SwiGLU 3072), final RMSNorm, LM head tied to the 16384-token embedding. Greedy decoding.
///
/// Numerics follow transformers' cohere_asr_v2 in bf16 on the CPU, as the encoder (cohere_asr_encoder.hpp): every op output
/// rounded to bf16, products and sums in fp32, attention as PyTorch's CPU flash kernel (unnormalised probabilities rounded to
/// bf16 before the product with V). Weights straight from model.safetensors.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>


struct cohere_asr_decoder_config {
    int d_model = 1024;
    int heads = 8;
    int kv_heads = 4;
    int head_dim = 128;
    int ffn_dim = 3072;
    int layers = 4;
    int vocab = 16384;
    int enc_dim = 768;
    int max_positions = 4096;
    float rms_eps = 2.44140625e-10f;
    float rope_theta = 10000.f;
    int eos = 3;
};

class cohere_asr_decoder {
public:
    /// all on the host: per token it streams ~150 MB of bf16 weights (memory bound); the per-chunk products (bridge, cross keys
    /// and values, ~4 GMAC per 35 s) take a few ms
    explicit cohere_asr_decoder(const std::string& safetensors, const cohere_asr_decoder_config& cfg = {});
    ~cohere_asr_decoder();
    cohere_asr_decoder(const cohere_asr_decoder&) = delete;
    cohere_asr_decoder& operator=(const cohere_asr_decoder&) = delete;

    /// a new chunk: its encoder output [n][enc_dim] (after the encoder's final norm) -> bridge, cross-attention keys / values;
    /// clears the self-attention cache
    void set_audio(const float* enc, int n);
    /// the same from cross-attention keys (k_norm applied) and values made elsewhere (cohere_asr_chain::encode on the NPU):
    /// bf16 bits [layer][head][n][head_dim]
    void set_audio(const uint16_t* ck, const uint16_t* cv, int n);
    /// one token at the next position; returns the logits [vocab] (bf16 values)
    const float* step(int token);
    /// prompt, then greedy tokens until eos or max_new; returns prompt + generated (eos included when reached). `cancelled`
    /// (optional) is polled before each token: true stops there.
    std::vector<int> greedy(const std::vector<int>& prompt, int max_new = 448, std::vector<float>* first_logits = nullptr,
                            const std::function<bool()>& cancelled = {});

    /// a chunk for greedy_batch(): its id and encoder output [n][enc_dim], read before the next pull()
    struct chunk_in {
        int id = -1;
        const float* enc = nullptr;
        int n = 0;
        const uint16_t *ck = nullptr, *cv = nullptr;   ///< instead of enc: its cross keys / values, as set_audio()'s
        int ring = -1;   ///< the NPU decoder's: instead of both, the ring slot its cross keys / values are in on the device
    };
    /// Batched greedy decoding, the same ids per chunk as set_audio() + greedy(): up to `batch` chunks step together, so a step
    /// reads the weights once for all of them (B-row products instead of matrix-vector ones), and a row whose chunk ends takes
    /// the next chunk at once. Per-row work (attention, norms, RoPE) runs in parallel across rows and heads.
    ///   pull(wait, c): the next chunk into c and true; false when there is none now (wait false), or when none will come
    ///                  (wait true: asked only when no row is left, it may block until a chunk is ready)
    ///   done(id, ids): a chunk's prompt + generated ids (eos included when reached), as soon as it ends
    ///   cancelled:     polled before each step: true stops there (unfinished chunks are not reported)
    void greedy_batch(int batch, const std::vector<int>& prompt, int max_new, const std::function<bool(bool wait, chunk_in& c)>& pull,
                      const std::function<void(int id, std::vector<int> ids)>& done, const std::function<bool()>& cancelled = {});

    const cohere_asr_decoder_config& config() const { return cfg_; }
    /// seconds spent in the last set_audio() and in all step() calls since it (greedy_batch(): in its chunks' setups and steps)
    double audio_seconds() const;
    double step_seconds() const;

private:
    struct Impl;
    Impl* impl_;
    cohere_asr_decoder_config cfg_;
};
