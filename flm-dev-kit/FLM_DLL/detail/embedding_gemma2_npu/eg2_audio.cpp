// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "flm_override.hpp"
#include "eg2_audio.hpp"

#include <map>
#include <tuple>
#include <memory>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include <algorithm>
#include "utils/debug_utils.hpp"
#include "utils/error_measure.hpp"

#include "eg2_tower_ops.hpp"

#include "eg2_mm_sequence.hpp"
#include "eg2_rot_pos_emb.hpp"

#include "eg2_audio_attention.hpp"
#include "eg2_avx512.hpp"
#include "eg2_host.hpp"
#include "eg2_acc16.hpp"
#include "eg2_tower_mm.hpp"
#include "utils/utils.hpp"
#include <numbers>

namespace eg2_tower {

EG2_AudioTower::~EG2_AudioTower() {}

EG2_AudioTower::EG2_AudioTower(LM_Config config, npu_xclbin_manager *npu_instance, const eg2_tower_cfg& cfg, const std::string& xclbin_dir,
                               npu_app_manager* mm)
    : config(config), npu(npu_instance), cfg(cfg), mm(mm)
{
    {
        MM_tile_M = cfg.MM_tile_M;
        MM_tile_K = cfg.MM_tile_K;
        MM_tile_N = cfg.MM_tile_N;

        seq_len_pad_requirement_for_MM = MM_ROW_SIZE*MM_tile_M;
        assert( MM_tile_K % MM_tile_N == 0);

        Gemma4E_Audio_residual_weight = cfg.Gemma4E_Audio_residual_weight;
        assert(cfg.Gemma4E_Audio_HIDDEN_SIZE % cfg.Gemma4E_Audio_num_attention_heads == 0);
        Gemma4E_Audio_attention_head_dim = cfg.Gemma4E_Audio_HIDDEN_SIZE / cfg.Gemma4E_Audio_num_attention_heads;
    }

    Gemma4E_Audio_q_scale =    (1/std::sqrt(Gemma4E_Audio_attention_head_dim))  /  std::log(2);
    Gemma4E_Audio_k_scale = std::log(1 + std::numbers::e) / std::log(2);

    Gemma4E_Audio_padded_requirement_for_conv1d = cfg.Gemma4E_Audio_conv1d_kernel_size\
         - cfg.Gemma4E_Audio_conv1d_stride;
    DEBUG_BLOCK(1,
    std::cout << "Audio q scale: " << Gemma4E_Audio_q_scale << ", k_scale: " << Gemma4E_Audio_k_scale << std::endl;
    std::cout << "Gemma4E_Audio_padded_requirement_for_conv1d : " << Gemma4E_Audio_padded_requirement_for_conv1d << std::endl;
    )

    Padded_GEMMA4E_Audio_HIDDEN_SIZE = round_up_to_multiple(cfg.Gemma4E_Audio_HIDDEN_SIZE, MM_tile_K);
    Padded_Gemma4E_Audio_Multimodal_Output_SIZE = round_up_to_multiple(cfg.Gemma4E_Audio_Multimodal_Output_SIZE, MM_tile_K);

    // the matmul's shapes: Din a multiple of 256, Dout of 1024
    H = cfg.Gemma4E_Audio_HIDDEN_SIZE;
    I = cfg.Gemma4E_Audio_INTERMEDIATE_SIZE;
    if (Padded_GEMMA4E_Audio_HIDDEN_SIZE != H || H % eg2_acc16::ROUND_N || I % eg2_acc16::ROUND_N)
        throw std::runtime_error("embedding_gemma2: audio shapes the matmul does not take");

    this->proj = npu->register_xclbin(utils::path_join(xclbin_dir, "vision_mm.xclbin"));
    this->proj_high_precision = npu->register_xclbin(utils::path_join(xclbin_dir, "vision_mm_high_precision.xclbin"));

    this->sub_sampleConvProjection_app = this->proj_high_precision->create_app();
    audio_pre_encode_proj_app = this->proj->create_app();
    audio_to_language_proj_app = this->proj->create_app();
    this->mm_bo = this->mm->create_app();

    layers.resize(cfg.Gemma4E_Audio_num_attention_layers);
}

npu_app& EG2_AudioTower::mm_app(int kind, uint32_t r0, uint32_t rows) {
    using namespace eg2_acc16;
    const auto key = std::make_tuple(kind, r0, rows);
    auto it = mm_apps.find(key);
    if (it != mm_apps.end()) return it->second;
    npu_app& a = mm_apps.emplace(key, mm->create_app()).first->second;
    // x at the chunk's rows of mx; y (act 6) in the chunk's region of my, x_bytes(r0, 3 H) on (y_offset counts bf16)
    const size_t yo = x_bytes(r0, 3 * H) / 2, xo = x_bytes(r0, H);
    switch (kind) {
        case MM_QKV: gen_mm(a.seq(), rows, H, 3 * H, 0, yo, 6, xo); break;
        case MM_HH:  gen_mm(a.seq(), rows, H, H, 0, yo, 6, xo); break;
        case MM_PW1: gen_mm(a.seq(), rows, H, 2 * H, 0, yo, 6, xo); break;
        default: {
            // up, its output clip, SiLU and down's input clip into the hidden channels (arg 3), then down (weights
            // arg 4) reading them
            const int l = (kind - MM_FFN) / 2, f = (kind - MM_FFN) % 2;
            const float b[4] = {layers[l].c_up[f].out_lo, layers[l].c_up[f].out_hi, layers[l].c_down[f].in_lo, layers[l].c_down[f].in_hi};
            uint32_t round = 0;
            mm_begin(a.seq(), H, 7, b);
            mm_body(a.seq(), round, rows, H, I, 0, x_bytes(r0, I) / 2, 7, xo, 0, 0, {3, 1, 2});
            mm_next(a.seq(), round, I, 6);
            mm_body(a.seq(), round, rows, I, H, 0, yo, 6, x_bytes(r0, I), 0, 0, {0, 3, 4});
            mm_end(a.seq());
            break;
        }
    }
    return a;
}

void EG2_AudioTower::init_weights(SafeTensors &q4nx){

    {
        buffer<bf16> temp_buffer;
        q4nx.load_weights(temp_buffer, "model.audio.encode_input_projection.weight");
        this->audio_embedding_projection_weight = this->sub_sampleConvProjection_app.create_bo_buffer<bf16>(temp_buffer.size());
        memcpy(
            this->audio_embedding_projection_weight.data(),
            temp_buffer.data(),
            temp_buffer.size() * sizeof(bf16)
        );
        this->audio_embedding_projection_weight.sync_to_device();
    }

    audio_pre_encode_weight = this->audio_pre_encode_proj_app.create_bo_buffer<bf16>(
        Padded_GEMMA4E_Audio_HIDDEN_SIZE * Padded_Gemma4E_Audio_Multimodal_Output_SIZE + Padded_Gemma4E_Audio_Multimodal_Output_SIZE

    );
    q4nx.load_weights(
        this->audio_pre_encode_weight,
       "model.audio.pre_encoder.bias", 0 // the bias
    );
    q4nx.load_weights(
        this->audio_pre_encode_weight,
       "model.audio.pre_encoder.weight",
        sizeof(bf16) * Padded_Gemma4E_Audio_Multimodal_Output_SIZE // the weight
    );
    this->audio_pre_encode_weight.sync_to_device();

    audio_to_language_projection_weight = this->audio_to_language_proj_app.create_bo_buffer<bf16>(
        (size_t)Padded_Gemma4E_Audio_Multimodal_Output_SIZE * cfg.Gemma4E_Audio_language_projection_output_size
    );
    assert(
        cfg.Gemma4E_Audio_language_projection_output_size% MM_tile_N == 0
    );
    q4nx.load_weights(
        audio_to_language_projection_weight,
        "model.audio.embedding_projection.weight"
    );
    this->audio_to_language_projection_weight.sync_to_device();

    // a linear's clip range: its 1-element input / output min / max tensors
    auto scalar = [&](const std::string& name) {
        buffer<bf16> b;
        q4nx.load_weights(b, name);
        if (b.size() != 1) throw std::runtime_error("embedding_gemma2: audio clip bound " + name + " is not a scalar");
        return (float)b[0];
    };
    auto clip_of = [&](const std::string& p) {
        return clip{scalar(p + ".input_min"), scalar(p + ".input_max"), scalar(p + ".output_min"), scalar(p + ".output_max")};
    };
    const uint32_t tk = MM_tile_K, tn = MM_tile_N;
    auto pack = [&](const std::string& name, uint32_t Din, uint32_t Dout) {
        buffer<bf16> w;
        q4nx.load_weights(w, name);
        if (w.size() != (size_t)Din * Dout) throw std::runtime_error("embedding_gemma2: audio weight " + name + " has an unexpected size");
        return pack_w16(mm_bo, Din, Dout, [&](uint32_t r, uint16_t* t) { tiled_row(t, w.data(), Din, r, tk, tn); return true; });
    };

    // the relative position embedding: the rows the relative keys are projected from
    std::vector<bf16> position_embedding(13 * cfg.Gemma4E_Audio_HIDDEN_SIZE);
    generate_gemma4_audio_rotary_pos_emb(cfg.Gemma4E_Audio_HIDDEN_SIZE, cfg.Gemma4E_Audio_attention_chunk_size,
                                         cfg.Gemma4E_Audio_attention_context_left, cfg.Gemma4E_Audio_attention_context_right,
                                         position_embedding);
    num_positions = (int)(position_embedding.size() / H);

    for(int layer_id =0; layer_id < cfg.Gemma4E_Audio_num_attention_layers; layer_id ++){
        layer_w& L = layers[layer_id];
        const std::string p = "model.audio." + std::to_string(layer_id) + ".";
        {   // q, k, v as one linear of Dout 3 H: their input clips must agree
            buffer<bf16> q, k, v;
            q4nx.load_weights(q, p + "attn_q_proj.weight");
            q4nx.load_weights(k, p + "attn_k_proj.weight");
            q4nx.load_weights(v, p + "attn_v_proj.weight");
            const bf16* qkv[3] = {q.data(), k.data(), v.data()};
            L.qkv = pack_w16(mm_bo, H, 3 * H, [&](uint32_t r, uint16_t* t) { tiled_row(t, qkv[r / H], H, r % H, tk, tn); return true; });
        }
        L.c_q = clip_of(p + "attn_q_proj");
        L.c_k = clip_of(p + "attn_k_proj");
        L.c_v = clip_of(p + "attn_v_proj");
        if (L.c_k.in_lo != L.c_q.in_lo || L.c_k.in_hi != L.c_q.in_hi || L.c_v.in_lo != L.c_q.in_lo || L.c_v.in_hi != L.c_q.in_hi)
            throw std::runtime_error("embedding_gemma2: audio q / k / v input clip ranges differ");
        L.o = pack(p + "attn_out_proj.weight", H, H);
        L.c_o = clip_of(p + "attn_out_proj");
        L.pw1 = pack(p + "conv_pw_1.weight", H, 2 * H);
        L.c_pw1 = clip_of(p + "conv_pw_1");
        L.pw2 = pack(p + "conv_pw_2.weight", H, H);
        L.c_pw2 = clip_of(p + "conv_pw_2");
        for (int f = 0; f < 2; f++) {
            const std::string s = f ? "_1" : "";
            L.up[f] = pack(p + "ffn.up_proj" + s + ".weight", H, I);
            L.c_up[f] = clip_of(p + "ffn.up_proj" + s);
            L.down[f] = pack(p + "ffn.down_proj" + s + ".weight", I, H);
            L.c_down[f] = clip_of(p + "ffn.down_proj" + s);
            q4nx.load_weights(L.ffn_norm[f], p + "ffn_norm" + s + ".weight");
            q4nx.load_weights(L.ffn_post_norm[f], p + "ffn_post_norm" + s + ".weight");
            //NOTE: Optimization in multiple ffn_post_norm_weight with this.Gemma4E_Audio_residual_weight
            for(size_t i = 0; i < L.ffn_post_norm[f].size(); i++){
                L.ffn_post_norm[f][i]  = L.ffn_post_norm[f][i] *  this->Gemma4E_Audio_residual_weight;
            }
        }

        {
            buffer<bf16> k_rel;
            q4nx.load_weights(k_rel, p + "attn_k_proj.rel_weight");
            if (k_rel.size() != (size_t)H * H) throw std::runtime_error("embedding_gemma2: audio relative key weight of unexpected size");
            L.rel_keys.assign((size_t)num_positions * H, bf16(0));
            simd_gemm_abt_bf16(position_embedding.data(), k_rel.data(), L.rel_keys.data(), num_positions, H, H, H, H, H);
        }
        q4nx.load_weights(L.attn_post_norm, p + "attn_post_norm.weight");
        q4nx.load_weights(L.attn_pre_norm, p + "attn_pre_norm.weight");
        q4nx.load_weights(L.conv_dw, p + "conv_dw.weight");
        q4nx.load_weights(L.conv_norm, p + "conv_norm.weight");
        q4nx.load_weights(L.norm_conv, p + "norm_conv.weight");
        q4nx.load_weights(L.norm2, p + "ln2.weight");

        q4nx.load_weights(L.per_dim_scale, p + "pre_dim_scale.weight");
        // Any optimization, multiple per_dim_scale with self.q_scale at load weights
        for(size_t i = 0; i < L.per_dim_scale.size(); i++){
            L.per_dim_scale[i] = L.per_dim_scale[i] * Gemma4E_Audio_q_scale;
        }
        if (L.per_dim_scale.size() != (size_t)Gemma4E_Audio_attention_head_dim || L.conv_dw.size() != (size_t)cfg.Gemma4E_Audio_conv1d_kernel_size * H)
            throw std::runtime_error("embedding_gemma2: audio per-dim scale / depthwise conv of unexpected size");
    }

    // the subsample convolutions as floats, channels last: conv0 [kh][kw][C0], conv1 [ic][kh][kw][C1]
    {
        buffer<bf16> audio_subsample_conv2d_weight_0, audio_subsample_conv2d_norm_weight_0, audio_subsample_conv2d_weight_1,
                     audio_subsample_conv2d_norm_weight_1;
        q4nx.load_weights(audio_subsample_conv2d_weight_0, "model.audio.subsample.conv_layer0.weight");
        q4nx.load_weights(audio_subsample_conv2d_norm_weight_0, "model.audio.subsample.conv_layer0.norm.weight");
        q4nx.load_weights(audio_subsample_conv2d_weight_1, "model.audio.subsample.conv_layer1.weight");
        q4nx.load_weights(audio_subsample_conv2d_norm_weight_1, "model.audio.subsample.conv_layer1.norm.weight");
        const int K = cfg.Gemma4E_Audio_conv2d_kernel_size;
        const int C0 = cfg.Gemma4E_Audio_subsampling_conv_channels_0, C1 = cfg.Gemma4E_Audio_subsampling_conv_channels_1;
        if (audio_subsample_conv2d_weight_0.size() != (size_t)C0 * K * K || audio_subsample_conv2d_weight_1.size() != (size_t)C1 * C0 * K * K ||
            audio_subsample_conv2d_norm_weight_0.size() != (size_t)C0 || audio_subsample_conv2d_norm_weight_1.size() != (size_t)C1)
            throw std::runtime_error("embedding_gemma2: audio subsample weights of unexpected size");
        ss_w0.resize((size_t)K * K * C0);
        for (int c = 0; c < C0; c++)
            for (int k = 0; k < K * K; k++) ss_w0[(size_t)k * C0 + c] = (float)audio_subsample_conv2d_weight_0[(size_t)c * K * K + k];
        ss_w1.resize((size_t)C0 * K * K * C1);
        for (int oc = 0; oc < C1; oc++)
            for (int ic = 0; ic < C0; ic++)
                for (int k = 0; k < K * K; k++)
                    ss_w1[((size_t)ic * K * K + k) * C1 + oc] = (float)audio_subsample_conv2d_weight_1[((size_t)oc * C0 + ic) * K * K + k];
        ss_n0.assign(C0, 0.0f);
        ss_n1.assign(C1, 0.0f);
        for (int c = 0; c < C0; c++) ss_n0[c] = (float)audio_subsample_conv2d_norm_weight_0[c];
        for (int c = 0; c < C1; c++) ss_n1[c] = (float)audio_subsample_conv2d_norm_weight_1[c];
    }
}

namespace {
// a float rounded to bf16: +0x7FFF (the convolutions' store), to nearest even (the bf16 conversion)
inline __m512 round_hu(__m512 v) {
    const __m512i b = _mm512_add_epi32(_mm512_castps_si512(v), _mm512_set1_epi32(0x7FFF));
    return _mm512_castsi512_ps(_mm512_and_si512(b, _mm512_set1_epi32((int)0xFFFF0000u)));
}
inline __m512 round_ne(__m512 v) {
    __m512i b = _mm512_castps_si512(v);
    b = _mm512_add_epi32(b, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), _mm512_and_si512(_mm512_srli_epi32(b, 16), _mm512_set1_epi32(1))));
    return _mm512_castsi512_ps(_mm512_and_si512(b, _mm512_set1_epi32((int)0xFFFF0000u)));
}
// LayerNorm (no bias) over the C channels of x, then ReLU, rounded to nearest even
inline void layernorm_relu(float* x, const float* w, int C, float eps) {
    __m512 s = _mm512_setzero_ps();
    for (int c = 0; c < C; c += 16) s = _mm512_add_ps(s, _mm512_loadu_ps(x + c));
    const float mean = _mm512_reduce_add_ps(s) / C;
    const __m512 m = _mm512_set1_ps(mean);
    s = _mm512_setzero_ps();
    for (int c = 0; c < C; c += 16) {
        const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(x + c), m);
        s = _mm512_fmadd_ps(d, d, s);
    }
    const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(s) / C + eps));
    for (int c = 0; c < C; c += 16) {
        const __m512 y = _mm512_mul_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + c), m), inv), _mm512_loadu_ps(w + c));
        _mm512_storeu_ps(x + c, round_ne(_mm512_max_ps(y, _mm512_setzero_ps())));
    }
}
} // namespace

void EG2_AudioTower::subsample(const eg2_audio_payload_t& p, const std::vector<int>& start, bf16* out, int nt) {
    const int K = cfg.Gemma4E_Audio_conv2d_kernel_size, pad = cfg.Gemma4e_Audio_conv2d_Padding, st = cfg.Gemma4E_Audio_conv2d_Stride;
    const int C0 = cfg.Gemma4E_Audio_subsampling_conv_channels_0, C1 = cfg.Gemma4E_Audio_subsampling_conv_channels_1;
    const int W = p.mel_spectrogram_bins_per_audio[0];
    auto co = [&](int x) { return (x + 2 * pad - K) / st + 1; };
    const int W0 = co(W), W1 = co(W0);
    if (C0 % 16 || C1 % 16 || C0 > 256 || C1 > 64 || (size_t)W1 * C1 != H)
        throw std::runtime_error("embedding_gemma2: unsupported audio subsample shape");
    constexpr int BAND = 4;                    // conv1 rows per task
    constexpr int OW = 4;                      // conv1 columns per accumulator set
    const int R0 = (BAND - 1) * st + K;        // conv0 rows a band reads
    const int WP = W0 + 2 * pad + K;           // a conv0 row: column iw at iw + pad, zero columns around it
    std::vector<int> task0(p.num_audios + 1, 0);
    for (int i = 0; i < p.num_audios; i++) task0[i + 1] = task0[i] + (co(co(p.mel_spectrogram_frames_per_audio[i])) + BAND - 1) / BAND;
    const float eps = 1e-6f;

    #pragma omp parallel num_threads(nt)
    {
        std::vector<float> b0((size_t)R0 * WP * C0, 0.0f);   // the band's conv0 rows, normed: [row][pad + column][C0]
        std::vector<float> y((size_t)OW * C1);
        #pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < task0.back(); t++) {
            const int i = (int)(std::upper_bound(task0.begin(), task0.end(), t) - task0.begin()) - 1;
            const int T = p.mel_spectrogram_frames_per_audio[i], H0 = co(T), H1 = co(H0);
            const bf16* mel = p.mel_spectrograms[i].data();
            const int oh0 = (t - task0[i]) * BAND, oh1 = std::min(H1, oh0 + BAND);
            const int r0 = oh0 * st - pad, nr = (oh1 - oh0 - 1) * st + K;

            // conv0 (one input channel) and its norm, rows r0 .. r0 + nr inside the output
            for (int r = 0; r < nr; r++) {
                const int h0 = r0 + r;
                if (h0 < 0 || h0 >= H0) continue;
                for (int w = 0; w < W0; w++) {
                    __m512 acc[16];
                    for (int v = 0; v < C0 / 16; v++) acc[v] = _mm512_setzero_ps();
                    for (int kh = 0; kh < K; kh++) {
                        const int ih = h0 * st - pad + kh;
                        if (ih < 0 || ih >= T) continue;
                        for (int kw = 0; kw < K; kw++) {
                            const int iw = w * st - pad + kw;
                            const __m512 x = _mm512_set1_ps(iw >= 0 && iw < W ? (float)mel[(size_t)ih * W + iw] : 0.0f);
                            const float* wk = &ss_w0[(size_t)(kh * K + kw) * C0];
                            for (int v = 0; v < C0 / 16; v++) acc[v] = _mm512_fmadd_ps(x, _mm512_loadu_ps(wk + 16 * v), acc[v]);
                        }
                    }
                    float* o = &b0[((size_t)r * WP + pad + w) * C0];
                    for (int v = 0; v < C0 / 16; v++) _mm512_storeu_ps(o + 16 * v, round_hu(acc[v]));
                    layernorm_relu(o, ss_n0.data(), C0, eps);
                }
            }

            // conv1 and its norm, OW output columns at a time, into the projection's input rows
            for (int oh = oh0; oh < oh1; oh++) {
                for (int ow = 0; ow < W1; ow += OW) {
                    const int nb = std::min(OW, W1 - ow);
                    __m512 acc[OW][4];
                    for (int j = 0; j < OW; j++)
                        for (int v = 0; v < C1 / 16; v++) acc[j][v] = _mm512_setzero_ps();
                    for (int ic = 0; ic < C0; ic++) {
                        for (int kh = 0; kh < K; kh++) {
                            const int h0 = oh * st - pad + kh;
                            if (h0 < 0 || h0 >= H0) continue;
                            const float* row = &b0[(size_t)(h0 - r0) * WP * C0 + ic];
                            for (int kw = 0; kw < K; kw++) {
                                const float* wk = &ss_w1[((size_t)(ic * K + kh) * K + kw) * C1];
                                const __m512 w_0 = _mm512_loadu_ps(wk), w_1 = C1 > 16 ? _mm512_loadu_ps(wk + 16) : w_0;
                                for (int j = 0; j < nb; j++) {
                                    const __m512 x = _mm512_set1_ps(row[(size_t)((ow + j) * st + kw) * C0]);   // column (ow + j) st - pad + kw
                                    acc[j][0] = _mm512_fmadd_ps(x, w_0, acc[j][0]);
                                    if (C1 > 16) acc[j][1] = _mm512_fmadd_ps(x, w_1, acc[j][1]);
                                    for (int v = 2; v < C1 / 16; v++) acc[j][v] = _mm512_fmadd_ps(x, _mm512_loadu_ps(wk + 16 * v), acc[j][v]);
                                }
                            }
                        }
                    }
                    bf16* dst = out + (size_t)(start[i] + oh) * H + (size_t)ow * C1;
                    for (int j = 0; j < nb; j++) {
                        float* yj = &y[(size_t)j * C1];
                        for (int v = 0; v < C1 / 16; v++) _mm512_storeu_ps(yj + 16 * v, round_hu(acc[j][v]));
                        layernorm_relu(yj, ss_n1.data(), C1, eps);
                        for (int v = 0; v < C1 / 16; v++)
                            _mm256_storeu_si256((__m256i*)(dst + (size_t)j * C1 + 16 * v),
                                                _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(_mm512_loadu_ps(yj + 16 * v)), 16)));
                    }
                }
            }
        }
    }
}

std::vector<bf16> EG2_AudioTower::encode(const eg2_audio_payload_t& audio_payload){
    eg2_host::stage_timer prof;   // EMBEDDING_GEMMA2_PROFILE=1: per-stage ms of this audio batch

    /*
    // compare the weights
    */

    // now, compare with Gemma4AudioSubSampleConvProjection_hidden_states_before_conv

    // sanity checks, ensure to be the same
    int initial_audio_bins =  audio_payload.mel_spectrogram_bins_per_audio[0];
    for(int i = 1; i < audio_payload.num_audios; i++){
        assert(initial_audio_bins == audio_payload.mel_spectrogram_bins_per_audio[i]);
    }

    // recall the equation for calculation conv2d output as the following
    //H_out = (H_in + 2*padding - K) / stride + 1
    //W_out = (W_in + 2*padding - K) / stride + 1
    auto calc_conv2d_out = [](int h_in, int padding, int k, int stride) -> int {
            return (h_in + 2 * padding - k) / stride + 1;
        };

    // frames after the two stride-2 convolutions, per clip
    const int NA = audio_payload.num_audios, nt = eg2_host::host_threads();
    std::vector<int> seq_len_per_audio(NA), start_seq_len_index_per_audio(NA);
    int seq_len = 0;
    for (int i = 0; i < NA; i++) {
        const int f0 = calc_conv2d_out(audio_payload.mel_spectrogram_frames_per_audio[i], cfg.Gemma4e_Audio_conv2d_Padding,
                                       cfg.Gemma4E_Audio_conv2d_kernel_size, cfg.Gemma4E_Audio_conv2d_Stride);
        seq_len_per_audio[i] = calc_conv2d_out(f0, cfg.Gemma4e_Audio_conv2d_Padding, cfg.Gemma4E_Audio_conv2d_kernel_size,
                                               cfg.Gemma4E_Audio_conv2d_Stride);
        start_seq_len_index_per_audio[i] = seq_len;
        seq_len += seq_len_per_audio[i];
    }
    const int seq_len_padded = round_up_to_multiple(seq_len, seq_len_pad_requirement_for_MM);
    const int n = seq_len;
    const uint32_t Rp = (uint32_t)seq_len_padded;
    if (Rp % eg2_acc16::ROUND_M) throw std::logic_error("embedding_gemma2: audio rows not a multiple of 512");
    io_set& S = io(Rp);
    const size_t OUT = Padded_Gemma4E_Audio_Multimodal_Output_SIZE;

    subsample(audio_payload, start_seq_len_index_per_audio, S.ss_in.data(), nt);
    std::memset(S.ss_in.data() + (size_t)n * H, 0, (size_t)(Rp - n) * H * sizeof(bf16));
    prof.tick("ss_conv");
    S.ss_in.sync_to_device();
    FLM_OVERRIDE(audio_sub_sample_proj, S.ss( S.ss_in, audio_embedding_projection_weight, S.ss_out));
    S.ss_out.sync_from_device();
    prof.tick("ss_proj");


    std::vector<std::vector<int>> audio_sliding_window_attention_mask(audio_payload.num_audios);
    for(int i = 0; i < audio_payload.num_audios; i++){
        create_sliding_window_attention_mask(
            seq_len_per_audio[i],
            cfg.Gemma4E_Audio_attention_context_left-1,
            cfg.Gemma4E_Audio_attention_context_right,
            audio_sliding_window_attention_mask[i]

        );
    }

    // now, convert to block attention mask
    // [batch_Size, num_blocks, chunk_size, context_size]
    std::vector<std::vector<int>> block_attention_mask_per_audio(audio_payload.num_audios);
    std::vector<int> num_blocks_per_audio(audio_payload.num_audios);
    std::vector<int> context_size_per_audio(audio_payload.num_audios);
    for(int i = 0; i < audio_payload.num_audios; i++){
        convert_mask_to_blocked(
            audio_sliding_window_attention_mask[i],
            cfg.Gemma4E_Audio_attention_chunk_size,
            cfg.Gemma4E_Audio_attention_context_left,
            cfg.Gemma4E_Audio_attention_context_right,
            block_attention_mask_per_audio[i],
            num_blocks_per_audio[i], context_size_per_audio[i]
        );
    }

    prof.tick("subsample");
    // The layers. hidden_state is the residual stream (bf16); the host work between the products is a parallel pass
    // per product (and pipeline chunk) over groups of 8 rows (one bfp16 x / y group), rounding to bf16 where the per-op reference rounds
    // (a clip of a bf16 value is exact, so clips fold into the rounding before them).
    using eg2_acc16::x_bytes;
    const int PAD = Gemma4E_Audio_padded_requirement_for_conv1d, DH = Gemma4E_Audio_attention_head_dim;
    const int NL = cfg.Gemma4E_Audio_num_attention_layers;
    const int G = (int)Rp / 8;
    if (mm_rows < Rp) {
        mx = mm_bo.create_bo_buffer<uint8_t>(x_bytes(Rp, H));
        my = mm_bo.create_bo_buffer<uint8_t>(x_bytes(Rp, 3 * H));
        mhid = mm_bo.create_bo_buffer<uint8_t>(x_bytes(Rp, I));
        mm_rows = Rp;
    }
    for (auto* v : {&hidden_state, &qb, &kb, &vb, &ob, &conv_out})
        if (v->size() < (size_t)Rp * H) v->resize((size_t)Rp * H);
    if (conv_in.size() < (size_t)(Rp + NA * PAD) * H) conv_in.resize((size_t)(Rp + NA * PAD) * H);
    // the conv's input: per clip PAD zero rows, then its frames
    for (int a = 0; a < NA; a++)
        memset(conv_in.data() + (size_t)(a * PAD + start_seq_len_index_per_audio[a]) * H, 0, (size_t)PAD * H * sizeof(bf16));
    std::vector<int> audio_of(n);   // the clip of each row
    for (int a = 0; a < NA; a++)
        std::fill_n(audio_of.begin() + start_seq_len_index_per_audio[a], seq_len_per_audio[a], a);
    memcpy(hidden_state.data(), S.ss_out.data(), (size_t)n * H * sizeof(bf16));

    using eg2_host::ld_bf;
    using eg2_host::u16p;
    uint16_t* hs = u16p(hidden_state.data());
    // x clipped to [lo, hi] in place (x bf16: exact)
    auto clip_bf = [](uint16_t* x, uint32_t m, float lo, float hi) {
        const __m512 l = _mm512_set1_ps(lo), h = _mm512_set1_ps(hi);
        for (uint32_t i = 0; i < m; i += 16) st_hu(x + i, _mm512_min_ps(_mm512_max_ps(ld_bf(x + i), l), h));
    };
    // y = bf16(clip(x rms_scale(x) w, lo, hi))
    auto rms_clip = [](uint16_t* y, const uint16_t* x, const uint16_t* w, uint32_t m, float lo, float hi) {
        const __m512 r = _mm512_set1_ps(rms_scale(x, m)), l = _mm512_set1_ps(lo), h = _mm512_set1_ps(hi);
        for (uint32_t i = 0; i < m; i += 16)
            st_hu(y + i, _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_mul_ps(ld_bf(x + i), r), ld_bf(w + i)), l), h));
    };
    // group g of the next product's x from t ([8][H]; its rows from n are zeroed)
    auto pack = [&](int g, uint16_t* t) {
        for (int r = std::max(8 * g, n); r < 8 * g + 8; r++) std::memset(t + (size_t)(r - 8 * g) * H, 0, (size_t)H * 2);
        eg2_acc16::pack_group(mx.data() + x_bytes(8 * g, H), t, H, H);
    };
    // The layers as a host / NPU pipeline over chunks of 512 rows: the NPU runs one chunk's product while the host
    // works on the rows of another. A stage, per chunk: its product done, the host pass over its rows, then its next
    // product queued. The attention and the conv look back only (no right context; the conv is causal), so a chunk
    // needs the rows of the chunks before it, done earlier in the same stage.
    const uint32_t CR = eg2_acc16::ROUND_M;
    std::vector<std::pair<uint32_t, uint32_t>> chunks;   // (first row, rows)
    for (uint32_t r0 = 0; r0 < Rp; r0 += CR) chunks.emplace_back(r0, std::min(CR, Rp - r0));
    using run_t = decltype(mm_bo.create_run(my, mx, layers[0].qkv));
    std::vector<std::vector<run_t>> busy(chunks.size());
    auto launch = [&](size_t c, int kind, auto&... args) {
        busy[c].push_back(mm_app(kind, chunks[c].first, chunks[c].second).create_run(args...));
        busy[c].back().start();
    };
    // host(first row, end of the real rows, groups g0 .. g1 of 8 rows with real rows)
    auto stage = [&](const char* name, auto&& host, auto&& npu) {
        for (size_t c = 0; c < chunks.size(); c++) {
            for (run_t& r : busy[c]) flm::npu::wait_for_completion(r, "embedding_gemma2 audio matmul");
            busy[c].clear();
            const uint32_t r0 = chunks[c].first, re = std::min(r0 + chunks[c].second, (uint32_t)n);
            host(r0, re, (int)r0 / 8, (int)(re + 7) / 8);
            npu(c);
        }
        prof.tick(name);
    };
    // the chunk's y of Dout from my (synced), group g
    auto y_of = [&](uint32_t r0, uint32_t re, uint32_t Dout) {
        my.sync_range_from_device_exact(x_bytes(r0, 3 * H), x_bytes((re + 7) / 8 * 8 - r0, Dout));
        return [this, r0, Dout](int g) { return my.data() + x_bytes(r0, 3 * H) + x_bytes(8 * g - r0, Dout); };
    };
    auto sync_x = [&](uint32_t r0, uint32_t re) { mx.sync_range_to_device_exact(x_bytes(r0, H), x_bytes((re + 7) / 8 * 8 - r0, H)); };

    // An FFN's tail over a chunk (f: the first or second of layer l): h = h + post_norm(clip(down)); after the second,
    // h = norm2(h); then the next product's x: the attention's (q / k / v input clip of attn_pre_norm(h)) after the
    // first, the next layer's first FFN's after the second
    auto ffn_tail = [&](int l, int f, uint32_t r0, uint32_t re, int g0, int g1) {
        layer_w& L = layers[l];
        const auto y = y_of(r0, re, H);
        const clip cd = L.c_down[f];
        const uint16_t* wp = u16p(L.ffn_post_norm[f].data());
        const uint16_t* w2 = f ? u16p(L.norm2.data()) : nullptr;
        const uint16_t* wn = nullptr;
        float lo = 0, hi = 0;
        if (!f) { wn = u16p(L.attn_pre_norm.data()); lo = L.c_q.in_lo; hi = L.c_q.in_hi; }
        else if (l + 1 < NL) { wn = u16p(layers[l + 1].ffn_norm[0].data()); lo = layers[l + 1].c_up[0].in_lo; hi = layers[l + 1].c_up[0].in_hi; }
        #pragma omp parallel num_threads(nt)
        {
            std::vector<uint16_t> t((size_t)8 * H);
            #pragma omp for schedule(static)
            for (int g = g0; g < g1; g++) {
                eg2_acc16::unpack_group(t.data(), H, y(g), H);
                for (int r = 8 * g; r < std::min(8 * g + 8, n); r++) {
                    uint16_t* tr = &t[(size_t)(r - 8 * g) * H];
                    uint16_t* hr = hs + (size_t)r * H;
                    clip_bf(tr, H, cd.out_lo, cd.out_hi);
                    rms_bf(tr, tr, wp, H);
                    add_bf(hr, tr, H);
                    if (w2) rms_bf(hr, hr, w2, H);
                    if (wn) rms_clip(tr, hr, wn, H, lo, hi);
                }
                if (wn) pack(g, t.data());
            }
        }
        if (wn) sync_x(r0, re);
    };

    // the first FFN's x of layer 0 in every group: the groups past the real rows then stay zero, so later passes
    // write only the groups with real rows
    {
        const uint16_t* w = u16p(layers[0].ffn_norm[0].data());
        const clip c = layers[0].c_up[0];
        #pragma omp parallel num_threads(nt)
        {
            std::vector<uint16_t> t((size_t)8 * H);
            #pragma omp for schedule(static)
            for (int g = 0; g < G; g++) {
                for (int r = 8 * g; r < std::min(8 * g + 8, n); r++) rms_clip(&t[(size_t)(r - 8 * g) * H], hs + (size_t)r * H, w, H, c.in_lo, c.in_hi);
                pack(g, t.data());
            }
        }
        mx.sync_range_to_device_exact(0, x_bytes(Rp, H));
        for (size_t c = 0; c < chunks.size(); c++) launch(c, MM_FFN, my, mx, layers[0].up[0], mhid, layers[0].down[0]);
    }
    const float k_scale = (float)bf16(this->Gemma4E_Audio_k_scale);
    for(int layer_id = 0; layer_id < NL; layer_id++){
        layer_w& L = layers[layer_id];
        stage("ffn0", [&](uint32_t r0, uint32_t re, int g0, int g1) { ffn_tail(layer_id, 0, r0, re, g0, g1); },
              [&](size_t c) { launch(c, MM_QKV, my, mx, L.qkv); });

        // q, k, v decoded per real row (clipped, q times the per-dim scale, k times k_scale); the attention of the
        // chunk's rows; o's x = clip(attention)
        stage("qkv_attn", [&](uint32_t r0, uint32_t re, int g0, int g1) {
            const auto y = y_of(r0, re, 3 * H);
            const uint16_t* pds = u16p(L.per_dim_scale.data());
            uint16_t* q = u16p(qb.data());
            uint16_t* k = u16p(kb.data());
            uint16_t* v = u16p(vb.data());
            const __m512 qlo = _mm512_set1_ps(L.c_q.out_lo), qhi = _mm512_set1_ps(L.c_q.out_hi);
            const __m512 klo = _mm512_set1_ps(L.c_k.out_lo), khi = _mm512_set1_ps(L.c_k.out_hi), ks = _mm512_set1_ps(k_scale);
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int g = g0; g < g1; g++) {
                const uint8_t* yg = y(g);
                eg2_acc16::unpack_group(q + (size_t)8 * g * H, H, yg, H);
                eg2_acc16::unpack_group(k + (size_t)8 * g * H, H, yg + (size_t)H * 9, H);
                eg2_acc16::unpack_group(v + (size_t)8 * g * H, H, yg + (size_t)2 * H * 9, H);
                for (int r = 8 * g; r < std::min(8 * g + 8, n); r++) {
                    uint16_t* qr = q + (size_t)r * H;
                    uint16_t* kr = k + (size_t)r * H;
                    for (uint32_t i = 0; i < H; i += 16) {
                        st_hu(qr + i, _mm512_mul_ps(_mm512_min_ps(_mm512_max_ps(ld_bf(qr + i), qlo), qhi), ld_bf(pds + i % DH)));
                        st_hu(kr + i, _mm512_mul_ps(_mm512_min_ps(_mm512_max_ps(ld_bf(kr + i), klo), khi), ks));
                    }
                    clip_bf(v + (size_t)r * H, H, L.c_v.out_lo, L.c_v.out_hi);
                }
            }
            audio_attention(qb.data(), kb.data(), vb.data(), L.rel_keys.data(), block_attention_mask_per_audio, num_blocks_per_audio,
                            seq_len_per_audio, start_seq_len_index_per_audio, ob.data(), cfg.Gemma4E_Audio_attention_chunk_size,
                            cfg.Gemma4E_Audio_attention_context_left, cfg.Gemma4E_Audio_attention_context_right,
                            cfg.Gemma4E_Audio_num_attention_heads, DH, (int)H, num_positions, cfg.Gemma4E_Audio_attention_softcap,
                            -1e9f, nt, (int)r0, (int)re);
            const uint16_t* o = u16p(ob.data());
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint16_t> t((size_t)8 * H);
                #pragma omp for schedule(static)
                for (int g = g0; g < g1; g++) {
                    for (int r = 8 * g; r < std::min(8 * g + 8, n); r++) {
                        uint16_t* tr = &t[(size_t)(r - 8 * g) * H];
                        std::memcpy(tr, o + (size_t)r * H, (size_t)H * 2);
                        clip_bf(tr, H, L.c_o.in_lo, L.c_o.in_hi);
                    }
                    pack(g, t.data());
                }
            }
            sync_x(r0, re);
        }, [&](size_t c) { launch(c, MM_HH, my, mx, L.o); });

        // h = h + attn_post_norm(clip(o)); the conv's pw1 x = clip(conv_norm(h))
        stage("o", [&](uint32_t r0, uint32_t re, int g0, int g1) {
            const auto y = y_of(r0, re, H);
            const uint16_t* wo = u16p(L.attn_post_norm.data());
            const uint16_t* wc = u16p(L.conv_norm.data());
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint16_t> t((size_t)8 * H);
                #pragma omp for schedule(static)
                for (int g = g0; g < g1; g++) {
                    eg2_acc16::unpack_group(t.data(), H, y(g), H);
                    for (int r = 8 * g; r < std::min(8 * g + 8, n); r++) {
                        uint16_t* tr = &t[(size_t)(r - 8 * g) * H];
                        uint16_t* hr = hs + (size_t)r * H;
                        clip_bf(tr, H, L.c_o.out_lo, L.c_o.out_hi);
                        rms_bf(tr, tr, wo, H);
                        add_bf(hr, tr, H);
                        rms_clip(tr, hr, wc, H, L.c_pw1.in_lo, L.c_pw1.in_hi);
                    }
                    pack(g, t.data());
                }
            }
            sync_x(r0, re);
        }, [&](size_t c) { launch(c, MM_PW1, my, mx, L.pw1); });

        // the conv module: pw1's GLU into the conv's input, the depthwise conv of the chunk's rows per clip, then
        // pw2's x = clip(silu(norm_conv(conv)))
        stage("pw1_conv", [&](uint32_t r0, uint32_t re, int g0, int g1) {
            const auto y = y_of(r0, re, 2 * H);
            uint16_t* ci = u16p(conv_in.data());
            const __m512 lo = _mm512_set1_ps(L.c_pw1.out_lo), hi = _mm512_set1_ps(L.c_pw1.out_hi);
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint16_t> ta((size_t)8 * H), tb((size_t)8 * H);
                #pragma omp for schedule(static)
                for (int g = g0; g < g1; g++) {
                    const uint8_t* yg = y(g);
                    eg2_acc16::unpack_group(ta.data(), H, yg, H);
                    eg2_acc16::unpack_group(tb.data(), H, yg + (size_t)H * 9, H);
                    for (int r = 8 * g; r < std::min(8 * g + 8, n); r++) {
                        const uint16_t* a = &ta[(size_t)(r - 8 * g) * H];
                        const uint16_t* b = &tb[(size_t)(r - 8 * g) * H];
                        uint16_t* dst = ci + (size_t)((audio_of[r] + 1) * PAD + r) * H;
                        for (uint32_t i = 0; i < H; i += 16) {
                            const __m512 va = _mm512_min_ps(_mm512_max_ps(ld_bf(a + i), lo), hi);
                            const __m512 vb = _mm512_min_ps(_mm512_max_ps(ld_bf(b + i), lo), hi);
                            st_hu(dst + i, _mm512_mul_ps(va, sigmoid_avx512(vb)));
                        }
                    }
                }
            }
            for (int a = 0; a < NA; a++) {
                const int s = start_seq_len_index_per_audio[a];
                const int lo_r = std::max(s, (int)r0), hi_r = std::min(s + seq_len_per_audio[a], (int)re);
                if (hi_r <= lo_r) continue;
                conv1d_depthwise(cfg.Gemma4E_Audio_conv1d_kernel_size, 1, conv_in.data() + (size_t)(a * PAD + lo_r) * H,
                                 L.conv_dw.data(), conv_out.data() + (size_t)lo_r * H, hi_r - lo_r, (int)H, 0);
            }
            const uint16_t* co = u16p(conv_out.data());
            const uint16_t* wn = u16p(L.norm_conv.data());
            const __m512 plo = _mm512_set1_ps(L.c_pw2.in_lo), phi = _mm512_set1_ps(L.c_pw2.in_hi);
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint16_t> t((size_t)8 * H);
                #pragma omp for schedule(static)
                for (int g = g0; g < g1; g++) {
                    for (int r = 8 * g; r < std::min(8 * g + 8, n); r++) {
                        uint16_t* tr = &t[(size_t)(r - 8 * g) * H];
                        rms_bf(tr, co + (size_t)r * H, wn, H);
                        for (uint32_t i = 0; i < H; i += 16)
                            st_hu(tr + i, _mm512_min_ps(_mm512_max_ps(silu_avx512(ld_bf(tr + i)), plo), phi));
                    }
                    pack(g, t.data());
                }
            }
            sync_x(r0, re);
        }, [&](size_t c) { launch(c, MM_HH, my, mx, L.pw2); });

        // h = h + clip(pw2); the second FFN's x = clip(ffn_norm_1(h))
        stage("pw2", [&](uint32_t r0, uint32_t re, int g0, int g1) {
            const auto y = y_of(r0, re, H);
            const uint16_t* wf = u16p(L.ffn_norm[1].data());
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint16_t> t((size_t)8 * H);
                #pragma omp for schedule(static)
                for (int g = g0; g < g1; g++) {
                    eg2_acc16::unpack_group(t.data(), H, y(g), H);
                    for (int r = 8 * g; r < std::min(8 * g + 8, n); r++) {
                        uint16_t* tr = &t[(size_t)(r - 8 * g) * H];
                        uint16_t* hr = hs + (size_t)r * H;
                        clip_bf(tr, H, L.c_pw2.out_lo, L.c_pw2.out_hi);
                        add_bf(hr, tr, H);
                        rms_clip(tr, hr, wf, H, L.c_up[1].in_lo, L.c_up[1].in_hi);
                    }
                    pack(g, t.data());
                }
            }
            sync_x(r0, re);
        }, [&](size_t c) { launch(c, MM_FFN + 2 * layer_id + 1, my, mx, L.up[1], mhid, L.down[1]); });

        stage("ffn1", [&](uint32_t r0, uint32_t re, int g0, int g1) { ffn_tail(layer_id, 1, r0, re, g0, g1); },
              [&](size_t c) {
                  if (layer_id + 1 < NL) {
                      layer_w& N = layers[layer_id + 1];
                      launch(c, MM_FFN + 2 * (layer_id + 1), my, mx, N.up[0], mhid, N.down[0]);
                  }
              });
    }

    memcpy(S.pre_in.data(), hidden_state.data(), (size_t)n * H * sizeof(bf16));
    memset(S.pre_in.data() + (size_t)n * H, 0, (size_t)(Rp - n) * H * sizeof(bf16));
    S.pre_in.sync_to_device();
    FLM_OVERRIDE(audio_pre_encode_proj, S.pre( S.pre_in, audio_pre_encode_weight, S.pre_out));
    S.pre_out.sync_from_device();

    simd_rms_norm(
        S.pre_out.data(),
        S.lang_in.data(),
        seq_len, cfg.Gemma4E_Audio_Multimodal_Output_SIZE, seq_len_padded, OUT,
        1e-6f
    );
    memset(S.lang_in.data() + (size_t)n * OUT, 0, (size_t)(Rp - n) * OUT * sizeof(bf16));

    S.lang_in.sync_to_device();
    FLM_OVERRIDE(audio_to_language_proj, S.lang(S.lang_in, this->audio_to_language_projection_weight, S.lang_out));
    S.lang_out.sync_from_device();

    prof.tick("out_proj");
    prof.print(audio_payload.num_audios, seq_len);
    this->last_seq_len_per_audio = seq_len_per_audio;
    this->last_start_per_audio = start_seq_len_index_per_audio;
    std::vector<bf16> output(S.lang_out.size());
    memcpy(output.data(), S.lang_out.data(), S.lang_out.size() * sizeof(bf16));
    return output;
}

// the projections' sequences and operands for rows padded rows
EG2_AudioTower::io_set& EG2_AudioTower::io(uint32_t rows) {
    auto it = io_sets.find(rows);
    if (it != io_sets.end()) return it->second;
    io_set& s = io_sets[rows];
    const size_t OUT = Padded_Gemma4E_Audio_Multimodal_Output_SIZE, LANG = cfg.Gemma4E_Audio_language_projection_output_size;
    s.ss = proj_high_precision->create_app();
    s.pre = proj->create_app();
    s.lang = proj->create_app();
    s.ss_in = s.ss.create_bo_buffer<bf16>((size_t)rows * H);
    s.ss_out = s.ss.create_bo_buffer<bf16>((size_t)rows * H);
    s.pre_in = s.pre.create_bo_buffer<bf16>((size_t)rows * H);
    s.pre_out = s.pre.create_bo_buffer<bf16>((size_t)rows * OUT);
    s.lang_in = s.lang.create_bo_buffer<bf16>((size_t)rows * OUT);
    s.lang_out = s.lang.create_bo_buffer<bf16>((size_t)rows * LANG);
    for (auto* b : {&s.ss_in, &s.ss_out, &s.pre_in, &s.pre_out, &s.lang_in, &s.lang_out}) {
        memset(b->data(), 0, b->size() * sizeof(bf16));
        b->sync_to_device();
    }
    generate_mm_sequence<bf16, bf16>(
        *s.ss.seq(),
        rows, H, H,
        MM_tile_M, MM_tile_K, MM_tile_N,
        8,8,8,
        rtp_address, rtp_sync_lock_id,
        MM_ROW_SIZE,MM_COL_SIZE,
        0,0,0,
        IS_B_ROW_MAJOR, ENABLE_AXI4, true,
        false, 0, //no bias, no activation
        0,  -10000.0, 1000000.0, // do not clamp on output
        ENABLE_QKV_REORDER, 0// since we don't need it anymore
    );
    generate_mm_sequence<bf16, bf16>(
        *s.pre.seq(),
        rows, H, OUT,
        MM_tile_M, MM_tile_K, MM_tile_N,
        8,8,8,
        rtp_address, rtp_sync_lock_id,
        MM_ROW_SIZE,MM_COL_SIZE,
        0,0,0,
        IS_B_ROW_MAJOR, ENABLE_AXI4, true,
        true, 0, //bias, no activation
        0,  -10000.0, 1000000.0, // do not clamp on output
        ENABLE_QKV_REORDER, 0// since we don't need it anymore
    );
    generate_mm_sequence<bf16, bf16>(
        *s.lang.seq(),
        rows, OUT, LANG,
        MM_tile_M, MM_tile_K, MM_tile_N,
        8,8,8,
        rtp_address, rtp_sync_lock_id,
        MM_ROW_SIZE,MM_COL_SIZE,
        0,0,0,
        IS_B_ROW_MAJOR, ENABLE_AXI4, true,
        false, 0, //no bias, no activation
        0,  -10000.0, 1000000.0, // do not clamp on output
        ENABLE_QKV_REORDER, 0// since we don't need it anymore
    );
    return s;
}

} // namespace eg2_tower
