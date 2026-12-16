// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "flm_override.hpp"
#include "eg2_audio.hpp"

#include <map>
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

npu_app& EG2_AudioTower::mm_app(int kind, uint32_t rows) {
    using namespace eg2_acc16;
    auto it = mm_apps.find({kind, rows});
    if (it != mm_apps.end()) return it->second;
    npu_app& a = mm_apps.emplace(std::make_pair(kind, rows), mm->create_app()).first->second;
    switch (kind) {
        case MM_QKV: gen_mm(a.seq(), rows, H, 3 * H, 0, 0, 6); break;
        case MM_HH:  gen_mm(a.seq(), rows, H, H, 0, 0, 6); break;
        case MM_PW1: gen_mm(a.seq(), rows, H, 2 * H, 0, 0, 6); break;
        default: {
            // up, its output clip, SiLU and down's input clip into the hidden channels (arg 3), then down (weights
            // arg 4) reading them
            const int l = (kind - MM_FFN) / 2, f = (kind - MM_FFN) % 2;
            const float b[4] = {layers[l].c_up[f].out_lo, layers[l].c_up[f].out_hi, layers[l].c_down[f].in_lo, layers[l].c_down[f].in_hi};
            uint32_t round = 0;
            mm_begin(a.seq(), H, 7, b);
            mm_body(a.seq(), round, rows, H, I, 0, 0, 7, 0, 0, 0, {3, 1, 2});
            mm_next(a.seq(), round, I, 6);
            mm_body(a.seq(), round, rows, I, H, 0, 0, 6, 0, 0, 0, {0, 3, 4});
            mm_end(a.seq());
            break;
        }
    }
    return a;
}

void EG2_AudioTower::init_weights(SafeTensors &q4nx){

    q4nx.load_weights(this->audio_subsample_conv2d_weight_0,"model.audio.subsample.conv_layer0.weight");
    q4nx.load_weights(this->audio_subsample_conv2d_norm_weight_0,"model.audio.subsample.conv_layer0.norm.weight");
    q4nx.load_weights(this->audio_subsample_conv2d_weight_1,"model.audio.subsample.conv_layer1.weight");
    q4nx.load_weights(this->audio_subsample_conv2d_norm_weight_1,"model.audio.subsample.conv_layer1.norm.weight");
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

    std::vector<std::vector<bf16>> subSample_conv_layer_0_res( audio_payload.num_audios);
    //does the first SubSample convlution operation
    int audio_bin_after_conv = calc_conv2d_out(
        initial_audio_bins, cfg.Gemma4e_Audio_conv2d_Padding,
        cfg.Gemma4E_Audio_conv2d_kernel_size, cfg.Gemma4E_Audio_conv2d_Stride
    );
    std::vector<int> audio_frames_after_conv2d_0(audio_payload.num_audios);

    {

        for(int i = 0; i <audio_payload.num_audios; i++){
            audio_frames_after_conv2d_0[i] = calc_conv2d_out(
                audio_payload.mel_spectrogram_frames_per_audio[i], cfg.Gemma4e_Audio_conv2d_Padding,
                cfg.Gemma4E_Audio_conv2d_kernel_size, cfg.Gemma4E_Audio_conv2d_Stride
            );
            std::vector<bf16> conv_out(
                (size_t)cfg.Gemma4E_Audio_subsampling_conv_channels_0 * audio_frames_after_conv2d_0[i] * audio_bin_after_conv
            );
            simd_conv2d(
                audio_payload.mel_spectrograms[i].data(),
                this->audio_subsample_conv2d_weight_0.data(),
                conv_out.data(),
                1,
                audio_payload.mel_spectrogram_frames_per_audio[i], audio_payload.mel_spectrogram_bins_per_audio[i],
                cfg.Gemma4E_Audio_subsampling_conv_channels_0,
                cfg.Gemma4E_Audio_conv2d_kernel_size,
                cfg.Gemma4E_Audio_conv2d_Stride,
                cfg.Gemma4e_Audio_conv2d_Padding

            );
            // scalar_conv2d(
            //     audio_payload.mel_spectrograms[i].data(),
            //     this->audio_subsample_conv2d_weight_0.data(),
            //     conv_out.data(),
            //     1,
            //     audio_payload.mel_spectrogram_frames_per_audio[i], audio_payload.mel_spectrogram_bins_per_audio[i],
            //     cfg.Gemma4E_Audio_subsampling_conv_channels_0,
            //     cfg.Gemma4E_Audio_conv2d_kernel_size,
            //     cfg.Gemma4E_Audio_conv2d_Stride,
            //     cfg.Gemma4e_Audio_conv2d_Padding
            // );
            subSample_conv_layer_0_res[i] = std::move(conv_out);
        }

        /*

        */

    prof.tick("ss_c0");
    // now, perform the reorder with layernorm
    // Python reference does: act(norm(hidden_states.permute(0,2,3,1)).permute(0,3,1,2))
    // Instead of permuting NCHW→NHWC, norming, permuting back, we apply LayerNorm
    // directly over the channel dimension (stride = H*W) in NCHW layout, then ReLU.

        for(int i = 0; i < audio_payload.num_audios; i++){
            int H = audio_frames_after_conv2d_0[i];
            int W = audio_bin_after_conv;
            int HW = H * W;
            bf16* data = subSample_conv_layer_0_res[i].data();

            // LayerNorm over C channels at each (h,w), then ReLU, all in NCHW layout
            layernorm_relu_nchw(data, this->audio_subsample_conv2d_norm_weight_0.data(),
            cfg.Gemma4E_Audio_subsampling_conv_channels_0,HW, 1e-6f);
        }

    }

    //subSample_conv_layer_0_res is [num_audio, cfg.Gemma4E_Audio_subsampling_conv_channels_0,
    //    audio_frames_after_conv2d_0[i], audio_bin_after_conv ]

    // now, the second subSample_conv_layer_1
    int audio_bin_after_conv_1 = calc_conv2d_out(
        audio_bin_after_conv, cfg.Gemma4e_Audio_conv2d_Padding,
        cfg.Gemma4E_Audio_conv2d_kernel_size, cfg.Gemma4E_Audio_conv2d_Stride
    );
    prof.tick("ss_conv0");
    std::vector<int> audio_frames_after_conv2d_1( audio_payload.num_audios);
    std::vector<std::vector<bf16>> subSample_conv_layer_1_res( audio_payload.num_audios);
    {

        for(int i = 0; i < audio_payload.num_audios; i++){
            audio_frames_after_conv2d_1[i] = calc_conv2d_out(
                audio_frames_after_conv2d_0[i], cfg.Gemma4e_Audio_conv2d_Padding,
                cfg.Gemma4E_Audio_conv2d_kernel_size, cfg.Gemma4E_Audio_conv2d_Stride
            );

            std::vector<bf16> conv_out(
                (size_t)cfg.Gemma4E_Audio_subsampling_conv_channels_1 * audio_frames_after_conv2d_1[i] * audio_bin_after_conv_1
            );
            simd_conv2d(
                subSample_conv_layer_0_res[i].data(),
                this->audio_subsample_conv2d_weight_1.data(),
                conv_out.data(),
                cfg.Gemma4E_Audio_subsampling_conv_channels_0,
                audio_frames_after_conv2d_0[i], audio_bin_after_conv,
                cfg.Gemma4E_Audio_subsampling_conv_channels_1,
                cfg.Gemma4E_Audio_conv2d_kernel_size,
                cfg.Gemma4E_Audio_conv2d_Stride,
                cfg.Gemma4e_Audio_conv2d_Padding
            );

            // scalar_conv2d(
            //     subSample_conv_layer_0_res[i].data(),
            //     this->audio_subsample_conv2d_weight_1.data(),
            //     conv_out.data(),
            //     cfg.Gemma4E_Audio_subsampling_conv_channels_0,
            //     audio_frames_after_conv2d_0[i], audio_bin_after_conv,
            //     cfg.Gemma4E_Audio_subsampling_conv_channels_1,
            //     cfg.Gemma4E_Audio_conv2d_kernel_size,
            //     cfg.Gemma4E_Audio_conv2d_Stride,
            //     cfg.Gemma4e_Audio_conv2d_Padding
            // );
            subSample_conv_layer_1_res[i] = std::move(conv_out);
        }

        for(int i = 0; i < audio_payload.num_audios; i++){
            int H = audio_frames_after_conv2d_1[i];
            int W = audio_bin_after_conv_1;
            int HW = H * W;
            bf16* data = subSample_conv_layer_1_res[i].data();

            // LayerNorm over C channels at each (h,w), then ReLU, all in NCHW layout
            layernorm_relu_nchw(data, this->audio_subsample_conv2d_norm_weight_1.data(),
            cfg.Gemma4E_Audio_subsampling_conv_channels_1,HW, 1e-6f);
        }
    }

    // now, subSample_conv_layer_1_res is shape of [ num_audio, cfg.Gemma4E_Audio_subsampling_conv_channels_1, audio_frames_after_conv2d_1[i], audio_bin_after_conv_1 ]

    // reorder subSample_conv_layer_1_res.permute(0, 2, 3, 1).contiguous().reshape(batch_size, seq_len, -1)
    // aka seq_len = audio_frames_after_conv2d_1[i]
    // the hidden_Size is   audio_bin_after_conv_1 *cfg.Gemma4E_Audio_subsampling_conv_channels_1
    // the reorder output to audio_embedding_projection_input, which is [num_audio, seq_len_per_audio, Padded_Gemma4E_Audio_Multimodal_Output_SIZE  ]
    // NOTE: Padded_Gemma4E_Audio_Multimodal_Output_SIZE>= audio_bin_after_conv_1*cfg.Gemma4E_Audio_subsampling_conv_channels_1 == Gemma4E_Audio_HIDDEN_SIZE

    prof.tick("ss_conv1");
    std::vector<int> seq_len_per_audio(audio_payload.num_audios);
    std::vector<int> start_seq_len_index_per_audio(audio_payload.num_audios);
    int seq_len = 0;
    int seq_len_of_last_audio = 0;

    for(int i = 0; i < audio_payload.num_audios; i++){
        seq_len_per_audio[i] = audio_frames_after_conv2d_1[i] ;

        seq_len += seq_len_per_audio[i];
        seq_len_of_last_audio = seq_len_per_audio[i];

        start_seq_len_index_per_audio[i] = seq_len - seq_len_per_audio[i];
    }
    int seq_len_padded = 0;

    //TODO: FIXME: padding for conv1d

    seq_len_padded = round_up_to_multiple(seq_len, seq_len_pad_requirement_for_MM);

    assert(cfg.Gemma4E_Audio_Multimodal_Output_SIZE % MM_tile_K == 0);
    assert(cfg.Gemma4E_Audio_Multimodal_Output_SIZE % MM_tile_N == 0);
    assert(cfg.Gemma4E_Audio_HIDDEN_SIZE  == audio_bin_after_conv_1*cfg.Gemma4E_Audio_subsampling_conv_channels_1);
    assert(cfg.Gemma4E_Audio_subsampling_conv_channels_0/4 * cfg.Gemma4E_Audio_subsampling_conv_channels_1 ==
    cfg.Gemma4E_Audio_HIDDEN_SIZE);

    prof.tick("ss_misc");
    const int n = seq_len;
    const uint32_t Rp = (uint32_t)seq_len_padded;
    if (Rp % eg2_acc16::ROUND_M) throw std::logic_error("embedding_gemma2: audio rows not a multiple of 512");
    io_set& S = io(Rp);
    const size_t OUT = Padded_Gemma4E_Audio_Multimodal_Output_SIZE;

    memset(S.ss_in.data(), 0, S.ss_in.size() * sizeof(bf16));

    // reorder of subSample_conv_layer_1_res.permute(0, 2, 3, 1).contiguous().reshape(batch_size, seq_len, -1)
    for(int i = 0; i < audio_payload.num_audios; i++){

        for(int  h = 0; h < audio_frames_after_conv2d_1[i]; h++){
            for(int w = 0; w < audio_bin_after_conv_1; w++){
                for(int c = 0; c < cfg.Gemma4E_Audio_subsampling_conv_channels_1; c++){
                    size_t input_index = c* audio_frames_after_conv2d_1[i]* audio_bin_after_conv_1 + h* audio_bin_after_conv_1 + w;

                    size_t output_index =  start_seq_len_index_per_audio[i] * this->Padded_GEMMA4E_Audio_HIDDEN_SIZE +  h* this->Padded_GEMMA4E_Audio_HIDDEN_SIZE\
                        + w* cfg.Gemma4E_Audio_subsampling_conv_channels_1 + c;
                    S.ss_in[output_index] = subSample_conv_layer_1_res[i][input_index];
                }
            }
        }
    }
    // subSample_conv_layer_1_res is now shape of [ seq_len_per_audio[i], Padded_GEMMA4E_Audio_HIDDEN_SIZE ]

    prof.tick("ss_reorder");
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
    // The layers. hidden_state is the residual stream (bf16); the host work between the products is one parallel pass
    // per product over groups of 8 rows (one bfp16 x / y group), rounding to bf16 where the per-op reference rounds
    // (a clip of a bf16 value is exact, so clips fold into the rounding before them).
    using eg2_acc16::x_bytes;
    const int NA = audio_payload.num_audios, PAD = Gemma4E_Audio_padded_requirement_for_conv1d, DH = Gemma4E_Audio_attention_head_dim;
    const int NL = cfg.Gemma4E_Audio_num_attention_layers;
    const uint32_t n8 = (uint32_t)round_up_to_multiple(n, 8);
    const int G = (int)Rp / 8, G8 = (int)n8 / 8;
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

    const int nt = eg2_host::host_threads();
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
    auto mm_run = [](npu_app& a, auto& y, auto& x, auto& w) {
        auto run = a.create_run(y, x, w);
        run.start();
        flm::npu::wait_for_completion(run, "embedding_gemma2 audio matmul");
    };
    // An FFN of layer l (f: the first or second), x already packed: the product, then h = h + post_norm(clip(down));
    // after the second, h = norm2(h); then the next product's x: the attention's (q / k / v input clip of
    // attn_pre_norm(h)) after the first, the next layer's first FFN's after the second
    auto ffn = [&](int l, int f) {
        layer_w& L = layers[l];
        prof.tick("host");
        {
            auto run = mm_app(MM_FFN + 2 * l + f, Rp).create_run(my, mx, L.up[f], mhid, L.down[f]);
            run.start();
            flm::npu::wait_for_completion(run, "embedding_gemma2 audio ffn");
        }
        prof.tick("npu_ffn");
        my.sync_range_from_device_exact(0, x_bytes(n8, H));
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
            for (int g = 0; g < G8; g++) {
                eg2_acc16::unpack_group(t.data(), H, my.data() + x_bytes(8 * g, H), H);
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
        if (wn) mx.sync_range_to_device_exact(0, x_bytes(n8, H));
    };

    // the first FFN's x of layer 0 in every group: the groups from G8 then stay zero, so later products write only
    // the groups below G8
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
    }
    const float k_scale = (float)bf16(this->Gemma4E_Audio_k_scale);
    for(int layer_id = 0; layer_id < NL; layer_id++){
        layer_w& L = layers[layer_id];
        ffn(layer_id, 0);

        // q, k, v: one product, decoded per real row: clipped, q times the per-dim scale, k times k_scale
        prof.tick("host");
        mm_run(mm_app(MM_QKV, Rp), my, mx, L.qkv);
        prof.tick("npu_qkv");
        my.sync_range_from_device_exact(0, x_bytes(n8, 3 * H));
        {
            const uint16_t* pds = u16p(L.per_dim_scale.data());
            uint16_t* q = u16p(qb.data());
            uint16_t* k = u16p(kb.data());
            uint16_t* v = u16p(vb.data());
            const __m512 qlo = _mm512_set1_ps(L.c_q.out_lo), qhi = _mm512_set1_ps(L.c_q.out_hi);
            const __m512 klo = _mm512_set1_ps(L.c_k.out_lo), khi = _mm512_set1_ps(L.c_k.out_hi), ks = _mm512_set1_ps(k_scale);
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int g = 0; g < G8; g++) {
                const uint8_t* y = my.data() + x_bytes(8 * g, 3 * H);
                eg2_acc16::unpack_group(q + (size_t)8 * g * H, H, y, H);
                eg2_acc16::unpack_group(k + (size_t)8 * g * H, H, y + (size_t)H * 9, H);
                eg2_acc16::unpack_group(v + (size_t)8 * g * H, H, y + (size_t)2 * H * 9, H);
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
        }
        prof.tick("host");

        audio_attention(qb.data(), kb.data(), vb.data(), L.rel_keys.data(), block_attention_mask_per_audio, num_blocks_per_audio,
                        seq_len_per_audio, start_seq_len_index_per_audio, ob.data(), cfg.Gemma4E_Audio_attention_chunk_size,
                        cfg.Gemma4E_Audio_attention_context_left, cfg.Gemma4E_Audio_attention_context_right,
                        cfg.Gemma4E_Audio_num_attention_heads, DH, (int)H, num_positions, cfg.Gemma4E_Audio_attention_softcap,
                        -1e9f, nt);
        prof.tick("attn_cpu");

        // o: x = clip(attention); then h = h + attn_post_norm(clip(o)) and the conv's pw1 x = clip(conv_norm(h))
        {
            const uint16_t* o = u16p(ob.data());
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint16_t> t((size_t)8 * H);
                #pragma omp for schedule(static)
                for (int g = 0; g < G8; g++) {
                    for (int r = 8 * g; r < std::min(8 * g + 8, n); r++) {
                        uint16_t* tr = &t[(size_t)(r - 8 * g) * H];
                        std::memcpy(tr, o + (size_t)r * H, (size_t)H * 2);
                        clip_bf(tr, H, L.c_o.in_lo, L.c_o.in_hi);
                    }
                    pack(g, t.data());
                }
            }
            mx.sync_range_to_device_exact(0, x_bytes(n8, H));
        }
        prof.tick("host");
        mm_run(mm_app(MM_HH, Rp), my, mx, L.o);
        prof.tick("npu_o");
        my.sync_range_from_device_exact(0, x_bytes(n8, H));
        {
            const uint16_t* wo = u16p(L.attn_post_norm.data());
            const uint16_t* wc = u16p(L.conv_norm.data());
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint16_t> t((size_t)8 * H);
                #pragma omp for schedule(static)
                for (int g = 0; g < G8; g++) {
                    eg2_acc16::unpack_group(t.data(), H, my.data() + x_bytes(8 * g, H), H);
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
            mx.sync_range_to_device_exact(0, x_bytes(n8, H));
        }

        // the conv module: pw1 (H -> 2 H), its GLU into the conv's input, the depthwise conv per clip
        prof.tick("host");
        mm_run(mm_app(MM_PW1, Rp), my, mx, L.pw1);
        prof.tick("npu_pw1");
        my.sync_range_from_device_exact(0, x_bytes(n8, 2 * H));
        {
            uint16_t* ci = u16p(conv_in.data());
            const __m512 lo = _mm512_set1_ps(L.c_pw1.out_lo), hi = _mm512_set1_ps(L.c_pw1.out_hi);
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint16_t> ta((size_t)8 * H), tb((size_t)8 * H);
                #pragma omp for schedule(static)
                for (int g = 0; g < G8; g++) {
                    const uint8_t* y = my.data() + x_bytes(8 * g, 2 * H);
                    eg2_acc16::unpack_group(ta.data(), H, y, H);
                    eg2_acc16::unpack_group(tb.data(), H, y + (size_t)H * 9, H);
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
        }
        for (int a = 0; a < NA; a++) {
            const int s = start_seq_len_index_per_audio[a];
            conv1d_depthwise(cfg.Gemma4E_Audio_conv1d_kernel_size, cfg.Gemma4E_Audio_conv1d_stride,
                             conv_in.data() + (size_t)(a * PAD + s) * H, L.conv_dw.data(),
                             conv_out.data() + (size_t)s * H, seq_len_per_audio[a], (int)H, 0);
        }
        prof.tick("conv_cpu");
        // pw2's x = clip(silu(norm_conv(conv)))
        {
            const uint16_t* co = u16p(conv_out.data());
            const uint16_t* wn = u16p(L.norm_conv.data());
            const __m512 lo = _mm512_set1_ps(L.c_pw2.in_lo), hi = _mm512_set1_ps(L.c_pw2.in_hi);
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint16_t> t((size_t)8 * H);
                #pragma omp for schedule(static)
                for (int g = 0; g < G8; g++) {
                    for (int r = 8 * g; r < std::min(8 * g + 8, n); r++) {
                        uint16_t* tr = &t[(size_t)(r - 8 * g) * H];
                        rms_bf(tr, co + (size_t)r * H, wn, H);
                        for (uint32_t i = 0; i < H; i += 16)
                            st_hu(tr + i, _mm512_min_ps(_mm512_max_ps(silu_avx512(ld_bf(tr + i)), lo), hi));
                    }
                    pack(g, t.data());
                }
            }
            mx.sync_range_to_device_exact(0, x_bytes(n8, H));
        }
        prof.tick("host");
        mm_run(mm_app(MM_HH, Rp), my, mx, L.pw2);
        prof.tick("npu_pw2");
        my.sync_range_from_device_exact(0, x_bytes(n8, H));
        // h = h + clip(pw2); the second FFN's x = clip(ffn_norm_1(h))
        {
            const uint16_t* wf = u16p(L.ffn_norm[1].data());
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint16_t> t((size_t)8 * H);
                #pragma omp for schedule(static)
                for (int g = 0; g < G8; g++) {
                    eg2_acc16::unpack_group(t.data(), H, my.data() + x_bytes(8 * g, H), H);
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
            mx.sync_range_to_device_exact(0, x_bytes(n8, H));
        }

        ffn(layer_id, 1);
    }

    prof.tick("host");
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
