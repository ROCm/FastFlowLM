// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include "gemma4_moe_npu_detail.hpp"
#include "metrices.hpp"

gemma4_moe_npu::Impl::Impl(LM_Config config, npu_xclbin_manager *npu_instance, gemma4_moe_npu* parent_ptr, int MAX_L)
    : config(config), npu(npu_instance), parent_ptr(parent_ptr){
    current_context_length = 0;
    checkpoint_context_length = 0;
    is_checkpoint_valid = false;
    is_preload_launched = false;

    this->MAX_L = std::max(MAX_L, 4096);
    // make MAX_L a power of 2
    float log2_MAX_L = std::log2(this->MAX_L);
    if (log2_MAX_L != std::floor(log2_MAX_L)){
        this->MAX_L = 1 << ((int)std::floor(log2_MAX_L) + 1);
    }
    MAX_L = this->MAX_L; // synchronize MAX_L

    try{
        // the model description owns the config parsing and the buffer layout
        desc.build(config);
    }
    catch (std::exception& e){
        header_print_r("ERROR", "Failed to parse model config: " << e.what());
        throw;
    }
    D                 = desc.D;
    D_PAD             = desc.D_PAD;
    vocab_size        = desc.vocab_size;
    vocab_size_padded = desc.vocab_size_padded;
    num_hidden_layers = desc.num_hidden_layers;
    SLIDING_LENGTH    = desc.sliding_window;
    embed_scale       = std::sqrt((float)D);
    layer_types       = desc.layer_types;

    this->sequence = std::make_unique<gemma4_moe_npu_sequence>(desc, MAX_L);

    // the image encoder registers its three xclbins when the vision weights are there
    is_vlm = config.get<bool>("is_vlm", false);
    if (is_vlm){
        image_encoder = std::make_unique<gemma4_moe_vision::Gemma4Moe_ImageEncoder>(this->config, npu);
    }

    layer_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "layer.xclbin"));
    this->global_layer = layer_app_manager->create_app();
    this->swa_layer = layer_app_manager->create_app();
    this->layer_pre_load = layer_app_manager->create_app();

    // filled in by load_weights(), once the per layer RTP values are known
    this->layer_rtp_apps.resize(num_hidden_layers);
    for (int i = 0; i < num_hidden_layers; i++){
        this->layer_rtp_apps[i] = layer_app_manager->create_app();
        npu_sequence* rtp_seq = this->layer_rtp_apps[i].seq();
        rtp_seq->clear_cmds();
        rtp_seq->cmds2seq();
    }

    // with gemma4_moe_decode.switches (built against layer.xclbin and lm_head.xclbin, see gemma4_moe_launch.hpp)
    // lm_head runs in the layer context: two warm switches per token instead of two context switches. Runlists
    // need preemption off; GEMMA4_MOE_DECODE_NO_SWITCH=1 keeps lm_head in its own context.
    if (!npu->is_preemption_enabled() &&
        dll.ensure(layer_app_manager, utils::path_join(config.exec_path, "xclbins", config.model_name, "gemma4_moe_decode.switches"))){
        header_print("gemma4_moe", "decode lm_head shares the layer hardware context (control-packet switches)");
        lm_head_app_manager = layer_app_manager;
    }
    else{
        lm_head_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "lm_head.xclbin"));
    }
    this->lm_head = lm_head_app_manager->create_app();

    this->prefill_overlay = std::make_unique<gemma4_moe_prefill_overlay>(
        npu, utils::path_join(config.exec_path, "xclbins", config.model_name, "prefill_overlay.xclbin"));
    this->prefill_attention = std::make_unique<gemma4_moe_prefill_attention>(this->prefill_overlay.get());

    proj_weights.resize(num_hidden_layers);
    rms_weights.resize(num_hidden_layers);
    rope_rms_weights.resize(num_hidden_layers);
    kv_caches.resize(num_hidden_layers);
    layer_scalar.assign(num_hidden_layers, bf16(1.0f));
    expert_scale.assign(num_hidden_layers, std::vector<float>(desc.num_experts, 1.0f));
    attn_mask.resize(num_hidden_layers);
    for (int i = 0; i < num_hidden_layers; i++) attn_mask[i] = is_global_layer_idx(i);

    this->x = layer_app_manager->create_bo_buffer<bf16>((D_PAD + D + 8191) / 8192 * 8192);
    this->x.memset((bf16)0);
    this->x.sync_to_device();

    for (int layer_idx = 0; layer_idx < num_hidden_layers; layer_idx++){
        gemma4_moe_layer_type_t type = layer_types[layer_idx];
        proj_weights[layer_idx] = layer_app_manager->create_bo_buffer<u8>(desc.get_proj_weights_byte_size(type));
        rms_weights[layer_idx] = layer_app_manager->create_bo_buffer<bf16>(desc.get_rms_elems());
        rope_rms_weights[layer_idx] = layer_app_manager->create_bo_buffer<bf16>(desc.get_rope_rms_elems(type));
        rope_rms_weights[layer_idx].memset((bf16)0);
        kv_caches[layer_idx] = layer_app_manager->create_bo_buffer<bf16>(desc.get_kv_cache_size(type, MAX_L));
        kv_caches[layer_idx].memset((bf16)0);
        kv_caches[layer_idx].sync_to_device();

        DEBUG_BLOCK(2,
        header_print("info", "Buffer sizes for layer " + std::to_string(layer_idx)
                     + ": proj=" + std::to_string(proj_weights[layer_idx].size()) + " B"
                     + ", rms=" + std::to_string(rms_weights[layer_idx].size()) + " bf16"
                     + ", rope_rms=" + std::to_string(rope_rms_weights[layer_idx].size()) + " bf16"
                     + ", kv_cache=" + std::to_string(kv_caches[layer_idx].size()) + " bf16");
        )
    }

    lm_head_weights = lm_head_app_manager->create_bo_buffer<u8>(desc.get_lm_head_w_size());
    logits = lm_head_app_manager->create_bo_buffer<bf16>(vocab_size_padded);
    logits_valid = buffer<bf16>(logits.data(), vocab_size);

    this->embedding = std::make_unique<gemma4_moe_embedding_bf16_mapped>(vocab_size, D);

    this->sequence->gen_lm_head_seq(this->lm_head.seq());
    this->lm_head_run = this->lm_head.create_run(this->logits, this->lm_head_weights, this->x);

    // empty seq for preload xclbin
    npu_sequence* pre_load_seq = this->layer_pre_load.seq();
    pre_load_seq->clear_cmds();
    pre_load_seq->cmds2seq();

    this->clear_context();
}

void gemma4_moe_npu::Impl::_set_rope_rms_weights(int idx){
    for (int t = 0; t < gemma4_moe_total_layer_types; t++){
        const gemma4_moe_layer_type_t type = (gemma4_moe_layer_type_t)t;
        const int _DH = (int)desc.head_dim(type);
        const std::vector<f32>& inv_freq = desc.inv_freq(type);
        std::vector<bf16> table(_DH);
        for (int j = 0; j < _DH / 2; j++){
            table[j] = (bf16)std::cos(inv_freq[j] * idx);
            table[_DH / 2 + j] = (bf16)std::sin(inv_freq[j] * idx);
        }
        for (int i = 0; i < num_hidden_layers; i++){
            if (layer_types[i] != type) continue;
            // [cos DH/2 | sin DH/2 | q_norm | k_norm], see gemma4_moe_desc
            memcpy(this->rope_rms_weights[i].data(), table.data(), _DH * sizeof(bf16));
            this->rope_rms_weights[i].sync_to_device();
        }
    }
}

void gemma4_moe_npu::Impl::set_context_length(int L){
    if (L > (int)this->MAX_L){
        if (this->current_context_length <= (int)this->MAX_L){
            header_print_r("FLM", "Context is full at " + std::to_string(this->MAX_L)
                           + " tokens. Further tokens keep overwriting the newest kv cache"
                           + " row, so the output past this point is not meaningful.");
        }
        L = (int)this->MAX_L;
    }
    this->current_context_length = L;
    this->dirty_rows = std::max(this->dirty_rows, static_cast<size_t>(L) + 1);
    this->sequence->gen_layer_seq(this->global_layer.seq(), L + 1, gemma4_moe_global_layer);
    this->sequence->gen_layer_seq(this->swa_layer.seq(),    L + 1, gemma4_moe_swa_layer);

    if (!this->npu->is_preemption_enabled()){
        this->layers_run = layer_app_manager->create_runlist();
        for (int i = 0; i < num_hidden_layers; i++){
            // this layer's scalar, router layer index and expert scales, then the layer
            this->layers_run.add(this->layer_rtp_apps[i].create_run());
            npu_app& app = is_global_layer_idx(i) ? this->global_layer : this->swa_layer;
            this->layers_run.add(app.create_run(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]));
        }
    }

    this->_set_rope_rms_weights(L);
}

void gemma4_moe_npu::Impl::_run_layers(){
    if (!this->npu->is_preemption_enabled()){
        this->layers_run.execute();
        flm::npu::wait_for_completion(this->layers_run, "layers_run");
        return;
    }
    for (int i = 0; i < num_hidden_layers; i++){
        this->layer_rtp_apps[i]();
        npu_app& app = is_global_layer_idx(i) ? this->global_layer : this->swa_layer;
        app(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]);
        DEBUG_BLOCK(2,
        this->x.sync_from_device();
        header_print("info", "Finished layer " + std::to_string(i));
        buffer<bf16> valid_x = buffer<bf16>(this->x.data(), D);
        utils::print_matrix(valid_x, 256);
        )
    }
}

buffer<bf16> gemma4_moe_npu::Impl::forward(int ids){
    this->_drain_preload();

    _process_embedding(ids);
    _run_layers();
    DEBUG_BLOCK(2,
    header_print("info", "Finished executing all layers for the current token:" + std::to_string(ids));
    this->x.sync_from_device();
    buffer<bf16> valid_x = buffer<bf16>(this->x.data(), D);
    utils::print_matrix(valid_x, D);
    )

    this->_lm_head_start();
    this->set_context_length(this->current_context_length + 1);
    this->_lm_head_wait();
    this->logits.sync_from_device();

    this->_keep_layer_resident();
    return this->logits_valid;
}

void gemma4_moe_npu::Impl::_lm_head_start(){
#if !defined(FLM_USE_HRX)
    if (dll.ready){
        // lm_head's arguments never change: the window is built once and executed every token
        if (!this->lm_head_window){
            std::vector<gemma4_moe_launch::hop> hops(1);
            hops[0].to = "layer_then_lm";
            hops[0].runs.push_back(this->lm_head.create_run(this->logits, this->lm_head_weights, this->x));
            this->lm_head_window = dll.build(layer_app_manager, hops, "lm_then_layer");
        }
        this->lm_head_window.execute();
        return;
    }
#endif
    this->lm_head_run.start();
}

void gemma4_moe_npu::Impl::_lm_head_wait(){
#if !defined(FLM_USE_HRX)
    if (dll.ready){
        flm::npu::wait_for_completion(this->lm_head_window, "lm_head_window");
        return;
    }
#endif
    flm::npu::wait_for_completion(this->lm_head_run, "lm_head_run");
}

void gemma4_moe_npu::Impl::_keep_layer_resident(){
    if (dll.ready) return;   // the window ended in the layer
    this->pre_load_run = this->layer_pre_load.create_run();
    this->pre_load_run.start();
    is_preload_launched = true;
}

buffer<bf16> gemma4_moe_npu::Impl::prefill(std::vector<int>& ids, void* payload){
    // the preload run of the previous token is still resident; reassigning
    // pre_load_run on the way out would destroy it mid flight
    this->_drain_preload();
    // GEMMA4_MOE_PREFILL_MV=1: replay the decode layers token by token (for comparisons)
    static const bool prefill_with_mv = std::getenv("GEMMA4_MOE_PREFILL_MV") != nullptr;
    if (prefill_with_mv){
        return this->_prefill_with_mv(ids, payload);
    }
    return this->_prefill_batched(ids, payload);
}

/// @brief Prefill in chunks of up to GEMMA4_MOE_PREFILL_CHUNK (2048) tokens, each through
///        all layers at once; the K/V rows land in the decode caches.
/// @return the logits of the last token
namespace {
/// tokens per forward() of the batched prefill (GEMMA4_MOE_PREFILL_CHUNK)
int prefill_chunk(){
    static const int chunk = [] {
        const char* env = std::getenv("GEMMA4_MOE_PREFILL_CHUNK");
        const int v = env ? std::atoi(env) : 0;
        return v > 0 ? v : 2048;
    }();
    return chunk;
}
}  // namespace

gemma4_moe_prefill_context& gemma4_moe_npu::Impl::_prefill_context(){
    if (!this->prefill_ctx){
        this->prefill_ctx = std::make_unique<gemma4_moe_prefill_context>(desc);
        this->prefill_ctx->set_overlay(this->prefill_overlay.get());
        this->prefill_ctx->set_attention(this->prefill_attention.get());
    }
    return *this->prefill_ctx;
}

void gemma4_moe_npu::Impl::_prewarm(){
    const char* env = std::getenv("GEMMA4_MOE_PREWARM");
    if ((env && std::atoi(env) == 0) || std::getenv("GEMMA4_MOE_PREFILL_MV")) return;
    this->_prefill_context().prewarm(std::min<int>(prefill_chunk(), (int)this->MAX_L));
    // a short prompt through every layer: each layer's first run on the prefill
    // xclbins costs more than the next ones (~0.7 s over a 2K prompt); the caller
    // clears the context it leaves
    std::vector<int> ids(std::min<int>(64, (int)this->MAX_L));
    for (size_t i = 0; i < ids.size(); i++) ids[i] = 1000 + (int)i * 37;
    this->_prefill_batched(ids);
}

std::vector<bf16> gemma4_moe_npu::Impl::_encode_images(const std::vector<int>& ids, void* payload){
    if (payload == nullptr) return {};
    const gemma4e_multi_modal_payload_t* mm = static_cast<const gemma4e_multi_modal_payload_t*>(payload);
    if (mm->audio_payload.num_audios > 0){
        throw std::runtime_error("gemma4_moe: audio input is not supported by this model");
    }
    const gemma4e_image_payload_t& img = mm->image_payload;
    if (img.num_images == 0) return {};
    if (!is_vlm || !image_encoder){
        throw std::runtime_error("gemma4_moe: the prompt has images but the vision model is not loaded");
    }
    if (img.num_soft_tokens_per_image.size() < img.num_images){
        throw std::runtime_error("gemma4_moe: image payload has fewer soft token counts than images");
    }
    size_t want = 0;
    for (unsigned i = 0; i < img.num_images; i++) want += img.num_soft_tokens_per_image[i];
    const size_t have = (size_t)std::count(ids.begin(), ids.end(), image_token_id);
    if (have != want){
        throw std::runtime_error("gemma4_moe: " + std::to_string(have) + " image tokens in the prompt for "
                                 + std::to_string(want) + " image soft tokens");
    }
    if (image_encoder->out_dim() != D){
        throw std::runtime_error("gemma4_moe: vision output size " + std::to_string(image_encoder->out_dim())
                                 + " != hidden size " + std::to_string(D));
    }
    std::vector<bf16> rows = image_encoder->encode(img);
    // FLM_GEMMA4_MOE_VISION_DUMP=<file>: write the encoder output (bf16 [tokens][D]) and its timing (tools)
    static const char* dump = std::getenv("FLM_GEMMA4_MOE_VISION_DUMP");
    if (dump != nullptr && dump[0] != '\0'){
        FILE* f = std::fopen(dump, "wb");
        if (f != nullptr){
            std::fwrite(rows.data(), sizeof(bf16), rows.size(), f);
            std::fclose(f);
        }
        const gemma4_moe_vision::encode_times& t = image_encoder->last_times();
        std::fprintf(stderr, "vision_ms,%.1f,tokens,%zu,prep,%.1f,patch,%.1f,layers,%.1f,npu_wait,%.1f,pool_proj,%.1f\n",
                     t.total, want, t.prep, t.patch, t.layers, t.npu_wait, t.pool_proj);
    }
    return rows;
}

buffer<bf16> gemma4_moe_npu::Impl::_prefill_batched(std::vector<int>& ids, void* payload){
    const int L_in = (int)ids.size();
    const int* tokens = ids.data();
    if (L_in == 0){
        header_print("warning", "Prefill received an empty token list, keeping the previous logits");
        return this->logits_valid;
    }
    if ((uint32_t)(this->current_context_length + L_in) > (uint32_t)this->MAX_L){
        throw std::runtime_error("Prefilling " + std::to_string(L_in) + " tokens at context length "
                                 + std::to_string(this->current_context_length)
                                 + " exceeds the maximum context length of " + std::to_string(this->MAX_L));
    }
    const int chunk = prefill_chunk();
    // the image soft tokens' rows in prompt order, encoded before the prefill xclbins take the array
    const std::vector<bf16> image_rows = this->_encode_images(ids, payload);
    const bf16* image_row = image_rows.data();
    int image_block = -1;  // block of the current image run (bidirectional within it on the sliding layers)
    gemma4_moe_prefill_context& ctx = this->_prefill_context();
    // decode ran on the layer xclbin since the last prefill: the overlay configures the array again
    this->prefill_overlay->invalidate();
    std::vector<gemma4_moe_layer_buffers> layers(num_hidden_layers);
    for (int i = 0; i < num_hidden_layers; i++){
        layers[i] = {&this->proj_weights[i], &this->rms_weights[i], &this->rope_rms_weights[i],
                     &this->kv_caches[i], (float)this->layer_scalar[i], &this->expert_scale[i]};
    }

    this->embedding->prefetch(tokens, (size_t)L_in);
    std::vector<bf16> xs;
    int pos = this->current_context_length;

    std::vector<int> blk;
    for (int c0 = 0; c0 < L_in; ){
        int Lc = std::min(chunk, L_in - c0);
        if (!image_rows.empty()){
            // an image block never spans two chunks: end the chunk before a cut run of image
            // tokens, or (a run longer than the chunk) extend the chunk to the end of the run
            int end = c0 + Lc;
            if (end < L_in && tokens[end] == image_token_id && tokens[end - 1] == image_token_id){
                int s = end;
                while (s > c0 && tokens[s - 1] == image_token_id) s--;
                if (s > c0){
                    end = s;
                } else {
                    while (end < L_in && tokens[end] == image_token_id) end++;
                }
            }
            Lc = end - c0;
        }
        xs.resize((size_t)Lc * D);
        blk.assign(Lc, -1);
        bool has_image = false;
        for (int i = 0; i < Lc; i++){
            const int t = tokens[c0 + i];
            bf16* dst = xs.data() + (size_t)i * D;
            if (!image_rows.empty() && t == image_token_id){
                // image soft tokens enter unscaled (masked_scatter of the vision embeddings)
                if (c0 + i == 0 || tokens[c0 + i - 1] != image_token_id) image_block++;
                memcpy(dst, image_row, (size_t)D * sizeof(bf16));
                image_row += D;
                blk[i] = image_block;
                has_image = true;
                continue;
            }
            vdtype e = this->embedding->forward(t);
            for (int d = 0; d < D; d++){
                dst[d] = bf16((float)e[d] * embed_scale);
            }
        }
        ctx.forward(xs.data(), Lc, pos, layers, (uint32_t)this->MAX_L, has_image ? blk.data() : nullptr);
        pos += Lc;
        c0 += Lc;
    }

    // the last token's hidden state into x for the lm head; x[D, D_PAD) stays zero
    memcpy(this->x.data(), xs.data() + (xs.size() - D), D * sizeof(bf16));
    memset(this->x.data() + D, 0, (D_PAD - D) * sizeof(bf16));
    this->x.sync_to_device();
    this->_lm_head_start();
    this->set_context_length(pos);
    this->_lm_head_wait();
    this->logits.sync_from_device();

    this->_keep_layer_resident();
    return this->logits_valid;
}

/// @brief Prefill by replaying the decoding graph one token at a time.
/// @param ids the prompt tokens to append to the current context
/// @return the logits of the last token
buffer<bf16> gemma4_moe_npu::Impl::_prefill_with_mv(std::vector<int>& ids, void* payload){
    if (payload != nullptr){
        const gemma4e_multi_modal_payload_t* mm = static_cast<const gemma4e_multi_modal_payload_t*>(payload);
        if (mm->image_payload.num_images > 0 || mm->audio_payload.num_audios > 0){
            throw std::runtime_error("gemma4_moe: GEMMA4_MOE_PREFILL_MV does not take images");
        }
    }
    const int L_in = (int)ids.size();
    const int* tokens = ids.data();

    DEBUG_BLOCK(1,
    header_print("info", "Entering prefill with MV, input length: " + std::to_string(L_in)
                 + ", context length: " + std::to_string(this->current_context_length));
    )
    if (L_in == 0){
        header_print("warning", "Prefill received an empty token list, keeping the previous logits");
        return this->logits_valid;
    }
    if ((uint32_t)(this->current_context_length + L_in) > (uint32_t)this->MAX_L){
        throw std::runtime_error("Prefilling " + std::to_string(L_in) + " tokens at context length "
                                 + std::to_string(this->current_context_length)
                                 + " exceeds the maximum context length of " + std::to_string(this->MAX_L));
    }

    this->embedding->prefetch(tokens, (size_t)L_in);
    for (int i = 0; i < L_in; i++){
        this->_process_embedding(tokens[i]);
        this->_run_layers();
        // the last token's hidden state stays in x for the lm head
        if (i + 1 < L_in){
            this->set_context_length(this->current_context_length + 1);
        }
    }

    this->_lm_head_start();
    this->set_context_length(this->current_context_length + 1);
    this->_lm_head_wait();
    this->logits.sync_from_device();

    this->_keep_layer_resident();
    return this->logits_valid;
}

size_t gemma4_moe_npu::Impl::_kv_cache_row(int layer_idx, int idx) const {
    return is_global_layer_idx(layer_idx) ? (size_t)idx : (size_t)(idx % SLIDING_LENGTH);
}

buffer<bf16> gemma4_moe_npu::Impl::get_k_cache(int layer_idx, int idx){
    const size_t _DK = desc.k_dim(layer_types[layer_idx]);
    this->kv_caches[layer_idx].sync_from_device();
    buffer<bf16> k_cache(_DK);
    if (is_global_layer_idx(layer_idx)) {
        gemma4_moe_kvbfp::unpack_token(
            this->kv_caches[layer_idx].data(), (uint32_t)this->MAX_L,
            desc.num_kv_heads, desc.DH, (size_t)idx, k_cache.data(), nullptr);
        return k_cache;
    }
    const size_t offset = this->_kv_cache_row(layer_idx, idx) * _DK;
    memcpy(static_cast<void*>(k_cache.data()), static_cast<void*>(this->kv_caches[layer_idx].data() + offset), _DK * sizeof(bf16));
    return k_cache;
}

buffer<bf16> gemma4_moe_npu::Impl::get_v_cache(int layer_idx, int idx){
    const size_t _DK = desc.k_dim(layer_types[layer_idx]);
    this->kv_caches[layer_idx].sync_from_device();
    buffer<bf16> v_cache(_DK);
    if (is_global_layer_idx(layer_idx)) {
        gemma4_moe_kvbfp::unpack_token(
            this->kv_caches[layer_idx].data(), (uint32_t)this->MAX_L,
            desc.num_kv_heads, desc.DH, (size_t)idx, nullptr, v_cache.data());
        return v_cache;
    }
    // the V half starts at the midpoint of the layer's cache
    bf16* v_cache_ptr = this->kv_caches[layer_idx].data() + this->kv_caches[layer_idx].size() / 2;
    const size_t offset = this->_kv_cache_row(layer_idx, idx) * _DK;
    memcpy(static_cast<void*>(v_cache.data()), static_cast<void*>(v_cache_ptr + offset), _DK * sizeof(bf16));
    return v_cache;
}

void gemma4_moe_npu::Impl::clear_context(){
    this->set_context_length(0);
    for (int i = 0; i < num_hidden_layers; i++){
        this->kv_caches[i].sync_from_device();
        memset(this->kv_caches[i].data(), 0, this->kv_caches[i].size() * sizeof(bf16));
        this->kv_caches[i].sync_to_device();
    }
    this->dirty_rows = 0;
}

kv_row_layout gemma4_moe_npu::Impl::kv_layout() const{
    kv_row_layout l;
    l.DK = desc.DK; l.DV = desc.DK; l.striped = false;
    l.v_offset = static_cast<size_t>(MAX_L) * desc.DK; // a global layer holds K rows, then V rows
    return l;
}

std::unique_ptr<hybrid_engine_state> gemma4_moe_npu::Impl::new_state(){
    size_t ring_bytes = 0, global_layers = 0;
    for (size_t i = 0; i < kv_caches.size(); i++){
        if (attn_mask[i]) global_layers++;
        else ring_bytes += kv_caches[i].size() * sizeof(bf16);
    }
    return gemma4_moe_kvbfp::state_new(global_layers, desc.num_kv_heads, ring_bytes);
}

int gemma4_moe_npu::Impl::read_state(hybrid_engine_state& state, int kv_from){
    header_print_r("FLM", "Reading state at context length " + std::to_string(this->current_context_length) + ", K/V rows from " + std::to_string(kv_from));
    const int length = gemma4_moe_kvbfp::state_read(state, this->kv_caches, (uint32_t)this->MAX_L, desc.num_kv_heads, this->current_context_length, kv_from, attn_mask);
    if (length < 0) return -1;
    for (size_t i = 0; i < kv_caches.size(); i++){
        if (attn_mask[i]) continue;
        this->kv_caches[i].sync_from_device();
        state.state[i] = buffer<bf16>(this->kv_caches[i].size());
        memcpy(static_cast<void*>(state.state[i].data()), static_cast<void*>(this->kv_caches[i].data()), this->kv_caches[i].size() * sizeof(bf16));
    }
    return length;
}

int gemma4_moe_npu::Impl::write_state_kv(const hybrid_engine_state& state){
    return gemma4_moe_kvbfp::state_write_kv(state, this->kv_caches, (uint32_t)this->MAX_L, desc.num_kv_heads, attn_mask);
}

int gemma4_moe_npu::Impl::write_state(const hybrid_engine_state& state){
    // check the rings before anything is written
    bool ok = state.state.size() == this->kv_caches.size();
    for (size_t i = 0; ok && i < kv_caches.size(); i++){
        if (!attn_mask[i] && state.state[i].size() != this->kv_caches[i].size()) ok = false;
    }
    const int length = ok ? gemma4_moe_kvbfp::state_write_kv(state, this->kv_caches, (uint32_t)this->MAX_L, desc.num_kv_heads, attn_mask) : -1;
    if (length < 0){
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(length));
    for (size_t i = 0; i < kv_caches.size(); i++){
        if (attn_mask[i]) continue;
        this->kv_caches[i].sync_from_device();
        memcpy(static_cast<void*>(this->kv_caches[i].data()), static_cast<const void*>(state.state[i].data()), this->kv_caches[i].size() * sizeof(bf16));
        this->kv_caches[i].sync_to_device();
    }
    // rows past the length hold what the requests since the state was read left there: put back the zeros of a fresh engine
    const size_t dirty_end = std::min(this->dirty_rows, static_cast<size_t>(this->MAX_L));
    for (size_t i = 0; i < kv_caches.size(); i++){
        if (attn_mask[i]) {
            gemma4_moe_kvbfp::zero_range(this->kv_caches[i], (uint32_t)this->MAX_L, desc.num_kv_heads, static_cast<size_t>(length), dirty_end);
        }
    }
    this->dirty_rows = static_cast<size_t>(length);
    this->set_context_length(length);
    return length;
}

int gemma4_moe_npu::Impl::get_current_context_length(){
    return this->current_context_length;
}

void gemma4_moe_npu::Impl::update_max_length(uint32_t MAX_L){
    // round to a power of two like the constructor: keeps MAX_L a whole number of L_CHUNKs
    if (MAX_L > 0){
        float log2_MAX_L = std::log2(MAX_L);
        if (log2_MAX_L != std::floor(log2_MAX_L)){
            MAX_L = 1u << ((uint32_t)std::floor(log2_MAX_L) + 1);
        }
    }
    if (MAX_L <= (uint32_t)this->MAX_L){
        header_print("FLM", "New length is shorter than the current length, no need to update!");
        return;
    }
    const size_t old_rows = (size_t)this->MAX_L;
    this->MAX_L = MAX_L;
    this->sequence->set_max_length(MAX_L);

    // Global kvbfp buffers are head-major [num_kv_heads][max_blocks(MAX_L) * BLOCK_BF16]:
    // growing MAX_L changes the head stride, so migrate the live blocks per head.
    const size_t rows_in_use = std::min((size_t)this->current_context_length, old_rows);
    const size_t copy_bytes = gemma4_moe_kvbfp::max_blocks((uint32_t)rows_in_use) * gemma4_moe_kvbfp::BLOCK_BYTES;
    const size_t old_hbytes = gemma4_moe_kvbfp::head_stride_bytes((uint32_t)old_rows);
    const size_t new_hbytes = gemma4_moe_kvbfp::head_stride_bytes(MAX_L);
    buffer<bf16> kv_cache_temp;
    for (int i = 0; i < num_hidden_layers; i++){
        if (!is_global_layer_idx(i)) continue;
        this->kv_caches[i].sync_from_device();
        const size_t old_size = this->kv_caches[i].size();
        if (kv_cache_temp.size() < old_size){
            kv_cache_temp = buffer<bf16>(old_size);
        }
        memcpy(static_cast<void*>(kv_cache_temp.data()), static_cast<void*>(this->kv_caches[i].data()), old_size * sizeof(bf16));
        this->kv_caches[i] = layer_app_manager->create_bo_buffer<bf16>(desc.get_kv_cache_size(layer_types[i], MAX_L));
        this->kv_caches[i].memset((bf16)0);
        if (copy_bytes > 0) {
            const uint8_t* src_base = reinterpret_cast<const uint8_t*>(kv_cache_temp.data());
            uint8_t* dst_base = reinterpret_cast<uint8_t*>(this->kv_caches[i].data());
            for (uint32_t h = 0; h < desc.num_kv_heads; h++) {
                memcpy(dst_base + h * new_hbytes, src_base + h * old_hbytes, copy_bytes);
            }
        }
        this->kv_caches[i].sync_to_device();
    }

    is_checkpoint_valid = false; //!< the checkpoint was taken against the old layout
    this->set_context_length(this->current_context_length); // regenerate the sequences
}

void gemma4_moe_npu::Impl::load_weights(Q4NX& q4nx){
    // model.embed_tokens.weight is bf16 in the checkpoint; init_weights appends ".weight"
    this->embedding->init_weights(q4nx, utils::path_join(config.model_path, "model.q4nx"), "model.embed_tokens");

    for (int layer_idx = 0; layer_idx < num_hidden_layers; layer_idx++){
        DEBUG_BLOCK(2,
        header_print("info", "Loading weights for layer " + std::to_string(layer_idx)
                     + (is_global_layer_idx(layer_idx) ? " (global)" : " (sliding)"));
        )
        desc.load_layer_weights(layer_idx, q4nx, this->proj_weights[layer_idx], this->rms_weights[layer_idx],
                                this->rope_rms_weights[layer_idx], this->layer_scalar[layer_idx],
                                this->expert_scale[layer_idx]);
        // the router keeps each layer's expert base address: the proj BOs never move after this
        this->proj_weights[layer_idx].sync_to_device();
        this->rms_weights[layer_idx].sync_to_device();
        this->rope_rms_weights[layer_idx].sync_to_device();
        this->sequence->gen_layer_rtp_seq(this->layer_rtp_apps[layer_idx].seq(), layer_idx,
                                          this->layer_scalar[layer_idx], this->expert_scale[layer_idx]);
    }

    // the final norm sits behind the padded hidden state in x
    desc.load_final_norm(q4nx, this->x.data() + D_PAD);
    this->x.sync_to_device();
    desc.load_lm_head_weights(q4nx, this->lm_head_weights);
    this->lm_head_weights.sync_to_device();

    DEBUG_BLOCK(1,
    header_print("info", "Finished loading all layer weights");
    )
    if (is_vlm){
        SafeTensors vision_weights(config.get<std::string>("vision_model_weight", ""));
        this->image_encoder->init_weights(vision_weights);
    }
    this->_prewarm();
    this->clear_context();
}

int gemma4_moe_npu::Impl::checkpoint(){
    if (!is_checkpoint_valid){
        _allocate_checkpoint_buffers();
    }
    header_print_r("FLM", "Creating checkpoint at context length " + std::to_string(this->current_context_length));
    checkpoint_context_length = this->current_context_length;
    for (int i = 0; i < num_hidden_layers; i++){
        if (!is_global_layer_idx(i)){
            this->kv_caches[i].sync_from_device();
            memcpy(this->kv_checkpoint[i].data(), this->kv_caches[i].data(), this->kv_caches[i].size() * sizeof(bf16));
        }
    }
    is_checkpoint_valid = true;
    return this->checkpoint_context_length;
}

int gemma4_moe_npu::Impl::restore(){
    if (!is_checkpoint_valid){
        header_print("FLM", "No valid checkpoint found, cannot restore context!");
        return -1;
    }
    header_print_r("FLM", "Restoring checkpoint at context length " + std::to_string(checkpoint_context_length));
    this->current_context_length = checkpoint_context_length;
    set_context_length(this->current_context_length);
    for (int i = 0; i < num_hidden_layers; i++){
        if (!is_global_layer_idx(i)){
            this->kv_caches[i].sync_from_device();
            memcpy(this->kv_caches[i].data(), this->kv_checkpoint[i].data(), this->kv_caches[i].size() * sizeof(bf16));
            this->kv_caches[i].sync_to_device();
        }
        else {
            gemma4_moe_kvbfp::zero_range(this->kv_caches[i], (uint32_t)this->MAX_L, desc.num_kv_heads,
                                         static_cast<size_t>(current_context_length), static_cast<size_t>(this->MAX_L));
        }
    }
    return this->current_context_length;
}

void gemma4_moe_npu::Impl::_allocate_checkpoint_buffers(){
    this->kv_checkpoint.clear();
    this->kv_checkpoint.resize(num_hidden_layers);
    for (int i = 0; i < num_hidden_layers; i++){
        if (!is_global_layer_idx(i)){
            this->kv_checkpoint[i] = buffer<bf16>(this->kv_caches[i].size());
        }
    }
    is_checkpoint_valid = false;
}

gemma4_moe_npu::Impl::~Impl(){
    // a preload run may still be in flight; it must complete before the objects it
    // references are torn down. Destruction must not throw.
    try{
        this->_drain_preload();
    }
    catch (const std::exception& e){
        header_print("FLM", std::string("Failed to wait for the pending preload run: ") + e.what());
    }
}

void gemma4_moe_npu::Impl::_drain_preload(){
    if (!is_preload_launched){
        return;
    }
    is_preload_launched = false;
    flm::npu::wait_for_completion(this->pre_load_run, "pre_load_run");
}

// ===============================================
// Externals for gemma4_moe_npu
// ===============================================
gemma4_moe_npu::gemma4_moe_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L){
    this->_impl = new Impl(config, npu_instance, this, MAX_L);
}

buffer<bf16> gemma4_moe_npu::forward(int ids){
    // the lm_head window is a warm switch (gemma4_moe_launch.hpp): the array to this process for the token
    gemma4_moe_array_lock array(this->_impl->dll.ready);
    return this->_impl->forward(ids);
}

buffer<bf16> gemma4_moe_npu::prefill(std::vector<int>& ids, void* payload){
    // a prefill ends in the lm_head window too
    gemma4_moe_array_lock array(this->_impl->dll.ready);
    try {
        return this->_impl->prefill(ids, payload);
    }
    catch (const std::runtime_error& e) {
        header_print("FLM", e.what());
        throw;
    }
}

void gemma4_moe_npu::set_context_length(int L){
    (void)L;
    std::cout << "Setting context length is not supported for gemma4_moe_npu!" << std::endl;
}

void gemma4_moe_npu::load_weights(Q4NX& q4nx){
    this->_impl->load_weights(q4nx);
}

void gemma4_moe_npu::update_max_length(uint32_t MAX_L){
    this->_impl->update_max_length(MAX_L);
}

void gemma4_moe_npu::clear_context(){
    this->_impl->clear_context();
}

int gemma4_moe_npu::checkpoint(){
    return this->_impl->checkpoint();
}

int gemma4_moe_npu::restore(){
    return this->_impl->restore();
}

std::unique_ptr<hybrid_engine_state> gemma4_moe_npu::new_state(){
    return this->_impl->new_state();
}

int gemma4_moe_npu::read_state(hybrid_engine_state& state, int kv_from){
    return this->_impl->read_state(state, kv_from);
}

int gemma4_moe_npu::write_state(const hybrid_engine_state& state){
    return this->_impl->write_state(state);
}

int gemma4_moe_npu::write_state_kv(const hybrid_engine_state& state){
    return this->_impl->write_state_kv(state);
}

extern "C" const flm_state_api* gemma4_moe_npu_state_api(void* engine){
    return hybrid_state_api<gemma4_moe_npu>(engine);
}

buffer<bf16> gemma4_moe_npu::get_k_cache(int layer_idx, int idx){
    return this->_impl->get_k_cache(layer_idx, idx);
}

buffer<bf16> gemma4_moe_npu::get_v_cache(int layer_idx, int idx){
    return this->_impl->get_v_cache(layer_idx, idx);
}

int gemma4_moe_npu::get_current_context_length(){
    return this->_impl->get_current_context_length();
}

gemma4_moe_npu::~gemma4_moe_npu(){
    delete this->_impl;
}
