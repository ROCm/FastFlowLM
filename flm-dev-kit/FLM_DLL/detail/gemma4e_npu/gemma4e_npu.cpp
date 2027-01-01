// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "gemma4e_prof.hpp"
#include <omp.h>
#include "flm_override.hpp"
#include "gemma4e_npu_detail.hpp"
#include "metrices.hpp"
#include "utils/error_measure.hpp"
#include "mmRuntimeSequence.hpp"

gemma4e_npu::Impl::Impl(LM_Config config, npu_xclbin_manager *npu_instance, gemma4e_npu* parent_ptr, int MAX_L )
    : config(config), npu(npu_instance), parent_ptr(parent_ptr){
    FLM_OVERRIDE(engine_init, (void)0, this->npu, this->config);
    is_vlm = config.get<bool>("is_vlm", false);
    is_audio = config.get<bool>("is_audio", false);

    current_context_length = 0;

    this->MAX_L = std::max(MAX_L, 4096);
    // make MAX_L a power of 2
    float log2_MAX_L = std::log2(this->MAX_L);
    if (log2_MAX_L != std::floor(log2_MAX_L)){
        this->MAX_L = 1 << ((int)std::floor(log2_MAX_L) + 1);
    }
    MAX_L = this->MAX_L; // synchronize MAX_L
    is_preload_launched = false;


    try{
        this->desc.build(this->config);

        D                       = desc.D;
        vocab_size              = desc.vocab_size;
        vocab_size_padded       = desc.vocab_size_padded;
        DH                      = desc.DH;
        DQ                      = desc.DQ;
        DK                      = desc.DK;
        DV                      = desc.DV;
        SWA_DH                  = desc.SWA_DH;
        SWA_DQ                  = desc.SWA_DQ;
        SWA_DK                  = desc.SWA_DK;
        SWA_DV                  = desc.SWA_DV;
        num_hidden_layers       = desc.num_hidden_layers;
        SLIDING_LENGTH          = desc.SLIDING_LENGTH;
        PLI_D                   = desc.PLI_D;
        num_kv_shared_layers    = desc.num_kv_shared_layers;
        final_logit_softcapping = desc.final_logit_softcapping;
        non_skip_layers         = desc.non_skip_layers;
        INTERMEDIATE_SIZE       = desc.INTERMEDIATE_SIZE;
        enable_double_wide_mlp  = desc.enable_double_wide_mlp;
        global_layer_period     = desc.global_layer_period;
        layer_types             = desc.layer_types;

        if (this->is_global_layer_idx(non_skip_layers - 1)){
            last_global_kv_cache_layer_idx = non_skip_layers - 1;
            last_swa_kv_cache_layer_idx = non_skip_layers - 2;
        }
        else {
            last_swa_kv_cache_layer_idx = non_skip_layers - 1;
            last_global_kv_cache_layer_idx = (last_swa_kv_cache_layer_idx / global_layer_period) * global_layer_period - 1;
        }
        DEBUG_BLOCK(1,
        header_print_g("info", "Gemma4e NPU config:");
        std::cout << "\tD: " << D << std::endl;
        std::cout << "\tPLI_D: " << PLI_D << std::endl;
        std::cout << "\tDH: " << DH << std::endl;
        std::cout << "\tDQ: " << DQ << std::endl;
        std::cout << "\tDK: " << DK << std::endl;
        std::cout << "\tDV: " << DV << std::endl;
        std::cout << "\tSWA_DH: " << SWA_DH << std::endl;
        std::cout << "\tSWA_DQ: " << SWA_DQ << std::endl;
        std::cout << "\tSWA_DK: " << SWA_DK << std::endl;
        std::cout << "\tSWA_DV: " << SWA_DV << std::endl;
        std::cout << "\tSLIDING_LENGTH: " << SLIDING_LENGTH << std::endl;
        std::cout << "\tINTERMEDIATE_SIZE: " << INTERMEDIATE_SIZE << std::endl;
        std::cout << "\tFINAL_LOGIT_SOFTCAPPING: " << final_logit_softcapping << std::endl;
        std::cout << "\tvocab_size: " << vocab_size << " (" << vocab_size_padded << " padded)" << std::endl;
        std::cout << "\tnum_hidden_layers: " << num_hidden_layers << std::endl;
        std::cout << "\tnum_kv_shared_layers: " << num_kv_shared_layers << std::endl;
        std::cout << "\tnon_skip_layers: " << non_skip_layers << std::endl;
        std::cout << "\tglobal_layer_period: " << global_layer_period << std::endl;
        std::cout << "\tlast_swa_kv_cache_layer_idx: " << last_swa_kv_cache_layer_idx << std::endl;
        std::cout << "\tlast_global_kv_cache_layer_idx: " << last_global_kv_cache_layer_idx << std::endl;

        )
        DEBUG_BLOCK(2,
        std::cout << "\tlayer_types: \n";
        for (int i = 0; i < num_hidden_layers; i++){
            std::string type_str;
            switch (layer_types[i]){
                case e_gemma4e_swa_layer:
                    type_str = "SWA";
                    break;
                case e_gemma4e_global_layer:
                    type_str = "Global";
                    break;
                case e_gemma4e_swa_layer_skip:
                    type_str = "SWA_Skip";
                    break;
                case e_gemma4e_global_layer_skip:
                    type_str = "Global_Skip";
                    break;
                default:
                    type_str = "Unknown";
            }
            std::cout << "\t\t layer " << i << ": " << type_str << " " << std::endl;
        }
        std::cout << std::endl;
        )
    }
    catch (std::exception& e){
        header_print_r("ERROR", "Failed to parse model config: " << e.what());
        throw e;
    }

    gemma4e_seq_gen_parameters_t seq_gen_params = {
        .D = D,
        .DH = DH,
        .DQ = DQ,
        .DK = DK,
        .DV = DV,
        .SWA_DH = SWA_DH,
        .SWA_DQ = SWA_DQ,
        .SWA_DK = SWA_DK,
        .SWA_DV = SWA_DV,
        .PLI_D = PLI_D,
        .INTERMEDIATE_SIZE = INTERMEDIATE_SIZE,
        .NUM_ATTENTION_HEADS = (int)config.get("num_attention_heads"),
        .NUM_KEY_VALUE_HEADS = (int)config.get("num_key_value_heads"),
        .SLIDING_WINDOW_SIZE = SLIDING_LENGTH,
        .VOCAB_SIZE_PADDED = vocab_size_padded,
        .enable_double_wide_mlp = enable_double_wide_mlp
    };
    this->sequence = std::make_unique<gemma4e_npu_sequence>(seq_gen_params, MAX_L);
    // Every sequence below addresses weights through the descriptors, so bind the
    // description before generating any of them.
    this->sequence->set_desc(&this->desc);

    DEBUG_BLOCK(1,
        header_print_g("info", "VLM Enabled: " << (is_vlm ? "Yes" : "No"));
        header_print_g("info", "Audio Model Enabled: " << (is_audio ? "Yes" : "No"));
    );

    if (is_vlm){
        this->gemma4e_image_encoder = std::make_unique<Gemma4e_ImageEncoder>(config, npu, this->parent_ptr);
    }
    if(is_audio){
        this->gemma4e_audio_encoder = std::make_unique<Gemma4e_AudioEncoder>(config, npu, this->parent_ptr);
    }
    // NOTE: order matter. The per layer input apps live on the image encoder's
    // manager and must be created before layer.xclbin is registered, so this block
    // is built here and handed to the prefill context at the end of the ctor.
    std::unique_ptr<gemma4e_pli_prefill_context> pli_block =
        std::make_unique<gemma4e_pli_prefill_context>(&this->desc, nullptr, this->gemma4e_image_encoder.get());
    layer_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "layer.xclbin"));

    this->global_layer = layer_app_manager->create_app();
    this->swa_layer = layer_app_manager->create_app();
    this->global_skip_layer = layer_app_manager->create_app();
    this->swa_skip_layer = layer_app_manager->create_app();
    this->layer_pre_load = layer_app_manager->create_app();

    if (!this->npu->is_preemption_enabled()){
        this->layers_run = layer_app_manager->create_runlist();
    }

#if !defined(FLM_USE_HRX)
    if (!this->npu->is_preemption_enabled() &&
        dec_sw.ensure(layer_app_manager, utils::path_join(config.exec_path, "xclbins", config.model_name, "gemma4e_decode.switches"))){
        header_print("gemma4e", "decode lm_head shares the layer hardware context (control-packet switches)");
        lm_head_app_manager = layer_app_manager;
    }
    else{
        lm_head_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "lm_head.xclbin"));
    }
#else
    lm_head_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "lm_head.xclbin"));
#endif
    this->lm_head = lm_head_app_manager->create_app();

    // allocate all buffers
    rms_weights.resize(num_hidden_layers);
    proj_weights.resize(num_hidden_layers);
    pli_gate_up_weights.resize(num_hidden_layers);
    kv_caches.resize(non_skip_layers); // only allocate kv_cache for non-skip layers
    attn_mask.resize(non_skip_layers);
    for (int i = 0; i < non_skip_layers; i++) attn_mask[i] = is_global_layer_idx(i);
    rope_rms_weights.resize(num_hidden_layers);
    layer_scale = buffer<float>(num_hidden_layers);

    this->x = layer_app_manager->create_bo_buffer<bf16>((3 * D + 8191) / 8192 * 8192); // Iterative Hidden States (D) + Final RMS NORM (D) + INITIAL EMBEDDING (D)

    for (int layer_idx = 0; layer_idx < num_hidden_layers; layer_idx++){
        gemma4e_layer_type_t type = layer_types[layer_idx];
        size_t proj_buffer_size = desc.get_proj_weights_byte_size(type);
        proj_weights[layer_idx] = layer_app_manager->create_bo_buffer<u8>(proj_buffer_size); // allocate 32MB for each layer, which is enough for current model scale. For larger model scale, we may need to dynamically load weights
        this->proj_weights[layer_idx].memset((uint8_t)0);
        this->proj_weights[layer_idx].sync_to_device();
        this->pli_gate_up_weights[layer_idx] = npu->create_bo_buffer<bf16>(PLI_D * D * 2); // gate and up projection weights for per layer input, which will be added to the input of each layer after the first layer
        DEBUG_BLOCK(2,
        header_print("info", "Buffer sizes (in bytes): proj_weights=" + std::to_string(proj_weights[layer_idx].size()));
        )
    }

    for (int layer_idx = 0; layer_idx < num_hidden_layers; layer_idx++){
        rms_weights[layer_idx] = layer_app_manager->create_bo_buffer<bf16>(desc.get_rms_elems(layer_types[layer_idx])); // input_layer_norm (D) + post_attn_layer_norm (D) + pre_ffn_layer_norm (D) + post_ffn_layer_norm (D) for each layer from host.
    }
    for (int layer_idx = 0; layer_idx < num_hidden_layers; layer_idx++){
        gemma4e_layer_type_t type = layer_types[layer_idx];
        rope_rms_weights[layer_idx] = layer_app_manager->create_bo_buffer<bf16>(desc.get_rope_rms_elems(type)); // COS/SIN (_DH) + Q_NORM (_DH) + K_NORM (_DH) + PLI_EMBED (PLI_D) + PLI_NORM (PLI_D) + POST_PLI_NORM (D) + layer_scale
    }

    for (int layer_idx = 0; layer_idx < non_skip_layers; layer_idx++){
        gemma4e_layer_type_t type = layer_types[layer_idx];
        kv_caches[layer_idx] = layer_app_manager->create_bo_buffer<bf16>(desc.get_kv_cache_size(type, MAX_L));
        kv_caches[layer_idx].memset((bf16)0);
        kv_caches[layer_idx].sync_to_device();
        DEBUG_BLOCK(2,
        header_print("info", "Buffer sizes (in bytes): kv_cache for layer " + std::to_string(layer_idx) + " = " + std::to_string(kv_caches[layer_idx].size()));
        )
    }
    is_checkpoint_valid = false; // checkpoint is not valid until we load kv cache to device after resizing buffers
    pli_down_weights = layer_app_manager->create_bo_buffer<bf16>((size_t)num_hidden_layers * PLI_D * D); // down projection weights for per layer input, which will be added to the input of each layer after the first layer

    lm_head_weights = lm_head_app_manager->create_bo_buffer<u8>(desc.get_lm_head_w_size());
    logits = lm_head_app_manager->create_bo_buffer<bf16>(vocab_size_padded);
    logits_valid = buffer<bf16>(logits.data(), vocab_size);

    this->embedding = std::make_unique<embedding_q8_0>(vocab_size, D);
    this->pli_embedding = std::make_unique<embedding_q8_0>(vocab_size, PLI_D * num_hidden_layers); // per layer input embedding, which will be added to the input of each layer after the first layer

    // Everything below this point belongs to the prefill path: its own xclbins,
    // sequences, dequantized weights and scratch buffers.
    this->prefill_ctx = std::make_unique<gemma4e_prefill_context>(
        npu, &this->desc, this->config, this->sequence.get(), std::move(pli_block), MAX_L
    );

    this->sequence->gen_lm_head_seq(this->lm_head.seq(), final_logit_softcapping);
#if !defined(FLM_USE_HRX)
    if (dec_sw.ready){
        std::vector<gemma4e_decode_launch::hop> hops(1);
        hops[0].to = "layer_then_lm";
        hops[0].runs.push_back(FLM_OVERRIDE(lm_head,
            this->lm_head.create_run(this->logits, this->lm_head_weights, this->x)));
        this->lm_head_window = dec_sw.build(layer_app_manager, hops, "lm_then_layer");
    }
    else{
        this->lm_head_run = FLM_OVERRIDE(lm_head,
            this->lm_head.create_run(this->logits, this->lm_head_weights, this->x));
    }
#else
    this->lm_head_run = FLM_OVERRIDE(lm_head,
        this->lm_head.create_run(this->logits, this->lm_head_weights, this->x));
#endif

    // empty seq for preload xclbin
    npu_sequence* pre_load_seq = this->layer_pre_load.seq();
    pre_load_seq->clear_cmds();
    pre_load_seq->cmds2seq();

    // this->sequence->gen_layer_seq(this->linear_layer.seq(), 0, false);
}

void gemma4e_npu::Impl::_set_rope_rms_weights(int idx){

    buffer<bf16> cos_buf(DH / 2);
    buffer<bf16> sin_buf(DH / 2);
    buffer<bf16> swa_cos_buf(SWA_DH / 2);
    buffer<bf16> swa_sin_buf(SWA_DH / 2);

    for (int j = 0; j < DH / 2; j++){
        cos_buf[j] = (bf16)cos(gemma4e_cpu_func::inv_freq_global[j] * idx);
        sin_buf[j] = (bf16)sin(gemma4e_cpu_func::inv_freq_global[j] * idx);
    }
    for (int j = 0; j < SWA_DH / 2; j++){
        swa_cos_buf[j] = (bf16)cos(gemma4e_cpu_func::inv_freq_swa[j] * idx);
        swa_sin_buf[j] = (bf16)sin(gemma4e_cpu_func::inv_freq_swa[j] * idx);
    }

    for (int i = 0; i < num_hidden_layers; i++){
        bf16* w_rope_ptr = this->rope_rms_weights[i].data();
        if (is_swa_layer(layer_types[i])){
            memcpy(w_rope_ptr, swa_cos_buf.data(), SWA_DH * sizeof(bf16) / 2);
            memcpy(w_rope_ptr + SWA_DH / 2, swa_sin_buf.data(), SWA_DH * sizeof(bf16) / 2);
        }
        else {
            memcpy(w_rope_ptr, cos_buf.data(), DH * sizeof(bf16) / 2);
            memcpy(w_rope_ptr + DH / 2, sin_buf.data(), DH * sizeof(bf16) / 2);
        }
        // the cos / sin table is the buffer's first (DH or SWA_DH) elements; everything after it is static
        this->rope_rms_weights[i].sync_range_to_device_exact(0, (is_swa_layer(layer_types[i]) ? SWA_DH : DH) * sizeof(bf16));
    }
}

void gemma4e_npu::Impl::_lm_head_start(){
#if !defined(FLM_USE_HRX)
    if (dec_sw.ready){
        this->lm_head_window.execute();
        return;
    }
#endif
    this->lm_head_run.start();
}

void gemma4e_npu::Impl::_lm_head_wait(const char* label){
#if !defined(FLM_USE_HRX)
    if (dec_sw.ready){
        flm::npu::wait_for_completion(this->lm_head_window, label);
        return;
    }
#endif
    flm::npu::wait_for_completion(this->lm_head_run, label);
}

void gemma4e_npu::Impl::set_context_length(int L){
    this->current_context_length = L;
    this->dirty_rows = std::max(this->dirty_rows, static_cast<size_t>(L));
    DEBUG_BLOCK(2,
    header_print_r("info", "Setting context length to " + std::to_string(L) + " for all layers in the sequence");
    )
    this->sequence->gen_layer_seq(this->global_layer.seq(),      L + 1, e_gemma4e_global_layer);
    this->sequence->gen_layer_seq(this->swa_layer.seq(),         L + 1, e_gemma4e_swa_layer);
    this->sequence->gen_layer_seq(this->global_skip_layer.seq(), L + 1, e_gemma4e_global_layer_skip);
    this->sequence->gen_layer_seq(this->swa_skip_layer.seq(),    L + 1, e_gemma4e_swa_layer_skip);

    if (!this->npu->is_preemption_enabled()){
        this->layers_run.reset();

        DEBUG_BLOCK(2,
        header_print_r("info", "Create  runs for all layers in the sequence with the new context length");
        )
        for (uint32_t i = 0; i < num_hidden_layers; i++){

            DEBUG_BLOCK(2,
            header_print_r("info", "Generate run for layer " + std::to_string(i) + " of type " + std::to_string(layer_types[i]));
            )
            switch(layer_types[i]){
                case e_gemma4e_global_layer:
                    this->layers_run.add(FLM_OVERRIDE(global_layer_run,
                        this->global_layer.create_run(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]), layer_types[i], i, L, this->MAX_L));
                    break;
                case e_gemma4e_swa_layer:
                    this->layers_run.add(FLM_OVERRIDE(swa_layer_run,
                        this->swa_layer.create_run(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]), layer_types[i], i, L, this->MAX_L));
                    break;
                case e_gemma4e_global_layer_skip:
                    this->layers_run.add(FLM_OVERRIDE(global_skip_layer_run,
                        this->global_skip_layer.create_run(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[last_global_kv_cache_layer_idx]), layer_types[i], i, L, this->MAX_L));
                    break;
                case e_gemma4e_swa_layer_skip:
                    this->layers_run.add(FLM_OVERRIDE(swa_skip_layer_run,
                        this->swa_skip_layer.create_run(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[last_swa_kv_cache_layer_idx]), layer_types[i], i, L, this->MAX_L));
                    break;
            }
        }
    }

    this->_set_rope_rms_weights(L);
}

buffer<bf16> gemma4e_npu::Impl::forward(int ids){
#ifdef GEMMA4E_PROF
    static double dec_t[9] = {0}; static int dec_n = 0; static const char* dec_name[9] = {"preload_wait", "embed", "layers", "lm_head_start", "set_ctx", "lm_head_wait", "logits_sync", "preload_create", "total"};
    auto dec_last = gemma4e_prof::now(); const auto dec_t0 = dec_last;
    auto dec_tick = [&](int k){ auto n = gemma4e_prof::now(); dec_t[k] += std::chrono::duration<double>(n - dec_last).count(); dec_last = n; };
#define DEC_TICK(k) dec_tick(k)
#else
#define DEC_TICK(k) do {} while (0)
#endif
#if !defined(FLM_USE_HRX)
    gemma4e_array_lock array_lock(dec_sw.ready);
#endif
    // The embedding work only touches host memory and buffer syncs, so it runs while the empty preload run is still
    // switching the NPU back to the layer design; the layers are the first thing that needs the NPU.
    _process_embedding(ids);
    DEC_TICK(1);
    if (is_preload_launched){
        is_preload_launched = false;
        flm::npu::wait_for_completion(
            this->pre_load_run, "Gemma4 pre-load");
    }
    DEC_TICK(0);
    if (!this->npu->is_preemption_enabled()){
        this->layers_run.execute();
        flm::npu::wait_for_completion(
            this->layers_run, "Gemma4 layer runlist");
    }
    else{
        for (uint32_t i = 0; i < num_hidden_layers; i++){
            switch(layer_types[i]){
                case e_gemma4e_global_layer:
                    FLM_OVERRIDE(global_layer,
                        this->global_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]), layer_types[i], i, this->current_context_length, this->MAX_L);
                    break;
                case e_gemma4e_swa_layer:
                    FLM_OVERRIDE(swa_layer,
                        this->swa_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]), layer_types[i], i, this->current_context_length, this->MAX_L);
                    break;
                case e_gemma4e_global_layer_skip:
                    FLM_OVERRIDE(global_skip_layer,
                        this->global_skip_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[last_global_kv_cache_layer_idx]), layer_types[i], i, this->current_context_length, this->MAX_L);
                    break;
                case e_gemma4e_swa_layer_skip:
                    FLM_OVERRIDE(swa_skip_layer,
                        this->swa_skip_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[last_swa_kv_cache_layer_idx]), layer_types[i], i, this->current_context_length, this->MAX_L);
                    break;
            }

            DEBUG_BLOCK(2,
            header_print("info", "Finished layer " + std::to_string(i) + " of type " + std::to_string(layer_types[i]) + " for the current token");
            this->x.sync_from_device();
            )
        }
    }
    DEC_TICK(2);
    DEBUG_BLOCK(2,
        std::cout << std::endl;
    header_print("info", "Finished executing all layers for the current token:" + std::to_string(ids));
    this->x.sync_from_device();
    buffer<bf16> valid_x = buffer<bf16>(this->x.data(), D);
    utils::print_matrix(valid_x, D);
    this->x.sync_to_device();
    )

    this->_lm_head_start();
    DEC_TICK(3);
    this->set_context_length(this->current_context_length + 1);
    DEC_TICK(4);
    this->_lm_head_wait("Gemma4 LM head");
    DEC_TICK(5);
    this->logits.sync_from_device();
    DEC_TICK(6);
    DEBUG_BLOCK(2,
    header_print("info", "Finished LM head run for the current token " + std::to_string(current_context_length));
    utils::print_matrix(this->logits_valid, vocab_size);
    )

#if !defined(FLM_USE_HRX)
    if (!dec_sw.ready){
        this->pre_load_run = FLM_OVERRIDE(layer_pre_load, this->layer_pre_load.create_run());
        this->pre_load_run.start();
        is_preload_launched = true;
    }
#else
    this->pre_load_run = FLM_OVERRIDE(layer_pre_load, this->layer_pre_load.create_run());
    this->pre_load_run.start();
    is_preload_launched = true;
#endif
    DEC_TICK(7);
#ifdef GEMMA4E_PROF
    dec_t[8] += std::chrono::duration<double>(gemma4e_prof::now() - dec_t0).count();
    if (++dec_n % 32 == 0) { std::fprintf(stderr, "[decode-prof] ms/token over %d tokens:", dec_n); for (int k = 0; k < 9; k++) std::fprintf(stderr, " %s %.2f |", dec_name[k], 1e3 * dec_t[k] / dec_n); std::fprintf(stderr, "\n"); }
#endif
    return this->logits_valid;
}

buffer<bf16> gemma4e_npu::Impl::prefill(std::vector<int>& ids, void* payload){
    if (is_preload_launched){
        is_preload_launched = false;
        flm::npu::wait_for_completion(
            this->pre_load_run, "Gemma4 prefill pre-load");
    }
    // nothing of ours is in flight on the NPU here, so idle encoder weights can go; this request's own
    // encoders count as used, so they aren't dropped only to load again
    if (payload != nullptr){
        auto* mm = (gemma4e_multi_modal_payload_t*)payload;
        const auto now = std::chrono::steady_clock::now();
        if (mm->audio_payload.num_audios > 0) this->audio_used = now;
        if (mm->image_payload.num_images > 0) this->vision_used = now;
    }
    this->release_idle_encoders();
    DEBUG_BLOCK(1,
    std::cout << "DEBUG: Entering prefill, input length: " << ids.size() << std::endl;
    )
#ifdef MVPREFILL
    header_print("warning", "Prefilling with Decoder, Slow!");
    return this->_prefill_with_mv(ids);
#else
    return this->_prefill_with_mm(ids, payload);
#endif
}

buffer<bf16> gemma4e_npu::Impl::_prefill_with_mv(std::vector<int>& ids, void* payload){
    DEBUG_BLOCK(1,
    header_print("info", "Entering prefill with MV, input length: " + std::to_string(ids.size()));
    )
    for (int i = 0; i < ids.size(); i++){
        _process_embedding(ids[i]);
        for (uint32_t l = 0; l < num_hidden_layers; l++){

            DEBUG_BLOCK(2,
            header_print_r("info", "Running layer " + std::to_string(l) + " of type " + std::to_string(layer_types[l]) + " for token " + std::to_string(ids[i]));
            )
            // int test_layer = 15;
            switch(layer_types[l]){
                case e_gemma4e_global_layer:
                    FLM_OVERRIDE(global_layer_mv, this->global_layer(this->x, this->proj_weights[l], this->rms_weights[l], this->rope_rms_weights[l], this->kv_caches[l]), layer_types[l], l);
                    break;
                case e_gemma4e_swa_layer:
                    FLM_OVERRIDE(swa_layer_mv, this->swa_layer(this->x, this->proj_weights[l], this->rms_weights[l], this->rope_rms_weights[l], this->kv_caches[l]), layer_types[l], l);
                    break;
                case e_gemma4e_global_layer_skip:
                    FLM_OVERRIDE(global_skip_layer_mv, this->global_skip_layer(this->x, this->proj_weights[l], this->rms_weights[l], this->rope_rms_weights[l], this->kv_caches[last_global_kv_cache_layer_idx]), layer_types[l], l);
                    break;
                case e_gemma4e_swa_layer_skip:
                    FLM_OVERRIDE(swa_skip_layer_mv, this->swa_skip_layer(this->x, this->proj_weights[l], this->rms_weights[l], this->rope_rms_weights[l], this->kv_caches[last_swa_kv_cache_layer_idx]), layer_types[l], l);
                    break;
            }
            DEBUG_BLOCK(2,
            header_print("info", "Finished layer " + std::to_string(l) + " of type " + std::to_string(layer_types[l]) + " for the current token");
            this->x.sync_from_device();
            this->x.sync_to_device();
            buffer<bf16> valid_x = buffer<bf16>(this->x.data(), D);
            utils::print_matrix(valid_x, 256);
            )
        }

        DEBUG_BLOCK(2, exit(0); )
        this->set_context_length(this->current_context_length + 1);
    }

    DEBUG_BLOCK(1,
    header_print("info", "Finished all layers");
    this->x.sync_from_device();
    this->x.sync_to_device();
    buffer<bf16> valid_x = buffer<bf16>(this->x.data(), D);
    utils::print_matrix(valid_x, 256);
    )
    this->lm_head_weights.sync_to_device();
#if !defined(FLM_USE_HRX)
    gemma4e_array_lock array_lock(dec_sw.ready);
#endif
    this->_lm_head_start();
    this->_lm_head_wait("Gemma4 prefill LM head");
    this->logits.sync_from_device();

    return logits_valid;
}

buffer<bf16> gemma4e_npu::Impl::_prefill_with_mm(std::vector<int>& ids, void* payload){
    int L_in = ids.size();

    std::unique_ptr<SafeTensors> reference;
    buffer<int> input_ids;
    DEBUG_BLOCK(2,
    std::cout << "DEBUG: Entering prefill with mm, input length: " << ids.size() << std::endl;
    std::string reference_path = utils::path_join(config.model_path, "gemma4_ref.safetensors");
    reference = std::make_unique<SafeTensors>(reference_path);
    reference->load_weights(input_ids, "input_ids");
    L_in = input_ids.size();
    )

    // Sizes the batch and readies every block; sequences and buffers that already
    // match this geometry are kept as they are.
    PROF_BEGIN();
    const auto prof_wall0__ = std::chrono::steady_clock::now();
    PROF_GROUP("engine");
    const gemma4e_prefill_shape s = this->prefill_ctx->setup(L_in, this->current_context_length);
    this->prefill_ctx->zero_scratch();
    PROF_TICK("setup");
    gemma4e_common_buffers& bufs = this->prefill_ctx->bufs;

    DEBUG_BLOCK(1,
    std::cout << "DEBUG: L_begin: " << s.L_begin << ", L_end: " << s.L_end << std::endl;
    std::cout << "DEBUG: L_begin_chunked: " << s.L_begin_chunked << ", L_end_chunked: " << s.L_end_chunked << ", L_padded: " << s.L_padded << std::endl;
    std::cout << "DEBUG: L_effective: " << s.L_effective << std::endl;
    std::cout << "DEBUG: sliding_l_begin: " << s.sliding_l_begin << std::endl;
    )

    {
        // batch the page-ins of the mapped tables when they were dropped from the page cache
        const size_t n_ids = std::min<size_t>((size_t)s.L_effective, ids.size());
        this->embedding->prefetch(ids.data(), n_ids);
        this->pli_embedding->prefetch(ids.data(), n_ids);
    }
    for (int i = 0; i < s.L_effective; i++){
        DEBUG_BLOCK(2,
            this->pli_embedding->forward(input_ids[i], this->prefill_ctx->pli_embed_row(i));
            this->embedding->forward(input_ids[i], this->prefill_ctx->residual_row(i));
            continue;
        )
        if ((ids[i] == image_token_id) || (ids[i] == audio_token_id)){
            this->pli_embedding->forward(0, this->prefill_ctx->pli_embed_row(i));
            continue;
        }
        else{
            this->embedding->forward(ids[i], this->prefill_ctx->residual_row(i));
            this->pli_embedding->forward(ids[i], this->prefill_ctx->pli_embed_row(i));
        }
    }

    PROF_TICK("embed_lookup");
    if (payload != nullptr){
        std::vector<bf16> image_embedding;
        std::vector<bf16> audio_embedding;

        gemma4e_multi_modal_payload_t* multi_modal_payload_ptr = (gemma4e_multi_modal_payload_t*)payload;

        if(is_audio && multi_modal_payload_ptr->audio_payload.num_audios > 0){
            this->load_audio_weights();
            this->audio_used = std::chrono::steady_clock::now();
            audio_embedding = this->gemma4e_audio_encoder->encode(&multi_modal_payload_ptr->audio_payload);
            PROF_TICK("audio.encode");
        }
        if(is_vlm && multi_modal_payload_ptr->image_payload.num_images > 0){
            this->load_vision_weights();
            this->vision_used = std::chrono::steady_clock::now();
            image_embedding = this->gemma4e_image_encoder->encode(&multi_modal_payload_ptr->image_payload);
            PROF_TICK("vision.encode");
        }

        bf16* image_token_ptr = image_embedding.data();
        bf16* audio_token_ptr = audio_embedding.data();

        for (int i = 0; i < ids.size(); i++) {
            if (is_vlm && (ids[i] == image_token_id)){
                // copy image embedding to pli_embed_buffer
                memcpy(this->prefill_ctx->residual_row(i).data(), image_token_ptr, D * sizeof(bf16));
                image_token_ptr += D;
            }
            else if (is_audio && (ids[i] == audio_token_id)){
                // copy audio embedding to pli_embed_buffer
                memcpy(this->prefill_ctx->residual_row(i).data(), audio_token_ptr, D * sizeof(bf16));
                audio_token_ptr += D;
            }
        }
    }

    DEBUG_BLOCK(2,
        header_print("info", "Input embedding for the first " + std::to_string(s.L_effective) + " tokens:");
        buffer<bf16> embedding_valid = buffer<bf16>(bufs.pli_embed_buffer.data() + s.L_offset * PLI_D * num_hidden_layers, (size_t)s.L_effective * PLI_D * num_hidden_layers);
        utils::print_matrix(embedding_valid, PLI_D * num_hidden_layers);
    )

    DEBUG_BLOCK(2,
        buffer<bf16> embedding_ref;
        reference->load_weights(embedding_ref, "input_embeds");
        buffer<bf16> embedding_valid = buffer<bf16>(bufs.residual_buffer.data() + s.L_offset * D, (size_t)s.L_effective * D);
        buffer<bf16> embedding_valid_ref = buffer<bf16>(embedding_ref.data() + s.L_offset * D, (size_t)s.L_effective * D);
        print_error_metrics(get_error_metrics(embedding_valid, embedding_valid_ref), "Input Embedding Error: ");
    )

    // The layers that share a kv cache only matter for the last token. With a text token last, they run as one decode
    // step on it (FLM_GEMMA4E_SHARED=tail picks the row-chunk path below instead, for comparison).
    static const bool shared_by_decode_enabled = []{ const char* e = std::getenv("FLM_GEMMA4E_SHARED"); return !(e && std::string(e) == "tail"); }();
    const int last_id = ids.empty() ? -1 : ids.back();
    const bool shared_by_decode = shared_by_decode_enabled && num_kv_shared_layers > 0 && last_id >= 0
                               && last_id != image_token_id && last_id != audio_token_id;
    const uint32_t n_batch_layers = shared_by_decode ? (uint32_t)non_skip_layers : num_hidden_layers;
    gemma4e_prefill_shape s_run = s;
    const bool use_acc16 = shared_by_decode && this->prefill_ctx->acc16 && this->prefill_ctx->acc16->ready;
#if !defined(FLM_USE_HRX)
    if (use_acc16) {
        // Overlap shared-layer decode setup (gen_layer_seq + skip_rl build + embedding/rope for layers 14..34)
        // on a helper thread while acc16 runs! (acc16 only reads norm weights of rope_rms_weights, disjoint from
        // pli_embed / rope_cos_sin of layers 14..34; layer 14's q_norm/k_norm are never overwritten.)
        std::unique_ptr<xrt::runlist> prepared_skip_rl;
        std::thread prep_thr;
        if (!this->npu->is_preemption_enabled()) {
            prep_thr = std::thread([&]() {
                const uint32_t last_ns = (uint32_t)(non_skip_layers - 1);
                if (is_swa_layer(layer_types[last_ns]))
                    this->sequence->gen_layer_seq(this->swa_layer.seq(), s.L_end, e_gemma4e_swa_layer);
                else
                    this->sequence->gen_layer_seq(this->global_layer.seq(), s.L_end, e_gemma4e_global_layer);
                this->sequence->gen_layer_seq(this->global_skip_layer.seq(), s.L_end, e_gemma4e_global_layer_skip);
                this->sequence->gen_layer_seq(this->swa_skip_layer.seq(),    s.L_end, e_gemma4e_swa_layer_skip);
                prepared_skip_rl = std::make_unique<xrt::runlist>(this->layer_app_manager->create_runlist());
                if (is_swa_layer(layer_types[last_ns])) {
                    prepared_skip_rl->add(this->swa_layer.create_run(
                        this->x, this->proj_weights[last_ns], this->rms_weights[last_ns],
                        this->rope_rms_weights[last_ns], this->kv_caches[last_ns]));
                } else {
                    prepared_skip_rl->add(this->global_layer.create_run(
                        this->x, this->proj_weights[last_ns], this->rms_weights[last_ns],
                        this->rope_rms_weights[last_ns], this->kv_caches[last_ns]));
                }
                for (uint32_t i = non_skip_layers; i < num_hidden_layers; i++) {
                    if (is_swa_layer(layer_types[i])) {
                        prepared_skip_rl->add(this->swa_skip_layer.create_run(
                            this->x, this->proj_weights[i], this->rms_weights[i],
                            this->rope_rms_weights[i], this->kv_caches[last_swa_kv_cache_layer_idx]));
                    } else {
                        prepared_skip_rl->add(this->global_skip_layer.create_run(
                            this->x, this->proj_weights[i], this->rms_weights[i],
                            this->rope_rms_weights[i], this->kv_caches[last_global_kv_cache_layer_idx]));
                    }
                }
                // Pre-populate embedding + per-layer embeddings + RoPE cos/sin for layers 15..34 ONLY
                // (never touch layer 14 while acc16 is reading rope_rms_weights[14]!)
                buffer<bf16> init_emb_view(this->x.data() + 2 * D, D);
                this->embedding->forward(last_id, init_emb_view);
                buffer<bf16> pli_emb_tmp(PLI_D * num_hidden_layers);
                this->pli_embedding->forward(last_id, pli_emb_tmp);
                for (uint32_t i = non_skip_layers; i < num_hidden_layers; i++) {
                    const gemma4e_layer_type_t lt = layer_types[i];
                    memcpy(this->rope_rms_weights[i].data() + desc.get_pli_embed_offset(lt),
                           pli_emb_tmp.data() + (size_t)i * PLI_D, (size_t)PLI_D * sizeof(bf16));
                    const int dh = desc.get_DH(lt);
                    const float* inv_f = is_swa_layer(lt) ? gemma4e_cpu_func::inv_freq_swa : gemma4e_cpu_func::inv_freq_global;
                    bf16* cs_dst = this->rope_rms_weights[i].data();
                    for (int j = 0; j < dh / 2; j++) {
                        const float ang = inv_f[j] * (float)(s.L_end - 1);
                        cs_dst[j]          = (bf16)cosf(ang);
                        cs_dst[j + dh / 2] = (bf16)sinf(ang);
                    }
                }
            });
        }
        this->prefill_ctx->acc16->run_non_skip_pass(
            s,
            bufs.residual_buffer,
            bufs.pli_embed_buffer,
            bufs.q_buffer,
            bufs.attn_out_buffer,
            this->prefill_ctx->attn_block->kv_cache_sliding_prefill,
            this->prefill_ctx->attn_block->kv_cache_global_prefill,
            this->proj_weights,
            this->rms_weights,
            this->rope_rms_weights,
            this->kv_caches,
            this->layer_scale,
            this->layer_types,
            this->prefill_ctx->attn_block->global_scratch_rows,
            this->prefill_ctx->attn_block->sliding_scratch_rows
        );
        if (prep_thr.joinable()) prep_thr.join();
        if (prepared_skip_rl) {
            PROF_SKIP();
            PROF_GROUP("decode");
            // Populate layer (non_skip_layers - 1) PLI embed + RoPE after acc16 finished (zero race!)
            {
                const uint32_t last_ns = (uint32_t)(non_skip_layers - 1);
                const gemma4e_layer_type_t lt = layer_types[last_ns];
                buffer<bf16> pli_emb_tmp(PLI_D * num_hidden_layers);
                this->pli_embedding->forward(last_id, pli_emb_tmp);
                memcpy(this->rope_rms_weights[last_ns].data() + desc.get_pli_embed_offset(lt),
                       pli_emb_tmp.data() + (size_t)last_ns * PLI_D, (size_t)PLI_D * sizeof(bf16));
                const int dh = desc.get_DH(lt);
                const float* inv_f = is_swa_layer(lt) ? gemma4e_cpu_func::inv_freq_swa : gemma4e_cpu_func::inv_freq_global;
                bf16* cs_dst = this->rope_rms_weights[last_ns].data();
                for (int j = 0; j < dh / 2; j++) {
                    const float ang = inv_f[j] * (float)(s.L_end - 1);
                    cs_dst[j]          = (bf16)cosf(ang);
                    cs_dst[j + dh / 2] = (bf16)sinf(ang);
                }
                for (uint32_t i = last_ns; i < num_hidden_layers; i++) {
                    this->rope_rms_weights[i].sync_to_device();
                }
            }
            memcpy(this->x.data(), this->prefill_ctx->residual_row(s.L_effective - 1).data(), D * sizeof(bf16));
            this->x.sync_to_device();
#if !defined(FLM_USE_HRX)
            gemma4e_array_lock array_lock(dec_sw.ready);
#endif
            prepared_skip_rl->execute();
            prepared_skip_rl->wait();
            PROF_TICK("shared_layers_decode");
            this->_lm_head_start();
            this->set_context_length(this->current_context_length + s.L_effective);
            this->_lm_head_wait("Gemma4 LM head");
            this->logits.sync_from_device();
            PROF_TICK("lm_head_logits");
            PROF_REPORT(std::chrono::duration<double>(std::chrono::steady_clock::now() - prof_wall0__).count());
#if !defined(FLM_USE_HRX)
            if (!dec_sw.ready){
                this->pre_load_run = FLM_OVERRIDE(layer_pre_load, this->layer_pre_load.create_run());
                this->pre_load_run.start();
                is_preload_launched = true;
            }
#else
            this->pre_load_run = FLM_OVERRIDE(layer_pre_load, this->layer_pre_load.create_run());
            this->pre_load_run.start();
            is_preload_launched = true;
#endif
            return logits_valid;
        }
    } else
#endif
    {
        const bool use_sw = this->prefill_ctx->sw_active();
        gemma4e_e4b_acc16::host_pool::active_guard pool_guard(gemma4e_e4b_acc16::prefill_pool());
        gemma4e_e4b_sw::array_lock arr_lk(use_sw);
#if !defined(FLM_USE_HRX)
        if (use_sw) this->prefill_ctx->e4b_sw.run_switch("cold_mm");
#endif

        // fold the token embeddings into the per layer input stream, once for the batch
        buffer<bf16> pli_input_norm(this->rope_rms_weights[0].data() + desc.get_pli_norm_offset(layer_types[0]), PLI_D);
        this->prefill_ctx->pli->pre_pass(s, this->pli_down_weights, pli_input_norm);
        PROF_TICK("pli_pre_pass");

        for (uint32_t layer_idx = 0; layer_idx < n_batch_layers; layer_idx++){
            gemma4e_layer_type_t type = layer_types[layer_idx];

            if (is_skip_layer(type) && !this->prefill_ctx->tail_active && this->prefill_ctx->tail_applies(s)){
                PROF_SKIP();
                s_run = this->prefill_ctx->begin_tail(s);
                PROF_TICK("tail_begin");
                PROF_GROUP("engine");
            }

            DEBUG_BLOCK(2,
            if (layer_idx > 0){
                buffer<bf16> residual_overide;
                reference->load_weights(residual_overide, "layer_" + std::to_string(layer_idx - 1));
                memcpy(bufs.residual_buffer.data() + s.L_offset * D, residual_overide.data() + s.L_offset * D, (size_t)s.L_effective * D * sizeof(bf16));
            }
            )

            const bf16* next_in_norm = (layer_idx + 1 < n_batch_layers && !is_skip_layer(layer_types[layer_idx + 1]))
                                     ? this->rms_weights[layer_idx + 1].data() : nullptr;
            this->prefill_ctx->forward(
                layer_idx, type, s_run,
                this->proj_weights[layer_idx],
                this->rms_weights[layer_idx],
                this->rope_rms_weights[layer_idx],
                this->pli_gate_up_weights[layer_idx],
                this->kv_caches[is_skip_layer(type)
                              ? (is_swa_layer(type) ? last_swa_kv_cache_layer_idx : last_global_kv_cache_layer_idx)
                              : (int)layer_idx],
                this->layer_scale[layer_idx],
                reference.get(),
                next_in_norm
            );
        }
    }

    DEBUG_BLOCK(2,
            reference.reset();
            header_print_r("info", "DEBUG EXIT");
            exit(0);
    )
    PROF_SKIP();
    if (shared_by_decode){
        PROF_GROUP("decode");
        // When acc16 ran, layer (non_skip_layers - 1) only filled its KV cache; run its 1-token forward here too.
        this->_decode_shared_layers(last_id, this->prefill_ctx->residual_row(s.L_effective - 1), s.L_end, use_acc16);
        PROF_TICK("shared_layers_decode");
#if !defined(FLM_USE_HRX)
        gemma4e_array_lock array_lock(dec_sw.ready);
#endif
        this->_lm_head_start();
        // Overlap next-token decode sequence + runlist setup with LM head on NPU (saves ~8 ms)
        this->set_context_length(this->current_context_length + s.L_effective);
        this->_lm_head_wait("Gemma4 LM head");
        this->logits.sync_from_device();
        PROF_TICK("lm_head_logits");
    }
    else{
        buffer<bf16> predict = this->prefill_ctx->residual_row(s_run.L_effective - 1);
        this->lm_head_weights.sync_to_device();
        get_logits(predict);
        PROF_TICK("lm_head_logits");
        this->set_context_length(this->current_context_length + s.L_effective);
        PROF_TICK("set_context_length");
    }
    PROF_REPORT(std::chrono::duration<double>(std::chrono::steady_clock::now() - prof_wall0__).count());

    this->pre_load_run = FLM_OVERRIDE(layer_pre_load, this->layer_pre_load.create_run());
    this->pre_load_run.start();
    is_preload_launched = true;
    return logits_valid;
}

buffer<bf16> gemma4e_npu::Impl::get_k_cache(int layer_idx, int idx){
    this->kv_caches[layer_idx].sync_from_device();
    if (is_global_layer_idx(layer_idx)) {
        buffer<bf16> k_cache(DK);
        gemma4e_kvbfp::unpack_token(this->kv_caches[layer_idx].data(), MAX_L, desc.num_kv_heads, DH, (size_t)idx, k_cache.data(), nullptr);
        return k_cache;
    }
    buffer<bf16> k_cache(SWA_DK);
    bf16* k_cache_ptr = this->kv_caches[layer_idx].data();
    uint32_t offset = (idx % SLIDING_LENGTH) * SWA_DK;
    memcpy(static_cast<void*>(k_cache.data()), static_cast<void*>(k_cache_ptr + offset), SWA_DK * sizeof(bf16));
    return k_cache;
}

buffer<bf16> gemma4e_npu::Impl::get_v_cache(int layer_idx, int idx){
    this->kv_caches[layer_idx].sync_from_device();
    if (is_global_layer_idx(layer_idx)) {
        buffer<bf16> v_cache(DV);
        gemma4e_kvbfp::unpack_token(this->kv_caches[layer_idx].data(), MAX_L, desc.num_kv_heads, DH, (size_t)idx, nullptr, v_cache.data());
        return v_cache;
    }
    buffer<bf16> v_cache(SWA_DV);
    bf16* v_cache_ptr = this->kv_caches[layer_idx].data() + SLIDING_LENGTH * SWA_DK;
    uint32_t offset = (idx % SLIDING_LENGTH) * SWA_DV;
    memcpy(static_cast<void*>(v_cache.data()), static_cast<void*>(v_cache_ptr + offset), SWA_DV * sizeof(bf16));
    return v_cache;
}

void gemma4e_npu::Impl::_decode_shared_layers(int token_id, buffer<bf16>& hidden, int L_end, bool include_last_non_skip){
    // set the step up as a decode step does: initial embedding and per-layer embeddings of the token ...
    this->_process_embedding(token_id);
    // ... but start from the hidden state the caching layers produced
    memcpy(this->x.data(), hidden.data(), D * sizeof(bf16));
    this->x.sync_to_device();

    // the token's own k/v rows are in the caches already, so the layers attend over L_end positions
    if (include_last_non_skip) {
        const uint32_t last_ns = (uint32_t)(non_skip_layers - 1);
        if (is_swa_layer(layer_types[last_ns]))
            this->sequence->gen_layer_seq(this->swa_layer.seq(), L_end, e_gemma4e_swa_layer);
        else
            this->sequence->gen_layer_seq(this->global_layer.seq(), L_end, e_gemma4e_global_layer);
    }
    this->sequence->gen_layer_seq(this->global_skip_layer.seq(), L_end, e_gemma4e_global_layer_skip);
    this->sequence->gen_layer_seq(this->swa_skip_layer.seq(),    L_end, e_gemma4e_swa_layer_skip);
    this->_set_rope_rms_weights(L_end - 1);

    if (!this->npu->is_preemption_enabled()) {
        auto skip_rl = this->layer_app_manager->create_runlist();
        if (include_last_non_skip) {
            const uint32_t last_ns = (uint32_t)(non_skip_layers - 1);
            if (is_swa_layer(layer_types[last_ns])) {
                skip_rl.add(this->swa_layer.create_run(
                    this->x, this->proj_weights[last_ns], this->rms_weights[last_ns],
                    this->rope_rms_weights[last_ns], this->kv_caches[last_ns]));
            } else {
                skip_rl.add(this->global_layer.create_run(
                    this->x, this->proj_weights[last_ns], this->rms_weights[last_ns],
                    this->rope_rms_weights[last_ns], this->kv_caches[last_ns]));
            }
        }
        for (uint32_t i = non_skip_layers; i < num_hidden_layers; i++) {
            if (is_swa_layer(layer_types[i])) {
                skip_rl.add(this->swa_skip_layer.create_run(
                    this->x, this->proj_weights[i], this->rms_weights[i],
                    this->rope_rms_weights[i], this->kv_caches[last_swa_kv_cache_layer_idx]));
            } else {
                skip_rl.add(this->global_skip_layer.create_run(
                    this->x, this->proj_weights[i], this->rms_weights[i],
                    this->rope_rms_weights[i], this->kv_caches[last_global_kv_cache_layer_idx]));
            }
        }
        skip_rl.execute();
        skip_rl.wait();
    } else {
        for (uint32_t i = non_skip_layers; i < num_hidden_layers; i++){
            if (is_swa_layer(layer_types[i])){
                this->swa_skip_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[last_swa_kv_cache_layer_idx]);
            }
            else{
                this->global_skip_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[last_global_kv_cache_layer_idx]);
            }
        }
    }
}

buffer<bf16> gemma4e_npu::Impl::get_logits(buffer<bf16>& predict){
#if !defined(FLM_USE_HRX)
    gemma4e_array_lock array_lock(dec_sw.ready);
#endif
    memcpy(this->x.data(), predict.data(), D * sizeof(bf16));
    this->x.sync_to_device();
    this->_lm_head_start();
    this->_lm_head_wait("Gemma4 LM head");
    this->logits.sync_from_device();
    return this->logits_valid;
}

void gemma4e_npu::Impl::clear_context(){
    this->set_context_length(0);
    for (int i = 0; i < non_skip_layers; i++){
        this->kv_caches[i].sync_from_device();
        memset(this->kv_caches[i].data(), 0, this->kv_caches[i].size() * sizeof(bf16));
        this->kv_caches[i].sync_to_device();
    }
    this->dirty_rows = 0;
}

kv_row_layout gemma4e_npu::Impl::kv_layout() const{
    kv_row_layout l;
    l.DK = DK; l.DV = DV; l.striped = false;
    l.v_offset = static_cast<size_t>(MAX_L) * DK; // a global layer holds K rows, then V rows
    return l;
}

std::unique_ptr<hybrid_engine_state> gemma4e_npu::Impl::new_state(){
    size_t ring_bytes = 0, global_layers = 0;
    for (size_t i = 0; i < kv_caches.size(); i++){
        if (attn_mask[i]) global_layers++;
        else ring_bytes += kv_caches[i].size() * sizeof(bf16);
    }
    return gemma4e_kvbfp::state_new(global_layers, desc.num_kv_heads, ring_bytes);
}

int gemma4e_npu::Impl::read_state(hybrid_engine_state& state, int kv_from){
    header_print_r("FLM", "Reading state at context length " + std::to_string(this->current_context_length) + ", K/V rows from " + std::to_string(kv_from));
    const int length = gemma4e_kvbfp::state_read(state, this->kv_caches, this->MAX_L, desc.num_kv_heads, this->current_context_length, kv_from, attn_mask);
    if (length < 0) return -1;
    for (size_t i = 0; i < kv_caches.size(); i++){
        if (attn_mask[i]) continue;
        this->kv_caches[i].sync_from_device();
        state.state[i] = buffer<bf16>(this->kv_caches[i].size());
        memcpy(static_cast<void*>(state.state[i].data()), static_cast<void*>(this->kv_caches[i].data()), this->kv_caches[i].size() * sizeof(bf16));
    }
    return length;
}

int gemma4e_npu::Impl::write_state_kv(const hybrid_engine_state& state){
    return gemma4e_kvbfp::state_write_kv(state, this->kv_caches, this->MAX_L, desc.num_kv_heads, attn_mask);
}

int gemma4e_npu::Impl::write_state(const hybrid_engine_state& state){
    // check the rings before anything is written
    bool ok = state.state.size() == this->kv_caches.size();
    for (size_t i = 0; ok && i < kv_caches.size(); i++){
        if (!attn_mask[i] && state.state[i].size() != this->kv_caches[i].size()) ok = false;
    }
    const int length = ok ? gemma4e_kvbfp::state_write_kv(state, this->kv_caches, this->MAX_L, desc.num_kv_heads, attn_mask) : -1;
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
    for (size_t i = 0; i < kv_caches.size(); i++){
        if (attn_mask[i]) {
            gemma4e_kvbfp::zero_range(this->kv_caches[i], this->MAX_L, desc.num_kv_heads, static_cast<size_t>(length), this->dirty_rows);
        }
    }
    this->dirty_rows = static_cast<size_t>(length);
    this->set_context_length(length);
    return length;
}

int gemma4e_npu::Impl::get_current_context_length(){
    return this->current_context_length;
}

void gemma4e_npu::Impl::update_max_length(uint32_t MAX_L){
    if (MAX_L <= this->MAX_L){
        header_print("FLM", "New length is shorter than the current length, no need to update!");
        return; // no need to update
	}
    this->MAX_L = MAX_L;
    size_t kv_cache_size = desc.get_kv_cache_size(e_gemma4e_global_layer, MAX_L);
    this->sequence->set_max_length(MAX_L);

    this->prefill_ctx->set_max_length(MAX_L);

    for (uint32_t i = 0; i < non_skip_layers; i++){
        if (!is_swa_layer(layer_types[i])){
            this->kv_caches[i] = layer_app_manager->create_bo_buffer<bf16>(kv_cache_size);
            memset(this->kv_caches[i].data(), 0, kv_cache_size * sizeof(bf16));
            this->kv_caches[i].sync_to_device();
        }
        else{
            memset(this->kv_caches[i].data(), 0, this->kv_caches[i].size() * sizeof(bf16));
            this->kv_caches[i].sync_to_device();
        }
    }
    is_checkpoint_valid = false; // force reload checkpoint to clear kv cache on device
    this->dirty_rows = 0; // every global buffer was zeroed
    this->set_context_length(0); // clear
}

void gemma4e_npu::Impl::load_weights(Q4NX& q4nx){

    const std::string q4nx_path = utils::path_join(config.model_path, "model.q4nx");
    this->embedding->init_weights(q4nx, q4nx_path, "model.embed_tokens");
    this->pli_embedding->init_weights(q4nx, q4nx_path, "model.per_layer_token_embd");

    // Shared by every layer, so it is read once and handed to each of them.
    buffer<bf16> per_layer_norm;
    q4nx.load_weights(per_layer_norm, "model.per_layer_proj_norm.weight");

    for (int layer_idx = 0; layer_idx < num_hidden_layers; layer_idx++){
        this->desc.load_layer_weights(layer_idx, q4nx,
                                      this->proj_weights[layer_idx],
                                      this->rms_weights[layer_idx],
                                      this->rope_rms_weights[layer_idx],
                                      this->pli_gate_up_weights[layer_idx],
                                      per_layer_norm,
                                      this->layer_scale[layer_idx]);
        this->pli_gate_up_weights[layer_idx].sync_to_device();
        this->proj_weights[layer_idx].sync_to_device();
        this->rms_weights[layer_idx].sync_to_device();
        this->rope_rms_weights[layer_idx].sync_to_device();
        FLM_OVERRIDE(layer_weights_loaded, (void)0, &this->desc, layer_idx);
        DEBUG_BLOCK(1,
        header_print("info", "Finished loading weights for layer " + std::to_string(layer_idx));
        )
    }

    // model.norm.weight lives in the second D-sized slot of x, behind the hidden state.
    this->desc.load_head_weights(q4nx, this->lm_head_weights, this->x.data() + D, this->pli_down_weights);

    this->pli_down_weights.sync_to_device();
    this->lm_head_weights.sync_to_device();
    if (this->prefill_ctx->acc16 && this->prefill_ctx->acc16->ready) {
        this->prefill_ctx->acc16->pack_pli_weights(this->pli_down_weights, this->pli_gate_up_weights);
    }
    FLM_OVERRIDE(head_weights_loaded, (void)0, &this->desc);

    DEBUG_BLOCK(1,
    header_print("info", "Finished loading all layer weights");
    )

    DEBUG_BLOCK(1,
    header_print("info", "Finished updating sequence buffer offsets based on loaded weights");
    )

    this->clear_context();

    DEBUG_BLOCK(1,
    header_print("info", "Finished clearing context after loading weights");
    )

    // the encoders' weights on first use (load_vision_weights / load_audio_weights)
    const char* eager_env = std::getenv("FLM_GEMMA4E_EAGER_ENCODERS");
    const bool eager = eager_env && eager_env[0] == '1';
    // FLM_GEMMA4E_ENCODER_IDLE_S: seconds unused before an encoder's weights go; <= 0 keeps them, unreadable is 300
    const char* idle_env = std::getenv("FLM_GEMMA4E_ENCODER_IDLE_S");
    char* idle_end = nullptr;
    const long idle_s = idle_env ? std::strtol(idle_env, &idle_end, 10) : 300;
    const bool idle_ok = !idle_env || (idle_end != idle_env && *idle_end == '\0');
    this->enc_idle = std::chrono::seconds(eager ? 0 : idle_ok ? std::max(idle_s, 0L) : 300);
    // a repeat load_weights starts the encoders over, so none is left on buffers from before
    if (this->vision_loaded) { this->gemma4e_image_encoder->release_weights(); this->vision_loaded = false; }
    if (this->audio_loaded) { this->gemma4e_audio_encoder->release_weights(); this->audio_loaded = false; }
    if (eager) {
        if (is_vlm) this->load_vision_weights();
        if (is_audio) this->load_audio_weights();
    }
}

// Runs on the inference thread at the start of prefill, after the preload run completed: the weights of an
// encoder unused for enc_idle go there, never while the NPU may still be using them.
void gemma4e_npu::Impl::release_idle_encoders(){
    if (this->enc_idle.count() <= 0) return;
    const auto now = std::chrono::steady_clock::now();
    if (this->vision_loaded && now - this->vision_used > this->enc_idle){
        this->gemma4e_image_encoder->release_weights();
        this->vision_loaded = false;
        header_print("FLM", "Vision weights unloaded (unused for " << this->enc_idle.count() << " s)");
    }
    if (this->audio_loaded && now - this->audio_used > this->enc_idle){
        this->gemma4e_audio_encoder->release_weights();
        this->audio_loaded = false;
        header_print("FLM", "Audio weights unloaded (unused for " << this->enc_idle.count() << " s)");
    }
}

void gemma4e_npu::Impl::load_vision_weights(){
    if (this->vision_loaded) return;
    try {
        SafeTensors vision_weights(config.get<std::string>("vision_model_weight", ""));
        this->gemma4e_image_encoder->init_weights(vision_weights);
    } catch (...) {
        this->gemma4e_image_encoder->release_weights();   // nothing half-loaded stays behind
        throw;
    }
    this->vision_loaded = true;
    this->vision_used = std::chrono::steady_clock::now();
    header_print("FLM", "Vision weights loaded");
}

void gemma4e_npu::Impl::load_audio_weights(){
    if (this->audio_loaded) return;
    try {
        SafeTensors audio_weights(config.get<std::string>("audio_model_weight", ""));
        this->gemma4e_audio_encoder->init_weights(audio_weights);
    } catch (...) {
        this->gemma4e_audio_encoder->release_weights();   // nothing half-loaded stays behind
        throw;
    }
    this->audio_loaded = true;
    this->audio_used = std::chrono::steady_clock::now();
    header_print("FLM", "Audio weights loaded");
}

int gemma4e_npu::Impl::checkpoint(){
    if (!is_checkpoint_valid){
        _allocate_checkpoint_buffers();
    } // use lazy allocation
    header_print_r("FLM", "Creating checkpoint at context length " + std::to_string(this->current_context_length));
    checkpoint_context_length = this->current_context_length;
    for (int i = 0; i < non_skip_layers; i++){
        if (!is_global_layer_idx(i)){
            this->kv_caches[i].sync_from_device();
            memcpy(this->kv_checkpoint[i].data(), this->kv_caches[i].data(), this->kv_caches[i].size() * sizeof(bf16));
            this->kv_caches[i].sync_to_device();
        }
    }
    is_checkpoint_valid = true;
    return this->checkpoint_context_length;
}

int gemma4e_npu::Impl::restore(){
    if (!is_checkpoint_valid){
        header_print("FLM", "No valid checkpoint found, cannot restore context!");
        return -1;
    }
    header_print_r("FLM", "Restoring checkpoint at context length " + std::to_string(checkpoint_context_length));
    this->current_context_length = checkpoint_context_length;
    set_context_length(this->current_context_length);
    for (int i = 0; i < non_skip_layers; i++){
        if (!is_global_layer_idx(i)){
            this->kv_caches[i].sync_from_device();
            memcpy(this->kv_caches[i].data(), this->kv_checkpoint[i].data(), this->kv_caches[i].size() * sizeof(bf16));
            this->kv_caches[i].sync_to_device();
        }
        else {
            gemma4e_kvbfp::zero_range(this->kv_caches[i], this->MAX_L, desc.num_kv_heads, (size_t)current_context_length, (size_t)this->MAX_L);
        }
    }
    return this->current_context_length;
}

void gemma4e_npu::Impl::_allocate_checkpoint_buffers(){
    // allocate kv cache checkpoint for sliding layers
    this->kv_checkpoint.clear();
    this->kv_checkpoint.resize(non_skip_layers);
    for (int i = 0; i < non_skip_layers; i++){
        if(!is_global_layer_idx(i)){
            this->kv_checkpoint[i] = buffer<bf16>(this->kv_caches[i].size());
        }
    }
    is_checkpoint_valid = false;
}

///@brief destructor of qwen3vl_npu
gemma4e_npu::Impl::~Impl(){
    // a preload run may still be in flight; it must complete before the
    // xrt objects it references are torn down
    if (is_preload_launched){
        try{
            flm::npu::wait_for_completion(
                this->pre_load_run, "Gemma4 destructor pre-load");
        }
        catch (const std::exception& e){
            header_print("FLM", std::string("Failed to wait for the pending preload run: ") + e.what());
        }
        is_preload_launched = false;
    }
}
/*
qwen3vl_npu::Impl::~Impl(){
    for (int i = 0; i < config.get("num_hidden_layers"); i++){
        this->kv_caches[i].free();
        this->proj_weights[i].free();
        this->rms_weights[i].free();
    }
    this->kv_caches.clear();
    this->rms_weights.clear();
    this->proj_weights.clear();
    this->rope_weights.release();
    this->dequantized_qkv_weights.release();
    this->dequantized_o_weights.release();
    this->x.release();
    this->lm_head.reset();
}
*/
// ===============================================
// Externals for qwen3vl_npu
// ===============================================
gemma4e_npu::gemma4e_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L){

    this->load_vision_preprocess_parameters(config);
    this->load_audio_preprocess_parameters(config);
    this->_impl = new Impl(config, npu_instance, this,   MAX_L);
}

buffer<bf16> gemma4e_npu::forward(int ids){
    return this->_impl->forward(ids);
}

buffer<bf16> gemma4e_npu::prefill(std::vector<int>& ids, void* payload){
    try {
        buffer<bf16> result = this->_impl->prefill(ids, payload);
        return result;
    }
    catch (const std::runtime_error& e) {
        header_print("FLM", e.what());
        throw;
    }
}

void gemma4e_npu::set_context_length(int L){
    std::cout << "Setting context length is not supported for qwen3vl_npu!" << std::endl;
}

void gemma4e_npu::load_weights(Q4NX& q4nx){
    this->_impl->load_weights(q4nx);
}

void gemma4e_npu::update_max_length(uint32_t MAX_L){
    this->_impl->update_max_length(MAX_L);
}

void gemma4e_npu::clear_context(){
    this->_impl->clear_context();
}

int gemma4e_npu::checkpoint(){
    return this->_impl->checkpoint();
}

int gemma4e_npu::restore(){
    return this->_impl->restore();
}

std::unique_ptr<hybrid_engine_state> gemma4e_npu::new_state(){
    return this->_impl->new_state();
}

int gemma4e_npu::read_state(hybrid_engine_state& state, int kv_from){
    return this->_impl->read_state(state, kv_from);
}

int gemma4e_npu::write_state(const hybrid_engine_state& state){
    return this->_impl->write_state(state);
}

int gemma4e_npu::write_state_kv(const hybrid_engine_state& state){
    return this->_impl->write_state_kv(state);
}

extern "C" const flm_state_api* gemma4e_npu_state_api(void* engine){
    return hybrid_state_api<gemma4e_npu>(engine);
}

buffer<bf16> gemma4e_npu::get_k_cache(int layer_idx, int idx){
    return this->_impl->get_k_cache(layer_idx, idx);
}

buffer<bf16> gemma4e_npu::get_v_cache(int layer_idx, int idx){
    return this->_impl->get_v_cache(layer_idx, idx);
}

int gemma4e_npu::get_current_context_length(){
    return this->_impl->get_current_context_length();
}

gemma4e_npu::~gemma4e_npu(){
    delete this->_impl;
}
