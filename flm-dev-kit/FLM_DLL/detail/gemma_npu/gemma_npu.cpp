// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "gemma_npu_detail.hpp"

#include <cstdlib>
#include <filesystem>

// host attention for prompts whose attention work (keys seen, summed over the rows) is at most this (README "P3"): fresh
// prompts up to 423 tokens; FLM_GEMMA3_HOST_ATTN=0 turns it off, =<n> sets the limit
constexpr size_t GEMMA3_HOST_ATTN_LIMIT = 90000;

// up + gate as two runs over the halves of the channels, the host packs the first half while the array computes the second
// (README "Up and gate in two halves"); HRX syncs whole buffers, so there it stays one run with no host work during it
#if defined(FLM_USE_HRX)
constexpr bool GEMMA3_UPGATE_HALVES = false;
#else
constexpr bool GEMMA3_UPGATE_HALVES = true;
#endif

// the same two halves with the GLU kernel, on by default; FLM_GEMMA3_GLU_NPU=0 turns it off (README "GLU on the array")
constexpr bool GEMMA3_GLU_HALVES = true;

gemma_npu::Impl::Impl(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L)
    : config(config), npu(npu_instance){
    is_vlm = config.get<bool>("is_vlm", false);
    num_hidden_layers = config.get("num_hidden_layers");
    current_context_length = 0;
    D = config.get("hidden_size");
    DH = config.get("head_dim");
    DQ = config.get("head_dim") * config.get("num_attention_heads");
    DK = config.get("head_dim") * config.get("num_key_value_heads");
    DV = config.get("head_dim") * config.get("num_key_value_heads");
    INTERMEDIATE_SIZE = config.get("intermediate_size");
    HIDDEN_SIZE = config.get("intermediate_size");
    SLIDING_WINDOW = config.get("sliding_window");
    SLIDING_WINDOW_PATTERN = config.get("sliding_window_pattern");
    vocab_size = config.get("vocab_size");

    this->MAX_L = std::max(MAX_L, 8192);
    // make MAX_L a power of 2
    float log2_MAX_L = std::log2(this->MAX_L);
    if (log2_MAX_L != std::floor(log2_MAX_L)){
        this->MAX_L = 1 << ((int)std::floor(log2_MAX_L) + 1);
    }
    MAX_L = this->MAX_L; // synchronize MAX_L

    is_checkpoint_valid = false;

    mha_type_t mha_type = mha_d256_q2;

    this->sequence = std::make_unique<gemma_npu_sequence>(config, MAX_L);
    this->dequant_seq_generator =  std::make_unique<Dequant>(config);
    this->gemm_seq_generator = std::make_unique<Gemm>(config);
    this->mha_seq_generator = std::make_unique<MHA>(mha_type, 4);

    if (is_vlm){
        this->gemma_image_encoder = std::make_unique<GemmaImageEncoder>(config, npu);
    }

    layer_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "layer_lm.xclbin"));
    this->layer = layer_app_manager->create_app();
    this->sliding_layer = layer_app_manager->create_app();
    if (!this->npu->is_preemption_enabled()){
        this->layers_runs[0] = layer_app_manager->create_runlist();
        this->layers_runs[1] = layer_app_manager->create_runlist();
    }

    {
        const std::string bfp_xclbins[BFP_BUILDS] = {
            utils::path_join(config.exec_path, "xclbins", config.model_name, "dequant_mm_bfp.xclbin"),
            utils::path_join(config.exec_path, "xclbins", config.model_name, "dequant_mm_bfp_m64.xclbin"),
            utils::path_join(config.exec_path, "xclbins", config.model_name, "dequant_mm_bfp_m32.xclbin")};
        const char* bfp_env = std::getenv("FLM_GEMMA3_PREFILL_BFP");
        const bool bfp_off = bfp_env != nullptr && std::string(bfp_env) == "0";
        this->use_bfp = !bfp_off && std::filesystem::exists(bfp_xclbins[BFP_M128]) && std::filesystem::exists(bfp_xclbins[BFP_M64]);
        this->bfp_has_m32 = this->use_bfp && std::filesystem::exists(bfp_xclbins[BFP_M32]);
        const std::string glu_xclbins[BFP_BUILDS] = {
            "",
            utils::path_join(config.exec_path, "xclbins", config.model_name, "dequant_mm_bfp_glu_m64.xclbin"),
            utils::path_join(config.exec_path, "xclbins", config.model_name, "dequant_mm_bfp_glu_m32.xclbin")};
#if defined(FLM_USE_HRX)
        const bool glu_on = false;
#else
        const char* glu_env = std::getenv("FLM_GEMMA3_GLU_NPU");
        const bool glu_on = glu_env == nullptr || std::atoi(glu_env) != 0;
#endif
        const char* check_env = std::getenv("FLM_GEMMA3_BFP_CHECK");
        this->bfp_check = check_env != nullptr ? std::atoi(check_env) : 0;
        const char* host_attn_env = std::getenv("FLM_GEMMA3_HOST_ATTN");
        this->host_attn_limit = host_attn_env != nullptr ? (size_t)std::strtoull(host_attn_env, nullptr, 10) : GEMMA3_HOST_ATTN_LIMIT;
        this->attn_scale = 1.0f / std::sqrt(config.get<float>("query_pre_attn_scalar", (float)DH));
        if (this->use_bfp){
            const int builds = this->bfp_has_m32 ? BFP_BUILDS : BFP_M32;
            for (int v = 0; v < builds; v++){
                this->bfp_glu[v] = glu_on && v != BFP_M128 && std::filesystem::exists(glu_xclbins[v]);
                bfp_app_manager[v] = npu->register_xclbin(this->bfp_glu[v] ? glu_xclbins[v] : bfp_xclbins[v]);
                for (int kind = 0; kind < BFP_KINDS; kind++){
                    this->bfp_apps[v][kind] = bfp_app_manager[v]->create_app();
                }
            }
        }
        std::string prefill_kind = "dequant + mm";
        if (this->use_bfp){
            prefill_kind = this->bfp_has_m32 ? "block-float kernel, 128-row passes" : "block-float kernel";
            if (this->bfp_glu[BFP_M64] || this->bfp_glu[BFP_M32]){
                prefill_kind += std::string(", GLU on the array (") + (this->bfp_glu[BFP_M64] ? "256" : "") +
                                (this->bfp_glu[BFP_M64] && this->bfp_glu[BFP_M32] ? ", " : "") +
                                (this->bfp_glu[BFP_M32] ? "128" : "") + "-row passes)";
            }
        }
        header_print("FLM", "gemma3 prefill: " + prefill_kind);
    }
    if (!this->use_bfp){
        gemm_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "mm.xclbin"));
        this->q_proj = gemm_app_manager->create_app();
        this->k_proj = gemm_app_manager->create_app();
        this->v_proj = gemm_app_manager->create_app();
        this->o_proj = gemm_app_manager->create_app();
        this->up_proj = gemm_app_manager->create_app();
        this->gate_proj= gemm_app_manager->create_app();
        this->down_proj = gemm_app_manager->create_app();

        dequant_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "dequant.xclbin"));
        this->qkv_dequant = dequant_app_manager->create_app();
        this->o_dequant = dequant_app_manager->create_app();
        this->gate_dequant = dequant_app_manager->create_app();
        this->up_dequant = dequant_app_manager->create_app();
        this->down_dequant = dequant_app_manager->create_app();
        if (!this->npu->is_preemption_enabled()){
            this->dequant_all = dequant_app_manager->create_runlist();
        }
    }
    mha_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "attn.xclbin"));
    this->mha_engine = mha_app_manager->create_app();
    this->sliding_mha_engine = mha_app_manager->create_app();

    this->lm_head = layer_app_manager->create_app();

    // allocate all buffers
    rms_weights.resize(num_hidden_layers);
    proj_weights.resize(num_hidden_layers);
    kv_caches.resize(num_hidden_layers);
    kv_packed_valid.resize(num_hidden_layers);
    ring_zero_pending.assign(num_hidden_layers, 0);
    attn_mask.resize(num_hidden_layers);
    for (uint32_t i = 0; i < num_hidden_layers; i++) attn_mask[i] = !is_sliding_window(i);
    rope_rms_weights.resize(num_hidden_layers);

    size_t total_proj_weights =
          (config.get("num_attention_heads") * config.get("head_dim")) * config.get("hidden_size")
        + (config.get("num_key_value_heads") * config.get("head_dim")) * config.get("hidden_size") * 2
        + (config.get("num_attention_heads") * config.get("head_dim")) * config.get("hidden_size")
        + config.get("intermediate_size") * config.get("hidden_size") * 3;
    size_t total_proj_weights_size = total_proj_weights * 5 / 8;
    size_t kv_cache_size = (size_t)MAX_L * config.get("num_key_value_heads") * config.get("head_dim") * 2;

    for (size_t i = 0; i < num_hidden_layers; i++){
        proj_weights[i] = layer.create_bo_buffer<u8>(total_proj_weights_size);
        rms_weights[i] = layer.create_bo_buffer<bf16>(config.get("hidden_size") * 4);
        kv_caches[i] = layer.create_bo_buffer<bf16>(this->sequence->get_kv_bfp16_offset(is_sliding_window(i), 4));
        kv_packed_valid[i].assign((is_sliding_window(i) ? SLIDING_WINDOW : MAX_L) / KV_CHUNK, 0);
        rope_rms_weights[i] = layer.create_bo_buffer<bf16>(config.get("head_dim") * 3);
        this->kv_caches[i].sync_to_device();
    }
    this->sliding_temp_cache = this->mha_engine.create_bo_buffer<bf16>(kv_cache_size);
    x = layer.create_bo_buffer<bf16>(D);
    const size_t lm_head_rows = this->sequence->get_lm_head_in_layer_rows();
    this->logits = this->lm_head.create_bo_buffer<bf16>(lm_head_rows);
    this->logits_valid = buffer<bf16>(this->logits.data(), vocab_size);
    this->lm_head_weights = this->lm_head.create_bo_buffer<u8>(lm_head_rows * D * 5 / 8);
    this->lm_head_norm = this->lm_head.create_bo_buffer<bf16>(D);
    this->lm_head_unused = this->lm_head.create_bo_buffer<bf16>(D);

    this->K01_offset = sequence->get_k01_offset();
    this->K23_offset = sequence->get_k23_offset();
    this->V01_offset = sequence->get_v01_offset();
    this->V23_offset = sequence->get_v23_offset();
    this->sliding_K01_offset = SLIDING_WINDOW * config.get("num_key_value_heads") * config.get("head_dim") / 2 * 0;
    this->sliding_K23_offset = SLIDING_WINDOW * config.get("num_key_value_heads") * config.get("head_dim") / 2 * 1;
    this->sliding_V01_offset = SLIDING_WINDOW * config.get("num_key_value_heads") * config.get("head_dim") / 2 * 2;
    this->sliding_V23_offset = SLIDING_WINDOW * config.get("num_key_value_heads") * config.get("head_dim") / 2 * 3;
    this->set_context_length(0);
    this->embedding = std::make_unique<Embedding>(config.get("vocab_size"), config.get("hidden_size"));

    // the Q4_1 matrices of a layer buffer, in load_weights' order (5 bits a weight)
    this->w_off_q = 0;
    this->w_off_k = this->w_off_q + (size_t)DQ * D * 5 / 8;
    this->w_off_v = this->w_off_k + (size_t)DK * D * 5 / 8;
    this->w_off_o = this->w_off_v + (size_t)DV * D * 5 / 8;
    this->w_off_upgate = this->w_off_o + (size_t)D * DQ * 5 / 8;
    this->w_off_down = this->w_off_upgate + (size_t)2 * INTERMEDIATE_SIZE * D * 5 / 8;

    if (!this->use_bfp){
        this->dequanted_qkv_weights = this->qkv_dequant.create_bo_buffer<bf16>((size_t)D * (DQ + DK + DV));
        this->dequanted_o_weights = this->o_dequant.create_bo_buffer<bf16>((size_t)DQ * D);

        this->dequanted_up_weights = this->up_dequant.create_bo_buffer<bf16>((size_t)D * INTERMEDIATE_SIZE );
        this->dequanted_gate_weights = this->gate_dequant.create_bo_buffer<bf16>((size_t)D * INTERMEDIATE_SIZE );
        this->dequanted_down_weights = this->down_dequant.create_bo_buffer<bf16>((size_t)INTERMEDIATE_SIZE * D);

        this->dequant_seq_generator->generate_dequant_q4_1_seq(this->qkv_dequant.seq(),  D,  DQ + DK + DV, 0,              0);
        this->dequant_seq_generator->generate_dequant_q4_1_seq(this->o_dequant.seq(),    DQ, D, D * (DQ + DK + DV) * 5 / 8, 0);
        this->dequant_seq_generator->generate_dequant_q4_1_seq(this->up_dequant.seq(),   D,  INTERMEDIATE_SIZE , D * (DQ + DK + DV + DQ) * 5 / 8, 1);
        this->dequant_seq_generator->generate_dequant_q4_1_seq(this->gate_dequant.seq(), D,  INTERMEDIATE_SIZE , D * (DQ + DK + DV + DQ) * 5 / 8, 2);

        this->dequant_seq_generator->generate_dequant_q4_1_seq(this->down_dequant.seq(), INTERMEDIATE_SIZE, D, D * (DQ + DK + DV + DQ + 2 * INTERMEDIATE_SIZE) * 5 / 8,    0);
    }

    this->sequence->gen_lm_head_in_layer_seq(this->lm_head.seq());
    this->lm_head_run = this->lm_head.create_run(this->x, this->lm_head_weights, this->lm_head_norm, this->lm_head_unused, this->logits);
}

void reorder_cpy(u8* dst, buffer<u8>& src, const int col, const int vertical_blocks = 2){
    const int a_block_size = 32 * 256 * 5 / 8;
    const int blocks_per_row = col / 256;

    const int rows = src.size() / a_block_size / blocks_per_row;

    u8* dst_ptr = dst;
    std::vector<u8*> src_ptr(vertical_blocks);
    for (int i = 0; i < vertical_blocks; i++){
        src_ptr[i] = src.data() + i * a_block_size * blocks_per_row;
    }
    for (int r = 0; r < rows; r += vertical_blocks){
        for (int c = 0; c < blocks_per_row; c++){
            for (int i = 0; i < vertical_blocks; i++){
                memcpy(dst_ptr, src_ptr[i], a_block_size);
                dst_ptr += a_block_size;
                src_ptr[i] += a_block_size;
            }
        }
        for (int i = 0; i < vertical_blocks; i++){
            src_ptr[i] += (vertical_blocks - 1) * a_block_size * blocks_per_row;
            if (src_ptr[i] + a_block_size * blocks_per_row > src.end()){
                src_ptr[i] = src.data(); // useless padding
            }
        }
    }
}

void gemma_npu::Impl::load_weights(Q4NX& q4nx){
    // read qkv weights
    if (is_vlm){
        SafeTensors vision_weights(config.get<std::string>("vision_model_weight", ""));
        this->gemma_image_encoder->init_weights(vision_weights);
    }
    this->embedding->init_weights(&q4nx, "model.embed_tokens");
    q4nx.load_weights(this->final_rms_weight, "model.norm.weight");

    for (uint32_t layer_idx = 0; layer_idx < num_hidden_layers; layer_idx++){
        u8* w_ptr = this->proj_weights[layer_idx].data();
        u8* w_ptr_end = this->proj_weights[layer_idx].end();
        {
            LOG_VERBOSE(1, "Loading qkv weights");
            assert(w_ptr < w_ptr_end);
            buffer<u8> w_q;
            buffer<u8> w_k;
            buffer<u8> w_v;
            q4nx.load_weights(w_q, "model.layers." + std::to_string(layer_idx) + ".self_attn.q_proj.weight");
            q4nx.load_weights(w_k, "model.layers." + std::to_string(layer_idx) + ".self_attn.k_proj.weight");
            q4nx.load_weights(w_v, "model.layers." + std::to_string(layer_idx) + ".self_attn.v_proj.weight");
            LOG_VERBOSE(1, "Copying qkv weights to buffer");
            // memcpy(w_ptr, w_q.data(), DQ * D * 5 / 8);
            reorder_cpy(w_ptr, w_q, D);
            w_ptr += DQ * D * 5 / 8;
            reorder_cpy(w_ptr, w_k, D);
            w_ptr += DK * D * 5 / 8;
            reorder_cpy(w_ptr, w_v, D);
            w_ptr += DV * D * 5 / 8;
        }
        // read o weights
        {
            LOG_VERBOSE(1, "Loading o weights");
            assert(w_ptr < w_ptr_end);
            buffer<u8> w_o;
            q4nx.load_weights(w_o, "model.layers." + std::to_string(layer_idx) + ".self_attn.o_proj.weight");
            reorder_cpy(w_ptr, w_o, DQ);
            w_ptr += DQ * D * 5 / 8;
        }
        // read up weights
        {
            LOG_VERBOSE(1, "Loading up weights");
            assert(w_ptr < w_ptr_end);
            buffer<u8> w_up;
            buffer<u8> w_gate;
            q4nx.load_weights(w_up, "model.layers." + std::to_string(layer_idx) + ".mlp.up_proj.weight");
            q4nx.load_weights(w_gate, "model.layers." + std::to_string(layer_idx) + ".mlp.gate_proj.weight");
            // For every D rows, half is up, half is gate
            const int blocks = 1024 / 2 / 32 * (D / 256);
            const int chunk_size = blocks * 32 * 256 * 5 / 8;
            const int total_size = HIDDEN_SIZE * D * 5 / 8;
            const int phases = total_size / chunk_size;
            tensor_2d<u8> w_up_tensor(w_up, chunk_size, 0);
            tensor_2d<u8> w_gate_tensor(w_gate, chunk_size, 0);
            for (int i = 0; i < phases; i++){
                reorder_cpy(w_ptr, w_up_tensor[i], D);
                w_ptr += chunk_size;
                reorder_cpy(w_ptr, w_gate_tensor[i], D);
                w_ptr += chunk_size;
            }
        }
        // read down weights
        {
            LOG_VERBOSE(1, "Loading down weights");
            assert(w_ptr < w_ptr_end);
            buffer<u8> w_down;
            q4nx.load_weights(w_down, "model.layers." + std::to_string(layer_idx) + ".mlp.down_proj.weight");
            reorder_cpy(w_ptr, w_down, HIDDEN_SIZE);
            w_ptr += HIDDEN_SIZE * D * 5 / 8;
        }
        assert(w_ptr == w_ptr_end);
        // read rms weights
        {
            LOG_VERBOSE(1, "Loading rms weights");
            buffer<bf16> w_rms_pre;
            buffer<bf16> w_rms_post;
            buffer<bf16> w_rms_pre_mlp;
            buffer<bf16> w_rms_post_mlp;

            bf16* w_rms_ptr = this->rms_weights[layer_idx].data();
            q4nx.load_weights(w_rms_pre, "model.layers." + std::to_string(layer_idx) + ".input_layernorm.weight");
            q4nx.load_weights(w_rms_post, "model.layers." + std::to_string(layer_idx) + ".post_attention_layernorm.weight");
            q4nx.load_weights(w_rms_pre_mlp, "model.layers." + std::to_string(layer_idx) + ".pre_feedforward_layernorm.weight");
            q4nx.load_weights(w_rms_post_mlp, "model.layers." + std::to_string(layer_idx) + ".post_feedforward_layernorm.weight");

            // w_rms_post.memset(1);
            memcpy((unsigned char*)w_rms_ptr, w_rms_pre.data(), D * sizeof(bf16));
            w_rms_ptr += D;
            memcpy((unsigned char*)w_rms_ptr, w_rms_post.data(), D * sizeof(bf16));
            w_rms_ptr += D;
            memcpy((unsigned char*)w_rms_ptr, w_rms_pre_mlp.data(), D * sizeof(bf16));
            w_rms_ptr += D;
            memcpy((unsigned char*)w_rms_ptr, w_rms_post_mlp.data(), D * sizeof(bf16));
            w_rms_ptr += D;
        }
        // read attention norm weights
        {
            LOG_VERBOSE(1, "Loading attention norm weights");
            buffer<bf16> q_attn_norm;
            buffer<bf16> k_attn_norm;
            q4nx.load_weights(q_attn_norm, "model.layers." + std::to_string(layer_idx) + ".self_attn.q_norm.weight");
            q4nx.load_weights(k_attn_norm, "model.layers." + std::to_string(layer_idx) + ".self_attn.k_norm.weight");
            memcpy(this->rope_rms_weights[layer_idx].data() + DH, q_attn_norm.data(), DH * sizeof(bf16));
            memcpy(this->rope_rms_weights[layer_idx].data() + DH * 2, k_attn_norm.data(), DH * sizeof(bf16));
        }

        this->proj_weights[layer_idx].sync_to_device();
        this->rms_weights[layer_idx].sync_to_device();
        this->rope_rms_weights[layer_idx].sync_to_device();
    }
    {
        LOG_VERBOSE(1, "Loading lm head weights");
        buffer<u8> w_lm_head;
        q4nx.load_weights(w_lm_head, "lm_head.weight");
        reorder_cpy(this->lm_head_weights.data(), w_lm_head, D, 2);
        this->lm_head_weights.sync_to_device();
        memcpy(this->lm_head_norm.data(), this->final_rms_weight.data(), (size_t)D * sizeof(bf16));
        this->lm_head_norm.sync_to_device();
    }
    this->clear_context();
}

void gemma_npu::Impl::_set_rope_rms_weights(int idx){

    buffer<bf16> cos_buf_global(DH / 2);
    buffer<bf16> sin_buf_global(DH / 2);
    buffer<bf16> cos_buf_local(DH / 2);
    buffer<bf16> sin_buf_local(DH / 2);
    for (int j = 0; j < DH / 2; j++){
        cos_buf_global[j] = (bf16)cos(inv_freq[j] * idx);
        sin_buf_global[j] = (bf16)sin(inv_freq[j] * idx);
        cos_buf_local[j] = (bf16)cos(inv_freq_local[j] * idx);
        sin_buf_local[j] = (bf16)sin(inv_freq_local[j] * idx);
    }

    for (int i = 0; i < num_hidden_layers; i++){
        bool is_sliding = ((i + 1) % 6 != 0);
        bf16* w_rope_ptr = this->rope_rms_weights[i].data();
        if (is_sliding){
            memcpy(w_rope_ptr, cos_buf_local.data(), DH / 2 * sizeof(bf16));
            w_rope_ptr += DH / 2;
            memcpy(w_rope_ptr, sin_buf_local.data(), DH / 2 * sizeof(bf16));
        } else {
            memcpy(w_rope_ptr, cos_buf_global.data(), DH / 2 * sizeof(bf16));
            w_rope_ptr += DH / 2;
            memcpy(w_rope_ptr, sin_buf_global.data(), DH / 2 * sizeof(bf16));
        }
        this->rope_rms_weights[i].sync_to_device(DH);
    }
}

void gemma_npu::Impl::set_context_length(int L, bool defer_retire){
    this->current_context_length = L;
    this->dirty_rows = std::max(this->dirty_rows, static_cast<size_t>(L));

    this->sequence->gen_layer_seq(this->layer.seq(), L + 1, false);
    this->sequence->gen_layer_seq(this->sliding_layer.seq(), L + 1, true);
    this->_kv_bfp16_ensure(L + 1);

    this->_set_rope_rms_weights(L);

    if (!this->npu->is_preemption_enabled()){
#if !defined(FLM_USE_HRX)
        if (defer_retire){
            this->retire_pending = true;
            return;
        }
#endif
        this->_retire_layers_run();
        this->layers_run_stale = true;
    }
}

// the decode runlist for the current length (README "Decode runlist built when needed"): built only by its users
void gemma_npu::Impl::_build_layers_run(){
    this->_finish_retire();
    if (!this->layers_run_stale) return;
    for (uint32_t i = 0; i < num_hidden_layers; i++){
        if (is_sliding_window(i)){
            this->_layers_run().add(this->sliding_layer.create_run(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]));
        }
        else{
            this->_layers_run().add(this->layer.create_run(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]));
        }
    }
    this->layers_run_stale = false;
}

// README "Old decode runlist emptied while the next token runs"
void gemma_npu::Impl::_retire_layers_run(){
    this->retire_pending = false;
#if defined(FLM_USE_HRX)
    this->_layers_run().reset();
#else
    if (this->layers_run_stale) return;
    this->_free_retired_layers_run();
    this->layers_run_cur = 1 - this->layers_run_cur;
    this->layers_run_retired = true;
#endif
}

void gemma_npu::Impl::_finish_retire(){
    if (!this->retire_pending) return;
    this->_retire_layers_run();
    this->layers_run_stale = true;
}

void gemma_npu::Impl::_free_retired_layers_run(){
    if (!this->layers_run_retired) return;
    this->layers_runs[1 - this->layers_run_cur].reset();
    this->layers_run_retired = false;
}

// lm_head on the last prompt row; the next decode step's runlist is built while it runs, as in forward()
buffer<bf16> gemma_npu::Impl::_prefill_logits(buffer<bf16>& predict, int L_effective){
    this->_rms_norm(this->x, predict, this->final_rms_weight);
    this->x.sync_to_device(this->x.size());
    this->logits.sync_to_device(this->logits.size());
    this->lm_head_run.start();
    this->set_context_length(this->current_context_length + L_effective);
    this->_build_layers_run();
    flm::npu::wait_for_completion(this->lm_head_run, "lm_head_run");
    this->logits.sync_from_device(this->logits.size());
    return this->logits_valid;
}

buffer<bf16> gemma_npu::Impl::forward(int ids){
    this->embedding->forward(ids, this->x);
    this->x.sync_to_device(this->x.size());
    if (!this->npu->is_preemption_enabled()){
        this->_build_layers_run();
        this->_layers_run().execute();
        this->_free_retired_layers_run();
        flm::npu::wait_for_completion(this->_layers_run(), "layers_run");
    }
    else{
        for (uint32_t i = 0; i < num_hidden_layers; i++){
            if (is_sliding_window(i)){
                this->sliding_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]);
            }
            else{
                this->layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]);
            }
        }
    }

    this->x.sync_from_device(this->x.size());
    // buffer<bf16> logits = get_logits(this->x);
    this->_rms_norm(this->x, this->x, this->final_rms_weight);
    this->x.sync_to_device(this->x.size());
    this->lm_head_run.start();
    this->set_context_length(this->current_context_length + 1);
    this->_build_layers_run();
    flm::npu::wait_for_completion(this->lm_head_run, "lm_head_run");
    this->logits.sync_from_device(this->logits.size());
    return this->logits_valid;
}

buffer<bf16> gemma_npu::Impl::prefill(std::vector<int>& ids, void* payload){
#ifdef MVPREFILL
    header_print("warning", "Prefilling with Decoder, Slow!");
    return this->_prefill_with_mv(ids, payload);
#else
    if (this->use_bfp){
        return this->_prefill_with_bfp(ids, payload);
    }
    return this->_prefill_with_mm(ids, payload);
#endif
}

buffer<bf16> gemma_npu::Impl::_prefill_with_mv(std::vector<int>& ids, void* payload){
    this->_finish_clear();
    for (int i = 0; i < ids.size(); i++){
        this->embedding->forward(ids[i], this->x);
        this->x.sync_to_device();
        if (!this->npu->is_preemption_enabled()){
            this->_build_layers_run();
            this->_layers_run().execute();
            this->_free_retired_layers_run();
            flm::npu::wait_for_completion(this->_layers_run(), "layers_run");
        }
        else{
            for (uint32_t i = 0; i < num_hidden_layers; i++){
                if (is_sliding_window(i)){
                    this->sliding_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]);
                }
                else{
                    this->layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]);
                }
            }
        }
        this->set_context_length(this->current_context_length + 1);
    }
    this->x.sync_from_device();
    buffer<bf16> logits = get_logits(this->x);

    return logits;
}

void gemma_npu::Impl::_prefill_alloc(prefill_bufs& b, int rows){
    const size_t L = (size_t)rows;
    b.q = this->mha_engine.create_bo_buffer<bf16>(L * DQ);
    b.k = this->mha_engine.create_bo_buffer<bf16>(L * DK);
    b.v = this->mha_engine.create_bo_buffer<bf16>(L * DV);
    b.o = this->mha_engine.create_bo_buffer<bf16>(L * D);
    b.up = this->mha_engine.create_bo_buffer<bf16>(L * INTERMEDIATE_SIZE);
    b.gate = this->mha_engine.create_bo_buffer<bf16>(L * INTERMEDIATE_SIZE);
    if (!this->use_bfp){
        b.hid = this->mha_engine.create_bo_buffer<bf16>(L * INTERMEDIATE_SIZE);
    }
    b.x = this->mha_engine.create_bo_buffer<bf16>(L * D);
    b.attn_out = this->mha_engine.create_bo_buffer<bf16>(L * DQ);
    b.residual = buffer<bf16>(L * D);
    if (this->use_bfp){
        b.attn_host = buffer<bf16>(L * DQ);
    }
    b.rows = rows;
}

gemma_npu::Impl::prefill_bufs& gemma_npu::Impl::_prefill_buffers(int rows, prefill_bufs& local){
    if (rows > PREFILL_KEEP_ROWS){
        this->_prefill_alloc(local, rows);
        return local;
    }
    if (this->prefill_kept.rows < rows){
        this->kept_runs.clear();
        this->_prefill_alloc(this->prefill_kept, rows);
    }
    return this->prefill_kept;
}

void gemma_npu::Impl::_prefill_sequences(int L_padded, int L_begin_chunked, int L_end_chunked){
    // the dequant + mm apps exist only on that path; the block-float projections have their own sequences (_bfp_setup)
    if (!this->use_bfp && this->mm_seq_rows != L_padded){
        this->gemm_seq_generator->generate_seq(this->q_proj.seq(), L_padded, D, DQ, 0, false, Gemm::NO_Activation, 0);
        this->gemm_seq_generator->generate_seq(this->k_proj.seq(), L_padded, D, DK, D * DQ, false, Gemm::NO_Activation, 0);
        this->gemm_seq_generator->generate_seq(this->v_proj.seq(), L_padded, D, DV, D * (DQ + DK), false, Gemm::NO_Activation, 0);
        this->gemm_seq_generator->generate_seq(this->o_proj.seq(), L_padded, DQ, D, 0, false, Gemm::NO_Activation, 0);
        this->gemm_seq_generator->generate_seq(this->up_proj.seq(), L_padded, D, INTERMEDIATE_SIZE, 0, false, Gemm::NO_Activation, 0);
        this->gemm_seq_generator->generate_seq(this->gate_proj.seq(), L_padded, D, INTERMEDIATE_SIZE, 0, false, Gemm::GeLU, 0);
        this->gemm_seq_generator->generate_seq(this->down_proj.seq(), L_padded, INTERMEDIATE_SIZE, D, 0, false, Gemm::NO_Activation, 0);
        this->mm_seq_rows = L_padded;
    }
    if (this->mha_seq_begin != L_begin_chunked || this->mha_seq_end != L_end_chunked || this->mha_seq_max_l != MAX_L){
        this->mha_seq_generator->generate_mha_sequence(this->sliding_mha_engine.seq(), L_begin_chunked, L_end_chunked, MAX_L, true, SLIDING_WINDOW);
        this->mha_seq_generator->generate_mha_sequence(this->mha_engine.seq(), L_begin_chunked, L_end_chunked, MAX_L, false, SLIDING_WINDOW);
        this->mha_seq_begin = L_begin_chunked;
        this->mha_seq_end = L_end_chunked;
        this->mha_seq_max_l = MAX_L;
    }
}

buffer<bf16> gemma_npu::Impl::_prefill_with_mm(std::vector<int>& ids, void* payload){
    this->_finish_clear();
    const int L_MIN = 256;
    const int L_CHUNK_SIZE = this->mha_seq_generator->get_chunk_size();
    int L_in = ids.size();
    int L_begin = this->current_context_length;
    int L_end = L_begin + L_in;
    // get the L in product of 16
    int L_begin_chunked = (L_begin / L_CHUNK_SIZE) * L_CHUNK_SIZE;
    int L_offset = L_begin - L_begin_chunked;
    int L_end_chunked = L_begin_chunked + (L_in + L_offset + L_MIN - 1) / L_MIN * L_MIN;
    int L_padded = L_end_chunked - L_begin_chunked;

    int L_effective = L_end - L_begin;
    int sliding_l_begin = (L_begin_chunked - SLIDING_WINDOW) > 0 ? (L_begin_chunked - SLIDING_WINDOW) : 0;
    // the prompt's rows in the padded buffers are [L_offset, row_end)
    const int row_end = L_offset + L_effective;

    // The scratch window the sliding layers attend over is rebuilt from the rings on every call, but what an earlier call left in the
    // rows outside what it writes is not harmless to the kernel: start every prefill from zeros, so a prefill continued live and one
    // that follows a restored state see the same scratch.
    this->_zero_temp_cache();
    this->_prefill_sequences(L_padded, L_begin_chunked, L_end_chunked);

    prefill_bufs local_bufs;
    prefill_bufs& bufs = this->_prefill_buffers(L_padded, local_bufs);
    buffer<bf16>& buffer_q = bufs.q;
    buffer<bf16>& buffer_k = bufs.k;
    buffer<bf16>& buffer_v = bufs.v;
    buffer<bf16>& buffer_o = bufs.o;
    buffer<bf16>& buffer_up = bufs.up;
    buffer<bf16>& buffer_gate = bufs.gate;
    buffer<bf16>& buffer_hid = bufs.hid;
    buffer<bf16>& buffer_x = bufs.x;
    buffer<bf16>& buffer_attn_out = bufs.attn_out;
    buffer<bf16>& residual = bufs.residual;

    // a kept buffer still holds the last prompt: the rows of x and hid nothing writes in this call start zero, as in a new buffer
    auto zero_padding_rows = [&](buffer<bf16>& b, size_t width){
        memset(static_cast<void*>(b.data()), 0, (size_t)L_offset * width * sizeof(bf16));
        memset(static_cast<void*>(b.data() + (size_t)row_end * width), 0, (size_t)(L_padded - row_end) * width * sizeof(bf16));
        sync_rows_to(b, width, 0, L_offset);
        sync_rows_to(b, width, row_end, L_padded - row_end);
    };
    zero_padding_rows(buffer_x, D);
    zero_padding_rows(buffer_hid, INTERMEDIATE_SIZE);

    tensor_2d<bf16> tensor_residual(residual, D, L_offset);
    tensor_2d<bf16> tensor_x(buffer_x, D, L_offset);
    tensor_2d<bf16> tensor_attn_out(buffer_o, D, L_offset);

    tensor_2d<bf16> tensor_q(buffer_q, DQ, L_offset);
    tensor_2d<bf16> tensor_k(buffer_k, DK, L_offset);
    tensor_2d<bf16> tensor_up(buffer_up, INTERMEDIATE_SIZE, L_offset);
    tensor_2d<bf16> tensor_gate(buffer_gate, INTERMEDIATE_SIZE, L_offset);
    tensor_2d<bf16> tensor_hid(buffer_hid, INTERMEDIATE_SIZE, L_offset);
    // embedding
    buffer<bf16> image_embeddings;
    int image_counter = 0;
    buffer<bf16>* image_buffer = static_cast<buffer<bf16>*>(payload);
    if (is_vlm && image_buffer != nullptr){
        image_embeddings = this->gemma_image_encoder->encode(*image_buffer);
    }
    for (int i = 0; i < L_effective; i++){
        if (is_vlm && ids[i] == img_soft_token_id){
            assert(payload != nullptr);
            memcpy(tensor_residual[i].data(), image_embeddings.data() + image_counter * 256 * D, 256 * D * sizeof(bf16));
            i += 255;
            image_counter++;
        }
        else{
            this->embedding->forward(ids[i], tensor_residual[i]);
        }
    }

    for (int layer_idx = 0; layer_idx < num_hidden_layers; layer_idx++){
        tensor_2d<bf16> rms_w(this->rms_weights[layer_idx], D);
        tensor_2d<bf16> rope_rms_w(this->rope_rms_weights[layer_idx], DH);
        if (!this->npu->is_preemption_enabled()){
            this->dequant_all.reset();
            // step 1: dequant all weights
            auto dequant_0_run = this->qkv_dequant.create_run(this->dequanted_qkv_weights, this->proj_weights[layer_idx]);
            auto dequant_1_run = this->o_dequant.create_run(this->dequanted_o_weights, this->proj_weights[layer_idx]);
            auto dequant_2_run = this->up_dequant.create_run(this->dequanted_up_weights, this->proj_weights[layer_idx]);
            auto dequant_3_run = this->gate_dequant.create_run(this->dequanted_gate_weights, this->proj_weights[layer_idx]);
            auto dequant_4_run = this->down_dequant.create_run(this->dequanted_down_weights, this->proj_weights[layer_idx]);
            this->dequant_all.add(dequant_0_run);
            this->dequant_all.add(dequant_1_run);
            this->dequant_all.add(dequant_2_run);
            this->dequant_all.add(dequant_3_run);
            this->dequant_all.add(dequant_4_run);
            this->dequant_all.execute();
            // step 2: apply rms norm
            #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
            for (int i = 0; i < L_effective; i++){
                _rms_norm(tensor_x[i], tensor_residual[i], rms_w[0]);
            }
            sync_rows_to(buffer_x, D, L_offset, L_effective);
            flm::npu::wait_for_completion(this->dequant_all, "dequant_all");
        }
        else{
            auto dequant_0_run = this->qkv_dequant.create_run(this->dequanted_qkv_weights, this->proj_weights[layer_idx]);
            auto dequant_1_run = this->o_dequant.create_run(this->dequanted_o_weights, this->proj_weights[layer_idx]);
            auto dequant_2_run = this->up_dequant.create_run(this->dequanted_up_weights, this->proj_weights[layer_idx]);
            auto dequant_3_run = this->gate_dequant.create_run(this->dequanted_gate_weights, this->proj_weights[layer_idx]);
            auto dequant_4_run = this->down_dequant.create_run(this->dequanted_down_weights, this->proj_weights[layer_idx]);
            dequant_0_run.start();
            flm::npu::wait_for_completion(dequant_0_run, "dequant_0_run");
            dequant_1_run.start();
            flm::npu::wait_for_completion(dequant_1_run, "dequant_1_run");
            dequant_2_run.start();
            flm::npu::wait_for_completion(dequant_2_run, "dequant_2_run");
            dequant_3_run.start();
            flm::npu::wait_for_completion(dequant_3_run, "dequant_3_run");
            dequant_4_run.start();
            // step 2: apply rms norm
            #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
            for (int i = 0; i < L_effective; i++){
                _rms_norm(tensor_x[i], tensor_residual[i], rms_w[0]);
            }
            sync_rows_to(buffer_x, D, L_offset, L_effective);
            flm::npu::wait_for_completion(dequant_4_run, "dequant_4_run");
        }

        // step 3: qkv projection
        this->q_proj(buffer_q, buffer_x, this->dequanted_qkv_weights, dequanted_qkv_weights);
        auto run_k = this->k_proj.create_run(buffer_k, buffer_x, this->dequanted_qkv_weights);
        run_k.start();
        // Step 2: apply rope
        sync_rows_from(buffer_q, DQ, L_offset, L_effective);
        #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
        for (int ll = 0; ll < L_effective; ll++){
            _rope_rms(tensor_q[ll], ll + L_begin, rope_rms_w[1], layer_idx);
        }
        sync_rows_to(buffer_q, DQ, L_offset, L_effective);
        flm::npu::wait_for_completion(run_k, "run_k");
        sync_rows_from(buffer_k, DK, L_offset, L_effective);
        auto run_v = this->v_proj.create_run(buffer_v, buffer_x, this->dequanted_qkv_weights);
        run_v.start();
        #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
        for (int ll = 0; ll < L_effective; ll++){
            _rope_rms(tensor_k[ll], ll + L_begin, rope_rms_w[2], layer_idx);
        }
        sync_rows_to(buffer_k, DK, L_offset, L_effective);
        flm::npu::wait_for_completion(run_v, "run_v");
        sync_rows_from(buffer_v, DV, L_offset, L_effective);

        if (is_sliding_window(layer_idx)){
            fill_kv_cache_sliding(this->sliding_temp_cache, buffer_k, buffer_v, L_offset, L_begin, L_end, L_effective, sliding_l_begin, L_end_chunked, layer_idx);
        }
        else{
            fill_kv_cache(buffer_k, buffer_v, L_offset, L_begin, L_effective, layer_idx);
        }
        this->_kv_bfp16_invalidate_positions(layer_idx, L_begin, L_begin + L_effective);
        // Step 5: apply mha
        if (is_sliding_window(layer_idx)){
            this->sliding_mha_engine(buffer_attn_out, buffer_q, this->sliding_temp_cache);
        }
        else{
            this->mha_engine(buffer_attn_out, buffer_q, this->kv_caches[layer_idx]);
        }
        // Step 6: o projection
        this->o_proj(buffer_o, buffer_attn_out, this->dequanted_o_weights);
        sync_rows_from(buffer_o, D, L_offset, L_effective);
        #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
        for (int i = 0; i < L_effective; i++){
            // Step 7: past_attention_norm
            _rms_norm(tensor_attn_out[i], tensor_attn_out[i], rms_w[1]);
            // Step 8: residual add
            _residual_add(tensor_residual[i], tensor_residual[i], tensor_attn_out[i]);
            // Step 9: rms norm
            _rms_norm(tensor_x[i], tensor_residual[i], rms_w[2]);
        }
        sync_rows_to(buffer_x, D, L_offset, L_effective);
        // Step 10: up gate projection
        this->up_proj(buffer_up, buffer_x, this->dequanted_up_weights);
        sync_rows_from(buffer_up, INTERMEDIATE_SIZE, L_offset, L_effective);

        this->gate_proj(buffer_gate, buffer_x, this->dequanted_gate_weights);
        sync_rows_from(buffer_gate, INTERMEDIATE_SIZE, L_offset, L_effective);
        // Step 11: glu
        #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
        for (int i = 0; i < L_effective; i++){
            _elementwise_mul(tensor_hid[i], tensor_gate[i], tensor_up[i]);
        }
        sync_rows_to(buffer_hid, INTERMEDIATE_SIZE, L_offset, L_effective);

        // the in-place norm of step 7 wrote these rows of buffer_o: flush them before the down run writes buffer_o
        sync_rows_to(buffer_o, D, L_offset, L_effective);
        // Step 12: down projection
        this->down_proj(buffer_o, buffer_hid, this->dequanted_down_weights);
        sync_rows_from(buffer_o, D, L_offset, L_effective);
        #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
        for (int i = 0; i < L_effective; i++){
            // Step 13: post mlp norm
            _rms_norm(tensor_attn_out[i], tensor_attn_out[i], rms_w[3]);
            // Step 14: residual add
            _residual_add(tensor_residual[i], tensor_residual[i], tensor_attn_out[i]);
        }
        sync_rows_to(buffer_o, D, L_offset, L_effective);
    }

    buffer<bf16> predict = tensor_residual[L_effective - 1];
    LOG_VERBOSE(1, "predict: " << predict.size() << " " << predict.data());
    buffer<bf16> logits = _prefill_logits(predict, L_effective);

    return logits;
}

const gemma_npu_bfp::variant_t& gemma_npu::Impl::_bfp_variant(int build) const{
    using namespace gemma_npu_bfp;
    if (this->bfp_glu[build]){
        return build == BFP_M64 ? VARIANT_M64_GLU : VARIANT_M32_GLU;
    }
    return VARIANTS[build];
}

void gemma_npu::Impl::_bfp_setup(int variant, int rows){
    if (this->bfp_seq_rows[variant] == rows) return;
    using namespace gemma_npu_bfp;
    const variant_t& var = this->_bfp_variant(variant);
    npu_app* a = this->bfp_apps[variant];
    const size_t I = INTERMEDIATE_SIZE;
    generate_sequence(a[BFP_Q].seq(), rows, D, DQ, w_off_q, band_bytes(D), ACT_NONE, var);
    generate_sequence(a[BFP_K].seq(), rows, D, DK, w_off_k, band_bytes(D), ACT_NONE, var);
    generate_sequence(a[BFP_V].seq(), rows, D, DV, w_off_v, band_bytes(D), ACT_NONE, var);
    generate_sequence(a[BFP_O].seq(), rows, DQ, D, w_off_o, band_bytes(DQ), ACT_NONE, var);
    // up and gate alternate in 512-row bands: [up 0][gate 0][up 1][gate 1] ...; both in BFP_UP's run, or with halves the first
    // half of the bands in BFP_UP's run and the second half in BFP_GATE's
    const size_t up_off = w_off_upgate;
    const size_t gate_off = w_off_upgate + band_bytes(D);
    const size_t upgate_stride = 2 * band_bytes(D);
    if (this->bfp_glu[variant]){
        // the gelu(gate) * up product, all bands in BFP_UP's run, or with halves the second half of the bands in BFP_GATE's
        if (GEMMA3_GLU_HALVES){
            const uint32_t half = (uint32_t)(I / OUT_PER_PASS / 2);
            generate_glu_sequence(a[BFP_UP].seq(), rows, D, I, up_off, band_bytes(D), upgate_stride, var, 0, half);
            generate_glu_sequence(a[BFP_GATE].seq(), rows, D, I, up_off, band_bytes(D), upgate_stride, var, half);
        }
        else{
            generate_glu_sequence(a[BFP_UP].seq(), rows, D, I, up_off, band_bytes(D), upgate_stride, var);
        }
    }
    else if (GEMMA3_UPGATE_HALVES){
        const uint32_t half = (uint32_t)(I / OUT_PER_PASS / 2);
        generate_upgate_sequence(a[BFP_UP].seq(), rows, D, I, up_off, gate_off, upgate_stride, var, 0, half);
        generate_upgate_sequence(a[BFP_GATE].seq(), rows, D, I, up_off, gate_off, upgate_stride, var, half);
    }
    else{
        generate_upgate_sequence(a[BFP_UP].seq(), rows, D, I, up_off, gate_off, upgate_stride, var);
    }
    generate_sequence(a[BFP_DOWN].seq(), rows, I, D, w_off_down, band_bytes(I), ACT_NONE, var);
    this->bfp_seq_rows[variant] = rows;
}

// gate * up of the k slabs [slab_begin, slab_end) of down's input: read back the prompt rows of up and gate (whole rows: a
// line of the other half may have been pulled into the cache while the array was still writing it), pack those slabs, and
// flush them, one range per block of m rows (README "Up and gate in two halves"). Without `gate`, `up` holds the product the
// array computed (GLU on the array).
void gemma_npu::Impl::_bfp_mlp_pack(buffer<bf16>& up, buffer<bf16>* gate, buffer<u8>& mlp, int L_offset, int L_effective, int R,
                                    const gemma_npu_bfp::variant_t& var, size_t slab_begin, size_t slab_end){
    using namespace gemma_npu_bfp;
    const size_t I = INTERMEDIATE_SIZE;
    sync_rows_from(up, I, L_offset, L_effective);
    if (gate != nullptr){
        sync_rows_from(*gate, I, L_offset, L_effective);
        pack_tiles<true>(mlp.data(), reinterpret_cast<const uint16_t*>(gate->data()), reinterpret_cast<const uint16_t*>(up.data()),
                         L_offset, L_offset + L_effective, R, I, I, var, (int)TOTAL_OPENMP_THREAD, slab_begin, slab_end);
    }
    else{
        pack_tiles<false>(mlp.data(), reinterpret_cast<const uint16_t*>(up.data()), nullptr,
                          L_offset, L_offset + L_effective, R, I, I, var, (int)TOTAL_OPENMP_THREAD, slab_begin, slab_end);
    }
    const size_t slabs = I / K_PER_SLAB;
    const size_t blocks = (size_t)R / var.rows_per_core;
    for (size_t blk = 0; blk < blocks; blk++){
        mlp.sync_range_to_device_exact((blk * slabs + slab_begin) * var.slab_bytes(), (slab_end - slab_begin) * var.slab_bytes());
    }
}

gemma_npu::Impl::bfp_packed& gemma_npu::Impl::_bfp_buffers(int rows, bfp_packed& local){
    using gemma_npu_bfp::x_bytes;
    bfp_packed& p = rows > PREFILL_KEEP_ROWS ? local : this->bfp_kept;
    if (p.rows < rows){
        if (&p == &this->bfp_kept) this->kept_runs.clear();
        p.hidden = this->mha_engine.create_bo_buffer<u8>(x_bytes(rows, D));
        p.attn = this->mha_engine.create_bo_buffer<u8>(x_bytes(rows, DQ));
        p.mlp = this->mha_engine.create_bo_buffer<u8>(x_bytes(rows, INTERMEDIATE_SIZE));
        p.rows = rows;
    }
    return p;
}

// FLM_GEMMA3_BFP_CHECK: a few prompt rows of one projection against fp32 on the host (bf16 input as given, the Q4_1 weights
// dequantized exactly); 1 = summary at the end of the prefill, 2 = also one line per call
void gemma_npu::Impl::_bfp_check(int kind, int layer, const bf16* x, size_t ldx, const bf16* y, size_t ldy, size_t din,
                                 size_t dout, size_t w_off, size_t band_stride, bool gelu, int row0, int rows){
    static const char* names[BFP_KINDS] = {"q", "k", "v", "o", "up", "gate", "down"};
    std::vector<int> sample;
    for (int f = 0; f < 4; f++){
        const int r = row0 + (int)((int64_t)(rows - 1) * f / 3);
        if (std::find(sample.begin(), sample.end(), r) == sample.end()) sample.push_back(r);
    }
    const uint8_t* matrix = this->proj_weights[layer].data() + w_off;
    std::vector<float> xs(sample.size() * din);
    for (size_t s = 0; s < sample.size(); s++){
        for (size_t kk = 0; kk < din; kk++) xs[s * din + kk] = (float)x[(size_t)sample[s] * ldx + kk];
    }
    double dot = 0.0, yy = 0.0, rr = 0.0, sum_err = 0.0, sum_abs = 0.0;
    #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD) reduction(+: dot, yy, rr, sum_err, sum_abs)
    for (int n = 0; n < (int)dout; n++){
        std::vector<float> w(din);
        for (size_t kk = 0; kk < din; kk++) w[kk] = gemma_npu_bfp::q41_weight(matrix, band_stride, din, n, kk);
        for (size_t s = 0; s < sample.size(); s++){
            double acc = 0.0;
            for (size_t kk = 0; kk < din; kk++) acc += (double)xs[s * din + kk] * w[kk];
            if (gelu) acc = 0.5 * acc * (1.0 + std::tanh(0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)));
            const double got = (float)y[(size_t)sample[s] * ldy + n];
            dot += got * acc; yy += got * got; rr += acc * acc;
            sum_err += got - acc; sum_abs += std::fabs(got - acc);
        }
    }
    const double cos = (yy > 0 && rr > 0) ? dot / std::sqrt(yy * rr) : 1.0;
    const double ratio = sum_abs > 0 ? sum_err / sum_abs : 0.0;
    bfp_check_stats& st = this->bfp_check_acc[kind];
    st.min_cos = std::min(st.min_cos, cos);
    st.sum_cos += cos;
    st.max_ratio = std::max(st.max_ratio, std::fabs(ratio));
    st.calls++;
    if (this->bfp_check >= 2){
        std::cerr << "BFP_CHECK layer " << layer << " " << names[kind] << " cos " << cos << " mean_err/mean_abs " << ratio << std::endl;
    }
}

gemma_npu_hattn::layer_io gemma_npu::Impl::_host_attention(int layer_idx, bool sliding, buffer<bf16>& q, buffer<bf16>& out, int L_offset, int L_begin, int L_effective){
    gemma_npu_hattn::layer_io io;
    io.q = reinterpret_cast<const uint16_t*>(q.data()) + (size_t)L_offset * DQ;
    io.q_pitch = DQ;
    io.out = reinterpret_cast<uint16_t*>(out.data()) + (size_t)L_offset * DQ;
    io.out_pitch = DQ;
    // sliding layers read the linear window the fill built (the ring may already hold the prompt's own rows)
    io.kv = reinterpret_cast<const uint16_t*>(sliding ? this->sliding_temp_cache.data() : this->kv_caches[layer_idx].data());
    io.k_off[0] = this->K01_offset;
    io.k_off[1] = this->K23_offset;
    io.v_off[0] = this->V01_offset;
    io.v_off[1] = this->V23_offset;
    io.rows = L_effective;
    io.pos0 = L_begin;
    io.key_begin = sliding ? std::max(0, L_begin - SLIDING_WINDOW + 1) : 0;
    io.window = sliding ? SLIDING_WINDOW : 0;
    io.scale = this->attn_scale;
    gemma_npu_hattn::attention(io, (int)TOTAL_OPENMP_THREAD);
    return io;
}

// check mode: 4 prompt rows x all query heads of the host attention against fp64, and the NPU kernel's output on the same
// inputs (npu_out, read back) against the host's
void gemma_npu::Impl::_attn_check(const gemma_npu_hattn::layer_io& io, const buffer<bf16>* npu_out, int L_offset){
    using namespace gemma_npu_hattn;
    const int heads = (int)(DQ / HEAD_DIM);
    double acc[2][5] = {{0}};   // dot, aa, bb, sum err, sum abs err
    std::vector<double> ref(HEAD_DIM);
    for (int f = 0; f < 4; f++){
        const int r = (int)((int64_t)(io.rows - 1) * f / 3);
        for (int h = 0; h < heads; h++){
            reference_row(io, r, h, ref.data());
            const uint16_t* host = io.out + (size_t)r * io.out_pitch + (size_t)h * HEAD_DIM;
            const bf16* npu = npu_out ? npu_out->data() + (size_t)(L_offset + r) * DQ + (size_t)h * HEAD_DIM : nullptr;
            for (int c = 0; c < HEAD_DIM; c++){
                const double hv = bf16_to_f32(host[c]);
                const double pairs[2][2] = {{hv, ref[c]}, {npu ? (double)(float)npu[c] : hv, hv}};
                for (int a = 0; a < 2; a++){
                    const double x = pairs[a][0], y = pairs[a][1];
                    acc[a][0] += x * y; acc[a][1] += x * x; acc[a][2] += y * y;
                    acc[a][3] += x - y; acc[a][4] += std::fabs(x - y);
                }
            }
        }
    }
    for (int a = 0; a < (npu_out ? 2 : 1); a++){
        const double cos = (acc[a][1] > 0 && acc[a][2] > 0) ? acc[a][0] / std::sqrt(acc[a][1] * acc[a][2]) : 1.0;
        const double ratio = acc[a][4] > 0 ? acc[a][3] / acc[a][4] : 0.0;
        bfp_check_stats& st = this->attn_check_acc[a];
        st.min_cos = std::min(st.min_cos, cos);
        st.sum_cos += cos;
        st.max_ratio = std::max(st.max_ratio, std::fabs(ratio));
        st.calls++;
    }
}

template <typename... Bufs>
flm_rt::run gemma_npu::Impl::_prefill_run(npu_app& app, int layer, bool keep, Bufs&... args){
#if !defined(FLM_USE_HRX)
    if (keep){
        std::vector<kept_run>& runs = this->kept_runs[&app];
        runs.resize(num_hidden_layers);
        kept_run& kept = runs[layer];
        std::vector<flm_rt::bo> bos = {args.bo()...};
        if (kept.version != app.seq()->sequence_version() || kept.bos != bos){
            kept.run = app.create_run(args...);
            kept.version = app.seq()->sequence_version();
            kept.bos = std::move(bos);
        }
        return kept.run;
    }
#endif
    return app.create_run(args...);
}

// npu_app::operator() on a kept run
template <typename... Bufs>
void gemma_npu::Impl::_prefill_call(npu_app& app, int layer, bool keep, Bufs&... args){
    flm_rt::run run = this->_prefill_run(app, layer, keep, args...);
    run.start();
    const ert_cmd_state state = run.wait();
    flm::npu::require_completed_ert_state(flm::npu::to_ert_cmd_state(state), app.completion_where("operator()"));
}

buffer<bf16> gemma_npu::Impl::_prefill_with_bfp(std::vector<int>& ids, void* payload){
    using namespace gemma_npu_bfp;
    const int L_MIN = 256;
    const int L_CHUNK_SIZE = this->mha_seq_generator->get_chunk_size();
    int L_in = ids.size();
    int L_begin = this->current_context_length;
    int L_end = L_begin + L_in;
    int L_begin_chunked = (L_begin / L_CHUNK_SIZE) * L_CHUNK_SIZE;
    int L_offset = L_begin - L_begin_chunked;
    int L_end_chunked = L_begin_chunked + (L_in + L_offset + L_MIN - 1) / L_MIN * L_MIN;
    int L_padded = L_end_chunked - L_begin_chunked;

    int L_effective = L_end - L_begin;
    int sliding_l_begin = (L_begin_chunked - SLIDING_WINDOW) > 0 ? (L_begin_chunked - SLIDING_WINDOW) : 0;
    // the prompt's rows in the padded buffers are [L_offset, row_end)
    const int row_end = L_offset + L_effective;

    // 128-row passes when the prompt's rows fit in 128 (attention still runs on L_padded rows); 256-row passes when they save a
    // 512-row pass (up to 768 padded rows); README "Prefill on the block-float kernel (P2)"
    int variant = BFP_M128;
    if (this->bfp_has_m32 && row_end <= (int)VARIANT_M32.pass_rows()){
        variant = BFP_M32;
    }
    else if (L_padded <= 768 && L_padded % 512 == 256){
        variant = BFP_M64;
    }
    const variant_t& var = VARIANTS[variant];
    const int gemm_rows = variant == BFP_M32 ? row_end : L_padded;
    const int R = (gemm_rows + (int)var.pass_rows() - 1) / (int)var.pass_rows() * (int)var.pass_rows();
    npu_app* apps = this->bfp_apps[variant];
    const bool glu = this->bfp_glu[variant];
    const int threads = (int)TOTAL_OPENMP_THREAD;

    // host attention when the prompt's attention work is small: no switch into attn.xclbin and back in any layer
    const size_t attn_work = (size_t)L_effective * L_begin + (size_t)L_effective * (L_effective + 1) / 2;
    const bool host_attn = this->host_attn_limit > 0 && attn_work <= this->host_attn_limit;

    this->_zero_temp_cache();
    if (!host_attn || this->bfp_check){
        this->_prefill_sequences(L_padded, L_begin_chunked, L_end_chunked);
    }
    this->_bfp_setup(variant, R);

    prefill_bufs local_bufs;
    // the attention kernel reads L_padded rows of q and writes L_padded rows of its output, even when R is smaller
    prefill_bufs& bufs = this->_prefill_buffers(std::max(R, L_padded), local_bufs);
    bfp_packed local_packed;
    bfp_packed& packed = this->_bfp_buffers(R, local_packed);
    const bool keep = &bufs == &this->prefill_kept && &packed == &this->bfp_kept;
    buffer<bf16>& buffer_q = bufs.q;
    buffer<bf16>& buffer_k = bufs.k;
    buffer<bf16>& buffer_v = bufs.v;
    buffer<bf16>& buffer_o = bufs.o;
    buffer<bf16>& buffer_up = bufs.up;
    buffer<bf16>& buffer_gate = bufs.gate;
    buffer<bf16>& buffer_x = bufs.x;
    buffer<bf16>& buffer_attn_out = bufs.attn_out;
    buffer<bf16>& residual = bufs.residual;

    tensor_2d<bf16> tensor_residual(residual, D, L_offset);
    tensor_2d<bf16> tensor_x(buffer_x, D, L_offset);
    tensor_2d<bf16> tensor_attn_out(buffer_o, D, L_offset);
    tensor_2d<bf16> tensor_q(buffer_q, DQ, L_offset);
    tensor_2d<bf16> tensor_k(buffer_k, DK, L_offset);

    // the packed inputs: rows outside the prompt become zero blocks, so the padding rows of every output are zero
    auto pack = [&](buffer<u8>& dst, const buffer<bf16>& src, size_t width){
        pack_tiles<false>(dst.data(), reinterpret_cast<const uint16_t*>(src.data()), nullptr, L_offset, row_end, R, width, width, var, threads);
        dst.sync_to_device(x_bytes(R, width));
    };
    auto check = [&](int kind, int layer, const buffer<bf16>& x, size_t din, const buffer<bf16>& y, size_t dout, size_t w_off,
                     size_t stride, bool gelu){
        if (this->bfp_check) _bfp_check(kind, layer, x.data(), din, y.data(), dout, din, dout, w_off, stride, gelu, L_offset, L_effective);
    };

    buffer<bf16> image_embeddings;
    int image_counter = 0;
    buffer<bf16>* image_buffer = static_cast<buffer<bf16>*>(payload);
    if (is_vlm && image_buffer != nullptr){
        image_embeddings = this->gemma_image_encoder->encode(*image_buffer);
    }
    for (int i = 0; i < L_effective; i++){
        if (is_vlm && ids[i] == img_soft_token_id){
            assert(payload != nullptr);
            memcpy(tensor_residual[i].data(), image_embeddings.data() + image_counter * 256 * D, 256 * D * sizeof(bf16));
            i += 255;
            image_counter++;
        }
        else{
            this->embedding->forward(ids[i], tensor_residual[i]);
        }
    }

    for (int layer_idx = 0; layer_idx < (int)num_hidden_layers; layer_idx++){
        tensor_2d<bf16> rms_w(this->rms_weights[layer_idx], D);
        tensor_2d<bf16> rope_rms_w(this->rope_rms_weights[layer_idx], DH);
        buffer<u8>& weights = this->proj_weights[layer_idx];

        // pre-attention norm, then q / k / v from one packed x
        #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
        for (int i = 0; i < L_effective; i++){
            _rms_norm(tensor_x[i], tensor_residual[i], rms_w[0]);
        }
        pack(packed.hidden, buffer_x, D);
        flm_rt::run run_q = _prefill_run(apps[BFP_Q], layer_idx, keep, buffer_q, packed.hidden, weights);
        run_q.start();
        this->_ring_zero_layer(layer_idx);
        flm::npu::wait_for_completion(run_q, "run_q");
        flm_rt::run run_k = _prefill_run(apps[BFP_K], layer_idx, keep, buffer_k, packed.hidden, weights);
        run_k.start();
        sync_rows_from(buffer_q, DQ, L_offset, L_effective);
        check(BFP_Q, layer_idx, buffer_x, D, buffer_q, DQ, w_off_q, band_bytes(D), false);
        #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
        for (int ll = 0; ll < L_effective; ll++){
            _rope_rms(tensor_q[ll], ll + L_begin, rope_rms_w[1], layer_idx);
        }
        sync_rows_to(buffer_q, DQ, L_offset, L_effective);
        flm::npu::wait_for_completion(run_k, "run_k");
        sync_rows_from(buffer_k, DK, L_offset, L_effective);
        check(BFP_K, layer_idx, buffer_x, D, buffer_k, DK, w_off_k, band_bytes(D), false);
        flm_rt::run run_v = _prefill_run(apps[BFP_V], layer_idx, keep, buffer_v, packed.hidden, weights);
        run_v.start();
        #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
        for (int ll = 0; ll < L_effective; ll++){
            _rope_rms(tensor_k[ll], ll + L_begin, rope_rms_w[2], layer_idx);
        }
        sync_rows_to(buffer_k, DK, L_offset, L_effective);
        flm::npu::wait_for_completion(run_v, "run_v");
        sync_rows_from(buffer_v, DV, L_offset, L_effective);
        check(BFP_V, layer_idx, buffer_x, D, buffer_v, DV, w_off_v, band_bytes(D), false);

        const bool npu_attn = !host_attn || this->bfp_check;
        if (is_sliding_window(layer_idx)){
            fill_kv_cache_sliding(this->sliding_temp_cache, buffer_k, buffer_v, L_offset, L_begin, L_end, L_effective, sliding_l_begin, L_end_chunked, layer_idx, npu_attn);
        }
        else{
            fill_kv_cache(buffer_k, buffer_v, L_offset, L_begin, L_effective, layer_idx);
            if (host_attn && L_begin > 0){
                // the rows before the prompt were written by the array (decode): read them back
                const size_t offsets[4] = {this->K01_offset, this->K23_offset, this->V01_offset, this->V23_offset};
                this->_kv_rows_sync(this->kv_caches[layer_idx], offsets, 0, L_begin, false);
            }
        }
        this->_kv_bfp16_invalidate_positions(layer_idx, L_begin, L_begin + L_effective);
        if (npu_attn){
            if (is_sliding_window(layer_idx)){
                _prefill_call(this->sliding_mha_engine, layer_idx, keep, buffer_attn_out, buffer_q, this->sliding_temp_cache);
            }
            else{
                _prefill_call(this->mha_engine, layer_idx, keep, buffer_attn_out, buffer_q, this->kv_caches[layer_idx]);
            }
            sync_rows_from(buffer_attn_out, DQ, L_offset, L_effective);
        }
        if (host_attn){
            const gemma_npu_hattn::layer_io io = _host_attention(layer_idx, is_sliding_window(layer_idx), buffer_q, bufs.attn_host, L_offset, L_begin, L_effective);
            if (this->bfp_check) _attn_check(io, &buffer_attn_out, L_offset);
        }
        buffer<bf16>& attn_src = host_attn ? bufs.attn_host : buffer_attn_out;

        // o from the packed attention output
        pack(packed.attn, attn_src, DQ);
        _prefill_call(apps[BFP_O], layer_idx, keep, buffer_o, packed.attn, weights);
        sync_rows_from(buffer_o, D, L_offset, L_effective);
        check(BFP_O, layer_idx, attn_src, DQ, buffer_o, D, w_off_o, band_bytes(DQ), false);
        #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
        for (int i = 0; i < L_effective; i++){
            _rms_norm(tensor_attn_out[i], tensor_attn_out[i], rms_w[1]);
            _residual_add(tensor_residual[i], tensor_residual[i], tensor_attn_out[i]);
            _rms_norm(tensor_x[i], tensor_residual[i], rms_w[2]);
        }
        // the in-place norm above wrote these rows of buffer_o: flush them before the down run writes buffer_o
        sync_rows_to(buffer_o, D, L_offset, L_effective);

        // up and gate (GELU on the core) from one packed x, gate * up packed into down's input, then down. With halves, the
        // packing of the first half's slabs runs while the array computes the second half. With the GLU build the array writes
        // gate * up itself (into buffer_up)
        pack(packed.hidden, buffer_x, D);
        const size_t mlp_slabs = INTERMEDIATE_SIZE / K_PER_SLAB;
        if (glu && GEMMA3_GLU_HALVES){
            flm_rt::run run_first = _prefill_run(apps[BFP_UP], layer_idx, keep, buffer_up, packed.hidden, weights);
            flm_rt::run run_second = _prefill_run(apps[BFP_GATE], layer_idx, keep, buffer_up, packed.hidden, weights);
            run_first.start();
            run_second.start();
            flm::npu::wait_for_completion(run_first, "run_glu_first");
            _bfp_mlp_pack(buffer_up, nullptr, packed.mlp, L_offset, L_effective, R, var, 0, mlp_slabs / 2);
            flm::npu::wait_for_completion(run_second, "run_glu_second");
            _bfp_mlp_pack(buffer_up, nullptr, packed.mlp, L_offset, L_effective, R, var, mlp_slabs / 2, mlp_slabs);
        }
        else if (glu){
            _prefill_call(apps[BFP_UP], layer_idx, keep, buffer_up, packed.hidden, weights);
            _bfp_mlp_pack(buffer_up, nullptr, packed.mlp, L_offset, L_effective, R, var, 0, mlp_slabs);
        }
        else if (GEMMA3_UPGATE_HALVES){
            flm_rt::run run_first = _prefill_run(apps[BFP_UP], layer_idx, keep, buffer_up, packed.hidden, weights, buffer_gate);
            flm_rt::run run_second = _prefill_run(apps[BFP_GATE], layer_idx, keep, buffer_up, packed.hidden, weights, buffer_gate);
            run_first.start();
            run_second.start();
            flm::npu::wait_for_completion(run_first, "run_upgate_first");
            _bfp_mlp_pack(buffer_up, &buffer_gate, packed.mlp, L_offset, L_effective, R, var, 0, mlp_slabs / 2);
            flm::npu::wait_for_completion(run_second, "run_upgate_second");
            _bfp_mlp_pack(buffer_up, &buffer_gate, packed.mlp, L_offset, L_effective, R, var, mlp_slabs / 2, mlp_slabs);
        }
        else{
            _prefill_call(apps[BFP_UP], layer_idx, keep, buffer_up, packed.hidden, weights, buffer_gate);
            sync_rows_from(buffer_up, INTERMEDIATE_SIZE, L_offset, L_effective);
            sync_rows_from(buffer_gate, INTERMEDIATE_SIZE, L_offset, L_effective);
            pack_tiles<true>(packed.mlp.data(), reinterpret_cast<const uint16_t*>(buffer_gate.data()),
                             reinterpret_cast<const uint16_t*>(buffer_up.data()), L_offset, row_end, R, INTERMEDIATE_SIZE,
                             INTERMEDIATE_SIZE, var, threads);
            packed.mlp.sync_to_device(x_bytes(R, INTERMEDIATE_SIZE));
        }
        if (!glu){
            check(BFP_UP, layer_idx, buffer_x, D, buffer_up, INTERMEDIATE_SIZE, w_off_upgate, 2 * band_bytes(D), false);
            check(BFP_GATE, layer_idx, buffer_x, D, buffer_gate, INTERMEDIATE_SIZE, w_off_upgate + band_bytes(D), 2 * band_bytes(D), true);
        }
        flm_rt::run run_down = _prefill_run(apps[BFP_DOWN], layer_idx, keep, buffer_o, packed.mlp, weights);
        run_down.start();
        this->_finish_retire();
        flm::npu::wait_for_completion(run_down, "run_down");
        sync_rows_from(buffer_o, D, L_offset, L_effective);
        if (this->bfp_check && glu){
            check(BFP_DOWN, layer_idx, buffer_up, INTERMEDIATE_SIZE, buffer_o, D, w_off_down, band_bytes(INTERMEDIATE_SIZE), false);
        }
        else if (this->bfp_check){
            // down's input is the bf16 product the packer rounded (gate * up, half to even)
            buffer<bf16> hid((size_t)R * INTERMEDIATE_SIZE);
            for (int r = L_offset; r < row_end; r++){
                for (size_t n = 0; n < INTERMEDIATE_SIZE; n++){
                    const size_t at = (size_t)r * INTERMEDIATE_SIZE + n;
                    const uint16_t bits = bf16_rne_scalar((float)buffer_gate[at] * (float)buffer_up[at]);
                    memcpy(static_cast<void*>(&hid[at]), &bits, 2);
                }
            }
            check(BFP_DOWN, layer_idx, hid, INTERMEDIATE_SIZE, buffer_o, D, w_off_down, band_bytes(INTERMEDIATE_SIZE), false);
        }
        #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
        for (int i = 0; i < L_effective; i++){
            _rms_norm(tensor_attn_out[i], tensor_attn_out[i], rms_w[3]);
            _residual_add(tensor_residual[i], tensor_residual[i], tensor_attn_out[i]);
        }
        sync_rows_to(buffer_o, D, L_offset, L_effective);
    }

    if (this->bfp_check){
        static const char* names[BFP_KINDS] = {"q", "k", "v", "o", "up", "gate", "down"};
        for (int kind = 0; kind < BFP_KINDS; kind++){
            const bfp_check_stats& st = this->bfp_check_acc[kind];
            if (st.calls == 0) continue;
            std::cerr << "BFP_CHECK " << names[kind] << ": calls " << st.calls << ", cos min " << st.min_cos << " mean "
                      << st.sum_cos / st.calls << ", max |mean_err/mean_abs| " << st.max_ratio << std::endl;
            this->bfp_check_acc[kind] = bfp_check_stats();
        }
        static const char* attn_names[2] = {"attention host vs fp64", "attention NPU kernel vs host"};
        for (int a = 0; a < 2; a++){
            const bfp_check_stats& st = this->attn_check_acc[a];
            if (st.calls == 0) continue;
            std::cerr << "BFP_CHECK " << attn_names[a] << ": calls " << st.calls << ", cos min " << st.min_cos << " mean "
                      << st.sum_cos / st.calls << ", max |mean_err/mean_abs| " << st.max_ratio << std::endl;
            this->attn_check_acc[a] = bfp_check_stats();
        }
    }

    this->_finish_clear();
    buffer<bf16> predict = tensor_residual[L_effective - 1];
    buffer<bf16> logits = _prefill_logits(predict, L_effective);
    return logits;
}

buffer<bf16> gemma_npu::Impl::get_k_cache(int layer_idx, int idx){
    buffer<bf16> k_cache(DK);
    if (is_sliding_window(layer_idx)){
        if (idx < this->current_context_length - SLIDING_WINDOW){
            header_print("warning", "Out of sliding window range!");
            k_cache.memset((bf16)0.0f);
        }
        this->kv_caches[layer_idx].sync_from_device();
        bf16* k_cache_ptr = this->kv_caches[layer_idx].data();
        uint32_t read_ptr = idx % SLIDING_WINDOW;
        uint32_t offset = read_ptr * DK / 2;
        uint32_t k23_offset = SLIDING_WINDOW * DK / 2;
        memcpy(static_cast<void*>(k_cache.data()), static_cast<void*>(k_cache_ptr + offset), DK / 2 * sizeof(bf16));
        memcpy(static_cast<void*>(k_cache.data() + DK / 2), static_cast<void*>(k_cache_ptr + offset + k23_offset), DK / 2 * sizeof(bf16));
    }
    else{
        this->kv_caches[layer_idx].sync_from_device();
        bf16* k_cache_ptr = this->kv_caches[layer_idx].data();
        uint32_t offset = idx * DK / 2;
        memcpy(static_cast<void*>(k_cache.data()), static_cast<void*>(k_cache_ptr + offset), DK / 2 * sizeof(bf16));
        memcpy(static_cast<void*>(k_cache.data() + DK / 2), static_cast<void*>(k_cache_ptr + offset + K23_offset), DK / 2 * sizeof(bf16));
    }
    return k_cache;
}

buffer<bf16> gemma_npu::Impl::get_v_cache(int layer_idx, int idx){
    buffer<bf16> v_cache(DV);
    if (is_sliding_window(layer_idx)){
        if (idx < this->current_context_length - SLIDING_WINDOW){
            header_print("warning", "Out of sliding window range!");
            v_cache.memset((bf16)0.0f);
        }
        this->kv_caches[layer_idx].sync_from_device();
        bf16* v_cache_ptr = this->kv_caches[layer_idx].data();
        uint32_t read_ptr = idx % SLIDING_WINDOW;
        uint32_t offset = read_ptr * DV / 2;
        uint32_t v23_offset = SLIDING_WINDOW * DV / 2 * 3;
        uint32_t v01_offset = SLIDING_WINDOW * DV;
        memcpy(static_cast<void*>(v_cache.data()), static_cast<void*>(v_cache_ptr + offset + v01_offset), DV / 2 * sizeof(bf16));
        memcpy(static_cast<void*>(v_cache.data() + DV / 2), static_cast<void*>(v_cache_ptr + offset + v23_offset), DV / 2 * sizeof(bf16));
    }
    else{
        this->kv_caches[layer_idx].sync_from_device();
        bf16* v_cache_ptr = this->kv_caches[layer_idx].data();
        uint32_t offset = idx * DH * 2;
        memcpy(static_cast<void*>(v_cache.data()), static_cast<void*>(v_cache_ptr + offset + V01_offset), DV / 2 * sizeof(bf16));
        memcpy(static_cast<void*>(v_cache.data() + DV / 2), static_cast<void*>(v_cache_ptr + offset + V23_offset), DV / 2 * sizeof(bf16));
    }
    return v_cache;
}

buffer<bf16> gemma_npu::Impl::get_logits(buffer<bf16>& predict){
    this->_rms_norm(this->x, predict, this->final_rms_weight);
    this->x.sync_to_device(this->x.size());
    this->logits.sync_to_device(this->logits.size());
    this->lm_head_run.start();
    flm::npu::wait_for_completion(this->lm_head_run, "lm_head_run");
    this->logits.sync_from_device(this->logits.size());
    return this->logits_valid;
}

void gemma_npu::Impl::_kv_rows_sync(buffer<bf16>& cache, const size_t offsets[4], size_t row0, size_t rows, bool to_device){
    if (rows == 0) return;
    const size_t row_bytes = DK / 2 * sizeof(bf16);
    for (int s = 0; s < 4; s++){
        const size_t offset_bytes = offsets[s] * sizeof(bf16) + row0 * row_bytes;
        if (to_device){
            cache.sync_range_to_device(offset_bytes, rows * row_bytes);
        }
        else{
            cache.sync_range_from_device(offset_bytes, rows * row_bytes);
        }
    }
}

void gemma_npu::Impl::fill_kv_cache(buffer<bf16>& buffer_k, buffer<bf16>& buffer_v, int L_offset, int L_begin, int L_effective, int layer_idx){
    tensor_2d<bf16> k_cache(buffer_k, DK / 2, L_offset * 2);
    tensor_2d<bf16> v_cache(buffer_v, DV / 2, L_offset * 2);

    buffer<bf16>& kv_cache = this->kv_caches[layer_idx];
    const size_t offsets[4] = {this->K01_offset, this->K23_offset, this->V01_offset, this->V23_offset};
    // only rows [L_begin, L_begin + L_effective) change
    this->_kv_rows_sync(kv_cache, offsets, L_begin, L_effective, false);
    this->dirty_rows = std::max(this->dirty_rows, static_cast<size_t>(L_begin + L_effective));

    const size_t row = DK / 2;
    bf16* base = kv_cache.data();
    #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
    for (int l = 0; l < L_effective; l++){
        const size_t dst = (size_t)(L_begin + l) * row;
        memcpy(base + this->K01_offset + dst, k_cache[2 * l].data(), row * sizeof(bf16));
        memcpy(base + this->K23_offset + dst, k_cache[2 * l + 1].data(), row * sizeof(bf16));
        memcpy(base + this->V01_offset + dst, v_cache[2 * l].data(), row * sizeof(bf16));
        memcpy(base + this->V23_offset + dst, v_cache[2 * l + 1].data(), row * sizeof(bf16));
    }
    this->_kv_rows_sync(kv_cache, offsets, L_begin, L_effective, true);
}

///@brief move new kv to sliding window kv cache
void gemma_npu::Impl::fill_kv_cache_sliding(buffer<bf16>& local_kv_cache, buffer<bf16>& buffer_k, buffer<bf16>& buffer_v, int L_offset, int L_begin, int L_end, int L_effective, int sliding_l_begin, int sliding_l_end, int layer_idx, bool sync_scratch){
    int in_memory = (L_begin - SLIDING_WINDOW) > 0 ? L_begin - SLIDING_WINDOW : 0;

    tensor_2d<bf16> k_cache(buffer_k, DK / 2, L_offset * 2);
    tensor_2d<bf16> v_cache(buffer_v, DV / 2, L_offset * 2);

    // part 2 reads the ring rows of positions [in_memory, L_begin) the array wrote; the scratch is only written by the host,
    // so it is not read back
    this->_ring_positions_sync(this->kv_caches[layer_idx], in_memory, L_begin, false);

    buffer<bf16> system_k01 = buffer<bf16>(this->kv_caches[layer_idx].data() + this->sliding_K01_offset, SLIDING_WINDOW * DK / 2);
    buffer<bf16> system_k23 = buffer<bf16>(this->kv_caches[layer_idx].data() + this->sliding_K23_offset, SLIDING_WINDOW * DK / 2);
    buffer<bf16> system_v01 = buffer<bf16>(this->kv_caches[layer_idx].data() + this->sliding_V01_offset, SLIDING_WINDOW * DV / 2);
    buffer<bf16> system_v23 = buffer<bf16>(this->kv_caches[layer_idx].data() + this->sliding_V23_offset, SLIDING_WINDOW * DV / 2);

    tensor_2d<bf16> tensor_system_k01(system_k01, DK / 2, 0);
    tensor_2d<bf16> tensor_system_k23(system_k23, DK / 2, 0);
    tensor_2d<bf16> tensor_system_v01(system_v01, DV / 2, 0);
    tensor_2d<bf16> tensor_system_v23(system_v23, DV / 2, 0);
    // | sliding_l_begin -> in_memory | in_memory -> L_begin | L_begin -> L_end | L_end -> sliding_l_end |
    // | Part 1                       | Part 2               | Part 3           | Part 4                 |

    // part 1: padded, no actual data exists
    const size_t row = DK / 2;
    const size_t row_bytes = row * sizeof(bf16);
    bf16* local = local_kv_cache.data();

    // part 2: copy from system kv to local kv
    const int part2_rows = L_begin - in_memory;
    #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
    for (int i = 0; i < part2_rows; i++){
        const int ring_idx = linear2ring(in_memory + i);
        const size_t dst = (size_t)(in_memory + i) * row;
        memcpy(local + this->K01_offset + dst, tensor_system_k01[ring_idx].data(), row_bytes);
        memcpy(local + this->K23_offset + dst, tensor_system_k23[ring_idx].data(), row_bytes);
        memcpy(local + this->V01_offset + dst, tensor_system_v01[ring_idx].data(), row_bytes);
        memcpy(local + this->V23_offset + dst, tensor_system_v23[ring_idx].data(), row_bytes);
    }
    // part 3: copy new kv to local kv and system kv
    const int part3_rows = L_end - L_begin;
    #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
    for (int i = 0; i < part3_rows; i++){
        const size_t dst = (size_t)(L_begin + i) * row;
        memcpy(local + this->K01_offset + dst, k_cache[2 * i].data(), row_bytes);
        memcpy(local + this->K23_offset + dst, k_cache[2 * i + 1].data(), row_bytes);
        memcpy(local + this->V01_offset + dst, v_cache[2 * i].data(), row_bytes);
        memcpy(local + this->V23_offset + dst, v_cache[2 * i + 1].data(), row_bytes);
    }
    // the ring keeps the last SLIDING_WINDOW new rows (what the in-order loop left there)
    const int ring_first = std::max(0, part3_rows - SLIDING_WINDOW);
    #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
    for (int i = ring_first; i < part3_rows; i++){
        const int ring_idx = linear2ring(L_begin + i);
        memcpy(tensor_system_k01[ring_idx].data(), k_cache[2 * i].data(), row_bytes);
        memcpy(tensor_system_k23[ring_idx].data(), k_cache[2 * i + 1].data(), row_bytes);
        memcpy(tensor_system_v01[ring_idx].data(), v_cache[2 * i].data(), row_bytes);
        memcpy(tensor_system_v23[ring_idx].data(), v_cache[2 * i + 1].data(), row_bytes);
    }
    this->_ring_positions_sync(this->kv_caches[layer_idx], L_begin + ring_first, L_end, true);
    this->dirty_rows = std::max(this->dirty_rows, static_cast<size_t>(L_end));

    // only rows [in_memory, L_end) of the scratch were written; parts 1 and 4 are still zero from _zero_temp_cache
    const size_t offsets[4] = {this->K01_offset, this->K23_offset, this->V01_offset, this->V23_offset};
    if (sync_scratch){
        this->_kv_rows_sync(local_kv_cache, offsets, in_memory, L_end - in_memory, true);
    }
    if (this->temp_rows_hi <= this->temp_rows_lo){
        this->temp_rows_lo = in_memory;
        this->temp_rows_hi = L_end;
    }
    else{
        this->temp_rows_lo = std::min(this->temp_rows_lo, static_cast<size_t>(in_memory));
        this->temp_rows_hi = std::max(this->temp_rows_hi, static_cast<size_t>(L_end));
    }
}
void gemma_npu::Impl::_rms_norm(buffer<bf16>& y, buffer<bf16>& x, buffer<bf16>& rms_weight){
    int n = x.size();
    const int simd_width = 16;
    // NOTE(bit-exactness): index through raw pointers, NOT buffer<T>::operator[].
    // Indexing via buffer<T>::operator[] inside these SIMD loops causes the
    // compiler to emit numerically-divergent code for the identical intrinsic
    // sequence, because the buffer<T> type differs between device-buffer
    // backends. Hoisting to raw pointers pins codegen so results are
    // bit-identical across backends.
    const bf16* xp = x.data();
    const bf16* wp = rms_weight.data();
    bf16* yp = y.data();

    // Step 1: Compute sum of squares using AVX-512 with 4-way unrolling
    __m512 sum_xx_vec0 = _mm512_setzero_ps();
    __m512 sum_xx_vec1 = _mm512_setzero_ps();
    __m512 sum_xx_vec2 = _mm512_setzero_ps();
    __m512 sum_xx_vec3 = _mm512_setzero_ps();

    int i = 0;
    const int unroll = simd_width * 4;
    for (; i <= n - unroll; i += unroll) {
        __m256i bf16_vals0 = _mm256_loadu_si256((__m256i*)&xp[i]);
        __m256i bf16_vals1 = _mm256_loadu_si256((__m256i*)&xp[i + simd_width]);
        __m256i bf16_vals2 = _mm256_loadu_si256((__m256i*)&xp[i + simd_width * 2]);
        __m256i bf16_vals3 = _mm256_loadu_si256((__m256i*)&xp[i + simd_width * 3]);

        __m512 fp32_vals0 = bf16o_fp32_512(bf16_vals0);
        __m512 fp32_vals1 = bf16o_fp32_512(bf16_vals1);
        __m512 fp32_vals2 = bf16o_fp32_512(bf16_vals2);
        __m512 fp32_vals3 = bf16o_fp32_512(bf16_vals3);

        sum_xx_vec0 = _mm512_fmadd_ps(fp32_vals0, fp32_vals0, sum_xx_vec0);
        sum_xx_vec1 = _mm512_fmadd_ps(fp32_vals1, fp32_vals1, sum_xx_vec1);
        sum_xx_vec2 = _mm512_fmadd_ps(fp32_vals2, fp32_vals2, sum_xx_vec2);
        sum_xx_vec3 = _mm512_fmadd_ps(fp32_vals3, fp32_vals3, sum_xx_vec3);
    }

    // Handle remaining elements
    for (; i <= n - simd_width; i += simd_width) {
        __m256i bf16_vals = _mm256_loadu_si256((__m256i*)&xp[i]);
        __m512 fp32_vals = bf16o_fp32_512(bf16_vals);
        sum_xx_vec0 = _mm512_fmadd_ps(fp32_vals, fp32_vals, sum_xx_vec0);
    }

    // Combine accumulators
    __m512 sum_combined = _mm512_add_ps(_mm512_add_ps(sum_xx_vec0, sum_xx_vec1),
                                         _mm512_add_ps(sum_xx_vec2, sum_xx_vec3));

    // Efficient horizontal sum using AVX-512 reduction
    f32 sum_xx = _mm512_reduce_add_ps(sum_combined);

    sum_xx /= (f32)n;
    f32 rms_x = sqrtf(sum_xx + 1e-6f);

    // Step 2: Compute element-wise operation y[i] = w[i] * x[i] / rms_x using AVX-512
    __m512 rms_x_vec = _mm512_set1_ps(rms_x);
    __m512 inv_rms_x_vec = _mm512_rcp14_ps(rms_x_vec);  // Fast reciprocal approximation

    // 4-way unrolled normalization loop
    for (i = 0; i <= n - unroll; i += unroll) {
        __m256i bf16_vals0 = _mm256_loadu_si256((__m256i*)&xp[i]);
        __m256i bf16_vals1 = _mm256_loadu_si256((__m256i*)&xp[i + simd_width]);
        __m256i bf16_vals2 = _mm256_loadu_si256((__m256i*)&xp[i + simd_width * 2]);
        __m256i bf16_vals3 = _mm256_loadu_si256((__m256i*)&xp[i + simd_width * 3]);

        __m512 fp32_vals0 = bf16o_fp32_512(bf16_vals0);
        __m512 fp32_vals1 = bf16o_fp32_512(bf16_vals1);
        __m512 fp32_vals2 = bf16o_fp32_512(bf16_vals2);
        __m512 fp32_vals3 = bf16o_fp32_512(bf16_vals3);

        __m256i bf16_vals_w0 = _mm256_loadu_si256((__m256i*)&wp[i]);
        __m256i bf16_vals_w1 = _mm256_loadu_si256((__m256i*)&wp[i + simd_width]);
        __m256i bf16_vals_w2 = _mm256_loadu_si256((__m256i*)&wp[i + simd_width * 2]);
        __m256i bf16_vals_w3 = _mm256_loadu_si256((__m256i*)&wp[i + simd_width * 3]);

        __m512 fp32_vals_w0 = bf16o_fp32_512(bf16_vals_w0);
        __m512 fp32_vals_w1 = bf16o_fp32_512(bf16_vals_w1);
        __m512 fp32_vals_w2 = bf16o_fp32_512(bf16_vals_w2);
        __m512 fp32_vals_w3 = bf16o_fp32_512(bf16_vals_w3);

        __m512 y_vec0 = _mm512_mul_ps(_mm512_mul_ps(fp32_vals_w0, fp32_vals0), inv_rms_x_vec);
        __m512 y_vec1 = _mm512_mul_ps(_mm512_mul_ps(fp32_vals_w1, fp32_vals1), inv_rms_x_vec);
        __m512 y_vec2 = _mm512_mul_ps(_mm512_mul_ps(fp32_vals_w2, fp32_vals2), inv_rms_x_vec);
        __m512 y_vec3 = _mm512_mul_ps(_mm512_mul_ps(fp32_vals_w3, fp32_vals3), inv_rms_x_vec);

        __m256i result_bf16_0 = f32o_bf16_512(y_vec0);
        __m256i result_bf16_1 = f32o_bf16_512(y_vec1);
        __m256i result_bf16_2 = f32o_bf16_512(y_vec2);
        __m256i result_bf16_3 = f32o_bf16_512(y_vec3);

        _mm256_storeu_si256((__m256i*)&yp[i], result_bf16_0);
        _mm256_storeu_si256((__m256i*)&yp[i + simd_width], result_bf16_1);
        _mm256_storeu_si256((__m256i*)&yp[i + simd_width * 2], result_bf16_2);
        _mm256_storeu_si256((__m256i*)&yp[i + simd_width * 3], result_bf16_3);
    }

    // Handle remaining elements
    for (; i <= n - simd_width; i += simd_width) {
        __m256i bf16_vals = _mm256_loadu_si256((__m256i*)&xp[i]);
        __m512 fp32_vals = bf16o_fp32_512(bf16_vals);
        __m256i bf16_vals_w = _mm256_loadu_si256((__m256i*)&wp[i]);
        __m512 fp32_vals_w = bf16o_fp32_512(bf16_vals_w);
        __m512 y_vec = _mm512_mul_ps(_mm512_mul_ps(fp32_vals_w, fp32_vals), inv_rms_x_vec);
        __m256i result_bf16 = f32o_bf16_512(y_vec);
        _mm256_storeu_si256((__m256i*)&yp[i], result_bf16);
    }
}

void gemma_npu::Impl::_rope_rms(buffer<bf16>& x, int idx, buffer<bf16>& rms_weight, int layer_idx){
    int heads = x.size() / DH;
    buffer<f32> cos_buf(DH / 2);
    buffer<f32> sin_buf(DH / 2);

    // Pre-compute cos/sin buffers
    // Note: There's no efficient SIMD implementation for trigonometric functions in standard intrinsics.
    // Intel SVML provides vectorized sin/cos (_mm512_sin_ps, _mm512_cos_ps) but requires linking with libsvml.
    // For portability, we use scalar computation here, which is done once per token and is relatively fast.
    for (uint32_t i = 0; i < DH / 2; i++){
        if (is_sliding_window(layer_idx)){
            cos_buf[i] = std::cos(this->inv_freq_local[i] * idx);
            sin_buf[i] = std::sin(this->inv_freq_local[i] * idx);
        }
        else{
            cos_buf[i] = std::cos(this->inv_freq[i] * idx);
            sin_buf[i] = std::sin(this->inv_freq[i] * idx);
        }
    }

    const int simd_width = 16;  // AVX-512 processes 16 float32 at once

    for (int h = 0; h < heads; h++){
        buffer<bf16> x_head(x.data() + h * DH, DH);
        _rms_norm(x_head, x_head, rms_weight);
        buffer<bf16> x_left(x_head.data(), DH / 2);
        buffer<bf16> x_right(x_head.data() + DH / 2, DH / 2);

        int i = 0;
        // AVX-512 vectorized main loop - process 16 elements at a time
        for (; i + simd_width <= DH / 2; i += simd_width) {
            // Load 16 BF16 → float32 using AVX-512
            __m256i left_bf16  = _mm256_loadu_si256((__m256i*)(x_left.data()  + i));
            __m256i right_bf16 = _mm256_loadu_si256((__m256i*)(x_right.data() + i));
            __m512  L = bf16o_fp32_512(left_bf16);
            __m512  R = bf16o_fp32_512(right_bf16);

            // Load sin/cos (16 float32 values)
            __m512 C = _mm512_loadu_ps(cos_buf.data() + i);
            __m512 S = _mm512_loadu_ps(sin_buf.data() + i);

            // new_left  = L*C - R*S using FMA for better performance
            __m512 newL = _mm512_fmsub_ps(L, C, _mm512_mul_ps(R, S));
            // new_right = L*S + R*C using FMA
            __m512 newR = _mm512_fmadd_ps(L, S, _mm512_mul_ps(R, C));

            // Convert back to BF16 and store
            __m256i newL_bf16 = f32o_bf16_512(newL);
            __m256i newR_bf16 = f32o_bf16_512(newR);
            _mm256_storeu_si256((__m256i*)(x_left.data()  + i), newL_bf16);
            _mm256_storeu_si256((__m256i*)(x_right.data() + i), newR_bf16);
        }

        // Handle remaining elements with AVX2 (8 elements at a time)
        const int simd_avx2 = 8;
        for (; i + simd_avx2 <= DH / 2; i += simd_avx2) {
            __m128i left_bf16  = _mm_loadu_si128((__m128i*)(x_left.data()  + i));
            __m128i right_bf16 = _mm_loadu_si128((__m128i*)(x_right.data() + i));
            __m256  L = bf16o_fp32(left_bf16);
            __m256  R = bf16o_fp32(right_bf16);

            __m256 C = _mm256_loadu_ps(cos_buf.data() + i);
            __m256 S = _mm256_loadu_ps(sin_buf.data() + i);

            __m256 newL = _mm256_sub_ps(_mm256_mul_ps(L, C), _mm256_mul_ps(R, S));
            __m256 newR = _mm256_add_ps(_mm256_mul_ps(L, S), _mm256_mul_ps(R, C));

            __m128i newL_bf16 = f32o_bf16(newL);
            __m128i newR_bf16 = f32o_bf16(newR);
            _mm_storeu_si128((__m128i*)(x_left.data()  + i), newL_bf16);
            _mm_storeu_si128((__m128i*)(x_right.data() + i), newR_bf16);
        }
    }
}

void gemma_npu::Impl::_residual_add(buffer<bf16>& dest, buffer<bf16>& src, buffer<bf16>& residual){
    int n = src.size();
    const int simd_width = 16;
    const int unroll = simd_width * 4;

    int i = 0;
    // 4-way unrolled loop for maximum throughput
    for (; i <= n - unroll; i += unroll){
        __m256i bf16_vals0 = _mm256_loadu_si256((__m256i*)&src[i]);
        __m256i bf16_vals1 = _mm256_loadu_si256((__m256i*)&src[i + simd_width]);
        __m256i bf16_vals2 = _mm256_loadu_si256((__m256i*)&src[i + simd_width * 2]);
        __m256i bf16_vals3 = _mm256_loadu_si256((__m256i*)&src[i + simd_width * 3]);

        __m256i bf16_vals_r0 = _mm256_loadu_si256((__m256i*)&residual[i]);
        __m256i bf16_vals_r1 = _mm256_loadu_si256((__m256i*)&residual[i + simd_width]);
        __m256i bf16_vals_r2 = _mm256_loadu_si256((__m256i*)&residual[i + simd_width * 2]);
        __m256i bf16_vals_r3 = _mm256_loadu_si256((__m256i*)&residual[i + simd_width * 3]);

        __m512 fp32_vals0 = bf16o_fp32_512(bf16_vals0);
        __m512 fp32_vals1 = bf16o_fp32_512(bf16_vals1);
        __m512 fp32_vals2 = bf16o_fp32_512(bf16_vals2);
        __m512 fp32_vals3 = bf16o_fp32_512(bf16_vals3);

        __m512 fp32_vals_r0 = bf16o_fp32_512(bf16_vals_r0);
        __m512 fp32_vals_r1 = bf16o_fp32_512(bf16_vals_r1);
        __m512 fp32_vals_r2 = bf16o_fp32_512(bf16_vals_r2);
        __m512 fp32_vals_r3 = bf16o_fp32_512(bf16_vals_r3);

        __m512 result_vec0 = _mm512_add_ps(fp32_vals0, fp32_vals_r0);
        __m512 result_vec1 = _mm512_add_ps(fp32_vals1, fp32_vals_r1);
        __m512 result_vec2 = _mm512_add_ps(fp32_vals2, fp32_vals_r2);
        __m512 result_vec3 = _mm512_add_ps(fp32_vals3, fp32_vals_r3);

        __m256i result_bf16_0 = f32o_bf16_512(result_vec0);
        __m256i result_bf16_1 = f32o_bf16_512(result_vec1);
        __m256i result_bf16_2 = f32o_bf16_512(result_vec2);
        __m256i result_bf16_3 = f32o_bf16_512(result_vec3);

        _mm256_storeu_si256((__m256i*)&dest[i], result_bf16_0);
        _mm256_storeu_si256((__m256i*)&dest[i + simd_width], result_bf16_1);
        _mm256_storeu_si256((__m256i*)&dest[i + simd_width * 2], result_bf16_2);
        _mm256_storeu_si256((__m256i*)&dest[i + simd_width * 3], result_bf16_3);
    }

    // Handle remaining elements
    for (; i <= n - simd_width; i += simd_width){
        __m256i bf16_vals = _mm256_loadu_si256((__m256i*)&src[i]);
        __m256i bf16_vals_r = _mm256_loadu_si256((__m256i*)&residual[i]);
        __m512 fp32_vals = bf16o_fp32_512(bf16_vals);
        __m512 fp32_vals_r = bf16o_fp32_512(bf16_vals_r);
        __m512 result_vec = _mm512_add_ps(fp32_vals, fp32_vals_r);
        __m256i result_bf16 = f32o_bf16_512(result_vec);
        _mm256_storeu_si256((__m256i*)&dest[i], result_bf16);
    }
}

void gemma_npu::Impl::_elementwise_mul(buffer<bf16>& dest, buffer<bf16>& a, buffer<bf16>& b){
    int n = a.size();
    const int simd_width = 16;
    const int unroll = simd_width * 4;

    int i = 0;
    // 4-way unrolled loop for maximum throughput
    for (; i <= n - unroll; i += unroll){
        __m256i bf16_vals_a0 = _mm256_loadu_si256((__m256i*)&a[i]);
        __m256i bf16_vals_a1 = _mm256_loadu_si256((__m256i*)&a[i + simd_width]);
        __m256i bf16_vals_a2 = _mm256_loadu_si256((__m256i*)&a[i + simd_width * 2]);
        __m256i bf16_vals_a3 = _mm256_loadu_si256((__m256i*)&a[i + simd_width * 3]);

        __m256i bf16_vals_b0 = _mm256_loadu_si256((__m256i*)&b[i]);
        __m256i bf16_vals_b1 = _mm256_loadu_si256((__m256i*)&b[i + simd_width]);
        __m256i bf16_vals_b2 = _mm256_loadu_si256((__m256i*)&b[i + simd_width * 2]);
        __m256i bf16_vals_b3 = _mm256_loadu_si256((__m256i*)&b[i + simd_width * 3]);

        __m512 fp32_vals_a0 = bf16o_fp32_512(bf16_vals_a0);
        __m512 fp32_vals_a1 = bf16o_fp32_512(bf16_vals_a1);
        __m512 fp32_vals_a2 = bf16o_fp32_512(bf16_vals_a2);
        __m512 fp32_vals_a3 = bf16o_fp32_512(bf16_vals_a3);

        __m512 fp32_vals_b0 = bf16o_fp32_512(bf16_vals_b0);
        __m512 fp32_vals_b1 = bf16o_fp32_512(bf16_vals_b1);
        __m512 fp32_vals_b2 = bf16o_fp32_512(bf16_vals_b2);
        __m512 fp32_vals_b3 = bf16o_fp32_512(bf16_vals_b3);

        __m512 result_vec0 = _mm512_mul_ps(fp32_vals_a0, fp32_vals_b0);
        __m512 result_vec1 = _mm512_mul_ps(fp32_vals_a1, fp32_vals_b1);
        __m512 result_vec2 = _mm512_mul_ps(fp32_vals_a2, fp32_vals_b2);
        __m512 result_vec3 = _mm512_mul_ps(fp32_vals_a3, fp32_vals_b3);

        __m256i result_bf16_0 = f32o_bf16_512(result_vec0);
        __m256i result_bf16_1 = f32o_bf16_512(result_vec1);
        __m256i result_bf16_2 = f32o_bf16_512(result_vec2);
        __m256i result_bf16_3 = f32o_bf16_512(result_vec3);

        _mm256_storeu_si256((__m256i*)&dest[i], result_bf16_0);
        _mm256_storeu_si256((__m256i*)&dest[i + simd_width], result_bf16_1);
        _mm256_storeu_si256((__m256i*)&dest[i + simd_width * 2], result_bf16_2);
        _mm256_storeu_si256((__m256i*)&dest[i + simd_width * 3], result_bf16_3);
    }

    // Handle remaining elements
    for (; i <= n - simd_width; i += simd_width){
        __m256i bf16_vals_a = _mm256_loadu_si256((__m256i*)&a[i]);
        __m256i bf16_vals_b = _mm256_loadu_si256((__m256i*)&b[i]);
        __m512 fp32_vals_a = bf16o_fp32_512(bf16_vals_a);
        __m512 fp32_vals_b = bf16o_fp32_512(bf16_vals_b);
        __m512 result_vec = _mm512_mul_ps(fp32_vals_a, fp32_vals_b);
        __m256i result_bf16 = f32o_bf16_512(result_vec);
        _mm256_storeu_si256((__m256i*)&dest[i], result_bf16);
    }
}

void gemma_npu::Impl::clear_context(){
    // prefill attends over whole chunks, so rows past the prompt must not keep
    // an earlier request's k/v: they make identical requests give different logits
    const size_t global_offsets[4] = {this->K01_offset, this->K23_offset, this->V01_offset, this->V23_offset};
    const size_t row = DK / 2;
    // global layers: only rows below dirty_rows (one more for a decode step that stopped before set_context_length)
    // and packed units below packed_rows_hw can be non-zero
    const size_t rows = std::min(this->dirty_rows + 1, static_cast<size_t>(this->MAX_L));
    const size_t packed_chunks = (std::min(this->packed_rows_hw, static_cast<size_t>(this->MAX_L)) + KV_CHUNK - 1) / KV_CHUNK;
    const size_t packed_bytes = packed_chunks * gemma_npu_bfp16::unit_bytes;
    // sliding rings: the rows of those positions (all once they wrap) and the packed chunks below ring_packed_chunks_hw,
    // unless restore() put whole rings back
    const size_t ring_rows = std::min(this->dirty_rows + 1, static_cast<size_t>(SLIDING_WINDOW));
    const size_t ring_packed_bytes = this->ring_packed_chunks_hw * gemma_npu_bfp16::unit_bytes;
    // the zeroing itself is left to the next prefill; with one still left from an earlier clear, both ranges
    this->ring_zero_rows = std::max(this->ring_zero_rows, ring_rows);
    this->ring_zero_packed_bytes = std::max(this->ring_zero_packed_bytes, ring_packed_bytes);
    for (uint32_t i = 0; i < num_hidden_layers; i++){
        buffer<bf16>& kv_cache = this->kv_caches[i];
        if (this->kv_never_cleared || (is_sliding_window(i) && this->rings_restored)){
            kv_cache.sync_from_device();
            memset(static_cast<void*>(kv_cache.data()), 0, kv_cache.size() * sizeof(bf16));
            kv_cache.sync_to_device();
            if (this->ring_zero_pending[i]){
                this->ring_zero_pending[i] = 0;
                this->ring_zero_left--;
            }
            continue;
        }
        if (is_sliding_window(i)){
            if (!this->ring_zero_pending[i]){
                this->ring_zero_pending[i] = 1;
                this->ring_zero_left++;
            }
            continue;
        }
        this->_kv_rows_sync(kv_cache, global_offsets, 0, rows, false);
        for (int s = 0; s < 4; s++){
            memset(static_cast<void*>(kv_cache.data() + global_offsets[s]), 0, rows * row * sizeof(bf16));
        }
        this->_kv_rows_sync(kv_cache, global_offsets, 0, rows, true);
        if (packed_bytes == 0) continue;
        for (int s = 0; s < 4; s++){
            const size_t unit_offset_bytes = this->sequence->get_kv_bfp16_offset(false, s) * sizeof(bf16);
            kv_cache.sync_range_from_device(unit_offset_bytes, packed_bytes);
            memset(reinterpret_cast<uint8_t*>(kv_cache.data()) + unit_offset_bytes, 0, packed_bytes);
            kv_cache.sync_range_to_device(unit_offset_bytes, packed_bytes);
        }
    }
    this->dirty_rows = 0;
    this->packed_rows_hw = 0;
    this->ring_packed_chunks_hw = 0;
    this->rings_restored = false;
    this->kv_never_cleared = false;
    if (this->ring_zero_left == 0){
        this->ring_zero_rows = 0;
        this->ring_zero_packed_bytes = 0;
    }
    this->_kv_bfp16_invalidate_all();
    this->_zero_temp_cache();
    this->set_context_length(0, true);
#if defined(FLM_USE_HRX)
    this->_finish_clear();
#endif
}

// clear_context's zeroing of one sliding ring: the rows and packed chunks it would have zeroed itself
void gemma_npu::Impl::_ring_zero_layer(uint32_t layer){
    if (!this->ring_zero_pending[layer]) return;
    buffer<bf16>& kv_cache = this->kv_caches[layer];
    this->_ring_rows_zero(kv_cache, 0, this->ring_zero_rows);
    for (int s = 0; s < 4 && this->ring_zero_packed_bytes > 0; s++){
        const size_t unit_offset_bytes = this->sequence->get_kv_bfp16_offset(true, s) * sizeof(bf16);
        memset(reinterpret_cast<uint8_t*>(kv_cache.data()) + unit_offset_bytes, 0, this->ring_zero_packed_bytes);
        kv_cache.sync_range_to_device_exact(unit_offset_bytes, this->ring_zero_packed_bytes);
    }
    this->ring_zero_pending[layer] = 0;
    if (--this->ring_zero_left == 0){
        this->ring_zero_rows = 0;
        this->ring_zero_packed_bytes = 0;
    }
}

// what clear_context left to the next prefill, done now: before anything else reads or writes the rings or the runlists
void gemma_npu::Impl::_finish_clear(){
    for (uint32_t i = 0; i < num_hidden_layers && this->ring_zero_left > 0; i++){
        this->_ring_zero_layer(i);
    }
    this->_finish_retire();
}

void gemma_npu::Impl::_zero_temp_cache(){
    if (this->temp_dirty){
        this->sliding_temp_cache.memset((bf16)0);
        this->sliding_temp_cache.sync_to_device();
        this->temp_dirty = false;
    }
    else if (this->temp_rows_hi > this->temp_rows_lo){
        // only the rows prefills wrote since the last zeroing
        const size_t offsets[4] = {this->K01_offset, this->K23_offset, this->V01_offset, this->V23_offset};
        const size_t row = DK / 2;
        const size_t rows = this->temp_rows_hi - this->temp_rows_lo;
        for (int s = 0; s < 4; s++){
            memset(static_cast<void*>(this->sliding_temp_cache.data() + offsets[s] + this->temp_rows_lo * row), 0, rows * row * sizeof(bf16));
        }
        this->_kv_rows_sync(this->sliding_temp_cache, offsets, this->temp_rows_lo, rows, true);
    }
    this->temp_rows_lo = 0;
    this->temp_rows_hi = 0;
}

size_t gemma_npu::Impl::kv_bf16_elems(uint32_t layer){
    return this->sequence->get_kv_bfp16_offset(is_sliding_window(layer), 0);
}

void gemma_npu::Impl::_kv_bfp16_invalidate_all(){
    for (auto& valid : this->kv_packed_valid){
        std::fill(valid.begin(), valid.end(), 0);
    }
}

// rows [begin, end) of a layer's cache were written on the host
void gemma_npu::Impl::_kv_bfp16_invalidate_positions(uint32_t layer, size_t begin, size_t end){
    auto& valid = this->kv_packed_valid[layer];
    if (end <= begin){
        return;
    }
    if (is_sliding_window(layer)){
        if (end - begin >= (size_t)SLIDING_WINDOW){
            std::fill(valid.begin(), valid.end(), 0);
            return;
        }
        for (size_t p = begin; p < end; p++){
            valid[(p % SLIDING_WINDOW) / KV_CHUNK] = 0;
        }
        return;
    }
    for (size_t c = begin / KV_CHUNK; c <= (end - 1) / KV_CHUNK && c < valid.size(); c++){
        valid[c] = 0;
    }
}

// Before a layer run that sees L_next keys (its new row included): every chunk it reads packed must match its rows.
// The chunk getting the new row is read as bf16 and marked stale; any other stale chunk is packed now. In decode that
// is one chunk per layer every 16 tokens, inside the lm_head run (forward()); after a prefill or a state change, all.
void gemma_npu::Impl::_kv_bfp16_ensure(int L_next){
    std::vector<std::pair<uint32_t, uint32_t>> todo;
    for (uint32_t i = 0; i < num_hidden_layers; i++){
        auto& valid = this->kv_packed_valid[i];
        const bool ring = is_sliding_window(i) && L_next > SLIDING_WINDOW;
        const size_t newest_row = is_sliding_window(i) ? (size_t)(L_next - 1) % SLIDING_WINDOW : (size_t)(L_next - 1);
        const size_t tail = newest_row / KV_CHUNK;
        valid[tail] = 0;
        const size_t read_packed = ring ? valid.size() : tail;
        for (size_t c = 0; c < read_packed; c++){
            if (c != tail && !valid[c]){
                todo.emplace_back(i, (uint32_t)c);
            }
        }
    }
    if (todo.empty()){
        return;
    }

    const size_t row_elems = DK / 2;
    const size_t chunk_bytes = KV_CHUNK * row_elems * sizeof(bf16);
    const size_t unit_bytes = gemma_npu_bfp16::unit_bytes;
    auto region = [&](uint32_t layer, int stream) -> size_t {
        const bool sliding = is_sliding_window(layer);
        const size_t global_offsets[4] = {K01_offset, K23_offset, V01_offset, V23_offset};
        const size_t sliding_offsets[4] = {sliding_K01_offset, sliding_K23_offset, sliding_V01_offset, sliding_V23_offset};
        return sliding ? sliding_offsets[stream] : global_offsets[stream];
    };

    // rows the array wrote: pull them (runtime calls stay on this thread)
    for (const auto& [layer, chunk] : todo){
        for (int s = 0; s < 4; s++){
            this->kv_caches[layer].sync_range_from_device_exact(region(layer, s) * sizeof(bf16) + chunk * chunk_bytes, chunk_bytes);
        }
    }
    #pragma omp parallel for num_threads(TOTAL_OPENMP_THREAD)
    for (int t = 0; t < (int)todo.size(); t++){
        const uint32_t layer = todo[t].first;
        const uint32_t chunk = todo[t].second;
        const bool sliding = is_sliding_window(layer);
        for (int s = 0; s < 4; s++){
            const bf16* rows = this->kv_caches[layer].data() + region(layer, s) + (size_t)chunk * KV_CHUNK * row_elems;
            uint8_t* unit = reinterpret_cast<uint8_t*>(this->kv_caches[layer].data() + this->sequence->get_kv_bfp16_offset(sliding, s)) + chunk * unit_bytes;
            gemma_npu_bfp16::pack_stream_chunk(unit, rows, s >= 2);
        }
    }
    for (const auto& [layer, chunk] : todo){
        const bool sliding = is_sliding_window(layer);
        for (int s = 0; s < 4; s++){
            this->kv_caches[layer].sync_range_to_device_exact(this->sequence->get_kv_bfp16_offset(sliding, s) * sizeof(bf16) + chunk * unit_bytes, unit_bytes);
        }
        this->kv_packed_valid[layer][chunk] = 1;
        if (!sliding){
            this->packed_rows_hw = std::max(this->packed_rows_hw, (size_t)(chunk + 1) * KV_CHUNK);
        }
        else{
            this->ring_packed_chunks_hw = std::max(this->ring_packed_chunks_hw, (size_t)chunk + 1);
        }
    }
}

kv_row_layout gemma_npu::Impl::kv_layout() const{
    kv_row_layout l;
    l.DK = DK; l.DV = DV; l.striped = true;
    l.k47 = K23_offset; l.v03 = V01_offset; l.v47 = V23_offset;
    return l;
}

std::unique_ptr<hybrid_engine_state> gemma_npu::Impl::new_state(){
    size_t ring_bytes = 0, global_layers = 0;
    for (size_t i = 0; i < kv_caches.size(); i++){
        if (attn_mask[i]) global_layers++;
        else ring_bytes += kv_bf16_elems(i) * sizeof(bf16);
    }
    return kv_rows_new_state(global_layers, kv_layout(), ring_bytes);
}

// rows [0, rows) of the four streams of a sliding ring <-> a saved copy that holds them stream after stream
void gemma_npu::Impl::_ring_rows_save(buffer<bf16>& ring, bf16* saved, size_t rows){
    const size_t offsets[4] = {sliding_K01_offset, sliding_K23_offset, sliding_V01_offset, sliding_V23_offset};
    const size_t stream_elems = rows * DK / 2;
    if (stream_elems == 0) return;
    for (int s = 0; s < 4; s++){
        ring.sync_range_from_device_exact(offsets[s] * sizeof(bf16), stream_elems * sizeof(bf16));
        memcpy(saved + s * stream_elems, ring.data() + offsets[s], stream_elems * sizeof(bf16));
    }
}

void gemma_npu::Impl::_ring_rows_load(buffer<bf16>& ring, const bf16* saved, size_t rows){
    const size_t offsets[4] = {sliding_K01_offset, sliding_K23_offset, sliding_V01_offset, sliding_V23_offset};
    const size_t stream_elems = rows * DK / 2;
    if (stream_elems == 0) return;
    for (int s = 0; s < 4; s++){
        memcpy(ring.data() + offsets[s], saved + s * stream_elems, stream_elems * sizeof(bf16));
        ring.sync_range_to_device_exact(offsets[s] * sizeof(bf16), stream_elems * sizeof(bf16));
    }
}

void gemma_npu::Impl::_ring_rows_zero(buffer<bf16>& ring, size_t from, size_t to){
    const size_t offsets[4] = {sliding_K01_offset, sliding_K23_offset, sliding_V01_offset, sliding_V23_offset};
    const size_t row = DK / 2;
    if (to <= from) return;
    for (int s = 0; s < 4; s++){
        memset(static_cast<void*>(ring.data() + offsets[s] + from * row), 0, (to - from) * row * sizeof(bf16));
        ring.sync_range_to_device_exact((offsets[s] + from * row) * sizeof(bf16), (to - from) * row * sizeof(bf16));
    }
}

// the ring rows of positions [pos_begin, pos_end) (at most SLIDING_WINDOW of them): one row range, or two when they wrap
void gemma_npu::Impl::_ring_positions_sync(buffer<bf16>& ring, size_t pos_begin, size_t pos_end, bool to_device){
    if (pos_end <= pos_begin) return;
    const size_t offsets[4] = {sliding_K01_offset, sliding_K23_offset, sliding_V01_offset, sliding_V23_offset};
    const size_t row_bytes = DK / 2 * sizeof(bf16);
    const size_t window = static_cast<size_t>(SLIDING_WINDOW);
    const size_t count = std::min(pos_end - pos_begin, window);
    const size_t first = pos_begin % window;
    const size_t head_rows = std::min(count, window - first);
    const size_t ranges[2][2] = {{first, head_rows}, {0, count - head_rows}};
    for (const auto& range : ranges){
        if (range[1] == 0) continue;
        for (int s = 0; s < 4; s++){
            const size_t offset_bytes = offsets[s] * sizeof(bf16) + range[0] * row_bytes;
            if (to_device){
                ring.sync_range_to_device_exact(offset_bytes, range[1] * row_bytes);
            }
            else{
                ring.sync_range_from_device_exact(offset_bytes, range[1] * row_bytes);
            }
        }
    }
}

void gemma_npu::Impl::kv_rows_view::sync(bool to_device){
    if (rows == 0) return;
    for (int s = 0; s < 4; s++){
        const size_t offset_bytes = offsets[s] * sizeof(bf16) + row0 * row_bytes;
        if (to_device){
            cache->sync_range_to_device_exact(offset_bytes, rows * row_bytes);
        }
        else{
            cache->sync_range_from_device_exact(offset_bytes, rows * row_bytes);
        }
    }
}

// the global layers' buffers hold MAX_L rows (400 MiB at 64K): the kv_rows_* helpers get views that sync only [row0, row_end)
std::vector<gemma_npu::Impl::kv_rows_view> gemma_npu::Impl::_kv_rows_views(size_t row0, size_t row_end){
    std::vector<kv_rows_view> views;
    views.reserve(this->kv_caches.size());
    const size_t rows = row_end > row0 ? row_end - row0 : 0;
    for (auto& cache : this->kv_caches){
        views.push_back({&cache, {K01_offset, K23_offset, V01_offset, V23_offset}, DK / 2 * sizeof(bf16), row0, rows});
    }
    return views;
}

int gemma_npu::Impl::read_state(hybrid_engine_state& state, int kv_from){
    header_print_r("FLM", "Reading state at context length " + std::to_string(this->current_context_length) + ", K/V rows from " + std::to_string(kv_from));
    const int L = this->current_context_length;
    auto views = this->_kv_rows_views(static_cast<size_t>(std::clamp(kv_from, 0, L)), static_cast<size_t>(L));
    const int length = kv_rows_read(state, views, kv_layout(), L, kv_from, -1, &attn_mask);
    if (length < 0) return -1;
    // a ring that has not wrapped holds rows [0, length) and zeros above them: save only those rows
    const size_t rows = std::min(static_cast<size_t>(length), static_cast<size_t>(SLIDING_WINDOW));
    for (size_t i = 0; i < kv_caches.size(); i++){
        if (attn_mask[i]) continue;
        state.state[i] = buffer<bf16>(4 * rows * DK / 2);
        this->_ring_rows_save(this->kv_caches[i], state.state[i].data(), rows);
    }
    return length;
}

int gemma_npu::Impl::write_state_kv(const hybrid_engine_state& state){
    this->_kv_bfp16_invalidate_all();
    auto views = this->_kv_rows_views(static_cast<size_t>(std::max(state.kv_from, 0)), static_cast<size_t>(std::max(state.context_length, 0)));
    return kv_rows_write(state, views, kv_layout(), this->MAX_L, &attn_mask);
}

int gemma_npu::Impl::write_state(const hybrid_engine_state& state){
    // check the rings before anything is written
    bool ok = state.state.size() == this->kv_caches.size() && state.context_length >= 0;
    const size_t rows = std::min(static_cast<size_t>(std::max(state.context_length, 0)), static_cast<size_t>(SLIDING_WINDOW));
    for (size_t i = 0; ok && i < kv_caches.size(); i++){
        if (!attn_mask[i] && state.state[i].size() != 4 * rows * DK / 2) ok = false;
    }
    auto views = this->_kv_rows_views(static_cast<size_t>(std::max(state.kv_from, 0)), static_cast<size_t>(std::max(state.context_length, 0)));
    const int length = ok ? kv_rows_write(state, views, kv_layout(), this->MAX_L, &attn_mask) : -1;
    if (length < 0){
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(length));
    // ring rows above the saved ones that requests since then may have written (one more for a decode step that
    // stopped before set_context_length): put back the zeros the state was read with
    const size_t ring_dirty = std::min(this->dirty_rows + 1, static_cast<size_t>(SLIDING_WINDOW));
    for (size_t i = 0; i < kv_caches.size(); i++){
        if (attn_mask[i]) continue;
        this->_ring_rows_load(this->kv_caches[i], state.state[i].data(), rows);
        this->_ring_rows_zero(this->kv_caches[i], rows, ring_dirty);
    }
    this->_kv_bfp16_invalidate_all();
    // rows past the length hold what the requests since the state was read left there: put back the zeros of a fresh engine
    auto zero_views = this->_kv_rows_views(static_cast<size_t>(length), this->dirty_rows);
    kv_rows_zero(zero_views, kv_layout(), static_cast<size_t>(length), this->dirty_rows, &attn_mask);
    this->dirty_rows = static_cast<size_t>(length);
    this->set_context_length(length);
    return length;
}

int gemma_npu::Impl::get_current_context_length(){
    return this->current_context_length;
}

void gemma_npu::Impl::update_max_length(uint32_t MAX_L){
    if (MAX_L <= this->MAX_L){
        header_print("FLM", "New length is shorter than the current length, no need to update!");
        return; // no need to update
	}
    this->MAX_L = MAX_L;
    this->kept_runs.clear();
    size_t kv_cache_size = (size_t)MAX_L * DK * 2;   // DK == num_key_value_heads * head_dim
    const size_t old_bf16_elems = kv_bf16_elems(this->SLIDING_WINDOW_PATTERN - 1);
    buffer<bf16> kv_cache_temp(old_bf16_elems);
    size_t original_k01_offset = this->K01_offset;
    size_t original_k23_offset = this->K23_offset;
    size_t original_v01_offset = this->V01_offset;
    size_t original_v23_offset = this->V23_offset;
    this->sequence->set_max_length(MAX_L);
    this->K01_offset = this->sequence->get_k01_offset();
    this->K23_offset = this->sequence->get_k23_offset();
    this->V01_offset = this->sequence->get_v01_offset();
    this->V23_offset = this->sequence->get_v23_offset();
    for (uint32_t i = 0; i < num_hidden_layers; i++){
        if (is_sliding_window(i)){
            continue;
        }
        this->kv_caches[i].sync_from_device(old_bf16_elems);
        memcpy(static_cast<void*>(kv_cache_temp.data()), static_cast<void*>(this->kv_caches[i].data()), old_bf16_elems * sizeof(bf16));
        this->kv_caches[i] = layer.create_bo_buffer<bf16>(this->sequence->get_kv_bfp16_offset(false, 4));
        this->kv_packed_valid[i].assign(MAX_L / KV_CHUNK, 0);
        this->kv_caches[i].memset((bf16)0); // the rows past the old size must start zero

        memcpy(static_cast<void*>(this->kv_caches[i].data() + this->K01_offset), static_cast<void*>(kv_cache_temp.data() + original_k01_offset), (kv_cache_temp.size() / 4) * sizeof(bf16));
        memcpy(static_cast<void*>(this->kv_caches[i].data() + this->V01_offset), static_cast<void*>(kv_cache_temp.data() + original_v01_offset), (kv_cache_temp.size() / 4) * sizeof(bf16));
        memcpy(static_cast<void*>(this->kv_caches[i].data() + this->K23_offset), static_cast<void*>(kv_cache_temp.data() + original_k23_offset), (kv_cache_temp.size() / 4) * sizeof(bf16));
        memcpy(static_cast<void*>(this->kv_caches[i].data() + this->V23_offset), static_cast<void*>(kv_cache_temp.data() + original_v23_offset), (kv_cache_temp.size() / 4) * sizeof(bf16));
        this->kv_caches[i].sync_to_device();
    }
    this->sliding_temp_cache = this->mha_engine.create_bo_buffer<bf16>(kv_cache_size);
    this->temp_dirty = true; // the new scratch was never zeroed
    this->mha_seq_max_l = 0; // the attention sequences depend on MAX_L
    this->set_context_length(this->current_context_length); // regenerate sequence
    this->_free_retired_layers_run(); // it holds the old K/V caches
    this->is_checkpoint_valid = false; // invalidate checkpoint since the underlying buffer has changed
}

void gemma_npu::Impl::_allocate_checkpoint_buffers(){
    this->kv_checkpoint.clear();
    this->kv_checkpoint.resize(num_hidden_layers);
    for (int i = 0; i < num_hidden_layers; i++){
        if (is_sliding_window(i)){
            this->kv_checkpoint[i] = layer.create_bo_buffer<bf16>(kv_bf16_elems(i));
        }
    }
}

int gemma_npu::Impl::checkpoint() {
    header_print_r("FLM", "Creating checkpoint at context length " + std::to_string(this->current_context_length));
    if (!is_checkpoint_valid) {
        _allocate_checkpoint_buffers();
    } // lazy allocation of checkpoint buffers, only allocate when checkpoint is called for the first time
    for (int i = 0; i < num_hidden_layers; i++){
        if (is_sliding_window(i)){
            this->kv_caches[i].sync_from_device(kv_bf16_elems(i));
            memcpy(static_cast<void*>(this->kv_checkpoint[i].data()), static_cast<void*>(this->kv_caches[i].data()), kv_bf16_elems(i) * sizeof(bf16));
        }
    }
    is_checkpoint_valid = true;
    checkpoint_context_length = this->current_context_length;
    return checkpoint_context_length;
}

int gemma_npu::Impl::restore() {
    if (!is_checkpoint_valid) {
        header_print("FLM", "No valid checkpoint found!");
        return -1;
    }
    header_print_r("FLM", "Restoring checkpoint at context length " + std::to_string(checkpoint_context_length));
    for (int i = 0; i < num_hidden_layers; i++){
        if (is_sliding_window(i)){
            this->kv_caches[i].sync_from_device(kv_bf16_elems(i));
            memcpy(static_cast<void*>(this->kv_caches[i].data()), static_cast<void*>(this->kv_checkpoint[i].data()), kv_bf16_elems(i) * sizeof(bf16));
            this->kv_caches[i].sync_to_device(kv_bf16_elems(i));
            std::fill(this->kv_packed_valid[i].begin(), this->kv_packed_valid[i].end(), 0);
        }
    }
    this->rings_restored = true;
    // global layers: rows above the checkpoint still hold what was decoded after it; zero them as write_state does, so
    // the decode replays bit for bit (the attention's max also sees the rows past the context in the newest chunk)
    const size_t restored = static_cast<size_t>(checkpoint_context_length);
    for (uint32_t i = 0; i < num_hidden_layers; i++){
        if (!is_sliding_window(i)){
            this->_kv_bfp16_invalidate_positions(i, restored, std::max(restored, this->dirty_rows));
        }
    }
    auto zero_views = this->_kv_rows_views(restored, this->dirty_rows);
    kv_rows_zero(zero_views, kv_layout(), restored, this->dirty_rows, &attn_mask);
    this->dirty_rows = restored;
    this->set_context_length(checkpoint_context_length); // regenerate sequence
    return checkpoint_context_length;
}

///@brief destructor of gemma_npu
gemma_npu::Impl::~Impl() = default;
/*
gemma_npu::Impl::~Impl(){
    for (int i = 0; i < num_hidden_layers; i++){
        this->kv_caches[i].free();
        this->proj_weights[i].free();
        this->rms_weights[i].free();
    }
    this->kv_caches.clear();
    this->rms_weights.clear();
    this->proj_weights.clear();
    this->rope_weights.release();
    this->weights_p0.release();
    this->weights_p1.release();
    this->x.release();
    this->lm_head.reset();
}
*/
// ===============================================
// Externals for gemma_npu
// ===============================================
gemma_npu::gemma_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L){
    this->_impl = new Impl(config, npu_instance, MAX_L);
}

buffer<bf16> gemma_npu::forward(int ids){
    this->_impl->_finish_clear();
    return this->_impl->forward(ids);
}

buffer<bf16> gemma_npu::prefill(std::vector<int>& ids, void* payload){
    try {
        buffer<bf16> result = this->_impl->prefill(ids, payload);
        return result;
    }
    catch (const std::runtime_error& e) {
        header_print("FLM", e.what());
        throw;
    }
}

void gemma_npu::set_context_length(int L){
    this->_impl->_finish_clear();
    this->_impl->set_context_length(L);
}

void gemma_npu::load_weights(Q4NX& q4nx){
    this->_impl->_finish_clear();
    this->_impl->load_weights(q4nx);
}

void gemma_npu::update_max_length(uint32_t MAX_L){
    this->_impl->_finish_clear();
    this->_impl->update_max_length(MAX_L);
}

void gemma_npu::clear_context(){
    this->_impl->clear_context();
}

buffer<bf16> gemma_npu::get_k_cache(int layer_idx, int idx){
    this->_impl->_finish_clear();
    return this->_impl->get_k_cache(layer_idx, idx);
}

buffer<bf16> gemma_npu::get_v_cache(int layer_idx, int idx){
    this->_impl->_finish_clear();
    return this->_impl->get_v_cache(layer_idx, idx);
}

int gemma_npu::get_current_context_length(){
    return this->_impl->get_current_context_length();
}

int gemma_npu::checkpoint(){
    this->_impl->_finish_clear();
    return this->_impl->checkpoint();
}

int gemma_npu::restore(){
    this->_impl->_finish_clear();
    return this->_impl->restore();
}

std::unique_ptr<hybrid_engine_state> gemma_npu::new_state(){
    return this->_impl->new_state();
}

int gemma_npu::read_state(hybrid_engine_state& state, int kv_from){
    this->_impl->_finish_clear();
    return this->_impl->read_state(state, kv_from);
}

int gemma_npu::write_state(const hybrid_engine_state& state){
    this->_impl->_finish_clear();
    return this->_impl->write_state(state);
}

int gemma_npu::write_state_kv(const hybrid_engine_state& state){
    this->_impl->_finish_clear();
    return this->_impl->write_state_kv(state);
}

extern "C" const flm_state_api* gemma_npu_state_api(void* engine){
    return hybrid_state_api<gemma_npu>(engine);
}

gemma_npu::~gemma_npu(){
    delete this->_impl;
}
