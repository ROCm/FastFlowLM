// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include <limits>
#include <stdexcept>
#include <algorithm>
#include <omp.h>
#ifdef QWEN35_DECODE_PROF
#include <chrono>
#include <cstdio>
#define DP_NOW() std::chrono::steady_clock::now()
#define DP_US(a,b) std::chrono::duration<double,std::micro>((b)-(a)).count()
#include <cstdlib>
// profile-only knobs (QWEN35_DECODE_PROF builds): SPLIT runs the layers one call each, timed per layer kind;
// LMX2 runs lm_head a second time (same hw_context, idempotent); WARM runs set_layer_rtp alone before the runlist
static bool dp_env(const char* n){ const char* v = std::getenv(n); return v && v[0] == '1'; }
static const bool DP_SPLIT = dp_env("QWEN35_DPROF_SPLIT"), DP_LMX2 = dp_env("QWEN35_DPROF_LMX2"), DP_WARM = dp_env("QWEN35_DPROF_WARM");
static std::chrono::steady_clock::time_point dp_last_end{};
#endif
#include "qwen3_5vl_npu_detail.hpp"
#include "utils/load_trace.hpp"
#include "qwen3_5vl_speculate.hpp"
#include "lm_head_q4k.hpp"
#include "metrices.hpp"
#include "utils/error_measure.hpp"
#include "npu_sequences/GateDeltaNetPrefillRuntimeSequence.hpp"
qwen3_5vl_npu::Impl::Impl(LM_Config config, npu_xclbin_manager *npu_instance, qwen3_5vl_npu* parent_ptr, int MAX_L )
    : config(config), npu(npu_instance), parent_ptr(parent_ptr){
    is_vlm = config.get<bool>("is_vlm", false);
    current_context_length = 0;
    // build the weight-shape definition (dimensions + per-layer weight descriptors)
    desc.build(config);
    // an attention layer's cache is K rows then V rows, each half MAX_L rows long; the slot copies
    // and update_max_length find the V half at the middle of the buffer, which needs DK == DV
    if (desc.DK != desc.DV) {
        throw std::runtime_error("qwen3_5vl_npu: DK != DV, the K/V cache layout assumed by checkpoints does not hold");
    }

    vocab_size = desc.vocab_size;
    vocab_size_padded = desc.vocab_size_padded;

    this->MAX_L = std::max(MAX_L, 4096);
    // make MAX_L a power of 2
    float log2_MAX_L = std::log2(this->MAX_L);
    if (log2_MAX_L != std::floor(log2_MAX_L)){
        this->MAX_L = 1 << ((int)std::floor(log2_MAX_L) + 1);
    }
    MAX_L = this->MAX_L; // synchronize MAX_L

    this->sequence = std::make_unique<qwen3_5vl_npu_sequence>(this->desc, config, MAX_L);
    this->V_offset = this->sequence->get_V_offset();

    if (is_vlm){
        flm::load_trace::Scope vision_scope("qwen35.vision_ctor");
        this->qwen3_5vl_image_encoder = std::make_unique<Qwen3_5VLImageEncoder>(config, npu, this->parent_ptr);
    }

    {
        flm::load_trace::Scope layer_scope("qwen35.layer_app");
        layer_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "layer.xclbin"));

        this->layer = layer_app_manager->create_app();
        this->linear_layer = layer_app_manager->create_app();
        this->first_linear_layer = layer_app_manager->create_app();
        this->set_layer_rtp = layer_app_manager->create_app();
        if (!this->npu->is_preemption_enabled()){
            this->layers_run = layer_app_manager->create_runlist();
        }
    }

    // lm_head_q4k.xclbin reads the tied lm_head re-quantized to q4_k at load: 4.625 instead of 8.5 bits per weight, and
    // decode's lm_head is bandwidth bound. Used when the model's xclbin folder has it; QWEN35_LMHEAD_Q8=1 keeps lm_head.xclbin.
    {
        const std::string xdir = utils::path_join(config.exec_path, "xclbins", config.model_name);
        const std::string q4k_lm_head = utils::path_join(xdir, "lm_head_q4k.xclbin");
        const char* keep_q8 = std::getenv("QWEN35_LMHEAD_Q8");
        lm_head_q4k = std::filesystem::exists(q4k_lm_head) && !(keep_q8 && keep_q8[0] == '1');
        // with qwen3_5_decode.switches (built against layer.xclbin and the q4_k lm_head, see qwen3_5vl_launch.hpp) the
        // q4_k lm_head runs in the layer context: two warm switches per token instead of two context switches.
        // Runlists need preemption off; QWEN35_DECODE_NO_SWITCH=1 keeps lm_head in its own context.
        if (lm_head_q4k && !npu->is_preemption_enabled() &&
            dll.ensure(layer_app_manager, utils::path_join(xdir, "qwen3_5_decode.switches"))) {
            header_print("qwen3.5", "decode lm_head shares the layer hardware context (control-packet switches)");
            lm_head_app_manager = layer_app_manager;
        }
        else {
            lm_head_app_manager = npu->register_xclbin(lm_head_q4k ? q4k_lm_head : utils::path_join(xdir, "lm_head.xclbin"));
        }
    }
    this->lm_head = lm_head_app_manager->create_app();

    // allocate all buffers
    flm::load_trace::Scope alloc_scope("qwen35.alloc_buffers");
    rms_weights.resize(desc.num_hidden_layers);
    proj_weights.resize(desc.num_hidden_layers);
    kv_caches.resize(desc.num_hidden_layers);
    rope_rms_weights.resize(desc.num_hidden_layers);
    alpha_proj_cpu.resize(desc.num_hidden_layers);
    beta_proj_cpu.resize(desc.num_hidden_layers);

    size_t attn_total_proj_weights_byte_size = desc.attn_total_proj_weights_byte_size;
    size_t linear_total_proj_weights_byte_size = desc.linear_total_proj_weights_byte_size;
    size_t attn_rms_weights_byte_size = desc.attn_rms_weights_byte_size;

    size_t linear_rms_weights_byte_size = desc.linear_rms_weights_byte_size;
    size_t linear_ssm_weights_byte_size = desc.linear_ssm_weights_byte_size;
    size_t kv_cache_size = desc.get_kv_cache_size(this->MAX_L);

    size_t linear_kv_cache_byte_size = desc.get_linear_cache_size();
    size_t conv_w_byte_size = desc.get_conv_w_size();

    for (size_t i = 0; i < desc.num_hidden_layers; i++){
        if (is_attn_layer(i)){
            this->proj_weights[i] = this->layer.create_bo_buffer<u8>(attn_total_proj_weights_byte_size);
            this->rms_weights[i] = this->layer.create_bo_buffer<bf16>(attn_rms_weights_byte_size / sizeof(bf16));
            this->rope_rms_weights[i] = this->layer.create_bo_buffer<bf16>(desc.RoPE_DIM + desc.DH * 2);
            this->kv_caches[i] = this->layer.create_bo_buffer<bf16>(kv_cache_size);
            this->kv_caches[i].memset((bf16)0);
            this->kv_caches[i].sync_to_device();
        }
        else{
            this->proj_weights[i] = this->linear_layer.create_bo_buffer<u8>(linear_total_proj_weights_byte_size);
            this->rms_weights[i] = this->linear_layer.create_bo_buffer<bf16>(linear_rms_weights_byte_size / sizeof(bf16));
            this->rope_rms_weights[i] = this->linear_layer.create_bo_buffer<bf16>(linear_ssm_weights_byte_size / sizeof(bf16));
            this->kv_caches[i] = this->linear_layer.create_bo_buffer<bf16>(linear_kv_cache_byte_size / sizeof(bf16));
            this->kv_caches[i].memset((bf16)0);
            this->kv_caches[i].sync_to_device();
            this->alpha_proj_cpu[i] = buffer<bf16>((size_t)desc.D * desc.linear_num_v_heads);
            this->beta_proj_cpu[i] = buffer<bf16>((size_t)desc.D * desc.linear_num_v_heads);
        }
    }

    x = layer.create_bo_buffer<bf16>(desc.D * 2);
    lm_head_weights = layer.create_bo_buffer<u8>(desc.get_lm_head_w_size(lm_head_q4k ? flm_q4k : flm_q80));
    logits = layer.create_bo_buffer<bf16>(desc.vocab_size_padded);
    logits_valid = buffer<bf16>(logits.data(), desc.vocab_size);

    this->clear_context();
    // the embedding table is created in load_weights, once we know whether the
    // checkpoint stores model.embed_tokens or only the tied q8_0 lm_head.

    {
        flm::load_trace::Scope pctx_scope("qwen35.prefill_ctx");
        pctx = std::make_unique<qwen3_5vl_prefill_context>(npu, &desc, sequence.get(), config);
    }

    lm_head = this->lm_head_app_manager->create_app();
    this->sequence->gen_lm_head_seq(lm_head.seq(), desc.vocab_size_padded, desc.D, lm_head_q4k ? flm_q4k : flm_q80);
    this->lm_head_run = lm_head.create_run(this->logits, this->lm_head_weights, this->x);
#if !defined(FLM_USE_HRX)
    if (pctx && pctx->ll.ready && pctx->ll.has("mm_then_lm") && pctx->ll.has("lm_then_mm")) {
        this->prefill_lm_head = pctx->gemm_app_manager->create_app();
        this->sequence->gen_lm_head_seq(this->prefill_lm_head.seq(), desc.vocab_size_padded, desc.D, lm_head_q4k ? flm_q4k : flm_q80);
        std::vector<qwen3_5vl_launch::hop> hops(1);
        hops[0].to = "mm_then_lm";
        hops[0].runs.push_back(this->prefill_lm_head.create_run(this->logits, this->lm_head_weights, this->x));
        // Defer lm_then_mm to the start of the next prefill (overlapped with embed_layer0);
        // prefill_mm_to_lm overlaps with Layer 23's 1-row CPU MLP when spec is inactive.
        this->prefill_lm_head_window = pctx->ll.build(pctx->gemm_app_manager, hops, nullptr, false);
        std::vector<qwen3_5vl_launch::hop> empty_hops;
        this->prefill_mm_to_lm = pctx->ll.build(pctx->gemm_app_manager, empty_hops, "mm_then_lm", false);
        this->prefill_lm_run = this->prefill_lm_head.create_run(this->logits, this->lm_head_weights, this->x);
        this->prefill_lm_restore = pctx->ll.build(pctx->gemm_app_manager, empty_hops, "lm_then_mm", false);
        header_print("qwen3.5", "prefill lm_head shares the mm hardware context (control-packet switches)");
    }
#endif

    this->sequence->gen_layer_seq(this->linear_layer.seq(), 0, false, false);
    this->sequence->gen_layer_seq(this->first_linear_layer.seq(), 0, false, true);

    set_context_length(0, 0);
}

void qwen3_5vl_npu::Impl::load_weights(Q4NX& q4nx){
    flm::load_trace::Scope load_scope("qwen35.load_weights");

    // read qkv weights
    if(is_vlm){
        flm::load_trace::Scope vision_weights_scope("qwen35.vision_weights");
        SafeTensors vision_weights(config.get<std::string>("vision_model_weight", ""));
        this->qwen3_5vl_image_encoder->init_weights(vision_weights);
    }
    // Newer converters tie the word embeddings and emit only the quantized
    // lm_head, so fall back to dequantizing the embedding out of it.
    {
        flm::load_trace::Scope embedding_scope("qwen35.embedding");
        if (q4nx.has_tensor("model.embed_tokens.weight")){
            this->embedding = std::make_unique<Embedding>(desc.vocab_size, desc.D);
            this->embedding->init_weights(&q4nx, "model.embed_tokens");
        }
        else{
            this->embedding_q8 = std::make_unique<embedding_q8_0>(desc.vocab_size, desc.D);
            this->embedding_q8->init_weights(q4nx, utils::path_join(config.model_path, "model.q4nx"), "lm_head.weight");
        }
    }

    {
        flm::load_trace::Scope layer_weights_scope("qwen35.layer_weights");
        for (int i = 0; i < desc.num_hidden_layers; i++){
            if (desc.is_attn_layer(i)){
                desc.load_attn_weights(i, q4nx, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i]);
            }
            else{
                desc.load_linear_weights(i, q4nx, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->alpha_proj_cpu[i], this->beta_proj_cpu[i]);
            }
        }
    }

    {
        buffer<bf16> final_rms_norm_weight;
        q4nx.load_weights(final_rms_norm_weight, "model.norm.weight");
        memcpy(this->x.data() + desc.D, final_rms_norm_weight.data(), desc.D * sizeof(bf16));
        this->x.sync_to_device();
    }
    {
        flm::load_trace::Scope lm_head_scope("qwen35.lm_head");
        buffer<u8> lm_head_w;
        q4nx.load_weights(lm_head_w, "lm_head.weight");
        if (lm_head_q4k) {
            namespace lq = qwen3_5vl_lm_head_q4k;
            const int64_t nb = lm_head_w.size() / lq::Q80_BLOCK;
            buffer<u8> lm_head_q4(nb * lq::Q4K_BLOCK);
            #pragma omp parallel for schedule(dynamic, 64)
            for (int64_t b = 0; b < nb; b++) {
                lq::q80_to_q4k(lm_head_w.data() + b * lq::Q80_BLOCK, lm_head_q4.data() + b * lq::Q4K_BLOCK);
            }
            desc.reorder_cpy_lm_head(this->lm_head_weights.data(), lm_head_q4, desc.D, flm_q4k, 4);
        }
        else {
            desc.reorder_cpy_lm_head(this->lm_head_weights.data(), lm_head_w, desc.D, flm_q80, 4);
        }
        this->lm_head_weights.sync_to_device();
        // qwen3.5-dflash2: the drafter's head rows come from the Q8_0 lm_head
        {
            flm::load_trace::Scope spec_scope("qwen35.spec_load");
            spec_load(lm_head_w);
        }
    }

    this->clear_context();
}

void qwen3_5vl_npu::Impl::_set_rope_rms_weights(int idx){
    int RoPE_DIM = desc.RoPE_DIM;
    buffer<bf16> cos_buf(RoPE_DIM / 2);
    buffer<bf16> sin_buf(RoPE_DIM / 2);

    for (int j = 0; j < RoPE_DIM / 2; j++){
        cos_buf[j] = (bf16)cos(inv_freq[j] * idx);
        sin_buf[j] = (bf16)sin(inv_freq[j] * idx);
    }

    for (int i = 0; i < desc.num_hidden_layers; i++){
        if (is_attn_layer(i)){
            bf16* w_rope_ptr = this->rope_rms_weights[i].data();
            memcpy(w_rope_ptr, cos_buf.data(), RoPE_DIM * sizeof(bf16) / 2);
            memcpy(w_rope_ptr + RoPE_DIM / 2, sin_buf.data(), RoPE_DIM * sizeof(bf16) / 2);
            this->rope_rms_weights[i].sync_to_device();
        }
    }
}

void qwen3_5vl_npu::Impl::set_context_length(int L, int new_general_token_idx){
    this->current_context_length = L;
    this->general_token_idx = new_general_token_idx;
    // decode writes the attention rows from here on: the prefill's bfp16 K / V^T copies of them go stale
    if (pctx && pctx->attn_block) pctx->attn_block->kv_cache_changed(L);

    this->sequence->gen_set_context(this->set_layer_rtp.seq(), L + 1);
    this->sequence->gen_layer_seq(this->layer.seq(), L + 1, true);
    if (!this->npu->is_preemption_enabled()){
        this->layers_run.reset();

        this->layers_run.add(this->set_layer_rtp.create_run());
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
            if (is_attn_layer(i)){
                this->layers_run.add(this->layer.create_run(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]));
            }
            else {
                if (is_first_linear_layer(i)) {
                    this->layers_run.add(this->first_linear_layer.create_run(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]));
                }
                else  {
                    this->layers_run.add(this->linear_layer.create_run(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]));
                }
            }
        }
    }

    this->_set_rope_rms_weights(new_general_token_idx);
}

void qwen3_5vl_npu::Impl::lm_head_start(){
#if !defined(FLM_USE_HRX)
    if (dll.ready) {
        // lm_head's arguments never change: the window is built once and executed every token
        if (!this->lm_head_window) {
            std::vector<qwen3_5vl_launch::hop> hops(1);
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

void qwen3_5vl_npu::Impl::lm_head_wait(){
#if !defined(FLM_USE_HRX)
    if (dll.ready) {
        flm::npu::wait_for_completion(this->lm_head_window, "lm_head_window");
        return;
    }
#endif
    flm::npu::wait_for_completion(this->lm_head_run, "lm_head_run");
}

buffer<bf16> qwen3_5vl_npu::Impl::forward(int ids){
    spec_settle();
#ifdef QWEN35_DECODE_PROF
    auto t0 = DP_NOW();
#endif
    // a token without taps: the drafter restarts at the next cycle's anchor
    spec_forget(this->current_context_length + 1, false);
    this->embed_forward(ids, this->x);
    this->x.sync_to_device();

#ifdef QWEN35_DECODE_PROF
    auto t1 = DP_NOW();
    // gap: host time between the previous forward's return and this call (sampling, detok, framework)
    const double dp_gap = dp_last_end.time_since_epoch().count() ? DP_US(dp_last_end, t0) : 0.0;
    double dp_warm = 0, dp_k[4] = {0, 0, 0, 0};   // set_layer_rtp, first linear, linear (sum), attn (sum)
    if (DP_WARM) {
        set_layer_rtp();
        dp_warm = DP_US(t1, DP_NOW());
        t1 = DP_NOW();
    }
    if (DP_SPLIT) {
        auto a = DP_NOW();
        set_layer_rtp();
        auto b = DP_NOW(); dp_k[0] += DP_US(a, b); a = b;
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
            int k;
            if (is_attn_layer(i)){
                this->layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]); k = 3;
            }
            else if (is_first_linear_layer(i)) {
                this->first_linear_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]); k = 1;
            }
            else {
                this->linear_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]); k = 2;
            }
            b = DP_NOW(); dp_k[k] += DP_US(a, b); a = b;
        }
    } else
#endif
    if (!this->npu->is_preemption_enabled()){
        this->layers_run.execute();
        flm::npu::wait_for_completion(this->layers_run, "layers_run");
    }
    else{
        set_layer_rtp();
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
            if (is_attn_layer(i)){
                this->layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]);
            }
            else if (is_first_linear_layer(i)) {
                this->first_linear_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]);
            }
            else  {
                this->linear_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]);
            }
        }
    }

#ifdef QWEN35_DECODE_PROF
    auto t2 = DP_NOW();
#endif
    this->x.sync_to_device();
    this->lm_head_start();
#ifdef QWEN35_DECODE_PROF
    auto t3 = DP_NOW();
#endif
    this->set_context_length(this->current_context_length + 1, this->general_token_idx + 1);
#ifdef QWEN35_DECODE_PROF
    auto t4 = DP_NOW();
#endif
    this->lm_head_wait();
#ifdef QWEN35_DECODE_PROF
    auto t5 = DP_NOW();
#endif
    this->logits.sync_from_device();
#ifdef QWEN35_DECODE_PROF
    auto t6 = DP_NOW();
    fprintf(stderr, "DECPROF embed %.0f layers %.0f xsync+lmstart %.0f setctx(host) %.0f lm_wait %.0f logits_sync %.0f total %.0f us\n", DP_US(t0,t1), DP_US(t1,t2), DP_US(t2,t3), DP_US(t3,t4), DP_US(t4,t5), DP_US(t5,t6), DP_US(t0,t6));
    double dp_lm2 = 0;
    if (DP_LMX2) {
        auto a = DP_NOW();
        this->lm_head_start();
        this->lm_head_wait();
        dp_lm2 = DP_US(a, DP_NOW());
    }
    fprintf(stderr, "DECPROF2 gap %.0f warm_rtp %.0f rtp %.0f lin1 %.0f lin %.0f attn %.0f lm2 %.0f us\n", dp_gap, dp_warm, dp_k[0], dp_k[1], dp_k[2], dp_k[3], dp_lm2);
    dp_last_end = DP_NOW();
#endif
    return this->logits_valid;
}

buffer<bf16> qwen3_5vl_npu::Impl::prefill(std::vector<int>& ids, void* payload){
    spec_settle();
#ifdef MVPREFILL
    header_print("warning", "Prefilling with Decoder, Slow!");
    return this->_prefill_with_mv(ids);
#else
    return this->_prefill_with_mm(ids, payload);
#endif
}

buffer<bf16> qwen3_5vl_npu::Impl::_prefill_with_mv(std::vector<int>& ids, void* payload){
    for (int i = 0; i < (int)ids.size(); i++){
        this->embed_forward(ids[i], this->x);
        this->x.sync_to_device();
        set_layer_rtp();
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
            if (is_attn_layer(i)){
                this->layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]);
            }
            else if (is_first_linear_layer(i)) {
                this->first_linear_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]);
            }
            else  {
                this->linear_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]);
            }
        }
        this->set_context_length(this->current_context_length + 1, this->general_token_idx + 1);
        std::cout << "Token " << i << " done!" << std::endl;
    }
    this->lm_head_start();
    this->lm_head_wait();
    this->logits.sync_from_device();

    utils::print_matrix(logits_valid, desc.vocab_size);

    return logits_valid;
}

buffer<bf16> qwen3_5vl_npu::Impl::_prefill_with_mm(std::vector<int>& ids, void* payload){
#ifdef ENABLE_DEBUG
    SafeTensors aref(utils::path_join(config.model_path, "gated_attention_0.8B.safetensors"));
    buffer<int> input_ids; aref.load_weights(input_ids, "input_ids");
#endif
    int L_in = ids.size();
#if !defined(FLM_USE_HRX)
    bool lm_restore_inflight = false;
    if (this->prefill_lm_pending && this->prefill_lm_restore) {
        this->prefill_lm_restore.execute();
        lm_restore_inflight = true;
        this->prefill_lm_pending = false;
    }
    pctx->lm_restored = lm_restore_inflight;
#endif

#ifdef ENABLE_DEBUG
    std::cout << std::endl;
    header_print("DEBUG", "DEBUG ENABLED!");
    L_in = input_ids.size();
    ids.resize(L_in);
    memcpy(ids.data(), input_ids.data(), L_in * sizeof(int));
    header_print("DEBUG", "Debuging input ids:" << L_in);
#endif

    const size_t hs_elems = (size_t)desc.D * L_in;
    if (this->hidden_states_buf.size() < hs_elems)
        this->hidden_states_buf = buffer<bf16>(hs_elems);
    buffer<bf16> hidden_states(this->hidden_states_buf.data(), hs_elems);
    tensor_2d<bf16> hidden_states_2d(hidden_states, desc.D);

    std::vector<std::vector<bf16>> image_embedding;
#ifdef QWEN35_DECODE_PROF
    auto vp0 = DP_NOW();
#endif

    if(is_vlm && payload != nullptr){
        image_embedding = this->qwen3_5vl_image_encoder->encode(payload);
    }
#ifdef QWEN35_DECODE_PROF
    auto vp1 = DP_NOW();
#endif

    bf16 * vision_token_ptr = (payload != nullptr)? image_embedding[0].data() : nullptr;
    std::vector<bool> vision_mask(L_in);
    std::vector<int> input_idx = this->get_input_idx(vision_mask, ids, (qwen3_5vl_image_payload_t*)payload);

    this->embed_prefetch(ids);
    // a text prompt on the q8 or bf16 table: its rows looked up in parallel per 512-row chunk so layer 0's input norm,
    // z projection and alpha/beta overlap with embedding (embed_layer0). QWEN35_EMBED_SERIAL=1 keeps the per-token loop;
    // QWEN35_NO_L0_OPT=1 disables the bf16 embed_layer0 path.
    static const bool embed_serial = std::getenv("QWEN35_EMBED_SERIAL") != nullptr;
    static const bool no_l0_opt = std::getenv("QWEN35_NO_L0_OPT") != nullptr;
    const bool text_only = payload == nullptr || std::none_of(vision_mask.begin(), vision_mask.end(), [](bool v) { return v; });
    if (!this->embedding && this->embedding_q8 && text_only && !embed_serial) {
        // per 512 rows, layer 0's input norm and z projection started as each chunk is embedded (embed_layer0)
        auto embed = [&](int r0, int r1) {
            this->embedding_q8->forward_rows(ids.data() + r0, r1 - r0, hidden_states.data() + (size_t)r0 * desc.D,
                                             qwen3_5vl_acc16::PACK_THREADS);
        };
        if (!pctx->embed_layer0(hidden_states, L_in, embed, rms_weights[0], proj_weights[0], alpha_proj_cpu[0],
                                beta_proj_cpu[0], rope_rms_weights[0]))
            embed(0, L_in);
    } else if (this->embedding && text_only && !embed_serial && !no_l0_opt) {
        const bf16* emb_w = this->embedding->w.data();
        bf16* hs_ptr = hidden_states.data();
        const int* id_ptr = ids.data();
        const size_t D = desc.D;
        auto embed = [hs_ptr, id_ptr, emb_w, D](int r0, int r1) {
            #pragma omp parallel for num_threads(qwen3_5vl_acc16::PACK_THREADS) schedule(static)
            for (int l = r0; l < r1; l++)
                std::memcpy(hs_ptr + (size_t)l * D, emb_w + (size_t)id_ptr[l] * D, D * sizeof(bf16));
        };
        if (!pctx->embed_layer0(hidden_states, L_in, embed, rms_weights[0], proj_weights[0], alpha_proj_cpu[0],
                                beta_proj_cpu[0], rope_rms_weights[0]))
            embed(0, L_in);
    } else
    for (int l = 0; l < L_in; l++) {
        if (vision_mask[l] && ((payload != nullptr))){
            memcpy(hidden_states_2d[l].data(), vision_token_ptr, desc.D * sizeof(bf16));
            vision_token_ptr += desc.D;
        }
        else {
            this->embed_forward(ids[l], hidden_states_2d[l]);
        }
    }

#ifdef ENABLE_DEBUG
    buffer<bf16> embed_ref;
    aref.load_weights(embed_ref, "embeddings");
    print_error_metrics(
        hidden_states.data(), embed_ref.data(),
        1,
        L_in, desc.D,
        L_in, desc.D
    );
#endif

#ifdef QWEN35_DECODE_PROF
    auto vp2 = DP_NOW();
#endif
    time_utils::time_point start = time_utils::now();
    // only the last row of the last layer's output reaches lm_head: that layer's rows from the last 512-row chunk on
    // (its K / V rows all written; not when the drafter taps it). QWEN35_NO_LAST_TRUNC=1 computes every row
    static const bool no_last_trunc = std::getenv("QWEN35_NO_LAST_TRUNC") != nullptr;
    const int last_layer = desc.num_hidden_layers - 1;
    const int last_from = no_last_trunc || spec_tapped(last_layer) ? 0 : (L_in - 1) / 512 * 512;
    // deferring a tapped layer's pack_tap into the following linear layer's ~6.5 ms conv_mm+group0 wait hides it
    // completely without stealing cycles from the last MLP chunk; QWEN35_NO_TAP_DEFER=1 runs it inline as before
    static const bool no_tap_defer = std::getenv("QWEN35_NO_TAP_DEFER") != nullptr;
    static const bool lm_serial = std::getenv("QWEN35_NO_LM_OVERLAP") != nullptr;
#if !defined(FLM_USE_HRX)
    if (lm_restore_inflight) {
        flm::npu::wait_for_completion(this->prefill_lm_restore, "prefill_lm_restore");
    }
    bool mm_to_lm_inflight = false;
    pctx->on_last_cpu_mlp = {};
    if (!lm_serial && !this->spec && this->prefill_mm_to_lm) {
        pctx->on_last_cpu_mlp = [this, &mm_to_lm_inflight]() {
            this->prefill_mm_to_lm.execute();
            mm_to_lm_inflight = true;
        };
    }
#endif
    std::function<void()> pending_tap;
    for (int layer_idx = 0; layer_idx < desc.num_hidden_layers; layer_idx++) {
        const bool defer_tap = !no_tap_defer && spec_tapped(layer_idx)
            && layer_idx + 1 < desc.num_hidden_layers && !desc.is_attn_layer(layer_idx + 1);
        bool tap_done = false;
        auto tap_chunk = defer_tap
            ? std::function<void(int, int, bool)>{}
            : spec_tap_chunk_fn(layer_idx, hidden_states.data(), L_in, this->current_context_length, tap_done);
        auto ret = pctx->forward(layer_idx, hidden_states, L_in, proj_weights[layer_idx], rms_weights[layer_idx], rope_rms_weights[layer_idx], kv_caches[layer_idx], input_idx, alpha_proj_cpu[layer_idx], beta_proj_cpu[layer_idx], this->current_context_length,
                                 layer_idx + 1 < desc.num_hidden_layers ? rms_weights[layer_idx + 1].data() : nullptr,
                                 layer_idx == last_layer ? last_from : 0,
                                 layer_idx + 1 < desc.num_hidden_layers && !desc.is_attn_layer(layer_idx + 1) ? &alpha_proj_cpu[layer_idx + 1] : nullptr,
                                 layer_idx + 1 < desc.num_hidden_layers && !desc.is_attn_layer(layer_idx + 1) ? &beta_proj_cpu[layer_idx + 1] : nullptr,
                                 layer_idx + 1 < desc.num_hidden_layers && !desc.is_attn_layer(layer_idx + 1) ? &rope_rms_weights[layer_idx + 1] : nullptr,
                                 layer_idx + 1 < desc.num_hidden_layers ? &proj_weights[layer_idx + 1] : nullptr,
                                 tap_chunk,
                                 pending_tap ? &pending_tap : nullptr);
        if (pending_tap) { pending_tap(); pending_tap = {}; }
        // the drafter's taps: hidden_states holds this layer's output
        if (defer_tap) {
            const bf16* hs_ptr = hidden_states.data();
            const int l_in = L_in, pos0 = this->current_context_length;
            pending_tap = [this, layer_idx, hs_ptr, l_in, pos0]() {
                this->spec_taps(layer_idx, hs_ptr, l_in, pos0);
            };
        } else if (tap_done) spec_taps_finish(layer_idx, L_in, this->current_context_length);
        else spec_taps(layer_idx, hidden_states.data(), L_in, this->current_context_length);

        // buffer<bf16> ref;
        // aref.load_weights(ref, "layer_output");
        // print_error_metrics(
        //     ret.data(), ref.data(),
        //     1,
        //     L_in, desc.D,
        //     L_in, desc.D
        // );
        // exit(0);
    }
    if (pending_tap) { pending_tap(); pending_tap = {}; }
    pctx->on_last_cpu_mlp = {};
    // the decode setup for the new length (~2.7 ms on the host) while lm_head runs, as forward() does;
    // QWEN35_NO_LM_OVERLAP=1 runs them one after the other
    // the drafter's k / v rows of the prompt while the array holds the mm overlay
    spec_prime(L_in, this->current_context_length, !lm_serial);

    buffer<bf16> predict = hidden_states_2d[L_in - 1];
    // the lm_head weights are written and flushed once in load_weights: flushing them again (~350 MB of cache lines)
    // cost ~2 ms per 1k prefill. QWEN35_LMHEAD_RESYNC=1 keeps the old flush.
    static const bool lm_resync = std::getenv("QWEN35_LMHEAD_RESYNC") != nullptr;
    if (lm_resync) this->lm_head_weights.sync_to_device();
#ifdef QWEN35_DECODE_PROF
    auto vp3 = DP_NOW();
#endif
    if (lm_serial) {
        pctx->attn_block->flush_deferred_kv();
        get_logits(predict);
        this->set_context_length(this->current_context_length + L_in, input_idx[L_in * 3 - 1] + 1);
    } else {
        memcpy(this->x.data(), predict.data(), desc.D * sizeof(bf16));
        this->x.sync_to_device();
#if !defined(FLM_USE_HRX)
        if (mm_to_lm_inflight) {
            flm::npu::wait_for_completion(this->prefill_mm_to_lm, "prefill_mm_to_lm");
            this->prefill_lm_run.start();
            this->prefill_lm_pending = true;
            pctx->attn_block->flush_deferred_kv();
            this->spec_prime_sync();
            this->set_context_length(this->current_context_length + L_in, input_idx[L_in * 3 - 1] + 1);
            flm::npu::wait_for_completion(this->prefill_lm_run, "prefill_lm_run");
            this->logits.sync_from_device();
        } else if (this->prefill_lm_head_window) {
            this->prefill_lm_head_window.execute();
            this->prefill_lm_pending = true;
            pctx->attn_block->flush_deferred_kv();
            this->spec_prime_sync();
            this->set_context_length(this->current_context_length + L_in, input_idx[L_in * 3 - 1] + 1);
            flm::npu::wait_for_completion(this->prefill_lm_head_window, "prefill_lm_head_window");
            this->logits.sync_from_device();
        } else
#endif
        {
            this->lm_head_start();
            pctx->attn_block->flush_deferred_kv();
            this->spec_prime_sync();
            this->set_context_length(this->current_context_length + L_in, input_idx[L_in * 3 - 1] + 1);
            this->lm_head_wait();
            this->logits.sync_from_device();
        }
    }
#ifdef QWEN35_DECODE_PROF
    printf("PREFPROF L %d encode %.0f embed %.0f layers %.0f lm_head %.0f total %.0f us\n", L_in, DP_US(vp0, vp1),
           DP_US(vp1, vp2), DP_US(vp2, vp3), DP_US(vp3, DP_NOW()), DP_US(vp0, DP_NOW()));
    fflush(stdout);
#endif

    return logits_valid;
}

std::vector<int> qwen3_5vl_npu::Impl::get_input_idx(std::vector<bool>& vision_mask, std::vector<int>& tokens, qwen3_5vl_image_payload_t* image_payload){
    int l = tokens.size();
    bool in_image = false;
    int image_counter = 0;

    // Optimization: Cached width and counters to avoid expensive division/modulo operations
    int current_w = 0;
    int cur_row = 0;
    int cur_col = 0;

    std::vector<int> input_idx(l * 3);
    for (int i = 0; i < tokens.size(); i++){
        vision_mask[i] = (tokens[i] == image_soft_token_id);
        if (vision_mask[i]){
            if (!in_image){
                in_image = true;
                // Update cached width for the new image block
                current_w = image_payload->images[image_counter].grid_w / 2;
                cur_row = 0;
                cur_col = 0;
            }

            input_idx[i * 3 + 0] = general_token_idx;
            input_idx[i * 3 + 1] = general_token_idx + cur_row;
            input_idx[i * 3 + 2] = general_token_idx + cur_col;

            // Advance counters
            cur_col++;
            if (cur_col == current_w) {
                cur_col = 0;
                cur_row++;
            }
        }
        else {
            if (in_image){
                in_image = false;
                general_token_idx += std::max(image_payload->images[image_counter].grid_h,
                                           image_payload->images[image_counter].grid_w) / 2;
                image_counter++;
            }
            input_idx[i * 3 + 0] = general_token_idx;
            input_idx[i * 3 + 1] = general_token_idx;
            input_idx[i * 3 + 2] = general_token_idx;
            general_token_idx += 1;
        }
    }

    return input_idx;
}

buffer<bf16> qwen3_5vl_npu::Impl::get_k_cache(int layer_idx, int idx){
    spec_settle();
    this->kv_caches[layer_idx].sync_from_device();
    buffer<bf16> k_cache(desc.DK);
    bf16* k_cache_ptr = this->kv_caches[layer_idx].data();
    uint32_t offset = idx * desc.DK;
    memcpy(static_cast<void*>(k_cache.data()), static_cast<void*>(k_cache_ptr + offset), desc.DK * sizeof(bf16));

    return k_cache;
}

buffer<bf16> qwen3_5vl_npu::Impl::get_v_cache(int layer_idx, int idx){
    spec_settle();
    this->kv_caches[layer_idx].sync_from_device();
    buffer<bf16> v_cache(desc.DV);
    bf16* v_cache_ptr = this->kv_caches[layer_idx].data();
    uint32_t offset = idx * desc.DV;
    memcpy(static_cast<void*>(v_cache.data()), static_cast<void*>(v_cache_ptr + offset), desc.DV * sizeof(bf16));
    return v_cache;
}

buffer<bf16> qwen3_5vl_npu::Impl::get_logits(buffer<bf16>& predict){
    memcpy(this->x.data(), predict.data(), desc.D * sizeof(bf16));
    this->x.sync_to_device();
    this->lm_head_start();
    this->lm_head_wait();
    this->logits.sync_from_device();
    return this->logits_valid;
}

size_t qwen3_5vl_npu::Impl::state_row_bytes() {
    size_t attention_layers = 0;
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        attention_layers += is_attn_layer(i) ? 1 : 0;
    }
    return attention_layers * (static_cast<size_t>(desc.DK) + desc.DV) * sizeof(bf16);
}

size_t qwen3_5vl_npu::Impl::state_fixed_bytes() {
    size_t bytes = 0;
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        if (!is_attn_layer(i)) {
            bytes += this->kv_caches[i].size() * sizeof(bf16);
        }
    }
    return bytes;
}

std::unique_ptr<hybrid_engine_state> qwen3_5vl_npu::Impl::new_state() {
    return std::make_unique<hybrid_engine_state>(state_fixed_bytes(), state_row_bytes());
}

int qwen3_5vl_npu::Impl::read_state(hybrid_engine_state& base, int kv_from) {
    spec_settle();
    auto* st = &base;
    if (st == nullptr) {
        return -1;
    }
    const int length = this->current_context_length;
    kv_from = std::clamp(kv_from, 0, length);
    st->state.resize(desc.num_hidden_layers);
    st->kv_k.resize(desc.num_hidden_layers);
    st->kv_v.resize(desc.num_hidden_layers);
    header_print_r("FLM", "Reading state at context length " + std::to_string(length) + ", K/V rows from " + std::to_string(kv_from));
    const size_t rows = static_cast<size_t>(length - kv_from);
    for (int i = 0; i < desc.num_hidden_layers; i++) {
        if (!is_attn_layer(i)) {
            this->kv_caches[i].sync_from_device();
            if (st->state[i].size() != this->kv_caches[i].size()) st->state[i] = buffer<bf16>(this->kv_caches[i].size());
            memcpy(st->state[i].data(), this->kv_caches[i].data(), this->kv_caches[i].size() * sizeof(bf16));
            this->kv_caches[i].sync_to_device();
        }
        else if (rows > 0) {
            // K rows then V rows, one DK / DV row per position; the V half starts at the middle of the buffer
            const size_t k_off = static_cast<size_t>(kv_from) * desc.DK * sizeof(bf16);
            const size_t k_bytes = rows * desc.DK * sizeof(bf16);
            const size_t v_off = ((this->kv_caches[i].size() / 2) + static_cast<size_t>(kv_from) * desc.DV) * sizeof(bf16);
            const size_t v_bytes = rows * desc.DV * sizeof(bf16);
            this->kv_caches[i].sync_range_from_device_exact(k_off, k_bytes);
            this->kv_caches[i].sync_range_from_device_exact(v_off, v_bytes);
            if (st->kv_k[i].size() != rows * desc.DK) st->kv_k[i] = buffer<bf16>(rows * desc.DK);
            if (st->kv_v[i].size() != rows * desc.DV) st->kv_v[i] = buffer<bf16>(rows * desc.DV);
            memcpy(st->kv_k[i].data(), this->kv_caches[i].data() + static_cast<size_t>(kv_from) * desc.DK, k_bytes);
            memcpy(st->kv_v[i].data(), this->kv_caches[i].data() + (this->kv_caches[i].size() / 2) + static_cast<size_t>(kv_from) * desc.DV, v_bytes);
        }
        else {
            // nothing to keep: a reused state must not hold rows of its previous contents
            st->kv_k[i] = buffer<bf16>();
            st->kv_v[i] = buffer<bf16>();
        }
    }
    st->filled = true;
    st->context_length = length;
    st->general_token_idx = this->general_token_idx;
    st->kv_from = kv_from;
    return length;
}

/// @brief whether `st` holds what this engine's write_state needs (a state of another engine would not)
static bool qwen3_5vl_state_fits(const hybrid_engine_state* st, const std::vector<buffer<bf16>>& kv_caches, const qwen3_5vl_desc& desc, int full_attention_interval) {
    if (st == nullptr || !st->filled || st->state.size() != desc.num_hidden_layers) {
        return false;
    }
    const size_t rows = static_cast<size_t>(st->context_length - st->kv_from);
    for (int i = 0; i < desc.num_hidden_layers; i++) {
        const bool attn = (i % full_attention_interval) == (full_attention_interval - 1);
        if (attn ? (rows > 0 && (st->kv_k[i].size() != rows * desc.DK || st->kv_v[i].size() != rows * desc.DV))
                 : st->state[i].size() != kv_caches[i].size()) {
            return false;
        }
    }
    return true;
}

int qwen3_5vl_npu::Impl::write_state_kv(const hybrid_engine_state& base) {
    spec_settle();
    const auto* st = &base;
    if (!qwen3_5vl_state_fits(st, this->kv_caches, desc, full_attention_interval)) {
        return -1;
    }
    const size_t rows = static_cast<size_t>(st->context_length - st->kv_from);
    if (rows == 0) {
        return st->context_length;
    }
    if (pctx && pctx->attn_block) pctx->attn_block->kv_cache_changed(st->kv_from);
    for (int i = 0; i < desc.num_hidden_layers; i++) {
        if (is_attn_layer(i)) {
            this->kv_caches[i].sync_from_device();
            memcpy(this->kv_caches[i].data() + static_cast<size_t>(st->kv_from) * desc.DK, st->kv_k[i].data(), rows * desc.DK * sizeof(bf16));
            memcpy(this->kv_caches[i].data() + (this->kv_caches[i].size() / 2) + static_cast<size_t>(st->kv_from) * desc.DV, st->kv_v[i].data(), rows * desc.DV * sizeof(bf16));
            this->kv_caches[i].sync_to_device();
        }
    }
    return st->context_length;
}

int qwen3_5vl_npu::Impl::write_state(const hybrid_engine_state& base) {
    spec_settle();
    const auto* st = &base;
    if (!qwen3_5vl_state_fits(st, this->kv_caches, desc, full_attention_interval)) {
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(st->context_length));
    const size_t rows = static_cast<size_t>(st->context_length - st->kv_from);
    if (pctx && pctx->attn_block) pctx->attn_block->kv_cache_changed(st->kv_from);
    for (int i = 0; i < desc.num_hidden_layers; i++) {
        this->kv_caches[i].sync_from_device();
        if (!is_attn_layer(i)) {
            memcpy(this->kv_caches[i].data(), st->state[i].data(), st->state[i].size() * sizeof(bf16));
        }
        else {
            if (rows > 0) {
                memcpy(this->kv_caches[i].data() + static_cast<size_t>(st->kv_from) * desc.DK, st->kv_k[i].data(), rows * desc.DK * sizeof(bf16));
                memcpy(this->kv_caches[i].data() + (this->kv_caches[i].size() / 2) + static_cast<size_t>(st->kv_from) * desc.DV, st->kv_v[i].data(), rows * desc.DV * sizeof(bf16));
            }
            // Rows past the restored length hold whatever the requests since the
            // state was read left there. The kernels do not rely on the length alone to
            // keep them out of attention, so put back the zeros a fresh context has.
            const size_t from = static_cast<size_t>(st->context_length);
            const size_t half = this->kv_caches[i].size() / 2;
            memset(this->kv_caches[i].data() + from * desc.DK, 0, (half - from * desc.DK) * sizeof(bf16));
            memset(this->kv_caches[i].data() + half + from * desc.DV, 0, (half - from * desc.DV) * sizeof(bf16));
        }
        this->kv_caches[i].sync_to_device();
    }
    this->current_context_length = st->context_length;
    this->general_token_idx = st->general_token_idx;
    this->set_context_length(this->current_context_length, this->general_token_idx);
    spec_forget(this->current_context_length, true);
    return this->current_context_length;
}

void qwen3_5vl_npu::Impl::clear_context(){
    spec_settle();
    spec_forget(0, true);
    // Checkpoint slots survive a clear: each holds its own copy of the recurrent state and of
    // the K/V rows it needs, so zeroing the live cache does not touch them. A request that
    // shares nothing with the cache (another conversation's side call) can clear it and the
    // next request still resumes from the snapshots saved before. The caller must only
    // restore a slot that keeps rows from position 0 (kv_from 0), or put the rows before its
    // kv_from back first (restore_slot_kv of the slot that holds them).
    this->set_context_length(0, 0);   // also drops the prefill's bfp16 K / V^T copies
    for (int i = 0; i < desc.num_hidden_layers; i++){
        this->kv_caches[i].sync_from_device();
        memset(this->kv_caches[i].data(), 0, this->kv_caches[i].size() * sizeof(bf16));
        this->kv_caches[i].sync_to_device();
    }
}

int qwen3_5vl_npu::Impl::get_current_context_length(){
    return this->current_context_length;
}

void qwen3_5vl_npu::Impl::update_max_length(uint32_t MAX_L){
    spec_settle();
    if (MAX_L <= this->MAX_L){
        header_print("FLM", "New length is shorter than the current length, no need to update!");
        return; // no need to update
	}
    this->MAX_L = MAX_L;
    const size_t kv_cache_size = desc.get_kv_cache_size(MAX_L);
    this->sequence->set_max_length(MAX_L);
    this->V_offset = this->sequence->get_V_offset();
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
        if (!is_attn_layer(i)){
            continue; // nothing to do with linear layer
        }
        // sizes come from this layer's own buffer: layer 0 is a linear layer with a differently sized state,
        // and the old V half starts at the middle of the old buffer
        this->kv_caches[i].sync_from_device();
        const size_t old_half = this->kv_caches[i].size() / 2;
        buffer<bf16> kv_cache_temp(this->kv_caches[i].size());
        memcpy(static_cast<void*>(kv_cache_temp.data()), static_cast<void*>(this->kv_caches[i].data()), this->kv_caches[i].size() * sizeof(bf16));
        this->kv_caches[i] = layer.create_bo_buffer<bf16>(kv_cache_size);
        this->kv_caches[i].memset((bf16)0);
        const size_t new_half = this->kv_caches[i].size() / 2;
        memcpy(static_cast<void*>(this->kv_caches[i].data()), static_cast<void*>(kv_cache_temp.data()), old_half * sizeof(bf16));
        memcpy(static_cast<void*>(this->kv_caches[i].data() + new_half), static_cast<void*>(kv_cache_temp.data() + old_half), old_half * sizeof(bf16));
        this->kv_caches[i].sync_to_device();
    }
    this->set_context_length(this->current_context_length, this->general_token_idx); // regenerate sequence
    this->legacy_checkpoint.reset(); // the legacy copy was taken against the old buffers
}
///@brief destructor of qwen3vl_npu
qwen3_5vl_npu::Impl::~Impl(){
    try {
        spec_settle(false);
    } catch (const std::exception& e) {
        header_print_r("WARNING", std::string("qwen3.5: the last speculation commit failed: ") + e.what());
    }
}

// ===============================================
// Externals for qwen3vl_npu
// ===============================================
qwen3_5vl_npu::qwen3_5vl_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L){

    this->load_vision_preprocess_parameters(config);
    this->_impl = new Impl(config, npu_instance, this,   MAX_L);
}

buffer<bf16> qwen3_5vl_npu::forward(int ids){
    // the decode lm_head window is a warm switch too (qwen3_5vl_launch.hpp)
    qwen3_5vl_array_lock array(this->_impl->dll.ready);
    return this->_impl->forward(ids);
}

buffer<bf16> qwen3_5vl_npu::prefill(std::vector<int>& ids, void* payload){
    // a few text tokens (the think preamble that starts a speculative reply) as one verify block: ~0.1 s where the
    // prefill costs ~1 s at any length, and the block's taps continue the drafter's window
    if (payload == nullptr && this->_impl->spec_force_fits((int)ids.size())) {
        qwen3_5vl_array_lock array(true);
        if (this->_impl->spec_force(ids)) return this->_impl->logits_valid;
    }
    // warm switches need the array to themselves from the first layer to the last (qwen3_5vl_launch.hpp)
    qwen3_5vl_array_lock array(this->_impl->dll.ready || (this->_impl->pctx && this->_impl->pctx->ll.ready) ||
                               (this->_impl->qwen3_5vl_image_encoder && this->_impl->qwen3_5vl_image_encoder->vll.ready));
    try {
        buffer<bf16> result = this->_impl->prefill(ids, payload);
        return result;
    }
    catch (const std::runtime_error& e) {
        header_print("FLM", e.what());
        throw;
    }
}

void qwen3_5vl_npu::set_context_length(int L){
    std::cout << "Setting context length is not supported for qwen3vl_npu!" << std::endl;
}

void qwen3_5vl_npu::load_weights(Q4NX& q4nx){
    this->_impl->load_weights(q4nx);
}

void qwen3_5vl_npu::update_max_length(uint32_t MAX_L){
    this->_impl->update_max_length(MAX_L);
}

void qwen3_5vl_npu::clear_context(){
    this->_impl->clear_context();
}

buffer<bf16> qwen3_5vl_npu::get_k_cache(int layer_idx, int idx){
    return this->_impl->get_k_cache(layer_idx, idx);
}

buffer<bf16> qwen3_5vl_npu::get_v_cache(int layer_idx, int idx){
    return this->_impl->get_v_cache(layer_idx, idx);
}

int qwen3_5vl_npu::get_current_context_length(){
    return this->_impl->get_current_context_length();
}

int qwen3_5vl_npu::checkpoint(){
    // the single legacy copy keeps no K/V rows: its caller continues from the same cache
    if (!this->_impl->legacy_checkpoint) {
        this->_impl->legacy_checkpoint = std::make_unique<hybrid_engine_state>(this->_impl->state_fixed_bytes(), this->_impl->state_row_bytes());
    }
    return this->_impl->read_state(*this->_impl->legacy_checkpoint, std::numeric_limits<int>::max());
}

int qwen3_5vl_npu::restore(){
    if (!this->_impl->legacy_checkpoint) {
        return -1;
    }
    return this->_impl->write_state(*this->_impl->legacy_checkpoint);
}

std::unique_ptr<hybrid_engine_state> qwen3_5vl_npu::new_state(){
    return this->_impl->new_state();
}

int qwen3_5vl_npu::read_state(hybrid_engine_state& state, int kv_from){
    return this->_impl->read_state(state, kv_from);
}

int qwen3_5vl_npu::write_state(const hybrid_engine_state& state){
    return this->_impl->write_state(state);
}

int qwen3_5vl_npu::write_state_kv(const hybrid_engine_state& state){
    return this->_impl->write_state_kv(state);
}

qwen3_5vl_npu::~qwen3_5vl_npu(){
    delete this->_impl;
}

extern "C" const flm_state_api* qwen3_5vl_state_api(void* engine){
    return hybrid_state_api<qwen3_5vl_npu>(engine);
}

// qwen3.5-dflash2 speculation: in this translation unit, the only one that may include the detail header
#include "qwen3_5vl_speculate_impl.hpp"
