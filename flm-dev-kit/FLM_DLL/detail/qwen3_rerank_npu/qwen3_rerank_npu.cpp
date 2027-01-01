// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen3_rerank_npu_detail.hpp"

qwen3_rerank_npu::Impl::Impl(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L)
    : config(config), npu(npu_instance)
{
    current_context_length = 0;
    is_checkpoint_valid = false;

    this->desc.build(config);

    // the model has a floor on the context it will run with, and the kv cache
    // layout wants a power of two
    this->MAX_L = std::max<uint32_t>(MAX_L, this->desc.min_max_length);
    float log2_MAX_L = std::log2(this->MAX_L);
    if (log2_MAX_L != std::floor(log2_MAX_L))
    {
        this->MAX_L = 1 << ((int)std::floor(log2_MAX_L) + 1);
    }
    MAX_L = this->MAX_L; // synchronize MAX_L

    this->sequence = std::make_unique<qwen3_rerank_npu_sequence>(this->desc, config, MAX_L);

    layer_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "layer.xclbin"));
    this->layer = layer_app_manager->create_app();
    this->set_layer_rtp = layer_app_manager->create_app();
    if (!this->npu->is_preemption_enabled())
    {
        this->layers_run = layer_app_manager->create_runlist();
    }
    this->lm_head = layer_app_manager->create_app();

    const bool use_k1 = qwen3_rerank_use_k1();
    header_print("FLM", std::string("qwen3_rerank_npu prefill: ") + (use_k1 ? "K1 (Q4_1 block-float gemm)" : "dequant + bf16 gemm (FLM_RERANK_NO_K1=1)"));
    this->pctx = std::make_unique<qwen3_rerank_prefill_context>(npu, &this->desc, this->config, this->MAX_L, use_k1);

    // allocate all buffers
    rms_weights.resize(desc.num_hidden_layers);
    proj_weights.resize(desc.num_hidden_layers);
    kv_caches.resize(desc.num_hidden_layers);
    rope_rms_weights.resize(desc.num_hidden_layers);

    size_t kv_cache_size = desc.get_kv_cache_size(MAX_L);

    for (size_t i = 0; i < desc.num_hidden_layers; i++)
    {
        proj_weights[i] = layer.create_bo_buffer<u8>(desc.total_proj_weights_byte_size);
        rms_weights[i] = layer.create_bo_buffer<bf16>(desc.rms_weights_byte_size / sizeof(bf16));
        kv_caches[i] = layer.create_bo_buffer<bf16>(kv_cache_size);
        rope_rms_weights[i] = layer.create_bo_buffer<bf16>(desc.rope_rms_weights_byte_size / sizeof(bf16));
        this->kv_caches[i].memset((bf16)0.0f);
        this->kv_caches[i].sync_to_device();
    }
    x = layer.create_bo_buffer<bf16>(desc.D);
    lm_head_weights = layer.create_bo_buffer<u8>(desc.get_lm_head_w_size());
    final_rms_weight = layer.create_bo_buffer<bf16>(desc.D);
    logits = layer.create_bo_buffer<bf16>(desc.vocab_size_padded);
    logits_valid = buffer<bf16>(logits.data(), desc.vocab_size);

    this->K03_offset = sequence->get_k03_offset();
    this->K47_offset = sequence->get_k47_offset();
    this->V03_offset = sequence->get_v03_offset();
    this->V47_offset = sequence->get_v47_offset();
    this->pctx->set_kv_layout(K03_offset, K47_offset, V03_offset, V47_offset);

    this->set_context_length(0);
    this->embedding = std::make_unique<Embedding>(desc.vocab_size, desc.D);

    this->sequence->gen_lm_head_seq(this->lm_head.seq());
    this->lm_head_run = this->lm_head.create_run(this->logits, this->lm_head_weights, this->x, this->final_rms_weight);
}

void qwen3_rerank_npu::Impl::load_weights(Q4NX &q4nx)
{
    this->embedding->init_weights(&q4nx, "model.embed_tokens");
    this->desc.load_head_weights(q4nx, this->lm_head_weights, this->final_rms_weight);
    for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; layer_idx++)
    {
        this->desc.load_layer_weights(layer_idx, q4nx,
            this->proj_weights[layer_idx],
            this->rms_weights[layer_idx],
            this->rope_rms_weights[layer_idx]);
    }
    this->clear_context();
}

void qwen3_rerank_npu::Impl::_set_rope_rms_weights(int idx)
{
    const uint32_t DH = desc.DH;
    buffer<bf16> cos_buf(DH / 2);
    buffer<bf16> sin_buf(DH / 2);
    for (uint32_t j = 0; j < DH / 2; j++)
    {
        cos_buf[j] = (bf16)cos(desc.inv_freq[j] * idx);
        sin_buf[j] = (bf16)sin(desc.inv_freq[j] * idx);
    }

    for (uint32_t i = 0; i < desc.num_hidden_layers; i++)
    {
        bf16 *w_rope_ptr = this->rope_rms_weights[i].data();
        for (uint32_t j = 0; j < DH / 2; j++)
        {
            w_rope_ptr[j] = cos_buf[j];
            w_rope_ptr[j + DH / 2] = sin_buf[j];
        }
        this->rope_rms_weights[i].sync_to_device();
    }
}

void qwen3_rerank_npu::Impl::set_context_length(int L)
{
    this->current_context_length = L;
    this->dirty_rows = std::max(this->dirty_rows, static_cast<size_t>(L));

    this->sequence->gen_layer_rtp_seq(this->set_layer_rtp.seq(), L + 1);
    this->sequence->gen_layer_seq(this->layer.seq(), L + 1);
    if (!this->npu->is_preemption_enabled())
    {
        this->layers_run.reset();
        this->layers_run.add(this->set_layer_rtp.create_run());

        for (uint32_t i = 0; i < desc.num_hidden_layers; i++)
        {
            this->layers_run.add(this->layer.create_run(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]));
        }
    }

    this->_set_rope_rms_weights(L);
}

buffer<bf16> qwen3_rerank_npu::Impl::forward(int ids)
{
    this->embedding->forward(ids, this->x);
    this->x.sync_to_device();

    if (!this->npu->is_preemption_enabled())
    {
        this->layers_run.execute();
        flm::npu::wait_for_completion(this->layers_run, "layers_run");
    }
    else
    {
        this->set_layer_rtp();
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++)
        {
            this->layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]);
        }
    }

    // the host read the logits of the last call: flush them before the NPU rewrites them
    this->logits.sync_to_device();
    this->lm_head_run.start();
    this->set_context_length(this->current_context_length + 1);
    flm::npu::wait_for_completion(this->lm_head_run, "lm_head_run");
    this->logits.sync_from_device();
    return this->logits_valid;
}

buffer<bf16> qwen3_rerank_npu::Impl::prefill(std::vector<int> &ids, void *payload)
{
#ifdef MVPREFILL
    header_print("warning", "Prefilling with Decoder, Slow!");
    return this->_prefill_with_mv(ids);
#else
    return this->_prefill_with_mm(ids);
#endif
}

buffer<bf16> qwen3_rerank_npu::Impl::_prefill_with_mv(std::vector<int> &ids)
{
    for (int i = 0; i < ids.size(); i++)
    {
        this->embedding->forward(ids[i], this->x);
        this->x.sync_to_device();

        this->set_layer_rtp();
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++)
        {
            this->layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]);
        }
        this->set_context_length(this->current_context_length + 1);
    }
    get_logits(this->x);
    this->logits.sync_from_device();
    return this->logits_valid;
}
buffer<bf16> qwen3_rerank_npu::Impl::_prefill_with_mm(std::vector<int> &ids)
{
    int L_effective = ids.size();
    qwen3_rerank_prefill_shape shape = this->pctx->setup(L_effective, this->current_context_length);

    // embedding straight into the residual stream
    for (int i = 0; i < L_effective; i++)
    {
        this->embedding->forward(ids[i], this->pctx->residual_row(i));
    }

    for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; layer_idx++)
    {
        this->pctx->forward(layer_idx, shape,
            this->proj_weights[layer_idx],
            this->rms_weights[layer_idx],
            this->rope_rms_weights[layer_idx],
            this->kv_caches[layer_idx]);
    }

    buffer<bf16> predict = this->pctx->residual_row(L_effective - 1);
    get_logits(predict);
    this->set_context_length(this->current_context_length + L_effective);
    return this->logits_valid;
}

bool qwen3_rerank_npu::Impl::batch_ready() const
{
    return this->pctx->k2 != nullptr;
}

std::vector<std::vector<float>> qwen3_rerank_npu::Impl::prefill_batch(const std::vector<int> &shared, const std::vector<std::vector<int>> &prompts,
                                                                      const std::vector<int> &pick)
{
    if (!this->batch_ready())
    {
        throw std::runtime_error("qwen3_rerank_npu: prefill_batch needs the K1 prefill (FLM_RERANK_NO_K1=1 is set)");
    }
    const int L_context = this->current_context_length;
    const int L_prompts = L_context + (int)shared.size();

    // shared first, then every prompt, back to back
    std::vector<qwen3_rerank_k2_segment> segs;
    std::vector<const std::vector<int> *> tokens;
    int rows = 0;
    int L_end = L_prompts;
    if (!shared.empty())
    {
        segs.push_back({rows, (int)shared.size(), L_context});
        tokens.push_back(&shared);
        rows += (int)shared.size();
    }
    for (const std::vector<int> &prompt : prompts)
    {
        if (prompt.empty())
        {
            throw std::invalid_argument("qwen3_rerank_npu: prefill_batch got an empty prompt");
        }
        segs.push_back({rows, (int)prompt.size(), L_prompts});
        tokens.push_back(&prompt);
        rows += (int)prompt.size();
        L_end = std::max(L_end, L_prompts + (int)prompt.size());
    }
    if (L_end > (int)this->MAX_L)
    {
        throw std::invalid_argument("qwen3_rerank_npu: prefill_batch needs " + std::to_string(L_end) + " positions, the context has " +
                                    std::to_string(this->MAX_L));
    }
    if (rows == 0)
    {
        return {};
    }

    PREFILL_PROF_INIT();
    qwen3_rerank_k2_block &k2 = *this->pctx->k2;
    k2.begin_pass(segs);
    for (size_t i = 0; i < segs.size(); i++)
    {
        for (int l = 0; l < segs[i].len; l++)
        {
            buffer<bf16> row = k2.residual_row(segs[i].row0 + l);
            this->embedding->forward((*tokens[i])[l], row);
        }
    }
    PREFILL_PROF_TICK("k2:begin_pass+embedding");
    for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; layer_idx++)
    {
        k2.forward(this->proj_weights[layer_idx], this->rms_weights[layer_idx], this->rope_rms_weights[layer_idx],
                   this->kv_caches[layer_idx]);
    }

    PREFILL_PROF_TICK("k2:all layers (total)");
    std::vector<std::vector<float>> picked;
    for (size_t i = shared.empty() ? 0 : 1; i < segs.size(); i++)
    {
        buffer<bf16> last = k2.residual_row(segs[i].row0 + segs[i].len - 1);
        memcpy(this->x.data(), last.data(), desc.D * sizeof(bf16));
        this->x.sync_to_device();
        // the host read the logits of the last prompt: flush them before the NPU rewrites them
        this->logits.sync_to_device();
        this->lm_head_run.start();
        flm::npu::wait_for_completion(this->lm_head_run, "lm_head_run");
        this->logits.sync_from_device();
        std::vector<float> values;
        for (int id : pick)
        {
            values.push_back(static_cast<float>(this->logits[id]));
        }
        picked.push_back(std::move(values));
    }
    PREFILL_PROF_TICK("k2:lm_head (all prompts)");

    // rows up to L_end hold keys now: clear_context() must zero them
    this->dirty_rows = std::max(this->dirty_rows, static_cast<size_t>(L_end));
    this->set_context_length(L_prompts);
    PREFILL_PROF_TICK("k2:set_context_length");
    return picked;
}

buffer<bf16> qwen3_rerank_npu::Impl::get_k_cache(int layer_idx, int idx)
{
    this->kv_caches[layer_idx].sync_from_device();
    buffer<bf16> k_cache(desc.DK);
    bf16 *k_cache_ptr = this->kv_caches[layer_idx].data();
    uint32_t offset = idx * desc.DH * 4;
    memcpy(static_cast<void *>(k_cache.data()), static_cast<void *>(k_cache_ptr + offset), desc.DK / 2 * sizeof(bf16));
    memcpy(static_cast<void *>(k_cache.data() + desc.DK / 2), static_cast<void *>(k_cache_ptr + offset + K47_offset), desc.DK / 2 * sizeof(bf16));

    return k_cache;
}

buffer<bf16> qwen3_rerank_npu::Impl::get_v_cache(int layer_idx, int idx)
{
    this->kv_caches[layer_idx].sync_from_device();
    buffer<bf16> v_cache(desc.DV);
    bf16 *v_cache_ptr = this->kv_caches[layer_idx].data();
    uint32_t offset = idx * desc.DH * 4;
    memcpy(static_cast<void *>(v_cache.data()), static_cast<void *>(v_cache_ptr + offset + V03_offset), desc.DV / 2 * sizeof(bf16));
    memcpy(static_cast<void *>(v_cache.data() + desc.DV / 2), static_cast<void *>(v_cache_ptr + offset + V47_offset), desc.DV / 2 * sizeof(bf16));
    return v_cache;
}

buffer<bf16> qwen3_rerank_npu::Impl::get_logits(buffer<bf16> &predict)
{
    memcpy(this->x.data(), predict.data(), desc.D * sizeof(bf16));
    this->x.sync_to_device();
    // the host read the logits of the last call: flush them before the NPU rewrites them
    this->logits.sync_to_device();
    this->lm_head_run.start();
    flm::npu::wait_for_completion(this->lm_head_run, "lm_head_run");
    this->logits.sync_from_device();
    return this->logits_valid;
}
void qwen3_rerank_npu::Impl::clear_context()
{
    // saved states hold their own copies of the rows; the live ones must not leak into the next conversation
    kv_rows_zero(this->kv_caches, kv_layout(), 0, this->dirty_rows);
    this->dirty_rows = 0;
    this->set_context_length(0);
}

int qwen3_rerank_npu::Impl::get_current_context_length()
{
    return this->current_context_length;
}

void qwen3_rerank_npu::Impl::_allocate_checkpoint_buffers(){}

int qwen3_rerank_npu::Impl::checkpoint()
{
    header_print_r("FLM", "Creating checkpoint at context length " + std::to_string(this->current_context_length));
    is_checkpoint_valid = true;
    checkpoint_context_length = this->current_context_length;
    return checkpoint_context_length;
}

int qwen3_rerank_npu::Impl::restore()
{
    if (!is_checkpoint_valid) {
        header_print("FLM", "No valid checkpoint found!");
        return -1;
    }
    header_print_r("FLM", "Restoring checkpoint at context length " + std::to_string(checkpoint_context_length));
    // rows past the checkpoint hold what earlier prompts wrote there: put back the zeros of a fresh engine
    kv_rows_zero(this->kv_caches, kv_layout(), static_cast<size_t>(checkpoint_context_length), this->dirty_rows);
    this->dirty_rows = static_cast<size_t>(checkpoint_context_length);
    this->set_context_length(checkpoint_context_length);
    return checkpoint_context_length;
}

kv_row_layout qwen3_rerank_npu::Impl::kv_layout() const
{
    kv_row_layout l;
    l.DK = desc.DK; l.DV = desc.DV; l.striped = true;
    l.k47 = K47_offset; l.v03 = V03_offset; l.v47 = V47_offset;
    return l;
}

std::unique_ptr<hybrid_engine_state> qwen3_rerank_npu::Impl::new_state()
{
    return kv_rows_new_state(desc.num_hidden_layers, kv_layout());
}

int qwen3_rerank_npu::Impl::read_state(hybrid_engine_state& state, int kv_from)
{
    header_print_r("FLM", "Reading state at context length " + std::to_string(this->current_context_length) + ", K/V rows from " + std::to_string(kv_from));
    return kv_rows_read(state, this->kv_caches, kv_layout(), this->current_context_length, kv_from);
}

int qwen3_rerank_npu::Impl::write_state_kv(const hybrid_engine_state& state)
{
    return kv_rows_write(state, this->kv_caches, kv_layout(), this->MAX_L);
}

int qwen3_rerank_npu::Impl::write_state(const hybrid_engine_state& state)
{
    const int length = kv_rows_write(state, this->kv_caches, kv_layout(), this->MAX_L);
    if (length < 0)
    {
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(length));
    // rows past the length hold what the requests since the state was read left there: put back the zeros of a fresh engine
    kv_rows_zero(this->kv_caches, kv_layout(), static_cast<size_t>(length), this->dirty_rows);
    this->dirty_rows = static_cast<size_t>(length);
    this->set_context_length(length);
    return length;
}

void qwen3_rerank_npu::Impl::update_max_length(uint32_t MAX_L)
{
    if (MAX_L <= this->MAX_L)
    {
        header_print("FLM", "New length is shorter than the current length, no need to update!");
        return; // no need to update
    }
    this->MAX_L = MAX_L;
    size_t kv_cache_size = desc.get_kv_cache_size(MAX_L);
    buffer<bf16> kv_cache_temp(this->kv_caches[0].size());
    size_t original_k03_offset = this->K03_offset;
    size_t original_k47_offset = this->K47_offset;
    size_t original_v03_offset = this->V03_offset;
    size_t original_v47_offset = this->V47_offset;
    this->sequence->set_max_length(MAX_L);
    this->K03_offset = this->sequence->get_k03_offset();
    this->K47_offset = this->sequence->get_k47_offset();
    this->V03_offset = this->sequence->get_v03_offset();
    this->V47_offset = this->sequence->get_v47_offset();
    // both the cache layout and MAX_L are baked into the cached mha sequence
    this->pctx->set_max_length(MAX_L);
    this->pctx->set_kv_layout(K03_offset, K47_offset, V03_offset, V47_offset);
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++)
    {
        this->kv_caches[i].sync_from_device();
        memcpy(static_cast<void *>(kv_cache_temp.data()), static_cast<void *>(this->kv_caches[i].data()), this->kv_caches[i].size() * sizeof(bf16));
        this->kv_caches[i] = layer.create_bo_buffer<bf16>(kv_cache_size);
        this->kv_caches[i].memset((bf16)0.0f);
        memcpy(static_cast<void *>(this->kv_caches[i].data() + this->K03_offset), static_cast<void *>(kv_cache_temp.data() + original_k03_offset), (kv_cache_temp.size() / 4) * sizeof(bf16));
        memcpy(static_cast<void *>(this->kv_caches[i].data() + this->V03_offset), static_cast<void *>(kv_cache_temp.data() + original_v03_offset), (kv_cache_temp.size() / 4) * sizeof(bf16));
        memcpy(static_cast<void *>(this->kv_caches[i].data() + this->K47_offset), static_cast<void *>(kv_cache_temp.data() + original_k47_offset), (kv_cache_temp.size() / 4) * sizeof(bf16));
        memcpy(static_cast<void *>(this->kv_caches[i].data() + this->V47_offset), static_cast<void *>(kv_cache_temp.data() + original_v47_offset), (kv_cache_temp.size() / 4) * sizeof(bf16));
        // prefill flushes only the kv rows it writes, so the copy has to reach the device here
        this->kv_caches[i].sync_to_device();
    }
    this->set_context_length(this->current_context_length); // regenerate sequence
}
///@brief destructor of qwen3_rerank_npu
qwen3_rerank_npu::Impl::~Impl() = default;
/*
qwen3_rerank_npu::Impl::~Impl(){
    for (int i = 0; i < desc.num_hidden_layers; i++){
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
// Externals for qwen3_rerank_npu
// ===============================================
qwen3_rerank_npu::qwen3_rerank_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L)
{
    this->_impl = new Impl(config, npu_instance, MAX_L);
}

buffer<bf16> qwen3_rerank_npu::forward(int ids)
{
    return this->_impl->forward(ids);
}

buffer<bf16> qwen3_rerank_npu::prefill(std::vector<int> &ids, void *payload)
{
    try {
        buffer<bf16> result = this->_impl->prefill(ids, payload);
        return result;
    }
    catch (const std::runtime_error& e) {
        header_print("FLM", e.what());
        throw;
    }
}

void qwen3_rerank_npu::set_context_length(int L)
{
    this->_impl->set_context_length(L);
}

void qwen3_rerank_npu::load_weights(Q4NX &q4nx)
{
    this->_impl->load_weights(q4nx);
}

void qwen3_rerank_npu::update_max_length(uint32_t MAX_L)
{
    this->_impl->update_max_length(MAX_L);
}

void qwen3_rerank_npu::clear_context()
{
    this->_impl->clear_context();
}

buffer<bf16> qwen3_rerank_npu::get_k_cache(int layer_idx, int idx)
{
    return this->_impl->get_k_cache(layer_idx, idx);
}

buffer<bf16> qwen3_rerank_npu::get_v_cache(int layer_idx, int idx)
{
    return this->_impl->get_v_cache(layer_idx, idx);
}

int qwen3_rerank_npu::get_current_context_length()
{
    return this->_impl->get_current_context_length();
}

bool qwen3_rerank_npu::batch_ready() const
{
    return this->_impl->batch_ready();
}

std::vector<std::vector<float>> qwen3_rerank_npu::prefill_batch(const std::vector<int> &shared, const std::vector<std::vector<int>> &prompts,
                                                                const std::vector<int> &pick)
{
    return this->_impl->prefill_batch(shared, prompts, pick);
}

int qwen3_rerank_npu::checkpoint()
{
    return this->_impl->checkpoint();
}

int qwen3_rerank_npu::restore()
{
    return this->_impl->restore();
}

std::unique_ptr<hybrid_engine_state> qwen3_rerank_npu::new_state()
{
    return this->_impl->new_state();
}

int qwen3_rerank_npu::read_state(hybrid_engine_state& state, int kv_from)
{
    return this->_impl->read_state(state, kv_from);
}

int qwen3_rerank_npu::write_state(const hybrid_engine_state& state)
{
    return this->_impl->write_state(state);
}

int qwen3_rerank_npu::write_state_kv(const hybrid_engine_state& state)
{
    return this->_impl->write_state_kv(state);
}

extern "C" const flm_state_api* qwen3_rerank_npu_state_api(void* engine)
{
    return hybrid_state_api<qwen3_rerank_npu>(engine);
}

qwen3_rerank_npu::~qwen3_rerank_npu()
{
    delete this->_impl;
}
