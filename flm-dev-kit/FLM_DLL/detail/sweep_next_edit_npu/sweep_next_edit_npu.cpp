// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "sweep_next_edit_npu_detail.hpp"

#include <stdexcept>

sweep_next_edit_npu::Impl::Impl(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L)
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

    this->sequence = std::make_unique<sweep_next_edit_npu_sequence>(this->desc, config, MAX_L);

    layer_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "layer.xclbin"));
    this->layer = layer_app_manager->create_app();
    this->set_layer_rtp = layer_app_manager->create_app();
    if (!this->npu->is_preemption_enabled())
    {
        this->layers_run = layer_app_manager->create_runlist();
    }
    this->lm_head = layer_app_manager->create_app();

    this->pctx = std::make_unique<sweep_next_edit_prefill_context>(npu, &this->desc, this->config, this->MAX_L);
    this->check = std::make_unique<sweep_next_edit_check>();
    if (this->check->init(npu, layer_app_manager, &this->desc,
                          utils::path_join(config.exec_path, "xclbins", config.model_name, "sne_check.switches"))) {
        header_print("sne decode", "speculative decoding: the check pass shares the decode hardware context");
    }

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

void sweep_next_edit_npu::Impl::load_weights(Q4NX &q4nx)
{
    this->embedding->init_weights(&q4nx, "model.embed_tokens");
    this->desc.load_head_weights(q4nx, this->lm_head_weights, this->final_rms_weight);
    for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; layer_idx++)
    {
        this->desc.load_layer_weights(layer_idx, q4nx,
            this->proj_weights[layer_idx],
            this->rms_weights[layer_idx],
            this->rope_rms_weights[layer_idx]);
        this->pctx->load_layer(layer_idx, q4nx, this->rope_rms_weights[layer_idx]);
    }
    this->pctx->warm_up();
    if (this->check->ll.ready) {
        this->check->load(q4nx);
    }
    this->clear_context();
}

void sweep_next_edit_npu::Impl::_set_rope_rms_weights(int idx)
{
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++)
    {
        this->desc.fill_rope_token(this->rope_rms_weights[i].data(), i, idx);
        this->rope_rms_weights[i].sync_to_device_bytes(desc.rope_token_len * sizeof(bf16));
    }
}

void sweep_next_edit_npu::Impl::set_context_length(int L)
{
    this->current_context_length = L;
    this->dirty_rows = std::max(this->dirty_rows, static_cast<size_t>(L));
    // right after a check pass the next step is often another pass, which needs neither: build them when used
    const bool lazy = this->after_check;
    this->after_check = false;
    if (lazy)
    {
        this->decode_stale = true;
    }
    else
    {
        this->_build_decode(L);
    }
}

void sweep_next_edit_npu::Impl::_build_decode(int L)
{
    this->decode_stale = false;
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

void sweep_next_edit_npu::Impl::_ensure_decode()
{
    if (this->decode_stale)
    {
        this->_build_decode(this->current_context_length);
    }
}

buffer<bf16> sweep_next_edit_npu::Impl::forward(int ids)
{
    this->_ensure_decode();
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

    this->lm_head_run.start();
    this->set_context_length(this->current_context_length + 1);
    flm::npu::wait_for_completion(this->lm_head_run, "lm_head_run");
    this->logits.sync_from_device();
    return this->logits_valid;
}

buffer<bf16> sweep_next_edit_npu::Impl::prefill(std::vector<int> &ids, void *payload)
{
    if (ids.size() < (size_t)MM_PREFILL_MIN_TOKENS)
    {
        return this->_prefill_with_mv(ids);
    }
    return this->_prefill_with_mm(ids);
}

buffer<bf16> sweep_next_edit_npu::Impl::_prefill_with_mv(std::vector<int> &ids)
{
    this->_ensure_decode();
    for (size_t t = 0; t < ids.size(); t++)
    {
        this->embedding->forward(ids[t], this->x);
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
        this->set_context_length(this->current_context_length + 1);
    }
    // x still holds the last token's hidden state on the device, as in forward()
    this->lm_head_run.start();
    flm::npu::wait_for_completion(this->lm_head_run, "lm_head_run");
    this->logits.sync_from_device();
    return this->logits_valid;
}
bool sweep_next_edit_npu::Impl::supports_speculation() const
{
    return this->check && this->check->ready;
}

bool sweep_next_edit_npu::Impl::speculation_fits() const
{
    // the pass writes rows L0..L0+8 and reads keys up to ceil16(L0 + 9); it never grows the cache
    const uint32_t keys = (uint32_t)(this->current_context_length + sweep_next_edit_check::ROWS + 15) / 16 * 16;
    return this->supports_speculation() && keys <= this->MAX_L;
}

float sweep_next_edit_npu::Impl::speculation_break_even() const
{
    return this->desc.check_cost_at(this->current_context_length);
}

const bf16* sweep_next_edit_npu::Impl::check_rows(const std::vector<int> &ids, size_t &row_stride)
{
    if (ids.empty() || ids.size() > (size_t)sweep_next_edit_check::ROWS || !this->speculation_fits())
    {
        throw std::runtime_error("check_rows: no check pass here (check speculation_fits() first)");
    }
    this->check->run(ids, this->current_context_length, this->MAX_L, this->kv_caches, *this->embedding);
    this->after_check = true;
    // rows past the length stay in the cache until a decode writes over them: clear_context() must zero them too
    this->dirty_rows = std::max(this->dirty_rows, static_cast<size_t>(this->current_context_length + sweep_next_edit_check::ROWS));
    row_stride = this->check->row_stride();
    return this->check->rows();
}

buffer<bf16> sweep_next_edit_npu::Impl::_prefill_with_mm(std::vector<int> &ids)
{
    const int L_effective = ids.size();
    const int chunk = (int)this->pctx->get_chunk_size();
    const int L_min = sweep_next_edit_prefill_context::L_MIN;
    const int L_begin_chunked = this->current_context_length / chunk * chunk;
    const int L_offset = this->current_context_length - L_begin_chunked;
    const uint32_t L_end_needed = (uint32_t)(L_begin_chunked + (L_effective + L_offset + L_min - 1) / L_min * L_min);
    if (L_end_needed > this->MAX_L)
    {
        uint32_t grown = this->MAX_L;
        while (grown < L_end_needed)
        {
            grown *= 2;
        }
        this->update_max_length(grown);
    }
    sweep_next_edit_prefill_shape shape = this->pctx->setup(L_effective, this->current_context_length);

    for (int i = 0; i < L_effective; i++)
    {
        buffer<bf16> row = this->pctx->embed_row(i);
        this->embedding->forward(ids[i], row);
    }
    this->pctx->begin(shape);
    // warm switches need the array to themselves from the first layer to the last (sweep_next_edit_launch.hpp)
    sne_array_lock array(this->pctx->needs_array_lock(shape));

    for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; layer_idx++)
    {
        this->pctx->forward(layer_idx, shape, this->rms_weights[layer_idx], this->kv_caches[layer_idx]);
    }

    buffer<bf16> predict = this->pctx->last_hidden(shape);
    get_logits(predict);
    this->set_context_length(this->current_context_length + L_effective);
    return this->logits_valid;
}

buffer<bf16> sweep_next_edit_npu::Impl::get_k_cache(int layer_idx, int idx)
{
    this->kv_caches[layer_idx].sync_from_device();
    buffer<bf16> k_cache(desc.DK);
    bf16 *k_cache_ptr = this->kv_caches[layer_idx].data();
    uint32_t offset = idx * desc.DK / 2;
    memcpy(static_cast<void *>(k_cache.data()), static_cast<void *>(k_cache_ptr + offset), desc.DK / 2 * sizeof(bf16));
    memcpy(static_cast<void *>(k_cache.data() + desc.DK / 2), static_cast<void *>(k_cache_ptr + offset + K47_offset), desc.DK / 2 * sizeof(bf16));

    return k_cache;
}

buffer<bf16> sweep_next_edit_npu::Impl::get_v_cache(int layer_idx, int idx)
{
    this->kv_caches[layer_idx].sync_from_device();
    buffer<bf16> v_cache(desc.DV);
    bf16 *v_cache_ptr = this->kv_caches[layer_idx].data();
    uint32_t offset = idx * desc.DK / 2;
    memcpy(static_cast<void *>(v_cache.data()), static_cast<void *>(v_cache_ptr + offset + V03_offset), desc.DV / 2 * sizeof(bf16));
    memcpy(static_cast<void *>(v_cache.data() + desc.DV / 2), static_cast<void *>(v_cache_ptr + offset + V47_offset), desc.DV / 2 * sizeof(bf16));
    return v_cache;
}

buffer<bf16> sweep_next_edit_npu::Impl::get_logits(buffer<bf16> &predict)
{
    memcpy(this->x.data(), predict.data(), desc.D * sizeof(bf16));
    this->x.sync_to_device();
    this->lm_head_run.start();
    flm::npu::wait_for_completion(this->lm_head_run, "lm_head_run");
    this->logits.sync_from_device();
    return this->logits_valid;
}
void sweep_next_edit_npu::Impl::clear_context()
{
    // saved states hold their own copies of the rows; the live ones must not leak into the next conversation
    kv_rows_zero(this->kv_caches, kv_layout(), 0, this->dirty_rows);
    this->dirty_rows = 0;
    this->set_context_length(0);
}

int sweep_next_edit_npu::Impl::get_current_context_length()
{
    return this->current_context_length;
}

void sweep_next_edit_npu::Impl::_allocate_checkpoint_buffers(){}

int sweep_next_edit_npu::Impl::checkpoint()
{
    header_print_r("FLM", "Creating checkpoint at context length " + std::to_string(this->current_context_length));
    is_checkpoint_valid = true;
    checkpoint_context_length = this->current_context_length;
    return checkpoint_context_length;
}

int sweep_next_edit_npu::Impl::restore()
{
    if (!is_checkpoint_valid) {
        header_print("FLM", "No valid checkpoint found!");
        return -1;
    }
    header_print_r("FLM", "Restoring checkpoint at context length " + std::to_string(checkpoint_context_length));
    this->set_context_length(checkpoint_context_length);
    return checkpoint_context_length;
}

kv_row_layout sweep_next_edit_npu::Impl::kv_layout() const
{
    kv_row_layout l;
    l.DK = desc.DK; l.DV = desc.DV; l.striped = true;
    l.k47 = K47_offset; l.v03 = V03_offset; l.v47 = V47_offset;
    return l;
}

std::unique_ptr<hybrid_engine_state> sweep_next_edit_npu::Impl::new_state()
{
    return kv_rows_new_state(desc.num_hidden_layers, kv_layout());
}

int sweep_next_edit_npu::Impl::read_state(hybrid_engine_state& state, int kv_from)
{
    header_print_r("FLM", "Reading state at context length " + std::to_string(this->current_context_length) + ", K/V rows from " + std::to_string(kv_from));
    return kv_rows_read(state, this->kv_caches, kv_layout(), this->current_context_length, kv_from);
}

int sweep_next_edit_npu::Impl::write_state_kv(const hybrid_engine_state& state)
{
    return kv_rows_write(state, this->kv_caches, kv_layout(), this->MAX_L);
}

int sweep_next_edit_npu::Impl::write_state(const hybrid_engine_state& state)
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

void sweep_next_edit_npu::Impl::update_max_length(uint32_t MAX_L)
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
        memcpy(static_cast<void *>(this->kv_caches[i].data() + this->K03_offset), static_cast<void *>(kv_cache_temp.data() + original_k03_offset), (kv_cache_temp.size() / 4) * sizeof(bf16));
        memcpy(static_cast<void *>(this->kv_caches[i].data() + this->V03_offset), static_cast<void *>(kv_cache_temp.data() + original_v03_offset), (kv_cache_temp.size() / 4) * sizeof(bf16));
        memcpy(static_cast<void *>(this->kv_caches[i].data() + this->K47_offset), static_cast<void *>(kv_cache_temp.data() + original_k47_offset), (kv_cache_temp.size() / 4) * sizeof(bf16));
        memcpy(static_cast<void *>(this->kv_caches[i].data() + this->V47_offset), static_cast<void *>(kv_cache_temp.data() + original_v47_offset), (kv_cache_temp.size() / 4) * sizeof(bf16));
        this->kv_caches[i].sync_to_device();
    }
    this->set_context_length(this->current_context_length); // regenerate sequence
}
///@brief destructor of sweep_next_edit_npu
sweep_next_edit_npu::Impl::~Impl() = default;
/*
sweep_next_edit_npu::Impl::~Impl(){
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
// Externals for sweep_next_edit_npu
// ===============================================
sweep_next_edit_npu::sweep_next_edit_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L)
{
    this->_impl = new Impl(config, npu_instance, MAX_L);
}

buffer<bf16> sweep_next_edit_npu::forward(int ids)
{
    return this->_impl->forward(ids);
}

buffer<bf16> sweep_next_edit_npu::prefill(std::vector<int> &ids, void *payload)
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

void sweep_next_edit_npu::set_context_length(int L)
{
    this->_impl->set_context_length(L);
}

void sweep_next_edit_npu::load_weights(Q4NX &q4nx)
{
    this->_impl->load_weights(q4nx);
}

void sweep_next_edit_npu::update_max_length(uint32_t MAX_L)
{
    this->_impl->update_max_length(MAX_L);
}

void sweep_next_edit_npu::clear_context()
{
    this->_impl->clear_context();
}

buffer<bf16> sweep_next_edit_npu::get_k_cache(int layer_idx, int idx)
{
    return this->_impl->get_k_cache(layer_idx, idx);
}

buffer<bf16> sweep_next_edit_npu::get_v_cache(int layer_idx, int idx)
{
    return this->_impl->get_v_cache(layer_idx, idx);
}

int sweep_next_edit_npu::get_current_context_length()
{
    return this->_impl->get_current_context_length();
}

bool sweep_next_edit_npu::supports_speculation()
{
    return this->_impl->supports_speculation();
}

bool sweep_next_edit_npu::speculation_fits()
{
    return this->_impl->speculation_fits();
}

int sweep_next_edit_npu::speculation_rows()
{
    return sweep_next_edit_check::ROWS;
}

float sweep_next_edit_npu::speculation_break_even()
{
    return this->_impl->speculation_break_even();
}

const bf16* sweep_next_edit_npu::check_rows(const std::vector<int> &ids, size_t &row_stride)
{
    return this->_impl->check_rows(ids, row_stride);
}

int sweep_next_edit_npu::checkpoint()
{
    return this->_impl->checkpoint();
}

int sweep_next_edit_npu::restore()
{
    return this->_impl->restore();
}

std::unique_ptr<hybrid_engine_state> sweep_next_edit_npu::new_state()
{
    return this->_impl->new_state();
}

int sweep_next_edit_npu::read_state(hybrid_engine_state& state, int kv_from)
{
    return this->_impl->read_state(state, kv_from);
}

int sweep_next_edit_npu::write_state(const hybrid_engine_state& state)
{
    return this->_impl->write_state(state);
}

int sweep_next_edit_npu::write_state_kv(const hybrid_engine_state& state)
{
    return this->_impl->write_state_kv(state);
}

extern "C" const flm_state_api* sweep_next_edit_npu_state_api(void* engine)
{
    return hybrid_state_api<sweep_next_edit_npu>(engine);
}

sweep_next_edit_npu::~sweep_next_edit_npu()
{
    delete this->_impl;
}
