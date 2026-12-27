// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "exaone_npu_detail.hpp"
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

exaone_npu::Impl::Impl(LM_Config config, npu_xclbin_manager* npu_instance, int max_length)
    : config(config), npu(npu_instance)
{
    desc.build(config);
    // the model has a floor on the context it will run with, and the kv cache layout wants a power of two
    MAX_L = std::bit_ceil(std::max<uint32_t>(max_length, desc.min_max_length));
    sequence = std::make_unique<exaone_npu_sequence>(desc, MAX_L);

    layer_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "layer.xclbin"));
    layer = layer_app_manager->create_app();
    set_layer_rtp = layer_app_manager->create_app();
    if (!npu->is_preemption_enabled())
        layers_run = layer_app_manager->create_runlist();
    lm_head = layer_app_manager->create_app();

    rms_weights.resize(desc.num_hidden_layers);
    proj_weights.resize(desc.num_hidden_layers);
    kv_caches.resize(desc.num_hidden_layers);
    rope_weights.resize(desc.num_hidden_layers);
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        proj_weights[i] = layer.create_bo_buffer<u8>(desc.total_proj_weights_byte_size);
        rms_weights[i] = layer.create_bo_buffer<bf16>(desc.rms_weights_byte_size / sizeof(bf16));
        kv_caches[i] = layer.create_bo_buffer<bf16>(desc.get_kv_cache_size(MAX_L));
        rope_weights[i] = layer.create_bo_buffer<bf16>(desc.DH);
        kv_caches[i].sync_to_device();
    }
    x = layer.create_bo_buffer<bf16>(desc.D);
    lm_head_weights = layer.create_bo_buffer<u8>(desc.get_lm_head_w_size());
    final_rms_weight = layer.create_bo_buffer<bf16>(desc.D);
    logits = layer.create_bo_buffer<bf16>(desc.vocab_size_padded);
    logits_valid = buffer<bf16>(logits.data(), desc.vocab_size);

    if (!std::getenv("EXAONE_CPU_PREFILL")) {
        const std::string dir = utils::path_join(config.exec_path, "xclbins", config.model_name);
        npu_proj = std::make_unique<exaone_prefill::npu_projections>(npu, utils::path_join(dir, "dequant_mm.xclbin"),
                                                                     utils::path_join(dir, "attn.xclbin"),
                                                                     utils::path_join(dir, "exaone.switches"), desc,
                                                                     proj_weights);
    }

    set_context_length(0);

    sequence->gen_lm_head_seq(lm_head.seq());
    lm_head_run = lm_head.create_run(logits, lm_head_weights, x, final_rms_weight);
}

void exaone_npu::Impl::load_weights(Q4NX& q4nx)
{
    desc.load_head_weights(q4nx, lm_head_weights, final_rms_weight);
    for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; layer_idx++)
        desc.load_layer_weights(layer_idx, q4nx, proj_weights[layer_idx], rms_weights[layer_idx]);
    cpu_decoder = std::make_unique<exaone_cpu::decoder>(utils::path_join(config.model_path, "model.q4nx"));
    cpu_decoder->set_projections(npu_proj.get());
    cpu_kv_length = 0;
    clear_context();
}

void exaone_npu::Impl::_set_rope_weights(int pos)
{
    if (!cpu_decoder)
        return;
    for (auto& rope : rope_weights) {
        cpu_decoder->rope_row(pos, reinterpret_cast<uint16_t*>(rope.data()));
        rope.sync_to_device();
    }
}

void exaone_npu::Impl::set_context_length(int L)
{
    current_context_length = L;
    dirty_rows = std::max(dirty_rows, static_cast<size_t>(L));

    // the next token's row; at a full context it reuses the last one instead of running past the KV buffers
    const uint32_t rows = std::min<uint32_t>(L + 1, MAX_L);
    sequence->gen_layer_rtp_seq(set_layer_rtp.seq(), rows);
    sequence->gen_layer_seq(layer.seq(), rows);
    if (!npu->is_preemption_enabled()) {
        layers_run.reset();
        layers_run.add(set_layer_rtp.create_run());
        // EXAONE_NPU_LAYERS=n runs only the first n decoder layers (bring-up / bisecting a hang); the output is then
        // meaningless, only "does it complete" is
        uint32_t layers_to_run = desc.num_hidden_layers;
        if (const char* dbg = std::getenv("EXAONE_NPU_LAYERS"))
            layers_to_run = std::min<uint32_t>(desc.num_hidden_layers, (uint32_t)std::atoi(dbg));
        for (uint32_t i = 0; i < layers_to_run; i++)
            layers_run.add(layer.create_run(x, proj_weights[i], rms_weights[i], rope_weights[i], kv_caches[i]));
    }
    _set_rope_weights(L);
}

buffer<bf16> exaone_npu::Impl::forward(int ids)
{
    // EXAONE_CPU_DECODE=1: decode on the host decoder instead of the NPU (accuracy A/B of the NPU decode kernel; the NPU KV
    // cache is not updated in this mode)
    static const bool cpu_decode = std::getenv("EXAONE_CPU_DECODE") != nullptr;
    if (cpu_decode) {
        std::vector<float> e(desc.D), cpu_logits;
        cpu_decoder->embed(ids, e.data());
        cpu_decoder->forward(e.data(), 1, cpu_logits);
        cpu_kv_length = cpu_decoder->context_length();
        current_context_length += 1;
        if (prefill_logits.size() != desc.vocab_size)
            prefill_logits = buffer<bf16>(desc.vocab_size);
        for (uint32_t i = 0; i < desc.vocab_size; i++)
            prefill_logits.data()[i] = (bf16)cpu_logits[i];
        return prefill_logits;
    }
    std::lock_guard<std::mutex> lock(npu_mu);
    // the token's row of the bf16 embedding table, mapped from model.q4nx
    std::memcpy(static_cast<void*>(x.data()), cpu_decoder->embed_row(ids), desc.D * sizeof(bf16));
    x.sync_to_device();

    if (!npu->is_preemption_enabled()) {
        layers_run.execute();
        layers_run.wait();
    }
    else {
        set_layer_rtp();
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++)
            layer(x, proj_weights[i], rms_weights[i], rope_weights[i], kv_caches[i]);
    }

    lm_head_run.start();
    set_context_length(current_context_length + 1);
    lm_head_run.wait();
    logits.sync_from_device();
    return logits_valid;
}

void exaone_npu::Impl::_sync_cpu_kv_from_npu(int rows)
{
    if (rows == 0) {
        cpu_decoder->reset();
        cpu_kv_length = 0;
        return;
    }
    if (cpu_kv_length == rows)
        return; // the host cache already holds these rows (the last thing that ran was a prefill of this context)

    const kv_row_layout layout = kv_layout();
    std::vector<bf16> k((size_t)rows * desc.DK), v((size_t)rows * desc.DV);
    cpu_decoder->reset();
    _kv_rows_sync(0, static_cast<size_t>(rows), false);
    for (uint32_t li = 0; li < desc.num_hidden_layers; li++) {
        kv_rows_copy(kv_caches[li].data(), layout, 0, rows, k.data(), v.data(), true);
        cpu_decoder->import_kv((int)li, rows, reinterpret_cast<const uint16_t*>(k.data()), reinterpret_cast<const uint16_t*>(v.data()));
    }
    cpu_decoder->set_context_length(rows);
    cpu_kv_length = rows;
}

buffer<bf16> exaone_npu::Impl::prefill(std::vector<int>& ids)
{
    if (!cpu_decoder)
        throw std::runtime_error("exaone_npu: prefill before load_weights");
    const int n = (int)ids.size();
    const int D = (int)desc.D;
    const int start = current_context_length;
    if ((size_t)start + n > (size_t)MAX_L)
        throw std::runtime_error("exaone_npu: context would exceed the maximum length");

    std::lock_guard<std::mutex> lock(npu_mu);
    std::vector<float> cpu_logits;
    {
        _sync_cpu_kv_from_npu(start);
        // in pieces the NPU buffers hold; only the last piece's logits are the prompt's
        const int piece = npu_proj ? (int)exaone_prefill::npu_projections::MAX_ROWS : n;
        std::vector<float> emb((size_t)std::min(n, piece) * D);
        for (int done = 0; done < n; done += piece) {
            const int m = std::min(piece, n - done);
            for (int i = 0; i < m; i++)
                cpu_decoder->embed(ids[done + i], emb.data() + (size_t)i * D);
            cpu_decoder->forward(emb.data(), m, cpu_logits);
            if (npu_proj)
                npu_proj->report();
        }
    }
    const int total = start + n;
    cpu_kv_length = total;

    // hand the new K/V rows to the NPU's cache
    const kv_row_layout layout = kv_layout();
#pragma omp parallel for num_threads(exaone_cpu::exaone_threads())
    for (int li = 0; li < (int)desc.num_hidden_layers; li++) {
        const uint16_t *k, *v;
        cpu_decoder->kv_data(li, start, k, v);
        // to_state = false only reads k and v; whole cache lines are written: no invalidate needed
        kv_rows_copy(kv_caches[li].data(), layout, start, n, reinterpret_cast<bf16*>(const_cast<uint16_t*>(k)),
                     reinterpret_cast<bf16*>(const_cast<uint16_t*>(v)), false);
    }
    _kv_rows_sync(static_cast<size_t>(start), static_cast<size_t>(total), true);
    set_context_length(total);

    // logits of the last prompt token. They must not go through the NPU's logits buffer (see prefill_logits).
    if (prefill_logits.size() != desc.vocab_size)
        prefill_logits = buffer<bf16>(desc.vocab_size);
    for (uint32_t i = 0; i < desc.vocab_size; i++)
        prefill_logits.data()[i] = (bf16)cpu_logits[i];
    return prefill_logits;
}

buffer<bf16> exaone_npu::Impl::get_k_cache(int layer_idx, int idx)
{
    kv_caches[layer_idx].sync_from_device();
    buffer<bf16> k_cache(desc.DK);
    const bf16* row = kv_caches[layer_idx].data() + (size_t)idx * desc.DH * 4;
    std::memcpy(k_cache.data(), row + sequence->get_k03_offset(), desc.DK / 2 * sizeof(bf16));
    std::memcpy(k_cache.data() + desc.DK / 2, row + sequence->get_k47_offset(), desc.DK / 2 * sizeof(bf16));
    return k_cache;
}

buffer<bf16> exaone_npu::Impl::get_v_cache(int layer_idx, int idx)
{
    kv_caches[layer_idx].sync_from_device();
    buffer<bf16> v_cache(desc.DV);
    const bf16* row = kv_caches[layer_idx].data() + (size_t)idx * desc.DH * 4;
    std::memcpy(v_cache.data(), row + sequence->get_v03_offset(), desc.DV / 2 * sizeof(bf16));
    std::memcpy(v_cache.data() + desc.DV / 2, row + sequence->get_v47_offset(), desc.DV / 2 * sizeof(bf16));
    return v_cache;
}

void exaone_npu::Impl::clear_context()
{
    // saved states hold their own copies of the rows; the live ones must not leak into the next conversation
    _kv_rows_zero(0, dirty_rows);
    dirty_rows = 0;
    set_context_length(0);
}

void exaone_npu::Impl::release_host_memory()
{
    clear_context();
    cpu_kv_length = 0;
    if (!cpu_decoder)
        return;
    // Short requests leave little behind, and giving it back costs the next prefill its page faults again: only after a long
    // context are the decoder's K/V and the freed heap handed back to the system.
    constexpr int RELEASE_MIN_ROWS = 512;
    if (cpu_decoder->peak_context_length() < RELEASE_MIN_ROWS) {
        cpu_decoder->reset();
        return;
    }
    cpu_decoder->release();
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

void exaone_npu::Impl::_kv_rows_sync(size_t from, size_t to, bool to_device)
{
    if (to <= from)
        return;
#if defined(FLM_USE_HRX)
    // the HRX shim syncs whole buffers (and defers the flush to the next dispatch)
    for (auto& kv : kv_caches)
        to_device ? kv.sync_to_device() : kv.sync_from_device();
#else
    const kv_row_layout l = kv_layout();
    const size_t bytes = (to - from) * l.stride() * sizeof(bf16);
    for (auto& kv : kv_caches)
        for (size_t plane : {size_t(0), l.k47, l.v03, l.v47}) // rows are contiguous within each of the four planes
            kv.bo().sync(to_device ? XCL_BO_SYNC_BO_TO_DEVICE : XCL_BO_SYNC_BO_FROM_DEVICE, bytes, (plane + from * l.stride()) * sizeof(bf16));
#endif
}

void exaone_npu::Impl::_kv_rows_zero(size_t from, size_t to)
{
    if (to <= from)
        return;
    const kv_row_layout l = kv_layout();
    for (auto& kv : kv_caches) // whole cache lines are overwritten: no invalidate needed before
        for (size_t plane : {size_t(0), l.k47, l.v03, l.v47})
            std::memset(kv.data() + plane + from * l.stride(), 0, (to - from) * l.stride() * sizeof(bf16));
    _kv_rows_sync(from, to, true);
}

int exaone_npu::Impl::checkpoint()
{
    header_print_r("FLM", "Creating checkpoint at context length " + std::to_string(current_context_length));
    is_checkpoint_valid = true;
    checkpoint_context_length = current_context_length;
    return checkpoint_context_length;
}

int exaone_npu::Impl::restore()
{
    if (!is_checkpoint_valid) {
        header_print("FLM", "No valid checkpoint found!");
        return -1;
    }
    header_print_r("FLM", "Restoring checkpoint at context length " + std::to_string(checkpoint_context_length));
    set_context_length(checkpoint_context_length);
    return checkpoint_context_length;
}

kv_row_layout exaone_npu::Impl::kv_layout() const
{
    kv_row_layout l;
    l.DK = desc.DK;
    l.DV = desc.DV;
    l.striped = true;
    l.k47 = sequence->get_k47_offset();
    l.v03 = sequence->get_v03_offset();
    l.v47 = sequence->get_v47_offset();
    return l;
}

std::unique_ptr<hybrid_engine_state> exaone_npu::Impl::new_state()
{
    return kv_rows_new_state(desc.num_hidden_layers, kv_layout());
}

int exaone_npu::Impl::read_state(hybrid_engine_state& state, int kv_from)
{
    header_print_r("FLM", "Reading state at context length " + std::to_string(current_context_length) + ", K/V rows from " + std::to_string(kv_from));
    return kv_rows_read(state, kv_caches, kv_layout(), current_context_length, kv_from);
}

int exaone_npu::Impl::write_state_kv(const hybrid_engine_state& state)
{
    cpu_kv_length = 0;
    return kv_rows_write(state, kv_caches, kv_layout(), MAX_L);
}

int exaone_npu::Impl::write_state(const hybrid_engine_state& state)
{
    const int length = kv_rows_write(state, kv_caches, kv_layout(), MAX_L);
    if (length < 0) {
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(length));
    cpu_kv_length = 0;
    // rows past the length hold what the requests since the state was read left there: put back the zeros of a fresh engine
    kv_rows_zero(kv_caches, kv_layout(), static_cast<size_t>(length), dirty_rows);
    dirty_rows = static_cast<size_t>(length);
    set_context_length(length);
    return length;
}

void exaone_npu::Impl::update_max_length(uint32_t max_length)
{
    max_length = std::bit_ceil(max_length);
    if (max_length <= MAX_L) {
        header_print("FLM", "New length is shorter than the current length, no need to update!");
        return;
    }
    const kv_row_layout from = kv_layout();
    const size_t plane = desc.get_kv_cache_size(MAX_L) / 4;
    MAX_L = max_length;
    sequence->set_max_length(MAX_L);
    const kv_row_layout to = kv_layout();
    std::vector<bf16> saved(plane * 4);
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        kv_caches[i].sync_from_device();
        std::memcpy(saved.data(), kv_caches[i].data(), saved.size() * sizeof(bf16));
        kv_caches[i] = layer.create_bo_buffer<bf16>(desc.get_kv_cache_size(MAX_L));
        bf16* dst = kv_caches[i].data();
        std::memcpy(dst, saved.data(), plane * sizeof(bf16));
        std::memcpy(dst + to.k47, saved.data() + from.k47, plane * sizeof(bf16));
        std::memcpy(dst + to.v03, saved.data() + from.v03, plane * sizeof(bf16));
        std::memcpy(dst + to.v47, saved.data() + from.v47, plane * sizeof(bf16));
        kv_caches[i].sync_to_device();
    }
    set_context_length(current_context_length); // regenerate the sequences
}

// ===============================================
// Externals
// ===============================================
exaone_npu::exaone_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L) : _impl(new Impl(config, npu_instance, MAX_L)) {}
exaone_npu::~exaone_npu() { delete _impl; }

buffer<bf16> exaone_npu::forward(int ids) { return _impl->forward(ids); }

buffer<bf16> exaone_npu::prefill(std::vector<int>& ids, void* /*payload*/)
{
    try {
        return _impl->prefill(ids);
    }
    catch (const std::runtime_error& e) {
        header_print("FLM", e.what());
        throw;
    }
}

void exaone_npu::set_context_length(int L) { _impl->set_context_length(L); }
void exaone_npu::load_weights(Q4NX& q4nx) { _impl->load_weights(q4nx); }
void exaone_npu::update_max_length(uint32_t MAX_L) { _impl->update_max_length(MAX_L); }
void exaone_npu::clear_context() { _impl->clear_context(); }
void exaone_npu::release_host_memory() { _impl->release_host_memory(); }
buffer<bf16> exaone_npu::get_k_cache(int layer_idx, int idx) { return _impl->get_k_cache(layer_idx, idx); }
buffer<bf16> exaone_npu::get_v_cache(int layer_idx, int idx) { return _impl->get_v_cache(layer_idx, idx); }
int exaone_npu::get_current_context_length() { return _impl->get_current_context_length(); }
int exaone_npu::checkpoint() { return _impl->checkpoint(); }
int exaone_npu::restore() { return _impl->restore(); }
std::unique_ptr<hybrid_engine_state> exaone_npu::new_state() { return _impl->new_state(); }
int exaone_npu::read_state(hybrid_engine_state& state, int kv_from) { return _impl->read_state(state, kv_from); }
int exaone_npu::write_state(const hybrid_engine_state& state) { return _impl->write_state(state); }
int exaone_npu::write_state_kv(const hybrid_engine_state& state) { return _impl->write_state_kv(state); }

extern "C" const flm_state_api* exaone_npu_state_api(void* engine) { return hybrid_state_api<exaone_npu>(engine); }
