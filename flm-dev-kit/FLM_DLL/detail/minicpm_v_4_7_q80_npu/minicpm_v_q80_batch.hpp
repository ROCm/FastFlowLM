// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm_v_q80_batch.hpp
/// \brief several contexts ("slots") in one engine, and one decode step over several of them (flm_batch_api.h)
/// \note A step runs each slot's 24 layer runs one slot after another (one row each, the runs forward() uses) in one runlist,
///       then the lm_head once for all rows (layer_batch.xclbin reads each weight block once for up to 8 rows). Every run of the
///       stateless design takes its input from DDR and leaves its output there, so a slot's runs see what they see in forward():
///       each row of a step is bit-identical to forward() on that slot alone.
///       Part of minicpm_v_4_7_q80_npu.cpp (included at its end): the detail headers define host functions, one translation unit only.
#pragma once
#include <cstring>
#include <stdexcept>

int minicpm_v_4_7_q80_npu::Impl::batch_requested_slots(){
    const char* e = std::getenv("FLM_MINICPM_V_BATCH");
    const int v = (e != nullptr && *e) ? std::atoi(e) : 1;
    return v < 1 ? 1 : v;
}

void minicpm_v_4_7_q80_npu::Impl::batch_setup_apps(){
    const int n = batch_slots;
    const size_t lm_rows = (size_t)desc.get_lm_head_in_layer_rows();
    batch_x.resize(n);
    batch_attn_app.resize(n);
    for (int s = 0; s < n; s++){
        batch_x[s] = npu->create_bo_buffer<bf16>(desc.D);
        batch_x[s].memset((bf16)0);
        batch_x[s].sync_to_device();
        batch_attn_app[s] = std::make_unique<npu_app>(layer_app_manager->create_app());
    }
    batch_x_rows = npu->create_bo_buffer<bf16>((size_t)desc.D * n);
    batch_x_rows.memset((bf16)0);
    batch_x_rows.sync_to_device();
    batch_logits = npu->create_bo_buffer<bf16>(lm_rows * n);
    batch_out.resize((size_t)desc.vocab_size * n);
    batch_lm_app.resize(n);
    batch_lm_run.resize(n);
    for (int r = 1; r <= n; r++){
        batch_lm_app[r - 1] = std::make_unique<npu_app>(layer_app_manager->create_app());
        this->sequence->gen_lm_head_in_layer_seq(batch_lm_app[r - 1]->seq(), r);
        batch_lm_run[r - 1] = batch_lm_app[r - 1]->create_run(batch_x_rows, lm_head_weights, lm_head_norm, lm_head_norm, batch_logits);
    }
    for (auto& r : batch_rl){
        r.rl = layer_app_manager->create_runlist();
    }
}

void minicpm_v_4_7_q80_npu::Impl::batch_alloc_slots(){
    const int n = batch_slots;
    batch_slot.resize(n);
    for (int s = 0; s < n; s++){
        batch_slot[s].rope_attn.resize(desc.num_hidden_layers);
    }
    // slot 0 is the members' (selected); slots 1.. get their own caches and rope buffers, sized as the members'
    for (int s = 1; s < n; s++){
        batch_slot_t& p = batch_slot[s];
        p.kv_caches.resize(desc.num_hidden_layers);
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
            if (b2_rows < 2){    // with b2 the caches are parts of one BO per layer (b2_alloc_caches)
                p.kv_caches[i] = npu->create_bo_buffer<bf16>(this->kv_caches[i].size());
                p.kv_caches[i].memset((bf16)0);
                p.kv_caches[i].sync_to_device();
            }
            if (is_attn_layer(i)){
                p.rope_attn[i] = npu->create_bo_buffer<bf16>(this->rope_rms_weights[i].size());
                p.rope_attn[i].memset((bf16)0);
                p.rope_attn[i].sync_to_device();
            }
        }
    }
}

void minicpm_v_4_7_q80_npu::Impl::batch_copy_rope_weights(){
    // the members' attention rope buffers hold the rope of position 0 (clear_context) and the q / k norm weights behind it
    for (int s = 0; s < batch_slots; s++){
        if (s == batch_selected) continue;
        batch_slot_t& p = batch_slot[s];
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
            if (!is_attn_layer(i)) continue;
            memcpy(p.rope_attn[i].data(), this->rope_rms_weights[i].data(), this->rope_rms_weights[i].size() * sizeof(bf16));
            p.rope_attn[i].sync_to_device();
        }
        batch_write_rope(p.rope_attn, p.general_token_idx);
    }
}

void minicpm_v_4_7_q80_npu::Impl::batch_exchange(int slot){
    batch_slot_t& p = batch_slot[slot];
    std::swap(this->kv_caches, p.kv_caches);
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
        if (is_attn_layer(i)) std::swap(this->rope_rms_weights[i], p.rope_attn[i]);
    }
    std::swap(this->current_context_length, p.current_context_length);
    std::swap(this->general_token_idx, p.general_token_idx);
    std::swap(this->kv_hwm_rows, p.kv_hwm_rows);
    std::swap(this->is_checkpoint_valid, p.is_checkpoint_valid);
    std::swap(this->checkpoint_context_length, p.checkpoint_context_length);
    std::swap(this->checkpoint_general_token_idx, p.checkpoint_general_token_idx);
    std::swap(this->cache_checkpoint, p.cache_checkpoint);
}

void minicpm_v_4_7_q80_npu::Impl::batch_park(){
    batch_exchange(batch_selected);
    batch_parked = true;
}

void minicpm_v_4_7_q80_npu::Impl::batch_unpark(){
    if (!batch_parked) return;
    batch_exchange(batch_selected);
    batch_parked = false;
}

/// @note the same values _set_rope_rms_weights() writes, into one slot's buffers
void minicpm_v_4_7_q80_npu::Impl::batch_write_rope(std::vector<buffer<bf16>>& rope, int idx){
    int RoPE_DIM = desc.RoPE_DIM;
    buffer<bf16> cos_buf(RoPE_DIM / 2);
    buffer<bf16> sin_buf(RoPE_DIM / 2);

    for (int j = 0; j < RoPE_DIM / 2; j++){
        cos_buf[j] = (bf16)cos(inv_freq[j] * idx);
        sin_buf[j] = (bf16)sin(inv_freq[j] * idx);
    }

    for (int i = 0; i < desc.num_hidden_layers; i++){
        if (is_attn_layer(i)){
            bf16* w_rope_ptr = rope[i].data();
            memcpy(w_rope_ptr, cos_buf.data(), RoPE_DIM * sizeof(bf16) / 2);
            memcpy(w_rope_ptr + RoPE_DIM / 2, sin_buf.data(), RoPE_DIM * sizeof(bf16) / 2);
            rope[i].sync_to_device();
        }
    }
}

int minicpm_v_4_7_q80_npu::Impl::batch_select_slot(int slot){
    if (slot < 0 || slot >= batch_slots){
        batch_error = "select_slot: slot " + std::to_string(slot) + " is not in 0.." + std::to_string(batch_slots - 1);
        return -1;
    }
    if (slot == batch_selected) return 0;
    batch_exchange(batch_selected);
    batch_exchange(slot);
    batch_selected = slot;
    // the prefill's bfp16 copies of K / V were made from the slot that was selected before
    if (pctx) pctx->kv_cache_changed(0);
    // forward()'s runlist and the rope buffers now belong to this slot
    this->set_context_length(this->current_context_length, this->general_token_idx);
    batch_members_stale = false;
    return 0;
}

int minicpm_v_4_7_q80_npu::Impl::batch_slot_length(int slot){
    if (slot < 0 || slot >= batch_slots) return -1;
    if (slot == batch_selected && !batch_parked) return this->current_context_length;
    return batch_slot[slot].current_context_length;
}

/// @note what clear_context() does to the members, done to a parked slot
int minicpm_v_4_7_q80_npu::Impl::batch_slot_clear(int slot){
    if (slot < 0 || slot >= batch_slots){
        batch_error = "slot_clear: slot " + std::to_string(slot) + " is not in 0.." + std::to_string(batch_slots - 1);
        return -1;
    }
    if (slot == batch_selected){
        this->clear_context();
        return 0;
    }
    mcv_q80_prof::scope prof_scope("eng.slot_clear");
    batch_slot_t& p = batch_slot[slot];
    // clear_context() first sets length 0, which marks row 0 as written
    const int hwm = std::max(p.kv_hwm_rows, 1);
    const size_t rows = (size_t)std::min<int>(hwm, (int)(this->MAX_L));
    for (int i = 0; i < desc.num_hidden_layers; i++){
        buffer<bf16>& kv = p.kv_caches[i];
        if (!is_attn_layer(i)){
            memset(kv.data(), 0, kv.size() * sizeof(bf16));
            kv.sync_to_device();
            continue;
        }
        const size_t half = kv.size() / 2;
#if defined(FLM_USE_HRX)
        kv.sync_from_device();
        memset(kv.data(), 0, kv.size() * sizeof(bf16));
        kv.sync_to_device();
        (void)rows; (void)half;
#else
        memset(kv.data(), 0, rows * desc.DK * sizeof(bf16));
        memset(kv.data() + half, 0, rows * desc.DV * sizeof(bf16));
        mcv_q80_npu::sync_to_device_range(kv, 0, rows * desc.DK);
        mcv_q80_npu::sync_to_device_range(kv, half, rows * desc.DV);
#endif
    }
    p.current_context_length = 0;
    p.general_token_idx = 0;
    p.kv_hwm_rows = 0;
    batch_write_rope(p.rope_attn, 0);
    return 0;
}

/// @brief one runlist: each slot's 24 layer runs, slot after slot, at the slots' current lengths (slots are parked)
void minicpm_v_4_7_q80_npu::Impl::batch_build_runlist(batch_runlist_t& r, const std::vector<int>& slots){
    r.key.clear();
    for (int s : slots){
        batch_slot_t& p = batch_slot[s];
        this->sequence->gen_layer_seq(batch_attn_app[s]->seq(), p.current_context_length + 1, true);
        r.key.push_back(s);
        r.key.push_back(p.current_context_length);
    }
    for (int s : slots){
        batch_slot_t& p = batch_slot[s];
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
            if (is_attn_layer(i)){
                r.rl.add(batch_attn_app[s]->create_run(batch_x[s], this->proj_weights[i], this->rms_weights[i], p.rope_attn[i], p.kv_caches[i]));
            }
            else if (is_first_linear_layer(i)){
                r.rl.add(this->first_linear_layer.create_run(batch_x[s], this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], p.kv_caches[i]));
            }
            else {
                r.rl.add(this->linear_layer.create_run(batch_x[s], this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], p.kv_caches[i]));
            }
        }
    }
    r.built = true;
}

/// @note The order of forward(): x in, the layers, x to the lm_head; while the lm_head runs, the lengths and ropes move on and the next
///       step's runlist is built for the same slots (two runlists in turn: the one used last step is reset while this step's layers run,
///       when the host waits anyway). The lm_head writes [round][row][512]; row i of the output is slot slots[i]'s vocab_size logits.
int minicpm_v_4_7_q80_npu::Impl::batch_decode_step(int n, const int* slots, const int* ids, const uint16_t** logits){
    if (n < 1 || n > batch_slots || slots == nullptr || ids == nullptr || logits == nullptr){
        throw std::invalid_argument("decode_step: n = " + std::to_string(n) + " (1.." + std::to_string(batch_slots) + "), or a null pointer");
    }
    std::vector<int> sl(slots, slots + n);
    std::vector<bool> seen((size_t)batch_slots, false);
    bool has_selected = false;
    for (int i = 0; i < n; i++){
        const int s = sl[i];
        if (s < 0 || s >= batch_slots || seen[(size_t)s]){
            throw std::invalid_argument("decode_step: slot " + std::to_string(s) + " is out of range or given twice");
        }
        seen[(size_t)s] = true;
        has_selected = has_selected || s == batch_selected;
        const int len = batch_slot_length(s);
        if (len < 1 || len >= (int)this->MAX_L){
            throw std::invalid_argument("decode_step: slot " + std::to_string(s) + " holds " + std::to_string(len) + " tokens (1.." +
                                        std::to_string(this->MAX_L - 1) + " allowed)");
        }
    }
    const bool prof = mcv_q80_prof::on();
    mcv_q80_prof::clock::time_point pt[8];
    auto mark = [&](int i) { if (prof) pt[i] = mcv_q80_prof::clock::now(); };
    mark(0);

    batch_park();
    if (has_selected) batch_members_stale = true;
    struct unpark_guard {
        minicpm_v_4_7_q80_npu::Impl* m;
        ~unpark_guard() { m->batch_unpark(); }
    } guard{this};

    if (b2_rows > 1 && n >= 2){
        // b2: the slots in groups of at most b2_rows rows, sizes as even as they go (the same groups every step for the same slots)
        const int groups = (n + b2_rows - 1) / b2_rows;
        int at = 0;
        for (int g = 0; g < groups; g++){
            const int take = (n - at) / (groups - g);
            b2_decode_group(g, take, slots + at, ids + at, batch_out.data() + (size_t)at * desc.vocab_size);
            at += take;
        }
        *logits = reinterpret_cast<const uint16_t*>(batch_out.data());
        return 0;
    }
    const uint32_t D = desc.D;
    for (int i = 0; i < n; i++){
        this->embed_forward(ids[i], batch_x[sl[i]]);
        mcv_q80_npu::sync_to_device_n(batch_x[sl[i]], D);
    }
    mark(1);

    batch_runlist_t& cur = batch_rl[batch_rl_next];
    batch_runlist_t& other = batch_rl[1 - batch_rl_next];
    std::vector<int> key;
    for (int s : sl){
        key.push_back(s);
        key.push_back(batch_slot[s].current_context_length);
    }
    if (!cur.built || cur.key != key){
        if (cur.built){
            cur.rl.reset();
            cur.built = false;
        }
        batch_build_runlist(cur, sl);
    }
    mark(2);
    cur.rl.execute();
    batch_wait_layers[n].start();
    if (other.built){
        other.rl.reset();
        other.built = false;
    }
    batch_wait_layers[n].wait(cur.rl, "batch layers");
    mark(3);

    for (int i = 0; i < n; i++){
        mcv_q80_npu::sync_from_device_n(batch_x[sl[i]], D);
        memcpy(batch_x_rows.data() + (size_t)i * D, batch_x[sl[i]].data(), D * sizeof(bf16));
    }
    mcv_q80_npu::sync_to_device_n(batch_x_rows, (size_t)n * D);
    flm_rt::run& lm = batch_lm_run[n - 1];
    lm.start();
    batch_wait_lm[n].start();
    mark(4);

    bool room = true;
    for (int s : sl){
        batch_slot_t& p = batch_slot[s];
        p.current_context_length += 1;
        p.general_token_idx += 1;
        p.kv_hwm_rows = std::max(p.kv_hwm_rows, p.current_context_length + 1);
        batch_write_rope(p.rope_attn, p.general_token_idx);
        room = room && p.current_context_length < (int)this->MAX_L;
    }
    if (room) batch_build_runlist(other, sl);
    batch_rl_next = 1 - batch_rl_next;
    mark(5);

    batch_wait_lm[n].wait(lm, "batch lm_head");
    mark(6);
    const size_t lm_rows = (size_t)desc.get_lm_head_in_layer_rows();
    mcv_q80_npu::sync_from_device_n(batch_logits, lm_rows * n);
    constexpr size_t per_round = (size_t)minicpm_v_q80_desc::lm_head_rows_per_round;
    const size_t rounds = lm_rows / per_round;
    const size_t vocab = (size_t)desc.vocab_size;
    const bf16* src = batch_logits.data();
    for (int i = 0; i < n; i++){
        bf16* dst = batch_out.data() + (size_t)i * vocab;
        for (size_t r = 0; r < rounds; r++){
            const size_t at = r * per_round;
            if (at >= vocab) break;
            const size_t take = std::min(per_round, vocab - at);
            memcpy(dst + at, src + (r * (size_t)n + (size_t)i) * per_round, take * sizeof(bf16));
        }
    }
    *logits = reinterpret_cast<const uint16_t*>(batch_out.data());
    mark(7);
    if (prof){
        auto d = [&](int a, int b) { return std::to_string(mcv_q80_prof::ms_between(pt[a], pt[b])); };
        mcv_q80_prof::emit("eng.bstep", mcv_q80_prof::ms_between(pt[0], pt[7]),
                           "n=" + std::to_string(n) + " embed=" + d(0, 1) + " rl=" + d(1, 2) + " layers=" + d(2, 3) + " gather=" + d(3, 4) +
                           " advance=" + d(4, 5) + " lm_wait=" + d(5, 6) + " deint=" + d(6, 7));
    }
    return 0;
}

/// @note update_max_length() for every slot: the attention caches grow, rows kept (K half, V half), the rest zero
void minicpm_v_4_7_q80_npu::Impl::batch_update_max_length(uint32_t MAX_L){
    if (b2_rows > 1){
        b2_update_max_length(MAX_L);
        return;
    }
    this->MAX_L = MAX_L;
    const size_t kv_cache_size = (size_t)MAX_L * (desc.DK + desc.DV);
    const size_t original_V_offset = this->V_offset;
    this->sequence->set_max_length(MAX_L);
    this->V_offset = this->sequence->get_V_offset();
    for (auto& r : batch_rl){
        r.rl.reset();
        r.built = false;
    }
    auto grow = [&](std::vector<buffer<bf16>>& kv){
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
            if (!is_attn_layer(i)) continue;
            kv[i].sync_from_device();
            buffer<bf16> kv_cache_temp(kv[i].size());
            memcpy(static_cast<void*>(kv_cache_temp.data()), static_cast<void*>(kv[i].data()), kv[i].size() * sizeof(bf16));
            kv[i] = npu->create_bo_buffer<bf16>(kv_cache_size);
            kv[i].memset((bf16)0);
            memcpy(static_cast<void*>(kv[i].data()), static_cast<void*>(kv_cache_temp.data()), (kv_cache_temp.size() / 2) * sizeof(bf16));
            memcpy(static_cast<void*>(kv[i].data() + this->V_offset), static_cast<void*>(kv_cache_temp.data() + original_V_offset),
                   (kv_cache_temp.size() / 2) * sizeof(bf16));
            kv[i].sync_to_device();
        }
    };
    grow(this->kv_caches);
    for (int s = 0; s < batch_slots; s++){
        if (s == batch_selected) continue;
        grow(batch_slot[s].kv_caches);
        batch_slot[s].is_checkpoint_valid = false;
    }
    if (pctx) pctx->kv_cache_changed(0);
    this->set_context_length(this->current_context_length, this->general_token_idx);
    is_checkpoint_valid = false;
}

/// @brief after a failed step: no runlist is reused, and the lm_head runs are made again (as npu_recover() does for forward()'s)
void minicpm_v_4_7_q80_npu::Impl::batch_recover(){
    this->vision_ahead_drop(nullptr);
    try{
        for (auto& r : batch_rl){
            try { r.rl.reset(); } catch (const std::exception&){}
            r.built = false;
            r.key.clear();
        }
        static std::vector<flm_rt::run> parked;
        for (size_t r = 0; r < batch_lm_run.size(); r++){
#if !defined(FLM_USE_HRX)
            try{
                const ert_cmd_state st = batch_lm_run[r].state();
                if (st == ERT_CMD_STATE_QUEUED || st == ERT_CMD_STATE_RUNNING || st == ERT_CMD_STATE_SUBMITTED) flm::npu::wait_for_completion(batch_lm_run[r], "batch lm_head");
            } catch (const std::exception&){}
#endif
            parked.push_back(std::move(batch_lm_run[r]));
            batch_lm_run[r] = batch_lm_app[r]->create_run(batch_x_rows, lm_head_weights, lm_head_norm, lm_head_norm, batch_logits);
        }
#if !defined(FLM_USE_HRX)
        for (auto& g : b2_group){
            for (auto& r : g.rl){
                try { r.rl.reset(); } catch (const std::exception&){}
                r.built = false;
                r.key.clear();
            }
        }
        for (size_t r = 0; r < b2_lm_run.size(); r++){
            try{
                const ert_cmd_state st = b2_lm_run[r].state();
                if (st == ERT_CMD_STATE_QUEUED || st == ERT_CMD_STATE_RUNNING || st == ERT_CMD_STATE_SUBMITTED) flm::npu::wait_for_completion(b2_lm_run[r], "b2 lm_head");
            } catch (const std::exception&){}
            parked.push_back(std::move(b2_lm_run[r]));
            b2_lm_run[r] = b2_lm_app[r]->create_run(b2_x, lm_head_weights, lm_head_norm, lm_head_norm, b2_logits);
        }
#endif
        header_print_r("WARNING", "minicpm_v: a batch decode step failed; its runlists and lm_head runs were recreated");
    } catch (const std::exception& e){
        header_print_r("WARNING", "minicpm_v: recovery after a failed batch decode step failed: " << e.what());
    }
}

// ===============================================
// Externals: the batch table
// ===============================================
int minicpm_v_4_7_q80_npu::batch_max_slots(){
    return this->_impl->batch_slots;
}

int minicpm_v_4_7_q80_npu::batch_slot_capacity(){
    return (int)this->_impl->MAX_L;
}

int minicpm_v_4_7_q80_npu::batch_vocab_size(){
    return (int)this->_impl->desc.vocab_size;
}

int minicpm_v_4_7_q80_npu::batch_select_slot(int slot){
    try {
        return this->_impl->batch_select_slot(slot);
    } catch (const std::exception& e){
        this->_impl->batch_error = std::string("select_slot: ") + e.what();
        return -1;
    }
}

int minicpm_v_4_7_q80_npu::batch_decode_step(int n, const int* slots, const int* ids, const uint16_t** logits){
    try {
        return this->_impl->batch_decode_step(n, slots, ids, logits);
    } catch (const std::invalid_argument& e){
        this->_impl->batch_error = e.what();
        return -1;
    } catch (const std::exception& e){
        this->_impl->batch_error = std::string("decode_step: ") + e.what();
        this->_impl->batch_recover();
        return -1;
    }
}

int minicpm_v_4_7_q80_npu::batch_slot_length(int slot){
    return this->_impl->batch_slot_length(slot);
}

int minicpm_v_4_7_q80_npu::batch_slot_clear(int slot){
    try {
        return this->_impl->batch_slot_clear(slot);
    } catch (const std::exception& e){
        this->_impl->batch_error = std::string("slot_clear: ") + e.what();
        return -1;
    }
}

const char* minicpm_v_4_7_q80_npu::batch_last_error(){
    return this->_impl->batch_error.c_str();
}

int minicpm_v_4_7_q80_npu::batch_vision_ahead(const void* payload, int keep){
    try {
        int rc = 0;
        mcv_q80::HostExecutor::instance().run([&] { rc = this->_impl->vision_ahead_run(payload, keep); });
        return rc;
    } catch (const std::exception& e){
        this->_impl->batch_error = std::string("vision_ahead: ") + e.what();
        header_print("FLM", e.what());
        this->_impl->npu_recover("vision ahead");
        return -1;
    }
}

int minicpm_v_4_7_q80_npu::batch_vision_drop(const void* payload){
    this->_impl->vision_ahead_drop(payload);
    return 0;
}

static minicpm_v_4_7_q80_npu* minicpm_v_q80_batch_engine(void* e){
    return dynamic_cast<minicpm_v_4_7_q80_npu*>(static_cast<causal_lm*>(e));
}

extern "C" const flm_batch_api* minicpm_v_4_7_q80_batch_api(void* engine){
    static const flm_batch_api api = {
        FLM_BATCH_API_VERSION, sizeof(flm_batch_api),
        [](void* e) -> int { auto* m = minicpm_v_q80_batch_engine(e); return m ? m->batch_max_slots() : 1; },
        [](void* e) -> int { auto* m = minicpm_v_q80_batch_engine(e); return m ? m->batch_slot_capacity() : 0; },
        [](void* e) -> int { auto* m = minicpm_v_q80_batch_engine(e); return m ? m->batch_vocab_size() : 0; },
        [](void* e, int slot) -> int { auto* m = minicpm_v_q80_batch_engine(e); return m ? m->batch_select_slot(slot) : -1; },
        [](void* e, int n, const int* slots, const int* ids, const uint16_t** logits) -> int {
            auto* m = minicpm_v_q80_batch_engine(e);
            return m ? m->batch_decode_step(n, slots, ids, logits) : -1;
        },
        [](void* e, int slot) -> int { auto* m = minicpm_v_q80_batch_engine(e); return m ? m->batch_slot_length(slot) : -1; },
        [](void* e, int slot) -> int { auto* m = minicpm_v_q80_batch_engine(e); return m ? m->batch_slot_clear(slot) : -1; },
        [](void* e) -> const char* { auto* m = minicpm_v_q80_batch_engine(e); return m ? m->batch_last_error() : "not a minicpm_v_4_7_q80_npu engine"; },
        [](void* e, const void* payload, int keep) -> int {
            auto* m = minicpm_v_q80_batch_engine(e);
            return m ? m->batch_vision_ahead(payload, keep) : -1;
        },
        [](void* e, const void* payload) -> int { auto* m = minicpm_v_q80_batch_engine(e); return m ? m->batch_vision_drop(payload) : -1; },
    };
    auto* m = minicpm_v_q80_batch_engine(engine);
    return (m != nullptr && m->batch_max_slots() >= 2) ? &api : nullptr;
}
