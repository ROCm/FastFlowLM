// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm_v_q80_batch_rows.hpp
/// \brief b2: a decode step of several slots where every layer runs once for B rows (layer_rows<B>.xclbin,
///        FLM_Xclbin/MiniCPM_V_Q80/decoding_batch built with BATCH_B = B). Each weight is read once for all rows.
/// \note  Every slot's cache of a layer sits in one BO at slot * stride (the design has one cache argument); the slot's own
///        kv_caches entry is a sub-buffer of it, so forward(), prefill and the one-row step work on it unchanged. Rows the
///        step does not use run as dummies (token 0 at length 1, each in its own area behind the slots). One active slot
///        runs the one-row path of minicpm_v_q80_batch.hpp. Every row is bit-identical to forward() on that slot alone.
///        Part of minicpm_v_4_7_q80_npu.cpp (included at its end).
#pragma once
#include <filesystem>

static constexpr size_t L_CHUNK_ROWS = minicpm_v_4_7_q80_npu_sequence::L_CHUNK;
// most rows a layer_rows<B>.xclbin carries (decoding_batch BATCH_B; 16 shim BDs on the attention tile)
static constexpr int kB2MaxRows = 8;

std::string minicpm_v_4_7_q80_npu::Impl::b2_pick_xclbin(const std::string& dir, int slots, int& rows){
    rows = 0;
    const char* e = std::getenv("FLM_MINICPM_V_ROWS");
    const int want = (e != nullptr && *e) ? std::atoi(e) : -1;
    if (want == 0) return "";
    auto path = [&](int b) { return utils::path_join(dir, "layer_rows" + std::to_string(b) + ".xclbin"); };
    if (want > 0){
        if (want >= 2 && want <= kB2MaxRows && std::filesystem::exists(path(want))) rows = want;
        return rows ? path(rows) : "";
    }
    for (int b = 2; b <= kB2MaxRows; b++){
        if (std::filesystem::exists(path(b))){
            rows = b;
            if (b >= slots) break;
        }
    }
    return rows ? path(rows) : "";
}

#if !defined(FLM_USE_HRX)

void minicpm_v_4_7_q80_npu::Impl::b2_setup(){
    const size_t B = (size_t)b2_rows;
    const size_t lm_rows = (size_t)desc.get_lm_head_in_layer_rows();
    b2_group.resize((size_t)((batch_slots + b2_rows - 1) / b2_rows));
    for (auto& g : b2_group){
        g.attn = std::make_unique<npu_app>(b2_app_manager->create_app());
        g.linear = std::make_unique<npu_app>(b2_app_manager->create_app());
        g.first_linear = std::make_unique<npu_app>(b2_app_manager->create_app());
        for (auto& r : g.rl){
            r.rl = b2_app_manager->create_runlist();
        }
    }
    b2_x = npu->create_bo_buffer<bf16>(desc.D * B);
    b2_x.memset((bf16)0);
    b2_x.sync_to_device();
    b2_logits = npu->create_bo_buffer<bf16>(lm_rows * B);
    b2_lm_app.resize(B);
    b2_lm_run.resize(B);
    for (size_t r = 1; r <= B; r++){
        b2_lm_app[r - 1] = std::make_unique<npu_app>(b2_app_manager->create_app());
        this->sequence->gen_lm_head_in_layer_seq(b2_lm_app[r - 1]->seq(), (int)r);
        b2_lm_run[r - 1] = b2_lm_app[r - 1]->create_run(b2_x, lm_head_weights, lm_head_norm, lm_head_norm, b2_logits);
    }
    b2_rope.resize(desc.num_hidden_layers);
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
        if (!is_attn_layer(i)) continue;
        b2_rope[i] = npu->create_bo_buffer<bf16>((size_t)this->sequence->rope_block_size() * B);
        b2_rope[i].memset((bf16)0);
        b2_rope[i].sync_to_device();
    }
}

/// @note one BO per layer: slot s at s * stride, then the dummy rows' areas. Attention dummies (length 1) need 16 K rows then 16 V rows;
///       linear dummies a whole linear cache each. The slots' kv_caches become sub-buffers (their separate BOs are freed).
void minicpm_v_4_7_q80_npu::Impl::b2_alloc_caches(){
    constexpr size_t align = 2048;    // bf16 elements: 4 KB
    auto round_up = [](size_t v, size_t a) { return (v + a - 1) / a * a; };
    const size_t kv_row = (size_t)desc.num_kv_heads * desc.DH;
    const size_t attn_size = desc.get_kv_cache_size(this->MAX_L);
    const size_t linear_size = desc.get_linear_cache_size() / sizeof(bf16);
    b2_stride_attn = round_up(attn_size, align);
    b2_stride_linear = round_up(linear_size, align);
    const size_t S = (size_t)batch_slots;
    const size_t dummies = (size_t)b2_rows - 1;
    b2_cache.resize(desc.num_hidden_layers);
    b2_sub.clear();
    b2_sub.resize(desc.num_hidden_layers);
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
        const bool attn = is_attn_layer(i);
        const size_t stride = attn ? b2_stride_attn : b2_stride_linear;
        const size_t size = attn ? attn_size : linear_size;
        const size_t dummy_area = attn ? round_up(dummies * 2 * L_CHUNK_ROWS * kv_row, align) : dummies * b2_stride_linear;
        b2_cache[i] = npu->create_bo_buffer<bf16>(S * stride + dummy_area);
        b2_cache[i].memset((bf16)0);
        b2_cache[i].sync_to_device();
        for (size_t s = 0; s < S; s++){
            b2_sub[i].push_back(std::make_unique<xrt::bo>(b2_cache[i].bo(), size * sizeof(bf16), s * stride * sizeof(bf16)));
            std::vector<buffer<bf16>>& owner = (s == (size_t)batch_selected) ? this->kv_caches : batch_slot[s].kv_caches;
            if (owner.size() < desc.num_hidden_layers) owner.resize(desc.num_hidden_layers);
            owner[i] = buffer<bf16>(*b2_sub[i][s]);
        }
    }
    is_checkpoint_valid = false;
    if (pctx) pctx->kv_cache_changed(0);
}

/// @note what batch_update_max_length() does, for the shared BOs: every slot keeps its rows (K half, V half), the rest is zero
void minicpm_v_4_7_q80_npu::Impl::b2_update_max_length(uint32_t MAX_L){
    const size_t old_size = desc.get_kv_cache_size(this->MAX_L);
    const size_t old_stride = b2_stride_attn;
    this->MAX_L = MAX_L;
    this->sequence->set_max_length(MAX_L);
    this->V_offset = this->sequence->get_V_offset();
    for (auto& r : batch_rl){
        r.rl.reset();
        r.built = false;
    }
    for (auto& g : b2_group){
        for (auto& r : g.rl){
            r.rl.reset();
            r.built = false;
        }
    }
    constexpr size_t align = 2048;
    auto round_up = [](size_t v, size_t a) { return (v + a - 1) / a * a; };
    const size_t kv_row = (size_t)desc.num_kv_heads * desc.DH;
    const size_t new_size = desc.get_kv_cache_size(MAX_L);
    b2_stride_attn = round_up(new_size, align);
    const size_t S = (size_t)batch_slots;
    const size_t dummy_area = round_up(((size_t)b2_rows - 1) * 2 * L_CHUNK_ROWS * kv_row, align);
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
        if (!is_attn_layer(i)) continue;
        buffer<bf16> grown = npu->create_bo_buffer<bf16>(S * b2_stride_attn + dummy_area);
        grown.memset((bf16)0);
        b2_cache[i].sync_from_device();
        for (size_t s = 0; s < S; s++){
            const bf16* from = b2_cache[i].data() + s * old_stride;
            bf16* to = grown.data() + s * b2_stride_attn;
            memcpy(to, from, (old_size / 2) * sizeof(bf16));
            memcpy(to + new_size / 2, from + old_size / 2, (old_size / 2) * sizeof(bf16));
        }
        grown.sync_to_device();
        std::vector<std::unique_ptr<xrt::bo>> subs;
        for (size_t s = 0; s < S; s++){
            subs.push_back(std::make_unique<xrt::bo>(grown.bo(), new_size * sizeof(bf16), s * b2_stride_attn * sizeof(bf16)));
            std::vector<buffer<bf16>>& owner = (s == (size_t)batch_selected && !batch_parked) ? this->kv_caches : batch_slot[s].kv_caches;
            owner[i] = buffer<bf16>(*subs[s]);
        }
        b2_sub[i] = std::move(subs);
        b2_cache[i] = std::move(grown);
    }
    for (int s = 0; s < batch_slots; s++){
        batch_slot[s].is_checkpoint_valid = false;
    }
    if (pctx) pctx->kv_cache_changed(0);
    this->set_context_length(this->current_context_length, this->general_token_idx);
    is_checkpoint_valid = false;
}

/// @brief the sequence's row table for these slots: slot sl[b] in row b at its own length; rows past them are dummies
void minicpm_v_4_7_q80_npu::Impl::b2_rows_of(const std::vector<int>& sl){
    const int B = b2_rows;
    const uint32_t kv_row = (uint32_t)(desc.num_kv_heads * desc.DH);
    const size_t S = (size_t)batch_slots;
    auto& q = *this->sequence;
    q.rows_B = B;
    q.row_L.assign(B, 1);
    q.row_k.assign(B, 0);
    q.row_v.assign(B, 0);
    q.row_lin.assign(B, 0);
    const uint32_t half = (uint32_t)(desc.get_kv_cache_size(this->MAX_L) / 2);
    for (int b = 0; b < B; b++){
        if (b < (int)sl.size()){
            const size_t s = (size_t)sl[b];
            q.row_L[b] = (uint32_t)(batch_slot[s].current_context_length + 1);
            q.row_k[b] = (uint32_t)(s * b2_stride_attn);
            q.row_v[b] = q.row_k[b] + half;
            q.row_lin[b] = (uint32_t)(s * b2_stride_linear);
        }
        else{
            const size_t d = (size_t)(b - (int)sl.size());
            q.row_k[b] = (uint32_t)(S * b2_stride_attn + d * 2 * L_CHUNK_ROWS * kv_row);
            q.row_v[b] = q.row_k[b] + (uint32_t)(L_CHUNK_ROWS * kv_row);
            q.row_lin[b] = (uint32_t)((S + d) * b2_stride_linear);
        }
    }
}

void minicpm_v_4_7_q80_npu::Impl::b2_build_runlist(b2_group_t& g, batch_runlist_t& r, const std::vector<int>& sl){
    r.key.clear();
    for (int s : sl){
        r.key.push_back(s);
        r.key.push_back(batch_slot[s].current_context_length);
    }
    b2_rows_of(sl);
    this->sequence->gen_layer_rows_seq(g.attn->seq(), true, false);
    if (g.lin_key != sl){
        this->sequence->gen_layer_rows_seq(g.linear->seq(), false, false);
        this->sequence->gen_layer_rows_seq(g.first_linear->seq(), false, true);
        g.lin_key = sl;
    }
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
        if (is_attn_layer(i)){
            r.rl.add(g.attn->create_run(b2_x, this->proj_weights[i], this->rms_weights[i], b2_rope[i], b2_cache[i]));
        }
        else if (is_first_linear_layer(i)){
            r.rl.add(g.first_linear->create_run(b2_x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], b2_cache[i]));
        }
        else {
            r.rl.add(g.linear->create_run(b2_x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], b2_cache[i]));
        }
    }
    r.built = true;
}

/// @note one step for n <= b2_rows parked slots; out gets n rows of vocab_size logits. The same order as batch_decode_step: x and the
///       ropes in, the layers, the lm_head; while it runs the slots move on and the next step's runlist is built for the same slots.
int minicpm_v_4_7_q80_npu::Impl::b2_decode_group(int gi, int n, const int* slots, const int* ids, bf16* out){
    b2_group_t& g = b2_group[(size_t)gi];
    const bool prof = mcv_q80_prof::on();
    mcv_q80_prof::clock::time_point pt[8];
    auto mark = [&](int i) { if (prof) pt[i] = mcv_q80_prof::clock::now(); };
    mark(0);
    std::vector<int> sl(slots, slots + n);
    const int B = b2_rows;
    const size_t D = desc.D;
    if (b2_x_dummy.empty()){
        buffer<bf16> row(D);
        this->embed_forward(0, row);
        b2_x_dummy.assign(row.data(), row.data() + D);
    }
    for (int b = 0; b < B; b++){
        if (b < n){
            buffer<bf16> row(b2_x.data() + (size_t)b * D, D);
            this->embed_forward(ids[b], row);
        }
        else{
            memcpy(b2_x.data() + (size_t)b * D, b2_x_dummy.data(), D * sizeof(bf16));
        }
    }
    mcv_q80_npu::sync_to_device_n(b2_x, (size_t)B * D);
    const size_t blk = this->sequence->rope_block_size();
    const size_t half_dim = (size_t)desc.RoPE_DIM / 2;
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
        if (!is_attn_layer(i)) continue;
        bf16* rope = b2_rope[i].data();
        for (int b = 0; b < B; b++){
            const int s = sl[b < n ? b : 0];
            memcpy(rope + (size_t)b * blk, batch_slot[s].rope_attn[i].data(), blk * sizeof(bf16));
            if (b >= n){
                for (size_t j = 0; j < half_dim; j++){
                    rope[(size_t)b * blk + j] = (bf16)1.0f;
                    rope[(size_t)b * blk + half_dim + j] = (bf16)0.0f;
                }
            }
        }
        b2_rope[i].sync_to_device();
    }
    mark(1);

    batch_runlist_t& cur = g.rl[g.rl_next];
    batch_runlist_t& other = g.rl[1 - g.rl_next];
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
        b2_build_runlist(g, cur, sl);
    }
    mark(2);
    cur.rl.execute();
    batch_wait_layers[n].start();
    if (other.built){
        other.rl.reset();
        other.built = false;
    }
    batch_wait_layers[n].wait(cur.rl, "b2 layers");
    mark(3);

    flm_rt::run& lm = b2_lm_run[n - 1];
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
    if (room) b2_build_runlist(g, other, sl);
    g.rl_next = 1 - g.rl_next;
    mark(5);

    batch_wait_lm[n].wait(lm, "b2 lm_head");
    mark(6);
    const size_t lm_rows = (size_t)desc.get_lm_head_in_layer_rows();
    mcv_q80_npu::sync_from_device_n(b2_logits, lm_rows * n);
    constexpr size_t per_round = (size_t)minicpm_v_q80_desc::lm_head_rows_per_round;
    const size_t rounds = lm_rows / per_round;
    const size_t vocab = (size_t)desc.vocab_size;
    const bf16* src = b2_logits.data();
    for (int i = 0; i < n; i++){
        bf16* dst = out + (size_t)i * vocab;
        for (size_t r = 0; r < rounds; r++){
            const size_t at = r * per_round;
            if (at >= vocab) break;
            const size_t take = std::min(per_round, vocab - at);
            memcpy(dst + at, src + (r * (size_t)n + (size_t)i) * per_round, take * sizeof(bf16));
        }
    }
    mark(7);
    if (prof){
        auto d = [&](int a, int b) { return std::to_string(mcv_q80_prof::ms_between(pt[a], pt[b])); };
        mcv_q80_prof::emit("eng.b2step", mcv_q80_prof::ms_between(pt[0], pt[7]),
                           "n=" + std::to_string(n) + " in=" + d(0, 1) + " rl=" + d(1, 2) + " layers=" + d(2, 3) + " lm_start=" + d(3, 4) +
                           " advance=" + d(4, 5) + " lm_wait=" + d(5, 6) + " deint=" + d(6, 7));
    }
    return 0;
}

/// @note FLM_MINICPM_V_PREFILL_LM_B2 (default 1; 0 = off): the prefill's last row goes through layer_rows<B>'s lm_head (row 0, one row) instead of
///       the decode xclbin's, so the context the next decode step needs is the one the prefill ends in. Each lm_head row is
///       the one-row result bit for bit. false: not used (flag off, or b2 not loaded); the caller then runs get_logits().
bool minicpm_v_4_7_q80_npu::Impl::b2_prefill_logits(buffer<bf16>& predict){
    static const bool on = [] {
        const char* e = std::getenv("FLM_MINICPM_V_PREFILL_LM_B2");
        return e == nullptr || std::atoi(e) == 1;
    }();
    if (!on || b2_rows < 2 || b2_lm_run.empty()) return false;
    const size_t D = desc.D;
    memcpy(b2_x.data(), predict.data(), D * sizeof(bf16));
    mcv_q80_npu::sync_to_device_n(b2_x, D);
    flm_rt::run& lm = b2_lm_run[0];
    lm.start();
    flm::npu::wait_for_completion(lm, "b2 prefill lm_head");
    const size_t lm_rows = (size_t)desc.get_lm_head_in_layer_rows();
    mcv_q80_npu::sync_from_device_n(b2_logits, lm_rows);
    memcpy(this->logits_valid.data(), b2_logits.data(), (size_t)desc.vocab_size * sizeof(bf16));
    return true;
}

#else

bool minicpm_v_4_7_q80_npu::Impl::b2_prefill_logits(buffer<bf16>&){ return false; }
void minicpm_v_4_7_q80_npu::Impl::b2_setup(){}
void minicpm_v_4_7_q80_npu::Impl::b2_alloc_caches(){}
void minicpm_v_4_7_q80_npu::Impl::b2_update_max_length(uint32_t){}
void minicpm_v_4_7_q80_npu::Impl::b2_rows_of(const std::vector<int>&){}
void minicpm_v_4_7_q80_npu::Impl::b2_build_runlist(b2_group_t&, batch_runlist_t&, const std::vector<int>&){}
int minicpm_v_4_7_q80_npu::Impl::b2_decode_group(int, int, const int*, const int*, bf16*){ return -1; }

#endif
