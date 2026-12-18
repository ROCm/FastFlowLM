// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai_npu.cpp
/// \brief engine for Bonsai-8B (1-bit Qwen3-8B): NPU decode and NPU prefill
/// \note  The decode loop is hunyuan_npu's: 36 layer runs (+ the lm_head) in one runlist, two slots
///        so the next token's sequences are built while this token is on the array, bfp16 copy of
///        the finished KV chunks. The prefill (bonsai_npu_prefill.cpp) leaves the KV cache in the
///        array's layout; BONSAI_PREFILL=host runs it on the host (bonsai_host.hpp). BONSAI_HOST=1 runs
///        everything on the host (the reference path; no xclbin is loaded).
#include <omp.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <utility>
#include "bonsai_npu_detail.hpp"
#include "npu_utils/runtime_wait.hpp"

static bool bonsai_env_flag(const char* name, bool fallback) {
    const char* v = std::getenv(name);
    return v ? std::atoi(v) != 0 : fallback;
}

/// @return the positive whole number in @p name, else 0 (unset, empty, 0, negative or not a number);
///         list_ok: a list like OMP_NUM_THREADS=16,8 gives its first entry
static int bonsai_env_threads(const char* name, bool list_ok) {
    const char* v = std::getenv(name);
    if (!v || !*v) return 0;
    char* end = nullptr;
    errno = 0;
    const long n = std::strtol(v, &end, 10);
    const bool whole = *end == '\0' || (list_ok && *end == ',');
    if (end == v || !whole || errno == ERANGE || n <= 0 || n > INT_MAX) return 0;
    return (int)n;
}

static int bonsai_pick_host_threads() {
    const int omp_max = omp_get_max_threads();
    const int forced = bonsai_env_threads("BONSAI_HOST_THREADS", false);
    if (forced > 0) return std::min(forced, omp_max);
    if (bonsai_env_threads("OMP_NUM_THREADS", true) > 0) return omp_max;
    const int half = omp_max / 2;
    return half > 1 ? half : 1;
}

int bonsai::host_threads() {
    static const int n = bonsai_pick_host_threads();
    return n;
}

static double us_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
}

/// @brief prompts are run through the host graph in pieces of at most this many tokens
static constexpr int BONSAI_PREFILL_PIECE = 512;

bonsai_npu::Impl::Impl(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L)
    : config(config), npu(npu_instance) {
    desc.build(config);
    this->MAX_L = (uint32_t)MAX_L;
    this->on_npu = !bonsai_env_flag("BONSAI_HOST", false);
    {
        const char* v = std::getenv("BONSAI_PREFILL");
        this->prefill_on_npu = !(v && std::string(v) == "host");
        const char* a = std::getenv("BONSAI_PREFILL_ATTN");
        this->prefill_attn_host = a && std::string(a) == "host";
        const char* p = std::getenv("BONSAI_PREFILL_PIECE");
        if (p) this->prefill_piece = std::atoi(p);
        if (this->prefill_piece < 512 || this->prefill_piece % 512) {
            throw std::runtime_error("bonsai_npu: BONSAI_PREFILL_PIECE must be a positive multiple of 512");
        }
        this->prefill_overlay = bonsai_env_flag("BONSAI_PREFILL_OVERLAY", true);
#if defined(FLM_USE_HRX)
        this->pf_overlap = bonsai_env_flag("BONSAI_PF_OVERLAP", false);
#else
        this->pf_overlap = bonsai_env_flag("BONSAI_PF_OVERLAP", true);
#endif
        const char* np = std::getenv("BONSAI_PF_PARTS");
        if (np) this->pf_parts = std::atoi(np);
        if (this->pf_parts < 2 || this->pf_parts > bonsai_pf_apps::MAX_PARTS) {
            throw std::runtime_error("bonsai_npu: BONSAI_PF_PARTS must be 2.." + std::to_string(bonsai_pf_apps::MAX_PARTS));
        }
        this->profile = bonsai_env_flag("BONSAI_PROFILE", false);
        this->pf_check = bonsai_env_flag("BONSAI_PF_CHECK", false);
    }
    this->sequence = std::make_unique<bonsai_npu_sequence>(desc, bonsai_npu_sequence::kv_cache_rows(this->MAX_L));
    this->host = std::make_unique<bonsai_host_graph>(&desc, sequence.get());

    if (on_npu) {
        layer_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "layer.xclbin"));
        for (int s = 0; s < 2; s++) {
            decode_slots[s].layer = layer_app_manager->create_app();
            decode_slots[s].set_layer_rtp = layer_app_manager->create_app();
            if (!npu->is_preemption_enabled()) {
                decode_slots[s].run = layer_app_manager->create_runlist();
                decode_slots[s].run_logits = layer_app_manager->create_runlist();
            }
            decode_slots[s].L = -1;
        }
        lm_head = layer_app_manager->create_app();
    }

    const size_t rope_elems = 3 * (size_t)desc.DH;
    proj_weights.resize(desc.num_hidden_layers);
    rms_weights.resize(desc.num_hidden_layers);
    rope_rms_weights.resize(desc.num_hidden_layers);
    for (int s = 0; s < 2; s++) decode_slots[s].rope.resize(desc.num_hidden_layers);
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        proj_weights[i] = npu->create_bo_buffer<u8>(desc.proj_bytes);
        rms_weights[i] = npu->create_bo_buffer<bf16>(2 * (size_t)desc.D);
        rope_rms_weights[i] = npu->create_bo_buffer<bf16>(rope_elems);
        rope_rms_weights[i].memset((bf16)0);
        if (on_npu) {
            for (int s = 0; s < 2; s++) {
                decode_slots[s].rope[i] = npu->create_bo_buffer<bf16>(rope_elems);
                decode_slots[s].rope[i].memset((bf16)0);
            }
        }
    }
    _allocate_kv();

    x = npu->create_bo_buffer<bf16>(desc.D);
    final_rms_weight = npu->create_bo_buffer<bf16>(desc.D);
    decode_hidden = buffer<bf16>(desc.D);
    lm_head_weights = npu->create_bo_buffer<u8>(desc.lm_head_bytes);
    logits = npu->create_bo_buffer<bf16>(desc.vocab_size_padded);
    logits_valid = buffer<bf16>(logits.data(), desc.vocab_size);

    if (on_npu) {
        sequence->gen_lm_head_seq(lm_head.seq());
        lm_head_run = lm_head.create_run(logits, lm_head_weights, x, final_rms_weight);
    }
    clear_context();
}

void bonsai_npu::Impl::_allocate_kv() {
    kv_caches.resize(desc.num_hidden_layers);
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        kv_caches[i] = npu->create_bo_buffer<bf16>(sequence->kv_buffer_size);
        kv_caches[i].memset((bf16)0);
        kv_caches[i].sync_to_device();
    }
    bfp16_chunks = 0;
    kv_rows_used = 0;
}

void bonsai_npu::Impl::load_weights(Q4NX& q4nx) {
    if (q4nx.get_tensor_metadata("model.embed_tokens.q1_0").byte_size != (size_t)desc.vocab_size * desc.D / bonsai::Q1_0_GROUP * bonsai::Q1_0_GROUP_BYTES) {
        throw std::runtime_error("bonsai_npu: model.embed_tokens.q1_0 has an unexpected size");
    }
    q4nx.load_weights(embed_table, "model.embed_tokens.q1_0");

    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        desc.load_layer((int)i, q4nx, proj_weights[i], rms_weights[i], rope_rms_weights[i]);
    }
    if (q4nx.get_tensor_metadata("model.norm.weight").byte_size != (size_t)desc.D * sizeof(bf16)) {
        throw std::runtime_error("bonsai_npu: model.norm.weight is not " + std::to_string(desc.D) + " bf16 values");
    }
    {
        buffer<bf16> w;
        q4nx.load_weights(w, "model.norm.weight");
        memcpy(final_rms_weight.data(), w.data(), desc.D * sizeof(bf16));
        final_rms_weight.sync_to_device();
    }
    if (q4nx.get_tensor_metadata("lm_head.weight").byte_size != desc.lm_head_bytes) {
        throw std::runtime_error("bonsai_npu: lm_head.weight is not vocab_size padded to "
                                 + std::to_string(desc.vocab_size_padded) + " rows");
    }
    q4nx.load_weights(lm_head_weights, "lm_head.weight", 0);
    lm_head_weights.sync_to_device();
    _check_scales();

    if (on_npu) {
        _sync_slot_norms();
        _invalidate_slots();
    }
    clear_context();
}

/// @brief refuses to run a package with a Q1_0 scale that is not a normal fp16 and bf16 number: the
///        prefill matmul (Q1_SCALE_MACS=3) and the embedding take d as one bf16 value
void bonsai_npu::Impl::_check_scales() {
    const auto t0 = std::chrono::steady_clock::now();
    auto fail = [](const std::string& what, size_t bad, int64_t first) {
        throw std::runtime_error("bonsai_npu: " + what + " has " + std::to_string(bad)
                                 + " Q1_0 scales that are not normal bf16-exact fp16 numbers (first at record "
                                 + std::to_string(first) + "); this engine needs every scale to be a bf16 number."
                                 + " Re-convert the model with the current FLM_Q4NX_Converter.");
    };
    int64_t first = -1;
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        const size_t bad = bonsai::count_bad_scales(proj_weights[i].data(), desc.proj_bytes / bonsai::Q1_BLOCK_BYTES,
                                                    bonsai::Q1_BLOCK_BYTES, 2 * bonsai::Q1_ROWS, first);
        if (bad) fail("layer " + std::to_string(i) + " (block)", bad, first);
    }
    const size_t groups = (size_t)desc.vocab_size * desc.D / bonsai::Q1_0_GROUP;
    size_t bad = bonsai::count_bad_scales(embed_table.data(), groups, bonsai::Q1_0_GROUP_BYTES, 1, first);
    if (bad) fail("model.embed_tokens.q1_0 (group)", bad, first);
    bad = bonsai::count_bad_block_scales(lm_head_weights.data(), desc.vocab_size_padded, desc.D, desc.vocab_size, first);
    if (bad) fail("lm_head.weight (row)", bad, first);
    scale_check_ms = us_since(t0) / 1000.0;
    if (profile) std::fprintf(stderr, "[bonsai] scale check %.1f ms\n", scale_check_ms);
}

void bonsai_npu::Impl::embed(int id, bf16* out) {
    if (id < 0 || (uint32_t)id >= desc.vocab_size) {
        throw std::runtime_error("bonsai_npu: token id " + std::to_string(id) + " is out of range");
    }
    const size_t row_bytes = (size_t)desc.D / bonsai::Q1_0_GROUP * bonsai::Q1_0_GROUP_BYTES;
    desc.embed_row(embed_table.data() + (size_t)id * row_bytes, out);
}

/// @brief cos/sin of position @p pos into the first DH entries of every layer's rope BO
void bonsai_npu::Impl::_set_rope(int pos, std::vector<buffer<bf16>>& rope) {
    const uint32_t DH = desc.DH;
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        bf16* p = rope[i].data();
        desc.rope_row(pos, p, p + DH / 2);
        bonsai_bfp16::flush_bytes(rope[i], 0, DH * sizeof(bf16));
    }
}

void bonsai_npu::Impl::_build_slot(int slot, int L) {
    decode_slot_t& s = decode_slots[slot];
    if (s.L != L) {
        sequence->gen_layer_rtp_seq(s.set_layer_rtp.seq(), L + 1);
        sequence->gen_layer_seq(s.layer.seq(), L + 1);
        if (!npu->is_preemption_enabled()) {
            auto add_layers = [&](flm_rt::runlist& rl) {
                rl.reset();
                rl.add(s.set_layer_rtp.create_run());
                for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
                    rl.add(s.layer.create_run(x, proj_weights[i], rms_weights[i], s.rope[i], kv_caches[i]));
                }
            };
            add_layers(s.run);
            add_layers(s.run_logits);
            s.run_logits.add(lm_head.create_run(logits, lm_head_weights, x, final_rms_weight));
        }
        _set_rope(L, s.rope);
        s.L = L;
    }
    active_slot = slot;
    set_context_length(L);
}

int bonsai_npu::Impl::_select_slot(int L) {
    int slot = active_slot;
    if (decode_slots[slot].L != L && decode_slots[slot ^ 1].L == L) slot ^= 1;
    _build_slot(slot, L);
    return slot;
}

void bonsai_npu::Impl::_invalidate_slots() {
    decode_slots[0].L = -1;
    decode_slots[1].L = -1;
}

/// @brief q_norm / k_norm sit after cos | sin in the rope BO, so each slot keeps its own copy
void bonsai_npu::Impl::_sync_slot_norms() {
    const size_t bytes = 3 * (size_t)desc.DH * sizeof(bf16);
    for (int s = 0; s < 2; s++) {
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
            memcpy(decode_slots[s].rope[i].data(), rope_rms_weights[i].data(), bytes);
            decode_slots[s].rope[i].sync_to_device();
        }
    }
}

void bonsai_npu::Impl::set_context_length(int L) {
    current_context_length = L;
    kv_rows_used = std::max(kv_rows_used, L);
}

buffer<bf16> bonsai_npu::Impl::forward(int ids, bool need_logits) {
    if ((uint32_t)current_context_length + 1 > MAX_L) {
        throw std::runtime_error("This model only supports a " + std::to_string(MAX_L) + " token context");
    }
    return on_npu ? _forward_npu(ids, need_logits) : _forward_host(ids, need_logits);
}

buffer<bf16> bonsai_npu::Impl::_forward_npu(int ids, bool need_logits) {
    const auto t0 = std::chrono::steady_clock::now();
    _update_bfp16(current_context_length);
    const int slot = _select_slot(current_context_length);
    decode_slot_t& s = decode_slots[slot];
    const int next_L = current_context_length + 1;
    const bool lm_in_runlist = need_logits && !npu->is_preemption_enabled();

    embed(ids, x.data());
    x.sync_to_device();
    const double before = us_since(t0);
    const auto t1 = std::chrono::steady_clock::now();

    bool next_ready = false;
    if (!npu->is_preemption_enabled()) {
        flm_rt::runlist& rl = lm_in_runlist ? s.run_logits : s.run;
        rl.execute();
        _build_slot(slot ^ 1, next_L);
        next_ready = true;
        flm::npu::wait_for_completion(rl, lm_in_runlist ? "bonsai decode+lm_head" : "bonsai decode");
    } else {
        s.set_layer_rtp();
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
            s.layer(x, proj_weights[i], rms_weights[i], s.rope[i], kv_caches[i]);
        }
    }
    const double wait = us_since(t1);
    const auto t2 = std::chrono::steady_clock::now();

    _update_bfp16(next_L);
    if (need_logits && !lm_in_runlist) {
        _run_lm_head();
    }
    if (!next_ready) _build_slot(slot ^ 1, next_L);
    if (need_logits) logits.sync_from_device();

    prof_before_us += before;
    prof_wait_us += wait;
    prof_after_us += us_since(t2);
    prof_tokens++;
    return logits_valid;
}

buffer<bf16> bonsai_npu::Impl::_forward_host(int ids, bool need_logits) {
    embed(ids, decode_hidden.data());
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        host->layer(decode_hidden.data(), 1, current_context_length, proj_weights[i].data(), rms_weights[i].data(),
                    rope_rms_weights[i].data(), kv_caches[i]);
    }
    set_context_length(current_context_length + 1);
    _update_bfp16(current_context_length);
    if (need_logits) get_logits(decode_hidden.data());
    return logits_valid;
}

/// @note Prompt-prefix reuse is the UI's job (checkpoint / restore): every call runs all of @p ids
buffer<bf16> bonsai_npu::Impl::prefill(std::vector<int>& ids) {
    if (ids.empty()) return logits_valid;
    if ((size_t)current_context_length + ids.size() > (size_t)MAX_L) {
        throw std::runtime_error("This model only supports a " + std::to_string(MAX_L) + " token context: "
                                 + std::to_string(current_context_length) + " already cached + "
                                 + std::to_string(ids.size()) + " requested exceeds it");
    }
    return _prefill_uses_npu() ? _prefill_npu(ids) : _prefill_host(ids);
}

buffer<bf16> bonsai_npu::Impl::_prefill_host(std::vector<int>& ids) {
    const size_t total = ids.size();
    std::vector<bf16> hidden;
    for (size_t start = 0; start < total; start += BONSAI_PREFILL_PIECE) {
        const int L = (int)std::min(total - start, (size_t)BONSAI_PREFILL_PIECE);
        hidden.resize((size_t)L * desc.D);
        for (int l = 0; l < L; l++) embed(ids[start + l], hidden.data() + (size_t)l * desc.D);
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
            host->layer(hidden.data(), L, current_context_length, proj_weights[i].data(), rms_weights[i].data(),
                        rope_rms_weights[i].data(), kv_caches[i]);
        }
        set_context_length(current_context_length + L);
        _update_bfp16(current_context_length);
    }
    const int last = (int)((total - 1) % BONSAI_PREFILL_PIECE);
    return get_logits(hidden.data() + (size_t)last * desc.D);
}

/// @note A run whose wait failed or timed out is given up (flm::npu::release_failed_run: freeing a run that is still
///       in flight aborts the process on XRT 2.25), and the next call gets a new one
void bonsai_npu::Impl::_run_lm_head() {
    lm_head_run.start();
    ert_cmd_state st = ERT_CMD_STATE_COMPLETED;
    try {
        st = lm_head_run.wait();
    } catch (...) {
        flm::npu::release_failed_run(lm_head_run);
        lm_head_run = lm_head.create_run(logits, lm_head_weights, x, final_rms_weight);
        throw;
    }
    if (st != ERT_CMD_STATE_COMPLETED) {
        flm::npu::release_failed_run(lm_head_run);
        lm_head_run = lm_head.create_run(logits, lm_head_weights, x, final_rms_weight);
    }
    flm::npu::require_completed_ert_state(flm::npu::to_ert_cmd_state(st), "bonsai lm_head");
}

/// @brief final norm + lm_head of one hidden row; the pad rows of the lm_head give logits of 0
buffer<bf16> bonsai_npu::Impl::get_logits(const bf16* hidden) {
    if (on_npu) {
        if (hidden != x.data()) memcpy(x.data(), hidden, desc.D * sizeof(bf16));
        x.sync_to_device();
        _run_lm_head();
        logits.sync_from_device();
        return logits_valid;
    }
    bonsai_cpu::rms_norm_row(x.data(), hidden, final_rms_weight.data(), (int)desc.D, desc.rms_norm_eps);
    bonsai_cpu::q1_matmul(logits.data(), desc.vocab_size_padded, lm_head_weights.data(), x.data(), 1, (int)desc.D,
                          (int)desc.vocab_size_padded);
    return logits_valid;
}

void bonsai_npu::Impl::_check_kv_index(int layer_idx, int idx) const {
    if (layer_idx < 0 || (uint32_t)layer_idx >= desc.num_hidden_layers) {
        throw std::runtime_error("bonsai_npu: KV cache layer " + std::to_string(layer_idx) + " is out of range");
    }
    if (idx < 0 || (uint32_t)idx >= sequence->MAX_L) {
        throw std::runtime_error("bonsai_npu: KV cache row " + std::to_string(idx) + " is out of range");
    }
}

buffer<bf16> bonsai_npu::Impl::get_k_cache(int layer_idx, int idx) {
    _check_kv_index(layer_idx, idx);
    buffer<bf16>& cache = kv_caches[layer_idx];
    const size_t row = sequence->quadrant_row();
    buffer<bf16> out(desc.DK);
    const size_t quad[2] = {sequence->K03_offset, sequence->K47_offset};
    for (int c = 0; c < 2; c++) {
        const size_t off = quad[c] + (size_t)idx * row;
        bonsai_bfp16::invalidate_bytes(cache, off * sizeof(bf16), row * sizeof(bf16));
        memcpy(out.data() + c * row, cache.data() + off, row * sizeof(bf16));
    }
    return out;
}

buffer<bf16> bonsai_npu::Impl::get_v_cache(int layer_idx, int idx) {
    _check_kv_index(layer_idx, idx);
    buffer<bf16>& cache = kv_caches[layer_idx];
    const size_t row = sequence->quadrant_row();
    buffer<bf16> out(desc.DV);
    const size_t quad[2] = {sequence->V03_offset, sequence->V47_offset};
    for (int c = 0; c < 2; c++) {
        const size_t off = quad[c] + (size_t)idx * row;
        bonsai_bfp16::invalidate_bytes(cache, off * sizeof(bf16), row * sizeof(bf16));
        memcpy(out.data() + c * row, cache.data() + off, row * sizeof(bf16));
    }
    return out;
}

int bonsai_npu::Impl::checkpoint() {
    header_print_r("FLM", "Creating checkpoint at context length " + std::to_string(current_context_length));
    is_checkpoint_valid = true;
    checkpoint_context_length = current_context_length;
    return current_context_length;
}

int bonsai_npu::Impl::restore() {
    if (!is_checkpoint_valid) {
        header_print_r("FLM", "No valid checkpoint to restore");
        return -1;
    }
    header_print_r("FLM", "Restoring checkpoint at context length " + std::to_string(checkpoint_context_length));
    _zero_stale_kv(checkpoint_context_length);
    set_context_length(checkpoint_context_length);
    bfp16_chunks = std::min(bfp16_chunks, current_context_length / bonsai_bfp16::CHUNK_KEYS);
    return current_context_length;
}

/// @note The decode attention reads the whole 16-key bf16 tail chunk, so rows an earlier, longer
///       turn left behind are zeroed (same reason as hunyuan_npu's HY_ZERO_STALE_KV)
void bonsai_npu::Impl::_zero_stale_kv(int first) {
    if (first >= kv_rows_used) return;
    const size_t row = sequence->quadrant_row();
    const size_t begin = (size_t)first * row;
    const size_t count = (size_t)(kv_rows_used - first) * row;
    const size_t quad[4] = {sequence->K03_offset, sequence->K47_offset, sequence->V03_offset, sequence->V47_offset};
    for (auto& cache : kv_caches) {
        for (int q = 0; q < 4; q++) {
            memset(cache.data() + quad[q] + begin, 0, count * sizeof(bf16));
            bonsai_bfp16::flush_bytes(cache, (quad[q] + begin) * sizeof(bf16), count * sizeof(bf16));
        }
    }
    kv_rows_used = first;
}

void bonsai_npu::Impl::clear_context() {
    _zero_stale_kv(0);
    bfp16_chunks = 0;
    kv_rows_used = 0;
    set_context_length(0);
}

/// @note Grows only. The quadrants move (each starts at a new fraction of the larger BO), so the
///       bf16 rows are copied over and the bfp16 copy is rebuilt.
void bonsai_npu::Impl::update_max_length(uint32_t new_max) {
    if (new_max <= MAX_L) return;
    MAX_L = new_max;
    const size_t row = sequence->quadrant_row();
    const size_t rows_used = (size_t)kv_rows_used;
    const size_t old_quad[4] = {sequence->K03_offset, sequence->K47_offset, sequence->V03_offset, sequence->V47_offset};
    sequence->set_max_length(bonsai_npu_sequence::kv_cache_rows(MAX_L));
    const size_t new_quad[4] = {sequence->K03_offset, sequence->K47_offset, sequence->V03_offset, sequence->V47_offset};
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        buffer<bf16>& old_cache = kv_caches[i];
        buffer<bf16> fresh = npu->create_bo_buffer<bf16>(sequence->kv_buffer_size);
        fresh.memset((bf16)0);
        for (int q = 0; q < 4; q++) {
            bonsai_bfp16::invalidate_bytes(old_cache, old_quad[q] * sizeof(bf16), rows_used * row * sizeof(bf16));
            memcpy(fresh.data() + new_quad[q], old_cache.data() + old_quad[q], rows_used * row * sizeof(bf16));
        }
        fresh.sync_to_device();
        kv_caches[i] = std::move(fresh);
    }
    if (on_npu) _invalidate_slots();
    if (pf) {
        pf->ovl.invalidate_attn();
        pf->plain.invalidate_attn();
    }
    bfp16_chunks = 0;
    _update_bfp16(current_context_length);
    is_checkpoint_valid = false;
}

void bonsai_npu::Impl::_update_bfp16(int context_len) {
    const int target = context_len / bonsai_bfp16::CHUNK_KEYS;
    const int first = bfp16_chunks;
    if (target <= first) return;
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) _update_bfp16_layer(i, first, target);
    bfp16_chunks = target;
}

/// @note Reads rows the array may have written, so it invalidates exactly those rows first, and
///       flushes exactly the bytes it writes. A chunk of one column is its heads' 2304 B tiles.
void bonsai_npu::Impl::_update_bfp16_layer(uint32_t layer_idx, int first, int target) {
    using namespace bonsai_bfp16;
    const int heads = (int)sequence->heads_per_column();
    const size_t row = sequence->quadrant_row();
    const size_t k_quad[2] = {sequence->K03_offset, sequence->K47_offset};
    const size_t v_quad[2] = {sequence->V03_offset, sequence->V47_offset};
    const size_t kb[2] = {sequence->Kb03_offset * sizeof(bf16), sequence->Kb47_offset * sizeof(bf16)};
    const size_t vb[2] = {sequence->Vb03_offset * sizeof(bf16), sequence->Vb47_offset * sizeof(bf16)};
    const size_t rows_bytes = (size_t)(target - first) * CHUNK_KEYS * row * sizeof(bf16);
    const size_t chunk_bytes = (size_t)heads * HEAD_CHUNK_BYTES;

    buffer<bf16>& cache = kv_caches[layer_idx];
    u8* bytes = reinterpret_cast<u8*>(cache.data());
    for (int col = 0; col < 2; col++) {
        invalidate_bytes(cache, (k_quad[col] + (size_t)first * CHUNK_KEYS * row) * sizeof(bf16), rows_bytes);
        invalidate_bytes(cache, (v_quad[col] + (size_t)first * CHUNK_KEYS * row) * sizeof(bf16), rows_bytes);
    }
    const int64_t jobs = (int64_t)(target - first) * 2 * heads;
    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static) if (jobs > 64)
    for (int64_t j = 0; j < jobs; j++) {
        const int c = first + (int)(j / (2 * heads));
        const int col = (int)(j / heads % 2);
        const int h = (int)(j % heads);
        const bf16* k_rows = cache.data() + k_quad[col] + (size_t)c * CHUNK_KEYS * row + (size_t)h * desc.DH;
        const bf16* v_rows = cache.data() + v_quad[col] + (size_t)c * CHUNK_KEYS * row + (size_t)h * desc.DH;
        const size_t slot = ((size_t)c * heads + h) * HEAD_CHUNK_BYTES;
        _bfp16_rne_tile_group(bytes + kb[col] + slot, k_rows, (int)desc.DH, (int)row);
        _bfp16_rne_vt_tile_group(bytes + vb[col] + slot, v_rows, (int)desc.DH, (int)row);
    }
    for (int col = 0; col < 2; col++) {
        flush_bytes(cache, kb[col] + (size_t)first * chunk_bytes, (size_t)(target - first) * chunk_bytes);
        flush_bytes(cache, vb[col] + (size_t)first * chunk_bytes, (size_t)(target - first) * chunk_bytes);
    }
}

bonsai_npu::Impl::~Impl() = default;

// ===============================================
// Externals for bonsai_npu
// ===============================================
bonsai_npu::bonsai_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L) {
    _impl = new Impl(config, npu_instance, MAX_L);
}

bonsai_npu::~bonsai_npu() { delete _impl; }

buffer<bf16> bonsai_npu::forward(int ids) { return _impl->forward(ids); }

buffer<bf16> bonsai_npu::prefill(std::vector<int>& ids, void* payload) {
    (void)payload;
    try {
        return _impl->prefill(ids);
    } catch (const std::runtime_error& e) {
        header_print("FLM", e.what());
        throw;
    }
}

void bonsai_npu::set_context_length(int L) {
    (void)L;
    std::cout << "Setting context length is not supported for bonsai_npu!" << std::endl;
}

void bonsai_npu::load_weights(Q4NX& q4nx) { _impl->load_weights(q4nx); }
void bonsai_npu::update_max_length(uint32_t MAX_L) { _impl->update_max_length(MAX_L); }
void bonsai_npu::clear_context() { _impl->clear_context(); }
buffer<bf16> bonsai_npu::get_k_cache(int layer_idx, int idx) { return _impl->get_k_cache(layer_idx, idx); }
buffer<bf16> bonsai_npu::get_v_cache(int layer_idx, int idx) { return _impl->get_v_cache(layer_idx, idx); }
int bonsai_npu::get_current_context_length() { return _impl->current_context_length; }
int bonsai_npu::checkpoint() { return _impl->checkpoint(); }
int bonsai_npu::restore() { return _impl->restore(); }
bool bonsai_npu::decode_on_npu() const { return _impl->on_npu; }

void bonsai_npu::decode_profile(double& before_us, double& wait_us, double& after_us, long& tokens) const {
    before_us = _impl->prof_before_us;
    wait_us = _impl->prof_wait_us;
    after_us = _impl->prof_after_us;
    tokens = _impl->prof_tokens;
}

void bonsai_npu::reset_decode_profile() {
    _impl->prof_before_us = 0.0;
    _impl->prof_wait_us = 0.0;
    _impl->prof_after_us = 0.0;
    _impl->prof_tokens = 0;
}
