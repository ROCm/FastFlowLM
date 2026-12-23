// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_npu.cpp
/// \brief muse_glimmer_npu: Muse-Glimmer-1.5-30B (text)
/// \note See muse_glimmer_npu_detail.hpp for what one token runs.
#include <omp.h>
#include <chrono>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include "muse_glimmer_npu_detail.hpp"
#include "muse_glimmer_vision_npu.hpp"
#include "npu_utils/runtime_wait.hpp"

namespace {
// MUSE_TIME_HOST=1: print where each token's host time goes, in microseconds
const bool time_host = std::getenv("MUSE_TIME_HOST") != nullptr;
using host_clock = std::chrono::steady_clock;
long us_between(host_clock::time_point a, host_clock::time_point b) {
    return (long)std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
}
}  // namespace

muse_glimmer_npu::Impl::Impl(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L)
    : config(config), npu(npu_instance) {
    current_context_length = 0;
    checkpoint_context_length = 0;
    is_checkpoint_valid = false;
    desc.build(config);
    host_only = npu == nullptr || std::getenv("MUSE_HOST") != nullptr;
    pctx = std::make_unique<muse_glimmer_prefill_context>(desc);
    this->MAX_L = _normalize_max_length(MAX_L > 0 ? (uint32_t)MAX_L : 0);

    if (!host_only) {
        // one decode bitstream: every layer runs layer.xclbin, the sliding-window
        // layers and the full-attention ones through two apps (two sequences)
        const std::string xclbin_dir = utils::path_join(config.exec_path, "xclbins", config.model_name);
        layer_app_manager = npu->register_xclbin(utils::path_join(xclbin_dir, "layer.xclbin"));
        layer_swa = layer_app_manager->create_app();
        layer_full = layer_app_manager->create_app();
        layer_runlist = layer_app_manager->create_runlist();
        sequence = std::make_unique<muse_glimmer_npu_sequence>(desc, this->MAX_L);
        // final norm + lm_head on the NPU (lm_head.xclbin, its own hw context);
        // without it, or with MUSE_LMHEAD_HOST set, the lm_head runs on the host
        const std::string lm_head_xclbin = utils::path_join(xclbin_dir, "lm_head.xclbin");
        if (std::filesystem::exists(lm_head_xclbin) && std::getenv("MUSE_LMHEAD_HOST") == nullptr) {
            lm_head_app_manager = npu->register_xclbin(lm_head_xclbin);
            lm_head_app = lm_head_app_manager->create_app();
            npu_lm_head = true;
        } else {
            header_print("WARNING", "muse_glimmer_npu: lm_head on the host");
        }
        // the prefill's dequant_mm / attention on the NPU (one xclbin, see
        // muse_glimmer_prefill_overlay.hpp); without it the prefill runs on the host
        const std::string overlay_xclbin = utils::path_join(xclbin_dir, "prefill_overlay.xclbin");
        if (std::filesystem::exists(overlay_xclbin)) {
            pctx->set_overlay(std::make_unique<muse_glimmer_prefill_overlay>(npu, overlay_xclbin, desc));
            // the prefill matmuls on the acc16 unit (SHARE preferred, with switched attention when available)
            const std::string acc16s_xclbin = utils::path_join(xclbin_dir, "mm_acc16s.xclbin");
            const std::string acc16_xclbin = utils::path_join(xclbin_dir, "mm_acc16.xclbin");
            if (std::getenv("MUSE_NO_ACC16") == nullptr) {
                const bool want_share = std::getenv("MUSE_NO_ACC16_SHARE") == nullptr && std::filesystem::exists(acc16s_xclbin);
                if (want_share) {
                    pctx->set_acc16(std::make_unique<muse_glimmer_acc16>(npu, acc16s_xclbin, desc, true, xclbin_dir));
                } else if (std::filesystem::exists(acc16_xclbin)) {
                    pctx->set_acc16(std::make_unique<muse_glimmer_acc16>(npu, acc16_xclbin, desc, false, xclbin_dir));
                }
            }
        } else {
            header_print("WARNING", "muse_glimmer_npu: no " << overlay_xclbin << ", prefill on the host");
        }
    }

    // ---- per-layer buffers; sizes come from desc only ----
    const uint32_t N = desc.num_hidden_layers;
    const muse_glimmer_layer_def& W = desc.layer;
    proj_weights.resize(N);
    rms_weights.resize(N);
    rope_rms_weights.resize(N);
    kv_caches.resize(N);
    const size_t kv_elems = desc.get_kv_cache_alloc_elems(this->MAX_L);
    for (uint32_t l = 0; l < N; l++) {
        proj_weights[l] = _alloc<u8>(W.proj_bytes);
        rms_weights[l] = _alloc<bf16>(W.rms_bytes / sizeof(bf16));
        rope_rms_weights[l] = _alloc<bf16>(desc.get_rope_rms_elems());
        // Zeroed once here: the attentions read whole chunks, so rows past L are read
        // (and masked) and only have to be finite. Rows a token has written stay
        // finite, and set_context_length zeroes them again when the context shrinks.
        kv_caches[l] = _alloc<bf16>(kv_elems);
        kv_caches[l].memset((bf16)0.0f);
        if (kv_caches[l].has_bo()) kv_caches[l].sync_to_device();
    }
    if (!host_only) {
        x = _alloc<bf16>(desc.D);
        x.memset((bf16)0.0f);
    }
    final_norm.resize(desc.D);
    if (npu_lm_head) {
        // the lm_head's buffers live in its own hw context (as flint_npu does): the two
        // contexts share none, the hidden state is copied into lm_x
        lm_x = lm_head_app.create_bo_buffer<bf16>(2 * desc.D);
        lm_x.memset((bf16)0.0f);
        lm_head_weights = lm_head_app.create_bo_buffer<u8>(desc.get_lm_head_w_size());
        logits = lm_head_app.create_bo_buffer<bf16>(desc.vocab_size_padded);
        // lm_head's arguments never change: one sequence and one run for every token
        sequence->gen_lm_head_seq(lm_head_app.seq());
        lm_head_run = lm_head_app.create_run(logits, lm_head_weights, lm_x);
    } else {
        lm_head_weights = _alloc<u8>(desc.get_lm_head_w_size());
        logits = _alloc<bf16>(desc.vocab_size_padded);
    }
    // the soft capped logits: host memory of their own, never the lm_head's output BO
    logits_valid = buffer<bf16>(desc.vocab_size);
    embedding = std::make_unique<Embedding>(desc.vocab_size, desc.D);

    LOG_VERBOSE(1, "muse_glimmer_npu: " << (host_only ? "host only, " : "") << "MAX_L " << this->MAX_L << ", KV cache "
                << (kv_elems * sizeof(bf16) * N >> 20) << " MB, weights " << ((W.proj_bytes + W.rms_bytes) * N >> 20) << " MB");
}

template <class T>
buffer<T> muse_glimmer_npu::Impl::_alloc(size_t n) {
    if (host_only) return buffer<T>(n);
    // every BO of the engine lives in layer.xclbin's hw context
    return layer_swa.create_bo_buffer<T>(n);
}

uint32_t muse_glimmer_npu::Impl::_normalize_max_length(uint32_t requested) {
    uint32_t L = std::max<uint32_t>(requested, 4096);
    // a power of two is also a whole number of 16-token KV chunks
    uint32_t pow2 = 1;
    while (pow2 < L) pow2 <<= 1;
    if (pow2 > muse_glimmer_desc::MAX_CONTEXT) {
        header_print("WARNING", "muse_glimmer_npu: context " << requested << " capped at " << muse_glimmer_desc::MAX_CONTEXT);
        pow2 = muse_glimmer_desc::MAX_CONTEXT;
    }
    return pow2;
}

void muse_glimmer_npu::Impl::load_weights(Q4NX& q4nx) {
    const host_clock::time_point t0 = host_clock::now();
    embedding->init_weights(&q4nx, "model.embed_tokens");
    for (uint32_t l = 0; l < desc.num_hidden_layers; l++) {
        desc.load_layer(l, q4nx, proj_weights[l], rms_weights[l], rope_rms_weights[l]);
        for (bytes* b : {(bytes*)&proj_weights[l], (bytes*)&rms_weights[l], (bytes*)&rope_rms_weights[l]}) {
            if (b->has_bo()) b->sync_to_device();
        }
    }
    desc.load_final_norm(q4nx, final_norm.data());
    desc.load_lm_head(q4nx, lm_head_weights, npu_lm_head);
    if (lm_head_weights.has_bo()) lm_head_weights.sync_to_device();
    if (npu_lm_head) {
        memcpy(lm_x.data() + desc.D, final_norm.data(), desc.D * sizeof(bf16));
        lm_x.sync_to_device();
    }

    // the vision tower: vision_weight.q4nx beside model.q4nx (MUSE_VISION=0 leaves it out); its NPU half is set up
    // on the first image
    vision.reset();
    vision_npu_tried = false;
    const char* vis = std::getenv("MUSE_VISION");
    const std::string vq = utils::path_join(config.model_path, "vision_weight.q4nx");
    if ((!vis || std::strcmp(vis, "0") != 0) && std::filesystem::exists(vq)) {
        vision = std::make_unique<muse_vision::tower>();
        vision->load(vq);
    }

    // the prefill's buffers and threads now, not in the first prompt's time to first token
    pctx->prewarm(std::min<int>(PREFILL_CHUNK, (int)MAX_L));
    // the DFlash2 drafter of a -dflash2 model (draft_model_path), and its verify
    spec.reset();
    spec_load(q4nx);
    if (time_host) std::cout << "[muse time] load " << us_between(t0, host_clock::now()) / 1000 << " ms" << std::endl;
    clear_context();
}

/// L = tokens already in the cache. Rows at or past the context are zero: the
/// attentions read whole rounds past the last real key, so a shrinking context
/// (a clear, a restore, a state written back) zeroes what was written above it.
void muse_glimmer_npu::Impl::set_context_length(int L) {
    current_context_length = L;
    const size_t want = (size_t)std::max(L, 0);
    if (want < dirty_rows) {
        std::vector<muse_kv_ref> refs = kv_refs();
        kv_rows_zero(refs, kv_layout(), want, dirty_rows);
    }
    dirty_rows = want;
    if (spec) spec->ctx_stale = false;   // the decode sequence is the context length's again
    if (!host_only) _prepare_decode();
}

/// The sequences depend on L, and a run holds its sequence's kernel object, so both
/// are rebuilt for every token (the first create_run after a sequence change also
/// assembles its ELF). A full cache has no next call to prepare: that call would
/// write row L, past the cache; forward() / prefill() refuse to run then.
void muse_glimmer_npu::Impl::_prepare_decode() {
    const int L = current_context_length;
    if (L >= (int)MAX_L) return;
    const host_clock::time_point t0 = host_clock::now();
    sequence->gen_layer_seq(layer_swa.seq(), L + 1, desc.sliding_window);
    sequence->gen_layer_seq(layer_full.seq(), L + 1, MAX_L);
    const host_clock::time_point t1 = host_clock::now();
    layer_runlist.reset();
    for (uint32_t l = 0; l < desc.num_hidden_layers; l++) {
        layer_runlist.add(_layer_app(l).create_run(x, proj_weights[l], rms_weights[l], rope_rms_weights[l], kv_caches[l]));
    }
    const host_clock::time_point t2 = host_clock::now();
    _set_rope(L);
    if (time_host) {
        std::cout << "[muse time] L " << L << ": sequences " << us_between(t0, t1) << " us, runs (+ ELF) "
                  << us_between(t1, t2) << " us, rope " << us_between(t2, host_clock::now()) << " us" << std::endl;
    }
}

/// NEOX cos / sin of the token at `pos`, from a double angle. Every RoPE layer has
/// its own buffer (a run binds its own BOs and q_norm / k_norm differ per layer); a
/// NoPE layer keeps the cos 1, sin 0 that load_layer wrote.
void muse_glimmer_npu::Impl::_set_rope(int pos) {
    const uint32_t half = desc.RoPE_DIM / 2;
    std::vector<bf16> cos_sin(desc.RoPE_DIM);
    for (uint32_t i = 0; i < half; i++) {
        const double angle = (double)desc.inv_freq[i] * (double)pos;
        cos_sin[i] = (bf16)(float)std::cos(angle);
        cos_sin[i + half] = (bf16)(float)std::sin(angle);
    }
    for (uint32_t l = 0; l < desc.num_hidden_layers; l++) {
        if (!desc.has_rope(l)) continue;
        memcpy(rope_rms_weights[l].data(), cos_sin.data(), desc.RoPE_DIM * sizeof(bf16));
        rope_rms_weights[l].sync_to_device();
    }
}

std::vector<muse_glimmer_layer_buffers> muse_glimmer_npu::Impl::_layer_buffers() {
    std::vector<muse_glimmer_layer_buffers> layers(desc.num_hidden_layers);
    for (uint32_t l = 0; l < desc.num_hidden_layers; l++) {
        layers[l] = {&proj_weights[l], &rms_weights[l], &rope_rms_weights[l], &kv_caches[l]};
    }
    return layers;
}

void muse_glimmer_npu::Impl::_run_tokens(const int* ids, int n) {
    const int D = desc.D;
    hidden.resize((size_t)n * D);
    // h0 = rms_norm(embedding), no weight; a placeholder takes the prompt's next tower row instead of its embedding
    const size_t n_image = image_rows.size() / D, n_video = video_rows.size() / D;
    for (int i = 0; i < n; i++) {
        const bf16* src = embedding->w.data() + (size_t)ids[i] * D;
        if (ids[i] == muse_vision::IMAGE_TOKEN_ID && image_next < n_image) {
            src = reinterpret_cast<const bf16*>(image_rows.data() + image_next++ * D);
        } else if (ids[i] == muse_vision::VIDEO_TOKEN_ID && video_next < n_video) {
            src = reinterpret_cast<const bf16*>(video_rows.data() + video_next++ * D);
        }
        muse_cpu::rms_norm_row(hidden.data() + (size_t)i * D, src, nullptr, D, desc.rms_norm_eps);
    }
    std::vector<muse_glimmer_layer_buffers> layers = _layer_buffers();
    // the drafter's taps: the tapped layers' output rows
    if (spec) {
        pctx->on_layer = [this](int layer, const bf16* hs, int L_in, int pos0) {
            if (spec_tapped(layer)) spec_taps(layer, hs, L_in, pos0);
        };
    } else {
        pctx->on_layer = nullptr;
    }
    pctx->forward(hidden.data(), n, current_context_length, layers, MAX_L);
    current_context_length += n;
}

void muse_glimmer_npu::Impl::_lm_head_start(const bf16* h) {
    const int D = desc.D;
    if (npu_lm_head) {
        // lm_x = [h | final norm (since load_weights)]
        memcpy(lm_x.data(), h, D * sizeof(bf16));
        lm_x.sync_to_device();
        lm_head_run.start();
    } else {
        std::vector<bf16> xn(D);
        muse_cpu::rms_norm_row(xn.data(), h, final_norm.data(), D, desc.rms_norm_eps);
        muse_cpu::q4k_matrix m;
        m.base = lm_head_weights.data();
        m.K = D;
        m.N = desc.vocab_size_padded;
        muse_cpu::dequant_mm(logits.data(), m, xn.data(), 1);
    }
}

void muse_glimmer_npu::Impl::_lm_head_finish() {
    if (npu_lm_head) {
        flm::npu::wait_for_completion(lm_head_run, "muse_glimmer lm_head");
        logits.sync_from_device();
    }
    // logits_valid = cap * tanh(z * output_multiplier / cap). Not in place: logits is the
    // lm_head's output BO, and a line the host dirtied there can be written back over
    // the NPU's next logits (the previous token wins the argmax again, at random)
    const float cap = desc.logit_softcap, mult = desc.output_multiplier;
    const bf16* z = logits.data();
    bf16* out = logits_valid.data();
    for (uint32_t i = 0; i < desc.vocab_size; i++) {
        const float v = (float)z[i] * mult;
        out[i] = (bf16)(cap > 0.0f ? cap * std::tanh(v / cap) : v);
    }
}

buffer<bf16> muse_glimmer_npu::Impl::forward(int id) {
    if (current_context_length >= (int)MAX_L) {
        throw std::runtime_error("muse_glimmer_npu: the KV cache is full (" + std::to_string(MAX_L) + " tokens)");
    }
    // one token without taps: the drafter restarts at the next cycle's anchor
    spec_settle();
    spec_forget(current_context_length + 1, false);
    const host_clock::time_point t0 = host_clock::now();
    const bf16* h;
    if (host_only) {
        _run_tokens(&id, 1);
        h = hidden.data();
    }
    else {
        _run_layers_npu(id);
        h = x.data();
    }
    const host_clock::time_point t1 = host_clock::now();
    _lm_head_start(h);
    const host_clock::time_point t2 = host_clock::now();
    // (NPU) the next token's sequences and runs, while the lm_head runs
    set_context_length(current_context_length);
    const host_clock::time_point t3 = host_clock::now();
    _lm_head_finish();
    if (time_host) {
        std::cout << "[muse time] layers " << us_between(t0, t1) << " us, lm_head start " << us_between(t1, t2)
                  << " us, next token prep " << us_between(t2, t3) << " us, lm_head wait + cap "
                  << us_between(t3, host_clock::now()) << " us" << std::endl;
    }
    return logits_valid;
}

void muse_glimmer_npu::Impl::_run_layers_npu(int id) {
    const int D = desc.D;
    // h0 = rms_norm(embedding), no weight
    muse_cpu::rms_norm_row(x.data(), embedding->w.data() + (size_t)id * D, nullptr, D, desc.rms_norm_eps);
    x.sync_to_device();
    layer_runlist.execute();
    flm::npu::wait_for_completion(layer_runlist, "muse_glimmer layer runlist");
    x.sync_from_device();
    current_context_length += 1;
}

/// Chunks of PREFILL_CHUNK tokens through all layers at once, writing the decode
/// KV cache; a later chunk attends to the earlier ones through it, like a new turn.
buffer<bf16> muse_glimmer_npu::Impl::prefill(std::vector<int>& ids, void* payload) {
    if (ids.empty()) {
        throw std::runtime_error("muse_glimmer_npu: empty prefill");
    }
    if (current_context_length + ids.size() > MAX_L) {
        throw std::runtime_error("muse_glimmer_npu: prompt of " + std::to_string(ids.size()) + " tokens does not fit the KV cache ("
                                 + std::to_string(current_context_length) + " of " + std::to_string(MAX_L) + " used)");
    }
    spec_settle(false);   // the decode sequence is rebuilt at the end
    // the tower rows of the payload's images / videos, used by _run_tokens across the chunks
    image_rows.clear();
    video_rows.clear();
    image_next = video_next = 0;
    if (payload) _encode_vision(*static_cast<const muse_glimmer_payload_t*>(payload), ids);
    const int total = (int)ids.size();
    int last_rows = 0;
    for (int c0 = 0, n = 0; c0 < total; c0 += n) {
        n = std::min(PREFILL_CHUNK, total - c0);
        _run_tokens(ids.data() + c0, n);
        last_rows = n;
    }
    image_rows = {};
    video_rows = {};
    image_next = video_next = 0;
    _lm_head_start(hidden.data() + (size_t)(last_rows - 1) * desc.D);
    set_context_length(current_context_length);
    _lm_head_finish();
    return logits_valid;
}

buffer<bf16> muse_glimmer_npu::Impl::_gather_kv_row(int layer_idx, int kv, int idx) {
    assert(idx >= 0 && idx < (int)MAX_L);
    spec_settle(false);
    if (kv_caches[layer_idx].has_bo()) kv_caches[layer_idx].sync_from_device();
    const size_t col_row = desc.kv_col_row();
    buffer<bf16> row(muse_glimmer_desc::ATTN_COLS * col_row);
    for (int col = 0; col < muse_glimmer_desc::ATTN_COLS; col++) {
        const bf16* src = kv_caches[layer_idx].data() + desc.kv_block_offset(col, kv, MAX_L) + (size_t)idx * col_row;
        memcpy(row.data() + col * col_row, src, col_row * sizeof(bf16));
    }
    return row;
}

buffer<bf16> muse_glimmer_npu::Impl::get_k_cache(int layer_idx, int idx) { return _gather_kv_row(layer_idx, 0, idx); }
buffer<bf16> muse_glimmer_npu::Impl::get_v_cache(int layer_idx, int idx) { return _gather_kv_row(layer_idx, 1, idx); }

/// Every layer is attention and a later token only writes rows at or past its own
/// position, so a checkpoint is just the context length.
int muse_glimmer_npu::Impl::checkpoint() {
    checkpoint_context_length = current_context_length;
    is_checkpoint_valid = true;
    return current_context_length;
}

int muse_glimmer_npu::Impl::restore() {
    if (!is_checkpoint_valid) {
        header_print_r("FLM", "No valid checkpoint to restore");
        return -1;
    }
    spec_settle(false);
    set_context_length(checkpoint_context_length);
    spec_forget(current_context_length, true);
    return current_context_length;
}

/// The state is only K/V rows (kv_rows_state.hpp). "striped" there is four planes
/// of one row each per position, stride DK/2: our [K c0][K c1][V c0][V c1], as
/// ATTN_COLS is 2 and DK == DV.
kv_row_layout muse_glimmer_npu::Impl::kv_layout() const {
    kv_row_layout l;
    l.DK = desc.DK;
    l.DV = desc.DV;
    l.striped = true;
    l.k47 = desc.kv_block_offset(1, 0, MAX_L);   // K column 1
    l.v03 = desc.kv_block_offset(0, 1, MAX_L);   // V column 0
    l.v47 = desc.kv_block_offset(1, 1, MAX_L);   // V column 1
    return l;
}

std::vector<muse_kv_ref> muse_glimmer_npu::Impl::kv_refs() {
    std::vector<muse_kv_ref> refs;
    for (buffer<bf16>& b : kv_caches) refs.push_back({&b});
    return refs;
}

std::unique_ptr<hybrid_engine_state> muse_glimmer_npu::Impl::new_state() {
    const kv_row_layout l = kv_layout();
    if (!spec || !spec->df || !l.valid()) return kv_rows_new_state(desc.num_hidden_layers, l);
    // the drafter's context counts as fixed: at most its window, whatever the length
    return std::make_unique<muse_saved_state>(spec->df->context_bytes(muse_glimmer_desc::MAX_CONTEXT),
                                              desc.num_hidden_layers * (l.DK + l.DV) * sizeof(bf16));
}

int muse_glimmer_npu::Impl::read_state(hybrid_engine_state& state, int kv_from) {
    header_print_r("FLM", "Reading state at context length " + std::to_string(current_context_length)
                          + ", K/V rows from " + std::to_string(kv_from));
    spec_settle(false);
    std::vector<muse_kv_ref> refs = kv_refs();
    const int length = kv_rows_read(state, refs, kv_layout(), current_context_length, kv_from);
    if (length >= 0) spec_save_drafter(state);
    return length;
}

int muse_glimmer_npu::Impl::write_state_kv(const hybrid_engine_state& state) {
    spec_settle(false);
    std::vector<muse_kv_ref> refs = kv_refs();
    return kv_rows_write(state, refs, kv_layout(), MAX_L);
}

int muse_glimmer_npu::Impl::write_state(const hybrid_engine_state& state) {
    spec_settle(false);
    std::vector<muse_kv_ref> refs = kv_refs();
    const int length = kv_rows_write(state, refs, kv_layout(), MAX_L);
    if (length < 0) {
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(length));
    is_checkpoint_valid = false;
    set_context_length(length);
    spec_load_drafter(state);
    return current_context_length;
}

void muse_glimmer_npu::Impl::clear_context() {
    is_checkpoint_valid = false;
    spec_settle(false);
    set_context_length(0);
    spec_forget(0, true);
}

/// The KV block offsets scale with MAX_L, so each column's K and V block moves
/// to its new place (only the rows in use are copied).
void muse_glimmer_npu::Impl::update_max_length(uint32_t new_max) {
    new_max = _normalize_max_length(new_max);
    if (new_max <= MAX_L) {
        header_print("FLM", "New length is not longer than the current length, no need to update!");
        return;
    }
    spec_settle(false);
    const size_t col_row = desc.kv_col_row();
    const size_t rows = (size_t)current_context_length;
    for (uint32_t l = 0; l < desc.num_hidden_layers; l++) {
        buffer<bf16>& old_cache = kv_caches[l];
        if (old_cache.has_bo()) old_cache.sync_from_device();
        buffer<bf16> new_cache = _alloc<bf16>(desc.get_kv_cache_alloc_elems(new_max));
        new_cache.memset((bf16)0.0f);
        for (int col = 0; col < muse_glimmer_desc::ATTN_COLS; col++) {
            for (int kv = 0; kv < 2; kv++) {
                memcpy(new_cache.data() + desc.kv_block_offset(col, kv, new_max),
                       old_cache.data() + desc.kv_block_offset(col, kv, MAX_L),
                       rows * col_row * sizeof(bf16));
            }
        }
        if (new_cache.has_bo()) new_cache.sync_to_device();
        kv_caches[l] = new_cache;
    }
    MAX_L = new_max;
    if (sequence) sequence->set_max_length(MAX_L);
    set_context_length(current_context_length);   // (NPU) new sequences, runs bound to the new caches
#if !defined(FLM_USE_HRX)
    // the verify's runs bind the caches and its sequences MAX_L
    if (spec && spec->ready) {
        try {
            spec_make_verify();
        } catch (const std::exception& e) {
            header_print_r("WARNING", std::string("muse: the DFlash2 verify failed at the new length (") + e.what() +
                                          "); decoding one token at a time");
            spec->df_broken = true;
        }
    }
#endif
}

namespace {
muse_vision::grid image_grid_of(const muse_glimmer_image_t& im) {
    if (!im.rgb || im.height <= 0 || im.width <= 0) throw std::runtime_error("muse_glimmer_npu: empty image");
    if (im.grid_h > 0 && im.grid_w > 0) {
        if (im.grid_h * im.grid_w > muse_vision::MAX_IMAGE_TOKENS) {
            throw std::runtime_error("muse_glimmer_npu: an image grid of " + std::to_string(im.grid_h) + " x " +
                                     std::to_string(im.grid_w) + " cells is over the model's " +
                                     std::to_string(muse_vision::MAX_IMAGE_TOKENS));
        }
        muse_vision::grid g;
        g.gh = im.grid_h;
        g.gw = im.grid_w;
        return g;
    }
    return muse_vision::image_grid(im.height, im.width, im.max_tokens > 0 ? im.max_tokens : muse_vision::DEFAULT_IMAGE_TOKENS);
}

muse_vision::grid video_grid_of(const muse_glimmer_video_t& v) {
    if (!v.frames || v.num_frames <= 0 || v.height <= 0 || v.width <= 0) throw std::runtime_error("muse_glimmer_npu: empty video");
    for (int f = 0; f < v.num_frames; f++)
        if (!v.frames[f]) throw std::runtime_error("muse_glimmer_npu: a video frame is missing");
    if (v.grid_h > 0 && v.grid_w > 0) {
        if (v.grid_h * v.grid_w > muse_vision::VIDEO_PAIR_TOKENS) {
            throw std::runtime_error("muse_glimmer_npu: a video grid of " + std::to_string(v.grid_h) + " x " +
                                     std::to_string(v.grid_w) + " cells is over the model's " +
                                     std::to_string(muse_vision::VIDEO_PAIR_TOKENS) + " per frame pair");
        }
        muse_vision::grid g;
        g.gh = v.grid_h;
        g.gw = v.grid_w;
        g.video = true;
        return g;
    }
    return muse_vision::video_grid(v.height, v.width);
}
}  // namespace

void muse_glimmer_npu::Impl::_vision_accel() {
    if (vision_npu_tried) return;
    vision_npu_tried = true;
    const char* off = std::getenv("MUSE_VISION_NPU");
    const std::string dir = utils::path_join(config.exec_path, "xclbins", config.model_name);
    const std::string mm = utils::path_join(dir, "vision_mm_acc16.xclbin");
    const std::string at = utils::path_join(dir, "vision_attn.xclbin");
    if (host_only) {
        header_print("FLM", "Muse-Glimmer vision tower on the host");
    } else if (off && std::strcmp(off, "0") == 0) {
        header_print("FLM", "Muse-Glimmer vision tower on the host (MUSE_VISION_NPU=0)");
    } else if (!std::filesystem::exists(mm) || !std::filesystem::exists(at)) {
        header_print("WARNING", "Muse-Glimmer vision tower on the host: vision_mm_acc16.xclbin / vision_attn.xclbin not found");
    } else {
        try {
            muse_vision::npu_options opt;
            opt.host_gelu = std::getenv("MUSE_VISION_GELU_HOST") != nullptr;
            opt.profile = std::getenv("MUSE_VISION_PROF") != nullptr;
            vision->set_accel(muse_vision::make_npu_accel(npu, mm, at, opt));
        } catch (const std::exception& e) {
            header_print("WARNING", std::string("Muse-Glimmer vision tower on the host: ") + e.what());
            vision->set_accel(nullptr);
        }
    }
}

void muse_glimmer_npu::Impl::_encode_vision(const muse_glimmer_payload_t& p, const std::vector<int>& ids) {
    const int num_images = std::max(p.num_images, 0), num_videos = std::max(p.num_videos, 0);
    if ((num_images && !p.images) || (num_videos && !p.videos)) throw std::runtime_error("muse_glimmer_npu: bad payload");
    if (num_images + num_videos == 0) return;
    if (!vision) throw std::runtime_error("muse_glimmer_npu: this model folder has no vision tower (vision_weight.q4nx)");
    const int D = desc.D;
    if (D != muse_vision::OUT_DIM) throw std::runtime_error("muse_glimmer_npu: the vision tower's rows are not the model's width");

    // the grids, and the placeholders they need, before any work
    std::vector<muse_vision::grid> ig(num_images), vg(num_videos);
    size_t image_tokens = 0, video_tokens = 0;
    for (int i = 0; i < num_images; i++) {
        ig[i] = image_grid_of(p.images[i]);
        image_tokens += ig[i].tokens();
    }
    for (int i = 0; i < num_videos; i++) {
        vg[i] = video_grid_of(p.videos[i]);
        video_tokens += (size_t)vg[i].tokens() * ((p.videos[i].num_frames + 1) / 2);
    }
    const size_t image_marks = std::count(ids.begin(), ids.end(), muse_vision::IMAGE_TOKEN_ID);
    const size_t video_marks = std::count(ids.begin(), ids.end(), muse_vision::VIDEO_TOKEN_ID);
    if (image_marks != image_tokens || video_marks != video_tokens) {
        throw std::runtime_error("muse_glimmer_npu: the prompt has " + std::to_string(image_marks) + " image and " +
                                 std::to_string(video_marks) + " video placeholders, the payload needs " +
                                 std::to_string(image_tokens) + " and " + std::to_string(video_tokens));
    }

    _vision_accel();
    const host_clock::time_point t0 = host_clock::now();
    image_rows.resize(image_tokens * D);
    video_rows.resize(video_tokens * D);
    std::vector<uint8_t> f0, f1;
    std::vector<float> pixels;
    size_t at = 0;
    for (int i = 0; i < num_images; i++) {
        const muse_glimmer_image_t& im = p.images[i];
        const muse_vision::grid& g = ig[i];
        f0.resize((size_t)g.height_px() * g.width_px() * 3);
        muse_vision::resize_lanczos(im.rgb, im.height, im.width, f0.data(), g.height_px(), g.width_px());
        pixels.resize((size_t)g.patches() * muse_vision::PATCH_K);
        muse_vision::patchify(f0.data(), nullptr, g, pixels.data());
        vision->encode(pixels.data(), g, image_rows.data() + at * D);
        at += g.tokens();
    }
    at = 0;
    for (int i = 0; i < num_videos; i++) {
        const muse_glimmer_video_t& v = p.videos[i];
        const muse_vision::grid& g = vg[i];
        f0.resize((size_t)g.height_px() * g.width_px() * 3);
        f1.resize(f0.size());
        pixels.resize((size_t)g.patches() * muse_vision::PATCH_K);
        for (int f = 0; f < v.num_frames; f += 2) {
            muse_vision::resize_lanczos(v.frames[f], v.height, v.width, f0.data(), g.height_px(), g.width_px());
            muse_vision::resize_lanczos(v.frames[std::min(f + 1, v.num_frames - 1)], v.height, v.width, f1.data(),
                                        g.height_px(), g.width_px());
            muse_vision::patchify(f0.data(), f1.data(), g, pixels.data());
            vision->encode(pixels.data(), g, video_rows.data() + at * D);
            at += g.tokens();
        }
    }
    if (time_host) {
        std::cout << "[muse time] vision " << image_tokens << " image + " << video_tokens << " video tokens "
                  << us_between(t0, host_clock::now()) / 1000 << " ms (" << (vision->has_accel() ? "npu" : "host") << ")"
                  << std::endl;
    }
}

muse_glimmer_npu::Impl::~Impl() {
    // the commit job uses the caches and the verify's BOs
    try {
        spec_wait();
    } catch (...) {
    }
}

// ===============================================
// Externals for muse_glimmer_npu
// ===============================================
muse_glimmer_npu::muse_glimmer_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L) {
    this->_impl = new Impl(config, npu_instance, MAX_L);
}

buffer<bf16> muse_glimmer_npu::forward(int ids) {
    return this->_impl->forward(ids);
}

buffer<bf16> muse_glimmer_npu::prefill(std::vector<int>& ids, void* payload) {
    return this->_impl->prefill(ids, payload);
}

bool muse_glimmer_npu::has_vision_tower() const { return this->_impl->vision != nullptr; }

void muse_glimmer_npu::image_grid_for(int height, int width, int max_tokens, int& grid_h, int& grid_w) {
    muse_glimmer_image_t im;
    static const uint8_t dummy = 0;
    im.rgb = &dummy;
    im.height = height;
    im.width = width;
    im.max_tokens = max_tokens;
    const muse_vision::grid g = image_grid_of(im);
    grid_h = g.gh;
    grid_w = g.gw;
}

int muse_glimmer_npu::image_tokens_for(int height, int width, int max_tokens) {
    int gh = 0, gw = 0;
    image_grid_for(height, width, max_tokens, gh, gw);
    return gh * gw;
}

void muse_glimmer_npu::video_grid_for(int height, int width, int& grid_h, int& grid_w) {
    if (height <= 0 || width <= 0) throw std::runtime_error("muse_glimmer_npu: empty video");
    const muse_vision::grid g = muse_vision::video_grid(height, width);
    grid_h = g.gh;
    grid_w = g.gw;
}

int muse_glimmer_npu::video_tokens_for(int height, int width, int num_frames) {
    int gh = 0, gw = 0;
    video_grid_for(height, width, gh, gw);
    return gh * gw * ((std::max(num_frames, 0) + 1) / 2);
}

void muse_glimmer_npu::set_context_length(int L) {
    this->_impl->spec_settle(false);
    this->_impl->set_context_length(L);
    this->_impl->spec_forget(L, true);
}

void muse_glimmer_npu::load_weights(Q4NX& q4nx) {
    this->_impl->load_weights(q4nx);
}

void muse_glimmer_npu::update_max_length(uint32_t MAX_L) {
    this->_impl->update_max_length(MAX_L);
}

void muse_glimmer_npu::clear_context() {
    this->_impl->clear_context();
}

buffer<bf16> muse_glimmer_npu::get_k_cache(int layer_idx, int idx) {
    return this->_impl->get_k_cache(layer_idx, idx);
}

buffer<bf16> muse_glimmer_npu::get_v_cache(int layer_idx, int idx) {
    return this->_impl->get_v_cache(layer_idx, idx);
}

int muse_glimmer_npu::get_current_context_length() {
    return this->_impl->get_current_context_length();
}

int muse_glimmer_npu::checkpoint() {
    return this->_impl->checkpoint();
}

int muse_glimmer_npu::restore() {
    return this->_impl->restore();
}

std::unique_ptr<hybrid_engine_state> muse_glimmer_npu::new_state() {
    return this->_impl->new_state();
}

int muse_glimmer_npu::read_state(hybrid_engine_state& state, int kv_from) {
    return this->_impl->read_state(state, kv_from);
}

int muse_glimmer_npu::write_state(const hybrid_engine_state& state) {
    return this->_impl->write_state(state);
}

int muse_glimmer_npu::write_state_kv(const hybrid_engine_state& state) {
    return this->_impl->write_state_kv(state);
}

muse_glimmer_npu::~muse_glimmer_npu() {
    delete this->_impl;
}

extern "C" const flm_state_api* muse_glimmer_npu_state_api(void* engine) {
    return hybrid_state_api<muse_glimmer_npu>(engine);
}

// the DFlash2 speculation hooks (muse_glimmer_speculate_impl.hpp)
#include "muse_glimmer_speculate_impl.hpp"
