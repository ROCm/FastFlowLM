// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm5_moe_npu.cpp
/// \brief minicpm5_moe_npu: MiniCPM5-15B-A2.5B on the NPU2 decode overlays
/// \note See minicpm5_moe_npu_detail.hpp for what one token runs.
#include <omp.h>
#include <chrono>
#include "minicpm5_moe_npu_detail.hpp"
#include "npu_utils/runtime_wait.hpp"

namespace {
// MC5_TIME_HOST=1: print where each token's host time goes, in microseconds (the
// same switch as the kernel host test in FLM_Xclbin/MiniCPM5/moe_decoding)
const bool time_host = std::getenv("MC5_TIME_HOST") != nullptr;
using host_clock = std::chrono::steady_clock;
long us_between(host_clock::time_point a, host_clock::time_point b) {
    return (long)std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
}
}  // namespace

minicpm5_moe_npu::Impl::Impl(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L)
    : config(config), npu(npu_instance) {
    current_context_length = 0;
    checkpoint_context_length = 0;
    is_checkpoint_valid = false;
    desc.build(config);
    pctx = std::make_unique<minicpm5_moe_prefill_context>(desc);
    this->MAX_L = _normalize_max_length(MAX_L > 0 ? (uint32_t)MAX_L : 0);

    // Two decode bitstreams (+ the prefill overlay). The layer overlay's RTP addresses
    // are constants in minicpm5_moe_npu_sequence.hpp, which has the note about
    // re-checking them after a kernel rebuild.
    const std::string xclbin_dir = utils::path_join(config.exec_path, "xclbins", config.model_name);
    layer_app_manager = npu->register_xclbin(utils::path_join(xclbin_dir, "moe_layer.xclbin"));
    decode_sw.ensure(layer_app_manager, utils::path_join(xclbin_dir, "minicpm5_decode.switches"));
    if (decode_sw.ready) {
        lm_head_app_manager = nullptr;
    } else {
        lm_head_app_manager = npu->register_xclbin(utils::path_join(xclbin_dir, "lm_head.xclbin"));
    }
#if MINICPM5_MOE_ATTN_ON_NPU || MINICPM5_MOE_MM_ON_NPU
    // Fast control-packet switched prefill (mm_acc16s + attn_bfp16 + mc5_moe) when available,
    // else fall back to prefill_overlay.xclbin (kill switch: MC5_NO_FAST_PREFILL=1).
    fast_pf = std::make_unique<mc5_fast::fast_prefill_engine>(npu, xclbin_dir, desc);
    if (!fast_pf->ready) {
        overlay = std::make_unique<minicpm5_moe_prefill_overlay>(npu, utils::path_join(xclbin_dir, "prefill_overlay.xclbin"), desc);
        pctx->set_overlay(overlay.get());
    }
#endif
    sequence = std::make_unique<minicpm5_moe_npu_sequence>(desc, this->MAX_L);

    dense_layer[0] = layer_app_manager->create_app();
    dense_layer[1] = layer_app_manager->create_app();
    moe_layer[0] = layer_app_manager->create_app();
    moe_layer[1] = layer_app_manager->create_app();
    lm_head = decode_sw.ready ? layer_app_manager->create_app() : lm_head_app_manager->create_app();
    router_rtp.resize(desc.num_hidden_layers);
    for (uint32_t l = 0; l < desc.num_hidden_layers; l++) {
        router_rtp[l] = layer_app_manager->create_app();
    }
    layer_runlist[0] = layer_app_manager->create_runlist();
    layer_runlist[1] = layer_app_manager->create_runlist();
    if (decode_sw.ready) {
        lm_head_runlist = layer_app_manager->create_runlist();
        lm_head_cold_runlist = layer_app_manager->create_runlist();
        decode_owner_tag = reinterpret_cast<uint64_t>(this) ^ 0x4D43354445430001ull;
    }

    // ---- per-layer buffers; sizes come from desc only ----
    const uint32_t N = desc.num_hidden_layers;
    proj_weights.resize(N);
    rms_weights.resize(N);
    kv_caches.resize(N);
    router_bias.resize(N);
    rope_rms_weights[0] = moe_layer[0].create_bo_buffer<bf16>(desc.get_rope_rms_elems());
    rope_rms_weights[1] = moe_layer[0].create_bo_buffer<bf16>(desc.get_rope_rms_elems());
    const size_t kv_elems = desc.get_kv_cache_alloc_elems(this->MAX_L);
    size_t weight_bytes = 0;
    for (uint32_t l = 0; l < N; l++) {
        npu_app& app = _layer_app(l);
        const minicpm5_moe_layer_def& W = desc.layer_def(l);
        proj_weights[l] = app.create_bo_buffer<u8>(W.proj_bytes);
        rms_weights[l] = app.create_bo_buffer<bf16>(W.rms_bytes / sizeof(bf16));
        weight_bytes += W.proj_bytes + W.rms_bytes;
        // Zeroed once here: the attention reads whole 16-token chunks, so rows past
        // L are read (and masked) and only have to be finite. Rows a token has
        // written stay finite, so nothing has to re-zero them later.
        kv_caches[l] = app.create_bo_buffer<bf16>(kv_elems);
        kv_caches[l].memset((bf16)0.0f);
        kv_caches[l].sync_to_device();
    }

    x = moe_layer[0].create_bo_buffer<bf16>(X_ELEMS);
    assert(desc.D + desc.DQ <= X_ELEMS);
    x.memset((bf16)0.0f);
    lm_x = lm_head.create_bo_buffer<bf16>(desc.D * 2);
    lm_head_weights = lm_head.create_bo_buffer<u8>(desc.get_lm_head_w_size());
    logits = lm_head.create_bo_buffer<bf16>(desc.vocab_size_padded);
    logits_valid = buffer<bf16>(logits.data(), desc.vocab_size);
    embedding = std::make_unique<Embedding>(desc.vocab_size, desc.D);

    sequence->gen_lm_head_seq(lm_head.seq());
    lm_head_run = lm_head.create_run(logits, lm_head_weights, lm_x);
    lm_head_x_run = lm_head.create_run(logits, lm_head_weights, x);
#if !defined(FLM_USE_HRX)
    if (decode_sw.ready) {
        // Warm decode window: moe_layer just ran under array_lock, so array is already in moe state.
        // Windows XRT forbids sharing one xrt::run across multiple xrt::runlists, so create fresh runs per list.
        // On Windows XRT, WDDM/IPU preemption can reload the base xclbin between submissions, so every
        // switched window starts with cold_moe (matches gemma4_moe_npu).
        lm_head_runlist.reset();
#ifdef _WIN32
        lm_head_runlist.add(decode_sw.create_run("cold_moe"));
#endif
        lm_head_runlist.add(decode_sw.create_run("moe_then_lm"));
        lm_head_runlist.add(lm_head.create_run(logits, lm_head_weights, lm_x));
        lm_head_runlist.add(decode_sw.create_run("lm_then_moe"));
        // Cold window (right after prefill_overlay): initialize ctrlpkt routing first.
        lm_head_cold_runlist.reset();
        lm_head_cold_runlist.add(decode_sw.create_run("cold_moe"));
        lm_head_cold_runlist.add(decode_sw.create_run("moe_then_lm"));
        lm_head_cold_runlist.add(lm_head.create_run(logits, lm_head_weights, lm_x));
        lm_head_cold_runlist.add(decode_sw.create_run("lm_then_moe"));
    }
#endif

    LOG_VERBOSE(1, "minicpm5_moe_npu: MAX_L " << this->MAX_L << ", KV cache " << (kv_elems * sizeof(bf16) * N >> 20) << " MB, weights "
                << (weight_bytes >> 20) << " MB");
}

uint32_t minicpm5_moe_npu::Impl::_normalize_max_length(uint32_t requested) {
    uint32_t L = std::max<uint32_t>(requested, 4096);
    // a power of two is also a whole number of 16-token KV chunks
    uint32_t pow2 = 1;
    while (pow2 < L) pow2 <<= 1;
    if (pow2 > minicpm5_moe_desc::MAX_CONTEXT) {
        header_print("WARNING", "minicpm5_moe_npu: context " << requested << " capped at " << minicpm5_moe_desc::MAX_CONTEXT
                     << " (the longest KV cache the attention was checked at)");
        pow2 = minicpm5_moe_desc::MAX_CONTEXT;
    }
    return pow2;
}

void minicpm5_moe_npu::Impl::load_weights(Q4NX& q4nx) {
    embedding->init_weights(&q4nx, "model.embed_tokens");
    const bool check_layout = std::getenv("MC5_CHECK_LAYOUT") != nullptr;

    for (uint32_t l = 0; l < desc.num_hidden_layers; l++) {
        desc.load_layer(l, q4nx, proj_weights[l], rms_weights[l], router_bias[l]);
        // never changes, so this sequence is built once
        sequence->gen_router_rtp_seq(router_rtp[l].seq(), l, router_bias[l]);
        // MC5_CHECK_LAYOUT=1: the prefill's weight views against model.q4nx, byte for byte
        if (check_layout) {
            const size_t bad = pctx->check_layout(l, q4nx, proj_weights[l]);
            const std::string tag = bad ? "ERROR" : "info";   // header_print does not parenthesize its tag
            header_print(tag, "layout check, layer " << l << ": " << bad << " blocks differ");
            if (bad) throw std::runtime_error("minicpm5_moe_npu: the prefill weight views do not match the decode layout");
        }
        proj_weights[l].sync_to_device();
        rms_weights[l].sync_to_device();
        if (fast_pf && fast_pf->ready) fast_pf->load_layer_weights((int)l, q4nx);
    }
    router_rtp_runs.clear();
    router_rtp_runs.reserve(desc.num_hidden_layers);
    for (uint32_t l = 0; l < desc.num_hidden_layers; l++) {
        router_rtp_runs.push_back(router_rtp[l].create_run());
    }
    rope_rms_weights[0].sync_to_device();
    rope_rms_weights[1].sync_to_device();

    // the lm_head kernel reads the final norm weight from the second half of its x buffer
    {
        buffer<bf16> final_norm;
        q4nx.load_weights(final_norm, "model.norm.weight");
        memcpy(lm_x.data() + desc.D, final_norm.data(), desc.D * sizeof(bf16));
        lm_x.sync_to_device();
        memcpy(x.data() + desc.D, final_norm.data(), desc.D * sizeof(bf16));
        x.sync_to_device();
    }
    desc.load_lm_head(q4nx, lm_head_weights);
    lm_head_weights.sync_to_device();

    // the prefill's buffers and threads now, not in the first prompt's time to first token
    const host_clock::time_point t0 = host_clock::now();
    pctx->prewarm(std::min<int>(PREFILL_CHUNK, (int)MAX_L));
    if (time_host) std::cout << "[minicpm5_moe time] prefill prewarm " << us_between(t0, host_clock::now()) << " us" << std::endl;
    pctx->setup_gpu(kv_caches[0], MAX_L);

    clear_context();
}

void minicpm5_moe_npu::Impl::_set_rope(int pos, int slot) {
    const uint32_t half = desc.RoPE_DIM / 2;
    bf16* dst = rope_rms_weights[slot].data();
    for (uint32_t i = 0; i < half; i++) {
        // fp32 angle, as transformers computes it (inv_freq fp32 * position fp32)
        const float angle = desc.inv_freq[i] * (float)pos;
        dst[i] = (bf16)std::cos(angle);
        dst[i + half] = (bf16)std::sin(angle);
    }
    rope_rms_weights[slot].sync_to_device();
}

void minicpm5_moe_npu::Impl::_prepare_slot(int L, int slot, bool with_lm) {
    const host_clock::time_point t0 = host_clock::now();
    // Router bias + layer_idx are DMA-streamed on IT5 ch1 inside gen_layer_seq,
    // so no per-layer router_rtp run is needed (MC5_USE_ROUTER_RTP=1 restores legacy).
    static const bool use_router_rtp = std::getenv("MC5_USE_ROUTER_RTP") != nullptr;
    sequence->gen_layer_seq(dense_layer[slot].seq(), L + 1, desc.dense);
    sequence->gen_layer_seq(moe_layer[slot].seq(), L + 1, desc.moe);
    const host_clock::time_point t1 = host_clock::now();
    layer_runlist[slot].reset();
    for (uint32_t l = 0; l < desc.num_hidden_layers; l++) {
        if (use_router_rtp) {
            layer_runlist[slot].add(router_rtp[l].create_run());
        }
        layer_runlist[slot].add(_layer_app(l, slot).create_run(x, proj_weights[l], rms_weights[l], rope_rms_weights[slot], kv_caches[l]));
    }
#if !defined(FLM_USE_HRX)
    if (with_lm && decode_sw.ready) {
#ifdef _WIN32
        layer_runlist[slot].add(decode_sw.create_run("cold_moe"));
#endif
        layer_runlist[slot].add(decode_sw.create_run("moe_then_lm"));
        layer_runlist[slot].add(lm_head.create_run(logits, lm_head_weights, x));
        layer_runlist[slot].add(decode_sw.create_run("lm_then_moe"));
        slot_has_lm[slot] = true;
    } else {
        slot_has_lm[slot] = false;
    }
#else
    (void)with_lm;
    slot_has_lm[slot] = false;
#endif
    const host_clock::time_point t2 = host_clock::now();
    _set_rope(L, slot);
    if (time_host) {
        std::cout << "[minicpm5_moe time] L " << L << ": sequences " << us_between(t0, t1) << " us, runs (+ ELF) "
                  << us_between(t1, t2) << " us, rope " << us_between(t2, host_clock::now()) << " us" << std::endl;
    }
}

/// L = tokens already in the cache; prepares the runs for the token at position L
void minicpm5_moe_npu::Impl::set_context_length(int L) {
    current_context_length = L;
    const size_t want = (size_t)std::max(L, 0);
    if (want < dirty_rows) {
        kv_rows_zero(kv_caches, kv_layout(), want, dirty_rows);
    }
    dirty_rows = want;
    if (L >= (int)MAX_L) return;
    static const bool no_fused = std::getenv("MC5_NO_FUSED_DECODE") != nullptr;
    _prepare_slot(L, active_slot, decode_sw.ready && !no_fused);
}

void minicpm5_moe_npu::Impl::_run_layers(int id) {
    if (current_context_length >= (int)MAX_L) {
        throw std::runtime_error("minicpm5_moe_npu: the KV cache is full (" + std::to_string(MAX_L) + " tokens)");
    }
    if (slot_has_lm[active_slot]) {
        _prepare_slot(current_context_length, active_slot, false);
    }
    const host_clock::time_point t0 = host_clock::now();
    embedding->forward(id, x);
    x.sync_to_device_bytes(desc.D * sizeof(bf16));
    // the two contexts do not order against each other: wait for the layers before the lm_head
    const host_clock::time_point t1 = host_clock::now();
    layer_runlist[active_slot].execute();
    flm::npu::wait_for_completion(layer_runlist[active_slot], "minicpm5_moe layer runlist");
    if (time_host) {
        std::cout << "[minicpm5_moe time] embed " << us_between(t0, t1) << " us, layer runlist "
                  << us_between(t1, host_clock::now()) << " us" << std::endl;
    }
}

void minicpm5_moe_npu::Impl::_start_lm_head(bool use_warm) {
    x.sync_from_device_bytes(desc.D * sizeof(bf16));
    memcpy(lm_x.data(), x.data(), desc.D * sizeof(bf16));
    lm_x.sync_to_device_bytes(desc.D * sizeof(bf16));
    if (decode_sw.ready) {
        static const bool always_cold = std::getenv("MC5_DECODE_ALWAYS_COLD") != nullptr;
        last_lm_was_warm = use_warm && !always_cold;
        if (last_lm_was_warm) {
            lm_head_runlist.execute();
        } else {
            lm_head_cold_runlist.execute();
        }
    } else {
        lm_head_run.start();
    }
}

void minicpm5_moe_npu::Impl::_finish_lm_head() {
    if (decode_sw.ready) {
        flm::npu::wait_for_completion(last_lm_was_warm ? lm_head_runlist : lm_head_cold_runlist,
                                      "minicpm5_moe lm_head switch runlist");
        decode_lanes_warm = true;
    } else {
        flm::npu::wait_for_completion(lm_head_run, "minicpm5_moe lm_head");
    }
    logits.sync_from_device();
}

buffer<bf16> minicpm5_moe_npu::Impl::forward(int id) {
    std::unique_ptr<mc5::array_lock> alock;
    if (decode_sw.ready) alock = std::make_unique<mc5::array_lock>(decode_owner_tag);
    static const bool no_fused = std::getenv("MC5_NO_FUSED_DECODE") != nullptr;
    static const bool always_cold = std::getenv("MC5_DECODE_ALWAYS_COLD") != nullptr;
    const bool use_warm = decode_sw.ready && decode_lanes_warm && alock && alock->same_owner && !always_cold;

#if !defined(FLM_USE_HRX)
    if (use_warm && !no_fused && slot_has_lm[active_slot]) {
        if (current_context_length >= (int)MAX_L) {
            throw std::runtime_error("minicpm5_moe_npu: the KV cache is full (" + std::to_string(MAX_L) + " tokens)");
        }
        const host_clock::time_point t0 = host_clock::now();
        embedding->forward(id, x);
        x.sync_to_device_bytes(desc.D * sizeof(bf16));
        const int cur = active_slot;
        const int nxt = cur ^ 1;
        layer_runlist[cur].execute();
#ifdef _WIN32
        // Windows XRT hw_context is not safe to mutate (xrt::ext::kernel) while a runlist is in flight.
        flm::npu::wait_for_completion(layer_runlist[cur], "minicpm5_moe fused decode runlist");
        logits.sync_from_device();
        current_context_length += 1;
        dirty_rows = std::max<size_t>(dirty_rows, (size_t)current_context_length);
        if (current_context_length < (int)MAX_L) {
            _prepare_slot(current_context_length, nxt, true);
        }
#else
        // Overlap next token's sequence/ELF build + RoPE sync into the alternate slot
        current_context_length += 1;
        dirty_rows = std::max<size_t>(dirty_rows, (size_t)current_context_length);
        if (current_context_length < (int)MAX_L) {
            _prepare_slot(current_context_length, nxt, true);
        }
        flm::npu::wait_for_completion(layer_runlist[cur], "minicpm5_moe fused decode runlist");
        logits.sync_from_device();
#endif
        active_slot = nxt;
        if (time_host) {
            std::cout << "[minicpm5_moe time] fused decode token " << us_between(t0, host_clock::now()) << " us" << std::endl;
        }
        return logits_valid;
    }
#endif

    _run_layers(id);
    const host_clock::time_point t0 = host_clock::now();
    _start_lm_head(use_warm);
#ifdef _WIN32
    // Windows XRT hw_context is not safe to mutate (xrt::ext::kernel) while a runlist is in flight.
    _finish_lm_head();
    set_context_length(current_context_length + 1);
#else
    // the next token's sequences are built while the lm_head runs (it touches none of them)
    set_context_length(current_context_length + 1);
    _finish_lm_head();
#endif
    if (time_host) {
        std::cout << "[minicpm5_moe time] lm_head + next sequences " << us_between(t0, host_clock::now()) << " us" << std::endl;
    }
    return logits_valid;
}

/// Two ways to run the prompt (Makefile PREFILL_WITH_MV picks):
///   default          batched, minicpm5_moe_prefill.hpp: chunks of PREFILL_CHUNK tokens
///                    through all layers at once (dequant_mm + attention on the host
///                    for now), writing the decode KV cache
///   PREFILL_WITH_MV  the decode overlays, one token at a time
buffer<bf16> minicpm5_moe_npu::Impl::prefill(std::vector<int>& ids, void* payload) {
    if (ids.empty()) {
        throw std::runtime_error("minicpm5_moe_npu: empty prefill");
    }
    if (current_context_length + ids.size() > MAX_L) {
        throw std::runtime_error("minicpm5_moe_npu: prompt of " + std::to_string(ids.size()) + " tokens does not fit the KV cache ("
                                 + std::to_string(current_context_length) + " of " + std::to_string(MAX_L) + " used)");
    }
#ifdef PREFILL_WITH_MV
    return _prefill_with_mv(ids);
#else
    return _prefill_batched(ids);
#endif
}

buffer<bf16> minicpm5_moe_npu::Impl::_prefill_with_mv(std::vector<int>& ids) {
    for (size_t i = 0; i + 1 < ids.size(); i++) {
        _run_layers(ids[i]);
        set_context_length(current_context_length + 1);
    }
    return forward(ids.back());
}

buffer<bf16> minicpm5_moe_npu::Impl::_prefill_batched(std::vector<int>& ids) {
    // the decode buffers, which the prefill reads (weights) and writes (KV cache) in place
    std::vector<minicpm5_moe_layer_buffers> layers(desc.num_hidden_layers);
    for (uint32_t l = 0; l < desc.num_hidden_layers; l++) {
        layers[l] = {&proj_weights[l], &rms_weights[l], &rope_rms_weights[0], &kv_caches[l], &router_bias[l]};
    }

    // decode / lm_head ran since the last prefill (or nothing did yet): the overlay's
    // configuration is gone, its first run writes all of it again
    if (overlay) overlay->invalidate();
    decode_lanes_warm = false;

    const int total = (int)ids.size();
    const int D = desc.D;
    std::vector<bf16> x, x_b;   // x_b: the second chunk of a pair
    int last_rows = 0;
    auto embed = [&](std::vector<bf16>& to, int c0, int n) {
        to.resize((size_t)n * D);
        for (int i = 0; i < n; i++) {
            memcpy(to.data() + (size_t)i * D, embedding->w.data() + (size_t)ids[c0 + i] * D, D * sizeof(bf16));
        }
    };
    // Chunks bound the scratch (the dense up|gate rows alone are 27 KB a token); a
    // later chunk attends to the earlier ones through the KV cache, like a new turn.
    for (int c0 = 0; c0 < total; c0 += PREFILL_CHUNK) {
        const int n = std::min(PREFILL_CHUNK, total - c0);
        embed(x, c0, n);
        const int m = std::min(PREFILL_CHUNK, total - c0 - n);   // the chunk after it, 0: none
        if (m > 0 && pctx->pairs(n, m, current_context_length)) {
            embed(x_b, c0 + n, m);
            dirty_rows = std::max<size_t>(dirty_rows, (size_t)current_context_length + (size_t)(n + m));
            pctx->forward_pair(x.data(), n, x_b.data(), m, current_context_length, layers, MAX_L);
            current_context_length += n + m;
            last_rows = m;
            std::swap(x, x_b);
            c0 += PREFILL_CHUNK;   // two chunks done
            continue;
        }
        const char* gh = std::getenv("MINICPM5_MOE_GPU_HEADS");
        const bool gpu_opt = gh && gh[0] && std::string(gh) != "0";
        dirty_rows = std::max<size_t>(dirty_rows, (size_t)current_context_length + (size_t)n);
        if (fast_pf && fast_pf->ready && !gpu_opt) {
            fast_pf->forward(x.data(), n, current_context_length, layers, MAX_L);
        } else {
            pctx->forward(x.data(), n, current_context_length, layers, MAX_L);
        }
        current_context_length += n;
        last_rows = n;
    }

    // the last token's hidden state -> lm_head; the decode sequences for the next
    // position are built while it runs
    std::unique_ptr<mc5::array_lock> alock;
    if (decode_sw.ready) alock = std::make_unique<mc5::array_lock>(decode_owner_tag);
    memcpy(lm_x.data(), x.data() + (size_t)(last_rows - 1) * D, D * sizeof(bf16));
    lm_x.sync_to_device_bytes(D * sizeof(bf16));
    if (decode_sw.ready) {
        last_lm_was_warm = false;
        lm_head_cold_runlist.execute();
#ifdef _WIN32
        flm::npu::wait_for_completion(lm_head_cold_runlist, "minicpm5_moe lm_head cold switch runlist");
        decode_lanes_warm = true;
        logits.sync_from_device();
        set_context_length(current_context_length);
#else
        set_context_length(current_context_length);
        flm::npu::wait_for_completion(lm_head_cold_runlist, "minicpm5_moe lm_head cold switch runlist");
        decode_lanes_warm = true;
        logits.sync_from_device();
#endif
    } else {
        lm_head_run.start();
        set_context_length(current_context_length);
        _finish_lm_head();
    }
    return logits_valid;
}

buffer<bf16> minicpm5_moe_npu::Impl::_gather_kv_row(int layer_idx, int kv, int idx) {
    assert(idx >= 0 && idx < (int)MAX_L);
    kv_caches[layer_idx].sync_from_device();
    const size_t col_row = desc.kv_col_row();
    buffer<bf16> row(minicpm5_moe_desc::ATTN_COLS * col_row);
    for (int col = 0; col < minicpm5_moe_desc::ATTN_COLS; col++) {
        const bf16* src = kv_caches[layer_idx].data() + desc.kv_block_offset(col, kv, MAX_L) + (size_t)idx * col_row;
        memcpy(row.data() + col * col_row, src, col_row * sizeof(bf16));
    }
    return row;
}

buffer<bf16> minicpm5_moe_npu::Impl::get_k_cache(int layer_idx, int idx) { return _gather_kv_row(layer_idx, 0, idx); }
buffer<bf16> minicpm5_moe_npu::Impl::get_v_cache(int layer_idx, int idx) { return _gather_kv_row(layer_idx, 1, idx); }

/// Every layer is attention, so the state is only the KV rows, and a later token
/// only ever writes rows at or past its own position: rows below the checkpoint
/// stay as they are. A checkpoint is therefore just the context length.
int minicpm5_moe_npu::Impl::checkpoint() {
    checkpoint_context_length = current_context_length;
    is_checkpoint_valid = true;
    return current_context_length;
}

/// Rows past the checkpoint keep stale (finite) values; they are masked until a
/// new token overwrites them.
int minicpm5_moe_npu::Impl::restore() {
    if (!is_checkpoint_valid) {
        header_print_r("FLM", "No valid checkpoint to restore");
        return -1;
    }
    set_context_length(checkpoint_context_length);
    return current_context_length;
}

/// Every layer is full attention and nothing else survives a token, so a saved
/// state is just K/V rows: kv_rows_state.hpp does the copying, and all this has
/// to say is where the four planes are.
///
/// The "striped" layout there means four planes of one row each per position,
/// stride DK/2. That is exactly our [K c0][K c1][V c0][V c1]: ATTN_COLS is 2 and
/// DK == DV, so kv_col_row() == DK/2. K c0 sits at 0, the other three at
/// kv_block_offset().
kv_row_layout minicpm5_moe_npu::Impl::kv_layout() const {
    kv_row_layout l;
    l.DK = desc.model_kv_heads * desc.DH;
    l.DV = desc.model_kv_heads * desc.DH;
    l.striped = true;
    l.k47 = desc.kv_block_offset(1, 0, MAX_L);   // K column 1
    l.v03 = desc.kv_block_offset(0, 1, MAX_L);   // V column 0
    l.v47 = desc.kv_block_offset(1, 1, MAX_L);   // V column 1
    return l;
}

std::unique_ptr<hybrid_engine_state> minicpm5_moe_npu::Impl::new_state() {
    return kv_rows_new_state(desc.num_hidden_layers, kv_layout());
}

int minicpm5_moe_npu::Impl::read_state(hybrid_engine_state& state, int kv_from) {
    header_print_r("FLM", "Reading state at context length " + std::to_string(current_context_length)
                          + ", K/V rows from " + std::to_string(kv_from));
    return kv_rows_read(state, kv_caches, kv_layout(), current_context_length, kv_from);
}

int minicpm5_moe_npu::Impl::write_state_kv(const hybrid_engine_state& state) {
    return kv_rows_write(state, kv_caches, kv_layout(), MAX_L);
}

/// Rows past the restored length hold whatever ran since the state was read. They are
/// not ours to keep: set_context_length() puts the zeros of a fresh context back.
int minicpm5_moe_npu::Impl::write_state(const hybrid_engine_state& state) {
    const int length = kv_rows_write(state, kv_caches, kv_layout(), MAX_L);
    if (length < 0) {
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(length));
    // the legacy checkpoint was taken against a context this state replaces
    is_checkpoint_valid = false;
    set_context_length(length);
    return current_context_length;
}

/// set_context_length(0) does the wiping: it zeroes every row that has been written
/// since they were last clean, which is qwen3_6_moe_npu::clear_context's full memset
/// without the part that was never touched.
void minicpm5_moe_npu::Impl::clear_context() {
    is_checkpoint_valid = false;
    set_context_length(0);
}

/// The KV block offsets scale with MAX_L, so each column's K and V block moves
/// to its new place (only the rows in use are copied).
void minicpm5_moe_npu::Impl::update_max_length(uint32_t new_max) {
    new_max = _normalize_max_length(new_max);
    if (new_max <= MAX_L) {
        header_print("FLM", "New length is not longer than the current length, no need to update!");
        return;
    }
    const size_t col_row = desc.kv_col_row();
    const size_t rows = (size_t)current_context_length;
    for (uint32_t l = 0; l < desc.num_hidden_layers; l++) {
        buffer<bf16>& old_cache = kv_caches[l];
        old_cache.sync_from_device();
        npu_app& app = _layer_app(l);
        buffer<bf16> new_cache = app.create_bo_buffer<bf16>(desc.get_kv_cache_alloc_elems(new_max));
        new_cache.memset((bf16)0.0f);
        for (int col = 0; col < minicpm5_moe_desc::ATTN_COLS; col++) {
            for (int kv = 0; kv < 2; kv++) {
                memcpy(new_cache.data() + desc.kv_block_offset(col, kv, new_max),
                       old_cache.data() + desc.kv_block_offset(col, kv, MAX_L),
                       rows * col_row * sizeof(bf16));
            }
        }
        new_cache.sync_to_device();
        kv_caches[l] = new_cache;
    }
    MAX_L = new_max;
    sequence->set_max_length(MAX_L);
    set_context_length(current_context_length);   // new sequences, runs bound to the new caches
}

minicpm5_moe_npu::Impl::~Impl() = default;

// ===============================================
// Externals for minicpm5_moe_npu
// ===============================================
minicpm5_moe_npu::minicpm5_moe_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L) {
    this->_impl = new Impl(config, npu_instance, MAX_L);
}

buffer<bf16> minicpm5_moe_npu::forward(int ids) {
    return this->_impl->forward(ids);
}

buffer<bf16> minicpm5_moe_npu::prefill(std::vector<int>& ids, void* payload) {
    return this->_impl->prefill(ids, payload);
}

void minicpm5_moe_npu::set_context_length(int L) {
    this->_impl->set_context_length(L);
}

void minicpm5_moe_npu::load_weights(Q4NX& q4nx) {
    this->_impl->load_weights(q4nx);
}

void minicpm5_moe_npu::update_max_length(uint32_t MAX_L) {
    this->_impl->update_max_length(MAX_L);
}

void minicpm5_moe_npu::clear_context() {
    this->_impl->clear_context();
}

buffer<bf16> minicpm5_moe_npu::get_k_cache(int layer_idx, int idx) {
    return this->_impl->get_k_cache(layer_idx, idx);
}

buffer<bf16> minicpm5_moe_npu::get_v_cache(int layer_idx, int idx) {
    return this->_impl->get_v_cache(layer_idx, idx);
}

int minicpm5_moe_npu::get_current_context_length() {
    return this->_impl->get_current_context_length();
}

int minicpm5_moe_npu::checkpoint() {
    return this->_impl->checkpoint();
}

int minicpm5_moe_npu::restore() {
    return this->_impl->restore();
}

std::unique_ptr<hybrid_engine_state> minicpm5_moe_npu::new_state() {
    return this->_impl->new_state();
}

int minicpm5_moe_npu::read_state(hybrid_engine_state& state, int kv_from) {
    return this->_impl->read_state(state, kv_from);
}

int minicpm5_moe_npu::write_state(const hybrid_engine_state& state) {
    return this->_impl->write_state(state);
}

int minicpm5_moe_npu::write_state_kv(const hybrid_engine_state& state) {
    return this->_impl->write_state_kv(state);
}

minicpm5_moe_npu::~minicpm5_moe_npu() {
    delete this->_impl;
}

extern "C" const flm_state_api* minicpm5_moe_npu_state_api(void* engine) {
    return hybrid_state_api<minicpm5_moe_npu>(engine);
}
