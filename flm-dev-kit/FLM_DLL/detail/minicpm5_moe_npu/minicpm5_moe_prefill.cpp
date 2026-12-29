// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm5_moe_prefill.cpp
/// \brief Batched prefill of MiniCPM5-15B-A2.5B, see minicpm5_moe_prefill.hpp
#include <chrono>
#include <future>
#include <iostream>
#include "minicpm5_moe_prefill.hpp"

using namespace minicpm5_moe_cpu;

namespace {
const bool time_host = std::getenv("MC5_TIME_HOST") != nullptr;
// MINICPM5_MOE_ATTN_HOST / MINICPM5_MOE_MM_HOST = 1: that stage on the host instead (for comparisons)
const bool attn_forced_host = std::getenv("MINICPM5_MOE_ATTN_HOST") != nullptr;
const bool mm_forced_host = std::getenv("MINICPM5_MOE_MM_HOST") != nullptr;
// MC5_MM_CHECK=1: every NPU dequant_mm also on the host, cosine printed
const int mm_check = std::getenv("MC5_MM_CHECK") ? std::atoi(std::getenv("MC5_MM_CHECK")) : 0;
// MC5_ATTN_CHECK=1: every NPU / GPU attention also on the host, cosine of each device's heads printed
const bool attn_check = std::getenv("MC5_ATTN_CHECK") != nullptr;
// MINICPM5_MOE_HOST_GLU=1: the batched experts' GLU on the host (up|gate out of the
// NPU) instead of fused into the up_gate run; MC5_BATCH_CHECK=1: every batched run
// checked against the host, cosine printed
const bool host_glu = std::getenv("MINICPM5_MOE_HOST_GLU") != nullptr;
const bool batch_check = std::getenv("MC5_BATCH_CHECK") != nullptr;
// Shortest prompt chunk whose routed experts go to the overlay (MINICPM5_MOE_MM_NPU_MIN).
// 0 = always, which is the default: the prefill is meant to run on the NPU, and a
// size-dependent fallback would also make the path depend on how a prompt was
// chunked. Set it to e.g. 1024 to put short chunks' experts back on the host.
const int mm_npu_min = std::getenv("MINICPM5_MOE_MM_NPU_MIN") ? std::atoi(std::getenv("MINICPM5_MOE_MM_NPU_MIN")) : 0;
using host_clock = std::chrono::steady_clock;

/// \brief adds the time since `t` to `acc` and moves `t` on
void lap(double& acc, host_clock::time_point& t) {
    const host_clock::time_point now = host_clock::now();
    acc += std::chrono::duration<double, std::micro>(now - t).count();
    t = now;
}

/// \brief bytes of one routed expert in the proj buffer: its up and gate (512 rows
///        each, D columns) and its down (D rows, 512 columns)
size_t expert_gate_up_bytes(const minicpm5_moe_desc& d) { return 2 * (size_t)(d.expert_width / 32) * (d.D / 256) * Q4K_BLOCK; }
size_t expert_down_bytes(const minicpm5_moe_desc& d) { return (size_t)(d.D / 32) * (d.expert_width / 256) * Q4K_BLOCK; }

/// the batched experts' buffer sets, as overlay batch_buffer() indices: x (and the
/// down output) 3, the up_gate output (host GLU only) 2, the GLU output 2
enum { X_SET = 0, F_SET = 3, H_SET = 5, SETS = 7 };
}  // namespace

// =============================================================================
// weight views
// =============================================================================
q4k_matrix minicpm5_moe_prefill_context::kvqg(int layer, const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer_def(layer).attn_k.offset;
    m.K = desc.D;
    m.N = kvqg_stride(desc);   // k, v, q, gate back to back, each reorder_cpy(.., 2) on its own
    m.relaid = true;
    return m;
}

q4k_matrix minicpm5_moe_prefill_context::o(int layer, const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer_def(layer).attn_output.offset;
    m.K = desc.DQ;
    m.N = desc.D;
    m.relaid = true;
    return m;
}

q4k_matrix minicpm5_moe_prefill_context::up_gate(int layer, const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer_def(layer).ffn_up_shexp.offset;
    m.K = desc.D;
    m.N = 2 * desc.expert_width;   // [up 256 | gate 256] per round
    m.relaid = true;
    return m;
}

q4k_matrix minicpm5_moe_prefill_context::down(int layer, const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer_def(layer).ffn_down_shexp.offset;
    m.K = desc.expert_width;
    m.N = desc.D;
    m.relaid = true;
    return m;
}

q4k_matrix minicpm5_moe_prefill_context::expert_up_gate(int layer, int expert, const buffer<u8>& proj) const {
    const size_t expert_bytes = expert_gate_up_bytes(desc) + expert_down_bytes(desc);
    q4k_matrix m;
    m.base = proj.data() + desc.layer_def(layer).ffn_up_exps.offset + expert * expert_bytes;
    m.K = desc.D;
    m.N = 2 * desc.expert_width;                    // [up 64 | gate 64] per round
    m.kind = q4k_matrix::expert_channels;
    m.relaid = true;
    m.channel_bytes = expert_bytes / 2;
    m.part_offset = 0;                              // each stream starts with its gate/up blocks
    return m;
}

q4k_matrix minicpm5_moe_prefill_context::expert_down(int layer, int expert, const buffer<u8>& proj) const {
    q4k_matrix m = expert_up_gate(layer, expert, proj);
    m.K = desc.expert_width;
    m.N = desc.D;
    m.part_offset = expert_gate_up_bytes(desc) / 2;  // ... then its down blocks
    return m;
}

// =============================================================================
// forward
// =============================================================================
void minicpm5_moe_prefill_context::_reserve(int L) {
    if (L <= capacity) return;
    capacity = L;
    const size_t D = desc.D;
    const size_t W = desc.expert_width;
    xn.resize((size_t)L * D);
    kvq_out.resize((size_t)L * kvqg_stride(desc));
    attn_out.resize((size_t)L * desc.DQ);
    proj_out.resize((size_t)L * D);
    fused.resize((size_t)L * 2 * W);
    hid.resize((size_t)L * W);
    logits.resize((size_t)L * desc.num_experts);
    moe_sum.resize((size_t)L * D);
}

void minicpm5_moe_prefill_context::prewarm(int L) {
    _reserve(L);
    prefill_pool();   // its threads start here
    if (!overlay || !MINICPM5_MOE_MM_ON_NPU || mm_forced_host) return;

    // A MoE layer's batch rows (the dense layer has fewer): the shared expert's, then
    // every routed expert's at an even share of the L * top_k routed tokens. A group
    // closes on the job that reaches its share of them, the shared expert's at most.
    using overlay_t = minicpm5_moe_prefill_overlay;
    const int per_expert = (int)(((size_t)L * desc.top_k + desc.num_experts - 1) / desc.num_experts);
    const size_t total = overlay_t::dq_rows(L) + (size_t)desc.num_experts * overlay_t::dq_rows(per_expert);
    const int G = std::max(1, batch_groups);
    const size_t rows = (total + G - 1) / G + overlay_t::dq_rows(L);
    for (int g = 0; g < std::min(G, 3); g++) overlay->batch_buffer(X_SET + g, rows * desc.D);
    for (int g = 0; g < std::min(G, 2); g++) {
        if (host_glu) overlay->batch_buffer(F_SET + g, rows * 2 * desc.expert_width);
        overlay->batch_buffer(H_SET + g, rows * desc.expert_width);
    }
    overlay->batch_slots(2 * G);
}

kv_cache_view minicpm5_moe_prefill_context::_kv_view(buffer<bf16>& kv_cache, uint32_t MAX_L) const {
    kv_cache_view kv;
    kv.base = kv_cache.data();
    kv.MAX_L = MAX_L;
    kv.DH = desc.DH;
    kv.heads_per_col = desc.model_kv_heads / minicpm5_moe_desc::ATTN_COLS;
    return kv;
}

void minicpm5_moe_prefill_context::_gpu_off(const std::string& why) {
    header_print_r("FLM", "MiniCPM5: the GPU computes no attention heads: " << why);
    gpu_heads = 0;
    gpu.reset();
}

void minicpm5_moe_prefill_context::setup_gpu(buffer<bf16>& kv_cache, uint32_t MAX_L) {
    const char* env = std::getenv("MINICPM5_MOE_GPU_HEADS");
    const std::string setting = env ? env : "";
    const char* dual_env = std::getenv("MINICPM5_MOE_DUAL_CHUNK");
    const std::string dual = dual_env ? dual_env : "";
    if (setting.empty() || setting == "0") {
        if (dual == "1") header_print("FLM", "MiniCPM5: MINICPM5_MOE_DUAL_CHUNK does nothing without MINICPM5_MOE_GPU_HEADS");
        return;
    }
    constexpr int STEP = minicpm5_moe_prefill_overlay::ATTN_HEAD_STEP;
    const int most = desc.num_heads - STEP;   // the NPU keeps a share
    int fixed = 0;
    if (setting != "auto") {
        for (int n = STEP; n <= most; n += STEP) if (setting == std::to_string(n)) fixed = n;
        if (!fixed) {
            return _gpu_off("MINICPM5_MOE_GPU_HEADS=" + setting + " is not auto or one of 0, " + std::to_string(STEP) + ", "
                            + std::to_string(2 * STEP) + " .. " + std::to_string(most));
        }
    }
    if (!overlay || !MINICPM5_MOE_ATTN_ON_NPU || attn_forced_host) return _gpu_off("the attention runs on the host");
    std::string why;
    gpu = minicpm5_moe_gpu_attention::create(desc, why);
    if (!gpu) return _gpu_off(why);
    try {
        _choose_gpu_heads(fixed, kv_cache, MAX_L);
    } catch (const std::exception& e) {   // the NPU did not finish: without the switch it is not used at load
        _gpu_off(e.what());
    }
    // a pair needs all heads from the GPU: only measured on one that is fast enough for the largest share
    dual_chunk = gpu && (dual.empty() ? !fixed && gpu_heads == most : dual == "1");
    if (dual_chunk) header_print("FLM", "MiniCPM5: long prompts go two chunks at a time (MINICPM5_MOE_DUAL_CHUNK=0 turns this off)");
}

/// \param fixed the share to use, 0: measure
void minicpm5_moe_prefill_context::_choose_gpu_heads(int fixed, buffer<bf16>& kv_cache, uint32_t MAX_L) {
    constexpr int STEP = minicpm5_moe_prefill_overlay::ATTN_HEAD_STEP;
    const int heads = desc.num_heads, most = heads - STEP;
    // One layer's attention at the end of a prompt of `rows` tokens. The values do not matter for
    // the time, so q is whatever the scratch holds and the cache is the empty one.
    const int rows = (int)std::min<uint32_t>(MAX_L, 16384), L = std::min(rows, minicpm5_moe_prefill_overlay::MAX_ROWS);
    overlay->prepare_attention(L, rows - L, MAX_L);
    const kv_cache_view kv = _kv_view(kv_cache, MAX_L);
    // the better of two runs; the first also builds the NPU's instructions for this share and wakes the GPU
    auto time_ms = [&](int n) {
        double best = INFINITY;
        for (int i = 0; i < 2 && (gpu || n == 0); i++) {
            gpu_heads = n;
            const host_clock::time_point t = host_clock::now();
            _npu_attention(attn_out.data(), kvq_out.data(), kvqg_stride(desc), kv, kv_cache, L, rows - L);
            best = std::min(best, std::chrono::duration<double, std::milli>(host_clock::now() - t).count());
        }
        return best;
    };
    int best = fixed;
    double best_ms = INFINITY, npu_ms = 0.0;
    if (!fixed) {
        time_ms(0);   // the first run switches the array to the attention, so the second builds instructions too
        npu_ms = time_ms(0);
        npu_us_per_pair = npu_ms * 1000.0 / ((double)L * rows);
        // one more step to the GPU as long as that helps: past the fastest share it only gets slower
        std::vector<double> ms(most / STEP + 1, INFINITY);   // by share / STEP
        ms[0] = npu_ms;
        double fastest = npu_ms;
        for (int n = STEP; n <= most && gpu; n += STEP) {
            ms[n / STEP] = time_ms(n);
            fastest = std::min(fastest, ms[n / STEP]);
            if (ms[n / STEP] > fastest * 1.05) break;
        }
        best_ms = npu_ms;
        if (fastest <= npu_ms * 0.97) {   // less than that is no more than the runs differ among themselves
            // the NPU is the main engine and the desktop needs the GPU too: the fewest heads close to the fastest
            for (best = STEP; ms[best / STEP] > std::min(fastest * 1.05, npu_ms * 0.97); best += STEP) {}
            best_ms = ms[best / STEP];
        }
        if (gpu) gpu->trim();                    // the shares tried last may have needed more memory
    }
    if (gpu && best) time_ms(best);   // allocates now, not in the first prompt
    if (!gpu) return;                 // failed on the way, and said so
    gpu_heads = best;
    if (!fixed) {
        header_print("FLM", "MiniCPM5: " << gpu->device() << " computes " << best << " of the " << heads << " attention heads (measured: "
                     << best_ms << " ms, the NPU alone " << npu_ms << " ms)");
    } else {
        header_print("FLM", "MiniCPM5: " << gpu->device() << " computes " << best << " of the " << heads << " attention heads");
    }
    if (!best) gpu.reset();
    gpu_measured = !fixed;
}

void minicpm5_moe_prefill_context::_npu_attention(bf16* out, const bf16* q, int q_stride, const kv_cache_view& kv,
                                                  buffer<bf16>& kv_cache, int L, int pos0) {
    const int heads = desc.num_heads;
    const int split = heads - _gpu_share(L, pos0);   // the NPU's heads come first
    if (split == heads || !gpu->start(q, q_stride, kv, L, pos0, split)) {
        if (split < heads) _gpu_off(gpu->error());
        overlay->attention(out, q, q_stride, kv_cache, 0, heads);
        return;
    }
    overlay->attention(out, q, q_stride, kv_cache, 0, split);
    if (!gpu->finish(out)) {
        _gpu_off(gpu->error());
        overlay->attention(out, q, q_stride, kv_cache, split, heads);
    } else if (gpu_measured && gpu->wait_us > overlay->attn_us * (heads - split) / split + GPU_PATIENCE_US) {
        // the measurement does not hold any more, for example because another program uses the GPU now
        _gpu_off("this takes longer than on the NPU");
    }
}

void minicpm5_moe_prefill_context::_begin_forward(int L) {
    _reserve(L);
    std::fill(std::begin(stage_us), std::end(stage_us), 0.0);
    if (overlay) {
        overlay->seq_us = overlay->elf_us = overlay->run_us = 0.0;
        overlay->sync_us = overlay->copy_us = overlay->mm_us = overlay->attn_us = 0.0;
    }
    if (gpu) gpu->copy_us = gpu->wait_us = 0.0;

    attn_on_npu = MINICPM5_MOE_ATTN_ON_NPU && overlay && !attn_forced_host;
    mm_on_npu = MINICPM5_MOE_MM_ON_NPU && overlay && !mm_forced_host;
    // The routed experts run on the overlay like everything else (mm_npu_min 0).
    // A run is a whole number of 256-token rounds and an expert only sees about
    // L * top_k / num_experts = L / 10 of a chunk's tokens, so short chunks are
    // mostly padding; the knob exists to measure that.
    //
    // If the knob is set, the test is the CHUNK, not the expert's own token count:
    // routing is skewed, so a hot expert could clear a per-expert threshold in one
    // prefill and miss it when the same prompt arrives in two halves, and the same
    // tokens would then take different code paths.
    experts_on_npu = mm_on_npu && L >= mm_npu_min;
}

void minicpm5_moe_prefill_context::forward(bf16* x, int L, int pos0, std::vector<minicpm5_moe_layer_buffers>& layers, uint32_t MAX_L) {
    const host_clock::time_point t0 = host_clock::now();
    _begin_forward(L);
    // the attention run is the same for every layer of this chunk (each on its own cache)
    if (attn_on_npu) overlay->prepare_attention(L, pos0, MAX_L);
    rope.build(L, desc, pos0);

    for (uint32_t layer = 0; layer < desc.num_hidden_layers; layer++) {
        _attention_block(layer, x, L, pos0, layers[layer], MAX_L);
        _experts(layer, x, L, _route(layer, x, L, layers[layer]), layers[layer]);
    }
    _print_times(L, pos0, std::chrono::duration<double, std::micro>(host_clock::now() - t0).count(), _gpu_share(L, pos0));
}

static void check_attention(const bf16* out, const bf16* q, int q_stride, const kv_cache_view& kv, int L, int pos0,
                            const minicpm5_moe_desc& desc, int gpu_heads);

bool minicpm5_moe_prefill_context::pairs(int LA, int LB, int pos0) const {
    // next to the MLP of a short B, the GPU would not get far with all of A's heads
    return dual_chunk && gpu && LB >= LA / 2 && _gpu_share(LA, pos0) > 0 && _gpu_share(LB, pos0 + LA) > 0;
}

void minicpm5_moe_prefill_context::forward_pair(bf16* xA, int LA, bf16* xB, int LB, int pos0,
                                                std::vector<minicpm5_moe_layer_buffers>& layers, uint32_t MAX_L) {
    struct chunk {
        bf16* x;
        int L, pos0;
        rope_table& table;
        bool on_gpu;   // its attention was started there
    };
    chunk A{xA, LA, pos0, rope, false}, B{xB, LB, pos0 + LA, rope_b, false};
    const host_clock::time_point t0 = host_clock::now();
    _begin_forward(std::max(LA, LB));
    experts_on_npu = mm_on_npu && std::min(LA, LB) >= mm_npu_min;
    A.table.build(A.L, desc, A.pos0);
    B.table.build(B.L, desc, B.pos0);

    const bf16* q = kvq_out.data() + desc.DK + desc.DV;
    const int stride = kvqg_stride(desc), N = desc.num_hidden_layers;
    auto start = [&](chunk& c, int layer) {
        host_clock::time_point t = host_clock::now();
        c.on_gpu = gpu && gpu->start(q, stride, _kv_view(*layers[layer].kv_cache, MAX_L), c.L, c.pos0, 0);
        if (gpu && !c.on_gpu) _gpu_off(gpu->error());
        lap(stage_us[S_ATTN], t);
    };
    auto finish = [&](chunk& c, int layer) {
        host_clock::time_point t = host_clock::now();
        buffer<bf16>& kv_cache = *layers[layer].kv_cache;
        if (c.on_gpu && !gpu->finish(attn_out.data())) {
            _gpu_off(gpu->error());
            c.on_gpu = false;
        }
        if (!c.on_gpu) {   // the GPU failed, now or before: q is still in kvq_out, and no overlay run is in flight
            overlay->prepare_attention(c.L, c.pos0, MAX_L);   // it holds one chunk's run, and the chunks take turns
            overlay->attention(attn_out.data(), q, stride, kv_cache, 0, desc.num_heads);
        }
        if (attn_check) check_attention(attn_out.data(), q, stride, _kv_view(kv_cache, MAX_L), c.L, c.pos0, desc,
                                        c.on_gpu ? desc.num_heads : 0);
        lap(stage_us[S_ATTN], t);
        _attention_out(layer, c.x, c.L, layers[layer]);
    };
    double experts_us = 0.0;   // what the GPU had to itself
    // the MLP of `mlp` in `layer`, and next to it the attention of `attn` in `attn_layer`
    auto overlap = [&](chunk& mlp, int layer, chunk& attn, int attn_layer) {
        const bool more = attn_layer < N;
        if (more) _attention_in(attn_layer, attn.x, attn.L, attn.pos0, attn.table, layers[attn_layer], MAX_L);
        // Before the GPU starts: next to it the router takes 3 times as long, 13 ms more a layer, and
        // the GPU has more time than it needs for all but the last chunks of a long context.
        const std::vector<expert_task> tasks = _route(layer, mlp.x, mlp.L, layers[layer]);
        if (more) start(attn, attn_layer);
        host_clock::time_point t = host_clock::now();
        _experts(layer, mlp.x, mlp.L, tasks, layers[layer]);
        lap(experts_us, t);
        if (more) finish(attn, attn_layer);
    };

    _attention_in(0, A.x, A.L, A.pos0, A.table, layers[0], MAX_L);
    start(A, 0);
    finish(A, 0);
    for (int layer = 0; layer < N; layer++) {
        overlap(A, layer, B, layer);
        overlap(B, layer, A, layer + 1);
    }
    _print_times(LA + LB, pos0, std::chrono::duration<double, std::micro>(host_clock::now() - t0).count(), desc.num_heads);

    // Giving some heads back to the NPU saves the GPU that share of its time, but then the experts wait for
    // the attention again: better once the GPU is this far behind, in a long context or next to a game.
    // It must not wait longer than the NPU alone would need for the attention of both chunks either.
    const double one_chunk_us = experts_us * gpu_heads / (desc.num_heads - gpu_heads);
    const double npu_alone_us = npu_us_per_pair * N * ((double)LA * (pos0 + LA) + (double)LB * (pos0 + LA + LB));
    if (gpu && gpu_measured && gpu->wait_us > std::min(one_chunk_us, npu_alone_us) + 2 * GPU_PATIENCE_US) {
        header_print_r("FLM", "MiniCPM5: one prompt chunk at a time from now on, the GPU does not keep up with two");
        dual_chunk = false;
    }
}

void minicpm5_moe_prefill_context::_print_times(int L, int pos0, double total, int gpu_share) const {
    if (time_host) {
        static const char* names[S_COUNT] = {"rms norm", "dequant_mm k|v|q|gate, o", "rope + kv store + gate",
                                             "attention", "dequant_mm shared expert", "router",
                                             "dequant_mm routed experts", "glu + residual + gather", "kv cache sync",
                                             "batched experts: gather", "batched experts: weighted sum"};
        std::cout << "[minicpm5_moe prefill] " << L << " tokens at " << pos0 << ": " << total / 1000.0 << " ms ("
                  << total / L / 1000.0 << " ms/token), attention on " << (attn_on_npu ? "NPU" : "host")
                  << ", dequant_mm on " << (mm_on_npu ? "NPU" : "host")
                  << ", routed experts on " << (experts_on_npu ? "NPU" : "host")
                  << " (chunk " << L << (L >= mm_npu_min ? " >= " : " < ") << mm_npu_min << ")" << std::endl;
        for (int s = 0; s < S_COUNT; s++) {
            std::cout << "    " << names[s] << ": " << stage_us[s] / 1000.0 << " ms" << std::endl;
        }
        if (overlay) {
            std::cout << "    (of the routed experts: writing batched runs " << overlay->seq_us / 1000.0 << " ms, their ELF "
                      << overlay->elf_us / 1000.0 << " ms, the runs " << overlay->run_us / 1000.0 << " ms)" << std::endl;
            std::cout << "    (overlay: BO syncs " << overlay->sync_us / 1000.0 << " ms, copies " << overlay->copy_us / 1000.0
                      << " ms, dequant_mm runs " << overlay->mm_us / 1000.0 << " ms, attention runs "
                      << overlay->attn_us / 1000.0 << " ms)" << std::endl;
        }
        if (gpu) {
            std::cout << "    (GPU: " << gpu_share << " attention heads, copies " << gpu->copy_us / 1000.0
                      << " ms, waited for it " << gpu->wait_us / 1000.0 << " ms)" << std::endl;
        }
    }
}

/// A routed expert's blocks alternate between two channel streams; the run walks
/// them from the same start, so only the stride goes with it (channel_bytes).
/// part_offset picks the expert's up|gate or down part inside each stream.
size_t minicpm5_moe_prefill_context::_w_offset(const q4k_matrix& w, const minicpm5_moe_layer_buffers& buf) const {
    const bool experts = w.kind == q4k_matrix::expert_channels;
    return (size_t)(w.base - buf.proj->data()) + (experts ? w.part_offset : 0);
}

void minicpm5_moe_prefill_context::_mm(bf16* y, const q4k_matrix& w, const bf16* x, int L, minicpm5_moe_layer_buffers& buf) {
    const bool experts = w.kind == q4k_matrix::expert_channels;
    if (!mm_on_npu || (experts && !experts_on_npu) || !minicpm5_moe_prefill_overlay::fits(w.K, w.N)) {
        dequant_mm(y, w, x, L);
        return;
    }
    overlay->dequant_mm(y, x, L, *buf.proj, _w_offset(w, buf), w.K, w.N,
                        experts ? w.channel_bytes : 0);

    // MC5_MM_CHECK=1: the same product on the host, reported per shape
    if (mm_check) {
        std::vector<bf16> ref((size_t)L * w.N);
        dequant_mm(ref.data(), w, x, L);
        double dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < ref.size(); i++) {
            const double a = (double)y[i], b = (double)ref[i];
            dot += a * b; na += a * a; nb += b * b;
        }
        const double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
        // a biased rounding shows up as a non-zero mean difference; plain noise does not
        double sum_d = 0, sum_abs = 0, sum_ref_abs = 0;
        for (size_t i = 0; i < ref.size(); i++) {
            const double d = (double)y[i] - (double)ref[i];
            sum_d += d; sum_abs += std::fabs(d); sum_ref_abs += std::fabs((double)ref[i]);
        }
        const double n = (double)ref.size();
        std::cout << "[minicpm5_moe mm] L " << L << ", " << w.K << " -> " << w.N << ", w_offset " << _w_offset(w, buf)
                  << ": cos " << cos << " mean_diff " << sum_d / n
                  << " mean_|diff| " << sum_abs / n << " mean_|ref| " << sum_ref_abs / n
                  << (cos > 0.99 ? "  OK" : "  BAD") << std::endl;
        // MC5_MM_CHECK=2: run the NPU but carry the host's numbers forward, so a
        // failure here means the run disturbs something else, not its own answer
        if (mm_check > 1) memcpy(y, ref.data(), ref.size() * sizeof(bf16));
    }
}

/// \brief MC5_ATTN_CHECK: `out` against the host's attention, the NPU's heads and the GPU's apart
static void check_attention(const bf16* out, const bf16* q, int q_stride, const kv_cache_view& kv, int L, int pos0,
                            const minicpm5_moe_desc& desc, int gpu_heads) {
    const int heads = desc.num_heads, split = heads - gpu_heads;
    std::vector<bf16> ref((size_t)L * desc.DQ);
    attention(ref.data(), q, q_stride, kv, L, pos0, heads, desc.num_kv_heads);
    double dot[2] = {}, na[2] = {}, nb[2] = {};   // the NPU's heads, the GPU's
    for (size_t i = 0; i < ref.size(); i++) {
        const int part = (int)(i % desc.DQ / desc.DH) >= split;
        const double a = (double)out[i], b = (double)ref[i];
        dot[part] += a * b; na[part] += a * a; nb[part] += b * b;
    }
    std::cout << "[minicpm5_moe attention] " << L << " rows at " << pos0 << ": " << split << " NPU heads cos "
              << dot[0] / std::sqrt(na[0] * nb[0]);
    if (gpu_heads) std::cout << ", " << gpu_heads << " GPU heads cos " << dot[1] / std::sqrt(na[1] * nb[1]);
    std::cout << std::endl;
}

void minicpm5_moe_prefill_context::_attention_in(int layer, const bf16* x, int L, int pos0, const rope_table& table,
                                                 minicpm5_moe_layer_buffers& buf, uint32_t MAX_L) {
    const minicpm5_moe_layer_def& W = desc.layer_def(layer);
    const int D = desc.D;
    host_clock::time_point t = host_clock::now();

    const bf16* in_norm = reinterpret_cast<const bf16*>((const u8*)buf.rms->data() + W.input_layer_norm.offset);
    rms_norm(xn.data(), x, in_norm, L, D, desc.rms_norm_eps);
    lap(stage_us[S_NORM], t);

    _mm(kvq_out.data(), kvqg(layer, *buf.proj), xn.data(), L, buf);
    lap(stage_us[S_MM_ATTN], t);

    const kv_cache_view kv = _kv_view(*buf.kv_cache, MAX_L);
    // rows before pos0 may have come from the NPU: see them before writing ours
    if (pos0 > 0) buf.kv_cache->sync_from_device();
    lap(stage_us[S_SYNC], t);
    rope_store_kv(kvq_out.data(), L, desc, table, kv, pos0);
    // Nothing to clean up past our rows: the engine keeps everything at or past the
    // context length zero (minicpm5_moe_npu::Impl::set_context_length), so the round the
    // attention reads beyond this chunk is already zeros.
    lap(stage_us[S_ROPE_KV], t);
    buf.kv_cache->sync_to_device();    // the decode overlay reads them next
    lap(stage_us[S_SYNC], t);
}

void minicpm5_moe_prefill_context::_attention_block(int layer, bf16* x, int L, int pos0, minicpm5_moe_layer_buffers& buf, uint32_t MAX_L) {
    _attention_in(layer, x, L, pos0, rope, buf, MAX_L);
    host_clock::time_point t = host_clock::now();
    const kv_cache_view kv = _kv_view(*buf.kv_cache, MAX_L);
    // q is the third part of each k|v|q|gate row
    const int stride = kvqg_stride(desc);
    if (attn_on_npu) {
        _npu_attention(attn_out.data(), kvq_out.data() + desc.DK + desc.DV, stride, kv, *buf.kv_cache, L, pos0);
        if (attn_check) check_attention(attn_out.data(), kvq_out.data() + desc.DK + desc.DV, stride, kv, L, pos0, desc, _gpu_share(L, pos0));
    } else {
        attention(attn_out.data(), kvq_out.data() + desc.DK + desc.DV, stride, kv, L, pos0, desc.num_heads, desc.model_kv_heads);
    }
    lap(stage_us[S_ATTN], t);
    _attention_out(layer, x, L, buf);
}

void minicpm5_moe_prefill_context::_attention_out(int layer, bf16* x, int L, minicpm5_moe_layer_buffers& buf) {
    host_clock::time_point t = host_clock::now();
    attn_gate(attn_out.data(), kvq_out.data(), L, desc);
    lap(stage_us[S_ROPE_KV], t);

    _mm(proj_out.data(), o(layer, *buf.proj), attn_out.data(), L, buf);
    lap(stage_us[S_MM_ATTN], t);
    add_rows(x, proj_out.data(), (size_t)L * desc.D);
    lap(stage_us[S_GLU_ADD], t);
}

std::vector<expert_task> minicpm5_moe_prefill_context::_route(int layer, const bf16* x, int L, const minicpm5_moe_layer_buffers& buf) {
    const minicpm5_moe_layer_def& Wd = desc.layer_def(layer);
    const bool dense = desc.layer_kind(layer) == minicpm5_moe_layer_kind::dense;
    const int D = desc.D;
    host_clock::time_point t = host_clock::now();
    const u8* rms = (const u8*)buf.rms->data();
    rms_norm(xn.data(), x, reinterpret_cast<const bf16*>(rms + Wd.post_attntion_norm.offset), L, D, desc.rms_norm_eps);
    lap(stage_us[S_NORM], t);

    std::vector<expert_task> tasks;
    if (dense) {
        // layer 0: its MLP is experts 0..15, every token, weight 1; no router and
        // no shared expert (the decode router fixes the same experts)
        for (uint32_t e = 0; e < Wd.experts; e++) {
            expert_task task;
            task.expert = (int)e;
            task.tokens.resize(L);
            std::iota(task.tokens.begin(), task.tokens.end(), 0);
            task.weights.assign(L, 1.0f);
            tasks.push_back(std::move(task));
        }
        std::fill(moe_sum.begin(), moe_sum.begin() + (size_t)L * D, 0.0f);
        lap(stage_us[S_ROUTER], t);
    } else {
        // router on the host: fp32 logits, sigmoid, top 16 of score + bias
        router_logits(logits.data(), xn.data(), reinterpret_cast<const bf16*>(rms + Wd.ffn_gate_inp.offset),
                      L, D, desc.num_experts);
        tasks = route(logits.data(), *buf.router_bias, L, desc.num_experts, desc.top_k, desc.router_scaling);
        lap(stage_us[S_ROUTER], t);
    }
    return tasks;
}

void minicpm5_moe_prefill_context::_experts(int layer, bf16* x, int L, const std::vector<expert_task>& tasks, minicpm5_moe_layer_buffers& buf) {
    const bool dense = desc.layer_kind(layer) == minicpm5_moe_layer_kind::dense;
    const int D = desc.D, W = desc.expert_width;
    host_clock::time_point t = host_clock::now();
    if (experts_on_npu && !mm_check) {
        _moe_batched(layer, L, tasks, dense, buf);   // times its own stages
        t = host_clock::now();
        add_rows_f32(x, moe_sum.data(), (size_t)L * D);
        lap(stage_us[S_GLU_ADD], t);
        return;
    }

    if (!dense) {
        // shared expert: every token, weight 1; starts the fp32 sum
        _mm(fused.data(), up_gate(layer, *buf.proj), xn.data(), L, buf);
        lap(stage_us[S_MM_MLP], t);
        silu_glu(hid.data(), fused.data(), L, W, minicpm5_moe_desc::SHARED_ROWS_PER_ROUND);
        lap(stage_us[S_GLU_ADD], t);
        _mm(proj_out.data(), down(layer, *buf.proj), hid.data(), L, buf);
        lap(stage_us[S_MM_MLP], t);
        for (size_t i = 0; i < (size_t)L * D; i++) moe_sum[i] = (float)proj_out[i];
        lap(stage_us[S_GLU_ADD], t);
    }

    // routed experts, one at a time (the host path, and MC5_MM_CHECK): each runs on
    // its own tokens only, gathered into a dense block, then scattered back with its
    // weight. _moe_batched is the same arithmetic with all experts in two NPU runs.
    std::vector<bf16> xe, fe, he, ye;
    for (const expert_task& task : tasks) {
        const int n = (int)task.tokens.size();
        // layer 0 sends every token: its input block is xn itself
        const bool all_tokens = n == L;
        const bf16* xin = xn.data();
        if (!all_tokens) {
            xe.resize((size_t)n * D);
            for (int i = 0; i < n; i++) {
                memcpy(xe.data() + (size_t)i * D, xn.data() + (size_t)task.tokens[i] * D, D * sizeof(bf16));
            }
            xin = xe.data();
        }
        fe.resize((size_t)n * 2 * W);
        he.resize((size_t)n * W);
        ye.resize((size_t)n * D);
        lap(stage_us[S_GLU_ADD], t);
        _mm(fe.data(), expert_up_gate(layer, task.expert, *buf.proj), xin, n, buf);
        lap(stage_us[S_MM_EXPERT], t);
        silu_glu(he.data(), fe.data(), n, W, minicpm5_moe_desc::EXPERT_ROWS_PER_ROUND);
        lap(stage_us[S_GLU_ADD], t);
        _mm(ye.data(), expert_down(layer, task.expert, *buf.proj), he.data(), n, buf);
        lap(stage_us[S_MM_EXPERT], t);
        // a token appears once per expert, so rows never collide inside one task
        prefill_pool().run(n, [&](int64_t i0, int64_t i1, int) {
            for (int64_t i = i0; i < i1; i++) {
                float* acc = moe_sum.data() + (size_t)task.tokens[i] * D;
                const bf16* y = ye.data() + (size_t)i * D;
                for (int d = 0; d < D; d++) acc[d] += task.weights[i] * (float)y[d];
            }
        });
        lap(stage_us[S_GLU_ADD], t);
    }
    add_rows_f32(x, moe_sum.data(), (size_t)L * D);
    lap(stage_us[S_GLU_ADD], t);
}

void minicpm5_moe_prefill_context::_moe_batched(int layer, int L, const std::vector<expert_task>& tasks, bool dense,
                                                minicpm5_moe_layer_buffers& buf) {
    using overlay_t = minicpm5_moe_prefill_overlay;
    const int D = desc.D, W = desc.expert_width;
    host_clock::time_point t = host_clock::now();

    // One job per matrix: the shared expert first (MoE layers; every token), then the
    // routed experts in task order. Each job owns overlay_t::dq_rows(n) rows of the batch
    // buffers; its padding rows hold whatever was there (their outputs are never read).
    struct job_t {
        int task;          // index into tasks, -1: the shared expert
        int n;             // its tokens
        int row;           // first row in the batch buffers
        q4k_matrix ug, dn;
    };
    std::vector<job_t> jobs;
    if (!dense) jobs.push_back({-1, L, 0, up_gate(layer, *buf.proj), down(layer, *buf.proj)});
    for (int k = 0; k < (int)tasks.size(); k++) {
        jobs.push_back({k, (int)tasks[k].tokens.size(), 0, expert_up_gate(layer, tasks[k].expert, *buf.proj),
                        expert_down(layer, tasks[k].expert, *buf.proj)});
    }
    auto glu_piece = [](const job_t& job) {
        return job.task < 0 ? minicpm5_moe_desc::SHARED_ROWS_PER_ROUND : minicpm5_moe_desc::EXPERT_ROWS_PER_ROUND;
    };

    // each token's routed rows, in task order: the order the per-expert path adds them in
    std::vector<int> first(L + 1, 0), at(L);
    for (const expert_task& task : tasks)
        for (int tok : task.tokens) first[tok + 1]++;
    for (int l = 0; l < L; l++) first[l + 1] += first[l];
    std::vector<std::pair<int, int>> entry(first[L]);   // (job, row within the job)
    std::copy(first.begin(), first.end() - 1, at.begin());
    for (int j = 0; j < (int)jobs.size(); j++) {
        if (jobs[j].task < 0) continue;
        const expert_task& task = tasks[jobs[j].task];
        for (int i = 0; i < (int)task.tokens.size(); i++) entry[at[task.tokens[i]]++] = {j, i};
    }
    std::copy(first.begin(), first.end() - 1, at.begin());   // now each token's next entry
    lap(stage_us[S_GATHER], t);

    // Jobs go in about batch_groups groups of equal rows, consecutive in task order
    // (so every token still adds its experts in the same order), pipelined: while
    // the NPU runs one group's projection, the host works on another group.
    //   NPU:  U0 U1 D0 U2 D1 .. U(G-1) D(G-2) D(G-1)     (U: up_gate + GLU, D: down)
    //   host: during D(g) scatter(g-1), then gather(g+2)
    // U writes the GLU's output itself (y = silu(gate) * up). MINICPM5_MOE_HOST_GLU=1:
    // U writes up|gate and the host does the GLU during U(g+1), as the per-expert path.
    // x (and the down output) has 3 buffer sets (g % 3), the up_gate and GLU
    // outputs 2 (g % 2): no run touches a buffer the host is using.
    struct group_t {
        int j0, j1, rows;
        std::vector<std::pair<int, int>> rows_of;   // (job, row within the job) per real row
        std::vector<overlay_t::dq_job> ug, dn;
    };
    std::vector<group_t> groups;
    {
        int total = 0;
        for (const job_t& job : jobs) total += overlay_t::dq_rows(job.n);
        const int target = (total + batch_groups - 1) / std::max(1, batch_groups);
        for (int j0 = 0; j0 < (int)jobs.size();) {
            group_t g{j0, j0, 0, {}, {}, {}};
            while (g.j1 < (int)jobs.size() && (g.j1 == j0 || g.rows < target)) {
                const int j = g.j1++;
                job_t& job = jobs[j];
                const bool experts = job.task >= 0;
                job.row = g.rows;
                g.ug.push_back({g.rows, job.n, _w_offset(job.ug, buf), experts ? job.ug.channel_bytes : 0,
                                host_glu ? 0 : glu_piece(job)});
                g.dn.push_back({g.rows, job.n, _w_offset(job.dn, buf), experts ? job.dn.channel_bytes : 0});
                for (int i = 0; i < job.n; i++) g.rows_of.push_back({j, i});
                g.rows += overlay_t::dq_rows(job.n);
            }
            j0 = g.j1;
            groups.push_back(std::move(g));
        }
    }
    const int G = (int)groups.size();

    // buffers: grown here, before any run uses them
    std::vector<buffer<bf16>*> xs(G), fs(G, nullptr), hs(G);
    {
        size_t need[SETS] = {};
        for (int g = 0; g < G; g++) {
            const size_t rows = groups[g].rows;
            need[X_SET + g % 3] = std::max(need[X_SET + g % 3], rows * D);
            if (host_glu) need[F_SET + g % 2] = std::max(need[F_SET + g % 2], rows * 2 * W);
            need[H_SET + g % 2] = std::max(need[H_SET + g % 2], rows * W);
        }
        for (int i = 0; i < SETS; i++)
            if (need[i]) overlay->batch_buffer(i, need[i]);
        for (int g = 0; g < G; g++) {
            xs[g] = &overlay->batch_buffer(X_SET + g % 3, 0);
            if (host_glu) fs[g] = &overlay->batch_buffer(F_SET + g % 2, 0);
            hs[g] = &overlay->batch_buffer(H_SET + g % 2, 0);
        }
    }

    // every run (U(g): slot 2g, D(g): 2g + 1) is written on one thread, in NPU order,
    // from the start; each run waits for its own
    overlay->batch_slots(2 * G);
    std::vector<int> order{0};
    for (int g = 0; g < G; g++) {
        if (g + 1 < G) order.push_back(2 * (g + 1));
        order.push_back(2 * g + 1);
    }
    std::vector<std::promise<void>> prepared(2 * G);
    std::vector<std::shared_future<void>> ready;
    for (std::promise<void>& p : prepared) ready.push_back(p.get_future().share());
    const int first_op = overlay->current_op();
    std::future<void> writer = std::async(std::launch::async, [&] {
        for (size_t k = 0; k < order.size(); k++) {
            const int id = order[k];
            try {
                const group_t& gr = groups[id / 2];
                if (id % 2 == 0) {
                    overlay->prepare_batch(id, gr.ug, D, 2 * W, id == 0 ? first_op : overlay_t::after(overlay_t::OP_DQ),
                                           !host_glu);
                } else {
                    overlay->prepare_batch(id, gr.dn, W, D, overlay_t::after(overlay_t::OP_DQ));
                }
                prepared[id].set_value();
            } catch (...) {
                for (; k < order.size(); k++) prepared[order[k]].set_exception(std::current_exception());
                return;
            }
        }
    });

    // Syncs: x is flushed by gather and the down output invalidated by scatter, on
    // this thread while the NPU runs another projection; the hidden rows are the
    // NPU's alone (fused GLU), so they are never synced (host GLU: by the runs).
    std::future<void> npu;   // the run in flight
    auto launch = [&](int id, buffer<bf16>* y, buffer<bf16>* x, unsigned sync) {
        npu = std::async(std::launch::async, [&, id, y, x, sync] {
            ready[id].get();
            overlay->run_batch(id, *y, *x, *buf.proj, sync);
        });
    };
    const unsigned up_sync = host_glu ? overlay_t::SYNC_Y : overlay_t::SYNC_NONE;
    const unsigned down_sync = host_glu ? overlay_t::SYNC_X : overlay_t::SYNC_NONE;
    auto wait_npu = [&] {
        npu.get();
        lap(stage_us[S_MM_EXPERT], t);
    };

    // gather: each real row is its token's normed input. Streaming stores: the host
    // never reads these rows back, and the flush then finds no dirty line
    assert((D * sizeof(bf16)) % 64 == 0);
    auto gather = [&](int g) {
        const group_t& gr = groups[g];
        bf16* xd = xs[g]->data();
        assert(reinterpret_cast<uintptr_t>(xd) % 64 == 0);
        prefill_pool().run((int64_t)gr.rows_of.size(), [&](int64_t r0, int64_t r1, int) {
            for (int64_t r = r0; r < r1; r++) {
                const job_t& job = jobs[gr.rows_of[r].first];
                const int i = gr.rows_of[r].second;
                const int tok = job.task < 0 ? i : tasks[job.task].tokens[i];
                const __m512i* src = reinterpret_cast<const __m512i*>(xn.data() + (size_t)tok * D);
                __m512i* dst = reinterpret_cast<__m512i*>(xd + (size_t)(job.row + i) * D);
                for (size_t k = 0; k < D * sizeof(bf16) / 64; k++) _mm512_stream_si512(dst + k, _mm512_loadu_si512(src + k));
            }
            _mm_sfence();
        });
        xs[g]->sync_to_device((size_t)gr.rows * D);
        lap(stage_us[S_GATHER], t);
    };
    // host GLU per row (MINICPM5_MOE_HOST_GLU); the shared expert's up|gate slabs are
    // wider than a routed one's
    auto glu = [&](int g) {
        if (!host_glu) return;
        const group_t& gr = groups[g];
        const bf16* fd = fs[g]->data();
        bf16* hd = hs[g]->data();
        prefill_pool().run((int64_t)gr.rows_of.size(), [&](int64_t r0, int64_t r1, int) {
            for (int64_t r = r0; r < r1; r++) {
                const job_t& job = jobs[gr.rows_of[r].first];
                const size_t row = (size_t)job.row + gr.rows_of[r].second;
                silu_glu_row(hd + row * W, fd + row * 2 * W, W, glu_piece(job));
            }
        });
        lap(stage_us[S_GLU_ADD], t);
    };
    // scatter: the shared expert (if in this group) starts each token's fp32 sum,
    // then the token's routed rows of this group, weighted, in task order
    auto scatter = [&](int g) {
        const group_t& gr = groups[g];
        xs[g]->sync_from_device((size_t)gr.rows * D);
        const bf16* yd = xs[g]->data();
        const bool shared_here = jobs[gr.j0].task < 0;
        prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
            for (int64_t l = l0; l < l1; l++) {
                float* acc = moe_sum.data() + (size_t)l * D;
                if (shared_here) {
                    const bf16* y = yd + (size_t)(jobs[gr.j0].row + l) * D;
                    for (int d = 0; d < D; d += 16) _mm512_storeu_ps(acc + d, load_bfloat16_to_m512(y + d));
                }
                for (; at[l] < first[l + 1] && entry[at[l]].first < gr.j1; at[l]++) {
                    const job_t& job = jobs[entry[at[l]].first];
                    const int i = entry[at[l]].second;
                    const __m512 w = _mm512_set1_ps(tasks[job.task].weights[i]);
                    const bf16* y = yd + (size_t)(job.row + i) * D;
                    for (int d = 0; d < D; d += 16)
                        _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(w, load_bfloat16_to_m512(y + d), _mm512_loadu_ps(acc + d)));
                }
            }
        });
        lap(stage_us[S_SCATTER], t);
    };
    // MC5_BATCH_CHECK=1: a finished run against the host (dequant_mm, silu_glu) on
    // the same inputs, cosine per group; U(g) while xs[g] is still its input, D(g)
    // while hs[g] still is
    auto check = [&](int g, bool up) {
        if (!batch_check) return;
        const group_t& gr = groups[g];
        for (buffer<bf16>* b : {xs[g], fs[g], hs[g]})   // the runs leave some unsynced
            if (b) b->sync_from_device();
        double dot = 0, na = 0, nb = 0;
        std::vector<bf16> ref, f;
        for (int j = gr.j0; j < gr.j1; j++) {
            const job_t& job = jobs[j];
            const size_t n = job.n;
            const bf16* got;
            size_t cols;
            if (up) {
                f.resize(n * 2 * W);
                dequant_mm(f.data(), job.ug, xs[g]->data() + (size_t)job.row * D, job.n);
                if (host_glu) {
                    ref = f;
                    cols = 2 * W;
                    got = fs[g]->data() + (size_t)job.row * cols;
                } else {
                    ref.resize(n * W);
                    silu_glu(ref.data(), f.data(), job.n, W, glu_piece(job));
                    cols = W;
                    got = hs[g]->data() + (size_t)job.row * cols;
                }
            } else {
                ref.resize(n * D);
                dequant_mm(ref.data(), job.dn, hs[g]->data() + (size_t)job.row * W, job.n);
                cols = D;
                got = xs[g]->data() + (size_t)job.row * cols;
            }
            for (size_t i = 0; i < n * cols; i++) {
                const double a = (double)got[i], b = (double)ref[i];
                dot += a * b; na += a * a; nb += b * b;
            }
        }
        const double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
        std::cout << "[minicpm5_moe batch] layer " << layer << " group " << g << (up ? " up_gate" : " down")
                  << (up && !host_glu ? "+glu" : "") << ", " << gr.j1 - gr.j0 << " matrices, " << gr.rows
                  << " rows: cos " << cos << (cos > 0.99 ? "  OK" : "  BAD") << std::endl;
        t = host_clock::now();
    };

    // U(g) writes the hidden rows (fused GLU) or the up|gate rows (host GLU)
    auto up_out = [&](int g) { return host_glu ? fs[g] : hs[g]; };
    gather(0);
    launch(0, up_out(0), xs[0], up_sync);
    if (G > 1) gather(1);
    wait_npu();
    check(0, true);
    for (int g = 0; g < G; g++) {
        if (g + 1 < G) launch(2 * (g + 1), up_out(g + 1), xs[g + 1], up_sync);
        glu(g);
        if (g + 1 < G) {
            wait_npu();
            check(g + 1, true);
        }
        launch(2 * g + 1, xs[g], hs[g], down_sync);   // down into the x buffer, which up_gate is done with
        if (g >= 1) scatter(g - 1);
        if (g + 2 < G) gather(g + 2);
        wait_npu();
        check(g, false);
    }
    scatter(G - 1);
    writer.get();
}

// =============================================================================
// layout self-check (MC5_CHECK_LAYOUT=1)
// =============================================================================
namespace {
/// \brief compares every block of `view` with the q4nx blocks it came from
/// \param map logical row block -> (source tensor [row block][column block], its row block)
template <typename Map>
size_t compare_view(const q4k_matrix& view, Map map) {
    size_t bad = 0;
    alignas(64) u8 plain[Q4K_BLOCK];
    for (int rb = 0; rb < view.row_blocks(); rb++) {
        const auto [src, src_rb] = map(rb);
        for (int cb = 0; cb < view.blocks_per_row(); cb++) {
            const u8* got = view.block(rb, cb);
            if (view.relaid) {
                q4k_unrelayout(plain, got);
                got = plain;
            }
            const u8* want = src->data() + ((size_t)src_rb * view.blocks_per_row() + cb) * Q4K_BLOCK;
            bad += memcmp(got, want, Q4K_BLOCK) != 0;
        }
    }
    return bad;
}

/// \brief row block rb of an [up slab | gate slab]-interleaved matrix -> (up or gate, row block)
std::pair<const buffer<u8>*, int> interleaved(int rb, int slab_rows, const buffer<u8>* up, const buffer<u8>* gate, int first_rb) {
    const int per = slab_rows / Q4K_ROWS;            // row blocks per slab
    const int piece = rb / (2 * per), within = rb % (2 * per);
    return within < per ? std::make_pair(up, first_rb + piece * per + within)
                        : std::make_pair(gate, first_rb + piece * per + within - per);
}
}  // namespace

size_t minicpm5_moe_prefill_context::check_layout(int layer, Q4NX& q4nx, const buffer<u8>& proj) const {
    const bool dense = desc.layer_kind(layer) == minicpm5_moe_layer_kind::dense;
    const minicpm5_moe_layer_def& W = desc.layer_def(layer);
    const std::string prefix = "model.layer." + std::to_string(layer) + ".";
    auto load = [&](const std::string& name) {
        buffer<u8> b;
        q4nx.load_weights(b, name);
        return b;
    };
    auto load_w = [&](const weight_desc_t& w) { return load(const_cast<weight_desc_t&>(w).format_name(layer)); };
    size_t bad = 0;

    // k | v | q | gate; k and v hold each model KV head twice
    buffer<u8> k = load_w(W.attn_k), v = load_w(W.attn_v), q = load_w(W.attn_q), g = load_w(W.attn_gate);
    const int head_rbs = desc.DH / Q4K_ROWS;
    const int dup = desc.num_kv_heads / desc.model_kv_heads;
    const int k_rbs = desc.DK / Q4K_ROWS, v_rbs = desc.DV / Q4K_ROWS, q_rbs = desc.DQ / Q4K_ROWS;
    auto kv_rb = [&](int rb) { return (rb / head_rbs) / dup * head_rbs + rb % head_rbs; };
    bad += compare_view(kvqg(layer, proj), [&](int rb) {
        if (rb < k_rbs) return std::make_pair(&k, kv_rb(rb));
        if (rb < k_rbs + v_rbs) return std::make_pair(&v, kv_rb(rb - k_rbs));
        if (rb < k_rbs + v_rbs + q_rbs) return std::make_pair(&q, rb - k_rbs - v_rbs);
        return std::make_pair(&g, rb - k_rbs - v_rbs - q_rbs);
    });
    buffer<u8> wo = load_w(W.attn_output);
    bad += compare_view(o(layer, proj), [&](int rb) { return std::make_pair(&wo, rb); });

    // shared expert (layer 0 has none)
    if (!dense) {
        buffer<u8> up = load_w(W.ffn_up_shexp), gate = load_w(W.ffn_gate_shexp), dn = load_w(W.ffn_down_shexp);
        bad += compare_view(up_gate(layer, proj), [&](int rb) {
            return interleaved(rb, minicpm5_moe_desc::SHARED_ROWS_PER_ROUND, &up, &gate, 0);
        });
        bad += compare_view(down(layer, proj), [&](int rb) { return std::make_pair(&dn, rb); });
    }

    // routed experts: stacked in the q4nx tensors, expert e = row blocks e * (rows / 32) ..
    // Layer 0's MLP is cut the same way: up / gate rows e * 512 .. are expert e, and its
    // down [D][8192] is re-cut here into per-expert [D][512] matrices, stacked.
    buffer<u8> eu, eg, ed;
    if (dense) {
        eu = load(prefix + "mlp.up_proj.weight");
        eg = load(prefix + "mlp.gate_proj.weight");
        buffer<u8> dd = load(prefix + "mlp.down_proj.weight");
        const size_t piece = (size_t)desc.expert_width / Q4K_COLS * Q4K_BLOCK;
        ed = buffer<u8>(dd.size());
        u8* dst = ed.data();
        for (uint32_t e = 0; e < W.experts; e++) {
            for (uint32_t rb = 0; rb < desc.D / Q4K_ROWS; rb++) {
                memcpy(dst, dd.data() + ((size_t)rb * W.experts + e) * piece, piece);
                dst += piece;
            }
        }
    } else {
        eu = load_w(W.ffn_up_exps);
        eg = load_w(W.ffn_gate_exps);
        ed = load_w(W.ffn_down_exps);
    }
    const int ug_rbs = desc.expert_width / Q4K_ROWS, d_rbs = desc.D / Q4K_ROWS;
    for (int e = 0; e < (int)W.experts; e++) {
        bad += compare_view(expert_up_gate(layer, e, proj), [&](int rb) {
            return interleaved(rb, minicpm5_moe_desc::EXPERT_ROWS_PER_ROUND, &eu, &eg, e * ug_rbs);
        });
        bad += compare_view(expert_down(layer, e, proj), [&](int rb) { return std::make_pair(&ed, e * d_rbs + rb); });
    }
    return bad;
}
