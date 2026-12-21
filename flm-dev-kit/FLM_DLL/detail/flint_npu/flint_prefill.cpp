// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file flint_prefill.cpp
/// \brief Batched prefill of Flint 1.1 (40B-A2.5B), see flint_prefill.hpp
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <iostream>
#include "flint_prefill.hpp"

using namespace flint_cpu;

namespace {
const bool time_host = std::getenv("FLINT_TIME_HOST") != nullptr;
// FLINT_ATTN_HOST / FLINT_MM_HOST = 1: that stage on the host instead (for comparisons)
const bool attn_forced_host = std::getenv("FLINT_ATTN_HOST") != nullptr;
const bool mm_forced_host = std::getenv("FLINT_MM_HOST") != nullptr;
// A projection run binds the activation buffers themselves instead of staging them
// through the overlay's mm_x / mm_y. FLINT_DIRECT_BIND is a per-side mask, one bit
// each for the kvq run's y and x and the o projection's y and x, so a side can be put
// back on the staging path on its own; 0 is the old behaviour throughout.
enum { BIND_KVQ_Y = 1, BIND_KVQ_X = 2, BIND_O_Y = 4, BIND_O_X = 8, BIND_ATTN_O = 16, BIND_ALL = 31 };
const int direct_bind = std::getenv("FLINT_DIRECT_BIND") ? std::atoi(std::getenv("FLINT_DIRECT_BIND")) : BIND_ALL;
// FLINT_SUBMIT_AHEAD: batched expert runs the dispatch thread may have on the stream
// at once. 1 is submit-then-drain, which is what this always did. Above 1 the win is
// that the next run's record+flush happens while the device runs the previous one;
// the drain itself cannot be split, see FLINT_POINT_WAIT.
const int submit_ahead = std::max(1, std::getenv("FLINT_SUBMIT_AHEAD")
                                     ? std::atoi(std::getenv("FLINT_SUBMIT_AHEAD")) : 1);
// FLINT_POINT_WAIT=1: drain each run by its own timeline point instead of draining
// the whole stream. OFF, and it is not a knob to turn on: hrx_stream_wait_on() takes
// the position hrx_stream_get_timeline_position() reports, and that position does not
// cover work that hrx_stream_flush() has only just submitted -- the wait returns
// before the device has written the output. It is kept because the plumbing is right
// and only the primitive is missing; see task.md.
const bool point_wait = std::getenv("FLINT_POINT_WAIT")
                        && std::atoi(std::getenv("FLINT_POINT_WAIT")) != 0;
// FLINT_MM_CHECK=1: every NPU dequant_mm also on the host, cosine printed
const int mm_check = std::getenv("FLINT_MM_CHECK") ? std::atoi(std::getenv("FLINT_MM_CHECK")) : 0;
// FLINT_HOST_GLU=1: the batched experts' GLU on the host (up|gate out of the
// NPU) instead of fused into the up_gate run; FLINT_BATCH_CHECK=1: every batched run
// checked against the host, cosine printed
const bool host_glu = std::getenv("FLINT_HOST_GLU") != nullptr;
const bool batch_check = std::getenv("FLINT_BATCH_CHECK") != nullptr;
// Shortest prompt chunk whose experts go to the overlay (FLINT_MM_NPU_MIN).
// 0 = always, which is the default: the prefill is meant to run on the NPU, and a
// size-dependent fallback would also make the path depend on how a prompt was
// chunked.
const int mm_npu_min = std::getenv("FLINT_MM_NPU_MIN") ? std::atoi(std::getenv("FLINT_MM_NPU_MIN")) : 0;
using host_clock = std::chrono::steady_clock;


/// \brief bytes of a Q4_K matrix of `rows` x `cols`
size_t q4k_bytes(size_t rows, size_t cols) { return rows / Q4K_ROWS * (cols / Q4K_COLS) * Q4K_BLOCK; }

/// the shared expert runs as this many halves, each the shape of a routed expert
constexpr int SHARED_HALVES = 2;

/// the batched experts' buffer sets, as overlay batch_buffer() indices: x (and the
/// down output) 3, the up_gate output (host GLU only) 2, the GLU output 2
enum { X_SET = 0, F_SET = 3, H_SET = 5, SETS = 7 };
// the per-forward activations the projection runs bind directly, after the batch sets
enum { ACT_XN = SETS, ACT_KVQ, ACT_ATTN, ACT_PROJ };
}  // namespace

const char* flint_prefill_context::stage_name(int s) {
    static const char* names[S_COUNT] = {
        "rms norm", "dequant_mm k|v|q, o", "q/k norm + rope + kv store",
        "attention", "dequant_mm dense mlp", "router",
        "dequant_mm experts", "glu + residual + gather", "kv cache sync",
        "batched experts: gather", "batched experts: weighted sum"};
    return (s >= 0 && s < S_COUNT) ? names[s] : "?";
}

// Close a stage: host wall since `t` -> stage_us[s], and the device-busy that
// overlapped it (delta of the shared npu_busy accumulator) -> stage_busy_us[s].
// Device-busy is sampled only under FLINT_TIME_HOST (busy_now() takes a lock).
void flint_prefill_context::lap(int s, host_clock::time_point& t) {
    const host_clock::time_point now = host_clock::now();
    stage_us[s] += std::chrono::duration<double, std::micro>(now - t).count();
    // FLINT_TRACE: the host side of the timeline. Paired with the NPU track the
    // shim emits, a gap on NPU is attributable to the stage running here.
    hrx::tracer().slice("main", stage_name(s), t, now);
    t = now;
    if (time_host) {
        const double b = hrx::ph_accum().busy_now();   // ms
        stage_busy_us[s] += (b - bt_) * 1000.0;
        bt_ = b;
        const long long p = prefill_pool().part_us();
        stage_part_us[s] += (double)(p - pt_);
        pt_ = p;
    }
}

// =============================================================================
// weight views
// =============================================================================
q4k_matrix flint_prefill_context::kvq(int layer, const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer_def(layer).attn_k.offset;
    m.K = desc.D;
    m.N = kvq_stride(desc);   // k, v, q back to back, each reorder_cpy(.., 2) on its own
    m.relaid = true;
    return m;
}

q4k_matrix flint_prefill_context::o(int layer, const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer_def(layer).attn_output.offset;
    m.K = desc.DQ;
    m.N = desc.D;
    m.relaid = true;
    return m;
}

q4k_matrix flint_prefill_context::dense_up_gate(int layer, const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer_def(layer).ffn_up.offset;
    m.K = desc.D;
    m.N = 2 * desc.dense_width;   // [up 256 | gate 256] per round
    m.relaid = true;
    return m;
}

q4k_matrix flint_prefill_context::dense_down(int layer, const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer_def(layer).ffn_down.offset;
    m.K = desc.dense_width;
    m.N = desc.D;
    m.relaid = true;
    return m;
}

/// The shared up|gate is [up 256 | gate 256] pieces, so hidden channels h * 512 ..
/// are fused rows h * 1024 .., a whole number of row pairs: the half is a plain
/// `pairs` matrix from there.
q4k_matrix flint_prefill_context::shared_up_gate(int layer, int half, const buffer<u8>& proj) const {
    const int width = desc.shared_width / SHARED_HALVES;
    q4k_matrix m;
    m.base = proj.data() + desc.layer_def(layer).ffn_up_shexp.offset + half * q4k_bytes(2 * width, desc.D);
    m.K = desc.D;
    m.N = 2 * width;
    m.relaid = true;
    return m;
}

/// The half's inputs are column blocks h * 2 .. of the shared down: a column slice,
/// its rows still the parent's length apart.
q4k_matrix flint_prefill_context::shared_down(int layer, int half, const buffer<u8>& proj) const {
    const int width = desc.shared_width / SHARED_HALVES;
    q4k_matrix m;
    // a row pair holds [column block][2 row blocks]: the slice starts 2 blocks per column block in
    m.base = proj.data() + desc.layer_def(layer).ffn_down_shexp.offset + (size_t)half * (width / Q4K_COLS) * 2 * Q4K_BLOCK;
    m.K = width;
    m.N = desc.D;
    m.ld_blocks = desc.shared_width / Q4K_COLS;
    m.relaid = true;
    return m;
}

q4k_matrix flint_prefill_context::expert_up_gate(int layer, int expert, const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer_def(layer).ffn_up_exps.offset + (size_t)2 * expert * desc.slot_bytes;
    m.K = desc.D;
    m.N = 2 * desc.expert_width;                  // slot 0's [up 64 | gate 64] x 4, then slot 1's
    m.kind = q4k_matrix::slots;
    m.relaid = true;
    m.slot_bytes = desc.slot_bytes;
    m.channel_bytes = desc.slot_bytes / 2;
    m.part_offset = 0;                            // each stream starts with its up/gate blocks
    m.slot_rows = 2 * desc.slot_width;
    return m;
}

q4k_matrix flint_prefill_context::expert_down(int layer, int expert, const buffer<u8>& proj) const {
    q4k_matrix m = expert_up_gate(layer, expert, proj);
    m.K = desc.expert_width;                      // column block h = slot h
    m.N = desc.D;
    m.part_offset = q4k_bytes(2 * desc.slot_width, desc.D) / 2;   // ... then its down blocks
    m.slot_rows = 0;
    return m;
}

// =============================================================================
// forward
// =============================================================================
void flint_prefill_context::_reserve(int L) {
    if (L <= capacity) return;
    capacity = L;
    const size_t D = desc.D;
    const size_t F = std::max(desc.dense_width, desc.expert_width);
    fused.resize((size_t)L * 2 * F);
    hid.resize((size_t)L * F);
    logits.resize((size_t)L * desc.num_experts);
    moe_sum.resize((size_t)L * D);

    // The four a projection run reads or writes go in device buffers when the overlay
    // is on, so it can bind them and skip the staging copies. A run spans dq_rows(L)
    // rows, not L; create_bo_buffer zeroes, which is the padding rows' invariant.
    if (overlay && FLINT_MM_ON_NPU && !mm_forced_host) {
        const size_t rows = (size_t)flint_prefill_overlay::dq_rows(L);
        xn_b = &overlay->batch_buffer(ACT_XN, rows * D);
        kvq_b = &overlay->batch_buffer(ACT_KVQ, rows * kvq_stride(desc));
        // the attention run writes this one too, and rounds L to its own multiple
        const size_t attn_rows = std::max(rows, (size_t)flint_prefill_overlay::attn_rows(L));
        attn_b = &overlay->batch_buffer(ACT_ATTN, attn_rows * desc.DQ);
        proj_b = &overlay->batch_buffer(ACT_PROJ, rows * D);
        return;
    }
    xn.resize((size_t)L * D);
    kvq_out.resize((size_t)L * kvq_stride(desc));
    attn_out.resize((size_t)L * desc.DQ);
    proj_out.resize((size_t)L * D);
}

void flint_prefill_context::prewarm(int L) {
    _reserve(L);
    prefill_pool();   // its threads start here
    if (!overlay || !FLINT_MM_ON_NPU || mm_forced_host) return;

    // A MoE layer's batch rows: the shared expert's two halves, then every routed
    // expert's at an even share of the L * top_k routed tokens. A group closes on the
    // job that reaches its share of them, a shared half's at most.
    using overlay_t = flint_prefill_overlay;
    const int W = desc.expert_width;
    const int per_expert = (int)(((size_t)L * desc.top_k + desc.num_experts - 1) / desc.num_experts);
    const size_t total = SHARED_HALVES * overlay_t::dq_rows(L) + (size_t)desc.num_experts * overlay_t::dq_rows(per_expert);
    const int G = std::max(1, batch_groups);
    const size_t rows = (total + G - 1) / G + overlay_t::dq_rows(L);
    for (int g = 0; g < std::min(G, 3); g++) overlay->batch_buffer(X_SET + g, rows * desc.D);
    for (int g = 0; g < std::min(G, 2); g++) {
        if (host_glu) overlay->batch_buffer(F_SET + g, rows * 2 * W);
        overlay->batch_buffer(H_SET + g, rows * W);
    }
    overlay->batch_slots(2 * G);
}

void flint_prefill_context::forward(bf16* x, int L, int pos0, std::vector<flint_layer_buffers>& layers, uint32_t MAX_L) {
    _reserve(L);
    std::fill(std::begin(stage_us), std::end(stage_us), 0.0);
    std::fill(std::begin(stage_busy_us), std::end(stage_busy_us), 0.0);
    std::fill(std::begin(stage_part_us), std::end(stage_part_us), 0.0);
    if (time_host) {
        bt_ = hrx::ph_accum().busy_now();        // baseline the per-stage busy sampler
        pt_ = prefill_pool().part_us();          // and the per-stage core-occupancy sampler
    }
    if (overlay) {
        overlay->seq_us = overlay->elf_us = overlay->run_us = 0.0;
        overlay->sync_us = overlay->copy_us = overlay->mm_us = overlay->attn_us = 0.0;
    }
    const host_clock::time_point t0 = host_clock::now();

    attn_on_npu = FLINT_ATTN_ON_NPU && overlay && !attn_forced_host;
    mm_on_npu = FLINT_MM_ON_NPU && overlay && !mm_forced_host;
    // If FLINT_MM_NPU_MIN is set, the test is the CHUNK, not an expert's own token
    // count: routing is skewed, so a hot expert could clear a per-expert threshold in
    // one prefill and miss it when the same prompt arrives in two halves, and the same
    // tokens would then take different code paths.
    experts_on_npu = mm_on_npu && L >= mm_npu_min;
    if (attn_on_npu) overlay->prepare_attention(L, pos0, MAX_L);
    rope.build(L, desc, pos0);

    for (uint32_t layer = 0; layer < desc.num_hidden_layers; layer++) {
        _attention_block(layer, x, L, pos0, layers[layer], MAX_L);
        if (desc.layer_kind(layer) == flint_layer_kind::dense) _mlp(layer, x, L, layers[layer]);
        else _moe(layer, x, L, layers[layer]);
    }

    if (time_host) {
        const double total = std::chrono::duration<double, std::micro>(host_clock::now() - t0).count();
        std::cout << "[flint prefill] " << L << " tokens at " << pos0 << ": " << total / 1000.0 << " ms ("
                  << total / L / 1000.0 << " ms/token), attention on " << (attn_on_npu ? "NPU" : "host")
                  << ", dequant_mm on " << (mm_on_npu ? "NPU" : "host")
                  << ", experts on " << (experts_on_npu ? "NPU" : "host")
                  << " (chunk " << L << (L >= mm_npu_min ? " >= " : " < ") << mm_npu_min << ")" << std::endl;
        // Per stage: host wall, the device-busy that overlapped it, and the
        // reclaimable npu_idle (wall - busy). Ranking stages by idle_ms shows where
        // the host runs while the NPU sits idle -- the real target for async/overlap.
        double sum_wall = 0.0, sum_busy = 0.0;
        for (int s = 0; s < S_COUNT; s++) {
            const double w = stage_us[s] / 1000.0, b = stage_busy_us[s] / 1000.0;
            const double idle = w - b;
            sum_wall += w; sum_busy += b;
            // cores = share of the machine the stage's host work kept busy
            const double cores = (w > 0.01) ? (stage_part_us[s] / 1000.0) / w : 0.0;
            std::cout << "    " << stage_name(s) << ": " << w << " ms  (npu_busy " << b
                      << " ms, npu_idle " << idle << " ms, "
                      << (w > 0.01 ? 100.0 * idle / w : 0.0) << "% idle, "
                      << cores << " of " << prefill_pool().threads() << " cores)" << std::endl;
        }
        std::cout << "  [flint idle] prefill stages wall " << sum_wall << " ms, npu_busy " << sum_busy
                  << " ms, npu_idle " << (sum_wall - sum_busy) << " ms ("
                  << (sum_wall > 0.01 ? 100.0 * (sum_wall - sum_busy) / sum_wall : 0.0) << "% idle)" << std::endl;
        if (overlay) {
            std::cout << "    (of the experts: writing batched runs " << overlay->seq_us / 1000.0 << " ms, their ELF "
                      << overlay->elf_us / 1000.0 << " ms, the runs " << overlay->run_us / 1000.0 << " ms)" << std::endl;
            std::cout << "    (overlay: BO syncs " << overlay->sync_us / 1000.0 << " ms, copies " << overlay->copy_us / 1000.0
                      << " ms, dequant_mm runs " << overlay->mm_us / 1000.0 << " ms, attention runs "
                      << overlay->attn_us / 1000.0 << " ms)" << std::endl;
        }
    }
}

/// A slot matrix's blocks alternate between two channel streams; the run walks
/// them from slot 0's start, part_offset picking the up|gate or down part inside
/// each stream. A pairs column slice steps its 64-row chunks by its parent's rows.
flint_prefill_overlay::dq_weight flint_prefill_context::_w(const q4k_matrix& w, const flint_layer_buffers& buf) const {
    flint_prefill_overlay::dq_weight d;
    d.offset = (size_t)(w.base - buf.proj->data());
    if (w.kind == q4k_matrix::slots) {
        d.offset += w.part_offset;
        d.slot_bytes = w.slot_bytes;
        d.channel_bytes = w.channel_bytes;
        d.slot_rows = w.slot_rows;
    }
    else if (w.ld_blocks) {
        d.chunk_stride = (size_t)w.ld_blocks * 2 * Q4K_BLOCK;
    }
    return d;
}

void flint_prefill_context::_mm(bf16* y, const q4k_matrix& w, const bf16* x, int L, flint_layer_buffers& buf,
                               buffer<bf16>* ybo, buffer<bf16>* xbo, int ybit, int xbit, bool x_on_device) {
    if (!mm_on_npu || !flint_prefill_overlay::fits(w.K, w.N)) {
        dequant_mm(y, w, x, L);
        if (ybo) ybo->sync_range_to_device_exact(0, (size_t)L * w.N * sizeof(bf16));
        return;
    }
    buffer<bf16>* yb = (direct_bind & ybit) ? ybo : nullptr;
    buffer<bf16>* xb = (direct_bind & xbit) ? xbo : nullptr;
    overlay->dequant_mm(y, x, L, *buf.proj, _w(w, buf), w.K, w.N, 0, yb, xb, x_on_device && xb);
    // A staged copy out just wrote y on the host. A later run binds it and the device
    // DMAs over it, so those lines have to be recorded now or their writeback lands on
    // top of the device's result (hrx_cpp.hpp gates the h2d flush on host_dirty).
    if (ybo && !yb) ybo->sync_range_to_device_exact(0, (size_t)L * w.N * sizeof(bf16));

    // FLINT_MM_CHECK=1: the same product on the host, reported per shape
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
        std::cout << "[flint mm] L " << L << ", " << w.K << " -> " << w.N << ", offset " << _w(w, buf).offset
                  << ": cos " << cos << " mean_diff " << sum_d / n
                  << " mean_|diff| " << sum_abs / n << " mean_|ref| " << sum_ref_abs / n
                  << (cos > 0.99 ? "  OK" : "  BAD") << std::endl;
        // FLINT_MM_CHECK=2: run the NPU but carry the host's numbers forward, so a
        // failure here means the run disturbs something else, not its own answer
        if (mm_check > 1) memcpy(y, ref.data(), ref.size() * sizeof(bf16));
    }
}

void flint_prefill_context::_mm_glu(bf16* h, const q4k_matrix& w, const bf16* x, int L, int piece,
                                    flint_layer_buffers& buf) {
    // FLINT_MM_CHECK and FLINT_HOST_GLU take the unfused path, which _mm checks
    if (mm_on_npu && !mm_check && !host_glu && flint_prefill_overlay::fits(w.K, w.N)) {
        overlay->dequant_mm(h, x, L, *buf.proj, _w(w, buf), w.K, w.N, piece);
        return;
    }
    _mm(fused.data(), w, x, L, buf);
    silu_glu(h, fused.data(), L, w.N / 2, piece);
}

void flint_prefill_context::_attention_block(int layer, bf16* x, int L, int pos0, flint_layer_buffers& buf, uint32_t MAX_L) {
    const flint_layer_def& W = desc.layer_def(layer);
    const int D = desc.D;
    host_clock::time_point t = host_clock::now();

    const bf16* in_norm = reinterpret_cast<const bf16*>((const u8*)buf.rms->data() + W.input_layer_norm.offset);
    rms_norm(xn_p(), x, in_norm, L, D, desc.rms_norm_eps);
    lap(S_NORM, t);

    _mm(kvq_p(), kvq(layer, *buf.proj), xn_p(), L, buf, kvq_b, xn_b, BIND_KVQ_Y, BIND_KVQ_X);
    lap(S_MM_ATTN, t);

    kv_cache_view kv;
    kv.base = buf.kv_cache->data();
    kv.MAX_L = MAX_L;
    kv.DH = desc.DH;
    kv.heads_per_col = desc.num_kv_heads / flint_desc::ATTN_COLS;
    // rows before pos0 may have come from the NPU: see them before writing ours
    if (pos0 > 0) buf.kv_cache->sync_from_device();
    lap(S_SYNC, t);
    // the q / k norm weights sit behind the cos / sin table (flint_model_def.cpp)
    const bf16* rr = buf.rope_rms->data();
    rope_store_kv(kvq_p(), L, desc, rope, kv, pos0, rr + desc.RoPE_DIM, rr + desc.RoPE_DIM + desc.DH,
                  desc.has_rope(layer));
    // Nothing to clean up past our rows: the engine keeps everything at or past the
    // context length zero (flint_npu::Impl::set_context_length), so the round the
    // attention reads beyond this chunk is already zeros.
    //
    // RoPE just rewrote q in place. The next layer's kvq run binds this buffer and the
    // device DMAs its result over these same lines, so the host's writes have to be
    // recorded: hrx_cpp.hpp gates the h2d flush on host_dirty, and a write it was never
    // told about stays in dirty cache lines that are written back on top of the device's
    // output whenever they happen to be evicted -- wrong, and only sometimes.
    if (kvq_b) kvq_b->sync_range_to_device_exact(0, (size_t)L * kvq_stride(desc) * sizeof(bf16));
    lap(S_ROPE_KV, t);
    // The decode overlay reads them next. Narrowing this to the rows this chunk
    // writes was measured and changes nothing: FLINT_SYNC_STATS shows the cache
    // never reaches hrx_h2d_bindings as a dirty binding at all (37.02 GB either
    // way), so the whole-buffer form costs nothing here.
    buf.kv_cache->sync_to_device();
    lap(S_SYNC, t);

    // q is the last part of each k|v|q row
    const int stride = kvq_stride(desc);
    const bf16* q = kvq_p() + desc.DK + desc.DV;
    const bool sliding = desc.is_sliding(layer);
    // Bound, the attention output is the o projection's input where it lies: both ends
    // of that hop are device runs, so the rows have no reason to visit the host.
    // (only when the o projection binds it as well, since nothing invalidates it)
    const bool attn_direct = attn_on_npu && attn_b && (direct_bind & BIND_ATTN_O) && (direct_bind & BIND_O_X);
    if (attn_on_npu) {
        overlay->attention(attn_p(), q, stride, *buf.kv_cache, layer, buf.sinks->data(), sliding,
                           attn_direct ? attn_b : nullptr);
    } else {
        attention(attn_p(), q, stride, kv, L, pos0, desc.num_heads, desc.num_kv_heads, buf.sinks->data(),
                  sliding ? (int)desc.sliding_window : 0);
    }
    lap(S_ATTN, t);

    _mm(proj_p(), o(layer, *buf.proj), attn_p(), L, buf, proj_b, attn_b, BIND_O_Y, BIND_O_X, attn_direct);
    lap(S_MM_ATTN, t);
    add_rows(x, proj_p(), (size_t)L * D);
    lap(S_GLU_ADD, t);
}

void flint_prefill_context::_mlp(int layer, bf16* x, int L, flint_layer_buffers& buf) {
    const flint_layer_def& Wd = desc.layer_def(layer);
    const int D = desc.D;
    host_clock::time_point t = host_clock::now();
    const u8* rms = (const u8*)buf.rms->data();
    rms_norm(xn_p(), x, reinterpret_cast<const bf16*>(rms + Wd.post_attntion_norm.offset), L, D, desc.rms_norm_eps);
    lap(S_NORM, t);
    _mm_glu(hid.data(), dense_up_gate(layer, *buf.proj), xn_p(), L, flint_desc::DENSE_ROWS_PER_ROUND, buf);
    lap(S_MM_MLP, t);
    _mm(proj_p(), dense_down(layer, *buf.proj), hid.data(), L, buf, proj_b, nullptr, 0, 0);
    lap(S_MM_MLP, t);
    add_rows(x, proj_p(), (size_t)L * D);
    lap(S_GLU_ADD, t);
}

void flint_prefill_context::_moe(int layer, bf16* x, int L, flint_layer_buffers& buf) {
    const flint_layer_def& Wd = desc.layer_def(layer);
    const int D = desc.D, W = desc.expert_width;
    host_clock::time_point t = host_clock::now();
    const u8* rms = (const u8*)buf.rms->data();
    rms_norm(xn_p(), x, reinterpret_cast<const bf16*>(rms + Wd.post_attntion_norm.offset), L, D, desc.rms_norm_eps);
    lap(S_NORM, t);

    // router on the host: fp32 logits, sigmoid, top 6
    router_logits(logits.data(), xn_p(), reinterpret_cast<const bf16*>(rms + Wd.ffn_gate_inp.offset),
                  L, D, desc.num_experts);
    const std::vector<expert_task> tasks = route(logits.data(), L, desc.num_experts, desc.top_k, desc.router_scaling);
    lap(S_ROUTER, t);

    if (experts_on_npu && !mm_check) {
        _moe_batched(layer, L, tasks, buf);   // times its own stages
        t = host_clock::now();
        add_rows_f32(x, moe_sum.data(), (size_t)L * D);
        lap(S_GLU_ADD, t);
        return;
    }

    // the host path (and FLINT_MM_CHECK): the shared expert's halves, every token,
    // weight 1, then the routed experts one at a time on their own tokens, gathered
    // into a dense block and scattered back with their weights. _moe_batched is the
    // same arithmetic in the same order with all of them in two NPU runs per group.
    std::fill(moe_sum.begin(), moe_sum.begin() + (size_t)L * D, 0.0f);
    std::vector<bf16> xe, he, ye;
    auto expert = [&](const q4k_matrix& ug, const q4k_matrix& dn, int piece, const bf16* xin, int n,
                      const expert_task* task) {
        he.resize((size_t)n * W);
        ye.resize((size_t)n * D);
        _mm(fused.data(), ug, xin, n, buf);
        lap(S_MM_EXPERT, t);
        silu_glu(he.data(), fused.data(), n, W, piece);
        lap(S_GLU_ADD, t);
        _mm(ye.data(), dn, he.data(), n, buf);
        lap(S_MM_EXPERT, t);
        // a token appears once per expert, so rows never collide inside one task
        prefill_pool().run(n, [&](int64_t i0, int64_t i1, int) {
            for (int64_t i = i0; i < i1; i++) {
                const int tok = task ? task->tokens[i] : (int)i;
                const float w = task ? task->weights[i] : 1.0f;
                float* acc = moe_sum.data() + (size_t)tok * D;
                const bf16* y = ye.data() + (size_t)i * D;
                for (int d = 0; d < D; d++) acc[d] += w * (float)y[d];
            }
        });
        lap(S_GLU_ADD, t);
    };
    for (int h = 0; h < SHARED_HALVES; h++) {
        expert(shared_up_gate(layer, h, *buf.proj), shared_down(layer, h, *buf.proj), flint_desc::SHARED_ROWS_PER_ROUND,
               xn_p(), L, nullptr);
    }
    for (const expert_task& task : tasks) {
        const int n = (int)task.tokens.size();
        xe.resize((size_t)n * D);
        for (int i = 0; i < n; i++) {
            memcpy(xe.data() + (size_t)i * D, xn_p() + (size_t)task.tokens[i] * D, D * sizeof(bf16));
        }
        lap(S_GLU_ADD, t);
        expert(expert_up_gate(layer, task.expert, *buf.proj), expert_down(layer, task.expert, *buf.proj),
               flint_desc::EXPERT_ROWS_PER_ROUND, xe.data(), n, &task);
    }
    add_rows_f32(x, moe_sum.data(), (size_t)L * D);
    lap(S_GLU_ADD, t);
}

void flint_prefill_context::_moe_batched(int layer, int L, const std::vector<expert_task>& tasks,
                                         flint_layer_buffers& buf) {
    using overlay_t = flint_prefill_overlay;
    const int D = desc.D, W = desc.expert_width;
    assert(desc.shared_width == (uint32_t)(SHARED_HALVES * W));
    host_clock::time_point t = host_clock::now();
    std::fill(moe_sum.begin(), moe_sum.begin() + (size_t)L * D, 0.0f);

    // One job per matrix pair: the shared expert's halves first (every token), then
    // the routed experts in task order. Each job owns overlay_t::dq_rows(n) rows of
    // the batch buffers; its padding rows hold whatever was there (their outputs are
    // never read).
    struct job_t {
        int task;          // index into tasks, -1: a shared half
        int n;             // its tokens
        int row;           // first row in the batch buffers
        q4k_matrix ug, dn;
    };
    std::vector<job_t> jobs;
    for (int h = 0; h < SHARED_HALVES; h++) {
        jobs.push_back({-1, L, 0, shared_up_gate(layer, h, *buf.proj), shared_down(layer, h, *buf.proj)});
    }
    for (int k = 0; k < (int)tasks.size(); k++) {
        jobs.push_back({k, (int)tasks[k].tokens.size(), 0, expert_up_gate(layer, tasks[k].expert, *buf.proj),
                        expert_down(layer, tasks[k].expert, *buf.proj)});
    }
    auto glu_piece = [](const job_t& job) {
        return job.task < 0 ? flint_desc::SHARED_ROWS_PER_ROUND : flint_desc::EXPERT_ROWS_PER_ROUND;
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
    lap(S_GATHER, t);

    // Jobs go in about batch_groups groups of equal rows, consecutive in job order
    // (so every token still adds its matrices in the same order), pipelined: while
    // the NPU runs one group's projection, the host works on another group.
    //   NPU:  U0 U1 D0 U2 D1 .. U(G-1) D(G-2) D(G-1)     (U: up_gate + GLU, D: down)
    //   host: during D(g) scatter(g-1), then gather(g+2)
    // U writes the GLU's output itself (y = silu(gate) * up). FLINT_HOST_GLU=1:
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
                job.row = g.rows;
                g.ug.push_back({g.rows, job.n, _w(job.ug, buf), host_glu ? 0 : glu_piece(job)});
                g.dn.push_back({g.rows, job.n, _w(job.dn, buf)});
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
    // One dispatch thread, because the runtime stream is a single in-order queue:
    // every submit and every wait has to happen on the same thread. The main thread
    // keeps gathering and scattering while it blocks.
    //
    // submit_ahead > 1 lets it put the next run on the stream before draining the
    // previous one, so hrx_stream_dispatch and hrx_stream_flush (292 ms per forward
    // in the trace, all of it npu_idle) run while the device is still executing. It
    // completes the oldest run when it is at depth or has nothing left to submit, so
    // a wait can never deadlock behind a launch that has not happened yet.
    struct item_t {
        int id; buffer<bf16>* y; buffer<bf16>* x; unsigned sync; hrx::run run;
    };
    std::mutex dq_mu;
    std::condition_variable dq_cv, done_cv;
    std::deque<item_t> dq_pending, dq_live;
    long long dq_launched = 0, dq_done = 0;
    bool dq_stop = false;
    std::exception_ptr dq_err;
    std::thread dispatcher([&] {
        for (;;) {
            std::unique_lock<std::mutex> lk(dq_mu);
            dq_cv.wait(lk, [&] { return dq_stop || !dq_pending.empty() || !dq_live.empty(); });
            if (dq_stop && dq_pending.empty() && dq_live.empty()) return;
            const bool can_submit = !dq_pending.empty() && (int)dq_live.size() < submit_ahead;
            try {
                if (can_submit) {
                    item_t it = std::move(dq_pending.front());
                    dq_pending.pop_front();
                    lk.unlock();
                    ready[it.id].get();
                    it.run = overlay->submit_batch(it.id, *it.y, *it.x, *buf.proj, it.sync, point_wait);
                    lk.lock();
                    dq_live.push_back(std::move(it));
                    continue;
                }
                if (dq_live.empty()) continue;
                item_t it = std::move(dq_live.front());
                dq_live.pop_front();
                lk.unlock();
                overlay->complete_batch(it.id, *it.y, *it.x, *buf.proj, it.sync, it.run);
                lk.lock();
            } catch (...) {
                if (!lk.owns_lock()) lk.lock();
                dq_err = std::current_exception();
                dq_pending.clear();
                dq_live.clear();
                dq_done = dq_launched;
                done_cv.notify_all();
                return;
            }
            ++dq_done;
            done_cv.notify_all();
        }
    });
    auto launch = [&](int id, buffer<bf16>* y, buffer<bf16>* x, unsigned sync) {
        std::lock_guard<std::mutex> lk(dq_mu);
        dq_pending.push_back(item_t{id, y, x, sync, hrx::run()});
        ++dq_launched;
        dq_cv.notify_one();
    };
    const unsigned up_sync = host_glu ? overlay_t::SYNC_Y : overlay_t::SYNC_NONE;
    const unsigned down_sync = host_glu ? overlay_t::SYNC_X : overlay_t::SYNC_NONE;
    long long dq_waited = 0;
    auto wait_npu = [&] {
        const long long want = ++dq_waited;
        {
            std::unique_lock<std::mutex> lk(dq_mu);
            done_cv.wait(lk, [&] { return dq_done >= want || dq_err; });
        }
        lap(S_MM_EXPERT, t);
    };
    auto dq_join = [&] {
        {
            std::lock_guard<std::mutex> lk(dq_mu);
            dq_stop = true;
            dq_cv.notify_all();
        }
        dispatcher.join();
        if (dq_err) std::rethrow_exception(dq_err);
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
                const __m512i* src = reinterpret_cast<const __m512i*>(xn_p() + (size_t)tok * D);
                __m512i* dst = reinterpret_cast<__m512i*>(xd + (size_t)(job.row + i) * D);
                for (size_t k = 0; k < D * sizeof(bf16) / 64; k++) _mm512_stream_si512(dst + k, _mm512_loadu_si512(src + k));
            }
            _mm_sfence();
        });
        const host_clock::time_point ts = host_clock::now();
        // FLINT_SYNC_STATS: how much of the allocation this group actually uses.
        if (sync_stats_once && std::getenv("FLINT_SYNC_STATS")) {
            sync_stats_once = false;
            std::fprintf(stderr, "[flint sync] batch x buffer: live %.2f MB of %.2f MB allocated (%.1f%%)\n",
                         (double)gr.rows * D * sizeof(bf16) / 1e6,
                         (double)xs[g]->bo().size() / 1e6,
                         100.0 * gr.rows * D * sizeof(bf16) / (double)xs[g]->bo().size());
        }
        // The buffer is sized for the largest group this chunk could need and never
        // shrinks, so sync_to_device(elems) -- which widens to the whole allocation --
        // had the driver walk roughly twice the live bytes. Only these rows exist.
        //
        // Flushed here rather than by the run that consumes it: this thread is already
        // overlapped with another projection, while the deferred form does the same
        // serial walk inside record(), with the NPU parked. The gather above is every
        // host write this buffer has seen since its last flush, which is what the _now
        // form requires.
        xs[g]->sync_range_to_device_now(0, (size_t)gr.rows * D * sizeof(bf16));
        // FLINT_TRACE: the syncs are serial, outside the pool, so they are what the
        // stage's core-occupancy column is missing. Own track: they nest in the stage.
        hrx::tracer().slice("detail", "gather: sync_to_device", ts, host_clock::now());
        lap(S_GATHER, t);
    };
    // host GLU per row (FLINT_HOST_GLU); a shared half's up|gate pieces are wider
    // than a routed one's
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
        lap(S_GLU_ADD, t);
    };
    // scatter: the shared halves in this group (weight 1, every token), then the
    // token's routed rows of this group, weighted, in task order
    auto scatter = [&](int g) {
        const group_t& gr = groups[g];
        const host_clock::time_point ts = host_clock::now();
        // the down run wrote exactly these rows; invalidating the whole allocation
        // walked the padding too (see gather)
        xs[g]->sync_range_from_device_exact(0, (size_t)gr.rows * D * sizeof(bf16));
        hrx::tracer().slice("detail", "scatter: sync_from_device", ts, host_clock::now());
        const bf16* yd = xs[g]->data();
        prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
            for (int64_t l = l0; l < l1; l++) {
                float* acc = moe_sum.data() + (size_t)l * D;
                for (int j = gr.j0; j < gr.j1 && jobs[j].task < 0; j++) {
                    const bf16* y = yd + (size_t)(jobs[j].row + l) * D;
                    for (int d = 0; d < D; d += 16)
                        _mm512_storeu_ps(acc + d, _mm512_add_ps(_mm512_loadu_ps(acc + d), load_bfloat16_to_m512(y + d)));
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
        lap(S_SCATTER, t);
    };
    // FLINT_BATCH_CHECK=1: a finished run against the host (dequant_mm, silu_glu) on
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
        std::cout << "[flint batch] layer " << layer << " group " << g << (up ? " up_gate" : " down")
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
        // Submit-ahead: queue the down run before draining the up run above it, so the
        // dispatch thread has two on the stream and builds the second while the device
        // runs the first. Same submission order either way, so the waits still line up
        // one-to-one with the launches; only where the launch sits moves.
        if (submit_ahead > 1) launch(2 * g + 1, xs[g], hs[g], down_sync);
        if (g + 1 < G) {
            wait_npu();
            check(g + 1, true);
        }
        // down into the x buffer, which up_gate is done with
        if (submit_ahead == 1) launch(2 * g + 1, xs[g], hs[g], down_sync);
        if (g >= 1) scatter(g - 1);
        if (g + 2 < G) gather(g + 2);
        wait_npu();
        check(g, false);
    }
    scatter(G - 1);
    dq_join();
    writer.get();
}

// =============================================================================
// layout self-check (FLINT_CHECK_LAYOUT=1)
// =============================================================================
namespace {
/// \brief compares every block of `view` with the q4nx blocks it came from
/// \param map logical row block -> (source tensor [row block][column block], its row block)
/// \param src_bpr the source's column blocks per row (0: the view's), cb0 the view's
///        first column block in it
template <typename Map>
size_t compare_view(const q4k_matrix& view, Map map, int src_bpr = 0, int cb0 = 0) {
    size_t bad = 0;
    alignas(64) u8 plain[Q4K_BLOCK];
    const int sbpr = src_bpr ? src_bpr : view.blocks_per_row();
    for (int rb = 0; rb < view.row_blocks(); rb++) {
        const auto [src, src_rb] = map(rb);
        for (int cb = 0; cb < view.blocks_per_row(); cb++) {
            const u8* got = view.block(rb, cb);
            if (view.relaid) {
                q4k_unrelayout(plain, got);
                got = plain;
            }
            const u8* want = src->data() + ((size_t)src_rb * sbpr + cb0 + cb) * Q4K_BLOCK;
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

size_t flint_prefill_context::check_layout(int layer, Q4NX& q4nx, const buffer<u8>& proj) const {
    const flint_layer_def& W = desc.layer_def(layer);
    auto load_w = [&](const weight_desc_t& w) {
        buffer<u8> b;
        q4nx.load_weights(b, const_cast<weight_desc_t&>(w).format_name(layer));
        return b;
    };
    size_t bad = 0;

    // k | v | q
    buffer<u8> k = load_w(W.attn_k), v = load_w(W.attn_v), q = load_w(W.attn_q);
    const int k_rbs = desc.DK / Q4K_ROWS, v_rbs = desc.DV / Q4K_ROWS;
    bad += compare_view(kvq(layer, proj), [&](int rb) {
        if (rb < k_rbs) return std::make_pair(&k, rb);
        if (rb < k_rbs + v_rbs) return std::make_pair(&v, rb - k_rbs);
        return std::make_pair(&q, rb - k_rbs - v_rbs);
    });
    buffer<u8> wo = load_w(W.attn_output);
    bad += compare_view(o(layer, proj), [&](int rb) { return std::make_pair(&wo, rb); });

    if (W.is_dense()) {
        buffer<u8> up = load_w(W.ffn_up), gate = load_w(W.ffn_gate), dn = load_w(W.ffn_down);
        bad += compare_view(dense_up_gate(layer, proj), [&](int rb) {
            return interleaved(rb, flint_desc::DENSE_ROWS_PER_ROUND, &up, &gate, 0);
        });
        bad += compare_view(dense_down(layer, proj), [&](int rb) { return std::make_pair(&dn, rb); });
        return bad;
    }

    // shared expert, as its halves
    {
        buffer<u8> up = load_w(W.ffn_up_shexp), gate = load_w(W.ffn_gate_shexp), dn = load_w(W.ffn_down_shexp);
        const int half_w = desc.shared_width / SHARED_HALVES;
        for (int h = 0; h < SHARED_HALVES; h++) {
            bad += compare_view(shared_up_gate(layer, h, proj), [&](int rb) {
                return interleaved(rb, flint_desc::SHARED_ROWS_PER_ROUND, &up, &gate, h * half_w / Q4K_ROWS);
            });
            bad += compare_view(shared_down(layer, h, proj), [&](int rb) { return std::make_pair(&dn, rb); },
                                desc.shared_width / Q4K_COLS, h * half_w / Q4K_COLS);
        }
    }

    // routed experts: stacked in the q4nx tensors, expert e = row blocks e * (rows / 32) ..
    buffer<u8> eu = load_w(W.ffn_up_exps), eg = load_w(W.ffn_gate_exps), ed = load_w(W.ffn_down_exps);
    const int ug_rbs = desc.expert_width / Q4K_ROWS, d_rbs = desc.D / Q4K_ROWS;
    for (int e = 0; e < (int)desc.num_experts; e++) {
        bad += compare_view(expert_up_gate(layer, e, proj), [&](int rb) {
            return interleaved(rb, flint_desc::EXPERT_ROWS_PER_ROUND, &eu, &eg, e * ug_rbs);
        });
        bad += compare_view(expert_down(layer, e, proj), [&](int rb) { return std::make_pair(&ed, e * d_rbs + rb); });
    }
    return bad;
}
