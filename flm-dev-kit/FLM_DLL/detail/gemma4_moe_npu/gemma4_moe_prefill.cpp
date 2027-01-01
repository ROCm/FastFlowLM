// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_prefill.cpp
/// \brief Batched prefill of Gemma 4 MoE, see gemma4_moe_prefill.hpp
#include <algorithm>
#include <cassert>
#include <chrono>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include "gemma4_moe_prefill.hpp"

using namespace gemma4_moe_cpu;

namespace {
const bool time_prefill = std::getenv("GEMMA4_MOE_TIME_PREFILL") != nullptr;
// GEMMA4_MOE_MM_HOST=1: every dequant_mm on the host instead (for comparisons)
const bool mm_forced_host = std::getenv("GEMMA4_MOE_MM_HOST") != nullptr;
// GEMMA4_MOE_MM_CHECK=1: every NPU dequant_mm also on the host, cosine printed (the
// routed experts then go one at a time); 2: the host's result is carried forward
const int mm_check = std::getenv("GEMMA4_MOE_MM_CHECK") ? std::atoi(std::getenv("GEMMA4_MOE_MM_CHECK")) : 0;
// GEMMA4_MOE_BATCH_CHECK=1: every batched expert run checked against the host, cosine printed
const bool batch_check = std::getenv("GEMMA4_MOE_BATCH_CHECK") != nullptr;
// GEMMA4_MOE_ATTN_HOST=1: the attention on the host even with the matmuls on the NPU
const bool attn_forced_host = std::getenv("GEMMA4_MOE_ATTN_HOST") != nullptr;
// GEMMA4_MOE_ATTN_CHECK=1: every NPU attention also on the host, cosine printed
const bool attn_check = std::getenv("GEMMA4_MOE_ATTN_CHECK") != nullptr;
// GEMMA4_MOE_SWA_PARTS=<n>: a sliding layer's NPU attention in n runs over parts of the
// query rows, the host readying a part while the NPU runs the one before (1: one run)
const int sliding_parts =
    std::max(1, std::getenv("GEMMA4_MOE_SWA_PARTS") ? std::atoi(std::getenv("GEMMA4_MOE_SWA_PARTS")) : 2);
// GEMMA4_MOE_QKV_PARTS=<n>: with the attention on the NPU, a layer's q|k|v projection in two
// runs (n >= 2; 1: one run), the host readying the first run's rows while the NPU computes the
// second: a sliding layer's first attention part, a global layer's first L - L / n rows
const int qkv_parts =
    std::max(1, std::getenv("GEMMA4_MOE_QKV_PARTS") ? std::atoi(std::getenv("GEMMA4_MOE_QKV_PARTS")) : 4);
// GEMMA4_MOE_O_PARTS=<n>: on the NPU, a layer's o projection in two runs (n >= 2), the last
// 1 / n of the rows second, the host taking the first run's rows (residual, the FFN's input
// norms) while the NPU computes the second
const int o_parts =
    std::max(1, std::getenv("GEMMA4_MOE_O_PARTS") ? std::atoi(std::getenv("GEMMA4_MOE_O_PARTS")) : 4);
// GEMMA4_MOE_NPU_TIMELINE=1: with GEMMA4_MOE_TIME_PREFILL, the NPU's busy time and its
// idle gaps by the runs around them; the batched experts' rows (real / computed)
const bool npu_timeline = std::getenv("GEMMA4_MOE_NPU_TIMELINE") != nullptr;
// GEMMA4_MOE_XB=0: the batched experts' up_gate x as bf16 (the core converts it), not
// converted to bfp16 by the host (gemma4_moe_prefill_overlay::DQ_XB_X)
const bool expert_xb = !std::getenv("GEMMA4_MOE_XB") || std::atoi(std::getenv("GEMMA4_MOE_XB")) != 0;
// GEMMA4_MOE_XBY=1 (with XB): the down's bfp16 x straight from the up_gate's GLU (DQ_XB_Y),
// not the GLU output as bf16 that the down's cores convert. Off by default: on Ryzen AI
// HX 370 the down of a later group, reading it, gave run-to-run different rows (~35 ms at 2K)
const bool expert_xby = expert_xb && std::getenv("GEMMA4_MOE_XBY") && std::atoi(std::getenv("GEMMA4_MOE_XBY")) != 0;
// GEMMA4_MOE_DENSE_XB=<bits>: which dense projections read x as bfp16, not as bf16 the cores
// convert (gemma4_moe_prefill_overlay::start_dq_xb): 1 the q|k|v, 2 the up_gate (both made by
// the host norms that make x), 8 (with 2) the down, straight from the up_gate's GLU (DQ_XB_Y),
// 4 the o (the attention output converted by the host); default 15, 0 none
const int dense_xb_mode = std::getenv("GEMMA4_MOE_DENSE_XB") ? std::atoi(std::getenv("GEMMA4_MOE_DENSE_XB")) : 15;
const bool dense_xb = dense_xb_mode != 0;
using host_clock = std::chrono::steady_clock;

/// \brief adds the time since `t` to `acc` and moves `t` on
void lap(double& acc, host_clock::time_point& t) {
    const host_clock::time_point now = host_clock::now();
    acc += std::chrono::duration<double, std::micro>(now - t).count();
    t = now;
}

/// \brief cosine of a and b over n elements, a with row stride lda and b with ldb
///        (cols columns per row)
double cosine(const bf16* a, size_t lda, const bf16* b, size_t ldb, size_t rows, size_t cols) {
    double dot = 0, na = 0, nb = 0;
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            const double x = (double)a[r * lda + c], y = (double)b[r * ldb + c];
            dot += x * y; na += x * x; nb += y * y;
        }
    }
    return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
}

/// the batched experts' buffer sets, as overlay batch_buffer() indices: x (and the
/// down output) 3, the GLU output 2. Not the staging buffers (0, 1): the first groups
/// are gathered while the dense MLP still runs in those. Then the XB x of the q|k|v
/// and of the dense up_gate (xb_input).
enum { X_SET = 2, H_SET = 5, SETS = 7, XB_QKV = 7, XB_UP = 8, XB_O = 9 };
}  // namespace

// =============================================================================
// weight views
// =============================================================================
q4k_matrix gemma4_moe_prefill_context::qkv(int layer, const buffer<u8>& proj) const {
    const gemma4_moe_layer_type_t t = desc.layer_type(layer);
    q4k_matrix m;
    m.base = proj.data() + desc.proj_layout[t].qkv;
    m.K = desc.D;
    m.N = desc.q_dim(t) + desc.k_dim(t) + desc.v_proj_dim(t);   // each reorder_cpy(.., 2) on its own
    return m;
}

q4k_matrix gemma4_moe_prefill_context::o(int layer, const buffer<u8>& proj) const {
    const gemma4_moe_layer_type_t t = desc.layer_type(layer);
    q4k_matrix m;
    m.base = proj.data() + desc.proj_layout[t].o;
    m.K = desc.q_dim(t);
    m.N = desc.D_PAD;
    return m;
}

q4k_matrix gemma4_moe_prefill_context::up_gate(int layer, const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.proj_layout[desc.layer_type(layer)].up;
    m.K = desc.D;
    m.N = 2 * desc.dense_size;
    return m;
}

q4k_matrix gemma4_moe_prefill_context::down(int layer, const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.proj_layout[desc.layer_type(layer)].down;
    m.K = desc.dense_size;
    m.N = desc.D_PAD;
    return m;
}

q4k_matrix gemma4_moe_prefill_context::expert_up_gate(int layer, int expert, const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.proj_layout[desc.layer_type(layer)].experts + (size_t)expert * desc.expert_bytes;
    m.K = desc.D;
    m.N = 2 * desc.expert_size;                     // [up 64 | gate 64] per round
    m.kind = q4k_matrix::expert_channels;
    m.channel_bytes = desc.expert_bytes / 2;
    m.part_offset = 0;                              // each stream starts with its up/gate blocks
    return m;
}

q4k_matrix gemma4_moe_prefill_context::expert_down(int layer, int expert, const buffer<u8>& proj) const {
    q4k_matrix m = expert_up_gate(layer, expert, proj);
    m.K = desc.expert_size;
    m.N = desc.D;
    m.part_offset = gemma4_moe_detail::q4k_bytes(2 * desc.expert_size, desc.D) / 2;   // ... then its down blocks
    return m;
}

// =============================================================================
// forward
// =============================================================================
void gemma4_moe_prefill_context::_reserve(int L) {
    if (L <= capacity) return;
    capacity = L;
    const size_t D = desc.D, D_PAD = desc.D_PAD;
    const size_t qkv_row = std::max(desc.SWA_DQ + 2 * desc.SWA_DK, desc.DQ + desc.DK);
    const size_t k_row = std::max(desc.SWA_DK, desc.DK);
    xn.resize((size_t)L * D);
    qkv_out.resize((size_t)L * qkv_row);
    k_new.resize((size_t)L * k_row);
    v_new.resize((size_t)L * k_row);
    attn_out.resize((size_t)L * std::max(desc.SWA_DQ, desc.DQ));
    proj_out.resize((size_t)L * D_PAD);
    fused.resize((size_t)L * 2 * std::max(desc.dense_size, desc.expert_size));
    hid.resize((size_t)L * std::max(desc.dense_size, desc.expert_size));
    dense_n.resize((size_t)L * D);
    logits.resize((size_t)L * desc.num_experts);
    moe_sum.resize((size_t)L * D);
    xn_xb.resize((size_t)L * D / 8 * 9);
}

void gemma4_moe_prefill_context::prewarm(int L) {
    _reserve(L);
    prefill_pool();
    if (!overlay || mm_forced_host) return;
    using overlay_t = gemma4_moe_prefill_overlay;
    // staging 0 / 1 (_stage): the largest row each one takes
    const int stage_rows = std::max(overlay_t::dq_rows(L), gemma4_moe_prefill_attention::attn_rows(L));
    size_t row0 = desc.D_PAD, row1 = std::max<size_t>(desc.D_PAD, desc.dense_size);
    for (int t = 0; t < gemma4_moe_total_layer_types; t++) {
        const gemma4_moe_layer_type_t type = (gemma4_moe_layer_type_t)t;
        row0 = std::max<size_t>(row0, desc.q_dim(type));
        row1 = std::max<size_t>(row1, desc.q_dim(type) + desc.k_dim(type) + desc.v_proj_dim(type));
    }
    overlay->staging(0, (size_t)stage_rows * row0);
    overlay->staging(1, (size_t)stage_rows * row1);
    // the batched experts (_moe_batched): about L * top_k rows over every expert, each
    // job's rows padded to dq_rows, in batch_groups groups (one may run over by a job)
    const int G = std::max(1, batch_groups);
    const int per_expert = (L * (int)desc.top_k_experts + (int)desc.num_experts - 1) / (int)desc.num_experts;
    auto rows_of = [](int n) { return std::max(overlay_t::dq_rows(n), overlay_t::dq_rows(n, true)); };
    const size_t total = (size_t)rows_of(L) + (size_t)desc.num_experts * rows_of(per_expert);
    const size_t last = G > 1 ? total * _batch_last_pct() / 100 : total;
    const size_t rows = std::max(last, G > 1 ? (total - last + G - 2) / (G - 1) : total) + rows_of(L);
    for (int g = 0; g < std::min(G, 3); g++) overlay->batch_buffer(X_SET + g, rows * overlay_t::padded_rows(desc.D));
    for (int g = 0; g < std::min(G, 2); g++) overlay->batch_buffer(H_SET + g, rows * desc.expert_size);
    overlay->batch_slots(2 * (G + 1));
    if (dense_xb) {
        for (const int i : {(int)XB_QKV, (int)XB_UP}) overlay->batch_buffer(i, (size_t)stage_rows * desc.D * 9 / 16);
        if (dense_xb_mode & 4)
            overlay->batch_buffer(XB_O, (size_t)stage_rows * std::max(desc.SWA_DQ, desc.DQ) * 9 / 16);
    }
}

void gemma4_moe_prefill_context::forward(bf16* x, int L, int pos0, std::vector<gemma4_moe_layer_buffers>& layers,
                                         uint32_t MAX_L, const int* blk) {
    _reserve(L);
    prefill_pool();   // its threads start now, not in the first layer's timings
    std::fill(std::begin(stage_us), std::end(stage_us), 0.0);
    attn_sliding_us = attn_global_us = moe_sync_us = 0.0;
    if (attn_npu) attn_npu->pack_us = 0.0;
    for (int g = 0; g < 2; g++) rope_cos[g].clear(), rope_sin[g].clear();   // made by the first layer of each type
    if (overlay) {
        overlay->seq_us = overlay->elf_us = overlay->run_us = 0.0;
        overlay->sync_us = overlay->copy_us = overlay->mm_us = 0.0;
        overlay->record_timeline = npu_timeline;
        overlay->timeline.clear();
    }
    moe_rows_real = moe_rows_run = 0;
    mm_on_npu = overlay && !mm_forced_host;
    attn_input_normed = ffn_input_normed = false;
    xbq.index = XB_QKV;
    xbf.index = XB_UP;
    xbo.index = XB_O;
    xbq.ready = xbf.ready = xbo.ready = false;
    // staging lines the host may have left dirty: flushed once, then tracked
    for (int i = 0; mm_on_npu && i < 2; i++) {
        if (stage_dirty[i] == 0) continue;
        buffer<bf16>& b = overlay->batch_buffer(i, 0);
        if (b.size()) b.sync_to_device();
        stage_dirty[i] = 0;
    }
    // the NPU attention's buffers for this chunk, made while no run is in flight (see reserve_global)
    for (int layer = 0; mm_on_npu && attn_npu && !attn_forced_host && layer < (int)desc.num_hidden_layers; layer++) {
        const gemma4_moe_layer_type_t type = desc.layer_type(layer);
        const int DH = desc.head_dim(type);
        if (desc.is_global_layer_idx(layer)) {
            if (gemma4_moe_prefill_attention::global_fits(pos0, L, (int)desc.get_kv_rows(type, MAX_L)))
                attn_npu->reserve_global(pos0, L, desc.num_kv_heads, DH);
        } else if (gemma4_moe_prefill_attention::sliding_fits(desc.num_attention_heads, desc.swa_num_kv_heads, DH,
                                                              desc.sliding_window)) {
            attn_npu->reserve_sliding(desc.sliding_window, L, desc.swa_num_kv_heads, DH);
        }
    }
    const host_clock::time_point t0 = host_clock::now();

    for (uint32_t layer = 0; layer < desc.num_hidden_layers; layer++) {
        _attention_block(layer, x, L, pos0, layers[layer], MAX_L, blk);
        _ffn(layer, x, L, layers[layer], layer + 1 < desc.num_hidden_layers ? &layers[layer + 1] : nullptr);
    }

    if (time_prefill) {
        static const char* names[S_COUNT] = {"rms norm", "dequant_mm q|k|v", "dequant_mm o", "q/k/v norm + rope + kv store",
                                             "attention", "dequant_mm dense", "router",
                                             "dequant_mm experts", "glu + residual + gather",
                                             "batched experts: gather", "batched experts: weighted sum"};
        const double total = std::chrono::duration<double, std::micro>(host_clock::now() - t0).count();
        std::cout << "[gemma4_moe prefill] " << L << " tokens at " << pos0 << ": " << total / 1000.0 << " ms ("
                  << total / L / 1000.0 << " ms/token), dequant_mm on " << (mm_on_npu ? "NPU" : "host") << std::endl;
        for (int s = 0; s < S_COUNT; s++) {
            std::cout << "    " << names[s] << ": " << stage_us[s] / 1000.0 << " ms" << std::endl;
        }
        std::cout << "    (of the attention: sliding runs " << attn_sliding_us / 1000.0 << " ms, global runs "
                  << attn_global_us / 1000.0 << " ms, of them packing K / V "
                  << (attn_npu ? attn_npu->pack_us : 0.0) / 1000.0 << " ms)" << std::endl;
        std::cout << "    (of the batched gather / weighted sum: BO syncs " << moe_sync_us / 1000.0 << " ms)" << std::endl;
        if (overlay) {
            std::cout << "    (of the experts: writing batched runs " << overlay->seq_us / 1000.0 << " ms, their ELF "
                      << overlay->elf_us / 1000.0 << " ms, the runs " << overlay->run_us / 1000.0 << " ms)" << std::endl;
            std::cout << "    (overlay: BO syncs " << overlay->sync_us / 1000.0 << " ms, copies " << overlay->copy_us / 1000.0
                      << " ms, dequant_mm runs " << overlay->mm_us / 1000.0 << " ms)" << std::endl;
        }
        if (overlay && npu_timeline && !overlay->timeline.empty()) _timeline_report(t0);
    }
}

/// A routed expert's blocks alternate between two channel streams; the run walks
/// them from the same start, so only the stride goes with it (channel_bytes).
/// part_offset picks the expert's up|gate or down part inside each stream.
size_t gemma4_moe_prefill_context::_w_offset(const q4k_matrix& w, const gemma4_moe_layer_buffers& buf) const {
    const bool experts = w.kind == q4k_matrix::expert_channels;
    return (size_t)(w.base - buf.proj->data()) + (experts ? w.part_offset : 0);
}

bf16* gemma4_moe_prefill_context::_stage(int index, std::vector<bf16>& host, size_t row, int L) {
    if (!mm_on_npu) return host.data();
    const int rows = std::max(gemma4_moe_prefill_overlay::dq_rows(L), gemma4_moe_prefill_attention::attn_rows(L));
    return overlay->staging(index, (size_t)rows * row);
}

int gemma4_moe_prefill_context::_stage_index(const bf16* p, size_t* at) {
    for (int i = 0; overlay && p && i < 2; i++) {
        const buffer<bf16>& b = overlay->batch_buffer(i, 0);
        if (b.size() && p >= b.data() && p < b.data() + b.size()) {
            if (at) *at = (size_t)(p - b.data());
            return i;
        }
    }
    return -1;
}

void gemma4_moe_prefill_context::_host_wrote(const bf16* p, size_t elems) {
    size_t at = 0;
    const int i = _stage_index(p, &at);
    if (i >= 0) stage_dirty[i] = std::max(stage_dirty[i], at + elems);
}

void gemma4_moe_prefill_context::_overlay_mm(bf16* y, const bf16* x, int L, gemma4_moe_layer_buffers& buf,
                                             const q4k_matrix& w, int Dout, int Dy, int piece, int w_rows,
                                             unsigned flags) {
    using overlay_t = gemma4_moe_prefill_overlay;
    // a staging buffer is used in place only from its start (else copied through)
    size_t x_at = 0, y_at = 0;
    int xi = _stage_index(x, &x_at), yi = _stage_index(y, &y_at);
    if (x_at) xi = -1;
    if (y_at) yi = -1;
    if (mm_check) {
        flags = 0;   // the check reads x and y, and may write y
    } else {
        if (xi >= 0 && stage_dirty[xi] == 0) flags |= overlay_t::DQ_X_CLEAN;
        if (yi >= 0 && stage_dirty[yi] == 0) flags |= overlay_t::DQ_Y_CLEAN;
    }
    const bool experts = w.kind == q4k_matrix::expert_channels;
    overlay->dequant_mm(y, x, L, *buf.proj, _w_offset(w, buf), w.K, Dout, experts ? w.channel_bytes : 0, piece,
                        w_rows, flags);
    const size_t L_pad = (size_t)overlay_t::dq_rows(L);
    if (!(flags & overlay_t::DQ_X_CLEAN)) _flushed(xi, L_pad * w.K);
    if (!(flags & overlay_t::DQ_Y_CLEAN)) _flushed(yi, L_pad * Dy);
}

int gemma4_moe_prefill_context::_mm_split(const q4k_matrix& w, int L, int split) {
    using overlay_t = gemma4_moe_prefill_overlay;
    if (!mm_on_npu || mm_check || overlay_t::padded_rows(w.N) != w.N || !overlay_t::fits(w.K, w.N)) return 0;
    if (split <= 0 || split >= L) return 0;
    // both runs' rows inside the staging buffers
    const size_t end = (size_t)std::max(overlay_t::dq_rows(split), split + overlay_t::dq_rows(L - split));
    if (overlay->batch_buffer(0, 0).size() < end * w.K || overlay->batch_buffer(1, 0).size() < end * w.N) return 0;
    return split;
}

flm_rt::run gemma4_moe_prefill_context::_mm_in_parts(bf16* y, const q4k_matrix& w, const bf16* x, int L, int split,
                                                     gemma4_moe_layer_buffers& buf) {
    using overlay_t = gemma4_moe_prefill_overlay;
    buffer<bf16>& bx = overlay->batch_buffer(0, 0);
    buffer<bf16>& by = overlay->batch_buffer(1, 0);
    if (x != bx.data() || y != by.data()) throw std::logic_error("gemma4_moe: a matmul in parts off the staging buffers");
    // the syncs a dequant_mm makes, once for both runs: x's rows flushed, the host's
    // lines over y's written back (before the NPU writes there)
    const size_t x_elems = (size_t)L * w.K;
    const size_t y_elems = (size_t)std::max(overlay_t::dq_rows(split), split + overlay_t::dq_rows(L - split)) * w.N;
    if (stage_dirty[0]) {
        sync_parallel(bx, true, 0, x_elems * sizeof(bf16),
                      [&] { bx.sync_range_to_device_exact(0, x_elems * sizeof(bf16)); });
        _flushed(0, x_elems);
    }
    if (stage_dirty[1]) {
        sync_parallel(by, true, 0, y_elems * sizeof(bf16), [&] { by.sync_to_device(y_elems); });
        _flushed(1, y_elems);
    }
    const size_t w_off = _w_offset(w, buf);
    flm_rt::run first = overlay->start_dq_rows(by, bx, 0, split, L, *buf.proj, w_off, w.K, w.N);
    overlay->wait_dq_rows(first);
    return overlay->start_dq_rows(by, bx, split, L - split, L, *buf.proj, w_off, w.K, w.N);
}

bool gemma4_moe_prefill_context::_dense_xb(const q4k_matrix& w) const {
    using overlay_t = gemma4_moe_prefill_overlay;
    return dense_xb && mm_on_npu && !mm_check && w.K == (int)desc.D && w.K % 256 == 0
        && overlay_t::padded_rows(w.N) == w.N && overlay_t::fits(w.K, w.N);
}

int gemma4_moe_prefill_context::_qkv_xb_split(int layer, int L) const {
    if (qkv_parts < 2) return 0;
    // as _attention_block's qkv_first; each run's rows inside the staging buffers
    const bool global = desc.is_global_layer_idx(layer);
    const int round = gemma4_moe_prefill_attention::ROUND;
    const int s = (global ? L - L / std::max(2, qkv_parts) : L / std::max(2, sliding_parts)) / round * round;
    return s > 0 && _xb_jobs_fit(L, s, 0) ? s : 0;
}

bool gemma4_moe_prefill_context::_xb_jobs_fit(int L, int s1, int s2) {
    using overlay_t = gemma4_moe_prefill_overlay;
    // every job but the last one without padding rows; the last one's inside the staging rows
    int last = 0;
    for (const int s : {s1, s2}) {
        if (s <= 0) continue;
        if (s <= last || s >= L || overlay_t::dq_rows(s - last, true) != s - last) return false;
        last = s;
    }
    return last + overlay_t::dq_rows(L - last, true)
        <= std::max(overlay_t::dq_rows(L), gemma4_moe_prefill_attention::attn_rows(L));
}

void gemma4_moe_prefill_context::_xb_begin(xb_input& in, int L, int D, int split, int split2) {
    using overlay_t = gemma4_moe_prefill_overlay;
    in.L = L;
    in.D = D;
    in.ready = false;
    in.jobs = 1;
    in.start[0] = 0;
    for (const int s : {split, split2}) {
        if (s > in.start[in.jobs - 1] && s < L) in.start[in.jobs++] = s;
    }
    in.start[in.jobs] = L;
    const int rows = std::max(overlay_t::dq_rows(L), gemma4_moe_prefill_attention::attn_rows(L));
    in.b = &overlay->batch_buffer(in.index, (size_t)rows * D * 9 / 16);
    const int last = in.start[in.jobs - 1];
    const int end = last + overlay_t::dq_rows(L - last, true);
    for (int l = L; l < end; l++) _xb_row(in, l, nullptr);   // the padding rows (flushed with the last rows)
}

void gemma4_moe_prefill_context::_xb_row(const xb_input& in, int l, const bf16* row) {
    using overlay_t = gemma4_moe_prefill_overlay;
    // its job's rows from r0, `covered` of them: [D / 256 k slices][covered / 16 tiles][32 k8][16 rows][9 B]
    const int D = in.D, j = in.job(l), r0 = in.start[j];
    const int covered = overlay_t::dq_rows(in.start[j + 1] - r0, true);
    const int t = l - r0;
    uint8_t* const dst = reinterpret_cast<uint8_t*>(in.b->data()) + (size_t)r0 * D * 9 / 8 + (size_t)(t / 16) * 4608
                       + (size_t)(t % 16) * 9;
    static thread_local std::vector<uint8_t> b;
    b.resize((size_t)D / 8 * 9);
    if (row) overlay_t::to_bfp16(b.data(), row, D);
    else std::fill(b.begin(), b.end(), (uint8_t)0);
    for (int ks = 0; ks < D / 256; ks++) {
        uint8_t* const o = dst + (size_t)ks * covered * 288;
        const uint8_t* const s = b.data() + (size_t)ks * 288;
        for (int k8 = 0; k8 < 32; k8++) memcpy(o + k8 * 144, s + k8 * 9, 9);
    }
}

void gemma4_moe_prefill_context::_xb_sync(const xb_input& in, int r0, int r1) {
    using overlay_t = gemma4_moe_prefill_overlay;
    const int D = in.D;
    for (int j = 0; j < in.jobs; j++) {
        const int jr = in.start[j], n = in.start[j + 1] - jr;
        const int covered = overlay_t::dq_rows(n, true);
        const int lo = std::max(r0, jr) - jr, hi = (r1 >= in.L ? jr + covered : std::min(r1, jr + covered)) - jr;
        if (lo >= hi) continue;
        const size_t base = (size_t)jr * D * 9 / 8;
        if (lo == 0 && hi == covered) {   // the whole job: one range
            const size_t bytes = (size_t)covered * D * 9 / 8;
            sync_parallel(*in.b, true, base, bytes, [&] { in.b->sync_range_to_device_exact(base, bytes); });
            continue;
        }
        const size_t t0 = lo / 16, t1 = (hi + 15) / 16;
        for (int ks = 0; ks < D / 256; ks++) {
            const size_t off = base + (size_t)ks * covered * 288 + t0 * 4608, bytes = (t1 - t0) * 4608;
            sync_parallel(*in.b, true, off, bytes, [&] { in.b->sync_range_to_device_exact(off, bytes); });
        }
    }
}

void gemma4_moe_prefill_context::_xb_from(const xb_input& in, buffer<bf16>& b, int pitch, int r0, int r1) {
    if (r1 <= r0) return;
    const size_t off = (size_t)r0 * pitch * sizeof(bf16), bytes = (size_t)(r1 - r0) * pitch * sizeof(bf16);
    sync_parallel(b, false, off, bytes, [&] { b.sync_range_from_device_exact(off, bytes); });
    const bf16* const p = b.data();
    for_rows(r0, r1, [&](int l) { _xb_row(in, l, p + (size_t)l * pitch); });
    _xb_sync(in, r0, r1);
}

flm_rt::run gemma4_moe_prefill_context::_xb_start(const xb_input& in, int row0, int L, const q4k_matrix& w,
                                                  gemma4_moe_layer_buffers& buf, int piece) {
    return overlay->start_dq_xb(overlay->batch_buffer(1, 0), *in.b, row0, L, *buf.proj, _w_offset(w, buf), w.K, w.N,
                                piece);
}

void gemma4_moe_prefill_context::_mm(bf16* y, const q4k_matrix& w, const bf16* x, int L, gemma4_moe_layer_buffers& buf,
                                     unsigned flags) {
    using overlay_t = gemma4_moe_prefill_overlay;
    const int Dout = overlay_t::padded_rows(w.N);
    if (!mm_on_npu || !overlay_t::fits(w.K, Dout) || w.N % 128 != 0) {
        dequant_mm(y, w, x, L);
        return;
    }
    _overlay_mm(y, x, L, buf, w, Dout, Dout, 0, Dout != w.N ? w.N : 0, flags);

    // GEMMA4_MOE_MM_CHECK=1: the same product on the host, reported per shape
    if (mm_check) {
        std::vector<bf16> ref((size_t)L * w.N);
        dequant_mm(ref.data(), w, x, L);
        const double cos = cosine(y, w.N, ref.data(), w.N, L, w.N);
        std::cout << "[gemma4_moe mm] L " << L << ", " << w.K << " -> " << w.N << ", w_offset " << _w_offset(w, buf)
                  << ": cos " << cos << (cos > 0.99 ? "  OK" : "  BAD") << std::endl;
        if (mm_check > 1) {
            memcpy(y, ref.data(), ref.size() * sizeof(bf16));
            _host_wrote(y, ref.size());
        }
    }
}

void gemma4_moe_prefill_context::_mm_glu(bf16* h, const q4k_matrix& w, const bf16* x, int L, int piece,
                                         gemma4_moe_layer_buffers& buf, unsigned flags) {
    using overlay_t = gemma4_moe_prefill_overlay;
    const int width = w.N / 2;
    if (!mm_on_npu || !overlay_t::fits(w.K, w.N)) {
        dequant_mm(fused.data(), w, x, L);
        gelu_glu(h, fused.data(), L, width, piece);
        return;
    }
    _overlay_mm(h, x, L, buf, w, w.N, width, piece, 0, flags);

    if (mm_check) {
        dequant_mm(fused.data(), w, x, L);
        std::vector<bf16> ref((size_t)L * width);
        gelu_glu(ref.data(), fused.data(), L, width, piece);
        const double cos = cosine(h, width, ref.data(), width, L, width);
        std::cout << "[gemma4_moe mm] L " << L << ", " << w.K << " -> " << w.N << " + gelu glu " << piece << ", w_offset "
                  << _w_offset(w, buf) << ": cos " << cos << (cos > 0.99 ? "  OK" : "  BAD") << std::endl;
        if (mm_check > 1) {
            memcpy(h, ref.data(), ref.size() * sizeof(bf16));
            _host_wrote(h, ref.size());
        }
    }
}

void gemma4_moe_prefill_context::_attention_block(int layer, bf16* x, int L, int pos0, gemma4_moe_layer_buffers& buf,
                                                  uint32_t MAX_L, const int* blk) {
    const gemma4_moe_layer_type_t type = desc.layer_type(layer);
    const bool global = desc.is_global_layer_idx(layer);
    const int D = desc.D, DH = desc.head_dim(type);
    const int H = desc.num_attention_heads, KVH = global ? desc.num_kv_heads : desc.swa_num_kv_heads;
    const int q_dim = desc.q_dim(type), k_dim = desc.k_dim(type);
    const bf16* norms = buf.rms->data();
    host_clock::time_point t = host_clock::now();

    // on the NPU: normed x and the attention output in staging 0, q|k|v and o's
    // output in staging 1
    const q4k_matrix w_qkv = qkv(layer, *buf.proj);
    bf16* const s_xn = _stage(0, xn, std::max(D, q_dim), L);
    bf16* const s_qkv = _stage(1, qkv_out, std::max<size_t>(w_qkv.N, desc.D_PAD), L);
    bf16* const s_attn = mm_on_npu ? s_xn : attn_out.data();
    bf16* const s_proj = mm_on_npu ? s_qkv : proj_out.data();

    if (!attn_input_normed) {   // else the previous layer's _ffn wrote it
        // input_layernorm; for an XB x into xn, then as bfp16 (a staging line left dirty
        // could be written back over what the NPU writes there later)
        const bool q_xb = _dense_xb(w_qkv) && (dense_xb_mode & 1);
        bf16* const n = q_xb ? xn.data() : s_xn;
        rms_norm(n, D, x, D, norms + 0 * (size_t)D, L, D, desc.rms_norm_eps);
        if (q_xb) {
            _xb_begin(xbq, L, D, _qkv_xb_split(layer, L));
            for_rows(0, L, [&](int l) { _xb_row(xbq, l, n + (size_t)l * D); });
            xbq.ready = true;
        } else {
            _host_wrote(s_xn, (size_t)L * D);
        }
    }
    attn_input_normed = false;
    lap(stage_us[S_NORM], t);

    // the decode cache: a global layer stores kvbfp on device and uses transient BF16 scratch
    // (global_kv_k/v) during prefill; a sliding layer keeps a BF16 ring in buf.kv_cache.
    const int rows = (int)desc.get_kv_rows(type, MAX_L);
    const int window = global ? 0 : (int)desc.sliding_window;
    if (global) {
        const size_t need = (size_t)(pos0 + L) * k_dim;
        if (global_kv_k.size() < need) global_kv_k.resize(need);
        if (global_kv_v.size() < need) global_kv_v.resize(need);
    }
    bf16* const ck = global ? global_kv_k.data() : buf.kv_cache->data();
    bf16* const cv = global ? global_kv_v.data() : ck + (size_t)rows * k_dim;

    // the attention on the NPU, q read from staging 1 and o written into staging 0. A
    // sliding layer whose chunk has an image block stays on the host (a block's rows
    // also see the rest of the block).
    bool image_rows = false;
    for (int l = 0; blk && !global && l < L && !image_rows; l++) image_rows = blk[l] >= 0;
    const bool npu_attn = mm_on_npu && attn_npu && !attn_forced_host && !image_rows
                       && (global ? gemma4_moe_prefill_attention::global_fits(pos0, L, rows)
                                  : gemma4_moe_prefill_attention::sliding_fits(H, KVH, DH, window));

    // q|k|v; for the NPU attention, which sees its rows part by part (_attention_npu), no
    // invalidate of them all here, and (GEMMA4_MOE_QKV_PARTS) in two runs: the second
    // still on the NPU while _attention_npu readies the first one's rows
    // (its first part: the first sliding attention part's rows, half the rows if one part;
    // a global layer's first L - L / qkv_parts)
    const int round = gemma4_moe_prefill_attention::ROUND;
    const int qkv_first = global ? L - L / std::max(2, qkv_parts) : L / std::max(2, sliding_parts);
    int qkv_split = npu_attn && qkv_parts >= 2 && !xbq.ready ? _mm_split(w_qkv, L, qkv_first / round * round) : 0;
    flm_rt::run qkv_rest;
    if (xbq.ready) {
        // x as bfp16 (xbq), in its layout's runs: two from xbq.split (the second one left
        // running for the NPU attention) or one; y as _mm_in_parts / _mm leave it
        using overlay_t = gemma4_moe_prefill_overlay;
        if (xbq.L != L || xbq.D != w_qkv.K || s_qkv != overlay->batch_buffer(1, 0).data())
            throw std::logic_error("gemma4_moe: the q|k|v's XB x not of this block");
        xbq.ready = false;
        buffer<bf16>& by = overlay->batch_buffer(1, 0);
        const int s = xbq.split();
        const size_t y_elems =
            (size_t)(s ? s + overlay_t::dq_rows(L - s, true) : overlay_t::dq_rows(L, true)) * w_qkv.N;
        if (stage_dirty[1]) {
            sync_parallel(by, true, 0, y_elems * sizeof(bf16), [&] { by.sync_to_device(y_elems); });
            _flushed(1, y_elems);
        }
        _xb_sync(xbq, 0, L);
        qkv_split = npu_attn ? s : 0;
        if (s) {
            flm_rt::run first = _xb_start(xbq, 0, s, w_qkv, buf, 0);
            overlay->wait_dq_rows(first);
            qkv_rest = _xb_start(xbq, s, L - s, w_qkv, buf, 0);
            if (!qkv_split) overlay->wait_dq_rows(qkv_rest);
        } else {
            flm_rt::run run = _xb_start(xbq, 0, L, w_qkv, buf, 0);
            overlay->wait_dq_rows(run);
        }
        if (!npu_attn) {   // the host attention reads q|k|v (the NPU one syncs its rows itself)
            const size_t bytes = (size_t)L * w_qkv.N * sizeof(bf16);
            sync_parallel(by, false, 0, bytes, [&] { by.sync_range_from_device_exact(0, bytes); });
        }
    } else if (qkv_split) {
        qkv_rest = _mm_in_parts(s_qkv, w_qkv, s_xn, L, qkv_split, buf);
    } else {
        _mm(s_qkv, w_qkv, s_xn, L, buf, npu_attn ? gemma4_moe_prefill_overlay::DQ_Y_UNREAD : 0u);
    }
    lap(stage_us[S_MM_ATTN], t);

    // where q/k norm + RoPE put this chunk's K / V: on the NPU straight into what the
    // attention reads (a global layer's cache rows, a sliding layer's unrolled window,
    // whose row 0 is position win_begin), else k_new / v_new
    bf16* k_out = k_new.data();
    bf16* v_out = v_new.data();
    int win_begin = 0;
    if (npu_attn && global) {
        k_out = ck + (size_t)pos0 * k_dim;
        v_out = cv + (size_t)pos0 * k_dim;
    } else if (npu_attn) {
        attn_npu->reserve_window(window, L, k_dim);
        win_begin = std::max(0, pos0 - window + 1);
        k_out = attn_npu->window_k() + (size_t)(pos0 - win_begin) * k_dim;
        v_out = attn_npu->window_v() + (size_t)(pos0 - win_begin) * k_dim;
    }

    // rope/rms buffer: [cos DH/2 | sin DH/2 | q_norm DH | k_norm DH]
    const bf16* q_norm = buf.rope_rms->data() + DH;
    const bf16* k_norm = q_norm + DH;
    std::vector<float>& cos_t = rope_cos[global];
    std::vector<float>& sin_t = rope_sin[global];
    if (cos_t.empty()) rope_table(cos_t, sin_t, desc.inv_freq(type), L, pos0);
    // on the NPU only it reads q, K and V next: streaming stores
    const auto rope = [&](int r0, int r1) {
        const size_t c = (size_t)r0 * (DH / 2);
        qkv_norm_rope(s_qkv + (size_t)r0 * w_qkv.N, k_out + (size_t)r0 * k_dim, v_out + (size_t)r0 * k_dim, r1 - r0,
                      H, KVH, DH, global, cos_t.data() + c, sin_t.data() + c, q_norm, k_norm, desc.rms_norm_eps,
                      npu_attn);
    };
    _host_wrote(s_qkv, (size_t)L * w_qkv.N);
    // o's x as bfp16 (xbo, GEMMA4_MOE_DENSE_XB bit 4): the attention output in jobs of one
    // run each, the rest converted while o runs the first. A sliding layer's two: its
    // earlier attention parts' rows (the host converts them while the NPU runs its last
    // part, _attention_npu) and the rest; a global layer's three: its first L / o_parts
    // (converted before o), the rest up to o's split (GEMMA4_MOE_O_PARTS), the rest. The
    // host norms a job's rows while the next one runs.
    xbo.ready = false;
    xbo_done = 0;
    if (npu_attn && (dense_xb_mode & 4) && o_parts >= 2 && !mm_check) {
        using overlay_t = gemma4_moe_prefill_overlay;
        const q4k_matrix w_o = o(layer, *buf.proj);
        const int s = (L - L / o_parts) / round * round;
        int first = global ? L / o_parts / round * round
                  : sliding_parts >= 2 ? (int)((int64_t)L * (sliding_parts - 1) / sliding_parts) / round * round : 0;
        if (first >= s && global) first = 0;
        const int last = global || first <= 0 ? s : 0;   // a sliding layer's: none (one more run costs more)
        if (s > 0 && _xb_jobs_fit(L, first, last) && w_o.K == q_dim && w_o.K % 256 == 0
            && overlay_t::padded_rows(w_o.N) == w_o.N && overlay_t::fits(w_o.K, w_o.N)) {
            _xb_begin(xbo, L, w_o.K, first, last);
            xbo.ready = true;
        }
    }
    if (npu_attn) {   // it norms and ropes the rows as it needs them
        _attention_npu(layer, L, pos0, buf, rows, win_begin, w_qkv.N, rope, MAX_L, qkv_split, &qkv_rest);
        lap(stage_us[S_ATTN], t);
    } else {
        rope(0, L);
        lap(stage_us[S_ROPE_KV], t);
        _attention_host(layer, L, pos0, buf, rows, blk, w_qkv.N, s_attn, s_qkv, t, MAX_L);
    }

    // o; on the NPU (GEMMA4_MOE_O_PARTS) in two runs, the host taking the first one's rows
    // below while the NPU computes the second's. The FFN's input (staging 0, pitch D) is
    // fetched first: its rows before the split lie below o's input rows after it
    // (pitch q_dim >= D).
    const q4k_matrix w_o = o(layer, *buf.proj);
    bf16* f_xn = nullptr;
    int o_split = 0;
    flm_rt::run o_rest;
    const bool o_xb = xbo.ready && stage_dirty[0] == 0;   // (a dirty staging 0 line: the bf16 x)
    xbo.ready = false;
    if (o_xb) {
        // x as bfp16 (xbo): the first job's run, the rest converted meanwhile, the second
        // left running as o_rest (the host takes the jobs' rows below, job by job)
        using overlay_t = gemma4_moe_prefill_overlay;
        buffer<bf16>& by = overlay->batch_buffer(1, 0);
        buffer<bf16>& bo = overlay->batch_buffer(0, 0);
        if (xbo.L != L || xbo.jobs < 2 || s_proj != by.data() || s_attn != bo.data())
            throw std::logic_error("gemma4_moe: o's XB x not of this block");
        const int s = xbo.start[1], last = xbo.start[xbo.jobs - 1];
        const size_t y_elems = (size_t)(last + overlay_t::dq_rows(L - last, true)) * w_o.N;
        if (stage_dirty[1]) {
            sync_parallel(by, true, 0, y_elems * sizeof(bf16), [&] { by.sync_to_device(y_elems); });
            _flushed(1, y_elems);
        }
        _xb_from(xbo, bo, q_dim, xbo_done, s);
        flm_rt::run first = _xb_start(xbo, 0, s, w_o, buf, 0);
        _xb_from(xbo, bo, q_dim, std::max(s, xbo_done), L);
        overlay->wait_dq_rows(first);
        o_rest = _xb_start(xbo, s, xbo.start[2] - s, w_o, buf, 0);
        o_split = s;
        f_xn = _stage(0, xn, desc.D_PAD, L);   // (the attention output is read)
    } else {
        if (mm_on_npu && o_parts >= 2 && D <= w_o.K
            && overlay->batch_buffer(0, 0).size()
                   >= (size_t)std::max(gemma4_moe_prefill_overlay::dq_rows(L), gemma4_moe_prefill_attention::attn_rows(L))
                          * desc.D_PAD) {
            o_split = _mm_split(w_o, L, (L - L / o_parts) / round * round);
            if (o_split) f_xn = _stage(0, xn, desc.D_PAD, L);   // no growth (checked): s_attn stays
        }
        if (o_split) {
            o_rest = _mm_in_parts(s_proj, w_o, s_attn, L, o_split, buf);
        } else {
            _mm(s_proj, w_o, s_attn, L, buf);
        }
    }
    lap(stage_us[S_MM_O], t);
    // h1 = h + post_attention_layernorm(o), into x
    if (!mm_on_npu) {
        rms_norm(xn.data(), D, s_proj, desc.D_PAD, norms + 1 * (size_t)D, L, D, desc.rms_norm_eps);
        add_rows(x, xn.data(), D, L, D);
        lap(stage_us[S_GLU_ADD], t);
        return;
    }
    // on the NPU in the same pass over the rows: the FFN's input norms, the dense MLP's
    // pre_feedforward_layernorm into its staging 0 (streaming stores: only the NPU reads
    // it) and the experts' pre_feedforward_layernorm_2 into xn (the same values as their
    // own rms_norm)
    if (!f_xn) f_xn = _stage(0, xn, desc.D_PAD, L);
    assert(reinterpret_cast<uintptr_t>(f_xn) % 32 == 0 && (D * sizeof(bf16)) % 32 == 0);
    // the dense up_gate's x as bfp16 (xbf) instead of f_xn
    const bool f_xb = _dense_xb(up_gate(layer, *buf.proj)) && (dense_xb_mode & 2);
    if (f_xb) _xb_begin(xbf, L, D, 0);
    const bf16* w_post = norms + 1 * (size_t)D;
    const bf16* w_dense = norms + 3 * (size_t)D;
    const bf16* w_moe = norms + 2 * (size_t)D;
    const float eps = desc.rms_norm_eps;
    const auto norm_rows = [&](int r0, int r1) {
      for_rows(r0, r1, [&](int l) {
        const bf16* p = s_proj + (size_t)l * desc.D_PAD;
        bf16* xr = x + (size_t)l * D;
        alignas(64) bf16 n[16];
        const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_squares(p, D) / D + eps));
        for (int d = 0; d < D; d += 16) {
            store16(n, _mm512_mul_ps(_mm512_mul_ps(load16(p + d), r), load16(w_post + d)));
            store16(xr + d, _mm512_add_ps(load16(xr + d), load16(n)));
        }
        const __m512 r2 = _mm512_set1_ps(1.0f / std::sqrt(sum_squares(xr, D) / D + eps));
        bf16* mo = xn.data() + (size_t)l * D;
        if (f_xb) {
            static thread_local std::vector<bf16> fr;
            fr.resize(D);
            for (int d = 0; d < D; d += 16) {
                const __m512 v = _mm512_mul_ps(load16(xr + d), r2);
                store16(fr.data() + d, _mm512_mul_ps(v, load16(w_dense + d)));
                store16(mo + d, _mm512_mul_ps(v, load16(w_moe + d)));
            }
            _xb_row(xbf, l, fr.data());
            return;
        }
        bf16* fo = f_xn + (size_t)l * D;
        for (int d = 0; d < D; d += 16) {
            const __m512 v = _mm512_mul_ps(load16(xr + d), r2);
            store16_nt(fo + d, _mm512_mul_ps(v, load16(w_dense + d)));
            store16(mo + d, _mm512_mul_ps(v, load16(w_moe + d)));
        }
        _mm_sfence();
      });
    };
    if (o_split) {
        // per part: o's rows seen from the device, the pass, the FFN input's rows flushed
        buffer<bf16>& b_y = overlay->batch_buffer(1, 0);
        buffer<bf16>& b_f = overlay->batch_buffer(0, 0);
        const auto part = [&](int r0, int r1) {
            const size_t y_row = (size_t)desc.D_PAD * sizeof(bf16), f_row = (size_t)D * sizeof(bf16);
            sync_parallel(b_y, false, r0 * y_row, (r1 - r0) * y_row,
                          [&] { b_y.sync_range_from_device_exact(r0 * y_row, (r1 - r0) * y_row); });
            norm_rows(r0, r1);
            if (f_xb) _xb_sync(xbf, r0, r1);
            else sync_parallel(b_f, true, r0 * f_row, (r1 - r0) * f_row,
                               [&] { b_f.sync_range_to_device_exact(r0 * f_row, (r1 - r0) * f_row); });
        };
        if (o_xb) {   // job j - 1's rows while job j runs
            for (int j = 1; j < xbo.jobs; j++) {
                part(xbo.start[j - 1], xbo.start[j]);
                overlay->wait_dq_rows(o_rest);
                if (j + 1 < xbo.jobs)
                    o_rest = _xb_start(xbo, xbo.start[j + 1], xbo.start[j + 2] - xbo.start[j + 1], w_o, buf, 0);
            }
            part(xbo.start[xbo.jobs - 1], L);
        } else {
            part(0, o_split);
            overlay->wait_dq_rows(o_rest);
            part(o_split, L);
        }
    } else {
        norm_rows(0, L);
        if (f_xb) _xb_sync(xbf, 0, L);
        else _host_wrote(f_xn, (size_t)L * D);
    }
    xbf.ready = f_xb;
    ffn_input_normed = true;
    lap(stage_us[S_GLU_ADD], t);
}

void gemma4_moe_prefill_context::_attention_host(int layer, int L, int pos0, gemma4_moe_layer_buffers& buf, int rows,
                                                 const int* blk, int q_stride, bf16* s_attn, const bf16* s_qkv,
                                                 host_clock::time_point& t, uint32_t MAX_L) {
    const gemma4_moe_layer_type_t type = desc.layer_type(layer);
    const bool global = desc.is_global_layer_idx(layer);
    const int DH = desc.head_dim(type);
    const int H = desc.num_attention_heads, KVH = global ? desc.num_kv_heads : desc.swa_num_kv_heads;
    const int k_dim = desc.k_dim(type);

    // the cache rows before pos0 may have come from the NPU: see them first
    kv_source kv;
    if (global) {
        if (pos0 > 0) {
            gemma4_moe_kvbfp::unpack_prefill_global_prefix(
                *buf.kv_cache, global_kv_k.data(), global_kv_v.data(), MAX_L, (uint32_t)pos0, (uint32_t)k_dim, (uint32_t)k_dim);
        }
        kv.cache_k = global_kv_k.data();
        kv.cache_v = global_kv_v.data();
    } else {
        if (pos0 > 0) buf.kv_cache->sync_from_device();
        kv.cache_k = buf.kv_cache->data();
        kv.cache_v = kv.cache_k + (size_t)rows * k_dim;
    }
    kv.cache_rows = rows;
    kv.ring = !global;
    kv.k_new = k_new.data();
    kv.v_new = v_new.data();
    kv.row = k_dim;
    kv.pos0 = pos0;
    attention(s_attn, s_qkv, q_stride, kv, L, pos0, H, KVH, DH,
              global ? 0 : (int)desc.sliding_window, global ? nullptr : blk);
    _host_wrote(s_attn, (size_t)L * desc.q_dim(type));
    lap(stage_us[S_ATTN], t);

    // this chunk's K/V into the decode cache: packed kvbfp on global layers, BF16 ring on sliding layers
    if (global) {
        gemma4_moe_kvbfp::pack_and_sync_global_cache(
            k_new.data(), v_new.data(), *buf.kv_cache, MAX_L, (uint32_t)pos0, (uint32_t)L, (uint32_t)k_dim, (uint32_t)k_dim);
    } else {
        bf16* ck = buf.kv_cache->data();
        bf16* cv = ck + (size_t)rows * k_dim;
        const int first = std::max(0, L - rows);
        for_rows(first, L, [&](int l) {
            const size_t slot = (size_t)((pos0 + l) % rows);
            memcpy(ck + slot * k_dim, k_new.data() + (size_t)l * k_dim, k_dim * sizeof(bf16));
            memcpy(cv + slot * k_dim, v_new.data() + (size_t)l * k_dim, k_dim * sizeof(bf16));
        });
        buf.kv_cache->sync_to_device();
    }
    lap(stage_us[S_ROPE_KV], t);
}

void gemma4_moe_prefill_context::_attention_npu(int layer, int L, int pos0, gemma4_moe_layer_buffers& buf, int rows,
                                                int win_begin, int q_stride, const std::function<void(int, int)>& rope,
                                                uint32_t MAX_L, int split, flm_rt::run* qkv_rest) {
    const gemma4_moe_layer_type_t type = desc.layer_type(layer);
    const bool global = desc.is_global_layer_idx(layer);
    const int DH = desc.head_dim(type);
    const int H = desc.num_attention_heads, KVH = global ? desc.num_kv_heads : desc.swa_num_kv_heads;
    const int q_dim = desc.q_dim(type), k_dim = desc.k_dim(type);
    const int window = global ? 0 : (int)desc.sliding_window;
    const size_t row_bytes = (size_t)k_dim * sizeof(bf16);
    bf16* const ck = global ? global_kv_k.data() : buf.kv_cache->data();
    bf16* const cv = global ? global_kv_v.data() : ck + (size_t)rows * k_dim;
    buffer<bf16>& b_o = overlay->batch_buffer(0, 0);   // staging 0
    buffer<bf16>& b_q = overlay->batch_buffer(1, 0);   // staging 1

    // q|k|v of rows r0 .. r1 - 1 seen from the qkv projection (DQ_Y_UNREAD), normed and
    // roped on the host, q flushed (q's rows past L are computed and dropped)
    const auto ready = [&](int r0, int r1) {
        const size_t off = (size_t)r0 * q_stride * sizeof(bf16), bytes = (size_t)(r1 - r0) * q_stride * sizeof(bf16);
        sync_parallel(b_q, false, off, bytes, [&] { b_q.sync_range_from_device_exact(off, bytes); });
        rope(r0, r1);
        sync_parallel(b_q, true, off, bytes, [&] { b_q.sync_range_to_device_exact(off, bytes); });
    };
    const int L_begin = pos0 - win_begin;   // position of the first query row in the kv rows read
    bf16* const wk = global ? ck : attn_npu->window_k();
    bf16* const wv = global ? cv : attn_npu->window_v();
    if (global) {
        int packed = 0;
        if (split) {
            // unpack existing kvbfp prefix before pos0, then ready and pack the first part
            // while the NPU computes the rest of qkv
            if (pos0 > 0) {
                gemma4_moe_kvbfp::unpack_prefill_global_prefix(
                    *buf.kv_cache, ck, cv, MAX_L, (uint32_t)pos0, (uint32_t)k_dim, (uint32_t)k_dim);
            }
            ready(0, split);
            packed = attn_npu->pack_global(ck, cv, pos0, L, KVH, DH, pos0 + split);
            overlay->wait_dq_rows(*qkv_rest);
            ready(split, L);
        } else {
            if (pos0 > 0) {
                gemma4_moe_kvbfp::unpack_prefill_global_prefix(
                    *buf.kv_cache, ck, cv, MAX_L, (uint32_t)pos0, (uint32_t)k_dim, (uint32_t)k_dim);
            }
            ready(0, L);
        }
        _flushed(1, (size_t)L * q_stride);
        // Pack this chunk's K/V rows into the device kvbfp decode cache.
        gemma4_moe_kvbfp::pack_and_sync_global_cache(
            ck + (size_t)pos0 * k_dim, cv + (size_t)pos0 * k_dim, *buf.kv_cache, MAX_L,
            (uint32_t)pos0, (uint32_t)L, (uint32_t)k_dim, (uint32_t)k_dim);
        const host_clock::time_point t_run = host_clock::now();
        attn_npu->run_global(b_o, q_dim, b_q, q_stride, ck, cv, rows, pos0, L, H, KVH, DH, packed);
        attn_global_us += std::chrono::duration<double, std::micro>(host_clock::now() - t_run).count();
    } else {
        // the window: the ring's positions win_begin .. pos0 - 1 in order, then this chunk's
        if (pos0 > 0) buf.kv_cache->sync_from_device();
        for_rows(win_begin, pos0, [&](int p) {
            memcpy(wk + (size_t)(p - win_begin) * k_dim, ck + (size_t)(p % rows) * k_dim, row_bytes);
            memcpy(wv + (size_t)(p - win_begin) * k_dim, cv + (size_t)(p % rows) * k_dim, row_bytes);
        });
        // the query rows in parts of whole rounds, one run each: the host readies a part
        // (rope, q flush, start_sliding's packing of its K / V; the rows past its last key
        // as zero: nothing an earlier call left there can reach the result) while the NPU
        // runs the part before
        // With q|k|v in two runs, the rows of the first (= the first part's) readied and
        // packed while the NPU computes the rest.
        int readied = 0, packed = 0;
        if (split) {
            ready(0, split);
            packed = attn_npu->pack_sliding(L_begin, split, KVH, DH, 0);
            overlay->wait_dq_rows(*qkv_rest);
            readied = split;
        }
        const host_clock::time_point t_run = host_clock::now();
        const int round = gemma4_moe_prefill_attention::ROUND;
        flm_rt::run run;
        int last_r0 = 0;
        for (int p = 0, r0 = 0; r0 < L; p++) {
            const int r1 = p + 1 >= sliding_parts ? L
                                                  : std::min(L, (int)((int64_t)L * (p + 1) / sliding_parts) / round * round);
            if (r1 <= r0) continue;
            if (r1 > readied) ready(std::max(r0, readied), r1);
            // the window rows packed already: an earlier part's, or the readied rows'
            // (all the part reads if it is just them)
            const int pack_from = r0 ? L_begin + r0 : !split ? 0 : r1 == split ? packed : L_begin + split;
            run = attn_npu->start_sliding(b_o, q_dim, b_q, q_stride, L_begin + r0, r1 - r0, H, KVH, DH, window, r0,
                                          pack_from, r0 ? &run : nullptr);
            last_r0 = r0;
            r0 = r1;
        }
        _flushed(1, (size_t)L * q_stride);

        // while it runs: this chunk's last `rows` positions into the decode ring
        const int first = std::max(0, L - rows);
        for_rows(first, L, [&](int l) {
            const size_t slot = (size_t)((pos0 + l) % rows);
            memcpy(ck + slot * k_dim, wk + (size_t)(L_begin + l) * k_dim, row_bytes);
            memcpy(cv + slot * k_dim, wv + (size_t)(L_begin + l) * k_dim, row_bytes);
        });
        buf.kv_cache->sync_to_device();
        // o's XB x: the earlier parts' output rows (done) as bfp16 meanwhile
        if (xbo.ready && xbo.L == L && last_r0 > 0 && stage_dirty[0] == 0) {
            _xb_from(xbo, b_o, q_dim, 0, last_r0);
            xbo_done = last_r0;
        }
        attn_npu->wait_sliding(run);   // an overlay run: the o projection after it needs no full switch
        attn_sliding_us += std::chrono::duration<double, std::micro>(host_clock::now() - t_run).count();
    }

    // GEMMA4_MOE_ATTN_CHECK=1: the same attention on the host, over the kv rows the NPU read
    if (attn_check) {
        if (global && pos0 > 0) buf.kv_cache->sync_from_device();
        b_o.sync_range_from_device_exact(0, (size_t)L * q_dim * sizeof(bf16));
        kv_source kv;
        kv.cache_k = wk;
        kv.cache_v = wv;
        kv.cache_rows = global ? rows : attn_npu->window_rows();
        kv.k_new = wk + (size_t)L_begin * k_dim;
        kv.v_new = wv + (size_t)L_begin * k_dim;
        kv.row = k_dim;
        kv.pos0 = L_begin;
        std::vector<bf16> ref((size_t)L * q_dim);
        attention(ref.data(), b_q.data(), q_stride, kv, L, L_begin, H, KVH, DH, window, nullptr);
        const double cos = cosine(b_o.data(), q_dim, ref.data(), q_dim, L, q_dim);
        std::cout << "[gemma4_moe attn] layer " << layer << (global ? " global" : " sliding") << ", L " << L << " at "
                  << pos0 << ": cos " << cos << (cos > 0.999 ? "  OK" : "  BAD") << std::endl;
    }
}

void gemma4_moe_prefill_context::_ffn(int layer, bf16* x, int L, gemma4_moe_layer_buffers& buf,
                                      const gemma4_moe_layer_buffers* next) {
    using overlay_t = gemma4_moe_prefill_overlay;
    const int D = desc.D, E = desc.num_experts, W = desc.expert_size;
    const bf16* norms = buf.rms->data();
    const float eps = desc.rms_norm_eps;
    host_clock::time_point t = host_clock::now();

    // dense MLP: pre_feedforward_layernorm, then post_feedforward_layernorm_1 into dense_n
    // on the NPU: normed x and down's output in staging 0, the GLU output in staging 1
    bf16* const s_xn = _stage(0, xn, desc.D_PAD, L);
    bf16* const s_hid = _stage(1, hid, desc.dense_size, L);
    bf16* const s_proj = mm_on_npu ? s_xn : proj_out.data();
    // both input norms already written by _attention_block (on the NPU)?
    const bool normed = ffn_input_normed;
    ffn_input_normed = false;
    if (!normed) {
        rms_norm(s_xn, D, x, D, norms + 3 * (size_t)D, L, D, eps);
        _host_wrote(s_xn, (size_t)L * D);
    }
    lap(stage_us[S_NORM], t);
    const bool up_xb = normed && xbf.ready;   // its x as bfp16 already (_attention_block)
    xbf.ready = false;
    auto dense_mlp = [&] {
        // the GLU output only feeds down: no sync of it
        if (up_xb) {
            const q4k_matrix w = up_gate(layer, *buf.proj);
            buffer<bf16>& by = overlay->batch_buffer(1, 0);
            if (xbf.L != L || s_hid != by.data()) throw std::logic_error("gemma4_moe: the up_gate's XB x not of this block");
            const size_t y_elems = (size_t)overlay_t::dq_rows(L, true) * (w.N / 2);
            if (stage_dirty[1]) {
                sync_parallel(by, true, 0, y_elems * sizeof(bf16), [&] { by.sync_to_device(y_elems); });
                _flushed(1, y_elems);
            }
            // down's x as bfp16 too, straight from the GLU (DQ_XB_Y), its output into staging 0
            const q4k_matrix wd = down(layer, *buf.proj);
            buffer<bf16>& b0 = overlay->batch_buffer(0, 0);
            const bool down_xb = (dense_xb_mode & 8) && wd.K == w.N / 2 && wd.K % 256 == 0
                              && overlay_t::padded_rows(wd.N) == wd.N && overlay_t::fits(wd.K, wd.N) && s_proj == b0.data();
            flm_rt::run run = overlay->start_dq_xb(by, *xbf.b, 0, L, *buf.proj, _w_offset(w, buf), w.K, w.N,
                                                   gemma4_moe_desc::UP_GATE_ROWS_PER_ROUND, down_xb);
            overlay->wait_dq_rows(run);
            if (down_xb) {
                const size_t d_elems = (size_t)overlay_t::dq_rows(L, true) * wd.N;
                if (stage_dirty[0]) {
                    sync_parallel(b0, true, 0, d_elems * sizeof(bf16), [&] { b0.sync_to_device(d_elems); });
                    _flushed(0, d_elems);
                }
                run = overlay->start_dq_xb(b0, by, 0, L, *buf.proj, _w_offset(wd, buf), wd.K, wd.N);
                overlay->wait_dq_rows(run);
                const size_t bytes = (size_t)L * wd.N * sizeof(bf16);
                sync_parallel(b0, false, 0, bytes, [&] { b0.sync_range_from_device_exact(0, bytes); });
                return;
            }
        } else {
            _mm_glu(s_hid, up_gate(layer, *buf.proj), s_xn, L, gemma4_moe_desc::UP_GATE_ROWS_PER_ROUND, buf,
                    overlay_t::DQ_Y_UNREAD);
        }
        _mm(s_proj, down(layer, *buf.proj), s_hid, L, buf);
    };
    // on the NPU its runs go on another thread while this one routes (the router reads
    // h1, not the MLP's output; xn is not a staging buffer then)
    std::future<void> dense;
    if (mm_on_npu && !mm_check) {
        dense = std::async(std::launch::async, dense_mlp);
    } else {
        dense_mlp();
        lap(stage_us[S_MM_DENSE], t);
    }

    // MoE input: pre_feedforward_layernorm_2(h1); the router weight is folded for it
    if (!normed) rms_norm(xn.data(), D, x, D, norms + 2 * (size_t)D, L, D, eps);
    router_logits(logits.data(), xn.data(), norms + desc.router_w_offset[0], norms + desc.router_w_offset[1], L, D, E);
    std::vector<expert_task> tasks = route(logits.data(), *buf.expert_scale, L, E, desc.top_k_experts);
    const bool batched = mm_on_npu && !mm_check;
    if (!batched) std::fill(moe_sum.begin(), moe_sum.begin() + (size_t)L * D, 0.0f);   // batched: its first add stores
    lap(stage_us[S_ROUTER], t);
    // the dense MLP's end, then (on the NPU while the first expert run is on it) its
    // output normed into dense_n
    auto dense_wait = [&] {
        t = host_clock::now();
        if (dense.valid()) {
            dense.get();
            lap(stage_us[S_MM_DENSE], t);   // what the router and the first gathers did not hide
        }
    };
    // where finish_row puts the next layer's input norm (its _attention_block's s_xn),
    // fetched once the dense MLP is done with staging 0
    bf16* next_xn = nullptr;
    bool next_xb = false;   // ... as bfp16 (xbq) instead
    auto dense_norm = [&] {
        t = host_clock::now();
        rms_norm(dense_n.data(), D, s_proj, desc.D_PAD, norms + 4 * (size_t)D, L, D, eps);
        if (next && mm_on_npu) {
            const gemma4_moe_layer_type_t next_type = desc.layer_type(layer + 1);
            next_xn = _stage(0, xn, std::max(D, (int)desc.q_dim(next_type)), L);
            next_xb = _dense_xb(qkv(layer + 1, *next->proj)) && (dense_xb_mode & 1);
            if (next_xb) _xb_begin(xbq, L, D, _qkv_xb_split(layer + 1, L));
        }
        lap(stage_us[S_NORM], t);
    };

    // h = (h1 + post_feedforward_layernorm(dense_n + post_feedforward_layernorm_2(moe))) * layer_scalar,
    // row l once its expert sum m is complete; on the NPU also the next layer's
    // input_layernorm (streaming stores: only the NPU reads it). dense_n + moe goes into
    // the thread's own row, not back into dense_n: nothing reads it again.
    const bf16* w_moe = norms + 5 * (size_t)D;
    const bf16* w_post = norms + 6 * (size_t)D;
    const bf16* w_next = next ? next->rms->data() : nullptr;
    const float scalar = buf.layer_scalar;
    auto finish_row = [&](int l, const float* m) {
        static thread_local std::vector<float> own;
        own.resize(D);
        const float* dn = dense_n.data() + (size_t)l * D;
        float* f = own.data();
        bf16* xr = x + (size_t)l * D;
        const __m512 rm = _mm512_set1_ps(1.0f / std::sqrt(sum_squares(m, D) / D + eps));
        for (int d = 0; d < D; d += 16) {
            const __m512 mn = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(m + d), rm), load16(w_moe + d));
            _mm512_storeu_ps(f + d, _mm512_add_ps(_mm512_loadu_ps(dn + d), mn));
        }
        const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_squares(f, D) / D + eps));
        const __m512 sc = _mm512_set1_ps(scalar);
        for (int d = 0; d < D; d += 16) {
            const __m512 y = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(f + d), r), load16(w_post + d));
            store16(xr + d, _mm512_mul_ps(_mm512_add_ps(load16(xr + d), y), sc));
        }
        if (next_xb) {
            static thread_local std::vector<bf16> nr;
            nr.resize(D);
            const __m512 rn = _mm512_set1_ps(1.0f / std::sqrt(sum_squares(xr, D) / D + eps));
            for (int d = 0; d < D; d += 16)
                store16(nr.data() + d, _mm512_mul_ps(_mm512_mul_ps(load16(xr + d), rn), load16(w_next + d)));
            _xb_row(xbq, l, nr.data());
        } else if (next_xn) {
            bf16* o = next_xn + (size_t)l * D;
            const __m512 rn = _mm512_set1_ps(1.0f / std::sqrt(sum_squares(xr, D) / D + eps));
            for (int d = 0; d < D; d += 16)
                store16_nt(o + d, _mm512_mul_ps(_mm512_mul_ps(load16(xr + d), rn), load16(w_next + d)));
            _mm_sfence();
        }
    };

    if (batched) {
        _moe_batched(layer, L, tasks, buf, dense_wait, dense_norm, finish_row);   // times its own stages
        t = host_clock::now();
    } else {
        dense_wait();
        dense_norm();
        // each expert on its own tokens, gathered into a dense block, then scattered back
        // with its weight into the fp32 sum
        std::vector<bf16> xe, he, ye;
        for (const expert_task& task : tasks) {
            const int n = (int)task.tokens.size();
            xe.resize((size_t)n * D);
            he.resize((size_t)n * W);
            ye.resize((size_t)n * D);
            for (int i = 0; i < n; i++) {
                memcpy(xe.data() + (size_t)i * D, xn.data() + (size_t)task.tokens[i] * D, D * sizeof(bf16));
            }
            lap(stage_us[S_GLU_ADD], t);
            _mm_glu(he.data(), expert_up_gate(layer, task.expert, *buf.proj), xe.data(), n,
                    gemma4_moe_desc::EXPERT_ROWS_PER_ROUND, buf);
            lap(stage_us[S_MM_EXPERT], t);
            _mm(ye.data(), expert_down(layer, task.expert, *buf.proj), he.data(), n, buf);
            lap(stage_us[S_MM_EXPERT], t);
            // a token appears once per expert, so rows never collide inside one task
            for_rows(0, n, [&](int i) {
                float* acc = moe_sum.data() + (size_t)task.tokens[i] * D;
                const bf16* y = ye.data() + (size_t)i * D;
                for (int d = 0; d < D; d++) acc[d] += task.weights[i] * (float)y[d];
            });
            lap(stage_us[S_GLU_ADD], t);
        }
        for_rows(0, L, [&](int l) { finish_row(l, moe_sum.data() + (size_t)l * D); });
        lap(stage_us[S_GLU_ADD], t);
    }
    if (next_xn) {
        if (next_xb) xbq.ready = true;
        else _host_wrote(next_xn, (size_t)L * D);
        attn_input_normed = true;
    }
}

void gemma4_moe_prefill_context::_moe_batched(int layer, int L, const std::vector<expert_task>& tasks,
                                              gemma4_moe_layer_buffers& buf, const std::function<void()>& npu_free,
                                              const std::function<void()>& first_running,
                                              const std::function<void(int, const float*)>& row_done) {
    using overlay_t = gemma4_moe_prefill_overlay;
    const int D = desc.D, W = desc.expert_size;
    // a routed expert's down has D rows; the overlay runs it with D rounded up to 512
    // (the extra outputs read earlier rows again), so its output rows are DY apart
    const int DY = overlay_t::padded_rows(D);
    const int piece = gemma4_moe_desc::EXPERT_ROWS_PER_ROUND;
    host_clock::time_point t = host_clock::now();

    // One job per routed expert, in task order. Each job owns overlay_t::dq_rows(n) rows
    // of the batch buffers; its padding rows hold whatever was there (their outputs
    // are never read).
    struct job_t {
        int task;          // index into tasks
        int n;             // its tokens
        int row;           // first row in the batch buffers
        q4k_matrix ug, dn;
    };
    std::vector<job_t> jobs;
    for (int k = 0; k < (int)tasks.size(); k++) {
        jobs.push_back({k, (int)tasks[k].tokens.size(), 0, expert_up_gate(layer, tasks[k].expert, *buf.proj),
                        expert_down(layer, tasks[k].expert, *buf.proj)});
    }
    if (jobs.empty()) {
        npu_free();
        first_running();
        std::fill(moe_sum.begin(), moe_sum.begin() + (size_t)L * D, 0.0f);
        for_rows(0, L, [&](int l) { row_done(l, moe_sum.data() + (size_t)l * D); });
        return;
    }

    // each token's rows, in task order: the order the per-expert path adds them in
    std::vector<int> first(L + 1, 0), at(L);
    for (const expert_task& task : tasks)
        for (int tok : task.tokens) first[tok + 1]++;
    for (int l = 0; l < L; l++) first[l + 1] += first[l];
    std::vector<std::pair<int, int>> entry(first[L]);   // (job, row within the job)
    std::copy(first.begin(), first.end() - 1, at.begin());
    for (int j = 0; j < (int)jobs.size(); j++) {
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
    // x (and the down output) has 3 buffer sets (g % 3), the GLU output 2 (g % 2):
    // no run touches a buffer the host is using.
    struct group_t {
        int j0, j1, rows;
        std::vector<std::pair<int, int>> rows_of;   // (job, row within the job) per real row
        std::vector<overlay_t::dq_job> ug, dn;
    };
    std::vector<group_t> groups;
    {
        int total = 0;
        for (const job_t& job : jobs) total += overlay_t::dq_rows(job.n, expert_xb);
        // group k ends once the groups so far have goal(k) rows: the last one about
        // batch_last % of them, the others equal shares of the rest
        const int Gt = std::max(1, batch_groups);
        const long long rest = Gt > 1 ? (long long)total * (100 - _batch_last_pct()) / 100 : total;
        int done = 0;
        for (int j0 = 0; j0 < (int)jobs.size();) {
            const int k = (int)groups.size();
            const long long goal = k + 1 >= Gt ? total : rest * (k + 1) / (Gt - 1);
            group_t g{j0, j0, 0, {}, {}, {}};
            while (g.j1 < (int)jobs.size() && (g.j1 == j0 || done + g.rows < goal)) {
                const int j = g.j1++;
                job_t& job = jobs[j];
                job.row = g.rows;
                g.ug.push_back({g.rows, job.n, _w_offset(job.ug, buf), job.ug.channel_bytes, piece, 0});
                g.dn.push_back({g.rows, job.n, _w_offset(job.dn, buf), job.dn.channel_bytes, 0, D});
                for (int i = 0; i < job.n; i++) g.rows_of.push_back({j, i});
                g.rows += overlay_t::dq_rows(job.n, expert_xb);
            }
            j0 = g.j1;
            done += g.rows;
            groups.push_back(std::move(g));
        }
    }
    const int G = (int)groups.size();
    for (const job_t& job : jobs) {
        moe_rows_real += job.n;
        moe_rows_run += overlay_t::dq_rows(job.n, expert_xb);
    }

    // buffers: grown here, before any run uses them
    std::vector<buffer<bf16>*> xs(G), hs(G);
    {
        size_t need[SETS] = {};
        for (int g = 0; g < G; g++) {
            const size_t rows = groups[g].rows;
            need[X_SET + g % 3] = std::max(need[X_SET + g % 3], rows * DY);
            need[H_SET + g % 2] = std::max(need[H_SET + g % 2], rows * W);
        }
        // past what _reserve made (routing skewed more than it allows for): only once the
        // dense MLP's runs are done (a buffer made while a run is in flight, see reserve_global)
        bool grow = false;
        for (int i = 0; i < SETS; i++) grow |= need[i] > overlay->batch_buffer(i, 0).size();
        if (grow) npu_free();
        for (int i = 0; i < SETS; i++)
            if (need[i]) overlay->batch_buffer(i, need[i]);
        for (int g = 0; g < G; g++) {
            xs[g] = &overlay->batch_buffer(X_SET + g % 3, 0);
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
    const int first_op = overlay_t::after(overlay_t::OP_DQ);   // the dense MLP's runs
    std::future<void> writer = std::async(std::launch::async, [&] {
        for (size_t k = 0; k < order.size(); k++) {
            const int id = order[k];
            try {
                const group_t& gr = groups[id / 2];
                if (id % 2 == 0) {
                    overlay->prepare_batch(id, gr.ug, D, 2 * W, id == 0 ? first_op : overlay_t::after(overlay_t::OP_DQ),
                                           true, expert_xby ? overlay_t::DQ_XB_X | overlay_t::DQ_XB_Y
                                                 : expert_xb ? overlay_t::DQ_XB_X : 0u);
                } else {
                    overlay->prepare_batch(id, gr.dn, W, DY, overlay_t::after(overlay_t::OP_DQ), false,
                                           expert_xby ? overlay_t::DQ_XB_X : expert_xb ? overlay_t::DQ_XB_ROWS : 0u);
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
    // NPU's alone (fused GLU), so they are never synced.
    std::future<void> npu;   // the run in flight
    auto launch = [&](int id, buffer<bf16>* y, buffer<bf16>* x) {
        npu = std::async(std::launch::async, [&, id, y, x] {
            ready[id].get();
            overlay->run_batch(id, *y, *x, *buf.proj, overlay_t::SYNC_NONE);
        });
    };
    auto wait_npu = [&] {
        npu.get();
        lap(stage_us[S_MM_EXPERT], t);
    };

    // gather: each real row is its token's normed input. Streaming stores: the host
    // never reads these rows back, and the flush then finds no dirty line
    assert((D * sizeof(bf16)) % 64 == 0);
    // XB: the rows as bfp16 once (xn_xb), then each job's 16-row tiles in the XB layout
    const size_t xb_row = (size_t)D / 8 * 9;
    if (expert_xb) {
        prefill_pool().run(L, [&](int64_t r0, int64_t r1, int) {
            for (int64_t l = r0; l < r1; l++) overlay_t::to_bfp16(xn_xb.data() + l * xb_row, xn.data() + l * D, D);
        });
    }
    auto gather_xb = [&](int g) {
        const group_t& gr = groups[g];
        uint8_t* xd = reinterpret_cast<uint8_t*>(xs[g]->data());
        std::vector<std::pair<int, int>> tiles;   // (job, 16-row tile)
        for (int j = gr.j0; j < gr.j1; j++)
            for (int T = 0; T < overlay_t::dq_rows(jobs[j].n, true) / 16; T++) tiles.push_back({j, T});
        prefill_pool().run((int64_t)tiles.size(), [&](int64_t i0, int64_t i1, int) {
            for (int64_t i = i0; i < i1; i++) {
                const job_t& job = jobs[tiles[i].first];
                const int T = tiles[i].second;
                const size_t covered = overlay_t::dq_rows(job.n, true);
                const uint8_t* rows[16];
                for (int r = 0; r < 16; r++) {
                    const int k = 16 * T + r;
                    rows[r] = k < job.n ? xn_xb.data() + (size_t)tasks[job.task].tokens[k] * xb_row : nullptr;
                }
                uint8_t* base = xd + (size_t)job.row * xb_row + (size_t)T * 4608;
                for (int ks = 0; ks < D / 256; ks++) overlay_t::xb_tile(base + (size_t)ks * covered * 288, rows, ks);
            }
            _mm_sfence();
        });
        const host_clock::time_point t_sync = host_clock::now();
        const size_t x_elems = (size_t)gr.rows * D / 16 * 9;
        sync_parallel(*xs[g], true, 0, x_elems * sizeof(bf16), [&] { xs[g]->sync_to_device(x_elems); });
        moe_sync_us += std::chrono::duration<double, std::micro>(host_clock::now() - t_sync).count();
        lap(stage_us[S_GATHER], t);
    };
    auto gather = [&](int g) {
        if (expert_xb) return gather_xb(g);
        const group_t& gr = groups[g];
        bf16* xd = xs[g]->data();
        assert(reinterpret_cast<uintptr_t>(xd) % 64 == 0);
        const int n = (int)gr.rows_of.size();
        prefill_pool().run(n, [&](int64_t r0, int64_t r1, int) {
            for (int r = (int)r0; r < (int)r1; r++) {
                const job_t& job = jobs[gr.rows_of[r].first];
                const int i = gr.rows_of[r].second;
                const int tok = tasks[job.task].tokens[i];
                const __m512i* src = reinterpret_cast<const __m512i*>(xn.data() + (size_t)tok * D);
                __m512i* dst = reinterpret_cast<__m512i*>(xd + (size_t)(job.row + i) * D);
                for (size_t k = 0; k < D * sizeof(bf16) / 64; k++) _mm512_stream_si512(dst + k, _mm512_loadu_si512(src + k));
            }
            _mm_sfence();
        });
        const host_clock::time_point t_sync = host_clock::now();
        const size_t x_elems = (size_t)gr.rows * D;
        sync_parallel(*xs[g], true, 0, x_elems * sizeof(bf16), [&] { xs[g]->sync_to_device(x_elems); });
        moe_sync_us += std::chrono::duration<double, std::micro>(host_clock::now() - t_sync).count();
        lap(stage_us[S_GATHER], t);
    };
    // scatter: the token's rows of this group, weighted, in task order; the last group's
    // completes every row (row_done), its sums in the thread's own row (only row_done
    // reads them: no write-back of moe_sum)
    auto scatter = [&](int g) {
        const bool last = g == G - 1;
        const group_t& gr = groups[g];
        const host_clock::time_point t_sync = host_clock::now();
        const size_t y_elems = (size_t)gr.rows * DY;
        sync_parallel(*xs[g], false, 0, y_elems * sizeof(bf16), [&] { xs[g]->sync_from_device(y_elems); });
        moe_sync_us += std::chrono::duration<double, std::micro>(host_clock::now() - t_sync).count();
        const bf16* yd = xs[g]->data();
        for_rows(0, L, [&](int l) {
            static thread_local std::vector<float> own;
            float* const row = moe_sum.data() + (size_t)l * D;
            if (last) own.resize(D);
            float* const acc = last ? own.data() : row;
            const float* sum = row;   // the sum so far
            for (; at[l] < first[l + 1] && entry[at[l]].first < gr.j1; at[l]++) {
                const job_t& job = jobs[entry[at[l]].first];
                const int i = entry[at[l]].second;
                const __m512 w = _mm512_set1_ps(tasks[job.task].weights[i]);
                const bf16* y = yd + (size_t)(job.row + i) * DY;
                if (at[l] == first[l]) {   // the token's first expert: moe_sum was not zeroed
                    for (int d = 0; d < D; d += 16) _mm512_storeu_ps(acc + d, _mm512_mul_ps(w, load_bfloat16_to_m512(y + d)));
                } else {
                    for (int d = 0; d < D; d += 16)
                        _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(w, load_bfloat16_to_m512(y + d), _mm512_loadu_ps(sum + d)));
                }
                sum = acc;
            }
            if (last) {
                if (first[l] == first[l + 1]) {   // no expert at all
                    std::fill(acc, acc + D, 0.0f);
                    sum = acc;
                }
                row_done(l, sum);
            }
        });
        lap(stage_us[S_SCATTER], t);
    };
    // GEMMA4_MOE_BATCH_CHECK=1: a finished run against the host (dequant_mm, gelu_glu)
    // on the same inputs, cosine per group; U(g) while xs[g] is still its input, D(g)
    // while hs[g] still is
    auto check = [&](int g, bool up) {
        if (!batch_check) return;
        const group_t& gr = groups[g];
        for (buffer<bf16>* b : {xs[g], hs[g]})   // the runs leave them unsynced
            b->sync_from_device();
        double dot = 0, na = 0, nb = 0;
        std::vector<bf16> ref, f, xg, hg;
        for (int j = gr.j0; j < gr.j1; j++) {
            const job_t& job = jobs[j];
            const size_t n = job.n;
            const bf16* got;
            size_t cols, ld;
            // XBY: hs[g] holds the job's hidden rows as the down's bfp16 x
            const bf16* hrows = hs[g]->data() + (size_t)job.row * W;
            if (expert_xby) {
                hg.resize(n * W);
                overlay_t::from_xb(hg.data(), reinterpret_cast<const uint8_t*>(hs[g]->data()) + (size_t)job.row * W * 9 / 8,
                                   overlay_t::dq_rows(job.n, true), W, job.n);
                hrows = hg.data();
            }
            if (up) {
                f.resize(n * 2 * W);
                if (expert_xb) {   // xs[g] holds bfp16 rows: the bf16 ones from xn
                    xg.resize(n * D);
                    for (size_t r = 0; r < n; r++)
                        memcpy(xg.data() + r * D, xn.data() + (size_t)tasks[job.task].tokens[r] * D, D * sizeof(bf16));
                }
                dequant_mm(f.data(), job.ug, expert_xb ? xg.data() : xs[g]->data() + (size_t)job.row * D, job.n);
                ref.resize(n * W);
                gelu_glu(ref.data(), f.data(), job.n, W, piece);
                cols = ld = W;
                got = hrows;
            } else {
                ref.resize(n * D);
                dequant_mm(ref.data(), job.dn, hrows, job.n);
                cols = D;
                ld = DY;
                got = xs[g]->data() + (size_t)job.row * DY;
            }
            for (size_t r = 0; r < n; r++) {
                for (size_t c = 0; c < cols; c++) {
                    const double a = (double)got[r * ld + c], b = (double)ref[r * cols + c];
                    dot += a * b; na += a * a; nb += b * b;
                }
            }
        }
        const double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
        std::cout << "[gemma4_moe batch] layer " << layer << " group " << g << (up ? " up_gate+glu" : " down") << ", "
                  << gr.j1 - gr.j0 << " matrices, " << gr.rows << " rows: cos " << cos << (cos > 0.99 ? "  OK" : "  BAD")
                  << std::endl;
        t = host_clock::now();
    };

    // the first gather while the dense MLP is still on the NPU, the second (and
    // first_running) while the first run is
    gather(0);
    npu_free();
    t = host_clock::now();
    launch(0, hs[0], xs[0]);
    first_running();
    if (G > 1) gather(1);
    t = host_clock::now();
    wait_npu();
    check(0, true);
    for (int g = 0; g < G; g++) {
        if (g + 1 < G) launch(2 * (g + 1), hs[g + 1], xs[g + 1]);
        if (g + 1 < G) {
            wait_npu();
            check(g + 1, true);
        }
        launch(2 * g + 1, xs[g], hs[g]);   // down into the x buffer, which up_gate is done with
        if (g >= 1) scatter(g - 1);
        if (g + 2 < G) gather(g + 2);
        wait_npu();
        check(g, false);
    }
    scatter(G - 1);
    writer.get();
}

void gemma4_moe_prefill_context::_timeline_report(host_clock::time_point t0) {
    using span = gemma4_moe_prefill_overlay::npu_span;
    std::vector<span> tl = overlay->timeline;
    std::sort(tl.begin(), tl.end(), [](const span& a, const span& b) { return a.t0 < b.t0; });
    auto us = [](host_clock::time_point a, host_clock::time_point b) {
        return std::chrono::duration<double, std::micro>(b - a).count();
    };
    auto label = [](const span& s) {
        if (s.kind == 2) return std::string(s.Din == 512 ? "attn global" : "attn sliding");
        return std::string(s.kind == 1 ? "batch " : "dq ") + std::to_string(s.Din) + "->" + std::to_string(s.Dout);
    };
    std::map<std::string, std::pair<double, int>> busy, idle;
    double busy_all = 0, idle_all = 0;
    for (size_t i = 0; i < tl.size(); i++) {
        const double b = us(tl[i].t0, tl[i].t1);
        busy[label(tl[i])].first += b;
        busy[label(tl[i])].second++;
        busy_all += b;
        const double g = us(i ? tl[i - 1].t1 : t0, tl[i].t0);
        if (g > 0) {
            auto& e = idle[(i ? label(tl[i - 1]) : std::string("start")) + " | " + label(tl[i])];
            e.first += g;
            e.second++;
            idle_all += g;
        }
    }
    const double tail = us(tl.back().t1, host_clock::now());
    std::cout << "  [npu timeline] runs " << tl.size() << ": busy " << busy_all / 1000.0 << " ms, idle between runs "
              << idle_all / 1000.0 << " ms, after the last " << tail / 1000.0 << " ms" << std::endl;
    for (auto& [k, v] : busy)
        std::cout << "    busy " << k << ": " << v.first / 1000.0 << " ms in " << v.second << std::endl;
    std::vector<std::pair<double, std::string>> gaps;
    for (auto& [k, v] : idle) gaps.push_back({v.first, k + " (" + std::to_string(v.second) + ")"});
    std::sort(gaps.rbegin(), gaps.rend());
    for (auto& [ms, k] : gaps)
        if (ms > 1000.0) std::cout << "    idle " << k << ": " << ms / 1000.0 << " ms" << std::endl;
    if (std::getenv("GEMMA4_MOE_NPU_TIMELINE")[0] == '2')
        for (const span& s : tl)
            if (s.kind == 1)
                std::cout << "    run " << s.Din << " " << s.Dout << " jobs " << s.jobs << " blocks " << s.blocks << " rows "
                          << s.rows << " us " << us(s.t0, s.t1) << std::endl;
    std::cout << "    batched expert rows: " << moe_rows_real << " real, " << moe_rows_run << " computed" << std::endl;
}
