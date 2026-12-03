// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm5_moe_prefill.cpp
/// \brief Batched prefill of MiniCPM5-15B-A2.5B, see minicpm5_moe_prefill.hpp
#include <chrono>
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

void minicpm5_moe_prefill_context::forward(bf16* x, int L, int pos0, std::vector<minicpm5_moe_layer_buffers>& layers, uint32_t MAX_L) {
    _reserve(L);
    std::fill(std::begin(stage_us), std::end(stage_us), 0.0);
    const host_clock::time_point t0 = host_clock::now();

    // the attention run is the same for every layer of this chunk (each on its own cache)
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
    if (attn_on_npu) overlay->prepare_attention(L, pos0, MAX_L);

    for (uint32_t layer = 0; layer < desc.num_hidden_layers; layer++) {
        _attention_block(layer, x, L, pos0, layers[layer], MAX_L);
        _moe(layer, x, L, layers[layer]);
    }

    if (time_host) {
        static const char* names[S_COUNT] = {"rms norm", "dequant_mm k|v|q|gate, o", "rope + kv store + gate",
                                             "attention", "dequant_mm shared expert", "router",
                                             "dequant_mm routed experts", "glu + residual + gather", "kv cache sync"};
        const double total = std::chrono::duration<double, std::micro>(host_clock::now() - t0).count();
        std::cout << "[minicpm5_moe prefill] " << L << " tokens at " << pos0 << ": " << total / 1000.0 << " ms ("
                  << total / L / 1000.0 << " ms/token), attention on " << (attn_on_npu ? "NPU" : "host")
                  << ", dequant_mm on " << (mm_on_npu ? "NPU" : "host")
                  << ", routed experts on " << (experts_on_npu ? "NPU" : "host")
                  << " (chunk " << L << (L >= mm_npu_min ? " >= " : " < ") << mm_npu_min << ")" << std::endl;
        for (int s = 0; s < S_COUNT; s++) {
            std::cout << "    " << names[s] << ": " << stage_us[s] / 1000.0 << " ms" << std::endl;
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

void minicpm5_moe_prefill_context::_attention_block(int layer, bf16* x, int L, int pos0, minicpm5_moe_layer_buffers& buf, uint32_t MAX_L) {
    const minicpm5_moe_layer_def& W = desc.layer_def(layer);
    const int D = desc.D;
    host_clock::time_point t = host_clock::now();

    const bf16* in_norm = reinterpret_cast<const bf16*>((const u8*)buf.rms->data() + W.input_layer_norm.offset);
    rms_norm(xn.data(), x, in_norm, L, D, desc.rms_norm_eps);
    lap(stage_us[S_NORM], t);

    _mm(kvq_out.data(), kvqg(layer, *buf.proj), xn.data(), L, buf);
    lap(stage_us[S_MM_ATTN], t);

    rope_kq(kvq_out.data(), L, desc, pos0);
    lap(stage_us[S_ROPE_KV], t);

    kv_cache_view kv;
    kv.base = buf.kv_cache->data();
    kv.MAX_L = MAX_L;
    kv.DH = desc.DH;
    kv.heads_per_col = desc.num_kv_heads / minicpm5_moe_desc::ATTN_COLS;
    // rows before pos0 may have come from the NPU: see them before writing ours
    if (pos0 > 0) buf.kv_cache->sync_from_device();
    lap(stage_us[S_SYNC], t);
    store_kv(kv, kvq_out.data(), L, desc, pos0);
    // Nothing to clean up past our rows: the engine keeps everything at or past the
    // context length zero (minicpm5_moe_npu::Impl::set_context_length), so the round the
    // attention reads beyond this chunk is already zeros.
    lap(stage_us[S_ROPE_KV], t);
    buf.kv_cache->sync_to_device();    // the decode overlay reads them next
    lap(stage_us[S_SYNC], t);

    // q is the third part of each k|v|q|gate row
    const int stride = kvqg_stride(desc);
    if (attn_on_npu) {
        overlay->attention(attn_out.data(), kvq_out.data() + desc.DK + desc.DV, stride, *buf.kv_cache);
    } else {
        attention(attn_out.data(), kvq_out.data() + desc.DK + desc.DV, stride, kv, L, pos0, desc.num_heads, desc.num_kv_heads);
    }
    lap(stage_us[S_ATTN], t);
    attn_gate(attn_out.data(), kvq_out.data(), L, desc);
    lap(stage_us[S_ROPE_KV], t);

    _mm(proj_out.data(), o(layer, *buf.proj), attn_out.data(), L, buf);
    lap(stage_us[S_MM_ATTN], t);
    add_rows(x, proj_out.data(), (size_t)L * D);
    lap(stage_us[S_GLU_ADD], t);
}

void minicpm5_moe_prefill_context::_moe(int layer, bf16* x, int L, minicpm5_moe_layer_buffers& buf) {
    const minicpm5_moe_layer_def& Wd = desc.layer_def(layer);
    const bool dense = desc.layer_kind(layer) == minicpm5_moe_layer_kind::dense;
    const int D = desc.D, W = desc.expert_width;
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

    // routed experts: each runs on its own tokens only, gathered into a dense block
    // (the shape a dequant_mm overlay run takes), then scattered back with its weight.
    // One run per expert: a round is 256 tokens of ONE expert, so batching experts
    // into one run would keep the padding, which is what short chunks spend on.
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
        #pragma omp parallel for num_threads(prefill_threads()) schedule(static)
        for (int i = 0; i < n; i++) {
            float* acc = moe_sum.data() + (size_t)task.tokens[i] * D;
            const bf16* y = ye.data() + (size_t)i * D;
            for (int d = 0; d < D; d++) acc[d] += task.weights[i] * (float)y[d];
        }
        lap(stage_us[S_GLU_ADD], t);
    }
    add_rows_f32(x, moe_sum.data(), (size_t)L * D);
    lap(stage_us[S_GLU_ADD], t);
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
