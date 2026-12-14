// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "d1o_attn.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "npu_utils/npu_instr_utils.hpp"
#include "npu_sequences/image_attention_sequence.hpp"

namespace {
// the kernel's tiling (attn.xclbin): 2 compute units of 4 columns x 4 rows, 32 query rows and 512 keys per core
constexpr uint32_t DH = 64, HEADS = 16, LQ_PER_CT = 32, LK_PER_CT = 512, LQ_INTERNAL = 32, LK_INTERNAL = 32;
constexpr uint32_t COLUMNS = 8, ROWS = 4, CU_MODE = 2;
constexpr int ARG_O = 0, ARG_Q = 1, ARG_K = 2, ARG_V = 3;
constexpr size_t MAX_APPS = 256;   // call layouts kept (one per request shape)
}  // namespace

d1o_attn::d1o_attn(npu_app_manager* mgr, std::mutex* npu_lock, d1o_launch* ll)
    : mgr_(mgr), ll_(ll && ll->ready ? ll : nullptr), io_app_(mgr->create_app()), mu_(npu_lock ? *npu_lock : own_mu_) {}

void d1o_attn::reserve(int q_rows, int kv_rows) {
    if (q_.size() < (size_t)q_rows * D) {
        q_ = io_app_.create_bo_buffer<bf16>((size_t)q_rows * D);
        o_ = io_app_.create_bo_buffer<bf16>((size_t)q_rows * D);
        o_.sync_to_device();   // only the NPU writes o: no zero-fill left in the host cache to land over its output later
    }
    if (k_.size() < (size_t)kv_rows * D) {
        k_ = io_app_.create_bo_buffer<bf16>((size_t)kv_rows * D);
        v_ = io_app_.create_bo_buffer<bf16>((size_t)kv_rows * D);
    }
}

npu_app& d1o_attn::app_for(const std::vector<seq_t>& seqs, int heads) {
    if (heads < 1 || heads > (int)HEADS) throw std::runtime_error("d1o_attn: heads out of range");
    auto it = apps_.find({heads, seqs});
    if (it != apps_.end()) return *it->second;
    if (apps_.size() >= MAX_APPS) apps_.clear();
    std::vector<int> L, S, S_pad, q_off, k_off, v_off, o_off;
    for (const seq_t& s : seqs) {
        L.push_back(pad(s.L));
        S.push_back(s.S);
        S_pad.push_back(pad(s.S));
        q_off.push_back(s.q_row * D);   // elements
        k_off.push_back(s.kv_row * D);
        v_off.push_back(s.kv_row * D);
        o_off.push_back(s.q_row * D);
    }
    AttentionConfig config = {DH, (uint32_t)heads, LQ_PER_CT, LK_PER_CT, LQ_INTERNAL, LK_INTERNAL, COLUMNS, ROWS, CU_MODE, (uint32_t)seqs.size(),
                              ARG_Q, ARG_K, ARG_V, ARG_O,
                              D, D, D, D,   // row pitch of Q, K, V, O
                              false, 0, 0, 0};
    BatchMetadata batches = {L, S, S_pad, q_off, k_off, v_off, o_off};
    auto app = std::make_unique<npu_app>(mgr_->create_app());
    setup_SHM_configuration<bf16, bf16>(*app->seq(), config, batches, 1.0f / std::sqrt((float)DH));
    return *apps_.emplace(std::make_pair(heads, seqs), std::move(app)).first->second;
}

void d1o_attn::run(const std::vector<seq_t>& seqs, int heads) {
    if (seqs.empty()) return;
    std::lock_guard<std::mutex> lock(mu_);
    int q_end = 0, kv_end = 0;
    for (const seq_t& s : seqs) {
        q_end = std::max(q_end, s.q_row + pad(s.L));
        kv_end = std::max(kv_end, s.kv_row + pad(s.S));
    }
    if ((size_t)q_end * D > q_.size() || (size_t)kv_end * D > k_.size()) throw std::runtime_error("d1o_attn: buffers too small");
    static const bool prof = std::getenv("D1O_ATTN_PROF") != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    q_.sync_to_device((size_t)q_end * D);
    k_.sync_to_device((size_t)kv_end * D);
    v_.sync_to_device((size_t)kv_end * D);
    const auto t1 = std::chrono::steady_clock::now();
    npu_app& app = app_for(seqs, heads);
#if !defined(FLM_USE_HRX)
    if (ll_) {
        // window() waits, so no app of the window can be evicted from apps_ while it runs
        std::vector<d1o_launch::hop> hops(1);
        hops[0].to = "mm_then_attn";
        hops[0].runs.push_back(app.create_run(o_, q_, k_, v_));
        ll_->window(mgr_, hops, "attn_then_mm");
    } else
#endif
        app(o_, q_, k_, v_);
    const auto t2 = std::chrono::steady_clock::now();
    o_on_host_ = false;
    o_.sync_from_device((size_t)q_end * D);
    if (prof) {
        auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
        std::fprintf(stderr, "[d1o_attn] %zu seqs, heads %d, q %d kv %d rows: sync in %.2f run %.2f out %.2f ms\n", seqs.size(), heads, q_end, kv_end,
                     ms(t1 - t0), ms(t2 - t1), ms(std::chrono::steady_clock::now() - t2));
    }
}

void d1o_attn::run_host(const std::vector<seq_t>& seqs, int heads) {
    auto f32 = [](uint16_t b) {
        uint32_t u = (uint32_t)b << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    auto b16 = [](float f) {   // round to nearest even
        uint32_t u;
        std::memcpy(&u, &f, 4);
        return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
    };
    const uint16_t *q = this->q(), *k = this->k(), *v = this->v();
    if (o_host_.size() < o_.size()) o_host_.resize(o_.size());
    uint16_t* o = o_host_.data();
    o_on_host_ = true;
    for (const seq_t& s : seqs) {
#pragma omp parallel for collapse(2) schedule(dynamic)
        for (int h = 0; h < heads; ++h)
            for (int r = 0; r < s.L; ++r) {
                std::vector<float> p(s.S);
                float qv[DH], acc[DH] = {};
                for (uint32_t i = 0; i < DH; ++i) qv[i] = f32(q[(size_t)(s.q_row + r) * D + h * DH + i]) * 0.125f;
                float m = -3.4e38f, l = 0.0f;   // not -INFINITY: built with -ffast-math
                for (int c = 0; c < s.S; ++c) {
                    const uint16_t* kr = &k[(size_t)(s.kv_row + c) * D + h * DH];
                    float d = 0.0f;
                    for (uint32_t i = 0; i < DH; ++i) d += qv[i] * f32(kr[i]);
                    p[c] = d;
                    m = std::max(m, d);
                }
                for (int c = 0; c < s.S; ++c) {
                    p[c] = std::exp(p[c] - m);
                    l += p[c];
                    const uint16_t* vr = &v[(size_t)(s.kv_row + c) * D + h * DH];
                    for (uint32_t i = 0; i < DH; ++i) acc[i] += p[c] * f32(vr[i]);
                }
                for (uint32_t i = 0; i < DH; ++i) o[(size_t)(s.q_row + r) * D + h * DH + i] = b16(acc[i] / l);
            }
    }
}
