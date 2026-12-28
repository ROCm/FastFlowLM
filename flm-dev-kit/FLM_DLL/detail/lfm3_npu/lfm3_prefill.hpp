// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __LFM3_PREFILL_HPP__
#define __LFM3_PREFILL_HPP__
/// \file lfm3_prefill.hpp
/// \brief NPU prefill resources of the LFM3 engine: xclbin apps, instruction generators and scratch buffers.
///
/// Pipeline per layer (the same shape as the LFM2 engine):
///   dequant the layer's weights to bf16 (dequant.xclbin)  ||  host: operator RMSNorm
///   mixer:  attention: q/k/v gemms (mm.xclbin) -> host norm + RoPE + KV rows -> attention (attn.xclbin, or host) -> gate -> o gemm
///           conv:      in_proj gemm -> host conv (width 7) -> out_proj gemm
///   host: post-operator norm + residual; FFN norm; up / gate(SiLU) gemms -> host gate*up -> down gemm; post-FFN norm + residual
/// The rows of a batch are padded to a multiple of 256 (and the front to the attention chunk of 128) because the kernels
/// work on whole tiles; padding rows are zero and never written back.
#include <map>
#include <memory>
#include <tuple>
#include <vector>
#include "modules/gemm.hpp"
#include "modules/dequant.hpp"
#include "modules/mha.hpp"
#include "npu_utils/npu_utils.hpp"
#include "lfm3_model_def.hpp"
#include "lfm3_acc16.hpp"
#include "d1_launch.hpp"

/// Row geometry of one prefill pass.
struct lfm3_prefill_shape {
    int L_in = 0;             ///< tokens in this pass
    int L_begin = 0;          ///< context length before this pass
    int L_offset = 0;         ///< rows of chunk padding in front of the first new token
    int L_padded = 0;         ///< rows every gemm runs over
    int L_begin_chunked = 0;  ///< chunk-aligned start fed to the attention kernel
    int L_end_chunked = 0;    ///< chunk-aligned end fed to the attention kernel
};

struct lfm3_prefill_ctx {
    /// the attention kernel refuses batches shorter than this and the gemms want whole tiles
    static constexpr int L_MIN = 256;
    /// tokens per pass; scratch buffers are sized for one pass
    static constexpr int PASS_TOKENS = 2048;

    lfm3_desc* desc = nullptr;
    uint32_t MAX_L = 0;
    bool use_runlist = true;
    bool use_acc16 = false;

    npu_app_manager* gemm_mgr = nullptr;
    npu_app_manager* dq_mgr = nullptr;
    npu_app_manager* mha_mgr = nullptr;
    npu_app_manager* acc16_mgr = nullptr;
    d1_launch sw{{"cold_mm", "mm_then_attn", "attn_then_mm", "mm_then_mm_glu", "mm_glu_then_mm"}, "LFM3"};
    bool use_glu_sw = false;
    std::unique_ptr<Gemm> gemm;
    std::unique_ptr<Dequant> dq;
    std::unique_ptr<MHA> mha;

    // dequant: one app per matrix kind, bf16 weight buffers they fill
    npu_app dq_qkv, dq_conv_in, dq_o, dq_up, dq_gate, dq_down;
    flm_rt::runlist dq_all;
    flm_rt::run pending_run, up_run, gate_run, down_run;
    buffer<bf16> w_slot0, w_o, w_up, w_gate, w_down;

    // gemm apps (legacy mm.xclbin)
    npu_app q_proj, k_proj, v_proj, o_proj, conv_in_proj, up_proj, gate_proj, down_proj;
    // acc16 apps (SHARE_Q4_0 mm_acc16_q40.xclbin): cached per L_padded (zero sequence regen or create_run on warm passes)
    struct Acc16ShapeCache {
        npu_app qkv, conv_in, o, up_gate, down;
        npu_app qkv_h[2], conv_in_h[2], o_h[2], up_gate_h[2], down_h[2];
        // Hybrid pipeline for L_padded >= 2048 (e.g. 2048): fewer runs than 4x512 (cuts ~80 xrt::run BOs & launch floor)
        // conv_in: 2x1024; qkv: 1024+512+512; o_proj: 512+1536; up|gate: 512+1536; down: 1024+1024.
        static constexpr int MAX_Q = 5;
        int nq = 0;
        npu_app qkv_q[3], conv_in_q[3], o_q[3], o_conv_q[3];
        npu_app ug_head, ug_tail, d_head, d_tail;
        bool has_half = false;
        bool has_q4 = false;
        bool runs_built = false;
        std::vector<flm_rt::runlist> ffn_rls_full, ffn_rls_h1d0, ffn_rls_qtail;
        std::vector<flm_rt::runlist> ug_h0_rls, ug_head_rls;
        std::vector<flm_rt::run> qkv_h0, qkv_h1, ci_h0, ci_h1, o_h0, o_h1, ug_h0, d_h1;
        std::vector<flm_rt::run> qkv_qr[3], ci_qr[3], o_qr[3];
        std::vector<flm_rt::run> ug_head_r, d_tail_r;
    };
    std::map<int, std::unique_ptr<Acc16ShapeCache>> a16_cache;
    Acc16ShapeCache* a16_cur = nullptr;
#if !defined(FLM_USE_HRX)
    using AttnKey = std::tuple<int, int, int>;
    struct AttnShapeCache {
        npu_app mha_full, mha_swa;
        std::vector<std::unique_ptr<xrt::runlist>> rls;
    };
    std::map<AttnKey, std::unique_ptr<AttnShapeCache>> attn_cache;
    std::unique_ptr<xrt::run> cold_mm_run;
#endif
    // Cached RoPE cos/sin tables for the current pass
    int rope_key[2] = {-1, -1};
    std::vector<float> cos_full_tab, sin_full_tab, cos_swa_tab, sin_swa_tab;
    // attention apps: one sequence for full attention, one for the sliding window
    npu_app mha_full, mha_swa;
    int full_key[3] = {-1, -1, -1}, swa_key[3] = {-1, -1, -1};   ///< (L_begin_chunked, L_end_chunked, MAX_L) of the generated sequences

    // scratch (device buffers unless noted)
    buffer<bf16> x, o, mixer_out, q, k, v, bcx, up, gate, hid, qkv;
    buffer<uint8_t> x_bfp, hid_bfp;
    std::vector<uint16_t> residual;     ///< host: running residual stream [rows][D]
    std::vector<uint16_t> xr_host;      ///< host: normed rows for attn gate_proj in acc16 mode
    std::vector<uint16_t> conv_all;     ///< host: reusable conv scratch [(K-1)+PASS_TOKENS][D]
    int L_padded_old = -1;
    int cap_rows = 0;

    static bool acc16_shapes_supported(const lfm3_desc& d) {
        return (d.D % 1024 == 0) && (d.DQ % 1024 == 0) && ((d.DQ + d.DK + d.DV) % 1024 == 0) &&
               (d.intermediate_size % 512 == 0) && (d.intermediate_size / 256 <= 64);
    }

    lfm3_prefill_ctx(npu_xclbin_manager* npu, lfm3_desc* d, LM_Config& config, uint32_t max_len, bool want_acc16 = false)
        : desc(d), MAX_L(max_len), use_acc16(want_acc16) {
        const char* xdir = std::getenv("LFM3_XCLBIN_DIR");
        const std::string dir = (xdir && xdir[0]) ? std::string(xdir) : utils::path_join(config.exec_path, "xclbins", config.model_name);
        use_runlist = !npu->is_preemption_enabled();

        mha_type_t mt = mha_d128_q4;
        if (d->DH != 128 || d->num_heads != 4 * d->num_kv_heads)
            throw std::runtime_error("lfm3 prefill: the attention kernel needs head_dim 128 and 4 query heads per kv head");
        mha = std::make_unique<MHA>(mt, (int)d->num_kv_heads);

        const uint32_t D = d->D, DQ = d->DQ, I = d->intermediate_size, SLOT0 = 3 * d->D;
        if (use_acc16) {
            acc16_mgr = npu->register_xclbin(utils::path_join(dir, "mm_acc16_q40.xclbin"));
            sw.ensure(acc16_mgr, utils::path_join(dir, "lfm3_prefill.switches"));
#if !defined(FLM_USE_HRX)
            use_glu_sw = sw.ready && use_runlist && (std::getenv("LFM3_NO_GLU_SW") == nullptr);
#endif
            npu_app_manager* attn_mgr = sw.ready ? acc16_mgr : (mha_mgr = npu->register_xclbin(utils::path_join(dir, "attn.xclbin")));
            mha_full = attn_mgr->create_app();
            mha_swa = attn_mgr->create_app();
#if !defined(FLM_USE_HRX)
            if (sw.ready) cold_mm_run = std::make_unique<xrt::run>(sw.make_run("cold_mm"));
#endif

            cap_rows = PASS_TOKENS + (int)lfm3_acc16::ROUND_M;
            x_bfp = acc16_mgr->create_bo_buffer<uint8_t>(lfm3_acc16::x_bytes(cap_rows, D));
            hid_bfp = acc16_mgr->create_bo_buffer<uint8_t>(lfm3_acc16::hid_bytes_s(cap_rows, I));
            o = acc16_mgr->create_bo_buffer<bf16>((size_t)cap_rows * D);
            qkv = acc16_mgr->create_bo_buffer<bf16>((size_t)cap_rows * (DQ + d->DK + d->DV));
            bcx = acc16_mgr->create_bo_buffer<bf16>((size_t)cap_rows * SLOT0);
            mixer_out = attn_mgr->create_bo_buffer<bf16>((size_t)cap_rows * DQ);
            q = attn_mgr->create_bo_buffer<bf16>((size_t)cap_rows * DQ);
            x_bfp.memset(0); x_bfp.sync_to_device();
            hid_bfp.memset(0); hid_bfp.sync_to_device();
            for (buffer<bf16>* b : {&o, &qkv, &bcx, &mixer_out, &q}) {
                b->memset((bf16)0.0f);
                b->sync_to_device();
            }
            // Pad residual row stride by +32 uint16 (+64 B -> 4160 B) to eliminate 4 KB L1D set-conflict aliasing!
            residual.assign((size_t)cap_rows * (D + 32), 0);
            xr_host.assign((size_t)PASS_TOKENS * D, 0);
            conv_all.assign((size_t)(d->conv_kernel - 1 + PASS_TOKENS) * D, 0);
            return;
        }

        mha_mgr = npu->register_xclbin(utils::path_join(dir, "attn.xclbin"));
        mha_full = mha_mgr->create_app();
        mha_swa = mha_mgr->create_app();

        gemm_mgr = npu->register_xclbin(utils::path_join(dir, "mm.xclbin"));
        dq_mgr = npu->register_xclbin(utils::path_join(dir, "dequant.xclbin"));

        gemm = std::make_unique<Gemm>(config);
        dq = std::make_unique<Dequant>(config);

        dq_qkv = dq_mgr->create_app();
        dq_conv_in = dq_mgr->create_app();
        dq_o = dq_mgr->create_app();
        dq_up = dq_mgr->create_app();
        dq_gate = dq_mgr->create_app();
        dq_down = dq_mgr->create_app();
        if (use_runlist) dq_all = dq_mgr->create_runlist();

        w_slot0 = dq_qkv.create_bo_buffer<bf16>((size_t)D * SLOT0);
        w_o = dq_o.create_bo_buffer<bf16>((size_t)D * DQ);
        w_up = dq_up.create_bo_buffer<bf16>((size_t)D * I);
        w_gate = dq_gate.create_bo_buffer<bf16>((size_t)D * I);
        w_down = dq_down.create_bo_buffer<bf16>((size_t)I * D);
        // up and gate share one band and are told apart by the mode argument
        dq->generate_dequant_q4_1_seq(dq_qkv.seq(), D, DQ + d->DK + d->DV, (uint32_t)d->q_off(), 0);
        dq->generate_dequant_q4_1_seq(dq_conv_in.seq(), D, SLOT0, (uint32_t)d->slot0_off(), 0);
        dq->generate_dequant_q4_1_seq(dq_o.seq(), DQ, D, (uint32_t)d->slot1_off(), 0);
        dq->generate_dequant_q4_1_seq(dq_up.seq(), D, I, (uint32_t)d->upgate_off(), 1);
        dq->generate_dequant_q4_1_seq(dq_gate.seq(), D, I, (uint32_t)d->upgate_off(), 2);
        dq->generate_dequant_q4_1_seq(dq_down.seq(), I, D, (uint32_t)d->down_off(), 0);

        q_proj = gemm_mgr->create_app();
        k_proj = gemm_mgr->create_app();
        v_proj = gemm_mgr->create_app();
        o_proj = gemm_mgr->create_app();
        conv_in_proj = gemm_mgr->create_app();
        up_proj = gemm_mgr->create_app();
        gate_proj = gemm_mgr->create_app();
        down_proj = gemm_mgr->create_app();

        cap_rows = PASS_TOKENS + L_MIN;
        x = gemm_mgr->create_bo_buffer<bf16>((size_t)cap_rows * D);
        o = gemm_mgr->create_bo_buffer<bf16>((size_t)cap_rows * D);
        mixer_out = mha_mgr->create_bo_buffer<bf16>((size_t)cap_rows * DQ);
        q = q_proj.create_bo_buffer<bf16>((size_t)cap_rows * DQ);
        k = k_proj.create_bo_buffer<bf16>((size_t)cap_rows * d->DK);
        v = v_proj.create_bo_buffer<bf16>((size_t)cap_rows * d->DV);
        bcx = conv_in_proj.create_bo_buffer<bf16>((size_t)cap_rows * SLOT0);
        up = up_proj.create_bo_buffer<bf16>((size_t)cap_rows * I);
        gate = gate_proj.create_bo_buffer<bf16>((size_t)cap_rows * I);
        hid = down_proj.create_bo_buffer<bf16>((size_t)cap_rows * I);
        // padding rows must be zero and stay zero: nothing ever writes them
        // the dequant buffers are written by the device: flush them once so no dirty host cache line is ever written back over
        // what the kernels produce (a stale line corrupted the o-projection weights from the second layer on)
        for (buffer<bf16>* b : {&x, &o, &mixer_out, &q, &k, &v, &bcx, &up, &gate, &hid, &w_slot0, &w_o, &w_up, &w_gate, &w_down}) {
            b->memset((bf16)0.0f);
            b->sync_to_device();
        }
        residual.assign((size_t)cap_rows * D, 0);
    }

    int chunk() { return mha->get_chunk_size(); }

    void set_max_length(uint32_t max_len) {
        MAX_L = max_len;
        full_key[0] = swa_key[0] = -1;       // the attention sequences bake in the cache layout
#if !defined(FLM_USE_HRX)
        attn_cache.clear();
#endif
    }

    /// row geometry of a pass of L_in tokens after L_begin tokens of context
    lfm3_prefill_shape shape(int L_in, int L_begin) {
        lfm3_prefill_shape s;
        s.L_in = L_in;
        s.L_begin = L_begin;
        const int L_chunk = chunk();
        const int row_align = use_acc16 ? (int)lfm3_acc16::ROUND_M : L_MIN;
        s.L_begin_chunked = (L_begin / L_chunk) * L_chunk;
        s.L_offset = L_begin - s.L_begin_chunked;
        s.L_end_chunked = s.L_begin_chunked + (L_in + s.L_offset + row_align - 1) / row_align * row_align;
        s.L_padded = s.L_end_chunked - s.L_begin_chunked;
        if (s.L_padded > cap_rows) throw std::runtime_error("lfm3 prefill: pass too long for the scratch buffers");
        return s;
    }

    /// regenerate (or fetch cached) instruction sequences that depend on the row count
    void setup(const lfm3_prefill_shape& s) {
        const uint32_t D = desc->D, DQ = desc->DQ, DK = desc->DK, DV = desc->DV, I = desc->intermediate_size;
        if (use_acc16) {
            auto it = a16_cache.find(s.L_padded);
            if (it == a16_cache.end()) {
                // Keep at most 2 L_padded entries (e.g. 2048 + tail chunk) to stay well within amdxdna BO limits
                if (a16_cache.size() >= 2) a16_cache.clear();
                auto c = std::make_unique<Acc16ShapeCache>();
                const int ug_act = use_glu_sw ? 7 : 5;
                const size_t hid_scratch_off = (size_t)(cap_rows / 256) * (I / 256) * lfm3_acc16::HID_REGION_BYTES_S;
                const bool want_q4 = use_runlist && (std::getenv("LFM3_NO_OVERLAP") == nullptr) &&
                                     (std::getenv("LFM3_NO_Q4_PIPE") == nullptr);
                c->has_q4 = want_q4 && (s.L_padded == 2048);
                c->has_half = !c->has_q4 && (std::getenv("LFM3_NO_OVERLAP") == nullptr) &&
                              (s.L_padded >= 1024 && s.L_padded % 1024 == 0);
                if (!c->has_q4 && !c->has_half) {
                    c->qkv = acc16_mgr->create_app();
                    c->conv_in = acc16_mgr->create_app();
                    c->o = acc16_mgr->create_app();
                    c->up_gate = acc16_mgr->create_app();
                    c->down = acc16_mgr->create_app();
                    lfm3_acc16::gen_seq(c->qkv.seq(), s.L_padded, D, DQ + DK + DV, desc->q_off(), 0, 0);
                    lfm3_acc16::gen_seq(c->conv_in.seq(), s.L_padded, D, 3 * D, desc->slot0_off(), 0, 0);
                    lfm3_acc16::gen_seq(c->o.seq(), s.L_padded, DQ, D, desc->slot1_off(), 0, 0, 0, 0, false, 0, true);
                    lfm3_acc16::gen_seq(c->up_gate.seq(), s.L_padded, D, 2 * I, desc->upgate_off(), 0, ug_act);
                    lfm3_acc16::gen_seq(c->down.seq(), s.L_padded, I, D, desc->down_off(), 0, 0, 0, 0, true, 0, true);
                }
                if (c->has_half) {
                    const uint32_t HM = (uint32_t)(s.L_padded / 2);
                    const size_t x_half = lfm3_acc16::x_bytes(HM, D);
                    const size_t hid_half = (size_t)(HM / 256) * (I / 256) * lfm3_acc16::HID_REGION_BYTES_S;
                    for (int h = 0; h < 2; h++) {
                        c->qkv_h[h] = acc16_mgr->create_app();
                        c->conv_in_h[h] = acc16_mgr->create_app();
                        c->o_h[h] = acc16_mgr->create_app();
                        c->up_gate_h[h] = acc16_mgr->create_app();
                        c->down_h[h] = acc16_mgr->create_app();
                        lfm3_acc16::gen_seq(c->qkv_h[h].seq(), HM, D, DQ + DK + DV, desc->q_off(),
                                            (size_t)h * HM * (DQ + DK + DV), 0, (size_t)h * x_half, 0, false, 0, true);
                        lfm3_acc16::gen_seq(c->conv_in_h[h].seq(), HM, D, 3 * D, desc->slot0_off(),
                                            (size_t)h * HM * 3 * D, 0, (size_t)h * x_half, 0, false, 0, true);
                        lfm3_acc16::gen_seq(c->o_h[h].seq(), HM, DQ, D, desc->slot1_off(),
                                            (size_t)h * HM * D, 0, (size_t)h * x_half, 0, false, 0, true);
                        lfm3_acc16::gen_seq(c->up_gate_h[h].seq(), HM, D, 2 * I, desc->upgate_off(),
                                            (size_t)h * hid_half / 2, ug_act, (size_t)h * x_half, 0, false, hid_scratch_off, use_glu_sw);
                        lfm3_acc16::gen_seq(c->down_h[h].seq(), HM, I, D, desc->down_off(),
                                            (size_t)h * HM * D, 0, (size_t)h * hid_half, 0, true, 0, true);
                    }
                }
                if (c->has_q4) {
                    // L_padded == 2048: conv_in = 2x1024, qkv = 1024+512+512, o_proj = 512+1536, up|gate = 512+1536, down = 1024+1024
                    const uint32_t QM = 512, HM = 1024, TM = 1536;
                    c->nq = 4;
                    const size_t x_q = lfm3_acc16::x_bytes(QM, D);
                    const size_t x_h = lfm3_acc16::x_bytes(HM, D);
                    const size_t hid_q = (size_t)(QM / 256) * (I / 256) * lfm3_acc16::HID_REGION_BYTES_S;
                    const size_t hid_h = (size_t)(HM / 256) * (I / 256) * lfm3_acc16::HID_REGION_BYTES_S;
                    // conv_in = 2x1024 (rn_outer=true for 2x weight reuse!), o_conv_q = 1024 + 512 + 512
                    for (int h = 0; h < 2; h++) {
                        c->conv_in_q[h] = acc16_mgr->create_app();
                        lfm3_acc16::gen_seq(c->conv_in_q[h].seq(), HM, D, 3 * D, desc->slot0_off(),
                                            (size_t)h * HM * 3 * D, 0, (size_t)h * x_h, 0, false, 0, true, h == 0);
                    }
                    c->qkv_q[0] = acc16_mgr->create_app();
                    c->qkv_q[1] = acc16_mgr->create_app();
                    c->qkv_q[2] = acc16_mgr->create_app();
                    lfm3_acc16::gen_seq(c->qkv_q[0].seq(), HM, D, DQ + DK + DV, desc->q_off(), 0, 0, 0, 0, false, 0, true, true);
                    lfm3_acc16::gen_seq(c->qkv_q[1].seq(), QM, D, DQ + DK + DV, desc->q_off(), (size_t)HM * (DQ + DK + DV), 0, x_h, 0, false, 0, false, false);
                    lfm3_acc16::gen_seq(c->qkv_q[2].seq(), QM, D, DQ + DK + DV, desc->q_off(), (size_t)TM * (DQ + DK + DV), 0, x_h + x_q, 0, false, 0, false, false);
                    // Attn o_q = 512 + 512 + 1024; Conv o_conv_q = 1024 + 512 + 512; up|gate = 512 + 1536; down = 1024 + 1024!
                    c->o_q[0] = acc16_mgr->create_app();
                    c->o_q[1] = acc16_mgr->create_app();
                    c->o_q[2] = acc16_mgr->create_app();
                    lfm3_acc16::gen_seq(c->o_q[0].seq(), QM, DQ, D, desc->slot1_off(), 0, 0, 0, 0, false, 0, true, true);
                    lfm3_acc16::gen_seq(c->o_q[1].seq(), QM, DQ, D, desc->slot1_off(), (size_t)QM * D, 0, x_q, 0, false, 0, true, false);
                    lfm3_acc16::gen_seq(c->o_q[2].seq(), HM, DQ, D, desc->slot1_off(), (size_t)HM * D, 0, x_h, 0, false, 0, true, false);
                    c->o_conv_q[0] = acc16_mgr->create_app();
                    c->o_conv_q[1] = acc16_mgr->create_app();
                    c->o_conv_q[2] = acc16_mgr->create_app();
                    lfm3_acc16::gen_seq(c->o_conv_q[0].seq(), HM, DQ, D, desc->slot1_off(), 0, 0, 0, 0, false, 0, true, false);
                    lfm3_acc16::gen_seq(c->o_conv_q[1].seq(), QM, DQ, D, desc->slot1_off(), (size_t)HM * D, 0, x_h, 0, false, 0, true, false);
                    lfm3_acc16::gen_seq(c->o_conv_q[2].seq(), QM, DQ, D, desc->slot1_off(), (size_t)TM * D, 0, x_h + x_q, 0, false, 0, true, false);
                    c->ug_head = acc16_mgr->create_app();
                    c->ug_tail = acc16_mgr->create_app();
                    c->d_head = acc16_mgr->create_app();
                    c->d_tail = acc16_mgr->create_app();
                    lfm3_acc16::gen_seq(c->ug_head.seq(), QM, D, 2 * I, desc->upgate_off(), 0, ug_act, 0, 0, false, hid_scratch_off, false, true);
                    lfm3_acc16::gen_seq(c->ug_tail.seq(), TM, D, 2 * I, desc->upgate_off(), hid_q / 2, ug_act, x_q, 0, false, hid_scratch_off, use_glu_sw, false);
                    lfm3_acc16::gen_seq(c->d_head.seq(), HM, I, D, desc->down_off(), 0, 0, 0, 0, true, 0, true, true);
                    lfm3_acc16::gen_seq(c->d_tail.seq(), HM, I, D, desc->down_off(), (size_t)HM * D, 0, hid_h, 0, true, 0, true, false);
#if !defined(FLM_USE_HRX)
                    if (use_glu_sw) {
                        if (const auto* p = sw.raw_txn("mm_then_mm_glu")) lfm3_acc16::prepend_txn(c->ug_head.seq(), *p);
                        if (const auto* p = sw.raw_txn("mm_glu_then_mm")) lfm3_acc16::prepend_txn(c->d_head.seq(), *p);
                    }
#endif
                }
                it = a16_cache.emplace(s.L_padded, std::move(c)).first;
            }
            a16_cur = it->second.get();
            L_padded_old = s.L_padded;
            return;
        }
        if (L_padded_old != s.L_padded) {
            const bool no_bias = false;
            gemm->generate_seq(q_proj.seq(), s.L_padded, D, DQ, 0, no_bias, Gemm::NO_Activation, 0);
            gemm->generate_seq(k_proj.seq(), s.L_padded, D, DK, D * DQ, no_bias, Gemm::NO_Activation, 0);
            gemm->generate_seq(v_proj.seq(), s.L_padded, D, DV, D * (DQ + DK), no_bias, Gemm::NO_Activation, 0);
            gemm->generate_seq(o_proj.seq(), s.L_padded, DQ, D, 0, no_bias, Gemm::NO_Activation, 0);
            gemm->generate_seq(conv_in_proj.seq(), s.L_padded, D, 3 * D, 0, no_bias, Gemm::NO_Activation, 0);
            gemm->generate_seq(up_proj.seq(), s.L_padded, D, I, 0, no_bias, Gemm::NO_Activation, 0);
            gemm->generate_seq(gate_proj.seq(), s.L_padded, D, I, 0, no_bias, Gemm::SiLU, 0);
            gemm->generate_seq(down_proj.seq(), s.L_padded, I, D, 0, no_bias, Gemm::NO_Activation, 0);
            L_padded_old = s.L_padded;
        }
    }

    /// attention sequence for a pass; `window` is the sliding window or 0 for full attention
    npu_app& attention_app(const lfm3_prefill_shape& s, int window) {
        npu_app& app = window ? mha_swa : mha_full;
        int* key = window ? swa_key : full_key;
        if (key[0] != s.L_begin_chunked || key[1] != s.L_end_chunked || key[2] != (int)MAX_L) {
            if (use_acc16 && sw.ready) {
                const int w = window ? window : (int)MAX_L;
                lfm3_acc16::gen_switched_attn_gqa4_seq(app.seq(), (uint32_t)s.L_begin_chunked,
                                                       (uint32_t)(s.L_end_chunked - s.L_begin_chunked),
                                                       (int)MAX_L, w, (int)desc->DH,
                                                       (int)desc->num_heads, (int)desc->num_kv_heads);
            } else {
                mha->generate_mha_sequence(app.seq(), s.L_begin_chunked, s.L_end_chunked, MAX_L, window != 0, window ? window : -1);
            }
            key[0] = s.L_begin_chunked; key[1] = s.L_end_chunked; key[2] = (int)MAX_L;
        }
        return app;
    }

    // ---- dequantization of one layer's weights, overlapped with the caller's host work ----
    void dequant_start(buffer<u8>& proj, bool is_attn) {
        npu_app& slot0_app = is_attn ? dq_qkv : dq_conv_in;
        auto slot0_run = slot0_app.create_run(w_slot0, proj);
        auto o_run = dq_o.create_run(w_o, proj);
        up_run = dq_up.create_run(w_up, proj);
        gate_run = dq_gate.create_run(w_gate, proj);
        down_run = dq_down.create_run(w_down, proj);
        if (use_runlist) {
            dq_all.reset();
            dq_all.add(slot0_run);
            dq_all.add(o_run);
            dq_all.add(up_run);
            dq_all.add(gate_run);
            dq_all.add(down_run);
            dq_all.execute();
        } else {
            // preemption: no runlists; slot 0 is serialized, the rest follow in dequant_wait()
            slot0_run.start();
            flm::npu::wait_for_completion(slot0_run, "slot0_run");
            o_run.start();
            pending_run = o_run;
        }
    }
    void dequant_wait() {
        if (use_runlist) {
            flm::npu::wait_for_completion(dq_all, "dq_all");
        } else {
            flm::npu::wait_for_completion(pending_run, "pending_run");
            up_run.start();
            flm::npu::wait_for_completion(up_run, "up_run");
            gate_run.start();
            flm::npu::wait_for_completion(gate_run, "gate_run");
            down_run.start();
            flm::npu::wait_for_completion(down_run, "down_run");
        }
    }
};

#endif
