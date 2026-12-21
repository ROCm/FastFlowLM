// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
#pragma once
/// @file sweep_next_edit_check.hpp
/// @brief The 9-row check pass of speculative decoding: one run of the check layer (FLM_Xclbin/Sweep_Next_Edit/
///        check_decoding, DESIGN=check_layer, CL_KV_SPLIT=1) per decoder layer, then its LM head mode, over the last
///        sampled token and 8 guesses. Every row's logits and K/V row are byte-identical to the decode step at that
///        position, so keeping the rows whose guess the sampler would have picked gives plain decoding's output.
///
///        The pass runs as a guest of the decode hardware context (layer.xclbin): FLM_Xclbin/Sweep_Next_Edit/
///        check_switches builds the decode layer and the check layer as one aie2p-launchlib package and the
///        control-packet switches between them (sne_check.switches: cold_layer, layer_then_check, check_then_layer).
///        A window is one runlist: cold_layer, layer_then_check, the layer runs and the LM head run, check_then_layer,
///        under the system-wide array lock. check_then_layer restores the layer build it was made from, so the engine's
///        layer.xclbin must be that same build.
///
///        The pass writes K/V rows L0..L0+8 straight into the engine's cache BOs and reads keys up to ceil16(L0 + 9);
///        it does not move the context length: the caller sets L0 + kept afterwards. Rows past that stay in the cache
///        and are written over by the next decode or pass.
///        Its weights are a second copy of the layer weights in the check layout (packed at load from model.q4nx).

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>
#include "npu_utils/npu_utils.hpp"
#include "modules/embedding.hpp"
#include "sweep_next_edit_model_def.hpp"
#include "sweep_next_edit_mm_bfp16.hpp"
#include "sweep_next_edit_launch.hpp"

struct sweep_next_edit_check {
    static constexpr int ROWS = 9;
    sne_launch ll{{"cold_layer", "layer_then_check", "check_then_layer"}, "SNE_CHECK"};
    /// @brief the switches loaded and the check weights are on the device
    bool ready = false;

#if !defined(FLM_USE_HRX)
    static constexpr int RB = 32;
    static constexpr int CB = 256;
    static constexpr size_t BLOCK_BYTES = RB * CB + CB * 2;
    static constexpr int CORES = 16;
    static constexpr int GLU_SLICE = 1024;
    static constexpr int OUT_CHUNK = 60;
    static constexpr npu_tiles PROJ_IT[4] = {IT0, IT1, IT6, IT7};
    static constexpr npu_tiles QK_TILES[4] = {CT12, CT13, CT24, CT15};
    /// the projection cores, rows 2..5 of columns 0, 1, 6, 7 (RTP_P_cl_proj_<row>_<col>)
    static constexpr npu_tiles PROJ_TILES[16] = {CT00, CT10, CT20, CT30, CT01, CT11, CT21, CT31,
                                                CT06, CT16, CT26, CT36, CT07, CT17, CT27, CT37};

    const sweep_next_edit_desc* desc = nullptr;
    npu_app_manager* mgr = nullptr;
    npu_app layer_app;
    npu_app lm_app;

    int D = 0, DQ = 0, DK = 0, DH = 0, F = 0, QP = 0, RW = 0, L = 0, V = 0, VP = 0, LM_ROUNDS = 0;

    /// bf16 offsets in the scratch buffer. MID_IN rows are [o | x]: the x half is the residual stream.
    size_t S_MID_IN = 0, S_XN = 0, S_Q = 0, S_ATTN = 0, S_XN2 = 0, S_RES_IN = 0, S_UG = 0, S_H = 0, S_END = 0;
    /// bf16 offsets in one layer's buffer: the 8 weight streams, then the small per-layer parts.
    /// QKVR rows are [k | v | q | cos sin | k_shift]: the projection writes the first three, the host the RoPE tail.
    size_t W_STREAMS = 0, W_W1 = 0, W_W2 = 0, W_BIAS = 0, W_QKVR = 0, W_END = 0;
    size_t layer_stream_bytes = 0;
    size_t lm_stream_bytes = 0;
    size_t lm_norm_off = 0;

    std::vector<buffer<u8>> wl;
    buffer<u8> wlm;
    buffer<bf16> scratch;
    buffer<bf16> logits;

    /// RoPE tails [cos sin | k_shift] of recent positions for every layer, made by desc->fill_rope_token: a pass
    /// copies its 9 rows from here, and the positions the next pass can need are made while the NPU runs this one.
    static constexpr int TAIL_SLOTS = 32;
    size_t TAIL = 0;
    std::vector<bf16> tails;
    std::vector<int> tail_pos;

    /// One projection as the cores see it: row blocks [rb][kb] of the packed weights, in output row order.
    struct proj_w {
        std::vector<const u8*> blocks;
        int row_blocks = 0, k_blocks = 0;
        const u8* block(int r, int k) const { return blocks[(size_t)r * k_blocks + k]; }
    };

    static void _add_rows(proj_w& p, const u8* w, int rbs, int kbs) {
        for (int r = 0; r < rbs; r++)
            for (int k = 0; k < kbs; k++) p.blocks.push_back(w ? w + ((size_t)r * kbs + k) * BLOCK_BYTES : nullptr);
        p.row_blocks += rbs;
        p.k_blocks = kbs;
    }

    /// weight streams: [column][group a|b][projection][round][k block][2 cores]; a null block is zeros
    static void _pack_streams(u8* dst0, const std::vector<proj_w>& projs, size_t total_bytes) {
        u8* dst = dst0;
        for (int c = 0; c < 4; c++)
            for (int g = 0; g < 2; g++)
                for (const proj_w& p : projs)
                    for (int r = 0; r < p.row_blocks / CORES; r++)
                        for (int k = 0; k < p.k_blocks; k++)
                            for (int i = 0; i < 2; i++) {
                                const u8* b = p.block(r * CORES + c * 4 + g * 2 + i, k);
                                if (b) std::memcpy(dst, b, BLOCK_BYTES);
                                else std::memset(dst, 0, BLOCK_BYTES);
                                dst += BLOCK_BYTES;
                            }
        if ((size_t)(dst - dst0) != total_bytes) throw std::runtime_error("sweep_next_edit_check: weight layout");
    }

    static size_t _round64(size_t n) { return (n + 63) / 64 * 64; }

    /// @brief load the switches into the decode context (false: plain decoding only). Only on XRT, with runlists.
    bool init(npu_xclbin_manager* npu, npu_app_manager* layer_mgr, const sweep_next_edit_desc* d, const std::string& switches) {
        if (npu->is_preemption_enabled()) return false;
        this->desc = d;
        this->mgr = layer_mgr;
        if (!this->ll.ensure(layer_mgr, switches)) return false;
        this->layer_app = layer_mgr->create_app();
        this->lm_app = layer_mgr->create_app();
        this->D = (int)d->D;
        this->DQ = (int)d->DQ;
        this->DK = (int)d->DK;
        this->DH = (int)d->DH;
        this->F = (int)d->intermediate_size;
        this->L = (int)d->num_hidden_layers;
        this->V = (int)d->vocab_size;
        const int q_per_group = (int)(d->num_heads / d->num_kv_heads);
        this->QP = (int)d->num_kv_heads * ((q_per_group + 7) / 8 * 8) * DH;
        this->RW = 2 * DK + DQ + DH + DK;
        this->LM_ROUNDS = (V + CORES * RB - 1) / (CORES * RB);
        this->VP = LM_ROUNDS * CORES * RB;
        size_t at = 0;
        auto take = [&](size_t n) { const size_t o = at; at += _round64(n); return o; };
        S_MID_IN = take((size_t)ROWS * 2 * D);
        S_XN = take((size_t)ROWS * D);
        S_Q = take((size_t)ROWS * QP);
        S_ATTN = take((size_t)ROWS * DQ);
        S_XN2 = take((size_t)ROWS * 2 * D);
        S_RES_IN = take((size_t)ROWS * 2 * D);
        S_UG = take((size_t)ROWS * 2 * F);
        S_H = take((size_t)ROWS * F);
        S_END = at;
        this->TAIL = (size_t)d->rope_token_len;
        this->tails.assign((size_t)TAIL_SLOTS * L * TAIL, bf16(0.0f));
        this->tail_pos.assign(TAIL_SLOTS, -1);
        return true;
    }

    /// @brief the check-layout copy of the weights, and the pass's own buffers (call once, after init())
    void load(Q4NX& q4nx) {
        const int kb_d = D / CB, kb_q = DQ / CB, kb_f = F / CB;
        this->wl.resize(L);
        for (int l = 0; l < L; l++) {
            const std::string pre = "model.layers." + std::to_string(l) + ".";
            buffer<u8> wq, wk, wv, wo, wup, wgate, wdown;
            q4nx.load_weights(wq, pre + "self_attn.q_proj.weight");
            q4nx.load_weights(wk, pre + "self_attn.k_proj.weight");
            q4nx.load_weights(wv, pre + "self_attn.v_proj.weight");
            q4nx.load_weights(wo, pre + "self_attn.o_proj.weight");
            q4nx.load_weights(wup, pre + "mlp.up_proj.weight");
            q4nx.load_weights(wgate, pre + "mlp.gate_proj.weight");
            q4nx.load_weights(wdown, pre + "mlp.down_proj.weight");
            std::vector<proj_w> projs(4);
            _add_rows(projs[0], wk.data(), DK / RB, kb_d);
            _add_rows(projs[0], wv.data(), DK / RB, kb_d);
            _add_rows(projs[0], wq.data(), DQ / RB, kb_d);
            _add_rows(projs[1], wo.data(), D / RB, kb_q);
            _add_rows(projs[2], wup.data(), F / RB, kb_d);
            _add_rows(projs[2], wgate.data(), F / RB, kb_d);
            _add_rows(projs[3], wdown.data(), D / RB, kb_f);
            if (l == 0) {
                size_t blocks = 0;
                for (const proj_w& p : projs) blocks += (size_t)p.row_blocks * p.k_blocks;
                layer_stream_bytes = blocks * BLOCK_BYTES;
                size_t at = 0;
                auto take = [&](size_t n) { const size_t o = at; at += _round64(n); return o; };
                W_STREAMS = take(layer_stream_bytes / 2);
                W_W1 = take(D);
                W_W2 = take(D);
                W_BIAS = take(DQ + DK);
                W_QKVR = take((size_t)ROWS * RW);
                W_END = at;
            }
            wl[l] = layer_app.create_bo_buffer<u8>(W_END * 2);
            _pack_streams(wl[l].data(), projs, layer_stream_bytes);
            bf16* layer_bf16 = reinterpret_cast<bf16*>(wl[l].data());
            buffer<bf16> w1, w2, bq, bv;
            q4nx.load_weights(w1, pre + "input_layernorm.weight");
            q4nx.load_weights(w2, pre + "post_attention_layernorm.weight");
            q4nx.load_weights(bq, pre + "self_attn.q_proj.bias");
            q4nx.load_weights(bv, pre + "self_attn.v_proj.bias");
            std::memcpy(layer_bf16 + W_W1, w1.data(), (size_t)D * 2);
            std::memcpy(layer_bf16 + W_W2, w2.data(), (size_t)D * 2);
            std::memcpy(layer_bf16 + W_BIAS, bq.data(), (size_t)DQ * 2);
            std::memcpy(layer_bf16 + W_BIAS + DQ, bv.data(), (size_t)DK * 2);
            std::memset(layer_bf16 + W_QKVR, 0, (size_t)ROWS * RW * 2);
            wl[l].sync_to_device();
        }
        {
            buffer<u8> w;
            q4nx.load_weights(w, "lm_head.weight");
            const int have_rb = (int)(w.size() / BLOCK_BYTES / kb_d);
            std::vector<proj_w> projs(1);
            _add_rows(projs[0], w.data(), have_rb, kb_d);
            _add_rows(projs[0], nullptr, VP / RB - have_rb, kb_d);
            lm_stream_bytes = (size_t)projs[0].row_blocks * kb_d * BLOCK_BYTES;
            lm_norm_off = _round64(lm_stream_bytes / 2);
            wlm = lm_app.create_bo_buffer<u8>((lm_norm_off + D) * 2);
            _pack_streams(wlm.data(), projs, lm_stream_bytes);
            buffer<bf16> fn;
            q4nx.load_weights(fn, "model.norm.weight");
            std::memcpy(reinterpret_cast<bf16*>(wlm.data()) + lm_norm_off, fn.data(), (size_t)D * 2);
            wlm.sync_to_device();
        }
        scratch = layer_app.create_bo_buffer<bf16>(S_END);
        logits = lm_app.create_bo_buffer<bf16>((size_t)ROWS * VP);
        std::memset(scratch.data(), 0, S_END * 2);
        scratch.sync_to_device();
        std::memset(logits.data(), 0, (size_t)ROWS * VP * 2);
        logits.sync_to_device();
        _gen_lm_seq();
        ready = true;
    }

    // ---- instruction streams (the C2e/C2f harness's, CL_KV_SPLIT design) ----
    static constexpr int A = 0, WA = 1, KVA = 2;
    static constexpr int PKT_ROPE = 1, PKT_K1 = 2, PKT_GLU = 3, PKT_V1 = 4;

    static std::vector<uint32_t> _one() { return {0, 0, 0, 1}; }
    static std::vector<uint32_t> _lin(size_t n) { return {1, 1, 1, (uint32_t)n}; }

    static void _mm2s(npu_sequence* seq, int arg, npu_tiles t, npu_bd_id bd, npu_it_channel ch, size_t off,
                      std::vector<uint32_t> sz, std::vector<uint32_t> st, bool token = false, int pkt = -1) {
        seq->npu_dma_memcpy_nd(sizeof(bf16), arg, MM2S, t, bd, ch, {0, 0, 0, (uint32_t)off}, sz, st, pkt, 0, token);
    }
    static void _s2mm(npu_sequence* seq, int arg, npu_tiles t, npu_bd_id bd, npu_it_channel ch, size_t off,
                      std::vector<uint32_t> sz, std::vector<uint32_t> st) {
        seq->npu_dma_memcpy_nd(sizeof(bf16), arg, S2MM, t, bd, ch, {0, 0, 0, (uint32_t)off}, sz, st, -1, 0, true);
    }

    void _stage_norm(npu_sequence* seq, size_t w_off) {
        const uint32_t Du = (uint32_t)D, D2 = 2 * (uint32_t)D;
        _s2mm(seq, A, IT2, bd_6, it_channel_0, S_XN, _lin((size_t)ROWS * D), _one());
        _mm2s(seq, WA, IT2, bd_4, it_channel_1, w_off, _lin(D), _one());
        _mm2s(seq, A, IT2, bd_5, it_channel_1, S_MID_IN + D, {1, 1, ROWS, Du}, {0, 0, D2, 1});
        seq->npu_dma_wait(IT2, S2MM, it_channel_0);
    }
    void _send_weights(npu_sequence* seq, uint32_t stream_elems) {
        for (int c = 0; c < 4; c++) {
            _mm2s(seq, WA, PROJ_IT[c], bd_0, it_channel_1, (size_t)(c * 2 + 0) * stream_elems, _lin(stream_elems), _one(), true);
            _mm2s(seq, WA, PROJ_IT[c], bd_1, it_channel_0, (size_t)(c * 2 + 1) * stream_elems, _lin(stream_elems), _one(), true);
        }
    }
    void _wait_weights(npu_sequence* seq) {
        for (int c = 0; c < 4; c++) {
            seq->npu_dma_wait(PROJ_IT[c], MM2S, it_channel_0);
            seq->npu_dma_wait(PROJ_IT[c], MM2S, it_channel_1);
        }
    }
    void _rtps(npu_sequence* seq, uint32_t mode, int p0) {
        for (const npu_tiles t : PROJ_TILES) seq->rtp_write(t, desc->check_rtp_proj_addr, mode);
        if (p0 >= 0)
            for (const npu_tiles t : QK_TILES) seq->rtp_write(t, desc->check_rtp_qk_addr, (uint32_t)p0);
    }

    /// @brief the layer stream: it depends on L0 (qk RTP, K/V write offsets, key count) and the cache size
    void _gen_layer_seq(int p0, uint32_t MAX_L) {
        npu_sequence* seq = layer_app.seq();
        seq->clear_cmds();
        const size_t KV_SIZE = desc->get_kv_cache_size(MAX_L);
        const int HT = DK / 2;
        const uint32_t Du = (uint32_t)D, D2 = 2 * (uint32_t)D;
        const uint32_t layer_stream_elems = (uint32_t)(layer_stream_bytes / 8 / 2);
        const int kb_d = D / CB, kb_q = DQ / CB, kb_f = F / CB;
        _rtps(seq, 0, p0);
        _send_weights(seq, layer_stream_elems);
        auto proj = [&](int rounds, int k_blocks, size_t src, uint32_t src_stride, int dst_arg, size_t dst,
                        uint32_t dst_stride, npu_bd_id bd) {
            for (int c = 0; c < 4; c++)
                _s2mm(seq, dst_arg, PROJ_IT[c], bd, it_channel_0, dst + c * 4 * RB, {(uint32_t)rounds, 4, ROWS, RB},
                      {CORES * RB, RB, dst_stride, 1});
            _mm2s(seq, A, IT2, bd, it_channel_0, src, {(uint32_t)rounds, (uint32_t)k_blocks, ROWS, CB},
                  {0, CB, src_stride, 1});
            for (int c = 0; c < 4; c++) seq->npu_dma_wait(PROJ_IT[c], S2MM, it_channel_0);
        };
        const int R = CORES * RB;
        _stage_norm(seq, W_W1);
        proj((2 * DK + DQ) / R, kb_d, S_XN, Du, WA, W_QKVR, (uint32_t)RW, bd_2);
        static constexpr npu_bd_id KV_PART_BD[4] = {bd_8, bd_9, bd_10, bd_11};
        for (int part = 0; part < 4; part++)
            _s2mm(seq, KVA, IT3, KV_PART_BD[part], it_channel_0, part * KV_SIZE / 4 + (size_t)p0 * HT,
                  _lin((size_t)ROWS * HT), _one());
        _s2mm(seq, A, IT3, bd_3, it_channel_1, S_Q, _lin((size_t)ROWS * QP), _one());
        _mm2s(seq, WA, IT3, bd_0, it_channel_0, W_BIAS, _lin(DQ + DK), _one(), false, PKT_ROPE);
        _mm2s(seq, WA, IT3, bd_1, it_channel_0, W_QKVR, _lin((size_t)ROWS * RW), _one(), false, PKT_ROPE);
        for (int i = 0; i < 4; i++) seq->npu_dma_wait(IT3, S2MM, it_channel_0);
        seq->npu_dma_wait(IT3, S2MM, it_channel_1);
        {
            const uint32_t keys = (uint32_t)((p0 + ROWS + 15) / 16 * 16);
            const size_t n = (size_t)keys * HT;
            _s2mm(seq, A, IT5, bd_7, it_channel_1, S_ATTN, _lin((size_t)ROWS * DQ), _one());
            _mm2s(seq, KVA, IT3, bd_6, it_channel_1, 0, _lin(n), _one());
            _mm2s(seq, KVA, IT3, bd_7, it_channel_0, KV_SIZE / 4, _lin(n), _one(), false, PKT_K1);
            _mm2s(seq, KVA, IT5, bd_6, it_channel_1, KV_SIZE / 2, _lin(n), _one());
            _mm2s(seq, KVA, IT5, bd_8, it_channel_0, 3 * KV_SIZE / 4, _lin(n), _one(), false, PKT_V1);
            seq->npu_dma_wait(IT5, S2MM, it_channel_1);
        }
        proj(D / R, kb_q, S_ATTN, (uint32_t)DQ, A, S_MID_IN, D2, bd_3);
        _s2mm(seq, A, IT4, bd_2, it_channel_0, S_XN2, {1, ROWS, 2, Du}, {0, D2, (uint32_t)(S_RES_IN + D - S_XN2), 1});
        _mm2s(seq, WA, IT4, bd_0, it_channel_0, W_W2, _lin(D), _one());
        _mm2s(seq, A, IT4, bd_1, it_channel_0, S_MID_IN, _lin((size_t)ROWS * D2), _one());
        seq->npu_dma_wait(IT4, S2MM, it_channel_0);
        proj(2 * F / R, kb_d, S_XN2, D2, A, S_UG, 2 * (uint32_t)F, bd_4);
        _s2mm(seq, A, IT5, bd_1, it_channel_0, S_H, _lin((size_t)ROWS * F), _one());
        _mm2s(seq, A, IT5, bd_0, it_channel_0, S_UG, {ROWS, (uint32_t)(F / (GLU_SLICE / 2)), 2, GLU_SLICE / 2},
              {(uint32_t)(2 * F), GLU_SLICE / 2, (uint32_t)F, 1}, false, PKT_GLU);
        seq->npu_dma_wait(IT5, S2MM, it_channel_0);
        proj(D / R, kb_f, S_H, (uint32_t)F, A, S_RES_IN, D2, bd_5);
        _s2mm(seq, A, IT4, bd_4, it_channel_1, S_MID_IN + D, {1, 1, ROWS, Du}, {0, 0, D2, 1});
        _mm2s(seq, A, IT4, bd_3, it_channel_1, S_RES_IN, _lin((size_t)ROWS * D2), _one());
        seq->npu_dma_wait(IT4, S2MM, it_channel_1);
        _wait_weights(seq);
        seq->cmds2seq();
    }

    /// @brief the LM head stream (mode 1 of the projection cores): fixed, made once
    void _gen_lm_seq() {
        npu_sequence* seq = lm_app.seq();
        seq->clear_cmds();
        const int kb_d = D / CB;
        _rtps(seq, 1, -1);
        _send_weights(seq, (uint32_t)(lm_stream_bytes / 8 / 2));
        _stage_norm(seq, lm_norm_off);
        for (int r0 = 0, n = 0; r0 < LM_ROUNDS; r0 += n) {
            n = std::min(256, LM_ROUNDS - r0);
            if (LM_ROUNDS - r0 > 256) n = (LM_ROUNDS - r0 + 1) / 2;
            _mm2s(seq, A, IT2, r0 == 0 ? bd_2 : bd_3, it_channel_0, S_XN, {(uint32_t)n, (uint32_t)kb_d, ROWS, CB},
                  {0, CB, (uint32_t)D, 1});
        }
        const int chunks = (LM_ROUNDS + OUT_CHUNK - 1) / OUT_CHUNK;
        for (int i = 0; i < chunks; i++) {
            const int r0 = i * OUT_CHUNK;
            const int n = std::min(OUT_CHUNK, LM_ROUNDS - r0);
            for (int c = 0; c < 4; c++)
                _s2mm(seq, KVA, PROJ_IT[c], (i % 2) ? bd_3 : bd_2, it_channel_0, (size_t)r0 * CORES * RB + c * 4 * RB,
                      {(uint32_t)n, 4, ROWS, RB}, {CORES * RB, RB, (uint32_t)VP, 1});
            if (i > 0)
                for (int c = 0; c < 4; c++) seq->npu_dma_wait(PROJ_IT[c], S2MM, it_channel_0);
        }
        for (int c = 0; c < 4; c++) seq->npu_dma_wait(PROJ_IT[c], S2MM, it_channel_0);
        _wait_weights(seq);
        seq->cmds2seq();
    }

    /// @brief the RoPE tails of position pos for all layers (made on a miss)
    const bf16* _tail(int pos) {
        const int slot = pos % TAIL_SLOTS;
        bf16* t = tails.data() + (size_t)slot * L * TAIL;
        if (tail_pos[slot] != pos) {
            for (int l = 0; l < L; l++) desc->fill_rope_token(t + (size_t)l * TAIL, l, pos);
            tail_pos[slot] = pos;
        }
        return t;
    }

    /// @brief one check window at position p0 over ids (at most ROWS; the rest of the rows repeat the last id).
    ///        Returns the logits rows: row t at rows() + t * row_stride(), vocab_size values each.
    void run(const std::vector<int>& ids, int p0, uint32_t MAX_L, std::vector<buffer<bf16>>& kv_caches, Embedding& embedding) {
        _gen_layer_seq(p0, MAX_L);

        bf16* s = scratch.data();
        for (int t = 0; t < ROWS; t++) {
            const int id = ids[std::min<size_t>((size_t)t, ids.size() - 1)];
            buffer<bf16> x_half(s + S_MID_IN + (size_t)t * 2 * D + D, (size_t)D);
            embedding.forward(id, x_half);
        }
        sne_npu::sync_to_device_range(scratch, S_MID_IN, (size_t)ROWS * 2 * D);
        const bf16* tail[ROWS];
        for (int t = 0; t < ROWS; t++) tail[t] = _tail(p0 + t);
        for (int l = 0; l < L; l++) {
            bf16* q = reinterpret_cast<bf16*>(wl[l].data()) + W_QKVR;
            for (int t = 0; t < ROWS; t++)
                std::memcpy(q + (size_t)t * RW + 2 * DK + DQ, tail[t] + (size_t)l * TAIL, TAIL * sizeof(bf16));
            sne_npu::sync_to_device_range(wl[l], W_QKVR * 2, (size_t)ROWS * RW * 2);
        }
        // the host read the logits BO after the last pass: flush its first line before the NPU rewrites it
        sne_npu::sync_to_device_range(logits, 0, 32);

        std::vector<sne_launch::hop> hops(1);
        hops[0].to = "layer_then_check";
        for (int l = 0; l < L; l++) hops[0].runs.push_back(layer_app.create_run(scratch, wl[l], kv_caches[l]));
        hops[0].runs.push_back(lm_app.create_run(scratch, wlm, logits));
        xrt::runlist rl = ll.build(mgr, hops, "check_then_layer", true);
        {
            sne_array_lock lock(true);
            rl.execute();
            // while the NPU runs: the RoPE tails of the positions the next pass can start at
            for (int pos = p0 + ROWS; pos < p0 + 2 * ROWS && pos < (int)MAX_L; pos++) _tail(pos);
            rl.wait();
        }
        logits.sync_from_device();
    }

    const bf16* rows() const { return logits.data(); }
    size_t row_stride() const { return (size_t)VP; }
#else
    template <typename... Args> bool init(Args&&...) { return false; }
    void load(Q4NX&) {}
    void run(const std::vector<int>&, int, uint32_t, std::vector<buffer<bf16>>&, Embedding&) {}
    const bf16* rows() const { return nullptr; }
    size_t row_stride() const { return 0; }
#endif
};
