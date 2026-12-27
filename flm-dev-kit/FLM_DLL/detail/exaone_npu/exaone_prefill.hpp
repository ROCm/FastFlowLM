// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file exaone_prefill.hpp
/// \brief The prompt's matrix products and attention on the NPU: what the host decoder hands over as `projections`.
///
/// Matrix products: the EXAONE3_5/prefill_mm unit, reading the decode layer's Q8_0 weights in place (exaone_acc16.hpp).
/// Attention: the DH 128 GQA 1:4 unit (generic_prefill_attention); head_dim 80 is zero-padded to 128 and q is scaled by
/// sqrt(128 / 80) to undo the kernel's 1/sqrt(128).
/// The attention runs in the matmul's hardware context through control-packet switches (exaone_launch.hpp); without them
/// (HRX, preemption, EXAONE_NO_SWITCH=1) it uses attn.xclbin's own context.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <immintrin.h>

#include "exaone_acc16.hpp"
#include "exaone_launch.hpp"
#include "exaone_npu_def.hpp"
#include "decoder/exaone_cpu_decoder.hpp"
#include "omp_threads.hpp"
#include "npu_utils/npu_utils.hpp"

namespace exaone_prefill {

inline constexpr int DH_NPU = 128;
/// rows per attention round, and the granularity of its positions
inline constexpr uint32_t ATT_BLOCK = 128;

/// @brief the DH 128, 1:4 grouped attention sequence (the layout of MHA's mha_d128_q4) for queries [L_begin, L_end) over
///        keys [0, their position]. q and o rows are relative to L_begin; the cache is [k 0-3 | k 4-7 | v 0-3 | v 4-7],
///        each [max_l][4][128]
inline void gen_attention(npu_sequence* seq, uint32_t L_begin, uint32_t L_end, uint32_t max_l, uint32_t heads, uint32_t kv_heads) {
    constexpr int L_BEGIN_ADDR = 15360, L_END_ADDR = 25088, WINDOW_ADDR = 36992;   // the unit's RTP addresses
    constexpr int NUM_CU = 4;
    static constexpr npu_tiles IT[NUM_CU][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    constexpr uint32_t LC = ATT_BLOCK / 8;
    const uint32_t kv_in_chunk = kv_heads / 2;
    const size_t cache_size = (size_t)max_l * DH_NPU * kv_heads * 2;
    seq->clear_cmds();
    for (int row = 2; row < 6; row++) {
        for (int col = 0; col < 8; col++) {
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, L_BEGIN_ADDR, L_begin);
            seq->rtp_write(tile, L_END_ADDR, L_end);
            seq->rtp_write(tile, WINDOW_ADDR, L_end);
        }
    }
    const uint32_t rounds = (L_end - L_begin) / ATT_BLOCK;
    for (uint32_t head = 0; head < heads / NUM_CU; head++) {
        const size_t kv_base = (size_t)(head / kv_in_chunk) * max_l * DH_NPU * kv_in_chunk + (head % kv_in_chunk) * DH_NPU;
        for (uint32_t round = 0; round < rounds; round++) {
            const uint32_t kv_length = L_begin + (round + 1) * ATT_BLOCK;
            const int bd_offset = (round % 2) * 8;
            for (int cu = 0; cu < NUM_CU; cu++) {
                const uint32_t head_offset = head * NUM_CU + cu;
                for (uint32_t col = 0; col < 2; col++) {
                    const size_t y_offset = head_offset * DH_NPU + (size_t)(round * ATT_BLOCK + col * LC * 4) * DH_NPU * heads;
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd_offset + 0), it_channel_0,
                        {0, 0, 0, (uint32_t)y_offset}, {1, 1, 4 * LC, DH_NPU}, {0, 0, DH_NPU * heads, 1}, -1, 0, true);
                }
                const size_t q_offset = head_offset * DH_NPU + (size_t)round * ATT_BLOCK * DH_NPU * heads;
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 1), it_channel_0,
                    {0, 0, 0, (uint32_t)q_offset}, {1, 1, LC * 4, DH_NPU}, {0, 0, DH_NPU * heads, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 2), it_channel_1,
                    {0, 0, 0, (uint32_t)(q_offset + (size_t)LC * 4 * DH_NPU * heads)}, {1, 1, LC * 4, DH_NPU},
                    {0, 0, DH_NPU * heads, 1}, -1, 0, false);
            }
            for (int kv = 0; kv < 2; kv++) {
                const size_t offset = kv_base + (kv ? cache_size / 2 : 0);
                seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[1][1], (npu_bd_id)(bd_offset + 3 + kv), kv ? it_channel_1 : it_channel_0,
                    {0, 0, 0, (uint32_t)offset}, {1, kv_length / 128, 128, DH_NPU},
                    {0, 128 * DH_NPU * kv_in_chunk, DH_NPU * kv_in_chunk, 1}, -1, 0, false);
            }
            if (round > 0) {
                for (int cu = 0; cu < NUM_CU; cu++)
                    for (int col = 0; col < 2; col++)
                        seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
            }
        }
        for (int cu = 0; cu < NUM_CU; cu++)
            for (int col = 0; col < 2; col++)
                seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

class npu_projections final : public exaone_cpu::projections {
public:
    /// @brief rows of one matrix-product run at most; the engine feeds the decoder prompts in pieces of this size
    static constexpr uint32_t MAX_ROWS = 2048;

    npu_projections(npu_xclbin_manager* npu, const std::string& mm_xclbin, const std::string& attn_xclbin,
                    const std::string& switches_file, const exaone_desc& desc, std::vector<buffer<u8>>& weights)
        : desc(desc), weights(weights) {
        mm_manager = npu->register_xclbin(mm_xclbin);
        std::string why = "preemption is on";
        if (!npu->is_preemption_enabled())
            sw = exaone_launch::load(mm_manager, switches_file, why);
        if (!sw && std::getenv("EXAONE_PROF"))
            std::fprintf(stderr, "[prof]   no prefill switches (%s): attention in its own context\n", why.c_str());
        mm_owner = mm_manager->create_app();
        att_app = (sw ? mm_manager : npu->register_xclbin(attn_xclbin))->create_app();
        x = mm_owner.create_bo_buffer<u8>(exaone_acc16::x_bytes(MAX_ROWS, desc.D));
        y = mm_owner.create_bo_buffer<bf16>((size_t)MAX_ROWS * qkv_stride());
        hid = mm_owner.create_bo_buffer<u8>(exaone_acc16::hid_bytes(MAX_ROWS, desc.intermediate_size));
    }

    int min_rows() const override {
        static const int rows = [] {
            const char* e = std::getenv("EXAONE_NPU_MIN_ROWS");
            return e ? std::atoi(e) : 64;
        }();
        return rows;
    }
    int qkv_stride() const override { return (int)(desc.DK + desc.DV + exaone_desc::QKV_PAD + desc.DQ); }
    int q_offset() const override { return (int)(desc.DK + desc.DV + exaone_desc::QKV_PAD); }

    void qkv(int layer, const float* in, int n, const rows_sink& out) override {
        const uint32_t R = load_x(in, n);
        run(app_for(QKV, R), y, x, weights[layer], QKV, "exaone qkv");
        fetch_y((size_t)n * qkv_stride());
        timed(SINK, [&] { out(bits(y), 0, n); });
    }

    void o(int layer, const float* att, int n, const rows_sink& out) override {
        const uint32_t R = load_x(att, n);
        run(app_for(O, R), y, x, weights[layer], O, "exaone o_proj");
        fetch_y((size_t)n * desc.D);
        timed(SINK, [&] { out(bits(y), 0, n); });
    }

    void mlp(int layer, const float* in, int n, const rows_sink& out) override {
        const uint32_t R = load_x(in, n);
        run(app_for(GLU, R), hid, x, weights[layer], GLU, "exaone glu");
        run(app_for(DOWN, R), y, hid, weights[layer], DOWN, "exaone down");
        fetch_y((size_t)n * desc.D);
        timed(SINK, [&] { out(bits(y), 0, n); });
    }

    bool attention(int /*layer*/, const float* q, int pos0, int n, const uint16_t* k, const uint16_t* v, float* att) override {
        const uint32_t heads = desc.num_heads, kv_heads = desc.num_kv_heads, DH = desc.DH;
        const uint32_t L_begin = (uint32_t)pos0 / ATT_BLOCK * ATT_BLOCK;
        const uint32_t L_end = ((uint32_t)(pos0 + n) + ATT_BLOCK - 1) / ATT_BLOCK * ATT_BLOCK;
        const uint32_t lead = (uint32_t)pos0 - L_begin;
        const size_t q_row = (size_t)heads * DH_NPU;
        grow(q_bo, (size_t)(L_end - L_begin) * q_row);
        grow(att_bo, (size_t)(L_end - L_begin) * q_row);
        grow(kv_bo, (size_t)L_end * kv_heads * DH_NPU * 2);

        const double t0 = now_ms();
        // q: scaled, padded to 128 per head; rows outside [pos0, pos0 + n) are zero
        const float scale = std::sqrt((float)DH_NPU / (float)DH);
        bf16* qd = q_bo.data();
        std::memset(static_cast<void*>(qd), 0, (size_t)lead * q_row * sizeof(bf16));
        std::memset(static_cast<void*>(qd + (size_t)(lead + n) * q_row), 0, (size_t)(L_end - L_begin - lead - n) * q_row * sizeof(bf16));
#pragma omp parallel for num_threads(exaone_cpu::exaone_threads())
        for (int t = 0; t < n; t++) {
            bf16* row = qd + (size_t)(lead + t) * q_row;
            const float* src = q + (size_t)t * heads * DH;
            const __m512 s = _mm512_set1_ps(scale);
            for (uint32_t h = 0; h < heads; h++) {
                uint16_t* d = reinterpret_cast<uint16_t*>(row + (size_t)h * DH_NPU);
                for (uint32_t c = 0; c < DH; c += 16)
                    store_bf16(d + c, _mm512_mul_ps(s, _mm512_loadu_ps(src + (size_t)h * DH + c)));
                std::memset(d + DH, 0, (DH_NPU - DH) * sizeof(uint16_t));
            }
        }
        // the cache: k then v, two chunks of kv_heads / 2 heads each, [L_end][chunk heads][128]
        const uint32_t chunk_heads = kv_heads / 2;
        uint16_t* kvd = reinterpret_cast<uint16_t*>(kv_bo.data());
        const size_t chunk = (size_t)L_end * chunk_heads * DH_NPU;
#pragma omp parallel for num_threads(exaone_cpu::exaone_threads())
        for (int j = 0; j < pos0 + n; j++) {
            for (uint32_t h = 0; h < kv_heads; h++) {
                const size_t at = (size_t)(h / chunk_heads) * chunk + ((size_t)j * chunk_heads + h % chunk_heads) * DH_NPU;
                for (int m = 0; m < 2; m++) {
                    uint16_t* d = kvd + (size_t)m * 2 * chunk + at;
                    const uint16_t* src = (m ? v : k) + ((size_t)j * kv_heads + h) * DH;
                    std::memcpy(d, src, DH * sizeof(uint16_t));
                    std::memset(d + DH, 0, (DH_NPU - DH) * sizeof(uint16_t));
                }
            }
        }
        const double t1 = now_ms();
        sync(q_bo, 0, (size_t)(L_end - L_begin) * q_row, true);
        for (int m = 0; m < 4; m++)   // the rows of each plane
            sync(kv_bo, m * chunk, (size_t)(pos0 + n) * chunk_heads * DH_NPU, true);
        const double t2 = now_ms();
        add(ATT_PACK, t1 - t0);
        add(SYNC, t2 - t1);

        const std::pair<uint32_t, uint32_t> shape{L_begin, L_end};
        if (shape != att_shape) {
            att_shape = {};
            gen_attention(att_app.seq(), L_begin, L_end, L_end, heads, kv_heads);
            att_shape = shape;
        }
        run_attention();
        const double t3 = now_ms();
        sync(att_bo, (size_t)lead * q_row, (size_t)n * q_row, false);
        add(SYNC, now_ms() - t3);

        const double t4 = now_ms();
        const uint16_t* od = reinterpret_cast<const uint16_t*>(att_bo.data());
#pragma omp parallel for num_threads(exaone_cpu::exaone_threads())
        for (int t = 0; t < n; t++) {
            for (uint32_t h = 0; h < heads; h++) {
                const uint16_t* src = od + (size_t)(lead + t) * q_row + (size_t)h * DH_NPU;
                float* d = att + ((size_t)t * heads + h) * DH;
                for (uint32_t c = 0; c < DH; c += 16)
                    _mm512_storeu_ps(d + c, load_bf16(src + c));
            }
        }
        add(ATT_PACK, now_ms() - t4);
        return true;
    }

    /// EXAONE_PROF: time and dispatches per stage since the last report()
    void report() {
        static const char* const names[STAGES] = {"qkv run", "o run", "glu run", "down run", "att run",
                                                  "x pack", "att pack/unpack", "bo sync", "result rows (CPU)"};
        if (std::getenv("EXAONE_PROF")) {
            for (int i = 0; i < STAGES; i++)
                if (calls[i])
                    std::fprintf(stderr, "[prof]   %-18s %8.1f ms in %d\n", names[i], ms[i], calls[i]);
        }
        std::fill(ms, ms + STAGES, 0.0);
        std::fill(calls, calls + STAGES, 0);
    }

private:
    enum op { QKV, O, GLU, DOWN, ATT, X_PACK, ATT_PACK, SYNC, SINK, STAGES };

    static double now_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void add(op stage, double t) { ms[stage] += t; calls[stage]++; }
    template <typename F>
    void timed(op stage, F&& f) {
        const double s = now_ms();
        f();
        add(stage, now_ms() - s);
    }

    /// sync elements [from, from + count) (HRX syncs whole buffers)
    template <typename T>
    static void sync(buffer<T>& b, size_t from, size_t count, bool to_device) {
#if defined(FLM_USE_HRX)
        (void)from; (void)count;
        to_device ? b.sync_to_device() : b.sync_from_device();
#else
        b.bo().sync(to_device ? XCL_BO_SYNC_BO_TO_DEVICE : XCL_BO_SYNC_BO_FROM_DEVICE, count * sizeof(T), from * sizeof(T));
#endif
    }
    void fetch_y(size_t elements) {
        timed(SYNC, [&] { sync(y, 0, elements, false); });
    }

    static __m512 load_bf16(const uint16_t* p) {
        return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
    }
    static void store_bf16(uint16_t* p, __m512 v) {
        _mm256_storeu_si256((__m256i*)p, (__m256i)_mm512_cvtneps_pbh(v));
    }
    static const uint16_t* bits(buffer<bf16>& b) { return reinterpret_cast<const uint16_t*>(b.data()); }

    template <typename T>
    void grow(buffer<T>& b, size_t elements) {
        if (b.size() < elements)
            b = att_app.create_bo_buffer<T>(elements);
    }

    template <typename Y, typename X, typename W>
    void run(npu_app& app, Y& out, X& in, W& w, op stage, const char* what) {
        timed(stage, [&] {
            auto r = app.create_run(out, in, w);
            r.start();
            flm::npu::wait_for_completion(r, what);
        });
    }

    void run_attention() {
#if !defined(FLM_USE_HRX)
        if (sw) {
            timed(ATT, [&] {
                std::vector<xrt::run> guest{att_app.create_run(att_bo, q_bo, kv_bo)};
                sw->window(mm_manager, guest);
            });
            return;
        }
#endif
        run(att_app, att_bo, q_bo, kv_bo, ATT, "exaone attention");
    }

    /// pack rows [0, n) of the operand (zero rows up to the next multiple of 512) into the bfp16 tiles; returns that row count
    uint32_t load_x(const float* in, int n) {
        const uint32_t R = ((uint32_t)n + 511) / 512 * 512;
        const uint32_t Din = in_width;
        uint8_t* dst = x.data();
        const double t0 = now_ms();
#pragma omp parallel num_threads(exaone_cpu::exaone_threads())
        {
            const std::vector<float> zero(Din, 0.f);
#pragma omp for
            for (int l = 0; l < (int)R; l++) {
                const float* src = l < n ? in + (size_t)l * Din : zero.data();
                uint8_t* d = exaone_acc16::row_dst(dst, l, Din);
                for (uint32_t c = 0; c < Din; c += 16) {
                    uint8_t* d0 = d + (size_t)(c / 8) * exaone_acc16::TILE_BYTES;
                    exaone_acc16::pack16u(_mm512_loadu_si512(src + c), d0, d0 + exaone_acc16::TILE_BYTES);
                }
            }
        }
        add(X_PACK, now_ms() - t0);
        timed(SYNC, [&] { sync(x, 0, exaone_acc16::x_bytes(R, Din), true); });
        return R;
    }

    /// the app holding the sequence of one product at R rows (built on first use)
    npu_app& app_for(op which, uint32_t R) {
        auto it = apps.find({which, R});
        if (it != apps.end())
            return it->second;
        const uint32_t D = desc.D, FF = desc.intermediate_size, w_qkv = (uint32_t)qkv_stride();
        npu_app app = mm_manager->create_app();
        switch (which) {
        case QKV:  exaone_acc16::gen_mm(app.seq(), R, D, w_qkv, 0, desc.get_qkv_offset(), 0); break;
        case O:    exaone_acc16::gen_mm(app.seq(), R, desc.DQ, D, 0, desc.layer.attn_output.offset, 0); break;
        case GLU:  exaone_acc16::gen_mm(app.seq(), R, D, 2 * FF, 0, desc.layer.ffn_up.offset, 5, exaone_desc::UP_GATE_OUTDIM_REORDER); break;
        case DOWN: exaone_acc16::gen_mm(app.seq(), R, FF, D, 0, desc.layer.ffn_down.offset, 0, 0, true); break;
        default: break;
        }
        return apps.emplace(std::make_pair(which, R), std::move(app)).first->second;
    }

    const exaone_desc& desc;
    std::vector<buffer<u8>>& weights;
    /// every product's operand is `hidden` wide (heads * head_dim == hidden for EXAONE)
    const uint32_t in_width = desc.D;

    npu_app_manager* mm_manager = nullptr;
    std::unique_ptr<exaone_launch::switches> sw;
    npu_app mm_owner;
    std::map<std::pair<op, uint32_t>, npu_app> apps;
    buffer<u8> x;
    buffer<bf16> y;
    buffer<u8> hid;

    npu_app att_app;
    std::pair<uint32_t, uint32_t> att_shape{};
    buffer<bf16> q_bo;
    buffer<bf16> att_bo;
    buffer<bf16> kv_bo;

    double ms[STAGES] = {};
    int calls[STAGES] = {};
};

}  // namespace exaone_prefill
