// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen3_tts_npu_talker.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "npu_utils/npu_instr_utils.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/debug_utils.hpp"
#include "utils/kv_rows_state.hpp"
#include "../cpu/qwen3_tts_cpu_math.hpp"
#include "../../qwen3_asr_npu/prefill/qwen3_asr_prefill_npu.hpp"

namespace qwen3_tts::npu {

namespace {

constexpr size_t MIX_UNIT = 10240;
constexpr uint32_t ROW_BLOCK = 32, COL_BLOCK = 256;

uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

inline float bf16f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

float bf16_round(float f) {
    const uint32_t u = (uint32_t)to_bf16(f) << 16;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

struct dims {
    uint32_t layers = 0, D = 0, DH = 0, H = 0, KVH = 0, DQ = 0, DK = 0, I = 0, vocab = 0, vocab_padded = 0;
    float eps = 1e-6f;
    double theta = 1e6;
};

/// a quantized weight in the mixed layout: Q4_1 units hold two 32x256 blocks, Q8_0 units one block and padding
struct mixed_weight {
    bool q41 = false;
    uint32_t rows = 0, cols = 0;
    size_t offset = 0;
    size_t row_bytes() const { return (size_t)cols / (q41 ? 2 * COL_BLOCK : COL_BLOCK) * MIX_UNIT; }
    size_t bytes() const { return (rows + ROW_BLOCK - 1) / ROW_BLOCK * row_bytes(); }
};

/// one layer's buffer: K|V|Q, o, up|gate (512 rows of each in turn), down
struct layer_layout {
    mixed_weight k, v, q, o, up, gate, down;
    size_t total = 0;
};

layer_layout make_layout(const dims& d) {
    layer_layout l;
    l.k = {true, d.DK, d.D};
    l.v = {false, d.DK, d.D};
    l.q = {true, d.DQ, d.D};
    l.o = {true, d.D, d.DQ};
    l.up = {true, d.I, d.D};
    l.gate = {true, d.I, d.D};
    l.down = {false, d.D, d.I};
    size_t off = 0;
    for (mixed_weight* w : {&l.k, &l.v, &l.q, &l.o, &l.up, &l.gate, &l.down}) {
        w->offset = off;
        off += w->bytes();
    }
    l.total = off;
    return l;
}

/// The mixed layout's units in the 2-row-block interleave the decode layer reads: per pair of 32-row blocks and per unit,
/// the unit of the first row block, then that of the second. Row blocks past the source's are zero.
void pack_units(uint8_t* dst, const mapped_tensor& t, bool q41, int dst_row_blocks) {
    const size_t block = t.shape[2];
    const size_t expect = q41 ? 5120 : 8704;
    if (t.dtype != "I8" || t.shape.size() != 3 || block != expect)
        throw std::runtime_error("qwen3_tts: a talker weight is not in the expected Q4_1 / Q8_0 block layout");
    const int src_rows = (int)t.shape[0], blocks_per_row = (int)t.shape[1];
    const int per_unit = q41 ? 2 : 1, units_per_row = blocks_per_row / per_unit;
    uint8_t* d = dst;
    for (int r = 0; r < dst_row_blocks; r += 2)
        for (int u = 0; u < units_per_row; ++u)
            for (int i = 0; i < 2; ++i, d += MIX_UNIT) {
                if (r + i >= src_rows) {
                    std::memset(d, 0, MIX_UNIT);
                    continue;
                }
                const uint8_t* s = t.data + ((size_t)(r + i) * blocks_per_row + (size_t)u * per_unit) * block;
                std::memcpy(d, s, per_unit * block);
                std::memset(d + per_unit * block, 0, MIX_UNIT - per_unit * block);
            }
}

/// a slice of rows [r0, r0 + rows) of a [row_blocks, col_blocks, block] tensor, as a tensor of its own
mapped_tensor row_slice(const mapped_tensor& t, size_t r0, size_t rows) {
    mapped_tensor s = t;
    const size_t row_block_bytes = t.shape[1] * t.shape[2];
    s.shape[0] = rows / ROW_BLOCK;
    s.data = t.data + r0 / ROW_BLOCK * row_block_bytes;
    s.bytes = s.shape[0] * row_block_bytes;
    return s;
}

/// The decode instruction streams: the generic_decoding_layer protocol, the same as the Qwen3-ASR engine's
/// (detail/qwen3_asr_npu/qwen3_asr_npu_sequence.cpp) for the mixed weights.
struct sequences {
    static constexpr npu_tiles xyr_tile = IT2;
    static constexpr npu_tiles attn_tiles[2] = {IT3, IT4};
    static constexpr npu_tiles mvm_tiles[4] = {IT0, IT1, IT6, IT7};
    static constexpr npu_tiles attn_qk_tiles[4] = {CT03, CT23, CT04, CT24};
    static constexpr npu_tiles attn_kv_tiles[4] = {CT13, CT33, CT14, CT34};
    static constexpr npu_tiles proj_tiles[16] = {CT00, CT10, CT20, CT30, CT01, CT11, CT21, CT31,
                                                 CT06, CT16, CT26, CT36, CT07, CT17, CT27, CT37};
    static constexpr npu_tiles rms_tile = CT02;
    static constexpr int xy_arg = 0, w_proj_arg = 1, w_rms_arg = 2, w_rope_rms_arg = 3, kv_cache_arg = 4;
    static constexpr int m = 32, L_CHUNK = 16;
    static constexpr uint32_t l_qk_address = 9216, l_kv_address = 33792, proj_addr = 49664, rms_addr = 53248;

    dims d;
    layer_layout lay;
    mixed_weight head;
    uint32_t MAX_L = 0;
    uint32_t K03 = 0, K47 = 0, V03 = 0, V47 = 0;

    sequences(const dims& dd, const layer_layout& l, uint32_t max_l) : d(dd), lay(l), MAX_L(max_l) {
        head = {false, d.vocab_padded, d.D};
        const uint32_t size = MAX_L * 2 * d.DK;
        K03 = 0;
        K47 = size / 4;
        V03 = size / 2;
        V47 = 3 * size / 4;
    }

    void move_weights(npu_sequence* seq, const mixed_weight& w, uint32_t rows) const {
        const uint32_t w_offset = (uint32_t)(w.offset / sizeof(bf16));
        const uint32_t row_elems = (uint32_t)(w.row_bytes() / sizeof(bf16));
        const uint32_t columns = 4, cores = columns * 4;
        for (uint32_t round = 0; round < rows / m / cores; round++) {
            const uint32_t bd_offset = (round % 2) * 8;
            for (uint32_t col = 0; col < columns; col++) {
                seq->npu_dma_memcpy_nd(sizeof(bf16), w_proj_arg, MM2S, mvm_tiles[col], npu_bd_id(bd_1 + bd_offset), it_channel_0,
                                       {0, 0, 0, (round * cores + col * 4) * row_elems + w_offset}, {1, 1, 1, 2 * row_elems},
                                       {0, 0, 0, 1}, -1, 0, true, aggressive_cache);
                seq->npu_dma_memcpy_nd(sizeof(bf16), w_proj_arg, MM2S, mvm_tiles[col], npu_bd_id(bd_2 + bd_offset), it_channel_1,
                                       {0, 0, 0, (round * cores + col * 4 + 2) * row_elems + w_offset}, {1, 1, 1, 2 * row_elems},
                                       {0, 0, 0, 1}, -1, 0, true, aggressive_cache);
            }
            if (round > 0)
                for (uint32_t col = 0; col < columns; col++) {
                    seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
                    seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
                }
        }
        for (uint32_t col = 0; col < columns; col++) {
            seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
            seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
        }
    }

    /// L = the context length including the row being decoded
    void rtp(npu_sequence* seq, uint32_t L) const {
        seq->clear_cmds();
        seq->npu_preemption(0);
        for (int i = 0; i < 4; i++) {
            seq->rtp_write(attn_qk_tiles[i], l_qk_address, L);
            seq->rtp_write(attn_kv_tiles[i], l_kv_address, L);
        }
        for (int i = 0; i < 16; i++) seq->rtp_write(proj_tiles[i], proj_addr, 1);
        seq->rtp_write(rms_tile, rms_addr, 1);
        seq->cmds2seq();
    }

    void layer(npu_sequence* seq, uint32_t L) const {
        const uint32_t D = d.D, DH = d.DH;
        seq->clear_cmds();
        seq->npu_dma_memcpy_nd(sizeof(bf16), xy_arg, MM2S, xyr_tile, bd_0, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, D}, {0, 0, 0, 1}, 0, 0,
                               false, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), w_rms_arg, MM2S, xyr_tile, bd_1, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, D * 2}, {0, 0, 0, 1},
                               0, 0, false, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), w_rope_rms_arg, MM2S, xyr_tile, bd_2, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, DH * 3},
                               {0, 0, 0, 1}, 1, 0, false, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), xy_arg, S2MM, xyr_tile, bd_10, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, D}, {0, 0, 0, 1}, -1,
                               0, true);
        // the new K and V rows (kv heads 0-3 on one tile, 4-7 on the other), both halves armed before the weights flow
        const uint32_t row = (L - 1) * 4 * DH;
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, S2MM, attn_tiles[0], bd_0, it_channel_0, {0, 0, 0, row + K03},
                               {1, 1, 1, 4 * DH}, {0, 0, 0, 1}, -1, 0, true);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, S2MM, attn_tiles[1], bd_0, it_channel_0, {0, 0, 0, row + V03},
                               {1, 1, 1, 4 * DH}, {0, 0, 0, 1}, -1, 0, true);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, S2MM, attn_tiles[0], bd_1, it_channel_0, {0, 0, 0, row + K47},
                               {1, 1, 1, 4 * DH}, {0, 0, 0, 1}, -1, 0, true);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, S2MM, attn_tiles[1], bd_1, it_channel_0, {0, 0, 0, row + V47},
                               {1, 1, 1, 4 * DH}, {0, 0, 0, 1}, -1, 0, true);
        move_weights(seq, lay.k, d.DK);
        move_weights(seq, lay.v, d.DK);
        move_weights(seq, lay.q, d.DQ);
        for (int i = 0; i < 2; i++) {
            seq->npu_dma_wait(attn_tiles[0], S2MM, it_channel_0);
            seq->npu_dma_wait(attn_tiles[1], S2MM, it_channel_0);
        }
        // the cache rows the attention reads, rounded up to whole chunks
        const uint32_t moved = (L + L_CHUNK - 1) / L_CHUNK * L_CHUNK * DH * 4;
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, MM2S, attn_tiles[0], bd_0, it_channel_0, {0, 0, 0, K03}, {1, 1, 1, moved},
                               {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, MM2S, attn_tiles[1], bd_0, it_channel_0, {0, 0, 0, K47}, {1, 1, 1, moved},
                               {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, MM2S, attn_tiles[0], bd_1, it_channel_1, {0, 0, 0, V03}, {1, 1, 1, moved},
                               {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, MM2S, attn_tiles[1], bd_1, it_channel_1, {0, 0, 0, V47}, {1, 1, 1, moved},
                               {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
        move_weights(seq, lay.o, d.D);
        move_weights(seq, lay.up, 2 * d.I);
        move_weights(seq, lay.down, d.D);
        seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);
        seq->cmds2seq();
    }

    void lm_head(npu_sequence* seq) const {
        constexpr int y_arg = 0, x_arg = 2, rms_arg = 3;
        seq->clear_cmds();
        seq->npu_preemption(0);
        for (int i = 0; i < 16; i++) seq->rtp_write(proj_tiles[i], proj_addr, 0);
        seq->rtp_write(rms_tile, rms_addr, 0);
        seq->npu_dma_memcpy_nd(sizeof(bf16), y_arg, S2MM, IT3, bd_15, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, d.vocab_padded},
                               {0, 0, 0, 1}, -1, 0, true);
        seq->npu_dma_memcpy_nd(sizeof(bf16), x_arg, MM2S, xyr_tile, bd_0, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, d.D}, {0, 0, 0, 1}, 0, 0,
                               false, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), rms_arg, MM2S, xyr_tile, bd_1, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, d.D}, {0, 0, 0, 1}, 0,
                               0, false, aggressive_cache);
        move_weights(seq, head, d.vocab_padded);
        seq->npu_dma_wait(IT3, S2MM, it_channel_1);
        seq->cmds2seq();
    }
};

class npu_talker : public talker_part {
public:
    npu_talker(npu_xclbin_manager* npu, const talker_options& o, const mapped_safetensors& model, const mapped_safetensors& q41,
               const dims& d)
        : d_(d), lay_(make_layout(d)), seq_(d, lay_, (uint32_t)o.max_length), max_length_(o.max_length), threads_(o.threads) {
        mgr_ = npu->register_xclbin((std::filesystem::path(o.xclbin_dir) / "layer.xclbin").string());
        for (int n = 0; n < 2; ++n) {
            rtp_[n] = mgr_->create_app();
            layer_[n] = mgr_->create_app();
            runs_[n] = mgr_->create_runlist();
        }
        head_ = mgr_->create_app();
        load(model, q41);
        seq_.lm_head(head_.seq());
        head_run_ = head_.create_run(logits_, head_w_, x_, final_rms_);
        start_prefill(npu, o);
    }

    const char* where() const override { return "npu"; }
    void set_threads(int n) override { threads_ = n > 0 ? n : 1; }
    int position() const override { return length_; }

    void reset() override {
        length_ = 0;
        zero_pending_ = true;
    }

    void step(const float* row, float* hidden, float* logits) override {
        std::lock_guard<std::mutex> lock(mu_);
        if (length_ + 1 > max_length_) throw std::runtime_error("qwen3_tts: the talker's context is full");
        zero_stale_rows(length_);
        if (prepared_[cur_] != length_) prepare(cur_, length_);
        uint16_t* x = (uint16_t*)x_.data();
        for (uint32_t c = 0; c < d_.D; ++c) x[c] = to_bf16(row[c]);
        x_.sync_to_device();
        runs_[cur_].execute();
        if (length_ + 2 <= max_length_) prepare(1 - cur_, length_ + 1);
        runs_[cur_].wait();
        ++length_;
        dirty_ = std::max(dirty_, length_);
        cur_ = 1 - cur_;
        head(hidden, logits);
    }

    void prefill(const float* rows, int count, float* hidden, float* logits) override {
        if (count <= 0) throw std::invalid_argument("qwen3_tts: empty prompt");
        if (!mm_ || count < mm_->min_rows()) {
            for (int i = 0; i < count; ++i) step(rows + (size_t)i * d_.D, hidden, logits);
            return;
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (length_ + count > max_length_) throw std::runtime_error("qwen3_tts: the prompt does not fit the talker's context");
        const double t0 = now_ms();
        prompt(rows, count);
        const double t1 = now_ms();
        head(hidden, logits);
        if (prof_)
            std::fprintf(stderr, "[qwen3_tts prefill] %d rows: %.1f ms = products %.1f + attention %.1f (%s) + host rest %.1f + cache %.1f + head %.1f\n",
                         count, now_ms() - t0, prof_mm_, prof_att_, prof_npu_att_ ? "npu" : "host",
                         t1 - t0 - prof_mm_ - prof_att_ - prof_kv_, prof_kv_, now_ms() - t1);
    }

private:
    struct norms {
        std::vector<float> input, post, q, k;
    };

    void load(const mapped_safetensors& model, const mapped_safetensors& q41) {
        const uint32_t L = d_.layers;
        const size_t kv_elems = (size_t)max_length_ * 2 * d_.DK;
        proj_.reserve(L);
        for (uint32_t l = 0; l < L; ++l) {
            proj_.push_back(layer_[0].create_bo_buffer<u8>(lay_.total));
            rms_.push_back(layer_[0].create_bo_buffer<bf16>(2 * d_.D));
            kv_.push_back(layer_[0].create_bo_buffer<bf16>(kv_elems));
            for (int n = 0; n < 2; ++n) rope_rms_[n].push_back(layer_[0].create_bo_buffer<bf16>(3 * d_.DH));
        }
        x_ = layer_[0].create_bo_buffer<bf16>(d_.D);
        final_rms_ = layer_[0].create_bo_buffer<bf16>(d_.D);
        head_w_ = layer_[0].create_bo_buffer<u8>(seq_.head.bytes());
        logits_ = layer_[0].create_bo_buffer<bf16>(d_.vocab_padded);

        auto quantized = [&](const std::string& name, bool is_q41) -> const mapped_tensor& {
            const mapped_safetensors& file = is_q41 ? q41 : model;
            if (!file.has(name)) throw std::runtime_error("qwen3_tts: " + name + " missing (" + (is_q41 ? "npu_q41.q4nx" : "model.q4nx") + ")");
            return file.get(name);
        };
        auto bf16_vector = [&](const std::string& name, size_t n) {
            const mapped_tensor& t = model.get(name);
            if (t.dtype != "BF16" || t.bytes != n * 2) throw std::runtime_error("qwen3_tts: " + name + " has an unexpected shape");
            return (const uint16_t*)t.data;
        };
        host_norms_.resize(L);
        for (uint32_t l = 0; l < L; ++l) {
            const std::string p = "model.layers." + std::to_string(l) + ".";
            uint8_t* w = proj_[l].data();
            auto put = [&](const mixed_weight& mw, const std::string& name) {
                pack_units(w + mw.offset, quantized(p + name, mw.q41), mw.q41, (int)(mw.rows / ROW_BLOCK));
            };
            put(lay_.k, "self_attn.k_proj.weight");
            put(lay_.v, "self_attn.v_proj.weight");
            put(lay_.q, "self_attn.q_proj.weight");
            put(lay_.o, "self_attn.o_proj.weight");
            put(lay_.down, "mlp.down_proj.weight");
            // up and gate interleaved, 512 rows of each in turn (Q4_1 units carry no padding, so a slice keeps its size)
            const mapped_tensor& up = quantized(p + "mlp.up_proj.weight", true);
            const mapped_tensor& gate = quantized(p + "mlp.gate_proj.weight", true);
            const uint32_t slice = 512, slices = d_.I / slice;
            const size_t slice_bytes = lay_.up.bytes() / slices;
            uint8_t* dst = w + lay_.up.offset;
            for (uint32_t s = 0; s < slices; ++s) {
                pack_units(dst, row_slice(up, (size_t)s * slice, slice), true, (int)(slice / ROW_BLOCK));
                dst += slice_bytes;
                pack_units(dst, row_slice(gate, (size_t)s * slice, slice), true, (int)(slice / ROW_BLOCK));
                dst += slice_bytes;
            }
            proj_[l].sync_to_device();

            const uint16_t* in_norm = bf16_vector(p + "input_layernorm.weight", d_.D);
            const uint16_t* post_norm = bf16_vector(p + "post_attention_layernorm.weight", d_.D);
            const uint16_t* q_norm = bf16_vector(p + "self_attn.q_norm.weight", d_.DH);
            const uint16_t* k_norm = bf16_vector(p + "self_attn.k_norm.weight", d_.DH);
            std::memcpy((void*)rms_[l].data(), in_norm, d_.D * 2);
            std::memcpy((uint16_t*)rms_[l].data() + d_.D, post_norm, d_.D * 2);
            rms_[l].sync_to_device();
            for (int n = 0; n < 2; ++n) {
                uint16_t* r = (uint16_t*)rope_rms_[n][l].data();
                std::memset(r, 0, d_.DH * 2);
                std::memcpy(r + d_.DH, q_norm, d_.DH * 2);
                std::memcpy(r + 2 * d_.DH, k_norm, d_.DH * 2);
                rope_rms_[n][l].sync_to_device();
            }
            std::memset(kv_[l].data(), 0, kv_elems * 2);
            kv_[l].sync_to_device();
            host_norms_[l] = {widen(in_norm, d_.D), widen(post_norm, d_.D), widen(q_norm, d_.DH), widen(k_norm, d_.DH)};
        }
        const uint16_t* final_norm = bf16_vector("model.norm.weight", d_.D);
        std::memcpy((void*)final_rms_.data(), final_norm, d_.D * 2);
        final_rms_.sync_to_device();
        final_norm_ = widen(final_norm, d_.D);
        pack_units(head_w_.data(), quantized("lm_head.weight", false), false, (int)(d_.vocab_padded / ROW_BLOCK));
        head_w_.sync_to_device();
    }

    static std::vector<float> widen(const uint16_t* v, size_t n) {
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = bf16f(v[i]);
        return out;
    }

    void start_prefill(npu_xclbin_manager* npu, const talker_options& o) {
        if (const char* e = std::getenv("QWEN3_TTS_CPU_PREFILL"); e && std::atoi(e) != 0) {
            header_print("FLM", "qwen3_tts: talker prompt prefill by decode steps (QWEN3_TTS_CPU_PREFILL)");
            return;
        }
        const std::filesystem::path dir(o.xclbin_dir);
        if (!std::filesystem::exists(dir / "prefill.xclbin")) {
            header_print("FLM", "qwen3_tts: prefill.xclbin not found, talker prompt prefill by decode steps");
            return;
        }
        npu_app_manager* mgr = npu->register_xclbin((dir / "prefill.xclbin").string());
        std::unique_ptr<qwen3_asr_launch::switches> sw;
        std::string why;
        if (const char* e = std::getenv("QWEN3_TTS_CPU_ATTENTION"); e && std::atoi(e) != 0)
            header_print("FLM", "qwen3_tts: talker prompt attention on the host (QWEN3_TTS_CPU_ATTENTION)");
        else if (!(sw = qwen3_asr_launch::load(mgr, (dir / "r2t2.switches").string(), why)))
            header_print("FLM", "qwen3_tts: control-packet switches off (" << why << "), talker prompt attention on the host");
        qwen3_asr_prefill_npu::layout l;
        l.D = (int)d_.D;
        l.DQ = (int)d_.DQ;
        l.DK = (int)d_.DK;
        l.I = (int)d_.I;
        l.k = lay_.k.offset;
        l.v = lay_.v.offset;
        l.q = lay_.q.offset;
        l.o = lay_.o.offset;
        l.up = lay_.up.offset;
        l.down = lay_.down.offset;
        mm_ = std::make_unique<qwen3_asr_prefill_npu>(mgr, l, proj_, nullptr, &mm_mu_, std::move(sw));
    }

    kv_row_layout kv_layout() const {
        kv_row_layout k;
        k.DK = d_.DK;
        k.DV = d_.DK;
        k.striped = true;
        k.k47 = seq_.K47;
        k.v03 = seq_.V03;
        k.v47 = seq_.V47;
        return k;
    }

    void sync_kv_rows(int from, int to, bool to_device) {
        if (to <= from) return;
        const kv_row_layout k = kv_layout();
        const size_t bytes = (size_t)(to - from) * k.stride() * sizeof(bf16);
        for (auto& kv : kv_)
            for (size_t plane : {size_t(0), k.k47, k.v03, k.v47}) {
                const size_t at = (plane + (size_t)from * k.stride()) * sizeof(bf16);
                if (to_device) kv.sync_range_to_device_exact(at, bytes);
                else kv.sync_range_from_device_exact(at, bytes);
            }
    }

    /// after reset(): rows [from, dirty) still hold the last request's K/V, which the decode attention partly reads
    void zero_stale_rows(int from) {
        if (!zero_pending_) return;
        zero_pending_ = false;
        if (dirty_ > from) {
            const kv_row_layout k = kv_layout();
            for (auto& kv : kv_)
                for (size_t plane : {size_t(0), k.k47, k.v03, k.v47})
                    std::memset((uint16_t*)kv.data() + plane + (size_t)from * k.stride(), 0,
                                (size_t)(dirty_ - from) * k.stride() * sizeof(bf16));
            sync_kv_rows(from, dirty_, true);
        }
        dirty_ = from;
    }

    /// the runlist for the row at position pos: RTPs + every layer, and that position's rope rows
    void prepare(int n, int pos) {
        seq_.rtp(rtp_[n].seq(), (uint32_t)pos + 1);
        seq_.layer(layer_[n].seq(), (uint32_t)pos + 1);
        std::vector<float>& c = rope_cos_;
        std::vector<float>& s = rope_sin_;
        c.resize(d_.DH);
        s.resize(d_.DH);
        cpu::rope_table(pos, (int)d_.DH, d_.theta, c.data(), s.data());
        for (uint32_t l = 0; l < d_.layers; ++l) {
            uint16_t* r = (uint16_t*)rope_rms_[n][l].data();
            for (uint32_t j = 0; j < d_.DH / 2; ++j) {
                r[j] = to_bf16(c[j]);
                r[j + d_.DH / 2] = to_bf16(s[j]);
            }
            rope_rms_[n][l].sync_range_to_device_exact(0, d_.DH * sizeof(bf16));
        }
        runs_[n].reset();
        runs_[n].add(rtp_[n].create_run());
        for (uint32_t l = 0; l < d_.layers; ++l) runs_[n].add(layer_[n].create_run(x_, proj_[l], rms_[l], rope_rms_[n][l], kv_[l]));
        prepared_[n] = pos;
    }

    /// x holds the last row's residual: the codec head on the NPU, the final norm on the host meanwhile
    void head(float* hidden, float* logits) {
        head_run_.start();
        x_.sync_from_device();
        const uint16_t* x = (const uint16_t*)x_.data();
        std::vector<float>& h = head_row_;
        h.resize(d_.D);
        for (uint32_t c = 0; c < d_.D; ++c) h[c] = bf16f(x[c]);
        cpu::rms_norm(h.data(), final_norm_.data(), (int)d_.D, d_.eps, hidden);
        head_run_.wait();
        logits_.sync_from_device();
        const uint16_t* y = (const uint16_t*)logits_.data();
        for (uint32_t i = 0; i < d_.vocab; ++i) logits[i] = bf16f(y[i]);
    }

    /// The prompt: the products on prefill.xclbin, the rest of each layer on the host (residual kept in bf16 values like the
    /// decode layer's). Then its K/V rows go into the decode cache and its last row into x.
    void prompt(const float* rows, int n) {
        const int D = (int)d_.D, DH = (int)d_.DH;
        const int DQ = (int)d_.DQ, DK = (int)d_.DK;
        const int pos0 = length_;
        const kv_row_layout kl = kv_layout();
        std::vector<std::vector<uint16_t>>& kc = k_rows_;
        std::vector<std::vector<uint16_t>>& vc = v_rows_;
        kc.resize(d_.layers);
        vc.resize(d_.layers);
        if (pos0 > 0) sync_kv_rows(0, pos0, false);
        for (uint32_t l = 0; l < d_.layers; ++l) {
            if (kc[l].size() < (size_t)(pos0 + n) * DK) {
                kc[l].resize((size_t)(pos0 + n) * DK);
                vc[l].resize((size_t)(pos0 + n) * DK);
            }
            if (pos0 > 0) kv_rows_copy(kv_[l].data(), kl, 0, pos0, (bf16*)kc[l].data(), (bf16*)vc[l].data(), true);
        }
        std::vector<float> h((size_t)n * D), x((size_t)n * D), q((size_t)n * DQ), att((size_t)n * DQ);
        std::vector<float> cos_t((size_t)n * DH), sin_t((size_t)n * DH);
        for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_round(rows[i]);
        for (int t = 0; t < n; ++t) cpu::rope_table(pos0 + t, DH, d_.theta, &cos_t[(size_t)t * DH], &sin_t[(size_t)t * DH]);
        const int threads = threads_;
#pragma omp parallel for num_threads(threads)
        for (int t = 0; t < n; ++t)
            cpu::rms_norm(&h[(size_t)t * D], host_norms_[0].input.data(), D, d_.eps, &x[(size_t)t * D]);

        prof_mm_ = prof_att_ = prof_kv_ = 0;
        double t = now_ms();
        auto lap = [&](double& sum) {
            const double now = now_ms();
            sum += now - t;
            t = now;
        };
        for (uint32_t l = 0; l < d_.layers; ++l) {
            const norms& w = host_norms_[l];
            const float* next = l + 1 < d_.layers ? host_norms_[l + 1].input.data() : nullptr;
            uint16_t* K = kc[l].data();
            uint16_t* V = vc[l].data();
            mm_->qkv((int)l, x.data(), n, [&](const uint16_t* y, int r0, int count) {
                qkv_rows(w, y, r0, count, pos0, q.data(), cos_t.data(), sin_t.data(), K, V);
            });
            lap(prof_mm_);
            prof_npu_att_ = mm_->attention((int)l, q.data(), pos0, n, K, V, att.data());
            if (!prof_npu_att_) attention(q.data(), K, V, pos0, n, att.data());
            lap(prof_att_);
            auto residual = [&](const float* norm) {
                return [&, norm](const uint16_t* y, int r0, int count) { residual_rows(y, r0, count, norm, h.data(), x.data()); };
            };
            mm_->o((int)l, att.data(), n, residual(w.post.data()));
            mm_->mlp((int)l, x.data(), n, residual(next));
            lap(prof_mm_);
        }

        for (uint32_t l = 0; l < d_.layers; ++l)
            kv_rows_copy(kv_[l].data(), kl, pos0, n, (bf16*)kc[l].data() + (size_t)pos0 * DK, (bf16*)vc[l].data() + (size_t)pos0 * DK,
                         false);
        sync_kv_rows(pos0, pos0 + n, true);
        zero_stale_rows(pos0 + n);
        lap(prof_kv_);
        length_ = pos0 + n;
        dirty_ = std::max(dirty_, length_);
        uint16_t* xb = (uint16_t*)x_.data();
        const float* last = &h[(size_t)(n - 1) * D];
        for (int c = 0; c < D; ++c) xb[c] = to_bf16(last[c]);
        x_.sync_to_device();
    }

    /// rows [r0, r0 + count) of the [k | v | q] products: q and k per-head norm + RoPE, the bf16 cache rows of k and v
    void qkv_rows(const norms& w, const uint16_t* y, int r0, int count, int pos0, float* q, const float* cos_t, const float* sin_t,
                  uint16_t* K, uint16_t* V) const {
        const int DH = (int)d_.DH, H = (int)d_.H, KVH = (int)d_.KVH, DQ = (int)d_.DQ, DK = (int)d_.DK;
#pragma omp parallel for num_threads(threads_)
        for (int r = 0; r < count; ++r) {
            const int t = r0 + r;
            const uint16_t* yr = y + (size_t)r * (2 * DK + DQ);
            float* qt = q + (size_t)t * DQ;
            for (int i = 0; i < DQ; ++i) qt[i] = bf16f(yr[2 * DK + i]);
            for (int hd = 0; hd < H; ++hd) {
                cpu::rms_norm(qt + hd * DH, w.q.data(), DH, d_.eps, qt + hd * DH);
                cpu::rope(qt + hd * DH, DH, cos_t + (size_t)t * DH, sin_t + (size_t)t * DH);
            }
            float kt[1024];
            for (int i = 0; i < DK; ++i) kt[i] = bf16f(yr[i]);
            for (int hd = 0; hd < KVH; ++hd) {
                cpu::rms_norm(kt + hd * DH, w.k.data(), DH, d_.eps, kt + hd * DH);
                cpu::rope(kt + hd * DH, DH, cos_t + (size_t)t * DH, sin_t + (size_t)t * DH);
            }
            uint16_t* krow = K + (size_t)(pos0 + t) * DK;
            uint16_t* vrow = V + (size_t)(pos0 + t) * DK;
            for (int i = 0; i < DK; ++i) {
                krow[i] = to_bf16(kt[i]);
                vrow[i] = yr[DK + i];
            }
        }
    }

    /// h = bf16(h + y) for rows [r0, r0 + count), then x = norm(h) (no norm: x is not needed)
    void residual_rows(const uint16_t* y, int r0, int count, const float* norm, float* h, float* x) const {
        const int D = (int)d_.D;
#pragma omp parallel for num_threads(threads_)
        for (int r = 0; r < count; ++r) {
            float* ht = h + (size_t)(r0 + r) * D;
            const uint16_t* yr = y + (size_t)r * D;
            for (int i = 0; i < D; ++i) ht[i] = bf16_round(ht[i] + bf16f(yr[i]));
            if (norm) cpu::rms_norm(ht, norm, D, d_.eps, x + (size_t)(r0 + r) * D);
        }
    }

    /// causal attention of n new rows on the host (fp32, bf16 cache), for prompts too short for the NPU's
    void attention(const float* q, const uint16_t* K, const uint16_t* V, int pos0, int n, float* att) {
        const int DH = (int)d_.DH, H = (int)d_.H, DQ = (int)d_.DQ, DK = (int)d_.DK, group = (int)(d_.H / d_.KVH);
        const int total = pos0 + n;
        const float scale = 1.0f / std::sqrt((float)DH);
        if (kf_.size() < (size_t)total * DK) {
            kf_.resize((size_t)total * DK);
            vf_.resize((size_t)total * DK);
        }
        if (scores_.size() < (size_t)threads_ * total) scores_.resize((size_t)threads_ * total);
        for (size_t i = 0; i < (size_t)total * DK; ++i) {
            kf_[i] = bf16f(K[i]);
            vf_[i] = bf16f(V[i]);
        }
#pragma omp parallel for num_threads(threads_)
        for (int task = 0; task < n * H; ++task) {
            const int t = task / H, hd = task % H, kv = hd / group, visible = pos0 + t + 1;
            const float* qh = q + (size_t)t * DQ + (size_t)hd * DH;
            float* sc = scores_.data() + (size_t)omp_get_thread_num() * total;
            float top = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < visible; ++j) {
                sc[j] = cpu::dot(qh, &kf_[(size_t)j * DK + (size_t)kv * DH], DH) * scale;
                top = std::max(top, sc[j]);
            }
            float sum = 0;
            for (int j = 0; j < visible; ++j) sum += (sc[j] = std::exp(sc[j] - top));
            float* out = att + (size_t)t * DQ + (size_t)hd * DH;
            std::fill(out, out + DH, 0.0f);
            for (int j = 0; j < visible; ++j) {
                const float p = sc[j] / sum;
                const float* vj = &vf_[(size_t)j * DK + (size_t)kv * DH];
                for (int c = 0; c < DH; ++c) out[c] += p * vj[c];
            }
        }
    }

    dims d_;
    layer_layout lay_;
    sequences seq_;
    int max_length_ = 0, threads_ = 1;
    npu_app_manager* mgr_ = nullptr;
    npu_app rtp_[2], layer_[2], head_;
    flm_rt::runlist runs_[2];
    flm_rt::run head_run_;
    std::vector<buffer<u8>> proj_;
    std::vector<buffer<bf16>> rms_, kv_, rope_rms_[2];
    buffer<bf16> x_, final_rms_, logits_;
    buffer<u8> head_w_;
    std::vector<norms> host_norms_;
    std::vector<float> final_norm_;
    std::mutex mu_, mm_mu_;
    std::unique_ptr<qwen3_asr_prefill_npu> mm_;
    std::vector<std::vector<uint16_t>> k_rows_, v_rows_;
    std::vector<float> kf_, vf_, scores_, rope_cos_, rope_sin_, head_row_;
    int length_ = 0, dirty_ = 0, cur_ = 0;
    int prepared_[2] = {-1, -1};
    bool zero_pending_ = true;
    const bool prof_ = std::getenv("QWEN3_TTS_PROF") != nullptr;
    bool prof_npu_att_ = false;
    double prof_mm_ = 0, prof_att_ = 0, prof_kv_ = 0;
};

}  // namespace

std::unique_ptr<talker_part> make_talker(npu_xclbin_manager* npu, const talker_options& options, const mapped_safetensors& model,
                                         const mapped_safetensors& q41, const nlohmann::json& c, std::string& why) {
    if (!npu) {
        why = "no NPU device";
        return nullptr;
    }
    if (npu->is_preemption_enabled()) {
        why = "preemption is on (the talker needs runlists)";
        return nullptr;
    }
    if (!std::filesystem::exists(std::filesystem::path(options.xclbin_dir) / "layer.xclbin")) {
        why = "layer.xclbin not found in " + options.xclbin_dir;
        return nullptr;
    }
    dims d;
    d.layers = c.at("num_hidden_layers").get<uint32_t>();
    d.D = c.at("hidden_size").get<uint32_t>();
    d.DH = c.at("head_dim").get<uint32_t>();
    d.H = c.at("num_attention_heads").get<uint32_t>();
    d.KVH = c.at("num_key_value_heads").get<uint32_t>();
    d.I = c.at("intermediate_size").get<uint32_t>();
    d.vocab = c.at("vocab_size").get<uint32_t>();
    d.eps = c.at("rms_norm_eps").get<float>();
    d.theta = c.at("rope_theta").get<double>();
    d.DQ = d.H * d.DH;
    d.DK = d.KVH * d.DH;
    d.vocab_padded = (d.vocab + d.D - 1) / d.D * d.D;
    if (d.D != 2048 || d.DH != 128 || d.KVH != 8 || d.H != 16 || d.I != 6144) {
        why = "the talker shape is not the one layer.xclbin is built for";
        return nullptr;
    }
    int max_length = options.max_length;
    int p2 = 1;
    while (p2 < max_length) p2 *= 2;
    talker_options o = options;
    o.max_length = p2;
    return std::make_unique<npu_talker>(npu, o, model, q41, d);
}

}  // namespace qwen3_tts::npu
