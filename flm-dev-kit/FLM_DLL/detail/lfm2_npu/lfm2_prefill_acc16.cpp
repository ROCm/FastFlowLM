// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "lfm2_prefill_acc16.hpp"
#include <filesystem>
#include <sstream>
#include "lfm2_acc16.hpp"
#include "lfm2_cpu_functions.hpp"

namespace lfm2_acc16 {
namespace {

/// [offset, offset + nbytes) of b to / from the device, page-aligned and split across threads
/// (as muse_glimmer_acc16.cpp does it)
void sync_part(bytes& b, size_t offset, size_t nbytes, bool to_device) {
#if defined(FLM_USE_HRX)
    constexpr bool split = false;
#else
    constexpr bool split = true;
#endif
    constexpr size_t PAGE = 4096, PIECE = 1u << 20;
    const size_t start = offset & ~(PAGE - 1);
    const size_t end = std::min(b.size(), (offset + nbytes + PAGE - 1) & ~(PAGE - 1));
    const size_t len = end - start;
    const size_t n = split ? std::min<size_t>(16, (len + PIECE - 1) / PIECE) : 1;
    const size_t step = (len / n + PAGE - 1) / PAGE * PAGE;
    prefill_pool().run((int64_t)n, [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; i++) {
            const size_t o = start + (size_t)i * step;
            if (o >= end) continue;
            const size_t s = n == 1 ? len : std::min(step, end - o);
            if (to_device) b.sync_range_to_device_exact(o, s);
            else b.sync_range_from_device_exact(o, s);
        }
    });
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

/// 16 values whose low halves are zero, as bf16
void store_bf16(bf16* dst, __m512i bits) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm512_cvtepi32_epi16(_mm512_srli_epi32(bits, 16)));
}

__m512 load_bf16(const bf16* src) {
    return _mm512_castsi512_ps(bf16_bits(src));
}

/// \brief One row: res += add, then x = w * res / rms(res), packed into an x operand row.
/// \note `add` and `w` may be null.
void add_norm_row(bf16* res, const bf16* add, const bf16* w, uint32_t D, uint8_t* x_out) {
    __m512 sum = _mm512_setzero_ps();
    for (uint32_t j = 0; j < D; j += 16) {
        __m512 v = load_bf16(res + j);
        if (add) {
            const __m512i bits = truncate_to_bf16(_mm512_add_ps(v, load_bf16(add + j)));
            store_bf16(res + j, bits);
            v = _mm512_castsi512_ps(bits);
        }
        sum = _mm512_fmadd_ps(v, v, sum);
    }
    if (!w) return;
    const __m512 rms = _mm512_set1_ps(std::sqrt(_mm512_reduce_add_ps(sum) / (float)D + 1e-5f));
    for (uint32_t j = 0; j < D; j += 16) {
        const __m512 v = _mm512_div_ps(_mm512_mul_ps(load_bf16(w + j), load_bf16(res + j)), rms);
        pack_at(x_out, j / 16, truncate_to_bf16(v));
    }
}

/// Repacks row pairs [0, pairs) of `tensor` into the pairs dst_pair(p) of the matrix at `dst`.
template <typename F>
bool repack_tensor(const buffer<u8>& tensor, uint8_t* dst, size_t pairs, size_t slices, F&& dst_pair) {
    std::atomic<bool> ok{true};
    prefill_pool().run((int64_t)pairs, [&](int64_t p0, int64_t p1) {
        for (int64_t p = p0; p < p1; p++) {
            if (!repack_pair(tensor.data(), dst, (size_t)p, dst_pair((size_t)p), slices)) ok = false;
        }
    });
    return ok;
}

}  // namespace

bool available(const LM_Config& config) {
    const char* env = std::getenv("FLM_LFM2_ACC16");
    if (env && std::string(env) == "0") return false;
    const std::filesystem::path folder = std::filesystem::path(config.exec_path) / "xclbins" / config.model_name;
    return std::filesystem::exists(folder / "mm_acc16s.xclbin");
}

prefill_context::prefill_context(npu_xclbin_manager* npu, lfm2_desc* desc, const LM_Config& config, uint32_t MAX_L)
    : desc(desc), MAX_L(MAX_L) {
    const std::filesystem::path folder = std::filesystem::path(config.exec_path) / "xclbins" / config.model_name;
    mm_mgr = npu->register_xclbin((folder / "mm_acc16s.xclbin").string());
    mha_mgr = npu->register_xclbin((folder / "attn.xclbin").string());
    mha_engine = mha_mgr->create_app();
    mha_seq_gen = std::make_unique<MHA>(desc->mha_type, 8);

    const uint32_t D = desc->D, I = desc->intermediate_size;
    upgate_offset = q4k_bytes(D, desc->DQ);
    down_offset = upgate_offset + q4k_bytes(2 * (size_t)I, D);
    slot0_offset = down_offset + q4k_bytes(D, I);
    weights.resize(desc->num_hidden_layers);

    x = mm_mgr->create_bo_buffer<u8>(x_bytes(MAX_ROWS, D));
    hid = mm_mgr->create_bo_buffer<u8>(hid_bytes(MAX_ROWS, I));
    y = mm_mgr->create_bo_buffer<bf16>((size_t)MAX_ROWS * desc->get_slot0_out_dim());
    q = mha_mgr->create_bo_buffer<bf16>((size_t)MAX_ROWS * desc->DQ);
    mixer_out = mha_mgr->create_bo_buffer<bf16>((size_t)MAX_ROWS * desc->DQ);
    // zeros, written back now: a dirty line evicted later would overwrite what the array wrote
    for (bytes* b : {(bytes*)&x, (bytes*)&hid, (bytes*)&y, (bytes*)&q, (bytes*)&mixer_out}) {
        std::memset(b->data(), 0, b->size());
        b->sync_to_device();
    }
    residual.resize((size_t)MAX_ROWS * D);
    bx.resize((size_t)(MAX_ROWS + 2) * D);
}

void prefill_context::set_max_length(uint32_t MAX_L_) {
    MAX_L = MAX_L_;
    mha_begin = -1;     // MAX_L and the cache layout are part of the mha sequence
}

void prefill_context::set_kv_layout(size_t K03_, size_t K47_, size_t V03_, size_t V47_) {
    K03 = K03_;
    K47 = K47_;
    V03 = V03_;
    V47 = V47_;
    mha_begin = -1;
}

bool prefill_context::load_layer_weights(int layer, Q4NX& q4nx) {
    lfm2_layer_weight_def& names = *desc->weight_desc[layer];
    const uint32_t D = desc->D, I = desc->intermediate_size;
    const size_t slices = D / K_SLICE;
    const size_t slot0_rows = names.is_attn ? desc->DQ + desc->DK + desc->DV : desc->get_slot0_out_dim();

    buffer<u8>& w = weights[layer];
    w = mm_mgr->create_bo_buffer<u8>(slot0_offset + q4k_bytes(slot0_rows, D));

    auto load = [&](weight_desc_t& name) {
        buffer<u8> tensor;
        q4nx.load_weights(tensor, name.format_name(layer));
        return tensor;
    };
    auto same = [](size_t first) { return [first](size_t p) { return first + p; }; };
    // the GLU wants 512-row slabs [8 pairs of up | 8 pairs of gate]
    auto slab = [](size_t half) { return [half](size_t p) { return p / 8 * 16 + half * 8 + p % 8; }; };

    bool ok = true;
    if (names.is_attn) {
        const size_t qp = desc->DQ / PAIR_ROWS, kp = desc->DK / PAIR_ROWS, vp = desc->DV / PAIR_ROWS;
        uint8_t* slot0 = w.data() + slot0_offset;
        ok &= repack_tensor(load(names.attn_q), slot0, qp, slices, same(0));
        ok &= repack_tensor(load(names.attn_k), slot0, kp, slices, same(qp));
        ok &= repack_tensor(load(names.attn_v), slot0, vp, slices, same(qp + kp));
        ok &= repack_tensor(load(names.attn_output), w.data(), D / PAIR_ROWS, slices, same(0));
    }
    else {
        ok &= repack_tensor(load(names.conv_in), w.data() + slot0_offset, slot0_rows / PAIR_ROWS, slices, same(0));
        ok &= repack_tensor(load(names.conv_out), w.data(), D / PAIR_ROWS, slices, same(0));
    }
    ok &= repack_tensor(load(names.ffn_up), w.data() + upgate_offset, I / PAIR_ROWS, slices, slab(0));
    ok &= repack_tensor(load(names.ffn_gate), w.data() + upgate_offset, I / PAIR_ROWS, slices, slab(1));
    ok &= repack_tensor(load(names.ffn_down), w.data() + down_offset, D / PAIR_ROWS, I / K_SLICE, same(0));
    w.sync_to_device();
    return ok;
}

prefill_context::piece prefill_context::_cut(int pos0, int remaining) const {
    piece p;
    p.pos0 = pos0;
    p.off = pos0 % (int)ROUND_M;
    p.L = std::min(remaining, MAX_ROWS - p.off);
    p.R = (p.off + p.L + (int)ROUND_M - 1) / (int)ROUND_M * (int)ROUND_M;
    p.mha_off = pos0 % (int)mha_seq_gen->get_chunk_size();
    return p;
}

prefill_context::mm_apps& prefill_context::_apps(uint32_t R) {
    std::unique_ptr<mm_apps>& mm = by_rows[R];
    if (mm) return *mm;
    mm = std::make_unique<mm_apps>();
    const uint32_t D = desc->D, DQ = desc->DQ, I = desc->intermediate_size;
    mm->qkv = mm_mgr->create_app();
    mm->conv_in = mm_mgr->create_app();
    mm->out = mm_mgr->create_app();
    mm->upgate = mm_mgr->create_app();
    mm->down = mm_mgr->create_app();
    gen_mm(mm->qkv.seq(), R, D, DQ + desc->DK + desc->DV, slot0_offset, 0);
    gen_mm(mm->conv_in.seq(), R, D, desc->get_slot0_out_dim(), slot0_offset, 0);
    gen_mm(mm->out.seq(), R, DQ, D, 0, 0);
    gen_mm(mm->upgate.seq(), R, D, 2 * I, upgate_offset, 5);
    gen_mm(mm->down.seq(), R, I, D, down_offset, 0, true);
    return *mm;
}

void prefill_context::_sync_x(const piece& p) {
    const size_t first = p.off / 8 * 8, end = (p.off + p.L + 7) / 8 * 8;
    sync_part(x, x_bytes(first, desc->D), x_bytes(end - first, desc->D), true);
    _tick(SYNC);
}

void prefill_context::_sync_y(const piece& p, uint32_t Dout) {
    sync_part(y, (size_t)p.off * Dout * sizeof(bf16), (size_t)p.L * Dout * sizeof(bf16), false);
    _tick(SYNC);
}

void prefill_context::_add_norm(const piece& p, bool add, const bf16* w) {
    const uint32_t D = desc->D;
    prefill_pool().run(p.L, [&](int64_t l0, int64_t l1) {
        for (int64_t l = l0; l < l1; l++) {
            const size_t row = (size_t)(p.off + l);
            add_norm_row(residual.data() + (size_t)l * D, add ? y.data() + row * D : nullptr, w, D,
                         x_row(x.data(), row, D));
        }
    });
    _tick(NORM);
    if (w) _sync_x(p);
}

void prefill_context::_attention(int layer, const piece& p, mm_apps& mm, buffer<bf16>& rope_rms,
                                 buffer<bf16>& kv_cache) {
    const uint32_t DQ = desc->DQ, DK = desc->DK, DV = desc->DV, DH = desc->DH;
    const uint32_t Dqkv = DQ + DK + DV;
    mm.qkv(y, x, weights[layer]);
    _tick(QKV);
    _sync_y(p, Dqkv);

    // q: rms norm + rope into the queries; k, v: the same (v as it is) into the kv cache
    buffer<bf16> q_norm(rope_rms.data() + desc->get_q_norm_element_offset(), DH);
    buffer<bf16> k_norm(rope_rms.data() + desc->get_k_norm_element_offset(), DH);
    bf16* kv = kv_cache.data();
    prefill_pool().run(p.L, [&](int64_t l0, int64_t l1) {
        std::vector<bf16> k(DK);
        for (int64_t l = l0; l < l1; l++) {
            const bf16* row = y.data() + (size_t)(p.off + l) * Dqkv;
            const size_t pos = (size_t)(p.pos0 + l);

            buffer<bf16> q_row(q.data() + (size_t)(p.mha_off + l) * DQ, DQ);
            std::memcpy(q_row.data(), row, DQ * sizeof(bf16));
            lfm2_cpu_func::_rope_rms(q_row, (int)pos, q_norm, DH, desc->inv_freq);

            std::memcpy(k.data(), row + DQ, DK * sizeof(bf16));
            buffer<bf16> k_row(k.data(), DK);
            lfm2_cpu_func::_rope_rms(k_row, (int)pos, k_norm, DH, desc->inv_freq);

            // the cache keeps each row as two halves, one per core pair
            const bf16* v = row + DQ + DK;
            std::memcpy(kv + K03 + pos * (DK / 2), k.data(), DK / 2 * sizeof(bf16));
            std::memcpy(kv + K47 + pos * (DK / 2), k.data() + DK / 2, DK / 2 * sizeof(bf16));
            std::memcpy(kv + V03 + pos * (DV / 2), v, DV / 2 * sizeof(bf16));
            std::memcpy(kv + V47 + pos * (DV / 2), v + DV / 2, DV / 2 * sizeof(bf16));
        }
    });
    for (const size_t band : {K03, K47, V03, V47}) {
        kv_cache.sync_range_to_device_exact((band + (size_t)p.pos0 * (DK / 2)) * sizeof(bf16),
                                            (size_t)p.L * (DK / 2) * sizeof(bf16));
    }
    sync_part(q, (size_t)p.mha_off * DQ * sizeof(bf16), (size_t)p.L * DQ * sizeof(bf16), true);
    _tick(ROPE_KV);

    const int begin = p.pos0 - p.mha_off;
    const int end = begin + (p.mha_off + p.L + MHA_ROWS - 1) / MHA_ROWS * MHA_ROWS;
    if (begin != mha_begin || end != mha_end) {
        mha_seq_gen->generate_mha_sequence(mha_engine.seq(), begin, end, MAX_L, false);
        mha_begin = begin;
        mha_end = end;
    }
    mha_engine(mixer_out, q, kv_cache);
    _tick(ATTN);
    sync_part(mixer_out, (size_t)p.mha_off * DQ * sizeof(bf16), (size_t)p.L * DQ * sizeof(bf16), false);
    prefill_pool().run(p.L, [&](int64_t l0, int64_t l1) {
        for (int64_t l = l0; l < l1; l++) {
            pack_row(x_row(x.data(), (size_t)(p.off + l), DQ), mixer_out.data() + (size_t)(p.mha_off + l) * DQ, DQ);
        }
    });
    _sync_x(p);
}

void prefill_context::_convolution(int layer, const piece& p, mm_apps& mm, buffer<bf16>& kernel,
                                   buffer<bf16>& conv_cache) {
    const uint32_t D = desc->D;
    mm.conv_in(y, x, weights[layer]);       // rows of [b | c | x]
    _tick(CONV_IN);
    _sync_y(p, 3 * D);

    // the two rows before the piece; token t lives in slot t % 2, as in the decode sequence
    conv_cache.sync_from_device();
    std::memcpy(bx.data(), conv_cache.data() + (size_t)(p.pos0 % 2) * D, D * sizeof(bf16));
    std::memcpy(bx.data() + D, conv_cache.data() + (size_t)((p.pos0 + 1) % 2) * D, D * sizeof(bf16));

    prefill_pool().run(p.L, [&](int64_t l0, int64_t l1) {
        for (int64_t l = l0; l < l1; l++) {
            const bf16* row = y.data() + (size_t)(p.off + l) * 3 * D;
            bf16* out = bx.data() + (size_t)(l + 2) * D;
            for (uint32_t j = 0; j < D; j += 16) {
                const __m512 b_x = _mm512_mul_ps(load_bf16(row + j), load_bf16(row + 2 * D + j));
                store_bf16(out + j, truncate_to_bf16(b_x));
            }
        }
    });
    // c * conv1d(b * x), kernel row 0 is the oldest tap
    prefill_pool().run(p.L, [&](int64_t l0, int64_t l1) {
        for (int64_t l = l0; l < l1; l++) {
            const bf16* c = y.data() + (size_t)(p.off + l) * 3 * D + D;
            const bf16* tap = bx.data() + (size_t)l * D;
            uint8_t* x_out = x_row(x.data(), (size_t)(p.off + l), D);
            for (uint32_t j = 0; j < D; j += 16) {
                __m512 conv = _mm512_mul_ps(load_bf16(kernel.data() + j), load_bf16(tap + j));
                conv = _mm512_fmadd_ps(load_bf16(kernel.data() + D + j), load_bf16(tap + D + j), conv);
                conv = _mm512_fmadd_ps(load_bf16(kernel.data() + 2 * D + j), load_bf16(tap + 2 * D + j), conv);
                conv = _mm512_castsi512_ps(truncate_to_bf16(conv));
                pack_at(x_out, j / 16, truncate_to_bf16(_mm512_mul_ps(load_bf16(c + j), conv)));
            }
        }
    });

    // keep the last two rows for the next call
    const int t_end = p.pos0 + p.L;
    std::memcpy(conv_cache.data() + (size_t)(t_end % 2) * D, bx.data() + (size_t)p.L * D, D * sizeof(bf16));
    std::memcpy(conv_cache.data() + (size_t)((t_end + 1) % 2) * D, bx.data() + (size_t)(p.L + 1) * D, D * sizeof(bf16));
    conv_cache.sync_to_device();
    _tick(CONV);
    _sync_x(p);
}

void prefill_context::prefill(const std::vector<int>& ids, int L_begin, const lfm2_embedding& embedding,
                              std::vector<buffer<bf16>>& rms_weights, std::vector<buffer<bf16>>& rope_rms_weights,
                              std::vector<buffer<bf16>>& kv_caches, buffer<bf16>& x_last) {
    const uint32_t D = desc->D, layers = desc->num_hidden_layers;
    std::fill(std::begin(spent_us), std::end(spent_us), 0.0);
    last_tick = time_utils::now();
    embedding.prefetch(ids);

    int L_last = 0;
    for (int done = 0; done < (int)ids.size(); done += L_last) {
        const piece p = _cut(L_begin + done, (int)ids.size() - done);
        L_last = p.L;
        mm_apps& mm = _apps(p.R);

        prefill_pool().run(p.L, [&](int64_t l0, int64_t l1) {
            for (int64_t l = l0; l < l1; l++) {
                buffer<bf16> row(residual.data() + (size_t)l * D, D);
                embedding.forward(ids[done + l], row);
            }
        });
        _tick(EMBED);
        _add_norm(p, false, rms_weights[0].data());

        for (uint32_t i = 0; i < layers; i++) {
            if (desc->is_attn_layer(i)) _attention(i, p, mm, rope_rms_weights[i], kv_caches[i]);
            else _convolution(i, p, mm, rope_rms_weights[i], kv_caches[i]);
            mm.out(y, x, weights[i]);
            _tick(OUT_PROJ);
            _sync_y(p, D);
            _add_norm(p, true, rms_weights[i].data() + D);      // the post-mixer norm

            mm.upgate(hid, x, weights[i]);
            _tick(UPGATE);
            mm.down(y, hid, weights[i]);
            _tick(DOWN);
            _sync_y(p, D);
            _add_norm(p, true, i + 1 < layers ? rms_weights[i + 1].data() : nullptr);
        }
    }
    std::memcpy(x_last.data(), residual.data() + (size_t)(L_last - 1) * D, D * sizeof(bf16));

    if (std::getenv("FLM_LFM2_PROFILE")) {
        static const char* names[PARTS] = {"embed", "add+norm", "qkv", "rope+kv", "attn", "conv_in", "conv1d",
                                           "out", "up*gate", "down", "sync"};
        std::ostringstream line;
        double total = 0;
        for (int i = 0; i < PARTS; i++) {
            line << names[i] << " " << spent_us[i] / 1000.0 << " | ";
            total += spent_us[i];
        }
        header_print("prefill", ids.size() << " tokens, ms: " << line.str() << "total " << total / 1000.0);
    }
}

void prefill_context::_tick(part what) {
    const time_utils::time_point now = time_utils::now();
    spent_us[what] += time_utils::duration_us(last_tick, now).first;
    last_tick = now;
}

}  // namespace lfm2_acc16
