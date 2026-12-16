// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file layer_check.hpp
/// \brief One decoder layer on the NPU against a CPU reference (fp64 math, bf16 rounding where
///        the layer stores bf16), with random 1-bit weights and a random K/V cache.
/// \note  Test code only. --dump writes the NPU outputs so two builds (KV=bf16 and bfp16) can
///        be compared byte for byte.
#pragma once

#include "probe_sequence.hpp"
#include "bonsai_bfp16.hpp"
#include "hunyuan_bfp16.hpp"
#include "npu_utils/npu_utils.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace layer_check {

inline double bf16_value(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t bf16_rne_bits(double v) {
    float f = (float)v;
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}

inline double rb(double v) { return bf16_value(bf16_rne_bits(v)); }

inline uint16_t bits_of(bf16 v) {
    uint16_t b;
    std::memcpy(&b, &v, 2);
    return b;
}

inline bf16 from_bits(uint16_t b) {
    bf16 v;
    std::memcpy(&v, &b, 2);
    return v;
}

/// a random fp16 scale, |d| log-uniform in [lo, hi], random sign
inline uint16_t random_fp16(std::mt19937& rng, double lo, double hi) {
    std::uniform_real_distribution<double> u(std::log(lo), std::log(hi));
    int e;
    double f = std::frexp(std::exp(u(rng)), &e);
    int mant = (int)std::nearbyint(std::ldexp(f, 11)) - 1024;
    int ef = e - 1 + 15;
    if (mant == 1024) { mant = 0; ef += 1; }
    uint16_t h = (uint16_t)((ef << 10) | mant);
    if (rng() & 1) h |= 0x8000;
    return h;
}

inline double fp16_value(uint16_t h) {
    const int e = (h >> 10) & 31;
    const int mant = h & 1023;
    const double sign = (h & 0x8000) ? -1.0 : 1.0;
    if (e == 0) return sign * std::ldexp((double)mant, -24);
    return sign * std::ldexp(1024.0 + mant, e - 25);
}

/// a 1-bit matrix: row-major sign bits (1 = +d) and one fp16 d per 128 columns of a row
struct q1_matrix {
    uint32_t rows = 0, cols = 0;
    std::vector<uint64_t> bits;
    std::vector<uint16_t> d16;

    void make(uint32_t r, uint32_t c, std::mt19937_64& rng, std::mt19937& rng32, double lo, double hi) {
        rows = r;
        cols = c;
        bits.resize((size_t)r * c / 64);
        for (auto& w : bits) w = rng();
        d16.resize((size_t)r * c / 128);
        for (auto& d : d16) d = random_fp16(rng32, lo, hi);
    }

    bool sign(size_t row, size_t col) const {
        const size_t i = row * cols + col;
        return (bits[i / 64] >> (i % 64)) & 1;
    }

    /// y = W x in fp64, then bf16 RNE (the kernel's result up to the last rounding)
    std::vector<double> matvec(const std::vector<double>& x) const {
        std::vector<double> y(rows);
        #pragma omp parallel for
        for (int64_t r = 0; r < (int64_t)rows; r++) {
            double acc = 0.0;
            for (uint32_t g = 0; g < cols / 128; g++) {
                double part = 0.0;
                for (uint32_t c = 0; c < 128; c++) {
                    const double v = x[g * 128 + c];
                    part += sign(r, g * 128 + c) ? v : -v;
                }
                acc += part * fp16_value(d16[(size_t)r * (cols / 128) + g]);
            }
            y[r] = rb(acc);
        }
        return y;
    }

    /// the kernel layout (kernels/model_spec.h q10_block_t, 32 x 256 blocks of 1152 B) in the
    /// engine's DDR order: row-block pairs interleaved by column block (reorder_cpy_blocks, 2)
    void pack(uint8_t* dst) const {
        const size_t row_blocks = rows / 32;
        const size_t col_blocks = cols / 256;
        std::vector<uint8_t> logical(row_blocks * col_blocks * 1152);
        #pragma omp parallel for
        for (int64_t rb_ = 0; rb_ < (int64_t)row_blocks; rb_++) {
            for (size_t cb = 0; cb < col_blocks; cb++) {
                uint8_t* blk = logical.data() + ((size_t)rb_ * col_blocks + cb) * 1152;
                uint16_t* scales = (uint16_t*)blk;
                for (int g = 0; g < 2; g++) {
                    for (int r = 0; r < 32; r++) {
                        scales[g * 32 + r] = d16[((size_t)rb_ * 32 + r) * (cols / 128) + cb * 2 + g];
                    }
                }
                uint32_t* words = (uint32_t*)(blk + 128);
                for (int p = 0; p < 32; p++) {
                    for (int g = 0; g < 2; g++) {
                        for (int q = 0; q < 4; q++) {
                            uint32_t word = 0;
                            for (int i = 0; i < 8; i++) {
                                for (int j = 0; j < 4; j++) {
                                    if (sign((size_t)rb_ * 32 + 8 * q + i, cb * 256 + 128 * g + 4 * p + j)) word |= 1u << (4 * i + j);
                                }
                            }
                            words[p * 8 + g * 4 + q] = word;
                        }
                    }
                }
            }
        }
        for (size_t r = 0; r < row_blocks; r += 2) {
            for (size_t c = 0; c < col_blocks; c++) {
                for (size_t i = 0; i < 2; i++) {
                    std::memcpy(dst, logical.data() + ((r + i) * col_blocks + c) * 1152, 1152);
                    dst += 1152;
                }
            }
        }
    }
};

inline std::vector<double> rms_norm(const std::vector<double>& x, const std::vector<double>& w) {
    double ss = 0.0;
    for (double v : x) ss += v * v;
    const double inv = 1.0 / std::sqrt(ss / x.size() + 1e-6);
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); i++) y[i] = rb(x[i] * inv * w[i]);
    return y;
}

/// q/k norm then RoPE (first half / second half pairs) of one head, as rope.cc does
inline void norm_rope_head(double* h, const std::vector<double>& w, const std::vector<double>& cs,
                           const std::vector<double>& sn, uint32_t DH) {
    std::vector<double> head(h, h + DH);
    head = rms_norm(head, w);
    for (uint32_t i = 0; i < DH / 2; i++) {
        const double a = head[i];
        const double b = head[i + DH / 2];
        h[i] = rb(a * cs[i] - b * sn[i]);
        h[i + DH / 2] = rb(a * sn[i] + b * cs[i]);
    }
}

inline double cosine(const std::vector<double>& a, const std::vector<double>& b) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); i++) {
        ab += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
    return ab / std::sqrt(aa * bb);
}

inline double rel_l2(const std::vector<double>& got, const std::vector<double>& ref) {
    double dd = 0, rr = 0;
    for (size_t i = 0; i < got.size(); i++) {
        dd += (got[i] - ref[i]) * (got[i] - ref[i]);
        rr += ref[i] * ref[i];
    }
    return std::sqrt(dd / rr);
}

/// mean (got - ref) and mean |got - ref|, in bf16 ulps of ref: a rounding bias has mean ~ -mean |.|
inline std::pair<double, double> ulp_bias(const std::vector<double>& got, const std::vector<double>& ref) {
    double sum = 0, sum_abs = 0;
    size_t n = 0;
    for (size_t i = 0; i < got.size(); i++) {
        if (ref[i] == 0.0) continue;
        int e;
        std::frexp(ref[i], &e);
        const double ulp = std::ldexp(1.0, e - 8);
        const double d = (got[i] - ref[i]) / ulp;
        sum += d;
        sum_abs += std::fabs(d);
        n++;
    }
    return {sum / n, sum_abs / n};
}

inline std::vector<double> minus(const std::vector<double>& a, const std::vector<double>& b) {
    std::vector<double> y(a.size());
    for (size_t i = 0; i < a.size(); i++) y[i] = a[i] - b[i];
    return y;
}

template <typename MGR>
void run(probe_sequence& seq, MGR* mgr, npu_xclbin_manager& npu, const std::vector<int>& contexts, uint32_t seed,
         int trials, const std::string& dump_path, double qk_w = 2.0, bool lm_first = false,
         bool attn_probe = false, bool pack_rne = true) {
    const probe_shape& s = seq.s;
    assert(seq.wk == 256 && seq.block_bytes == 1152);
    const uint32_t D = s.D, DH = s.DH, I = s.intermediate;
    const uint32_t NKV = s.num_kv_heads, NH = s.num_heads, G = NH / NKV;
    const uint32_t row = NKV / 2 * DH;   // elements of one cache row of one column (half the heads)

    std::ofstream dump;
    if (!dump_path.empty()) dump.open(dump_path, std::ios::binary);

    npu_app rtp_app = mgr->create_app();
    npu_app layer_app = mgr->create_app();
    buffer<bf16> xbuf = npu.create_bo_buffer<bf16>(D);
    buffer<u8> wbuf = npu.create_bo_buffer<u8>(seq.proj_bytes);
    buffer<bf16> rmsw = npu.create_bo_buffer<bf16>(2 * D);
    buffer<bf16> ropew = npu.create_bo_buffer<bf16>(3 * DH);
    buffer<bf16> kv = npu.create_bo_buffer<bf16>(seq.kv_buffer_size);

    // --lm-first: an lm_head run (zero weights) before every layer run, as after the previous token
    npu_app lm_head_app = mgr->create_app();
    buffer<bf16> lm_x = npu.create_bo_buffer<bf16>(D);
    buffer<u8> lm_w = npu.create_bo_buffer<u8>(lm_first ? seq.lm_head_bytes() : 64);
    buffer<bf16> lm_rms = npu.create_bo_buffer<bf16>(D);
    buffer<bf16> lm_logits = npu.create_bo_buffer<bf16>(s.vocab_padded);
    if (lm_first) {
        lm_x.memset(bf16(1.0f));
        lm_rms.memset(bf16(1.0f));
        lm_w.memset(0);
        lm_x.sync_to_device();
        lm_rms.sync_to_device();
        lm_w.sync_to_device();
        seq.gen_lm_head_seq(lm_head_app.seq());
    }

    for (int t = 0; t < trials; t++) {
        std::mt19937 rng(seed + 1000u * t);
        std::mt19937_64 rng64(seed + 1000u * t + 7);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::uniform_real_distribution<double> ud(0.0, 1.0);

        // weights: d log-uniform in [0.01, 0.03] keeps every activation near 1
        q1_matrix upgate, down, qkv, o;
        upgate.make(2 * I, D, rng64, rng, 0.01, 0.03);
        down.make(D, I, rng64, rng, 0.01, 0.03);
        qkv.make(2 * NKV * DH + NH * DH, D, rng64, rng, 0.01, 0.03);   // rows: K, V, Q
        o.make(D, NH * DH, rng64, rng, 0.01, 0.03);
        if (attn_probe) {
            // FFN off (scale 0 gives exact 0), o-proj near 1: out - x is o-proj(attention) only
            std::fill(upgate.d16.begin(), upgate.d16.end(), 0);
            std::fill(down.d16.begin(), down.d16.end(), 0);
            o.make(D, NH * DH, rng64, rng, 0.5, 1.5);
        }
        upgate.pack(wbuf.data() + seq.off_upgate);
        down.pack(wbuf.data() + seq.off_down);
        qkv.pack(wbuf.data() + seq.off_k);   // off_k, off_v, off_q are back to back
        o.pack(wbuf.data() + seq.off_o);
        wbuf.sync_to_device();

        std::vector<double> w_attn(D), w_ffn(D), qn(DH), kn(DH);
        for (uint32_t i = 0; i < D; i++) {
            w_attn[i] = rb(0.8 + 0.4 * ud(rng));
            w_ffn[i] = rb(0.8 + 0.4 * ud(rng));
            rmsw[i] = bf16((float)w_attn[i]);
            rmsw[D + i] = bf16((float)w_ffn[i]);
        }
            // q/k norm weights near qk_w (default 2: sharp softmax, so attention dominates its output)
        for (uint32_t i = 0; i < DH; i++) {
            qn[i] = rb(qk_w * (0.75 + 0.5 * ud(rng)));
            kn[i] = rb(qk_w * (0.75 + 0.5 * ud(rng)));
        }
        rmsw.sync_to_device();

        // K/V cache rows as the array stores them (after norm + RoPE): K ~ 2 N(0, 1), V ~ N(0, 1)
        const uint32_t max_rows = seq.MAX_L;
        std::vector<uint16_t> kc((size_t)max_rows * NKV * DH), vc((size_t)max_rows * NKV * DH);
        for (auto& b : kc) b = bf16_rne_bits(qk_w * nd(rng));
        for (auto& b : vc) b = bf16_rne_bits(nd(rng));
        std::vector<double> x(D);
        std::vector<uint16_t> xb(D);
        for (uint32_t i = 0; i < D; i++) {
            xb[i] = bf16_rne_bits(nd(rng) * (attn_probe ? 1.0 / 64 : 1.0));
            x[i] = bf16_value(xb[i]);
        }

        for (int ctx : contexts) {
            const uint32_t L = (uint32_t)ctx + 1;   // keys including the new one
            const uint32_t pos = L - 1;
            assert(L <= max_rows);

            // cache in DDR: [K heads 0-3][K heads 4-7][V 0-3][V 4-7], rows of `row`, then the bfp16 copy
            bf16* kvp = kv.data();
            const size_t quad[4] = {seq.K03_offset, seq.K47_offset, seq.V03_offset, seq.V47_offset};
            for (uint32_t r = 0; r < max_rows; r++) {
                for (int col = 0; col < 2; col++) {
                    for (uint32_t e = 0; e < row; e++) {
                        const size_t src = (size_t)r * NKV * DH + col * row + e;
                        kvp[quad[col] + (size_t)r * row + e] = from_bits(kc[src]);
                        kvp[quad[2 + col] + (size_t)r * row + e] = from_bits(vc[src]);
                    }
                }
            }
            if (!seq.kv_bf16) {
                const size_t kb[2] = {seq.Kb03_offset, seq.Kb47_offset};
                const size_t vb[2] = {seq.Vb03_offset, seq.Vb47_offset};
                uint8_t* bytes = (uint8_t*)kv.data();
                const uint32_t n_bfp16 = probe_sequence::v_bfp16_chunks(L);
                const uint32_t heads = NKV / 2;
                for (uint32_t c = 0; c < n_bfp16; c++) {
                    for (int col = 0; col < 2; col++) {
                        for (uint32_t h = 0; h < heads; h++) {
                            const size_t slot = ((size_t)c * heads + h) * hunyuan_bfp16::HEAD_CHUNK_BYTES;
                            const bf16* krows = kvp + quad[col] + (size_t)c * 16 * row + h * DH;
                            const bf16* vrows = kvp + quad[2 + col] + (size_t)c * 16 * row + h * DH;
                            if (pack_rne) {
                                bonsai_bfp16::_bfp16_rne_tile_group(bytes + kb[col] * 2 + slot, krows, DH, (int)row);
                                bonsai_bfp16::_bfp16_rne_vt_tile_group(bytes + vb[col] * 2 + slot, vrows, DH, (int)row);
                            } else {
                                hunyuan_bfp16::_bfp16_tile_group(bytes + kb[col] * 2 + slot, krows, DH, (int)row);
                                hunyuan_bfp16::_bfp16_vt_tile_group(bytes + vb[col] * 2 + slot, vrows, DH, (int)row);
                            }
                        }
                    }
                }
            }
            kv.sync_to_device();

            // RoPE table of this position (Qwen3 base 1e6) + q/k norm weights
            std::vector<double> cs(DH / 2), sn(DH / 2);
            for (uint32_t i = 0; i < DH / 2; i++) {
                const double th = pos * std::pow(1e6, -2.0 * i / DH);
                cs[i] = rb(std::cos(th));
                sn[i] = rb(std::sin(th));
                ropew[i] = bf16((float)cs[i]);
                ropew[DH / 2 + i] = bf16((float)sn[i]);
            }
            for (uint32_t i = 0; i < DH; i++) {
                ropew[DH + i] = bf16((float)qn[i]);
                ropew[2 * DH + i] = bf16((float)kn[i]);
            }
            ropew.sync_to_device();
            for (uint32_t i = 0; i < D; i++) xbuf[i] = from_bits(xb[i]);
            xbuf.sync_to_device();

            seq.gen_layer_rtp_seq(rtp_app.seq(), L);
            seq.gen_layer_seq(layer_app.seq(), L);
            auto rl = mgr->create_runlist();
            if (lm_first) rl.add(lm_head_app.create_run(lm_logits, lm_w, lm_x, lm_rms));
            rl.add(rtp_app.create_run());
            rl.add(layer_app.create_run(xbuf, wbuf, rmsw, ropew, kv));
            rl.execute();
            rl.wait();
            xbuf.sync_from_device();
            kv.sync_from_device();

            std::vector<double> out_npu(D);
            std::vector<uint16_t> out_bits(D);
            for (uint32_t i = 0; i < D; i++) {
                out_bits[i] = bits_of(xbuf[i]);
                out_npu[i] = bf16_value(out_bits[i]);
            }
            std::vector<uint16_t> knew(NKV * DH), vnew(NKV * DH);
            for (int col = 0; col < 2; col++) {
                for (uint32_t e = 0; e < row; e++) {
                    knew[col * row + e] = bits_of(kvp[quad[col] + (size_t)pos * row + e]);
                    vnew[col * row + e] = bits_of(kvp[quad[2 + col] + (size_t)pos * row + e]);
                }
            }

            // CPU reference
            std::vector<double> xn = rms_norm(x, w_attn);
            std::vector<double> qkv_y = qkv.matvec(xn);
            std::vector<double> kr(qkv_y.begin(), qkv_y.begin() + NKV * DH);
            std::vector<double> vr(qkv_y.begin() + NKV * DH, qkv_y.begin() + 2 * NKV * DH);
            std::vector<double> qr(qkv_y.begin() + 2 * NKV * DH, qkv_y.end());
            for (uint32_t h = 0; h < NKV; h++) norm_rope_head(kr.data() + h * DH, kn, cs, sn, DH);
            for (uint32_t h = 0; h < NH; h++) norm_rope_head(qr.data() + h * DH, qn, cs, sn, DH);

            auto key = [&](uint32_t j, uint32_t kvh, uint32_t d) {
                return j == pos ? kr[kvh * DH + d] : bf16_value(kc[(size_t)j * NKV * DH + kvh * DH + d]);
            };
            auto val = [&](uint32_t j, uint32_t kvh, uint32_t d) {
                return j == pos ? vr[kvh * DH + d] : bf16_value(vc[(size_t)j * NKV * DH + kvh * DH + d]);
            };
            auto attention = [&](int head_shift) {
                std::vector<double> att(NH * DH);
                #pragma omp parallel for
                for (int h = 0; h < (int)NH; h++) {
                    const uint32_t kvh = ((uint32_t)h / G + head_shift) % NKV;
                    std::vector<double> sc(L);
                    double mx = -1e300;
                    for (uint32_t j = 0; j < L; j++) {
                        double dot = 0;
                        for (uint32_t d = 0; d < DH; d++) dot += qr[h * DH + d] * key(j, kvh, d);
                        sc[j] = dot / std::sqrt((double)DH);
                        mx = std::max(mx, sc[j]);
                    }
                    double sum = 0;
                    for (uint32_t j = 0; j < L; j++) {
                        sc[j] = std::exp(sc[j] - mx);
                        sum += sc[j];
                    }
                    for (uint32_t d = 0; d < DH; d++) {
                        double acc = 0;
                        for (uint32_t j = 0; j < L; j++) acc += sc[j] * val(j, kvh, d);
                        att[h * DH + d] = rb(acc / sum);
                    }
                }
                return att;
            };
            auto finish = [&](const std::vector<double>& att) {
                std::vector<double> ao = o.matvec(att);
                std::vector<double> x1(D);
                for (uint32_t i = 0; i < D; i++) x1[i] = rb(x[i] + ao[i]);
                std::vector<double> xn2 = rms_norm(x1, w_ffn);
                std::vector<double> ug = upgate.matvec(xn2);
                std::vector<double> hdn(I);
                for (uint32_t j = 0; j < I; j++) {
                    const uint32_t slice = j / 512, i = j % 512;
                    const double up = ug[slice * 1024 + i];
                    const double gate = ug[slice * 1024 + 512 + i];
                    hdn[j] = rb(rb(gate / (1.0 + std::exp(-gate))) * up);
                }
                std::vector<double> dn = down.matvec(hdn);
                std::vector<double> out(D);
                for (uint32_t i = 0; i < D; i++) out[i] = rb(x1[i] + dn[i]);
                return std::make_pair(out, ao);
            };
            auto [out_ref, ao_ref] = finish(attention(0));
            auto [out_shift, ao_shift] = finish(attention(1));
            auto [out_zero, ao_zero] = finish(std::vector<double>(NH * DH, 0.0));

            std::vector<double> k_npu(NKV * DH), v_npu(NKV * DH);
            for (uint32_t i = 0; i < NKV * DH; i++) {
                k_npu[i] = bf16_value(knew[i]);
                v_npu[i] = bf16_value(vnew[i]);
            }
            const std::vector<double> dn_npu = minus(out_npu, x);
            std::cout << std::fixed << std::setprecision(6) << "trial " << t << " ctx " << std::setw(5) << ctx
                      << "  new K cos " << cosine(k_npu, kr) << " V cos " << cosine(v_npu, vr)
                      << " | out-x vs ref: cos " << cosine(dn_npu, minus(out_ref, x)) << " relL2 "
                      << rel_l2(dn_npu, minus(out_ref, x)) << " | vs wrong-head ref cos "
                      << cosine(dn_npu, minus(out_shift, x)) << " | vs no-attn ref cos "
                      << cosine(dn_npu, minus(out_zero, x)) << " | |o-proj| / |out-x| "
                      << std::sqrt(std::inner_product(ao_ref.begin(), ao_ref.end(), ao_ref.begin(), 0.0) /
                                   std::inner_product(dn_npu.begin(), dn_npu.end(), dn_npu.begin(), 0.0))
                      << std::endl;
            const auto bo = ulp_bias(out_npu, out_ref);
            const auto bk = ulp_bias(k_npu, kr);
            std::cout << std::setprecision(4) << "trial " << t << " ctx " << std::setw(5) << ctx
                      << "  ulps vs ref (mean / mean abs): out " << bo.first << " / " << bo.second
                      << "  new K " << bk.first << " / " << bk.second << " | out relL2 "
                      << std::setprecision(6) << rel_l2(out_npu, out_ref) << std::endl;
            if (dump.is_open()) {
                dump.write((const char*)out_bits.data(), out_bits.size() * 2);
                dump.write((const char*)knew.data(), knew.size() * 2);
                dump.write((const char*)vnew.data(), vnew.size() * 2);
            }
        }
    }
}

}  // namespace layer_check
