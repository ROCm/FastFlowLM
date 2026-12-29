// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// @file gemma4e_launch.hpp
/// @brief aie2p-launchlib control-packet warm switches + 32-core bfp16 attention helpers for Gemma4e prefill.
///
/// Packs 5 apps into one hw_context (xclbins/<model>/gemma4e_prefill.switches, base mm_acc16s.xclbin):
///   - mm:     SHARE_Q4_1 acc16 (Q, K/V/KV, O, DOWN)
///   - mm_glu: SHARE_Q4_1_GLU acc16 (compact act==7 UP_GATE, zero scratch drain; lean y-DMA TXN switch)
///   - swa:    32-core bfp16 sliding attention (DH=256, 4 CUs x 2 cols)
///   - attn_g: 32-core bfp16 global attention (DH=512, core pairs)
///   - pli:    GEMMA4-VISION-MM BF16 GEMM (PLI pre_pass, gate, up)
///
/// Kill switch: FLM_GEMMA4E_NO_SWITCH=1 (or missing gemma4e_prefill.switches, or HRX build) falls back cleanly.

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if !defined(FLM_USE_HRX)
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <aiebu/aiebu.h>
#endif

#include "npu_utils/npu_utils.hpp"
#include "gemma4e_e4b_acc16.hpp"

namespace gemma4e_e4b_sw {

/// System-wide NPU array lock shared across all FLM engines using warm switches.
class array_lock {
#if defined(_WIN32)
    HANDLE h = nullptr;
#else
    int fd = -1;
#endif
public:
    explicit array_lock(bool on) {
        if (!on) return;
#if defined(_WIN32)
        h = CreateMutexA(nullptr, FALSE, "Global\\flm_d3_array");
        if (h && WaitForSingleObject(h, INFINITE) == WAIT_FAILED) { CloseHandle(h); h = nullptr; }
#else
        const char* tmp = std::getenv("TMPDIR");
        const std::string path = std::string(tmp && tmp[0] ? tmp : "/tmp") + "/flm_d3_array.lock";
        const mode_t old = umask(0);
        fd = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
        umask(old);
        if (fd >= 0 && flock(fd, LOCK_EX) != 0) { close(fd); fd = -1; }
#endif
    }
    ~array_lock() {
#if defined(_WIN32)
        if (h) { ReleaseMutex(h); CloseHandle(h); }
#else
        if (fd >= 0) close(fd);
#endif
    }
    array_lock(const array_lock&) = delete;
    array_lock& operator=(const array_lock&) = delete;
};

struct launch {
    bool ready = false;
    std::vector<std::string> names = {
        "cold_mm",
        "mm_then_mm_glu", "mm_glu_then_mm",
        "mm_then_swa",    "swa_then_mm",
        "mm_then_attn_g", "attn_g_then_mm",
        "mm_then_pli",    "pli_then_mm",
    };

#if !defined(FLM_USE_HRX)
    struct Sw {
        std::unique_ptr<xrt::elf> elf;
        std::unique_ptr<xrt::module> mod;
        std::unique_ptr<xrt::ext::kernel> kernel;
        xrt::bo pkt;
        int arg = 0;
        std::vector<uint32_t> txn_words;
    };
    std::map<std::string, Sw> sw;

    const std::vector<uint32_t>* raw_txn(const std::string& name) const {
        auto it = sw.find(name);
        return it == sw.end() ? nullptr : &it->second.txn_words;
    }

    static std::vector<char> _read(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("gemma4e_sw: cannot read " + path);
        return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }

    void _add(const std::string& name, int arg, const char* txn, size_t txn_size, const char* pkt, size_t pkt_size,
              xrt::device* dev, xrt::hw_context* ctx, const std::string& kernel_name) {
        if (std::find(names.begin(), names.end(), name) == names.end()) return;
        void* elf_buf = nullptr;
        const int elf_size = aiebu_assembler_get_elf(aiebu_assembler_buffer_type_blob_instr_transaction, txn, txn_size,
                                                     nullptr, 0, &elf_buf, nullptr, 0, "", "", nullptr, 0);
        if (elf_size <= 0 || !elf_buf) throw std::runtime_error("gemma4e_sw: aiebu failed on " + name);
        Sw s;
        s.elf = std::make_unique<xrt::elf>((char*)elf_buf, (size_t)elf_size);
        free(elf_buf);
        s.mod = std::make_unique<xrt::module>(*s.elf);
        s.kernel = std::make_unique<xrt::ext::kernel>(*ctx, *s.mod, kernel_name);
        s.arg = 3 + arg;
        s.pkt = xrt::bo(*dev, std::max<size_t>(pkt_size, 4), XRT_BO_FLAGS_HOST_ONLY, s.kernel->group_id(s.arg));
        if (pkt_size > 0) std::memcpy(s.pkt.map<void*>(), pkt, pkt_size);
        s.pkt.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        if (txn_size >= 16 && (txn_size % 4) == 0) {
            s.txn_words.resize(txn_size / 4);
            std::memcpy(s.txn_words.data(), txn, txn_size);
        }
        sw.emplace(name, std::move(s));
    }

    void _finish(const std::string& from) {
        for (const std::string& n : names)
            if (!sw.count(n)) throw std::runtime_error("gemma4e_sw: missing switch " + n + " in " + from);
        ready = true;
    }

    void load_file(const std::string& path, xrt::device* dev, xrt::hw_context* ctx, const std::string& kernel_name) {
        const std::vector<char> buf = _read(path);
        const std::string where = path + ": ";
        size_t pos = 0;
        auto next_line = [&]() {
            const char* nl = (const char*)std::memchr(buf.data() + pos, '\n', buf.size() - pos);
            if (!nl) throw std::runtime_error("gemma4e_sw: " + where + "truncated header");
            std::string l(buf.data() + pos, nl - (buf.data() + pos));
            pos = (size_t)(nl - buf.data()) + 1;
            return l;
        };
        if (next_line() != "D1SW1") throw std::runtime_error("gemma4e_sw: " + where + "not a D1SW1 file");
        struct Ent { std::string name; int arg; size_t txn, pkt; };
        std::vector<Ent> ents;
        for (std::string l = next_line(); l != "END"; l = next_line()) {
            std::istringstream is(l);
            Ent e{};
            if (!(is >> e.name >> e.arg >> e.txn >> e.pkt) || e.arg < 0)
                throw std::runtime_error("gemma4e_sw: " + where + "bad entry '" + l + "'");
            ents.push_back(e);
        }
        for (const Ent& e : ents) {
            if (e.txn > buf.size() - pos || e.pkt > buf.size() - pos - e.txn)
                throw std::runtime_error("gemma4e_sw: " + where + "truncated data");
            _add(e.name, e.arg, buf.data() + pos, e.txn, buf.data() + pos + e.txn, e.pkt, dev, ctx, kernel_name);
            pos += e.txn + e.pkt;
        }
        _finish(path);
    }

    xrt::run make_run(const std::string& name) {
        Sw& s = sw.at(name);
        xrt::run r(*s.kernel);
        r.set_arg(0, 3);
        r.set_arg(1, 0);
        r.set_arg(2, 0);
        r.set_arg(s.arg, s.pkt);
        return r;
    }

    void run_switch(const std::string& name) {
        xrt::run r = make_run(name);
        r.start();
        flm::npu::wait_for_completion(r, name.c_str());
    }

    /// Execute [to_switch -> guest_run -> back_switch] as one XRT runlist (zero host round-trips).
    template <class Mgr>
    void run_guest(Mgr* mgr, const char* to, xrt::run&& guest, const char* back) {
        xrt::runlist rl = mgr->create_runlist();
        rl.add(make_run(to));
        rl.add(guest);
        rl.add(make_run(back));
        rl.execute();
        rl.wait();
    }
#endif

    template <class Mgr>
    bool ensure(Mgr* mm_mgr, const std::string& file) {
#if !defined(FLM_USE_HRX)
        const char* off = std::getenv("FLM_GEMMA4E_NO_SWITCH");
        if (!mm_mgr || (off && off[0] == '1')) return false;
        if (file.empty() || !std::ifstream(file).good()) return false;
        try {
            load_file(file, mm_mgr->get_device(), mm_mgr->get_context(), mm_mgr->get_kernel_name());
        } catch (const std::exception& e) {
            sw.clear();
            ready = false;
            header_print("gemma4e", "control-packet switches off: " << e.what());
        }
        return ready;
#else
        (void)mm_mgr; (void)file;
        return false;
#endif
    }
};

// ---------------------------------------------------------------------------
// 32-core bfp16 attention KV tile packing & instruction sequences
// (matches FLM_Xclbin/Gemma4_26B_A4B/prefill_overlay)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kv_bfp16_row(uint32_t dh) { return dh * 9 / 16; }
inline constexpr size_t   kv_bfp16_bytes(uint32_t kv_rows, uint32_t dh) { return (size_t)kv_rows * dh / 8 * 9; }

inline size_t kv_k_block(int k, int i) { return (size_t)(i * 2 + k / 8) * 72 + (k % 8) * 9; }
inline size_t kv_v_block(int c, int kb) {
    const int j = c / 8;
    return (size_t)(j / 2 * 4 + kb * 2 + j % 2) * 72 + (c % 8) * 9;
}

/// AVX-512 in-register 8x8 transpose of 8 rows x 16 dims (bf16 -> fp32) and pack into 16 bfp16 blocks (V^T).
GEMMA4E_ACC16_AVX512
inline void pack_v_8x16_avx512(uint8_t* vt, const uint16_t* const vp_rows[8], int c0, int kb) {
    // Load 8 rows of 16 bf16 -> 8 x __m512 (each 16 fp32 = 2 groups of 8 dims: lo=c0..c0+7, hi=c0+8..c0+15)
    __m512 r[8];
    for (int i = 0; i < 8; i++) r[i] = gemma4e_e4b_acc16::bf16_to_f32_16(vp_rows[i] + c0);
    // 8x8 transpose on two independent 256-bit halves simultaneously inside 512-bit ZMMs:
    // After stage 1 (unpacklo/hi ps): pairs of rows interleaved by 1
    __m512 t0 = _mm512_unpacklo_ps(r[0], r[1]), t1 = _mm512_unpackhi_ps(r[0], r[1]);
    __m512 t2 = _mm512_unpacklo_ps(r[2], r[3]), t3 = _mm512_unpackhi_ps(r[2], r[3]);
    __m512 t4 = _mm512_unpacklo_ps(r[4], r[5]), t5 = _mm512_unpackhi_ps(r[4], r[5]);
    __m512 t6 = _mm512_unpacklo_ps(r[6], r[7]), t7 = _mm512_unpackhi_ps(r[6], r[7]);
    // Stage 2 (shuffle_ps): 4-row chunks
    __m512 s0 = _mm512_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s1 = _mm512_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m512 s2 = _mm512_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s3 = _mm512_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m512 s4 = _mm512_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s5 = _mm512_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m512 s6 = _mm512_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s7 = _mm512_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
    // Stage 3: combine rows 0..3 and rows 4..7 across 128-bit lanes!
    // Each s_k has 4 x 128-bit lanes: lane0=dim(k) r0..3, lane1=dim(k+4) r0..3, lane2=dim(k+8) r0..3, lane3=dim(k+12) r0..3.
    // Combining s_k and s_{k+4} gives two 256-bit halves per ZMM:
    //   lo_zmm: [dim(k) r0..3 | dim(k) r4..7 | dim(k+8) r0..3 | dim(k+8) r4..7]  -> pack16_f32 packs dim(k) and dim(k+8)!
    //   hi_zmm: [dim(k+4) r0..3 | dim(k+4) r4..7 | dim(k+12) r0..3 | dim(k+12) r4..7] -> pack16_f32 packs dim(k+4) and dim(k+12)!
    const __m512 ss[4] = {s0, s1, s2, s3};
    const __m512 sh[4] = {s4, s5, s6, s7};
    for (int k = 0; k < 4; k++) {
        __m512 lo = _mm512_shuffle_f32x4(ss[k], sh[k], _MM_SHUFFLE(2, 0, 2, 0));
        // lo lanes: [ss.0, ss.2, sh.0, sh.2] -> permute to [ss.0, sh.0, ss.2, sh.2]
        lo = _mm512_shuffle_f32x4(lo, lo, _MM_SHUFFLE(3, 1, 2, 0));
        gemma4e_e4b_acc16::pack16_f32(lo, vt + kv_v_block(c0 + k, kb), vt + kv_v_block(c0 + k + 8, kb));

        __m512 hi = _mm512_shuffle_f32x4(ss[k], sh[k], _MM_SHUFFLE(3, 1, 3, 1));
        hi = _mm512_shuffle_f32x4(hi, hi, _MM_SHUFFLE(3, 1, 2, 0));
        gemma4e_e4b_acc16::pack16_f32(hi, vt + kv_v_block(c0 + k + 4, kb), vt + kv_v_block(c0 + k + 12, kb));
    }
}

/// Pack 16-key tiles [tile_begin, tile_end) for all `kv_heads` from row-major bf16 K/V
/// (`k_linear`, `v_linear` each `[total_rows, kv_heads * dh]`) into head-major bfp16 KV buffer
/// (`dst_k`, `dst_v` each `[kv_heads][kv_rows_alloc / 16][16 * dh * 9 / 8 B]`).
/// Rows >= `valid_rows` are zero-padded.
inline void pack_kv_bfp16_tiles(
    uint8_t* dst_k, uint8_t* dst_v,
    const bf16* k_linear, const bf16* v_linear,
    int tile_begin, int tile_end, int valid_rows,
    int kv_rows_alloc, int kv_heads, int dh
) {
    static const bool has_avx512 = gemma4e_e4b_has_avx512();
    const size_t tile_bytes = (size_t)16 * dh / 8 * 9;
    const size_t head_bytes = (size_t)(kv_rows_alloc / 16) * tile_bytes;
    const int ld = kv_heads * dh;
    const int n_tiles = tile_end - tile_begin;

    gemma4e_e4b_acc16::prefill_pool().run((int64_t)kv_heads * n_tiles, [&](int64_t w0, int64_t w1, int) {
        static const uint16_t zero_row_buf[512] = {};
        for (int64_t work = w0; work < w1; work++) {
            const int h = (int)(work / n_tiles);
            const int t = tile_begin + (int)(work % n_tiles);
            const int row0 = t * 16;
            uint8_t* kt = dst_k + (size_t)h * head_bytes + (size_t)t * tile_bytes;
            uint8_t* vt = dst_v + (size_t)h * head_bytes + (size_t)t * tile_bytes;

            if (row0 >= valid_rows) {
                std::memset(kt, 0, tile_bytes);
                std::memset(vt, 0, tile_bytes);
                continue;
            }

            // K tile: 16 rows x dh -> [d8][k8 0,1][row 8][9 B]
            for (int r = 0; r < 16; r++) {
                const int row = row0 + r;
                if (row >= valid_rows) {
                    for (int i = 0; i < dh / 8; i++) std::memset(kt + kv_k_block(r, i), 0, 9);
                    continue;
                }
                const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_linear + (size_t)row * ld + (size_t)h * dh);
                if (has_avx512) {
                    for (int i = 0; i < dh / 8; i += 2) {
                        __m512 vf = gemma4e_e4b_acc16::bf16_to_f32_16(kp + i * 8);
                        gemma4e_e4b_acc16::pack16_f32(vf, kt + kv_k_block(r, i), kt + kv_k_block(r, i + 1));
                    }
                } else {
                    for (int i = 0; i < dh / 8; i++) {
                        float f[8];
                        for (int e = 0; e < 8; e++) { uint32_t u = (uint32_t)kp[i * 8 + e] << 16; std::memcpy(&f[e], &u, 4); }
                        gemma4e_e4b_acc16::pack8_f32_scalar(f, kt + kv_k_block(r, i));
                    }
                }
            }

            // V tile: V^T [d8 pair][k8 0,1][d8][9 B]
            const uint16_t* vp_rows[16];
            for (int r = 0; r < 16; r++) {
                const int row = row0 + r;
                vp_rows[r] = (row < valid_rows)
                    ? reinterpret_cast<const uint16_t*>(v_linear + (size_t)row * ld + (size_t)h * dh)
                    : zero_row_buf;
            }
            if (has_avx512) {
                for (int c = 0; c < dh; c += 16) {
                    pack_v_8x16_avx512(vt, vp_rows,     c, 0);
                    pack_v_8x16_avx512(vt, vp_rows + 8, c, 1);
                }
            } else {
                for (int c = 0; c < dh; c++) {
                    for (int kb = 0; kb < 2; kb++) {
                        float col[8];
                        for (int r = 0; r < 8; r++) {
                            uint32_t u = (uint32_t)vp_rows[kb * 8 + r][c] << 16;
                            std::memcpy(&col[r], &u, 4);
                        }
                        gemma4e_e4b_acc16::pack8_f32_scalar(col, vt + kv_v_block(c, kb));
                    }
                }
            }
        }
    }, true, 2);
}

/// Fused 1-pass SWA KV path for fresh prompts (L_begin == 0, L_offset == 0):
/// Syncs kv_tmp from device -> K RoPE + V RMSNorm in L1 -> packs bfp16 K/V tiles directly -> syncs kv_bfp to device,
/// and saves only the last `keep_rows` rows (SLIDING_LENGTH) into k_host/v_host for the decode ring buffer!
GEMMA4E_ACC16_AVX512
inline void swa_kv_tmp_to_bfp16_avx512(
    buffer<uint8_t>& kv_bfp_bo, buffer<bf16>& kv_tmp_bo,
    bf16* k_host, bf16* v_host,
    int tile_begin, int tile_end, int valid_rows, int keep_start,
    int kv_rows_alloc, int kv_heads, int dh,
    const bf16* k_norm_w, const float* inv_freq
) {
    const int DK = kv_heads * dh, DV = DK, stride = DK + DV;
    const size_t tile_bytes = (size_t)16 * dh / 8 * 9;
    const size_t head_bytes = (size_t)(kv_rows_alloc / 16) * tile_bytes;
    const size_t k_total_bytes = (size_t)kv_heads * head_bytes;
    const int n_tiles = tile_end - tile_begin;
    const int half_d = dh / 2;
    const float inv_dh = 1.0f / (float)dh;
    const float inv_dv = 1.0f / (float)DV;
    const uint16_t* nw = reinterpret_cast<const uint16_t*>(k_norm_w);

    // Chunk by 8 tiles (128 rows = 36864 B = 9 * 4096 B per head) so every worker's BO sync is 4 KB aligned!
    const int unit_t = (n_tiles % 8 == 0) ? 8 : 1;
    const int n_units = n_tiles / unit_t;
    gemma4e_e4b_acc16::prefill_pool().run(n_units, [&](int64_t w0, int64_t w1, int) {
        const int t0 = tile_begin + (int)w0 * unit_t;
        const int t1 = tile_begin + (int)w1 * unit_t;
        const int row_lo = t0 * 16;
        const int row_hi = std::min(t1 * 16, valid_rows);
        if (row_hi > row_lo) {
            kv_tmp_bo.sync_range_from_device_exact((size_t)row_lo * stride * sizeof(bf16),
                                                   (size_t)(row_hi - row_lo) * stride * sizeof(bf16));
        }

        alignas(64) uint16_t k16[16][512];  // max DK=512 for SWA
        alignas(64) uint16_t v16[16][512];
        alignas(64) float cos_buf[128], sin_buf[128];
        static const uint16_t zero_row_buf[512] = {};
        assert(DK <= 512 && half_d <= 128);

        uint8_t* dst_k = kv_bfp_bo.data();
        uint8_t* dst_v = dst_k + k_total_bytes;

        for (int t = t0; t < t1; t++) {
            const int row0 = t * 16;
            if (row0 >= valid_rows) {
                for (int h = 0; h < kv_heads; h++) {
                    std::memset(dst_k + (size_t)h * head_bytes + (size_t)t * tile_bytes, 0, tile_bytes);
                    std::memset(dst_v + (size_t)h * head_bytes + (size_t)t * tile_bytes, 0, tile_bytes);
                }
                continue;
            }
            const int r_lim = std::min(16, valid_rows - row0);
            // Step 1: K RoPE + V RMSNorm into L1 k16/v16
            for (int r = 0; r < r_lim; r++) {
                const int pos = row0 + r;
                for (int k = 0; k < half_d; k++) {
                    float ang = (float)pos * inv_freq[k];
                    cos_buf[k] = std::cos(ang);
                    sin_buf[k] = std::sin(ang);
                }
                const uint16_t* src_k = reinterpret_cast<const uint16_t*>(kv_tmp_bo.data() + (size_t)pos * stride);
                const uint16_t* src_v = src_k + DK;
                for (int h = 0; h < kv_heads; h++) {
                    const uint16_t* sk = src_k + (size_t)h * dh;
                    uint16_t*       dk = k16[r] + (size_t)h * dh;
                    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                    for (int d = 0; d < dh; d += 32) {
                        __m512 v0 = gemma4e_e4b_acc16::bf16_to_f32_16(sk + d), v1 = gemma4e_e4b_acc16::bf16_to_f32_16(sk + d + 16);
                        s0 = _mm512_fmadd_ps(v0, v0, s0);
                        s1 = _mm512_fmadd_ps(v1, v1, s1);
                    }
                    const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * inv_dh + 1e-6f));
                    for (int d = 0; d < half_d; d += 16) {
                        __m512 x0 = gemma4e_e4b_acc16::round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(gemma4e_e4b_acc16::bf16_to_f32_16(nw + d), gemma4e_e4b_acc16::bf16_to_f32_16(sk + d)), inv));
                        __m512 x1 = gemma4e_e4b_acc16::round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(gemma4e_e4b_acc16::bf16_to_f32_16(nw + half_d + d), gemma4e_e4b_acc16::bf16_to_f32_16(sk + half_d + d)), inv));
                        __m512 cs = _mm512_loadu_ps(cos_buf + d);
                        __m512 sn = _mm512_loadu_ps(sin_buf + d);
                        _mm256_storeu_si256((__m256i*)(dk + d),          gemma4e_e4b_acc16::f32_to_bf16_16_rn(_mm512_fmsub_ps(x0, cs, _mm512_mul_ps(x1, sn))));
                        _mm256_storeu_si256((__m256i*)(dk + half_d + d), gemma4e_e4b_acc16::f32_to_bf16_16_rn(_mm512_fmadd_ps(x1, cs, _mm512_mul_ps(x0, sn))));
                    }
                }
                __m512 sv0 = _mm512_setzero_ps(), sv1 = _mm512_setzero_ps();
                for (int d = 0; d < DV; d += 32) {
                    __m512 v0 = gemma4e_e4b_acc16::bf16_to_f32_16(src_v + d), v1 = gemma4e_e4b_acc16::bf16_to_f32_16(src_v + d + 16);
                    sv0 = _mm512_fmadd_ps(v0, v0, sv0);
                    sv1 = _mm512_fmadd_ps(v1, v1, sv1);
                }
                const __m512 inv_v = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(sv0, sv1)) * inv_dv + 1e-6f));
                for (int d = 0; d < DV; d += 32) {
                    _mm256_storeu_si256((__m256i*)(v16[r] + d),      gemma4e_e4b_acc16::f32_to_bf16_16_rn(_mm512_mul_ps(gemma4e_e4b_acc16::bf16_to_f32_16(src_v + d), inv_v)));
                    _mm256_storeu_si256((__m256i*)(v16[r] + d + 16), gemma4e_e4b_acc16::f32_to_bf16_16_rn(_mm512_mul_ps(gemma4e_e4b_acc16::bf16_to_f32_16(src_v + d + 16), inv_v)));
                }
                if (pos >= keep_start) {
                    std::memcpy(k_host + (size_t)pos * DK, k16[r], (size_t)DK * sizeof(bf16));
                    std::memcpy(v_host + (size_t)pos * DV, v16[r], (size_t)DV * sizeof(bf16));
                }
            }
            // Step 2: Pack K and V tiles directly from L1 k16/v16
            for (int h = 0; h < kv_heads; h++) {
                uint8_t* kt = dst_k + (size_t)h * head_bytes + (size_t)t * tile_bytes;
                uint8_t* vt = dst_v + (size_t)h * head_bytes + (size_t)t * tile_bytes;
                for (int r = 0; r < 16; r++) {
                    if (r >= r_lim) {
                        for (int i = 0; i < dh / 8; i++) std::memset(kt + kv_k_block(r, i), 0, 9);
                    } else {
                        const uint16_t* kp = k16[r] + (size_t)h * dh;
                        for (int i = 0; i < dh / 8; i += 2) {
                            __m512 vf = gemma4e_e4b_acc16::bf16_to_f32_16(kp + i * 8);
                            gemma4e_e4b_acc16::pack16_f32(vf, kt + kv_k_block(r, i), kt + kv_k_block(r, i + 1));
                        }
                    }
                }
                const uint16_t* vp_rows[16];
                for (int r = 0; r < 16; r++) vp_rows[r] = (r < r_lim) ? (v16[r] + (size_t)h * dh) : zero_row_buf;
                for (int c = 0; c < dh; c += 16) {
                    pack_v_8x16_avx512(vt, vp_rows,     c, 0);
                    pack_v_8x16_avx512(vt, vp_rows + 8, c, 1);
                }
            }
        }
        // Step 3: Flush this worker's own K and V tile slices to device in L2!
        const size_t slice_off = (size_t)t0 * tile_bytes;
        const size_t slice_len = (size_t)(t1 - t0) * tile_bytes;
        if (slice_len > 0) {
            for (int h = 0; h < kv_heads; h++) {
                kv_bfp_bo.sync_range_to_device_exact((size_t)h * head_bytes + slice_off, slice_len);
                kv_bfp_bo.sync_range_to_device_exact(k_total_bytes + (size_t)h * head_bytes + slice_off, slice_len);
            }
        }
    }, false);
}

static constexpr uint32_t ATTN_RTP_ADDR    = 64768;
static constexpr uint32_t ATTN_OP_LOCK_REG = 0x1F000 + 16 * 15;
static constexpr uint32_t ATTN_RTP_OP      = 0;
static constexpr uint32_t ATTN_RTP_CALLS   = 1;
static constexpr uint32_t ATTN_RTP_SW      = 2;
static constexpr uint32_t ATTN_RTP_L_BEGIN = 8;
static constexpr uint32_t ATTN_RTP_L_CHUNK = 9;
static constexpr uint32_t ATTN_RTP_WINDOW  = 10;

/// 32-core bfp16 sliding attention sequence (DH=256, 4 CUs x 2 cols, supports GQA 2/4/8).
inline void gen_switched_swa_seq(
    npu_sequence* seq, uint32_t L_begin, uint32_t q_rows, uint32_t window,
    uint32_t q_stride, uint32_t o_stride, uint32_t kv_rows, size_t v_base,
    uint32_t heads, uint32_t kv_heads, uint32_t dh
) {
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    static constexpr uint32_t lc = 16, num_cu = 4, cols = 2, kv_block = 128, rows_per_round = lc * 8;
    const uint32_t kr = kv_bfp16_row(dh);
    const uint32_t gqa_model = heads / kv_heads;
    assert(dh == 256 && heads % num_cu == 0 && gqa_model % 2 == 0 && window % kv_block == 0 && q_rows % rows_per_round == 0);
    const uint32_t chunks = q_rows / rows_per_round;

    seq->clear_cmds();
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 8; c++) {
            const npu_tiles t = get_tile(r + 2, c);
            seq->rtp_write(t, ATTN_RTP_ADDR + 4 * ATTN_RTP_L_BEGIN, L_begin);
            seq->rtp_write(t, ATTN_RTP_ADDR + 4 * ATTN_RTP_L_CHUNK, chunks);
            seq->rtp_write(t, ATTN_RTP_ADDR + 4 * ATTN_RTP_WINDOW,  window);
            seq->rtp_write(t, ATTN_RTP_ADDR + 4 * ATTN_RTP_OP,      2u /*OP_ATTN*/);
            seq->rtp_write(t, ATTN_RTP_ADDR + 4 * ATTN_RTP_CALLS,   heads / num_cu);
            seq->rtp_write(t, ATTN_RTP_ADDR + 4 * ATTN_RTP_SW,      1u);
        }
    }
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 8; c++)
            seq->rtp_write(get_tile(r + 2, c), ATTN_OP_LOCK_REG, 1u);

    for (uint32_t head = 0; head < heads / num_cu; head++) {
        for (uint32_t round = 0; round < chunks; round++) {
            const uint32_t Lq = L_begin + round * rows_per_round;
            const uint32_t kv_begin = Lq > window ? (Lq - window) & ~15u : 0;
            const uint32_t kv_iters = (Lq + 2 * rows_per_round - 1 - kv_begin) / kv_block;
            const uint32_t bd = (round % 2) * 8;

            for (uint32_t cu = 0; cu < num_cu; cu++) {
                const uint32_t h = head * num_cu + cu;
                for (uint32_t col = 0; col < cols; col++) {
                    const uint32_t o_off = h * dh + (round * rows_per_round + col * lc * 4) * o_stride;
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd + 0), it_channel_0,
                                           {0, 0, 0, o_off}, {1, 1, 4 * lc, dh}, {0, 0, o_stride, 1}, -1, 0, true);
                }
                const uint32_t q_off = h * dh + round * rows_per_round * q_stride;
                const npu_it_channel q_chan[2] = {it_channel_0, it_channel_1};
                for (uint32_t part = 0; part < 2; part++) {
                    seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd + 1 + part), q_chan[part],
                                           {0, 0, 0, q_off + part * lc * 4 * q_stride}, {1, 1, 4 * lc, dh},
                                           {0, 0, q_stride, 1}, -1, 0, false);
                }
            }
            for (uint32_t i = 0; i < 2; i++) {
                const uint32_t q_head_base = head * num_cu + i * 2;
                const uint32_t kv_head = q_head_base / gqa_model;
                const uint32_t k_off = (kv_head * kv_rows + kv_begin) * kr;
                seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[i * 2 + 1][1], (npu_bd_id)(bd + 3), it_channel_0,
                                       {0, 0, 0, k_off}, {1, kv_iters, kv_block, kr},
                                       {0, kv_block * kr, kr, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[i * 2 + 1][1], (npu_bd_id)(bd + 4), it_channel_1,
                                       {0, 0, 0, (uint32_t)(k_off + v_base)}, {1, kv_iters, kv_block, kr},
                                       {0, kv_block * kr, kr, 1}, -1, 0, false);
            }
            if (round > 0) {
                for (uint32_t cu = 0; cu < num_cu; cu++)
                    for (uint32_t col = 0; col < cols; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
            }
        }
        for (uint32_t cu = 0; cu < num_cu; cu++)
            for (uint32_t col = 0; col < cols; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

/// 32-core bfp16 global attention sequence (DH=512, 2 Q heads/round, supports any even GQA).
inline void gen_switched_attn_g_seq(
    npu_sequence* seq, uint32_t L_begin, uint32_t q_rows, uint32_t window,
    uint32_t q_stride, uint32_t o_stride, uint32_t kv_rows, size_t v_base,
    uint32_t heads, uint32_t kv_heads, uint32_t dh
) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr uint32_t lc = 16, rows_per_round = lc * 8, col_rows = 32, kv_block = 128;
    const uint32_t kr = kv_bfp16_row(dh);
    const uint32_t gqa = heads / kv_heads;
    assert(dh == 512 && heads % 2 == 0 && heads % kv_heads == 0 && gqa % 2 == 0);
    assert(window % kv_block == 0 && q_rows % rows_per_round == 0);
    const uint32_t chunks = q_rows / rows_per_round;

    seq->clear_cmds();
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 8; c++) {
            const npu_tiles t = get_tile(r + 2, c);
            seq->rtp_write(t, ATTN_RTP_ADDR + 4 * ATTN_RTP_L_BEGIN, L_begin);
            seq->rtp_write(t, ATTN_RTP_ADDR + 4 * ATTN_RTP_L_CHUNK, chunks);
            seq->rtp_write(t, ATTN_RTP_ADDR + 4 * ATTN_RTP_WINDOW,  window);
            seq->rtp_write(t, ATTN_RTP_ADDR + 4 * ATTN_RTP_OP,      3u /*OP_ATTN_G*/);
            seq->rtp_write(t, ATTN_RTP_ADDR + 4 * ATTN_RTP_CALLS,   heads / 2);
            seq->rtp_write(t, ATTN_RTP_ADDR + 4 * ATTN_RTP_SW,      1u);
        }
    }
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 8; c++)
            seq->rtp_write(get_tile(r + 2, c), ATTN_OP_LOCK_REG, 1u);

    for (uint32_t pair = 0; pair < heads / 2; pair++) {
        const uint32_t kv_head = 2 * pair / gqa;
        for (uint32_t round = 0; round < chunks; round++) {
            const uint32_t Lq = L_begin + round * rows_per_round;
            const uint32_t kv_begin = Lq > window ? (Lq - window) & ~15u : 0;
            const uint32_t kv_iters = (Lq + 2 * rows_per_round - 1 - kv_begin) / kv_block;
            const uint32_t bd = (round % 2) * 8;
            for (uint32_t c = 0; c < 8; c++) {
                const uint32_t h = 2 * pair + c / 4;
                const uint32_t row = round * rows_per_round + col_rows * (c % 4);
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], (npu_bd_id)(bd + 0), it_channel_0,
                                       {0, 0, 0, h * dh + row * o_stride}, {1, 1, col_rows, dh},
                                       {0, 0, o_stride, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[c], (npu_bd_id)(bd + 1), it_channel_0,
                                       {0, 0, 0, h * dh + row * q_stride}, {1, 1, col_rows, dh},
                                       {0, 0, q_stride, 1}, -1, 0, false);
            }
            const uint32_t k_off = (kv_head * kv_rows + kv_begin) * kr;
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT3, (npu_bd_id)(bd + 3), it_channel_1,
                                   {0, 0, 0, k_off}, {1, kv_iters, kv_block, kr},
                                   {0, kv_block * kr, kr, 1}, -1, 0, false);
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT2, (npu_bd_id)(bd + 4), it_channel_1,
                                   {0, 0, 0, (uint32_t)(k_off + v_base)}, {1, kv_iters, kv_block, kr},
                                   {0, kv_block * kr, kr, 1}, -1, 0, false);
            if (round > 0) {
                for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
            }
        }
        for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

}  // namespace gemma4e_e4b_sw
