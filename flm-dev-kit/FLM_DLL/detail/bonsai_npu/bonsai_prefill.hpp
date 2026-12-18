// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai_prefill.hpp
/// \brief NPU prefill of the Bonsai-8B engine: the 1-bit matmul (FLM_Xclbin/Bonsai/prefill_mm) and the
///        attention (FLM_Xclbin/Bonsai/prefill_attn, reading K/V from the decode cache's bfp16 copy), both
///        in one xclbin by default (FLM_Xclbin/Bonsai/prefill_overlay, bonsai_pf_overlay.hpp), else as two.
///        The host does the norms, q/k norm + YaRN RoPE, the K/V rows, the residual adds and the bfp16
///        packing of every array input (round to nearest even, as the cores convert).
#ifndef __BONSAI_PREFILL_HPP__
#define __BONSAI_PREFILL_HPP__
#include <array>
#include <cstdio>
#include <string>
#include <vector>
#include "npu_utils/npu_utils.hpp"
#include "bonsai_model_def.hpp"
#include "bonsai_prefill_seq.hpp"
#include "bonsai_pf_overlay.hpp"
#include "bonsai_bfp16.hpp"

namespace bonsai_pf_pack {

inline constexpr int X_CHUNK = 128;
inline constexpr size_t X_CHUNK_BYTES = 16 * X_CHUNK / 8 * 9;

/// @brief rows [0, covered) of a prefill_mm input as its bfp16 x tiles (prefill_mm/host/pack_x.hpp's
///        layout): regions of m rows, in each [128-column chunk pair][16-row group][chunk % 2][2304 B].
///        A job is one 16-row group x one 128-column chunk: fill(row, col0, out) writes 128 bf16 of a
///        row < L, rows past L are zero.
template <typename Fill>
inline void pack_x_tiles(u8* dst, int covered, int m, int Din, int L, Fill fill) {
    const int chunks = Din / X_CHUNK;
    const int groups_per_region = m / 16;
    const int64_t jobs = (int64_t)(covered / 16) * chunks;
    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static)
    for (int64_t j = 0; j < jobs; j++) {
        const int g = (int)(j / chunks);
        const int c = (int)(j % chunks);
        const int r0 = 16 * g;
        const int region = r0 / m;
        const int i = (r0 % m) / 16;
        alignas(64) bf16 rows[16 * X_CHUNK];
        const int n = std::min(16, std::max(0, L - r0));
        for (int r = 0; r < n; r++) fill(r0 + r, X_CHUNK * c, rows + r * X_CHUNK);
        if (n < 16) std::memset(static_cast<void*>(rows + n * X_CHUNK), 0, (size_t)(16 - n) * X_CHUNK * sizeof(bf16));
        u8* base = dst + (size_t)region * m * Din / 8 * 9;
        u8* t = base + ((size_t)((c / 2) * groups_per_region + i) * 2 + c % 2) * X_CHUNK_BYTES;
        bonsai_bfp16::_bfp16_rne_tile_group(t, rows, X_CHUNK, X_CHUNK);
    }
}

}  // namespace bonsai_pf_pack

/// @brief per-stage time of the NPU prefill, microseconds (BONSAI_PROFILE=1 prints it per call)
struct bonsai_prefill_profile {
    enum stage {
        EMBED, NORM_PACK, MM_QKV, MM_O, MM_UPGATE, MM_DOWN, QKV_HOST, KV_PACK, Q_PACK, ATTN, O_PACK, H_PACK,
        RESIDUAL, Y_SYNC, LM_HEAD, STAGES
    };
    static constexpr const char* names[STAGES] = {
        "embed", "norm+pack x", "mm qkv", "mm o", "mm gate+up", "mm down", "q/k norm+rope, K/V rows",
        "K/V bfp16 chunks", "q pack", "attention", "o pack", "h pack", "residual", "y/o sync", "lm_head"};
    std::array<double, STAGES> us{};
    long tokens = 0;
    long calls = 0;

    void reset() {
        us.fill(0.0);
        tokens = 0;
        calls = 0;
    }
    double total() const {
        double t = 0.0;
        for (double v : us) t += v;
        return t;
    }
    void print(const char* tag) const {
        std::fprintf(stderr, "[bonsai prefill %s] %ld tokens, %ld calls, %.1f ms\n", tag, tokens, calls, total() / 1000.0);
        for (int s = 0; s < STAGES; s++) {
            if (us[s] > 0.0) std::fprintf(stderr, "  %-26s %9.2f ms\n", names[s], us[s] / 1000.0);
        }
    }
};

/// @brief the apps of one prefill xclbin set and the shape their sequences were built for
struct bonsai_pf_apps {
    enum mm_kind { MM_QKV = 0, MM_O, MM_UPGATE, MM_DOWN, MM_KINDS };
    /// @brief most row parts of the overlapped prefill (BONSAI_PF_PARTS)
    static constexpr int MAX_PARTS = 4;

    bool ready = false;
    std::array<npu_app, MM_KINDS> mm;
    /// @brief rows the matmul sequences were built for
    int mm_rows = -1;
    /// @brief the overlapped prefill: one matmul app set per row part, and the rows each was built for
    std::array<std::array<npu_app, MM_KINDS>, MAX_PARTS> part_mm;
    std::array<int, MAX_PARTS> part_rows = {-1, -1, -1, -1};
    /// @brief ... and one attention app per row part (its query rows only), with its start row and padded rows
    std::array<npu_app, MAX_PARTS> part_attn;
    std::array<int, MAX_PARTS> part_attn_begin = {-1, -1, -1, -1};
    std::array<int, MAX_PARTS> part_attn_rows = {-1, -1, -1, -1};
    npu_app attn;
    int attn_begin = -1;
    int attn_rows = -1;

    /// @brief the attention sequences bake MAX_L into the K/V addresses: rebuild them all on next use
    void invalidate_attn() {
        attn_begin = -1;
        attn_rows = -1;
        part_attn_begin.fill(-1);
        part_attn_rows.fill(-1);
    }
};

/// @brief the array side of the NPU prefill: apps, their sequences and the BOs they read and write
struct bonsai_prefill_state {
    using mm_kind = bonsai_pf_apps::mm_kind;
    static constexpr int ATTN = bonsai_pf_apps::MM_KINDS;

    /// @brief prefill_overlay.xclbin (the default) and the two separate xclbins (BONSAI_PREFILL_OVERLAY=0,
    ///        or after an overlay run failed: then for the rest of the process)
    bonsai_pf_apps ovl;
    bonsai_pf_apps plain;
    bool ovl_failed = false;
    npu_app_manager* ovl_mgr = nullptr;
    /// @brief BONSAI_PROFILE: the overlay's run and switch costs were measured once
    bool ovl_probed = false;

    /// @brief piece capacity in rows (a multiple of 512)
    int cap = 0;
    /// @brief the serial prefill's matmul input and output (allocated on its first use)
    buffer<u8> x_tiles;
    buffer<bf16> y;
    buffer<u8> q_tiles;
    buffer<bf16> o;
    /// @brief the overlapped prefill (BONSAI_PF_OVERLAP): one matmul input and output BO per row part, so the
    ///        host never touches a BO that a run in flight binds (allocated on first use)
    struct part_bos {
        buffer<u8> x;
        buffer<bf16> y;
        buffer<u8> q_tiles;
        buffer<bf16> o;
    };
    std::vector<part_bos> parts;
    /// @brief rows one part holds (a multiple of 512)
    int part_cap = 0;

    /// @brief host rows of one piece (the host never writes a BO the array writes): the residual stream,
    ///        q|k|v after q/k norm + RoPE, the host attention's output, the bf16 cos|sin per row, 1 / rms per row
    std::vector<bf16> hidden;
    std::vector<bf16> qkv;
    std::vector<bf16> o_host;
    std::vector<bf16> rope_tab;
    std::vector<float> inv_rms;

    bonsai_prefill_profile prof;
};

#endif  // __BONSAI_PREFILL_HPP__
