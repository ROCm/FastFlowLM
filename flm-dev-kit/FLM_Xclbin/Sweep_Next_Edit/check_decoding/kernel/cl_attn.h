// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __CL_ATTN_H__
#define __CL_ATTN_H__

#include "model_spec.h"

#ifndef CL_ROWS
#define CL_ROWS 9
#endif

constexpr int ATT_ROWS = CL_ROWS;
constexpr int ATT_HPC = Q_HEADS_PER_CU;
constexpr int ATT_LANES = ATT_ROWS * ATT_HPC;
constexpr int ATT_GROUPS = (ATT_LANES + 7) / 8;
constexpr int ATT_LANES_PADDED = (ATT_GROUPS * 8 + 15) / 16 * 16;
constexpr int ATT_DB = DH / 8;

constexpr int ATT_S_C = ATT_GROUPS * 8 * 16;
constexpr int ATT_S_INFO = ATT_S_C + ATT_GROUPS * 8 * 2;
#ifndef CL_ATTN_QKB
#define CL_ATTN_QKB 0
#endif

// CL_ATTN_QKB >= 4 (0.5B): the S buffer also carries the fp32 scores [lane][16] and the old and new max per lane;
// the kv core does the exp part of the update.
constexpr int ATT_S_SC = ATT_S_INFO + 16;
constexpr int ATT_S_MO = ATT_S_SC + ATT_LANES_PADDED * 32;
constexpr int ATT_S_MN = ATT_S_MO + ATT_LANES_PADDED * 2;
constexpr int ATT_S_SIZE = CL_ATTN_QKB >= 4 ? ATT_S_MN + ATT_LANES_PADDED * 2 : ATT_S_INFO + 16;

#ifndef CL_ATTN_FAST
#define CL_ATTN_FAST 0
#endif

#ifndef CL_ATTN_FAST_KV
#define CL_ATTN_FAST_KV 0
#endif

#if CL_ATTN_FAST
// One mmul<8,8,8,bf16> operand after aie_api's bfp16 emulation (aie2p/mmul_bf16_bf16.hpp), kept in memory so it is
// converted once and used many times: mantissas and exponents in two arrays.
struct bfp_tiles {
    v64int8 *m;
    v8int8 *e;
    inline v64bfp16ebs8 get(int i) const {
        v64bfp16ebs8 t;
        t.mantissa = m[i];
        t.exponent = e[i];
        return t;
    }
    inline void put(int i, v64bfp16ebs8 t) {
        m[i] = t.mantissa;
        e[i] = t.exponent;
    }
};

/// A operand [8 rows][8 reduce]: the emulation's `accum<accfloat, 64> acc_a(a); to_v64bfp16ebs8(acc_a)`.
inline v64bfp16ebs8 bfp_a(aie::vector<bf16, 64> a) {
    aie::accum<accfloat, 64> acc_a(a);
    return ::to_v64bfp16ebs8(acc_a);
}

/// B operand given already transposed, [8 cols][8 reduce]: the emulation's `mul_elem_64(bt, ones)`, then bfp16.
inline v64bfp16ebs8 bfp_bt(aie::vector<bf16, 64> bt) {
    aie::accum<accfloat, 64> acc_b = ::mul_elem_64(bt, ::concat(::broadcast_one_to_v32bfloat16(), ::broadcast_one_to_v32bfloat16()));
    return ::to_v64bfp16ebs8(acc_b);
}

/// The emulation's mac: acc + a.b with the accumulator kept (zero = false, as every decode mmul here).
inline aie::accum<accfloat, 64> bfp_mac(v64bfp16ebs8 a, v64bfp16ebs8 b, aie::accum<accfloat, 64> acc) {
    return ::mac_8x8_8x8T_conf(a, b, acc, false, 0, 0);
}
#endif

#ifndef CL_ATTN_PROF
#define CL_ATTN_PROF 0
#endif

#if CL_ATTN_PROF
// Profiling build only: core timer (needs the host to set bit 0 of 0x32038 on the tile first).
inline uint32_t prof_now() { return (uint32_t)read_tm(0x340F8); }
#define PROF_DECL uint32_t prof_t = prof_now(), prof_wait = 0, prof_comp = 0;
#define PROF_WAIT_DONE { uint32_t n = prof_now(); prof_wait += n - prof_t; prof_t = n; }
#define PROF_COMP_DONE { uint32_t n = prof_now(); prof_comp += n - prof_t; prof_t = n; }
#else
#define PROF_DECL
#define PROF_WAIT_DONE
#define PROF_COMP_DONE
#endif

inline int att_row_len(int p0, int t) { return p0 + 1 + t; }
// lane -> row as a table: lane / 3 compiles to a software division call on the core.
struct att_lane_rows_t {
    int row[ATT_LANES_PADDED];
    constexpr att_lane_rows_t() : row() {
        for (int i = 0; i < ATT_LANES_PADDED; i++) row[i] = i / ATT_HPC;
    }
};
constexpr att_lane_rows_t att_lane_rows{};
inline int att_lane_row(int lane) { return att_lane_rows.row[lane]; }
inline int att_chunks(int n) { return (n + 15) / 16; }

#endif
