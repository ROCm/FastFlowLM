// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
/// \file qwen3_6_moe_registers.h
/// \brief soft registers on the aie4 Qwen3.6 engine: caller-given bf16 rows run through the whole model in
///        place of token embeddings, their final hidden states read back, no lm_head, and an exact discard after.
/// \note Plain C, as flm_state_api.h: the engine library exports qwen3_6_moe_register_api(); the table's calls take
///       the engine (the causal_lm * flm_engine_create returned). Nothing here is called by FLM's own requests: an
///       engine whose table is never used runs exactly as without it. Rows are bf16 as uint16_t, D = hidden_size().
///       Calls return -1 (or a negative ms) on an error, never throw. `version` grows when a call is added at the
///       end; a caller must not call past `struct_size`.
///
///       The hidden state h' is the final layer's output before the final RMSNorm: h' = bf16(h + moe_out), the
///       rows the final norm reads (bit-identical between the prefill and the decode kernels). x = rmsnorm(h') *
///       final_norm_weight() is what lm_head reads.
///
///       Paths (R7): a call of n rows runs as prefill chunks, decoded tokens, or a mix (the engine's fastest
///       schedule). Both give the same h' definition but different numerics (prefill mm / dqmm vs decode mvm):
///       pin one for training with `path`.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QWEN3_6_MOE_REGISTER_API_VERSION 1

enum qwen3_6_moe_register_path {
    QWEN3_6_MOE_PATH_AUTO = 0,    ///< the engine's fastest schedule (chunks and decoded tokens mixed)
    QWEN3_6_MOE_PATH_PREFILL = 1, ///< prefill chunks only (n < 3 rows are decoded: a chunk needs 3 valid rows)
    QWEN3_6_MOE_PATH_DECODE = 2,  ///< one decoded token a row
};

typedef struct qwen3_6_moe_register_table {
    uint32_t version;     ///< QWEN3_6_MOE_REGISTER_API_VERSION the library was built with
    uint32_t struct_size; ///< sizeof(qwen3_6_moe_register_table) the library was built with

    int (*hidden_size)(void *engine);                         ///< D (2048)
    int (*final_norm_weight)(void *engine, uint16_t *out);    ///< the final RMSNorm weight [D]
    int (*embed_row)(void *engine, int id, uint16_t *out);    ///< token `id`'s embedding [D]

    /// P1+P2+P3 in one call: `rows` [n][D] at the end of the context, through every layer, no lm_head, no token
    /// sampled; their h' into `hidden` [n][D]. The context grows by n (reg_rewind takes it back).
    /// The first call that may decode a row (path AUTO or DECODE, or n < 3) builds the engine's decode program
    /// without lm_head once (a new ELF, as a context grow: about a second; FLM's runs never build it).
    /// Returns the call's ms, or < 0 on an error.
    double (*forward_rows)(void *engine, const uint16_t *rows, int n, int path, uint16_t *hidden);

    /// Ids [base_id, base_id + n_rows) of FLM's prefill()/forward() read these rows (copied) instead of the
    /// embedding table; base_id + n_rows <= the vocabulary size. n_rows 0 clears the table.
    int (*set_register_table)(void *engine, const uint16_t *rows, int n_rows, int base_id);
    /// prefill() keeps the h' of its last `last_n` rows (0: off); skip_lm_head: prefill() returns no logits
    int (*set_hidden_capture)(void *engine, int last_n, int skip_lm_head);
    /// forward() appends each token's h' (on 0: off); skip_lm_head: forward() runs no lm_head and returns no
    /// logits (the first such call builds the decode program without lm_head, as forward_rows)
    int (*set_decode_capture)(void *engine, int on, int skip_lm_head);
    /// the rows captured since the last set_*_capture or prefill() (up to max_rows) into out [rows][D]; the row count
    int (*captured_hidden)(void *engine, uint16_t *out, int max_rows);

    /// P4: the live context (DeltaNet conv and state, length, M-RoPE offset) saved apart from any prefix-cache
    /// state; returns the length saved
    int (*reg_snapshot)(void *engine);
    /// back to the snapshot: DeltaNet state, length and offset restored, the K/V rows written since zeroed. The
    /// snapshot stays: rewind again after the next pass. Returns the length, -1 without a snapshot
    int (*reg_rewind)(void *engine);

    /// check: the final norm and lm_head of one h' row (`row` [D]) into `logits` [vocabulary] (the prefill path's
    /// final program); returns the vocabulary size
    int (*logits_from_hidden)(void *engine, const uint16_t *row, uint16_t *logits);
} qwen3_6_moe_register_table;

/// the table of this engine; NULL if `engine` is not an aie4 qwen3_6_moe_npu
const qwen3_6_moe_register_table *qwen3_6_moe_register_api(void *engine);

#ifdef __cplusplus
}
#endif
