// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file flm_batch_api.h
/// \brief what a server needs from an engine library to decode several requests at once, one context ("slot") each
/// \note Plain C, like flm_state_api.h: no classes, no exceptions and no allocation cross the library boundary. An
///       engine library that holds several contexts exports ONE function returning a table of these calls; a library
///       that does not export it is driven as one slot through its causal_lm calls.
///       Every call, and every causal_lm call of the same engine, comes from ONE thread (the server's NPU thread).
///       Prefill of a slot = select_slot() + the engine's own causal_lm::prefill() (vision + language prefill in
///       one block, chunked by the caller as today). Decode = decode_step() over the active slots.
///       Slot 0 is selected after load, so a caller that never uses this table sees today's engine.
///       `version` grows when a call is added at the end of the table; a caller must not call past `struct_size`.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FLM_BATCH_API_VERSION 2

typedef struct flm_batch_api {
    uint32_t version;     ///< FLM_BATCH_API_VERSION the library was built with
    uint32_t struct_size; ///< sizeof(flm_batch_api) the library was built with

    /// contexts the engine holds, >= 1; slot ids are 0 .. max_slots - 1. Fixed once the engine is loaded.
    int (*max_slots)(void* engine);
    /// tokens one slot may hold (prompt and output); the same for every slot
    int (*slot_capacity)(void* engine);
    /// length of the logits rows decode_step() writes (the engine's vocabulary)
    int (*vocab_size)(void* engine);

    /// make `slot` the context that the engine's causal_lm calls act on (prefill, forward, clear_context,
    /// set_context_length, get_current_context_length, checkpoint, restore) until the next select_slot.
    /// returns 0, or -1 for a slot outside 0 .. max_slots - 1
    int (*select_slot)(void* engine, int slot);

    /// one decode step: feed ids[i] to slots[i] at that slot's own length, for i < n (n <= max_slots, slots distinct,
    /// each slot non-empty). Each slot's length grows by one. Writes n rows of vocab_size bf16 logits, row i for
    /// slots[i], and points *logits at them (engine memory, valid until the next call on this engine).
    /// For n = 1 the row is bit-identical to causal_lm::forward() on that slot; for n > 1 row i is bit-identical to
    /// what forward() would give for slots[i] alone (rows never share an accumulator).
    /// returns 0; -1 on failure: the slots in the call are then lost and must be cleared (last_error says why)
    int (*decode_step)(void* engine, int n, const int* slots, const int* ids, const uint16_t** logits);

    /// tokens `slot` holds now
    int (*slot_length)(void* engine, int slot);
    /// empty `slot` as clear_context() empties the selected one (rows zeroed, recurrent state zeroed, length 0);
    /// the selection does not change. returns 0, or -1
    int (*slot_clear)(void* engine, int slot);

    /// why the last call that returned -1 failed; never NULL
    const char* (*last_error)(void* engine);

    // ---- version 2 ----
    /// run the vision part of a later prefill() now: the engine encodes `payload` (the pointer prefill() will get) and
    /// keeps the result, for at most `keep` payloads. A prefill() with that payload uses it instead of encoding again
    /// (the same bits) and forgets it. The payload must stay alive and unchanged until then or until vision_drop().
    /// returns 0; -1 on failure: nothing is kept for `payload` (last_error says why). May be NULL (not supported).
    int (*vision_ahead)(void* engine, const void* payload, int keep);
    /// forget what vision_ahead() kept for `payload`, or everything for NULL. returns 0. May be NULL (not supported).
    int (*vision_drop)(void* engine, const void* payload);
} flm_batch_api;

#ifdef __cplusplus
}
#endif
