// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file hybrid_state.hpp
/// \brief hybrid_engine_state + hybrid_state_api<Engine>: the saved context of a model that mixes recurrent and
///        full-attention layers, and the flm_state_api table that hands it to a caller as an opaque flm_state
/// \note The Qwen3.5 / Qwen3.6 family keeps, per linear-attention layer, one fixed-size recurrent state, and per
///       full-attention layer one K row and one V row per position, plus a position counter (`general_token_idx`)
///       that runs on its own once pictures are in the context. The engine fills and replays it; the caller never
///       sees this type, only the flm_state handle (flm_state_api.h). Nothing here knows the live cache layout.
#pragma once
#include <memory>
#include <typeinfo>
#include <vector>

#include "flm_state_api.h"
#include "utils/state_stream.hpp"
#include "causal_lm.hpp"
#include "buffer.hpp"
#include "typedef.hpp"

/// \brief keeps a class's vtable and typeinfo inside the engine library that compiled it
/// \note Every engine library has its own copy of a state class with inline virtuals. Exported, the copies are one
///       symbol in the process (flm links all engine libraries), and a library built from an older header (fewer
///       virtuals) would hand its vtable to the others.
#if defined(__GNUC__)
#define FLM_ENGINE_LOCAL __attribute__((visibility("hidden")))
#else
#define FLM_ENGINE_LOCAL
#endif

class FLM_ENGINE_LOCAL hybrid_engine_state {
public:
    /// \param fixed_bytes host bytes of the recurrent state, summed over the linear layers
    /// \param row_bytes   host bytes of one saved K/V row, summed over the attention layers (K and V)
    hybrid_engine_state(size_t fixed_bytes, size_t row_bytes) : fixed_bytes_(fixed_bytes), row_bytes_(row_bytes) {}
    /// \note virtual: an engine with more state than this (qwen3_8mtp) derives from the class and is deleted through the base pointer
    virtual ~hybrid_engine_state() = default;

    /// \brief set by the engine once it has filled the buffers below
    bool filled = false;
    /// \brief context length the state was read at
    int context_length = 0;
    /// \brief first position whose attention K/V rows the state holds (0 = all of them)
    int kv_from = 0;
    /// \brief position counter of the rope (differs from context_length once images are in the context)
    int general_token_idx = 0;
    /// \brief format of the rows in kv_k/kv_v (see the kKv* tags below); 0 = the state was never read
    /// \note The snapshot ABI is dense bf16 rows for every cache format, and both the 16-bit slot cache and the 4-bit
    ///       plane4 cache map to it, so a width check alone cannot tell a state of one cache from the other's. An engine
    ///       refuses a state whose word is not its own; the day a packed or an on-disk state exists, this is what makes a
    ///       mix detectable instead of silent garbage. Cheap now, impossible to retrofit once files exist.
    uint32_t kv_format = 0;
    /// \brief which cache format produced those rows: `kKvSourceSlot` or `kKvSourcePlane4`
    /// \note Both are bf16, so this word is precision provenance (what the source could represent), not a wire format.
    uint32_t kv_source = 0;
    /// \brief "BF16": dense, dequantised bf16 rows, DK for K and DV for V
    static constexpr uint32_t kKvRowsBf16 = 0x42463136u;
    /// \brief the 16-bit slot cache (FLM_TQ4 unset, or the plain bf16 cache): 4096 B per row per plane
    static constexpr uint32_t kKvSourceSlot = 0x56340000u;   // "V4\0\0"
    /// \brief the 4-bit plane (FLM_TQ4_PLANE4=1): 1056 B per key, rows dequantised for the snapshot
    static constexpr uint32_t kKvSourcePlane4 = 0x50340000u; // "P4\0\0"
    std::vector<buffer<bf16>> state; ///< indexed by layer; empty for attention layers
    std::vector<buffer<bf16>> kv_k;  ///< indexed by layer, (context_length - kv_from) rows of DK; empty for linear layers
    std::vector<buffer<bf16>> kv_v;  ///< same for V (rows of DV)

    /// \brief host bytes a state read at `length` with K/V rows from `from` on would hold
    size_t estimate_bytes(int length, int from) const {
        const size_t rows = length > from ? static_cast<size_t>(length - from) : 0;
        return fixed_bytes_ + rows * row_bytes_;
    }

    /// \brief write the filled state as bytes (state_save); false if it is empty or a part could not be written
    bool save(state_out& out) const {
        if (!filled) return false;
        out.pod(stream_tag()).pod(static_cast<uint64_t>(fixed_bytes_)).pod(static_cast<uint64_t>(row_bytes_))
           .pod(context_length).pod(kv_from).pod(general_token_idx).pod(static_cast<uint64_t>(state.size()));
        for (size_t i = 0; i < state.size(); i++) out.buf(state[i]).buf(kv_k[i]).buf(kv_v[i]);
        return save_more(out) && out.ok();
    }
    /// \brief fill an empty state from what save() wrote (state_load); false unless it is a state of this kind and shape
    /// \note The shape is the bytes of the recurrent state and of a row the engine built this state with: a stream of
    ///       another model, or of the same model with other layers, does not load.
    bool load(state_in& in) {
        uint64_t layers = 0;
        in.expect(stream_tag()).expect(static_cast<uint64_t>(fixed_bytes_)).expect(static_cast<uint64_t>(row_bytes_))
          .pod(context_length).pod(kv_from).pod(general_token_idx).pod(layers);
        if (!in.ok() || layers > 4096 || kv_from < 0 || context_length < kv_from) return false;
        state.assign(layers, buffer<bf16>());
        kv_k.assign(layers, buffer<bf16>());
        kv_v.assign(layers, buffer<bf16>());
        for (size_t i = 0; i < layers && in.ok(); i++) in.buf(state[i]).buf(kv_k[i]).buf(kv_v[i]);
        filled = in.ok() && load_more(in) && in.ok();
        return filled;
    }

protected:
    /// \brief what a derived class keeps besides the members above, after them in the stream
    /// \note A derived class with members of its own overrides both; one that does not cannot be saved, so a member
    ///       added later is never silently left out of a stream.
    virtual bool save_more(state_out&) const { return typeid(*this) == typeid(hybrid_engine_state); }
    virtual bool load_more(state_in&) { return typeid(*this) == typeid(hybrid_engine_state); }

private:
    /// \brief first bytes of a stream of this class ("HYB" and the stream format), so another kind of state is refused
    /// \note A function, not a static member: an ODR-used inline variable would be one object shared by every engine
    ///       library in the process.
    static constexpr uint32_t stream_tag() { return 0x01425948u; }

    size_t fixed_bytes_;
    size_t row_bytes_;
};

/// \brief the flm_state_api table of an engine class `Engine` (derived from causal_lm) that has
///        new_state() -> unique_ptr<hybrid_engine_state>, read_state(state&, kv_from), write_state(const state&)
///        and write_state_kv(const state&)
/// \param engine the causal_lm* the caller holds; nullptr unless it is an `Engine` (a lib answers only for its own)
template <class Engine>
const flm_state_api* hybrid_state_api(void* engine) {
    static const flm_state_api api = {
        FLM_STATE_API_VERSION, sizeof(flm_state_api),
        [](void* e) -> flm_state* {
            auto* eng = dynamic_cast<Engine*>(static_cast<causal_lm*>(e));
            return eng ? reinterpret_cast<flm_state*>(eng->new_state().release()) : nullptr;
        },
        [](flm_state* s) { delete reinterpret_cast<hybrid_engine_state*>(s); },
        [](void* e, flm_state* s, int kv_from) -> int {
            auto* eng = dynamic_cast<Engine*>(static_cast<causal_lm*>(e));
            return eng && s ? eng->read_state(*reinterpret_cast<hybrid_engine_state*>(s), kv_from) : -1;
        },
        [](void* e, const flm_state* s) -> int {
            auto* eng = dynamic_cast<Engine*>(static_cast<causal_lm*>(e));
            return eng && s ? eng->write_state(*reinterpret_cast<const hybrid_engine_state*>(s)) : -1;
        },
        [](void* e, const flm_state* s) -> int {
            auto* eng = dynamic_cast<Engine*>(static_cast<causal_lm*>(e));
            return eng && s ? eng->write_state_kv(*reinterpret_cast<const hybrid_engine_state*>(s)) : -1;
        },
        [](const flm_state* s) -> int { return reinterpret_cast<const hybrid_engine_state*>(s)->context_length; },
        [](const flm_state* s) -> int { return reinterpret_cast<const hybrid_engine_state*>(s)->kv_from; },
        [](const flm_state* s, int length, int from) -> size_t {
            return reinterpret_cast<const hybrid_engine_state*>(s)->estimate_bytes(length, from);
        },
        [](const flm_state* s, flm_state_write_fn write, void* ctx) -> int {
            try {
                state_out out(write, ctx);
                return s && reinterpret_cast<const hybrid_engine_state*>(s)->save(out) ? 0 : -1;
            } catch (...) {
                return -1;
            }
        },
        [](flm_state* s, flm_state_read_fn read, void* ctx) -> int {
            auto* st = reinterpret_cast<hybrid_engine_state*>(s);
            try {
                state_in in(read, ctx);
                return st && st->load(in) ? st->context_length : -1;
            } catch (...) {  // out of memory: the state stays empty
                if (st) st->filled = false;
                return -1;
            }
        },
    };
    return dynamic_cast<Engine*>(static_cast<causal_lm*>(engine)) ? &api : nullptr;
}
