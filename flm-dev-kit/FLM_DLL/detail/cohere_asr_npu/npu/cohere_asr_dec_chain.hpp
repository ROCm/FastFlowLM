// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_dec_chain.hpp
/// \brief The decoder's batched step with every operation on the NPU, in one hardware context, as one runlist per step.
///
/// FLM_Xclbin/cohere_asr/dec_one is the decoder's design: the product kernel (gemm_bf16) on the array columns 0-3 and the
/// row operations (dec_rows) on the columns 4-7, side by side, so a step alternates them without switching apps. Its
/// build gives cohere_dec.xclbin (the context) and a cohere_dec.switches without switches. A step for the slots (decoding
/// rows, one chunk each) is 26 products (exact_a; one strip of 16 rows per core for <= 16 slots) and, between them, the
/// dec_rows calls: norms and residuals, QK norm + RoPE, self-attention over bf16 key / value caches that stay on the
/// device, cross-attention over each slot's encoder keys / values, SwiGLU, the LM head's argmax. Per step the host writes
/// the slots' embedding rows, RoPE rows and key ranges and reads their next ids. The calls that follow each other without
/// depending on the step's window or slots are one run (one sequence): a step is 17 runs, 9 fixed ones and each layer's
/// two attentions. (With the earlier package of two apps,
/// FLM_Xclbin/cohere_asr/dec_chain's cohere_dec.switches, the same step runs with 50 control-packet switches.)
///
/// The caller keeps the control loop (prompt, end of sequence, which chunk a slot takes):
///     set_audio(slot, enc, n)            the slot starts a chunk at position 0 (cross keys / values computed on the host), or
///     cross(layer, r) + cross_finish(r, rows) + set_cross_rows(slot, n, r)   the same with the keys / values written by
///                                        someone else (the encoder's pass) into ring slot r
///     step(tokens, ids)                  tokens[s]: the token slot s feeds at its next position (< 0: the slot idles);
///                                        ids[s]: the argmax of its logits (untouched for idle slots)
/// A step costs about 5.7 ms (the products: 83 MB of weights through 4 columns at 4 GB/s each) plus the busy slots'
/// attention: about 0.45 ms per layer for every 4 busy slots with 438 encoder rows. Slots that are not busy cost nothing.
///
/// Cross keys / values, the contract with whoever writes them: per layer one bf16 device buffer of ring() slots (the
/// decoding slots and the chunks encoded ahead of them: a slot reads the ring slot set_cross_rows() gives it); ring slot r
/// starts at element r * CROSS_SLOT_ELEMS (CROSS_SLOT_ROWS rows: an encoder product writes whole rounds of 256); row j of a
/// slot is 2048 elements [K' 1024 | V 1024], K' = the cross-attention's k_proj output after its per-head RMSNorm (k_norm;
/// 8 heads of 128, head h at 128 h), V = v_proj's output, both rounded to bf16; at most MAX_ENC_ROWS rows; row n must be
/// readable when n is odd (rows are read in pairs). A writer on the device writes K (before k_norm) and V, then runs
/// cross_finish()'s calls in the same context, which leave K' in place.
#pragma once
#include <memory>
#include <mutex>
#include <string>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"

class cohere_asr_dec_chain {
public:
    static constexpr int MAX_SLOTS = 64;
    static constexpr int MAX_ENC_ROWS = 448;
    static constexpr int MAX_POSITIONS = 479;   ///< tokens of a chunk (prompt + generated)
    static constexpr int CROSS_SLOT_ROWS = 512;
    static constexpr size_t CROSS_ROW_ELEMS = 2048, CROSS_SLOT_ELEMS = (size_t)CROSS_SLOT_ROWS * CROSS_ROW_ELEMS;

    /// \param mgr the app manager of the package holding the decoder: cohere_dec.xclbin (dec_one, or the apps gemm and dec),
    ///        or the encoder's cohere_enc.xclbin with dec_one as its app dec (one context for both; a context without
    ///        preemption: the steps are runlists)
    /// \param switches that package's switches (cohere_dec.switches, cohere_enc.switches)
    /// \param safetensors the checkpoint's model.safetensors
    /// \param slots chunks decoded together, 1 ... MAX_SLOTS (the device buffers are sized for it: about 12 MB per slot)
    /// \param npu_lock held while a step runs on the device (optional)
    /// \param ring cross slots, >= slots (0: slots): the chunks being decoded and those encoded ahead (8 MB each)
    /// \param rows_rtp the dec_rows cores' RTP buffer address in the package (its .rtp file; 0: the default of the design)
    /// \param one_app the package's app dec is dec_one among other apps (each step starts with cold_dec). Without it the
    ///        package is dec_one's own (its switches file has no gemm_then_dec) or the two apps gemm and dec
    cohere_asr_dec_chain(npu_app_manager* mgr, const std::string& switches, const std::string& safetensors, int slots,
                         std::mutex* npu_lock = nullptr, int ring = 0, int rows_rtp = 0, bool one_app = false);
    ~cohere_asr_dec_chain();
    cohere_asr_dec_chain(const cohere_asr_dec_chain&) = delete;
    cohere_asr_dec_chain& operator=(const cohere_asr_dec_chain&) = delete;

    int slots() const;
    int ring() const;
    /// slot takes a new chunk: its encoder output [n][768] (after the encoder's final norm) -> bridge, cross keys / values on
    /// the host, written to the device (to ring slot `slot`); the slot's position goes back to 0
    void set_audio(int slot, const float* enc, int n);
    /// where ring slot r's cross keys / values of a layer go (see the top): buffer and first element
    struct cross_target {
        buffer<u16>* buf;
        size_t first_elem;
    };
    cross_target cross(int layer, int r);
    /// the calls that finish ring slot r's first `rows` rows (a multiple of 256) on the device once K and V are there: k_norm
    /// on K in place. New runs (for one runlist) with the app each runs in; the caller puts the package's switches between.
    void cross_finish(int r, int rows, std::vector<std::pair<std::string, flm_rt::run>>& runs);
    /// the slot's cross keys / values are on the device (in ring slot r; < 0: the slot's own) for n encoder rows: its
    /// position goes back to 0
    void set_cross_rows(int slot, int n, int r = -1);
    /// one step for all slots; tokens, ids: [slots()]
    void step(const int* tokens, int* ids);
    /// the slot's next position
    int position(int slot) const;

    /// seconds since construction: in step() on the device, on the host around it (of it making sequences), in set_audio()
    struct timing { double device = 0, host = 0, sequences = 0, audio = 0; long steps = 0; };
    timing total_timing() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
