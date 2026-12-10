// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_chain.hpp
/// \brief The encoder's Conformer blocks with every operation on the NPU, in one hardware context, as one runlist.
///
/// FLM_Xclbin/cohere_asr/encoder_switches makes the encoder's kernels apps of one aie2p-launchlib package: cohere_enc.xclbin
/// (the gemm app's xclbin: the context) and cohere_enc.switches (the control-packet switches between apps, ~0.12 ms each
/// instead of ~3.7 ms for a context switch). A block is 17 calls, which read each other's outputs from device buffers:
/// 8 products (gemm_bf16 with exact_a: x keeps its bf16 precision), the attention core and 8 row operations (the norms
/// with their residuals, SwiGLU, QK norm + RoPE, the conv module's GLU / depthwise conv / BatchNorm / SiLU). The host
/// writes the first block's input and reads the last block's output, nothing in between: blocks first..last are one
/// window, [cold_<app>, call, (switch,) call, ...], cut after each block whose output is asked for (each part its own
/// window, the host reading that block's output in between).
///
/// The calls' sequences depend on the token count (the row operations' and the attention's rows, the RoPE tables of the
/// QK norm): a plan (sequences, runs, windows) is made per (n, first, last, cut points) and the last few are kept. The
/// chunks of a recording mostly differ in length (each ends at its quietest 0.1 s), so the engine has prepare() make the
/// next chunk's plan on another thread while the NPU runs this one. Rows of the device buffers past n are zeroed before
/// each pass, so a pass depends on its own input only. At most MAX_ROWS tokens (41 s of audio; the feature extractor's
/// chunks are at most 35 s).
///
/// encode() is the whole encoder side as one window from the features: the subsampler (FLM_Xclbin/cohere_asr/subsample's
/// convolutions, its products on gemm_bf16, rowops' SiLU), the blocks, the final norm (the last block's residual norm with
/// the final norm's weight), the decoder's cross-attention keys and values (bridge, the 4 layers' k_proj / v_proj, each
/// head written to its own [rows][128] block) and, timed, the alignment heads' products: the timestamp head's logits
/// from block 8, the boundary head's projections (block 18's, per spectrogram frame, plus the features' Conv1d read as
/// overlapping rows) summed by rowops. The host writes the features and reads only what it asks for.
///
/// encode_pcm() puts the feature extractor in front of it when the package has the melfe app: the host writes the samples
/// (fp32) and the pass makes the features on the NPU (melfe PRE: the plan's dither noise, preemphasis, the samples as bf16
/// hi / lo pairs; the STFT as one gemm call over overlapping rows of them; melfe LOGMEL and NORM), as cohere_asr_mel's to
/// bf16 rounding. COHERE_ASR_MEL_NPU=0: no encode_pcm().
///
/// encode_pcm_to() leaves the chunk on the device for the decoder and the aligner in the same context (the package has the
/// decoder's apps; attach_decoder()): a ring of slots, one per chunk between its pass and its alignment. The pass writes
/// the decoder's cross keys / values into its cross caches at the chunk's ring slot and runs the decoder's k_norm calls
/// there (cohere_asr_dec_chain::cross_finish), and, timed, the heads' logits into this chain's ring slot (ring_logits()).
/// The plan's windows are cut where a call writes into the slot: those calls are runs of their own per (plan, slot).
#pragma once
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "cohere_asr_gemm_npu.hpp"
#include "cohere_asr_blocks.hpp"
#include "cohere_asr_align_npu.hpp"

class cohere_asr_dec_chain;

class cohere_asr_chain : public cohere_asr_blocks {
public:
    static constexpr int MAX_ROWS = 512;
    /// \param mgr the app manager of cohere_enc.xclbin (a context without preemption: the passes are runlists)
    /// \param switches cohere_enc.switches
    /// \param safetensors the checkpoint's model.safetensors
    /// \param gemm a cohere_asr_gemm_npu on mgr made with bf16_x: it packs the blocks' weights (add_weight) and keeps running
    ///        the other products (the subsampler's); its calls get their window here (cold_gemm)
    /// \param npu_lock held during a pass: the gemm's lock
    cohere_asr_chain(npu_app_manager* mgr, const std::string& switches, const std::string& safetensors, cohere_asr_gemm_npu& gemm,
                     std::mutex* npu_lock, int layers = 24);
    ~cohere_asr_chain() override;
    cohere_asr_chain(const cohere_asr_chain&) = delete;
    cohere_asr_chain& operator=(const cohere_asr_chain&) = delete;

    /// blocks first..last in place on x [n][768] (bf16 values in fp32); kept[k]: the output of block keep[k]
    /// (first <= keep[k] <= last), before the final norm
    void run(float* x, int n, int first, int last, const std::vector<int>& keep, std::vector<std::vector<float>>& kept) override;
    int max_tokens() const override { return MAX_ROWS; }
    /// makes run()'s plan for these arguments on a thread of its own (no-op when it is kept or being made): the next
    /// chunk's, while this one runs on the NPU (making a plan takes 25 ms unloaded, 100-200 ms when the decoder holds the cores)
    void prepare(int n, int first, int last, const std::vector<int>& keep);
    int layers() const;

    /// encode()'s outputs, `what` a set of these
    enum : int { ENC = 1, CROSS = 2, TIMED = 4, SUB = 8 /* test: the subsampler alone, its output in enc */, FEAT = 16,
                 RING = 32 /* encode_pcm_to(): CROSS and TIMED stay on the device */ };
    struct pass_out {
        int frames = 0, tokens = 0;
        std::vector<float> enc;         ///< ENC: [tokens][768], the encoder output (after its final norm)
        std::vector<float> mel;         ///< FEAT: the features the pass read [frames][128] (encode_pcm()'s own)
        std::vector<uint16_t> ck, cv;   ///< CROSS: the decoder's cross-attention keys (k_norm applied) and values, bf16 bits
                                        ///< [layer][head][tokens][128]
        std::vector<float> ctc;         ///< TIMED: the timestamp head's logits [tokens][ctc_stride()]
        std::vector<float> bnd;         ///< TIMED: the boundary head's logits [frames][2] (the package has the bnorm app)
        std::vector<float> bnd_x;       ///< TIMED without the bnorm app: the boundary head's input [frames][256] (its blocks
                                        ///< are then the host's: cohere_asr_align_heads::boundary_from_input)
    };
    /// the encoder side of one chunk in one pass from its features mel [frames][128] (read as bf16)
    void encode(const float* mel, int frames, int what, pass_out& out);
    /// encode()'s plan for (frames, what) on a thread of its own, as prepare()
    void prepare_encode(int frames, int what);
    /// encode() can make these outputs (the package has the subsampler app, the checkpoint the heads / the decoder)
    bool can_encode(int what) const;
    /// encode() from the chunk's samples [n] (16 kHz): its features made in the same pass (frames n / 160)
    void encode_pcm(const float* samples, size_t n, int what, pass_out& out);
    /// encode_pcm()'s plan (and its dither noise) for (n, what) on a thread of its own
    void prepare_encode_pcm(size_t n, int what);
    /// encode_pcm() is there (the package has the melfe app)
    bool can_encode_pcm() const;
    /// the most frames encode() takes (MAX_ROWS tokens)
    static constexpr int MAX_FRAMES = 8 * MAX_ROWS;
    /// the timestamp head's classes, padded: the row pitch of pass_out::ctc
    int ctc_stride() const;

    /// the decoder (on this package's manager: the same context) whose cross caches encode_pcm_to() writes: its ring of
    /// slots sizes this chain's logits slots
    void attach_decoder(cohere_asr_dec_chain* dec);
    /// encode_pcm_to() is there (encode_pcm(), a decoder attached, the checkpoint has the decoder and the heads)
    bool can_encode_to() const;
    /// encode_pcm(samples, n, what | RING) into ring slot `slot`: the decoder's cross keys / values (CROSS, k_norm applied,
    /// the slot's rows in whole rounds of 256) and the heads' logits (TIMED) stay on the device; out gets frames and tokens
    void encode_pcm_to(const float* samples, size_t n, int what, int slot, pass_out& out);
    /// the logits of ring slot `slot` (a chunk of `tokens` tokens and `frames` frames) as the NPU aligner reads them
    cohere_asr_align_npu::logits ring_logits(int slot, int tokens, int frames);
    /// the same read to the host (pass_out's ctc, bnd): the host aligner's, when the chunk is past the NPU aligner's limits
    void ring_logits_host(int slot, int tokens, int frames, std::vector<float>& ctc, std::vector<float>& bnd);
    /// another app of the package for someone else's calls in this context (the aligner's): the kernel that puts it on
    /// the array, cold_<app>, for their windows; empty when the package has no such app
    std::function<flm_rt::run()> cold_window(const std::string& app);
    /// the RTP buffer address of a package app (its .rtp line: app, or app.family for an app of two kernels, e.g.
    /// dec.rtp_dec_rows), -1 when the package has no such app or line
    int app_rtp(const std::string& app) const;

    /// the last run() / encode(): seconds making its plan (0 when kept), on the device (the windows), on the host (in, out)
    struct timing { double plan = 0, device = 0, host = 0; };
    timing last_timing() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    /// encode() (mel) or encode_pcm() (pcm, samples); RING: into ring slot `slot`
    void encode_any(const float* mel, const float* pcm, size_t samples, int frames, int what, pass_out& out, int slot = -1);
};
