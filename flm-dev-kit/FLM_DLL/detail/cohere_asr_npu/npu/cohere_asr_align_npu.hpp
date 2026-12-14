// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_align_npu.hpp
/// \brief The word alignment (align/cohere_asr_aligner.cpp, align_row) on one core of the NPU: FLM_Xclbin/cohere_asr/align.
///
/// The kernel reads the two timestamp heads' logits where they are on the device (bf16) and returns the words' frames:
/// the forced alignment's Viterbi pass, its path, the boundary placement. Its arithmetic is the host aligner's (fp32
/// emissions less each frame's largest, the placement in the host's fixed point over its float log-sigmoids), so the
/// same logits give the same frames. The host keeps what needs no logits: the labels, the frames' split, the words'
/// assembly.
///
/// Limits (beyond them align() returns false and the caller aligns on the host): 511 CTC labels, 512 distinct classes,
/// 252 timed words, a window of 63 frames, 1024 head frames.
#pragma once
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "../align/cohere_asr_aligner.hpp"

class cohere_asr_align_npu {
public:
    /// the logits on the device
    struct logits {
        buffer<u16>* ctc = nullptr;        ///< word timestamp head [frames][pitch] bf16, the first `classes` columns
        size_t ctc_offset = 0;             ///< bf16 elements
        uint32_t pitch = 0;
        /// 0: the rows above; else the classes in groups of 128 this many elements apart, a group [frames][pitch] (the
        /// encoder pass's CTC output: pitch 128, group stride R 256 128)
        uint32_t ctc_group_stride = 0;
        int frames = 0;
        int classes = 0;
        buffer<u16>* boundary = nullptr;   ///< word boundary head [valid][2] bf16
        size_t boundary_offset = 0;        ///< bf16 elements, even
        uint32_t boundary_pitch = 2;       ///< bf16 elements from a frame's (start, end) to the next's (the pass's: 128)
        int valid = 0;                     ///< spectrogram frames
    };

    /// \param mgr the app manager of align.xclbin, or of a package holding the align app (then set_window)
    /// \param npu_lock held during a call
    cohere_asr_align_npu(npu_app_manager* mgr, std::mutex* npu_lock = nullptr);
    ~cohere_asr_align_npu();
    cohere_asr_align_npu(const cohere_asr_align_npu&) = delete;
    cohere_asr_align_npu& operator=(const cohere_asr_align_npu&) = delete;

    /// in a package: the kernel that puts the align app on the array (cold_align); each call is then a runlist
    /// [window(), call] under the array lock
    void set_window(std::function<flm_rt::run()> window);

    /// the words of one chunk timed as cohere_asr_align::align_row on the same logits (rounded to bf16); false when the
    /// chunk is past the kernel's limits. last_row: the Viterbi pass's last row (a test of its arithmetic)
    bool align(const std::vector<cohere_asr_align::word_labels>& words, const logits& in, cohere_asr_align::result& r,
               const cohere_asr_align::params& p = {}, std::vector<float>* last_row = nullptr);
    /// the same with the logits on the host, as align_row takes them (bf16 values; rounded to bf16 otherwise): copied to
    /// the aligner's own buffers first
    bool align(const std::vector<cohere_asr_align::word_labels>& words, const float* ctc_logits, int ctc_frames, int classes,
               int stride, const float* boundary_logits, int valid_frames, cohere_asr_align::result& r,
               const cohere_asr_align::params& p = {});

    /// seconds on the device of the last align()
    double last_device_seconds() const;
    /// the core cycles at the end of the phases (Viterbi pass, path, table, placement) of the last align() with last_row
    std::vector<uint32_t> last_cycles() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
