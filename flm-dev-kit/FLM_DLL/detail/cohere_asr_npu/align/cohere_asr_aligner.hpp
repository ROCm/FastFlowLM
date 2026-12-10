// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_aligner.hpp
/// \brief Word times of one chunk's transcript, as transformers' CohereAsrV2Processor.align_word_timestamps (one text per row):
///        the words' CTC labels force-aligned (torchaudio.functional.forced_align) on the word timestamp head's frames (80 ms),
///        then each word's start and end moved to the spectrogram frame (10 ms) the word boundary head prefers near them
///        (_place_word_boundaries).
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cohere_asr_align {

/// a word of the transcript and its CTC labels (none for punctuation only: such words are not timed)
struct word_labels {
    std::string text;
    std::vector<int> labels;
};

struct timed_word {
    std::string text;
    double start = 0, end = 0;   // seconds from the chunk's start
};

struct params {
    int blank = 14964;          // the alignment tokenizer's word-start marker, after the classes
    int subsampling = 8;        // spectrogram frames per frame of the word timestamp head
    double hop = 0.01;          // seconds per spectrogram frame
    int window = 48;            // word_boundary_window_frames
    double penalty = 0.05;      // word_boundary_penalty
    int min_duration = 6;       // word_boundary_min_duration_frames
};

struct result {
    std::vector<timed_word> words;   // the words with labels, in order (all of them, or none when the alignment failed)
    std::string error;               // empty, or what went wrong (the processor's alignment_error)
};

/// torchaudio's forced_align (CPU, float): the class of each of the T frames on the best CTC path of `targets`.
/// log_probs [T][C] (the log-softmax, or the logits less any constant per frame: the same path); targets and blank are
/// classes (columns). Empty when T is too short for the targets.
std::vector<int> forced_align(const float* log_probs, int T, int C, const std::vector<int>& targets, int blank);

/// torchaudio's merge_tokens: [start, end) frames of each run of one non-blank label
std::vector<std::pair<int, int>> merge_tokens(const std::vector<int>& path, int blank);

/// _place_word_boundaries: the start and end frame of each word near its anchors (frames), or false when no placement
/// keeps the constraints. Scores are log-sigmoids per position. The sums are in fixed point (placement_fixed: 2^-32 units,
/// exact), where transformers sums float64: the same placement but when two placements score within ~1e-9, and the NPU
/// aligner's to the bit.
bool place_word_boundaries(const std::vector<float>& start_scores, const std::vector<float>& end_scores,
                           const std::vector<std::pair<int, int>>& anchors, int window, double penalty, int min_duration,
                           std::vector<std::pair<int, int>>& out);
/// a score in the placement's fixed point: score 2^32 rounded to nearest even, |score| clamped to 2^16
int64_t placement_fixed(float score);
/// penalty d in the placement's fixed point
int64_t placement_penalty(double penalty, int d);

/// _align_row: the words of one chunk timed on its head logits.
///   ctc_logits    [frames][stride] word timestamp head logits (the first `classes` columns; less each frame's largest here), at least
///                 ceil(valid / subsampling) frames
///   boundary      [valid][2] word boundary head logits (start, end), or nullptr for the CTC times alone
///   valid         spectrogram frames of the chunk
result align_row(const std::vector<word_labels>& words, const float* ctc_logits, int ctc_frames, int classes, int stride,
                 const float* boundary, int valid, const params& p = {});

}  // namespace cohere_asr_align
