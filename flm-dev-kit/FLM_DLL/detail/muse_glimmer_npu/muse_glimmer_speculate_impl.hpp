// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_speculate_impl.hpp
/// \brief muse_glimmer_npu's speculative-decoding hooks (the DFlash2 drafter, muse-glimmer1.5-dflash2:30b)
/// \note Included once, at the end of muse_glimmer_npu.cpp. Until the drafter cycle is in, every hook declines:
///       supports_speculation() is false and the frontend decodes one token at a time.
#pragma once

bool muse_glimmer_npu::supports_speculation() const { return false; }

std::vector<int> muse_glimmer_npu::speculate(int /*last_token*/, int /*max_draft*/) { return {}; }

uint64_t muse_glimmer_npu::last_speculation_prime_us() const { return 0; }

void muse_glimmer_npu::set_stop_tokens(const std::vector<int>& /*ids*/) {}

void muse_glimmer_npu::set_speculation_chooser(std::function<int(int, const float*, int)> /*chooser*/) {}

double muse_glimmer_npu::mean_accepted_length() const { return 0.0; }

double muse_glimmer_npu::draft_hit_rate() const { return 0.0; }

uint64_t muse_glimmer_npu::speculation_cycles() const { return 0; }

std::string muse_glimmer_npu::speculation_stats() const { return ""; }

std::string muse_glimmer_npu::speculation_timing() const { return ""; }

const float* muse_glimmer_npu::last_speculation_logits(int& rows, int& vocab) const {
    rows = 0;
    vocab = 0;
    return nullptr;
}

void muse_glimmer_npu::reset_speculation_stats() {}
