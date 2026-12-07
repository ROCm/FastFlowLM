// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file lfm3_speculate.cpp
/// \brief DSpark tap bookkeeping and sequential target verification.
#include "lfm3_npu_detail.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace lfm3_dspark;

speculation::speculation(const std::string& package_dir) : draft(package_dir) {
    if (const char* value = std::getenv("FLM_DSPARK_K")) {
        char* end;
        const long k = std::strtol(value, &end, 10);
        if (end != value && !*end) max_draft = static_cast<int>(std::clamp(k, 1L, static_cast<long>(kMaxDraft)));
    }
    if (const char* value = std::getenv("FLM_DSPARK_CONF")) {
        char* end;
        const float conf = std::strtof(value, &end);
        if (end != value && !*end && std::isfinite(conf)) min_confidence = std::clamp(conf, 0.0f, 1.0f);
    }
}

void lfm3_npu::Impl::load_dspark(const std::string& package_dir) {
    if (const char* value = std::getenv("FLM_DISABLE_SPECULATION"); value && std::strcmp(value, "1") == 0) return;
    if (ctx != 0 || desc.D != kHidden || desc.vocab_size != kVocab ||
        desc.num_hidden_layers <= static_cast<uint32_t>(kTapLayers.back()))
        throw std::runtime_error("lfm3 DSpark: expected an empty LFM3-1.7B target context");
    spec = std::make_unique<speculation>(package_dir);
}

bool lfm3_npu::Impl::begin_dspark_taps(int rows) {
    if (!spec || rows > kMaxContext - ctx) return false;
    rewind_dspark_taps(ctx);
    if (spec->tap_length != ctx) return false;
    spec->taps.resize(static_cast<size_t>(ctx + rows) * kTapWidth);
    return true;
}

int lfm3_npu::Impl::dspark_tap_slot(int layer) {
    const auto slot = std::find(kTapLayers.begin(), kTapLayers.end(), layer);
    return slot == kTapLayers.end() ? -1 : static_cast<int>(slot - kTapLayers.begin());
}

void lfm3_npu::Impl::record_dspark_tap(int slot, const uint16_t* values, int rows) {
    uint16_t* dst = spec->taps.data() + static_cast<size_t>(ctx) * kTapWidth + static_cast<size_t>(slot) * kHidden;
    for (int i = 0; i < rows; ++i)
        std::copy_n(values + static_cast<size_t>(i) * kHidden, kHidden, dst + static_cast<size_t>(i) * kTapWidth);
}

void lfm3_npu::Impl::rewind_dspark_taps(int length) {
    if (!spec || length >= spec->tap_length) return;
    spec->tap_length = std::max(length, 0);
    // Projected SWA rows may have been overwritten by the ring. The saved taps can rebuild them.
    if (spec->draft.context_length() > spec->tap_length) spec->draft.reset();
}

void lfm3_npu::Impl::save_dspark_taps(hybrid_engine_state& state) const {
    auto* saved = dynamic_cast<saved_state*>(&state);
    if (!saved) return;
    saved->taps.clear();
    if (!spec || state.context_length > spec->tap_length) return;
    const auto first = spec->taps.begin() + static_cast<size_t>(state.kv_from) * kTapWidth;
    const auto last = spec->taps.begin() + static_cast<size_t>(state.context_length) * kTapWidth;
    saved->taps.assign(first, last);
}

void lfm3_npu::Impl::restore_dspark_taps(const hybrid_engine_state& state) {
    if (!spec) return;
    rewind_dspark_taps(state.kv_from);
    const auto* saved = dynamic_cast<const saved_state*>(&state);
    if (!saved || spec->tap_length != state.kv_from || state.context_length > kMaxContext) return;
    const size_t rows = static_cast<size_t>(state.context_length - state.kv_from);
    if (saved->taps.size() != rows * kTapWidth) return;
    spec->taps.resize(static_cast<size_t>(state.context_length) * kTapWidth);
    std::copy(saved->taps.begin(), saved->taps.end(), spec->taps.begin() + static_cast<size_t>(state.kv_from) * kTapWidth);
    spec->tap_length = state.context_length;
}

std::vector<int> lfm3_npu::Impl::speculate_greedy(int anchor, int max_tokens, int eos_token_id) {
    if (max_tokens <= 0 || anchor == eos_token_id || static_cast<uint32_t>(ctx) >= MAX_L) return {};
    if (anchor < 0 || static_cast<uint32_t>(anchor) >= desc.vocab_size)
        throw std::runtime_error("lfm3_npu: token id out of range");

    const int limit = std::min(max_tokens, static_cast<int>(MAX_L - ctx));
    std::array<int, kMaxDraft> proposed;
    int count = 0;
    using clock = std::chrono::steady_clock;
    static const bool profile = [] {
        const char* value = std::getenv("FLM_DSPARK_PROFILE");
        return value && std::strcmp(value, "1") == 0;
    }();
    const bool measure = profile && spec;
    const auto start = measure ? clock::now() : clock::time_point{};
    auto extended = start;
    if (spec && weights_loaded && ctx == spec->tap_length && ctx < kMaxContext && limit > 1) {
        const int first = spec->draft.context_length();
        if (first < ctx) spec->draft.extend(spec->taps.data() + static_cast<size_t>(first) * kTapWidth, ctx - first);
        if (measure) extended = clock::now();
        count = spec->draft.draft(anchor, lfm3_cpu::u16p(embedding.w.data()), std::min(spec->max_draft, limit - 1),
                                 spec->min_confidence, proposed.data());
    }
    const auto drafted = measure ? clock::now() : clock::time_point{};

    // Use the target's usual 1-row forward. Only matched draft inputs enter the target caches.
    std::vector<int> out;
    out.reserve(count + 1);
    for (int i = 0; i <= count; ++i) {
        const auto logits = forward(anchor);
        const auto* best = std::max_element(logits.data(), logits.data() + logits.size(),
            [](bf16 lhs, bf16 rhs) { return static_cast<float>(lhs) < static_cast<float>(rhs); });
        anchor = static_cast<int>(best - logits.data());
        out.push_back(anchor);
        if (i == count || anchor != proposed[i] || anchor == eos_token_id) break;
    }
    if (measure) {
        const auto ms = [](clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
        std::fprintf(stderr, "lfm3 DSpark: proposed %d, committed %zu, extend %.2f ms, draft %.2f ms, verify %.2f ms\n",
                     count, out.size(), ms(extended - start), ms(drafted - extended), ms(clock::now() - drafted));
    }
    return out;
}

void lfm3_npu::load_dspark(const std::string& package_dir) { _impl->load_dspark(package_dir); }
std::vector<int> lfm3_npu::speculate_greedy(int anchor, int max_tokens, int eos_token_id) {
    return _impl->speculate_greedy(anchor, max_tokens, eos_token_id);
}
