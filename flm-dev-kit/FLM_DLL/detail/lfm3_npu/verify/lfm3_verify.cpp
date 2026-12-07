// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file lfm3_verify.cpp
/// \brief DSpark tap bookkeeping, sequential verification and the target's 8-row output head.
#include "../lfm3_npu_detail.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

using namespace lfm3_dspark;

namespace {

constexpr int kVocabBlock = 32, kTilesPerColumn = 4, kColumns = 8;
constexpr int kRowsPerColumn = kVocabBlock * kTilesPerColumn, kRowsPerRound = kRowsPerColumn * kColumns;
constexpr int kOutputPerColumn = kRowsPerColumn * kBlockSize;
constexpr int kKBlocks = kHidden / lfm3_cpu::QB_COLS;
constexpr int kWWordsPerColumn = kTilesPerColumn * kKBlocks * lfm3_cpu::QB_BYTES / sizeof(bf16);
constexpr int kRounds = kVocab / kRowsPerRound;
constexpr std::array<npu_tiles, kColumns> kShimTiles{IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

void gen_lm8_sequence(npu_sequence& seq) {
    seq.npu_dma_memcpy_nd(sizeof(bf16), 2, MM2S, kShimTiles[0], bd_0, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, kHidden * (kBlockSize + 1)}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
    static_assert(kVocab % kRowsPerRound == 0);
    // Each column streams all rounds through the memtile's ping/pong buffers and emits one token.
    constexpr uint32_t output_words = kRounds * kOutputPerColumn;
    constexpr uint32_t weight_words = kRounds * kWWordsPerColumn;
    for (uint32_t col = 0; col < kColumns; ++col) {
        const auto tile = kShimTiles[col];
        seq.npu_dma_memcpy_nd(sizeof(bf16), 0, S2MM, tile, bd_1, it_channel_0,
            {0, 0, 0, col * output_words}, {1, 1, 1, output_words}, {0, 0, 0, 1}, -1, 0, true, aggressive_cache);
        seq.npu_dma_memcpy_nd(sizeof(bf16), 1, MM2S, tile, bd_2, it_channel_1,
            {0, 0, 0, col * weight_words}, {1, 1, 1, weight_words}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
    }
    for (auto tile : kShimTiles) seq.npu_dma_wait(tile, S2MM, it_channel_0);
    seq.cmds2seq();
}

}  // namespace

output_head::output_head(npu_xclbin_manager& npu, const std::string& xclbin, const uint8_t* weights, const bf16* norm)
    : app_(npu.register_xclbin(xclbin)->create_app()),
      x_(app_.create_bo_buffer<bf16>(static_cast<size_t>(kHidden) * (kBlockSize + 1))),
      y_(app_.create_bo_buffer<bf16>(static_cast<size_t>(kVocab) * kBlockSize)),
      weights_(app_.create_bo_buffer<uint8_t>(static_cast<size_t>(kVocab / kVocabBlock) * kKBlocks * lfm3_cpu::QB_BYTES)) {
    // The memtile distributes four consecutive row blocks per K block. Nibbles stay unsigned Q4_1.
    size_t ix = 0;
    for (int col = 0; col < kColumns; ++col) {
        for (int round = 0; round < kRounds; ++round) {
            const int rb = (round * kColumns + col) * kTilesPerColumn;
            for (int cb = 0; cb < kKBlocks; ++cb)
                for (int r = 0; r < kTilesPerColumn; ++r, ++ix)
                    std::memcpy(weights_.data() + ix * lfm3_cpu::QB_BYTES,
                        weights + static_cast<size_t>((rb + r) * kKBlocks + cb) * lfm3_cpu::QB_BYTES, lfm3_cpu::QB_BYTES);
        }
    }
    weights_.sync_to_device();
    std::memcpy(x_.data() + static_cast<size_t>(kHidden) * kBlockSize, norm, static_cast<size_t>(kHidden) * sizeof(bf16));
    x_.sync_to_device();
    gen_lm8_sequence(*app_.seq());
    run_ = app_.create_run(y_, weights_, x_);
}

buffer<bf16> output_head::run(const bf16* hidden) {
    for (int col = 0; col < kHidden; col += 8)
        for (int t = 0; t < kBlockSize; ++t)
            std::memcpy(x_.data() + static_cast<size_t>(col) * kBlockSize + t * 8,
                        hidden + static_cast<size_t>(t) * kHidden + col, 8 * sizeof(bf16));
    x_.sync_range_to_device_exact(0, static_cast<size_t>(kHidden) * kBlockSize * sizeof(bf16));
    run_.start();
    flm::npu::wait_for_completion(run_, "lfm3 lm_head_8");
    y_.sync_from_device();
    buffer<bf16> logits(static_cast<size_t>(kVocab) * kBlockSize);
    for (int col = 0; col < kColumns; ++col) {
        for (int round = 0; round < kRounds; ++round) {
            const int rb = (round * kColumns + col) * kTilesPerColumn;
            const int src = (col * kRounds + round) * kTilesPerColumn;
            for (int r = 0; r < kTilesPerColumn; ++r)
                for (int t = 0; t < kBlockSize; ++t)
                    std::memcpy(logits.data() + static_cast<size_t>(t) * kVocab + static_cast<size_t>(rb + r) * kVocabBlock,
                                y_.data() + static_cast<size_t>((src + r) * kBlockSize + t) * kVocabBlock,
                                kVocabBlock * sizeof(bf16));
        }
    }
    return logits;
}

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
    auto next = std::make_unique<speculation>(package_dir);
    const char* mode = std::getenv("LFM3_SPEC");
    const bool host = mode && std::strcmp(mode, "host") == 0;
    const bool require_npu = mode && std::strcmp(mode, "npu") == 0;
    const auto dir = std::filesystem::path(config.exec_path) / "xclbins" / config.model_name;
    const auto overlay = dir / "dspark.xclbin";
    std::error_code ec;
    if (!host && npu && std::filesystem::exists(overlay, ec)) {
        next->draft.load_npu(*npu, overlay.string());
        header_print("FLM", "lfm3 DSpark: NPU draft projections");
    } else if (require_npu) {
        throw std::runtime_error("lfm3 DSpark: NPU draft requires " + overlay.string());
    }
    ec.clear();
    const auto lm8 = dir / "lm_head_8.xclbin";
    if (npu && std::filesystem::exists(lm8, ec))
        next->lm8 = std::make_unique<output_head>(*npu, lm8.string(), lm_head.base, final_norm.data());
    spec = std::move(next);
}

buffer<bf16> lfm3_npu::Impl::run_lm_head_8(const buffer<bf16>& hidden, bool on_npu) {
    if (!weights_loaded || desc.D != kHidden || desc.vocab_size != kVocab ||
        hidden.size() != static_cast<size_t>(kBlockSize) * kHidden)
        throw std::runtime_error("lfm3: lm_head_8 requires 8 hidden rows from an LFM3-1.7B target");
    if (on_npu) {
        if (!spec || !spec->lm8) throw std::runtime_error("lfm3: lm_head_8.xclbin is not loaded");
        return spec->lm8->run(hidden.data());
    }
    buffer<bf16> normalized(hidden.size());
    for (int t = 0; t < kBlockSize; ++t) {
        lfm3_cpu::rms_norm_vec(lfm3_cpu::u16p(normalized.data()) + static_cast<size_t>(t) * kHidden,
                               lfm3_cpu::u16p(hidden.data()) + static_cast<size_t>(t) * kHidden,
                               lfm3_cpu::u16p(final_norm.data()), kHidden, desc.eps);
    }
    buffer<bf16> logits(static_cast<size_t>(kVocab) * kBlockSize);
    lfm3_cpu::matmul(lfm3_cpu::u16p(logits.data()), kVocab, lm_head, lfm3_cpu::u16p(normalized.data()), kHidden, kBlockSize);
    return logits;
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
buffer<bf16> lfm3_npu::run_lm_head_8(const buffer<bf16>& hidden, bool on_npu) { return _impl->run_lm_head_8(hidden, on_npu); }
std::vector<int> lfm3_npu::speculate_greedy(int anchor, int max_tokens, int eos_token_id) {
    return _impl->speculate_greedy(anchor, max_tokens, eos_token_id);
}
