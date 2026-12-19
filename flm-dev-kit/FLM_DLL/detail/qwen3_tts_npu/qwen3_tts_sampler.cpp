// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "models/qwen3_tts/qwen3_tts_npu.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {

constexpr float minus_inf = -std::numeric_limits<float>::infinity();

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

void softmax(const float* scores, int n, float* probs) {
    float top = minus_inf;
    for (int i = 0; i < n; ++i) top = std::max(top, scores[i]);
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += std::exp((double)scores[i] - top);
    for (int i = 0; i < n; ++i) probs[i] = (float)(std::exp((double)scores[i] - top) / sum);
}

}  // namespace

qwen3_tts_npu::sampler::sampler(int vocab, const sampling& s, uint64_t seed)
    : vocab_(vocab), s_(s), suppressed_((size_t)vocab, 0), scores_((size_t)vocab), probs_((size_t)vocab),
      sorted_((size_t)vocab), sorted_scores_((size_t)vocab), order_((size_t)vocab) {
    if (vocab <= 0) throw std::invalid_argument("sampler: vocab must be positive");
    if (s.do_sample && !(s.temperature > 0)) throw std::invalid_argument("sampler: temperature must be > 0");
    reset(seed);
}

void qwen3_tts_npu::sampler::set_end(int end_token, int min_new_tokens) {
    end_ = end_token;
    min_new_ = min_new_tokens;
}

void qwen3_tts_npu::sampler::set_suppress(const std::vector<int>& ids) {
    std::fill(suppressed_.begin(), suppressed_.end(), 0);
    for (int id : ids)
        if (id >= 0 && id < vocab_) suppressed_[(size_t)id] = 1;
}

void qwen3_tts_npu::sampler::reset(uint64_t seed) {
    for (auto& word : rng_) word = splitmix64(seed);
    history_.clear();
    ended_ = false;
}

void qwen3_tts_npu::sampler::restart() {
    history_.clear();
    ended_ = false;
}

double qwen3_tts_npu::sampler::uniform() {
    const uint64_t result = rotl(rng_[1] * 5, 7) * 9;
    const uint64_t t = rng_[1] << 17;
    rng_[2] ^= rng_[0];
    rng_[3] ^= rng_[1];
    rng_[1] ^= rng_[2];
    rng_[0] ^= rng_[3];
    rng_[2] ^= t;
    rng_[3] = rotl(rng_[3], 45);
    return (double)(result >> 11) * 0x1.0p-53;
}

void qwen3_tts_npu::sampler::process(const float* logits, float* scores) const {
    std::copy(logits, logits + vocab_, scores);

    if (s_.repetition_penalty != 1.0f) {
        for (int token : history_) {
            const float original = logits[token];
            scores[token] = original < 0 ? original * s_.repetition_penalty : original / s_.repetition_penalty;
        }
    }
    if (end_ >= 0 && (int)history_.size() < min_new_) scores[end_] = minus_inf;
    for (int i = 0; i < vocab_; ++i)
        if (suppressed_[(size_t)i]) scores[i] = minus_inf;
    if (!s_.do_sample) return;

    for (int i = 0; i < vocab_; ++i) scores[i] = scores[i] / s_.temperature;

    if (s_.top_k > 0 && s_.top_k < vocab_) {
        std::copy(scores, scores + vocab_, sorted_.begin());
        std::nth_element(sorted_.begin(), sorted_.begin() + (s_.top_k - 1), sorted_.end(), std::greater<float>());
        const float kth = sorted_[(size_t)(s_.top_k - 1)];
        for (int i = 0; i < vocab_; ++i)
            if (scores[i] < kth) scores[i] = minus_inf;
    }

    if (s_.top_p < 1.0f) {
        std::iota(order_.begin(), order_.end(), 0);
        std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) { return scores[a] < scores[b]; });
        for (int i = 0; i < vocab_; ++i) sorted_scores_[(size_t)i] = scores[order_[(size_t)i]];
        softmax(sorted_scores_.data(), vocab_, sorted_.data());
        float cumulative = 0;
        for (int i = 0; i < vocab_ - 1; ++i) {
            cumulative += sorted_[(size_t)i];
            if (cumulative <= 1.0f - s_.top_p) scores[order_[(size_t)i]] = minus_inf;
        }
    }
}

void qwen3_tts_npu::sampler::probabilities(const float* logits, float* probs) const {
    process(logits, scores_.data());
    softmax(scores_.data(), vocab_, probs);
}

int qwen3_tts_npu::sampler::next(const float* logits) {
    process(logits, scores_.data());
    int token = 0;
    if (!s_.do_sample) {
        token = (int)(std::max_element(scores_.begin(), scores_.end()) - scores_.begin());
    } else {
        std::vector<float>& probs = probs_;
        softmax(scores_.data(), vocab_, probs.data());
        const double u = uniform();
        double cumulative = 0;
        token = -1;
        for (int i = 0; i < vocab_; ++i) {
            if (probs[(size_t)i] <= 0) continue;
            token = i;
            cumulative += probs[(size_t)i];
            if (u < cumulative) break;
        }
    }
    history_.push_back(token);
    if (token == end_ || (s_.max_new_tokens > 0 && (int)history_.size() >= s_.max_new_tokens)) ended_ = true;
    return token;
}
