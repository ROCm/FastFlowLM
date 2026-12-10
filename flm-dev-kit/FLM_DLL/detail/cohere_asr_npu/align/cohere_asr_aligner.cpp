// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_aligner.cpp
/// \brief transformers' CohereAsrV2Processor word alignment (_align_row, _time_words, _place_word_boundaries) and torchaudio's
///        forced_align / merge_tokens, step by step, so that the same logits give the same frames.
#include "cohere_asr_aligner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <string>

namespace cohere_asr_align {

std::vector<int> forced_align(const float* lp, int T, int C, const std::vector<int>& tg, int blank) {
    const float ninf = -std::numeric_limits<float>::infinity();
    const int L = (int)tg.size(), S = 2 * L + 1;
    int R = 0;
    for (int i = 1; i < L; i++) R += tg[i] == tg[i - 1];
    if (T < L + R || T <= 0) return {};
    auto label = [&](int i) { return i % 2 == 0 ? blank : tg[i / 2]; };
    std::vector<float> alpha[2] = {std::vector<float>(S, ninf), std::vector<float>(S, ninf)};
    std::vector<int8_t> back((size_t)T * S, -1);
    int start = T - (L + R) > 0 ? 0 : 1, end = S == 1 ? 1 : 2;
    for (int i = start; i < end; i++) alpha[0][i] = lp[label(i)];
    for (int t = 1; t < T; t++) {
        if (T - t <= L + R) {
            if (start % 2 == 1 && (start / 2 + 1 >= L || tg[start / 2] != tg[start / 2 + 1])) start++;
            start++;
        }
        if (t <= L + R) {
            if (end % 2 == 0 && end < 2 * L && tg[end / 2 - 1] != tg[end / 2]) end++;
            end++;
        }
        std::vector<float>& cur = alpha[t % 2];
        const std::vector<float>& prev = alpha[(t - 1) % 2];
        std::fill(cur.begin(), cur.end(), ninf);
        const float* row = lp + (size_t)t * C;
        int8_t* bp = back.data() + (size_t)t * S;
        int loop = start;
        if (start == 0) {
            cur[0] = prev[0] + row[blank];
            bp[0] = 0;
            loop++;
        }
        for (int i = loop; i < std::min(end, S); i++) {
            const float x0 = prev[i], x1 = prev[i - 1];
            float x2 = ninf;
            if (i % 2 != 0 && i != 1 && tg[i / 2] != tg[i / 2 - 1]) x2 = prev[i - 2];
            float r;
            if (x2 > x1 && x2 > x0) {
                r = x2;
                bp[i] = 2;
            } else if (x1 > x0 && x1 > x2) {
                r = x1;
                bp[i] = 1;
            } else {
                r = x0;
                bp[i] = 0;
            }
            cur[i] = r + row[label(i)];
        }
    }
    const std::vector<float>& last = alpha[(T - 1) % 2];
    int k = S > 1 && !(last[S - 1] > last[S - 2]) ? S - 2 : S - 1;
    std::vector<int> path(T);
    for (int t = T - 1; t >= 0; t--) {
        path[t] = label(k);
        k -= back[(size_t)t * S + k];
    }
    return path;
}

std::vector<std::pair<int, int>> merge_tokens(const std::vector<int>& path, int blank) {
    std::vector<std::pair<int, int>> spans;
    for (int s = 0; s < (int)path.size();) {
        int e = s + 1;
        while (e < (int)path.size() && path[e] == path[s]) e++;
        if (path[s] != blank) spans.push_back({s, e});
        s = e;
    }
    return spans;
}

int64_t placement_fixed(float score) {
    uint32_t u;
    std::memcpy(&u, &score, 4);
    const int e = (int)((u >> 23) & 0xFF);
    if (e == 0) return 0;                                   // zero or subnormal: 0 at 2^-32
    if (e >= 127 + 16) return u >> 31 ? -(1LL << 48) : (1LL << 48);   // |score| >= 2^16: clamped
    const int64_t m = (int64_t)((u & 0x7FFFFF) | 0x800000);   // score = m 2^(e - 150)
    const int shift = e - 150 + 32;
    int64_t v;
    if (shift >= 0) {
        v = m << shift;
    } else if (shift < -25) {
        v = 0;
    } else {   // to nearest, ties to even
        const int64_t q = m >> -shift, r = m & ((1LL << -shift) - 1), h = 1LL << (-shift - 1);
        v = q + (r > h || (r == h && (q & 1)));
    }
    return u >> 31 ? -v : v;
}

int64_t placement_penalty(double penalty, int d) { return (int64_t)std::nearbyint(penalty * (double)d * 4294967296.0); }

bool place_word_boundaries(const std::vector<float>& ss, const std::vector<float>& es, const std::vector<std::pair<int, int>>& anchors,
                           int window, double penalty, int min_duration, std::vector<std::pair<int, int>>& out) {
    out.clear();
    if (anchors.empty()) return true;
    const int P = (int)ss.size();
    // fixed point, 2^-32 units: every sum exact, so the NPU aligner's integers give the same placement
    constexpr int64_t unreachable = -(1LL << 62);
    std::vector<int64_t> pen(window + 1), fs(P), fe(P);
    for (int d = 0; d <= window; d++) pen[d] = placement_penalty(penalty, d);
    for (int i = 0; i < P; i++) {
        fs[i] = placement_fixed(ss[i]);
        fe[i] = placement_fixed(es[i]);
    }
    struct step {
        int prev_start = 0;
        std::vector<int> index;   // per position of this boundary's window: the previous boundary's position (from its start)
    };
    std::vector<step> back;
    int prev_start = 0;
    std::vector<int64_t> prev_values, prev_best;
    std::vector<int> prev_best_index;
    const int B = 2 * (int)anchors.size();
    back.reserve(B);
    for (int b = 0; b < B; b++) {
        const int anchor = b % 2 == 0 ? anchors[b / 2].first : anchors[b / 2].second;
        const int low = std::max(0, anchor - window);
        const int high = std::min(P - 1, anchor + window);
        if (low > high) return false;
        const int n = high - low + 1;
        const std::vector<int64_t>& sc = b % 2 == 0 ? fs : fe;
        std::vector<int64_t> values(n);
        step st;
        if (b == 0) {
            for (int j = 0; j < n; j++) values[j] = sc[low + j] - pen[std::abs(low + j - anchor)];
        } else {
            const int gap = b % 2 == 1 ? min_duration : 0;
            st.prev_start = prev_start;
            st.index.assign(n, 0);
            const int prev_last = prev_start + (int)prev_values.size() - 1;
            for (int j = 0; j < n; j++) {
                const int pos = low + j;
                const int64_t score = sc[pos] - pen[std::abs(pos - anchor)];
                const int latest = std::min(pos - gap, prev_last) - prev_start;
                const bool reachable = latest >= 0;
                const int l = std::max(latest, 0);
                const int64_t best = reachable ? prev_best[l] : unreachable;
                values[j] = best > unreachable / 2 ? score + best : unreachable;
                st.index[j] = reachable ? prev_best_index[l] : 0;
            }
        }
        back.push_back(std::move(st));
        if (*std::max_element(values.begin(), values.end()) < unreachable / 2) return false;
        prev_start = low;
        prev_values = values;
        prev_best.assign(n, 0);
        prev_best_index.assign(n, 0);
        for (int j = 0; j < n; j++) {
            prev_best[j] = j ? std::max(prev_best[j - 1], values[j]) : values[j];
            // among equal running maxima, the latest position
            const int cand = values[j] >= prev_best[j] ? j : 0;
            prev_best_index[j] = j ? std::max(prev_best_index[j - 1], cand) : cand;
        }
    }
    int position = prev_start + (int)(std::max_element(prev_values.begin(), prev_values.end()) - prev_values.begin());
    std::vector<int> path = {position};
    int window_start = prev_start;
    for (int b = B - 1; b > 0; b--) {
        const step& st = back[b];
        position = st.prev_start + st.index[position - window_start];
        window_start = st.prev_start;
        path.push_back(position);
    }
    std::reverse(path.begin(), path.end());
    for (size_t w = 0; w < anchors.size(); w++) out.push_back({path[2 * w], path[2 * w + 1]});
    return true;
}

result align_row(const std::vector<word_labels>& words, const float* ctc_logits, int ctc_frames, int classes, int stride,
                 const float* boundary, int valid, const params& p) {
    result r;
    std::vector<int> labels;
    for (const auto& w : words) labels.insert(labels.end(), w.labels.begin(), w.labels.end());
    if (labels.empty()) return r;
    int repeats = 0;
    for (size_t i = 1; i < labels.size(); i++) repeats += labels[i] == labels[i - 1];
    const int frames = std::min(ctc_frames, (valid + p.subsampling - 1) / p.subsampling);
    // a frame per label, and one between repeated labels; for faster speech, each frame is split in two
    int split = 0;
    for (int parts : {1, 2})
        if (frames * parts >= (int)labels.size() + repeats) {
            split = parts;
            break;
        }
    if (!split) {
        r.error = std::to_string(frames) + " frames are too few for " + std::to_string(labels.size()) + " CTC labels with " +
                  std::to_string(repeats) + " adjacent repeats, even with each frame split in two.";
        return r;
    }
    // the classes the path can take (the labels and the blank), each frame's logits less the frame's largest, frames
    // repeated `split` times. That is the log-softmax up to a constant per frame, which adds the same to every path and
    // so changes no comparison of the Viterbi pass; fp32, as the NPU aligner (no exp, no log), so both take the same path.
    std::map<int, int> column;
    for (int l : labels) column.emplace(l, 0);
    column.emplace(p.blank, 0);
    int nc = 0;
    for (auto& [cls, col] : column) col = nc++;
    const int T = frames * split;
    std::vector<float> lp((size_t)T * nc);
#pragma omp parallel for schedule(static)
    for (int t = 0; t < frames; t++) {
        const float* x = ctc_logits + (size_t)t * stride;
        float mx = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < classes; c++) mx = std::max(mx, x[c]);
        for (int s = 0; s < split; s++)
            for (const auto& [cls, col] : column) lp[((size_t)t * split + s) * nc + col] = x[cls] - mx;
    }
    std::vector<int> targets;
    for (int l : labels) targets.push_back(column[l]);
    const int blank = column[p.blank];
    const std::vector<int> path = forced_align(lp.data(), T, nc, targets, blank);
    const auto spans = merge_tokens(path, blank);
    if (spans.size() != labels.size()) {
        r.error = "forced alignment gave " + std::to_string(spans.size()) + " spans for " + std::to_string(labels.size()) +
                  " labels.";
        return r;
    }
    // each word's first spectrogram frame and its end
    const int step = p.subsampling / split;
    struct span {
        const std::string* text;
        int start, end;
    };
    std::vector<span> ws;
    size_t k = 0;
    for (const auto& w : words) {
        if (w.labels.empty()) continue;
        const int s = spans[k].first * step;
        k += w.labels.size();
        ws.push_back({&w.text, s, spans[k - 1].second * step});
    }
    // the head's last frame can pass the end of the audio
    std::vector<timed_word> ctc_timed;
    for (const auto& w : ws) ctc_timed.push_back({*w.text, w.start * p.hop, std::min(w.end, valid) * p.hop});
    if (!boundary) {
        r.words = std::move(ctc_timed);
        return r;
    }
    // log-sigmoid scores of a word starting and ending at each spectrogram frame, plus a repeated last position
    std::vector<float> ss(valid + 1), es(valid + 1);
    auto logsigmoid = [](float x) { return std::min(x, 0.f) - std::log1p(std::exp(-std::fabs(x))); };
    for (int t = 0; t < valid; t++) {
        ss[t] = logsigmoid(boundary[2 * t]);
        es[t] = logsigmoid(boundary[2 * t + 1]);
    }
    ss[valid] = ss[valid - 1];
    es[valid] = es[valid - 1];
    std::vector<std::pair<int, int>> anchors;
    for (const auto& w : ws) anchors.push_back({w.start, w.end});
    std::vector<std::pair<int, int>> placed;
    if (!place_word_boundaries(ss, es, anchors, p.window, p.penalty, p.min_duration, placed)) {
        r.words = std::move(ctc_timed);
        r.error = "Infeasible word boundary placement: " + std::to_string(ws.size()) + " words in " + std::to_string(valid) +
                  " spectrogram frames; the words keep the word timestamp head's times.";
        return r;
    }
    for (size_t i = 0; i < ws.size(); i++) r.words.push_back({*ws[i].text, placed[i].first * p.hop, placed[i].second * p.hop});
    return r;
}

}  // namespace cohere_asr_align
