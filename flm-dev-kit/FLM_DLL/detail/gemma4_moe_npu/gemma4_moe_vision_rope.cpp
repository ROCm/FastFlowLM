// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "gemma4_moe_vision_rope.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace gemma4_moe_vision {

void rope_tables(const std::vector<std::vector<int>>& grid_pairs_per_image, const std::vector<int>& seq_len_per_image,
                 const std::vector<int>& start_per_image, int seq_len_padded, int head_dim, float theta,
                 std::vector<float>& cos_emb, std::vector<float>& sin_emb) {
    const int spatial = head_dim / 2;
    const int nf = spatial / 2;
    std::vector<float> inv_freq(nf);
    for (int j = 0; j < nf; j++) inv_freq[j] = 1.0f / std::pow(theta, (float)(2 * j) / (float)spatial);

    cos_emb.assign((size_t)seq_len_padded * head_dim, 0.0f);
    sin_emb.assign((size_t)seq_len_padded * head_dim, 0.0f);
    for (size_t img = 0; img < grid_pairs_per_image.size(); img++) {
        const std::vector<int>& g = grid_pairs_per_image[img];
        int n = 0;
        for (size_t p = 0; p + 1 < g.size() && n < seq_len_per_image[img]; p += 2) {
            const int xv = g[p], yv = g[p + 1];
            if (xv < 0 || yv < 0) continue;
            float* c = cos_emb.data() + (size_t)(start_per_image[img] + n) * head_dim;
            float* s = sin_emb.data() + (size_t)(start_per_image[img] + n) * head_dim;
            for (int j = 0; j < nf; j++) {
                const float fx = (float)xv * inv_freq[j];
                const float fy = (float)yv * inv_freq[j];
                c[j] = c[j + nf] = std::cos(fx);
                s[j] = s[j + nf] = std::sin(fx);
                c[spatial + j] = c[spatial + j + nf] = std::cos(fy);
                s[spatial + j] = s[spatial + j + nf] = std::sin(fy);
            }
            n++;
        }
        if (n != seq_len_per_image[img]) {
            throw std::runtime_error("gemma4_moe image " + std::to_string(img) + ": " + std::to_string(n)
                                     + " valid patch positions for " + std::to_string(seq_len_per_image[img]) + " patches");
        }
    }
}

}  // namespace gemma4_moe_vision
