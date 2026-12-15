// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_dec_npu.hpp
/// \brief The TDT greedy loop on the array (FLM_Xclbin/parakeet_tdt/dec_loop): one launch runs many decoder steps
///        (predictor LSTM + projector, joint, argmax, frame skip) and returns only tokens and durations.
///
/// Three ways to feed the LSTM weight laps (one lap per predictor step):
///   b: the host gives K laps per launch (dec_loop.xclbin); a chunk may take several launches, the state goes through
///      the host. No control packets.
///   a: the hub starts every lap itself with control packets (dec_loop.xclbin); one launch per chunk.
///   e: E' (dec_loop_e.xclbin): as a, and W_ih0 . emb[token] comes per token from a table in DDR (built at load).
/// v3 (8192 tokens + blank, 25 languages) runs on e only (dec_loop_v3.xclbin): the head rows of tokens 0..1023, the
/// blank and the durations stay on the array, the other 7168 token rows stream from DDR every joint step.
/// Weights are bfp16 (converted at load), activations bfp16 into the products, state fp32. The array is fully used, so
/// the encoder (block_fused.xclbin) runs in another hardware context.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "decoder/parakeet_tdt_decoder.hpp"

class npu_xclbin_manager;
namespace parakeet_tdt_cpu {
struct safetensors_file;
}

class parakeet_tdt_dec_npu {
public:
    enum class path { b, a, e };
    static constexpr int max_frames = 512;   ///< joint_enc frames of one chunk (40 s of audio gives 500)
    static constexpr int max_forced_steps = 1024;

    static const char* xclbin_name(path p, bool v3 = false);   ///< v3: the 8193-token model (path e only)
    static const char* name(path p);

    /// loads the xclbin (xclbin_dir/xclbin_name(p, v3)) and packs the weights; throws if the shapes or the xclbin do not
    /// fit (v3 on b or a)
    parakeet_tdt_dec_npu(npu_xclbin_manager* npu, const std::string& xclbin_dir, const parakeet_tdt_cpu::safetensors_file& weights,
                         const parakeet_tdt_decoder_config& cfg, path p);
    ~parakeet_tdt_dec_npu();
    parakeet_tdt_dec_npu(const parakeet_tdt_dec_npu&) = delete;
    parakeet_tdt_dec_npu& operator=(const parakeet_tdt_dec_npu&) = delete;

    /// the greedy loop over joint_enc [frames][640] (frames <= max_frames), the host decoder's rules; a failed launch
    /// runs the chunk once more, a second failure throws; a launch still not done 2 s after its abort throws
    /// parakeet_tdt_npu_stuck at once
    std::vector<parakeet_tdt_decoder::step> greedy(const float* joint_enc, int frames, bool* capped = nullptr);

    /// teacher-forced on a path (t[k], the path's token[k]): logits [S][vocab + durations] of every step (v3: of the
    /// streamed tokens only the best one has its logit, the others are -inf)
    void forced(const float* joint_enc, int frames, const std::vector<int>& t, const std::vector<int>& token, std::vector<float>& logits);

    path which() const;

    /// the last greedy() / forced()
    struct timing {
        double total = 0;    ///< seconds in the call
        double launch = 0;   ///< launch start to done, summed
        double first = 0;    ///< the first launch
        double setup = 0;    ///< instruction sequences made in this call
        int launches = 0, retries = 0, steps = 0, tokens = 0;
    };
    const timing& last_timing() const;

    /// test hook: abort the launch `launches_from_now` ahead (0: the next one) `us` microseconds after its start
    void test_abort(int launches_from_now, int us);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
