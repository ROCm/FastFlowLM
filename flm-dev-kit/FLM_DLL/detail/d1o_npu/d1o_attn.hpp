// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_attn.hpp
/// \brief Bidirectional attention of the d1-omni-600M trunk and head on the NPU (attn.xclbin, the whole-array vision
///        attention kernel: 16 heads of 64, bf16 in and out, fp32 softmax).
///
/// Q, K, V and O are rows of 1024 bf16 (the 16 heads side by side) in four BOs the caller fills. A call runs a list of
/// sequences, each its own attention: L query rows from q_row (Q and O) against S key rows from kv_row (K and V). The
/// kernel works on 512 query rows and 512 keys at a time, so each sequence owns ceil(L / 512) * 512 rows of Q / O and
/// ceil(S / 512) * 512 rows of K / V from its start (the caller lays sequences out that way); the keys past S are
/// masked, and the caller zeroes them (a NaN there would still reach the output through P V). The trunk's 8 K/V heads
/// are written twice by the caller (GQA). One sequence per call layout is generated once and cached.
///
/// With control-packet switches (d1o_launch.hpp) the manager is the GEMM's: each call is one window (cold_mm, the switch
/// to the attention, the attention, the switch back), so the array stays the GEMM's between calls.
#pragma once
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "d1o_launch.hpp"

class d1o_attn {
public:
    static constexpr int D = 1024, PAD = 512;
    /// first usable Q / O row. On long sequences (S = 2048) the kernel's write of the first 64 bytes of the O buffer
    /// (row 0, head 0, dims 0-31) is often lost: those bytes keep the zeros or an earlier call's output, differently in
    /// every process. Starting all sequences one tile in leaves that row unused; it costs 1 MB of Q / O per call.
    static constexpr int Q_ROW0 = PAD;
    struct seq_t {
        int L, S, q_row, kv_row;
        bool operator<(const seq_t& o) const { return std::tie(L, S, q_row, kv_row) < std::tie(o.L, o.S, o.q_row, o.kv_row); }
    };
    static int pad(int n) { return (n + PAD - 1) / PAD * PAD; }

    /// \param mgr the app manager of attn.xclbin, or of gemm.xclbin with \p ll; \param npu_lock as in d1o_gemm
    /// \param ll loaded switches (ready) for mgr's context: every call runs as a window; nullptr: attn.xclbin's own context
    explicit d1o_attn(npu_app_manager* mgr, std::mutex* npu_lock = nullptr, d1o_launch* ll = nullptr);
    /// grows the buffers to q_rows (Q, O) and kv_rows (K, V) rows; their contents are then undefined
    void reserve(int q_rows, int kv_rows);
    uint16_t* q() { return (uint16_t*)q_.data(); }
    uint16_t* k() { return (uint16_t*)k_.data(); }
    uint16_t* v() { return (uint16_t*)v_.data(); }
    const uint16_t* o() const { return o_on_host_ ? o_host_.data() : (const uint16_t*)o_.data(); }
    /// syncs Q, K, V up to the last row the sequences use, runs, syncs O back. heads: the first `heads` of the row's 16
    /// (columns [0, 64 heads)); the kernel skips the rest, whose O columns are then left undefined.
    void run(const std::vector<seq_t>& seqs, int heads = D / 64);
    /// the same attention on the host in fp32 (bf16 O), from the same Q / K / V rows. O goes to a host vector: a CPU
    /// write into the O BO leaves dirty cache lines that the next sync_from_device writes back over the NPU's output.
    void run_host(const std::vector<seq_t>& seqs, int heads = D / 64);

private:
    npu_app& app_for(const std::vector<seq_t>& seqs, int heads);

    npu_app_manager* mgr_;
    d1o_launch* ll_;
    npu_app io_app_;   // owns no sequence: creates the buffers
    std::map<std::pair<int, std::vector<seq_t>>, std::unique_ptr<npu_app>> apps_;   // by (heads, seqs)
    buffer<bf16> q_, k_, v_, o_;
    std::vector<uint16_t> o_host_;
    bool o_on_host_ = false;
    std::mutex own_mu_;
    std::mutex& mu_;
};
