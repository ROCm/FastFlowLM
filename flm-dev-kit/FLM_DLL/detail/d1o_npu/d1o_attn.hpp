// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_attn.hpp
/// \brief Bidirectional attention of the d1-omni-600M trunk and head on the NPU (attn.xclbin, the whole-array vision
///        attention kernel: 16 heads of 64, bf16 in and out, fp32 softmax).
///
/// Q, K, V and O are rows of 1024 bf16 (the 16 heads side by side) the caller fills: Q in a BO, K and V on the host.
/// The kernel takes K and V in bfp16 (8 values sharing an exponent, 9 B): run() packs the blocks the call uses into one
/// BO, per 512 keys and head the 8 x 8 tiles of K and of V transposed that the cores multiply as they come. A call runs
/// a list of sequences, each its own attention: L query rows from q_row (Q and O) against S key rows from kv_row (K and
/// V). The kernel works on 512 query rows and 512 keys at a time, so each sequence owns ceil(L / 512) * 512 rows of Q /
/// O and ceil(S / 512) * 512 rows of K / V from its start (the caller lays sequences out that way); the keys past S are
/// masked, and the caller zeroes them (a NaN there would still reach the output through P V). kv_row is a multiple of
/// 512. The trunk's 8 K/V heads are written twice by the caller (GQA). One sequence per call layout is generated once
/// and cached.
///
/// With control-packet switches (d1o_launch.hpp) the manager is the GEMM's: each call is one window (cold_mm, the switch
/// to the attention, the attention, the switch back), so the array stays the GEMM's between calls.
#pragma once
#include <functional>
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
    uint16_t* k() { return k_.data(); }
    uint16_t* v() { return v_.data(); }
    const uint16_t* o() const { return o_on_host_ ? o_host_.data() : (const uint16_t*)o_.data(); }
    /// packs K and V, syncs them and Q up to the last row the sequences use, runs, syncs O back. heads: the first
    /// `heads` of the row's 16 (columns [0, 64 heads)); the kernel skips the rest, whose O columns are then left undefined.
    /// gqa: K and V of head 2g + 1 are those of head 2g (the caller writes them twice): only the even heads are packed and
    /// sent, and both heads of a pair read them.
    void run(const std::vector<seq_t>& seqs, int heads = D / 64, bool gqa = false);
    /// run() in steps: stage() packs and syncs K / V and Q for all the sequences, launch() runs them (or a part of them)
    /// and gets their O rows.
    void stage(const std::vector<seq_t>& seqs, int heads = D / 64, bool gqa = false);
    void launch(const std::vector<seq_t>& seqs, int heads = D / 64, bool gqa = false);
    /// for threads that share a call's query rows, after stage(): submit() starts every part (sequences of the staged
    /// keys, each whole 512-row query blocks of a staged sequence; a part may be empty) in order, as one window; each
    /// thread then wait()s for its part and gets its O rows, while the NPU runs the parts after it.
    /// held: a part whose Q rows are not written yet (send_q later): it runs last, once go() is called
    void submit(const std::vector<std::vector<seq_t>>& parts, int heads = D / 64, bool gqa = false, int held = -1);
    /// starts the part submit() held (its Q rows now sent with sync_q). It carries the switch back to the GEMM: go()
    /// must come before any thread sends the device a GEMM after this attention (one run there hangs the array)
    void go();
    void wait(size_t part);
    /// starts the switch into the attention (cold_mm, mm_then_attn) now, ahead of the next submit(), whose first part
    /// then goes without it (with it again on the out-of-tree driver: switch_again() in d1o_attn.cpp): the array switches
    /// while the host still writes and packs Q / K / V. Only once no GEMM call is running or will start before that
    /// submit(). False (nothing started) without switches.
    bool switch_in();
    /// after a pass that threw, with no other thread on the attention: starts what switch_in() / submit() left open (the
    /// held part, else the switch back alone) and waits for every started runlist, so the next GEMM finds the array in
    /// the GEMM and no cached runlist still running
    void close_window() noexcept;
    /// packs now the K / V blocks wholly inside key rows [lo, hi), which must hold their final values, for the first
    /// `heads` heads, and sends them to the device; the next run() with as many heads skips them. Lanes that fill K and V
    /// in parts call it as their part is done (on their own threads, for disjoint rows) instead of leaving all the
    /// packing to run(). par, when set, runs the blocks' items (par(n, f): f(i) for every i in [0, n), on any threads);
    /// otherwise this thread's team does. src, when set: the rows' K are read there instead (row lo at src, pitch apart,
    /// each row's V D after its K), and those blocks' rows of k() / v() need not be written.
    using par_fn = std::function<void(int n, const std::function<void(int)>& f)>;
    void pack_rows(int lo, int hi, int heads = D / 64, bool gqa = false, const par_fn& par = nullptr, const uint16_t* src = nullptr,
                   size_t pitch = D);
    /// sends now the 512-row Q blocks wholly inside rows [lo, hi), which must hold their final values; the next stage()
    /// skips them (the same for lanes' Q rows). later: only marks the blocks rows [lo, hi) touch, which the caller sends
    /// itself with sync_q once written (a held part's)
    void send_q(int lo, int hi, bool later = false);
    /// syncs the 512-row Q blocks rows [lo, hi) touch (their pad rows too)
    void sync_q(int lo, int hi);
    /// the same attention on the host in fp32 (bf16 O), from the same Q / K / V rows. O goes to a host vector: a CPU
    /// write into the O BO leaves dirty cache lines that the next sync_from_device writes back over the NPU's output.
    /// kv, when set: key row i's K is read at kv[i] and its V D after it, instead of k() / v()
    void run_host(const std::vector<seq_t>& seqs, int heads = D / 64, const uint16_t* const* kv = nullptr);

private:
    npu_app& app_for(const std::vector<seq_t>& seqs, int heads, bool gqa);
    static uint8_t packed_tag(int heads, bool gqa) { return (uint8_t)(heads | (gqa ? 0x40 : 0)); }
    /// syncs the packed blocks [b0, b1) of every head packed for (heads, gqa)
    void send_kv(int b0, int b1, int heads, bool gqa);

    npu_app_manager* mgr_;
    d1o_launch* ll_;
    npu_app io_app_;   // owns no sequence: creates the buffers
    std::map<std::tuple<int, bool, std::vector<seq_t>>, std::unique_ptr<npu_app>> apps_;   // by (heads, gqa, seqs)
    buffer<bf16> q_, o_, kv_;   // kv_: the packed K / V, [16 heads][kv_blocks_ blocks of 512 keys][64-key chunk][K | V^T]
    uint32_t kv_blocks_ = 0;
    std::vector<uint8_t> packed_;   // per block: packed_tag of the heads pack_rows packed (and sent) it for since the last run (0: none)
    std::vector<uint8_t> q_sent_;   // per 512-row Q block: send_q sent it since the last run
    std::vector<uint16_t> k_, v_;
    std::vector<uint16_t> o_host_;
    bool o_on_host_ = false;
    struct part_t {
        std::vector<seq_t> seqs;
        int heads = 0;
        bool gqa = false;
#if !defined(FLM_USE_HRX)
        xrt::runlist* rl = nullptr;   // submitted, in rls_ (none without switches: launch() at wait())
#endif
    };
    std::vector<part_t> parts_;
#if !defined(FLM_USE_HRX)
    // submit()'s runlists by (heads, gqa, parts), one per part with sequences: executed again by later layers. Their runs
    // hold apps_' sequences and the buffers, so they go whenever either does (drop_apps()).
    // (key: switched in ahead, heads, gqa, parts, held part; the held one last)
    std::map<std::tuple<bool, int, bool, std::vector<std::vector<seq_t>>, int>, std::vector<std::unique_ptr<xrt::runlist>>> rls_;
    xrt::runlist* held_ = nullptr;          // submit()'s held part, for go()
    std::unique_ptr<xrt::runlist> sw_in_;   // switch_in()'s runlist
    bool sw_started_ = false;               // switch_in() started it; the next submit() waits for it
    std::unique_ptr<xrt::runlist> sw_out_;  // close_window()'s switch back alone
    bool open_ = false;                     // the array is (or will be) in the attention, its switch back not started
#endif
    void drop_apps();
    void get_o(const std::vector<seq_t>& seqs);
    std::mutex own_mu_;
    std::mutex& mu_;
};
