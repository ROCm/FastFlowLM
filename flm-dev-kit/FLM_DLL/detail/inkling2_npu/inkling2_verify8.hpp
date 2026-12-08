// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_verify8.hpp
/// \brief the batched verifier on the NPU (verify.xclbin, FLM_Xclbin/Inkling2/verify_layer): 8 tokens (the last committed
///        one and 7 drafted) through the 48 layer applications at once, the weights streamed once per application
/// \note The same six steps as inkling2_fused (A mix -> projections -> attention -> o proj -> F mix -> router, top 8,
///       experts), with 8 rows. Batched ops (OP_PROJ8, OP_ROUTER8, OP_TOPK8, OP_EXPERT8) run on aie::mmul<8,8,8> (bfp16);
///       the glue ops (mixes, attention) take the rows one by one: rows of a mix on glue_dn columns 1-7, a head's rows in
///       series on its glue_up. The conv rings of the mixes are 9 blocks per site (row k reads block k; a ring-only
///       pre-pass of row t writes its raw input into the ring of blocks t + 1 .. t + 3), so a row sees its predecessors'
///       inputs; the rows' K / V records and K / V rings go straight into the attention regions the decode uses.
///       The io buffer is the verifier's own (rows, per-visit headers, the experts' y); the Q4_K weights stay in
///       inkling2_prefill's buffers (absolute device addresses), the attention regions are the fused engine's
///       (inkling2_fused::wt, gl); the dense rows and routers are packed here as bfp16 hi + lo (argument 4).
#pragma once
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "inkling2_fused.hpp"

#if !defined(FLM_USE_HRX)
class inkling2_verify8 {
public:
    static constexpr int NB = 8;
    /// \brief step bits of run_app
    /// ST_MOE: the host's routing (router, top 8, union) and the expert run (ST_HR: the tables' copies + the NPU's rounds,
    /// the host's share beside them)
    enum { ST_A = 1, ST_PROJ = 2, ST_ATTN = 4, ST_OPROJ = 8, ST_F = 16, ST_MOE = 32, ST_ALL = 63, ST_Z = 64, ST_HR = 256 };

    inkling2_verify8(npu_xclbin_manager* npu, const std::string& xclbin, inkling2_fused& fused);

    /// \brief the 8 rows' tokens at positions p .. p + 7 (p: the fused engine's position, its state loaded): h0 per row,
    ///        headers, the conv blocks of every site from the fused engine's
    void begin(const int* ids);
    /// \brief run steps `stages` of application j for all 8 rows; false if the run did not complete
    bool run_app(int j, int stages);
    int position() const { return this->p; }
    /// \brief the opt-in ops of the loaded kernel (inkling2_caps, from the xclbin; 0: only the ops every verify kernel has)
    uint32_t caps = 0;

    // ---- io layout (byte offsets), for tests
    size_t HRT = 0, ZP = 0, XR = 0, PYV = 0, OXR = 0, OYV = 0, STV = 0, EYV = 0, CUV = 0, X8 = 0, NOPU = 0, R8H = 0, DUMP = 0, RYV = 0;
    size_t PHV = 0, MHV = 0, AHV = 0, XB = 0;
    // loop passes: per row the A mix's raw outputs (3 x CQ), the F mix's (CQ), the pass output (BANK), the 48 messages
    // of 12 layers x 4; the messages' / completion's headers; the first attention mix's block and the messages' queries
    size_t XZV = 0, XCV = 0, XFV = 0, BANKV = 0, MSGV = 0, MXV = 0, BM = 0;
    size_t BP[inkling2_host::NPASS - 1] = {};
    static constexpr size_t CQ = inkling2_fused::CQ;
    static constexpr size_t XCS = 3 * CQ, XFS = CQ, MSGS = (size_t)48 * CQ;
    size_t xc(int t) const { return this->XCV + (size_t)t * XCS; }
    size_t msg(int t, int il, int k) const { return this->MSGV + (size_t)t * MSGS + ((size_t)(il - inkling2_host::CORE0) * 4 + k) * CQ; }
    size_t mxv(int k, int t, int kind) const { return this->MXV + (((size_t)k * NB + t) * 2 + kind) * 128; }
    /// \brief a loop pass's first application: the previous pass's completion (C mix), the messages (M), the first attention mix (P)
    static bool is_c(int j) { const auto I = inkling2_fused::info(j); return I.pass > 0 && I.il == inkling2_host::CORE0; }
    /// \brief the index of the state-sized slot of a row's ST where the top-k copy of application j - 1 lands (right after
    ///        the states the mix of j reads; slot 4 where it has none)
    static bool own_cu(int j, int t);
    static int tk_at(int j);
    static constexpr size_t XRS = 73728;                     // per x region: hi (36864 B), zeros
    static constexpr size_t PYS = (size_t)93 * 96 * 4;       // per row
    static constexpr size_t OXS = 24576;                     // per o-proj x region
    static constexpr size_t OYS = (size_t)2 * 24 * 96 * 4;   // per row
    static constexpr size_t SR = (size_t)4 * 2304 * 4 + 3 * 96 * 4;   // per row: 4 block states, then the top-k units' copy
    static constexpr size_t CB = inkling2_fused::CB, RES = inkling2_fused::RES;
    std::vector<size_t> BA, BF;        // per visit: 9 blocks of the A / F mix, BSA[j] / BSF[j] bytes apart
    std::vector<size_t> BSA, BSF;
    const uint8_t* io_data() const { return this->io.data(); }
    uint8_t* io_mut() { return this->io.data(); }
    /// \brief make the fused engine's state that of the first `keep` rows (0 .. 8) of the last begin() .. run: the conv blocks of
    ///        block[keep], the K / V convolution rings and the sliding-window records the rejected rows overwrote, the position
    ///        p + keep. Callable again with a smaller keep until the next begin().
    void commit(int keep);
    /// \brief the taps of rows 0 .. n - 1 (after ST_Z): dst + t * stride = [4][D] fp32 (visits 5, 23, 41 and the final x)
    void tap_rows(int n, float* dst, size_t stride) const;
    /// \brief test: the K / V ring slots of rows 4 .. 7 on the device against the raw k / v kept from the projections (max |diff|)
    void check_ring(double& dk, double& dv, double& rel);
    /// \brief keep what commit() needs to undo rejected rows (snapshots of the K / V rings and window records, the rows' raw
    ///        k / v)
    bool track = true;
    /// \brief run_app calls come as the full verify (visits 0 .. NAPP - 1 with ST_ALL, then ST_Z): the next run is built and created while the current one executes
    bool chain = false;
    /// \brief the fused engine's io blocks on the host are current (set by commit; the owner clears it when the engine decodes)
    bool mirror_ok = false;
    bool io_init = false;   // the io had its one full sync (the constructor's headers)
    /// \brief true: every run brings the whole io back (tests); false: only the ranges the host reads (`want`)
    bool sync_full = true;
    void sync_all() { this->io.sync_from_device(); }
    double t_run = 0, t_seq = 0, t_create = 0, t_sync = 0, t_ctrl = 0, t_post = 0, t_host = 0, t_merge = 0, t_bcopy = 0, t_bsync = 0;
    /// \brief the experts of a visit, split between the NPU and the host. The host routes: router (fp32), top 8 and the
    ///        union of the 8 rows from the FFN input, the tables streamed to the hub-adjacent core. A visit's MoE step is
    ///        then one run (ST_HR: the tables' copies + the expert rounds) after the F step. With nu union experts the NPU
    ///        takes union slots [0, 8 k), k = min(host_r, ceil((nu - host_c) / 8)) rounds, the host the rest on the verify
    ///        pool while the rounds run, its y written into the slots after them. The ST_HR runs stream exactly k rounds;
    ///        they are built once per (visit, k) and started again on later verifies. The split is set once, before the
    ///        first verify (set_host_share): it changes which experts the host computes, so the output too.
    static constexpr int HOST_RMAX = 6;   // the hub's R_MAX
    int host_c = 16, host_r = 2;
    void set_host_share(int c, int r);
    int hovf = 0;            // visits whose union had more than 8 R_ROUNDS experts (dropped as on the NPU)
    double t_route = 0;
    int hk_sum = 0, hn_sum = 0, hnu_sum = 0, hvisits = 0;
    int n_run = 0;
    double t_by[512] = {};   // per run kind, keyed by the stage mask
    int n_by[512] = {};
    double ema_run[512] = {};   // per run kind, the run's duration (ms, moving average): the pool's prewake target
    size_t mhv(int j, int site, int kind, int t) const { return this->MHV + ((((size_t)j * 2 + site) * 2 + kind) * NB + t) * 128; }
    size_t ahv(int j, int t, int g) const { return this->AHV + (((size_t)j * NB + t) * 8 + g) * 128; }
    size_t st(int t) const { return this->STV + (size_t)t * SR; }
    /// \brief the cur written by application j's A mix of row t (where the F mix reads its residual / the state)
    size_t a_cur(int j, int t) const;
    /// \brief the cur of application j's F mix of row t (next A's residual slot, or the final block)
    size_t f_cur(int j, int t) const;

private:
    using mix_cfg = inkling2_fused::mix_cfg;
    struct seg {
        size_t at;
        size_t n;
        bool ey = false;   // the experts' y gather of one row: union slots [0, nu) of both halves
        int nu = 48;
    };
    struct s2job {
        size_t at;   // byte offset
        std::vector<uint32_t> sizes, strides;
    };
    // the projection plan of one input count: per channel one x, groups g0 .. g0 + ng - 1, the y slots' runs
    struct pchan {
        int x = 0, g0 = 0, ng = 0;
        std::vector<std::pair<int, int>> runs;   // (y slot, groups)
    };
    struct dchan {
        int c, x, slot, row0;   // channel, x index, y slot, first row
        int u;                  // vw unit (in the layer)
    };
    void plan(int nx, std::vector<pchan>& P, std::vector<dchan>& Dn);
    size_t lwv(int il) const { return (size_t)il * U_LAYER * 4736; }
    static size_t mix_pb8(const mix_cfg& C, int nu = 48);
    static size_t mix_bb8(const mix_cfg& C, int nu = 48);
    int set_ey(int j);
    static mix_cfg cfg_A8(int j, bool pre);
    static mix_cfg cfg_F8(int j, bool pre);
    static mix_cfg cfg_Z8(bool pre) { return pre ? mix_cfg{3, 8, 0, 0, 0, 0} : mix_cfg{3, 1 | 2 | 4 | 16, (inkling2_host::NL - 1) / inkling2_host::BLOCK + 1, 1, 1, 1}; }
    static mix_cfg cfg_M8() { return {0, 0, 1, 4 * (inkling2_host::CORE1 - inkling2_host::CORE0), 3, 0}; }
    static mix_cfg cfg_P8(int j) { return {0, 0, 1, inkling2_fused::info(j).glob ? 3 : 1, 3, 0}; }
    bool run_seg(int j, int stages);
    void host_attn_ctrl(int j);
    void host_ffn_ctrl(int j);
    void sync_range(size_t at, size_t n) { this->io.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, n, at); }
    void hdr_mix(size_t at, const mix_cfg& C, int t, int rep);
    void add_A(int j);
    void add_proj(int j);
    void add_attn(int j);
    void add_oproj(int j);
    void add_F(int j);
    void add_experts(int j, int R);
    void add_hcopy(int j);
    void host_route(int j);
    bool run_experts(int j);
    void host_experts();
    void host_merge();
    struct hshare {
        int j = -1, k = 0, nu = 0, n = 0;            // the host's n experts in slots [8 k, nu)
        std::vector<int> slot, exp, cnt, row;        // per expert: union slot, id, rows; per pair: row
        std::vector<float> X, Z;
        int ids[64], uni[64], nt = 0;   // host routing: per row the top 8, the union U[0 .. nt), nt <= 8 R_ROUNDS
        float wts[64];
        std::vector<float> xr;          // [NB][D] the router's x
        float rlg[NB * inkling2_host::NE];   // the router's logits [row][expert]
        bool routed = false;            // the ffn controller's step computed rlg: host_route() skips the router
    } hs;
    void add_Z();
    struct prep_t {
        xrt::run run;
        std::vector<std::pair<size_t, size_t>> want;
        double tseq = 0, tcreate = 0;
        int j = -1, stages = 0;
        bool valid = false;
    };
    prep_t prepare(int j, int stages);
    bool next_seg(int j, int stages, int& nj, int& ns) const;
    bool submit(prep_t& pr, int stages);
    prep_t pend;
    std::vector<prep_t> hr_runs;   // the ST_HR runs per (visit j, k): [j * (HOST_RMAX + 1) + k]

public:
    double mb_by[8] = {};   // MB the cores' weight / state streams read, per stage (A, PROJ, ATTN, OPROJ, F), summed over the builds
private:
    size_t bacc = 0;
    // mixes on glue_dn columns 1..7 in parallel: S2MM jobs first, then the inputs; then the waits
    struct mtask {
        int col;
        std::vector<seg> mm;
        std::vector<s2job> outs;
    };
    void run_mix(const std::vector<mtask>& T);
    size_t hdr8(int ncb, int ng) const { return this->PHV + ((size_t)(ncb == 6 ? 6 : 0) + ng - 1) * 128; }
    static size_t pad8(size_t total) { return (total + 4735) / 4736 * 4736 - total; }
    void absmm(int col, int r, int bd, uint64_t a, int elem, const std::vector<uint32_t>& sizes, const std::vector<uint32_t>& strides);

    void blk_bytes(int j, size_t& ca, size_t& cf) const;
    void snapshot();
    static constexpr size_t KVRAW = 4096;   // floats of a row's projection output kept per application (k, v raw)
    std::vector<float> kvraw;               // [NAPP][NB][KVRAW]
    std::vector<uint8_t> ring_snap;         // [NAPP][NKV][4096]: the K / V rings before the rows
    std::vector<std::pair<uint64_t, std::vector<uint8_t>>> swa_snap;   // (j, g, unit) -> the unit before the rows
    std::vector<float> tapc;                // [3][NB][D]: the taps of visits 5, 23, 41

    inkling2_fused& F;
    npu_app_manager* mgr;
    npu_app app;
    buffer<uint8_t> io, vw;
    int p = 0;
    std::vector<std::pair<size_t, size_t>> want;
    int R_ROUNDS = 6;
    // vw per layer (units): sinks 27 (3 channels x 9), k conv 36, v conv 36
    static constexpr int U_SINK = 0, U_KC = 27, U_VC = 63, U_LAYER = 99;
    std::vector<pchan> pl1, pl3;
    std::vector<dchan> dn1, dn3;
    npu_sequence* seq = nullptr;
    std::chrono::steady_clock::time_point t_build;
};
#else
class inkling2_verify8 {};
#endif
