// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_verify.cpp
/// \brief npu_verify8: the products of a pass of up to 8 tokens on the overlay of FLM_Xclbin/Qwen4/verify_layer
/// \note The overlay (kernel/decode_core.cc, kernel/hub.cc, iron/verify_aie.py): channel c = shim MM2S/S2MM channel
///         c / 8 of column c % 8, feeding one stream core. A task is a header unit (op, args, then the 8 tokens' x
///         as bf16 [64-column chunk][token 8][64] from byte X_OFF on, over as many units as it takes) and its weight
///         units; the core writes 96-float y units back.
///         OP_PROJ8: a decode round's task (G groups of nb Q8_0 half blocks over nc column blocks) for 8 tokens: y
///         unit 8 g + m = token m's rows 16 b + i of group g.
///         OP_EXPERT8: x = 8 tokens x D; channels j and j + 8 run halves 0 and 1 of one expert (Q4_K, the decode's
///         expert units): 96 y units of raw accumulators per channel, unpermuted here.
///       Every product is a phase of the resident run (hub persist, as the decode's): the host writes the headers,
///       issues the phase's BD entries through the command block, waits for the sentinels in every channel's last y
///       word. The routed experts go in waves of up to 8 distinct experts, one per column.
#include "qwen4_moe_verify.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>
#include <thread>
#include <vector>

#include "npu_utils/npu_utils.hpp"
#include "npu_utils/runtime_wait.hpp"
#include "qwen4_moe_decode.hpp"
#include "qwen4_moe_pool.hpp"
#include "qwen4_moe_vnni.hpp"

namespace q4m {
namespace {

using clk = std::chrono::steady_clock;
#ifdef FLM_USE_HRX
using run_t = hrx::run;
#else
using run_t = xrt::run;
#endif

constexpr int UNIT = 4736, X_OFF = 128, Y_UNIT = 96, TOK = npu_verify8::MAX_T;
constexpr size_t Y_BYTES = Y_UNIT * sizeof(float);
constexpr int CH = 16;
constexpr int OP_SINK = 1, OP_TOPK = 5, OP_PROJ8 = 8, OP_EXPERT8 = 10;
constexpr int PACKED = 0x100, Q8_WORDS = 1088;
constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
const npu_tiles HUB = get_tile(5, 0);
constexpr uint32_t HUB_ARGS = 0xF200, HUB_START_LOCK = 0x1F000 + 16 * 10;
constexpr size_t GU_HALF = (size_t)8 * 8 * 2 * UNIT;   // an expert half's gate_up units
constexpr size_t DN_HALF = (size_t)16 * 2 * 2 * UNIT;  // its down units
constexpr int E_YU = 16 * 6;                           // an expert half's y units
constexpr int X_UNITS_D = (X_OFF + D * 2 * TOK + UNIT - 1) / UNIT;   // a header of 8 tokens x D

// the persist protocol (kernel/hub.cc; see qwen4_moe_decode.cpp)
constexpr uint32_t E_S2MM = 1u << 4, E_PACK = 1u << 12, E_LIN = 1u << 13, K_END_SINK = 2;
constexpr int CMD_SEQ = 4, CMD_N = 5, CMD_KIND = 6, CMD_E = 8, CMD_SEQ_END = 1151, MAX_E = 160;
constexpr uint32_t P_POLL_BD = 6, P_SINK_BD = 7, P_TOK_BD = 10, P_TOPK_BD = 11;
constexpr uint32_t SENT = 0xFFFFFFFFu;

npu_it_channel chn(int r) { return r ? it_channel_1 : it_channel_0; }
uint32_t pctl(int col, int ch, uint32_t bd, uint32_t flags = 0) { return (uint32_t)col | (uint32_t)ch << 3 | bd << 5 | flags; }

void flush_lines(const void* p, size_t n) {
    for (size_t i = 0; i < n; i += 64) _mm_clflush((const char*)p + i);
    _mm_clflush((const char*)p + n - 1);
    _mm_mfence();
}

u16 f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (u16)(u >> 16);
}
void f2bf_n(const float* x, u16* y, int n) {
    int i = 0;
    for (const __m512i one = _mm512_set1_epi32(1), half = _mm512_set1_epi32(0x7FFF); i + 16 <= n; i += 16) {
        const __m512i u = _mm512_loadu_si512(x + i);
        const __m512i r = _mm512_add_epi32(u, _mm512_add_epi32(half, _mm512_and_si512(_mm512_srli_epi32(u, 16), one)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), _mm512_cvtepi32_epi16(_mm512_srli_epi32(r, 16)));
    }
    for (; i < n; i++) y[i] = f2bf(x[i]);
}
float silu(float v) { return v / (1.0f + std::exp(-std::clamp(v, -80.0f, 80.0f))); }

/// \brief a decode round (npu_decode::units) as the verify runs it
struct round_t {
    int U = 0, S = 1, nc = 0, nb = 0, G = 0, xu = 0;
    int Gs = 0;   // a channel's groups in the weights and the rows (0: G; more: the device runs the first G of them)
    size_t base = 0, w_ch = 0;
    bool pk = true;

    int gs() const { return Gs ? Gs : G; }
    int rows() const { return 16 * U; }
    int K() const { return S * nc * 256; }
    int cps() const { return CH / S; }
    int yu() const { return TOK * G; }   // y units per channel
    uint32_t pk_words() const {
        const int64_t n = (int64_t)G * nc * nb * Q8_WORDS, u = UNIT / 4;
        return (uint32_t)((n + u - 1) / u * u);
    }
    uint32_t w_words() const { return pk ? pk_words() : (uint32_t)(w_ch / 4); }
};

round_t round_of(const npu_decode& dec, npu_decode::product p, bool pk) {
    const npu_decode::dense_units u = dec.units(p);
    round_t r;
    r.U = u.U; r.S = u.S; r.nc = u.nc; r.nb = u.nb; r.G = u.G;
    r.base = u.base; r.w_ch = u.w_ch; r.pk = pk;
    r.xu = (X_OFF + r.nc * 256 * 2 * TOK + UNIT - 1) / UNIT;
    if (r.nc > 16 || r.nb < 1 || r.nb > 6 || CH % r.S) throw std::runtime_error("qwen4_moe verify: a round the overlay does not take");
    return r;
}

/// \brief x[t][col0 .. col0 + ncols) of T tokens (row pitch ld) as the cores' bf16 [chunk][token 8][64]; tokens T .. 7 zero
void put_x8(u8* dst, const float* x, int T, size_t ld, int col0, int ncols) {
    u16* o = reinterpret_cast<u16*>(dst);
    for (int ch = 0; ch < ncols / 64; ch++)
        for (int m = 0; m < TOK; m++) {
            u16* d = o + ((size_t)ch * TOK + m) * 64;
            if (m < T) f2bf_n(x + (size_t)m * ld + col0 + 64 * ch, d, 64);
            else std::memset(d, 0, 64 * sizeof(u16));
        }
}

enum prof_cat { P_HC, P_HCU, P_IN, P_OUT, P_SH, P_EXP, P_LM, P_N };
const char* const PROF_NAME[P_N] = {"hc", "hc_up", "in_proj", "out_proj", "shared", "experts", "lm_head"};

}  // namespace

struct npu_verify8::Impl {
    npu_decode* dec = nullptr;
    const weights* w = nullptr;
    npu_app_manager* am = nullptr;
    std::vector<std::unique_ptr<npu_app>> apps;
    std::unique_ptr<buffer<u8>> io, dummy;
    std::unique_ptr<buffer<u8>> bo(size_t n) { return std::make_unique<buffer<u8>>(am->create_bo_buffer<u8>(n)); }
    npu_app* new_app() {
        apps.push_back(std::make_unique<npu_app>(am->create_app()));
        return apps.back().get();
    }

    round_t hcd_a, hcu_a, hcd_f, hcu_f, shgu, shd, out, in_g, in_a;
    // Q4M_HCD_SPLIT=S (> 2, default 8; 0: off): the mHC down weights once more, in S column splits (a channel's x 8 tokens x 8192 / S
    // instead of / 2), mixer m (2 il + ffn; the head's 2 NL) at d_hcs + m hcs_bytes
    round_t hcs;
    bool hc_split = false;
    std::unique_ptr<buffer<u8>> hcbuf;
    uint64_t d_hcs = 0;
    size_t hcs_bytes = 0;
    // io: proj headers (S xu units) at H_P, the experts' header at H_E, y at YD (channel c at c YCH units), the routed
    // waves' two y areas at YE, then the command block, the sink's header and y, the capture's header
    size_t H_P = 0, H_E = 0, YD = 0, YE = 0, P_CMD = 0, P_SINK_HDR = 0, P_SINK_Y = 0, C_HDR = 0;
    int YCH = 0;

    struct pentry { uint32_t ctl, words; uint64_t addr; };
    struct pphase { std::vector<pentry> e; std::vector<size_t> sent; };
    uint64_t d_io = 0, d_head = 0;
    std::vector<uint64_t> d_lbo, d_gu, d_dn;
    npu_app *a_cap = nullptr, *a_pst = nullptr;
    run_t pst_run;
    bool pst_on = false;
    clk::time_point pst_t0;
    // moe_begin(): the shared expert's gate | up phase in flight, of layer sh_il
    int sh_il = -1;
    pphase sh_p;
    clk::time_point sh_t0;
    clk::time_point hc_t0;   // hc_begin()
    // Q4M_VLM_G=g (default 56 of the decode's 162; 0: off): lm_head's first g groups of every channel on the device (lm,
    // its header's G = g; lm_G: the decode's, the channels' row stride), the rest on the host meanwhile
    round_t lm;
    int lm_G = 0;
    uint64_t d_lm = 0;
    pphase lm_p;
    clk::time_point lm_t0;
    // Q4M_VIN_PCT=p (default 60; 0 or 100: off): in_proj's first p% of every channel's groups on the device (in_gs,
    // in_as), the rest on the host meanwhile; Q4M_VOUT_PCT (default 50) out_proj's (out_s)
    round_t in_gs, in_as, out_s;
    bool in_split = false, out_split = false;
    pphase pj_p;
    clk::time_point pj_t0;
    const round_t& proj_round(bool o, int il) const { return o ? out_s : is_attn(il) ? in_as : in_gs; }
    uint32_t pst_seq = 0;
    uint16_t pst_pk[8] = {};
    static constexpr uint16_t PST_PK = 1u << 1 | 1u << 3;
    long pst_runs = 0, pst_restarts = 0, phases = 0;

    // Host-MoE verify8 scratch (allocated once in ctor only when any layer has host_moe)
    std::unique_ptr<vnni::HostMoeVerify8Work> hm_work;
    std::vector<float> hm_gu, hm_h, hm_sd;

    // run: issue to the y's sentinels (the host's headers and issue included); iss / rd: the host's issue and y read
    struct prof { long calls = 0; double run_ms = 0, total_ms = 0, bytes = 0, iss_ms = 0, rd_ms = 0; } pf[P_N];
    double wave_ms[9] = {};   // the routed waves' issue to y by experts in the wave
    long wave_cnt[9] = {};
    // finish(): the first and the last y sentinel's arrival after the phase's t0
    double arr_first[P_N] = {}, arr_last[P_N] = {};
    clk::time_point w_t0;
    int w_cat = -1;
    static double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

    ert_cmd_state wait_run(run_t& run) {
        ert_cmd_state st = ERT_CMD_STATE_TIMEOUT;
        try {
#ifdef FLM_USE_HRX
            st = run.wait();
#else
            st = run.wait(std::chrono::milliseconds(5000));
#endif
        } catch (const std::exception& e) { std::fprintf(stderr, "qwen4_moe verify wait: %s\n", e.what()); }
        return st;
    }

    // run: the run that did not complete, given up (XRT aborts the process when a run still in progress is freed, which
    // the backends' teardown after the throw would do)
    [[noreturn]] void stalled(const char* what, int st, run_t* run = nullptr) {
        if (const char* sf = std::getenv("Q4M_SUSPECT_FILE"))
            if (FILE* f = std::fopen(sf, "w")) {
                std::fprintf(f, "qwen4_moe verify %s run state %d\n", what, st);
                std::fclose(f);
            }
        std::fprintf(stderr, "qwen4_moe verify: %s did not complete (state %d); holding the context 90 s\n", what, st);
        std::this_thread::sleep_for(std::chrono::seconds(90));
        if (run) flm::npu::release_failed_run(*run);
        throw npu_error(std::string("qwen4_moe verify: ") + what + " did not complete");
    }

    /// \brief hub args[10]: the hub's fast control sends (Q4M_HUB_FAST=0: the slow ones; older xclbins ignore it)
    static uint32_t hub_fast() {
        static const bool on = !std::getenv("Q4M_HUB_FAST") || std::atoi(std::getenv("Q4M_HUB_FAST")) != 0;
        return on ? 1u : 0u;
    }

    /// \brief the capture: column 0's BDs 12-15 on run arguments 0-3; the OP_TOPK of [1] 1 carries their address words
    npu_app* cap_app() {
        npu_app* a = new_app();
        npu_sequence* seq = a->seq();
        seq->clear_cmds();
        for (int k = 0; k < 4; k++)
            seq->npu_dma_memcpy_nd(1, k, MM2S, IT[0], npu_bd_id(12 + k), chn(k & 1), {0, 0, 0, 0}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1}, -1, 0, false,
                                   normal_cache, 15, false);
        seq->npu_maskwrite(HUB, 0x32038, 1, 1);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 4, 0);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 10, hub_fast());
        seq->rtp_write(HUB, HUB_ARGS + 4 * 15, 3);
        seq->rtp_write(HUB, HUB_START_LOCK, 1);
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[0], npu_bd_id(P_TOPK_BD), it_channel_1, {0, 0, 0, (uint32_t)(P_SINK_Y / 4)}, {1, 1, 1, (uint32_t)Y_UNIT},
                               {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(2), it_channel_1, {0, 0, 0, (uint32_t)C_HDR}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1});
        seq->npu_dma_wait(IT[0], S2MM, it_channel_1);
        seq->cmds2seq();
        return a;
    }

    /// \brief the resident run (as npu_decode's): placeholders for every BD the hub programs, column 0's poll / sink
    npu_app* pst_app(int idle) {
        npu_app* a = new_app();
        npu_sequence* seq = a->seq();
        seq->clear_cmds();
        for (int col = 0; col < 8; col++) {
            for (int bd : {0, 2, 4, 5, 12, 13, 14, 15})
                seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(bd), chn(bd < 4 ? bd >= 2 : bd & 1), {0, 0, 0, 0}, {1, 1, 1, (uint32_t)UNIT},
                                       {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
            for (int bd : {1, 3})   // packed (PST_PK)
                seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(bd), chn(bd >= 2), {0, 0, 0, 0}, {1, 2, 2, (uint32_t)(Q8_WORDS * 2)},
                                       {0, (uint32_t)UNIT, (uint32_t)(Q8_WORDS * 2), 1}, -1, 0, false, normal_cache, 15, false);
            for (int r = 0; r < 2; r++)
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(8 + r), chn(r), {0, 0, 0, 0}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1}, -1, 0,
                                       false, normal_cache, 15, false);
        }
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(P_POLL_BD), it_channel_1, {0, 0, 0, (uint32_t)P_CMD}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1},
                               -1, 0, false, normal_cache, 15, false);
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(P_SINK_BD), it_channel_0, {0, 0, 0, (uint32_t)P_SINK_HDR}, {1, 1, 1, (uint32_t)UNIT},
                               {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[0], npu_bd_id(P_TOK_BD), it_channel_0, {0, 0, 0, (uint32_t)(P_SINK_Y / 4)}, {1, 1, 1, (uint32_t)Y_UNIT},
                               {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[0], npu_bd_id(P_TOPK_BD), it_channel_1, {0, 0, 0, 0}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1}, -1, 0,
                               false, normal_cache, 15, false);
        seq->npu_maskwrite(HUB, 0x32038, 1, 1);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 4, 0);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 6, (uint32_t)idle);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 10, hub_fast());
        seq->rtp_write(HUB, HUB_ARGS + 4 * 15, 4);
        seq->rtp_write(HUB, HUB_START_LOCK, 1);
        seq->npu_dma_wait(IT[0], S2MM, it_channel_0);
        seq->cmds2seq();
        return a;
    }

    void capture(buffer<u8>& x, buffer<u8>& y, buffer<u8>& z, uint64_t* a) {
        run_t run = a_cap->create_run(*io, x, y, z);
        run.start();
        const ert_cmd_state st = wait_run(run);
        if (st != ERT_CMD_STATE_COMPLETED) stalled("capture", (int)st, &run);
        io->sync_range_from_device_exact(P_SINK_Y, Y_BYTES);
        const uint32_t* wd = reinterpret_cast<const uint32_t*>(io->data() + P_SINK_Y);
        for (int k = 0; k < 4; k++) a[k] = (uint64_t)wd[2 * k + 1] << 32 | wd[2 * k];
    }

    // ---- phases
    size_t ych(int c) const { return YD + (size_t)c * YCH * Y_BYTES; }
    /// \brief channel c's y of a routed wave into area a (0, 1: a wave's y is read while the next one runs)
    size_t yex(int a, int c) const { return YE + ((size_t)a * CH + c) * E_YU * Y_BYTES; }

    /// \brief a dense round on the weights at device address wa (its headers at H_P)
    pphase proj_phase(const round_t& r, uint64_t wa) const {
        pphase p;
        for (int c = 0; c < CH; c++) {
            const int col = c % 8, rr = c / 8, s = c / r.cps();
            p.e.push_back({pctl(col, rr, 2 * rr), (uint32_t)(r.xu * UNIT / 4), d_io + H_P + (size_t)s * r.xu * UNIT});
            p.e.push_back({r.pk ? pctl(col, rr, 2 * rr + 1, E_PACK) : pctl(col, rr, 12 + rr), r.w_words(), wa + r.base + c * r.w_ch});
            p.sent.push_back(ych(c) + (size_t)(r.yu() - 1) * Y_BYTES + 95 * 4);
        }
        for (int c = 0; c < CH; c++)
            p.e.push_back({pctl(c % 8, c / 8, 8 + c / 8, E_S2MM), (uint32_t)(r.yu() * Y_UNIT), d_io + ych(c)});
        return p;
    }

    /// \brief experts ids[0 .. n) of layer il on columns 0 .. n - 1 (header at H_E), y into area a
    pphase expert_phase(int il, const int* ids, int n, int a) const {
        pphase p;
        for (int j = 0; j < n; j++)
            for (int r = 0; r < 2; r++) {
                const int c = j + 8 * r;
                p.e.push_back({pctl(j, r, 2 * r), (uint32_t)(X_UNITS_D * UNIT / 4), d_io + H_E});
                p.e.push_back({pctl(j, r, 12 + r), (uint32_t)(GU_HALF / 4), d_gu[il] + (size_t)ids[j] * 2 * GU_HALF + r * GU_HALF});
                p.e.push_back({pctl(j, r, 14 + r), (uint32_t)(DN_HALF / 4), d_dn[il] + (size_t)ids[j] * 2 * DN_HALF + r * DN_HALF});
                p.sent.push_back(yex(a, c) + (size_t)(E_YU - 1) * Y_BYTES + 95 * 4);
            }
        for (int j = 0; j < n; j++)
            for (int r = 0; r < 2; r++) p.e.push_back({pctl(j, r, 8 + r, E_S2MM), (uint32_t)(E_YU * Y_UNIT), d_io + yex(a, j + 8 * r)});
        return p;
    }

    volatile uint32_t* cmd() { return reinterpret_cast<volatile uint32_t*>(io->data() + P_CMD); }
    bool sink_in() {
        const u8* s = io->data() + P_SINK_Y;
        flush_lines(s, Y_BYTES);
        return *(const volatile uint32_t*)s != SENT || *(const volatile uint32_t*)(s + Y_BYTES - 4) != SENT;
    }

    void pst_start() {
        u8* b = io->data();
        std::fill_n(reinterpret_cast<uint32_t*>(b + P_SINK_Y), Y_UNIT, SENT);
        flush_lines(b + P_SINK_Y, Y_BYTES);
        cmd()[CMD_SEQ] = 0;
        cmd()[CMD_SEQ_END] = 0;
        flush_lines(b + P_CMD, UNIT);
        pst_seq = 0;
        std::fill_n(pst_pk, 8, PST_PK);
        pst_t0 = clk::now();
        pst_run.start();
        pst_on = true;
        pst_runs++;
    }

    void pst_issue(const pphase& p, uint32_t kind = 0) {
        u8* b = io->data();
        for (size_t s : p.sent) {
            *(volatile uint32_t*)(b + s) = SENT;
            _mm_clflush(b + s);
        }
        uint32_t* e = reinterpret_cast<uint32_t*>(b + P_CMD) + CMD_E;
        for (size_t i = 0; i < p.e.size(); i++) {
            const uint64_t a = p.e[i].addr;
            uint32_t ctl = p.e[i].ctl;
            const uint16_t bit = (uint16_t)(1u << (ctl >> 5 & 15));
            uint16_t& pk = pst_pk[ctl & 7];
            if (ctl & E_PACK) {
                if (pk & bit) ctl &= ~E_PACK;
                pk |= bit;
            } else if (pk & bit) { ctl |= E_LIN; pk &= (uint16_t)~bit; }
            e[4 * i] = ctl;
            e[4 * i + 1] = p.e[i].words;
            e[4 * i + 2] = (uint32_t)a;
            e[4 * i + 3] = ((uint32_t)(d_io >> 32) & 0xFFFF0000u) | ((uint32_t)(a >> 32) & 0xFFFFu);
        }
        cmd()[CMD_N] = (uint32_t)p.e.size();
        cmd()[CMD_KIND] = kind;
        flush_lines(b + P_CMD, 4 * (CMD_E + 4 * p.e.size()));
        ++pst_seq;
        cmd()[CMD_SEQ] = pst_seq;
        cmd()[CMD_SEQ_END] = pst_seq;
        _mm_clflush(b + P_CMD + 4 * CMD_SEQ);
        _mm_clflush(b + P_CMD + 4 * CMD_SEQ_END);
        _mm_mfence();
    }

    /// \brief 0: the phase's y is in; 1: the run had ended (the watchdog); 2: neither in time
    int pst_wait(const pphase& p, int ms) {
        u8* b = io->data();
        const auto end = clk::now() + std::chrono::milliseconds(ms);
        const size_t ns = p.sent.size();
        uint64_t pend = ns >= 64 ? ~0ull : (1ull << ns) - 1;
        const int wc = w_cat;
        w_cat = -1;
        for (int n = 0; pend; n++) {
            for (uint64_t m = pend; m; m &= m - 1) _mm_clflush(b + p.sent[std::countr_zero(m)]);
            _mm_mfence();
            const uint64_t was = pend;
            for (uint64_t m = pend; m; m &= m - 1) {
                const int i = std::countr_zero(m);
                if (*(volatile uint32_t*)(b + p.sent[i]) != SENT) pend &= ~(1ull << i);
            }
            if (wc >= 0 && pend != was) {
                const double t = ms_since(w_t0);
                if (was == (ns >= 64 ? ~0ull : (1ull << ns) - 1)) arr_first[wc] += t;
                if (!pend) arr_last[wc] += t;
            }
            if (pend && (n & 63) == 63) {
                if (sink_in()) return 1;
                if (clk::now() > end) return 2;
            }
        }
        return 0;
    }

    void pst_reap() {
        const ert_cmd_state st = wait_run(pst_run);
        pst_on = false;
        if (st != ERT_CMD_STATE_COMPLETED) stalled("the resident run", (int)st, &pst_run);
    }

    void pst_end() {
        if (!pst_on) return;
        pst_issue(pphase{}, K_END_SINK);
        const auto end = clk::now() + std::chrono::milliseconds(1000);
        while (!sink_in())
            if (clk::now() > end) { pst_on = false; stalled("the resident run's end", -1, &pst_run); }
        pst_reap();
    }

    /// \brief max wall-clock ms a resident run stays open before closing between phases (Q4M_PERSIST_MAX_MS, default 500; 0 disables)
    static int pst_max_ms() {
        static const int ms = std::getenv("Q4M_PERSIST_MAX_MS") ? std::atoi(std::getenv("Q4M_PERSIST_MAX_MS")) : 500;
        return ms;
    }

    /// \brief close the resident run between phases once its wall-clock duration reaches the budget,
    ///        so host-CPU contention cannot stretch one xrt::run past the kernel driver's TDR timeout
    void pst_maybe_end() {
        const int max_ms = pst_max_ms();
        if (pst_on && max_ms > 0 && ms_since(pst_t0) >= max_ms) pst_end();
    }

    /// \brief start a phase on the resident run (started on demand); the previous phase must have ended
    void issue(const pphase& p) {
        if (p.e.size() > (size_t)MAX_E) throw std::runtime_error("qwen4_moe verify: a phase of too many entries");
        if (!pst_on) pst_start();
        pst_issue(p);
    }

    /// \brief wait for the phase issue() started (once more on a run the watchdog ended); t0: its issue
    void finish(const pphase& p, prof_cat cat, double bytes, clk::time_point t0) {
        for (int attempt = 0;; attempt++) {
            w_t0 = t0;
            w_cat = attempt == 0 ? (int)cat : -1;
            const int r = pst_wait(p, 2000);
            if (r == 0) break;
            if (r == 1 && attempt == 0) {
                pst_reap();
                pst_restarts++;
                pst_start();
                pst_issue(p);
                continue;
            }
            std::fprintf(stderr, "qwen4_moe verify: a %s phase did not end (%d)\n", PROF_NAME[cat], r);
            pst_end();
            stalled(PROF_NAME[cat], r);
        }
        phases++;
        prof& f = pf[cat];
        f.calls++;
        f.run_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        f.bytes += bytes;
        pst_maybe_end();
    }

    /// \brief y[T][ldy] (rows 0 .. min(rows, ldy)) = the round's product of x[T][ldx] on the weights at device address wa
    void dense(const round_t& r, uint64_t wa, prof_cat cat, const float* x, size_t ldx, int T, float* y, size_t ldy) {
        const auto t0 = clk::now();
        const pphase p = dense_issue(r, wa, x, ldx, T);
        pf[cat].iss_ms += ms_since(t0);
        finish(p, cat, (double)CH * r.w_ch, t0);
        const auto t2 = clk::now();
        dense_read(r, T, y, ldy);
        pf[cat].rd_ms += ms_since(t2);
    }

    /// \brief dense(): the headers and the phase's start
    pphase dense_issue(const round_t& r, uint64_t wa, const float* x, size_t ldx, int T) {
        u8* b = io->data();
        auto split = [&](int s) {
            u8* h = b + H_P + (size_t)s * r.xu * UNIT;
            const int hv[4] = {OP_PROJ8 | (r.pk ? PACKED : 0), r.G, r.nc, r.nb};
            std::memcpy(h, hv, sizeof(hv));
            put_x8(h + X_OFF, x, T, ldx, s * r.nc * 256, r.nc * 256);
            flush_lines(h, (size_t)r.xu * UNIT);
        };
        if (const int nt = rd_threads(); nt > 1 && r.S > 1) {
            pool().run(r.S, [&](int64_t i0, int64_t i1, int) {
                for (int s = (int)i0; s < (int)i1; s++) split(s);
            }, nt);
        } else
            for (int s = 0; s < r.S; s++) split(s);
        pphase p = proj_phase(r, wa);
        issue(p);
        return p;
    }

    /// \brief dense(): y from the ended phase's y units
    void dense_read(const round_t& r, int T, float* y, size_t ldy) {
        u8* b = io->data();
        const int n = std::min<int>(r.rows(), (int)ldy);
        // token t's rows from every channel, the channels in order (the splits' sum in the same order on any thread)
        auto tok = [&](int t) {
            float* yt = y + (size_t)t * ldy;
            if (r.S > 1) std::fill_n(yt, n, 0.0f);
            for (int c = 0; c < CH; c++) {
                const float* Y = reinterpret_cast<const float*>(b + ych(c));
                for (int g = 0; g < r.G; g++)
                    for (int bb = 0; bb < r.nb; bb++) {
                        const int u = ((c % r.cps()) * r.gs() + g) * r.nb + bb;
                        if (16 * u >= n) continue;
                        const float* src = Y + (size_t)(TOK * g + t) * Y_UNIT + 16 * bb;
                        float* dst = yt + 16 * u;
                        if (r.S > 1) for (int i = 0; i < 16; i++) dst[i] += src[i];
                        else std::memcpy(dst, src, 16 * sizeof(float));
                    }
            }
        };
        const int nt = rd_threads();
        if (nt > 1 && T > 1) {
            pool().run(CH, [&](int64_t i0, int64_t i1, int) {
                for (int c = (int)i0; c < (int)i1; c++) flush_lines(b + ych(c), (size_t)r.yu() * Y_BYTES);
            }, nt);
            pool().run(T, [&](int64_t i0, int64_t i1, int) {
                for (int t = (int)i0; t < (int)i1; t++) tok(t);
            }, nt);
            return;
        }
        for (int c = 0; c < CH; c++) flush_lines(b + ych(c), (size_t)r.yu() * Y_BYTES);
        for (int t = 0; t < T; t++) tok(t);
    }

    /// \brief Q4M_RD_THREADS (default 4; 1: the caller alone): threads of the dense phases' y reads and x headers
    static int rd_threads() {
        static const int n = std::getenv("Q4M_RD_THREADS") ? std::atoi(std::getenv("Q4M_RD_THREADS")) : 4;
        return n;
    }
};

npu_verify8::npu_verify8(npu_xclbin_manager& mgr, const std::string& xclbin, npu_decode& dec, const weights& w) : p_(std::make_unique<Impl>()) {
    Impl& P = *p_;
    const auto t0 = clk::now();
    P.dec = &dec;
    P.w = &w;
    P.am = mgr.register_xclbin(xclbin);
    // the decode's rounds; the mixers' weights stream padded as the decode's do (packed: no faster at 8 tokens either)
    P.hcd_a = round_of(dec, npu_decode::HCD_A, false);
    P.hcu_a = round_of(dec, npu_decode::HCU_A, false);
    P.hcd_f = round_of(dec, npu_decode::HCD_F, false);
    P.hcu_f = round_of(dec, npu_decode::HCU_F, false);
    P.shgu = round_of(dec, npu_decode::SH_GU, true);
    P.shd = round_of(dec, npu_decode::SH_D, true);
    P.out = round_of(dec, npu_decode::O_PROJ, true);
    P.in_g = round_of(dec, npu_decode::IN_G, true);
    P.in_a = round_of(dec, npu_decode::IN_A, true);
    if (P.hcd_a.K() != HCD || P.hcu_a.K() != HC_RANK || P.shgu.K() != D || P.shd.K() != SFF || P.out.K() != std::max(GVD, QD) || P.in_g.K() != D
        || P.in_a.K() != D || P.in_g.rows() < IN_GDN || P.in_a.rows() < IN_ATTN)
        throw std::runtime_error("qwen4_moe verify: the decode's rounds have other shapes");
    {
        const char* e = std::getenv("Q4M_HCD_SPLIT");
        const int S = e ? std::atoi(e) : 8;
        if (S > P.hcd_a.S) {
            const npu_decode::dense_units u = dec.hc_down_split(S);
            round_t& r = P.hcs;
            r.U = u.U; r.S = u.S; r.nc = u.nc; r.nb = u.nb; r.G = u.G;
            r.base = 0; r.w_ch = u.w_ch; r.pk = false;
            r.xu = (X_OFF + r.nc * 256 * 2 * TOK + UNIT - 1) / UNIT;
            if (r.K() != HCD || r.rows() != HC_RANK || CH % r.S) throw std::runtime_error("qwen4_moe verify: the split mHC down round");
            P.hcs_bytes = (size_t)CH * r.w_ch;
            P.hcbuf = P.bo((2 * NL + 1) * P.hcs_bytes);
            par_dynamic(2 * NL + 1, [&](int64_t m, int) {
                dec.pack_hc_down(S, (int)m / 2, (int)m % 2, P.hcbuf->data() + (size_t)m * P.hcs_bytes);
            });
            P.hcbuf->sync_to_device();
            P.hc_split = true;
        }
    }

    {
        const char* e = std::getenv("Q4M_VLM_G");
        const round_t r = round_of(dec, npu_decode::LM, true);
        const int g = std::min(e ? std::atoi(e) : 56, r.G);
        if (g > 0 && r.S == 1 && r.K() == D && (16 * r.nb) % QROWS == 0 && r.rows() >= VOCAB) {
            P.lm = r;
            P.lm.G = g;
            P.lm_G = r.G;
        }
    }
    {
        auto pct = [](const char* k, int d) {
            const char* e = std::getenv(k);
            return e ? std::atoi(e) : d;
        };
        // the first p% of r's groups (at least one), or r itself when r does not split
        auto part = [&](const round_t& r, int p) {
            round_t s = r;
            if (p <= 0 || p >= 100 || r.S != 1 || (16 * r.nb) % QROWS) return s;
            s.G = std::max(1, (r.G * p + 50) / 100);
            s.Gs = r.G;
            return s;
        };
        const int pi = pct("Q4M_VIN_PCT", 60);
        P.in_gs = part(P.in_g, pi);
        P.in_as = part(P.in_a, pi);
        P.in_split = P.in_gs.G < P.in_g.G && P.in_as.G < P.in_a.G;
        P.out_s = part(P.out, pct("Q4M_VOUT_PCT", 50));
        P.out_split = P.out_s.G < P.out.G;
    }

    int xu = X_UNITS_D, yu = E_YU;
    for (const round_t* r : {&P.hcd_a, &P.hcu_a, &P.hcd_f, &P.hcu_f, &P.shgu, &P.shd, &P.out, &P.in_g, &P.in_a, &P.hcs, &P.lm}) {
        xu = std::max(xu, r->S * r->xu);
        yu = std::max(yu, r->yu());
    }
    P.H_P = 0;
    P.H_E = (size_t)xu * UNIT;
    P.YD = P.H_E + (size_t)X_UNITS_D * UNIT;
    P.YCH = yu;
    P.YE = P.YD + (size_t)CH * yu * Y_BYTES;
    P.P_CMD = (P.YE + (size_t)2 * CH * E_YU * Y_BYTES + 4095) & ~(size_t)4095;
    P.P_SINK_HDR = P.P_CMD + UNIT;
    P.P_SINK_Y = P.P_SINK_HDR + UNIT;
    P.C_HDR = P.P_SINK_Y + 4096;
    P.io = P.bo(P.C_HDR + UNIT);
    std::memset(P.io->data(), 0, P.io->size());
    {
        u8* b = P.io->data();
        reinterpret_cast<int*>(b + P.P_CMD)[0] = OP_TOPK;       // [1] 0: the poll
        reinterpret_cast<int*>(b + P.P_SINK_HDR)[0] = OP_SINK;  // of 0 units
        int* ch = reinterpret_cast<int*>(b + P.C_HDR);
        ch[0] = OP_TOPK; ch[1] = 1;                             // the address capture
        reinterpret_cast<int*>(b + P.H_E)[0] = OP_EXPERT8;
    }
    P.io->sync_to_device();

    static const int idle = std::getenv("Q4M_PERSIST_IDLE") ? std::atoi(std::getenv("Q4M_PERSIST_IDLE")) : 60000;
    P.a_cap = P.cap_app();
    P.a_pst = P.pst_app(idle);
    P.dummy = P.bo(4096);
    uint64_t a[4];
    P.capture(dec.dense_buffer(NL), *P.dummy, *P.dummy, a);
    P.d_io = a[0];
    P.d_head = a[1];
    bool any_host_moe = false;
    for (int il = 0; il < NL; il++) {
        const bool hm = w.layer[il].host_moe.valid();
        any_host_moe = any_host_moe || hm;
        P.capture(dec.dense_buffer(il),
                  hm ? *P.dummy : dec.experts_gate_up(il),
                  hm ? *P.dummy : dec.experts_down(il), a);
        if (a[0] != P.d_io) throw std::runtime_error("qwen4_moe verify: the io buffer's captured address differs");
        P.d_lbo.push_back(a[1]);
        P.d_gu.push_back(hm ? 0 : a[2]);
        P.d_dn.push_back(hm ? 0 : a[3]);
    }
    if (any_host_moe) {
        P.hm_work = std::make_unique<vnni::HostMoeVerify8Work>();
        P.hm_work->slot_out.resize((size_t)MAX_T * TOPK * D);
        P.hm_gu.resize((size_t)MAX_T * 2 * SFF);
        P.hm_h.resize((size_t)MAX_T * SFF);
        P.hm_sd.resize((size_t)MAX_T * D);
    }
    if (P.hc_split) {
        P.capture(*P.hcbuf, *P.dummy, *P.dummy, a);
        if (a[0] != P.d_io) throw std::runtime_error("qwen4_moe verify: the io buffer's captured address differs");
        P.d_hcs = a[1];
    }
    if (P.lm_G) {
        P.capture(dec.dense_buffer(NL + 1), *P.dummy, *P.dummy, a);
        if (a[0] != P.d_io) throw std::runtime_error("qwen4_moe verify: the io buffer's captured address differs");
        P.d_lm = a[1];
    }
    P.pst_run = P.a_pst->create_run(*P.io, *P.dummy);
    std::fprintf(stderr, "qwen4_moe verify: io %llx, %d header units, y %d units per channel, setup %.1f s\n", (unsigned long long)P.d_io, xu, yu,
                 std::chrono::duration<double>(clk::now() - t0).count());
}

npu_verify8::~npu_verify8() {
    try {
        p_->pst_end();
    } catch (const std::exception& e) { std::fprintf(stderr, "qwen4_moe verify: %s\n", e.what()); }
}

void npu_verify8::idle() { p_->pst_end(); }

void npu_verify8::hc(int il, int mixer, const float* xn, int T, float* gate) {
    Impl& P = *p_;
    if (T > MAX_T) throw std::runtime_error("qwen4_moe verify: a pass of more than 8 tokens");
    const auto t0 = clk::now();
    const bool f = mixer == 1;
    const round_t &down = f ? P.hcd_f : P.hcd_a, &up = f ? P.hcu_f : P.hcu_a;
    const uint64_t wa = mixer == 2 ? P.d_head : P.d_lbo[il];
    float lo[TOK * HC_RANK];
    if (P.hc_split) P.dense(P.hcs, P.d_hcs + (size_t)(mixer == 2 ? 2 * NL : 2 * il + f) * P.hcs_bytes, P_HC, xn, HCD, T, lo, HC_RANK);
    else P.dense(down, wa, P_HC, xn, HCD, T, lo, HC_RANK);
    for (int i = 0; i < T * HC_RANK; i++) lo[i] = silu(lo[i]);
    P.dense(up, wa, P_HCU, lo, HC_RANK, T, gate, HCD);
    P.pf[P_HC].total_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

// Q4M_VHC_FUSE=0: off (hc() with the fp32 copies). On: the caller writes the split down product's x headers itself, the
// down product's y goes to the up product's header (summed, silu, bf16) per token, and the caller reads the gate from the
// up product's y units; the same roundings and sums in the same order as hc()
bool npu_verify8::hc_begin(int il, int mixer, int T, hc_xmap& xm) {
    (void)il; (void)mixer;
    static const bool on = !std::getenv("Q4M_VHC_FUSE") || std::atoi(std::getenv("Q4M_VHC_FUSE")) != 0;
    Impl& P = *p_;
    if (!on || !P.hc_split || T > MAX_T || P.hcu_a.S != 1 || P.hcu_f.S != 1) return false;
    P.hc_t0 = clk::now();
    const round_t& r = P.hcs;
    u8* b = P.io->data();
    const int hv[4] = {OP_PROJ8, r.G, r.nc, r.nb};
    for (int s = 0; s < r.S; s++) {
        u8* h = b + P.H_P + (size_t)s * r.xu * UNIT;
        std::memcpy(h, hv, sizeof(hv));
        _mm_clflush(h);
        for (int ch = 0; ch < r.nc * 4; ch++)
            for (int m = T; m < TOK; m++) {
                u8* d = h + X_OFF + ((size_t)ch * TOK + m) * 64 * sizeof(u16);
                std::memset(d, 0, 64 * sizeof(u16));
                _mm_clflush(d);
                _mm_clflush(d + 64);
            }
    }
    _mm_mfence();
    xm.base = b + P.H_P;
    xm.split_bytes = (size_t)r.xu * UNIT;
    xm.split_cols = r.nc * 256;
    xm.x_off = X_OFF;
    xm.tok = TOK;
    return true;
}

void npu_verify8::hc_run(int il, int mixer, int T, hc_ymap& ym) {
    Impl& P = *p_;
    const auto t0 = clk::now();
    const bool f = mixer == 1;
    const round_t &down = P.hcs, &up = f ? P.hcu_f : P.hcu_a;
    const uint64_t wa = mixer == 2 ? P.d_head : P.d_lbo[il];
    u8* b = P.io->data();
    const Impl::pphase pd = P.proj_phase(down, P.d_hcs + (size_t)(mixer == 2 ? 2 * NL : 2 * il + f) * P.hcs_bytes);
    P.issue(pd);
    P.pf[P_HC].iss_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    P.finish(pd, P_HC, (double)CH * down.w_ch, t0);
    // token t's down rows (dense_read's sum), silu, as the up product's x (put_x8's)
    const auto t1 = clk::now();
    u8* h = b + P.H_P;
    const int n = std::min(down.rows(), HC_RANK);
    par_for(T, [&](int t) {
        for (int c = 0; c < CH; c++)
            for (int g = 0; g < down.G; g++) flush_lines(b + P.ych(c) + (size_t)(TOK * g + t) * Y_BYTES, Y_BYTES);
        float lo[HC_RANK];
        std::fill_n(lo, n, 0.0f);
        for (int c = 0; c < CH; c++) {
            const float* Y = reinterpret_cast<const float*>(b + P.ych(c));
            for (int g = 0; g < down.G; g++)
                for (int bb = 0; bb < down.nb; bb++) {
                    const int u = ((c % down.cps()) * down.G + g) * down.nb + bb;
                    if (16 * u >= n) continue;
                    const float* src = Y + (size_t)(TOK * g + t) * Y_UNIT + 16 * bb;
                    float* dst = lo + 16 * u;
                    for (int i = 0; i < 16; i++) dst[i] += src[i];
                }
        }
        for (int i = 0; i < HC_RANK; i++) lo[i] = silu(lo[i]);
        for (int ch = 0; ch < HC_RANK / 64; ch++) {
            u16* d = reinterpret_cast<u16*>(h + X_OFF) + ((size_t)ch * TOK + t) * 64;
            f2bf_n(lo + 64 * ch, d, 64);
            _mm_clflush(d);
            _mm_clflush(reinterpret_cast<u8*>(d) + 64);
        }
        _mm_mfence();
    }, T > 1);
    {
        const int hv[4] = {OP_PROJ8 | (up.pk ? PACKED : 0), up.G, up.nc, up.nb};
        std::memcpy(h, hv, sizeof(hv));
        _mm_clflush(h);
        for (int ch = 0; ch < HC_RANK / 64; ch++)
            for (int m = T; m < TOK; m++) {
                u8* d = h + X_OFF + ((size_t)ch * TOK + m) * 64 * sizeof(u16);
                std::memset(d, 0, 64 * sizeof(u16));
                _mm_clflush(d);
                _mm_clflush(d + 64);
            }
        _mm_mfence();
    }
    P.pf[P_HC].rd_ms += std::chrono::duration<double, std::milli>(clk::now() - t1).count();
    const auto t2 = clk::now();
    const Impl::pphase pu = P.proj_phase(up, wa);
    P.issue(pu);
    P.pf[P_HCU].iss_ms += std::chrono::duration<double, std::milli>(clk::now() - t2).count();
    P.finish(pu, P_HCU, (double)CH * up.w_ch, t2);
    ym.base = b + P.ych(0);
    ym.ch_bytes = (size_t)P.YCH * Y_BYTES;
    ym.ch = CH;
    ym.G = up.G;
    ym.nb = up.nb;
    ym.tok = TOK;
    ym.y_unit = Y_UNIT;
    // the caller's gate read is in the next product's or the caller's time: hc()'s total from hc_begin() to here
    P.pf[P_HC].total_ms += std::chrono::duration<double, std::milli>(clk::now() - P.hc_t0).count();
}

void npu_verify8::in_proj(int il, const float* x, int T, float* y) {
    Impl& P = *p_;
    if (T > MAX_T) throw std::runtime_error("qwen4_moe verify: a pass of more than 8 tokens");
    const auto t0 = clk::now();
    const bool at = is_attn(il);
    P.dense(at ? P.in_a : P.in_g, P.d_lbo[il], P_IN, x, D, T, y, at ? IN_ATTN : IN_GDN);
    P.pf[P_IN].total_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

void npu_verify8::out_proj(int il, const float* o, int T, float* out) {
    Impl& P = *p_;
    if (T > MAX_T) throw std::runtime_error("qwen4_moe verify: a pass of more than 8 tokens");
    const auto t0 = clk::now();
    P.dense(P.out, P.d_lbo[il], P_OUT, o, P.out.K(), T, out, D);
    P.pf[P_OUT].total_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

bool npu_verify8::proj_begin(bool out, int il, const float* x, int T, std::vector<std::pair<int, int>>& host_rows) {
    Impl& P = *p_;
    if (!(out ? P.out_split : P.in_split) || T > MAX_T) return false;
    const round_t& r = P.proj_round(out, il);
    P.pj_t0 = clk::now();
    P.pj_p = P.dense_issue(r, P.d_lbo[il], x, r.K(), T);
    P.pf[out ? P_OUT : P_IN].iss_ms += Impl::ms_since(P.pj_t0);
    // channel c's rows from 16 nb (c Gs + G) on
    const int span = 16 * r.nb, n = out ? D : is_attn(il) ? IN_ATTN : IN_GDN;
    host_rows.clear();
    for (int c = 0; c < CH; c++) {
        const int r0 = span * (c * r.Gs + r.G), r1 = std::min(span * (c + 1) * r.Gs, n);
        if (r0 < r1) host_rows.emplace_back(r0, r1);
    }
    return true;
}

void npu_verify8::proj_end(bool out, int il, int T, float* y) {
    Impl& P = *p_;
    const round_t& r = P.proj_round(out, il);
    const prof_cat cat = out ? P_OUT : P_IN;
    P.finish(P.pj_p, cat, (double)CH * r.G * r.nc * r.nb * UNIT, P.pj_t0);
    const auto t2 = clk::now();
    P.dense_read(r, T, y, out ? D : is_attn(il) ? IN_ATTN : IN_GDN);
    P.pf[cat].rd_ms += Impl::ms_since(t2);
    P.pf[cat].total_ms += Impl::ms_since(P.pj_t0);
}

void npu_verify8::moe(int il, const float* x, int T, const int* top, const float* topw, const float* sgate, float* out) {
    Impl& P = *p_;
    if (T > MAX_T) throw std::runtime_error("qwen4_moe verify: a pass of more than 8 tokens");
    const auto t0 = clk::now();
    // Host-MoE (qwen4-lowmem): routed experts are zero-copy mmap'd IQ/Q2/Q3 weights run on CPU via the persistent
    // sleeping q4m::pool() (never OpenMP, avoiding team resizes across layers on Linux and Windows),
    // overlapped with the NPU shared-expert gate/up and down projections.
    const vnni::LayerHostMoe& hm = P.w->layer[il].host_moe;
    if (hm.valid()) {
        if (!P.hm_work) {
            P.hm_work = std::make_unique<vnni::HostMoeVerify8Work>();
            P.hm_work->slot_out.resize((size_t)MAX_T * TOPK * D);
            P.hm_gu.resize((size_t)MAX_T * 2 * SFF);
            P.hm_h.resize((size_t)MAX_T * SFF);
            P.hm_sd.resize((size_t)MAX_T * D);
        }
        // Overlap input quantization + unique-expert grouping with the in-flight NPU shgu phase
        Impl::pphase shgu_p;
        clk::time_point shgu_t0;
        const bool had_sh = (P.sh_il == il);
        if (had_sh) {
            P.sh_il = -1;
            shgu_p = std::move(P.sh_p);
            shgu_t0 = P.sh_t0;
        } else {
            shgu_t0 = clk::now();
            shgu_p = P.dense_issue(P.shgu, P.d_lbo[il], x, D, T);
            P.pf[P_SH].iss_ms += Impl::ms_since(shgu_t0);
        }
        vnni::prepare_host_moe_verify8(*P.hm_work, x, top, hm, T, D, TOPK);
        P.finish(shgu_p, P_SH, (double)CH * P.shgu.w_ch, shgu_t0);
        float* gu = P.hm_gu.data();
        float* h = P.hm_h.data();
        float* sd = P.hm_sd.data();
        P.dense_read(P.shgu, T, gu, 2 * SFF);
        for (int t = 0; t < T; t++)
            for (int i = 0; i < SFF; i++) h[(size_t)t * SFF + i] = silu(gu[(size_t)t * 2 * SFF + i]) * gu[(size_t)t * 2 * SFF + SFF + i];
        // Issue NPU shd asynchronously and evaluate all CPU routed experts concurrently
        const auto ts = clk::now();
        const Impl::pphase pd = P.dense_issue(P.shd, P.d_lbo[il], h, SFF, T);
        P.pf[P_SH].iss_ms += Impl::ms_since(ts);
        const auto te = clk::now();
        vnni::eval_host_moe_verify8(*P.hm_work, hm, D, FF);
        const double exp_ms = Impl::ms_since(te);
        P.finish(pd, P_SH, (double)CH * P.shd.w_ch, ts);
        P.dense_read(P.shd, T, sd, D);
        vnni::reduce_host_moe_verify8(out, P.hm_work->slot_out.data(), topw, sd, sgate, T, D, TOPK);
        P.pf[P_EXP].calls++;
        P.pf[P_EXP].run_ms += exp_ms;
        P.pf[P_EXP].total_ms += Impl::ms_since(t0);
        return;
    }
    // Q4M_VPIPE=0: each phase waits for the host's work on the one before; else the next wave runs while the host reads one
    static const bool pipe = !std::getenv("Q4M_VPIPE") || std::atoi(std::getenv("Q4M_VPIPE")) != 0;
    u8* b = P.io->data();
    std::vector<int> ids;
    for (int i = 0; i < T * TOPK; i++)
        if (std::find(ids.begin(), ids.end(), top[i]) == ids.end()) ids.push_back(top[i]);
    const int ne = (int)ids.size(), nw = (ne + 7) / 8;
    // Q4M_WAVE_BAL=0: waves of 8 and the rest; else nw waves of near-equal size (a wave's time is convex in its experts:
    // 8 298 us, 7 268, 6 246, 1 209), and the routed sum keeps the order of the waves of 8 (rows gathered, summed at the end)
    static const bool bal = !std::getenv("Q4M_WAVE_BAL") || std::atoi(std::getenv("Q4M_WAVE_BAL")) != 0;
    int wb[MAX_T * TOPK / 8 + 2];
    for (int w = 0; w <= nw; w++) wb[w] = bal ? ne * w / nw : std::min(ne, 8 * w);
    auto wave_n = [&](int w) { return wb[w + 1] - wb[w]; };
    auto wave_issue = [&](int w, Impl::pphase& p, clk::time_point& tw) {
        tw = clk::now();
        p = P.expert_phase(il, ids.data() + wb[w], wave_n(w), pipe ? w & 1 : 0);
        P.issue(p);
        P.pf[P_EXP].iss_ms += Impl::ms_since(tw);
    };
    auto put_xe = [&] {
        put_x8(b + P.H_E + X_OFF, x, T, D, 0, D);
        flush_lines(b + P.H_E, (size_t)X_UNITS_D * UNIT);
    };
    Impl::pphase pw;
    clk::time_point tw;
    // the shared expert: gate | up, h = silu(gate) up, down; out = sgate down (the first wave starts before out is read)
    {
        std::vector<float> gu((size_t)T * 2 * SFF), h((size_t)T * SFF);
        if (P.sh_il == il) {
            P.sh_il = -1;
            P.finish(P.sh_p, P_SH, (double)CH * P.shgu.w_ch, P.sh_t0);
            P.dense_read(P.shgu, T, gu.data(), 2 * SFF);
        } else P.dense(P.shgu, P.d_lbo[il], P_SH, x, D, T, gu.data(), 2 * SFF);
        for (int t = 0; t < T; t++)
            for (int i = 0; i < SFF; i++) h[(size_t)t * SFF + i] = silu(gu[(size_t)t * 2 * SFF + i]) * gu[(size_t)t * 2 * SFF + SFF + i];
        const auto ts = clk::now();
        const Impl::pphase pd = P.dense_issue(P.shd, P.d_lbo[il], h.data(), SFF, T);
        P.pf[P_SH].iss_ms += Impl::ms_since(ts);
        if (pipe) put_xe();
        P.finish(pd, P_SH, (double)CH * P.shd.w_ch, ts);
        if (pipe && nw) wave_issue(0, pw, tw);
        P.dense_read(P.shd, T, out, D);
        for (int t = 0; t < T; t++)
            for (int d = 0; d < D; d++) out[(size_t)t * D + d] *= sgate[t];
    }
    // the routed experts: the distinct ones in waves of 8, one per column
    if (!pipe) put_xe();
    std::vector<float> rows(bal ? (size_t)T * TOPK * D : 0);
    // bal: the routed sum of the waves of 8 ow in [a, b) (in order, by the expert's first place in ids / 8, then k)
    int pos[MAX_T * TOPK], summed = 0;
    if (bal)
        for (int i = 0; i < T * TOPK; i++) pos[i] = (int)(std::find(ids.begin(), ids.end(), top[i]) - ids.begin()) / 8;
    auto sum_tok = [&](int t, int a, int b) {
        float* o = out + (size_t)t * D;
        for (int ow = a; ow < b; ow++)
            for (int k = 0; k < TOPK; k++) {
                if (pos[t * TOPK + k] != ow) continue;
                const float wk = topw[t * TOPK + k];
                const float* row = rows.data() + (size_t)(t * TOPK + k) * D;
                for (int d = 0; d < D; d++) o[d] += wk * row[d];
            }
    };
    for (int w = 0; w < nw; w++) {
        const size_t w0 = wb[w];
        const int n = wave_n(w), ya = pipe ? w & 1 : 0;
        if (!pipe) wave_issue(w, pw, tw);
        P.finish(pw, P_EXP, (double)n * 2 * (GU_HALF + DN_HALF), tw);
        P.wave_ms[n] += Impl::ms_since(tw);
        P.wave_cnt[n]++;
        if (pipe && w + 1 < nw) wave_issue(w + 1, pw, tw);
        for (int j = 0; j < n; j++)
            for (int r = 0; r < 2; r++) flush_lines(b + P.yex(ya, j + 8 * r), (size_t)E_YU * Y_BYTES);
        // the waves of 8 whose experts have all landed (bal; waves are contiguous in ids)
        int done = summed;
        if (bal)
            while (done < nw && std::min(8 * (done + 1), ne) <= wb[w + 1]) done++;
        // token t's rows of the wave (each token's own out and rows: any thread)
        par_for(T, [&](int t) {
            for (int k = 0; k < TOPK; k++) {
                const int e = top[t * TOPK + k];
                const int j = (int)(std::find(ids.begin() + w0, ids.begin() + w0 + n, e) - (ids.begin() + w0));
                if (j >= n) continue;
                const float wk = topw[t * TOPK + k];
                for (int r = 0; r < 2; r++) {
                    const float* y = reinterpret_cast<const float*>(b + P.yex(ya, j + 8 * r));
                    // row 64 g + i of the half: y[g 6 96 + 64 s + 8 ((i >> 1) & 7) + t], s = 4 (i >> 5) + 2 ((i >> 4) & 1) + (i & 1)
                    if (bal) {
                        float* o = rows.data() + (size_t)(t * TOPK + k) * D + 1024 * r;
                        for (int g = 0; g < 16; g++)
                            for (int i = 0; i < 64; i++) {
                                const int s = 4 * (i >> 5) + 2 * ((i >> 4) & 1) + (i & 1);
                                o[64 * g + i] = y[g * 6 * Y_UNIT + 64 * s + 8 * ((i >> 1) & 7) + t];
                            }
                        continue;
                    }
                    float* o = out + (size_t)t * D + 1024 * r;
                    for (int g = 0; g < 16; g++)
                        for (int i = 0; i < 64; i++) {
                            const int s = 4 * (i >> 5) + 2 * ((i >> 4) & 1) + (i & 1);
                            o[64 * g + i] += wk * y[g * 6 * Y_UNIT + 64 * s + 8 * ((i >> 1) & 7) + t];
                        }
                }
            }
            if (bal) sum_tok(t, summed, done);
        }, T > 1);
        summed = done;
    }
    P.pf[P_EXP].total_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

void npu_verify8::moe_begin(int il, const float* x, int T) {
    Impl& P = *p_;
    if (T > MAX_T) throw std::runtime_error("qwen4_moe verify: a pass of more than 8 tokens");
    // Q4M_MOE_BEGIN=0: the shared expert starts in moe(), after the routing
    static const bool on = !std::getenv("Q4M_MOE_BEGIN") || std::atoi(std::getenv("Q4M_MOE_BEGIN")) != 0;
    if (!on) return;
    P.sh_t0 = clk::now();
    P.sh_p = P.dense_issue(P.shgu, P.d_lbo[il], x, D, T);
    P.pf[P_SH].iss_ms += Impl::ms_since(P.sh_t0);
    P.sh_il = il;
}

bool npu_verify8::lm_begin(const float* head, int T, std::vector<std::pair<int, int>>& host_rows) {
    Impl& P = *p_;
    if (!P.lm_G || T > MAX_T) return false;
    P.lm_t0 = clk::now();
    P.lm_p = P.dense_issue(P.lm, P.d_lm, head, D, T);
    P.pf[P_LM].iss_ms += Impl::ms_since(P.lm_t0);
    // channel c's rows from 16 nb (c lm_G + G) on
    const int span = 16 * P.lm.nb;
    host_rows.clear();
    for (int c = 0; c < CH; c++) {
        const int r0 = span * (c * P.lm_G + P.lm.G), r1 = std::min(span * (c + 1) * P.lm_G, VOCAB);
        if (r0 < r1) host_rows.emplace_back(r0, r1);
    }
    return true;
}

void npu_verify8::lm_end(int T, float* logits) {
    Impl& P = *p_;
    const round_t& r = P.lm;
    P.finish(P.lm_p, P_LM, (double)CH * r.G * r.nc * r.nb * UNIT, P.lm_t0);
    const auto t2 = clk::now();
    u8* b = P.io->data();
    // y unit 8 g + t of channel c: token t's rows 16 ((c lm_G + g) nb + bb) + i
    auto tok = [&](int t) {
        for (int c = 0; c < CH; c++) {
            const float* Y = reinterpret_cast<const float*>(b + P.ych(c));
            for (int g = 0; g < r.G; g++)
                for (int bb = 0; bb < r.nb; bb++) {
                    const int u = (c * P.lm_G + g) * r.nb + bb;
                    if (16 * u >= VOCAB) continue;
                    std::memcpy(logits + (size_t)t * VOCAB + 16 * u, Y + (size_t)(TOK * g + t) * Y_UNIT + 16 * bb, 16 * sizeof(float));
                }
        }
    };
    const int nt = std::max(1, Impl::rd_threads());
    if (nt > 1) {
        pool().run(CH, [&](int64_t i0, int64_t i1, int) {
            for (int c = (int)i0; c < (int)i1; c++) flush_lines(b + P.ych(c), (size_t)r.yu() * Y_BYTES);
        }, nt);
        pool().run(T, [&](int64_t i0, int64_t i1, int) {
            for (int t = (int)i0; t < (int)i1; t++) tok(t);
        }, nt);
    } else {
        for (int c = 0; c < CH; c++) flush_lines(b + P.ych(c), (size_t)r.yu() * Y_BYTES);
        for (int t = 0; t < T; t++) tok(t);
    }
    P.pf[P_LM].rd_ms += Impl::ms_since(t2);
    // a cycle's last device product either way (the verify's, then the draft's): no resident run left polling
    P.pst_end();
    P.pf[P_LM].total_ms += Impl::ms_since(P.lm_t0);
}

void npu_verify8::print_profile(int passes) {
    Impl& P = *p_;
    if (passes <= 0) return;
    double run = 0, total = 0;
    for (const auto& p : P.pf) { run += p.run_ms; total += p.total_ms; }
    std::fprintf(stderr, "npu verify profile, per pass (%d passes; experts' total includes the shared):\n  %-9s %7s %9s %9s %8s %8s %8s\n", passes,
                 "product", "phases", "run ms", "total ms", "GB/s", "issue", "read");
    for (int c = 0; c < P_N; c++) {
        const auto& p = P.pf[c];
        if (!p.calls) continue;
        std::fprintf(stderr, "  %-9s %7.1f %9.2f %9.2f %8.1f %8.2f %8.2f  y in first %.0f last %.0f us\n", PROF_NAME[c], (double)p.calls / passes,
                     p.run_ms / passes, p.total_ms / passes, p.run_ms > 0 ? p.bytes / p.run_ms / 1e6 : 0.0, p.iss_ms / passes, p.rd_ms / passes,
                     1e3 * P.arr_first[c] / p.calls, 1e3 * P.arr_last[c] / p.calls);
    }
    std::fill_n(P.arr_first, P_N, 0.0);
    std::fill_n(P.arr_last, P_N, 0.0);
    std::fprintf(stderr, "  %-9s %7.1f %9.2f %9.2f; %.2f resident runs per pass, %ld after the watchdog\n", "sum", (double)P.phases / passes, run / passes,
                 total / passes, (double)P.pst_runs / passes, P.pst_restarts);
    std::fprintf(stderr, "  routed wave us by experts:");
    for (int n = 1; n <= 8; n++)
        if (P.wave_cnt[n]) std::fprintf(stderr, " %d:%.0f(%ld)", n, 1e3 * P.wave_ms[n] / P.wave_cnt[n], P.wave_cnt[n]);
    std::fprintf(stderr, "\n");
    for (auto& p : P.pf) p = Impl::prof{};
    std::fill_n(P.wave_ms, 9, 0.0);
    std::fill_n(P.wave_cnt, 9, 0L);
    P.phases = P.pst_runs = P.pst_restarts = 0;
}

}  // namespace q4m
