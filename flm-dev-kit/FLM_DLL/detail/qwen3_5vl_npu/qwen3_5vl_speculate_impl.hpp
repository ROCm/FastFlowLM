// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_5vl_speculate_impl.hpp
/// \brief see qwen3_5vl_speculate.hpp: the drafter, the verify and the causal_lm speculation hooks of qwen3_5vl_npu
///
/// Included once, at the end of qwen3_5vl_npu.cpp: qwen3_5vl_npu_detail.hpp pulls in headers
/// that define functions out of line, so only one translation unit may include it.
#pragma once
#include "qwen3_5vl_npu_detail.hpp"
#include "qwen3_5vl_speculate.hpp"
#include "utils/load_trace.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>

#include <omp.h>

#include "nlohmann/json.hpp"
#include "verify/gdn_replay.hpp"

namespace {
using clk = std::chrono::steady_clock;
uint64_t us(clk::time_point a, clk::time_point b) { return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(b - a).count(); }

inline float bf_bits(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; std::memcpy(&f, &u, 4); return f; }

// the activation BO's slots, rows of R x D: S0, S1 carry the layers, a tap layer writes its tap's own slot; the last
// layer writes S1 (the lm_head's x). A verify attention reads slot `in` and writes in + 1 (one sequence, bound one
// slot up), so the slots of a tap that is an attention layer follow the slot it reads.
enum slot : int { S0 = 0, S1 = 1 };
// the 4B (taps 1, 9, 16, 23, 28; layer 23 is an attention layer reading S1, so its tap T3 is slot 2)
enum slot4b : int { T3 = 2, T0 = 3, T1 = 4, T2 = 5, T4 = 6, SLOTS_4B = 7 };
constexpr int TAPS_4B[5] = {1, 9, 16, 23, 28};
constexpr int LAYER_IN_4B[32]  = {S0, S1, T0, S0, S1, S0, S1, S0, S1, S0, T1, S0, S1, S0, S1, S0,
                                  S1, T2, S1, S0, S1, S0, T3, S1, T3, S0, S1, S0, S1, T4, S1, S0};
constexpr int LAYER_OUT_4B[32] = {S1, T0, S0, S1, S0, S1, S0, S1, S0, T1, S0, S1, S0, S1, S0, S1,
                                  T2, S1, S0, S1, S0, T3, S1, T3, S0, S1, S0, S1, T4, S1, S0, S1};
constexpr int TAP_SLOT_4B[5] = {T0, T1, T2, T3, T4};

// the slots of s.tap_layer over the target's layers (attn[i]: layer i is an attention layer); false: a layout the
// verify cannot run. Taps other than the 4B's: tap k in slot 2 + k, the other layers alternate S0 / S1 so that an
// attention layer reads S0.
bool make_slots(qwen35_spec& s, const std::vector<bool>& attn) {
    const int L = (int)attn.size(), n = (int)s.tap_layer.size();
    s.layer_in.assign(L, S0);
    s.layer_out.assign(L, S1);
    s.tap_slot.assign(n, 0);
    if (L == 32 && s.tap_layer == std::vector<int>(TAPS_4B, TAPS_4B + 5)) {
        s.layer_in.assign(LAYER_IN_4B, LAYER_IN_4B + 32);
        s.layer_out.assign(LAYER_OUT_4B, LAYER_OUT_4B + 32);
        s.tap_slot.assign(TAP_SLOT_4B, TAP_SLOT_4B + 5);
        s.slots = SLOTS_4B;
        return true;
    }
    s.slots = 2 + n;
    int cur = S0;
    for (int i = 0; i < L; i++) {
        const int k = (int)(std::find(s.tap_layer.begin(), s.tap_layer.end(), i) - s.tap_layer.begin());
        int out;
        if (k < n) out = s.tap_slot[k] = 2 + k;
        else if (attn[i]) out = cur + 1;
        else out = (i + 1 < L && attn[i + 1]) ? S0 : (cur == S0 ? S1 : S0);
        if (out == cur || (attn[i] && (cur != S0 || out != S1))) return false;
        s.layer_in[i] = cur;
        s.layer_out[i] = cur = out;
    }
    return cur == S1;
}

// The tokens per cycle a reply must reach at context `ctx` to beat one-token decode. The verify's attention streams
// the context once per two rows, so a cycle grows much faster with the context than a one-token step. cost: a cycle
// takes cost[0] + cost[1] ms and a step cost[2] + cost[3] ms per 1k tokens of context, measured per model (256-token
// replies at 1k .. 28k; see spec_load). fb_min holds at short context, where the break-even is under 2; past it, the
// break-even itself (a reply's first cycles accept a little less than the rest of it, so no margin on top).
double fallback_min(double fb_min, const float* cost, int ctx) {
    const double k = std::max(0, ctx) / 1000.0;
    return std::max(fb_min, (cost[0] + cost[1] * k) / (cost[2] + cost[3] * k));
}
}  // namespace

#if !defined(FLM_USE_HRX)
namespace {
// a window that does not complete leaves the array busy: hold the context so nothing else lands on it, then fail
void run_window(xrt::runlist& rl, const char* what) {
    rl.execute();
    std::cv_status cs = std::cv_status::timeout;
    try {
        cs = rl.wait(std::chrono::milliseconds(5000));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen3.5 verify: %s window: %s\n", what, e.what());
    }
    if (cs != std::cv_status::no_timeout) {
        if (const char* f = std::getenv("QWEN35_SUSPECT_FILE"))
            if (FILE* fp = std::fopen(f, "w")) { std::fprintf(fp, "qwen3.5 verify %s window did not complete\n", what); std::fclose(fp); }
        std::fprintf(stderr, "qwen3.5 verify: %s WINDOW DID NOT COMPLETE: holding the context 90 s\n", what);
        std::this_thread::sleep_for(std::chrono::seconds(90));
        throw std::runtime_error(std::string("qwen3.5 verify: ") + what + " window did not complete");
    }
}
// the switches into and out of the verify attention: attn, or attn2 under QWEN35_VERIFY_ATTN_G=2
const char* sw_to_attn() { return q35v::verify_attn2() ? "gdn_then_attn2" : "gdn_then_attn"; }
const char* sw_attn_to_gdn() { return q35v::verify_attn2() ? "attn2_then_gdn" : "attn_then_gdn"; }
const char* sw_attn_to_lm8() { return q35v::verify_attn2() ? "attn2_then_lm8" : "attn_then_lm8"; }
}  // namespace

bool qwen3_5vl_npu::Impl::spec_make_verify() {
    qwen35_spec& s = *this->spec;
    const std::string xdir = utils::path_join(config.exec_path, "xclbins", config.model_name);
    const std::string xb = utils::path_join(xdir, "verify.xclbin");
    if (!std::filesystem::exists(xb)) throw std::runtime_error("no " + xb);
    if (this->npu->is_preemption_enabled()) throw std::runtime_error("preemption is on (the verify needs runlists)");
    if (!this->lm_head_q4k || !q35v::lm8::fits(this->lm_head_weights.size(), s.D)) throw std::runtime_error("the lm_head is not Q4_K");
    s.vmgr = this->npu->register_xclbin(xb);
    s.vll.optional = {"gdn_then_attn2", "attn2_then_gdn", "attn2_then_lm8"};
    if (!s.vll.ensure(s.vmgr, utils::path_join(xdir, "qwen3_5_verify.switches")))
        throw std::runtime_error("no control-packet switches for verify.xclbin");
    if (q35v::verify_attn2() && !s.vll.has("gdn_then_attn2"))
        throw std::runtime_error("QWEN35_VERIFY_ATTN_G=2: qwen3_5_verify.switches has no attn2");

    s.gl = q35v::gdn_layout::build(desc, qwen35_spec::R);
    s.al = q35v::attn_layout::build(desc, qwen35_spec::R, (int)this->MAX_L, q35v::verify_attn_g());
    if (s.al.rope_dim != (int)desc.RoPE_DIM) throw std::runtime_error("rope dims disagree");
    s.xbo = s.vmgr->create_app().create_bo_buffer<bf16>(s.slots * s.LD);
    std::memset(s.xbo.data(), 0, s.xbo.size() * sizeof(bf16));
    s.xbo.sync_to_device();

    auto& lin = *static_cast<qwen3_5vl_linear_layer*>(desc.weight_desc[desc.lin_idx].get());
    const q35v::gdn_layout& g = s.gl;
    const size_t ab_words = g.ab_beta_offset - g.ab_alpha_offset;
    if (lin.ssm_alpha.get_size() != ab_words * sizeof(bf16) || lin.ssm_beta.get_size() != ab_words * sizeof(bf16))
        throw std::runtime_error("the a/b projections' size disagrees with the verify layout");

    const int L = (int)desc.num_hidden_layers;
    s.gdn_runs.resize(L);
    s.aux.resize(L);
    s.rope.resize(L);
    std::vector<std::pair<int, int>> pairs;
    for (int i = 0; i < L; i++) {
        if (is_attn_layer(i)) {
            // | cos|sin rows (per cycle) | q_norm | k_norm |
            s.rope[i] = s.vmgr->create_app().create_bo_buffer<bf16>(s.al.rope_words);
            std::memset(s.rope[i].data(), 0, s.rope[i].size() * sizeof(bf16));
            std::memcpy(s.rope[i].data() + (size_t)s.al.L * s.al.rope_dim, this->rope_rms_weights[i].data() + desc.RoPE_DIM,
                        2 * (size_t)s.al.DH * sizeof(bf16));
            continue;
        }
        // | conv taps | ssm_norm | bias block (A f32, dt f32) | alpha | beta | conv out | arena |
        buffer<bf16>& a = s.aux[i];
        a = s.vmgr->create_app().create_bo_buffer<bf16>(g.aux_words);
        std::memset(a.data(), 0, a.size() * sizeof(bf16));
        const u8* src = (const u8*)this->rope_rms_weights[i].data();
        u8* dst = (u8*)a.data();
        std::memcpy(dst, src + lin.ssm_conv1d.offset, g.conv_w_words * sizeof(bf16));
        std::memcpy(dst + g.conv_w_words * sizeof(bf16), src + lin.ssm_norm.offset, (size_t)g.head_dim * sizeof(bf16));
        std::memcpy(dst + g.ab_bias_offset * sizeof(bf16), src + lin.ssm_a.offset, (size_t)g.v_heads * sizeof(float));
        std::memcpy(dst + g.ab_bias_offset * sizeof(bf16) + (size_t)g.v_heads_padded * sizeof(float), src + lin.ssm_dt.offset,
                    (size_t)g.v_heads * sizeof(float));
        std::memcpy(dst + g.ab_alpha_offset * sizeof(bf16), src + lin.ssm_alpha.offset, ab_words * sizeof(bf16));
        std::memcpy(dst + g.ab_beta_offset * sizeof(bf16), src + lin.ssm_beta.offset, ab_words * sizeof(bf16));
        a.sync_to_device();

        const std::pair<int, int> p{s.layer_in[i], s.layer_out[i]};
        size_t k = std::find(pairs.begin(), pairs.end(), p) - pairs.begin();
        if (k == pairs.size()) {
            pairs.push_back(p);
            s.gdn_apps.push_back(s.vmgr->create_app());
            q35v::gen_gdn_seq(s.gdn_apps.back().seq(), g, (size_t)p.first * s.LD, (size_t)p.second * s.LD);
        }
        s.gdn_runs[i] = s.gdn_apps[k].create_run(s.xbo, this->proj_weights[i], this->rms_weights[i], s.aux[i], this->kv_caches[i]);
    }
    s.attn_app = s.vmgr->create_app();
    s.lm = std::make_unique<q35v::lm8>(s.vmgr->create_app(), this->lm_head_weights, s.D);
    s.ready = true;
    return true;
}

void qwen3_5vl_npu::Impl::spec_load(buffer<u8>& lm_head_q80) {
    std::string dir = this->config._json_config.value("draft_model_path", std::string());
    if (const char* e = std::getenv("FLM_DFLASH_PATH"); e && e[0]) dir = e;
    if (dir.empty()) return;
    if (const char* off = std::getenv("FLM_DFLASH"); off && std::strcmp(off, "0") == 0) {
        header_print("FLM", "FLM_DFLASH=0 -- not loading the DFlash2 drafter");
        return;
    }
    auto warn = [](const std::string& why) {
        header_print_r("WARNING", "qwen3.5: the DFlash2 drafter is not loaded (" + why + "): decoding one token at a time");
    };
    namespace dq = qwen35_dflash2;
    const std::string wfile = utils::path_join(dir, "dflash_weight.q4nx");
    const std::string vfile = utils::path_join(dir, "draft_vocab.txt");
    if (!std::filesystem::exists(wfile)) return warn("no " + wfile);
    if (this->vocab_size != dq::VOCAB || desc.num_hidden_layers != 32) return warn("not a Qwen3.5 4B / 9B target");
    this->spec = std::make_unique<qwen35_spec>();
    qwen35_spec& s = *this->spec;
    s.D = (int)desc.D;
    s.LD = (size_t)qwen35_spec::R * s.D;
    if (const char* e = std::getenv("QWEN35_COMMIT_SYNC")) s.commit_sync = std::strcmp(e, "0") != 0;
    if (const char* e = std::getenv("QWEN35_COMMIT_THREADS")) s.commit_threads = std::clamp(std::atoi(e), 1, 32);
    if (const char* e = std::getenv("QWEN35_FALLBACK_CYCLES")) s.fb_cycles = std::max(0, std::atoi(e));
    if (s.D == 4096) {
        // the 9B (fallback_min), measured at 1k .. 8k (c0 142.5 fitted): a cycle ~1.5 one-token steps at short context.
        // A bar a little under break-even (c0 135, floor 1.45) keeps more prose / CJK replies speculating, a net win.
        const float c9[4] = {135.0f, 8.96f, 93.3f, 1.23f};
        std::copy(c9, c9 + 4, s.fb_cost);
        s.fb_min = 1.45f;
    }
    if (const char* e = std::getenv("QWEN35_FALLBACK_MIN")) s.fb_min = (float)std::atof(e);
    if (const char* e = std::getenv("QWEN35_FALLBACK_COST")) {
        // "cycle ms, cycle ms per 1k, step ms, step ms per 1k"
        float c[4];
        if (std::sscanf(e, "%f,%f,%f,%f", &c[0], &c[1], &c[2], &c[3]) == 4) std::copy(c, c + 4, s.fb_cost);
    }
    size_t head_rows = 0;
    try {
        int mask_id = 248077;
        if (std::ifstream cf(utils::path_join(dir, "config.json")); cf) {
            const nlohmann::json c = nlohmann::json::parse(cf);
            mask_id = c.value("mask_token_id", mask_id);
            // the taps: dflash_config.target_layer_ids are layers, aux_hidden_state_layer_ids hidden_states (layer + 1)
            if (c.contains("dflash_config")) {
                const nlohmann::json& d = c["dflash_config"];
                mask_id = d.value("mask_token_id", mask_id);
                if (d.contains("target_layer_ids")) s.tap_layer = d["target_layer_ids"].get<std::vector<int>>();
            } else if (c.contains("aux_hidden_state_layer_ids")) {
                for (int id : c["aux_hidden_state_layer_ids"].get<std::vector<int>>()) s.tap_layer.push_back(id - 1);
            }
        }
        if (s.tap_layer.empty()) s.tap_layer.assign(TAPS_4B, TAPS_4B + 5);
        if (mask_id < 0 || mask_id >= dq::VOCAB) throw std::runtime_error("mask_token_id out of range");
        if (std::adjacent_find(s.tap_layer.begin(), s.tap_layer.end(), std::greater_equal<int>()) != s.tap_layer.end() ||
            s.tap_layer.front() < 0 || s.tap_layer.back() >= (int)desc.num_hidden_layers)
            throw std::runtime_error("the tap layers are not strictly ascending layers of the target");
        s.NTAP = (int)s.tap_layer.size();
        std::vector<bool> attn(desc.num_hidden_layers);
        for (int i = 0; i < (int)attn.size(); i++) attn[i] = is_attn_layer(i);
        if (!make_slots(s, attn)) throw std::runtime_error("no verify slot layout for the tap layers");
        {
            flm::load_trace::Scope verify_scope("qwen35.spec_verify");
            this->spec_make_verify();
        }

        auto dr = std::make_unique<dq::drafter>();
        {
            flm::load_trace::Scope drafter_scope("qwen35.drafter_load");
            dr->load(wfile);
        }
        if (dr->dims().D != s.D || dr->dims().NTAP != s.NTAP) throw std::runtime_error("the drafter's hidden size or taps disagree with the target");
        std::vector<int> ids;
        if (std::ifstream f(vfile); f) {
            for (int id; f >> id;)
                if (id >= 0 && id < dq::VOCAB) ids.push_back(id);
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        }
        if (ids.empty()) throw std::runtime_error("no " + vfile);
        // the pruned head's rows of the tied Q8_0 lm_head ([N/32][K/256] blocks: 32 x 8 bf16 scales, 32 x 256 int8)
        constexpr size_t QB = 512 + 32 * 256;
        const int cbs = s.D / 256;
        if (lm_head_q80.size() < (size_t)(dq::VOCAB / 32) * cbs * QB) throw std::runtime_error("the lm_head is not Q8_0 [VOCAB][D]");
        const u8* q = lm_head_q80.data();
        auto row = [q, cbs](int id, float* dst) {
            const int r = id % 32;
            for (int cb = 0; cb < cbs; cb++) {
                const uint8_t* b = q + ((size_t)(id / 32) * cbs + cb) * QB;
                const uint16_t* sc = (const uint16_t*)b;
                const int8_t* qs = (const int8_t*)(b + 512);
                for (int c = 0; c < 256; c++) dst[256 * cb + c] = bf_bits(sc[(c / 32) * 32 + r]) * (float)qs[c * 32 + r];
            }
        };
        {
            flm::load_trace::Scope vocab_scope("qwen35.drafter_vocab");
            dr->set_vocab(ids, row, true);
        }
        head_rows = ids.size();
        auto mm = std::make_unique<dq::npu_matmul>(s.vmgr);
        dr->set_backend(mm.get());
        buffer<bf16> e(s.D);
        {
            flm::load_trace::Scope embed_scope("qwen35.drafter_mask_embed");
            this->embed_forward(mask_id, e);
        }
        s.mask_emb.resize(s.D);
        s.anchor_emb.resize(s.D);
        for (int i = 0; i < s.D; i++) s.mask_emb[i] = (float)e[i];
        s.df_mm = std::move(mm);
        s.df = std::move(dr);
    } catch (const std::exception& ex) {
        this->spec.reset();
        return warn(ex.what());
    }
    s.taps.assign((size_t)qwen35_spec::TAP_WINDOW * s.NTAP * s.D, 0);
    // the prompt's prime on the prefill's mm_acc16 context (qwen3_5vl_prime.hpp); QWEN35_PRIME_8ROW=1: 8 rows at a time
    if (const char* e = std::getenv("QWEN35_PRIME_MIN_ROWS")) s.prime_min_rows = std::max(1, std::atoi(e));
    if (const char* e = std::getenv("QWEN35_PRIME_CHECK")) s.prime_check = std::strcmp(e, "0") != 0;
    const char* p8 = std::getenv("QWEN35_PRIME_8ROW");
    if (this->pctx && this->pctx->common_bufs.acc16 && !(p8 && p8[0] == '1')) {
        try {
            auto pr = std::make_unique<qwen3_5vl_prime>();
            pr->share = this->pctx->seq_gen->mm_share;
            if (pr->init(this->pctx->gemm_app_manager, *s.df)) s.prime = std::move(pr);
        } catch (const std::exception& ex) {
            header_print_r("WARNING", std::string("qwen3.5: the drafter's prompt prime stays on 8-row runs (") + ex.what() + ")");
        }
    }
    header_print("FLM", "DFlash2 drafter loaded from " << dir << " (" << head_rows << "-token draft head, verify of 8 on the NPU)");
}
#else
void qwen3_5vl_npu::Impl::spec_load(buffer<u8>&) {
    if (!this->config._json_config.value("draft_model_path", std::string()).empty())
        header_print_r("WARNING", "qwen3.5: the DFlash2 drafter needs the XRT runtime: decoding one token at a time");
}
#endif

bool qwen3_5vl_npu::Impl::spec_tapped(int layer_idx) {
    return this->spec && std::find(this->spec->tap_layer.begin(), this->spec->tap_layer.end(), layer_idx) != this->spec->tap_layer.end();
}

void qwen3_5vl_npu::Impl::spec_taps_finish(int layer_idx, int L_in, int pos0) {
    if (!this->spec) return;
    qwen35_spec& s = *this->spec;
    s.kv_host_ok = false;
    const int k = (int)(std::find(s.tap_layer.begin(), s.tap_layer.end(), layer_idx) - s.tap_layer.begin());
    if (k == s.NTAP) return;
    const int from = std::max(0, L_in - qwen35_spec::TAP_WINDOW);
    if (k == s.NTAP - 1) {
        // contiguous with what is kept, or a new window
        if (s.tap_hi != pos0 || s.tap_lo > pos0) s.tap_lo = pos0 + from;
        s.tap_hi = pos0 + L_in;
        s.tap_lo = std::max(s.tap_lo, s.tap_hi - qwen35_spec::TAP_WINDOW);
        s.prime_pending = true;
#if !defined(FLM_USE_HRX)
        if (s.prime) s.prime->lo = s.prime->hi = 0;   // spec_prime() makes the new rows
#endif
        // a prompt: a new reply
        s.reply_cycles = s.reply_tokens = 0;
        s.reply_off = false;
    }
}

std::function<void(int, int, bool)> qwen3_5vl_npu::Impl::spec_tap_chunk_fn(int layer_idx, const bf16* hs, int L_in, int pos0, bool& tap_done) {
    tap_done = false;
#if !defined(FLM_USE_HRX)
    static const bool no_tap_ovl = std::getenv("QWEN35_NO_TAP_OVL") != nullptr;
    static const bool no_pack_ahead = std::getenv("QWEN35_NO_PRIME_PACK_AHEAD") != nullptr;
    if (no_tap_ovl || no_pack_ahead || !this->spec) return {};
    qwen35_spec& s = *this->spec;
    if (!s.prime || s.df_broken) return {};
    const int k = (int)(std::find(s.tap_layer.begin(), s.tap_layer.end(), layer_idx) - s.tap_layer.begin());
    if (k == s.NTAP) return {};
    const int from = std::max(0, L_in - qwen35_spec::TAP_WINDOW);
    const int n = L_in - from;
    if (n < s.prime_min_rows) return {};
    const int p0 = pos0 + from, p1 = pos0 + L_in, groups = (n + 7) / 8;
    try {
        s.prime->pack_tap_begin(p0, p1);
    } catch (const std::exception& ex) {
        header_print_r("WARNING", std::string("qwen3.5: the drafter's prompt prime failed, 8-row runs from now on (") + ex.what() + ")");
        s.prime.reset();
        return {};
    }
    auto next_gi = std::make_shared<int>(0);
    auto ring = [&s](int pos) { return s.tap_row(pos); };
    return [&s, k, hs, from, p0, p1, groups, next_gi, ring, &tap_done](int /*r0*/, int r1, bool last) {
        if (!s.prime || s.df_broken) return;
        const int g_end = (r1 <= from) ? 0 : (last ? groups : std::min(groups, (r1 - from) / 8));
        const int g0 = *next_gi;
        const int g1 = std::max(g0, g_end);
        try {
            s.prime->pack_tap_groups(k, hs + (size_t)from * s.D, p0, p1, g0, g1, last, ring);
            *next_gi = g1;
            if (last) tap_done = true;
        } catch (const std::exception& ex) {
            header_print_r("WARNING", std::string("qwen3.5: the drafter's prompt prime failed, 8-row runs from now on (") + ex.what() + ")");
            s.prime.reset();
        }
    };
#else
    (void)layer_idx; (void)hs; (void)L_in; (void)pos0;
    return {};
#endif
}

void qwen3_5vl_npu::Impl::spec_taps(int layer_idx, const bf16* hs, int L_in, int pos0) {
    if (!this->spec) return;
    qwen35_spec& s = *this->spec;
    s.kv_host_ok = false;
    const int k = (int)(std::find(s.tap_layer.begin(), s.tap_layer.end(), layer_idx) - s.tap_layer.begin());
    if (k == s.NTAP) return;
    const int from = std::max(0, L_in - qwen35_spec::TAP_WINDOW);
#if !defined(FLM_USE_HRX)
    // the prime's rows [pos0 + from, pos0 + L_in) (spec_prime's lo / hi): the tap packed into the prime's x while the
    // array runs the next layers, instead of all taps after the last one; QWEN35_NO_PRIME_PACK_AHEAD=1 off
    static const bool no_pack_ahead = std::getenv("QWEN35_NO_PRIME_PACK_AHEAD") != nullptr;
    if (s.prime && !s.df_broken && !no_pack_ahead && L_in - from >= s.prime_min_rows) {
        try {
            s.prime->pack_tap(k, hs + (size_t)from * s.D, pos0 + from, pos0 + L_in, [&s](int pos) { return s.tap_row(pos); });
        } catch (const std::exception& ex) {
            header_print_r("WARNING", std::string("qwen3.5: the drafter's prompt prime failed, 8-row runs from now on (") + ex.what() + ")");
            s.prime.reset();
        }
    }
    if (!s.prime || s.df_broken || no_pack_ahead || L_in - from < s.prime_min_rows)
#endif
    {
        #pragma omp parallel for if (L_in - from >= 64)
        for (int l = from; l < L_in; l++)
            std::memcpy(s.tap_row(pos0 + l) + (size_t)k * s.D, hs + (size_t)l * s.D, s.D * sizeof(bf16));
    }
    spec_taps_finish(layer_idx, L_in, pos0);
}

void qwen3_5vl_npu::Impl::spec_prime(int L_in, int pos0, bool defer_sync) {
#if !defined(FLM_USE_HRX)
    if (!this->spec || !this->spec->prime || this->spec->df_broken) return;
    qwen35_spec& s = *this->spec;
    const int hi = pos0 + L_in, lo = std::max(s.tap_lo, pos0);
    if (s.tap_hi != hi || hi - lo < s.prime_min_rows) return;
    try {
        s.prime->run(*s.df, [&s](int pos) { return (const uint16_t*)s.tap_row(pos); }, lo, hi, defer_sync);
    } catch (const std::exception& ex) {
        header_print_r("WARNING", std::string("qwen3.5: the drafter's prompt prime failed, 8-row runs from now on (") + ex.what() + ")");
        s.prime.reset();
    }
#else
    (void)L_in; (void)pos0; (void)defer_sync;
#endif
}

void qwen3_5vl_npu::Impl::spec_prime_sync() {
#if !defined(FLM_USE_HRX)
    if (!this->spec || !this->spec->prime || this->spec->df_broken) return;
    this->spec->prime->sync_ykv();
#endif
}

void qwen3_5vl_npu::Impl::spec_forget(int L, bool reset) {
    if (!this->spec) return;
    qwen35_spec& s = *this->spec;
    s.kv_host_ok = false;
#if !defined(FLM_USE_HRX)
    if (s.prime) s.prime->lo = s.prime->hi = 0;
#endif
    s.tap_lo = s.tap_hi = std::max(0, L);
    if (reset) {
        s.df_reset_pending = true;
        s.reply_cycles = s.reply_tokens = 0;
        s.reply_off = false;
    }
}

void qwen3_5vl_npu::Impl::spec_settle(bool sequence) {
    if (!this->spec) return;
    qwen35_spec& s = *this->spec;
    if (sequence && s.ctx_stale) {
        s.ctx_stale = false;
        this->set_context_length(this->current_context_length, this->general_token_idx);
    }
    try {
        s.cw.wait();
    } catch (...) {
        // the delta-net state is half written: no more speculation, and the caller sees the error
        s.commit_failed = true;
        s.df_broken = true;
        throw;
    }
    s.sc.c_read_us += s.job_read_us;
    s.sc.c_replay_us += s.job_replay_us;
    s.sc.c_write_us += s.job_write_us;
    s.sc.c_attn_us += s.job_attn_us;
    s.job_read_us = s.job_replay_us = s.job_write_us = s.job_attn_us = 0;
}

void qwen3_5vl_npu::Impl::speculate_cycle(int last_token, int max_draft, std::vector<int>& out, const std::vector<int>* forced) {
    qwen35_spec& s = *this->spec;
#if defined(FLM_USE_HRX)
    (void)last_token;
    (void)max_draft;
    (void)out;
    (void)forced;
    s.sc.declines++;
#else
    constexpr int R = qwen35_spec::R;
    const int D = s.D, NTAP = s.NTAP, SLOTS = s.slots;
    const size_t LD = s.LD;
    const int k = forced ? (int)forced->size() - 1 : std::min(max_draft, R - 1);
    const int pos = this->current_context_length, gidx = this->general_token_idx;
    if (s.al.MAX_L != (int)this->MAX_L) {
        // update_max_length settled the commit job, then gave the attention layers new caches
        s.al = q35v::attn_layout::build(desc, R, (int)this->MAX_L, q35v::verify_attn_g());
        s.attn_pos = s.attn_gidx = -1;
    }
    // the attention layers' sequence, runs and rope rows for position p (gidx gx): a new instruction stream
    // costs a new ELF and kernel, so the commit job makes the next cycle's under the draft
    auto prep_attn = [this, &s](int p, int gx) {
        const int rd = s.al.rope_dim;
        bf16* r0 = nullptr;
        for (int i = 0; i < (int)desc.num_hidden_layers; i++) {
            if (!is_attn_layer(i)) continue;
            bf16* rp = s.rope[i].data();
            if (!r0) {
                for (int r = 0; r < R; r++)
                    for (int j = 0; j < rd / 2; j++) {
                        rp[(size_t)r * rd + j] = (bf16)cos(inv_freq[j] * (gx + r));
                        rp[(size_t)r * rd + rd / 2 + j] = (bf16)sin(inv_freq[j] * (gx + r));
                    }
                r0 = rp;
            } else {
                std::memcpy(rp, r0, (size_t)R * rd * sizeof(bf16));
            }
            s.rope[i].sync_range_to_device_exact(0, (size_t)R * rd * sizeof(bf16));
        }
        s.attn_pos = s.attn_gidx = -1;
        q35v::gen_attn_seq(s.attn_app.seq(), s.al, p, 0, s.LD, q35v::attn_rtp{});
        s.attn_runs.resize(desc.num_hidden_layers);
        for (int i = 0; i < (int)desc.num_hidden_layers; i++) {
            if (!is_attn_layer(i)) continue;
            // a layer reading slot n > 0 (the 4B's layer 23 reads S1 and writes T3): the same sequence n slots up
            if (s.layer_in[i] == S0)
                s.attn_runs[i] = s.attn_app.create_run(s.xbo, this->proj_weights[i], this->rms_weights[i], s.rope[i], this->kv_caches[i]);
            else
                s.attn_runs[i] = s.attn_app.create_run(bound_arg{&s.xbo, (size_t)s.layer_in[i] * s.LD * sizeof(bf16)}, this->proj_weights[i],
                                                       this->rms_weights[i], s.rope[i], this->kv_caches[i]);
        }
        s.attn_pos = p;
        s.attn_gidx = gx;
    };
    if (forced) {
        // spec_force_fits() checked the rest
        if (s.al.MAX_L != (int)this->MAX_L || !s.al.fits(pos) || k < 0 || k >= R) return;
    } else if (s.reply_off) {
        s.sc.fallback_steps++;
        return;
    } else if (!s.ready || !s.df || s.df_broken || k <= 0 || pos <= 0 || !s.al.fits(pos) || last_token < 0 || last_token >= this->vocab_size) {
        s.sc.declines++;
        return;
    }
    const auto t0 = clk::now();
    int blk[R];
    int ext_rows = 0;
    clk::time_point t1, t2, t3, t4, t5, tp, tq, tr, tw, tl;
    try {
        // the array to the drafter, cold: another context may have run since
        {
            xrt::runlist rl = s.vmgr->create_runlist();
            rl.add(s.vll.make_run("cold_draft"));
            run_window(rl, "draft");
        }
        if (forced) {
            // the verify starts from the drafter's overlay; the drafter takes the block's taps at the next cycle
            std::copy(forced->begin(), forced->end(), blk);
            t1 = t2 = clk::now();
        } else {
        if (s.df_reset_pending) {
            s.df->reset();
            s.df_reset_pending = false;
        }
        const int have = std::min(s.df->context_length(), pos);
        if (have < pos) {
            if (s.tap_hi == pos && s.tap_lo < pos) {
                const int from = std::max(have, s.tap_lo);
                if (from > have) s.df->restart(from);
                ext_rows = pos - from;
                // the prompt's rows primed on the prefill context: those of [mid, end), 8-row runs for the rest (the
                // rows of forced blocks after the prompt: [end, pos))
                qwen3_5vl_prime* pr = s.prime && s.prime->lo < s.prime->hi && s.prime->hi <= pos && s.prime->hi > from ? s.prime.get() : nullptr;
                const int mid = pr ? std::max(from, pr->lo) : pos;
                const int end = pr ? pr->hi : pos;
                auto fill_ext = [&](int a, int b) {
                    if (b <= a) return;
                    const int rows = b - a;
                    s.ext.resize((size_t)rows * NTAP * D);
                    #pragma omp parallel for if (rows >= 16)
                    for (int p = a; p < b; p++) {
                        const uint16_t* src = s.tap_row(p);
                        float* dst = s.ext.data() + (size_t)(p - a) * NTAP * D;
                        for (int i = 0; i < NTAP * D; i++) dst[i] = bf_bits(src[i]);
                    }
                };
                if (mid > from) {
                    fill_ext(from, mid);
                    s.df->extend(from, mid - from, s.ext.data());
                }
                if (pr) {
                    s.df->extend_kv(mid, end - mid, [pr, mid](int t) { return pr->row(mid + t); });
                    if (s.prime_check) {
                        // DIAG: the 8-row prime of the same rows, K / V compared per layer
                        const int NL = s.df->dims().NL, KVD = s.df->dims().KVD();
                        std::vector<float> keep((size_t)(end - mid) * NL * 2 * KVD);
                        for (int p = mid; p < end; p++)
                            for (int l = 0; l < NL; l++)
                                for (int v = 0; v < 2; v++)
                                    std::memcpy(&keep[(((size_t)(p - mid) * NL + l) * 2 + v) * KVD], s.df->ctx_row(l, p, v), KVD * 4);
                        fill_ext(mid, end);
                        s.df->extend(mid, end - mid, s.ext.data());
                        for (int l = 0; l < NL; l++)
                            for (int v = 0; v < 2; v++) {
                                double dd = 0, nn = 0, mx = 0;
                                for (int p = mid; p < end; p++) {
                                    const float* a = &keep[(((size_t)(p - mid) * NL + l) * 2 + v) * KVD];
                                    const float* b = s.df->ctx_row(l, p, v);
                                    for (int i = 0; i < KVD; i++) {
                                        dd += (double)(a[i] - b[i]) * (a[i] - b[i]);
                                        nn += (double)b[i] * b[i];
                                        mx = std::max(mx, (double)std::fabs(a[i] - b[i]));
                                    }
                                }
                                std::printf("[prime-check] rows %d layer %d %s rel_rms %.4f max_abs %.4f\n", end - mid, l, v ? "V" : "K",
                                            std::sqrt(dd / std::max(nn, 1e-30)), mx);
                            }
                        // keep the prime's rows (what the drafter runs on without the check)
                        s.df->extend_kv(mid, end - mid, [pr, mid](int t) { return pr->row(mid + t); });
                    }
                    pr->lo = pr->hi = 0;
                }
                if (end < pos) {
                    fill_ext(end, pos);
                    s.df->extend(end, pos - end, s.ext.data());
                }
            } else {
                // tokens ran without taps (one-token decode): the drafter starts over at the anchor
                s.df->restart(pos);
                s.sc.restarts++;
            }
        } else if (s.df->context_length() != pos) {
            s.df->extend(pos, 0, nullptr);
        }
        t1 = clk::now();
        {
            buffer<bf16> e(D);
            this->embed_forward(last_token, e);
            for (int i = 0; i < D; i++) s.anchor_emb[i] = (float)e[i];
        }
        blk[0] = last_token;
        const qwen35_dflash2::lm_head_fn no_lm = [](const float*, int, float*) { throw std::runtime_error("no full lm_head"); };
        s.df->draft(pos, last_token, s.anchor_emb.data(), s.mask_emb.data(), no_lm, blk + 1);
        t2 = clk::now();
        }
    } catch (const std::exception& e) {
        header_print_r("WARNING", std::string("qwen3.5: the DFlash2 drafter failed (") + e.what() + "); decoding one token at a time");
        s.df_broken = true;
        s.sc.declines++;
        return;
    }
    for (int j = k + 1; j < R; j++) blk[j] = blk[k];

    // ---- verify: the block's embeddings into S0, 32 layers, the lm_head ----
    std::vector<int> arg(R);
    try {
        for (int r = 0; r < R; r++) {
            buffer<bf16> row(s.xbo.data() + (size_t)r * D, D);
            this->embed_forward(blk[r], row);
        }
        s.xbo.sync_range_to_device_exact(0, LD * sizeof(bf16));
        tw = clk::now();
        spec_settle(false);   // the previous cycle's commit job, which ran under the draft
        tp = clk::now();
        if (s.attn_pos != pos || s.attn_gidx != gidx) {
            prep_attn(pos, gidx);
            s.sc.attn_misses++;
        }
        static const bool layer_prof = [] { const char* e = std::getenv("QWEN35_VERIFY_LAYER_PROF"); return e && e[0] == '1'; }();
        if (layer_prof) {
            // DIAG: every run in a runlist of its own, timed by kind (each pays one submission)
            auto one = [&s](xrt::run r, uint64_t& acc) {
                const auto a = clk::now();
                xrt::runlist l = s.vmgr->create_runlist();
                l.add(std::move(r));
                run_window(l, "layer prof");
                acc += us(a, clk::now());
            };
            tl = clk::now();
            one(s.vll.make_run("draft_then_gdn"), s.sc.lp_sw_us);
            bool attn = false;
            for (int i = 0; i < (int)desc.num_hidden_layers; i++) {
                const bool a = is_attn_layer(i);
                if (a != attn) one(s.vll.make_run(a ? sw_to_attn() : sw_attn_to_gdn()), s.sc.lp_sw_us);
                attn = a;
                if (a) one(s.attn_runs[i], s.sc.lp_attn_us);
                else one(s.gdn_runs[i], s.sc.lp_gdn_us);
            }
            one(s.vll.make_run(attn ? sw_attn_to_lm8() : sw_to_attn()), s.sc.lp_sw_us);
        } else {
        xrt::runlist rl = s.vmgr->create_runlist();
        rl.add(s.vll.make_run("draft_then_gdn"));
        bool attn = false;
        for (int i = 0; i < (int)desc.num_hidden_layers; i++) {
            const bool a = is_attn_layer(i);
            if (a != attn) rl.add(s.vll.make_run(a ? sw_to_attn() : sw_attn_to_gdn()));
            attn = a;
            rl.add(a ? s.attn_runs[i] : s.gdn_runs[i]);
        }
        rl.add(s.vll.make_run(attn ? sw_attn_to_lm8() : sw_to_attn()));
        tl = clk::now();
        run_window(rl, "layers");
        }
        t3 = clk::now();
        // the last layer's rows (S1) and the taps (the commit copies them), slots S1 .. SLOTS - 1
        s.xbo.sync_range_from_device_exact((size_t)S1 * LD * sizeof(bf16), (size_t)(SLOTS - S1) * LD * sizeof(bf16));
        s.lm->pack(s.xbo.data() + (size_t)S1 * LD, R, D, this->x.data() + D);
        tq = clk::now();
        {
            xrt::runlist rl2 = s.vmgr->create_runlist();
            rl2.add(s.lm->run());
            rl2.add(s.vll.make_run("lm8_then_gdn"));
            run_window(rl2, "lm_head");
        }
        tr = clk::now();
        s.lm->sync_y();
        s.lm->argmax(R, this->vocab_size, arg.data());
        t4 = clk::now();
    } catch (const std::exception& e) {
        if (s.commit_failed) throw;
        // the target's state is untouched: the delta-net layers only read theirs, the attention rows past pos are free
        header_print_r("WARNING", std::string("qwen3.5: the verify failed (") + e.what() + "); decoding one token at a time");
        s.df_broken = true;
        s.sc.declines++;
        return;
    }

    // ---- accept: row j's token (argmax, or the chooser's) against draft j + 1 ----
    const int V = this->vocab_size;
    s.logits.resize((size_t)R * V);
    s.logit_done = 0;
    auto row_logits = [&](int j) {
        for (; s.logit_done <= j; s.logit_done++) s.lm->logits(s.logit_done, V, s.logits.data() + (size_t)s.logit_done * V);
        return s.logits.data() + (size_t)j * V;
    };
    auto is_stop = [&s](int t) { return std::find(s.stop_tokens.begin(), s.stop_tokens.end(), t) != s.stop_tokens.end(); };
    int accepted = 0;
    bool stopped = false;
    if (forced) out = *forced;
    else for (int j = 0; j <= k; j++) {
        const int c = s.chooser ? s.chooser(j, row_logits(j), V) : arg[j];
        out.push_back(c);
        if (is_stop(c)) {
            stopped = j < k && c == blk[j + 1];
            break;
        }
        if (j == k || c != blk[j + 1]) break;
        accepted++;
    }
    const int commit = (int)out.size();
    int acc_stat = accepted;
    if (stopped && !s.chooser) {
        acc_stat++;
        while (acc_stat < k && arg[acc_stat] == blk[acc_stat + 1]) acc_stat++;
    }

    // ---- commit: the taps; a job under the next draft: delta-net state over blk[0 .. commit), the attention rows past the commit ----
    try {
        const bool read_kv = !s.kv_host_ok;
        const int next = pos + commit, next_gidx = gidx + commit;
        const bool next_attn = s.al.fits(next);
        auto job = [this, &s, commit, read_kv, prep_attn, pos, next, next_gidx, next_attn] {
            const q35v::gdn_layout& g = s.gl;
            const auto a = clk::now();
            std::vector<q35v::gdn_replay_layer> ly;
            for (int i = 0; i < (int)desc.num_hidden_layers; i++) {
                if (is_attn_layer(i)) continue;
                s.aux[i].sync_range_from_device_exact(g.conv_out_offset * sizeof(bf16), (g.aux_words - g.conv_out_offset) * sizeof(bf16));
                if (read_kv) this->kv_caches[i].sync_from_device();
                ly.push_back({s.aux[i].data(), this->kv_caches[i].data()});
            }
            const auto b = clk::now();
            q35v::gdn_replay(g, ly, commit);
            const auto c = clk::now();
            for (int i = 0; i < (int)desc.num_hidden_layers; i++)
                if (!is_attn_layer(i)) this->kv_caches[i].sync_range_to_device_exact(0, g.state_words * sizeof(bf16));
            const auto d = clk::now();
            // the attention rows past the commit: zeroed here, off the cycle (16 small syncs)
            for (int i = 0; i < (int)desc.num_hidden_layers; i++) {
                if (!is_attn_layer(i) || commit == R) continue;
                bf16* kv = this->kv_caches[i].data();
                const size_t kb = s.al.k_at(pos + commit), ke = s.al.k_at(pos + R), vb = s.al.v_at(pos + commit), ve = s.al.v_at(pos + R);
                std::memset((void*)(kv + kb), 0, (ke - kb) * sizeof(bf16));
                std::memset((void*)(kv + vb), 0, (ve - vb) * sizeof(bf16));
                this->kv_caches[i].sync_range_to_device_exact(kb * sizeof(bf16), (ke - kb) * sizeof(bf16));
                this->kv_caches[i].sync_range_to_device_exact(vb * sizeof(bf16), (ve - vb) * sizeof(bf16));
            }
            // the next cycle's attention runs (the verify makes them itself if the next call is not that cycle)
            if (next_attn) prep_attn(next, next_gidx);
            s.job_read_us = us(a, b);
            s.job_replay_us = us(b, c);
            s.job_write_us = us(c, d);
            s.job_attn_us = us(d, clk::now());
        };
        // current once the job is done: everything that reads the caches settles first
        s.kv_host_ok = true;
        if (s.commit_sync) {
            job();
        } else {
            const int nt = s.commit_threads;
            s.cw.post([job, nt] {
                omp_set_num_threads(nt);
                job();
            });
        }
        // the committed rows' taps continue the window
        if (s.tap_hi != pos) s.tap_lo = pos;
        const uint16_t* xs = reinterpret_cast<const uint16_t*>(s.xbo.data());
        for (int r = 0; r < commit; r++)
            for (int t = 0; t < NTAP; t++)
                std::memcpy(s.tap_row(pos + r) + (size_t)t * D, xs + (size_t)s.tap_slot[t] * LD + (size_t)r * D, D * sizeof(uint16_t));
        s.tap_hi = pos + commit;
        s.tap_lo = std::max(s.tap_lo, s.tap_hi - qwen35_spec::TAP_WINDOW);
        // the verify does not use the decode sequence: it is rebuilt when one-token decode needs it (spec_settle)
        this->current_context_length = pos + commit;
        this->general_token_idx = gidx + commit;
        s.ctx_stale = true;
    } catch (...) {
        out.clear();
        throw;
    }
    t5 = clk::now();
    if (forced) {
        // the last row's logits, as a prefill returns them; a prompt starts a reply (spec_taps)
        s.lm->logits(commit - 1, V, s.logits.data());
        for (int i = 0; i < V; i++) this->logits_valid[i] = (bf16)s.logits[i];
        // logits_valid is the host side of the decode lm_head's output: lines left dirty here are written back over
        // the next forward()'s logits when it syncs them (that token then repeats or skips one, ~1% of resumes)
        this->logits.sync_range_to_device_exact(0, (size_t)V * sizeof(bf16));
        s.logit_rows = 0;
        s.sc.forced++;
        s.sc.forced_rows += commit;
        s.sc.forced_us += us(t0, clk::now());
        s.reply_cycles = s.reply_tokens = 0;
        s.reply_off = false;
        return;
    }
    s.logit_rows = commit;
    s.sc.cycles++;
    s.sc.drafted += k;
    s.sc.accepted += acc_stat;
    s.sc.tokens += commit;
    s.sc.hist[std::min(acc_stat, R - 1)]++;
    s.sc.draft_us += us(t1, t2);
    {
        const auto& ph = s.df->last_phases();
        s.sc.d_dyn += ph.dyn; s.sc.d_attn += ph.attn; s.sc.d_mm += ph.mm;
        s.sc.d_elem += ph.elem; s.sc.d_lm += ph.lm; s.sc.d_sel += ph.sel;
    }
    s.sc.verify_us += us(t2, t4);
    s.sc.layers_us += us(t2, t3);
    s.sc.lm_us += us(t3, t4);
    s.sc.commit_us += us(t4, t5);
    s.sc.prep_us += us(t2, tw) + us(tp, tl);
    s.sc.c_wait_us += us(tw, tp);
    s.sc.pack_us += us(t3, tq);
    s.sc.lm_read_us += us(tr, t4);
    if (s.prime_pending && ext_rows > 0) {
        s.last_prime_us = us(t0, t1);
        s.sc.prime_us += s.last_prime_us;
        s.sc.prime_cycles++;
        s.sc.prime_rows += ext_rows;
        s.sc.cycle_us += us(t1, t5);
    } else {
        s.sc.extend_us += us(t0, t1);
        s.sc.extend_rows += ext_rows;
        s.sc.cycle_us += us(t0, t5);
    }
    s.prime_pending = false;
    // the reply's first cycles say whether drafting pays on it: below fallback_min() tokens per cycle, one-token decode
    // is faster
    s.reply_cycles++;
    s.reply_tokens += commit;
    if (s.fb_cycles > 0 && s.reply_cycles == s.fb_cycles && s.reply_tokens < fallback_min(s.fb_min, s.fb_cost, pos) * s.reply_cycles) {
        s.reply_off = true;
        s.sc.fallback_replies++;
    }
#endif
}

std::string qwen3_5vl_npu::Impl::spec_stats_line() const {
    if (!this->spec || this->spec->sc.cycles == 0) return std::string();
    const qwen35_spec::counters& c = this->spec->sc;
    char buf[256];
    std::snprintf(buf, sizeof buf, "DFlash acceptance length: %.2f, hit rate: %.1f%%", (double)c.accepted / c.cycles,
                  100.0 * c.accepted / std::max<uint64_t>(1, c.drafted));
    std::string s(buf);
    if (c.declines) s += ", " + std::to_string((unsigned long long)c.declines) + " declined";
    if (c.fallback_replies)
        s += ", " + std::to_string((unsigned long long)c.fallback_replies) + " replies (" +
             std::to_string((unsigned long long)c.fallback_steps) + " tokens) decoded one token at a time";
    return s;
}

std::string qwen3_5vl_npu::Impl::spec_timing_block() const {
    if (!this->spec || this->spec->sc.cycles == 0) return std::string();
    const qwen35_spec::counters& c = this->spec->sc;
    const double cyc = (double)c.cycle_us;
    auto pct = [cyc](uint64_t v) { return cyc > 0 ? 100.0 * v / cyc : 0.0; };
    char buf[4096];
    int n = 0;
    n += std::snprintf(buf + n, sizeof buf - n, "    DFlash phase breakdown (%llu cycles, %llu tokens):\n", (unsigned long long)c.cycles,
                       (unsigned long long)c.tokens);
    if (c.prime_cycles)
        n += std::snprintf(buf + n, sizeof buf - n, "      Prime   (%llu prompts, %llu rows):    %9.1f ms  %8.3f ms/row   [charged to prefill]\n",
                           (unsigned long long)c.prime_cycles, (unsigned long long)c.prime_rows, c.prime_us / 1e3,
                           c.prime_rows ? c.prime_us / 1e3 / c.prime_rows : 0.0);
    if (c.forced)
        n += std::snprintf(buf + n, sizeof buf - n, "      Forced  (%llu prefills, %llu rows):  %9.1f ms  %8.2f ms/block   [one verify block each]\n",
                           (unsigned long long)c.forced, (unsigned long long)c.forced_rows, c.forced_us / 1e3, c.forced_us / 1e3 / c.forced);
    n += std::snprintf(buf + n, sizeof buf - n, "      Extend  (%llu rows):                %9.1f ms  %5.1f%%  %8.2f ms/cycle\n",
                       (unsigned long long)c.extend_rows, c.extend_us / 1e3, pct(c.extend_us), c.extend_us / 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n, "      Draft   (%llu block passes, %d layers): %9.1f ms  %5.1f%%  %8.2f ms/pass\n",
                       (unsigned long long)c.cycles, this->spec->df->dims().NL, c.draft_us / 1e3, pct(c.draft_us), c.draft_us / 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n, "        draft phases: dyn %.2f, attn %.2f, mm %.2f, elem %.2f, lm %.2f, sel %.2f (ms/pass)\n",
                       c.d_dyn * 1e3 / c.cycles, c.d_attn * 1e3 / c.cycles, c.d_mm * 1e3 / c.cycles, c.d_elem * 1e3 / c.cycles,
                       c.d_lm * 1e3 / c.cycles, c.d_sel * 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n, "      Verify (%llu x %d rows):             %9.1f ms  %5.1f%%  %8.2f ms/verify (layers %.2f, lm_head %.2f)\n",
                       (unsigned long long)c.cycles, qwen35_spec::R, c.verify_us / 1e3, pct(c.verify_us), c.verify_us / 1e3 / c.cycles,
                       c.layers_us / 1e3 / c.cycles, c.lm_us / 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n, "        host: %.2f before the layers window, %.2f read x + pack, %.2f read y + argmax (ms/cycle)\n",
                       c.prep_us / 1e3 / c.cycles, c.pack_us / 1e3 / c.cycles, c.lm_read_us / 1e3 / c.cycles);
    if (c.lp_gdn_us)
        n += std::snprintf(buf + n, sizeof buf - n, "        layer prof: 24 gdn %.2f, 8 attn %.2f, switches %.2f (ms/cycle, one runlist per run)\n",
                           c.lp_gdn_us / 1e3 / c.cycles, c.lp_attn_us / 1e3 / c.cycles, c.lp_sw_us / 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n, "      Commit  (accept + rollback):        %9.1f ms  %5.1f%%  %8.2f ms/cycle\n", c.commit_us / 1e3,
                       pct(c.commit_us), c.commit_us / 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n,
                       "        job under the next draft: read arenas %.2f, replay %.2f, write state %.2f, next attention runs %.2f; "
                       "the verify waited %.2f for it (ms/cycle); %llu cycles made their attention runs inline\n",
                       c.c_read_us / 1e3 / c.cycles, c.c_replay_us / 1e3 / c.cycles, c.c_write_us / 1e3 / c.cycles,
                       c.c_attn_us / 1e3 / c.cycles, c.c_wait_us / 1e3 / c.cycles, (unsigned long long)c.attn_misses);
    n += std::snprintf(buf + n, sizeof buf - n, "      Cycle total:                        %9.1f ms  %8.1f ms/cycle  %.1f ms/token\n", cyc / 1e3,
                       cyc / 1e3 / c.cycles, c.tokens ? cyc / 1e3 / c.tokens : 0.0);
    n += std::snprintf(buf + n, sizeof buf - n, "      Drafts accepted per cycle (0..7):");
    for (int i = 0; i < qwen35_spec::R; i++) n += std::snprintf(buf + n, sizeof buf - n, " %llu", (unsigned long long)c.hist[i]);
    if (c.restarts) n += std::snprintf(buf + n, sizeof buf - n, "; %llu cold restarts", (unsigned long long)c.restarts);
    if (c.fallback_replies)
        n += std::snprintf(buf + n, sizeof buf - n,
                           "; %llu replies one token at a time after %d cycles below %.2f tokens/cycle, more at long context (%llu tokens)",
                           (unsigned long long)c.fallback_replies, this->spec->fb_cycles, this->spec->fb_min,
                           (unsigned long long)c.fallback_steps);
    std::snprintf(buf + n, sizeof buf - n, "\n");
    return std::string(buf);
}

// ===============================================
// causal_lm speculation hooks
// ===============================================
bool qwen3_5vl_npu::supports_speculation() const {
    const Impl* d = this->_impl;
    return d->spec && d->spec->ready && d->spec->df && !d->spec->df_broken;
}

bool qwen3_5vl_npu::speculation_fits(int context_length) const {
#if defined(FLM_USE_HRX)
    (void)context_length;
    return false;
#else
    const Impl* d = this->_impl;
    if (!this->supports_speculation()) return false;
    // the layout as the next cycle rebuilds it after update_max_length()
    q35v::attn_layout al = d->spec->al;
    al.MAX_L = (int)d->MAX_L;
    return al.fits(context_length);
#endif
}

std::vector<int> qwen3_5vl_npu::speculate(int last_token, int max_draft) {
    Impl* d = this->_impl;
    std::vector<int> out;
    if (!d->spec) return out;
    d->spec->logit_rows = 0;
    d->spec->last_prime_us = 0;
    qwen3_5vl_array_lock array(true);
    d->speculate_cycle(last_token, max_draft, out);
    return out;
}

bool qwen3_5vl_npu::Impl::spec_force_fits(int n) const {
#if defined(FLM_USE_HRX)
    (void)n;
    return false;
#else
    // QWEN35_NO_FORCE_BLOCK=1: every prefill on the prefill path
    static const bool off = [] { const char* e = std::getenv("QWEN35_NO_FORCE_BLOCK"); return e && e[0] == '1'; }();
    const qwen35_spec* s = this->spec.get();
    if (off || !s || !s->ready || !s->df || s->df_broken || s->commit_failed || n < 1 || n > qwen35_spec::R ||
        this->current_context_length <= 0)
        return false;
    // after update_max_length() the next cycle rebuilds the layout first
    return s->al.MAX_L == (int)this->MAX_L && s->al.fits(this->current_context_length);
#endif
}

bool qwen3_5vl_npu::Impl::spec_force(std::vector<int>& ids) {
    for (int t : ids)
        if (t < 0 || t >= this->vocab_size) return false;
    std::vector<int> out;
    this->spec->logit_rows = 0;
    speculate_cycle(ids[0], 0, out, &ids);
    return out.size() == ids.size();
}

uint64_t qwen3_5vl_npu::last_speculation_prime_us() const { return this->_impl->spec ? this->_impl->spec->last_prime_us : 0; }

void qwen3_5vl_npu::set_stop_tokens(const std::vector<int>& ids) {
    if (this->_impl->spec) this->_impl->spec->stop_tokens = ids;
}

void qwen3_5vl_npu::set_speculation_chooser(std::function<int(int, const float*, int)> chooser) {
    if (this->_impl->spec) this->_impl->spec->chooser = std::move(chooser);
}

double qwen3_5vl_npu::mean_accepted_length() const {
    const qwen35_spec* s = this->_impl->spec.get();
    return s && s->sc.cycles ? (double)s->sc.accepted / s->sc.cycles : 0.0;
}

double qwen3_5vl_npu::draft_hit_rate() const {
    const qwen35_spec* s = this->_impl->spec.get();
    return s && s->sc.drafted ? (double)s->sc.accepted / s->sc.drafted : 0.0;
}

uint64_t qwen3_5vl_npu::speculation_cycles() const { return this->_impl->spec ? this->_impl->spec->sc.cycles : 0; }

std::string qwen3_5vl_npu::speculation_stats() const { return this->_impl->spec_stats_line(); }

void qwen3_5vl_npu::report_speculation_stats() const {
    const std::string line = this->_impl->spec_stats_line();
    if (!line.empty()) header_print("FLM", line);
}

std::string qwen3_5vl_npu::speculation_timing() const { return this->_impl->spec_timing_block(); }

double qwen3_5vl_npu::speculation_phase_fraction() const {
    const qwen35_spec* s = this->_impl->spec.get();
    if (!s || !s->sc.cycle_us) return 0.0;
    const qwen35_spec::counters& c = s->sc;
    return (double)(c.extend_us + c.draft_us + c.verify_us + c.commit_us) / c.cycle_us;
}

const float* qwen3_5vl_npu::last_speculation_logits(int& rows, int& vocab) const {
    qwen35_spec* s = this->_impl->spec.get();
    rows = s ? s->logit_rows : 0;
    vocab = rows > 0 ? this->_impl->vocab_size : 0;
    if (rows <= 0) return nullptr;
#if !defined(FLM_USE_HRX)
    for (; s->logit_done < rows; s->logit_done++)
        s->lm->logits(s->logit_done, vocab, s->logits.data() + (size_t)s->logit_done * vocab);
#endif
    return s->logits.data();
}

void qwen3_5vl_npu::reset_speculation_stats() {
    if (this->_impl->spec) this->_impl->spec->sc = qwen35_spec::counters{};
}
