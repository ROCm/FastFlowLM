// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_speculate_impl.hpp
/// \brief see muse_glimmer_speculate.hpp: the drafter, the verify and the causal_lm speculation hooks of
///        muse_glimmer_npu (muse-glimmer1.5-dflash2:30b)
/// \note Included once, at the end of muse_glimmer_npu.cpp: muse_glimmer_npu_detail.hpp pulls in headers that define
///       functions out of line, so only one translation unit may include it. A copy of qwen3_5vl_npu's cycle without
///       the delta-net parts (Muse is attention only), the prompt prime and forced blocks.
#pragma once
#include "muse_glimmer_npu_detail.hpp"
#include "muse_glimmer_speculate.hpp"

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

#include "nlohmann/json.hpp"

namespace {
using spec_clk = std::chrono::steady_clock;
uint64_t spec_us(spec_clk::time_point a, spec_clk::time_point b) {
    return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
}

inline float spec_bf_bits(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; std::memcpy(&f, &u, 4); return f; }

// the drafter's taps when its config.json has none: the outputs of layers 1, 13, 25, 37, 49
constexpr int MUSE_TAPS[5] = {1, 13, 25, 37, 49};
// the drafter's mask token when its config.json has none
constexpr int MUSE_MASK_ID = 201818;

// The tokens per cycle a reply must reach at context `ctx` to beat one-token decode: a cycle takes cost[0] + cost[1]
// ms and a step cost[2] + cost[3] ms per 1k tokens of context (see muse_spec::fb_cost). fb_min holds at short
// context, past it the break-even itself.
double spec_fallback_min(double fb_min, const float* cost, int ctx) {
    const double k = std::max(0, ctx) / 1000.0;
    return std::max(fb_min, (cost[0] + cost[1] * k) / (cost[2] + cost[3] * k));
}
}  // namespace

#if !defined(FLM_USE_HRX)
namespace {
// a window that does not complete leaves the array busy: hold the context so nothing else lands on it, then fail
void spec_run_window(xrt::runlist& rl, const char* what) {
    rl.execute();
    std::cv_status cs = std::cv_status::timeout;
    try {
        cs = rl.wait(std::chrono::milliseconds(5000));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "muse verify: %s window: %s\n", what, e.what());
    }
    if (cs != std::cv_status::no_timeout) {
        if (const char* f = std::getenv("MUSE_SUSPECT_FILE"))
            if (FILE* fp = std::fopen(f, "w")) { std::fprintf(fp, "muse verify %s window did not complete\n", what); std::fclose(fp); }
        std::fprintf(stderr, "muse verify: %s WINDOW DID NOT COMPLETE: holding the context 90 s\n", what);
        std::this_thread::sleep_for(std::chrono::seconds(90));
        throw std::runtime_error(std::string("muse verify: ") + what + " window did not complete");
    }
}
}  // namespace

/// The verify's context, switches, activation BO, rope BOs and lm_head once; the layer runs bind the K/V caches, so
/// they are dropped here and made again for the next position (update_max_length calls this after it moves the
/// caches).
bool muse_glimmer_npu::Impl::spec_make_verify() {
    muse_spec& s = *this->spec;
    const int L = (int)desc.num_hidden_layers;
    if (!s.vmgr) {
        const std::string xdir = utils::path_join(config.exec_path, "xclbins", config.model_name);
        const std::string xb = utils::path_join(xdir, "verify.xclbin");
        if (!std::filesystem::exists(xb)) throw std::runtime_error("no " + xb);
        if (this->npu->is_preemption_enabled()) throw std::runtime_error("preemption is on (the verify needs runlists)");
        if (!this->npu_lm_head || !muse_verify::muse_lm8::fits(this->lm_head_weights.size(), s.D))
            throw std::runtime_error("the lm_head is not on the NPU");
        s.vmgr = this->npu->register_xclbin(xb);
        if (!s.vll.ensure(s.vmgr, utils::path_join(xdir, "muse_verify.switches")))
            throw std::runtime_error("no control-packet switches for verify.xclbin");
        s.vl_swa = s.vmgr->create_app();
        s.vl_full = s.vmgr->create_app();
        s.xbo = s.vmgr->create_app().create_bo_buffer<bf16>((size_t)s.slots * s.LD);
        std::memset(s.xbo.data(), 0, s.xbo.size() * sizeof(bf16));
        s.xbo.sync_to_device();
        // | cos|sin rows (per cycle; a NoPE layer's stay cos 1, sin 0) | q_norm | k_norm |
        const size_t rw = muse_verify::rope_words(desc), rd = desc.RoPE_DIM, half = rd / 2;
        s.vrope.resize(L);
        for (int i = 0; i < L; i++) {
            buffer<bf16>& r = s.vrope[i];
            r = s.vmgr->create_app().create_bo_buffer<bf16>(rw);
            std::memset(r.data(), 0, rw * sizeof(bf16));
            if (!desc.has_rope(i))
                for (int row = 0; row < muse_spec::R; row++)
                    for (size_t j = 0; j < half; j++) r[row * rd + j] = (bf16)1.0f;
            std::memcpy(r.data() + muse_spec::R * rd, this->rope_rms_weights[i].data() + desc.RoPE_DIM, 2 * (size_t)desc.DH * sizeof(bf16));
            r.sync_to_device();
        }
        s.lm = std::make_unique<muse_verify::muse_lm8>(s.vmgr->create_app(), this->lm_head_weights, s.D, desc.logit_softcap,
                                                       desc.output_multiplier);
    }
    s.vl_runs.assign(L, xrt::run());
    s.vl_pos = -1;
    s.vl_max = this->MAX_L;
    s.ready = true;
    return true;
}

void muse_glimmer_npu::Impl::spec_load(Q4NX& q4nx) {
    std::string dir = this->config._json_config.value("draft_model_path", std::string());
    if (const char* e = std::getenv("FLM_DFLASH_PATH"); e && e[0]) dir = e;
    if (dir.empty()) return;
    if (const char* off = std::getenv("FLM_DFLASH"); off && std::strcmp(off, "0") == 0) {
        header_print("FLM", "FLM_DFLASH=0 -- not loading the DFlash2 drafter");
        return;
    }
    auto warn = [](const std::string& why) {
        header_print_r("WARNING", "muse: the DFlash2 drafter is not loaded (" + why + "): decoding one token at a time");
    };
    namespace dq = muse_dflash2;
    const std::string wfile = utils::path_join(dir, "dflash_weight.q4nx");
    const std::string vfile = utils::path_join(dir, "draft_vocab.txt");
    if (this->host_only) return warn("the engine runs on the host");
    if (!std::filesystem::exists(wfile)) return warn("no " + wfile);
    if ((int)desc.vocab_size != dq::VOCAB) return warn("not a Muse-Glimmer-1.5 target");
    this->spec = std::make_unique<muse_spec>();
    muse_spec& s = *this->spec;
    s.D = (int)desc.D;
    s.LD = (size_t)muse_spec::R * s.D;
    s.slots = (int)desc.num_hidden_layers + 1;
    if (const char* e = std::getenv("MUSE_COMMIT_SYNC")) s.commit_sync = std::strcmp(e, "0") != 0;
    if (const char* e = std::getenv("MUSE_FALLBACK_CYCLES")) s.fb_cycles = std::max(0, std::atoi(e));
    if (const char* e = std::getenv("MUSE_FALLBACK_MIN")) s.fb_min = (float)std::atof(e);
    if (const char* e = std::getenv("MUSE_FALLBACK_COST")) {
        // "cycle ms, cycle ms per 1k, step ms, step ms per 1k"
        float c[4];
        if (std::sscanf(e, "%f,%f,%f,%f", &c[0], &c[1], &c[2], &c[3]) == 4) std::copy(c, c + 4, s.fb_cost);
    }
    size_t head_rows = 0;
    try {
        int mask_id = MUSE_MASK_ID;
        if (std::ifstream cf(utils::path_join(dir, "config.json")); cf) {
            const nlohmann::json c = nlohmann::json::parse(cf);
            mask_id = c.value("mask_token_id", mask_id);
            // the taps: dflash_config.target_layer_ids are layers (their outputs)
            if (c.contains("dflash_config")) {
                const nlohmann::json& d = c["dflash_config"];
                mask_id = d.value("mask_token_id", mask_id);
                if (d.contains("target_layer_ids")) s.tap_layer = d["target_layer_ids"].get<std::vector<int>>();
            }
        }
        if (s.tap_layer.empty()) s.tap_layer.assign(MUSE_TAPS, MUSE_TAPS + 5);
        if (mask_id < 0 || mask_id >= dq::VOCAB) throw std::runtime_error("mask_token_id out of range");
        if (std::adjacent_find(s.tap_layer.begin(), s.tap_layer.end(), std::greater_equal<int>()) != s.tap_layer.end() ||
            s.tap_layer.front() < 0 || s.tap_layer.back() >= (int)desc.num_hidden_layers)
            throw std::runtime_error("the tap layers are not strictly ascending layers of the target");
        s.NTAP = (int)s.tap_layer.size();
        this->spec_make_verify();

        auto dr = std::make_unique<dq::drafter>();
        dr->load(wfile);
        if (dr->dims().D != s.D || dr->dims().NTAP != s.NTAP) throw std::runtime_error("the drafter's hidden size or taps disagree with the target");
        std::vector<int> ids;
        if (std::ifstream f(vfile); f) {
            for (int id; f >> id;)
                if (id >= 0 && id < dq::VOCAB) ids.push_back(id);
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        }
        if (ids.empty()) throw std::runtime_error("no " + vfile);
        {
            // the pruned head's rows of the target's own Q4_K lm_head, in model.q4nx's plain block order
            // [VOCAB/32][D/256][4736] (the engine's copy is reordered for the NPU): taken as they are
            buffer<u8> w;
            q4nx.load_weights(w, "lm_head.weight");
            const size_t blk = (size_t)(s.D / 256) * muse_glimmer_desc::Q4K_BLOCK_BYTES;
            if (w.size() < (size_t)(dq::VOCAB / 32) * blk) throw std::runtime_error("lm_head.weight is not Q4_K [VOCAB][D]");
            const u8* q = w.data();
            dr->set_vocab_q4k(ids, [q, blk](int id, int* r) {
                *r = id % 32;
                return (const uint8_t*)(q + (size_t)(id / 32) * blk);
            });
        }
        head_rows = ids.size();
        auto mm = std::make_unique<dq::npu_matmul>(s.vmgr);
        dr->set_backend(mm.get());
        // the block's input rows are the RAW embedding rows (the decode path's are RMS normed)
        const bf16* m = this->embedding->w.data() + (size_t)mask_id * s.D;
        s.mask_emb.resize(s.D);
        s.anchor_emb.resize(s.D);
        for (int i = 0; i < s.D; i++) s.mask_emb[i] = (float)m[i];
        s.df_mm = std::move(mm);
        s.df = std::move(dr);
    } catch (const std::exception& ex) {
        this->spec.reset();
        return warn(ex.what());
    }
    s.taps.assign((size_t)muse_spec::TAP_WINDOW * s.NTAP * s.D, 0);
    header_print("FLM", "DFlash2 drafter loaded from " << dir << " (" << head_rows << "-token draft head, verify of 8 on the NPU)");
}
#else
bool muse_glimmer_npu::Impl::spec_make_verify() { return false; }

void muse_glimmer_npu::Impl::spec_load(Q4NX&) {
    if (!this->config._json_config.value("draft_model_path", std::string()).empty())
        header_print_r("WARNING", "muse: the DFlash2 drafter needs the XRT runtime: decoding one token at a time");
}
#endif

bool muse_glimmer_npu::Impl::spec_tapped(int layer_idx) {
    return this->spec && std::find(this->spec->tap_layer.begin(), this->spec->tap_layer.end(), layer_idx) != this->spec->tap_layer.end();
}

void muse_glimmer_npu::Impl::spec_taps(int layer_idx, const bf16* hs, int L_in, int pos0) {
    if (!this->spec) return;
    muse_spec& s = *this->spec;
    const int k = (int)(std::find(s.tap_layer.begin(), s.tap_layer.end(), layer_idx) - s.tap_layer.begin());
    if (k == s.NTAP) return;
    const int from = std::max(0, L_in - muse_spec::TAP_WINDOW);
    for (int l = from; l < L_in; l++)
        std::memcpy(s.tap_row(pos0 + l) + (size_t)k * s.D, hs + (size_t)l * s.D, s.D * sizeof(bf16));
    if (k == s.NTAP - 1) {
        // contiguous with what is kept, or a new window
        if (s.tap_hi != pos0 || s.tap_lo > pos0) s.tap_lo = pos0 + from;
        s.tap_hi = pos0 + L_in;
        s.tap_lo = std::max(s.tap_lo, s.tap_hi - muse_spec::TAP_WINDOW);
        // a prompt: a new reply
        s.reply_cycles = s.reply_tokens = 0;
        s.reply_off = false;
    }
}

void muse_glimmer_npu::Impl::spec_forget(int L, bool reset) {
    if (!this->spec) return;
    muse_spec& s = *this->spec;
    s.tap_lo = s.tap_hi = std::max(0, L);
    if (reset) {
        s.df_reset_pending = true;
        s.reply_cycles = s.reply_tokens = 0;
        s.reply_off = false;
    }
}

int muse_glimmer_npu::Impl::spec_sync_drafter(int pos) {
#if defined(FLM_USE_HRX)
    (void)pos;
    throw std::runtime_error("no drafter on HRX");
#else
    muse_spec& s = *this->spec;
    int ext_rows = 0;
    const int D = s.D, NTAP = s.NTAP;
    // the array to the drafter, cold: another context may have run since
    {
        xrt::runlist rl = s.vmgr->create_runlist();
        rl.add(s.vll.make_run("cold_draft"));
        spec_run_window(rl, "draft");
    }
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
            s.ext.resize((size_t)ext_rows * NTAP * D);
            for (int p = from; p < pos; p++) {
                const uint16_t* src = s.tap_row(p);
                float* dst = s.ext.data() + (size_t)(p - from) * NTAP * D;
                for (int i = 0; i < NTAP * D; i++) dst[i] = spec_bf_bits(src[i]);
            }
            s.df->extend(from, ext_rows, s.ext.data());
        } else {
            // tokens ran without taps (one-token decode): the drafter starts over at the anchor
            s.df->restart(pos);
            s.sc.restarts++;
        }
    } else if (s.df->context_length() != pos) {
        s.df->extend(pos, 0, nullptr);
    }
    return ext_rows;
#endif
}

void muse_glimmer_npu::Impl::spec_save_drafter(hybrid_engine_state& state) {
    auto* st = dynamic_cast<muse_saved_state*>(&state);
    if (!st) return;
    st->df = {};
    if (!this->spec) return;
    muse_spec& s = *this->spec;
    if (!s.ready || !s.df || s.df_broken || this->current_context_length <= 0) return;
    // its taps go in now, as the next cycle would put them
    try {
        spec_sync_drafter(this->current_context_length);
        s.df->save_context(st->df);
    } catch (const std::exception& e) {
        header_print_r("WARNING", std::string("muse: the DFlash2 drafter failed (") + e.what() + "); decoding one token at a time");
        s.df_broken = true;
        st->df = {};
    }
}

void muse_glimmer_npu::Impl::spec_load_drafter(const hybrid_engine_state& state) {
    if (!this->spec) return;
    muse_spec& s = *this->spec;
    const auto* st = dynamic_cast<const muse_saved_state*>(&state);
    const int L = this->current_context_length;
    if (st && s.ready && s.df && !s.df_broken && st->df.filled == L && L > 0) {
        try {
            s.df->load_context(st->df);
            s.tap_lo = s.tap_hi = L;
            s.df_reset_pending = false;
            s.reply_cycles = s.reply_tokens = 0;
            s.reply_off = false;
            return;
        } catch (const std::exception&) {
            // a misshapen one: start over
        }
    }
    spec_forget(L, true);
}

void muse_glimmer_npu::Impl::spec_wait() {
    if (!this->spec) return;
    muse_spec& s = *this->spec;
    try {
        s.cw.wait();
    } catch (...) {
        // the job only makes the next verify's runs (it reports its own errors): a throw here is a bug
        s.commit_failed = true;
        s.df_broken = true;
        throw;
    }
    s.sc.c_vl_us += s.job_vl_us;
    s.job_vl_us = 0;
}

void muse_glimmer_npu::Impl::spec_settle(bool sequence) {
    if (!this->spec) return;
    muse_spec& s = *this->spec;
    spec_wait();
    // the verify rows past the context (the last cycles' rejected drafts): zero again, as plain decode, the prefill and
    // the state copies expect; ranged syncs of exactly those rows
    const size_t ctx = (size_t)std::max(0, this->current_context_length);
    if (s.dirty_hi > ctx) {
        const size_t hi = std::min<size_t>(s.dirty_hi, this->MAX_L), cr = desc.kv_col_row();
        if (hi > ctx) {
            for (buffer<bf16>& kv : this->kv_caches) {
                if (!kv.has_bo()) continue;
                for (int col = 0; col < muse_glimmer_desc::ATTN_COLS; col++)
                    for (int v = 0; v < 2; v++) {
                        const size_t off = desc.kv_block_offset(col, v, this->MAX_L) + ctx * cr, n = (hi - ctx) * cr;
                        std::memset((void*)(kv.data() + off), 0, n * sizeof(bf16));
                        kv.sync_range_to_device_exact(off * sizeof(bf16), n * sizeof(bf16));
                    }
            }
            s.sc.settle_zero++;
            s.sc.settle_rows += hi - ctx;
        }
    }
    s.dirty_hi = 0;
    if (sequence && s.ctx_stale) {
        s.ctx_stale = false;
        this->set_context_length(this->current_context_length);
    }
}

void muse_glimmer_npu::Impl::speculate_cycle(int last_token, int max_draft, std::vector<int>& out) {
    muse_spec& s = *this->spec;
#if defined(FLM_USE_HRX)
    (void)last_token;
    (void)max_draft;
    (void)out;
    s.sc.declines++;
#else
    constexpr int R = muse_spec::R;
    const int D = s.D, NTAP = s.NTAP, NL = (int)desc.num_hidden_layers, V = (int)desc.vocab_size;
    const size_t LD = s.LD;
    const int k = std::min(max_draft, R - 1);
    const int pos = this->current_context_length;
    // the verify layers' sequences, runs and rope rows for position p: a new instruction stream costs a new ELF and
    // kernel, so the commit job makes the next cycle's under the draft
    auto prep_vl = [this, &s](int p) {
        s.vl_pos = -1;
        const size_t rd = desc.RoPE_DIM, half = rd / 2;
        bf16* r0 = nullptr;
        for (int i = 0; i < (int)desc.num_hidden_layers; i++) {
            if (!desc.has_rope(i)) continue;
            bf16* rp = s.vrope[i].data();
            if (!r0) {
                // NEOX cos / sin of positions p .. p + 7, from a double angle as _set_rope
                for (int r = 0; r < R; r++)
                    for (size_t j = 0; j < half; j++) {
                        const double angle = (double)desc.inv_freq[j] * (double)(p + r);
                        rp[r * rd + j] = (bf16)(float)std::cos(angle);
                        rp[r * rd + half + j] = (bf16)(float)std::sin(angle);
                    }
                r0 = rp;
            } else {
                std::memcpy(rp, r0, R * rd * sizeof(bf16));
            }
            s.vrope[i].sync_range_to_device_exact(0, R * rd * sizeof(bf16));
        }
        muse_verify::gen_verify_seq(s.vl_swa.seq(), desc, p, true, this->MAX_L);
        muse_verify::gen_verify_seq(s.vl_full.seq(), desc, p, false, this->MAX_L);
        for (int i = 0; i < (int)desc.num_hidden_layers; i++) {
            // layer i reads slot i and writes slot i + 1 (the kernel's x in at 0, h out at R x D)
            npu_app& app = desc.is_sliding(i) ? s.vl_swa : s.vl_full;
            s.vl_runs[i] = app.create_run(bound_arg{&s.xbo, (size_t)i * s.LD * sizeof(bf16)}, this->proj_weights[i],
                                          this->rms_weights[i], s.vrope[i], this->kv_caches[i]);
        }
        s.vl_pos = p;
    };
    if (s.reply_off) {
        s.sc.fallback_steps++;
        return;
    }
    if (!s.ready || !s.df || s.df_broken || k <= 0 || pos <= 0 || s.vl_max != this->MAX_L || !muse_verify::fits(pos, this->MAX_L) ||
        last_token < 0 || last_token >= V) {
        s.sc.declines++;
        return;
    }
    const auto t0 = spec_clk::now();
    int blk[R];
    int ext_rows = 0;
    spec_clk::time_point t1, t2, t3, t4, t5, tp, tq, tr, tw, tl;
    try {
        // the array to the drafter, cold: another context may have run since
        ext_rows = spec_sync_drafter(pos);
        t1 = spec_clk::now();
        const bf16* a = this->embedding->w.data() + (size_t)last_token * D;
        for (int i = 0; i < D; i++) s.anchor_emb[i] = (float)a[i];
        blk[0] = last_token;
        const muse_dflash2::lm_head_fn no_lm = [](const float*, int, float*) { throw std::runtime_error("no full lm_head"); };
        s.df->draft(pos, last_token, s.anchor_emb.data(), s.mask_emb.data(), no_lm, blk + 1);
        t2 = spec_clk::now();
    } catch (const std::exception& e) {
        header_print_r("WARNING", std::string("muse: the DFlash2 drafter failed (") + e.what() + "); decoding one token at a time");
        s.df_broken = true;
        s.sc.declines++;
        return;
    }
    for (int j = k + 1; j < R; j++) blk[j] = blk[k];
    for (int j = 1; j < R; j++)
        if (blk[j] < 0 || blk[j] >= V) blk[j] = blk[0];   // never verified as a match: the row only has to run

    // ---- verify: the block's normed embeddings into slot 0, 52 layers, the lm_head ----
    std::vector<int> arg(R);
    try {
        for (int r = 0; r < R; r++)
            muse_cpu::rms_norm_row(s.xbo.data() + (size_t)r * D, this->embedding->w.data() + (size_t)blk[r] * D, nullptr, D,
                                   desc.rms_norm_eps);
        s.xbo.sync_range_to_device_exact(0, LD * sizeof(bf16));
        tw = spec_clk::now();
        spec_wait();   // the previous cycle's commit job, which ran under the draft
        tp = spec_clk::now();
        if (s.vl_pos != pos) {
            prep_vl(pos);
            s.sc.vl_misses++;
        }
        // the layers write K/V rows pos .. pos + 7: those past the commit are zeroed on settle
        s.dirty_hi = std::max(s.dirty_hi, (size_t)pos + R);
        xrt::runlist rl = s.vmgr->create_runlist();
        rl.add(s.vll.make_run("draft_then_vl"));
        for (int i = 0; i < NL; i++) rl.add(s.vl_runs[i]);
        rl.add(s.vll.make_run("vl_then_lm8"));
        tl = spec_clk::now();
        spec_run_window(rl, "layers");
        t3 = spec_clk::now();
        // the taps (the commit copies them) and the last layer's rows
        for (int t = 0; t < NTAP; t++)
            s.xbo.sync_range_from_device_exact((size_t)(s.tap_layer[t] + 1) * LD * sizeof(bf16), LD * sizeof(bf16));
        s.xbo.sync_range_from_device_exact((size_t)NL * LD * sizeof(bf16), LD * sizeof(bf16));
        s.lm->pack(s.xbo.data() + (size_t)NL * LD, R, D, this->final_norm.data());
        tq = spec_clk::now();
        {
            xrt::runlist rl2 = s.vmgr->create_runlist();
            rl2.add(s.lm->run());
            rl2.add(s.vll.make_run("lm8_then_draft"));
            spec_run_window(rl2, "lm_head");
        }
        tr = spec_clk::now();
        s.lm->sync_y();
        s.lm->argmax(R, V, arg.data());
        t4 = spec_clk::now();
    } catch (const std::exception& e) {
        if (s.commit_failed) throw;
        // the target's state is untouched: the K/V rows past pos are free (dirty_hi has them)
        header_print_r("WARNING", std::string("muse: the verify failed (") + e.what() + "); decoding one token at a time");
        s.df_broken = true;
        s.sc.declines++;
        return;
    }

    // ---- accept: row j's token (argmax, or the chooser's) against draft j + 1 ----
    s.logits.resize((size_t)R * V);
    s.logit_done = 0;
    auto row_logits = [&](int j) {
        for (; s.logit_done <= j; s.logit_done++) s.lm->logits(s.logit_done, V, s.logits.data() + (size_t)s.logit_done * V);
        return s.logits.data() + (size_t)j * V;
    };
    auto is_stop = [&s](int t) { return std::find(s.stop_tokens.begin(), s.stop_tokens.end(), t) != s.stop_tokens.end(); };
    int accepted = 0;
    bool stopped = false;
    for (int j = 0; j <= k; j++) {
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

    // ---- commit: the taps, the context length; a job under the next draft makes the next verify's runs ----
    try {
        const int next = pos + commit;
        const bool next_vl = muse_verify::fits(next, this->MAX_L);
        auto job = [&s, prep_vl, next, next_vl] {
            const auto a = spec_clk::now();
            if (next_vl) {
                try {
                    prep_vl(next);
                } catch (const std::exception& e) {
                    // vl_pos stays -1: the next cycle makes them itself (and fails there if it has to)
                    header_print_r("WARNING", std::string("muse: the next verify's runs failed (") + e.what() + ")");
                }
            }
            s.job_vl_us = spec_us(a, spec_clk::now());
        };
        if (s.commit_sync) job();
        else s.cw.post(job);
        // the committed rows' taps continue the window
        if (s.tap_hi != pos) s.tap_lo = pos;
        const uint16_t* xs = reinterpret_cast<const uint16_t*>(s.xbo.data());
        for (int r = 0; r < commit; r++)
            for (int t = 0; t < NTAP; t++)
                std::memcpy(s.tap_row(pos + r) + (size_t)t * D, xs + (size_t)(s.tap_layer[t] + 1) * LD + (size_t)r * D,
                            D * sizeof(uint16_t));
        s.tap_hi = pos + commit;
        s.tap_lo = std::max(s.tap_lo, s.tap_hi - muse_spec::TAP_WINDOW);
        // the verify does not use the decode sequence: it is rebuilt when one-token decode needs it (spec_settle)
        this->current_context_length = pos + commit;
        this->dirty_rows = std::max(this->dirty_rows, (size_t)this->current_context_length);
        s.ctx_stale = true;
    } catch (...) {
        out.clear();
        throw;
    }
    t5 = spec_clk::now();
    s.logit_rows = commit;
    s.sc.cycles++;
    s.sc.drafted += k;
    s.sc.accepted += acc_stat;
    s.sc.tokens += commit;
    s.sc.hist[std::min(acc_stat, R - 1)]++;
    s.sc.draft_us += spec_us(t1, t2);
    {
        const auto& ph = s.df->last_phases();
        s.sc.d_dyn += ph.dyn; s.sc.d_attn += ph.attn; s.sc.d_mm += ph.mm;
        s.sc.d_elem += ph.elem; s.sc.d_lm += ph.lm; s.sc.d_sel += ph.sel;
    }
    s.sc.verify_us += spec_us(t2, t4);
    s.sc.layers_us += spec_us(t2, t3);
    s.sc.lm_us += spec_us(t3, t4);
    s.sc.commit_us += spec_us(t4, t5);
    s.sc.prep_us += spec_us(t2, tw) + spec_us(tp, tl);
    s.sc.c_wait_us += spec_us(tw, tp);
    s.sc.pack_us += spec_us(t3, tq);
    s.sc.lm_read_us += spec_us(tr, t4);
    s.sc.extend_us += spec_us(t0, t1);
    s.sc.extend_rows += ext_rows;
    s.sc.cycle_us += spec_us(t0, t5);
    // the reply's first cycles say whether drafting pays on it: below spec_fallback_min() tokens per cycle, one-token
    // decode is faster
    s.reply_cycles++;
    s.reply_tokens += commit;
    if (s.fb_cycles > 0 && s.reply_cycles == s.fb_cycles && s.reply_tokens < spec_fallback_min(s.fb_min, s.fb_cost, pos) * s.reply_cycles) {
        s.reply_off = true;
        s.sc.fallback_replies++;
    }
#endif
}

std::string muse_glimmer_npu::Impl::spec_stats_line() const {
    if (!this->spec || this->spec->sc.cycles == 0) return std::string();
    const muse_spec::counters& c = this->spec->sc;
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

std::string muse_glimmer_npu::Impl::spec_timing_block() const {
    if (!this->spec || this->spec->sc.cycles == 0) return std::string();
    const muse_spec::counters& c = this->spec->sc;
    const double cyc = (double)c.cycle_us;
    auto pct = [cyc](uint64_t v) { return cyc > 0 ? 100.0 * v / cyc : 0.0; };
    char buf[4096];
    int n = 0;
    n += std::snprintf(buf + n, sizeof buf - n, "    DFlash phase breakdown (%llu cycles, %llu tokens):\n", (unsigned long long)c.cycles,
                       (unsigned long long)c.tokens);
    n += std::snprintf(buf + n, sizeof buf - n, "      Extend  (%llu rows):                %9.1f ms  %5.1f%%  %8.2f ms/cycle\n",
                       (unsigned long long)c.extend_rows, c.extend_us / 1e3, pct(c.extend_us), c.extend_us / 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n, "      Draft   (%llu block passes, %d layers): %9.1f ms  %5.1f%%  %8.2f ms/pass\n",
                       (unsigned long long)c.cycles, this->spec->df->dims().NL, c.draft_us / 1e3, pct(c.draft_us), c.draft_us / 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n, "        draft phases: dyn %.2f, attn %.2f, mm %.2f, elem %.2f, lm %.2f, sel %.2f (ms/pass)\n",
                       c.d_dyn * 1e3 / c.cycles, c.d_attn * 1e3 / c.cycles, c.d_mm * 1e3 / c.cycles, c.d_elem * 1e3 / c.cycles,
                       c.d_lm * 1e3 / c.cycles, c.d_sel * 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n, "      Verify (%llu x %d rows):             %9.1f ms  %5.1f%%  %8.2f ms/verify (layers %.2f, lm_head %.2f)\n",
                       (unsigned long long)c.cycles, muse_spec::R, c.verify_us / 1e3, pct(c.verify_us), c.verify_us / 1e3 / c.cycles,
                       c.layers_us / 1e3 / c.cycles, c.lm_us / 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n, "        host: %.2f before the layers window, %.2f read x + pack, %.2f read y + argmax (ms/cycle)\n",
                       c.prep_us / 1e3 / c.cycles, c.pack_us / 1e3 / c.cycles, c.lm_read_us / 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n, "      Commit  (accept + taps):            %9.1f ms  %5.1f%%  %8.2f ms/cycle\n", c.commit_us / 1e3,
                       pct(c.commit_us), c.commit_us / 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n,
                       "        job under the next draft: next verify runs %.2f; the verify waited %.2f for it (ms/cycle); "
                       "%llu cycles made their verify runs inline; %llu settles zeroed %llu rows\n",
                       c.c_vl_us / 1e3 / c.cycles, c.c_wait_us / 1e3 / c.cycles, (unsigned long long)c.vl_misses,
                       (unsigned long long)c.settle_zero, (unsigned long long)c.settle_rows);
    n += std::snprintf(buf + n, sizeof buf - n, "      Cycle total:                        %9.1f ms  %8.1f ms/cycle  %.1f ms/token\n", cyc / 1e3,
                       cyc / 1e3 / c.cycles, c.tokens ? cyc / 1e3 / c.tokens : 0.0);
    n += std::snprintf(buf + n, sizeof buf - n, "      Drafts accepted per cycle (0..7):");
    for (int i = 0; i < muse_spec::R; i++) n += std::snprintf(buf + n, sizeof buf - n, " %llu", (unsigned long long)c.hist[i]);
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
bool muse_glimmer_npu::supports_speculation() const {
    const Impl* d = this->_impl;
    return d->spec && d->spec->ready && d->spec->df && !d->spec->df_broken;
}

std::vector<int> muse_glimmer_npu::speculate(int last_token, int max_draft) {
    Impl* d = this->_impl;
    std::vector<int> out;
    if (!d->spec) return out;
    d->spec->logit_rows = 0;
    muse_vision_array_lock array(true);
    d->speculate_cycle(last_token, max_draft, out);
    return out;
}

/// no prompt prime: the prompt's taps go through the drafter's extend in the first cycle
uint64_t muse_glimmer_npu::last_speculation_prime_us() const { return 0; }

void muse_glimmer_npu::set_stop_tokens(const std::vector<int>& ids) {
    if (this->_impl->spec) this->_impl->spec->stop_tokens = ids;
}

void muse_glimmer_npu::set_speculation_chooser(std::function<int(int, const float*, int)> chooser) {
    if (this->_impl->spec) this->_impl->spec->chooser = std::move(chooser);
}

double muse_glimmer_npu::mean_accepted_length() const {
    const muse_spec* s = this->_impl->spec.get();
    return s && s->sc.cycles ? (double)s->sc.accepted / s->sc.cycles : 0.0;
}

double muse_glimmer_npu::draft_hit_rate() const {
    const muse_spec* s = this->_impl->spec.get();
    return s && s->sc.drafted ? (double)s->sc.accepted / s->sc.drafted : 0.0;
}

uint64_t muse_glimmer_npu::speculation_cycles() const { return this->_impl->spec ? this->_impl->spec->sc.cycles : 0; }

std::string muse_glimmer_npu::speculation_stats() const { return this->_impl->spec_stats_line(); }

std::string muse_glimmer_npu::speculation_timing() const { return this->_impl->spec_timing_block(); }

const float* muse_glimmer_npu::last_speculation_logits(int& rows, int& vocab) const {
    muse_spec* s = this->_impl->spec.get();
    rows = s ? s->logit_rows : 0;
    vocab = rows > 0 ? (int)this->_impl->desc.vocab_size : 0;
    if (rows <= 0) return nullptr;
#if !defined(FLM_USE_HRX)
    for (; s->logit_done < rows; s->logit_done++)
        s->lm->logits(s->logit_done, vocab, s->logits.data() + (size_t)s->logit_done * vocab);
#endif
    return s->logits.data();
}

void muse_glimmer_npu::reset_speculation_stats() {
    if (this->_impl->spec) this->_impl->spec->sc = muse_spec::counters{};
}
