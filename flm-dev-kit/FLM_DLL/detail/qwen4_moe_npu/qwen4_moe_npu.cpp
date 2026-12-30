// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_npu.cpp
/// \brief qwen4_moe_npu: the causal_lm interface over q4m::model
#include "qwen4_moe_host.hpp"
#include "qwen4_moe_npu_detail.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>

#include "qwen4_moe_tq4.hpp"
#include "utils/debug_utils.hpp"
#include "utils/state_stream.hpp"

using namespace q4m;

namespace {

const nlohmann::json& text_config(const LM_Config& config) {
    const nlohmann::json& t = config.sub("text_config");
    return t.empty() ? config._json_config : t;
}

constexpr int PREFILL_CHUNK = 2048;   // tokens per prefill pass

int model_max_length(const LM_Config& config) {
    return cfg_get<int>(text_config(config), "max_position_embeddings", 1 << 20);
}

}  // namespace

// =============================================================================
// Impl
// =============================================================================
qwen4_moe_npu::Impl::Impl(LM_Config config, npu_xclbin_manager* npu, qwen4_moe_npu* parent, int MAX_L)
    : config(config), npu(npu), parent(parent), MAX_L(MAX_L), logits_f32(VOCAB), logits(VOCAB) {
    const nlohmann::json& t = text_config(this->config);
    check_config(t);
    this->MAX_L = std::clamp(MAX_L, 1, model_max_length(this->config));
    if (q4m::tq4::plane4_requested() && !q4m::tq4::plane4())
        header_print_r("WARNING", "qwen4_moe: FLM_TQ4_PLANE4=1 needs FLM_TQ4=1; using the bf16 KV cache");
    if (q4m::tq4::plane4()) {
        const size_t plane_rows = (size_t)(((this->MAX_L + 15) / 16) * 16);
        const size_t cache_bytes = (size_t)N_ATTN * plane_rows *
                                   q4m::tq4::plane4_layout::LAYER_KEY_BYTES;
        header_print("FLM", "TQ4 plane4 KV cache active (" << N_ATTN
                         << " attn layers, "
                         << q4m::tq4::plane4_layout::LAYER_KEY_BYTES
                         << " B/tok, " << (cache_bytes / (1024 * 1024)) << " MiB, "
                         << flm::tq4::plane4_simd_name(DH) << ")");
    }
    LOG_VERBOSE(1, "qwen4_moe: D " << D << ", " << NL << " layers (attention every 4th), " << HC << " streams x rank " << HC_RANK
                                   << ", attention " << NH << "q/" << NKV << "kv x " << DH << ", GDN " << GK_H << "/" << GV_H
                                   << " x " << GDH << ", " << NE << " experts top-" << TOPK << " x " << FF << ", vocab " << VOCAB
                                   << ", n-gram layer " << PLE_LAYER << ", MAX_L " << this->MAX_L);
}

qwen4_moe_npu::Impl::~Impl() {
    // the backends' buffers and runs are released on the compute thread, like they were used
    this->compute.call([this] {
        this->drop_backends("");
        this->vision.reset();
    });
}

void qwen4_moe_npu::Impl::make_backends() {
    const char* dec_on = std::getenv("Q4M_NPU_DECODE");
    if (dec_on && std::strcmp(dec_on, "0") == 0) return;
    const std::string dir = utils::path_join(this->config.exec_path, "xclbins", this->config.model_name);
    try {
        this->dec = std::make_unique<npu_decode>(*this->npu, utils::path_join(dir, "decode.xclbin"), this->model.w());
        this->model.set_backend(this->dec.get());
        const char* pre_on = std::getenv("Q4M_NPU_PREFILL");
        if (!(pre_on && std::strcmp(pre_on, "0") == 0)) {
            this->pre = std::make_unique<npu_prefill>(*this->npu, utils::path_join(dir, "prefill_overlay.xclbin"), *this->dec);
            this->model.set_prefill_backend(this->pre.get());
        }
    } catch (const std::exception& e) {
        this->drop_backends(e.what());
    }
}

void qwen4_moe_npu::Impl::drop_backends(const std::string& why) {
    if (!why.empty()) header_print_r("FLM", "qwen4_moe: decode and prefill on the host (" + why + ")");
    this->model.set_verify_backend(nullptr);
    this->model.set_prefill_backend(nullptr);
    this->model.set_backend(nullptr);
    this->ver.reset();   // it runs on the decode's buffers
    this->pre.reset();
    this->dec.reset();
}

bool qwen4_moe_npu::Impl::rebuild_backends(const std::string& why) {
    if (this->rebuilds_left < 0) {
        const char* e = std::getenv("Q4M_NPU_REBUILDS");
        this->rebuilds_left = e ? std::max(0, std::atoi(e)) : 2;
    }
    if (this->rebuilds_left == 0 || !this->dec) {
        this->drop_backends(why);
        return false;
    }
    this->rebuilds_left--;
    header_print_r("WARNING", "qwen4_moe: an NPU run did not complete (" + why + "): making the NPU backends again");
    this->drop_backends("");
    this->make_backends();   // the host takes over when they cannot be made (it says why)
    if (!this->dec) return false;
    if (this->df && !this->df_broken) {
        try {
            const std::string xb = utils::path_join(this->config.exec_path, "xclbins", this->config.model_name, "verify.xclbin");
            this->ver = std::make_unique<npu_verify8>(*this->npu, xb, *this->dec, this->model.w());
            this->model.set_verify_backend(this->ver.get());
        } catch (const std::exception& e) {
            header_print_r("WARNING", std::string("qwen4_moe: the verify is not on the NPU (") + e.what() + "): decoding one token at a time");
            this->model.set_verify_backend(nullptr);
            this->ver.reset();
            this->df_broken = true;
        }
    }
    return true;
}

void qwen4_moe_npu::Impl::run(const int* ids, int n, const int* pos, const std::vector<u16>& rows, int next) {
    this->compute.call([this, ids, n, pos, &rows, next] {
        const int P0 = this->model.position();
        const int next0 = this->model.next_position();
        const size_t rows0 = this->seq_rows.size();
        this->seq_rows.insert(this->seq_rows.end(), rows.begin(), rows.end());
        if (rows.empty()) {
            // image ids without images (a text prompt): their rows are embed[IMAGE_ID], so seq_rows keeps one row per
            // image id of the sequence
            const u16* e = this->model.w().embed + (size_t)IMAGE_ID * D;
            for (int t = 0; t < n; t++)
                if (ids[t] == IMAGE_ID) this->seq_rows.insert(this->seq_rows.end(), e, e + D);
        }
        // the run of n tokens at the current position: the taps of its last TAP_WINDOW tokens (the drafter's window) go
        // to `taps`; the head before them leaves none
        static_assert(TAP_WINDOW <= PREFILL_CHUNK, "a tapped run is one pass: the sink is per pass");
        struct sink_off {
            q4m::model& m;
            ~sink_off() { m.set_tap_sink(nullptr); }
        } off{this->model};
        auto pass = [this](const int* ids, int n, const int* pos, const u16* rows, int next) {
            if (this->df && !this->df_broken && n > TAP_WINDOW) {
                const int h = n - TAP_WINDOW;
                this->model.run(ids, h, nullptr, {pos, rows, -1});
                rows += (size_t)std::count(ids, ids + h, IMAGE_ID) * D;
                ids += h;
                n -= h;
                if (pos) pos += (size_t)h * 3;
            }
            float* sink = this->tap_sink_for(n);
            this->model.set_tap_sink(sink);
            this->model.run(ids, n, this->logits_f32.data(), {pos, rows, next});
            if (sink) this->taps_hi += n;
        };
        try {
            pass(ids, n, pos, this->seq_rows.data() + rows0, next);
        } catch (const npu_error& e) {
            // the pass's caches are part-written: the context and these tokens run again, at their positions, on new
            // backends (on the host once no more can be made), the drafter's window tapped as for a new prompt
            std::vector<int> all(this->model.tokens().begin(), this->model.tokens().begin() + P0);
            all.insert(all.end(), ids, ids + n);
            std::vector<int> all_pos(this->model.positions(), this->model.positions() + (size_t)P0 * 3);
            for (int t = 0; t < n; t++)
                for (int k = 0; k < 3; k++) all_pos.push_back(pos ? pos[t * 3 + k] : next0 + t);
            this->rebuild_backends(e.what());
            for (;;) {
                this->model.set_tap_sink(nullptr);
                this->model.reset();
                this->forget_drafter_context(0);
                try {
                    pass(all.data(), (int)all.size(), all_pos.data(), this->seq_rows.data(), next);
                    break;
                } catch (const npu_error& again) {
                    this->rebuild_backends(again.what());   // each call uses up a rebuild: the host ends the loop
                }
            }
        }
        if (this->dec) this->rebuilds_left = -1;   // the pass completed on the NPU: the rebuilds are all back
    });
}

void qwen4_moe_npu::Impl::image_inputs(const std::vector<int>& ids, const qwen4_moe_image_payload_t* payload,
                                       std::vector<int>& pos, std::vector<u16>& rows, int& next) {
    pos.clear();
    rows.clear();
    next = -1;
    const int n_img = (int)std::count(ids.begin(), ids.end(), IMAGE_ID);
    if (!payload || n_img == 0) return;
    if (!this->vision) throw std::runtime_error("qwen4_moe: this model package has no vision tower");
    const int merge = (int)this->parent->QWEN4_MOE_SPATIAL_MERGE_SIZE;
    int expect = 0;
    for (const qwen4_moe_image_t& im : payload->images) expect += im.grid_h * im.grid_w / (merge * merge);
    if (expect != n_img)
        throw std::runtime_error("qwen4_moe: " + std::to_string(n_img) + " image tokens for " + std::to_string(expect) +
                                 " image rows");

    std::vector<std::vector<bf16>> emb = this->vision->encode((void*)payload);
    const size_t stride = this->vision->Padded_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE;
    if (emb.empty() || this->vision->_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE != (unsigned)D || emb[0].size() < (size_t)n_img * stride)
        throw std::runtime_error("qwen4_moe: the vision tower's output does not fit the image tokens");
    rows.resize((size_t)n_img * D);
    for (int r = 0; r < n_img; r++) std::memcpy(rows.data() + (size_t)r * D, emb[0].data() + r * stride, D * sizeof(u16));

    pos.resize(ids.size() * 3);
    int st = this->model.next_position();
    size_t img = 0;
    for (size_t i = 0; i < ids.size();) {
        if (ids[i] != IMAGE_ID) {
            pos[i * 3] = pos[i * 3 + 1] = pos[i * 3 + 2] = st++;
            i++;
            continue;
        }
        const qwen4_moe_image_t& im = payload->images[img++];
        const int gh = im.grid_h / merge, gw = im.grid_w / merge;
        for (int r = 0; r < gh; r++)
            for (int c = 0; c < gw; c++, i++) {
                if (i >= ids.size() || ids[i] != IMAGE_ID) throw std::runtime_error("qwen4_moe: an image's tokens are not contiguous");
                pos[i * 3] = st;
                pos[i * 3 + 1] = st + r;
                pos[i * 3 + 2] = st + c;
            }
        st += std::max(im.grid_h, im.grid_w) / merge;
    }
    next = st;
}

buffer<bf16>& qwen4_moe_npu::Impl::publish_logits() {
    for (int i = 0; i < VOCAB; i++) this->logits[i] = bf16(this->logits_f32[i]);
    return this->logits;
}

// =============================================================================
// qwen4_moe_npu
// =============================================================================
qwen4_moe_npu::qwen4_moe_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L)
    : _impl(nullptr) {
    this->load_vision_preprocess_parameters(config);
    this->_impl = new Impl(config, npu_instance, this, MAX_L);
}

qwen4_moe_npu::~qwen4_moe_npu() { delete this->_impl; }

void qwen4_moe_npu::load_weights(Q4NX& q4nx) {
    (void)q4nx;   // the host model maps model.q4nx itself: nothing is copied
    Impl* d = this->_impl;
    // on a thread of its own (not std::async: MSVC runs it on a pool thread that lives on): the OpenMP pool the
    // load grows ends with it
    std::exception_ptr err;
    std::thread([d, &err] {
        try {
            d->model.load(utils::path_join(d->config.model_path, "model.q4nx"));
            d->model.set_max_length(d->MAX_L);
            d->model.set_chunk(PREFILL_CHUNK);
        } catch (...) {
            err = std::current_exception();
        }
    }).join();
    if (err) std::rethrow_exception(err);
    d->compute.call([d] {
        d->make_backends();
        d->load_drafter();
        if (d->config.get<bool>("is_vlm", false)) {
            d->vision = std::make_unique<Qwen4_MOEVLImageEncoder>(d->config, d->npu, d->parent);
            SafeTensors vision_weights(d->config.get<std::string>("vision_model_weight", ""));
            d->vision->init_weights(vision_weights);
        }
    });
    LOG_VERBOSE(1, "qwen4_moe: " << d->model.tensors_located() << " tensors, n-gram table " << d->model.ple().rows() << " rows");
    this->clear_context();
}

buffer<bf16> qwen4_moe_npu::forward(int ids) {
    Impl* d = this->_impl;
    d->run(&ids, 1);
    d->guard.plain_since++;
    return d->publish_logits();
}

buffer<bf16> qwen4_moe_npu::prefill(std::vector<int>& ids, void* payload) {
    if (ids.empty()) throw std::runtime_error("qwen4_moe: empty prompt");
    Impl* d = this->_impl;
    std::vector<int> pos;
    std::vector<u16> rows;
    int next = -1;
    d->compute.call([&] { d->image_inputs(ids, (const qwen4_moe_image_payload_t*)payload, pos, rows, next); });
    d->run(ids.data(), (int)ids.size(), pos.empty() ? nullptr : pos.data(), rows, next);
    d->spec_prime_pending = true;
    // a new prompt: the guard starts optimistic again (acceptance depends on the prompt far more than on the session)
    d->guard.ema_tokens = Impl::GUARD_START;
    d->guard.plain_since = 0;
    return d->publish_logits();
}

void qwen4_moe_npu::set_context_length(int L) {
    Impl* d = this->_impl;
    if (L == 0) {
        d->model.reset();
        d->seq_rows.clear();
        d->forget_drafter_context(0);
        return;
    }
    if (L != d->model.position()) throw std::runtime_error("qwen4_moe: setting the context length is not supported yet");
}

void qwen4_moe_npu::clear_context() { this->set_context_length(0); }

buffer<bf16> qwen4_moe_npu::get_k_cache(int, int) { throw std::runtime_error("qwen4_moe: get_k_cache is not supported yet"); }

buffer<bf16> qwen4_moe_npu::get_v_cache(int, int) { throw std::runtime_error("qwen4_moe: get_v_cache is not supported yet"); }

void qwen4_moe_npu::update_max_length(uint32_t MAX_L) {
    Impl* d = this->_impl;
    d->MAX_L = std::clamp((int)std::min<uint32_t>(MAX_L, std::numeric_limits<int>::max()), 1, model_max_length(d->config));
    d->model.set_max_length(d->MAX_L);
}

int qwen4_moe_npu::get_current_context_length() { return this->_impl->model.position(); }

// =============================================================================
// speculative decoding with the DFlash2 drafter
// =============================================================================
void qwen4_moe_npu::Impl::load_drafter() {
    const nlohmann::json& cfg = this->config._json_config;
    std::string dir = cfg.value("draft_model_path", std::string());
    if (const char* e = std::getenv("FLM_DFLASH_PATH"); e && e[0]) dir = e;
    if (dir.empty()) return;
    if (const char* off = std::getenv("FLM_DFLASH"); off && std::strcmp(off, "0") == 0) {
        header_print("FLM", "FLM_DFLASH=0 -- not loading the DFlash2 drafter");
        return;
    }
    if (const char* g = std::getenv("FLM_DFLASH_GUARD"); g && std::strcmp(g, "0") == 0) this->guard.off = true;
    auto warn = [](const std::string& why) {
        header_print_r("WARNING", "qwen4_moe: the DFlash2 drafter is not loaded (" + why + "): decoding one token at a time");
    };
    static_assert(q4m_dflash2::D == D && q4m_dflash2::NTAP == q4m::model::N_TAP && q4m_dflash2::VOCAB == VOCAB,
                  "drafter / target shapes");
    const std::string wfile = utils::path_join(dir, "dflash_weight.q4nx");
    const std::string xb = utils::path_join(this->config.exec_path, "xclbins", this->config.model_name, "verify.xclbin");
    if (!this->dec) return warn("the decode is not on the NPU");
    if (!std::filesystem::exists(wfile)) return warn("no " + wfile);
    if (!std::filesystem::exists(xb)) return warn("no " + xb);
    try {
        nlohmann::json dc = cfg.value("draft_config", nlohmann::json::object());
        if (dc.empty())
            if (std::ifstream f(utils::path_join(dir, "config.json")); f) dc = nlohmann::json::parse(f);
        const nlohmann::json fc = dc.value("dflash_config", nlohmann::json::object());
        const int mask_id = fc.value("mask_token_id", 248077);   // <|MASK|>
        if (fc.value("block_size", (int)BLOCK) != BLOCK) throw std::runtime_error("block_size is not 8");
        const std::vector<int> want(q4m::model::TAP_LAYERS, q4m::model::TAP_LAYERS + q4m::model::N_TAP);
        if (fc.contains("target_layer_ids") && fc["target_layer_ids"].get<std::vector<int>>() != want)
            throw std::runtime_error("target_layer_ids are not 19, 23, 27, 31, 35");
        if (mask_id < 0 || mask_id >= VOCAB) throw std::runtime_error("mask_token_id out of range");
        auto dr = std::make_unique<q4m_dflash2::drafter>();
        dr->load(wfile);
        this->ver = std::make_unique<npu_verify8>(*this->npu, xb, *this->dec, this->model.w());
        this->model.set_verify_backend(this->ver.get());
        this->df_mask_emb.resize(D);
        this->df_anchor_emb.resize(D);
        this->model.embed_token(mask_id, this->df_mask_emb.data());
        this->taps.resize((size_t)TAP_WINDOW * TAP_ROW);
        this->spec_head.resize((size_t)BLOCK * D);
        this->spec_logits.resize((size_t)BLOCK * VOCAB);
        this->df = std::move(dr);
    } catch (const std::exception& e) {
        this->model.set_verify_backend(nullptr);
        this->ver.reset();
        this->df.reset();
        return warn(e.what());
    }
    this->forget_drafter_context(this->model.position());
    header_print("FLM", "DFlash2 drafter loaded from " << dir);
}

float* qwen4_moe_npu::Impl::tap_sink_for(int n) {
    if (!this->df || this->df_broken || n > TAP_WINDOW) return nullptr;
    const int P0 = this->model.position();
    // a gap (tokens that left no taps), or more rows than the window holds: the drafter goes on from P0
    if (this->taps_hi != P0 || this->taps_hi - this->taps_lo + n > TAP_WINDOW) this->taps_lo = this->taps_hi = P0;
    return this->taps.data() + (size_t)(this->taps_hi - this->taps_lo) * TAP_ROW;
}

void qwen4_moe_npu::Impl::forget_drafter_context(int L) {
    this->taps_lo = this->taps_hi = std::max(0, L);
    this->df_reset_pending = true;
}

int qwen4_moe_npu::Impl::sync_drafter(int pos) {
    // the drafter's context up to the anchor: the taps of the positions run since its last extend
    if (this->df_reset_pending) {
        this->df->reset();
        this->df_reset_pending = false;
    }
    int ext_rows = 0;
    const int have = std::min(this->df->context_length(), pos);
    if (have < pos) {
        if (this->taps_hi == pos && this->taps_lo < pos) {
            // context older than the kept taps is dropped (the drafter attends to a window of TAP_WINDOW)
            const int from = std::max(have, this->taps_lo);
            if (from > have) this->df->restart(from);
            ext_rows = pos - from;
            this->df->extend(from, ext_rows, this->taps.data() + (size_t)(from - this->taps_lo) * TAP_ROW);
        } else {
            // tokens ran without taps: the drafter starts over at the anchor
            this->df->restart(pos);
            this->sc.restarts++;
        }
    } else if (this->df->context_length() != pos) {
        this->df->extend(pos, 0, nullptr);   // past the sequence (it was cut back): forget the rows beyond it
    }
    this->taps_lo = this->taps_hi = pos;
    return ext_rows;
}

bool qwen4_moe_npu::Impl::guard_allows() const {
    const spec_guard_t& g = this->guard;
    if (g.off) return true;
    // A cycle that commits n tokens pays off when n * t_plain > t_cycle: a plain step is about 68 ms and a cycle about
    // 127 ms, so the break-even is GUARD_BREAK_EVEN tokens per cycle. The costs are fixed,
    // not measured, so the guard's choices (and with them greedy text: the verify rows round differently from a plain
    // step) depend on the tokens alone, never on timing. The running mean of the tokens per cycle (reset per prompt,
    // optimistic start) decides, 5% below break-even tolerated since a cycle's count is very noisy (1..8). Every 48
    // plain steps one cycle is let through to measure again.
    return g.ema_tokens >= 0.95 * GUARD_BREAK_EVEN || g.plain_since >= 48;
}

void qwen4_moe_npu::Impl::speculate_cycle(int last_token, int max_draft, std::vector<int>& out) {
    using clk = std::chrono::steady_clock;
    auto us = [](clk::time_point a, clk::time_point b) {
        return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
    };
    const int k = std::min(max_draft, BLOCK - 1);
    const int pos = this->model.position();
    // a verify writes BLOCK rows: the block must fit below MAX_L
    if (!this->df || this->df_broken || !this->ver || !this->dec || k <= 0 || pos <= 0 || pos + BLOCK > this->MAX_L ||
        last_token < 0 || last_token >= VOCAB) {
        this->sc.declines++;
        return;
    }
    if (!this->guard_allows()) {
        this->sc.guarded++;
        return;
    }
    const auto t0 = clk::now();
    int blk[BLOCK];
    int ext_rows = 0;
    clk::time_point t1, t2;
    try {
        ext_rows = this->sync_drafter(pos);
        t1 = clk::now();
        this->model.embed_token(last_token, this->df_anchor_emb.data());
        blk[0] = last_token;
        const q4m::model& m = this->model;
        this->df->draft(pos, last_token, this->df_anchor_emb.data(), this->df_mask_emb.data(),
                        [&m](const float* hn, int T, float* lg) { m.lm_head(hn, T, lg); }, blk + 1);
        t2 = clk::now();
    } catch (const npu_error& e) {
        // the draft's lm_head shares the verify's device run: as a verify that failed
        if (!this->rebuild_backends(e.what())) this->df_broken = true;
        this->sc.declines++;
        return;
    } catch (const std::exception& e) {
        // the target is untouched; a drafter that failed is not used again
        header_print_r("WARNING", std::string("qwen4_moe: the DFlash2 drafter failed (") + e.what() + "): decoding one token at a time");
        this->df_broken = true;
        this->sc.declines++;
        return;
    }
    // the block as one speculative pass: its taps are the drafter's next context rows
    try {
        this->model.spec_begin();
        this->model.set_tap_sink(this->taps.data());
        this->model.forward(blk, BLOCK, this->spec_head.data());
        this->model.set_tap_sink(nullptr);
        this->model.lm_head(this->spec_head.data(), BLOCK, this->spec_logits.data());
    } catch (const npu_error& e) {
        // nothing of the block is kept; the decode goes on on new backends (on the host without speculation once no
        // more can be made)
        this->model.set_tap_sink(nullptr);
        this->model.spec_cancel();
        if (!this->rebuild_backends(e.what())) this->df_broken = true;
        this->sc.declines++;
        return;
    } catch (...) {
        this->model.set_tap_sink(nullptr);
        this->model.spec_cancel();
        throw;
    }
    const auto t3 = clk::now();
    this->rebuilds_left = -1;   // the block completed on the NPU: the rebuilds are all back
    // row j's token (argmax, or the chooser's) against draft j + 1: the agreeing prefix plus the first differing token
    // Q4M_ARGMAX_PAR=0: each row's argmax on this thread, when its turn comes
    static const bool am_par = !std::getenv("Q4M_ARGMAX_PAR") || std::atoi(std::getenv("Q4M_ARGMAX_PAR")) != 0;
    int am[BLOCK];
    std::fill_n(am, BLOCK, -1);
    if (am_par && !this->spec_chooser) q4m::argmax_rows(this->spec_logits.data(), k + 1, VOCAB, am);
    auto argmax = [&am, this](const float* l) {
        const int j = (int)((l - this->spec_logits.data()) / VOCAB);
        return am[j] >= 0 ? am[j] : (int)(std::max_element(l, l + VOCAB) - l);
    };
    auto is_stop = [this](int t) {
        return std::find(this->stop_tokens.begin(), this->stop_tokens.end(), t) != this->stop_tokens.end();
    };
    int accepted = 0;
    bool stopped = false;
    try {
        for (int j = 0; j <= k; j++) {
            const float* row = this->spec_logits.data() + (size_t)j * VOCAB;
            const int c = this->spec_chooser ? this->spec_chooser(j, row, VOCAB) : argmax(row);
            out.push_back(c);
            if (is_stop(c)) {
                stopped = j < k && c == blk[j + 1];
                break;
            }
            if (j == k || c != blk[j + 1]) break;
            accepted++;
        }
    } catch (...) {
        out.clear();
        this->model.spec_cancel();
        throw;
    }
    const int commit = (int)out.size();
    // the statistics measure the drafter against the target, blind to where a stop token cut the commit
    int acc_stat = accepted;
    if (stopped && !this->spec_chooser) {
        acc_stat++;
        while (acc_stat < k && argmax(this->spec_logits.data() + (size_t)acc_stat * VOCAB) == blk[acc_stat + 1]) acc_stat++;
    }
    // the anchor and the accepted drafts stay (the last token out has no row yet); their taps go to the drafter
    this->model.spec_commit(commit);
    try {
        this->df->extend(pos, commit, this->taps.data());
        this->taps_lo = this->taps_hi = pos + commit;
    } catch (const std::exception& e) {
        header_print_r("WARNING", std::string("qwen4_moe: the DFlash2 drafter failed (") + e.what() + "): decoding one token at a time");
        this->df_broken = true;
    }
    const auto t4 = clk::now();
    this->spec_logit_rows = commit;
    this->sc.cycles++;
    this->sc.drafted += k;
    this->sc.accepted += acc_stat;
    this->sc.tokens += commit;
    this->sc.hist[std::min(acc_stat, BLOCK - 1)]++;
    this->sc.draft_us += us(t1, t2);
    this->sc.verify_us += us(t2, t3);
    this->sc.commit_us += us(t3, t4);
    if (this->spec_prime_pending && ext_rows > 0) {
        // the prompt's taps into the drafter: prompt work, outside the cycle
        this->spec_last_prime_us = us(t0, t1);
        this->sc.prime_us += this->spec_last_prime_us;
        this->sc.prime_cycles++;
        this->sc.prime_rows += ext_rows;
        this->sc.cycle_us += us(t1, t4);
    } else {
        this->sc.extend_us += us(t0, t1);
        this->sc.extend_rows += ext_rows;
        this->sc.cycle_us += us(t0, t4);
    }
    // the guard: how the drafter does (stop tokens and the short blocks near the length limit aside)
    spec_guard_t& g = this->guard;
    if (k == BLOCK - 1) {
        const double alpha = g.plain_since >= 48 ? 0.3 : 0.1;   // a probe after a plain stretch counts more
        g.ema_tokens = (1.0 - alpha) * g.ema_tokens + alpha * (acc_stat + 1);
    }
    g.plain_since = 0;
    this->spec_prime_pending = false;
}

std::string qwen4_moe_npu::Impl::spec_stats_line() const {
    if (this->sc.cycles == 0) return std::string();
    char buf[256];
    std::snprintf(buf, sizeof buf, "DFlash acceptance length: %.2f, hit rate: %.1f%%", (double)this->sc.accepted / this->sc.cycles,
                  100.0 * this->sc.accepted / std::max<uint64_t>(1, this->sc.drafted));
    std::string s(buf);
    if (this->sc.declines) s += ", " + std::to_string((unsigned long long)this->sc.declines) + " declined";
    if (this->sc.guarded)
        s += ", " + std::to_string((unsigned long long)this->sc.guarded) + " tokens decoded plainly (acceptance too low to pay off)";
    return s;
}

std::string qwen4_moe_npu::Impl::spec_timing_block() const {
    const spec_counters& c = this->sc;
    if (c.cycles == 0) return std::string();
    const double cyc = (double)c.cycle_us;
    auto pct = [cyc](uint64_t v) { return cyc > 0 ? 100.0 * v / cyc : 0.0; };
    char buf[2048];
    int n = 0;
    auto put = [&](const char* fmt, auto... a) {
        if (n < (int)sizeof buf) n += std::snprintf(buf + n, sizeof buf - n, fmt, a...);
    };
    put("    DFlash phase breakdown (%llu cycles, %llu tokens):\n", (unsigned long long)c.cycles, (unsigned long long)c.tokens);
    if (c.prime_cycles)
        put("      Prime   (%llu prompts, %llu rows):  %9.1f ms  %8.3f ms/row   [prompt work]\n", (unsigned long long)c.prime_cycles,
            (unsigned long long)c.prime_rows, c.prime_us / 1e3, c.prime_rows ? c.prime_us / 1e3 / c.prime_rows : 0.0);
    put("      Extend  (%llu rows):              %9.1f ms  %5.1f%%  %8.2f ms/cycle\n", (unsigned long long)c.extend_rows,
        c.extend_us / 1e3, pct(c.extend_us), c.extend_us / 1e3 / c.cycles);
    put("      Draft   (1 block pass/cycle):     %9.1f ms  %5.1f%%  %8.2f ms/cycle\n", c.draft_us / 1e3, pct(c.draft_us),
        c.draft_us / 1e3 / c.cycles);
    put("      Verify  (%d rows on the NPU):      %9.1f ms  %5.1f%%  %8.2f ms/cycle\n", (int)BLOCK, c.verify_us / 1e3,
        pct(c.verify_us), c.verify_us / 1e3 / c.cycles);
    put("      Commit  (accept + drafter extend): %9.1f ms  %5.1f%%  %8.2f ms/cycle\n", c.commit_us / 1e3, pct(c.commit_us),
        c.commit_us / 1e3 / c.cycles);
    put("      Cycle total:                      %9.1f ms  %8.1f ms/cycle  %.1f ms/token\n", cyc / 1e3, cyc / 1e3 / c.cycles,
        c.tokens ? cyc / 1e3 / c.tokens : 0.0);
    put("      Drafts accepted per cycle (0..7):");
    for (int i = 0; i < BLOCK; i++) put(" %llu", (unsigned long long)c.hist[i]);
    if (c.restarts) put("; %llu cold restarts", (unsigned long long)c.restarts);
    put("\n");
    return std::string(buf);
}

bool qwen4_moe_npu::supports_speculation() const {
    const Impl* d = this->_impl;
    return d->df != nullptr && !d->df_broken && d->dec != nullptr && d->ver != nullptr;
}

std::vector<int> qwen4_moe_npu::speculate(int last_token, int max_draft) {
    Impl* d = this->_impl;
    std::vector<int> out;
    d->spec_logit_rows = 0;
    d->spec_last_prime_us = 0;
    d->compute.call([d, last_token, max_draft, &out] { d->speculate_cycle(last_token, max_draft, out); });
    return out;
}

uint64_t qwen4_moe_npu::last_speculation_prime_us() const { return this->_impl->spec_last_prime_us; }

void qwen4_moe_npu::set_stop_tokens(const std::vector<int>& ids) { this->_impl->stop_tokens = ids; }

void qwen4_moe_npu::set_speculation_chooser(std::function<int(int, const float*, int)> chooser) {
    this->_impl->spec_chooser = std::move(chooser);
}

double qwen4_moe_npu::mean_accepted_length() const {
    const Impl* d = this->_impl;
    return d->sc.cycles ? (double)d->sc.accepted / d->sc.cycles : 0.0;
}

double qwen4_moe_npu::draft_hit_rate() const {
    const Impl* d = this->_impl;
    return d->sc.drafted ? (double)d->sc.accepted / d->sc.drafted : 0.0;
}

uint64_t qwen4_moe_npu::speculation_cycles() const { return this->_impl->sc.cycles; }

std::string qwen4_moe_npu::speculation_stats() const { return this->_impl->spec_stats_line(); }

std::string qwen4_moe_npu::speculation_timing() const { return this->_impl->spec_timing_block(); }

const float* qwen4_moe_npu::last_speculation_logits(int& rows, int& vocab) const {
    const Impl* d = this->_impl;
    rows = d->spec_logit_rows;
    vocab = VOCAB;
    return rows > 0 ? d->spec_logits.data() : nullptr;
}

void qwen4_moe_npu::reset_speculation_stats() { this->_impl->sc = Impl::spec_counters(); }

// =============================================================================
// saved contexts
// =============================================================================
namespace {

/// \brief image tokens among the first n of tokens: each has one row in seq_rows
size_t image_tokens(const std::vector<int>& tokens, int n) {
    return (size_t)std::count(tokens.begin(), tokens.begin() + n, IMAGE_ID);
}

saved_context* as_context(flm_state* s) {
    auto* c = reinterpret_cast<saved_context*>(s);
    return c && c->magic == saved_context::MAGIC ? c : nullptr;
}

const saved_context* as_context(const flm_state* s) {
    const auto* c = reinterpret_cast<const saved_context*>(s);
    return c && c->magic == saved_context::MAGIC ? c : nullptr;
}

/// \brief first bytes of a saved_context stream ("Q4M" and the stream format)
constexpr uint32_t kStreamTag = 0x014d3451u;
/// \brief the stream format for snapshots whose K/V is held as native packed plane4 groups
constexpr uint32_t kStreamTagPacked = 0x024d3451u;

/// \brief write a filled context as bytes (state_save)
bool save_context(const saved_context& c, state_out& out) {
    const snapshot& n = c.snap;
    if (!n.filled) return false;
    out.pod(n.packed ? kStreamTagPacked : kStreamTag).pod(NL).pod(N_ATTN).pod(n.length).pod(n.kv_from).pod(n.next_pos).vec(n.tokens).vec(n.pos);
    for (int a = 0; a < N_ATTN; a++) {
        if (n.packed) out.vec(n.p4_k[a]).vec(n.p4_v[a]);
        else out.vec(n.kc[a]).vec(n.vc[a]);
        out.vec(n.idx_raw[a]).vec(n.idx_pool[a]);
    }
    for (int il = 0; il < NL; il++) out.vec(n.conv[il]).vec(n.ssm[il]);
    out.vec(n.ple_hist).vec(c.rows).pod(c.df.base).pod(c.df.filled).vec(c.df.kv);
    return out.ok();
}

/// \brief fill an empty context from what save_context() wrote (state_load); false unless every array has the size
///        model::save() gives one of that length (model::load copies the rows without checking them)
bool load_context(saved_context& c, state_in& in) {
    snapshot& n = c.snap;
    uint32_t tag = 0;
    in.pod(tag);
    if (!in.ok() || (tag != kStreamTag && tag != kStreamTagPacked)) {
        in.fail();
        return false;
    }
    n.packed = tag == kStreamTagPacked;
    in.expect(NL).expect(N_ATTN).pod(n.length).pod(n.kv_from).pod(n.next_pos).vec(n.tokens).vec(n.pos);
    for (int a = 0; a < N_ATTN; a++) {
        if (n.packed) in.vec(n.p4_k[a]).vec(n.p4_v[a]);
        else in.vec(n.kc[a]).vec(n.vc[a]);
        in.vec(n.idx_raw[a]).vec(n.idx_pool[a]);
    }
    for (int il = 0; il < NL; il++) in.vec(n.conv[il]).vec(n.ssm[il]);
    in.vec(n.ple_hist).vec(c.rows).pod(c.df.base).pod(c.df.filled).vec(c.df.kv);
    if (!in.ok() || n.kv_from < 0 || n.length < n.kv_from || (int)n.tokens.size() != n.length || c.rows.size() % D != 0) return false;
    const size_t rows = (size_t)(n.length - n.kv_from);
    const size_t pools = (size_t)(std::max(n.kv_from / IDX_POOL, n.length / IDX_POOL) - n.kv_from / IDX_POOL);
    const size_t p4_bytes = q4m::tq4::plane4_chunk_count(n.length, n.kv_from) * q4m::tq4::plane4_layout::GROUP_BYTES;
    bool fits = n.pos.size() == rows * 3;
    for (int a = 0; a < N_ATTN && fits; a++) {
        if (n.packed) {
            fits = n.p4_k[a].size() == p4_bytes && n.p4_v[a].size() == p4_bytes &&
                   n.idx_raw[a].size() == rows * IDX_DH && n.idx_pool[a].size() == pools * IDX_DH;
        } else {
            fits = n.kc[a].size() == rows * KVD && n.vc[a].size() == rows * KVD &&
                   n.idx_raw[a].size() == rows * IDX_DH && n.idx_pool[a].size() == pools * IDX_DH;
        }
    }
    if (fits) {
        c.kv_format = n.packed ? saved_context::kKvPackedPlane4 : q4m::tq4::kKvRowsBf16;
        c.kv_source = n.packed ? q4m::tq4::kKvSourcePlane4 : q4m::tq4::kKvSourceSlot;
    }
    n.filled = fits;
    return fits;
}

}  // namespace

int qwen4_moe_npu::Impl::read_context(saved_context& c, int kv_from) {
    const int L = this->model.save(c.snap, kv_from);
    const bool p4 = q4m::tq4::plane4();
    c.kv_format = p4 ? saved_context::kKvPackedPlane4 : q4m::tq4::kKvRowsBf16;
    c.kv_source = p4 ? q4m::tq4::kKvSourcePlane4 : q4m::tq4::kKvSourceSlot;
    const size_t head = image_tokens(c.snap.tokens, c.snap.kv_from) * D;
    c.rows.assign(this->seq_rows.begin() + std::min(head, this->seq_rows.size()), this->seq_rows.end());
    // the drafter's context goes with it, so a restore drafts what this sequence would (its taps go in now, as the
    // next cycle would put them)
    c.df = {};
    if (this->df && !this->df_broken && L == this->model.position()) {
        try {
            this->compute.call([this, L, &c] {
                this->sync_drafter(L);
                this->df->save_context(c.df);
            });
        } catch (const std::exception& e) {
            header_print_r("WARNING", std::string("qwen4_moe: the DFlash2 drafter failed (") + e.what() + "): decoding one token at a time");
            this->df_broken = true;
            c.df = {};
        }
    }
    return L;
}

int qwen4_moe_npu::Impl::write_context(const saved_context& c, bool rows_only) {
    if (!c.snap.filled) return -1;
    const bool p4 = q4m::tq4::plane4();
    if (c.kv_format != (p4 ? saved_context::kKvPackedPlane4 : q4m::tq4::kKvRowsBf16)) return -1;
    if (c.kv_source != (p4 ? q4m::tq4::kKvSourcePlane4 : q4m::tq4::kKvSourceSlot)) return -1;
    const size_t head = image_tokens(c.snap.tokens, c.snap.kv_from) * D;
    if (this->seq_rows.size() < head) return -1;   // the rows before kv_from are not live
    const int L = rows_only ? this->model.load_rows(c.snap) : this->model.load(c.snap);
    if (L < 0) return -1;
    if (this->df && !this->df_broken && c.df.filled == this->model.position()) {
        // the drafter's context of the saved sequence: it drafts what that sequence would
        try {
            this->df->load_context(c.df);
            this->taps_lo = this->taps_hi = c.df.filled;
            this->df_reset_pending = false;
        } catch (const std::exception&) {
            this->forget_drafter_context(this->model.position());
        }
    } else {
        this->forget_drafter_context(this->model.position());
    }
    this->seq_rows.resize(head);
    this->seq_rows.insert(this->seq_rows.end(), c.rows.begin(), c.rows.end());
    // another sequence: the guard starts optimistic again, as after a prefill
    this->guard.ema_tokens = GUARD_START;
    this->guard.plain_since = 0;
    return L;
}

int qwen4_moe_npu::checkpoint() {
    // the single legacy copy keeps no rows: its caller continues from the same caches
    Impl* d = this->_impl;
    if (!d->legacy) d->legacy = std::make_unique<saved_context>();
    return d->read_context(*d->legacy, std::numeric_limits<int>::max());
}

int qwen4_moe_npu::restore() {
    Impl* d = this->_impl;
    return d->legacy ? d->write_context(*d->legacy, false) : -1;
}

flm_state* qwen4_moe_npu::new_state() { return reinterpret_cast<flm_state*>(new saved_context()); }

int qwen4_moe_npu::read_state(flm_state* state, int kv_from) {
    saved_context* c = as_context(state);
    return c ? this->_impl->read_context(*c, kv_from) : -1;
}

int qwen4_moe_npu::write_state(const flm_state* state) {
    const saved_context* c = as_context(state);
    return c ? this->_impl->write_context(*c, false) : -1;
}

int qwen4_moe_npu::write_state_kv(const flm_state* state) {
    const saved_context* c = as_context(state);
    return c ? this->_impl->write_context(*c, true) : -1;
}

extern "C" const flm_state_api* qwen4_moe_state_api(void* engine) {
    using E = qwen4_moe_npu;
    auto eng = [](void* e) { return dynamic_cast<E*>(static_cast<causal_lm*>(e)); };
    static const flm_state_api api = {
        FLM_STATE_API_VERSION, sizeof(flm_state_api),
        [](void* e) -> flm_state* {
            E* m = dynamic_cast<E*>(static_cast<causal_lm*>(e));
            return m ? m->new_state() : nullptr;
        },
        [](flm_state* s) { delete as_context(s); },
        [](void* e, flm_state* s, int kv_from) -> int {
            E* m = dynamic_cast<E*>(static_cast<causal_lm*>(e));
            return m ? m->read_state(s, kv_from) : -1;
        },
        [](void* e, const flm_state* s) -> int {
            E* m = dynamic_cast<E*>(static_cast<causal_lm*>(e));
            return m ? m->write_state(s) : -1;
        },
        [](void* e, const flm_state* s) -> int {
            E* m = dynamic_cast<E*>(static_cast<causal_lm*>(e));
            return m ? m->write_state_kv(s) : -1;
        },
        [](const flm_state* s) -> int {
            const saved_context* c = as_context(s);
            return c && c->snap.filled ? c->snap.length : 0;
        },
        [](const flm_state* s) -> int {
            const saved_context* c = as_context(s);
            return c ? c->snap.kv_from : 0;
        },
        // the image rows (4 KiB per image token from `from` on) are not counted: the estimate knows no tokens
        [](const flm_state*, int length, int from) -> size_t {
            return snapshot::bytes(length, from) + q4m_dflash2::drafter::context_bytes(length);
        },
        [](const flm_state* s, flm_state_write_fn write, void* ctx) -> int {
            const saved_context* c = as_context(s);
            try {
                state_out out(write, ctx);
                return c && save_context(*c, out) ? 0 : -1;
            } catch (...) {
                return -1;
            }
        },
        [](flm_state* s, flm_state_read_fn read, void* ctx) -> int {
            saved_context* c = as_context(s);
            try {
                state_in in(read, ctx);
                return c && load_context(*c, in) ? c->snap.length : -1;
            } catch (...) {  // out of memory: the state stays empty
                if (c) c->snap.filled = false;
                return -1;
            }
        },
    };
    return engine && eng(engine) ? &api : nullptr;
}
