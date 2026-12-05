// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_npu.cpp
/// \brief qwen4_moe_npu: the causal_lm interface over q4m::model
#include "qwen4_moe_npu_detail.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <thread>

#include "utils/debug_utils.hpp"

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
    std::string dir = utils::path_join(this->config.exec_path, "xclbins", this->config.model_name);
    if (!std::filesystem::exists(utils::path_join(dir, "decode.xclbin")) &&
        this->config.model_name.rfind("Qwen4-35B-A3B-NPU2", 0) == 0) {
        dir = utils::path_join(this->config.exec_path, "xclbins", "Qwen4-35B-A3B-NPU2");
    }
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
    this->model.set_prefill_backend(nullptr);
    this->model.set_backend(nullptr);
    this->pre.reset();
    this->dec.reset();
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
        auto on_res = this->mtp.is_loaded()
            ? std::function<void(const int*, const float*, int)>(
                  [this](const int* c_ids, const float* c_res, int c_T) { this->mtp.record_trunk(c_ids, c_res, c_T); })
            : std::function<void(const int*, const float*, int)>{};
        try {
            this->model.run(ids, n, this->logits_f32.data(), {pos, this->seq_rows.data() + rows0, next}, on_res);
        } catch (const npu_error& e) {
            // the pass's caches are part-written: the host runs the context and these tokens again, at their positions
            std::vector<int> all(this->model.tokens().begin(), this->model.tokens().begin() + P0);
            all.insert(all.end(), ids, ids + n);
            std::vector<int> all_pos(this->model.positions(), this->model.positions() + (size_t)P0 * 3);
            for (int t = 0; t < n; t++)
                for (int k = 0; k < 3; k++) all_pos.push_back(pos ? pos[t * 3 + k] : next0 + t);
            this->drop_backends(e.what());
            this->model.reset();
            this->mtp.reset();
            this->model.run(all.data(), (int)all.size(), this->logits_f32.data(), {all_pos.data(), this->seq_rows.data(), next}, on_res);
        }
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
            d->mtp.load(d->config.model_path, d->MAX_L);
        } catch (...) {
            err = std::current_exception();
        }
    }).join();
    if (err) std::rethrow_exception(err);
    d->compute.call([d] {
        d->make_backends();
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
    return d->publish_logits();
}

void qwen4_moe_npu::set_context_length(int L) {
    Impl* d = this->_impl;
    if (L == 0) {
        d->model.reset();
        d->mtp.reset();
        d->seq_rows.clear();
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

}  // namespace

int qwen4_moe_npu::Impl::read_context(saved_context& c, int kv_from) {
    const int L = this->model.save(c.snap, kv_from);
    const size_t head = image_tokens(c.snap.tokens, c.snap.kv_from) * D;
    c.rows.assign(this->seq_rows.begin() + std::min(head, this->seq_rows.size()), this->seq_rows.end());
    return L;
}

int qwen4_moe_npu::Impl::write_context(const saved_context& c, bool rows_only) {
    if (!c.snap.filled) return -1;
    const size_t head = image_tokens(c.snap.tokens, c.snap.kv_from) * D;
    if (this->seq_rows.size() < head) return -1;   // the rows before kv_from are not live
    const int L = rows_only ? this->model.load_rows(c.snap) : this->model.load(c.snap);
    if (L < 0) return -1;
    this->seq_rows.resize(head);
    this->seq_rows.insert(this->seq_rows.end(), c.rows.begin(), c.rows.end());
    if (!rows_only) this->mtp.reset();
    return L;
}

bool qwen4_moe_npu::supports_speculation() const {
    return this->_impl && this->_impl->mtp.is_loaded();
}

std::vector<int> qwen4_moe_npu::speculate(int last_token, int max_draft) {
    Impl* d = this->_impl;
    if (!d || !d->mtp.is_loaded()) return {};
    std::vector<int> out;
    d->compute.call([d, last_token, max_draft, &out] {
        const int P0 = d->model.position();
        const size_t rows0 = d->seq_rows.size();
        try {
            const int n_out = d->mtp.speculate(d->model, last_token, max_draft, out, d->logits_f32.data());
            if (n_out > 0) {
                const u16* e = d->model.w().embed + (size_t)IMAGE_ID * D;
                if (last_token == IMAGE_ID) d->seq_rows.insert(d->seq_rows.end(), e, e + D);
                for (int i = 0; i + 1 < n_out; ++i) {
                    if (out[i] == IMAGE_ID) d->seq_rows.insert(d->seq_rows.end(), e, e + D);
                }
            }
        } catch (const npu_error& e) {
            std::vector<int> all(d->model.tokens().begin(), d->model.tokens().begin() + P0);
            std::vector<int> all_pos(d->model.positions(), d->model.positions() + (size_t)P0 * 3);
            const int next0 = d->model.next_position();
            d->seq_rows.resize(rows0);
            d->drop_backends(e.what());
            d->model.reset();
            d->mtp.reset();
            if (!all.empty()) {
                auto on_res = [d](const int* c_ids, const float* c_res, int c_T) { d->mtp.record_trunk(c_ids, c_res, c_T); };
                d->model.run(all.data(), (int)all.size(), nullptr, {all_pos.data(), d->seq_rows.data(), next0}, on_res);
            }
            out.clear();
        }
    });
    return out;
}

uint64_t qwen4_moe_npu::last_speculation_prime_us() const {
    return this->_impl ? this->_impl->mtp.last_prime_us() : 0;
}

void qwen4_moe_npu::set_speculation_stop_tokens(const std::vector<int>& stops) {
    if (this->_impl) this->_impl->mtp.set_stop_tokens(stops);
}

void qwen4_moe_npu::set_speculation_chooser(std::function<int(int, const float*, int)> fn) {
    if (this->_impl) this->_impl->mtp.set_chooser(std::move(fn));
}

void qwen4_moe_npu::set_speculation_sampling(float temperature, int top_k, float top_p, float min_p, uint64_t seed) {
    if (!this->_impl) return;
    mtp_sampling_params sp;
    sp.temperature = temperature;
    sp.top_k = top_k;
    sp.top_p = top_p;
    sp.min_p = min_p;
    sp.seed = seed;
    this->_impl->mtp.set_sampling(sp);
}

void qwen4_moe_npu::reset_speculation_stats() {
    if (this->_impl) this->_impl->mtp.reset_stats();
}

uint64_t qwen4_moe_npu::speculation_cycles() const {
    return this->_impl ? this->_impl->mtp.cycles() : 0;
}

std::string qwen4_moe_npu::speculation_stats() const {
    return this->_impl ? this->_impl->mtp.stats() : std::string();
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
        [](const flm_state*, int length, int from) -> size_t { return snapshot::bytes(length, from); },
    };
    return engine && eng(engine) ? &api : nullptr;
}
