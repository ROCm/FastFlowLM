// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_npu.cpp
/// \brief qwen4_moe_npu: the causal_lm interface over q4m::model
#include "qwen4_moe_npu_detail.hpp"

#include <algorithm>
#include <exception>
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

int model_max_length(const LM_Config& config) {
    return cfg_get<int>(text_config(config), "max_position_embeddings", 1 << 20);
}

}  // namespace

// =============================================================================
// Impl
// =============================================================================
qwen4_moe_npu::Impl::Impl(LM_Config config, npu_xclbin_manager* npu, int MAX_L)
    : config(config), npu(npu), MAX_L(MAX_L), logits_f32(VOCAB), logits(VOCAB) {
    const nlohmann::json& t = text_config(this->config);
    check_config(t);
    this->MAX_L = std::clamp(MAX_L, 1, model_max_length(this->config));
    LOG_VERBOSE(1, "qwen4_moe: D " << D << ", " << NL << " layers (attention every 4th), " << HC << " streams x rank " << HC_RANK
                                   << ", attention " << NH << "q/" << NKV << "kv x " << DH << ", GDN " << GK_H << "/" << GV_H
                                   << " x " << GDH << ", " << NE << " experts top-" << TOPK << " x " << FF << ", vocab " << VOCAB
                                   << ", n-gram layer " << PLE_LAYER << ", MAX_L " << this->MAX_L);
}

buffer<bf16>& qwen4_moe_npu::Impl::publish_logits() {
    for (int i = 0; i < VOCAB; i++) this->logits[i] = bf16(this->logits_f32[i]);
    return this->logits;
}

// =============================================================================
// qwen4_moe_npu
// =============================================================================
qwen4_moe_npu::qwen4_moe_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L)
    : _impl(new Impl(config, npu_instance, MAX_L)) {}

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
        } catch (...) {
            err = std::current_exception();
        }
    }).join();
    if (err) std::rethrow_exception(err);
    LOG_VERBOSE(1, "qwen4_moe: " << d->model.tensors_located() << " tensors, n-gram table " << d->model.ple().rows() << " rows");
    this->clear_context();
}

buffer<bf16> qwen4_moe_npu::forward(int ids) {
    Impl* d = this->_impl;
    d->compute.call([d, ids] { d->model.run(&ids, 1, d->logits_f32.data()); });
    return d->publish_logits();
}

buffer<bf16> qwen4_moe_npu::prefill(std::vector<int>& ids, void* payload) {
    (void)payload;   // images: E4
    if (ids.empty()) throw std::runtime_error("qwen4_moe: empty prompt");
    Impl* d = this->_impl;
    d->compute.call([d, &ids] { d->model.run(ids.data(), (int)ids.size(), d->logits_f32.data()); });
    return d->publish_logits();
}

void qwen4_moe_npu::set_context_length(int L) {
    Impl* d = this->_impl;
    if (L == 0) {
        d->model.reset();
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

int qwen4_moe_npu::checkpoint() { return -1; }

int qwen4_moe_npu::restore() { return -1; }
