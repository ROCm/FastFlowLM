// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_npu.cpp
/// \brief inkling2_npu: the causal_lm interface over inkling2_host::model
#include "inkling2_npu_detail.hpp"
#include "inkling2_vision_npu.hpp"
#include "inkling2_caps.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <thread>
#include <limits>
#include <stdexcept>

using namespace inkling2_host;

namespace {

std::string log_timestamp() {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &now);
#else
    localtime_r(&now, &tm);
#endif
    char buf[32];
    if (std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm) == 0) return std::string();
    return std::string(buf);
}

/// \brief throw if config.json does not describe the model this engine was written for
void check_config(const LM_Config& config) {
    const nlohmann::json& t = config.sub("text_config");
    const nlohmann::json& c = t.empty() ? config._json_config : t;
    auto expect = [&](const char* key, long long want) {
        const long long got = cfg_get<long long>(c, key, want);
        if (got != want)
            throw std::runtime_error(std::string("inkling2: config.json ") + key + " = " + std::to_string(got) +
                                     ", this engine supports " + std::to_string(want));
    };
    expect("hidden_size", D);
    expect("num_hidden_layers", NL);
    expect("num_attention_heads", NH);
    expect("num_key_value_heads", NKV);
    expect("head_dim", DH);
    expect("d_rel", NREL);
    expect("rel_extent", REL_EXT);
    expect("sliding_window_size", SWA);
    expect("n_layers_per_attn_res_block", BLOCK);
    expect("n_routed_experts", NE);
    expect("num_experts_per_tok", TOPK);
    expect("intermediate_size", FF);
    expect("sconv_kernel_size", NCONV);
    expect("vocab_size", VOCAB_PAD);
    expect("unpadded_vocab_size", VOCAB);
}

int plane4_context_limit(int requested, bool warn) {
    constexpr int p4_cap = PLANE4_MAX_CONTEXT;   // 393216 (3072 prefill blocks via the 2-BD reshape)
    if (requested > p4_cap && warn)
        header_print_r("FLM", "inkling2: FLM_TQ4_PLANE4=1 context clamped to " + std::to_string(p4_cap) +
                                 " tokens (plane4 maximum context)");
    return std::clamp(requested, 1, p4_cap);
}

int bf16_context_limit(int requested, int model_max, bool warn) {
    int cap = std::min(model_max, BF16_PREFILL_MAX_CONTEXT);
#if !defined(FLM_USE_HRX)
    cap = std::min(cap, BF16_XRT_MAX_CONTEXT);
#endif
    if (requested > cap && warn)
        header_print_r("FLM", "inkling2: bf16 context clamped to " + std::to_string(cap) +
                                 " tokens (upstream bf16 limits: prefill 10-bit descriptor = " +
                                 std::to_string(BF16_PREFILL_MAX_CONTEXT) + ", XRT gl BO_MAX = " +
                                 std::to_string(BF16_XRT_MAX_CONTEXT) + ")");
    return std::clamp(requested, 1, cap);
}

}  // namespace

// =============================================================================
// Impl
// =============================================================================
inkling2_npu::Impl::Impl(LM_Config config, npu_xclbin_manager* npu, int MAX_L)
    : config(config), npu(npu), MAX_L(MAX_L), logits_f32(VOCAB), logits(VOCAB_PAD) {
    check_config(this->config);
    const nlohmann::json& t = this->config.sub("text_config");
    const int model_max = cfg_get<int>(t, "model_max_length", 1 << 20);
    if (inkling2_tq4::plane4()) {
        if (inkling2_tq4::plane4_requested() && !inkling2_tq4::enabled())
            header_print_r("WARNING", "inkling2: FLM_TQ4_PLANE4=1 needs FLM_TQ4=1; using the bf16 KV cache");
        // The plane4 decode/verify state and the 2-BD KV prefill descriptors both support 393216 tokens
        // (gl BO ~1.86 GiB <= BO_MAX 2040 MiB; 3072 prefill blocks at 128 keys each).
        this->MAX_L = plane4_context_limit(MAX_L, true);
    } else {
        if (inkling2_tq4::plane4_requested() && !inkling2_tq4::enabled())
            header_print_r("WARNING", "inkling2: FLM_TQ4_PLANE4=1 needs FLM_TQ4=1; using the bf16 KV cache");
        this->MAX_L = bf16_context_limit(MAX_L, model_max, true);
    }
}

int inkling2_npu::Impl::probe_tokens_base() {
    static const int base = [] {
        if (const char* e = std::getenv("FLM_DFLASH_PROBE_TOKENS")) {
            if (e[0]) {
                char* end = nullptr;
                const long v = std::strtol(e, &end, 10);
                if (end != e && v > 0) return (int)std::min<long>(v, 1 << 20);
            }
        }
        return (int)PROBE_TOKENS;
    }();
    return base;
}

void inkling2_npu::Impl::check_guard_context(int pos) {
    const int bucket = pos >= 24576 ? 3 : pos >= 16384 ? 2 : pos >= 4096 ? 1 : 0;
    if (this->sg.ctx_bucket < 0) {
        this->sg.ctx_bucket = bucket;
        return;
    }
    if (bucket > this->sg.ctx_bucket) {
        // a new context-length band invalidates the shorter-context EMA
        this->sg = spec_guard_state{};
        this->sg.ctx_bucket = bucket;
    } else if (bucket != this->sg.ctx_bucket) {
        this->sg.ctx_bucket = bucket;
    }
}

buffer<bf16>& inkling2_npu::Impl::publish_logits() {
    for (int i = 0; i < VOCAB; i++) this->logits[i] = bf16(this->logits_f32[i]);
    // the frontend samples over config vocab_size (the padded one); the padding rows are no tokens
    for (int i = VOCAB; i < VOCAB_PAD; i++) this->logits[i] = bf16(-1e30f);
    return this->logits;
}

std::unique_ptr<hybrid_engine_state> inkling2_npu::Impl::new_state() {
    return std::make_unique<hybrid_engine_state>(model::fixed_bytes(), model::row_bytes());
}

void inkling2_npu::Impl::make_fused() {
    this->lmh8.reset();
    this->v8.reset();
    this->v8_tried = false;
    this->v8_active = false;
    this->fused.reset();
    this->on_device = false;
    this->dev_ids.clear();
    const char* on = std::getenv("INKLING2_NPU_DECODE");
    if (!this->prefill || (on && std::strcmp(on, "0") == 0)) return;
    std::vector<inkling2_fused::layer_src> src;
    for (int il = 0; il < NL; il++) {
        const auto l = this->prefill->device_layer(il);
        src.push_back({l.w, l.o, l.gate_up, l.down});
    }
    const bool p4 = inkling2_tq4::plane4();
    const std::string dir = utils::path_join(this->config.exec_path, "xclbins", this->config.model_name);
    const std::string xb = utils::path_join(dir, p4 ? "decode_plane4.xclbin" : "decode.xclbin");
#if !defined(FLM_USE_HRX)
    const std::string sw = utils::path_join(dir, p4 ? "inkling2_decode_plane4.switches" : "inkling2_decode.switches");
    if (p4 && (!std::filesystem::exists(xb) || !std::filesystem::exists(sw)))
        throw std::runtime_error("inkling2: FLM_TQ4_PLANE4=1 requires " + xb + " and " + sw);
#else
    // HRX Phase 5A: standalone decode xclbin without control-packet switches; plane4 fails closed
    if (p4 && !std::filesystem::exists(xb))
        throw std::runtime_error("inkling2: FLM_TQ4_PLANE4=1 requires " + xb);
#endif
    try {
        this->fused = std::make_unique<inkling2_fused>(this->npu, xb, this->model.w(), src, this->MAX_L);
        this->fused->sync_all = false;
    } catch (const std::exception& e) {
        if (p4) throw std::runtime_error(std::string("inkling2: plane4 decode failed to load ") + xb + ": " + e.what());
        header_print_r("FLM", std::string("inkling2: decode on the host (") + e.what() + ")");
        return;
    }
    header_print("inkling2", "decode on the NPU (" << xb << ")");
#if !defined(FLM_USE_HRX)
    // the lm_head on the NPU, in the decode's hardware context (control-packet switches built with this decode.xclbin);
    // INKLING2_NPU_LMH=0: on the host
    const char* lmh = std::getenv("INKLING2_NPU_LMH");
    if (!(lmh && std::strcmp(lmh, "0") == 0) && std::filesystem::exists(sw)) {
        if (this->fused->enable_lm_head(this->npu, sw)) header_print("inkling2", "lm_head on the NPU (" << sw << ")");
        else header_print_r("FLM", "inkling2: lm_head on the host (the decode switches did not load)");
    }
#else
    // HRX Phase 5A+: standalone lm_head.xclbin as its own npu_app; missing/failed xclbin falls back to the host.
    const char* lmh_env = std::getenv("INKLING2_NPU_LMH");
    const bool lmh_off = lmh_env && std::strcmp(lmh_env, "0") == 0;
    const std::string lmxb = utils::path_join(dir, "lm_head.xclbin");
    if (this->lmh) {
        header_print("inkling2", "lm_head on the NPU (" << lmxb << ")");
    } else if (lmh_off) {
        header_print("inkling2", "lm_head on the host (INKLING2_NPU_LMH=0)");
    } else if (!std::filesystem::exists(lmxb)) {
        header_print("inkling2", "lm_head on the host (HRX: " << lmxb << " not found)");
    } else {
        try {
            this->lmh = std::make_unique<inkling2_lm_head>(this->npu, lmxb, this->model.w());
            header_print("inkling2", "lm_head on the NPU (" << lmxb << ")");
        } catch (const std::exception& e) {
            this->lmh.reset();
            header_print_r("FLM", std::string("inkling2: lm_head on the host (") + e.what() + ")");
        }
    }
#endif
}

void inkling2_npu::Impl::sync_host() {
    this->v8_active = false;
    if (!this->on_device) return;
    this->fused->store_state(this->model);
    this->on_device = false;
    this->dev_ids.clear();
}

void inkling2_npu::Impl::decode_npu(int id) {
    if (this->v8) this->v8->mirror_ok = false;
    if (!this->on_device) {
        this->fused->load_state(this->model);
        this->on_device = true;
        this->dev_ids.clear();
    }
    static const bool decode_time = std::getenv("INKLING2_DECODE_TIME") != nullptr;
    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto T0 = now();
    const double q0 = this->fused->t_seq, c0 = this->fused->t_create, r0 = this->fused->t_run, y0 = this->fused->t_sync;
    const double m0 = this->fused->t_cmds, s0 = this->fused->t_start, w0 = this->fused->t_wait;
    const int n0 = this->fused->n_run;
    for (int attempt = 0;; attempt++) {
        const auto tb0 = now();
        this->fused->begin_token(id);
        const auto tb1 = now();
        const bool ran = this->fused->run_token();
        const auto tr1 = now();
        if (!ran) {
#if defined(FLM_USE_HRX)
            // Hard HRX error (DEADLINE_EXCEEDED / ert state 8): release the old NPU objects, shut the HRX
            // context down and rebuild it. If that succeeded, retry this same token on the NPU.
            header_print_r("FLM", "inkling2: an NPU decode run did not complete; recreating the NPU HRX context");
            if (this->recover_npu()) {
                this->decode_npu(id);
                return;
            }
            header_print_r("FLM", "inkling2: an NPU decode run did not complete; decode continues on the host");
            this->model.run(&id, 1, this->logits_f32.data());
            return;
#else
            // the device is suspect: replay the device's tokens on the host, tear the contexts down and leave the
            // NPU off until the next request reinitializes them; this token runs on the host
            header_print_r("FLM", "inkling2: an NPU decode run did not complete; decode continues on the host");
            if (!this->dev_ids.empty()) this->model.run(this->dev_ids.data(), (int)this->dev_ids.size(), nullptr);
            this->reset_npu_state(false);
            this->npu_faulted = true;
            this->model.run(&id, 1, this->logits_f32.data());
            return;
#endif
        }
        const auto tl0 = now();
        bool lm_done = false;
        if (this->fused->lm_on_npu()) {
            this->fused->logits(this->logits_f32.data());
            lm_done = true;
        }
#if defined(FLM_USE_HRX)
        else if (this->lmh) {
            lm_done = this->lmh->run(this->fused->x_out(), this->logits_f32.data());
            if (!lm_done) {
                header_print_r("FLM", "inkling2: lm_head run did not complete; lm_head continues on the host");
                this->lmh.reset();
            }
        }
#endif
        if (!lm_done) {
            const uint16_t* x = this->fused->x_out();
            this->fused_x.resize(D);
            for (int c = 0; c < D; c++) {
                const uint32_t u = (uint32_t)x[c] << 16;
                std::memcpy(&this->fused_x[c], &u, 4);
            }
            lm_head(this->model.w(), this->fused_x.data(), this->logits_f32.data());
        }
        const auto tl1 = now();
        const bool sick = sick_output(this->fused->x_out(), 1, this->logits_f32.data(), VOCAB_PAD, 1);
        if (!sick) {
            if (decode_time) {
                const int pos = this->fused->position();
                const double seq = this->fused->t_seq - q0, cmds = this->fused->t_cmds - m0;
                const double create = this->fused->t_create - c0, run = this->fused->t_run - r0;
                const double start = this->fused->t_start - s0, wait = this->fused->t_wait - w0;
                const double sync = this->fused->t_sync - y0;
                std::fprintf(stderr,
                             "[INKLING2_DECODE_TIME] pos=%d nrun=%d total=%.3f begin=%.3f run=%.3f seq=%.3f add=%.3f cmds=%.3f "
                             "create=%.3f start=%.3f wait=%.3f sync=%.3f lm=%.3f sick=%.3f\n",
                             pos, this->fused->n_run - n0, ms(T0, now()), ms(tb0, tb1), ms(tb1, tr1), seq, seq - cmds,
                             cmds, create, start, wait, sync, ms(tl0, tl1), ms(tl1, now()));
                std::fflush(stderr);
            }
            break;
        }
        if (attempt == 0) {
            header_print_r("FLM", "inkling2: an NPU decode token came out non-finite; the weights are bound again and it reruns");
            if (this->recover_npu() && this->fused) continue;
            // recovery could not rebuild the NPU decode: run this token on the host and keep the NPU out until a new request
            this->npu_faulted = true;
            this->model.run(&id, 1, this->logits_f32.data());
            return;
        }
        // still sick: the host runs this token; decode stays on the host until the next request reinitializes the NPU
        header_print_r("FLM", "inkling2: the NPU decode is still non-finite after a recovery; decode continues on the host");
        if (!this->dev_ids.empty()) this->model.run(this->dev_ids.data(), (int)this->dev_ids.size(), nullptr);
        this->reset_npu_state(false);
        this->npu_faulted = true;
        this->model.run(&id, 1, this->logits_f32.data());
        return;
    }
    this->fused->end_token();
    this->dev_ids.push_back(id);
}

bool inkling2_npu::Impl::sick_output(const uint16_t* x, int rows, const float* logits, size_t ld, int stride) {
    // bit tests: -ffast-math folds isfinite away
    for (size_t i = 0; i < (size_t)rows * D; i++)
        if ((x[i] & 0x7F80u) == 0x7F80u) return true;
    for (int t = 0; t < rows; t++) {
        const float* f = logits + (size_t)t * ld;
        int pinned = 0, n = 0;
        for (int c = 0; c < VOCAB; c += stride, n++) {
            uint32_t u;
            std::memcpy(&u, f + c, 4);
            if ((u & 0x7F800000u) == 0x7F800000u) return true;
            pinned += f[c] <= -SOFTCAP;
        }
        if (2 * pinned > n) return true;
    }
    return false;
}

void inkling2_npu::Impl::reset_npu_state(bool recreate) {
    const bool had_v8 = this->v8 != nullptr || this->v8_created;
#if defined(FLM_USE_HRX)
    this->lmh.reset();
#endif
    this->lmh8.reset();
    this->v8.reset();
    this->v8_active = false;
    this->v8_tried = false;
    this->fused.reset();
    this->on_device = false;
    this->dev_ids.clear();
    if (!recreate) return;
    this->make_fused();
    if (!this->fused) return;
    if (had_v8) {
        try {
            this->make_v8();
        } catch (const std::exception& e) {
            header_print_r("FLM", std::string("inkling2: verify recreate failed (") + e.what() + "); verify continues on the host");
            this->lmh8.reset();
            this->v8.reset();
            this->v8_tried = false;
        }
    }
}

bool inkling2_npu::Impl::recover_npu() {
    inkling2_array_lock array(this->prefill && this->prefill->switched());
    // The device may run ahead of the host model: keep the tokens it produced so the host can replay them
    // after the old NPU objects are gone.
    std::vector<int> replay = std::move(this->dev_ids);
    this->dev_ids.clear();
    // Release every NPU object of this instance BEFORE closing the HRX device: their destructors must not
    // touch a device/stream that is going away.
    this->reset_npu_state(false);
    try {
        if (!replay.empty()) this->model.run(replay.data(), (int)replay.size(), nullptr);
#if defined(FLM_USE_HRX)
        if (this->hrx_recoveries >= MAX_HRX_RECOVERIES) {
            header_print_r("FLM", "inkling2: NPU HRX recovery limit reached (" + std::to_string(MAX_HRX_RECOVERIES) +
                                     " attempts); decode continues on the host");
            this->npu_faulted = true;
            return false;
        }
        this->hrx_recoveries++;
        const hrx::shutdown_status ss = hrx::Runtime::get().shutdown();
        if (ss != hrx::shutdown_status::released && ss != hrx::shutdown_status::not_open)
            header_print_r("FLM", std::string("inkling2: HRX Runtime::shutdown returned ") + hrx::shutdown_status_name(ss));
#endif
        if (this->prefill) this->prefill->rebind_weights();
        this->reset_npu_state(true);
        if (!this->fused) {
            this->npu_faulted = true;
            return false;
        }
        this->fused->load_state(this->model);
        this->on_device = true;
        if (this->v8) this->v8->mirror_ok = false;
        this->npu_faulted = false;
#if defined(FLM_USE_HRX)
        header_print_r("FLM", "inkling2: recovered NPU HRX context (attempt " +
                                 std::to_string(this->hrx_recoveries) + "/2) [" + log_timestamp() + "]");
#endif
        return true;
    } catch (const std::exception& e) {
        header_print_r("FLM", std::string("inkling2: NPU context recreate failed (") + e.what() + ")");
        this->reset_npu_state(false);
        this->npu_faulted = true;
        return false;
    } catch (...) {
        this->reset_npu_state(false);
        this->npu_faulted = true;
        return false;
    }
}

void inkling2_npu::Impl::make_v8() {
    const char* on = std::getenv("INKLING2_NPU_VERIFY");
    if (on && std::strcmp(on, "0") == 0) {
        this->v8_tried = true;
        return;
    }
    if (!this->fused) return;
    this->v8_tried = true;
    const bool p4 = inkling2_tq4::plane4();
    const std::string dir = utils::path_join(this->config.exec_path, "xclbins", this->config.model_name);
    const std::string xb = utils::path_join(dir, p4 ? "verify_plane4.xclbin" : "verify.xclbin");
#if !defined(FLM_USE_HRX)
    const std::string sw = utils::path_join(dir, p4 ? "inkling2_verify_plane4.switches" : "inkling2_verify.switches");
    if (p4 && (!std::filesystem::exists(xb) || !std::filesystem::exists(sw)))
        throw std::runtime_error("inkling2: FLM_TQ4_PLANE4=1 requires " + xb + " and " + sw);
    if (!std::filesystem::exists(xb) || !std::filesystem::exists(sw)) return;
#else
    // HRX Phase 5A: standalone verify xclbin, no switches; plane4 fails closed
    if (p4 && !std::filesystem::exists(xb))
        throw std::runtime_error("inkling2: FLM_TQ4_PLANE4=1 requires " + xb);
    if (!std::filesystem::exists(xb)) return;
#endif
    {
        const char* why = "";
        const uint32_t caps = inkling2_caps::from_file(xb, &why);
        if (p4 && (!inkling2_caps::has_plane4(caps) || caps != 7))
            throw std::runtime_error("inkling2: " + xb + " lacks the PLANE4 capability bit (caps=" +
                                     std::to_string(caps) + ", " + why + "); refusing a mixed plane4/bf16 cache");
        if (!p4 && caps != 3)
            throw std::runtime_error("inkling2: " + xb + " has unexpected caps=" + std::to_string(caps) +
                                     " (" + why + "), expected 3");
    }
    try {
        this->v8 = std::make_unique<inkling2_verify8>(this->npu, xb, *this->fused);
        this->v8_created = true;
        this->v8->sync_full = false;
        // the host expert share per machine, from its physical cores (logical / 2, as the pool): 16 cores (Halo) keep
        // c 16 r 2; fewer (HX 370: 12 cores, ~40 GB/s on the host, ~25 while the NPU rounds stream) take c 8 r 3,
        // -13 ms per verify there, +20 on Halo. Never from timings: the share changes which experts the host
        // computes, so the text, and a machine must always give the same text
        if (std::max(1, (int)std::thread::hardware_concurrency()) / 2 < 16) this->v8->set_host_share(8, 3);
        // INKLING2_V8_HOST=c,r: the host expert share (tests)
        if (const char* hs = std::getenv("INKLING2_V8_HOST")) {
            int c, r;
            if (std::sscanf(hs, "%d,%d", &c, &r) == 2) this->v8->set_host_share(c, r);
        }
#if !defined(FLM_USE_HRX)
        this->lmh8 = std::make_unique<inkling2_lmh8>(this->npu, xb, sw, this->model.w().lm_head);
#endif
        header_print("inkling2", "verify of " << VERIFY_ROWS << " tokens on the NPU (" << xb << "), host expert share c "
                                 << this->v8->host_c << " r " << this->v8->host_r);
    } catch (const std::exception& e) {
        this->lmh8.reset();
        this->v8.reset();
        if (p4) throw std::runtime_error(std::string("inkling2: plane4 verify failed to load ") + xb + ": " + e.what());
        header_print_r("FLM", std::string("inkling2: verify on the host (") + e.what() + ")");
    }
}

bool inkling2_npu::Impl::verify_npu(const int* ids, float* logits, bool retry) {
    if (this->npu_faulted) return false;
    if (!this->v8_tried) this->make_v8();
    if (!this->v8 || !this->fused) return false;
    if (!this->on_device) {
        this->fused->load_state(this->model);
        this->on_device = true;
        this->dev_ids.clear();
        this->v8->mirror_ok = false;
    }
    // a verify writes VERIFY_ROWS rows: the block must fit below the device context limit
    if (!this->fused || this->fused->position() < 0 ||
        this->fused->position() + VERIFY_ROWS > this->fused->max_length())
        return false;
    const int p0 = this->fused->position();
    bool ok = true;
    const bool tm = std::getenv("INKLING2_V8_TIME") != nullptr;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto T0 = now();
    const double r0 = this->v8->t_run, s0 = this->v8->t_seq, c0 = this->v8->t_create, y0 = this->v8->t_sync;
    const int n0 = this->v8->n_run;
#if !defined(FLM_USE_HRX)
    const double k0 = this->v8->t_ctrl, q0 = this->v8->t_post, d0 = this->lmh8->t_dec, bc0 = this->v8->t_bcopy, bs0 = this->v8->t_bsync;
#else
    const double k0 = this->v8->t_ctrl, q0 = this->v8->t_post, d0 = 0, bc0 = this->v8->t_bcopy, bs0 = this->v8->t_bsync;
#endif
    const double h0 = this->v8->t_host, m0 = this->v8->t_merge, rt0 = this->v8->t_route;
    const int ho0 = this->v8->hovf, hk0 = this->v8->hk_sum, hn0 = this->v8->hn_sum, hu0 = this->v8->hnu_sum, hv0 = this->v8->hvisits;
    std::vector<double> tb0(this->v8->t_by, this->v8->t_by + 512);
    std::vector<int> nb0(this->v8->n_by, this->v8->n_by + 512);
    this->v8->begin(ids);
    this->v8->chain = true;
    const auto T1 = now();
    for (int j = 0; ok && j < inkling2_fused::NAPP; j++) ok = this->v8->run_app(j, inkling2_verify8::ST_ALL);
    ok = ok && this->v8->run_app(inkling2_fused::NAPP, inkling2_verify8::ST_Z);
    this->v8->chain = false;
    if (!ok) {
#if defined(FLM_USE_HRX)
        // Hard HRX error: recreate the HRX context and retry this verify; only fall back to the host when the
        // recovery failed or its budget is exhausted.
        header_print_r("FLM", "inkling2: an NPU verify run did not complete; recreating the NPU HRX context");
        if (this->recover_npu()) return this->verify_npu(ids, logits, retry);
        header_print_r("FLM", "inkling2: an NPU verify run did not complete; verify and decode continue on the host");
        this->npu_faulted = true;
        return false;
#else
        // the device is suspect: replay the device's tokens on the host, tear the contexts down and leave the NPU
        // off until the next request reinitializes it; verify and decode continue on the host
        header_print_r("FLM", "inkling2: an NPU verify run did not complete; verify and decode continue on the host");
        if (!this->dev_ids.empty()) this->model.run(this->dev_ids.data(), (int)this->dev_ids.size(), nullptr);
        this->reset_npu_state(false);
        this->npu_faulted = true;
        return false;
#endif
    }
    const auto T2 = now();
    const auto Tc0 = now();
    // keep the rollback anchor before the first state commit: if anything after the commit throws, rollback knows p0
    this->verify_base = p0;
#if !defined(FLM_USE_HRX)
    this->lmh8->start((const uint16_t*)(this->v8->io_data() + this->v8->XZV), VERIFY_ROWS, D);
    // the commit (host copies of the verify's blocks into the decode state) while the lm_head window runs: its BOs are not
    // the window's
    this->v8->commit(VERIFY_ROWS);
    const auto Tc1 = now();
    this->lmh8->finish(logits, VOCAB_PAD);
#else
    // HRX Phase 5A: no lm_head switches/guests; run the 8-row lm_head on the host in one batched qmm pass.
    // The verify's state is committed once in rollback_block(keep); committing VERIFY_ROWS here would be undone there.
    const auto Tc1 = now();
    {
        const uint16_t* xb = (const uint16_t*)(this->v8->io_data() + this->v8->XZV);
        this->verify_hx.resize((size_t)VERIFY_ROWS * D);
        for (size_t i = 0; i < this->verify_hx.size(); i++) {
            const uint32_t u = (uint32_t)xb[i] << 16;
            float f;
            std::memcpy(&f, &u, 4);
            this->verify_hx[i] = f;
        }
        this->verify_raw.resize((size_t)VERIFY_ROWS * VOCAB);
        lm_head_raw(this->model.w(), this->verify_hx.data(), VERIFY_ROWS, this->verify_raw.data());
        for (int t = 0; t < VERIFY_ROWS; t++) {
            float* dst = logits + (size_t)t * VOCAB_PAD;
            const float* src = this->verify_raw.data() + (size_t)t * VOCAB;
            for (int c = 0; c < VOCAB; c++) dst[c] = SOFTCAP * std::tanh(src[c] / SOFTCAP);
        }
    }
#endif
    for (int t = 0; t < VERIFY_ROWS; t++)
        for (int c = VOCAB; c < VOCAB_PAD; c++) logits[(size_t)t * VOCAB_PAD + c] = -1e30f;
    if (sick_output((const uint16_t*)(this->v8->io_data() + this->v8->XZV), VERIFY_ROWS, logits, VOCAB_PAD, 16)) {
        if (!retry) {
            header_print_r("FLM", "inkling2: an NPU verify came out non-finite; the weights are bound again and it reruns");
            if (this->recover_npu()) return this->verify_npu(ids, logits, true);
            this->npu_faulted = true;
            return false;
        }
        // still sick: the host (caught up by recover_npu) verifies; decode stays on the host until a new request
        header_print_r("FLM", "inkling2: the NPU verify is still non-finite after a recovery; verify and decode continue on the host");
        if (!this->dev_ids.empty()) this->model.run(this->dev_ids.data(), (int)this->dev_ids.size(), nullptr);
        this->reset_npu_state(false);
        this->npu_faulted = true;
        return false;
    }
    const auto T3 = now();
    if (this->taps.on()) {
        this->verify_tp.resize((size_t)VERIFY_ROWS * NTAP * D);
        this->v8->tap_rows(VERIFY_ROWS, this->verify_tp.data(), (size_t)NTAP * D);
        this->taps.begin(p0);
        for (int t = 0; t < VERIFY_ROWS; t++)
            std::memcpy(this->taps.row(p0 + t), this->verify_tp.data() + (size_t)t * NTAP * D, sizeof(float) * NTAP * D);
        this->taps.end(p0 + VERIFY_ROWS);
    }
    // a foreign CPU load or a tight power limit lowers the NPU clocks under the verify (measured: a one-thread memory stream
    // costs the verify +25% and the A runs +24%). The A runs carry no attention and no host share, so their time depends on
    // neither the context nor the routing: their running mean against the calibrated quiet time (Strix Halo, Performance
    // mode: 0.50 ms per A run) is the signal. The first verify (cold) is not counted.
    if (const int na = this->v8->n_by[inkling2_verify8::ST_A] - nb0[inkling2_verify8::ST_A]) {
        constexpr double a_ref = 0.50;
        const double a = (this->v8->t_by[inkling2_verify8::ST_A] - tb0[inkling2_verify8::ST_A]) / na;
        if (this->a_seen++ == 1) this->a_mean = a;
        else if (this->a_seen > 1) this->a_mean += (a - this->a_mean) / 8;
        if (!this->a_warned && this->a_seen > 8 && this->a_mean > 1.2 * a_ref) {
            header_print_r("FLM", "inkling2: the NPU verify runs " << (int)std::lround(100 * (this->a_mean / a_ref - 1))
                                  << "% slower than calibrated: other CPU load or the power limit is lowering the NPU clock, "
                                     "speculative decoding slows down accordingly");
            this->a_warned = true;
        } else if (this->a_warned && this->a_mean < 1.1 * a_ref)
            this->a_warned = false;
    }
    if (tm) {
        const auto T5 = now();
#if !defined(FLM_USE_HRX)
        const double lmh8_ms = 1e3 * (this->lmh8->t_dec - d0);
#else
        const double lmh8_ms = 0.0;
#endif
        std::fprintf(stderr, "v8 time: begin %.1f (copy %.1f, sync %.1f) apps %.1f (device %.1f, build %.1f, create %.1f, sync %.1f, ctrl %.1f, post %.1f, %d runs) lmh8 %.1f (commit %.1f, y decode %.1f inside) taps %.1f total %.1f ms\n",
                     ms(T0, T1), this->v8->t_bcopy - bc0, this->v8->t_bsync - bs0, ms(T1, T2), this->v8->t_run - r0, this->v8->t_seq - s0, this->v8->t_create - c0, this->v8->t_sync - y0, this->v8->t_ctrl - k0, this->v8->t_post - q0,
                     this->v8->n_run - n0, ms(T2, T3), ms(Tc0, Tc1), lmh8_ms, ms(T3, T5), ms(T0, T5));
        if (const int hv = this->v8->hvisits - hv0)
            std::fprintf(stderr, "v8 host share: route %.1f host %.1f merge %.1f ms (overflow %d), per visit nu %.1f npu rounds %.2f host experts %.1f\n", this->v8->t_route - rt0, this->v8->t_host - h0, this->v8->t_merge - m0, this->v8->hovf - ho0,
                         (double)(this->v8->hnu_sum - hu0) / hv, (double)(this->v8->hk_sum - hk0) / hv, (double)(this->v8->hn_sum - hn0) / hv);
        // per run kind (stage mask): runs x ms per run (start .. completion), and the share of the run time
        static const char* const SN[] = {"A", "PROJ", "ATTN", "OPROJ", "F", "MOE", "Z", "EXP", "HR"};
        std::string by;
        double tot = 0;
        for (int b = 0; b < 512; b++) tot += this->v8->t_by[b] - tb0[b];
        for (int b = 0; b < 512; b++)
            if (const int n = this->v8->n_by[b] - nb0[b]) {
                std::string nm;
                for (int k = 0; k < 9; k++)
                    if (b >> k & 1) nm += (nm.empty() ? "" : "|") + std::string(SN[k]);
                char t[96];
                std::snprintf(t, sizeof t, " [%s: %d x %.3f = %.1f%%]", nm.c_str(), n, (this->v8->t_by[b] - tb0[b]) / n, 100 * (this->v8->t_by[b] - tb0[b]) / (tot + 1e-30));
                by += t;
            }
        std::fprintf(stderr, "v8 runs:%s\n", by.c_str());
    }
    this->dev_ids.insert(this->dev_ids.end(), ids, ids + VERIFY_ROWS);
    this->v8_active = true;
    return true;
}

int inkling2_npu::Impl::read_state(hybrid_engine_state& st, int kv_from) {
    this->sync_host();
    const int length = this->model.position();
    kv_from = std::clamp(kv_from, 0, length);
    header_print_r("FLM", "Reading state at context length " + std::to_string(length) + ", K/V rows from " + std::to_string(kv_from));
    const size_t rows = static_cast<size_t>(length - kv_from);
    st.state.resize(1);
    const size_t fixed_elems = model::fixed_bytes() / sizeof(bf16);
    if (st.state[0].size() != fixed_elems) st.state[0] = buffer<bf16>(fixed_elems);
    this->model.save_fixed(reinterpret_cast<u8*>(st.state[0].data()));
    st.kv_k.resize(model::NGLOBAL);
    st.kv_v.resize(model::NGLOBAL);
    for (int j = 0; j < model::NGLOBAL; j++) {
        if (rows == 0) {
            // nothing to keep: a reused state must not hold rows of its previous contents
            st.kv_k[j] = buffer<bf16>();
            st.kv_v[j] = buffer<bf16>();
            continue;
        }
        if (st.kv_k[j].size() != rows * KVD) st.kv_k[j] = buffer<bf16>(rows * KVD);
        if (st.kv_v[j].size() != rows * KVD) st.kv_v[j] = buffer<bf16>(rows * KVD);
        this->model.read_rows(j, kv_from, (int)rows, reinterpret_cast<u16*>(st.kv_k[j].data()),
                              reinterpret_cast<u16*>(st.kv_v[j].data()));
    }
    st.filled = true;
    st.context_length = length;
    st.general_token_idx = length;
    st.kv_from = kv_from;
    st.kv_format = hybrid_engine_state::kKvRowsBf16;
    st.kv_source = inkling2_tq4::plane4() ? hybrid_engine_state::kKvSourcePlane4 : hybrid_engine_state::kKvSourceSlot;
    return length;
}

bool inkling2_npu::Impl::state_fits(const hybrid_engine_state& st) const {
    if (!st.filled || st.state.size() != 1 || st.state[0].size() * sizeof(bf16) != model::fixed_bytes() ||
        st.kv_k.size() != (size_t)model::NGLOBAL || st.kv_v.size() != (size_t)model::NGLOBAL ||
        st.kv_format != hybrid_engine_state::kKvRowsBf16 ||
        st.kv_source != (inkling2_tq4::plane4() ? hybrid_engine_state::kKvSourcePlane4 : hybrid_engine_state::kKvSourceSlot) ||
        st.kv_from < 0 || st.kv_from > st.context_length || st.context_length > this->MAX_L) {
        return false;
    }
    const size_t rows = static_cast<size_t>(st.context_length - st.kv_from);
    for (int j = 0; j < model::NGLOBAL; j++) {
        if (rows > 0 && (st.kv_k[j].size() != rows * KVD || st.kv_v[j].size() != rows * KVD)) return false;
    }
    return true;
}

int inkling2_npu::Impl::write_state_kv(const hybrid_engine_state& st) {
    this->sync_host();
    if (!this->state_fits(st)) {
        return -1;
    }
    const int rows = st.context_length - st.kv_from;
    for (int j = 0; j < model::NGLOBAL && rows > 0; j++) {
        this->model.write_rows(j, st.kv_from, rows, reinterpret_cast<const u16*>(st.kv_k[j].data()),
                               reinterpret_cast<const u16*>(st.kv_v[j].data()));
    }
    return st.context_length;
}

int inkling2_npu::Impl::write_state(const hybrid_engine_state& st, bool own) {
    this->sync_host();
    if (!this->state_fits(st)) {
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(st.context_length));
    this->write_state_kv(st);
    // rows before kv_from are the caller's to have put back (write_state_kv of an older state)
    this->model.load_fixed(reinterpret_cast<const u8*>(st.state[0].data()), st.context_length);
    if (own) {
        // the checkpoint's own tokens: the taps below its length that are still kept and that no step rewrote since the
        // checkpoint (taps.written_min) are of the same tokens, and so is the drafter's context below that
        const int h = std::min({st.context_length, this->taps.written_min, this->taps.hi});
        this->taps.truncate(h);
        this->df_limit = std::min(this->df_limit, h);
    } else {
        // another sequence's state: the taps and the drafter's context before it may be of other tokens
        this->forget_drafter_context(st.context_length);
    }
    return st.context_length;
}

std::vector<uint16_t> inkling2_npu::Impl::encode_images(const inkling2_payload_t& payload) {
    if (!this->vision) throw std::runtime_error("inkling2: this model folder has no vision tower (vision_weight.q4nx)");
    if (!this->vision_npu_tried) {
        this->vision_npu_tried = true;
        const char* off = std::getenv("INKLING2_VISION_NPU");
        const std::string dir = utils::path_join(this->config.exec_path, "xclbins", this->config.model_name);
        const std::string mm = utils::path_join(dir, "vision_mm.xclbin");
        const std::string at = utils::path_join(dir, "vision_attn.xclbin");
        if (off && std::strcmp(off, "0") == 0) {
            header_print_r("FLM", "Inkling-2 image tower on the host (INKLING2_VISION_NPU=0)");
        }
        else if (!std::filesystem::exists(mm) || !std::filesystem::exists(at)) {
            header_print_r("FLM", "Inkling-2 image tower on the host: vision_mm.xclbin / vision_attn.xclbin not found");
        }
        else {
            try {
                inkling2_vision::npu_options opt;
                opt.profile = std::getenv("INKLING2_VISION_PROF") != nullptr;
                this->vision->set_accel(inkling2_vision::make_npu_accel(this->npu, mm, at, opt));
            } catch (const std::exception& e) {
                header_print_r("FLM", std::string("Inkling-2 image tower on the host: ") + e.what());
                this->vision->set_accel(nullptr);
            }
        }
    }
    std::vector<uint16_t> rows;
    std::vector<float> pixels;
    for (int i = 0; i < payload.num_images; i++) {
        const inkling2_image_t& im = payload.images[i];
        if (!im.rgb || im.height <= 0 || im.width <= 0) throw std::runtime_error("inkling2: empty image");
        const inkling2_vision::grid g = inkling2_vision::grid_for(im.height, im.width);
        pixels.resize((size_t)g.tokens() * inkling2_vision::CELL * inkling2_vision::CELL * 3);
        inkling2_vision::patchify(im.rgb, im.height, im.width, pixels.data());
        const size_t at = rows.size();
        rows.resize(at + (size_t)g.tokens() * D);
        this->vision->encode(pixels.data(), g, rows.data() + at);
    }
    return rows;
}

// =============================================================================
// inkling2_npu
// =============================================================================
inkling2_npu::inkling2_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L)
    : _impl(new Impl(config, npu_instance, MAX_L)) {}

inkling2_npu::~inkling2_npu() { delete this->_impl; }

void inkling2_npu::load_weights(Q4NX& q4nx) {
    (void)q4nx;   // the host model maps model.q4nx itself: nothing is copied
    Impl* d = this->_impl;
    // on a thread of its own (not std::async: MSVC runs it on a pool thread that lives on): the OpenMP pool the
    // load grows ends with it (inkling2_host.cpp, use_core_threads)
    std::exception_ptr err;
    std::thread([d, &err] {
        try {
            if (const char* kv_env = std::getenv("INKLING2_KV_FMT"); kv_env && kv_env[0]) {
                if (inkling2_tq4::plane4() && std::strcmp(kv_env, "bf16") != 0)
                    throw std::runtime_error(std::string("inkling2: FLM_TQ4_PLANE4=1 is incompatible with INKLING2_KV_FMT=") +
                                             kv_env + " (plane4 uses the packed KV cache)");
                if (std::strcmp(kv_env, "int8") == 0) d->model.set_kv_fmt(kv_fmt::int8);
                else if (std::strcmp(kv_env, "q84") == 0 || std::strcmp(kv_env, "q8k_q4v") == 0) d->model.set_kv_fmt(kv_fmt::q8k_q4v);
                else if (std::strcmp(kv_env, "bf16_paged") == 0) d->model.set_kv_fmt(kv_fmt::bf16, true);
            }
            d->model.load(utils::path_join(d->config.model_path, "model.q4nx"));
            d->model.set_max_length(d->MAX_L);
            if (inkling2_tq4::plane4()) {
                const size_t b = d->model.plane4_kv_bytes();
                header_print("FLM", "TQ4 plane4 KV cache active (8 global + 40 SWA layers, "
                                        << inkling2_tq4::plane4_layout::LAYER_KEY_BYTES << " B/tok, "
                                        << (b / (1024 * 1024)) << " MiB, " << inkling2_tq4::plane4_simd_name() << ")");
            }
            // the image tower: vision_weight.q4nx beside model.q4nx (INKLING2_VISION=0 leaves it out)
            const char* vis = std::getenv("INKLING2_VISION");
            const std::string vq = utils::path_join(d->config.model_path, "vision_weight.q4nx");
            if ((!vis || std::strcmp(vis, "0") != 0) && std::filesystem::exists(vq)) {
                d->vision = std::make_unique<inkling2_vision::tower>();
                d->vision->load(vq);
            }
            // the prompt matmuls and attention on the NPU; INKLING2_NPU_PREFILL=0 keeps them on the host,
            // INKLING2_NPU_MIN_T sets the shortest prompt step that goes to the NPU
            const char* on = std::getenv("INKLING2_NPU_PREFILL");
            if (on && std::strcmp(on, "0") == 0) {
                d->load_drafter();
                return;
            }
            d->prefill = std::make_unique<inkling2_prefill>(
                d->npu, utils::path_join(d->config.exec_path, "xclbins", d->config.model_name, "mm_rtm2_glu.xclbin"));
            if (const char* t = std::getenv("INKLING2_NPU_MIN_T")) d->prefill->min_T = std::max(1, std::atoi(t));
            // INKLING2_NPU_ATTN=0 keeps the prompt attention on the host
            const char* att = std::getenv("INKLING2_NPU_ATTN");
            if (!att || std::strcmp(att, "0") != 0)
                d->prefill->set_attention(
                    utils::path_join(d->config.exec_path, "xclbins", d->config.model_name, "prefill_attn.xclbin"),
                    utils::path_join(d->config.exec_path, "xclbins", d->config.model_name, "inkling2.switches"));
            d->prefill->load(d->model.w_mut());
            d->prefill->prewarm(std::min(inkling2_host::model::chunk(), d->MAX_L));
            d->model.set_offload(d->prefill.get());
            d->make_fused();
            d->load_drafter();
        } catch (...) {
            err = std::current_exception();
        }
    }).join();
    if (err) std::rethrow_exception(err);
    this->clear_context();
}

void inkling2_npu::enable_taps(int window) {
    Impl* d = this->_impl;
    d->taps.resize(std::max(0, window));
    d->model.set_tap_sink(window > 0 ? &d->taps : nullptr);
}

void inkling2_npu::Impl::verify_block(const int* ids, float* logits) {
    this->v8_active = false;
    if (this->verify_npu(ids, logits)) return;
    // Batched host verification: one T=VERIFY_ROWS pass records per-token conv snapshots
    // and computes all VERIFY_ROWS logit rows in a single pass.
    this->sync_host();
    const size_t cf = this->model.conv_floats();
    this->verify_conv.resize(cf * (VERIFY_ROWS + 1));
    this->verify_base = this->model.position();
    this->model.run_verify(ids, VERIFY_ROWS, logits, this->verify_conv.data());
    // Expand rows in-place from stride VOCAB to stride VOCAB_PAD (reverse order avoids overlap).
    for (int i = VERIFY_ROWS - 1; i >= 0; --i) {
        float* dst = logits + (size_t)i * VOCAB_PAD;
        const float* src = logits + (size_t)i * VOCAB;
        if (dst != src) std::memmove(dst, src, (size_t)VOCAB * sizeof(float));
        for (int c = VOCAB; c < VOCAB_PAD; ++c) dst[c] = -1e30f;
    }
}

void inkling2_npu::Impl::rollback_block(int keep) {
    keep = std::clamp(keep, 0, (int)VERIFY_ROWS);
    if (this->v8_active && this->v8) {
        if (this->dev_ids.size() < (size_t)VERIFY_ROWS) {
            this->v8_active = false;
            this->verify_base = -1;
            return;
        }
        this->v8->commit(keep);
        this->dev_ids.resize(this->dev_ids.size() - VERIFY_ROWS + keep);
        this->taps.truncate(this->verify_base + keep);
        this->verify_base = -1;
        this->v8_active = false;
        return;
    }
    this->sync_host();
    this->model.load_conv(this->verify_conv.data() + this->model.conv_floats() * keep);
    this->model.set_position(this->verify_base + keep);
    this->taps.truncate(this->verify_base + keep);
    this->verify_base = -1;
}

void inkling2_npu::verify(const int* ids, float* logits) {
    Impl* d = this->_impl;
    d->compute.call([d, ids, logits] { d->verify_block(ids, logits); });
}

void inkling2_npu::rollback(int keep) {
    Impl* d = this->_impl;
    if (d->verify_base < 0) throw std::runtime_error("inkling2: rollback without a verify");
    d->compute.call([d, keep] { d->rollback_block(keep); });
}

// =============================================================================
// speculative decoding with the DFlash2 drafter
// =============================================================================
void inkling2_npu::Impl::load_drafter() {
    std::string dir = this->config._json_config.value("draft_model_path", std::string());
    if (const char* e = std::getenv("FLM_DFLASH_PATH")) {
        if (e[0]) dir = e;
    }
    if (dir.empty()) return;
    if (const char* off = std::getenv("FLM_DFLASH"); off && std::strcmp(off, "0") == 0) {
        header_print("FLM", "FLM_DFLASH=0 -- not loading the DFlash2 drafter");
        return;
    }
    if (inkling2_tq4::plane4())
        header_print("FLM", "DFlash2 drafter with TQ4 plane4: verify_plane4.xclbin (caps=7)");
    auto warn = [](const std::string& why) {
        header_print_r("WARNING", "inkling2: the DFlash2 drafter is not loaded (" + why + "): decoding one token at a time");
    };
    const bool allow_host_verify = std::getenv("INKLING2_DFLASH_HOST_VERIFY") != nullptr;
    static_assert(dflash2::D == D && dflash2::NTAP == NTAP && dflash2::BLOCK == VERIFY_ROWS, "drafter / target shapes");
    const std::string wfile = utils::path_join(dir, "dflash_weight.q4nx");
    const std::string vfile = utils::path_join(dir, "draft_vocab.txt");
    std::string xb = utils::path_join(this->config.exec_path, "xclbins", this->config.model_name, "dflash2.xclbin");
    if (const char* e = std::getenv("FLM_DFLASH_XCLBIN"); e && e[0]) xb = e;
    if (!allow_host_verify && !this->fused) return warn("the decode is not on the NPU");
    if (!std::filesystem::exists(wfile)) return warn("no " + wfile);
    if (!this->npu || !std::filesystem::exists(xb)) return warn("no " + xb);
    size_t head_rows = 0;
    try {
        int mask_id = 200056;
        if (std::ifstream cf(utils::path_join(dir, "config.json")); cf) {
            const nlohmann::json c = nlohmann::json::parse(cf);
            const nlohmann::json dc = c.value("dflash_config", nlohmann::json::object());
            mask_id = dc.value("mask_token_id", mask_id);
            if (dc.value("block_size", VERIFY_ROWS) != VERIFY_ROWS) throw std::runtime_error("block_size is not 8");
            const std::vector<int> want(TAP_VISIT, TAP_VISIT + NTAP);
            if (dc.contains("target_layer_ids") && dc["target_layer_ids"].get<std::vector<int>>() != want)
                throw std::runtime_error("target_layer_ids are not 5, 23, 41, 48");
        }
        if (mask_id < 0 || mask_id >= VOCAB) throw std::runtime_error("mask_token_id out of range");
        auto dr = std::make_unique<dflash2::drafter>();
        dr->load(wfile);
        std::vector<int> ids;
        if (std::ifstream f(vfile); f) {
            for (int id; f >> id;)
                if (id >= 0 && id < VOCAB) ids.push_back(id);
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            while (ids.size() % 32 != 0) ids.pop_back();
        }
        if (!ids.empty()) {
            const weights* w = &this->model.w();
            auto row = [w](int id, float* dst) { decode_lm_head_row(*w, id, dst); };
            dr->set_vocab(ids, row, true);
            head_rows = ids.size();
        } else {
            header_print_r("WARNING", "inkling2: no " + vfile + ": the drafter scores the whole vocabulary on the host (slow)");
            const weights* w = &this->model.w();
            this->df_lm = [w](const float* hn, int T, float* lg) { lm_head_raw(*w, hn, T, lg); };
            head_rows = VOCAB;
        }
        auto mm = std::make_unique<dflash2::npu_matmul>(this->npu, xb);
        dr->set_backend(mm.get());
        this->df_mask_emb.resize(D);
        this->df_anchor_emb.resize(D);
        embed_token(this->model.w(), mask_id, this->df_mask_emb.data());
        this->df_mm = std::move(mm);
        this->df = std::move(dr);
    } catch (const std::exception& e) {
        this->df.reset();
        this->df_mm.reset();
        return warn(e.what());
    }
    if (!allow_host_verify) {
        // the verify (built now rather than at the first request: it prints its kernel caps at load)
        if (!this->v8_tried) this->make_v8();
        if (!this->v8) {
            this->df.reset();
            this->df_mm.reset();
            return warn("the verify of 8 tokens is not on the NPU");
        }
    }
    // the drafter reads the target's hidden states at four layer visits of the latest 2048 positions
    this->taps.resize(2048);
    this->model.set_tap_sink(&this->taps);
    header_print("FLM", "DFlash2 drafter loaded from " << dir << " (" << head_rows << "-token draft head, " << xb << ")");
}

void inkling2_npu::Impl::forget_drafter_context(int L) {
    this->taps.lo = this->taps.hi = std::max(0, L);
    this->df_reset_pending = true;
}

void inkling2_npu::Impl::speculate_cycle(int last_token, int max_draft, std::vector<int>& out) {
    using clk = std::chrono::steady_clock;
    auto us = [](clk::time_point a, clk::time_point b) {
        return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
    };
    constexpr int R = VERIFY_ROWS;
    const int k = std::min(max_draft, R - 1);
    const bool host_verify = std::getenv("INKLING2_DFLASH_HOST_VERIFY") != nullptr;
    const char* guard_env = std::getenv("FLM_DFLASH_GUARD");
    const bool guard_off = guard_env && std::strcmp(guard_env, "0") == 0;
    const int pos = this->on_device ? this->fused->position() : this->model.position();
    // a verify writes R rows: the block must fit below MAX_L
    if (!this->df || this->df_broken || k <= 0 || pos <= 0 || pos + R > this->MAX_L || last_token < 0 || last_token >= VOCAB) {
        this->sc.declines++;
        return;
    }
    if (this->npu_faulted) {
        this->sc.declines++;
        return;
    }
    this->check_guard_context(pos);
    if (!host_verify) {
        if (!this->v8_tried) this->make_v8();
        if (!this->v8 || !this->fused) {
            this->sc.declines++;
            return;
        }
    }
    if (!guard_off && this->sg.bypass && this->sg.plain_since_probe < this->sg.probe_tokens) {
        this->sc.guard_skips++;
        return;   // empty out: the caller decodes this step plainly through forward()
    }
    const bool probe_cycle = !guard_off && this->sg.bypass;
    const auto t0 = clk::now();
    int blk[R];
    int ext_rows = 0;
    bool cold_restart = false;
    clk::time_point t1, t2;
    try {
        // the drafter's context up to the anchor: the taps of the positions run since its last extend
        if (this->df_reset_pending) {
            this->df->reset();
            this->df_reset_pending = false;
            this->df_limit = 1 << 30;
        }
        const int have = std::min({this->df->context_length(), this->df_limit, pos});
        this->df_limit = 1 << 30;
        if (have < pos) {
            if (this->taps.on() && this->taps.hi == pos && this->taps.lo < pos) {
                // the taps kept (a window of the latest positions); older context than that is dropped
                const int from = std::max(have, this->taps.lo);
                if (from > have) this->df->restart(from);
                ext_rows = pos - from;
                this->df_taps.resize((size_t)ext_rows * NTAP * D);
                for (int p = from; p < pos; p++)
                    std::memcpy(this->df_taps.data() + (size_t)(p - from) * NTAP * D, this->taps.row(p), sizeof(float) * NTAP * D);
                this->df->extend(from, ext_rows, this->df_taps.data());
            } else {
                // tokens ran without taps (one-token decode): the drafter starts over at the anchor
                this->df->restart(pos);
                this->sc.restarts++;
                cold_restart = true;
            }
        } else if (this->df->context_length() != pos) {
            this->df->extend(pos, 0, nullptr);   // past the sequence (it was cut back): forget the rows beyond it
        }
        t1 = clk::now();
        embed_token(this->model.w(), last_token, this->df_anchor_emb.data());
        blk[0] = last_token;
        this->df->draft(pos, last_token, this->df_anchor_emb.data(), this->df_mask_emb.data(), this->df_lm, blk + 1);
        t2 = clk::now();
    } catch (const std::exception& e) {
        // the target is untouched; a drafter whose NPU run failed is not used again
        header_print_r("WARNING", std::string("inkling2: the DFlash2 drafter failed (") + e.what() + "); decoding one token at a time");
        this->df_broken = true;
        this->sc.declines++;
        return;
    }
    this->spec_logits.resize((size_t)R * VOCAB_PAD);
    this->verify_block(blk, this->spec_logits.data());
    if (!this->v8_active) this->sc.host_verifies++;
    const auto t3 = clk::now();
    // row j's token (argmax, or the chooser's) against draft j + 1: the agreeing prefix plus the first differing token
    auto argmax = [](const float* l) { return (int)(std::max_element(l, l + VOCAB) - l); };
    auto is_stop = [this](int t) { return std::find(this->stop_tokens.begin(), this->stop_tokens.end(), t) != this->stop_tokens.end(); };
    int accepted = 0;
    bool stopped = false;
    try {
        for (int j = 0; j <= k; j++) {
            const float* row = this->spec_logits.data() + (size_t)j * VOCAB_PAD;
            const int c = this->spec_chooser ? this->spec_chooser(j, row, VOCAB_PAD) : argmax(row);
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
        this->rollback_block(0);
        throw;
    }
    const int commit = (int)out.size();
    // the statistics measure the drafter against the target, blind to where a stop token cut the commit
    int acc_stat = accepted;
    if (stopped && !this->spec_chooser) {
        acc_stat++;
        while (acc_stat < k && argmax(this->spec_logits.data() + (size_t)acc_stat * VOCAB_PAD) == blk[acc_stat + 1]) acc_stat++;
    }
    this->rollback_block(commit);
    const auto t4 = clk::now();
    this->spec_logit_rows = commit;
    this->sc.cycles++;
    this->sc.drafted += k;
    this->sc.accepted += acc_stat;
    this->sc.tokens += commit;
    this->sc.hist[std::min(acc_stat, R - 1)]++;
    this->sc.draft_us += us(t1, t2);
    this->sc.verify_us += us(t2, t3);
    this->sc.commit_us += us(t3, t4);
    if (this->spec_prime_pending && ext_rows > 0) {
        // the prompt's taps into the drafter: prompt-phase work, outside the cycle
        this->spec_last_prime_us = us(t0, t1);
        this->sc.prime_us += this->spec_last_prime_us;
        this->sc.prime_cycles++;
        this->sc.prime_rows += ext_rows;
        this->sc.cycle_us += us(t1, t4);
    } else {
        this->sc.extend_us += us(t0, t1);
        this->sc.extend_rows += ext_rows;
        this->sc.cycle_us += us(t0, t4);
        const double cyc_us = (double)us(t0, t4);
        const double tok = (double)commit;
        if (!probe_cycle) {
            // normal cycles only: probe cycles have their own EMA and never contaminate this one
            if (this->sg.seen == 0) {
                this->sg.ema_cycle_us = cyc_us;
                this->sg.ema_commit = tok;
            } else {
                this->sg.ema_cycle_us += (cyc_us - this->sg.ema_cycle_us) / 8;
                this->sg.ema_commit += (tok - this->sg.ema_commit) / 8;
            }
            this->sg.seen++;
            if (this->sg.plain_seen == 0) {
                // a fully speculative reply never calls forward(), so until the first real forward sample arrives
                // bootstrap ema_plain_us from the measured verify time (the 8-row verify costs about 4 plain decodes);
                // forward() replaces this estimate with its first measured clock sample
                this->sg.ema_plain_us = 0.25 * (double)us(t2, t3);
            }
            if (!guard_off && this->sg.seen >= 4 && this->sg.ema_plain_us > 0 && this->sg.ema_commit > 0) {
                const double plain_win = this->sg.ema_commit * this->sg.ema_plain_us;
                if (this->sg.ema_cycle_us > 1.05 * plain_win) {
                    this->sg.bypass = true;
                    this->sg.plain_since_probe = 0;
                    this->sg.probe_tokens = probe_tokens_base();
                    this->sg.probe_seen = 0;
                    this->sg.probe_good = 0;
                    this->sg.probe_cycle_us = 0;
                    this->sg.probe_commit = 0;
                }
            }
        } else {
            if (this->sg.probe_seen == 0) {
                this->sg.probe_cycle_us = cyc_us;
                this->sg.probe_commit = tok;
            } else {
                this->sg.probe_cycle_us += (cyc_us - this->sg.probe_cycle_us) / 8;
                this->sg.probe_commit += (tok - this->sg.probe_commit) / 8;
            }
            this->sg.probe_seen++;
            if (!guard_off && this->sg.ema_plain_us > 0 && this->sg.probe_commit > 0) {
                const double plain_win = this->sg.probe_commit * this->sg.ema_plain_us;
                const bool good = this->sg.probe_cycle_us < 0.95 * plain_win;
                bool leave = false;
                if (good) {
                    // a cold probe must confirm twice; a warm-window probe can leave at once
                    if (!cold_restart || ++this->sg.probe_good >= 2) leave = true;
                } else {
                    this->sg.probe_good = 0;
                }
                if (leave) {
                    this->sg.bypass = false;
                    this->sg.plain_since_probe = 0;
                    this->sg.probe_tokens = probe_tokens_base();
                    this->sg.probe_seen = 0;
                    this->sg.probe_good = 0;
                    this->sg.probe_cycle_us = 0;
                    this->sg.probe_commit = 0;
                    this->sg.seen = 0;
                    this->sg.ema_cycle_us = 0;
                    this->sg.ema_commit = 0;
                } else {
                    // unconfirmed / failed probe: back off 256 -> 512
                    const int cap = std::max(512, probe_tokens_base());
                    this->sg.probe_tokens = std::min(cap, std::max(probe_tokens_base(), this->sg.probe_tokens * 2));
                }
            }
            if (this->sg.bypass) this->sg.plain_since_probe = 0;
        }
    }
    this->spec_prime_pending = false;
}

std::string inkling2_npu::Impl::spec_stats_line() const {
    if (this->sc.cycles == 0) return std::string();
    char buf[256];
    std::snprintf(buf, sizeof buf, "DFlash acceptance length: %.2f, hit rate: %.1f%%", (double)this->sc.accepted / this->sc.cycles,
                  100.0 * this->sc.accepted / std::max<uint64_t>(1, this->sc.drafted));
    std::string s(buf);
    if (this->sc.declines) s += ", " + std::to_string((unsigned long long)this->sc.declines) + " declined";
    if (this->sc.guard_skips) s += ", " + std::to_string((unsigned long long)this->sc.guard_skips) + " guard_skips";
    return s;
}

std::string inkling2_npu::Impl::spec_timing_block() const {
    const spec_counters& c = this->sc;
    if (c.cycles == 0) return std::string();
    const double cyc = (double)c.cycle_us;
    auto pct = [cyc](uint64_t v) { return cyc > 0 ? 100.0 * v / cyc : 0.0; };
    char buf[2048];
    int n = 0;
    n += std::snprintf(buf + n, sizeof buf - n, "    DFlash phase breakdown (%llu cycles, %llu tokens):\n", (unsigned long long)c.cycles,
                       (unsigned long long)c.tokens);
    if (c.prime_cycles)
        n += std::snprintf(buf + n, sizeof buf - n, "      Prime   (%llu prompts, %llu rows):    %9.1f ms  %8.3f ms/row   [charged to prefill]\n",
                           (unsigned long long)c.prime_cycles, (unsigned long long)c.prime_rows, c.prime_us / 1e3,
                           c.prime_rows ? c.prime_us / 1e3 / c.prime_rows : 0.0);
    n += std::snprintf(buf + n, sizeof buf - n, "      Extend  (%llu rows):                %9.1f ms  %5.1f%%  %8.2f ms/cycle\n",
                       (unsigned long long)c.extend_rows, c.extend_us / 1e3, pct(c.extend_us), c.extend_us / 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n, "      Draft   (%llu block passes, 5 layers): %9.1f ms  %5.1f%%  %8.2f ms/pass\n",
                       (unsigned long long)c.cycles, c.draft_us / 1e3, pct(c.draft_us), c.draft_us / 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n, "      Verify  (%llu x %d rows%s):          %9.1f ms  %5.1f%%  %8.2f ms/verify\n",
                       (unsigned long long)c.cycles, (int)VERIFY_ROWS,
                       c.host_verifies ? (", " + std::to_string((unsigned long long)c.host_verifies) + " on the host").c_str() : "",
                       c.verify_us / 1e3, pct(c.verify_us), c.verify_us / 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n, "      Commit  (accept + rollback):        %9.1f ms  %5.1f%%  %8.2f ms/cycle\n", c.commit_us / 1e3,
                       pct(c.commit_us), c.commit_us / 1e3 / c.cycles);
    n += std::snprintf(buf + n, sizeof buf - n, "      Cycle total:                        %9.1f ms  %8.1f ms/cycle  %.1f ms/token\n", cyc / 1e3,
                       cyc / 1e3 / c.cycles, c.tokens ? cyc / 1e3 / c.tokens : 0.0);
    n += std::snprintf(buf + n, sizeof buf - n, "      Drafts accepted per cycle (0..7):");
    for (int i = 0; i < VERIFY_ROWS; i++) n += std::snprintf(buf + n, sizeof buf - n, " %llu", (unsigned long long)c.hist[i]);
    if (c.restarts) n += std::snprintf(buf + n, sizeof buf - n, "; %llu cold restarts", (unsigned long long)c.restarts);
    n += std::snprintf(buf + n, sizeof buf - n, "\n      Guard: bypass %s, %llu skips, ema cycle %.1f ms, commit %.2f tok, plain %.1f ms/tok\n",
                       this->sg.bypass ? "on" : "off", (unsigned long long)c.guard_skips, this->sg.ema_cycle_us / 1e3,
                       this->sg.ema_commit, this->sg.ema_plain_us / 1e3);
    return std::string(buf);
}

bool inkling2_npu::supports_speculation() const {
    const Impl* d = this->_impl;
    const bool host_verify = std::getenv("INKLING2_DFLASH_HOST_VERIFY") != nullptr;
    return d->df != nullptr && !d->df_broken && !d->npu_faulted && (d->fused != nullptr || host_verify);
}

std::vector<int> inkling2_npu::speculate(int last_token, int max_draft) {
    Impl* d = this->_impl;
    std::vector<int> out;
    d->spec_logit_rows = 0;
    d->spec_last_prime_us = 0;
    d->verify_base = -1;
    d->compute.call([d, last_token, max_draft, &out] { d->speculate_cycle(last_token, max_draft, out); });
    return out;
}

uint64_t inkling2_npu::last_speculation_prime_us() const { return this->_impl->spec_last_prime_us; }

void inkling2_npu::set_stop_tokens(const std::vector<int>& ids) { this->_impl->stop_tokens = ids; }

void inkling2_npu::set_speculation_chooser(std::function<int(int, const float*, int)> chooser) {
    this->_impl->spec_chooser = std::move(chooser);
}

double inkling2_npu::mean_accepted_length() const {
    const Impl* d = this->_impl;
    return d->sc.cycles ? (double)d->sc.accepted / d->sc.cycles : 0.0;
}

double inkling2_npu::draft_hit_rate() const {
    const Impl* d = this->_impl;
    return d->sc.drafted ? (double)d->sc.accepted / d->sc.drafted : 0.0;
}

uint64_t inkling2_npu::speculation_cycles() const { return this->_impl->sc.cycles; }

std::string inkling2_npu::speculation_stats() const { return this->_impl->spec_stats_line(); }

void inkling2_npu::report_speculation_stats() const {
    const std::string line = this->_impl->spec_stats_line();
    if (!line.empty()) header_print("FLM", line);
}

std::string inkling2_npu::speculation_timing() const { return this->_impl->spec_timing_block(); }

double inkling2_npu::speculation_phase_fraction() const {
    const Impl::spec_counters& c = this->_impl->sc;
    return c.cycle_us ? (double)(c.extend_us + c.draft_us + c.verify_us + c.commit_us) / c.cycle_us : 0.0;
}

const float* inkling2_npu::last_speculation_logits(int& rows, int& vocab) const {
    const Impl* d = this->_impl;
    rows = d->spec_logit_rows;
    vocab = rows > 0 ? VOCAB_PAD : 0;
    return rows > 0 ? d->spec_logits.data() : nullptr;
}

void inkling2_npu::reset_speculation_stats() {
    Impl* d = this->_impl;
    d->sc = Impl::spec_counters{};   // not spec_prime_pending: live state, armed by the prefill before a reset
    d->sg = Impl::spec_guard_state{};
    d->a_mean = 0;
    d->a_seen = 0;
    d->a_warned = false;
}

bool inkling2_npu::last_verify_on_npu() const { return this->_impl->v8_active; }

bool inkling2_npu::decode_on_npu() const {
    const Impl* d = this->_impl;
    return d->fused != nullptr && !d->npu_faulted;
}

bool inkling2_npu::read_taps(int pos, int n, float* dst) {
    Impl* d = this->_impl;
    if (!d->taps.has(pos, n)) return false;
    for (int i = 0; i < n; i++)
        std::memcpy(dst + (size_t)i * NUM_TAPS * TAP_DIM, d->taps.row(pos + i), sizeof(float) * NUM_TAPS * TAP_DIM);
    return true;
}

buffer<bf16> inkling2_npu::forward(int ids) {
    Impl* d = this->_impl;
    d->verify_base = -1;
    double plain_us = 0;
    d->compute.call([d, ids, &plain_us] {
        const auto t0 = std::chrono::steady_clock::now();
        if (d->fused && !d->npu_faulted) d->decode_npu(ids);
        else d->model.run(&ids, 1, d->logits_f32.data());
        const auto t1 = std::chrono::steady_clock::now();
        plain_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        const int pos = (d->fused && d->on_device) ? d->fused->position() : d->model.position();
        d->check_guard_context(pos);
    });
    buffer<bf16> y = this->_impl->publish_logits();
    const int prev_plain = d->sg.plain_seen++;
    if (prev_plain == 0) {
        // the first real plain decode replaces the verify-time bootstrap estimate
        d->sg.ema_plain_us = plain_us;
    } else if (d->sg.ema_plain_us <= 0) {
        d->sg.ema_plain_us = plain_us;
    } else {
        d->sg.ema_plain_us += (plain_us - d->sg.ema_plain_us) / 8;
    }
    if (d->sg.bypass) d->sg.plain_since_probe++;
    return y;
}

bool inkling2_npu::has_vision_tower() const { return this->_impl->vision != nullptr; }

int inkling2_npu::image_tokens_for(int height, int width) const {
    return inkling2_vision::grid_for(height, width).tokens();
}

buffer<bf16> inkling2_npu::prefill(std::vector<int>& ids, void* payload) {
    const inkling2_payload_t* images = static_cast<const inkling2_payload_t*>(payload);
    if (images && images->num_images <= 0) images = nullptr;
    if (ids.empty()) {
        throw std::runtime_error("inkling2: empty prompt");
    }
    Impl* d = this->_impl;
    d->verify_base = -1;
    d->spec_prime_pending = true;
    // a new request gets a fresh HRX recovery budget
    d->hrx_recoveries = 0;
    d->sg.probe_tokens = Impl::probe_tokens_base();
    d->sg.probe_good = 0;
    try {
        d->compute.call([d, &ids, images] {
            // warm switches need the array to themselves from the first layer to the last (inkling2_launch.hpp);
            // acquire on the compute thread so a concurrent recover_npu() cannot invert the lock order
            inkling2_array_lock array(d->prefill && d->prefill->switched());
            if (d->npu_faulted) {
                // a new request: try to bring the NPU back with fresh contexts
                try {
                    d->reset_npu_state(false);
#if defined(FLM_USE_HRX)
                    const hrx::shutdown_status ss = hrx::Runtime::get().shutdown();
                    if (ss != hrx::shutdown_status::released && ss != hrx::shutdown_status::not_open)
                        header_print_r("FLM", std::string("inkling2: HRX Runtime::shutdown returned ") + hrx::shutdown_status_name(ss));
#endif
                    if (d->prefill) d->prefill->rebind_weights();
                    d->reset_npu_state(true);
                    d->npu_faulted = d->fused == nullptr;
                } catch (const std::exception& e) {
                    header_print_r("FLM", std::string("inkling2: NPU reinitialize failed (") + e.what() + ")");
                    d->reset_npu_state(false);
                    d->npu_faulted = true;
                }
            }
            d->sync_host();
            if (!images) {
                d->model.run(ids.data(), (int)ids.size(), d->logits_f32.data());
                return;
            }
            // the tower's rows replace the embeddings of the placeholder tokens (inside the array lock above)
            const std::vector<uint16_t> rows = d->encode_images(*images);
            d->model.run(ids.data(), (int)ids.size(), d->logits_f32.data(), rows.data(), (int)(rows.size() / D),
                         inkling2_npu::image_token_id);
        });
    } catch (...) {
        d->npu_faulted = true;
        throw;
    }
    return this->_impl->publish_logits();
}

void inkling2_npu::set_context_length(int L) {
    Impl* d = this->_impl;
    d->sg = Impl::spec_guard_state{};
    d->a_mean = 0;
    d->a_seen = 0;
    d->a_warned = false;
    if (L == 0) d->on_device = false;   // nothing of the device's tokens is kept
    d->sync_host();
    const int old_pos = d->model.position();
    if (L == 0) {
        d->model.reset();
        d->forget_drafter_context(0);
    } else {
        L = std::clamp(L, 0, d->MAX_L);
        if (L == 0) {
            d->model.reset();
            d->forget_drafter_context(0);
        } else {
            if (L < old_pos) {
                // rewind: the conv state and SWA rows beyond L (or overwritten by them) are stale
                std::vector<uint8_t> zero_fixed(model::fixed_bytes(), 0);
                d->model.load_fixed(reinterpret_cast<const u8*>(zero_fixed.data()), L);
            } else {
                d->model.set_position(L);
            }
            // the drafter's context and the taps hold the same tokens below L
            d->taps.truncate(L);
            d->df_limit = std::min(d->df_limit, L);
        }
    }
    d->check_guard_context(d->model.position());
}

void inkling2_npu::clear_context() {
    this->_impl->legacy_checkpoint.reset();
    this->set_context_length(0);
}

buffer<bf16> inkling2_npu::get_k_cache(int layer_idx, int idx) {
    this->_impl->sync_host();
    buffer<bf16> row(KVD);
    this->_impl->model.slot_row(layer_idx, idx, false, reinterpret_cast<u16*>(row.data()));
    return row;
}

buffer<bf16> inkling2_npu::get_v_cache(int layer_idx, int idx) {
    this->_impl->sync_host();
    buffer<bf16> row(KVD);
    this->_impl->model.slot_row(layer_idx, idx, true, reinterpret_cast<u16*>(row.data()));
    return row;
}

void inkling2_npu::update_max_length(uint32_t MAX_L) {
    Impl* d = this->_impl;
    const nlohmann::json& t = d->config.sub("text_config");
    const int model_max = cfg_get<int>(t, "model_max_length", 1 << 20);
    d->compute.call([d, MAX_L, model_max] {
        inkling2_array_lock array(d->prefill && d->prefill->switched());
        d->sync_host();
        if (inkling2_tq4::plane4()) {
            const int req = (int)std::min<uint32_t>(MAX_L, std::numeric_limits<int>::max());
            d->MAX_L = plane4_context_limit(req, true);
        } else {
            d->MAX_L = bf16_context_limit(
                (int)std::min<uint32_t>(MAX_L, std::numeric_limits<int>::max()), model_max, true);
        }
        d->model.set_max_length(d->MAX_L);
        // the device caches are sized for the context length
        d->make_fused();
        if (d->fused) d->npu_faulted = false;
    });
}

int inkling2_npu::get_current_context_length() {
    if (this->_impl->on_device) return this->_impl->fused->position();
    return this->_impl->model.position();
}

int inkling2_npu::checkpoint() {
    // the single legacy copy keeps no global K/V rows: its caller continues from the same cache
    if (!this->_impl->legacy_checkpoint) {
        this->_impl->legacy_checkpoint = this->_impl->new_state();
    }
    const int L = this->_impl->read_state(*this->_impl->legacy_checkpoint, std::numeric_limits<int>::max());
    this->_impl->taps.written_min = INT_MAX;   // restore() keeps the taps below L that are not rewritten from here on
    return L;
}

int inkling2_npu::restore() {
    if (!this->_impl->legacy_checkpoint) {
        return -1;
    }
    return this->_impl->write_state(*this->_impl->legacy_checkpoint, true);
}

std::unique_ptr<hybrid_engine_state> inkling2_npu::new_state() { return this->_impl->new_state(); }

int inkling2_npu::read_state(hybrid_engine_state& state, int kv_from) { return this->_impl->read_state(state, kv_from); }

int inkling2_npu::write_state(const hybrid_engine_state& state) { return this->_impl->write_state(state); }

int inkling2_npu::write_state_kv(const hybrid_engine_state& state) { return this->_impl->write_state_kv(state); }

extern "C" const flm_state_api* inkling2_npu_state_api(void* engine) { return hybrid_state_api<inkling2_npu>(engine); }
