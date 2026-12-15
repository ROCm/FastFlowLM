// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_loop.cpp
/// \brief Open-Channel v4 recurrent-depth sidecar loader & AVX-512 mixers for Qwen4-35B-A3B (`q4m`).
#include "qwen4_moe_loop.hpp"
#include "qwen4_moe_pool.hpp"
#include "qwen4_moe_q4nx_file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace q4m {
namespace {

inline float bf2f(u16 v) {
    const uint32_t u = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline u16 f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (u16)(u >> 16);
}

inline __m512 load_bf16x16_v(const u16* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}

inline float dot_f32_avx512(const float* a, const float* b, int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline float dot_f32_bf16_avx512(const float* a, const u16* b, int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), load_bf16x16_v(b + i), acc);
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) s += a[i] * bf2f(b[i]);
    return s;
}

inline float stream_rms(const float* x, int d, float eps) {
    return std::sqrt(dot_f32_avx512(x, x, d) / (float)d + eps);
}

/// Low-rank projection `delta[T][out_dim] = (x[T][in_dim] @ A_t[in_dim, rank]) @ B_t[rank, out_dim]`
/// where `A_rows` is pre-transposed `[rank][in_dim]` BF16 and `B_rows` is `[rank][out_dim]` BF16.
void lowrank_proj(const float* x, int T, int in_dim, int rank, int out_dim,
                  const u16* A_rows, const u16* B_rows, float* delta, std::vector<float>& lo_buf) {
    const size_t lo_n = (size_t)T * rank;
    if (lo_buf.size() < lo_n) lo_buf.resize(lo_n);
    float* const lo = lo_buf.data();

    auto proj_a = [&](int tr) {
        const int t = tr / rank;
        const int r = tr % rank;
        lo[tr] = dot_f32_bf16_avx512(x + (size_t)t * in_dim, A_rows + (size_t)r * in_dim, in_dim);
    };
    constexpr int CHUNK = 512;
    const int n_chunks = (out_dim + CHUNK - 1) / CHUNK;
    auto proj_b = [&](int tc) {
        const int t = tc / n_chunks;
        const int c = tc % n_chunks;
        const int j0 = c * CHUNK;
        const int j1 = std::min(out_dim, j0 + CHUNK);
        float* dst = delta + (size_t)t * out_dim;
        std::fill(dst + j0, dst + j1, 0.0f);
        const float* lt = lo + (size_t)t * rank;
        for (int r = 0; r < rank; ++r) {
            const float coeff = lt[r];
            if (coeff == 0.0f) continue;
            const __m512 cv = _mm512_set1_ps(coeff);
            const u16* br = B_rows + (size_t)r * out_dim;
            int j = j0;
            for (; j + 16 <= j1; j += 16) {
                _mm512_storeu_ps(dst + j, _mm512_fmadd_ps(cv, load_bf16x16_v(br + j), _mm512_loadu_ps(dst + j)));
            }
            for (; j < j1; ++j) dst[j] += coeff * bf2f(br[j]);
        }
    };

    if (T > 1) {
        // Prefill: use the engine's sleeping host_pool so OpenMP spinning never starves NPU driver threads.
        par_for((int64_t)T * rank, [&](int64_t tr) { proj_a((int)tr); });
        par_for((int64_t)T * n_chunks, [&](int64_t tc) { proj_b((int)tc); });
    } else {
        #pragma omp parallel for schedule(static) num_threads(4)
        for (int r = 0; r < rank; ++r) proj_a(r);
        #pragma omp parallel for schedule(static) num_threads(4)
        for (int c = 0; c < n_chunks; ++c) proj_b(c);
    }
}

std::string resolve_adapter_path(const std::string& model_dir, const std::string& env_adapter,
                                 const std::string& explicit_path) {
    auto pick_in_dir = [](const std::filesystem::path& dir) -> std::string {
        for (const char* name : {"looped.safetensors", "loop_adapter_mlx.safetensors"}) {
            const auto p = dir / name;
            if (std::filesystem::is_regular_file(p)) return p.string();
        }
        return {};
    };
    if (!env_adapter.empty()) {
        const std::filesystem::path p(env_adapter);
        if (std::filesystem::is_regular_file(p)) return p.string();
        if (std::filesystem::is_directory(p)) return pick_in_dir(p);
        std::fprintf(stderr, "qwen4_moe: FLM_QWEN4_LOOP_ADAPTER=%s not found; looping disabled\n", env_adapter.c_str());
        return {};
    }
    if (!explicit_path.empty()) {
        auto try_path = [&](const std::filesystem::path& p) -> std::string {
            if (std::filesystem::is_regular_file(p)) return p.string();
            if (std::filesystem::is_directory(p)) return pick_in_dir(p);
            return {};
        };
        const std::filesystem::path ep(explicit_path);
        if (auto p = try_path(ep); !p.empty()) return p;
        if (ep.is_relative() && !model_dir.empty()) {
            if (auto p = try_path(std::filesystem::path(model_dir) / ep); !p.empty()) return p;
        }
        std::fprintf(stderr, "qwen4_moe: loop_adapter=%s not found; looping disabled\n", explicit_path.c_str());
        return {};
    }
    const std::filesystem::path md(model_dir);
    if (auto p = pick_in_dir(md); !p.empty()) return p;
    if (auto p = pick_in_dir(md / "loop"); !p.empty()) return p;
    return {};
}

}  // namespace

struct loop_adapter::Impl {
    enum class s_hat_mode_t { rms_match, mul_ref_rms };
    enum class cd_rms_mode_t { per_stream, global, none };

    bool is_active = false;
    int core_start = 12;
    int core_end = 28;
    int num_passes = 1;
    int entry_rank = 128;
    int mixer_rank = 128;
    bool delta_rms_match = true;
    s_hat_mode_t s_hat_mode = s_hat_mode_t::rms_match;
    bool cd_ref_prev = false;  // false = "first", true = "prev"
    cd_rms_mode_t cd_rms_mode = cd_rms_mode_t::per_stream;
    float cd_omega = 0.0f;

    // Shared WorkspaceEntry weights (BF16 matrices -> 22.8 MiB total, half the bandwidth of FP32!)
    std::vector<float> norm_a_w;      // [HCD]
    std::vector<float> norm_s_w;      // [HCD]
    std::vector<u16> entry_a_rows;    // [entry_rank][2*HCD] (transposed from [2*HCD, entry_rank])
    std::vector<u16> entry_b_rows;    // [entry_rank][HCD]

    struct pass_entry_gates {
        std::vector<float> gs_tanh;   // [HCD]
        std::vector<float> gm_eff;    // [HCD] (already tanh-folded when delta_rms_match)
    };
    std::vector<pass_entry_gates> entry_gates;  // indexed by [pass_idx - 1]

    struct mixer_layer {
        bool present = false;
        std::vector<float> norm_w;    // [HCD]
        std::vector<u16> mix_a_rows;  // [mixer_rank][HCD] (transposed from [HCD, mixer_rank])
        std::vector<u16> mix_b_rows;  // [mixer_rank][HCD]
        struct pass_gates {
            std::vector<float> gamma_eff;       // [HCD]
            std::vector<float> one_plus_dkappa; // [HCD]
        };
        std::vector<pass_gates> gates;          // indexed by [pass_idx - 1]
    };
    std::array<mixer_layer, NL> mixers;

    // Reusable work buffers (grown lazily only when active; avoids per-call page faults during prefill)
    mutable std::vector<float> sc_cat;
    mutable std::vector<float> sc_shat;
    mutable std::vector<float> sc_rms;
    mutable std::vector<float> sc_delta;
    mutable std::vector<float> sc_lo;
    mutable std::vector<float> sc_u;
};

loop_adapter::loop_adapter() : p_(std::make_unique<Impl>()) {}
loop_adapter::~loop_adapter() = default;

bool loop_adapter::load(const std::string& model_dir, const std::string& explicit_path, int explicit_passes) {
    Impl& P = *p_;
    P = Impl{};

    int env_passes = -1;
    if (const char* ep = std::getenv("FLM_QWEN4_LOOP_PASSES"); ep && ep[0] != '\0') {
        env_passes = std::atoi(ep);
        if (env_passes <= 1) return false;
    }

    std::string env_adapter;
    if (const char* ea = std::getenv("FLM_QWEN4_LOOP_ADAPTER"); ea && ea[0] != '\0') {
        env_adapter = ea;
    }

    const bool opted_in = !env_adapter.empty() || env_passes > 1 || !explicit_path.empty() || explicit_passes > 1;
    if (!opted_in) return false;

    const std::string path = resolve_adapter_path(model_dir, env_adapter, explicit_path);
    if (path.empty()) return false;

    try {
        q4nx_file f;
        f.open(path);

        // Optional sibling JSON manifest (only read plain JSON values; never execute anything)
        const std::filesystem::path sp(path);
        const auto json_path = sp.parent_path() / (sp.stem().string() + ".json");
        int manifest_passes = 0;
        std::string s_hat_mode_str = "rms_match";
        if (std::filesystem::is_regular_file(json_path)) {
            std::ifstream jf(json_path);
            if (jf) {
                const auto j = nlohmann::json::parse(jf);
                P.core_start = j.value("core_start", 12);
                P.core_end = j.value("core_end", 28);
                P.delta_rms_match = j.value("delta_rms_match", true);
                P.cd_omega = j.value("loop_cd_omega", 0.0f);
                manifest_passes = j.value("num_passes", 0);

                s_hat_mode_str = j.value("s_hat_mode", std::string("rms_match"));
                if (s_hat_mode_str == "rms_match") {
                    P.s_hat_mode = Impl::s_hat_mode_t::rms_match;
                } else if (s_hat_mode_str == "mul_ref_rms") {
                    P.s_hat_mode = Impl::s_hat_mode_t::mul_ref_rms;
                } else {
                    throw std::runtime_error("unsupported s_hat_mode: " + s_hat_mode_str);
                }

                const std::string cd_ref_str = j.value("loop_cd_ref", std::string("first"));
                if (cd_ref_str == "first") {
                    P.cd_ref_prev = false;
                } else if (cd_ref_str == "prev") {
                    P.cd_ref_prev = true;
                } else {
                    throw std::runtime_error("unsupported loop_cd_ref: " + cd_ref_str);
                }

                const std::string cd_rms_str = j.value("loop_cd_rms_mode", std::string("per_stream"));
                if (cd_rms_str == "per_stream") {
                    P.cd_rms_mode = Impl::cd_rms_mode_t::per_stream;
                } else if (cd_rms_str == "global" || cd_rms_str == "joint") {
                    P.cd_rms_mode = Impl::cd_rms_mode_t::global;
                } else if (cd_rms_str == "none") {
                    P.cd_rms_mode = Impl::cd_rms_mode_t::none;
                } else {
                    throw std::runtime_error("unsupported loop_cd_rms_mode: " + cd_rms_str);
                }
            }
        }
        if (const char* eo = std::getenv("FLM_QWEN4_LOOP_CD_OMEGA"); eo && eo[0] != '\0') {
            char* end = nullptr;
            const float v = std::strtof(eo, &end);
            if (end != eo && std::isfinite(v)) P.cd_omega = v;
        }

        if (P.core_start < 0 || P.core_end > NL || P.core_start >= P.core_end) {
            throw std::runtime_error("invalid core_start/core_end range");
        }
        if (PLE_LAYER >= P.core_start) {
            throw std::runtime_error("PLE_LAYER must precede core_start");
        }

        // Helper to load [HC, D] or [HCD] F32 or BF16 vector into FP32 [HCD]
        auto load_vec_hcd = [&](const std::string& name) -> std::vector<float> {
            std::vector<float> out(HCD);
            if (!f.has(name)) throw std::runtime_error("missing tensor " + name);
            // Try F32 [HC, D] or [HCD], fallback to BF16 [HC, D] or [HCD]
            const auto try_f32 = [&](const std::vector<int64_t>& sh) -> bool {
                try {
                    const float* ptr = f.f32(name, sh);
                    std::memcpy(out.data(), ptr, HCD * sizeof(float));
                    return true;
                } catch (...) { return false; }
            };
            const auto try_bf16 = [&](const std::vector<int64_t>& sh) -> bool {
                try {
                    const u16* ptr = f.bf16(name, sh);
                    for (int i = 0; i < HCD; ++i) out[i] = bf2f(ptr[i]);
                    return true;
                } catch (...) { return false; }
            };
            if (try_f32({HC, D}) || try_f32({HCD}) || try_bf16({HC, D}) || try_bf16({HCD})) return out;
            throw std::runtime_error("unexpected dtype/shape for " + name);
        };

        // Zero-centered GroupedOnePlusRMSNorm weights store delta w in safetensors and apply (1 + w).
        auto load_norm_hcd = [&](const std::string& name) -> std::vector<float> {
            auto out = load_vec_hcd(name);
            for (float& v : out) v += 1.0f;
            return out;
        };

        // Helper to load [R, C] BF16 or F32 matrix (optionally transposed into [C][R] BF16)
        auto load_mat = [&](const std::string& name, int rows, int cols, bool transpose) -> std::vector<u16> {
            std::vector<u16> out((size_t)rows * cols);
            auto copy_from = [&](auto get_val) {
                if (transpose) {
                    for (int r = 0; r < rows; ++r)
                        for (int c = 0; c < cols; ++c)
                            out[(size_t)c * rows + r] = get_val((size_t)r * cols + c);
                } else {
                    for (size_t i = 0; i < (size_t)rows * cols; ++i) out[i] = get_val(i);
                }
            };
            try {
                const u16* p = f.bf16(name, {rows, cols});
                copy_from([p](size_t i) { return p[i]; });
                return out;
            } catch (...) {}
            const float* p = f.f32(name, {rows, cols});
            copy_from([p](size_t i) { return f2bf(p[i]); });
            return out;
        };

        // Detect rank from workspace_entry.entry_b_t [rank, HCD]
        int detected_rank = 0;
        for (int cand : {128, 64, 256, 32}) {
            bool ok = false;
            try { f.bf16("workspace_entry.entry_b_t", {cand, HCD}); ok = true; } catch (...) {}
            if (!ok) { try { f.f32("workspace_entry.entry_b_t", {cand, HCD}); ok = true; } catch (...) {} }
            if (ok) { detected_rank = cand; break; }
        }
        if (detected_rank <= 0) throw std::runtime_error("cannot infer workspace_entry rank");
        P.entry_rank = P.mixer_rank = detected_rank;

        // Count available pre-folded passes: pass.1, pass.2, ...
        int avail_extra = 0;
        while (f.has("pass." + std::to_string(avail_extra + 1) + ".workspace_entry.gs_tanh")) {
            avail_extra++;
        }
        if (avail_extra < 1) throw std::runtime_error("no pass.1.workspace_entry.gs_tanh found in sidecar");

        const int max_passes = avail_extra + 1;
        int want_passes = (env_passes > 1)
                              ? env_passes
                              : (explicit_passes > 1 ? explicit_passes : (manifest_passes > 1 ? manifest_passes : max_passes));
        P.num_passes = std::clamp(want_passes, 1, max_passes);
        if (P.num_passes <= 1) {
            P = Impl{};
            return false;
        }

        // Load shared workspace entry weights
        P.norm_a_w = load_norm_hcd("workspace_entry.norm_a.weight");
        P.norm_s_w = load_norm_hcd("workspace_entry.norm_s.weight");
        P.entry_a_rows = load_mat("workspace_entry.entry_a_t", 2 * HCD, P.entry_rank, true);
        P.entry_b_rows = load_mat("workspace_entry.entry_b_t", P.entry_rank, HCD, false);

        P.entry_gates.resize(P.num_passes - 1);
        for (int p = 1; p < P.num_passes; ++p) {
            const std::string pref = "pass." + std::to_string(p) + ".workspace_entry.";
            P.entry_gates[p - 1].gs_tanh = load_vec_hcd(pref + "gs_tanh");
            // Prefer v4 `gm_tanh` if present, else pre-folded `gm`
            const std::string gm_key = (P.delta_rms_match && f.has(pref + "gm_tanh")) ? (pref + "gm_tanh") : (pref + "gm");
            P.entry_gates[p - 1].gm_eff = load_vec_hcd(gm_key);
        }

        // Load cross-pass mixers for every layer in [core_start, core_end) that exists in the sidecar
        int n_mixers = 0;
        for (int il = P.core_start; il < P.core_end; ++il) {
            const std::string mp = "mixer." + std::to_string(il) + ".";
            if (!f.has(mp + "norm.weight")) continue;
            auto& M = P.mixers[il];
            M.present = true;
            M.norm_w = load_norm_hcd(mp + "norm.weight");
            M.mix_a_rows = load_mat(mp + "mix_a_t", HCD, P.mixer_rank, true);
            M.mix_b_rows = load_mat(mp + "mix_b_t", P.mixer_rank, HCD, false);
            M.gates.resize(P.num_passes - 1);
            for (int p = 1; p < P.num_passes; ++p) {
                const std::string pp = "pass." + std::to_string(p) + ".mixer." + std::to_string(il) + ".";
                const std::string g_key = (P.delta_rms_match && f.has(pp + "gamma_tanh")) ? (pp + "gamma_tanh") : (pp + "gamma");
                const std::string k_key = (P.delta_rms_match && f.has(pp + "one_plus_dkappa_tanh"))
                                              ? (pp + "one_plus_dkappa_tanh")
                                              : (pp + "one_plus_dkappa");
                M.gates[p - 1].gamma_eff = load_vec_hcd(g_key);
                M.gates[p - 1].one_plus_dkappa = load_vec_hcd(k_key);
            }
            n_mixers++;
        }

        P.is_active = true;
        std::fprintf(stderr,
                     "qwen4_moe: loaded Looped-Qwen4 sidecar (%s, T=%d passes, core=L%d..L%d, %d mixers, rank=%d, s_hat_mode=%s, delta_rms_match=%s, cd_omega=%.2f)\n",
                     path.c_str(), P.num_passes, P.core_start, P.core_end - 1, n_mixers, P.entry_rank,
                     s_hat_mode_str.c_str(), P.delta_rms_match ? "true" : "false", P.cd_omega);
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen4_moe: failed to load loop sidecar %s (%s); looping disabled\n", path.c_str(), e.what());
        P = Impl{};
        return false;
    }
}

bool loop_adapter::active() const { return p_->is_active && p_->num_passes > 1; }
int loop_adapter::num_passes() const { return p_->num_passes; }
int loop_adapter::core_start() const { return p_->core_start; }
int loop_adapter::core_end() const { return p_->core_end; }
bool loop_adapter::has_mixer(int layer_idx) const {
    return layer_idx >= 0 && layer_idx < NL && p_->mixers[layer_idx].present;
}
float loop_adapter::cd_omega() const { return p_->cd_omega; }
bool loop_adapter::cd_ref_is_prev() const { return p_->cd_ref_prev; }

void loop_adapter::workspace_entry(int pass_idx, const float* anchor, const float* s_prev, float* out, int T) const {
    if (T <= 0) return;
    const Impl& P = *p_;
    const auto& G = P.entry_gates.at(pass_idx - 1);

    const size_t n_hcd = (size_t)T * HCD;
    if (P.sc_cat.size() < 2 * n_hcd) P.sc_cat.resize(2 * n_hcd);
    if (P.sc_shat.size() < n_hcd) P.sc_shat.resize(n_hcd);
    if (P.sc_rms.size() < (size_t)T * HC) P.sc_rms.resize((size_t)T * HC);
    if (P.sc_delta.size() < n_hcd) P.sc_delta.resize(n_hcd);
    float* const cat = P.sc_cat.data();
    float* const s_hat = P.sc_shat.data();
    float* const rms_a_buf = P.sc_rms.data();
    float* const delta = P.sc_delta.data();

    par_for(T, [&](int64_t t64) {
        const int t = (int)t64;
        const float* at = anchor + (size_t)t * HCD;
        const float* st = s_prev + (size_t)t * HCD;
        float* ns = cat + (size_t)t * 2 * HCD;
        float* na = ns + HCD;
        float* sh = s_hat + (size_t)t * HCD;
        for (int h = 0; h < HC; ++h) {
            const float ra = stream_rms(at + h * D, D, EPS);
            const float rs = stream_rms(st + h * D, D, EPS);
            rms_a_buf[(size_t)t * HC + h] = ra;
            const float inv_ra = 1.0f / ra;
            const float inv_rs = 1.0f / rs;
            const float* wa = P.norm_a_w.data() + h * D;
            const float* ws = P.norm_s_w.data() + h * D;
            for (int d = 0; d < D; ++d) {
                ns[h * D + d] = st[h * D + d] * inv_rs * ws[d];
                na[h * D + d] = at[h * D + d] * inv_ra * wa[d];
            }
            if (P.s_hat_mode == Impl::s_hat_mode_t::rms_match) {
                const float scale_s = ra / stream_rms(ns + h * D, D, EPS);
                for (int d = 0; d < D; ++d) sh[h * D + d] = ns[h * D + d] * scale_s;
            } else {
                for (int d = 0; d < D; ++d) sh[h * D + d] = ns[h * D + d] * ra;
            }
        }
    }, T >= 4);

    lowrank_proj(cat, T, 2 * HCD, P.entry_rank, HCD,
                 P.entry_a_rows.data(), P.entry_b_rows.data(), delta, P.sc_lo);

    par_for(T, [&](int64_t t64) {
        const int t = (int)t64;
        const float* at = anchor + (size_t)t * HCD;
        const float* sh = s_hat + (size_t)t * HCD;
        const float* dt = delta + (size_t)t * HCD;
        float* ot = out + (size_t)t * HCD;
        for (int h = 0; h < HC; ++h) {
            const float scale = P.delta_rms_match
                                    ? (rms_a_buf[(size_t)t * HC + h] / stream_rms(dt + h * D, D, EPS))
                                    : 1.0f;
            const float* gs = G.gs_tanh.data() + h * D;
            const float* gm = G.gm_eff.data() + h * D;
            for (int d = 0; d < D; ++d) {
                const int idx = h * D + d;
                ot[idx] = at[idx] + gs[d] * (sh[idx] - at[idx]) + gm[d] * (dt[idx] * scale);
            }
        }
    }, T >= 4);
}

void loop_adapter::cross_pass_mix(int pass_idx, int layer_idx, float* x, const float* m_prev, int T) const {
    if (T <= 0) return;
    const Impl& P = *p_;
    if (layer_idx < 0 || layer_idx >= NL) return;
    const auto& M = P.mixers[layer_idx];
    if (!M.present) return;
    const auto& G = M.gates.at(pass_idx - 1);

    const size_t n_hcd = (size_t)T * HCD;
    if (P.sc_u.size() < n_hcd) P.sc_u.resize(n_hcd);
    if (P.sc_delta.size() < n_hcd) P.sc_delta.resize(n_hcd);
    float* const u = P.sc_u.data();
    float* const delta = P.sc_delta.data();

    par_for(T, [&](int64_t t64) {
        const int t = (int)t64;
        const float* mt = m_prev + (size_t)t * HCD;
        float* ut = u + (size_t)t * HCD;
        for (int h = 0; h < HC; ++h) {
            const float inv_rm = 1.0f / stream_rms(mt + h * D, D, EPS);
            const float* nw = M.norm_w.data() + h * D;
            for (int d = 0; d < D; ++d) ut[h * D + d] = mt[h * D + d] * inv_rm * nw[d];
        }
    }, T >= 4);

    lowrank_proj(u, T, HCD, P.mixer_rank, HCD,
                 M.mix_a_rows.data(), M.mix_b_rows.data(), delta, P.sc_lo);

    par_for(T, [&](int64_t t64) {
        const int t = (int)t64;
        float* xt = x + (size_t)t * HCD;
        const float* dt = delta + (size_t)t * HCD;
        for (int h = 0; h < HC; ++h) {
            const float scale = P.delta_rms_match
                                    ? (stream_rms(xt + h * D, D, EPS) / stream_rms(dt + h * D, D, EPS))
                                    : 1.0f;
            const float* g = G.gamma_eff.data() + h * D;
            const float* k = G.one_plus_dkappa.data() + h * D;
            for (int d = 0; d < D; ++d) {
                const int idx = h * D + d;
                xt[idx] = k[d] * xt[idx] + g[d] * (dt[idx] * scale);
            }
        }
    }, T >= 4);
}

void loop_adapter::apply_loop_cd(float* m_prev, const float* m_ref, int T) const {
    const Impl& P = *p_;
    const float w = P.cd_omega;
    if (T <= 0 || w == 0.0f) return;
    par_for(T, [&](int64_t t64) {
        const int t = (int)t64;
        float* mp = m_prev + (size_t)t * HCD;
        const float* mr = m_ref + (size_t)t * HCD;
        if (P.cd_rms_mode == Impl::cd_rms_mode_t::per_stream) {
            for (int h = 0; h < HC; ++h) {
                float* mph = mp + h * D;
                const float* mrh = mr + h * D;
                const float rms_before = stream_rms(mph, D, EPS);
                for (int d = 0; d < D; ++d) mph[d] = mph[d] + w * (mph[d] - mrh[d]);
                const float rms_after = stream_rms(mph, D, EPS);
                const float sc = rms_before / rms_after;
                for (int d = 0; d < D; ++d) mph[d] *= sc;
            }
        } else if (P.cd_rms_mode == Impl::cd_rms_mode_t::global) {
            const float rms_before = stream_rms(mp, HCD, EPS);
            for (int i = 0; i < HCD; ++i) mp[i] = mp[i] + w * (mp[i] - mr[i]);
            const float rms_after = stream_rms(mp, HCD, EPS);
            const float sc = rms_before / rms_after;
            for (int i = 0; i < HCD; ++i) mp[i] *= sc;
        } else {
            for (int i = 0; i < HCD; ++i) mp[i] = mp[i] + w * (mp[i] - mr[i]);
        }
    }, T >= 4);
}

}  // namespace q4m
