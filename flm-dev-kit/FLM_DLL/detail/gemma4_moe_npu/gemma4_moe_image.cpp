// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "gemma4_moe_image.hpp"

#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include "utils/utils.hpp"
#include "gemma4_moe_vision_helper.hpp"
#include "gemma4_moe_vision_mm_seq.hpp"
#include "gemma4_moe_vision_rope.hpp"
#include "gemma4_moe_vision_seq_gen.hpp"

namespace gemma4_moe_vision {

namespace {
using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

int round_up(int x, int m) { return (x + m - 1) / m * m; }

/// FLM_GEMMA4_MOE_NO_VISION_CACHE=1: rebuild every command sequence on every encode (debug)
const bool kNoVisionCache = [] {
    const char* e = std::getenv("FLM_GEMMA4_MOE_NO_VISION_CACHE");
    return e && e[0] == '1';
}();

/// FLM_GEMMA4_MOE_VISION_NPU_GELU=1: GELU in the gate matmul on the NPU (less precise) instead of on the host in fp32,
/// fused with the up product
const bool kNpuGelu = [] {
    const char* e = std::getenv("FLM_GEMMA4_MOE_VISION_NPU_GELU");
    return e && e[0] == '1';
}();

/// FLM_GEMMA4_MOE_VISION_DEBUG_DIR=<dir>: dump the intermediate activations as bf16 [rows][cols] files (debug)
const char* kDebugDir = std::getenv("FLM_GEMMA4_MOE_VISION_DEBUG_DIR");
/// FLM_GEMMA4_MOE_VISION_DEBUG_LAYER=<l>: the layer whose intermediates are dumped (default 0)
const int kDebugLayer = [] {
    const char* e = std::getenv("FLM_GEMMA4_MOE_VISION_DEBUG_LAYER");
    return e ? std::atoi(e) : 0;
}();

std::vector<std::pair<std::string, std::vector<bf16>>> g_snaps;

void debug_flush() {
    for (auto& [name, v] : g_snaps) {
        FILE* f = std::fopen((std::string(kDebugDir) + "/" + name + ".bf16").c_str(), "wb");
        if (f == nullptr) continue;
        std::fwrite(v.data(), sizeof(bf16), v.size(), f);
        std::fclose(f);
    }
    g_snaps.clear();
}

void debug_dump(const std::string& name, const bf16* p, size_t rows, size_t cols, size_t stride) {
    if (kDebugDir == nullptr || kDebugDir[0] == '\0') return;
    if (kDebugLayer == -2) {
        std::vector<bf16> v(rows * cols);
        for (size_t r = 0; r < rows; r++) std::memcpy(v.data() + r * cols, p + r * stride, cols * sizeof(bf16));
        g_snaps.emplace_back(name, std::move(v));
        return;
    }
    FILE* f = std::fopen((std::string(kDebugDir) + "/" + name + ".bf16").c_str(), "wb");
    if (f == nullptr) return;
    for (size_t r = 0; r < rows; r++) std::fwrite(p + r * stride, sizeof(bf16), cols, f);
    std::fclose(f);
}

void debug_dump(const std::string& name, const float* p, size_t rows, size_t cols, size_t stride) {
    if (kDebugDir == nullptr || kDebugDir[0] == '\0') return;
    std::vector<bf16> tmp(rows * cols);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) tmp[r * cols + c] = bf16(p[r * stride + c]);
    }
    debug_dump(name, tmp.data(), rows, cols, cols);
}

/// \brief byte size of a tensor, or throw if it is missing
size_t tensor_bytes(SafeTensors& st, const std::string& name) {
    if (!st.has_tensor(name)) throw std::runtime_error("gemma4_moe vision weight missing: " + name);
    return st.get_tensor_metadata(name).byte_size;
}

/// \brief load a bf16 tensor of exactly `elems` values into a new BO of `app`
buffer<bf16> load_bo(SafeTensors& st, npu_app& app, const std::string& name, size_t elems) {
    const size_t bytes = tensor_bytes(st, name);
    if (bytes != elems * sizeof(bf16)) {
        throw std::runtime_error("gemma4_moe vision weight " + name + ": " + std::to_string(bytes) + " bytes, expected "
                                 + std::to_string(elems * sizeof(bf16)));
    }
    buffer<bf16> b = app.create_bo_buffer<bf16>(elems);
    st.load_weights(b, name);
    b.sync_to_device();
    return b;
}

/// \brief load a small bf16 tensor of exactly `elems` values into host memory
std::vector<bf16> load_host(SafeTensors& st, const std::string& name, size_t elems) {
    const size_t bytes = tensor_bytes(st, name);
    if (bytes != elems * sizeof(bf16)) {
        throw std::runtime_error("gemma4_moe vision weight " + name + ": " + std::to_string(bytes) + " bytes, expected "
                                 + std::to_string(elems * sizeof(bf16)));
    }
    buffer<bf16> tmp;
    st.load_weights(tmp, name);
    return std::vector<bf16>(tmp.data(), tmp.data() + elems);
}
}  // namespace

Gemma4Moe_ImageEncoder::Gemma4Moe_ImageEncoder(const LM_Config& config, npu_xclbin_manager* npu)
    : config(config), npu(npu) {
    const nlohmann::json& vc = config.sub("vision_config");
    H = (int)vc.value("GEMMA4E_VISION_HIDDEN_SIZE", 0u);
    I = (int)vc.value("GEMMA4E_VISION_INTERMEDIATE_SIZE", 0u);
    DH = (int)vc.value("GEMMA4E_VISION_HEAD_DIM", 0u);
    NH = (int)vc.value("GEMMA4E_VISION_NUM_ATTENTION_HEADS", 0u);
    NL = (int)vc.value("GEMMA4E_VISION_NUM_HIDDEN_LAYERS", 0u);
    PS = (int)vc.value("GEMMA4E_VISION_PATCH_SIZE", 0u);
    POOL = (int)vc.value("GEMMA4E_POOLING_KERNEL_SIZE", 0u);
    POS = (int)vc.value("GEMMA4E_POSITION_EMBEDDING_SIZE", 0u);
    OUT_D = (int)vc.value("GEMMA4E_VISION_IMAGE_OUTPUT_SIZE", 0u);
    theta = vc.value("GEMMA4E_ROPE_THETA", 100.0f);
    standardize = vc.value("GEMMA4E_VISION_STANDARDIZE", true);
    if (H <= 0 || I <= 0 || DH <= 0 || NH <= 0 || NL <= 0 || PS <= 0 || POOL <= 0 || POS <= 0 || OUT_D <= 0
        || NH * DH != H || DH > 256 || DH % 4 != 0) {
        throw std::runtime_error("gemma4_moe vision_config: missing or inconsistent GEMMA4E_VISION_* keys");
    }
    if (vc.value("GEMMA4E_VISION_CLIPPED_LINEARS", false)) {
        throw std::runtime_error("gemma4_moe vision: clipped linears are not supported");
    }
    tile_M = vc.value("VISION_MM_TILE_M", 128u);
    tile_K = vc.value("VISION_MM_TILE_K", 256u);
    tile_N = vc.value("VISION_MM_TILE_N", 64u);
    eps = vc.value("rms_norm_eps", 1e-6f);
    if (tile_K % tile_N != 0 || OUT_D % (int)tile_K != 0) {
        throw std::runtime_error("gemma4_moe vision: tile / output size mismatch");
    }
    seq_pad_mm = MM_ROW_SIZE * tile_M;
    Hp = round_up(H, (int)tile_K);
    Ip = round_up(I, (int)tile_K);
    PATCH_DIM = 3 * PS * PS;
    PATCH_PAD = round_up(PATCH_DIM, (int)tile_K);

    const std::string dir = utils::path_join(config.exec_path, "xclbins", config.model_name);
    fla = npu->register_xclbin(utils::path_join(dir, "vision_attn.xclbin"));
    proj = npu->register_xclbin(utils::path_join(dir, "vision_mm.xclbin"));
    proj_hp = npu->register_xclbin(utils::path_join(dir, "vision_mm_high_precision.xclbin"));
    attn_app = fla->create_app();
    patch_app = proj_hp->create_app();
    const char* hp_env = std::getenv("FLM_GEMMA4_MOE_VISION_MM");
    const int hp = hp_env ? std::atoi(hp_env) : 0;
    auto pick = [&](int bit) { return (hp >> bit) & 1 ? proj_hp : proj; };
    hh_app = pick(0)->create_app();
    gate_app = pick(1)->create_app();
    up_app = pick(2)->create_app();
    down_app = pick(3)->create_app();
    out_app = pick(4)->create_app();

    for (auto* v : {&wq, &wk, &wv, &wo, &wgate, &wup, &wdown}) v->resize(NL);
    for (auto* v : {&q_norm, &k_norm, &norm1, &norm2, &post_attn_norm, &post_ffn_norm}) v->resize(NL);
}

Gemma4Moe_ImageEncoder::~Gemma4Moe_ImageEncoder() {}

void Gemma4Moe_ImageEncoder::init_weights(SafeTensors& st) {
    const std::string P = "model.vision.";
    patch_w = load_bo(st, patch_app, P + "patch_embd.weight", (size_t)Hp * PATCH_PAD);
    out_w = load_bo(st, out_app, P + "embedding_projection.weight", (size_t)Hp * OUT_D);
    for (int l = 0; l < NL; l++) {
        const std::string L = P + std::to_string(l) + ".";
        wq[l] = load_bo(st, hh_app, L + "vision_attn.q_proj.weight", (size_t)Hp * Hp);
        wk[l] = load_bo(st, hh_app, L + "vision_attn.k_proj.weight", (size_t)Hp * Hp);
        wv[l] = load_bo(st, hh_app, L + "vision_attn.v_proj.weight", (size_t)Hp * Hp);
        wo[l] = load_bo(st, hh_app, L + "vision_attn.out_proj.weight", (size_t)Hp * Hp);
        wgate[l] = load_bo(st, gate_app, L + "ffn.gate_proj.weight", (size_t)Hp * Ip);
        wup[l] = load_bo(st, up_app, L + "ffn.up_proj.weight", (size_t)Hp * Ip);
        wdown[l] = load_bo(st, down_app, L + "ffn.down_proj.weight", (size_t)Ip * Hp);
        q_norm[l] = load_host(st, L + "vision_attn.q_norm.weight", DH);
        k_norm[l] = load_host(st, L + "vision_attn.k_norm.weight", DH);
        norm1[l] = load_host(st, L + "norm1.weight", H);
        norm2[l] = load_host(st, L + "norm2.weight", H);
        post_attn_norm[l] = load_host(st, L + "post_attn_norm.weight", H);
        post_ffn_norm[l] = load_host(st, L + "ffn_post_norm.weight", H);
    }
    if (standardize) {
        std::vector<bf16> b = load_host(st, P + "std_bias", H);
        std::vector<bf16> s = load_host(st, P + "std_scale", H);
        std_bias.resize(H);
        std_scale.resize(H);
        for (int d = 0; d < H; d++) {
            std_bias[d] = (float)b[d];
            std_scale[d] = (float)s[d];
        }
    }

    // The position table is packed like the linears: each half [N = Hp, K = POS] as
    // [Hp / 64][POS / 256][64 * 256] with (n, k) innermost. Untile it to [2][POS][Hp] rows.
    {
        const std::string name = P + "patch_embedder.position_embedding_table";
        const size_t half = (size_t)Hp * POS;
        std::vector<bf16> packed = load_host(st, name, 2 * half);
        if (POS % 256 != 0 || Hp % 64 != 0) throw std::runtime_error("gemma4_moe vision: position table tiling");
        pos_table.assign(2 * half, bf16(0.0f));
        const int KB = POS / 256;
        #pragma omp parallel for num_threads(8) schedule(static)
        for (int pos = 0; pos < POS; pos++) {
            for (int s = 0; s < 2; s++) {
                const bf16* src = packed.data() + s * half;
                bf16* dst = pos_table.data() + s * half + (size_t)pos * Hp;
                for (int h = 0; h < H; h++) {
                    dst[h] = src[((size_t)(h / 64) * KB + pos / 256) * 16384 + (size_t)(h % 64) * 256 + pos % 256];
                }
            }
        }
    }
}

void Gemma4Moe_ImageEncoder::_alloc(int seq_pad) {
    if (seq_pad == alloc_pad_) return;
    const size_t rows = (size_t)seq_pad;
    auto mk = [&](npu_app& app, size_t n) {
        buffer<bf16> b = app.create_bo_buffer<bf16>(n);
        b.memset(bf16(0.0f));  // the padding rows / columns must be finite (B10)
        b.sync_to_device();
        return b;
    };
    patch_in = mk(patch_app, rows * PATCH_PAD);
    patch_out = mk(patch_app, rows * Hp);
    xn = mk(hh_app, rows * Hp);
    q = mk(hh_app, rows * Hp);
    k = mk(hh_app, rows * Hp);
    v = mk(hh_app, rows * Hp);
    attn_o = mk(attn_app, rows * Hp);
    o_out = mk(hh_app, rows * Hp);
    gate_out = mk(gate_app, rows * Ip);
    up_out = mk(up_app, rows * Ip);
    down_out = mk(down_app, rows * Hp);
    hidden.assign(rows * Hp, 0.0f);
    scratch.assign(rows * Hp, bf16(0.0f));
    alloc_pad_ = seq_pad;
}

void Gemma4Moe_ImageEncoder::_build_sequences(int seq_pad, const std::vector<int>& seq_len_per_image) {
    if (kNoVisionCache || seq_built_ != seq_pad) {
        auto mm = [&](npu_app& app, uint32_t K, uint32_t N, int mode) {
            generate_mm_sequence<bf16, bf16>(*app.seq(), seq_pad, K, N, tile_M, tile_K, tile_N, 8, 8, 8, rtp_address,
                                             rtp_sync_lock_id, MM_ROW_SIZE, MM_COL_SIZE, 0, 0, 0,
                                             /*IS_B_ROW_MAJOR*/ false, /*ENABLE_AXI4*/ true, true,
                                             /*ADD_BIAS*/ false, mode, /*OUTPUT_CLAMP*/ 0, -1e4f, 1e6f,
                                             /*REORDER*/ false, DH);
        };
        mm(patch_app, PATCH_PAD, Hp, 0);
        mm(hh_app, Hp, Hp, 0);
        mm(gate_app, Hp, Ip, kNpuGelu ? 1 : 0);  // 1: GELU (tanh) on the output
        mm(up_app, Hp, Ip, 0);
        mm(down_app, Ip, Hp, 0);
        seq_built_ = seq_pad;
    }
    if (kNoVisionCache || attn_built_ != seq_len_per_image) {
        std::vector<int> lens = seq_len_per_image;
        gen_mha_vision_attention(attn_app.seq(), lens, att_L_pad, att_S_pad, att_cols, att_rows, att_cu_mode,
                                 att_LQ_per_CT, att_LK_per_CT, att_LQ_internal, att_LK_internal, false, H, Hp, DH, NH);
        attn_built_ = seq_len_per_image;
    }
}

void Gemma4Moe_ImageEncoder::_layer(int l, int seq_len, int seq_pad, const float* cos, const float* sin) {
    (void)seq_pad;
    const size_t n_h = (size_t)seq_len * Hp;
    const bool dbg = (l == kDebugLayer) || kDebugLayer == -2;
    const std::string pre = kDebugLayer == -2 ? "s" + std::to_string(l) + "_" : std::string("l0_");
    auto wait = [&](auto& run, const char* what) {
        const auto t = clk::now();
        flm::npu::wait_for_completion(run, what);
        times_.npu_wait += ms_since(t);
    };

    // attention block
    simd_rms_norm(hidden.data(), norm1[l].data(), xn.data(), seq_len, H, Hp, eps);
    xn.sync_to_device();
    auto q_run = hh_app.create_run(xn, wq[l], q);
    q_run.start();
    wait(q_run, "gemma4_moe vision q_proj");
    auto k_run = hh_app.create_run(xn, wk[l], k);
    k_run.start();
    q.sync_from_device();
    head_norm_rope(q.data(), q_norm[l].data(), cos, sin, seq_len, NH, DH, Hp, eps);
    q.sync_to_device();
    if (dbg) debug_dump(pre + "xn", xn.data(), seq_len, H, Hp);
    if (dbg) debug_dump(pre + "q", q.data(), seq_len, H, Hp);
    wait(k_run, "gemma4_moe vision k_proj");
    auto v_run = hh_app.create_run(xn, wv[l], v);
    v_run.start();
    k.sync_from_device();
    head_norm_rope(k.data(), k_norm[l].data(), cos, sin, seq_len, NH, DH, Hp, eps);
    k.sync_to_device();
    if (dbg) debug_dump(pre + "k", k.data(), seq_len, H, Hp);
    wait(v_run, "gemma4_moe vision v_proj");
    v.sync_from_device();
    head_norm_rope(v.data(), nullptr, nullptr, nullptr, seq_len, NH, DH, Hp, eps);
    v.sync_to_device();
    if (dbg) debug_dump(pre + "v", v.data(), seq_len, H, Hp);
    auto a_run = attn_app.create_run(attn_o, q, k, v);
    a_run.start();
    wait(a_run, "gemma4_moe vision attention");
    auto o_run = hh_app.create_run(attn_o, wo[l], o_out);
    o_run.start();
    wait(o_run, "gemma4_moe vision o_proj");
    o_out.sync_from_device();
    if (dbg) {
        attn_o.sync_from_device();
        debug_dump(pre + "attn", attn_o.data(), seq_len, H, Hp);
        debug_dump(pre + "o", o_out.data(), seq_len, H, Hp);
    }
    simd_rms_norm(o_out.data(), post_attn_norm[l].data(), scratch.data(), seq_len, H, Hp, eps);
    simd_accumulate(scratch.data(), hidden.data(), n_h);
    if (dbg) debug_dump(pre + "h_attn", hidden.data(), seq_len, H, Hp);

    // MLP block: down(gelu(gate(x)) * up(x))
    simd_rms_norm(hidden.data(), norm2[l].data(), xn.data(), seq_len, H, Hp, eps);
    xn.sync_to_device();
    if (dbg) debug_dump(pre + "xn2", xn.data(), seq_len, H, Hp);
    auto g_run = gate_app.create_run(xn, wgate[l], gate_out);
    g_run.start();
    wait(g_run, "gemma4_moe vision gate_proj");
    auto u_run = up_app.create_run(xn, wup[l], up_out);
    u_run.start();
    gate_out.sync_from_device();
    wait(u_run, "gemma4_moe vision up_proj");
    up_out.sync_from_device();
    if (dbg) {
        debug_dump(pre + "gate", gate_out.data(), seq_len, I, Ip);
        debug_dump(pre + "up", up_out.data(), seq_len, I, Ip);
    }
    if (kNpuGelu) {
        simd_mul(gate_out.data(), up_out.data(), gate_out.data(), (size_t)seq_len * Ip);
    } else {
        simd_gelu_mul(gate_out.data(), up_out.data(), gate_out.data(), (size_t)seq_len * Ip);
    }
    gate_out.sync_to_device();
    auto d_run = down_app.create_run(gate_out, wdown[l], down_out);
    d_run.start();
    wait(d_run, "gemma4_moe vision down_proj");
    down_out.sync_from_device();
    if (dbg) debug_dump(pre + "down", down_out.data(), seq_len, H, Hp);
    simd_rms_norm(down_out.data(), post_ffn_norm[l].data(), scratch.data(), seq_len, H, Hp, eps);
    simd_accumulate(scratch.data(), hidden.data(), n_h);
    debug_dump("layer_" + std::to_string(l), hidden.data(), seq_len, H, Hp);
}

std::vector<bf16> Gemma4Moe_ImageEncoder::encode(const gemma4e_image_payload_t& p) {
    times_ = encode_times();
    const auto t_start = clk::now();
    const int n_img = (int)p.num_images;
    if (n_img <= 0) return {};
    if ((int)p.valid_patch_size_per_image.size() < n_img || (int)p.pixel_values.size() < n_img
        || (int)p.image_grid_pairs_per_image.size() < n_img || (int)p.num_soft_tokens_per_image.size() < n_img) {
        throw std::runtime_error("gemma4_moe image payload: per-image arrays shorter than num_images");
    }

    std::vector<int> seq_len_per_image, start;
    int seq_len = 0;
    int tokens = 0;
    for (int i = 0; i < n_img; i++) {
        const int n = (int)p.valid_patch_size_per_image[i];
        const int soft = (int)p.num_soft_tokens_per_image[i];
        if (n <= 0 || soft <= 0 || n != soft * POOL * POOL) {
            throw std::runtime_error("gemma4_moe image " + std::to_string(i) + ": " + std::to_string(n) + " patches for "
                                     + std::to_string(soft) + " soft tokens (pool " + std::to_string(POOL) + ")");
        }
        if (i < (int)p.image_patch__element_per_patch.size() && p.image_patch__element_per_patch[i].second != PATCH_DIM) {
            throw std::runtime_error("gemma4_moe image " + std::to_string(i) + ": "
                                     + std::to_string(p.image_patch__element_per_patch[i].second)
                                     + " values per patch, expected " + std::to_string(PATCH_DIM));
        }
        if (p.pixel_values[i].size() < (size_t)n * PATCH_DIM || p.image_grid_pairs_per_image[i].size() < (size_t)2 * n) {
            throw std::runtime_error("gemma4_moe image " + std::to_string(i) + ": pixel / position arrays too short");
        }
        const std::vector<int>& g = p.image_grid_pairs_per_image[i];
        for (int t = 0; t < n; t++) {
            if (g[2 * t] < 0 || g[2 * t + 1] < 0 || g[2 * t] >= POS || g[2 * t + 1] >= POS) {
                throw std::runtime_error("gemma4_moe image " + std::to_string(i) + ": patch " + std::to_string(t)
                                         + " has no valid position");
            }
        }
        seq_len_per_image.push_back(n);
        start.push_back(seq_len);
        seq_len += n;
        tokens += soft;
    }
    // the attention pads each image to its own 512 block; the last image's padding must fit
    const int last = seq_len_per_image.back();
    int seq_pad = round_up(last, att_L_pad) - last + seq_len;
    seq_pad = round_up(seq_pad, (int)seq_pad_mm);

    _alloc(seq_pad);
    _build_sequences(seq_pad, seq_len_per_image);

    // patch embedding input: 2 * (p - 0.5), padding rows 0
    std::memset(patch_in.data() + (size_t)seq_len * PATCH_PAD, 0, (size_t)(seq_pad - seq_len) * PATCH_PAD * sizeof(bf16));
    std::memset(xn.data() + (size_t)seq_len * Hp, 0, (size_t)(seq_pad - seq_len) * Hp * sizeof(bf16));
    xn.sync_to_device();
    for (int i = 0; i < n_img; i++) {
        const bf16* src = p.pixel_values[i].data();
        bf16* dst = patch_in.data() + (size_t)start[i] * PATCH_PAD;
        const int n = seq_len_per_image[i];
        #pragma omp parallel for num_threads(8) schedule(static)
        for (int t = 0; t < n; t++) {
            for (int d = 0; d < PATCH_DIM; d++) {
                dst[(size_t)t * PATCH_PAD + d] = bf16(2.0f * ((float)src[(size_t)t * PATCH_DIM + d] - 0.5f));
            }
        }
    }
    patch_in.sync_to_device();
    std::vector<float> cos, sin;
    rope_tables(p.image_grid_pairs_per_image, seq_len_per_image, start, seq_pad, DH, theta, cos, sin);
    times_.prep = ms_since(t_start);

    auto t = clk::now();
    patch_app(patch_in, patch_w, patch_out);
    patch_out.sync_from_device();
    // hidden = patch + (pos_x + pos_y), the two position rows summed and rounded first as in HF
    std::fill(hidden.begin(), hidden.end(), 0.0f);
    {
        const bf16* tab_x = pos_table.data();
        const bf16* tab_y = pos_table.data() + (size_t)POS * Hp;
        for (int i = 0; i < n_img; i++) {
            const std::vector<int>& g = p.image_grid_pairs_per_image[i];
            const int n = seq_len_per_image[i];
            #pragma omp parallel for num_threads(8) schedule(static)
            for (int r = 0; r < n; r++) {
                const bf16* px = tab_x + (size_t)g[2 * r] * Hp;
                const bf16* py = tab_y + (size_t)g[2 * r + 1] * Hp;
                const size_t row = (size_t)(start[i] + r) * Hp;
                const bf16* pe = patch_out.data() + row;
                float* dst = hidden.data() + row;
                for (int d = 0; d < H; d++) {
                    const float pos = (float)bf16((float)px[d] + (float)py[d]);
                    dst[d] = (float)pe[d] + pos;
                }
            }
        }
    }
    times_.patch = ms_since(t);
    debug_dump("patch", patch_out.data(), seq_len, H, Hp);
    debug_dump("embed", hidden.data(), seq_len, H, Hp);

    t = clk::now();
    for (int l = 0; l < NL; l++) _layer(l, seq_len, seq_pad, cos.data(), sin.data());
    times_.layers = ms_since(t);

    // pooling: average the POOL x POOL patches of each soft token (fp32, rounded to bf16), then
    // * sqrt(H) and the standardization in fp32 (Gemma4VisionPooler + Gemma4VisionModel)
    t = clk::now();
    const int tok_pad = round_up(tokens, (int)seq_pad_mm);
    if (out_alloc_pad_ != tok_pad) {
        out_in = out_app.create_bo_buffer<bf16>((size_t)tok_pad * Hp);
        out_out = out_app.create_bo_buffer<bf16>((size_t)tok_pad * OUT_D);
        out_alloc_pad_ = tok_pad;
    }
    out_in.memset(bf16(0.0f));
    std::vector<bf16> pooled((size_t)tokens * Hp, bf16(0.0f));
    const float root_h = std::sqrt((float)H);
    const float inv_k2 = 1.0f / (float)(POOL * POOL);
    for (int i = 0, tok0 = 0; i < n_img; i++) {
        const std::vector<int>& g = p.image_grid_pairs_per_image[i];
        const int n = seq_len_per_image[i];
        const int soft = (int)p.num_soft_tokens_per_image[i];
        int max_x = 0;
        for (int r = 0; r < n; r++) max_x = std::max(max_x, g[2 * r] + 1);
        std::vector<int> idx(n);
        for (int r = 0; r < n; r++) {
            idx[r] = g[2 * r] / POOL + (max_x / POOL) * (g[2 * r + 1] / POOL);
            if (idx[r] < 0 || idx[r] >= soft) {
                throw std::runtime_error("gemma4_moe image " + std::to_string(i) + ": patch grid does not pool to "
                                         + std::to_string(soft) + " soft tokens");
            }
        }
        std::vector<float> acc((size_t)soft * H, 0.0f);
        for (int r = 0; r < n; r++) {
            const float* src = hidden.data() + (size_t)(start[i] + r) * Hp;
            float* dst = acc.data() + (size_t)idx[r] * H;
            for (int d = 0; d < H; d++) dst[d] += (float)src[d] * inv_k2;
        }
        for (int s = 0; s < soft; s++) {
            bf16* dst = pooled.data() + (size_t)(tok0 + s) * Hp;
            for (int d = 0; d < H; d++) {
                float x = (float)bf16(acc[(size_t)s * H + d]) * root_h;
                if (standardize) x = (x - std_bias[d]) * std_scale[d];
                dst[d] = bf16(x);
            }
        }
        tok0 += soft;
    }
    // embed_vision: RMSNorm without a weight, then the projection to the text hidden size
    debug_dump("pooled", pooled.data(), tokens, H, Hp);
    if (kDebugDir != nullptr && kDebugDir[0] != '\0') debug_flush();
    simd_rms_norm(pooled.data(), out_in.data(), tokens, H, Hp, eps);
    out_in.sync_to_device();
    if (kNoVisionCache || out_built_ != tok_pad) {
        generate_mm_sequence<bf16, bf16>(*out_app.seq(), tok_pad, Hp, OUT_D, tile_M, tile_K, tile_N, 8, 8, 8, rtp_address,
                                         rtp_sync_lock_id, MM_ROW_SIZE, MM_COL_SIZE, 0, 0, 0, false, true, true, false,
                                         0, 0, -1e4f, 1e6f, false, DH);
        out_built_ = tok_pad;
    }
    out_app(out_in, out_w, out_out);
    out_out.sync_from_device();
    std::vector<bf16> res(out_out.data(), out_out.data() + (size_t)tokens * OUT_D);
    times_.pool_proj = ms_since(t);
    times_.total = ms_since(t_start);
    return res;
}

}  // namespace gemma4_moe_vision
