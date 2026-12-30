// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_host.hpp
/// \brief Qwen4-35B-A3B (qwen4exp) on the host: the whole model, read in place from a memory-mapped model.q4nx,
///        plus the n-gram embedding table, read in place from its own GGUF file
/// \note This is the reference the NPU stages are checked against, and the path a stage takes when it is not on
///       the NPU. fp32 activations.
///
///       Model, per token:
///         four residual streams res[0..3], each starting as embed[id]
///         per layer: (layer 1: the n-gram block adds to every stream)
///                    x = hc_attn mix of the streams -> GDN (3 of 4 layers) or gated attention -> combine into the streams
///                    x = hc_ffn mix                 -> MoE (256 experts top-8 + gated shared expert) -> combine
///         logits = lm_head(hc_head mix), no final norm
///       mix:     xn_s = rms(res_s) * norm[s]; [lo] = down . concat(xn) / 4; inject_s = inject[s] . concat(xn) / 4;
///                gate = up . silu(lo); x = mean_s(xn_s * sigmoid(gate_s))
///       combine: res_s += 2 sigmoid(inject_s) * out
///       Layer 1's n-gram block: 16 table rows of 128 per token, hashed from the token and its two predecessors.
#pragma once
#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "qwen4_moe_vnni.hpp"
#include "tensor_utils/mapped_file.hpp"

namespace q4m {

using u8 = uint8_t;
using u16 = uint16_t;

// ---- dimensions (config.json text_config; checked against it at load, check_config)
constexpr int D = 2048;              // hidden size
constexpr int NL = 40;               // layers; layer i is full attention iff i % 4 == 3
constexpr int HC = 4;                // residual streams
constexpr int HCD = HC * D;          // 8192
constexpr int HC_RANK = 256;         // the mixers' low rank
// gated attention
constexpr int NH = 16, NKV = 2, DH = 256;
constexpr int QD = NH * DH;          // 4096 (q_proj holds QD q rows, then QD gate rows)
constexpr int KVD = NKV * DH;        // 512
constexpr int ROPE_DIMS = 64;        // rotated dims per head (partial_rotary_factor 0.25)
constexpr int MROPE_SECTION[3] = {11, 11, 10};   // interleaved (IMROPE) frequency sections
constexpr float ROPE_THETA = 1e7f;
// sparse attention indexer (full-attention layers); dense-equivalent up to IDX_DENSE tokens
constexpr int IDX_NH = 4, IDX_DH = 128;
constexpr int IDX_POOL = 4;          // keys pooled per 4 tokens
constexpr int IDX_TOPK = 512;        // pools kept per query
constexpr int IDX_DENSE = IDX_TOPK * IDX_POOL + IDX_POOL - 1;   // 2051
// gated delta net
constexpr int GK_H = 16, GV_H = 32, GDH = 128;
constexpr int GQKD = GK_H * GDH;     // 2048 (q and k each)
constexpr int GVD = GV_H * GDH;      // 4096
constexpr int GCONV_CH = 2 * GQKD + GVD;   // 8192: q, k, v channels of the short convolution
constexpr int GCONV = 4;             // its taps (index 3 = this token)
// MoE
constexpr int NE = 256, TOPK = 8, FF = 512, SFF = 512;
// vocabulary
constexpr int VOCAB = 248320;
constexpr int EOS_ID = 248044;
constexpr int IMAGE_ID = 248056;
constexpr float EPS = 1e-6f;
// n-gram embedding (layer PLE_LAYER only)
constexpr int PLE_LAYER = 1;
constexpr int PLE_NGRAM = 3;         // n-grams of 2 and 3 tokens
constexpr int PLE_PER_GRAM = 8;      // table heads per n-gram size
constexpr int PLE_HEADS = (PLE_NGRAM - 1) * PLE_PER_GRAM;   // 16
constexpr int PLE_ROW = 128;         // values per table row
constexpr int PLE_DIM = PLE_HEADS * PLE_ROW;               // 2048: the gathered row of a token
constexpr int PLE_CONV = 4;          // depthwise conv taps, dilated by PLE_NGRAM
constexpr int PLE_HIST = (PLE_CONV - 1) * PLE_NGRAM;       // 9 earlier positions the conv reads

inline bool is_attn(int layer) { return layer % 4 == 3; }

/// \brief throw unless config.json's text_config describes the model this engine was written for
void check_config(const nlohmann::json& text_config);

// ---- quantized matrices: q4nx blocks of 32 rows x 256 columns, [row block][column block]
enum class qfmt { q4k, q80 };
constexpr int QROWS = 32, QCOLS = 256;
constexpr size_t Q4K_BYTES = 4736, Q80_BYTES = 8704;

struct qmat {
    qfmt fmt = qfmt::q80;
    int N = 0, K = 0;        // rows (outputs), columns (inputs)
    const u8* data = nullptr;

    size_t block_bytes() const { return fmt == qfmt::q4k ? Q4K_BYTES : Q80_BYTES; }
    int col_blocks() const { return K / QCOLS; }
    int row_blocks() const { return N / QROWS; }
    const u8* block(int rb, int cb) const { return data + ((size_t)rb * col_blocks() + cb) * block_bytes(); }
    /// \brief rows [32 rb0, 32 rb0 + n): one expert of a stacked expert tensor
    qmat rows(int rb0, int n) const { return {fmt, n, K, block(rb0, 0)}; }
};

/// \brief y[T][ldy] (w.N columns) = x[T][w.K] W^T on the host pool (the drafter's matrices share the format)
void qmm_host(const qmat& w, const float* x, int T, float* y, int ldy);
/// \brief out[r] = std::max_element's index in row r of l[rows][n] (the first of equal maxima), on the host pool
void argmax_rows(const float* l, int rows, int n, int* out);

// ---- weights (pointers into the mapped file)
/// \brief one hyper-connection mixer (hc_attn, hc_ffn, hc_head)
struct hc_mixer {
    qmat down;                       // Q8_0 [HC_RANK] x HCD
    qmat up;                         // Q8_0 [HCD] x HC_RANK
    const float* inject = nullptr;   // [HC][HCD], none on the head mixer
    const float* norm = nullptr;     // [HCD]: stream s uses norm[s D ..]
};

struct layer_weights {
    hc_mixer hc_attn, hc_ffn;
    // gated delta net (!is_attn); v rows / channels in the (g, q) head order of the Qwen3.6 kernels
    qmat qkv;                        // Q8_0 [GCONV_CH] x D: q, k, v
    qmat z;                          // Q8_0 [GVD] x D: the output gate (self_attn.gate_proj)
    qmat alpha, beta;                // Q8_0 [GV_H] x D (one row block)
    const u16* alpha_bf16 = nullptr; // the same, bf16 [GV_H][D]
    const u16* beta_bf16 = nullptr;
    const float* ssm_a = nullptr;    // [GV_H]
    const float* dt_bias = nullptr;  // [GV_H]
    const u16* conv = nullptr;       // bf16 [GCONV][GCONV_CH], tap-major
    const u16* ssm_norm = nullptr;   // bf16 [GDH]
    qmat ssm_out;                    // Q8_0 [D] x GVD
    // gated attention (is_attn)
    qmat q;                          // Q8_0 [2 QD] x D: all q heads, then all gate heads
    qmat k, v;                       // Q8_0 [KVD] x D
    qmat o;                          // Q8_0 [D] x QD
    const float* q_norm = nullptr;   // [DH], folded 1 + w
    const float* k_norm = nullptr;
    const u16* idx_q = nullptr;      // bf16 [IDX_NH IDX_DH][D]
    const u16* idx_k = nullptr;      // bf16 [IDX_DH][D]
    const float* idx_q_norm = nullptr;   // [IDX_DH]
    const float* idx_k_norm = nullptr;
    // MoE
    const u16* router = nullptr;     // bf16 [D][NE] (transposed)
    const u16* shexp_gate = nullptr; // bf16 [D]
    qmat gate_exps, up_exps;         // Q4_K [NE FF] x D
    qmat down_exps;                  // Q4_K [NE D] x FF
    vnni::LayerHostMoe host_moe;     // Optional pre-quantized Q3_A32_256 / Q2_A32_256 host-VNNI experts (zero-copy mmap)
    qmat sh_gate, sh_up;             // Q8_0 [SFF] x D
    qmat sh_down;                    // Q8_0 [D] x SFF
    // n-gram block (layer PLE_LAYER)
    const u16* ple_key = nullptr;    // bf16 [HCD][PLE_DIM]
    const u16* ple_value = nullptr;  // bf16 [D][PLE_DIM]
    const float* ple_conv = nullptr; // [PLE_CONV][HCD], tap-major
    const float* ple_norm_key = nullptr;    // [HCD]
    const float* ple_norm_query = nullptr;
    const float* ple_norm_conv = nullptr;
};

struct weights {
    const u16* embed = nullptr;      // bf16 [VOCAB][D]
    hc_mixer hc_head;
    qmat lm_head;                    // Q8_0 [VOCAB] x D
    layer_weights layer[NL];
};

/// \brief the n-gram table: Q8_0 rows (4 blocks of fp16 d + 32 int8) read in place from the mapped GGUF, and the hash
///        that picks a token's 16 rows (llama.cpp qwen4exp, llm_graph_input_qwen4exp_ple::set_input)
class ple_table {
public:
    uint64_t mult[PLE_NGRAM] = {};
    uint32_t offset[PLE_HEADS] = {};
    uint32_t vocab[PLE_HEADS] = {};
    int eos = EOS_ID;
    int image = IMAGE_ID;

    /// \brief map `rows` rows of `row_bytes` at byte `offset` of the file (whose size must be `file_size`)
    void open(const std::string& path, size_t offset, size_t rows, size_t row_bytes, size_t file_size);
    bool is_open() const { return this->base != nullptr; }
    size_t rows() const { return this->n_rows; }

    /// \brief the 16 rows of a token: tok is the token (IMAGE_ID for an image position), prev[0] the token before it,
    ///        prev[1] the one before that (-1: none). An EOS among the predecessors, or a missing one, cuts the context
    ///        at it and everything before it reads as EOS; the token's own EOS does not.
    void hash(int tok, const int prev[PLE_NGRAM - 1], int32_t rows[PLE_HEADS]) const;
    /// \brief out[PLE_DIM] = the 16 rows, dequantized, head h at out[h PLE_ROW ..]
    void gather(const int32_t rows[PLE_HEADS], float* out) const;
    /// \brief ask the OS to read these rows ahead (they are on disk until first touched)
    void prefetch(const int32_t* rows, int n) const;

private:
    mapped_file map;
    const u8* base = nullptr;
    size_t n_rows = 0, row_bytes = 0;
};

/// \brief 16 bf16 values as fp32
inline __m512 load_bf16x16(const u16* p) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}

/// \brief the model.q4nx tensors, located in place (safetensors container)
class q4nx_file;

/// \brief an NPU run that did not complete: the pass's state is part-written, the device suspect
struct npu_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// \brief the matrix products of one decode token on another device (the NPU): forward() and lm_head() call them for
///        a single token when a backend is set, and do the rest (norms, gates, attention, the delta rule) themselves
class mv_backend {
public:
    virtual ~mv_backend() = default;
    /// \brief mixer 0 = layer il's hc_attn, 1 = its hc_ffn, 2 = hc_head (il = NL): gate[HCD] = up . silu(down . xn[HCD] / HC)
    virtual void hc(int il, int mixer, const float* xn, float* gate) = 0;
    /// \brief GDN layer: y = [qkv | z | alpha | beta] . x (IN_GDN rows); attention layer: y = [q | k | v] . x (IN_ATTN)
    virtual void in_proj(int il, const float* x, float* y) = 0;
    /// \brief out[D] = ssm_out . o[GVD] (GDN) or o_proj . o[QD] (attention)
    virtual void out_proj(int il, const float* o, float* out) = 0;
    /// \brief out[D] = the whole MoE block of x[D]: routed experts + gated shared expert
    virtual void moe(int il, const float* x, float* out) = 0;
    /// \brief logits[VOCAB] = lm_head . head[D]
    virtual void lm_head(const float* head, float* logits) = 0;
    /// \brief end any device work kept between calls (another user of the device follows)
    virtual void idle() {}
};
constexpr int IN_GDN = GCONV_CH + GVD + 2 * GV_H;   // 12352
constexpr int IN_ATTN = 2 * QD + 2 * KVD;           // 9216

/// \brief a pass of T tokens from row P0 resumes a prompt at a prefix head (the server ends those on multiples of 64): it
///        takes the prefill paths gated by a row count (Q4M_PLE_NPU_MIN, Q4M_HCD_T_MIN, Q4M_NPU_ATTN_MIN, Q4M_RES16_MIN)
///        from 16 rows, as the one pass of the whole prompt did, so its rows come out the same (Q4M_HEAD_PATHS=0: the
///        paths' own minimums)
inline bool head_pass(int P0, int T) {
    static const bool on = [] { const char* e = std::getenv("Q4M_HEAD_PATHS"); return !e || std::atoi(e) != 0; }();
    return on && P0 > 0 && P0 % 64 == 0 && T >= 16;
}

/// \brief the matrix products of a pass of T > 1 tokens (prefill) on another device: the same products as mv_backend,
///        rows of T tokens; the router, the combines and everything else stay with the caller
class mm_backend {
public:
    virtual ~mm_backend() = default;
    /// \brief a pass from row P0 starts: the device may have run something else since the last one
    virtual void begin(int P0) { (void)P0; }
    /// \brief another chunk of the same prefill pass, with the overlay configuration still live
    virtual void chunk_position(int P0) { (void)P0; }
    /// \brief a pass on another backend follows: end anything resident on the device
    virtual void idle() {}
    /// \brief gate[T][HCD] = up . silu(down . xn[T][HCD] / HC) (mixer as in mv_backend::hc)
    virtual void hc(int il, int mixer, const float* xn, int T, float* gate) = 0;
    /// \brief hc without the fp32 copies: the caller writes xn as bf16 to hc_x(T)[T][HCD] (nullptr: no such path; the
    ///        padding rows are the backend's), then hc_bf16 returns the gate as bf16 [T][HCD], valid until the next product
    virtual u16* hc_x(int T) { (void)T; return nullptr; }
    virtual const u16* hc_bf16(int il, int mixer, int T) { (void)il; (void)mixer; (void)T; return nullptr; }
    /// \brief hc_x as the device's bfp16 tiles of rg rows (8 columns x rg rows of 9 B each, in k chunks of 32 rg
    ///        columns, nb row blocks per chunk; rg 16: qwen4_moe_xbfp.hpp's A tiles): the caller packs xn's rows there
    ///        instead (nullptr: no such path), then hc_bf16 as above
    virtual u8* hc_xq(int T, uint32_t& nb, uint32_t& rg) { (void)T; (void)nb; (void)rg; return nullptr; }
    /// \brief hc_x as the Q8_0 weights of mHC down transposed (qwen4_moe_hct.hpp, groups hct::groups(T)): the caller
    ///        writes xn's 32-column groups there with hct::put32 instead (nullptr: no such path), then hc_bf16 as above
    virtual u8* hc_xt(int T) { (void)T; return nullptr; }
    /// \brief hc in place on the device's own x and y (the same products and roundings as hc()): hc_begin() readies the
    ///        down product's headers (false: no such path) and tells where the caller writes x[t][col] as bf16 and
    ///        flushes it; hc_run() then runs both products and tells where gate[t][row] is in the y units (fp32, rows of
    ///        16), valid until the next product; the caller flushes a token's y lines before reading them
    struct hc_xmap { u8* base = nullptr; size_t split_bytes = 0; int split_cols = 0, x_off = 0, tok = 0; };
    struct hc_ymap { const u8* base = nullptr; size_t ch_bytes = 0; int ch = 0, G = 0, nb = 0, tok = 0, y_unit = 0; };
    virtual bool hc_begin(int il, int mixer, int T, hc_xmap& xm) { (void)il; (void)mixer; (void)T; (void)xm; return false; }
    virtual void hc_run(int il, int mixer, int T, hc_ymap& ym) { (void)il; (void)mixer; (void)T; (void)ym; }
    /// \brief in_proj's y as bf16 rows of pitch ld, valid until the next product (nullptr: no such path)
    virtual const u16* in_proj_bf16(int il, const float* x, int T, size_t& ld) { (void)il; (void)x; (void)T; (void)ld; return nullptr; }
    /// \brief y[T][IN_GDN or IN_ATTN] = in_proj . x[T][D]
    virtual void in_proj(int il, const float* x, int T, float* y) = 0;
    /// \brief out[T][D] = out_proj . o[T][GVD or QD]
    virtual void out_proj(int il, const float* o, int T, float* out) = 0;
    /// \brief in_proj / out_proj in steps, so that the caller's host work on one part of a pass overlaps the device's run
    ///        of another: put x (T rows) into slot s (0, 1 or 2), start its run (on the backend's own thread, one at a
    ///        time; start_pair: slot s's run, then slot s2's), wait, take y (in: bf16 rows of pitch ld, valid until slot s
    ///        is put again; out: out[T][D]). false: no such path
    virtual bool steps() const { return false; }
    virtual void in_put(int s, int il, const float* x, int T) { (void)s; (void)il; (void)x; (void)T; }
    virtual void out_put(int s, int il, const float* o, int T) { (void)s; (void)il; (void)o; (void)T; }
    virtual void start(int s, bool out, int il, int T) { (void)s; (void)out; (void)il; (void)T; }
    virtual void start_pair(int s, bool out, int T, int s2, bool out2, int T2, int il) {
        (void)s; (void)out; (void)T; (void)s2; (void)out2; (void)T2; (void)il;
    }
    virtual void wait() {}
    virtual const u16* in_take(int s, int il, int T, size_t& ld) { (void)s; (void)il; (void)T; (void)ld; return nullptr; }
    virtual void out_take(int s, int il, int T, float* out) { (void)s; (void)il; (void)T; (void)out; }
    /// \brief out[T][D] = sum_k topw[t][k] experts top[t][k] (x[t]) + sgate[t] shared(x[t]); top, topw: [T][TOPK]
    virtual void moe(int il, const float* x, int T, const int* top, const float* topw, const float* sgate, float* out) = 0;
    /// \brief optional: start moe()'s first device step (the shared expert), so that the caller's routing overlaps it;
    ///        the next call must be moe() of the same il, x and T
    virtual void moe_begin(int il, const float* x, int T) { (void)il; (void)x; (void)T; }
    /// \brief optional: compute router logits on NPU (reusing sx-packed x for shared expert) and write top/topw
    virtual bool route_npu(int il, const float* x, int T, int* top, float* topw) {
        (void)il; (void)x; (void)T; (void)top; (void)topw; return false;
    }
    /// \brief lm_head of head[T][D] shared with the host: lm_begin() starts the device's part (false: no such path) and
    ///        tells the row ranges [first, second) the host computes meanwhile; lm_end() waits and puts the device's rows
    ///        into logits[T][VOCAB]
    virtual bool lm_begin(const float* head, int T, std::vector<std::pair<int, int>>& host_rows) { (void)head; (void)T; (void)host_rows; return false; }
    virtual void lm_end(int T, float* logits) { (void)T; (void)logits; }
    /// \brief in_proj (out: out_proj) shared with the host the same way: host_rows of y[T][IN_GDN or IN_ATTN] (out:
    ///        [T][D]; the stacked matrices' rows) by the host meanwhile; proj_end() puts the device's rows into y
    virtual bool proj_begin(bool out, int il, const float* x, int T, std::vector<std::pair<int, int>>& host_rows) { (void)out; (void)il; (void)x; (void)T; (void)host_rows; return false; }
    virtual void proj_end(bool out, int il, int T, float* y) { (void)out; (void)il; (void)T; (void)y; }
    /// \brief gated dense attention of T queries over the bf16 caches, writing heads [0, heads) in o[T][QD].
    ///        qf[T][2 QD] holds rotated Q | gate. False leaves o untouched.
    virtual bool attn(const float* qf, const u16* kc, const u16* vc, int P0, int T, float* o, int heads = NH) {
        (void)qf; (void)kc; (void)vc; (void)P0; (void)T; (void)o; (void)heads; return false;
    }
    /// \brief an attn() of T queries is to come: what it needs set up may start meanwhile
    virtual void attn_ahead(int T) { (void)T; }
    /// \brief whether ple() runs the PLE block's products of a pass of T tokens (the pass then runs them in the block,
    ///        not on the side thread)
    virtual bool ple_on(int T) const { (void)T; return false; }
    /// \brief key[T][HCD], value[T][D] = the PLE block's products of emb[T][PLE_DIM]
    virtual void ple(const float* emb, int T, float* key, float* value) { (void)emb; (void)T; (void)key; (void)value; }
    /// \brief end of a prefill pass (balances begin())
    virtual void end() {}
    /// \brief whether gdn() runs causal conv1d + gated delta net on the NPU for T tokens
    virtual bool gdn_on(int T) const { (void)T; return false; }
    /// \brief NPU causal conv1d + gated delta net + rms_norm*sigmoid gating; returns false to fall back to host
    virtual bool gdn(const layer_weights& L, int P0, int T, const u16* y, size_t ld,
                     float* ring, float* ssm, float* o) {
        (void)L; (void)P0; (void)T; (void)y; (void)ld; (void)ring; (void)ssm; (void)o;
        return false;
    }
    /// \brief fused GDN layer: in_proj -> zero-copy NPU convb+gdn -> fused sx gating -> out_proj
    virtual bool gdn_layer(int il, const layer_weights& L, int P0, int T, const float* x,
                           float* ring, float* ssm, float* out) {
        (void)il; (void)L; (void)P0; (void)T; (void)x; (void)ring; (void)ssm; (void)out;
        return false;
    }
    /// \brief NPU Q8_0 shared expert only (out[T][D] = sgate[t] * sh_out[t]) for GPU-routed host-MoE layers.
    virtual bool moe_shared(int il, const float* x, int T, const float* sgate, float* out) {
        (void)il; (void)x; (void)T; (void)sgate; (void)out;
        return false;
    }
};

/// \brief a pass's inputs beside the token ids (model::run / forward)
struct pass_inputs {
    const int* pos = nullptr;    ///< [n][3] (t, h, w) positions; null: text positions from next_position()
    const u16* rows = nullptr;   ///< [n IMAGE_ID tokens][D] bf16 input rows of the image tokens, in order
    int next = -1;               ///< the next text position after the pass (an image moves it past its grid); -1: last t + 1
};

constexpr int N_ATTN = NL / 4;   // full-attention layers (il % 4 == 3), cache index il / 4

/// \brief a saved sequence (model::save): the tokens and the recurrent state whole, the per-token rows (positions,
///        K/V, indexer keys and pools) from kv_from on; every value as the model holds it (fp32 stays fp32)
struct snapshot {
    bool filled = false;
    int length = 0;                            // tokens when saved
    int kv_from = 0;                           // first token whose rows it holds
    int next_pos = 0;
    std::vector<int> tokens;                   // [length]
    std::vector<int> pos;                      // [length - kv_from][3]
    std::vector<u16> kc[N_ATTN], vc[N_ATTN];   // [length - kv_from][KVD]
    std::vector<float> idx_raw[N_ATTN];        // [length - kv_from][IDX_DH]
    std::vector<float> idx_pool[N_ATTN];       // complete pools kv_from / IDX_POOL .. length / IDX_POOL - 1
    std::vector<float> conv[NL], ssm[NL];      // GDN layers
    std::vector<float> ple_hist;

    /// \brief host bytes of a snapshot of `length` tokens with rows from `from` on
    static size_t bytes(int length, int from);
};

/// \brief the whole model on the host, one sequence
class model {
public:
    model();
    ~model();
    model(const model&) = delete;
    model& operator=(const model&) = delete;

    /// \brief map model.q4nx and locate every tensor (throws on a missing or misshapen one), then map the n-gram table
    ///        named by its metadata from table_dir (default: model.q4nx's folder)
    void load(const std::string& q4nx_path, const std::string& table_dir = "");
    /// \brief tensors located by load(): every one of model.q4nx is either used or listed as unused (load checks)
    int tensors_located() const;
    /// \brief allocate the caches for up to max_len tokens; keeps the sequence when it still fits
    void set_max_length(int max_len);
    int max_length() const;
    /// \brief forget the sequence
    void reset();
    /// \brief tokens so far
    int position() const;
    /// \brief the sequence so far
    const std::vector<int>& tokens() const;

    /// \brief the next text token's position (position() until an image: its tokens advance it by less)
    int next_position() const;
    /// \brief the M-RoPE (t, h, w) position of every token so far, [position()][3]
    const int* positions() const;

    /// \brief copy the sequence into out, rows from kv_from on (clamped to [0, position()]); returns position()
    int save(snapshot& out, int kv_from) const;
    /// \brief continue from a snapshot: its tokens, recurrent state and rows. The rows before its kv_from must already
    ///        be this sequence's (a live common prefix, or load_rows of the snapshot that holds them).
    /// \return its length; -1 if it is empty or longer than max_length()
    int load(const snapshot& in);
    /// \brief put back only the rows a snapshot holds (under another snapshot that keeps the rest); returns its length or -1
    int load_rows(const snapshot& in);
    /// \brief a speculative block: the next forward() keeps the recurrent state it starts from (the delta states, the
    ///        conv ring, the PLE history) and records what its tokens add; spec_commit(keep) then keeps the block's first
    ///        keep tokens (1 .. T), as if only they had run. Instead of save() + load() + forward() of the kept tokens.
    void spec_begin();
    void spec_commit(int keep);
    /// \brief drop the speculative block (or an armed one) whole: the sequence is the one before it (a pass that
    ///        failed, or a chooser that threw)
    void spec_cancel();

    using inputs = pass_inputs;

    /// \brief run n tokens, in passes of at most set_chunk() tokens (the result does not depend on the chunk)
    /// \param logits if not null, [VOCAB] logits of the last token
    void run(const int* ids, int n, float* logits, const inputs& in = {});
    /// \brief run n tokens; each(i, logits) gets the [VOCAB] logits after token i, in order
    void run_all(const int* ids, int n, const std::function<void(int, const float*)>& each);
    /// \brief the most tokens one pass takes (default 512)
    void set_chunk(int n);

    /// \brief one pass of T tokens appended to the sequence: head[T][D] = the head mixer's output (lm_head's input)
    /// \param collect_im when true and `FLM_QWEN4_DUMP_IMATRIX` is active on a Q4_K model, record MoE activation importance
    void forward(const int* ids, int T, float* head, const inputs& in = {}, bool collect_im = false);
    /// \brief logits[T][VOCAB] = lm_head(head[T][D])
    void lm_head(const float* head, int T, float* logits) const;
    /// \brief optional activation-importance (`imatrix`) calibration collector (`FLM_QWEN4_DUMP_IMATRIX`)
    struct imatrix_collector {
        bool active = false;
        std::string out_path;
        uint64_t tokens_seen = 0;
        std::vector<double> up_gate_sq[NL];  // [D]
        std::vector<double> down_sq[NL];     // [NE * FF] per-expert SwiGLU importance
        std::vector<uint64_t> down_cnt[NL];  // [NE] token hits per expert
    };
    imatrix_collector* imatrix() const { return imatrix_.get(); }

    /// \brief the input row of a token: embed[id] (every stream starts as it)
    void embed_token(int id, float* out) const;

    const weights& w() const;
    const ple_table& ple() const;

    /// \brief single-token passes take their matrix products from be (null: the host). Q4M_NPU_CHECK=1 also runs
    ///        each on the host and prints the relative error to stderr (the backend's result goes on).
    void set_backend(mv_backend* be) { be_ = be; }
    /// \brief passes of T > 1 tokens take their matrix products from be (null: the host); Q4M_NPU_CHECK as above
    void set_prefill_backend(mm_backend* be) { mm_ = be; }
    /// \brief the backend of the passes of 2 .. 8 tokens (a speculative block's verify); null: the prefill backend's
    void set_verify_backend(mm_backend* be) { vb_ = be; }

    /// \brief DFlash2 taps: while a sink is set, forward() writes, for every token t of the pass and k < N_TAP, the hidden
    ///        state of layer TAP_LAYERS[k] (layer TAP_LAYERS[k] + 1's attention mix of the 4 residual streams, as the draft was
    ///        trained) to sink[(t * N_TAP + k) * D .. +D); the caller sizes it for the pass (nullptr: off)
    void set_tap_sink(float* sink) { tap_ = sink; }
    static constexpr int N_TAP = 5;
    static constexpr int TAP_LAYERS[N_TAP] = {19, 23, 27, 31, 35};

    struct state;   // caches + the sequence position
private:
    void forward_pair(const int* ids, int A, int B, float* head, const inputs& in);
    void forward_pair_moe(const int* ids, int A, int B, float* head, const inputs& in);
    float* tap_ = nullptr;
    std::unique_ptr<q4nx_file> file_;
    std::unique_ptr<weights> w_;
    std::unique_ptr<ple_table> ple_;
    std::unique_ptr<state> s_;
    std::unique_ptr<imatrix_collector> imatrix_;
    mv_backend* be_ = nullptr;
    mm_backend* mm_ = nullptr;
    mm_backend* vb_ = nullptr;
    int located_ = 0;
};

}  // namespace q4m
