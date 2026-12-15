// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_enc_npu.cpp
/// \brief The encoder's blocks on the array (see the header).
#include "npu/parakeet_tdt_enc_npu.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <thread>

#include "audio/parakeet_tdt_common.hpp"
#include "npu/parakeet_tdt_lru.hpp"
#include "npu/parakeet_tdt_npu_pack.hpp"
#include "npu/parakeet_tdt_npu_seq.hpp"
#include "npu/parakeet_tdt_npu_stuck.hpp"
#include "npu_utils/npu_utils.hpp"

namespace sq = parakeet_tdt_seq;
namespace pk = parakeet_tdt_pack;

namespace {

using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

constexpr int D = 1024, FF = 4096;
constexpr size_t APP_B_CACHE = 8;   // run B apps kept (one per frame count T)
enum { FF1U, FF1D, QKV, O, PW1, PW2, FF2U, FF2D, NPROD };
struct prod_info {
    int K, N;
};
constexpr prod_info PRODS[NPROD] = {{D, FF}, {FF, D}, {D, 3 * D}, {D, D}, {D, 2 * D}, {D, D}, {D, FF}, {FF, D}};
size_t chunks_of(int p) { return (size_t)PRODS[p].N / 512 * (PRODS[p].K / 128); }

/// slabs (DDR, arg 3): the block input / output first, so that a sized sync from offset 0 covers it
enum { SL_IO, SL_Y, SL_RA, SL_RB, SL_A, SL_G, NSLAB };
constexpr size_t SLAB_BYTES = (size_t)sq::SLAB_WORDS_ALL * 4;
/// params (arg 4) per block: LN sets 0-4 (ff1, att, conv, ff2, out), conv sets 6, 7 (channel halves)
constexpr int NPSET = 8, PS_CONV = 6;
constexpr size_t PARAM_WORDS = 8 * (size_t)sq::CHUNK_WORDS;
constexpr size_t P_LAYER = NPSET * PARAM_WORDS * 4;
/// out (arg 0): the qkv read-back of up to 6 strips, then the fence words
constexpr size_t OUT_MAX = 3 * D / 512 * 6 * 4 * sq::YCORE_WORDS * 4;

uint32_t strips_for(int T) { return (uint32_t)((T + 63) / 64); }
size_t page_up(size_t b) { return (b + 4095) / 4096 * 4096; }

sq::prod_t flow_prod(int p) {
    sq::prod_t c;
    c.k = PRODS[p].K;
    c.n = PRODS[p].N;
    const bool up = p == FF1U || p == FF2U, down = p == FF1D || p == FF2D;
    c.x_at = down ? sq::MT_BIG : sq::MT_XA;
    c.y_at = up || p == QKV || p == PW1 ? sq::MT_BIG : sq::MT_Y;
    c.act = up ? 3 : 0;
    return c;
}

int timeout_ms() {
    static const int v = [] {
        const char* e = std::getenv("PARAKEET_NPU_TIMEOUT_MS");
        const int t = e ? std::atoi(e) : 0;
        return t > 0 ? t : 5000;
    }();
    return v;
}

struct run_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace

struct parakeet_tdt_enc_npu::Impl {
    parakeet_tdt_encoder& host;
    int layers = 0, threads = 1;
    npu_app_manager* mgr = nullptr;
    std::unique_ptr<npu_app> io;
    buffer<uint8_t> out, in, W, G, P;
    size_t g0[NPROD + 1] = {}, stream_chunks = 0, w_layer = 0;
    std::vector<std::vector<float>> R;   // per block: the position projection of the 2 max_frames - 1 positions
    std::unique_ptr<npu_app> app_a[sq::MAX_STRIPS + 1];
    parakeet_tdt_lru::cache<int, std::unique_ptr<npu_app>> app_b{APP_B_CACHE};   // per T (the conv pass zeroes rows >= T)
    std::vector<float> x, qkv, ctx;
    std::vector<uint16_t> ctx_b;
    timing t;
    long run_count = 0, abort_run = -1, stuck_run = parakeet_tdt_test::stuck_at("enc");
    int abort_us = 0;
#if !defined(FLM_USE_HRX)
    std::unique_ptr<xrt::run> stuck_cmd;   // the stuck run: parked with this part, not freed while the error unwinds
#endif

    explicit Impl(parakeet_tdt_encoder& h) : host(h) {}

    size_t slab_words(int i) const { return (size_t)i * sq::SLAB_WORDS_ALL; }
    uint16_t* slab(int i) { return (uint16_t*)(G.data() + (size_t)i * SLAB_BYTES); }

    sq::pass_t prod_pass(int p, bool x_xa, int readback_slab = -1) const {
        sq::pass_t ps;
        ps.prod = flow_prod(p);
        ps.x_xa = x_xa;
        ps.readback_y = readback_slab >= 0 ? (int)slab_words(readback_slab) : -1;
        for (uint32_t c = 0; c < 8; c++)
            for (uint32_t par = 0; par < 2; par++) {
                sq::stream_t& s = ps.item.s[c][par][0];
                s.arg = sq::ARG_W;
                s.off = ((size_t)c * 2 + par) * stream_chunks * sq::CHUNK_WORDS + g0[p] / 2 * sq::CHUNK_WORDS;
                s.n = (uint32_t)(chunks_of(p) / 2);
            }
        return ps;
    }
    /// LN pass: params set `pset`, R from slab r, Y from slab y (-1: none), R units (or the first LN's output) to slab rn
    sq::pass_t ln_pass(int pset, uint32_t flags, float scale, int r, int y, int rn, uint32_t SP) const {
        sq::pass_t p;
        p.prod.act = sq::MODE_LN;
        p.ln_flags = flags;
        p.ln_scale = scale;
        p.item.parts = 2;
        for (uint32_t c = 0; c < 8; c++)
            for (uint32_t par = 0; par < 2; par++) {
                sq::stream_t q;
                q.arg = sq::ARG_P;
                q.off = (size_t)pset * PARAM_WORDS + (size_t)c * sq::CHUNK_WORDS;
                q.n = 1;
                p.item.s[c][par][0] = q;
                if (y >= 0)
                    p.item.s[c][par][1] = sq::slab_stream(slab_words(par ? y : r), c, par, 2 * SP, false);
                else
                    p.item.s[c][par][1] = sq::slab_stream(slab_words(r), c, par, SP, true);
            }
        if (rn >= 0) p.readback_rn = (int)slab_words(rn);
        return p;
    }
    /// conv pass: GLU input from slabs A and G (pw1's y), T rows
    sq::pass_t conv_pass(int T) const {
        const uint32_t S = strips_for(T);
        sq::pass_t p;
        p.prod.act = sq::MODE_CONV;
        p.t_rows = (uint32_t)T;
        p.item.parts = 4;
        for (uint32_t c = 0; c < 8; c++)
            for (uint32_t par = 0; par < 2; par++)
                for (uint32_t j = 0; j < 2; j++) {
                    sq::stream_t q;
                    q.arg = sq::ARG_P;
                    q.off = ((size_t)(PS_CONV + j) * 8 + c) * sq::CHUNK_WORDS;
                    q.n = 1;
                    p.item.s[c][par][2 * j] = q;
                    p.item.s[c][par][2 * j + 1] = sq::slab_stream(slab_words(par ? SL_G : SL_A), c, j, S, true);
                }
        return p;
    }

    /// run A of S strips: LN ff1, ff1 up + down, residual 0.5 + LN att, qkv; qkv read back
    npu_app& run_a_app(uint32_t S) {
        if (app_a[S]) return *app_a[S];
        const uint32_t SP = sq::ln_strips(S);
        auto a = std::make_unique<npu_app>(mgr->create_app());
        sq::flow_t f(a->seq(), S, 8 * OUT_MAX / 4);
        f.passes = {ln_pass(0, 0, 1.f, SL_IO, -1, -1, SP), prod_pass(FF1U, true), prod_pass(FF1D, false, SL_Y),
                    ln_pass(1, 1, 0.5f, SL_IO, SL_Y, SL_RA, SP), prod_pass(QKV, true)};
        const uint32_t pitch = sq::bf16_bytes(3 * D, S);
        f.gen(true, 0, 0, 0, sq::MT_BIG, pitch, pitch);
        app_a[S] = std::move(a);
        return *app_a[S];
    }
    /// run B of T rows: o (x loaded), residual + LN conv, pw1, conv pass, pw2, residual + LN ff2, ff2 up + down,
    /// residual 0.5 + LN out -> the block output slab
    npu_app& run_b_app(int T) {
        if (std::unique_ptr<npu_app>* hit = app_b.find(T)) return **hit;
        const uint32_t S = strips_for(T), SP = sq::ln_strips(S);
        auto a = std::make_unique<npu_app>(mgr->create_app());
        sq::flow_t f(a->seq(), S, 8 * OUT_MAX / 4);
        sq::pass_t pw1 = prod_pass(PW1, true, SL_A);
        pw1.readback_y2 = (int)slab_words(SL_G);
        f.passes = {prod_pass(O, false, SL_Y), ln_pass(2, 1, 1.f, SL_RA, SL_Y, SL_RB, SP), pw1, conv_pass(T), prod_pass(PW2, true, SL_Y),
                    ln_pass(3, 1, 1.f, SL_RB, SL_Y, SL_RA, SP), prod_pass(FF2U, true), prod_pass(FF2D, false, SL_Y),
                    ln_pass(4, 3, 0.5f, SL_RA, SL_Y, SL_IO, SP)};
        const uint32_t pitch = sq::bfp16_bytes(D, S);
        f.gen(true, pitch, sq::MT_XA, pitch, 0, 0, 0);
        return *app_b.put(T, std::move(a));
    }

    template <class Run>
    void wait(Run& r, clk::time_point t0, long id) {
#if defined(FLM_USE_HRX)
        (void)t0;
        (void)id;
        flm::npu::wait_for_completion(r, "parakeet_tdt encoder run");
#else
        // poll the state (a blocking wait after an idle gap costs ~0.5 ms more), abort on a timeout. Still not done 2 s
        // after the abort: stuck, no retry in this hardware context.
        const auto limit = std::chrono::milliseconds(timeout_ms()), grace = std::chrono::milliseconds(2000);
        bool aborted = false;
        clk::time_point t_abort;
        ert_cmd_state st;
        for (;;) {
            st = r.state();
            if (id == stuck_run) st = ERT_CMD_STATE_RUNNING;
            if (st != ERT_CMD_STATE_NEW && st != ERT_CMD_STATE_QUEUED && st != ERT_CMD_STATE_RUNNING && st != ERT_CMD_STATE_SUBMITTED) break;
            const auto now = clk::now();
            const auto el = now - t0;
            const bool test_abort = (id == abort_run && el >= std::chrono::microseconds(abort_us)) || id == stuck_run;
            if (!aborted && (test_abort || el > limit)) {
                r.abort();
                aborted = true;
                t_abort = now;
            }
            if (aborted && now - t_abort > grace)
                throw parakeet_tdt_npu_stuck("parakeet_tdt encoder run " + std::to_string(id) + " is still in state " + std::to_string((int)st) +
                                             " 2 s after its abort");
            std::this_thread::yield();
        }
        if (st != ERT_CMD_STATE_COMPLETED || aborted)
            throw run_error("parakeet_tdt encoder run " + std::to_string(id) + " ended in state " + std::to_string((int)st) +
                            (aborted ? " (aborted)" : ""));
#endif
    }

    void run(npu_app& app, int layer, double& acc) {
        auto r = app.create_run(out, in, bound_arg{&W, (size_t)layer * w_layer}, G, bound_arg{&P, (size_t)layer * P_LAYER});
        const long id = run_count++;
        const auto t0 = clk::now();
        r.start();
#if defined(FLM_USE_HRX)
        wait(r, t0, id);
#else
        try {
            wait(r, t0, id);
        } catch (const parakeet_tdt_npu_stuck&) {
            stuck_cmd = std::make_unique<xrt::run>(std::move(r));
            throw;
        }
#endif
        acc += since(t0);
        t.runs++;
    }

    /// the 24 blocks on x [T][D] (fp32 in, bf16 values out); the outputs of blocks `keep` to kept[]
    void blocks(int T, const std::vector<int>& keep, std::vector<std::vector<float>>& kept) {
        const uint32_t S = strips_for(T), SP = sq::ln_strips(S);
        const uint32_t pitch_a = sq::bf16_bytes(3 * D, S), pitch_b = sq::bfp16_bytes(D, S);
        auto t0 = clk::now();
        npu_app& A = run_a_app(S);
        npu_app& B = run_b_app(T);
        t.setup += since(t0);
        t0 = clk::now();
        pk::pack_slab(slab(SL_IO), x.data(), T, S, SP, threads);
        G.sync_to_device_bytes(SLAB_BYTES);
        t.glue += since(t0);
        const size_t r0 = (size_t)(max_frames - T) * D;
        for (int l = 0; l < layers; l++) {
            run(A, l, t.run_a);
            t0 = clk::now();
            out.sync_from_device_bytes(8 * (size_t)pitch_a);
            pk::unpack_y(qkv.data(), out.data(), pitch_a, T, 3 * D, S, threads);
            t.glue += since(t0);
            t0 = clk::now();
            host.attention(l, qkv.data(), R[l].data() + r0, T, ctx.data());
            t.attn += since(t0);
            t0 = clk::now();
#pragma omp parallel for num_threads(threads)
            for (int64_t i = 0; i < (int64_t)T * D; i++) ctx_b[i] = pk::f2bf(ctx[i]);
            pk::pack_l2(in.data(), pitch_b, ctx_b.data(), T, D, D, S, threads);
            in.sync_to_device_bytes(8 * (size_t)pitch_b);
            t.glue += since(t0);
            run(B, l, t.run_b);
            for (size_t k = 0; k < keep.size(); k++)
                if (keep[k] == l) {
                    G.sync_from_device_bytes(SLAB_BYTES);
                    kept[k].resize((size_t)T * D);
                    pk::unpack_slab(kept[k].data(), slab(SL_IO), T, S, threads);
                }
        }
        t0 = clk::now();
        G.sync_from_device_bytes(SLAB_BYTES);
        pk::unpack_slab(x.data(), slab(SL_IO), T, S, threads);
        t.glue += since(t0);
    }
};

parakeet_tdt_enc_npu::parakeet_tdt_enc_npu(npu_xclbin_manager* npu, const std::string& xclbin, const parakeet_tdt_cpu::safetensors_file& f,
                                           parakeet_tdt_encoder& host)
    : impl_(std::make_unique<Impl>(host)) {
    Impl& I = *impl_;
    const parakeet_tdt_encoder_config& c = host.config();
    if (c.d_model != D || c.heads != 8 || c.ffn_dim != FF || c.conv_kernel != 9)
        throw std::runtime_error("parakeet_tdt_enc_npu: block_fused is built for d_model 1024, 8 heads, FFN 4096, conv 9");
    if (!npu) throw std::runtime_error("parakeet_tdt_enc_npu: no NPU");
    I.layers = c.layers;
    I.threads = parakeet_tdt_cpu::threads();
    I.mgr = npu->register_xclbin(xclbin);
    I.io = std::make_unique<npu_app>(I.mgr->create_app());
    for (int p = 0; p < NPROD; p++) I.g0[p + 1] = I.g0[p] + chunks_of(p);
    I.stream_chunks = I.g0[NPROD] / 2;
    I.w_layer = page_up(8 * 2 * I.stream_chunks * sq::CHUNK_WORDS * 4);
    I.out = I.io->create_bo_buffer<uint8_t>(8 * OUT_MAX + 8 * sq::FENCE_WORDS * 4);
    I.in = I.io->create_bo_buffer<uint8_t>(8 * (size_t)sq::bfp16_bytes(D, sq::MAX_STRIPS));
    I.G = I.io->create_bo_buffer<uint8_t>(NSLAB * SLAB_BYTES);
    I.P = I.io->create_bo_buffer<uint8_t>((size_t)I.layers * P_LAYER);
    I.W = I.io->create_bo_buffer<uint8_t>((size_t)I.layers * I.w_layer);
    std::memset(I.G.data(), 0, NSLAB * SLAB_BYTES);
    std::memset(I.P.data(), 0, (size_t)I.layers * P_LAYER);
    std::vector<uint16_t> qkv_bits((size_t)3 * D * D);
    for (int l = 0; l < I.layers; l++) {
        const std::string pre = "encoder.layers." + std::to_string(l) + ".";
        auto bits = [&](const std::string& n, size_t numel) {
            const parakeet_tdt_cpu::st_tensor& t = f.get(pre + n);
            if (t.numel() != numel) throw std::runtime_error("parakeet_tdt_enc_npu: " + pre + n + " has the wrong size");
            return t.bits();
        };
        const char* qkv_names[3] = {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"};
        for (int q = 0; q < 3; q++) std::memcpy(qkv_bits.data() + (size_t)q * D * D, bits(qkv_names[q], (size_t)D * D), (size_t)D * D * 2);
        const uint16_t* w[NPROD] = {bits("feed_forward1.linear1.weight", (size_t)FF * D), bits("feed_forward1.linear2.weight", (size_t)D * FF),
                                    qkv_bits.data(), bits("self_attn.o_proj.weight", (size_t)D * D),
                                    bits("conv.pointwise_conv1.weight", (size_t)2 * D * D), bits("conv.pointwise_conv2.weight", (size_t)D * D),
                                    bits("feed_forward2.linear1.weight", (size_t)FF * D), bits("feed_forward2.linear2.weight", (size_t)D * FF)};
        uint8_t* wl = I.W.data() + (size_t)l * I.w_layer;
        for (int p = 0; p < NPROD; p++) pk::pack_w(wl, w[p], PRODS[p].N, PRODS[p].K, I.g0[p], I.stream_chunks, I.threads);
        // params: LayerNorm sets (the out set's second LN is unused: block outputs go through the slab)
        const char* lns[5] = {"norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"};
        std::vector<float> g[5], b[5];
        for (int k = 0; k < 5; k++) {
            g[k] = f.f32(pre + lns[k] + ".weight");
            b[k] = f.f32(pre + lns[k] + ".bias");
            if (g[k].size() != (size_t)D || b[k].size() != (size_t)D) throw std::runtime_error("parakeet_tdt_enc_npu: LayerNorm size");
        }
        float* pl = (float*)(I.P.data() + (size_t)l * P_LAYER);
        for (int k = 0; k < 5; k++) {
            const int k2 = k == 4 ? 0 : k;
            pk::pack_ln_params(pl + (size_t)k * PARAM_WORDS, g[k].data(), b[k].data(), g[k2].data(), b[k2].data());
        }
        const auto dw = f.f32(pre + "conv.depthwise_conv.weight");
        const auto bw = f.f32(pre + "conv.norm.weight"), bb = f.f32(pre + "conv.norm.bias");
        const auto bm = f.f32(pre + "conv.norm.running_mean"), bv = f.f32(pre + "conv.norm.running_var");
        if (dw.size() != (size_t)D * 9) throw std::runtime_error("parakeet_tdt_enc_npu: depthwise conv size");
        std::vector<float> scale(D), shift(D);
        for (int ch = 0; ch < D; ch++) {
            scale[ch] = bw[ch] / std::sqrt(bv[ch] + c.bn_eps);
            shift[ch] = bb[ch] - bm[ch] * scale[ch];
        }
        for (int j = 0; j < 2; j++) pk::pack_conv_params(pl + (size_t)(PS_CONV + j) * PARAM_WORDS, j, dw.data(), scale.data(), shift.data());
    }
    I.W.sync_to_device();
    I.P.sync_to_device();
    I.G.sync_to_device();
    // the position projection of every block over the longest position table; a chunk of T frames uses rows
    // [max_frames - T, max_frames + T - 1) (same numbers as computing it for T: one sum per element, in k order)
    std::vector<float> pe;
    host.positions(max_frames, pe);
    const int rows = 2 * max_frames - 1;
    I.R.resize(I.layers);
    for (int l = 0; l < I.layers; l++) {
        I.R[l].resize((size_t)rows * D);
        host.position_projection(l, pe.data(), rows, I.R[l].data());
    }
    I.x.resize((size_t)max_frames * D);
    I.qkv.resize((size_t)max_frames * 3 * D);
    I.ctx.resize((size_t)max_frames * D);
    I.ctx_b.resize((size_t)max_frames * D);
}

parakeet_tdt_enc_npu::~parakeet_tdt_enc_npu() {
#if !defined(FLM_USE_HRX)
    parakeet_tdt_drop_parked_run(impl_->stuck_cmd, "encoder");
#endif
}

const parakeet_tdt_enc_npu::timing& parakeet_tdt_enc_npu::last_timing() const { return impl_->t; }

void parakeet_tdt_enc_npu::test_abort(int runs_from_now, int us) {
    impl_->abort_run = impl_->run_count + runs_from_now;
    impl_->abort_us = us;
}

void parakeet_tdt_enc_npu::encode(const float* mel, int frames, parakeet_tdt_encoder::output& out, const std::vector<int>& keep_blocks) {
    Impl& I = *impl_;
    I.t = {};
    const parakeet_tdt_encoder_config& c = I.host.config();
    const int n = parakeet_tdt_frames(frames);
    if (n > max_frames) throw std::logic_error("parakeet_tdt_enc_npu: more than one round of frames");
    out.frames = n;
    out.keep.assign(keep_blocks.size(), {});
    out.joint_enc.assign((size_t)n * c.joint_dim, 0.f);
    if (n == 0) return;
    auto t0 = clk::now();
    std::vector<float> x0((size_t)n * D);
    I.host.subsample(mel, frames, x0.data());
    I.t.sub = since(t0);
    for (size_t k = 0; k < keep_blocks.size(); k++)
        if (keep_blocks[k] == -1) out.keep[k] = x0;
    for (int attempt = 0;; attempt++) {
        std::memcpy(I.x.data(), x0.data(), x0.size() * sizeof(float));
        try {
            I.blocks(n, keep_blocks, out.keep);
            break;
        } catch (const run_error& e) {
            if (attempt >= 1) throw;
            I.t.retries++;
            std::fprintf(stderr, "parakeet_tdt: %s; running the chunk on the array again\n", e.what());
        }
    }
    t0 = clk::now();
    I.host.project(I.x.data(), n, out.joint_enc.data());
    I.t.proj = since(t0);
}
