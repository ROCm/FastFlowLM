// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Glue pass checks (host/glue_seq.hpp, kernel/glue.h), included by block_test.cpp: ./run.exe glue --model <package> ...
//   ln:  the LayerNorm pass alone (x -> LN -> bfp16 x of the next product), with the residual add (R + 0.5 Y), and with
//        two LayerNorms (R + 0.5 Y -> LN out -> LN of the next block), each against the host's row math

#include "glue_seq.hpp"

namespace glue_test {

constexpr size_t SLAB_BYTES = (size_t)bf::SLAB_WORDS_ALL * 4;
constexpr size_t PARAM_WORDS = 8 * bf::CHUNK_WORDS;   // one LN item: a chunk per array column
constexpr int NSLAB = 7, NPARAM = 8;

/// offset in a memtile's XA region of the strip (k chunk kc, strip s): [s][j][q][2304 B]
inline size_t xa_strip_off(uint32_t s, uint32_t kc) { return (((size_t)s * 2 + kc / 4) * 2 + kc % 2) * 2304; }

/// bf16 x [T][1024] -> the 8 XA images (bfp16, as the cores round); rows >= T zero
inline void pack_xa(u8* dst, size_t pitch, const u16* x, int T, uint32_t S) {
    for (uint32_t r = 0; r < 4; r++)
        for (uint32_t kc = 0; kc < 8; kc++) {
            const uint32_t m = 2 * r + (kc / 2) % 2;
            for (uint32_t s = 0; s < S; s++) {
                u8* strip = dst + m * pitch + xa_strip_off(s, kc);
                for (int kt = 0; kt < 16; kt++)
                    for (int i = 0; i < 16; i++) {
                        const size_t row = strip_row(S, r, s, i);
                        uint16_t v[8] = {};
                        if ((int)row < T) std::memcpy(v, x + row * D + kc * 128 + kt * 8, 16);
                        encode_block_hw(strip + ((kt * 2 + i / 8) * 8 + i % 8) * 9, v);
                    }
            }
        }
}

/// XA images -> fp32 [T][1024]; blocks of rows < T that differ from `ref` (same layout) are counted
inline size_t unpack_xa(float* x, const u8* src, const u8* ref, size_t pitch, int T, uint32_t S) {
    size_t diff = 0;
    for (uint32_t r = 0; r < 4; r++)
        for (uint32_t kc = 0; kc < 8; kc++) {
            const uint32_t m = 2 * r + (kc / 2) % 2;
            for (uint32_t s = 0; s < S; s++) {
                const size_t off = m * pitch + xa_strip_off(s, kc);
                for (int kt = 0; kt < 16; kt++)
                    for (int i = 0; i < 16; i++) {
                        const size_t row = strip_row(S, r, s, i);
                        if ((int)row >= T) continue;
                        const size_t o = off + ((kt * 2 + i / 8) * 8 + i % 8) * 9;
                        decode_block(x + row * D + kc * 128 + kt * 8, src + o);
                        if (std::memcmp(src + o, ref + o, 9)) diff++;
                    }
            }
        }
    return diff;
}

/// bf16 x [T][1024] -> a column slab (u16 view): column c, chunk 2 s + j = [r 4][16 rows][64 columns 512 j + 64 c ...];
/// strips s < SP (rows of strips >= S and rows >= T are zero)
inline void pack_slab(u16* g, const u16* x, int T, uint32_t S, uint32_t SP) {
    for (uint32_t c = 0; c < 8; c++)
        for (uint32_t s = 0; s < SP; s++)
            for (uint32_t j = 0; j < 2; j++)
                for (uint32_t r = 0; r < 4; r++)
                    for (uint32_t i = 0; i < 16; i++) {
                        u16* d = g + 2 * ((size_t)c * bf::SLAB_COL_WORDS + (2 * s + j) * bf::SLAB_WORDS + r * 512) + 64 * i;
                        const size_t row = strip_row(S, r, s, i);
                        if (s < S && (int)row < T)
                            std::memcpy(d, x + row * D + 512 * j + 64 * c, 128);
                        else
                            std::memset(d, 0, 128);
                    }
}

/// a column slab -> bf16 x [T][1024]
inline void unpack_slab(u16* x, const u16* g, int T, uint32_t S) {
    for (uint32_t c = 0; c < 8; c++)
        for (uint32_t s = 0; s < S; s++)
            for (uint32_t j = 0; j < 2; j++)
                for (uint32_t r = 0; r < 4; r++)
                    for (uint32_t i = 0; i < 16; i++) {
                        const size_t row = strip_row(S, r, s, i);
                        if ((int)row >= T) continue;
                        std::memcpy(x + row * D + 512 * j + 64 * c, g + 2 * ((size_t)c * bf::SLAB_COL_WORDS + (2 * s + j) * bf::SLAB_WORDS + r * 512) + 64 * i, 128);
                    }
}

/// LN params chunk per array column c: gamma1, beta1, gamma2, beta2 of its 128 columns (512 j + 64 c + i)
inline void pack_params(float* p, const std::vector<float>& g1, const std::vector<float>& b1, const std::vector<float>& g2,
                        const std::vector<float>& b2) {
    const std::vector<float>* v[4] = {&g1, &b1, &g2, &b2};
    for (uint32_t c = 0; c < 8; c++) {
        float* d = p + (size_t)c * bf::CHUNK_WORDS;
        std::memset(d, 0, bf::CHUNK_WORDS * 4);
        for (int a = 0; a < 4; a++)
            for (int j = 0; j < 2; j++)
                for (int i = 0; i < 64; i++) d[128 * a + 64 * j + i] = (*v[a])[512 * j + 64 * c + i];
    }
}

/// the ring item of an LN pass: the params chunk (both parities), then R chunks (and Y chunks, residual) from slabs
inline bf::item_t ln_item(size_t param_words, size_t r_slab, int y_slab, uint32_t SP) {
    bf::item_t it;
    it.parts = 2;
    for (uint32_t c = 0; c < 8; c++)
        for (uint32_t par = 0; par < 2; par++) {
            bf::stream_t p;
            p.arg = bf::ARG_P;
            p.off = param_words + (size_t)c * bf::CHUNK_WORDS;
            p.n = 1;
            it.s[c][par][0] = p;
            if (y_slab >= 0)
                it.s[c][par][1] = bf::slab_stream(par ? (size_t)y_slab : r_slab, c, par, 2 * SP, false);
            else
                it.s[c][par][1] = bf::slab_stream(r_slab, c, par, SP, true);
        }
    return it;
}

struct rig_t {
    npu_t& npu;
    layer_t& L;
    int layer;
    buffer<u8> G, P;
    buffer<u8>* wbo = nullptr;   //!< weights override (K blocks)
    std::map<std::string, std::unique_ptr<npu_app>> apps;
    size_t slab_words(int i) const { return (size_t)i * bf::SLAB_WORDS_ALL; }
    u16* slab(int i) { return (u16*)(G.data() + (size_t)i * SLAB_BYTES); }

    npu_app& app(const std::string& key, uint32_t S, const std::vector<bf::pass_t>& passes, uint32_t read_at, uint32_t read_bytes) {
        auto it = apps.find(key);
        if (it != apps.end()) return *it->second;
        auto a = std::make_unique<npu_app>(npu.mgr->create_app());
        bf::flow_t f(a->seq(), S, 8 * OUT_PITCH / 4);
        f.passes = passes;
        f.gen(npu.merge, 0, 0, 0, read_at, read_bytes, OUT_PITCH);
        return *apps.emplace(key, std::move(a)).first->second;
    }
    double run(npu_app& a, const char* what) {
        G.sync_to_device();
        P.sync_to_device();
        const auto t0 = clk::now();
        xrt::run r = a.create_run(npu.out, npu.in, wbo ? *wbo : L.wbo, G, P);
        run_wait(r, what);
        const double ms = ms_since(t0);
        npu.out.sync_from_device();
        G.sync_from_device();
        return ms;
    }
};

static void report(const char* what, const std::vector<float>& a, const std::vector<float>& ref, size_t diff, size_t n_units) {
    const err_t e = compare(a.data(), ref.data(), a.size());
    std::printf("  %-34s rel L2 %.3e cos %.8f | %zu of %zu differ\n", what, e.rel, e.cos, diff, n_units);
}

/// LN pass checks at T rows of x (and y for the residual), block L's LayerNorm params
static void check_ln(rig_t& rig, const std::vector<float>& x, const std::vector<float>& y, int T, int ln1, int ln2) {
    layer_t& L = rig.L;
    const uint32_t S = strips_for(T), SP = bf::ln_strips(S);
    std::vector<u16> xb((size_t)T * D), yb((size_t)T * D);
    for (size_t i = 0; i < xb.size(); i++) xb[i] = f2bf(x[i]), yb[i] = f2bf(y[i]);
    pack_slab(rig.slab(0), xb.data(), T, S, SP);
    pack_slab(rig.slab(1), yb.data(), T, S, SP);
    pack_params((float*)rig.P.data(), L.ln_g[ln1], L.ln_b[ln1], L.ln_g[ln2], L.ln_b[ln2]);
    const uint32_t xa_bytes = S * 4 * 2304;
    std::vector<u8> ref(8 * OUT_PITCH);
    std::vector<float> got((size_t)T * D), want((size_t)T * D);
    std::vector<u16> hb((size_t)T * D);
    for (int flags = 0; flags < 4; flags++) {
        if (flags == 2) continue;
        bf::pass_t p;
        p.prod.act = bf::MODE_LN;
        p.ln_flags = flags;
        p.ln_scale = 0.5f;
        p.item = ln_item(0, rig.slab_words(0), flags ? (int)rig.slab_words(1) : -1, SP);
        if (flags) p.readback_rn = (int)rig.slab_words(2);
        std::memset(rig.slab(2), 0, SLAB_BYTES);
        npu_app& a = rig.app("ln/" + std::to_string(flags) + "/" + std::to_string(T), S, {p}, bf::MT_XA, xa_bytes);
        std::vector<double> ms;
        for (int i = 0; i < 4; i++) ms.push_back(rig.run(a, "ln"));
        // host: residual (bf16), LN (bf16) [, second LN]
        std::vector<float> r = x;
        for (auto& v : r) v = rbf(v);
        if (flags) residual(r.data(), yb.data(), T, 0.5f);
        std::vector<float> res_ref = r;
        layer_norm(r.data(), T, L.ln_g[ln1], L.ln_b[ln1], hb.data(), D);
        if (flags & 2) {
            for (size_t i = 0; i < hb.size(); i++) r[i] = bf2f(hb[i]);
            res_ref = r;
            layer_norm(r.data(), T, L.ln_g[ln2], L.ln_b[ln2], hb.data(), D);
        }
        std::printf("LN pass flags %d (%s), T %d S %u: run %.3f ms (median of 3 after a warm-up)\n", flags,
                    flags == 0 ? "LN only" : flags == 1 ? "R + 0.5 Y, LN" : "R + 0.5 Y, LN, LN", T, S, median({ms[1], ms[2], ms[3]}));
        pack_xa(ref.data(), OUT_PITCH, hb.data(), T, S);
        const size_t d = unpack_xa(got.data(), rig.npu.out.data(), ref.data(), OUT_PITCH, T, S);
        unpack_xa(want.data(), ref.data(), ref.data(), OUT_PITCH, T, S);
        report("bfp16 x of the next product", got, want, d, (size_t)T * D / 8);
        if (flags) {
            std::vector<u16> rb((size_t)T * D);
            unpack_slab(rb.data(), rig.slab(2), T, S);
            size_t dr = 0;
            for (size_t i = 0; i < rb.size(); i++) {
                got[i] = bf2f(rb[i]);
                dr += rb[i] != f2bf(res_ref[i]);
            }
            report(flags & 2 ? "LN 1 output (bf16, residual out)" : "residual R + 0.5 Y (bf16)", got, res_ref, dr, rb.size());
        }
        std::fflush(stdout);
    }
}


/// product p of the block as a pass: block L's weights (as packed in L.wbo), x from XA in the LN layout when x_xa
static bf::pass_t prod_pass(const npu_t& npu, int p, bool x_xa, int readback_y = -1, int block = 0, size_t stream_chunks = 0) {
    if (!stream_chunks) stream_chunks = npu.stream_chunks;
    bf::pass_t ps;
    ps.prod = flow_prod(p);
    ps.x_xa = x_xa;
    ps.readback_y = readback_y;
    for (uint32_t c = 0; c < 8; c++)
        for (uint32_t par = 0; par < 2; par++) {
            bf::stream_t& t = ps.item.s[c][par][0];
            t.arg = bf::ARG_W;
            t.off = ((size_t)c * 2 + par) * stream_chunks * bf::CHUNK_WORDS + ((size_t)block * npu.g0[NPROD] + npu.g0[p]) / 2 * bf::CHUNK_WORDS;
            t.n = (uint32_t)(chunks_of(p) / 2);
        }
    return ps;
}

/// an LN pass with params set `ps` (LayerNorms a, then b), R from slab r, Y from slab y (-1: none), R units to slab rn
static bf::pass_t ln_pass_of(rig_t& rig, int pset, int a, int b, uint32_t flags, float scale, int r, int y, int rn, uint32_t SP) {
    const layer_t& L = rig.L;
    pack_params((float*)rig.P.data() + (size_t)pset * PARAM_WORDS, L.ln_g[a], L.ln_b[a], L.ln_g[b], L.ln_b[b]);
    bf::pass_t p;
    p.prod.act = bf::MODE_LN;
    p.ln_flags = flags;
    p.ln_scale = scale;
    p.item = ln_item((size_t)pset * PARAM_WORDS, rig.slab_words(r), y >= 0 ? (int)rig.slab_words(y) : -1, SP);
    if (rn >= 0) p.readback_rn = (int)rig.slab_words(rn);
    return p;
}

/// slabs: 0 block input, 1 Y read-backs, 2 / 3 residual stream, 4 block output
enum { SL_IN, SL_Y, SL_RA, SL_RB, SL_OUT, SL_A, SL_G };
constexpr int PS_CONV = 6;   // params sets 6, 7: the conv pass (j 0, 1)

/// conv params per array column c and j: taps (BN scale folded in, fp32) as bf16 splits [9][3][64], BN shift [64]
static void pack_conv_params(float* P, const layer_t& L) {
    for (int j = 0; j < 2; j++)
        for (uint32_t c = 0; c < 8; c++) {
            float* d = P + ((size_t)(PS_CONV + j) * 8 + c) * bf::CHUNK_WORDS;
            std::memset(d, 0, bf::CHUNK_WORDS * 4);
            u16* taps = (u16*)d;
            for (int i = 0; i < 64; i++) {
                const int ch = 512 * j + 64 * c + i;
                for (int k = 0; k < 9; k++) {
                    const float w = L.dw[ch * 9 + k] * L.bn_scale[ch];
                    const u16 hi = f2bf(w), mid = f2bf(w - bf2f(hi)), lo = f2bf(w - bf2f(hi) - bf2f(mid));
                    taps[192 * k + i] = hi;
                    taps[192 * k + 64 + i] = mid;
                    taps[192 * k + 128 + i] = lo;
                }
                d[864 + i] = L.bn_shift[ch];
            }
        }
}

/// the conv pass: GLU input from slabs a and g (the pw1 y read back), T rows
static bf::pass_t conv_pass_of(rig_t& rig, int T) {
    pack_conv_params((float*)rig.P.data(), rig.L);
    const uint32_t S = strips_for(T);
    bf::pass_t p;
    p.prod.act = bf::MODE_CONV;
    p.t_rows = (uint32_t)T;
    p.item.parts = 4;
    for (uint32_t c = 0; c < 8; c++)
        for (uint32_t par = 0; par < 2; par++)
            for (uint32_t j = 0; j < 2; j++) {
                bf::stream_t q;
                q.arg = bf::ARG_P;
                q.off = ((size_t)(PS_CONV + j) * 8 + c) * bf::CHUNK_WORDS;
                q.n = 1;
                p.item.s[c][par][2 * j] = q;
                p.item.s[c][par][2 * j + 1] = bf::slab_stream(rig.slab_words(par ? SL_G : SL_A), c, j, S, true);
            }
    return p;
}

/// conv pass check: pw1 on a loaded x, its y read back as the GLU slabs, the conv pass into XA; vs the host conv
/// module core (conv_core) on the same pw1 y
static void check_conv(rig_t& rig, const std::vector<float>& x, int T) {
    npu_t& npu = rig.npu;
    const uint32_t S = strips_for(T);
    std::vector<u16> xb((size_t)T * D);
    for (size_t i = 0; i < xb.size(); i++) xb[i] = f2bf(x[i]);
    bf::pass_t pw1 = prod_pass(npu, PW1, false, (int)rig.slab_words(SL_A));
    pw1.readback_y2 = (int)rig.slab_words(SL_G);
    const std::string key = "conv/" + std::to_string(T);
    auto it = rig.apps.find(key);
    if (it == rig.apps.end()) {
        auto a = std::make_unique<npu_app>(npu.mgr->create_app());
        bf::flow_t f(a->seq(), S, 8 * OUT_PITCH / 4);
        f.passes = {pw1, conv_pass_of(rig, T)};
        f.gen(npu.merge, bf::bfp16_bytes(D, S), bf::MT_XA, IN_PITCH, bf::MT_XA, S * 4 * 2304, OUT_PITCH);
        it = rig.apps.emplace(key, std::move(a)).first;
    }
    pack_l2(npu.in.data(), IN_PITCH, xb.data(), T, D, D, S);
    npu.in.sync_to_device();
    std::vector<double> ms;
    for (int i = 0; i < 4; i++) ms.push_back(rig.run(*it->second, "conv"));
    std::vector<u16> a((size_t)T * D), g((size_t)T * D), G((size_t)T * 2 * D), cv((size_t)T * D);
    unpack_slab(a.data(), rig.slab(SL_A), T, S);
    unpack_slab(g.data(), rig.slab(SL_G), T, S);
    for (int t = 0; t < T; t++) {
        std::memcpy(&G[(size_t)t * 2 * D], &a[(size_t)t * D], 2 * D);
        std::memcpy(&G[(size_t)t * 2 * D + D], &g[(size_t)t * D], 2 * D);
    }
    conv_core(G.data(), rig.L, T, cv.data());
    std::vector<u8> ref(8 * OUT_PITCH);
    std::vector<float> got((size_t)T * D), want((size_t)T * D);
    pack_xa(ref.data(), OUT_PITCH, cv.data(), T, S);
    const size_t d = unpack_xa(got.data(), npu.out.data(), ref.data(), OUT_PITCH, T, S);
    unpack_xa(want.data(), ref.data(), ref.data(), OUT_PITCH, T, S);
    std::printf("conv pass (pw1 + GLU / dw conv / BN / SiLU), T %d S %u: run %.3f ms (median of 3 after a warm-up)\n", T, S, median({ms[1], ms[2], ms[3]}));
    report("bfp16 x of pw2 vs host conv core", got, want, d, (size_t)T * D / 8);
    {
        // the same with the BN scale folded into the taps (fp32), as the kernel does, and the glu rows from G
        std::vector<float> gl((size_t)T * D);
        for (int t = 0; t < T; t++)
            for (int c = 0; c < D; c++) gl[(size_t)t * D + c] = rbf(bf2f(G[(size_t)t * 2 * D + c]) * sigm(bf2f(G[(size_t)t * 2 * D + D + c])));
        for (int t = 0; t < T; t++)
            for (int c = 0; c < D; c++) {
                double acc = rig.L.bn_shift[c];
                for (int k = 0; k < 9; k++) {
                    const int tt = t + k - 4;
                    if (tt >= 0 && tt < T) acc += (double)gl[(size_t)tt * D + c] * (rig.L.dw[c * 9 + k] * rig.L.bn_scale[c]);
                }
                const float v = rbf((float)acc);
                cv[(size_t)t * D + c] = f2bf((float)(v / (1.0 + std::exp(-(double)v))));
            }
        pack_xa(ref.data(), OUT_PITCH, cv.data(), T, S);
        const size_t d2 = unpack_xa(got.data(), npu.out.data(), ref.data(), OUT_PITCH, T, S);
        unpack_xa(want.data(), ref.data(), ref.data(), OUT_PITCH, T, S);
        report("vs fp64 folded-BN host (diagnostic)", got, want, d2, (size_t)T * D / 8);
        if (getenv("BF_DIAG")) {
            std::printf("  rows with differences (row: count, max rel):");
            for (int t = 0; t < T; t++) {
                int n = 0;
                double mx = 0;
                for (int c = 0; c < D; c++) {
                    const double a = got[(size_t)t * D + c], b = want[(size_t)t * D + c];
                    if (a != b) n++, mx = std::max(mx, std::fabs(a - b) / std::max(1e-6, std::fabs(b)));
                }
                if (n) std::printf(" %d:%d/%.1e", t, n, mx);
            }
            std::printf("\n");
            for (int t : {0, 1, 100})
                for (int c = 0; c < D; c++)
                    if (got[(size_t)t * D + c] != want[(size_t)t * D + c])
                        std::printf("  row %d ch %d: npu %.6g host %.6g | G a %.6g gate %.6g\n", t, c, got[(size_t)t * D + c], want[(size_t)t * D + c],
                                    bf2f(G[(size_t)t * 2 * D + c]), bf2f(G[(size_t)t * 2 * D + D + c]));
        }
    }
    std::fflush(stdout);
}

/// LN (residual) -> o product with x from XA (variant 2: o, LN, o) -> o's bf16 y; vs the fp64 product of the host LN
static void check_ln_prod(rig_t& rig, const std::vector<float>& x, const std::vector<float>& y, int T, int ln1) {
    layer_t& L = rig.L;
    const uint32_t S = strips_for(T), SP = bf::ln_strips(S);
    std::vector<u16> xb((size_t)T * D), yb((size_t)T * D), hb((size_t)T * D);
    for (size_t i = 0; i < xb.size(); i++) xb[i] = f2bf(x[i]), yb[i] = f2bf(y[i]);
    pack_slab(rig.slab(0), xb.data(), T, S, SP);
    pack_slab(rig.slab(1), yb.data(), T, S, SP);
    pack_params((float*)rig.P.data(), L.ln_g[ln1], L.ln_b[ln1], L.ln_g[ln1], L.ln_b[ln1]);
    std::vector<u8> ref(8 * OUT_PITCH);
    std::vector<float> got((size_t)T * D), want((size_t)T * D);
        // LN (flags 1) -> o product with x from XA -> its bf16 y read back; vs the fp64 product of the host LN's bfp16
    bf::pass_t p;
    p.prod.act = bf::MODE_LN;
    p.ln_flags = 1;
    p.ln_scale = 0.5f;
    p.item = ln_item(0, rig.slab_words(0), (int)rig.slab_words(1), SP);
    bf::pass_t o = prod_pass(rig.npu, O, true);
    std::vector<bf::pass_t> ps = {p, o};
    if (getenv("BF_LN_PROD") == std::string("2")) ps = {o, p, o};
    npu_app& a = rig.app("lnprod/" + std::string(getenv("BF_LN_PROD")) + std::to_string(T), S, ps, bf::MT_Y, bf::bf16_bytes(D, S));
    rig.run(a, "lnprod");
    std::vector<float> r = x;
    for (auto& v : r) v = rbf(v);
    residual(r.data(), yb.data(), T, 0.5f);
    layer_norm(r.data(), T, L.ln_g[ln1], L.ln_b[ln1], hb.data(), D);
    pack_xa(ref.data(), OUT_PITCH, hb.data(), T, S);
    unpack_xa(want.data(), ref.data(), ref.data(), OUT_PITCH, T, S);
    const auto yr = host_product(want, w_bfp16(L.W[O]), T, D, D);
    std::vector<u16> yo((size_t)T * D);
    unpack_l2_bf16(yo.data(), rig.npu.out.data(), OUT_PITCH, T, D, S);
    for (size_t i = 0; i < yo.size(); i++) got[i] = bf2f(yo[i]);
    const err_t e = compare(got.data(), yr.data(), got.size());
    std::printf("LN (residual) -> o product, T %d: rel %.3e cos %.7f\n", T, e.rel, e.cos);
    if (getenv("BF_DIAG"))
        for (int t0 = 0; t0 < T; t0 += 16) {
            std::printf("  rows %3d ", t0);
            for (int c0 = 0; c0 < D; c0 += 64) {
                double se = 0, sr = 0;
                for (int t = t0; t < std::min(T, t0 + 16); t++)
                    for (int n = c0; n < c0 + 64; n++) se += std::pow(got[(size_t)t * D + n] - yr[(size_t)t * D + n], 2), sr += std::pow(yr[(size_t)t * D + n], 2);
                const double rel = std::sqrt(se / std::max(sr, 1e-30));
                std::printf("%c", rel < 1e-2 ? '.' : rel < 0.3 ? 'o' : 'X');
            }
            std::printf("\n");
        }
}

/// two runs of block L on x [T][1024] (fp32 in, bf16-valued out): LayerNorms, residual adds and the 8 products on the
/// array, also the conv module's GLU + depthwise conv + BN + SiLU; the attention core on the host (between the runs). ms: run times.
static void block_on_array(rig_t& rig, std::vector<float>& x, int T, const std::vector<float>& pe, double ms[4], const std::string& tag) {
    npu_t& npu = rig.npu;
    layer_t& L = rig.L;
    const uint32_t S = strips_for(T), SP = bf::ln_strips(S);
    std::vector<u16> xb((size_t)T * D);
    for (size_t i = 0; i < xb.size(); i++) xb[i] = f2bf(x[i]);
    pack_slab(rig.slab(SL_IN), xb.data(), T, S, SP);
    const int Y = (int)rig.slab_words(SL_Y);
    auto run = [&](const std::string& key, const std::vector<bf::pass_t>& passes, const u16* load, uint32_t read_at, uint32_t read_bytes) {
        auto it = rig.apps.find(key);
        if (it == rig.apps.end()) {
            auto a = std::make_unique<npu_app>(npu.mgr->create_app());
            bf::flow_t f(a->seq(), S, 8 * OUT_PITCH / 4);
            f.passes = passes;
            f.gen(npu.merge, load ? bf::bfp16_bytes(D, S) : 0, bf::MT_XA, IN_PITCH, read_at, read_bytes, OUT_PITCH);
            it = rig.apps.emplace(key, std::move(a)).first;
        }
        if (load) {
            pack_l2(npu.in.data(), IN_PITCH, load, T, D, D, S);
            npu.in.sync_to_device();
        }
        return rig.run(*it->second, key.c_str());
    };
    // run A: LN ff1, ff1 up + down, residual 0.5 + LN att, qkv
    std::vector<u16> qkv((size_t)T * 3 * D);
    ms[0] = run("A" + tag, {ln_pass_of(rig, 0, 0, 0, 0, 1.f, SL_IN, -1, -1, SP), prod_pass(npu, FF1U, true), prod_pass(npu, FF1D, false, Y),
                            ln_pass_of(rig, 1, 1, 1, 1, 0.5f, SL_IN, SL_Y, SL_RA, SP), prod_pass(npu, QKV, true)},
                nullptr, bf::MT_BIG, bf::bf16_bytes(3 * D, S));
    unpack_l2_bf16(qkv.data(), npu.out.data(), OUT_PITCH, T, 3 * D, S);
    if (getenv("BF_STOP_A")) {
        std::vector<u16> yb((size_t)T * D), rb((size_t)T * D);
        unpack_slab(yb.data(), rig.slab(SL_Y), T, S);
        unpack_slab(rb.data(), rig.slab(SL_RA), T, S);
        std::vector<float> r(x), got((size_t)T * D);
        for (auto& v : r) v = rbf(v);
        residual(r.data(), yb.data(), T, 0.5f);
        size_t bad = 0;
        for (size_t i = 0; i < got.size(); i++) got[i] = bf2f(rb[i]), bad += rb[i] != f2bf(r[i]);
        const err_t e = compare(got.data(), r.data(), got.size());
        std::printf("run A: residual slab vs x + 0.5 (read-back y): rel %.3e, %zu differ\n", e.rel, bad);
        {
            // ff1 y vs E2b1b's product chain on the host LN of x (loaded), and qkv vs E2b1b's qkv on the host LN att
            std::vector<float> xr(x);
            for (auto& v : xr) v = rbf(v);
            std::vector<u16> ln((size_t)T * D), ye((size_t)T * D), qe((size_t)T * 3 * D);
            layer_norm(xr.data(), T, L.ln_g[0], L.ln_b[0], ln.data(), D);
            const u8* o = npu.run_io(L, "chkA/ff1", npu.run_of(FF1U, {flow_prod(FF1U), flow_prod(FF1D)}, S), ln.data(), T, D, bf::MT_Y, bf::bf16_bytes(D, S));
            unpack_l2_bf16(ye.data(), o, OUT_PITCH, T, D, S);
            std::vector<float> a1((size_t)T * D), b1((size_t)T * D);
            for (size_t i = 0; i < a1.size(); i++) a1[i] = bf2f(yb[i]), b1[i] = bf2f(ye[i]);
            std::printf("run A: ff1 y (glue flow) vs E2b1b chain on host LN: rel %.3e\n", compare(a1.data(), b1.data(), a1.size()).rel);
            layer_norm(r.data(), T, L.ln_g[1], L.ln_b[1], ln.data(), D);
            o = npu.run_io(L, "chkA/qkv", npu.run_of(QKV, {flow_prod(QKV)}, S), ln.data(), T, D, bf::MT_BIG, bf::bf16_bytes(3 * D, S));
            unpack_l2_bf16(qe.data(), o, OUT_PITCH, T, 3 * D, S);
            std::vector<float> a2(qe.size()), b2(qe.size());
            for (size_t i = 0; i < a2.size(); i++) a2[i] = bf2f(qkv[i]), b2[i] = bf2f(qe[i]);
            std::printf("run A: qkv (glue flow) vs E2b1b qkv on host LN att: rel %.3e\n", compare(a2.data(), b2.data(), a2.size()).rel);
        }
        for (int t = 0; t < T; t += 16) {
            size_t n = 0;
            for (int c = 0; c < D; c++) n += rb[(size_t)t * D + c] != f2bf(r[(size_t)t * D + c]);
            std::printf(" %d:%zu", t, n);
        }
        std::printf("\n");
        std::exit(0);
    }
    const int P = 2 * T - 1;
    std::vector<u16> Rb((size_t)P * D), ao((size_t)T * D);
#pragma omp parallel for
    for (int r = 0; r < P; r++)
        for (int o = 0; o < D; o++) {
            float a = 0;
            for (int k = 0; k < D; k++) a += pe[(size_t)r * D + k] * L.Wpos[(size_t)o * D + k];
            Rb[(size_t)r * D + o] = f2bf(a);
        }
    const auto ta = clk::now();
    attention(qkv.data(), Rb.data(), L, T, ao.data());
    ms[2] = ms_since(ta);
    // run B: o, residual + LN conv, pw1 (y read back as the GLU slabs), conv pass, pw2, residual + LN ff2, ff2 up + down,
    // residual 0.5 + LN out (+ the next block's LN ff1)
    bf::pass_t pw1 = prod_pass(npu, PW1, true, (int)rig.slab_words(SL_A));
    pw1.readback_y2 = (int)rig.slab_words(SL_G);
    std::vector<bf::pass_t> passes_b = {prod_pass(npu, O, false, Y), ln_pass_of(rig, 2, 2, 2, 1, 1.f, SL_RA, SL_Y, SL_RB, SP), pw1, conv_pass_of(rig, T),
                                        prod_pass(npu, PW2, true, Y), ln_pass_of(rig, 3, 3, 3, 1, 1.f, SL_RB, SL_Y, SL_RA, SP), prod_pass(npu, FF2U, true),
                                        prod_pass(npu, FF2D, false, Y), ln_pass_of(rig, 4, 4, 0, 3, 0.5f, SL_RA, SL_Y, SL_OUT, SP)};
    const int upto = getenv("BF_B_UPTO") ? std::atoi(getenv("BF_B_UPTO")) : 0;   // diagnostic: run B cut after this many passes
    std::vector<u16> ra_before((size_t)T * D);
    unpack_slab(ra_before.data(), rig.slab(SL_RA), T, S);
    if (upto) passes_b.resize(upto);
    ms[1] = run("B" + tag + (upto ? "/u" + std::to_string(upto) : ""), passes_b, ao.data(), upto ? bf::MT_XA : 0, upto ? S * 4 * 2304 : 0);
    if (upto) {
        auto slab_f = [&](int i) {
            std::vector<u16> v((size_t)T * D);
            unpack_slab(v.data(), rig.slab(i), T, S);
            return v;
        };
        auto cmp = [&](const char* what, const std::vector<u16>& got, const std::vector<float>& ref) {
            size_t bad = 0;
            std::vector<float> g((size_t)T * D);
            for (size_t i = 0; i < g.size(); i++) g[i] = bf2f(got[i]), bad += got[i] != f2bf(ref[i]);
            std::printf("  run B upto %d: %-28s rel %.3e, %zu differ\n", upto, what, compare(g.data(), ref.data(), g.size()).rel, bad);
        };
        const auto yv = slab_f(SL_Y);
        std::vector<float> r((size_t)T * D);
        if (upto == 2) {
            for (size_t i = 0; i < r.size(); i++) r[i] = bf2f(ra_before[i]);
            residual(r.data(), yv.data(), T, 1.f);
            cmp("RB = RA + o y", slab_f(SL_RB), r);
            std::vector<u16> hb((size_t)T * D);
            layer_norm(r.data(), T, L.ln_g[2], L.ln_b[2], hb.data(), D);
            std::vector<u8> ref(8 * OUT_PITCH);
            std::vector<float> got((size_t)T * D), want((size_t)T * D);
            pack_xa(ref.data(), OUT_PITCH, hb.data(), T, S);
            const size_t d = unpack_xa(got.data(), npu.out.data(), ref.data(), OUT_PITCH, T, S);
            unpack_xa(want.data(), ref.data(), ref.data(), OUT_PITCH, T, S);
            std::printf("  run B upto 2: XA = LN conv(RB) rel %.3e, %zu blocks differ\n", compare(got.data(), want.data(), got.size()).rel, d);
        }
        if (upto == 4) {
            const auto a = slab_f(SL_A), g = slab_f(SL_G);
            std::vector<u16> G((size_t)T * 2 * D), cv((size_t)T * D);
            for (int t = 0; t < T; t++) {
                std::memcpy(&G[(size_t)t * 2 * D], &a[(size_t)t * D], 2 * D);
                std::memcpy(&G[(size_t)t * 2 * D + D], &g[(size_t)t * D], 2 * D);
            }
            conv_core(G.data(), L, T, cv.data());
            std::vector<u8> ref(8 * OUT_PITCH);
            std::vector<float> got((size_t)T * D), want((size_t)T * D);
            pack_xa(ref.data(), OUT_PITCH, cv.data(), T, S);
            const size_t d = unpack_xa(got.data(), npu.out.data(), ref.data(), OUT_PITCH, T, S);
            unpack_xa(want.data(), ref.data(), ref.data(), OUT_PITCH, T, S);
            std::printf("  run B upto 4: XA = conv core(pw1 y) rel %.3e, %zu blocks differ\n", compare(got.data(), want.data(), got.size()).rel, d);
        }
        auto e2b1b = [&](int p, const std::vector<u16>& xin, int N) {
            std::vector<u16> ye((size_t)T * N);
            const u8* o = npu.run_io(L, "chkB/" + std::to_string(p), npu.run_of(p, {flow_prod(p)}, S), xin.data(), T, D, flow_prod(p).y_at, bf::bf16_bytes(N, S));
            unpack_l2_bf16(ye.data(), o, OUT_PITCH, T, N, S);
            return ye;
        };
        if (upto == 1) {
            const auto ye = e2b1b(O, ao, D);
            std::vector<float> e(ye.size());
            for (size_t i = 0; i < e.size(); i++) e[i] = bf2f(ye[i]);
            cmp("o y vs E2b1b o", yv, e);
        }
        if (upto == 3) {
            const auto rb = slab_f(SL_RB);
            for (size_t i = 0; i < r.size(); i++) r[i] = bf2f(rb[i]);
            std::vector<u16> hb((size_t)T * D);
            layer_norm(r.data(), T, L.ln_g[2], L.ln_b[2], hb.data(), D);
            const auto ye = e2b1b(PW1, hb, 2 * D);
            std::vector<float> ea((size_t)T * D), eg((size_t)T * D);
            for (int t = 0; t < T; t++)
                for (int c = 0; c < D; c++) ea[(size_t)t * D + c] = bf2f(ye[(size_t)t * 2 * D + c]), eg[(size_t)t * D + c] = bf2f(ye[(size_t)t * 2 * D + D + c]);
            cmp("pw1 a vs E2b1b pw1", slab_f(SL_A), ea);
            cmp("pw1 gate vs E2b1b pw1", slab_f(SL_G), eg);
        }
        if (upto == 9) {
            const auto ra = slab_f(SL_RA);
            for (size_t i = 0; i < r.size(); i++) r[i] = bf2f(ra[i]);
            residual(r.data(), yv.data(), T, 0.5f);
            std::vector<u16> hb((size_t)T * D);
            layer_norm(r.data(), T, L.ln_g[4], L.ln_b[4], hb.data(), D);
            std::vector<float> o((size_t)T * D);
            for (size_t i = 0; i < o.size(); i++) o[i] = bf2f(hb[i]);
            cmp("OUT = LN out(RA + 0.5 y)", slab_f(SL_OUT), o);
        }
        if (upto == 6) {
            const auto rb = slab_f(SL_RB);
            for (size_t i = 0; i < r.size(); i++) r[i] = bf2f(rb[i]);
            residual(r.data(), yv.data(), T, 1.f);
            cmp("RA = RB + pw2 y", slab_f(SL_RA), r);
        }
        std::exit(0);
    }
    unpack_slab(xb.data(), rig.slab(SL_OUT), T, S);
    for (size_t i = 0; i < xb.size(); i++) x[i] = bf2f(xb[i]);
}

/// accuracy of block_on_array at blocks `layers` of a chunk, vs the golden, the engine's fp32 host block and E2b1b's
/// products-on-the-array block (host glue)
static void check_blocks(rig_t& rig, parakeet_tdt_encoder& host_enc, const std::string& inputs, const std::string& goldens, const std::string& cid) {
    const auto in = npz::load(inputs + "/" + cid + ".npz");
    const auto gold = npz::load(goldens + "/" + cid + ".npz");
    const int k = rig.layer;
    auto x = in.at("in" + std::to_string(k)).as<float>();
    const int T = (int)(x.size() / D);
    if (strips_for(T) > bf::MAX_STRIPS) {
        std::printf("%s: T %d > 384, skipped (one round only)\n", cid.c_str(), T);
        return;
    }
    std::vector<float> pe;
    host_enc.positions(T, pe);
    std::vector<float> xh = x, xe = x;
    host_enc.block(k, xh.data(), T, pe.data());
    npu_block(rig.npu, rig.L, xe.data(), T, pe);
    double ms[4];
    block_on_array(rig, x, T, pe, ms, "/" + std::to_string(T));
    const auto g = gold.at("block" + std::to_string(k)).as<float>();
    const err_t eg = compare(x.data(), g.data(), x.size()), eh = compare(x.data(), xh.data(), x.size()), ee = compare(x.data(), xe.data(), x.size()),
                eeg = compare(xe.data(), g.data(), x.size());
    std::printf("%-30s T %3d block %2d | glue on array vs golden rel %.2e cos %.7f | vs host fp32 %.2e | vs host-glue flow %.2e | host-glue flow vs golden %.2e\n",
                cid.c_str(), T, k, eg.rel, eg.cos, eh.rel, ee.rel, eeg.rel);
    std::fflush(stdout);
}

/// timing: K blocks per run with every pass of the block on the array except the attention core (o reads a stale x),
/// blocks 0 .. K - 1's real weights; vs the same runs with the products only. T rows, medians of iters runs.
static void time_blocks(rig_t& rig, const parakeet_tdt_cpu::safetensors_file& st, parakeet_tdt_encoder& host_enc, const std::vector<int>& Ks,
                        const std::vector<int>& Ts, uint32_t iters) {
    npu_t& npu = rig.npu;
    // the fallback flow: 2 runs per block (attention core on the host between them); the engine's fp32 attention core
    for (int T : Ts) {
        std::vector<float> x0((size_t)T * D), pe;
        for (size_t i = 0; i < x0.size(); i++) x0[i] = 0.3f + std::sin(0.37f * (float)i) * (1.f + (float)(i % 97) / 13.f);
        host_enc.positions(T, pe);
        std::vector<double> a, b, h, e;
        for (uint32_t i = 0; i <= iters; i++) {
            std::vector<float> x = x0;
            double ms[4];
            block_on_array(rig, x, T, pe, ms, "/t" + std::to_string(T));
            x = x0;
            const double before = host_enc.last_timing().attn;
            host_enc.block(rig.layer, x.data(), T, pe.data());
            if (!i) continue;
            a.push_back(ms[0]);
            b.push_back(ms[1]);
            h.push_back(ms[2]);
            e.push_back(1e3 * (host_enc.last_timing().attn - before));
        }
        const uint32_t S = strips_for(T);
        const double rt = 8.0 * bf::bf16_bytes(3 * D, S) + 8.0 * bf::bfp16_bytes(D, S);
        std::printf("T %3d 2-run flow per block: run A %.3f ms + run B %.3f ms; host attention core: engine fp32 %.3f ms (PARAKEET_THREADS %s), "
                    "test's NPU-numerics reference %.3f ms; host round trip %.2f MB (qkv bf16 out, o x bfp16 in)\n",
                    T, median(a), median(b), median(e), getenv("PARAKEET_THREADS") ? getenv("PARAKEET_THREADS") : "default", median(h), rt / 1e6);
        std::fflush(stdout);
    }
    const int Kmax = *std::max_element(Ks.begin(), Ks.end());
    buffer<u8> wb = pack_blocks(npu, st, 0, Kmax);
    rig.wbo = &wb;
    const size_t stream = (size_t)Kmax * npu.g0[NPROD] / 2;
    for (int T : Ts) {
        const uint32_t S = strips_for(T), SP = bf::ln_strips(S);
        for (int K : Ks)
            for (int level = 3; level >= 0; level--) {
                // level 0: products only; 1: + the read-backs; 2: + the LN passes; 3: + the conv pass (the whole flow)
                const int glue_on = level >= 2;
                if (level == 1 || level == 2) { if (!getenv("BF_TIME_PARTS")) continue; }
                std::vector<bf::pass_t> ps;
                const int Y = level >= 1 ? (int)rig.slab_words(SL_Y) : -1;
                for (int b = 0; b < K; b++) {
                    auto prod = [&](int p, bool xa, int rb = -1) { return prod_pass(npu, p, xa, level >= 1 ? rb : -1, b, stream); };
                    auto ln = [&](int pset, int a, int c, uint32_t flags, float sc, int r, int y, int rn) {
                        if (glue_on) ps.push_back(ln_pass_of(rig, pset, a, c, flags, sc, r, y, rn, SP));
                    };
                    const int rin = b == 0 ? SL_IN : SL_OUT;
                    if (b == 0) ln(0, 0, 0, 0, 1.f, SL_IN, -1, -1);
                    ps.push_back(prod(FF1U, true));
                    ps.push_back(prod(FF1D, false, Y));
                    ln(1, 1, 1, 1, 0.5f, rin, SL_Y, SL_RA);
                    ps.push_back(prod(QKV, true));
                    ps.push_back(prod(O, false, Y));
                    ln(2, 2, 2, 1, 1.f, SL_RA, SL_Y, SL_RB);
                    bf::pass_t pw1 = prod(PW1, true, (int)rig.slab_words(SL_A));
                    if (level >= 1) pw1.readback_y2 = (int)rig.slab_words(SL_G);
                    ps.push_back(pw1);
                    if (level >= 3) ps.push_back(conv_pass_of(rig, T));
                    ps.push_back(prod(PW2, true, Y));
                    ln(3, 3, 3, 1, 1.f, SL_RB, SL_Y, SL_RA);
                    ps.push_back(prod(FF2U, true));
                    ps.push_back(prod(FF2D, false, Y));
                    ln(4, 4, 0, 3, 0.5f, SL_RA, SL_Y, SL_OUT);
                }
                // DDR bytes per block: ring items (9216 B per chunk, 2 parities, 8 columns) and read-backs (writes)
                double rd = 0, wr = 0;
                for (const auto& p : ps) {
                    rd += 2.0 * 8 * p.item.chunks_per_parity() * bf::CHUNK_WORDS * 4;
                    wr += (p.readback_y >= 0) + (p.readback_y2 >= 0) + (p.readback_rn >= 0) ? 8.0 * 2 * S * 2048 * 4 * ((p.readback_y >= 0) + (p.readback_y2 >= 0) + (p.readback_rn >= 0)) : 0;
                }
                const std::string key = "time/" + std::to_string(T) + "/" + std::to_string(K) + "/" + std::to_string(level);
                auto a = std::make_unique<npu_app>(npu.mgr->create_app());
                bf::flow_t f(a->seq(), S, 8 * OUT_PITCH / 4);
                f.passes = ps;
                f.gen(npu.merge, 0, 0, 0, 0, 0, OUT_PITCH);
                std::vector<double> t;
                for (uint32_t i = 0; i <= iters; i++) {
                    const double ms = rig.run(*a, key.c_str());
                    if (i) t.push_back(ms);
                }
                const double m = median(t);
                std::printf("T %3d K %2d %-14s %3zu passes: %8.3f ms (min %.3f max %.3f) = %.3f ms per block | DDR per block read %.2f MB write %.2f MB = %.1f GB/s\n", T, K,
                            level == 3 ? "whole flow" : level == 2 ? "no conv pass" : level == 1 ? "+ read-backs" : "products only", ps.size(), m, *std::min_element(t.begin(), t.end()), *std::max_element(t.begin(), t.end()),
                            m / K, rd / K / 1e6, wr / K / 1e6, (rd + wr) / m * 1e-6);
                std::fflush(stdout);
            }
    }
    rig.wbo = nullptr;
}

/// the 24-block chain of a chunk on the array (2 runs per block, attention core on the host), from the subsampling
/// golden; every block's real weights; vs the golden at blocks 0, 11, 23
static void check_chain(rig_t& rig, const parakeet_tdt_cpu::safetensors_file& st, parakeet_tdt_encoder& host_enc, const std::string& goldens,
                        const std::string& cid) {
    const auto gold = npz::load(goldens + "/" + cid + ".npz");
    auto x = gold.at("subsampling").as<float>();
    const int T = (int)(x.size() / D);
    if (strips_for(T) > bf::MAX_STRIPS) {
        std::printf("%s: T %d > 384, skipped (one round only)\n", cid.c_str(), T);
        return;
    }
    std::vector<float> pe;
    host_enc.positions(T, pe);
    const int keep = rig.layer;
    for (int k = 0; k < 24; k++) {
        load_layer(rig.L, st, k);
        for (int p = 0; p < NPROD; p++) pack_w(rig.L.wbo.data(), rig.L.W[p].data(), PRODS[p].N, PRODS[p].K, rig.npu.g0[p], rig.npu.stream_chunks);
        rig.L.wbo.sync_to_device();
        rig.layer = k;
        double ms[4];
        block_on_array(rig, x, T, pe, ms, "/" + std::to_string(T));
        if (k == 0 || k == 11 || k == 23) {
            const auto g = gold.at("block" + std::to_string(k)).as<float>();
            const err_t e = compare(x.data(), g.data(), x.size());
            std::printf("%-30s T %3d chain subsampling -> block %2d on the array: vs golden rel %.2e cos %.7f\n", cid.c_str(), T, k, e.rel, e.cos);
            std::fflush(stdout);
        }
    }
    rig.layer = keep;
}

static int glue_main(int argc, char** argv) {
    std::string model, inputs, chunk, xclbin, mode, goldens;
    uint32_t layer, T0, iters;
    std::string time_T, kblocks;
    po::options_description desc("parakeet_tdt block_fused glue test");
    desc.add_options()("help,h", "help")
        ("model", po::value<std::string>(&model)->default_value(""), "model package dir (model.safetensors)")
        ("inputs", po::value<std::string>(&inputs)->default_value(""), "dir of <chunk>.npz: in<k> (empty: synthetic rows)")
        ("chunk", po::value<std::string>(&chunk)->default_value("fleurs_en-short-10"), "chunk files (comma list; ln: the first)")
        ("goldens", po::value<std::string>(&goldens)->default_value(""), "fp32 goldens dir (block mode)")
        ("mode", po::value<std::string>(&mode)->default_value("ln"), "ln: LN pass checks; block: whole blocks (glue on the array, attention / conv core on the host)")
        ("layer", po::value<uint32_t>(&layer)->default_value(11), "block")
        ("T", po::value<uint32_t>(&T0)->default_value(375), "frames (synthetic rows)")
        ("time_T", po::value<std::string>(&time_T)->default_value("375,63"), "time mode: frames")
        ("kblocks", po::value<std::string>(&kblocks)->default_value("1,24"), "time mode: blocks per run")
        ("iters", po::value<uint32_t>(&iters)->default_value(10), "time mode: timed runs")
        ("wait", po::value<int>(&g_wait_mode)->default_value(2), "0: run.wait(timeout), 2: poll run.state()")
        ("xclbin", po::value<std::string>(&xclbin)->default_value("build/xclbins/block_fused.xclbin"), "block_fused xclbin");
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    if (vm.count("help") || model.empty()) {
        std::cout << desc << "\n";
        return model.empty();
    }
    omp_set_num_threads(6);
    setenv("PARAKEET_THREADS", "6", 0);
    const parakeet_tdt_cpu::safetensors_file st(model + "/model.safetensors");
    xrt::device device(0);
    npu_xclbin_manager xmgr(npu_device::device_npu2, &device, false);
    npu_t npu;
    npu.mgr = xmgr.register_xclbin(xclbin);
    npu.io = std::make_unique<npu_app>(npu.mgr->create_app());
    npu.in = npu.io->create_bo_buffer<u8>(8 * IN_PITCH);
    npu.out = npu.io->create_bo_buffer<u8>(8 * OUT_PITCH + 8 * bf::FENCE_WORDS * 4);
    for (int p = 0; p < NPROD; p++) npu.g0[p + 1] = npu.g0[p] + chunks_of(p);
    npu.stream_chunks = npu.g0[NPROD] / 2;
    layer_t L;
    load_layer(L, st, (int)layer);
    L.wbo = npu.io->create_bo_buffer<u8>(8 * 2 * npu.stream_chunks * bf::CHUNK_WORDS * 4);
    for (int p = 0; p < NPROD; p++) pack_w(L.wbo.data(), L.W[p].data(), PRODS[p].N, PRODS[p].K, npu.g0[p], npu.stream_chunks);
    L.wbo.sync_to_device();
    rig_t rig{npu, L, (int)layer, npu.io->create_bo_buffer<u8>(NSLAB * SLAB_BYTES), npu.io->create_bo_buffer<u8>(NPARAM * PARAM_WORDS * 4), {}};
    std::memset(rig.G.data(), 0, NSLAB * SLAB_BYTES);
    std::memset(rig.P.data(), 0, NPARAM * PARAM_WORDS * 4);

    parakeet_tdt_encoder host_enc(st);
    if (mode == "time") {
        auto ints = [](const std::string& a) {
            std::vector<int> v;
            std::stringstream ss(a);
            for (std::string t; std::getline(ss, t, ',');) v.push_back(std::stoi(t));
            return v;
        };
        time_blocks(rig, st, host_enc, ints(kblocks), ints(time_T), iters);
        return 0;
    }
    if (mode == "chain") {
        std::stringstream ss(chunk);
        for (std::string c; std::getline(ss, c, ',');) check_chain(rig, st, host_enc, goldens, c);
        return 0;
    }
    if (mode == "lnprod") {
        std::vector<float> x((size_t)T0 * D), y((size_t)T0 * D);
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = 0.3f + std::sin(0.37f * (float)i) * (1.f + (float)(i % 97) / 13.f);
            y[i] = std::cos(0.11f * (float)i) * (1.f + (float)(i % 31) / 7.f);
        }
        check_ln_prod(rig, x, y, (int)T0, 1);
        return 0;
    }
    if (mode == "blocksyn") {
        // synthetic rows: the glue-on-array block vs E2b1b's host-glue flow (same numerics) and the fp32 host block
        const int T = (int)T0;
        std::vector<float> x((size_t)T * D), pe;
        for (size_t i = 0; i < x.size(); i++) x[i] = 0.3f + std::sin(0.37f * (float)i) * (1.f + (float)(i % 97) / 13.f);
        host_enc.positions(T, pe);
        std::vector<float> xh = x, xe = x;
        host_enc.block((int)layer, xh.data(), T, pe.data());
        npu_block(npu, L, xe.data(), T, pe);
        double ms[4];
        block_on_array(rig, x, T, pe, ms, "/s" + std::to_string(T));
        const err_t ee = compare(x.data(), xe.data(), x.size()), eh = compare(x.data(), xh.data(), x.size()), he = compare(xe.data(), xh.data(), x.size());
        std::printf("synthetic T %3d block %2u | glue on array vs host-glue flow rel %.2e | vs host fp32 %.2e | host-glue flow vs host fp32 %.2e\n", T, layer, ee.rel,
                    eh.rel, he.rel);
        return 0;
    }
    if (mode == "block") {
        std::stringstream ss(chunk);
        for (std::string c; std::getline(ss, c, ',');) check_blocks(rig, host_enc, inputs, goldens, c);
        return 0;
    }
    std::vector<float> x, y;
    int T = (int)T0;
    if (!inputs.empty()) {
        const auto in = npz::load(inputs + "/" + chunk.substr(0, chunk.find(',')) + ".npz");
        x = in.at("in" + std::to_string(layer)).as<float>();
        y = in.at(layer == 23 ? "in0" : "in23").as<float>();
        T = (int)(x.size() / D);
    } else {
        x.resize((size_t)T * D);
        y.resize((size_t)T * D);
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = 0.3f + std::sin(0.37f * (float)i) * (1.f + (float)(i % 97) / 13.f);
            y[i] = std::cos(0.11f * (float)i) * (1.f + (float)(i % 31) / 7.f);
        }
    }
    if (strips_for(T) > bf::MAX_STRIPS) {
        std::printf("T %d > 384: not supported (one round)\n", T);
        return 1;
    }
    std::printf("glue test: block %u, T %d (%s)\n", layer, T, inputs.empty() ? "synthetic rows" : chunk.c_str());
    if (mode == "ln") check_ln(rig, x, y, T, 3, 4);
    if (mode == "conv" || mode == "ln") check_conv(rig, x, T);
    return 0;
}

}  // namespace glue_test
