// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Accuracy and timing of the 1-bit prefill matmul on the Bonsai-8B projection shapes.
// usage: q1_test <xclbin> [iters] [shape filter] [row list, e.g. 512,1024,2048]
// env:   D_FP16=1           random fp16 scales (default: bf16 numbers, as every Bonsai-8B scale is)
//        DUMP_PREFIX=<path>  write every output to <path>_<shape>_L<rows>.bin (bitwise comparison of two builds)
//        SOAK=<n>            n extra runs per case, outputs compared with the first
//        DIAG_N=1            fraction of wrong outputs by n % 64 and by 16-row block (finds layout bugs)
//        R7_REF=1            also (c): the bfp16 x with every scale rounded to 7 significant bits (the Q1_W7 build)
// Weights are random signs and scales packed in the model's layout; x is bf16 with a few large channels.
// References in fp64 on sampled rows: (a) the x the NPU sees (bfp16, pack_x), (b) the bf16 x.
#include <bits/stdc++.h>
#include <stdfloat>
#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/utils.hpp"
#include "lm_config.hpp"
#include "seq_gen.hpp"
#include "pack_x.hpp"
using clk = std::chrono::steady_clock;

static double half_to_double(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24);
    return (h & 0x8000) ? -v : v;
}

static double bf16_bits_to_double(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t double_to_bf16_bits(double v) {
    const std::bfloat16_t b = (std::bfloat16_t)(float)v;
    uint16_t u;
    memcpy(&u, &b, 2);
    return u;
}

// one projection: signs s[n][k] (+1 / -1) and fp16 scales d[n][k / 128]
struct Q1Weights {
    uint32_t Dout, Din;
    std::vector<int8_t> s;
    std::vector<uint16_t> d;
};

static Q1Weights make_weights(uint32_t Dout, uint32_t Din, std::mt19937& rng, bool fp16_d) {
    Q1Weights w{Dout, Din, std::vector<int8_t>((size_t)Dout * Din), std::vector<uint16_t>((size_t)Dout * Din / 128)};
    std::uniform_int_distribution<uint32_t> bit(0, 1);
    for (auto& v : w.s) v = bit(rng) ? 1 : -1;
    std::lognormal_distribution<double> mag(std::log(0.02), 0.5);
    for (auto& v : w.d) {
        double x = mag(rng);
        if (!fp16_d) x = bf16_bits_to_double(double_to_bf16_bits(x));
        const std::float16_t h = (std::float16_t)x;
        memcpy(&v, &h, 2);
        if (!fp16_d && half_to_double(v) != x) throw std::runtime_error("scale not fp16-exact");
    }
    return w;
}

// Bonsai S3 layout: 32 x 256 blocks of 1152 B, band pairs interleaved per column block
static void pack_weights(uint8_t* dst, const Q1Weights& w) {
    const uint32_t cbs = w.Din / 256;
    for (uint32_t band = 0; band < w.Dout / 32; band++)
        for (uint32_t cb = 0; cb < cbs; cb++) {
            uint8_t* blk = dst + ((size_t)(band / 2) * cbs * 2 + cb * 2 + band % 2) * Q1_BLOCK_BYTES;
            uint16_t* scl = (uint16_t*)blk;
            uint32_t* bits = (uint32_t*)(blk + 128);
            for (int g = 0; g < 2; g++)
                for (int r = 0; r < 32; r++) scl[g * 32 + r] = w.d[(size_t)(32 * band + r) * (w.Din / 128) + 2 * cb + g];
            for (int p = 0; p < 32; p++)
                for (int g = 0; g < 2; g++)
                    for (int q = 0; q < 4; q++) {
                        uint32_t word = 0;
                        for (int i = 0; i < 8; i++)
                            for (int j = 0; j < 4; j++) {
                                const size_t n = 32 * band + 8 * q + i, k = 256 * cb + 128 * g + 4 * p + j;
                                if (w.s[n * w.Din + k] > 0) word |= 1u << (4 * i + j);
                            }
                        bits[p * 8 + g * 4 + q] = word;
                    }
        }
}

// d rounded to 7 significant bits, to nearest, ties to even (fenv default mode)
static double round7(double d) {
    if (d == 0) return d;
    int e;
    const double m = std::frexp(d, &e);
    return std::ldexp(std::nearbyint(m * 128), e - 7);
}

// fp64 y[n] for one x row
static void ref_row(double* y, const double* x, const Q1Weights& w, bool r7 = false) {
    const uint32_t G = w.Din / 128;
    #pragma omp parallel for schedule(static)
    for (uint32_t n = 0; n < w.Dout; n++) {
        const int8_t* s = &w.s[(size_t)n * w.Din];
        double acc = 0;
        for (uint32_t g = 0; g < G; g++) {
            double part = 0;
            for (int k = 0; k < 128; k++) part += s[128 * g + k] * x[128 * g + k];
            const double d = half_to_double(w.d[(size_t)n * G + g]);
            acc += part * (r7 ? round7(d) : d);
        }
        y[n] = acc;
    }
}

struct Stats {
    double se = 0, sr = 0, dot = 0, so = 0, maxe = 0;
    size_t n = 0, exact = 0;
    int max_ulp = 0;
    void add(double out, double ref) {
        const double e = out - ref;
        se += e * e; sr += ref * ref; dot += out * ref; so += out * out; n++;
        maxe = std::max(maxe, std::fabs(e));
        const uint16_t rb = double_to_bf16_bits(ref);
        const uint16_t ob = double_to_bf16_bits(out);
        if (rb == ob) exact++;
        auto ord = [](uint16_t b) { return (b & 0x8000) ? -(int)(b & 0x7FFF) : (int)b; };
        max_ulp = std::max(max_ulp, std::abs(ord(rb) - ord(ob)));
    }
    void print(const char* tag) const {
        printf(",%s cos %.9f relL2 %.3e maxerr/rms %.3e bf16_equal %.5f max_ulp %d", tag, dot / std::sqrt(so * sr),
               std::sqrt(se / sr), maxe / std::sqrt(sr / n), (double)exact / n, max_ulp);
    }
};

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: q1_test <xclbin> [iters] [filter] [rows,...]\n"); return 1; }
    const std::string xcl = argv[1];
    const int iters = argc > 2 ? atoi(argv[2]) : 20;
    const std::string filt = argc > 3 ? argv[3] : "";
    std::vector<uint32_t> Ls = {512, 1024, 2048};
    if (argc > 4) {
        Ls.clear();
        std::stringstream ss(argv[4]);
        for (std::string t; std::getline(ss, t, ',');) Ls.push_back(std::stoul(t));
    }
    const bool fp16_d = getenv("D_FP16") && atoi(getenv("D_FP16"));
    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    npu_app_manager* mm = mgr.register_xclbin(xcl);

    struct Shape { const char* name; uint32_t Din, Dout; int act; };
    const std::vector<Shape> shapes = {
        {"qkv", 4096, 6144, 0}, {"o", 4096, 4096, 0}, {"upgate_glu", 4096, 2 * 12288, 3}, {"down", 12288, 4096, 0},
    };
    printf("shape,rows,covered,m,GFLOP,med_us,min_us,TFLOPS,accuracy\n");
    std::mt19937 rng(1234);
    for (const auto& sh : shapes) {
        if (!filt.empty() && std::string(sh.name).find(filt) == std::string::npos) continue;
        const bool glu = sh.act == 3;
        const uint32_t Dy = glu ? sh.Dout / 2 : sh.Dout;
        // GLU: up and gate are separate projections, laid out as the engine does ([up 512 | gate 512] slabs)
        std::vector<Q1Weights> ws;
        if (glu) { ws.push_back(make_weights(Dy, sh.Din, rng, fp16_d)); ws.push_back(make_weights(Dy, sh.Din, rng, fp16_d)); }
        else ws.push_back(make_weights(sh.Dout, sh.Din, rng, fp16_d));
        const size_t wbytes = q1_bytes((size_t)sh.Dout * sh.Din);
        std::vector<uint8_t> wpack(wbytes);
        if (glu) {
            const size_t slab = q1_bytes((size_t)512 * sh.Din);
            std::vector<uint8_t> up(wbytes / 2), gate(wbytes / 2);
            pack_weights(up.data(), ws[0]);
            pack_weights(gate.data(), ws[1]);
            for (size_t s = 0; s < Dy / 512; s++) {
                memcpy(wpack.data() + (2 * s) * slab, up.data() + s * slab, slab);
                memcpy(wpack.data() + (2 * s + 1) * slab, gate.data() + s * slab, slab);
            }
        } else pack_weights(wpack.data(), ws[0]);

        for (uint32_t rows : Ls) {
            const rtm_geometry geo = rtm_pick_geometry(rows);
            npu_app app = mm->create_app();
            gen_dequant_mm_rtm(app.seq(), rows, sh.Din, sh.Dout, 0, 0, sh.act);
            buffer<u8> qw = app.create_bo_buffer<u8>(wbytes);
            buffer<u8> xp = app.create_bo_buffer<u8>(pack_x::bytes(geo.covered, sh.Din));
            buffer<bf16> y = app.create_bo_buffer<bf16>((size_t)geo.covered * Dy);
            memcpy(qw.data(), wpack.data(), wbytes);
            qw.sync_to_device();
            // x: N(0, 1), every 64th channel x X_OUTLIER (default 16); rows past `rows` are zero
            const float outlier = getenv("X_OUTLIER") ? (float)atof(getenv("X_OUTLIER")) : 16.f;
            std::vector<uint16_t> x((size_t)geo.covered * sh.Din, 0);
            std::normal_distribution<float> xd(0.f, 1.f);
            for (size_t r = 0; r < rows; r++)
                for (size_t k = 0; k < sh.Din; k++) {
                    const float v = xd(rng) * (k % 64 == 7 ? outlier : 1.f);
                    x[r * sh.Din + k] = double_to_bf16_bits(v);
                }
            pack_x::pack(xp.data(), x.data(), geo.covered, sh.Din, sh.Din, geo.m);
            xp.sync_to_device();
            y.memset(bf16(0.f));
            y.sync_to_device();
            app(y, xp, qw);
            y.sync_from_device();
            std::vector<bf16> first(y.data(), y.data() + (size_t)geo.covered * Dy);
            if (const char* so = getenv("SOAK")) {
                const int reps = atoi(so);
                size_t bad = 0;
                for (int r = 0; r < reps; r++) {
                    app(y, xp, qw);
                    y.sync_from_device();
                    if (memcmp(first.data(), y.data(), (size_t)rows * Dy * sizeof(bf16))) bad++;
                }
                printf("# soak %s rows=%u reps=%d mismatching=%zu\n", sh.name, rows, reps, bad);
            }
            std::vector<double> t;
            for (int i = 0; i < iters; i++) {
                const auto a = clk::now();
                app(y, xp, qw);
                t.push_back(std::chrono::duration<double, std::micro>(clk::now() - a).count());
            }
            std::sort(t.begin(), t.end());
            const double med = t.empty() ? 0 : t[t.size() / 2], mn = t.empty() ? 0 : t.front();
            if (const char* dp = getenv("DUMP_PREFIX")) {
                const std::string fn = std::string(dp) + "_" + sh.name + "_L" + std::to_string(rows) + ".bin";
                FILE* f = fopen(fn.c_str(), "wb");
                fwrite(first.data(), sizeof(bf16), (size_t)rows * Dy, f);
                fclose(f);
            }
            // sampled rows: 48 spread over the block, plus the last one
            std::vector<uint32_t> sample;
            for (uint32_t i = 0; i < 48; i++) sample.push_back((uint32_t)((uint64_t)i * rows / 48));
            sample.push_back(rows - 1);
            const bool r7 = getenv("R7_REF") && atoi(getenv("R7_REF"));
            Stats sa, sb, sc;
            std::vector<double> xa(sh.Din), xb(sh.Din), ya(sh.Dout), yb(sh.Dout);
            for (uint32_t l : sample) {
                uint8_t blk[9];
                for (uint32_t k = 0; k < sh.Din; k += 8) {
                    pack_x::encode_block(blk, &x[(size_t)l * sh.Din + k]);
                    for (int i = 0; i < 8; i++) xa[k + i] = pack_x::block_value(blk, i);
                }
                for (uint32_t k = 0; k < sh.Din; k++) xb[k] = bf16_bits_to_double(x[(size_t)l * sh.Din + k]);
                for (int pass = 0; pass < (r7 ? 3 : 2); pass++) {
                    const std::vector<double>& xr = pass == 1 ? xb : xa;
                    std::vector<double>& yr = pass == 1 ? yb : ya;
                    Stats& st = pass == 2 ? sc : pass ? sb : sa;
                    ref_row(yr.data(), xr.data(), ws[0], pass == 2);
                    if (glu) {
                        ref_row(yr.data() + Dy, xr.data(), ws[1], pass == 2);
                        for (uint32_t n = 0; n < Dy; n++) {
                            const double u = yr[n], g = yr[Dy + n];
                            yr[n] = u * g / (1.0 + std::exp(-g));
                        }
                    }
                    for (uint32_t n = 0; n < Dy; n++) st.add((double)(float)first[(size_t)l * Dy + n], yr[n]);
                    if (pass == 0 && getenv("DIAG_N")) {
                        // bad fraction per n % 64 (the 64 rows of a core column) and per row block of 16
                        static std::vector<size_t> badn(64), totn(64), badr(32), totr(32);
                        for (uint32_t n = 0; n < Dy; n++) {
                            const bool bad = double_to_bf16_bits(yr[n]) != double_to_bf16_bits((float)first[(size_t)l * Dy + n])
                                && std::fabs((float)first[(size_t)l * Dy + n] - yr[n]) > 0.01 * std::fabs(yr[n]);
                            badn[n % 64] += bad; totn[n % 64]++;
                            badr[(l % 512) / 16] += bad; totr[(l % 512) / 16]++;
                        }
                        if (l == sample.back()) {
                            printf("# bad by n%%64:");
                            for (int i = 0; i < 64; i++) printf(" %.2f", (double)badn[i] / totn[i]);
                            printf("\n# bad by row16 block:");
                            for (int i = 0; i < 32; i++) printf(" %.2f", totr[i] ? (double)badr[i] / totr[i] : -1.0);
                            printf("\n");
                        }
                    }
                }
            }
            const double gf = 2.0 * rows * sh.Din * sh.Dout / 1e9;
            printf("%s,%u,%u,%u,%.2f,%.1f,%.1f,%.2f", sh.name, rows, geo.covered, geo.m, gf, med, mn, med > 0 ? gf / med * 1e3 : 0.0);
            sa.print("(a)bfp16x");
            sb.print("(b)bf16x");
            if (r7) sc.print("(c)bfp16x_r7");
            printf("\n");
            fflush(stdout);
        }
    }
}
