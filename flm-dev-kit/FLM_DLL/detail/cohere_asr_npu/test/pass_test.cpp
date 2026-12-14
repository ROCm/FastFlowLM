// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// The encoder side as one NPU pass (cohere_asr_chain::encode) against the transformers goldens and the host code, then
/// timed against what it replaces.
///   COHERE_ENC_DIR=<folder of cohere_enc.xclbin, .switches, .rtp> ./pass_test MODEL_DIR GOLDENS_DIR [--bench K] CLIP...
/// Per clip, from the golden features (the valid frames):
///   sub     the subsampler alone (encode(SUB)) vs sub.npy / sub_f32.npy
///   enc     the whole pass vs enc.npy / enc_f32.npy
///   ctc     the timestamp head's logits vs ctc.npy, and the host head on the golden block 8 output (its own error)
///   bnd     the boundary head (its input from the pass, its blocks on the host) vs boundary.npy, and the host head on the
///           golden block 18 output
///   k, v    the decoder's cross keys / values vs the host's (decoder code) from enc.npy; bridge.npy vs the host's bridge
///           gives the host's own distance to transformers
///   pcm     with the melfe app: the pass from the clip's samples (meta.json's source, encode_pcm()): its features vs mel.npy
///           and the host's (cohere_asr_mel), its outputs vs the goldens and the feature path's
///   ring    with the dec app too (one context): encode_pcm_to() into a ring slot of a decoder on the same context: the
///           slot's cross rows (k_norm on the NPU) and logits read back vs encode_pcm()'s (k_norm on the host)
/// --bench K: K alternations, the same chunk: (a) today's path: the host subsampler (its products on the NPU), the chain
/// cut at blocks 8 and 18, the final norm, the host heads and the host cross K/V; (b) the pass (CROSS | TIMED) plus the
/// boundary head's blocks on the host. Medians in ms.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "../audio/cohere_asr_encoder.hpp"
#include "../audio/cohere_asr_common.hpp"
#include "../align/cohere_asr_align_heads.hpp"
#include "../audio/cohere_asr_mel.hpp"
#include "wav.hpp"
#include "npu_backend.hpp"
#include "../npu/cohere_asr_dec_chain.hpp"
#include "npy.hpp"

namespace {
using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

struct cmp {
    double cos = 1, min_cos = 1, rel = 0, max_abs = 0;
};
/// a [rows][cols] with row pitch pa against r with pitch pr
cmp compare(const float* a, size_t pa, const float* r, size_t pr, int rows, int cols) {
    cmp c;
    double num = 0, ga = 0, gr = 0, gd = 0;
    for (int i = 0; i < rows; i++) {
        double d = 0, na = 0, nr = 0;
        for (int j = 0; j < cols; j++) {
            const double x = a[(size_t)i * pa + j], y = r[(size_t)i * pr + j];
            d += x * y, na += x * x, nr += y * y, num += (x - y) * (x - y);
            c.max_abs = std::max(c.max_abs, std::fabs(x - y));
        }
        c.min_cos = std::min(c.min_cos, d / (std::sqrt(na * nr) + 1e-30));
        gd += d, ga += na, gr += nr;
    }
    c.cos = gd / (std::sqrt(ga * gr) + 1e-30);
    c.rel = std::sqrt(num / (gr + 1e-30));
    return c;
}
void line(const char* what, const cmp& c, const char* note = "") {
    std::printf("  %-34s cos %.6f  min_cos %.6f  rel %.5f  max|d| %8.4f  %s\n", what, c.cos, c.min_cos, c.rel, c.max_abs, note);
}
/// rows whose argmax agrees
double argmax_agree(const float* a, size_t pa, const float* r, size_t pr, int rows, int cols) {
    int same = 0;
    for (int i = 0; i < rows; i++) {
        const float* x = a + (size_t)i * pa;
        const float* y = r + (size_t)i * pr;
        same += std::max_element(x, x + cols) - x == std::max_element(y, y + cols) - y;
    }
    return (double)same / rows;
}
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

/// the decoder's cross-attention inputs as cohere_asr_decoder does them on the host, from enc [n][768]
struct host_cross {
    cohere_asr_cpu::packed_w bridge;
    std::vector<cohere_asr_cpu::packed_w> k, v;
    std::vector<std::vector<float>> k_norm;
    explicit host_cross(const std::string& weights) {
        using namespace cohere_asr_cpu;
        safetensors_file f(weights);
        const std::string p = "transf_decoder._decoder.";
        bridge = pack_bf16(to_f32(f.get(p + "encoder_bridge.weight")), 1024, 768);
        for (int l = 0; l < 4; l++) {
            const std::string ca = p + "layers." + std::to_string(l) + ".cross_attention.";
            k.push_back(pack_bf16(to_f32(f.get(ca + "k_proj.weight")), 1024, 1024));
            v.push_back(pack_bf16(to_f32(f.get(ca + "v_proj.weight")), 1024, 1024));
            k_norm.push_back(to_f32(f.get(ca + "k_norm.weight")));
        }
    }
    /// br [n][1024]; ck / cv [layer][head][n][128] as floats
    void run(const float* enc, int n, std::vector<float>& br, std::vector<float>& ck, std::vector<float>& cv) const {
        using namespace cohere_asr_cpu;
        const std::vector<float> zero(1024, 0.f);
        br.resize((size_t)n * 1024);
        gemm_bias(enc, n, 768, bridge, zero.data(), 1024, br.data(), false);
        std::vector<float> k((size_t)n * 1024), v((size_t)n * 1024);
        ck.resize((size_t)4 * n * 1024);
        cv.resize((size_t)4 * n * 1024);
        for (int l = 0; l < 4; l++) {
            gemm_bias(br.data(), n, 1024, this->k[l], zero.data(), 1024, k.data(), false);
            gemm_bias(br.data(), n, 1024, this->v[l], zero.data(), 1024, v.data(), false);
            for (int r = 0; r < n; r++)
                for (int h = 0; h < 8; h++) {
                    float* kr = k.data() + (size_t)r * 1024 + h * 128;
                    rms_row(kr, 128, k_norm[l].data(), 2.44140625e-10f, kr);
                    const size_t o = (((size_t)l * 8 + h) * n + r) * 128;
                    for (int i = 0; i < 128; i++) {
                        ck[o + i] = rbf(kr[i]);
                        cv[o + i] = rbf(v[(size_t)r * 1024 + h * 128 + i]);
                    }
                }
        }
    }
};
}  // namespace

int main(int argc, char** argv) {
    using namespace cohere_asr_cpu;
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s MODEL_DIR GOLDENS_DIR [--bench K] CLIP...\n", argv[0]);
        return 2;
    }
    const std::string weights = std::string(argv[1]) + "/model.safetensors";
    int bench = 0, a0 = 3;
    if (std::string(argv[3]) == "--bench") bench = std::atoi(argv[4]), a0 = 5;
    auto t0 = clk::now();
    npu_backend nb(weights);
    if (!nb.chain) throw std::runtime_error("set COHERE_ENC_DIR");
    cohere_asr_chain& chain = *nb.chain;
    cohere_asr_encoder enc(weights, {}, nb.gemm.get(), false, nb.chain.get());
    cohere_asr_align_heads heads(weights, nullptr);   // the host's heads, as the engine runs them today
    const host_cross hc(weights);
    std::printf("load %.1f s\n", since(t0));
    using P = cohere_asr_chain;
    int fails = 0;
    std::unique_ptr<cohere_asr_dec_chain> dec;   // the package has the dec app: a decoder in the same context, 2 slots, ring 3
    const int one_rtp = chain.app_rtp("dec.rtp_dec_rows"), rows_rtp = one_rtp >= 0 ? one_rtp : chain.app_rtp("dec");   // dec_one, or dec_rows
    if (rows_rtp >= 0 && chain.can_encode_pcm()) {
        dec = std::make_unique<cohere_asr_dec_chain>(nb.mgr, nb.dir + "/cohere_enc.switches", weights, 2, nullptr, 3, rows_rtp, one_rtp >= 0);
        std::printf("decoder in the context: %s\n", one_rtp >= 0 ? "dec_one" : "dec_rows");
        chain.attach_decoder(dec.get());
    }
    for (int a = a0; a < argc; a++) {
        const std::string clip = argv[a], dir = std::string(argv[2]) + "/" + clip;
        nlohmann::json meta;
        std::ifstream(dir + "/meta.json") >> meta;
        const npy mel = npy::load(dir + "/mel.npy");
        const int F = meta["bf16"]["valid_frames"].get<int>(), n = cohere_asr_tokens(F);
        auto g = [&](const char* name) { return npy::load(dir + "/" + name + ".npy"); };
        std::printf("\n%s: %d frames, %d tokens\n", clip.c_str(), F, n);

        P::pass_out s;
        chain.encode(mel.data.data(), F, P::SUB, s);
        {
            const npy g16 = g("sub"), g32 = g("sub_f32");
            line("sub vs sub.npy", compare(s.enc.data(), 768, g16.data.data(), 768, n, 768));
            line("sub vs sub_f32.npy", compare(s.enc.data(), 768, g32.data.data(), 768, n, 768));
            line("(floor) sub.npy vs sub_f32.npy", compare(g16.data.data(), 768, g32.data.data(), 768, n, 768));
            std::vector<float> h((size_t)n * 768);
            enc.subsample(mel.data.data(), F, h.data());
            const cmp c = compare(s.enc.data(), 768, h.data(), 768, n, 768);
            line("sub vs the host subsampler", c, c.rel < 0.01 ? "ok" : "FAIL");
            fails += c.rel >= 0.01;
        }

        P::pass_out o;
        auto t1 = clk::now();
        chain.encode(mel.data.data(), F, P::ENC | P::CROSS | P::TIMED, o);
        const double t_first = since(t1);
        const auto tm = chain.last_timing();
        std::printf("  first pass %.0f ms (plan %.0f, device %.0f, host %.0f)\n", t_first * 1e3, tm.plan * 1e3, tm.device * 1e3, tm.host * 1e3);
        {
            const npy g16 = g("enc"), g32 = g("enc_f32");
            line("enc vs enc.npy", compare(o.enc.data(), 768, g16.data.data(), 768, n, 768));
            line("enc vs enc_f32.npy", compare(o.enc.data(), 768, g32.data.data(), 768, n, 768));
            line("(floor) enc.npy vs enc_f32.npy", compare(g16.data.data(), 768, g32.data.data(), 768, n, 768));
            cohere_asr_encoder::output eo;
            enc.encode(mel.data.data(), F, eo, {8, 18});
            line("enc vs today's path (host subsampler)", compare(o.enc.data(), 768, eo.enc.data(), 768, n, 768));
        }
        {
            const npy g16 = g("ctc"), g32 = g("ctc_f32"), h9 = g("hs_09");
            const int Cn = (int)g16.shape[1], st = chain.ctc_stride();
            std::vector<float> hl;
            heads.timestamp_logits(h9.data.data(), n, hl);
            const cmp c = compare(o.ctc.data(), st, g16.data.data(), Cn, n, Cn);
            char note[96];
            std::snprintf(note, sizeof note, "argmax %.1f %%", 100 * argmax_agree(o.ctc.data(), st, g16.data.data(), Cn, n, Cn));
            line("ctc vs ctc.npy", c, note);
            line("ctc vs ctc_f32.npy", compare(o.ctc.data(), st, g32.data.data(), Cn, n, Cn));
            std::snprintf(note, sizeof note, "argmax %.1f %%", 100 * argmax_agree(hl.data(), heads.stride(), g16.data.data(), Cn, n, Cn));
            line("(host head on hs_09.npy) vs ctc.npy", compare(hl.data(), heads.stride(), g16.data.data(), Cn, n, Cn), note);
        }
        {
            const npy g16 = g("boundary"), g32 = g("boundary_f32"), h19 = g("hs_19");
            std::vector<float> lb, hb;
            if (!o.bnd.empty()) lb = o.bnd;   // the head's blocks on the NPU
            else heads.boundary_from_input(o.bnd_x.data(), F, lb);
            heads.boundary_logits(h19.data.data(), n, mel.data.data(), F, hb);
            line("boundary vs boundary.npy", compare(lb.data(), 2, g16.data.data(), 2, F, 2));
            line("boundary vs boundary_f32.npy", compare(lb.data(), 2, g32.data.data(), 2, F, 2));
            line("(host head on hs_19.npy) vs boundary.npy", compare(hb.data(), 2, g16.data.data(), 2, F, 2));
        }
        {
            const npy ge = g("enc"), gb = g("bridge"), gb32 = g("bridge_f32");
            std::vector<float> br, ck, cv, br2, ck2, cv2;
            hc.run(ge.data.data(), n, br, ck, cv);       // the host's, from the golden encoder output
            hc.run(o.enc.data(), n, br2, ck2, cv2);      // the host's, from the pass's encoder output
            line("(host) bridge(enc.npy) vs bridge.npy", compare(br.data(), 1024, gb.data.data(), 1024, n, 1024));
            line("(floor) bridge.npy vs bridge_f32.npy", compare(gb.data.data(), 1024, gb32.data.data(), 1024, n, 1024));
            std::vector<float> k(o.ck.size()), v(o.cv.size());
            for (size_t i = 0; i < k.size(); i++) k[i] = bf2f(o.ck[i]), v[i] = bf2f(o.cv[i]);
            const cmp ck_c = compare(k.data(), 128, ck2.data(), 128, 32 * n, 128), cv_c = compare(v.data(), 128, cv2.data(), 128, 32 * n, 128);
            line("k vs host(pass enc)", ck_c, ck_c.rel < 0.02 ? "ok" : "FAIL");
            line("v vs host(pass enc)", cv_c, cv_c.rel < 0.02 ? "ok" : "FAIL");
            fails += ck_c.rel >= 0.02 || cv_c.rel >= 0.02;
            line("k vs host(enc.npy)", compare(k.data(), 128, ck.data(), 128, 32 * n, 128));
            line("v vs host(enc.npy)", compare(v.data(), 128, cv.data(), 128, 32 * n, 128));
        }
        std::vector<float> pcm;   // the clip's samples: meta.json's source, "file.wav" or "file.wav@from:to" (seconds)
        if (chain.can_encode_pcm()) {
            std::string src = meta["source"].get<std::string>();
            double from = 0, to = -1;
            if (const size_t at = src.rfind('@'); at != std::string::npos) {
                const std::string r = src.substr(at + 1);
                from = std::stod(r.substr(0, r.find(':')));
                to = std::stod(r.substr(r.find(':') + 1));
                src.resize(at);
            }
            int rate = 0;
            const std::vector<float> w = read_wav(src, &rate);
            if (rate != 16000) throw std::runtime_error(src + ": not 16 kHz");
            const size_t s0 = (size_t)std::llround(from * 16000), s1 = to < 0 ? w.size() : std::min(w.size(), (size_t)std::llround(to * 16000));
            pcm.assign(w.begin() + s0, w.begin() + s1);
            const cohere_asr_mel fe;
            if (fe.frames(pcm.size()) != F) std::printf("  pcm: %d frames from the source, %d in the goldens\n", fe.frames(pcm.size()), F);
            const std::vector<float> hf = fe.features(pcm.data(), pcm.size());
            P::pass_out po;
            t1 = clk::now();
            chain.encode_pcm(pcm.data(), pcm.size(), P::FEAT | P::ENC | P::CROSS | P::TIMED, po);
            const double t_pcm = since(t1);
            const auto tp = chain.last_timing();
            std::printf("  pcm: first pass %.0f ms (plan %.0f, device %.0f, host %.0f)\n", t_pcm * 1e3, tp.plan * 1e3, tp.device * 1e3, tp.host * 1e3);
            const cmp cf = compare(po.mel.data(), 128, hf.data(), 128, F, 128);
            line("pcm: features vs the host's", cf, cf.rel < 0.004 ? "ok" : "FAIL");
            fails += cf.rel >= 0.004;
            line("pcm: features vs mel.npy", compare(po.mel.data(), 128, mel.data.data(), 128, F, 128));
            line("(host features) vs mel.npy", compare(hf.data(), 128, mel.data.data(), 128, F, 128));
            line("(bf16 of mel.npy) vs mel.npy", [&] {
                std::vector<float> r(mel.data.begin(), mel.data.begin() + (size_t)F * 128);
                for (float& v : r) v = rbf(v);
                return compare(r.data(), 128, mel.data.data(), 128, F, 128);
            }());
            line("pcm: enc vs enc.npy", compare(po.enc.data(), 768, g("enc").data.data(), 768, n, 768));
            line("pcm: enc vs the feature path's", compare(po.enc.data(), 768, o.enc.data(), 768, n, 768));
            const npy gc = g("ctc"), gbd = g("boundary");
            const int Cn = (int)gc.shape[1], st = chain.ctc_stride();
            char note[64];
            std::snprintf(note, sizeof note, "argmax %.1f %%", 100 * argmax_agree(po.ctc.data(), st, gc.data.data(), Cn, n, Cn));
            line("pcm: ctc vs ctc.npy", compare(po.ctc.data(), st, gc.data.data(), Cn, n, Cn), note);
            if (!po.bnd.empty()) line("pcm: boundary vs boundary.npy", compare(po.bnd.data(), 2, gbd.data.data(), 2, F, 2));
            if (dec && chain.can_encode_to()) {   // the same pass into ring slot 2: read back
                for (int slot : {2, 1}) {
                    P::pass_out ro;
                    t1 = clk::now();
                    chain.encode_pcm_to(pcm.data(), pcm.size(), P::CROSS | P::TIMED, slot, ro);
                    const double t_ring = since(t1);
                    const auto tr = chain.last_timing();
                    std::printf("  ring slot %d: pass %.0f ms (plan %.0f, device %.0f, host %.0f)\n", slot, t_ring * 1e3, tr.plan * 1e3,
                                tr.device * 1e3, tr.host * 1e3);
                }
                std::vector<float> k((size_t)32 * n * 128), v(k.size()), pk(k.size()), pv(k.size());
                for (int l = 0; l < 4; l++) {
                    const cohere_asr_dec_chain::cross_target t = dec->cross(l, 2);
                    t.buf->bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, (size_t)n * 2048 * 2, t.first_elem * 2);
                    const uint16_t* r = t.buf->data() + t.first_elem;
                    for (int h = 0; h < 8; h++)
                        for (int j = 0; j < n; j++)
                            for (int i = 0; i < 128; i++) {
                                const size_t at = (((size_t)l * 8 + h) * n + j) * 128 + i;
                                k[at] = bf2f(r[(size_t)j * 2048 + h * 128 + i]), v[at] = bf2f(r[(size_t)j * 2048 + 1024 + h * 128 + i]);
                                pk[at] = bf2f(po.ck[at]), pv[at] = bf2f(po.cv[at]);
                            }
                }
                const cmp ck_r = compare(k.data(), 128, pk.data(), 128, 32 * n, 128), cv_r = compare(v.data(), 128, pv.data(), 128, 32 * n, 128);
                line("ring: k (NPU k_norm) vs encode_pcm()'s (host k_norm)", ck_r, ck_r.rel < 0.004 ? "ok" : "FAIL");
                line("ring: v vs encode_pcm()'s", cv_r, cv_r.rel < 1e-6 ? "ok" : "FAIL");
                fails += ck_r.rel >= 0.004 || cv_r.rel >= 1e-6;
                std::vector<float> rc, rb;
                chain.ring_logits_host(2, n, F, rc, rb);
                const cmp cc = compare(rc.data(), st, po.ctc.data(), st, n, st);
                line("ring: ctc vs encode_pcm()'s", cc, cc.rel < 1e-6 ? "ok" : "FAIL");
                fails += cc.rel >= 1e-6;
                if (!po.bnd.empty()) {
                    const cmp cb = compare(rb.data(), 2, po.bnd.data(), 2, F, 2);
                    line("ring: boundary vs encode_pcm()'s", cb, cb.rel < 1e-6 ? "ok" : "FAIL");
                    fails += cb.rel >= 1e-6;
                }
            }
        }
        if (bench > 0) {
            // what the engine needs per chunk either way: enc's cross K/V, the CTC logits, the boundary logits
            std::vector<double> ta_enc, ta_sub, ta_heads, ta_cross, tb_pass, tb_dev, tb_bnd;
            std::vector<float> lc, lb, br, ck, cv;
            for (int k = 0; k < bench; k++) {
                auto t = clk::now();
                cohere_asr_encoder::output eo;
                enc.encode(mel.data.data(), F, eo, {8, 18});
                ta_enc.push_back(since(t));
                ta_sub.push_back(enc.last_timing().sub);
                t = clk::now();
                heads.timestamp_logits(eo.keep[0].data(), n, lc);
                heads.boundary_logits(eo.keep[1].data(), n, mel.data.data(), F, lb);
                ta_heads.push_back(since(t));
                t = clk::now();
                hc.run(eo.enc.data(), n, br, ck, cv);
                ta_cross.push_back(since(t));
                t = clk::now();
                P::pass_out po;
                chain.encode(mel.data.data(), F, P::CROSS | P::TIMED, po);
                tb_pass.push_back(since(t));
                tb_dev.push_back(chain.last_timing().device);
                t = clk::now();
                if (!po.bnd.empty()) lb = po.bnd;
                else heads.boundary_from_input(po.bnd_x.data(), F, lb);
                tb_bnd.push_back(since(t));
            }
            const double a1 = median(ta_enc), a2 = median(ta_heads), a3 = median(ta_cross), b1 = median(tb_pass), b2 = median(tb_bnd);
            std::printf("  bench x%d, medians in ms (load %s):\n", bench, [] {
                static char l[32] = "?";
                if (FILE* f = std::fopen("/proc/loadavg", "r")) {
                    if (!std::fgets(l, sizeof l, f)) l[0] = 0;
                    std::fclose(f);
                    if (char* sp = std::strchr(l, ' ')) *sp = 0;
                }
                return l;
            }());
            std::printf("    today: subsampler + chain (cut at 8, 18) + final norm %.1f (subsampler %.1f) | heads on the host %.1f | "
                        "cross K/V on the host %.1f | total %.1f\n", a1 * 1e3, median(ta_sub) * 1e3, a2 * 1e3, a3 * 1e3, (a1 + a2 + a3) * 1e3);
            std::printf("    pass:  encode() %.1f (device %.1f) | boundary blocks on the host (none when the package has bnorm) %.1f | total %.1f\n", b1 * 1e3,
                        median(tb_dev) * 1e3, b2 * 1e3, (b1 + b2) * 1e3);
            if (!pcm.empty()) {   // host features + encode() against encode_pcm(), alternated
                const cohere_asr_mel fe;
                std::vector<double> tf, tfe, tp, tpd;
                for (int k = 0; k < bench; k++) {
                    auto t = clk::now();
                    const std::vector<float> hf = fe.features(pcm.data(), pcm.size());
                    tf.push_back(since(t));
                    P::pass_out po;
                    chain.encode(hf.data(), F, P::CROSS | P::TIMED, po);
                    tfe.push_back(since(t));
                    t = clk::now();
                    chain.encode_pcm(pcm.data(), pcm.size(), P::CROSS | P::TIMED, po);
                    tp.push_back(since(t));
                    tpd.push_back(chain.last_timing().device);
                }
                std::printf("    from samples: host features %.1f + encode() = %.1f | encode_pcm() %.1f (device %.1f)\n", median(tf) * 1e3,
                            median(tfe) * 1e3, median(tp) * 1e3, median(tpd) * 1e3);
            }
            const auto pt = chain.last_timing();
            std::printf("           last encode(): device %.1f ms, host %.1f ms, plan %.1f ms\n", pt.device * 1e3, pt.host * 1e3, pt.plan * 1e3);
            // the device time of each part: passes asking for less
            const std::pair<const char*, int> parts[] = {{"SUB", P::SUB}, {"ENC", P::ENC}, {"ENC|CROSS", P::ENC | P::CROSS},
                                                         {"ENC|TIMED", P::ENC | P::TIMED}, {"CROSS|TIMED", P::CROSS | P::TIMED}};
            std::printf("           device ms:");
            for (const auto& [name, what] : parts) {
                std::vector<double> d;
                for (int k = 0; k < bench; k++) {
                    P::pass_out po;
                    chain.encode(mel.data.data(), F, what, po);
                    d.push_back(chain.last_timing().device);
                }
                std::printf("  %s %.1f", name, median(d) * 1e3);
            }
            std::printf("\n");
            {   // the blocks alone, as today's chain without cuts
                std::vector<double> d;
                std::vector<std::vector<float>> kept;
                for (int k = 0; k < bench; k++) {
                    std::vector<float> x(o.enc);
                    chain.run(x.data(), n, 0, 23, {}, kept);
                    d.push_back(chain.last_timing().device);
                }
                std::printf("           run() of the 24 blocks, no cuts: device %.1f ms\n", median(d) * 1e3);
            }
        }
    }
    std::printf("\n%s (%d failures)\n", fails ? "FAILED" : "PASSED", fails);
    return fails ? 1 : 0;
}
