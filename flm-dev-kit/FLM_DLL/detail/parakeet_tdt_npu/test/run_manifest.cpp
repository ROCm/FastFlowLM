// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file run_manifest.cpp
/// \brief Standalone harness of the Parakeet-TDT engine: features, encoder (on the host, or its blocks on the NPU with
///        --xclbin_dir), TDT decoder on the NPU with --xclbin_dir (PARAKEET_DECODER=host: on the host).
///
///   run_manifest MODEL_DIR --manifest M.jsonl --out RUN [--audio_dir D] [--forced REF_RUN [--free_out RUN2]] [--no_logits]
///                [--only id,id] [--limit N]
///       Runs every manifest item (16 kHz WAV: the manifest's path, or D/<id>.wav for other formats) and writes a run folder
///       in the scorer's trace layout: <chunk id>.npz (t, prev_token, token, duration, token_logits, duration_logits,
///       n_frames, step_cap_hit, span), transcripts.jsonl, meta.json, timing.jsonl. With --forced, the decoder is
///       teacher-forced on REF_RUN's path (same t and prev_token, own logits); the free greedy run on the same encoder output
///       goes to --free_out (text and path, no logits).
///   run_manifest MODEL_DIR --manifest M.jsonl --out RUN --api [...]
///       The library's own transcribe() (chunks, text, word times): transcripts.jsonl and words.jsonl.
///   [--xclbin_dir X]: the encoder's blocks on the NPU (X/block_fused.xclbin; PARAKEET_ENCODER=host keeps the host),
///       and the decoder loop unless PARAKEET_DECODER=host (X/dec_loop_e.xclbin E' by default; PARAKEET_NPU_EPRIME=0 +
///       PARAKEET_NPU_CTRL pick the path); forced traces then come from the array too
///   [--dec_abort_every N --dec_abort_us U]: soak test, abort the decoder launch of every N-th chunk U us after its start
///   [--dec_reps N]: decode every chunk N more times on the NPU (warm launches; the minimum goes to timing.jsonl)
///   [--abort_every N --abort_us U]: soak test, abort one array run of every N-th chunk U us after its start (it is retried)
///   [--gap_every N --gap_s S]: soak test, sleep S s before every N-th chunk (the NPU goes idle)
///   run_manifest MODEL_DIR --bench ID --manifest M.jsonl [--bench_seconds S] [--iters N] [--xclbin_dir X]
///       Times the front end and the encoder of item ID (its first S seconds when S > 0) N times after a warm-up and prints
///       the medians of each part, one JSON line.
///   run_manifest MODEL_DIR --bench ID --api --manifest M.jsonl [--bench_seconds S] [--iters N] [--xclbin_dir X]
///       Times the library's transcribe() (features, encoder, decoder, all chunks) of item ID; wall and parts, medians.
///   run_manifest MODEL_DIR --goldens GOLDEN_DIR [--audio_dir D]
///       Stage by stage against the goldens (GOLDEN_DIR/index.jsonl, GOLDEN_DIR/fp32/*.npz): features, subsampling,
///       blocks 0 / 11 / 23 (chained from the features, and from the golden input of block 0 and block 12), joint_enc,
///       and the decoder forced on the golden joint_enc (lstm_out, dec_out, logits).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <thread>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "../audio/parakeet_tdt_common.hpp"
#include "../audio/parakeet_tdt_encoder.hpp"
#include "../audio/parakeet_tdt_mel.hpp"
#include "../decoder/parakeet_tdt_decoder.hpp"
#include "../decoder/parakeet_tdt_tokenizer.hpp"
#include "../npu/parakeet_tdt_dec_npu.hpp"
#include "../npu/parakeet_tdt_enc_npu.hpp"
#include "models/parakeet_tdt/parakeet_tdt_npu.hpp"
#include "nlohmann/json.hpp"
#include "npu_utils/npu_utils.hpp"
#include "npz.hpp"
#include "wav.hpp"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

struct args {
    std::string model, manifest, out, audio_dir, forced, free_out, goldens, xclbin_dir, bench;
    bool no_logits = false, api = false;
    std::set<std::string> only;
    int limit = -1, abort_every = 0, abort_us = 300, iters = 10, gap_every = 0, dec_abort_every = 0, dec_abort_us = 300, dec_reps = 0;
    double bench_seconds = 0, gap_s = 0;
};

std::string strip(const std::string& s) {
    const auto ws = " \t\n\r\f\v";
    const size_t a = s.find_first_not_of(ws);
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(ws) - a + 1);
}

std::vector<float> read_audio(const std::string& id, const std::string& path, const std::string& audio_dir) {
    std::string p = path;
    if (p.size() < 4 || p.compare(p.size() - 4, 4, ".wav") != 0) {
        if (audio_dir.empty()) throw std::runtime_error(id + ": not a WAV file and no --audio_dir");
        p = audio_dir + "/" + id + ".wav";
    }
    int rate = 0;
    std::vector<float> x = read_wav(p, &rate);
    if (rate != 16000) throw std::runtime_error(p + ": not 16 kHz");
    return x;
}

std::vector<json> read_jsonl(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<json> r;
    std::string line;
    while (std::getline(in, line))
        if (!strip(line).empty()) r.push_back(json::parse(line));
    return r;
}

struct engine {
    parakeet_tdt_mel mel;
    std::unique_ptr<parakeet_tdt_encoder> enc;
    std::unique_ptr<parakeet_tdt_decoder> dec;
    std::unique_ptr<parakeet_tdt_tokenizer> tok;
    std::unique_ptr<xrt::device> device;
    std::unique_ptr<npu_xclbin_manager> npu;
    std::unique_ptr<parakeet_tdt_enc_npu> enc_npu;
    std::unique_ptr<parakeet_tdt_dec_npu> dec_npu;
    double load_s = 0;

    explicit engine(const std::string& dir, const std::string& xclbin_dir = {})
        : mel(parakeet_tdt_mel_config::load(dir + "/processor_config.json")) {
        const auto t0 = clk::now();
        const parakeet_tdt_cpu::safetensors_file f(dir + "/model.safetensors");
        enc = std::make_unique<parakeet_tdt_encoder>(f, parakeet_tdt_encoder_config::load(dir + "/config.json"));
        dec = std::make_unique<parakeet_tdt_decoder>(f, parakeet_tdt_decoder_config::load(dir + "/config.json"));
        tok = std::make_unique<parakeet_tdt_tokenizer>(dir + "/tokenizer.json");
        const char* e = std::getenv("PARAKEET_ENCODER");
        if (!xclbin_dir.empty() && !(e && std::string(e) == "host")) {
            device = std::make_unique<xrt::device>(0);
            npu = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, device.get(), false);
            enc_npu = std::make_unique<parakeet_tdt_enc_npu>(npu.get(), xclbin_dir + "/block_fused.xclbin", f, *enc);
        }
        const char* d = std::getenv("PARAKEET_DECODER");
        if (!xclbin_dir.empty() && !(d && *d && std::string(d) == "host")) {
            if (!device) {
                device = std::make_unique<xrt::device>(0);
                npu = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, device.get(), false);
            }
            auto on = [](const char* n) {
                const char* v = std::getenv(n);
                return v && *v && std::string(v) != "0";
            };
            const char* ep = std::getenv("PARAKEET_NPU_EPRIME");
            const auto p = !(ep && *ep) || on("PARAKEET_NPU_EPRIME") ? parakeet_tdt_dec_npu::path::e
                           : on("PARAKEET_NPU_CTRL") ? parakeet_tdt_dec_npu::path::a
                                                     : parakeet_tdt_dec_npu::path::b;
            dec_npu = std::make_unique<parakeet_tdt_dec_npu>(npu.get(), xclbin_dir, f, dec->config(), p);
        }
        load_s = since(t0);
    }
    std::string encoder_name() const { return enc_npu ? "npu" : "host"; }
    std::string decoder_name() const { return dec_npu ? std::string("npu_") + parakeet_tdt_dec_npu::name(dec_npu->which()) : "host"; }
    /// the chunk's encoder pass: the blocks on the NPU when it fits one array round; parts in seconds
    void encode(const float* f, int mf, parakeet_tdt_encoder::output& o, json* parts = nullptr, const std::vector<int>& keep = {}) {
        if (enc_npu && parakeet_tdt_frames(mf) <= parakeet_tdt_enc_npu::max_frames) {
            enc_npu->encode(f, mf, o, keep);
            const auto& t = enc_npu->last_timing();
            if (parts)
                *parts = json{{"where", "npu"}, {"sub", t.sub}, {"run_a", t.run_a}, {"run_b", t.run_b}, {"attn", t.attn}, {"glue", t.glue},
                              {"proj", t.proj}, {"setup", t.setup}, {"runs", t.runs}, {"retries", t.retries}};
            return;
        }
        enc->encode(f, mf, o, keep);
        const auto& t = enc->last_timing();
        if (parts)
            *parts = json{{"where", "host"}, {"sub", t.sub}, {"ffn", t.ffn}, {"attn_mm", t.attn_mm}, {"attn", t.attn}, {"conv", t.conv},
                          {"norm", t.norm}, {"proj", t.proj}};
    }
};

/// one chunk's decoder trace
struct trace {
    std::vector<int32_t> t, prev, token, duration;
    std::vector<float> logits;   // [S][outputs]
    bool capped = false;
};

void save_trace(const std::string& path, const trace& tr, int vocab, int nd, int frames, size_t s0, size_t s1, bool logits) {
    npz::writer w;
    const int64_t S = (int64_t)tr.t.size();
    w.add<int32_t>("t", {S}, tr.t.data());
    w.add<int32_t>("prev_token", {S}, tr.prev.data());
    w.add<int32_t>("token", {S}, tr.token.data());
    w.add<int32_t>("duration", {S}, tr.duration.data());
    if (logits) {
        std::vector<float> tl((size_t)S * vocab), dl((size_t)S * nd);
        for (int64_t k = 0; k < S; k++) {
            const float* l = tr.logits.data() + (size_t)k * (vocab + nd);
            std::copy(l, l + vocab, tl.begin() + (size_t)k * vocab);
            std::copy(l + vocab, l + vocab + nd, dl.begin() + (size_t)k * nd);
        }
        w.add<float>("token_logits", {S, vocab}, tl.data());
        w.add<float>("duration_logits", {S, nd}, dl.data());
    }
    const int32_t nf = frames, cap = tr.capped ? 1 : 0;
    const int64_t span[2] = {(int64_t)s0, (int64_t)s1};
    w.add<int32_t>("n_frames", {}, &nf);
    w.add<int32_t>("step_cap_hit", {}, &cap);
    w.add<int64_t>("span", {2}, span);
    w.write(path);
}

trace free_trace(const engine& E, const std::vector<float>& joint_enc, int frames, bool keep_logits) {
    trace tr;
    std::vector<float> lg;
    if (E.dec_npu && keep_logits) throw std::runtime_error("the NPU decoder gives logits only in forced mode (--forced or --no_logits)");
    const auto steps = E.dec_npu ? E.dec_npu->greedy(joint_enc.data(), frames, &tr.capped)
                                 : E.dec->greedy(joint_enc.data(), frames, {}, keep_logits ? &lg : nullptr, &tr.capped);
    for (const auto& s : steps) {
        tr.t.push_back(s.t);
        tr.prev.push_back(s.prev);
        tr.token.push_back(s.token);
        tr.duration.push_back(s.duration);
    }
    tr.logits = std::move(lg);
    return tr;
}

/// teacher-forced on a reference path (t, token)
trace forced_trace(const engine& E, const std::vector<float>& joint_enc, const std::vector<int>& rt, const std::vector<int>& rtok) {
    trace tr;
    const int NO = E.dec->outputs(), Hd = E.dec->config().hidden, blank = E.dec->config().blank;
    if (E.dec_npu) {
        E.dec_npu->forced(joint_enc.data(), (int)(joint_enc.size() / Hd), rt, rtok, tr.logits);
        int prev = blank;
        for (size_t k = 0; k < rt.size(); k++) {
            int token, duration;
            E.dec->pick(tr.logits.data() + k * NO, token, duration);
            tr.t.push_back(rt[k]);
            tr.prev.push_back(prev);
            tr.token.push_back(token);
            tr.duration.push_back(duration);
            if (rtok[k] != blank) prev = rtok[k];
        }
        return tr;
    }
    parakeet_tdt_decoder::state s;
    E.dec->start(s);
    std::vector<float> lg(NO);
    int prev = blank;
    tr.logits.reserve(rt.size() * NO);
    for (size_t k = 0; k < rt.size(); k++) {
        E.dec->joint(joint_enc.data() + (size_t)rt[k] * Hd, s, lg.data());
        int token, duration;
        E.dec->pick(lg.data(), token, duration);
        tr.t.push_back(rt[k]);
        tr.prev.push_back(prev);
        tr.token.push_back(token);
        tr.duration.push_back(duration);
        tr.logits.insert(tr.logits.end(), lg.begin(), lg.end());
        if (rtok[k] != blank) {
            E.dec->predict(s, rtok[k]);
            prev = rtok[k];
        }
    }
    return tr;
}

std::string text_of(const engine& E, const trace& tr) {
    std::vector<int> ids;
    for (int32_t x : tr.token)
        if (x != E.dec->config().blank) ids.push_back(x);
    return strip(E.tok->decode(ids));
}

std::string chunk_id(const std::string& id, size_t k, size_t n) { return n == 1 ? id : id + "#c" + std::to_string(k); }

void write_meta(const std::string& dir, const json& m) {
    std::ofstream o(dir + "/meta.json");
    o << m.dump(1) << "\n";
}

int run_traces(const args& a) {
    engine E(a.model, a.xclbin_dir);
    const auto items = read_jsonl(a.manifest);
    fs::create_directories(a.out);
    if (!a.free_out.empty()) fs::create_directories(a.free_out);
    const int vocab = E.dec->config().vocab, nd = (int)E.dec->config().durations.size();
    json meta = {{"engine", "parakeet_tdt_npu"}, {"encoder", E.encoder_name()}, {"decoder", E.decoder_name()}, {"features", E.mel.fast() ? "fast" : "exact"},
                 {"mode", a.forced.empty() ? "free" : "forced"}, {"path_from", a.forced},
                 {"threads", parakeet_tdt_cpu::threads()}, {"max_chunk_s", E.mel.config().max_clip_s}, {"logits", !a.no_logits}};
    write_meta(a.out, meta);
    if (!a.free_out.empty()) {
        json m2 = meta;
        m2["mode"] = "free";
        m2["logits"] = false;
        write_meta(a.free_out, m2);
    }
    std::ofstream tx(a.out + "/transcripts.jsonl"), tm(a.out + "/timing.jsonl");
    std::ofstream tx2;
    if (!a.free_out.empty()) tx2.open(a.free_out + "/transcripts.jsonl");
    int done = 0;
    double audio_s = 0, t_feat = 0, t_enc = 0, t_dec = 0;
    parakeet_tdt_encoder::timing et_sum;
    int chunk_no = 0, retries = 0;
    std::fprintf(stderr, "encoder %s, decoder %s, features %s, load %.2f s\n", E.encoder_name().c_str(), E.decoder_name().c_str(),
                 E.mel.fast() ? "fast" : "exact", E.load_s);
    int dec_retries = 0;
    const auto t_start = clk::now();
    for (const auto& item : items) {
        const std::string id = item["id"];
        if (!a.only.empty() && !a.only.count(id)) continue;
        if (a.limit >= 0 && done >= a.limit) break;
        const std::vector<float> x = read_audio(id, item["path"], a.audio_dir);
        const auto spans = E.mel.chunks(x.data(), x.size());
        std::vector<std::string> cids, texts, texts2;
        double tf = 0, te = 0, td = 0;
        int frames_sum = 0, steps_sum = 0, tokens_sum = 0;
        json parts_all = json::array(), dec_all = json::array();
        for (size_t k = 0; k < spans.size(); k++) {
            const auto [s0, s1] = spans[k];
            const std::string cid = chunk_id(id, k, spans.size());
            cids.push_back(cid);
            auto t0 = clk::now();
            const std::vector<float> f = E.mel.features(x.data() + s0, s1 - s0);
            const int mf = E.mel.frames(s1 - s0);
            tf += since(t0);
            if (a.gap_every > 0 && chunk_no % a.gap_every == a.gap_every - 1)
                std::this_thread::sleep_for(std::chrono::duration<double>(a.gap_s));
            if (E.enc_npu && a.abort_every > 0 && chunk_no % a.abort_every == a.abort_every - 1)
                E.enc_npu->test_abort((chunk_no / a.abort_every) % 48, a.abort_us);
            const bool dec_abort = E.dec_npu && a.dec_abort_every > 0 && chunk_no % a.dec_abort_every == a.dec_abort_every - 1;
            chunk_no++;
            t0 = clk::now();
            parakeet_tdt_encoder::output o;
            json parts;
            const char* dump = std::getenv("PARAKEET_DUMP_ENC");
            std::vector<int> keep;
            if (dump && std::getenv("PARAKEET_DUMP_BLOCKS"))
                for (int l = -1; l < E.enc->config().layers; l++) keep.push_back(l);
            E.encode(f.data(), mf, o, &parts, keep);
            te += since(t0);
            if (dump) {
                npz::writer w;
                w.add<float>("joint_enc", {(int64_t)o.frames, (int64_t)E.enc->config().joint_dim}, o.joint_enc.data());
                for (size_t q = 0; q < keep.size(); q++)
                    w.add<float>(keep[q] < 0 ? "subsampling" : "block" + std::to_string(keep[q]), {(int64_t)o.frames, (int64_t)E.enc->config().d_model},
                                 o.keep[q].data());
                w.write(std::string(dump) + "/" + chunk_id(id, k, spans.size()) + ".npz");
            }
            if (parts["where"] == "host") {
                const auto& et = E.enc->last_timing();
                et_sum.sub += et.sub; et_sum.ffn += et.ffn; et_sum.attn_mm += et.attn_mm; et_sum.attn += et.attn;
                et_sum.conv += et.conv; et_sum.norm += et.norm; et_sum.proj += et.proj;
            } else {
                retries += parts["retries"].get<int>();
            }
            parts_all.push_back(parts);
            if (dec_abort) E.dec_npu->test_abort(0, a.dec_abort_us);
            t0 = clk::now();
            trace fr = free_trace(E, o.joint_enc, o.frames, a.forced.empty() && !a.no_logits);
            const double dsec = since(t0);
            td += dsec;
            json dj = {{"secs", dsec}, {"frames", o.frames}, {"steps", (int)fr.t.size()}};
            if (E.dec_npu) {
                const auto& dt = E.dec_npu->last_timing();
                dj["launches"] = dt.launches;
                dj["launch"] = dt.launch;
                dj["first"] = dt.first;
                dj["setup"] = dt.setup;
                dj["retries"] = dt.retries;
                dec_retries += dt.retries;
                double best = 1e9;
                for (int r = 0; r < a.dec_reps; r++) {
                    const auto t1 = clk::now();
                    const auto again = E.dec_npu->greedy(o.joint_enc.data(), o.frames);
                    best = std::min(best, since(t1));
                    if (again.size() != fr.t.size()) throw std::runtime_error(cid + ": NPU decoder repeat gave another path");
                    for (size_t q = 0; q < again.size(); q++)
                        if (again[q].token != fr.token[q] || again[q].t != fr.t[q]) throw std::runtime_error(cid + ": NPU decoder repeat gave another path");
                }
                if (a.dec_reps > 0) dj["warm_min"] = best;
            }
            dec_all.push_back(dj);
            frames_sum += o.frames;
            steps_sum += (int)fr.t.size();
            for (int32_t tkn : fr.token) tokens_sum += tkn != E.dec->config().blank;
            if (a.forced.empty()) {
                save_trace(a.out + "/" + cid + ".npz", fr, vocab, nd, o.frames, s0, s1, !a.no_logits);
                texts.push_back(text_of(E, fr));
            } else {
                const auto ref = npz::load(a.forced + "/" + cid + ".npz");
                const auto rspan = ref.at("span").as<int64_t>();
                if (rspan[0] != (int64_t)s0 || rspan[1] != (int64_t)s1 || ref.at("n_frames").as<int>()[0] != o.frames)
                    throw std::runtime_error(cid + ": chunk span or frames differ from the reference (PARAKEET_MAX_CHUNK_S?)");
                trace tr = forced_trace(E, o.joint_enc, ref.at("t").as<int>(), ref.at("token").as<int>());
                tr.capped = ref.at("step_cap_hit").as<int>()[0] != 0;
                save_trace(a.out + "/" + cid + ".npz", tr, vocab, nd, o.frames, s0, s1, !a.no_logits);
                if (!a.free_out.empty()) save_trace(a.free_out + "/" + cid + ".npz", fr, vocab, nd, o.frames, s0, s1, false);
                texts2.push_back(text_of(E, fr));
            }
        }
        auto join = [](const std::vector<std::string>& v) {
            std::string s;
            for (const auto& t : v)
                if (!t.empty()) s += (s.empty() ? "" : " ") + t;
            return s;
        };
        tx << json{{"id", id}, {"set", item["set"]}, {"chunks", cids}, {"text", a.forced.empty() ? join(texts) : ""}}.dump() << "\n";
        if (tx2.is_open()) tx2 << json{{"id", id}, {"set", item["set"]}, {"chunks", cids}, {"text", join(texts2)}}.dump() << "\n";
        const double secs = (double)x.size() / 16000.0;
        tm << json{{"id", id}, {"seconds", secs}, {"chunks", (int)spans.size()}, {"features", tf}, {"encoder", te}, {"decoder", td},
                   {"frames", frames_sum}, {"steps", steps_sum}, {"tokens", tokens_sum}, {"encoder_parts", parts_all},
                   {"decoder_chunks", dec_all}}.dump() << "\n";
        tx.flush();
        audio_s += secs;
        t_feat += tf;
        t_enc += te;
        t_dec += td;
        done++;
        std::fprintf(stderr, "[%d/%zu] %s %.1f s: features %.3f, encoder %.3f, decoder %.3f s\n", done, items.size(), id.c_str(), secs, tf, te, td);
    }
    std::fprintf(stderr, "done: %d items, %.1f s audio, wall %.1f s; features %.1f, encoder %.1f, decoder %.1f s (%.4f / %.4f / %.4f s per audio s)\n",
                 done, audio_s, since(t_start), t_feat, t_enc, t_dec, t_feat / audio_s, t_enc / audio_s, t_dec / audio_s);
    std::fprintf(stderr, "host encoder parts: subsampling %.1f, ffn %.1f, attention products %.1f, attention core %.1f, conv %.1f, norms %.1f, projection %.1f s\n",
                 et_sum.sub, et_sum.ffn, et_sum.attn_mm, et_sum.attn, et_sum.conv, et_sum.norm, et_sum.proj);
    std::fprintf(stderr, "chunks %d, npu retries %d, decoder retries %d\n", chunk_no, retries, dec_retries);
    return 0;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

/// front end + encoder of one item, iters times after a warm-up; medians per part (sums over the item's chunks)
int run_bench(const args& a) {
    engine E(a.model, a.xclbin_dir);
    std::string path;
    for (const auto& item : read_jsonl(a.manifest))
        if (item["id"] == a.bench) path = item["path"];
    if (path.empty()) throw std::runtime_error(a.bench + " is not in the manifest");
    std::vector<float> x = read_audio(a.bench, path, a.audio_dir);
    if (a.bench_seconds > 0 && x.size() > (size_t)(a.bench_seconds * 16000)) x.resize((size_t)(a.bench_seconds * 16000));
    const auto spans = E.mel.chunks(x.data(), x.size());
    std::map<std::string, std::vector<double>> v;
    int frames = 0;
    for (int it = 0; it <= a.iters; it++) {
        std::map<std::string, double> sum;
        const auto t_all = clk::now();
        frames = 0;
        for (const auto& [s0, s1] : spans) {
            auto t0 = clk::now();
            const std::vector<float> f = E.mel.features(x.data() + s0, s1 - s0);
            sum["features"] += since(t0);
            t0 = clk::now();
            parakeet_tdt_encoder::output o;
            json parts;
            E.encode(f.data(), E.mel.frames(s1 - s0), o, &parts);
            sum["encoder"] += since(t0);
            frames += o.frames;
            for (auto p = parts.begin(); p != parts.end(); ++p)
                if (p.value().is_number_float()) sum[p.key()] += p.value().get<double>();
        }
        sum["total"] = since(t_all);
        if (it == 0) continue;
        for (const auto& [k, t] : sum) v[k].push_back(t);
    }
    json r = {{"id", a.bench}, {"seconds", (double)x.size() / 16000}, {"chunks", (int)spans.size()}, {"frames", frames}, {"iters", a.iters},
              {"encoder_where", E.encoder_name()}, {"features_kind", E.mel.fast() ? "fast" : "exact"}, {"threads", parakeet_tdt_cpu::threads()},
              {"load_s", E.load_s}};
    for (const auto& [k, t] : v) r[k + "_ms"] = 1e3 * median(t);
    std::printf("%s\n", r.dump().c_str());
    return 0;
}

/// the library's transcribe() of item ID, iters times after a warm-up: wall and parts, medians
int run_bench_api(const args& a) {
    std::unique_ptr<xrt::device> device;
    std::unique_ptr<npu_xclbin_manager> npu;
    if (!a.xclbin_dir.empty()) {
        device = std::make_unique<xrt::device>(0);
        npu = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, device.get(), false);
    }
    const auto tl = clk::now();
    parakeet_tdt_npu P(npu.get(), a.model, a.xclbin_dir);
    const double load_s = since(tl);
    std::string path;
    for (const auto& item : read_jsonl(a.manifest))
        if (item["id"] == a.bench) path = item["path"];
    if (path.empty()) throw std::runtime_error(a.bench + " is not in the manifest");
    std::vector<float> x = read_audio(a.bench, path, a.audio_dir);
    if (a.bench_seconds > 0 && x.size() > (size_t)(a.bench_seconds * 16000)) x.resize((size_t)(a.bench_seconds * 16000));
    std::map<std::string, std::vector<double>> v;
    std::string text0;
    int chunks = 0;
    parakeet_tdt_npu::timing tm;
    for (int it = 0; it <= a.iters; it++) {
        if (a.gap_s > 0 && it > 0) std::this_thread::sleep_for(std::chrono::duration<double>(a.gap_s));
        const auto t0 = clk::now();
        const auto ch = P.transcribe(x.data(), x.size(), parakeet_tdt_npu::options{});
        const double wall = since(t0);
        std::string text;
        for (const auto& c : ch) text += c.text + "|";
        if (it == 0) text0 = text;
        else if (text != text0) throw std::runtime_error("transcribe() gave another text on repeat " + std::to_string(it));
        chunks = (int)ch.size();
        tm = P.last_timing();
        if (it == 0) continue;
        v["wall"].push_back(wall);
        v["features"].push_back(tm.features);
        v["encoder"].push_back(tm.encoder);
        v["decoder"].push_back(tm.decoder);
    }
    json r = {{"id", a.bench}, {"seconds", (double)x.size() / 16000}, {"chunks", chunks}, {"frames", tm.frames}, {"steps", tm.steps},
              {"tokens", tm.tokens}, {"iters", a.iters}, {"encoder_where", P.encoder()}, {"decoder_where", P.decoder()},
              {"threads", parakeet_tdt_cpu::threads()}, {"load_s", load_s}, {"gap_s", a.gap_s}};
    for (const auto& [k, t] : v) {
        r[k + "_ms"] = 1e3 * median(t);
        r[k + "_min_ms"] = 1e3 * *std::min_element(t.begin(), t.end());
    }
    std::printf("%s\n", r.dump().c_str());
    return 0;
}

int run_api(const args& a) {
    std::unique_ptr<xrt::device> device;
    std::unique_ptr<npu_xclbin_manager> npu;
    if (!a.xclbin_dir.empty()) {
        device = std::make_unique<xrt::device>(0);
        npu = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, device.get(), false);
    }
    parakeet_tdt_npu P(npu.get(), a.model, a.xclbin_dir);
    std::fprintf(stderr, "encoder %s, decoder %s\n", P.encoder().c_str(), P.decoder().c_str());
    const auto items = read_jsonl(a.manifest);
    fs::create_directories(a.out);
    write_meta(a.out, json{{"engine", "parakeet_tdt_npu (api)"}, {"encoder", P.encoder()}, {"decoder", P.decoder()}, {"mode", "free"}, {"threads", parakeet_tdt_cpu::threads()}});
    std::ofstream tx(a.out + "/transcripts.jsonl"), wd(a.out + "/words.jsonl");
    int done = 0;
    for (const auto& item : items) {
        const std::string id = item["id"];
        if (!a.only.empty() && !a.only.count(id)) continue;
        if (a.limit >= 0 && done >= a.limit) break;
        const std::vector<float> x = read_audio(id, item["path"], a.audio_dir);
        const auto chunks = P.transcribe(x.data(), x.size(), parakeet_tdt_npu::options{});
        std::string text;
        std::vector<std::string> cids;
        json words = json::array();
        for (size_t k = 0; k < chunks.size(); k++) {
            cids.push_back(chunk_id(id, k, chunks.size()));
            if (!chunks[k].text.empty()) text += (text.empty() ? "" : " ") + chunks[k].text;
            for (const auto& w : chunks[k].words) words.push_back({w.text, w.start, w.end});
        }
        tx << json{{"id", id}, {"set", item["set"]}, {"chunks", cids}, {"text", text}}.dump() << "\n";
        wd << json{{"id", id}, {"words", words}}.dump() << "\n";
        done++;
        const auto t = P.last_timing();
        std::fprintf(stderr, "[%d] %s: features %.3f, encoder %.3f, decoder %.3f s, %d steps\n", done, id.c_str(), t.features, t.encoder, t.decoder, t.steps);
    }
    return 0;
}

struct cmp {
    double rel = 0, maxabs = 0, cos = 0;
};
cmp compare(const float* a, const std::vector<float>& b) {
    double d2 = 0, b2 = 0, a2 = 0, ab = 0, mx = 0;
    for (size_t i = 0; i < b.size(); i++) {
        const double d = (double)a[i] - b[i];
        d2 += d * d;
        b2 += (double)b[i] * b[i];
        a2 += (double)a[i] * a[i];
        ab += (double)a[i] * b[i];
        mx = std::max(mx, std::fabs(d));
    }
    return {std::sqrt(d2 / std::max(b2, 1e-30)), mx, ab / std::sqrt(std::max(a2 * b2, 1e-60))};
}

int run_goldens(const args& a) {
    engine E(a.model);
    const auto index = read_jsonl(a.goldens + "/index.jsonl");
    const int D = E.enc->config().d_model, L = E.enc->config().layers;
    std::printf("%-44s %-22s %10s %10s %12s\n", "chunk", "stage", "rel L2", "max abs", "cos");
    auto row = [](const std::string& id, const std::string& st, const cmp& c) {
        std::printf("%-44s %-22s %10.3e %10.3e %12.9f\n", id.c_str(), st.c_str(), c.rel, c.maxabs, c.cos);
    };
    for (const auto& g : index) {
        const std::string id = g["id"];
        const auto G = npz::load(a.goldens + "/fp32/" + std::string(g["file"]));
        const std::string item = id.substr(0, id.find('#'));
        const std::vector<float> x = read_audio(item, g["audio"], a.audio_dir);
        const auto span = g["span"].get<std::vector<int64_t>>();
        const std::vector<float> f = E.mel.features(x.data() + span[0], (size_t)(span[1] - span[0]));
        const std::vector<float> gf = G.at("features").as<float>();
        const int mf = (int)G.at("features").shape[0];
        if ((int)f.size() != (int)gf.size()) throw std::runtime_error(id + ": feature frames differ");
        row(id, "features", compare(f.data(), gf));
        parakeet_tdt_encoder::output o;
        E.enc->encode(gf.data(), mf, o, {-1, 0, 11, 23});
        row(id, "subsampling", compare(o.keep[0].data(), G.at("subsampling").as<float>()));
        row(id, "block0 (chained)", compare(o.keep[1].data(), G.at("block0").as<float>()));
        row(id, "block11 (chained)", compare(o.keep[2].data(), G.at("block11").as<float>()));
        row(id, "block23 (chained)", compare(o.keep[3].data(), G.at("block23").as<float>()));
        const std::vector<float> gj = G.at("joint_enc").as<float>();
        row(id, "joint_enc (chained)", compare(o.joint_enc.data(), gj));
        const int n = o.frames;
        std::vector<float> pe;
        E.enc->positions(n, pe);
        std::vector<float> xb = G.at("subsampling").as<float>();
        E.enc->block(0, xb.data(), n, pe.data());
        row(id, "block0 (golden input)", compare(xb.data(), G.at("block0").as<float>()));
        xb = G.at("block11").as<float>();
        for (int l = 12; l < L; l++) E.enc->block(l, xb.data(), n, pe.data());
        row(id, "block23 (from golden 11)", compare(xb.data(), G.at("block23").as<float>()));
        std::vector<float> pj((size_t)n * E.enc->config().joint_dim);
        E.enc->project(G.at("block23").as<float>().data(), n, pj.data());
        row(id, "joint_enc (golden in)", compare(pj.data(), gj));
        // decoder forced on the golden path from the golden joint_enc
        const auto rt = G.at("t").as<int>(), rtok = G.at("token").as<int>();
        const int Hd = E.dec->config().hidden, NO = E.dec->outputs(), blank = E.dec->config().blank, V = E.dec->config().vocab;
        parakeet_tdt_decoder::state s;
        E.dec->start(s);
        std::vector<float> lstm, dec, tl, lg(NO);
        for (size_t k = 0; k < rt.size(); k++) {
            lstm.insert(lstm.end(), s.lstm_out.begin(), s.lstm_out.end());
            dec.insert(dec.end(), s.dec_out.begin(), s.dec_out.end());
            E.dec->joint(gj.data() + (size_t)rt[k] * Hd, s, lg.data());
            tl.insert(tl.end(), lg.begin(), lg.begin() + V);
            if (rtok[k] != blank) E.dec->predict(s, rtok[k]);
        }
        row(id, "lstm_out (forced)", compare(lstm.data(), G.at("lstm_out").as<float>()));
        row(id, "dec_out (forced)", compare(dec.data(), G.at("dec_out").as<float>()));
        row(id, "token_logits (forced)", compare(tl.data(), G.at("token_logits").as<float>()));
        (void)D;
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: run_manifest MODEL_DIR (--manifest M --out RUN [--forced REF [--free_out RUN2]] [--api] | --goldens DIR) [--audio_dir D]\n");
        return 2;
    }
    args a;
    a.model = argv[1];
    for (int i = 2; i < argc; i++) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(k + " needs a value");
            return argv[++i];
        };
        if (k == "--manifest") a.manifest = val();
        else if (k == "--out") a.out = val();
        else if (k == "--audio_dir") a.audio_dir = val();
        else if (k == "--forced") a.forced = val();
        else if (k == "--free_out") a.free_out = val();
        else if (k == "--goldens") a.goldens = val();
        else if (k == "--xclbin_dir") a.xclbin_dir = val();
        else if (k == "--abort_every") a.abort_every = std::atoi(val().c_str());
        else if (k == "--abort_us") a.abort_us = std::atoi(val().c_str());
        else if (k == "--dec_abort_every") a.dec_abort_every = std::atoi(val().c_str());
        else if (k == "--dec_abort_us") a.dec_abort_us = std::atoi(val().c_str());
        else if (k == "--dec_reps") a.dec_reps = std::atoi(val().c_str());
        else if (k == "--gap_every") a.gap_every = std::atoi(val().c_str());
        else if (k == "--gap_s") a.gap_s = std::atof(val().c_str());
        else if (k == "--bench") a.bench = val();
        else if (k == "--bench_seconds") a.bench_seconds = std::atof(val().c_str());
        else if (k == "--iters") a.iters = std::atoi(val().c_str());
        else if (k == "--no_logits") a.no_logits = true;
        else if (k == "--api") a.api = true;
        else if (k == "--limit") a.limit = std::atoi(val().c_str());
        else if (k == "--only") {
            std::stringstream ss(val());
            std::string id;
            while (std::getline(ss, id, ',')) a.only.insert(id);
        } else {
            std::fprintf(stderr, "unknown argument %s\n", k.c_str());
            return 2;
        }
    }
    try {
        if (!a.goldens.empty()) return run_goldens(a);
        if (!a.bench.empty()) return a.api ? run_bench_api(a) : run_bench(a);
        if (a.manifest.empty() || a.out.empty()) throw std::runtime_error("--manifest and --out are needed");
        return a.api ? run_api(a) : run_traces(a);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
