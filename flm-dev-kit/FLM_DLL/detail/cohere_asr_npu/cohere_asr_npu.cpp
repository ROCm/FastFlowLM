// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_npu.cpp
/// \brief cohere_asr_npu: the engine's public class (include/models/cohere_asr/cohere_asr_npu.hpp) over the pieces in audio/,
///        decoder/ and npu/.
#include "models/cohere_asr/cohere_asr_npu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

#include "npu_utils/npu_utils.hpp"
#include "align/cohere_asr_align_heads.hpp"
#include "align/cohere_asr_aligner.hpp"
#include "audio/cohere_asr_encoder.hpp"
#include "audio/cohere_asr_mel.hpp"
#include "decoder/cohere_asr_decoder.hpp"
#include "decoder/cohere_asr_tokenizer.hpp"
#include "npu/cohere_asr_gemm_npu.hpp"
#include "npu/cohere_asr_chain.hpp"
#include "npu/cohere_asr_align_npu.hpp"
#include "npu/cohere_asr_dec_chain.hpp"

namespace {
using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

/// the chat template's languages (the tokenizer has prompt tokens for many more, which the model was not trained on)
const std::set<std::string>& languages() {
    static const std::set<std::string> l = {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"};
    return l;
}

/// the code points of UTF-8 text (a malformed byte as itself)
std::vector<char32_t> code_points(const std::string& s) {
    std::vector<char32_t> r;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i];
        const int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        char32_t cp = n == 1 ? c : n == 2 ? (c & 0x1F) : n == 3 ? (c & 0x0F) : (c & 0x07);
        int k = 1;
        for (; k < n && i + k < s.size() && ((unsigned char)s[i + k] >> 6) == 2; k++) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
        r.push_back(k == n ? cp : c);
        i += k == n ? n : 1;
    }
    return r;
}

/// the processor's _is_chinese_or_japanese_char: CJK ideographs and kana
bool chinese_or_japanese(char32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2A6DF) ||
           (c >= 0x2A700 && c <= 0x2B73F) || (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B820 && c <= 0x2CEAF) ||
           (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F) || (c >= 0x3040 && c <= 0x30FF) ||
           (c >= 0x31F0 && c <= 0x31FF) || (c >= 0xFF66 && c <= 0xFF9F);
}

/// Unicode category L, roughly: ASCII letters, and the code points from U+00C0 on outside the usual blocks of marks,
/// punctuation, digits and symbols
bool letter(char32_t c) {
    if (c < 0x80) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    if (c < 0xC0 || c == 0xD7 || c == 0xF7) return false;
    if ((c >= 0x0300 && c <= 0x036F) || (c >= 0x0660 && c <= 0x0669) || (c >= 0x2000 && c <= 0x2BFF) ||
        (c >= 0x3000 && c <= 0x303F) || (c >= 0xFE00 && c <= 0xFE6F) || (c >= 0xFF00 && c <= 0xFF20) ||
        (c >= 0xFF3B && c <= 0xFF40) || (c >= 0xFF5B && c <= 0xFF65) || c >= 0x1F000)
        return chinese_or_japanese(c);
    return true;
}

/// the processor's _is_chinese_or_japanese_script: most letters are Chinese characters or kana
bool chinese_or_japanese_script(const std::string& text) {
    int letters = 0, cj = 0;
    for (char32_t c : code_points(text))
        if (letter(c)) {
            letters++;
            cj += chinese_or_japanese(c);
        }
    return 2 * cj > letters;
}

std::vector<std::string> split_spaces(const std::string& s) {
    std::vector<std::string> r;
    for (size_t i = 0; i < s.size();) {
        const size_t j = s.find(' ', i);
        const size_t e = j == std::string::npos ? s.size() : j;
        if (e > i) r.push_back(s.substr(i, e - i));
        i = e + 1;
    }
    return r;
}

double round2(double x) { return std::round(x * 100.0) / 100.0; }

/// COHERE_ASR_ENC_PROF=1: a line per encoded chunk on stderr (its stages' times)
bool enc_prof() {
    static const bool on = [] {
        const char* e = std::getenv("COHERE_ASR_ENC_PROF");
        return e && *e && *e != '0';
    }();
    return on;
}

/// COHERE_ASR_ALIGN_DUMP=DIR: the aligner's inputs of every aligned chunk, for the aligner tests (test/align_npu_test.cpp):
/// DIR/<pid>_<n>/meta.txt (valid frames, head frames, classes; then per word its label count, the labels and the text),
/// ctc.bf16 [head frames][classes] and boundary.bf16 [valid][2], as bf16 bits (rounded to nearest even), the NPU heads' format
const char* align_dump_dir() {
    static const char* dir = std::getenv("COHERE_ASR_ALIGN_DUMP");
    return dir && *dir ? dir : nullptr;
}
void dump_alignment(const std::vector<cohere_asr_align::word_labels>& words, const float* ctc, int frames, int classes, int stride,
                    const float* boundary, int valid) {
    const char* dir = align_dump_dir();
    if (!dir || !boundary || !ctc) return;
    static std::atomic<int> count{0};
    const std::string d = std::string(dir) + "/" + std::to_string(getpid()) + "_" + std::to_string(count++);
    std::filesystem::create_directories(d);
    auto bf = [](float x) {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
    };
    std::vector<uint16_t> b((size_t)frames * classes);
    for (int t = 0; t < frames; t++)
        for (int c = 0; c < classes; c++) b[(size_t)t * classes + c] = bf(ctc[(size_t)t * stride + c]);
    if (FILE* f = std::fopen((d + "/ctc.bf16").c_str(), "wb")) {
        std::fwrite(b.data(), 2, b.size(), f);
        std::fclose(f);
    }
    b.resize((size_t)valid * 2);
    for (size_t i = 0; i < b.size(); i++) b[i] = bf(boundary[i]);
    if (FILE* f = std::fopen((d + "/boundary.bf16").c_str(), "wb")) {
        std::fwrite(b.data(), 2, b.size(), f);
        std::fclose(f);
    }
    if (FILE* f = std::fopen((d + "/meta.txt").c_str(), "w")) {
        std::fprintf(f, "%d %d %d\n", valid, frames, classes);
        for (const auto& w : words) {
            std::fprintf(f, "%zu", w.labels.size());
            for (int l : w.labels) std::fprintf(f, " %d", l);
            std::fprintf(f, " %s\n", w.text.c_str());
        }
        std::fclose(f);
    }
}

/// chunks decoded together: COHERE_ASR_DECODE_BATCH (default 16; 1: one chunk after the other, each encoded then decoded)
/// COHERE_ASR_<part>: its own value, else the part's NPU mode (COHERE_ASR_NPU=all, the default: everything on the NPU), else
/// with COHERE_ASR_NPU=off the earlier default (encoder chain, decoder and aligner on the host)
std::string part_mode(const char* var, const char* npu_mode, const char* dflt) {
    const char* e = std::getenv(var);
    if (e && *e) return e;
    const char* all = std::getenv("COHERE_ASR_NPU");
    const std::string a = all && *all ? all : "all";
    if (a == "all") return npu_mode;
    if (a == "off") return dflt;
    throw std::runtime_error("cohere_asr_npu: COHERE_ASR_NPU is all (the default) or off");
}

/// chunks encoded ahead of the decoder's slots in the one-context path: COHERE_ASR_ENCODE_AHEAD (default 4; each holds a
/// ring slot of ~10 MB on the device until it is aligned)
int encode_ahead() {
    static const int a = [] {
        const char* e = std::getenv("COHERE_ASR_ENCODE_AHEAD");
        const int v = e && *e ? std::atoi(e) : 4;
        return std::clamp(v, 1, 64);
    }();
    return a;
}

int decode_batch() {
    static const int b = [] {
        const char* e = std::getenv("COHERE_ASR_DECODE_BATCH");
        const int v = e && *e ? std::atoi(e) : 16;
        return std::clamp(v, 1, 64);
    }();
    return b;
}
}  // namespace

struct cohere_asr_npu::Impl {
    std::mutex npu_mu;   // the encoder chain's and its gemm's calls
    std::unique_ptr<cohere_asr_gemm_npu> gemm;
    // COHERE_ASR_DECODER=npu: cohere_enc.xclbin's context (ring) or cohere_dec.xclbin; destroyed after the chain, whose ring
    // plans hold runs of its apps and its caches
    std::unique_ptr<cohere_asr_dec_chain> dec_npu;
    std::unique_ptr<cohere_asr_chain> chain;   // destroyed before the gemm whose window it set
    std::string encoder = "host", why_not_chain;
    std::unique_ptr<cohere_asr_encoder> enc;
    std::unique_ptr<cohere_asr_decoder> dec;
    std::unique_ptr<cohere_asr_tokenizer> tok;
    std::unique_ptr<cohere_asr_align_heads> heads;
    // one context for a request: the pass leaves each chunk on the device in a ring slot (cross keys / values in dec_npu's
    // caches, the heads' logits in the chain's), dec_npu and the aligner read it there (COHERE_ASR_ONE_CONTEXT=0: not)
    bool ring = false;
    std::string dec_where = "npu (cohere_dec)";
    std::string why_not_npu_decoder = "COHERE_ASR_DECODER=host (COHERE_ASR_NPU=all: everything on the NPU)";
    std::unique_ptr<cohere_asr_align_npu> aligner;   // COHERE_ASR_ALIGN=npu: cohere_align.xclbin
    std::string why_not_npu_aligner = "COHERE_ASR_ALIGN=host (COHERE_ASR_NPU=all: everything on the NPU)";
    std::string aligner_where = "npu";
    std::string why_not_npu_features;   // the pass runs, the features on the host: why
    cohere_asr_mel mel;
    timing t;
    std::vector<float> ctc;   // the CTC head's logits of the chunk being aligned
    bool pass = false;        // COHERE_ASR_ENCODER=pass: the encoder side as one NPU pass (cohere_asr_chain::encode)
    bool pcm = false;         // the pass makes the features too (encode_pcm: the package's melfe app; COHERE_ASR_MEL_NPU=0: not)
    std::mutex mu;   // one transcription at a time: the decoder's caches are per instance

    /// a decoded chunk's text, script and (timed: from the CTC logits [tokens][stride], or block 8's output h8 [tokens][768],
    /// and the boundary logits [frames][2]) words; the alignment's time goes to t
    void finish(chunk& c, const std::vector<int>& ids, const std::vector<int>& prompt, const options& opt, bool timed,
                const float* h8, const float* logits, int tokens, const float* boundary, int frames, timing& t, int ring_slot = -1);
    /// what encode() makes for a chunk: the decoder's cross keys / values, timed the CTC logits and the boundary head's input
    int pass_what(bool timed) const { return cohere_asr_chain::CROSS | (timed ? cohere_asr_chain::TIMED : 0); }
    std::vector<chunk> transcribe_batched(const float* samples, size_t n, const options& opt, int batch,
                                          const std::function<void(const chunk&)>& on_chunk, const std::function<bool()>& cancelled);
    /// cohere_asr_decoder::greedy_batch's control loop over dec_npu's slots (the same ids); returns the seconds spent
    /// in chunk setups and steps
    double greedy_npu(const std::vector<int>& prompt, int max_new, const std::function<bool(bool, cohere_asr_decoder::chunk_in&)>& pull,
                      const std::function<void(int, std::vector<int>)>& done, const std::function<bool()>& cancelled);
};

double cohere_asr_npu::Impl::greedy_npu(const std::vector<int>& prompt, int max_new,
                                        const std::function<bool(bool, cohere_asr_decoder::chunk_in&)>& pull,
                                        const std::function<void(int, std::vector<int>)>& done, const std::function<bool()>& cancelled) {
    cohere_asr_dec_chain& D = *dec_npu;
    const cohere_asr_decoder_config& cfg = dec->config();
    const int B = D.slots(), hd = cfg.head_dim, H = cfg.d_model / cfg.head_dim;
    const auto t_begin = D.total_timing();
    double t_cross = 0;
    struct slot {
        int id = -1;
        size_t next = 0;
        std::vector<int> ids;
    };
    std::vector<slot> S(B);
    // a slot takes a chunk: from the encoder output (bridge, cross keys / values on the host) or from the pass's cross
    // keys / values ([layer][head][n][128] -> the slot's rows [K' 1024 | V 1024])
    auto load = [&](int s, const cohere_asr_decoder::chunk_in& c) {
        if (c.n > cohere_asr_dec_chain::MAX_ENC_ROWS)
            throw std::runtime_error("cohere_asr_npu: a chunk of " + std::to_string(c.n) + " encoder rows for the NPU decoder");
        S[s].id = c.id;
        S[s].next = 0;
        S[s].ids = prompt;
        if (c.ring >= 0) {   // already on the device
            D.set_cross_rows(s, c.n, c.ring);
            return;
        }
        if (!c.ck) {
            D.set_audio(s, c.enc, c.n);
            return;
        }
        const auto t0 = clk::now();
        for (int l = 0; l < cfg.layers; l++) {
            const cohere_asr_dec_chain::cross_target t = D.cross(l, s);
            uint16_t* dst = t.buf->data() + t.first_elem;
            for (int j = 0; j < c.n; j++)
                for (int h = 0; h < H; h++) {
                    const size_t src = (((size_t)l * H + h) * c.n + j) * hd;
                    std::memcpy(dst + (size_t)j * 2 * cfg.d_model + (size_t)h * hd, c.ck + src, hd * 2);
                    std::memcpy(dst + (size_t)j * 2 * cfg.d_model + cfg.d_model + (size_t)h * hd, c.cv + src, hd * 2);
                }
            t.buf->sync_range_to_device_exact(t.first_elem * 2, (size_t)c.n * 2 * cfg.d_model * 2);
        }
        D.set_cross_rows(s, c.n);
        t_cross += since(t0);
    };
    std::vector<int> tokens(B), out(B);
    int active = 0;
    while (true) {
        // free slots take the chunks that are ready; with no slot busy, wait for one (or the end)
        for (int s = 0; s < B; s++) {
            if (S[s].id >= 0) continue;
            cohere_asr_decoder::chunk_in c;
            if (!pull(active == 0, c)) break;
            load(s, c);
            active++;
        }
        if (active == 0) break;
        if (cancelled && cancelled()) break;
        for (int s = 0; s < B; s++) tokens[s] = S[s].id >= 0 ? S[s].ids[S[s].next] : -1;
        D.step(tokens.data(), out.data());
        for (int s = 0; s < B; s++) {
            slot& x = S[s];
            if (x.id < 0 || ++x.next < x.ids.size()) continue;   // idle, or still in the prompt
            x.ids.push_back(out[s]);
            if (out[s] != cfg.eos && (int)(x.ids.size() - prompt.size()) < max_new &&
                (int)x.ids.size() < cohere_asr_dec_chain::MAX_POSITIONS)
                continue;
            const int id = x.id;
            std::vector<int> ids = std::move(x.ids);
            x = slot{};
            active--;
            done(id, std::move(ids));
        }
    }
    const auto t_end = D.total_timing();
    return (t_end.device - t_begin.device) + (t_end.host - t_begin.host) + (t_end.audio - t_begin.audio) + t_cross;
}

void cohere_asr_npu::Impl::finish(chunk& c, const std::vector<int>& ids, const std::vector<int>& prompt, const options& opt, bool timed,
                                  const float* h8, const float* logits, int tokens, const float* boundary, int frames, timing& tm,
                                  int ring_slot) {
    const cohere_asr_align::params ap;
    c.text = tok->decode(ids);
    c.no_space = opt.language == "ja" || opt.language == "zh" || (opt.language.empty() && chinese_or_japanese_script(c.text));
    if (!timed || c.text.empty()) return;
    const auto t0 = clk::now();
    // the processor's words: the text's, split at spaces, or for Chinese and Japanese its tokens'
    const std::vector<int> gen(ids.begin() + std::min(prompt.size(), ids.size()), ids.end());
    std::vector<cohere_asr_align::word_labels> words;
    for (std::string& w : c.no_space ? tok->token_texts(gen) : split_spaces(c.text)) {
        std::vector<int> labels = opt.ctc_labels(w);
        labels.erase(std::remove(labels.begin(), labels.end(), ap.blank), labels.end());
        words.push_back({std::move(w), std::move(labels)});
    }
    int stride = chain ? chain->ctc_stride() : 0;
    std::vector<float> ring_bnd;
    // the ring's logits: on the device for the NPU aligner, on the host when it cannot (or for the dump)
    auto host_logits = [&] {
        if (ring_slot < 0 || logits) return;
        chain->ring_logits_host(ring_slot, tokens, frames, ctc, ring_bnd);
        logits = ctc.data(), boundary = ring_bnd.data();
    };
    if (!logits && ring_slot < 0) {
        heads->timestamp_logits(h8, tokens, ctc);
        logits = ctc.data();
        stride = heads->stride();
    }
    if (align_dump_dir()) host_logits();
    dump_alignment(words, logits, tokens, heads->classes(), stride, boundary, frames);
    // on the NPU when it is on and the chunk within its limits, else (and after a failure) on the host: the same words
    cohere_asr_align::result r;
    bool done = false;
    if (aligner) {
        try {
            if (logits) done = aligner->align(words, logits, tokens, heads->classes(), stride, boundary, frames, r, ap);
            else done = aligner->align(words, chain->ring_logits(ring_slot, tokens, frames), r, ap);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "cohere_asr_npu: the NPU aligner failed (%s); aligning on the host from now on\n", ex.what());
            why_not_npu_aligner = ex.what();
            aligner.reset();
        }
    }
    if (!done) {
        host_logits();
        r = cohere_asr_align::align_row(words, logits, tokens, heads->classes(), stride, boundary, frames, ap);
    }
    // the timed words in order; a word without labels (punctuation alone) joins the word before it, or the first
    if (!r.words.empty()) {
        const std::string sep = c.no_space ? "" : " ";
        std::string lead;
        size_t k = 0;
        for (const auto& w : words) {
            if (w.labels.empty()) {
                if (c.words.empty()) lead += (lead.empty() ? "" : sep) + w.text;
                else c.words.back().text += sep + w.text;
                continue;
            }
            const auto& t = r.words[k++];
            c.words.push_back({(lead.empty() ? "" : lead + sep) + w.text, round2(c.start + t.start), round2(c.start + t.end)});
            lead.clear();
        }
    }
    tm.alignment += since(t0);
}

/// The chunks encoded on one thread (the NPU's work, at most `batch` ahead of the decoder) while this one decodes them in
/// batches (greedy_batch), aligns each as it ends and hands them over in order.
std::vector<cohere_asr_npu::chunk> cohere_asr_npu::Impl::transcribe_batched(const float* samples, size_t n, const options& opt,
                                                                           int batch, const std::function<void(const chunk&)>& on_chunk,
                                                                           const std::function<bool()>& cancelled) {
    const std::vector<int> prompt = tok->prompt(opt.language, opt.punctuation, opt.verbatim);
    const bool timed = opt.timestamps && opt.ctc_labels;
    std::vector<int> keep;
    if (timed) keep = {cohere_asr_align_heads::timestamp_block, cohere_asr_align_heads::boundary_block};
    const auto ranges = mel.chunks(samples, n);
    const size_t N = ranges.size();
    struct encoded {
        int frames = 0, tokens = 0;
        std::vector<float> enc, h8, boundary;   // encoder output; timed: block 8's output, the boundary logits
        std::vector<uint16_t> ck, cv;           // pass: the cross keys / values instead of enc
        std::vector<float> logits;              // pass, timed: the CTC logits instead of h8
        int ring = -1;                          // ring: its slot (cross keys / values, logits on the device)
    };
    std::vector<encoded> E(N);
    std::vector<chunk> ready_chunks(N);
    std::vector<char> ready(N, 0);
    std::mutex m;
    std::condition_variable cv;
    size_t produced = 0, pulled = 0;
    bool producer_end = false, stop = false;
    std::vector<int> free_ring;   // ring: the free slots (a chunk holds one from its pass to its alignment)
    if (ring)
        for (int q = dec_npu->ring() - 1; q >= 0; q--) free_ring.push_back(q);
    std::exception_ptr producer_error;
    timing tp;   // the producer's: features, encoder, boundary head

    std::thread producer([&] {
        try {
            for (size_t i = 0; i < N; i++) {
                int q = -1;
                {
                    std::unique_lock<std::mutex> lk(m);
                    cv.wait(lk, [&] { return stop || (produced - pulled < (size_t)batch && (!ring || !free_ring.empty())); });
                    if (stop) break;
                    if (ring) q = free_ring.back(), free_ring.pop_back();
                }
                const auto [b, e] = ranges[i];
                encoded& x = E[i];
                if (chain)   // this chunk's plan while its features are made, the next one's while it runs
                    for (size_t j = i ? i + 1 : 0; j <= i + 1 && j < N; j++) {
                        const int fr = mel.frames(ranges[j].second - ranges[j].first);
                        if (pcm) chain->prepare_encode_pcm(ranges[j].second - ranges[j].first, pass_what(timed) | (ring ? cohere_asr_chain::RING : 0));
                        else if (pass) chain->prepare_encode(fr, pass_what(timed));
                        else chain->prepare(cohere_asr_tokens(fr), 0, enc->config().layers - 1, keep);
                    }
                auto t0 = clk::now();
                std::vector<float> f;
                if (!pcm) f = mel.features(samples + b, e - b);   // else the pass makes them
                x.frames = mel.frames(e - b);
                tp.features += since(t0);
                if (x.frames > 0 && pass) {
                    t0 = clk::now();
                    cohere_asr_chain::pass_out o;
                    if (ring) chain->encode_pcm_to(samples + b, e - b, pass_what(timed), q, o), x.ring = q;
                    else if (pcm) chain->encode_pcm(samples + b, e - b, pass_what(timed), o);
                    else chain->encode(f.data(), x.frames, pass_what(timed), o);
                    tp.encoder += since(t0);
                    x.tokens = o.tokens;
                    if (enc_prof()) {
                        const auto ct = chain->last_timing();
                        std::fprintf(stderr, "[encoder] chunk %zu: %d tokens, %.0f ms: one pass (plan %.0f, device %.0f, host %.0f)\n", i, o.tokens,
                                     since(t0) * 1e3, ct.plan * 1e3, ct.device * 1e3, ct.host * 1e3);
                    }
                    x.ck = std::move(o.ck);
                    x.cv = std::move(o.cv);
                    if (timed && !ring) {
                        t0 = clk::now();
                        x.logits = std::move(o.ctc);
                        if (!o.bnd.empty()) x.boundary = std::move(o.bnd);   // the head's blocks ran on the NPU
                        else heads->boundary_from_input(o.bnd_x.data(), x.frames, x.boundary);
                        tp.alignment += since(t0);
                    }
                } else if (x.frames > 0) {
                    t0 = clk::now();
                    cohere_asr_encoder::output o;
                    enc->encode(f.data(), x.frames, o, keep);
                    tp.encoder += since(t0);
                    x.tokens = o.tokens;
                    if (enc_prof()) {
                        const auto& et = enc->last_timing();
                        std::fprintf(stderr, "[encoder] chunk %zu: %d tokens, %.0f ms: subsampler %.0f, blocks %.0f", i, o.tokens,
                                     since(t0) * 1e3, et.sub * 1e3, et.blocks * 1e3);
                        if (chain) {
                            const auto ct = chain->last_timing();
                            std::fprintf(stderr, " (plan %.0f, device %.0f, host %.0f)", ct.plan * 1e3, ct.device * 1e3, ct.host * 1e3);
                        }
                        std::fprintf(stderr, "\n");
                    }
                    x.enc = std::move(o.enc);
                    if (timed) {
                        t0 = clk::now();
                        x.h8 = std::move(o.keep[0]);
                        heads->boundary_logits(o.keep[1].data(), o.tokens, f.data(), x.frames, x.boundary);
                        tp.alignment += since(t0);
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(m);
                    if (q >= 0 && x.ring < 0) free_ring.push_back(q);   // nothing encoded into it
                    produced = i + 1;
                }
                cv.notify_all();
            }
        } catch (...) {
            producer_error = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lk(m);
            producer_end = true;
        }
        cv.notify_all();
    });
    struct joiner {   // the producer stops and is joined however this ends
        std::thread& th;
        std::mutex& m;
        std::condition_variable& cv;
        bool& stop;
        ~joiner() {
            {
                std::lock_guard<std::mutex> lk(m);
                stop = true;
            }
            cv.notify_all();
            if (th.joinable()) th.join();
        }
    } join_producer{producer, m, cv, stop};

    std::vector<chunk> out;
    size_t next_emit = 0;
    timing tc;   // this thread's: decoder, alignment
    auto finished = [&](int id, std::vector<int> ids) {   // a chunk decoded: its text and words, then the ready ones in order
        chunk& c = ready_chunks[id];
        c.start = (double)ranges[id].first / sample_rate;
        c.end = (double)ranges[id].second / sample_rate;
        if (!ids.empty()) {
            tc.tokens += (int)(ids.size() - prompt.size());
            finish(c, ids, prompt, opt, timed, E[id].h8.data(), E[id].logits.empty() ? nullptr : E[id].logits.data(), E[id].tokens,
                   E[id].boundary.empty() ? nullptr : E[id].boundary.data(), E[id].frames, tc, E[id].ring);
        }
        if (E[id].ring >= 0) {   // aligned: its ring slot is free
            {
                std::lock_guard<std::mutex> lk(m);
                free_ring.push_back(E[id].ring);
            }
            cv.notify_all();
        }
        E[id] = encoded{};
        ready[id] = 1;
        while (next_emit < N && ready[next_emit]) {
            out.push_back(std::move(ready_chunks[next_emit++]));
            if (on_chunk) on_chunk(out.back());
        }
    };
    auto pull = [&](bool wait, cohere_asr_decoder::chunk_in& c) {
        while (true) {
            size_t i;
            {
                std::unique_lock<std::mutex> lk(m);
                if (wait) cv.wait(lk, [&] { return pulled < produced || producer_end; });
                if (pulled >= produced) return false;
                i = pulled++;
            }
            cv.notify_all();
            if (E[i].tokens == 0) {   // no frames: an empty chunk
                finished((int)i, {});
                continue;
            }
            c = {(int)i, E[i].enc.data(), E[i].tokens};
            if (!E[i].ck.empty()) c.ck = E[i].ck.data(), c.cv = E[i].cv.data();
            c.ring = E[i].ring;
            return true;
        }
    };
    if (dec_npu) {
        tc.decoder = greedy_npu(prompt, opt.max_new_tokens, pull, finished, cancelled);
    } else {
        dec->greedy_batch(batch, prompt, opt.max_new_tokens, pull, finished, cancelled);
        tc.decoder = dec->audio_seconds() + dec->step_seconds();
    }
    {
        std::lock_guard<std::mutex> lk(m);
        stop = true;
    }
    cv.notify_all();
    producer.join();
    if (producer_error && !(cancelled && cancelled())) std::rethrow_exception(producer_error);
    t.features = tp.features;
    t.encoder = tp.encoder;
    t.decoder = tc.decoder;
    t.alignment = tp.alignment + tc.alignment;
    t.tokens = tc.tokens;
    return out;
}

cohere_asr_npu::cohere_asr_npu(npu_xclbin_manager* npu, const std::string& model_dir, const std::string& gemm_xclbin) {
    namespace fs = std::filesystem;
    const fs::path dir(model_dir), weights = dir / "model.safetensors", tokenizer = dir / "tokenizer.json";
    for (const fs::path& p : {weights, tokenizer})
        if (!fs::exists(p)) throw std::runtime_error("cohere_asr_npu: " + p.string() + " not found");
    auto I = std::make_unique<Impl>();
    npu_app_manager* enc_mgr = nullptr;   // cohere_enc's, when the chain is up
    if (npu && !gemm_xclbin.empty()) {
        // COHERE_ASR_ENCODER=chain (default): the blocks as one chain in cohere_enc.xclbin's context, the subsampler's
        // products in it too; pass: the encoder side as one NPU pass in that context (cohere_asr_chain::encode: the
        // subsampler to the cross keys / values and the alignment heads' products; the chain when the package cannot);
        // gemm: the products on audio_gemm.xclbin, the rest on the host
        const std::string mode = part_mode("COHERE_ASR_ENCODER", "pass", "chain");
        if (mode != "chain" && mode != "pass" && mode != "gemm")
            throw std::runtime_error("cohere_asr_npu: COHERE_ASR_ENCODER is chain, pass or gemm");
        const fs::path dir = fs::path(gemm_xclbin).parent_path();
        const fs::path enc_xclbin = dir / "cohere_enc.xclbin", enc_switches = dir / "cohere_enc.switches";
        if (mode == "gemm") I->why_not_chain = "COHERE_ASR_ENCODER=gemm";
        else if (!fs::exists(enc_xclbin) || !fs::exists(enc_switches)) I->why_not_chain = "no cohere_enc.xclbin / .switches in " + dir.string();
        else if (npu->is_preemption_enabled()) I->why_not_chain = "preemption is on (a chain is a runlist)";
#ifdef FLM_USE_HRX
        // the chain is XRT only: do not open (and hold) cohere_enc's context for it
        if (I->why_not_chain.empty()) I->why_not_chain = "the chain is XRT only";
#endif
        if (I->why_not_chain.empty()) {
            try {
                npu_app_manager* m = npu->register_xclbin(enc_xclbin.string());
                enc_mgr = m;
                auto g = std::make_unique<cohere_asr_gemm_npu>(m, &I->npu_mu, /*bf16_x=*/true);
                I->chain = std::make_unique<cohere_asr_chain>(m, enc_switches.string(), weights.string(), *g, &I->npu_mu);
                I->gemm = std::move(g);
                I->encoder = "chain";
                if (mode == "pass") {
                    I->pass = I->chain->can_encode(cohere_asr_chain::CROSS | cohere_asr_chain::TIMED);
                    if (I->pass) I->encoder = "pass";
                    else I->why_not_chain = "COHERE_ASR_ENCODER=pass: the package cannot encode in one pass";
                    I->pcm = I->pass && I->chain->can_encode_pcm();   // and the features in it
                    if (I->pass && !I->pcm) {
                        const char* m = std::getenv("COHERE_ASR_MEL_NPU");
                        I->why_not_npu_features = m && std::string(m) == "0" ? "COHERE_ASR_MEL_NPU=0"
                                                                             : "the package has no melfe app";
                    }
                }
            } catch (const std::exception& ex) {
                I->chain.reset();
                I->why_not_chain = ex.what();
            }
        }
        if (!I->gemm) {
            if (!fs::exists(gemm_xclbin)) throw std::runtime_error("cohere_asr_npu: " + gemm_xclbin + " not found");
            I->gemm = std::make_unique<cohere_asr_gemm_npu>(npu->register_xclbin(gemm_xclbin));
            I->encoder = "gemm";
        }
        // COHERE_ASR_ALIGN=npu: the word alignment as the encoder package's align app (cohere_enc's context, windows
        // [cold_align, call]) or, without it, on cohere_align.xclbin (its own context); host (default)
        const std::string align_mode = part_mode("COHERE_ASR_ALIGN", "npu", "host");
        if (align_mode != "host" && align_mode != "npu") throw std::runtime_error("cohere_asr_npu: COHERE_ASR_ALIGN is host or npu");
        const fs::path align_xclbin = dir / "cohere_align.xclbin";
        if (align_mode == "npu") {
            std::function<flm_rt::run()> cold_align = I->chain ? I->chain->cold_window("align") : std::function<flm_rt::run()>{};
            if (cold_align) {
                try {
                    I->aligner = std::make_unique<cohere_asr_align_npu>(enc_mgr, &I->npu_mu);
                    I->aligner->set_window(std::move(cold_align));
                    I->aligner_where = "npu (cohere_enc)";
                    I->why_not_npu_aligner.clear();
                } catch (const std::exception& ex) {
                    I->aligner.reset();
                    I->why_not_npu_aligner = ex.what();
                }
            } else if (!fs::exists(align_xclbin)) {
                I->why_not_npu_aligner = "no " + align_xclbin.string();
            } else {
                try {
                    I->aligner = std::make_unique<cohere_asr_align_npu>(npu->register_xclbin(align_xclbin.string()));
                    I->aligner_where = "npu (cohere_align)";
                    I->why_not_npu_aligner.clear();
                } catch (const std::exception& ex) {
                    I->why_not_npu_aligner = ex.what();
                }
            }
        }
    } else {
        I->why_not_npu_aligner = "no NPU";
    }
    I->enc = std::make_unique<cohere_asr_encoder>(weights.string(), cohere_asr_encoder_config{}, I->gemm.get(), false, I->chain.get());
    I->dec = std::make_unique<cohere_asr_decoder>(weights.string());
    // COHERE_ASR_DECODER=npu: the batched decoder's steps on the NPU (cohere_dec.xclbin + cohere_dec.switches beside
    // audio_gemm.xclbin; COHERE_ASR_DECODE_BATCH slots, the control loop on the host); host (default)
    const std::string dec_mode = part_mode("COHERE_ASR_DECODER", "npu", "host");
    if (dec_mode != "host" && dec_mode != "npu") throw std::runtime_error("cohere_asr_npu: COHERE_ASR_DECODER is host or npu");
    if (dec_mode == "npu") {
        const fs::path dir = fs::path(gemm_xclbin).parent_path();
        const fs::path dec_xclbin = dir / "cohere_dec.xclbin", dec_switches = dir / "cohere_dec.switches";
        // one context: the decoder's apps in cohere_enc, the pass leaves each chunk there (ring slots); else cohere_dec
        const char* oc = std::getenv("COHERE_ASR_ONE_CONTEXT");
        std::string why_not_one;
        // the app dec: dec_one (gemm_bf16 and dec_rows side by side, the .rtp file has a line per kernel), or dec_rows alone
        const int one_rtp = I->chain ? I->chain->app_rtp("dec.rtp_dec_rows") : -1;
        const int dec_rtp = one_rtp >= 0 ? one_rtp : I->chain ? I->chain->app_rtp("dec") : -1;
        if (oc && std::string(oc) == "0") why_not_one = "COHERE_ASR_ONE_CONTEXT=0";
        else if (!I->chain || !I->pcm) why_not_one = "the encoder is not one pass from the samples";
        else if (dec_rtp < 0) why_not_one = "cohere_enc has no dec app";
        else {
            try {
                const int B = decode_batch();
                I->dec_npu = std::make_unique<cohere_asr_dec_chain>(enc_mgr, (dir / "cohere_enc.switches").string(), weights.string(), B,
                                                                     nullptr, B + encode_ahead(), dec_rtp, one_rtp >= 0);
                I->chain->attach_decoder(I->dec_npu.get());
                if (!I->chain->can_encode_to()) throw std::runtime_error("the pass cannot write into the decoder's caches");
                I->ring = true;
                I->dec_where = one_rtp >= 0 ? "npu (cohere_enc, one context, dec_one)" : "npu (cohere_enc, one context)";
                I->why_not_npu_decoder.clear();
            } catch (const std::exception& ex) {
                if (I->chain) I->chain->attach_decoder(nullptr);
                I->dec_npu.reset();
                why_not_one = ex.what();
            }
        }
        if (I->dec_npu) {
        } else if (!npu || gemm_xclbin.empty()) I->why_not_npu_decoder = "no NPU";
        else if (!fs::exists(dec_xclbin) || !fs::exists(dec_switches)) I->why_not_npu_decoder = "no cohere_dec.xclbin / .switches in " + dir.string();
        else if (npu->is_preemption_enabled()) I->why_not_npu_decoder = "preemption is on (a step is a runlist)";
        else {
            try {
                I->dec_npu = std::make_unique<cohere_asr_dec_chain>(npu->register_xclbin(dec_xclbin.string()), dec_switches.string(),
                                                                     weights.string(), decode_batch());
                I->why_not_npu_decoder = "not one context: " + why_not_one;
            } catch (const std::exception& ex) {
                I->why_not_npu_decoder = ex.what();
            }
        }
    }
    I->tok = std::make_unique<cohere_asr_tokenizer>(tokenizer.string());
    I->heads = std::make_unique<cohere_asr_align_heads>(weights.string(), I->gemm.get());
    impl_ = I.release();
}

cohere_asr_npu::~cohere_asr_npu() { delete impl_; }

bool cohere_asr_npu::has_language(const std::string& language) const {
    return languages().count(language) && impl_->tok->id("<|" + language + "|>") >= 0;
}

cohere_asr_npu::timing cohere_asr_npu::last_timing() const { return impl_->t; }

std::string cohere_asr_npu::decoder(std::string* why_not_npu) const {
    if (why_not_npu) *why_not_npu = impl_->why_not_npu_decoder;
    return impl_->dec_npu ? impl_->dec_where : "host";
}

std::string cohere_asr_npu::aligner(std::string* why_not_npu) const {
    if (why_not_npu) *why_not_npu = impl_->why_not_npu_aligner;
    return impl_->aligner ? impl_->aligner_where : "host";
}

std::string cohere_asr_npu::features(std::string* why_not_npu) const {
    if (why_not_npu) *why_not_npu = impl_->why_not_npu_features;
    return impl_->pcm ? "npu" : "host";
}

std::string cohere_asr_npu::encoder(std::string* why_not_chain) const {
    if (why_not_chain) *why_not_chain = impl_->why_not_chain;
    return impl_->encoder;
}

std::vector<cohere_asr_npu::chunk> cohere_asr_npu::transcribe(const float* samples, size_t n, const options& opt,
                                                              const std::function<void(const chunk&)>& on_chunk,
                                                              const std::function<bool()>& cancelled) {
    Impl& I = *impl_;
    std::lock_guard<std::mutex> lock(I.mu);
    if (!opt.language.empty() && !has_language(opt.language))
        throw std::invalid_argument("cohere_asr_npu: unsupported language '" + opt.language + "'");
    I.t = {};
    if (opt.timestamps && !opt.ctc_labels) throw std::invalid_argument("cohere_asr_npu: timestamps need options::ctc_labels");
    if (decode_batch() > 1 || I.dec_npu) return I.transcribe_batched(samples, n, opt, decode_batch(), on_chunk, cancelled);
    const std::vector<int> prompt = I.tok->prompt(opt.language, opt.punctuation, opt.verbatim);
    const bool timed = opt.timestamps && opt.ctc_labels;
    std::vector<int> keep;
    if (timed) keep = {cohere_asr_align_heads::timestamp_block, cohere_asr_align_heads::boundary_block};
    std::vector<float> boundary;
    std::vector<chunk> out;
    const auto ranges = I.mel.chunks(samples, n);
    for (size_t ci = 0; ci < ranges.size(); ci++) {
        const auto [b, e] = ranges[ci];
        if (cancelled && cancelled()) break;
        if (I.chain)   // this chunk's plan while its features are made, the next one's while it runs
            for (size_t j = ci ? ci + 1 : 0; j <= ci + 1 && j < ranges.size(); j++) {
                const int fr = I.mel.frames(ranges[j].second - ranges[j].first);
                if (I.pcm) I.chain->prepare_encode_pcm(ranges[j].second - ranges[j].first, I.pass_what(timed));
                else if (I.pass) I.chain->prepare_encode(fr, I.pass_what(timed));
                else I.chain->prepare(cohere_asr_tokens(fr), 0, I.enc->config().layers - 1, keep);
            }
        auto t0 = clk::now();
        std::vector<float> f;
        if (!I.pcm) f = I.mel.features(samples + b, e - b);   // else the pass makes them
        const int frames = I.mel.frames(e - b);
        I.t.features += since(t0);
        chunk c;
        c.start = (double)b / sample_rate;
        c.end = (double)e / sample_rate;
        if (frames > 0 && I.pass) {
            t0 = clk::now();
            cohere_asr_chain::pass_out o;
            if (I.pcm) I.chain->encode_pcm(samples + b, e - b, I.pass_what(timed), o);
            else I.chain->encode(f.data(), frames, I.pass_what(timed), o);
            I.t.encoder += since(t0);
            t0 = clk::now();
            I.dec->set_audio(o.ck.data(), o.cv.data(), o.tokens);
            const std::vector<int> ids = I.dec->greedy(prompt, opt.max_new_tokens, nullptr, cancelled);
            I.t.decoder += since(t0);
            I.t.tokens += (int)(ids.size() - prompt.size());
            if (timed) {
                t0 = clk::now();
                if (!o.bnd.empty()) boundary = std::move(o.bnd);
                else I.heads->boundary_from_input(o.bnd_x.data(), frames, boundary);
                I.t.alignment += since(t0);
            }
            I.finish(c, ids, prompt, opt, timed, nullptr, timed ? o.ctc.data() : nullptr, o.tokens, boundary.data(), frames, I.t);
        } else if (frames > 0) {
            t0 = clk::now();
            cohere_asr_encoder::output o;
            I.enc->encode(f.data(), frames, o, keep);
            I.t.encoder += since(t0);
            t0 = clk::now();
            I.dec->set_audio(o.enc.data(), o.tokens);
            const std::vector<int> ids = I.dec->greedy(prompt, opt.max_new_tokens, nullptr, cancelled);
            I.t.decoder += since(t0);
            I.t.tokens += (int)(ids.size() - prompt.size());
            if (timed) {
                t0 = clk::now();
                I.heads->boundary_logits(o.keep[1].data(), o.tokens, f.data(), frames, boundary);
                I.t.alignment += since(t0);
            }
            I.finish(c, ids, prompt, opt, timed, timed ? o.keep[0].data() : nullptr, nullptr, o.tokens, boundary.data(), frames, I.t);
        }
        out.push_back(c);
        if (on_chunk) on_chunk(out.back());
    }
    return out;
}
