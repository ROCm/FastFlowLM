// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_npu.cpp
/// \brief The d1-omni-600M trunk and decision head (see d1o_npu.hpp).
///
/// Trunk block l: h += op(rmsnorm(h)); h += w2(silu(w1 x) * w3 x), x = rmsnorm(h). op is a short convolution
/// (in_proj -> b, c, u; y[t] = w0 bx[t-1] + w1 bx[t] + w2 bx[t+1]; out_proj(c * y)) or GQA attention (16 query heads,
/// 8 key/value heads of 64, RMSNorm on q and k, RoPE over the media and text positions). Media rows read only media
/// rows (attention keys, and the convolution's right neighbour of the last media row is dropped), so the media run
/// once per request; every question's text then reads their keys, values and last bx.
///
/// Head: h + type_emb[qtype], 2 pre-norm transformer layers (LayerNorm, MHA with biases, ReLU FFN) over each
/// question's text rows, then LayerNorm -> Linear -> GELU -> Linear(1) at the markers. Only the markers are read
/// after the last layer's attention, so its out_proj and FFN run on the marker rows alone.
#include "models/d1o/d1o_npu.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

#include <omp.h>

#include "nlohmann/json.hpp"
#include "d1o_attn.hpp"
#include "d1o_audio.hpp"
#include "d1o_gemm.hpp"
#include "d1o_simd.hpp"
#include "d1o_util.hpp"
#include "d1o_vision.hpp"

using namespace d1o;

namespace {

constexpr int D = 1024, HD = 64, HEADS = 16, KV_HEADS = 8, QKV = 3 * D;
constexpr int QKV_ATTN = D + 2 * KV_HEADS * HD;   // an attention layer's op: q, k, v (a conv layer's: QKV, b c u)
constexpr int HIDDEN = 4608;      // trunk FFN
constexpr int FFN_SPLIT = 2560;   // gate+up as two weights unless run_ffn's cores apply SwiGLU (bf16 y: at most 8192 columns)
constexpr int HEAD_FF = 4096;     // head FFN
constexpr int CHUNK = 1792;       // FFN rows per pass: what one streamed K=4608 call takes
constexpr int TYPES = 3;
constexpr int LANE_MIN = 512;     // text rows from which trunk_text runs as two lanes (the default)

/// lane i's part of an attention whose sequence j (lay.seqs[j]) has the query rows [t0[j], t0[j + 1]), lanes being the rows
/// [b[i], b[i + 1]): the 512-row query blocks of its rows. Empty when a lane does not split a question on a block boundary.
std::vector<std::vector<d1o_attn::seq_t>> lane_parts(const attn_layout& lay, const std::vector<int>& t0, const std::vector<int>& b) {
    const int nl = (int)b.size() - 1, nq = (int)t0.size() - 1;
    std::vector<std::vector<d1o_attn::seq_t>> parts(nl);
    for (int li = 0; li < nl; ++li)
        for (int j = 0; j < nq; ++j) {
            const int a = std::max(b[li], t0[j]) - t0[j], e = std::min(b[li + 1], t0[j + 1]) - t0[j];
            if (a >= e) continue;
            if (a % d1o_attn::PAD || (e % d1o_attn::PAD && e != t0[j + 1] - t0[j])) return {};
            const d1o_attn::seq_t& s = lay.seqs[j];   // (no question is empty)
            parts[li].push_back({e - a, s.S, s.q_row + a, s.kv_row});
        }
    return parts;
}

/// the last lane out of the GEMM before a parted attention starts the switch into it (d1o_attn::switch_in): the array
/// switches while the lanes still write and pack Q / K / V. D1O_EARLY_SW=0: the first part switches.
bool early_switch() {
    static const bool on = [] {
        const char* e = std::getenv("D1O_EARLY_SW");
        return !(e && e[0] == '0');
    }();
    return on;
}

/// that last lane writes and packs only its K / V before the attention is submitted, its part held (d1o_attn::submit),
/// and its Q rows after: the other parts start as soon as every K / V row is in. D1O_LATE_Q=0: off.
bool late_q() {
    static const bool on = [] {
        const char* e = std::getenv("D1O_LATE_Q");
        return !(e && e[0] == '0');
    }();
    return on;
}

/// a thread that runs one job at a time (a lane of trunk_text_lanes past the first; kept, so its OpenMP team is made once)
class lane_worker {
    std::mutex mu_;
    std::condition_variable cv_;
    std::packaged_task<void()> job_;
    bool quit_ = false;
    std::thread t_;   // last: starts once the rest is made

public:
    lane_worker()
        : t_([this] {
              std::unique_lock<std::mutex> l(mu_);
              for (;;) {
                  cv_.wait(l, [this] { return quit_ || job_.valid(); });
                  if (quit_) return;
                  std::packaged_task<void()> job = std::move(job_);
                  l.unlock();
                  job();
                  l.lock();
              }
          }) {}
    ~lane_worker() {
        {
            std::lock_guard<std::mutex> l(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        t_.join();
    }
    std::future<void> post(std::function<void()> f) {
        std::packaged_task<void()> job(std::move(f));
        std::future<void> done = job.get_future();
        {
            std::lock_guard<std::mutex> l(mu_);
            job_ = std::move(job);
        }
        cv_.notify_all();
        return done;
    }
};

/// where trunk_text_lanes' lanes meet: a barrier of all n, and per lane the conv layers whose bx rows it has written. A
/// lane that fails wakes the others, which then fail too (instead of waiting for it forever). A lane waiting in barrier()
/// works on what another lane share()s meanwhile (the last lane's work before a barrier is the NPU's idle time).
class lane_sync {
    struct job_t {
        const std::function<void(int)>& f;
        const int n;
        std::atomic<int> next{0};
        int helpers = 0;   // lanes on it now (under mu_)
    };
    std::mutex mu_;
    std::condition_variable cv_;
    int n_, arrived_ = 0, gen_ = 0, edge_[d1o_gemm::LANES] = {};
    bool failed_ = false;
    job_t* job_ = nullptr;   // the shared work, at most one at a time

    void check() const {
        if (failed_) throw std::runtime_error("d1o: another lane failed");
    }
    /// the items of j not taken yet, on this thread's team
    static void work(job_t& j) {
#pragma omp parallel num_threads(d1o_simd::threads())
        for (int i; (i = j.next.fetch_add(1)) < j.n;) j.f(i);
    }

public:
    explicit lane_sync(int n) : n_(n) {}
    void fail() {
        {
            std::lock_guard<std::mutex> l(mu_);
            failed_ = true;
        }
        cv_.notify_all();
    }
    void barrier() {
        std::unique_lock<std::mutex> l(mu_);
        check();
        const int g = gen_;
        if (++arrived_ == n_) {
            arrived_ = 0;
            ++gen_;
            cv_.notify_all();
            return;
        }
        for (;;) {
            cv_.wait(l, [&] { return gen_ != g || failed_ || (job_ && job_->next < job_->n); });
            check();
            if (gen_ != g) return;
            job_t* j = job_;
            ++j->helpers;
            l.unlock();
            work(*j);
            l.lock();
            if (--j->helpers == 0) cv_.notify_all();
        }
    }
    /// f(i) for every i in [0, n), on this lane's team and on the teams of the lanes waiting in barrier(); returns when
    /// all are done
    void share(int n, const std::function<void(int)>& f) {
        job_t j{f, n};
        bool posted;
        {
            std::lock_guard<std::mutex> l(mu_);
            posted = !job_;
            if (posted) job_ = &j;
        }
        if (posted) cv_.notify_all();
        work(j);
        if (!posted) return;
        std::unique_lock<std::mutex> l(mu_);
        job_ = nullptr;
        cv_.wait(l, [&] { return j.helpers == 0; });
    }
    void set_edge(int lane, int n) {
        {
            std::lock_guard<std::mutex> l(mu_);
            edge_[lane] = n;
        }
        cv_.notify_all();
    }
    void wait_edge(int lane, int n) {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [&] { return edge_[lane] >= n || failed_; });
        check();
    }
    /// a lane past an attention's out_proj (every part it waits for is done); wait_attn_out(n): n of them
    void attn_out() {
        {
            std::lock_guard<std::mutex> l(mu_);
            ++attn_outs_;
        }
        cv_.notify_all();
    }
    void wait_attn_out(int n) {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [&] { return attn_outs_ >= n || failed_; });
        check();
    }

private:
    int attn_outs_ = 0;
};

}  // namespace

struct d1o_npu::Impl {
    struct layer_t {
        bool attn = false;
        std::vector<float> op_norm, ffn_norm;
        std::vector<float> taps;           // conv: 3 x D, tap-major
        std::vector<float> q_norm, k_norm;  // attention: HD each
        int op = -1, out = -1, ffn[2] = {-1, -1}, w2 = -1;   // gemm weights (op: in_proj, or q|k|v)
        int op_c = -1;   // a conv's in_proj as two (d1o_gemm::run_conv): op its b and x rows, op_c its c rows
        bool w2_exact = false;                               // run_ffn takes no exact_a w2
        bool op_exact = false;                               // op's y then goes through fp32 rows (no epi::raw)
    };
    /// a weight kept on the host as well: N rows of K / 8 bfp16 blocks, its fp32 bias
    struct host_w_t {
        std::vector<uint8_t> w;
        std::vector<float> b;
        int N = 0, K = 0;
    };
    /// y [M][w.N] (+)= w x + b (relu: then max(0, .)) of the M rows x [M][w.K], fp32 on the host; par: the outputs as
    /// 16-wide items over par (else this thread's team)
    static void gemv_host(const host_w_t& w, const float* x, int M, float* y, bool add, bool relu = false,
                          const d1o_attn::par_fn& par = nullptr) {
        const size_t pitch = (size_t)w.K / 8 * 9;
        for (int m0 = 0; m0 < M; m0 += 4) {   // 4 rows per read of the weight (an unused one repeats the last)
            const int mn = std::min(4, M - m0);
            const float* xr[4];
            for (int j = 0; j < 4; ++j) xr[j] = x + (size_t)(m0 + std::min(j, mn - 1)) * w.K;
            auto out = [&](int n) {
                const uint8_t* wr = w.w.data() + (size_t)n * pitch;
                __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
                for (int k = 0; k < w.K; k += 16) {
                    const __m512 wv = d1o_simd::decode2(wr + (size_t)k / 8 * 9, wr + (size_t)k / 8 * 9 + 9);
                    for (int j = 0; j < 4; ++j) acc[j] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xr[j] + k), acc[j]);
                }
                for (int j = 0; j < mn; ++j) {
                    float v = d1o_simd::hsum(acc[j]) + w.b[n];
                    float& o = y[(size_t)(m0 + j) * w.N + n];
                    if (add) v += o;
                    o = relu ? std::max(v, 0.f) : v;
                }
            };
            if (par)
                par((w.N + 15) / 16, [&](int c) {
                    for (int n = c * 16; n < std::min(w.N, c * 16 + 16); ++n) out(n);
                });
            else {
#pragma omp parallel for num_threads(d1o_simd::threads()) schedule(static)
                for (int n = 0; n < w.N; ++n) out(n);
            }
        }
    }
    struct head_layer_t {
        std::vector<float> n1w, n1b, n2w, n2b;
        int in = -1, out = -1, l1 = -1, l2 = -1;
        // host_mark, the last layer: in_kv in_proj's K|V rows (-1: none), the others its Q rows, out, l1 and l2 (empty: none)
        int in_kv = -1;
        host_w_t hq, hout, hl1, hl2;
    };
    /// what the text reads of the media prefix
    struct media_t {
        int P = 0;
        std::vector<std::vector<uint16_t>> k, v;   // per attention layer, P rows of 16 heads (the 8 K/V heads twice)
        std::vector<std::vector<float>> bx_last;   // per conv layer, b * u of the last media row
    };

    float eps = 1e-5f;
    std::vector<layer_t> layers;
    std::vector<uint16_t> embed;   // [vocab][D] bf16
    int vocab = 0;
    std::vector<float> emb_norm;
    std::vector<float> inv_freq;   // HD / 2
    std::vector<float> type_emb;   // [TYPES][D]
    std::vector<head_layer_t> head;
    std::vector<float> sc_nw, sc_nb, sc_w1, sc_b1, sc_w2;   // scorer: LayerNorm, Linear(D, D), Linear(D, 1)
    float sc_b2 = 0;

    std::mutex npu_lock;
    d1o_launch ll{{"cold_mm", "mm_then_attn", "attn_then_mm"}, "D1O"};   // before attn, which points to it
    std::unique_ptr<d1o_gemm> gemm;
    std::unique_ptr<d1o_attn> attn;
    bool prof = false;
    bool fuse_ffn = true;   // the FFN as one d1o_gemm::run_ffn (D1O_NO_FUSE=1: gate+up, then w2, through fp32 hidden rows)
    bool add_later = true;   // lanes: a residual add runs in the next product's pack (D1O_ADD_LATER=0: in its own pass)
    bool share_tail = true;  // lanes: a lane at the attention barrier helps with the others' qkv rows and K / V pack (D1O_SHARE=0: off)
    /// the last head layer's out_proj and FFN of up to this many marker rows per lane on the host, in fp32 (three NPU calls
    /// of a few rows each cost more than their weights' one read on the host); D1O_HOST_MARK=0: on the NPU
    int host_mark = 16;
    int lane_min = LANE_MIN;   // trunk_text as lanes from this many rows (D1O_LANES=0: never; D1O_LANES=n > 1: from n)
    int lanes_n = 2;           // lanes (D1O_NLANES, 2 to d1o_gemm::LANES)
    std::mutex stage_mu;    // stage_ms, from both lanes
    std::map<std::string, double> stage_ms;   // D1O_PROF: time per stage of one score() call
    /// adds the time from construction to stop() (or destruction) to stage_ms[name] (D1O_PROF only)
    struct stage_t {
        Impl* s;
        const char* name;
        clk::time_point t0 = clk::now();
        void stop() {
            if (s && s->prof) {
                std::lock_guard<std::mutex> g(s->stage_mu);
                s->stage_ms[name] += ms_since(t0);
            }
            s = nullptr;
        }
        ~stage_t() { stop(); }
    };
    std::string dump_dir;   // D1O_DUMP=<dir>: write the text rows after each stage as raw float32 (numerics bisection)
    // the attention calls on the host (fp32): by default the head's last layer, whose only Q rows are the markers;
    // D1O_HOST_ATTN=trunk,head,headlast replaces the set (none: every call on the NPU)
    std::set<std::string> host_attn{"headlast"};

    /// D1O_DUMP_ONLY=<name>,<name>...: only those dumps (the others take time that can hide a race)
    static bool dump_wanted(const std::string& name) {
        static const std::set<std::string> only = [] {
            std::set<std::string> s;
            std::stringstream ss(std::getenv("D1O_DUMP_ONLY") ? std::getenv("D1O_DUMP_ONLY") : "");
            for (std::string t; std::getline(ss, t, ',');) s.insert(t);
            return s;
        }();
        return only.empty() || only.count(name);
    }
    void dump(const std::string& name, const float* p, size_t n) const {
        if (dump_dir.empty() || !dump_wanted(name)) return;
        std::ofstream f(dump_dir + "/" + name + ".f32", std::ios::binary);
        f.write((const char*)p, (std::streamsize)(n * sizeof(float)));
    }
    void dump16(const std::string& name, const uint16_t* p, size_t n) const {
        if (dump_dir.empty() || !dump_wanted(name)) return;
        std::ofstream f(dump_dir + "/" + name + ".bf16", std::ios::binary);
        f.write((const char*)p, (std::streamsize)(n * sizeof(uint16_t)));
    }

    // scratch, grown as needed
    std::vector<float> x, buf, bx, hid;
    std::vector<uint16_t> cbuf;   // trunk_text conv: c rows (bf16, as in_proj returns them)
    std::vector<float> text_h;    // score(): the text rows' h

    std::filesystem::path weights_path;   // model.safetensors
    int vision_layers = 0;                 // 0: no vision tower in the package
    std::mutex vision_mu;
    std::unique_ptr<d1o_vision> vision;    // loaded on the first image
    std::vector<float> encode_crops(const std::vector<d1o_crop>& crops);
    int audio_layers = 0;                  // 0: no audio encoder in the package
    std::mutex audio_mu;
    std::unique_ptr<d1o_audio> audio;      // loaded on the first clip
    std::vector<float> encode_audio(const float* pcm, size_t n);

    Impl(const std::string& model_dir, const std::string& xclbin_dir, npu_xclbin_manager* mgr);
    void load(st_file& st, const nlohmann::json& tc);
    std::vector<std::vector<float>> score(const float* prefix, int P, const std::vector<d1o_question>& qs);

    void trunk_media(const float* prefix, int P, media_t& m);
    void trunk_text(float* h, const std::vector<int>& t0, const media_t& m);
    bool trunk_lanes(int T) const {   // trunk_text runs as lanes
        return lane_min && T >= lane_min && dump_dir.empty() && fuse_ffn &&
               std::none_of(layers.begin(), layers.end(), [](const layer_t& L) { return L.w2_exact; });
    }
    /// after(li, sync): lane li's next work after its trunk rows (the head), once every lane is past the trunk's last
    /// attention
    using lane_tail = std::function<void(int, lane_sync&)>;
    /// ids: the rows' token ids when h is not embedded yet (each lane's first pack embeds its rows), or null
    void trunk_text_lanes(float* h, const std::vector<int>& t0, const media_t& m, const lane_tail& after = nullptr,
                          const int* ids = nullptr);
    /// each lane's OpenMP team: the threads shared out (D1O_LANE_THREADS overrides); full teams spin against each other
    int lane_threads() const {
        const char* e = std::getenv("D1O_LANE_THREADS");
        return e && std::atoi(e) > 0 ? std::atoi(e) : std::max(1, d1o_simd::threads() / lanes_n);
    }
    /// the lanes' rows of T: lane i has [b[i], b[i + 1]), whole 256-row rounds but the last, at most lanes_n lanes
    std::vector<int> lane_bounds(int T) const {
        const int n = std::max(1, std::min(lanes_n, T / 256));
        std::vector<int> b(n + 1, T);
        b[0] = 0;
        for (int i = 1; i < n; ++i) b[i] = std::max(b[i - 1] + 256, ((int)((long)T * i / n) + 128) / 256 * 256);
        return b;
    }
    /// lane(0) on this thread and lane(i) on worker i - 1, each on its own gemm lane with lane_threads(); a lane that throws
    /// fails sync, so the others do not wait for it forever
    void run_lanes(lane_sync& sync, int n, const std::function<void(int)>& lane);
    /// h: T x D, the text rows (embedded here; as fused lanes, by each lane's first pack): trunk_text, then the head on
    /// them in place. As lanes, each lane goes on to the head as its trunk rows are done (D1O_HEAD_JOIN=1: once every
    /// lane's are). trunk_end: when the last trunk row was
    std::vector<std::vector<float>> run_head(float* h, const std::vector<int>& t0, const std::vector<d1o_question>& qs,
                                             const media_t& m, clk::time_point& trunk_end);

    /// pend (lanes): the lane's pending add into h, made first; later: w2's add left pending in turn
    void ffn(const layer_t& L, float* h, int r0, int r1, const d1o_gemm::pending_t* pend = nullptr, bool later = false);
    void head_ffn(const head_layer_t& L, float* h, int rows);
    /// odd: also write K / V heads 2g + 1 (copies of 2g; only the host attention reads them)
    /// q: nullptr skips the Q heads, k: the K / V heads
    void qkv_row(const layer_t& L, const float* src, int pos, uint16_t* q, uint16_t* k, uint16_t* v, bool odd = true) const;
    void zero_pads(const attn_layout& lay) { d1o::zero_pads(*attn, lay); }
    /// the trunk's K / V rows hold each of its KV_HEADS heads twice (qkv_row): its calls pack and send them once
    /// kv: as run_host's (the host attention only)
    void run_attn(const attn_layout& lay, const char* site, const uint16_t* const* kv = nullptr) {
        host_attn.count(site) ? attn->run_host(lay.seqs, HEADS, kv) : attn->run(lay.seqs, HEADS, std::strcmp(site, "trunk") == 0);
    }
    /// out_proj of attention output rows (O rows orow[r]) added into h rows [0, rows)
    void attn_out(int weight, const std::vector<int>& orow, float* h);
    template <class T>
    T* grow(std::vector<T>& v, size_t n) {
        if (v.size() < n) v.resize(n);
        return v.data();
    }
    /// cos then sin of RoPE angle i at position pos: rope[pos * HD + i], rope[pos * HD + HD / 2 + i]; grown to `positions`
    const float* rope_table(int positions);
    std::vector<float> rope;
    std::vector<float> bx2[2];   // trunk_text_lanes: bx by conv layer parity
    lane_worker worker[d1o_gemm::LANES - 1];   // last: their threads stop first
};

d1o_npu::Impl::Impl(const std::string& model_dir, const std::string& xclbin_dir, npu_xclbin_manager* mgr) {
    namespace fs = std::filesystem;
    const fs::path dir(model_dir);
    std::ifstream cf(dir / "config.json");
    if (!cf) throw std::runtime_error("d1o: no config.json in " + model_dir);
    const nlohmann::json cfg = nlohmann::json::parse(cf);
    const auto& tc = cfg.at("text_config");
    if (tc.at("hidden_size") != D || tc.at("num_attention_heads") != HEADS || tc.at("num_key_value_heads") != KV_HEADS ||
        tc.at("conv_L_cache") != 3)
        throw std::runtime_error("d1o: config.json is not d1-omni-600M");
    if (cfg.value("head_layers", 2) < 1) throw std::runtime_error("d1o: no head layers");
    eps = tc.at("norm_eps").get<float>();
    // HF's LFM2 RoPE: inv_freq = 1 / theta^(2i / HD) in float32
    const float theta = tc.at("rope_theta").get<float>();
    for (int i = 0; i < HD / 2; ++i) inv_freq.push_back(1.0f / std::pow(theta, (float)(2 * i) / HD));
    if (const char* e = std::getenv("D1O_PROF")) prof = std::atoi(e) != 0;
    if (const char* e = std::getenv("D1O_NO_FUSE")) fuse_ffn = std::atoi(e) == 0;
    if (const char* e = std::getenv("D1O_ADD_LATER")) add_later = std::atoi(e) != 0;
    if (const char* e = std::getenv("D1O_SHARE")) share_tail = std::atoi(e) != 0;
    if (const char* e = std::getenv("D1O_HOST_MARK")) host_mark = std::atoi(e) == 0 ? 0 : std::max(std::atoi(e), 1);
    if (const char* e = std::getenv("D1O_NLANES")) lanes_n = std::max(2, std::min(std::atoi(e), d1o_gemm::LANES));
    if (const char* e = std::getenv("D1O_LANES")) lane_min = std::atoi(e) == 0 ? 0 : std::atoi(e) == 1 ? LANE_MIN : std::max(std::atoi(e), 272);
    if (const char* e = std::getenv("D1O_DUMP")) dump_dir = e;
    if (const char* e = std::getenv("D1O_HOST_ATTN")) {
        host_attn.clear();
        std::stringstream ss(e);
        for (std::string t; std::getline(ss, t, ',');) host_attn.insert(t);
    }

    npu_app_manager* gemm_mgr = mgr->register_xclbin((fs::path(xclbin_dir) / "gemm.xclbin").string());
    gemm = std::make_unique<d1o_gemm>(gemm_mgr, &npu_lock);
    // d1o.switches (FLM_Xclbin/LiquidAI/d1o_switches, built with this gemm.xclbin and attn.xclbin): the attention runs
    // in the GEMM's context; runlists need preemption off
    if (!mgr->is_preemption_enabled() && ll.ensure(gemm_mgr, (fs::path(xclbin_dir) / "d1o.switches").string())) {
        header_print("d1o", "attention shares the GEMM hardware context (control-packet switches)");
        attn = std::make_unique<d1o_attn>(gemm_mgr, &npu_lock, &ll);
    } else {
        attn = std::make_unique<d1o_attn>(mgr->register_xclbin((fs::path(xclbin_dir) / "attn.xclbin").string()), &npu_lock);
    }
    head.resize(cfg.value("head_layers", 2));
    weights_path = dir / "model.safetensors";
    st_file st(weights_path);
    load(st, tc);
    if (cfg.contains("vision_config") && st.has("vision.projector.linear_2.bias")) {   // the bias: a --bfp16 package renames the weight
        const auto& vc = cfg["vision_config"];
        if (vc.at("hidden_size") != 768 || vc.at("num_attention_heads") != 12 || vc.at("intermediate_size") != 3072 ||
            vc.at("patch_size") != 16 || vc.at("num_patches") != 256 || vc.at("hidden_act") != "gelu_pytorch_tanh")
            throw std::runtime_error("d1o: vision_config is not d1-omni-600M's");
        vision_layers = vc.at("num_hidden_layers").get<int>();
    }
    if (cfg.contains("audio_config") && st.has("audio.residual.up.bias")) {   // (same)
        const auto& ac = cfg["audio_config"];
        if (ac.at("feat_in") != 128 || ac.at("d_model") != 512 || ac.at("subsampling_conv_channels") != 256 ||
            ac.at("ff_expansion_factor") != 4 || ac.at("n_heads") != 8 || ac.at("conv_kernel_size") != 9 || ac.at("residual_width") != 512)
            throw std::runtime_error("d1o: audio_config is not d1-omni-600M's");
        audio_layers = ac.at("n_layers").get<int>();
    }
}

void d1o_npu::Impl::load(st_file& st, const nlohmann::json& tc) {
    vocab = tc.at("vocab_size").get<int>();
    embed = st.read<uint16_t>("encoder.embed_tokens.weight", "BF16", {vocab, D});
    emb_norm = st.read<float>("encoder.embedding_norm.weight", "F32", {D});

    // Which products keep A in bf16 (exact_a, twice the rows): none by default. The precision study picked every
    // out_proj, then the conv layers' only; with the attention's softmax shift fixed per q block, none gates as well
    // (KL vs fp32 at or below the conv_out build's in all three gates) and saves ~3 ms per 2K pass.
    // D1O_EXACT=op,out,conv_out,attn_out,ffn,w2 (or none) for A/B runs; out = both out_proj.
    std::string exact = "none";
    if (const char* e = std::getenv("D1O_EXACT")) exact = e;
    auto is_exact = [&](const char* what) {
        const std::string w(what);
        auto has = [&](const std::string& k) { return ("," + exact + ",").find("," + k + ",") != std::string::npos; };
        return has(w) || ((w == "conv_out" || w == "attn_out") && has("out"));
    };

    const auto types = tc.at("layer_types").get<std::vector<std::string>>();
    layers.resize(types.size());
    for (size_t i = 0; i < types.size(); ++i) {
        layer_t& L = layers[i];
        const std::string p = "encoder.layers." + std::to_string(i) + ".";
        L.attn = types[i] == "full_attention";
        L.op_norm = st.read<float>(p + "operator_norm.weight", "F32", {D});
        L.ffn_norm = st.read<float>(p + "ffn_norm.weight", "F32", {D});
        // channel orders the converter calibrated (absent: in order); q, k, v share theirs, as do w1 and w3
        std::vector<int32_t> perm[4];
        const char* perm_names[4] = {"op", "out", "ffn", "w2"};
        for (int k = 0; k < 4; ++k) {
            const std::string n = "npu_perm." + p + perm_names[k];
            if (st.has(n)) perm[k] = st.read<int32_t>(n, "I32", {k == 3 ? HIDDEN : D});
        }
        auto pp = [&](int k) { return perm[k].empty() ? nullptr : perm[k].data(); };
        // conv layers: in_proj's b, c and u rows (and the taps) go in out_proj's channel order, so the conv makes out_proj's
        // A in the order it reads it (no gather in its pack); the same products, each channel's in the same order
        const std::vector<int32_t> conv_perm = L.attn ? std::vector<int32_t>{} : perm[1];
        if (!conv_perm.empty()) perm[1].clear();
        auto conv_rows = [&](auto w, size_t pitch) {   // w: in_proj [3][D] rows of pitch elements
            if (conv_perm.empty()) return w;
            const auto r = w;
            for (int s = 0; s < 3; ++s)
                for (int j = 0; j < D; ++j)
                    std::copy_n(r.begin() + ((size_t)s * D + conv_perm[j]) * pitch, pitch, w.begin() + ((size_t)s * D + j) * pitch);
            return w;
        };
        // package_d1_omni.py --bfp16 stores these weights encoded (<name>.bfp16), their rows already in the orders below
        const bool enc = st.has(p + "feed_forward.w1.weight.bfp16");
        // a conv's b x on the cores, in bfp16, beside its c (one run; not with op's exact_a)
        const bool pair = !L.attn && gemm->conv_pair() && !is_exact("op");
        auto bfp = [&](const std::string& name, int N, int K) { return st.read<uint8_t>(name + ".bfp16", "U8", {N, K / 8 * 9}); };
        if (enc) {
            if (L.attn) {
                auto q = bfp(p + "self_attn.q_proj.weight", D, D);
                const auto k = bfp(p + "self_attn.k_proj.weight", KV_HEADS * HD, D);
                const auto v = bfp(p + "self_attn.v_proj.weight", KV_HEADS * HD, D);
                q.insert(q.end(), k.begin(), k.end());
                q.insert(q.end(), v.begin(), v.end());
                L.op = gemm->add_weight_bfp16(q.data(), 2 * D, D, nullptr, pp(0), is_exact("op"));
                L.out = gemm->add_weight_bfp16(bfp(p + "self_attn.out_proj.weight", D, D).data(), D, D, nullptr, pp(1), is_exact("attn_out"));
            } else {
                const auto w = conv_rows(bfp(p + "conv.in_proj.weight", QKV, D), D / 8 * 9);
                if (pair) {
                    const size_t s = (size_t)D * (D / 8 * 9);
                    L.op = gemm->add_swiglu_bfp16(w.data(), w.data() + 2 * s, 0, D, D, pp(0));
                    L.op_c = gemm->add_weight_bfp16(w.data() + s, D, D, nullptr, pp(0));
                } else
                    L.op = gemm->add_weight_bfp16(w.data(), QKV, D, nullptr, pp(0), is_exact("op"));
                L.out = gemm->add_weight_bfp16(bfp(p + "conv.out_proj.weight", D, D).data(), D, D, nullptr, pp(1), is_exact("conv_out"));
            }
        } else if (L.attn) {
            auto q = st.read<uint16_t>(p + "self_attn.q_proj.weight", "BF16", {D, D});
            auto k = st.read<uint16_t>(p + "self_attn.k_proj.weight", "BF16", {KV_HEADS * HD, D});
            auto v = st.read<uint16_t>(p + "self_attn.v_proj.weight", "BF16", {KV_HEADS * HD, D});
            q.insert(q.end(), k.begin(), k.end());
            q.insert(q.end(), v.begin(), v.end());
            L.op = gemm->add_weight(q.data(), 2 * D, D, nullptr, pp(0), is_exact("op"));
            L.out = gemm->add_weight(st.read<uint16_t>(p + "self_attn.out_proj.weight", "BF16", {D, D}).data(), D, D, nullptr, pp(1),
                                     is_exact("attn_out"));
        } else {
            const auto ip = conv_rows(st.read<uint16_t>(p + "conv.in_proj.weight", "BF16", {QKV, D}), D);
            if (pair) {
                const size_t s = (size_t)D * D;
                L.op = gemm->add_swiglu(ip.data(), ip.data() + 2 * s, 0, D, D, pp(0));
                L.op_c = gemm->add_weight(ip.data() + s, D, D, nullptr, pp(0));
            } else
                L.op = gemm->add_weight(ip.data(), QKV, D, nullptr, pp(0), is_exact("op"));
            auto w = st.read<uint16_t>(p + "conv.out_proj.weight", "BF16", {D, D});
            if (!conv_perm.empty()) {   // its columns in that order too (what pack_w would gather)
                const auto r = w;
                for (int n = 0; n < D; ++n)
                    for (int k = 0; k < D; ++k) w[(size_t)n * D + k] = r[(size_t)n * D + conv_perm[k]];
            }
            L.out = gemm->add_weight(w.data(), D, D, nullptr, nullptr, is_exact("conv_out"));
        }
        if (L.attn) {
            L.q_norm = st.read<float>(p + "self_attn.q_layernorm.weight", "F32", {HD});
            L.k_norm = st.read<float>(p + "self_attn.k_layernorm.weight", "F32", {HD});
        } else {
            const auto w = st.read<float>(p + "conv.conv.weight", "F32", {D, 1, 3});
            L.taps.resize(3 * D);
            for (int c = 0; c < D; ++c)
                for (int t = 0; t < 3; ++t) L.taps[t * D + c] = w[(conv_perm.empty() ? c : conv_perm[c]) * 3 + t];
        }
        L.w2_exact = is_exact("w2");
        L.op_exact = is_exact("op");
        // gate+up as one weight (one call per lane) when run_ffn's cores apply SwiGLU
        const int split = fuse_ffn && gemm->npu_glu() && !L.w2_exact && !is_exact("ffn") ? HIDDEN : FFN_SPLIT;
        if (enc) {   // w1 / w3 rows and w2 columns already in the hidden order below
            const auto w1 = bfp(p + "feed_forward.w1.weight", HIDDEN, D), w3 = bfp(p + "feed_forward.w3.weight", HIDDEN, D);
            L.ffn[0] = gemm->add_swiglu_bfp16(w1.data(), w3.data(), 0, split, D, pp(2), is_exact("ffn"));
            if (split < HIDDEN) L.ffn[1] = gemm->add_swiglu_bfp16(w1.data(), w3.data(), split, HIDDEN, D, pp(2), is_exact("ffn"));
            L.w2 = gemm->add_weight_bfp16(bfp(p + "feed_forward.w2.weight", D, HIDDEN).data(), D, HIDDEN, nullptr, nullptr, L.w2_exact);
            continue;
        }
        auto w1 = st.read<uint16_t>(p + "feed_forward.w1.weight", "BF16", {HIDDEN, D});
        auto w3 = st.read<uint16_t>(p + "feed_forward.w3.weight", "BF16", {HIDDEN, D});
        auto w2 = st.read<uint16_t>(p + "feed_forward.w2.weight", "BF16", {D, HIDDEN});
        // w2's channel order becomes the hidden order itself: hidden unit k is unit perm[3][k] of the checkpoint (w1 and w3
        // rows, w2 columns). The same products in the same order, but w2 then reads its A in order (what run_ffn needs).
        if (!perm[3].empty()) {
            const std::vector<uint16_t> r1 = w1, r3 = w3, r2 = w2;
            for (int k = 0; k < HIDDEN; ++k) {
                const int u = perm[3][k];
                std::copy_n(r1.begin() + (size_t)u * D, D, w1.begin() + (size_t)k * D);
                std::copy_n(r3.begin() + (size_t)u * D, D, w3.begin() + (size_t)k * D);
                for (int n = 0; n < D; ++n) w2[(size_t)n * HIDDEN + k] = r2[(size_t)n * HIDDEN + u];
            }
        }
        L.ffn[0] = gemm->add_swiglu(w1.data(), w3.data(), 0, split, D, pp(2), is_exact("ffn"));
        if (split < HIDDEN) L.ffn[1] = gemm->add_swiglu(w1.data(), w3.data(), split, HIDDEN, D, pp(2), is_exact("ffn"));
        L.w2 = gemm->add_weight(w2.data(), D, HIDDEN, nullptr, nullptr, L.w2_exact);
    }

    type_emb = st.read<float>("head.type_emb.weight", "F32", {TYPES, D});
    for (size_t i = 0; i < head.size(); ++i) {
        head_layer_t& H = head[i];
        const std::string p = "head.head.layers." + std::to_string(i) + ".";
        H.n1w = st.read<float>(p + "norm1.weight", "F32", {D});
        H.n1b = st.read<float>(p + "norm1.bias", "F32", {D});
        H.n2w = st.read<float>(p + "norm2.weight", "F32", {D});
        H.n2b = st.read<float>(p + "norm2.bias", "F32", {D});
        // bf16, or encoded (--bfp16); encoded, the last layer's out, l1 and l2 also kept as they are for host_mark
        auto weight = [&](const std::string& name, const std::string& bias, int N, int K, host_w_t* hw) {
            const auto b = st.read<float>(p + bias, "F32", {N});
            if (st.has(p + name + ".bfp16")) {
                auto w = st.read<uint8_t>(p + name + ".bfp16", "U8", {N, K / 8 * 9});
                const int id = gemm->add_weight_bfp16(w.data(), N, K, b.data());
                if (hw && host_mark && i + 1 == head.size()) *hw = {std::move(w), b, N, K};
                return id;
            }
            return gemm->add_weight(st.read<uint16_t>(p + name, "BF16", {N, K}).data(), N, K, b.data());
        };
        H.in = weight("self_attn.in_proj_weight", "self_attn.in_proj_bias", QKV, D, &H.hq);
        if (!H.hq.w.empty()) {   // split: K|V on the NPU, Q on the host
            const size_t pitch = (size_t)D / 8 * 9;
            H.in_kv = gemm->add_weight_bfp16(H.hq.w.data() + (size_t)D * pitch, 2 * D, D, H.hq.b.data() + D);
            H.hq.w.resize((size_t)D * pitch);
            H.hq.b.resize(D);
            H.hq.N = D;
        }
        H.out = weight("self_attn.out_proj.weight", "self_attn.out_proj.bias", D, D, &H.hout);
        H.l1 = weight("linear1.weight", "linear1.bias", HEAD_FF, D, &H.hl1);
        H.l2 = weight("linear2.weight", "linear2.bias", D, HEAD_FF, &H.hl2);
    }
    sc_nw = st.read<float>("head.scorer.0.weight", "F32", {D});
    sc_nb = st.read<float>("head.scorer.0.bias", "F32", {D});
    const auto w1 = st.read<uint16_t>("head.scorer.1.weight", "BF16", {D, D});
    sc_w1.resize(w1.size());
    for (size_t i = 0; i < w1.size(); ++i) sc_w1[i] = from_bf16(w1[i]);
    sc_b1 = st.read<float>("head.scorer.1.bias", "F32", {D});
    sc_w2 = st.read<float>("head.scorer.3.weight", "F32", {1, D});
    sc_b2 = st.read<float>("head.scorer.3.bias", "F32", {1})[0];
}

/// q (16 heads), k and v (8 heads) of one row (src: the q|k|v product) at position pos, to bf16 rows of 16 heads
const float* d1o_npu::Impl::rope_table(int positions) {
    const int have = (int)(rope.size() / HD);
    if (positions > have) {
        rope.resize((size_t)positions * HD);
#pragma omp parallel for num_threads(d1o_simd::threads())
        for (int pos = have; pos < positions; ++pos)
            for (int i = 0; i < HD / 2; ++i) {
                const float f = inv_freq[i] * (float)pos;
                rope[(size_t)pos * HD + i] = std::cos(f);
                rope[(size_t)pos * HD + HD / 2 + i] = std::sin(f);
            }
    }
    return rope.data();
}

void d1o_npu::Impl::qkv_row(const layer_t& L, const float* src, int pos, uint16_t* q, uint16_t* k, uint16_t* v, bool odd) const {
    float t[HD];
    alignas(64) uint16_t o[HD];   // a head, then streamed to its rows (stream_copy: the Q / K / V buffers are the NPU's)
    const float *c = rope.data() + (size_t)pos * HD, *s = c + HD / 2;   // rope_table(pos + 1) first
    // RMSNorm over the head, then RoPE (rotate_half: the two halves of the head are the pairs)
    auto norm_rope = [&](const float* x, const std::vector<float>& w) {
        rmsnorm(x, w.data(), eps, t, HD);
        for (int i = 0; i < HD / 2; ++i) {
            const float a = t[i], b = t[i + HD / 2];
            o[i] = to_bf16(a * c[i] - b * s[i]);
            o[i + HD / 2] = to_bf16(b * c[i] + a * s[i]);
        }
    };
    auto put = [&](uint16_t* dst) { d1o_simd::stream_copy(dst, o, sizeof(o)); };
    for (int h = 0; q && h < HEADS; ++h) {
        norm_rope(src + h * HD, L.q_norm);
        put(q + h * HD);
    }
    // GQA: query heads 2g and 2g + 1 read key/value head g
    for (int g = 0; k && g < KV_HEADS; ++g) {
        norm_rope(src + D + g * HD, L.k_norm);
        put(k + 2 * g * HD);
        if (odd) put(k + (2 * g + 1) * HD);
        const float* vs = src + D + KV_HEADS * HD + g * HD;
        for (int i = 0; i < HD; ++i) o[i] = to_bf16(vs[i]);
        put(v + 2 * g * HD);
        if (odd) put(v + (2 * g + 1) * HD);
    }
    _mm_sfence();
}

void d1o_npu::Impl::attn_out(int weight, const std::vector<int>& orow, float* h) {
    const uint16_t* o = attn->o();
    gemm->run(
        [&](int r, float* tmp) {
            const uint16_t* src = o + (size_t)orow[r] * D;
            for (int i = 0; i < D; ++i) tmp[i] = from_bf16(src[i]);
            return (const float*)tmp;
        },
        (int)orow.size(), {{weight, h, D, d1o_gemm::epi::add}});
}

/// h rows [r0, r1) += w2(silu(w1 x) * w3 x), x = rmsnorm(h), in chunks of CHUNK rows
void d1o_npu::Impl::ffn(const layer_t& L, float* h, int r0, int r1, const d1o_gemm::pending_t* pend, bool later) {
    auto norm = [&](int r, float* out) {   // row r0 + r: the pending add, then the norm
        float* row = h + (size_t)(r0 + r) * D;
        if (pend && pend->y) gemm->add_pending(pend, r, row);
        rmsnorm(row, L.ffn_norm.data(), eps, out, D);
    };
    if (fuse_ffn && !L.w2_exact) {   // the norm runs inside the pack of x, the hidden rows stay packed
        stage_t st{this, "gemm ffn"};
        gemm->run_ffn(
            [&](int r, float* tmp) {
                norm(r, tmp);
                return (const float*)tmp;
            },
            r1 - r0, L.ffn[0], L.ffn[1], L.w2, h + (size_t)r0 * D, D, later);
        return;
    }
    if (pend && pend->y) {   // (the first chunk's product would clear it: all of it first; w2 adds by itself here)
#pragma omp parallel for num_threads(d1o_simd::threads())
        for (int r = 0; r < r1 - r0; ++r) gemm->add_pending(pend, r, h + (size_t)(r0 + r) * D);
    }
    for (int c0 = r0; c0 < r1; c0 += CHUNK) {
        const int n = std::min(CHUNK, r1 - c0);
        float* xs = grow(x, (size_t)n * D);
        float* hs = grow(hid, (size_t)n * HIDDEN);
        {
            stage_t st{this, "ffn norm"};
#pragma omp parallel for num_threads(d1o_simd::threads())
            for (int r = 0; r < n; ++r) rmsnorm(h + (size_t)(c0 + r) * D, L.ffn_norm.data(), eps, xs + (size_t)r * D, D);
        }
        {
            stage_t st{this, "gemm w1w3"};
            gemm->run(xs, D, n, {{L.ffn[0], hs, HIDDEN, d1o_gemm::epi::swiglu}, {L.ffn[1], hs + FFN_SPLIT, HIDDEN, d1o_gemm::epi::swiglu}});
        }
        stage_t st{this, "gemm w2"};
        gemm->run(hs, HIDDEN, n, {{L.w2, h + (size_t)c0 * D, D, d1o_gemm::epi::add}});
    }
}

/// h rows [0, rows) += linear2(relu(linear1(layernorm(h))))
void d1o_npu::Impl::head_ffn(const head_layer_t& L, float* h, int rows) {
    // the norm inside the pack of x, the hidden rows stay packed
    gemm->run_mlp(
        [&](int r, float* tmp) {
            layernorm(h + (size_t)r * D, L.n2w.data(), L.n2b.data(), eps, tmp, D);
            return (const float*)tmp;
        },
        rows, L.l1, d1o_gemm::epi::relu, L.l2, h, D);
}

void d1o_npu::Impl::trunk_media(const float* prefix, int P, media_t& m) {
    const int NL = (int)layers.size();
    m.P = P;
    m.k.assign(NL, {});
    m.v.assign(NL, {});
    m.bx_last.assign(NL, {});
    std::vector<float> h(prefix, prefix + (size_t)P * D);
    rope_table(P);

    // keep[l]: the first media row whose layer-l output is still read. Up to the last attention layer every row is
    // (its keys); after it the text reads only bx of row P - 1 at each later conv layer, which needs one more row to
    // the left per conv layer before it. The last layer's output is never read.
    int last_attn = -1;
    for (int l = 0; l < NL; ++l)
        if (layers[l].attn) last_attn = l;
    std::vector<int> keep(NL, 0);
    keep[NL - 1] = P;
    for (int l = NL - 2; l >= std::max(last_attn, 0); --l) keep[l] = std::max(0, keep[l + 1] - 1);

    int r0 = 0;   // rows [r0, P) of h are this layer's input
    for (int l = 0; l < NL; ++l) {
        const layer_t& L = layers[l];
        const int n = P - r0;
        float* xs = grow(x, (size_t)P * D);
        float* bs = grow(buf, (size_t)P * QKV);
#pragma omp parallel for num_threads(d1o_simd::threads())
        for (int r = r0; r < P; ++r) rmsnorm(&h[(size_t)r * D], L.op_norm.data(), eps, xs + (size_t)r * D, D);
        if (L.op_c >= 0)
            gemm->run_conv([xs, r0](int r, float*) { return (const float*)xs + (size_t)(r0 + r) * D; }, n, L.op, L.op_c);
        else
            gemm->run(xs + (size_t)r0 * D, D, n, {{L.op, bs + (size_t)r0 * QKV, QKV}});
        if (L.attn) {
            // every media row is this layer's input (r0 is 0 up to the last attention layer)
            m.k[l].resize((size_t)P * D);
            m.v[l].resize((size_t)P * D);
            attn_layout lay;
            const auto [q0, kv0] = lay.add(P, P);   // the first Q / O row is Q_ROW0, not 0
            attn->reserve(lay.q_rows, lay.kv_rows);
            uint16_t *q = attn->q() + (size_t)q0 * D, *k = m.k[l].data(), *v = m.v[l].data();
#pragma omp parallel for num_threads(d1o_simd::threads())
            for (int r = 0; r < P; ++r)
                qkv_row(L, bs + (size_t)r * QKV, r, q + (size_t)r * D, k + (size_t)r * D, v + (size_t)r * D);
            std::memcpy(attn->k() + (size_t)kv0 * D, k, (size_t)P * D * 2);
            std::memcpy(attn->v() + (size_t)kv0 * D, v, (size_t)P * D * 2);
            zero_pads(lay);
            run_attn(lay, "trunk");
            std::vector<int> orow;
            for (int r = keep[l]; r < P; ++r) orow.push_back(q0 + r);
            attn_out(L.out, orow, &h[(size_t)keep[l] * D]);
        } else {
            float* bxs = grow(bx, (size_t)P * D);
            const d1o_gemm::conv_t cv = L.op_c >= 0 ? gemm->conv() : d1o_gemm::conv_t{};
#pragma omp parallel for num_threads(d1o_simd::threads())
            for (int r = r0; r < P; ++r) {
                if (cv.bx) {
                    d1o_gemm::bx_row(cv, r - r0, bxs + (size_t)r * D);
                    continue;
                }
                const float *b = bs + (size_t)r * QKV, *u = b + 2 * D;
                for (int i = 0; i < D; ++i) bxs[(size_t)r * D + i] = b[i] * u[i];
            }
            m.bx_last[l].assign(bxs + (size_t)(P - 1) * D, bxs + (size_t)P * D);
            if (keep[l] >= P) break;   // the last layer: only its bx is read
            // y[t] = w0 bx[t-1] + w1 bx[t] + w2 bx[t+1]; the last media row drops its right neighbour (the text)
#pragma omp parallel for num_threads(d1o_simd::threads())
            for (int r = keep[l]; r < P; ++r) {
                const float* c = bs + (size_t)r * QKV + D;
                alignas(64) float cf[D];
                if (cv.c) {   // (bf16 rows of run_conv)
                    const uint16_t* cr = cv.c + (size_t)(r - r0) * cv.ldc;
                    for (int i = 0; i < D; ++i) cf[i] = from_bf16(cr[i]);
                    c = cf;
                }
                const float* mid = bxs + (size_t)r * D;
                const float* left = r > 0 ? mid - D : nullptr;
                const float* right = r < P - 1 ? mid + D : nullptr;
                float* out = xs + (size_t)r * D;
                for (int i = 0; i < D; ++i) {
                    float y = L.taps[D + i] * mid[i];
                    if (left) y += L.taps[i] * left[i];
                    if (right) y += L.taps[2 * D + i] * right[i];
                    out[i] = c[i] * y;
                }
            }
            gemm->run(xs + (size_t)keep[l] * D, D, P - keep[l], {{L.out, &h[(size_t)keep[l] * D], D, d1o_gemm::epi::add}});
        }
        ffn(L, h.data(), keep[l], P);
        r0 = keep[l];
    }
}

void d1o_npu::Impl::trunk_text(float* h, const std::vector<int>& t0, const media_t& m) {
    const int nq = (int)t0.size() - 1, T = t0[nq], P = m.P;
    if (trunk_lanes(T)) {
        trunk_text_lanes(h, t0, m);
        return;
    }
    std::vector<int> qid(T);   // row -> question
    for (int j = 0; j < nq; ++j)
        for (int r = t0[j]; r < t0[j + 1]; ++r) qid[r] = j;
    const std::vector<float> zeros(D, 0.0f);
    int longest = 0;
    for (int j = 0; j < nq; ++j) longest = std::max(longest, t0[j + 1] - t0[j]);
    rope_table(P + longest);
    // op's A: rmsnorm(h) row by row, inside the pack
    auto op_norm = [&](const layer_t& L) {
        return [this, h, &L](int r, float* tmp) {
            rmsnorm(h + (size_t)r * D, L.op_norm.data(), eps, tmp, D);
            return (const float*)tmp;
        };
    };
    const int threads = d1o_simd::threads();

    for (size_t l = 0; l < layers.size(); ++l) {
        const layer_t& L = layers[l];
        float* bs = grow(buf, (size_t)std::max(T, threads) * QKV);   // (epi::raw: a row per thread)
        if (L.op_exact) {   // op's y through fp32 rows (epi::raw takes no exact_a weight)
            stage_t st{this, L.attn ? "gemm qkv" : "gemm in_proj"};
            gemm->run(op_norm(L), T, {{L.op, bs, QKV}});
        }
        if (L.attn) {
            stage_t st_prep{this, "attn prep"};
            // question j: its text rows against the media keys (rows 0..P-1 of its K/V) and its own text
            attn_layout lay;
            std::vector<std::pair<int, int>> at(nq);
            for (int j = 0; j < nq; ++j) at[j] = lay.add(t0[j + 1] - t0[j], P + t0[j + 1] - t0[j]);
            attn->reserve(lay.q_rows, lay.kv_rows);
            uint16_t *q = attn->q(), *k = attn->k(), *v = attn->v();
            if (P > 0)
                for (int j = 0; j < nq; ++j) {
                    std::memcpy(k + (size_t)at[j].second * D, m.k[l].data(), (size_t)P * D * 2);
                    std::memcpy(v + (size_t)at[j].second * D, m.v[l].data(), (size_t)P * D * 2);
                }
            std::vector<int> orow(T);
            for (int r = 0; r < T; ++r) orow[r] = at[qid[r]].first + r - t0[qid[r]];
            // row r of q|k|v (fp32) -> its Q, K, V rows
            const bool odd = host_attn.count("trunk") > 0;   // the NPU reads only K / V heads 2g
            auto to_attn = [&](int r, const float* src) {
                const int j = qid[r], t = r - t0[j];
                const size_t kr = (size_t)at[j].second + P + t;
                qkv_row(L, src, P + t, q + (size_t)orow[r] * D, k + kr * D, v + kr * D, odd);
            };
            if (L.op_exact) {
#pragma omp parallel for num_threads(threads)
                for (int r = 0; r < T; ++r) to_attn(r, bs + (size_t)r * QKV);
            } else {   // straight from the product's bf16 rows, as it unpacks
                st_prep.stop();
                stage_t st{this, "gemm qkv"};
                gemm->run(op_norm(L), T, {{L.op, nullptr, 0, d1o_gemm::epi::raw, [&](int r, const uint16_t* y) {
                                               float* src = bs + (size_t)omp_get_thread_num() * QKV;
                                               for (int i = 0; i < QKV_ATTN; ++i) src[i] = from_bf16(y[i]);
                                               to_attn(r, src);
                                           }}});
            }
            stage_t st_pads{this, "attn prep"};
            zero_pads(lay);
            st_pads.stop();
            {
                stage_t st{this, "attn npu"};
                run_attn(lay, "trunk");
            }
            if (!dump_dir.empty()) {
                const std::string n = "attn" + std::to_string(l) + "_";
                dump16(n + "q", attn->q(), (size_t)lay.q_rows * D);
                dump16(n + "k", attn->k(), (size_t)lay.kv_rows * D);
                dump16(n + "v", attn->v(), (size_t)lay.kv_rows * D);
                dump16(n + "o", attn->o(), (size_t)lay.q_rows * D);
            }
            stage_t st{this, "gemm out_proj (attn)"};
            attn_out(L.out, orow, h);
        } else {
            float* bxs = grow(bx, (size_t)T * D);
            uint16_t* cs = grow(cbuf, (size_t)T * D);
            if (L.op_exact) {
                stage_t st_conv{this, "conv"};
#pragma omp parallel for num_threads(threads)
                for (int r = 0; r < T; ++r) {
                    const float *b = bs + (size_t)r * QKV, *u = b + 2 * D;
                    for (int i = 0; i < D; ++i) {
                        bxs[(size_t)r * D + i] = b[i] * u[i];
                        cs[(size_t)r * D + i] = to_bf16(b[D + i]);   // (y is bf16: exact)
                    }
                }
            } else if (L.op_c >= 0) {
                stage_t st{this, "gemm in_proj"};
                gemm->run_conv(op_norm(L), T, L.op, L.op_c);
                const d1o_gemm::conv_t cv = gemm->conv();
#pragma omp parallel for num_threads(threads)
                for (int r = 0; r < T; ++r) {
                    d1o_gemm::bx_row(cv, r, bxs + (size_t)r * D);
                    std::memcpy(cs + (size_t)r * D, cv.c + (size_t)r * cv.ldc, D * sizeof(uint16_t));
                }
            } else {   // b * u and c straight from the product's bf16 rows, as it unpacks
                stage_t st{this, "gemm in_proj"};
                gemm->run(op_norm(L), T, {{L.op, nullptr, 0, d1o_gemm::epi::raw, [&](int r, const uint16_t* y) {
                                               const uint16_t *b = y, *u = y + 2 * D;
                                               for (int i = 0; i < D; ++i) bxs[(size_t)r * D + i] = from_bf16(b[i]) * from_bf16(u[i]);
                                               std::memcpy(cs + (size_t)r * D, y + D, D * sizeof(uint16_t));
                                           }}});
            }
            // out_proj's A, row by row inside its pack: c * (w0 bx[t-1] + w1 bx[t] + w2 bx[t+1]); a question's first text
            // row reads the last media row's bx (zeros without media), its last reads nothing
            stage_t st{this, "gemm out_proj (conv)"};
            gemm->run(
                [&](int r, float* out) {
                    const int j = qid[r];
                    const uint16_t* c = cs + (size_t)r * D;
                    const float* mid = bxs + (size_t)r * D;
                    const float* left = r > t0[j] ? mid - D : P > 0 ? m.bx_last[l].data() : zeros.data();
                    const float* right = r < t0[j + 1] - 1 ? mid + D : zeros.data();
                    for (int i = 0; i < D; ++i)
                        out[i] = from_bf16(c[i]) * (L.taps[i] * left[i] + L.taps[D + i] * mid[i] + L.taps[2 * D + i] * right[i]);
                    return (const float*)out;
                },
                T, {{L.out, h, D, d1o_gemm::epi::add}});
        }
        ffn(L, h, 0, T);
        dump("trunk" + std::to_string(l), h, (size_t)T * D);
    }
#pragma omp parallel for num_threads(d1o_simd::threads())
    for (int r = 0; r < T; ++r) {
        float* row = h + (size_t)r * D;
        rmsnorm(row, emb_norm.data(), eps, row, D);   // in place: rmsnorm reads all of x before writing
    }
    dump("trunk_out", h, (size_t)T * D);
}

/// trunk_text with the rows in two halves, each on its own thread and d1o_gemm lane: while the NPU runs one half's
/// product, the host packs or unpacks the other's. The rows meet at two places. The convolution reads bx of the rows
/// before and after: a half waits for the other's in_proj before its out_proj, and bx is kept per conv layer parity (a
/// half gets at most one conv layer ahead: the next one waits for the other half again). Attention reads every row's K
/// and V: both halves meet before and after it, and lane 0 runs it. Each row's products are the same as trunk_text's,
/// so is the output.
void d1o_npu::Impl::trunk_text_lanes(float* h, const std::vector<int>& t0, const media_t& m, const lane_tail& after,
                                     const int* ids) {
    const int nq = (int)t0.size() - 1, T = t0[nq], P = m.P;
    std::vector<int> qid(T);   // row -> question
    for (int j = 0; j < nq; ++j)
        for (int r = t0[j]; r < t0[j + 1]; ++r) qid[r] = j;
    const std::vector<float> zeros(D, 0.0f);
    int longest = 0;
    for (int j = 0; j < nq; ++j) longest = std::max(longest, t0[j + 1] - t0[j]);
    rope_table(P + longest);
    const std::vector<int> b = lane_bounds(T);
    const int threads = lane_threads(), nl = (int)b.size() - 1;
    static std::atomic<unsigned> bx_gen{0};   // conv out_proj calls, any engine

    // attention: one layout for every layer (question j: its text rows against the media keys and its own text)
    attn_layout lay;
    std::vector<std::pair<int, int>> at(nq);
    for (int j = 0; j < nq; ++j) at[j] = lay.add(t0[j + 1] - t0[j], P + t0[j + 1] - t0[j]);
    std::vector<int> orow(T);
    for (int r = 0; r < T; ++r) orow[r] = at[qid[r]].first + r - t0[qid[r]];
    if (std::any_of(layers.begin(), layers.end(), [](const layer_t& L) { return L.attn; })) attn->reserve(lay.q_rows, lay.kv_rows);
    // lane_q[i]: lane i's part of the attention, the 512-row query blocks of its rows; empty (one call on lane 0) when the
    // lanes do not split every question on a block boundary, or the trunk's attention runs on the host
    std::vector<std::vector<d1o_attn::seq_t>> lane_q;
    if (!host_attn.count("trunk") && !std::getenv("D1O_ATTN_ONE")) lane_q = lane_parts(lay, t0, b);
    // the last lane's query rows in two parts (one question, over one 512-row block): its out_proj packs the first part's
    // rows while the NPU runs the second (D1O_ATTN_SPLIT=1)
    int last_late = -1;   // the last lane's rows from which its out_proj waits for part nl
    static const bool split_last = [] {
        const char* e = std::getenv("D1O_ATTN_SPLIT");
        return e && e[0] == '1';
    }();
    if (split_last && !lane_q.empty() && lane_q[nl - 1].size() == 1 && lane_q[nl - 1][0].L > d1o_attn::PAD) {
        d1o_attn::seq_t s = lane_q[nl - 1][0];
        const int L1 = (s.L / 2 + d1o_attn::PAD - 1) / d1o_attn::PAD * d1o_attn::PAD;
        if (L1 < s.L && s.L == b[nl] - b[nl - 1]) {
            lane_q[nl - 1][0].L = L1;
            lane_q.push_back({{s.L - L1, s.S, s.q_row + L1, s.kv_row}});
            last_late = L1;
        }
    }
    std::atomic<int> qkv_ran{0};   // lanes past their qkv GEMM, over the attention layers (early_switch)
    std::atomic<int> late_lane{-1};   // the layer's lane whose Q rows come after the submit (late_q), or -1

    float* bs = grow(buf, (size_t)(T + nl * threads) * QKV);   // op's fp32 rows (op_exact), then a row per thread per lane
    uint16_t* cs = grow(cbuf, (size_t)T * D);
    float* bxp[2] = {grow(bx2[0], (size_t)T * D), grow(bx2[1], (size_t)T * D)};
    lane_sync sync(nl);

    auto lane = [&](int li) {
        const int r0 = b[li], r1 = b[li + 1], n = r1 - r0;
        float* raw_rows = bs + (size_t)(T + li * threads) * QKV;   // epi::raw: a row per thread of this lane's team
        // the residual adds of out_proj and w2 wait in the lane's Y for the next pack, which reads those rows of h anyway
        gemm->drop_pending();   // (a run that threw may have left some)
        const d1o_gemm::pending_t* pend = add_later ? gemm->pending() : nullptr;
        const auto res_add = add_later ? d1o_gemm::epi::add_later : d1o_gemm::epi::add;
        auto op_norm = [&](const layer_t& L) {
            const int* eid = ids && &L == &layers[0] ? ids + r0 : nullptr;   // the first layer's embeds the rows
            return [this, h, r0, pend, &L, eid](int r, float* tmp) {
                float* row = h + (size_t)(r0 + r) * D;
                if (eid) {
                    const uint16_t* e = &embed[(size_t)eid[r] * D];
                    for (int i = 0; i < D; ++i) row[i] = from_bf16(e[i]);
                }
                if (pend && pend->y) gemm->add_pending(pend, r, row);
                rmsnorm(row, L.op_norm.data(), eps, tmp, D);
                return (const float*)tmp;
            };
        };
        int conv = 0;   // conv layers done
        int attns = 0;  // attention layers done
        auto qkv_done = [&] {   // true on the last lane out of its qkv GEMM
            if (lane_q.empty() || qkv_ran.fetch_add(1) + 1 != nl * (attns + 1)) return false;
            if (early_switch()) attn->switch_in();
            return true;
        };
        d1o_gemm::kept_t kept{nullptr, 0};   // a conv layer's in_proj rows (b | c | u), left on the lane's Y buffer
        d1o_gemm::conv_t cv;                 // ... or its b x and c, where run_conv left them
        for (size_t l = 0; l < layers.size(); ++l) {
            const layer_t& L = layers[l];
            if (L.op_exact) {
                stage_t st{this, L.attn ? "gemm qkv" : "gemm in_proj"};
                gemm->run(op_norm(L), n, {{L.op, bs + (size_t)r0 * QKV, QKV}});
            }
            if (L.attn) {
                uint16_t *q = attn->q(), *k = attn->k(), *v = attn->v();
                if (li == 0 && P > 0)   // (the last attention's run is done: both lanes met after it)
                    for (int j = 0; j < nq; ++j) {
                        std::memcpy(k + (size_t)at[j].second * D, m.k[l].data(), (size_t)P * D * 2);
                        std::memcpy(v + (size_t)at[j].second * D, m.v[l].data(), (size_t)P * D * 2);
                    }
                const bool odd = host_attn.count("trunk") > 0;   // the NPU reads only K / V heads 2g
                auto to_attn = [&](int r, const float* src) {
                    const int j = qid[r], t = r - t0[j];
                    const size_t kr = (size_t)at[j].second + P + t;
                    qkv_row(L, src, P + t, q + (size_t)orow[r] * D, k + kr * D, v + kr * D, odd);
                };
                bool late = false;   // this lane's Q rows wait until the attention is submitted
                d1o_gemm::kept_t y{nullptr, 0};
                constexpr int ROWS = 8;
                // the rows' Q (qo) and / or K / V (kvo) from the kept Y, by this lane's team and any lane at a barrier
                auto share_rows = [&](bool qo, bool kvo) {
                    sync.share((n + ROWS - 1) / ROWS, [&, qo, kvo](int i) {
                        alignas(64) static thread_local float src[QKV_ATTN];
                        const int c0 = qo ? 0 : D, c1 = kvo ? QKV_ATTN : D;
                        for (int r = r0 + i * ROWS; r < std::min(r1, r0 + (i + 1) * ROWS); ++r) {
                            const uint16_t* yr = y.y + (size_t)(r - r0) * y.ld;
                            for (int c = c0; c < c1; ++c) src[c] = from_bf16(yr[c]);
                            const int j = qid[r], t = r - t0[j];
                            const size_t kr = (size_t)at[j].second + P + t;
                            qkv_row(L, src, P + t, qo ? q + (size_t)orow[r] * D : nullptr, kvo ? k + kr * D : nullptr,
                                    v + kr * D, odd);
                        }
                    });
                };
                if (L.op_exact) {
                    qkv_done();
#pragma omp parallel for num_threads(threads)
                    for (int r = r0; r < r1; ++r) to_attn(r, bs + (size_t)r * QKV);
                } else if (share_tail) {
                    stage_t st{this, "gemm qkv"};
                    gemm->run(op_norm(L), n, {{L.op, nullptr, 0, d1o_gemm::epi::keep}});
                    late = qkv_done() && late_q() && (int)lane_q.size() == nl;
                    y = gemm->kept();
                    share_rows(!late, true);
                } else {
                    stage_t st{this, "gemm qkv"};
                    gemm->run(op_norm(L), n, {{L.op, nullptr, 0, d1o_gemm::epi::raw, [&](int r, const uint16_t* y) {
                                                   float* src = raw_rows + (size_t)omp_get_thread_num() * QKV;
                                                   for (int i = 0; i < QKV_ATTN; ++i) src[i] = from_bf16(y[i]);
                                                   to_attn(r0 + r, src);
                                               }}});
                    qkv_done();
                }
                {
                    // pack this lane's whole K / V blocks now (lane 0 also wrote every media row)
                    stage_t st{this, "attn pack"};
                    const d1o_attn::par_fn par = share_tail ? d1o_attn::par_fn([&](int c, const std::function<void(int)>& f) { sync.share(c, f); })
                                                            : nullptr;
                    for (int j = 0; j < nq; ++j) {
                        const int a = std::max(r0, t0[j]), e = std::min(r1, t0[j + 1]);
                        const int kv = at[j].second;
                        if (a < e) {
                            attn->pack_rows(li == 0 && a == t0[j] ? kv : kv + P + a - t0[j], kv + P + e - t0[j], HEADS, true, par);
                            attn->send_q(at[j].first + a - t0[j], at[j].first + e - t0[j], late);
                        } else if (li == 0)
                            attn->pack_rows(kv, kv + P, HEADS, true);
                    }
                }
                if (late) late_lane = li;
                if (li == 0) zero_pads(lay);   // (pad rows: no lane writes them)
                sync.barrier();   // every K and V row written, and the Q rows but the late lane's
                // the late lane submits, writes its Q rows and starts its held part (the switch back to the GEMM) before
                // the barrier: no lane's out_proj GEMM can reach the device ahead of it (the array is in the attention
                // until it runs)
                const int held = late_lane.load();
                if (li == (held >= 0 ? held : 0)) {
                    stage_t st{this, "attn npu"};
                    if (lane_q.empty()) run_attn(lay, "trunk");
                    else {
                        attn->stage(lay.seqs, HEADS, true);
                        attn->submit(lane_q, HEADS, true, held);
                    }
                }
                if (late) {
                    stage_t st{this, "gemm qkv"};
                    share_rows(true, false);
                    for (int j = 0; j < nq; ++j) {
                        const int a = std::max(r0, t0[j]), e = std::min(r1, t0[j + 1]);
                        if (a < e) attn->sync_q(at[j].first + a - t0[j], at[j].first + e - t0[j]);
                    }
                    attn->go();
                }
                sync.barrier();
                if (late) late_lane = -1;
                if (!lane_q.empty()) {
                    // each lane its own query rows: a lane packs its out_proj while the NPU runs the next lane's
                    stage_t st{this, "attn npu"};
                    attn->wait(li);
                }
                stage_t st{this, "gemm out_proj (attn)"};
                const uint16_t* o = attn->o();
                const bool tail = last_late >= 0 && li == nl - 1;   // (the rows from last_late wait for part nl)
                gemm->run(
                    [&](int r, float* tmp) {
                        const uint16_t* src = o + (size_t)orow[r0 + r] * D;
                        for (int i = 0; i < D; ++i) tmp[i] = from_bf16(src[i]);
                        return (const float*)tmp;
                    },
                    n, {{L.out, h + (size_t)r0 * D, D, res_add}}, {-1, -1}, [&] { attn->wait(nl); }, tail ? last_late : -1);
                sync.attn_out();
                ++attns;
            } else {
                float* bxs = bxp[conv % 2];
                kept = {nullptr, 0};
                cv = {};
                if (L.op_c >= 0) {   // the same, b x already made by the cores
                    stage_t st{this, "gemm in_proj"};
                    // the rows next to another lane go to bxs for it, and the edge is set, as soon as the NPU is done
                    // (D1O_EARLY_EDGE=0: after the whole of b x and c are read back)
                    static const bool early_edge = [] {
                        const char* e = std::getenv("D1O_EARLY_EDGE");
                        return !(e && e[0] == '0');
                    }();
                    bool edged = false;
                    auto edges = [&](const d1o_gemm::conv_t& v) {
                        for (int r : {r0, r1 - 1})
                            if (r == r0 ? li > 0 : li < nl - 1) d1o_gemm::bx_row(v, r - r0, bxs + (size_t)r * D);
                        edged = true;
                    };
                    if (early_edge)
                        gemm->run_conv(
                            op_norm(L), n, L.op, L.op_c,
                            [&](const d1o_gemm::conv_t& v) {
                                edges(v);
                                sync.set_edge(li, conv + 1);
                            },
                            {li > 0 ? 0 : -1, li < nl - 1 ? n - 1 : -1});
                    else
                        gemm->run_conv(op_norm(L), n, L.op, L.op_c);
                    cv = gemm->conv();
                    if (!edged) edges(cv);
                } else if (L.op_exact) {
                    stage_t st_conv{this, "conv"};
#pragma omp parallel for num_threads(threads)
                    for (int r = r0; r < r1; ++r) {
                        const float *b = bs + (size_t)r * QKV, *u = b + 2 * D;
                        for (int i = 0; i < D; ++i) {
                            bxs[(size_t)r * D + i] = b[i] * u[i];
                            cs[(size_t)r * D + i] = to_bf16(b[D + i]);
                        }
                    }
                } else {
                    // out_proj's pack reads b, c and u where the NPU left them; only the rows next to another lane go to
                    // bxs (as b u), for it
                    stage_t st{this, "gemm in_proj"};
                    gemm->run(op_norm(L), n, {{L.op, nullptr, 0, d1o_gemm::epi::keep}});
                    kept = gemm->kept();
                    for (int r : {r0, r1 - 1})
                        if (r == r0 ? li > 0 : li < nl - 1) {
                            const uint16_t *b = kept.y + (size_t)(r - r0) * kept.ld, *u = b + 2 * D;
                            for (int i = 0; i < D; ++i) bxs[(size_t)r * D + i] = from_bf16(b[i]) * from_bf16(u[i]);
                        }
                }
                ++conv;
                sync.set_edge(li, conv);
                stage_t st{this, "gemm out_proj (conv)"};
                // only the rows next to another lane read its bx: they are packed last, once the neighbours' in_proj is
                // done (the wait also keeps a lane at most one conv layer ahead of its neighbours)
                const int c0 = conv;
                const unsigned gen = ++bx_gen;   // (keys this call's rows in the threads' bx rings)
                gemm->run(
                    [&](int rl, float* out) {
                        const int r = r0 + rl, j = qid[r];
                        const uint16_t* c = cs + (size_t)r * D;
                        const float* mid = bxs + (size_t)r * D;
                        const float* left = r > t0[j] ? mid - D : P > 0 ? m.bx_last[l].data() : zeros.data();
                        const float* right = r < t0[j + 1] - 1 ? mid + D : zeros.data();
                        if (kept.y || cv.bx) {   // b u of this lane's rows from the kept ones (the others' edge rows are in bxs)
                            // a ring of the last 3 rows' b u per thread: a thread packs 16 rows in order, so each once
                            alignas(64) static thread_local float bx[3][D];
                            static thread_local std::pair<unsigned, int> key[3];
                            auto bx_of = [&](int rr) {
                                const int s = rr % 3;
                                if (key[s] != std::pair<unsigned, int>{gen, rr}) {
                                    if (cv.bx)
                                        d1o_gemm::bx_row(cv, rr - r0, bx[s]);
                                    else {
                                        const uint16_t *b = kept.y + (size_t)(rr - r0) * kept.ld, *u = b + 2 * D;
                                        for (int i = 0; i < D; ++i) bx[s][i] = from_bf16(b[i]) * from_bf16(u[i]);
                                    }
                                    key[s] = {gen, rr};
                                }
                                return (const float*)bx[s];
                            };
                            c = cv.c ? cv.c + (size_t)rl * cv.ldc : kept.y + (size_t)rl * kept.ld + D;
                            mid = bx_of(r);
                            if (r > t0[j] && r > r0) left = bx_of(r - 1);
                            if (r < t0[j + 1] - 1 && r < r1 - 1) right = bx_of(r + 1);
                        }
                        for (int i = 0; i < D; ++i)
                            out[i] = from_bf16(c[i]) * (L.taps[i] * left[i] + L.taps[D + i] * mid[i] + L.taps[2 * D + i] * right[i]);
                        return (const float*)out;
                    },
                    n, {{L.out, h + (size_t)r0 * D, D, res_add}}, {li ? 0 : -1, li < nl - 1 ? n - 1 : -1}, [&] {
                        if (li) sync.wait_edge(li - 1, c0);
                        if (li < nl - 1) sync.wait_edge(li + 1, c0);
                    });
            }
            ffn(L, h, r0, r1, pend, add_later);
        }
#pragma omp parallel for num_threads(threads)
        for (int r = r0; r < r1; ++r) {
            float* row = h + (size_t)r * D;
            if (pend && pend->y) gemm->add_pending(pend, r - r0, row);
            rmsnorm(row, emb_norm.data(), eps, row, D);
        }
        gemm->drop_pending();
        if (after) {
            sync.wait_attn_out(nl * attns);   // (the NPU reads no Q, K or V of the trunk's any more)
            after(li, sync);
        }
    };
    run_lanes(sync, nl, lane);
}

void d1o_npu::Impl::run_lanes(lane_sync& sync, int n, const std::function<void(int)>& lane) {
    auto run = [&](int li) {
        d1o_gemm::lane_scope scope(li + 1);
        struct threads_scope {
            threads_scope(int n) { d1o_simd::lane_threads = n; }
            ~threads_scope() { d1o_simd::lane_threads = 0; }
        } thr(lane_threads());
        lane(li);
    };
    std::vector<std::future<void>> others;
    for (int li = 1; li < n; ++li)
        others.push_back(worker[li - 1].post([&, li] {
            try {
                run(li);
            } catch (...) {
                sync.fail();
                throw;
            }
        }));
    try {
        run(0);
    } catch (...) {
        sync.fail();
        for (auto& f : others) f.wait();
        throw;
    }
    for (auto& f : others) f.get();
}

std::vector<std::vector<float>> d1o_npu::Impl::run_head(float* h, const std::vector<int>& t0, const std::vector<d1o_question>& qs,
                                                        const media_t& m, clk::time_point& trunk_end) {
    const int nq = (int)qs.size(), T = t0[nq], NH = (int)head.size();
    std::vector<int> qid(T);
    for (int j = 0; j < nq; ++j)
        for (int r = t0[j]; r < t0[j + 1]; ++r) qid[r] = j;
    // the marker rows, in question order
    std::vector<int> mrow;
    std::vector<int> m0(nq + 1, 0);
    for (int j = 0; j < nq; ++j) {
        for (int p : qs[j].markers) mrow.push_back(t0[j] + p);
        m0[j + 1] = (int)mrow.size();
    }
    const int M = (int)mrow.size();
    std::vector<float> g((size_t)M * D);   // the marker rows after the last layer

    // attention of every layer but the last (s 0) and of the last (s 1: only the markers are read after it): layout, the
    // Q row of each text row (-1: none), the O row of each output row (the text rows, or the markers in order)
    stage_t st_p{this, "head qkv prep"};
    attn_layout lay[2];
    std::vector<int> qr[2], orow[2], kv0(nq);   // kv0: question j's first K/V row (the same in both layouts)
    for (int s = 0; s < 2; ++s) {
        std::vector<std::pair<int, int>> at(nq);
        for (int j = 0; j < nq; ++j) kv0[j] = (at[j] = lay[s].add(s ? m0[j + 1] - m0[j] : t0[j + 1] - t0[j], t0[j + 1] - t0[j])).second;
        qr[s].assign(T, -1);
        if (s) {
            for (int j = 0; j < nq; ++j)
                for (int k2 = m0[j]; k2 < m0[j + 1]; ++k2) orow[s].push_back(qr[s][mrow[k2]] = at[j].first + (k2 - m0[j]));
        } else {
            for (int r = 0; r < T; ++r) orow[s].push_back(qr[s][r] = at[qid[r]].first + r - t0[qid[r]]);
        }
    }
    const int s0 = NH > 1 ? 0 : 1;   // the largest layout this call runs
    attn->reserve(lay[s0].q_rows, lay[s0].kv_rows);
    st_p.stop();

    // as lanes (rows [b[i], b[i + 1])) that meet only around each attention, or one lane of every row
    const bool lanes = lane_min && T >= lane_min && dump_dir.empty();
    const std::vector<int> b = lanes ? lane_bounds(T) : std::vector<int>{0, T};
    lane_sync sync((int)b.size() - 1);
    static const bool join = [] {
        const char* e = std::getenv("D1O_HEAD_JOIN");
        return e && e[0] == '1';
    }();
    const bool fused = lanes && !join && trunk_lanes(T);   // (the trunk's lanes are these)
    std::vector<int> ids(T);   // the rows' token ids: embedded here, or (fused) by each lane's first pack
    for (int r = 0; r < T; ++r) ids[r] = qs[qid[r]].ids[r - t0[qid[r]]];
    if (!fused) {
#pragma omp parallel for num_threads(d1o_simd::threads())
        for (int r = 0; r < T; ++r) {
            const uint16_t* e = &embed[(size_t)ids[r] * D];
            for (int i = 0; i < D; ++i) h[(size_t)r * D + i] = from_bf16(e[i]);
        }
        trunk_text(h, t0, m);
        trunk_end = clk::now();
    }
    // the attention of every layer but the last in per-lane query parts, as the trunk's (D1O_HEAD_PARTS=0: one call)
    static const bool head_parts = [] {
        const char* e = std::getenv("D1O_HEAD_PARTS");
        return !(e && e[0] == '0');
    }();
    // as lanes, the in_proj's rows into Q / K / V shared with a lane at the barrier (D1O_HEAD_KEEP=0: in the unpack)
    static const bool head_keep = [] {
        const char* e = std::getenv("D1O_HEAD_KEEP");
        return !(e && e[0] == '0');
    }();
    std::vector<std::vector<d1o_attn::seq_t>> hq;
    if (lanes && head_parts && !host_attn.count("head")) hq = lane_parts(lay[0], t0, b);
    std::atomic<int> in_ran{0};   // lanes past their in_proj, over the parted layers (early_switch)
    static const bool kv_from_y = [] {
        const char* e = std::getenv("D1O_HEAD_KV_Y");
        return !(e && e[0] == '0');
    }();
    std::vector<const uint16_t*> kv_at(lay[NH > 1].kv_rows);   // the host attention's K / V rows in the lanes' kept Y (y_at)
    // the scorer: LayerNorm -> Linear -> GELU (erf) -> Linear(1), on the host in fp32. score_linear: the Linear's outputs of
    // every marker, over par (the lanes' teams, at their end) or this thread's team; then each marker's sum in output order
    std::vector<float> sc_x((size_t)M * D), sc_c((size_t)M * D);
    auto score_linear = [&](const d1o_attn::par_fn& par) {
        stage_t st_sc{this, "head scorer"};
        for (int k2 = 0; k2 < M; ++k2) layernorm(&g[(size_t)k2 * D], sc_nw.data(), sc_nb.data(), eps, &sc_x[(size_t)k2 * D], D);
        auto out = [&](int o) {
            const float* w = &sc_w1[(size_t)o * D];
            for (int k2 = 0; k2 < M; ++k2) {
                const float* x = &sc_x[(size_t)k2 * D];
                __m512 a = _mm512_setzero_ps();
                for (int i = 0; i < D; i += 16) a = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), _mm512_loadu_ps(x + i), a);
                const float y = sc_b1[o] + d1o_simd::hsum(a);
                sc_c[(size_t)k2 * D + o] = sc_w2[o] * (0.5f * y * (1.0f + std::erf(y * 0.70710678118654752f)));
            }
        };
        if (par)
            par(D / 16, [&](int c) {
                for (int o = c * 16; o < c * 16 + 16; ++o) out(o);
            });
        else {
#pragma omp parallel for num_threads(d1o_simd::threads())
            for (int o = 0; o < D; ++o) out(o);
        }
    };
    auto lane = [&](int li, lane_sync& sync) {   // (sync: the trunk's, fused)
        const int r0 = b[li], r1 = b[li + 1], n = r1 - r0;
        // host products and the scorer over the teams of the lanes waiting in a barrier
        const d1o_attn::par_fn share = lanes ? d1o_attn::par_fn([&](int c, const std::function<void(int)>& f) { sync.share(c, f); }) : nullptr;
#pragma omp parallel for num_threads(d1o_simd::threads())
        for (int r = r0; r < r1; ++r) {
            const float* te = &type_emb[(size_t)qs[qid[r]].qtype * D];
            for (int i = 0; i < D; ++i) h[(size_t)r * D + i] += te[i];
        }
        std::vector<int> mk;   // this lane's markers
        for (int k2 = 0; k2 < M; ++k2)
            if (mrow[k2] >= r0 && mrow[k2] < r1) mk.push_back(k2);
        for (int l = 0; l < NH; ++l) {
            const head_layer_t& L = head[l];
            const int s = l == NH - 1;
            const std::vector<int>& q_row = qr[s];
            uint16_t *q = attn->q(), *k = attn->k(), *v = attn->v();
            const bool kv_only = s && L.in_kv >= 0 && (int)mk.size() <= host_mark;   // Q only of the markers, on the host
            const char* site = s ? "headlast" : "head";
            const bool npu = !host_attn.count(site);   // the host attention reads the rows as written
            const bool parted = !s && !hq.empty();
            // parted, from the kept Y: the attention packs the K / V blocks wholly inside this lane's rows of a sequence
            // straight from Y, so only the rest of K / V (and Q) is copied out
            const bool y_kv = parted && npu && lanes && head_keep && kv_from_y && dump_dir.empty();
            // the last layer's host attention: K / V read in place from the lanes' kept Y (each lane's Y is not run over
            // before the barrier after the attention)
            const bool y_at = s && !npu && lanes && head_keep && kv_from_y && dump_dir.empty();
            d1o_gemm::kept_t y{};
            auto whole = [&](int r) {   // row r's key row is in a block that pack_rows packs (y_kv)
                const int j = qid[r];
                const int lo = kv0[j] + std::max(r0, t0[j]) - t0[j], hi = kv0[j] + std::min(r1, t0[j + 1]) - t0[j];
                const int kr = kv0[j] + r - t0[j];
                return kr >= (lo + d1o_attn::PAD - 1) / d1o_attn::PAD * d1o_attn::PAD && kr < hi / d1o_attn::PAD * d1o_attn::PAD;
            };
            {
                // in_proj (kv_only: its K|V rows) of layernorm(h) (the norm inside the pack), its bf16 rows straight into Q,
                // K and V: as lanes, from the kept Y by this lane's team and any lane at a barrier (else in the unpack)
                stage_t st{this, "head in_proj"};
                const int kc = kv_only ? 0 : D;   // y's first K column
                auto to_qkv = [&](int r, const uint16_t* y) {
                    const int j = qid[r];
                    const size_t kr = (size_t)kv0[j] + r - t0[j];
                    if (y_at)
                        kv_at[kr] = y + kc;
                    else if (!y_kv || !whole(r)) {
                        std::memcpy(k + kr * D, y + kc, D * sizeof(uint16_t));
                        std::memcpy(v + kr * D, y + kc + D, D * sizeof(uint16_t));
                    }
                    if (!kv_only && q_row[r] >= 0) d1o_simd::stream_copy(q + (size_t)q_row[r] * D, y, D * sizeof(uint16_t));   // (past the caches: for the device; callers fence)
                };
                const d1o_gemm::rows_fn norm1 = [&](int r, float* tmp) {
                    layernorm(&h[(size_t)(r0 + r) * D], L.n1w.data(), L.n1b.data(), eps, tmp, D);
                    return (const float*)tmp;
                };
                const int w = kv_only ? L.in_kv : L.in;
                if (lanes && head_keep) {
                    gemm->run(norm1, n, {{w, nullptr, 0, d1o_gemm::epi::keep}});
                    y = gemm->kept();
                    constexpr int ROWS = 8;
                    sync.share((n + ROWS - 1) / ROWS, [&](int i) {
                        for (int r = r0 + i * ROWS; r < std::min(r1, r0 + (i + 1) * ROWS); ++r) to_qkv(r, y.y + (size_t)(r - r0) * y.ld);
                        _mm_sfence();
                    });
                } else
                    gemm->run(norm1, n, {{w, nullptr, 0, d1o_gemm::epi::raw, [&](int rl, const uint16_t* y) { to_qkv(r0 + rl, y); _mm_sfence(); }}});
            }
            if (kv_only) {
                if (!mk.empty()) {
                    std::vector<float> x(mk.size() * D), y(mk.size() * D);
                    for (size_t i = 0; i < mk.size(); ++i)
                        layernorm(&h[(size_t)mrow[mk[i]] * D], L.n1w.data(), L.n1b.data(), eps, &x[i * D], D);
                    gemv_host(L.hq, x.data(), (int)mk.size(), y.data(), false, false, share);
                    for (size_t i = 0; i < mk.size(); ++i)
                        for (int c = 0; c < D; c += 16)
                            d1o_simd::store_bf16(q + (size_t)q_row[mrow[mk[i]]] * D + c, _mm512_loadu_ps(&y[i * D + c]));
                }
            }
            if (parted && early_switch() && in_ran.fetch_add(1) + 1 == (int)hq.size() * (l + 1)) attn->switch_in();
            if (lanes) {
                if (npu) {
                    stage_t st{this, "head attn pack"};   // this lane's whole K / V blocks (and Q rows, parted)
                    const d1o_attn::par_fn par = parted && share_tail
                                                     ? d1o_attn::par_fn([&](int c, const std::function<void(int)>& f) { sync.share(c, f); })
                                                     : nullptr;
                    for (int j = 0; j < nq; ++j) {
                        const int a = std::max(r0, t0[j]), e = std::min(r1, t0[j + 1]);
                        if (a < e)
                            attn->pack_rows(kv0[j] + a - t0[j], kv0[j] + e - t0[j], HEADS, false, par,
                                            y_kv ? y.y + (size_t)(a - r0) * y.ld + D : nullptr, y_kv ? y.ld : (size_t)D);
                        if (a < e && parted) attn->send_q(lay[0].seqs[j].q_row + a - t0[j], lay[0].seqs[j].q_row + e - t0[j]);
                    }
                }
                sync.barrier();   // every Q, K and V row written
            }
            if (li == 0) {
                if (npu) zero_pads(lay[s]);
                stage_t st{this, "head attn npu"};
                if (parted) {
                    attn->stage(lay[0].seqs, HEADS, false);
                    attn->submit(hq, HEADS, false);
                } else
                    run_attn(lay[s], site, y_at ? kv_at.data() : nullptr);
                st.stop();
                if (!dump_dir.empty()) {
                    const std::string nm = "hattn" + std::to_string(l) + "_";
                    dump16(nm + "q", attn->q(), (size_t)lay[s].q_rows * D);
                    dump16(nm + "k", attn->k(), (size_t)lay[s].kv_rows * D);
                    dump16(nm + "v", attn->v(), (size_t)lay[s].kv_rows * D);
                    dump16(nm + "o", attn->o(), (size_t)lay[s].q_rows * D);
                }
            }
            if (lanes) sync.barrier();
            if (parted) {   // each lane its own query rows: a lane runs its out_proj while the NPU runs the next lane's
                stage_t st{this, "head attn npu"};
                attn->wait(li);
            }
            stage_t st{this, "head out+ffn"};
            if (s) {
                if (mk.empty()) continue;
                std::vector<float> gl(mk.size() * D);
                std::vector<int> ol;
                for (size_t i = 0; i < mk.size(); ++i) {
                    std::memcpy(&gl[i * D], &h[(size_t)mrow[mk[i]] * D], D * sizeof(float));
                    ol.push_back(orow[s][mk[i]]);
                }
                if ((int)mk.size() <= host_mark && !L.hl2.w.empty()) {
                    std::vector<float> x(mk.size() * D), hid(mk.size() * HEAD_FF);
                    for (size_t i = 0; i < mk.size(); ++i)
                        for (int c = 0; c < D; ++c) x[i * D + c] = from_bf16(attn->o()[(size_t)ol[i] * D + c]);
                    gemv_host(L.hout, x.data(), (int)mk.size(), gl.data(), true, false, share);
                    for (size_t i = 0; i < mk.size(); ++i) layernorm(&gl[i * D], L.n2w.data(), L.n2b.data(), eps, &x[i * D], D);
                    gemv_host(L.hl1, x.data(), (int)mk.size(), hid.data(), false, true, share);
                    gemv_host(L.hl2, hid.data(), (int)mk.size(), gl.data(), true, false, share);
                } else {
                    attn_out(L.out, ol, gl.data());
                    head_ffn(L, gl.data(), (int)mk.size());
                }
                for (size_t i = 0; i < mk.size(); ++i) std::memcpy(&g[(size_t)mk[i] * D], &gl[i * D], D * sizeof(float));
            } else {
                attn_out(L.out, std::vector<int>(orow[s].begin() + r0, orow[s].begin() + r1), h + (size_t)r0 * D);
                head_ffn(L, h + (size_t)r0 * D, n);
                if (!lanes) dump("head" + std::to_string(l), h, (size_t)T * D);
            }
        }
        if (lanes) {   // a lane done helps the others' marker products (share), then lane 0's scorer Linear
            sync.barrier();
            if (li == 0) score_linear(share);
            sync.barrier();
        }
    };
    if (fused) {
        std::vector<clk::time_point> ends(b.size() - 1);
        trunk_text_lanes(
            h, t0, m,
            [&](int li, lane_sync& ts) {
                ends[li] = clk::now();
                lane(li, ts);
            },
            ids.data());
        trunk_end = *std::max_element(ends.begin(), ends.end());
    } else if (lanes)
        run_lanes(sync, (int)b.size() - 1, [&](int li) { lane(li, sync); });
    else
        lane(0, sync);
    dump("head_markers", g.data(), (size_t)M * D);
    if (!lanes) score_linear(nullptr);
    std::vector<float> s(M);
    for (int k2 = 0; k2 < M; ++k2) {
        float acc = sc_b2;
        for (int o = 0; o < D; ++o) acc += sc_c[(size_t)k2 * D + o];
        s[k2] = acc;
    }
    std::vector<std::vector<float>> out(nq);
    for (int j = 0; j < nq; ++j) out[j].assign(s.begin() + m0[j], s.begin() + m0[j + 1]);
    return out;
}

std::vector<std::vector<float>> d1o_npu::Impl::score(const float* prefix, int P, const std::vector<d1o_question>& qs) {
    if (qs.empty()) return {};
    if (P < 0 || (P > 0 && !prefix)) throw std::invalid_argument("d1o: bad media prefix");
    std::vector<int> t0(qs.size() + 1, 0);
    for (size_t j = 0; j < qs.size(); ++j) {
        const d1o_question& q = qs[j];
        if (q.ids.empty() || q.markers.empty() || q.qtype < 0 || q.qtype >= TYPES) throw std::invalid_argument("d1o: bad question");
        for (int id : q.ids)
            if (id < 0 || id >= vocab) throw std::invalid_argument("d1o: token id out of range");
        for (int p : q.markers)
            if (p < 0 || p >= (int)q.ids.size()) throw std::invalid_argument("d1o: marker out of range");
        t0[j + 1] = t0[j] + (int)q.ids.size();
    }
    const int T = t0.back();

    // warm switches need the array to themselves from the first layer to the last (d1o_launch.hpp)
    d1o_array_lock array(ll.ready);
    // a pass that throws may leave an attention window open (the next GEMM would run on the attention): closed before
    // the array is let go
    struct window_guard {
        d1o_attn* a;
        const int n = std::uncaught_exceptions();
        ~window_guard() {
            if (std::uncaught_exceptions() > n) a->close_window();
        }
    } window{attn.get()};
    auto t_start = clk::now();
    media_t m;
    if (P > 0) trunk_media(prefix, P, m);
    const double t_media = ms_since(t_start);

    auto t_text = clk::now();
    float* h = grow(text_h, (size_t)T * D);   // (run_head embeds the rows)
    clk::time_point t_head;
    auto out = run_head(h, t0, qs, m, t_head);
    const double t_trunk = std::chrono::duration<double, std::milli>(t_head - t_text).count();
    if (prof) {
        std::fprintf(stderr, "[d1o] media %d rows %.2f ms | text %d rows %.2f ms | head %.2f ms | total %.2f ms\n", P, t_media, T, t_trunk,
                     ms_since(t_head), ms_since(t_start));
        for (const auto& [name, t] : stage_ms) std::fprintf(stderr, "[d1o]   %-22s %8.2f ms\n", name.c_str(), t);
        stage_ms.clear();
    }
    return out;
}

std::vector<float> d1o_npu::Impl::encode_crops(const std::vector<d1o_crop>& crops) {
    if (!vision_layers) throw std::runtime_error("d1o: the package has no vision tower");
    // as in score(): the switches need the array from the first product to the last (and the tower's weights go into
    // gemm while no pass reads its weights)
    d1o_array_lock array(ll.ready);
    {
        std::lock_guard<std::mutex> g(vision_mu);
        if (!vision) {
            st_file st(weights_path);
            vision = std::make_unique<d1o_vision>(st, vision_layers, *gemm, *attn, dump_dir, prof);
        }
    }
    return vision->encode(crops);
}

std::vector<float> d1o_npu::Impl::encode_audio(const float* pcm, size_t n) {
    if (!audio_layers) throw std::runtime_error("d1o: the package has no audio encoder");
    d1o_array_lock array(ll.ready);
    {
        std::lock_guard<std::mutex> g(audio_mu);
        if (!audio) {
            st_file st(weights_path);
            audio = std::make_unique<d1o_audio>(st, audio_layers, *gemm, dump_dir, prof);
        }
    }
    return audio->encode(pcm, n);
}

d1o_npu::d1o_npu(const std::string& model_dir, const std::string& xclbin_dir, npu_xclbin_manager* mgr)
    : impl_(std::make_unique<Impl>(model_dir, xclbin_dir, mgr)) {}
d1o_npu::~d1o_npu() = default;
int d1o_npu::hidden_size() const { return D; }
std::vector<std::vector<float>> d1o_npu::score(const float* prefix, int P, const std::vector<d1o_question>& questions) {
    return impl_->score(prefix, P, questions);
}
bool d1o_npu::has_vision() const { return impl_->vision_layers > 0; }
std::vector<float> d1o_npu::encode_crops(const std::vector<d1o_crop>& crops) { return impl_->encode_crops(crops); }
bool d1o_npu::has_audio() const { return impl_->audio_layers > 0; }
int d1o_npu::audio_rows(size_t n) { return d1o_audio::rows(n); }
std::vector<float> d1o_npu::encode_audio(const float* pcm, size_t n) { return impl_->encode_audio(pcm, n); }
