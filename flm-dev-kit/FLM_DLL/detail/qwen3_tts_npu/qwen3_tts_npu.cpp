// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "models/qwen3_tts/qwen3_tts_npu.hpp"

#include <omp.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "clone/qwen3_tts_codec_encoder.hpp"
#include "clone/qwen3_tts_speaker_encoder.hpp"
#include "codec/qwen3_tts_codec.hpp"
#include "cpu/qwen3_tts_cpu_parts.hpp"
#include "mapped_safetensors.hpp"
#include "npu/qwen3_tts_npu_cp.hpp"
#include "npu/qwen3_tts_npu_talker.hpp"
#include "nlohmann/json.hpp"
#include "utils/debug_utils.hpp"

namespace {

nlohmann::json read_json(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("qwen3_tts: cannot open " + path);
    return nlohmann::json::parse(f);
}

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

float bf16_to_float(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// a [rows][cols] bf16 table of the package, read one row at a time
struct bf16_table {
    const uint16_t* data = nullptr;
    int rows = 0, cols = 0;

    void row(int r, float* out) const {
        if (r < 0 || r >= rows) throw std::invalid_argument("qwen3_tts: row " + std::to_string(r) + " out of range");
        const uint16_t* src = data + (size_t)r * cols;
        for (int c = 0; c < cols; ++c) out[c] = bf16_to_float(src[c]);
    }
    void add_row(int r, float* out) const {
        if (r < 0 || r >= rows) throw std::invalid_argument("qwen3_tts: row " + std::to_string(r) + " out of range");
        const uint16_t* src = data + (size_t)r * cols;
        for (int c = 0; c < cols; ++c) out[c] += bf16_to_float(src[c]);
    }
};

int default_threads() {
    if (const char* e = std::getenv("QWEN3_TTS_THREADS")) {
        const int v = std::atoi(e);
        if (v > 0) return v;
    }
    const int procs = omp_get_num_procs();
    return std::min(8, procs >= 8 ? procs / 2 : procs);
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/// QWEN3_TTS_CODEC_THREAD=0 pushes the codec stream in the frame loop itself (no worker thread)
bool codec_thread_on() {
    const char* e = std::getenv("QWEN3_TTS_CODEC_THREAD");
    return !(e && std::atoi(e) == 0);
}

/// Beside the NPU loop the codec needs ~22 ms of 4 threads per 80 ms frame, and more threads only take CPU from the
/// host parts; in the loop itself it gets the default.
int codec_threads() {
    if (std::getenv("QWEN3_TTS_THREADS") || !codec_thread_on()) return default_threads();
    return std::min(4, default_threads());
}

/// QWEN3_TTS_TALKER / QWEN3_TTS_CP: "" (the default), "npu", or "cpu" (also "host")
std::string part_switch(const char* name) {
    const char* e = std::getenv(name);
    const std::string v = e ? lower(e) : "";
    if (v.empty() || v == "npu") return v;
    if (v == "cpu" || v == "host") return "cpu";
    throw std::runtime_error(std::string("qwen3_tts: ") + name + "=" + e + " (npu or cpu)");
}

int context_rows() {
    if (const char* e = std::getenv("QWEN3_TTS_CONTEXT")) {
        const int v = std::atoi(e);
        if (v > 0) return v;
    }
    return 4096;
}

/// the code predictor's sampler gets its own random stream, unrelated to the talker's for the same seed
constexpr uint64_t cp_seed_salt = 0xd1b54a32d192ed03ull;

}  // namespace

struct qwen3_tts_npu::Impl {
    nlohmann::json config, talker, generation;
    std::string kind, model_dir, xclbin_dir;
    npu_xclbin_manager* npu = nullptr;
    int hidden = 0, host_threads = 1;
    std::unique_ptr<qwen3_tts::mapped_safetensors> package, package_q41;
    std::unique_ptr<qwen3_tts::talker_part> talker_part;
    std::unique_ptr<qwen3_tts::code_predictor_part> cp_part;
    bf16_table text, codec, cp_codec[15];
    std::unique_ptr<qwen3_tts::codec_decoder> decoder;
    std::unique_ptr<qwen3_tts::speaker_encoder> speaker;
    std::unique_ptr<qwen3_tts::codec_encoder> encoder;
    std::mutex npu_mu;

    void check_base() const {
        if (kind != "base") throw std::invalid_argument("qwen3_tts: voice cloning needs the Base model");
    }

    bf16_table table(const std::string& name) const {
        const qwen3_tts::mapped_tensor& t = package->get(name);
        if (t.dtype != "BF16" || t.shape.size() != 2) throw std::runtime_error("qwen3_tts: " + name + " must be a 2-D BF16 table");
        return {(const uint16_t*)t.data, (int)t.shape[0], (int)t.shape[1]};
    }
    int id(const char* key) const { return config.at(key).get<int>(); }
    int talker_id(const char* key) const { return talker.at(key).get<int>(); }

    void text_rows(const int* ids, int n, float* out) const {
        for (int i = 0; i < n; ++i) text.row(ids[i], out + (size_t)i * hidden);
    }

    void load_parts() {
        if (talker_part) return;
        const std::string talker_where = part_switch("QWEN3_TTS_TALKER");
        const std::string cp_where = part_switch("QWEN3_TTS_CP");
        const std::string q41_path = model_dir + "/npu_q41.q4nx";
        if (std::ifstream(q41_path).good()) package_q41 = std::make_unique<qwen3_tts::mapped_safetensors>(q41_path);
        if (talker_where != "cpu") {
            std::string why = "no npu_q41.q4nx in the package";
            if (package_q41) {
                qwen3_tts::npu::talker_options o;
                o.xclbin_dir = xclbin_dir;
                o.max_length = context_rows();
                o.threads = host_threads;
                o.npu_mu = &npu_mu;
                talker_part = qwen3_tts::npu::make_talker(npu, o, *package, *package_q41, talker, why);
            }
            if (!talker_part && talker_where == "npu") throw std::runtime_error("qwen3_tts: QWEN3_TTS_TALKER=npu: " + why);
            if (!talker_part) header_print("FLM", "qwen3_tts: talker on the host (" << why << ")");
        }
        if (!talker_part) talker_part = qwen3_tts::cpu::make_talker(*package, package_q41.get(), talker, host_threads);
        if (cp_where == "npu") {
            std::string why;
            qwen3_tts::npu::cp_options o;
            o.xclbin_dir = xclbin_dir;
            o.threads = host_threads;
            o.npu_mu = &npu_mu;
            cp_part = qwen3_tts::npu::make_code_predictor(npu, o, *package, talker, why);
            if (!cp_part) throw std::runtime_error("qwen3_tts: QWEN3_TTS_CP=npu: " + why);
        }
        if (!cp_part) cp_part = qwen3_tts::cpu::make_code_predictor(*package, talker, host_threads);
    }
};

/// The codec stream on a worker thread: the frame loop hands it chunks of codes and takes back their samples in order,
/// so the decoder runs while the NPU makes the next frames. Samples and callbacks stay on the frame loop's thread.
class codec_worker {
public:
    explicit codec_worker(qwen3_tts_npu::codec_stream& stream) : stream_(stream), thread_([this] { run(); }) {}
    ~codec_worker() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }

    /// prime: run the frames through the stream for its state only (no samples)
    void push(const int* codes, int frames, bool prime = false) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            jobs_.push_back({std::vector<int>(codes, codes + (size_t)frames * qwen3_tts_npu::code_groups), frames, {}, false, prime});
        }
        cv_.notify_all();
    }

    /// the samples of the finished chunks, oldest first; wait: until every pushed chunk is done
    template <class F>
    void collect(bool wait, F&& on_samples) {
        std::unique_lock<std::mutex> lock(mu_);
        while (!jobs_.empty()) {
            if (error_) std::rethrow_exception(error_);
            if (!jobs_.front().done) {
                if (!wait) return;
                cv_.wait(lock, [&] { return jobs_.front().done || error_; });
                if (error_) std::rethrow_exception(error_);
                continue;
            }
            std::vector<float> samples = std::move(jobs_.front().samples);
            jobs_.pop_front();
            lock.unlock();
            on_samples(samples);
            lock.lock();
        }
        if (error_) std::rethrow_exception(error_);
    }

    double busy_ms() const { return busy_ms_; }

private:
    struct job {
        std::vector<int> codes;
        int frames = 0;
        std::vector<float> samples;
        bool done = false;
        bool prime = false;
    };

    /// the oldest chunk not decoded yet (chunks finish in order; the frame loop only removes finished ones)
    job* next_job() {
        for (job& j : jobs_)
            if (!j.done) return &j;
        return nullptr;
    }

    void run() {
        while (true) {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [&] { return stop_ || next_job(); });
            if (stop_) return;
            job* next = next_job();
            if (!next) return;
            job& j = *next;
            lock.unlock();
            const double t0 = now_ms();
            std::vector<float> samples;
            try {
                if (j.prime) stream_.prime(j.codes.data(), j.frames);
                else stream_.push(j.codes.data(), j.frames, samples);
            } catch (...) {
                lock.lock();
                error_ = std::current_exception();
                cv_.notify_all();
                return;
            }
            busy_ms_ += now_ms() - t0;
            lock.lock();
            j.samples = std::move(samples);
            j.done = true;
            lock.unlock();
            cv_.notify_all();
        }
    }

    qwen3_tts_npu::codec_stream& stream_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<job> jobs_;
    bool stop_ = false;
    std::exception_ptr error_;
    double busy_ms_ = 0;
    std::thread thread_;
};

qwen3_tts_npu::qwen3_tts_npu(const std::string& model_dir) : qwen3_tts_npu(model_dir, nullptr, "") {}

qwen3_tts_npu::qwen3_tts_npu(const std::string& model_dir, npu_xclbin_manager* npu, const std::string& xclbin_dir)
    : impl_(new Impl) {
    Impl& m = *impl_;
    m.npu = npu;
    m.xclbin_dir = xclbin_dir;
    m.config = read_json(model_dir + "/config.json");
    m.talker = m.config.at("talker_config");
    m.generation = read_json(model_dir + "/generation_config.json");
    m.kind = m.config.value("tts_model_type", "");
    if (m.kind != "custom_voice" && m.kind != "base")
        throw std::runtime_error("qwen3_tts: tts_model_type '" + m.kind + "' is not supported");
    m.hidden = m.talker.at("hidden_size").get<int>();
    m.model_dir = model_dir;
    m.host_threads = default_threads();
    m.package = std::make_unique<qwen3_tts::mapped_safetensors>(model_dir + "/model.q4nx");
    m.text = m.table("model.text_embedding.weight");
    m.codec = m.table("model.codec_embedding.weight");
    for (int g = 0; g < 15; ++g) m.cp_codec[g] = m.table("code_predictor.model.codec_embedding." + std::to_string(g) + ".weight");
    if (m.text.cols != m.hidden || m.codec.cols != m.hidden) throw std::runtime_error("qwen3_tts: table width != hidden_size");
    m.decoder = std::make_unique<qwen3_tts::codec_decoder>(model_dir + "/speech_tokenizer");
    m.decoder->set_threads(codec_threads());
}

qwen3_tts_npu::~qwen3_tts_npu() = default;

const std::string& qwen3_tts_npu::model_kind() const { return impl_->kind; }
int qwen3_tts_npu::hidden_size() const { return impl_->hidden; }

std::vector<std::string> qwen3_tts_npu::speakers() const {
    std::vector<std::string> out;
    if (impl_->talker.contains("spk_id") && impl_->kind == "custom_voice")
        for (auto it = impl_->talker["spk_id"].begin(); it != impl_->talker["spk_id"].end(); ++it) out.push_back(it.key());
    return out;
}

std::vector<std::string> qwen3_tts_npu::languages() const {
    std::vector<std::string> out{"auto"};
    for (auto it = impl_->talker["codec_language_id"].begin(); it != impl_->talker["codec_language_id"].end(); ++it)
        if (it.key().find("dialect") == std::string::npos) out.push_back(it.key());
    return out;
}

std::string qwen3_tts_npu::assistant_text(const std::string& text) {
    return "<|im_start|>assistant\n" + text + "<|im_end|>\n<|im_start|>assistant\n";
}
std::string qwen3_tts_npu::instruct_text(const std::string& instruct) {
    return "<|im_start|>user\n" + instruct + "<|im_end|>\n";
}
std::string qwen3_tts_npu::ref_text(const std::string& ref) {
    return "<|im_start|>assistant\n" + ref + "<|im_end|>\n";
}

qwen3_tts_npu::prompt qwen3_tts_npu::build_prompt(const request& req) const {
    const Impl& m = *impl_;
    const int D = m.hidden;
    const std::vector<int>& ids = req.text_ids;
    const int im_start = m.id("im_start_token_id"), im_end = m.id("im_end_token_id"), assistant = m.id("assistant_token_id");
    if (ids.size() < 9 || ids[0] != im_start || ids[1] != assistant || ids[ids.size() - 5] != im_end ||
        ids[ids.size() - 3] != im_start || ids[ids.size() - 2] != assistant || ids[ids.size() - 1] != ids[2] ||
        ids[ids.size() - 4] != ids[2])
        throw std::invalid_argument("qwen3_tts: text_ids must be the ids of assistant_text(text)");
    const bool icl = !req.ref_codes.empty();
    if (icl && (req.ref_ids.size() < 6 || req.ref_codes.size() % code_groups != 0))
        throw std::invalid_argument("qwen3_tts: ICL needs ref_ids (ids of ref_text) and ref_codes (frames x 16)");
    if (!req.speaker.empty() && !req.speaker_vector.empty())
        throw std::invalid_argument("qwen3_tts: give a speaker or a speaker vector, not both");
    if (!req.speaker_vector.empty() && (int)req.speaker_vector.size() != D)
        throw std::invalid_argument("qwen3_tts: speaker_vector must have hidden_size values");

    std::vector<float> row((size_t)D);
    auto text_row = [&](int id) {
        std::vector<float> r((size_t)D);
        m.text.row(id, r.data());
        return r;
    };
    const std::vector<float> bos_row = text_row(m.id("tts_bos_token_id"));
    const std::vector<float> eos_row = text_row(m.id("tts_eos_token_id"));
    const std::vector<float> pad_row = text_row(m.id("tts_pad_token_id"));

    const std::string language = lower(req.language.empty() ? "auto" : req.language);
    const nlohmann::json& language_ids = m.talker.at("codec_language_id");
    int language_id = -1;
    if (language != "auto") {
        if (!language_ids.contains(language)) throw std::invalid_argument("qwen3_tts: unknown language '" + req.language + "'");
        language_id = language_ids[language].get<int>();
    }
    const std::string speaker = lower(req.speaker);
    if (!speaker.empty()) {
        if (!m.talker.contains("spk_id") || !m.talker["spk_id"].contains(speaker))
            throw std::invalid_argument("qwen3_tts: unknown speaker '" + req.speaker + "'");
        const nlohmann::json& dialect = m.talker["spk_is_dialect"][speaker];
        if ((language == "chinese" || language == "auto") && dialect.is_string())
            language_id = language_ids[dialect.get<std::string>()].get<int>();
    }

    // codec side of the prompt head: think tags (+ language), the speaker, codec pad, codec bos
    std::vector<int> tags;
    if (language_id < 0)
        tags = {m.talker_id("codec_nothink_id"), m.talker_id("codec_think_bos_id"), m.talker_id("codec_think_eos_id")};
    else
        tags = {m.talker_id("codec_think_id"), m.talker_id("codec_think_bos_id"), language_id, m.talker_id("codec_think_eos_id")};
    std::vector<std::vector<float>> codec_rows;
    auto codec_row = [&](int id) {
        std::vector<float> r((size_t)D);
        m.codec.row(id, r.data());
        return r;
    };
    for (int t : tags) codec_rows.push_back(codec_row(t));
    if (!speaker.empty()) codec_rows.push_back(codec_row(m.talker["spk_id"][speaker].get<int>()));
    else if (!req.speaker_vector.empty()) codec_rows.push_back(req.speaker_vector);
    codec_rows.push_back(codec_row(m.talker_id("codec_pad_id")));
    codec_rows.push_back(codec_row(m.talker_id("codec_bos_id")));

    prompt out;
    auto append = [&](const std::vector<float>& r) { out.embeds.insert(out.embeds.end(), r.begin(), r.end()); };
    auto sum = [&](const std::vector<float>& a, const std::vector<float>& b) {
        std::vector<float> r((size_t)D);
        for (int c = 0; c < D; ++c) r[(size_t)c] = a[(size_t)c] + b[(size_t)c];
        return r;
    };

    out.ids = req.instruct_ids;
    for (int id : req.instruct_ids) append(text_row(id));
    out.ids.insert(out.ids.end(), ids.begin(), ids.end());
    for (int i = 0; i < 3; ++i) append(text_row(ids[(size_t)i]));
    const size_t head = codec_rows.size() - 1;
    for (size_t i = 0; i < head; ++i) append(sum(i + 1 < head ? pad_row : bos_row, codec_rows[i]));

    const std::vector<int> body(ids.begin() + 3, ids.end() - 5);
    const std::vector<float>& codec_pad = codec_rows[codec_rows.size() - 2];
    const std::vector<float>& codec_bos = codec_rows.back();
    std::vector<float> trailing;
    if (icl) {
        out.ids.insert(out.ids.end(), req.ref_ids.begin(), req.ref_ids.end());
        std::vector<int> text_ids(req.ref_ids.begin() + 3, req.ref_ids.end() - 2);
        text_ids.insert(text_ids.end(), body.begin(), body.end());
        std::vector<std::vector<float>> text_part;
        for (int id : text_ids) text_part.push_back(text_row(id));
        text_part.push_back(eos_row);
        std::vector<std::vector<float>> codec_part{codec_bos};
        const int frames = (int)(req.ref_codes.size() / code_groups);
        const std::vector<float> zero((size_t)D, 0.0f);
        for (int t = 0; t < frames; ++t) {
            std::vector<float> r((size_t)D);
            frame_input(req.ref_codes.data() + (size_t)t * code_groups, zero.data(), r.data());
            codec_part.push_back(r);
        }
        if (req.non_streaming) {
            for (const auto& r : text_part) append(sum(r, codec_pad));
            for (const auto& r : codec_part) append(sum(r, pad_row));
            trailing = pad_row;
        } else if (text_part.size() > codec_part.size()) {
            for (size_t i = 0; i < codec_part.size(); ++i) append(sum(text_part[i], codec_part[i]));
            for (size_t i = codec_part.size(); i < text_part.size(); ++i)
                trailing.insert(trailing.end(), text_part[i].begin(), text_part[i].end());
        } else {
            for (size_t i = 0; i < codec_part.size(); ++i)
                append(sum(i < text_part.size() ? text_part[i] : pad_row, codec_part[i]));
            trailing = pad_row;
        }
    } else if (req.non_streaming) {
        for (int id : body) append(sum(text_row(id), codec_pad));
        append(sum(eos_row, codec_pad));
        append(sum(pad_row, codec_bos));
        trailing = pad_row;
    } else {
        append(sum(text_row(ids[3]), codec_bos));
        for (size_t i = 4; i + 5 < ids.size(); ++i) {
            const std::vector<float> r = text_row(ids[i]);
            trailing.insert(trailing.end(), r.begin(), r.end());
        }
        trailing.insert(trailing.end(), eos_row.begin(), eos_row.end());
    }
    out.rows = (int)(out.embeds.size() / (size_t)D);
    out.trailing = std::move(trailing);
    out.trailing_rows = (int)(out.trailing.size() / (size_t)D);
    out.pad = pad_row;
    return out;
}

void qwen3_tts_npu::frame_input(const int* codes16, const float* text_row, float* out) const {
    const Impl& m = *impl_;
    m.codec.row(codes16[0], out);
    for (int g = 0; g < 15; ++g) m.cp_codec[g].add_row(codes16[g + 1], out);
    for (int c = 0; c < m.hidden; ++c) out[c] += text_row[c];
}

qwen3_tts_npu::sampling qwen3_tts_npu::talker_sampling() const {
    const nlohmann::json& g = impl_->generation;
    sampling s;
    s.do_sample = g.value("do_sample", true);
    s.temperature = g.value("temperature", 0.9f);
    s.top_k = g.value("top_k", 50);
    s.top_p = g.value("top_p", 1.0f);
    s.repetition_penalty = g.value("repetition_penalty", 1.05f);
    s.max_new_tokens = g.value("max_new_tokens", 8192);
    return s;
}

qwen3_tts_npu::sampling qwen3_tts_npu::cp_sampling() const {
    const nlohmann::json& g = impl_->generation;
    sampling s;
    s.do_sample = g.value("subtalker_dosample", true);
    s.temperature = g.value("subtalker_temperature", 0.9f);
    s.top_k = g.value("subtalker_top_k", 50);
    s.top_p = g.value("subtalker_top_p", 1.0f);
    s.repetition_penalty = 1.0f;
    s.max_new_tokens = code_groups - 1;
    return s;
}

int qwen3_tts_npu::end_code() const { return impl_->talker_id("codec_eos_token_id"); }

qwen3_tts_npu::sampler qwen3_tts_npu::make_talker_sampler(uint64_t seed) const {
    return make_talker_sampler(seed, talker_sampling());
}

qwen3_tts_npu::sampler qwen3_tts_npu::make_talker_sampler(uint64_t seed, const sampling& settings) const {
    const int vocab = impl_->talker.at("vocab_size").get<int>();
    sampler s(vocab, settings, seed);
    const int end = end_code();
    s.set_end(end, 2);
    std::vector<int> suppress;
    for (int i = vocab - 1024; i < vocab; ++i)
        if (i != end) suppress.push_back(i);
    s.set_suppress(suppress);
    return s;
}

qwen3_tts_npu::sampler qwen3_tts_npu::make_cp_sampler(uint64_t seed) const {
    const int vocab = impl_->talker.at("code_predictor_config").at("vocab_size").get<int>();
    return sampler(vocab, cp_sampling(), seed);
}

std::vector<float> qwen3_tts_npu::decode(const int* codes, int frames, codec_mode mode) {
    if (mode == codec_mode::reference) return impl_->decoder->decode_windows(codes, frames);
    return impl_->decoder->decode_whole(codes, frames);
}

int qwen3_tts_npu::max_rows() const {
    int rows = 1;
    while (rows < context_rows()) rows *= 2;
    return rows;
}

void qwen3_tts_npu::set_codec_threads(int n) { impl_->decoder->set_threads(n); }

struct qwen3_tts_npu::codec_stream::state {
    const qwen3_tts::codec_decoder* decoder = nullptr;
    qwen3_tts::codec_decoder::stream_ptr stream;
};

qwen3_tts_npu::codec_stream::codec_stream(std::unique_ptr<state> s) : s_(std::move(s)) {}
qwen3_tts_npu::codec_stream::codec_stream(codec_stream&&) noexcept = default;
qwen3_tts_npu::codec_stream::~codec_stream() = default;

void qwen3_tts_npu::codec_stream::push(const int* codes, int frames, std::vector<float>& samples) {
    s_->decoder->push(*s_->stream, codes, frames, samples);
}

void qwen3_tts_npu::codec_stream::reset() { s_->decoder->reset(*s_->stream); }

void qwen3_tts_npu::codec_stream::prime(const int* codes, int frames) { s_->decoder->prime(*s_->stream, codes, frames); }

qwen3_tts_npu::codec_stream qwen3_tts_npu::make_codec_stream() {
    auto s = std::make_unique<codec_stream::state>();
    s->decoder = impl_->decoder.get();
    s->stream = impl_->decoder->new_stream();
    return codec_stream(std::move(s));
}

std::string qwen3_tts_npu::parts() {
    impl_->load_parts();
    return std::string("talker=") + impl_->talker_part->where() + " cp=" + impl_->cp_part->where();
}

void qwen3_tts_npu::set_host_threads(int n) {
    Impl& m = *impl_;
    m.host_threads = n > 0 ? n : 1;
    if (m.talker_part) {
        m.talker_part->set_threads(m.host_threads);
        m.cp_part->set_threads(m.host_threads);
    }
}

std::vector<float> qwen3_tts_npu::speaker_vector(const float* samples, size_t count) {
    Impl& m = *impl_;
    m.check_base();
    if (!m.speaker) m.speaker = std::make_unique<qwen3_tts::speaker_encoder>(*m.package);
    m.speaker->set_threads(m.host_threads);
    std::vector<float> v = m.speaker->embed(samples, count);
    if ((int)v.size() != m.hidden) throw std::runtime_error("qwen3_tts: speaker vector width != hidden_size");
    return v;
}

std::vector<int> qwen3_tts_npu::reference_codes(const float* samples, size_t count) {
    Impl& m = *impl_;
    m.check_base();
    if (!m.encoder) m.encoder = std::make_unique<qwen3_tts::codec_encoder>(m.model_dir + "/speech_tokenizer");
    m.encoder->set_threads(m.host_threads);
    int frames = 0;
    return m.encoder->encode(samples, count, frames);
}

qwen3_tts_npu::synthesis qwen3_tts_npu::synthesize(const request& req, const synthesis_options& options,
                                                    const std::function<void(const float*, size_t)>& on_audio) {
    const double start = now_ms();
    Impl& m = *impl_;
    m.load_parts();
    const int D = m.hidden;
    const prompt p = build_prompt(req);
    sampling talker_settings = options.talker ? *options.talker : talker_sampling();
    if (options.max_frames > 0) talker_settings.max_new_tokens = options.max_frames;
    sampler talker_sampler = make_talker_sampler(options.seed, talker_settings);
    sampler cp_sampler = make_cp_sampler(options.seed ^ cp_seed_salt);
    const int end = end_code();

    synthesis out;
    out.prompt_rows = p.rows;
    std::vector<float> hidden((size_t)D), row((size_t)D);
    std::vector<float> logits((size_t)m.talker.at("vocab_size").get<int>());
    std::unique_ptr<codec_stream> stream;
    if (options.audio) stream = std::make_unique<codec_stream>(make_codec_stream());
    std::unique_ptr<codec_worker> worker;
    if (stream && codec_thread_on()) worker = std::make_unique<codec_worker>(*stream);
    const int chunk = options.chunk_frames > 0 ? options.chunk_frames : 1;
    int pushed = 0;
    auto deliver = [&](const std::vector<float>& samples) {
        if (samples.empty()) return;
        const size_t before = out.samples.size();
        out.samples.insert(out.samples.end(), samples.begin(), samples.end());
        if (out.time.first_audio_ms == 0) out.time.first_audio_ms = now_ms() - start;
        if (on_audio) on_audio(out.samples.data() + before, out.samples.size() - before);
    };
    const int ref_frames = (int)(req.ref_codes.size() / code_groups);
    if (stream && ref_frames > 0) {
        if (worker) {
            worker->push(req.ref_codes.data(), ref_frames, true);
        } else {
            const double t0 = now_ms();
            stream->prime(req.ref_codes.data(), ref_frames);
            out.time.codec_ms += now_ms() - t0;
        }
    }

    double t = now_ms();
    m.talker_part->reset();
    m.talker_part->prefill(p.embeds.data(), p.rows, hidden.data(), logits.data());
    out.time.prefill_ms = now_ms() - t;
    auto push = [&](int frames) {
        const int* codes = out.codes.data() + (size_t)pushed * code_groups;
        pushed += frames;
        if (worker) {
            worker->push(codes, frames);
            return;
        }
        const double t0 = now_ms();
        std::vector<float> samples;
        stream->push(codes, frames, samples);
        out.time.codec_ms += now_ms() - t0;
        deliver(samples);
    };
    auto pick = [&](int, const float* group_logits) { return cp_sampler.next(group_logits); };

    int frame[code_groups];
    while (true) {
        t = now_ms();
        frame[0] = talker_sampler.next(logits.data());
        out.time.sample_ms += now_ms() - t;
        if (frame[0] == end) {
            out.ended = true;
            break;
        }
        t = now_ms();
        cp_sampler.restart();
        m.cp_part->frame(hidden.data(), frame[0], pick, frame + 1);
        out.time.cp_ms += now_ms() - t;
        out.codes.insert(out.codes.end(), frame, frame + code_groups);
        ++out.frames;
        if (stream && out.frames - pushed >= chunk) push(out.frames - pushed);
        if (worker) worker->collect(false, deliver);
        if (talker_sampler.ended()) break;

        const int step = out.frames - 1;
        const float* text_row = step < p.trailing_rows ? p.trailing.data() + (size_t)step * D : p.pad.data();
        t = now_ms();
        frame_input(frame, text_row, row.data());
        m.talker_part->step(row.data(), hidden.data(), logits.data());
        out.time.talker_ms += now_ms() - t;
    }
    if (stream && out.frames > pushed) push(out.frames - pushed);
    if (worker) {
        t = now_ms();
        worker->collect(true, deliver);
        out.time.codec_wait_ms = now_ms() - t;
        out.time.codec_ms = worker->busy_ms();
    }
    return out;
}

void qwen3_tts_npu::teacher_forced(const request& req, const int* codes, int frames, float* talker_logits,
                                   float* cp_logits) {
    Impl& m = *impl_;
    m.load_parts();
    const int D = m.hidden;
    const int talker_vocab = m.talker.at("vocab_size").get<int>();
    const int cp_vocab = m.talker.at("code_predictor_config").at("vocab_size").get<int>();
    const prompt p = build_prompt(req);
    std::vector<float> hidden((size_t)D), row((size_t)D);
    m.talker_part->reset();
    m.talker_part->prefill(p.embeds.data(), p.rows, hidden.data(), talker_logits);
    int frame_codes[code_groups - 1];
    for (int t = 0; t < frames; ++t) {
        const int* forced = codes + (size_t)t * code_groups;
        float* cp_rows = cp_logits + (size_t)t * (code_groups - 1) * cp_vocab;
        auto pick = [&](int group, const float* group_logits) {
            std::copy(group_logits, group_logits + cp_vocab, cp_rows + (size_t)(group - 1) * cp_vocab);
            return forced[group];
        };
        m.cp_part->frame(hidden.data(), forced[0], pick, frame_codes);
        const float* text_row = t < p.trailing_rows ? p.trailing.data() + (size_t)t * D : p.pad.data();
        frame_input(forced, text_row, row.data());
        m.talker_part->step(row.data(), hidden.data(), talker_logits + (size_t)(t + 1) * talker_vocab);
    }
}
