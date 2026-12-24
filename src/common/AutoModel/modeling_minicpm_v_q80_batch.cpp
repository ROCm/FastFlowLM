/// \file modeling_minicpm_v_q80_batch.cpp
/// \brief FLM_MINICPM_V_BATCH: the batch session of MiniCPM_V_Q80 (see minicpm_v_q80_batch.hpp)
#include "AutoModel/minicpm_v_q80_batch.hpp"
#include "AutoModel/modeling_minicpm_v_q80.hpp"
#if defined(FLM_MINICPM_V_FAKE_ENGINE)
#include "AutoModel/minicpm_v_q80_fake_engine.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace minicpm_v_q80_batch {

namespace {

using clock_type = std::chrono::steady_clock;

uint64_t ns_between(clock_type::time_point a, clock_type::time_point b) {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
}

// The engine library's batch table, or null: today's engine is then driven as one slot. The real engine has a table only when
// FLM_MINICPM_V_BATCH >= 2 at load and its layer_batch.xclbin is installed.
std::pair<const flm_batch_api*, void*> find_batch_api(causal_lm* engine) {
#if defined(FLM_MINICPM_V_FAKE_ENGINE)
    if (auto* fake = dynamic_cast<minicpm_v_q80_fake_engine*>(engine)) {
        return { fake->batch_api(), static_cast<void*>(fake) };
    }
#endif
    void* handle = static_cast<void*>(engine);
    return { minicpm_v_4_7_q80_batch_api(handle), handle };
}

}  // namespace

int requested_slots() {
    static const int slots = [] {
        const char* e = std::getenv("FLM_MINICPM_V_BATCH");
        const int v = (e != nullptr && *e) ? std::atoi(e) : 1;
        return v < 1 ? 1 : v;
    }();
    return slots;
}

int vision_ahead_depth() {
    static const int depth = [] {
        const char* e = std::getenv("FLM_MINICPM_V_VISION_AHEAD");
        const int v = (e != nullptr && *e) ? std::atoi(e) : 0;
        return v <= 1 ? 0 : v;
    }();
    return depth;
}

int sample_threads(int slots) {
    static const int asked = [] {
        const char* e = std::getenv("FLM_MINICPM_V_BATCH_SAMPLE_THREADS");
        return (e != nullptr && *e) ? std::atoi(e) : 0;
    }();
    const int want = asked > 0 ? asked : slots;
    return std::max(1, std::min({want, slots, 8}));
}

// ---------------------------------------------------------------- row_pool

namespace {
unsigned read_csr() {
#if defined(__x86_64__) || defined(_M_X64)
    return _mm_getcsr();
#else
    return 0;
#endif
}
void write_csr(unsigned v) {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_setcsr(v);
#else
    (void)v;
#endif
}
}  // namespace

row_pool::row_pool(int helpers) {
    csr_ = read_csr();
    for (int i = 0; i < helpers; i++) this->threads_.emplace_back([this] { this->work(); });
}

row_pool::~row_pool() {
    {
        std::lock_guard<std::mutex> lock(this->mutex_);
        this->stop_ = true;
    }
    this->start_cv_.notify_all();
    for (auto& t : this->threads_) t.join();
}

void row_pool::take_rows() {
    for (int i = this->next_.fetch_add(1); i < this->n_; i = this->next_.fetch_add(1)) (*this->fn_)(i);
}

void row_pool::work() {
    write_csr(this->csr_);
    unsigned seen = 0;
    while (true) {
        {
            std::unique_lock<std::mutex> lock(this->mutex_);
            this->start_cv_.wait(lock, [&] { return this->stop_ || this->generation_ != seen; });
            if (this->stop_) return;
            seen = this->generation_;
        }
        this->take_rows();
        {
            std::lock_guard<std::mutex> lock(this->mutex_);
            this->busy_--;
        }
        this->done_cv_.notify_one();
    }
}

void row_pool::run(int n, const std::function<void(int)>& fn) {
    if (n <= 1 || this->threads_.empty()) {
        for (int i = 0; i < n; i++) fn(i);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(this->mutex_);
        this->fn_ = &fn;
        this->n_ = n;
        this->next_.store(0);
        this->busy_ = (int)this->threads_.size();
        this->generation_++;
    }
    this->start_cv_.notify_all();
    this->take_rows();
    std::unique_lock<std::mutex> lock(this->mutex_);
    this->done_cv_.wait(lock, [this] { return this->busy_ == 0; });
    this->fn_ = nullptr;
}

bool job::wait_admitted() {
    std::unique_lock<std::mutex> lock(this->mutex);
    this->cv.wait(lock, [this] { return this->admitted || this->done; });
    return this->admitted;
}

bool job::take(std::vector<int>& into) {
    std::unique_lock<std::mutex> lock(this->mutex);
    this->cv.wait(lock, [this] { return !this->out.empty() || this->done; });
    into.insert(into.end(), this->out.begin(), this->out.end());
    this->out.clear();
    return !(this->done && into.empty());
}

// ---------------------------------------------------------------- engine_view

engine_view::engine_view(causal_lm* engine, int serial_vocab) : engine_(engine), vocab_(serial_vocab) {
    const auto found = find_batch_api(engine);
    api_ = found.first;
    handle_ = found.second;
    if (api_ != nullptr) {
        if (api_->struct_size < offsetof(flm_batch_api, vision_ahead) || api_->version < 1) {
            header_print("WARNING", "the engine's batch table is too old, driving it as one slot");
            api_ = nullptr;
        } else {
            vocab_ = api_->vocab_size(handle_);
        }
    }
}

int engine_view::max_slots() const {
    return api_ != nullptr ? api_->max_slots(handle_) : 1;
}

void engine_view::select(int slot) {
    if (api_ == nullptr) return;
    if (api_->select_slot(handle_, slot) != 0) {
        throw std::runtime_error(std::string("select_slot failed: ") + api_->last_error(handle_));
    }
}

const bf16* engine_view::step(const std::vector<int>& slots, const std::vector<int>& ids) {
    if (api_ == nullptr) {
        if (slots.size() != 1) throw std::logic_error("one slot only without the engine's batch table");
        this->serial_logits_ = this->engine_->forward(ids[0]);
        return this->serial_logits_.data();
    }
    const uint16_t* rows = nullptr;
    if (api_->decode_step(handle_, (int)slots.size(), slots.data(), ids.data(), &rows) != 0 || rows == nullptr) {
        throw std::runtime_error(std::string("decode_step failed: ") + api_->last_error(handle_));
    }
    return reinterpret_cast<const bf16*>(rows);
}

int engine_view::length(int slot) {
    if (api_ == nullptr) return this->engine_->get_current_context_length();
    return api_->slot_length(handle_, slot);
}

bool engine_view::has_vision_ahead() const {
    return api_ != nullptr && api_->version >= 2 && api_->struct_size >= sizeof(flm_batch_api) &&
           api_->vision_ahead != nullptr && api_->vision_drop != nullptr;
}

bool engine_view::vision_ahead(const void* payload, int keep) {
    if (api_->vision_ahead(handle_, payload, keep) == 0) return true;
    header_print("WARNING", "vision ahead failed (the request encodes its pictures in its own prefill): " << api_->last_error(handle_));
    return false;
}

void engine_view::vision_drop(const void* payload) {
    api_->vision_drop(handle_, payload);
}

void engine_view::clear(int slot) {
    if (api_ == nullptr) {
        this->engine_->clear_context();
        return;
    }
    if (api_->slot_clear(handle_, slot) != 0) {
        throw std::runtime_error(std::string("slot_clear failed: ") + api_->last_error(handle_));
    }
}

// ---------------------------------------------------------------- batcher

batcher::batcher(MiniCPM_V_Q80& model, int slots, std::function<void()> on_open, std::function<void(bool)> on_close)
    : model_(model), engine_(model.lm_engine, model.sampler->in_features), on_open_(std::move(on_open)), on_close_(std::move(on_close)) {
    this->slots_ = std::max(1, std::min(slots, this->engine_.max_slots()));
    this->decode_cap_ = model.decode_cap();
    this->max_len_ = model.MAX_L;
    this->slot_.resize((size_t)this->slots_);
    {
        // decode()'s run_time_decoder, read once: the tokenizer keeps its results in itself, so it cannot be
        // shared by threads, and the request threads turn tokens into text at the same time
        auto host = this->lock_host();
        const int vocab = model.sampler->in_features;
        this->text_.resize((size_t)vocab);
        this->has_text_.assign((size_t)vocab, false);
        for (int id = 0; id < vocab; id++) {
            try {
                this->text_[(size_t)id] = model.tokenizer->run_time_decoder(id);
                this->has_text_[(size_t)id] = true;
            } catch (const std::exception&) {
            }
        }
    }
    if (vision_ahead_depth() > 1) {
        if (this->engine_.has_vision_ahead()) {
            this->ahead_ = vision_ahead_depth();
            header_print("FLM", "FLM_MINICPM_V_VISION_AHEAD: " << this->ahead_ << " jobs' pictures per vision group");
        } else {
            header_print("WARNING", "FLM_MINICPM_V_VISION_AHEAD: the engine cannot encode pictures ahead; off");
        }
    }
    const int samplers = sample_threads(this->slots_);
    header_print("FLM", "FLM_MINICPM_V_BATCH: " << this->slots_ << " slot(s)"
                        << (this->engine_.serial() ? " (the engine has no batch table: one slot, today's calls)" : "")
                        << ", " << samplers << " sampling thread(s)");
    this->thread_ = std::thread([this, samplers] {
        // made on the NPU thread, so the helpers start with its floating-point control word
        if (samplers > 1) this->sample_pool_ = std::make_unique<row_pool>(samplers - 1);
        this->loop();
        this->sample_pool_.reset();
    });
}

batcher::~batcher() {
    {
        std::lock_guard<std::mutex> lock(this->queue_mutex_);
        this->stop_ = true;
    }
    this->queue_cv_.notify_all();
    if (this->thread_.joinable()) this->thread_.join();
}

bool batcher::text(int id, std::string& out) const {
    if (id < 0 || (size_t)id >= this->text_.size() || !this->has_text_[(size_t)id]) return false;
    out = this->text_[(size_t)id];
    return true;
}

void batcher::submit(std::shared_ptr<job> j) {
    j->t_submit = clock_type::now();
    {
        std::lock_guard<std::mutex> lock(this->queue_mutex_);
        this->queue_.push_back(std::move(j));
    }
    this->queue_cv_.notify_all();
}

batcher::stats_t batcher::stats() const {
    std::lock_guard<std::mutex> lock(this->queue_mutex_);
    return this->stats_;
}

bool batcher::poisoned() const {
    return this->model_.backend_ && this->model_.backend_->poisoned();
}

void batcher::loop() {
    std::vector<std::shared_ptr<job>> finished;
    while (true) {
        std::shared_ptr<job> next;
        {
            std::unique_lock<std::mutex> lock(this->queue_mutex_);
            this->queue_cv_.wait(lock, [this] { return this->stop_ || !this->queue_.empty() || this->active_ > 0; });
            if (this->stop_) break;
            // admit first: a free slot and a waiting job run that job's prefill before the next step
            if (this->active_ < this->slots_ && !this->queue_.empty()) {
                next = std::move(this->queue_.front());
                this->queue_.pop_front();
            }
        }
        if (next) {
            if (!this->open_) this->open();
            this->admit(std::move(next), finished);
        } else {
            this->step(finished);
        }
        bool idle = false;
        {
            std::lock_guard<std::mutex> lock(this->queue_mutex_);
            idle = this->active_ == 0 && this->queue_.empty();
        }
        // the engine is left as the serial path expects it before anyone learns their request is over: the
        // request thread's return ends the lease that keeps exclusive turns away
        if (idle && this->open_) this->close();
        for (auto& j : finished) {
            {
                std::lock_guard<std::mutex> lock(j->mutex);
                j->done = true;
            }
            j->cv.notify_all();
        }
        finished.clear();
    }
    // shutdown: every request still here ends with an error
    std::deque<std::shared_ptr<job>> left;
    {
        std::lock_guard<std::mutex> lock(this->queue_mutex_);
        left.swap(this->queue_);
    }
    for (auto& s : this->slot_) {
        if (s.j) left.push_back(s.j);
        s = slot_t{};
    }
    if (this->ahead_ > 0) this->engine_.vision_drop(nullptr);
    for (auto& j : left) {
        this->fail_job(*j, 503, false, "The model was unloaded");
        {
            std::lock_guard<std::mutex> lock(j->mutex);
            j->done = true;
        }
        j->cv.notify_all();
    }
}

void batcher::open() {
    auto host = this->lock_host();
    if (this->on_open_) this->on_open_();
    // the serial conversation lives in slot 0: drop it, as a prompt that matches nothing of it would
    if (!this->poisoned()) {
        this->model_.clear_context();
        for (int s = 0; s < this->slots_; s++) this->engine_.clear(s);
    }
    this->session_stats_ = stats_t{};
    this->session_stats_.sessions = 1;
    this->open_ = true;
}

void batcher::close() {
    if (this->ahead_ > 0) this->engine_.vision_drop(nullptr);
    bool cleared = false;
    if (!this->poisoned()) {
        try {
            for (int s = 0; s < this->slots_; s++) this->engine_.clear(s);
            this->engine_.select(0);
            cleared = true;
        } catch (const std::exception& e) {
            header_print("ERROR", "batch session close: " << e.what());
        }
    }
    const stats_t& s = this->session_stats_;
    header_print("FLM", "batch session: " << s.shots << " shot(s), " << s.steps << " decode step(s), mean active slots "
                        << s.mean_active());
    if (this->ahead_ > 0) {
        header_print("FLM", "batch session: vision ahead " << this->ahead_done_ << " job(s), " << this->ahead_failed_ << " failed");
        this->ahead_done_ = 0;
        this->ahead_failed_ = 0;
    }
    {
        std::lock_guard<std::mutex> lock(this->queue_mutex_);
        this->stats_.shots += s.shots;
        this->stats_.steps += s.steps;
        this->stats_.slot_steps += s.slot_steps;
        this->stats_.sessions += s.sessions;
    }
    this->open_ = false;
    if (this->on_close_) {
        auto host = this->lock_host();
        this->on_close_(cleared);
    }
}

void batcher::fail_job(job& j, int code, bool session_cleared, const std::string& message) {
    std::lock_guard<std::mutex> lock(j.mutex);
    j.error_code = code;
    j.error_session_cleared = session_cleared;
    j.error_message = message;
    j.reason = ERROR_DETECTED;
    if (!j.admitted) j.prefill_failed = true;
    j.t_done = clock_type::now();
}

buffer<bf16> batcher::prefill(job& j) {
    // _chunked_insert's chunk plan, on the selected slot
    causal_lm* engine = this->model_.lm_engine;
    flm::backend::ModelBackend* backend = this->model_.backend_.get();
    std::vector<int>& tokens = j.tokens;
    void* payload = j.has_payload ? static_cast<void*>(&j.payload) : nullptr;
    buffer<bf16> y;
    int max_prefill_len = j.max_prefill_len;
    if (max_prefill_len > 0) {
        max_prefill_len = 1 << static_cast<int>(std::ceil(std::log2(max_prefill_len)));
    }
    if (max_prefill_len < 512) {
        if (j.is_cancelled()) return y;
        return engine->prefill(tokens, payload);
    }
    if (j.first_len_run > 0) {
        const int widened = 1 << static_cast<int>(std::ceil(std::log2(j.first_len_run)));
        if (widened > max_prefill_len) max_prefill_len = widened;
    }
    const bool aligned = payload == nullptr && backend != nullptr && backend->aligns_prefill_chunks();
    const int lead = aligned ? engine->get_current_context_length() % max_prefill_len : 0;
    const int chunks = (lead + (int)tokens.size() + max_prefill_len - 1) / max_prefill_len;
    if (chunks > 1 && backend != nullptr) backend->expect_prefill(tokens);
    for (int i = 0; i < chunks; i++) {
        const int start = std::max(0, i * max_prefill_len - lead);
        const int end = std::min((int)tokens.size(), (i + 1) * max_prefill_len - lead);
        std::vector<int> chunk_tokens(tokens.begin() + start, tokens.begin() + end);
        if (j.is_cancelled()) return buffer<bf16>();
        if (i + 1 < chunks && backend != nullptr) backend->skip_next_logits();
        buffer<bf16> chunk_y = engine->prefill(chunk_tokens, (i == 0) ? payload : nullptr);
        if (i == chunks - 1) y = std::move(chunk_y);
    }
    return y;
}

int batcher::sample(job& j, const bf16* row) {
    buffer<bf16> logits(const_cast<bf16*>(row), (size_t)this->engine_.vocab());
    if (logits.size() < (size_t)j.sampler.in_features) {
        throw std::runtime_error("Backend returned fewer logits than the frontend vocabulary");
    }
    return j.sampler.sample(logits, nullptr, nullptr);
}

void batcher::encode_ahead() {
    std::vector<std::shared_ptr<job>> picks;
    {
        std::lock_guard<std::mutex> lock(this->queue_mutex_);
        for (const auto& q : this->queue_) {
            if ((int)picks.size() >= this->ahead_ - 1) break;
            if (q->has_payload && !q->vision_ahead) picks.push_back(q);
        }
    }
    for (auto& q : picks) {
        if (q->abandoned.load() || q->is_cancelled()) continue;
        if (!this->engine_.vision_ahead(&q->payload, this->ahead_)) {
            this->ahead_failed_++;
            return;
        }
        this->ahead_done_++;
        std::lock_guard<std::mutex> lock(this->queue_mutex_);
        q->vision_ahead = true;
    }
}

void batcher::admit(std::shared_ptr<job> j, std::vector<std::shared_ptr<job>>& finished) {
    struct ahead_guard {
        batcher& b;
        job& j;
        ~ahead_guard() {
            if (j.vision_ahead) b.engine_.vision_drop(&j.payload);
        }
    } drop_ahead{*this, *j};
    if (this->poisoned()) {
        this->fail_job(*j, 500, true, "Inference failed; unload/reload is required because the model is poisoned");
        finished.push_back(j);
        return;
    }
    if (j->is_cancelled()) {
        {
            std::lock_guard<std::mutex> lock(j->mutex);
            j->reason = CANCEL_DETECTED;
            j->prefill_failed = true;
        }
        finished.push_back(j);
        return;
    }
    int index = 0;
    while (this->slot_[(size_t)index].j) index++;
    slot_t& s = this->slot_[(size_t)index];
    s = slot_t{};
    s.j = j;
    {
        std::lock_guard<std::mutex> lock(this->queue_mutex_);
        this->active_++;
    }
    this->session_stats_.shots++;
    const auto t0 = clock_type::now();
    j->t_admit = t0;
    j->slot = index;

    int first = -1;
    try {
        this->engine_.select(index);
        if (j->fault == "throw") {
            throw std::runtime_error("FLM_TEST_PREFILL_FAULT: injected prefill failure");
        }
        if (j->fault == "false") {
            // _chunked_insert's refusal: insert() returns false, the slot holds nothing
            this->fail_job(*j, 500, false, "FLM_TEST_PREFILL_FAULT: injected prefill refusal");
            this->release(s, finished);
            return;
        }
        if (this->ahead_ > 1 && j->has_payload && !j->vision_ahead) this->encode_ahead();
        buffer<bf16> y = this->prefill(*j);
        if (y.size() == 0 || j->is_cancelled()) {
            {
                std::lock_guard<std::mutex> lock(j->mutex);
                j->reason = CANCEL_DETECTED;
                j->prefill_failed = true;
            }
            this->engine_.clear(index);
            this->release(s, finished);
            return;
        }
        // _shared_insert always samples the prompt's last logits, also when decode() throws it away for the
        // think prefix: the sample still enters the penalty window
        first = this->sample(*j, y.data());
    } catch (const std::exception& e) {
        header_print("ERROR", "batch prefill failed: " << e.what());
        const bool poisoned = this->poisoned();
        this->fail_job(*j, 500, true, poisoned
            ? "Inference failed; unload/reload is required because the model is poisoned"
            : "Inference failed; the current conversation was cleared");
        if (!poisoned) {
            try { this->engine_.clear(index); } catch (...) {}
        }
        this->release(s, finished);
        return;
    }
    const auto t1 = clock_type::now();
    s.total = (uint32_t)j->tokens.size();
    s.t_decode = t1;
    {
        std::lock_guard<std::mutex> lock(j->mutex);
        j->admitted = true;
        j->prefill_ns = ns_between(t0, t1);
        j->context_tokens = (int)s.total;
        if (j->echo_think) {
            for (int id : j->think_prefix) j->out.push_back(id);
        }
    }
    j->cv.notify_all();

    // decode()'s start
    if (s.total + j->think_prefix.size() >= this->decode_cap_) {
        header_print("WARNING", "Max length reached, stopping generation...");
        this->finish(s, MAX_LENGTH_REACHED, finished);
        return;
    }
    if (!j->think_prefix.empty()) {
        s.thinking = true;
        s.think_fed = 0;
        s.next = j->think_prefix[0];
        return;
    }
    this->take_token(s, first, finished);
}

void batcher::step(std::vector<std::shared_ptr<job>>& finished) {
    std::vector<int> slots, ids;
    for (int i = 0; i < this->slots_; i++) {
        if (this->slot_[(size_t)i].j) {
            slots.push_back(i);
            ids.push_back(this->slot_[(size_t)i].next);
        }
    }
    if (slots.empty()) return;
    const bf16* rows = nullptr;
    try {
        rows = this->engine_.step(slots, ids);
    } catch (const std::exception& e) {
        header_print("ERROR", "batch decode step failed: " << e.what());
        // the step's slots are lost: every request in it ends, as one failing serial request does
        for (int i : slots) this->fail(this->slot_[(size_t)i], finished);
        return;
    }
    this->session_stats_.steps++;
    this->session_stats_.slot_steps += (long long)slots.size();
    const size_t vocab = (size_t)this->engine_.vocab();
    // which rows sample this step (a slot still feeding its think prefix does not); each row uses its own job's Sampler
    std::vector<int> to_sample;
    for (size_t r = 0; r < slots.size(); r++) {
        const slot_t& s = this->slot_[(size_t)slots[r]];
        if (!s.thinking || s.think_fed + 1 >= s.j->think_prefix.size()) to_sample.push_back((int)r);
    }
    std::vector<int> token(slots.size(), -1);
    std::vector<std::string> error(slots.size());
    const std::function<void(int)> sample_row = [&](int k) {
        const size_t r = (size_t)to_sample[(size_t)k];
        try {
            token[r] = this->sample(*this->slot_[(size_t)slots[r]].j, rows + r * vocab);
        } catch (const std::exception& e) {
            error[r] = e.what();
            if (error[r].empty()) error[r] = "unknown error";
        } catch (...) {
            error[r] = "unknown error";
        }
    };
    if (this->sample_pool_) {
        this->sample_pool_->run((int)to_sample.size(), sample_row);
    } else {
        for (int k = 0; k < (int)to_sample.size(); k++) sample_row(k);
    }
    for (size_t r = 0; r < slots.size(); r++) {
        slot_t& s = this->slot_[(size_t)slots[r]];
        s.total++;
        job& j = *s.j;
        if (s.thinking) {
            s.think_fed++;
            if (s.think_fed < j.think_prefix.size()) {
                s.next = j.think_prefix[s.think_fed];
                continue;
            }
            s.thinking = false;
        }
        if (!error[r].empty()) {
            header_print("ERROR", "batch sample failed: " << error[r]);
            this->fail(s, finished);
            continue;
        }
        this->take_token(s, token[r], finished);
    }
}

bool batcher::take_token(slot_t& s, int token, std::vector<std::shared_ptr<job>>& finished) {
    job& j = *s.j;
    int generated = 0;
    {
        std::lock_guard<std::mutex> lock(j.mutex);
        if (this->model_.is_normal_token(token)) j.out.push_back(token);
        j.generated_tokens++;
        generated = j.generated_tokens;
        if (j.t_first == clock_type::time_point{}) j.t_first = clock_type::now();
    }
    j.cv.notify_all();
    // decode()'s stop checks, in its order. The EOS itself is not fed: the slot is emptied anyway. It is counted where
    // decode() would feed it, so the reported context length is the serial one.
    if (this->model_.is_eos(token)) {
        flm::backend::ModelBackend* backend = this->model_.backend_.get();
        if (this->model_.forward_on_eos && (backend == nullptr || backend->forwards_past_eos()) && s.total < this->decode_cap_) {
            s.total++;
        }
        this->finish(s, EOT_DETECTED, finished);
        return false;
    }
    if (j.length_limit > 0 && generated >= j.length_limit) {
        this->finish(s, MAX_LENGTH_REACHED, finished);
        return false;
    }
    if (s.total >= this->decode_cap_) {
        header_print("WARNING", "Max length reached, stopping generation...");
        this->finish(s, MAX_LENGTH_REACHED, finished);
        return false;
    }
    if (j.is_cancelled()) {
        this->finish(s, CANCEL_DETECTED, finished);
        return false;
    }
    s.next = token;
    return true;
}

void batcher::release(slot_t& s, std::vector<std::shared_ptr<job>>& finished) {
    finished.push_back(s.j);
    s = slot_t{};
    std::lock_guard<std::mutex> lock(this->queue_mutex_);
    this->active_--;
}

void batcher::finish(slot_t& s, stop_reason_t reason, std::vector<std::shared_ptr<job>>& finished) {
    job& j = *s.j;
    const int index = j.slot;
    try {
        this->engine_.clear(index);
    } catch (const std::exception& e) {
        header_print("ERROR", "batch slot clear failed: " << e.what());
    }
    {
        std::lock_guard<std::mutex> lock(j.mutex);
        j.reason = reason;
        j.context_tokens = (int)s.total;
        j.t_done = clock_type::now();
        j.decode_ns = ns_between(s.t_decode, j.t_done);
    }
    this->release(s, finished);
}

void batcher::fail(slot_t& s, std::vector<std::shared_ptr<job>>& finished) {
    const bool poisoned = this->poisoned();
    if (!poisoned) {
        try { this->engine_.clear(s.j->slot); } catch (...) {}
    }
    this->fail_job(*s.j, 500, true, poisoned
        ? "Inference failed; unload/reload is required because the model is poisoned"
        : "Inference failed; the current conversation was cleared");
    this->release(s, finished);
}

}  // namespace minicpm_v_q80_batch
