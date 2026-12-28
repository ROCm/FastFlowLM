/// \file minicpm_v_q80_batch.hpp
/// \brief Parallel shots for MiniCPM_V_Q80 (FLM_MINICPM_V_BATCH=B, default 1 = off; `flm serve minicpm-v-4.7-q80` sets 8): several requests decode together,
///        one engine slot each, driven by one NPU thread
/// \note The request thread prepares its prompt (MiniCPM_V_Q80::batch_prepare) and hands a job to the batcher. The
///       batcher's one thread runs "admit first": while a slot is free and a job waits, it runs that job's vision +
///       prefill as one block; otherwise one decode step for every active slot. Notes: Plans
///       minicpm_v_4_7_q80_speedup/tasks/S5c/NOTES.md.
#pragma once
#include "AutoModel/automodel.hpp"
#include "flm_batch_api.h"
#include "models/minicpm_v_4_7_q80/flm/aie2p/minicpm_v_4_7_q80_npu.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class MiniCPM_V_Q80;

namespace minicpm_v_q80_batch {

/// \brief FLM_MINICPM_V_BATCH: slots asked for; 1 (the default) or less keeps today's one-request-at-a-time path
int requested_slots();

/// \brief FLM_MINICPM_V_VISION_AHEAD=k: a prefill whose pictures were not encoded yet first encodes the pictures of up to k - 1
///        waiting jobs too, so the NPU stays on the vision design for the whole group. 0 or 1 (the default): off.
int vision_ahead_depth();

/// \brief One request in the batch
struct job {
    // ---- written by the request thread before submit(), read-only afterwards ----
    std::vector<int> tokens;        ///< the prompt as prefilled (without the held-back generation-prompt tail)
    minicpm_v_q80_image_payload_t payload{};
    bool has_payload = false;
    int first_len_run = 0;          ///< as insert() passes it: the end of the pictures' placeholders
    int max_prefill_len = 0;
    int views = 0;
    std::vector<int> think_prefix;  ///< the held-back tail decode() feeds before the answer
    bool echo_think = false;        ///< thinking on: decode() writes the think prefix to the output
    int length_limit = 0;
    Sampler sampler;                ///< the request's own sampler: the model's after this request's settings
    std::string fault;              ///< FLM_TEST_PREFILL_FAULT matched this prompt: "throw" or "false"
    std::function<bool()> is_cancelled = [] { return false; };
    std::atomic<bool> abandoned{false};  ///< the request thread stopped reading (its handler is unwinding)

    // ---- written by the NPU thread under `mutex` ----
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<int> out;            ///< tokens whose text reaches the output, in order
    bool admitted = false;          ///< prefill done, decode started
    bool done = false;
    bool prefill_failed = false;    ///< ended before decode started (an error, or cancelled in prefill)
    stop_reason_t reason = EOT_DETECTED;
    int error_code = 0;             ///< 0: no error; else the HTTP status of error_message
    bool error_session_cleared = false;
    std::string error_message;
    int generated_tokens = 0;
    int context_tokens = 0;
    uint64_t prefill_ns = 0;
    uint64_t decode_ns = 0;
    int slot = -1;
    std::chrono::steady_clock::time_point t_submit, t_admit, t_first, t_done;

    // ---- NPU thread only (set under the batcher's queue lock) ----
    bool vision_ahead = false;      ///< the engine may hold this job's vision rows (vision_drop forgets them)

    /// \brief request thread: wait until prefill is done; false if the job ended first
    bool wait_admitted();
    /// \brief request thread: move the new output tokens to `into`; false once the job is done and all are taken
    bool take(std::vector<int>& into);
};

/// \brief what the batcher needs from the engine: flm_batch_api, or today's engine seen as one slot
class engine_view {
public:
    /// \param serial_vocab the logits row length when the engine has no batch table (the frontend vocabulary)
    engine_view(causal_lm* engine, int serial_vocab);
    int max_slots() const;
    int vocab() const { return vocab_; }
    void select(int slot);
    /// \brief one decode step; returns n rows of logits (engine memory until the next call)
    const bf16* step(const std::vector<int>& slots, const std::vector<int>& ids);
    int length(int slot);
    void clear(int slot);
    bool serial() const { return api_ == nullptr; }
    /// \brief the engine's table has vision_ahead / vision_drop
    bool has_vision_ahead() const;
    /// \brief false if the engine kept nothing (the job's prefill then encodes its pictures itself)
    bool vision_ahead(const void* payload, int keep);
    /// \brief payload nullptr: forget everything
    void vision_drop(const void* payload);

private:
    causal_lm* engine_;
    const flm_batch_api* api_ = nullptr;
    void* handle_ = nullptr;
    int vocab_ = 0;
    buffer<bf16> serial_logits_;
};

/// \brief FLM_MINICPM_V_BATCH_SAMPLE_THREADS: threads that sample a decode step's rows (default: one per slot, at most 8;
///        1 = all rows on the NPU thread, as before). Each row has its own job and Sampler, so the tokens do not depend on it.
int sample_threads(int slots);

/// \brief runs fn(0..n-1) on the calling thread and up to `helpers` waiting threads; returns when every call is done
class row_pool {
public:
    explicit row_pool(int helpers);
    ~row_pool();
    row_pool(const row_pool&) = delete;
    row_pool& operator=(const row_pool&) = delete;
    void run(int n, const std::function<void(int)>& fn);

private:
    void work();
    void take_rows();
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable start_cv_, done_cv_;
    const std::function<void(int)>* fn_ = nullptr;
    int n_ = 0;
    std::atomic<int> next_{0};
    int busy_ = 0;
    unsigned generation_ = 0;
    unsigned csr_ = 0;
    bool stop_ = false;
};

/// \brief one per loaded MiniCPM_V_Q80 with FLM_MINICPM_V_BATCH >= 2; owns the NPU thread
class batcher {
public:
    /// \param on_open called on the NPU thread when a batch session starts (the server drops its prompt cache)
    /// \param on_close optional callback run under the host lock after close() attempts to clear every slot
    batcher(MiniCPM_V_Q80& model, int slots, std::function<void()> on_open, std::function<void(bool cleared)> on_close = nullptr);
    ~batcher();
    batcher(const batcher&) = delete;
    batcher& operator=(const batcher&) = delete;

    int slots() const { return slots_; }
    /// \brief the lock for everything a request does with the model before submit(): its settings, the template,
    ///        the tokenizer, frame preparation. The NPU thread takes it only to open a session.
    std::unique_lock<std::mutex> lock_host() { return std::unique_lock<std::mutex>(host_mutex_); }
    /// \brief the text a token adds to the output (decode()'s run_time_decoder); false if it has none it can give
    bool text(int id, std::string& out) const;
    /// \brief hand a prepared job to the NPU thread
    void submit(std::shared_ptr<job> j);

    struct stats_t {
        long long shots = 0, steps = 0, slot_steps = 0, sessions = 0;
        double mean_active() const { return steps ? (double)slot_steps / (double)steps : 0.0; }
    };
    stats_t stats() const;

private:
    struct slot_t {
        std::shared_ptr<job> j;
        int next = -1;          ///< the token the next step feeds
        size_t think_fed = 0;   ///< think-prefix tokens fed so far
        bool thinking = false;  ///< still feeding the think prefix
        uint32_t total = 0;     ///< tokens in the slot
        std::chrono::steady_clock::time_point t_decode;
    };
    void loop();
    void open();
    void close();
    void admit(std::shared_ptr<job> j, std::vector<std::shared_ptr<job>>& finished);
    /// \brief encode the pictures of up to ahead_ - 1 waiting jobs (in queue order) whose vision is not done yet
    void encode_ahead();
    void step(std::vector<std::shared_ptr<job>>& finished);
    buffer<bf16> prefill(job& j);
    int sample(job& j, const bf16* row);
    /// \brief decode()'s loop body after a sample: output, stop checks; true if the slot goes on
    bool take_token(slot_t& s, int token, std::vector<std::shared_ptr<job>>& finished);
    void finish(slot_t& s, stop_reason_t reason, std::vector<std::shared_ptr<job>>& finished);
    /// \brief empty the slot entry and hand its job to `finished` (notified after the idle check)
    void release(slot_t& s, std::vector<std::shared_ptr<job>>& finished);
    void fail(slot_t& s, std::vector<std::shared_ptr<job>>& finished);
    void fail_job(job& j, int code, bool session_cleared, const std::string& message);
    bool poisoned() const;

    MiniCPM_V_Q80& model_;
    engine_view engine_;
    int slots_ = 1;
    uint32_t decode_cap_ = 0;
    uint32_t max_len_ = 0;
    std::function<void()> on_open_;
    std::function<void(bool)> on_close_;
    std::vector<std::string> text_;
    std::vector<bool> has_text_;
    std::vector<slot_t> slot_;
    int active_ = 0;
    bool open_ = false;
    int ahead_ = 0;             ///< FLM_MINICPM_V_VISION_AHEAD, 0 when off or the engine cannot
    long long ahead_done_ = 0, ahead_failed_ = 0;

    std::mutex host_mutex_;
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<job>> queue_;
    bool stop_ = false;
    stats_t stats_, session_stats_;
    std::unique_ptr<row_pool> sample_pool_;
    std::thread thread_;
};

}  // namespace minicpm_v_q80_batch
