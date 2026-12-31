/*!
 *  Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file http_server.hpp
 * \brief WebServer class and related declarations
 * \author FastFlowLM Team
 * \date 2025-06-24
 *  \version 0.9.24
 */
#pragma once

#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/version.hpp>
#include <boost/beast/http/empty_body.hpp>
#include <boost/asio.hpp>
#include <nlohmann/json.hpp>
#include <string>
#include <memory>
#include <functional>
#include <unordered_map>
#include <map>
#include <mutex>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>
#include <future>
#include <optional>
#include "http_guard.hpp"
#include "error_model.hpp"
#include "accelerator_queue.hpp"

namespace beast = boost::beast;
namespace http = beast::http;
namespace net = boost::asio;
using tcp = net::ip::tcp;
using json = nlohmann::ordered_json;

// Forward declaration
class RestHandler;
class HttpSession;

// Which routes take the NPU queue, route normalization, Origin/Host/CORS policy and required
// fields live in http_guard.hpp so the host tests can build them without Boost or XRT.
using flm::http_guard::requires_npu_access;

/// Routes whose handler reads the raw body itself (System One parses it with Python json
/// semantics and answers 422, not 400, for a body that is not JSON).
inline bool reads_raw_body(const std::string& method, const std::string& path) {
    return method == "POST" && (path == "/v1/systemone" || path == "/v1/decisions");
}

class AcceleratorRequestCompletionGuard final {
public:
    explicit AcceleratorRequestCompletionGuard(std::function<void()> completion)
        : completion_(std::move(completion)) {}
    AcceleratorRequestCompletionGuard(const AcceleratorRequestCompletionGuard&) = delete;
    AcceleratorRequestCompletionGuard& operator=(const AcceleratorRequestCompletionGuard&) = delete;
    AcceleratorRequestCompletionGuard(AcceleratorRequestCompletionGuard&& other) noexcept
        : completion_(std::move(other.completion_)), active_(other.active_) {
        other.active_ = false;
    }
    AcceleratorRequestCompletionGuard& operator=(AcceleratorRequestCompletionGuard&&) = delete;
    ~AcceleratorRequestCompletionGuard() { complete(); }
    void complete() noexcept {
        if (!active_) return;
        active_ = false;
        try { if (completion_) completion_(); } catch (...) {}
    }
private:
    std::function<void()> completion_;
    bool active_ = true;
};

///@brief get current time string, format: hh:mm:ss mm:dd:yyyy
///@return the current time string
std::string get_current_time_string();

// Stream response callback type for handling streaming responses
using StreamCallback = std::function<void(const std::string&)>;

// Cancellation token for request cancellation
struct CancellationToken {
    std::atomic<bool> is_cancelled;
    std::atomic<bool> is_completed;
    std::weak_ptr<HttpSession> session;

    CancellationToken(std::shared_ptr<HttpSession> s) : is_cancelled(false), is_completed(false), session(s) {}

    void cancel() {
        is_cancelled.store(true);
    }
    void complete() {
        is_completed.store(true);
    }
    bool cancelled() const {
        return is_cancelled.load();
    }
    bool completed() const {
        return is_completed.load();
    }
};

// Request handler callback type
using RequestHandler = std::function<void(
    const http::request<http::string_body>& req,
    std::function<void(const json&)> send_response,
    std::function<void(const json&, bool)> send_streaming_response,  // data, is_final
    std::shared_ptr<HttpSession> session,  // for streaming support
    std::shared_ptr<CancellationToken> cancellation_token  // for cancellation support
)>;


void brief_print_message_request(nlohmann::json request);

class WebServer {
public:
    WebServer(std::string host, int port, bool cors);
    ~WebServer();

    void start();
    void stop();

    // Configuration methods for concurrency
    void set_max_connections(size_t max_conns) { max_connections_ = max_conns; }
    void set_allow_request_half_close(bool allow) { allow_request_half_close_ = allow; }
    void set_idle_timeout(std::chrono::milliseconds timeout) { idle_timeout_ = timeout; }
    void set_read_timeout(std::chrono::milliseconds timeout) { read_timeout_ = timeout; }
    void set_write_timeout(std::chrono::milliseconds timeout) { write_timeout_ = timeout; }
    /// --max-requests-per-connection: requests one connection may carry; 1 closes after every reply.
    void set_max_requests_per_connection(unsigned count) { max_requests_per_connection_ = count; }
    unsigned short listening_port() const { return port; }
    void set_io_threads(size_t num_threads) { io_thread_count_ = num_threads; }
    void set_npu_queue_length(size_t q_len) { npu_request_coordinator_.set_capacity(q_len); }
    /// The device a chat request (Chat Completions, Messages or Responses) may take on its own.
    /// `backend_field`: whether its protocol has the `backend` field; the other two ignore or refuse it.
    using ChatClassifier = std::function<AcceleratorRequestCoordinator::Target(const json& body, bool backend_field)>;
    void set_chat_classifier(ChatClassifier classify) { classify_chat_ = std::move(classify); }
    /// \brief FLM_MINICPM_V_BATCH: chats that may share the NPU with each other (a batch) get a shared lease and run
    ///        on their own pool of `threads`, which holds `slots` requests at once; the rest keep exclusive turns
    void set_chat_batch(std::function<std::optional<AcceleratorRequestCoordinator::Target>(const json&)> classify,
                        unsigned threads) {
        batch_chat_ = std::move(classify);
        batch_workers_ = std::make_unique<net::thread_pool>(threads);
        npu_request_coordinator_.set_shared_limit(threads);
    }
    struct ChatRequestState {
        /// The request's JSON body. The server parses a JSON body once, before the route runs,
        /// and the route takes it from here with take_request_body().
        json body;
        bool parsed = false;  ///< `body` holds this request's body, ready for the route to take
        AcceleratorRequestCoordinator::Target target = AcceleratorRequestCoordinator::Target::exclusive;
        bool batched = false;  ///< holds a shared lease (set_chat_batch)
        bool auto_routed = false;
        bool preflighted = false;
        std::string route_path;
        std::string routed_rule;
        std::string warning_header;
        std::string effort_param;
        int thinking_budget = 0;
        bool show_local_thinking = true;
        bool wire_stream = false;
        /// An auto request only: run again on an exclusive turn, it replaces the choice made before the wait when
        /// that model is not loaded. Returns the refusal to send when no model is left to choose.
        std::function<std::optional<json>()> choose_again;
    };
    // Prepare a chat request before admission. Invokes `done(early_error, is_async)` either
    // synchronously (is_async=false, returns false) or asynchronously on npu_turn_worker_
    // (is_async=true, returns true) when an exclusive optional decision turn is run.
    using ChatPrepare = std::function<bool(
        ChatRequestState&,
        const std::shared_ptr<CancellationToken>&,
        std::function<void(std::optional<json>, bool)>)>;
    void set_chat_prepare(ChatPrepare prepare) { prepare_chat_ = std::move(prepare); }
    AcceleratorRequestCoordinator::BusyState accelerator_busy_state() const { return npu_request_coordinator_.busy_state(); }
    bool try_acquire_decision_turn() { return npu_request_coordinator_.try_acquire_exclusive(); }
    void release_decision_turn() { npu_request_coordinator_.complete(AcceleratorRequestCoordinator::Target::exclusive); }
    bool post_turn_work(std::function<void()> task) {
        if (!running) return false;
        auto executor = net::prefer(npu_turn_worker_.get_executor(), net::execution::outstanding_work.tracked);
        net::post(executor, [this, task = std::move(task)]() mutable {
            if (!running) return;
            task();
        });
        return true;
    }
    // Maximum accepted HTTP request body size (in bytes)
    void set_max_body_size_bytes(std::size_t bytes) { max_body_size_bytes_ = bytes; }
    /// --cors-origins: comma-separated origins allowed besides the local ones; "*" allows all.
    void set_cors_origins(const std::string& list) { flm::http_guard::set_extra_origins(origin_policy_, list); }
    const flm::http_guard::OriginPolicy& origin_policy() const { return origin_policy_; }
    std::size_t get_max_body_size_bytes() const { return max_body_size_bytes_; }

    void register_handler(const std::string& method, const std::string& path, RequestHandler handler);

    bool handle_request(http::request<http::string_body>& req,
                        http::response<http::string_body>& res,
                        std::shared_ptr<HttpSession> session,
                        const std::shared_ptr<AcceleratorRequestCompletionGuard>& request_use);

    // Request tracking methods
    void register_active_request(const std::string& request_id, std::shared_ptr<CancellationToken> token);
    void unregister_active_request(const std::string& request_id, const std::shared_ptr<CancellationToken>& token);
    bool cancel_request(const std::string& request_id);

    // Statistics
    auto accelerator_status() const { return npu_request_coordinator_.status(); }
    size_t get_active_connections() const { return active_connections_.load(); }
    size_t get_active_requests() const {
        std::lock_guard<std::mutex> lock(active_requests_mutex_);
        return active_requests_.size();
    }

private:
    ///@brief do accept
    void do_accept();
    ///@brief io context
    net::io_context ioc;
    net::strand<net::io_context::executor_type> accept_strand_{ioc.get_executor()};
    net::executor_work_guard<net::io_context::executor_type> io_work_{ioc.get_executor()};
    std::unique_ptr<net::thread_pool> workers_;
    // Synchronous inference must not occupy the workers that admit or reject new requests.
    // Pin NPU/exclusive/decision turns to one thread and GPU turns to another so each device
    // keeps a single warm OpenMP master/team instead of rotating across a multi-thread pool.
    net::thread_pool npu_turn_worker_{1};
    net::thread_pool gpu_turn_worker_{1};
    std::unique_ptr<net::thread_pool> batch_workers_;
    ///@brief acceptor
    tcp::acceptor acceptor;
    ///@brief routes
    std::map<std::string, RequestHandler> routes;
    ///@brief running
    std::atomic<bool> running;
    ///@brief port
    unsigned short port;
    bool cors;
    /// Origin/Host checks and CORS headers for every response (see http_guard.hpp).
    flm::http_guard::OriginPolicy origin_policy_;

    // Concurrency configuration
    size_t max_connections_ = 10;
    bool allow_request_half_close_ = false;
    std::chrono::milliseconds idle_timeout_{5000}, read_timeout_{30000}, write_timeout_{30000};
    unsigned max_requests_per_connection_ = 100;
    size_t io_thread_count_ = 5;
    std::size_t max_body_size_bytes_ = 256ull * 1024 * 1024; // 256 MB default

    // Request tracking
    mutable std::mutex active_requests_mutex_;
    mutable std::unordered_map<std::string, std::shared_ptr<CancellationToken>> active_requests_;

    // Connection tracking
    std::atomic<size_t> active_connections_{0};
    std::mutex sessions_mutex_;
    std::map<HttpSession*, std::weak_ptr<HttpSession>> sessions_;
    std::vector<std::thread> io_threads_;
    AcceleratorRequestCoordinator npu_request_coordinator_;
    ChatClassifier classify_chat_;
    std::function<std::optional<AcceleratorRequestCoordinator::Target>(const json&)> batch_chat_;
    ChatPrepare prepare_chat_;
    // Friend declaration for HttpSession to access private members
    friend class HttpSession;
};

///@brief HttpSession class for handling individual connections
class HttpSession : public std::enable_shared_from_this<HttpSession> {
public:
    HttpSession(tcp::socket socket, WebServer& server, bool admitted = true);
    ~HttpSession();
    void start();
    void write_streaming_response(const json& data, bool is_final);
    void abort_open_stream(flm::error_model::Protocol proto, const flm::error_model::ErrorValue& err);
    void close_connection();
    void write_response_from_callback();
    void set_cancellation_token(std::shared_ptr<CancellationToken> token);
    /// Request-local routing rule header (`x-flm-route`), emitted on HTTP 200 non-preflight /v1 replies only.
    void set_route_header(std::string rule) { route_header_ = std::move(rule); }
    /// Request-local soft-degradation warning header (`x-flm-warning`), sanitized and emitted on HTTP 200 non-preflight /v1 replies only.
    void set_warning_header(std::string warning) {
        std::string clean;
        clean.reserve(std::min<size_t>(warning.size(), 256));
        for (unsigned char ch : warning) {
            if (clean.size() >= 256) break;
            if (ch >= 0x20 && ch <= 0x7E) clean.push_back(static_cast<char>(ch));
            else if (ch == '\t') clean.push_back(' ');
        }
        warning_header_ = std::move(clean);
    }
    using ChatRequest = WebServer::ChatRequestState;
    ChatRequest chat_request;
    bool is_streaming() const noexcept { return is_streaming_.load(); }
    bool try_begin_response() noexcept { return !is_streaming_.load() && !response_started_.exchange(true); }
    /// The current request failed after its reply began: close the connection once the reply ends.
    void close_after_reply() noexcept { keep_alive_.store(false); }
private:
    void read_request();
    /// On the strand: the reply is written, or the last worker released the request.
    void request_part_done();
    bool reusable(unsigned status) const;
    void read_body(bool cors);
    void drain_unread_request();
    void release_slot();
    void on_read(beast::error_code ec, bool cors);
    /// \param between_requests a reused connection awaits its next header: expiry with no byte of it is not logged
    void arm_deadline(std::chrono::milliseconds timeout, bool between_requests = false);
    /// On the strand: no byte of the next request is parsed, buffered or waiting in the socket.
    bool next_request_unstarted();
    void clear_deadline();
    void finish(bool failed);
    void handle_request(bool cors, const std::shared_ptr<AcceleratorRequestCompletionGuard>& request_use);
    void write_response(bool preflight = false);
    void prepare_response_headers(http::response_header<>& headers, bool preflight = false);
    bool write_stream_bytes(std::string bytes, bool last);
    void start_client_disconnect_monitor(std::shared_ptr<CancellationToken> token);
    /// Close the socket and give its slot back to the server, exactly once.
    void release_connection();

    ///@brief socket
    tcp::socket socket_;
    net::strand<net::any_io_executor> strand_;
    net::steady_timer deadline_;
    std::uint64_t operation_ = 0;
    /// A reused socket expired with no next request visible yet. Strand-only.
    bool possibly_idle_expiry_ = false;
    /// A fresh parser for every request; the buffer below keeps bytes of the next one.
    std::optional<http::request_parser<http::string_body>> parser_{std::in_place};
    ///@brief buffer
    beast::flat_buffer buffer_;
    ///@brief request
    http::request<http::string_body> req_;
    ///@brief response
    http::response<http::string_body> res_;
    ///@brief server
    WebServer& server_;
    bool owns_slot_; // only admitted sessions count toward --socket
    ///@brief is streaming
    std::atomic<bool> is_streaming_{false};
    ///@brief whether streaming has already terminated (0-length chunk sent or write failed)
    std::atomic<bool> stream_finished_{false};
    ///@brief whether a non-streaming response has already been claimed for writing
    std::atomic<bool> response_started_{false};
    /// Active request on this socket; accessed on the session strand.
    std::shared_ptr<CancellationToken> cancellation_token_;
    ///@brief whether this session's slot in active_connections_ was already released
    std::atomic<bool> connection_released_{false};
    ///@brief request-local x-flm-route value for routed /v1 success
    std::string route_header_;
    ///@brief request-local x-flm-warning value for Tier-1 soft degradation on routed /v1 success
    std::string warning_header_;
    /// Whether the current request may leave the connection open; only ever cleared while it runs.
    std::atomic<bool> keep_alive_{false};
    unsigned requests_ = 0;  // read on this connection; strand-only, stable while a handler runs
    int pending_ = 0;        // the current request's reply and handler still running; strand-only
};

/// \brief The request's JSON body, taken from the parse the server already made.
/// \note A big body (a chat request carrying an image is megabytes) is parsed once and moved, never
///       copied or parsed again. Parses `req` itself when nothing pre-parsed it: a body that is not
///       application/json, or a route reached without a session, as in the unit tests.
inline json take_request_body(const http::request<http::string_body>& req,
                              const std::shared_ptr<HttpSession>& session) {
    if (session && session->chat_request.parsed) {
        session->chat_request.parsed = false;
        return std::move(session->chat_request.body);
    }
    return json::parse(req.body());
}
