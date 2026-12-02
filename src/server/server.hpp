/*!
 *  Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file server.hpp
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
#include "wstream_buf.hpp"
#include "program_args.hpp"
#include "streaming_ostream.hpp"
#include "model_downloader.hpp"
#include "multipart.hpp"
#include "http_guard.hpp"
#include "accelerator_queue.hpp"
#include "error_model.hpp"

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
    void set_request_timeout(std::chrono::seconds timeout) { request_timeout_ = timeout; }
    void set_io_threads(size_t num_threads) { io_thread_count_ = num_threads; }
    void set_npu_queue_length(size_t q_len) { npu_request_coordinator_.set_capacity(q_len); }
    void set_chat_classifier(std::function<AcceleratorRequestCoordinator::Target(const json&)> classify) {
        classify_chat_ = std::move(classify);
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
                       tcp::socket& socket,
                       std::shared_ptr<HttpSession> session);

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
    ///@brief acceptor
    tcp::acceptor acceptor;
    ///@brief routes
    std::map<std::string, RequestHandler> routes;
    ///@brief running
    bool running;
    ///@brief port
    int port;
    bool cors;
    /// Origin/Host checks and CORS headers for every response (see http_guard.hpp).
    flm::http_guard::OriginPolicy origin_policy_;

    // Concurrency configuration
    size_t max_connections_ = 10;
    std::chrono::seconds request_timeout_ = std::chrono::seconds(600); // 5 minutes
    size_t io_thread_count_ = 5;
    std::size_t max_body_size_bytes_ = 256ull * 1024 * 1024; // 256 MB default

    // Request tracking
    mutable std::mutex active_requests_mutex_;
    mutable std::unordered_map<std::string, std::shared_ptr<CancellationToken>> active_requests_;
    
    // Connection tracking
    std::atomic<size_t> active_connections_{0};
    std::vector<std::thread> io_threads_;
    AcceleratorRequestCoordinator npu_request_coordinator_;
    std::function<AcceleratorRequestCoordinator::Target(const json&)> classify_chat_;
    // Friend declaration for HttpSession to access private members
    friend class HttpSession;
};

///@brief HttpSession class for handling individual connections
class HttpSession : public std::enable_shared_from_this<HttpSession> {
public:
    HttpSession(tcp::socket socket, WebServer& server);
    ~HttpSession();
    void start(bool cors);
    void write_streaming_response(const json& data, bool is_final);
    void abort_open_stream(flm::error_model::Protocol proto, const flm::error_model::ErrorValue& err);
    void close_connection();
    void write_response_from_callback();
    void set_cancellation_token(std::shared_ptr<CancellationToken> token);
    // The Chat route consumes the same body and target that were used at admission.
    struct ChatRequest {
        json body;
        AcceleratorRequestCoordinator::Target target = AcceleratorRequestCoordinator::Target::exclusive;
    } chat_request;
    bool is_streaming() const noexcept { return is_streaming_.load(); }
    bool stream_finished() const noexcept { return stream_finished_.load(); }
    bool try_begin_response() noexcept { return !is_streaming_.load() && !response_started_.exchange(true); }
private:
    void read_request(bool cors);
    void handle_request(bool cors);
    void write_response();
    void prepare_response_headers(http::response_header<>& headers, bool preflight = false);
    void send_chunk_data(const json& data, bool is_final);
    void start_client_disconnect_monitor(std::shared_ptr<CancellationToken> token);
    /// Give this connection's slot back to the server's connection limit, exactly once.
    void release_connection();
    
    ///@brief socket
    tcp::socket socket_;
    ///@brief buffer
    beast::flat_buffer buffer_;
    ///@brief request
    http::request<http::string_body> req_;
    ///@brief response
    http::response<http::string_body> res_;
    ///@brief server
    WebServer& server_;
    ///@brief is streaming
    std::atomic<bool> is_streaming_{false};
    ///@brief whether streaming has already terminated (0-length chunk sent or write failed)
    std::atomic<bool> stream_finished_{false};
    ///@brief whether a non-streaming response has already been claimed for writing
    std::atomic<bool> response_started_{false};
    ///@brief stream buffer
    std::shared_ptr<streaming_buf> stream_buf_;
    std::shared_ptr<CancellationToken> cancellation_token_;
    ///@brief whether this session's slot in active_connections_ was already released
    std::atomic<bool> connection_released_{false};
};

// Forward declarations
class model_list;

///@brief create lm server
///@param models the model list
///@param downloader the downloader
///@param default_tag the default tag
///@param port the port to listen on, default is 52625, same with the ollama server
///@return the server
std::unique_ptr<WebServer> create_lm_server(model_list& models, ModelDownloader& downloader, program_args_t& args,
                                            flm_rt::device* npu_device);

