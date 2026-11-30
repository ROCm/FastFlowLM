/*!
 *  Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file http_server.cpp
 * \brief WebServer class and related declarations
 * \author FastFlowLM Team
 * \date 2025-06-24
 *  \version 0.9.24
 */
#include "http_server.hpp"
#include "AutoModel/model_request_error.hpp"
#include "utils/debug_utils.hpp"
#include "utils/json_log.hpp"
#include "utils/log_privacy.hpp"
#include <sstream>
#include <thread>
#include <iostream>
#include <iomanip>
#include <locale>
#include <array>

namespace {
/// Populate a non-streaming HTTP error response in the target protocol's wire shape.
void apply_error_response(http::response<http::string_body>& res,
                          flm::error_model::Protocol proto,
                          const flm::error_model::ErrorValue& err) {
    const int status = flm::error_model::normalize_status(err.status);
    res.result(static_cast<http::status>(status));
    res.set(http::field::content_type, "application/json");
    res.body() = flm::error_model::dump_json(flm::error_model::body_for(proto, err));
    if (status == 503) {
        res.set(http::field::retry_after, "1");
    }
    res.prepare_payload();
}

/// Reject a connection over the connection limit with a real HTTP 503 instead of a bare close.
/// The request is not read; after the reply the write side is shut down and the read side is
/// drained (bounded by a timer) so the kernel does not answer unread request bytes with a RST.
struct ConnectionRejecter : std::enable_shared_from_this<ConnectionRejecter> {
    // The io_context runs on several threads: a strand keeps the timeout's close() from
    // racing the write/read handlers on the same socket.
    net::strand<net::any_io_executor> strand;
    tcp::socket socket;
    net::steady_timer timer;
    std::string reply;
    std::array<char, 4096> sink{};

    explicit ConnectionRejecter(tcp::socket s)
        : strand(net::make_strand(s.get_executor())), socket(std::move(s)), timer(strand) {}

    /// cors_wildcard: write "Access-Control-Allow-Origin: *". The request is never read, so its
    /// Origin is unknown; only a server configured to allow every origin can grant it here.
    void start(size_t limit, bool cors_wildcard) {
        const flm::error_model::ErrorValue err{
            503,
            "service_unavailable_error",
            "Server is at its connection limit (" + std::to_string(limit) +
                "). Please try again later."
        };
        const std::string body = flm::error_model::dump_json(
            flm::error_model::body_for(flm::error_model::Protocol::OpenAI, err));
        reply = std::string("HTTP/1.1 503 Service Unavailable\r\n"
                "Content-Type: application/json\r\n"
                "Retry-After: 1\r\n"
                "Connection: close\r\n") +
                (cors_wildcard ? "Access-Control-Allow-Origin: *\r\n" : "") +
                "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        auto self = shared_from_this();
        timer.expires_after(std::chrono::seconds(5));
        timer.async_wait(net::bind_executor(strand, [self](beast::error_code ec) {
            if (!ec) { beast::error_code ignore; self->socket.close(ignore); }
        }));
        // Start the write on the strand too, so it is ordered against the timer handler.
        net::dispatch(strand, [self] {
            net::async_write(self->socket, net::buffer(self->reply),
                net::bind_executor(self->strand, [self](beast::error_code ec, std::size_t) {
                    if (ec) { self->finish(); return; }
                    beast::error_code ignore;
                    self->socket.shutdown(tcp::socket::shutdown_send, ignore);
                    self->drain();
                }));
        });
    }

    void drain() {
        auto self = shared_from_this();
        socket.async_read_some(net::buffer(sink),
            net::bind_executor(strand, [self](beast::error_code ec, std::size_t) {
                if (ec) { self->finish(); return; }
                self->drain();
            }));
    }

    void finish() {
        beast::error_code ignore;
        timer.cancel();
        socket.close(ignore);
    }
};

/// Write the Access-Control-* headers http_guard chose (none with --cors 0).
template <class Response>
void set_cors_headers(Response& res, const flm::http_guard::HeaderList& headers) {
    for (const auto& [name, value] : headers) res.set(name, value);
}
} // namespace


// Global NPU access control
std::mutex g_npu_access_mutex;
std::atomic<bool> g_npu_in_use{false};

std::atomic<int> g_npu_active_requests{0};

///@brief get current time string, format: hh:mm:ss mm:dd:yyyy
///@return the current time string
std::string get_current_time_string() {
    auto now = std::chrono::system_clock::now();
    auto in_time_t = std::chrono::system_clock::to_time_t(now);
    std::stringstream ss;
    ss << std::put_time(std::localtime(&in_time_t), "%H:%M:%S %m:%d:%Y");
    return ss.str();
}

// Helper: Truncate a UTF-8 string by code points, not bytes
std::string utf8_truncate_middle(const std::string& input, size_t head_count, size_t tail_count) {
    // Walk the string to count code points
    size_t codepoints = 0;
    std::vector<size_t> positions; // positions of codepoint starts
    for (size_t i = 0; i < input.size();) {
        positions.push_back(i);
        unsigned char c = static_cast<unsigned char>(input[i]);
        size_t char_len = 1;
        if ((c & 0x80) == 0) char_len = 1;
        else if ((c & 0xE0) == 0xC0) char_len = 2;
        else if ((c & 0xF0) == 0xE0) char_len = 3;
        else if ((c & 0xF8) == 0xF0) char_len = 4;
        else char_len = 1; // fallback: treat as single byte
        i += char_len;
        codepoints++;
    }
    if (codepoints <= head_count + tail_count) return input;
    // Get head and tail
    std::string head = input.substr(0, positions[head_count]);
    std::string tail = input.substr(positions[codepoints - tail_count]);
    return head + "..." + tail;
}

///@brief brief print request
///@param request the request, already parsed with json_log::parse (long strings cut)
///@note prints user text: called only when FLM_LOG_CONTENT asks for it (json_log::summary otherwise)
void brief_print_message_request(nlohmann::json request) {
    // if request has "messages" or "message" field, the context in meassages shall be printed briefly

    // split ollama and openai message type of image

    if (request.contains("messages")) {
        for (auto& message : request["messages"]) {
            // Handle string-based content
            if (message["content"].is_string()) {
                std::string content = message["content"].get<std::string>();
                if (content.size() > 20) {
                    message["content"] = utf8_truncate_middle(content, 10, 10);
                }
            }
            // Handle array-based structured content
            else if (message["content"].is_array()) {
                for (auto& contentItem : message["content"]) {
                    if (contentItem.contains("type") && contentItem["type"] == "text") {
                        std::string text = contentItem["text"].get<std::string>();
                        if (text.size() > 20) {
                            contentItem["text"] = utf8_truncate_middle(text, 10, 10);
                        }
                    }
                    else if (contentItem.contains("type") && contentItem["type"] == "image_url" &&
                             contentItem["image_url"].is_object() && contentItem["image_url"].contains("url") &&
                             contentItem["image_url"]["url"].is_string()) {
                        std::string image_url = contentItem["image_url"]["url"].get<std::string>();
                        if (image_url.size() > 20) {
                            contentItem["image_url"]["url"] = utf8_truncate_middle(image_url, 10, 10);
                        }
                    }
                    else if (contentItem.contains("type") && contentItem["type"] == "input_audio") {
                        std::string audio_base64 = contentItem["input_audio"]["data"].get<std::string>();
                        if (audio_base64.size() > 20) {
                            contentItem["input_audio"]["data"] = utf8_truncate_middle(audio_base64, 10, 10);
                        }
                    }
                }
            }
            // Handle legacy "images" array
            if (message.contains("images")) {
                nlohmann::ordered_json::array_t images = message.value("images", nlohmann::ordered_json::array());
                nlohmann::ordered_json::array_t new_images;
                for (auto& image : images) {
                    std::string image_str = image.get<std::string>();
                    if (image_str.size() > 20) {
                        new_images.push_back(utf8_truncate_middle(image_str, 10, 10));
                    }
                    else {
                        new_images.push_back(image_str);
                    }
                }
                message["images"] = new_images;
            }
        }
    }

    // TODO: improve tools logging like only print the tool name and elide the arguments
    // TODO: Support debug level
    if (request.contains("tools")) {
        request["tools"] = "...";
    }

    header_print("LOG", "Body: ");
    std::string brief_body = json_log::dump(request);
    std::cout << brief_body << std::endl;
}

// NPU Access Manager implementation
bool AcceleratorAccessManager::try_acquire_npu_access() {
    std::lock_guard<std::mutex> lock(g_npu_access_mutex);
    if (g_npu_in_use.load()) {
        return false; // NPU is already in use
    }
    g_npu_in_use.store(true);
    g_npu_active_requests.fetch_add(1);
    return true;
}

void AcceleratorAccessManager::release_npu_access() {

    header_print("🔵 ", "Accelerator lock released");
    std::lock_guard<std::mutex> lock(g_npu_access_mutex);
    g_npu_in_use.store(false);
    g_npu_active_requests.fetch_sub(1);
}

bool AcceleratorAccessManager::is_npu_available() {
    return !g_npu_in_use.load();
}

int AcceleratorAccessManager::get_active_npu_requests() {
    return g_npu_active_requests.load();
}

///@brief HttpSession class implementation
///@param socket the socket
///@param server the server
HttpSession::HttpSession(tcp::socket socket, WebServer& server)
    : socket_(std::move(socket))
    , strand_(net::make_strand(socket_.get_executor()))
    , deadline_(strand_)
    , server_(server)
    , is_streaming_(false) {
    beast::error_code ec;
    socket_.set_option(tcp::socket::keep_alive(false), ec);
    // Avoid abortive close that can lead to client-side broken pipe on large uploads
    socket_.set_option(tcp::socket::linger(false, 0), ec);

    // Debug: Log TCP connection formation
    const auto remote = socket_.remote_endpoint(ec);
    if (!ec) header_print("🔗 ", "TCP connection established - Remote: " << remote);
}

///@brief destructor: a session never outlives its slot in the connection limit
HttpSession::~HttpSession() {
    release_connection();
}

///@brief release this connection's slot (idempotent; every close path may call it)
void HttpSession::release_connection() {
    if (!connection_released_.exchange(true)) {
        std::lock_guard lock(server_.sessions_mutex_);
        server_.sessions_.erase(this);
        server_.active_connections_.fetch_sub(1);
    }
}

///@brief start
void HttpSession::start(bool cors) {
    net::dispatch(strand_, [self = shared_from_this(), cors] {
        self->parser_.body_limit(self->server_.get_max_body_size_bytes());
        self->arm_deadline(self->server_.idle_timeout_);
        http::async_read_header(self->socket_, self->buffer_, self->parser_,
            net::bind_executor(self->strand_, [self, cors](beast::error_code ec, size_t) {
                self->clear_deadline();
                if (ec || self->parser_.is_done()) self->on_read(ec, cors);
                else self->read_body(cors);
            }));
    });
}

void HttpSession::abort_open_stream(flm::error_model::Protocol proto, const flm::error_model::ErrorValue& err) {
    if (stream_finished_.load()) {
        return;
    }
    // The client gets the error in the stream's own format, and the stream is ended, not cut off
    if (const auto frames = flm::error_model::stream_abort_frames(proto, err)) {
        write_streaming_response(json(*frames), true);
    } else {
        close_connection();
    }
}

///@brief close connection
void HttpSession::close_connection() {
    net::dispatch(strand_, [self = shared_from_this()] { self->finish(true); });
}

void HttpSession::arm_deadline(std::chrono::milliseconds timeout) {
    deadline_.expires_after(timeout);
    deadline_.async_wait([self = shared_from_this(), operation = ++operation_](beast::error_code ec) {
        if (!ec && operation == self->operation_) {
            header_print("TCP", "Connection operation timed out");
            self->finish(true);
        }
    });
}

void HttpSession::clear_deadline() {
    ++operation_;
    deadline_.cancel();
}

void HttpSession::finish(bool failed) {
    if (connection_released_.load()) return;
    clear_deadline();
    stream_finished_.store(true);
    if (failed && cancellation_token_) cancellation_token_->cancel();
    if (!failed && cancellation_token_ && is_streaming_) cancellation_token_->complete();
    beast::error_code ec;
    socket_.shutdown(tcp::socket::shutdown_both, ec);
    socket_.close(ec);
    release_connection();
}

void HttpSession::read_body(bool cors) {
    parser_.eager(true);
    beast::error_code ec;
    if (buffer_.size()) {
        buffer_.consume(parser_.put(buffer_.data(), ec));
        if (ec == http::error::need_more) ec.clear();
    }
    if (ec || parser_.is_done()) { on_read(ec, cors); return; }
    arm_deadline(server_.read_timeout_);
    socket_.async_read_some(buffer_.prepare(8192), net::bind_executor(strand_,
        [self = shared_from_this(), cors](beast::error_code error, size_t bytes) {
            self->buffer_.commit(bytes);
            if (error) self->finish(true);
            else self->read_body(cors);
        }));
}

void HttpSession::on_read(beast::error_code ec, bool cors) {
    clear_deadline();
    if (connection_released_.load()) return;
    if (ec && ec != http::error::body_limit) { finish(true); return; }
    req_ = parser_.release();
    if (ec == http::error::body_limit) {
        res_.version(11);
        const auto proto = flm::error_model::protocol_for_path(std::string_view(req_.target().data(), req_.target().size()));
        apply_error_response(res_, proto, {413, "invalid_request_error", "Request payload too large (max " +
            std::to_string(server_.get_max_body_size_bytes()) + " bytes)."});
        write_response();
        return;
    }
    std::lock_guard lock(server_.sessions_mutex_);
    if (server_.running) net::post(*server_.workers_, [self = shared_from_this(), cors] { self->handle_request(cors); });
}

///@brief handle request

void HttpSession::handle_request(bool cors) {
    // --- Origin and Host checks, before anything else (preflight included) ---
    // A web page may send "simple" requests here without a preflight, and they have effects
    // (/api/pull, /api/cancel, model switches) even when the page cannot read the reply. A page
    // from a foreign origin, or one reached through a foreign Host name (DNS rebinding), is
    // refused before routing.
    {
        const auto& policy = server_.origin_policy();
        const std::string origin(req_[http::field::origin]);
        const std::string host(req_[http::field::host]);
        const bool origin_ok = flm::http_guard::origin_allowed(policy, origin);
        if (!origin_ok || !flm::http_guard::host_allowed(policy, host)) {
            const std::string message = !origin_ok
                ? "Origin '" + origin + "' is not allowed. Start flm serve with --cors-origins \"" + origin +
                      "\" to allow it (\"*\" allows every origin)."
                : "Host '" + host + "' is not allowed for a server bound to a loopback address. If a proxy "
                  "forwards this name, add its origin to --cors-origins (e.g. \"https://" + host + "\").";
            header_print("🚫 ", message);
            const auto proto = flm::error_model::protocol_for_path(
                std::string_view(req_.target().data(), req_.target().size()));
            res_ = {};
            res_.version(req_.version());
            res_.keep_alive(false);
            apply_error_response(res_, proto, flm::error_model::ErrorValue{403, "invalid_request_error", message});
            write_response();
            return;
        }
    }

    // --- BEGIN: Preflight (OPTIONS) request handling ---
    if (req_.method() == http::verb::options && cors) {
        header_print("✈️ ", "Handling Preflight (OPTIONS) request");

        // reponse empty body for OPTIONS
        res_.version(req_.version());
        res_.result(http::status::ok);

        res_.prepare_payload();
        write_response(true);
        return;
    }
    // --- END: Preflight (OPTIONS) request handling ---


    // IF not OPTIONS
    // Reset response
    res_ = {};
    res_.version(req_.version());
    res_.keep_alive(req_.keep_alive());

    // Handle the request through the server. Nothing may escape into ioc.run(): answer 500
    // (or, mid-stream, an error frame that ends the stream) instead of leaving the client without a reply.
    bool deferred = false;
    const auto proto = flm::error_model::protocol_for_path(
        std::string_view(req_.target().data(), req_.target().size()));
    try {
        deferred = server_.handle_request(req_, res_, shared_from_this());
    } catch (const std::exception& e) {
        header_print("LOG", "Unhandled exception in request: " + std::string(e.what()));
        deferred = false;
        auto err = flm::error_model::exception_error(e);
        if (err.status == 500) err.message = "Internal server error: " + err.message;
        if (try_begin_response()) {
            res_ = {};
            res_.version(req_.version());
            res_.keep_alive(false);
            apply_error_response(res_, proto, err);
        } else if (is_streaming_.load()) {
            abort_open_stream(proto, err);
        }
    } catch (...) {
        header_print("LOG", "Unknown unhandled exception in request");
        deferred = false;
        const flm::error_model::ErrorValue err{500, "server_error", "Internal server error"};
        if (try_begin_response()) {
            res_ = {};
            res_.version(req_.version());
            res_.keep_alive(false);
            apply_error_response(res_, proto, err);
        } else if (is_streaming_.load()) {
            abort_open_stream(proto, err);
        }
    }

    // Clear the buffer after processing to prevent data accumulation
    buffer_.consume(buffer_.size());

    if (!deferred && !is_streaming_.load()) {
        write_response();
    } else {
        // For streaming responses, we need to handle connection cleanup differently
        // The connection will be closed when streaming ends
    }
}

///@brief write response
void HttpSession::write_response(bool preflight) {
    if (is_streaming_.load()) {
        return;
    }
    auto self = shared_from_this();

    std::cout << "================================================" << std::endl;

    // Every non-streaming exit (normal, 4xx/5xx, 404, 413, 503 queue full) passes here.
    set_cors_headers(res_, flm::http_guard::cors_headers(server_.origin_policy(), req_[http::field::origin],
        req_[http::field::access_control_request_headers], preflight));
    res_.keep_alive(false);
    net::dispatch(strand_, [self] {
        if (self->connection_released_.load()) return;
        self->arm_deadline(self->server_.write_timeout_);
        http::async_write(self->socket_, self->res_, net::bind_executor(self->strand_,
            [self](beast::error_code ec, size_t) { self->finish(!!ec); }));
    });
}

///@brief write response from callback (for queued requests)
void HttpSession::write_response_from_callback() {
    // This function is called by the send_response lambda
    // when a queued request is finally processed.
    write_response();
}

void HttpSession::set_cancellation_token(std::shared_ptr<CancellationToken> token) {
    net::dispatch(strand_, [self = shared_from_this(), token] {
        if (self->connection_released_.load()) { token->cancel(); return; }
        self->cancellation_token_ = token;
        self->start_client_disconnect_monitor(token);
    });
}

void HttpSession::start_client_disconnect_monitor(std::shared_ptr<CancellationToken> token) {
    if (!token || token->cancelled() || !socket_.is_open()) {
        return;
    }

    auto self = shared_from_this();
    socket_.async_wait(tcp::socket::wait_read,
        net::bind_executor(strand_, [self, token](beast::error_code ec) {
            if (!token || token->cancelled() || token->completed()) {
                return;
            }

            if (ec) {
                if (ec != net::error::operation_aborted && !token->completed()) {
                    token->cancel();
                    header_print("🔴 ", "Client socket wait failed; cancelling active request: " + ec.message());
                }
                return;
            }

            char peek_buffer = 0;
            boost::system::error_code peek_ec;
            std::size_t bytes_read = self->socket_.receive(
                net::buffer(&peek_buffer, 1),
                boost::asio::socket_base::message_peek,
                peek_ec);

            if ((peek_ec || bytes_read == 0) && !token->completed()) {
                token->cancel();
                header_print("🔴 ", "Client disconnected; cancelling active request");
                return;
            }
        }));
}

///@brief write streaming response
///@param data the data
///@param is_final the is final
void HttpSession::write_streaming_response(const json& data, bool is_final) {
    if (stream_finished_.load()) {
        return;
    }
    if (!is_streaming_.load()) {
        if (!try_begin_response()) {
            return;
        }
        is_streaming_.store(true);
        std::string headers = "HTTP/1.1 200 OK\r\n";
        headers += "Content-Type: text/event-stream\r\n";
        headers += "Cache-Control: no-cache\r\n";
        headers += "Connection: close\r\n";
        headers += "Transfer-Encoding: chunked\r\n";
        for (const auto& [name, value] : flm::http_guard::cors_headers(server_.origin_policy(), req_[http::field::origin])) {
            headers += name + ": " + value + "\r\n";
        }
        headers += "\r\n";

        if (!write_stream_bytes(std::move(headers), false)) return;
    }
    const std::string chunk_content = data.is_string()
        ? data.get<std::string>()
        : flm::error_model::dump_json(data) + "\n";

    if (!chunk_content.empty()) {
        // HTTP chunked format: size in hex + \r\n + data + \r\n
        std::ostringstream chunk_size;
        chunk_size << std::hex << chunk_content.length();
        std::string http_chunk = chunk_size.str() + "\r\n" + chunk_content + "\r\n";

        if (!write_stream_bytes(std::move(http_chunk), false)) return;
    }

    if (is_final) write_stream_bytes("0\r\n\r\n", true);
}

// Called only by the synchronous route producer. Waiting here bounds buffering to one
// chunk; the I/O executor remains free to complete the write or close it on timeout.
bool HttpSession::write_stream_bytes(std::string bytes, bool last) {
    std::promise<bool> result;
    auto done = result.get_future();
    net::post(strand_, [self = shared_from_this(), &bytes, result = std::move(result), last]() mutable {
        if (self->connection_released_.load()) { result.set_value(false); return; }
        self->arm_deadline(self->server_.write_timeout_);
        net::async_write(self->socket_, net::buffer(bytes), net::bind_executor(self->strand_,
            [self, result = std::move(result), last](beast::error_code ec, size_t) mutable {
                bool ok = !ec && !self->connection_released_.load();
                if (!ok || last) self->finish(!ok);
                else self->clear_deadline();
                result.set_value(ok);
            }));
    });
    return done.get();
}

///@brief WebServer implementation
///@param port the port
WebServer::WebServer(std::string host, int port, bool cors) : acceptor(accept_strand_, {net::ip::make_address(host), static_cast<unsigned short>(port)}), running(false), port(acceptor.local_endpoint().port()), cors(cors) {
    origin_policy_.cors = cors;
    // On a loopback bind a request must also name a local Host (DNS rebinding); a server bound
    // to 0.0.0.0 or a LAN address is reached by names this process cannot know.
    origin_policy_.check_host = flm::http_guard::is_loopback_bind(host);
    boost::system::error_code ec;
    origin_policy_.hostname = net::ip::host_name(ec);
}

///@brief destructor
WebServer::~WebServer() {
    stop();
}

///@brief start
void WebServer::start() {
    workers_ = std::make_unique<net::thread_pool>(std::max<size_t>(2, io_thread_count_));
    running = true;
    do_accept();

    // Run the I/O service on multiple threads for better concurrency
    for (size_t i = 0; i < io_thread_count_; ++i) {
        io_threads_.emplace_back([this]() {
            // An exception escaping a handler unwinds run(); asio allows calling run() again, so
            // keep this thread serving instead of losing one I/O thread per escaped exception.
            for (;;) {
                try {
                    ioc.run();
                    break;  // run() returned normally: the server is stopping
                } catch (const std::exception& e) {
                    header_print("LOG", "Error in WebServer I/O thread (continuing): " + std::string(e.what()));
                } catch (...) {
                    header_print("LOG", "Unknown error in WebServer I/O thread (continuing)");
                }
                if (!running) break;
            }
        });
    }

    header_print("FLM", "WebServer started on port " + std::to_string(port) + " with " + std::to_string(io_thread_count_) + " I/O threads");
}

///@brief stop
void WebServer::stop() {
    {
        std::lock_guard lock(sessions_mutex_);
        if (!running.exchange(false)) return;
    }
    net::post(accept_strand_, [this] {
        beast::error_code ignored;
        acceptor.close(ignored);
        std::vector<std::shared_ptr<HttpSession>> sessions;
        {
            std::lock_guard lock(sessions_mutex_);
            for (const auto& [id, weak] : sessions_) {
                if (auto session = weak.lock()) sessions.push_back(std::move(session));
            }
        }
        for (const auto& session : sessions) session->close_connection();
    });
    // Keep processing socket completions until even the last waiting producer returns.
    workers_->join();
    io_work_.reset();

    // Wait for all I/O threads to finish
    for (auto& thread : io_threads_) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    io_threads_.clear();
}

///@brief register active request
///@param request_id the request ID
///@param token the cancellation token
void WebServer::register_active_request(const std::string& request_id, std::shared_ptr<CancellationToken> token) {
    std::lock_guard<std::mutex> lock(active_requests_mutex_);
    active_requests_[request_id] = token;
}

///@brief unregister active request
///@param request_id the request ID
void WebServer::unregister_active_request(const std::string& request_id) {
    std::lock_guard<std::mutex> lock(active_requests_mutex_);
    active_requests_.erase(request_id);
}

///@brief cancel request
///@param request_id the request ID
///@return true if request was found and cancelled
bool WebServer::cancel_request(const std::string& request_id) {
    std::lock_guard<std::mutex> lock(active_requests_mutex_);
    auto it = active_requests_.find(request_id);
    if (it != active_requests_.end()) {
        it->second->cancel();
        active_requests_.erase(it);
        return true;
    }
    return false;
}

///@brief register handler
///@param method the method
///@param path the path
///@param handler the handler
void WebServer::register_handler(const std::string& method, const std::string& path, RequestHandler handler) {
    std::string key = method + " " + path;
    routes[key] = std::move(handler);
}

///@brief do accept
void WebServer::do_accept() {
    acceptor.async_accept(ioc,
        [this](beast::error_code ec, tcp::socket socket) {
            if (!ec && running) {
                // Check connection limit
                if (active_connections_.load() >= max_connections_) {
                    header_print("LOG", "Connection limit reached (" + std::to_string(max_connections_) + "), rejecting new connection with 503");
                    std::make_shared<ConnectionRejecter>(std::move(socket))->start(max_connections_, origin_policy_.cors && origin_policy_.allow_any);
                } else {
                    // Increment connection counter
                    active_connections_.fetch_add(1);

                    // Create a new session for this connection
                    auto session = std::make_shared<HttpSession>(std::move(socket), *this);
                    {
                        std::lock_guard lock(sessions_mutex_);
                        sessions_.emplace(session.get(), session);
                    }
                    session->start(cors);
                }
            }
            if (running) {
                do_accept();
            }
        });
}

///@brief process_next_npu_request Handles one queued NPU task at a time
void WebServer::process_next_npu_request() {
    npu_request_coordinator_.complete_current(
        [this](AcceleratorRequestCoordinator::Task task) {
            const auto remaining = npu_request_coordinator_.size();
            header_print("🟡 ", "Dequeuing accelerator request (" +
                std::to_string(remaining) + " remaining)...");
            net::post(*workers_, std::move(task));
        },
        [] { AcceleratorAccessManager::release_npu_access(); },
        std::chrono::milliseconds(333));
}

///@brief handle request
///@param req the request
///@param res the response
///@param session the session
///@return true if the response is deferred (queued), false otherwise
bool WebServer::handle_request(http::request<http::string_body>& req,
    http::response<http::string_body>& res,
    std::shared_ptr<HttpSession> session) {
    // Log request details
    std::cout << "================================================" << std::endl;
    header_print("⬇️ ", "Incoming Request: " << req.method_string());
    header_print("LOG", "Time stamp: " << get_current_time_string()); // hh:mm:ss mm:dd:yyyy
    // user text stays out of the log unless FLM_LOG_CONTENT asks for it: no query, and a summary of the body
    const bool log_content = flm::log_privacy::content_enabled();
    header_print("LOG", "Target: " << json_log::target(std::string_view(req.target().data(), req.target().size()), log_content));
    header_print("LOG", "Version: " << req.version());
    header_print("LOG", "Keep-Alive: " << req.keep_alive());
    json request_json_log;
    bool is_json = false;
    try {
        if (!req.body().empty()) {
            std::string content_type = std::string(req[http::field::content_type]);

            if (content_type.find("application/json") != std::string::npos) {
                // Decide on the Content-Type, not on whether this log-only parse succeeds:
                // a malformed body must still reach the parse below and get its 400.
                is_json = true;
                if (log_content) {
                    // cut long strings (image / audio data) as they are read: never logged, nor copied, whole
                    brief_print_message_request(json_log::parse(req.body()));
                } else {
                    header_print("LOG", "Body (" << req.body().size() << " bytes; FLM_LOG_CONTENT=1 shows the text): "
                                            << json_log::summary(req.body()));
                }
            }
            else if (content_type.find("multipart/form-data") != std::string::npos) {
                // print some request info
            }
        }
    }
    catch (const std::exception& e) {
        header_print("LOG", "Error parsing request body: " + json_log::what(e, log_content));
    }

    // Route lookup
    // Routes match on the path alone: "/v1/models?x=1" and "/v1/models/" are "/v1/models".
    const std::string path = flm::http_guard::route_path(std::string_view(req.target().data(), req.target().size()));
    std::string key = std::string(req.method_string()) + " " + path;
    auto it = routes.find(key);
    if (it == routes.end()) {
        // No route: respond 404 synchronously in the path's wire protocol.
        apply_error_response(res, flm::error_model::protocol_for_path(path),
                             flm::error_model::ErrorValue{404, "not_found_error", "Not Found"});
        return false;
    }

    const auto route_proto = flm::error_model::protocol_for_path(path);
    // Decide if this handler needs exclusive NPU access.
    bool needs_npu = requires_npu_access(std::string(req.method_string()), path);

    // Store stable pointers for deferred execution to avoid reference lifetime issues.
    auto* req_ptr = &req;
    auto* res_ptr = &res;

    // Define a task lambda with is_deferred flag
    auto process_task = [this, it, route_proto, req_ptr, res_ptr, session, needs_npu, key, path, is_json](bool is_deferred) {
        auto& req_ref = *req_ptr;
        auto& res_ref = *res_ptr;
        AcceleratorRequestCompletionGuard completion([this, needs_npu] {
            if (needs_npu) process_next_npu_request();
        });
        if (!running) return;

        // Parse JSON request body
        json request_json;
        try {
            if (!req_ref.body().empty()) {
                if(is_json && !reads_raw_body(std::string(req_ref.method_string()), path))
                    request_json = json::parse(req_ref.body());
                //else
                    //do some parse to the MultiPart request?
                    //std::map<std::string, MultipartPart> parts = parse_multipart(req_ref);
            }
        }
        catch (const std::exception& e) {
            header_print("LOG", "Invalid JSON request body: " + json_log::what(e, flm::log_privacy::content_enabled()));
            apply_error_response(res_ref, route_proto,
                                 flm::error_model::ErrorValue{400, "invalid_request_error", "Invalid JSON: " + json_log::what(e)});

            // Only write from callback when deferred
            if (is_deferred && session) session->write_response_from_callback();
            return;
        }

        auto cancellation_token = std::make_shared<CancellationToken>(session);
        session->set_cancellation_token(cancellation_token);

        std::string request_id;
        if (request_json.is_object() && request_json.contains("request_id") &&
            request_json["request_id"].is_string()) {
            request_id = request_json["request_id"].get<std::string>();
        }
        else {
            static std::atomic<int> counter{ 0 };
            request_id = "req_" + std::to_string(counter.fetch_add(1));
        }

        register_active_request(request_id, cancellation_token);

        // catch is_deferred
        auto send_response = [res_ptr, session, route_proto, is_deferred, cancellation_token](const json& response_data) {
            if (session && session->is_streaming()) {
                if (!session->stream_finished()) {
                    const auto err = flm::error_model::extract_error(response_data)
                        .value_or(flm::error_model::ErrorValue{500, "server_error", "Internal server error"});
                    session->abort_open_stream(route_proto, err);
                }
                return;
            }
            // Prepare the payload before claiming the session response slot so a throw here
            // cannot lock out a subsequent error reply.
            http::response<http::string_body> staged;
            staged.version(res_ptr->version());
            staged.keep_alive(res_ptr->keep_alive());
            // A handler that owns its status (System One: 422 {"detail": ...}) wraps its reply as
            // {"__http_status": code, "__http_body": body}.
            if (response_data.is_object() && response_data.contains("__http_status")) {
                staged.result(static_cast<http::status>(response_data["__http_status"].get<int>()));
                staged.body() = flm::error_model::dump_json(response_data["__http_body"]);
                staged.set(http::field::content_type, "application/json");
                staged.prepare_payload();
            }
            else if (const auto err = flm::error_model::extract_error(response_data)) {
                apply_error_response(staged, route_proto, *err);
            }
            else if (response_data.is_string()) {
                // A plain-text body: the text, srt and vtt transcription formats.
                staged.result(http::status::ok);
                staged.body() = response_data.get<std::string>();
                staged.set(http::field::content_type, "text/plain; charset=utf-8");
                staged.prepare_payload();
            }
            else {
                staged.result(http::status::ok);
                staged.body() = flm::error_model::dump_json(response_data);
                staged.set(http::field::content_type, "application/json");
                staged.prepare_payload();
            }
            if (session && !session->try_begin_response()) {
                cancellation_token->complete();
                return;
            }
            *res_ptr = std::move(staged);
            cancellation_token->complete();

            if (is_deferred && session) {
                session->write_response_from_callback();
            }
        };

        auto send_streaming_response = [session](const json& data, bool is_final) {
            if (session) {
                session->write_streaming_response(data, is_final);
            }
        };

        auto finish_with_error = [&](const flm::error_model::ErrorValue& err) {
            if (session && session->is_streaming()) {
                session->abort_open_stream(route_proto, err);
                return;
            }
            cancellation_token->complete();
            if (session && !session->try_begin_response()) {
                return;
            }
            apply_error_response(res_ref, route_proto, err);
            if (is_deferred && session) {
                session->write_response_from_callback();
            }
        };

        try {
            it->second(req_ref, send_response, send_streaming_response, session, cancellation_token);
        }
        catch (const json::parse_error& e) {
            // A route that parses the body itself (any Content-Type) got a malformed one: 400.
            // A parse error on anything else (model output, a file) stays a 500.
            const bool bad_body = !json::accept(req_ref.body());
            finish_with_error(bad_body
                ? flm::error_model::ErrorValue{400, "invalid_request_error", "Invalid JSON: " + json_log::what(e)}
                : flm::error_model::ErrorValue{500, "server_error", std::string("Handler exception: ") + e.what()});
        }
        catch (const ModelRequestError& e) {
            flm::error_model::ErrorValue err;
            err.status = e.http_code();
            err.type = flm::error_model::normalize_type(e.type(), e.http_code());
            err.message = e.what();
            err.param = e.param();
            err.session_cleared = e.session_cleared();
            finish_with_error(err);
        }
        catch (const std::exception& e) {
            auto err = flm::error_model::exception_error(e);
            if (err.status == 500) err.message = "Handler exception: " + err.message;
            finish_with_error(err);
        }
        catch (...) {
            finish_with_error(flm::error_model::ErrorValue{500, "server_error", "Unknown handler exception"});
        }
        // Cancellation may make a streaming producer return without a final callback.
        unregister_active_request(request_id);
    }; // --- End of process_task lambda ---


    // --- Logic to run or queue the task ---

    if (!needs_npu) {
        process_task(false); //  return false
        return false;
    }

    const auto admission = npu_request_coordinator_.admit([this, process_task]() { process_task(true); },
                                                          [] { return AcceleratorAccessManager::try_acquire_npu_access(); });
    if (admission == AcceleratorRequestCoordinator::Admission::run_now) {
        header_print("🟢 ", "Accelerator locked");
        process_task(false); //  return false
        return false;
    }

    if (admission == AcceleratorRequestCoordinator::Admission::queue_full) {
        apply_error_response(res, route_proto, flm::error_model::ErrorValue{
            503,
            "service_unavailable_error",
            "NPU is in use and request queue is full (limit: " +
                std::to_string(npu_request_coordinator_.capacity()) +
                "). Please try again later."
        });
        header_print("🚫 ", "Accelerator busy and queue full, request denied: " + key);
        return false;
    }

    header_print("🕒 ", "Accelerator busy, request queued (" +
        std::to_string(npu_request_coordinator_.size()) + "/" +
        std::to_string(npu_request_coordinator_.capacity()) + "): " + key);
    return true;
}
