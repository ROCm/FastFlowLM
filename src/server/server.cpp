/*!
 *  Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file server.cpp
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
#include "utils/flm_profile.hpp"
#include <sstream>
#include <thread>
#include <iostream>
#include <iomanip>
#include <locale>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <random>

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

// A transport identifier, independent of the caller's cancellation key and the model's JSON IDs.
std::array<char, 33> new_http_request_id() {
    // Distinct seeds for worker threads, even if the OS entropy source is unavailable.
    // This identifier is for diagnostics, never authorization.
    static std::atomic<std::uint64_t> seeds{[] {
        auto seed = static_cast<std::uint64_t>(std::chrono::system_clock::now().time_since_epoch().count());
        try {
            std::random_device rd;
            seed ^= static_cast<std::uint64_t>(rd()) << 32;
            seed ^= rd();
        } catch (const std::exception&) { /* Keep serving with the clock seed. */ }
        return seed;
    }()};
    thread_local std::mt19937_64 bits{seeds.fetch_add(1, std::memory_order_relaxed)};
    const std::uint64_t hi = bits(), lo = bits();
    std::array<char, 33> id{};
    std::snprintf(id.data(), id.size(), "%016" PRIx64 "%016" PRIx64, hi, lo);
    return id;
}
} // namespace


///@brief get current time string, format: hh:mm:ss mm:dd:yyyy
///@return the current time string
std::string get_current_time_string() {
    auto now = std::chrono::system_clock::now();
    auto in_time_t = std::chrono::system_clock::to_time_t(now);
    std::tm local_tm{};
#ifdef _WIN32
    localtime_s(&local_tm, &in_time_t);
#else
    localtime_r(&in_time_t, &local_tm);
#endif
    std::stringstream ss;
    ss << std::put_time(&local_tm, "%H:%M:%S %m:%d:%Y");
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
                    else if (contentItem.contains("type") && contentItem["type"] == "video_url" &&
                             contentItem["video_url"].is_object()) {
                        auto& video = contentItem["video_url"];
                        if (video.contains("url") && video["url"].is_string()) {
                            std::string video_url = video["url"].get<std::string>();
                            if (video_url.size() > 20) video["url"] = utf8_truncate_middle(video_url, 10, 10);
                        }
                        if (video.contains("frames") && video["frames"].is_array()) {
                            video["frames"] = std::to_string(video["frames"].size()) + " frame(s)";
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

///@brief HttpSession class implementation
///@param socket the socket
///@param server the server
HttpSession::HttpSession(tcp::socket socket, WebServer& server, bool admitted)
    : socket_(std::move(socket))
    , strand_(net::make_strand(socket_.get_executor()))
    , deadline_(strand_)
    , server_(server)
    , owns_slot_(admitted)
    , is_streaming_(false) {
    beast::error_code ec;
    socket_.set_option(tcp::socket::keep_alive(false), ec);
    // Avoid abortive close that can lead to client-side broken pipe on large uploads
    socket_.set_option(tcp::socket::linger(false, 0), ec);
}

///@brief destructor: a session never outlives its slot in the connection limit
HttpSession::~HttpSession() {
    release_connection();
}

///@brief close this connection and release its slot exactly once
void HttpSession::release_connection() {
    if (!connection_released_.exchange(true)) {
        // A peer that reconnects after EOF must see the released slot at admission.
        std::lock_guard lock(server_.sessions_mutex_);
        beast::error_code ec;
        socket_.shutdown(tcp::socket::shutdown_both, ec);
        socket_.close(ec);
        server_.sessions_.erase(this);
        release_slot();
    }
}

void HttpSession::release_slot() {
    if (owns_slot_) {
        owns_slot_ = false;
        server_.active_connections_.fetch_sub(1);
    }
}

///@brief start
void HttpSession::start() {
    net::dispatch(strand_, [self = shared_from_this()] {
        if (self->connection_released_.load()) return;
        if (!self->owns_slot_) {
            apply_error_response(self->res_, flm::error_model::Protocol::OpenAI, {503, "service_unavailable_error",
                "Server is at its connection limit (" + std::to_string(self->server_.max_connections_) +
                "). Please try again later."});
            self->write_response();
            return;
        }
        self->read_request();
    });
}

// On the strand, after the final write and all workers using the last request have returned.
// Retire that request's disconnect watcher (the only pending socket operation)
// and start the next request's absolute header deadline.
void HttpSession::read_request() {
    beast::error_code ignored;
    socket_.cancel(ignored);
    // Retire the finished request's token: a watcher wakeup already queued must not cancel it.
    if (cancellation_token_) cancellation_token_->complete();
    cancellation_token_.reset();
    is_streaming_.store(false);
    stream_finished_.store(false);
    response_started_.store(false);
    keep_alive_.store(true);
    req_ = {};
    res_ = {};
    chat_request = {};
    route_header_.clear();
    warning_header_.clear();
    parser_.emplace();
    parser_->body_limit(server_.get_max_body_size_bytes());
    arm_deadline(server_.idle_timeout_, requests_ > 0);
    http::async_read_header(socket_, buffer_, *parser_,
        net::bind_executor(strand_, [self = shared_from_this()](beast::error_code ec, size_t) {
            if (self->possibly_idle_expiry_) {
                if (self->buffer_.size() || self->parser_->got_some())
                    header_print("TCP", "Connection operation timed out");
                return;
            }
            self->clear_deadline();
            flm_prof::point("srv.header_read");
            if (ec || self->parser_->is_done()) self->on_read(ec, self->server_.cors);
            else self->read_body(self->server_.cors);
        }));
}

void HttpSession::request_part_done() {
    if (connection_released_.load() || --pending_ > 0) return;
    if (keep_alive_.load() && server_.running && !(cancellation_token_ && cancellation_token_->cancelled())) {
        read_request();
    } else {
        finish(false);
    }
}

// A reply may leave the connection open for the next request: a complete HTTP/1.1 request that
// did not ask to close (status < 400 implies it was read whole), below the per-connection cap.
bool HttpSession::reusable(unsigned status) const {
    return status < 400 && req_.version() == 11 && req_.keep_alive() &&
           requests_ < server_.max_requests_per_connection_;
}

void HttpSession::abort_open_stream(flm::error_model::Protocol proto, const flm::error_model::ErrorValue& err) {
    close_after_reply();  // even when the stream already ended: the handler failed after its reply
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

void HttpSession::arm_deadline(std::chrono::milliseconds timeout, bool between_requests) {
    deadline_.expires_after(timeout);
    deadline_.async_wait([self = shared_from_this(), operation = ++operation_, between_requests](beast::error_code ec) {
        if (!ec && operation == self->operation_) {
            if (between_requests && self->next_request_unstarted()) {
                // A read may already hold bytes Beast has not committed yet (IOCP fills the buffer
                // before its completion runs). Close and retire the socket now; let the header
                // completion decide whether the timeout needs a log.
                self->possibly_idle_expiry_ = true;
                self->finish(true);
                return;
            }
            header_print("TCP", "Connection operation timed out");
            self->finish(true);
        }
    });
}

// Beast keeps an incomplete header in buffer_ until it parses whole.
bool HttpSession::next_request_unstarted() {
    beast::error_code ec;
    const auto waiting = socket_.available(ec);
    return !ec && waiting == 0 && buffer_.size() == 0 && !parser_->got_some();
}

void HttpSession::clear_deadline() {
    ++operation_;
    deadline_.cancel();
}

void HttpSession::finish(bool failed) {
    if (connection_released_.load()) return;
    clear_deadline();
    stream_finished_.store(true);
    if (failed && cancellation_token_) {
        cancellation_token_->cancel();
        server_.npu_request_coordinator_.cancel(cancellation_token_.get());
    }
    if (!failed && cancellation_token_ && is_streaming_) cancellation_token_->complete();
    release_connection();
}

void HttpSession::read_body(bool cors) {
    if (connection_released_.load()) return;
    parser_->eager(true);
    beast::error_code ec;
    if (buffer_.size()) {
        buffer_.consume(parser_->put(buffer_.data(), ec));
        if (ec == http::error::need_more) ec.clear();
    }
    if (ec || parser_->is_done()) { on_read(ec, cors); return; }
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
    req_ = parser_->release();
    flm_prof::point("srv.body_read", "bytes=" + std::to_string(req_.body().size()));
    if (ec == http::error::body_limit) {
        std::string().swap(req_.body()); // do not retain a partial upload while draining the socket
        res_.version(11);
        const auto proto = flm::error_model::protocol_for_path(std::string_view(req_.target().data(), req_.target().size()));
        apply_error_response(res_, proto, {413, "invalid_request_error", "Request payload too large (max " +
            std::to_string(server_.get_max_body_size_bytes()) + " bytes)."});
        write_response();
        return;
    }
    std::lock_guard lock(server_.sessions_mutex_);
    if (!server_.running) return;
    ++requests_;
    pending_ = 2;  // the final write and the last worker using this request
    net::post(*server_.workers_, [self = shared_from_this(), cors] {
        auto request_use = std::make_shared<AcceleratorRequestCompletionGuard>([self] {
            net::post(self->strand_, [self] { self->request_part_done(); });
        });
        self->handle_request(cors, request_use);
    });
}

///@brief handle request

void HttpSession::handle_request(bool cors, const std::shared_ptr<AcceleratorRequestCompletionGuard>& request_use) {
    flm_prof::point("srv.worker_start");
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

    // Handle the request through the server. Nothing may escape into ioc.run(): answer 500
    // (or, mid-stream, an error frame that ends the stream) instead of leaving the client without a reply.
    bool deferred = false;
    const auto proto = flm::error_model::protocol_for_path(
        std::string_view(req_.target().data(), req_.target().size()));
    try {
        deferred = server_.handle_request(req_, res_, shared_from_this(), request_use);
    } catch (const std::exception& e) {
        header_print("LOG", "Unhandled exception in request: " + std::string(e.what()));
        deferred = false;
        auto err = flm::error_model::exception_error(e);
        if (err.status == 500) err.message = "Internal server error: " + err.message;
        if (try_begin_response()) {
            res_ = {};
            res_.version(req_.version());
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
            apply_error_response(res_, proto, err);
        } else if (is_streaming_.load()) {
            abort_open_stream(proto, err);
        }
    }

    if (!deferred && !is_streaming_.load()) {
        write_response();
    }
}

// Called only by a final header writer, after a handler may have replaced the staged response.
// A record describes the start of this HTTP response, not successful delivery of its body.
void HttpSession::prepare_response_headers(http::response_header<>& headers, bool preflight) {
    const auto origin = req_[http::field::origin];
    const std::string path = flm::http_guard::route_path(req_.target());
    // Anthropic SDK preflights ask for their own headers (x-api-key, anthropic-version, ...).
    for (const auto& [name, value] : flm::http_guard::cors_headers(server_.origin_policy(), origin,
             req_[http::field::access_control_request_headers], preflight,
             preflight && path == "/v1/messages")) {
        headers.set(name, value);
    }

    if (path != "/v1" && path.compare(0, 4, "/v1/") != 0) return;

    const auto id = new_http_request_id();
    headers.set("x-request-id", id.data());
    const bool has_route = !preflight && !route_header_.empty() && headers.result_int() == 200;
    const bool has_warning = !preflight && !warning_header_.empty() && headers.result_int() == 200;
    if (has_route) {
        headers.set("x-flm-route", route_header_);
    }
    if (has_warning) {
        headers.set("x-flm-warning", warning_header_);
    }
    if (!preflight && !origin.empty() && headers.count(http::field::access_control_allow_origin)) {
        // Expose-Headers is a list: add an entry without replacing any already exposed fields.
        std::string exposed = "x-request-id";
        if (has_route) exposed += ", x-flm-route";
        if (has_warning) exposed += ", x-flm-warning";
        headers.insert(http::field::access_control_expose_headers, exposed);
    }

    const std::string method = req_.method() == http::verb::unknown ? "UNKNOWN" : std::string(http::to_string(req_.method()));
    const char* route = server_.routes.count(method + " " + path) ? path.c_str() : "unmatched";
    // One string, framed on both ends even when another thread is printing a partial line. It goes
    // through std::cout: under `flm serve`'s async console the writer thread prints it, so the reply
    // never waits on a redirected stdout. The record can reach the log just after the reply.
    const std::string record = "\nflm.http_response id=" + std::string(id.data()) + " method=" + method +
                               " route=" + route + " status=" + std::to_string(headers.result_int()) + "\n";
    std::cout << record << std::flush;
}

///@brief write response
void HttpSession::write_response(bool preflight) {
    if (is_streaming_.load()) {
        return;
    }
    auto self = shared_from_this();

    std::cout << "================================================" << std::endl;

    // Every non-streaming exit (normal, 4xx/5xx, 404, 413, 503 queue full) passes here.
    net::dispatch(strand_, [self, preflight] {
        if (self->connection_released_.load()) return;
        // A worker may skip its handler during shutdown before the close reaches this strand.
        if (!self->server_.running) {
            self->finish(true);
            return;
        }
        const auto& policy = self->server_.origin_policy();
        if (self->owns_slot_) {
            self->prepare_response_headers(self->res_, preflight);
        } else if (policy.cors && policy.allow_any) {
            // Over the socket limit we have not read the Origin.
            self->res_.set(http::field::access_control_allow_origin, "*");
        }
        // A reply without Content-Length would end at EOF.
        if (!self->res_.has_content_length() || !self->reusable(self->res_.result_int())) self->close_after_reply();
        self->res_.keep_alive(self->keep_alive_.load());
        self->arm_deadline(self->server_.write_timeout_);
        http::async_write(self->socket_, self->res_, net::bind_executor(self->strand_,
            [self](beast::error_code ec, size_t) {
                flm_prof::point("srv.response_written", "bytes=" + std::to_string(self->res_.body().size()));
                if (!ec && !self->connection_released_.load() && self->keep_alive_.load()) {
                    self->clear_deadline();
                    self->request_part_done();
                    return;
                }
                if (ec || self->connection_released_.load() || self->parser_->is_done()) {
                    self->finish(!!ec);
                    return;
                }
                // Socket-cap 503 and parser-limit 413 may have unread request bytes. Send EOF
                // first and drain for a bounded time so the peer gets the reply rather than a reset.
                self->socket_.shutdown(tcp::socket::shutdown_send, ec);
                if (ec) { self->finish(true); return; }
                self->release_slot();
                self->arm_deadline(std::chrono::seconds(5));
                self->drain_unread_request();
            }));
    });
}

void HttpSession::drain_unread_request() {
    socket_.async_read_some(buffer_.prepare(4096), net::bind_executor(strand_,
        [self = shared_from_this()](beast::error_code ec, size_t) {
            if (ec || self->connection_released_.load()) self->finish(false);
            else self->drain_unread_request();
        }));
}

///@brief write a non-streaming reply from its inference worker
void HttpSession::write_response_from_callback() {
    write_response();
}

void HttpSession::set_cancellation_token(std::shared_ptr<CancellationToken> token) {
    net::dispatch(strand_, [self = shared_from_this(), token] {
        if (self->connection_released_.load()) {
            token->cancel();
            self->server_.npu_request_coordinator_.cancel(token.get());
            return;
        }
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
            // A watcher of an earlier request on this connection has nothing left to cancel.
            if (!token || token != self->cancellation_token_ || token->cancelled() || token->completed()) {
                return;
            }

            if (!ec) {
                // Never block on the strand: a readiness can be stale (the header read already took
                // those bytes), and a blocking peek would hold this request's reply and deadline
                // until the peer sends or closes. Wait for the next readiness instead. The peek
                // stays outside the reactor: a reactor receive that sees EOF stops the next header
                // read from trying the socket first, so the connection would wait for its deadline.
                if (!self->socket_.non_blocking()) self->socket_.non_blocking(true, ec);
                char byte;
                std::size_t bytes = 0;
                if (!ec) bytes = self->socket_.receive(net::buffer(&byte, 1), tcp::socket::message_peek, ec);
                if (ec == net::error::would_block || ec == net::error::try_again) {
                    self->start_client_disconnect_monitor(token);
                    return;
                }
                // Bytes waiting (a pipelined request) mean the peer is still there; none means EOF.
                if (!ec && bytes == 0) ec = net::error::eof;
            }
            // An opted-in client may read its reply after FIN, then the connection closes.
            if (ec == net::error::eof && self->server_.allow_request_half_close_) {
                self->close_after_reply();
                return;
            }
            if ((ec == net::error::eof || ec == net::error::connection_reset || ec == net::error::connection_aborted ||
                 ec == net::error::network_reset || ec == net::error::broken_pipe ||
                 ec == net::error::timed_out) && !token->completed()) {
                header_print("🔴 ", "Client connection lost; cancelling request: " + ec.message());
                self->finish(true);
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
        // Send only the HTTP/1.1 preamble; chunk writes still own the chunks and terminator.
        http::response<http::empty_body> head{http::status::ok, 11};
        head.set(http::field::content_type, "text/event-stream");
        head.set(http::field::cache_control, "no-cache");
        if (!reusable(200)) close_after_reply();
        head.keep_alive(keep_alive_.load());
        head.chunked(true);
        prepare_response_headers(head);
        std::ostringstream head_bytes;
        head_bytes << head.base();
        if (!write_stream_bytes(head_bytes.str(), false)) return;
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
                if (ok && last && self->keep_alive_.load()) {
                    self->stream_finished_.store(true);  // before the producer may write again
                    self->clear_deadline();
                    self->request_part_done();
                } else if (!ok || last) {
                    self->finish(!ok);
                } else {
                    self->clear_deadline();
                }
                result.set_value(ok);
            }));
    });
    return done.get();
}

///@brief WebServer implementation
///@param port the port
WebServer::WebServer(std::string host, int port, bool cors)
    : acceptor(accept_strand_, {net::ip::make_address(host), static_cast<unsigned short>(port)}),
      running(false), port(acceptor.local_endpoint().port()), cors(cors),
      npu_request_coordinator_([](auto grant) {
          // The queue has already reserved the device. Post the turn without a cooldown.
          grant();
      }) {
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
    npu_turn_worker_.join();
    gpu_turn_worker_.join();
    if (batch_workers_) batch_workers_->join();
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
void WebServer::unregister_active_request(const std::string& request_id, const std::shared_ptr<CancellationToken>& token) {
    std::lock_guard<std::mutex> lock(active_requests_mutex_);
    const auto it = active_requests_.find(request_id);
    if (it != active_requests_.end() && it->second == token) active_requests_.erase(it);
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
                const auto remote = socket.remote_endpoint(ec);
                if (!ec) header_print("🔗 ", "TCP connection established - Remote: " << remote);
                std::shared_ptr<HttpSession> session;
                {
                    std::lock_guard lock(sessions_mutex_);
                    const bool admitted = active_connections_.load() < max_connections_;
                    session = std::make_shared<HttpSession>(std::move(socket), *this, admitted);
                    if (admitted) active_connections_.fetch_add(1);
                    sessions_.emplace(session.get(), session);
                }
                session->start();
            }
            if (running) {
                do_accept();
            }
        });
}

///@brief handle request
///@param req the request
///@param res the response
///@param session the session
///@return true if another worker owns the reply, false if the caller should write it
bool WebServer::handle_request(http::request<http::string_body>& req,
    http::response<http::string_body>& res,
    std::shared_ptr<HttpSession> session,
    const std::shared_ptr<AcceleratorRequestCompletionGuard>& request_use) {
    // Log request details
    std::cout << "================================================" << std::endl;
    header_print("⬇️ ", "Incoming Request: " << req.method_string());
    header_print("LOG", "Time stamp: " << get_current_time_string()); // hh:mm:ss mm:dd:yyyy
    // user text stays out of the log unless FLM_LOG_CONTENT asks for it: no query, and a summary of the body
    const bool log_content = flm::log_privacy::content_enabled();
    header_print("LOG", "Target: " << json_log::target(std::string_view(req.target().data(), req.target().size()), log_content));
    header_print("LOG", "Version: " << req.version());
    header_print("LOG", "Keep-Alive: " << req.keep_alive());
    bool is_json = false;
    // A JSON body is parsed once, here. The log line is made from that parse (same text) and the
    // route takes it with take_request_body(), so a 3.6 MB body is never parsed or copied twice.
    // System One parses its raw body itself, with Python json semantics and a 422.
    const bool body_route = std::string(req.method_string()) == "POST" &&
        !reads_raw_body(std::string(req.method_string()),
                        flm::http_guard::route_path(std::string_view(req.target().data(), req.target().size())));
    std::exception_ptr chat_parse_error;
    const auto prof_log_start = flm_prof::now();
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
                } else if (body_route) {
                    try {
                        flm_prof::scope prof_parse("srv.json_parse");
                        session->chat_request.body = json::parse(req.body());
                        session->chat_request.parsed = true;
                    } catch (...) {
                        chat_parse_error = std::current_exception();
                        throw;
                    }
                    header_print("LOG", "Body (" << req.body().size() << " bytes; FLM_LOG_CONTENT=1 shows the text): "
                                            << json_log::summary_of(session->chat_request.body));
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

    flm_prof::since("srv.log_body", prof_log_start);
    // Route lookup
    // Routes match on the path alone: "/v1/models?x=1" and "/v1/models/" are "/v1/models".
    const std::string path = flm::http_guard::route_path(std::string_view(req.target().data(), req.target().size()));
    std::string key = std::string(req.method_string()) + " " + path;
    auto it = routes.find(key);
    if (it == routes.end() && req.method() == http::verb::get && !flm::http_guard::model_detail_id(path).empty())
        it = routes.find("GET /v1/models");
    if (it == routes.end()) {
        // No route: respond 404 synchronously in the path's wire protocol.
        apply_error_response(res, flm::error_model::protocol_for_path(path),
                             flm::error_model::ErrorValue{404, "not_found_error", "Not Found"});
        return false;
    }

    const auto route_proto = flm::error_model::protocol_for_path(path);
    const bool needs_npu = requires_npu_access(std::string(req.method_string()), path);
    const bool is_chat_completions = key == "POST /v1/chat/completions" && classify_chat_;
    const bool is_chat = is_chat_completions || ((key == "POST /v1/messages" || key == "POST /v1/responses") && classify_chat_);
    const bool is_auto_routable =
        (key == "POST /v1/chat/completions" || key == "POST /v1/messages" || key == "POST /v1/responses") && prepare_chat_;
    const bool is_route_preview = key == "POST /v1/route";
    if ((is_chat || is_auto_routable) && !req.body().empty() && !session->chat_request.parsed) {
        flm_prof::scope prof_parse("srv.json_parse");
        try {
            session->chat_request.body = json::parse(req.body());
            session->chat_request.parsed = true;
        } catch (...) {
            // A full queue takes precedence over a malformed request, as on other routes.
            chat_parse_error = std::current_exception();
        }
    }
    auto cancellation_token = std::make_shared<CancellationToken>(session);
    session->set_cancellation_token(cancellation_token);

    // Store stable pointers for deferred execution to avoid reference lifetime issues.
    auto* req_ptr = &req;
    auto* res_ptr = &res;

    // Define a task lambda with is_deferred flag
    using Target = AcceleratorRequestCoordinator::Target;
    auto process_task = [this, it, route_proto, req_ptr, res_ptr, session, needs_npu, path, is_json, is_chat,
                         is_route_preview, cancellation_token, request_use,
                         chat_parse_error](Target target, bool is_deferred, bool shared) {
        auto& req_ref = *req_ptr;
        auto& res_ref = *res_ptr;
        flm_prof::point("srv.task_start");
        AcceleratorRequestCompletionGuard completion([this, needs_npu, target, shared] {
            if (!needs_npu) return;
            if (shared) npu_request_coordinator_.complete_shared(target);
            else npu_request_coordinator_.complete(target);
        });
        if (!running) return;
        if (cancellation_token->cancelled()) {
            session->close_connection();
            return;
        }
        if (is_chat) {
            session->chat_request.target = target;
            session->chat_request.batched = shared;
        }

        // Parse JSON request body
        json request_json;
        try {
            if (is_json && chat_parse_error) std::rethrow_exception(chat_parse_error);
            if (is_json && !is_chat && !session->chat_request.parsed &&
                !reads_raw_body(std::string(req_ref.method_string()), path))
                request_json = json::parse(req_ref.body());
        }
        catch (const std::exception& e) {
            header_print("LOG", "Invalid JSON request body: " + json_log::what(e, flm::log_privacy::content_enabled()));
            cancellation_token->complete();
            apply_error_response(res_ref, route_proto,
                                 flm::error_model::ErrorValue{400, "invalid_request_error", "Invalid JSON request body"});

            // Only write from callback when deferred
            if (is_deferred && session) session->write_response_from_callback();
            return;
        }

        std::string request_id;
        const auto& tracking = session->chat_request.parsed ? session->chat_request.body : request_json;
        if (tracking.is_object() && tracking.contains("request_id") && tracking["request_id"].is_string()) {
            request_id = tracking["request_id"].get<std::string>();
        }
        else {
            static std::atomic<int> counter{ 0 };
            request_id = "req_" + std::to_string(counter.fetch_add(1));
        }

        // POST /api/cancel names its target by the same request_id: registering it would replace the target's
        // entry, and the cancel would cancel itself
        if (path != "/api/cancel") register_active_request(request_id, cancellation_token);
        auto unregister = std::make_shared<AcceleratorRequestCompletionGuard>([this, request_id, cancellation_token] {
            cancellation_token->complete();
            unregister_active_request(request_id, cancellation_token);
        });
        // For synchronous handlers, unregister runs on scope exit; for POST /v1/route,
        // send_response also holds a reference so an async d3 turn stays cancellable until reply.
        AcceleratorRequestCompletionGuard sync_unregister([unregister, is_route_preview] {
            if (!is_route_preview) unregister->complete();
        });

        // catch is_deferred
        auto send_response = [res_ptr, session, route_proto, is_deferred, cancellation_token,
                              unregister, request_use](const json& response_data) {
            if (session && session->is_streaming()) {
                // An error reported after the stream ended still ends the connection.
                const auto err = flm::error_model::extract_error(response_data)
                    .value_or(flm::error_model::ErrorValue{500, "server_error", "Internal server error"});
                session->abort_open_stream(route_proto, err);
                unregister->complete();
                return;
            }
            // Prepare the payload before claiming the session response slot so a throw here
            // cannot lock out a subsequent error reply.
            flm_prof::scope prof_dump("srv.response_dump");
            http::response<http::string_body> staged;
            staged.version(res_ptr->version());
            // A handler that owns its status (System One: 422 {"detail": ...}) wraps its reply as
            // {"__http_status": code, "__http_body": body}.
            if (response_data.is_object() && response_data.contains("__http_body_bytes")) {
                // A binary body (POST /v1/audio/speech): {"__http_body_bytes": bytes, "__content_type": type,
                // "__http_headers": {name: value}}; the bytes are never dumped as JSON.
                staged.result(http::status::ok);
                staged.body() = response_data["__http_body_bytes"].get<std::string>();
                staged.set(http::field::content_type, response_data.value("__content_type", std::string("application/octet-stream")));
                if (response_data.contains("__http_headers")) {
                    for (const auto& [name, value] : response_data["__http_headers"].items())
                        staged.set(name, value.get<std::string>());
                }
                staged.prepare_payload();
            }
            else if (response_data.is_object() && response_data.contains("__http_status")) {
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
                unregister->complete();
                return;
            }
            *res_ptr = std::move(staged);
            unregister->complete();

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
                unregister->complete();
                return;
            }
            unregister->complete();
            if (session && !session->try_begin_response()) {
                return;
            }
            apply_error_response(res_ref, route_proto, err);
            if (is_deferred && session) {
                session->write_response_from_callback();
            }
        };

        try {
            if (chat_parse_error) std::rethrow_exception(chat_parse_error);
            // Auto chose before this request waited; a turn that ran since can have made that model unloadable.
            if (session) {
                // taken out of the session: the copy of the request it keeps is freed with it
                const auto choose_again = std::exchange(session->chat_request.choose_again, nullptr);
                if (choose_again && target == Target::exclusive) {
                    if (const auto refused = choose_again()) {
                        finish_with_error(flm::error_model::extract_error(*refused).value_or(
                            flm::error_model::ErrorValue{400, "invalid_request_error", "Invalid chat routing request"}));
                        return;
                    }
                }
            }
            it->second(req_ref, send_response, send_streaming_response, session, cancellation_token);
        }
        catch (const json::parse_error& e) {
            // A route that parses the body itself (any Content-Type) got a malformed one: 400.
            // A parse error on anything else (model output, a file) stays a 500.
            const bool bad_body = !json::accept(req_ref.body());
            header_print("ERROR", std::string(bad_body ? "Invalid JSON request body: " : "Internal JSON parse error: ") +
                                  json_log::what(e, flm::log_privacy::content_enabled()));
            finish_with_error(bad_body
                ? flm::error_model::ErrorValue{400, "invalid_request_error", "Invalid JSON request body"}
                : flm::error_model::ErrorValue{500, "server_error", "Internal server error"});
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
            header_print("ERROR", "Handler exception: " + std::string(e.what()));
            finish_with_error(flm::error_model::exception_error(e));
        }
        catch (...) {
            finish_with_error(flm::error_model::ErrorValue{500, "server_error", "Unknown handler exception"});
        }
    }; // --- End of process_task lambda ---


    // --- Logic to run or queue the task ---

    if (!needs_npu) {
        if (is_route_preview) {
            process_task(Target::exclusive, true, false);
            return true;
        }
        process_task(Target::exclusive, false, false);
        return false;
    }

    auto admit_task = [this, process_task = std::move(process_task), route_proto, res_ptr, session,
                       is_chat, is_chat_completions, cancellation_token, key, request_use](bool async_resume) mutable -> bool {
        if (!running || cancellation_token->cancelled()) {
            cancellation_token->complete();
            session->close_connection();
            return true;
        }
        // Keep both turn executors alive across pending admissions and handoffs during stop().
        auto npu_executor = net::prefer(npu_turn_worker_.get_executor(), net::execution::outstanding_work.tracked);
        auto gpu_executor = net::prefer(gpu_turn_worker_.get_executor(), net::execution::outstanding_work.tracked);
        AcceleratorRequestCoordinator::Admission admission;
        if (is_chat_completions && batch_chat_) {
            auto batch_executor = net::prefer(batch_workers_->get_executor(), net::execution::outstanding_work.tracked);
            admission = npu_request_coordinator_.admit_shared(cancellation_token.get(), [this, session] {
                return batch_chat_(session->chat_request.body);
            }, [this, session] {
                return classify_chat_(session->chat_request.body, true);
            }, [npu_executor, gpu_executor, batch_executor, task = std::move(process_task), request_use](Target target, bool, bool shared) mutable {
                auto run = [task = std::move(task), target, shared, request_use = std::move(request_use)] {
                    task(target, true, shared);
                };
                if (shared) net::post(batch_executor, std::move(run));
                else if (target == Target::gpu) net::post(gpu_executor, std::move(run));
                else net::post(npu_executor, std::move(run));
            });
        } else {
            admission = npu_request_coordinator_.admit(cancellation_token.get(), [this, session, is_chat, is_chat_completions] {
                return is_chat ? classify_chat_(session->chat_request.body, is_chat_completions) : Target::exclusive;
            }, [npu_executor, gpu_executor, task = std::move(process_task), request_use](Target target, bool) mutable {
                auto run = [task = std::move(task), target, request_use = std::move(request_use)] {
                    task(target, true, false);
                };
                if (target == Target::gpu) net::post(gpu_executor, std::move(run));
                else net::post(npu_executor, std::move(run));
            });
        }
        if (admission == AcceleratorRequestCoordinator::Admission::run_now) {
            return true; // even an immediate grant now writes back from its worker
        }

        if (admission == AcceleratorRequestCoordinator::Admission::queue_full) {
            cancellation_token->complete();
            apply_error_response(*res_ptr, route_proto, flm::error_model::ErrorValue{
                503,
                "service_unavailable_error",
                "NPU is in use and request queue is full (limit: " +
                    std::to_string(npu_request_coordinator_.capacity()) +
                    "). Please try again later."
            });
            header_print("🚫 ", "Accelerator busy and queue full, request denied: " + key);
            if (async_resume && session) session->write_response_from_callback();
            return async_resume;
        }

        // If the socket closed just before enqueue, its monitor could not yet remove it.
        if (cancellation_token->cancelled()) npu_request_coordinator_.cancel(cancellation_token.get());
        header_print("🕒 ", "Accelerator busy, request queued (" +
            std::to_string(npu_request_coordinator_.status().queued) + "/" +
            std::to_string(npu_request_coordinator_.capacity()) + "): " + key);
        return true;
    };

    if (is_auto_routable && !chat_parse_error) {
        session->chat_request.route_path = path;
        auto admit_shared = std::make_shared<decltype(admit_task)>(std::move(admit_task));
        bool sync_deferred = true;
        const bool async_pending = prepare_chat_(
            session->chat_request, cancellation_token,
            [admit_shared, res_ptr, route_proto, session, cancellation_token,
             sync_ptr = &sync_deferred](std::optional<json> early_error, bool is_async) {
                if (early_error) {
                    cancellation_token->complete();
                    const auto err = flm::error_model::extract_error(*early_error)
                        .value_or(flm::error_model::ErrorValue{400, "invalid_request_error", "Invalid chat routing request"});
                    apply_error_response(*res_ptr, route_proto, err);
                    if (is_async && session) session->write_response_from_callback();
                    if (!is_async) *sync_ptr = false;
                    return;
                }
                if (cancellation_token->cancelled()) {
                    cancellation_token->complete();
                    session->close_connection();
                    if (!is_async) *sync_ptr = true;
                    return;
                }
                const bool deferred = (*admit_shared)(is_async);
                if (!is_async) *sync_ptr = deferred;
            });
        return async_pending ? true : sync_deferred;
    }

    return admit_task(false);
}
