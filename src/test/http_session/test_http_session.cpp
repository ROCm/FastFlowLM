#include "http_server.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>

using namespace std::chrono_literals;

void require(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}

tcp::socket connect(net::io_context& io, const WebServer& server) {
    tcp::socket peer(io);
    peer.open(tcp::v4());
    peer.set_option(net::socket_base::receive_buffer_size(8192));
    peer.connect({net::ip::make_address("127.0.0.1"), server.listening_port()});
    return peer;
}

void send(tcp::socket& peer, const std::string& bytes) {
    net::write(peer, net::buffer(bytes));
}

http::response<http::string_body> response(tcp::socket& peer, int expected) {
    beast::flat_buffer buffer;
    http::response<http::string_body> reply;
    http::read(peer, buffer, reply);
    require(reply.result_int() == static_cast<unsigned>(expected), "unexpected status code");
    require(reply[http::field::connection] == "close", "missing Connection: close");
    char byte;
    beast::error_code ec;
    peer.read_some(net::buffer(&byte, 1), ec);
    require(ec == net::error::eof, "expected EOF after response");
    return reply;
}

void request_deadlines() {
    WebServer server("127.0.0.1", 0, true);
    server.set_io_threads(1);
    server.set_max_connections(1);
    server.set_idle_timeout(500ms);
    server.set_read_timeout(500ms);
    server.set_max_body_size_bytes(8);
    server.register_handler("POST", "/echo", [](const auto& request, auto reply, auto, auto, auto) {
        reply(request.body());
    });
    server.start();
    net::io_context io;
    const std::string header = "POST /echo HTTP/1.1\r\nHost: localhost\r\n";
    for (const auto& partial : {std::string(), header, header + "Content-Length: 5\r\n\r\na"}) {
        auto peer = connect(io, server);
        send(peer, partial);
        beast::error_code ec;
        char byte;
        peer.read_some(net::buffer(&byte, 1), ec);
        require(ec == net::error::eof, "expected idle or body deadline");
        // The expired peer is still open locally. Its slot must already be reusable.
        auto replacement = connect(io, server);
        send(replacement, header + "Content-Length: 1\r\n\r\nb");
        require(response(replacement, 200).body() == "b", "replacement request did not complete");
    }
    // Additional header bytes must not extend the first-header deadline. Start the
    // clock at the first byte; an inactivity timer would close ~250 ms later.
    {
        auto peer = connect(io, server);
        const auto start = std::chrono::steady_clock::now();
        send(peer, header);
        std::this_thread::sleep_for(250ms);
        send(peer, "X-Example: test");
        char byte;
        beast::error_code ec;
        peer.read_some(net::buffer(&byte, 1), ec);
        require(ec == net::error::eof && std::chrono::steady_clock::now() - start < 680ms,
                "partial-header progress restarted the deadline");
    }
    auto upload = connect(io, server);
    send(upload, header + "Content-Length: 5\r\n\r\na");
    for (int i = 0; i < 4; ++i) {
        std::this_thread::sleep_for(150ms);
        send(upload, "b");
    }
    require(response(upload, 200).body() == "abbbb", "body timeout interrupted a progressing upload");
    for (const std::string framing : {"Content-Length: 16384\r\n\r\n", "Transfer-Encoding: chunked\r\n\r\n4000\r\n"}) {
        auto peer = connect(io, server);
        send(peer, header + framing + std::string(16384, 'x'));
        response(peer, 413);
    }
    auto missing = connect(io, server);
    send(missing, "GET /missing HTTP/1.1\r\nHost: localhost\r\n\r\n");
    response(missing, 404);
}

void stop_during_rejection_drain() {
    WebServer server("127.0.0.1", 0, true);
    server.set_max_connections(0);
    server.set_io_threads(1);
    server.start();
    net::io_context io;
    auto peer = connect(io, server);
    send(peer, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
    auto rejected = response(peer, 503);
    require(rejected[http::field::retry_after] == "1", "socket rejection lost Retry-After");
    const auto start = std::chrono::steady_clock::now();
    server.stop(); // peer is still open in the other direction
    require(std::chrono::steady_clock::now() - start < 2s, "stop waited for the rejection drain timer");
}

// The only peer is our own ephemeral loopback server; use a bounded, synthetic response
// so this exercises transport backpressure without a model or an external endpoint.
void streaming_handoff(bool shutdown) {
    WebServer server("127.0.0.1", 0, true);
    server.set_io_threads(1);
    server.set_write_timeout(shutdown ? 20s : 400ms);
    server.set_npu_queue_length(1);
    std::promise<void> entered, proceed;
    auto gate = proceed.get_future();
    std::promise<bool> cancelled;
    server.register_handler("POST", "/v1/completions", [&](const auto& request, auto, auto stream, auto, auto token) {
        if (request.body() == "first") {
            stream("start", false);
            entered.set_value();
            gate.wait();
            stream(std::string(8 * 1024 * 1024, 'x'), !shutdown);
            cancelled.set_value(token->cancelled());
        } else {
            stream("a", false);
            std::this_thread::sleep_for(500ms);  // no outstanding write during generation
            stream("b", true);
        }
    });
    server.start();
    net::io_context io;
    const std::string post = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: ";
    auto first = connect(io, server);
    send(first, post + "5\r\n\r\nfirst");
    entered.get_future().get();
    auto second = connect(io, server);
    send(second, post + "0\r\n\r\n");
    const auto until = std::chrono::steady_clock::now() + 2s;
    while (server.accelerator_status().queued == 0 && std::chrono::steady_clock::now() < until)
        std::this_thread::yield();
    bool queued = server.accelerator_status().queued == 1;
    if (!shutdown && queued) {
        auto third = connect(io, server);
        send(third, post + "0\r\n\r\n");
        auto rejected = response(third, 503);
        require(rejected[http::field::retry_after] == "1", "queue rejection lost Retry-After");
    }
    proceed.set_value();
    auto producer = cancelled.get_future();
    if (shutdown) {
        net::streambuf prefix;
        net::read_until(first, prefix, "800000\r\n"); // the large write reached the wire
        require(producer.wait_for(0s) != std::future_status::ready, "producer already finished its write");
        server.stop();
    } else {
        require(response(second, 200).body() == "ab", "queued streaming handler did not complete");
        server.stop();
    }
    require(queued && producer.get(), "producer not queued/cancelled as expected");
    require(server.get_active_connections() == 0 && !server.accelerator_status().active && server.get_active_requests() == 0,
            "socket, request or accelerator leaked after producer exit");
}

// Use the minimum worker configuration and real TCP/strands. Hold both synthetic
// producers until the client has observed status, overload and an active disconnect.
void control_during_two_turns() {
    using Target = AcceleratorRequestCoordinator::Target;
    std::atomic<bool> finish_peer{false}, owner_cancelled{false};
    WebServer server("127.0.0.1", 0, false);
    server.set_io_threads(1);
    server.set_npu_queue_length(1);
    server.set_chat_classifier([](const json& body) { return body.at("model") == "gpu" ? Target::gpu : Target::npu; });
    server.register_handler("GET", "/status", [&](const auto&, auto reply, auto, auto, auto) {
        const auto [active, queued] = server.accelerator_status();
        reply(json{{"active", active}, {"queued", queued}});
    });
    server.register_handler("POST", "/v1/chat/completions", [&](const auto&, auto reply, auto stream, auto session, auto token) {
        const auto& body = session->chat_request.body;
        if (body.at("turn") == "follower") { reply("granted"); return; }
        const bool owner = body.at("turn") == "owner";
        stream("begin", false);
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (!token->cancelled() && !finish_peer && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(2ms);
        if (owner) owner_cancelled = token->cancelled();
        if (!token->cancelled()) stream(finish_peer ? "end" : "expired", true);
    });
    server.start();
    net::io_context io;
    auto turn = [&](const char* model, const char* name) {
        auto peer = connect(io, server);
        const auto body = json{{"model", model}, {"turn", name}}.dump();
        send(peer, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
             std::to_string(body.size()) + "\r\n\r\n" + body);
        return peer;
    };
    auto status = [&] {
        auto peer = connect(io, server);
        send(peer, "GET /status HTTP/1.1\r\nHost: localhost\r\n\r\n");
        return json::parse(response(peer, 200).body());
    };
    auto npu = turn("npu", "owner");
    auto gpu = turn("gpu", "peer");
    net::streambuf npu_prefix, gpu_prefix;
    net::read_until(npu, npu_prefix, "begin\r\n");
    net::read_until(gpu, gpu_prefix, "begin\r\n");
    auto follower = turn("npu", "follower");
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (server.accelerator_status().queued == 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    require(status() == json{{"active", 2}, {"queued", 1}}, "control request could not see both busy producers and their waiter");
    auto overflow = turn("npu", "follower");
    require(response(overflow, 503)[http::field::retry_after] == "1", "queue overload did not answer while both producers were busy");
    npu.set_option(tcp::socket::linger(true, 0));
    npu.close();
    require(response(follower, 200).body() == "granted" && owner_cancelled, "owner reset did not hand its device to the waiter");
    const auto drained = std::chrono::steady_clock::now() + 2s;
    while (server.accelerator_status().active == 2 && std::chrono::steady_clock::now() < drained)
        std::this_thread::yield();
    require(status() == json{{"active", 1}, {"queued", 0}}, "peer did not retain its lease");
    finish_peer = true;
    net::read_until(gpu, gpu_prefix, "3\r\nend\r\n0\r\n\r\n");
    server.stop();
    require(!server.accelerator_status().active && !server.get_active_requests() && !server.get_active_connections(), "two-worker test did not drain");
}

void ordinary_close_cancels_before_writing() {
    std::promise<void> owner_entered, successor_entered;
    std::atomic<bool> owner_cancelled{false}, abandoned_waiter_ran{false};
    WebServer server("127.0.0.1", 0, false);
    server.set_io_threads(1);
    server.set_npu_queue_length(1);
    server.register_handler("POST", "/v1/completions", [&](const auto& request, auto reply, auto, auto, auto token) {
        if (request.body() == "owner") {
            owner_entered.set_value();
            const auto deadline = std::chrono::steady_clock::now() + 5s;
            while (!token->cancelled() && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(2ms);
            owner_cancelled = token->cancelled();
        } else if (request.body() == "abandon") {
            abandoned_waiter_ran = true;
        } else {
            successor_entered.set_value();
            reply("granted");
        }
    });
    server.start();
    net::io_context io;
    auto turn = [&](const std::string& body) {
        auto peer = connect(io, server);
        send(peer, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
             std::to_string(body.size()) + "\r\n\r\n" + body);
        return peer;
    };
    auto wait_for_queue = [&](std::size_t wanted) {
        const auto deadline = std::chrono::steady_clock::now() + 2s;
        while (server.accelerator_status().queued != wanted && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(2ms);
        return server.accelerator_status().queued == wanted;
    };

    auto owner = turn("owner");
    require(owner_entered.get_future().wait_for(2s) == std::future_status::ready, "owner never entered");
    auto pending = turn("abandon");
    require(wait_for_queue(1), "waiter never entered the queue");
    pending.close();  // No abortive linger: this sends an ordinary FIN.
    require(wait_for_queue(0) && server.accelerator_status().active == 1,
            "ordinary close did not remove the waiter while the owner was active");

    auto successor = turn("successor");
    require(wait_for_queue(1), "replacement did not take the freed queue slot");
    owner.close();
    require(successor_entered.get_future().wait_for(2s) == std::future_status::ready && owner_cancelled,
            "ordinary close did not cancel the owner before it wrote a reply");
    require(response(successor, 200).body() == "granted" && !abandoned_waiter_ran,
            "the abandoned waiter ran or the live successor did not complete");
}

int main() {
    try {
        WebServer server("127.0.0.1", 0, true);
        server.set_io_threads(1);
        server.set_idle_timeout(500ms);
        server.set_read_timeout(400ms);
        server.set_write_timeout(1s);
        server.start();
        net::io_context io;
        tcp::socket peer(io);
        peer.connect({net::ip::make_address("127.0.0.1"), server.listening_port()});
        send(peer, "OPTIONS / HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost\r\nAccess-Control-Request-Headers: x-test\r\n\r\n");
        beast::flat_buffer buffer;
        http::response<http::string_body> reply;
        http::read(peer, buffer, reply);
        require(reply.result_int() == 200 && !reply.keep_alive(), "preflight must close");
        require(reply[http::field::vary] == "Origin", "preflight lost Vary: Origin");
        require(reply[http::field::access_control_allow_headers] == "x-test", "preflight lost requested headers");
        server.stop();
        request_deadlines();
        stop_during_rejection_drain();
        streaming_handoff(false);
        streaming_handoff(true);
        control_during_two_turns();
        ordinary_close_cancels_before_writing();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
