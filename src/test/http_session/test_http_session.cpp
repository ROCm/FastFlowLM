#include "http_server.hpp"

#include <atomic>
#include <chrono>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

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

// The finishing request hands the accelerator to the FIFO head without releasing it in between;
// the successor is scheduled as soon as it is dequeued, and only an empty queue releases.
void queued_handoff() {
    using Coordinator = AcceleratorRequestCoordinator;
    Coordinator coordinator(2);
    bool held = false;
    const auto acquire = [&] { return !std::exchange(held, true); };
    int releases = 0;
    std::vector<int> ran;
    std::vector<Coordinator::Task> scheduled;
    const auto schedule = [&](Coordinator::Task task) { scheduled.push_back(std::move(task)); };
    const auto release = [&] { ++releases; held = false; };

    require(coordinator.admit([] {}, acquire) == Coordinator::Admission::run_now, "idle accelerator was not granted");
    for (int id : {1, 2})
        require(coordinator.admit([&, id] { ran.push_back(id); }, acquire) == Coordinator::Admission::queued, "waiter not queued");
    require(coordinator.admit([] {}, acquire) == Coordinator::Admission::queue_full, "queue limit ignored");

    coordinator.complete_current(schedule, release);
    require(scheduled.size() == 1 && releases == 0 && held, "successor not scheduled with the accelerator reserved");
    // Dispatched but not yet started: a newcomer still waits behind it.
    require(coordinator.admit([&] { ran.push_back(3); }, acquire) == Coordinator::Admission::queued,
            "newcomer overtook the reserved successor");
    for (std::size_t turn = 0; turn < 3; ++turn) {
        scheduled[turn]();
        coordinator.complete_current(schedule, release);
    }
    require(ran == std::vector<int>{1, 2, 3} && scheduled.size() == 3, "queued requests did not run once each in FIFO order");
    require(releases == 1 && !held && coordinator.empty(), "the empty queue must release exactly once");

    // admit racing the owner's completion: the newcomer either queues and is handed the
    // accelerator, or finds it released and runs now. It is never stranded.
    for (int round = 0; round < 2000; ++round) {
        Coordinator raced;
        std::mutex flag;
        bool in_use = true;
        int round_releases = 0;
        std::vector<Coordinator::Task> handed;
        const auto try_acquire = [&] { std::lock_guard lock(flag); return !std::exchange(in_use, true); };
        std::atomic<int> ready{0};
        Coordinator::Admission admission{};
        std::thread newcomer([&] {
            ++ready;
            while (ready < 2) std::this_thread::yield();
            admission = raced.admit([] {}, try_acquire);
        });
        ++ready;
        while (ready < 2) std::this_thread::yield();
        raced.complete_current([&](Coordinator::Task task) { handed.push_back(std::move(task)); },
                               [&] { std::lock_guard lock(flag); ++round_releases; in_use = false; });
        newcomer.join();
        const bool granted = admission == Coordinator::Admission::run_now && round_releases == 1 && handed.empty();
        const bool queued = admission == Coordinator::Admission::queued && round_releases == 0 && handed.size() == 1;
        require((granted || queued) && in_use && raced.empty(), "admit raced the handoff and stranded or overtook a request");
    }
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
    std::atomic<int> followers{0};
    server.register_handler("POST", "/v1/completions", [&](const auto& request, auto, auto stream, auto, auto token) {
        if (request.body() != "first") ++followers;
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
    while (server.accelerator_status().second == 0 && std::chrono::steady_clock::now() < until)
        std::this_thread::yield();
    bool queued = server.accelerator_status().second == 1;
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
    require(followers == (shutdown ? 0 : 1), shutdown ? "a stopped server started the queued request"
                                                       : "the queued request did not run exactly once");
    require(server.get_active_connections() == 0 && !server.accelerator_status().first && server.get_active_requests() == 0,
            "socket, request or accelerator leaked after producer exit");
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
        queued_handoff();
        request_deadlines();
        stop_during_rejection_drain();
        streaming_handoff(false);
        streaming_handoff(true);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
