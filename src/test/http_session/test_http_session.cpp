#include "http_server.hpp"
#include "adaptive_chat.hpp"

#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <future>
#include <iostream>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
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

// One reply on a socket that may carry more: `buffer` keeps any bytes of the next reply.
http::response<http::string_body> next(tcp::socket& peer, beast::flat_buffer& buffer, int expected) {
    http::response<http::string_body> reply;
    http::read(peer, buffer, reply);
    require(reply.result_int() == static_cast<unsigned>(expected), "unexpected status code");
    return reply;
}

// The server ends the connection now, not at its idle deadline (5 s by default), and sends
// nothing more. A peer that still had unread request bytes may see a reset instead of EOF.
void closed(tcp::socket& peer, beast::flat_buffer& buffer, const char* what, bool reset_ok = false) {
    require(buffer.size() == 0, what);
    const auto start = std::chrono::steady_clock::now();
    char byte;
    beast::error_code ec;
    peer.read_some(net::buffer(&byte, 1), ec);
    require((ec == net::error::eof || (reset_ok && ec == net::error::connection_reset)) &&
            std::chrono::steady_clock::now() - start < 2s, what);
}

http::response<http::string_body> kept(tcp::socket& peer, beast::flat_buffer& buffer, int expected) {
    auto reply = next(peer, buffer, expected);
    require(reply.keep_alive() && reply.count(http::field::connection) == 0, "reply did not keep the connection");
    return reply;
}

// Collects the server's std::cout log while it lives, then passes it on to the real stdout.
class LogCapture : public std::streambuf {
public:
    LogCapture() : previous_(std::cout.rdbuf(this)) {}
    ~LogCapture() override {
        std::cout.rdbuf(previous_);
        previous_->sputn(text_.data(), static_cast<std::streamsize>(text_.size()));
    }
    std::size_t count(std::string_view line) {
        std::lock_guard lock(mutex_);
        std::size_t found = 0;
        for (auto at = text_.find(line); at != std::string::npos; at = text_.find(line, at + line.size())) ++found;
        return found;
    }

protected:
    int_type overflow(int_type ch) override {
        if (!traits_type::eq_int_type(ch, traits_type::eof())) {
            std::lock_guard lock(mutex_);
            text_.push_back(traits_type::to_char_type(ch));
        }
        return traits_type::not_eof(ch);
    }
    std::streamsize xsputn(const char* bytes, std::streamsize size) override {
        std::lock_guard lock(mutex_);
        text_.append(bytes, static_cast<std::size_t>(size));
        return size;
    }

private:
    std::mutex mutex_;
    std::string text_;
    std::streambuf* previous_;
};

http::response<http::string_body> response(tcp::socket& peer, int expected) {
    beast::flat_buffer buffer;
    auto reply = next(peer, buffer, expected);
    require(reply[http::field::connection] == "close", "missing Connection: close");
    closed(peer, buffer, "expected EOF after response");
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
        send(replacement, header + "Connection: close\r\nContent-Length: 1\r\n\r\nb");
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
    send(upload, header + "Connection: close\r\nContent-Length: 5\r\n\r\na");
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
    const auto target = Coordinator::Target::exclusive;
    const auto classify = [target] { return target; };
    int keys[5]{};
    std::vector<int> ran;
    std::vector<Coordinator::Task> scheduled;
    const auto schedule = [&](Coordinator::Task task) { scheduled.push_back(std::move(task)); };
    Coordinator coordinator(schedule, 2);
    const auto enqueue = [&](int id) {
        return coordinator.admit(&keys[id], classify, [&, id](auto, bool) { ran.push_back(id); });
    };

    require(coordinator.admit(&keys[0], classify, [](auto, bool) {}) == Coordinator::Admission::run_now,
            "idle accelerator was not granted");
    for (int id : {1, 2})
        require(enqueue(id) == Coordinator::Admission::queued, "waiter not queued");
    require(enqueue(4) == Coordinator::Admission::queue_full, "queue limit ignored");

    coordinator.complete(target);
    require(scheduled.size() == 1 && coordinator.status().active == 1,
            "successor not scheduled with the accelerator reserved");
    // Dispatched but not yet started: a newcomer still waits behind it.
    require(enqueue(3) == Coordinator::Admission::queued,
             "newcomer overtook the reserved successor");
    for (std::size_t turn = 0; turn < 3; ++turn) {
        require(scheduled.size() == turn + 1, "queued request was not handed off");
        scheduled[turn]();
        coordinator.complete(target);
    }
    require(ran == std::vector<int>{1, 2, 3} && scheduled.size() == 3, "queued requests did not run once each in FIFO order");
    require(!coordinator.status().active && !coordinator.status().queued, "the empty queue must release exactly once");

    // admit racing the owner's completion: the newcomer either queues and is handed the
    // accelerator, or finds it released and runs now. It is never stranded.
    for (int round = 0; round < 2000; ++round) {
        std::vector<Coordinator::Task> handed;
        Coordinator raced([&](auto task) { handed.push_back(std::move(task)); });
        require(raced.admit(&keys[0], classify, [](auto, bool) {}) == Coordinator::Admission::run_now,
                "race setup did not reserve the accelerator");
        std::atomic<int> ready{0};
        Coordinator::Admission admission{};
        std::thread newcomer([&] {
            ++ready;
            while (ready < 2) std::this_thread::yield();
            admission = raced.admit(&keys[1], classify, [](auto, bool) {});
        });
        ++ready;
        while (ready < 2) std::this_thread::yield();
        raced.complete(target);
        newcomer.join();
        const bool granted = admission == Coordinator::Admission::run_now && handed.empty();
        const bool queued = admission == Coordinator::Admission::queued && handed.size() == 1;
        require((granted || queued) && raced.status().active == 1 && !raced.status().queued,
                "admit raced the handoff and stranded or overtook a request");
    }
}

// FLM_MINICPM_V_BATCH: shared leases join while the device is theirs, wait behind an older waiter, stop at the
// limit, and an exclusive turn never runs beside one.
void shared_leases() {
    using Coordinator = AcceleratorRequestCoordinator;
    using Target = Coordinator::Target;
    int keys[10]{};
    std::vector<Coordinator::Task> scheduled;
    std::vector<std::pair<int, bool>> ran;  // id, shared
    Coordinator coordinator([&](Coordinator::Task task) { scheduled.push_back(std::move(task)); }, 10);
    coordinator.set_shared_limit(3);
    const auto shared_npu = [] { return std::optional<Target>(Target::npu); };
    const auto exclusive = [] { return Target::exclusive; };
    const auto share = [&](int id) {
        return coordinator.admit_shared(&keys[id], shared_npu, exclusive,
                                        [&, id](Target, bool, bool shared) { ran.emplace_back(id, shared); });
    };

    require(share(0) == Coordinator::Admission::run_now && share(1) == Coordinator::Admission::run_now,
            "a shared lease did not open or let another join");
    require(coordinator.status().active == 2, "two shared holders not counted");
    require(coordinator.admit(&keys[2], exclusive, [&](Target, bool) { ran.emplace_back(2, false); }) ==
                Coordinator::Admission::queued, "an exclusive turn ran beside a shared lease");
    require(share(3) == Coordinator::Admission::queued, "a shared request overtook an older exclusive waiter");
    coordinator.complete_shared(Target::npu);
    require(scheduled.empty(), "the device was handed on while a shared holder remained");
    coordinator.complete_shared(Target::npu);
    require(scheduled.size() == 1, "the last shared holder did not hand the device to the exclusive waiter");
    scheduled[0]();
    require(ran.back() == std::pair<int, bool>(2, false), "the exclusive waiter did not run");
    coordinator.complete(Target::exclusive);
    require(scheduled.size() == 2, "the shared waiter was not handed the device");
    scheduled[1]();
    require(ran.back() == std::pair<int, bool>(3, true), "the shared waiter did not run shared");

    require(share(4) == Coordinator::Admission::run_now && share(5) == Coordinator::Admission::run_now,
            "joins up to the limit refused");
    require(share(6) == Coordinator::Admission::queued, "the shared limit was ignored");
    coordinator.complete_shared(Target::npu);
    require(scheduled.size() == 3 && coordinator.status().active == 3, "a freed shared place was not handed on");
    scheduled[2]();
    require(ran.back() == std::pair<int, bool>(6, true), "the waiter for a shared place did not run shared");
    for (int i = 0; i < 3; ++i) coordinator.complete_shared(Target::npu);
    require(!coordinator.status().active && !coordinator.status().queued, "the shared lease did not release");

    // no shared device: the request is an ordinary admit()
    require(coordinator.admit_shared(&keys[7], [] { return std::optional<Target>(); }, exclusive,
                                     [&](Target target, bool, bool shared) {
                                         require(target == Target::exclusive && !shared, "fallback was not exclusive");
                                     }) == Coordinator::Admission::run_now, "fallback admit refused");
    coordinator.complete(Target::exclusive);

    // threads: shared and exclusive requests at random; an exclusive turn never overlaps a shared one
    std::mutex handoff_mutex;
    std::vector<Coordinator::Task> handed;
    Coordinator raced([&](Coordinator::Task task) {
        std::lock_guard lock(handoff_mutex);
        handed.push_back(std::move(task));
    }, 100000);
    raced.set_shared_limit(4);
    std::atomic<int> in_shared{0}, in_exclusive{0}, overlaps{0}, finished{0}, refused{0};
    std::mutex done_mutex;
    std::vector<std::pair<Target, bool>> to_complete;
    const auto body = [&](Target target, bool shared) {
        if (shared) ++in_shared; else ++in_exclusive;
        if (in_exclusive > 1 || (in_exclusive > 0 && in_shared > 0) || in_shared > 4) ++overlaps;
        std::this_thread::yield();
        if (shared) --in_shared; else --in_exclusive;
        ++finished;
        if (shared) raced.complete_shared(target); else raced.complete(target);
    };
    constexpr int kThreads = 6, kEach = 300;
    std::vector<std::thread> threads;
    std::vector<int> raced_keys(kThreads * kEach);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            for (int i = 0; i < kEach; ++i) {
                const bool want_shared = (i + t) % 4 != 0;
                const auto admission = raced.admit_shared(&raced_keys[t * kEach + i],
                    [want_shared] { return want_shared ? std::optional<Target>(Target::npu) : std::nullopt; }, exclusive,
                    [&](Target target, bool deferred, bool shared) { if (!deferred) body(target, shared); else {
                        std::lock_guard lock(done_mutex); to_complete.emplace_back(target, shared); } });
                if (admission == Coordinator::Admission::queue_full) ++refused;
                // run what was handed off, on this thread
                for (;;) {
                    std::vector<std::pair<Target, bool>> work;
                    {
                        std::lock_guard lock(handoff_mutex);
                        auto tasks = std::move(handed);
                        handed.clear();
                        for (auto& task : tasks) task();  // records into to_complete
                    }
                    {
                        std::lock_guard lock(done_mutex);
                        work.swap(to_complete);
                    }
                    if (work.empty()) break;
                    for (auto& [target, shared] : work) body(target, shared);
                }
            }
        });
    }
    for (auto& thread : threads) thread.join();
    for (;;) {
        std::vector<std::pair<Target, bool>> work;
        {
            std::lock_guard lock(handoff_mutex);
            auto tasks = std::move(handed);
            handed.clear();
            for (auto& task : tasks) task();
        }
        {
            std::lock_guard lock(done_mutex);
            work.swap(to_complete);
        }
        if (work.empty()) break;
        for (auto& [target, shared] : work) body(target, shared);
    }
    require(refused == 0, "queue full in the race test");
    require(overlaps == 0, "an exclusive turn overlapped a shared lease, or the limit was passed");
    require(finished == kThreads * kEach, "a request was stranded");
    require(!raced.status().active && !raced.status().queued, "the raced coordinator did not drain");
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
    LogCapture log;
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
    send(second, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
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
        require(log.count("Connection operation timed out") == 1, "a stalled response write lost its timeout log");
    }
    require(queued && producer.get(), "producer not queued/cancelled as expected");
    if (shutdown) require(log.count("Connection operation timed out") == 0, "clean shutdown logged a timeout");
    require(followers == (shutdown ? 0 : 1), shutdown ? "a stopped server started the queued request"
                                                       : "the queued request did not run exactly once");
    require(server.get_active_connections() == 0 && !server.accelerator_status().active && server.get_active_requests() == 0,
            "socket, request or accelerator leaked after producer exit");
}

// Use the minimum worker configuration and real TCP/strands. Hold both synthetic
// producers until the client has observed status, overload and an active disconnect.
void control_during_two_turns(const std::string& owner_path, const std::string& peer_path) {
    using Target = AcceleratorRequestCoordinator::Target;
    std::atomic<bool> finish_peer{false}, owner_cancelled{false};
    WebServer server("127.0.0.1", 0, true);
    server.set_io_threads(1);
    server.set_npu_queue_length(1);
    server.set_chat_classifier([](const json& body, bool) { return body.at("model") == "gpu" ? Target::gpu : Target::npu; });
    server.register_handler("GET", "/status", [&](const auto&, auto reply, auto, auto, auto) {
        const auto [active, queued] = server.accelerator_status();
        reply(json{{"active", active}, {"queued", queued}});
    });
    for (const auto& path : std::set{owner_path, peer_path}) server.register_handler("POST", path, [&](const auto&, auto reply, auto stream, auto session, auto token) {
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
        send(peer, "POST " + (std::string_view(model) == "npu" ? owner_path : peer_path) + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
             std::to_string(body.size()) + "\r\n\r\n" + body);
        return peer;
    };
    auto status = [&] {
        auto peer = connect(io, server);
        send(peer, "GET /status HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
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
    const auto refused = response(overflow, 503);
    require(refused[http::field::retry_after] == "1", "queue overload did not answer while both producers were busy");
    require(json::parse(refused.body()).at("error").at("type") ==
            (owner_path == "/v1/messages" ? "overloaded_error" : "service_unavailable_error"), "queue overload in another protocol's words");
    auto browser = connect(io, server);
    send(browser, "OPTIONS " + owner_path + " HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:1\r\nConnection: close\r\n\r\n");
    require(response(browser, 200)[http::field::access_control_allow_origin] == "http://localhost:1", "preflight waited for a busy producer");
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

void ordinary_close_cancels_before_writing(bool dedicated) {
    std::promise<void> owner_entered, successor_entered;
    std::atomic<bool> owner_cancelled{false}, abandoned_waiter_ran{false};
    WebServer server("127.0.0.1", 0, false);
    server.set_io_threads(1);
    server.set_npu_queue_length(1);
    const std::string path = dedicated ? "/v1/chat/completions" : "/v1/completions";
    if (dedicated) {
        server.set_single_local_chat();
        server.set_chat_classifier([](const json&, bool) { return AcceleratorRequestCoordinator::Target::exclusive; });
    }
    server.register_handler("POST", path, [&](const auto& request, auto reply, auto, auto, auto token) {
        const auto body = dedicated ? json::parse(request.body()).at("name").template get<std::string>() : request.body();
        if (body == "owner") {
            owner_entered.set_value();
            const auto deadline = std::chrono::steady_clock::now() + 5s;
            while (!(dedicated ? token->stop_token().stop_requested() : token->cancelled()) &&
                   std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(2ms);
            owner_cancelled = token->cancelled() && token->stop_token().stop_requested() == dedicated;
        } else if (body == "abandon") {
            abandoned_waiter_ran = true;
        } else {
            successor_entered.set_value();
            reply(token->stop_token().stop_requested() ? "stale stop" : "granted");
        }
    });
    server.start();
    net::io_context io;
    auto turn = [&](const std::string& name) {
        auto peer = connect(io, server);
        const auto body = dedicated ? json{{"name", name}}.dump() : name;
        send(peer, "POST " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: " +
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
    if (dedicated) {
        auto overload = turn("overflow");
        const auto busy = response(overload, 503);
        require(busy[http::field::retry_after] == "1" && busy.body().find("NPU") == std::string::npos,
                "dedicated overload must be retryable without claiming an NPU");
    }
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

// One accepted socket carries every kind of complete exchange in order, each with its own
// response state: ordinary and preflight replies, a clean stream, and pipelined requests.
void reuse_one_socket() {
    WebServer server("127.0.0.1", 0, true);
    server.set_io_threads(1);
    server.set_chat_classifier([](const json&, bool) { return AcceleratorRequestCoordinator::Target::npu; });
    server.register_handler("POST", "/v1/chat/completions", [](const auto&, auto reply, auto, auto session, auto) {
        // The parsed body belongs only to the current request, even after a deferred turn.
        reply(session->chat_request.body.is_null() ? "no-body" : "parsed");
    });
    server.register_handler("GET", "/v1/models", [](const auto&, auto reply, auto, auto, auto) {
        reply(json{{"object", "list"}});
    });
    server.register_handler("POST", "/echo", [](const auto& request, auto reply, auto, auto, auto) {
        reply(request.body());
    });
    std::mutex token_mutex;
    std::shared_ptr<CancellationToken> stream_token;
    // The producer keeps running after its final chunk; nothing it writes then reaches the next reply.
    server.register_handler("POST", "/v1/completions", [&](const auto&, auto, auto stream, auto, auto token) {
        {
            std::lock_guard lock(token_mutex);
            stream_token = token;
        }
        stream("a", false);
        stream("b", true);
        std::this_thread::sleep_for(200ms);
        stream("late", true);
    });
    server.start();
    net::io_context io;
    auto peer = connect(io, server);
    beast::flat_buffer buffer;
    std::set<std::string> ids;
    std::size_t v1 = 0;
    const auto id = [&](const auto& reply) {
        require(!reply["x-request-id"].empty(), "a /v1 reply has no request ID");
        ids.emplace(reply["x-request-id"]);
        ++v1;
    };
    send(peer, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:1\r\n\r\n");
    const auto first = kept(peer, buffer, 200);
    require(first[http::field::access_control_allow_origin] == "http://localhost:1", "first request lost its CORS");
    id(first);
    send(peer, "OPTIONS /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:2\r\n"
               "Access-Control-Request-Headers: x-test\r\n\r\n");
    const auto preflight = kept(peer, buffer, 200);
    require(preflight[http::field::access_control_allow_origin] == "http://localhost:2" &&
            preflight[http::field::access_control_allow_headers] == "x-test" &&
            preflight[http::field::vary] == "Origin" && preflight.body().empty(), "preflight changed");
    id(preflight);
    send(peer, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n"
               "POST /echo HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1\r\n\r\n1"
               "POST /echo HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1\r\n\r\n2");
    const auto streamed = kept(peer, buffer, 200);
    require(streamed.chunked() && streamed.body() == "ab", "clean stream changed");
    require(streamed.count(http::field::access_control_allow_origin) == 0, "a reply kept an earlier request's CORS");
    id(streamed);
    require(kept(peer, buffer, 200).body() == "1" && kept(peer, buffer, 200).body() == "2",
            "pipelined requests were not answered in order");
    // The next request was read, so the stream's watcher was retired with its token.
    const auto retired = [&] {
        std::lock_guard lock(token_mutex);
        return stream_token && stream_token->completed() && !stream_token->cancelled();
    };
    require(retired(), "a reused connection did not retire the finished stream's token");
    const std::string chat = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                             "Content-Type: application/json\r\nContent-Length: ";
    send(peer, chat + "2\r\n\r\n{}" + chat + "0\r\n\r\n");
    const auto parsed = kept(peer, buffer, 200);
    const auto empty = kept(peer, buffer, 200);
    require(parsed.body() == "parsed" && empty.body() == "no-body", "reused Chat retained a prior parsed body");
    id(parsed);
    id(empty);
    for (int served = 7; served < 99; ++served) {
        send(peer, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        id(kept(peer, buffer, 200));
    }
    require(server.get_active_connections() == 1, "requests were not served on one connection");
    send(peer, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    const auto last = next(peer, buffer, 200);
    require(last[http::field::connection] == "close", "the 100th request did not announce close");
    id(last);
    closed(peer, buffer, "the 100th reply did not close the connection");
    require(retired(), "closing the connection cancelled an earlier request's token");
    require(ids.size() == v1, "a connection repeated a request ID");
    auto again = connect(io, server);
    beast::flat_buffer again_buffer;
    send(again, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    kept(again, again_buffer, 200);
    const auto start = std::chrono::steady_clock::now();
    server.stop();  // the connection is idle between requests
    require(std::chrono::steady_clock::now() - start < 2s, "stop waited for an idle connection");
    closed(again, again_buffer, "stop left an idle connection open");
    require(server.get_active_connections() == 0, "stop leaked a connection slot");
}

// Whatever cannot end cleanly, or was asked to, ends its connection: the next request is not read.
void close_matrix() {
    WebServer server("127.0.0.1", 0, true);
    server.set_io_threads(1);
    server.set_max_requests_per_connection(2);
    server.register_handler("GET", "/ok", [](const auto&, auto reply, auto, auto, auto) { reply("ok"); });
    server.register_handler("POST", "/v1/completions", [](const auto& request, auto, auto stream, auto session, auto token) {
        const std::string how = request.body();
        stream("data: a\n\n", false);
        if (how == "abort") throw std::runtime_error("failed mid-stream");
        if (how == "cancel") token->cancel();             // the client went away or /api/cancel
        if (how == "error") session->close_after_reply();  // a protocol error event, then a normal end
        stream("data: [DONE]\n\n", true);
        if (how == "late") throw std::runtime_error("failed after the final chunk");
    });
    server.start();
    net::io_context io;
    const std::string get = "GET /ok HTTP/1.1\r\nHost: localhost\r\n";
    const auto exchange = [&](const std::string& bytes) {
        auto peer = connect(io, server);
        send(peer, bytes);
        return peer;
    };
    {
        beast::flat_buffer buffer;
        auto peer = exchange(get + "Connection: close\r\n\r\n" + get + "\r\n");
        require(next(peer, buffer, 200)[http::field::connection] == "close", "client close not announced");
        closed(peer, buffer, "client close kept the connection", true);
    }
    for (const std::string option : {"", "Connection: keep-alive\r\n"}) {
        beast::flat_buffer buffer;
        auto peer = exchange("GET /ok HTTP/1.0\r\nHost: localhost\r\n" + option + "\r\n");
        require(!next(peer, buffer, 200).keep_alive(), "an HTTP/1.0 reply kept the connection");
        closed(peer, buffer, "an HTTP/1.0 exchange kept the connection");
    }
    {
        beast::flat_buffer buffer;
        auto peer = exchange(get + "\r\n" + get + "\r\n");
        kept(peer, buffer, 200);
        require(next(peer, buffer, 200)[http::field::connection] == "close", "the request cap did not announce close");
        closed(peer, buffer, "the request cap kept the connection");
    }
    {
        beast::flat_buffer buffer;
        auto peer = exchange("GET /missing HTTP/1.1\r\nHost: localhost\r\n\r\n" + get + "\r\n");
        require(next(peer, buffer, 404)[http::field::connection] == "close", "an error did not announce close");
        closed(peer, buffer, "an error reply kept the connection", true);
    }
    for (const std::string how : {"ok", "abort", "cancel", "error", "late"}) {
        beast::flat_buffer buffer;
        auto peer = exchange("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                             std::to_string(how.size()) + "\r\n\r\n" + how + get + "\r\n");
        const auto reply = kept(peer, buffer, 200);  // the outcome is not known when the headers go out
        require(reply.body().starts_with("data: a\n\n") && reply.body().ends_with("data: [DONE]\n\n"),
                "the stream did not end with [DONE]");
        if (how == "ok") {
            require(next(peer, buffer, 200)[http::field::connection] == "close", "a clean stream was not reused");
            closed(peer, buffer, "the request cap kept the connection");
        } else {
            closed(peer, buffer, ("a stream that ended with '" + how + "' kept the connection").c_str(), true);
        }
    }
    server.stop();
}

// The header deadline restarts once a reply is written and its handler returned; handling does not
// count against it, but partial headers do. An idle connection holds its slot until then. Only a
// reused connection without a byte of its next request expires unlogged; every expiry closes it.
void idle_between_requests() {
    LogCapture log;  // outlives the server's threads
    WebServer server("127.0.0.1", 0, true);
    server.set_io_threads(2);
    server.set_max_connections(1);
    server.set_idle_timeout(500ms);
    server.set_read_timeout(500ms);
    std::promise<bool> noticed;
    server.register_handler("GET", "/ok", [](const auto&, auto reply, auto, auto, auto) { reply("ok"); });
    server.register_handler("POST", "/echo", [](const auto& request, auto reply, auto, auto, auto) {
        reply(request.body());
    });
    server.register_handler("GET", "/slow", [](const auto&, auto reply, auto, auto, auto) {
        std::this_thread::sleep_for(800ms);
        reply("slow");
    });
    server.register_handler("GET", "/wait", [&](const auto&, auto reply, auto, auto, auto token) {
        for (int i = 0; i < 300 && !token->cancelled(); ++i) std::this_thread::sleep_for(10ms);
        noticed.set_value(token->cancelled());
        reply("gone");
    });
    server.start();
    net::io_context io;
    const auto released = [&] {
        const auto until = std::chrono::steady_clock::now() + 2s;
        while (server.get_active_connections() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(10ms);
        return server.get_active_connections() == 0;
    };
    const auto timeouts = [&] { return log.count("Connection operation timed out"); };
    // For a header or body already in progress, the timeout is logged before closing.
    const auto expired = [&](std::size_t before, bool logged, const char* what) {
        require(released(), what);
        require(timeouts() - before == (logged ? 1u : 0u), what);
    };
    {
        auto peer = connect(io, server);
        beast::flat_buffer buffer;
        send(peer, "GET /slow HTTP/1.1\r\nHost: localhost\r\n\r\n");
        require(kept(peer, buffer, 200).body() == "slow", "slow reply changed");
        send(peer, "GET /ok HTTP/1.1\r\nHost: localhost\r\n\r\n");
        require(kept(peer, buffer, 200).body() == "ok", "handling time counted against the next header");
        const auto start = std::chrono::steady_clock::now();
        const auto before = timeouts();
        auto other = connect(io, server);
        send(other, "GET /ok HTTP/1.1\r\nHost: localhost\r\n\r\n");
        response(other, 503);  // the idle connection still holds the only slot
        other.close();  // ends the rejection's drain now, not at its own 5 s deadline
        char byte;
        beast::error_code ec;
        peer.read_some(net::buffer(&byte, 1), ec);
        const auto idle = std::chrono::steady_clock::now() - start;
        require(ec == net::error::eof && idle > 300ms && idle < 2s, "idle connection did not end at its deadline");
        auto replacement = connect(io, server);
        send(replacement, "GET /ok HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        response(replacement, 200);
        expired(before, false, "an idle reused connection kept its slot or logged its expected expiry");
    }
    {
        auto peer = connect(io, server);
        beast::flat_buffer buffer;
        send(peer, "GET /ok HTTP/1.1\r\nHost: localhost\r\n\r\n");
        kept(peer, buffer, 200);
        const auto before = timeouts();
        const auto start = std::chrono::steady_clock::now();
        send(peer, "GET /ok HTTP/1.1\r\n");
        std::this_thread::sleep_for(250ms);
        send(peer, "X-Example: test");
        char byte;
        beast::error_code ec;
        peer.read_some(net::buffer(&byte, 1), ec);
        require(ec == net::error::eof && std::chrono::steady_clock::now() - start < 680ms,
                "partial-header progress restarted the next request's deadline");
        expired(before, true, "a partial next header kept its slot or lost its timeout log");
    }
    // One unparsed byte or a body in progress is not an idle pool entry: still logged.
    for (const std::string bytes : {"G", "POST /echo HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\n\r\na"}) {
        auto peer = connect(io, server);
        beast::flat_buffer buffer;
        send(peer, "GET /ok HTTP/1.1\r\nHost: localhost\r\n\r\n");
        kept(peer, buffer, 200);
        const auto before = timeouts();
        send(peer, bytes);
        expired(before, true, ("a reused connection lost its timeout log after '" + bytes.substr(0, 16) + "'").c_str());
    }
    {
        auto peer = connect(io, server);
        beast::flat_buffer buffer;
        const auto before = timeouts();
        send(peer, "GET /ok HTTP/1.1\r\nHost: localhost\r\n\r\nG");
        kept(peer, buffer, 200);
        expired(before, true, "a pipelined partial header was mistaken for an idle connection");
    }
    {
        const auto before = timeouts();
        auto peer = connect(io, server);  // the first header never arrives
        const auto until = std::chrono::steady_clock::now() + 2s;
        while (!server.get_active_connections() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(1ms);
        require(server.get_active_connections() == 1, "the first-header connection was not admitted");
        expired(before, true, "a first-header timeout lost its log");
    }
    {
        auto peer = connect(io, server);
        beast::flat_buffer buffer;
        send(peer, "GET /ok HTTP/1.1\r\nHost: localhost\r\n\r\n");
        kept(peer, buffer, 200);
        send(peer, "GET /wait HTTP/1.1\r\nHost: localhost\r\n\r\n");
        std::this_thread::sleep_for(100ms);
        peer.close();
        require(noticed.get_future().get(), "a reused connection did not notice its client leave");
        require(released(), "a client that left kept its slot");
    }
    server.stop();
}

// A client may close as soon as it has its reply, while the worker that wrote it is still returning,
// so its FIN reaches the idle disconnect watcher. The next header read must still see that EOF
// and free the slot now, not at the idle deadline.
void close_right_after_reply() {
    WebServer server("127.0.0.1", 0, true);
    server.set_io_threads(1);
    server.set_idle_timeout(5s);
    server.register_handler("POST", "/v1/chat/completions", [](const auto&, auto reply, auto, auto, auto) {
        reply("ok");
        std::this_thread::sleep_for(100ms);
    });
    server.start();
    net::io_context io;
    for (int i = 0; i < 5; ++i) {
        auto peer = connect(io, server);
        beast::flat_buffer buffer;
        send(peer, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
        kept(peer, buffer, 200);
        peer.close();
        const auto until = std::chrono::steady_clock::now() + 2s;
        while (server.get_active_connections() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(10ms);
        require(server.get_active_connections() == 0, "a client that closed after its reply kept its slot until the idle deadline");
    }
    server.stop();
}

void route_header_isolation() {
    using Target = AcceleratorRequestCoordinator::Target;
    WebServer server("127.0.0.1", 0, true);
    server.set_io_threads(1);
    server.set_chat_classifier([](const json& body, bool) {
        return body.value("model", "") == "gpu" ? Target::gpu : Target::npu;
    });
    std::barrier both_in(2);
    server.register_handler("POST", "/v1/chat/completions", [&](const auto&, auto reply, auto stream, auto session, auto) {
        const json& body = session->chat_request.body;
        const std::string mode = body.value("mode", "named");
        if (mode == "routed_json") {
            session->set_route_header(body.at("rule").get<std::string>());
            if (body.contains("warning")) session->set_warning_header(body.at("warning").get<std::string>());
            if (body.value("sync", false)) both_in.arrive_and_wait();
            reply(json{{"model", body.at("model")}});
        } else if (mode == "routed_sse") {
            session->set_route_header(body.at("rule").get<std::string>());
            if (body.contains("warning")) session->set_warning_header(body.at("warning").get<std::string>());
            stream(json("data: {\"ok\":true}\n\n"), false);
            stream(json("data: [DONE]\n\n"), true);
        } else if (mode == "routed_err") {
            session->set_route_header("should-not-emit");
            session->set_warning_header("should-not-emit-warning");
            reply(flm::error_model::make_error(400, "bad request", "messages"));
        } else {
            reply(json{{"model", body.value("model", "named")}});
        }
    });
    server.start();
    net::io_context io;
    auto post_chat = [&](const json& payload, const std::string& origin = "") {
        auto peer = connect(io, server);
        const std::string body = payload.dump();
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\n";
        if (!origin.empty()) req += "Origin: " + origin + "\r\n";
        req += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        send(peer, req);
        return peer;
    };

    // Concurrent routed requests with different rules must not cross-contaminate.
    auto p1 = post_chat({{"model", "npu"}, {"mode", "routed_json"}, {"rule", "warm-default"}, {"sync", true}}, "http://localhost:3000");
    auto p2 = post_chat({{"model", "gpu"}, {"mode", "routed_json"}, {"rule", "hard-largest"}, {"sync", true}}, "http://localhost:3000");
    auto r1 = response(p1, 200);
    auto r2 = response(p2, 200);
    require(r1["x-flm-route"] == "warm-default" && !r1["x-request-id"].empty(), "p1 route header wrong");
    require(r2["x-flm-route"] == "hard-largest" && !r2["x-request-id"].empty(), "p2 route header wrong");
    require(std::string(r1[http::field::access_control_expose_headers]).find("x-flm-route") != std::string::npos,
            "allowed origin did not expose x-flm-route on JSON");
    require(std::string(r1[http::field::access_control_expose_headers]).find("x-request-id") != std::string::npos,
            "allowed origin lost x-request-id exposure");

    // SSE routed success carries x-flm-route and exposes it for allowed origin.
    {
        auto peer = post_chat({{"model", "npu"}, {"mode", "routed_sse"}, {"rule", "rules-only"}}, "http://localhost:3000");
        auto reply = response(peer, 200);
        require(reply["x-flm-route"] == "rules-only", "SSE missing x-flm-route");
        require(std::string(reply[http::field::access_control_expose_headers]).find("x-flm-route") != std::string::npos,
                "allowed origin did not expose x-flm-route on SSE");
    }

    // Error and named requests must never emit x-flm-route or x-flm-warning.
    {
        auto peer = post_chat({{"model", "npu"}, {"mode", "routed_err"}}, "http://localhost:3000");
        auto reply = response(peer, 400);
        require(reply.count("x-flm-route") == 0, "error emitted x-flm-route");
        require(reply.count("x-flm-warning") == 0, "error emitted x-flm-warning");
        require(std::string(reply[http::field::access_control_expose_headers]).find("x-flm-route") == std::string::npos,
                "error exposed x-flm-route");
        require(std::string(reply[http::field::access_control_expose_headers]).find("x-flm-warning") == std::string::npos,
                "error exposed x-flm-warning");
    }
    // WP-75: x-flm-warning sanitizes CR/LF, exposes via CORS on 200, and clears on keep-alive reuse.
    {
        auto peer = connect(io, server);
        const std::string body1 = json{{"model", "npu"}, {"mode", "routed_json"}, {"rule", "single-candidate"},
                                       {"warning", "thinking_budget_ignored: ok\r\nInjected: bad"}}.dump();
        send(peer, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:3000\r\n"
                   "Content-Type: application/json\r\nContent-Length: " + std::to_string(body1.size()) + "\r\n\r\n" + body1);
        beast::flat_buffer buf;
        auto rep1 = kept(peer, buf, 200);
        require(rep1["x-flm-warning"] == "thinking_budget_ignored: okInjected: bad",
                "x-flm-warning did not sanitize CR/LF cleanly");
        require(rep1.count("Injected") == 0, "x-flm-warning injected header");
        require(std::string(rep1[http::field::access_control_expose_headers]).find("x-flm-warning") != std::string::npos,
                "allowed origin did not expose x-flm-warning");

        const std::string body2 = json{{"model", "npu"}, {"mode", "named"}}.dump();
        send(peer, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:3000\r\n"
                   "Content-Type: application/json\r\nContent-Length: " + std::to_string(body2.size()) + "\r\n\r\n" + body2);
        auto rep2 = kept(peer, buf, 200);
        require(rep2.count("x-flm-route") == 0 && rep2.count("x-flm-warning") == 0,
                "keep-alive follow-up leaked x-flm-route or x-flm-warning");
        require(std::string(rep2[http::field::access_control_expose_headers]).find("x-flm-warning") == std::string::npos,
                "keep-alive follow-up exposed x-flm-warning");
    }
    {
        auto peer = post_chat({{"model", "npu"}, {"mode", "named"}}, "http://localhost:3000");
        auto reply = response(peer, 200);
        require(reply.count("x-flm-route") == 0, "named request emitted x-flm-route");
        require(std::string(reply[http::field::access_control_expose_headers]).find("x-flm-route") == std::string::npos,
                "named request exposed x-flm-route");
    }
    server.stop();
}

// Chat Completions, Messages and Responses are admitted alike: one turn for each device, two at once.
constexpr const char* kChatPaths[] = {"/v1/chat/completions", "/v1/messages", "/v1/responses"};

tcp::socket post_turn(net::io_context& io, const WebServer& server, const std::string& target, const std::string& body,
                      const std::string& headers = "Connection: close\r\nContent-Type: application/json\r\n") {
    auto peer = connect(io, server);
    send(peer, "POST " + target + " HTTP/1.1\r\nHost: localhost\r\n" + headers + "Content-Length: " +
                   std::to_string(body.size()) + "\r\n\r\n" + body);
    return peer;
}

void every_protocol_pair_overlaps() {
    using Target = AcceleratorRequestCoordinator::Target;
    WebServer server("127.0.0.1", 0, false);
    server.set_io_threads(1);
    // Only Chat Completions has a `backend` field; a classifier that is told otherwise gives no device here.
    server.set_chat_classifier([](const json& body, bool backend_field) {
        if (backend_field != (body.at("path") == kChatPaths[0])) return Target::exclusive;
        return body.at("model") == "gpu" ? Target::gpu : Target::npu;
    });
    std::mutex mutex;
    std::condition_variable entered;
    int inside = 0;
    for (const char* path : kChatPaths) {
        server.register_handler("POST", path, [&](const auto& request, auto reply, auto stream, auto session, auto) {
            const json body = take_request_body(request, session);
            std::unique_lock lock(mutex);
            ++inside;
            entered.notify_all();
            const bool met = entered.wait_for(lock, 2s, [&] { return inside == 2; });
            const json result = {{"model", body.at("model")}, {"target", static_cast<int>(session->chat_request.target)}, {"met", met}};
            if (body.at("stream")) stream(result.dump(), true);
            else reply(result);
        });
    }
    server.start();
    net::io_context io;
    for (const std::string npu_path : kChatPaths) for (const std::string gpu_path : kChatPaths) for (const bool gpu_first : {false, true}) {
        inside = 0;
        // One of the two streams, and one pass spells the paths as some clients do.
        const auto turn = [&](bool gpu) {
            const auto& path = gpu ? gpu_path : npu_path;
            return post_turn(io, server, gpu_first ? path + (gpu ? "/" : "?beta=true") : path,
                             json{{"model", gpu ? "gpu" : "npu"}, {"path", path}, {"stream", gpu == gpu_first}}.dump());
        };
        auto first = turn(gpu_first), second = turn(!gpu_first);
        for (auto* peer : {&first, &second}) {
            const auto got = json::parse(response(*peer, 200).body());
            require(got.at("met") == true, ("turns did not overlap: " + npu_path + " + " + gpu_path).c_str());
            require(got.at("target") == static_cast<int>(got.at("model") == "gpu" ? Target::gpu : Target::npu), "wrong device");
        }
    }
    server.stop();
}

// Each request on a kept connection gets its own device, lease and body; only Chat Completions joins a batch.
void one_socket_cycles_protocols() {
    using Target = AcceleratorRequestCoordinator::Target;
    WebServer server("127.0.0.1", 0, false);
    server.set_io_threads(1);
    server.set_chat_classifier([](const json& body, bool) { return body.at("model") == "gpu" ? Target::gpu : Target::npu; });
    server.set_chat_batch([](const json&) { return std::optional<Target>(Target::npu); }, 2);
    for (const std::string path : {kChatPaths[0], kChatPaths[1], kChatPaths[2], "/v1/completions"}) {
        server.register_handler("POST", path, [path](const auto& request, auto reply, auto, auto session, auto) {
            const auto& chat = session->chat_request;
            const json seen = {static_cast<int>(chat.target), chat.batched, chat.parsed};
            reply(json{{"seen", seen}, {"model", take_request_body(request, session).at("model")}});
        });
    }
    server.start();
    net::io_context io;
    auto peer = connect(io, server);
    beast::flat_buffer buffer;
    const std::string typed = "Content-Type: application/json\r\n";
    const auto ask = [&](const std::string& path, const char* model, const std::string& headers, Target target, bool batched, bool parsed) {
        const auto body = json{{"model", model}}.dump();
        send(peer, "POST " + path + " HTTP/1.1\r\nHost: localhost\r\n" + headers + "Content-Length: " +
                       std::to_string(body.size()) + "\r\n\r\n" + body);
        require(json::parse(kept(peer, buffer, 200).body()) ==
                    json{{"seen", {static_cast<int>(target), batched, parsed}}, {"model", model}},
                (path + " was admitted or read as another request").c_str());
    };
    ask("/v1/messages", "gpu", typed, Target::gpu, false, true);
    ask("/v1/completions", "npu", typed, Target::exclusive, false, true);
    ask("/v1/responses", "npu", typed, Target::npu, false, true);
    ask("/v1/chat/completions", "npu", typed, Target::npu, true, true);
    ask("/v1/messages", "npu", "", Target::npu, false, true);  // read once, whatever its Content-Type
    ask("/v1/responses", "gpu", "", Target::gpu, false, true);
    server.stop();
}

// Turns that hold their device until released or cancelled, and the order in which they ended.
struct HeldTurns {
    using Target = AcceleratorRequestCoordinator::Target;
    std::atomic<bool> release{false};
    std::atomic<int> cancelled{0};
    std::mutex mutex;
    std::vector<std::string> ended;
    WebServer server{"127.0.0.1", 0, false};
    net::io_context io;

    HeldTurns() {
        server.set_io_threads(1);
        server.set_chat_classifier([](const json& body, bool) { return body.at("model") == "gpu" ? Target::gpu : Target::npu; });
        for (const std::string path : {kChatPaths[0], kChatPaths[1], kChatPaths[2], "/v1/completions"}) {
            server.register_handler("POST", path, [this](const auto& request, auto, auto stream, auto session, auto token) {
                const std::string name = take_request_body(request, session).at("name");
                stream("begin", false);
                const auto until = std::chrono::steady_clock::now() + 5s;
                while (!release && !token->cancelled() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(2ms);
                if (token->cancelled()) ++cancelled;
                std::lock_guard lock(mutex);
                ended.push_back(name);
                stream("end", true);
            });
        }
        server.start();
    }
    tcp::socket turn(const std::string& path, const char* model, const char* name) {
        return post_turn(io, server, path, json{{"model", model}, {"name", name}}.dump());
    }
    bool reached(unsigned active, std::size_t queued) {
        const auto until = std::chrono::steady_clock::now() + 2s;
        for (;;) {
            const auto status = server.accelerator_status();
            if (status.active == active && status.queued == queued) return true;
            if (std::chrono::steady_clock::now() > until) return false;
            std::this_thread::sleep_for(2ms);
        }
    }
};

// What needs both devices, or cannot be read, waits for both turns and disturbs neither; later turns stay behind it.
void exclusive_turns_and_bad_bodies_wait() {
    HeldTurns held;
    auto npu = held.turn("/v1/messages", "npu", "npu");
    auto gpu = held.turn("/v1/responses", "gpu", "gpu");
    require(held.reached(2, 0), "the two protocols did not run together");
    auto text = held.turn("/v1/completions", "npu", "text");
    require(held.reached(2, 1), "a text completion did not wait");
    std::vector<tcp::socket> bad;
    for (const char* path : {"/v1/messages", "/v1/responses"})
        for (const char* body : {"{\"model\"", ""}) bad.push_back(post_turn(held.io, held.server, path, body));
    require(held.reached(2, 5), "unreadable requests did not wait");
    auto later = held.turn("/v1/responses", "gpu", "later");
    require(held.reached(2, 6), "a later turn overtook the exclusive ones");
    held.release = true;
    for (auto* peer : {&npu, &gpu, &text, &later}) require(response(*peer, 200).body() == "beginend", "a turn was disturbed");
    for (std::size_t i = 0; i < bad.size(); ++i) {
        const auto error = json::parse(response(bad[i], 400).body());
        require(error.at("error").at("type") == "invalid_request_error" && error.contains("type") == (i < 2),
                "an unreadable body got another protocol's error");
    }
    require(held.ended.size() == 4 && held.ended[2] == "text" && held.ended[3] == "later" && !held.cancelled,
            "the exclusive turn did not run between the parallel ones");
    held.server.stop();
}

void stop_during_two_protocols() {
    HeldTurns held;
    auto npu = held.turn("/v1/messages", "npu", "npu");
    auto gpu = held.turn("/v1/responses", "gpu", "gpu");
    require(held.reached(2, 0), "the two protocols did not run together");
    const auto start = std::chrono::steady_clock::now();
    held.server.stop();
    require(std::chrono::steady_clock::now() - start < 2s && held.cancelled == 2, "stop did not cancel both turns");
    require(!held.server.accelerator_status().active && !held.server.get_active_requests() && !held.server.get_active_connections(),
            "stop left a turn, request or connection behind");
}

// SOL-04: A slow optional d3 decision turn runs on turn_workers_ (while holding the exclusive
// decision lease) so general workers_ remain free to answer /health immediately.
void async_decision_does_not_block_control() {
    WebServer server("127.0.0.1", 0, true);
    server.set_io_threads(2);
    server.set_idle_timeout(2s);
    server.set_read_timeout(2s);
    server.set_write_timeout(2s);
    server.set_chat_classifier([](const json&, bool) { return AcceleratorRequestCoordinator::Target::npu; });
    server.register_handler("GET", "/health", [](const auto&, auto reply, auto, auto, auto) {
        reply(json{{"status", "ok"}});
    });
    std::atomic<bool> decision_entered{false};
    std::atomic<bool> release_decision{false};
    server.set_chat_prepare([&](WebServer::ChatRequestState& chat, const std::shared_ptr<CancellationToken>& token,
                                std::function<void(std::optional<json>, bool)> done) {
        if (chat.body.value("model", "") != "auto") {
            done(std::nullopt, false);
            return false;
        }
        require(server.try_acquire_decision_turn(), "expected idle exclusive decision lease");
        AcceleratorRequestCompletionGuard acquire_guard([&] { server.release_decision_turn(); });
        auto lease_guard = std::make_shared<AcceleratorRequestCompletionGuard>(std::move(acquire_guard));
        auto done_sp = std::make_shared<decltype(done)>(std::move(done));
        const bool posted = server.post_turn_work([&chat, &decision_entered, &release_decision, token, lease_guard, done_sp] {
            if (token && token->cancelled()) {
                lease_guard->complete();
                (*done_sp)(std::nullopt, true);
                return;
            }
            decision_entered.store(true);
            while (!release_decision.load()) std::this_thread::sleep_for(5ms);
            lease_guard->complete();
            chat.body["model"] = "npu";
            chat.auto_routed = true;
            chat.routed_rule = "hard-largest";
            (*done_sp)(std::nullopt, true);
        });
        require(posted, "post_turn_work failed");
        return true;
    });
    server.register_handler("POST", "/v1/chat/completions", [](const auto&, auto reply, auto, auto session, auto) {
        if (session->chat_request.auto_routed) session->set_route_header(session->chat_request.routed_rule);
        reply(json{{"model", session->chat_request.body.at("model")}});
    });
    server.start();
    net::io_context io;
    auto chat_peer = connect(io, server);
    const std::string body = json{{"model", "auto"}}.dump();
    send(chat_peer, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\n\r\n" + body);
    const auto wait_start = std::chrono::steady_clock::now();
    while (!decision_entered.load()) {
        require(std::chrono::steady_clock::now() - wait_start < 2s, "async decision never started on turn_workers_");
        std::this_thread::sleep_for(2ms);
    }
    // While the decision turn is held on turn_workers_, /health must still reply immediately.
    auto health_peer = connect(io, server);
    send(health_peer, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    auto health_reply = response(health_peer, 200);
    require(health_reply.body().find("\"ok\"") != std::string::npos, "health failed during async decision");

    release_decision.store(true);
    beast::flat_buffer buffer;
    auto chat_reply = kept(chat_peer, buffer, 200);
    require(chat_reply["x-flm-route"] == "hard-largest", "async routed chat missing x-flm-route");
    const std::string named = json{{"model", "npu"}}.dump();
    send(chat_peer, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
                    std::to_string(named.size()) + "\r\n\r\n" + named);
    const auto named_reply = kept(chat_peer, buffer, 200);
    require(named_reply.count("x-flm-route") == 0 && named_reply["x-request-id"] != chat_reply["x-request-id"],
            "named request inherited state from the async routed request");
    server.stop();

    // After stop(), post_turn_work must return false and an owning guard must release cleanly.
    require(server.try_acquire_decision_turn(), "expected free lease after stop");
    {
        AcceleratorRequestCompletionGuard guard([&] { server.release_decision_turn(); });
        bool ran = false;
        require(!server.post_turn_work([&] { ran = true; }), "post_turn_work succeeded after stop");
        require(!ran, "post_turn_work ran task after stop");
    }
    require(server.try_acquire_decision_turn(), "lease leaked on failed post_turn_work");
    server.release_decision_turn();
}

// The server parses a request body once, before the route runs: the route takes that parse
// (take_request_body) instead of making its own, a malformed body still reaches the route that
// wants JSON as a 400, and a route that takes any body still sees it whole.
void body_parsed_once() {
    WebServer server("127.0.0.1", 0, true);
    server.set_io_threads(1);
    server.register_handler("POST", "/v1/completions", [](const auto& request, auto reply, auto, auto session, auto) {
        const bool server_parsed = session->chat_request.parsed;
        json body = take_request_body(request, session);
        reply(json{{"model", body.at("model")},
                   {"server_parsed", server_parsed},
                   {"handed_over", session->chat_request.body.is_null()}});
    });
    server.register_handler("POST", "/echo", [](const auto& request, auto reply, auto, auto, auto) {
        reply(request.body());
    });
    server.start();
    net::io_context io;
    const auto post = [&](const char* path, const char* content_type, const std::string& body, int expected) {
        auto peer = connect(io, server);
        send(peer, std::string("POST ") + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n" +
                       "Content-Type: " + content_type + "\r\nContent-Length: " +
                       std::to_string(body.size()) + "\r\n\r\n" + body);
        return response(peer, expected).body();
    };

    const json taken = json::parse(post("/v1/completions", "application/json", R"({"model": "m"})", 200));
    require(taken.at("model") == "m", "the route did not get the body the server parsed");
    require(taken.at("server_parsed") == true, "the server did not parse the body before the route");
    require(taken.at("handed_over") == true, "the parsed body was copied, not handed to the route");

    post("/v1/completions", "application/json", "{\"model\"", 400);  // malformed: the route's 400
    require(post("/echo", "text/plain", "not json", 200) == "not json", "a raw body did not reach its route");
    server.stop();
}

// A cancel request names another request, not itself. The handler must also
// see the exact body that was checked before entering the exclusive queue.
void cancel_active_chat(bool dedicated, bool shutdown = false) {
    struct Catalog {
        std::string rectify_model_tag(const std::string& id) const { return id == "demo" ? "demo:local" : id; }
    };
    std::promise<std::shared_ptr<CancellationToken>> entered;
    auto owner = entered.get_future();
    std::atomic<bool> handed_over{false};
    std::atomic<int> chat_entries{0};
    std::atomic<std::size_t> discovery_active_requests{0};
    WebServer server("127.0.0.1", 0, false);
    if (dedicated) {
        server.set_single_local_chat();
        server.set_npu_queue_length(0);
    }
    server.set_io_threads(1);
    server.set_chat_classifier([](const json&, bool) { return AcceleratorRequestCoordinator::Target::exclusive; });
    server.set_chat_prepare([dedicated](auto& chat, const auto&, auto done) {
        if (dedicated) {
            done(flm::qwen4::adaptive::check_text_chat(chat.body, Catalog{}, "demo:local"), false);
        } else {
            chat.body["checked"] = true;
            done(std::nullopt, false);
        }
        return false;
    });
    server.register_handler("POST", "/v1/chat/completions",
        [&](const auto& req, auto reply, auto, auto session, auto token) {
            ++chat_entries;
            const auto body = take_request_body(req, session);
            handed_over = dedicated ? body.value("model", "") == "demo:local" : body.contains("checked");
            entered.set_value(token);
            const auto until = std::chrono::steady_clock::now() + 5s;
            while (!token->cancelled() && std::chrono::steady_clock::now() < until)
                std::this_thread::sleep_for(2ms);
            reply("finished");
        });
    server.register_handler("POST", "/api/cancel",
        [&](const auto& req, auto reply, auto, auto session, auto) {
            const json body = take_request_body(req, session);
            reply(json{{"cancelled", server.cancel_request(body.at("request_id").get<std::string>())}});
        });
    const auto echo = [&](const auto&, auto reply, auto, auto, auto) {
        discovery_active_requests = server.get_active_requests();
        reply("reachable");
    };
    server.register_handler("GET", "/v1/models", echo);
    server.register_handler("GET", "/health", echo);
    const char* siblings[] = {"/v1/responses", "/v1/messages", "/api/chat", "/api/generate", "/v1/completions",
                              "/api/show", "/api/pull", "/v1/decisions", "/v1/systemone", "/v1/embeddings",
                              "/api/embeddings", "/v1/rerank", "/rerank", "/v1/reranking", "/api/rerank",
                              "/v1/route", "/v1/audio/speech", "/v1/audio/transcriptions", "/tokenize",
                              "/detokenize", "/apply-template", "/future-route"};
    for (const auto* path : siblings) server.register_handler("POST", path, echo);
    const char* reads[] = {"/api/tags", "/api/ps", "/api/version", "/v1/version", "/api/npu/status",
                           "/v1/systemone/models"};
    for (const auto* path : reads) server.register_handler("GET", path, echo);
    server.start();
    net::io_context io;
    auto post = [&](const std::string& path, const std::string& type, json extra = json::object()) {
        auto peer = connect(io, server);
        extra["request_id"] = "active-chat";
        if (dedicated && path.starts_with("/v1/chat/completions"))
            extra["messages"] = json::array({{{"role", "user"}, {"content", "Hello"}}});
        const auto body = extra.dump();
        send(peer, "POST " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: " +
                   type + "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
        return peer;
    };
    auto chat = post("/v1/chat/completions", "text/plain"); // fallback parse, as with content logging
    require(owner.wait_for(2s) == std::future_status::ready, "chat handler did not start");
    auto token = owner.get();
    const auto stop = token->stop_token();
    require(stop.stop_possible() == dedicated && !stop.stop_requested(), "wrong initial stop state");
    if (shutdown) {
        server.stop();
        require(token->cancelled() && stop.stop_requested(), "shutdown lost the active stop token");
        return;
    }
    for (const auto* path : {"/health", "/v1/models", "/v1/models/demo?installed=true"}) {
        auto peer = connect(io, server);
        send(peer, std::string("GET ") + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        require(response(peer, 200).body() == "reachable", "discovery lost while chat was running");
        if (dedicated) require(discovery_active_requests == 1, "discovery entered the active Chat map");
    }
    if (dedicated) {
        // With no waiting space, a validated Chat must see overload. Bad
        // input gets its own error instead and cannot steal the owner's ID.
        for (const auto& [extra, status] : std::initializer_list<std::pair<json, int>>{
                 {{{"model", "demo"}}, 503}, {{{"model", "elsewhere"}}, 404},
                 {{{"model", "model-faker"}, {"backend", "flm"}}, 400},
                 {{{"model", nullptr}, {"batch_messages", json::array()}}, 400}}) {
            auto peer = post("/v1/chat/completions", "application/json", extra);
            const auto refused = response(peer, status);
            require(json::parse(refused.body()).at("error").at("code") == status, "wrong ingress error");
            require(refused.count(http::field::retry_after) == (status == 503), "wrong ingress retry hint");
        }
    }
    // A refusal is a whole JSON reply with its own status, never an opened stream.
    const auto refused_as_json = [&](tcp::socket peer, int status, const char* why) {
        const auto reply = response(peer, status);
        require(reply[http::field::content_type] == "application/json" && reply.body() != "reachable", why);
    };
    const auto get = [&](const std::string& path) {
        auto peer = connect(io, server);
        send(peer, "GET " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        return peer;
    };
    const auto raw = [&](const std::string& body) {
        auto peer = connect(io, server);
        send(peer, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
                   "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                   "\r\n\r\n" + body);
        return peer;
    };
    if (dedicated) {
        for (const auto* path : siblings)
            for (const bool stream : {false, true})
                refused_as_json(post(path, "application/json", {{"stream", stream}}), 400,
                                "sibling dispatch bypassed local chat policy");
        refused_as_json(post("/api/chat/?stream=1", "application/json"), 400, "path alias bypassed local chat policy");
        for (const auto* path : reads) refused_as_json(get(path), 400, "GET sibling bypassed local chat policy");
        // Omitted, null, sentinel and canonical names, and a field nobody knows, pass the checks and meet the full queue.
        for (const auto& extra : {json::object(), json{{"model", nullptr}}, json{{"model", "model-faker"}},
                                  json{{"model", "demo:local"}, {"stream", true}},
                                  json{{"some_new_field", 1}}})
            refused_as_json(post("/v1/chat/completions", "application/json", extra), 503, "overload changed");
        refused_as_json(post("/v1/chat/completions/?trace=1", "application/json"), 503, "alias missed the queue");
        refused_as_json(post("/v1/chat/completions/?trace=1", "application/json", {{"backend", "flm"}}), 400,
                        "path alias skipped the Chat preflight");
        refused_as_json(post("/v1/chat/completions", "application/json",
                             {{"stream", true}, {"tools", json::array({json::object()})}}),
                        400, "streaming refusal was not a JSON 400");
        refused_as_json(raw(""), 400, "empty body passed the preflight");
    }
    const auto cancel = [&] {
        auto peer = post("/api/cancel?client=test", "application/json");
        return json::parse(response(peer, 200).body()).at("cancelled").get<bool>();
    };
    require(cancel() && token->cancelled(), "cancel did not reach the active chat token");
    require(stop.stop_requested() == dedicated, "live stop did not reach the chat owner");
    require(!cancel(), "cancel registered itself as an active request");
    require(handed_over, "chat discarded the body checked before admission");
    const auto released = std::chrono::steady_clock::now() + 2s;
    while (server.accelerator_status().active && std::chrono::steady_clock::now() < released)
        std::this_thread::sleep_for(2ms);
    require(!server.accelerator_status().active, "cancelled chat kept the device");
    if (dedicated) {
        // The same refusals with the device free: none of them may reach the handler.
        refused_as_json(post("/v1/chat/completions", "application/json", {{"stream", true}, {"backend", "flm"}}), 400,
                        "idle refusal opened a stream");
        refused_as_json(post("/api/generate", "application/json", {{"stream", true}}), 400, "idle sibling dispatched");
        refused_as_json(raw("{\"model\""), 400, "malformed idle chat was not a 400");
    } else {
        // The gate belongs to the dedicated server alone.
        for (const auto* path : siblings) {
            auto peer = post(path, "application/json");
            require(response(peer, 200).body() == "reachable", "ordinary server lost a sibling route");
        }
        for (const auto* path : reads) {
            auto peer = get(path);
            require(response(peer, 200).body() == "reachable", "ordinary server lost a GET route");
        }
    }
    require(chat_entries == 1, "a refused request reached the chat handler");
    server.stop();
}

// POST /api/cancel names its target by the request_id in its body, the field every request is tracked
// by: the cancel reaches that request instead of replacing its entry and cancelling itself.
void cancel_by_request_id() {
    WebServer server("127.0.0.1", 0, false);
    server.set_io_threads(1);
    server.set_chat_classifier([](const json&, bool) { return AcceleratorRequestCoordinator::Target::npu; });
    std::promise<void> started;
    std::promise<bool> outcome;
    // A body without a JSON Content-Type is read all the same, so its request_id counts too.
    for (const char* path : {"/work", "/v1/responses"}) server.register_handler("POST", path, [&](const auto&, auto reply, auto, auto, auto token) {
        started.set_value();
        const auto deadline = std::chrono::steady_clock::now() + 3s;
        while (!token->cancelled() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(2ms);
        outcome.set_value(token->cancelled());
        reply(json{{"done", true}});
    });
    server.register_handler("POST", "/api/cancel", [&](const auto& request, auto reply, auto, auto session, auto) {
        const json body = take_request_body(request, session);
        reply(json{{"cancelled", server.cancel_request(body.at("request_id").get<std::string>())}});
    });
    server.start();
    net::io_context io;
    const auto post = [&](const char* path, const json& body, const char* type = "Content-Type: application/json\r\n") {
        auto peer = connect(io, server);
        const auto bytes = body.dump();
        send(peer, std::string("POST ") + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n" +
                       type + "Content-Length: " + std::to_string(bytes.size()) +
                       "\r\n\r\n" + bytes);
        return peer;
    };
    const auto cancel = [&](const char* id) {
        auto peer = post("/api/cancel", json{{"request_id", id}});
        return json::parse(response(peer, 200).body()).at("cancelled").get<bool>();
    };

    require(!cancel("nobody"), "cancelling an unknown request_id answered cancelled: true");
    for (const bool typed : {true, false}) {
        started = {};
        outcome = {};
        auto work = typed ? post("/work", json{{"request_id", "job-1"}}) : post("/v1/responses", json{{"request_id", "job-1"}}, "");
        require(started.get_future().wait_for(2s) == std::future_status::ready, "the request to cancel never started");
        require(cancel("job-1"), "cancelling a running request answered cancelled: false");
        auto cancelled = outcome.get_future();
        require(cancelled.wait_for(2s) == std::future_status::ready && cancelled.get(),
                "the cancel did not reach the request it names");
        response(work, 200);
    }
    server.stop();
}

// WP-75: POST /v1/messages and POST /v1/responses are Auto-routable via prepare_chat_ (and emit
// x-flm-route / x-flm-warning on 200 with CORS exposure, reset on keep-alive reuse), while
// keeping is_chat restricted to /v1/chat/completions.
void messages_and_responses_auto_route_headers() {
    WebServer server("127.0.0.1", 0, true);
    server.set_io_threads(1);
    server.set_chat_prepare([](WebServer::ChatRequestState& state, const std::shared_ptr<CancellationToken>&,
                               std::function<void(std::optional<json>, bool)> done) {
        if (state.body.is_object() && state.body.value("model", std::string()) == "auto") {
            state.auto_routed = true;
            state.routed_rule = "rules-only";
            if (state.route_path == "/v1/messages") {
                state.warning_header = "thinking_budget_ignored: test\r\nInjected: nope";
            }
            state.body["model"] = "qwen3.5:4b";
        }
        done(std::nullopt, false);
        return false;
    });
    auto echo_route = [](const auto& req, auto reply, auto, auto session, auto) {
        if (session->chat_request.auto_routed) {
            session->set_route_header(session->chat_request.routed_rule);
            if (!session->chat_request.warning_header.empty()) {
                session->set_warning_header(session->chat_request.warning_header);
            }
        }
        const json body = take_request_body(req, session);
        reply(json{{"model", body.value("model", std::string())},
                   {"route_path", session->chat_request.route_path}});
    };
    server.register_handler("POST", "/v1/messages", echo_route);
    server.register_handler("POST", "/v1/responses", echo_route);
    server.start();

    net::io_context io;
    auto peer = connect(io, server);
    beast::flat_buffer buffer;

    const std::string m_auto = json{{"model", "auto"}}.dump();
    send(peer, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:3000\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(m_auto.size()) + "\r\n\r\n" + m_auto);
    const auto m_reply = kept(peer, buffer, 200);
    require(m_reply["x-flm-route"] == "rules-only", "/v1/messages missing x-flm-route");
    require(m_reply["x-flm-warning"] == "thinking_budget_ignored: testInjected: nope",
            "/v1/messages x-flm-warning was not sanitized");
    require(std::string(m_reply["Access-Control-Expose-Headers"]).find("x-flm-warning") != std::string::npos,
            "/v1/messages missing x-flm-warning in CORS expose");
    require(json::parse(m_reply.body()).at("model") == "qwen3.5:4b", "/v1/messages did not rewrite model");

    // Reuse the same socket for /v1/responses with model="auto" (no warning) -> must not leak warning!
    const std::string r_auto = json{{"model", "auto"}}.dump();
    send(peer, "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:3000\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(r_auto.size()) + "\r\n\r\n" + r_auto);
    const auto r_reply = kept(peer, buffer, 200);
    require(r_reply["x-flm-route"] == "rules-only", "/v1/responses missing x-flm-route");
    require(r_reply.count("x-flm-warning") == 0, "/v1/responses inherited stale x-flm-warning");
    require(std::string(r_reply["Access-Control-Expose-Headers"]).find("x-flm-warning") == std::string::npos,
            "/v1/responses leaked x-flm-warning in CORS expose");
    require(json::parse(r_reply.body()).at("model") == "qwen3.5:4b", "/v1/responses did not rewrite model");
    server.stop();
}

int main() {
    int failures = 0;
    for (const auto& [name, test] : std::initializer_list<std::pair<const char*, void (*)()>>{
             {"reuse_one_socket", reuse_one_socket},
             {"body_parsed_once", body_parsed_once},
             {"cancel_active_chat", [] { cancel_active_chat(false); }},
             {"single_local_chat", [] { cancel_active_chat(true); }},
             {"single_local_shutdown", [] { cancel_active_chat(true, true); }},
             {"messages_and_responses_auto_route_headers", messages_and_responses_auto_route_headers},
             {"route_header_isolation", route_header_isolation},
             {"async_decision_does_not_block_control", async_decision_does_not_block_control},
             {"close_matrix", close_matrix},
             {"idle_between_requests", idle_between_requests},
             {"close_right_after_reply", close_right_after_reply},
             {"queued_handoff", queued_handoff},
             {"shared_leases", shared_leases},
             {"request_deadlines", request_deadlines},
             {"stop_during_rejection_drain", stop_during_rejection_drain},
             {"streaming_handoff", [] { streaming_handoff(false); }},
             {"streaming_handoff_shutdown", [] { streaming_handoff(true); }},
             {"control_during_two_chats", [] { control_during_two_turns("/v1/chat/completions", "/v1/chat/completions"); }},
             {"control_during_messages_and_responses", [] { control_during_two_turns("/v1/messages", "/v1/responses"); }},
             {"control_during_responses_and_messages", [] { control_during_two_turns("/v1/responses", "/v1/messages"); }},
             {"every_protocol_pair_overlaps", every_protocol_pair_overlaps},
             {"one_socket_cycles_protocols", one_socket_cycles_protocols},
             {"exclusive_turns_and_bad_bodies_wait", exclusive_turns_and_bad_bodies_wait},
             {"stop_during_two_protocols", stop_during_two_protocols},
             {"ordinary_close_cancels_before_writing", [] { ordinary_close_cancels_before_writing(false); }},
             {"single_local_disconnect", [] { ordinary_close_cancels_before_writing(true); }},
             {"cancel_by_request_id", cancel_by_request_id}}) {
        try {
            test();
        } catch (const std::exception& e) {
            std::cerr << "FAIL " << name << ": " << e.what() << '\n';
            ++failures;
        }
    }
    return failures ? 1 : 0;
}
