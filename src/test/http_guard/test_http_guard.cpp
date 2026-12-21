/// \file test_http_guard.cpp
/// \brief http_guard.hpp: route normalization, the NPU route list against server_routes.cpp's route table,
///        Origin/Host policy, CORS headers, and the 400s the Ollama-style handlers answer for a
///        missing or mistyped field. No NPU needed.
#include "http_guard.hpp"
#include "accelerator_queue.hpp"
#include "openai_generation_params.hpp"

#include <atomic>
#include <barrier>
#include <cstdio>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

using namespace flm::http_guard;

namespace {
int failures = 0;
#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            failures++;                                                             \
        }                                                                           \
    } while (0)

std::string header(const HeaderList& h, const std::string& name) {
    for (const auto& [k, v] : h)
        if (lower(k) == lower(name)) return v;
    return "";
}

bool is_400_for(const std::optional<ojson>& e, const char* param) {
    if (!e) return false;
    const ojson& err = (*e)["error"];
    const bool code_ok = err["code"].is_number_integer() && err["code"].get<int>() == 400;
    const bool param_ok = param == nullptr ? true : (err["param"].is_string() && err["param"].get<std::string>() == param);
    return code_ok && param_ok && err["type"] == "invalid_request_error" && err["message"].is_string();
}

void test_device_queue() {
    using Queue = AcceleratorRequestCoordinator;
    using Target = Queue::Target;
    using Admission = Queue::Admission;
    // Hold handoffs in a fake timer until the test explicitly delivers them.
    std::vector<Queue::Task> timers;
    Queue queue([&](Queue::Task task) { timers.push_back(std::move(task)); }, 2);
    int keys[8]{};
    std::vector<int> started;
    auto add = [&](int id, Target target) {
        return queue.admit(&keys[id], [target] { return target; }, [&, id, target](Target granted, bool deferred) {
            CHECK(granted == target);
            CHECK(deferred == (id == 1 || id == 3));
            started.push_back(id);
        });
    };
    CHECK(add(0, Target::npu) == Admission::run_now);
    CHECK(add(1, Target::npu) == Admission::queued);
    CHECK(add(3, Target::npu) == Admission::queued);
    CHECK(add(4, Target::exclusive) == Admission::queue_full);
    CHECK(add(2, Target::gpu) == Admission::run_now);  // even with a full NPU backlog
    CHECK(queue.status().active == 2 && queue.status().queued == 2);
    queue.complete(Target::npu);
    queue.complete(Target::gpu);
    CHECK(timers.size() == 1);
    CHECK(add(5, Target::gpu) == Admission::run_now);  // peer unaffected by reserved handoff
    if (timers.size() != 1) return;
    timers[0]();
    queue.complete(Target::npu);
    CHECK(timers.size() == 2);
    if (timers.size() != 2) return;
    timers[1]();
    queue.complete(Target::npu);
    queue.complete(Target::gpu);
    CHECK((started == std::vector<int>{0, 2, 5, 1, 3}));
    CHECK(queue.status().active == 0 && queue.status().queued == 0 && timers.size() == 2);
}

void test_exclusive_fence_and_cancellation() {
    using Queue = AcceleratorRequestCoordinator;
    using Target = Queue::Target;
    using Admission = Queue::Admission;
    Queue queue([](Queue::Task task) { task(); }, 3);
    int keys[6]{};
    auto resident = Target::npu;
    std::vector<Target> started;
    auto run = [&](Target target, bool) { started.push_back(target); };
    auto npu = [] { return Target::npu; };
    auto gpu = [] { return Target::gpu; };
    auto exclusive = [] { return Target::exclusive; };
    CHECK(queue.admit(&keys[0], npu, run) == Admission::run_now);
    CHECK(queue.admit(&keys[1], gpu, run) == Admission::run_now);
    CHECK(queue.admit(&keys[2], exclusive, run) == Admission::queued);
    CHECK(queue.admit(&keys[3], [&] { return resident; }, run) == Admission::queued);
    CHECK(queue.admit(&keys[4], gpu, run) == Admission::queued);
    queue.cancel(&keys[4]);  // only waiting work can be removed by socket loss
    queue.cancel(&keys[0]);  // active generator still owns its lease
    queue.complete(Target::gpu);
    CHECK(queue.status().active == 1 && queue.status().queued == 2);
    CHECK(queue.admit(&keys[5], gpu, run) == Admission::queued);  // cannot barge past the switch
    queue.complete(Target::npu);
    CHECK(started.back() == Target::exclusive && queue.status().active == 1);
    resident = Target::exclusive;  // replacement: no longer a warm hit on the original NPU
    queue.complete(Target::exclusive);
    CHECK(started.back() == Target::exclusive && queue.status().queued == 1);
    queue.complete(Target::exclusive);
    CHECK(started.back() == Target::gpu && queue.status().queued == 0);
    queue.complete(Target::gpu);
    CHECK((started == std::vector<Target>{Target::npu, Target::gpu, Target::exclusive,
                                          Target::exclusive, Target::gpu}));
    queue.set_capacity(0);
    CHECK(queue.admit(&keys[0], npu, run) == Admission::run_now);
    CHECK(queue.admit(&keys[1], npu, run) == Admission::queue_full);
    CHECK(queue.admit(&keys[2], gpu, run) == Admission::run_now);
    queue.complete(Target::gpu);
    queue.complete(Target::npu);
}

void test_cancel_racing_device_release() {
    using Queue = AcceleratorRequestCoordinator;
    using Target = Queue::Target;
    Queue queue([](Queue::Task task) { task(); });
    int keys[4];
    for (int round = 0; round < 32; ++round) {
        auto hold = [](Target, bool) {};
        queue.admit(&keys[0], [] { return Target::npu; }, hold);
        queue.admit(&keys[1], [] { return Target::gpu; }, hold);
        std::atomic<unsigned> switches{0}, followers{0};
        queue.admit(&keys[2], [] { return Target::exclusive; }, [&](Target target, bool) {
            ++switches;
            queue.complete(target);
        });
        queue.admit(&keys[3], [] { return Target::gpu; }, [&](Target target, bool) {
            ++followers;
            queue.complete(target);
        });
        std::barrier start(3);
        auto release = [&](Target target) { start.arrive_and_wait(); queue.complete(target); };
        std::thread a(release, Target::npu), b(release, Target::gpu);
        start.arrive_and_wait();
        queue.cancel(&keys[2]);
        a.join();
        b.join();
        CHECK(switches <= 1 && followers == 1);
        CHECK(queue.status().active == 0 && queue.status().queued == 0);
    }
}

void test_dispatch_with_an_occupied_peer() {
    using Queue = AcceleratorRequestCoordinator;
    using Target = Queue::Target;
    using Admission = Queue::Admission;
    Queue queue([](Queue::Task task) { task(); });
    int keys[7]{};
    std::vector<int> started;
    auto add = [&](int id, Target target) {
        return queue.admit(&keys[id], [target] { return target; }, [&, id](Target, bool) { started.push_back(id); });
    };
    CHECK(add(0, Target::exclusive) == Admission::run_now);
    CHECK(add(1, Target::npu) == Admission::queued);
    CHECK(add(2, Target::gpu) == Admission::queued);
    queue.complete(Target::exclusive);
    CHECK((started == std::vector<int>{0, 1, 2}));
    CHECK(queue.status().active == 2 && queue.status().queued == 0);

    CHECK(add(3, Target::npu) == Admission::queued);
    CHECK(add(4, Target::gpu) == Admission::queued);
    queue.complete(Target::gpu);  // skip the still-blocked NPU waiter
    CHECK((started == std::vector<int>{0, 1, 2, 4}));
    CHECK(queue.status().active == 2 && queue.status().queued == 1);
    queue.complete(Target::gpu);
    queue.complete(Target::npu);

    CHECK(add(5, Target::exclusive) == Admission::queued);
    CHECK(add(6, Target::gpu) == Admission::queued);
    CHECK(queue.status().active == 1 && queue.status().queued == 2);
    queue.cancel(&keys[5]);  // the NPU is still running; the fence no longer blocks GPU
    CHECK((started == std::vector<int>{0, 1, 2, 4, 3, 6}));
    CHECK(queue.status().active == 2 && queue.status().queued == 0);
    queue.complete(Target::gpu);
    queue.complete(Target::npu);
    CHECK(queue.status().active == 0 && queue.status().queued == 0);
}

void test_exclusive_queue_drains_once() {
    using Queue = AcceleratorRequestCoordinator;
    using Target = Queue::Target;
    Queue::Task handoff;
    Queue queue([&](Queue::Task task) { handoff = std::move(task); }, 3);
    int keys[5]{};
    std::vector<int> completed;
    int idle_transitions = 0;
    auto finish = [&](int id) {
        completed.push_back(id);
        queue.complete(Target::exclusive);
        if (queue.status().active == 0) ++idle_transitions;
    };
    auto submit = [&](int id) {
        return queue.admit(&keys[id], [] { return Target::exclusive; }, [&, id](Target, bool deferred) {
            if (deferred) finish(id);
        });
    };
    CHECK(submit(0) == Queue::Admission::run_now);
    for (int id : {1, 2, 3}) CHECK(submit(id) == Queue::Admission::queued);
    CHECK(submit(4) == Queue::Admission::queue_full);
    finish(0);
    while (handoff) {
        auto next = std::exchange(handoff, {});
        next();
    }
    CHECK((completed == std::vector<int>{0, 1, 2, 3}));
    CHECK(idle_transitions == 1 && queue.status().active == 0 && queue.status().queued == 0);
}

void test_failed_lookup_falls_back_to_exclusive() {
    using Queue = AcceleratorRequestCoordinator;
    using Target = Queue::Target;
    std::vector<Target> started;
    Queue queue([](Queue::Task task) { task(); });
    int keys[3];
    auto run = [&](Target target, bool) { started.push_back(target); };
    auto unclassified = []() -> Target { throw std::runtime_error("catalog lookup failed"); };
    queue.admit(&keys[0], [] { return Target::exclusive; }, run);
    queue.admit(&keys[1], [] { return Target::npu; }, run);
    queue.admit(&keys[2], unclassified, run);
    // A failure after reserving the first waiter must still deliver it. The second
    // waiter runs only when the normal exclusive handler can validate its request.
    bool escaped = false;
    try {
        queue.complete(Target::exclusive);
        CHECK(queue.status().active == 1 && queue.status().queued == 1);
        queue.complete(Target::npu);
        queue.complete(Target::exclusive);
        queue.admit(&keys[2], unclassified, run);  // same fallback on immediate admission
        queue.complete(Target::exclusive);
    } catch (const std::exception&) {
        escaped = true;
    }
    CHECK(!escaped);
    CHECK((started == std::vector<Target>{Target::exclusive, Target::npu, Target::exclusive, Target::exclusive}));
    CHECK(queue.status().active == 0 && queue.status().queued == 0);
}

void test_try_acquire_exclusive_and_busy_state() {
    using Queue = AcceleratorRequestCoordinator;
    using Target = Queue::Target;
    using Admission = Queue::Admission;
    std::vector<Queue::Task> timers;
    Queue queue([&](Queue::Task task) { timers.push_back(std::move(task)); }, 3);
    int keys[4]{};
    std::vector<int> started;
    auto run = [&](int id) { return [&, id](Target, bool) { started.push_back(id); }; };

    // Idle: busy_state all false; try_acquire_exclusive succeeds.
    auto st = queue.busy_state();
    CHECK(!st.npu && !st.gpu && !st.exclusive && st.active == 0 && st.queued == 0);
    CHECK(queue.try_acquire_exclusive());
    st = queue.busy_state();
    CHECK(st.npu && st.gpu && st.exclusive && st.active == 1);
    // Second try_acquire fails while exclusive decision turn is held.
    CHECK(!queue.try_acquire_exclusive());
    // Chat request queues behind held exclusive decision turn; no overlap.
    CHECK(queue.admit(&keys[0], [] { return Target::npu; }, run(0)) == Admission::queued);
    CHECK(started.empty());
    // Releasing decision turn reserves the queued NPU handoff; try_acquire must NOT overtake handoff!
    queue.complete(Target::exclusive);
    CHECK(timers.size() == 1);
    CHECK(!queue.try_acquire_exclusive());
    st = queue.busy_state();
    CHECK(st.npu && !st.gpu);
    timers[0]();
    CHECK(started == std::vector<int>{0});
    CHECK(!queue.try_acquire_exclusive());
    queue.complete(Target::npu);

    // Active GPU blocks try_acquire_exclusive and sets gpu=true, npu=false.
    CHECK(queue.admit(&keys[1], [] { return Target::gpu; }, run(1)) == Admission::run_now);
    st = queue.busy_state();
    CHECK(!st.npu && st.gpu && !st.exclusive);
    CHECK(!queue.try_acquire_exclusive());
    queue.complete(Target::gpu);

    // Back to idle: try_acquire_exclusive succeeds again.
    CHECK(queue.try_acquire_exclusive());
    queue.complete(Target::exclusive);
    CHECK(queue.status().active == 0 && queue.status().queued == 0);
}

void test_route_path() {
    std::printf("route path\n");
    CHECK(route_path("/v1/models") == "/v1/models");
    CHECK(route_path("/v1/models?x=1") == "/v1/models");
    CHECK(route_path("/v1/models/") == "/v1/models");
    CHECK(route_path("/v1/models//?a=b#f") == "/v1/models");
    CHECK(route_path("/") == "/");
    CHECK(route_path("") == "/");
    CHECK(route_path("/?x") == "/");
    CHECK(model_detail_id("/v1/models/qwen3%3A4b") == "qwen3:4b");
    CHECK(model_detail_id("/v1/models/qwen3:4b") == "qwen3:4b");
    CHECK(model_detail_id("/v1/models/a/b").empty());
    CHECK(model_detail_id("/v1/models/").empty());
}

/// Every POST route whose handler runs the model must be in requires_npu_access, so it takes the
/// NPU lock or queue. A handler in the route table that this test does not know must be classified here.
void test_engine_routes_take_npu_queue() {
    std::printf("engine routes take the NPU queue\n");
    std::ifstream in(FLM_SERVER_CPP);
    CHECK(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();

    const std::set<std::string> engine = {"handle_generate", "handle_chat", "handle_embeddings",
        "handle_openai_chat_completion", "handle_openai_responses", "handle_anthropic_messages", "handle_openai_completion", "handle_openai_audio_transcriptions", "handle_openai_audio_speech",
        "handle_systemone", "handle_rerank"};
    // Routes that optionally acquire a non-blocking exclusive decision turn without globally queueing on the NPU.
    const std::set<std::string> optional_decision = {"handle_openai_route"};
    const std::set<std::string> no_engine = {"handle_show", "handle_ps", "handle_models", "model_inventory", "health", "prompt_diagnostic",
        "handle_version", "handle_pull", "handle_systemone_models"};

    const std::regex reg(R"re(register_handler\(\s*"(GET|POST)"\s*,\s*("([^"]+)"|path))re");
    const std::regex call(R"(rest_handler->(\w+)\()");
    const std::regex for_paths(R"re(for\s*\(\s*const\s+char\s*\*\s*path\s*:\s*\{([^}]*)\})re");
    const std::regex literal(R"re("([^"]+)")re");

    std::vector<std::smatch> regs;
    for (auto it = std::sregex_iterator(src.begin(), src.end(), reg); it != std::sregex_iterator(); ++it) regs.push_back(*it);
    CHECK(regs.size() >= 15);  // the route table was found at all

    int engine_routes = 0;
    for (size_t i = 0; i < regs.size(); ++i) {
        const size_t begin = regs[i].position(0);
        const size_t end = i + 1 < regs.size() ? static_cast<size_t>(regs[i + 1].position(0)) : src.size();
        const std::string body = src.substr(begin, end - begin);
        const std::string method = regs[i][1];

        std::vector<std::string> paths;
        if (regs[i][3].matched) {
            paths.push_back(regs[i][3]);
        } else {  // register_handler("POST", path, ...) inside `for (const char* path : {...})`
            const std::string before = src.substr(begin > 400 ? begin - 400 : 0, begin > 400 ? 400 : begin);
            std::smatch m;
            std::string last;
            for (auto it = std::sregex_iterator(before.begin(), before.end(), for_paths); it != std::sregex_iterator(); ++it) last = (*it)[1];
            for (auto it = std::sregex_iterator(last.begin(), last.end(), literal); it != std::sregex_iterator(); ++it) paths.push_back((*it)[1]);
            CHECK(!paths.empty());
        }

        std::smatch c;
        if (!std::regex_search(body, c, call)) continue;  // inline handler (cancel, npu/status): no engine
        const std::string handler = c[1];
        const bool known = engine.count(handler) || optional_decision.count(handler) || no_engine.count(handler);
        if (!known) std::printf("  unknown handler %s: add it to one of the sets in this test\n", handler.c_str());
        CHECK(known);
        for (const auto& path : paths) {
            if (engine.count(handler)) {
                ++engine_routes;
                if (!requires_npu_access(method, path)) std::printf("  %s %s calls %s but skips the NPU queue\n", method.c_str(), path.c_str(), handler.c_str());
                CHECK(requires_npu_access(method, path));
            } else if (optional_decision.count(handler)) {
                // Dry-run routing tries a non-blocking exclusive decision turn only when d3 can change the winner.
                CHECK(!requires_npu_access(method, path));
            } else if (no_engine.count(handler)) {
                CHECK(!requires_npu_access(method, path));
            }
        }
    }
    CHECK(engine_routes >= 10);
    CHECK(requires_npu_access("POST", "/api/embeddings"));
    CHECK(requires_npu_access("POST", "/v1/messages"));
    CHECK(requires_npu_access("POST", "/v1/rerank"));
    CHECK(requires_npu_access("POST", "/api/rerank"));
    CHECK(requires_npu_access("POST", "/v1/audio/speech"));
    CHECK(!requires_npu_access("GET", "/v1/audio/speech"));
    CHECK(!requires_npu_access("POST", "/v1/route"));
    CHECK(!requires_npu_access("POST", "/v1/messages/count_tokens"));
    CHECK(!requires_npu_access("GET", "/api/embeddings"));
    CHECK(!requires_npu_access("POST", "/api/show"));
}

void test_origins() {
    std::printf("origins\n");
    OriginPolicy p;  // the default: CORS on, local origins only
    CHECK(origin_allowed(p, ""));
    CHECK(origin_allowed(p, "http://localhost:3000"));
    CHECK(origin_allowed(p, "http://LOCALHOST:5173/"));
    CHECK(origin_allowed(p, "https://127.0.0.1"));
    CHECK(origin_allowed(p, "http://127.1.2.3:8080"));
    CHECK(origin_allowed(p, "http://[::1]:8080"));
    CHECK(origin_allowed(p, "http://app.localhost:3000"));
    CHECK(origin_allowed(p, "app://obsidian.md"));
    CHECK(origin_allowed(p, "vscode-webview://abc"));
    CHECK(!origin_allowed(p, "http://evil.example"));
    CHECK(!origin_allowed(p, "http://localhost.evil.example"));
    CHECK(!origin_allowed(p, "http://127.0.0.1.evil.example"));
    CHECK(!origin_allowed(p, "null"));
    CHECK(!origin_allowed(p, "http://192.168.1.10:3000"));
    CHECK(!origin_allowed(p, "http://0.0.0.0:3000"));  // Host accepts it; an Origin does not
    CHECK(!origin_allowed(p, "http://[::]:3000"));
    CHECK(origin_allowed(p, "chrome-extension://abcdefghijklmnop"));
    CHECK(origin_allowed(p, "moz-extension://1234-5678"));
    // malformed origins a browser never sends: userinfo, a path, a non-numeric port, CR/LF
    CHECK(!origin_allowed(p, "http://localhost:3000@evil.example"));
    CHECK(!origin_allowed(p, "http://localhost:x.evil"));
    CHECK(!origin_allowed(p, "http://localhost/path"));
    CHECK(!origin_allowed(p, "http://localhost:3000\r\nSet-Cookie: a=b"));
    CHECK(!origin_allowed(p, "http://local host"));
    CHECK(origin_allowed(p, "http://[::1]:8080"));

    set_extra_origins(p, " http://nas:3000/ , https://webui.example.com ");
    CHECK(origin_allowed(p, "http://nas:3000"));
    CHECK(origin_allowed(p, "HTTPS://WEBUI.EXAMPLE.COM"));
    CHECK(!origin_allowed(p, "http://nas:3001"));

    set_extra_origins(p, "*");
    CHECK(p.allow_any);
    CHECK(origin_allowed(p, "http://evil.example"));
    CHECK(origin_allowed(p, "null"));
}

void test_hosts() {
    std::printf("hosts\n");
    OriginPolicy p;
    p.check_host = false;  // non-loopback bind: Host is not checked
    CHECK(host_allowed(p, "evil.example"));

    p.check_host = true;
    p.hostname = "MyBox";
    CHECK(host_allowed(p, ""));
    CHECK(host_allowed(p, "localhost:52625"));
    CHECK(host_allowed(p, "127.0.0.1:52625"));
    CHECK(host_allowed(p, "[::1]:52625"));
    CHECK(host_allowed(p, "foo.localhost"));
    CHECK(host_allowed(p, "10.0.0.5:52625"));
    CHECK(host_allowed(p, "192.168.1.20"));
    CHECK(host_allowed(p, "172.20.1.1"));
    CHECK(host_allowed(p, "mybox:52625"));
    CHECK(host_allowed(p, "mybox.local"));
    CHECK(host_allowed(p, "printer.internal"));
    CHECK(host_allowed(p, "0.0.0.0"));
    CHECK(host_allowed(p, "0.0.0.0:52625"));
    CHECK(host_allowed(p, "[::]:52625"));
    CHECK(host_allowed(p, "[::]"));
    CHECK(host_allowed(p, "::"));
    CHECK(!host_allowed(p, "0.0.0.1"));
    CHECK(!host_allowed(p, "evil.example"));
    CHECK(!host_allowed(p, "evil.example:52625"));
    CHECK(!host_allowed(p, "172.32.0.1"));
    CHECK(!host_allowed(p, "8.8.8.8"));
    CHECK(!host_allowed(p, "localhost.evil.example"));

    set_extra_origins(p, "https://llm.example.com");  // a reverse proxy that keeps its Host
    CHECK(host_allowed(p, "llm.example.com"));
    CHECK(host_allowed(p, "llm.example.com:443"));
    CHECK(!host_allowed(p, "evil.example"));
    set_extra_origins(p, "*");  // opts out of the Host check too
    CHECK(host_allowed(p, "evil.example"));

    CHECK(is_loopback_bind("127.0.0.1"));
    CHECK(is_loopback_bind("::1"));
    CHECK(is_loopback_bind("localhost"));
    CHECK(!is_loopback_bind("0.0.0.0"));
    CHECK(!is_loopback_bind("192.168.1.2"));
    CHECK(!parse_ipv4("1.2.3"));
    CHECK(!parse_ipv4("1.2.3.4.5"));
    CHECK(!parse_ipv4("256.1.1.1"));
    CHECK(parse_ipv4("127.0.0.1") == 0x7F000001u);
}

void test_cors_headers() {
    std::printf("cors headers\n");
    OriginPolicy off;
    off.cors = false;
    CHECK(cors_headers(off, "http://localhost:3000").empty());
    CHECK(cors_headers(off, "http://localhost:3000", "content-type", true).empty());
    off.allow_any = true;
    CHECK(cors_headers(off, "http://evil.example").empty());  // --cors 0 wins over --cors-origins *

    OriginPolicy local;
    // not a browser, or not allowed: nothing granted, but caches must still key on Origin
    for (const char* o : {"", "http://evil.example", "http://localhost:3000\r\nX: y"}) {
        auto none = cors_headers(local, o);
        CHECK(header(none, "Access-Control-Allow-Origin").empty());
        CHECK(header(none, "Access-Control-Allow-Methods").empty());
        CHECK(header(none, "Vary") == "Origin");
    }
    auto h = cors_headers(local, "http://localhost:3000");
    CHECK(header(h, "Access-Control-Allow-Origin") == "http://localhost:3000");
    CHECK(header(h, "Vary") == "Origin");
    CHECK(header(h, "Access-Control-Allow-Headers").find("X-Stainless-OS") != std::string::npos);
    CHECK(allow_headers_for("bad: header",true).find("anthropic-version") != std::string::npos);
    CHECK(allow_headers_for("bad: header").find("anthropic-version") == std::string::npos);

    auto pre = cors_headers(local, "http://localhost:3000", "x-stainless-os, openai-beta, content-type", true);
    CHECK(header(pre, "Access-Control-Allow-Headers") == "x-stainless-os, openai-beta, content-type");
    CHECK(header(pre, "Access-Control-Allow-Methods") == "GET, POST, OPTIONS");
    CHECK(!header(pre, "Access-Control-Max-Age").empty());
    auto inject = cors_headers(local, "http://localhost:3000", "x\r\nSet-Cookie: a=b", true);
    CHECK(header(inject, "Access-Control-Allow-Headers") == kDefaultAllowHeaders);

    OriginPolicy any;
    set_extra_origins(any, "*");
    auto a = cors_headers(any, "");
    CHECK(header(a, "Access-Control-Allow-Origin") == "*");
    CHECK(header(a, "Vary").empty());
}

void test_generation_parameters() {
    using flm::openai::validate_generation_params;
    const auto int_max = (std::numeric_limits<int>::max)();
    const auto uint_max = (std::numeric_limits<uint64_t>::max)();
    struct Row { const char* field; ojson valid, invalid; };
    const Row rows[] = {
        {"n", {1}, {0, 2, "1", 1.0, true}},
        {"max_tokens", {1, int_max}, {0, -1, 0.5, "8", uint_max}},
        {"max_completion_tokens", {1, int_max}, {0, -1, 0.5, true, uint_max}},
        {"top_k", {-1, 0, 1, int_max}, {-2, 1.5, "2", uint_max}},
        {"temperature", {0, 0.5, 2}, {-0.1, 2.1, "1"}},
        {"top_p", {0, 0.5, 1}, {-0.1, 1.1, false}},
        {"min_p", {0, 0.5, 1}, {-0.1, 1.1, "0"}},
        {"presence_penalty", {-2, 0, 2}, {-2.1, 2.1, true}},
        {"frequency_penalty", {-2, 0, 2}, {-2.1, 2.1, "0"}},
        {"repetition_penalty", {0.5, 1, 2}, {0, -1, "1", 1e-300, 1e300}},
        {"seed", {-1, 0, uint_max}, {0.5, "7"}},
        {"repeat_last_n", {-1, 0, uint_max}, {-2, 0.5, false}},
        {"think", {true, false}, {1, "false"}}, {"stream", {true, false}, {0, "true"}},
        {"model", {"qwen3:0.6b"}, {1}}, {"backend", {"flm"}, {false}},
        {"reasoning_effort", {"high", "0.4"}, {0.4}},
        {"min_tokens", {0, 2}, {-1, 1.5, uint_max}}, {"ignore_eos", {false}, {1}},
        {"image-max-tokens", {-1, 256}, {0.5, uint_max}}, {"conversational_mode", {true}, {"no"}},
    };
    for (bool chat : {true, false}) {
        CHECK(!validate_generation_params(ojson::object(), chat));
        CHECK(!validate_generation_params(ojson::array({"hi"}), chat));
        for (const auto& [field, good, bad] : rows) {
            CHECK(!validate_generation_params(ojson{{field, nullptr}}, chat));
            for (const auto& v : good) CHECK(!validate_generation_params(ojson{{field, v}}, chat));
            for (const auto& v : bad) CHECK(is_400_for(validate_generation_params(ojson{{field, v}}, chat), field));
        }
    }
    for (const auto& n : ojson{0, 20, nullptr})
        CHECK(!validate_generation_params(ojson{{"logprobs", true}, {"top_logprobs", n}}, true));
    for (const auto& n : ojson{-1, 21, 0.5, uint_max})
        CHECK(is_400_for(validate_generation_params(ojson{{"logprobs", true}, {"top_logprobs", n}}, true), "top_logprobs"));
    CHECK(is_400_for(validate_generation_params(ojson{{"top_logprobs", 0}}, true), "top_logprobs"));
    CHECK(is_400_for(validate_generation_params(ojson{{"logprobs", 1}}, true), "logprobs"));
    CHECK(!validate_generation_params(ojson{{"logprobs", 1}}, false));  // not the chat field
}

void test_required_fields() {
    std::printf("required fields\n");
    const ojson empty = ojson::object();
    CHECK(is_400_for(validate_show(empty), "model"));
    CHECK(is_400_for(validate_show(ojson{{"model", 5}}), "model"));
    CHECK(is_400_for(validate_show(ojson{{"model", nullptr}}), "model"));
    CHECK(!validate_show(ojson{{"model", "llama3.2:1b"}}));
    CHECK(is_400_for(validate_show(ojson()), nullptr));       // empty body
    CHECK(is_400_for(validate_show(ojson::array()), nullptr)); // not an object

    CHECK(is_400_for(validate_generate(empty), "prompt"));
    CHECK(is_400_for(validate_generate(ojson{{"prompt", ojson::array()}}), "prompt"));
    CHECK(!validate_generate(ojson{{"prompt", ""}}));

    CHECK(is_400_for(validate_chat(empty), "messages"));
    CHECK(is_400_for(validate_chat(ojson{{"messages", "hi"}}), "messages"));
    CHECK(!validate_chat(ojson{{"messages", ojson::array()}}));

    CHECK(is_400_for(validate_embeddings(empty), "model"));
    CHECK(is_400_for(validate_embeddings(ojson{{"model", "m"}}), "input"));
    CHECK(is_400_for(validate_embeddings(ojson{{"model", "m"}, {"input", 3}}), "input"));
    CHECK(is_400_for(validate_embeddings(ojson{{"model", "m"}, {"input", ojson::array()}}), "input"));
    CHECK(is_400_for(validate_embeddings(ojson{{"model", "m"}, {"input", ojson::array({"a", 1})}}), "input"));
    CHECK(!validate_embeddings(ojson{{"model", "m"}, {"input", ojson{{"title", "t"}, {"text", "a"}}}}));
    CHECK(!validate_embeddings(ojson{{"model", "m"}, {"input", "a"}}));
    CHECK(!validate_embeddings(ojson{{"model", "m"}, {"input", ojson::array({"a", "b"})}}));

    const ojson docs = ojson::array({"a", ojson{{"text", "b"}}});
    CHECK(is_400_for(validate_rerank(ojson{{"documents", docs}}), "query"));
    CHECK(is_400_for(validate_rerank(ojson{{"query", 1}, {"documents", docs}}), "query"));
    CHECK(is_400_for(validate_rerank(ojson{{"query", "q"}}), "documents"));
    CHECK(is_400_for(validate_rerank(ojson{{"query", "q"}, {"documents", ojson::array()}}), "documents"));
    CHECK(is_400_for(validate_rerank(ojson{{"query", "q"}, {"documents", ojson::array({"a", 2})}}), "documents"));
    CHECK(is_400_for(validate_rerank(ojson{{"query", "q"}, {"documents", ojson::array({ojson{{"title", "t"}}})}}), "documents"));
    CHECK(is_400_for(validate_rerank(ojson{{"query", "q"}, {"documents", docs}, {"model", 1}}), "model"));
    CHECK(is_400_for(validate_rerank(ojson{{"query", "q"}, {"documents", docs}, {"top_n", 0}}), "top_n"));
    CHECK(is_400_for(validate_rerank(ojson{{"query", "q"}, {"documents", docs}, {"top_n", -1}}), "top_n"));
    CHECK(is_400_for(validate_rerank(ojson{{"query", "q"}, {"documents", docs}, {"top_n", 1.5}}), "top_n"));
    CHECK(is_400_for(validate_rerank(ojson{{"query", "q"}, {"documents", docs}, {"return_documents", "yes"}}), "return_documents"));
    CHECK(!validate_rerank(ojson{{"query", "q"}, {"documents", docs}}));
    CHECK(!validate_rerank(ojson{{"query", "q"}, {"documents", docs}, {"model", "m"}, {"instruction", "i"},
                                 {"top_n", 5}, {"return_documents", true}}));

    CHECK(is_400_for(validate_cancel_request_id(ojson{{"request_id", 123}}), "request_id"));
    CHECK(!validate_cancel_request_id(ojson{{"request_id", "req_1"}}));
    CHECK(!validate_cancel_request_id(empty));  // absent: the handler's own message (WP-02)

    // error_body delegates to error_model so server.cpp renders it per route protocol.
    const auto e = error_body("x", 400, "model");
    CHECK(e["error"]["code"].is_number_integer());
    CHECK(error_body("x", 403)["error"]["param"].is_null());
    const auto extracted = flm::error_model::extract_error(e);
    CHECK(extracted.has_value() && extracted->status == 400 && extracted->param == "model");
    if (extracted) {
        const auto oll = flm::error_model::body_for(flm::error_model::Protocol::Ollama, *extracted);
        CHECK(oll.size() == 1 && oll["error"] == "x");
    }
}
}  // namespace

int main() {
    test_device_queue();
    test_exclusive_fence_and_cancellation();
    test_cancel_racing_device_release();
    test_dispatch_with_an_occupied_peer();
    test_exclusive_queue_drains_once();
    test_failed_lookup_falls_back_to_exclusive();
    test_try_acquire_exclusive_and_busy_state();
    test_route_path();
    test_engine_routes_take_npu_queue();
    test_origins();
    test_hosts();
    test_cors_headers();
    test_generation_parameters();
    test_required_fields();
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all passed\n");
    return 0;
}
