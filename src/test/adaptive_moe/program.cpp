/// \file program.cpp
/// \brief The function table is substituted, not the EP header, IR or plan selector.
#include "models/qwen4/adaptive/hipep_program.hpp"
#include "../phi4_core/test_support.hpp"

#include <deque>
#include <vector>

namespace {
using namespace flm::qwen4::adaptive;
constexpr TextPlans kPlans{11, 12, 13, 14, 33};
using Desc = hipep_backend_split_desc;
using Context = hipep_backend_ctx;
using Code = hipep_backend_code;

struct Probe {
    struct Entry { size_t count; int64_t rows, slots; int32_t gate_type; };
    std::deque<Entry> handles;
    size_t finds = 0, builds = 0, nodes = 0;
    size_t first_miss = 0;
    int status = HIPEP_BACKEND_STATUS_NOT_COMPILED;
    int denied = -1;
    bool bad_build = false;
    std::stop_source* cancel = nullptr;
    static inline std::vector<Entry> runs;
    static inline int run_error = 0;
    static Probe& get(Context* ctx) { return *reinterpret_cast<Probe*>(ctx); }
    static int version() { return 6; }
    static int supports(Context* ctx, const Desc* desc) {
        auto& p = get(ctx);
        TEST_REQUIRE(desc->abi == 6 && desc->ggml_version == 10000);
        TEST_REQUIRE(desc->tensors[desc->n_tensors - 1].in_split);
        return ++p.nodes != static_cast<size_t>(p.denied);
    }
    static Code* make(Probe& p, const Desc* d) {
        const auto* t = d->tensors;
        const auto n = d->n_tensors;
        p.handles.push_back({n, n == 26 ? t[1].ne[2] : 1, n == 26 ? t[0].ne[2] : 0, t[0].type});
        return reinterpret_cast<Code*>(&p.handles.back());
    }
    static Code* find(Context* ctx, const Desc* d, int* status_out) {
        auto& p = get(ctx);
        ++p.finds;
        if (p.finds == p.first_miss) p.status = HIPEP_BACKEND_STATUS_NOT_COMPILED;
        *status_out = p.status;
        return p.status == HIPEP_BACKEND_STATUS_READY ? make(p, d) : nullptr;
    }
    static Code* compile(Context* ctx, const Desc* d, int wait, int* status_out) {
        auto& p = get(ctx);
        TEST_REQUIRE(wait == 1 && p.status == HIPEP_BACKEND_STATUS_NOT_COMPILED);
        ++p.builds;
        if (p.cancel) p.cancel->request_stop();
        *status_out = p.bad_build ? HIPEP_BACKEND_STATUS_COMPILING : HIPEP_BACKEND_STATUS_READY;
        return make(p, d);
    }
    static int run(Code* code, void* const* data, void* stream) {
        TEST_REQUIRE(code && data && !stream);
        runs.push_back(*reinterpret_cast<Entry*>(code));
        return run_error;
    }
    HipepApi api() { return {reinterpret_cast<Context*>(this), version, supports, find, compile, run}; }
};

void cached_only() {
    Probe p;
    p.status = HIPEP_BACKEND_STATUS_READY;
    p.first_miss = 467; // Last one-row Cio split, after 466 warm hits.
    RequireThrows<std::runtime_error>([&] { HipepProgram program(p.api(), Layout::Cio, kPlans, {}); });
    TEST_REQUIRE(p.finds == 467 && !p.builds && p.handles.size() == 466);

    Probe partial;
    partial.status = HIPEP_BACKEND_STATUS_READY;
    partial.first_miss = 433;
    auto api = partial.api();
    api.max_compile_calls = 1;
    RequireThrows<std::runtime_error>([&] { HipepProgram program(api, Layout::D1io, kPlans, {}); });
    TEST_REQUIRE(partial.finds == 434 && partial.builds == 1 && partial.handles.size() == 433);
    TEST_REQUIRE(api.max_compile_calls == 1);
}

void coverage(bool cached) {
    Probe::runs.clear();
    for (auto layout : {Layout::D1io, Layout::Cio}) {
        Probe probe;
        const bool resident = layout == Layout::Cio;
        const size_t required = resident ? 467 : 434;
        if (cached) probe.status = HIPEP_BACKEND_STATUS_READY;
        auto api = probe.api();
        api.max_compile_calls = cached ? 0 : required;
        HipepProgram program(api, layout, kPlans, {});
        TEST_REQUIRE(probe.finds == required && probe.handles.size() == required);
        TEST_REQUIRE(probe.builds == (cached ? 0 : required) && probe.nodes > required);
        const auto nodes = probe.nodes;
        std::array<int32_t, 34> ids{};
        std::array<int, 26> values{};
        std::array<void*, 26> data{};
        for (int i : {0, 1, 2, 4, 7, 9, 25}) data[i] = &values[i];
        for (int n = 1; n <= 33; ++n) {
            const TextStep step{Phase::Prefill, n == 1 ? 13u : 12u, std::span(ids).first(n), 0, false, true};
            for (int layer : {0, 7, 8, 35, 36, 39}) {
                TEST_REQUIRE(program.run(Split::Routed, layer, step, data) == Drain::Complete);
                const auto& last = Probe::runs.back();
                TEST_REQUIRE(last.rows == n && last.count == 26);
                TEST_REQUIRE(last.gate_type == (layer < 8 ? 22 : 18));
                TEST_REQUIRE(last.slots == (layer < 8 || (resident && layer >= 36) ? 256 : 637));
            }
        }
        const TextStep decode{Phase::Decode, 14, ids, 33, false, true};
        for (int layer : {-1, 40})
            RequireThrows<std::invalid_argument>([&] { program.run(Split::Routed, layer, decode, data); });
        TEST_REQUIRE(program.run(Split::Routed, 8, decode, data) == Drain::Complete);
        TEST_REQUIRE(Probe::runs.back().rows == 1);
        TEST_REQUIRE(probe.finds == required && probe.nodes == nodes && probe.builds == (cached ? 0 : required));
    }
    TEST_REQUIRE(Probe::runs.size() == 398);
}

void admission() {
    Probe p;
    const auto load = [&](HipepApi api, std::stop_token stop = {}) {
        api.max_compile_calls = 1;
        HipepProgram ignored(api, Layout::D1io, kPlans, stop);
    };
    auto bad = p.api();
    bad.version = [] { return 5; };
    RequireThrows<std::runtime_error>([&] { load(bad); });
    bad = p.api();
    bad.run = nullptr;
    RequireThrows<std::invalid_argument>([&] { load(bad); });
    RequireThrows<std::invalid_argument>([&] {
        HipepProgram bad_layout(p.api(), static_cast<Layout>(99), kPlans, {});
    });
    TEST_REQUIRE(!p.finds && !p.nodes);
    p.denied = 1;
    RequireThrows<std::runtime_error>([&] { load(p.api()); });
    TEST_REQUIRE(!p.finds && !p.builds);
    for (int status : {HIPEP_BACKEND_STATUS_COMPILING, HIPEP_BACKEND_STATUS_REFUSED, HIPEP_BACKEND_STATUS_INVALID}) {
        p.status = status;
        RequireThrows<std::runtime_error>([&] { load(p.api()); });
    }
    TEST_REQUIRE(p.finds == 3 && !p.builds);
    p.status = HIPEP_BACKEND_STATUS_NOT_COMPILED;
    p.bad_build = true;
    RequireThrows<std::runtime_error>([&] { load(p.api()); });
    TEST_REQUIRE(p.builds == 1);
    std::stop_source stop;
    p.cancel = &stop;
    p.bad_build = false;
    RequireThrows<std::runtime_error>([&] { load(p.api(), stop.get_token()); });
    TEST_REQUIRE(p.builds == 2);
    RequireThrows<std::runtime_error>([&] { load(p.api(), stop.get_token()); });
    TEST_REQUIRE(p.builds == 2);
}

void quarantine() {
    Probe p;
    p.status = HIPEP_BACKEND_STATUS_READY;
    Probe::runs.clear();
    HipepProgram program(p.api(), Layout::D1io, kPlans, {});
    std::array<int32_t, 2> ids{};
    const TextStep step{Phase::Decode, 14, ids, 1, false, true};
    std::array<void*, 3> data{&p, &ids, nullptr};
    const auto call = [&] { return program.run(Split::Token, -1, step, data); };
    RequireThrows<std::invalid_argument>(call);
    data[2] = &program;
    RequireThrows<std::invalid_argument>([&] {
        auto bad = step;
        bad.plan = 13;
        program.run(Split::Token, -1, bad, data);
    });
    RequireThrows<std::invalid_argument>([&] { program.run(Split::Token, -1, step, std::span(data).first(2)); });
    TEST_REQUIRE(Probe::runs.empty());
    Probe::run_error = 7;
    TEST_REQUIRE(call() == Drain::Uncertain);
    Probe::run_error = 0;
    RequireThrows<std::logic_error>(call);
    TEST_REQUIRE(Probe::runs.size() == 1);
}
} // namespace

int main() {
    RunTest(cached_only, "late cache miss refuses without allowance; hits do not consume the single permitted compile");
    RunTest([] { coverage(false); }, "all 1..33 exact handles, both layouts, synchronous misses and no loop JIT");
    RunTest([] { coverage(true); }, "all 1..33 exact handles, both layouts, warm finds and no loop JIT");
    RunTest(admission, "reject ABI, unsupported node, non-ready status, missing call and cancelled preparation");
    RunTest(quarantine, "reject missing arguments and wrong plan before run; quarantine nonzero ABI status");
}
