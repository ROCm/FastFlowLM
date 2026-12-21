/// \file generation.cpp
/// \brief From a single pinned header fixture through the engine ABI. No real DLLs or I/O.
#include "models/qwen4/adaptive/generation.hpp"
#include "executor_fixture.hpp"
#include "modules/sampler.hpp"

namespace {
using namespace executor_fixture;

struct Package {
    const GgufDirectory* dir = nullptr;
    mutable int validations = 0, opens = 0;
    bool stale = false;
    void check_current(const std::filesystem::path& path) const {
        TEST_REQUIRE(path == "fixture");
        ++validations;
        if (stale) throw std::runtime_error("changed fixture");
    }
    const GgufDirectory& directory(std::stop_token stop) const {
        TEST_REQUIRE(!stop.stop_requested() && dir);
        return *dir;
    }
};
struct Source : Disk {
    Source(const std::shared_ptr<const Package>& files, uint32_t wait, uint32_t drain) {
        TEST_REQUIRE(wait == 20 && drain == 30 && files->validations);
        ++files->opens;
    }
};

PhaseEnvelope phase(uint64_t id) {
    PhaseEnvelope e{id, {}};
    e.bounds.fill(Charge{10, 20, 5, 3, 4, 0});
    return e;
}

struct Lease {
    struct alignas(256) Arena { std::array<std::byte, 116659968> bytes; };
    std::unique_ptr<Arena> state = std::make_unique_for_overwrite<Arena>();
    std::vector<std::byte> bridge = std::vector<std::byte>(kReadBytes);
    std::vector<float> output = std::vector<float>(kStoredRows);
    std::stop_source hard;
    Calls calls{bridge};
    GenerationBinding binding;
    std::optional<uint64_t> available = 42;
    static inline std::unique_ptr<Lease> held;

    explicit Lease(Layout layout) : binding{
        kPlans, layout, 3, calls.api(), calls.transfers(),
        {reinterpret_cast<void*>(kBackbone), WeightPlan::bytes(layout)},
        {reinterpret_cast<void*>(kBank), 1ULL << 30}, state->bytes, bridge, {}, output,
        phase(30), phase(31), phase(32), 10, 20, 30, hard.get_token()} {
        calls.arena = state->bytes;
    }
    std::pair<Headroom, uint64_t> observe(uint64_t id) const {
        Headroom h{id, 99, {}};
        h.available.fill(available);
        return {h, 100};
    }
    static void quarantine(std::unique_ptr<Lease> owner) noexcept { held = std::move(owner); }
};

using Instance = HipepGeneration<Lease, Package, Source>;

void denied() {
    auto package = std::make_shared<Package>();
    RequireThrows<std::invalid_argument>([&] { Instance::open(nullptr, package, "fixture", {}); });
    auto lease = std::make_unique<Lease>(Layout::D1io);
    lease->available.reset();
    RequireThrows<TextRefused>([&] { Instance::open(std::move(lease), package, "fixture", {}); });
    lease = std::make_unique<Lease>(Layout::D1io);
    lease->hard.request_stop();
    RequireThrows<TextRefused>([&] { Instance::open(std::move(lease), package, "fixture", {}); });
    lease = std::make_unique<Lease>(Layout::D1io);
    std::stop_source caller;
    caller.request_stop();
    RequireThrows<TextCancelled>([&] { Instance::open(std::move(lease), package, "fixture", caller.get_token()); });
    lease = std::make_unique<Lease>(Layout::D1io);
    lease->binding.decode.identity = lease->binding.prefill.identity;
    RequireThrows<std::invalid_argument>([&] { Instance::open(std::move(lease), package, "fixture", {}); });
    lease = std::make_unique<Lease>(Layout::D1io);
    lease->binding.decode.bounds[static_cast<size_t>(Resource::Locked)].reset();
    RequireThrows<TextRefused>([&] { Instance::open(std::move(lease), package, "fixture", {}); });
    lease = std::make_unique<Lease>(Layout::D1io);
    lease->binding.prefill.bounds[static_cast<size_t>(Resource::SystemCommit)]->pending = 100;
    RequireThrows<TextRefused>([&] { Instance::open(std::move(lease), package, "fixture", {}); });
    TEST_REQUIRE(!package->opens && !Lease::held);
}

void integration() {
    auto directory = header_input::read();
    auto package = std::make_shared<Package>();
    package->dir = &directory;
    auto lease = std::make_unique<Lease>(Layout::D1io);
    auto& device = *lease;
    {
        TextBackend<Instance> backend(Instance::open(std::move(lease), package, "fixture", {}));
        causal_lm& engine = backend.engine();
        TEST_REQUIRE(package->opens == 1 && device.calls.projections == 41);
        sampler_config config;
        config.top_k = 1;
        config.repeat_last_n = 0;
        config.has_rng_seed = true;
        Sampler sampler(kTextRows, config);
        std::vector<int> ids(34, 4);
        backend.begin({ids, 2}, {});
        auto first = engine.prefill(ids);
        TEST_REQUIRE(first.size() == kTextRows && sampler.sample(first) == 0 && engine.checkpoint() == 34);
        auto second = engine.forward(0);
        TEST_REQUIRE(float(second[0]) == 2.f && sampler.sample(second) == 0);
        backend.finish();
        package->stale = true;
        RequireThrows<std::runtime_error>([&] { backend.begin({ids, 1}, {}); });
        TEST_REQUIRE(engine.get_current_context_length() == 35 && device.calls.routes == 120);
        package->stale = false;
        ids.push_back(7);
        backend.begin({ids, 1}, {});
        TEST_REQUIRE(engine.restore() == 34);
        std::vector<int> suffix{7};
        auto after = engine.prefill(suffix);
        TEST_REQUIRE(float(after[0]) == 3.f && backend.replayed_tokens() == 34);
        backend.finish();
        TEST_REQUIRE(device.calls.routes == 240 && device.calls.heads == 3 && package->opens == 1);
        backend.begin({ids, 1}, {});
        engine.clear_context();
        device.calls.stop_on_sync = &device.hard;
        const auto before = device.calls.fences;
        RequireThrows<TextRefused>([&] { engine.prefill(ids); });
        TEST_REQUIRE(!backend.poisoned() && !engine.get_current_context_length());
        TEST_REQUIRE(device.calls.fences == before + 1 && device.calls.heads == 3);
        RequireThrows<TextRefused>([&] { backend.begin({ids, 1}, {}); });
    }
    TEST_REQUIRE(!Lease::held);
    lease = std::make_unique<Lease>(Layout::Cio);
    lease->calls.fail_sync = true;
    RequireThrows<std::runtime_error>([&] { Instance::open(std::move(lease), package, "fixture", {}); });
    TEST_REQUIRE(Lease::held && Lease::held->calls.fences == 1 && !Lease::held->calls.steps);
    Lease::held.reset(); // substituted calls never submitted device work
    lease = std::make_unique<Lease>(Layout::Cio);
    lease->calls.fails = 1;
    {
        TextBackend<Instance> backend(Instance::open(std::move(lease), package, "fixture", {}));
        std::vector<int> ids{42};
        backend.begin({ids, 1}, {});
        RequireThrows<std::runtime_error>([&] { backend.engine().prefill(ids); });
        TEST_REQUIRE(backend.poisoned());
    }
    TEST_REQUIRE(Lease::held && Lease::held->calls.routed == 1 && !Lease::held->calls.heads);
    Lease::held.reset();
}
} // namespace

// Instantiate the real Windows file/transport pairing too, without opening a package.
template class flm::qwen4::adaptive::HipepGeneration<Lease>;

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--headers") {
        RunTest(integration, "one leased decoder to FLM sampler, replay, stale package, hard stop and two quarantines");
        return 0;
    }
    if (argc != 1) return 2;
    RunTest(denied, "reject missing lease, telemetry, stopped device, phase alias or uncovered later phases before IO");
}
