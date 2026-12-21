/// \file generation.cpp
/// \brief From a single pinned header fixture through the engine ABI. No real DLLs or I/O.
#include "models/qwen4/adaptive/generation.hpp"
#include "executor_fixture.hpp"
#include "modules/sampler.hpp"

#include <thread>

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
    static inline bool stuck = false;
    static inline int readers = 0;
    Source(const std::shared_ptr<const Package>& files, uint32_t wait, uint32_t drain) {
        TEST_REQUIRE(wait == 20 && drain == 30 && files->validations);
        ++files->opens;
        ++readers;
    }
    ~Source() { --readers; }
    View take(size_t i, std::stop_token stop) const {
        if (stuck) throw std::runtime_error("late read");
        return Disk::take(i, stop);
    }
    bool cancel_and_drain() noexcept { return !stuck; }
};

PhaseEnvelope phase(uint64_t id) {
    PhaseEnvelope e{id, {}};
    e.bounds.fill(Charge{10, 20, 5, 3, 4, 0});
    return e;
}

constexpr size_t index(Resource r) { return static_cast<size_t>(r); }

Assessment refusal(auto&& attempted) {
    try {
        attempted();
    } catch (const TextRefused& e) {
        TEST_REQUIRE(e.assessment.pressure == Condition::Critical);
        return e.assessment;
    }
    throw std::runtime_error("expected a resource refusal");
}

struct Budget {
    FixedProfile profile;
    std::array<Headroom, 3> before{};

    explicit Budget(Layout layout) : profile{kPlans, layout, 3, 10, {phase(30), phase(31), phase(32)}, {}, 0, 0} {
        // Fictional attribution: 100% dedicated and local. Deliberately
        // distinct from a second control with partial shared residency.
        const uint64_t device = layout == Layout::Cio ? 4333052160ULL : 3049595136ULL;
        constexpr uint64_t host = 4770330;
        profile.fixed = {host, host, host, 2ULL << 20, device, 0, device, 0, device, 0};
        for (size_t i = 0; i < before.size(); ++i) {
            auto& h = before[i];
            h.identity = profile.phases[i].identity;
            h.oldest_ms = 99;
            for (size_t r = 0; r < h.available.size(); ++r) {
                const auto unit = r < 3 ? kHostSlotBytes : 0;
                profile.phases[i].bounds[r]->per_slot = unit;
                h.available[r] = *profile.fixed[r] + 42 + 4 * unit;
            }
        }
    }
    auto reserve(uint32_t ceiling = 0) const {
        return FixedReservation::prepare(profile, before, 100, ceiling);
    }
};

void charges() {
    const auto ddr = index(Resource::PhysicalDdr), commit = index(Resource::SystemCommit);
    const auto local = index(Resource::LocalBudget), shared = index(Resource::ProcessShared);
    for (const auto layout : {Layout::D1io, Layout::Cio}) {
        Budget b(layout);
        TEST_REQUIRE(!b.reserve().retained_bytes());
        TEST_REQUIRE(b.reserve(8).retained_bytes() == 4 * kHostSlotBytes);
        // One byte in a later phase governs the same immutable allocation.
        --*b.before[2].available[commit];
        const auto hold = b.reserve(8);
        TEST_REQUIRE(hold.retained_bytes() == 3 * kHostSlotBytes);
        HeldSample sample{{31, 101, {}}, {}, 101};
        sample.room.available.fill(42);
        sample.visible = hold.charge(Stage::Prefill);
        TEST_REQUIRE(*sample.visible[ddr] == 4770330 + 3 * kHostSlotBytes);
        auto check = [&] { return hold.recheck(Stage::Prefill, sample); };
        TEST_REQUIRE(check().pressure == Condition::Normal);
        *sample.visible[ddr] -= 5;
        TEST_REQUIRE(check().reason == Refusal::Insufficient && check().deficit == 1);
        sample.room.temporary[ddr] = 1;
        TEST_REQUIRE(check().reason == Refusal::Transient);
        *sample.visible[ddr] += 6;
        TEST_REQUIRE(check().reason == Refusal::Identity);
        sample.visible[ddr].reset();
        TEST_REQUIRE(check().reason == Refusal::MissingSample);
        sample.visible = hold.charge(Stage::Prefill);
        sample.room.oldest_ms = 100;
        TEST_REQUIRE(check().reason == Refusal::Stale);
        sample.room.oldest_ms = 101;
        TEST_REQUIRE(hold.recheck(Stage::Decode, sample).reason == Refusal::Identity);
        auto invalid = [&](auto change) {
            auto copy = b;
            change(copy);
            RequireThrows<TextRefused>([&] { copy.reserve(8); });
        };
        invalid([&](Budget& x) { --*x.profile.fixed[local]; });
        invalid([&](Budget& x) { --*x.profile.fixed[ddr]; });
        invalid([&](Budget& x) { x.profile.fixed[shared].reset(); });
        invalid([&](Budget& x) { x.profile.shared.reset(); });
        invalid([&](Budget& x) { x.profile.nonlocal = UINT64_MAX; });
        invalid([&](Budget& x) { x.profile.phases[0].bounds[ddr]->pending = UINT64_MAX; });
        invalid([&](Budget& x) { x.before[2].available[commit].reset(); });
        invalid([&](Budget& x) { x.before[1].oldest_ms = 89; });
        invalid([&](Budget& x) { x.profile.shared = 1; });
        // Shared bytes count in physical headroom. That does not make them
        // nonlocal and does not increase any independent graphics budget.
        b.profile.shared = 4096;
        for (auto r : {ddr, shared, index(Resource::AdapterShared)}) {
            *b.profile.fixed[r] += 4096;
            for (auto& h : b.before) *h.available[r] += 4096;
        }
        TEST_REQUIRE(b.reserve(8).retained_bytes() == 3 * kHostSlotBytes);
        *b.before[0].available[shared] = 4096 + 38;
        TEST_REQUIRE(!b.reserve(8).retained_bytes());
        --*b.before[0].available[shared];
        RequireThrows<TextRefused>([&] { b.reserve(8); });
    }
}

void boundaries() {
    const auto locked = index(Resource::Locked), commit = index(Resource::SystemCommit);
    for (const auto layout : {Layout::D1io, Layout::Cio}) {
        Budget b(layout);
        const auto ceiling = (layout == Layout::Cio ? 36u : 40u) * 256;
        for (auto& h : b.before) h.available.fill(UINT64_MAX);
        TEST_REQUIRE(b.reserve(ceiling).retained_bytes() == ceiling * kHostSlotBytes);
        RequireThrows<std::invalid_argument>([&] { b.reserve(ceiling + 1); });
        b.profile.phases[0].bounds[locked]->per_slot = UINT64_MAX;
        TEST_REQUIRE(!b.reserve(ceiling).retained_bytes());
        b.profile.max_compile_calls = layout == Layout::Cio ? 467 : 434;
        TEST_REQUIRE(!b.reserve(ceiling).retained_bytes());
        ++b.profile.max_compile_calls;
        RequireThrows<std::invalid_argument>([&] { b.reserve(); });
        b.profile.max_compile_calls = 0;
        b.profile.plans.tail = b.profile.plans.decode;
        RequireThrows<std::invalid_argument>([&] { b.reserve(); });
    }
    Budget b(Layout::D1io);
    b.before[0].available[locked] = *b.profile.fixed[locked] + 37;
    b.before[0].temporary[locked] = 1;
    auto check = [&] { return refusal([&] { b.reserve(); }); };
    TEST_REQUIRE(check().reason == Refusal::Transient);
    // Remove the synthetic four slots of room before testing a fixed
    // 10 + 20 + 100 + 3 cost against just 42 bytes of remaining headroom.
    b.before[1].available[commit] = *b.profile.fixed[commit] + 42;
    b.profile.phases[1].bounds[commit]->pending = 100;
    auto a = check();
    TEST_REQUIRE(a.reason == Refusal::Insufficient && a.deficit == 91 && a.limiting == Resource::SystemCommit);
    b.before[1].temporary[commit] = 91;
    b.before[2].available[locked].reset();
    TEST_REQUIRE(check().reason == Refusal::MissingSample);
}

struct Lease {
    struct alignas(256) Arena { std::array<std::byte, 116659968> bytes; };
    std::unique_ptr<Arena> state = std::make_unique_for_overwrite<Arena>();
    std::vector<std::byte> bridge = std::vector<std::byte>(kReadBytes);
    std::vector<float> output = std::vector<float>(kStoredRows);
    std::stop_source hard;
    Calls calls{bridge};
    GenerationBinding binding;
    bool outstanding = false, transient_load = false;
    std::optional<uint64_t> available = 42;
    static inline Lease* live = nullptr;
    bool drained = false, released = true;
    int checks = 0, releases = 0;

    explicit Lease(Layout layout) : binding{
        kPlans, layout, 3, calls.api(), calls.transfers(),
        {reinterpret_cast<void*>(kBackbone), WeightPlan::bytes(layout)},
        {reinterpret_cast<void*>(kBank), 1ULL << 30}, state->bytes, bridge, {}, output,
        Budget(layout).reserve(), 20, 30, hard.get_token()} {
        calls.arena = state->bytes;
        TEST_REQUIRE(!live);
        live = this;
    }
    HeldSample observe(Stage stage) const {
        HeldSample sample{{binding.reservation.phase(stage).identity, 101, {}}, {}, 101};
        sample.room.available.fill(available);
        sample.visible = binding.reservation.charge(stage);
        if (transient_load && stage == Stage::Load) {
            sample.room.available[index(Resource::Locked)] = 37;
            sample.room.temporary[index(Resource::Locked)] = 1;
        }
        if (outstanding && stage == Stage::Decode) *sample.visible[index(Resource::SystemCommit)] -= 5;
        return sample;
    }
    bool quiescent() noexcept {
        ++checks;
        return drained;
    }
    bool release() noexcept {
        ++releases;
        return !Source::readers && released;
    }
    ~Lease() { live = nullptr; }
};

using Instance = HipepGeneration<Lease, Package, Source>;

void occupied(const std::shared_ptr<Package>& package) {
    int calls = 0;
    RequireThrows<std::logic_error>([&] {
        Instance::open([&] { ++calls; return std::unique_ptr<Lease>(); }, package, "fixture", {});
    });
    TEST_REQUIRE(!calls);
}

void retirement() {
    auto package = std::make_shared<Package>();
    // Even an early rejection cannot credit a release that has not succeeded.
    auto acquire = [] {
        auto lease = std::make_unique<Lease>(Layout::D1io);
        lease->available.reset();
        lease->released = false;
        return lease;
    };
    RequireThrows<TextRefused>([&] { Instance::open(acquire, package, "fixture", {}); });
    std::weak_ptr<Package> files = package;
    package.reset();
    TEST_REQUIRE(!files.expired() && Lease::live && Lease::live->releases == 1);
    occupied(files.lock());
    TEST_REQUIRE(!Instance::try_retire() && Lease::live->releases == 2 && !Lease::live->checks);
    Lease::live->released = true;
    bool first = false, second = false;
    {
        std::jthread a([&] { first = Instance::try_retire(); });
        std::jthread b([&] { second = Instance::try_retire(); });
    }
    TEST_REQUIRE(first != second && !Lease::live && files.expired());
    TEST_REQUIRE(!Instance::try_retire());
    int attempts = 0;
    auto denied = [&]() -> std::unique_ptr<Lease> {
        ++attempts;
        throw std::runtime_error("no allocation");
    };
    for (int i = 0; i < 2; ++i)
        RequireThrows<std::runtime_error>([&] { Instance::open(denied, std::make_shared<Package>(), "fixture", {}); });
    TEST_REQUIRE(attempts == 2);
}

void denied() {
    auto package = std::make_shared<Package>();
    std::unique_ptr<Lease> lease;
    auto open = [&](std::stop_token stop = {}) {
        return Instance::open([&] { return std::move(lease); }, package, "fixture", stop);
    };
    RequireThrows<std::invalid_argument>([&] { open(); });
    lease = std::make_unique<Lease>(Layout::D1io);
    lease->available.reset();
    RequireThrows<TextRefused>([&] { open(); });
    lease = std::make_unique<Lease>(Layout::D1io);
    lease->hard.request_stop();
    RequireThrows<TextRefused>([&] { open(); });
    std::stop_source caller;
    caller.request_stop();
    RequireThrows<TextCancelled>([&] { open(caller.get_token()); });
    lease = std::make_unique<Lease>(Layout::D1io);
    Budget bad(Layout::D1io);
    bad.profile.phases[2].identity = bad.profile.phases[1].identity;
    RequireThrows<std::invalid_argument>([&] { bad.reserve(); });
    bad = Budget(Layout::D1io);
    bad.profile.phases[2].bounds[index(Resource::Locked)].reset();
    RequireThrows<TextRefused>([&] { bad.reserve(); });
    lease->binding.ep.max_compile_calls = 1;
    TEST_REQUIRE(!lease->binding.reservation.matches(lease->binding));
    Budget cold(Layout::D1io);
    cold.profile.max_compile_calls = 1;
    TEST_REQUIRE(cold.reserve().matches(lease->binding));
    RequireThrows<std::invalid_argument>([&] { open(); });
    lease = std::make_unique<Lease>(Layout::D1io);
    lease->binding.device++;
    RequireThrows<std::invalid_argument>([&] { open(); });
    lease = std::make_unique<Lease>(Layout::D1io);
    lease->binding.arena = lease->binding.arena.subspan(1);
    RequireThrows<std::invalid_argument>([&] { open(); });
    lease = std::make_unique<Lease>(Layout::D1io);
    lease->binding.reservation = Budget(Layout::D1io).reserve(1);
    RequireThrows<std::invalid_argument>([&] { open(); });
    lease = std::make_unique<Lease>(Layout::D1io);
    lease->outstanding = true;
    lease->transient_load = true;
    const auto a = refusal(open);
    TEST_REQUIRE(a.reason == Refusal::Insufficient && a.deficit == 1 && a.limiting == Resource::SystemCommit);
    TEST_REQUIRE(!package->opens && !Lease::live);
}

void integration() {
    auto directory = header_input::read();
    auto package = std::make_shared<Package>();
    package->dir = &directory;
    auto lease = std::make_unique<Lease>(Layout::D1io);
    auto open = [&] { return Instance::open([&] { return std::move(lease); }, package, "fixture", {}); };
    auto& device = *lease;
    {
        TextBackend<Instance> backend(open());
        occupied(package);
        TEST_REQUIRE(!Instance::try_retire());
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
        device.outstanding = true;
        RequireThrows<TextRefused>([&] { backend.begin({ids, 2}, {}); });
        TEST_REQUIRE(engine.get_current_context_length() == 35 && device.calls.routes == 120);
        device.outstanding = false;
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
    TEST_REQUIRE(!Lease::live && !Source::readers);
    lease = std::make_unique<Lease>(Layout::Cio);
    Source::stuck = true;
    RequireThrows<std::runtime_error>(open);
    TEST_REQUIRE(Lease::live && Source::readers == 1 && !Lease::live->releases);
    Lease::live->drained = true;
    TEST_REQUIRE(!Instance::try_retire() && !Lease::live->releases && Source::readers == 1);
    occupied(package);
    Source::stuck = false;
    TEST_REQUIRE(Instance::try_retire() && !Lease::live && !Source::readers);
    lease = std::make_unique<Lease>(Layout::Cio);
    lease->calls.fail_sync = true;
    RequireThrows<std::runtime_error>(open);
    TEST_REQUIRE(Lease::live && Lease::live->calls.fences == 1 && !Lease::live->calls.steps);
    TEST_REQUIRE(!Instance::try_retire() && !Lease::live->releases && Source::readers == 1);
    occupied(package);
    Lease::live->drained = true;
    Lease::live->released = false;
    TEST_REQUIRE(!Instance::try_retire() && Lease::live->releases == 1 && !Source::readers);
    occupied(package);
    Lease::live->released = true;
    TEST_REQUIRE(Lease::live->checks == 2 && Instance::try_retire() && !Lease::live);
    lease = std::make_unique<Lease>(Layout::Cio);
    lease->calls.fails = 1;
    {
        TextBackend<Instance> backend(open());
        std::vector<int> ids{42};
        backend.begin({ids, 1}, {});
        RequireThrows<std::runtime_error>([&] { backend.engine().prefill(ids); });
        TEST_REQUIRE(backend.poisoned());
    }
    TEST_REQUIRE(Lease::live && Lease::live->calls.routed == 1 && !Lease::live->calls.heads);
    TEST_REQUIRE(!Instance::try_retire() && !Lease::live->releases);
    Lease::live->drained = true;
    TEST_REQUIRE(Instance::try_retire() && !Lease::live && !Source::readers);
}
} // namespace

// Instantiate the real Windows file/transport pairing too, without opening a package.
template class flm::qwen4::adaptive::HipepGeneration<Lease>;

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--headers") {
        RunTest(integration, "one leased decoder to FLM sampler, replay, stale package, hard stop and three quarantines");
        return 0;
    }
    if (argc != 1) return 2;
    RunTest(charges, "D1io/Cio fixed bytes, tightest phase, shared UMA and pending vs observed charges");
    RunTest(boundaries, "full retention bounds, saturation, later permanent deficits before allocation");
    RunTest(denied, "reject mismatched compile allowance, bad lease, telemetry or uncovered phases before IO");
    RunTest(retirement, "retain charge and files until release, reject second acquisition, recover after denial");
}
