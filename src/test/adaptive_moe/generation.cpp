/// \file generation.cpp
/// \brief From a single pinned header fixture through the engine ABI. No real DLLs or I/O.
#include "models/qwen4/adaptive/generation.hpp"
#include "models/qwen4/adaptive/windows_lease.hpp"
#include "executor_fixture.hpp"
#include "modules/sampler.hpp"

#include <thread>

namespace {
using namespace executor_fixture;

struct Package {
    const GgufDirectory* dir = nullptr;
    mutable int validations = 0, opens = 0, directories = 0;
    bool stale = false, bad_directory = false;
    std::stop_source* stop_on_read = nullptr;
    void check_current(const std::filesystem::path& path) const {
        TEST_REQUIRE(path == "fixture");
        ++validations;
        if (stale) throw std::runtime_error("changed fixture");
    }
    const GgufDirectory* directory(std::stop_token stop) const {
        ++directories;
        if (bad_directory) throw std::invalid_argument("bad fixture directory");
        if (stop_on_read) stop_on_read->request_stop();
        if (stop.stop_requested()) throw std::runtime_error("fixture directory cancelled");
        return dir;
    }
};

// Header-free admission tests must stop before constructing a decoder.
struct FixturePlan {
    std::optional<WeightPlan> plan;
    FixturePlan(const GgufDirectory* dir, Layout layout) {
        if (dir) plan.emplace(*dir, layout);
    }
    operator WeightPlan() && { return std::move(plan).value(); }
};

struct Source : Disk {
    static inline bool stuck = false;
    static inline int readers = 0;
    std::array<size_t, 2> shards{};
    std::array<uint64_t, 2> offsets{};
    Source(const std::shared_ptr<const Package>& files, uint32_t wait, uint32_t drain) {
        TEST_REQUIRE(wait == 20 && drain == 30 && files->validations);
        ++files->opens;
        ++readers;
    }
    ~Source() { --readers; }
    void submit(size_t i, size_t shard, uint64_t offset, size_t n) {
        Disk::submit(i, shard, offset, n);
        shards.at(i) = shard;
        offsets.at(i) = offset;
    }
    View take(size_t i, std::stop_token stop) {
        if (stuck) throw std::runtime_error("late read");
        const auto bytes = Disk::take(i, stop);
        if (auto& witness = Calls::active->d1io; witness)
            witness->read(shards[i], offsets[i], Bytes(page).first(bytes.size()));
        return bytes;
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
    RequireThrows<std::invalid_argument>([] { Budget(static_cast<Layout>(99)).reserve(); });
    for (const auto layout : {Layout::D1io, Layout::Cio}) {
        Budget b(layout);
        const auto ceiling = (layout == Layout::Cio ? 36u : 40u) * 256;
        for (auto& h : b.before) h.available.fill(UINT64_MAX);
        TEST_REQUIRE(b.reserve(ceiling).retained_bytes() == ceiling * kHostSlotBytes);
        RequireThrows<std::invalid_argument>([&] { b.reserve(ceiling + 1); });
        b.profile.phases[0].bounds[locked]->per_slot = UINT64_MAX;
        TEST_REQUIRE(!b.reserve(ceiling).retained_bytes());
        constexpr size_t budgets[][3] = {{1, 18, 19}, {33, 434, 467}};
        for (const auto& [rows, d1io, cio] : budgets) {
            b.profile.plans.rows = rows;
            b.profile.max_compile_calls = layout == Layout::Cio ? cio : d1io;
            TEST_REQUIRE(!b.reserve(ceiling).retained_bytes());
            ++b.profile.max_compile_calls;
            RequireThrows<std::invalid_argument>([&] { b.reserve(); });
        }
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
    mutable Stage checked_stage = Stage::Load;

    explicit Lease(Layout layout, std::stop_source monitor = {}) : hard(std::move(monitor)), binding{
        kPlans, layout, 3, calls.api(), calls.transfers(),
        {reinterpret_cast<void*>(kBackbone), WeightPlan::bytes(layout)},
        {reinterpret_cast<void*>(kBank), 1ULL << 30}, state->bytes, bridge, {}, output,
        Budget(layout).reserve(), 20, 30, hard.get_token()} {
        calls.arena = state->bytes;
        TEST_REQUIRE(!live);
        live = this;
    }
    GenerationBinding bind(const Initialization&, uint64_t, std::stop_token) const { return binding; }
    HeldSample observe(Stage stage) const {
        checked_stage = stage;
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

using Instance = HipepGeneration<Lease, Package, Source, GenerationBinding, FixturePlan>;

struct IsolatedLease : Lease {
    struct View : GenerationBinding {};
    using Lease::Lease;
    View bind(std::stop_token) const { return {binding}; }
    Assessment assess(Stage) const { return {Condition::Normal, Refusal::None, {}, 0, 0}; }
};
using Isolated = HipepGeneration<IsolatedLease, Package, Source, IsolatedLease::View, FixturePlan>;

// A product reservation must go through open() and its admission checks.
template<class T>
concept OpensIsolated = requires(std::shared_ptr<Package> files, std::unique_ptr<IsolatedLease> (*acquire)()) {
    T::open_isolated(files, "fixture", std::stop_token{}, acquire);
};
static_assert(OpensIsolated<Isolated> && !OpensIsolated<Instance>);

// Synthetic monitor only. All ten limits are independent even when they
// refer to the same UMA pages. No device or driver queries in the observer.
struct Start {
    std::stop_source hard;
    Initialization first;
    Initialization::Sample sample{{kPlans.generation, 90, {}}, 95};
    int observations = 0;
    std::stop_source* cancel = nullptr;
    bool halt = false, lose_monitor = false;

    explicit Start(std::stop_source monitor = {})
        : hard(std::move(monitor)), first{phase(kPlans.generation), {}, 10, Layout::D1io, hard.get_token()} {
        first.runtime.fill(7);
        sample.room.available.fill(45); // 10 + 20 + 5 + 3 + 7, no soft cushion
    }
    auto open(auto&& acquire, const std::shared_ptr<Package>& package, std::stop_token request = {}) {
        return Instance::open(first, [&] {
            ++observations;
            if (cancel) cancel->request_stop();
            if (halt) hard.request_stop();
            if (lose_monitor) hard = std::stop_source(std::nostopstate);
            return sample;
        }, acquire, package, "fixture", request);
    }
};

// Real owner, synthetic device address space. No allocations on a GPU.
void windows_lease() {
    for (auto layout : {Layout::D1io, Layout::Cio}) {
        for (int fault = 0; fault <= 7; ++fault) {
            Budget b(layout);
            const auto reserved = b.reserve(1);
            Start start;
            start.first.layout = fault == 7 ? (layout == Layout::Cio ? Layout::D1io : Layout::Cio) : layout;
            Calls calls({});
            static std::vector<size_t> amounts;
            static std::vector<uintptr_t> freed;
            static int failure;
            amounts.clear();
            freed.clear();
            failure = fault;
            int retired = 0;
            WindowsLease lease(reserved, start.hard.get_token(), 20, 30, {
                calls.api(), calls.transfers(),
                [](void** ptr, size_t bytes) {
                    amounts.push_back(bytes);
                    if (failure == 2 && amounts.size() == 2) return hipErrorOutOfMemory;
                    *ptr = reinterpret_cast<void*>(kBackbone + (amounts.size() - 1) * (1ULL << 32));
                    return hipSuccess;
                },
                [](void* ptr) {
                    freed.push_back(reinterpret_cast<uintptr_t>(ptr));
                    return failure == 4 ? hipErrorInvalidValue : hipSuccess;
                },
                [&](Stage stage) {
                    auto h = b.before[static_cast<size_t>(stage)];
                    h.oldest_ms = 101;
                    if (fault == 5 && stage == Stage::Decode) h.available[0].reset();
                    HeldSample result{h, {}, 101};
                    result.visible.fill(0);
                    return result;
                },
                [&] { return ++retired > (fault == 6 ? 1 : 0); }});
            const auto bind = [&] { return lease.bind(start.first, fault == 1 ? 99 : 95, {}); };
            if (fault == 1 || fault == 7) RequireThrows<std::invalid_argument>(bind);
            else if (fault == 2) RequireThrows<std::runtime_error>(bind);
            else if (fault == 5) TEST_REQUIRE(refusal(bind).reason == Refusal::MissingSample);
            else {
                const auto view = bind();
                TEST_REQUIRE(reserved.matches(view, 95));
                TEST_REQUIRE(amounts == (std::vector<size_t>{WeightPlan::bytes(layout), 1ULL << 30, 116659968}));
                TEST_REQUIRE(view.retained.size() == kHostSlotBytes && view.output.size() == kStoredRows);
                RequireThrows<std::logic_error>(bind);
            }
            if (fault == 1 || fault == 5 || fault == 7) TEST_REQUIRE(amounts.empty());
            if (fault == 3) {
                calls.fail_sync = true;
                TEST_REQUIRE(!lease.release() && freed.empty() && !retired);
                calls.fail_sync = false;
            }
            if (fault == 4) {
                TEST_REQUIRE(!lease.release() && !lease.release() && freed.size() == 1 && !retired);
                continue; // ambiguous free: never free again or credit release
            }
            if (fault == 6) TEST_REQUIRE(!lease.release() && retired == 1 && freed.size() == 3);
            TEST_REQUIRE(lease.release() && lease.release());
            TEST_REQUIRE(retired == (fault == 6 ? 2 : 1));
            TEST_REQUIRE(freed.size() == (fault == 2 ? 1 : amounts.size()));
            for (size_t i = 0; i < freed.size(); ++i)
                TEST_REQUIRE(freed[i] == kBackbone + (freed.size() - i - 1) * (1ULL << 32));
        }
    }
}

void before_payload() {
    Start s;
    auto auth = phase(80);
    int checks = 0;
    auto load = [&] {
        s.first.require_payload(auth, [&](uint64_t identity) {
            ++checks;
            auto sample = s.sample;
            sample.room.identity = identity;
            return sample;
        });
    };
    const auto old = std::exchange(s.first.runtime[9], std::nullopt);
    TEST_REQUIRE(refusal(load).reason == Refusal::UnknownBound && checks == 1);
    s.first.runtime[9] = old;
    auth.bounds[0]->mandatory += 8;
    TEST_REQUIRE(refusal(load).deficit == 1 && checks == 3);
    --auth.bounds[0]->mandatory;
    load();
    TEST_REQUIRE(checks == 5);
    auth.identity = s.first.application.identity;
    TEST_REQUIRE(refusal(load).reason == Refusal::Identity);
    auth.identity = 80;
    s.hard.request_stop();
    TEST_REQUIRE(refusal(load).reason == Refusal::HardStop);
}

void invalid_directory(bool isolated) {
    auto package = std::make_shared<Package>();
    package->bad_directory = true;
    Start s;
    int calls = 0;
    RequireThrows<std::invalid_argument>([&] {
        if (isolated) {
            Isolated::open_isolated(package, "fixture", s.hard.get_token(), [&] {
                ++calls;
                return std::make_unique<IsolatedLease>(Layout::D1io, s.hard);
            });
        } else {
            s.open([&](std::stop_token) {
                ++calls;
                return std::make_unique<Lease>(Layout::D1io, s.hard);
            }, package);
        }
    });
    TEST_REQUIRE(package->directories == 1 && !calls && !package->opens && !Lease::live);
}

void directory_interruption() {
    Start s;
    auto package = std::make_shared<Package>();
    int calls = 0;
    auto acquire = [&](std::stop_token) { ++calls; return std::unique_ptr<Lease>(); };
    const auto result = refusal([&] {
        Instance::open(s.first, [&] {
            if (package->directories) s.sample.room.available[0] = 44;
            return s.sample;
        }, acquire, package, "fixture", {});
    });
    TEST_REQUIRE(result.reason == Refusal::Insufficient && package->directories == 1 && !calls);
    s = Start{};
    std::stop_source request;
    package->stop_on_read = &request;
    RequireThrows<TextCancelled>([&] { s.open(acquire, package, request.get_token()); });
    package->stop_on_read = &s.hard;
    TEST_REQUIRE(refusal([&] { s.open(acquire, package); }).reason == Refusal::HardStop);
    TEST_REQUIRE(!calls && !package->opens);
}

void before_acquire() {
    auto package = std::make_shared<Package>();
    package->stale = true;
    Start s;
    int calls = 0;
    auto acquire = [&](std::stop_token) { ++calls; return std::make_unique<Lease>(Layout::D1io, s.hard); };
    auto open = [&] { return s.open(acquire, package); };
    RequireThrows<std::runtime_error>(open);
    TEST_REQUIRE(package->validations == 1 && !s.observations && !calls && !package->opens);
    package->stale = false;
    for (size_t r = 0; r < s.first.runtime.size(); ++r) {
        s = Start{};
        s.first.runtime[r].reset();
        auto a = refusal(open);
        TEST_REQUIRE(a.reason == Refusal::UnknownBound && a.limiting == static_cast<Resource>(r));
        s.first.runtime[r] = UINT64_MAX;
        TEST_REQUIRE(refusal(open).reason == Refusal::UnknownBound);
        s.first.runtime[r] = 7;
        s.sample.room.available[r].reset();
        TEST_REQUIRE(refusal(open).reason == Refusal::MissingSample);
        s.sample.room.available[r] = 44;
        a = refusal(open);
        TEST_REQUIRE(a.reason == Refusal::Insufficient && a.deficit == 1 && a.limiting == static_cast<Resource>(r));
        s.sample.room.temporary[r] = 1;
        TEST_REQUIRE(refusal(open).reason == Refusal::Transient);
        s.first.application.bounds[r].reset();
        TEST_REQUIRE(refusal(open).reason == Refusal::UnknownBound);
    }
    s = Start{};
    s.sample.room.oldest_ms = 84;
    TEST_REQUIRE(refusal(open).reason == Refusal::Stale);
    s.sample.room.oldest_ms = 96;
    TEST_REQUIRE(refusal(open).reason == Refusal::Stale);
    s = Start{};
    s.first.age_ms = 0;
    TEST_REQUIRE(refusal(open).reason == Refusal::Stale);
    s = Start{};
    ++s.sample.room.identity;
    TEST_REQUIRE(refusal(open).reason == Refusal::Identity);
    s = Start{};
    s.first.hard_stop = {};
    TEST_REQUIRE(refusal(open).reason == Refusal::HardStop);
    s = Start{};
    s.lose_monitor = true;
    TEST_REQUIRE(refusal(open).reason == Refusal::HardStop && !calls);
    for (bool halt : {false, true}) {
        s = Start{};
        std::stop_source caller;
        s.cancel = &caller;
        s.halt = halt;
        auto run = [&] { s.open(acquire, package, caller.get_token()); };
        if (halt) TEST_REQUIRE(refusal(run).reason == Refusal::HardStop);
        else RequireThrows<TextCancelled>(run);
    }
    TEST_REQUIRE(!calls && !package->directories && !package->opens && !Lease::live && !Instance::try_retire());
    // A different monitor or generation cannot take over the admitted work.
    s = Start{};
    RequireThrows<std::invalid_argument>([&] {
        s.open([](std::stop_token) { return std::make_unique<Lease>(Layout::D1io); }, package);
    });
    s.sample.room.identity = ++s.first.application.identity;
    RequireThrows<std::invalid_argument>(open);
    s = Start{};
    s.sample.now_ms = s.sample.room.oldest_ms = 101; // reservation prepared before preflight
    RequireThrows<std::invalid_argument>(open);
    TEST_REQUIRE(calls == 2 && !package->opens && !Lease::live);
    s = Start{};
    // The reservation timestamp alone can conceal a pre-activation reading.
    RequireThrows<std::invalid_argument>([&] {
        s.open([&](std::stop_token stop) {
            auto lease = acquire(stop);
            Budget b(Layout::D1io);
            b.before[1].oldest_ms = 94; // six ms old, but before the first-call check
            lease->binding.reservation = b.reserve();
            return lease;
        }, package);
    });
    TEST_REQUIRE(calls == 3 && !package->opens && !Lease::live);
    s = Start{};
    auto stop_during_acquire = [&](std::stop_token stop) {
        auto lease = acquire(stop);
        s.hard.request_stop();
        TEST_REQUIRE(stop.stop_requested());
        return lease;
    };
    TEST_REQUIRE(refusal([&] { s.open(stop_during_acquire, package); }).reason == Refusal::HardStop);
    TEST_REQUIRE(calls == 4 && !package->opens && !Lease::live);
    for (bool halt : {false, true}) {
        s = Start{};
        std::stop_source request;
        auto interrupted = [&](std::stop_token stop) -> std::unique_ptr<Lease> {
            request.request_stop();
            if (halt) s.hard.request_stop();
            TEST_REQUIRE(stop.stop_requested());
            throw TextCancelled(); // the combined token cannot say which one fired
        };
        auto run = [&] { s.open(interrupted, package, request.get_token()); };
        if (halt) TEST_REQUIRE(refusal(run).reason == Refusal::HardStop);
        else RequireThrows<TextCancelled>(run);
    }
}

void occupied(const std::shared_ptr<Package>& package) {
    int calls = 0;
    Start s;
    RequireThrows<std::logic_error>([&] {
        s.open([&](std::stop_token) { ++calls; return std::unique_ptr<Lease>(); }, package);
    });
    TEST_REQUIRE(!calls && !s.observations);
}

void retirement() {
    auto package = std::make_shared<Package>();
    // Even an early rejection cannot credit a release that has not succeeded.
    Start s;
    auto acquire = [&](std::stop_token) {
        auto lease = std::make_unique<Lease>(Layout::D1io, s.hard);
        lease->available.reset();
        lease->released = false;
        return lease;
    };
    RequireThrows<TextRefused>([&] { s.open(acquire, package); });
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
    auto denied = [&](std::stop_token) -> std::unique_ptr<Lease> {
        ++attempts;
        throw std::runtime_error("no allocation");
    };
    for (int i = 0; i < 2; ++i)
        RequireThrows<std::runtime_error>([&] { s.open(denied, std::make_shared<Package>()); });
    TEST_REQUIRE(attempts == 2);
}

auto open_fixture(std::unique_ptr<Lease> lease, const std::shared_ptr<Package>& package, std::stop_token stop) {
    Start s(lease ? lease->hard : std::stop_source{});
    if (lease) s.first.layout = lease->binding.layout;
    return s.open([&](std::stop_token) { return std::move(lease); }, package, stop);
}

void denied() {
    auto package = std::make_shared<Package>();
    std::unique_ptr<Lease> lease;
    auto open = [&](std::stop_token stop = {}) {
        return open_fixture(std::move(lease), package, stop);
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
    TEST_REQUIRE(!lease->binding.reservation.matches(lease->binding, 95));
    Budget cold(Layout::D1io);
    cold.profile.max_compile_calls = 1;
    TEST_REQUIRE(cold.reserve().matches(lease->binding, 95));
    TEST_REQUIRE(!cold.reserve().matches(lease->binding, 99));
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

void router_stop(const GgufDirectory& directory) {
    enum class Stop { Hard, Request, Uncertain };
    for (auto mode : {Stop::Hard, Stop::Request, Stop::Uncertain}) {
        auto package = std::make_shared<Package>();
        package->dir = &directory;
        std::stop_source request;
        auto lease = std::make_unique<Lease>(Layout::D1io);
        auto& calls = lease->calls;
        calls.stop_on_ids = mode == Stop::Request ? &request : &lease->hard;
        calls.fail_ids = mode == Stop::Uncertain;
        {
            TextBackend<Instance> backend(open_fixture(std::move(lease), package, {}));
            std::vector<int> ids{42};
            backend.begin({ids, 1}, request.get_token());
            auto prefill = [&] { backend.engine().prefill(ids); };
            if (mode == Stop::Request) RequireThrows<TextCancelled>(prefill);
            else if (mode == Stop::Hard) TEST_REQUIRE(refusal(prefill).reason == Refusal::HardStop);
            else RequireThrows<std::runtime_error>(prefill);
            TEST_REQUIRE(backend.poisoned() == calls.fail_ids);
            TEST_REQUIRE(calls.routes == 1 && calls.downloads == 1 && !calls.routed && !calls.heads);
        }
        if (mode == Stop::Uncertain) {
            TEST_REQUIRE(Instance::quarantined() && Lease::live && !Lease::live->releases);
            Lease::live->drained = true;
            TEST_REQUIRE(Instance::try_retire());
        }
        TEST_REQUIRE(!Lease::live && !Source::readers);
    }
}

void integration() {
    auto directory = header_input::read();
    router_stop(directory);
    auto package = std::make_shared<Package>();
    package->dir = &directory;
    {
        Start s;
        s.first.layout = static_cast<Layout>(99);
        int calls = 0;
        RequireThrows<std::invalid_argument>([&] {
            s.open([&](std::stop_token) { ++calls; return std::unique_ptr<Lease>(); }, package);
        });
        TEST_REQUIRE(package->directories == 1 && !calls && !package->opens);
    }
    auto lease = std::make_unique<Lease>(Layout::D1io);
    auto open = [&] { return open_fixture(std::move(lease), package, {}); };
    auto& device = *lease;
    {
        TextBackend<Instance> backend(open());
        occupied(package);
        TEST_REQUIRE(!Instance::try_retire());
        causal_lm& engine = backend.engine();
        TEST_REQUIRE(package->directories == 2 && package->opens == 1 && device.calls.projections == 41);
        sampler_config config;
        config.top_k = 1;
        config.repeat_last_n = 0;
        config.has_rng_seed = true;
        Sampler sampler(kTextRows, config);
        TEST_REQUIRE(device.binding.layout == Layout::D1io && device.binding.retained.empty() &&
                     device.binding.reservation.retained_bytes() == 0);
        const auto& witness = device.calls.d1io.emplace(directory);
        std::vector<int> ids(d1io_reference::kPrompt.begin(), d1io_reference::kPrompt.end());
        backend.begin({ids, 2}, {});
        auto first = engine.prefill(ids);
        TEST_REQUIRE(first.size() == kTextRows && engine.checkpoint() == 34 && device.checked_stage == Stage::Prefill);
        const auto first_id = sampler.sample(first);
        TEST_REQUIRE(first_id == witness.expected_sample(1));
        auto second = engine.forward(first_id);
        const auto second_id = sampler.sample(second);
        TEST_REQUIRE(second_id == witness.expected_sample(2) && second_id != first_id);
        TEST_REQUIRE(engine.get_current_context_length() == 35 && device.calls.zeroes == 1 &&
                     device.checked_stage == Stage::Decode);
        witness.finish();
        device.calls.d1io.reset();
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
        RunTest(integration, "D1io zero retention: 33+1 prefill, sampled decode, serial projection addresses, "
                             "replay, stale package, hard stop and three quarantines");
        return 0;
    }
    if (argc != 1) return 2;
    RunTest(d1io_reference::bad_routes, "D1io rejects reordered pairs, swapped scores, gate/up swaps and stale slots");
    RunTest(charges, "D1io/Cio fixed bytes, tightest phase, shared UMA and pending vs observed charges");
    RunTest(boundaries, "full retention bounds, saturation, later permanent deficits before allocation");
    RunTest(before_payload, "initialization and independent authentication allowance before payload reads");
    RunTest([] { invalid_directory(false); }, "bad GGUF directory before device acquisition");
    RunTest([] { invalid_directory(true); }, "bad GGUF directory before isolated device acquisition");
    RunTest(directory_interruption, "recheck headroom and stops after directory validation, before acquisition");
    RunTest(before_acquire, "preflight before acquisition: package, ten independent bounds, stops and monitor handoff");
    RunTest(windows_lease, "Windows lease: two layouts, stale/incomplete room, partial allocation, fence/free/retire");
    RunTest(denied, "reject mismatched compile allowance, bad lease, telemetry or uncovered phases before IO");
    RunTest(retirement, "retain charge and files until release, reject second acquisition, recover after denial");
}
