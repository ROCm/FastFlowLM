/// \file generation.cpp
/// \brief From a single pinned header fixture through the engine ABI. No real DLLs or I/O.
#include "models/qwen4/adaptive/generation.hpp"
#include "models/qwen4/adaptive/windows_session.hpp"
#include "executor_fixture.hpp"
#include "synthetic_directory.hpp"
#include "modules/sampler.hpp"

#include <thread>

namespace {
using namespace executor_fixture;

struct Package {
    const GgufDirectory* dir = nullptr;
    mutable int opens = 0, directories = 0;
    bool bad_directory = false;
    std::stop_source* stop_on_read = nullptr;
    const GgufDirectory* directory(std::stop_token stop) const {
        ++directories;
        if (bad_directory) throw std::invalid_argument("bad fixture directory");
        if (stop_on_read) stop_on_read->request_stop();
        if (stop.stop_requested()) throw std::runtime_error("fixture directory cancelled");
        return dir;
    }
};

// Tests without a header must stop before constructing a decoder.
struct FixturePlan {
    std::optional<WeightPlan> plan;
    FixturePlan(const GgufDirectory* dir, Layout layout, size_t capacity) {
        TEST_REQUIRE(layout == Layout::D1io && capacity == attention_capacity);
        if (dir) plan.emplace(*dir, layout);
    }
    operator WeightPlan() && { return std::move(plan).value(); }
};

struct Source : Disk {
    static inline bool stuck = false;
    static inline int readers = 0;
    std::array<size_t, kReadSlots> shards{};
    std::array<uint64_t, kReadSlots> offsets{};
    Source(const std::shared_ptr<const Package>& files, uint32_t wait, uint32_t drain) {
        TEST_REQUIRE(wait == 20 && drain == 30 && files->directories);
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

constexpr size_t kArenaBytes = 116698880;

struct Lease {
    struct alignas(256) Arena { std::array<std::byte, kArenaBytes> bytes; };
    std::unique_ptr<Arena> state = std::make_unique_for_overwrite<Arena>();
    std::vector<std::byte> bridge = std::vector<std::byte>(kReadBytes);
    std::vector<float> output = std::vector<float>(kStoredRows);
    Calls calls{bridge};
    std::stop_source* stop_on_bind = nullptr;
    bool fail_bind = false;
    static inline Lease* live = nullptr;
    bool drained = false, released = true;
    int checks = 0, releases = 0;

    Lease() {
        calls.arena = state->bytes;
        TEST_REQUIRE(!live);
        live = this;
    }
    DecoderBinding bind(std::stop_token hard) {
        TEST_REQUIRE(hard.stop_possible() && !hard.stop_requested());
        if (stop_on_bind) stop_on_bind->request_stop();
        if (fail_bind) throw std::runtime_error("no allocation");
        return {kPlans, 3, calls.api(), calls.transfers(),
                DeviceRange(reinterpret_cast<void*>(kBackbone), WeightPlan::bytes(Layout::D1io)),
                {reinterpret_cast<void*>(kBank), 1ULL << 30}, state->bytes, bridge, output, 20, 30};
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

using Instance = HipepGeneration<Lease, Package, Source, FixturePlan>;

auto open_fixture(std::unique_ptr<Lease> lease, const std::shared_ptr<Package>& package, std::stop_token hard) {
    return Instance::open(package, hard, [&] { return std::move(lease); });
}

// The product's own buffers over a synthetic address space. Nothing is
// allocated on a GPU and no address is dereferenced.
struct Payload {
    static inline std::vector<void*> freed;
    static inline bool free_fails = false;
    static hipError_t free(void* p) {
        freed.push_back(p);
        return free_fails ? hipErrorInvalidValue : hipSuccess;
    }
    static inline int host_buffers = 0;
    static inline bool host_fails = false;
    static hipError_t host_allocate(void** p, size_t n, unsigned flags) {
        TEST_REQUIRE(!flags);
        if (host_fails) return hipErrorOutOfMemory;
        ++host_buffers;
        *p = ::operator new(n);
        return hipSuccess;
    }
    static hipError_t host_free(void* p) {
        --host_buffers;
        ::operator delete(p);
        return hipSuccess;
    }
    static void* address(size_t i) { return reinterpret_cast<void*>(kBackbone + i * (1ULL << 32)); }

    Calls calls{Bytes{}};
    WindowsPayload payload;
    std::vector<size_t> sizes;
    std::optional<size_t> out_of_memory, empty, alias;
    GenerationConfig config{kPlans};

    Payload() {
        freed.clear();
        free_fails = false;
    }
    DecoderBinding bind(auto&& check) {
        return payload.bind(config, 3, calls.api(), calls.transfers(), [&](void** p, size_t n) {
            const auto i = sizes.size();
            sizes.push_back(n);
            if (i == out_of_memory) return hipErrorOutOfMemory;
            if (i != empty) *p = address(i == alias ? i - 1 : i);
            return hipSuccess;
        }, {host_allocate, host_free}, 20, 30, check);
    }
    bool release() { return payload.release(calls.transfers(), &Payload::free, 3); }
};

constexpr auto kGo = [] {};

void allocation() {
    {
        Payload p;
        const auto b = p.bind(kGo);
        TEST_REQUIRE(p.sizes == (std::vector<size_t>{WeightPlan::bytes(Layout::D1io), 1ULL << 30, kArenaBytes}));
        TEST_REQUIRE(b.fixed.at(0, 1) == Payload::address(0) && b.bank.at(0, 1) == Payload::address(1));
        TEST_REQUIRE(b.arena.data() == Payload::address(2) && b.arena.size() == kArenaBytes);
        TEST_REQUIRE(b.staging.size() == WindowsPayload::kStagingBytes && b.output.size() == kStoredRows);
        // A device that does not confirm its work is done keeps every buffer.
        p.calls.fail_sync = true;
        TEST_REQUIRE(!p.release() && Payload::freed.empty() && Payload::host_buffers == 1);
        p.calls.fail_sync = false;
        TEST_REQUIRE(p.release() && p.release() && !Payload::host_buffers);
        TEST_REQUIRE(Payload::freed == (std::vector{Payload::address(2), Payload::address(1), Payload::address(0)}));
    }
    // Each allocation fails in turn: exactly the earlier ones are freed.
    for (size_t failed = 0; failed < 3; ++failed) {
        for (const bool reported : {true, false}) {
            Payload p;
            (reported ? p.out_of_memory : p.empty) = failed;
            const auto text = RequireThrows<std::runtime_error>([&] { p.bind(kGo); });
            TEST_REQUIRE(text.find("GPU memory failed") != std::string::npos && p.sizes.size() == failed + 1);
            TEST_REQUIRE(p.release() && Payload::freed.size() == failed);
            for (size_t i = 0; i < failed; ++i) TEST_REQUIRE(Payload::freed[i] == Payload::address(failed - 1 - i));
        }
        Payload p; // a stop between two allocations
        size_t left = failed;
        RequireThrows<TextStopped>([&] { p.bind([&] { if (!left--) throw TextStopped(); }); });
        TEST_REQUIRE(p.sizes.size() == failed && p.release() && Payload::freed.size() == failed);
    }
    {
        Payload p;
        Payload::host_fails = true;
        RequireContains(RequireThrows<std::runtime_error>([&] { p.bind(kGo); }), "transfer buffer");
        Payload::host_fails = false;
        TEST_REQUIRE(p.release() && Payload::freed.size() == 3 && !Payload::host_buffers);
    }
    // Overlapping buffers or an unclear free: never free again.
    for (size_t twin : {1, 2}) {
        Payload p;
        p.alias = twin;
        RequireThrows<std::runtime_error>([&] { p.bind(kGo); });
        TEST_REQUIRE(!p.release() && Payload::freed.empty());
    }
    Payload p;
    p.bind(kGo);
    Payload::free_fails = true;
    TEST_REQUIRE(!p.release());
    Payload::free_fails = false;
    TEST_REQUIRE(!p.release() && Payload::freed.size() == 1);
}

void before_acquire() {
    auto package = std::make_shared<Package>();
    int calls = 0;
    std::stop_source hard;
    const auto open = [&](std::stop_token stop) {
        return Instance::open(package, stop, [&] { ++calls; return std::make_unique<Lease>(); });
    };
    // Work that nobody could stop is not started.
    RequireThrows<TextStopped>([&] { open({}); });
    RequireThrows<std::invalid_argument>([&] {
        Instance::open(nullptr, hard.get_token(), [&] { ++calls; return std::make_unique<Lease>(); });
    });
    TEST_REQUIRE(!package->directories);
    package->bad_directory = true;
    RequireThrows<std::invalid_argument>([&] { open(hard.get_token()); });
    TEST_REQUIRE(package->directories == 1);
    package->bad_directory = false;
    package->stop_on_read = &hard;
    RequireThrows<TextStopped>([&] { open(hard.get_token()); });
    RequireThrows<TextStopped>([&] { open(hard.get_token()); });
    TEST_REQUIRE(package->directories == 2 && !calls && !package->opens && !Lease::live);
    TEST_REQUIRE(!Instance::quarantined() && !Instance::try_retire());
}

// Every failure after acquisition goes through release, and frees the slot.
void failed_load() {
    auto package = std::make_shared<Package>();
    std::stop_source hard;
    int attempts = 0;
    for (int i = 0; i < 2; ++i) {
        RequireThrows<std::runtime_error>([&] {
            Instance::open(package, hard.get_token(), [&]() -> std::unique_ptr<Lease> {
                ++attempts;
                throw std::runtime_error("no runtime");
            });
        });
    }
    TEST_REQUIRE(attempts == 2);
    RequireThrows<std::invalid_argument>([&] { open_fixture(nullptr, package, hard.get_token()); });
    auto lease = std::make_unique<Lease>();
    lease->fail_bind = true;
    RequireThrows<std::runtime_error>([&] { open_fixture(std::move(lease), package, hard.get_token()); });
    TEST_REQUIRE(!Lease::live);
    lease = std::make_unique<Lease>();
    lease->stop_on_bind = &hard;
    RequireThrows<TextStopped>([&] { open_fixture(std::move(lease), package, hard.get_token()); });
    TEST_REQUIRE(!Lease::live && !package->opens && !Instance::quarantined());
}

void occupied(const std::shared_ptr<Package>& package) {
    int calls = 0;
    std::stop_source hard;
    RequireThrows<std::logic_error>([&] {
        Instance::open(package, hard.get_token(), [&] { ++calls; return std::unique_ptr<Lease>(); });
    });
    TEST_REQUIRE(!calls);
}

void retirement() {
    auto package = std::make_shared<Package>();
    std::stop_source hard;
    auto lease = std::make_unique<Lease>();
    lease->fail_bind = true;
    lease->released = false;
    RequireThrows<std::runtime_error>([&] { open_fixture(std::move(lease), package, hard.get_token()); });
    std::weak_ptr<Package> files = package;
    package.reset();
    TEST_REQUIRE(Instance::quarantined() && !files.expired() && Lease::live && Lease::live->releases == 1);
    occupied(files.lock()); // the process cannot load again
    TEST_REQUIRE(!Instance::try_retire() && Lease::live->releases == 2 && !Lease::live->checks);
    Lease::live->released = true;
    bool first = false, second = false;
    {
        std::jthread a([&] { first = Instance::try_retire(); });
        std::jthread b([&] { second = Instance::try_retire(); });
    }
    TEST_REQUIRE(first != second && !Lease::live && files.expired());
    TEST_REQUIRE(!Instance::quarantined() && !Instance::try_retire());
}

void router_stop(const GgufDirectory& directory) {
    enum class Stop { Hard, Request, Uncertain };
    for (auto mode : {Stop::Hard, Stop::Request, Stop::Uncertain}) {
        auto package = std::make_shared<Package>();
        package->dir = &directory;
        std::stop_source request, hard;
        auto lease = std::make_unique<Lease>();
        auto& calls = lease->calls;
        calls.stop_on_ids = mode == Stop::Request ? &request : &hard;
        calls.fail_ids = mode == Stop::Uncertain;
        {
            TextBackend<Instance> backend(open_fixture(std::move(lease), package, hard.get_token()));
            std::vector<int> ids{42};
            backend.begin({ids, 1}, request.get_token());
            auto prefill = [&] { backend.engine().prefill(ids); };
            if (mode == Stop::Request) RequireThrows<TextCancelled>(prefill);
            else if (mode == Stop::Hard) RequireThrows<TextStopped>(prefill);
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

void integration(const GgufDirectory& directory) {
    router_stop(directory);
    auto package = std::make_shared<Package>();
    package->dir = &directory;
    std::stop_source hard;
    auto lease = std::make_unique<Lease>();
    auto open = [&] { return open_fixture(std::move(lease), package, hard.get_token()); };
    auto& device = *lease;
    {
        TextBackend<Instance> backend(open());
        occupied(package);
        TEST_REQUIRE(!Instance::try_retire());
        causal_lm& engine = backend.engine();
        TEST_REQUIRE(package->directories == 1 && package->opens == 1 && device.calls.projections == 41);
        sampler_config config;
        config.top_k = 1;
        config.repeat_last_n = 0;
        config.has_rng_seed = true;
        Sampler sampler(kTextRows, config);
        const auto& witness = device.calls.d1io.emplace(directory);
        std::vector<int> ids(d1io_reference::kPrompt.begin(), d1io_reference::kPrompt.end());
        backend.begin({ids, 2}, {});
        auto first = engine.prefill(ids);
        TEST_REQUIRE(first.size() == kTextRows && engine.checkpoint() == 34);
        const auto first_id = sampler.sample(first);
        TEST_REQUIRE(first_id == witness.expected_sample(1));
        auto second = engine.forward(first_id);
        const auto second_id = sampler.sample(second);
        TEST_REQUIRE(second_id == witness.expected_sample(2) && second_id != first_id);
        TEST_REQUIRE(engine.get_current_context_length() == 35 && device.calls.zeroes == 1);
        witness.finish();
        device.calls.d1io.reset();
        backend.finish();
        TEST_REQUIRE(engine.get_current_context_length() == 35 && device.calls.routes == 120);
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
        device.calls.stop_on_sync = &hard;
        const auto before = device.calls.fences;
        RequireThrows<TextStopped>([&] { engine.prefill(ids); });
        TEST_REQUIRE(!backend.poisoned() && !engine.get_current_context_length());
        TEST_REQUIRE(device.calls.fences == before + 1 && device.calls.heads == 3);
        RequireThrows<TextStopped>([&] { backend.begin({ids, 1}, {}); });
    }
    TEST_REQUIRE(!Lease::live && !Source::readers);
    hard = {};
    lease = std::make_unique<Lease>();
    Source::stuck = true;
    RequireThrows<std::runtime_error>(open);
    TEST_REQUIRE(Lease::live && Source::readers == 1 && !Lease::live->releases);
    Lease::live->drained = true;
    TEST_REQUIRE(!Instance::try_retire() && !Lease::live->releases && Source::readers == 1);
    occupied(package);
    Source::stuck = false;
    TEST_REQUIRE(Instance::try_retire() && !Lease::live && !Source::readers);
    lease = std::make_unique<Lease>();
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
    // A stop during the load drains, releases and leaves nothing behind.
    lease = std::make_unique<Lease>();
    lease->calls.stop_on_sync = &hard;
    RequireThrows<TextStopped>(open);
    TEST_REQUIRE(!Lease::live && !Source::readers && !Instance::quarantined());
    hard = {};
    lease = std::make_unique<Lease>();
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

// Instantiate the real Windows session, file and transport pairing too,
// without opening a package or loading a DLL.
template class flm::qwen4::adaptive::HipepGeneration<WindowsSession>;

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--headers") {
        RunTest([] { integration(header_input::read()); },
                "33+1 prefill, sampled decode, serial projection addresses, replay, hard stop and three quarantines");
        return 0;
    }
    if (argc != 1) return 2;
    RunTest(d1io_reference::bad_routes, "D1io rejects reordered pairs, swapped scores, gate/up swaps and stale slots");
    RunTest(allocation, "device buffers: each allocation failure, a stop, a failed fence, aliases and an unclear free");
    RunTest(before_acquire, "a refused package or an early stop acquires nothing");
    RunTest(failed_load, "a failed or stopped load releases what it acquired and frees the slot");
    RunTest(retirement, "keep the slot and files until release; refuse a second load");
    RunTest([] { integration(synthetic_directory::make()); },
            "synthetic inventory: weight bindings, D1io projections, uncertain drain and pending reads");
}
