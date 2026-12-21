/// \file executor.cpp
/// \brief Host-only integration. No HIP or EP library linked. No tensor payload.
#include "models/qwen4/adaptive/hipep_decoder.hpp"
#include "models/qwen4/adaptive/sequence.hpp"
#include "header_input.hpp"

#include <cstring>
#include <deque>
#include <memory>

namespace {
using namespace flm::qwen4::adaptive;
using View = std::span<const std::byte>;
using Bytes = std::span<std::byte>;
constexpr TextPlans kPlans{9, 10, 11, 12, 33};
constexpr uintptr_t kBackbone = 1ULL << 44, kBank = kBackbone + (1ULL << 32);

struct Disk {
    std::vector<std::byte> page = std::vector<std::byte>(kReadBytes);
    size_t lengths[2]{};
    uint64_t size(size_t i) const { return header_input::lengths.at(i); }
    void submit(size_t i, size_t, uint64_t, size_t n) { lengths[i] = n; }
    View take(size_t i, std::stop_token) const { return {page.data(), lengths[i]}; }
    bool cancel_and_drain() noexcept { return true; }
};

// Only read back initialized router and head sentinels, not arithmetic results.
struct Calls {
    struct Handle { size_t count; int64_t rows; uint64_t weight_mask; };
    std::deque<Handle> codes;
    int selected = 0, copies = 0, fences = 0, zeroes = 0, fails = 0;
    int steps = 0, projections = 0, routes = 0, routed = 0, heads = 0;
    uint64_t expert_bytes = 0;
    const void* bridge = nullptr;
    Bytes arena{};
    bool fail_sync = false;
    static inline Calls* active = nullptr;

    bool in_arena(const void* ptr, size_t n) const {
        const auto p = reinterpret_cast<uintptr_t>(ptr), base = reinterpret_cast<uintptr_t>(arena.data());
        return p >= base && n <= arena.size() && p - base <= arena.size() - n;
    }
    static hipError_t select(int device) {
        TEST_REQUIRE(device == 3);
        ++active->selected;
        return hipSuccess;
    }
    static hipError_t reset(void*, int value, size_t n) {
        TEST_REQUIRE(!value && n == 108101632);
        ++active->zeroes;
        return hipSuccess;
    }
    static hipError_t sync() {
        ++active->fences;
        return active->fail_sync ? hipErrorUnknown : hipSuccess;
    }
    static hipError_t copy(void* dst, const void* src, size_t n, hipMemcpyKind kind) {
        auto& c = *active;
        ++c.copies;
        if (kind == hipMemcpyHostToDevice) {
            TEST_REQUIRE(src == c.bridge && n <= kReadBytes);
            const auto p = reinterpret_cast<uintptr_t>(dst);
            if (c.in_arena(dst, n)) {
                std::memcpy(dst, src, n);
            } else if (p >= kBank && p <= kBank + (1ULL << 30) - n) {
                if (c.steps) c.expert_bytes += n;
            } else TEST_REQUIRE(p >= kBackbone && p <= kBank - n);
        } else if (kind == hipMemcpyDeviceToHost) {
            TEST_REQUIRE(dst == c.bridge && n <= kReadBytes && c.in_arena(src, n));
            std::memcpy(dst, src, n);
        } else {
            TEST_REQUIRE(kind == hipMemcpyDeviceToDevice && src != dst);
        }
        return hipSuccess;
    }
    static hipep_backend_code* find(hipep_backend_ctx*, const hipep_backend_split_desc* d, int* status) {
        const auto n = d->n_tensors;
        const auto* t = d->tensors;
        uint64_t weights = 0;
        for (size_t i = 0; i < n; ++i)
            if (t[i].role == HIPEP_BACKEND_ROLE_WEIGHT) weights |= uint64_t{1} << i;
        active->codes.push_back({n, n == 10 ? t[1].ne[1] : n == 26 ? t[1].ne[2] : 1, weights});
        *status = HIPEP_BACKEND_STATUS_READY;
        return reinterpret_cast<hipep_backend_code*>(&active->codes.back());
    }
    static int run(hipep_backend_code* code, void* const* args, void* stream) {
        TEST_REQUIRE(!stream);
        auto& c = *active;
        const auto [count, rows, mask] = *reinterpret_cast<Handle*>(code);
        if (count == 2) {
            TEST_REQUIRE(reinterpret_cast<uintptr_t>(args[0]) == kBank);
            ++c.projections;
            return 0;
        }
        ++c.steps;
        for (size_t i = 0; i < count && count != 3; ++i) {
            if (!(mask & (uint64_t{1} << i))) continue;
            const auto ptr = reinterpret_cast<uintptr_t>(args[i]);
            TEST_REQUIRE(ptr >= kBackbone && ptr < kBank + (1ULL << 30) && !(ptr % 256));
        }
        if (count == 10) {
            TEST_REQUIRE(rows >= 1 && rows <= 33);
            TEST_REQUIRE(c.in_arena(args[4], 32 * rows) && c.in_arena(args[9], 32 * rows));
            ++c.routes;
            for (int i = 0; i < rows * 8; ++i) {
                const int32_t id = 255 - i % 8;
                constexpr float weight = 0.125f;
                std::memcpy(static_cast<std::byte*>(args[4]) + 4 * i, &id, 4);
                std::memcpy(static_cast<std::byte*>(args[9]) + 4 * i, &weight, 4);
            }
        }
        if (count == 26) {
            ++c.routed;
            if (c.fails == c.routed) return 1;
        }
        if (count == 17) {
            TEST_REQUIRE(c.in_arena(args[16], kStoredRows * sizeof(float)));
            ++c.heads;
            std::memset(args[16], 0, kStoredRows * sizeof(float));
            const float marker = static_cast<float>(c.heads);
            std::memcpy(args[16], &marker, sizeof(marker));
        }
        return 0;
    }
    HipepApi api() {
        return {reinterpret_cast<hipep_backend_ctx*>(this), [] { return 6; },
                [](hipep_backend_ctx*, const hipep_backend_split_desc*) { return 1; }, find,
                [](hipep_backend_ctx*, const hipep_backend_split_desc*, int, int*) -> hipep_backend_code* {
                    throw std::runtime_error("unexpected compile on warm hit");
                }, run};
    }
    HipCopyApi transfers() { return {select, reset, copy, sync}; }
    explicit Calls(Bytes staging) : bridge(staging.data()) { active = this; }
};

void fault() {
    std::vector<std::byte> staging(kReadBytes);
    Calls calls(staging);
    HipTransfers io(calls.transfers(), 3, staging);
    std::array<std::byte, 16> host{}, device{};
    calls.arena = device;
    device.fill(std::byte{33});
    calls.fail_sync = true;
    TEST_REQUIRE(io.download(host, device.data()) == Drain::Uncertain);
    TEST_REQUIRE(host[0] == std::byte{} && staging[0] == std::byte{33});
    RequireThrows<std::logic_error>([&] { io.upload(device.data(), host); });
    TEST_REQUIRE(calls.selected == 1 && calls.fences == 1 && calls.copies == 1);
    std::vector<std::byte> separate(kReadBytes);
    calls.bridge = separate.data();
    HipTransfers other(calls.transfers(), 3, separate);
    host.fill(std::byte{77});
    TEST_REQUIRE(other.upload(device.data(), host) == Drain::Uncertain);
    host.fill(std::byte{});
    TEST_REQUIRE(separate[0] == std::byte{77}); // no borrowed pointer can still be in use
}

void alias() {
    std::vector<std::byte> host(kReadBytes + 16);
    Calls calls(host);
    HipTransfers io(calls.transfers(), 3, Bytes(host).first(kReadBytes));
    std::array<std::byte, 32> device{};
    calls.arena = device;
    RequireThrows<std::invalid_argument>([&] { io.download(Bytes(host).last(32), device.data()); });
    RequireThrows<std::invalid_argument>([&] { io.upload(device.data(), View(host).subspan(64, 32)); });
    TEST_REQUIRE(!calls.selected && !calls.copies);
    TEST_REQUIRE(io.download(Bytes(host).last(16), device.data()) == Drain::Complete);
    TEST_REQUIRE(calls.copies == 1 && calls.fences == 1);
}

void spans() {
    const DeviceRange a{reinterpret_cast<void*>(kBackbone), 1024};
    const DeviceRange b{reinterpret_cast<void*>(kBackbone + 512), 1024};
    TEST_REQUIRE(a.overlaps(b) && b.overlaps(a));
    TEST_REQUIRE(a.at(1023, 1) == reinterpret_cast<void*>(kBackbone + 1023));
    RequireThrows<std::invalid_argument>([&] { a.at(1023, 2); });
    RequireThrows<std::invalid_argument>([&] { a.at(UINT64_MAX, 1); });
    RequireThrows<std::invalid_argument>([] { DeviceRange bad{reinterpret_cast<void*>(UINTPTR_MAX - 255), 512}; });
    RequireThrows<std::invalid_argument>([] { DeviceRange bad{nullptr, 512}; });
    RequireThrows<std::invalid_argument>([] { DeviceRange bad{reinterpret_cast<void*>(kBackbone + 1), 256}; });
}

void integration() {
    const auto directory = header_input::read();
    struct alignas(256) Arena { std::array<std::byte, 116659968> data; };
    auto arena = std::make_unique_for_overwrite<Arena>();
    std::vector<std::byte> bridge(kReadBytes);
    std::vector<float> logits(kStoredRows);
    for (auto layout : {Layout::D1io, Layout::Cio}) {
        Calls calls(bridge);
        calls.arena = arena->data;
        ReadQueue<Disk> queue;
        const DeviceRange fixed{reinterpret_cast<void*>(kBackbone), WeightPlan::bytes(layout)};
        const DeviceRange bank{reinterpret_cast<void*>(kBank), 1ULL << 30};
        HipTransfers io(calls.transfers(), 3, bridge);
        std::vector<float> shared(kHostSlotBytes / sizeof(float) + kStoredRows - 1);
        const auto retained = std::as_writable_bytes(std::span(shared)).first(kHostSlotBytes);
        RequireThrows<std::invalid_argument>([&] {
            HipepDecoder bad(kPlans, layout, directory, queue, io, fixed, bank, arena->data,
                             retained, std::span(shared).last(kStoredRows));
        });
        RequireThrows<std::invalid_argument>([&] {
            HipepDecoder bad(kPlans, layout, directory, queue, io, fixed, bank, arena->data,
                             Bytes(arena->data).last(kHostSlotBytes), logits);
        });
        HipepDecoder decoder(kPlans, layout, directory, queue, io, fixed, bank, arena->data, Bytes{}, logits);
        TextSequence journal(kPlans);
        const auto run = [&](const TextStep& s) { return decoder.run(s, Condition::Normal, {}); };
        const std::array<int32_t, 34> prompt{};
        const TextStep one{Phase::Prefill, 11, std::span(prompt).first(1), 0, false, true};
        RequireThrows<std::logic_error>([&] { run(one); });
        RequireThrows<std::logic_error>([&] { decoder.logits(); });
        std::stop_source stop;
        stop.request_stop();
        TEST_REQUIRE(decoder.prepare(calls.api(), Condition::Normal, stop.get_token()) == Drain::Cancelled);
        RequireThrows<std::invalid_argument>([&] { decoder.prepare(calls.api(), Condition::Critical, {}); });
        TEST_REQUIRE(!calls.copies && calls.codes.empty());
        TEST_REQUIRE(decoder.prepare(calls.api(), Condition::Normal, {}) == Drain::Complete);
        TEST_REQUIRE(calls.projections == 41 && !calls.steps);
        RequireThrows<std::logic_error>([&] { decoder.prepare(calls.api(), Condition::Normal, {}); });
        TEST_REQUIRE(journal.consume(kPlans, Phase::Prefill, prompt, true, run) == Drain::Complete);
        TEST_REQUIRE(decoder.logits()[0] == 1.0f);
        TEST_REQUIRE(journal.consume(kPlans, Phase::Decode, std::array{17}, true, run) == Drain::Complete);
        TEST_REQUIRE(decoder.logits()[0] == 2.0f);
        TEST_REQUIRE(calls.steps == 1221 && calls.routes == 120 && calls.routed == 120 && calls.heads == 2);
        TEST_REQUIRE(calls.expert_bytes == (layout == Layout::Cio ? 349437952 : 389545984));
        TEST_REQUIRE(calls.zeroes == 1 && calls.fences == calls.copies + calls.zeroes);
        std::cout << (layout == Layout::Cio ? 'C' : 'D') << " shapes=" << calls.codes.size()
                  << " tiles=" << calls.projections << " calls=" << calls.steps << " routes=" << calls.routes
                  << " cold=" << calls.expert_bytes << " fences=" << calls.fences << '\n';
        calls.fails = 121;
        TEST_REQUIRE(journal.consume(kPlans, Phase::Decode, std::array{18}, true, run) == Drain::Uncertain);
        TEST_REQUIRE(journal.poisoned() && calls.heads == 2);
        RequireThrows<std::logic_error>([&] { decoder.logits(); });
        RequireThrows<std::logic_error>([&] { run(one); });
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--headers") {
        RunTest(integration, "two layouts through substituted HIP and EP, prefill, tail, decode and failed route");
        return 0;
    }
    if (argc != 1) return 2;
    RunTest(fault, "uncertain HIP transfer keeps independent staging and never publishes readback");
    RunTest(alias, "reject partial or complete borrow of transfer staging before submission");
    RunTest(spans, "opaque aligned device ranges, bounds, aliases and overflow");
}
