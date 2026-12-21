/// \file executor_fixture.hpp
/// \brief Host-only integration. No HIP or EP library linked. No tensor payload.
#pragma once

#include "models/qwen4/adaptive/hipep_decoder.hpp"
#include "models/qwen4/adaptive/sequence.hpp"
#include "header_input.hpp"

#include <cstring>
#include <deque>
#include <memory>

namespace executor_fixture {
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
    std::stop_source* stop_on_sync = nullptr;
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
        if (active->stop_on_sync) active->stop_on_sync->request_stop();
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

} // namespace executor_fixture
