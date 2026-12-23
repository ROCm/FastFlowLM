/// \file executor_fixture.hpp
/// \brief Host-only integration. No HIP or EP library linked. No tensor payload.
#pragma once

#include "models/qwen4/adaptive/hipep_decoder.hpp"
#include "models/qwen4/adaptive/sequence.hpp"
#include "d1io_reference.hpp"

#include <cstring>
#include <deque>
#include <memory>
#include <optional>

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

// The optional D1io witness carries address tags and a scalar through the
// substituted ABI. Without it this fixture still uses the original sentinels.
struct Calls {
    struct Handle {
        size_t count;
        int64_t rows;
        uint64_t weight_mask;
        std::array<uint64_t, 3> stride{};
        int64_t slots = 0;
        bool token = false, combine = false;
    };
    std::deque<Handle> codes;
    std::optional<d1io_reference::Witness> d1io;
    int selected = 0, copies = 0, downloads = 0, fences = 0, zeroes = 0, fails = 0;
    int steps = 0, projections = 0, routes = 0, routed = 0, heads = 0;
    uint64_t expert_bytes = 0;
    const void* bridge = nullptr;
    Bytes arena{};
    bool fail_sync = false;
    std::stop_source* stop_on_sync = nullptr;
    const void* router_ids = nullptr;
    std::stop_source* stop_on_ids = nullptr;
    bool fail_ids = false;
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
                if (c.d1io) c.d1io->upload(p, View(static_cast<const std::byte*>(src), n));
            } else TEST_REQUIRE(p >= kBackbone && p <= kBank - n);
        } else if (kind == hipMemcpyDeviceToHost) {
            TEST_REQUIRE(dst == c.bridge && n <= kReadBytes && c.in_arena(src, n));
            ++c.downloads;
            if (src == c.router_ids && c.stop_on_ids) {
                c.stop_on_sync = c.stop_on_ids;
                c.fail_sync = c.fail_ids;
            }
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
        const bool combine = n == 4 && std::string_view(t[3].op) == "DSV4_HC_POST";
        const auto rows = n == 26 || combine ? t[1].ne[2] : (n == 10 || n == 16 || n == 39) ? t[1].ne[1] : 1;
        Handle handle{n, rows, weights};
        if (n == 26) {
            handle.stride = {t[0].nb[2], t[4].nb[2], t[7].nb[2]};
            handle.slots = t[0].ne[2];
        }
        handle.token = n == 3 && t[2].ne[0] == 2048;
        handle.combine = combine;
        active->codes.push_back(handle);
        *status = HIPEP_BACKEND_STATUS_READY;
        return reinterpret_cast<hipep_backend_code*>(&active->codes.back());
    }
    static int run(hipep_backend_code* code, void* const* args, void* stream) {
        TEST_REQUIRE(!stream);
        auto& c = *active;
        const auto& [count, rows, mask, stride, slots, token, combine] = *reinterpret_cast<Handle*>(code);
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
            c.router_ids = args[4];
            ++c.routes;
            if (c.d1io) {
                c.d1io->router(rows, args[4], args[9]);
                return 0;
            }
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
            if (c.d1io) {
                TEST_REQUIRE(rows >= 1 && rows <= 33 && c.in_arena(args[2], 32 * rows) &&
                             c.in_arena(args[9], 32 * rows) && c.in_arena(args[25], 8192 * rows));
                const d1io_reference::Planes planes{{reinterpret_cast<uintptr_t>(args[0]),
                                                      reinterpret_cast<uintptr_t>(args[4]),
                                                      reinterpret_cast<uintptr_t>(args[7])}, stride, slots};
                c.d1io->routed(rows, planes, args[2], args[9], args[25]);
            }
        }
        if (c.d1io) {
            if (token) {
                TEST_REQUIRE(c.in_arena(args[0], 1152));
                c.d1io->token(args[0]);
            } else if (count == 39) {
                TEST_REQUIRE(rows >= 1 && rows <= 33 && c.in_arena(args[8], 4 * rows) &&
                             c.in_arena(args[18], 8 * rows));
                c.d1io->positions(rows, args[8], args[18]);
            } else if (count == 16) {
                TEST_REQUIRE(rows >= 1 && rows <= 33 && c.in_arena(args[15], 8192 * rows));
                c.d1io->shared(args);
            } else if (combine) {
                TEST_REQUIRE(rows >= 1 && rows <= 33 && c.in_arena(args[3], 32768 * rows));
                c.d1io->combine(args);
            }
        }
        if (count == 17) {
            TEST_REQUIRE(c.in_arena(args[16], kStoredRows * sizeof(float)));
            ++c.heads;
            std::memset(args[16], 0, kStoredRows * sizeof(float));
            const auto id = c.d1io ? c.d1io->head(args[0]) : 0;
            const float marker = c.d1io ? 1.0f : static_cast<float>(c.heads);
            TEST_REQUIRE(id >= 0 && id < kTextRows);
            std::memcpy(static_cast<std::byte*>(args[16]) + id * sizeof(float), &marker, sizeof(marker));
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
