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
#include <set>
#include <tuple>

namespace executor_fixture {
using namespace flm::qwen4::adaptive;
using View = std::span<const std::byte>;
using Bytes = std::span<std::byte>;
constexpr TextPlans kPlans{9, 10, 11, 12, 33};
constexpr uintptr_t kBackbone = 1ULL << 44, kBank = kBackbone + (1ULL << 32), kScratch = kBank + (1ULL << 32);

struct Disk {
    std::vector<std::byte> page = std::vector<std::byte>(kReadBytes);
    size_t lengths[kReadSlots]{};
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
        int indexer = 0;   // 1 keys, 2 pools, 3 selection
        int64_t cache = 0; // key rows of an attention or selection graph
    };
    std::deque<Handle> codes;
    std::optional<d1io_reference::Witness> d1io;
    int selected = 0, copies = 0, downloads = 0, fences = 0, zeroes = 0, fails = 0;
    int steps = 0, projections = 0, routes = 0, routed = 0, heads = 0;
    uint64_t expert_bytes = 0;
    View bridge{};
    Bytes arena{};
    bool fail_sync = false;
    std::stop_source* stop_on_sync = nullptr;
    const void* router_ids = nullptr;
    std::stop_source* stop_on_ids = nullptr;
    bool fail_ids = false;
    size_t reset_size = 108101632, extra_zero = 0; // the second: an indexed plan's blank mask
    int long_attention = 0, selections = 0;
    std::set<std::tuple<bool, int64_t, int64_t>> long_shapes{}; // selection?, rows, key rows
    std::array<std::set<uintptr_t>, 4> indexer{}; // bound K, K norm, Q and Q norm weights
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
        TEST_REQUIRE(!value && (n == active->reset_size || (active->extra_zero && n == active->extra_zero)));
        ++active->zeroes;
        active->pending = true;
        return hipSuccess;
    }
    static hipError_t sync() {
        ++active->fences;
        active->finish();
        if (active->stop_on_sync) active->stop_on_sync->request_stop();
        return active->fail_sync ? hipErrorUnknown : hipSuccess;
    }
    // The latest moment HIP may read its source, so staging reused too early shows.
    struct Copy {
        void* dst;
        const void* src;
        size_t n;
        hipMemcpyKind kind;
    };
    std::vector<Copy> copying, beside; // on the default and on the second stream
    bool pending = false;
    int copies_beside = 0;
    bool fail_side_sync = false;
    std::stop_source* stop_on_beside = nullptr;

    static hipError_t copy(void* dst, const void* src, size_t n, hipMemcpyKind kind, hipStream_t stream) {
        TEST_REQUIRE(!stream || stream == side());
        ++active->copies;
        active->pending = true;
        if (stream) {
            TEST_REQUIRE(kind == hipMemcpyHostToDevice && active->bridged(src, n));
            active->unread(dst, n);
            ++active->copies_beside;
        }
        (stream ? active->beside : active->copying).push_back({dst, src, n, kind});
        if (stream && active->stop_on_beside) active->stop_on_beside->request_stop();
        return hipSuccess;
    }
    static hipStream_t side() { return reinterpret_cast<hipStream_t>(uintptr_t{0x51de}); }
    static hipError_t side_sync(hipStream_t stream) {
        TEST_REQUIRE(stream == side());
        if (active->fail_side_sync) return hipErrorUnknown;
        active->finish_side();
        return hipSuccess;
    }

    // FLM's kernels run at the next fence at the latest. Until then no copy
    // beside them may touch an expert they read.
    struct Expert { uintptr_t at; size_t bytes; };
    std::vector<Expert> reading;
    std::array<int, kKernelNames.size()> launches{};
    int fail_launch = 0, launched = 0;
    std::vector<RouteTable::Entry> entries; // of the last expert launch
    void unread(const void* dst, size_t n) const {
        for (const auto& e : reading) TEST_REQUIRE(!overlaps_storage(dst, n, reinterpret_cast<void*>(e.at), e.bytes));
    }
    static hipError_t launch(hipFunction_t f, unsigned x, unsigned y, unsigned z, unsigned bx, unsigned by, unsigned bz,
                             unsigned shared, hipStream_t stream, void** args, void** extra) {
        auto& c = *active;
        const auto id = reinterpret_cast<uintptr_t>(f) - 1;
        TEST_REQUIRE(id < c.launches.size() && x && y == 1 && z == 1 && bx == 256 && by == 1 && bz == 1);
        TEST_REQUIRE(!shared && !stream && !extra);
        if (++c.launched == c.fail_launch) return hipErrorUnknown;
        ++c.launches[id];
        c.pending = true;
        const auto kernel = static_cast<Kernel>(id);
        const auto pointer = [&](int i) { return *static_cast<void**>(args[i]); };
        if (kernel == Kernel::SwigluEarly || kernel == Kernel::SwigluLate) {
            TEST_REQUIRE(c.beside.empty()); // what was read ahead has arrived
            const auto stride = *static_cast<size_t*>(args[4]);
            for (const auto& copy : c.copying) {
                if (copy.dst != pointer(0)) continue;
                c.entries.resize(copy.n / sizeof(RouteTable::Entry));
                std::memcpy(c.entries.data(), copy.src, copy.n);
            }
            TEST_REQUIRE(x == c.entries.size() * 4);
            for (const auto& e : c.entries)
                for (int i : {2, 3}) c.reading.push_back({reinterpret_cast<uintptr_t>(pointer(i)) + e.slot * stride, stride});
        } else if (kernel == Kernel::RouterTop) {
            const auto rows = *static_cast<int*>(args[3]);
            c.router_ids = pointer(1);
            ++c.routes;
            for (int i = 0; i < rows * 8; ++i) {
                const int32_t id_ = (c.routes * 3 + i) % 256;
                const float weight = 0.125f;
                std::memcpy(static_cast<std::byte*>(pointer(1)) + 4 * i, &id_, 4);
                std::memcpy(static_cast<std::byte*>(pointer(2)) + 4 * i, &weight, 4);
            }
        }
        return hipSuccess;
    }
    static KernelBinding kernels(size_t rows) {
        KernelBinding b{launch, {}, DeviceRange(reinterpret_cast<void*>(kScratch), HipKernels::scratch_bytes(rows))};
        for (size_t i = 0; i < b.code.size(); ++i) b.code[i] = reinterpret_cast<hipFunction_t>(i + 1);
        return b;
    }

    void finish_side() {
        for (const auto& copy : std::exchange(beside, {})) finish(copy);
    }
    void finish() {
        pending = false;
        reading.clear();
        finish_side();
        for (const auto& copy : std::exchange(copying, {})) finish(copy);
    }
    bool bridged(const void* ptr, size_t n) const {
        const auto at = static_cast<const std::byte*>(ptr) - bridge.data();
        return at >= 0 && n <= kReadBytes && static_cast<size_t>(at) + n <= bridge.size();
    }
    void finish(const Copy& copy) {
        auto& c = *this;
        const auto& [dst, src, n, kind] = copy;
        if (kind == hipMemcpyHostToDevice) {
            TEST_REQUIRE(c.bridged(src, n));
            const auto p = reinterpret_cast<uintptr_t>(dst);
            if (c.in_arena(dst, n)) {
                std::memcpy(dst, src, n);
            } else if (p >= kBank && p <= kBank + (1ULL << 30) - n) {
                if (c.steps) c.expert_bytes += n;
                if (c.d1io) c.d1io->upload(p, View(static_cast<const std::byte*>(src), n));
            } else TEST_REQUIRE((p >= kBackbone && p <= kBank - n) || (p >= kScratch && n <= (1ULL << 30)));
        } else if (kind == hipMemcpyDeviceToHost) {
            TEST_REQUIRE(c.bridged(dst, n) && c.in_arena(src, n));
            ++c.downloads;
            if (src == c.router_ids && c.stop_on_ids) {
                c.stop_on_sync = c.stop_on_ids;
                c.fail_sync = c.fail_ids;
            }
            std::memcpy(dst, src, n);
        } else {
            TEST_REQUIRE(kind == hipMemcpyDeviceToDevice && src != dst);
        }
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
        if (n == 3) handle.rows = t[1].ne[0] / 4;
        if (n == 26) {
            handle.stride = {t[0].nb[2], t[4].nb[2], t[7].nb[2]};
            handle.slots = t[0].ne[2];
        }
        handle.token = n == 3 && t[2].ne[0] == 2048;
        handle.combine = combine;
        handle.indexer = std::string_view(t[0].name) == "indexer.k_proj" ? 1
                       : std::string_view(t[0].name) == "staged_keys" ? 2
                       : std::string_view(t[0].name) == "indexer.q_proj" ? 3 : 0;
        handle.cache = n == 39 ? t[19].ne[1] : 0;
        if (handle.indexer == 3) handle.rows = t[1].ne[1], handle.cache = 4 * t[11].ne[0];
        active->codes.push_back(handle);
        *status = HIPEP_BACKEND_STATUS_READY;
        return reinterpret_cast<hipep_backend_code*>(&active->codes.back());
    }
    static int run(hipep_backend_code* code, void* const* args, void* stream) {
        TEST_REQUIRE(!stream && !active->pending); // every transfer finished first
        auto& c = *active;
        const auto& [count, rows, mask, stride, slots, token, combine, indexer, cache] =
            *reinterpret_cast<Handle*>(code);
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
        const auto bound = [&](size_t kind, const void* arg) {
            c.indexer[kind].insert(reinterpret_cast<uintptr_t>(arg));
        };
        if (indexer == 1) bound(0, args[0]);
        if (indexer == 2) bound(1, args[11]);
        if (indexer == 3) {
            ++c.selections;
            bound(2, args[0]);
            bound(3, args[5]);
            c.long_shapes.emplace(true, rows, cache);
        }
        if (count == 39 && cache > attention_capacity) {
            ++c.long_attention;
            c.long_shapes.emplace(false, rows, cache);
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
                TEST_REQUIRE(c.in_arena(args[0], 1152 * rows));
                for (int64_t i = 0; i < rows; ++i) c.d1io->token(static_cast<const std::byte*>(args[0]) + 1152 * i);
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
    explicit Calls(Bytes staging) : bridge(staging) { active = this; }
};

} // namespace executor_fixture
