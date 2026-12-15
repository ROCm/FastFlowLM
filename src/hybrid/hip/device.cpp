/// \file device.cpp
/// \brief Real HIP registration, one non-default stream and explicit system-visible completion.
#include "queue.hpp"
#include <hip/hip_runtime_api.h>
#include <cstdio>
#include <string_view>

namespace flm::hybrid::v1 {
namespace hip_moe {
hipError_t enqueue(const Dispatch&, hipStream_t, unsigned& kernels);

namespace {
bool ok(hipError_t status, const char* operation) {
    if (status == hipSuccess) return true;
    std::fprintf(stderr, "h1 HIP %s: %s\n", operation, hipGetErrorString(status));
    return false;
}

class Device final : public Queue {
    hipStream_t stream{};
public:
    bool open() {
        int id;
        hipDeviceProp_t props{};
        if (!ok(hipGetDevice(&id), "current device") ||
            !ok(hipGetDeviceProperties(&props, id), "device properties")) return false;
        std::string_view arch(props.gcnArchName);
        if (arch.substr(0, arch.find(':')) != "gfx1151") {
            std::fprintf(stderr, "h1 HIP requires gfx1151, got %s\n", props.gcnArchName);
            return false;
        }
        return ok(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream creation");
    }
    ~Device() override { if (stream) ok(hipStreamDestroy(stream), "stream destruction"); }
    bool pin(void* base, Bytes size) override {
        return ok(hipHostRegister(base, size, hipHostRegisterMapped), "register root");
    }
    void* alias(void* base) override {
        void* device = nullptr;
        return ok(hipHostGetDevicePointer(&device, base, 0), "map root") ? device : nullptr;
    }
    bool unpin(void* base) override { return ok(hipHostUnregister(base), "unregister root"); }
    void* allocate(Bytes n) override {
        void* ptr = nullptr;
        return ok(hipMalloc(&ptr, n), "allocate scratch") ? ptr : nullptr;
    }
    bool free_scratch(void* p) override { return ok(hipFree(p), "free scratch"); }

    Error execute(const Dispatch& a, Stage& stage, std::span<Pick> picks) override {
        const bool submitted = ok(hipMemsetAsync(a.invalid, 0, sizeof(unsigned), stream), "clear status") &&
                               ok(enqueue(a, stream, stage.kernels), "launch");
        // Even a failed launch may follow successful launches. Nothing, including
        // the cancellation path, can retire a reader until the fence succeeds.
        auto start = Clock::now();
        ++stage.waits;
        const bool drained = ok(hipStreamSynchronize(stream), "stream drain");
        if (!drained) {
            ++stage.waits;
            const bool recovered = ok(hipDeviceSynchronize(), "recovery drain");
            stage.wait_ms += milliseconds(start);
            return recovered ? Error::failed : Error::busy;
        }
        stage.wait_ms += milliseconds(start);
        if (!submitted) return Error::failed;
        // The only copies are a status word and optional test-only route taps.
        // Record these blocking calls separately from the stream wait.
        unsigned invalid = 1;
        ++stage.sync_copies;
        stage.status_bytes += sizeof(invalid);
        if (!ok(hipMemcpy(&invalid, a.invalid, sizeof(invalid), hipMemcpyDeviceToHost), "status") || invalid)
            return Error::failed;
        if (!picks.empty()) {
            ++stage.sync_copies;
            stage.diagnostic_bytes += picks.size_bytes();
            if (!ok(hipMemcpy(picks.data(), a.picks, picks.size_bytes(), hipMemcpyDeviceToHost), "route taps"))
                return Error::failed;
        }
        return Error::ok;
    }
};

std::unique_ptr<Queue> open_device() {
    auto device = std::make_unique<Device>();
    if (!device->open()) return {};
    return device;
}
} // namespace

std::unique_ptr<Provider> observed(std::shared_ptr<Memory> m, Trace& trace) {
    return provider(std::move(m), open_device(), &trace);
}
} // namespace hip_moe

std::unique_ptr<Provider> make_gpu(std::shared_ptr<Memory> m) {
    return hip_moe::provider(std::move(m), hip_moe::open_device(), nullptr);
}
} // namespace flm::hybrid::v1
