/// \file queue.hpp
/// \brief Internal boundary for testing registration rollback without a HIP installation.
#pragma once
#include "hip_provider.hpp"
#include <chrono>

namespace flm::hybrid::v1::hip_moe {
using Clock = std::chrono::steady_clock;
inline double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Queue {
    virtual ~Queue() = default;
    virtual bool pin(void*, Bytes) = 0;
    virtual void* alias(void*) = 0;
    virtual bool unpin(void*) = 0;
    virtual void* allocate(Bytes) = 0;
    virtual bool free_scratch(void*) = 0;
    // ok/failed are drained. busy means even the recovery fence failed:
    // do not free, unregister or drop the owner in that case.
    virtual Error execute(const Dispatch&, Stage&, std::span<Pick>) = 0;
    std::shared_ptr<Memory> quarantine;
};
std::unique_ptr<Provider> provider(std::shared_ptr<Memory>, std::unique_ptr<Queue>, Trace*);
} // namespace flm::hybrid::v1::hip_moe
