/// \file hip_provider.hpp
/// \brief Blocking, single-invocation h1/v1 GPU adapter. No HIP types in the host API.
#pragma once
#include "h1.hpp"
#include "dispatch.hpp"
#include <array>

namespace flm::hybrid::v1 {
namespace hip_moe {
// Pure descriptor check. Use admit() for whole-graph storage and budget checks.
Probe requirements(const Plan&, const Region&, Views);

struct Binding {
    Slice bytes{};
    const void *host{}, *device{}; // identity witnesses only; expire at release
};
struct Stage {
    // waits: explicit fences only. Each successful device free also implies a
    // device synchronization. Copies block; registration and allocation can stall.
    Count calls{}, kernels{}, waits{}, frees{}, sync_copies{}, registrations{}, unregistrations{};
    Bytes diagnostic_bytes{}, status_bytes{};
    double register_ms{}, alloc_ms{}, execute_ms{}, wait_ms{}, teardown_ms{};
};
struct Trace {
    // Optional caller storage, in row-major Top-K order. Only valid after success.
    std::span<Pick> picks{};
    std::array<Binding, size_t(Id::y) + 1> bindings{};
    std::array<Stage, 3> stages{};
    Bytes live_registered{}, peak_registered{}, live_scratch{}, peak_scratch{};
    bool quarantined{};
    Binding& binding(Id id) { return bindings[size_t(id)]; }
    Stage& stage(Op op) { return stages[size_t(op)]; }
};
#ifdef FLM_HYBRID_HIP_DEVICE
// The trace and any requested pick buffer must outlive the provider.
std::unique_ptr<Provider> observed(std::shared_ptr<Memory>, Trace&);
#endif
} // namespace hip_moe

#ifdef FLM_HYBRID_HIP_DEVICE
MakeGpu make_gpu;
#endif
} // namespace flm::hybrid::v1
