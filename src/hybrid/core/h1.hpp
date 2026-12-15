/// \file h1.hpp
/// \brief In-process h1/v1 FFN contract. No native handles, device selection or scheduler.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace flm::hybrid::v1 {
using Bytes = std::uint64_t;
using Count = std::uint32_t;

enum class Error {
    ok, shape, rows, numeric, graph, effect, tap, role, codec, bounds, alias, access,
    domain, budget, unsupported, binding, stale, declined, busy, invisible, failed, cancelled, closed
};

enum class Id {
    x, router, scalar, gate, up, down, shared_gate, shared_up, shared_down,
    r, g, s, y
};
enum class Op { shared_raw, routed_and_gate, combine };
enum class Tap { none, branches, intermediate };
struct Shape { Count d, f, experts, k; }; // experts = k = 0 for dense
struct Rows { Count first, valid, physical; }; // first is logical, never a second byte offset
struct Region {
    Op op;
    std::vector<Id> inputs, outputs;
    bool writes_state = false;
    bool operator==(const Region&) const = default;
};
struct Plan {
    Shape shape;
    Rows rows;
    Bytes budget;
    std::vector<Region> steps;
    std::string numeric = "h1-f32-v1";
    Tap tap = Tap::none;
};
Plan recipe(Shape, Rows, Bytes budget);

enum class Codec { f32, q4_k, q5_k, q8_0 };
enum class Access { read, write, read_write };
enum class Domain { host, shareable, device_private };
struct Axes {
    Count x, y, z = 1; // contiguous codec axis, rows, planes (no gaps between planes)
    bool operator==(const Axes&) const = default;
};
struct Slice {
    Bytes root, generation, offset, size;
    bool operator==(const Slice&) const = default;
};
struct View {
    Id id;
    Axes axes;
    Codec codec;
    Bytes pitch;
    Slice bytes;
    Access access;
    Domain domain;
};
using Views = std::span<const View>;

// One ID per physical allocation; different roots must be disjoint. Generation,
// domain and storage stay stable through release. Mapping is a description,
// not permission to read before acquire, write immutable inputs or free the root.
struct Mapping { Bytes generation; Domain domain; std::span<std::byte> data; };
struct Memory {
    virtual ~Memory() = default;
    virtual Mapping lookup(Bytes root) const = 0; // unknown root: empty mapping
};
struct Opened {
    Error error;
    std::shared_ptr<Memory> memory;
    std::vector<View> views;
};

enum class Sync { coherent, explicit_sync };
enum class Wait { poll, drain };
enum class Reader { join, host };
struct Profile { Count bucket; Sync sync; };
struct Probe {
    Error error;
    Count dispatch = 0;
    Bytes scratch = 0;
    Bytes extra = 0; // transient binding bytes, not another persistent pack
    bool tight = false; // requires packed rows rather than arbitrary pitch
    Sync sync = Sync::explicit_sync;
};
struct Loan { Error error; Bytes lease = 0, extra = 0; };
struct Key {
    Bytes request, invocation, attempt, generation;
    bool operator==(const Key&) const = default;
};
struct Ticket {
    Key key;
    Op op;
    bool operator==(const Ticket&) const = default;
};
struct Submission { Error error; Ticket ticket{}; };
struct Visibility { Error error; Ticket ticket{}; Slice bytes{}; Reader reader{}; };

struct Provider {
    explicit Provider(std::shared_ptr<Memory> owner) : memory(std::move(owner)) {}
    const std::shared_ptr<Memory> memory; // root IDs are local to this owner
    virtual ~Provider() = default;
    virtual Probe probe(const Plan&, const Region&, Views) const = 0;
    // One atomic lease for the named inputs and outputs of this step, not the whole graph.
    virtual Loan borrow(const Plan&, const Region&, Views) = 0;
    // Only declined work has no ticket. One launch per (key, op).
    virtual Submission submit(Bytes lease, Key, std::span<const Visibility> dependencies) = 0;
    // Poll may report busy. Drain must wait out all access on an accepted ticket,
    // returning ok or failed. Report provider faults as errors, not exceptions.
    virtual Error complete(Ticket, Wait = Wait::drain) = 0;
    virtual Visibility acquire(Ticket, Slice, Reader) = 0;
    virtual Error release(Bytes lease) = 0; // after the last reader, even on cancellation
};
struct Providers {
    Provider& gpu;
    Provider& shared;
    Provider& for_op(Op op) const { return op == Op::shared_raw ? shared : gpu; }
};

// Validate the entire placement without binding, queuing or mutating the owner.
Error admit(const Plan&, const Opened&, Providers);

enum class Decision { open, cancelled, published, discarded };
// The caller must outlive ExecuteH1 and join all cancellers before destroying this object.
struct Invocation {
    Key key;
    std::atomic<Decision> decision{Decision::open};
    bool decide(Decision next) {
        auto expected = Decision::open;
        return next != Decision::open && decision.compare_exchange_strong(expected, next);
    }
};
using Snapshot = std::shared_ptr<const std::vector<float>>;
struct Outcome {
    Error error;
    Snapshot y{};
    Snapshot r{}, g{}, s{}; // only with Tap::branches, under the same publication decision
};

// Function types, not optional symbols to be resolved by a production binary.
struct Source { View view; std::span<const std::byte> payload; };
using OpenRegion = Opened(std::span<const Source> manifest, Bytes allocation_limit);
using MakeGpu = std::unique_ptr<Provider>(std::shared_ptr<Memory>);
using MakeShared = std::unique_ptr<Provider>(std::shared_ptr<Memory>, Profile);
using ExecuteH1 = Outcome(const Plan&, const Opened&, Providers, Invocation&);
} // namespace flm::hybrid::v1
