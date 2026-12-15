/// \file storage.hpp
/// \brief Fixed FFN directory profiles and a host-only, single-driver weight owner.
#pragma once
#include "h1.hpp"

#include <functional>
#include <optional>

namespace flm::hybrid::storage {
using namespace v1;

enum class Artifact { qwen4, tiny };
enum class Encoding { f32, q4_k, q5_k, q8_0, iq4_xs, q6_k };
enum class Intent { inspect, replay, full_target };
enum class Conversion { none, bf16_scale };
struct Tensor {
    std::string name;
    Count shard, rank;
    Axes axes;
    Encoding encoding;
    Bytes relative;
};
// Identities are supplied by the artifact verifier. A prefix is NOT a payload digest.
struct Manifest {
    Artifact artifact;
    std::string revision, prefix_sha256;
    Count split_count;
    Bytes data_offset, file_size;
    std::vector<Tensor> tensors;
    std::string embedding = "token_embd.weight", head = "output.weight";
    // Second shard: digest of the 173-byte directory only, never the engram payload.
    std::string engram_prefix_sha256{}, tokenizer_revision{};
};
Manifest qwen4();
Manifest tiny();
struct Capabilities {
    bool needs_bo = false;
    std::vector<Codec> codecs{Codec::f32, Codec::q4_k, Codec::q5_k, Codec::q8_0};
};
struct Request {
    Intent intent = Intent::replay;
    Count layer = 8;
    Domain domain = Domain::shareable;
    Capabilities primary{}, shared{}, fallback{};
    std::string numeric = "h1-f32-v1";
    float scale = 1;
    Conversion conversion = Conversion::none;
    bool mtp = false;
};
struct Role {
    Tensor tensor;
    Id id;
    Bytes absolute = 0, pitch = 0, size = 0;
    Slice destination{};
    Conversion conversion = Conversion::none;
    Error error = Error::ok;
};
struct Report {
    Error error = Error::ok;
    std::vector<Role> roles{};
    Bytes payload = 0, committed = 0; // assigned only for an admitted replay
};
Report plan(const Manifest&, const Request&);

// Read at absolute offsets directly into the final allocation. The caller must bind the same
// immutable, independently verified source as the manifest and fill the entire span on success.
// Neither directory admission nor a successful read authenticates payloads. Do not retain dst.
using ReadAt = std::function<bool(Bytes, std::span<std::byte>)>;
struct Row { Id id; Bytes index; }; // optional one-row diagnostic, never an executable region
Opened open_weights(const Manifest&, const Request&, Bytes limit, const ReadAt&, std::optional<Row> = {});
OpenRegion open_region; // v1 in-memory sources; weights and request-local bytes get separate roots

enum class Binding { host, registered, fail_registration };
struct Charge { Bytes lease = 0, scratch = 0, cache = 0; }; // transient, never another weight pack
struct Stats {
    Bytes mapped = 0, touched = 0, committed = 0, registered = 0;
    Bytes owned = 0, padding = 0, private_bytes = 0, active = 0, temporary = 0, temporary_peak = 0;
};
// Keep the shared Memory handle with the v1 Loan. Borrow begins mock access; only drain ends it.
struct MockBo : Memory {
    virtual Stats stats() const = 0;
    virtual Loan borrow(const View&, Slice, Binding, Charge = {}) = 0;
    virtual std::span<const std::byte> read(Bytes lease) const = 0;
    virtual Error drain(Bytes lease) = 0;
    virtual Error release(Bytes lease) = 0;
};
// Check only disclosed weight views and retained staging bytes, not hidden driver allocations.
Error audit(const Opened&, const Opened&, std::span<const std::byte> retained_weight_cache);
} // namespace flm::hybrid::storage
