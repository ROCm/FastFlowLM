/// \file manifest.cpp
/// \brief Inspect all witnessed roles before testing executability of the requested region.
#include "layout.hpp"

#include <algorithm>
#include <array>

namespace flm::hybrid::storage {
namespace {
using namespace detail;
constexpr Id ids[]{Id::router, Id::scalar, Id::gate, Id::up, Id::down,
                   Id::shared_gate, Id::shared_up, Id::shared_down};
constexpr auto engram_directory = "e8ae426228f846d913f42fc8bd0f656d65d37158cf852162cb02f8ae5c4aa9c9";

void layer(Manifest& m, Count n, Encoding gate, Encoding down, std::array<Bytes, 8> offsets) {
    const bool small = m.artifact == Artifact::tiny;
    const Count d = small ? 256 : 2048, f = small ? 256 : 512, e = small ? 4 : 256;
    auto add = [&](const char* key, Count rank, Axes ne, Encoding type) {
        auto name = "blk." + std::to_string(n) + ".ffn_" + key + ".weight";
        m.tensors.push_back({name, 0, rank, ne, type, offsets[m.tensors.size() % 8]});
    };
    add("gate_inp",       2, {d, e},    Encoding::f32);
    add("gate_inp_shexp", 1, {d, 1},    Encoding::f32);
    add("gate_exps",      3, {d, f, e}, gate);
    add("up_exps",        3, {d, f, e}, gate);
    add("down_exps",      3, {f, d, e}, down);
    add("gate_shexp",     2, {d, f},    Encoding::q8_0);
    add("up_shexp",       2, {d, f},    Encoding::q8_0);
    add("down_shexp",     2, {f, d},    Encoding::q8_0);
}

Error validate(const Manifest& m, const Tensor& expected, Role& role) {
    const auto& t = role.tensor;
    if (t.name != expected.name) return Error::role;
    if (t.shard != expected.shard) return Error::binding;
    if (t.rank != expected.rank) return Error::shape;
    const auto [x, y, z] = t.axes;
    const auto [elements, bytes] = block(t.encoding);
    if (!x || !y || !z) return Error::shape;
    if (t.encoding != expected.encoding || !elements || x % elements) return Error::codec;
    role.pitch = x / elements * bytes;
    const Bytes rows = Bytes{y} * z;
    if (rows > UINT64_MAX / role.pitch) return Error::bounds;
    role.size = rows * role.pitch;
    if (t.axes != expected.axes) return Error::shape;
    if (t.relative % 32 || !fits(m.data_offset, t.relative, m.file_size)) return Error::bounds;
    role.absolute = m.data_offset + t.relative;
    return fits(role.absolute, role.size, m.file_size) ? Error::ok : Error::bounds;
}

Error support(const Request& r, const Role& role) {
    if (r.domain != Domain::host && r.domain != Domain::shareable) return Error::domain;
    const auto expected = role.id >= Id::shared_gate ? Codec::q8_0 : role.id == Id::down ? Codec::q5_k :
                          (role.id == Id::gate || role.id == Id::up) ? Codec::q4_k : Codec::f32;
    if (codec(role.tensor.encoding) != expected) return Error::codec;
    auto check = [&](const Capabilities& reader) {
        if (reader.needs_bo && r.domain != Domain::shareable) return Error::domain;
        return std::ranges::find(reader.codecs, expected) == reader.codecs.end() ? Error::codec : Error::ok;
    };
    auto e = check(role.id >= Id::shared_gate ? r.shared : r.primary);
    return e == Error::ok ? check(r.fallback) : e;
}
} // namespace

Manifest qwen4() {
    Manifest m{Artifact::qwen4, "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
               "ef2ada8fd19da6e3833f31dde68adc20f4b4671fc87d6b53354c4583d66b9f0d",
               2, 11'006'560, 23'664'328'800, {}};
    layer(m, 0, Encoding::iq4_xs, Encoding::q5_k,
          {0, 2097152, 348852736, 491459072, 12831101440, 20499403264, 20500517376, 20498289152});
    layer(m, 8, Encoding::q4_k, Encoding::q5_k,
          {330427392, 332524544, 4442493440, 4593488384, 15414792704, 20626412032, 20627526144, 20625297920});
    layer(m, 32, Encoding::q5_k, Encoding::q6_k,
          {239750400, 241847552, 9878311424, 10062860800, 18736681472, 20586304000, 20587418112, 20585189888});
    return m;
}

Manifest tiny() {
    Manifest m{Artifact::tiny, "h1-fixture", "", 1, 0, 689152, {}};
    layer(m, 8, Encoding::q4_k, Encoding::q5_k, {0, 4096, 5120, 152576, 300032, 480256, 549888, 619520});
    return m;
}

Report plan(const Manifest& m, const Request& r) {
    const bool real = m.artifact == Artifact::qwen4;
    const auto frozen = real ? qwen4() : tiny();
    if (m.artifact != frozen.artifact || m.revision != frozen.revision || m.prefix_sha256 != frozen.prefix_sha256 ||
        m.split_count != frozen.split_count || (real && m.data_offset != frozen.data_offset)) return {Error::binding};
    if (m.data_offset % 32 || m.data_offset > m.file_size ||
        m.file_size - m.data_offset != frozen.file_size - frozen.data_offset) return {Error::bounds};
    if (m.head == m.embedding) return {Error::alias};
    if (m.head != frozen.head || m.embedding != frozen.embedding ||
        (!m.engram_prefix_sha256.empty() && (!real || m.engram_prefix_sha256 != engram_directory)) ||
        (!m.tokenizer_revision.empty() && m.tokenizer_revision != m.revision)) return {Error::binding};
    if (r.intent == Intent::full_target && (m.engram_prefix_sha256.empty() || m.tokenizer_revision.empty()))
        return {Error::binding};
    if (r.mtp || (r.intent != Intent::inspect && r.intent != Intent::replay)) return {Error::unsupported};
    if (r.numeric != "h1-f32-v1" || r.scale != 1 || r.conversion != Conversion::none) return {Error::numeric};
    if (m.tensors.size() != frozen.tensors.size()) return {Error::role};
    Report out;
    for (size_t i = 0; i < m.tensors.size(); ++i) {
        Role role{m.tensors[i], ids[i % 8]};
        role.error = validate(m, frozen.tensors[i], role);
        if (role.error == Error::ok) {
            for (const auto& other : out.roles) {
                if (role.absolute < other.absolute + other.size && other.absolute < role.absolute + role.size)
                    role.error = Error::alias;
            }
        }
        out.roles.push_back(role);
        if (role.error != Error::ok) {
            out.error = role.error;
            return out;
        }
    }
    // Even aligned, non-overlapping bytes are wrong if a high offset bit was lost.
    for (size_t i = 0; i < out.roles.size(); ++i) {
        if (out.roles[i].tensor.relative != frozen.tensors[i].relative) {
            out.roles[i].error = out.error = Error::binding;
            return out;
        }
    }
    if (r.intent == Intent::inspect) return out;
    auto prefix_name = "blk." + std::to_string(r.layer) + ".";
    auto selected = [&](const Role& role) { return role.tensor.name.starts_with(prefix_name); };
    // For a missing layer, report the available roles and their capability errors, never bindings.
    if (std::ranges::none_of(out.roles, selected)) out.error = Error::unsupported;
    else std::erase_if(out.roles, [&](const Role& role) { return !selected(role); });
    for (auto& role : out.roles) {
        role.error = support(r, role);
        if (out.error == Error::ok) out.error = role.error;
    }
    if (out.error != Error::ok) return out;
    out.committed = prefix;
    for (auto& role : out.roles) {
        role.destination = {1, 1, out.committed, role.size};
        // Only exact, frozen shapes reach here; all eight extents are multiples of 32.
        out.committed += role.size;
        out.payload += role.size;
    }
    return out;
}
} // namespace flm::hybrid::storage
