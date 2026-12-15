/// \file reader.cpp
/// \brief Extract only the allowlisted FFN tensors; leave GGUF parsing to ggml-base.
#include "reader.hpp"
#include "layout.hpp"
#include <gguf.h>

#include <filesystem>

namespace flm::hybrid::storage {
namespace {
std::optional<Encoding> encoding(ggml_type type) {
    switch (type) {
    case GGML_TYPE_F32:    return Encoding::f32;
    case GGML_TYPE_Q4_K:   return Encoding::q4_k;
    case GGML_TYPE_Q5_K:   return Encoding::q5_k;
    case GGML_TYPE_Q8_0:   return Encoding::q8_0;
    case GGML_TYPE_IQ4_XS: return Encoding::iq4_xs;
    case GGML_TYPE_Q6_K:   return Encoding::q6_k;
    default: return {};
    }
}

Error identity(gguf_context* file, const Manifest& m) {
    const bool real = m.artifact == Artifact::qwen4;
    const auto arch = gguf_find_key(file, "general.architecture");
    if (gguf_get_version(file) != 3 || gguf_get_alignment(file) != 32 ||
        gguf_get_n_tensors(file) != (real ? 911 : 8) || arch < 0 || gguf_get_kv_type(file, arch) != GGUF_TYPE_STRING ||
        std::string_view(gguf_get_val_str(file, arch)) != (real ? "qwen4exp" : "h1-fixture")) return Error::binding;
    const auto split = gguf_find_key(file, "split.no"), count = gguf_find_key(file, "split.count");
    if (!real) return split < 0 && count < 0 ? Error::ok : Error::binding;
    if (split < 0 || count < 0 || gguf_get_kv_type(file, split) != GGUF_TYPE_UINT16 ||
        gguf_get_kv_type(file, count) != GGUF_TYPE_UINT16 || gguf_get_val_u16(file, split) != 0 ||
        gguf_get_val_u16(file, count) != m.split_count) return Error::binding;
    const auto embedding = gguf_find_tensor(file, m.embedding.c_str());
    const auto head = gguf_find_tensor(file, m.head.c_str());
    if (embedding < 0 || head < 0 || embedding == head) return Error::role;
    const auto scale = gguf_find_key(file, "qwen4exp.expert_weights_scale");
    if (scale >= 0 && (gguf_get_kv_type(file, scale) != GGUF_TYPE_FLOAT32 || gguf_get_val_f32(file, scale) != 1))
        return Error::numeric;
    return Error::ok;
}
} // namespace

Inspection inspect_gguf(const char* path, Artifact artifact, std::string_view verified_prefix_sha256) {
    auto m = artifact == Artifact::qwen4 ? qwen4() : tiny();
    if (!path || m.artifact != artifact || verified_prefix_sha256 != m.prefix_sha256) return {Error::binding};
    std::error_code ec;
    m.file_size = std::filesystem::file_size(path, ec);
    if (ec) return {Error::failed};
    ggml_context* descriptors = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
        gguf_init_from_file(path, {true, &descriptors}), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(descriptors, ggml_free);
    if (!file || !ctx) return {Error::failed};
    auto e = identity(file.get(), m);
    if (e != Error::ok) return {e};
    m.data_offset = gguf_get_data_offset(file.get());
    for (auto& tensor : m.tensors) {
        auto index = gguf_find_tensor(file.get(), tensor.name.c_str());
        auto* t = ggml_get_tensor(ctx.get(), tensor.name.c_str());
        if (index < 0 || !t) return {Error::role};
        if (t->ne[3] != 1) return {Error::shape};
        auto type = encoding(t->type);
        if (!type) return {Error::codec};
        auto traits = detail::block(*type);
        if (ggml_blck_size(t->type) != static_cast<int64_t>(traits.elements) ||
            ggml_type_size(t->type) != traits.bytes) return {Error::codec};
        for (int i = 0; i < 3; ++i)
            if (t->ne[i] <= 0 || t->ne[i] > UINT32_MAX) return {Error::shape};
        tensor.rank = static_cast<Count>(ggml_n_dims(t));
        tensor.axes = {static_cast<Count>(t->ne[0]), static_cast<Count>(t->ne[1]), static_cast<Count>(t->ne[2])};
        tensor.encoding = *type;
        tensor.relative = gguf_get_tensor_offset(file.get(), index);
        if (t->nb[1] != tensor.axes.x / traits.elements * traits.bytes) return {Error::bounds};
    }
    Request inspect;
    inspect.intent = Intent::inspect;
    e = plan(m, inspect).error;
    return {e, std::move(m)};
}
} // namespace flm::hybrid::storage
