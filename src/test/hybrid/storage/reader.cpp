/// \file reader.cpp
/// \brief A real, tiny GGUF generated from the independent v1 block fixture.
#include "reader.hpp"
#include "../fixtures/tensors.hpp"
#include <gguf.h>

#include <filesystem>
#include <fstream>
#include <iostream>

using namespace flm::hybrid::v1;
using namespace flm::hybrid::storage;
using File = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;

static void write_fixture(const char* path) {
    auto data = fixture::tensors(2);
    File file(gguf_init_empty(), gguf_free);
    Context ctx(ggml_init({1 << 20, nullptr, true}), ggml_free);
    CHECK(file && ctx);
    gguf_set_val_str(file.get(), "general.architecture", "h1-fixture");
    constexpr const char* names[]{"gate_inp", "gate_inp_shexp", "gate_exps", "up_exps", "down_exps",
                                  "gate_shexp", "up_shexp", "down_shexp"};
    constexpr ggml_type types[]{GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                                GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0};
    size_t i = 0;
    for (Id id : {Id::router, Id::scalar, Id::gate, Id::up, Id::down, Id::shared_gate, Id::shared_up, Id::shared_down}) {
        const auto& v = fixture::get(data.views, id);
        auto* t = ggml_new_tensor_3d(ctx.get(), types[i], v.axes.x, v.axes.y, v.axes.z);
        auto name = std::string("blk.8.ffn_") + names[i++] + ".weight";
        ggml_set_name(t, name.c_str());
        auto& payload = data.payloads.at(&v - data.views.data());
        CHECK(ggml_nbytes(t) == payload.size());
        t->data = payload.data();
        gguf_add_tensor(file.get(), t);
    }
    CHECK(gguf_write_to_file(file.get(), path, false));
}

int main() try {
    constexpr auto path = "tiny-h1.gguf";
    write_fixture(path);
    CHECK(inspect_gguf(path, Artifact::qwen4).error == Error::binding);
    CHECK(inspect_gguf(path, Artifact::qwen4, qwen4().prefix_sha256).error == Error::binding);
    auto parsed = inspect_gguf(path, Artifact::tiny);
    CHECK(parsed.error == Error::ok);
    auto report = plan(parsed.manifest, {});
    CHECK(report.error == Error::ok && report.roles.size() == 8);
    std::ifstream stream(path, std::ios::binary);
    auto bound = open_weights(parsed.manifest, {}, fixture::budget, [&](Bytes at, auto dst) {
        return bool(stream.seekg(static_cast<std::streamoff>(at)).read(
            reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(dst.size())));
    });
    stream.close();
    CHECK(bound.error == Error::ok && bound.views.size() == 8);
    ggml_context* loaded = nullptr;
    File ref(gguf_init_from_file(path, {false, &loaded}), gguf_free);
    Context ctx(loaded, ggml_free);
    CHECK(ref && ctx && gguf_get_n_tensors(ref.get()) == 8);
    auto source = fixture::tensors(2);
    for (const auto& role : report.roles) {
        auto name = role.tensor.name.c_str();
        auto* t = ggml_get_tensor(ctx.get(), name);
        auto index = gguf_find_tensor(ref.get(), name);
        CHECK(t && index >= 0 && static_cast<Count>(ggml_n_dims(t)) == role.tensor.rank);
        CHECK(role.absolute == gguf_get_data_offset(ref.get()) + gguf_get_tensor_offset(ref.get(), index));
        CHECK(role.pitch == t->nb[1] && role.size == ggml_nbytes(t));
        const auto& v = fixture::get(source.views, role.id);
        const auto& actual = fixture::get(bound.views, role.id);
        CHECK(actual.bytes == role.destination && actual.axes == v.axes && actual.codec == v.codec);
        auto bytes = fixture::bytes(bound, role.id);
        auto& expected = source.payloads.at(&v - source.views.data());
        CHECK(std::ranges::equal(bytes, expected) && !std::memcmp(bytes.data(), t->data, bytes.size()));
        if (t->type == GGML_TYPE_F32) continue;
        auto decode = ggml_get_type_traits(t->type)->to_float;
        CHECK(decode);
        std::array<float, 256> row{};
        for (Count e = 0; e < v.axes.z; ++e) {
            for (Count y = 0; y < v.axes.y; ++y) {
                auto offset = (e * v.axes.y + y) * v.pitch;
                decode(static_cast<const std::byte*>(t->data) + offset, row.data(), 256);
                float first = 0;
                if (!y) {
                    if (role.id == Id::gate) first = float(e + 1);
                    if (role.id == Id::up) first = 2;
                    if (role.id == Id::down) first = float(17 + e); // high bit in qh
                    if (role.id == Id::shared_gate) first = 1 + 1.f / 1024;
                    if (role.id == Id::shared_up) first = -2;
                    if (role.id == Id::shared_down) first = 2;
                } else if (y == 1 && role.id == Id::down) first = 1;
                else if (y == 1 && role.id == Id::shared_down) first = -1;
                CHECK(row[0] == first && std::all_of(row.begin() + 1, row.end(), [](float x) { return x == 0; }));
            }
        }
    }
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
    CHECK(inspect_gguf(path, Artifact::tiny).error != Error::ok);
    std::filesystem::remove(path);
    CHECK(inspect_gguf(path, Artifact::tiny).error != Error::ok);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
