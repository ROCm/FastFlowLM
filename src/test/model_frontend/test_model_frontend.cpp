/// \file test_model_frontend.cpp
/// \brief Hardware-free frontend registry and C loader tests
#include "AutoModel/model_backend.hpp"
#include "AutoModel/all_models.hpp"
#include "model_loader.hpp"
#include "AutoEmbeddingModel/all_embedding_model.hpp"
#include "AutoEmbeddingModel/auto_embedding_model.hpp"
#include "AutoModel/model_extension_frontend.hpp"
#include "AutoModel/model_frontend.hpp"
#include "../phi4_core/test_support.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>

#ifndef FLM_TEST_EXTENSION_PATH
#error FLM_TEST_EXTENSION_PATH must name the fake extension library
#endif
#ifndef FLM_TEST_INCOMPATIBLE_EXTENSION_PATH
#error FLM_TEST_INCOMPATIBLE_EXTENSION_PATH must name the incompatible library
#endif

// Stand-ins for built-in tokenizer and weight cleanup.
Tokenizer::~Tokenizer() = default;
SafeTensors::~SafeTensors() = default;

namespace flm::frontend {
void register_builtin_frontends(FrontendRegistry&) {}

FrontendFactory make_extension_frontend_factory(
    ExtensionFrontendRegistration, std::string, std::string,
    std::shared_ptr<void> lifetime) {
    return [lifetime = std::move(lifetime)](void*) {
        auto* value = new std::uintptr_t(84);
        return FrontendPtr(
            reinterpret_cast<AutoModel*>(value),
            FrontendDeleter{
                nullptr,
                [](void*, void* object) {
                    delete static_cast<std::uintptr_t*>(object);
                },
                lifetime,
            });
    };
}
}  // namespace flm::frontend

namespace flm::backend {
void register_builtin_backends(BackendRegistry&) {}
}  // namespace flm::backend

namespace {

using flm::frontend::FrontendDeleter;
using flm::frontend::FrontendPtr;
using flm::frontend::FrontendRegistry;
using flm::frontend::builtin_frontend_requires_builtin_engine;
using flm::frontend::is_reserved_builtin_family;
using flm::backend::BackendContext;
using flm::backend::BackendRegistry;

FrontendPtr MarkerFrontend(std::uintptr_t marker) {
    auto* value = new std::uintptr_t(marker);
    return FrontendPtr(
        reinterpret_cast<AutoModel*>(value),
        FrontendDeleter{
            nullptr,
            [](void*, void* object) {
                delete static_cast<std::uintptr_t*>(object);
            },
            nullptr,
        });
}

std::uintptr_t Marker(const FrontendPtr& frontend) {
    return *static_cast<std::uintptr_t*>(
        static_cast<void*>(frontend.get()));
}

std::filesystem::path WriteManifest(
    const std::filesystem::path& directory, const std::string& name,
    const nlohmann::json& manifest) {
    std::filesystem::create_directories(directory);
    const auto path = directory / name;
    std::ofstream stream(path);
    stream << manifest.dump(2);
    return path;
}

nlohmann::json ReadJson(const std::filesystem::path& path) {
    std::ifstream stream(path);
    TEST_REQUIRE(stream.is_open());
    return nlohmann::json::parse(stream);
}

void test_embedding_extension() {
    FrontendRegistry registry;
    registry.load_extension(FLM_TEST_EMBEDDING_MANIFEST, {});
    RequireThrows([&] { registry.create("test-embedding", nullptr); });
    auto model = registry.create_embedding("test-embedding", nullptr);
    std::string text = "hello";
    RequireThrows([&] { model->embed({{"input", {{"text", text}, {"task", "query"}}}}).values; });
    RequireThrows([&] { model->load_model("/weights", {}, true); });
    model->load_model("/weights", {}, false);
    TEST_REQUIRE(model->embed({{"input", text}}).values == std::vector<float>({5, 3, 0.5f}));
    TEST_REQUIRE(model->embed({{"input", {{"text", text}, {"task", "provider-task"}}}}).values == std::vector<float>({5, 4, 0.5f}));
    RequireThrows([&] { model->embed({{"input", {{"text", text}, {"task", "unknown"}}}}); });
    auto query = model->embed({{"input", {{"text", text}, {"task", "query"}}}}).values;
    auto document = model->embed({{"input", {{"text", text}, {"task", "document"}}}, {"dimensions", 2}}).values;
    TEST_REQUIRE(query == std::vector<float>({5, 1, 0.5f}));
    TEST_REQUIRE(document == std::vector<float>({5, 2}));
    RequireThrows([&] { model->embed({{"input", {{"text", text}, {"task", "query"}}}, {"dimensions", 4}}); });
    for (std::string invalid : {"zero-output", "short-result"})
        RequireThrows([&] { model->embed({{"input", {{"text", invalid}, {"task", "query"}}}, {"dimensions", 2}}); });
    RequireThrows<EmbeddingCancelled>([&] { model->embed({{"input", text}}, [] { return true; }); });
    RequireThrows<EmbeddingCancelled>([&] { model->embed({{"input", "cancel"}}); });
    TEST_REQUIRE(model->embed({{"input", text}}).prompt_tokens == 5);
    std::string empty;
    RequireThrows([&] { model->embed({{"input", {{"text", empty}, {"task", "query"}}}}); });
    RequireThrows([&] { registry.load_extension(FLM_TEST_EMBEDDING_MANIFEST, {}); });
    TEST_REQUIRE(registry.catalog_overlays().size() == 1);
    registry.unload_extensions();
    TEST_REQUIRE(!registry.has("test-embedding"));
    TEST_REQUIRE(model->embed({{"input", {{"text", text}, {"task", "query"}}}}).values == query);
    model.reset();
    RequireThrows([&] { registry.load_extension(FLM_TEST_EMBEDDING_MANIFEST, {"test-embedding:1"}); });
    TEST_REQUIRE(!registry.has("test-embedding"));
    const auto directory = std::filesystem::path(FLM_TEST_EMBEDDING_MANIFEST).parent_path();
    auto manifest = ReadJson(FLM_TEST_EMBEDDING_MANIFEST);
    auto catalog = ReadJson(directory / "embedding-catalog.json");
    auto& entry = catalog["models"]["test-embedding"]["1"];
    entry["model_kind"] = "generation";
    entry["backend"] = "flm";
    entry["backend_provider"] = "builtin";
    entry["default_context_length"] = 32;
    entry["max_prefill_len"] = 32;
    const auto generation = entry;
    const auto original = ReadJson(directory / "embedding-catalog.json");
    manifest["catalog"] = "wrong-kind-catalog.json";
    const auto wrong = WriteManifest(directory, "wrong-kind-extension.json", manifest);
    for (const auto& [patch, message] :
         std::vector<std::pair<nlohmann::json, std::string>>{
             {generation, "model_kind"},
             {{{"frontend_provider", "other-provider"}}, "frontend provider"}}) {
        for (bool preferred : {false, true}) {
            catalog = original;
            auto& candidate = catalog["models"]["test-embedding"]["1"];
            if (preferred) candidate["preferred_source"] = patch;
            else candidate.merge_patch(patch);
            WriteManifest(directory, "wrong-kind-catalog.json", catalog);
            const auto error = RequireThrows([&] { registry.load_extension(wrong.string(), {}); });
            RequireContains(error, message);
            if (message == "model_kind" && !preferred) {
                RequireContains(error, "test-embedding:1");
                RequireContains(error, "provider 'test-embedding'");
                RequireContains(error, "generation");
                RequireContains(error, "embedding");
            }
            TEST_REQUIRE(!registry.has("test-embedding"));
            TEST_REQUIRE(registry.catalog_overlays().empty());
        }
    }
    manifest = ReadJson(FLM_TEST_EMBEDDING_MANIFEST);
    std::filesystem::create_directories(directory / "incomplete");
    manifest["asset_root"] = "incomplete";
    const auto incomplete = WriteManifest(directory, "incomplete-extension.json", manifest);
    registry.load_extension(incomplete.string(), {});
    RequireContains(RequireThrows([&] { registry.create_embedding("test-embedding", nullptr); }), "incomplete");
}

class MarkerEmbedding : public AutoEmbeddingModel {
public:
    explicit MarkerEmbedding(float value) : AutoEmbeddingModel(nullptr), value_(value) {}
    EmbeddingResult embed(const json&, std::function<bool()>, EmbeddingPolicy) override { return {{value_}, 0}; }
private:
    float value_;
};

void test_frontend_provider_selection() {
    FrontendRegistry registry;
    registry.register_frontend("shared", [](void*) { return MarkerFrontend(1); }, "first");
    TEST_REQUIRE(registry.generation_provider("shared", "") == "first");
    RequireThrows([&] { registry.generation_provider("shared", "missing"); });
    TEST_REQUIRE(Marker(registry.create("shared", nullptr)) == 1);
    registry.register_frontend("shared", [](void*) { return MarkerFrontend(2); }, "second");
    RequireContains(RequireThrows([&] { registry.create("shared", nullptr); }), "Ambiguous");
    TEST_REQUIRE(Marker(registry.create("shared", nullptr, "first")) == 1);
    TEST_REQUIRE(Marker(registry.create("shared", nullptr, "second")) == 2);
    RequireThrows([&] { registry.create("shared", nullptr, "missing"); });
    registry.register_frontend("shared", [](void*) { return MarkerFrontend(3); });
    TEST_REQUIRE(Marker(registry.create("shared", nullptr)) == 3);
    TEST_REQUIRE(registry.available() == std::vector<std::string>{"shared"});
    RequireThrows([&] { registry.register_frontend("shared", [](void*) { return MarkerFrontend(4); }, "first"); });
    RequireThrows([&] { registry.register_embedding("shared", [](void*) { return std::make_unique<MarkerEmbedding>(4); }, "first"); });

    registry.register_embedding("embedding", [](void*) { return std::make_unique<MarkerEmbedding>(1); }, "first");
    const auto marker = [&](const std::string& provider = "") {
        return registry.create_embedding("embedding", nullptr, provider)->embed({}).values.at(0);
    };
    TEST_REQUIRE(marker() == 1);
    registry.register_embedding("embedding", [](void*) { return std::make_unique<MarkerEmbedding>(2); }, "second");
    RequireContains(RequireThrows([&] { marker(); }), "Ambiguous");
    TEST_REQUIRE(marker("first") == 1);
    TEST_REQUIRE(marker("second") == 2);
    RequireThrows([&] { marker("missing"); });
    registry.register_embedding("embedding", [](void*) { return std::make_unique<MarkerEmbedding>(3); });
    TEST_REQUIRE(marker() == 3);
    RequireContains(RequireThrows([&] { registry.generation_provider("embedding", ""); }), "does not support generation");
    RequireThrows([&] { registry.create("embedding", nullptr); });
    RequireThrows([&] { registry.create_embedding("shared", nullptr); });
}

void test_competing_extension_frontends() {
    // Exercise the C loader, catalog validation, and production generation factory.
    auto& registry = FrontendRegistry::instance();
    const std::string family = "complete-plugin-test";
    registry.register_frontend(family, [](void*) { return MarkerFrontend(1); });
    registry.load_extension(FLM_TEST_COMPLETE_EXTENSION_PATH, {});
    TEST_REQUIRE(Marker(registry.create(family, nullptr)) == 1);
    TEST_REQUIRE(Marker(registry.create(family, nullptr, "plugin-provider")) == 84);
    const auto directory = std::filesystem::path(FLM_TEST_COMPLETE_EXTENSION_PATH).parent_path();
    auto catalog = registry.catalog_overlays().at(0).document;
    catalog["model_path"] = "models";
    std::string path = WriteManifest(directory, "provider-models.json", catalog).string();
    std::string root = directory.string();
    model_list models(path, root);
    TEST_REQUIRE(Marker(get_auto_model("complete-plugin-model:1b", models, nullptr).second) == 84);
    registry.unload_extensions();
    TEST_REQUIRE(Marker(registry.create(family, nullptr)) == 1);
    RequireThrows([&] { registry.create(family, nullptr, "plugin-provider"); });

    // A provider omitted from the catalog uses the same fallback as creation.
    auto manifest = ReadJson(FLM_TEST_COMPLETE_EXTENSION_PATH);
    manifest["catalog"] = "implicit-provider-catalog.json";
    const auto implicit = WriteManifest(directory, "implicit-provider-extension.json", manifest);
    catalog.erase("model_path");
    catalog["models"]["complete-plugin-model"]["1b"].erase("frontend_provider");
    WriteManifest(directory, "implicit-provider-catalog.json", catalog);
    {
        FrontendRegistry sole;
        sole.load_extension(implicit.string(), {});
        TEST_REQUIRE(Marker(sole.create(family, nullptr)) == 84);
    }
    registry.load_extension(implicit.string(), {});
    TEST_REQUIRE(Marker(registry.create(family, nullptr)) == 1);
    registry.unload_extensions();
    {
        FrontendRegistry ambiguous;
        ambiguous.register_frontend(family, [](void*) { return MarkerFrontend(2); }, "other");
        RequireContains(RequireThrows([&] { ambiguous.load_extension(implicit.string(), {}); }), "Ambiguous");
        TEST_REQUIRE(Marker(ambiguous.create(family, nullptr)) == 2);
        TEST_REQUIRE(ambiguous.catalog_overlays().empty());
        TEST_REQUIRE(!BackendRegistry::instance().has_provider(family, "flm", "plugin-provider"));
    }
}

void test_catalog_frontend_selection_in_both_load_orders() {
    const auto directory = std::filesystem::path(FLM_TEST_COMPLETE_EXTENSION_PATH).parent_path();
    auto manifest = ReadJson(FLM_TEST_COMPLETE_EXTENSION_PATH);
    const auto original = ReadJson(directory / manifest.at("catalog").get<std::string>());
    manifest["catalog"] = "load-order-catalog.json";
    const auto first = WriteManifest(directory, "load-order-extension.json", manifest).string();
    const std::string second = FLM_TEST_ALTERNATIVE_EXTENSION_PATH;
    const std::string family = "complete-plugin-test";
    for (const std::string mode : {"implicit", "preferred", "explicit", "builtin"}) {
        auto catalog = original;
        auto& entry = catalog["models"]["complete-plugin-model"]["1b"];
        if (mode == "implicit" || mode == "builtin") entry.erase("frontend_provider");
        // A preferred source can also rely on the sole-provider default.
        if (mode == "preferred") entry["preferred_source"] = {{"frontend_provider", nullptr}};
        WriteManifest(directory, "load-order-catalog.json", catalog);
        for (bool reverse : {false, true}) {
            FrontendRegistry registry;
            if (mode == "builtin")
                registry.register_frontend(family, [](void*) { return MarkerFrontend(1); });
            registry.load_extension(reverse ? second : first, {});
            const auto catalogs_before = registry.catalog_overlays().size();
            if (mode == "implicit" || mode == "preferred") {
                RequireContains(RequireThrows([&] {
                    registry.load_extension(reverse ? first : second, {});
                }), "Ambiguous frontend family");
                // Rejection must leave the first extension and its models usable.
                TEST_REQUIRE(registry.catalog_overlays().size() == catalogs_before);
                TEST_REQUIRE(Marker(registry.create(family, nullptr)) == 84);
                const auto rejected = reverse ? "plugin-provider" : "alternative-provider";
                RequireThrows([&] { registry.create(family, nullptr, rejected); });
                TEST_REQUIRE(!BackendRegistry::instance().has_provider(family, "flm", rejected));
            } else {
                registry.load_extension(reverse ? first : second, {});
                TEST_REQUIRE(registry.catalog_overlays().size() == 1);
                const auto provider = entry.value("frontend_provider", "");
                TEST_REQUIRE(Marker(registry.create(family, nullptr, provider)) == (mode == "builtin" ? 1 : 84));
                for (const auto* id : {"plugin-provider", "alternative-provider"}) {
                    TEST_REQUIRE(Marker(registry.create(family, nullptr, id)) == 84);
                    TEST_REQUIRE(BackendRegistry::instance().has_provider(family, "flm", id));
                }
            }
        }
    }
}

void test_competing_embedding_providers() {
    auto& registry = FrontendRegistry::instance();
    registry.register_embedding("test-embedding", [](void*) { return std::make_unique<MarkerEmbedding>(7); });
    registry.load_extension(FLM_TEST_EMBEDDING_MANIFEST, {});
    nlohmann::json info = {{"model_kind", "embedding"}, {"details", {{"family", "test-embedding"}}}};
    TEST_REQUIRE(get_auto_embedding_model(info, nullptr)->embed({}).values == std::vector<float>{7});
    info["frontend_provider"] = "test-embedding";
    auto extension = get_auto_embedding_model(info, nullptr);
    extension->load_model("/weights", {}, false);
    TEST_REQUIRE(extension->embed({{"input", "hello"}}).values == std::vector<float>({5, 3, 0.5f}));
    info["frontend_provider"] = "missing";
    RequireThrows([&] { get_auto_embedding_model(info, nullptr); });
    registry.unload_extensions();
    info.erase("frontend_provider");
    TEST_REQUIRE(get_auto_embedding_model(info, nullptr)->embed({}).values == std::vector<float>{7});
    // The legacy family check classifies old catalogs, but factory selection is generic.
    registry.register_embedding("embed-gemma", [](void*) { return std::make_unique<MarkerEmbedding>(8); });
    registry.load_extension(FLM_TEST_COMPETING_EMBEDDING_MANIFEST, {});
    info = {{"details", {{"family", "embed-gemma"}}}};
    TEST_REQUIRE(is_embedding_model(info));
    TEST_REQUIRE(get_auto_embedding_model(info, nullptr)->embed({}).values == std::vector<float>{8});
    info["model_kind"] = "embedding";
    for (const char* provider : {"test-embedding", "alternative-embedding"}) {
        info["frontend_provider"] = provider;
        auto model = get_auto_embedding_model(info, nullptr);
        model->load_model("/weights", {}, false);
        TEST_REQUIRE(model->embed({{"input", "hello"}}).values == std::vector<float>({5, 3, 0.5f}));
    }
    registry.unload_extensions();
    info.erase("frontend_provider");
    TEST_REQUIRE(get_auto_embedding_model(info, nullptr)->embed({}).values == std::vector<float>{8});

    // Generation loading must reject both catalog formats before downloading or
    // requesting a generation factory, even with embedding frontends registered.
    const auto directory = std::filesystem::path(FLM_TEST_EMBEDDING_MANIFEST).parent_path();
    auto legacy = info;
    legacy.erase("model_kind");
    legacy["name"] = "legacy-embedding";
    auto extension_info = info;
    extension_info["details"]["family"] = "test-embedding";
    extension_info["name"] = "extension-embedding";
    std::string path = WriteManifest(directory, "generation-guard-models.json", {
        {"model_path", "models"}, {"models", {
            {"embed-gemma", {{"300m", legacy}}}, {"extension-embedding", {{"1", extension_info}}}
        }}
    }).string(), root = directory.string();
    model_list models(path, root);
    ModelDownloader downloads(models);
    for (const char* tag : {"embed-gemma:300m", "Ollama/embed-gemma", "extension-embedding:1"}) {
        RequireContains(RequireThrows<std::invalid_argument>([&] {
            get_auto_model(tag, models, nullptr);
        }), "embedding model");
        RequireContains(RequireThrows<std::invalid_argument>([&] {
            get_auto_model(tag, models, nullptr, downloads, false);
        }), "embedding model");
    }
}

void test_register_and_create() {
    FrontendRegistry registry;
    registry.register_frontend(
        "z-family", [](void*) { return MarkerFrontend(7); });
    registry.register_frontend(
        "a-family", [](void*) { return MarkerFrontend(9); });

    TEST_REQUIRE(registry.has("z-family"));
    TEST_REQUIRE(!registry.has("missing"));
    const auto families = registry.available();
    TEST_REQUIRE(families.size() == 2);
    TEST_REQUIRE(families[0] == "a-family");
    TEST_REQUIRE(families[1] == "z-family");

    auto frontend = registry.create("z-family", nullptr);
    TEST_REQUIRE(Marker(frontend) == 7);
}

void test_registration_validation() {
    FrontendRegistry registry;
    RequireThrows([&] {
        registry.register_frontend(
            "", [](void*) { return MarkerFrontend(1); });
    });
    RequireThrows([&] {
        registry.register_frontend("family", nullptr);
    });

    registry.register_frontend(
        "family", [](void*) { return MarkerFrontend(1); });
    RequireContains(
        RequireThrows([&] {
            registry.register_frontend(
                "family", [](void*) { return MarkerFrontend(2); });
        }),
        "already registered");
    RequireContains(
        RequireThrows([&] { registry.create("missing", nullptr); }),
        "no frontend");

    registry.register_frontend(
        "null-family", [](void*) { return FrontendPtr{}; });
    RequireContains(
        RequireThrows(
            [&] { registry.create("null-family", nullptr); }),
        "returned null");
}

void test_real_shared_library_loads_through_c_boundary() {
    FrontendRegistry registry;
    registry.register_frontend(
        "plugin-test", [](void*) { return MarkerFrontend(42); });
    registry.load_extension(FLM_TEST_EXTENSION_PATH, {});

    TEST_REQUIRE(registry.has("plugin-test"));
    const auto catalogs = registry.catalog_overlays();
    TEST_REQUIRE(catalogs.size() == 1);
    TEST_REQUIRE(
        std::filesystem::path(catalogs[0].path).filename() ==
        "fake-model-catalog.json");
    auto frontend = registry.create("plugin-test", nullptr);
    TEST_REQUIRE(Marker(frontend) == 42);
    auto& backends = BackendRegistry::instance();
    TEST_REQUIRE(backends.has_provider(
        "plugin-test", "flm", "plugin-provider"));
    TEST_REQUIRE(
        backends.traits("plugin-test", "flm", "plugin-provider")
            .max_context_length == 4096);

    BackendContext context;
    flm_rt::device device;
    context.model_path = "fake-model";
    context.device = &device;
    auto backend = backends.create(
        "plugin-test", "flm", "plugin-provider", context);
    TEST_REQUIRE(backend->id() == "flm");
    TEST_REQUIRE(backend->detail() == "fake stable C backend");
    TEST_REQUIRE(backend->supports_state());
    std::vector<int> tokens{1, 2, 3};
    TEST_REQUIRE(backend->engine().prefill(tokens).size() == 4);
    TEST_REQUIRE(backend->engine().get_current_context_length() == 3);
    TEST_REQUIRE(backend->engine().forward(4).size() == 4);
    TEST_REQUIRE(backend->engine().get_current_context_length() == 4);
    TEST_REQUIRE(backend->engine().checkpoint() == 4);
    backend->engine().set_context_length(1);
    TEST_REQUIRE(backend->engine().restore() == 4);
    TEST_REQUIRE(!backend->engine().supports_speculation());
    TEST_REQUIRE(!backend->poisoned());
    RequireContains(
        RequireThrows(
            [&] { (void)backend->engine().get_k_cache(0, 0); }),
        "does not support get_k_cache");
    RequireContains(
        RequireThrows([&] { (void)backend->engine().forward(-1); }),
        "fake forward failure");
    RequireContains(
        RequireThrows([&] {
            flm_prefill_payload_v1 invalid{
                sizeof(flm_prefill_payload_v1), {}, nullptr};
            (void)backend->engine().prefill(tokens, &invalid);
        }),
        "another frontend provider");
}

void test_npu_runtime_mismatch_is_rejected_without_registration() {
    FrontendRegistry registry;
    const std::string message = RequireThrows([&] {
        registry.load_extension(FLM_TEST_INCOMPATIBLE_EXTENSION_PATH, {});
    });
    RequireContains(message, "targets NPU runtime");
    TEST_REQUIRE(!BackendRegistry::instance().has_provider(
        "plugin-test", "flm", "plugin-provider"));
}

void test_registration_error_crosses_stable_c_boundary() {
    FrontendRegistry registry;
    RequireContains(
        RequireThrows([&] {
            registry.load_extension(
                FLM_TEST_FAILING_EXTENSION_PATH, {});
        }),
        "fake registration failure");
    TEST_REQUIRE(!BackendRegistry::instance().has_provider(
        "plugin-test", "flm", "plugin-provider"));
}

void test_backend_without_optional_capabilities() {
    FrontendRegistry registry;
    registry.register_frontend(
        "no-capability-plugin-test", [](void*) { return MarkerFrontend(43); });
    registry.load_extension(FLM_TEST_NO_CAPABILITY_EXTENSION_PATH, {});

    BackendContext context;
    flm_rt::device device;
    context.model_path = "fake-model";
    context.device = &device;
    auto backend = BackendRegistry::instance().create(
        "no-capability-plugin-test", "flm", "plugin-provider", context);

    TEST_REQUIRE(!backend->supports_state());
    TEST_REQUIRE(backend->engine().forward(1).size() == 4);
    RequireContains(
        RequireThrows([&] { (void)backend->engine().checkpoint(); }),
        "does not support checkpoint");
    RequireContains(
        RequireThrows(
            [&] { (void)backend->engine().get_k_cache(0, 0); }),
        "does not support get_k_cache");
    TEST_REQUIRE(!backend->engine().supports_speculation());
    TEST_REQUIRE(!backend->poisoned());
}

void test_extension_device_domain_auto_and_legacy() {
    FrontendRegistry registry;
    registry.load_extension(FLM_TEST_DEVICE_DOMAINS_EXTENSION_PATH, {});
    auto& backends = BackendRegistry::instance();

    const auto auto_traits = backends.traits(
        "device-domain-auto-test", flm::backend::kOgaHipepBackendId, "plugin-provider");
    TEST_REQUIRE(auto_traits.capabilities.device_domain == flm::backend::DeviceDomain::kUnknown);
    TEST_REQUIRE(flm::backend::device_class_for_backend(
                     auto_traits, flm::backend::kOgaHipepBackendId) == "gpu");

    const auto legacy_traits = backends.traits(
        "device-domain-legacy-test", flm::backend::kOgaHipepBackendId, "plugin-provider");
    TEST_REQUIRE(legacy_traits.capabilities.device_domain == flm::backend::DeviceDomain::kUnknown);
    TEST_REQUIRE(legacy_traits.capabilities.max_output_tokens == 0);
    TEST_REQUIRE(flm::backend::device_class_for_backend(
                     legacy_traits, flm::backend::kOgaHipepBackendId) == "gpu");

    const auto gpu_traits = backends.traits(
        "device-domain-gpu-test", "custom-gpu", "plugin-provider");
    TEST_REQUIRE(gpu_traits.capabilities.device_domain == flm::backend::DeviceDomain::kGpuGeneric);
    TEST_REQUIRE(!gpu_traits.needs_npu_device);
    TEST_REQUIRE(gpu_traits.capabilities.max_output_tokens == 512);
    TEST_REQUIRE(flm::backend::device_class_for_backend(gpu_traits, "custom-gpu") == "gpu");
}

void test_complete_model_registration_and_opaque_payload() {
    FrontendRegistry registry;
    registry.load_extension(FLM_TEST_COMPLETE_EXTENSION_PATH, {});
    TEST_REQUIRE(registry.has("complete-plugin-test"));
    TEST_REQUIRE(Marker(
        registry.create("complete-plugin-test", nullptr)) == 84);

    BackendContext context;
    flm_rt::device device;
    context.model_path = "fake-model";
    context.frontend_provider = "plugin-provider";
    context.device = &device;
    auto backend = BackendRegistry::instance().create(
        "complete-plugin-test", "flm", "plugin-provider", context);

    int private_payload = 7;
    static constexpr char kProvider[] = "plugin-provider";
    flm_prefill_payload_v1 payload{
        sizeof(flm_prefill_payload_v1),
        {kProvider, sizeof(kProvider) - 1}, &private_payload};
    std::vector<int> tokens{1, 2};
    TEST_REQUIRE(
        backend->engine().prefill(tokens, &payload).size() == 4);
    flm_prefill_payload_v1 invalid{
        sizeof(flm_prefill_payload_v1), {}, nullptr};
    RequireContains(
        RequireThrows(
            [&] { (void)backend->engine().prefill(tokens, &invalid); }),
        "incomplete opaque payload");
}

void test_duplicate_extension_registration_is_atomic() {
    FrontendRegistry registry;
    registry.register_frontend(
        "plugin-test", [](void*) { return MarkerFrontend(42); });
    registry.load_extension(FLM_TEST_EXTENSION_PATH, {});

    RequireContains(
        RequireThrows([&] {
            registry.load_extension(FLM_TEST_EXTENSION_PATH, {});
        }),
        "already uses");
    TEST_REQUIRE(Marker(registry.create("plugin-test", nullptr)) == 42);
}

void test_provider_id_belongs_to_one_extension() {
    FrontendRegistry registry;
    registry.register_frontend(
        "plugin-test", [](void*) { return MarkerFrontend(42); });
    registry.register_frontend(
        "no-capability-plugin-test",
        [](void*) { return MarkerFrontend(43); });
    registry.load_extension(FLM_TEST_EXTENSION_PATH, {});

    const std::string message = RequireThrows([&] {
        registry.load_extension(FLM_TEST_NO_CAPABILITY_EXTENSION_PATH, {});
    });
    RequireContains(message, "provider id 'plugin-provider'");
    RequireContains(message, "already uses");
    TEST_REQUIRE(!BackendRegistry::instance().has_provider(
        "no-capability-plugin-test", "flm", "plugin-provider"));
    TEST_REQUIRE(BackendRegistry::instance().has_provider(
        "plugin-test", "flm", "plugin-provider"));
}

void test_extensions_cannot_claim_protected_builtin_families() {
    {
        FrontendRegistry registry;
        const std::string message = RequireThrows([&] {
            registry.load_extension(
                FLM_TEST_RESERVED_FAMILY_EXTENSION_PATH, {});
        });
        RequireContains(message, "'whisper-v3'");
        RequireContains(message, "reserved for a built-in model");
        TEST_REQUIRE(!BackendRegistry::instance().has_provider(
            "whisper-v3", "flm", "plugin-provider"));
    }
    {
        FrontendRegistry registry;
        const std::string message = RequireThrows([&] {
            registry.load_extension(
                FLM_TEST_DOWNCAST_FAMILY_EXTENSION_PATH, {});
        });
        RequireContains(message, "'minicpm-v-4.7'");
        RequireContains(message, "only drives built-in engines");
        TEST_REQUIRE(!BackendRegistry::instance().has_provider(
            "minicpm-v-4.7", "flm", "plugin-provider"));
    }
    // A complete alternative is safe; pairing its backend with the built-in
    // frontend that downcasts its engine is still rejected.
    {
        const auto directory = std::filesystem::path(FLM_TEST_COMPLETE_EXTENSION_PATH).parent_path();
        auto manifest = ReadJson(FLM_TEST_COMPLETE_DOWNCAST_MANIFEST);
        auto catalog = ReadJson(directory / "fake-complete-model-catalog.json");
        auto& entry = catalog["models"]["complete-plugin-model"]["1b"];
        entry["details"]["family"] = "minicpm-v-4.7";
        entry["vlm"] = true;
        manifest["catalog"] = "downcast-catalog.json";
        const auto path = WriteManifest(directory, "downcast-extension.json", manifest);
        FrontendRegistry registry;
        registry.register_frontend("minicpm-v-4.7", [](void*) { return MarkerFrontend(1); });
        for (bool explicit_provider : {false, true}) {
            if (explicit_provider) entry["frontend_provider"] = "plugin-provider";
            else entry.erase("frontend_provider");
            WriteManifest(directory, "downcast-catalog.json", catalog);
            if (explicit_provider) {
                registry.load_extension(path.string(), {});
                TEST_REQUIRE(Marker(registry.create("minicpm-v-4.7", nullptr, "plugin-provider")) == 84);
            } else {
                RequireContains(RequireThrows([&] { registry.load_extension(path.string(), {}); }), "only drives built-in engines");
                TEST_REQUIRE(Marker(registry.create("minicpm-v-4.7", nullptr)) == 1);
            }
        }
    }
    TEST_REQUIRE(is_reserved_builtin_family("whisper-v3"));
    TEST_REQUIRE(is_reserved_builtin_family("whisper"));
    TEST_REQUIRE(is_reserved_builtin_family("embed-gemma"));
    TEST_REQUIRE(is_reserved_builtin_family("d3"));
    TEST_REQUIRE(is_reserved_builtin_family("d1"));
    TEST_REQUIRE(!is_reserved_builtin_family("gemma4e"));
    TEST_REQUIRE(builtin_frontend_requires_builtin_engine("qwen3.6-moe"));
    TEST_REQUIRE(builtin_frontend_requires_builtin_engine("gemma4-12b"));
    TEST_REQUIRE(!builtin_frontend_requires_builtin_engine("gemma4e"));
}

void test_catalog_validation_is_atomic() {
    const std::filesystem::path manifest_path =
        std::filesystem::u8path(FLM_TEST_EXTENSION_PATH);
    auto manifest = ReadJson(manifest_path);
    const auto directory = manifest_path.parent_path() / "invalid-catalog";
    std::filesystem::create_directories(directory);
    const auto library_name =
        std::filesystem::u8path(manifest.at("library").get<std::string>());
    std::filesystem::copy_file(
        manifest_path.parent_path() / library_name,
        directory / library_name,
        std::filesystem::copy_options::overwrite_existing);

    nlohmann::json catalog = {
        {"schema_version", 1},
        {"models",
         {{"plugin-model",
           {{"1b",
             {{"name", "Plugin model"},
              {"url", "https://huggingface.co/FastFlowLM/Plugin-Model"},
              {"flm_min_version", "1.0.0"},
              {"files", {"config.json"}},
              {"supported_platforms", {"aie2p"}},
              {"backend", "flm"},
              {"backend_provider", "missing-provider"},
              {"default_context_length", 4096},
              {"max_prefill_len", 512},
              {"details", {{"family", "plugin-test"}}}}}}}}}};
    const auto catalog_path = directory / "invalid-provider.json";
    std::ofstream(catalog_path) << catalog.dump(2);
    manifest["catalog"] = catalog_path.filename().generic_string();

    const auto cleanup_path =
        std::filesystem::u8path(FLM_TEST_EXTENSION_CLEANUP_PATH);
    std::filesystem::remove(cleanup_path);
    {
        FrontendRegistry registry;
        registry.register_frontend(
            "plugin-test", [](void*) { return MarkerFrontend(1); });
        RequireContains(
            RequireThrows([&] {
                registry.load_extension(
                    WriteManifest(
                        directory, "invalid-provider-manifest.json", manifest)
                        .string(),
                    {});
            }),
            "missing-provider");
        TEST_REQUIRE(!BackendRegistry::instance().has_provider(
            "plugin-test", "flm", "plugin-provider"));
    }
    TEST_REQUIRE(std::filesystem::exists(cleanup_path));

    std::filesystem::remove(cleanup_path);
    {
        FrontendRegistry registry;
        registry.register_frontend(
            "plugin-test", [](void*) { return MarkerFrontend(1); });
        RequireContains(
            RequireThrows([&] {
                registry.load_extension(
                    FLM_TEST_EXTENSION_PATH,
                    {"plugin-model:1b"});
            }),
            "duplicates");
        TEST_REQUIRE(!BackendRegistry::instance().has_provider(
            "plugin-test", "flm", "plugin-provider"));
    }
    TEST_REQUIRE(std::filesystem::exists(cleanup_path));

    catalog["models"]["plugin-model"]["1b"]["backend_provider"] =
        "plugin-provider";
    catalog["models"]["plugin-model"]["1b"]["supported_platforms"] =
        nlohmann::json::array();
    std::ofstream(catalog_path) << catalog.dump(2);
    std::filesystem::remove(cleanup_path);
    {
        FrontendRegistry registry;
        registry.register_frontend(
            "plugin-test", [](void*) { return MarkerFrontend(1); });
        RequireContains(
            RequireThrows([&] {
                registry.load_extension(
                    WriteManifest(
                        directory, "invalid-platform-manifest.json", manifest)
                        .string(),
                    {});
            }),
            "supported_platforms");
        TEST_REQUIRE(!BackendRegistry::instance().has_provider(
            "plugin-test", "flm", "plugin-provider"));
    }
    TEST_REQUIRE(!std::filesystem::exists(cleanup_path));
}

void test_extension_context_is_destroyed_after_registry() {
    const std::filesystem::path cleanup_path =
        std::filesystem::u8path(FLM_TEST_EXTENSION_CLEANUP_PATH);
    std::filesystem::remove(cleanup_path);

    {
        FrontendRegistry registry;
        registry.register_frontend(
            "plugin-test", [](void*) { return MarkerFrontend(1); });
        registry.load_extension(FLM_TEST_EXTENSION_PATH, {});
        TEST_REQUIRE(!std::filesystem::exists(cleanup_path));
    }
    TEST_REQUIRE(std::filesystem::exists(cleanup_path));
}

void test_explicit_unload_preserves_host_frontends() {
    const std::filesystem::path cleanup_path =
        std::filesystem::u8path(FLM_TEST_EXTENSION_CLEANUP_PATH);
    std::filesystem::remove(cleanup_path);

    FrontendRegistry registry;
    registry.register_frontend(
        "plugin-test", [](void*) { return MarkerFrontend(42); });
    registry.load_extension(FLM_TEST_EXTENSION_PATH, {});
    registry.unload_extensions();

    TEST_REQUIRE(
        Marker(registry.create("plugin-test", nullptr)) == 42);
    TEST_REQUIRE(!BackendRegistry::instance().has_provider(
        "plugin-test", "flm", "plugin-provider"));
    TEST_REQUIRE(std::filesystem::exists(cleanup_path));
}

void test_backend_keeps_provider_library_and_context_loaded() {
    const std::filesystem::path cleanup_path =
        std::filesystem::u8path(FLM_TEST_EXTENSION_CLEANUP_PATH);
    std::filesystem::remove(cleanup_path);

    std::unique_ptr<flm::backend::ModelBackend> backend;
    {
        FrontendRegistry registry;
        registry.register_frontend(
            "plugin-test", [](void*) { return MarkerFrontend(1); });
        registry.load_extension(FLM_TEST_EXTENSION_PATH, {});
        BackendContext context;
        flm_rt::device device;
        context.model_path = "fake-model";
        context.device = &device;
        backend = BackendRegistry::instance().create(
            "plugin-test", "flm", "plugin-provider", context);
        TEST_REQUIRE(!std::filesystem::exists(cleanup_path));
    }

    TEST_REQUIRE(!BackendRegistry::instance().has_provider(
        "plugin-test", "flm", "plugin-provider"));
    TEST_REQUIRE(backend->detail() == "fake stable C backend");
    TEST_REQUIRE(!std::filesystem::exists(cleanup_path));
    backend.reset();
    TEST_REQUIRE(std::filesystem::exists(cleanup_path));
}

void test_frontend_keeps_provider_library_and_context_loaded() {
    const std::filesystem::path cleanup_path =
        std::filesystem::u8path(FLM_TEST_EXTENSION_CLEANUP_PATH);
    std::filesystem::remove(cleanup_path);

    FrontendPtr frontend;
    {
        FrontendRegistry registry;
        registry.load_extension(FLM_TEST_COMPLETE_EXTENSION_PATH, {});
        frontend = registry.create("complete-plugin-test", nullptr);
        TEST_REQUIRE(!std::filesystem::exists(cleanup_path));
    }

    TEST_REQUIRE(!std::filesystem::exists(cleanup_path));
    TEST_REQUIRE(Marker(frontend) == 84);
    frontend.reset();
    TEST_REQUIRE(std::filesystem::exists(cleanup_path));
}

void test_unicode_bundle_path_and_private_dependency() {
    const auto source_manifest =
        std::filesystem::u8path(FLM_TEST_EXTENSION_PATH);
    auto manifest = ReadJson(source_manifest);
    const auto source_library =
        source_manifest.parent_path() /
        std::filesystem::u8path(
            manifest.at("library").get<std::string>());
    const std::filesystem::path source_dependency =
        std::filesystem::u8path(FLM_TEST_EXTENSION_DEPENDENCY_PATH);
    const auto directory =
        source_manifest.parent_path() /
        std::filesystem::path(
            std::u8string(u8"model-\u6269\u5c55"));
    std::filesystem::create_directories(directory);
    std::filesystem::copy_file(
        source_library, directory / source_library.filename(),
        std::filesystem::copy_options::overwrite_existing);
    std::filesystem::copy_file(
        source_dependency, directory / source_dependency.filename(),
        std::filesystem::copy_options::overwrite_existing);
    if (manifest.contains("catalog")) {
        const auto catalog_name = std::filesystem::u8path(
            manifest.at("catalog").get<std::string>());
        std::filesystem::copy_file(
            source_manifest.parent_path() / catalog_name,
            directory / catalog_name,
            std::filesystem::copy_options::overwrite_existing);
    }
    const auto copied_manifest =
        WriteManifest(directory, "extension.json", manifest);
    const auto encoded = copied_manifest.generic_u8string();

    FrontendRegistry registry;
    registry.register_frontend(
        "plugin-test", [](void*) { return MarkerFrontend(1); });
    registry.load_extension(
        std::string(
            reinterpret_cast<const char*>(encoded.data()),
            encoded.size()),
        {});
    TEST_REQUIRE(BackendRegistry::instance().has_provider(
        "plugin-test", "flm", "plugin-provider"));
}

void test_invalid_manifests_are_rejected_before_registration() {
    const std::filesystem::path valid_path =
        std::filesystem::u8path(FLM_TEST_EXTENSION_PATH);
    nlohmann::json valid;
    {
        std::ifstream stream(valid_path);
        stream >> valid;
    }
    const auto directory = valid_path.parent_path() / "invalid-manifests";
    std::filesystem::create_directories(directory);
    const auto library_name =
        std::filesystem::u8path(valid["library"].get<std::string>());
    valid.erase("catalog");
    std::filesystem::copy_file(
        valid_path.parent_path() / library_name,
        directory / library_name,
        std::filesystem::copy_options::overwrite_existing);

    {
        const auto malformed = directory / "malformed.json";
        std::ofstream(malformed) << "{";
        FrontendRegistry registry;
        RequireContains(
            RequireThrows([&] {
                registry.load_extension(
                    malformed.string(), {});
            }),
            "Cannot parse");
        TEST_REQUIRE(!registry.has("plugin-test"));
    }
    {
        auto manifest = valid;
        manifest["library"] = "missing-library";
        FrontendRegistry registry;
        RequireContains(
            RequireThrows([&] {
                registry.load_extension(
                    WriteManifest(directory, "missing.json", manifest).string(),
                    {});
            }),
            "does not exist");
        TEST_REQUIRE(!registry.has("plugin-test"));
    }
    {
        auto manifest = valid;
        manifest["library"] =
            "../" + library_name.generic_string();
        FrontendRegistry registry;
        RequireContains(
            RequireThrows([&] {
                registry.load_extension(
                    WriteManifest(directory, "escaping.json", manifest).string(),
                    {});
            }),
            "escapes its bundle");
        TEST_REQUIRE(!registry.has("plugin-test"));
    }
    {
        auto manifest = valid;
        manifest["name"] = "wrong-provider-name";
        FrontendRegistry registry;
        RequireContains(
            RequireThrows([&] {
                registry.load_extension(
                    WriteManifest(directory, "identity.json", manifest).string(),
                    {});
            }),
            "identity does not match");
        TEST_REQUIRE(!registry.has("plugin-test"));
    }
}

void test_manifest_schema_fixtures_match_runtime_contract() {
    const auto schema = ReadJson(FLM_TEST_MANIFEST_SCHEMA);
    TEST_REQUIRE(
        schema.at("$id") ==
        "https://github.com/ROCm/FastFlowLM/schemas/"
        "model-extension-manifest-v1.schema.json");
    TEST_REQUIRE(schema.at("properties")
                     .at("schema_version")
                     .at("const") == 1);
    TEST_REQUIRE(schema.at("type") == "object");
    TEST_REQUIRE(schema.at("additionalProperties") == false);
    TEST_REQUIRE(
        schema.at("required") ==
        nlohmann::json::array(
            {"schema_version", "name", "version", "library"}));
    TEST_REQUIRE(
        schema.at("properties").at("library").at("oneOf").size() == 2);

    const std::filesystem::path generated_path =
        std::filesystem::u8path(FLM_TEST_EXTENSION_PATH);
    const auto generated = ReadJson(generated_path);

    auto valid = ReadJson(FLM_TEST_VALID_MANIFEST_FIXTURE);
    valid["library"] = generated.at("library");
    const auto valid_path = WriteManifest(
        generated_path.parent_path(), "valid-schema-fixture.json", valid);
    {
        FrontendRegistry registry;
        registry.register_frontend(
            "plugin-test", [](void*) { return MarkerFrontend(1); });
        registry.load_extension(valid_path.string(), {});
        TEST_REQUIRE(registry.has("plugin-test"));
    }

    auto invalid = ReadJson(FLM_TEST_INVALID_MANIFEST_FIXTURE);
    invalid["library"] = generated.at("library");
    const auto invalid_path = WriteManifest(
        generated_path.parent_path(), "invalid-schema-fixture.json", invalid);
    {
        FrontendRegistry registry;
        RequireContains(
            RequireThrows([&] {
                registry.load_extension(
                    invalid_path.string(), {});
            }),
            "unsupported field 'unsupported'");
        TEST_REQUIRE(!registry.has("plugin-test"));
    }

    std::filesystem::remove(valid_path);
    std::filesystem::remove(invalid_path);
}

}  // namespace

void test_embedding_handler();
void test_frontend_selection_after_download();
void test_gemma_embedding_request();

int main() {
    RunTest(test_gemma_embedding_request, "built-in embedding request options");
    RunTest(test_embedding_handler, "embedding request failures and switching");
    RunTest(test_frontend_selection_after_download, "frontend selection after download");
    RunTest(test_embedding_extension, "embedding provider lifecycle and rollback");
    RunTest(test_register_and_create, "register and create");
    RunTest(test_registration_validation, "registration validation");
    RunTest(test_real_shared_library_loads_through_c_boundary,
            "real shared library loads through C boundary");
    RunTest(test_npu_runtime_mismatch_is_rejected_without_registration,
            "NPU runtime mismatch is rejected without registration");
    RunTest(test_registration_error_crosses_stable_c_boundary,
            "registration error crosses stable C boundary");
    RunTest(test_backend_without_optional_capabilities,
            "backend without optional capabilities");
    RunTest(test_extension_device_domain_auto_and_legacy,
            "extension device_domain AUTO and legacy v1 struct fallback");
    RunTest(test_complete_model_registration_and_opaque_payload,
            "complete model registration and opaque payload");
    RunTest(test_duplicate_extension_registration_is_atomic,
            "duplicate extension registration is atomic");
    RunTest(test_provider_id_belongs_to_one_extension,
            "provider id belongs to one extension");
    RunTest(test_extensions_cannot_claim_protected_builtin_families,
            "extensions cannot claim protected built-in families");
    RunTest(test_catalog_validation_is_atomic,
            "catalog validation is atomic");
    RunTest(test_extension_context_is_destroyed_after_registry,
            "extension context is destroyed after registry");
    RunTest(test_explicit_unload_preserves_host_frontends,
            "explicit extension unload");
    RunTest(test_backend_keeps_provider_library_and_context_loaded,
            "backend keeps provider library and context loaded");
    RunTest(test_frontend_keeps_provider_library_and_context_loaded,
            "frontend keeps provider library and context loaded");
    RunTest(test_unicode_bundle_path_and_private_dependency,
            "Unicode bundle path and private dependency");
    RunTest(test_invalid_manifests_are_rejected_before_registration,
            "invalid manifests are rejected before registration");
    RunTest(test_manifest_schema_fixtures_match_runtime_contract,
            "manifest schema fixtures match runtime contract");
    RunTest(test_frontend_provider_selection, "frontend provider selection");
    RunTest(test_competing_extension_frontends, "competing extension frontends");
    RunTest(test_catalog_frontend_selection_in_both_load_orders, "catalog frontend selection in both load orders");
    RunTest(test_competing_embedding_providers, "competing embedding providers");
    std::cout << "All model frontend tests passed\n";
    return 0;
}
