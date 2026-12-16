/// \file test_model_list_platform.cpp
/// \brief Platform and backend filtering in model_list, plus the npu_platform
///        helpers and a sweep of the shipped catalog.
/// \note  Deliberately free of NPU hardware: everything here is catalog logic,
///        so it builds and runs on Linux CI where the phi4_core suite cannot.
#include "model_list.hpp"
#include "utils/npu_platform.hpp"
#include "../phi4_core/test_support.hpp"

#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr const char* kCatalogPath = FLM_TEST_MODEL_LIST_PATH;
constexpr const char* kPhiTag = "phi4-mini-it:4b";
constexpr const char* kCoreTag = "phi4-mini-it-core:4b";

/// \brief every generation the build knows about, for the catalog sweep
const std::set<std::string> kAllPlatforms = {
    std::string(utils::platform_id(utils::npu_platform::aie2p)),
    std::string(utils::platform_id(utils::npu_platform::npu3))};

/// \brief open the shipped catalog as one machine and build read it
/// \param platform the generation the device reports
/// \param backends the kernel flows this build is to be taken as linking
model_list open_catalog(const std::string& platform,
                        std::vector<std::string> backends,
                        model_list::backend_provider_inventory_t providers = {}) {
    std::string path = kCatalogPath;
    std::string exe_dir = ".";
    return model_list(
        path, exe_dir, platform, std::move(backends), {}, {},
        std::move(providers));
}

/// \brief the catalog as a stock build on shipping silicon reads it
model_list open_stock() { return open_catalog("aie2p", {"flm"}); }

/// \brief the catalog as a corelib build on the next generation reads it
model_list open_core() { return open_catalog("npu3", {"flm", "core"}); }

void test_lfm3_dspark_shares_the_base_package() {
    auto models = open_stock();
    const std::string tag = "lfm3-dspark:1.7b";
    const std::string base = "lfm3:1.7b";
    const auto info = models.get_model_info(tag).second;
    TEST_REQUIRE(models.get_base_model(tag) == base);
    TEST_REQUIRE(models.get_load_path(tag) == models.get_model_path(base));
    TEST_REQUIRE(info.at("draft_model_path") == models.get_model_path(tag));
    TEST_REQUIRE(info.at("xclbin_folder") == "LFM3-1.7B-NPU2");
    TEST_REQUIRE(info.at("details").at("family") == "lfm3-dspark");
    TEST_REQUIRE(!models.get_base_model(base));
    TEST_REQUIRE(!open_core().is_model_supported(tag));
}

nlohmann::json read_json(const char* path) {
    std::ifstream stream(path);
    TEST_REQUIRE(stream.is_open());
    return nlohmann::json::parse(stream);
}

/// \brief write a catalog to a temp file and hand back its path
std::filesystem::path write_catalog(const char* name, const nlohmann::json& catalog) {
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream out(path);
    out << catalog.dump(2);
    return path;
}

/// \brief an overlay entry plus the download metadata every overlay must carry
nlohmann::json WithDownloadMetadata(nlohmann::json entry) {
    entry["url"] = "https://huggingface.co/FastFlowLM/Test-Model";
    entry["flm_min_version"] = "1.0.0";
    entry["files"] = {"config.json"};
    return entry;
}

void test_embedding_catalog() {
    auto entry = WithDownloadMetadata({{"name", "Embedding"}, {"model_kind", "embedding"},
        {"frontend_provider", "embedding-provider"}, {"supported_platforms", {"aie2p"}},
        {"details", {{"family", "embedding-family"}}}});
    auto path = write_catalog("embedding-overlay.json", {{"schema_version", 1},
        {"models", {{"embedding-test", {{"1", entry}}}}}});
    auto overlay = flm::catalog::load_model_catalog_overlay(path.string());
    std::string base = kCatalogPath, directory = ".";
    model_list models(base, directory, "aie2p", {"flm"}, {overlay}, {"embedding-family"});
    TEST_REQUIRE(models.is_model_supported("embedding-test:1"));
    TEST_REQUIRE(models.get_model_info("embedding-test:1").second.at("model_kind") == "embedding");
    model_list other(base, directory, "npu3", {"flm"}, {overlay}, {"embedding-family"});
    TEST_REQUIRE(!other.is_model_supported("embedding-test:1"));
    RequireThrows([&] { model_list missing(base, directory, "aie2p", {"flm"}, {overlay}, {}); });
    auto future = entry;
    future["model_kind"] = "future-kind";
    write_catalog("embedding-overlay.json", {{"schema_version", 1}, {"models", {
        {"embedding-test", {{"1", entry}, {"future", future}}},
        {"future-only", {{"1", future}}}}}});
    const auto filtered = flm::catalog::load_model_catalog_overlay(path.string());
    TEST_REQUIRE(filtered.document.at("models").size() == 1);
    TEST_REQUIRE(filtered.document.at("models").at("embedding-test").size() == 1);
    auto switched = entry;
    switched["preferred_source"] = {{"details", {{"family", "another-embedding"}}}};
    write_catalog("embedding-overlay.json", {{"schema_version", 1},
        {"models", {{"embedding-test", {{"1", switched}}}}}});
    RequireContains(RequireThrows([&] { flm::catalog::load_model_catalog_overlay(path.string()); }), "must preserve");
    const nlohmann::json record = {{"path", "config.json"}, {"size", 0}, {"sha256", std::string(64, 'a')}};
    const auto check_records = [&](const nlohmann::json& records, bool valid) {
        for (bool preferred : {false, true}) {
            auto candidate = entry;
            auto& target = preferred ? candidate["preferred_source"] : candidate;
            target["file_records"] = records;
            if (valid) flm::catalog::detail::validate_catalog_entry(
                preferred ? flm::catalog::detail::with_preferred_source(candidate) : candidate, "test:1");
            else RequireContains(RequireThrows([&] {
                flm::catalog::detail::validate_catalog_entry(
                    preferred ? flm::catalog::detail::with_preferred_source(candidate) : candidate, "test:1");
            }), "file_records");
        }
    };
    check_records(nlohmann::json::array({record}), true);
    for (const auto& hash : std::vector<nlohmann::json>{
             {{"oid", std::string(40, 'b')}}, {{"lfs", {{"oid", std::string(64, 'c')}}}}}) {
        auto alternate = record;
        alternate.erase("sha256");
        alternate.update(hash);
        check_records(nlohmann::json::array({alternate}), true);
    }
    for (const auto& patch : std::vector<nlohmann::json>{
             {{"path", nullptr}}, {{"path", 1}}, {{"path", "../config.json"}},
             {{"path", "other.json"}}, {{"size", nullptr}}, {{"size", -1}},
             {{"size", "1"}}, {{"sha256", nullptr}}, {{"sha256", ""}},
             {{"sha256", std::string(64, 'z')}}, {{"oid", 1}}, {{"lfs", nlohmann::json::array()}},
             {{"sha256", nullptr}, {"lfs", nlohmann::json::object()}},
             {{"sha256", nullptr}, {"lfs", {{"oid", 42}}}}}) {
        auto invalid = record;
        invalid.merge_patch(patch);
        check_records(nlohmann::json::array({invalid}), false);
    }
    check_records(nlohmann::json::array({record, record}), false);
    check_records(nlohmann::json::array({42}), false);
    // Embeddings and their preferred sources obey the shared catalog rules.
    for (const auto& patch : std::vector<nlohmann::json>{
             {{"frontend_provider", ""}},
             {{"file_records", nlohmann::json::array()}}, {{"files", {"../weights"}}},
             {{"name", "COM\xC2\xB9"}}, {{"files", {"a/LPT\xC2\xB2.bin"}}},
             {{"supported_platforms", nlohmann::json::array()}}, {{"url", nullptr}}}) {
        for (bool preferred : {false, true}) {
            auto candidate = entry;
            if (preferred) candidate["preferred_source"] = patch;
            else candidate.merge_patch(patch);
            write_catalog("embedding-overlay.json", {{"schema_version", 1},
                {"models", {{"embedding-test", {{"1", candidate}}}}}});
            RequireThrows([&] { flm::catalog::load_model_catalog_overlay(path.string()); });
        }
    }
    std::filesystem::remove(path);
}

void test_stock_build_offers_phi4_with_its_own_artifacts() {
    // The regression this design exists to prevent. A stock install has one
    // phi4 -- the FastFlowLM one -- and nothing about a corelib model may
    // prune it.
    auto models = open_stock();
    TEST_REQUIRE(models.is_model_supported(kPhiTag));
    TEST_REQUIRE(models.rectify_model_tag("phi4-mini-it") == kPhiTag);

    const auto [tag, info] = models.get_model_info(kPhiTag);
    TEST_REQUIRE(tag == kPhiTag);
    TEST_REQUIRE(info.at("name") == "Phi4-mini-Instruct-NPU2");
    TEST_REQUIRE(info.at("default_context_length") == 32768);
    TEST_REQUIRE(info.at("flm_min_version") == "0.9.25");
    TEST_REQUIRE(info.contains("ms_url"));
    TEST_REQUIRE(!info.contains("file_sources"));
    // The tag names no flow, so it is the FastFlowLM one.
    TEST_REQUIRE(info.at("backend") == "flm");
    // Bookkeeping never reaches the caller.
    TEST_REQUIRE(!info.contains("supported_backend"));

    TEST_REQUIRE(models.is_model_supported("llama3.2:1b"));
    // A build with no corelib kernels cannot offer a corelib model.
    TEST_REQUIRE(!models.is_model_supported(kCoreTag));
    TEST_REQUIRE(!models.is_model_supported("phi4-mini-it-core"));
}

void test_a_corelib_build_offers_the_corelib_phi4() {
    // The corelib entry is described by its own artifacts -- AMD's Q4_G128 GGUF, not
    // the NPU2/Q4NX package -- under its own tag, and it is offered by a build
    // that has corelib's kernels, on the silicon they were built for.
    auto corelib = open_core();
    TEST_REQUIRE(corelib.is_model_supported(kCoreTag));

    const auto [tag, info] = corelib.get_model_info(kCoreTag);
    TEST_REQUIRE(tag == kCoreTag);
    TEST_REQUIRE(corelib.rectify_model_tag("phi4-mini-it-core") == kCoreTag);
    TEST_REQUIRE(info.at("name") == "phi4-mini-it-core");
    TEST_REQUIRE(info.at("default_context_length") == 131072);
    TEST_REQUIRE(info.at("flm_min_version") == "1.0.3");
    TEST_REQUIRE(info.at("files").size() == 4);
    TEST_REQUIRE(info.at("file_sources").size() == 3);
    // Its own package, pulled from its own upstream: no ModelScope mirror, and
    // the tag is the model_info.json key, so nothing has to redirect it.
    TEST_REQUIRE(!info.contains("ms_url"));
    TEST_REQUIRE(!info.contains("model_info_key"));
    // Same engine family, other kernels.
    TEST_REQUIRE(info.at("details").at("family") == "phi4");
    TEST_REQUIRE(info.at("details").at("parameter_size") == "4B");
    TEST_REQUIRE(info.at("backend") == "core");
    TEST_REQUIRE(!info.contains("supported_platforms"));

    // Having the kernels is not having the silicon. On aie2p the entry names
    // another generation, so it is gone -- linking corelib does not make a
    // corelib model appear on a machine that cannot run it -- while the
    // FastFlowLM entries beside it are untouched.
    auto corelib_on_aie2p = open_catalog("aie2p", {"flm", "core"});
    TEST_REQUIRE(!corelib_on_aie2p.is_model_supported(kCoreTag));
    TEST_REQUIRE(corelib_on_aie2p.is_model_supported(kPhiTag));
    TEST_REQUIRE(corelib_on_aie2p.get_model_info(kPhiTag).second.at("backend") == "flm");
}

// A tag of a family with an aie4 engine built from flm-dev-kit (the family
// alias, e.g. "qwen3.5", is a tag too).
static bool is_ported_npu3_tag(const std::string& tag) {
    for (const std::string family : {"qwen3.5", "qwen3.6-moe"}) {
        if (tag == family || tag.rfind(family + ":", 0) == 0) {
            return true;
        }
    }
    return false;
}

void test_npu3_offers_only_ported_flm_families() {
    // A build with only the FastFlowLM kernels, on npu3 silicon. Every
    // aie2p-only entry is pruned by the generation and the -core entries by
    // the kernels they would need; what is left is the FastFlowLM families
    // that have an aie4 engine built from flm-dev-kit: Qwen3.5 2B and 4B,
    // Qwen3.6-35B-A3B.
    auto next = open_catalog("npu3", {"flm"});
    for (const auto& tag : next.all_tags) {
        TEST_REQUIRE(is_ported_npu3_tag(tag));
    }
    TEST_REQUIRE(next.is_model_supported("qwen3.5:2b"));
    TEST_REQUIRE(next.is_model_supported("qwen3.5:4b"));
    TEST_REQUIRE(next.is_model_supported("qwen3.6-moe:35b-a3b"));
    TEST_REQUIRE(!next.is_model_supported("qwen3.5:9b"));
    TEST_REQUIRE(!next.is_model_supported("minicpm-v-4.7:1b"));
    TEST_REQUIRE(!next.is_model_supported(kPhiTag));
    TEST_REQUIRE(!next.is_model_supported(kCoreTag));
    TEST_REQUIRE(!next.is_model_supported("qwen3.5-core:4b"));
    TEST_REQUIRE(!next.is_model_supported("qwen3.6-moe-core:35b-a3b"));
    TEST_REQUIRE(!next.is_model_supported("llama3.2:1b"));
    // Asking anyway falls back to a model that is offered, as on any
    // non-empty catalog, never to the pruned one.
    TEST_REQUIRE(is_ported_npu3_tag(next.get_model_info(kPhiTag).first));

    // npu3 weights are their own revision, in their own folder; aie2p keeps its own
    const auto next_info = next.get_model_info("qwen3.5:4b").second;
    TEST_REQUIRE(next_info.at("name") == "Qwen3.5-4B-NPU3");
    TEST_REQUIRE(next_info.at("model_info_key") == "qwen3.5:4b-npu3");
    TEST_REQUIRE(!next_info.contains("platform_sources"));
    const auto stock_info = open_catalog("aie2p", {"flm"}).get_model_info("qwen3.5:4b").second;
    TEST_REQUIRE(stock_info.at("name") == "Qwen3.5-4B-NPU2");
    TEST_REQUIRE(!stock_info.contains("platform_sources"));
    const auto moe_info = next.get_model_info("qwen3.6-moe:35b-a3b").second;
    TEST_REQUIRE(moe_info.at("name") == "Qwen3.6-35B-A3B-NPU3");
    TEST_REQUIRE(moe_info.at("model_info_key") == "qwen3.6-moe:35b-a3b-npu3");
    TEST_REQUIRE(moe_info.at("url").get<std::string>().find("Qwen3.6-35B-A3B-NPU3/resolve/main") != std::string::npos);
    // Its own ModelScope mirror too, like the aie2p entry's.
    TEST_REQUIRE(moe_info.at("ms_url") == "https://modelscope.cn/models/amd/Qwen3.6-35B-A3B-NPU3");
    TEST_REQUIRE(!moe_info.contains("platform_sources"));
    const auto stock_moe_info = open_catalog("aie2p", {"flm"}).get_model_info("qwen3.6-moe:35b-a3b").second;
    TEST_REQUIRE(stock_moe_info.at("name") == "Qwen3.6-35B-A3B-NPU2");
    TEST_REQUIRE(stock_moe_info.contains("ms_url"));

    // With corelib linked too, npu3 has two Qwen3.5 implementations: the
    // FastFlowLM one and the corelib one, each under its own tag.
    auto both = open_core();
    TEST_REQUIRE(both.get_model_info("qwen3.5:4b").second.at("backend") == "flm");
    TEST_REQUIRE(both.get_model_info("qwen3.5-core:4b").second.at("backend") == "core");
    TEST_REQUIRE(both.get_model_info("qwen3.6-moe:35b-a3b").second.at("backend") == "flm");
    TEST_REQUIRE(both.get_model_info("qwen3.6-moe-core:35b-a3b").second.at("backend") == "core");
}

void test_the_tag_name_decides_the_backend() {
    // The rule, on a catalog small enough to see: a family ending in "-core" is
    // corelib's, anything else is the FastFlowLM kernels'. Nothing else in the
    // entry is consulted, which is why the two never contend for a tag.
    const auto path = write_catalog(
        "flm_backend_model_list.json",
        {{"model_path", "models"},
         {"models",
          {{"demo", {{"1b", {{"name", "Demo"}}}}},
           {"demo-core", {{"1b", {{"name", "Demo-core"}}}}}}}});
    std::string list_path = path.string();
    std::string exe_dir = ".";

    // Neither entry says anything about silicon, so only the kernels decide:
    // without the corelib ones the core tag is not a model this binary can run,
    // and the entries beside it are untouched.
    model_list stock(list_path, exe_dir, "aie2p", {"flm"});
    TEST_REQUIRE(stock.is_model_supported("demo:1b"));
    TEST_REQUIRE(!stock.is_model_supported("demo-core:1b"));
    TEST_REQUIRE(stock.get_model_info("demo:1b").second.at("backend") == "flm");
    // Both lookups used to dereference the pruned entry. A pruned family keeps
    // its own name rather than resolving to a size, and an unknown tag comes
    // back as something the caller can safely report on.
    TEST_REQUIRE(stock.rectify_model_tag("demo-core") == "demo-core");
    TEST_REQUIRE(stock.rectify_model_tag("demo") == "demo:1b");
    const auto [missing_tag, missing_info] = stock.get_model_info("bogus:9b");
    TEST_REQUIRE(stock.is_model_supported(missing_tag));
    TEST_REQUIRE(missing_info.contains("name"));

    model_list corelib(list_path, exe_dir, "aie2p", {"flm", "core"});
    TEST_REQUIRE(corelib.is_model_supported("demo:1b"));
    TEST_REQUIRE(corelib.is_model_supported("demo-core:1b"));
    TEST_REQUIRE(corelib.get_model_info("demo-core:1b").second.at("backend") == "core");
    TEST_REQUIRE(corelib.get_model_info("demo:1b").second.at("backend") == "flm");

    std::filesystem::remove(path);
}

void test_the_oga_hipep_suffix_names_its_backend() {
    const auto path = write_catalog(
        "flm_oga_hipep_model_list.json",
        {{"model_path", "models"},
         {"models",
          {{"demo", {{"1b", {{"name", "Demo"}}}}},
           {"demo-core", {{"1b", {{"name", "Demo-core"}}}}},
           {"demo-oga-hipep", {{"1b", {{"name", "Demo-oga-hipep"}}}}}}}});
    std::string list_path = path.string();
    std::string exe_dir = ".";

    model_list stock(list_path, exe_dir, "aie2p", {"flm"});
    TEST_REQUIRE(!stock.is_model_supported("demo-oga-hipep:1b"));

    model_list gpu(list_path, exe_dir, "aie2p", {"flm", "oga-hipep"});
    TEST_REQUIRE(gpu.is_model_supported("demo-oga-hipep:1b"));
    TEST_REQUIRE(!gpu.is_model_supported("demo-core:1b"));
    TEST_REQUIRE(gpu.get_model_info("demo-oga-hipep:1b").second.at("backend") == "oga-hipep");
    TEST_REQUIRE(gpu.get_model_info("demo:1b").second.at("backend") == "flm");

    model_list both(list_path, exe_dir, "npu3", {"core", "flm", "oga-hipep"});
    TEST_REQUIRE(both.get_model_info("demo-core:1b").second.at("backend") == "core");
    TEST_REQUIRE(both.get_model_info("demo-oga-hipep:1b").second.at("backend") == "oga-hipep");
    const auto listing = both.get_all_models_openai();
    const std::map<std::string, std::pair<std::string, std::string>> expected = {
        {"demo:1b", {"flm", "npu"}}, {"demo-core:1b", {"core", "npu"}},
        {"demo-oga-hipep:1b", {"oga-hipep", "gpu"}},
    };
    TEST_REQUIRE(listing.at("data").size() == expected.size());
    for (const auto& entry : listing.at("data")) {
        const auto& [backend, device] = expected.at(entry.at("id").get<std::string>());
        TEST_REQUIRE(entry.at("owned_by") == "FastFlowLM");
        TEST_REQUIRE(entry.value("backend", "") == backend);
        TEST_REQUIRE(entry.value("device", "") == device);
    }

    std::filesystem::remove(path);
}

void test_startup_only_opens_a_required_npu() {
    using flm::backend::BackendTraits;
    using flm::backend::prepare_backend_device;
    const BackendTraits flm;
    const BackendTraits core{.needs_npu_xclbin = false};
    const BackendTraits oga{.needs_npu_xclbin = false, .needs_npu_device = false};
    int device = 0;
    for (auto* available : {static_cast<int*>(nullptr), &device}) {
        int opens = 0;
        const auto open = [&] {
            ++opens;
            return available;
        };
        TEST_REQUIRE(prepare_backend_device(oga, open) == nullptr);
        TEST_REQUIRE(opens == 0);
        for (const auto* traits : {&flm, &core}) {
            if (available) {
                TEST_REQUIRE(prepare_backend_device(*traits, open) == &device);
            } else {
                RequireContains(RequireThrows([&] { prepare_backend_device(*traits, open); }),
                                "No NPU device available");
            }
        }
        TEST_REQUIRE(opens == 2);
    }
}

void test_an_entry_is_pruned_by_the_silicon_it_names() {
    // The other axis, on its own: same build, same kernels, different machine.
    const auto path = write_catalog(
        "flm_platform_model_list.json",
        {{"model_path", "models"},
         {"models",
          {{"shipping",
            {{"1b", {{"name", "Shipping"}, {"supported_platforms", {"aie2p"}}}}}},
           {"next",
            {{"1b", {{"name", "Next"}, {"supported_platforms", {"npu3"}}}}}},
           {"either",
            {{"1b",
              {{"name", "Either"},
               {"supported_platforms", {"aie2p", "npu3"}}}}}},
           // npu3's name before the rename, in a catalog written then
           {"legacy",
            {{"1b",
              {{"name", "Legacy"},
               {"supported_platforms", {"dev04"}},
               {"platform_sources", {{"dev04", {{"name", "Legacy-npu3"}}}}}}}}}}}});
    std::string list_path = path.string();
    std::string exe_dir = ".";

    model_list aie2p(list_path, exe_dir, "aie2p", {"flm"});
    TEST_REQUIRE(aie2p.is_model_supported("shipping:1b"));
    TEST_REQUIRE(aie2p.is_model_supported("either:1b"));
    TEST_REQUIRE(!aie2p.is_model_supported("next:1b"));
    // The key is bookkeeping: once the entry is kept, the generation is
    // settled and nothing downstream has to know it was ever asked.
    TEST_REQUIRE(!aie2p.get_model_info("shipping:1b").second.contains("supported_platforms"));

    model_list npu3(list_path, exe_dir, "npu3", {"flm"});
    TEST_REQUIRE(!npu3.is_model_supported("shipping:1b"));
    TEST_REQUIRE(npu3.is_model_supported("either:1b"));
    TEST_REQUIRE(npu3.is_model_supported("next:1b"));
    TEST_REQUIRE(npu3.is_model_supported("legacy:1b"));
    TEST_REQUIRE(npu3.get_model_info("legacy:1b").second.at("name") == "Legacy-npu3");
    TEST_REQUIRE(!aie2p.is_model_supported("legacy:1b"));
    // catalogs written before the rename name npu3 "dev04"
    model_list legacy_id(list_path, exe_dir, "dev04", {"flm"});
    TEST_REQUIRE(legacy_id.is_model_supported("next:1b"));

    std::filesystem::remove(path);
}

void test_missing_key_means_every_generation() {
    // Silence is the historical default, on both axes: an entry that names no
    // silicon runs on all of it, and a tag that does not say "-core" runs on the
    // FastFlowLM kernels, which every family registers in every build. The
    // shipped catalog still spells the platform out -- this is about catalogs
    // older than the key, and about hand-made development trees.
    const auto path = write_catalog(
        "flm_legacy_model_list.json",
        {{"model_path", "models"},
         {"models", {{"legacy", {{"1b", {{"name", "Legacy"}}}}}}}});
    std::string list_path = path.string();
    std::string exe_dir = ".";

    for (const char* platform : {"aie2p", "npu3"}) {
        model_list models(list_path, exe_dir, platform, {"flm"});
        TEST_REQUIRE(models.is_model_supported("legacy:1b"));
        TEST_REQUIRE(models.get_model_info("legacy:1b").second.at("backend") == "flm");
    }

    std::filesystem::remove(path);
}

void test_extension_catalogs_merge_without_overrides() {
    const auto base = write_catalog(
        "flm_extension_base_catalog.json",
        {{"model_path", "models"},
         {"models",
          {{"base",
            {{"1b",
              {{"name", "Base"},
               {"details", {{"family", "base-frontend"}}}}}}}}}});
    std::string base_path = base.string();
    std::string exe_dir = ".";
    model_list models(
        base_path, exe_dir, "aie2p", {"flm"},
        {flm::catalog::load_model_catalog_overlay(
            FLM_TEST_VALID_CATALOG_OVERLAY)},
        {"base-frontend", "demo-frontend"},
        {{"base-frontend", {{"flm", {"builtin"}}}},
         {"demo-frontend", {{"flm", {"demo-provider"}}}}});
    TEST_REQUIRE(models.is_model_supported("base:1b"));
    TEST_REQUIRE(models.is_model_supported("extension-demo:1b"));
    TEST_REQUIRE(
        models.get_model_info("extension-demo:1b")
            .second.at("details").at("family") == "demo-frontend");
    TEST_REQUIRE(
        models.get_model_info("extension-demo:1b")
            .second.at("backend_provider") == "demo-provider");

    const auto duplicate = write_catalog(
        "flm_extension_duplicate_catalog.json",
        {{"schema_version", 1},
         {"models",
          {{"base",
            {{"1b",
              WithDownloadMetadata({{"name", "Replacement"},
               {"backend", "flm"},
               {"backend_provider", "builtin"},
               {"default_context_length", 4096},
               {"max_prefill_len", 512},
               {"details", {{"family", "base-frontend"}}}})}}}}}});
    RequireContains(
        RequireThrows([&] {
            model_list duplicate_models(
                base_path, exe_dir, "aie2p", {"flm"},
                {flm::catalog::load_model_catalog_overlay(
                    duplicate.string())},
                {"base-frontend"},
                {{"base-frontend", {{"flm", {"builtin"}}}}});
        }),
        "duplicates model tag 'base:1b'");

    const auto redirect = write_catalog(
        "flm_extension_redirect_alias_catalog.json",
        {{"schema_version", 1},
         {"models",
          {{"base",
            {{"0b",
              WithDownloadMetadata({{"name", "Alias redirect"},
               {"backend", "flm"},
               {"backend_provider", "builtin"},
               {"default_context_length", 4096},
               {"max_prefill_len", 512},
               {"details", {{"family", "base-frontend"}}}})}}}}}});
    RequireContains(
        RequireThrows([&] {
            model_list redirect_models(
                base_path, exe_dir, "aie2p", {"flm"},
                {flm::catalog::load_model_catalog_overlay(
                    redirect.string())},
                {"base-frontend"},
                {{"base-frontend", {{"flm", {"builtin"}}}}});
        }),
        "changes existing bare model tag 'base' from 'base:1b' to 'base:0b'");

    const auto later_size = write_catalog(
        "flm_extension_later_size_catalog.json",
        {{"schema_version", 1},
         {"models",
          {{"base",
            {{"2b",
              WithDownloadMetadata({{"name", "Additional size"},
               {"backend", "flm"},
               {"backend_provider", "builtin"},
               {"default_context_length", 4096},
               {"max_prefill_len", 512},
               {"details", {{"family", "base-frontend"}}}})}}}}}});
    model_list extended_models(
        base_path, exe_dir, "aie2p", {"flm"},
        {flm::catalog::load_model_catalog_overlay(
            later_size.string())},
        {"base-frontend"},
        {{"base-frontend", {{"flm", {"builtin"}}}}});
    TEST_REQUIRE(extended_models.is_model_supported("base:2b"));
    TEST_REQUIRE(extended_models.rectify_model_tag("base") == "base:1b");

    const auto unknown = write_catalog(
        "flm_extension_unknown_catalog.json",
        {{"schema_version", 1},
         {"models",
          {{"unknown",
            {{"1b",
              WithDownloadMetadata({{"name", "Unknown"},
               {"backend", "flm"},
               {"backend_provider", "builtin"},
               {"default_context_length", 4096},
               {"max_prefill_len", 512},
               {"details", {{"family", "missing-frontend"}}}})}}}}}});
    RequireContains(
        RequireThrows([&] {
            model_list unknown_models(
                base_path, exe_dir, "aie2p", {"flm"},
                {flm::catalog::load_model_catalog_overlay(
                    unknown.string())},
                {"base-frontend"});
        }),
        "unregistered frontend family 'missing-frontend'");

    const auto unknown_provider = write_catalog(
        "flm_extension_unknown_provider_catalog.json",
        {{"schema_version", 1},
         {"models",
          {{"provider-test",
            {{"1b",
              WithDownloadMetadata({{"name", "Unknown provider"},
               {"backend", "flm"},
               {"backend_provider", "missing-provider"},
               {"default_context_length", 4096},
               {"max_prefill_len", 512},
               {"details", {{"family", "base-frontend"}}}})}}}}}});
    RequireContains(
        RequireThrows([&] {
            model_list unknown_provider_models(
                base_path, exe_dir, "aie2p", {"flm"},
                {flm::catalog::load_model_catalog_overlay(
                    unknown_provider.string())},
                {"base-frontend"},
                {{"base-frontend", {{"flm", {"builtin"}}}}});
        }),
        "base-frontend/flm/missing-provider");

    RequireContains(
        RequireThrows([&] {
            model_list invalid_schema_models(
                base_path, exe_dir, "aie2p", {"flm"},
                {flm::catalog::load_model_catalog_overlay(
                    FLM_TEST_INVALID_CATALOG_OVERLAY)},
                {"base-frontend"});
        }),
        "must use schema_version 1");

    const auto schema = read_json(FLM_TEST_CATALOG_OVERLAY_SCHEMA);
    TEST_REQUIRE(
        schema.at("$id") ==
        "https://github.com/ROCm/FastFlowLM/schemas/"
        "model-catalog-overlay-v1.schema.json");
    TEST_REQUIRE(schema.at("properties")
                     .at("schema_version")
                     .at("const") == 1);
    TEST_REQUIRE(schema.at("type") == "object");
    TEST_REQUIRE(schema.at("additionalProperties") == false);
    TEST_REQUIRE(
        schema.at("required") ==
        nlohmann::json::array({"schema_version", "models"}));
    const auto& model_entry = schema.at("$defs").at("modelEntry");
    TEST_REQUIRE(
        model_entry.at("required") ==
        nlohmann::json::array(
            {"name", "details", "url", "flm_min_version", "files"}));
    TEST_REQUIRE(
        model_entry.at("properties")
            .at("details")
            .at("required") ==
        nlohmann::json::array({"family"}));

    std::filesystem::remove(base);
    std::filesystem::remove(duplicate);
    std::filesystem::remove(redirect);
    std::filesystem::remove(later_size);
    std::filesystem::remove(unknown);
    std::filesystem::remove(unknown_provider);
}

void test_extension_overlay_requires_explicit_backend_provider() {
    const auto base = write_catalog(
        "flm_direct_builtin_model_list.json",
        {{"model_path", "models"},
         {"models",
          {{"base-model",
            {{"1b",
              {{"name", "Base model"},
               {"details", {{"family", "base-frontend"}}}}}}}}}});
    const auto overlay = write_catalog(
        "flm_direct_builtin_overlay.json",
        {{"schema_version", 1},
         {"models",
          {{"direct-model",
            {{"1b",
              {{"name", "Direct built-in model"},
               {"details", {{"family", "direct-frontend"}}}}}}}}}});
    std::string catalog_path = base.string();
    std::string exe_dir = ".";
    RequireContains(
        RequireThrows([&] {
            model_list models(
                catalog_path, exe_dir, "aie2p", {"flm"},
                {flm::catalog::load_model_catalog_overlay(
                    overlay.string())},
                {"base-frontend", "direct-frontend"},
                {{"base-frontend", {{"flm", {"builtin"}}}}});
        }),
        "backend_provider");
    std::filesystem::remove(base);
    std::filesystem::remove(overlay);
}

void test_overlay_keeps_builtin_bare_tag_after_platform_filter() {
    // Validation sees base:1b first and accepts base:2b as a later size, but
    // npu3 filters base:1b out; the bare tag must still reach base:3b.
    const auto base = write_catalog(
        "flm_filtered_alias_base_catalog.json",
        {{"model_path", "models"},
         {"models",
          {{"base",
            {{"1b",
              {{"name", "Base 1B"},
               {"supported_platforms", {"aie2p"}},
               {"details", {{"family", "base-frontend"}}}}},
             {"3b",
              {{"name", "Base 3B"},
               {"supported_platforms", {"npu3"}},
               {"details", {{"family", "base-frontend"}}}}}}}}}});
    const auto overlay = write_catalog(
        "flm_filtered_alias_overlay.json",
        {{"schema_version", 1},
         {"models",
          {{"base",
            {{"2b",
              WithDownloadMetadata(
                  {{"name", "Extension 2B"},
                   {"supported_platforms", {"npu3"}},
                   {"backend", "flm"},
                   {"backend_provider", "builtin"},
                   {"default_context_length", 4096},
                   {"max_prefill_len", 512},
                   {"details", {{"family", "base-frontend"}}}})}}}}}});
    std::string base_path = base.string();
    std::string exe_dir = ".";
    model_list models(
        base_path, exe_dir, "npu3", {"flm"},
        {flm::catalog::load_model_catalog_overlay(overlay.string())},
        {"base-frontend"},
        {{"base-frontend", {{"flm", {"builtin"}}}}});
    TEST_REQUIRE(!models.is_model_supported("base:1b"));
    TEST_REQUIRE(models.is_model_supported("base:2b"));
    TEST_REQUIRE(models.rectify_model_tag("base") == "base:3b");
    std::filesystem::remove(base);
    std::filesystem::remove(overlay);
}

void test_overlay_requires_download_metadata() {
    // flm pull reads these for every catalog entry, so an overlay missing one
    // must fail at load time instead of crashing the downloader later.
    const nlohmann::json complete = WithDownloadMetadata(
        {{"name", "Download model"},
         {"backend", "flm"},
         {"backend_provider", "external"},
         {"default_context_length", 4096},
         {"max_prefill_len", 512},
         {"details", {{"family", "download"}}}});
    for (const auto& [field, invalid] :
         std::vector<std::pair<std::string, nlohmann::json>>{
             {"url", nullptr},
             {"flm_min_version", nullptr},
             {"flm_min_version", ""},
             {"files", nullptr},
             {"files", nlohmann::json::array()},
             {"files", nlohmann::json::array({""})}}) {
        nlohmann::json entry = complete;
        if (invalid.is_null()) {
            entry.erase(field);
        } else {
            entry[field] = invalid;
        }
        const auto overlay = write_catalog(
            "flm_overlay_without_download_metadata.json",
            {{"schema_version", 1},
             {"models", {{"download-model", {{"1b", entry}}}}}});
        RequireContains(
            RequireThrows([&] {
                (void)flm::catalog::load_model_catalog_overlay(
                    overlay.string());
            }),
            field);
        std::filesystem::remove(overlay);
    }
}

void test_multimodal_overlay_allows_implicit_frontend_provider() {
    const auto overlay = write_catalog(
        "flm_multimodal_overlay_without_frontend.json",
        {{"schema_version", 1},
         {"models",
          {{"multimodal-model",
            {{"1b",
              WithDownloadMetadata({{"name", "Multimodal model"},
               {"backend", "flm"},
               {"backend_provider", "external"},
               {"default_context_length", 4096},
               {"max_prefill_len", 512},
               {"vlm", true},
               {"details", {{"family", "multimodal"}}}})}}}}}});
    const auto catalog = flm::catalog::load_model_catalog_overlay(overlay.string());
    TEST_REQUIRE(!catalog.document["models"]["multimodal-model"]["1b"].contains("frontend_provider"));
    std::filesystem::remove(overlay);
}

void test_overlay_paths_stay_inside_the_model_folder() {
    // flm pull writes, and flm remove deletes, under <model root>/<name>/<file>.
    const nlohmann::json complete = WithDownloadMetadata(
        {{"name", "Path model"},
         {"backend", "flm"},
         {"backend_provider", "external"},
         {"default_context_length", 4096},
         {"max_prefill_len", 512},
         {"details", {{"family", "path"}}}});
    const auto load = [](const nlohmann::json& entry) {
        const auto overlay = write_catalog(
            "flm_overlay_paths.json",
            {{"schema_version", 1},
             {"models", {{"path-model", {{"1b", entry}}}}}});
        const auto remove = [&] { std::filesystem::remove(overlay); };
        try {
            (void)flm::catalog::load_model_catalog_overlay(overlay.string());
        } catch (...) {
            remove();
            throw;
        }
        remove();
    };

    nlohmann::json nested = complete;
    nested["files"] = {"config.json", "decoder/model.onnx"};
    nested["xclbin_folder"] = "Path-Model-Kernels";
    load(nested);

    // COM with a superscript 4 is not reserved; Windows reserves only the
    // superscripts 1 to 3.
    for (const std::string name :
         {"CONSOLE", "COM10", "LPT0", "Model.v2", "COM\xE2\x81\xB4"}) {
        nlohmann::json entry = complete;
        entry["name"] = name;
        load(entry);
    }

    // Windows opens "Model." and "Model " as "Model", and CON, NUL.txt,
    // com1 or COM with a superscript 1 as devices.
    for (const std::string name :
         {"..", ".", "a/b", "a\\b", "C:", "C:model", "/root", "\\\\server",
          "Model.", "Model ", "CON", "nul.txt", "Com1", "LPT9.bin", "AUX .x",
          "COM\xC2\xB9", "com\xC2\xB2", "LPT\xC2\xB3.bin"}) {
        nlohmann::json entry = complete;
        entry["name"] = name;
        RequireContains(RequireThrows([&] { load(entry); }), "'name'");
    }
    for (const std::string file :
         {"../x", "/x", "a/../b", "./a", "a//b", "a/", "a\\b", "C:\\x",
          "C:x", "config.json.", "a /x", "a/CON", "prn.json",
          "a/COM\xC2\xB3", "lpt\xC2\xB9.json", "LPT\xC2\xB2/x"}) {
        nlohmann::json entry = complete;
        entry["files"] = {"config.json", file};
        RequireContains(RequireThrows([&] { load(entry); }), "files");
    }
    {
        nlohmann::json entry = complete;
        entry["xclbin_folder"] = "..";
        RequireContains(RequireThrows([&] { load(entry); }), "xclbin_folder");
    }
    {
        nlohmann::json entry = complete;
        entry["file_sources"] = {{"../tokenizer.json", {{"url", "x"}}}};
        RequireContains(RequireThrows([&] { load(entry); }), "file_sources");
    }
    {
        nlohmann::json entry = complete;
        entry["preferred_source"] = {{"name", "../Other"}};
        RequireContains(RequireThrows([&] { load(entry); }), "'name'");
        entry["preferred_source"] = {{"files", {"../x"}}};
        RequireContains(RequireThrows([&] { load(entry); }), "files");
    }

    // flm pull and flm run use the entry preferred_source merge-patches in,
    // so every field it sets is checked as the entry's own would be.
    for (const auto& [preferred, field] :
         std::vector<std::pair<nlohmann::json, std::string>>{
             {{{"xclbin_folder", ".."}}, "xclbin_folder"},
             {{{"file_sources", {{"../tokenizer.json", {{"url", "x"}}}}}},
              "file_sources"},
             {{{"files", nullptr}}, "files"},
             {{{"url", ""}}, "url"},
             {{{"backend_provider", ""}}, "backend_provider"},
             {{{"frontend_provider", ""}}, "frontend_provider"},
             {{{"tools", "yes"}}, "tools"},
             {{{"preferred_source", nlohmann::json::object()}},
              "preferred_source"}}) {
        nlohmann::json entry = complete;
        entry["preferred_source"] = preferred;
        RequireContains(RequireThrows([&] { load(entry); }), field);
    }
    {
        nlohmann::json entry = complete;
        entry["preferred_source"] = {
            {"url", "https://example.com/amd"},
            {"files", {"config.json", "amd/model.onnx"}},
            {"details", {{"quantization_level", "Q4"}}}};
        load(entry);
    }
}

void test_overlay_cannot_reuse_another_catalogs_folder() {
    // flm remove deletes the entry's whole folder, so an extension entry that
    // reused a built-in folder would delete the built-in model's weights.
    const auto base = write_catalog(
        "flm_folder_base_catalog.json",
        {{"model_path", "models"},
         {"models",
          {{"base",
            {{"1b",
              {{"name", "Base-Model-NPU2"},
               {"details", {{"family", "base-frontend"}}}}}}}}}});
    const auto entry = [](const char* name) {
        return WithDownloadMetadata({{"name", name},
                                     {"backend", "flm"},
                                     {"backend_provider", "demo-provider"},
                                     {"default_context_length", 4096},
                                     {"max_prefill_len", 512},
                                     {"details", {{"family", "demo-frontend"}}}});
    };
    std::string base_path = base.string();
    std::string exe_dir = ".";
    const model_list::backend_provider_inventory_t providers = {
        {"base-frontend", {{"flm", {"builtin"}}}},
        {"demo-frontend", {{"flm", {"demo-provider"}}}}};
    const auto open = [&](const std::filesystem::path& overlay) {
        model_list models(
            base_path, exe_dir, "aie2p", {"flm"},
            {flm::catalog::load_model_catalog_overlay(overlay.string())},
            {"base-frontend", "demo-frontend"}, providers);
        return models.is_model_supported("demo:1b");
    };

    for (const char* name : {"Base-Model-NPU2", "base-model-npu2"}) {
        const auto overlay = write_catalog(
            "flm_folder_reuse_overlay.json",
            {{"schema_version", 1},
             {"models", {{"demo", {{"1b", entry(name)}}}}}});
        RequireContains(RequireThrows([&] { (void)open(overlay); }),
                        "uses model folder");
        std::filesystem::remove(overlay);
    }

    // Two sizes of one extension may share a folder, as built-in tags do.
    const auto shared = write_catalog(
        "flm_folder_shared_overlay.json",
        {{"schema_version", 1},
         {"models",
          {{"demo",
            {{"1b", entry("Demo-Model-NPU2")},
             {"2b", entry("Demo-Model-NPU2")}}}}}});
    TEST_REQUIRE(open(shared));
    std::filesystem::remove(shared);

    auto preferred = entry("Demo-Model-NPU2");
    preferred["preferred_source"] = {{"name", "base-model-npu2"}};
    const auto preferred_reuse = write_catalog(
        "flm_folder_preferred_reuse_overlay.json",
        {{"schema_version", 1}, {"models", {{"demo", {{"1b", preferred}}}}}});
    RequireContains(RequireThrows([&] { (void)open(preferred_reuse); }),
                    "uses model folder");
    std::filesystem::remove(preferred_reuse);
    std::filesystem::remove(base);
}

void test_overlay_preferred_source_selects_available_providers() {
    // A preferred_source may not switch to a backend provider or frontend
    // family the loaded extensions do not offer.
    const auto base = write_catalog(
        "flm_preferred_provider_base_catalog.json",
        {{"model_path", "models"},
         {"models",
          {{"base",
            {{"1b",
              {{"name", "Base-Model-NPU2"},
               {"details", {{"family", "base-frontend"}}}}}}}}}});
    std::string base_path = base.string();
    std::string exe_dir = ".";
    const model_list::backend_provider_inventory_t providers = {
        {"base-frontend", {{"flm", {"builtin"}}}},
        {"demo-frontend", {{"flm", {"demo-provider"}}}}};
    for (const auto& [preferred, message] :
         std::vector<std::pair<nlohmann::json, std::string>>{
             {nlohmann::json::object(), ""},
             {{{"backend_provider", "other-provider"}},
              "unavailable backend provider"},
             {{{"backend", "core"}}, "unavailable backend provider"},
             {{{"details", {{"family", "missing-frontend"}}}},
              "preferred_source must preserve"}}) {
        auto demo = WithDownloadMetadata(
            {{"name", "Demo-Model-NPU2"},
             {"backend", "flm"},
             {"backend_provider", "demo-provider"},
             {"default_context_length", 4096},
             {"max_prefill_len", 512},
             {"details", {{"family", "demo-frontend"}}},
             {"preferred_source", preferred}});
        const auto overlay = write_catalog(
            "flm_preferred_provider_overlay.json",
            {{"schema_version", 1}, {"models", {{"demo", {{"1b", demo}}}}}});
        const auto open = [&] {
            model_list models(
                base_path, exe_dir, "aie2p", {"flm", "core"},
                {flm::catalog::load_model_catalog_overlay(overlay.string())},
                {"base-frontend", "demo-frontend"}, providers);
            return models.is_model_supported("demo:1b");
        };
        if (message.empty()) {
            TEST_REQUIRE(open());
        } else {
            RequireContains(RequireThrows(open), message);
        }
        std::filesystem::remove(overlay);
    }
    std::filesystem::remove(base);
}

void test_provider_inventory_preserves_all_implicit_builtin_models() {
    const model_list::backend_provider_inventory_t incomplete_inventory = {
        {"phi4", {{"flm", {"builtin"}}}}};

    for (const auto& [platform, backends] :
         std::vector<std::pair<std::string, std::vector<std::string>>>{
             {"aie2p", {"flm"}},
             {"npu3", {"flm", "core"}}}) {
        const auto baseline = open_catalog(platform, backends);
        const auto with_inventory =
            open_catalog(platform, backends, incomplete_inventory);
        TEST_REQUIRE(with_inventory.all_tags == baseline.all_tags);
    }
}

void test_platform_helpers() {
    TEST_REQUIRE(utils::parse_platform("aie2p") == utils::npu_platform::aie2p);
    TEST_REQUIRE(utils::parse_platform("npu3") == utils::npu_platform::npu3);
    // npu3's name before the rename (older catalogs and overlays)
    TEST_REQUIRE(utils::parse_platform("dev04") == utils::npu_platform::npu3);
    TEST_REQUIRE(utils::canonical_platform_id("dev04") == "npu3");
    TEST_REQUIRE(utils::canonical_platform_id("aie2p") == "aie2p");
    TEST_REQUIRE(!utils::parse_platform("not-a-platform").has_value());
    TEST_REQUIRE(!utils::parse_platform("stx").has_value());
    TEST_REQUIRE(utils::parse_platform(utils::platform_id(utils::npu_platform::npu3)) ==
                 utils::npu_platform::npu3);
    TEST_REQUIRE(utils::default_npu_platform() == utils::npu_platform::aie2p);

    // an XRT build without corelib reads the device name: Strix and Krackan
    // names are aie2p, an unknown name (or none) names no generation
    TEST_REQUIRE(utils::platform_from_device_name("NPU Strix") == utils::npu_platform::aie2p);
    TEST_REQUIRE(utils::platform_from_device_name("NPU Strix Halo") == utils::npu_platform::aie2p);
    TEST_REQUIRE(utils::platform_from_device_name("NPU Krackan") == utils::npu_platform::aie2p);
    TEST_REQUIRE(!utils::platform_from_device_name("").has_value());
    TEST_REQUIRE(!utils::platform_from_device_name("NPU Phoenix").has_value());
    // only npu3's own word counts, not its ids in FastFlowLM
    TEST_REQUIRE(!utils::platform_from_device_name("npu3 aie4 dev04").has_value());
    // Linux XRT names npu3 after its NPU number, which says no generation
    TEST_REQUIRE(!utils::platform_from_device_name("RyzenAI-npu9").has_value());

    // the PCI device id decides first: 17f0 is aie2p, 17f1 is npu3, in
    // either spelling XRT may give; any other id leaves it to the name
    TEST_REQUIRE(utils::platform_from_pci_device("17f1") == utils::npu_platform::npu3);
    TEST_REQUIRE(utils::platform_from_pci_device("0x17F1") == utils::npu_platform::npu3);
    TEST_REQUIRE(utils::platform_from_pci_device("17f0") == utils::npu_platform::aie2p);
    TEST_REQUIRE(utils::platform_from_pci_device("0x17f0") == utils::npu_platform::aie2p);
    TEST_REQUIRE(!utils::platform_from_pci_device("1502").has_value());
    TEST_REQUIRE(!utils::platform_from_pci_device("").has_value());

    // corelib names the NPU; only its npu_aiem is npu3, and anything else,
    // no NPU included, is the default.
    TEST_REQUIRE(utils::platform_from_corelib_arch("npu_aiem") == utils::npu_platform::npu3);
    TEST_REQUIRE(utils::platform_from_corelib_arch("npu_aie2p") == utils::npu_platform::aie2p);
    TEST_REQUIRE(utils::platform_from_corelib_arch("") == utils::npu_platform::aie2p);

    // This hardware-free target does not define FLM_ENABLE_CORE, so the
    // compile-time stand-in is the shipping aie2p generation.
    TEST_REQUIRE(utils::get_device() == utils::default_npu_platform());
    TEST_REQUIRE(utils::get_device() == utils::get_device());
}

bool has_label(const nlohmann::json& entry, const char* label) {
    if (!entry.contains("label")) return false;
    for (const auto& item : entry.at("label")) {
        if (item == label) return true;
    }
    return false;
}

bool lists(const nlohmann::json& array, const char* word) {
    for (const auto& item : array) {
        if (item == word) return true;
    }
    return false;
}

/// \brief the families whose frontend decides in code whether a request's
///        tools reach the chat template: the size an entry must exceed
///        (Qwen3::load_model, Qwen3_5VL::load_model), or -1 where the class
///        drops the tools (the flash classes' apply_chat_template)
/// \note Keep in step with those classes. The other families either pass the
///       tools always or never, and the field says which.
const std::map<std::string, long long> kToolGates = {
    {"qwen3", 1700000000LL},
    {"qwen3.5", 800000000LL},
    {"qwen3vl-flash", -1},
    {"gemma4e-flash", -1},
    {"gemma4e-dflash-flash", -1},
};

/// \brief every shipped entry yields a capability record, and each capability
///        agrees with the one catalog field it is read from
void test_every_shipped_entry_has_a_capability_record() {
    const auto catalog = read_json(kCatalogPath);
    int chat_models = 0;
    int tool_models = 0;
    int gated = 0;

    for (const auto& [family, sizes] : catalog.at("models").items()) {
        for (const auto& [size, entry] : sizes.items()) {
            const std::string tag = family + ":" + size;
            const auto record = model_list::capabilities_of(entry);
            const auto words = record.words();
            const std::string kind = entry.at("details").at("family").get<std::string>();
            if (kToolGates.count(kind)) ++gated;

            // the label on the model card says what the field says, so it is
            // never a second place to decide it
            if (entry.value("tools", false) != has_label(entry, "tool-calling")) {
                throw std::runtime_error(tag + ": \"tools\" and the tool-calling label disagree");
            }
            if (entry.contains("tools_in_prompt")) {
                throw std::runtime_error(tag + ": tools_in_prompt is retired; use \"tools\"");
            }
            // the listing must not claim tools for an entry whose frontend
            // will not show them to the model
            if (const auto gate = kToolGates.find(kind); gate != kToolGates.end()) {
                const bool shown = gate->second >= 0 &&
                                   entry.at("size").get<long long>() > gate->second;
                if (entry.value("tools", false) != shown) {
                    throw std::runtime_error(
                        tag + ": \"tools\" disagrees with what the " + kind + " frontend does");
                }
            }

            if (kind == "embed-gemma") {
                TEST_REQUIRE(record.embedding && !record.completion);
                TEST_REQUIRE(words == std::vector<std::string>{"embedding"});
                continue;
            }
            if (flm::catalog::is_rerank_model(entry)) {
                TEST_REQUIRE(record.rerank && !record.completion);
                TEST_REQUIRE(words == std::vector<std::string>{"rerank"});
                continue;
            }
            if (flm::is_transcription_only_family(kind)) {
                TEST_REQUIRE(record.audio && !record.completion && !record.tools);
                continue;
            }
            if (kind == "d3" || kind == "d1") {
                TEST_REQUIRE(words.empty());
                continue;
            }

            ++chat_models;
            if (!record.completion || words.empty() || words.front() != "completion") {
                throw std::runtime_error(tag + ": a chat model must list completion first");
            }
            if (record.vision != entry.value("vlm", false)) {
                throw std::runtime_error(tag + ": vision is not the vlm field");
            }
            if (record.tools != entry.value("tools", false)) {
                throw std::runtime_error(tag + ": tools is not the tools field");
            }
            if (record.audio != entry.value("asr", false)) {
                throw std::runtime_error(tag + ": audio is not the asr field");
            }
            const auto& details = entry.at("details");
            if (record.thinking !=
                (details.value("think", false) || details.value("think_toggleable", false))) {
                throw std::runtime_error(tag + ": thinking is not details.think");
            }
            if (record.context_length != entry.at("default_context_length").get<long long>()) {
                throw std::runtime_error(tag + ": context length is not the entry's default");
            }
            if (record.tools) ++tool_models;
        }
    }
    TEST_REQUIRE(chat_models > 60);
    TEST_REQUIRE(gated > 10);
    TEST_REQUIRE(tool_models >= 35);

    // --ctx-len replaces the entry's default for a chat model
    const auto& entry = catalog.at("models").at("llama3.2").at("1b");
    TEST_REQUIRE(model_list::capabilities_of(entry, 8192).context_length == 8192);
    // a field of the wrong type is not a capability
    auto odd = entry;
    odd["tools"] = "yes";
    odd["vlm"] = 1;
    TEST_REQUIRE(!model_list::capabilities_of(odd).tools);
    TEST_REQUIRE(!model_list::capabilities_of(odd).vision);
    // an extension's embedding model is one by its model_kind
    auto embedding = entry;
    embedding["model_kind"] = "embedding";
    TEST_REQUIRE(model_list::capabilities_of(embedding).words() ==
                 std::vector<std::string>{"embedding"});
}

/// \brief /v1/models renders the record in the names clients read, and keeps
///        the OpenAI fields it always had
void test_the_openai_listing_reports_capabilities() {
    auto models = open_stock();
    const auto listing = models.get_all_models_openai();
    std::map<std::string, nlohmann::json> by_id;
    for (const auto& entry : listing.at("data")) {
        by_id[entry.at("id").get<std::string>()] = entry;
        TEST_REQUIRE(entry.at("object") == "model");
        TEST_REQUIRE(entry.at("owned_by") == "FastFlowLM");
        TEST_REQUIRE(entry.at("created").is_number_integer());
        TEST_REQUIRE(entry.at("capabilities").is_array());
        TEST_REQUIRE(entry.at("architecture").at("input_modalities").is_array());
        TEST_REQUIRE(entry.at("architecture").at("output_modalities").is_array());
        TEST_REQUIRE(entry.at("supported_parameters").is_array());
        TEST_REQUIRE(!entry.contains("api_capabilities"));
        if (lists(entry.at("capabilities"), "completion")) {
            TEST_REQUIRE(entry.at("context_length").get<long long>() > 0);
        }
        // one rendering of one record: the two vocabularies cannot disagree
        TEST_REQUIRE(lists(entry.at("capabilities"), "vision") ==
                     lists(entry.at("architecture").at("input_modalities"), "image"));
        TEST_REQUIRE(lists(entry.at("capabilities"), "tools") ==
                     lists(entry.at("supported_parameters"), "tools"));
        TEST_REQUIRE(lists(entry.at("capabilities"), "tools") ==
                     lists(entry.at("supported_parameters"), "tool_choice"));
        TEST_REQUIRE(lists(entry.at("capabilities"), "thinking") ==
                     lists(entry.at("supported_parameters"), "reasoning"));
    }

    const auto& vision = by_id.at("qwen3.5:4b");
    TEST_REQUIRE(lists(vision.at("capabilities"), "tools"));
    TEST_REQUIRE(lists(vision.at("capabilities"), "vision"));
    TEST_REQUIRE(lists(vision.at("capabilities"), "thinking"));
    TEST_REQUIRE(vision.at("capabilities").front() == "completion");
    TEST_REQUIRE(vision.at("context_length") == 32768);
    TEST_REQUIRE(vision.at("architecture").at("output_modalities") ==
                 nlohmann::json::array({"text"}));

    const auto& text = by_id.at("llama3.2:1b");
    TEST_REQUIRE(text.at("capabilities") == nlohmann::json::array({"completion"}));
    TEST_REQUIRE(text.at("architecture").at("input_modalities") ==
                 nlohmann::json::array({"text"}));
    TEST_REQUIRE(text.at("supported_parameters").empty());

    // the context the server was started with is the one it reports, except
    // for a single-turn model, which the loader keeps at its own default
    const auto catalog = read_json(kCatalogPath);
    const auto resized = models.get_all_models_openai(8192);
    int fixed = 0;
    for (const auto& entry : resized.at("data")) {
        if (!lists(entry.at("capabilities"), "completion")) continue;
        const std::string id = entry.at("id").get<std::string>();
        const auto colon = id.find(':');
        const auto& source = catalog.at("models").at(id.substr(0, colon)).at(id.substr(colon + 1));
        if (has_label(source, "single-turn")) {
            ++fixed;
            TEST_REQUIRE(entry.at("context_length") == source.at("default_context_length"));
        } else {
            TEST_REQUIRE(entry.at("context_length") == 8192);
        }
    }
    TEST_REQUIRE(fixed > 0);
    TEST_REQUIRE(resized.at("data").size() == listing.at("data").size());
}

void test_the_openai_listing_describes_the_source_in_use() {
    // get_model_info hands the loader the entry with preferred_source merged
    // in once that source is the one in use; the listing reads the same entry.
    const auto base = write_catalog(
        "flm_listing_source_catalog.json",
        {{"model_path", "models"},
         {"models",
          {{"demo",
            {{"1b",
              {{"name", "Demo-Model-NPU2"},
               {"default_context_length", 4096},
               {"details", {{"family", "base-frontend"}}},
               {"preferred_source",
                {{"default_context_length", 16384}, {"tools", true}}}}}}}}}});
    std::string base_path = base.string();
    std::string exe_dir = ".";
    model_list models(base_path, exe_dir, "aie2p", {"flm"}, {}, {"base-frontend"},
                      {{"base-frontend", {{"flm", {"builtin"}}}}});
    const auto demo = [&] {
        const auto listing = models.get_all_models_openai();
        TEST_REQUIRE(listing.at("data").size() == 1);
        return listing.at("data").at(0);
    };

    models.choose_source("demo:1b", false);
    TEST_REQUIRE(demo().at("context_length") == 4096);
    TEST_REQUIRE(!lists(demo().at("capabilities"), "tools"));

    models.choose_source("demo:1b", true);
    TEST_REQUIRE(demo().at("context_length") == 16384);
    TEST_REQUIRE(lists(demo().at("capabilities"), "tools"));
    TEST_REQUIRE(demo().at("context_length") ==
                 models.get_model_info("demo:1b").second.at("default_context_length"));
    std::filesystem::remove(base);
}

void test_shipped_catalog_is_well_formed() {
    const auto catalog = read_json(kCatalogPath);
    bool saw_core = false;

    for (const auto& [family, sizes] : catalog.at("models").items()) {
        const bool core_family = family.size() > 5 &&
                                 family.compare(family.size() - 5, 5, "-core") == 0;
        const bool gpu_family = family.ends_with("-oga-hipep");
        for (const auto& [size, entry] : sizes.items()) {
            const std::string tag = family + ":" + size;

            // Retired spellings. Each of these once meant what
            // "supported_platforms" plus the tag name now mean between them,
            // and a catalog carrying one would be filtered on rules nothing
            // reads.
            for (const char* dead : {"platform_overrides", "supported_backend",
                                     "supported_backends", "backend"}) {
                if (entry.contains(dead)) {
                    throw std::runtime_error(tag + ": " + dead + " is retired");
                }
            }
            if (entry.contains("details") &&
                entry.at("details").contains("execution_backend")) {
                throw std::runtime_error(tag + ": execution_backend is retired");
            }

            // An oga-hipep package runs on the GPU, so no NPU generation
            // decides whether it runs here.
            if (gpu_family) {
                if (entry.contains("supported_platforms")) {
                    throw std::runtime_error(tag + ": an oga-hipep package names no NPU generation");
                }
                continue;
            }

            if (!entry.contains("supported_platforms")) {
                throw std::runtime_error(tag + ": no supported_platforms");
            }
            const auto& supported = entry.at("supported_platforms");
            if (!supported.is_array() || supported.empty()) {
                throw std::runtime_error(
                    tag + ": supported_platforms must be a non-empty array");
            }
            std::set<std::string> named;
            for (const auto& value : supported) {
                if (!value.is_string() ||
                    !utils::parse_platform(value.get<std::string>()).has_value()) {
                    throw std::runtime_error(
                        tag + ": unknown platform in supported_platforms");
                }
                named.insert(value.get<std::string>());
            }
            TEST_REQUIRE(named.size() <= kAllPlatforms.size());

            // corelib runs on the next generation only. A FastFlowLM package
            // always runs on what is shipping, and may also name npu3 once
            // its family has an aie4 engine (same weights, other kernels).
            const bool consistent =
                core_family ? named == std::set<std::string>{"npu3"}
                            : named.count("aie2p") != 0;
            if (!consistent) {
                throw std::runtime_error(
                    tag + ": the tag name and supported_platforms disagree "
                          "about which generation this package is for");
            }
            if (core_family) saw_core = true;
        }
    }

    // A corelib model is packaged differently from its FastFlowLM namesake, so
    // it has its own tag; if that stops being true, everything above is
    // checking a rule the catalog no longer follows.
    TEST_REQUIRE(saw_core);
    TEST_REQUIRE(catalog.at("models").contains("phi4-mini-it"));
    TEST_REQUIRE(catalog.at("models").contains("phi4-mini-it-core"));
}

}  // namespace

int main() {
    RunTest(test_embedding_catalog, "embedding catalog and platform filtering");
    RunTest(test_stock_build_offers_phi4_with_its_own_artifacts,
            "stock build offers phi4 with its own artifacts");
    RunTest(test_a_corelib_build_offers_the_corelib_phi4,
            "a corelib build offers the corelib phi4");
    RunTest(test_the_tag_name_decides_the_backend,
            "the tag name decides the backend");
    RunTest(test_npu3_offers_only_ported_flm_families,
            "npu3 offers only the ported flm families");
    RunTest(test_the_oga_hipep_suffix_names_its_backend,
            "the oga-hipep suffix names its backend");
    RunTest(test_startup_only_opens_a_required_npu, "startup only opens a required NPU");
    RunTest(test_an_entry_is_pruned_by_the_silicon_it_names,
            "an entry is pruned by the silicon it names");
    RunTest(test_missing_key_means_every_generation,
            "missing key means every generation");
    RunTest(test_extension_catalogs_merge_without_overrides,
            "extension catalogs merge without overrides");
    RunTest(test_extension_overlay_requires_explicit_backend_provider,
            "extension overlay requires explicit backend provider");
    RunTest(test_overlay_keeps_builtin_bare_tag_after_platform_filter,
            "overlay keeps built-in bare tag after platform filter");
    RunTest(test_overlay_requires_download_metadata,
            "overlay requires download metadata");
    RunTest(test_multimodal_overlay_allows_implicit_frontend_provider,
            "multimodal overlay allows implicit frontend provider");
    RunTest(test_overlay_paths_stay_inside_the_model_folder,
            "overlay paths stay inside the model folder");
    RunTest(test_overlay_cannot_reuse_another_catalogs_folder,
            "overlay cannot reuse another catalog's folder");
    RunTest(test_overlay_preferred_source_selects_available_providers,
            "overlay preferred_source selects available providers");
    RunTest(test_provider_inventory_preserves_all_implicit_builtin_models,
            "provider inventory preserves all implicit built-in models");
    RunTest(test_platform_helpers, "platform helpers");
    RunTest(test_shipped_catalog_is_well_formed,
            "shipped catalog is well formed");
    RunTest(test_lfm3_dspark_shares_the_base_package,
            "LFM3 DSpark shares base weights and kernels");
    RunTest(test_every_shipped_entry_has_a_capability_record,
            "every shipped entry has a capability record");
    RunTest(test_the_openai_listing_describes_the_source_in_use,
            "the OpenAI listing describes the source in use");
    RunTest(test_the_openai_listing_reports_capabilities,
            "the OpenAI listing reports capabilities");
    std::cout << "All model_list platform tests passed\n";
    return 0;
}
