/// \file package.cpp
/// \brief Local package identity must not depend on which execution providers are linked.
#include "AutoModel/local_model_adaptive.hpp"
#include "AutoModel/local_model_oga.hpp"
#include "AutoModel/local_model_npu.hpp"
#include "models/qwen4/adaptive/startup.hpp"
#include "../phi4_core/test_support.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_set>

namespace {
namespace fs = std::filesystem;

struct Folder {
    const fs::path path = fs::temp_directory_path() /
        ("flm-adaptive-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

    Folder() { TEST_REQUIRE(fs::create_directory(path)); }
    ~Folder() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }

    void put(const char* name, const char* contents = "{}") const {
        std::ofstream out(path / name);
        out << contents;
        out.close();
        TEST_REQUIRE(out.good());
    }

    auto inspect() const {
        return flm::catalog::build_local_model_entry(path, "qwen4", "aie2p");
    }
};

void disabled_provider() {
    Folder folder;
    folder.put("adaptive_moe.json");
    const auto error = RequireThrows<std::runtime_error>([&] { folder.inspect(); });
    RequireContains(error, "adaptive_moe.json");
    RequireContains(error, "not supported");
}

void mixed(const char* marker, const char* backend) {
    Folder folder;
    folder.put("config.json");
    folder.put("tokenizer.json");
    folder.put(marker);
    folder.put("part-00001-of-00002.gguf");
    folder.put("part-00002-of-00002.gguf");
    // Stray GGUF files are not an opt-in, and an ordinary package must still work.
    TEST_REQUIRE(folder.inspect().backend == backend);

    // Even malformed JSON must prevent falling through to the other package.
    folder.put("adaptive_moe.json", "{");
    const auto error = RequireThrows<std::runtime_error>([&] { folder.inspect(); });
    RequireContains(error, "more than one package");
    RequireContains(error, "adaptive_moe.json");
    RequireContains(error, marker);
}

void bare_shards() {
    Folder folder;
    folder.put("part-00001-of-00002.gguf");
    folder.put("part-00002-of-00002.gguf");
    const auto error = RequireThrows<std::runtime_error>([&] { folder.inspect(); });
    RequireContains(error, "not a model package");
    TEST_REQUIRE(error.find("adaptive_moe.json") == std::string::npos);
}

void invalid_marker() {
    Folder folder;
    folder.put("config.json");
    folder.put("tokenizer.json");
    folder.put("model.q4nx");
    TEST_REQUIRE(fs::create_directory(folder.path / "adaptive_moe.json"));
    RequireContains(RequireThrows<std::runtime_error>([&] { folder.inspect(); }), "adaptive_moe.json");
}

void reserved_with_reader() {
    auto& formats = flm::catalog::local_package_formats();
    const auto adaptive = std::find_if(formats.begin(), formats.end(), [](const auto& f) {
        return f.marker == "adaptive_moe.json";
    });
    TEST_REQUIRE(adaptive != formats.end() && !adaptive->read);
    struct Reset {
        flm::catalog::LocalPackageFormat& format;
        ~Reset() { format.read = nullptr; }
    } reset{*adaptive};
    int reads = 0;
    adaptive->read = [&](const auto&, const auto&) {
        ++reads;
        return flm::catalog::LocalPackageFacts{};
    };
    for (const auto* other : {"model.q4nx", "genai_config.json", ""}) {
        for (bool dangling : {false, true}) {
            Folder folder;
            folder.put("config.json");
            folder.put("tokenizer.json");
            if (*other) folder.put(other);
            const auto marker = folder.path / adaptive->marker;
            if (dangling) {
                std::error_code error;
                fs::create_symlink(folder.path / "missing", marker, error);
#ifdef _WIN32
                if (error.value() == 1314) continue; // no symlink privilege on this machine
#endif
                TEST_REQUIRE(!error);
            } else {
                TEST_REQUIRE(fs::create_directory(marker));
            }
            const auto error = RequireThrows<std::runtime_error>([&] { folder.inspect(); });
            RequireContains(error, adaptive->marker);
            RequireContains(error, *other ? "more than one package" : "regular file");
            TEST_REQUIRE(reads == 0);
        }
    }
    Folder valid;
    valid.put("adaptive_moe.json");
    valid.inspect();
    TEST_REQUIRE(reads == 1);
}

void local_identity() {
    auto& formats = flm::catalog::local_package_formats();
    const auto adaptive = std::find_if(formats.begin(), formats.end(), [](const auto& f) {
        return f.marker == "adaptive_moe.json";
    });
    TEST_REQUIRE(adaptive != formats.end() && !adaptive->read);
    struct Reset {
        flm::catalog::LocalPackageFormat& format;
        ~Reset() { format.read = nullptr; }
    } reset{*adaptive};
    int reads = 0;
    adaptive->read = [&](const auto&, const auto&) {
        ++reads;
        return flm::catalog::LocalPackageFacts{};
    };
    Folder folder;
    folder.put("adaptive_moe.json");
    folder.put("chat_template.jinja", "{# tools and <think> are not capabilities #}");
    const auto local = folder.inspect();
    TEST_REQUIRE(!local.entry.at("tools").get<bool>() && !local.entry.at("details").at("think").get<bool>());
    TEST_REQUIRE(local.backend == "adaptive-moe" && local.tag.ends_with("-adaptive-moe:local"));
    TEST_REQUIRE(flm::backend::device_for_backend(local.backend).empty()); // provider-off executable
    TEST_REQUIRE(!flm::catalog::build_local_model_entry(folder.path, "qwen4", "", false, false)
                      .entry.at("vlm").get<bool>());
    for (const auto* family : {"qwen4-core", "qwen4-dflash2", "qwen3.5"}) {
        RequireThrows<std::runtime_error>([&] {
            flm::catalog::build_local_model_entry(folder.path, family, "");
        });
    }
    for (bool think : {false, true}) {
        RequireThrows<std::runtime_error>([&] {
            flm::catalog::build_local_model_entry(folder.path, "qwen4", "", think, !think);
        });
    }
    TEST_REQUIRE(reads == 2);
}

void startup() {
    using flm::qwen4::adaptive::adaptive_startup;
    Folder folder;
    program_args_t args;
    args.command = "serve";
    args.family = "qwen4";
    args.model_dir = folder.path.string();
    TEST_REQUIRE(!adaptive_startup(args, ""));
    RequireThrows<std::runtime_error>([&] { adaptive_startup(args, "adaptive-moe"); });
    args.backend = "flm";
    TEST_REQUIRE(!adaptive_startup(args, "adaptive-moe")); // CLI still takes precedence
    args.backend = "adaptive-moe";
    RequireThrows<std::runtime_error>([&] { adaptive_startup(args, ""); });
    args.backend.clear();
    folder.put("adaptive_moe.json");
    RequireContains(RequireThrows<std::runtime_error>([&] { adaptive_startup(args, ""); }), "not supported");

    auto& formats = flm::catalog::local_package_formats();
    const auto it = std::ranges::find(formats, "adaptive_moe.json", &flm::catalog::LocalPackageFormat::marker);
    TEST_REQUIRE(it != formats.end() && !it->read);
    struct Reset {
        flm::catalog::LocalPackageFormat& format;
        ~Reset() { format.read = nullptr; }
    } reset{*it};
    int reads = 0;
    it->read = [&](const auto&, const auto&) {
        ++reads;
        return flm::catalog::LocalPackageFacts{};
    };
    TEST_REQUIRE(adaptive_startup(args, "") && adaptive_startup(args, "adaptive-moe"));
    RequireThrows<std::runtime_error>([&] { adaptive_startup(args, "flm"); });
    const auto deny = [&](auto field, auto value) {
        auto bad = args;
        bad.*field = value;
        RequireThrows<std::runtime_error>([&] { adaptive_startup(bad, ""); });
    };
    for (auto flag : {&program_args_t::preemption, &program_args_t::asr, &program_args_t::embed,
                      &program_args_t::auto_model, &program_args_t::dry_run, &program_args_t::force_redownload,
                      &program_args_t::update, &program_args_t::check_updates}) deny(flag, true);
    for (auto field : {&program_args_t::decision, &program_args_t::tts_tag, &program_args_t::second_model_tag,
                       &program_args_t::auto_models, &program_args_t::raw_path_dir, &program_args_t::kv_spill_dir,
                       &program_args_t::xclbin_folder})
        deny(field, "not-opened");
    deny(&program_args_t::model_extensions, std::vector<std::string>{"not-opened.json"});
    deny(&program_args_t::command, "run");
    deny(&program_args_t::model_tag, "qwen4:other");
    deny(&program_args_t::family, "qwen4-core");
    deny(&program_args_t::backend, "oga-hipep");
    deny(&program_args_t::think_override, true);
    deny(&program_args_t::tools_override, true);
    deny(&program_args_t::max_loaded_models, 2);
    deny(&program_args_t::kv_cache_bits, 8);
    for (int n : {0, 512, 2049}) deny(&program_args_t::ctx_length, n);
    for (auto field : {&program_args_t::prefix_cache_mb, &program_args_t::prefix_slots,
                       &program_args_t::prefix_min_gain, &program_args_t::prefix_min_boundary}) deny(field, 1);
    deny(&program_args_t::prefill_chunk_len, INT_MAX);
    args.backend = "adaptive-moe";
    args.ctx_length = 2048;
    args.prefill_chunk_len = 512;
    args.prefix_slots = args.prefix_cache_mb = 0;
    args.think_override = args.tools_override = false;
    TEST_REQUIRE(adaptive_startup(args, "flm"));
    // Folder switched while loading the ordinary catalog: neither direction
    // may invoke a newly selected reader under the previous startup policy.
    const auto changed = [&](bool reserved) {
        RequireContains(RequireThrows<std::runtime_error>([&] {
            flm::catalog::build_local_model_entry(folder.path, "qwen4", "", {}, {}, reserved);
        }), "changed");
    };
    changed(false);
    fs::rename(folder.path / "adaptive_moe.json", folder.path / "model.q4nx");
    changed(true);
    TEST_REQUIRE(!reads);
}

int marker_calls = 0;
int package_reads = 0;

program_args_t serve_folder(const Folder& folder) {
    program_args_t args;
    args.command = "serve";
    args.family = "qwen4";
    args.model_dir = folder.path.string();
    return args;
}

/// Falling back to an ordinary package here would probe the NPU before the
/// later catalog read refuses the folder.
void startup_marker_gate() {
    using flm::qwen4::adaptive::adaptive_startup;
    const auto count = +[] { ++marker_calls; };
    const auto refuse = [&](const program_args_t& args, const char* why) {
        marker_calls = 0;
        RequireContains(RequireThrows<std::runtime_error>([&] { adaptive_startup(args, "", count); }), why);
        TEST_REQUIRE(marker_calls == 1);
    };
    {
        Folder ordinary;
        ordinary.put("model.q4nx");
        marker_calls = 0;
        TEST_REQUIRE(!adaptive_startup(serve_folder(ordinary), "", count) && marker_calls == 0);
    }
    Folder directory;
    TEST_REQUIRE(fs::create_directory(directory.path / "adaptive_moe.json"));
    refuse(serve_folder(directory), "adaptive_moe.json");
    directory.put("model.q4nx");
    refuse(serve_folder(directory), "more than one package");
    for (const char* other : {"model.q4nx", "genai_config.json"}) {
        Folder mixed;
        mixed.put("adaptive_moe.json");
        mixed.put(other);
        refuse(serve_folder(mixed), "more than one package");
    }

    // A provider-on build installs its reader from on_marker. That must happen
    // before package resolution, and option refusals must not call the reader.
    auto& formats = flm::catalog::local_package_formats();
    const auto it = std::ranges::find(formats, "adaptive_moe.json", &flm::catalog::LocalPackageFormat::marker);
    TEST_REQUIRE(it != formats.end() && !it->read);
    struct Reset {
        flm::catalog::LocalPackageFormat& format;
        ~Reset() { format.read = nullptr; }
    } reset{*it};
    const auto install = +[] {
        auto& all = flm::catalog::local_package_formats();
        std::ranges::find(all, "adaptive_moe.json", &flm::catalog::LocalPackageFormat::marker)->read =
            [](const auto&, const auto&) {
                ++package_reads;
                return flm::catalog::LocalPackageFacts{};
            };
    };
    Folder package;
    package.put("adaptive_moe.json");
    auto args = serve_folder(package);
    TEST_REQUIRE(adaptive_startup(args, "", install));
    for (const char* command : {"run", "bench", "pull", "remove", "check", "list", "validate", "tts"}) {
        args.command = command;
        RequireContains(RequireThrows<std::runtime_error>([&] { adaptive_startup(args, "", install); }),
                        "requires serve");
    }
    TEST_REQUIRE(package_reads == 0);
}

/// `--backend` / FLM_BACKEND with a catalog tag and no package folder.
void startup_without_package() {
    using flm::qwen4::adaptive::adaptive_startup;
    program_args_t args;
    args.model_tag = "llama3.2:1b";
    for (const char* command : {"serve", "run", "bench"}) {
        args.command = command;
        args.backend = "adaptive-moe";
        RequireContains(RequireThrows<std::runtime_error>([&] { adaptive_startup(args, ""); }),
                        "requires --model-dir");
        args.backend.clear();
        RequireContains(RequireThrows<std::runtime_error>([&] { adaptive_startup(args, "adaptive-moe"); }),
                        "requires --model-dir");
        TEST_REQUIRE(!adaptive_startup(args, ""));
    }
    // Commands that start no model ignore the selection.
    args.backend = "adaptive-moe";
    for (const char* command : {"pull", "remove", "check", "list", "validate", "tts"}) {
        args.command = command;
        TEST_REQUIRE(!adaptive_startup(args, "adaptive-moe"));
    }
}

/// main.cpp cannot be built here. Hold what a unit call cannot see: the gate
/// runs before anything with a side effect, and a selected package skips the
/// catalog, models directory, NPU and update check.
void startup_before_side_effects() {
    std::ifstream in(fs::path(__FILE__).parent_path() / "../../src/main.cpp");
    TEST_REQUIRE(in.good());
    std::string text, word;
    while (in >> word) text += word + ' '; // independent of line breaks and indentation
    const auto start = text.find("static int run_flm(");
    TEST_REQUIRE(start != std::string::npos);
    const auto run = text.substr(start);
    const auto at = [&](const std::string& code) {
        const auto found = run.find(code);
        if (found == std::string::npos) throw std::runtime_error("main.cpp no longer has: " + code);
        return found;
    };
    const auto gate = at("adaptive_startup(parsed_args");
    auto first = std::string::npos;
    for (const char* effect : {
             "utils::find_model_list(", "load_model_catalog_tags(", "load_extension(",
             "utils::get_models_directory()", "sanity_check_npu_stack(", "utils::get_device()",
             "model_list(config_path", "register_local_model(parsed_args", "SetPriorityClass(",
             "ModelDownloader downloader(", "create_directories(", "run_tts(", "prepare_device(",
             "check_and_notify_new_version(", "create_lm_server("}) {
        const auto found = at(effect);
        if (found < gate) throw std::runtime_error(std::string("runs before the adaptive gate: ") + effect);
        first = std::min(first, found);
    }
    TEST_REQUIRE(run.substr(gate, first - gate).find("return 1;") != std::string::npos);
    for (const char* skipped : {
             "if (!adaptive) config_path = utils::find_model_list(",
             "adaptive ? std::string{} : utils::get_models_directory()",
             "adaptive ? std::string{} : std::string(utils::platform_id(utils::get_device()))",
             "if (!adaptive && (parsed_args.command == \"serve\" || parsed_args.command == \"bench\")",
             "if (!adaptive && !std::filesystem::exists(models_dir))",
             "if (!adaptive) check_and_notify_new_version();"})
        at(skipped);
}

void isolated() {
    const model_list::backend_provider_inventory_t inventory{
        {"qwen4", {{"adaptive-moe", {"flm-adaptive-hip"}}}}};
    RequireThrows<std::runtime_error>([&] { model_list::for_single_local({"adaptive-moe"}, {}); });
    auto models = model_list::for_single_local({"flm", "adaptive-moe"}, inventory);
    TEST_REQUIRE(models.single_local() && models.platform().empty() && models.all_tags.empty());
    const auto entry = nlohmann::json{{"name", "test"}, {"local", true}, {"backend", "adaptive-moe"},
                                     {"backend_provider", "flm-adaptive-hip"}, {"details", {{"family", "qwen4"}}}};
    auto bad = entry;
    bad["local"] = false;
    RequireThrows<std::runtime_error>([&] { models.add_local_model("bad", "local", bad); });
    bad = entry;
    bad["backend_provider"] = "builtin";
    RequireThrows<std::runtime_error>([&] { models.add_local_model("bad", "local", bad); });
    for (const auto* key : {"base_model", "preferred_source"}) {
        bad = entry;
        bad[key] = "unrelated";
        RequireThrows<std::runtime_error>([&] { models.add_local_model("bad", "local", bad); });
    }
    TEST_REQUIRE(models.all_tags.empty());
    models.add_local_model("fixture-adaptive-moe", "local", entry);
    TEST_REQUIRE(models.get_model_info("fixture-adaptive-moe").first == "fixture-adaptive-moe:local");
    RequireThrows<std::runtime_error>([&] { models.add_local_model("second", "local", entry); });
    for (const auto* name : {"missing", "auto", "fixture-adaptive-moe:1b", "llama3.2:1b"})
        RequireThrows<std::runtime_error>([&] { models.get_model_info(name); });
    const std::unordered_set<std::string> aliases{"fixture-adaptive-moe", "fixture-adaptive-moe:local"};
    TEST_REQUIRE(models.all_tags == aliases && models.get_all_models_openai().at("data").size() == 1);
}
}  // namespace

int main() {
    RunTest(bare_shards, "two GGUF shards are not a package marker");
    RunTest(disabled_provider, "adaptive manifest without provider");
    RunTest([] { mixed("model.q4nx", "flm"); }, "NPU with adaptive manifest");
    RunTest([] { mixed("genai_config.json", "oga-hipep"); }, "OGA with adaptive manifest");
    RunTest(invalid_marker, "invalid manifest path must not select NPU");
    RunTest(reserved_with_reader, "reserved marker remains exclusive with a reader");
    RunTest(local_identity, "dedicated text-only family, template capabilities and override rejection before read");
    RunTest(startup, "exclusive server options, backend precedence and both marker swaps before reader selection");
    RunTest(startup_marker_gate, "broken and mixed markers stop at the gate, reader installs first");
    RunTest(startup_without_package, "backend selection without a package stops only model-starting commands");
    RunTest(startup_before_side_effects, "main.cpp gates before catalog, extensions, NPU, downloads and server");
    RunTest(isolated, "single local inventory rejects unknown tags instead of returning a fallback");
}
