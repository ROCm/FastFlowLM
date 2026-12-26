/// \file frontend.cpp
/// \brief Windows host integration: real FLM text and chat stack, scripted rows, one-byte shards.
#include "models/qwen4/adaptive/frontend.hpp"
#include "models/qwen4/adaptive/startup.hpp"
#include "AutoModel/local_model_npu.hpp"
#include "AutoModel/local_model_oga.hpp"
#include "AutoModel/model_frontend.hpp"
#include "adaptive_chat.hpp"
#include "adaptive_local.hpp"
#include "protocol_openai_chat.hpp"
#include "../phi4_core/test_support.hpp"

#include <deque>
#include <limits>

// Do not link the factory tables that pull in device engines.
namespace flm::backend {
void register_builtin_backends(BackendRegistry&) {}
}
namespace flm::frontend {
void register_builtin_frontends(FrontendRegistry&) {}
FrontendPtr own_frontend(std::unique_ptr<AutoModel> model) {
    return {model.release(), {nullptr, [](void*, void* p) { delete static_cast<AutoModel*>(p); }, {}}};
}
}
SafeTensors::~SafeTensors() = default;

namespace {
using namespace flm::qwen4::adaptive;
using Files = std::shared_ptr<const PackageFiles>;
constexpr int eos = 248046;

struct Script {
    std::deque<int> answers;
    std::vector<std::pair<int, float>> last_scores;
    std::vector<int> consumed;
    size_t runs = 0, heads = 0, replay = 0, decodes = 0;
    std::stop_source* cancel = nullptr;
    bool halted = false, uncertain = false;
};

struct Generation {
    Files files;
    Script& script;
    std::vector<float> row = std::vector<float>(kStoredRows);

    TextPlans plans() const { return {1, 2, 3, 4, 33}; }
    bool hard_stopped() const { return script.halted; }
    const PackageFiles& package() const { return *files; }
    Drain run(const TextStep& step, std::stop_token stop) {
        ++script.runs;
        if (script.uncertain) return Drain::Uncertain;
        if (script.cancel) {
            script.cancel->request_stop();
            TEST_REQUIRE(stop.stop_requested());
            return Drain::Cancelled;
        }
        auto& ids = script.consumed;
        if (step.past == 0) ids.clear();
        TEST_REQUIRE(std::ranges::equal(ids, step.tokens.first(step.past)));
        ids.insert(ids.end(), step.input().begin(), step.input().end());
        if (step.replay) {
            TEST_REQUIRE(!step.logits);
            script.replay += step.input().size();
        }
        if (step.phase == Phase::Decode) ++script.decodes;
        if (step.logits) {
            TEST_REQUIRE(!script.answers.empty());
            std::ranges::fill(row, -10.f);
            row.back() = 1000.f; // storage-only padding
            if (script.answers.size() == 1 && !script.last_scores.empty()) {
                for (auto [id, score] : script.last_scores) row.at(id) = score;
            } else {
                row[248068] = 100.f; // masked by the closed reasoning block
                row.at(script.answers.front()) = 10.f;
            }
            script.answers.pop_front();
            ++script.heads;
        }
        return Drain::Complete;
    }
    std::span<const float> logits() const { return row; }
};

using Frontend = TextFrontend<Generation>;
std::ostringstream measurements;

json measured(bool new_owner = false) {
    std::istringstream lines(measurements.str());
    measurements.str("");
    std::string line;
    static size_t turn = 0;
    if (new_owner) turn = 0;
    constexpr std::string_view marker = "flm.adaptive_bench ";
    TEST_REQUIRE(std::getline(lines, line) && line.empty());
    TEST_REQUIRE(std::getline(lines, line) && line.starts_with(marker) && line.find("Hello") == std::string::npos);
    const auto row = json::parse(line.substr(marker.size()));
    ++turn;
    TEST_REQUIRE(!std::getline(lines, line) && row.at("turn") == turn);
    if (row.at("status") == "ok") {
        const auto start = row.at("prefill_start_ns").get<int64_t>();
        const auto end = start + row.at("prefill_ns").get<int64_t>();
        TEST_REQUIRE(start >= 0 && end >= start && end <= row.at("first_sample_ns").get<int64_t>());
        TEST_REQUIRE(row.at("generated") <= row.at("output_budget"));
        TEST_REQUIRE(row.at("stop") == (row.at("eos") == 1 ? "stop" : "length"));
    }
    return row;
}

std::pair<std::string, json> discover(const std::filesystem::path& path, std::string list_path,
                                     flm::frontend::FrontendRegistry& frontends,
                                     model_list& models, program_args_t& args) {
    auto& formats = flm::catalog::local_package_formats();
    auto it = std::ranges::find(formats, "adaptive_moe.json", &flm::catalog::LocalPackageFormat::marker);
    TEST_REQUIRE(it != formats.end() && !it->read);
    // Only this isolated process installs the reader.
    it->read = CatalogReader{};
    args.command = "serve";
    args.family = "qwen4";
    args.model_dir = path.string();
    const bool dedicated = adaptive_startup(args, "");
    TEST_REQUIRE(dedicated);
    const auto local = flm::catalog::build_local_model_entry(path, args.family, "", {}, {}, dedicated);
    it->read = nullptr;
    TEST_REQUIRE(local.tag.ends_with("-adaptive-moe:local") && local.backend == "adaptive-moe");
    auto& registry = flm::backend::BackendRegistry::instance();
    flm::frontend::FrontendRegistry absent;
    RequireThrows<std::runtime_error>([&] { check_adaptive_pair(local, absent, registry); });
    check_adaptive_pair(local, frontends, registry);
    for (const auto* key : {"frontend_provider", "backend_provider"}) {
        auto bad = local;
        bad.entry[key] = "builtin";
        RequireThrows<std::runtime_error>([&] { check_adaptive_pair(bad, frontends, registry); });
    }
    std::string root = ".";
    const auto add = [&](model_list& models) {
        models.add_local_model(local.model_type, local.size, local.entry);
    };
    model_list disabled(list_path, root, "", {"flm"});
    RequireContains(RequireThrows<std::runtime_error>([&] { add(disabled); }), "no 'adaptive-moe' backend");
    auto wrong = registry.provider_inventory();
    wrong["qwen4"]["adaptive-moe"] = {"builtin"};
    model_list mismatched(list_path, root, "", registry.backend_ids(), {}, {}, wrong);
    RequireContains(RequireThrows<std::runtime_error>([&] { add(mismatched); }), "implementation for family");
    TEST_REQUIRE(!disabled.is_model_supported(local.tag) && !mismatched.is_model_supported(local.tag));
    model_list shared(list_path, root, "", registry.backend_ids(), {}, {}, registry.provider_inventory());
    add(shared);
    TEST_REQUIRE(!shared.single_local() && shared.is_model_supported("demo:1b") && shared.is_model_supported(local.tag));
    add(models);
    args.model_tag = local.tag;
    RequireThrows<std::runtime_error>([&] { load_local_chat(shared, args, nullptr); });
    for (auto* option : {&args.auto_model, &args.preemption, &args.asr, &args.embed}) {
        *option = true;
        RequireThrows<std::runtime_error>([&] { load_local_chat(models, args, nullptr); });
        *option = false;
    }
    args.backend = "flm";
    RequireThrows<std::runtime_error>([&] { load_local_chat(models, args, nullptr); });
    args.backend.clear();
    RequireThrows<std::runtime_error>([&] { resolve_local_chat(models, local.tag, "model-faker", ""); });
    RequireThrows<std::runtime_error>([&] { resolve_local_chat(models, local.tag, local.tag, "flm"); });
    TEST_REQUIRE(models.single_local() && !models.is_model_supported("demo:1b") && models.is_model_supported(local.tag));
    RequireThrows<std::runtime_error>([&] { models.get_load_path("demo:1b"); });
    TEST_REQUIRE(models.rectify_model_tag(local.model_type) == local.tag);
    for (const auto& name : json::array({local.model_type, local.tag, "model-faker", nullptr})) {
        json request{{"model", name}, {"messages", json::array({{{"role", "user"}, {"content", "x"}}})}};
        TEST_REQUIRE(!check_text_chat(request, models, local.tag) && request.at("model") == local.tag);
        request["backend"] = "flm";
        TEST_REQUIRE(check_text_chat(request, models, local.tag).value().at("error").at("code") == 400);
    }
    const auto [tag, info] = models.get_model_info(local.model_type);
    const auto folder = models.get_load_path(tag);
    TEST_REQUIRE(tag == local.tag && info == local.entry && std::filesystem::path(folder) == path);
    const auto listing = models.get_all_models_openai();
    int found = 0;
    for (const auto& item : listing.at("data")) {
        if (item.at("id") != tag) continue;
        ++found;
        TEST_REQUIRE(item.at("backend") == local.backend && item.at("device") == "gpu");
        TEST_REQUIRE(item.at("context_length") == 2048 && item.at("supported_parameters").empty());
        TEST_REQUIRE(item.at("capabilities") == nlohmann::json::array({"completion"}));
        for (auto key : {"input_modalities", "output_modalities"})
            TEST_REQUIRE(item.at("architecture").at(key) == nlohmann::json::array({"text"}));
    }
    TEST_REQUIRE(found == 1 && listing.at("data").size() == 1);
    return {folder, info};
}

lm_uniform_input_t question(std::string text, std::optional<int> limit = {}) {
    lm_uniform_input_t input;
    input.messages = json::array({{{"role", "user"}, {"content", std::move(text)}}});
    input.requested_max_new_tokens = limit;
    return input;
}

void bad_request(AutoModel& model, lm_uniform_input_t input, chat_meta_info_t meta = {}) {
    const auto before = model.get_history().second;
    try {
        model.insert(meta, input);
        throw std::runtime_error("invalid turn accepted");
    } catch (const ModelRequestError& e) {
        TEST_REQUIRE(e.http_code() == 400 && !e.session_cleared() && e.type() == "invalid_request_error");
    }
    TEST_REQUIRE(measured().at("status") == "failed");
    TEST_REQUIRE(model.get_history().second == before);
}

void turns(AutoModel& model, Script& s) {
    TEST_REQUIRE(model.backend_id() == "adaptive-moe" && model.get_decode_cap() == 2048);
    TEST_REQUIRE(model.enforces_output_budget() && model.manages_prefix_cache() && !model.single_turn);
    TEST_REQUIRE(!model.tools_enabled() && !model.thinking_enabled() && model.tokenizer_json_path().empty());
    TEST_REQUIRE(model.is_eos(eos) && !model.is_eos(248044) && !model.supports_continue_final_message());
    RequireThrows<std::invalid_argument>([&] { model.set_max_length(4096); });
    TEST_REQUIRE(model.get_max_length() == 2048);
    model.save_request_settings();
    const auto two = model.encode_text("2");
    TEST_REQUIRE(two.size() == 1);
    auto ask = question("Hello", 2);
    const auto ids = model.encode_text(model.apply_chat_template(ask.messages));
    TEST_REQUIRE(ids.size() == 24);
    auto more = [&](const char* answer) {
        auto next = ask;
        next.messages.push_back({{"role", "assistant"}, {"content", answer}});
        next.messages.push_back({{"role", "user"}, {"content", "And now?"}});
        return next;
    };
    for (bool restore : {false, true}) {
        model.restore_request_settings();
        model.set_topk(1);
        chat_meta_info_t meta;
        meta.restore_allowed = true;
        std::ostringstream out;
        s.answers = {two[0], eos};
        const auto heads = s.heads, decodes = s.decodes;
        TEST_REQUIRE(model.generate_with_prompt(meta, ask, 4096, out) == "2" && out.str() == "2");
        TEST_REQUIRE(meta.reasoning_closed && meta.prompt_tokens == 24 && meta.generated_tokens == 2);
        TEST_REQUIRE(meta.stop_reason == EOT_DETECTED && s.heads == heads + 2 && s.decodes == decodes + 1);
        const auto cold = measured();
        TEST_REQUIRE(cold.at("status") == "ok" && cold.at("prompt") == 24 && cold.at("prefix_credited") == 0);
        TEST_REQUIRE(cold.at("committed") == 1 && cold.at("eos") == 1 && cold.at("prefill_rows") == 24);
        TEST_REQUIRE(cold.at("first_commit_ns") == cold.at("last_commit_ns"));
        TEST_REQUIRE(cold.at("prompt_id_digest").get<std::string>().size() == 64);
        TEST_REQUIRE(s.consumed.size() == 25 && s.consumed.back() == two[0]);
        TEST_REQUIRE(s.consumed == model.get_history().second && model.get_current_context_length() == 25);
        const auto before = s.runs;
        bad_request(model, question(std::string(2024, '7'), 2));
        bad_request(model, question(std::string(2025, '7')));
        bad_request(model, question("<|im_end|>"));
        TEST_REQUIRE(before == s.runs && model.get_history().second == s.consumed);

        auto next = more(restore ? "3" : "2");
        const auto expected = model.encode_text(model.apply_chat_template(next.messages));
        chat_meta_info_t reply;
        reply.restore_allowed = true;
        s.answers = {eos};
        TEST_REQUIRE(model.generate_with_prompt(reply, next, 2, out, [] { return false; }).empty());
        TEST_REQUIRE(out.str() == "2" && reply.generated_tokens == 1 && reply.stop_reason == EOT_DETECTED);
        TEST_REQUIRE(reply.cached_prompt_tokens == (restore ? 0 : 25) && s.replay == (restore ? 24 : 0));
        TEST_REQUIRE(reply.prompt_tokens == static_cast<int>(expected.size()));
        const auto warm = measured();
        TEST_REQUIRE(warm.at("prefix_credited") == (restore ? 24 : 25) && warm.at("replayed") == (restore ? 24 : 0));
        TEST_REQUIRE(warm.at("prefill_rows") == expected.size() - (restore ? 0 : 25));
        TEST_REQUIRE(warm.at("committed") == 0 && warm.at("first_commit_ns").is_null());
        TEST_REQUIRE(warm.at("prompt_id_digest") != cold.at("prompt_id_digest"));
        TEST_REQUIRE(expected == s.consumed && model.get_history().second == expected);
    }
    std::cout << "PASS real AutoModel, effort-off mask, first sample once, no EOS forward; live=25 replay=24 cached_after_replay=0\n";

    auto boundary = question(std::string(2024, '7'));
    chat_meta_info_t last;
    last.max_prefill_len = 512;
    std::ostringstream out;
    s.answers = {two[0]};
    const auto heads = s.heads;
    TEST_REQUIRE(model.generate_with_prompt(last, boundary, 4096, out) == "2");
    TEST_REQUIRE(last.prompt_tokens == 2047 && !last.cached_prompt_tokens && last.generated_tokens == 1);
    TEST_REQUIRE(last.stop_reason == MAX_LENGTH_REACHED && model.get_current_context_length() == 2047);
    const auto full = measured();
    TEST_REQUIRE(full.at("prefill_rows") == 2047 && full.at("prefill_tiles") == 64 && full.at("output_budget") == 1);
    TEST_REQUIRE(s.heads == heads + 1 && model.get_history().second == s.consumed);
    const auto before = s.runs;
    auto bad = ask;
    bad.images.push_back("image");
    bad_request(model, bad);
    bad = ask;
    bad.tools = json::array({1});
    bad_request(model, bad);
    bad = ask;
    bad.audios.push_back("audio");
    bad_request(model, bad);
    bad = ask;
    bad.prompt = "plain";
    bad_request(model, bad);
    for (auto flag : {&chat_meta_info_t::text_completion, &chat_meta_info_t::continue_final_message,
                      &chat_meta_info_t::ignore_eos}) {
        chat_meta_info_t invalid;
        invalid.*flag = true;
        bad_request(model, ask, invalid);
    }
    TEST_REQUIRE(before == s.runs && model.get_current_context_length() == 2047);
    std::cout << "PASS 2047+1 in four FLM chunks, one head; excess budget and unsupported requests preserve the resident\n";
}

void rounding(AutoModel& model, Script& s) {
    auto& frontend = dynamic_cast<TextChat&>(model);
    std::stop_source stop;
    const auto blue = model.token_text(104145);
    const auto quote = model.token_text(1);
    s.last_scores = {{1, 18.41814613342285f}, {104145, 18.436691284179688f}};
    auto sample = [&](int count, auto configure) {
        model.clear_context();
        auto ask = question("Hello", count);
        chat_meta_info_t meta;
        s.answers.assign(count, 104145);
        TEST_REQUIRE(frontend.insert_text(meta, ask, stop.get_token(), [&] {
            model.restore_request_settings();
            configure();
        }));
        std::ostringstream out;
        model.generate(meta, count, out, [] { return false; });
        TEST_REQUIRE(measured().at("committed") == count);
        TEST_REQUIRE(s.answers.empty() && meta.generated_tokens == count);
        return out.str();
    };
    TEST_REQUIRE(sample(1, [&] { model.set_temperature(0); }) == blue);
    TEST_REQUIRE(sample(2, [&] { model.set_topk(1); }) == blue + blue);
    TEST_REQUIRE(sample(2, [&] {
        model.set_topk(1);
        model.set_additive_penalties(0.05f, std::nullopt);
    }) == blue + quote);
    TEST_REQUIRE(sample(1, [&] {
        model.set_seed(42);
        model.set_topk(2);
        model.set_topp(1);
        model.set_temperature(0.1f);
    }) == quote);
    s.last_scores.emplace_back(248068, 19.f);
    TEST_REQUIRE(sample(1, [&] { model.set_topk(1); }) == blue);
    s.last_scores.clear();
    model.restore_request_settings();
    model.clear_context();
    std::cout << "PASS F32 prefill and decode, presence penalty, seeded draw and masked peak\n";
}

void cancel(AutoModel& model, Script& s) {
    auto& frontend = dynamic_cast<TextChat&>(model);
    auto ask = question("Hello", 3);
    auto long_turn = question(std::string(900, '7'));
    const auto before = s.heads;
    chat_meta_info_t chunk;
    chunk.max_prefill_len = 512;
    auto initial = s.runs;
    TEST_REQUIRE(!model.insert(chunk, long_turn, [&] { return s.runs != initial; }));
    TEST_REQUIRE(s.consumed.size() == 512 && s.heads == before && chunk.stop_reason == CANCEL_DETECTED);
    const auto partial = measured();
    TEST_REQUIRE(partial.at("status") == "cancelled" && partial.at("prefill_rows") == 512);
    TEST_REQUIRE(partial.at("prefill_ns").is_null());
    TEST_REQUIRE(!model.get_current_context_length() && model.get_history().second.empty());
    std::stop_source source;
    s.cancel = &source;
    initial = s.runs;
    chat_meta_info_t mid;
    TEST_REQUIRE(!frontend.insert_text(mid, long_turn, source.get_token(), [] {}) && source.stop_requested());
    TEST_REQUIRE(s.runs == initial + 1 && s.heads == before && mid.stop_reason == CANCEL_DETECTED);
    TEST_REQUIRE(measured().at("prefill_rows") == 0);
    s.cancel = nullptr;
    std::ostringstream out;
    const int token = model.encode_text("2").at(0);
    chat_meta_info_t early;
    s.answers = {token};
    TEST_REQUIRE(model.insert(early, ask));
    TEST_REQUIRE(measurements.str().empty());
    TEST_REQUIRE(model.generate(early, 3, out, [] { return true; }).empty());
    TEST_REQUIRE(early.stop_reason == CANCEL_DETECTED && !early.generated_tokens && out.str().empty());
    const auto pending = measured();
    TEST_REQUIRE(pending.at("status") == "cancelled" && pending.at("committed") == 0);
    TEST_REQUIRE(!pending.at("first_sample_ns").is_null() && pending.at("first_commit_ns").is_null());
    TEST_REQUIRE(!early.insert_sample_pending && !model.get_current_context_length());
    chat_meta_info_t late;
    s.answers = {token};
    TEST_REQUIRE(model.insert(late, ask));
    const auto decodes = s.decodes;
    TEST_REQUIRE(model.generate(late, 3, out, [&] { return !out.str().empty(); }).empty());
    TEST_REQUIRE(late.stop_reason == CANCEL_DETECTED && out.str() == "2" && s.decodes == decodes);
    TEST_REQUIRE(measured().at("committed") == 1);
    TEST_REQUIRE(!model.get_current_context_length() && model.get_history().second.empty());

    chat_meta_info_t after_head;
    std::ostringstream decoded;
    s.answers = {token, token};
    TEST_REQUIRE(model.insert(after_head, ask));
    TEST_REQUIRE(model.generate(after_head, 3, decoded, [&] { return s.decodes > decodes; }).empty());
    TEST_REQUIRE(s.answers.empty() && s.decodes == decodes + 1 && after_head.stop_reason == CANCEL_DETECTED);
    TEST_REQUIRE(after_head.generated_tokens == 1 && decoded.str() == "2");
    TEST_REQUIRE(measured().at("committed") == 1);
    TEST_REQUIRE(!model.get_current_context_length() && model.get_history().second.empty());

    chat_meta_info_t next;
    next.restore_allowed = true;
    s.answers = {eos};
    model.generate_with_prompt(next, ask, 3, out);
    TEST_REQUIRE(next.stop_reason == EOT_DETECTED && next.generated_tokens == 1 && !next.cached_prompt_tokens);
    TEST_REQUIRE(measured().at("prefix_credited") == 0);
    TEST_REQUIRE(model.get_current_context_length() == 24 && model.get_history().second == s.consumed);
    std::cout << "PASS stop inside step, after 512 prompt rows, before output, after first flush and after decode head; fresh next turn\n";
}

// No HTTP server or transport. Exercise the actual parser, ostream and sink.
struct Wire {
    json result;
    std::vector<json> events;
    int done = 0;
    openai_chat_sink sink;
    explicit Wire(bool stream)
        : sink([this](const json& body) {
            TEST_REQUIRE(result.is_null() && events.empty() && !done);
            result = body;
        }, [this](const json& raw, bool last) {
            const auto frame = raw.get<std::string>();
            TEST_REQUIRE(result.is_null() && !done && frame.starts_with("data: ") && frame.ends_with("\n\n"));
            if (last) {
                TEST_REQUIRE(frame == "data: [DONE]\n\n");
                ++done;
            } else {
                events.push_back(json::parse(frame.substr(6)));
            }
        }, true) {
        sink.on_begin({"fixture:local", stream});
    }
    void failure(auto&& action, int status, bool cleared) {
        try {
            action();
            throw std::runtime_error("expected model error");
        } catch (const ModelRequestError& e) {
            sink.on_error({e.http_code(), e.type(), e.what(), e.param(), e.session_cleared()});
        }
        const auto& body = result.is_null() ? events.at(1) : result;
        TEST_REQUIRE(body.size() == 1 && body.at("error").at("code") == status);
        TEST_REQUIRE(body.at("error").at("session_cleared") == cleared);
        TEST_REQUIRE(body.at("error").at("type") == flm::error_model::default_type_for(status));
    }
};

void replay_guard(AutoModel& model, Script& s) {
    auto& frontend = dynamic_cast<TextChat&>(model);
    const int token = model.encode_text("2").at(0);
    auto input = question("Hello", 2);
    std::ostringstream out;
    for (int turn = 0; turn < 2; ++turn) {
        chat_meta_info_t meta;
        meta.restore_allowed = true;
        s.answers = {token, eos};
        TEST_REQUIRE(model.generate_with_prompt(meta, input, 2, out) == "2");
        TEST_REQUIRE(measured().at("prefix_credited") == (turn ? 25 : 0));
        if (turn) TEST_REQUIRE(meta.cached_prompt_tokens == 25);
        input.messages.push_back({{"role", "assistant"}, {"content", turn ? "3" : "2"}});
        input.messages.push_back({{"role", "user"}, {"content", "And now?"}});
    }
    // The third request diverges after the second prompt's checkpoint.
    // Replaying it must include the decode of the first assistant reply.
    input.requested_max_new_tokens = 1;
    const auto replay = s.replay;
    int changes = 0;
    std::stop_source source;
    // With restore explicitly disabled, the same request needs only prefill.
    chat_meta_info_t fresh;
    s.answers = {eos};
    TEST_REQUIRE(frontend.insert_text(fresh, input, source.get_token(), [&] { ++changes; }));
    TEST_REQUIRE(model.generate(fresh, 1, out).empty() && fresh.generated_tokens == 1);
    TEST_REQUIRE(measured().at("replayed") == 0);
    TEST_REQUIRE(changes == 1 && !fresh.cached_prompt_tokens && s.replay == replay);
    std::cout << "PASS live continuation keeps its prefix; no replay when restore is disabled\n";
}

void protocol(AutoModel& model, Script& s, const std::vector<int>& reply, const std::string& visible,
              bool coalesce = false) {
    auto& frontend = dynamic_cast<TextChat&>(model);
    const auto count = static_cast<int>(reply.size());
    const bool stopped = reply.back() == eos;
    const auto finish = stopped ? "stop" : "length";
    for (bool stream : {false, true}) {
        Wire wire(stream);
        auto& sink = wire.sink;
        chat_meta_info_t meta;
        auto input = question("Hello", count);
        s.answers.assign(reply.begin(), reply.end());
        std::stop_source source;
        int changes = 0;
        const auto before = s.runs;
        TEST_REQUIRE(frontend.insert_text(meta, input, source.get_token(), [&] {
            TEST_REQUIRE(before == s.runs);
            model.restore_request_settings();
            model.set_topk(1);
            TEST_REQUIRE(model.configure_parameter("reasoning_effort", std::string("none")));
            ++changes;
        }));
        TEST_REQUIRE(changes == 1);
        const auto& format = model.get_chat_format();
        const auto prefix = chat_format_prefill(format, meta.prompt_tail);
        chat_parse_options opts;
        opts.parse_tool_calls = false;
        chat_turn_ostream out(format, opts, sink);
        out.start(prefix);
        sink.on_start({meta.prompt_tokens, meta.cached_prompt_tokens, {}});
        std::ostringstream discard;
        const auto text = model.generate(meta, count, stream && !coalesce ? static_cast<std::ostream&>(out) : discard);
        if (stream && coalesce) out << discard.str() << std::flush;
        const auto row = measured();
        const auto pads = std::ranges::count(reply, 248044);
        TEST_REQUIRE(row.at("status") == "ok" && row.at("generated") == count && row.at("pad") == pads);
        TEST_REQUIRE(row.at("committed") == count - pads - stopped);
        TEST_REQUIRE(meta.stop_reason == (stopped ? EOT_DETECTED : MAX_LENGTH_REACHED));
        TEST_REQUIRE(s.answers.empty() && meta.generated_tokens == count);
        TEST_REQUIRE(s.consumed == model.get_history().second && s.consumed.size() == 23 + reply.size());
        TEST_REQUIRE(std::equal(reply.begin(), reply.end() - 1, s.consumed.begin() + 24));
        TEST_REQUIRE(text.find("<|endoftext|>") == std::string::npos);
        TEST_REQUIRE(text == visible);
        const auto message = stream ? out.finish() : chat_parse(format, prefix + text, false, opts);
        TEST_REQUIRE(message.content == visible && message.reasoning.empty() && message.tool_calls.empty());
        chat_turn_end end;
        end.finish = meta.stop_reason == EOT_DETECTED ? chat_finish::STOP : chat_finish::LENGTH;
        end.message = &message;
        end.prompt_tokens = meta.prompt_tokens;
        end.cached_prompt_tokens = meta.cached_prompt_tokens;
        end.generated_tokens = meta.generated_tokens;
        end.context_tokens = model.get_current_context_length();
        end.context_capacity = model.get_max_length();
        end.prefill_duration = meta.prefill_duration;
        end.decoding_duration = meta.decoding_duration;
        sink.on_end(end);
        const auto& events = wire.events;
        const auto& result = wire.result;
        if (stream) {
            TEST_REQUIRE(wire.done == 1 && result.is_null() && events.size() == 3);
            TEST_REQUIRE(events[0].at("choices")[0].at("delta").at("content") == visible);
            TEST_REQUIRE(events[1].at("choices")[0].at("finish_reason") == finish);
            TEST_REQUIRE(events[2].at("choices").empty() && events[2].at("usage").at("active_kv_tokens") == 23 + count);
        } else {
            TEST_REQUIRE(!wire.done && events.empty() && result.at("object") == "chat.completion");
            TEST_REQUIRE(result.at("choices")[0].at("message").at("content") == visible);
            TEST_REQUIRE(result.at("choices")[0].at("finish_reason") == finish);
        }
        const auto& usage = (stream ? events.back() : result).at("usage");
        TEST_REQUIRE(usage.at("prompt_tokens") == 24 && usage.at("completion_tokens") == count);
        TEST_REQUIRE(usage.at("total_tokens") == 24 + count && end.context_tokens == 23 + count);
        TEST_REQUIRE(usage.at("prompt_tokens_details").at("cached_tokens") == 0);
        TEST_REQUIRE(!usage.contains("flm_prefix_cache"));
    }
}

void stops(AutoModel& model, Script& s) {
    constexpr int pad = 248044;
    const int token = model.encode_text("2").at(0);
    protocol(model, s, {eos}, "");
    protocol(model, s, {token, token, token, token, token, eos}, "22222", true);
    protocol(model, s, {pad, token, pad, eos}, "2");
    // Only visible content is echoed by a client. Never credit the hidden PADs
    // as a matching live prefix or resample the restored prompt.
    auto next = question("Hello", 1);
    next.messages.push_back({{"role", "assistant"}, {"content", "2"}});
    next.messages.push_back({{"role", "user"}, {"content", "And now?"}});
    const auto expected = model.encode_text(model.apply_chat_template(next.messages));
    const auto replay = s.replay;
    chat_meta_info_t meta;
    meta.restore_allowed = true;
    std::ostringstream out;
    s.answers = {eos};
    TEST_REQUIRE(model.generate_with_prompt(meta, next, 1, out).empty() && out.str().empty());
    TEST_REQUIRE(s.replay == replay + 24 && !meta.cached_prompt_tokens && meta.generated_tokens == 1);
    TEST_REQUIRE(measured().at("replayed") == 24);
    TEST_REQUIRE(s.consumed == expected && model.get_history().second == expected);
    protocol(model, s, {pad, pad}, "");
    std::cout << "PASS JSON and SSE: sole EOS; PAD consumed, not printed; replay=24 cached=0; PAD-only cap=length\n";
    protocol(model, s, {token, eos}, "2");
    std::cout << "PASS native JSON and SSE sinks, one content delta and DONE, usage=24+2 active=25 (no HTTP)\n";
}

void errors(AutoModel& model, Script& s) {
    auto input = question("Hello", 2);
    const auto before = s.runs;
    const auto resident = model.get_history().second;
    auto& frontend = dynamic_cast<TextChat&>(model);
    std::stop_source source;
    int changes = 0;
    auto configure = [&] { ++changes; };
    TEST_REQUIRE(frontend.generation_available());
    {
        Wire wire(true);
        auto request = question(std::string(2024, '7'), 2);
        chat_meta_info_t denied;
        wire.failure([&] { frontend.insert_text(denied, request, source.get_token(), configure); }, 400, false);
        TEST_REQUIRE(measured().at("status") == "failed");
        TEST_REQUIRE(changes == 0 && !wire.done && wire.events.empty() && wire.result.is_object());
        TEST_REQUIRE(before == s.runs && model.get_history().second == resident && resident.size() == 25);
    }
    source.request_stop();
    chat_meta_info_t cancelled;
    TEST_REQUIRE(!frontend.insert_text(cancelled, input, source.get_token(), configure));
    TEST_REQUIRE(measured().at("status") == "cancelled");
    TEST_REQUIRE(cancelled.stop_reason == CANCEL_DETECTED && changes == 0 && model.get_history().second == resident);
    s.halted = true;
    Wire both(true);
    chat_meta_info_t blocked;
    TEST_REQUIRE(!frontend.generation_available());
    both.failure([&] { frontend.insert_text(blocked, input, source.get_token(), configure); }, 500, false);
    TEST_REQUIRE(measured().at("status") == "failed");
    TEST_REQUIRE(changes == 0 && model.get_history().second == resident);
    s.halted = false;
    std::cout << "PASS an over-budget prompt, a queued stop and a stopping server change neither settings nor state\n";
    // A stop after prefill must not publish the pending sample or invite an
    // automatic retry of a turn that already changed state.
    Wire stopped(true);
    chat_meta_info_t late;
    s.answers = {model.encode_text("2").at(0)};
    TEST_REQUIRE(model.insert(late, input));
    s.halted = true;
    std::ostringstream discard;
    stopped.failure([&] { model.generate(late, 2, discard); }, 500, true);
    TEST_REQUIRE(measured().at("status") == "failed");
    TEST_REQUIRE(discard.str().empty() && !late.generated_tokens && !model.get_current_context_length());
    TEST_REQUIRE(!stopped.done && stopped.events.empty() && stopped.result.is_object());
    s.halted = false;

    Wire interrupted(false);
    chat_meta_info_t pending;
    std::stop_source client;
    s.answers = {model.encode_text("2").at(0)};
    TEST_REQUIRE(frontend.insert_text(pending, input, client.get_token(), configure));
    client.request_stop();
    s.halted = true;
    interrupted.failure([&] { model.generate(pending, 2, discard, [] { return true; }); }, 500, true);
    TEST_REQUIRE(measured().at("status") == "failed");
    TEST_REQUIRE(discard.str().empty() && !pending.generated_tokens && !model.get_current_context_length());
    s.halted = false;
    std::cout << "PASS simultaneous client and hard stop: 500 before settings and before first sample\n";

    Wire wire(true);
    chat_meta_info_t meta;
    s.answers = {model.encode_text("2").at(0)};
    TEST_REQUIRE(model.insert(meta, input));
    const auto runs = s.runs;
    const auto& format = model.get_chat_format();
    chat_parse_options opts;
    opts.parse_tool_calls = false;
    chat_turn_ostream out(format, opts, wire.sink);
    out.start(chat_format_prefill(format, meta.prompt_tail));
    wire.sink.on_start({meta.prompt_tokens, meta.cached_prompt_tokens, {}});
    s.uncertain = true;
    wire.failure([&] { model.generate(meta, 2, out); }, 500, true);
    const auto failure = measured();
    TEST_REQUIRE(failure.at("status") == "failed" && failure.at("committed") == 1);
    TEST_REQUIRE(wire.result.is_null() && wire.done == 1 && wire.events.size() == 2);
    TEST_REQUIRE(wire.events[0].at("choices")[0].at("delta").at("content") == "2");
    TEST_REQUIRE(!model.get_current_context_length());
    TEST_REQUIRE(!frontend.generation_available());
    model.clear_context();
    chat_meta_info_t again;
    RequireContains(RequireThrows<ModelRequestError>([&] { model.insert(again, input); }), "poisoned");
    TEST_REQUIRE(s.runs == runs + 1);
    std::cout << "PASS late stop before sample; uncertain after SSE: one delta, one 500, one DONE, no retry or reuse\n";
}
} // namespace

int main(int argc, char** argv) try {
    TEST_REQUIRE(argc == 2);
    const auto payload = json::parse(std::cin);
    std::string folder;
    Script script;
    int preparations = 0, opens = 0;
    flm::file_access::SetOpenObserver([&](const auto&) { ++opens; });
    auto& registry = flm::backend::BackendRegistry::instance();
    registry.register_backend("demo", "flm", [](const auto&) -> std::unique_ptr<flm::backend::ModelBackend> {
        throw std::runtime_error("unexpected fallback");
    });
    Frontend::register_pair([&](const auto& ctx) {
        TEST_REQUIRE(!ctx.npu && !ctx.device && !ctx.config && !ctx.tokenizer_config);
        TEST_REQUIRE(ctx.model_path == folder && ctx.frontend_provider == "flm-adaptive-hip");
        Files files;
        return Frontend::prepare(ctx, [&] {
            files = std::make_shared<PackageFiles>(ctx.model_path);
            return files;
        }, [&](Files held) {
            ++preparations;
            TEST_REQUIRE(files == held);
            return std::make_unique<Generation>(Generation{std::move(held), script});
        });
    }, &measurements);
    auto& frontends = flm::frontend::FrontendRegistry::instance();
    TEST_REQUIRE(registry.has_provider("qwen4", "adaptive-moe", "flm-adaptive-hip"));
    RequireThrows<std::invalid_argument>([&] { frontends.create("qwen4", &script, "flm-adaptive-hip"); });
    json info;
    auto models = model_list::for_single_local(registry.backend_ids(), registry.provider_inventory());
    program_args_t args;
    std::tie(folder, info) = discover(argv[1], payload.at("catalog").get<std::string>(), frontends, models, args);
    const auto family = info.at("details").at("family").get<std::string>();
    const auto provider = frontends.generation_provider(family, info.at("frontend_provider").get<std::string>());
    auto model = frontends.create(family, nullptr, provider);
    TEST_REQUIRE(opens == 7 && !preparations);
    opens = 0;
    std::cout << "PASS single local catalog and alias, seven metadata opens, no provider fallback, GPU text only 2048\n";
    const auto load = [&] { model->load_model(folder, info); };
    RequireThrows<std::invalid_argument>(load);
    model->set_server_mode(true);
    for (auto key : {"backend_provider", "frontend_provider"}) {
        auto wrong = info;
        wrong[key] = "builtin";
        RequireThrows<std::invalid_argument>([&] { model->load_model(folder, wrong); });
    }
    RequireThrows<std::runtime_error>([&] { model->load_model(folder, info, -1, false, "flm"); });
    RequireThrows<std::invalid_argument>([&] { model->load_model(folder, info, 4096); });
    RequireThrows<std::invalid_argument>([&] { model->load_model(folder, info, -1, true); });
    model->set_prefix_limits(-1, 2);
    RequireThrows<std::invalid_argument>(load);
    model->set_prefix_limits(-1, 0);
    TEST_REQUIRE(!opens && !preparations);
    args.prefill_chunk_len = 512;
    const auto startup = [&] { return load_local_chat(models, args, nullptr); };
    if (payload.at("expect_conflict").get<bool>()) {
        RequireContains(RequireThrows<std::invalid_argument>(startup), "conflicting Qwen4 stop IDs");
        TEST_REQUIRE(!preparations && model->backend_id().empty());
        std::cout << "PASS conflicting stop IDs refused before decoder preparation\n";
        return 0;
    }
    auto owner = startup();
    TEST_REQUIRE(preparations == 1 && opens == 7 && owner.prefill_chunk == 512);
    TEST_REQUIRE(owner.selection.backend == "adaptive-moe" && owner.selection.provider == provider);
    model = std::move(owner.engine);
    const auto warm = resolve_local_chat(models, args.model_tag, args.model_tag, "adaptive-moe");
    TEST_REQUIRE(warm.selection.provider == provider && opens == 7 && preparations == 1);
    std::cout << "PASS dedicated startup and warm selection, one paired owner, no auxiliary or sentinel fallback\n";
    RequireThrows<std::invalid_argument>(load);
    RequireThrows<ModelRequestError>([&] { model->configure_parameter("enable_think", true); });
    RequireThrows<ModelRequestError>([&] { model->configure_parameter("reasoning_effort", std::string("high")); });
    TEST_REQUIRE(model->configure_parameter("reasoning_effort", std::string("off")));
    std::cout << "PASS paired registries, seven early denials before file open, one prepare, no path tokenizer\n";
    turns(*model, script);
    rounding(*model, script);
    cancel(*model, script);
    replay_guard(*model, script);
    stops(*model, script);
    errors(*model, script);
    model.reset();
    script.uncertain = false;
    // Separate host owners, never simultaneously live. The ordinary owner
    // must give the same reply with no telemetry; a bad readout on a new
    // metered owner must not erase the already completed tile.
    for (bool enabled : {false, true}) {
        Frontend fresh(enabled ? &measurements : nullptr);
        fresh.set_server_mode(true);
        fresh.load_model(folder, info, -1, false, "adaptive-moe");
        fresh.set_topk(1);
        auto ask = question("Hello", 2);
        chat_meta_info_t meta;
        std::ostringstream out;
        if (!enabled) {
            script.answers = {fresh.encode_text("2").at(0), eos};
            TEST_REQUIRE(fresh.generate_with_prompt(meta, ask, 2, out) == "2" && out.str() == "2");
            TEST_REQUIRE(measurements.str().empty() && meta.generated_tokens == 2);
        } else {
            script.answers = {eos};
            script.last_scores = {{1, std::numeric_limits<float>::infinity()}};
            RequireThrows<ModelRequestError>([&] { fresh.generate_with_prompt(meta, ask, 2, out); });
            const auto failed = measured(true);
            TEST_REQUIRE(failed.at("status") == "failed" && failed.at("prefill_rows") == 24);
            TEST_REQUIRE(failed.at("prefill_ns").is_null() && failed.at("committed") == 0);
        }
    }
    flm::file_access::SetOpenObserver({});
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
