/// \file test_cli_switches.cpp
/// \brief --think, --tools, --auto-model, --timestamps and serve's second model tag on the command line: what
///        parse_options accepts and refuses; the timed segment lines flm run --timestamps prints; and how /input sorts a file (audio, UTF-8 text)
/// \note parse_options needs Boost program_options, so this test builds only where Boost is installed (CI installs it).
#include "program_args.hpp"
#include "utils/vm_args.hpp"
#include "../phi4_core/test_support.hpp"
#include "../../runner/segment_printer.hpp"
#include "../../runner/input_file.hpp"

#include <initializer_list>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

/// \brief run parse_options on these words, as if typed on the command line (the first word is the program name)
bool parse(const std::vector<const char*>& words, program_args_t& out) {
    std::vector<std::string> storage(words.begin(), words.end());
    std::vector<char*> argv;
    for (auto& word : storage) argv.push_back(word.data());
    argv.push_back(nullptr);
    return arg_utils::parse_options(static_cast<int>(storage.size()), argv.data(), out);
}

void test_on_off_values_are_read_case_insensitively() {
    for (const char* text : {"on", "ON", "On", "true", "TRUE", "1"}) {
        std::optional<bool> value;
        TEST_REQUIRE(parse_on_off(text, value));
        TEST_REQUIRE(value == std::optional<bool>(true));
    }
    for (const char* text : {"off", "OFF", "false", "False", "0"}) {
        std::optional<bool> value;
        TEST_REQUIRE(parse_on_off(text, value));
        TEST_REQUIRE(value == std::optional<bool>(false));
    }
}

void test_other_values_are_refused() {
    for (const char* text : {"", "yes", "no", "2", "onn", " on"}) {
        std::optional<bool> value;
        TEST_REQUIRE(!parse_on_off(text, value));
        TEST_REQUIRE(!value.has_value());
    }
}

void test_think_without_model_dir_is_refused() {
    program_args_t args;
    TEST_REQUIRE(!parse({"flm", "run", "--think", "on"}, args));
    TEST_REQUIRE(!args.think_override.has_value());
}

void test_tools_without_model_dir_is_refused() {
    program_args_t args;
    TEST_REQUIRE(!parse({"flm", "run", "qwen3:1.7b", "--tools", "off"}, args));
    TEST_REQUIRE(!args.tools_override.has_value());
}

void test_a_value_other_than_on_or_off_is_refused() {
    program_args_t args;
    TEST_REQUIRE(!parse({"flm", "run", "--model-dir", "./pkg", "--family", "qwen3", "--think", "maybe"}, args));
    TEST_REQUIRE(!args.think_override.has_value());
}

void test_on_and_off_are_taken_into_the_overrides() {
    program_args_t args;
    TEST_REQUIRE(parse({"flm", "run", "--model-dir", "./pkg", "--family", "qwen3", "--think", "on", "--tools", "off"},
                       args));
    TEST_REQUIRE(args.think_override == std::optional<bool>(true));
    TEST_REQUIRE(args.tools_override == std::optional<bool>(false));
}

void test_without_the_flags_the_template_decides() {
    program_args_t args;
    TEST_REQUIRE(parse({"flm", "run", "--model-dir", "./pkg", "--family", "qwen3"}, args));
    TEST_REQUIRE(!args.think_override.has_value());
    TEST_REQUIRE(!args.tools_override.has_value());
}

void test_auto_model_flags() {
    // Default off; --decision alone never enables routing.
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", "--decision", "d3:mini"}, args));
        TEST_REQUIRE(!args.auto_model);
        TEST_REQUIRE(args.auto_models.empty());
    }
    // Serve with --auto-model and optional --auto-models.
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", "--auto-model"}, args));
        TEST_REQUIRE(args.auto_model);
        TEST_REQUIRE(args.auto_models.empty());
    }
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", "--auto-model", "--auto-models", "qwen3.5:4b,qwen3.5-oga-hipep:9b"}, args));
        TEST_REQUIRE(args.auto_model);
        TEST_REQUIRE(args.auto_models == "qwen3.5:4b,qwen3.5-oga-hipep:9b");
    }
    // --auto-models without --auto-model is refused.
    {
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", "serve", "--auto-models", "qwen3.5:4b"}, args));
    }
    // Non-serve commands refuse --auto-model and --auto-models (including early-return commands).
    for (const char* cmd : {"run", "bench", "list", "pull", "validate", "version"}) {
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", cmd, "--auto-model"}, args));
        program_args_t args2;
        TEST_REQUIRE(!parse({"flm", cmd, "--auto-model", "--auto-models", "qwen3.5:4b"}, args2));
    }
    // --help keeps precedence; --version with --auto-model is refused.
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", "--auto-model", "--help"}, args));
        TEST_REQUIRE(args.command == "help");
    }
    {
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", "serve", "--auto-model", "--version"}, args));
    }
    // Empty list, empty elements, and recursive 'auto' alias are refused.
    for (const char* bad : {"", "   ", ",qwen3.5:4b", "qwen3.5:4b,", "qwen3.5:4b,,llama3.2:1b", "auto", "qwen3.5:4b,auto"}) {
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", "serve", "--auto-model", "--auto-models", bad}, args));
    }
    // WP-75: 'flm serve auto' is shorthand for 'flm serve --auto-model' (and composes with --auto-models / --decision),
    // while plain 'flm serve' remains default-off and non-serve commands do not rewrite positional 'auto'.
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve"}, args));
        TEST_REQUIRE(!args.auto_model);
        TEST_REQUIRE(args.model_tag == "model-faker");
    }
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", "auto"}, args));
        TEST_REQUIRE(args.auto_model);
        TEST_REQUIRE(args.model_tag == "model-faker");
    }
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", "auto", "--auto-models", "qwen3.5:4b", "--decision", "d3:mini"}, args));
        TEST_REQUIRE(args.auto_model);
        TEST_REQUIRE(args.model_tag == "model-faker");
        TEST_REQUIRE(args.auto_models == "qwen3.5:4b");
        TEST_REQUIRE(args.decision == "d3:mini");
    }
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", "auto", "--model-dir", "./pkg", "--family", "qwen3.5"}, args));
        TEST_REQUIRE(args.auto_model);
        TEST_REQUIRE(args.model_tag == "model-faker");
        TEST_REQUIRE(args.model_dir == "./pkg" && args.family == "qwen3.5");
    }
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "run", "auto"}, args));
        TEST_REQUIRE(!args.auto_model);
        TEST_REQUIRE(args.model_tag == "auto");
    }
    // Positional 'auto' cannot be paired with a second positional model tag (use '--auto-model <tag>' instead).
    for (const auto& words : std::vector<std::vector<const char*>>{
             {"flm", "serve", "auto", "qwen3:0.6b"},
             {"flm", "serve", "qwen3:0.6b", "auto"}}) {
        std::ostringstream err_buf;
        auto* old_cerr = std::cerr.rdbuf(err_buf.rdbuf());
        program_args_t args;
        const bool ok = parse(words, args);
        std::cerr.rdbuf(old_cerr);
        TEST_REQUIRE(!ok);
        TEST_REQUIRE(err_buf.str().find("flm serve --auto-model <tag>") != std::string::npos);
    }
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", "--auto-model", "qwen3:0.6b"}, args));
        TEST_REQUIRE(args.auto_model);
        TEST_REQUIRE(args.model_tag == "qwen3:0.6b");
    }
}

void test_serve_takes_two_models() {
    constexpr const char* npu = "qwen3.5:4b";
    constexpr const char* gpu = "qwen3.5-oga-hipep:9b";
    const auto both = [](const std::vector<const char*>& words) {
        program_args_t args;
        TEST_REQUIRE(parse(words, args));
        TEST_REQUIRE(args.command == "serve" && args.max_loaded_models == 2);
        TEST_REQUIRE(args.model_tag == "qwen3.5:4b" && args.second_model_tag == "qwen3.5-oga-hipep:9b");
        TEST_REQUIRE(args.tts_text.empty());
        return args;
    };
    both({"flm", "serve", npu, gpu});
    both({"flm", "serve", npu, gpu, "--max-loaded-models", "2"});
    TEST_REQUIRE(both({"flm", "serve", "--port", "8000", npu, gpu}).port == 8000);
    TEST_REQUIRE(both({"flm", "serve", npu, "-p", "8000", gpu}).port == 8000);
    TEST_REQUIRE(both({"flm", "serve", npu, gpu, "--port", "8000"}).port == 8000);
    TEST_REQUIRE(both({"flm", "serve", npu, "--modelscope", "1", gpu}).modelscope);
    TEST_REQUIRE(both({"flm", "serve", npu, gpu, "--modelscope"}).modelscope);
    const auto flags = both({"flm", "serve", npu, "-c", "8192", "--host", "0.0.0.0", "--cors", "0", gpu, "--cors-origins",
                             "http://nas:3000", "--q-len", "4", "--socket", "20", "--pmode", "balanced",
                             "--kv-spill-dir", "spill"});
    TEST_REQUIRE(flags.ctx_length == 8192 && flags.host == "0.0.0.0" && !flags.cors && flags.max_npu_queue == 4);
    const auto beside = both({"flm", "serve", npu, gpu, "--embed", "embed-gemma:300m", "--asr", "whisper-v3:turbo",
                              "--tts", "qwen3-tts:1.7b-customvoice", "--decision", "d3:mini", "--auto-model",
                              "--auto-models", "qwen3.5:4b,qwen3.5-oga-hipep:9b"});
    TEST_REQUIRE(beside.embed && beside.asr && beside.auto_model && beside.decision == "d3:mini");
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", gpu, npu}, args));
        TEST_REQUIRE(args.model_tag == gpu && args.second_model_tag == npu);
    }
    for (const auto& words : std::vector<std::vector<const char*>>{
             {"flm", "serve", npu, gpu, "--max-loaded-models", "1"},
             {"flm", "serve", npu, gpu, "--model-dir", "./pkg", "--family", "qwen3"},
             {"flm", "serve", npu, gpu, "llama3.2:1b"},
             {"flm", "serve", "auto", gpu}, {"flm", "serve", npu, "auto"},
             {"flm", "serve", "model-faker", gpu}, {"flm", "serve", npu, "model-faker"},
             {"flm", "serve", "", gpu}, {"flm", "serve", npu, ""}}) {
        program_args_t args;
        TEST_REQUIRE(!parse(words, args));
    }
    for (const char* flag : {"--help", "--version"}) {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", npu, gpu, flag}, args));
        TEST_REQUIRE(args.command == flag + 2);
    }
    // One model, or none, is what it was.
    for (const auto& words : std::vector<std::vector<const char*>>{{"flm", "serve", npu}, {"flm", "serve"}}) {
        program_args_t args;
        TEST_REQUIRE(parse(words, args));
        TEST_REQUIRE(args.max_loaded_models == 1 && args.second_model_tag.empty());
    }
}

void test_a_third_word_is_refused_elsewhere() {
    for (const char* cmd : {"run", "pull", "check", "bench", "list", "remove", "validate", "uninstall", "port"}) {
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", cmd, "qwen3.5:4b", "qwen3.5-oga-hipep:9b"}, args));
    }
    program_args_t args;
    TEST_REQUIRE(parse({"flm", "tts", "qwen3-tts:1.7b-customvoice", "Hello there."}, args));
    TEST_REQUIRE(args.tts_text == "Hello there." && args.second_model_tag.empty() && args.max_loaded_models == 1);
    program_args_t no_text;
    TEST_REQUIRE(!parse({"flm", "tts", "qwen3-tts:1.7b-customvoice", ""}, no_text));
}

void test_timestamps_flag() {
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "run", "llama3.2:1b", "-a", "whisper:medium"}, args));
        TEST_REQUIRE(!args.timestamps);
    }
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "run", "llama3.2:1b", "-a", "whisper:medium", "--timestamps"}, args));
        TEST_REQUIRE(args.timestamps);
    }
    for (const char* cmd : {"serve", "bench", "list", "pull", "version"}) {
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", cmd, "--timestamps"}, args));
    }
    {
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", "run", "llama3.2:1b", "--timestamps", "--version"}, args));
    }
}

void test_segment_clock_and_line() {
    TEST_REQUIRE(transcript::cli_clock(0.0) == "00:00.000");
    TEST_REQUIRE(transcript::cli_clock(3.42) == "00:03.420");
    TEST_REQUIRE(transcript::cli_clock(754.0005) == "12:34.001");
    TEST_REQUIRE(transcript::cli_clock(3725.5) == "01:02:05.500");
    TEST_REQUIRE(transcript::cli_line({1.5, 3.0, " Bye."}) == "[00:01.500 --> 00:03.000]  Bye.");
}

void test_plain_text_drops_only_the_time_stamps() {
    TEST_REQUIRE(transcript::strip_time_stamps("<|0.00|> Hello.<|1.50|><|1.50|> Bye.<|3.00|>") == " Hello. Bye.");
    TEST_REQUIRE(transcript::strip_time_stamps(" no stamps <|x|>") == " no stamps <|x|>");
    TEST_REQUIRE(transcript::strip_time_stamps("<|28.00|> cut off") == " cut off");
    TEST_REQUIRE(transcript::strip_time_stamps("").empty());
}

void test_segments_print_once_the_next_one_starts() {
    std::ostringstream out;
    transcript::SegmentPrinter printer(out, 4.0);
    std::ostream generate_stream(&printer);
    generate_stream << "<|0.00|>" << std::flush << " Hello" << std::flush << "." << std::flush;
    generate_stream << "<|1.50|>" << std::flush << "<|1.50|>" << std::flush;
    TEST_REQUIRE(out.str().empty());
    generate_stream << " Bye." << std::flush;
    TEST_REQUIRE(out.str() == "[00:00.000 --> 00:01.500]  Hello.\n");
    printer.finish();
    TEST_REQUIRE(out.str() == "[00:00.000 --> 00:01.500]  Hello.\n[00:01.500 --> 00:04.000]  Bye.\n");
    printer.finish();
    TEST_REQUIRE(out.str() == "[00:00.000 --> 00:01.500]  Hello.\n[00:01.500 --> 00:04.000]  Bye.\n");
}

void test_streamed_lines_match_the_whole_transcript() {
    const std::string output = "<|0.00|> One.<|2.00|><|2.00|> Two \xC3<|3.00|>\xA9.<|5.20|><|25.00|> end<|31.00|>";
    std::ostringstream streamed;
    transcript::SegmentPrinter printer(streamed, 30.0);
    std::ostream generate_stream(&printer);
    for (char c : output) {
        generate_stream << c << std::flush;
    }
    printer.finish();
    std::string expected;
    for (const transcript::Segment& segment : transcript::split_segments(output, 30.0)) {
        expected += transcript::cli_line(segment) + "\n";
    }
    TEST_REQUIRE(streamed.str() == expected);
    TEST_REQUIRE(expected.find("[00:25.000 --> 00:30.000]  end\n") != std::string::npos);
}

void test_input_audio_by_extension() {
    for (const char* name : {"a.wav", "a.flac", "a.mp3", "a.ogg", "a.oga", "a.opus", "a.webm", "a.mka", "a.aiff",
                             "a.m4a", "C:\\clips\\A.FLAC", "/tmp/x.y/clip.Opus"}) {
        TEST_REQUIRE(cli_input::is_audio_file(name));
    }
    for (const char* name : {"notes.txt", "a.wav.txt", "wavfile", "dir.flac/readme", "a.jpg", "a.", ".mp3x", ""}) {
        TEST_REQUIRE(!cli_input::is_audio_file(name));
    }
    TEST_REQUIRE(cli_input::extension("/a.b/c") == "");
    TEST_REQUIRE(cli_input::extension("Clip.WAV") == "wav");
}

void test_input_text_must_be_utf8() {
    TEST_REQUIRE(cli_input::is_utf8(""));
    TEST_REQUIRE(cli_input::is_utf8("plain ascii\n"));
    TEST_REQUIRE(cli_input::is_utf8("caf\xC3\xA9 \xE4\xB8\xAD \xF0\x9F\x98\x80"));
    TEST_REQUIRE(cli_input::is_utf8("\xEF\xBB\xBFwith a BOM"));
    TEST_REQUIRE(cli_input::is_utf8(std::string("nul\0inside", 11)));
    TEST_REQUIRE(!cli_input::is_utf8(std::string("fLaC\x00\x00\x00\x22\x12\x00\x12\x00\xFF", 13)));
    TEST_REQUIRE(!cli_input::is_utf8("\x80 stray continuation"));
    TEST_REQUIRE(!cli_input::is_utf8("cut \xE4\xB8"));
    TEST_REQUIRE(!cli_input::is_utf8("\xC0\xAF overlong"));
    TEST_REQUIRE(!cli_input::is_utf8("\xE0\x80\xAF overlong"));
    TEST_REQUIRE(!cli_input::is_utf8("\xED\xA0\x80 surrogate"));
    TEST_REQUIRE(!cli_input::is_utf8("\xF4\x90\x80\x80 above U+10FFFF"));
    TEST_REQUIRE(!cli_input::is_utf8("latin-1 caf\xE9"));
}

}  // namespace

int main() {
    RunTest(test_on_off_values_are_read_case_insensitively, "on/off values are read case-insensitively");
    RunTest(test_other_values_are_refused, "other values are refused");
    RunTest(test_think_without_model_dir_is_refused, "--think without --model-dir is refused");
    RunTest(test_tools_without_model_dir_is_refused, "--tools without --model-dir is refused");
    RunTest(test_a_value_other_than_on_or_off_is_refused, "--think with a value other than on/off is refused");
    RunTest(test_on_and_off_are_taken_into_the_overrides, "--think on and --tools off become the overrides");
    RunTest(test_without_the_flags_the_template_decides, "without the flags the template decides");
    RunTest(test_auto_model_flags, "--auto-model and --auto-models parse and validation");
    RunTest(test_serve_takes_two_models, "serve takes a second model tag wherever the flags stand");
    RunTest(test_a_third_word_is_refused_elsewhere, "a second model tag is refused where it means nothing");
    RunTest(test_timestamps_flag, "--timestamps is off by default and only taken by run");
    RunTest(test_segment_clock_and_line, "segment lines use openai-whisper's MM:SS.mmm clock");
    RunTest(test_plain_text_drops_only_the_time_stamps, "the plain text drops only the timestamps");
    RunTest(test_segments_print_once_the_next_one_starts, "a segment prints once the next one starts");
    RunTest(test_streamed_lines_match_the_whole_transcript, "streamed lines match the whole transcript's segments");
    RunTest(test_input_audio_by_extension, "/input sends every decoder format (and .m4a) to the audio path");
    RunTest(test_input_text_must_be_utf8, "/input takes a text file only when it is UTF-8");
    RunTest([] {
        program_args_t def_args;
        TEST_REQUIRE(parse({"flm", "serve"}, def_args));
        TEST_REQUIRE(def_args.hot_context_protect_tokens == 32768);
        TEST_REQUIRE(def_args.hot_context_idle_ttl == 3600);

        program_args_t custom_args;
        TEST_REQUIRE(parse({"flm", "serve", "--hot-context-protect-tokens", "65536", "--hot-context-idle-ttl", "15"}, custom_args));
        TEST_REQUIRE(custom_args.hot_context_protect_tokens == 65536);
        TEST_REQUIRE(custom_args.hot_context_idle_ttl == 15);

        program_args_t zero_args;
        TEST_REQUIRE(parse({"flm", "serve", "--hot-context-protect-tokens", "0", "--hot-context-idle-ttl", "0"}, zero_args));
        TEST_REQUIRE(zero_args.hot_context_protect_tokens == 0);
        TEST_REQUIRE(zero_args.hot_context_idle_ttl == 0);

        program_args_t neg1, neg2;
        TEST_REQUIRE(!parse({"flm", "serve", "--hot-context-protect-tokens", "-1"}, neg1));
        TEST_REQUIRE(!parse({"flm", "serve", "--hot-context-idle-ttl", "-5"}, neg2));

        for (const char* cmd : {"run", "bench", "list", "pull"}) {
            program_args_t bad1, bad2;
            TEST_REQUIRE(!parse({"flm", cmd, "--hot-context-protect-tokens", "32768"}, bad1));
            TEST_REQUIRE(!parse({"flm", cmd, "--hot-context-idle-ttl", "60"}, bad2));
        }
        program_args_t ver_bad;
        TEST_REQUIRE(!parse({"flm", "serve", "--hot-context-protect-tokens", "0", "--version"}, ver_bad));
    }, "--hot-context-protect-tokens and --hot-context-idle-ttl defaults, zero disable, bounds, and serve-only gate");
    RunTest([] {
        // WP-83: auto-routed requests start from lower numbers; an option the operator sets applies to them too.
        program_args_t none;
        TEST_REQUIRE(parse({"flm", "serve"}, none));
        TEST_REQUIRE(none.auto_hot_context_protect_tokens == 8192);
        TEST_REQUIRE(none.auto_hot_context_idle_ttl == 900);

        program_args_t tokens_only;
        TEST_REQUIRE(parse({"flm", "serve", "--hot-context-protect-tokens", "65536"}, tokens_only));
        TEST_REQUIRE(tokens_only.auto_hot_context_protect_tokens == 65536);
        TEST_REQUIRE(tokens_only.auto_hot_context_idle_ttl == 900);

        program_args_t ttl_only;
        TEST_REQUIRE(parse({"flm", "serve", "--hot-context-idle-ttl", "15"}, ttl_only));
        TEST_REQUIRE(ttl_only.auto_hot_context_protect_tokens == 8192);
        TEST_REQUIRE(ttl_only.auto_hot_context_idle_ttl == 15);

        program_args_t written_default; // the default value written out counts as set
        TEST_REQUIRE(parse({"flm", "serve", "--hot-context-protect-tokens", "32768", "--hot-context-idle-ttl", "3600"}, written_default));
        TEST_REQUIRE(written_default.auto_hot_context_protect_tokens == 32768);
        TEST_REQUIRE(written_default.auto_hot_context_idle_ttl == 3600);

        program_args_t off;
        TEST_REQUIRE(parse({"flm", "serve", "--hot-context-protect-tokens", "0"}, off));
        TEST_REQUIRE(off.auto_hot_context_protect_tokens == 0);
    }, "auto-routed requests use 8192 tokens and 900 s unless a hot-context option is set");
    if (FailureCount() > 0) return 1;
    std::cout << "PASS all cli switch tests\n";
    return 0;
}
