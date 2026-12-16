// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file test.cpp
/// \brief ParakeetASR (the server's -a parakeet-tdt-v2:0.6b or -a parakeet-tdt-v3:0.6b) on one clip, three phases: plain
///        text (json), timed (verbose_json: segments and word times), and the plain text again (it must repeat exactly).
///        The text must be within --max_wer of the reference (lower case, punctuation dropped). Then the family's
///        languages: v2 English only, v3 25 European languages. Exit 0 = pass.
#include <algorithm>
#include <cctype>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>
#define NOMINMAX
#ifdef __WINDOWS__
#include <windows.h>
#endif
#include "model_list.hpp"
#include "parakeet_tdt/modeling_parakeet_tdt.hpp"
#include "utils/utils.hpp"
#include "utils/vm_args.hpp"

namespace {
std::vector<std::string> words_of(const std::string& text) {
    std::string clean;
    for (unsigned char c : text) {
        if (std::isalnum(c) || c == '\'') clean += (char)std::tolower(c);
        else clean += ' ';
    }
    std::istringstream in(clean);
    return {std::istream_iterator<std::string>(in), std::istream_iterator<std::string>()};
}

/// word error rate of hyp against ref (edit distance over words / reference words)
double wer(const std::string& ref, const std::string& hyp) {
    const std::vector<std::string> r = words_of(ref), h = words_of(hyp);
    std::vector<size_t> row(h.size() + 1);
    for (size_t j = 0; j <= h.size(); j++) row[j] = j;
    for (size_t i = 1; i <= r.size(); i++) {
        size_t diag = row[0];
        row[0] = i;
        for (size_t j = 1; j <= h.size(); j++) {
            const size_t up = row[j];
            row[j] = std::min({row[j] + 1, row[j - 1] + 1, diag + (r[i - 1] == h[j - 1] ? 0 : 1)});
            diag = up;
        }
    }
    return r.empty() ? (h.empty() ? 0.0 : 1.0) : (double)row[h.size()] / r.size();
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

bool fail(const std::string& why) {
    std::cout << "FAIL: " << why << std::endl;
    return false;
}

bool check_timed(const ParakeetASR::result& r) {
    if (r.segments.empty()) return fail("no segments");
    if (r.words.empty()) return fail("no word times");
    double last = 0;
    std::string joined;
    for (const auto& s : r.segments) {
        if (s.start < last - 1e-6 || s.end < s.start || s.end > r.duration + 0.1) return fail("segment times out of order");
        if (s.text.empty() || s.words.empty()) return fail("empty segment");
        last = s.end;
        joined += (joined.empty() ? "" : " ") + s.text;
    }
    if (joined != r.text) return fail("the segments do not join into the text");
    return true;
}
}  // namespace

int main(int argc, char* argv[]) {
#ifdef __WINDOWS__
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    arg_utils::po::options_description desc("Allowed options");
    arg_utils::po::variables_map vm;
    desc.add_options()("model,m", arg_utils::po::value<std::string>()->default_value("parakeet-tdt-v2:0.6b"), "Model tag");
    desc.add_options()("audio,a", arg_utils::po::value<std::string>()->default_value(
                           "../../../../.github/script/npu_test/assets/asr_eval/en-short-00.mp3"), "Audio file");
    desc.add_options()("reference,r", arg_utils::po::value<std::string>()->default_value(
                           "romanticism had a large element of cultural determinism drawn from writers such as goethe "
                           "fichte and schlegel"), "Reference transcript");
    desc.add_options()("max_wer", arg_utils::po::value<double>()->default_value(0.15), "Largest word error rate");
    desc.add_options()("host,H", arg_utils::po::value<bool>()->default_value(false), "No NPU: everything on the host");
    desc.add_options()("Preemption,p", arg_utils::po::value<bool>()->default_value(false), "Preemption");
    arg_utils::po::store(arg_utils::po::parse_command_line(argc, argv, desc), vm);

    const std::string tag = vm["model"].as<std::string>();
    const std::string audio_path = vm["audio"].as<std::string>();
    const std::string reference = vm["reference"].as<std::string>();
    const double max_wer = vm["max_wer"].as<double>();
    std::cout << "Model: " << tag << std::endl;

    std::string exe_dir = utils::get_executable_directory();
    std::string model_dir = utils::get_models_directory();
    std::string model_list_path = exe_dir + "/model_list.json";
    model_list models(model_list_path, model_dir);
    const auto [canon, info] = models.get_model_info(tag);
    const std::string model_path = models.get_model_path(canon);
    const std::string folder = info.value("xclbin_folder", info.at("name").get<std::string>());
    const std::string family = info.at("details").at("family").get<std::string>();
    const std::string xclbin_dir =
        vm["host"].as<bool>() ? "" : utils::path_join(utils::find_xclbin_path(), "xclbins", folder);

    flm_rt::device npu_device_global = flm_rt::device(0);
    ParakeetASR asr(&npu_device_global, vm["Preemption"].as<bool>());
    asr.load_model(model_path, xclbin_dir, family);
    const std::vector<uint8_t> audio = read_file(audio_path);

    bool ok = true;
    header_print("info", "Phase 1: text");
    const ParakeetASR::result plain = asr.transcribe(audio, "", false);
    const double e = wer(reference, plain.text);
    std::cout << "Text: " << plain.text << std::endl;
    std::cout << "Reference: " << reference << std::endl;
    std::cout << "WER: " << e << " (max " << max_wer << ")" << std::endl;
    if (e > max_wer) ok = fail("WER above the maximum");

    header_print("info", "Phase 2: segments and word times");
    const ParakeetASR::result timed = asr.transcribe(audio, "en", true);
    for (const auto& s : timed.segments) std::cout << "[" << s.start << " - " << s.end << "] " << s.text << std::endl;
    std::cout << timed.words.size() << " words, " << timed.duration << " s" << std::endl;
    if (!check_timed(timed)) ok = false;
    if (timed.text != plain.text) ok = fail("the timed text differs from the plain text");

    header_print("info", "Phase 3: the same clip again");
    const ParakeetASR::result again = asr.transcribe(audio, "", false);
    if (again.text != plain.text) ok = fail("the second transcript differs: " + again.text);

    const bool v3 = family == "parakeet-tdt-v3";
    const char* other = v3 ? "zh" : "de";
    bool refused = false;
    try {
        asr.transcribe(audio, other, false);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    if (!refused) ok = fail(std::string("language '") + other + "' was not refused");
    for (const char* name : {"en", "EN", "english", "English"})
        if (!asr.has_language(name)) ok = fail(std::string("language '") + name + "' was refused");
    if (v3) {
        for (const char* name : {"de", "German", "uk", "ukrainian", "MT", "Maltese"})
            if (!asr.has_language(name)) ok = fail(std::string("language '") + name + "' was refused");
        for (const char* name : {"ja", "ar", "xx", "Japanese"})
            if (asr.has_language(name)) ok = fail(std::string("language '") + name + "' was accepted");
        // v3 reports the requested language's code, none when none was asked for
        if (!plain.language.empty() || timed.language != "en")
            ok = fail("reported languages '" + plain.language + "', '" + timed.language + "' (want '', 'en')");
    }

    std::cout << (ok ? "PASS" : "FAILED") << std::endl;
    return ok ? 0 : 1;
}
