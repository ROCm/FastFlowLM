// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_filter.hpp
/// \brief cli_muse_filter: terminal view of a Muse Glimmer turn
/// \author FastFlowLM Team
/// \date 2026-12-18
/// \note A Muse turn is a run of messages, <|start|>assistant to=R<|message|>body<|eom|> (or <|eot|>), and the
///       prompt ends right after the first "<|start|>assistant". The header text up to <|message|> is held back;
///       a message to self is shown as <think>\n...\n</think>\n\n, the others as they are; the markers are
///       dropped. Works per flush: the generator flushes after every token and every marker is a single token.
#pragma once

#include <iostream>
#include <streambuf>
#include <string>
#include <vector>

class muse_streambuf : public std::streambuf {
private:
    std::vector<char> buffer;
    std::ostream& output_stream;
    bool in_header = true;     // the prompt leaves us in the first header
    bool in_thinking = false;
    std::string header;

    static bool is_marker(const std::string& s) {
        return s.size() >= 4 && s.compare(0, 2, "<|") == 0 && s.compare(s.size() - 2, 2, "|>") == 0;
    }

    std::string filter_message(const std::string& piece) {
        if (!is_marker(piece)) {
            if (in_header) {
                header += piece;
                return "";
            }
            return piece;
        }
        if (piece == "<|start|>") {
            in_header = true;
            header.clear();
            return "";
        }
        if (in_header && piece == "<|message|>") {
            in_header = false;
            in_thinking = header.find("to=self") != std::string::npos;
            return in_thinking ? "<think>\n" : "";
        }
        if (in_thinking && (piece == "<|eom|>" || piece == "<|eot|>")) {
            in_thinking = false;
            return "\n</think>\n\n";
        }
        return "";
    }

public:
    muse_streambuf(std::ostream& os) : output_stream(os) { buffer.reserve(256); }

protected:
    int_type overflow(int_type ch) override {
        if (ch != traits_type::eof()) {
            buffer.push_back(static_cast<char>(ch));
        }
        return ch;
    }

    int sync() override {
        if (!buffer.empty()) {
            std::string filtered = filter_message(std::string(buffer.begin(), buffer.end()));
            if (!filtered.empty()) {
                output_stream << filtered;
                output_stream.flush();
            }
            buffer.clear();
        }
        return 0;
    }
};

class cli_muse_filter : public std::ostream {
private:
    muse_streambuf buf;

public:
    cli_muse_filter(std::ostream& os) : std::ostream(&buf), buf(os) {}
};
