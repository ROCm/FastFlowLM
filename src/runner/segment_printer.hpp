/// \file segment_printer.hpp
/// \brief flm run --timestamps: Whisper's timestamped transcript as "[00:00.000 --> 00:03.420]  text" lines
/// \author FastFlowLM Team
#pragma once
#include <ostream>
#include <streambuf>
#include <string>
#include <vector>
#include "whisper/transcript_format.hpp"

namespace transcript {

/// MM:SS.mmm, with hours in front from one hour on, as openai-whisper's CLI prints it.
inline std::string cli_clock(double seconds) {
    std::string full = clock(seconds, '.');
    if (full.compare(0, 3, "00:") == 0) {
        return full.substr(3);
    }
    return full;
}

inline std::string cli_line(const Segment& segment) {
    return "[" + cli_clock(segment.start) + " --> " + cli_clock(segment.end) + "] " + segment.text;
}

/// The output of Whisper::generate with return_time_stamp, without its "<|seconds|>"
/// timestamps: the same text generate returns without return_time_stamp.
inline std::string strip_time_stamps(const std::string& output) {
    std::string text;
    size_t pos = 0;
    while (true) {
        size_t length = 0;
        double seconds = 0.0;
        size_t at = find_time_stamp(output, pos, length, seconds);
        if (at == std::string::npos) {
            return text + output.substr(pos);
        }
        text += output.substr(pos, at - pos);
        pos = at + length;
    }
}

/// The stream buffer to give Whisper::generate (with return_time_stamp): it prints each
/// segment to out once the next one starts, and the last one on finish().
class SegmentPrinter : public std::streambuf {
public:
    SegmentPrinter(std::ostream& out, double duration) : out(out), duration(duration) {}

    void finish() {
        print_segments(true);
    }

protected:
    int_type overflow(int_type c) override {
        if (!traits_type::eq_int_type(c, traits_type::eof())) {
            output += traits_type::to_char_type(c);
        }
        return traits_type::not_eof(c);
    }

    std::streamsize xsputn(const char* text, std::streamsize count) override {
        output.append(text, static_cast<size_t>(count));
        return count;
    }

    int sync() override {
        print_segments(false);
        return 0;
    }

private:
    void print_segments(bool all) {
        std::vector<Segment> segments = split_segments(output, duration);
        size_t ready = segments.size();
        if (!all && ready > 0) {
            ready--;
        }
        for (; printed < ready; printed++) {
            out << cli_line(segments[printed]) << '\n';
        }
        out << std::flush;
    }

    std::ostream& out;
    double duration;
    std::string output;
    size_t printed = 0;
};

}  // namespace transcript
