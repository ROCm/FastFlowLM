// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_media.hpp
/// \brief Muse Glimmer 1.5's images and video in a prompt: which frames of a video are read, the text the processor
///        puts around the placeholders, and the expansion of each placeholder into its tower rows.
/// \note The chat template renders an image part as one <|patch|> and a video part as one <|video|> (and escapes
///       "<|" in every text it prints, so each placeholder in the rendered prompt is a part). The processor turns them
///       into
///         image: <|image_start|> + cells x <|patch|> + <|image_end|>
///         video: <|vid_start|> + for each frame pair g: (g > 0 ? <|vid_frame_separator|> : "") + "Time: t_g s"
///                + cells x <|video|>, then <|vid_end|>
///       with t_g the time of the pair's first frame, "%.1f". Frames: 2 per second of the source, at least 2, at
///       most max_frames (the processor's 600), an even count, spread over the whole clip by float64 linspace
///       truncation; an odd frame count (a 1-frame clip) repeats the last frame in its pair.
///       No model, no engine, no decoder: CPU-testable (src/test/chat_tools).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "video/video_decode.hpp"

namespace flm::muse_media {

constexpr const char* kImagePlaceholder = "<|patch|>";
constexpr const char* kVideoPlaceholder = "<|video|>";
constexpr double kVideoSampleFps = 2.0;     ///< processor_config.json: fps
constexpr int kMaxVideoFrames = 600;        ///< processor_config.json: num_frames
/// FLM's default cap on the frames of a video: every pair costs about what a 1024-token image does
/// (FLM_MUSE_VIDEO_MAX_FRAMES changes it, up to kMaxVideoFrames)
constexpr int kDefaultVideoMaxFrames = 32;

/// the source rate a video is sampled with: `fps` when it is finite and in [0.1, 1000], else 24
inline double source_fps(double fps) {
    return std::isfinite(fps) && fps >= 0.1 && fps <= 1000.0 ? fps : 24.0;
}

/// the frames of a `total`-frame clip at `src_fps` that the model reads, in order
inline std::vector<int> video_sample_indices(long long total, double src_fps, int max_frames = kMaxVideoFrames) {
    std::vector<int> idx;
    if (total <= 0) return idx;
    max_frames = std::clamp(max_frames, 2, kMaxVideoFrames);
    const double wanted = static_cast<double>(total) * kVideoSampleFps / source_fps(src_fps);
    long long n = wanted >= static_cast<double>(total) ? total : static_cast<long long>(wanted);   // int() truncation
    n = std::min<long long>({n, static_cast<long long>(max_frames), total});
    n = std::max<long long>(2, n / 2 * 2);
    n = std::min(n, total);
    // i * (total - 1) / (n - 1), multiplied first: exact whenever it is a whole number, the end point included
    for (long long i = 0; i < n; i++) {
        idx.push_back(n > 1 ? static_cast<int>(static_cast<double>(i) * static_cast<double>(total - 1) /
                                               static_cast<double>(n - 1))
                            : 0);
    }
    return idx;
}

/// the time of each frame pair: its first frame's index / src_fps
inline std::vector<double> pair_times(const std::vector<int>& indices, double src_fps) {
    std::vector<double> times;
    for (size_t i = 0; i < indices.size(); i += 2) times.push_back(indices[i] / source_fps(src_fps));
    return times;
}

/// "Time: 1.5s"
inline std::string time_text(double seconds) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "Time: %.1fs", seconds);
    return buffer;
}

/// an image's text, with one <|patch|> for its cells
inline std::string image_markup() {
    return std::string("<|image_start|>") + kImagePlaceholder + "<|image_end|>";
}

/// a video's text, with one <|video|> per frame pair for the pair's cells
inline std::string video_markup(const std::vector<double>& times) {
    std::string out = "<|vid_start|>";
    for (size_t g = 0; g < times.size(); g++) {
        if (g > 0) out += "<|vid_frame_separator|>";
        out += time_text(times[g]);
        out += kVideoPlaceholder;
    }
    return out + "<|vid_end|>";
}

/// replace the template's placeholders in `rendered`: the n-th <|patch|> by image_markup(), the n-th <|video|> by
/// video_markup(videos[n])
/// \return false (with `error`) when the rendered prompt does not hold `images` image and videos.size() video
///         placeholders
inline bool expand_markup(std::string& rendered, size_t images, const std::vector<std::vector<double>>& videos,
                          std::string& error) {
    const std::string patch = kImagePlaceholder, video = kVideoPlaceholder;
    std::string out;
    out.reserve(rendered.size());
    size_t seen_images = 0, seen_videos = 0, pos = 0;
    while (pos < rendered.size()) {
        const size_t p = rendered.find(patch, pos), v = rendered.find(video, pos);
        const size_t next = std::min(p, v);
        if (next == std::string::npos) break;
        out.append(rendered, pos, next - pos);
        if (next == p) {
            seen_images++;
            out += image_markup();
            pos = p + patch.size();
        } else {
            if (seen_videos < videos.size()) out += video_markup(videos[seen_videos]);
            seen_videos++;
            pos = v + video.size();
        }
    }
    out.append(rendered, pos, std::string::npos);
    if (seen_images != images || seen_videos != videos.size()) {
        error = "the prompt has " + std::to_string(seen_images) + " image and " + std::to_string(seen_videos) +
                " video placeholder(s) for " + std::to_string(images) + " image(s) and " +
                std::to_string(videos.size()) + " video(s)";
        return false;
    }
    rendered = std::move(out);
    return true;
}

/// expand every single placeholder token into its cells: the n-th `image_id` into image_cells[n] copies, the n-th
/// `video_id` (one per frame pair, all videos in order) into pair_cells[n] copies
/// \return false (with `error`) when the counts do not match
inline bool expand_tokens(const std::vector<int>& in, int image_id, const std::vector<int>& image_cells, int video_id,
                          const std::vector<int>& pair_cells, std::vector<int>& out, std::string& error) {
    out.clear();
    size_t images = 0, pairs = 0;
    for (int id : in) {
        if (id == image_id) {
            if (images < image_cells.size()) out.insert(out.end(), static_cast<size_t>(image_cells[images]), id);
            images++;
        } else if (id == video_id) {
            if (pairs < pair_cells.size()) out.insert(out.end(), static_cast<size_t>(pair_cells[pairs]), id);
            pairs++;
        } else {
            out.push_back(id);
        }
    }
    if (images != image_cells.size() || pairs != pair_cells.size()) {
        error = "the tokenized prompt has " + std::to_string(images) + " image and " + std::to_string(pairs) +
                " frame-pair placeholder(s) for " + std::to_string(image_cells.size()) + " image(s) and " +
                std::to_string(pair_cells.size()) + " frame pair(s)";
        return false;
    }
    return true;
}

/// a sampled video: its frames (RGB8, one size) and the source rate their timestamps use
struct sampled_video_t {
    int width = 0;
    int height = 0;
    double fps = kVideoSampleFps;
    std::vector<int> indices;                    ///< the source frame of each kept frame
    std::vector<std::vector<uint8_t>> frames;    ///< height x width x 3 each
    std::vector<double> times() const { return pair_times(this->indices, this->fps); }
};

/// read the frames video_sample_indices() picks out of an opened clip, in one pass
/// \param reopen opens the clip again; used when the container does not tell its frame count (one pass to count)
/// \return false (with `error`) when the clip has no frame or a frame cannot be converted
template <class Reopen>
bool read_video(flm::d3::video::FrameReader& reader, Reopen&& reopen, int max_frames, long long max_pixels,
                sampled_video_t& out, std::string& error) {
    const flm::d3::video::StreamInfo& info = reader.info();
    if (info.width <= 0 || info.height <= 0) {
        error = "the video has no picture size";
        return false;
    }
    if (max_pixels > 0 && static_cast<long long>(info.width) * info.height > max_pixels) {
        error = "video frames must have at most " + std::to_string(max_pixels) + " pixels";
        return false;
    }
    out = sampled_video_t();
    out.width = info.width;
    out.height = info.height;
    out.fps = source_fps(info.fps);
    flm::d3::video::FrameReader* source = &reader;
    std::unique_ptr<flm::d3::video::FrameReader> again;
    long long total = info.total;
    if (total <= 0) {
        total = 0;
        while (reader.grab()) total++;
        again = reopen();
        if (!again) {
            error = "the video could not be opened a second time";
            return false;
        }
        source = again.get();
    }
    const std::vector<int> wanted = video_sample_indices(total, out.fps, max_frames);
    if (wanted.empty()) {
        error = "the video has no frames";
        return false;
    }
    // sequential read: the frame count is the container's estimate, so a clip may end early (the frames kept so far
    // stand in for the rest)
    std::vector<uint8_t> rgb;
    long long at = -1;
    size_t next = 0;
    bool more = true;
    while (next < wanted.size() && more) {
        while (at < wanted[next] && (more = source->grab())) at++;
        if (!more) break;
        if (!source->retrieve(rgb) || rgb.size() != static_cast<size_t>(out.width) * out.height * 3) {
            error = "frame " + std::to_string(at) + " of the video could not be converted to RGB";
            return false;
        }
        while (next < wanted.size() && wanted[next] <= at) {
            out.indices.push_back(static_cast<int>(at));
            out.frames.push_back(rgb);
            next++;
        }
    }
    if (out.frames.empty()) {
        error = "the video has no frames";
        return false;
    }
    if (out.frames.size() % 2) {   // a pair needs two frames: repeat the last one
        out.frames.push_back(out.frames.back());
        out.indices.push_back(out.indices.back());
    }
    return true;
}

/// a frame list (already decoded frames of one size, `count` of them): sampled as a clip at 2 frames per second
inline std::vector<int> frame_list_indices(long long count, int max_frames) {
    return video_sample_indices(count, kVideoSampleFps, max_frames);
}

}  // namespace flm::muse_media
