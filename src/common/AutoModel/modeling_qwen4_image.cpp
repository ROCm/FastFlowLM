// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_qwen4_image.cpp
/// \brief Qwen4 image loading and preprocessing
/// \author FastFlowLM Team
/// \date 2026-12-04
/// \note The Qwen3.6 vision tower's preprocessing (modeling_qwen3_6_moe_image.cpp): smart resize to a multiple of
///       patch x merge, rescale and normalize, the frame repeated for the temporal patch, patches in merge order.

#include "AutoModel/modeling_qwen4.hpp"

namespace {

/// \brief the height cap of --img-pre-resize level 1..8, 0 for none
int pre_resize_height(int level) {
    static constexpr int heights[] = { 0, 480, 720, 1080, 1440, 2160, 2880, 3240, 4320 };
    return level > 0 && level <= 8 ? heights[level] : 0;
}

} // namespace

bool Qwen4::finish_image(image_data_t& decoded, qwen4_moe_image_t& result) {
    const int max_height = pre_resize_height(this->image_pre_resize);
    if (max_height > 0 && decoded.height > max_height) {
        image_data_t resized_image;
        const float ratio = static_cast<float>(max_height) / static_cast<float>(decoded.height);
        const int target_width = static_cast<int>(static_cast<float>(decoded.width) * ratio);
        header_print_r("FLM", "Qwen4 resizing image from (" + std::to_string(decoded.width) + ", " + std::to_string(decoded.height) + ") to (" +
                              std::to_string(target_width) + ", " + std::to_string(max_height) + ")");
        if (image_reader_.resize_image(decoded, target_width, max_height, resized_image)) {
            image_reader_.recycle(decoded);
            decoded = std::move(resized_image);
        }
    }
    image_data_t reordered;
    if (!image_reader_.reorder_hwc_to_chw(decoded, reordered)) {
        image_reader_.recycle(decoded);
        return false;
    }
    image_reader_.recycle(decoded);
    result.width = reordered.width;
    result.height = reordered.height;
    result._data = std::move(reordered.pixels);
    image_reader_.recycle(reordered);
    return true;
}

qwen4_moe_image_t Qwen4::load_image(const std::string& filename) {
    qwen4_moe_image_t result{};
    image_data_t decoded;
    if (!image_reader_.load_image(filename, decoded)) {
        header_print("ERROR", "Qwen4 failed to load image: " << filename);
        return result;
    }
    if (!this->finish_image(decoded, result)) {
        header_print("ERROR", "Qwen4 failed to reorder image (HWC->CHW): " << filename);
        return qwen4_moe_image_t{};
    }
    return result;
}

qwen4_moe_image_t Qwen4::load_image_base64(const std::string& base64_string) {
    qwen4_moe_image_t result{};
    image_data_t decoded;
    if (!image_reader_.load_image_base64(base64_string, decoded)) {
        header_print("ERROR", "Qwen4 failed to decode base64 image");
        return result;
    }
    if (!this->finish_image(decoded, result)) {
        header_print("ERROR", "Qwen4 failed to reorder base64 image (HWC->CHW)");
        return qwen4_moe_image_t{};
    }
    return result;
}

bool Qwen4::add_image(const std::string& img, bool base64, qwen4_moe_image_payload_t& payload) {
    qwen4_moe_image_t image = base64 ? this->load_image_base64(img) : this->load_image(img);
    if (image.width <= 0 || image.height <= 0) {
        return false;
    }
    this->preprocess_image(image, payload._data__processed);
    if (image.grid_h <= 0 || image.grid_w <= 0) {
        return false;
    }
    payload.images.push_back(std::move(image));
    payload.num_images++;
    return true;
}

void Qwen4::smart_resize(int height, int width, int& h_bar, int& w_bar, int factor, int min_pixels, int max_pixels) {
    if (height <= 0 || width <= 0) {
        header_print("ERROR", "Qwen4 smart_resize got invalid image size (" << width << "x" << height << "); likely a failed image load");
        h_bar = 0;
        w_bar = 0;
        return;
    }
    const double aspect_ratio = static_cast<double>(std::max(height, width)) / static_cast<double>(std::min(height, width));
    if (aspect_ratio > 200.0) {
        std::cerr << "absolute aspect ratio must be smaller than 200, got " + std::to_string(aspect_ratio);
    }

    h_bar = static_cast<int>(std::round(static_cast<double>(height) / factor)) * factor;
    w_bar = static_cast<int>(std::round(static_cast<double>(width) / factor)) * factor;

    const long long total_pixels = static_cast<long long>(h_bar) * w_bar;
    if (total_pixels > max_pixels) {
        const double beta = std::sqrt((static_cast<double>(height) * width) / max_pixels);
        h_bar = std::max(factor, static_cast<int>(std::floor(height / beta / factor)) * factor);
        w_bar = std::max(factor, static_cast<int>(std::floor(width / beta / factor)) * factor);
    } else if (total_pixels < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
        h_bar = static_cast<int>(std::ceil(height * beta / factor)) * factor;
        w_bar = static_cast<int>(std::ceil(width * beta / factor)) * factor;
    }
}

void Qwen4::preprocess_image(qwen4_moe_image_t& image, std::vector<bf16>& pixel_values) {
    const int width = image.width;
    const int height = image.height;
    const int channels = 3; // RGB
    const auto fail = [&image] {
        image.width_resized = 0;
        image.height_resized = 0;
        image.grid_h = 0;
        image.grid_w = 0;
        image._data.free();
    };
    if (width <= 0 || height <= 0) {
        header_print("ERROR", "Qwen4 preprocess_image skipped: invalid image size (" << width << "x" << height << "); check the image path/data");
        fail();
        return;
    }

    const qwen4_moe_npu* eng = reinterpret_cast<qwen4_moe_npu*>(this->lm_engine);
    int resized_height = 0;
    int resized_width = 0;
    smart_resize(height, width, resized_height, resized_width, eng->QWEN4_MOE_PATCH_SIZE * eng->QWEN4_MOE_IMAGE_MERGE_SIZE,
                 eng->QWEN4_MOE_SHORTEST_EDGE, eng->QWEN4_MOE_LONGEST_EDGE);
    if (resized_height <= 0 || resized_width <= 0) {
        header_print("ERROR", "Qwen4 preprocess_image skipped: smart_resize produced (" << resized_width << "x" << resized_height << ")");
        fail();
        return;
    }

    const uint32_t single_frame_size = resized_height * resized_width * channels;
    const uint32_t total_patch_size = single_frame_size * eng->QWEN4_MOE_TEMPORAL_PATCH_SIZE;
    const uint32_t grid_h = resized_height / eng->QWEN4_MOE_PATCH_SIZE;
    const uint32_t grid_w = resized_width / eng->QWEN4_MOE_PATCH_SIZE;

    const size_t prev_pixel_values_size = pixel_values.size();
    pixel_values.resize(prev_pixel_values_size + total_patch_size);

    auto resized = imgproc::avx512::resize_bicubic_antialias_rgb_planar_avx512(image._data.data(), width, height, resized_width, resized_height, true);

    // reused across calls: one scratch buffer per thread
    static thread_local std::vector<float> patch_vector_scratch;
    if (patch_vector_scratch.size() < total_patch_size) {
        patch_vector_scratch.resize(total_patch_size);
    }
    imgproc::avx512::rescale_and_normalize_avx512(resized.data(), patch_vector_scratch.data(), resized_width, resized_height, channels,
                                                  true, eng->QWEN4_MOE_VISION_RESCALE_FACTOR,
                                                  true, eng->QWEN4_MOE_VISION_RESCALE_IMAGE_MEAN, eng->QWEN4_MOE_VISION_RESCALE_IMAGE_STD);
    // an image is one frame, repeated over the temporal patch
    for (unsigned l = 1; l < eng->QWEN4_MOE_TEMPORAL_PATCH_SIZE; l++) {
        memcpy(patch_vector_scratch.data() + l * single_frame_size, patch_vector_scratch.data(), single_frame_size * sizeof(float));
    }
    imgproc::reorder_patches_inplace(patch_vector_scratch.data(), pixel_values.data() + prev_pixel_values_size,
                                     1, 1, // one image, one temporal group
                                     eng->QWEN4_MOE_TEMPORAL_PATCH_SIZE, channels, grid_h, grid_w,
                                     eng->QWEN4_MOE_MERGE_SIZE, eng->QWEN4_MOE_PATCH_SIZE);

    image.width_resized = resized_width;
    image.height_resized = resized_height;
    image.grid_h = grid_h;
    image.grid_w = grid_w;
    image._data.free(); // the uint8 pixels are no longer needed
}
