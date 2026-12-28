/// \file oga_image_bytes.hpp
/// \brief the encoded image files an OGA package processor decodes itself
#pragma once

#include "base64.hpp"
#include "AutoModel/automodel.hpp"
#include "image/image_reader.hpp"

#include <fstream>
#include <iterator>
#include <string>
#include <utility>

namespace flm::oga {

/// \brief `bytes` as a file OGA can decode: a WebP becomes a PNG
/// \note On Linux OGA reads only PNG and JPEG. It hands anything else to libjpeg, whose default error handler
///       calls exit(), and flm serve then hangs in its exit handlers instead of answering.
inline std::string OgaReadableImage(std::string bytes) {
    if (!ImageReader().webp_to_png(bytes))
        throw ModelRequestError(400, false, "cannot decode the WebP image", "invalid_request_error");
    return bytes;
}

/// \brief the file bytes of a base64 image, with or without a data-URL prefix
inline std::string ImageBytesFromBase64(std::string payload) {
    const auto marker = payload.find("base64,");
    if (marker != std::string::npos) payload.erase(0, marker + 7);
    std::string bytes = base64::from_base64(payload);
    if (bytes.size() < 8)
        throw ModelRequestError(400, false, "image payload is not a valid encoded image", "invalid_request_error");
    return OgaReadableImage(std::move(bytes));
}

/// \brief the bytes of an image file given on the command line
inline std::string ImageBytesFromFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw ModelRequestError(400, false, "cannot read image " + path, "invalid_request_error");
    std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (bytes.size() < 8)
        throw ModelRequestError(400, false, "image file is empty: " + path, "invalid_request_error");
    // The server checks an image when the request arrives; a file from the command line is checked here.
    std::string why;
    if (!ImageReader().validate_image_bytes(bytes, why))
        throw ModelRequestError(400, false, "cannot use image " + path + ": " + why, "invalid_request_error");
    return OgaReadableImage(std::move(bytes));
}

}  // namespace flm::oga
