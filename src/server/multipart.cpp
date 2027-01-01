/*!
 *  Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file multipart.cpp
 * \brief MultiPart/form-data Parser
 * \author FastFlowLM Team
 * \date 2025-10-16
 *  \version 0.9.24
 */

#include "multipart.hpp"

namespace {
/// \brief read one parameter of a header, quoted (`name="file"`) or not (`name=file`, as .NET writes it)
/// \param header the header, from its value or its field name on
/// \param name the parameter in lower case; the header may write it in any case
/// \return the value without its quotes, empty when the header does not have the parameter
std::string header_param(std::string_view header, std::string_view name) {
    size_t pos = header.find_first_of(";,");  // RFC 1867 clients write "multipart/form-data, boundary=x"
    while (pos != std::string_view::npos) {
        const size_t eq = header.find('=', pos);
        if (eq == std::string_view::npos) break;
        const size_t key = header.find_last_of(";,", eq) + 1;
        const bool quoted = header.substr(eq + 1, 1) == "\"";
        const size_t start = eq + (quoted ? 2 : 1);
        const size_t end = header.find_first_of(quoted ? "\"" : ";\r\n", start);
        if (flm::http_guard::lower(flm::http_guard::trim(header.substr(key, eq - key))) == name) {
            const std::string_view value = header.substr(start, end - start);
            return quoted ? std::string(value) : flm::http_guard::trim(value);
        }
        pos = header.find(';', end);
    }
    return "";
}
}  // namespace

///@brief multipart/form-data request parser
///@return parts of multipart/form-data
std::map<std::string, MultipartPart> parse_multipart(const http::request<http::string_body>& req) {
    std::map<std::string, MultipartPart> parts;

    // 1. Extract the boundary from the Content-Type header
    std::string content_type_header = std::string(req[http::field::content_type]);
    std::string boundary = header_param(content_type_header, "boundary");
    if (boundary.empty()) {
        throw std::runtime_error("Invalid multipart/form-data: boundary not found.");
    }
    boundary = "--" + boundary;

    std::string_view body = req.body();
    size_t start_pos = 0;

    // 2. Use the boundary to split the request body
    while ((start_pos = body.find(boundary, start_pos)) != std::string_view::npos) {
        start_pos += boundary.length();
        if (body.substr(start_pos, 2) == "--") {
            break; // boundary ended
        }
        start_pos += 2; // skip \r\n

        size_t end_pos = body.find(boundary, start_pos);
        if (end_pos == std::string_view::npos) {
            break;
        }

        std::string_view part_data = body.substr(start_pos, end_pos - start_pos - 2); // 减去 \r\n

        // 3. Parse each part
        size_t headers_end_pos = part_data.find("\r\n\r\n");
        if (headers_end_pos == std::string_view::npos) {
            continue;
        }

        std::string_view headers_sv = part_data.substr(0, headers_end_pos);
        MultipartPart part;
        part.content = std::string(part_data.substr(headers_end_pos + 4));

        // Parse the headers (Content-Disposition)
        size_t cd_pos = flm::http_guard::lower(headers_sv).find("content-disposition:");
        if (cd_pos != std::string_view::npos) {
            part.name = header_param(headers_sv.substr(cd_pos), "name");
            part.filename = header_param(headers_sv.substr(cd_pos), "filename");
        }

        if (!part.name.empty()) {
            parts[part.name] = std::move(part);
        }
    }

    return parts;
}