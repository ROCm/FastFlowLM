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
        ++pos;
        const size_t delim = header.find_first_of(";,", pos);
        const size_t seg_end = delim == std::string_view::npos ? header.size() : delim;
        const size_t eq_rel = header.substr(pos, seg_end - pos).find('=');
        if (eq_rel == std::string_view::npos) {
            if (delim == std::string_view::npos) break;
            pos = delim;
            continue;
        }
        const size_t eq = pos + eq_rel;
        const std::string key = flm::http_guard::lower(flm::http_guard::trim(header.substr(pos, eq - pos)));

        size_t val_start = eq + 1;
        while (val_start < header.size() && (header[val_start] == ' ' || header[val_start] == '\t')) {
            ++val_start;
        }

        std::string value;
        size_t next_pos = std::string_view::npos;
        if (val_start < header.size() && header[val_start] == '"') {
            size_t i = val_start + 1;
            while (i < header.size() && header[i] != '"') {
                if (header[i] == '\\' && i + 1 < header.size()) {
                    ++i;
                }
                value.push_back(header[i++]);
            }
            next_pos = (i < header.size()) ? header.find_first_of(";,", i + 1) : std::string_view::npos;
        } else {
            const size_t end = header.find_first_of(";\r\n", val_start);
            value = flm::http_guard::trim(
                end == std::string_view::npos ? header.substr(val_start) : header.substr(val_start, end - val_start));
            next_pos = (end != std::string_view::npos && header[end] == ';') ? end : std::string_view::npos;
        }

        if (key == name) {
            return value;
        }
        pos = next_pos;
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
            size_t cd_end = headers_sv.find("\r\n", cd_pos);
            std::string_view cd_line = cd_end == std::string_view::npos
                                           ? headers_sv.substr(cd_pos)
                                           : headers_sv.substr(cd_pos, cd_end - cd_pos);
            part.name = header_param(cd_line, "name");
            part.filename = header_param(cd_line, "filename");
        }

        if (!part.name.empty()) {
            parts[part.name] = std::move(part);
        }
    }

    return parts;
}