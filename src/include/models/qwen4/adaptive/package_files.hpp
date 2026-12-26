/// \file package_files.hpp
/// \brief Windows read handles for one local package, held until the last read drains.
#pragma once

#include "AutoModel/local_model_adaptive.hpp"
#include "models/qwen4/adaptive/directory.hpp"
#include "models/qwen4/adaptive/manifest.hpp"
#include "utils/file_access.hpp"

#include <windows.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <stop_token>
#include <system_error>

namespace flm::qwen4::adaptive {

/// Single owner. Hold the marker and all six files through the last drain.
/// Sharing only reads keeps the files and their folder from being changed or
/// renamed, so nothing here is reopened or hashed again.
class PackageFiles {
    friend class DirectReads;
    using Path = std::filesystem::path;
    struct Close {
        void operator()(HANDLE h) const noexcept { CloseHandle(h); }
    };
    struct File {
        std::unique_ptr<void, Close> handle;
        uint64_t bytes = 0;

        void open(const Path& path, DWORD access) {
            file_access::ObserveOpen(path);
            adopt(CreateFileW(path.c_str(), access, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
        }

        void adopt(HANDLE h) {
            if (h == INVALID_HANDLE_VALUE)
                throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                        "cannot pin Qwen4 package file");
            handle.reset(h);
            FILE_STANDARD_INFO size{};
            FILE_ATTRIBUTE_TAG_INFO tag{};
            if (GetFileType(h) != FILE_TYPE_DISK ||
                !GetFileInformationByHandleEx(h, FileStandardInfo, &size, sizeof(size)) ||
                !GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag, sizeof(tag)) ||
                size.Directory || size.DeletePending || size.EndOfFile.QuadPart < 0 ||
                (tag.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))
                throw std::runtime_error("cannot identify regular Qwen4 package file");
            bytes = static_cast<uint64_t>(size.EndOfFile.QuadPart);
        }

        // Synchronous preparation reads only. Always specify the offset.
        void read(uint64_t offset, void* out, DWORD count) const {
            OVERLAPPED at{};
            at.Offset = static_cast<DWORD>(offset);
            at.OffsetHigh = static_cast<DWORD>(offset >> 32);
            DWORD got = 0;
            if (!ReadFile(handle.get(), out, count, &got, &at) || got != count)
                throw std::runtime_error("incomplete Qwen4 package read");
        }

        std::string text() const {
            std::string data(static_cast<size_t>(bytes), '\0');
            read(0, data.data(), static_cast<DWORD>(data.size()));
            return data;
        }
    };

    static constexpr size_t marker = kAssetNames.size();
    using Handles = std::array<File, marker + 1>;
    Handles files_;
    static const char* name(size_t i) {
        return i == marker ? catalog::kAdaptiveMoeMarker : kAssetNames[i];
    }

    // The two competing formats are conflicts even if this translation
    // unit's executable does not link their readers. Never invoke a reader.
    static void check_exclusive(const Path& folder) {
        const auto absent = [&](const std::string& marker_name) {
            std::error_code error;
            const auto status = std::filesystem::symlink_status(folder / marker_name, error);
            if (status.type() != std::filesystem::file_type::not_found)
                throw std::runtime_error("conflicting or inaccessible package marker: " + marker_name);
        };
        constexpr std::array known{"model.q4nx", "genai_config.json"};
        for (const auto* filename : known) absent(filename);
        for (const auto& format : catalog::local_package_formats()) {
            if (format.marker != catalog::kAdaptiveMoeMarker &&
                std::ranges::find(known, format.marker) == known.end())
                absent(format.marker);
        }
    }

    static void check_stop(std::stop_token stop) {
        if (stop.stop_requested()) throw std::runtime_error("Qwen4 verification cancelled");
    }

    // Keep the owner in the caller so that even a partial open unwinds
    // every handle before a failed discovery or load returns to its caller.
    static void open_names(Handles& files, const Path& folder, DWORD access, std::stop_token stop) {
        check_stop(stop);
        check_exclusive(folder);
        auto& manifest = files[marker];
        manifest.open(folder / name(marker), GENERIC_READ);
        if (manifest.bytes > kManifestLimit) throw std::runtime_error("invalid adaptive_moe.json size");
        const auto listed = parse_inventory(manifest.text());
        for (size_t i = 0; i < marker; ++i) {
            check_stop(stop);
            files[i].open(folder / name(i), access);
            if (files[i].bytes != listed[i].bytes || (i >= 2 && files[i].bytes > 16 * 1024 * 1024))
                throw std::runtime_error(std::string("wrong Qwen4 file size: ") + name(i));
        }
    }

public:
    PackageFiles(const PackageFiles&) = delete;
    PackageFiles& operator=(const PackageFiles&) = delete;

    /// Catalog check only: names and sizes, no asset data rights.
    static void inspect(const Path& folder) {
        Handles temporary;
        open_names(temporary, folder, FILE_READ_ATTRIBUTES, {});
    }

    /// Damaged bytes in a file of the listed size are not found here; compare
    /// the SHA-256 values in adaptive_moe.json for that. directory() below
    /// checks the headers, which name one exact GGUF release.
    explicit PackageFiles(const Path& folder, std::stop_token stop = {}) {
        open_names(files_, folder, GENERIC_READ, stop);
    }

    GgufDirectory directory(std::stop_token stop = {}) const {
        return GgufDirectory({files_[0].bytes, files_[1].bytes},
            [&](size_t i, uint64_t offset, std::span<unsigned char> out) {
                files_[i].read(offset, out.data(), static_cast<DWORD>(out.size()));
            }, stop);
    }

    std::string text(std::string_view filename) const {
        for (size_t i = 2; i < marker; ++i)
            if (filename == name(i)) return files_[i].text();
        throw std::invalid_argument("not a Qwen4 text asset");
    }
};

} // namespace flm::qwen4::adaptive
