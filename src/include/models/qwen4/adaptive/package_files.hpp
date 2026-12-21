/// \file package_files.hpp
/// \brief Windows read leases for one independently pinned package generation.
#pragma once

#include "AutoModel/local_model_adaptive.hpp"
#include "models/qwen4/adaptive/directory.hpp"
#include "models/qwen4/adaptive/manifest.hpp"
#include "picosha2.h"
#include "utils/file_access.hpp"

#include <windows.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <stop_token>
#include <system_error>

namespace flm::qwen4::adaptive {

/// Single owner. Hold the marker and all six files through the last drain.
/// Metadata reopens check the requested names, never supply execution data.
class PackageFiles {
    friend class DirectReads;
    using Path = std::filesystem::path;
    struct Close {
        void operator()(HANDLE h) const noexcept { CloseHandle(h); }
    };
    struct Identity {
        uint64_t volume, bytes;
        std::array<unsigned char, 16> id;
        int64_t written, changed;
        bool operator==(const Identity&) const = default;
    };
    struct File {
        std::unique_ptr<void, Close> handle;
        Identity identity{};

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
            FILE_ID_INFO key{};
            FILE_STANDARD_INFO size{};
            FILE_BASIC_INFO times{};
            if (GetFileType(h) != FILE_TYPE_DISK ||
                !GetFileInformationByHandleEx(h, FileIdInfo, &key, sizeof(key)) ||
                !GetFileInformationByHandleEx(h, FileStandardInfo, &size, sizeof(size)) ||
                !GetFileInformationByHandleEx(h, FileBasicInfo, &times, sizeof(times)) ||
                size.Directory || size.DeletePending || size.EndOfFile.QuadPart < 0 ||
                (times.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))
                throw std::runtime_error("cannot identify regular Qwen4 package file");
            identity = {key.VolumeSerialNumber, static_cast<uint64_t>(size.EndOfFile.QuadPart), {},
                        times.LastWriteTime.QuadPart, times.ChangeTime.QuadPart};
            std::copy_n(key.FileId.Identifier, identity.id.size(), identity.id.begin());
        }

        // Synchronous preparation reads only. Always specify the offset, even
        // on a repeated text read after hashing the file through EOF.
        void read(uint64_t offset, void* out, DWORD bytes) const {
            OVERLAPPED at{};
            at.Offset = static_cast<DWORD>(offset);
            at.OffsetHigh = static_cast<DWORD>(offset >> 32);
            DWORD got = 0;
            if (!ReadFile(handle.get(), out, bytes, &got, &at) || got != bytes)
                throw std::runtime_error("incomplete Qwen4 package read");
        }

        std::string text() const {
            std::string data(static_cast<size_t>(identity.bytes), '\0');
            read(0, data.data(), static_cast<DWORD>(data.size()));
            return data;
        }
    };

    static constexpr size_t marker = kAssetNames.size();
    std::array<File, marker + 1> files_;
    static const char* name(size_t i) {
        return i == marker ? catalog::kAdaptiveMoeMarker : kAssetNames[i];
    }

    // A second marker can appear even while the seven leases are intact.
    // Recheck the registered names without invoking any package reader.
    static void check_exclusive(const Path& folder) {
        for (const auto& format : catalog::local_package_formats()) {
            if (format.marker == catalog::kAdaptiveMoeMarker) continue;
            std::error_code error;
            const auto status = std::filesystem::symlink_status(folder / format.marker, error);
            if (status.type() != std::filesystem::file_type::not_found)
                throw std::runtime_error("conflicting or inaccessible package marker: " + format.marker);
        }
    }

public:
    PackageFiles(const PackageFiles&) = delete;
    PackageFiles& operator=(const PackageFiles&) = delete;

    /// Requires separate load-phase admission, including file-cache charges.
    /// Never call this as part of discovery or on a warm request.
    PackageFiles(const Path& folder, const PackagePins& trusted, std::stop_token stop = {}) {
        const auto check_stop = [&] {
            if (stop.stop_requested()) throw std::runtime_error("Qwen4 verification cancelled");
        };
        check_stop();
        check_exclusive(folder);
        auto& manifest = files_[marker];
        manifest.open(folder / name(marker), GENERIC_READ);
        if (manifest.identity.bytes > kManifestLimit)
            throw std::runtime_error("invalid adaptive_moe.json size");
        validate_manifest(manifest.text(), trusted);
        for (size_t i = 0; i < marker; ++i) {
            check_stop();
            files_[i].open(folder / name(i), GENERIC_READ);
            const auto bytes = files_[i].identity.bytes;
            if (bytes != trusted[i].bytes || (i >= 2 && bytes > 16 * 1024 * 1024))
                throw std::runtime_error(std::string("wrong Qwen4 file size: ") + name(i));
        }
        std::array<unsigned char, 65536> buffer;
        for (size_t i = 0; i < marker; ++i) {
            picosha2::hash256_one_by_one hash;
            for (uint64_t pos = 0; pos < trusted[i].bytes;) {
                check_stop();
                const auto n = static_cast<DWORD>(std::min<uint64_t>(buffer.size(), trusted[i].bytes - pos));
                files_[i].read(pos, buffer.data(), n);
                hash.process(buffer.begin(), buffer.begin() + n);
                pos += n;
            }
            hash.finish();
            if (picosha2::get_hash_hex_string(hash) != trusted[i].sha256)
                throw std::runtime_error(std::string("Qwen4 SHA-256 mismatch: ") + name(i));
        }
        check_current(folder);
        check_stop();
    }

    void check_current(const Path& folder) const {
        check_exclusive(folder);
        for (size_t i = 0; i < files_.size(); ++i) {
            File current;
            current.open(folder / name(i), FILE_READ_ATTRIBUTES);
            if (current.identity != files_[i].identity)
                throw std::runtime_error(std::string("Qwen4 package file changed: ") + name(i));
        }
    }

    GgufDirectory directory(std::stop_token stop = {}) const {
        return GgufDirectory({files_[0].identity.bytes, files_[1].identity.bytes},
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
