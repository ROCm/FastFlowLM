/// \file reader.hpp
/// \brief Optional metadata-only ggml-base adapter. No file download or model construction.
#pragma once
#include "storage.hpp"
#include <string_view>

namespace flm::hybrid::storage {
struct Inspection { Error error; Manifest manifest{}; };
// For qwen4 the caller must verify the first 11,006,548 bytes of the pinned first shard
// independently, supply their SHA-256 and keep the file stable through all ReadAt calls.
// This adapter checks that assertion against the profile; it hashes neither directory nor payload.
Inspection inspect_gguf(const char* path, Artifact, std::string_view verified_prefix_sha256 = {});
} // namespace flm::hybrid::storage
