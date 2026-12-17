/// \file model_downloader.hpp
/// \brief Model downloader class
/// \author FastFlowLM Team
/// \date 2025-06-24
/// \version 0.9.24
/// \note This class is used to download models from the huggingface
#pragma once

#include "model_list.hpp"
#include "download_model.hpp"
#include "model_update.hpp"
#include "nlohmann/json.hpp"
#include <filesystem>
#include <optional>
#include <vector>
#include <string>
#include <iostream>
#include <string_view>

struct ModelFileSource {
    std::string url;
    std::string revision;
    bool use_hf_token = false;
};

ModelFileSource resolve_file_source(
    const nlohmann::json& model_info,
    std::string_view filename,
    bool use_modelscope);

// The folder of the model directory that a catalog file entry is in ("decoder" for
// decoder/model.onnx), or none for a file at the top of the directory or an entry that
// does not stay inside it ("/vision/x.bin", "C:x.bin", "../x.bin")
std::optional<std::string> model_file_folder(std::string_view file);

class ModelDownloader {
public:

    enum class ModelStatus { Ready, Missing, Outdated,  Incompatible};

    ModelDownloader(model_list& models);
    
    // Check if model is already downloaded.
    // When fast_check is true, only the local presence + version compatibility
    // are checked; no HuggingFace metadata is fetched and no per-file hash
    // verification / cleanup is performed. Use this for cheap status queries
    // such as `flm list`.
    ModelStatus is_model_downloaded(const std::string& model_tag, bool sub_process_mode=0, bool fast_check=false);
    
    // Download model files if not present
    bool pull_model(const std::string& model_tag, bool use_modelscope = false, bool force_redownload = false);
    
    // Describe what a pull would fetch, without network requests or cache changes.
    std::string preview_pull(const std::string& model_tag, bool use_modelscope = false, bool force_redownload = false);

    // Get list of missing files for a model
    std::vector<std::string> get_missing_files(const std::string& model_tag);
    
    // Get list of present files for a model
    std::vector<std::string> get_present_files(const std::string& model_tag);
    
    // Remove a model and all its files
    bool remove_model(const std::string& model_tag, bool sub_process_mode=0);
    
    bool check_model(const std::string& model_tag, bool use_modelscope=0, bool sub_process_mode=0);

    // The hip-ep version this FastFlowLM runs, which newer files of an oga-hipep model
    // must not need more than. Unset in a build without the oga-hipep backend.
    void set_hipep_runtime(std::optional<flm::model_update::Version> version) { hipep_runtime = version; }

    // Compare an installed oga-hipep model with the newest revision of its Hugging Face
    // repo (`flm list --check-updates`). Asks the Hub; reads the record in the model
    // folder; changes nothing.
    flm::model_update::Check check_update(const std::string& model_tag,
                                          const flm::model_update::Fetch& fetch = download_utils::http_get);

    // Move an oga-hipep model to that revision (`flm pull <tag> --update`): only the
    // files that differ are downloaded, all of them with --force. A model that is not
    // installed is pulled first. Nothing else updates a model: a plain pull, run and
    // serve keep the revision that is installed.
    bool update_model(const std::string& model_tag, bool force_redownload = false,
                      const flm::model_update::Fetch& fetch = download_utils::http_get);

    // Get download progress callback
    std::function<void(size_t, size_t)> get_progress_callback();

    void model_not_found(const std::string& model_tag);

    // Tags that name this tag as their base_model and have files on disk
    std::vector<std::string> installed_dependants(const std::string& model_tag);

private:
    model_list& supported_models;
    download_utils::CurlInitializer curl_init;
    std::optional<flm::model_update::Version> hipep_runtime;

    // The catalog entry as the files on disk are: an oga-hipep model that `flm pull`
    // recorded a revision for has that revision's source, files and hashes, so that
    // presence, verification and repair all describe what is installed.
    std::pair<std::string, nlohmann::json> installed_info(const std::string& model_tag);

    // After a pull installed or verified the catalog's revision of an oga-hipep model:
    // write the record that says so.
    void record_catalog_revision(const std::string& model_tag);
    
    // Readiness of the tag's own folder only (no base_model look-through)
    ModelStatus own_model_status(const std::string& model_tag, bool sub_process_mode, bool fast_check);

    // pull_model for the tag's own folder only (the base is pulled first by pull_model)
    bool pull_own_model(const std::string& model_tag, bool use_modelscope, bool force_redownload);

    // check_model for the tag's own folder only
    bool check_own_model(const std::string& model_tag, bool use_modelscope, bool sub_process_mode);

    // Check if a specific file exists
    bool file_exists(const std::string& file_path);
    
    // Get the full path for a model file
    std::string get_model_file_path(const std::string& model_path, const std::string& filename);
    
    // Build download URLs for model files
    std::pair<nlohmann::json, float> build_download_list(
        const std::string& model_tag, bool modelscope=0, bool force_redownload=false);

    // Settle which source a pull of an entry with a preferred one uses
    void choose_pull_source(const std::string& model_tag, bool use_modelscope, bool force_redownload, bool offline = false);

    // bool check_model_compatibility(const std::string& model_tag);
    ModelStatus check_model_compatibility(const std::string& model_tag, bool sub_process_mode=0);

    // Verify per-file integrity against HuggingFace metadata and remove any
    // corrupted files. Returns true if all files passed verification.
    bool verify_and_clean_files(const std::string& model_tag, bool use_modelscope=0, bool sub_process_mode=0);
}; 