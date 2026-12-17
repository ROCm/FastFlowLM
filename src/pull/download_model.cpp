/// \file download_model.cpp
/// \brief Download model class
/// \author FastFlowLM Team
/// \date 2025-06-24
/// \version 0.9.24
/// \note This class for curl download
#include "download_model.hpp"
#include "download_tls.hpp"
#include <curl/curl.h>
#include <fstream>
#include <iostream>
#include <filesystem>
#include <iomanip>
#include <thread>
#include <chrono>
#include <mutex>
#include "utils/utils.hpp"
#include "nlohmann/json.hpp"
#include "picosha2.h" 
#include "sha1.hpp"
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace download_utils {

/// \brief Calculates the SHA256 hash of a file.
/// \param file_path The path to the file.
/// \return A string representing the hex digest of the hash, or an empty string on error.
std::string calculate_file_sha256(const std::string& file_path) {
    std::ifstream file(file_path, std::ios::binary);
    if (!file.is_open()) {
        return ""; 
    }

    std::vector<unsigned char> hash(picosha2::k_digest_size);
    picosha2::hash256(file, hash.begin(), hash.end());
    return picosha2::bytes_to_hex_string(hash.begin(), hash.end());
}

std::string calculate_git_blob_oid(const std::string& file_path) {
    std::ifstream file(file_path, std::ios::binary);
    if (!file.is_open()) {
        return "";
    }
    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::ostringstream oss;
    oss << "blob " << size << '\0';  // Git blob header
    oss << file.rdbuf();             

    std::string blob_data = oss.str();
    SHA1 sha1;
    sha1.update(blob_data);
    return sha1.final();
}

// Global variable to track if progress bar was shown
static bool g_progress_bar_shown = false;

/// \brief Hide the cursor
void hide_cursor() {
    std::cout << "\033[?25l" << std::flush;
}

/// \brief Show the cursor
void show_cursor() {
    std::cout << "\033[?25h" << std::flush;
}

/// \brief Callback function for libcurl to write data to a file
/// \param ptr the pointer to the data
/// \param size the size of the data
/// \param nmemb the number of items
/// \param stream the stream to write to
/// \return the number of bytes written
size_t write_data_to_file(void* ptr, size_t size, size_t nmemb, FILE* stream) {
    size_t written = fwrite(ptr, size, nmemb, stream);
    return written;
}

/// \brief Callback function for libcurl to write data to a string
/// \param ptr the pointer to the data
/// \param size the size of the data
/// \param nmemb the number of items
/// \param userdata the string to write to
/// \return the number of bytes written
size_t write_data_to_string(void* ptr, size_t size, size_t nmemb, std::string* userdata) {
    userdata->append((char*)ptr, size * nmemb);
    return size * nmemb;
}

/// \brief Progress callback function
/// \param clientp the client pointer
/// \param dltotal the total download size
/// \param dlnow the current download size
/// \param ultotal the total upload size
/// \param ulnow the current upload size
/// \return the progress
int progress_callback(void* clientp, double dltotal, double dlnow, double ultotal, double ulnow) {
    if (dltotal > 0) {
        using Clock = std::chrono::steady_clock;
        static Clock::time_point last_print_time = Clock::now();

        auto now = Clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_print_time);

        double percentage = (dlnow / dltotal) * 100.0;

        if (elapsed.count() >= 1000) {
            utils::enable_ansi_on_windows_once();

            double percentage = (dlnow / dltotal) * 100.0;
            double mb_now = dlnow / 1024.0 / 1024.0;
            double mb_total = dltotal / 1024.0 / 1024.0;

            std::cout << "\r\033[K"
                << "[FLM]  Downloading: " << std::fixed << std::setprecision(1)
                << percentage << "% (" << mb_now << "MB / " << mb_total << "MB)"
                << std::flush;

            g_progress_bar_shown = true;
            last_print_time = now;
        }
    }
    return 0;
}

namespace {

FILE* open_part_file(const std::filesystem::path& path, bool append) {
#ifdef _WIN32
    return _wfopen(path.c_str(), append ? L"ab" : L"wb");
#else
    // Create with an explicit 0644 rather than fopen's implicit 0666, so a
    // permissive umask never leaves downloaded model files world-writable.
    const int fd = ::open(path.c_str(),
                          O_WRONLY | O_CREAT | O_CLOEXEC | (append ? O_APPEND : O_TRUNC),
                          S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH);
    if (fd < 0) return nullptr;
    FILE* fp = fdopen(fd, append ? "ab" : "wb");
    if (!fp) ::close(fd);
    return fp;
#endif
}

bool promote_atomically(const std::filesystem::path& part,
                        const std::filesystem::path& destination) {
#ifdef _WIN32
    return MoveFileExW(part.c_str(), destination.c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    std::error_code error;
    std::filesystem::rename(part, destination, error);
    return !error;
#endif
}

bool request_hash_matches(const DownloadRequest& request,
                          const std::filesystem::path& path) {
    const std::string actual = request.hash_algorithm == HashAlgorithm::Sha256
        ? calculate_file_sha256(path.string())
        : calculate_git_blob_oid(path.string());
    return actual == request.expected_hash;
}

std::string trimmed(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::string read_token_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) return {};
    return trimmed({std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()});
}

/// \brief set the TLS options of a transfer (download_tls.hpp: verified unless FLM_INSECURE_DOWNLOAD=1)
void apply_tls(CURL* curl, const TlsSettings& tls) {
    if (!tls.verify_peer) {
        static std::once_flag warned;
        std::call_once(warned, [] {
            header_print("WARNING", "FLM_INSECURE_DOWNLOAD is set: downloads do not verify TLS certificates");
        });
    }
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, tls.verify_peer);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, tls.verify_host);
    // a CA bundle path compiled into libcurl that this system does not have (#1288)
    static const std::string ca_bundle = curl_ca_bundle(curl_version_info(CURLVERSION_NOW), CURLVERSION_SEVENTH);
    if (!ca_bundle.empty()) curl_easy_setopt(curl, CURLOPT_CAINFO, ca_bundle.c_str());
    long options = 0;
    if (tls.native_ca) options |= CURLSSLOPT_NATIVE_CA;
    if (tls.revoke_best_effort) options |= CURLSSLOPT_REVOKE_BEST_EFFORT;
    if (options) curl_easy_setopt(curl, CURLOPT_SSL_OPTIONS, options);
}

/// \brief after a failed transfer: the curl error, and for a refused certificate what to do
void report_curl_error(CURLcode result) {
    std::cerr << "CURL error: " << curl_easy_strerror(result) << std::endl;
    if (!is_tls_error(static_cast<int>(result))) return;
    static std::once_flag hinted;   // once per process, not once per retry
    std::call_once(hinted, [] { std::cerr << tls_failure_hint() << std::endl; });
}

/// \brief authorize a request to Hugging Face with the user's token, if any
/// \return the header list the caller frees once the transfer is done, or nullptr
/// \note Only https://huggingface.co/ gets the token, and with TLS verification
///       on even under FLM_INSECURE_DOWNLOAD: the token never travels over an
///       unverified connection. libcurl drops a custom Authorization header when a
///       redirect leaves the host, so the signed storage URL a file download is
///       sent on to never sees it. Callers ask for it only for sources that need
///       it: the Hub answers 401 to an expired token even on a public repo.
curl_slist* apply_huggingface_auth(CURL* curl, const std::string& url) {
    if (url.rfind("https://huggingface.co/", 0) != 0) return nullptr;
    const std::string token = huggingface_token();
    if (token.empty()) return nullptr;
    curl_slist* headers = curl_slist_append(nullptr, ("Authorization: Bearer " + token).c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    apply_tls(curl, verified_tls_settings());
    return headers;
}

}  // namespace

std::string huggingface_token() {
    for (const char* name : {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}) {
        if (const char* value = std::getenv(name)) {
            if (auto token = trimmed(value); !token.empty()) return token;
        }
    }
    if (const char* path = std::getenv("HF_TOKEN_PATH")) {
        return read_token_file(path);
    }
    if (const char* home = std::getenv("HF_HOME")) {
        return read_token_file(std::filesystem::path(home) / "token");
    }
#ifdef _WIN32
    const char* user_home = std::getenv("USERPROFILE");
#else
    const char* user_home = std::getenv("HOME");
#endif
    if (!user_home) return {};
    return read_token_file(std::filesystem::path(user_home) / ".cache" / "huggingface" / "token");
}

bool url_accessible(const std::string& url, bool use_hf_token) {
    CURL* curl = curl_easy_init();
    if (!curl) return false;
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_NOBODY, 1L);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
    apply_tls(curl, tls_settings());
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "FastFlowLM/1.0");
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 10L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 30L);
    curl_slist* headers = use_hf_token ? apply_huggingface_auth(curl, url) : nullptr;

    long status = 0;
    const CURLcode result = curl_easy_perform(curl);
    if (result == CURLE_OK) {
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    } else if (is_tls_error(static_cast<int>(result))) {
        static std::once_flag hinted;
        std::call_once(hinted, [&] {
            std::cerr << url << ": " << curl_easy_strerror(result) << std::endl << tls_failure_hint() << std::endl;
        });
    }
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    // A transfer that is not HTTP, such as file://, has no response code.
    return result == CURLE_OK && (status == 0 || (status >= 200 && status < 400));
}

HttpResponse http_get(const std::string& url, bool use_hf_token) {
    HttpResponse response;
    CURL* curl = curl_easy_init();
    if (!curl) {
        response.error = "Failed to initialize CURL";
        return response;
    }
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_data_to_string);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response.body);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    // Verified even under FLM_INSECURE_DOWNLOAD, as a request with a token is: what this reads
    // (a revision's file hashes, its runtime_compatibility.json) is what the downloaded files
    // are then checked against. Nothing else sets its TLS options, so that switch's warning,
    // which would be untrue here and would precede the JSON of `flm list --json`, is not printed.
    apply_tls(curl, verified_tls_settings());
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "FastFlowLM/1.0");
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 10L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 30L);
    curl_slist* headers = use_hf_token ? apply_huggingface_auth(curl, url) : nullptr;

    const CURLcode result = curl_easy_perform(curl);
    if (result == CURLE_OK) {
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &response.status);
    } else {
        response.error = curl_easy_strerror(result);
        if (is_tls_error(static_cast<int>(result))) {
            static std::once_flag hinted;
            std::call_once(hinted, [] { std::cerr << tls_failure_hint() << std::endl; });
        }
    }
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    return response;
}

// A model file can be tens of GB, which a slow link takes hours to fetch: a
// transfer fails when it stalls (below kStallBytesPerSecond for kStallSeconds),
// never for taking long. A total CURLOPT_TIMEOUT cut a steady 2.5 MB/s
// download of a 20 GB file off every hour, three times, and the pull failed.
static constexpr long kStallBytesPerSecond = 1024;
static constexpr long kStallSeconds = 120;

static void apply_transfer_timeouts(CURL* curl) {
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, kStallBytesPerSecond);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, kStallSeconds);
}

bool download_file_atomic(const DownloadRequest& request,
                          std::function<void(double)> progress_cb) {
    if (request.expected_hash.empty()) {
        std::cerr << "Missing expected hash for: " << request.destination << std::endl;
        return false;
    }

    std::error_code error;
    std::filesystem::create_directories(request.destination.parent_path(), error);
    if (error) {
        std::cerr << "Failed to create download directory: " << error.message() << std::endl;
        return false;
    }

    const std::filesystem::path part(request.destination.string() + ".part");
    std::uint64_t offset = 0;
    if (std::filesystem::exists(part, error)) {
        offset = std::filesystem::file_size(part, error);
        if (error) {
            return false;
        }
        if (offset > request.expected_size) {
            std::filesystem::remove(part, error);
            if (error) {
                return false;
            }
            offset = 0;
        }
    }

    if (offset < request.expected_size) {
        CURL* curl = curl_easy_init();
        if (!curl) {
            std::cerr << "Failed to initialize CURL" << std::endl;
            return false;
        }
        FILE* fp = open_part_file(part, offset != 0);
        if (!fp) {
            curl_easy_cleanup(curl);
            std::cerr << "Failed to open partial file for writing: " << part << std::endl;
            return false;
        }

        g_progress_bar_shown = false;
        hide_cursor();
        curl_easy_setopt(curl, CURLOPT_URL, request.url.c_str());
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_data_to_file);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, fp);
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
        apply_tls(curl, tls_settings());
        curl_easy_setopt(curl, CURLOPT_USERAGENT, "FastFlowLM/1.0");
        apply_transfer_timeouts(curl);
        curl_slist* headers = request.use_hf_token
            ? apply_huggingface_auth(curl, request.url) : nullptr;
        if (offset != 0) {
            curl_easy_setopt(curl, CURLOPT_RESUME_FROM_LARGE,
                             static_cast<curl_off_t>(offset));
        }
        if (progress_cb) {
            curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
            curl_easy_setopt(curl, CURLOPT_PROGRESSFUNCTION, progress_callback);
        }

        const CURLcode result = curl_easy_perform(curl);
        fclose(fp);
        curl_slist_free_all(headers);
        curl_easy_cleanup(curl);
        show_cursor();
        if (g_progress_bar_shown) {
            std::cout << std::endl;
        }
        if (result != CURLE_OK) {
            report_curl_error(result);
            return false;  // Keep the partial file for the next resume attempt.
        }
    }

    const std::uint64_t completed_size = std::filesystem::file_size(part, error);
    if (error || completed_size != request.expected_size ||
        !request_hash_matches(request, part)) {
        std::filesystem::remove(part, error);
        header_print("FLM", "Downloaded file size or hash did not match.");
        return false;
    }

    if (!promote_atomically(part, request.destination)) {
        std::cerr << "Failed to atomically promote: " << request.destination << std::endl;
        return false;
    }
    header_print("FLM", "Download completed: " << request.destination.string());
    return true;
}

/// \brief Download a file from URL to a local file
/// \param url the URL to download from
/// \param local_path the local path to save the file
/// \param progress_cb the progress callback
/// \return true if the file is downloaded, false otherwise
bool download_file(const std::string& url, const std::string& local_path, bool is_lfs, std::string remote_oid, 
                   std::function<void(double)> progress_cb) {
    // Reset progress bar tracking for this download
    g_progress_bar_shown = false;
    
    CURL* curl = curl_easy_init();
    if (!curl) {
        std::cerr << "Failed to initialize CURL" << std::endl;
        return false;
    }

    // Create directory if it doesn't exist
    std::filesystem::path path(local_path);
    std::filesystem::create_directories(path.parent_path());

    FILE* fp = open_part_file(path, false);
    if (!fp) {
        std::cerr << "Failed to open file for writing: " << local_path << std::endl;
        curl_easy_cleanup(curl);
        return false;
    }

    // Hide cursor before starting download
    hide_cursor();

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_data_to_file);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, fp);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    apply_tls(curl, tls_settings());
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "FastFlowLM/1.0");
    apply_transfer_timeouts(curl);

    // Set progress callback if provided
    if (progress_cb) {
        curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(curl, CURLOPT_PROGRESSFUNCTION, progress_callback);
    }

    CURLcode res = curl_easy_perform(curl);
    
    fclose(fp);
    curl_easy_cleanup(curl);

    // Show cursor after download completes
    show_cursor();

    if (res != CURLE_OK) {
        report_curl_error(res);
        std::filesystem::remove(local_path); // Remove partial download
        return false;
    }

    // Only add newline if progress bar was shown
    if (g_progress_bar_shown) {
        std::cout << std::endl;
    }

    if (1) {
        header_print("FLM", "Checking Hash...");
        std::string local_oid = is_lfs ? calculate_file_sha256(local_path) : calculate_git_blob_oid(local_path);
        if (local_oid != remote_oid) {
            header_print("FLM", "Hash not matched!");
            show_cursor(); // Show cursor on error
            return false;
        }
    }


    header_print("FLM", "Download completed: " << local_path);
    return true;
}

static bool download_with_retry(const std::string& url, const std::string& local_path, bool is_lfs, std::string remote_oid,
    std::function<void(double)> progress_cb, int max_retries = 3) {
    int attempt = 0;
    while (attempt < max_retries) {
        if (download_file(url, local_path, is_lfs, remote_oid, progress_cb)) {
            return true; 
        }
        header_print("FLM", "Download failed (attempt " << (attempt + 1) << "/" << max_retries << ")"); 
        if(attempt < max_retries - 1)
            header_print("FLM", "Retrying...");
        attempt++;
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }

    return false;
}

static std::uint64_t part_size(const DownloadRequest& request) {
    std::error_code error;
    const auto size = std::filesystem::file_size(request.destination.string() + ".part", error);
    return error ? 0 : size;
}

/// \brief Download with resume. An attempt that fails after growing the .part
/// file resumes from there and does not count against max_retries, so a slow
/// but working link finishes; only attempts that make no progress do, and
/// kMaxAttempts bounds the total.
static bool download_with_retry(const DownloadRequest& request,
                                std::function<void(double)> progress_cb,
                                int max_retries = 3) {
    constexpr int kMaxAttempts = 100;
    int stalled = 0;
    for (int attempt = 1; attempt <= kMaxAttempts; ++attempt) {
        const std::uint64_t before = part_size(request);
        if (download_file_atomic(request, progress_cb)) {
            return true;
        }
        const bool progressed = part_size(request) > before;
        if (!progressed) {
            ++stalled;
        }
        header_print("FLM", "Download failed (attempt " << attempt << ", "
                     << (progressed ? "resuming from the partial file" : "no progress") << "; "
                     << stalled << "/" << max_retries << " attempts without progress)");
        if (stalled >= max_retries) {
            return false;
        }
        header_print("FLM", "Retrying...");
        std::this_thread::sleep_for(std::chrono::seconds(progressed ? 1 : 5));
    }
    return false;
}

/// \brief Download content from URL to a string
/// \param url the URL to download from
/// \return the downloaded string
std::string download_string(const std::string& url) {
    CURL* curl = curl_easy_init();
    if (!curl) {
        std::cerr << "Failed to initialize CURL" << std::endl;
        return "";
    }

    std::string response;
    
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_data_to_string);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    apply_tls(curl, tls_settings());
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "FastFlowLM/1.0");
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 60L); // 1 minute timeout

    CURLcode res = curl_easy_perform(curl);
    curl_easy_cleanup(curl);

    if (res != CURLE_OK) {
        report_curl_error(res);
        return "";
    }

    return response;
}

/// \brief Download multiple files with progress tracking
/// \param downloads the downloads
/// \param progress_cb the progress callback
/// \return true if the files are downloaded, false otherwise
bool download_multiple_files(const nlohmann::json downloads,
                           std::function<void(size_t, size_t)> progress_cb) {
    size_t total_files = downloads.size();
    size_t completed_files = 0;

    // Hide cursor before starting downloads
    //hide_cursor();

    for (auto& file : downloads) {
        std::string url = file["url"];
        std::string local_path = file["localpath"];
        std::string filename = std::filesystem::path(url).filename().string();
        std::string remote_oid = file["oid"];
        bool is_lfs = file["is_lfs"];
        DownloadRequest request{
            url,
            local_path,
            file["expected_size"].get<std::uint64_t>(),
            file.value("hash_algorithm", std::string()) == "sha256"
                ? HashAlgorithm::Sha256
                : HashAlgorithm::GitBlobSha1,
            remote_oid,
            file.value("use_hf_token", false)};

        // cut "?download=true"
        if (filename.find("?download=true") != std::string::npos) {
            filename = filename.substr(0, filename.find("?download=true"));
        }
        header_print("FLM", "Downloading " << (completed_files + 1) << "/" << total_files 
                  << ": " << filename);

        auto file_progress = [&](double percentage) {
            if (progress_cb) {
                progress_cb(completed_files, total_files);
            }
        };

        if (!download_with_retry(request, file_progress)) {
            std::cerr << "Failed to download: " << url << std::endl;
            //show_cursor(); // Show cursor on error
            return false;
        }

        completed_files++;
        if (progress_cb) {
            progress_cb(completed_files, total_files);
        }
    }

    // Show cursor after all downloads complete
    show_cursor();
    header_print("FLM", "All downloads completed successfully!");
    return true;
}

/// \brief Initialize CURL library (call this once at program startup)
/// \return true if the CURL library is initialized, false otherwise
bool init_curl() {
    CURLcode res = curl_global_init(CURL_GLOBAL_DEFAULT);
    if (res != CURLE_OK) {
        std::cerr << "Failed to initialize CURL library: " << curl_easy_strerror(res) << std::endl;
        return false;
    }
    return true;
}

/// \brief Cleanup CURL library (call this once at program shutdown)
void cleanup_curl() {
    curl_global_cleanup();
}

/// \brief RAII wrapper for CURL initialization
/// \return the CURL initializer
CurlInitializer::CurlInitializer() {
    if (!init_curl()) {
        throw std::runtime_error("Failed to initialize CURL");
    }
}

/// \brief Destructor
CurlInitializer::~CurlInitializer() {
    cleanup_curl();
}

} // namespace download_utils 