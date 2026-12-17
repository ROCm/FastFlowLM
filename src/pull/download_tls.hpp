/// \file download_tls.hpp
/// \brief how model downloads verify TLS
/// \note Every transfer verifies the server's certificate and host name, libcurl's own default.
///       On Windows libcurl uses the system certificate store (the shipped libcurl is
///       Schannel; CURLSSLOPT_NATIVE_CA does the same for an OpenSSL build), so a corporate
///       root CA installed in Windows is trusted. A revocation check that cannot be completed
///       (an offline CRL or OCSP server behind a proxy) does not fail the download
///       (CURLSSLOPT_REVOKE_BEST_EFFORT); a revoked certificate still does.
///       FLM_INSECURE_DOWNLOAD=1 turns verification off, explicitly and with a warning.
///       Elsewhere a libcurl built on another distribution can carry a CA bundle path that does
///       not exist here (the FastFlow SDK's has Red Hat's on Ubuntu, #1288); then ca_bundle_override
///       names the bundle to use instead.
///       No curl header here, so a host test can check the settings without libcurl.
#pragma once

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

namespace download_utils {

/// what download_model.cpp passes to CURLOPT_SSL_VERIFYPEER / CURLOPT_SSL_VERIFYHOST / CURLOPT_SSL_OPTIONS
struct TlsSettings {
    long verify_peer = 1;
    long verify_host = 2;
    bool native_ca = false;              ///< CURLSSLOPT_NATIVE_CA (Windows)
    bool revoke_best_effort = false;     ///< CURLSSLOPT_REVOKE_BEST_EFFORT (Windows)
};

/// FLM_INSECURE_DOWNLOAD set to anything but "" or "0"
inline bool insecure_download_requested() {
    const char* value = std::getenv("FLM_INSECURE_DOWNLOAD");
    return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

/// verification on, whatever FLM_INSECURE_DOWNLOAD says: for a request that carries a credential,
/// and for one whose answer says which hashes downloads must have (http_get)
inline TlsSettings verified_tls_settings() {
    TlsSettings s;
#ifdef _WIN32
    s.native_ca = true;
    s.revoke_best_effort = true;
#endif
    return s;
}

/// the TLS settings for a download: verified, unless FLM_INSECURE_DOWNLOAD asks otherwise
inline TlsSettings tls_settings() {
    if (!insecure_download_requested()) return verified_tls_settings();
    TlsSettings s;
    s.verify_peer = 0;
    s.verify_host = 0;
    return s;
}

/// the bundles libcurl's own builds look for (Debian/Ubuntu, Red Hat/Fedora, SUSE, Alpine/macOS)
inline constexpr const char* kKnownCaBundles[] = {
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/ca-bundle.pem",
    "/etc/ssl/cert.pem",
};

/// the CA bundle to pass to CURLOPT_CAINFO, or "" to keep libcurl's compiled-in default
/// \param compiled_cainfo curl_version_info()->cainfo, may be null
/// \note Only when that default is missing: SSL_CERT_FILE or CURL_CA_BUNDLE if they name a file,
///       else the first known bundle that exists. Never on Windows, which uses the system store.
inline std::string ca_bundle_override([[maybe_unused]] const char* compiled_cainfo) {
#ifdef _WIN32
    return {};
#else
    auto is_file = [](const char* path) {
        std::error_code ec;
        return path != nullptr && path[0] != '\0' && std::filesystem::is_regular_file(path, ec);
    };
    if (is_file(compiled_cainfo)) return {};
    for (const char* name : {"SSL_CERT_FILE", "CURL_CA_BUNDLE"}) {
        if (const char* value = std::getenv(name); is_file(value)) return value;
    }
    for (const char* path : kKnownCaBundles) {
        if (is_file(path)) return path;
    }
    return {};
#endif
}

/// the CA bundle to pass to CURLOPT_CAINFO for a handle, or "" to keep libcurl's default
/// \param info curl_version_info(CURLVERSION_NOW); its cainfo exists from struct age 7 (libcurl 7.70)
/// \note A template, so this header needs no curl include: Info is curl_version_info_data.
template <class Info>
std::string curl_ca_bundle(const Info* info, int cainfo_age) {
    const char* compiled = info != nullptr && info->age >= cainfo_age ? info->cainfo : nullptr;
    return ca_bundle_override(compiled);
}

/// whether a curl result code means the certificate (or the TLS handshake) was refused:
/// CURLE_SSL_CONNECT_ERROR (35), CURLE_PEER_FAILED_VERIFICATION (60), CURLE_SSL_CACERT_BADFILE (77),
/// CURLE_SSL_ISSUER_ERROR (83)
inline bool is_tls_error(int curl_code) {
    return curl_code == 35 || curl_code == 60 || curl_code == 77 || curl_code == 83;
}

/// the line printed after a TLS failure: what to check, and the way out
inline std::string tls_failure_hint() {
    return "The server's TLS certificate could not be verified. Behind a corporate proxy, install its root "
           "certificate in the system store; to download without verification (insecure), set "
           "FLM_INSECURE_DOWNLOAD=1. Requests that carry a Hugging Face token, and the update check of an "
           "-oga-hipep model (flm list --check-updates, flm pull --update), are always verified: for those, "
           "only the root certificate helps.";
}

}  // namespace download_utils
