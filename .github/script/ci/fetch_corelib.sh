#!/usr/bin/env bash
# Download and verify the ryzenai-corelib Windows SDK zip that FastFlowLM is
# pinned to. This is the Linux twin of `fetch_corelib.ps1 -DownloadOnly`, so a
# self-hosted Linux runner can fetch the zip and hand it to the Windows build.
#
#   1. Reads the version (e.g. 0.259.0) from the #error check in
#      src/include/core/corelib_api.hpp.
#   2. Looks through the plain folder pages of the internal Artifactory. It
#      holds one folder per corelib CI build, run-<number>/; the newest run
#      that has a .zip whose file name names the version is the one used.
#      Only plain downloads are used: the REST API (api/storage) answers 403
#      without a login.
#   3. Downloads it and checks its SHA-256 against the X-Checksum-Sha256
#      header Artifactory sends.
#
# Nothing is unpacked here; fetch_corelib.ps1 -ArchivePath does that.
#
# Usage: fetch_corelib.sh --out-dir DIR [--name-filter REGEX]
#   --out-dir      Where the zip is kept (created if missing).
#   --name-filter  An extended regex the archive path must also match. Use it
#                  if one version has more than one .zip.
#
# In GitHub Actions it also writes `version=<x.y.z>` and `archive=<zip path>`
# to $GITHUB_OUTPUT.
set -Eeuo pipefail

# Any error ends the script as a GitHub annotation, so it shows on the run's
# page. Newlines must be escaped in one.
fail() {
    local message="$1"
    message=${message//%/%25}
    message=${message//$'\r'/%0D}
    message=${message//$'\n'/%0A}
    echo "::error title=fetch_corelib.sh::$message"
    exit 1
}

# Catch failures we did not handle by hand, too.
trap 'fail "unexpected error at line $LINENO: $BASH_COMMAND"' ERR

# CORELIB_BASE_URL overrides the Artifactory folder (for local tests only).
base_url="${CORELIB_BASE_URL:-https://xcoartifactory.xilinx.com/artifactory/aie-ipu-prod-local/com/amd/ryzenai-corelib/sdk/windows/main/}"
base_url="${base_url%/}/"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../../.." && pwd)"
header_path="$repo_root/src/include/core/corelib_api.hpp"

out_dir=""
name_filter=""

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --out-dir)
                [[ $# -ge 2 ]] || fail "--out-dir needs a value"
                out_dir="$2"
                shift 2
                ;;
            --name-filter)
                [[ $# -ge 2 ]] || fail "--name-filter needs a value"
                name_filter="$2"
                shift 2
                ;;
            *)
                fail "unknown argument '$1'; usage: fetch_corelib.sh --out-dir DIR [--name-filter REGEX]"
                ;;
        esac
    done
    [[ -n "$out_dir" ]] || fail "--out-dir is required"
}

# Common curl options: fail on HTTP errors, follow redirects, 3 attempts.
curl_get() {
    curl --fail --silent --show-error --location \
        --retry 2 --retry-delay 2 --retry-all-errors "$@"
}

# Reads "0.259.0" from "#if RYZENAI_CORELIB_VERSION_MAJOR != 0 || ...".
# Sets the global pinned_version.
read_pinned_version() {
    [[ -f "$header_path" ]] || fail "no header at $header_path"
    local numbers=()
    local part
    for part in MAJOR MINOR PATCH; do
        local hits
        hits=$(grep -oE "RYZENAI_CORELIB_VERSION_${part}[[:space:]]*!=[[:space:]]*[0-9]+" "$header_path" || true)
        local hit_count=0
        if [[ -n "$hits" ]]; then
            hit_count=$(printf '%s\n' "$hits" | grep -c .)
        fi
        if [[ "$hit_count" -ne 1 ]]; then
            fail "expected one 'RYZENAI_CORELIB_VERSION_$part != N' in $header_path, found $hit_count"
        fi
        numbers+=("${hits##*[!0-9]}")
    done
    pinned_version="${numbers[0]}.${numbers[1]}.${numbers[2]}"
}

# The entries of one Artifactory folder page. Folder names end in "/".
# Sets the global folder_entries array.
list_folder() {
    local relative="$1"
    local folder_url="$base_url$relative"
    echo "list: $folder_url"
    local page
    if ! page=$(curl_get "$folder_url"); then
        fail "could not list $folder_url"
    fi

    local links
    links=$(printf '%s\n' "$page" | grep -oE 'href="[^"?#]+"' | sed -E 's/^href="(.*)"$/\1/' || true)

    folder_entries=()
    local -A seen=()
    local link
    while IFS= read -r link; do
        [[ -n "$link" ]] || continue
        # Skip the parent link and links that leave this folder.
        [[ "$link" != "../" ]] || continue
        [[ ! "$link" =~ ^(/|[A-Za-z]+:) ]] || continue
        [[ -z "${seen[$link]:-}" ]] || continue
        seen[$link]=1
        folder_entries+=("$link")
    done <<< "$links"
}

# Every .zip in a folder, looking into subfolders up to $2 levels down.
# Appends to the global found_zips array.
find_zips() {
    local relative="$1"
    local depth="$2"
    list_folder "$relative"
    local entries=("${folder_entries[@]}")
    local entry
    for entry in "${entries[@]}"; do
        if [[ "${entry,,}" == *.zip ]]; then
            found_zips+=("$relative$entry")
            continue
        fi
        [[ "$entry" == */ ]] || continue
        [[ "$depth" -gt 0 ]] || continue
        find_zips "$relative$entry" $((depth - 1))
    done
}

# Turns a list of entries into indented lines for an error message.
indent_lines() {
    local line
    for line in "$@"; do
        printf '\n  %s' "$line"
    done
}

# The one .zip of the pinned version. The base folder holds one folder per CI
# build, run-<number>/ (plus latest/), and the version is only in the zip's
# file name, so look through the runs from the newest down and take the
# newest run that has a .zip of this version. Sets the global archive_path.
find_archive() {
    local version="$1"
    # Not part of a longer version: 0.259.0 must not match 0.259.01 or 10.259.0.
    local escaped_version="${version//./\\.}"
    local version_pattern="(^|[^0-9.])${escaped_version}([^0-9]|$)"

    list_folder ""
    local top_entries=("${folder_entries[@]}")
    local run_folders=()
    local sorted_runs
    sorted_runs=$(printf '%s\n' "${top_entries[@]}" | grep -E '^run-[0-9]+/$' | sort -t- -k2,2nr || true)
    if [[ -n "$sorted_runs" ]]; then
        mapfile -t run_folders <<< "$sorted_runs"
    fi

    echo "${#run_folders[@]} run folders under $base_url, newest ${run_folders[0]:-}"
    if [[ ${#run_folders[@]} -eq 0 ]]; then
        fail "no run-<number>/ folders under $base_url; it holds:$(indent_lines "${top_entries[@]}")"
    fi

    local run
    for run in "${run_folders[@]}"; do
        found_zips=()
        find_zips "$run" 1

        # Keep zips whose file name names the version. Each run also has a
        # <name>.pdb.zip of debug symbols; skip it.
        local candidates=()
        local zip_path
        for zip_path in "${found_zips[@]}"; do
            [[ "${zip_path,,}" != *.pdb.zip ]] || continue
            local file_name="${zip_path##*/}"
            printf '%s\n' "$file_name" | grep -Eq -- "$version_pattern" || continue
            if [[ -n "$name_filter" ]]; then
                printf '%s\n' "$zip_path" | grep -Eiq -- "$name_filter" || continue
            fi
            candidates+=("$zip_path")
        done

        [[ ${#candidates[@]} -gt 0 ]] || continue
        if [[ ${#candidates[@]} -gt 1 ]]; then
            fail "several .zip files for corelib $version in $run; narrow it with --name-filter:$(indent_lines "${candidates[@]}")"
        fi
        echo "newest run with corelib ${version}: $run"
        archive_path="${candidates[0]}"
        return
    done

    # Nothing matched: show what the newest run holds, so the lookup can be fixed.
    list_folder "${run_folders[0]}"
    fail "no .zip named after corelib $version in any run folder under $base_url. The newest, ${run_folders[0]}, holds:$(indent_lines "${folder_entries[@]}")"
}

# A file's SHA-256, lower-case hex. Sets the global file_sha256.
compute_sha256() {
    local file_path="$1"
    local sum_line
    if ! sum_line=$(sha256sum -- "$file_path"); then
        fail "could not hash $file_path"
    fi
    file_sha256="${sum_line%% *}"
    # sha256sum puts a "\" in front when the file name has odd characters.
    file_sha256="${file_sha256#\\}"
}

# Artifactory sends a file's SHA-256 in the X-Checksum-Sha256 header.
# Sets the global remote_sha256.
read_remote_sha256() {
    local url="$1"
    local headers
    if ! headers=$(curl_get --head "$url"); then
        fail "could not reach $url"
    fi
    # With redirects there are several header blocks; the last one counts.
    local value
    value=$(printf '%s\n' "$headers" | grep -iE '^x-checksum-sha256:' | sed -n '$p' || true)
    value="${value#*:}"
    value=$(printf '%s' "$value" | sed -E 's/[[:space:]]+//g')
    remote_sha256="${value,,}"
    if [[ -z "$remote_sha256" ]]; then
        fail "Artifactory sent no X-Checksum-Sha256 header for $url"
    fi
}

# Downloads the pinned version's zip into out_dir. Sets the global zip_path.
save_archive() {
    local version="$1"
    find_archive "$version"
    local download_url="$base_url$archive_path"
    read_remote_sha256 "$download_url"
    zip_path="$out_dir/ryzenai-corelib-$version.zip"

    # A zip already here from an earlier run is reused when it matches
    # Artifactory's checksum, which is what a download is checked against too.
    local reuse=false
    if [[ -f "$zip_path" ]]; then
        compute_sha256 "$zip_path"
        [[ "$file_sha256" != "$remote_sha256" ]] || reuse=true
    fi

    if [[ "$reuse" == true ]]; then
        echo "reuse: $zip_path (sha256 matches Artifactory)"
    else
        # Older versions' zips are not needed any more.
        rm -f -- "$out_dir"/ryzenai-corelib-*.zip
        echo "download: $download_url"
        if ! curl_get --output "$zip_path" "$download_url"; then
            fail "could not download $download_url"
        fi
    fi

    compute_sha256 "$zip_path"
    if [[ "$file_sha256" != "$remote_sha256" ]]; then
        fail "zip sha256 mismatch: Artifactory says $remote_sha256, got $file_sha256"
    fi
    echo "CORELIB_ARCHIVE=$archive_path (sha256 $remote_sha256)"
}

main() {
    parse_args "$@"
    mkdir -p -- "$out_dir" || fail "could not create $out_dir"
    out_dir="$(cd "$out_dir" && pwd)"

    read_pinned_version
    echo "corelib_api.hpp pins ryzenai-corelib $pinned_version"

    save_archive "$pinned_version"
    echo "CORELIB_ZIP=$zip_path"

    if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
        printf 'version=%s\narchive=%s\n' "$pinned_version" "$zip_path" >> "$GITHUB_OUTPUT"
    fi
}

main "$@"
