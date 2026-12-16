#!/usr/bin/env bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Finds the newest artifact with an exact name that this repository made
# (not a fork) and that has not expired.
#
#   find_artifact.sh REPO REPO_ID NAME [BRANCH...]
#
# REPO is owner/name, REPO_ID its numeric id. With BRANCH arguments, only an
# artifact from a run on one of those branches counts. Writes "found=" and
# "run-id=" to $GITHUB_OUTPUT, or to stdout when that is not set. Any API
# error counts as "not found", with a warning: it never fails.
# Needs gh, logged in (GH_TOKEN).
set -uo pipefail

repo="${1:?usage: find_artifact.sh REPO REPO_ID NAME [BRANCH...]}"
repo_id="${2:?missing REPO_ID}"
name="${3:?missing NAME}"
shift 3
allowed_branches=("$@")

output_file="${GITHUB_OUTPUT:-/dev/stdout}"

# One tab-separated line per live artifact. The API lists newest first;
# 100 is plenty for one exact name.
fields='.artifacts[] | select(.expired == false)
        | [.name, .created_at, .workflow_run.id, .workflow_run.head_repository_id, .workflow_run.head_branch]
        | @tsv'
if ! listing=$(gh api -X GET "repos/${repo}/actions/artifacts" \
                   -f name="${name}" -f per_page=100 --jq "${fields}"); then
    echo "::warning::Could not list the artifacts named ${name}; going on without one."
    printf 'found=false\nrun-id=\n' >> "${output_file}"
    exit 0
fi

# Whether a branch is one of the allowed ones (any, when none are given).
branch_allowed() {
    local branch="$1"
    local allowed
    if [ "${#allowed_branches[@]}" -eq 0 ]; then
        return 0
    fi
    for allowed in "${allowed_branches[@]}"; do
        if [ "${branch}" = "${allowed}" ]; then
            return 0
        fi
    done
    return 1
}

best_created=""
best_run_id=""
while IFS=$'\t' read -r artifact_name created run_id head_repo_id head_branch; do
    head_branch="${head_branch%$'\r'}"
    if [ "${artifact_name}" != "${name}" ]; then
        continue
    fi
    # Only runs of this repository's own branches: a fork's run can upload
    # an artifact of any name.
    if [ "${head_repo_id}" != "${repo_id}" ]; then
        continue
    fi
    if ! branch_allowed "${head_branch}"; then
        continue
    fi
    # ISO 8601 times in UTC sort as text.
    if [[ "${created}" > "${best_created}" ]]; then
        best_created="${created}"
        best_run_id="${run_id}"
    fi
done <<< "${listing}"

if [ -z "${best_run_id}" ]; then
    echo "No artifact named ${name} to reuse."
    printf 'found=false\nrun-id=\n' >> "${output_file}"
    exit 0
fi

echo "Artifact ${name}: run ${best_run_id} (made ${best_created})."
printf 'found=true\nrun-id=%s\n' "${best_run_id}" >> "${output_file}"
