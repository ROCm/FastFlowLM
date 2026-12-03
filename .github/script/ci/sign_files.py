#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Sign Windows binaries in place through the signing workflow.

    sign_files.py --kind dll --path <dir>  [signing options]   (every .dll and .exe)
    sign_files.py --kind msi --path <file> [signing options]

The signing workflow lives on a separate GitHub server that a public runner
cannot reach, so this runs on the self-hosted signing runner, which can reach
both that server and the shared staging directory the workflow reads from.

For each call: copy the files into a fresh folder under --staging-root, start
the signing workflow on that folder (its input_to_ci input), wait for the run,
take the signed files from "<folder>-signed", check each now carries an
Authenticode signature, and copy them over the originals. The third-party
DLLs in SKIPPED_THIRD_PARTY, which the signing service does not sign, come back
unchanged and are kept as they were (see take_signed). Both staging folders
are removed afterwards.

The signing server is internal and this repository's logs are public, so the
server's host is masked in the log before anything is printed, and a signing
run is named by its number, not its URL.

The run is found by its title, so the signing workflow must put input_to_ci in
its run-name, e.g. "run-name: Signing ${{ inputs.input_to_ci }}".

The token is read from SIGNING_TOKEN. Standard library only. Used by the
sign-dlls and sign-msi actions; its tests are test_sign_files.py.
"""

from __future__ import annotations

import argparse
import datetime as dt
import filecmp
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import NoReturn, Optional

POLL_SECONDS = 30
# How long a dispatched run may take to show up in the runs list.
FIND_RUN_SECONDS = 300

OLE_MAGIC = bytes.fromhex("d0cf11e0a1b11ae1")
MSI_SIGNATURE_STREAM = "\x05DigitalSignature".encode("utf-16-le")
PE_HEADER_PROBE = 4096
# What --kind dll signs: the DLLs and the executables beside them (flm.exe).
PE_SUFFIXES = {".dll", ".exe"}
# The open-source DLLs FastFlowLM ships (THIRD_PARTY_NOTICES.txt) that the
# signing service leaves unsigned: they are not AMD's to sign. Only these may
# come back unsigned; any other file, AMD-built ones above all, must be signed.
# A new third-party DLL in the packages goes here, once the signing service is
# known to skip it. The Microsoft runtime DLLs come signed already.
SKIPPED_THIRD_PARTY = frozenset({
    "abseil_dll.dll",
    "libcurl.dll",
    "libprotobuf.dll",
    "libprotobuf-lite.dll",
    "libprotoc.dll",
    "pkgconf-7.dll",
    "zlib1.dll",
})


def fail(message: str) -> NoReturn:
    print(f"sign_files: error: {message}", file=sys.stderr)
    sys.exit(1)


def mask_host(api_url: str) -> None:
    """Have the Actions log mask the signing server's host from here on.

    GitHub masks only the exact secret values, and the API URL secret is not
    a substring of the run URLs or error messages that carry the host."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    parts = urllib.parse.urlsplit(api_url)
    for value in {parts.netloc, parts.hostname or ""}:
        if value:
            print(f"::add-mask::{value}", flush=True)


def pe_is_signed(path: Path) -> bool:
    """True when the PE file's certificate table (data directory 4) is non-empty."""
    with path.open("rb") as f:
        head = f.read(PE_HEADER_PROBE)
    if head[:2] != b"MZ" or len(head) < 0x40:
        raise ValueError(f"{path} is not a PE file")
    pe = int.from_bytes(head[0x3C:0x40], "little")
    if head[pe:pe + 4] != b"PE\0\0":
        raise ValueError(f"{path} has no PE header")
    optional = pe + 24
    magic = int.from_bytes(head[optional:optional + 2], "little")
    if magic == 0x10B:
        count_at, dirs_at = optional + 92, optional + 96
    elif magic == 0x20B:
        count_at, dirs_at = optional + 108, optional + 112
    else:
        raise ValueError(f"{path} has an unknown optional header magic {magic:#x}")
    if int.from_bytes(head[count_at:count_at + 4], "little") < 5:
        return False
    entry = dirs_at + 4 * 8
    return int.from_bytes(head[entry + 4:entry + 8], "little") > 0


def msi_is_signed(path: Path) -> bool:
    """True when the MSI (an OLE compound file) has a DigitalSignature stream."""
    overlap = len(MSI_SIGNATURE_STREAM) - 1
    with path.open("rb") as f:
        if f.read(len(OLE_MAGIC)) != OLE_MAGIC:
            raise ValueError(f"{path} is not an MSI (OLE) file")
        tail = b""
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                return False
            if MSI_SIGNATURE_STREAM in tail + chunk:
                return True
            tail = chunk[-overlap:]


def collect(kind: str, path: Path) -> list[Path]:
    """The files to sign. Fails on nothing to sign or on two files of one name."""
    if kind == "msi":
        if not path.is_file() or path.suffix.lower() != ".msi":
            fail(f"{path} is not an .msi file")
        return [path]
    if not path.is_dir():
        fail(f"{path} is not a directory")
    files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in PE_SUFFIXES)
    if not files:
        fail(f"no .dll or .exe files under {path}")
    # The signing workflow takes a flat folder, so the names must be unique.
    seen: dict[str, Path] = {}
    for f in files:
        other = seen.setdefault(f.name.lower(), f)
        if other is not f:
            fail(f"two files named {f.name}: {other} and {f}")
    return files


class Api:
    def __init__(self, url: str, repository: str, workflow: str, token: str):
        self.base = f"{url.rstrip('/')}/repos/{repository}/actions"
        self.workflow = urllib.parse.quote(workflow, safe="")
        self.token = token

    def call(self, method: str, path: str, body: Optional[dict] = None) -> dict:
        request = urllib.request.Request(
            f"{self.base}/{path}",
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
        except urllib.error.HTTPError as e:
            fail(f"{method} {path}: HTTP {e.code}: {e.read().decode(errors='replace')[:500]}")
        except urllib.error.URLError as e:
            fail(f"{method} {path}: {e.reason}")
        return json.loads(data) if data else {}

    def dispatch(self, ref: str, folder: str) -> None:
        self.call("POST", f"workflows/{self.workflow}/dispatches",
                  {"ref": ref, "inputs": {"input_to_ci": folder}})

    def find_run(self, folder: str, since: dt.datetime) -> dict:
        created = since.strftime("%Y-%m-%dT%H:%M:%SZ")
        query = urllib.parse.urlencode(
            {"event": "workflow_dispatch", "created": f">={created}", "per_page": 50})
        deadline = time.monotonic() + FIND_RUN_SECONDS
        while time.monotonic() < deadline:
            runs = self.call("GET", f"workflows/{self.workflow}/runs?{query}").get("workflow_runs", [])
            for run in runs:
                if folder in (run.get("display_title") or ""):
                    return run
            time.sleep(10)
        fail(f"no signing run titled with {folder} appeared within {FIND_RUN_SECONDS}s; "
             "does the signing workflow put input_to_ci in its run-name?")

    def wait(self, run: dict, timeout: int) -> None:
        deadline = time.monotonic() + timeout
        while run.get("status") != "completed":
            if time.monotonic() > deadline:
                fail(f"signing run {run.get('id')} did not finish within {timeout}s")
            time.sleep(POLL_SECONDS)
            run = self.call("GET", f"runs/{run['id']}")
        if run.get("conclusion") != "success":
            fail(f"signing run {run.get('id')} ended with '{run.get('conclusion')}'")
        print(f"sign_files: signing run {run.get('id')} succeeded")


def take_signed(files: list[Path], signed: Path, kind: str) -> None:
    """Check the signed files, then copy them over the originals.

    The signing service leaves the open-source DLLs on its exclude list as they
    were. For --kind dll, a file named in SKIPPED_THIRD_PARTY that comes back
    unsigned and byte-identical to what was sent counts as skipped and is kept
    as it is. Any other file that comes back unsigned fails, so an AMD-built
    file can never ship unsigned. At least one file must come back signed, and
    an MSI must always be signed."""
    check = msi_is_signed if kind == "msi" else pe_is_signed
    skipped = []
    for f in files:
        result = signed / f.name
        if not result.is_file():
            fail(f"the signing run did not return {f.name} (looked in {signed})")
        if check(result):
            continue
        if kind == "dll" and f.name.lower() in SKIPPED_THIRD_PARTY:
            if filecmp.cmp(f, result, shallow=False):
                skipped.append(f)
                continue
            fail(f"{f.name} came back changed but without a signature")
        if kind == "dll" and filecmp.cmp(f, result, shallow=False):
            fail(f"{f.name} came back unsigned and unchanged: the signing service skipped it. "
                 "If it is a third-party DLL the service should skip, add it to SKIPPED_THIRD_PARTY")
        fail(f"{f.name} came back without a signature")
    if len(skipped) == len(files):
        fail("the signing run signed none of the files")
    # Only overwrite once every file checked out, so a failure leaves the inputs whole.
    for f in files:
        if f in skipped:
            print(f"::warning::sign_files: {f.name} not signed: the signing service skips it (third-party)")
            continue
        shutil.copyfile(signed / f.name, f)
        print(f"sign_files: signed {f}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kind", choices=["dll", "msi"], required=True)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--api-url", required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--timeout-minutes", type=int, default=60)
    args = parser.parse_args(argv)

    mask_host(args.api_url)
    token = os.environ.get("SIGNING_TOKEN")
    if not token:
        fail("SIGNING_TOKEN is not set")

    files = collect(args.kind, args.path.resolve())
    run_tag = f"{os.environ.get('GITHUB_RUN_ID', 'local')}-{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}"
    staging = args.staging_root / f"fastflowlm-{run_tag}-{args.kind}-{uuid.uuid4().hex[:8]}"
    signed = Path(f"{staging}-signed")

    try:
        staging.mkdir(parents=True)
        for f in files:
            shutil.copy2(f, staging / f.name)
        print(f"sign_files: staged {len(files)} file(s) in {staging}")

        api = Api(args.api_url, args.repository, args.workflow, token)
        # Allow for clock skew between this runner and the server.
        since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=2)
        api.dispatch(args.ref, str(staging))
        run = api.find_run(str(staging), since)
        print(f"sign_files: waiting on signing run {run.get('id')}")
        api.wait(run, args.timeout_minutes * 60)
        take_signed(files, signed, args.kind)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(signed, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
