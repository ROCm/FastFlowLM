#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Installs a built MSI on a clean Windows machine, checks what it set up,
runs flm, uninstalls it and checks it is gone: the MSI smoke test.

    msi_smoke.py --msi <flm-setup.msi, or the directory holding it> [--logs <dir>]

Build and Test's msi-smoke job runs it on a GitHub-hosted Windows runner
(an elevated session with no FastFlowLM) for every MSI the run builds, so
an installer that does not install, misses a file, breaks PATH or the
environment, or ships an flm.exe that does not start fails the run without
an NPU runner. The install tests (install-win-msi, weekly) run the NPU
suites on an installed MSI; this needs no NPU: flm version loads no engine
or runtime library (xrt_coreutil.dll and the engines are delay-loaded).

Checks, from src/wix/flm.wxs:
  install    msiexec /i /qn exits 0 (or 3010, reboot required)
  files      <ProgramFiles>\\flm holds REQUIRED_FILES, at least one DLL
             and at least one file under xclbins\\
  PATH       the machine PATH (HKLM ... Session Manager\\Environment) holds
             the install folder exactly once
  env        FLM_SERVE_PORT is 52625 in the machine environment and
             FLM_MODEL_PATH is set in the installing user's (HKCU), not
             the machine's
  flm        <install>\\flm.exe version exits 0 and prints "FLM v<version>"
  uninstall  msiexec /x /qn exits 0 (or 3010), and afterwards flm.exe, the
             PATH entry and both variables are gone

msiexec /i and /x are retried (MSIEXEC_TRIES, MSIEXEC_WAIT seconds apart)
while another installation holds the Windows Installer (1618): a
hosted image can still be running one of its own. If it never frees up,
the error says so, as a runner problem rather than an installer defect.

Exit status 1 when a check fails (each one is printed as an ::error::), 2
when the machine is not clean to begin with. The uninstall runs whenever
the install did. msiexec's verbose logs go to --logs (msi-install.log,
msi-uninstall.log), for the job to upload.

Standard library only; its tests are test_msi_smoke.py, against a fake
machine (the registry and msiexec exist only on Windows).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# Installed beside flm.exe by every MSI (src/wix/get_files.bat stages them).
REQUIRED_FILES = ("flm.exe", "model_list.json", "model_info.json",
                  "LICENSE_RUNTIME.txt", "LICENSE_BINARY.txt", "THIRD_PARTY_NOTICES.txt")
MACHINE_ENV = r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"
USER_ENV = "Environment"
SERVE_PORT = "52625"
# msiexec: success, and success with a reboot required.
MSIEXEC_OK = (0, 3010)
# msiexec: another installation is in progress (ERROR_INSTALL_ALREADY_RUNNING),
# retried. (Installer message 1500 says the same in the log, but msiexec
# exits with 1618 for it.)
MSIEXEC_BUSY = (1618,)
MSIEXEC_TRIES = 3
MSIEXEC_WAIT = 30
VERSION_LINE = re.compile(r"^FLM v\S+", re.MULTILINE)
FLM_TIMEOUT = 120


@dataclass
class State:
    """What the MSI leaves on the machine."""
    present: dict = field(default_factory=dict)  # REQUIRED_FILES name -> exists
    dlls: int = 0
    xclbins: int = 0
    machine_path: str = ""
    serve_port: Optional[str] = None             # machine FLM_SERVE_PORT
    model_path: Optional[str] = None             # user (HKCU) FLM_MODEL_PATH
    machine_model_path: Optional[str] = None     # machine FLM_MODEL_PATH


def norm(path: str) -> str:
    return os.path.expandvars(path.strip().strip('"')).rstrip("\\/").replace("/", "\\").casefold()


def path_count(path_value: str, folder: str) -> int:
    """How many entries of a PATH value name folder."""
    target = norm(folder)
    return sum(1 for entry in path_value.split(";") if entry.strip() and norm(entry) == target)


def installed_problems(state: State, folder: str) -> list[str]:
    out = [f"{folder}\\{name} is missing" for name in REQUIRED_FILES if not state.present.get(name)]
    if state.dlls < 1:
        out.append(f"no DLL in {folder}")
    if state.xclbins < 1:
        out.append(f"no file under {folder}\\xclbins")
    n = path_count(state.machine_path, folder)
    if n != 1:
        out.append(f"the machine PATH names {folder} {n} times, not once")
    if state.serve_port != SERVE_PORT:
        out.append(f"machine FLM_SERVE_PORT is {state.serve_port!r}, not {SERVE_PORT!r}")
    if not state.model_path:
        out.append("FLM_MODEL_PATH is not set in the installing user's environment (HKCU)")
    if state.machine_model_path is not None:
        out.append(f"FLM_MODEL_PATH is set machine-wide ({state.machine_model_path!r}); "
                   "flm.wxs sets it per user (HKCU)")
    return out


def removed_problems(state: State, folder: str) -> list[str]:
    out = []
    if state.present.get("flm.exe"):
        out.append(f"{folder}\\flm.exe is still there")
    n = path_count(state.machine_path, folder)
    if n:
        out.append(f"the machine PATH still names {folder} ({n} times)")
    if state.serve_port is not None:
        out.append(f"machine FLM_SERVE_PORT is still set ({state.serve_port!r})")
    if state.model_path is not None:
        out.append(f"the user's FLM_MODEL_PATH is still set ({state.model_path!r})")
    return out


def version_problems(code: Optional[int], output: str) -> list[str]:
    if code is None:
        return [f"flm version did not finish within {FLM_TIMEOUT} s"]
    out = []
    if code != 0:
        out.append(f"flm version exited with {code} (0x{code & 0xFFFFFFFF:08X})")
    if not VERSION_LINE.search(output):
        out.append(f"flm version printed no \"FLM v<version>\" line: {output.strip()[:300]!r}")
    return out


class Machine:
    """The real one: msiexec, the files, the registry and flm.exe."""

    def __init__(self, folder: str):
        self.folder = folder

    def msiexec(self, action: str, msi: str, log: str) -> int:
        cmd = ["msiexec.exe", action, msi, "/qn", "/norestart", "/l*v", log]
        print("+ " + " ".join(cmd), flush=True)
        return subprocess.run(cmd, check=False).returncode

    def state(self) -> State:
        import winreg  # Windows only

        def value(root, key: str, name: str) -> Optional[str]:
            try:
                with winreg.OpenKey(root, key) as k:
                    return str(winreg.QueryValueEx(k, name)[0])
            except OSError:
                return None

        folder = Path(self.folder)
        xclbins = folder / "xclbins"
        return State(
            present={name: (folder / name).is_file() for name in REQUIRED_FILES},
            dlls=len(list(folder.glob("*.dll"))) if folder.is_dir() else 0,
            xclbins=sum(1 for p in xclbins.rglob("*") if p.is_file()) if xclbins.is_dir() else 0,
            machine_path=value(winreg.HKEY_LOCAL_MACHINE, MACHINE_ENV, "Path") or "",
            serve_port=value(winreg.HKEY_LOCAL_MACHINE, MACHINE_ENV, "FLM_SERVE_PORT"),
            model_path=value(winreg.HKEY_CURRENT_USER, USER_ENV, "FLM_MODEL_PATH"),
            machine_model_path=value(winreg.HKEY_LOCAL_MACHINE, MACHINE_ENV, "FLM_MODEL_PATH"))

    def flm_version(self) -> tuple[Optional[int], str]:
        cmd = [str(Path(self.folder) / "flm.exe"), "version"]
        print("+ " + " ".join(cmd), flush=True)
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=FLM_TIMEOUT, check=False,
                                 stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return None, ""
        except OSError as e:
            return -1, str(e)
        out = (res.stdout + res.stderr).decode("utf-8", errors="replace")
        print(out.rstrip(), flush=True)
        return res.returncode, out


def log_tail(log: Path, lines: int = 40) -> str:
    """The end of an msiexec log (UTF-16 with a BOM, or ANSI)."""
    try:
        raw = log.read_bytes()
    except OSError:
        return ""
    text = raw.decode("utf-16", errors="replace") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") \
        else raw.decode("utf-8", errors="replace")
    return "\n".join(text.splitlines()[-lines:])


def msiexec(machine, action: str, msi: str, log: str, sleep=time.sleep) -> int:
    """machine.msiexec, retried while the Windows Installer is busy."""
    for attempt in range(1, MSIEXEC_TRIES + 1):
        code = machine.msiexec(action, msi, log)
        if code not in MSIEXEC_BUSY or attempt == MSIEXEC_TRIES:
            return code
        print(f"msiexec {action} exited with {code} (another installation is in progress); "
              f"retrying in {MSIEXEC_WAIT} s ({attempt}/{MSIEXEC_TRIES})", flush=True)
        sleep(MSIEXEC_WAIT)
    return code


def failed(action: str, code: int, log: str) -> str:
    if code in MSIEXEC_BUSY:
        return (f"msiexec {action} exited with {code} {MSIEXEC_TRIES} times: another installation kept "
                f"the Windows Installer busy on this runner (a runner problem, not the MSI; re-run the job)")
    return f"msiexec {action} exited with {code}; see {log}"


def smoke(machine, msi: str, logs: Path, sleep=time.sleep) -> int:
    folder = machine.folder
    before = machine.state()
    dirty = removed_problems(before, folder)
    if dirty:
        for p in dirty:
            print(f"::error::not a clean machine: {p}")
        return 2

    problems: list[str] = []
    install_log = logs / "msi-install.log"
    code = msiexec(machine, "/i", msi, str(install_log), sleep)
    if code not in MSIEXEC_OK:
        print(log_tail(install_log))
        print(f"::error::{failed('/i', code, 'msi-install.log')}")
        return 1
    print(f"install: msiexec /i exited with {code}")
    try:
        found = installed_problems(machine.state(), folder)
        print("installed files, PATH and environment: " + ("ok" if not found else f"{len(found)} problem(s)"))
        problems += found
        found = version_problems(*machine.flm_version())
        print("flm version: " + ("ok" if not found else "failed"))
        problems += found
    finally:
        uninstall_log = logs / "msi-uninstall.log"
        code = msiexec(machine, "/x", msi, str(uninstall_log), sleep)
        if code not in MSIEXEC_OK:
            print(log_tail(uninstall_log))
            problems.append(failed("/x", code, "msi-uninstall.log"))
        else:
            print(f"uninstall: msiexec /x exited with {code}")
            found = removed_problems(machine.state(), folder)
            print("removed: " + ("ok" if not found else f"{len(found)} problem(s)"))
            problems += found
    for p in problems:
        print(f"::error::{p}")
    print("MSI smoke test: " + ("passed" if not problems else f"failed ({len(problems)} problem(s))"))
    return 1 if problems else 0


def find_msi(path: Path) -> Optional[Path]:
    if path.is_file():
        return path
    found = sorted(path.glob("*.msi")) if path.is_dir() else []
    return found[0] if len(found) == 1 else None


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--msi", type=Path, required=True,
                        help="The MSI, or a directory holding exactly one")
    parser.add_argument("--logs", type=Path, default=Path("."), help="Where msiexec writes its logs")
    args = parser.parse_args(argv)

    msi = find_msi(args.msi)
    if msi is None:
        print(f"::error::no single .msi at {args.msi}")
        return 2
    args.logs.mkdir(parents=True, exist_ok=True)
    # The 64-bit Program Files (ProgramFiles64Folder in flm.wxs), whatever
    # this Python's bitness.
    program_files = os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles") or r"C:\Program Files"
    folder = str(Path(program_files) / "flm")
    return smoke(Machine(folder), str(msi.resolve()), args.logs.resolve())


if __name__ == "__main__":
    sys.exit(main())
