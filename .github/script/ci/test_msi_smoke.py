# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for msi_smoke.py, against a fake machine: python3 -m unittest test_msi_smoke
(from .github/script/ci)."""

from __future__ import annotations

import contextlib
import io
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import msi_smoke  # noqa: E402
from msi_smoke import State  # noqa: E402

FOLDER = r"C:\Program Files\flm"
BASE_PATH = r"C:\Windows\system32;C:\Windows;C:\Program Files\Git\cmd"
WORKFLOW = HERE.parents[1] / "workflows" / "build-and-test.yml"


def installed(**over) -> State:
    st = State(present={name: True for name in msi_smoke.REQUIRED_FILES}, dlls=12, xclbins=40,
               machine_path=BASE_PATH + ";" + FOLDER + "\\", serve_port="52625",
               model_path=r"%USERPROFILE%\.flm")
    for k, v in over.items():
        setattr(st, k, v)
    return st


def clean() -> State:
    return State(present={name: False for name in msi_smoke.REQUIRED_FILES}, machine_path=BASE_PATH)


class FakeMachine:
    """States before install, after install and after uninstall, in order."""

    def __init__(self, states, install=0, uninstall=0, version=(0, "FLM v0.9.40\n")):
        self.folder = FOLDER
        self.states = list(states)
        self.codes = {"/i": install, "/x": uninstall}
        self.version = version
        self.calls = []
        self.sleeps = []

    def msiexec(self, action, msi, log):
        self.calls.append(action)
        code = self.codes[action]
        # A list: one exit code per call, the last one repeated.
        if isinstance(code, list):
            return code.pop(0) if len(code) > 1 else code[0]
        return code

    def state(self):
        return self.states.pop(0)

    def flm_version(self):
        self.calls.append("version")
        return self.version


def run(machine) -> tuple[int, str]:
    buf = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(buf):
        code = msi_smoke.smoke(machine, r"C:\pkg\flm-setup.msi", Path(tmp), sleep=machine.sleeps.append)
    return code, buf.getvalue()


class Checks(unittest.TestCase):
    def test_path_count_normalises(self):
        self.assertEqual(msi_smoke.path_count(r'c:\program files\FLM\;"C:\Program Files\flm"', FOLDER), 2)
        self.assertEqual(msi_smoke.path_count(BASE_PATH, FOLDER), 0)
        self.assertEqual(msi_smoke.path_count(r"C:\Program Files\flm\bin;;", FOLDER), 0)

    def test_a_good_install(self):
        self.assertEqual(msi_smoke.installed_problems(installed(), FOLDER), [])

    def test_install_problems(self):
        cases = {
            "flm.exe is missing": dict(present={**installed().present, "flm.exe": False}),
            "no DLL": dict(dlls=0),
            "xclbins": dict(xclbins=0),
            "2 times, not once": dict(machine_path=f"{BASE_PATH};{FOLDER};{FOLDER}\\"),
            "0 times, not once": dict(machine_path=BASE_PATH),
            "FLM_SERVE_PORT": dict(serve_port=None),
            "installing user's environment": dict(model_path=None),
            "machine-wide": dict(machine_model_path=r"C:\Windows\system32\config\systemprofile\.flm"),
        }
        for want, over in cases.items():
            with self.subTest(want=want):
                problems = msi_smoke.installed_problems(installed(**over), FOLDER)
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(want, problems[0])

    def test_removed(self):
        self.assertEqual(msi_smoke.removed_problems(clean(), FOLDER), [])
        self.assertEqual(len(msi_smoke.removed_problems(installed(), FOLDER)), 4)

    def test_version(self):
        self.assertEqual(msi_smoke.version_problems(0, "FLM v0.9.40\n"), [])
        self.assertEqual(msi_smoke.version_problems(0, "FLM v0.9.40 (text-only build: no audio)\n"), [])
        self.assertIn("0xC0000135", msi_smoke.version_problems(-1073741515, "")[0])  # a DLL not found
        self.assertIn("no \"FLM v", msi_smoke.version_problems(0, "usage: flm ...")[0])
        self.assertIn("did not finish", msi_smoke.version_problems(None, "")[0])


class Smoke(unittest.TestCase):
    def test_passes(self):
        m = FakeMachine([clean(), installed(), clean()])
        code, out = run(m)
        self.assertEqual(code, 0, out)
        self.assertEqual(m.calls, ["/i", "version", "/x"])
        self.assertIn("MSI smoke test: passed", out)
        self.assertNotIn("::error::", out)

    def test_reboot_required_is_success(self):
        code, out = run(FakeMachine([clean(), installed(), clean()], install=3010, uninstall=3010))
        self.assertEqual(code, 0, out)

    def test_dirty_machine_installs_nothing(self):
        m = FakeMachine([installed()])
        code, out = run(m)
        self.assertEqual((code, m.calls), (2, []))
        self.assertIn("not a clean machine", out)

    def test_failed_install_stops(self):
        m = FakeMachine([clean()], install=1603)
        code, out = run(m)
        self.assertEqual((code, m.calls), (1, ["/i"]))
        self.assertIn("msiexec /i exited with 1603", out)

    def test_flm_failure_still_uninstalls(self):
        m = FakeMachine([clean(), installed(), clean()], version=(-1073741515, ""))
        code, out = run(m)
        self.assertEqual((code, m.calls), (1, ["/i", "version", "/x"]))
        self.assertEqual(len(re.findall("::error::", out)), 2)

    def test_leftovers_after_uninstall_fail(self):
        code, out = run(FakeMachine([clean(), installed(), installed(present={})]))
        self.assertEqual(code, 1)
        self.assertIn("still names", out)
        self.assertNotIn("flm.exe is still there", out)

    def test_failed_uninstall_fails(self):
        code, out = run(FakeMachine([clean(), installed()], uninstall=1603))
        self.assertEqual(code, 1)
        self.assertIn("msiexec /x exited with 1603", out)

    def test_busy_installer_is_retried(self):
        m = FakeMachine([clean(), installed(), clean()], install=[1618, 0], uninstall=[1618, 1618, 0])
        code, out = run(m)
        self.assertEqual(code, 0, out)
        self.assertEqual(m.calls, ["/i", "/i", "version", "/x", "/x", "/x"])
        self.assertEqual(m.sleeps, [msi_smoke.MSIEXEC_WAIT] * 3)
        self.assertNotIn("::error::", out)

    def test_installer_busy_throughout_is_a_runner_problem(self):
        m = FakeMachine([clean()], install=[1618])
        code, out = run(m)
        self.assertEqual((code, m.calls), (1, ["/i"] * msi_smoke.MSIEXEC_TRIES))
        self.assertEqual(len(m.sleeps), msi_smoke.MSIEXEC_TRIES - 1)
        self.assertIn("a runner problem, not the MSI", out)

    def test_other_failures_are_not_retried(self):
        m = FakeMachine([clean()], install=[1603, 0])
        code, out = run(m)
        self.assertEqual((code, m.calls, m.sleeps), (1, ["/i"], []))

    def test_install_problems_are_reported(self):
        code, out = run(FakeMachine([clean(), installed(serve_port="1"), clean()]))
        self.assertEqual(code, 1)
        self.assertIn("::error::machine FLM_SERVE_PORT is '1'", out)


class FindMsi(unittest.TestCase):
    def test_find(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.assertIsNone(msi_smoke.find_msi(d))
            (d / "flm-setup.msi").write_bytes(b"")
            self.assertEqual(msi_smoke.find_msi(d), d / "flm-setup.msi")
            self.assertEqual(msi_smoke.find_msi(d / "flm-setup.msi"), d / "flm-setup.msi")
            (d / "other.msi").write_bytes(b"")
            self.assertIsNone(msi_smoke.find_msi(d))


class Wxs(unittest.TestCase):
    """The checks follow src/wix/flm.wxs."""

    def test_environment_entries(self):
        wxs = (HERE.parents[2] / "src" / "wix" / "flm.wxs").read_text(encoding="utf-8")
        self.assertRegex(wxs, r'<Environment Id="Env_Path" Name="PATH" Value="\[INSTALLFOLDER\]"[^>]*System="yes"')
        self.assertRegex(wxs, r'<Environment Id="Env_ModelPath" Name="FLM_MODEL_PATH"[^>]*System="no"')
        self.assertRegex(wxs, rf'<Environment Id="Env_ServePort" Name="FLM_SERVE_PORT" '
                              rf'Value="{msi_smoke.SERVE_PORT}"[^>]*System="yes"')
        self.assertRegex(wxs, r'<StandardDirectory Id="ProgramFiles64Folder">\s*<Directory Id="INSTALLFOLDER" Name="flm">')

    def test_required_files_are_staged(self):
        bat = (HERE.parents[2] / "src" / "wix" / "get_files.bat").read_text(encoding="utf-8")
        for name in msi_smoke.REQUIRED_FILES:
            self.assertIn(f'"package\\{name}"', bat, name)


class Workflow(unittest.TestCase):
    def test_job(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        m = re.search(r"^  msi-smoke:\n(.*?)(?=^  [\w-]+:\n)", text, re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(m)
        job = m.group(1)
        self.assertIn("python .github/script/ci/msi_smoke.py", job)
        self.assertIn("needs.msi-win-xrt.result == 'success'", job)
        self.assertIn("runs-on: windows-2025", job)
        # It counts in the verdict, so a pull request fails on it.
        self.assertIn("${{ needs.msi-smoke.result }}", text)
        self.assertRegex(text, r"\n      - msi-smoke\n")

    def test_the_msi_is_a_call_of_its_own(self):
        """build-win-xrt builds no MSI, so Test Windows XRT and Test Windows
        HIPEP, which need build-win-xrt, do not wait for it; msi-win-xrt
        packages the same flm.exe after it (win-build.yml msi-only), and the
        MSI's readers and the XRT verdict take it from there."""
        text = WORKFLOW.read_text(encoding="utf-8").replace("\r\n", "\n")

        def block(name):
            m = re.search(rf"^  {name}:\n(.*?)(?=^  [\w-]+:\n)", text, re.MULTILINE | re.DOTALL)
            self.assertIsNotNone(m, name)
            return m.group(1)

        self.assertIn("      msi: false\n", block("build-win-xrt"))
        msi = block("msi-win-xrt")
        self.assertIn("needs: [changes, devkit-stage, build-win-xrt]", msi)
        self.assertIn("needs.build-win-xrt.result == 'success' && needs.changes.outputs.run == 'true'", msi)
        self.assertIn("uses: ./.github/workflows/win-build.yml", msi)
        self.assertIn("      msi-only: true\n", msi)
        self.assertIn("devkit-stage: ${{ needs.devkit-stage.outputs.staged == 'true' }}", msi)
        for name in ("msi-smoke", "install-win-msi"):
            self.assertIn("msi-win-xrt", re.search(r"needs: \[(.*?)\]", block(name)).group(1), name)
        for name in ("test-win-xrt", "test-win-hipep", "build-win-extension-xrt"):
            self.assertNotIn("msi-win-xrt", block(name), name)
        self.assertIn("${{ needs.build-win-xrt.result }} ${{ needs.msi-win-xrt.result }}", text)
        self.assertRegex(text, r"\n      - msi-win-xrt\n")
        # win-build.yml: msi-only skips the build and leaves the msi job,
        # which runs without it (!cancelled()) on the earlier call's zip.
        build = (WORKFLOW.parent / "win-build.yml").read_text(encoding="utf-8").replace("\r\n", "\n")
        self.assertIn("      msi-only:\n", build)
        self.assertRegex(build, r"  build:\n    name: build \(\$\{\{ matrix.variant \}\}\)\n    needs: plan\n"
                                r"    if: \$\{\{ !inputs.msi-only \}\}\n")
        self.assertIn("    if: ${{ !cancelled() && needs.plan.outputs.msi == 'true' }}", build)


if __name__ == "__main__":
    unittest.main()
