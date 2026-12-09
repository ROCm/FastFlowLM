"""Run with `python test_pull_dry_run_cli.py <built flm executable>`; uses only loopback."""
import functools
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading


def check_preview(exe, root):
    requests = []

    class Handler(SimpleHTTPRequestHandler):
        def log_request(self, *args):
            requests.append((self.command, self.path.split("?")[0]))

    files = {"config.json": b'{"flm_version":"1.0.0"}', "weight.bin": b"weights"}
    source = root / "resolve"
    source.mkdir()
    for name, data in files.items():
        (source / name).write_bytes(data)
    handler = functools.partial(Handler, directory=str(root))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            entry = {"name": "tiny", "url": f"http://127.0.0.1:{server.server_port}/resolve",
                     "details": {"family": "qwen3"}, "flm_min_version": "1.0.0", "files": list(files),
                     "file_records": [{"path": n, "size": len(b), "sha256": hashlib.sha256(b).hexdigest()}
                                      for n, b in files.items()]}
            catalog = root / "model_list.json"
            catalog.write_text(json.dumps({"model_path": "models", "models": {"tiny": {"1b": entry}}}))
            store = root / "store"
            env = {**os.environ, "FLM_CONFIG_PATH": str(catalog), "FLM_MODEL_PATH": str(store),
                   "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}
            args = [str(exe), "pull", "tiny"]

            def preview():
                return subprocess.check_output([*args, "--dry-run"], env=env, cwd=root, text=True, timeout=30)

            for invalid in (["pull", "--dry-run"], ["list", "--dry-run"]):
                failed = subprocess.run([str(exe), *invalid], env=env, cwd=root, capture_output=True, text=True, timeout=30)
                assert failed.returncode != 0 and "Total download:" not in failed.stdout
            assert f"Total download: {sum(map(len, files.values()))} B" in preview()
            assert not store.exists() and not requests
            installed = store / "models/tiny"
            installed.mkdir(parents=True)
            (installed / "config.json").write_bytes(files["config.json"])
            plan = preview()
            assert "reuse config.json" in plan and "download weight.bin (7 B)" in plan
            assert "Total download: 7 B" in plan and not requests
            subprocess.run(args, env=env, cwd=root, check=True, timeout=30)
            assert requests == [("GET", "/resolve/weight.bin")]
            assert (installed / "weight.bin").read_bytes() == files["weight.bin"]
            assert "Total download: 0 B" in preview() and len(requests) == 1
        finally:
            server.shutdown()


def check_json_output(exe, root):
    """`--json` output stays one JSON document when FLM_CONFIG_PATH is set and stderr is merged into stdout."""
    catalog = root / "model_list.json"
    catalog.write_bytes((Path(__file__).resolve().parents[2] / "model_list.json").read_bytes())
    env = {**os.environ, "FLM_CONFIG_PATH": str(catalog), "FLM_MODEL_PATH": str(root / "store")}

    def without_loader_noise(text):
        # A host whose libcurl lacks symbol versions makes ld.so warn before main(); that is not FLM output.
        return "".join(l for l in text.splitlines(True) if "no version information available" not in l)

    listed = subprocess.run([str(exe), "list", "--json"], env=env, cwd=root, capture_output=True, text=True, timeout=30)
    assert listed.returncode == 0 and without_loader_noise(listed.stderr) == "", listed.stderr
    json.loads(listed.stdout)
    for command in (["list", "--json"], ["validate", "--json"]):
        merged = subprocess.run([str(exe), *command], env=env, cwd=root, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, timeout=60)
        json.loads(without_loader_noise(merged.stdout))


if __name__ == "__main__":
    exe = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        check_preview(exe, Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        check_json_output(exe, Path(tmp))
