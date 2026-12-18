# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Windows XDNA2 FLM setup. Checks are offline; downloads are missing-only."""
from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import locale
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile


MIN_VERSION = (1, 0, 14)
URL = "https://github.com/ROCm/FastFlowLM/releases/download/v1.0.14/fastflowlm_1.0.14_windows_amd64.zip"
SHA256 = "c92d73f831a03e724cc9a3f2f7bd3d3baefb90ea1c0dd24823335fbb451fba3f"
TRANSLATOR = "hy-mt3-flash:1.8b"
CATALOG = {
    "minicpm-ocr:1.0": "MiniCPM-OCR-1.0-NPU2",
    TRANSLATOR: "Hy-MT3-1.8B-NPU2",
    "r2t2:1.7b": "Confucius4-R2T2-NPU2",
    "qwen3-it:4b": "Qwen3-4B-Instruct-2507-NPU2",
}
STARTUP_SECONDS = 180
INFERENCE_SECONDS = 1200
INSTALL_GUIDE = "https://fastflowlm.com/docs/install_win/"
RUNTIMES = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "FastFlowLM/runtimes"


def version(value):
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", str(value))
    if not match:
        raise ValueError(f"Unrecognized FLM version: {value}")
    return tuple(map(int, match.groups()))


def output_encodings(raw):
    # Recognize UTF-8/16/32 first. Single-byte Windows code pages can mask GBK.
    return dict.fromkeys((json.detect_encoding(raw), "gb18030", locale.getpreferredencoding(False),
                          "mbcs", "oem"))


def decode_diagnostic(raw):
    for encoding in output_encodings(raw):
        try:
            return raw.decode(encoding)
        except (UnicodeError, LookupError):
            pass
    return raw.decode("utf-8", errors="backslashreplace")


def parse_json(raw):
    # FLM diagnostic prefixes are not part of its JSON. Avoid Windows code-page assumptions.
    if isinstance(raw, bytes):
        for encoding in output_encodings(raw):
            try:
                # Non-UTF-8 diagnostics outside the JSON must not corrupt a
                # valid UTF-8 payload. Surrogate bytes inside values are rejected.
                value = parse_json(raw.decode(encoding, errors="surrogateescape"))
                json.dumps(value, ensure_ascii=False).encode("utf-8")
                return value
            except (ValueError, UnicodeError, LookupError):
                pass
        raise ValueError("No readable JSON in FLM output.")
    for match in re.finditer(r"{", raw):
        try:
            value = json.JSONDecoder().raw_decode(raw[match.start():])[0]
            if isinstance(value, dict):
                return value
        except ValueError:
            continue
    raise ValueError("FLM returned no JSON; inspect its diagnostic output.")


def flm_env():
    return {k: v for k, v in os.environ.items() if not k.upper().startswith(("ANTHROPIC_", "CLAUDE_"))}


def command(argv, *, log=None, timeout=60):
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run(list(map(str, argv)), capture_output=True, timeout=timeout,
                            creationflags=flags, env=flm_env())
    output = result.stdout + b"\n" + result.stderr
    if log:
        Path(log).write_bytes(output)
    if result.returncode:
        detail = (decode_diagnostic(result.stdout) + "\n" + decode_diagnostic(result.stderr))[-1500:]
        raise RuntimeError(f"FLM command failed ({result.returncode}). {detail}\nLog: {log or 'not saved'}")
    return result.stdout if result.stdout.strip() else result.stderr


def find_flm():
    if override := os.getenv("FLM_EXE"):
        path = Path(override)
        if not path.is_absolute() or not path.is_file():
            raise ValueError("Set FLM_EXE to the absolute path of an installed flm.exe.")
        yield path
    for key in ("ProgramFiles", "LOCALAPPDATA"):
        if key in os.environ:
            for name in ("FastFlowLM", "FLM", "Programs/FastFlowLM"):
                yield Path(os.environ[key]) / name / "flm.exe"
    for folder in RUNTIMES.glob("1.0.14-*"):
        yield folder / "flm.exe"


@contextlib.contextmanager
def operation_lock(timeout=900):
    """OS-released lock serializes setup, pulls, and NPU requests across invocations."""
    import msvcrt
    folder = RUNTIMES.parent / "skills"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "operation.lock").open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        start = time.monotonic()
        while True:
            try:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() - start > timeout:
                    raise TimeoutError("Another local NPU operation is still active. Wait for it to finish.")
                time.sleep(.2)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def require_platform():
    if os.name != "nt" or sys.maxsize <= 2**32 or sys.getwindowsversion().build < 22000:
        raise RuntimeError("This skill supports Windows 11 x64 with an AMD XDNA2 NPU.")


def runtime_version(exe):
    value = parse_json(command([exe, "version", "--json"])).get("version")
    if version(value) < MIN_VERSION:
        raise ValueError("FastFlowLM 1.0.14 or newer is required.")
    return value


def install_runtime():
    RUNTIMES.mkdir(parents=True, exist_ok=True)
    print("Downloading official FastFlowLM 1.0.14 for Windows x64 (current user).", flush=True)
    with tempfile.TemporaryDirectory(dir=RUNTIMES, prefix="download-") as stage:
        archive = Path(stage) / "runtime.zip"
        for attempt in range(3):
            try:
                digest = hashlib.sha256()
                with urllib.request.urlopen(URL, timeout=120) as source, archive.open("wb") as target:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
                        target.write(chunk)
                if digest.hexdigest() != SHA256:
                    raise ValueError("FLM archive checksum mismatch.")
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(3 * (attempt + 1))
        payload = Path(stage) / "runtime"
        with zipfile.ZipFile(archive) as package:
            package.extractall(payload)
        release = runtime_version(payload / "flm.exe")
        location = RUNTIMES / ("1.0.14-" + Path(stage).name)
        payload.rename(location)
        return location / "flm.exe", release


def check_default_server():
    # Never send input to a server we did not start or stop another user's model.
    try:
        status = http_json(52625, "GET", "/api/ps", timeout=3)
    except ConnectionRefusedError:
        return
    except (OSError, ValueError, RuntimeError, http.client.HTTPException) as error:
        raise RuntimeError("Cannot verify the local service on port 52625. Check FLM and retry.") from error
    if status.get("models") != []:
        raise RuntimeError("Port 52625 is busy. Unload active FLM models or exit the FLM tray app and retry.")


def ensure_runtime():
    check_default_server()
    os.environ["FLM_DISABLE_UPDATE_CHECK"] = "1"
    for exe in dict.fromkeys(find_flm()):
        if exe.is_file():
            try:
                release = runtime_version(exe)
                reused = True
                break
            except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
                continue
    else:
        exe, release = install_runtime()
        reused = False
    try:
        device = parse_json(command([exe, "validate", "--json"]))
    except RuntimeError as error:
        raise RuntimeError(f"FLM NPU validation failed. Check the AMD NPU driver and restart requirements at {INSTALL_GUIDE}\n{error}") from error
    if device.get("ready") is not True or device.get("npu_platform") != "aie2p":
        raise RuntimeError("FLM did not confirm a ready XDNA2/aie2p NPU. Do not use a CPU or GPU fallback.")
    return {"exe": exe.as_posix(), "version": release, "software_reused": reused, "device": device}


def ensure_model(exe, output, model):
    def installed():
        values = parse_json(command([exe, "list", "--json"]))
        models = values.get("models", [])
        if not isinstance(models, list) or any(not isinstance(v, dict) for v in models):
            raise ValueError("FLM returned an invalid local model list.")
        return next((v for v in models if v.get("model", v.get("name")) == model), None)

    item = installed()
    if not item:
        raise RuntimeError(f"This FLM catalog does not support {model} on this NPU.")
    if item.get("installed") is True:
        return {"model": model, "model_reused": True, "source": "local"}
    if item.get("installed") is not False:
        raise ValueError("FLM did not report whether the model is installed.")
    url = f"https://huggingface.co/api/models/FastFlowLM/{CATALOG[model]}/tree/main"
    try:
        with urllib.request.urlopen(url, timeout=8) as response:
            response.read(128)
        command([exe, "pull", model], log=output / f"{model.split(':')[0]}-download-huggingface.log", timeout=7200)
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        command([exe, "pull", model, "--modelscope"], log=output / f"{model.split(':')[0]}-download-modelscope.log", timeout=7200)
        source = "modelscope"
    else:
        source = "huggingface"
    if (installed() or {}).get("installed") is not True:
        raise RuntimeError("FLM did not report a complete model after download.")
    return {"model": model, "model_reused": False, "source": source}


def http_json(port, method, path, value=None, timeout=INFERENCE_SECONDS, content_type="application/json"):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        body = value
        if isinstance(value, dict):
            body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        connection.request(method, path, body, {"Content-Type": content_type} if body else {})
        response = connection.getresponse()
        raw = response.read()
        if response.status >= 400:
            raise RuntimeError(f"Local FLM HTTP {response.status}: {raw[:1000].decode('utf-8', errors='replace')}")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("The local FLM response is not a JSON object.")
        return result
    finally:
        connection.close()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


@contextlib.contextmanager
def local_server(exe, output, model):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = flm_env()
    env.update(FLM_BACKEND="flm", FLM_LOG_CONTENT="0", FLM_LOG_RAW_OUTPUT="0", FLM_DISABLE_UPDATE_CHECK="1")
    with (output / "server.log").open("ab") as log:
        process = subprocess.Popen([exe, "serve", model, "--backend", "flm", "--host", "127.0.0.1", "--port", str(port)],
                                   stdout=log, stderr=subprocess.STDOUT, env=env, shell=False,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        start = time.monotonic()
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"The FLM server exited ({process.returncode}); inspect server.log.")
            try:
                evidence = check_residency(port, model)
                break
            except (OSError, ValueError, RuntimeError):
                if time.monotonic() - start >= STARTUP_SECONDS:
                    raise TimeoutError("The local FLM server did not become ready within three minutes; inspect server.log.")
                time.sleep(.2)
        yield port, evidence
        if process.poll() is not None:
            raise RuntimeError("FLM stopped during inference. Inspect server.log.")
        check_residency(port, model)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=15)


def check_residency(port, model):
    residency = http_json(port, "GET", "/api/ps", timeout=5)
    models = residency.get("models", [])
    if not isinstance(models, list) or any(not isinstance(m, dict) for m in models):
        raise ValueError("The local server returned an invalid model-residency list.")
    current = next((m for m in models if m.get("name", m.get("model")) == model), None)
    if not current:
        raise RuntimeError("The server did not confirm the requested model.")
    details = current.get("details", {})
    if not isinstance(details, dict):
        raise ValueError("The local server returned invalid model details.")
    if (details.get("device"), details.get("backend")) != ("npu", "flm"):
        raise RuntimeError("FLM did not confirm the NPU backend.")
    return {"device_reported": details["device"], "backend_reported": details["backend"]}


def output_folder(name, path):
    if path:
        output = Path(path).resolve()
        output.mkdir(parents=True, exist_ok=False)
        return output
    root = Path.cwd() / f"{name}-results"
    root.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(dir=root))


@contextlib.contextmanager
def service(model, output):
    require_platform()
    with operation_lock():
        runtime = ensure_runtime()
        info = ensure_model(runtime["exe"], output, model)
        with local_server(runtime["exe"], output, model) as (port, evidence):
            yield port, {**info, "software_reused": runtime["software_reused"],
                         "version": runtime["version"], "execution": evidence}


def chat(port, model, messages, limit, partial=None):
    response = http_json(port, "POST", "/v1/chat/completions", {
        "model": model, "backend": "flm", "stream": False, "temperature": 0,
        "max_tokens": limit, "messages": messages})
    try:
        choice = response["choices"][0]
        text = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Missing FLM text completion.") from error
    if not isinstance(text, str):
        raise ValueError("Expected an FLM text completion.")
    if choice.get("finish_reason") not in (None, "stop"):
        if partial:
            partial.write_text(text, encoding="utf-8")
        raise RuntimeError("Incomplete FLM output. Split the input and retry.")
    if not text.strip() and not partial:
        raise ValueError("Empty FLM response.")
    return text.strip()


def chunks(text, limit):
    # Split at paragraph or sentence boundaries while leaving room for generated tokens.
    while len(text) > limit:
        end = max(text.rfind(c, 0, limit) for c in "\n.!?\u3002\uff01\uff1f") + 1
        if end < limit // 2:
            end = text.rfind(" ", limit // 2, limit) + 1 or limit
        yield text[:end]
        text = text[end:].lstrip()
    if text:
        yield text


def translate(text, source, target, output):
    system = (f"Translate the following text from {source} into {target}. "
              "Output only the translation. Preserve names, numbers and formatting.")
    with service(TRANSLATOR, output) as (port, info):
        # Hy-MT3 has 8192 tokens of context. Reserve half for the translation.
        parts = [chat(port, TRANSLATOR, [{"role": "system", "content": system},
                                         {"role": "user", "content": part}], 4096)
                 for part in chunks(text, 1200)]
    return "\n".join(parts), info


def cli(main):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        print(json.dumps(main(), ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, http.client.HTTPException) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
