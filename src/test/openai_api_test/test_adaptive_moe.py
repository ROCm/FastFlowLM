"""Opt-in Windows Qwen4 text server checks. Never select another model or start a server."""
import argparse
import json
import urllib.error
import urllib.request


def check(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(get):
    data = get("/v1/models")["data"]
    check(len(data) == 1 and data[0].get("backend") == "adaptive-moe",
          "expected exactly one adaptive model")
    model = data[0]
    check(model["id"].endswith("-adaptive-moe:local") and model["device"] == "gpu" and
          model["context_length"] == 2048 and model["capabilities"] == ["completion"] and
          model["supported_parameters"] == [], "unexpected model capabilities")
    for key in ("input_modalities", "output_modalities"):
        check(model["architecture"][key] == ["text"], "expected text-only model")
    return model["id"]


def refusals(request, tag):
    message = {"role": "user", "content": "Hi"}
    for code, change in (
        (404, {"model": "unknown:wrong"}),
        (400, {"model": None, "backend": "flm"}),
        (400, {"model": "model-faker", "think": True}),
        (400, {"model": tag.removesuffix(":local"), "enable_thinking": True}),
        (400, {"tools": [{"type": "function"}]}),
        (400, {"reasoning": {"effort": "high"}}),
        (400, {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}),
        (400, {"max_tokens": 2048, "max_completion_tokens": None}),
    ):
        for stream in (False, True):
            body = {"messages": [message], "stream": stream, **change}
            error = request("/v1/chat/completions", body, code)
            check(bool(error["error"]["message"]), "missing structured refusal")
            check(inventory(request) == tag, "rejection changed the loaded model")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--inventory-only", action="store_true", help="GET only; never posts a request")
    args = parser.parse_args()

    def request(path, body=None, expected=200):
        raw = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(args.endpoint.rstrip("/") + path, raw,
                                     {"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            check(response.status == expected, f"{path}: HTTP {response.status}, expected {expected}")
            check(response.headers.get_content_type() == "application/json", "unexpected streaming response")
            return json.load(response)

    tag = inventory(request)
    print("PASS dedicated adaptive text inventory")
    if not args.inventory_only:
        refusals(request, tag)
        print("PASS 16 JSON/SSE pre-stream refusals and unchanged inventory")


if __name__ == "__main__":
    main()
