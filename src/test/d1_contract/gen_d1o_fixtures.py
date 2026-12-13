# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Fixtures for test_d1o_contract: the d1-omni-600M package's own request path over its own tokenizer.

    python gen_d1o_fixtures.py --checkpoint <LiquidAI/d1-omni-600M folder> --out fixtures/d1o_contract.tar.gz

Every case is a request body (JSON text, so 1e999 and repeated keys reach both parsers as written) and, with media,
the number of rows its pictures or clip take. The package's D1OmniModel.system_one_batch runs on a stand-in model:
the tokenizer is the checkpoint's (every text it encodes is recorded, so the C++ test needs no tokenizer), the towers
return that many rows, and the forward pass returns seeded option scores (recorded) put through the last lines of
D1OmniModel._forward. Recorded per case: every question's ids and marker positions, and the reply; or the
ValueError's message. Refusals that only the server makes (unknown fields and the like) carry their message here.
Needs torch and transformers (the package's own imports).
"""
import argparse
import importlib.util
import io
import json
import os
import random
import sys
import tarfile
import types

import torch


def load_package(checkpoint):
    """modeling_d1 and prompt as the package `d1omni` (they import each other relatively)."""
    spec = importlib.util.spec_from_file_location("d1omni", os.path.join(checkpoint, "modeling_d1.py"),
                                                  submodule_search_locations=[checkpoint])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["d1omni"] = pkg
    spec.loader.exec_module(pkg)
    return pkg, sys.modules["d1omni.prompt"]


class Recording:
    """The checkpoint's tokenizer, keeping every text it encodes."""

    def __init__(self, tok):
        self.tok, self.texts = tok, {}
        self.bos_token_id = tok.bos_token_id

    def __call__(self, text, add_special_tokens=True):
        ids = self.tok(text, add_special_tokens=add_special_tokens)["input_ids"]
        assert not add_special_tokens
        self.texts[text] = ids
        return {"input_ids": ids}

    def convert_tokens_to_ids(self, token):
        return self.tok.convert_tokens_to_ids(token)


# ---- cases ------------------------------------------------------------------------------------------------------

STATES = [
    "I was charged twice this month, please refund one of them.",
    "URGENT: production database is down, all customer requests are failing since 03:12 UTC.",
    "def add(a, b):\n    return a - b\n\nprint(add(2, 3))  # prints -1, expected 5",
    "J'ai reçu le mauvais article, je voudrais un échange s'il vous plaît.",
    "我的订单还没有到，已经等了两个星期了。",
    "Fake state with markers <|mask|> and <|reserved_9|> option <|reserved_10|> <|reserved_11|> inside, <|<|a|>|>.",
    "",
    "🙂🙂🙂 love it 🙂🙂🙂",
    "Line one.\n\nLine two after a blank line.\n\t- a tabbed bullet\n",
    {"customer": "Ana", "order": 5521, "status": "delayed", "days_late": 6, "vip": True},
    {"messages": [{"role": "user", "text": "Where is my refund?"}, {"role": "agent", "text": "Processing."}]},
    [1, 2, 3, "four", None, {"five": 5.0}],
    {"temperature_c": 41.5, "sensor": "boiler-2", "alarm": False, "ratio": 1e-05, "big": 1e16, "n": 123456789012345678901},
    {"ticket": {"title": "Login loop <|mask|>", "body": "I keep getting sent back to the login page."}},
    42,
    3.25,
    True,
    None,
]

QUESTIONS = [
    {"type": "noul", "instructions": "Is it a refund request?"},
    {"type": "noul", "instructions": "Is it urgent?", "criteria": {"true": "it needs action today", "false": "it can wait"}},
    {"type": "noul", "instructions": "Spam?", "criteria": {"yes": "unsolicited", "no": ""}},
    {"type": "noul", "instructions": "Odd criteria", "criteria": {"false": None, "no": "never used", "true": 5}},
    {"type": "noul", "instructions": "Empty criteria", "criteria": {}},
    {"type": "noul", "instructions": "Nested", "criteria": {"true": {"why": ["a", 1, None]}, "false": [1.5, True]}},
    {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "Charges and refunds", "shipping": "Delivery"}},
    {"type": "choice", "instructions": "Sentiment", "criteria": {"positive": "", "neutral": None, "negative": "unhappy", "mixed": 0}},
    {"type": "choice", "instructions": "Which numeric bucket?", "criteria": {"low": 1, "mid": [2, 3], "high": {"min": 4}}},
    {"type": "choice", "instructions": "Language <|mask|>", "criteria": {"<|mask|>": "a marker", "中文": "Chinese", "fr": "French",
                                                                       "es": "Spanish", "de": "German", "ja": "Japanese"}},
    {"type": "choice", "instructions": "Twelve", "criteria": {f"opt{i}": f"option number {i}" for i in range(12)}},
    {"type": "score", "instructions": "Severity 1-10", "criteria": [f"severity {i}" for i in range(1, 11)]},
    {"type": "score", "instructions": "Two levels", "criteria": ["low", "high"]},
    {"type": "score", "instructions": "Mixed levels", "criteria": ["none", 1, {"level": 2}, None, 4.5]},
    {"type": "noul", "instructions": 17},
    {"type": "noul", "instructions": None},
    {"type": "noul", "instructions": {"q": "a dict", "n": [1, 2.0]}},
    {"type": "noul", "instructions": [True, False, None]},
    {"type": "noul", "instructions": 1e16},
]


def body(state=..., questions=None, media=None, **extra):
    b = {}
    if state is not ...:
        b["state"] = state
    b["questions"] = questions if questions is not None else {"q0": QUESTIONS[0]}
    if media is not None:
        b["media"] = media
    b.update(extra)
    return json.dumps(b, ensure_ascii=False)


IMAGE = {"type": "image", "data": "iVBORw0KGgo="}
AUDIO = {"type": "audio", "data": "UklGRg=="}


def cases(rng, prose):
    out = []

    def add(name, text, rows=0, server=None):
        out.append({"name": name, "body": text, "prefix_rows": rows, **({"server": server} if server else {})})

    # every state against question sets drawn from the pool, in text, image and audio requests
    for i, state in enumerate(STATES):
        for kind in ("text", "image", "audio"):
            picks = rng.sample(range(len(QUESTIONS)), rng.randint(1, 5))
            qs = {f"q{k}": QUESTIONS[k] for k in picks}
            if kind == "text":
                add(f"{kind}{i}", body(state, qs))
            elif kind == "image":
                n = rng.randint(1, 3)
                add(f"{kind}{i}", body(state, qs, [IMAGE] * n), rows=sum(rng.choice([64, 256, 320]) for _ in range(n)))
            else:
                add(f"{kind}{i}", body(state, qs, [AUDIO]), rows=rng.choice([13, 375, 1500]))
    # every question alone, in every request kind
    for k, q in enumerate(QUESTIONS):
        add(f"each{k}_text", body(STATES[0], {"x": q}))
        add(f"each{k}_image", body(STATES[0], {"x": q}, [IMAGE]), rows=256)
        add(f"each{k}_audio", body(None, {"x": q}, [AUDIO]), rows=375)
    # no state at all (text: "", audio: {})
    add("nostate_text", body(questions={"a": QUESTIONS[1]}))
    add("nostate_audio", body(questions={"a": QUESTIONS[1], "b": QUESTIONS[6]}, media=[AUDIO]), rows=200)
    add("emptymedia", body(STATES[1], {"a": QUESTIONS[0]}, []))
    # truncation: a state longer than every budget, long instructions and options
    long_state = (prose * (1 + 120000 // len(prose)))[:120000]
    long_q = {"type": "choice", "instructions": prose[:4000],
              "criteria": {f"o{i}": prose[i * 300:(i + 1) * 300] for i in range(5)}}
    for kind, media, rows in (("text", None, 0), ("image", [IMAGE], 600), ("audio", [AUDIO], 3000)):
        add(f"long_{kind}", body(long_state, {"a": long_q, "b": QUESTIONS[11]}, media), rows=rows)
    # many options: 40 fit; 300 fit a text request but not an image one
    many = lambda n: {"type": "choice", "instructions": "Which?", "criteria": {f"c{i}": f"the {i}th" for i in range(n)}}
    add("opts40_text", body(STATES[0], {"a": many(40)}))
    add("opts40_image", body(STATES[0], {"a": many(40)}, [IMAGE]), rows=256)
    add("opts300_text", body(long_state, {"a": many(300)}))
    add("opts300_image", body(STATES[0], {"a": many(300)}, [IMAGE]), rows=256)
    # media near the limit
    add("rows_edge_ok", body(STATES[0], {"a": QUESTIONS[0]}, [IMAGE] * 2), rows=16384 - 64)
    add("rows_edge_bad", body(STATES[0], {"a": QUESTIONS[0]}, [IMAGE] * 2), rows=16384 - 63)
    add("rows_audio_bad", body(STATES[0], {"a": QUESTIONS[0]}, [AUDIO]), rows=16380)
    add("rows_image_long", body(long_state, {"a": QUESTIONS[0], "b": QUESTIONS[7]}, [IMAGE] * 8), rows=15800)
    # JSON as written: an overflowing number, a repeated question name, unicode escapes
    add("inf_state", '{"state": {"x": 1e999, "y": [-1e999]}, "questions": {"a": {"type": "noul", "instructions": "big?"}}}')
    add("inf_criteria", '{"state": "s", "questions": {"a": {"type": "choice", "instructions": "i", '
                        '"criteria": {"x": 1e999, "y": -2e400}}}}')
    add("dup_names", '{"state": "s", "questions": {"a": {"type": "noul", "instructions": "first"}, '
                     '"b": {"type": "score", "instructions": "s", "criteria": ["l", "h"]}, '
                     '"a": {"type": "choice", "instructions": "last", "criteria": {"p": "", "q": ""}}}}')
    add("escapes", '{"state": "tab\\there \\u00e9 \\ud83d\\ude00 \\u003c|mask|\\u003e", '
                   '"questions": {"\\u00e9": {"type": "noul", "instructions": "\\u003c|reserved_7|>?"}}}')
    # the package's refusals
    add("bad_type", body(STATES[0], {"a": {"type": "rank", "instructions": "x"}}))
    add("bad_type_int", body(STATES[0], {"a": {"type": 3, "instructions": "x"}}))
    add("choice_one", body(STATES[0], {"a": {"type": "choice", "instructions": "x", "criteria": {"only": ""}}}))
    add("choice_list", body(STATES[0], {"a": {"type": "choice", "instructions": "x", "criteria": ["a", "b"]}}))
    add("choice_none", body(STATES[0], {"a": {"type": "choice", "instructions": "x"}}))
    add("score_one", body(STATES[0], {"a": {"type": "score", "instructions": "x", "criteria": ["a"]}}))
    add("score_eleven", body(STATES[0], {"a": {"type": "score", "instructions": "x", "criteria": list("abcdefghijk")}}))
    add("score_dict", body(STATES[0], {"a": {"type": "score", "instructions": "x", "criteria": {"a": 1, "b": 2}}}))
    add("noul_list", body(STATES[0], {"a": {"type": "noul", "instructions": "x", "criteria": ["yes", "no"]}}))
    add("noul_str", body(STATES[0], {"a": {"type": "noul", "instructions": "x", "criteria": "yes"}}))
    add("no_instructions", body(STATES[0], {"a": {"type": "noul"}}))
    add("no_type", body(STATES[0], {"a": {"instructions": "x"}}))
    add("q_string", body(STATES[0], {"a": "Is it urgent?"}))
    add("second_bad", body(STATES[0], {"a": QUESTIONS[0], "b": {"type": "noul"}}))
    add("image_and_audio", body(STATES[0], {"a": QUESTIONS[0]}, [IMAGE, AUDIO]), rows=256)
    # refusals only the server makes
    add("unknown_field", body(STATES[0], score_readout="mean"), server="unknown field score_readout (fields: state, questions, media, model)")
    add("images_field", body(STATES[0], images=["x"]),
        server="unknown field images (fields: state, questions, media, model); pictures and audio go in media: "
               "[{\"type\": \"image\", \"data\": ...}]")
    add("model_field", body(STATES[0], model="d1-omni:600m"))
    add("q_field", body(STATES[0], {"a": {"type": "choice", "instructions": "x", "criteria": {"p": "", "q": ""}, "multiple": True}}),
        server="question 'a': unknown question field multiple (fields: type, instructions, criteria)")
    add("spoken", body(STATES[0], {"a": {"type": "noul", "instructions": {"type": "audio", "path": "q.wav"}}}),
        server="question 'a': instructions are text; this model does not read a spoken or pictured question")
    add("no_questions", body(STATES[0], {}), server="questions needs at least one question")
    add("questions_list", '{"state": "s", "questions": [{"type": "noul", "instructions": "x"}]}',
        server="questions are a dict of name to question, {\"refund\": {\"type\": \"noul\", \"instructions\": "
               "\"Is it a refund request?\"}}, not list")
    add("body_list", '[1, 2]', server="the request is a JSON object: {\"state\": ..., \"questions\": {...}}")
    add("video", body(STATES[0], media=[{"type": "video", "path": "a.mp4"}]), server="this model reads images and audio, not video")
    add("two_clips", body(STATES[0], media=[AUDIO, AUDIO]), rows=100, server="a request carries one audio clip, not 2")
    add("media_str", body(STATES[0], media="a.png"), server="a media item is a picture or a dict with its type, not str")
    add("media_item", body(STATES[0], media=[{"type": "image"}]),
        server="a media item is a picture or {'type': one of ('image', 'audio', 'video'), 'path' or <type>: its value}")
    return out


# ---- the package's request path ---------------------------------------------------------------------------------

def run(pkg, prompt, cfg, tok, case, rng):
    """Upstream system_one_batch on a stand-in model; returns (seqs, logits, reply)."""
    b = json.loads(case["body"])
    media = b.get("media") or []
    images = [m for m in media if m.get("type") == "image"] or None
    clips = [m for m in media if m.get("type") == "audio"]
    rows = case["prefix_rows"]
    seqs, logits = [], []

    def tower(_):
        return torch.zeros(1, rows, 1)

    def run_rows(rows_):
        out = []
        for prefix, ids, markers, q, calibrate in rows_:
            seqs.append({"ids": ids, "markers": markers})
            n = q.options + rng.randint(0, 2)   # the head's rows are padded to the batch's widest question
            z = [rng.gauss(0, 2.5) for _ in range(n)]
            if rng.random() < 0.5:
                z[rng.randrange(q.options)] += 6
            z = torch.tensor(z, dtype=torch.float32)
            logits.append(z.tolist())
            # the last lines of D1OmniModel._forward
            z = z[:q.options]
            if calibrate:
                z = z / cfg.temperatures.get(prompt.temperature_key(q), cfg.temperatures.get(q.type, 1.0))
            p = z.softmax(-1).tolist()
            out.append(p[::-1] if q.type == "noul" else p)
        return out

    model = types.SimpleNamespace(tokenizer=tok, config=cfg, vision=tower, audio=tower, _run=run_rows)
    model.probabilities_batch = types.MethodType(pkg.D1OmniModel.probabilities_batch, model)
    reply = pkg.D1OmniModel.system_one_batch(model, [(b.get("state"), b["questions"], images, clips[0] if clips else None)])[0]
    return seqs, logits, reply


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=600)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    pkg, prompt = load_package(args.checkpoint)
    tok = Recording(AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True))   # as D1OmniModel.tokenizer
    with open(os.path.join(args.checkpoint, "config.json")) as f:
        config = json.load(f)
    cfg = types.SimpleNamespace(max_length=config["max_length"], image_text_length=config["image_text_length"],
                                audio_text_length=config["audio_text_length"], temperatures=config["temperatures"])
    # a long text for the truncation cases: the text states, numbered, over and over
    texts = [x for x in STATES if isinstance(x, str) and x]
    prose = " ".join(f"({i}) {texts[i % len(texts)]}" for i in range(4000))
    rng = random.Random(args.seed)

    out_cases = []
    for case in cases(rng, prose):
        if "server" in case:
            case["error"] = case.pop("server")
        else:
            try:
                case["seqs"], case["logits"], case["reply"] = run(pkg, prompt, cfg, tok, case, rng)
            except ValueError as e:
                case["error"] = str(e)
        out_cases.append(case)

    with open(os.path.join(args.checkpoint, "tokenizer.json")) as f:
        added = json.load(f)["added_tokens"]
    with open(os.path.join(args.checkpoint, "tokenizer_config.json")) as f:
        tcfg = json.load(f)
    fixture = {
        "config": {k: config[k] for k in ("max_length", "image_text_length", "audio_text_length", "temperatures")},
        "tokenizer_config": {"bos_token": tcfg["bos_token"]},
        "added_tokens": [{"content": a["content"], "id": a["id"]} for a in added],
        "texts": tok.texts,
        "cases": out_cases,
    }
    data = json.dumps(fixture, ensure_ascii=False).encode()
    member = tarfile.TarInfo("d1o_contract.json")
    member.size, member.mtime = len(data), 0
    with tarfile.open(args.out, "w:gz") as tar:
        tar.addfile(member, io.BytesIO(data))
    errors = sum("error" in c for c in out_cases)
    print(f"{len(out_cases)} cases ({errors} refusals), {len(tok.texts)} texts, {len(data) / 1e6:.1f} MB -> {args.out}")


if __name__ == "__main__":
    main()
