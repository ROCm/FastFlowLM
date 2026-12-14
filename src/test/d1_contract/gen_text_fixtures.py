# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Fixtures for test_d1_text: Python 3.12's own answers for the d1 package's parsing.py (parse_number,
parse_date, date_order, written_unit), the `re` patterns it compiles and the str case/fold methods, on hand-picked
and random inputs.

    python3.12 gen_text_fixtures.py --package <d1-Omni-2B code dir with parsing.py> --out fixtures/text.jsonl \
        [--random 3000] [--seed 7]

Each line: {"op": ..., "args": [...], "expect": ...}; an exception the package raises is {"error": "<type>"}.
"""

import argparse
import importlib.util
import json
import random
import re
import sys

assert sys.version_info[:2] == (3, 12), "the d1 package runs on Python 3.12"


def load_parsing(package):
    spec = importlib.util.spec_from_file_location("d1_parsing", f"{package}/parsing.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call(f, *args, **kwargs):
    try:
        return f(*args, **kwargs)
    except (KeyError, OverflowError, ValueError, TypeError) as e:
        return {"error": type(e).__name__}


def number_out(v):
    if isinstance(v, dict) or v is None:
        return v
    if isinstance(v, bool):
        raise TypeError(v)
    if isinstance(v, int):
        return {"int": str(v)}
    return {"float": repr(v)}


def spans(m):
    if m is None:
        return None
    return [list(m.span(g)) for g in range(m.re.groups + 1)]


DIGITS = "0123456789" * 6 + "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669\uff10\uff11\uff15\u00b2\u2460"
SEPS = [".", ",", " ", "'", "\u2019", "\u00a0", "\u202f", ".", ",", ""]
CURRENCY_WORDS = ["$", "\u00a3", "\u20b9", "USD", "usd", "Usd", "INR", "\u0131nr", "Rs.", "Rs", "rs", "R$", "BRL",
                  "\u20bd", "z\u0142", "Z\u0141", "kr", "\u212ar", "SEK", "\u00a5", "\uffe5", "\u5186", "\u20a9",
                  "Rp.", "Rp", "JPY", "\u20ac", "EUR", "eur", "CHF", "U\u017fD", "\u5143", "xUSD", "USDx", "CLP"]
SCALE_WORDS = ["thousand", "Thousand", "THOUSAND", "mil", "k", "K", "\u212a", "m", "M", "bn", "BN", "b", "B",
               "million", "Million", "millions", "mln", "mio", "mill\u00f3n", "MILL\u00d3N", "milh\u00e3o",
               "billion", "Billion", "BILLION", "milliard", "trillion", "lakh", "lakhs", "crore", "\u4e07", "\u5104",
               "\u043c\u043b\u043d", "\u041c\u041b\u041d", "M\u0130LLION", "m\u0131l", "tausend", "\u0442\u044b\u0441"]
CONTEXT_BITS = ["price 1.234,50 EUR", "total 12,50", "1,234,567 users", "1.234.567", "values 3.14 and 2.5",
                'locale="de-DE"', "lang: en", "language=fr", "<?xml version=\"1.0\"?>", "revenue", "count",
                "population 12k", "price in $", "\u20b9 1,00,000", "amount in INR", "lakh", "crore",
                "invoice total \u20ac 10", "12 500,75", "items", "Rs 5", "SEK 1 000,00", "1'234.50",
                "\u00a5 5000", "(no numbers)", "\u20a9 1000", "kr 5,00", "R$ 2.500,00", "USD 1,250.00", "\n",
                "Price: 9.99", "z\u0142 12,99", "people", "users", "downloads", "50 units", "LOCALE: ja"]
MONTH_WORDS = ["October", "october", "OCT", "oct.", "Oct", "octobre", "Oktober", "octubre", "ottobre", "outubro",
               "pa\u017adziernika", "\u043e\u043a\u0442\u044f\u0431\u0440\u044f", "janv.", "f\u00e9vr.", "juil",
               "sept", "Sept.", "mai", "May", "march", "M\u00e4rz", "marzo", "June", "jun", "Dec", "d\u00e9cembre",
               "settembre", "agosto", "Juli", "maj", "luty", "ma", "ju", "mar", "\u0434\u0435\u043a\u0430\u0431\u0440\u044f"]
WEEKDAY_WORDS = ["Tue,", "Tuesday", "mardi", "Dienstag", "martes", "segunda-feira,", "Mon", "sun", "Thurs."]
DATE_CONTEXT = ["Format: dd/mm/yyyy", "format mm/dd/yyyy", "Date (JJ/MM/AAAA)", "TT.MM.JJJJ", "lang=fr",
                "locale: en-US", "language: en_GB", "idioma: es", "sprache=de", "on 25/12/2026", "on 12/25/2026",
                "dated 3/4/2026", "2026-10-20", "20 octobre 2026", "October 20, 2026", "1999-01-01",
                "31.12.1998", "nothing", "05/06/07", "2026\u5e7410\u670820\u65e5", "", "lingua: it",
                "on 13/01/2026 and 01/13/2026"]


def rand_digits(r, n):
    return "".join(r.choice(DIGITS) for _ in range(n))


def rand_number(r):
    parts = [rand_digits(r, r.randint(1, 4))]
    for _ in range(r.randint(0, 3)):
        parts.append(r.choice(SEPS) + rand_digits(r, r.choice([1, 2, 3, 3, 3, 4])))
    text = "".join(parts)
    if r.random() < 0.3:
        text = r.choice(CURRENCY_WORDS) + r.choice(["", " ", "\u00a0"]) + text
    if r.random() < 0.2:
        text = text + r.choice(["", " "]) + r.choice(CURRENCY_WORDS)
    if r.random() < 0.3:
        text = text + r.choice(["", " ", "  "]) + r.choice(SCALE_WORDS) + r.choice(["", ".", ""])
    if r.random() < 0.2:
        text = r.choice(["-", "+", "\u2212", "- ", "--"]) + text
    if r.random() < 0.1:
        text = "(" + text + ")"
    if r.random() < 0.15:
        text = text + r.choice(["%", " %", "%%"])
    if r.random() < 0.1:
        text = r.choice([" ", "\n", "\t"]) + text + r.choice([" ", "\n", ""])
    if r.random() < 0.05:
        text = r.choice(["", "abc", "1e5", "\u221e", "..", ",5", "5,", "1,,2", "\n5"])
    if r.random() < 0.05:
        text = rand_digits(r, r.randint(25, 40)) + r.choice(["", ".5", ".05", "." + rand_digits(r, 12)])
    return text


def rand_context(r, bits):
    return " ".join(r.choice(bits) for _ in range(r.randint(0, 4)))


def rand_date(r):
    kind = r.randint(0, 5)
    d, m, y = r.randint(0, 35), r.randint(0, 14), r.choice([r.randint(0, 99), r.randint(1, 2100), 2026, 1999, 10000])
    sep = r.choice(["/", ".", "-", "/", " "])
    if kind == 0:
        text = f"{d}{sep}{m}{sep}{y}"
    elif kind == 1:
        text = f"{y:04d}{sep}{m:02d}{sep}{d:02d}" if y < 10000 else f"{y}{sep}{m}{sep}{d}"
    elif kind == 2:
        text = f"{r.choice(WEEKDAY_WORDS) + ' ' if r.random() < 0.3 else ''}{d}{r.choice(['', 'st', 'th', 'er', '.', 'o', '\u00ba'])}" \
               f"{r.choice([' ', ' de ', ' of ', '. '])}{r.choice(MONTH_WORDS)}{r.choice([' ', ', ', ' de '])}{y}"
    elif kind == 3:
        text = f"{r.choice(MONTH_WORDS)} {d}{r.choice(['', 'th', 'nd'])}{r.choice([', ', ' '])}{y}"
    elif kind == 4:
        text = f"{y}{r.choice(['\u5e74', '\ub144 '])}{m}{r.choice(['\u6708', '\uc6d4 '])}{d}{r.choice(['\u65e5', '\uc77c'])}"
    else:
        text = r.choice(["", "tomorrow", "2026", "Oct 2026", "20 Oct", "10/20", "99999999999 october 2026",
                         "12345678901234567890 October 2026", "\u00b2\u00b3 October 2026", "\u0661\u0662 October 2026",
                         "2026-02-29", "2024-02-29", "0000-01-01", "07.08.09", "1/2/03"])
    if r.random() < 0.25:
        h = r.choice(["9", "09", "23", "24", "7", "\u0661\u0662"])
        clock = f"{h}:{r.choice(['00', '30', '59', '60'])}"
        if r.random() < 0.5:
            clock += f":{r.choice(['00', '59', '60'])}"
            if r.random() < 0.5:
                clock += "." + rand_digits(r, r.randint(1, 9)).translate({0x660 + i: None for i in range(10)})
        if r.random() < 0.5:
            clock += r.choice(["Z", "+05:30", "-08:00", "+00:00", "-00:00", "+24:00", "+23:59", "+05:75", "+99:00"])
        text = text + r.choice(["T", " ", "  ", "T "]) + clock
    if r.random() < 0.1:
        text = " " + text + " "
    return text


# (pattern, flags, subjects): `re` itself, on the syntax the package's patterns use
REGEX_CASES = [
    (r"a+?b", 0, ["aaab", "b", "ab ab"]),
    (r"(a|ab)(c|bcd)(d*)", 0, ["abcd", "abcdd"]),
    (r"(?<=\d)x", 0, ["1x x 2x"]),
    (r"(?<!\d)\d{1,3}(?!\d)", 0, ["1 12 1234 x123y"]),
    (r"(\w)\1", 0, ["aa bc dd \u00e9\u00e9"]),
    (r"\bfoo\b", 0, ["foo food _foo foo_ \u00e9foo foo"]),
    (r"x$", 0, ["x\n", "x", "x\n\n", "ax"]),
    (r"^a", 0, ["ab", "ba"]),
    (r"(?i:k)", 0, ["k K \u212a \u0138"]),
    (r"(?i:s)", 0, ["s S \u017f \u00df"]),
    (r"(?i:i)", 0, ["i I \u0131 \u0130"]),
    (r"(?i:\u00df)", 0, ["\u00df \u1e9e ss SS"]),
    (r"(?i:[a-z]+)", 0, ["Hello W\u0131rld \u212aelvin \u017fun"]),
    (r"(?i:[^a-z])", 0, ["a\u212a\u017f\u0131-"]),
    (r"(?i:\u03c3)", 0, ["\u03c3 \u03a3 \u03c2"]),
    (r"(?i:\u00b5)", 0, ["\u00b5 \u03bc \u039c"]),
    (r"[\d.,]+", 0, ["1.2,3 \u0661\u0662"]),
    (r"\s+", 0, ["a \t\n\x1c\x1f\u00a0\u2028\u3000b"]),
    (r"\w+", 0, ["a_1 \u00b2 \u0661 \u2460 \u00e9 \u0300 \u4e00"]),
    (r"(a)|b", 0, ["ab"]),
    (r"(?:ab){2,3}", 0, ["abababab"]),
    (r"x*", 0, ["axxb"]),
    (r"(.+?)\s+(\d+)", 0, ["abc  12 34"]),
    (r"(.*?)\s*(\d)", 0, ["ab\n 1"]),
    (r"a{,2}", 0, ["aaa"]),
    (r"a{", 0, ["a{"]),
    (r"(a*)*b", 0, ["aaab", "aac"]),
    (r"(?:a|)+b", 0, ["aab"]),
    (r"[]a]", 0, ["]a"]),
    (r"[a-]", 0, ["-a"]),
    (r"\$\.\(\)", 0, ["$.()"]),
    (r"\u00e9|\x41", 0, ["\u00e9A"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--random", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    P = load_parsing(args.package)
    r = random.Random(args.seed)
    out = []

    def regex(pattern, flags, subject):
        cp = re.compile(pattern, flags)
        out.append({"op": "finditer", "args": [pattern, int(bool(flags & re.I)), subject],
                    "expect": [spans(m) for m in cp.finditer(subject)]})
        out.append({"op": "fullmatch", "args": [pattern, int(bool(flags & re.I)), subject],
                    "expect": spans(cp.fullmatch(subject))})

    for pattern, flags, subjects in REGEX_CASES:
        for s in subjects:
            regex(pattern, flags, s)
    patterns = [P.CJK_DATE, P.NUMERIC_DATE, P.WORD_DATE, re.compile(P._CURRENCY), P._SCALE, P._SUFFIX, P._COUNTED,
                P._GROUPED, P._SHORT, P._REPEATED, P._LOCALE]
    for _ in range(args.random // 4):
        subject = r.choice([rand_number(r), rand_date(r), rand_context(r, CONTEXT_BITS),
                            rand_context(r, DATE_CONTEXT), P._fold(rand_date(r))])
        p = r.choice(patterns)
        regex(p.pattern, p.flags, subject)

    for _ in range(args.random):
        text, context = rand_number(r), rand_context(r, CONTEXT_BITS)
        unit = r.choice([None, None, "USD", " $ ", "%", "kg", "\u20ac", "eur", "\u0131nr"])
        out.append({"op": "parse_number", "args": [text, context, unit],
                    "expect": number_out(call(P.parse_number, text, context, unit=unit))})
        out.append({"op": "written_unit", "args": [text], "expect": call(P.written_unit, text)})
    for _ in range(args.random):
        text, context = rand_date(r), rand_context(r, DATE_CONTEXT)
        res = call(P.parse_date, text, context)
        out.append({"op": "parse_date", "args": [text, context], "expect": res if isinstance(res, dict) else list(res)})
    for _ in range(args.random // 4):
        context = rand_context(r, DATE_CONTEXT)
        out.append({"op": "date_order", "args": [context], "expect": P.date_order(context)})

    def rand_cp():
        while True:
            c = r.choice([r.randint(0, 0x2FF), r.randint(0x300, 0x3FFF), r.randint(0xA000, 0xFFFF),
                          r.randint(0x10000, 0x1FFFF), r.randint(0, 0x10FFFF), r.randint(0xAC00, 0xD7A3)])
            if not 0xD800 <= c < 0xE000:
                return chr(c)

    # lower() per character: the d1 code lowers only short words, where Python's final-sigma rule never applies
    for _ in range(args.random // 10):
        s = "".join(rand_cp() for _ in range(r.randint(0, 24)))
        out.append({"op": "str", "args": [s], "expect": [s.casefold(), "".join(c.lower() for c in s), P._fold(s), s.strip(), s.split(),
                                                         s.isalnum(), s.isalpha(), s.isdigit(), s.isdecimal()]})
    with open(args.out, "w", encoding="utf-8") as f:
        for case in out:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(f"{len(out)} cases -> {args.out}")


if __name__ == "__main__":
    main()
