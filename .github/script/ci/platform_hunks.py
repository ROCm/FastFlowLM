#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Which changed lines of a diff compile on Windows and on no Linux build.

ci_select.py's Windows overlay (.github/ci/manifest.yml overlays.windows) asks
this module, for each changed C/C++, CMake or Makefile line and each changed
line of CMakePresets.json, whether it sits in code that only a Windows
package compiles. A path rule cannot tell: some 130 files under src/ hold a
_WIN32 branch beside shared code, and a change to the shared part needs no
Windows run of its own. So the question is asked of the changed lines.

Each line gets the set of package variants that compile it (lin-xrt,
lin-hrx, win-xrt, win-hrx), from the #if / if() / ifeq conditions around it.
A condition is evaluated per variant with three values, true, false and
unknown: the platform macros (OS_WIN, OS_LINUX, NO_BUILD, FLM_USE_HRX,
FLM_ENABLE_OGA_HIPEP) are known, anything else is unknown, so
"defined(_WIN32) && defined(SOMETHING)" is still false on Linux and the
branch is Windows-only, while "defined(SOMETHING)" alone leaves both. A
branch is live on a variant unless its condition is false there and no
earlier branch of the same #if was true there.

Rules, per changed line (git diff -U0; a removed line is judged in the base
file, an added one in the head file):
  H  the line compiles on some Windows variant and on no Linux one: a hit on
     those Windows variants.
  G  the line is itself a condition naming a platform macro: no hit by
     itself. After the file, the unchanged lines of the two versions are
     aligned, and the file is a hit if one of them changed which Windows
     variants compile it (the edit moved code into or out of Windows).
     Any other changed conditional line (#else, #endif, else(), endif(),
     a condition on another macro) asks the same question after the file,
     and is judged as a line too.
  T  any other changed line naming a Windows-only API, header or MSVC flag
     (WIN_TOKENS), for code only a Windows CMake source list compiles. Not
     for vendored files.
  E12 CMakePresets.json: a changed line inside a preset whose name starts
     with "windows-".
A hit's kind says what Windows needs: "cpu-win" under the test paths (a
hosted Windows build of the CPU tests), "build" for vendored headers and
for a hunk whose changed lines are all #pragma warning, #pragma comment(lib)
or __declspec/attribute spellings (MSVC only compiles them), else "npu".

FLM_ENABLE_OGA_HIPEP is on in the XRT builds (win-build, lin-build
XRT-portable and debian/rules) and off with HRX: on win-xrt and lin-xrt,
off on the HRX variants. A hit on a line win-xrt compiles only with it on
(evaluated: a pseudo-variant, win-xrt without it, is carried beside the
four) also asks for the HIPEP job.

A macro #defined only inside Windows-only code and then tested by an #if
(a derived macro) counts as Windows for the rest of the file
(derived_macros).

hrx_only_hits asks another question of the same regions, for the NPU
scope's HRX gates (npu_scope.py): which changed lines compile on an HRX
package asked about and on no XRT package (the FLM_USE_HRX code), which
the HRX test jobs run and no XRT test job does, wherever the file is.

Standard library only.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

VARIANTS = ("lin-xrt", "lin-hrx", "win-xrt", "win-hrx")
ALL = frozenset(VARIANTS)
WINDOWS = frozenset(v for v in VARIANTS if v.startswith("win-"))
LINUX = ALL - WINDOWS
U = None  # unknown
# win-xrt built without FLM_ENABLE_OGA_HIPEP: evaluated beside the four, so
# a line win-xrt compiles and this does not is HIPEP code. Never reported.
NO_HIPEP = "win-xrt/no-hipep"
EVAL = VARIANTS + (NO_HIPEP,)
EVAL_ALL = frozenset(EVAL)
ENV = {v: {"WIN": v.startswith("win-"), "HRX": v.endswith("-hrx"),
           "HIPEP": not v.endswith("-hrx")} for v in VARIANTS}
ENV[NO_HIPEP] = {"WIN": True, "HRX": False, "HIPEP": False}

# The macros a C/C++ condition may test, and what each is on a variant.
# _MSC_VER is Windows: MSVC is the only Windows compiler CI uses. A build
# this repository never makes (macOS, BSD, the web) is false everywhere,
# so "_WIN32 || __APPLE__" is Windows-only. _IS_WINDOWS_ is not here: no
# file defines it, so its branches are unknown (manifest unknown_macros).
OS_WIN = frozenset({"_WIN32", "_WIN64", "WIN32", "_WINDOWS", "__WINDOWS__", "__MINGW32__", "__MINGW64__",
                    "__CYGWIN__", "_M_X64", "_M_AMD64", "_M_ARM64", "_M_ARM64EC", "_M_IX86",
                    "WINAPI_FAMILY", "_MSC_VER", "_MSC_FULL_VER"})
OS_LINUX = frozenset({"__linux__", "__linux", "linux", "__gnu_linux__", "__unix__", "__unix", "unix",
                      "_POSIX_VERSION", "__GLIBC__", "_LP64", "__LP64__"})
NO_BUILD = frozenset({"__APPLE__", "__MACH__", "__EMSCRIPTEN__", "__FreeBSD__"})
# The CMake option the XRT builds turn on (win-build, lin-build XRT-portable,
# and debian/rules); the HRX build stops with FATAL_ERROR when it is set
# (ENV "HIPEP").
OGA_HIPEP = "FLM_ENABLE_OGA_HIPEP"
WIN_HEADERS = (r"windows\.h|winsock2?\.h|ws2tcpip\.h|io\.h|direct\.h|process\.h|conio\.h|shlobj\.h"
               r"|tlhelp32\.h|psapi\.h|dxcore\.h|dxgi\.h|d3d12\.h|wbemidl\.h|comdef\.h|shellapi\.h"
               r"|winreg\.h|pdh\.h")


def t_and(a, b):
    if a is False or b is False:
        return False
    return True if a is True and b is True else U


def t_or(a, b):
    if a is True or b is True:
        return True
    return False if a is False and b is False else U


def t_not(a):
    return U if a is U else not a


def cpp_atom(name: str, env: dict, aliases: frozenset = frozenset(),
             unknown: frozenset = frozenset()):
    """defined(name), or name as a value, on one variant."""
    if name in unknown:
        return U
    if name in OS_WIN or name in aliases:
        return env["WIN"]
    if name in OS_LINUX:
        return not env["WIN"]
    if name in NO_BUILD:
        return False
    if name == "FLM_USE_HRX":
        return env["HRX"]
    if name == OGA_HIPEP:
        return env["HIPEP"]
    return U


CPP_TOKEN = re.compile(r"\s*(defined|__has_include|\(|\)|!|&&|\|\||==|!=|>=|<=|>|<"
                       r"|[A-Za-z_]\w*|\d\w*|<[^>]*>|\"[^\"]*\"|.)")


def cpp_eval(expr: str, env: dict, aliases: frozenset = frozenset(), unknown: frozenset = frozenset()):
    """Kleene value of an #if expression on one variant. A comparison
    (_MSC_VER >= 1900) is false when its left side is false there, else
    unknown; a function-like macro call is unknown."""
    expr = re.sub(r"/\*.*?\*/|//.*", "", expr)
    toks = [t for t in CPP_TOKEN.findall(expr) if t.strip()]
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        pos[0] += 1
        return toks[pos[0] - 1] if pos[0] - 1 < len(toks) else None

    def primary():
        t = take()
        if t is None:
            return U
        if t == "!":
            return t_not(primary())
        if t == "(":
            v = orx()
            if peek() == ")":
                take()
            return v
        if t == "defined":
            if peek() == "(":
                take()
                name = take()
                if peek() == ")":
                    take()
            else:
                name = take()
            return cpp_atom(name or "", env, aliases, unknown)
        if t == "__has_include":
            arg = ""
            if peek() == "(":
                take()
                while peek() not in (")", None):
                    arg += take()
                take()
            return env["WIN"] if re.search(r"^[<\"](" + WIN_HEADERS + r")[>\"]$", arg, re.I) else U
        if re.fullmatch(r"\d\w*", t):
            return t not in ("0", "0L", "0u", "0U")
        if re.fullmatch(r"[A-Za-z_]\w*", t):
            if peek() == "(":
                depth = 0
                while True:
                    x = take()
                    if x is None:
                        break
                    if x == "(":
                        depth += 1
                    elif x == ")":
                        depth -= 1
                        if depth == 0:
                            break
                return U
            return cpp_atom(t, env, aliases, unknown)
        return U

    def compare():
        v = primary()
        while peek() in ("==", "!=", ">=", "<=", ">", "<"):
            take()
            primary()
            v = False if v is False else U
        return v

    def andx():
        v = compare()
        while peek() == "&&":
            take()
            v = t_and(v, compare())
        return v

    def orx():
        v = andx()
        while peek() == "||":
            take()
            v = t_or(v, andx())
        return v

    try:
        return orx()
    except (IndexError, TypeError):
        return U


def cmake_eval(expr: str, env: dict, unknown: frozenset = frozenset()):
    """Kleene value of a CMake if() condition on one variant."""
    win, hrx = env["WIN"], env["HRX"]
    e = expr
    e = re.sub(r'"?\$?\{?CMAKE_(HOST_)?SYSTEM_NAME\}?"?\s+STREQUAL\s+"?Windows"?', " W ", e)
    e = re.sub(r'"?\$?\{?CMAKE_(HOST_)?SYSTEM_NAME\}?"?\s+STREQUAL\s+"?Linux"?', " L ", e)
    e = re.sub(r'"?\$?\{?CMAKE_(C|CXX)_COMPILER_ID\}?"?\s+STREQUAL\s+"?MSVC"?', " W ", e)
    e = re.sub(r"\b(CMAKE_HOST_WIN32|WIN32|MSVC|MINGW|CYGWIN|FLM_WIN_DEPS_PREFIX|FLM_XRT_WIN_XRT_ONLY)\b",
               " W ", e)
    e = re.sub(r"\b(UNIX|LINUX|CMAKE_HOST_UNIX)\b", " L ", e)
    e = re.sub(r"\bFLM_USE_HRX\b", " H ", e)
    e = re.sub(r"\b" + OGA_HIPEP + r"\b", " O ", e)
    toks = re.findall(r"\(|\)|\"[^\"]*\"|[^\s()]+", e)
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        pos[0] += 1
        return toks[pos[0] - 1] if pos[0] - 1 < len(toks) else None

    def unary():
        if peek() == "NOT":
            take()
            return t_not(unary())
        t = take()
        if t is None:
            return U
        if t == "(":
            v = orx()
            if peek() == ")":
                take()
            return v
        if t in ("EXISTS", "DEFINED", "TARGET", "IS_DIRECTORY", "COMMAND", "POLICY", "IS_ABSOLUTE"):
            take()
            return U
        if peek() in ("STREQUAL", "MATCHES", "EQUAL", "LESS", "GREATER", "LESS_EQUAL", "GREATER_EQUAL",
                      "VERSION_LESS", "VERSION_GREATER", "VERSION_EQUAL", "VERSION_LESS_EQUAL",
                      "VERSION_GREATER_EQUAL", "STRLESS", "STRGREATER", "IN_LIST"):
            take()
            take()
            return U
        if t in unknown:
            return U
        return {"W": win, "L": not win, "H": hrx, "O": env["HIPEP"]}.get(t, U)

    def andx():
        v = unary()
        while peek() == "AND":
            take()
            v = t_and(v, unary())
        return v

    def orx():
        v = andx()
        while peek() == "OR":
            take()
            v = t_or(v, andx())
        return v

    try:
        return orx()
    except (IndexError, TypeError):
        return U


@dataclass
class RegionMap:
    """Per line (1-based; index 0 unused): the variants that compile it,
    whether win-xrt compiles it only with FLM_ENABLE_OGA_HIPEP on, and
    whether the line is a condition directive itself."""
    sets: list = field(default_factory=lambda: [ALL])
    hipep: list = field(default_factory=lambda: [False])
    directive: list = field(default_factory=lambda: [False])

    def add(self, s: frozenset, directive: bool) -> None:
        """s: the live set over EVAL (NO_HIPEP included)."""
        self.sets.append(s & ALL)
        self.hipep.append("win-xrt" in s and NO_HIPEP not in s)
        self.directive.append(directive)

    def at(self, line: int) -> Optional[frozenset]:
        return self.sets[line] if 0 < line < len(self.sets) else None


def _live(vals: dict, parent: frozenset, taken: Optional[dict] = None) -> frozenset:
    return frozenset(v for v in parent if vals[v] is not False and (taken is None or taken[v] is not True))


CPP_DIRECTIVE = re.compile(r"^\s*#\s*(ifdef|ifndef|if|elifdef|elifndef|elif|else|endif)\b(.*)$")
CPP_DEFINE = re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)")


def _strip_block_comments(lines: list) -> list:
    """The lines with /* ... */ comments blanked, spanning lines too."""
    out, inside = [], False
    for line in lines:
        text, i, res = line, 0, ""
        while i < len(text):
            if inside:
                end = text.find("*/", i)
                if end < 0:
                    i = len(text)
                    break
                inside, i = False, end + 2
                continue
            start = text.find("/*", i)
            if start < 0:
                res += text[i:]
                break
            res += text[i:start] + " "
            inside, i = True, start + 2
        out.append(res)
    return out


def cpp_regions(lines: list, aliases: frozenset = frozenset(), unknown: frozenset = frozenset(),
                defines: Optional[list] = None) -> RegionMap:
    """The RegionMap of a C/C++ file. Backslash continuations of a directive
    belong to it. defines, when a list, collects (name, variants) for each
    #define."""
    code = _strip_block_comments(lines)
    out = RegionMap()
    stack: list = []  # [parent set, taken per variant]
    cur = EVAL_ALL
    i = 0
    while i < len(code):
        text = code[i]
        span = 1
        while text.rstrip().endswith("\\") and i + span < len(code):
            text = text.rstrip()[:-1] + " " + code[i + span]
            span += 1
        m = CPP_DIRECTIVE.match(text)
        if not m:
            if defines is not None:
                d = CPP_DEFINE.match(text)
                if d:
                    defines.append((d.group(1), cur & ALL))
            for _ in range(span):
                out.add(cur, False)
            i += span
            continue
        kind, rest = m.group(1), m.group(2).strip()
        name = rest.split()[0] if rest.split() else ""
        if kind in ("ifdef", "elifdef"):
            expr = f"defined({name})"
        elif kind in ("ifndef", "elifndef"):
            expr = f"!defined({name})"
        else:
            expr = rest
        if kind in ("if", "ifdef", "ifndef"):
            vals = {v: cpp_eval(expr, ENV[v], aliases, unknown) for v in EVAL}
            stack.append([cur, dict(vals)])
            for _ in range(span):
                out.add(cur, True)
            cur = _live(vals, cur)
        elif kind in ("elif", "elifdef", "elifndef", "else") and stack:
            parent, taken = stack[-1]
            vals = {v: True if kind == "else" else cpp_eval(expr, ENV[v], aliases, unknown) for v in EVAL}
            for _ in range(span):
                out.add(parent, True)
            cur = _live(vals, parent, taken)
            for v in EVAL:
                taken[v] = t_or(taken[v], vals[v])
        elif kind == "endif" and stack:
            parent, _ = stack.pop()
            for _ in range(span):
                out.add(parent, True)
            cur = parent
        else:
            for _ in range(span):
                out.add(cur, True)
        i += span
    return out


def derived_macros(lines: list, unknown: frozenset = frozenset()) -> frozenset:
    """Macros #defined only inside Windows-only code and tested by an
    #if/#ifdef after the first #define: Windows aliases for the rest of the
    file (E10). The "#ifndef NOMINMAX / #define NOMINMAX" guard around a
    define is not a use."""
    defines: list = []
    cpp_regions(lines, unknown=unknown, defines=defines)
    sites: dict = {}
    for name, s in defines:
        sites.setdefault(name, []).append(s)
    candidates = {n for n, ss in sites.items()
                  if all(s and windows_only(s) for s in ss)
                  and n not in OS_WIN | OS_LINUX | NO_BUILD | {"FLM_USE_HRX", OGA_HIPEP}}
    if not candidates:
        return frozenset()
    used, defined = set(), set()
    for text in _strip_block_comments(lines):
        d = CPP_DEFINE.match(text)
        if d:
            defined.add(d.group(1))
            continue
        m = CPP_DIRECTIVE.match(text)
        if m and m.group(1) not in ("else", "endif"):
            used |= set(re.findall(r"[A-Za-z_]\w*", m.group(2))) & candidates & defined
    return frozenset(used)


CMAKE_DIRECTIVE = re.compile(r"^\s*(if|elseif|else|endif)\s*\((.*)$", re.I)


def cmake_regions(lines: list, unknown: frozenset = frozenset()) -> RegionMap:
    """The RegionMap of a CMake file; an if( spanning lines is joined."""
    code = [re.sub(r"(^|\s)#.*$", "", line) for line in lines]
    out = RegionMap()
    stack: list = []
    cur = EVAL_ALL
    i = 0
    while i < len(code):
        text = code[i]
        m = CMAKE_DIRECTIVE.match(text)
        if not m:
            out.add(cur, False)
            i += 1
            continue
        span = 1
        while text.count("(") > text.count(")") and i + span < len(code):
            text += " " + code[i + span]
            span += 1
        m = CMAKE_DIRECTIVE.match(text)
        kind, body = m.group(1).lower(), m.group(2)
        body = body[: body.rfind(")")] if ")" in body else body
        if kind == "if":
            vals = {v: cmake_eval(body, ENV[v], unknown) for v in EVAL}
            stack.append([cur, dict(vals)])
            for _ in range(span):
                out.add(cur, True)
            cur = _live(vals, cur)
        elif kind in ("elseif", "else") and stack:
            parent, taken = stack[-1]
            vals = {v: True if kind == "else" else cmake_eval(body, ENV[v], unknown) for v in EVAL}
            for _ in range(span):
                out.add(parent, True)
            cur = _live(vals, parent, taken)
            for v in EVAL:
                taken[v] = t_or(taken[v], vals[v])
        elif kind == "endif" and stack:
            parent, _ = stack.pop()
            for _ in range(span):
                out.add(parent, True)
            cur = parent
        else:
            for _ in range(span):
                out.add(cur, True)
        i += span
    return out


MAKE_DIRECTIVE = re.compile(r"^\s*(ifeq|ifneq|ifdef|ifndef|else|endif)\b(.*)$")


def _make_value(kind: str, rest: str, env: dict):
    if "Windows_NT" in rest and "OS" in rest and kind in ("ifeq", "ifneq"):
        return env["WIN"] if kind == "ifeq" else not env["WIN"]
    return U


def make_regions(lines: list) -> RegionMap:
    """The RegionMap of a Makefile: only ifeq/ifneq ($(OS),Windows_NT) is
    known (and "else ifeq ...")."""
    out = RegionMap()
    stack: list = []
    cur = EVAL_ALL
    for line in lines:
        m = MAKE_DIRECTIVE.match(line)
        if not m:
            out.add(cur, False)
            continue
        kind, rest = m.group(1), m.group(2)
        if kind in ("ifeq", "ifneq", "ifdef", "ifndef"):
            vals = {v: _make_value(kind, rest, ENV[v]) for v in EVAL}
            stack.append([cur, dict(vals)])
            out.add(cur, True)
            cur = _live(vals, cur)
        elif kind == "else" and stack:
            parent, taken = stack[-1]
            inner = MAKE_DIRECTIVE.match(rest.strip())
            if inner and inner.group(1) in ("ifeq", "ifneq", "ifdef", "ifndef"):
                vals = {v: _make_value(inner.group(1), inner.group(2), ENV[v]) for v in EVAL}
            else:
                vals = {v: True for v in EVAL}
            out.add(parent, True)
            cur = _live(vals, parent, taken)
            for v in EVAL:
                taken[v] = t_or(taken[v], vals[v])
        elif kind == "endif" and stack:
            parent, _ = stack.pop()
            out.add(parent, True)
            cur = parent
        else:
            out.add(cur, True)
    return out


def presets_regions(lines: list) -> RegionMap:
    """CMakePresets.json: a line inside a preset object whose "name" starts
    with "windows-" is Windows-only (both runtimes); every other line is
    shared (E12)."""
    out = RegionMap()
    opens: list = []  # per open object: [start line index, name or None]
    names: dict = {}
    # First pass: the name of every object, by the index of its opening line.
    for idx, line in enumerate(lines):
        for ch in re.sub(r'"(?:[^"\\]|\\.)*"', '""', line):
            if ch == "{":
                opens.append(idx)
            elif ch == "}" and opens:
                opens.pop()
        m = re.search(r'"name"\s*:\s*"([^"]*)"', line)
        if m and opens:
            names.setdefault(opens[-1], m.group(1))
    opens = []
    for idx, line in enumerate(lines):
        inside = [names.get(o) for o in opens]
        for ch in re.sub(r'"(?:[^"\\]|\\.)*"', '""', line):
            if ch == "{":
                opens.append(idx)
                inside.append(names.get(idx))
            elif ch == "}" and opens:
                opens.pop()
        named = [n for n in inside if n]
        win = bool(named) and named[-1].startswith("windows-")
        out.add(WINDOWS | {NO_HIPEP} if win else EVAL_ALL, False)
    return out


CPP_FILE = re.compile(r"\.(c|cc|cpp|cxx|h|hh|hpp|hxx|inl|ipp|tcc)$", re.I)
CMAKE_FILE = re.compile(r"(^|/)CMakeLists\.txt$|\.cmake(\.in)?$")
MAKE_FILE = re.compile(r"(^|/)(Makefile|GNUmakefile)$|\.mk$")
PRESETS_FILE = re.compile(r"(^|/)CMakePresets\.json$")


def language(path: str) -> Optional[str]:
    if CPP_FILE.search(path):
        return "cpp"
    if CMAKE_FILE.search(path):
        return "cmake"
    if MAKE_FILE.search(path):
        return "make"
    if PRESETS_FILE.search(path):
        return "presets"
    return None


def regions(path: str, lines: list, unknown: frozenset = frozenset()) -> Optional[RegionMap]:
    lang = language(path)
    if lang == "cpp":
        return cpp_regions(lines, derived_macros(lines, unknown), unknown)
    if lang == "cmake":
        return cmake_regions(lines, unknown)
    if lang == "make":
        return make_regions(lines)
    if lang == "presets":
        return presets_regions(lines)
    return None


def windows_only(s: frozenset) -> bool:
    return bool(s & WINDOWS) and not s & LINUX


def linux_only(s: frozenset) -> bool:
    return bool(s & LINUX) and not s & WINDOWS


# T: Windows-only APIs, headers and MSVC flags on a changed line outside a
# Windows-only region. Not a bare BOOL: CMake's "CACHE BOOL" would match.
WIN_TOKENS = re.compile(
    r"#\s*include\s*[<\"](" + WIN_HEADERS + r")[>\"]"
    r"|\b(WINAPI|HANDLE|HMODULE|HINSTANCE|HKEY|DWORD|LPCWSTR|LPWSTR|LPCSTR"
    r"|CreateFile[AW]?|CreateProcess[AW]?|CreateEvent[AW]?|CreateMutex[AW]?|CreateNamedPipe[AW]?"
    r"|WaitForSingleObject|WaitForMultipleObjects|CloseHandle|DuplicateHandle|TerminateProcess"
    r"|GetExitCodeProcess|FormatMessage[AW]?|LoadLibrary(Ex)?[AW]?|GetProcAddress|FreeLibrary"
    r"|GetModuleFileName[AW]?|GetModuleHandle[AW]?|SetConsoleCtrlHandler|SetConsoleOutputCP"
    r"|MultiByteToWideChar|WideCharToMultiByte|CommandLineToArgvW|GetCommandLineW"
    r"|_wfopen|_wfopen_s|_wopen|_wstat|_wgetenv|_wsystem|_wpopen|_setmode|_get_osfhandle|_open_osfhandle"
    r"|SHGetKnownFolderPath|RegOpenKeyEx[AW]?|RegQueryValueEx[AW]?|LockFileEx|UnlockFileEx"
    r"|WSAStartup|WSACleanup|closesocket|ioctlsocket"
    r"|__declspec|__stdcall|_CRT_SECURE_NO_WARNINGS|NOMINMAX|WIN32_LEAN_AND_MEAN)\b"
    r"|\$<PLATFORM_ID:Windows>|\$<C(XX)?_COMPILER_ID:MSVC>|/Zc:\w+|/arch:AVX\w*|/bigobj\b|/utf-8\b|/EHsc\b")
# Lines MSVC alone acts on: a hunk made only of these is a build check.
BUILD_ONLY_LINE = re.compile(
    r"^\s*(#\s*pragma\s+(warning|comment\s*\(\s*lib)\b"
    r"|#\s*define\s+\w+\s+(__declspec\s*\(|__attribute__\s*\(\()"
    r"|\[\[[^\]]*\]\]\s*$|__declspec\s*\([^)]*\)\s*$)")
PLATFORM_NAME = re.compile(
    r"\b(_WIN32|_WIN64|WIN32|_WINDOWS|__WINDOWS__|_MSC_VER|_MSC_FULL_VER|__MINGW\d\d__|__CYGWIN__|MSVC|MINGW"
    r"|CYGWIN|CMAKE_HOST_WIN32|Windows_NT|Windows|FLM_USE_HRX|FLM_ENABLE_OGA_HIPEP|__linux__|UNIX|LINUX)\b"
    r"|__has_include")
GUARD_LINE = re.compile(r"^\s*(#\s*(if|ifdef|ifndef|elif|elifdef|elifndef)\b|(if|elseif)\s*\(|ifeq\b|ifneq\b)",
                        re.I)
# A removed and an added line this long (comments and spaces dropped) with
# the same text are one line moved; shorter ones ("}", "break;") are not.
MOVED_MIN = 8
# Any conditional line, per language: editing one (an #else or #endif moved,
# a condition on another macro) can move code into or out of Windows too.
CONDITIONAL_LINE = {
    "cpp": re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|elifdef|elifndef|else|endif)\b"),
    "cmake": re.compile(r"^\s*(if|elseif|else|endif)\s*\(", re.I),
    "make": re.compile(r"^\s*(ifeq|ifneq|ifdef|ifndef|else|endif)\b"),
}


@dataclass
class Hit:
    path: str
    rule: str          # H, G, T or E12 (ci_select.py's: P a path rule, U a change it cannot read)
    variants: frozenset
    kind: str          # npu, build or cpu-win
    hipep: bool
    where: str         # "old:12" / "new:40" / a note

    def line(self) -> str:
        extra = " +HIPEP" if self.hipep else ""
        return (f"{self.path}:{self.where} {self.rule} -> {','.join(sorted(self.variants))} "
                f"({self.kind}{extra})")


HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_diff(diff: str) -> dict:
    """git diff -U0 text -> {path: [hunk, ...]}, a hunk being a list of
    (side, line number, text) with side "-" (base) or "+" (head). A deleted
    file is listed under its old path."""
    out: dict = {}
    path = minus = None
    old = new = 0
    hunk: Optional[list] = None
    for line in diff.splitlines():
        if line.startswith("diff --git"):
            path = minus = None
            hunk = None
            continue
        if line.startswith("--- "):
            minus = line[6:] if line.startswith("--- a/") else None
            continue
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else minus
            if path is not None:
                out.setdefault(path, [])
            continue
        m = HUNK.match(line)
        if m and path is not None:
            old, new = int(m.group(1)), int(m.group(3))
            hunk = []
            out[path].append(hunk)
            continue
        if hunk is None or path is None:
            continue
        if line.startswith("-"):
            hunk.append(("-", old, line[1:]))
            old += 1
        elif line.startswith("+"):
            hunk.append(("+", new, line[1:]))
            new += 1
    return out


def _strip_comment(text: str, lang: str) -> str:
    if lang in ("cmake", "make"):
        return re.sub(r"(^|\s)#.*$", "", text)
    return re.sub(r"//.*|/\*.*?\*/", "", text)


def _unchanged_pairs(old: list, new: list, hunks: list) -> list:
    """(old index, new index) of the lines the diff leaves alone, 0-based:
    the lines outside the hunks, in order. If the hunks do not fit the two
    texts, difflib's alignment instead."""
    gone = {n for hunk in hunks for side, n, _ in hunk if side == "-"}
    came = {n for hunk in hunks for side, n, _ in hunk if side == "+"}
    keep_old = [i for i in range(len(old)) if i + 1 not in gone]
    keep_new = [j for j in range(len(new)) if j + 1 not in came]
    if len(keep_old) == len(keep_new) and all(old[i] == new[j] for i, j in zip(keep_old, keep_new)):
        return list(zip(keep_old, keep_new))
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    return [(a + k, b + k) for a, b, size in matcher.get_matching_blocks() for k in range(size)]


def _membership_changed(old: list, new: list, old_map: RegionMap, new_map: RegionMap, hunks: list) -> list:
    """(old line, new line, Windows variants gained or lost) for the lines
    both versions hold whose Windows variants differ (G)."""
    out = []
    for a, b in _unchanged_pairs(old, new, hunks):
        o, n = old_map.at(a + 1), new_map.at(b + 1)
        if o is None or n is None or new_map.directive[b + 1] or not new[b].strip():
            continue
        if (o & WINDOWS) != (n & WINDOWS):
            out.append((a + 1, b + 1, (o ^ n) & WINDOWS))
    return out


def analyze(path: str, hunks: list, old_lines: Optional[list], new_lines: Optional[list],
            kind_of: Callable[[str], Optional[str]] = lambda p: None,
            vendored: Callable[[str], bool] = lambda p: False,
            unknown: frozenset = frozenset()) -> list:
    """The hits of one file's hunks (parse_diff) against its base and head
    lines (None: the file is absent on that side). kind_of gives a forced
    kind for a path (the test paths: "cpu-win"), vendored whether the path
    is a vendored header (kind "build", no T)."""
    lang = language(path)
    if lang is None:
        return []
    old_map = regions(path, old_lines, unknown) if old_lines is not None else None
    new_map = regions(path, new_lines, unknown) if new_lines is not None else None
    forced = kind_of(path) or ("build" if vendored(path) else None)
    hits: list = []
    guard_edited = False
    # Changed lines by their text, with the Windows variants that compile
    # them: the same line removed on one side and added on the other is
    # code moved, which git may show instead of the conditional line.
    removed: dict = {}
    added: dict = {}
    for hunk in hunks:
        changed = [t for _, _, t in hunk if _strip_comment(t, lang).strip()]
        build_hunk = bool(changed) and all(BUILD_ONLY_LINE.match(t) for t in changed)
        for side, number, text in hunk:
            rmap = old_map if side == "-" else new_map
            s = rmap.at(number) if rmap is not None else None
            where = f"{'old' if side == '-' else 'new'}:{number}"
            key = _strip_comment(text, lang).strip()
            if s is not None and len(key) >= MOVED_MIN and lang != "presets":
                (removed if side == "-" else added).setdefault(key, []).append((s & WINDOWS, where))
            if lang != "presets" and GUARD_LINE.match(text) and PLATFORM_NAME.search(text):
                guard_edited = True
                continue
            if lang in CONDITIONAL_LINE and CONDITIONAL_LINE[lang].match(text):
                guard_edited = True
            if s is not None and not s:
                continue  # compiled nowhere (#if 0, an unknown dead guard)
            if s is not None and windows_only(s):
                kind = forced or ("build" if build_hunk else "npu")
                hits.append(Hit(path, "E12" if lang == "presets" else "H", s & WINDOWS, kind,
                                rmap.hipep[number], where))
                continue
            if lang in ("cpp", "cmake") and not vendored(path):
                token = WIN_TOKENS.search(_strip_comment(text, lang))
                if token:
                    hits.append(Hit(path, "T", WINDOWS, forced or "npu", False, f"{where} {token.group(0)}"))
    if guard_edited and old_map is not None and new_map is not None:
        moved = _membership_changed(old_lines, new_lines, old_map, new_map, hunks)
        if moved:
            variants = frozenset().union(*(m[2] for m in moved))
            hits.append(Hit(path, "G", variants, forced or "npu", False,
                            f"old:{moved[0][0]}->new:{moved[0][1]} ({len(moved)} unchanged line(s) moved)"))
    if not any(h.rule == "G" for h in hits):
        for key in sorted(removed.keys() & added.keys()):
            pair = next(((o, n) for o in removed[key] for n in added[key] if o[0] != n[0]), None)
            if pair:
                hits.append(Hit(path, "G", pair[0][0] ^ pair[1][0], forced or "npu", False,
                                f"{pair[0][1]}->{pair[1][1]} (a line moved into or out of Windows)"))
                break
    return hits


# ---------------------------------------------------------------------------
# HRX-only lines, for the NPU scope's HRX gates (npu_scope.py
# hrx_only_lines): a changed line that only HRX packages compile (the
# FLM_USE_HRX regions: in src/CMakeLists.txt the hrx package, its link and
# MSVC's configuration of its imported target, in main.cpp and the model
# frontends the HRX paths) reaches the HRX test jobs however shared its file
# is, and no XRT test job runs it.

XRT = frozenset({"lin-xrt", "win-xrt"})
WIN_HRX = frozenset({"win-hrx"})


def hrx_only(s: Optional[frozenset], packages: frozenset = WIN_HRX) -> bool:
    """Whether a line compiled on the variants s compiles on one of the HRX
    packages asked about (Windows HRX's by default) and on neither XRT
    package."""
    return bool(s) and bool(s & packages) and not s & XRT


def hrx_only_hits(diff: str, show: Callable[[str, str], Optional[str]], unknown: Iterable[str] = (),
                  packages: frozenset = WIN_HRX) -> list:
    """The HRX-only changed lines of a git diff -U0 (parse_diff), for the
    HRX packages asked about (hrx_only), at most one Hit per file: rule X, a
    changed C/C++, CMake or Makefile line (a removed one judged in the base
    file, an added one in the head file) that hrx_only says is; rule G, a
    file whose edited condition moved unchanged lines into or out of that
    set; rule U, a hunk whose side show() cannot give (absent or binary
    where the diff has lines), so its lines are unknown. show(side, path) as
    for analyze_diff."""
    unknown = frozenset(unknown)
    hits: list = []
    for path, hunks in parse_diff(diff).items():
        lang = language(path)
        if lang not in CONDITIONAL_LINE or not hunks:
            continue
        old, new = show("base", path), show("head", path)
        old_lines = old.splitlines() if old is not None else None
        new_lines = new.splitlines() if new is not None else None
        maps = {"-": regions(path, old_lines, unknown) if old_lines is not None else None,
                "+": regions(path, new_lines, unknown) if new_lines is not None else None}
        hit, guard_edited = None, False
        for hunk in hunks:
            for side, number, text in hunk:
                where = f"{'old' if side == '-' else 'new'}:{number}"
                s = maps[side].at(number) if maps[side] is not None else None
                if s is None:
                    hit = hit or Hit(path, "U", packages, "npu", False,
                                     f"{where} (its {'base' if side == '-' else 'head'} side cannot be read)")
                    continue
                if CONDITIONAL_LINE[lang].match(text):
                    guard_edited = True
                if hrx_only(s, packages):
                    hit = hit or Hit(path, "X", s & ALL, "npu", False, where)
        if hit is None and guard_edited and maps["-"] is not None and maps["+"] is not None:
            moved = [(a + 1, b + 1) for a, b in _unchanged_pairs(old_lines, new_lines, hunks)
                     if hrx_only(maps["-"].at(a + 1), packages) != hrx_only(maps["+"].at(b + 1), packages)
                     and new_lines[b].strip() and not maps["+"].directive[b + 1]]
            if moved:
                hit = Hit(path, "G", packages, "npu", False,
                          f"old:{moved[0][0]}->new:{moved[0][1]}, {len(moved)} unchanged line(s)")
        if hit:
            hits.append(hit)
    return hits


def analyze_diff(diff: str, show: Callable[[str, str], Optional[str]],
                 kind_of: Callable[[str], Optional[str]] = lambda p: None,
                 vendored: Callable[[str], bool] = lambda p: False,
                 unknown: Iterable[str] = ()) -> list:
    """Every hit of a git diff -U0 (parse_diff). show(side, path) gives a
    file's text on "base" or "head", None where it is absent or binary."""
    unknown = frozenset(unknown)
    hits: list = []
    for path, hunks in parse_diff(diff).items():
        if language(path) is None or not hunks:
            continue
        old, new = show("base", path), show("head", path)
        hits += analyze(path, hunks, old.splitlines() if old is not None else None,
                        new.splitlines() if new is not None else None, kind_of, vendored, unknown)
    return hits

