# Contributing to FastFlowLM

## Build

Clone **recursively** — the `third_party/tokenizers-cpp` submodule is required and a
non-recursive clone will not build.

```bash
git clone --recursive https://github.com/ROCm/FastFlowLM.git
cd FastFlowLM/src
cmake --preset linux-default     # or windows-default / windows-vs18
cmake --build build
```

Needs CMake ≥ 3.22, a C++20 compiler, and Ninja (recommended). Linux system packages are
listed in [docs/linux-getting-started.md](docs/linux-getting-started.md). Always configure
through a preset — `FLM_VERSION` and `NPU_VERSION` are required and the presets supply them.

**Rebuild fully after pulling.** Commits routinely refresh `.xclbin` kernels and prebuilt
engine libraries without touching a single source line, so a `git diff` that looks empty can
still change behavior. Delete `src/build` when in doubt.

## Pull requests

Open a PR against `main`. Use Conventional Commits — `feat:`, `fix:`, `docs:`, `chore:`,
`ci:`, `refactor:` — with an optional scope like `chore(hrx):`. No sign-off needed.

Always add **`@zaneni6`** as a reviewer on every PR (`gh pr edit <number> --add-reviewer zaneni6`,
also configured via `.github/CODEOWNERS`).

Working in `flm-dev-kit/`? Read [flm-dev-kit/AGENTS.md](flm-dev-kit/AGENTS.md) first.

Rebase before pushing, and match the surrounding code (files use `/// \file`, `/// \brief`
Doxygen headers). Don't edit vendored code: `src/include/nlohmann/`, `src/include/minja/`,
`third_party/`.

CI must pass: Windows portable + MSI + HRX, Linux portable + HRX, and a four-distro `.deb`
matrix.

To choose the models the NPU tests run, put a line in the PR description such as
`Test models: qwen3.5:2b, d3:edge`. CI then tests exactly those models, and any model the PR
adds, in the suites your change reaches, instead of its own pick; a comment on the PR lists what
of that pick the line leaves untested, with the model that would cover it. A model that is not in
`src/model_list.json` fails the run. Of several models of one family on the line, the first runs
the whole OpenAI API contract (the `api` suite) and the later ones a part of it: their core cases,
or only the response-shape checks for a model the nightly tests in full. A model your PR adds,
gives new weights or whose catalog entry it edits, and a draft model, keep the whole contract. So
list first the model your change targets, or mark another one for the whole contract too:
`Test models: qwen3.5:2b, qwen3.5:4b (full api)`. The merge queue tests the same list, in the same
order with the same marks, so after editing the line, re-run the PR's checks with **Re-run all
jobs** (re-running failed jobs keeps the list the run read) before queueing it. Details: the NPU
test [README](.github/script/npu_test/README.md).

## Gotchas

**Never edit `src/lib/xrt/`, `src/lib/hrx/` or `src/xclbins/` by hand.** The engine libraries
and NPU kernels there come from the dev kit (`flm-dev-kit/`), and a pull request commits exactly
the files its own CI run built, staged into its product builds and tested on the NPU: change the
dev-kit source and push; CI builds it, stages it into every product build and runs the product
NPU tests on those packages; while the branch lacks those files, the required check fails with
"Dev-kit swap pending" and the command to run: `python .github/script/ci/devkit_swap.py fetch
--run <id>` on a clean checkout of the tested commit, then push the swap commit it makes; CI
checks its hashes against that run and skips the NPU tests for it. Make the swap after your last
dev-kit source change: a later push that changes no dev-kit source (a review fix, a merge of main)
tests the committed files, one that only merges main with no hand edit or changes docs or CI unit
tests tests nothing again (the swap's verdict carries over), but one that changes dev-kit source
needs a new run and a new fetch. Steps, conditions
and the full refresh: "Prebuilt binaries" in [flm-dev-kit/AGENTS.md](flm-dev-kit/AGENTS.md).

**Adding a model?** Add its dev-kit source (engine under `flm-dev-kit/FLM_DLL/detail/`,
kernels under `flm-dev-kit/FLM_Xclbin/`) with its `engines.json` and `kernel_assignment.json`
entries, its `src/model_list.json` entry and `src/model_info.json` records (one for each file in
its `files`, none for the model card `README.md`, `LICENSE` or any other file it does not
download) and the engine's line in `FLM_ENGINE_LINK_LIBS` (`src/CMakeLists.txt`), but no engine
table row (`.github/script/ci/changes.py` reads the families an engine and a frontend serve from
`engines.json` and the `builtin_frontends.cpp` registrations), nothing under
`src/lib/` or `src/xclbins/` and no change to the NPU test harness (`.github/script/npu_test/`,
which goes in a pull request of its own: a swap cannot come with it; a new family needs no entry
there, except one that reasons even when asked not to, whose `ALWAYS_THINKS_FAMILIES` line in
`plan.py` lands first). CI builds the
engine for both NPU backends and the kernels, stages them into the product builds (which then
link the new engine), tests the model, and says "Dev-kit swap pending"; fetch and push as above.
The walkthrough: "Adding a model" in [flm-dev-kit/AGENTS.md](flm-dev-kit/AGENTS.md).

**Adding a docs page?** It's invisible until you add it to the hardcoded `docs_nav` list in
`docs/_config.yml` — the sidebar is not generated from front matter. Give the URL a trailing
slash; the active-page highlight is an exact match on `page.url`.

**Updating benchmark docs (`docs/docs/benchmarks/*_results.md`)?** Keep every page concise,
simple, and latest-only:
- Show only the latest benchmark numbers per model and hardware. Remove "Before" / "After" rows,
  legacy commented-out tables, old pre-release commit hashes, and low-level implementation prose.
- Start with the YAML front matter, a short `> **Note:**` listing the test system(s), FLM version,
  power mode, and a brief variant legend when a family has multiple variants (e.g., base, lowmem,
  `-dflash2`).
- Use compact tables grouped by hardware/model, merge Mid/High image resolution tables into one
  table, and combine small Decode/Prefill/TTFT tables where clearer. Keep essential practical
  notes (RAM limits, context caps, cold/warm cache, accuracy summary) as short bullets.

## Bug reports

Include your OS, NPU driver version, `flm version` and `flm validate` output, and the command
that failed. Most startup failures are driver-version related — the docs recommend a newer
driver than the binary enforces, so report the version you actually have.

## Licensing

All of FastFlowLM is MIT, including the NPU kernel binaries in `src/xclbins/` and `src/lib/hrx/`.
CI builds them from the dev kit (`flm-dev-kit/`), and they are committed only through the swap
flow under Gotchas.
