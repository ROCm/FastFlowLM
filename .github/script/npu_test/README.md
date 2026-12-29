# NPU tests

Tests one FastFlowLM package on an NPU machine, in server mode: it starts
`flm serve` with the flags each suite needs, drives it over HTTP, and writes a
report. Python 3.9+ standard library only, so a runner needs nothing installed.

CI runs it from `.github/workflows/build-and-test.yml` through the
`.github/actions/npu-test` action, once per package (XRT and HRX portable, the
Ubuntu 24.04 .deb, the MSI, the models-from-source builds), and once per kind
of GPU machine for the Windows XRT zip's GPU models (Test Windows HIPEP; see
[HIPEP machines](#hipep-machines)).

## Running it

From `.github/script`:

```bash
python3 -m npu_test --flm-bin /path/to/flm --label my-machine --tier pr
python3 -m npu_test --flm-bin flm --label dev --suites chat --models qwen3:0.6b,llama3.2:1b
```

| Option | Meaning |
|---|---|
| `--tier install\|pr\|full` | How much to run; see below |
| `--suites a,b` | Only these suites (default: all) |
| `--models a,b` | Restrict every suite to these model ids |
| `--backend oga-hipep` | Test this GPU backend's models instead of the NPU models: one per family, every one on the `full` tier |
| `--max-model-gb GB` | Skip the models larger than this (catalog size), which the runner's memory cannot hold, `--required-models` too (default 0, no limit) |
| `--families a,b` | Families a change touches; the pr tier tests all their models (with `--backend`, the model of each family it tests only when touched) |
| `--one-model-families a,b` | Families a change reaches only through code every model of them runs, their frontend or engine (`changes.py` `one_model_families`): the pr tier tests one model of each (`PR_CHAT`'s pick, else the smallest), not every one |
| `--kernel-models a,b` | Models a change's kernels run on (`changes.py` `kernel_models`, or `devkit_stage.py`'s for the kernels it stages: for each changed kernel output, the smallest model that loads it, unless a model the run tests anyway does): the pr tier requires each as it is, as `--required-models`, in place of its family's `--one-model-families` model (one of a family in `--families` runs in full); another tier, `--models` and `--backend` require every one |
| `--required-models a,b` | Models a change adds (with `--backend`, adds, republishes or moves onto it): tested on every tier (even past `--models`), downloaded whatever their size, and a failure if the package does not list them or they do not download |
| `--required-pull-budget MINUTES` | Time for downloading the `--required-models`, all together (default 420) |
| `--asr-full` | The whole ASR evaluation set on the pr tier, and with `--panel server` or `http` chat-audio on `gemma4-it:e4b` and `gemma4-it:12b` too (`plan.py` `ASR_CHAT_SPEECH`). Without it a pull request that runs one of those panels sends audio to `gemma4-it:e2b` alone, besides the models of a gemma4e or gemma4-12b change, so a break only those two would show fails the nightly instead, as its merge queue entry runs the same panel (`changes.py` gives the stand-in panel, `model`, only without it) |
| `--api-modules a,b` | API test modules a change adds or edits (`changes.py` `api_modules`): on the pr tier the `api` suite runs every case of theirs but the `manual` ones, whatever its tier, and of the `run_all.py` modules that import from them |
| `--api-line a,b+api` | A pull request's Test models line for the `api` suite (`changes.py` `test_models_api`): its models in order, `+api` after one that keeps the whole contract (marked `(full api)`, or added, with new weights or an edited catalog entry); on the pr tier the later models of a family but draft models run a part of it (see the Test models line below) |
| `--api-extra-core a,b` | Chat models the `api` suite runs after its own, on any tier, with their core cases and the `--sensitive` ones; a model the backend does not serve (any, with `--backend`) or the suite runs anyway is left out, and the log header names each it leaves out, with why |
| `--asr-expected-key KEY` | Check WER against this row of `assets/asr_eval/expected.json` |
| `--pull-budget MINUTES` | Time for downloading missing models, all together (default 30 on `install`/`pr`, else no limit; 0 for no limit) |
| `--output-dir DIR` | Where `results.json`, `summary.md` and the server logs go |

Models live in `$FLM_MODEL_PATH`. Before any suite, the run pulls the models
it will use that `flm list --json` reports as not installed (`flm pull`, one
`setup`/`pull` case each, smallest download first), so a download counts
against no request's timeout: `flm serve` would otherwise download inside the
request that names the model, and every request behind it would wait out its
own timeout. A model that does not pull is not tested. On the `install` and
`pr` tiers the downloads share a 30-minute budget (`--pull-budget MINUTES`, 0
for no limit), so a model new to the catalog cannot spend a job's time limit
on one runner; a model the budget leaves undownloaded is a warning and goes
untested on that runner. The `full` tier and `--backend` runs wait for every
download.
The models a change adds or republishes (`--required-models`, from
`changes.py`'s `new_models` in CI; for Test Windows HIPEP its `hipep_models`,
the oga-hipep entries with weights no runner has yet) are pulled first and outside
that budget, with 7 hours for all of them (`--required-pull-budget MINUTES`),
so a new model is tested however large it is; one left undownloaded is a
failure. The kernel picks (`--kernel-models`) are required models too (one
the package does not list is a `setup`/`kernel model` warning). Build
and Test gives its test jobs 600 minutes when a change adds one, or has
kernel models. A required model larger than `--max-model-gb` is a `setup`/`size` skip,
not a failure: a HIPEP machine without that limit tests it. A model whose
reasoning needs a larger budget (`REASONING_BUDGETS` in `plan.py`: `step3.5`,
`muse-glimmer1.5`)
gets 120 minutes for its `run_all.py` rather than 30, and a Test Windows HIPEP
job that tests one two hours more (`hipep_machines.py`'s `minutes`).

A `--backend` run pulls every model it tests, which also checks their files
against the pinned hashes: minutes per oga-hipep package, 14 for the 124 GB
one. So once a pull succeeds, `model_cache.py` stamps the model in
`$FLM_MODEL_PATH/npu-test-verified`, with its pins in the catalog (Hugging Face
revision, files, file sources) and the size and modification time of each of
its files. A later run does not pull a model while `flm list` calls it
installed and neither its pins nor its files changed; its `setup`/`pull` case
says so. A new revision in the catalog, or a file changed on the runner, pulls
it again, which downloads what changed and verifies the rest. An entry pinned
to a branch rather than a revision is pulled every time. Delete a stamp, or
the folder, to have the next run verify again. A required model is pulled
whatever its stamp says: the change adds or republishes it.

A request that times out restarts that suite's server, since flm keeps working
on a request its client gave up on, and the model's remaining cases are
dropped. Timeouts count against the server's restart budget (3), so a run of
them ends the suite rather than the job. Exit code 1 means a case failed;
warnings and skips do not fail a run.

## Tiers

| Tier | Runs on | Covers |
|---|---|---|
| `install` | an installed .deb or MSI | one chat model, Whisper on two clips, embeddings, `d3:lite` |
| `pr` | pull requests, pushes, release tags | one model per engine family, every model of a family the change touches in full, one of a family it reaches only through its frontend or engine, the models its changed kernels run on, the feature suites, a subset of the ASR set |
| `full` | nightly | every catalog model, the whole ASR set (on a transcription model whose rates `expected.json` does not hold, 41 of its 84 clips, and the long-form one on Cohere and Parakeet: `suites/asr.py` `EXPECTED_RATES_FAMILIES`), every d3 size |

Which models each suite runs at each tier is in `plan.py`, in one place.

The tiers above pick NPU models. A model whose `backend` in `flm list --json`
runs on the GPU (`oga-hipep`, in the Windows XRT package) is tested by a run
with `--backend oga-hipep`, and the Test Windows HIPEP job runs the `chat`,
`api` and `shutdown` suites that way. On a pull request, a merge queue entry
and a push to main it runs the smoke test (`changes.py`'s `hipep_smoke`, passed
as `--models`): the small `minicpm-v-4.7-oga-hipep:1b`, with its core cases
only when it stands in for shared code (`hipep_core_only`, passed as
`--core-only-models`), plus the smallest oga-hipep model of each GPU family the
change touches (its frontend, an oga-hipep file naming it, its catalog
entries). The nightly tests the panel below. On the `install` and `pr` tiers
without those models it tests
one model per family (`PR_GPU` in `plan.py`): a family's models share its
frontend and features, and differ only in weights. That is the newest Qwen
(`qwen3.8-oga-hipep:27b`, for the Qwen3.5, 3.6 and 3.8 models) and Gemma 4
(`gemma4-it-oga-hipep:26b-a4b`), about 33 GB; Qwen2.5, Gemma 3, the Gemma 4
12B on its own frontend (`gemma4-12b`), gpt-oss (69 GB) and the families on
the TemplateChat frontend (`laguna`, `nemotron-h`, `step3.5`; 18 to 60 GB)
run there only when the change touches their family (`--families`).
An oga-hipep entry the change edits without new weights (a capability, a
context length) counts its family as touched (`changes.py`'s
`hipep_families`), so the smoke test adds that family's smallest model.
The run also tests the models with new weights: added, republished or moved
onto the GPU (`changes.py`'s `hipep_models`, passed as `--required-models`), on
the kinds of machine that test them (see [HIPEP machines](#hipep-machines)).
The `full` tier tests every oga-hipep model (4 to 124 GB each, about 560 GB
in all).
Models larger than the machine holds are skipped either way, and a manual run
that names the models (below) tests only those. Such a run gives `api` the
backend's models in place of its NPU list, so the OpenAI contract tests, tool
calls included, run on the GPU too.

On a pull request and its merge queue entry, which selects as the pull
request does (but for the merge queue's scope, below),
`.github/script/ci/changes.py` also picks the suites: only
those the changed files can affect (an ASR-only change runs `asr`, a d3-only
change `decision`, a chat engine change `chat`, `prefix_cache` and `api`, the
last with one model of each family it touches), or all of them
when any changed file is shared code. It also picks their models
(`families_only`, `panel`): a change confined to its families tests them and
the models it adds alone; one that reaches beyond them runs a panel of small
models in `chat` instead of one model of every family (`plan.py` `PANELS`),
the other suites keeping their lists (`asr_chat` its panel one,
`PANEL_ASR_CHAT`: `gemma4-it:e2b`); and a model change whose reach beyond
its families is code no family owns alone (a new model's pull request that
also fixes `src/include/minja/minja.hpp`, say) runs the stand-in panel,
`model`: `qwen3:0.6b` in `chat`, `api` and `prefix_cache` on both OSes in
place of the panel and those suites' lists (so the `api` cases gated on it
run on both), beside its families and new models (in `prefix_cache` the new
models only, as with any panel), and no other suite's fixed models,
`serving`'s included. With the HTTP plumbing
among that code (`changes.py` `HTTP_PANEL`'s four headers) the change keeps
the `http` panel, or `server` beside other code no family owns, and the
suites their fixed models; the rest of the server code `serving` tests (the
NPU queue, `/api/cancel`, `/v1/models`) runs the stand-in beside a model
change, and no `serving` case. A push to main the queue did not test and
the nightly keep the whole tier (such a push skips a Windows job its pull
request's last run passed on the same tree: `build-and-test.yml`'s carried
push); the nightly's `full` tier is the only run that tests every family
whatever changed. On a pull request and in the merge
queue alike, a family the change reaches only through code every model of it
runs, its frontend or engine (`one_model_families`), runs one model,
`PR_CHAT`'s pick, else its smallest; one it reaches through kernels runs the
models the change's kernels need instead, as required models
(`kernel_models`: for each changed kernel output, a changed
`src/xclbins/<folder>/<slot>` or a dev-kit build the pull request stages, the
smallest model that loads it, unless a model the run tests anyway does; the
Qwen3.5-2B `lm_head` that `qwen3.5:2b`, `minicpm-v-4.7-moe:35b-a3b` and
`qwen3.6-moe:35b-a3b` ship runs on `qwen3.5:2b`, a change to
`Qwen3.5-4B-NPU2`'s `lm_head` on `qwen3.5:4b`, and one to its verify kernel,
which only a draft package loads, on that package, `qwen3.5-dflash2:4b`:
`changes.py` `kernel_loads`; a build that fills slots of several names, one
design each, is an output per design: `slot_outputs`). The other models that
load a changed kernel are the nightly's. A family the change touches in full
(its catalog entries, say) and a draft family (`plan.py`
`API_EVERY_TOUCHED_MODEL`) still run every model.
A broad change, one whose `api` picks span more than `API_BROAD_FAMILIES` (8)
touched families, keeps the whole `api` contract on the picks among the OS
pick, the server panel and the models
it adds (at least `API_BROAD_MIN_FULL`, 4, topped up in family order, so a
`families_only` change to frontends outside the panel keeps some too) and on
the draft families' models; every other pick runs only `test_response_shape`
and the modules the change edits (`plan.py` `api_capped`). Otherwise such a change
runs the contract on 30 models per XRT job, three to four hours, past the
120-minute job and merge queue limits. The HRX packages never run `api` or
`serving`, which test server logic the backend does not touch. Test Windows
HIPEP runs when the change reaches an oga-hipep model: the oga-hipep backend
or its catalog entries, the frontend of a family with an oga-hipep entry
(qwen3.5, qwen2, gemma3, gemma4e, gemma4-12b, gpt-oss, laguna, nemotron-h,
step3.5 today, read from the catalog), the `chat`, `api` and `shutdown` tests,
or the shared code and CI on its path (`HIPEP_SHARED` in `changes.py`: the
server, the command line, `flm pull`, the AutoModel dispatch, chat templates,
the Windows build, this harness and the job itself; `build-and-test.yml` only
when the jobs on that path change). Shared NPU code that runs every NPU suite,
the dev kit and the CI that only selects tests do not run it on their own. A change only to
the backend, its entries or the `shutdown` tests touches no NPU family and
runs no NPU test job.

The merge queue's scope (`build-and-test.yml`'s "Merge queue", the
repository variable `CI_MQ_SCOPE`, unset or `chat`) then narrows a merge
queue entry's selection to what its pull request's own run did not already
pass on its own base (that run: the newest on its head that passed and ran
an NPU test job, or the run whose staged files its verified swap commit
holds): Test Linux XRT portable, the HRX jobs and Test Windows XRT run the
`chat` suite alone where the selection holds `chat` and that run passed
their rest part (Windows XRT: both parts), the models-from-source tests do
not run where it passed them, and the Linux chat parts hammer no chat model
where it passed them in its first attempt (`pressure`, below). An entry
whose pull request has no such run (a draft's, an unreadable one) keeps its
selection; `pr` runs the pull request's selection there again, and the
nightly runs every suite.

A manual run of Build and Test can name the models to test, for example
`gh workflow run build-and-test.yml --ref <branch> -f models=qwen3.5-oga-hipep:9b`:
every package then runs only those, and one whose catalog lacks them runs
nothing. Add `-f fresh-hip-ep=true` to have Test Windows HIPEP install hip-ep
from scratch, instead of reusing the runner's copy.

A pull request can name the models its tests run, with a line in its
description:

    Test models: qwen3.5-dflash2:9b, qwen3.5:2b

Its runs, and its merge queue entry's, then test exactly those models of
`src/model_list.json` and the ones the change adds or gives new weights, in
the suites the change reaches (a merge queue entry's narrowed by the merge
queue's scope, above: `chat` alone where its pull request's run passed the
rest): each test job passes them as `--models` and
`--required-models`, so a chat model runs `chat`, `prefix_cache` and `api`
(not on HRX; a family's later models on the line a part of it, below),
an audio model `asr` too, a decision model `decision`, an oga-hipep model
Test Windows HIPEP's suites, and nothing else loads: no family, panel,
kernel pick, smoke model or job's own model. A job none of whose models
the list names tests nothing and passes (the model-extension jobs always
do: their model is the extension's own, in no catalog). The
builds, the dev-kit staging and the swap are as without the line, so the
listed models run on the staged binaries. `.github/script/ci/changes.py`
("The Test models line") still works out the usual selection, and the
changes job's summary and a comment on the pull request
(`test-models-comment.yml`, with devkit-stage's staged kernels, suites and
engines) list what of it no listed model covers (a family, an edited
catalog entry, a changed or staged kernel output, a dev-kit engine, a panel,
a selected suite's own models, Test Windows HIPEP, the models-from-source
jobs) with the smallest model that would, and the listed models no job
loads (no suite of their kind runs). The line counts in any markdown
decoration (a bullet, a quote, bold, code), and not in an HTML comment or a
code block (fenced, or indented four spaces after a blank line, as above:
in a list too, so start the line within three spaces of the bullet's
text); a model the catalog lacks fails the run, naming the closest ones.
The description is read when a run starts and an edit of it starts none, so
after editing the line re-run the pull request's checks with Re-run all
jobs (Re-run failed jobs keeps the changes job, and the list it read): the
merge queue fails an entry whose list differs from the one its pull
request's last run tested, in its order or its marks too ("the test list
changed after the last PR run; re-run the PR").

In `api`, several models of one family on the line do not each run the
whole contract, about 230 cases, mostly the same ones (#1726's four gemma4e
and draft models took 23 to 26 minutes of each XRT job). The XRT jobs
(`--api-line`, `changes.py`'s `test_models_api`) run it on the first model
of each family on the line that the job runs, and on each later one the
core cases, those sensitive to the job (`--sensitive`) and every case of
the modules the change edits; one of the nightly's `api` list
(`SUITE_MODELS`' full one), whose every case runs within a day, runs only
`test_response_shape` and the edited modules (`plan.py`
`API_LINE_FULL_MARK`, `line_api_caps`). The order is the author's: list
first the model the change targets. A model the line marks `(full api)`
keeps the whole contract wherever it stands, and so does one the change
adds, gives new weights or whose catalog entry it edits (its tools,
thinking, vision or context fields are what `api` checks):

    Test models: qwen3.5:2b, qwen3.5:4b (full api), qwen3.5:9b (full api)

(#1708 listed `qwen3.5:2b` first but fixed `qwen3.5:4b` and `qwen3.5:9b`.)
Every draft model (one with a `base_model`, of any draft family:
`qwen3.5-dflash2:4b` and `:9b` each draft for their own target) keeps the
contract too. A family's first model that a job cannot run (another
backend's, larger than the runner holds, one that did not pull) leaves the
contract to the next on that job. The other suites test every listed
model as before, and the capped models' left-out cases say why in
`results.json`. The changes job's summary and the pull request's comment
name, family by family, the models that run the whole contract and the
capped ones, and so does a notice on the run's checks, there while the
test jobs still run (the comment comes when the run completes). An NPU
job's log header names the capped ones as planned, and the `api` suite's
log each one's cut when its turn comes. The repository variable
`CI_API_LINE_CAP` set to `off` turns the cap off (the changes job passes
`--api-line-cap off`, and `test_models_api` is empty): every listed model
then runs the whole contract, as before (`.github/ci/manifest.yml` has
the switch's dates).

## HIPEP bench

On the `full` tier (the STX Halo's: the nightly runs it every 7 days, see
[HIPEP machines](#hipep-machines)) Test Windows HIPEP then benches the models it
tested: `bench.py` runs `flm bench <model>` for each, smallest first, with
flm's defaults (1k to 32k tokens of context, two iterations). It is not a
suite and fails no job: a model that fails or times out is a warning. The
numbers go to the job summary and to the `hipep-bench-windows-hipep-<id>`
artifact, kept 45 days (the step asks for 90; the repository allows 45), about
six weekly full-tier runs: `results.json` (the machine, flm's version, each
model's status and rows), `bench.csv` (every model's rows in one table),
`summary.md`, flm's own CSV files (`csv/`) and each run's output (`logs/`).
The step has 165 minutes for all the models (`--budget-minutes`; those it
leaves are skipped, with a warning) and 45 for one (`--timeout-minutes`), and
the job 180 more than without it (`hipep_machines.py`'s `BENCH_MINUTES`).

The same command gives the same files on another machine or OS, e.g. a Linux
HIPEP box, to compare with the STX Halo's full-tier run (weekly). From
`.github/script`, with `$FLM_MODEL_PATH` naming the models (nothing is
downloaded: a model not on the machine is skipped):

```bash
python3 -m npu_test.bench --flm-bin /path/to/flm --label linux-hipep-my-machine
python3 -m npu_test.bench --flm-bin flm --label dev --models qwen3.5-oga-hipep:9b --ctx-len 8192
```

Results go to `hipep-bench-results/` (`--output-dir`), which git ignores.

## HIPEP machines

Test Windows HIPEP runs one job per kind of machine listed in
`.github/hipep-machines.json`, each reporting as `windows-hipep-<id>`;
`.github/script/ci/hipep_machines.py` checks the file and turns it into the
job matrix. The job first prints the runner's GPUs, its memory, and the
memory dedicated to each GPU, which Windows leaves out of its own figure
(96 GB of an STX Halo's 128 GB). Two kinds today:

- `stx-halo`: an STX Halo of its own (xconucstrhalo86), labelled `oga-hipep`
  and `stx-halo`, which no NPU job asks for, so it runs beside the NPU tests.
  It tests every model on the `full` tier, which takes it 5 to 7 hours, every
  7 days (`full-every-days`): the nightly's changes job (its step "HIPEP
  full-tier cadence", `.github/script/ci/hipep_cadence.py`) runs it when its
  last full run, the newest nightly that ran it to an end, is a week old, or
  when since then the hip-ep and OGA runtime (`src/common/oga/`,
  `src/include/oga/`), an oga-hipep catalog entry larger than `npu-runners`
  holds, or a change it would test on the `pr` tier came; any error runs
  it. On the other nights its step summary says when it last ran and when it
  runs next. A dispatch with tier `full` runs it whatever the cadence says,
  and a release warns when it last ran more than 2 days ago. The repository
  variable `CI_HALO_FULL` set to `nightly` runs it every night, as before
  (`.github/ci/manifest.yml` has its dates). It is on `standby` below the
  `full` tier, so
  that one machine does not test every pull request: it runs only when
  `npu-runners` cannot test the change, that is when the change gives models
  new weights (added, republished or moved onto the GPU), which it tests as
  required models with 10 hours instead of 2 (their new revisions download
  within the job, 7 hours for all of them, a failure if one does not, and a
  change may add or re-pin many); when a model the run tests is larger than
  `npu-runners` holds (gpt-oss, for a change to its family), except in the
  merge queue (`hipep_machines.py --merge-queue`: the pull request's run has
  tested it there, and one Halo would hold the queue for hours; the changes
  job's log names the models the queue leaves untested); or when
  `npu-runners` does not run (`FLM_HIPEP_MACHINES`). The changes job prints
  why it runs, or that it is not needed.
- `npu-runners`: the shared NPU test runners (`npu`, `sweep`: STX, Krackan and
  STX Halo machines) that also carry `oga-hipep`, whichever is free. It holds
  that runner for its run, as an NPU test job does. It tests the `pr` tier's
  models even nightly (`max-tier`), since each runner would otherwise
  download all 560 GB and the NPU nightly needs them, and skips the models
  above 32 GB (`max-model-gb`): gpt-oss, the 120B-class Qwen and Laguna
  models, and Step 3.5 Flash. It
  leaves the changed entries' models to `stx-halo` (`changed-models`), so a
  change to many of them does not hold an NPU runner for hours. When
  `FLM_HIPEP_MACHINES` leaves `stx-halo` out, it tests them itself, those up
  to 32 GB, with a warning in the changes job, so they are not silently
  untested.

GitHub assigns a job by labels alone, without looking at a runner's memory or
drivers, so a repository admin adds `oga-hipep` (Settings > Actions >
Runners, then the runner's labels) only to the shared runners that can run
the `pr` tier's models (about 17 GB each, loaded one at a time; 33 GB in
all): at least 32 GB the GPU can use, which is the
memory dedicated to it plus half the memory Windows reports (64 GB on a
machine that dedicates little; the job prints both), a current NPU driver,
and room for those models in `FLM_MODEL_PATH`. NPU jobs do not ask for the
label, so they still use every runner. Never add `stx-halo` to a shared
runner: the full tier's every-model job would then land on it.

| Field | Meaning |
|---|---|
| `id` | Short name, in the job's name and its report's label |
| `runs-on` | The labels its runners register with; several runners may share them, and a run takes whichever is free. The NPU test runners' own (`npu`, `sweep`) share those runners, and a label only some of them carry (`oga-hipep`) picks those |
| `enabled` | `false` leaves the kind out of every run |
| `max-model-gb` | The largest model, by catalog size, its memory holds; larger ones are skipped there, each a `setup`/`size` case (0: no limit) |
| `max-tier` | The highest tier its job runs (`install`, `pr` or `full`, the default); a run of a higher tier runs this one there |
| `changed-models` | `false` leaves the models the change gives new weights (added, republished or moved onto the GPU) to the kinds that test them (`true`, the default), whose job requires them (`--required-models`) and gets 600 minutes; when no kind that runs is `true`, every kind that runs tests them |
| `standby` | `true`: below the `full` tier the kind runs only when the other kinds that run cannot test the change: none of them runs, the change has models it takes (`changed-models`), or a model the run tests (one per family the change touches, as `PR_GPU` picks it, or those a dispatch names) is larger than every one of their `max-model-gb`. `false` (the default): it runs on every tier |
| `full-every-days` | How often, in days (1 to 28), the nightly runs the kind's `full` tier: when it last ran that long ago (less half a day), when a change since needs it (the HIPEP full-tier cadence, above), or when no other kind would run. Only for a kind whose `max-tier` is `full`. Absent (the default): every nightly |

A runner of a kind of its own (xconucstrhalo86 for `stx-halo`):

1. Windows 11 with the NPU driver (the package's `flm.exe` loads XRT from it),
   an AMD GPU driver hip-ep supports, and Python 3.9 or later on `PATH`.
2. A GitHub Actions runner registered for the repository with the labels
   `self-hosted`, `windows`, `x64`, `oga-hipep` and the kind's label
   (`stx-halo`), and neither `npu` nor `sweep`, or NPU test jobs would take it.
3. `FLM_MODEL_PATH`, in the runner's `.env`, on a disk with room for every
   model it tests (about 560 GB for all of them, which its full tier tests, and
   room for a new revision); otherwise they go to the machine's own
   `FLM_MODEL_PATH`, which installing flm may have set, or else to
   `%USERPROFILE%\.flm`.
4. Optionally, the models pulled once by hand (`flm pull <model>`): a CI pull
   gets 90 minutes, and the 124 GB model needs about 23 MB/s for that. An
   interrupted pull resumes on the next run. Either way each model is verified
   once more, by the first run's pull, before it is stamped.

Another kind of its own is another entry with its own label and the largest
model its memory holds, its runners registered with that label. Another
runner of a kind already listed needs no change.

A job no runner takes waits a day before it fails, and the run's verdict
waits with it. While a kind has no runner up (`stx-halo` until xconucstrhalo86
is registered, `npu-runners` until a shared runner carries `oga-hipep`), set
the repository variable `FLM_HIPEP_MACHINES` to the kinds to run instead of
the enabled ones, or to `none`; unset, the enabled ones run. While only
`npu-runners` runs, no job tests the changed entries' models.

## Suites

| Suite | Checks |
|---|---|
| `chat` | Per engine family: a known answer, streamed, and a two-turn conversation whose first turn is not streamed (its usage checked) and whose second is; for vision models, a resent two-turn conversation whose turn-1 image is swapped for a same-size one (the answer must name the new colour; with the original image it must still name the old one), then the colour of each generated test image sent alone, unless that conversation passed with the original image's answer coming from the cache of that image sent alone |
| `serving` | Queue full (503), concurrent requests, client disconnect releasing the NPU, cancel, model switching, unknown model, `/v1/models` |
| `prefix_cache` | Multi-slot KV cache (`--prefix-slots 2`): a hit when a conversation returns, LRU eviction, cached and cold replies agree |
| `api` | `src/test/openai_api_test` (tools, logprobs, response_format, reasoning, sampling, continue_final_message, errors) and `src/test/openai_usage` |
| `embedding` | Single and batch vectors, similarity ordering, determinism |
| `rerank` | Each reranking model served alone: `src/test/openai_api_test/test_rerank.py` (reply shape, `top_n`, `return_documents`, route aliases, scores independent of the other documents, relevance order, HTTP 400s). A pull request runs it only when it touches or adds a reranking family, or changes the suite or its test script |
| `decision` | d3 goldens against the upstream model, answer types, errors, the turbo/ultra prefix features; on d1 (and any model the catalog labels `decision`) the contract checks any decision model passes: answer types, errors (no goldens yet) |
| `asr` | Whisper WER/CER on the FLEURS set (`assets/asr_eval`), response formats, segments, language, prompt; chat-model transcription (Gemma 4, Nemotron 3.5) |
| `pressure` | Runs after the other suites in the chat part of each portable test job (`--part chat`, Linux and Windows, XRT and HRX), or in `--part rest` when a change selects only non-chat suites (`asr`, `embedding`, `rerank`, `tts`); no other job runs it, and `--suites pressure` runs it by hand. **Chat models** (at most 2 a job, the rest a `not-hammered` warning): on a pull request, the chat models the change requires (`Test models:`, new models), else representative touched chat models (kernel picks first, then one per touched family), else `qwen3:0.6b` on shared server/runtime/launchlib changes (skipped for `families_only` / stand-in `model` panel or non-chat-only changes); on the nightly (`--tier full`), rotates by UTC weekday (`--pressure-day 0..6`, Mon–Sat: 2 diverse dense/VLM/MoE/DFlash2 models; Sun: a 30–45 min weekly soak on `qwen3.5-dflash2:9b` across Linux/Windows × XRT/HRX); on either, `--pressure-first a,b` puts those chat models ahead of the rest, within the 2, so they can leave a weekday's rotation models out (`not-hammered`), but on Sunday after the soak's model, the only one hammered for the soak's length (the nightly's Windows jobs name the models whose Windows hammer a push to main skipped; one the job cannot hammer, such as no NPU chat model of its catalog, is a `pressure-first` warning). Per chat model: `reference` (greedy answers to fixed prompts, a think prompt and an image if the model has them, streamed equal to unstreamed), `perf` (median of 3 short and 3 ~2K-token prompts: TTFT, decode and prefill speed; a light reading, not a benchmark), `hammer` (4 threads for 300–600 s, or 1800–2700 s on Sunday soak, until each kind of request reaches its count: greedy, long prompts near the context, multi-turn, sampled, requests hung up during prefill and decode, switches to a small partner model (`qwen3:0.6b`, else `llama3.2:1b`) and back; any error, or server memory growing over 6 GB or free memory under 2 GB, fails it) and `reference-after` (the same answers again). **No Windows hammer on a pull request or a push to main**: there the chat part of the Windows XRT and HRX jobs passes `--pressure-hammer off` (unless the repository variable `CI_PRESSURE_WIN_HAMMER` is `on`; a fork's pull request, whose run gets no repository variable, hammers), so each chat model's `hammer` is a skip whose detail starts `windows hammer skipped` and says why (the job summary names those models), while its `reference`, `perf` and `reference-after` still run and the Linux job of the same runtime hammers it in the same run; the models the change adds or republishes keep the hammer (`--pressure-hammer-keep`) on Windows XRT, and on a push on Windows HRX too, and a merge queue entry, the nightly, a dispatch and a release hammer on Windows too. **No Linux hammer in a merge queue entry** whose pull request's own run passed the Linux XRT or HRX chat part in its first attempt (the merge queue's scope, `CI_MQ_SCOPE` unset or `chat`): that chat part passes `--pressure-hammer off`, with the models the change adds or republishes in `--pressure-hammer-keep`, so each other chat model's `hammer` is a skip whose detail starts `linux hammer skipped` (the job summary names them), while the entry's Windows XRT chat part still hammers; Linux HRX keeps its hammer while Test Windows HRX does not run there, and `pr` hammers there again. **A pull request fails fast** (`--pr-fail-fast`, on `pull_request` runs only): its chat models go smallest first (catalog size plus a draft's target; the same models, the line's first ones), a model whose `reference` fails gets no `hammer` or `reference-after`, and after the first failure the models left run only `reference` and `perf`; each case left out is a skip, summed up in one `fail-fast` warning, and the next run tests it (a known failure stops nothing; non-chat pressure still runs). **Non-chat models** (ASR, embedding, rerank, TTS; at most 2 a job): explicit or touched non-chat models on PRs, and 1 rotating model on Mon–Sat nightlies (none on Sun soak), running `nonchat-reference`, `nonchat-hammer` (3 concurrent threads for 120–180 s, at least 12 requests, server RSS growth ≤ 2 GB and free memory ≥ 2 GB) and `nonchat-reference-after` (determinism check). The run's summary sets Windows beside Linux per chat model and runtime: a warning, never a failure, when a greedy answer starts differently (within its first 16 characters), or on the same CPU when TTFT, decode or prefill differ by more than 25% (`ci/merge_reports.py`); answers parting later are listed: the host numerics differ between the OSes, so a near tie goes one way on each |
| `shutdown` | GPU backend runs on Windows only: Ctrl+C ends `flm serve` with its model loaded, and `/bye` and Ctrl+C end `flm run` at its prompt, each within 30 s, with flm in a console of its own as a person runs it (a process that had loaded hip-ep used to hang on its way out, unkillable). `/bye` on every model; below the full tier the two Ctrl+C exits, which end in one process-wide handler, on the smallest model only |

## Layout

```
run.py          entry point and arguments
plan.py         catalog and per-tier model selection
model_cache.py  stamps of the GPU models a pull verified, so later runs skip the pull
harness.py      context, cases (pass/fail/warn/skip), report
server.py       one flm serve process
client.py       HTTP: JSON, SSE streams, multipart
console.py      a program in a hidden console of its own: Ctrl+C, typed lines, the screen (Windows)
suites/         one module per suite: NAME, DESCRIPTION, run(ctx)
assets/         images, audio, the ASR evaluation set, d3 goldens
tools/          scripts that regenerate assets
```

## Adding a suite

Write `suites/<name>.py` with `NAME`, `DESCRIPTION` and `run(ctx)`, record each
check with `with ctx.case(NAME, "<case>", model, server):`, and add it to
`suites/__init__.py`. Use `expect()` for what a correct server always does,
`warn()` where the ground truth is uncertain, and `skip()` where a check does
not apply to a model.
