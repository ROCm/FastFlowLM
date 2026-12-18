# Merge queue runbook (P6)

How main's merge queue is turned on, watched and, if needed, turned off.
Nothing in CI changes until an owner does the steps below: `merge_group`
runs only exist once ruleset 27945553 has the merge queue rule, and
everything keyed on the repository variable `CI_MQ_LIVE` keeps today's
behaviour while it is unset or `false`. Until `CI_MQ_LIVE` is `true`, a
pull request keeps today's coverage (the variant cases on every variant). A
push to main the queue tested ([Queue-tested](#queue-tested)) runs no NPU
test job whatever `CI_MQ_LIVE` says (except Test Windows HIPEP on a kind the
queue left out); a bypass push runs them all, as before.

**Current state (2026-12-17):**
- **The queue is on.** P2 and P6c are done: ruleset 27945553 has the merge queue rule, `summary` is required, and the bypass mode is `pull_request`.
- **No runner is reserved.** The 5 runners went back to `sweep` the same day, `ci-mq` was taken off them and `CI_MQ_RUNNER_LABEL` is unset, so the queue's NPU jobs ask for `sweep` like everything else.
  - Why: the queue ran a few entries a day while the reserved machines, about a third of the NPU pool, sat idle and pull requests waited.
  - Step 3's runner part below is how to reserve them again if the queue's wait grows, for example once `CI_MQ_LIVE` moves the variant cases into it (see [Metrics to watch](#metrics-to-watch)).
- **`CI_MQ_LIVE` is unset.**
- **A queue-tested push to main runs no NPU test job (since 2026-12-17)**, but Test Windows HIPEP on a kind of machine its queue entry left out for size (the standby STX Halo, for a gpt-oss or step3.5 model larger than `npu-runners` holds: `hipep_machines.py --queue-tested`), so such a change is still tested on main's tree before the nightly. This was P6d's push half, split out of `CI_MQ_LIVE`: of the 50 pushes to main from the queue going on to 12-17, 21 were queue-tested and re-ran every NPU test job, and the provenance step agreed with an independent check on all 50 (exit criterion 5). By the jobs API, push runs took 21% of the Windows NPU runners' busy time from 12-16 00:00 UTC to 12-17 08:00, and 13 of those 30 pushes were queue-tested: about 9% of that time went to re-tests. Its builds still run. The rollback re-tests such a push in full: `gh variable set CI_PUSH_RETEST -R ROCm/FastFlowLM --body true` (`.github/ci/manifest.yml` switches); `gh variable delete CI_PUSH_RETEST -R ROCm/FastFlowLM` undoes it.
- **A pull request tests less than the queue.** On a pull request only, `changes.py` narrows the product tests: `families_only` (a change confined to its model families tests those families alone) and `panel` (a change that reaches beyond them, such as shared code, the NPU runtime, the harness or every dev-kit engine, runs the server panel of four small models in every product test job's chat suite, instead of one model of every family). The queue, like a push to main that runs its NPU tests (a bypass), runs the whole pr tier on every product test job, so a fault that only other models show is found there. Test Windows HIPEP runs its smoke test (`hipep_smoke`) on the pull request, in the queue and on a push to main that runs its NPU tests (a bypass; a queue-tested push only on the kinds the queue left out): one small model, plus the smallest oga-hipep model of each GPU family the change touches (one with new weights is required on the kinds that take changed models instead); the small model runs its core cases alone when it stands in for shared code (`hipep_core_only`), and every case for the oga-hipep backend's own code or the tests of its suites. In the queue the standby STX Halo runs only when the change gives GPU models new weights or no other kind runs (`hipep_machines.py --merge-queue`), so a model larger than `npu-runners` holds (gpt-oss, step3.5) is tested on the pull request and nightly, not in the queue; the nightly is the backstop when a later change touches them. The whole GPU panel runs in the nightly, and for a diff whose reach is not known (changed files unknown, a catalog that cannot be compared or whose fields every model reads).
- **A broad change caps its api picks.** Past `API_BROAD_FAMILIES` (8) touched-family api picks, the pull request, its queue entry and the push to main alike keep the whole api contract on the OS pick, the server panel, the draft families and added models, and run only `test_response_shape` and the changed modules on the others (`plan.py` `api_capped`); otherwise a change across many frontends (#1371) needs three to four hours per XRT job. Most capped families' own tool-call, reasoning and format cases then run in neither the pull request nor the nightly (its api list is nine fixed models), so a broad change trades that coverage for fitting the queue.
- **A run's portable test jobs take up to eight NPU runners at once.** Each of the four runs as two jobs, chat and the rest (`run.py --part`; on a pull request whose chat suite runs the panel beside api, chat also takes asr, embedding, rerank and decision), besides Test Windows HIPEP and the source and extension jobs. With `max_entries_to_build` 3 the queue alone can ask for 24 of them; a part with no suite selected ends after its checkout. Watch the queue's and the pull requests' NPU queueing ([Metrics to watch](#metrics-to-watch)) before raising `max_entries_to_build`.

What already follows the queue by itself, once the rule is on:

- `devkit-auto-swap.yml` reads main's active rules (`devkit_auto_swap.py
  merge-mode`) and adds a passed swap commit to the queue
  (`enqueuePullRequest` with `expectedHeadOid`) instead of merging it.
  Without the rule it merges directly, as before; if the rules cannot be
  read it tries the direct merge, which GitHub refuses while the queue is
  required.
- `ci-alert.yml` comments on a pull request whose `merge_group` run of
  Build and Test failed and the queue removed, naming the run, the main
  commit the group starts from and the pull requests ahead of it. When
  only runners were lost, or every failure is open on main already, its
  `requeue` job adds a pull request of this repository to the queue
  again, once per head and only while its head is the one the queue had
  (no push since the failed run), with the auto-swap App's token
  (environment `devkit-auto-swap`). A failure counts as open on main when
  an open `ci-failure` issue has the same case and the same error. Nothing
  is said on an entry the queue has rebuilt.
- `mq-sweep.yml` cancels, every ten minutes, the Build and Test runs of
  entries the queue dropped or rebuilt: their `gh-readonly-queue/...`
  branch is gone or points at another commit (Q4 below,
  `.github/script/ci/mq_sweep.py`).
- `ci-alert.yml` reads every push run of main (first attempt). Once main's
  rules require the queue, a push that is not queue-tested (see
  [Queue-tested](#queue-tested)) opens or comments on the one issue "push
  to main bypassed the merge queue" (label `ci-mq:bypass`); see
  [Bypass](#bypass). Before that it writes nothing.

### Queue-tested

One rule, applied by both Build and Test's "Merge queue provenance" step
(which decides whether a push to main skips its NPU tests, unless
`CI_PUSH_RETEST` is `true`) and ci-alert's bypass check: a push SHA counts as
queue-tested if and only if a `merge_group` run of Build and Test has
exactly that head SHA and its `summary` job concluded `success`. Not the
whole run's conclusion (a job `summary` does not judge may fail while the
entry merges), not a run of the same tree, and not a run of any
conclusion. A push that is not queue-tested runs its NPU tests and warns
"merge queue bypass". If main's rules cannot be read, the provenance step
warns and the push runs its NPU tests.

### Forks

Every fork's queue entry fails closed at Build and Test's `npu-gate`
("pull request #N is from a fork ... the merge queue runs no fork's code
on the NPU runners"), so `summary` fails and the queue removes it. From
P6c on, then, a fork's pull request cannot merge through the queue, and
with the rule on every merge is a queue merge. A maintainer takes a fork's
change through a branch of this repository instead: push its commits to a
branch here, open a pull request from that branch, and queue that one.

The P6c body keeps `"require_last_push_approval": false`. That is safe
only because `npu-gate` blocks every fork entry: the ruleset keeps an
approval after a push (`dismiss_stale_reviews_on_push` stays `false`,
which the auto-swap bot needs), so a fork could push anything, `.github/`
or `src/`, after its review, and a `merge_group` run runs the entry's own
workflow definition on the self-hosted runners. Before forks may enter
the queue, the ruleset must set `"require_last_push_approval": true`;
only then may `npu-gate`'s fork block be lifted. Do not relax the block on
any other basis.

## Order of operations

GitHub has no "queue on, not required" mode: once the merge queue rule is
on, every merge goes through the queue, and the queue only waits for
required checks. Nothing runs Build and Test's queue selection before
that (there is no shadow or queue-mode dispatch), so every exit criterion
is measured on real `merge_group` runs, from P6c on. P6b only prepares.

| # | Phase | Step | Who | Effect | At least | Rollback |
|---|---|---|---|---|---|---|
| 0 | — | The preconditions below hold, all of them | owner | none | — | — |
| 1 | P6a | Build and Test has `merge_group:`, `summary` judges it, `npu-gate` fails every fork entry closed, the push's "Merge queue provenance" step, `CI_MQ_RUNNER_LABEL`; ci-alert handles `merge_group` (on main with this runbook) | pull request | none: no `merge_group` event exists yet | 1–2 days | revert the pull request |
| 2 | P6b | Preparation only: pick the 5 runners, write `ruleset-p6c.json` and check the live ruleset against "before" (or `ruleset-p2.json`), check the preconditions, announce the day. **No label, variable or ruleset change** | owner | none | — | nothing to undo |
| 3 | P6c | One window: label the 5 runners `ci-mq` and take `sweep` off them, set `CI_MQ_RUNNER_LABEL=ci-mq`, then one ruleset PUT: the merge queue rule, `summary` required, bypass mode `pull_request` (`require_code_owner_review` is `true` already: P2 is a precondition). `CI_MQ_LIVE` stays unset. Answer the questions in [Q4](#what-to-verify-during-p6c-q4) | admin | every merge goes through the queue; a failing queue run removes the entry; fork entries fail at `npu-gate`; the queue's Linux and Windows NPU jobs run on the reserved runners; pull requests and pushes to main are tested as today | 1 week of exit criteria 1–7 | PUT `ruleset-p2.json` (code-owner review stays on); delete `CI_MQ_RUNNER_LABEL`; give the 5 runners `sweep` back and remove `ci-mq` |
| 4 | P6d | `CI_MQ_LIVE=true` | admin | a pull request runs the variant cases on the primary variant's jobs only (the same jobs as before; test-win-hrx runs core cases only, test-win-xrt core plus os-sensitive cases). The queue-tested push already runs no NPU test job but Test Windows HIPEP on a kind the queue left out (since 2026-12-17, `CI_PUSH_RETEST` unset) | 2 weeks | `CI_MQ_LIVE=false` |

P6c blocks every merge from its first day. If the queue itself misbehaves,
the rollback (turning the rule off) takes effect at once.

### Preconditions

All of these are hard: if one is missing, do not start step 3.

- P6a is on main: `build-and-test.yml` has the `merge_group:` trigger,
  `summary` runs and judges on `merge_group` under the check name
  `summary`, and no workflow-level `paths:` filter exists (a filtered run
  would leave the required check pending forever).
- P6a's `npu-gate` fails every fork entry closed (see [Forks](#forks)):
  that block is what makes `"require_last_push_approval": false` in the
  P6c body safe. Fork pull requests cannot merge through the queue; a
  maintainer takes them through a branch of this repository. There is no
  route around the queue for them: with the rule on, a maintainer's merge
  is a queue merge too.
- A queue entry runs its own workflow definition (the merge group's) on
  the self-hosted runners, so a change to `.github/**` needs the CI
  owners' review:
  1. `.github/CODEOWNERS` on main, covering `.github/**` with the CI
     owners;
  2. the ruleset's `require_code_owner_review: true` (P2; today it is
     `false`), set by a PUT of `ruleset-p2.json` below, that change
     alone, before step 3. P6c does not set it: its body keeps it `true`,
     and its rollback to `ruleset-p2.json` keeps code-owner review on.
- P6b's preparation is done: the 5 runners are chosen and online, and
  `ruleset-p6c.json` is written from the live ruleset.
- The environment `devkit-auto-swap` (deployment branches: main only)
  holds the App's key: ci-alert's `requeue` job uses it as the auto-swap
  bot does. A required reviewer on that environment would hold every
  retry.
- The live ruleset matches `ruleset-p2.json` below (P2 is done).
  "before" is the ruleset when this was written (`updated_at`
  `2026-11-23T15:57:42.740-08:00`). If it moved for a reason other than
  P2, read it again and carry that change into the bodies.

## Step 2 (P6b): prepare

Nothing changes in this step. Choose the runners the queue gets: 3 Linux
and 2 Windows NPU runners. Windows: two of the machines without
`oga-hipep`, from `xconucgpt1-21` (id 62), `xconucgpt1-22` (63) and
`xconucstr283` (74); not `xsjnuckrck01`. The three `oga-hipep` machines
stay shared: the queue's HIPEP jobs run there. Linux: any three online
`npu` machines. Do not label them yet: only a `merge_group` run asks for
`ci-mq`, so a runner that has it instead of `sweep` before the queue is
required takes no job at all.

Write `ruleset-p6c.json` (below) and check that the live ruleset still
equals "before" (or `ruleset-p2.json`).

## Step 3 (P6c): reserve the runners and require the queue

### The runners

Every NPU job other than the queue's asks for `sweep`; the queue's Linux
and Windows NPU jobs ask for `CI_MQ_RUNNER_LABEL` instead. Reserving a
runner is therefore giving it `ci-mq` and taking `sweep` off it. Label the
runners first, then set the variable (a job asking for a label no runner
has waits a day and fails), then do the ruleset PUT, in one window.

```sh
for id in <linux-1> <linux-2> <linux-3> <win-1> <win-2>; do
  gh api --method POST repos/ROCm/FastFlowLM/actions/runners/$id/labels -f 'labels[]=ci-mq'
  gh api --method DELETE repos/ROCm/FastFlowLM/actions/runners/$id/labels/sweep
done
gh variable set CI_MQ_RUNNER_LABEL -R ROCm/FastFlowLM --body ci-mq
# read back: the five, each with ci-mq and without sweep
gh api repos/ROCm/FastFlowLM/actions/runners --jq '.runners[] | select(any(.labels[]; .name == "ci-mq")) | [.name, ([.labels[].name] | join(","))] | @tsv'
```

Rollback, after the ruleset's: `gh variable delete CI_MQ_RUNNER_LABEL -R ROCm/FastFlowLM`,
then for each runner `gh api --method POST repos/ROCm/FastFlowLM/actions/runners/<id>/labels -f 'labels[]=sweep'`
and `gh api --method DELETE repos/ROCm/FastFlowLM/actions/runners/<id>/labels/ci-mq`.

### The ruleset

The queue parameters:

| Parameter | Value | Meaning |
|---|---|---|
| `merge_method` | `SQUASH` | how the queue merges (as the auto-swap bot did) |
| `grouping_strategy` | `ALLGREEN` | every entry's own run must pass, not only the group's last |
| `max_entries_to_build` | 3 | entries whose runs go at once |
| `max_entries_to_merge` | 3 | passed entries merged by one push |
| `min_entries_to_merge` | 1 | no waiting for a group to fill |
| `min_entries_to_merge_wait_minutes` | 0 | likewise |
| `check_response_timeout_minutes` | 120 | a run that has not answered by then removes the entry |

The UI's names for these differ from the API's; set them by meaning and
check the result with the read-back below. The UI labels named here are
from memory: go by the read-back, not the label.

### In the UI

Settings, Rules, Rulesets, `main-protection`, all in one save:

1. Bypass list: Repository admin, change "Always allow" to "For pull
   requests only".
2. Pull request rule: "Require review from Code Owners" is on (P2); leave
   it on. If it is off, stop: P2 is a precondition.
3. "Require merge queue", with the values in the table.
4. "Require status checks to pass": add `summary`, source GitHub Actions.
   Leave "Require branches to be up to date before merging" and "Do not
   require status checks on creation" unchecked.

Leave every other rule as it is.

### With gh

A PUT replaces the whole ruleset, so each body below carries every field
of the live one. The API has no dry run: the check before is that the live
ruleset still equals `ruleset-p2.json`, the check after is a read-back.

```sh
R=repos/ROCm/FastFlowLM/rulesets/27945553
# Dry run: the live ruleset must still be ruleset-p2.json (rules, bypass, conditions).
gh api $R --jq '{updated_at, bypass_actors, conditions, rules}'
# P6c, then read back.
gh api --method PUT $R --input ruleset-p6c.json
gh api $R --jq '[.rules[].type], [.bypass_actors[].bypass_mode], (.rules[] | select(.type == "merge_queue") | .parameters), (.rules[] | select(.type == "pull_request") | .parameters.require_code_owner_review), (.rules[] | select(.type == "required_status_checks") | .parameters)'
#   expect: ["deletion","non_fast_forward","pull_request","merge_queue","required_status_checks"], ["pull_request"],
#           the table's values, true, required_status_checks [{"context":"summary","integration_id":15368}] with strict false
gh api repos/ROCm/FastFlowLM/rules/branches/main --jq '[.[].type]'   # what merge-mode and ci-alert read
```

`integration_id` 15368 is the GitHub Actions app (`gh api apps/github-actions --jq .id`):
only a check from Build and Test satisfies `summary`.

`ruleset-before.json` (today):

```json
{
  "name": "main-protection",
  "target": "branch",
  "enforcement": "active",
  "conditions": {"ref_name": {"exclude": [], "include": ["~DEFAULT_BRANCH"]}},
  "bypass_actors": [{"actor_id": 5, "actor_type": "RepositoryRole", "bypass_mode": "always"}],
  "rules": [
    {"type": "deletion"},
    {"type": "non_fast_forward"},
    {"type": "pull_request", "parameters": {
      "required_approving_review_count": 1,
      "dismiss_stale_reviews_on_push": false,
      "required_reviewers": [],
      "require_code_owner_review": false,
      "dismissal_restriction": {"enabled": false, "allowed_actors": []},
      "require_last_push_approval": false,
      "required_review_thread_resolution": false,
      "require_extra_approval_for_unattributed_changes": true,
      "allowed_merge_methods": ["merge", "squash", "rebase"]}}
  ]
}
```

`ruleset-p2.json` (P2, once `.github/CODEOWNERS` is on main, before step 3;
also the rollback of P6c, so a rollback keeps code-owner review on): "before" with `"require_code_owner_review": true`, nothing else
changed.

`ruleset-p6c.json` (P6c). It keeps `"require_last_push_approval": false`,
which is safe only because `npu-gate` fails every fork entry; set it to
`true` before forks may enter the queue (see [Forks](#forks)):

```json
{
  "name": "main-protection",
  "target": "branch",
  "enforcement": "active",
  "conditions": {"ref_name": {"exclude": [], "include": ["~DEFAULT_BRANCH"]}},
  "bypass_actors": [{"actor_id": 5, "actor_type": "RepositoryRole", "bypass_mode": "pull_request"}],
  "rules": [
    {"type": "deletion"},
    {"type": "non_fast_forward"},
    {"type": "pull_request", "parameters": {
      "required_approving_review_count": 1,
      "dismiss_stale_reviews_on_push": false,
      "required_reviewers": [],
      "require_code_owner_review": true,
      "dismissal_restriction": {"enabled": false, "allowed_actors": []},
      "require_last_push_approval": false,
      "required_review_thread_resolution": false,
      "require_extra_approval_for_unattributed_changes": true,
      "allowed_merge_methods": ["merge", "squash", "rebase"]}},
    {"type": "merge_queue", "parameters": {
      "check_response_timeout_minutes": 120,
      "grouping_strategy": "ALLGREEN",
      "max_entries_to_build": 3,
      "max_entries_to_merge": 3,
      "merge_method": "SQUASH",
      "min_entries_to_merge": 1,
      "min_entries_to_merge_wait_minutes": 0}},
    {"type": "required_status_checks", "parameters": {
      "strict_required_status_checks_policy": false,
      "do_not_enforce_on_create": false,
      "required_status_checks": [{"context": "summary", "integration_id": 15368}]}}
  ]
}
```

Rollback: `gh api --method PUT $R --input ruleset-p2.json` takes effect at
once and keeps code-owner review on; then undo the runners (above). If `CI_MQ_LIVE` is `true` by then,
set it to `false` first: with no queue, no push is queue-tested and every
push runs its NPU tests anyway, but pull requests would stay narrowed.
Turning the queue off drops the
entries in it: merge them by hand afterwards. Merges are squashes from
P6c on (`allowed_merge_methods` no longer matters for queued merges):
stacked branches need a rebase on main.

## Step 4 (P6d): `CI_MQ_LIVE`

```sh
gh variable set CI_MQ_LIVE -R ROCm/FastFlowLM --body true
gh variable list -R ROCm/FastFlowLM | grep CI_MQ_LIVE
```

What changes: a pull request runs the variant cases on the primary
variant's jobs only. The jobs it runs do not change, but at case level
test-win-hrx runs core cases only and test-win-xrt core plus os-sensitive
cases; the queue's run tests the variant cases on every variant. A push to
main that is queue-tested ([Queue-tested](#queue-tested)) already runs no NPU
test job whatever `CI_MQ_LIVE` says, except Test Windows HIPEP on a kind the
queue left out (since 2026-12-17; `CI_PUSH_RETEST=true` re-tests it in full);
a bypass push runs them as before. Test Windows HIPEP's whole GPU panel runs
in the nightly only, whatever `CI_MQ_LIVE` says: the pull request, the queue
and a push that runs NPU jobs (a bypass, a queue-tested one while
`CI_PUSH_RETEST` is `true`, or one on the kinds the queue left out) run its
smoke test (`hipep_smoke`),
whose smoke model runs its core cases
alone when it stands in for shared code (`hipep_core_only`).

Rollback: `gh variable set CI_MQ_LIVE -R ROCm/FastFlowLM --body false`.
The next pull request and push runs are back to P6c's coverage.
Fill in the switch's `observe_until` (the day the P6c exit criteria had
held for a week) and `delete_by` (P6d + 2 weeks) in `.github/ci/manifest.yml`
in the same week. Roll back when, in any week up to `delete_by`, the queue
removes more than 2 entries for a failure in a Windows job whose pull
request run had passed (a variant case the pull request no longer runs on
Windows); tag the case `sensitive=("os",)` where it is Windows-specific,
then switch again.

## What to verify during P6c (Q4)

1. **Does main fast-forward to the commit the queue tested?** After a queue
   merge, compare `git rev-parse origin/main` with the `headSha` of that
   entry's run (`gh run list -R ROCm/FastFlowLM --workflow build-and-test.yml
   --event merge_group --json headSha,headBranch,conclusion`), and check
   that the push run's "Merge queue provenance" step says "its summary
   passed, the merge queue tested this push". If main does not move to the
   tested commit, no push is queue-tested under the exact-SHA rule: every
   push warns "merge queue bypass", runs its NPU tests and lands in the
   bypass issue. Do not go to P6d then; the rule has to change first, in
   both places it lives.
2. **Does GitHub cancel a run when it deletes the queue ref?** No. On
   2026-12-17, two bypass merges made the queue rebuild #1345 and #1532.
   Their old `gh-readonly-queue/...` branches were deleted, but four of
   those branches' runs kept going or waiting on NPU runners while 28
   Windows test jobs queued behind them. `mq-sweep.yml`
   (`.github/script/ci/mq_sweep.py`) now cancels such runs every ten
   minutes: every Build and Test `merge_group` run that is queued or in
   progress and whose branch the git refs API answers 404 for, or names
   another commit than the run's (a re-added last entry gets the same name
   on the same base). A cancelled
   run concludes `cancelled`, which ci-alert ignores (it acts on `failure`).
   To pause it: `gh workflow disable mq-sweep.yml -R ROCm/FastFlowLM`. To see
   what it would cancel now: `gh workflow run mq-sweep.yml -R ROCm/FastFlowLM`,
   a dry run by default. A bypass merge while the queue holds entries
   rebuilds them all; merge through the queue then.
3. **Is the head check kept on the queue path?** The auto-swap bot and
   ci-alert's retry pass `expectedHeadOid`; check that GitHub refuses it
   for a stale head (a test pull request, `gh api graphql` with
   `enqueuePullRequest` and a wrong `expectedHeadOid`), and that
   `gh pr merge --match-head-commit` does the same for a person adding a
   pull request to the queue. Check too that an entry the App adds starts
   a `merge_group` run (one added with the workflow's token would not).
4. **HEADGREEN.** Not used (`ALLGREEN`, so every commit on main is one the
   queue tested). Only if HEADGREEN is ever considered to cut the peak p90:
   find out how it merges entries whose runs have not finished.
5. **The queue ref's shape.** `npu-gate` reads the pull request from
   `refs/heads/gh-readonly-queue/main/pr-<n>-<sha>` and fails the entry if
   the ref differs. Check the first entries' `npu-gate` logs name the pull
   request ("merge_group ...: pull request #n from ROCm/FastFlowLM").
6. **`merge_group.base_sha`.** The changes job diffs it to the entry's
   head to select tests. Check on an entry behind another that the
   selection is that pull request's own change (the changes job's reasons),
   not the entry ahead's too.

## Exit criteria (P6c to P6d)

Each is measured per week on P6c's real `merge_group` runs and pushes to
main (see [where to read them](#metrics-to-watch)); all must hold for a
week before step 4.

1. NPU entry, queued to merged: p90 at most 60 minutes, peak-window p90 at
   most 90.
2. Flaky removals at most 3 a week after retries (ci-alert's one retry per
   head counts as the retry); no timeout removal.
3. Reserved Windows busy at most 0.6 of 09:00 to 17:00 PT; queue job
   queueing p90 at most 10 minutes; HIPEP queueing in queue runs p90 at
   most 10 minutes (shared machines).
4. `summary` on `merge_group` is right: every failed `merge_group` run's
   `summary` failure follows another failed job (ci-alert's comment names
   it) or a failed `npu-gate` (a fork), and no run hangs or is cancelled
   by the workflow itself.
5. Every queue merge's push run is queue-tested: its "Merge queue
   provenance" step set `mq-tested` ("its summary passed, the merge queue
   tested this push"), and the `ci-mq:bypass` issue holds only pushes
   accounted for. The push skip relies on it, and has been on since
   2026-12-17 (`CI_PUSH_RETEST` unset): from the queue going on to then it
   held for all 50 pushes (21 queue-tested, 29 bypasses).
6. The questions in [Q4](#what-to-verify-during-p6c-q4) have answers.
7. Windows coverage after P6d: for each failure in test-win-xrt or
   test-win-hrx on a pull request run that week, read the case's tier in
   its suite (core, variant, `sensitive=("os",)`). A Windows-specific
   failure in a variant case without the os tag is one P6d would leave to
   the queue: tag it before step 4.

## Metrics to watch

| Metric | Simulated | Act when |
|---|---|---|
| NPU entry queued to merged, daily p50/p90 and peak window | p90 about 47 (reserved runners only); peak p90 about 70 | p90 over 60 or peak p90 over 90 for a week: let the queue borrow the pull request pool (`CI_MQ_RUNNER_LABEL` set to a label both pools carry) or raise `max_entries_to_build` to 4 |
| Removals per week by cause (flaky, infra, real, conflict, timeout) | flaky about 1.5 a week at 3%, 3.3 at 6% | flaky still over 3 a week after retries: quarantine in `known_failures.json` |
| Timeout removals | 0 | any: raise the timeout or narrow the queue's scope |
| Reserved Windows busy 09:00 to 17:00 PT; queue job queueing | about 0.2 average, 0.3 busiest hour | busy over 0.6 or queueing p90 over 10 minutes: a third Windows machine or the shared pool; under 0.15 for 2 weeks: lend them to pull requests off-peak |
| Pull request NPU queueing (target p50 2, p90 6 minutes) | — | worse while `ci-mq` is idle over 70%: shrink the reservation off-peak |
| HIPEP queueing in queue runs | p90 17.8 today | over 10: reserve one `oga-hipep` machine (needs the machine owner's consent: only the 5 runners above are reserved) |
| Arrivals | 10.7 a working day | over 16 a working day for a week, or queue runs over 35 minutes: raise `max_entries_to_build` to 4 or 5 and let the queue borrow the pull request pool |
| Runner minutes lost to rebuilds | tens a month | over 10% of queue NPU minutes: lower `max_entries_to_build` |
| Pushes that bypassed the queue | 0 | any: the bypass issue names it; see [Bypass](#bypass) |

Where to read them:

- Removals: failed `merge_group` runs, each with a ci-alert comment on its
  pull request: `gh run list -R ROCm/FastFlowLM --workflow build-and-test.yml
  --event merge_group --status failure --created ">=<monday>" --json url,headBranch`.
  The cause is read from the comment (lost runners, failures already open on
  main, or the pull request's own); a run ci-alert found superseded has no
  comment and is no removal. Retries: ci-alert runs with a `requeue` job.
- Queued to merged: the pull request's `AddedToMergeQueueEvent` to its
  `mergedAt`:
  `gh api graphql -f query='{repository(owner:"ROCm",name:"FastFlowLM"){pullRequest(number:<n>){mergedAt timelineItems(itemTypes:[ADDED_TO_MERGE_QUEUE_EVENT],last:1){nodes{...on AddedToMergeQueueEvent{createdAt}}}}}}'`.
- Windows queueing: the Windows jobs of a `merge_group` run, `started_at`
  minus `created_at`:
  `gh api repos/ROCm/FastFlowLM/actions/runs/<id>/jobs --jq '.jobs[] | select(.name | test("Windows")) | [.name, .created_at, .started_at, .runner_name] | @tsv'`.
- Queue-tested pushes: each push run of main, job `changes`, step "Merge
  queue provenance" (a "Merge queue bypass" or "Merge queue provenance"
  warning shows in the run's annotations).
- Bypasses: the open issue labelled `ci-mq:bypass`.

## Bypass

From P6c on, ci-alert checks the first attempt of every push run of main:
a push that is not queue-tested ([Queue-tested](#queue-tested): no
`merge_group` run with exactly its SHA as head whose `summary` job
concluded `success`) is added to the one open issue labelled
`ci-mq:bypass`. For each entry:

1. Find out why: an admin's bypass merge (bypass mode `pull_request`), main
   not fast-forwarded to the tested commit (Q4 item 1), or a queue run
   whose `summary` did not pass.
2. Read the push's own Build and Test run: a push that is not
   queue-tested always runs its NPU tests (its provenance step warns
   "merge queue bypass" and sets no `mq-tested`). Before P6d that run tests
   the variant cases on every variant, as the queue would have. From P6d on it
   runs the variant cases on the primary variant only; for the rest,
   dispatch Build and Test on main with `-f tier=full`
   (`gh workflow run build-and-test.yml -R ROCm/FastFlowLM --ref main -f tier=full`)
   or read the next nightly, both of which test main's head, the commit
   included. Nothing dispatches this automatically.
3. Close the issue once every push in it is accounted for.
