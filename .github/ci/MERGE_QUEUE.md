# Merge queue runbook (P6)

How main's merge queue is turned on, watched and, if needed, turned off.
Nothing in CI changes until an owner does the steps below: `merge_group`
runs only exist once ruleset 27945553 has the merge queue rule, and
everything keyed on the repository variable `CI_MQ_LIVE` keeps today's
behaviour while it is unset or `false`. Until `CI_MQ_LIVE` is `true`, the
Windows NPU tests and the rest of the coverage destined for the queue stay
on the pull request (D1(3)).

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
  again, once per head, with the auto-swap App's token (environment
  `devkit-auto-swap`). Nothing is said on an entry the queue has rebuilt.
- `ci-alert.yml` reads every push run of main (first attempt). Once main's
  rules require the queue, a push that no `merge_group` run tested opens
  or comments on the one issue "push to main bypassed the merge queue"
  (label `ci-mq:bypass`); see [Bypass](#bypass). Before that it writes
  nothing.

## Order of operations

This is the plan's order (section 8.3). GitHub has no "queue on, not
required" mode: once the merge queue rule is on, every merge goes through
the queue, and the queue only waits for required checks. So the
observation is split in two: shadow runs with no queue (P6b), then the
queue and the required `summary` together (P6c).

| # | Phase | Step | Who | Effect | At least | Rollback |
|---|---|---|---|---|---|---|
| 0 | — | The preconditions below hold, all of them | owner | none | — | — |
| 1 | P6a | Build and Test has `merge_group:`, `summary` judges it, the plan job has the fork `.github/**` drift check; ci-alert handles `merge_group` (on main with this runbook) | pull request | none: no `merge_group` event exists yet | 1–2 days | revert the pull request |
| 2 | P6b | Shadow week. Label 3 Linux and 2 Windows NPU runners `ci-mq`, the other NPU runners `ci-pr`; set `CI_MQ_RUNNER_LABEL=ci-mq`. Build and Test dispatches a queue-mode run on each landed commit on the `ci-mq` machines. **No ruleset change** | admin | the shadow runs; pull requests merge as today | 1 week | remove the labels, delete the variable |
| 3 | P6c | One ruleset PUT: the merge queue rule, `summary` required, bypass mode `pull_request` (and `require_code_owner_review: true`, if P2 has not set it). In the same window: `CI_PUSH_TESTS=off` and the fork NPU tests move to the queue, as the Build and Test branch provides them. Answer the four questions in [Q4](#what-to-verify-during-p6c-q4) | admin | every merge goes through the queue; a failing queue run removes the entry; Windows stays on the pull request | 1 week of exit criteria 1–6 | PUT `ruleset-p2.json`; `CI_PUSH_TESTS=on` |
| 4 | P6d | `CI_MQ_LIVE=true` | admin | Windows and breadth move off the pull request | 2 weeks | `CI_MQ_LIVE=false` |

P6c blocks every merge from its first day. If the queue itself misbehaves,
the rollback (turning the rule off) takes effect at once.

### Preconditions

All of these are hard: if one is missing, do not start step 3.

- P6a is on main: `build-and-test.yml` has the `merge_group:` trigger,
  `summary` runs and judges on `merge_group` under the check name
  `summary`, and no workflow-level `paths:` filter exists (a filtered run
  would leave the required check pending forever).
- Fork pull requests. Once the rule is on, every merge is a queue merge,
  so a fork's approved pull request runs its own workflow definition (the
  merge group's) on the self-hosted runners. That is safe only with all
  three of (plan risk 5):
  1. `.github/CODEOWNERS` on main, covering `.github/**` with the CI
     owners;
  2. the ruleset's `require_code_owner_review: true` (P2; today it is
     `false`). `ruleset-p2.json` below is that change alone; the P6c body
     keeps it `true`;
  3. the plan job's `.github/**` drift check for fork entries on main (in
     P6a): `dismiss_stale_reviews_on_push` stays `false` (auto-swap needs
     it), so a fork can push a `.github/**` change after its approval.
  There is no "merge forks by hand meanwhile" fallback: with the rule on,
  a maintainer's merge is a queue merge too.
- P6b's exit: shadow runs' `summary` stable (exit criterion 4), the
  reserved runners' load within criterion 3, and the shadow runs' p90 at
  most 35 minutes.
- The environment `devkit-auto-swap` (deployment branches: main only)
  holds the App's key: ci-alert's `requeue` job uses it as the auto-swap
  bot does. A required reviewer on that environment would hold every
  retry.
- The ruleset still matches the "before" body below (or `ruleset-p2.json`
  once P2 is done): its `updated_at` was `2026-11-23T15:57:42.740-08:00`
  when this was written. If it moved for another reason, read it again
  and carry that change into the bodies.

## Step 2 (P6b): reserve the runners (D3)

The queue gets 3 Linux and 2 Windows NPU runners. Windows: two of the
machines without `oga-hipep`, from `xconucgpt1-21` (id 62),
`xconucgpt1-22` (63) and `xconucstr283` (74); not `xsjnuckrck01`. The three
`oga-hipep` machines stay shared: the queue's HIPEP jobs run there. Linux:
any three online `npu` machines.

```sh
for id in <linux-1> <linux-2> <linux-3> <win-1> <win-2>; do
  gh api --method POST repos/ROCm/FastFlowLM/actions/runners/$id/labels -f 'labels[]=ci-mq'
done
gh variable set CI_MQ_RUNNER_LABEL -R ROCm/FastFlowLM --body ci-mq
# read back
gh api repos/ROCm/FastFlowLM/actions/runners --jq '.runners[] | select(any(.labels[]; .name == "ci-mq")) | .name'
```

A label cannot exclude a runner: pull request jobs keep landing on the
`ci-mq` machines until Build and Test's pull request jobs require the
`ci-pr` pool label, and only then are the five machines reserved. Label
the other NPU runners `ci-pr` in the same window (the same loop with
`labels[]=ci-pr`).

Rollback: `gh api --method DELETE repos/ROCm/FastFlowLM/actions/runners/<id>/labels/ci-mq`
for each (likewise `ci-pr`), and `gh variable delete CI_MQ_RUNNER_LABEL -R ROCm/FastFlowLM`.

## Step 3 (P6c): the ruleset

The queue parameters (plan section 6, appendix D):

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
2. Pull request rule: "Require review from Code Owners" on (if P2 has not
   done it).
3. "Require merge queue", with the values in the table.
4. "Require status checks to pass": add `summary`, source GitHub Actions.
   Leave "Require branches to be up to date before merging" and "Do not
   require status checks on creation" unchecked.

Leave every other rule as it is.

### With gh

A PUT replaces the whole ruleset, so each body below carries every field
of the live one. The API has no dry run: the check before is that the live
ruleset still equals "before" (or `ruleset-p2.json`), the check after is a
read-back.

```sh
R=repos/ROCm/FastFlowLM/rulesets/27945553
# Dry run: the live ruleset must still be "before" or ruleset-p2.json (rules, bypass, conditions).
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

`ruleset-p2.json` (P2, once `.github/CODEOWNERS` is on main; the rollback
of P6c): "before" with `"require_code_owner_review": true`, nothing else
changed.

`ruleset-p6c.json` (P6c):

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

Rollback (`gh api --method PUT $R --input ruleset-p2.json`, and
`CI_PUSH_TESTS=on`) takes effect at once. Turning the queue off drops the
entries in it: merge them by hand afterwards. Merges are squashes from
P6c on (`allowed_merge_methods` no longer matters for queued merges):
stacked branches need a rebase on main.

## Step 4 (P6d): `CI_MQ_LIVE`

```sh
gh variable set CI_MQ_LIVE -R ROCm/FastFlowLM --body true
gh variable list -R ROCm/FastFlowLM | grep CI_MQ_LIVE
```

Rollback: `gh variable set CI_MQ_LIVE -R ROCm/FastFlowLM --body false`.
Fill in the switch's `observe_until` (the day the P6c exit criteria had
held for a week) and `delete_by` (P6d + 2 weeks) in `.github/ci/manifest.yml`
in the same week. Roll back when, in any week up to `delete_by`, the queue
stops more than 2 Windows-only failures that neither the os-sensitive cases
nor the Windows overlay covered; add the missing tag or detector rule, then
switch again.

## What to verify during P6c (Q4)

1. **Does main fast-forward to the commit the queue tested?** After a queue
   merge, compare `git rev-parse origin/main` with the `headSha` of that
   entry's run (`gh run list -R ROCm/FastFlowLM --workflow build-and-test.yml
   --event merge_group --json headSha,headBranch,conclusion`). If it does
   not, the push run builds its own packages instead of reusing the
   queue's, and the bisect tooling adjusts. ci-alert's bypass check already
   accepts a passing run of the same tree.
2. **Does GitHub cancel a run when it deletes the queue ref?** Remove an
   entry by hand while its run is going and look at that run's conclusion.
   If it keeps running, Build and Test needs an early step that ends a
   `merge_group` run whose `gh-readonly-queue/...` ref is gone. (ci-alert
   already says nothing on a failed run whose entry the queue has rebuilt.)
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

## Exit criteria (P6c to P6d)

Each measured per week; 1, 2, 5 and 6 only in P6c, 3 and 4 in P6b and P6c.

1. NPU entry, queued to merged: p90 at most 60 minutes, peak-window p90 at
   most 90.
2. Flaky removals at most 3 a week after retries (ci-alert's one retry per
   head counts as the retry); no timeout removal.
3. Reserved Windows busy at most 0.6 of 09:00 to 17:00 PT; queue job
   queueing p90 at most 10 minutes; HIPEP queueing in queue runs p90 at
   most 10 minutes (shared machines).
4. `summary` on `merge_group` (shadow runs in P6b) is stable: no hang and no
   wrong verdict from the workflow itself.
5. The four items above have answers.
6. Windows on the pull request against Windows in the queue: count "green on
   the pull request, red in the queue" and the reverse. A Windows failure on
   a pull request that neither the os-sensitive cases nor the overlay
   reproduce means a missing tag: add it before step 4.

## Metrics to watch

| Metric | Simulated | Act when |
|---|---|---|
| NPU entry queued to merged, daily p50/p90 and peak window | p90 about 47 (C=1); peak p90 about 70 | p90 over 60 or peak p90 over 90 for a week: let the queue borrow the pull request pool (C=2) or build 4 |
| Removals per week by cause (flaky, infra, real, conflict, timeout) | flaky about 1.5 a week at 3%, 3.3 at 6% | flaky still over 3 a week after retries: quarantine in `known_failures.json` |
| Timeout removals | 0 | any: raise the timeout or narrow the queue's scope |
| Reserved Windows busy 09:00 to 17:00 PT; queue job queueing | about 0.2 average, 0.3 busiest hour | busy over 0.6 or queueing p90 over 10 minutes: a third Windows machine or the shared pool; under 0.15 for 2 weeks: lend them to pull requests off-peak |
| Pull request NPU queueing (target p50 2, p90 6 minutes) | — | worse while `ci-mq` is idle over 70%: shrink the reservation off-peak |
| HIPEP queueing in queue runs | p90 17.8 today | over 10: reserve one `oga-hipep` machine (needs the owner's consent, beyond D3) |
| Arrivals | 10.7 a working day | over 16 a working day for a week, or queue runs over 35 minutes: build 4 to 5, C=2 |
| Runner minutes lost to rebuilds | tens a month | over 10% of queue NPU minutes: lower build |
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
- Bypasses: the open issue labelled `ci-mq:bypass`.

## Bypass

From P6c on, ci-alert checks the first attempt of every push run of main:
a push whose commit no `merge_group` run tested (nor, with a passing run,
its tree) is added to the one open issue labelled `ci-mq:bypass`. For
each entry:

1. Find out why: an admin's bypass merge (bypass mode `pull_request`), or
   main not fast-forwarded to the tested commit (Q4 item 1).
2. Test the commit as the queue would have (plan T3, "alert and re-run
   T2"): dispatch Build and Test on main at that commit in the queue's
   mode, as the P6b shadow runs are dispatched. ci-alert does not dispatch
   it itself yet.
3. Close the issue once every push in it is accounted for.
