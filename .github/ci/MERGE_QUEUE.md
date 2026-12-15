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
  Without the rule it merges directly, as before.
- `ci-alert.yml` comments on a pull request whose `merge_group` run of
  Build and Test failed (the queue removed it, or, while `summary` is not
  required, merged it anyway), naming the run and the pull requests ahead
  of it in the group. With `CI_MQ_LIVE=true` it also opens or comments on
  the one issue "push to main bypassed the merge queue" (label
  `ci-mq:bypass`) for a push to main that no `merge_group` run tested.

## Order of operations

| # | Step | Who | Effect | Rollback |
|---|---|---|---|---|
| 0 | Preconditions (below) hold | owner | none | — |
| 1 | P6a merged: Build and Test has `merge_group:` and `summary` judges it | pull request | none until step 3: no `merge_group` event exists yet | revert the pull request |
| 2 | Label 3 Linux and 2 Windows NPU runners `ci-mq`; set `CI_MQ_RUNNER_LABEL=ci-mq` | admin | the queue's NPU jobs (P6a) target the reserved machines | remove the label, delete the variable |
| 3 | Ruleset: add the merge queue rule, bypass mode `pull_request`, `summary` **not** required. Observe for a week | admin | every merge goes through the queue; queue runs do not gate | PUT the "before" body |
| 4 | Ruleset: add `summary` as a required status check (P6c). At least a week | admin | a failing queue run removes the entry | PUT the step 3 body |
| 5 | `CI_MQ_LIVE=true` (P6d), once the exit criteria held for a week | admin | Windows and breadth move off the pull request; bypass alerts start | `CI_MQ_LIVE=false` |

GitHub has no "queue on, not required" mode: once the merge queue rule is
on, every merge goes through the queue. Step 3 is the closest to an
observation mode: the queue serialises merges and runs Build and Test on
each merge group, but with no required check it merges an entry as soon as
it is built, whatever its run concludes. The shadow runs of P6b (MQ-mode
runs dispatched on landed commits, on the `ci-mq` machines) are the other
source of data for the week.

### Preconditions

- P6a is on main: `build-and-test.yml` has the `merge_group:` trigger,
  `summary` runs and judges on `merge_group`, and no workflow-level
  `paths:` filter exists (a filtered run would leave the required check
  pending forever).
- Fork pull requests: their code would first run on self-hosted runners in
  the queue. Do not let a fork pull request into the queue until
  `.github/CODEOWNERS` covers `.github/**`, the ruleset has
  `require_code_owner_review: true` (P2; today it is `false`, and the
  patches below keep it so) and the plan job's `.github/**` drift check
  for fork entries is on main. Until then, a maintainer merges a fork pull
  request only after its NPU run on the pull request (`ci:npu`).
- The ruleset still matches the "before" body below: its `updated_at` was
  `2026-11-23T15:57:42.740-08:00` when this was written. If it moved, read
  it again and carry every other change into the bodies.

## Step 2: reserve the runners (D3)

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
`ci-pr` pool label (P6b), and only then are the five machines reserved.
Label the other NPU runners `ci-pr` in the same pull request window.

Rollback: `gh api --method DELETE repos/ROCm/FastFlowLM/actions/runners/<id>/labels/ci-mq`
for each, and `gh variable delete CI_MQ_RUNNER_LABEL -R ROCm/FastFlowLM`.

## Steps 3 and 4: the ruleset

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
check the result with the read-back below.

### In the UI

Settings, Rules, Rulesets, `main-protection`:

1. Step 3. Bypass list: Repository admin, change "Always allow" to "For
   pull requests only". Check "Require merge queue" and set the values in
   the table. Leave every other rule as it is. Save.
2. Step 4. Check "Require status checks to pass". Add `summary`, source
   GitHub Actions. Leave "Require branches to be up to date before
   merging" and "Do not require status checks on creation" unchecked. Save.

### With gh

A PUT replaces the whole ruleset, so each body below carries every field
of the live one. The API has no dry run: the check before is that the live
ruleset still equals "before", the check after is a read-back.

```sh
R=repos/ROCm/FastFlowLM/rulesets/27945553
# Dry run: the live ruleset must still be "before" (rules, bypass, conditions, updated_at).
gh api $R --jq '{updated_at, bypass_actors, conditions, rules}'
# Step 3, then read back.
gh api --method PUT $R --input ruleset-observe.json
gh api $R --jq '[.rules[].type], [.bypass_actors[].bypass_mode], (.rules[] | select(.type == "merge_queue") | .parameters)'
#   expect: ["deletion","non_fast_forward","pull_request","merge_queue"], ["pull_request"], the table's values
gh api repos/ROCm/FastFlowLM/rules/branches/main --jq '[.[].type]'   # what devkit_auto_swap.py merge-mode reads
# Step 4, then read back.
gh api --method PUT $R --input ruleset-required.json
gh api $R --jq '(.rules[] | select(.type == "required_status_checks") | .parameters)'
#   expect: required_status_checks [{"context":"summary","integration_id":15368}], strict false
```

`integration_id` 15368 is the GitHub Actions app (`gh api apps/github-actions --jq .id`):
only a check from Build and Test satisfies `summary`.

`ruleset-before.json` (today; the rollback of step 3):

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

`ruleset-observe.json` (step 3; the rollback of step 4):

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
      "require_code_owner_review": false,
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
      "min_entries_to_merge_wait_minutes": 0}}
  ]
}
```

`ruleset-required.json` (step 4): `ruleset-observe.json` with one more rule
at the end of `rules`:

```json
    {"type": "required_status_checks", "parameters": {
      "strict_required_status_checks_policy": false,
      "do_not_enforce_on_create": false,
      "required_status_checks": [{"context": "summary", "integration_id": 15368}]}}
```

Rollback takes effect at once. Turning the queue off drops the entries in
it: merge them by hand afterwards. Merges are squashes from step 3 on
(`allowed_merge_methods` no longer matters for queued merges): stacked
branches need a rebase on main.

## Step 5: `CI_MQ_LIVE`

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

## What to verify during step 4 (Q4)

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
   `merge_group` run whose `gh-readonly-queue/...` ref is gone. Step 3 may
   answer it early: with no required check an entry merges as soon as it is
   built, so its ref may go while its run is still going.
3. **Is the head check kept on the queue path?** The auto-swap bot passes
   `expectedHeadOid`; check that GitHub refuses it for a stale head (a
   test pull request, `gh api graphql` with `enqueuePullRequest` and a wrong
   `expectedHeadOid`), and that `gh pr merge --match-head-commit` does the
   same for a person adding a pull request to the queue.
4. **HEADGREEN.** Not used (`ALLGREEN`, so every commit on main is one the
   queue tested). Only if HEADGREEN is ever considered to cut the peak p90:
   find out how it merges entries whose runs have not finished.

## Exit criteria (P6c to P6d)

Each measured per week; 1, 2, 5 and 6 only once the queue is required.

1. NPU entry, queued to merged: p90 at most 60 minutes, peak-window p90 at
   most 90.
2. Flaky removals at most 3 a week after retries; no timeout removal.
3. Reserved Windows busy at most 0.6 of 09:00 to 17:00 PT; queue job
   queueing p90 at most 10 minutes; HIPEP queueing in queue runs p90 at
   most 10 minutes (shared machines).
4. `summary` on `merge_group` (shadow runs in P6b) is stable: no hang and no
   wrong verdict from the workflow itself.
5. The four items above have answers.
6. Windows on the pull request against Windows in the queue: count "green on
   the pull request, red in the queue" and the reverse. A Windows failure on
   a pull request that neither the os-sensitive cases nor the overlay
   reproduce means a missing tag: add it before step 5.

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
| Pushes that bypassed the queue | 0 | any: the bypass issue names it; find out why |

Where to read them:

- Removals: failed `merge_group` runs, each with a ci-alert comment on its
  pull request: `gh run list -R ROCm/FastFlowLM --workflow build-and-test.yml
  --event merge_group --status failure --created ">=<monday>" --json url,headBranch`.
  The cause is read from the comment (lost runners, failures already open on
  main, or the pull request's own).
- Queued to merged: the pull request's `AddedToMergeQueueEvent` to its
  `mergedAt`:
  `gh api graphql -f query='{repository(owner:"ROCm",name:"FastFlowLM"){pullRequest(number:<n>){mergedAt timelineItems(itemTypes:[ADDED_TO_MERGE_QUEUE_EVENT],last:1){nodes{...on AddedToMergeQueueEvent{createdAt}}}}}}'`.
- Windows queueing: the Windows jobs of a `merge_group` run, `started_at`
  minus `created_at`:
  `gh api repos/ROCm/FastFlowLM/actions/runs/<id>/jobs --jq '.jobs[] | select(.name | test("Windows")) | [.name, .created_at, .started_at, .runner_name] | @tsv'`.
- Bypasses: the open issue labelled `ci-mq:bypass`.
