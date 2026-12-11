# ci-baselines

Data branch for CI; it shares no history with main and holds no code.

- `devkit-bench/baseline.json`: the dev-kit bench baseline (GSM8K accuracy and
  perf per runtime, model and machine kind) that dev-kit pull requests are
  compared with. Schema and rules: `.github/script/devkit-bench/report.py` on main.

Written only by `.github/workflows/devkit-bench-baseline.yml` on main, with the
dev-kit swap GitHub App's token, when a pull request whose dev-kit binaries it
swapped in is merged, after a nightly bench, or after a seeding dispatch. A
ruleset blocks other updates, deletion and force pushes.

The first commit holds the nightly baseline of 2026-12-05 (Build and Test run
47489325558), taken from its artifact.
