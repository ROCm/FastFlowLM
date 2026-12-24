# FastFlowLM skills

Windows 11 x64 with an AMD XDNA2 NPU. Each skill is self-contained and can reuse existing Python and FastFlowLM installations. They download only missing models and retain them under the current user's FLM model root.

| Skill | Local models | Output |
| --- | --- | --- |
| [OCR](local-ocr/SKILL.md) | `minicpm-ocr:1.0` | Image text, Markdown and JSON |
| [Translation](local-translate/SKILL.md) | `hy-mt3-flash:1.8b` | Translated text and JSON. Defaults to English to Chinese. |
| [Meeting minutes](local-meeting/SKILL.md) | `r2t2:1.7b`, `qwen3-it:4b` | Original transcript, Markdown minutes in the spoken language and JSON |

The launcher checks Windows and the local XDNA2 driver before any download. For a missing driver or one below 32.0.203.311, the agent asks before running the driver helper. Windows Update must offer a compatible AMD driver. Only the helper requests elevation. If a restart is required, restart Windows and retry. CI never installs drivers.

Compatible Python, FLM and models are reused. Only missing models are pulled (Hugging Face, then ModelScope). Set `FLM_EXE` to an absolute path for a custom installation. The skill starts its own server and asks you to unload models on port 52625 if needed.

FastFlowLM skill maintainers update the Windows release URL, SHA256, runtime version and model tags together in each copy of `scripts/flm.py` when a release changes model support. CI checks that all copies of the runtime, launcher and evaluation hooks match. Verify the release checksum and rerun AMD Skills Checks before merging.

## Package

Run `uv run --script .github/script/skill-package/package.py` with Python 3.10+ to build one standalone WorkBuddy ZIP per skill in `dist/`. Use `--skill <name>` for one. Packages include the local runtime scripts and exclude evaluation files. Import a ZIP under **Skills > Add Skill > Upload Skill**.

On the default branch, **Actions > Package Skills > Run workflow** builds all ZIPs manually. Download them from **Artifacts** within 14 days. Add new platforms to `TARGETS` in [package.py](../.github/script/skill-package/package.py) and the workflow choices.

## Evaluate

**AMD Skills Checks** runs for changes under `skills/`, `.github/script/skill-test/`, `.github/script/skill-package/` or either skills workflow. Pushes to any branch of `ROCm/FastFlowLM` can run NPU evaluations. Pull requests and forks run structure only. Packaging stays manual.

Configure `SKILLGAUGE_ANTHROPIC_API_KEY` and `SKILLGAUGE_ANTHROPIC_BASE_URL` (HTTPS gateway root without `/v1/messages`) as repository secrets. Existing repository secrets work without reconfiguration. Keep `skills-evals` unrestricted for automatic evaluation on all branches. Set `SKILLGAUGE_ANTHROPIC_MODEL` only for a different Opus deployment. If either secret is missing, the job skips evaluation.

Path filters control triggers only. To require approval later, configure required reviewers on `skills-evals`, move both secrets into that environment and remove their repository copies.

On `main`, select **Run workflow** to evaluate manually. The `skills-evaluation` artifact contains `behavioral-report.json` and `routing-report.json`. Routing tests all three skills together. The behavioral job checks Windows 11 and the AMD NPU, installs Claude Code, checks gateway access for both Claude Code and the SkillGauge judge, then prepares the four models and tests all skills on the same runner. No interactive login is required. Use only test data. Prompts and tool output may reach the model provider.

Each `evals/machine.yml` requests Windows. Before each behavioral case that needs an input, `evals/hooks.py` downloads the original sample from the pinned FastFlowLM URL in `evals/fixtures.json`, verifies its size and SHA256, and stages it in the case workspace. Teardown deletes the sample. Missing-input and routing cases have no downloads. User inference never reads test fixtures.

Auto selection prefers the dedicated Strix Halo (`xconucstrhalo86`, label `stx-halo`). It checks jobs in both queued and in-progress repository runs. If a running job occupies the Halo, the evaluation requests the shared Windows `npu` and `sweep` labels. This check runs once before scheduling. It cannot detect an offline machine or reserve a runner. Manual runs on `main` can override the pool. FLM must confirm a ready `aie2p` NPU and the `flm` backend.
