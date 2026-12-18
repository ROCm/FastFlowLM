# FastFlowLM skills

Windows 11 x64 with an AMD XDNA2 NPU. The skills share Python and FastFlowLM setup. They download only missing models and retain them under the current user's FLM model root.

| Skill | Local models | Output |
| --- | --- | --- |
| [OCR](local-ocr/SKILL.md) | `minicpm-ocr:1.0` | Image text, Markdown and JSON |
| [Translation](local-translate/SKILL.md) | `hy-mt3-flash:1.8b` | Translated text and JSON. Defaults to English to Chinese. |
| [Meeting minutes](local-meeting/SKILL.md) | `r2t2:1.7b`, `qwen3-it:4b` | Original transcript, Markdown minutes in the spoken language and JSON |

The launcher checks Windows and the XDNA2 device before setup. Set `FLM_EXE` to an absolute path for a custom installation. The skill starts its own server and asks you to unload models on port 52625 if needed.

FastFlowLM skill maintainers update the Windows release URL, SHA256, runtime version and model tags together in [flm.py](_shared/flm.py) when a release changes model support. Verify the release checksum and rerun AMD Skills Checks before merging.

## Package

Run `uv run --script .github/script/skill-package/package.py` with Python 3.10+ to build one standalone WorkBuddy ZIP per skill in `dist/`. Use `--skill <name>` for one. Packages include the runtime from `_shared/`. Import a ZIP under **Skills > Add Skill > Upload Skill**.

On the default branch, **Actions > Package Skills > Run workflow** builds all ZIPs manually. Download them from **Artifacts** within 14 days. Add new platforms to `TARGETS` in [package.py](../.github/script/skill-package/package.py) and the workflow choices.

## Evaluate

1. Set the Actions secrets `SKILLGAUGE_ANTHROPIC_API_KEY` (gateway subscription key) and `SKILLGAUGE_ANTHROPIC_BASE_URL` (HTTPS gateway root without `/v1/messages`) in `ROCm/FastFlowLM`. Set the optional Actions variable `SKILLGAUGE_ANTHROPIC_MODEL` only if your Opus deployment differs from `Claude-Opus-4.6`.
2. **AMD Skills Checks** runs on pushes and pull requests to any branch when files under `skills/` or `.github/script/skill-test/`, or the workflow file `.github/workflows/amd-skills-evals.yml`, change. Once the workflow is on `main`, you can also select **Run workflow** there.
3. Open `behavioral-report.json` in the `skills-evaluation` artifact.

Pull requests and runs missing either secret check structure only. After adding a secret, select **Re-run all jobs** on the latest push run. The behavioral job checks Windows 11 and the AMD NPU, installs Claude Code, checks gateway access for both Claude Code and the SkillGauge judge, then prepares the four models and tests all skills on the same runner. No interactive login is required. Use only test data. Prompts and tool output may reach the model provider.

Auto selection prefers the dedicated Strix Halo (`xconucstrhalo86`, label `stx-halo`). If an in-progress repository job is using it, the evaluation requests the shared Windows `npu` and `sweep` labels. This check runs once before scheduling. It cannot detect an offline machine or reserve a runner. Manual runs on `main` can override the pool. FLM must confirm a ready `aie2p` NPU and the `flm` backend.
