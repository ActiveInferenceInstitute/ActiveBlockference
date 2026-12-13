# Active Inference Skills for ActiveBlockference

Use this portable bundle to choose a procedure and record what its result supports.

| Skill | Observable output | Role |
| --- | --- | --- |
| [Run a discrete perception model](aii-discrete-perception/SKILL.md) | Hand-calculated prior-times-likelihood update | Task skill |

## Choose a workflow

- [repo-460953286](https://github.com/ActiveInferenceInstitute/ActiveBlockference/blob/8bdac0318dbef9ebde3a70c436c036cd23076042/docs/tutorials/README.md) uses `unspecified runtime`. Catalogue status `reference`. Documentary route.

The source links identify reviewed procedures. Check the runtime, input and revision listed by the route before using a retained check as evidence. Record a new observation separately.

## Install or refresh

Use the [pinned Active Inference Skills source](https://github.com/ActiveInferenceInstitute/aii-active-inference-skills/tree/a51b4323f4aab07011948cb223203b9410a256e5) with Python 3.14 or 3.15. Set the source and destination to your checkouts. Review the dry run before installing in a project.

```sh
skills_source=/path/to/aii-active-inference-skills
project=/path/to/agent-project
test "$(git -C "$skills_source" rev-parse HEAD)" = "a51b4323f4aab07011948cb223203b9410a256e5" && \
PYTHONPATH="$skills_source/src" python3.14 -m aii_skills export \
  --target codex --out "$project" --repository ActiveInferenceInstitute/ActiveBlockference --dry-run
```

For Claude Code use `--target claude`. For Markdown that can be read without agent discovery use `--target portable`. An existing managed installation can be upgraded after inspecting conflicts. A fresh export to an empty staging directory gives an independent copy for comparison.

The [selection receipt](repository-selection.json) records the host baseline, source revision, closure and route evidence. The [install manifest](.aii-skills-install.json) maps files to SHA-256 hashes. Each skill directory carries its own license and notices.
