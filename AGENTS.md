# AGENTS.md

Guidance for coding agents working in this repository. See `README.md` for user-facing documentation; keep it in
sync when you change endpoints, options, provider behaviour or limitations.

## Checking changes

```sh
uv run pytest
```

Tests fake every upstream API with `respx`, so they need no API keys. Lint and coverage aren't set up yet (see the
backlog).

## Backlog

Status as of 2026-12-12: the router works and the tests pass (74 tests, 90% line coverage), but the repository has no
CI, linter or review tooling. The items below follow the setup of the maintainer's other repositories (for example
llm-bench and img-tagger). Items marked **(manual)** need the maintainer: they happen in a web UI or need
credentials.

### Code and config

- [ ] **Ruff.** Add `ruff` to the `dev` dependency group and a `[tool.ruff]` section matching the other
  repositories: `line-length = 120`, lint `select = ["E", "F", "W", "I", "B", "UP", "SIM"]`, `ignore = ["E501"]`.
  With those rules ruff currently reports 7 issues (4 × I001 unsorted imports, SIM102, SIM117, B905
  `zip()` without `strict=`) and would reformat 8 files. Commit the reformatting on its own and list that commit in
  a `.git-blame-ignore-revs` file.
- [ ] **Coverage.** Add `coverage` to the `dev` group and a `[tool.coverage.run]` section (`source` limited to
  `src/api_router`, `relative_files = true`, `branch = true`) so CI can write `coverage.xml` for SonarQube. The gaps
  now: `__main__.py` (the CLI entry point) at 0%, `providers/anthropic.py` at 90%.
- [ ] **Python versions.** `pyproject.toml` says `requires-python = ">=3.11"`, but the code has only been tested on
  3.14, and the other repositories test 3.13 and 3.14. Either test 3.11 and 3.12 in CI too or raise the minimum.
- [ ] **Deprecation warning.** Tests warn: `StarletteDeprecationWarning: Using httpx with starlette.testclient is
  deprecated; install httpx2 instead`. Check what the current FastAPI/Starlette versions expect and update the test
  dependencies.
- [ ] **This file.** Add an overview, the repository layout (`app.py`, `config.py`, `errors.py`, `providers/`) and the
  constraints, such as: listen on localhost by default, never log API keys, keep errors in OpenAI's error format.

### CI (`.github/`)

- [ ] **`workflows/ci.yml`**, based on llm-bench's without the Go/TypeScript steps:
  - a `test` job (Python matrix): `ruff check`, `ruff format --check --diff`, `pytest`, all via
    `uv run --locked --no-build --group dev`;
  - a `sonarqube` job after `test`: `coverage run -m pytest`, `coverage xml`, then
    `SonarSource/sonarqube-scan-action`, skipped for fork PRs.
  - Pin actions to commit SHAs, use `permissions: contents: read` and `persist-credentials: false`.
- [ ] **`workflows/osv-scanner.yml`** for dependency vulnerabilities (copy from llm-bench or img-tagger).
- [ ] **`dependabot.yml`** (img-tagger has one) for uv and GitHub Actions updates.
- [ ] **`sonar-project.properties`**: `sonar.projectKey=juusolatva_api-router`, `sonar.organization=juusolatva`,
  `sonar.sources=src`, `sonar.tests=tests`, `sonar.python.version`, and
  `sonar.python.coverage.reportPaths=coverage.xml`. Check the project key once the project exists.
- [ ] **`.codescene/code-health-rules.json`** (llm-bench has one to start from).

### Services (manual)

- [ ] **SonarQube Cloud:** create the project in the `juusolatva` organization, turn off automatic analysis (CI does
  the analysis), and add `SONAR_TOKEN` as both a repository secret and a Dependabot secret.
- [ ] **CodeScene:** add the repository as a project in CodeScene Cloud.
- [ ] **Gemini Code Assist** and **Sourcery:** enable both GitHub apps for this repository (if they are installed
  for selected repositories only, add `api-router`).
- [ ] **Branch protection** on `main` once CI runs: require the test and SonarQube checks.
