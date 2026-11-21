# AGENTS.md — llama-autoloader codebase conventions

Conventions for AI agents (and humans) working in this repo. Keep this file short and
actionable — it is read by agents with limited context.

## Official documentation
- `DOCUMENTATION.md` is the authoritative system reference (architecture, config, API,
  slot state, engine integration). **When you add a subsystem, endpoint, or change a key
  mechanism, update the matching section in the same commit.**
- `README.md` is user-facing: quick start, ports, env vars, sidecar config, API examples.
  Keep its examples runnable.
- `tests/README.md` documents the test layout, isolation strategy, and fake-backend
  approach. Update it when you add a test file or fixture.

## Build / test
- Canonical full suite: `python -m pytest tests/ test_server.py -q` (or
  `python -m pytest -q` — `temp/` is in `norecursedirs`).
- Scoped: `python -m pytest tests/<file> -q`. Run the full suite at milestones.
- **Do not add `-x` to a full run.** A single Windows socket failure truncates the run
  and the reported "N passed" hides every test after it. Re-run without `-x` before
  reporting a count.
- **Do not run two pytest suites concurrently on this machine** — parallel runs exhaust
  Windows ephemeral ports/Winsock buffers (`WinError 10055`).
- `pytest.ini`'s `asyncio_default_fixture_loop_scope = session` is load-bearing: it keeps
  ONE ProactorEventLoop for all async tests. Do not remove it or override `event_loop`
  per test.
- `tests/test_real_model.py` reports 3 errors when the pinned CUDA backend binary or tiny
  GGUF is absent. That is the environment gate, not a regression; the default suite is
  otherwise green without any real llama.cpp binary or model.

## Layout / architecture
- `server.py` — FastAPI app, `ModelManager`, load/unload/eviction, proxy routes.
- `tcp_forwarder.py` — raw-TCP OpenAI proxy, liveness probes, dead-backend recovery.
- `model_queue.py` — per-model FIFO tickets ordering requests against state save/restore.
- `bridge_adapter.py` — engine launch seam (`engines.*` argv templates, derived config).
- `logger.py` — console tee + rotating-file logging (`logs/`).
- `static/` — WebUI (`index.html`, `app.js`, `styles.css`).
- `restart.py` — model-level restart; `restart_server.py` — in-place server re-exec that
  preserves KV state.
- Runtime data (never edit by hand): `states/`, `temp/`, `logs/`, `engine_cards/`,
  `strata_cards/`, `models_list.json`, `load_status.json`.

## Ports (three per instance)
- Main WebUI + OpenAI API: `launcher.port` in `config.yaml` (default `9124`) or `--port`.
  `start.bat` runs on **1234**.
- Internal FastAPI/uvicorn: `--internal-port` → `$AUTOLOADER_INTERNAL_PORT` → `1235`.
  If the default is busy it auto-advances; an explicit busy port fails fast.
- Spawned engines: `launcher.base_port` (`9001+`) or `--base-port`.
- Do not assume 9124. Resolve the live port from the startup banner or `config.yaml`.

## Code style
- **4-space** indentation, PEP 8. No tabs.
- Double-quoted strings are the house style in `server.py` and most modules. Do not
  mass-reformat quotes; match the file you are editing.
- No formatter/pre-commit config exists (`ruff` is installed but unconfigured). Keep
  diffs minimal and local; do not run whole-file reformatters.
- Never hardcode magic numbers/strings. Constants live in the module that owns them
  (or `config.yaml` for tunables); reference them from tests instead of duplicating.

## Comment style
- A comment on a setting/constant documents **what it does**: purpose, units, default,
  and off-state (`0 = off`).
- **No changelog archaeology.** Do not reference `BUG_XXXX`, "Fix #N", or "changed from
  X to Y" history — `git blame` is the history.
- A one-line rationale for a non-obvious default is fine.

## Settings / knobs
- Configurable behavior belongs in `config.yaml` (launcher, engines, models, gpu,
  logging). `AUTOLOADER_CONFIG` overrides the config path.
- Env-only tunables are read as `os.environ.get("AUTOLOADER_X", default)`; `0`/`None`
  disables a cap. Keep names stable and document the off-state in `README.md`.
- Per-model overrides go in the sidecar `<model>.gguf.json`, never in code.

## WebUI GPU rule (important)
- The browser shares the physical GPU with inference. Continuous compositing steals
  tokens/s: **no `animation: ... infinite`**, no `backdrop-filter` on persistent/sticky
  chrome, and no `transition: width/height` on values that update during streaming.
- Update polling DOM only when the value changed (`setTextIfChanged` /
  `setHTMLIfChanged` in `static/app.js`); prefer in-place updates over rebuilding.
- Honour `@media (prefers-reduced-motion: reduce)`.
- Regression pin: `tests/test_e2e_startup.py::test_static_styles_css`. Extend it before
  adding motion or blur.

## Git / commit hygiene
- Commit format: `type(scope): summary` (e.g. `fix(webui): ...`, `docs(bug): ...`).
- No pre-commit hooks and no version-bump scheme in this repo. Nothing rewrites your
  staged files; review `git diff` yourself before committing.
- **Never stage unrelated WIP.** If a file mixes your change with the user's, stage
  hunks selectively.
- Resolve short hashes to full via `git rev-parse` before citing them.

## Bug tracking & lessons
- **Bug tracker** (`.bug_tracker/`, **tracked**): one file per bug —
  `BUG_NNNN_<slug>.md` (zero-padded, next free number, never reused). Open bugs at the
  root; when fixed, **move** the file into `.bug_tracker/fixed/` (never delete). Follow
  the template in `.agent_lessons/bug-tracker-entry-format-convention.md`; check the
  tracker before filing.
- **Lessons** (`.agent_lessons/`, **tracked**): atomic project memories with YAML
  frontmatter (`tags`, `scope: [llama-autoloader]`, `confidence`, `last_validated`).
  **Grep this directory before debugging a known area** — the exact gotcha is often
  already written down. Save a lesson after a non-trivial fix and commit it with the fix.

## Test discipline
- Every test gets an isolated `ModelManager` from `tests/conftest.py` fixtures, rooted in
  `tmp_path`. The fixture swaps the module-level `server.manager` and restores it.
- **Never let a test touch live state**: no reads/writes of the real `config.yaml`,
  `states/`, `engine_cards/`, `strata_cards/`, `models_list.json`, or `load_status.json`,
  and no live HTTP against 127.0.0.1. A manual script against production is a user
  decision, never a test default.
- Root-level `test_*.py` files live in `conftest.py::collect_ignore` because they make
  live HTTP calls at import time. Do not add new ones.
- Assert behavior through the public surface; when a test must match a configured value,
  import the constant/source instead of hardcoding it.

## Operations
- The live instance on **127.0.0.1:1234** is commonly the control plane for the LLM the
  agents are running on. Killing it drops the resident model; prefer the user/supervisor
  restarting it.
- Before restarting, compare the process start time with `server.py` / `tcp_forwarder.py`
  mtimes — if the process is newer than the code, it already runs the change.
- Prefer `restart_server.py`/`restart_server.bat` (saves KV, re-execs, restores) over a
  hard kill. Do not launch a second instance while a restart is in flight.
- `max_loaded_models` defaults to **1**: loading any other model evicts the resident LLM.
  Plan for the "brain" being out during a smoke test.

## Do / don't
- Don't add a cap/limit that double-covers an existing bound (redundant logic).
- Don't silently drop content; make truncation recoverable (point at the source).
- Don't leave trash in the repo root — use `temp/` for scratch files.
- Prefer minimal, safe changes; DRY; single source of truth.
