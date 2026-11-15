---
tags: [bridge-engine, artifact-picker, auto-sidecar, ninfer, webui]
scope: [llama-autoloader]
aliases: [engine-artifact-picker, auto-sidecar-write, engine-artifacts-endpoint]
related: [[ninfer-bridge-cards-only-sidecars-next-to-artifacts]] [[bridge-card-model-id-vs-overlay-key-invariant]] [[bridge-card-hub]] [[bridge-card-model-id-flow]]
status: active
confidence: verified
author: coder_bridge-build_20261115_141759.jsonl
last_validated: 2026-11-15
---

# Engine artifact picker + auto-sidecar (WebUI bridge-card creation)

Lets a user create an engine bridge card entirely from the WebUI with no hand-edited
JSON: pick an artifact from a list, the server creates the sidecar next to it on save,
and the card registers immediately. (llama-autoloader @ branch `main` post-config
`artifact_ext`/`artifacts_dir` commit; symbols greppable, not line-pinned.)

## The three moving parts (`server.py`)

- `GET /v1/engines/{name}/artifacts` → `ModelManager._scan_engine_artifacts`: recursive
  `os.walk` of `engines.<name>.artifacts_dir` for files ending in `artifact_ext`,
  excluding `*.json`, `*.shared-settings.json`, hidden (leading `.`), and `__pycache__`.
  Reports `path`/`size`/`has_sidecar`/`sidecar_path`. Empty list = engine has no picker
  configured → the WebUI falls back to the manual `engine_config` input. 400 on unknown engine.
- `ModelManager.write_engine_config(artifact_path, name, engine)`: writes
  `{<config_key>: str(artifact.resolve()), model_name: name}` to
  `<artifact-dir>/<artifact-stem>.json` via `_atomic_write_text`. **Never clobbers** —
  two guards: (1) a content-matched sidecar (config_key VALUE points at this artifact)
  is reused verbatim, preserving extra keys; (2) if `_content_matched_sidecar` returns
  None but a file already sits at the derived `<stem>.json`, it belongs to a **different**
  artifact (sidecar filenames are arbitrary) — raise `SidecarCollision` (handler → **409**),
  never overwrite.
- `add_engine_card_ep`: exactly one of `artifact` / `engine_config` (else 400). On the
  artifact path, validates the file exists, calls `write_engine_config`, then sets
  `cfg.engine_config` to the **resolved sidecar path BEFORE** `config_stem = cfg_path.stem`
  — so the card file key (`cards_dir/<stem>.json`) and the collision check key off the
  resolved sidecar, not the artifact basename.

## Critical invariants

- **`has_sidecar` is content-based, not filename-based.** `_content_matched_sidecar(artifact,
  config_key)` globs `*.json` in the artifact's own dir, parses each, and matches on the
  sidecar's `config_key` **field value** (case/separator-insensitive via
  `_normalize_artifact_ref`). A sidecar may be named anything; a file NAMED
  `<stem>.json` that points at a DIFFERENT artifact is NOT this artifact's sidecar.
  The whole point: the sidecar lives next to the artifact but its name is irrelevant.
- **Sidecar config value is ABSOLUTE** (`str(resolve())`): ninfer has no cwd, so a
  relative artifact path breaks launch. Mirrors [[ninfer-bridge-cards-only-sidecars-next-to-artifacts]].
- **Card file key = resolved sidecar STEM, not model id** — same rule as
  [[bridge-card-model-id-vs-overlay-key-invariant]]. Consequence: two same-basename
  artifacts in different subdirs (`dir1/x.ninfer`, `dir2/x.ninfer`) resolve to sidecars
  with the same stem `x` → same card key → the second add returns **409** ("points at a
  different engine config"), guarded by reading the existing card file's `engine_config`
  and comparing `Path(existing_ec).resolve() != cfg_path.resolve()`. The **resolve() is
  load-bearing**: a lexical compare gave a spurious 409 on legacy `engine_config` re-adds
  spelled differently (relative/abs/case). Same-sidecar re-add falls through to the id 409.
- **`EngineCardCreate.engine_config` is `Optional=None`** so an artifact-only body does
  NOT trip a pydantic 422; the exactly-one guard is a handler 400. No separate
  `model_name` field — `name` is BOTH the display name and the sidecar's `model_name`.
- **Overlay fields** (`description`,`tags`,`extra_args`,`min_free_vram_mib`,`pinned`,
  `default`) are copied onto `cfg` (only when not None, so None never overwrites a
  config-derived default) before `save_engine_card`. `_normalize_engines` needs no
  change — its shallow `dict(spec)` copy passes the new engine keys through.
- **Known trade-off:** on a collision 409 the sidecar was already written before the
  guard, so a 409 can leave an orphan sidecar (harmless: valid, points at the artifact,
  reused on a later legit add of that artifact). Accepted per plan.

## Decision not in the plan

`has_artifacts` boolean added to `GET /v1/engines` responses (artifacts_dir AND
artifact_ext present) so the UI can decide picker-vs-fallback without an extra round trip;
`loadEngineOptions` calls `loadArtifactOptions` on selection and on `ea-engine` change.
The artifact `<select>` shows the full path (disambiguates same-basename dirs) + a
"sidecar exists / new sidecar" hint. `loadArtifactOptions` degrades to the manual path on
a fetch error so the modal is always usable.

Tests: `tests/test_bridge_engines.py` (11 added, `_ninfer_manager` helper = native-exe
engine + picker keys, no interpreter needed). Schema-level 422-class rejection tested via
`pytest.raises(ValidationError)` on `EngineCardCreate`; logic 400/409 via handler calls —
the distinction the plan asked to pin.
