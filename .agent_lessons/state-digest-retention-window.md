---
tags: [kv-cache, state-save, session-digest, ninfer, retention, eviction, bug-0024]
aliases: [state-digest-retention-window, save-slot-does-not-evict, 409-vs-503-state-save]
related:
  - "[[kv-save-restore-when-nothing-evicted]]"
  - "[[state-file-save-restore-lifecycle-and-retention]]"
  - "[[ninfer-bridge-engine-facts]]"
  - "[[autoloader-slot-action-error-observability-gap]]"
confidence: verified
last_validated: 2026-11-19
scope: [llama-autoloader, ninfer]
---

# A state save cannot evict a sibling; the engine's retention window already did

Chasing BUG_0024 ("a sibling's large save evicts a co-slot session") showed the premise
is false and the failure is a retention-window problem. Facts verified in
`ninfer-all/src/runtime/engine/engine_core.h` + autoloader `logs/console.log`
(2026-11-18 13:48–14:25) and by reading the live `GET /slots`.

## 1. `save_slot` never evicts another catalog cell

`EngineCore::save_slot` (`engine_core.h` ≈L538) takes `execution_mutex_`,
`require_settled_slot(slot)`, `require_session_digest(view, expected_digest)`,
`save_continuation(*view.handle, …)`, then `bind_slot_session(slot, path)`. Only the
target cell is read. So **reordering a save-all cannot prevent a sibling's digest from
disappearing** — and blamed saves are usually just the next line in the log.

The side effect that *does* matter: `bind_slot_session` binds the cell to the file, so an
**involuntary eviction** later spills that session back to the same path
(`spill_catalog_slot`). One successful save therefore keeps refreshing the file while the
cell survives — but a *new turn* creates a new endpoint digest that is not bound.

## 2. The digest lifetime is the retention window, not the label's file

Each finished turn retains the session in a catalog cell and reports its
`session_digest` beside the final SSE chunk. `--checkpoint-sessions N` protects only the
**N most recent** sessions from eviction (`resource_manager.h` ≈L3082–3105). In the
incident the qwen38 card pins `4`, so a digest captured a few turns earlier was already
evictable/gone before park; the first refusal (14:11:07) is the first attempt, and the
digest never appears in any earlier save.

A digest can also survive only as an **earlier checkpoint inside another cell** (`GET
/slots` → `checkpoints[]`). That still cannot be saved: `save_slot` writes the cell's
current endpoint, not an arbitrary checkpoint. Treat a checkpoint match as "the
conversation was extended after capture", not as recoverable.

**Practical rule: save at the end of the instance's own turn, while resident and
retained.** Park-time save-all is best-effort by construction.

## 3. A not-loaded model is a real precondition, not a race

With `max_loaded_models: 1`, any second model is auto-evicted between turns
(`Auto-evicting LRU model …`). A park-time `state/save` for it returns 400 "Model not
loaded" — correct. In the incident the flash model was evicted at 14:03:52 and 14:17:52,
and no `Compressor_*` save ever succeeded. Snapshotting an evicted model would require
loading it, which evicts the resident agent model.

## 4. Error taxonomy (autoloader, after BUG_0024)

- `409 slot_session_mismatch` — the catalog was readable and genuinely lacks the digest.
  The detail lists the retained cells (`slot <id> session <digest[:12]>, <n> tok`) and
  flags checkpoint-only matches. Never fall back to slot 0 (BUG_0187).
- `503 slot_listing_unavailable` — could not read the catalog (unreachable, still
  loading, non-array body). Retryable; says nothing about session loss. Do not collapse
  it into the 409 (that made a transient engine state read as permanent state loss).
- `400 Model not loaded` — no state written; the detail names the label and distinguishes
  "does not resolve" (unknown) from "resolved but not resident" (evicted).

## 5. `GET /slots` shape (NInfer)

One entry per private context-cache cell:
`{id, is_processing, retained, session_digest, checkpoints:[{frontier, session_digest}],
n_ctx, n_prompt_tokens, n_prompt_tokens_cache, speculative}`. `retained: false` +
`session_digest: ""` = empty (or actively processing) cell, not a save target.
