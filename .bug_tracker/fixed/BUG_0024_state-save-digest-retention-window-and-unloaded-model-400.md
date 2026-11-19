# BUG_0024 — State save-all: a digest evicted by the engine's retention window 409s, and an evicted model 400s, so parked instances lose their KV state

**Status:** FIXED (autoloader side)
**Filed:** 2026-11-18
**Fixed:** 2026-11-19
**Commit:** see `git log -- .bug_tracker/fixed/BUG_0024_*`
**Found in:** autoloader log, 2026-11-18 14:11:07 and 14:22:20–14:25:16 (park / save-all rounds)
**Severity:** medium-high (silent KV-state regression at park: `Security_guard` re-saves are refused and both warm compressors are never snapshotted → cold start)
**Component:** `server.py` (`_resolve_session_slot`, `_describe_slot_inventory`, `_digest_checkpoint_cells`, `save_state`) — the BUG_0187 digest guard and the save error taxonomy

## Symptom
During a save-all (park), some instances' KV states are **not** saved:
```
14:24:18 [INFO] State saved for model=qwen38-27b… label=Maine  size=2740528117 bytes
14:24:18 [WARN] Refusing slot save: no retained slot carries session digest a1a0ee4ff32c1f3c on port 9025
         (Security_guard → 409)
14:24:19 [INFO] State save skipped for model=qwen3.8-flash-next… label=Compressor_warm: Model not loaded   (→ 400)
14:24:19 [INFO] State save skipped for model=qwen3.8-flash-next… label=CompressorReviewer_warm: Model not loaded (→ 400)
```
`Maine` saved; `Security_guard` refused (409); both warm compressors skipped (400). The
three cold-start on their next load (the stale `Security_guard.bin` from 13:51 survives,
so it is a degraded resume, not a total loss).

## Root cause (corrected by tracing the round + the engine source)
The original report blamed the save-all **ordering**: "saving Maine's 2.55 GiB state into
the shared slot evicts Security_guard's retained session". That is **not** what happens.

1. **A save does not evict other catalog cells.** NInfer's `save_slot`
   (`ninfer-all/src/runtime/engine/engine_core.h` ≈L538) takes the execution mutex,
   `require_settled_slot`, snapshots the *one* target cell's continuation, then
   `bind_slot_session(slot, path)` (so a later *involuntary* eviction spills it back to
   that file). No other cell is touched. Reordering the save-all therefore cannot fix
   the 409.
2. **The digest was already gone before the round.** `Security_guard`'s last successful
   saves were 13:48:05 (`0f299a9b`, slot 1) and 13:51:06 (`dc5587e5`, slot 1). The
   digest refused from 14:11:07 onward is `a1a0ee4f`, captured from some later turn;
   between capture and the first save attempt the 27b engine ran Maine's long turn
   (`req#18`, 2m09s) plus the usual short internal turns. The card pins
   `--checkpoint-sessions 4`, which protects only the **4 most recent** sessions from
   eviction (`resource_manager.h` ≈L3082–3105). A session older than that is evictable
   (and the engine spills it if it was bound). The Maine save 0.4 s earlier is
   coincidental, not causal.
3. **A digest can also be demoted to an earlier checkpoint.** `/slots` reports per-cell
   `checkpoints[]` (frontier + digest). If a conversation is extended after the digest
   was captured, that exact state survives only *inside* the cell — and `save_slot`
   writes the cell's **current endpoint**, not the checkpoint. Neither case is saveable.
4. **The 400 is a true precondition, and structurally permanent here.** With
   `max_loaded_models: 1` the flash model is auto-evicted between turns: log shows it
   evicted at 14:03:52, reloaded 14:15:53, evicted again 14:17:52 — so it was genuinely
   not resident for every park round (14:11, 14:22–14:25, and all 40+ later occurrences).
   No `Compressor_*` save has *ever* succeeded. A park-time snapshot of a second,
   already-evicted model is unsatisfiable without loading it (which would evict the
   resident agent model).

## Fix (implemented)
The guard is correct and stays (BUG_0187: never write a sibling's KV into this label's
file). What changed is that the two failures are now **distinguishable, retryable where
applicable, and self-describing** instead of reading as silent loss:

- `_resolve_session_slot` splits its errors: an **uninspectable catalog** (engine
  unreachable/loading, non-200, non-array body) raises `slot_listing_unavailable` → **503**
  (retryable, says nothing about the session), while a readable catalog without the digest
  stays `slot_session_mismatch` → **409**. Previously both were 409, so a transient engine
  state looked like permanent state loss.
- The 409 detail now names what the engine *does* retain — `slot <id> session <digest[:12]>,
  <n> tok` per retained cell (`_describe_slot_inventory`) — and, when the digest survives
  as a checkpoint of a cell's current session, says so (`_digest_checkpoint_cells`), i.e.
  "the conversation was extended after it was captured; a save writes the cell's endpoint".
- `save_state`'s 400 now names the label and states that **no state was written**, and
  distinguishes "does not resolve to a known model" from "resolved but not resident"
  (evicted), so a batch caller can record *why* a parked instance has no snapshot.
- `session_digest` — shipped by BUG_0187 but never documented — is now documented in
  `DOCUMENTATION.md` and `README.md`, including the retention caveat.

## Verification
- `tests/test_slot_session_digest_bug0187.py`: an unreadable/malformed catalog is a 503
  `slot_listing_unavailable` (≠ session loss); an unresolvable digest still refuses with
  409 and no POST; the 409 lists every retained cell and reports "retained now: none" for
  an empty catalog; a digest present only in `checkpoints` names that cell.
- `tests/test_regression.py::TestState`: unloaded-model and unknown-model saves mention
  the label and that nothing was saved.
- Full suite: `602 passed, 3 errors` — the 3 errors are the documented
  `tests/test_real_model.py` environment gate (missing pinned CUDA backend binary), not a
  regression.

## Residuals (deliberately out of scope here)
- **Save cadence is caller policy.** A session is only saveable while resident *and*
  still retained; the reliable point is the end of each instance's turn, not park. No
  autoloader-side ordering can rescue a digest the engine has already dropped.
- **Retention width** is engine/card configuration (`--checkpoint-sessions 4` on
  `engine_cards/qwen38-27b-swift15-nvfp4full-dflash2.json`); raising it widens the window
  at host-KV cost.
- A server-side batch `save-all` (one FIFO ticket across a model's group, per-instance
  outcome list) was considered and **not** added: the caller is external and a dead
  endpoint would not be exercised. The per-instance outcome is already recoverable from
  the per-call status code + detail.

## Related
- `BUG_00187` — the `if_digest` digest guard this 409 is the safety net of (not weakened).
- `BUG_0015` (state load not serialized with inflight requests), `BUG_0019` (restore
  slot-quiescence gate), `BUG_0020` (slot drain / pool auto-expand) — same
  slot-retention/eviction subsystem.
- `[[state-digest-retention-window]]` — the distilled lesson (save-slot does not evict;
  retention window; errors are 409 = absent vs 503 = uninspectable).
