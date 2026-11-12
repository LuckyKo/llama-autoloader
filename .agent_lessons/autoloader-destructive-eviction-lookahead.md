---
tags: [llama-autoloader, memory-admission, vram, eviction, occupancy-profile, destructive-eviction]
scope: [llama-autoloader]
aliases: [destructive-noop-eviction, admission-lookahead-guard, evict-then-refuse-zero-residents]
related: [[autoloader-marginal-vram-admission]], [[autoloader-lru-eviction-result-ignored]]
confidence: verified
author: coder_coder-admission_20261112_142001.jsonl
---

# llama-autoloader: admission evicted a working model for a load that never fits

At `N:\work\stuff\Beta\llama-autoloader` @ `5c670b8` (before this fix, which is committed
separately): `ModelManager._make_room_for` evicted one LRU resident at a time and re-sampled
VRAM **after committing each eviction**. When the incoming model's measured footprint does
not fit even after evicting *every* evictable resident (gap > `models.vram.marginal_shortfall_mb`),
the loop had already destroyed the working resident and then raised the refusal — leaving
**zero residents**, and the freshly-evicted model then also failed to reload ("no evictable
model is available: no other residents"). The eviction was a *destructive no-op*.

## Fix: a look-ahead guard before the eviction loop

`_refuse_if_eviction_cannot_fit(model_id, need, gpus_list)` runs in the measured-profile
branch of `_make_room_for`, **before** the `while True` eviction loop:

1. Sum the measured footprint (`_memory_need_for(lm.config, lm.occupancy_key)` — same
   mechanism as `need`) of **every** evictable candidate into a freed ceiling
   (`avail + freed`, per-GPU + RAM).
2. If `need` misses that ceiling by more than the marginal tolerance — and the marginal
   path would not save it once all evictable residents are gone given the count cap
   (`residents_left_after_eviction = len(self.loaded) - len(candidates) < self.max_loaded_models`)
   — raise the refusal **without evicting**, naming the per-card gap.

The candidate predicate is the single shared generator `_evictable_residents(target_model_id)`;
`_pick_lru_eviction_candidate` now just `list()`s + sorts + returns first (no third copy).

## The non-obvious part: the guard needs a *trustworthy* ceiling

The plan literally said "a candidate with no measured profile contributes 0, then refuse if
the gap remains". Applied verbatim that is **wrong**: an unmeasured resident's true footprint
is unknown (could be large), so summing 0 for it UNDER-estimates the ceiling and the guard
would falsely refuse — and it broke the existing eviction tests (e.g.
`test_evicts_lru_until_need_fits`), whose residents are deliberately unmeasured but get
legitimately evicted because the loop re-samples *real* VRAM after eviction.

Correct rule: **if any evictable candidate is unmeasured, the guard makes no refusal decision
at all and defers to the existing evict-and-resample loop** (behaviour unchanged). It refuses
only when *every* candidate is measured and that full ceiling still cannot fit. The guard is
therefore provably additive: never over-evicts, never blocks a co-load, never widens the cap.

Also: the refusal must NOT reuse `_eviction_blockers()` — in the guard the residents ARE
evictable, merely insufficient, and that helper would mislabel them "(not evictable)".

## Gotchas / boundary cases (all covered by tests in tests/test_memory_admission.py, "Look-ahead guard" section)

- Unmeasured resident + large gap → guard defers to the loop (do not treat footprint as 0).
- Count cap already full of non-evictable residents (`residents_left_after_eviction >= cap`)
  with a memory shortfall → marginal path is dead, so the guard still refuses without
  destroying the measured candidate.
- Marginal tolerance is honoured *through* the guard: if the post-eviction gap is within
  `marginal_shortfall_mb`, the guard returns and the loop marginal-admits as before.

See also [[autoloader-marginal-vram-admission]] for the tolerance semantics this guard mirrors.
