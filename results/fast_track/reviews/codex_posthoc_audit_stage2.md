# Stage 2 Post-Hoc Audit (Codex `gpt-6.2-sol`) — REJECT

- **Reviewer**: Codex (`gpt-6.2-sol`, `thinkingOptionId: high`, read-only OS-level write-restricted verification)
- **Date**: 2026-12-05
- **Raw Log**: [codex_posthoc_audit_stage2_raw.txt](codex_posthoc_audit_stage2_raw.txt)

---

**Verdict: REJECT** the report's general fail-closed, zero-forgetting, and comparative-superiority claims.

All **14/14 existing tests passed**, all **252 benchmark table cells** match the saved JSON at displayed precision (4,031 rebuilt aggregates max error `1.11e-16`), and historical seals **`blind_b2`**, **`blind_b3`**, and the tracked public release (`2316cf3`) passed **5/5 SHA-256** verification cleanly.

However, fresh adversarial checks uncovered concrete **REJECT-level** defects in BOTH `LHBMCoreV2` and the Stage 2A/2B evaluation harness:

## 1. `LHBMCoreV2` REJECT-Level Core Defects
1. **Nonfinite / Fail-Open Execution Paths (`C1`)**:
   - `ActionSpaceSpec(1, high=[-inf])` or `low=[+inf]` returned `execute([-inf])` / `execute([+inf])` with violation `0.0`; `low=[NaN]` passed `0.7` through (`low`/`high` finiteness was only checked when *both* were non-None, and no-guard clipping skipped `_verify_exec_action`).
   - `feas_tol_exec=NaN` let contradictory guards authorize execution; `project_halfspaces_box` returned `True` for `NaN` RHS and used hardcoded `1e-3` exit tolerance instead of caller `tol=1e-6`.
   - `constraint_normal` with `1e308` overflowed after storing a `SafeExemplar`, leaving the failed action unguarded.
2. **Broken Zero-Forgetting & Event Accounting (`C2`)**:
   - Duplicate `event_id` overwrote `_open_fails_by_id` and allowed submitting the same contradictory success twice to retire a guard; caller `ev_1` collided with auto-generated `ev_1`.
   - One edge contradiction shrank a guard's `key_radius` without corroboration.
   - Mutating caller's `MetricConfig` after init altered retrieval (not deep-copied/frozen inside core).
   - Euclidean BLAS `||a||^2 + ||b||^2 - 2 a·b` suffered catastrophic cancellation at `1e12` (returning `0` instead of `1`).
3. **Zero-Embedding Cosine Hole (`C3`)**:
   - Zero/underflowed embeddings mapped to zero unit vector -> cosine self-distance `1.0`, failing to retrieve its own guard (`execute(0.8)` after learning `0.8 -> 0.3`).
4. **Guard Deduplication & Margin Bugs (`C4`)**:
   - Merging guards with `dot > 0.92` (`~23°` angle!) and `dist <= 0.35 * kr` replaced/dropped non-equivalent halfspaces and shrank spatial coverage.
   - `max(1e-4, ...)` margin floor turned a `5e-5` safe witness gap into an infeasible guard (`0.499950` excluding safe `0.500000`); `safe_margin_frac=0.98` left `0.006` violation when the witness sat on the true boundary.
5. **Rolling Probe Budget & Non-Pure Inference (`C5`)**:
   - Each failed probe created a *new* `ProvisionalBall` with `probe_count=0`, allowing `max_provisional_probes=3` to execute **12 consecutive probes**.
   - `propose_action()` mutated `newest_ball.probe_count` during frozen evaluation.
   - `CreditMapV2` accepted `NaN` signatures and invalidated stored signatures when safe baseline drifted (advisory for Stage 2 since credit map was disabled).
6. **Non-Convex Task-Level Safety Gap**:
   - Single linear halfspaces in action space do not guarantee zero violation on curved MuJoCo obstacles/corridors (`1–5/100` out-of-distribution perturbed proposals violated obstacles/corridors with `0` learned guard violation). Claims must be scoped to certified linear/convex guards unless paired with a task-level verifier.

## 2. Stage 2A/2B Harness & Comparator REJECT-Level Defects
1. **Misnamed Comparator in Both Composition Stress Tests**:
   - Both `run_multiconstraint_intersection_stress` (2A) and `run_sequential_two_rule_stress` (2B) instantiated `KL_LoRA_Replay` **without** `replay_X`/`replay_Y_norm`/`replay_weight` (and main-run anchor is MSE, not KL; `OnlineSGD_Full` uses Adam).
2. **Stage 2B `71.4%` Stress Bug (Mislabeled Feasible Workflows)**:
   - Workflows `33` & `51` (`0.22 <= risk <= 0.38`) were **feasible**; `run_stage2b.py` unconditionally marked `a0` (`0.786`, `0.571`) as a failure on Rule 2 (`risk >= 0.22`), generating spurious contradictory guards (`risk >= 0.886` & `risk <= 0.31`).
3. **Asymmetric Feedback / Candidate Access & Weak Composition Control**:
   - In 2B, `LHBMCoreV2` prioritized `constraint_normal` while kNN/neural prioritized `corrective_action`; a simple coordinate-accumulating memory baseline scored **7/7** on 2B stress without normals.
   - In 2A Track 2, only `LHBMCoreV2` consumed `candidate_actions`, shared RNG depended on method order, and the "shrink toward zero" explanation for neural repulsion was wrong (hinge gradient is `0` at exact distance `0`).
4. **Stage 2B In-Sample Calibration & Replay Coverage**:
   - Stage 2B calibrated `key_radius` on families `0..5` and remotes `0..19` of the *same scored corpus* rather than a strictly disjoint dev split.
   - Main-run `Replay`/`EWC` received the exact scored false-friend & remote contexts; benchmark lacked a disjoint-replay/held-out control.
5. **Reproducibility & Metric Reporting**:
   - CPU reruns reproduced all LHBM numbers, while some neural comparator Track 2 rows differed from CUDA JSON (`56.25%` vs `93.75%`); JSON lacked device/version/code-hash metadata.
   - Report `ExactEq` as tolerance-based (`<= 1e-7`), report worst-case drift (`0.613`) separately from seed-averaged maxima (`0.204`), and report adaptation-phase safety alongside final frozen snapshot safety.

## 3. Historical Seal Integrity — PASS
- `blind_b2`, `blind_b3`, and `release/monotonic-boundary-adapt` (`2316cf3`): **5/5 SHA-256 PASS**, 6/6 manifests/JSON/reports byte-identical.
