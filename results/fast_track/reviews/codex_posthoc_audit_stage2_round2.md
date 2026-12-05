# Stage 2 Round-2 Post-Hoc Re-Audit (Codex `gpt-6.2-sol`) — REJECT

- **Reviewer**: Codex (`gpt-6.2-sol`, `thinkingOptionId: high`, read-only `bwrap` mount)
- **Date**: 2026-12-05
- **Raw Log**: [codex_posthoc_audit_stage2_round2_raw.txt](codex_posthoc_audit_stage2_round2_raw.txt)

## Summary
- **PASSED**: 26/26 pytest tests (`4.84s`), 364/364 report cells (5,834 aggregates `<= 2.22e-16`), 8,178/8,178 CUDA rerun non-timing values matched within `1e-6`, 8/8 SHA-256 provenance digests, disjoint dev calibration (32 dev vs 100 test sentences, 0 overlap), and historical seals (`blind_b2`, `blind_b3`, release `2316cf3`).
- **Remaining REJECT-level defects fixed in Round 3**:
  1. Compensated summation (`math.fsum`) in `_verify_exec_action` (eliminates `1e16` dot-product cancellation).
  2. Underflow-safe `_safe_unit(u / scale)` for `scale=1e19`, `int64` `regime_id` validation, atomic guard/store commit, and keeping existing balls if replacement guard fails.
  3. Overflow-free (`1e200`/`1e300`) and pre-weight subtraction (`(keys_raw - c) * w_sqrt`) in `_VectorizedKeyStore` (eliminates `1e12` weighted rounding error).
  4. Exact bit-equality guard tightening (no rotated-normal or shifted-key collapse) and immutable `is_certified` guards immune to contradiction retirement.
  5. Unspoofable auto-generated `event_id` loop (cannot collide with caller `"__auto_ev_*"`) and duplicate check before counter increment.
  6. Strict locality-scoped probe cap enforced before `a_base`/candidate execution and exact `dist_b < b.ball_radius_norm` (removing `- 1e-6` slack).
  7. Stage 2A Track 2 frozen evaluation under BOTH matched-pool and no-pool interfaces; mixed-angle (`30°, 55°, 75°`) oblique stress; genuinely disjoint pre-deployment replay control (`MSE_LoRA_DisjointReplay`); clean docstrings & full target×remote cosine mean.
