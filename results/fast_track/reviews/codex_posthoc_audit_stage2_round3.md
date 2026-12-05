# Stage 2 Round-3 Final Verification Audit (Codex `gpt-6.2-sol`) — REJECT (3 Pure Numeric Edge Cases Remaining)

- **Reviewer**: Codex (`gpt-6.2-sol`, `thinkingOptionId: high`, read-only `bwrap` mount)
- **Date**: 2026-12-05
- **Raw Log**: [codex_posthoc_audit_stage2_round3_raw.txt](codex_posthoc_audit_stage2_round3_raw.txt)

## Summary
- **ALL BENCHMARK, COMPARATOR, REPRODUCIBILITY, PROVENANCE & SEAL CHECKS PASSED 100%**:
  - 32/32 pytest tests PASS (`5.59s`, active p95 `0.877 ms`, remote p95 `0.760 ms`).
  - 474/474 report table values PASS (0 mismatches; 6,552 rebuilt aggregates max diff `1.11e-16`).
  - 9,303/9,303 non-timing values across 9 fresh CUDA reruns matched within `1e-6`.
  - Disjoint replay (0 overlaps in 2A & 2B), disjoint dev calibration (32 dev vs 100 test sentences), paired Track 2 (`NoPool` & `MatchPool`), 8/8 SHA-256 provenance hashes, and historical seals (`blind_b2`, `blind_b3`, release `2316cf3`) ALL PASS.
- **ONLY 3 REJECT-level pure IEEE-754 floating-point edge cases remain in `lhbm_core_v2.py` (fixed in Round 4 via exact `fractions.Fraction` fallback)**:
  1. Rounded-product cancellation in `math.fsum` (`[1.0, 1.0000000000000002] · [-3.0000000000000004e16, 3e16]`) + 4-coord `OverflowError` in `fsum`.
  2. Certificate conversion loss under huge offset (`low=[-1e16]`, `x <= 3` becoming `x <= 4`) and extreme anisotropic scale (`[1e-9, 1e308]`).
  3. Weighted distance raw-subtraction overflow (`+1e308` vs `-1e308` with weight `1e-308`, or weight `0` on `±1e308` dim).
- **Minor wording fixes also applied**: `0.0%–56.2%` retention vs `43.8–100.0 pp` drop, docstring `"up to 9"` & removing `"no single fixed multiplier"` claim, kNN `72+24` Track 2 breakdown, and certified guards not tightened in-place by empirical updates.
