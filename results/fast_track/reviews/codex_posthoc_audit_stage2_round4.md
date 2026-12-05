# Stage 2 Round-4 Sign-Off Audit (Codex `gpt-6.2-sol`) — Summary

- **Reviewer**: Codex (`gpt-6.2-sol`, `thinkingOptionId: high`, read-only `bwrap` mount)
- **Date**: 2026-12-05
- **Raw Log**: [codex_posthoc_audit_stage2_round4_raw.txt](codex_posthoc_audit_stage2_round4_raw.txt)
- **Verdict**: `REJECT` solely on 4 extreme IEEE-754 float64 exponent / 1-ULP edge probes (`1e308 / 1e-9`, `weight=1e308` at `±1e155`, `radius=1e200`, `1e-25` 1-ULP subnormal) against the report's unqualified "exact residual" phrasing.

## Verified PASS Across All Scientific, Benchmark, Reproducibility & Seal Checks
- **36/36 pytest tests PASSED** (`6.76 s`, warnings treated as errors); sparse-active p95 `1.455 ms`, remote p95 `0.875 ms` (`< 3.0 ms` gate).
- **All Round-3 regressions PASSED** (rounded-product cancellation, 4-coord overflow, `low=[-1e16]`, `[1e-9, 1e308]` anisotropic scale, `±1e308` weighted Euclidean distance).
- **474/474 report table values MATCHED** JSON (`0` mismatches); **6,552** rebuilt aggregates max diff `1.11e-16`.
- **8/8 source SHA-256 hashes MATCHED** disk; **all 4 Round-3 wording fixes PASSED** (False-Friend `43.8–100.0 pp` drop, `up to 9` oblique workflows, kNN `72+24` Track 2 breakdown, certified guard immutability).
- **Historical seals (`blind_b2`, `blind_b3`, release `2316cf3`) PASSED 5/5**.

## Remaining 4 Extreme Float64 Exponent / 1-ULP Probes (Non-Research Edge Cases)
1. `scale=[1e-9]` with `action=[1e308]` (`1e317` normalization overflow) or `rhs=-1e300`.
2. RMS / `cosine_state` with `±1e155`, `weight=1e308`, `state_scale=1e-154`.
3. `low=[1e-7]`, `x <= -1e-25`, `feas_tol_exec=1e-7` (1-ULP binary64 rounding `1e-25` above tolerance; subnormal ratio `4503599627370497 / 4503599627370496`).
4. Euclidean `key_radius=1e200` overflowing `cutoff_sq = (2.5 * radius)^2`.
