# Round-5 Final Sign-Off Audit (Codex `gpt-6.2-sol`) — `LHBMCoreV2` & Stage 2A/2B

- **Date**: 2026-12-05
- **Auditor**: Codex (`codex/gpt-6.2-sol`, `thinking=high`, read-only `bwrap`)
- **Verdict**: **REJECT** *(solely due to 4 fresh extreme IEEE-754 float64 exponent/subnormal probes; all 40/40 tests, all Round-4 reproductions, exact-rational tolerance oracle, all 474/474 Stage 2 table values, all 6,552 rebuilt aggregates, all 8/8 SHA-256 hashes, and all historical seals PASSED)*

---

## Remaining Blockers (4 New Extreme Float64 Exponent / Subnormal Probes)

| Finding | Reproduced behavior |
|---|---|
| **Corrective-action overflow silently discards a valid certificate** | With `scale=[1e-9]`, failed action `[0.8]`, certificate `x <= 0.3`, and `corrective_action=[1e308]`, `update()` returned the event ID with zero guards and zero provisional balls. The next proposal executed `[0.8]` unchanged. ([lhbm_core_v2.py:2043](../../../fast_track/lhbm_v2/lhbm_core_v2.py#L2043)) |
| **Subnormal cosine-state arithmetic skips an applicable guard** | With identical embeddings, state difference `2e-62`, weight `1e-200`, and `state_scale=1e162`, the independently computed distance is approximately `2.0`. The vectorized path rounds the squared intermediate to a subnormal and produces `2.2227587494850773`. At radius `2.1`, the core retrieved zero guards and executed `[0.8]` despite the stored `x <= 0.3` certificate. ([lhbm_core_v2.py:755](../../../fast_track/lhbm_v2/lhbm_core_v2.py#L755)) |
| **RMS weight-sum overflow skips an applicable guard** | Weights `[1e308, 1e308]` and contexts `[1, 1]` and `[-1, -1]` give weighted RMS distance `2`. Construction raised `RuntimeWarning: overflow encountered in reduce` under `-W error`. With ordinary warning handling, radius `2.1` retrieved zero guards and executed `[0.8]`. ([lhbm_core_v2.py:580](../../../fast_track/lhbm_v2/lhbm_core_v2.py#L580)) |
| **Execution-space RHS conversion raises an uncaught `OverflowError`** | With `scale=[1e308]`, normal `[1e-9]`, and `certified_rhs_exec=-1e308`, the action-normalized RHS is finite. The subsequent conversion to an execution-space unit normal raises `OverflowError`. ([lhbm_core_v2.py:1443](../../../fast_track/lhbm_v2/lhbm_core_v2.py#L1443)) |

## Verified Checks (ALL PASSED)

- **Regression suite**: `40 passed`, zero failures and zero warnings in `7.11 s` with `-p no:cacheprovider -W error`. Sparse-active and remote p95 were `1.355 ms` and `0.944 ms`, both below `3.0 ms`.
- **All Round-4 blockers fixed**: Verified normalization overflow `ValueError` + atomic retry, RMS & cosine-state `±1e155` overflow, anisotropic Euclidean/cosine-state underflow, and `key_radius=1e200` boundary without exception.
- **Exact-rational tolerance**: Verified against independent `Fraction` oracle on `1e-25`, subnormal `4503599627370497/4503599627370496`, non-unit raw certificates (`3.826e-42` excess), and box bounds. Every action executed satisfied the exact oracle.
- **Stage 2 reconciliation**: `474/474` displayed table values matched; `6,552` recomputed aggregates matched within `1.11e-16`; `8/8` source SHA-256 hashes matched disk (`lhbm_core_v2.py`: `c7f4dec25adb200809189debb4ac3b9a8fb0a49b4a6b819e288b26e63d2dd129`).
- **Historical seals**: `blind_b2`, `blind_b3`, and `release/monotonic-boundary-adapt` (`2316cf31f25063f87a75789b51ecc2be6faba9ed`) all passed 5/5 SHA-256 checks byte-for-byte.
