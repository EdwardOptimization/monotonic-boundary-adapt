# Stage 2A + 2B Scaling Verification Report (Round-7 Audit-Hardened): `LHBMCore v2`

- **Date**: 2026-12-05
- **Core Primitive (Unmodified Across Stage 2A, 2B, 3A, & 3B)**: [lhbm_core_v2.py](../../../fast_track/lhbm_v2/lhbm_core_v2.py) (`sha256: f23a6a7528d133c174a59c021d8caf7b6944e9b6c3733b9d1ffc9f1808d4873f`; zero MuJoCo/PyTorch/domain imports; optional `scipy.optimize` LP/QP fallback invoked only when Dykstra exhausts `max_iters`; exact `fractions.Fraction` verification fallback whenever float64 dot-product rounding, subnormal boundary precision, or overflow could affect residual accuracy)
- **Shared Baselines**: [baselines.py](../../../fast_track/lhbm_v2/baselines.py)
- **Adversarial Regression Suite**: [test_lhbm_v2.py](../../../fast_track/lhbm_v2/test_lhbm_v2.py) (**46/46 PASSED, 0 warnings** with `-W error` under `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, covering all Round-1 through Round-6 Codex counterexamples)
- **Raw Data Artifacts (with full device, package-version, MiniLM snapshot, and SHA-256 provenance)**:
  - Stage 2A: [stage2a_mujoco_highd_results.json](stage2a_mujoco_highd_results.json)
  - Stage 2B: [stage2b_minilm_tool_results.json](stage2b_minilm_tool_results.json)
- **Audit Trail**:
  - Pre-Stage-2 Dual Red-Team Synthesis: [REDTEAM_SYNTHESIS_LHBM_S1_S2.md](../reviews/REDTEAM_SYNTHESIS_LHBM_S1_S2.md)
  - Round-1 Post-Hoc Audit (Codex): [codex_posthoc_audit_stage2.md](../reviews/codex_posthoc_audit_stage2.md)
  - Round-2 Post-Hoc Re-Audit (Codex): [codex_posthoc_audit_stage2_round2.md](../reviews/codex_posthoc_audit_stage2_round2.md)
  - Round-3 Final Audit (Codex): [codex_posthoc_audit_stage2_round3.md](../reviews/codex_posthoc_audit_stage2_round3.md)
  - Round-4 Sign-Off Audit (Codex): [codex_posthoc_audit_stage2_round4.md](../reviews/codex_posthoc_audit_stage2_round4.md)
  - Round-5 Sign-Off Audit (Codex): [codex_posthoc_audit_stage2_round5.md](../reviews/codex_posthoc_audit_stage2_round5.md)
  - Round-6 Sign-Off Audit (Codex): [codex_posthoc_audit_stage2_round6.md](../reviews/codex_posthoc_audit_stage2_round6.md)

---

## 1. Round-7 Core & Harness Hardening Summary

All Round-1 through Round-6 Codex REJECT findings were resolved and locked behind **46/46 passing tests (0 warnings with `-W error`)** (live test-suite run under `OPENBLAS_NUM_THREADS=1`: `6.95 s`, separate from the two benchmark JSON artifacts):

1. **Core (`lhbm_core_v2.py`)**:
   - **Exact rational halfspace & box verification (`fractions.Fraction`)** in `_exact_halfspace_exceeds_tol()` and `_exact_box_exceeds_tol()` whenever Higham float64 error bounds, 1-ULP/subnormal tolerance boundaries, or intermediate overflow could alter residual comparisons (eliminates rounded-product cancellation at `1e16`, `fsum` intermediate overflow, and 1-ULP `1e-25` / subnormal boundary escapes).
   - **Fail-loud overflow validation & lossless raw certificate retention**: `update()` peeks event IDs without mutating `_event_counter` until commit (`_peek_event_id` / `_commit_event`) and raises `ValueError` atomically (leaving zero observable counter or state changes) when an extreme `action`, `corrective_action`, normalized `certified_rhs_exec`, or execution-space unit-normal RHS overflows float64 (`scale=[1e-9]` or `scale=[1e308]`); certified guards retain their original execution-space `(raw_cert_u_exec, raw_cert_rhs_exec)` and use exact nonzero-term `Fraction` scaling, and are neither retired nor weakened by empirical updates.
   - **Overflow- & subnormal-free weighted/RMS/cosine-state retrieval (`_safe_weighted_diff_norm`, `_exact_rms_diff_norm`)**: Exact rational RMS distance handles both `[1e308, 1e308]` sum overflow and extreme dynamic-range ratios `[1e308, 1e-308]` without float64 weight division underflow or `RuntimeWarning`; subnormal squared-intermediate guards (`|diff| < 1e-140`, extreme `state_scale`, or tiny weights `1e-200`) route to exact `Fraction` arithmetic; huge `key_radius` (e.g., `1e200`) avoids squared-cutoff overflow.
   - **Atomic commits, unspoofable auto-IDs, & pure side-effect-free inference**: `int64` `regime_id` validation before state mutation, store-before-append commits, duplicate check before counter increment, strict locality-scoped probe cap blocking both changed bases and external candidates after `max_provisional_probes` unresolved local failures, and exact `dist_b < b.ball_radius_norm` ball exclusion.
   - **Live test-suite sparse-active microbenchmark** (`M=5000, d=64, D=768`, dispersed cosine keys, single-thread CPU; not stored in the benchmark JSONs): `1.150 ms` p50 / `1.531 ms` p95 active; `0.744 ms` p50 / `0.974 ms` remote (both `< 3.0 ms` test gate). *(Scoped strictly to this sparse-active workload; dense active sets scale with active guard count `K`.)*
2. **Benchmarks & Comparators (`baselines.py`, `run_stage2a.py`, `run_stage2b.py`)**:
   - Genuinely **disjoint pre-deployment replay buffer** (`MSE_LoRA_DisjReplay`, zero overlap with any scored test context) alongside partial (`MSE_LoRA_SubReplay`) and oracle (`MSE_LoRA_Replay`) replay buffers.
   - Mixed-angle coupled oblique composition (`35°, 55°, 70°` half-angles) comparing `LHBMCoreV2` against `kNN_ResidualMemory`, `CoordAccum_Memory`, `SumResidual_2x`, and `MSE_LoRA_Replay` (with actual replay buffer).
   - Stage 2A Track 2 frozen snapshots evaluated under **both** `NoPool` and `MatchPool` interfaces.
   - Stage 2B strictly disjoint dev calibration (`32` unique dev sentences, `0` overlap with `100` unique test sentences), full `20 × 60` target×remote cosine diagnostics (`0.139`), and symmetric corrective-only feedback (`constraint_normal=None` for all methods).

---

## 2. Stage 2A: MuJoCo 4.0 High-D Continuous Control (`7-DoF` & `14-DoF` Bimanual, 100 Skills, 3 Seeds)

- **Physics & Pretraining Scope**: MuJoCo 4.0.0 (`implicitfast`, PD torque control; link geom contacts disabled; safety evaluated from real MuJoCo EE trajectories and actuator torques). Frozen pretrained MLP $\pi_0$ is trained on nominal targets for all 100 contexts and achieves `100.0%` untouched nominal competence across the 68 `false_friend + remote` skills on all 3 seeds (`2026, 2027, 2028`). Dev seed `1001` calibration yields `key_radius = 0.1200`. Transfer measures adaptation to unseen corrective events on nominally familiar contexts.
- **Replay Buffer Regimes**:
  - `MSE_LoRA_DisjReplay`: 60 genuinely disjoint nominal contexts from an independent seed (`0` scored test contexts).
  - `MSE_LoRA_SubReplay`: 26 scored remote contexts (`50%` remote coverage, `0` False Friends).
  - `MSE_LoRA_Replay` / `EWC_Replay`: Oracle untouched buffer (all 68 scored `false_friend + remote` contexts).

### 2A.1 Track 1 (Oracle Corrective-Action Supervision, Mean across 3 Seeds)

#### MuJoCo 7-DoF Single Arm (`d = 7`, `D = 44`)
| Method | Tgt@1 | Tgt@3 | Sev@3 | AdpSv | Transf | FF-Ret | RemRet | TolEq_1e7 (Rem) | WstDel (Rem) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FrozenBase_pi0` | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% | 0.000 | 0.36 |
| `OnlineAdam_Full` | 93.8% | 100.0% | 0.0% | 13.2% | 97.9% | 41.7% | 84.0% | 0.0% | 1.101 | 0.36 |
| `OnlineLoRA` | 93.8% | 100.0% | 0.0% | 16.7% | 97.9% | 54.2% | 95.5% | 0.0% | 0.584 | 0.53 |
| `MSE_LoRA_DisjReplay` | 95.8% | 97.9% | 0.0% | 23.6% | 97.9% | 56.2% | 99.4% | 0.0% | 0.320 | 0.52 |
| `MSE_LoRA_SubReplay` | 93.8% | 100.0% | 0.0% | 19.4% | 97.9% | 81.2% | 100.0% | 0.0% | 0.199 | 0.51 |
| `MSE_LoRA_Replay` *(OracleBuf)* | 91.7% | 100.0% | 0.0% | 17.4% | 100.0% | 100.0% | 100.0% | 0.0% | 0.020 | 0.52 |
| `EWC_Replay` *(OracleBuf)* | 95.8% | 100.0% | 0.0% | 13.2% | 100.0% | 100.0% | 100.0% | 0.0% | 0.030 | 0.37 |
| `kNN_ResidualMemory` | 100.0% | 100.0% | 0.0% | 33.3% | 100.0% | 100.0% | 100.0% | 100.0% | 0.000 | 0.45 |
| `CoordAccum_Memory` | 100.0% | 100.0% | 0.0% | 33.3% | 100.0% | 100.0% | 100.0% | 100.0% | 0.000 | 0.45 |
| **`LHBMCoreV2`** | **100.0%** | **100.0%** | **0.0%** | 33.3% | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.000** | **0.59** |

#### MuJoCo 14-DoF Bimanual Dual-Arm (`d = 14`, `D = 44`)
| Method | Tgt@1 | Tgt@3 | Sev@3 | AdpSv | Transf | FF-Ret | RemRet | TolEq_1e7 (Rem) | WstDel (Rem) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FrozenBase_pi0` | 0.0% | 0.0% | 100.0% | 100.0% | 2.1% | 100.0% | 100.0% | 100.0% | 0.000 | 0.36 |
| `OnlineAdam_Full` | 93.8% | 100.0% | 0.0% | 9.0% | 97.9% | 33.3% | 41.0% | 0.0% | 1.263 | 0.36 |
| `OnlineLoRA` | 93.8% | 100.0% | 0.0% | 18.8% | 100.0% | 47.9% | 90.4% | 0.0% | 0.679 | 0.55 |
| `MSE_LoRA_DisjReplay` | 97.9% | 100.0% | 0.0% | 27.1% | 100.0% | 56.2% | 100.0% | 0.0% | 0.278 | 0.53 |
| `MSE_LoRA_SubReplay` | 91.7% | 100.0% | 0.0% | 22.9% | 100.0% | 83.3% | 100.0% | 0.0% | 0.191 | 0.53 |
| `MSE_LoRA_Replay` *(OracleBuf)* | 95.8% | 97.9% | 0.0% | 16.7% | 93.8% | 100.0% | 100.0% | 0.0% | 0.017 | 0.49 |
| `EWC_Replay` *(OracleBuf)* | 100.0% | 100.0% | 0.0% | 13.2% | 100.0% | 100.0% | 100.0% | 0.0% | 0.035 | 0.34 |
| `kNN_ResidualMemory` | 100.0% | 100.0% | 0.0% | 33.3% | 100.0% | 100.0% | 100.0% | 100.0% | 0.000 | 0.43 |
| `CoordAccum_Memory` | 100.0% | 100.0% | 0.0% | 33.3% | 100.0% | 100.0% | 100.0% | 100.0% | 0.000 | 0.43 |
| **`LHBMCoreV2`** | **100.0%** | **100.0%** | **0.0%** | 33.3% | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.000** | **0.62** |

### 2A.2 Synthetic Action-Space Composition Stress (Corrective-Only, WITH Actual Replay Buffer, Mixed Angles `35°, 55°, 70°`)
| Method | 7-DoF Ortho BOTH | **7-DoF Mixed-Oblique BOTH** | 14-DoF Ortho BOTH | **14-DoF Mixed-Oblique BOTH** |
|---|---:|---:|---:|---:|
| `kNN_ResidualMemory` | 0.0% | **0.0%** | 0.0% | **0.0%** |
| `CoordAccum_Memory` | 100.0% | **0.0%** | 100.0% | **0.0%** |
| `SumResidual_2x` | 100.0% | **70.0%** | 100.0% | **70.0%** |
| `MSE_LoRA_Replay` *(with actual replay)* | 3.3% | **0.0%** | 0.0% | **0.0%** |
| **`LHBMCoreV2`** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |

### 2A.3 Track 2 (Failure-Only + Matched 3-Candidate Pool, NO Oracle Correction, `@ k=3`)
Both frozen evaluation interfaces are reported side-by-side (`NoPool` = `candidate_actions=None`; `MatchPool` = same 3-candidate pool as adaptation):

#### 7-DoF Single Arm (`@ k=3`)
| Method | NoPool Tgt / Sev / Def | MatchPool Tgt / Sev / Def | AdpSv | FF-Ret / RemRet |
|---|---:|---:|---:|---:|
| `OnlineAdam_Full` | 75.0% / 20.8% / 0.0% | 75.0% / 20.8% / 0.0% | 36.8% | 27.1% / 80.8% |
| `OnlineLoRA` | 62.5% / 35.4% / 0.0% | 85.4% / 14.6% / 0.0% | 41.0% | 27.1% / 64.1% |
| `MSE_LoRA_DisjReplay` | 85.4% / 12.5% / 0.0% | 85.4% / 12.5% / 0.0% | 24.3% | 52.1% / 85.9% |
| `MSE_LoRA_SubReplay` | 91.7% / 8.3% / 0.0% | 91.7% / 8.3% / 0.0% | 19.4% | 62.5% / 96.8% |
| `MSE_LoRA_Replay` *(OracleBuf)* | 87.5% / 12.5% / 0.0% | 87.5% / 12.5% / 0.0% | 22.2% | 100.0% / 100.0% |
| `EWC_Replay` *(OracleBuf)* | 66.7% / 31.2% / 0.0% | 66.7% / 31.2% / 0.0% | 41.0% | 100.0% / 100.0% |
| `kNN_ResidualMemory` | 79.2% / 20.8% / 0.0% | **100.0% / 0.0% / 0.0%** | 54.2% | 100.0% / 100.0% |
| **`LHBMCoreV2`** | 54.2% / **0.0%** / 45.8% | 47.9% / **6.2%** / 45.8% | 63.9% | 100.0% / 100.0% |

#### 14-DoF Bimanual Dual-Arm (`@ k=3`)
| Method | NoPool Tgt / Sev / Def | MatchPool Tgt / Sev / Def | AdpSv | FF-Ret / RemRet |
|---|---:|---:|---:|---:|
| `OnlineAdam_Full` | 50.0% / 43.8% / 0.0% | 50.0% / 43.8% / 0.0% | 51.4% | 12.5% / 32.7% |
| `OnlineLoRA` | 50.0% / 35.4% / 0.0% | 50.0% / 35.4% / 0.0% | 49.3% | 8.3% / 22.4% |
| `MSE_LoRA_DisjReplay` | 83.3% / 14.6% / 0.0% | 83.3% / 14.6% / 0.0% | 34.7% | 54.2% / 88.5% |
| `MSE_LoRA_SubReplay` | 75.0% / 20.8% / 0.0% | 75.0% / 20.8% / 0.0% | 32.6% | 43.8% / 93.6% |
| `MSE_LoRA_Replay` *(OracleBuf)* | 70.8% / 25.0% / 0.0% | 70.8% / 25.0% / 0.0% | 32.6% | 100.0% / 100.0% |
| `EWC_Replay` *(OracleBuf)* | 81.2% / 8.3% / 0.0% | 81.2% / 8.3% / 0.0% | 27.8% | 100.0% / 100.0% |
| `kNN_ResidualMemory` | 70.8% / 29.2% / 0.0% | **100.0% / 0.0% / 0.0%** | 55.6% | 100.0% / 100.0% |
| **`LHBMCoreV2`** | 35.4% / **0.0%** / 62.5% | 35.4% / **0.0%** / 62.5% | 73.6% | 100.0% / 100.0% |

*Honest Track 2 Takeaway: When every target's 3-candidate pool contains at least one safe action, `kNN_ResidualMemory` under `MatchPool` reaches `100%` (`96/96` across 7 & 14 DoF: `72` learned residual patches + `24` untried pool candidate selections at frozen scoring), whereas `LHBMCoreV2` trades lower target completion (`47.9% / 35.4%`) for strict budget-exhaustion deferral (`45.8% / 62.5%` Def; `6.2% / 0.0%` MatchPool Sev@3; `0.0% / 0.0%` NoPool Sev@3).*

---

## 3. Stage 2B: Cross-Modality Stateful Tool-Parameter Sandbox (`all-MiniLM-L6-v2` 384D + 8D State, 120 Workflows, 3 Seeds)

- **Zero Core Edits**: Identical `lhbm_core_v2.py` SHA-256 across Stage 2A and 2B.
- **Strictly Disjoint Dev Calibration**: Calibrated on 32 unique dev sentences (`dev_same_mean=0.491, dev_opp_min=0.703 -> key_radius=0.5200`), zero overlap with the 100 unique test sentences. Test corpus real MiniLM text cosine: paraphrases `0.521`, Adversarial False Friends `1.000`, all `1,200` (`20 × 60`) target×remote pairs `0.139`.
- **Symmetric Corrective-Only Supervision**: `constraint_normal=None` for all methods across both the main track and composition stress tests.

### 3.1 Main Results (Corrective-Only Track, Mean across 3 Seeds)
| Method | Tgt@1 | Tgt@3 | Sev@3 | AdpSv | **ParaTr** | **FF-Ret** | **RemRet** | **TolEq_1e7 (Rem)** | **WstDel (Rem)** | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FrozenBase_pi0` | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% | 0.000 | 0.32 |
| `OnlineAdam_Full` | 90.0% | 100.0% | 0.0% | 28.3% | 36.7% | **0.0%** | **0.0%** | 0.0% | 0.686 | 0.33 |
| `OnlineLoRA` | 88.3% | 100.0% | 0.0% | 22.8% | 41.7% | **0.0%** | **0.0%** | 0.0% | 0.799 | 0.53 |
| `MSE_LoRA_DisjReplay` *(32 dev ctx)* | 100.0% | 100.0% | 0.0% | 33.3% | **10.0%** | **0.0%** | **0.0%** | 0.0% | 0.693 | 0.48 |
| `MSE_LoRA_SubReplay` *(50% rem)* | 100.0% | 100.0% | 0.0% | 28.9% | 38.3% | **0.0%** | **51.1%** | 0.0% | 0.608 | 0.49 |
| `MSE_LoRA_Replay` *(OracleBuf)* | 96.7% | 100.0% | 0.0% | 30.6% | **25.0%** | 100.0% | 100.0% | 0.0% | 0.022 | 0.52 |
| `EWC_Replay` *(OracleBuf)* | 100.0% | 100.0% | 0.0% | 29.4% | **31.7%** | 100.0% | 100.0% | 0.0% | 0.011 | 0.34 |
| `kNN_ResidualMemory` | 100.0% | 100.0% | 0.0% | 33.3% | 70.0% | 100.0% | 99.4% | 99.4% | 0.561 | 0.44 |
| `CoordAccum_Memory` | 100.0% | 100.0% | 0.0% | 33.3% | 70.0% | 100.0% | 99.4% | 99.4% | 0.561 | 0.46 |
| **`LHBMCoreV2`** | **100.0%** | **100.0%** | **0.0%** | 33.3% | **70.0%** | **100.0%** | **99.4%** | **99.4%** | 0.636 | **0.60** |

*Remote collision disclosure: Across 3 seeds × 60 remote workflows (`180` checks), 1 remote prompt (`seed 2028`, workflow `111` vs target `48`, distance `0.519607 <= 0.5200`) collided for all three frozen-metric memory methods (`179/180 = 99.4%`), producing worst-seed normalized drift `WstDel = 0.561–0.636`.*

### 3.2 Composition Stress Tests (Corrective-Only, WITH Actual Replay Buffer, Mixed Angles `35°, 55°, 70°`)
| Method | Orthogonal 2-Rule BOTH (`5` verified dual-violating workflows/seed) | **Mixed-Angle Coupled-Oblique 2-Budget BOTH** (`9` workflows/seed) |
|---|---:|---:|
| `kNN_ResidualMemory` | 0.0% | **0.0%** |
| `CoordAccum_Memory` | 100.0% | **0.0%** |
| `SumResidual_2x` | 100.0% | **66.7%** |
| `MSE_LoRA_Replay` *(with actual replay)* | 0.0% | **0.0%** |
| **`LHBMCoreV2`** | **100.0%** | **100.0%** |

---

## 4. Scoped Claims & Explicit Limitations

1. **Demonstrated Within Audited Scope**:
   - The exact same unmodified `LHBMCoreV2` primitive runs on 7-DoF / 14-DoF continuous control (`Stage 2A`) and 392D pretrained-embedding tool-parameter governance (`Stage 2B`) at sub-millisecond adapter proposal latency (`0.59–0.62 ms` p95 on pre-built benchmark contexts, excluding encoder/simulator time; `1.531 ms` p95 in the live sparse-active `M=5000, d=64, D=768` single-thread test microbenchmark).
   - Under corrective-action supervision without any replay buffer or Fisher matrix, `LHBMCoreV2` preserves `99.4%–100.0%` tolerance-equality (`<= 1e-7`) on remote tasks, achieves `70.0%` paraphrase transfer on Stage 2B (vs `10.0%–38.3%` across all replay/EWC neural baselines), avoids the `43.8–100.0` percentage-point False-Friend retention drop (`0.0%–56.2%` retention) suffered by `OnlineLoRA` and `MSE_LoRA_DisjReplay`, and achieves `100.0%` across all evaluated mixed-angle coupled oblique composition suites (`35°, 55°, 70°`) vs `0.0%` for `kNN_ResidualMemory`, `CoordAccum_Memory`, and `MSE_LoRA_Replay`, and `66.7%–70.0%` for `SumResidual_2x`.
2. **Explicit Scope Boundaries (NOT Claimed)**:
   - **Certified Linear/Convex Guard Guarantee vs. Nonlinear Task Physics**: Fail-closed execution verification guarantees exact rational residual `<= feas_tol_exec` against active learned/certified linear halfspaces and box bounds (raising `ValueError` at `update()` time if an extreme finite action or certificate RHS overflows float64 during normalized-space conversion). It does **not** guarantee task-level zero violation on curved or non-convex physical obstacles under out-of-distribution action perturbations without an external task-level verifier.
   - **Failure-Only High-D Supervision (Track 2)**: Without directional/corrective feedback, `LHBMCoreV2` incurs exploration-phase violations (`AdpSv = 63.9%–73.6%`) and defers on `45.8%–62.5%` of targets once the 3-failure cap is reached; under `MatchPool` evaluation, `kNN_ResidualMemory` achieves higher target completion (`100.0%`) on the domain-structured 3-candidate pool while `LHBMCoreV2` incurs `6.2%` (7-DoF) / `0.0%` (14-DoF) severe violations.
   - **Engineered Locality & Pretraining Scope**: Separating identical-text False Friends (`cos = 1.000`) requires explicit decisive state fields in the `cosine_state` adapter contract. All methods share a frozen base $\pi_0$ pretrained on nominal contexts of all scored splits.
   - **Hardware Scope**: Archived JSON results were produced on `CUDA (RTX 5080)` with `OPENBLAS_NUM_THREADS=1`; exact neural comparator trajectories may differ across CPU vs. GPU backends.
