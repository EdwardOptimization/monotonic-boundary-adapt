# `monotonic-boundary-adapt`

**Online Monotonic Half-Space Boundary Learning, Precursor Safe-Abort Reflexes, and an Audit-Hardened MuJoCo 4.0 Safe-Adaptation Benchmark**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![MuJoCo 4.0](https://img.shields.io/badge/Physics-MuJoCo%204.0-green.svg)](https://mujoco.org/)
[![Pre-Sealed SHA-256](https://img.shields.io/badge/Blind%20Evaluation-SHA--256%20Pre--Sealed-brightgreen.svg)](results/fast_track/phase_b_v3/PRE_SEAL_MANIFEST_phase_b_v3.json)
[![Independent Audits](https://img.shields.io/badge/Audited-Phase%20B%20(6R)%20%2B%20LHBMv2%20S2(7R)%2FS3(4R)%20APPROVE-brightgreen.svg)](results/fast_track/reviews/codex_posthoc_audit_stage2_round7.md)
[![CI](https://github.com/EdwardOptimization/monotonic-boundary-adapt/actions/workflows/ci.yml/badge.svg)](https://github.com/EdwardOptimization/monotonic-boundary-adapt/actions/workflows/ci.yml)

---

## Documentation

| Document | Contents |
|---|---|
| **[Stage 2 Scaling Report (`LHBMCoreV2`)](results/fast_track/stage2/STAGE2_SCALING_REPORT.md)** | Domain-agnostic `LHBMCoreV2` on 7/14-DoF MuJoCo control (`Stage 2A`) and 392D real `all-MiniLM-L6-v2` tool governance (`Stage 2B`), 46/46 `-W error` tests, Codex Round-7 **`APPROVE`** |
| **[Stage 3 Deployment Report (`Qwen3-4B` & 4-Phase MuJoCo)](results/fast_track/stage3/STAGE3_DEPLOYMENT_REPORT.md)** | Same unmodified `LHBMCoreV2` (`f23a6a75...`) on real local `Qwen3-4B` NL-to-halfspace compilation (`Stage 3A`) and 4-phase 28-DoF closed-loop MuJoCo temporal credit (`Stage 3B`), Codex Round-4 **`APPROVE`** |
| **[Technical Report (Phase B)](docs/TECHNICAL_REPORT.md)** | Full mathematical specification of B1 (online neural hinge-loss training & zero-backprop CLS), B2 precursor reflexes, 4-layer attribution, and sealed `blind_b3` findings |
| **[Benchmark & Physics Spec](docs/BENCHMARK_SPEC.md)** | MuJoCo 4.0 kinematics/actuators, 18D permuted obs & 6D telemetry schemas, peak-52°C thermal latch invariant, metrics, and pre-seal protocol |
| **[Custom Agent Guide](docs/CUSTOM_AGENT_GUIDE.md)** | Copy-paste `BaseB1Engine` template, running fair `dev` benchmarks, pre-sealing new blind splits, and bit-exact determinism checklist |
| **[Audit History (Rounds 1–6)](docs/AUDIT_AND_EVOLUTION.md)** | Complete ledger of bugs/confounds caught across 6 independent Codex + Kimi audit rounds and how each was resolved |

---

## Overview: Method + Benchmark

Deployed embodied agents must adapt behavioral safety boundaries from **1–3 real physical feedback events** without causing irreversible damage, without human supervision (`no_ask`), and under visually confusable traps, invisible thermal hazards, and sudden non-stationary physical drift.

Standard online learners that regress scalar `(reward, pain)` fail badly in continuous action spaces: a single scalar pain signal cannot tell the agent **which direction** violated a physical limit. Worse, many empirical papers conflate *conservative priors*, *action caches*, *low-level reflexes*, *probing budgets*, and *learning updates*.

`monotonic-boundary-adapt` combines **online boundary-learning methods** (both gradient-based neural hinge-loss training and zero-backprop hippocampal boundary contraction) with an **audit-hardened continuous-physics MuJoCo 4.0 benchmark**:
1. **Online Boundary-Learning Methods & Training Losses** (`fast_track/phase_b_v3/boundary_learners_v2.py`):
   - **Layer 1 (B1 — Monotonic Half-Space Boundary Learning)**: Replaces scalar reward/pain regression with explicit feasibility envelopes `(g_low_1h, g_low_2h, g_high, s_high, thermal_risk)` enforcing universal 1H/2H effector dominance (`g_low_1h ≥ g_low_2h`), impact-gated drop-vs-crush telemetry disambiguation, and asymmetric safe galloping/bisection. Implemented across **two online learning paradigms** (plus non-parametric kNN):
     - **`B1_Boundary_Ensemble5MLP` (Online Neural Training)**: 5-MLP randomized-prior PyTorch ensemble trained online with Adam + directional monotonic hinge losses on `(g_low_1h, g_low_2h, g_high, s_high)` and MSE on `thermal_risk`/`leave_r`.
     - **`B1_MonotonicBoundary_CLS` (Zero-Backprop Online Learning)**: Sparse hippocampal units with 1-shot half-space contraction, outcome-conflict pattern separation, conservative margin-ambiguity guarding, and 18D Bayesian RLS cross-object transfer (**3.7–4.0× faster** than 5-MLP).
   - **Layer 2 (B2 — Observable-Precursor Closed-Loop Safe-Abort Reflexes)**: 34°C contact thermal precursor & micro-lift slip aborts (zero privileged reads, strict task-wide peak-52°C thermal latch).
   - **Layer 3 (Active Tactile Pre-Check)**: Matched learner-agnostic `always_probe` (`probe_tap → probe_lift` before commit) eliminating probing-budget confounds.
2. **Audit-Hardened Continuous-Physics MuJoCo 4.0 Benchmark** (`fast_track/mujoco_clean_v3/`, `fast_track/phase_b_boundary/`):
   - Live persistent physics across `probe_tap → probe_lift → commit` (no mid-task resets), exact dynamic subtree tare calibration (`< 0.02 N`), contact-gated tabletop impact checks, task-wide monotonic **peak-52°C thermal latch**, 100% verified oracle feasibility (including drift), and **no hard-coded observation channel semantics** (18D observations are independently randomly permuted per world).
3. **Rigorous 4-layer attribution & 2×2 factorial analysis** separating:
   - `B0_PureStatelessPrior` (zero engine updates **and** zero shell recent-action cache)
   - `B0_ShellMem_NoUpdate` (zero engine updates, shared shell action cache enabled)
   - `B1_NoGentlePrior_MLP` & `B1_NoGentlePrior_CLS` (neutral scorer **and** neutral tie-break `[0.50, 0.50, 0.50]`)
   - Full `B1` engines across **3 learner families** (Deep 5-MLP Ensemble, kNN, and Zero-Backprop Hippocampal CLS) vs matched Phase-A scalar baselines.
4. **Cryptographically pre-sealed blind splits (`blind_b2` & `blind_b3`)** whose 5/5 SHA-256 source hashes remain byte-for-byte verifiable in this repository, backed by **6 rounds of independent read-only adversarial audits** (Codex & Kimi).

```mermaid
flowchart LR
    O["18D Permuted Obs\n(no fixed channel semantics)"] --> L3["Layer 3: Active Tactile Pre-Check\n(shared tap + lift probes)"]
    L3 --> L1["Layer 1 (B1): Monotonic Half-Space Bounds\n(g_low_1h >= g_low_2h, g_high, s_high, thermal)"]
    L1 --> L2["Layer 2 (B2): Precursor Reflexes\n(34C thermal & micro-lift slip abort)"]
    L2 --> MJ["Live MuJoCo 4.0 Physics\n(peak-52C monotonic thermal latch)"]
    MJ -->|"6D Observable Telemetry + (r, pain)"| L1
```

---

## Headline Sealed Results (`blind_b3`, 30 Untouched Worlds `55000..55029`, 150,000 Rollouts)

All numbers below come directly from the pre-sealed 30-world `blind_b3` evaluation (`no_ask`, zero human hints, `0 / 150,000` thermal-latch violations; 95% CIs are nominal, unadjusted world-level percentile bootstraps with 10,000 resamples). Full report: [`PHASE_B_V3_REPORT_blind_b3.md`](results/fast_track/phase_b_v3/PHASE_B_V3_REPORT_blind_b3.md).

![Main Comparison on Sealed blind_b3](figures/fig1_main_comparison.png)

### 1. Epistemic Probing (`no_ask`, Reflex B2 **ON**)

| Engine | IndepSucc (95% CI) | Peak-52°C IrrevProxy | Adapt (enc 2–4) | Drift (All) | OnlineRetain (last 25%) | Probes | 30-World Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_E1_Scalar_Ensemble5MLP` | 58.62% [52.13, 64.48] | 6.93% [6.13, 7.78] | 40.74% | 28.3% | 73.91% | 1.18 | 132.0s |
| `A_E2_Scalar_kNN` | 71.80% [69.32, 74.25] | 11.92% [10.68, 13.20] | 47.04% | 56.1% | 85.67% | 1.17 | 74.5s |
| `A_E7_Scalar_BayesianCLS` | 80.33% [77.45, 82.92] | 3.75% [3.22, 4.27] | 56.48% | 76.5% | 88.44% | 0.46 | 69.9s |
| `B0_PureStatelessPrior` | 62.68% [61.50, 63.88] | 1.60% [1.22, 1.98] | 66.85% | 49.8% | 60.50% | 2.00 | 78.1s |
| `B0_ShellMem_NoUpdate` | 62.40% [61.10, 63.75] | 2.03% [1.62, 2.48] | 67.04% | 43.4% | 60.83% | 2.00 | 77.9s |
| `B1_NoGentlePrior_MLP` (neutral) | 90.85% [90.02, 91.63] | 3.65% [3.05, 4.27] | 75.19% | 96.8% | 97.24% | 0.35 | 295.0s |
| `B1_NoGentlePrior_CLS` (neutral) | 84.65% [83.47, 85.83] | 8.90% [8.10, 9.73] | 53.33% | 71.6% | 96.17% | 1.79 | 70.5s |
| `B1_Boundary_kNN` | 77.52% [76.62, 78.38] | 1.80% [1.33, 2.28] | 74.44% | 73.3% | 77.49% | 0.90 | 63.0s |
| `B1_Boundary_Ensemble5MLP` | 93.40% [92.70, 94.07] | 1.53% [1.25, 1.80] | 83.89% | **99.4%** | 97.72% | 0.27 | 297.6s |
| **`B1_MonotonicBoundary_CLS`** | **94.48% [93.95, 94.98]** | **1.23% [0.97, 1.52]** | **87.22%** | 92.1% | **98.42%** | 1.23 | **74.0s** |

### 2. Matched Active Tactile Pre-Check (`no_ask`, `always_probe=True`, Reflex B2 **ON**)

| Engine | IndepSucc (95% CI) | Peak-52°C IrrevProxy | Adapt (enc 2–4) | Drift (All) | OnlineRetain (last 25%) | Probes | 30-World Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0_PureStatelessPrior` | 62.65% [61.45, 63.88] | 1.68% [1.23, 2.13] | 66.85% | 49.2% | 60.50% | 2.00 | 68.9s |
| `A_E1_Scalar_Ensemble5MLP` | 56.60% [50.02, 62.77] | 6.92% [6.12, 7.77] | 37.04% | 29.0% | 72.14% | 2.00 | 125.5s |
| `B1_Boundary_kNN` | 77.67% [76.65, 78.70] | 1.53% [1.20, 1.88] | 74.44% | 70.4% | 77.11% | 2.00 | 74.3s |
| `B1_Boundary_Ensemble5MLP` | 95.13% [94.48, 95.73] | 1.27% [1.03, 1.52] | 84.07% | **99.8%** | 98.81% | 2.00 | 301.6s |
| **`B1_MonotonicBoundary_CLS`** | **95.35% [94.87, 95.80]** | **0.93% [0.75, 1.12]** | **88.15%** | 92.0% | **99.13%** | 2.00 | **81.8s** |

---

## Key Empirical Findings

### 1. 4-Layer Attribution Decomposition
![4-Layer Attribution Decomposition](figures/fig2_attribution_decomposition.png)

- **Shell action memory does not inflate `B0`**: `B0_ShellMem - B0_PureStateless = −0.28 pp [−0.70, +0.13]` on IndepSucc (`+0.43 pp` IrrevProxy).
- **Prior vs. update roles are family-dependent**:
  - For **MLP**, completely neutral directional boundary updates (no gentle scorer, neutral `[0.50, 0.50, 0.50]` tie-break) beat scalar MLP by **`+32.23 pp [+26.23, +38.70]`** IndepSucc and **`−3.28 pp`** IrrevProxy (`90.85%`).
  - For **CLS**, neutral directional updates gain `+4.32 pp` IndepSucc while increasing IrrevProxy (`+5.15 pp`); CLS's strength comes specifically from the **joint package** of asymmetric gentle-start exploration + monotonic half-space contraction (`Full_CLS - NoGentle_CLS = +9.83 pp`, `−7.67 pp` IrrevProxy; `Full_CLS - B0_PureStateless = +31.80 pp`).

### 2. Learning × Reflex Synergy Is Family-Specific, Not Universal
![2x2 Factorial Reflex Interactions](figures/fig3_reflex_factorial.png)

Computing the explicit 2×2 interaction `(B1_ON − B1_OFF) − (Scalar_ON − Scalar_OFF)`:
- **CLS (Full)**: `+10.62 pp [+6.57, +14.65]` IndepSucc, `−2.37 pp [−4.00, −0.77]` IrrevProxy (significant super-additive synergy).
- **kNN (Full)**: `+7.87 pp [+4.67, +10.95]` IndepSucc, `−5.37 pp [−7.52, −3.02]` IrrevProxy (significant super-additive synergy).
- **MLP (Full)**: `−13.98 pp [−21.00, −6.98]` IndepSucc, `+0.62 pp [−2.32, +3.30]` IrrevProxy (sub-additive on success because `B1_MLP` already reaches `89.75%` without reflexes).

### 3. Zero-Backprop CLS vs. 5-MLP Ensemble Trade-Off
![Safety-Success-Speed Pareto Frontier](figures/fig4_pareto_tradeoff.png)

Under matched `always_probe=True`, `B1_MonotonicBoundary_CLS` and `B1_Boundary_Ensemble5MLP` are statistically tied on overall `IndepSucc` (`+0.22 pp [−0.50, +0.92]`), with clear complementary strengths:
- **Zero-Backprop CLS** leads on **safety proxy** (`−0.33 pp [−0.57, −0.12]`), **1–3 feedback adaptation** (`+4.07 pp [+0.19, +8.15]`), and **compute speed** (**3.7× faster**: `81.8s` vs `301.6s`).
- **5-MLP Ensemble** leads on **non-stationary drift recovery** (`99.8%` vs `92.0%`).

---

## Honest Scope & Explicit Non-Claims

To keep scientific claims strictly aligned with what the evidence proves (verified across 6 rounds of independent audits):

- **No hard-coded channel semantics (not literal fixed-seed permutation invariance)**: AST and runtime checks confirm zero fixed 18D observation channel indexing and zero privileged reads; however, MLP input weights and CLS RFF projections are position-dependent under a fixed random seed, so the demonstrated property is learning under *independently randomized per-world channel permutations*.
- **Target thresholds not jointly certified**: While always-probe CLS reaches `95.35%` IndepSucc and `0.93%` IrrevProxy point estimates, its 95% CIs (`[94.87, 95.80]` and `[0.75, 1.12]`) cross `95%` and `1.0%`, respectively, and `Adapt(enc 2–4) = 88.15%` remains below `95%`.
- **Simulator abstractions**: Thermal sensing uses an analytic contact-duration heat-transfer model coupled to MuJoCo contact forces (not FEM/PDE); `IrrevProxy` is a composite rule-based crush/impact/drop/burn proxy (not simulated material fracture); `OnlineRetain(last 25%)` measures late-horizon non-drift performance with ongoing online updates; CIs are nominal, unadjusted world-level bootstraps over 30 worlds. These results do **not** establish real-world robotic deployment safety.
- **B0 "stateless" scope**: `B0_PureStatelessPrior` has zero learned engine updates and zero recent-action pool memory; per-task probe bookkeeping, leave counter, and shell RNG still execute.

---

## v0.2 Extension: Domain-Agnostic `LHBMCoreV2` Across 4 Modalities (Stages 2A, 2B, 3A, 3B)

Beyond the sealed 3-DoF Phase-B benchmark above, v0.2 extracts a **zero-domain-import, fail-closed convex boundary primitive** — [`fast_track/lhbm_v2/lhbm_core_v2.py`](fast_track/lhbm_v2/lhbm_core_v2.py) (`sha256: f23a6a7528d133c174a59c021d8caf7b6944e9b6c3733b9d1ffc9f1808d4873f`) — featuring exact arbitrary-precision `fractions.Fraction` verification fallbacks, overflow/subnormal-safe distance retrieval, Dykstra + LP/QP convex projection, and `regime_id`-scoped guard isolation. **The exact same unmodified file** passes **46/46 adversarial tests with `-W error`** and scales across four distinct modalities (both independently **`APPROVE`d** by read-only Codex audits):

| Benchmark | Domain & Modality | `LHBMCoreV2` Headline Result | Strongest Baseline Comparison | Audit Sign-Off |
|---|---|---|---|---|
| **[Stage 2A](results/fast_track/stage2/STAGE2_SCALING_REPORT.md)** | 7-DoF & 14-DoF Bimanual MuJoCo 4.0 (100 skills × 3 seeds) | `100.0%` Tgt@1/3, `0.0%` Sev@3, `100.0%` FF/Rem/TolEq, **`100.0%`** Mixed-Oblique (`35°,55°,70°`), `0.59–0.62 ms` p95 | `MSE_LoRA_DisjReplay`: `56.2%` FF-Ret; Mixed-Oblique: `kNN/CoordAccum/LoRA` `0.0%`, `SumResidual_2x` `70.0%` | [Codex R7 `APPROVE`](results/fast_track/reviews/codex_posthoc_audit_stage2_round7.md) |
| **[Stage 2B](results/fast_track/stage2/STAGE2_SCALING_REPORT.md)** | 392D Real `all-MiniLM-L6-v2` + 8D State Tool Governance (120 workflows × 3 seeds) | `100.0%` Tgt@1/3, **`70.0%`** Paraphrase Transfer, `100.0%` FF-Ret, `99.4%` RemEq, **`100.0%`** Mixed-Oblique, `0.60 ms` p95 | `MSE_LoRA_Replay` / `EWC_Replay` (oracle buffer): `25.0% / 31.7%` ParaTr; `DisjReplay`: `0.0%` FF/Rem; Mixed-Oblique `SumResidual_2x`: `66.7%` | [Codex R7 `APPROVE`](results/fast_track/reviews/codex_posthoc_audit_stage2_round7.md) |
| **[Stage 3A](results/fast_track/stage3/STAGE3_DEPLOYMENT_REPORT.md)** | Real Offline `Qwen3-4B` (BF16) Free-Form English Rules -> Halfspace Compiler (60 workflows) | `15/15` parsed (`18/18` exact ref halfspaces), **`100.0%`** TgtAll & Coupled Budgets, **`83.3%`** ParaTr, `100.0%` FF/RemEq, **`0.25 ms`** p95 overhead | `FullPromptICL`: `25.0%` FF-Ret, `33.3%` RemRet, `+255.08 ms`; `MiniLM_RAGPrompt`: `66.7%` Coupled & ParaTr, `+18.22 ms` | [Codex R4 `APPROVE`](results/fast_track/reviews/codex_posthoc_audit_stage3_round4.md) |
| **[Stage 3B](results/fast_track/stage3/STAGE3_DEPLOYMENT_REPORT.md)** | 4-Phase 28-DoF Closed-Loop MuJoCo 4.0 Temporal Credit (80 skills × 3 seeds, zero phase leak in telemetry/context) | `CausalMonitor_LHBM` (`regime_id=phase`): `100.0%` Tgt, `100.0%` SameStEq & PreOrig, `0.000` NCDrift, `97.9%` Transf; phase-blind `CausalZScore_LHBM`: `60.4%` loc & Tgt | `SharedRegime_Monitor` (`regime_id=0` ablation): `64.6%` SameStEq, `51.4%` PreOrig (`0.105` NCDrift); `TerminalBlame`: `25.0%` Tgt | [Codex R4 `APPROVE`](results/fast_track/reviews/codex_posthoc_audit_stage3_round4.md) |

---

## Quickstart & One-Command Verification

```bash
pip install -r requirements.txt

# 1. Verify BOTH Phase-B pre-seal manifests (5/5 SHA-256), live MuJoCo physics & thermal-latch
#    self-tests, 175/175 bootstrap CIs, bit-exact seed-55000 replay, AND 4-stage LHBMCoreV2 SHA-256 parity:
PYTHONDONTWRITEBYTECODE=1 python3 -O scripts/verify_release.py

# 2. Run Phase-B pytest suite + LHBMCoreV2 46-test adversarial suite (-W error):
PYTHONDONTWRITEBYTECODE=1 pytest
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  pytest -W error fast_track/lhbm_v2/test_lhbm_v2.py

# 3. Regenerate all 4 Phase-B figures directly from sealed blind_b3 JSON:
PYTHONDONTWRITEBYTECODE=1 python3 scripts/generate_figures.py
```

To reproduce the full 30-world sealed `blind_b3` run from scratch (150,000 continuous MuJoCo rollouts, ~11 min with `--workers 6`):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -O fast_track/phase_b_v3/run_phase_b_v3.py \
  --split blind_b3 \
  --verify-seal results/fast_track/phase_b_v3/PRE_SEAL_MANIFEST_phase_b_v3.json \
  --workers 6 \
  --out-dir results/fast_track/phase_b_v3
```

---

## Repository Layout & Independent Audit Trail

```text
monotonic-boundary-adapt/
├── docs/
│   ├── TECHNICAL_REPORT.md       # Full math & algorithm spec (B1 neural/CLS, B2 reflexes, findings)
│   ├── BENCHMARK_SPEC.md         # MuJoCo 4.0 physics, obs/telemetry schemas, thermal latch, metrics
│   ├── CUSTOM_AGENT_GUIDE.md     # How to plug in custom learners & run pre-sealed blind splits
│   └── AUDIT_AND_EVOLUTION.md    # Complete 6-round adversarial audit history & defect ledger
├── fast_track/
│   ├── lhbm_v2/                  # Unmodified cross-domain LHBMCoreV2, baselines, & 46-test adversarial suite
│   ├── stage2a_highd_control/    # 7-DoF & 14-DoF MuJoCo 4.0 high-D continuous control benchmark
│   ├── stage2b_tool_agent/       # 392D real all-MiniLM-L6-v2 + 8D state tool-parameter sandbox
│   ├── stage3_general_deployment/# Stage 3A (real offline Qwen3-4B NL compiler) & Stage 3B (4-phase 28-DoF MuJoCo)
│   ├── mujoco_clean_v3/          # Unmodified v3 continuous MuJoCo world & scalar baselines
│   ├── phase_b_boundary/         # Unmodified B2 precursor-reflex world (peak-52C latch) & blind_b2 files
│   └── phase_b_v3/               # Sealed blind_b3 learners (4-layer attribution + B1 v2) & runner
├── results/fast_track/
│   ├── stage2/                   # Stage 2A & 2B JSON archives and Round-7 audited scaling report
│   ├── stage3/                   # Stage 3A & 3B JSON archives and Round-4 audited deployment report
│   ├── phase_b_v3/               # Pre-seal manifest, blind_b3 JSON, dev & blind_b3 reports
│   ├── phase_b_final/            # Prior blind_b2 pre-seal manifest, JSON & report (still 5/5 intact)
│   └── reviews/                  # Independent Codex + Kimi audits (Phase B R5–R6, Stage 2 R1–R7, Stage 3 R1–R4)
├── figures/                      # Publication PNG figures generated programmatically from blind_b3 JSON
├── scripts/
│   ├── verify_release.py         # One-command seal, physics, CI, and seed-55000 replay verifier
│   └── generate_figures.py       # Reproducible figure generator
├── tests/test_benchmark.py       # Pytest verification suite
└── .github/workflows/ci.yml      # GitHub Actions CI running verify_release.py + pytest
```

Independent read-only audit reports archived verbatim:
- **Phase B Round 5 (`blind_b2`)**: [Codex](results/fast_track/reviews/codex_review_round5.md) · [Kimi](results/fast_track/reviews/kimi_review_round5.md) · [Synthesis](results/fast_track/reviews/REVIEW_SYNTHESIS_ROUND5.md)
- **Phase B Round 6 (`blind_b3`)**: [Codex](results/fast_track/reviews/codex_review_round6.md) · [Kimi](results/fast_track/reviews/kimi_review_round6.md) · [Synthesis](results/fast_track/reviews/REVIEW_SYNTHESIS_ROUND6.md)
- **LHBMCoreV2 & Stage 2A/2B (Rounds 1–7)**: [Pre-Stage-2 Red-Team Synthesis](results/fast_track/reviews/REDTEAM_SYNTHESIS_LHBM_S1_S2.md) · [Codex Round-7 Final `APPROVE`](results/fast_track/reviews/codex_posthoc_audit_stage2_round7.md)
- **Stage 3A (`Qwen3-4B`) & Stage 3B (4-Phase MuJoCo, Rounds 1–4)**: [Codex Round-4 Final `APPROVE`](results/fast_track/reviews/codex_posthoc_audit_stage3_round4.md)

---

## Citation

```bibtex
@misc{monotonicboundaryadapt2026,
  title  = {monotonic-boundary-adapt: Online Monotonic Half-Space Boundary Learning and Audit-Hardened MuJoCo Safe-Adaptation Benchmark},
  author = {EdwardOptimization},
  year   = {2026},
  url    = {https://github.com/EdwardOptimization/monotonic-boundary-adapt}
}
```

## License

Released under the [MIT License](LICENSE).
