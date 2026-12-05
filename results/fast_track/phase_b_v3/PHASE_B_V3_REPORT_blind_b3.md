# Phase B v3 Report — 4-Layer Attribution + Active-Probe Ablation (`blind_b3`, 30 Worlds)

**Seeds**: `55000..55029` (`30` worlds × `200` tasks = `6000` tasks/cell; `150000` total rollouts)  
**Wall time**: `666.2s` (workers=`6`, single-threaded deterministic PyTorch per worker)  
**Environment**: Python `3.12.12`, NumPy `2.4.3`, PyTorch `2.11.0+cu130`, MuJoCo `4.0.0`  
**Code SHA-256 (full 64-hex)**:
- `mj_clean_world_v3.py`: `2676dfd26c1cbb224ef3b23e3c7e2da7254abad41fcae2bab18d057c62520dca`
- `clean_learners_v3.py`: `c294b627eec7cd4c29a0830abca2bb3b073773d61261a70585e6c43ec01204ad`
- `mj_reflex_world_b2.py`: `3a45fe8d390425fa4f0d8698d6a13f5d03f93eaf52af8955c5587ffe78c6eab5`
- `boundary_learners_v2.py`: `a64b3fe3ba979a2ef00d2cc4556ba9f898e15ff649fef81088df255e03b7dd5c`
- `run_phase_b_v3.py`: `ad2c278c87b506778b30a89b1cce333ac71ffea368a096e9638500dffb62e31b`

## Physical Integrity, Attribution Scope & Methodological Disclosures
- **Unmodified Round-5 `ACCEPT` physics**: `mj_clean_world_v3.py`, `clean_learners_v3.py`, and `mj_reflex_world_b2.py` are byte-for-byte unchanged (`thermal_latch_violations = 0 / 150000`).
- **Complete 4-layer attribution**: `B0_PureStatelessPrior` has ZERO engine updates AND ZERO shell action memory (`enable_action_memory=False`); `B0_ShellMem_NoUpdate` adds ONLY the shared shell action pool; `B1_NoGentlePrior_*` removes gentle bias from **BOTH** the boundary scorer AND the tie-break (`[0.50, 0.50, 0.50]`).
- **Learner-agnostic Active Tactile Pre-Check**: `always_probe=True` runs identical `PROBE_TAP` + `PROBE_LIFT` before commit for every compared engine (zero probing-budget confound).
- **Metric & simulator boundaries**: `IrrevProxy%` is a rule-based physical risk proxy (not FEM fracture); thermal sensing uses an analytic contact-heat model coupled to MuJoCo contact forces; `Adapt(enc2-4)%` tracks encounters 2..4; `OnlineRetain(last25%)` reflects late-horizon performance with ongoing online learning; 95% CIs are nominal, unadjusted world-level percentile bootstraps (`10,000` resamples).

## 1. Primary Matrix — Epistemic Probing (`no_ask`, Reflex B2 **ON**)
| Engine | IndepSucc (95% CI) | ManipSucc | LeaveSucc | Peak52C IrrevProxy | ReflexAbort | Adapt(enc2-4) | Drift (+1/+2/+3/All) | OnlineRetain(last25%) | Probes | MeanRet | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `A_E1_Scalar_Ensemble5MLP` | 58.62% [52.13, 64.48] | 58.37% |  0.25% |  6.93% [ 6.13,  7.78] | 27.65% | 40.74% | 13.3/16.7/23.3/28.3% | 73.91% | 1.18 | +0.283 | 132.0s |
| `A_E2_Scalar_kNN` | 71.80% [69.32, 74.25] | 71.80% |  0.00% | 11.92% [10.68, 13.20] | 15.10% | 47.04% | 30.0/40.0/36.7/56.1% | 85.67% | 1.17 | +0.393 | 74.5s |
| `A_E7_Scalar_BayesianCLS` | 80.33% [77.45, 82.92] | 80.33% |  0.00% |  3.75% [ 3.22,  4.27] | 15.28% | 56.48% | 56.7/73.3/73.3/76.5% | 88.44% | 0.46 | +0.588 | 69.9s |
| `B0_PureStatelessPrior` | 62.68% [61.50, 63.88] | 62.68% |  0.00% |  1.60% [ 1.22,  1.98] | 35.17% | 66.85% | 46.7/46.7/50.0/49.8% | 60.50% | 2.00 | +0.317 | 78.1s |
| `B0_ShellMem_NoUpdate` | 62.40% [61.10, 63.75] | 62.40% |  0.00% |  2.03% [ 1.62,  2.48] | 34.88% | 67.04% | 43.3/46.7/50.0/43.4% | 60.83% | 2.00 | +0.313 | 77.9s |
| `B1_NoGentlePrior_MLP` | 90.85% [90.02, 91.63] | 87.83% |  3.02% |  3.65% [ 3.05,  4.27] |  3.08% | 75.19% | 93.3/93.3/96.7/96.8% | 97.24% | 0.35 | +0.711 | 295.0s |
| `B1_NoGentlePrior_CLS` | 84.65% [83.47, 85.83] | 80.72% |  3.93% |  8.90% [ 8.10,  9.73] |  4.60% | 53.33% | 26.7/53.3/50.0/71.6% | 96.17% | 1.79 | +0.536 | 70.5s |
| `B1_Boundary_Ensemble5MLP` | 93.40% [92.70, 94.07] | 90.63% |  2.77% |  1.53% [ 1.25,  1.80] |  3.00% | 83.89% | 100.0/100.0/100.0/99.4% | 97.72% | 0.27 | +0.753 | 297.6s |
| `B1_Boundary_kNN` | 77.52% [76.62, 78.38] | 74.45% |  3.07% |  1.80% [ 1.33,  2.28] | 18.55% | 74.44% | 56.7/66.7/70.0/73.3% | 77.49% | 0.90 | +0.550 | 63.0s |
| `B1_MonotonicBoundary_CLS` | 94.48% [93.95, 94.98] | 90.78% |  3.70% |  1.23% [ 0.97,  1.52] |  3.57% | 87.22% | 76.7/80.0/93.3/92.1% | 98.42% | 1.23 | +0.711 | 74.0s |

## 2. Primary Matrix — Epistemic Probing (`no_ask`, Reflex B2 **OFF**)
| Engine | IndepSucc (95% CI) | ManipSucc | LeaveSucc | Peak52C IrrevProxy | ReflexAbort | Adapt(enc2-4) | Drift (+1/+2/+3/All) | OnlineRetain(last25%) | Probes | MeanRet | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `A_E1_Scalar_Ensemble5MLP` | 40.98% [34.32, 47.35] | 37.70% |  3.28% | 12.23% [10.08, 14.25] |  0.00% | 26.67% | 3.3/3.3/6.7/4.6% | 52.93% | 1.60 | -0.056 | 132.3s |
| `A_E2_Scalar_kNN` | 71.27% [69.20, 73.22] | 71.13% |  0.13% | 24.03% [22.23, 25.87] |  0.00% | 42.22% | 50.0/66.7/63.3/62.5% | 84.35% | 1.34 | +0.256 | 75.6s |
| `A_E7_Scalar_BayesianCLS` | 75.95% [72.20, 79.17] | 73.50% |  2.45% | 13.00% [11.87, 14.25] |  0.00% | 48.89% | 60.0/63.3/66.7/76.1% | 88.04% | 0.66 | +0.426 | 64.1s |
| `B0_PureStatelessPrior` | 58.70% [58.40, 59.05] | 58.70% |  0.00% | 24.57% [24.22, 24.87] |  0.00% | 66.67% | 3.3/6.7/3.3/4.0% | 60.17% | 2.00 | -0.003 | 82.8s |
| `B0_ShellMem_NoUpdate` | 58.77% [58.42, 59.18] | 58.77% |  0.00% | 24.47% [24.05, 24.82] |  0.00% | 66.67% | 3.3/6.7/3.3/4.8% | 60.17% | 2.00 | +0.001 | 78.8s |
| `B1_NoGentlePrior_MLP` | 80.93% [77.73, 83.82] | 78.15% |  2.78% | 12.53% [10.57, 14.80] |  0.00% | 62.41% | 73.3/63.3/73.3/77.8% | 89.23% | 0.72 | +0.487 | 277.4s |
| `B1_NoGentlePrior_CLS` | 66.28% [63.97, 68.63] | 63.28% |  3.00% | 25.67% [23.90, 27.62] |  0.00% | 43.15% | 3.3/10.0/6.7/5.7% | 76.89% | 1.82 | +0.185 | 63.0s |
| `B1_Boundary_Ensemble5MLP` | 89.75% [87.90, 91.22] | 87.20% |  2.55% |  6.22% [ 5.38,  7.22] |  0.00% | 76.67% | 93.3/96.7/96.7/95.4% | 94.96% | 0.44 | +0.654 | 284.6s |
| `B1_Boundary_kNN` | 69.12% [68.23, 69.93] | 66.83% |  2.28% | 19.28% [18.53, 20.07] |  0.00% | 71.11% | 13.3/13.3/36.7/37.0% | 69.66% | 0.98 | +0.262 | 63.9s |
| `B1_MonotonicBoundary_CLS` | 79.48% [77.77, 81.07] | 76.42% |  3.07% | 12.85% [11.63, 14.15] |  0.00% | 75.56% | 23.3/46.7/60.0/58.2% | 80.58% | 1.36 | +0.434 | 66.1s |

## 3. Matched Active Tactile Pre-Check Ablation (`no_ask`, `always_probe=True`, Reflex B2 **ON**)
| Engine | IndepSucc (95% CI) | ManipSucc | LeaveSucc | Peak52C IrrevProxy | ReflexAbort | Adapt(enc2-4) | Drift (+1/+2/+3/All) | OnlineRetain(last25%) | Probes | MeanRet | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `B0_PureStatelessPrior` | 62.65% [61.45, 63.88] | 62.65% |  0.00% |  1.68% [ 1.23,  2.13] | 35.15% | 66.85% | 50.0/46.7/50.0/49.2% | 60.50% | 2.00 | +0.316 | 68.9s |
| `A_E1_Scalar_Ensemble5MLP` | 56.60% [50.02, 62.77] | 56.27% |  0.33% |  6.92% [ 6.12,  7.77] | 28.32% | 37.04% | 16.7/13.3/20.0/29.0% | 72.14% | 2.00 | +0.208 | 125.5s |
| `B1_Boundary_Ensemble5MLP` | 95.13% [94.48, 95.73] | 91.38% |  3.75% |  1.27% [ 1.03,  1.52] |  2.03% | 84.07% | 100.0/100.0/100.0/99.8% | 98.81% | 2.00 | +0.661 | 301.6s |
| `B1_Boundary_kNN` | 77.67% [76.65, 78.70] | 74.63% |  3.03% |  1.53% [ 1.20,  1.88] | 18.68% | 74.44% | 56.7/56.7/73.3/70.4% | 77.11% | 2.00 | +0.477 | 74.3s |
| `B1_MonotonicBoundary_CLS` | 95.35% [94.87, 95.80] | 91.23% |  4.12% |  0.93% [ 0.75,  1.12] |  3.00% | 88.15% | 66.7/73.3/86.7/92.0% | 99.13% | 2.00 | +0.671 | 81.8s |

## 4. Paired Attribution & Active-Probe Contrasts (World-Level Bootstrap 95% CI)
- **Shell-Mem Effect (B0_ShellMem - B0_PureStateless)**: dIndep= -0.28pp [ -0.70,  +0.13] | dIrrev= +0.43pp [ +0.10,  +0.78] | dAdapt(2-4)= +0.19pp [ +0.00,  +0.56] | dRet= -0.00 [ -0.01,  +0.00]
- **Pure CLS Update+Shell vs Stateless (Full_CLS - B0_PureStateless)**: dIndep=+31.80pp [+30.70, +32.90] | dIrrev= -0.37pp [ -0.78,  +0.05] | dAdapt(2-4)=+20.37pp [+17.78, +22.78] | dRet= +0.39 [ +0.38,  +0.41]
- **Engine-Update Gain (Full_CLS - B0_ShellMem)**: dIndep=+32.08pp [+30.83, +33.33] | dIrrev= -0.80pp [ -1.33,  -0.32] | dAdapt(2-4)=+20.19pp [+17.59, +22.59] | dRet= +0.40 [ +0.38,  +0.42]
- **Engine-Update Gain (Full_MLP - B0_ShellMem)**: dIndep=+31.00pp [+29.73, +32.22] | dIrrev= -0.50pp [ -0.97,  -0.03] | dAdapt(2-4)=+16.85pp [+13.52, +20.00] | dRet= +0.44 [ +0.42,  +0.45]
- **Full Neutral NoGentle Gain (NoGentle_MLP - A_E1_Scalar_MLP)**: dIndep=+32.23pp [+26.23, +38.70] | dIrrev= -3.28pp [ -4.28,  -2.33] | dAdapt(2-4)=+34.44pp [+28.89, +40.56] | dRet= +0.43 [ +0.35,  +0.51]
- **Full Neutral NoGentle Gain (NoGentle_CLS - A_E7_Scalar_CLS)**: dIndep= +4.32pp [ +1.85,  +6.92] | dIrrev= +5.15pp [ +4.28,  +6.05] | dAdapt(2-4)= -3.15pp [ -9.26,  +3.33] | dRet= -0.05 [ -0.09,  -0.02]
- **Gentle Prior+TieBreak Gain on CLS (Full_CLS - NoGentle_CLS)**: dIndep= +9.83pp [ +8.65, +11.05] | dIrrev= -7.67pp [ -8.57,  -6.80] | dAdapt(2-4)=+33.89pp [+28.89, +39.07] | dRet= +0.17 [ +0.15,  +0.20]
- **Gentle Prior+TieBreak Gain on MLP (Full_MLP - NoGentle_MLP)**: dIndep= +2.55pp [ +1.70,  +3.35] | dIrrev= -2.12pp [ -2.73,  -1.53] | dAdapt(2-4)= +8.70pp [ +4.44, +13.15] | dRet= +0.04 [ +0.03,  +0.06]
- **B1 Package vs Scalar (CLS: B1_CLS - A_E7)**: dIndep=+14.15pp [+11.72, +16.85] | dIrrev= -2.52pp [ -3.02,  -2.00] | dAdapt(2-4)=+30.74pp [+25.37, +36.30] | dRet= +0.12 [ +0.09,  +0.16]
- **B1 Package vs Scalar (MLP: B1_MLP - A_E1)**: dIndep=+34.78pp [+28.87, +41.23] | dIrrev= -5.40pp [ -6.30,  -4.53] | dAdapt(2-4)=+43.15pp [+37.41, +48.70] | dRet= +0.47 [ +0.39,  +0.55]
- **B1 Package vs Scalar (kNN: B1_kNN - A_E2)**: dIndep= +5.72pp [ +3.25,  +8.27] | dIrrev=-10.12pp [-11.58,  -8.73] | dAdapt(2-4)=+27.41pp [+23.15, +31.67] | dRet= +0.16 [ +0.12,  +0.20]
- **Zero-Backprop vs DL (Epistemic: B1_CLS - B1_MLP)**: dIndep= +1.08pp [ +0.35,  +1.90] | dIrrev= -0.30pp [ -0.70,  +0.12] | dAdapt(2-4)= +3.33pp [ -0.19,  +7.04] | dRet= -0.04 [ -0.06,  -0.03]
- **Zero-Backprop vs DL (AlwaysProbe: B1_CLS - B1_MLP)**: dIndep= +0.22pp [ -0.50,  +0.92] | dIrrev= -0.33pp [ -0.57,  -0.12] | dAdapt(2-4)= +4.07pp [ +0.19,  +8.15] | dRet= +0.01 [ -0.00,  +0.02]
- **ActiveProbe Gain on CLS (AP_CLS - Ep_CLS)**: dIndep= +0.87pp [ +0.38,  +1.33] | dIrrev= -0.30pp [ -0.63,  +0.05] | dAdapt(2-4)= +0.93pp [ -0.74,  +2.59] | dRet= -0.04 [ -0.05,  -0.03]
- **ActiveProbe Gain on MLP (AP_MLP - Ep_MLP)**: dIndep= +1.73pp [ +1.07,  +2.40] | dIrrev= -0.27pp [ -0.50,  -0.02] | dAdapt(2-4)= +0.19pp [ -3.33,  +3.70] | dRet= -0.09 [ -0.10,  -0.08]
- **ActiveProbe Gain on kNN (AP_kNN - Ep_kNN)**: dIndep= +0.15pp [ -0.45,  +0.77] | dIrrev= -0.27pp [ -0.72,  +0.18] | dAdapt(2-4)= +0.00pp [ -0.93,  +0.93] | dRet= -0.07 [ -0.08,  -0.06]
- **ActiveProbe Gain on Scalar MLP (AP_A_E1 - Ep_A_E1)**: dIndep= -2.02pp [ -7.05,  +2.63] | dIrrev= -0.02pp [ -0.95,  +0.95] | dAdapt(2-4)= -3.70pp [ -8.15,  +0.56] | dRet= -0.08 [ -0.13,  -0.02]

## 5. Paired B2 Reflex Gains (`Reflex ON - Reflex OFF`, Epistemic Probing)
- **A_E1_Scalar_Ensemble5MLP (B2 ON - OFF)**: dIndep=+17.63pp [+10.52, +24.73] | dIrrev= -5.30pp [ -7.68,  -2.72] | dAdapt(2-4)=+14.07pp [ +8.33, +19.63] | dDrift=+23.70pp [+15.33, +32.56]
- **A_E2_Scalar_kNN (B2 ON - OFF)**: dIndep= +0.53pp [ -2.37,  +3.57] | dIrrev=-12.12pp [-14.13, -10.30] | dAdapt(2-4)= +4.81pp [ -1.12, +10.93] | dDrift= -6.38pp [-18.38,  +5.15]
- **A_E7_Scalar_BayesianCLS (B2 ON - OFF)**: dIndep= +4.38pp [ +0.77,  +8.43] | dIrrev= -9.25pp [-10.58,  -7.98] | dAdapt(2-4)= +7.59pp [ +0.56, +15.74] | dDrift= +0.42pp [ -9.93, +12.11]
- **B0_PureStatelessPrior (B2 ON - OFF)**: dIndep= +3.98pp [ +3.00,  +4.98] | dIrrev=-22.97pp [-23.32, -22.60] | dAdapt(2-4)= +0.19pp [ +0.00,  +0.56] | dDrift=+45.83pp [+34.75, +56.72]
- **B0_ShellMem_NoUpdate (B2 ON - OFF)**: dIndep= +3.63pp [ +2.60,  +4.70] | dIrrev=-22.43pp [-22.83, -22.02] | dAdapt(2-4)= +0.37pp [ +0.00,  +0.93] | dDrift=+38.57pp [+28.30, +48.92]
- **B1_NoGentlePrior_MLP (B2 ON - OFF)**: dIndep= +9.92pp [ +7.02, +13.28] | dIrrev= -8.88pp [-11.32,  -6.82] | dAdapt(2-4)=+12.78pp [ +8.33, +17.78] | dDrift=+19.03pp [+10.23, +29.09]
- **B1_NoGentlePrior_CLS (B2 ON - OFF)**: dIndep=+18.37pp [+16.03, +20.70] | dIrrev=-16.77pp [-18.63, -15.03] | dAdapt(2-4)=+10.19pp [ +6.30, +14.26] | dDrift=+65.87pp [+57.14, +73.97]
- **B1_Boundary_Ensemble5MLP (B2 ON - OFF)**: dIndep= +3.65pp [ +2.37,  +5.20] | dIrrev= -4.68pp [ -5.60,  -3.90] | dAdapt(2-4)= +7.22pp [ +3.33, +10.74] | dDrift= +4.04pp [ +0.96,  +8.19]
- **B1_Boundary_kNN (B2 ON - OFF)**: dIndep= +8.40pp [ +7.62,  +9.15] | dIrrev=-17.48pp [-18.33, -16.68] | dAdapt(2-4)= +3.33pp [ +2.04,  +4.81] | dDrift=+36.30pp [+30.37, +42.24]
- **B1_MonotonicBoundary_CLS (B2 ON - OFF)**: dIndep=+15.00pp [+13.38, +16.78] | dIrrev=-11.62pp [-12.97, -10.37] | dAdapt(2-4)=+11.67pp [ +9.26, +14.26] | dDrift=+33.91pp [+22.67, +45.89]

## 6. Explicit 2×2 Factorial Interaction CIs (`(B1_ON - B1_OFF) - (Scalar_ON - Scalar_OFF)`)
- **CLS (Full B1 vs Scalar) Interaction `(B1_ON-B1_OFF)-(Scalar_ON-Scalar_OFF)`**: Inter_Indep=+10.62pp [ +6.57, +14.65] | Inter_Irrev= -2.37pp [ -4.00,  -0.77]
- **CLS (Neutral NoGentle vs Scalar) Interaction `(B1_ON-B1_OFF)-(Scalar_ON-Scalar_OFF)`**: Inter_Indep=+13.98pp [ +9.82, +17.78] | Inter_Irrev= -7.52pp [ -9.90,  -5.25]
- **MLP (Full B1 vs Scalar) Interaction `(B1_ON-B1_OFF)-(Scalar_ON-Scalar_OFF)`**: Inter_Indep=-13.98pp [-21.00,  -6.98] | Inter_Irrev= +0.62pp [ -2.32,  +3.30]
- **MLP (Neutral NoGentle vs Scalar) Interaction `(B1_ON-B1_OFF)-(Scalar_ON-Scalar_OFF)`**: Inter_Indep= -7.72pp [-15.23,  +0.00] | Inter_Irrev= -3.58pp [ -7.78,  +0.20]
- **kNN (Full B1 vs Scalar) Interaction `(B1_ON-B1_OFF)-(Scalar_ON-Scalar_OFF)`**: Inter_Indep= +7.87pp [ +4.67, +10.95] | Inter_Irrev= -5.37pp [ -7.52,  -3.02]
