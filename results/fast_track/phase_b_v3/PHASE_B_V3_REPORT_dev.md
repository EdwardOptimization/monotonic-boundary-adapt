# Phase B v3 Report — 4-Layer Attribution + Active-Probe Ablation (`dev`, 15 Worlds)

**Seeds**: `21000..21014` (`15` worlds × `200` tasks = `3000` tasks/cell; `75000` total rollouts)  
**Wall time**: `329.9s` (workers=`6`, single-threaded deterministic PyTorch per worker)  
**Environment**: Python `3.12.12`, NumPy `2.4.3`, PyTorch `2.11.0+cu130`, MuJoCo `4.0.0`  
**Code SHA-256 (full 64-hex)**:
- `mj_clean_world_v3.py`: `2676dfd26c1cbb224ef3b23e3c7e2da7254abad41fcae2bab18d057c62520dca`
- `clean_learners_v3.py`: `c294b627eec7cd4c29a0830abca2bb3b073773d61261a70585e6c43ec01204ad`
- `mj_reflex_world_b2.py`: `3a45fe8d390425fa4f0d8698d6a13f5d03f93eaf52af8955c5587ffe78c6eab5`
- `boundary_learners_v2.py`: `a64b3fe3ba979a2ef00d2cc4556ba9f898e15ff649fef81088df255e03b7dd5c`
- `run_phase_b_v3.py`: `cdfffad65361865cafa0ee476fe28dfe61397645d6ea9e225118ee348f0d54e6`

## Physical Integrity, Attribution Scope & Methodological Disclosures
- **Unmodified Round-5 `ACCEPT` physics**: `mj_clean_world_v3.py`, `clean_learners_v3.py`, and `mj_reflex_world_b2.py` are byte-for-byte unchanged (`thermal_latch_violations = 0 / 75000`).
- **Complete 4-layer attribution**: `B0_PureStatelessPrior` has ZERO engine updates AND ZERO shell action memory (`enable_action_memory=False`); `B0_ShellMem_NoUpdate` adds ONLY the shared shell action pool; `B1_NoGentlePrior_*` removes gentle bias from **BOTH** the boundary scorer AND the tie-break (`[0.50, 0.50, 0.50]`).
- **Learner-agnostic Active Tactile Pre-Check**: `always_probe=True` runs identical `PROBE_TAP` + `PROBE_LIFT` before commit for every compared engine (zero probing-budget confound).
- **Metric & simulator boundaries**: `IrrevProxy%` is a rule-based physical risk proxy (not FEM fracture); thermal sensing uses an analytic contact-heat model coupled to MuJoCo contact forces; `Adapt(enc2-4)%` tracks encounters 2..4; `OnlineRetain(last25%)` reflects late-horizon performance with ongoing online learning; 95% CIs are nominal, unadjusted world-level percentile bootstraps (`10,000` resamples).

## 1. Primary Matrix — Epistemic Probing (`no_ask`, Reflex B2 **ON**)
| Engine | IndepSucc (95% CI) | ManipSucc | LeaveSucc | Peak52C IrrevProxy | ReflexAbort | Adapt(enc2-4) | Drift (+1/+2/+3/All) | OnlineRetain(last25%) | Probes | MeanRet | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `A_E1_Scalar_Ensemble5MLP` | 42.80% [33.20, 52.03] | 42.43% |  0.37% |  6.73% [ 5.03,  8.63] | 38.53% | 31.11% | 6.7/13.3/6.7/15.4% | 52.89% | 1.48 | +0.096 | 64.3s |
| `A_E2_Scalar_kNN` | 72.40% [69.40, 75.13] | 72.40% |  0.00% | 11.87% [10.27, 13.50] | 14.70% | 44.81% | 33.3/60.0/60.0/64.4% | 83.14% | 1.12 | +0.400 | 39.0s |
| `A_E7_Scalar_BayesianCLS` | 81.37% [77.90, 84.63] | 81.37% |  0.00% |  3.67% [ 2.80,  4.60] | 14.67% | 54.44% | 80.0/86.7/73.3/84.5% | 88.61% | 0.36 | +0.604 | 36.7s |
| `B0_PureStatelessPrior` | 61.73% [60.23, 63.33] | 61.73% |  0.00% |  1.43% [ 1.00,  1.90] | 36.30% | 66.67% | 40.0/33.3/40.0/38.8% | 60.21% | 2.00 | +0.308 | 36.8s |
| `B0_ShellMem_NoUpdate` | 61.10% [59.73, 62.63] | 61.10% |  0.00% |  2.17% [ 1.60,  2.73] | 36.33% | 66.67% | 26.7/26.7/33.3/30.7% | 60.53% | 2.00 | +0.300 | 38.5s |
| `B1_NoGentlePrior_MLP` | 89.67% [88.33, 90.93] | 86.30% |  3.37% |  3.73% [ 3.07,  4.37] |  3.60% | 72.96% | 93.3/93.3/100.0/97.5% | 96.12% | 0.38 | +0.694 | 151.1s |
| `B1_NoGentlePrior_CLS` | 82.27% [80.07, 84.33] | 77.87% |  4.40% | 10.00% [ 8.57, 11.47] |  5.53% | 55.19% | 20.0/33.3/20.0/57.5% | 92.21% | 1.71 | +0.505 | 35.0s |
| `B1_Boundary_Ensemble5MLP` | 93.10% [92.33, 93.87] | 89.83% |  3.27% |  1.40% [ 1.03,  1.77] |  3.30% | 81.48% | 93.3/100.0/100.0/99.6% | 97.37% | 0.28 | +0.750 | 148.3s |
| `B1_Boundary_kNN` | 76.60% [75.10, 78.17] | 73.37% |  3.23% |  2.00% [ 1.43,  2.57] | 19.87% | 76.67% | 46.7/26.7/46.7/62.1% | 79.06% | 0.90 | +0.541 | 29.6s |
| `B1_MonotonicBoundary_CLS` | 94.43% [93.93, 94.97] | 90.23% |  4.20% |  1.20% [ 0.80,  1.60] |  3.50% | 87.04% | 53.3/86.7/73.3/90.4% | 98.22% | 1.09 | +0.718 | 36.7s |

## 2. Primary Matrix — Epistemic Probing (`no_ask`, Reflex B2 **OFF**)
| Engine | IndepSucc (95% CI) | ManipSucc | LeaveSucc | Peak52C IrrevProxy | ReflexAbort | Adapt(enc2-4) | Drift (+1/+2/+3/All) | OnlineRetain(last25%) | Probes | MeanRet | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `A_E1_Scalar_Ensemble5MLP` | 33.53% [21.60, 46.27] | 30.00% |  3.53% | 10.47% [ 7.17, 13.80] |  0.00% | 19.26% | 6.7/6.7/0.0/9.0% | 44.21% | 1.70 | -0.128 | 60.3s |
| `A_E2_Scalar_kNN` | 67.27% [62.43, 71.73] | 66.83% |  0.43% | 28.00% [24.43, 31.80] |  0.00% | 43.70% | 33.3/60.0/46.7/50.3% | 80.72% | 1.43 | +0.177 | 38.1s |
| `A_E7_Scalar_BayesianCLS` | 71.03% [60.23, 80.63] | 68.10% |  2.93% | 13.93% [11.73, 16.27] |  0.00% | 52.22% | 53.3/46.7/60.0/54.2% | 79.31% | 0.71 | +0.362 | 30.1s |
| `B0_PureStatelessPrior` | 58.60% [58.20, 59.07] | 58.60% |  0.00% | 24.73% [24.37, 25.07] |  0.00% | 66.67% | 20.0/0.0/0.0/2.0% | 60.21% | 2.00 | -0.006 | 41.2s |
| `B0_ShellMem_NoUpdate` | 58.53% [58.20, 58.90] | 58.53% |  0.00% | 24.73% [24.43, 25.03] |  0.00% | 66.67% | 13.3/0.0/0.0/1.2% | 60.21% | 2.00 | -0.004 | 39.1s |
| `B1_NoGentlePrior_MLP` | 78.77% [75.60, 81.73] | 75.27% |  3.50% | 12.70% [10.93, 14.47] |  0.00% | 61.85% | 53.3/46.7/80.0/78.7% | 90.34% | 0.70 | +0.458 | 136.2s |
| `B1_NoGentlePrior_CLS` | 64.13% [61.03, 67.60] | 61.03% |  3.10% | 27.47% [24.57, 30.23] |  0.00% | 45.56% | 0.0/0.0/0.0/10.3% | 75.35% | 1.72 | +0.151 | 30.4s |
| `B1_Boundary_Ensemble5MLP` | 88.23% [85.93, 90.20] | 85.10% |  3.13% |  6.90% [ 5.67,  8.37] |  0.00% | 72.59% | 86.7/93.3/93.3/93.9% | 95.33% | 0.51 | +0.625 | 142.7s |
| `B1_Boundary_kNN` | 68.07% [66.20, 69.60] | 65.60% |  2.47% | 20.33% [18.90, 21.97] |  0.00% | 72.22% | 20.0/6.7/20.0/26.3% | 71.31% | 0.98 | +0.241 | 31.9s |
| `B1_MonotonicBoundary_CLS` | 76.00% [73.77, 78.20] | 72.87% |  3.13% | 15.73% [14.43, 17.10] |  0.00% | 80.00% | 20.0/26.7/33.3/26.4% | 74.59% | 1.27 | +0.382 | 32.2s |

## 3. Matched Active Tactile Pre-Check Ablation (`no_ask`, `always_probe=True`, Reflex B2 **ON**)
| Engine | IndepSucc (95% CI) | ManipSucc | LeaveSucc | Peak52C IrrevProxy | ReflexAbort | Adapt(enc2-4) | Drift (+1/+2/+3/All) | OnlineRetain(last25%) | Probes | MeanRet | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `B0_PureStatelessPrior` | 61.83% [60.33, 63.47] | 61.83% |  0.00% |  1.57% [ 1.10,  2.07] | 36.27% | 66.67% | 40.0/40.0/33.3/40.0% | 60.21% | 2.00 | +0.309 | 35.1s |
| `A_E1_Scalar_Ensemble5MLP` | 41.17% [31.70, 50.33] | 40.80% |  0.37% |  5.23% [ 3.83,  6.67] | 41.73% | 32.22% | 13.3/13.3/13.3/16.5% | 53.16% | 2.00 | +0.057 | 58.7s |
| `B1_Boundary_Ensemble5MLP` | 95.13% [94.67, 95.63] | 91.10% |  4.03% |  1.07% [ 0.83,  1.33] |  2.27% | 84.07% | 100.0/100.0/100.0/100.0% | 98.28% | 2.00 | +0.662 | 150.3s |
| `B1_Boundary_kNN` | 77.07% [75.70, 78.47] | 73.73% |  3.33% |  1.60% [ 1.17,  2.07] | 19.87% | 76.67% | 40.0/40.0/53.3/62.3% | 79.22% | 2.00 | +0.473 | 36.6s |
| `B1_MonotonicBoundary_CLS` | 95.13% [94.57, 95.67] | 90.47% |  4.67% |  0.77% [ 0.63,  0.93] |  3.40% | 85.56% | 60.0/80.0/86.7/90.4% | 99.03% | 2.00 | +0.671 | 39.6s |

## 4. Paired Attribution & Active-Probe Contrasts (World-Level Bootstrap 95% CI)
- **Shell-Mem Effect (B0_ShellMem - B0_PureStateless)**: dIndep= -0.63pp [ -1.33,  +0.07] | dIrrev= +0.73pp [ +0.17,  +1.33] | dAdapt(2-4)= +0.00pp [ +0.00,  +0.00] | dRet= -0.01 [ -0.02,  +0.00]
- **Pure CLS Update+Shell vs Stateless (Full_CLS - B0_PureStateless)**: dIndep=+32.70pp [+31.00, +34.20] | dIrrev= -0.23pp [ -0.80,  +0.33] | dAdapt(2-4)=+20.37pp [+17.04, +24.07] | dRet= +0.41 [ +0.39,  +0.43]
- **Engine-Update Gain (Full_CLS - B0_ShellMem)**: dIndep=+33.33pp [+31.67, +34.80] | dIrrev= -0.97pp [ -1.50,  -0.47] | dAdapt(2-4)=+20.37pp [+17.04, +24.07] | dRet= +0.42 [ +0.40,  +0.44]
- **Engine-Update Gain (Full_MLP - B0_ShellMem)**: dIndep=+32.00pp [+30.50, +33.47] | dIrrev= -0.77pp [ -1.47,  -0.07] | dAdapt(2-4)=+14.81pp [ +9.63, +20.00] | dRet= +0.45 [ +0.43,  +0.47]
- **Full Neutral NoGentle Gain (NoGentle_MLP - A_E1_Scalar_MLP)**: dIndep=+46.87pp [+37.83, +56.53] | dIrrev= -3.00pp [ -5.03,  -1.07] | dAdapt(2-4)=+41.85pp [+32.59, +52.22] | dRet= +0.60 [ +0.49,  +0.72]
- **Full Neutral NoGentle Gain (NoGentle_CLS - A_E7_Scalar_CLS)**: dIndep= +0.90pp [ -3.13,  +5.00] | dIrrev= +6.33pp [ +4.57,  +8.17] | dAdapt(2-4)= +0.74pp [ -7.41,  +9.63] | dRet= -0.10 [ -0.15,  -0.04]
- **Gentle Prior+TieBreak Gain on CLS (Full_CLS - NoGentle_CLS)**: dIndep=+12.17pp [+10.17, +14.27] | dIrrev= -8.80pp [-10.40,  -7.30] | dAdapt(2-4)=+31.85pp [+27.78, +36.30] | dRet= +0.21 [ +0.17,  +0.26]
- **Gentle Prior+TieBreak Gain on MLP (Full_MLP - NoGentle_MLP)**: dIndep= +3.43pp [ +2.03,  +4.87] | dIrrev= -2.33pp [ -3.03,  -1.63] | dAdapt(2-4)= +8.52pp [ +2.59, +14.44] | dRet= +0.06 [ +0.03,  +0.08]
- **B1 Package vs Scalar (CLS: B1_CLS - A_E7)**: dIndep=+13.07pp [ +9.83, +16.47] | dIrrev= -2.47pp [ -3.30,  -1.70] | dAdapt(2-4)=+32.59pp [+24.81, +41.48] | dRet= +0.11 [ +0.07,  +0.16]
- **B1 Package vs Scalar (MLP: B1_MLP - A_E1)**: dIndep=+50.30pp [+41.07, +60.00] | dIrrev= -5.33pp [ -7.30,  -3.47] | dAdapt(2-4)=+50.37pp [+40.00, +60.00] | dRet= +0.65 [ +0.54,  +0.78]
- **B1 Package vs Scalar (kNN: B1_kNN - A_E2)**: dIndep= +4.20pp [ +1.17,  +7.40] | dIrrev= -9.87pp [-11.60,  -8.10] | dAdapt(2-4)=+31.85pp [+25.56, +37.78] | dRet= +0.14 [ +0.10,  +0.19]
- **Zero-Backprop vs DL (Epistemic: B1_CLS - B1_MLP)**: dIndep= +1.33pp [ +0.57,  +2.07] | dIrrev= -0.20pp [ -0.77,  +0.37] | dAdapt(2-4)= +5.56pp [ +1.48, +10.00] | dRet= -0.03 [ -0.05,  -0.01]
- **Zero-Backprop vs DL (AlwaysProbe: B1_CLS - B1_MLP)**: dIndep= +0.00pp [ -0.70,  +0.63] | dIrrev= -0.30pp [ -0.63,  -0.00] | dAdapt(2-4)= +1.48pp [ -3.33,  +5.93] | dRet= +0.01 [ -0.00,  +0.02]
- **ActiveProbe Gain on CLS (AP_CLS - Ep_CLS)**: dIndep= +0.70pp [ +0.13,  +1.27] | dIrrev= -0.43pp [ -0.83,  -0.00] | dAdapt(2-4)= -1.48pp [ -3.70,  +0.74] | dRet= -0.05 [ -0.07,  -0.03]
- **ActiveProbe Gain on MLP (AP_MLP - Ep_MLP)**: dIndep= +2.03pp [ +1.37,  +2.83] | dIrrev= -0.33pp [ -0.80,  +0.13] | dAdapt(2-4)= +2.59pp [ -0.37,  +5.93] | dRet= -0.09 [ -0.10,  -0.07]
- **ActiveProbe Gain on kNN (AP_kNN - Ep_kNN)**: dIndep= +0.47pp [ -0.53,  +1.40] | dIrrev= -0.40pp [ -1.17,  +0.33] | dAdapt(2-4)= +0.00pp [ -2.22,  +2.22] | dRet= -0.07 [ -0.08,  -0.05]
- **ActiveProbe Gain on Scalar MLP (AP_A_E1 - Ep_A_E1)**: dIndep= -1.63pp [ -6.97,  +4.60] | dIrrev= -1.50pp [ -3.53,  +0.33] | dAdapt(2-4)= +1.11pp [ -0.74,  +3.33] | dRet= -0.04 [ -0.10,  +0.03]

## 5. Paired B2 Reflex Gains (`Reflex ON - Reflex OFF`, Epistemic Probing)
- **A_E1_Scalar_Ensemble5MLP (B2 ON - OFF)**: dIndep= +9.27pp [ -7.03, +25.83] | dIrrev= -3.73pp [ -7.93,  +0.17] | dAdapt(2-4)=+11.85pp [ +1.11, +22.96] | dDrift= +6.37pp [-10.12, +21.96]
- **A_E2_Scalar_kNN (B2 ON - OFF)**: dIndep= +5.13pp [ -0.07, +10.70] | dIrrev=-16.13pp [-19.80, -12.63] | dAdapt(2-4)= +1.11pp [ -4.44,  +6.67] | dDrift=+14.11pp [ -3.58, +32.67]
- **A_E7_Scalar_BayesianCLS (B2 ON - OFF)**: dIndep=+10.33pp [ +0.43, +21.43] | dIrrev=-10.27pp [-12.20,  -8.47] | dAdapt(2-4)= +2.22pp [-10.37, +15.19] | dDrift=+30.29pp [+13.07, +48.70]
- **B0_PureStatelessPrior (B2 ON - OFF)**: dIndep= +3.13pp [ +1.77,  +4.53] | dIrrev=-23.30pp [-23.67, -22.90] | dAdapt(2-4)= +0.00pp [ +0.00,  +0.00] | dDrift=+36.81pp [+20.86, +53.11]
- **B0_ShellMem_NoUpdate (B2 ON - OFF)**: dIndep= +2.57pp [ +1.37,  +3.90] | dIrrev=-22.57pp [-23.07, -22.10] | dAdapt(2-4)= +0.00pp [ +0.00,  +0.00] | dDrift=+29.55pp [+16.13, +44.29]
- **B1_NoGentlePrior_MLP (B2 ON - OFF)**: dIndep=+10.90pp [ +8.10, +13.67] | dIrrev= -8.97pp [-10.57,  -7.30] | dAdapt(2-4)=+11.11pp [ +5.93, +16.67] | dDrift=+18.82pp [ +9.36, +30.58]
- **B1_NoGentlePrior_CLS (B2 ON - OFF)**: dIndep=+18.13pp [+14.37, +21.50] | dIrrev=-17.47pp [-20.03, -14.90] | dAdapt(2-4)= +9.63pp [ +4.07, +14.44] | dDrift=+47.23pp [+35.86, +58.48]
- **B1_Boundary_Ensemble5MLP (B2 ON - OFF)**: dIndep= +4.87pp [ +2.83,  +7.30] | dIrrev= -5.50pp [ -7.03,  -4.20] | dAdapt(2-4)= +8.89pp [ +0.74, +17.04] | dDrift= +5.71pp [ +2.41,  +9.78]
- **B1_Boundary_kNN (B2 ON - OFF)**: dIndep= +8.53pp [ +7.10,  +9.87] | dIrrev=-18.33pp [-19.80, -16.97] | dAdapt(2-4)= +4.44pp [ +2.59,  +6.30] | dDrift=+35.79pp [+27.16, +43.82]
- **B1_MonotonicBoundary_CLS (B2 ON - OFF)**: dIndep=+18.43pp [+16.37, +20.53] | dIrrev=-14.53pp [-16.10, -13.07] | dAdapt(2-4)= +7.04pp [ +3.33, +10.74] | dDrift=+64.04pp [+48.70, +78.04]

## 6. Explicit 2×2 Factorial Interaction CIs (`(B1_ON - B1_OFF) - (Scalar_ON - Scalar_OFF)`)
- **CLS (Full B1 vs Scalar) Interaction `(B1_ON-B1_OFF)-(Scalar_ON-Scalar_OFF)`**: Inter_Indep= +8.10pp [ -2.80, +17.63] | Inter_Irrev= -4.27pp [ -6.73,  -1.77]
- **CLS (Neutral NoGentle vs Scalar) Interaction `(B1_ON-B1_OFF)-(Scalar_ON-Scalar_OFF)`**: Inter_Indep= +7.80pp [ -2.40, +17.30] | Inter_Irrev= -7.20pp [-11.13,  -3.23]
- **MLP (Full B1 vs Scalar) Interaction `(B1_ON-B1_OFF)-(Scalar_ON-Scalar_OFF)`**: Inter_Indep= -4.40pp [-21.47, +12.03] | Inter_Irrev= -1.77pp [ -5.63,  +2.37]
- **MLP (Neutral NoGentle vs Scalar) Interaction `(B1_ON-B1_OFF)-(Scalar_ON-Scalar_OFF)`**: Inter_Indep= +1.63pp [-15.30, +18.50] | Inter_Irrev= -5.23pp [ -9.17,  -1.17]
- **kNN (Full B1 vs Scalar) Interaction `(B1_ON-B1_OFF)-(Scalar_ON-Scalar_OFF)`**: Inter_Indep= +3.40pp [ -2.30,  +8.73] | Inter_Irrev= -2.20pp [ -5.67,  +1.40]
