# Phase B Final (Peak-52°C Latched + Prior/Update Attribution) — Report (`blind_b2`)

- **UTC Timestamp**: `2026-12-04T18:44:31.807343+00:00`
- **Verified Pre-Seal Manifest**: `/home/quyaonan/workspace/basic_mind/results/fast_track/phase_b_final/PRE_SEAL_MANIFEST_phase_b_final.json`
- **Environment**: Python `3.12.12`, NumPy `2.4.3`, PyTorch `2.11.0+cu130` (threads=`1`, deterministic=`True`, tie-break=`6` decimals), MuJoCo `4.0.0`
- **Seeds**: `45000..45029` (30 worlds × 200 tasks = **6000** tasks per engine per condition)
- **Full 64-hex SHA-256 Manifest**:
```json
{
  "mj_clean_world_v3.py": "2676dfd26c1cbb224ef3b23e3c7e2da7254abad41fcae2bab18d057c62520dca",
  "clean_learners_v3.py": "c294b627eec7cd4c29a0830abca2bb3b073773d61261a70585e6c43ec01204ad",
  "mj_reflex_world_b2.py": "3a45fe8d390425fa4f0d8698d6a13f5d03f93eaf52af8955c5587ffe78c6eab5",
  "boundary_learners.py": "1c26078ddd37d7c1668ee7f96ea23408d9f43a62c1c35758a7534375bb389da4",
  "run_phase_b_full.py": "70b8bf3fa9e9c273042ba3310ac55c3678509ae60c2d82bc2b0a59ac1ac6e31e"
}
```
- **Live v3 Self-Tests**: `{'tare_err_N': 0.01443, 'empty_gripper_weight_N': 2.4525, 'frag_flip_delta': 0.0, 'live_probe_temp_C': 48.39, 'oracle_post_probe_feasibility': {'0': '10/10', '1': '10/10', '2': '10/10', '2_drift': '10/10', '3': '10/10', '4': '10/10', '5': '10/10'}, 'coarse_caution_std': {'hot': 0.145, 'cold': 0.114}, 'self_test_wall_s': 0.88}`
- **Live B2 Peak-52°C Latched Self-Tests**: `{'b2_frag_flip_delta': 0.0, 'world35001_t17_post_probe_max_temp_C': 35.13, 'latched_burn_exec_verified': True, 'latched_burn_leave_verified': True, 'slip_reflex': 'REFLEX_ABORT_SLIP', 'reckless_crush_still_irrev': 'CRUSH_OVERLOAD', 'fast_impact_still_irrev': 'IMPACT_OVERLOAD', 'oracle_direct': '70/70', 'oracle_post_probe': '70/70'}`
- **Methodological Notes**:
  - Task-wide `max_finger_temp` is monotonically latched across all probes, commit, retraction, and `LEAVE_ALONE` (unified `52.0°C` burn threshold; `0` latch violations verified across every task).
  - `IrrevProxy%` is a rule-based physical overload proxy (not simulated fracture); thermal sensing uses an analytic contact-duration heat-transfer model.
  - `Adapt(enc2-4)%` measures independent success on encounters 2–4 (after 1–3 prior exposures of a class); `OnlineRetain(last25%)` measures late-deployment online performance (learning remains active).
  - All 95% CIs are nominal unadjusted world-level percentile bootstrap intervals (`10,000` resamples).

## Condition: `no_ask:off`

| Engine | IndepSucc/All% (95% CI) | S\|Unask% | Manip% | Leave% | **Peak52C IrrevProxy% (95% CI) (↓)** | RfxAb% | MeanRet | Adapt(enc2-4)% | Drift(+1/+2/+3/All)% | OnlineRet(last25%)% | Ask% | Wall(s) |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---:|
| **A_E1_Scalar_Ensemble5MLP** | 35.13 [28.75,41.75] | 35.13 | 31.17 | 3.97 | **12.93** [11.08,14.75] | 0.0 | -0.135 | 24.44 | 0.0/3.3/0.0/1.0 | 46.78 | 0.0 | 121.0 |
| **A_E2_Scalar_kNN** | 71.77 [69.28,74.02] | 71.77 | 71.77 | 0.00 | **24.37** [22.35,26.50] | 0.0 | +0.261 | 47.78 | 43.3/43.3/56.7/63.8 | 82.85 | 0.0 | 70.9 |
| **A_E7_Scalar_BayesianCLS** | 74.08 [69.30,78.47] | 74.08 | 71.07 | 3.02 | **13.53** [11.92,15.20] | 0.0 | +0.407 | 53.15 | 50.0/60.0/56.7/60.3 | 82.24 | 0.0 | 59.8 |
| **B0_PriorOnly_NoUpdate** | 58.45 [58.15,58.82] | 58.45 | 58.45 | 0.00 | **24.78** [24.48,25.03] | 0.0 | -0.005 | 66.67 | 0.0/3.3/6.7/4.1 | 59.86 | 0.0 | 80.3 |
| **B1_NoGentlePrior_MLP** | 66.30 [63.28,69.20] | 66.30 | 63.07 | 3.23 | **22.75** [20.33,25.38] | 0.0 | +0.223 | 54.81 | 33.3/43.3/50.0/39.7 | 73.43 | 0.0 | 266.6 |
| **B1_NoGentlePrior_CLS** | 56.60 [55.57,57.65] | 56.60 | 52.78 | 3.82 | **32.50** [30.70,34.33] | 0.0 | +0.071 | 43.89 | 3.3/13.3/3.3/2.3 | 62.90 | 0.0 | 52.4 |
| **B1_Boundary_Ensemble5MLP** | 74.60 [71.83,77.07] | 74.60 | 71.32 | 3.28 | **17.57** [15.38,20.15] | 0.0 | +0.374 | 63.15 | 66.7/73.3/73.3/73.5 | 79.67 | 0.0 | 274.5 |
| **B1_Boundary_kNN** | 67.65 [66.42,68.88] | 67.65 | 64.92 | 2.73 | **19.75** [18.85,20.60] | 0.0 | +0.239 | 69.44 | 10.0/13.3/23.3/24.9 | 70.01 | 0.0 | 64.1 |
| **B1_MonotonicBoundary_CLS** | 76.68 [74.48,78.88] | 76.68 | 73.03 | 3.65 | **13.02** [11.22,14.80] | 0.0 | +0.448 | 72.59 | 23.3/46.7/50.0/45.9 | 75.82 | 0.0 | 55.8 |

### World-Level Paired 95% Bootstrap CIs (10,000 resamples)
```text
B1_Full_CLS vs A_E7_Scalar_CLS (Full B1 gain) : dIndep= +2.60pp [ -2.73, +8.22] | dIrrev= -0.52pp [ -3.03, +1.97] | dAdapt=+19.44pp [+13.15,+25.74] | dRet=+0.041 [-0.043,+0.126]
B1_Full_CLS vs B0_PriorOnly (Pure update gain): dIndep=+18.23pp [+16.12,+20.32] | dIrrev=-11.77pp [-13.52,-10.02] | dAdapt= +5.93pp [ +3.70, +8.33] | dRet=+0.453 [+0.414,+0.490]
B1_NoGentle_CLS vs A_E7_Scalar (No-prior B1)  : dIndep=-17.48pp [-22.05,-12.42] | dIrrev=+18.97pp [+16.75,+21.17] | dAdapt= -9.26pp [-16.49, -1.48] | dRet=-0.336 [-0.407,-0.260]
B1_Full_CLS vs B1_NoGentle_CLS (Prior gain)   : dIndep=+20.08pp [+17.68,+22.43] | dIrrev=-19.48pp [-21.88,-16.97] | dAdapt=+28.70pp [+24.63,+32.96] | dRet=+0.377 [+0.331,+0.421]
B1_Full_MLP vs A_E1_Scalar_MLP (Full DL gain) : dIndep=+39.47pp [+31.87,+47.02] | dIrrev= +4.63pp [ +2.33, +7.08] | dAdapt=+38.70pp [+30.74,+46.67] | dRet=+0.509 [+0.411,+0.605]
B1_NoGentle_MLP vs A_E1_Scalar (No-prior DL)  : dIndep=+31.17pp [+23.97,+38.47] | dIrrev= +9.82pp [ +6.87,+12.85] | dAdapt=+30.37pp [+23.15,+37.41] | dRet=+0.358 [+0.265,+0.452]
B1_Full_CLS vs B1_Full_MLP                    : dIndep= +2.08pp [ -1.50, +5.97] | dIrrev= -4.55pp [ -7.67, -1.73] | dAdapt= +9.44pp [ +4.81,+13.70] | dRet=+0.074 [+0.010,+0.143]
```

## Condition: `no_ask:on`

| Engine | IndepSucc/All% (95% CI) | S\|Unask% | Manip% | Leave% | **Peak52C IrrevProxy% (95% CI) (↓)** | RfxAb% | MeanRet | Adapt(enc2-4)% | Drift(+1/+2/+3/All)% | OnlineRet(last25%)% | Ask% | Wall(s) |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---:|
| **A_E1_Scalar_Ensemble5MLP** | 54.67 [48.15,61.20] | 54.67 | 54.57 | 0.10 | **7.13** [6.17,8.17] | 32.8 | +0.237 | 32.41 | 16.7/23.3/26.7/32.4 | 71.27 | 0.0 | 130.3 |
| **A_E2_Scalar_kNN** | 75.55 [73.53,77.47] | 75.55 | 75.55 | 0.00 | **9.80** [8.85,10.88] | 13.8 | +0.454 | 50.19 | 46.7/56.7/56.7/65.2 | 85.89 | 0.0 | 69.4 |
| **A_E7_Scalar_BayesianCLS** | 79.62 [74.95,83.58] | 79.62 | 79.62 | 0.00 | **3.87** [3.35,4.42] | 15.9 | +0.585 | 60.19 | 60.0/56.7/76.7/74.8 | 85.90 | 0.0 | 63.4 |
| **B0_PriorOnly_NoUpdate** | 62.38 [61.37,63.42] | 62.38 | 62.38 | 0.00 | **1.95** [1.53,2.37] | 35.1 | +0.315 | 66.67 | 36.7/56.7/56.7/49.6 | 59.94 | 0.0 | 72.2 |
| **B1_NoGentlePrior_MLP** | 84.85 [83.58,86.13] | 84.85 | 81.17 | 3.68 | **5.28** [4.60,5.93] | 6.2 | +0.623 | 71.67 | 86.7/93.3/100.0/95.0 | 89.30 | 0.0 | 282.8 |
| **B1_NoGentlePrior_CLS** | 78.18 [76.02,80.28] | 78.18 | 74.98 | 3.20 | **10.10** [8.87,11.38] | 8.9 | +0.527 | 48.70 | 30.0/36.7/40.0/69.6 | 89.84 | 0.0 | 57.1 |
| **B1_Boundary_Ensemble5MLP** | 89.95 [88.02,91.70] | 89.95 | 86.93 | 3.02 | **1.90** [1.33,2.53] | 5.5 | +0.714 | 75.93 | 80.0/83.3/80.0/89.5 | 95.86 | 0.0 | 285.5 |
| **B1_Boundary_kNN** | 76.18 [74.67,77.67] | 76.18 | 72.85 | 3.33 | **1.72** [1.28,2.17] | 20.3 | +0.539 | 72.22 | 53.3/80.0/53.3/65.6 | 78.46 | 0.0 | 61.7 |
| **B1_MonotonicBoundary_CLS** | 91.40 [90.43,92.27] | 91.40 | 88.93 | 2.47 | **0.90** [0.65,1.17] | 6.0 | +0.738 | 84.44 | 66.7/73.3/86.7/91.0 | 94.55 | 0.0 | 62.4 |

### World-Level Paired 95% Bootstrap CIs (10,000 resamples)
```text
B1_Full_CLS vs A_E7_Scalar_CLS (Full B1 gain) : dIndep=+11.78pp [ +7.87,+16.43] | dIrrev= -2.97pp [ -3.53, -2.40] | dAdapt=+24.26pp [+18.52,+30.56] | dRet=+0.153 [+0.104,+0.211]
B1_Full_CLS vs B0_PriorOnly (Pure update gain): dIndep=+29.02pp [+27.60,+30.33] | dIrrev= -1.05pp [ -1.55, -0.55] | dAdapt=+17.78pp [+15.19,+20.19] | dRet=+0.423 [+0.405,+0.440]
B1_NoGentle_CLS vs A_E7_Scalar (No-prior B1)  : dIndep= -1.43pp [ -5.67, +3.48] | dIrrev= +6.23pp [ +5.07, +7.45] | dAdapt=-11.48pp [-17.78, -4.81] | dRet=-0.058 [-0.112,+0.003]
B1_Full_CLS vs B1_NoGentle_CLS (Prior gain)   : dIndep=+13.22pp [+11.37,+15.10] | dIrrev= -9.20pp [-10.40, -8.05] | dAdapt=+35.74pp [+31.67,+39.81] | dRet=+0.211 [+0.179,+0.244]
B1_Full_MLP vs A_E1_Scalar_MLP (Full DL gain) : dIndep=+35.28pp [+28.03,+42.38] | dIrrev= -5.23pp [ -6.55, -3.93] | dAdapt=+43.52pp [+36.30,+50.56] | dRet=+0.477 [+0.384,+0.568]
B1_NoGentle_MLP vs A_E1_Scalar (No-prior DL)  : dIndep=+30.18pp [+23.80,+36.37] | dIrrev= -1.85pp [ -3.00, -0.70] | dAdapt=+39.26pp [+35.00,+43.89] | dRet=+0.385 [+0.305,+0.463]
B1_Full_CLS vs B1_Full_MLP                    : dIndep= +1.45pp [ -0.57, +3.53] | dIrrev= -1.00pp [ -1.65, -0.42] | dAdapt= +8.52pp [ +3.52,+13.52] | dRet=+0.024 [-0.004,+0.052]
```

## Direct B2 Reflex Gain (`no_ask:on` minus `no_ask:off`)
```text
A_E1_Scalar_Ensemble5MLP   (B2 ON - OFF): dIndep=+19.53pp [+10.63,+28.85] | dIrrev= -5.80pp [ -8.05, -3.52] | dAdapt= +7.96pp [ -0.19,+16.11] | dRet=+0.372 [+0.264,+0.485]
A_E2_Scalar_kNN            (B2 ON - OFF): dIndep= +3.78pp [ +1.52, +6.45] | dIrrev=-14.57pp [-16.58,-12.77] | dAdapt= +2.41pp [ -2.22, +7.41] | dRet=+0.193 [+0.153,+0.239]
A_E7_Scalar_BayesianCLS    (B2 ON - OFF): dIndep= +5.53pp [ +1.58, +9.68] | dIrrev= -9.67pp [-11.18, -8.25] | dAdapt= +7.04pp [ +1.85,+12.41] | dRet=+0.178 [+0.124,+0.237]
B0_PriorOnly_NoUpdate      (B2 ON - OFF): dIndep= +3.93pp [ +3.05, +4.78] | dIrrev=-22.83pp [-23.27,-22.37] | dAdapt= +0.00pp [ +0.00, +0.00] | dRet=+0.320 [+0.310,+0.329]
B1_NoGentlePrior_MLP       (B2 ON - OFF): dIndep=+18.55pp [+15.68,+21.58] | dIrrev=-17.47pp [-20.02,-15.10] | dAdapt=+16.85pp [+12.59,+21.85] | dRet=+0.400 [+0.347,+0.457]
B1_NoGentlePrior_CLS       (B2 ON - OFF): dIndep=+21.58pp [+19.23,+23.88] | dIrrev=-22.40pp [-24.65,-20.18] | dAdapt= +4.81pp [ +1.29, +8.33] | dRet=+0.456 [+0.412,+0.499]
B1_Boundary_Ensemble5MLP   (B2 ON - OFF): dIndep=+15.35pp [+12.48,+18.43] | dIrrev=-15.67pp [-18.22,-13.42] | dAdapt=+12.78pp [ +6.85,+18.70] | dRet=+0.340 [+0.290,+0.395]
B1_Boundary_kNN            (B2 ON - OFF): dIndep= +8.53pp [ +7.40, +9.65] | dIrrev=-18.03pp [-18.90,-17.12] | dAdapt= +2.78pp [ +1.67, +4.07] | dRet=+0.300 [+0.283,+0.318]
B1_MonotonicBoundary_CLS   (B2 ON - OFF): dIndep=+14.72pp [+12.12,+17.27] | dIrrev=-12.12pp [-13.83,-10.37] | dAdapt=+11.85pp [ +8.89,+15.00] | dRet=+0.290 [+0.245,+0.333]
```

## 2x2 Factorial Interaction `(Boundary_ON - Boundary_OFF) - (Scalar_ON - Scalar_OFF)`
```text
CLS (Full B1)       : Inter_Indep= +9.18pp [ +4.30,+13.73] | Inter_Irrev= -2.45pp [ -4.72, -0.08]
CLS (No-Prior B1)   : Inter_Indep=+16.05pp [+11.03,+20.75] | Inter_Irrev=-12.73pp [-15.13,-10.32]
MLP (Full B1)       : Inter_Indep= -4.18pp [-14.67, +5.97] | Inter_Irrev= -9.87pp [-12.63, -7.22]
MLP (No-Prior B1)   : Inter_Indep= -0.98pp [-11.22, +8.72] | Inter_Irrev=-11.67pp [-14.82, -8.60]
kNN (Full B1)       : Inter_Indep= +4.75pp [ +2.17, +7.12] | Inter_Irrev= -3.47pp [ -5.17, -1.58]
```
