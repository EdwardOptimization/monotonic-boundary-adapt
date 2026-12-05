# Round-5 Independent Audit Synthesis (Codex + Kimi) — Phase B Final (`blind_b2`)

**Date**: 2026-12-05  
**Audited Scope**: Phase B Final 3-item polish (`mj_reflex_world_b2.py`, `boundary_learners.py`, `run_phase_b_full.py`) + sealed 30-world `blind_b2` (`45000..45029`, 108,000 continuous MuJoCo rollouts)  
**Reviewers**:
- Codex (`gpt-5.4`, read-only via Paseo agent `09d8b50c-3145-4c83-8f7f-1fef2c44e52f`): [codex_review_round5.md](file:///home/quyaonan/workspace/basic_mind/results/fast_track/reviews/codex_review_round5.md)
- Kimi (`kimi-code`, read-only via Paseo agent `e0d7e229-2b82-4258-8d40-a269a1dd4d6b`): [kimi_review_round5.md](file:///home/quyaonan/workspace/basic_mind/results/fast_track/reviews/kimi_review_round5.md)

---

## 1. Unanimous Verdict Across Both Independent Reviewers

| Audit Dimension | Codex Round-5 | Kimi Round-5 | Consensus |
|---|---|---|---|
| **(a) Physical & thermal-latch integrity within this simulator** | **ACCEPT** | **ACCEPT** | **ACCEPT (Resolved)** |
| **(b) Attribution rigor, pre-seal verification, reproducibility & statistics** | **ACCEPT WITH CAVEATS** | **ACCEPT WITH CAVEATS** | **ACCEPT WITH CAVEATS** |
| **(c) `blind_b2` as an honest benchmark & paper foundation** | **ACCEPT WITH CAVEATS** | **ACCEPT WITH CAVEATS** | **ACCEPT WITH CAVEATS** |
| **REJECT-level defects remaining** | **0** | **0** | **0 (Clean foundation)** |

---

## 2. Independent Verification Summary

1. **Defect #1 (Thermal latch & probe reflex) — UNCONDITIONALLY RESOLVED**:
   - Original Round-4 bug (`world 35001, task 17`) verified fixed by both reviewers: probe lift peaks at `35.128°C` under reflex ON (`REFLEX_ABORT_THERMAL`, non-irreversible) and `53.156°C` under reflex OFF (`PROBE_OVERLOAD`, irreversible).
   - Forced `52.05°C` burn followed by retraction cooling (`51.173°C`) or `LEAVE_ALONE` cooling (`49.739°C` / `51.0°C`) remains latched as irreversible `BURN_OVERHEAT`.
   - Zero counterfactual `frag`-flip leakage verified across **1,920 paired scenarios** across all 30 blind seeds (Codex) and **32 tasks / 96 steps** (Kimi), max delta = **`0.0`** across all observations, telemetry, raw sensors, `qpos/qvel/qacc`, actuator forces, and temperatures.
   - Zero thermal monotonicity violations across **1,475,286 thermal updates** (Codex) and **0/108,000** latch violations across all 18 saved `blind_b2` records.

2. **Defect #3 (Seal verification, arithmetic, deterministic replay) — RESOLVED ON CLI PATH**:
   - All **5/5** full 64-hex SHA-256 hashes match across disk, manifest, JSON, dev report, and blind report.
   - Under `python3 -O`, all negative test cases (empty manifest, partial/extra keys, wrong split/seeds, bad/uppercase hex, tampered hashes) raise `RuntimeError`.
   - Both reviewers independently recomputed **126/126** world-level CIs, **56/56** paired comparisons, **36/36** B2 ON–OFF gains, and **10/10** interaction intervals with **max error = `0.0`**.
   - Both reviewers independently replayed seed **`45000`** across all **18** engine×condition cells and reproduced **126/126** saved per-world metrics **identically**.

3. **Defect #2 (Attribution controls) — RESOLVED AT ENGINE/SCORER LEVEL WITH SCOPE CAVEATS**:
   - `B0_PriorOnly_NoUpdate.update()` verified as a genuine no-op (state and predictions unchanged after 20–100 synthetic updates).
   - `NoGentlePrior` verified to remove the continuous gentle scoring target (`g_target=0.19`, `+0.17` stepping, low-speed target, 4-finger scorer preference).

---

## 3. Required Qualifications & Honest Caveats for Any Paper or Release

Both reviewers converged on the exact same set of qualifications that **must** be stated explicitly in any write-up:

1. **Attribution Control Scope (Exact Wording Required)**:
   - **`B0_PriorOnly_NoUpdate`** isolates **zero engine/boundary updates**, NOT a strictly stateless/memoryless controller: the shared `_StructuredPolicyShell` still records successful actions (`self.good_actions`) into later candidate pools. Because this shell is shared identically across all engines, differential engine comparisons remain controlled, but contrasts vs `B0` must be described as *engine-update package gain*, not *zero-memory gain*.
   - **`B1_NoGentlePrior_*`** removes the gentle prior from the **boundary scorer**, while retaining the shared 6-decimal tie-break preference `[0.20, 0.08, 1]` on exact ties.
   - **Substantive finding**: No-prior CLS does **not** beat scalar CLS (`-1.43pp [-5.67, +3.48]` IndepSucc; `+6.23pp` Irrev), whereas Full CLS beats `B0` by `+29.02pp` and No-prior CLS by `+13.22pp` (`-9.20pp` Irrev), and No-prior MLP beats scalar MLP by `+30.18pp`. Thus CLS's advantage is specifically the **asymmetric safe-exploration prior + directional boundary contraction package**, not directional bounds in isolation.
   - **Family-specific 2×2 interaction**: Positive IndepSucc interaction holds for **CLS (`+9.18pp [+4.30, +13.73]`)** and **kNN (`+4.75pp [+2.17, +7.12]`)**, whereas **MLP (`-4.18pp [-14.67, +5.97]`)** does **not** show positive success synergy (only strong `-9.87pp` safety interaction). Do not claim a universal synergy law across all learner families.

2. **North-Star Target Status & Simulator Boundaries**:
   - `B1_MonotonicBoundary_CLS` achieves `IrrevProxy = 0.90% [0.65, 1.17]` (point estimate `< 1%`, **upper 95% CI crosses `1.0%`**) and `Adapt(enc 2–4) = 84.44%` (**below `95%`**).
   - Thermal dynamics are analytic (coupled to MuJoCo contact forces), irreversibility is a rule-based overload proxy (not simulated fracture), `OnlineRet(last25%)` reflects late-horizon performance with ongoing learning, and CIs are nominal unadjusted world-level percentile bootstraps.
   - Pre-seal manifests establish internal hash/timestamp consistency, not cryptographic external notarization.

3. **Two Minor Code Hygiene Items (Deferred to Preserve Sealed `blind_b2` Hashes)**:
   - `fast_track/phase_b_boundary/boundary_learners.py:9` docstring still reads `"8-decimal"` while runtime is cleanly 6-decimal (`1e-6`).
   - `strictly_validate_seal()` compares against caller-supplied `actual_hashes` keys (safe in the benchmark CLI which always supplies the 5-file collector; a standalone caller passing both empty dicts would pass unless a non-empty required key-set is asserted inside the helper).
   - **Action**: Intentionally **not** edited right now so the 5/5 SHA-256 hashes sealed against `blind_b2` remain untouched; fold into any future code release / next-phase commit.
