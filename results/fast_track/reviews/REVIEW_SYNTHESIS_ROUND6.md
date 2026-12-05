# Round-6 Independent Audit Synthesis (Codex + Kimi) — Phase B v3 (`blind_b3`)

**Date**: 2026-12-05  
**Audited Scope**: Phase B v3 (`fast_track/phase_b_v3/{boundary_learners_v2.py,run_phase_b_v3.py}` on unmodified Round-5 `ACCEPT` physics `mj_clean_world_v3.py`, `clean_learners_v3.py`, `mj_reflex_world_b2.py`) + sealed 30-world `blind_b3` (`55000..55029`, 25 cells, **150,000** continuous MuJoCo rollouts)  
**Reviewers**:
- Codex (`gpt-6.2-sol`, read-only via Paseo agent `dc86c90e-8b21-477a-830e-8f03f01c7dd6`): [codex_review_round6.md](file:///home/quyaonan/workspace/basic_mind/results/fast_track/reviews/codex_review_round6.md)
- Kimi (`k3.1-pro`, read-only via Paseo agent `86fc6cf5-d405-457d-92ad-39d07c876cbf`): [kimi_review_round6.md](file:///home/quyaonan/workspace/basic_mind/results/fast_track/reviews/kimi_review_round6.md)

---

## 1. Round-6 Verdicts Across Both Independent Reviewers

| Audit Dimension | Codex (`gpt-6.2-sol`) | Kimi (`k3.1-pro`) | Consensus |
|---|---|---|---|
| **(a) Physical integrity, zero leakage, zero probing confound** | **ACCEPT WITH CAVEATS** (wording only) | **ACCEPT** | **Verified clean (wording fix for paper)** |
| **(b) Round-5 attribution/hygiene fixes, seal validation, arithmetic & replay** | **ACCEPT WITH CAVEATS** (minor edge-case API notes) | **ACCEPT** | **All Round-5 items verified resolved** |
| **(c) Overall clean benchmark & paper foundation** | **ACCEPT WITH CAVEATS** | **ACCEPT WITH CAVEATS** | **Ready for paper with honest claim boundaries** |
| **REJECT-level / computational / statistical / leakage defects** | **0** | **0** | **0** |

---

## 2. Independent Verification Summary

1. **Both Seals Byte-Intact (`5/5`) & Unmodified Physics**:
   - All **5/5** full 64-hex SHA-256 hashes match across disk, `PRE_SEAL_MANIFEST_phase_b_v3.json`, `phase_b_v3_blind_b3.json`, and `PHASE_B_V3_REPORT_blind_b3.md`.
   - Prior `blind_b2` seal (`PRE_SEAL_MANIFEST_phase_b_final.json`) STILL matches disk **5/5** (zero retroactive tampering).
   - All **3/3** physics/v3 dependencies match Round-5 `ACCEPT` hashes byte-for-byte; `0 / 150,000` thermal-latch violations (`0/5,000` and `0/1,200` on fresh independent replays).
2. **All Round-5 Attribution & Hygiene Caveats Resolved**:
   - `B0_PureStatelessPrior`: verified **0** `_recent_good_acts` entries and bit-identical predictions after 25–128 synthetic updates (`update()` is a strict no-op).
   - `B1_NoGentlePrior_MLP` & `B1_NoGentlePrior_CLS`: verified neutral scoring AND neutral tie-breaking `[0.50, 0.50, 0.50]` (0.0 symmetry delta between mirrored 1H/2H candidates); 6-decimal (`1e-6`) rounding matches documentation uniformly.
   - `strictly_validate_seal()` under `python3 -O`: passed real seal and raised `RuntimeError` on **20/20** (Codex) and **14/14** (Kimi) negative tests including standalone empty-both dicts.
3. **Exact Arithmetic & Bit-for-Bit Deterministic Replay**:
   - Both reviewers independently reproduced **175/175** world-level CIs (`max error = 0.0`), **17/17** paired attribution/active-probe contrasts, **10/10** B2 ON–OFF gains, and **5/5** factorial interactions.
   - Codex replayed **all 25/25 cells** on seed `55000` (**175/175** world metrics matched **bit-for-bit**); Kimi replayed 6 key cells (**42/42** matched **bit-for-bit**).

---

## 3. Paper-Writing Guardrails Flagged by Round-6 Reviewers

1. **Replace `"100% permutation-invariant"` with `"no hard-coded channel semantics; evaluated under independently randomized per-world channel permutations"`** — both reviewers proved via runtime channel-reversal tests that MLP input weights and CLS RFF projections are fixed-seed position-dependent (no leakage or fixed channel indices exist, just not mathematical fixed-seed permutation invariance).
2. **Scope `"stateless"` on `B0_PureStatelessPrior`** to *zero engine learning updates and zero recent-action-pool memory* (shell RNG/probe bookkeeping still runs, and `always_probe` vs `epistemic` consumes 1 vs 3 candidate draws per task).
3. **Keep North-Star & Simulator Boundaries Explicit**:
   - Always-probe CLS reaches `IndepSucc = 95.35% [94.87, 95.80]`, `IrrevProxy = 0.93% [0.75, 1.12]` (point estimate `< 1%`, **upper CI crosses `1.0%`**), `Adapt(enc 2–4) = 88.15% [86.11, 90.19]` (**below `95%`**), `OnlineRetain(last25%) = 99.13%`.
   - Under matched `always_probe=True`, CLS vs MLP overall `IndepSucc` is statistically tied (`+0.22pp [-0.50, +0.92]`); CLS's nominal advantages are lower `IrrevProxy` (`-0.33pp [-0.57, -0.12]`), faster early adaptation (`+4.07pp [+0.19, +8.15]`), and `3.7×` runtime speed (`81.8s` vs `301.6s`), while MLP leads on `Drift` (`99.80%` vs `92.0%`).
   - 2×2 reflex interactions remain family-specific (positive for CLS & kNN; negative/sub-additive on IndepSucc for full MLP).
   - Thermal sensing is analytic, `IrrevProxy` is a rule-based overload proxy, `OnlineRetain` reflects late-horizon ongoing learning, and CIs are nominal unadjusted world-level bootstraps.
   - Two tiny standalone validator edge cases noted by Codex (`re.fullmatch` / strict `int` type check on seeds) can be folded into any future public release commit without touching sealed `blind_b3`.
