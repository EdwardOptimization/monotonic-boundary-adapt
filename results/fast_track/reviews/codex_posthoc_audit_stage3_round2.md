# Round-2 Sign-Off Audit (Codex `gpt-6.2-sol`) — Stage 3A & Stage 3B

- **Date**: 2026-12-05
- **Auditor**: Codex (`codex/gpt-6.2-sol`, `thinking=high`, read-only `bwrap`)
- **Verdict**: **REJECT** *(solely due to monitor attribution wording in `stage3b_multistep_credit.py` docstring and `STAGE3_DEPLOYMENT_REPORT.md` omitting that `CausalMonitor_LHBM` / `SharedRegime_Monitor` read simulator violation flags gated at `skill.causal_phase`; Stage 3A, Stage 3B zero-leak telemetry, kinematics, deferral, full 3-seed replay, and 4-stage provenance ALL PASSED 100%)*

---

## Verified Checks (ALL PASSED)

- **Stage 3A (100% PASSED)**: `base_median_latency_ms` (`165.244376 ms` -> `165.24 ms`) verified in JSON; unknown parameter keys rejected by compiler parser; offline `Qwen/Qwen3-4B` BF16 greedy replay matched **18/18 reference halfspaces one-to-one** and **49/49 saved non-timing values**; `recoverable_action_rates` and `AddMs` definitions match code.
- **Stage 3B Telemetry, Simulator, & Metrics (100% PASSED)**: Flipping `skill.causal_phase` to `-1` left obstacle clearance and corridor telemetry identical across all `192` phase records on identical trajectories; `state_flags` contained only `[hazard_active, payload]`; fresh `mj_forward` kinematics matched across all `23,040` checked steps; all `36` deferral checks preserved prior violation flags and restored body mass; full 3-seed CUDA + MuJoCo 4.0.0 replay matched **346/346 non-timing values** (`SameStEq`, `PreOrig`, `AllOrig`, `NCDrift`, and all 4 per-hazard z-score means).
- **Cross-Stage Provenance (100% PASSED)**: `lhbm_core_v2.py` SHA-256 (`57a7ec80875883ecc0691f3ed655ae1490069ff4fca7502746081f2b1705a687`) matched disk and all four Stage 2A, 2B, 3A, and 3B JSONs; both Stage 3 script hashes matched.

## Remaining Wording Issue (Clarified in Report)

- `stage3b_multistep_credit.py` top docstring retained legacy `"real-time on-robot safety reflex"` phrasing, and `STAGE3_DEPLOYMENT_REPORT.md` omitted that the simulator's `safety_violated` flag read by `CausalMonitor_LHBM` / `SharedRegime_Monitor` is evaluated only at `skill.causal_phase` (so `48/48` localization reflects oracle-phase simulator monitor attribution serving as the controlled upper bound for the `regime_id = phase` vs `regime_id = 0` ablation, whereas `CausalZScore_LHBM` is the truly phase-blind unsupervised baseline).
