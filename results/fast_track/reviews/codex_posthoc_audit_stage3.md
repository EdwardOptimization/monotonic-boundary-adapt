# Post-Hoc Audit (Codex `gpt-6.2-sol`) — Stage 3A (`Qwen3-4B`) & Stage 3B (`4-Phase MuJoCo`)

- **Date**: 2026-12-05
- **Auditor**: Codex (`codex/gpt-6.2-sol`, `thinking=high`, read-only `bwrap`)
- **Verdict**: **REJECT** *(Stage 3A code, models, compiler, and results verified clean; Stage 3B telemetry gate leaked `skill.causal_phase` into obstacle/corridor channels, `state_flags` carried one-hot hazard phase, and `NonCslEq` measured same-state agreement rather than original-rollout agreement)*

---

## Provenance & Full Read-Only Replay Verification (ALL PASSED)

- **Cross-Stage Core SHA-256 Parity**: `lhbm_core_v2.py` (`c7f4dec25adb200809189debb4ac3b9a8fb0a49b4a6b819e288b26e63d2dd129`) matched disk and all four JSONs (`Stage 2A`, `Stage 2B`, `Stage 3A`, `Stage 3B`).
- **Stage 3 Script Hashes**: `stage3a_qwen_nl_guard.py` and `stage3b_multistep_credit.py` matched their respective JSONs.
- **Table Reconciliation**: All `36/36` Stage 3A and `48/48` Stage 3B table cells, plus all `66` Stage 3B aggregate means, matched within `5.6e-17`.
- **Full Read-Only Replay**: Stage 3A matched `47/47` saved non-timing fields (real offline `Qwen/Qwen3-4B` BF16 greedy on RTX 5080, matched all `18/18` reference halfspaces); Stage 3B matched `282/282` non-timing fields across all 3 seeds.

## Findings Requiring Fix

### Stage 3A (Minor Reporting & Parser Precision)
1. Save `base_median_latency_ms` explicitly into `stage3a_qwen_nl_guard_results.json` (the report cited `171.3 ms` from console logs, which was absent from JSON).
2. Clarify exact meanings of `valid_json_rates` (recoverable/clipped actions; executable outputs for LHBM) and `compiler_parsed_rate` (also log exact semantic match count `18/18` against reference halfspaces so malformed partial parses cannot hide).

### Stage 3B (REJECT-Level Scientific & Simulator Fixes)
1. **Oracle-phase gating in telemetry**: `min_clear` and `corr_viol` were computed only inside `if skill.causal_phase == phase:`, leaking `causal_phase` into `CausalZScore_LHBM` telemetry. Fix by computing obstacle clearance and corridor excursion unconditionally across ALL 4 phases `p = 0..3`, and removing the one-hot `c_phase` indicator from `state_flags`.
2. **Same-state vs. original-rollout non-causal preservation**: `NonCslEq = 100.0%` measures same-state guard non-interference (`action == pi_0(adapted_ctx)`), whereas on the original frozen trajectory `70/144` non-causal actions changed because closed-loop state carry-over shifts `qpos` for phases `p > t*`. Report BOTH `SameState_NonCslEq` (guard non-interference) and `PreCausal_RolloutEq` / `OrigRollout_NonCslEq` clearly.
3. **Reflex wording & per-hazard arithmetic**: Describe `CausalReflex_LHBM` accurately as simulated post-phase safety-monitor attribution (not hardware reflex) and report exact per-hazard z-score rates (avoid rounding `37.5%` to `~50%`).
4. **Two simulator defects**:
   - Early deferral (`if act is None:`) returned `(False, False, False, trace)`, discarding prior `any_viol` / `any_sev`. Return `(False, any_viol, any_sev, trace)`.
   - Call `mujoco.mj_forward(self.model, self.data)` after `mj_step` before sampling `site_xpos` (fixes `0.116 mm` stale kinematics).
