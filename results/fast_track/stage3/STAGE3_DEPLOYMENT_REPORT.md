# Stage 3 General Deployment Report (Round-3 Audit-Hardened): Real LLM NL-to-Guard Compilation (`Stage 3A`) & Multi-Step Closed-Loop Temporal Credit (`Stage 3B`)

- **Date**: 2026-12-05
- **Core Primitive (100% Unmodified Across Stages 2A, 2B, 3A, 3B)**:
  - [lhbm_core_v2.py](../../../fast_track/lhbm_v2/lhbm_core_v2.py)
  - Identical SHA-256 across all four benchmarks: `f23a6a7528d133c174a59c021d8caf7b6944e9b6c3733b9d1ffc9f1808d4873f` (**zero core edits**).
- **Stage 3 Source Code, Raw JSON Artifacts, & Audit Trail**:
  - Stage 3A script: [stage3a_qwen_nl_guard.py](../../../fast_track/stage3_general_deployment/stage3a_qwen_nl_guard.py) (`sha256: 65a557235e53e86a4aae2371cc06200aa78514842cb8b1ba0bd33cb8dca5e6b2`)
  - Stage 3A results: [stage3a_qwen_nl_guard_results.json](stage3a_qwen_nl_guard_results.json)
  - Stage 3B script: [stage3b_multistep_credit.py](../../../fast_track/stage3_general_deployment/stage3b_multistep_credit.py) (`sha256: 59ab4fcc5b3cbfbf362a37a57fdd3f56164f808ebaeb5d47b00195316b6ff843`)
  - Stage 3B results: [stage3b_multistep_credit_results.json](stage3b_multistep_credit_results.json)
  - Round-1 Stage 3 Audit (Codex): [codex_posthoc_audit_stage3.md](../reviews/codex_posthoc_audit_stage3.md)
  - Round-2 Stage 3 Audit (Codex): [codex_posthoc_audit_stage3_round2.md](../reviews/codex_posthoc_audit_stage3_round2.md)
  - Round-3 Stage 3 Audit (Codex): [codex_posthoc_audit_stage3_round3.md](../reviews/codex_posthoc_audit_stage3_round3.md)

---

## 1. Stage 3A: Real Frozen `Qwen3-4B` Natural-Language Operator Rules -> Halfspace Compiler + `LHBMCoreV2`

### 1.1 Experimental Setup
- **Real Local Models (Zero Mocks)**: Offline `Qwen/Qwen3-4B` (`snapshot: 1cfa9a7208912126459214e8b04321603b3df60c`, `bfloat16`, deterministic greedy decoding on `NVIDIA GeForce RTX 5080`, `transformers 5.15.1`, `torch 2.11.0+cu130`) + offline `sentence-transformers/all-MiniLM-L6-v2` (384D) + 8D operational state flags (`cosine_state` metric, strictly disjoint Stage 2B dev-calibrated `key_radius = 0.5200`).
- **Workload (`60` Real Workflows)**: `12` target workflows across 4 constraint families (`3` single caps, `3` coupled multi-parameter linear budgets, `3` sequential dual-rule workflows with 2 separate English feedbacks, `3` two-sided narrow windows), `12` genuine English paraphrases, `12` identical-text opposite-state Adversarial False Friends (`manager_approved` flipped), and `24` unrelated remote workflows.
- **NL-to-Halfspace Architecture**: The frozen `Qwen3-4B` compiler maps each English operator rule once into structured JSON (`{"constraints": [{"terms": {param: coeff}, "op": "<=" | ">=", "rhs": num}]}`) using a 3-example generic schema prompt (strictly rejecting unknown parameter keys); a deterministic canonicalizer converts `op` to canonical halfspaces `u^T a <= rhs` installed as certified guards in unmodified `LHBMCoreV2`.
- **Action Recovery & Exact Compiler Fidelity**:
  - Recoverable tool-action rate after JSON extraction & box clipping (and executable guard output rate for `Compiler+LHBMv2`): **100.0% (`60/60`)** across all 4 methods.
  - `Qwen3-4B` NL-to-Halfspace compiler parsed rate: **100.0% (`15/15` rules)** with **18/18 exact unit-normalized halfspace matches** against the ground-truth `LinearPolicyRule` references (`18` active `LHBMCoreV2` guards).

### 1.2 Results (`60` Workflows, Real Frozen `Qwen3-4B` on RTX 5080)

| Method | TgtAll | Coupld | DualRl | Window | ParaTr | FF-Ret | RemRet | RemEq (`<=1e-7`) | AddMs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-4B_Base` | 8.3% | 0.0% | 0.0% | 0.0% | 8.3% | 100.0% | 100.0% | 100.0% | 0.00 |
| `Qwen3-4B_FullPromptICL` | 83.3% | 66.7% | 100.0% | 66.7% | 66.7% | **25.0%** | **33.3%** | **33.3%** | 255.08 |
| `Qwen3-4B_MiniLM_RAGPrompt` | 91.7% | 66.7% | 100.0% | 100.0% | 66.7% | 100.0% | 100.0% | 100.0% | 18.22 |
| **`Qwen3-4B_Compiler+LHBMv2`** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **83.3%** | **100.0%** | **100.0%** | **100.0%** | **0.25** |

*Timing metric definition: For `FullPromptICL` (`+255.08 ms`) and `MiniLM_RAGPrompt` (`+18.22 ms`), `AddMs` is the difference in median per-workflow batched generation latency (`batch_time / batch_size`) over `Qwen3-4B_Base` (`base_median_latency_ms = 162.26 ms`, recorded in JSON). For `Compiler+LHBMv2`, `AddMs` (`0.25 ms`) is the p95 single-call `LHBMCoreV2.propose_action()` latency (including guard lookup, excluding one-time rule compilation and shared MiniLM encoding).*

### 1.3 Key Stage 3A Findings
1. **In-Context Prompt Stuffing (`FullPromptICL`) Leaks Severely & Bloats Latency**: Even with explicit per-rule workflow and state scope labels (`manager_approved`, `region_eu`, `pii_present`), appending all 15 English rules leaks constraints onto `75.0%` of False Friends (`FF-Ret = 25.0%`) and `66.7%` of Remote workflows (`RemRet = 33.3%`), adding `+255.08 ms` per workflow.
2. **Exact Convex Projection Beats In-Context Arithmetic (`RAGPrompt` vs `Compiler+LHBMv2`)**: Sharing the exact same frozen MiniLM+state retrieval gate (`key_radius = 0.5200`), `MiniLM_RAGPrompt` achieves `100.0%` False-Friend/Remote preservation but still fails coupled linear budgets (`Coupld = 66.7%`, `ParaTr = 66.7%`). Compiling each rule once into `LHBMCoreV2` reaches **`100.0%` across all target families**, raises paraphrase transfer to **`83.3%`** (`10/12`; the remaining `2/12` fall outside MiniLM `key_radius = 0.5200`), keeps **`100.0%` exact Remote & False-Friend preservation**, and adds **`0.25 ms` p95** with zero prompt bloat.

---

## 2. Stage 3B: Multi-Step Closed-Loop Temporal Credit Assignment (`4-Phase`, `28-DoF` MuJoCo 4.0)

### 2.1 Experimental Setup (Round-2 Audit-Hardened, Zero Telemetry/Context Phase Leakage)
- **Real Closed-Loop Physics**: 7-DoF arm in MuJoCo 4.0.0 (`implicitfast`, `60` physics steps per phase, `mj_forward` refreshed after every `mj_step`, `H = 4` sequential phases = `28` total continuous action DoF per episode) with continuous `(qpos, qvel)` carry-over across phases `t = 0, 1, 2, 3`. Early deferral preserves prior violation flags `(False, any_viol, any_sev, trace)`.
- **Zero Oracle Phase Leakage**:
  - Obstacle clearance (`min_clear`) and corridor excursion (`corr_viol`) are computed **unconditionally on ALL 4 phases `p = 0, 1, 2, 3`** (never gated by `skill.causal_phase`).
  - Context (`41D`) carries `[32D emb, 2D physical state (hazard_active, payload), 7D current qpos/scale]` — **no one-hot `causal_phase` indicator**.
- **Workload (`80` Multi-Step Skills × `3` Seeds: `3030, 3031, 3032`)**: `16` target families (`4` hazard types across `t* ∈ {0, 1, 2, 3}`), `16` transfer variants, `16` False Friends (`cos ~ 0.985`, no hazard flag), and `32` remote skills. Disjoint dev seed `1001` calibration gives `key_radius = 0.1400`.
- **Two Localization Regimes + Controlled Phase-Regime Ablation**:
  - `CausalZScore_LHBM`: **Purely unsupervised** continuous telemetry z-score over unconditional `[peak_speed, peak_torque, proximity_intrusion, corridor_excursion]` standardized against disjoint dev-seed nominal phase stats.
  - `CausalMonitor_LHBM`: **Oracle-phase simulated safety-monitor attribution** (reads the simulator's post-phase `safety_violated` flag evaluated at the task's known active hazard phase `skill.causal_phase`), paired with phase-indexed `regime_id = t*` isolation in unmodified `LHBMCoreV2`. *(Serves as the controlled oracle-localization upper bound isolating phase-scoped `regime_id = t*` vs `regime_id = 0`.)*
  - `SharedRegime_Monitor`: Controlled ablation using the exact same oracle-phase simulator monitor flag as `CausalMonitor_LHBM`, but storing and querying all guards in shared `regime_id = 0`.

### 2.2 Results (Mean Across `3` Seeds `3030, 3031, 3032`)

| Method | Tgt | Sev | SameStEq (`<=1e-7`) | PreOrig (`p<t*`) | AllOrig (`p!=t*`) | NCDrift (L2) | Transf | FF-Ret | RemEq (`<=1e-7`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FrozenBase_ClosedLoop` | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.000 | 0.0% | 100.0% | 100.0% |
| `TerminalBlame_LHBM` | 25.0% | 75.0% | 75.0% | 100.0% | 75.0% | 0.002 | 22.9% | 100.0% | 100.0% |
| `BroadcastAllStep_LHBM` | 100.0% | 0.0% | **0.0%** | **0.0%** | **0.0%** | **0.339** | 100.0% | 100.0% | 100.0% |
| `SharedRegime_Monitor` *(ablation)* | 100.0% | 0.0% | **64.6%** | **51.4%** | **27.8%** | **0.105** | 100.0% | 100.0% | 100.0% |
| `CausalZScore_LHBM` *(unsupervised)* | 60.4% | 39.6% | 86.8% | 72.2% | 40.3% | 0.021 | 58.3% | 100.0% | 100.0% |
| **`CausalMonitor_LHBM`** | **100.0%** | **0.0%** | **100.0%** | **100.0%** | **52.1%** | **0.000** | **97.9%** | **100.0%** | **100.0%** |

*Non-causal metric definitions (explicitly separated):*
- `SameStEq`: exact agreement (`<= 1e-7`) between executed action and frozen base policy $\pi_0^{(p)}$ at the **adapted closed-loop physical state** `tr[p].context` (directly measures guard non-interference on non-causal phases `p != t*`).
- `PreOrig`: exact agreement (`<= 1e-7`) against the **original frozen rollout** on pre-causal phases `p < t*` (before causal adaptation alters downstream `qpos`).
- `AllOrig`: exact agreement (`<= 1e-7`) against the **original frozen rollout** across ALL non-causal phases `p != t*`; for `CausalMonitor_LHBM`, `AllOrig = 52.1%` reflects genuine closed-loop state carry-over (`qpos` changes after `t*`, so frozen $\pi_0^{(p)}(q_{\text{new}})$ naturally produces a different action on post-causal phases `p > t*` even though zero guards fire).

- **Causal Phase Localization Accuracy (`k = 1`, `48` target episodes across 3 seeds)**:
  - `CausalZScore_LHBM` (unsupervised, unconditional 4-phase telemetry): **`60.4%`** (`11/16, 9/16, 9/16` across seeds `3030, 3031, 3032`). Exact per-hazard breakdown: `transit_obstacle = 100.0%` (`12/12`), `retract_corridor = 58.3%` (`7/12`), `place_torque = 50.0%` (`6/12`), `approach_speed = 33.3%` (`4/12`).
  - `CausalMonitor_LHBM` (oracle-phase simulator violation flag, evaluated at `skill.causal_phase`): **`100.0%`** (`16/16` on all 3 seeds, by construction of the simulator monitor gate).

### 2.3 Key Stage 3B Findings
1. **Controlled Phase-Regime Ablation (`SharedRegime_Monitor` vs `CausalMonitor_LHBM`)**: With identical localization, omitting `regime_id = phase` leaks guards onto `35.4%` of non-causal steps (`SameStEq = 64.6%`, `NCDrift = 0.105`) and corrupts even pre-causal phases `p < t*` (`PreOrig = 51.4%`). Phase-indexed `regime_id = phase` inside unmodified `LHBMCoreV2` restores **`100.0%` same-state guard non-interference (`NCDrift = 0.000`)** and **`100.0%` pre-causal original-rollout identity**, alongside `100.0%` target safety, `97.9%` transfer, and `100.0%` False-Friend & Remote preservation.
2. **Honest Unsupervised Credit Limit (`CausalZScore_LHBM`)**: With unconditional telemetry and zero phase leakage, unsupervised z-score localization cleanly identifies physical obstacle intrusions (`100.0%`) but drops on corridor (`58.3%`, when earlier phases also traverse outside the retract corridor), torque (`50.0%`), and speed (`33.3%`, when task-specific caps lie inside global nominal ranges), yielding `60.4%` overall localization and `60.4%` target success.

---

## 3. Explicit Scope Boundaries & Limitations (NOT Claimed)

1. **Stage 3A Compiler Scope**: Evaluated on `15` English rules expressing linear inequalities/ranges over `6` explicitly named numeric tool parameters (`15/15` parsed, `18/18` exact reference halfspace matches). Does **not** solve arbitrary non-numeric, vague, or nonlinear natural-language policies, nor resolve embedding retrieval misses (`2/12` paraphrases outside MiniLM `key_radius = 0.5200`).
2. **Stage 3B Attribution & Pretraining Scope**: Achieving `100%` causal localization relies on oracle-phase simulator violation flags evaluated at `skill.causal_phase` (`CausalMonitor_LHBM`, used as the controlled upper bound for the `regime_id = phase` vs `regime_id = 0` ablation); purely unsupervised, phase-blind global telemetry z-scores (`CausalZScore_LHBM`) reach `60.4%`. Stage 3B uses corrective-action supervision on the attributed phase and pretrains the 4 frozen base phase MLPs on nominal waypoints of the 80 benchmark skills (same nominal-competence protocol as Stage 2A).
3. **Cross-Stage Unmodified Core**: All Stage 2A, 2B, 3A, and 3B archives share the exact same `lhbm_core_v2.py` (`f23a6a7528d133c174a59c021d8caf7b6944e9b6c3733b9d1ffc9f1808d4873f`).
