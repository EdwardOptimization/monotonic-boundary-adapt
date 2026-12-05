# Dual Independent Red-Team Synthesis: `LHBMCore` Stage 1 & Stage 2A/2B Plan

- **Reviewers**:
  1. **Codex (`gpt-6.2-sol`, OpenAI)** — kernel-enforced read-only audit + live stress tests (`all-MiniLM-L6-v2`, `d=14..64`, `M=500..5000`, full 15-world dev ablation). See [codex_redteam_lhbm_s1_s2.md](codex_redteam_lhbm_s1_s2.md).
  2. **Independent Isolated Auditor (`Gemini Pro`, Google)** — read-only adversarial audit with zero shared context. See [gemini_redteam_lhbm_s1_s2.md](gemini_redteam_lhbm_s1_s2.md).
  - *(Note: Kimi `k3.1-pro`/`k3`/`k3.1-pro-highspeed` returned 0-token empty turns and Claude account was restricted, so Codex + isolated Gemini Pro formed our cross-family dual-reviewer panel.)*

---

## Unanimous Verdict: **HOLD Stage 2A/2B UNTIL `LHBMCore v2` FIXES 6 PROVEN COUNTEREXAMPLES**

Both reviewers independently converged on the **exact same 6 critical defects** — and Codex produced live failing counterexamples for every single one:

| # | Proven Counterexample in `lhbm_stage1/lhbm_core.py` | Concrete Impact | Must-Fix in `LHBMCore v2` |
|---|---|---|---|
| **C1** | **Fails Open on Constraints** (singleton infeasible -> `0.22` viol; conflicting guards -> `0.44` viol; `usable[:12]` drops old guard -> `0.22` viol; ball push after halfspace -> `0.15` viol; NaN passes through; empty `leave_mem` false-abstains) | Directly violates "safe monotonic boundary" claim | **Strict Fail-Closed Verifier**: reject nonfinite inputs; solve convex halfspace+box projection over **all** active hard guards (never silently drop via `[:12]`); check feasibility in execution units; non-convex exclusion balls trigger vetted candidate selection or explicit `defer/abstain` — **never** execute an action violating any active verified guard! |
| **C2** | **Broken Zero-Forgetting Guarantee** (`_dim_weights()` mutated online -> untouched query distance shrank `0.283 -> 0.057`, flipping action `0.50 -> 0.75`; `step_idx` collision upgraded unrelated remote constraint `0.75 -> 0.28`) | Directly violates "non-destructive zero-forgetting" claim | **Frozen Metric + Unique `event_id` Linking**: freeze locality weights/calibration before deployment (exact mathematical `0.0` drift on out-of-radius queries); link recovery strictly by unique `event_id` + compatible `regime_id` + valid chronology (`t_succ > t_fail`) + key proximity. |
| **C3** | **RMS `_dist()` Collapse on Real Pretrained Embeddings** (`all-MiniLM-L6-v2` 384D: `2/sqrt(384)=0.102 < 0.24` -> **8/8 prompts collided**; cosine also scored denied-same-text `0.934` > approved-paraphrase `0.694`) | Complete failure on Stage 2B & high-D embeddings | **Dimension-Invariant Calibrated Locality + Structured State Channel**: support `"cosine"` / L2-normalized Euclidean / calibrated block metric `(embedding_part, state_part)` where decisive discrete/structured state fields are explicitly separated from semantic text embeddings; calibrate radius on dev same-vs-opposite pairs. |
| **C4** | **No Frozen Policy Proposal `pi_0(o)` + Hardcoded `[0,1]^d` & MuJoCo Semantics** (`propose_action` lacks `a_base`, overwrites `a0` with `near_safe.act` inside `0.20`, clips `[0,1]^d`, hardcodes `reward > 0.35`, `pain < 0.05`, `is_probed`, unsafe midpoint averaging of safe anchors) | Not a general wrapper on top of a frozen policy `pi_0(o)` | **Clean Domain-Agnostic Adapter Contract**: `propose_action(context, a_base, regime_id=0)` passes `a_base` through bit-identically when no guard applies; arbitrary `action_low`/`action_high` & per-dim scale; explicit `is_success`/`severity`/`corrective_action`/`feedback_vec` in `update()`; keep actual safe exemplars (never average across disconnected sets); adaptive `margin_b` consistent with observed safe actions; corroboration-gated guard retirement (no 1-shot wipe on noisy success). |
| **C5** | **High-D Cold-Start Search & Secant Collapse** (`±e_j` took **27, 63, 127 failures** at `d=14,32,64` and fails on diagonal boundaries `0.25/sqrt(d)`; noisy high-D secant cosine `0.0063` at `d=64`; high-`K` MSE smears sparse anomalies) | Fails 1–3 feedback claim in `d >= 14` | **Honest Supervision Tracks + High-D Direction Handling**: (i) explicitly support **supplied corrective/directional feedback** (e.g. human/verifier correction `a_safe` or normal `u`, standard in real deployment!) AND **failure-only** mode with budgeted low-rank/candidate-basis fallback (strictly capped at 1–3 attempts, then `defer`); (ii) anomaly-weighted cosine matching in standardized feedback space for `CreditMap` so sparse anomaly channels survive `K=384..768`; (iii) local safe-anchor reference for hazard detection. |
| **C6** | **`O(M)` Unvectorized Latency Explosion** (`60.89 ms` p50 at `(d=64, D=768, M=5000)` even with 0 active guards) | Unusable for real-time robot control (100–500 Hz) | **Contiguous Vectorized NumPy Index**: store constraint/anchor keys in contiguous `float32/float64` matrices with single BLAS matmul/broadcast distance evaluation (`< 0.5 ms` p95 at `M=5000, D=768`). |

---

## Anti-Toy-Benchmark Requirements Adopted for Stage 2A & 2B

1. **Both Supervision Tracks Reported Separately & Fairly**:
   - **Track 1 (Feedback + Corrective Target / Direction)**: All methods (LHBM v2, Online SGD, LoRA, Replay+LoRA, EWC+Replay, kNN-Residual) receive the EXACT same 1–3 paired `(context, a_fail, a_corr / u)` events.
   - **Track 2 (Failure-Only + Budgeted Safe Candidates / Telemetry)**: All methods receive the EXACT same scalar/telemetry failure events without oracle corrective actions.
2. **Anti-Tautology Split (Mandatory in BOTH 2A and 2B)**:
   - **Target Adaptation (0, 1, 2, 3 events, frozen evaluation)**
   - **Positive Transfer (Near-Neighbors / Paraphrases)** that *should* inherit the boundary correction
   - **Negative Control ("False Friends")**: near-identical contexts with opposite physical/approval state that *must NOT* inherit the boundary correction (testing collateral damage!)
   - **Remote Retention (80+ untouched skills)**: exact paired action equality (`max |a_after - a_before|`) AND rollout task completion
3. **No Strawman Baselines**:
   - Tune SGD, LoRA (rank/LR), Replay+KL-LoRA, EWC+Replay on dev splits!
   - Include **kNN Corrective-Action Memory** (non-parametric baseline!) so LHBM v2 must justify why **half-space projection + fail-closed safety verification** beats naive nearest-neighbor action copying!
4. **Realistic Domains**:
   - **Stage 2A**: Real MuJoCo multi-DoF continuous control (7-DoF arm + 14-DoF bimanual/chunked control) with a genuinely trained frozen competent neural base policy `pi_0` across ~100 skills/contexts, real physical contact/torque/velocity/workspace boundary violations (including coupled/curved/narrow-corridor cases).
   - **Stage 2B**: Real cached pretrained text encoder (`all-MiniLM-L6-v2`, 384D) + explicit structured state fields + frozen competent tool-parameter policy on an executable stateful tool sandbox (refund/quota/rate-limit/budget/approval constraints), with real paraphrases AND near-identical opposite-state false friends!
