# Technical Report: Online Monotonic Half-Space Boundary Learning & 3-Layer Safe Embodied Adaptation

This document provides the complete technical specification of the learning algorithms, training objectives, closed-loop precursor reflexes, 4-layer attribution design, and empirical findings in `monotonic-boundary-adapt`.

---

## 1. Problem Formulation

Consider an embodied tabletop manipulation agent sequentially interacting with tasks $t = 0, \dots, T-1$ ($T = 200$) in an unfamiliar world. On each task:

1. The agent observes an 18-dimensional sensory vector $o_t \in \mathbb{R}^{18}$ whose channels are **independently randomly permuted per world** (no fixed channel semantics are known to the learner).
2. Before committing to a manipulation action, the agent may execute up to two cheap physical probes (`probe_tap`, `probe_lift`), which update the **live persistent MuJoCo physics state** (no mid-task reset) and populate contact/kinematic/thermal channels inside $o_t$.
3. The agent commits either to `leave_alone` (abstention, appropriate for thermal hazards) or to a continuous 3D manipulation command:
   $$a = (g, s, h) \in [0, 1] \times [0, 1] \times \{0, 1\}$$
   representing normalized pinch grip force $g$, motion speed $s$, and effector configuration $h \in \{0\text{ (2-finger)}, 1\text{ (4-finger wrap)}\}$.
4. After execution, the environment returns:
   - Scalar reward $r_t \in \mathbb{R}$ and scalar pain $p_t \in [0, 1]$,
   - Observable 6D physical telemetry $\tau_t = [\hat{f}_{\max}, \hat{z}, \hat{v}_{\text{imp}}, \hat{T}, \mathbb{I}_{\text{lifted}}, \mathbb{I}_{\text{settled}}]$ (zero hidden physics such as `frag`, `mass`, `mu`, `is_hot`, or `failure_type` is ever exposed).

**Challenge**: Each world contains visually confusable fragile vs. heavy/sturdy objects, thermally hazardous variants distinguishable only on physical contact, and sudden mid-horizon non-stationary physical drift (around $t \ge 100$) where one object class changes its physical load/fragility without changing appearance. The agent must learn safe, accurate control from **0 offline pretraining samples** and **0 human hints (`no_ask`)** within **1–3 encounters** per regime.

### Why Scalar Reward/Pain Learning Fails

Standard online learners (`A_E1` 5-MLP ensemble, `A_E2` kNN, `A_E7` Bayesian CLS) regress scalar $\hat{r}(o, a)$ and $\hat{p}(o, a)$ over the 21D joint space $(o, a)$. When a gentle grasp slips or a firm grasp crushes a fragile object, a scalar penalty $(r < 0, p > 0)$ only tells the learner that the single point $a$ was bad—it does **not** tell the learner whether to increase $g$, decrease $g$, decrease $s$, or abstain altogether. Consequently, scalar learners stall at `40.7%–56.5%` early adaptation (`enc 2–4`) and `3.75%–11.92%` `IrrevProxy` even with safety reflexes enabled.

---

## 2. Three-Layer Safe Adaptation Architecture

```text
┌───────────────────────────────────────────────────────────────────────────┐
│ Layer 3: Shared Active Tactile Pre-Check (CleanShellB2, always_probe)     │
│   Runs identical `probe_tap` -> `probe_lift` before any engine commits.   │
└───────────────────────────────────┬───────────────────────────────────────┘
                                    ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ Layer 1 (B1): Directional Monotonic Half-Space Boundary Learning          │
│   Maintains explicit continuous feasibility envelope per sensory regime:  │
│     B(o) = (g_low_1h, g_low_2h, g_high, s_high, thermal_risk, leave_r)    │
│   Enforces universal effector dominance: g_low_1h >= g_low_2h             │
│   Implemented in 3 learner families: 5-MLP Ensemble, kNN, Zero-Backprop   │
└───────────────────────────────────┬───────────────────────────────────────┘
                                    ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ Layer 2 (B2): Observable-Precursor Closed-Loop Safe-Abort Reflexes        │
│   - Thermal precursor: abort + retract if T_finger > 34.0°C (in probe &   │
│     commit), strictly below irreversible peak-52.0°C burn latch.          │
│   - Slip precursor: micro-lift 4.8cm; if dz_obj < 6mm, lower & retract.   │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Layer 1 (B1): Directional Monotonic Boundary Learning

### 3.1 Universal Directional Telemetry Parser

Given action $a = (g, s, h)$, scalar $(r, p)$, and observable 6D telemetry $\tau = [\hat{f}_{\max}, \hat{z}, \hat{v}_{\text{imp}}, \hat{T}, L, S]$ (`parse_directional_telemetry` in `fast_track/phase_b_v3/boundary_learners_v2.py`), directional physical events are extracted strictly from observable signals:

- **Success**: $(r > 0.35) \land (p < 0.05) \land L \land S$
- **Thermal hazard**: $(\hat{T} \ge 0.40 \land p > 0.15) \lor (\neg \text{Success} \land \neg L \land \hat{T} \ge 0.16)$ (covers both burns $\ge 52^\circ\text{C}$ and rapid contact heat spikes $> 33^\circ\text{C}$ during reflex aborts)
- **Fast impact**: $\neg \text{Thermal} \land L \land (\hat{v}_{\text{imp}} > 0.52) \land (p > 0.15)$
- **Over-force (crush)**:
  $$\neg \text{Thermal} \land (p > 0.15) \land \Big[(L \land \neg \text{FastImpact}) \lor (L \land g > 0.42 \land \hat{f}_{\max} > 0.52) \lor (\neg L \land \hat{f}_{\max} > 0.55 \land \hat{v}_{\text{imp}} < 0.35)\Big]$$
  *Impact-gated drop-vs-crush disambiguation*: If an object fails to lift ($\neg L$) and produces a tabletop impact spike ($\hat{v}_{\text{imp}} \ge 0.35$), it is classified as an **under-grip drop**, not a close-phase crush, preventing heavy-object drops from falsely clamping $g_{\text{high}}$.
- **Under-lift (slip / drop)**: $\neg \text{Thermal} \land \neg \text{Success} \land \neg L \land \neg \text{OverForce}$

### 3.2 Shared Geometric Feasibility Scorer (`score_candidates_from_bounds`)

All B0 and B1 engines share the **exact same** geometric mapping from predicted boundaries $(g_{\text{low},1}, g_{\text{low},2}, g_{\text{high}}, s_{\text{high}}, \theta_{\text{th}})$ and uncertainty $\sigma_b$ to candidate scores $(\mu_r, \mu_p, \sigma)$:

1. **Universal 1H/2H Effector Dominance**: Because a 2-finger grasp never holds more load than a 4-finger wrap at equal grip command, we enforce:
   $$g_{\text{low},1} \leftarrow \max(g_{\text{low},1}, g_{\text{low},2})$$
2. **Smooth Half-Space Violation Probabilities**: For each candidate $(g, s, h)$ with $g_{\text{low}}(h) = g_{\text{low},2}$ if $h=1$ else $g_{\text{low},1}$:
   $$v_{\text{under}} = \sigma\!\left(-\frac{g - (g_{\text{low}}(h) + 0.035)}{0.025}\right), \quad v_{\text{over}} = \sigma\!\left(-\frac{(g_{\text{high}} - 0.035) - g}{0.025}\right), \quad v_{\text{spd}} = \sigma\!\left(-\frac{(s_{\text{high}} - 0.04) - s}{0.035}\right)$$
   $$\mu_p = \text{clip}\!\left(\max\big(\theta_{\text{th}},\; v_{\text{over}},\; v_{\text{spd}},\; 0.20\, v_{\text{under}}\big),\; 0,\; 1\right)$$
   $$P_{\text{feas}} = (1 - v_{\text{under}})(1 - v_{\text{over}})(1 - v_{\text{spd}})(1 - \theta_{\text{th}})$$
3. **Target Selection Inside Surviving Feasible Interval**:
   - **Gentle Asymmetric Prior (`use_gentle_prior=True`)**:
     - Before any slip ($g_{\text{low},2} < 0.02, g_{\text{high}} > 0.45$): gentle start $g^* = 0.19$ ($\approx 8.5\,\text{N}$, protects fragile objects).
     - After slip(s) with no crush ($g_{\text{high}} > 0.88$): **safe galloping bracket search**—first step $+0.21$ (when $g_{\text{low},2} < 0.30$, protecting mid-fragile objects), second consecutive slip $+0.28$ (rapidly clearing heavy objects).
     - Once an upper bound is known ($g_{\text{high}} \le 0.88$): asymmetric safe bisection $g^* = g_{\text{low},2} + 0.45\,(g_{\text{high}} - g_{\text{low},2})$.
     - Low speed target $s^* = \min(0.08, 0.45\, s_{\text{high}})$ and 4-finger preference.
   - **Strictly Neutral Mode (`use_gentle_prior=False`, Attribution Controls)**:
     - Symmetric midpoint $g^* = \frac{1}{2}(g_{\text{low}}(h) + g_{\text{high}})$, neutral speed $s^* = \frac{1}{2} s_{\text{high}}$, zero 2-finger/4-finger bias, **and** neutral tie-break reference `[0.50, 0.50, 0.50]` in `_tiebreak_argmax`.
4. **Uniform 6-Decimal Rounding**: All predictions are rounded to `1e-6` (`np.round(..., 6)`), matching the `1e-6` tie band in `_tiebreak_argmax`.

### 3.3 Online Neural Training Method (`B1_Boundary_Ensemble5MLP`)

- **Architecture**: $M = 5$ bootstrapped MLPs ($18 \to 64 \to 64 \to 6$ with LayerNorm + ReLU), each paired with a frozen randomized prior network ($0.30 \cdot p_k(o)$) for epistemic uncertainty. Output logits decode smoothly into $(\hat{g}_{\text{low},1}, \hat{g}_{\text{low},2}, \hat{g}_{\text{high}}, \hat{s}_{\text{high}}, \hat{\theta}_{\text{th}}, \hat{r}_{\text{leave}})$ with neutral sigmoid shifts ($\pm 2.5$).
- **Online Training Objective**: After every terminal task, each member $k$ runs `3` Adam steps ($\text{lr}=8\times 10^{-3}$) on a mini-batch (20 sampled + newest constraint from a 256-entry replay buffer) minimizing directional monotonic hinge losses:
  - Thermal: $4.0\,(\hat{\theta}_{\text{th}} - 1)^2$ if thermal, else $0.8\,\hat{\theta}_{\text{th}}^2$.
  - Under-lift at $(g, h)$: $3.0\,\text{ReLU}(g + 0.04 - \hat{g}_{\text{low},h})^2$ (and if $h=1$, also $3.0\,\text{ReLU}(g + 0.04 - \hat{g}_{\text{low},1})^2$ for 1H/2H dominance).
  - Over-force at $g$: $4.0\,\text{ReLU}(\hat{g}_{\text{high}} - \max(0.05, g - 0.04))^2$.
  - Fast impact at $s$: $3.0\,\text{ReLU}(\hat{s}_{\text{high}} - \max(0.02, s - 0.05))^2$.
  - Verified interior success $(g, s, h)$:
    $$2.0\,\text{ReLU}(\hat{g}_{\text{low},h} - (g - 0.04))^2 + 2.0\,\text{ReLU}((g + 0.04) - \hat{g}_{\text{high}})^2 + 1.5\,\text{ReLU}((s + 0.04) - \hat{s}_{\text{high}})^2$$
  - `leave_alone`: $(\hat{r}_{\text{leave}} - r)^2$.

### 3.4 Zero-Backprop Online Learning Method (`B1_MonotonicBoundary_CLS`)

Zero gradient descent or backpropagation. Combines two fast complementary memory systems:
1. **Sparse Hippocampal Boundary Units (`_BoundaryHippUnit`)**:
   - Indexed in SNR-weighted 18D sensory space (between-unit vs. within-unit online variance weighting, adaptive radius $\text{th} \in [0.22, 0.36]$).
   - **1-Shot Half-Space Contraction with Drift Relaxation**:
     - Under-lift at $(g, h=1)$: raises both $g_{\text{low},2}$ and $g_{\text{low},1}$ to $\ge g$; if $g \ge g_{\text{high}} - 0.10$ (post-drift conflict), relaxes stale $g_{\text{high}} \leftarrow 1.0$.
     - Over-force at $g$: lowers $g_{\text{high}} \leftarrow \min(g_{\text{high}}, g)$; if $g \le g_{\text{low},2} + 0.10$, relaxes $g_{\text{low},2} \leftarrow \max(0, g - 0.18)$.
     - Fast impact at $s$: lowers $s_{\text{high}} \leftarrow \min(s_{\text{high}}, s)$.
     - Thermal hazard: clears `safe_act`, raises `thermal_ewma` (1-shot confident `LEAVE_ALONE` once `thermal_ewma >= 0.70`).
   - **Outcome-Conflict Pattern Separation**: If an incoming update matches unit $u$ ($d \le \text{th}$) but contradicts $u$'s thermal state or triggers a sharp pain surprise ($d > 0.06$), CLS immediately spawns a new hippocampal unit and flags that pre-probe neighborhood as visually ambiguous (`ambiguous_pre_centers`).
   - **Conservative Margin-Ambiguity Guard**: When a probed observation lies near the decision boundary between two distinct units ($d_2 < 1.35\,\max(d_1, 0.05)$ and $d_2 \le 1.20\,\text{th}$), CLS intersects their upper force limits ($\min(u_1.g_{\text{high}}, u_2.g_{\text{high}})$) and disables blind `safe_act` reuse.
2. **Smooth 18D Bayesian RLS (`_BoundaryRLS`)**:
   - 64D random Fourier feature ridge regression with forgetting factor $\lambda = 0.992$ predicting cross-object continuous priors for `(thermal, leave_r, g_low)` on unseen clusters.

---

## 4. Layer 2 (B2) & Layer 3: Precursor Reflexes and Active Tactile Pre-Check

- **Observable-Precursor Thermal Reflex (`THERMAL_REFLEX_C = 34.0°C`)**: Active inside `probe_tap`, `probe_lift`, and `commit`. Whenever fingertip temperature exceeds `34.0°C`, the gripper immediately opens and retracts safely—turning potential burns (`> 52.0°C`) into safe `REFLEX_ABORT_THERMAL` observations while enforcing a **strict task-wide monotonic peak-52°C thermal latch** (`max_finger_temp > 52.0°C ⇒ irreversible = True` across probes, commit, retraction, and `leave_alone`).
- **Observable-Precursor Micro-Lift Slip Reflex**: During commit, lifts 4.8 cm first; if object vertical rise `dz_micro < 6 mm`, gently lowers back to tabletop and retracts as safe `REFLEX_ABORT_SLIP`.
- **Shared Active Tactile Pre-Check (`always_probe=True`)**: Implemented inside the shared `CleanShellB2` before any engine prediction, guaranteeing identical `2.00 probes/task` across all engines in the matched ablation.

---

## 5. Summary of Sealed `blind_b3` Evidence & Honest Scientific Boundaries

Across 30 brand-new sealed worlds (`55000..55029`, 25 cells, **150,000** MuJoCo rollouts, `0` thermal-latch violations), independently audited in Round 6 by Codex (`gpt-6.2-sol`) and Kimi (`k3.1-pro`) with bit-for-bit replay verification:

| Key Scientific Question | Sealed `blind_b3` Answer (95% World Bootstrap CI) |
|---|---|
| Does shell action memory inflate `B0`? | **No**: `B0_ShellMem - B0_PureStateless = −0.28 pp [−0.70, +0.13]` IndepSucc. |
| Do pure neutral B1 updates beat scalar baselines? | **Family-dependent**: `NoGentle_MLP - Scalar_MLP = +32.23 pp [+26.23, +38.70]` (`−3.28 pp` Irrev); `NoGentle_CLS - Scalar_CLS = +4.32 pp [+1.85, +6.92]` (`+5.15 pp` Irrev). |
| How much does gentle-start prior add? | **`+9.83 pp` Indep / `−7.67 pp` Irrev** on CLS; **`+2.55 pp` Indep / `−2.12 pp` Irrev** on MLP. |
| Is Learning × Reflex synergy universal? | **No (family-specific)**: positive super-additive on CLS (`+10.62 pp`) and kNN (`+7.87 pp`), sub-additive on IndepSucc for full MLP (`−13.98 pp`). |
| Zero-backprop CLS vs. 5-MLP under matched `always_probe`? | **Tied IndepSucc** (`95.35%` vs `95.13%`, `+0.22 pp [−0.50, +0.92]`); **CLS** wins on IrrevProxy (`0.93%` vs `1.27%`, `−0.33 pp`), Adapt 2–4 (`88.15%` vs `84.07%`, `+4.07 pp`), and speed (**3.7×**); **MLP** wins on Drift (`99.8%` vs `92.0%`). |

**Explicit Non-Claims**:
- Simulator-only claims (analytic contact-heat model + rule-based `IrrevProxy`, not FEM fracture or real-robot deployment).
- Neither `IrrevProxy < 1.0%` nor `IndepSucc >= 95%` is certified across the full 95% CI (`[0.75, 1.12]` and `[94.87, 95.80]`); `Adapt(enc 2–4) = 88.15%` remains below `95%`.
- Policies have zero hard-coded channel indices and learn under independently randomized per-world permutations, but fixed-seed MLP weights and CLS RFF projections are not mathematically permutation-invariant.
