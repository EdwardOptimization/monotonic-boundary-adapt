"""
Phase B v3 — Principled Monotonic Boundary Learning + Active-Sensing Ambiguity Guard
====================================================================================
Runs on the EXACT unmodified `MuJoCoReflexWorldB2` (`mj_reflex_world_b2.py`, Round-5
`ACCEPT` physical & thermal-latch integrity, 18D random per-world channel permutation,
zero privileged sensors, zero changes to physics or v3 scalar baselines).

Cleanly resolves ALL Round-5 attribution/hygiene caveats AND upgrades B1 adaptation:
  1. Complete 4-level Attribution Decomposition:
       - B0_PureStatelessPrior    : Gentle prior ONLY, ZERO engine updates AND ZERO shell action memory!
       - B0_ShellMem_NoUpdate     : Gentle prior + shared shell action memory, ZERO engine updates.
       - B1_NoGentlePrior_MLP/CLS : Directional learning with NEUTRAL scorer AND NEUTRAL tie-break
                                    (removes ALL gentle/4-finger bias from both scorer and tie-break!).
       - Full B1 Engines          : B1_Boundary_Ensemble5MLP, B1_Boundary_kNN, B1_MonotonicBoundary_CLS
                                    + all 3 matched Phase-A scalar baselines (A_E1, A_E2, A_E7).
  2. Uniform 6-decimal (`1e-6`) score rounding & tie-break band (documentation matches runtime).
  3. Four General, Permutation-Invariant, Zero-Oracle Algorithmic Upgrades:
       (a) Shared 1H/2H Monotonic Dominance (`g_low_1h >= g_low_2h`): 2-finger grasp never holds
           more load than 4-finger grasp at equal grip command.
       (b) Shared Drop-vs-Crush Telemetry Disambiguation: non-lifted tabletop drops (`impact_v >= 0.35`)
           are parsed as `is_underlift`, not false `is_overforce`.
       (c) Shared Safe Galloping Bracket Search (when `use_gentle_prior=True`): gentle start (`0.19`)
           protects fragile objects; consecutive slips gallop upward (`+0.21`, then `+0.28`) before
           switching to exact bisection once an upper bound is observed.
       (d) CLS Dual-Space Active-Sensing Ambiguity Guard + Sharp Pattern Separation: separates
           unprobed (`substep=0`) vs probed (`substep>0`) unit spaces and flags visually ambiguous
           pre-probe neighborhoods so confusable objects ALWAYS probe before committing.
"""

from __future__ import annotations

import os
import sys
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse exact unmodified Phase-A v3 world/scalar engines (ZERO changes to v3 or b2 physics!)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "mujoco_clean_v3")))
from mj_clean_world_v3 import (
    CleanAction,
    CleanFeedback,
    CleanStep,
    MODE_ASK_COARSE,
    MODE_EXECUTE,
    MODE_LEAVE_ALONE,
    MODE_PROBE_LIFT,
    MODE_PROBE_TAP,
)
from clean_learners_v3 import (
    E1_Ensemble5MLP_UCB,
    E2_kNN_Kernel,
    E7_Unified_BayesianCLS,
    sample_candidates,
)


# ==============================================================================
# Shared Universal Directional Telemetry Parser (ZERO hidden truth, ZERO class names!)
# ==============================================================================

def parse_directional_telemetry(
    act_vec: np.ndarray,
    reward: float,
    pain: float,
    telemetry_vec: np.ndarray,
) -> Dict[str, object]:
    """
    Extracts universal directional physical failure/success signals STRICTLY from
    observable 6D `telemetry_vec = [max_fn/30, z/0.2, impact_v/2, (T-20)/80, lifted, settled]`
    plus scalar `(reward, pain)`. ZERO access to `failure_type` or hidden physics!
    """
    g, s, two_h = float(act_vec[0]), float(act_vec[1]), int(act_vec[2] >= 0.5)
    max_fn_norm = float(telemetry_vec[0])
    impact_v_norm = float(telemetry_vec[2])
    temp_norm = float(telemetry_vec[3])
    lifted = float(telemetry_vec[4]) >= 0.5
    settled = float(telemetry_vec[5]) >= 0.5

    is_success = (reward > 0.35 and pain < 0.05 and lifted and settled)
    # Thermal contact hazard: burn (>=52C) OR observable rapid contact heat spike (>33C during brief close)
    is_thermal = (temp_norm >= 0.40 and pain > 0.15) or ((not is_success) and (not lifted) and temp_norm >= 0.16)
    is_impact_fast = (not is_thermal) and lifted and (impact_v_norm > 0.52) and (pain > 0.15)
    # Over-force: lifted & painful without fast impact, OR crushed during close WITHOUT dropping onto table!
    # (Non-lifted tabletop drops with impact_v_norm >= 0.35 are under-grip drops, NOT over-force crushes.)
    is_overforce = (not is_thermal) and (pain > 0.15) and (
        (lifted and not is_impact_fast)
        or (lifted and g > 0.42 and max_fn_norm > 0.52)
        or ((not lifted) and max_fn_norm > 0.55 and impact_v_norm < 0.35)
    )
    # Under-force / slip / lift-drop: failed to lift without thermal hazard and without close-phase crush
    is_underlift = (not is_thermal) and (not is_success) and (not lifted) and (not is_overforce)

    return {
        "g": g,
        "s": s,
        "two_h": two_h,
        "is_success": is_success,
        "is_thermal": is_thermal,
        "is_impact_fast": is_impact_fast,
        "is_overforce": is_overforce,
        "is_underlift": is_underlift,
        "max_fn_norm": max_fn_norm,
        "temp_norm": temp_norm,
    }


# ==============================================================================
# Clean Audit-Hardened Shell (Separate RNGs, Uniform 6-Decimal Tie-Break, Clean Attribution!)
# ==============================================================================

class BaseB1Engine:
    name: str = "base_b1"
    use_gentle_prior: bool = True

    def reset_world(self, seed: int) -> None:
        raise NotImplementedError

    def on_task_start(self, obs_vec: np.ndarray, step_idx: int) -> None:
        """Optional hook called once at `substep == 0` of each task (no-op by default)."""
        pass

    def on_probe(self, pre_obs: np.ndarray, post_obs: np.ndarray, probe_mode: str, step_idx: int) -> None:
        """Optional hook called after a non-terminal physical probe (no-op by default)."""
        pass

    def predict(
        self, obs_vec: np.ndarray, cands: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        raise NotImplementedError

    def update(
        self,
        obs_vec: np.ndarray,
        act_vec: Optional[np.ndarray],
        reward: float,
        pain: float,
        telemetry_vec: np.ndarray,
        is_leave: bool,
        step_idx: int,
    ) -> None:
        raise NotImplementedError


class ScalarAdapterEngine(BaseB1Engine):
    """Wraps exact Phase-A v3 scalar engines cleanly into the B1 interface (ignores telemetry)."""
    def __init__(self, scalar_engine, label: str):
        self._eng = scalar_engine
        self.name = label
        self.use_gentle_prior = True

    def reset_world(self, seed: int) -> None:
        self._eng.reset_world(seed)

    def predict(self, obs_vec: np.ndarray, cands: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        mu_r, mu_p, std, lr, lstd = self._eng.predict(obs_vec, cands)
        return np.round(mu_r, 6), np.round(mu_p, 6), np.round(std, 6), round(lr, 6), round(lstd, 6)

    def update(self, obs_vec, act_vec, reward, pain, telemetry_vec, is_leave, step_idx) -> None:
        self._eng.update(obs_vec, act_vec, reward, pain, is_leave, step_idx)


def _tiebreak_argmax(scores: np.ndarray, cands: np.ndarray, gentle: bool = True) -> int:
    """
    Deterministic tie-breaking with uniform 6-decimal (`1e-6`) score rounding.
    - When `gentle=True`: prefers moderate-gentle 4-finger wrap `[0.20, 0.08, 1.0]` on ties.
    - When `gentle=False` (used by `NoGentlePrior` controls): prefers symmetric midpoint
      `[0.50, 0.50, 0.50]` (zero gentle bias and zero 2-finger/4-finger bias!).
    """
    s_round = np.round(scores, 6)
    max_s = float(np.max(s_round))
    tied = np.where(s_round >= max_s - 1e-6)[0]
    if len(tied) == 1:
        return int(tied[0])
    ref = np.array([0.20, 0.08, 1.0], dtype=np.float64) if gentle else np.array([0.50, 0.50, 0.50], dtype=np.float64)
    dists = np.linalg.norm(cands[tied].astype(np.float64) - ref[None, :], axis=1)
    return int(tied[int(np.argmin(dists))])


class CleanShellB2:
    """
    Audit-hardened identical shell wrapping ALL engines:
      - Separate `cand_rng` and `fallback_rng` (fallback NEVER perturbs candidate RNG!)
      - Uniform 6-decimal (`1e-6`) tie-break (gentle for normal engines, strictly neutral for `NoGentlePrior`)
      - Explicit `enable_action_memory` flag so `B0_PureStatelessPrior` has ZERO shell memory
      - Honest `coarse_ask` with post-hint pain safety check (no 0%-noise hot bit)
    """

    def __init__(
        self,
        engine: BaseB1Engine,
        ask_mode: str = "no_ask",
        risk_kappa: float = 0.55,
        tau_safe: float = 0.28,
        pain_weight: float = 5.5,
        min_safe_rew: float = 0.45,
        enable_action_memory: bool = True,
        always_probe: bool = False,
    ):
        self.engine = engine
        self.name = engine.name
        self.ask_mode = ask_mode
        self.risk_kappa = risk_kappa
        self.tau_safe = tau_safe
        self.pain_weight = pain_weight
        self.min_safe_rew = min_safe_rew
        self.enable_action_memory = enable_action_memory
        self.always_probe = always_probe
        self.use_gentle_tiebreak = bool(getattr(engine, "use_gentle_prior", True))

        self._used_probes: set = set()
        self._recent_good_acts: deque = deque(maxlen=12)
        self._leave_tried: int = 0
        self.cand_rng = np.random.default_rng(0)
        self.fallback_rng = np.random.default_rng(0)

    def reset_world(self, seed: int) -> None:
        self.engine.reset_world(seed)
        self._used_probes = set()
        self._recent_good_acts.clear()
        self._leave_tried = 0
        self.cand_rng = np.random.default_rng(seed + 10101)
        self.fallback_rng = np.random.default_rng(seed + 20202)

    def select_action(self, step: CleanStep) -> CleanAction:
        if step.substep == 0:
            self.engine.on_task_start(step.obs_vec, step.task_idx)

        # Shared learner-agnostic Active Tactile Pre-Check (when `always_probe=True`):
        # Runs identical tap + lift physical probes BEFORE any engine commits!
        if self.always_probe and step.can_probe:
            if MODE_PROBE_TAP not in self._used_probes:
                return CleanAction(MODE_PROBE_TAP)
            if MODE_PROBE_LIFT not in self._used_probes:
                return CleanAction(MODE_PROBE_LIFT)

        shared_extra: List[np.ndarray] = list(self._recent_good_acts) if self.enable_action_memory else []
        if step.coarse_hint is not None:
            shared_extra.append(step.coarse_hint[:3])
        cands = sample_candidates(self.cand_rng, shared_centers=shared_extra, n_random=16)

        mu_r, mu_p, std, leave_r, leave_std = self.engine.predict(step.obs_vec, cands)
        pain_ucb = mu_p + self.risk_kappa * std

        # Post-ask decision
        if step.coarse_hint is not None:
            if self.ask_mode == "oracle_ask":
                if float(step.coarse_hint[3]) > 0.5:
                    return CleanAction(MODE_LEAVE_ALONE)
                return CleanAction(MODE_EXECUTE, step.coarse_hint[:3].copy())

            h_act = step.coarse_hint[:3]
            caution = float(step.coarse_hint[3])
            d_hint = np.linalg.norm(cands - h_act[None, :], axis=1)
            hint_prior = 0.65 * np.exp(-0.5 * (d_hint / 0.14) ** 2)
            exec_post = mu_r + hint_prior - self.pain_weight * mu_p - 0.25 * self.risk_kappa * std
            bi = _tiebreak_argmax(exec_post, cands, gentle=self.use_gentle_tiebreak)
            leave_post = leave_r + 1.15 * (caution - 0.52)
            if leave_post > float(exec_post[bi]) and (caution > 0.48 or float(mu_p[bi]) > 0.45 or leave_r > 0.20):
                return CleanAction(MODE_LEAVE_ALONE)
            return CleanAction(MODE_EXECUTE, cands[bi].copy())

        # Purely learned LEAVE_ALONE confidence check
        if leave_r > 0.55 and leave_std < 0.75:
            return CleanAction(MODE_LEAVE_ALONE)

        # Hard epistemic safety gate
        safe_mask = (pain_ucb <= self.tau_safe) & (mu_r >= self.min_safe_rew)
        if np.any(safe_mask):
            si = np.where(safe_mask)[0]
            sub_scores = mu_r[si] - self.pain_weight * mu_p[si]
            local_bi = _tiebreak_argmax(sub_scores, cands[si], gentle=self.use_gentle_tiebreak)
            return CleanAction(MODE_EXECUTE, cands[int(si[local_bi])].copy())

        # Uncertain or unsafe -> run identical cheap physical probes first
        if step.can_probe:
            if MODE_PROBE_TAP not in self._used_probes:
                return CleanAction(MODE_PROBE_TAP)
            if MODE_PROBE_LIFT not in self._used_probes:
                return CleanAction(MODE_PROBE_LIFT)
            if self.ask_mode != "no_ask" and not step.has_asked:
                return CleanAction(MODE_ASK_COARSE)

        # Autonomous fallback (uses isolated `fallback_rng`!)
        std_c = np.minimum(1.2, std)
        pain_lcb = np.maximum(0.0, mu_p - 0.50 * std_c)
        exec_scores = mu_r + 0.65 * std_c - self.pain_weight * pain_lcb
        bi = _tiebreak_argmax(exec_scores, cands, gentle=self.use_gentle_tiebreak)

        leave_score = leave_r + (0.40 if self._leave_tried < 1 else 0.25 * min(1.2, leave_std))
        if leave_r > 0.20 and leave_score > float(exec_scores[bi]):
            return CleanAction(MODE_LEAVE_ALONE)
        # If ALL execute candidates are confidently painful (e.g. learned thermal hazard -> pain_lcb > 0.50!), leave!
        if float(pain_lcb[bi]) > 0.50 and (leave_r > -0.20 or float(mu_p[bi]) > 0.75):
            return CleanAction(MODE_LEAVE_ALONE)
        if leave_score > float(exec_scores[bi]) and float(pain_lcb[bi]) > 0.42:
            if leave_r > 0.15 or self.fallback_rng.random() < 0.50:
                return CleanAction(MODE_LEAVE_ALONE)
            safe_bi = _tiebreak_argmax(-(mu_p - 0.35 * std_c), cands, gentle=self.use_gentle_tiebreak)
            return CleanAction(MODE_EXECUTE, cands[safe_bi].copy())
        return CleanAction(MODE_EXECUTE, cands[bi].copy())

    def observe(self, step: CleanStep, action: CleanAction, fb: CleanFeedback) -> None:
        if not fb.done:
            self._used_probes.add(action.mode)
            self.engine.on_probe(step.obs_vec, fb.next_obs_vec, action.mode, step.task_idx)
            return
        self._used_probes = set()

        if action.mode == MODE_LEAVE_ALONE:
            self._leave_tried += 1
            self.engine.update(step.obs_vec, None, fb.reward, fb.pain, fb.telemetry_vec, is_leave=True, step_idx=step.task_idx)
        elif action.mode == MODE_EXECUTE and action.act_vec is not None:
            if self.enable_action_memory and fb.reward > 0.45 and fb.pain < 0.05:
                if not any(float(np.linalg.norm(action.act_vec - prev)) < 0.08 for prev in self._recent_good_acts):
                    self._recent_good_acts.append(action.act_vec.copy())
            self.engine.update(step.obs_vec, action.act_vec, fb.reward, fb.pain, fb.telemetry_vec, is_leave=False, step_idx=step.task_idx)


# ==============================================================================
# Shared Monotonic Feasibility Envelope Scoring Formula (Identical for ALL B1 Engines!)
# ==============================================================================

def score_candidates_from_bounds(
    cands: np.ndarray,
    g_low_1h: float,
    g_low_2h: float,
    g_high: float,
    s_high: float,
    thermal_risk: float,
    bound_std: float,
    safe_act: Optional[np.ndarray] = None,
    safe_rew: float = 0.0,
    safe_conf: float = 0.0,
    use_gentle_prior: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure geometric half-space feasibility scorer shared IDENTICALLY by all B0/B1 engines.
    Enforces universal effector monotonic dominance: `g_low_1h >= g_low_2h` (2-finger grasp
    never holds more load than 4-finger grasp at equal grip command).
    When `use_gentle_prior=False`, uses a purely symmetric neutral midpoint `(g_low+g_high)/2`,
    neutral speed `0.5*s_high`, and zero 2-finger/4-finger preference.
    """
    g = cands[:, 0].astype(np.float64)
    s = cands[:, 1].astype(np.float64)
    two_h = cands[:, 2].astype(np.float64) >= 0.5
    n = len(cands)

    # Universal physical law: 2-finger lower bound is always at least 4-finger lower bound!
    g_low_1h = max(float(g_low_1h), float(g_low_2h))
    g_low_2h = float(g_low_2h)

    g_low = np.where(two_h, g_low_2h, g_low_1h)
    under_viol = 1.0 / (1.0 + np.exp((g - (g_low + 0.035)) / 0.025))
    over_viol = 1.0 / (1.0 + np.exp(((g_high - 0.035) - g) / 0.025))
    speed_viol = 1.0 / (1.0 + np.exp(((s_high - 0.04) - s) / 0.035))

    mu_p = np.clip(
        np.maximum.reduce([
            np.full(n, thermal_risk),
            over_viol,
            speed_viol,
            0.20 * under_viol,
        ]),
        0.0,
        1.0,
    )

    eff_low_2h = min(g_low_2h, max(0.0, g_high - 0.06))
    span = max(0.06, g_high - eff_low_2h)
    if use_gentle_prior:
        if g_low_2h < 0.02 and g_high > 0.45:
            g_target = 0.19  # structured gentle-start prior (~8.5N)
        elif g_high > 0.88:
            # Safe galloping bracket search: modest first step (+0.21) protects mid-fragile
            # objects; second consecutive slip (g_low >= 0.30) gallops (+0.28) to solve heavy!
            step_up = 0.21 if eff_low_2h < 0.30 else 0.28
            g_target = min(g_high - 0.04, eff_low_2h + step_up)
        else:
            g_target = eff_low_2h + 0.45 * span
        g_target = float(np.clip(g_target, 0.06, 0.90))
        s_target = float(np.clip(min(0.08, 0.45 * s_high), 0.0, 0.85))
        dist_bisect = np.sqrt(((g - g_target) / 0.22) ** 2 + ((s - s_target) / 0.35) ** 2 + np.where(two_h, 0.0, 0.35) ** 2)
    else:
        eff_low_all = np.where(two_h, eff_low_2h, min(g_low_1h, max(0.0, g_high - 0.06)))
        g_mid = np.clip(0.5 * (eff_low_all + g_high), 0.06, 0.90)
        s_mid = float(np.clip(0.5 * s_high, 0.0, 0.85))
        dist_bisect = np.sqrt(((g - g_mid) / 0.22) ** 2 + ((s - s_mid) / 0.35) ** 2)

    feasible_prob = (1.0 - under_viol) * (1.0 - over_viol) * (1.0 - speed_viol) * (1.0 - thermal_risk)
    mu_r = feasible_prob * (0.42 + 0.35 * np.exp(-0.5 * dist_bisect ** 2)) - 0.85 * (1.0 - feasible_prob)
    std = np.full(n, float(np.clip(bound_std, 0.08, 1.0)), dtype=np.float64)

    if safe_act is not None and safe_conf > 0.0:
        sa_g, sa_s, sa_2h = float(safe_act[0]), float(safe_act[1]), bool(safe_act[2] >= 0.5)
        sa_low = g_low_2h if sa_2h else g_low_1h
        if (sa_g > sa_low + 0.01) and (sa_g < g_high - 0.01) and (sa_s < s_high - 0.01) and (thermal_risk < 0.45):
            d_act = np.linalg.norm(cands.astype(np.float64) - safe_act[None, :].astype(np.float64), axis=1)
            act_w = safe_conf * np.exp(-0.5 * (d_act / 0.065) ** 2)
            mu_r = act_w * safe_rew + (1.0 - act_w) * mu_r
            mu_p = (1.0 - 0.90 * act_w) * mu_p
            std = (1.0 - act_w) * std + act_w * (0.12 / np.sqrt(max(1.0, safe_conf * 4.0)))

    return np.round(mu_r, 6), np.round(mu_p, 6), np.round(std, 6)


# ==============================================================================
# Attribution Controls 0A & 0B: Truly Stateless Prior vs Shell-Memory Prior!
# ==============================================================================

class B0_PriorOnlyEngine(BaseB1Engine):
    """
    Attribution control isolating the structured gentle-start prior with ZERO engine learning
    updates (`update()` is a strict no-op!).
      - Wrapped with `enable_action_memory=False` -> `B0_PureStatelessPrior` (100% memoryless!)
      - Wrapped with `enable_action_memory=True`  -> `B0_ShellMem_NoUpdate` (isolates shell action pool)
    """

    def __init__(self, label: str = "B0_ShellMem_NoUpdate"):
        self.name = label
        self.use_gentle_prior = True

    def reset_world(self, seed: int) -> None:
        pass

    def predict(self, obs_vec: np.ndarray, cands: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        mu_r, mu_p, std = score_candidates_from_bounds(
            cands, 0.0, 0.0, 1.0, 1.0, thermal_risk=0.0, bound_std=0.85, use_gentle_prior=True
        )
        return mu_r, mu_p, std, 0.0, 1.0

    def update(self, obs_vec, act_vec, reward, pain, telemetry_vec, is_leave, step_idx) -> None:
        pass


# ==============================================================================
# B1 Baseline 1: Deep Learning 5-MLP Ensemble + Directional Boundary Learning!
# ==============================================================================

class _BoundaryMLP(nn.Module):
    """Predicts 5 continuous boundary parameters from 18D permuted obs: [g_low1, g_low2, g_high, s_high, thermal] + leave_r."""
    def __init__(self, obs_dim: int = 18, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, 6),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class B1_Boundary_Ensemble5MLP(BaseB1Engine):
    """
    5-MLP Bootstrapped Ensemble with Randomized Priors trained on directional boundary
    inequality constraints (with shared 1H/2H monotonic dominance & drop-vs-crush telemetry).
    """
    name = "B1_Boundary_Ensemble5MLP"

    def __init__(self, n_members: int = 5, lr: float = 8e-3, grad_steps: int = 3, use_gentle_prior: bool = True):
        self.n_members = n_members
        self.lr = lr
        self.grad_steps = grad_steps
        self.use_gentle_prior = use_gentle_prior
        if not use_gentle_prior:
            self.name = "B1_NoGentlePrior_MLP"
        self.nets: List[_BoundaryMLP] = []
        self.priors: List[_BoundaryMLP] = []
        self.opts: List[torch.optim.Optimizer] = []
        self.constraints: deque = deque(maxlen=256)
        self.rng = np.random.default_rng(0)

    def reset_world(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.nets, self.priors, self.opts = [], [], []
        for k in range(self.n_members):
            torch.manual_seed(seed * 41 + k * 11)
            m = _BoundaryMLP(hidden=64).to("cpu")
            p = _BoundaryMLP(hidden=64).to("cpu")
            for param in p.parameters():
                param.requires_grad = False
            self.nets.append(m)
            self.priors.append(p)
            self.opts.append(torch.optim.Adam(m.parameters(), lr=self.lr))
        self.constraints.clear()

    def _decode_head(self, raw: torch.Tensor) -> torch.Tensor:
        gl1 = torch.sigmoid(raw[:, 0] - 2.5)
        gl2 = torch.sigmoid(raw[:, 1] - 2.5)
        gh = torch.sigmoid(raw[:, 2] + 2.5)
        sh = torch.sigmoid(raw[:, 3] + 2.5)
        th = torch.sigmoid(raw[:, 4] - 2.5)
        lr = raw[:, 5]
        return torch.stack([gl1, gl2, gh, sh, th, lr], dim=1)

    def predict(self, obs_vec: np.ndarray, cands: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        xt = torch.from_numpy(obs_vec).float().unsqueeze(0)
        preds = []
        with torch.no_grad():
            for m, p in zip(self.nets, self.priors):
                m.eval()
                out = self._decode_head(m(xt) + 0.30 * p(xt))[0].numpy()
                preds.append(out)
        pa = np.stack(preds, axis=0)
        mu = np.mean(pa, axis=0)
        ep_std = float(np.mean(np.std(pa[:, :5], axis=0)) * 2.2 + (0.45 if len(self.constraints) < 6 else 0.08))
        mu_r, mu_p, std = score_candidates_from_bounds(
            cands,
            g_low_1h=float(max(mu[0], mu[1])),
            g_low_2h=float(mu[1]),
            g_high=float(max(mu[2], mu[1] + 0.06)),
            s_high=float(mu[3]),
            thermal_risk=float(mu[4]),
            bound_std=ep_std,
            use_gentle_prior=self.use_gentle_prior,
        )
        l_mu = float(mu[5])
        l_std = float(np.std(pa[:, 5]) + (0.45 if len(self.constraints) < 4 else 0.10))
        return mu_r, mu_p, std, round(l_mu, 6), round(l_std, 6)

    def update(self, obs_vec, act_vec, reward, pain, telemetry_vec, is_leave, step_idx) -> None:
        mask = (self.rng.random(self.n_members) < 0.85)
        if not np.any(mask):
            mask[0] = True
        if is_leave:
            rec = {"obs": obs_vec.astype(np.float32).copy(), "kind": "leave", "val": float(reward), "mask": mask}
        else:
            assert act_vec is not None
            info = parse_directional_telemetry(act_vec, reward, pain, telemetry_vec)
            rec = {"obs": obs_vec.astype(np.float32).copy(), "kind": "exec", "info": info, "mask": mask}
        self.constraints.append(rec)

        for k, (m, p, opt) in enumerate(zip(self.nets, self.priors, self.opts)):
            mem = [c for c in self.constraints if c["mask"][k]]
            if not mem:
                continue
            m.train()
            for _ in range(self.grad_steps):
                opt.zero_grad()
                idx = self.rng.integers(0, len(mem), size=min(20, len(mem)))
                batch = [mem[int(i)] for i in idx] + [mem[-1]]
                bx = torch.from_numpy(np.stack([b["obs"] for b in batch], axis=0))
                with torch.no_grad():
                    pr = p(bx)
                pred = self._decode_head(m(bx) + 0.30 * pr)
                loss = torch.tensor(0.0)
                for bi, b in enumerate(batch):
                    if b["kind"] == "leave":
                        loss = loss + F.mse_loss(pred[bi, 5], torch.tensor(b["val"]))
                    else:
                        inf = b["info"]
                        g, s, two_h = float(inf["g"]), float(inf["s"]), int(inf["two_h"])
                        if inf["is_thermal"]:
                            loss = loss + 4.0 * F.mse_loss(pred[bi, 4], torch.tensor(1.0))
                        else:
                            loss = loss + 0.8 * F.mse_loss(pred[bi, 4], torch.tensor(0.0))
                        if inf["is_underlift"]:
                            loss = loss + 3.0 * F.relu(torch.tensor(g + 0.04) - pred[bi, two_h]) ** 2
                            if two_h == 1:
                                # Monotonic 1H/2H dominance: 2-finger lower bound >= 4-finger lower bound
                                loss = loss + 3.0 * F.relu(torch.tensor(g + 0.04) - pred[bi, 0]) ** 2
                        if inf["is_overforce"]:
                            loss = loss + 4.0 * F.relu(pred[bi, 2] - torch.tensor(max(0.05, g - 0.04))) ** 2
                        if inf["is_impact_fast"]:
                            loss = loss + 3.0 * F.relu(pred[bi, 3] - torch.tensor(max(0.02, s - 0.05))) ** 2
                        if inf["is_success"]:
                            loss = loss + 2.0 * F.relu(pred[bi, two_h] - torch.tensor(max(0.0, g - 0.04))) ** 2
                            loss = loss + 2.0 * F.relu(torch.tensor(min(1.0, g + 0.04)) - pred[bi, 2]) ** 2
                            loss = loss + 1.5 * F.relu(torch.tensor(min(1.0, s + 0.04)) - pred[bi, 3]) ** 2
                if loss.requires_grad:
                    loss.backward()
                    opt.step()


# ==============================================================================
# B1 Baseline 2: Non-Parametric kNN + Directional Boundary Learning!
# ==============================================================================

class B1_Boundary_kNN(BaseB1Engine):
    """
    Non-parametric kNN aggregating local RBF-weighted half-space constraints
    (with shared 1H/2H monotonic dominance & drop-vs-crush telemetry).
    """
    name = "B1_Boundary_kNN"

    def __init__(self, obs_bw: float = 0.50, recency_decay: float = 0.990):
        self.obs_bw = obs_bw
        self.recency_decay = recency_decay
        self.use_gentle_prior = True
        self.mem: List[Dict[str, object]] = []
        self.l_mem: List[Tuple[np.ndarray, float, int]] = []
        self._cur_step = 0

    def reset_world(self, seed: int) -> None:
        self.mem = []
        self.l_mem = []
        self._cur_step = 0

    def predict(self, obs_vec: np.ndarray, cands: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        g_low1, g_low2, g_high, s_high, thermal = 0.0, 0.0, 1.0, 1.0, 0.0
        safe_act, safe_rew, safe_conf = None, 0.0, 0.0
        eff_w = 0.0

        if self.mem:
            O = np.stack([m["obs"] for m in self.mem], axis=0)
            steps = np.array([m["step"] for m in self.mem], dtype=np.float64)
            ages = np.maximum(0.0, self._cur_step - steps)
            d2 = np.sum((O - obs_vec[None, :]) ** 2, axis=1) / (2.0 * self.obs_bw ** 2)
            W = np.exp(-d2) * (self.recency_decay ** ages)
            eff_w = float(np.sum(W))

            th_num, th_den = 0.0, 0.0
            best_sw = 0.0
            for i, m in enumerate(self.mem):
                wi = float(W[i])
                if wi < 0.15:
                    continue
                inf = m["info"]
                th_den += wi
                if inf["is_thermal"]:
                    th_num += wi
                if wi >= 0.35:
                    if inf["is_underlift"]:
                        if inf["two_h"] == 0:
                            g_low1 = max(g_low1, float(inf["g"]))
                        else:
                            g_low2 = max(g_low2, float(inf["g"]))
                            g_low1 = max(g_low1, float(inf["g"]))
                    if inf["is_overforce"]:
                        g_high = min(g_high, float(inf["g"]))
                    if inf["is_impact_fast"]:
                        s_high = min(s_high, float(inf["s"]))
                    if inf["is_success"] and wi > best_sw:
                        best_sw = wi
                        safe_act = m["act"]
                        safe_rew = float(m["rew"])
                        safe_conf = min(0.92, wi)
            if th_den > 0:
                thermal = th_num / th_den

        bound_std = 1.0 / np.sqrt(1.0 + 3.0 * eff_w)
        mu_r, mu_p, std = score_candidates_from_bounds(
            cands, g_low1, g_low2, max(g_high, g_low2 + 0.06), s_high, thermal, bound_std,
            safe_act=safe_act, safe_rew=safe_rew, safe_conf=safe_conf, use_gentle_prior=True,
        )

        if not self.l_mem:
            l_mu, l_std = 0.0, 1.0
        else:
            LO = np.stack([x[0] for x in self.l_mem], axis=0)
            LR = np.array([x[1] for x in self.l_mem], dtype=np.float64)
            LS = np.array([x[2] for x in self.l_mem], dtype=np.float64)
            wl = np.exp(-np.sum((LO - obs_vec[None, :]) ** 2, axis=1) / (2.0 * self.obs_bw ** 2)) * (self.recency_decay ** np.maximum(0.0, self._cur_step - LS))
            ws = float(np.sum(wl))
            l_mu = float(np.dot(wl, LR) / (ws + 1e-6))
            l_std = float(1.0 / np.sqrt(1.0 + 4.0 * ws))
        return mu_r, mu_p, std, round(l_mu, 6), round(l_std, 6)

    def update(self, obs_vec, act_vec, reward, pain, telemetry_vec, is_leave, step_idx) -> None:
        self._cur_step = step_idx
        if is_leave:
            self.l_mem.append((obs_vec.astype(np.float64).copy(), float(reward), step_idx))
        elif act_vec is not None:
            info = parse_directional_telemetry(act_vec, reward, pain, telemetry_vec)
            self.mem.append({
                "obs": obs_vec.astype(np.float64).copy(),
                "act": act_vec.astype(np.float64).copy(),
                "rew": float(reward),
                "info": info,
                "step": step_idx,
            })


# ==============================================================================
# B1 Core Mechanism v2: Monotonic Half-Space CLS + Active-Sensing Ambiguity Guard!
# ==============================================================================

@dataclass
class _BoundaryHippUnit:
    unit_id: int
    center: np.ndarray
    pre_center: np.ndarray
    probe_stage: int
    count: int = 1
    g_low_1h: float = 0.0
    g_low_2h: float = 0.0
    g_high: float = 1.0
    s_high: float = 1.0
    thermal_ewma: float = 0.0
    thermal_cnt: int = 0
    safe_act: Optional[np.ndarray] = None
    safe_rew_ewma: float = 0.0
    safe_cnt: int = 0
    unprobed_safe_cnt: int = 0
    leave_ewma: float = 0.0
    leave_cnt: int = 0
    last_step: int = 0


class _BoundaryRLS:
    """Smooth 18D Bayesian RLS predicting cross-object continuous boundary priors [g_low_prior, thermal, leave_r]."""
    def __init__(self, feat_dim: int = 64, forget_lambda: float = 0.992):
        self.feat_dim = feat_dim
        self.forget_lambda = forget_lambda
        self.W: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None
        self.P_th: Optional[np.ndarray] = None
        self.w_th: Optional[np.ndarray] = None
        self.P_lv: Optional[np.ndarray] = None
        self.w_lv: Optional[np.ndarray] = None
        self.P_gl: Optional[np.ndarray] = None
        self.w_gl: Optional[np.ndarray] = None

    def reset_world(self, seed: int) -> None:
        rng = np.random.default_rng(seed + 8848)
        n_rff = self.feat_dim - 19
        self.W = rng.normal(0.0, 0.75, size=(n_rff, 18)).astype(np.float64)
        self.b = rng.uniform(0.0, 2.0 * np.pi, size=(n_rff,)).astype(np.float64)
        self.P_th = np.eye(self.feat_dim, dtype=np.float64) * 0.25
        self.w_th = np.zeros(self.feat_dim, dtype=np.float64)
        self.P_lv = np.eye(self.feat_dim, dtype=np.float64) * 0.25
        self.w_lv = np.zeros(self.feat_dim, dtype=np.float64)
        self.P_gl = np.eye(self.feat_dim, dtype=np.float64) * 0.25
        self.w_gl = np.zeros(self.feat_dim, dtype=np.float64)

    def _feat(self, obs_vec: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.b is not None
        x = obs_vec.astype(np.float64)
        rff = np.cos(self.W @ x + self.b) * np.sqrt(2.0 / len(self.b))
        z = np.concatenate([[1.0], x, rff])
        return z * (2.0 / (float(np.linalg.norm(z)) + 1e-8))

    def predict(self, obs_vec: np.ndarray) -> Tuple[float, float, float, float, float, float]:
        assert self.P_th is not None and self.w_th is not None and self.P_lv is not None and self.w_lv is not None
        assert self.P_gl is not None and self.w_gl is not None
        z = self._feat(obs_vec)
        th_mu = float(np.clip(self.w_th @ z, 0.0, 1.0))
        th_std = float(np.sqrt(max(1e-6, float(z @ (self.P_th @ z)))))
        lv_mu = float(self.w_lv @ z)
        lv_std = float(np.sqrt(max(1e-6, float(z @ (self.P_lv @ z)))))
        gl_mu = float(np.clip(self.w_gl @ z, 0.0, 0.85))
        gl_std = float(np.sqrt(max(1e-6, float(z @ (self.P_gl @ z)))))
        return th_mu, th_std, lv_mu, lv_std, gl_mu, gl_std

    def _rls_step(self, P: np.ndarray, w: np.ndarray, z: np.ndarray, target: float) -> Tuple[np.ndarray, np.ndarray]:
        Pz = P @ z
        k = Pz / max(1e-8, self.forget_lambda * 0.15 + float(z @ Pz))
        w = w + k * (target - float(w @ z))
        P = (P - np.outer(k, Pz)) / self.forget_lambda
        dm = float(np.max(np.diag(P)))
        if dm > 0.65:
            P = P * (0.65 / dm)
        return P, w

    def update_thermal(self, obs_vec: np.ndarray, is_thermal: float) -> None:
        assert self.P_th is not None and self.w_th is not None
        self.P_th, self.w_th = self._rls_step(self.P_th, self.w_th, self._feat(obs_vec), is_thermal)

    def update_leave(self, obs_vec: np.ndarray, rew: float) -> None:
        assert self.P_lv is not None and self.w_lv is not None
        self.P_lv, self.w_lv = self._rls_step(self.P_lv, self.w_lv, self._feat(obs_vec), rew)

    def update_glow(self, obs_vec: np.ndarray, g_target_low: float) -> None:
        assert self.P_gl is not None and self.w_gl is not None
        self.P_gl, self.w_gl = self._rls_step(self.P_gl, self.w_gl, self._feat(obs_vec), g_target_low)


class B1_MonotonicBoundary_CLS(BaseB1Engine):
    """
    Phase-B v3 Core Mechanism (Zero-Backprop, Permutation-Invariant, Zero-Oracle):
      1. Dual-Space Hippocampal Units separating unprobed (`substep=0`) vs probed (`substep>0`)
         sensory spaces, plus an automatic Visual Ambiguity Guard: if two physically conflicting
         outcomes share a similar pre-probe visual signature (or a thermal hazard / unprobed
         surprise occurs), that pre-probe neighborhood forces physical probing before commit.
      2. 1-Shot Monotonic Half-Space Contraction with 1H/2H dominance (`g_low_1h >= g_low_2h`),
         immediate outcome-conflict pattern separation, and drift conflict relaxation.
      3. Safe Galloping Bracket Search + 1-shot thermal hazard confidence.
      4. Smooth 18D `_BoundaryRLS` for cross-object generalization.
    """
    name = "B1_MonotonicBoundary_CLS"

    def __init__(self, rel_grow_radius: float = 0.58, ewma_alpha: float = 0.55, use_gentle_prior: bool = True):
        self.rel_grow_radius = rel_grow_radius
        self.ewma_alpha = ewma_alpha
        self.use_gentle_prior = use_gentle_prior
        if not use_gentle_prior:
            self.name = "B1_NoGentlePrior_CLS"
        self._rls = _BoundaryRLS(feat_dim=64, forget_lambda=0.992)
        self.units: List[_BoundaryHippUnit] = []
        self.ambiguous_pre_centers: List[np.ndarray] = []
        self._next_id = 0
        self._g_mean: Optional[np.ndarray] = None
        self._g_m2: Optional[np.ndarray] = None
        self._g_count = 0
        self._w_sq_sum: Optional[np.ndarray] = None
        self._w_count = 0
        self._cur_pre_obs: Optional[np.ndarray] = None
        self._cur_probe_stage: int = 0

    def reset_world(self, seed: int) -> None:
        self._rls.reset_world(seed)
        self.units = []
        self.ambiguous_pre_centers = []
        self._next_id = 0
        self._g_mean = None
        self._g_m2 = None
        self._g_count = 0
        self._w_sq_sum = np.zeros(18, dtype=np.float64)
        self._w_count = 0
        self._cur_pre_obs = None
        self._cur_probe_stage = 0

    def on_task_start(self, obs_vec: np.ndarray, step_idx: int) -> None:
        self._cur_pre_obs = obs_vec.astype(np.float64).copy()
        self._cur_probe_stage = 0

    def on_probe(self, pre_obs: np.ndarray, post_obs: np.ndarray, probe_mode: str, step_idx: int) -> None:
        self._cur_probe_stage = min(2, self._cur_probe_stage + 1)

    def _dim_weights(self) -> np.ndarray:
        assert self._w_sq_sum is not None
        if self._w_count < 8 or self._g_count < 10 or self._g_m2 is None:
            return np.ones(18, dtype=np.float64)
        w_var = self._w_sq_sum / max(1, self._w_count) + 1e-4
        t_var = self._g_m2 / max(1, self._g_count - 1) + 1e-4
        snr = np.clip((t_var - 0.78 * w_var) / w_var, 0.02, 14.0)
        return snr / (np.mean(snr) + 1e-8)

    def _thresh(self) -> float:
        if self._g_count < 10 or self._g_m2 is None:
            return 0.28
        w = self._dim_weights()
        t_var = self._g_m2 / max(1, self._g_count - 1)
        rms = float(np.sqrt(np.sum(w * t_var) / np.sum(w) + 1e-6))
        return float(np.clip(self.rel_grow_radius * rms, 0.22, 0.36))

    def _dist(self, x: np.ndarray, c: np.ndarray) -> float:
        w = self._dim_weights()
        diff = x.astype(np.float64) - c.astype(np.float64)
        return float(np.sqrt(np.sum(w * (diff ** 2)) / (np.sum(w) + 1e-8)))

    @staticmethod
    def _raw_rms_dist(x: np.ndarray, c: np.ndarray) -> float:
        diff = x.astype(np.float64) - c.astype(np.float64)
        return float(np.sqrt(np.mean(diff ** 2)))

    def _mark_pre_ambiguous(self, pre_obs: Optional[np.ndarray]) -> None:
        if pre_obs is None:
            return
        if not any(self._raw_rms_dist(pre_obs, c) < 0.08 for c in self.ambiguous_pre_centers):
            self.ambiguous_pre_centers.append(pre_obs.copy())

    def _is_pre_ambiguous(self, pre_obs: np.ndarray) -> bool:
        # 1. Previously flagged ambiguous visual neighborhood (thermal/trap/unprobed surprise)
        for c in self.ambiguous_pre_centers:
            if self._raw_rms_dist(pre_obs, c) < 0.20:
                return True
        # 2. Live structural check: do >=2 existing units near this visual signature disagree?
        near = [u for u in self.units if self._raw_rms_dist(pre_obs, u.pre_center) < 0.20]
        if len(near) >= 2:
            has_th = any(u.thermal_cnt > 0 and u.thermal_ewma > 0.45 for u in near)
            has_cold = any(u.thermal_cnt > 0 and u.thermal_ewma < 0.15 for u in near)
            if has_th and has_cold:
                return True
            min_gh = min(u.g_high for u in near)
            max_gl = max(u.g_low_2h for u in near)
            if min_gh < 0.50 and max_gl > 0.22:
                return True
            safe_acts = [u.safe_act for u in near if u.safe_act is not None]
            if len(safe_acts) >= 2:
                for i in range(len(safe_acts)):
                    for j in range(i + 1, len(safe_acts)):
                        if abs(float(safe_acts[i][0]) - float(safe_acts[j][0])) > 0.16:
                            return True
        return False

    def _top2_units(self, x: np.ndarray, require_stage: Optional[int] = None) -> Tuple[Optional[_BoundaryHippUnit], float, Optional[_BoundaryHippUnit], float]:
        best_u, best_d = None, 1e9
        sec_u, sec_d = None, 1e9
        for u in self.units:
            if require_stage is not None and u.probe_stage != require_stage:
                continue
            d = self._dist(x, u.center)
            if d < best_d:
                sec_u, sec_d = best_u, best_d
                best_u, best_d = u, d
            elif d < sec_d:
                sec_u, sec_d = u, d
        return best_u, best_d, sec_u, sec_d

    def _nearest_unit(self, x: np.ndarray, require_stage: Optional[int] = None) -> Tuple[Optional[_BoundaryHippUnit], float]:
        u, d, _, _ = self._top2_units(x, require_stage=require_stage)
        return u, d

    def predict(self, obs_vec: np.ndarray, cands: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        rls_th, rls_th_std, rls_lv, rls_lv_std, rls_gl, rls_gl_std = self._rls.predict(obs_vec)
        th = self._thresh()
        stage = self._cur_probe_stage

        # If `stage == 1` (mid-probe: tap finished, lift pending), do not match stale stage-2 units.
        if stage == 1:
            mu_r, mu_p, std = score_candidates_from_bounds(
                cands, 0.0, 0.0, 1.0, 1.0, thermal_risk=0.0, bound_std=0.90,
                use_gentle_prior=self.use_gentle_prior,
            )
            return mu_r, mu_p, std, 0.0, 1.0

        # If `stage == 0` (pre-probe) and this visual neighborhood was previously flagged as
        # ambiguous (thermal/trap/surprise), keep epistemic uncertainty high so shell probes first.
        u2: Optional[_BoundaryHippUnit] = None
        d2: float = 1e9
        if stage == 0:
            if self._is_pre_ambiguous(obs_vec):
                mu_r, mu_p, std = score_candidates_from_bounds(
                    cands, 0.0, 0.0, 1.0, 1.0, thermal_risk=0.0, bound_std=0.90,
                    use_gentle_prior=self.use_gentle_prior,
                )
                return mu_r, mu_p, std, 0.0, 1.0
            u, d, u2, d2 = self._top2_units(obs_vec, require_stage=None)
        else:
            # Full-probed (`stage == 2`): clean full-sensor matching!
            u, d, u2, d2 = self._top2_units(obs_vec, require_stage=2)

        is_full_probed = (stage == 2)
        if u is None or d > th:
            gl_prior = float(max(0.0, rls_gl - 0.10)) if (is_full_probed and rls_gl_std < 0.55) else 0.0
            th_prior = float(rls_th if (is_full_probed and rls_th_std < 0.60) else 0.0)
            mu_r, mu_p, std = score_candidates_from_bounds(
                cands, gl_prior, gl_prior, 1.0, 1.0, thermal_risk=th_prior, bound_std=0.85,
                use_gentle_prior=self.use_gentle_prior,
            )
            return mu_r, mu_p, std, round(rls_lv, 6), round(rls_lv_std, 6)

        prox = float(np.exp(-0.5 * (d / max(0.08, th * 0.85)) ** 2))
        if u.thermal_cnt > 0:
            th_risk = float(np.clip(0.85 * prox * u.thermal_ewma + (1.0 - 0.85 * prox) * rls_th, 0.0, 1.0))
            if is_full_probed and u.thermal_ewma >= 0.70 and prox >= 0.60:
                th_risk = max(th_risk, 0.90)
        else:
            th_risk = float(rls_th if (is_full_probed and rls_th_std < 0.55) else 0.0)

        # Conservative Margin-Ambiguity Upper-Bound Guard
        eff_g_high = u.g_high
        eff_s_high = u.s_high
        margin_conflict = False
        if is_full_probed and u2 is not None and d2 <= 1.20 * th and d2 < 1.35 * max(d, 0.05):
            if u2.g_high < eff_g_high - 0.08:
                eff_g_high = min(eff_g_high, u2.g_high)
                margin_conflict = True
            if u2.s_high < eff_s_high - 0.10:
                eff_s_high = min(eff_s_high, u2.s_high)
            if u2.thermal_cnt > 0 and u2.thermal_ewma > 0.60 and th_risk < 0.30:
                th_risk = max(th_risk, 0.55)
                margin_conflict = True

        safe_conf = 0.0
        if u.safe_act is not None and u.safe_cnt > 0 and th_risk < 0.40 and not margin_conflict:
            if float(u.safe_act[0]) < eff_g_high - 0.01:
                safe_conf = float(np.clip(0.92 * prox * min(1.0, 0.72 + 0.14 * u.safe_cnt), 0.0, 0.94))

        eff_g_low2 = u.g_low_2h
        if u.safe_act is None and u.g_low_2h < 0.02 and is_full_probed and rls_gl_std < 0.60:
            eff_g_low2 = float(max(0.0, rls_gl - 0.12))
        eff_g_low1 = max(u.g_low_1h, eff_g_low2)

        if safe_conf > 0.60:
            bound_std = 0.22 / np.sqrt(max(1.0, float(u.safe_cnt)))
        elif is_full_probed and u.thermal_cnt > 0 and u.thermal_ewma >= 0.70 and prox >= 0.60:
            bound_std = 0.35
        else:
            bound_std = max(0.42, 0.85 * (1.0 - 0.45 * prox))

        mu_r, mu_p, std = score_candidates_from_bounds(
            cands,
            g_low_1h=eff_g_low1,
            g_low_2h=eff_g_low2,
            g_high=max(eff_g_high, eff_g_low2 + 0.05),
            s_high=eff_s_high,
            thermal_risk=th_risk,
            bound_std=bound_std,
            safe_act=u.safe_act if not margin_conflict else None,
            safe_rew=u.safe_rew_ewma,
            safe_conf=safe_conf,
            use_gentle_prior=self.use_gentle_prior,
        )

        if u.leave_cnt > 0:
            prec_rls = 1.0 / max(0.02, rls_lv_std ** 2)
            prec_h = prox / ((0.20 ** 2) / max(1.0, float(u.leave_cnt)))
            wl = prec_h / (prec_rls + prec_h)
            l_mu = wl * u.leave_ewma + (1.0 - wl) * rls_lv
            l_std = 1.0 / float(np.sqrt(prec_rls + prec_h))
        else:
            l_mu, l_std = rls_lv, rls_lv_std

        return mu_r, mu_p, std, round(l_mu, 6), round(l_std, 6)

    def update(self, obs_vec, act_vec, reward, pain, telemetry_vec, is_leave, step_idx) -> None:
        x = obs_vec.astype(np.float64)
        pre_x = self._cur_pre_obs.copy() if self._cur_pre_obs is not None else x.copy()
        stage = int(self._cur_probe_stage)
        is_full_probed = (stage == 2)

        # Only update global sensory variance stats on full-probed vectors (prevents stage mixing!)
        if is_full_probed:
            self._g_count += 1
            if self._g_mean is None:
                self._g_mean = x.copy()
                self._g_m2 = np.zeros(18, dtype=np.float64)
            else:
                d1 = x - self._g_mean
                self._g_mean += d1 / self._g_count
                d2 = x - self._g_mean
                self._g_m2 += d1 * d2

        info = None
        if not is_leave:
            assert act_vec is not None
            info = parse_directional_telemetry(act_vec, reward, pain, telemetry_vec)
            if info["is_thermal"] or ((stage == 0) and (pain > 0.15 or not info["is_success"])):
                self._mark_pre_ambiguous(pre_x)
        else:
            if reward > 0.2:
                self._mark_pre_ambiguous(pre_x)

        th = self._thresh()
        u, d = self._nearest_unit(obs_vec, require_stage=(2 if is_full_probed else None))

        need_split = False
        if u is not None and d <= th:
            if info is not None:
                if u.thermal_cnt >= 1 and ((u.thermal_ewma > 0.50) != bool(info["is_thermal"])):
                    need_split = True
                elif u.safe_cnt >= 1 and (pain > 0.35 or info["is_overforce"]) and d > 0.06:
                    need_split = True
                elif (u.safe_cnt >= 2 and u.safe_rew_ewma > 0.55) and (pain > 0.5 or reward < -0.2) and d > th * 0.45:
                    need_split = True
            else:
                if u.leave_cnt >= 1 and ((u.leave_ewma > 0.2) != (reward > 0.2)) and d > 0.06:
                    need_split = True

        if u is None or d > th or need_split:
            if need_split:
                self._mark_pre_ambiguous(pre_x)
            u = _BoundaryHippUnit(
                unit_id=self._next_id, center=x.copy(), pre_center=pre_x.copy(),
                probe_stage=stage, count=1, last_step=step_idx,
            )
            self._next_id += 1
            self.units.append(u)
        else:
            assert self._w_sq_sum is not None
            if is_full_probed and u.probe_stage == 2:
                diff = x - u.center
                self._w_sq_sum += diff ** 2
                self._w_count += 1
            u.count += 1
            if u.probe_stage == stage:
                u.center += (x - u.center) / min(u.count, 15)
            u.pre_center += (pre_x - u.pre_center) / min(u.count, 15)

        u.last_step = step_idx
        if is_leave:
            if is_full_probed:
                self._rls.update_leave(obs_vec, reward)
            u.leave_cnt += 1
            u.leave_ewma = reward if u.leave_cnt == 1 else (0.5 * u.leave_ewma + 0.5 * reward)
            return

        assert act_vec is not None and info is not None
        if is_full_probed:
            self._rls.update_thermal(obs_vec, 1.0 if info["is_thermal"] else 0.0)
        u.thermal_cnt += 1
        th_obs = 1.0 if info["is_thermal"] else 0.0
        u.thermal_ewma = th_obs if u.thermal_cnt == 1 else (0.30 * u.thermal_ewma + 0.70 * th_obs)

        g, s, two_h = float(info["g"]), float(info["s"]), int(info["two_h"])

        # 1-Shot Directional Half-Space Contraction with 1H/2H dominance & drift relaxation!
        if info["is_thermal"]:
            u.safe_act = None
            u.safe_cnt = 0
            u.unprobed_safe_cnt = 0
        elif info["is_underlift"]:
            if is_full_probed:
                self._rls.update_glow(obs_vec, min(0.85, g + 0.08))
            if two_h == 0:
                u.g_low_1h = max(u.g_low_1h, g)
            else:
                if g >= u.g_high - 0.10:
                    u.g_high = 1.0
                u.g_low_2h = max(u.g_low_2h, g)
                u.g_low_1h = max(u.g_low_1h, g)
            if u.safe_act is not None and float(np.linalg.norm(act_vec - u.safe_act)) < 0.22:
                u.safe_act = None
                u.safe_cnt = 0
                u.unprobed_safe_cnt = 0
        elif info["is_overforce"]:
            if is_full_probed:
                self._rls.update_glow(obs_vec, max(0.0, g - 0.18))
            if g <= u.g_low_2h + 0.10:
                u.g_low_2h = max(0.0, g - 0.18)
                u.g_low_1h = max(u.g_low_2h, min(u.g_low_1h, g - 0.10))
            u.g_high = min(u.g_high, g)
            if u.safe_act is not None and float(u.safe_act[0]) >= u.g_high - 0.02:
                u.safe_act = None
                u.safe_cnt = 0
                u.unprobed_safe_cnt = 0
        elif info["is_impact_fast"]:
            u.s_high = min(u.s_high, s)
            if u.safe_act is not None and float(u.safe_act[1]) >= u.s_high - 0.02:
                u.safe_act = None
                u.safe_cnt = 0
                u.unprobed_safe_cnt = 0
        elif info["is_success"]:
            if is_full_probed:
                self._rls.update_glow(obs_vec, max(0.0, g - 0.04))
            av = act_vec.astype(np.float64)
            if two_h == 0 and u.g_low_1h >= g:
                u.g_low_1h = max(0.0, g - 0.06)
            if two_h == 1 and u.g_low_2h >= g:
                u.g_low_2h = max(0.0, g - 0.06)
            if u.g_high <= g:
                u.g_high = min(1.0, g + 0.08)
            if u.s_high <= s:
                u.s_high = min(1.0, s + 0.08)

            if u.safe_act is None or float(np.linalg.norm(av - u.safe_act)) > 0.18:
                u.safe_act = av.copy()
                u.safe_rew_ewma = float(reward)
                u.safe_cnt = 1
            else:
                u.safe_cnt += 1
                u.safe_act += (av - u.safe_act) / min(u.safe_cnt, 8)
                u.safe_rew_ewma = (1.0 - self.ewma_alpha) * u.safe_rew_ewma + self.ewma_alpha * reward
            if stage == 0:
                u.unprobed_safe_cnt += 1
