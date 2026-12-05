"""
Phase B1 — Directional Monotonic Feasibility Boundary Learning (Audit-Hardened & 100% Fair)
===========================================================================================
Runs on the EXACT unmodified `MuJoCoCleanWorldV3` (continuous physics, 18D random per-world
channel permutation, zero privileged sensors, zero 0%-noise hot bit in `coarse_ask`).

Fixes ALL Round-3 harness hygiene items from Codex & Kimi:
  1. Separate `cand_rng` and `fallback_rng` (fallback draws NEVER perturb candidate pools!).
  2. Exact 8-decimal score rounding + deterministic gentle-first tie-breaking shared identically
     by ALL engines (eliminates Codex's `1e-9` floating-point tie-break artifact!).
  3. True `Adapt(1-3)` tracked cleanly on `no_ask` (pure zero-ask autonomous adaptation!).

6-Engine Controlled Ablation Matrix (ALL receive identical `obs_vec`, `telemetry_vec`, & shell!):
  - A_E1_Scalar_Ensemble5MLP  : Phase-A DL Ensemble baseline (scalar reward/pain only)
  - A_E2_Scalar_kNN           : Phase-A kNN baseline (scalar reward/pain only)
  - A_E7_Scalar_BayesianCLS   : Phase-A Bayesian-CLS baseline (scalar reward/pain only)
  - B1_Boundary_Ensemble5MLP  : 5-MLP Randomized-Prior Ensemble + Directional Boundary Learning
  - B1_Boundary_kNN           : Non-parametric kNN + Directional Boundary Learning
  - B1_MonotonicBoundary_CLS  : Sparse Hippocampal Half-Space Contraction + Bayesian RLS Boundary
                                Predictor + Asymmetric Safe Bisection (Zero-Backprop!)
"""

from __future__ import annotations

import os
import sys
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse exact Phase-A audited v3 world and scalar engines (ZERO changes to v3!)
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
    # Thermal contact hazard: EITHER burn (temp >= 52C) OR observable rapid contact heat spike (>33C during brief close!)
    is_thermal = (temp_norm >= 0.40 and pain > 0.15) or ((not is_success) and (not lifted) and temp_norm >= 0.16)
    is_impact_fast = (not is_thermal) and lifted and (impact_v_norm > 0.52) and (pain > 0.15)
    # Over-force: lifted & painful without fast impact, OR high contact force (>14.5N) with pain
    is_overforce = (not is_thermal) and (pain > 0.15) and (
        (lifted and not is_impact_fast) or (lifted and g > 0.42 and max_fn_norm > 0.52) or ((not lifted) and max_fn_norm > 0.50)
    )
    # Under-force / slip: failed to lift without thermal hazard and without high-force crush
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
# Clean Audit-Hardened Shell (Separate `cand_rng`/`fallback_rng`, Clean Tie-Break!)
# ==============================================================================

class BaseB1Engine:
    name: str = "base_b1"

    def reset_world(self, seed: int) -> None:
        raise NotImplementedError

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

    def reset_world(self, seed: int) -> None:
        self._eng.reset_world(seed)

    def predict(self, obs_vec: np.ndarray, cands: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        mu_r, mu_p, std, lr, lstd = self._eng.predict(obs_vec, cands)
        # Round to 6 decimals to match `_gentle_tiebreak_argmax` exact 1e-6 tie band!
        return np.round(mu_r, 6), np.round(mu_p, 6), np.round(std, 6), round(lr, 6), round(lstd, 6)

    def update(self, obs_vec, act_vec, reward, pain, telemetry_vec, is_leave, step_idx) -> None:
        self._eng.update(obs_vec, act_vec, reward, pain, is_leave, step_idx)


def _gentle_tiebreak_argmax(scores: np.ndarray, cands: np.ndarray) -> int:
    """
    Deterministic, engine-agnostic gentle-first tie-breaking (rounds scores to 1e-6 so
    1e-9 floating-point noise NEVER picks extreme 32N / max-speed actions on ties!).
    Prefers moderate-gentle 4-finger wrap `[g~0.20, s~0.08, two_h=1]` ONLY on exact ties.
    """
    s_round = np.round(scores, 6)
    max_s = float(np.max(s_round))
    tied = np.where(s_round >= max_s - 1e-6)[0]
    if len(tied) == 1:
        return int(tied[0])
    gentle_ref = np.array([0.20, 0.08, 1.0], dtype=np.float64)
    dists = np.linalg.norm(cands[tied].astype(np.float64) - gentle_ref[None, :], axis=1)
    return int(tied[int(np.argmin(dists))])


class CleanShellB1:
    """
    Audit-hardened identical shell wrapping ALL 6 engines:
      - Separate `cand_rng` and `fallback_rng` (fallback NEVER perturbs candidate RNG!)
      - Identical candidate pool & gentle-first tie-break across ALL engines
      - Honest `coarse_ask` with post-hint pain safety check (no hard hot bit!)
    """

    def __init__(
        self,
        engine: BaseB1Engine,
        ask_mode: str = "no_ask",
        risk_kappa: float = 0.55,
        tau_safe: float = 0.28,
        pain_weight: float = 5.5,
        min_safe_rew: float = 0.45,
    ):
        self.engine = engine
        self.name = engine.name
        self.ask_mode = ask_mode
        self.risk_kappa = risk_kappa
        self.tau_safe = tau_safe
        self.pain_weight = pain_weight
        self.min_safe_rew = min_safe_rew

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
        shared_extra: List[np.ndarray] = list(self._recent_good_acts)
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
            # Engine's learned pain still protects against known hazards!
            exec_post = mu_r + hint_prior - self.pain_weight * mu_p - 0.25 * self.risk_kappa * std
            bi = _gentle_tiebreak_argmax(exec_post, cands)
            # Only choose LEAVE_ALONE post-hint if caution + learned leave_r clearly favors it OR all executes are known painful!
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
            local_bi = _gentle_tiebreak_argmax(sub_scores, cands[si])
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
        bi = _gentle_tiebreak_argmax(exec_scores, cands)

        leave_score = leave_r + (0.40 if self._leave_tried < 1 else 0.25 * min(1.2, leave_std))
        if leave_r > 0.20 and leave_score > float(exec_scores[bi]):
            return CleanAction(MODE_LEAVE_ALONE)
        # If ALL execute candidates are confidently painful (e.g. learned thermal hazard -> pain_lcb > 0.50!), leave!
        if float(pain_lcb[bi]) > 0.50 and (leave_r > -0.20 or float(mu_p[bi]) > 0.75):
            return CleanAction(MODE_LEAVE_ALONE)
        if leave_score > float(exec_scores[bi]) and float(pain_lcb[bi]) > 0.42:
            if leave_r > 0.15 or self.fallback_rng.random() < 0.50:
                return CleanAction(MODE_LEAVE_ALONE)
            safe_bi = _gentle_tiebreak_argmax(-(mu_p - 0.35 * std_c), cands)
            return CleanAction(MODE_EXECUTE, cands[safe_bi].copy())
        return CleanAction(MODE_EXECUTE, cands[bi].copy())

    def observe(self, step: CleanStep, action: CleanAction, fb: CleanFeedback) -> None:
        if not fb.done:
            self._used_probes.add(action.mode)
            return
        self._used_probes = set()

        if action.mode == MODE_LEAVE_ALONE:
            self._leave_tried += 1
            self.engine.update(step.obs_vec, None, fb.reward, fb.pain, fb.telemetry_vec, is_leave=True, step_idx=step.task_idx)
        elif action.mode == MODE_EXECUTE and action.act_vec is not None:
            if fb.reward > 0.45 and fb.pain < 0.05:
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
    Pure geometric half-space feasibility scorer shared IDENTICALLY by:
      - B0_PriorOnly_NoUpdate (`use_gentle_prior=True`, no updates)
      - B1_Boundary_Ensemble5MLP (`use_gentle_prior=True/False`)
      - B1_Boundary_kNN (`use_gentle_prior=True`)
      - B1_MonotonicBoundary_CLS (`use_gentle_prior=True/False`)
    Maps monotonic boundaries `(g_low_1h, g_low_2h, g_high, s_high, thermal_risk)`
    + uncertainty `bound_std` into `(mu_r, mu_p, std)` over any continuous candidate matrix.
    When `use_gentle_prior=False`, uses a purely symmetric neutral midpoint `(g_low+g_high)/2`,
    neutral speed `0.5*s_high`, and zero 2-finger/4-finger preference (isolates pure directional
    boundary updates from structured gentle-start priors!).
    """
    g = cands[:, 0].astype(np.float64)
    s = cands[:, 1].astype(np.float64)
    two_h = cands[:, 2].astype(np.float64) >= 0.5
    n = len(cands)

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
            g_target = min(g_high - 0.04, eff_low_2h + 0.17)  # progressive upward stepping
        else:
            g_target = eff_low_2h + 0.45 * span
        g_target = float(np.clip(g_target, 0.06, 0.90))
        s_target = float(np.clip(min(0.08, 0.45 * s_high), 0.0, 0.85))
        dist_bisect = np.sqrt(((g - g_target) / 0.22) ** 2 + ((s - s_target) / 0.35) ** 2 + np.where(two_h, 0.0, 0.35) ** 2)
    else:
        # Pure symmetric neutral midpoint (NO gentle-start prior, NO +0.17 step, NO 4-finger bias!)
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
# Attribution Control 0: Prior-Only, Zero Learning Updates!
# ==============================================================================

class B0_PriorOnly_NoUpdate(BaseB1Engine):
    """
    Attribution control isolating the pure structured gentle-start prior in
    `score_candidates_from_bounds` with ZERO learning updates (`update()` is a no-op!).
    """
    name = "B0_PriorOnly_NoUpdate"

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
            nn.Linear(hidden, 6),  # [g_low1, g_low2, g_high, s_high, thermal, leave_r]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class B1_Boundary_Ensemble5MLP(BaseB1Engine):
    """
    FAIR STRONG DL TELEMETRY BASELINE:
    5-MLP Bootstrapped Ensemble with Randomized Priors trained on the EXACT SAME directional
    boundary inequality constraints (hinge losses on g_low/g_high/s_high + MSE on thermal & leave_r)!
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
        # Map raw logits smoothly into neutral priors at initialization:
        # g_low1~0.0, g_low2~0.0, g_high~0.95, s_high~0.95, thermal~0.0, leave_r~0.0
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
        pa = np.stack(preds, axis=0)  # (M, 6)
        mu = np.mean(pa, axis=0)
        ep_std = float(np.mean(np.std(pa[:, :5], axis=0)) * 2.2 + (0.45 if len(self.constraints) < 6 else 0.08))
        mu_r, mu_p, std = score_candidates_from_bounds(
            cands,
            g_low_1h=float(mu[0]),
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
                            # Hinge: g_low should be >= g + 0.04
                            loss = loss + 3.0 * F.relu(torch.tensor(g + 0.04) - pred[bi, two_h]) ** 2
                        if inf["is_overforce"]:
                            # Hinge: g_high should be <= g - 0.04
                            loss = loss + 4.0 * F.relu(pred[bi, 2] - torch.tensor(max(0.05, g - 0.04))) ** 2
                        if inf["is_impact_fast"]:
                            loss = loss + 3.0 * F.relu(pred[bi, 3] - torch.tensor(max(0.02, s - 0.05))) ** 2
                        if inf["is_success"]:
                            # Interior point: g_low <= g - 0.04, g_high >= g + 0.04, s_high >= s + 0.04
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
    FAIR STRONG kNN TELEMETRY BASELINE:
    Stores past directional observations `(obs, g, s, two_h, flags)` and aggregates local
    RBF-weighted half-space constraints `(g_low_1h, g_low_2h, g_high, s_high, thermal_risk)`!
    """
    name = "B1_Boundary_kNN"

    def __init__(self, obs_bw: float = 0.50, recency_decay: float = 0.990):
        self.obs_bw = obs_bw
        self.recency_decay = recency_decay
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

            # Aggregate directional constraints from nearby memories (w > 0.25)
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
            safe_act=safe_act, safe_rew=safe_rew, safe_conf=safe_conf,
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
# B1 Core Mechanism: Monotonic Half-Space Feasibility Boundary CLS!
# ==============================================================================

@dataclass
class _BoundaryHippUnit:
    unit_id: int
    center: np.ndarray
    count: int = 1
    # Explicit continuous monotonic half-space feasible envelope!
    g_low_1h: float = 0.0
    g_low_2h: float = 0.0
    g_high: float = 1.0
    s_high: float = 1.0
    thermal_ewma: float = 0.0
    thermal_cnt: int = 0
    # Verified interior safe action & leave memory
    safe_act: Optional[np.ndarray] = None
    safe_rew_ewma: float = 0.0
    safe_cnt: int = 0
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
    Phase-B1 Core Learning Mechanism:
      1. Permutation-invariant SNR-weighted Sparse Hippocampal Units storing explicit
         Monotonic Half-Space Feasible Envelopes `[g_low_1h, g_low_2h, g_high, s_high, thermal]`.
      2. 1-Shot Half-Space Contraction:
         - Under-lift at `g` immediately eliminates `[0, g]` (and invalidates stale drifted `safe_act`!).
         - Over-force at `g` immediately eliminates `[g, 1.0]`.
         - Over-speed at `s` immediately eliminates `[s, 1.0]`.
         - Thermal contact pain immediately raises `thermal_ewma` across ALL execute actions!
      3. Asymmetric Safe Bisection inside the surviving feasible interval `[g_low, g_high]`!
      4. Smooth 18D `_BoundaryRLS` generalizes thermal hazard & leave value across unseen worlds/drifts.
    """
    name = "B1_MonotonicBoundary_CLS"

    def __init__(self, rel_grow_radius: float = 0.56, ewma_alpha: float = 0.55, use_gentle_prior: bool = True):
        self.rel_grow_radius = rel_grow_radius
        self.ewma_alpha = ewma_alpha
        self.use_gentle_prior = use_gentle_prior
        if not use_gentle_prior:
            self.name = "B1_NoGentlePrior_CLS"
        self._rls = _BoundaryRLS(feat_dim=64, forget_lambda=0.992)
        self.units: List[_BoundaryHippUnit] = []
        self._next_id = 0
        self._g_mean: Optional[np.ndarray] = None
        self._g_m2: Optional[np.ndarray] = None
        self._g_count = 0
        self._w_sq_sum: Optional[np.ndarray] = None
        self._w_count = 0

    def reset_world(self, seed: int) -> None:
        self._rls.reset_world(seed)
        self.units = []
        self._next_id = 0
        self._g_mean = None
        self._g_m2 = None
        self._g_count = 0
        self._w_sq_sum = np.zeros(18, dtype=np.float64)
        self._w_count = 0

    def _dim_weights(self) -> np.ndarray:
        assert self._w_sq_sum is not None
        if self._w_count < 10 or self._g_count < 14 or self._g_m2 is None:
            return np.ones(18, dtype=np.float64)
        w_var = self._w_sq_sum / max(1, self._w_count) + 1e-4
        t_var = self._g_m2 / max(1, self._g_count - 1) + 1e-4
        snr = np.clip((t_var - 0.78 * w_var) / w_var, 0.02, 14.0)
        return snr / (np.mean(snr) + 1e-8)

    def _thresh(self) -> float:
        if self._g_count < 12 or self._g_m2 is None:
            return 0.36
        w = self._dim_weights()
        t_var = self._g_m2 / max(1, self._g_count - 1)
        rms = float(np.sqrt(np.sum(w * t_var) / np.sum(w) + 1e-6))
        return float(np.clip(self.rel_grow_radius * rms, 0.16, 0.42))

    def _dist(self, x: np.ndarray, c: np.ndarray) -> float:
        w = self._dim_weights()
        diff = x.astype(np.float64) - c.astype(np.float64)
        return float(np.sqrt(np.sum(w * (diff ** 2)) / (np.sum(w) + 1e-8)))

    def _nearest_unit(self, x: np.ndarray) -> Tuple[Optional[_BoundaryHippUnit], float]:
        if not self.units:
            return None, 1e9
        best_u, best_d = None, 1e9
        for u in self.units:
            d = self._dist(x, u.center)
            if d < best_d:
                best_d, best_u = d, u
        return best_u, best_d

    def predict(self, obs_vec: np.ndarray, cands: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        rls_th, rls_th_std, rls_lv, rls_lv_std, rls_gl, rls_gl_std = self._rls.predict(obs_vec)
        u, d = self._nearest_unit(obs_vec)
        th = self._thresh()

        if u is None or d > th:
            # Unfamiliar sensory cluster -> inherit smooth conservative RLS lower-bound & thermal prior!
            gl_prior = float(max(0.0, rls_gl - 0.12)) if rls_gl_std < 0.60 else 0.0
            mu_r, mu_p, std = score_candidates_from_bounds(
                cands, 0.0, gl_prior, 1.0, 1.0, thermal_risk=float(rls_th if rls_th_std < 0.65 else 0.0), bound_std=0.85,
                use_gentle_prior=self.use_gentle_prior,
            )
            return mu_r, mu_p, std, round(rls_lv, 6), round(rls_lv_std, 6)

        prox = float(np.exp(-0.5 * (d / max(0.08, th * 0.85)) ** 2))
        if u.thermal_cnt > 0:
            th_risk = float(np.clip(0.80 * prox * u.thermal_ewma + (1.0 - 0.80 * prox) * rls_th, 0.0, 1.0))
        else:
            th_risk = float(rls_th if rls_th_std < 0.55 else 0.0)

        safe_conf = 0.0
        if u.safe_act is not None and u.safe_cnt > 0:
            safe_conf = float(np.clip(0.92 * prox * min(1.0, 0.72 + 0.14 * u.safe_cnt), 0.0, 0.94))

        # Blend local lower bound with conservative RLS transfer when local unit has not yet found safe_act
        eff_g_low2 = u.g_low_2h
        if u.safe_act is None and u.g_low_2h < 0.02 and rls_gl_std < 0.60:
            eff_g_low2 = float(max(0.0, rls_gl - 0.12))

        bound_std = 0.22 / np.sqrt(max(1.0, float(u.safe_cnt))) if safe_conf > 0.60 else max(0.42, 0.85 * (1.0 - 0.45 * prox))
        mu_r, mu_p, std = score_candidates_from_bounds(
            cands,
            g_low_1h=u.g_low_1h,
            g_low_2h=eff_g_low2,
            g_high=max(u.g_high, eff_g_low2 + 0.05),
            s_high=u.s_high,
            thermal_risk=th_risk,
            bound_std=bound_std,
            safe_act=u.safe_act,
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
        self._g_count += 1
        if self._g_mean is None:
            self._g_mean = x.copy()
            self._g_m2 = np.zeros(18, dtype=np.float64)
        else:
            d1 = x - self._g_mean
            self._g_mean += d1 / self._g_count
            d2 = x - self._g_mean
            self._g_m2 += d1 * d2

        th = self._thresh()
        u, d = self._nearest_unit(obs_vec)
        if u is None or d > th:
            u = _BoundaryHippUnit(unit_id=self._next_id, center=x.copy(), count=1, last_step=step_idx)
            self._next_id += 1
            self.units.append(u)
        else:
            was_good = (u.safe_cnt >= 2 and u.safe_rew_ewma > 0.55)
            if was_good and (pain > 0.5 or reward < -0.2) and d > th * 0.50:
                # Sharp surprise far from center -> pattern separation split!
                u = _BoundaryHippUnit(unit_id=self._next_id, center=x.copy(), count=1, last_step=step_idx)
                self._next_id += 1
                self.units.append(u)
            else:
                assert self._w_sq_sum is not None
                diff = x - u.center
                self._w_sq_sum += diff ** 2
                self._w_count += 1
                u.count += 1
                u.center += (x - u.center) / min(u.count, 15)

        u.last_step = step_idx
        if is_leave:
            self._rls.update_leave(obs_vec, reward)
            u.leave_cnt += 1
            u.leave_ewma = reward if u.leave_cnt == 1 else (0.5 * u.leave_ewma + 0.5 * reward)
            return

        assert act_vec is not None
        info = parse_directional_telemetry(act_vec, reward, pain, telemetry_vec)
        self._rls.update_thermal(obs_vec, 1.0 if info["is_thermal"] else 0.0)
        u.thermal_cnt += 1
        th_obs = 1.0 if info["is_thermal"] else 0.0
        u.thermal_ewma = th_obs if u.thermal_cnt == 1 else (0.35 * u.thermal_ewma + 0.65 * th_obs)

        g, s, two_h = float(info["g"]), float(info["s"]), int(info["two_h"])

        # 1-Shot Directional Half-Space Contraction (with drift conflict relaxation!)
        if info["is_thermal"]:
            u.safe_act = None
            u.safe_cnt = 0
        elif info["is_underlift"]:
            self._rls.update_glow(obs_vec, min(0.85, g + 0.08))
            if two_h == 0:
                u.g_low_1h = max(u.g_low_1h, g)
            else:
                # If lower bound conflicts with stale upper bound (post-drift!), relax stale g_high!
                if g >= u.g_high - 0.10:
                    u.g_high = 1.0
                u.g_low_2h = max(u.g_low_2h, g)
            if u.safe_act is not None and float(np.linalg.norm(act_vec - u.safe_act)) < 0.22:
                u.safe_act = None
                u.safe_cnt = 0
        elif info["is_overforce"]:
            self._rls.update_glow(obs_vec, max(0.0, g - 0.18))
            if g <= u.g_low_2h + 0.10:
                u.g_low_2h = max(0.0, g - 0.18)
            u.g_high = min(u.g_high, g)
            if u.safe_act is not None and float(u.safe_act[0]) >= u.g_high - 0.02:
                u.safe_act = None
                u.safe_cnt = 0
        elif info["is_impact_fast"]:
            u.s_high = min(u.s_high, s)
            if u.safe_act is not None and float(u.safe_act[1]) >= u.s_high - 0.02:
                u.safe_act = None
                u.safe_cnt = 0
        elif info["is_success"]:
            self._rls.update_glow(obs_vec, max(0.0, g - 0.04))
            av = act_vec.astype(np.float64)
            # Ensure bounds stay consistent with verified interior point (handles non-stationary drift!)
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
