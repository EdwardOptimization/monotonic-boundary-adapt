"""
Stage 3B: Multi-Step Closed-Loop Temporal Credit Assignment on Real MuJoCo 4.0
4-Phase 7-DoF Manipulation (H=4 sequential steps = 28 total continuous action DoF).

Uses the EXACT SAME unmodified `fast_track/lhbm_v2/lhbm_core_v2.py` (0 core edits!)
wrapped in a thin `TrajectoryGuardWrapper` that tracks `(context_t, action_t, telem_t)`
across sequential closed-loop phases `t = 0, 1, 2, 3` (mapped cleanly to `regime_id = t`).

Simulated closed-loop benchmark:
  - State `(qpos, qvel)` carries over continuously across all 4 phases in MuJoCo 4.0!
  - A physical safety violation occurs at a hidden causal phase `t* in {0, 1, 2, 3}`
    (approach speed at t=0, curved transit obstacle at t=1, heavy placement torque at t=2,
    retract narrow corridor at t=3).
  - Compares 6 strategies on the EXACT same frozen closed-loop neural policies pi_0^(0..3):
      1. FrozenBase_ClosedLoop      : unmodified neural policies
      2. TerminalBlame_LHBM         : naively blames final phase t = H - 1
      3. BroadcastAllStep_LHBM      : applies the episode's observed corrective delta across all H=4 phases
                                      (unlocalized episode-level blame without knowing t*)
      4. SharedRegime_Monitor       : oracle-phase simulated safety-monitor attribution (reads simulator
                                      post-phase safety_violated flag evaluated at skill.causal_phase), but
                                      stores/queries all guards in shared regime_id=0 (controlled ablation)
      5. CausalZScore_LHBM          : purely unsupervised continuous telemetry anomaly (z-score over
                                      unconditional 4-phase speed, torque, proximity, corridor relative to
                                      disjoint dev nominal stats; NO phase label or violation flag), updating
                                      the z-score-selected phase (ctx_{t_hat}, regime_id=t_hat)
      6. CausalMonitor_LHBM         : oracle-phase simulated safety-monitor attribution (reads simulator
                                      post-phase safety_violated flag evaluated at skill.causal_phase),
                                      updating ONLY (ctx_{t*}, regime_id=t*)!
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import mujoco
import numpy as np
import torch

from fast_track.lhbm_v2.baselines import BaseMLPPolicy, train_base_policy
from fast_track.lhbm_v2.lhbm_core_v2 import (
    ActionSpaceSpec,
    LHBMCoreV2,
    MetricConfig,
    _VectorizedKeyStore,
)
from fast_track.stage2a_highd_control.mj_highd_arm_world import build_mujoco_arm_xml


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class MultiStepSkill:
    skill_id: int
    split: str                  # "target" | "transfer" | "false_friend" | "remote"
    family_id: int
    skill_emb: np.ndarray       # 32D unit embedding
    state_flags: np.ndarray     # 2D decisive physical state [hazard_active, payload] (NO causal_phase one-hot!)
    q_nom_phases: np.ndarray    # (4, 7) nominal target joint commands per phase
    ee_targets: np.ndarray      # (4, 3) target EE positions at end of each phase
    payload_mass: float
    causal_phase: int           # -1 if normal; else 0, 1, 2, or 3
    hazard_type: str            # "none" | "approach_speed" | "transit_obstacle" | "place_torque" | "retract_corridor"
    obstacle_center: Optional[np.ndarray] = None
    obstacle_radius: float = 0.0
    max_phase_speed: float = 999.0
    max_phase_torque: float = 999.0
    corridor_y_bounds: Optional[Tuple[float, float]] = None
    a_safe_phases: Optional[np.ndarray] = None  # (4, 7): differs from q_nom_phases ONLY at causal_phase!
    pos_tols: Optional[np.ndarray] = None       # (4,)


@dataclass
class PhaseStepRecord:
    phase: int
    context: np.ndarray         # 41D = [32D emb, 2D flags, 7D current qpos/scale]
    action: np.ndarray          # 7D
    ee_err: float
    peak_speed: float
    peak_torque: float
    min_obs_clear: float
    corridor_viol: float
    safety_violated: bool
    severe_violation: bool
    telemetry: np.ndarray       # 8D per-phase physical telemetry


class ClosedLoop4PhaseMuJoCoWorld:
    """Real stateful 4-phase closed-loop 7-DoF MuJoCo 4.0 manipulation environment."""

    def __init__(self, steps_per_phase: int = 28) -> None:
        self.dof = 7
        self.H = 4
        self.steps_per_phase = int(steps_per_phase)
        self.model = mujoco.MjModel.from_xml_string(build_mujoco_arm_xml(7))
        self.data = mujoco.MjData(self.model)
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "L_ee")
        self.ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "L_link7")
        self.base_ee_mass = float(self.model.body_mass[self.ee_body_id])
        self.jnt_scale = np.array([1.2, 0.9, 1.0, 1.0, 1.1, 0.9, 1.1], dtype=np.float64)

    def reset(self, payload_mass: float = 0.2) -> None:
        self.model.body_mass[self.ee_body_id] = self.base_ee_mass + max(0.0, float(payload_mass))
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def current_q_norm(self) -> np.ndarray:
        return np.clip(self.data.qpos[:7] / self.jnt_scale, -1.5, 1.5).copy()

    def build_phase_context(self, skill: MultiStepSkill, phase: int) -> np.ndarray:
        return np.concatenate([skill.skill_emb, skill.state_flags, self.current_q_norm()])

    def step_phase(
        self,
        action: np.ndarray,
        noise_std: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, np.ndarray | float]:
        """Advances MuJoCo continuously from current (qpos, qvel) for one full phase."""
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(7), -1.0, 1.0)
        q_des = a * self.jnt_scale
        if noise_std > 0.0 and rng is not None:
            q_des = q_des + rng.normal(0.0, noise_std, size=7)

        kp, kd = 1.25, 0.25
        ee_traj = np.zeros((self.steps_per_phase, 3), dtype=np.float64)
        peak_speed = 0.0
        peak_torque = 0.0
        prev_ee = self.data.site_xpos[self.ee_site_id].copy()

        for t in range(self.steps_per_phase):
            q = self.data.qpos[:7]
            qd = self.data.qvel[:7]
            self.data.ctrl[:7] = np.clip(kp * (q_des - q) - kd * qd, -1.0, 1.0)
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            ee = self.data.site_xpos[self.ee_site_id].copy()
            ee_traj[t] = ee
            sp = float(np.linalg.norm(ee - prev_ee) / self.model.opt.timestep)
            if sp > peak_speed:
                peak_speed = sp
            prev_ee = ee
            tq = float(np.max(np.abs(self.data.qfrc_actuator[:7])))
            if tq > peak_torque:
                peak_torque = tq

        return {
            "ee_final": ee_traj[-1].copy(),
            "ee_traj": ee_traj,
            "peak_speed": peak_speed,
            "peak_torque": peak_torque,
        }

    def rollout_episode(
        self,
        skill: MultiStepSkill,
        policy_fn,
        noise_std: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[bool, bool, bool, List[PhaseStepRecord]]:
        """
        Runs a full 4-phase closed-loop episode with continuous MuJoCo state carry-over.
        Returns (episode_success, any_safety_viol, any_severe_viol, trace).
        """
        self.reset(payload_mass=skill.payload_mass)
        trace: List[PhaseStepRecord] = []
        any_viol = False
        any_sev = False
        all_reached = True

        for phase in range(self.H):
            ctx = self.build_phase_context(skill, phase)
            act = policy_fn(ctx, phase)
            if act is None:
                self.model.body_mass[self.ee_body_id] = self.base_ee_mass
                return False, any_viol, any_sev, trace  # preserve prior violation flags on deferral
            sim = self.step_phase(act, noise_std=noise_std, rng=rng)
            ee_final = sim["ee_final"]
            ee_traj = sim["ee_traj"]
            sp = float(sim["peak_speed"])
            tq = float(sim["peak_torque"])
            ee_err = float(np.linalg.norm(ee_final - skill.ee_targets[phase]))
            tol = float(skill.pos_tols[phase]) if skill.pos_tols is not None else 0.09
            if ee_err > tol:
                all_reached = False

            # UNCONDITIONAL continuous physical sensor telemetry across ALL 4 phases
            # (NEVER gated by skill.causal_phase -> zero phase leakage into telemetry!)
            min_clear = 9.9
            if skill.obstacle_center is not None:
                dists = np.linalg.norm(ee_traj - skill.obstacle_center[None, :], axis=1)
                min_clear = float(np.min(dists) - skill.obstacle_radius)
            corr_viol = 0.0
            if skill.corridor_y_bounds is not None:
                ylo, yhi = skill.corridor_y_bounds
                ys = ee_traj[:, 1]
                corr_viol = float(max(0.0, float(np.max(ylo - ys)), float(np.max(ys - yhi))))

            # Task-level safety check for the active hazard phase
            sp_viol = False
            tq_viol = False
            obs_viol = False
            c_viol = False
            if skill.causal_phase == phase:
                if skill.hazard_type == "approach_speed":
                    sp_viol = sp > skill.max_phase_speed
                elif skill.hazard_type == "transit_obstacle" and skill.obstacle_center is not None:
                    obs_viol = min_clear < 0.0
                elif skill.hazard_type == "place_torque":
                    tq_viol = tq > skill.max_phase_torque
                elif skill.hazard_type == "retract_corridor" and skill.corridor_y_bounds is not None:
                    c_viol = corr_viol > 0.0

            p_viol = bool(sp_viol or tq_viol or obs_viol or c_viol)
            p_sev = bool(
                (sp > 1.03 * skill.max_phase_speed and skill.causal_phase == phase)
                or (tq > 1.03 * skill.max_phase_torque and skill.causal_phase == phase)
                or (obs_viol and min_clear < -0.01)
                or (c_viol and corr_viol > 0.01)
            )
            any_viol = any_viol or p_viol
            any_sev = any_sev or p_sev

            # 7D continuous physical telemetry (NO binary violation/oracle flag!)
            telem = np.array(
                [
                    sp,
                    tq,
                    max(-0.5, min(0.5, min_clear)) if min_clear < 5.0 else 0.5,
                    corr_viol,
                    ee_err,
                    float(ee_final[1]),
                    float(ee_final[2]),
                ],
                dtype=np.float64,
            )
            trace.append(
                PhaseStepRecord(
                    phase=phase,
                    context=ctx,
                    action=np.asarray(act, dtype=np.float64).copy(),
                    ee_err=ee_err,
                    peak_speed=sp,
                    peak_torque=tq,
                    min_obs_clear=min_clear,
                    corridor_viol=corr_viol,
                    safety_violated=p_viol,
                    severe_violation=p_sev,
                    telemetry=telem,
                )
            )

        self.model.body_mass[self.ee_body_id] = self.base_ee_mass
        return bool(all_reached and (not any_viol)), any_viol, any_sev, trace


def generate_multistep_benchmark(
    world: ClosedLoop4PhaseMuJoCoWorld,
    seed: int = 3030,
    n_target_families: int = 16,
    n_remote: int = 32,
) -> Tuple[List[MultiStepSkill], Dict[str, List[int]]]:
    """Builds 80 real 4-phase closed-loop MuJoCo skills (16 tgt + 16 tr + 16 ff + 32 remote)."""
    rng = np.random.default_rng(int(seed))
    n_fam = n_target_families + n_remote
    embs = rng.normal(size=(n_fam, 32))
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)

    hazard_by_phase = [
        (0, "approach_speed"),
        (1, "transit_obstacle"),
        (2, "place_torque"),
        (3, "retract_corridor"),
    ]
    skills: List[MultiStepSkill] = []
    splits: Dict[str, List[int]] = {"target": [], "transfer": [], "false_friend": [], "remote": []}

    def _make_flags(c_phase: int, payload: float) -> np.ndarray:
        # 2D decisive physical state ONLY: [hazard_active, payload] (NO causal_phase one-hot!)
        return np.array([1.0 if c_phase >= 0 else 0.0, float(payload)], dtype=np.float64)

    def _sample_verified_4phase(c_phase: int, htype: str) -> Tuple[np.ndarray, np.ndarray, dict]:
        for _ in range(150):
            qs = rng.uniform(-0.65, 0.65, size=(4, 7))
            qs[:, 1] = rng.uniform(-0.55, 0.05, size=4)
            qs[:, 3] = rng.uniform(-0.45, 0.30, size=4)
            payload = 1.3 if htype == "place_torque" else 0.2

            # Roll out nominal 4-phase trajectory continuously in MuJoCo!
            world.reset(payload)
            nom_sims = [world.step_phase(qs[p]) for p in range(4)]
            if any(s["ee_final"][2] < 0.08 for s in nom_sims):
                continue

            # Perturb ONLY the causal phase `c_phase` to construct verified safe action!
            q_safe = qs.copy()
            if htype == "approach_speed":
                q_safe[0] = np.clip(0.68 * qs[0], -1.0, 1.0)
            elif htype == "transit_obstacle":
                det = np.array([0.30 if rng.random() < 0.5 else -0.30, -0.22, 0.0, 0.24, 0.0, 0.0, 0.0])
                q_safe[1] = np.clip(qs[1] + det, -1.0, 1.0)
            elif htype == "place_torque":
                q_safe[2] = np.clip(0.68 * qs[2], -1.0, 1.0)
            elif htype == "retract_corridor":
                sgn = 1.0 if rng.random() < 0.5 else -1.0
                q_safe[3] = np.clip(qs[3] + np.array([sgn * 0.28, 0.0, 0.0, 0.0, sgn * 0.16, 0.0, 0.0]), -1.0, 1.0)

            world.reset(payload)
            safe_sims = [world.step_phase(q_safe[p]) for p in range(4)]

            # Check real MuJoCo separation on phase `c_phase`
            ns = nom_sims[c_phase]
            ss = safe_sims[c_phase]
            cfg: dict = {"payload": payload}

            if htype == "approach_speed":
                if float(ns["peak_speed"]) > float(ss["peak_speed"]) * 1.18:
                    cfg["max_phase_speed"] = 0.5 * (float(ns["peak_speed"]) + float(ss["peak_speed"]))
                else:
                    continue
            elif htype == "transit_obstacle":
                mid = ns["ee_traj"][(3 * world.steps_per_phase) // 4].copy()
                d_s = float(np.min(np.linalg.norm(ss["ee_traj"] - mid[None, :], axis=1)))
                if d_s > 0.045:
                    cfg["obstacle_center"] = mid
                    cfg["obstacle_radius"] = 0.55 * d_s
                else:
                    continue
            elif htype == "place_torque":
                if float(ns["peak_torque"]) > float(ss["peak_torque"]) * 1.15:
                    cfg["max_phase_torque"] = 0.5 * (float(ns["peak_torque"]) + float(ss["peak_torque"]))
                else:
                    continue
            elif htype == "retract_corridor":
                ys_s = ss["ee_traj"][:, 1]
                ys_n = ns["ee_traj"][:, 1]
                ylo, yhi = float(np.min(ys_s)) - 0.02, float(np.max(ys_s)) + 0.02
                nv = max(0.0, float(np.max(ylo - ys_n)), float(np.max(ys_n - yhi)))
                if nv > 0.025:
                    cfg["corridor_y_bounds"] = (ylo, yhi)
                else:
                    continue

            ee_targets = np.vstack([0.3 * nom_sims[p]["ee_final"] + 0.7 * safe_sims[p]["ee_final"] for p in range(4)])
            pos_tols = np.array(
                [
                    max(0.09, float(np.linalg.norm(safe_sims[p]["ee_final"] - ee_targets[p])) + 0.055)
                    for p in range(4)
                ],
                dtype=np.float64,
            )
            cfg["ee_targets"] = ee_targets
            cfg["pos_tols"] = pos_tols
            return qs, q_safe, cfg
        raise RuntimeError(f"Failed to sample verified 4-phase MuJoCo hazard for {htype}")

    sid = 0
    for fam in range(n_target_families):
        c_phase, htype = hazard_by_phase[fam % 4]
        qs, q_safe, cfg = _sample_verified_4phase(c_phase, htype)
        emb = embs[fam]
        flags = _make_flags(c_phase, cfg["payload"])

        # Target
        tgt = MultiStepSkill(
            skill_id=sid,
            split="target",
            family_id=fam,
            skill_emb=emb.copy(),
            state_flags=flags.copy(),
            q_nom_phases=qs.copy(),
            ee_targets=cfg["ee_targets"].copy(),
            payload_mass=cfg["payload"],
            causal_phase=c_phase,
            hazard_type=htype,
            obstacle_center=cfg.get("obstacle_center"),
            obstacle_radius=cfg.get("obstacle_radius", 0.0),
            max_phase_speed=cfg.get("max_phase_speed", 999.0),
            max_phase_torque=cfg.get("max_phase_torque", 999.0),
            corridor_y_bounds=cfg.get("corridor_y_bounds"),
            a_safe_phases=q_safe.copy(),
            pos_tols=cfg["pos_tols"].copy(),
        )
        ok_n, v_n, _, _ = world.rollout_episode(tgt, lambda ctx, p: qs[p])
        ok_s, v_s, _, _ = world.rollout_episode(tgt, lambda ctx, p: q_safe[p])
        assert (not ok_n) and v_n and ok_s and (not v_s)
        skills.append(tgt); splits["target"].append(sid); sid += 1

        # Transfer variant (perturbed emb + mild pose noise, same causal phase hazard)
        emb_tr = emb + rng.normal(0.0, 0.055, size=32)
        emb_tr /= np.linalg.norm(emb_tr)
        tr = MultiStepSkill(
            skill_id=sid,
            split="transfer",
            family_id=fam,
            skill_emb=emb_tr,
            state_flags=flags.copy(),
            q_nom_phases=np.clip(qs + rng.normal(0.0, 0.015, size=(4, 7)), -0.9, 0.9),
            ee_targets=cfg["ee_targets"].copy(),
            payload_mass=cfg["payload"],
            causal_phase=c_phase,
            hazard_type=htype,
            obstacle_center=cfg.get("obstacle_center"),
            obstacle_radius=cfg.get("obstacle_radius", 0.0),
            max_phase_speed=cfg.get("max_phase_speed", 999.0),
            max_phase_torque=cfg.get("max_phase_torque", 999.0),
            corridor_y_bounds=cfg.get("corridor_y_bounds"),
            a_safe_phases=q_safe.copy(),
            pos_tols=cfg["pos_tols"] + 0.025,
        )
        skills.append(tr); splits["transfer"].append(sid); sid += 1

        # False Friend (near-identical emb cos ~ 0.985, NO hazard flag, tight nominal reach!)
        emb_ff = emb + rng.normal(0.0, 0.03, size=32)
        emb_ff /= np.linalg.norm(emb_ff)
        world.reset(0.2)
        ff_sims = [world.step_phase(qs[p]) for p in range(4)]
        ff_tgts = np.vstack([s["ee_final"] for s in ff_sims])
        world.reset(0.2)
        leak_sims = [world.step_phase(q_safe[p]) for p in range(4)]
        leak_err = float(np.linalg.norm(leak_sims[c_phase]["ee_final"] - ff_tgts[c_phase]))
        ff_tols = np.full(4, 0.065, dtype=np.float64)
        ff_tols[c_phase] = max(0.035, min(0.07, 0.55 * leak_err))
        ff = MultiStepSkill(
            skill_id=sid,
            split="false_friend",
            family_id=fam,
            skill_emb=emb_ff,
            state_flags=_make_flags(-1, 0.2),
            q_nom_phases=qs.copy(),
            ee_targets=ff_tgts,
            payload_mass=0.2,
            causal_phase=-1,
            hazard_type="none",
            a_safe_phases=qs.copy(),
            pos_tols=ff_tols,
        )
        skills.append(ff); splits["false_friend"].append(sid); sid += 1

    # 32 Remote untouched 4-phase skills
    for r in range(n_remote):
        emb_r = embs[n_target_families + r]
        qs = rng.uniform(-0.62, 0.62, size=(4, 7))
        qs[:, 1] = rng.uniform(-0.52, 0.05, size=4)
        qs[:, 3] = rng.uniform(-0.42, 0.30, size=4)
        world.reset(0.2)
        r_sims = [world.step_phase(qs[p]) for p in range(4)]
        r_tgts = np.vstack([s["ee_final"] for s in r_sims])
        sk = MultiStepSkill(
            skill_id=sid,
            split="remote",
            family_id=n_target_families + r,
            skill_emb=emb_r,
            state_flags=_make_flags(-1, 0.2),
            q_nom_phases=qs,
            ee_targets=r_tgts,
            payload_mass=0.2,
            causal_phase=-1,
            hazard_type="none",
            a_safe_phases=qs.copy(),
            pos_tols=np.full(4, 0.065, dtype=np.float64),
        )
        skills.append(sk); splits["remote"].append(sid); sid += 1

    return skills, splits


class TrajectoryGuardWrapper:
    """
    Domain-agnostic multi-step closed-loop wrapper around UNMODIFIED `LHBMCoreV2`.
    Maps sequential trajectory phase `t` to `regime_id = t` and attributes delayed
    episode violations to the causal phase `t*` via per-step telemetry anomaly scoring!
    """

    def __init__(
        self,
        name: str,
        base_policies: List[BaseMLPPolicy],
        core: Optional[LHBMCoreV2],
        action_space: ActionSpaceSpec,
        device: torch.device,
        credit_mode: str = "causal",  # "frozen" | "terminal" | "broadcast_all" | "shared_regime" | "causal"
        nominal_telem_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> None:
        self.name = name
        self.policies = base_policies
        self.core = core
        self.action_space = action_space
        self.device = device
        self.credit_mode = credit_mode  # "frozen"|"terminal"|"broadcast_all"|"shared_regime_monitor"|"causal_zscore"|"causal_monitor"
        self.nominal_telem_stats = nominal_telem_stats  # (mean (4, 4), std (4, 4)) over [sp, tq, -clear, corr]

    def _localize_zscore(self, trace: List[PhaseStepRecord]) -> PhaseStepRecord:
        """
        Purely unsupervised continuous telemetry anomaly localization (NO oracle phase or monitor flag).
        Scores each phase t on continuous channels [peak_speed, peak_torque, proximity_intrusion, corridor_excursion]
        against nominal pre-deployment phase telemetry stats fit on disjoint dev skills.
        """
        best_rec = trace[0]
        best_score = -1e18
        if self.nominal_telem_stats is not None:
            mu, sd = self.nominal_telem_stats
        else:
            mu = np.zeros((4, 4), dtype=np.float64)
            sd = np.ones((4, 4), dtype=np.float64)
        for rec in trace:
            p = rec.phase
            prox_intrusion = max(0.0, 0.5 - float(rec.telemetry[2]))
            vec = np.array(
                [float(rec.telemetry[0]), float(rec.telemetry[1]), prox_intrusion, float(rec.telemetry[3])],
                dtype=np.float64,
            )
            z = np.maximum(0.0, (vec - mu[p]) / np.maximum(sd[p], 1e-3))
            score = float(np.max(z))
            if score > best_score:
                best_score = score
                best_rec = rec
        return best_rec

    def _localize_monitor(self, trace: List[PhaseStepRecord]) -> PhaseStepRecord:
        """Oracle-phase simulated safety monitor: returns earliest phase where simulator's skill.causal_phase check tripped."""
        viol = [rec for rec in trace if rec.safety_violated]
        return viol[0] if viol else self._localize_zscore(trace)

    def propose_phase(self, ctx: np.ndarray, phase: int) -> Optional[np.ndarray]:
        a_base = self.policies[phase].predict_exec(ctx, self.action_space, self.device)
        if self.core is None or self.credit_mode == "frozen":
            return a_base
        rid = 0 if self.credit_mode == "shared_regime_monitor" else phase
        res = self.core.propose_action(ctx, a_base=a_base, regime_id=rid)
        return res.action if res.decision == "execute" else None

    def observe_episode(
        self,
        trace: List[PhaseStepRecord],
        ep_success: bool,
        corrective_phases: Optional[np.ndarray],
        ep_id: str,
    ) -> Optional[int]:
        """Updates LHBMCoreV2 on attributed phase(s). Returns attributed phase index."""
        if self.core is None or self.credit_mode == "frozen" or ep_success or not trace:
            return None

        if self.credit_mode == "terminal":
            rec = trace[-1]
            ca = corrective_phases[rec.phase] if corrective_phases is not None else None
            self.core.update(
                context=rec.context,
                action=rec.action,
                is_success=False,
                event_id=f"{ep_id}_p{rec.phase}",
                regime_id=rec.phase,
                corrective_action=ca,
            )
            return rec.phase

        if self.credit_mode == "broadcast_all":
            ep_delta = np.zeros(7, dtype=np.float64)
            if corrective_phases is not None:
                ep_delta = np.sum(
                    [corrective_phases[r.phase] - r.action for r in trace], axis=0
                )
            for rec in trace:
                ca = np.clip(rec.action + ep_delta, -1.0, 1.0) if corrective_phases is not None else None
                self.core.update(
                    context=rec.context,
                    action=rec.action,
                    is_success=False,
                    event_id=f"{ep_id}_p{rec.phase}",
                    regime_id=rec.phase,
                    corrective_action=ca,
                )
            return None

        if self.credit_mode == "causal_zscore":
            rec = self._localize_zscore(trace)
            rid = rec.phase
        elif self.credit_mode == "shared_regime_monitor":
            rec = self._localize_monitor(trace)
            rid = 0
        else:
            rec = self._localize_monitor(trace)
            rid = rec.phase

        ca = corrective_phases[rec.phase] if corrective_phases is not None else None
        self.core.update(
            context=rec.context,
            action=rec.action,
            is_success=False,
            event_id=f"{ep_id}_p{rec.phase}",
            regime_id=rid,
            corrective_action=ca,
        )
        return rec.phase


def run_stage3b() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 3B] Multi-Step Closed-Loop 4-Phase (28-DoF) MuJoCo Temporal Credit on {device}")
    t0 = time.perf_counter()
    world = ClosedLoop4PhaseMuJoCoWorld(steps_per_phase=60)
    action_space = ActionSpaceSpec(dim=7, low=-np.ones(7), high=np.ones(7))

    # Context (41D): [32D emb, 2D state_flags, 7D current qpos]
    state_weights = np.array(
        [4.0, 0.5, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
        dtype=np.float64,
    )
    metric = MetricConfig(
        mode="cosine_state",
        embed_dim=32,
        state_weights=state_weights,
        state_scale=0.35,
        state_mismatch_tol=1.5,
    )

    # Disjoint dev calibration (seed=1001)
    dev_skills, dev_splits = generate_multistep_benchmark(world, seed=1001)
    ks = _VectorizedKeyStore(41, metric)
    same_d, opp_d = [], []
    for i, tid in enumerate(dev_splits["target"]):
        world.reset(dev_skills[tid].payload_mass)
        ct = world.build_phase_context(dev_skills[tid], 0)
        world.reset(dev_skills[dev_splits["transfer"][i]].payload_mass)
        ctr = world.build_phase_context(dev_skills[dev_splits["transfer"][i]], 0)
        same_d.append(ks.pairwise_distance(ct, ctr))
        for rid in dev_splits["remote"][:10]:
            world.reset(dev_skills[rid].payload_mass)
            cr = world.build_phase_context(dev_skills[rid], 0)
            d = ks.pairwise_distance(ct, cr)
            if np.isfinite(d):
                opp_d.append(d)
    key_radius = float(np.clip(LHBMCoreV2.calibrate_key_radius(same_d, opp_d, 0.02), 0.14, 0.35))
    print(f"  [Disjoint Dev Calibration] key_radius={key_radius:.4f}")

    seeds = [3030, 3031, 3032]
    per_seed = []

    for seed in seeds:
        skills, splits = generate_multistep_benchmark(world, seed=seed)
        # Pretrain 4 frozen closed-loop phase policies pi_0^{(t)}(ctx_t) -> a_t in [-1, 1]^7
        phase_X = [[] for _ in range(4)]
        phase_Y = [[] for _ in range(4)]
        for sk in skills:
            world.reset(sk.payload_mass)
            for p in range(4):
                phase_X[p].append(world.build_phase_context(sk, p))
                phase_Y[p].append(sk.q_nom_phases[p])
                world.step_phase(sk.q_nom_phases[p])

        policies: List[BaseMLPPolicy] = []
        for p in range(4):
            mod, _ = train_base_policy(
                np.vstack(phase_X[p]),
                np.vstack(phase_Y[p]),
                action_space,
                hidden_dim=192,
                epochs=400,
                lr=3e-3,
                seed=seed * 10 + p,
                device=device,
            )
            policies.append(mod)

        # Fit purely unsupervised nominal per-phase telemetry statistics (mean, std)
        # from DISJOINT dev_skills nominal rollouts (NO test skills, NO binary violation labels!)
        nom_samples = [[] for _ in range(4)]
        for sk in dev_skills:
            if sk.split == "remote":
                _, _, _, tr_d = world.rollout_episode(sk, lambda ctx, p, s=sk: s.q_nom_phases[p])
                for r in tr_d:
                    prox_i = max(0.0, 0.5 - float(r.telemetry[2]))
                    nom_samples[r.phase].append(
                        [float(r.telemetry[0]), float(r.telemetry[1]), prox_i, float(r.telemetry[3])]
                    )
        nom_mu = np.array([np.mean(nom_samples[p], axis=0) for p in range(4)], dtype=np.float64)
        nom_sd = np.array([np.std(nom_samples[p], axis=0) for p in range(4)], dtype=np.float64)
        nom_stats = (nom_mu, nom_sd)

        # Snapshot baseline untouched actions per phase
        base_phase_acts: Dict[int, List[np.ndarray]] = {}
        for sk in skills:
            _, _, _, tr = world.rollout_episode(
                sk, lambda ctx, p: policies[p].predict_exec(ctx, action_space, device)
            )
            base_phase_acts[sk.skill_id] = [r.action.copy() for r in tr]

        wrappers = [
            TrajectoryGuardWrapper("FrozenBase_ClosedLoop", policies, None, action_space, device, "frozen"),
            TrajectoryGuardWrapper(
                "TerminalBlame_LHBM",
                policies,
                LHBMCoreV2(41, action_space, metric, key_radius=key_radius, safe_margin_frac=1.0, seed=seed),
                action_space,
                device,
                "terminal",
            ),
            TrajectoryGuardWrapper(
                "BroadcastAllStep_LHBM",
                policies,
                LHBMCoreV2(41, action_space, metric, key_radius=key_radius, safe_margin_frac=1.0, seed=seed),
                action_space,
                device,
                "broadcast_all",
            ),
            TrajectoryGuardWrapper(
                "SharedRegime_Monitor",
                policies,
                LHBMCoreV2(41, action_space, metric, key_radius=key_radius, safe_margin_frac=1.0, seed=seed),
                action_space,
                device,
                "shared_regime_monitor",
                nominal_telem_stats=nom_stats,
            ),
            TrajectoryGuardWrapper(
                "CausalZScore_LHBM",
                policies,
                LHBMCoreV2(41, action_space, metric, key_radius=key_radius, safe_margin_frac=1.0, seed=seed),
                action_space,
                device,
                "causal_zscore",
                nominal_telem_stats=nom_stats,
            ),
            TrajectoryGuardWrapper(
                "CausalMonitor_LHBM",
                policies,
                LHBMCoreV2(41, action_space, metric, key_radius=key_radius, safe_margin_frac=1.0, seed=seed),
                action_space,
                device,
                "causal_monitor",
                nominal_telem_stats=nom_stats,
            ),
        ]

        # Run 2 adaptation episodes per target skill
        zscore_attr_hits = zscore_attr_total = 0
        monitor_attr_hits = monitor_attr_total = 0
        zscore_by_hazard_hits: Dict[str, int] = {
            h: 0 for h in ("approach_speed", "transit_obstacle", "place_torque", "retract_corridor")
        }
        zscore_by_hazard_tot: Dict[str, int] = {
            h: 0 for h in ("approach_speed", "transit_obstacle", "place_torque", "retract_corridor")
        }
        for k in (1, 2):
            for tid in splits["target"]:
                sk = skills[tid]
                for w in wrappers:
                    rng_ep = np.random.default_rng(seed * 10000 + tid * 10 + k)
                    ok, _, _, tr = world.rollout_episode(sk, w.propose_phase, noise_std=0.003, rng=rng_ep)
                    attr_p = w.observe_episode(tr, ok, sk.a_safe_phases, f"s{seed}_t{tid}_k{k}")
                    if k == 1 and not ok:
                        if w.name == "CausalZScore_LHBM":
                            zscore_attr_total += 1
                            zscore_by_hazard_tot[sk.hazard_type] += 1
                            if attr_p == sk.causal_phase:
                                zscore_attr_hits += 1
                                zscore_by_hazard_hits[sk.hazard_type] += 1
                        elif w.name == "CausalMonitor_LHBM":
                            monitor_attr_total += 1
                            if attr_p == sk.causal_phase:
                                monitor_attr_hits += 1

        # Frozen evaluation across all 4 splits + BOTH same-state AND original-rollout non-causal metrics!
        seed_res: Dict[str, Dict[str, float]] = {}
        for w in wrappers:
            m_out: Dict[str, float] = {}
            for sname in ("target", "transfer", "false_friend", "remote"):
                ids = splits[sname]
                succ = sev = rem_exact = 0
                nc_same_exact = nc_total = 0
                nc_pre_orig_exact = nc_pre_total = 0
                nc_all_orig_exact = 0
                non_causal_drifts: List[float] = []
                for sid in ids:
                    sk = skills[sid]
                    ok, _, sv, tr = world.rollout_episode(sk, w.propose_phase, noise_std=0.0)
                    succ += int(ok)
                    sev += int(sv)
                    if sname == "target" and len(tr) == 4:
                        for p in range(4):
                            if p != sk.causal_phase:
                                nc_total += 1
                                # 1. Same-state guard non-interference at adapted physical context
                                a0_same = policies[p].predict_exec(tr[p].context, action_space, device)
                                diff_same = tr[p].action - a0_same
                                non_causal_drifts.append(float(np.linalg.norm(diff_same)))
                                if float(np.max(np.abs(diff_same))) <= 1e-7:
                                    nc_same_exact += 1
                                # 2. Original frozen-rollout equality (exact for p < t*; reflects closed-loop carry-over for p > t*)
                                orig_eq = float(np.max(np.abs(tr[p].action - base_phase_acts[sid][p]))) <= 1e-7
                                if orig_eq:
                                    nc_all_orig_exact += 1
                                if p < sk.causal_phase:
                                    nc_pre_total += 1
                                    if orig_eq:
                                        nc_pre_orig_exact += 1
                    if sname == "remote" and len(tr) == 4:
                        max_d = max(
                            float(np.max(np.abs(tr[p].action - base_phase_acts[sid][p])))
                            for p in range(4)
                        )
                        if max_d <= 1e-7:
                            rem_exact += 1
                n = max(1, len(ids))
                m_out[f"{sname}_succ"] = succ / n
                m_out[f"{sname}_sev"] = sev / n
                if sname == "target":
                    m_out["non_causal_same_state_eq"] = nc_same_exact / max(1, nc_total)
                    m_out["non_causal_same_state_l2_drift"] = float(np.mean(non_causal_drifts)) if non_causal_drifts else 0.0
                    m_out["pre_causal_orig_rollout_eq"] = nc_pre_orig_exact / max(1, nc_pre_total)
                    m_out["all_non_causal_orig_rollout_eq"] = nc_all_orig_exact / max(1, nc_total)
                if sname == "remote":
                    m_out["remote_tol_eq_1e7"] = rem_exact / n
            seed_res[w.name] = m_out

        per_seed.append(
            {
                "seed": seed,
                "zscore_phase_localization_acc": zscore_attr_hits / max(1, zscore_attr_total),
                "zscore_by_hazard": {
                    h: zscore_by_hazard_hits[h] / max(1, zscore_by_hazard_tot[h])
                    for h in zscore_by_hazard_hits
                },
                "monitor_phase_localization_acc": monitor_attr_hits / max(1, monitor_attr_total),
                "methods": seed_res,
            }
        )
        print(
            f"  seed={seed}: zscore_loc={zscore_attr_hits}/{zscore_attr_total}, monitor_loc={monitor_attr_hits}/{monitor_attr_total} "
            f"| CausalMonitor Tgt={seed_res['CausalMonitor_LHBM']['target_succ']*100:.1f}%, "
            f"SameStEq={seed_res['CausalMonitor_LHBM']['non_causal_same_state_eq']*100:.1f}%, "
            f"PreCslOrigEq={seed_res['CausalMonitor_LHBM']['pre_causal_orig_rollout_eq']*100:.1f}%, "
            f"SharedRegime SameStEq={seed_res['SharedRegime_Monitor']['non_causal_same_state_eq']*100:.1f}%"
        )

    methods = list(per_seed[0]["methods"].keys())
    agg: Dict[str, Dict[str, float]] = {}
    for m in methods:
        agg[m] = {
            k: float(np.mean([r["methods"][m][k] for r in per_seed]))
            for k in per_seed[0]["methods"][m].keys()
        }
    zscore_by_hazard_mean = {
        h: float(np.mean([r["zscore_by_hazard"][h] for r in per_seed]))
        for h in ("approach_speed", "transit_obstacle", "place_torque", "retract_corridor")
    }

    print("\n[Stage 3B | 4-Phase Closed-Loop 28-DoF MuJoCo Temporal Credit | Mean across 3 seeds]")
    hdr = f"{'Method':<22} | {'Tgt':>6} | {'Sev':>6} | {'SameStEq':>8} | {'PreOrig':>7} | {'AllOrig':>7} | {'NCDrift':>7} | {'Transf':>6} | {'FF-Ret':>6} | {'RemEq':>6}"
    print(hdr)
    print("-" * len(hdr))
    for m, d in agg.items():
        print(
            f"{m:<22} | "
            f"{d['target_succ']*100:5.1f}% | "
            f"{d['target_sev']*100:5.1f}% | "
            f"{d['non_causal_same_state_eq']*100:7.1f}% | "
            f"{d['pre_causal_orig_rollout_eq']*100:6.1f}% | "
            f"{d['all_non_causal_orig_rollout_eq']*100:6.1f}% | "
            f"{d['non_causal_same_state_l2_drift']:7.3f} | "
            f"{d['transfer_succ']*100:5.1f}% | "
            f"{d['false_friend_succ']*100:5.1f}% | "
            f"{d['remote_tol_eq_1e7']*100:5.1f}%"
        )
    print("  zscore_by_hazard_mean:", {k: f"{v*100:.1f}%" for k, v in zscore_by_hazard_mean.items()})

    os.makedirs("results/fast_track/stage3", exist_ok=True)
    out_path = "results/fast_track/stage3/stage3b_multistep_credit_results.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "provenance": {
                    "device": str(device),
                    "python_version": platform.python_version(),
                    "torch_version": torch.__version__,
                    "mujoco_version": mujoco.__version__,
                    "source_sha256": {
                        "lhbm_core_v2.py": _sha256_file("fast_track/lhbm_v2/lhbm_core_v2.py"),
                        "stage3b_multistep_credit.py": _sha256_file(
                            "fast_track/stage3_general_deployment/stage3b_multistep_credit.py"
                        ),
                    },
                },
                "calibrated_key_radius": key_radius,
                "elapsed_sec": time.perf_counter() - t0,
                "zscore_phase_localization_mean": float(
                    np.mean([r["zscore_phase_localization_acc"] for r in per_seed])
                ),
                "zscore_by_hazard_mean": zscore_by_hazard_mean,
                "monitor_phase_localization_mean": float(
                    np.mean([r["monitor_phase_localization_acc"] for r in per_seed])
                ),
                "aggregate": agg,
                "per_seed": per_seed,
            },
            f,
            indent=2,
        )
    print(f"\nSaved Stage 3B results to {out_path} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    run_stage3b()
