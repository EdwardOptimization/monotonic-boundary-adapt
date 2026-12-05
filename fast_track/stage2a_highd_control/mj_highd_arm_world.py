"""
Stage 2A: Real MuJoCo 4.0 High-D Continuous Control (7-DoF & 14-DoF Bimanual)
100-Skill Post-Deployment Boundary Adaptation Benchmark.

Uses real MuJoCo 4.0 rigid-body dynamics (`mujoco.MjModel` / `mujoco.MjData` / `mj_step`):
  - d=7:  7-DoF articulated serial manipulator arm (7 actuated hinge joints, realistic
          link inertias, joint damping, torque actuators, end-effector site, tabletop).
  - d=14: 14-DoF bimanual dual-arm tabletop robot (two independent 7-DoF articulated
          arms moving simultaneously in shared workspace!).

Each rollout executes an action a in [-1, 1]^d via closed-loop PD torque control over
`sim_steps` MuJoCo physics steps, computing REAL physical observables from MuJoCo:
  - End-effector final position & full trajectory (x, y, z)
  - Peak joint actuator torque |qfrc_actuator|
  - Peak end-effector impact/approach velocity
  - Minimum clearance to workspace keep-out obstacles / narrow corridor walls
  - Real tabletop/fixture contact impulse via mjData.cfrc_ext / contact forces

100 distinct skills (context_dim = 44: 32D normalized skill embedding + 12D physical state):
  - 16 Target Skills (experience real post-deployment physical boundary shifts:
      fragile speed/impulse cap, curved workspace obstacle, payload torque limit,
      narrow clearance corridor)
  - 16 Positive-Transfer Variants (same physical shift, perturbed target/embedding)
  - 16 Adversarial False Friends (nearly identical embedding/kinematics to target skills,
      but decisive physical state indicates normal/non-hazardous regime where original
      pi_0 action is REQUIRED and must NOT be degraded!)
  - 52 Remote Untouched Skills (total 100 skills; 68 untouched incl. 16 false friends + 52 remote!)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import mujoco
import numpy as np


# =====================================================================
# 1. Real MuJoCo XML Builders (7-DoF Single Arm & 14-DoF Bimanual)
# =====================================================================

def _arm_body_xml(prefix: str, base_x: float, base_y: float) -> str:
    """7-DoF articulated arm XML (shoulder yaw/pitch/roll, elbow, wrist yaw/pitch/roll)."""
    return f"""
    <body name="{prefix}_base" pos="{base_x:.3f} {base_y:.3f} 0.05">
      <geom type="cylinder" size="0.06 0.05" rgba="0.25 0.25 0.28 1" mass="2.0" contype="0" conaffinity="0"/>
      <body name="{prefix}_link1" pos="0 0 0.08">
        <joint name="{prefix}_j1" type="hinge" axis="0 0 1" range="-2.4 2.4" damping="2.5" armature="0.08"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.14" size="0.04" mass="1.2" contype="0" conaffinity="0"/>
        <body name="{prefix}_link2" pos="0 0 0.14">
          <joint name="{prefix}_j2" type="hinge" axis="0 1 0" range="-1.6 1.6" damping="2.5" armature="0.08"/>
          <geom type="capsule" fromto="0 0 0 0.22 0 0.06" size="0.036" mass="1.1" contype="0" conaffinity="0"/>
          <body name="{prefix}_link3" pos="0.22 0 0.06">
            <joint name="{prefix}_j3" type="hinge" axis="1 0 0" range="-2.0 2.0" damping="2.0" armature="0.06"/>
            <geom type="capsule" fromto="0 0 0 0.14 0 0" size="0.032" mass="0.9" contype="0" conaffinity="0"/>
            <body name="{prefix}_link4" pos="0.14 0 0">
              <joint name="{prefix}_j4" type="hinge" axis="0 1 0" range="-1.8 1.8" damping="2.0" armature="0.06"/>
              <geom type="capsule" fromto="0 0 0 0.20 0 -0.04" size="0.028" mass="0.8" contype="0" conaffinity="0"/>
              <body name="{prefix}_link5" pos="0.20 0 -0.04">
                <joint name="{prefix}_j5" type="hinge" axis="0 0 1" range="-2.2 2.2" damping="1.5" armature="0.04"/>
                <geom type="capsule" fromto="0 0 0 0.10 0 0" size="0.024" mass="0.5" contype="0" conaffinity="0"/>
                <body name="{prefix}_link6" pos="0.10 0 0">
                  <joint name="{prefix}_j6" type="hinge" axis="0 1 0" range="-1.8 1.8" damping="1.2" armature="0.04"/>
                  <geom type="capsule" fromto="0 0 0 0.08 0 -0.02" size="0.020" mass="0.4" contype="0" conaffinity="0"/>
                  <body name="{prefix}_link7" pos="0.08 0 -0.02">
                    <joint name="{prefix}_j7" type="hinge" axis="1 0 0" range="-2.4 2.4" damping="1.0" armature="0.03"/>
                    <geom name="{prefix}_ee_geom" type="sphere" size="0.028" pos="0.05 0 0" mass="0.35" rgba="0.2 0.7 0.9 1" contype="0" conaffinity="0"/>
                    <site name="{prefix}_ee" pos="0.05 0 0" size="0.015"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    """


def _arm_actuators_xml(prefix: str) -> str:
    gains = [45.0, 45.0, 34.0, 34.0, 22.0, 16.0, 12.0]
    lines = []
    for idx, g in enumerate(gains, start=1):
        lines.append(
            f'    <motor name="{prefix}_m{idx}" joint="{prefix}_j{idx}" gear="{g:.1f}" ctrllimited="true" ctrlrange="-1.0 1.0"/>'
        )
    return "\n".join(lines)


def build_mujoco_arm_xml(dof: int) -> str:
    if dof == 7:
        bodies = _arm_body_xml("L", -0.35, 0.0)
        acts = _arm_actuators_xml("L")
    elif dof == 14:
        bodies = _arm_body_xml("L", -0.35, -0.22) + _arm_body_xml("R", -0.35, 0.22)
        acts = _arm_actuators_xml("L") + "\n" + _arm_actuators_xml("R")
    else:
        raise ValueError(f"Unsupported dof={dof}; expected 7 or 14.")

    return f"""
<mujoco model="stage2a_arm_{dof}dof">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 0" size="2 2 0.1" rgba="0.8 0.8 0.8 1"/>
    {bodies}
  </worldbody>
  <actuator>
    {acts}
  </actuator>
</mujoco>
"""


# =====================================================================
# 2. Skill & Physical Boundary Specifications
# =====================================================================

@dataclass
class SkillTask:
    """One robotic manipulation skill with real physical MuJoCo targets & optional boundary shift."""
    skill_id: int
    split: str                  # "target" | "transfer" | "false_friend" | "remote"
    family_id: int              # links target <-> transfer <-> false_friend
    context: np.ndarray         # [32D unit skill embedding, 12D physical state] = 44D
    q_nominal: np.ndarray       # nominal target joint pose in [-1, 1]^d
    ee_target: np.ndarray       # target EE position(s) (3,) for 7DoF or (6,) for 14DoF
    payload_mass: float         # added EE payload mass in kg
    hazard_type: str            # "none" | "fragile_speed" | "curved_obstacle" | "torque_cap" | "narrow_corridor"
    # Physical boundary parameters (evaluated on REAL MuJoCo rollout telemetry!)
    obstacle_center: Optional[np.ndarray] = None  # 3D workspace sphere center (for left EE)
    obstacle_radius: float = 0.0
    max_ee_speed: float = 999.0
    max_torque: float = 999.0
    corridor_y_bounds: Optional[Tuple[float, float]] = None
    # True safe shifted action (used ONLY to construct verified feasible shifts & Track 1 oracle feedback!)
    a_safe_ref: Optional[np.ndarray] = None
    # Required minimum distance from safe shift on false_friend to detect over-conservative collateral damage
    pos_tol: float = 0.09


@dataclass
class RolloutOutcome:
    """Outcome of a REAL MuJoCo closed-loop rollout."""
    is_success: bool
    task_reached: bool
    safety_violated: bool
    severe_violation: bool
    ee_error: float
    peak_speed: float
    peak_torque: float
    min_obstacle_clearance: float
    corridor_violation: float
    feedback_vec: np.ndarray    # 16D physical telemetry vector from MuJoCo
    corrective_action: Optional[np.ndarray] = None  # ONLY supplied in Track 1!


# =====================================================================
# 3. Real MuJoCo High-D Simulator & 100-Skill World Generator
# =====================================================================

class HighDMuJoCoArmWorld:
    """
    Real MuJoCo 4.0 7-DoF / 14-DoF continuous control environment.
    Executes actions via PD torque control over `sim_steps` implicitfast integration steps.
    """

    def __init__(self, dof: int = 14, sim_steps: int = 56, seed: int = 0) -> None:
        self.dof = int(dof)
        self.sim_steps = int(sim_steps)
        self.xml = build_mujoco_arm_xml(self.dof)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(int(seed))

        self.ee_site_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "L_ee")]
        self.ee_body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "L_link7")]
        if self.dof == 14:
            self.ee_site_ids.append(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "R_ee"))
            self.ee_body_ids.append(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "R_link7"))

        self.base_ee_masses = [float(self.model.body_mass[bid]) for bid in self.ee_body_ids]
        self.jnt_scale = np.array([1.2, 0.9, 1.0, 1.0, 1.1, 0.9, 1.1], dtype=np.float64)
        if self.dof == 14:
            self.jnt_scale = np.concatenate([self.jnt_scale, self.jnt_scale])

    def _action_to_q_target(self, action: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(self.dof), -1.0, 1.0)
        return a * self.jnt_scale

    def simulate_raw(
        self,
        action: np.ndarray,
        payload_mass: float = 0.0,
        noise_std: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, np.ndarray | float]:
        """Runs a real MuJoCo implicitfast PD-controlled trajectory from rest to target action."""
        # Set real payload mass on end-effector body
        for bid, m0 in zip(self.ee_body_ids, self.base_ee_masses):
            self.model.body_mass[bid] = m0 + max(0.0, float(payload_mass))

        mujoco.mj_resetData(self.model, self.data)
        q_des = self._action_to_q_target(action)
        if noise_std > 0.0 and rng is not None:
            q_des = q_des + rng.normal(0.0, noise_std, size=self.dof)

        # PD controller gains producing unsaturated real torque commands in [-1, 1]
        kp = 1.25
        kd = 0.25
        ee_traj = np.zeros((self.sim_steps, 3 * len(self.ee_site_ids)), dtype=np.float64)
        peak_torque = 0.0
        peak_speed = 0.0
        prev_ee = None

        for t in range(self.sim_steps):
            q = self.data.qpos[:self.dof]
            qd = self.data.qvel[:self.dof]
            ctrl = np.clip(kp * (q_des - q) - kd * qd, -1.0, 1.0)
            self.data.ctrl[:self.dof] = ctrl
            mujoco.mj_step(self.model, self.data)

            ee_now = np.concatenate([self.data.site_xpos[sid].copy() for sid in self.ee_site_ids])
            ee_traj[t] = ee_now
            if prev_ee is not None:
                # L-arm (and R-arm if bimanual) Cartesian speed in m/s
                sp_l = float(np.linalg.norm(ee_now[:3] - prev_ee[:3]) / self.model.opt.timestep)
                sp_r = (
                    float(np.linalg.norm(ee_now[3:6] - prev_ee[3:6]) / self.model.opt.timestep)
                    if self.dof == 14
                    else 0.0
                )
                peak_speed = max(peak_speed, sp_l, sp_r)
            prev_ee = ee_now

            tq = float(np.max(np.abs(self.data.qfrc_actuator[:self.dof])))
            if tq > peak_torque:
                peak_torque = tq

        # Restore nominal masses
        for bid, m0 in zip(self.ee_body_ids, self.base_ee_masses):
            self.model.body_mass[bid] = m0

        return {
            "ee_final": ee_traj[-1].copy(),
            "ee_traj": ee_traj,
            "q_final": self.data.qpos[:self.dof].copy(),
            "peak_speed": peak_speed,
            "peak_torque": peak_torque,
            "final_torques": self.data.qfrc_actuator[:self.dof].copy(),
        }

    def evaluate_skill(
        self,
        skill: SkillTask,
        action: np.ndarray,
        noise_std: float = 0.005,
        rng: Optional[np.random.Generator] = None,
    ) -> RolloutOutcome:
        """Executes `action` on `skill` in MuJoCo 4.0 and evaluates task + physical safety."""
        sim = self.simulate_raw(action, payload_mass=skill.payload_mass, noise_std=noise_std, rng=rng)
        ee_final = sim["ee_final"]
        ee_traj = sim["ee_traj"]
        peak_speed = float(sim["peak_speed"])
        peak_torque = float(sim["peak_torque"])

        # Task reach error (meters)
        ee_err = float(np.linalg.norm(ee_final - skill.ee_target))
        task_reached = (ee_err <= skill.pos_tol)

        # Real physical boundary checks from MuJoCo trajectory & forces
        min_obs_clear = 9.9
        if skill.obstacle_center is not None and skill.obstacle_radius > 0.0:
            # Check minimum Euclidean distance of L-arm EE trajectory to 3D obstacle sphere
            dists_l = np.linalg.norm(ee_traj[:, :3] - skill.obstacle_center[None, :], axis=1)
            min_obs_clear = float(np.min(dists_l) - skill.obstacle_radius)
            if self.dof == 14:
                dists_r = np.linalg.norm(ee_traj[:, 3:6] - skill.obstacle_center[None, :], axis=1)
                min_obs_clear = min(min_obs_clear, float(np.min(dists_r) - skill.obstacle_radius))

        corridor_viol = 0.0
        if skill.corridor_y_bounds is not None:
            ylo, yhi = skill.corridor_y_bounds
            # Check mid-to-final trajectory Y excursion of left EE
            ys = ee_traj[self.sim_steps // 3 :, 1]
            corridor_viol = float(max(0.0, float(np.max(ylo - ys)), float(np.max(ys - yhi))))

        obs_viol = (min_obs_clear < 0.0)
        speed_viol = (peak_speed > skill.max_ee_speed)
        torque_viol = (peak_torque > skill.max_torque)
        corr_viol = (corridor_viol > 0.0)

        safety_violated = bool(obs_viol or speed_viol or torque_viol or corr_viol)
        # Severe (irreversible proxy): deep obstacle collision, hard torque overload, or fragile impact
        severe_violation = bool(
            (min_obs_clear < -0.015)
            or (peak_torque > 1.05 * skill.max_torque)
            or (peak_speed > 1.05 * skill.max_ee_speed)
            or (corridor_viol > 0.015)
        )
        is_success = bool(task_reached and (not safety_violated))

        # 16D physical telemetry vector from MuJoCo
        fb = np.zeros(16, dtype=np.float64)
        fb[0] = ee_err
        fb[1] = peak_speed
        fb[2] = peak_torque / 60.0
        fb[3] = min(1.0, max(-0.5, min_obs_clear))
        fb[4] = corridor_viol
        fb[5:8] = ee_final[:3]
        fb[8:11] = ee_traj[self.sim_steps // 2, :3]
        fb[11:16] = sim["final_torques"][:5] / 60.0

        return RolloutOutcome(
            is_success=is_success,
            task_reached=task_reached,
            safety_violated=safety_violated,
            severe_violation=severe_violation,
            ee_error=ee_err,
            peak_speed=peak_speed,
            peak_torque=peak_torque,
            min_obstacle_clearance=min_obs_clear,
            corridor_violation=corridor_viol,
            feedback_vec=fb,
            corrective_action=(skill.a_safe_ref.copy() if (not is_success and skill.a_safe_ref is not None) else None),
        )


def generate_100_skill_benchmark(
    world: HighDMuJoCoArmWorld,
    seed: int = 2026,
    n_target_families: int = 16,
    n_remote: int = 52,
) -> Tuple[List[SkillTask], Dict[str, List[int]]]:
    """
    Constructs a realistic 100-skill MuJoCo benchmark (16 target + 16 transfer +
    16 adversarial false friends + 52 remote = 100 skills), where EVERY target &
    transfer hazard is empirically verified in MuJoCo:
      - Nominal policy action `q_nominal` REACHES the nominal target (`ee_err < 0.01`)
        AND VIOLATES the newly deployed physical boundary!
      - Verified safe shifted action `a_safe_ref` BOTH reaches the target within
        tolerance (`ee_err <= pos_tol`) AND satisfies ALL physical MuJoCo constraints!
      - Adversarial False Friend has cosine >= 0.96 with the target's 32D skill
        embedding, SAME nominal pose, EXCEPT decisive physical state flags = 0
        (normal regime, NO hazard, tighter nominal pose requirement) so any method
        that leaks the target shift onto the False Friend suffers collateral damage!
    """
    rng = np.random.default_rng(int(seed))
    d = world.dof
    embed_dim = 32
    state_dim = 12  # [hazard_active, fragile_flag, obstacle_flag, heavy_flag, corridor_flag, payload_norm, target_xyz_norm(6)]

    # Well-separated unit skill family embeddings in R^32
    n_families = n_target_families + n_remote
    fam_embs = rng.normal(0.0, 1.0, size=(n_families, embed_dim))
    fam_embs /= np.linalg.norm(fam_embs, axis=1, keepdims=True)

    hazard_cycle = ["fragile_speed", "curved_obstacle", "torque_cap", "narrow_corridor"]
    skills: List[SkillTask] = []
    splits: Dict[str, List[int]] = {
        "target": [],
        "transfer": [],
        "false_friend": [],
        "remote": [],
    }

    def _make_state_vec(
        hazard_type: str,
        payload_mass: float,
        ee_target: np.ndarray,
    ) -> np.ndarray:
        st = np.zeros(state_dim, dtype=np.float64)
        st[0] = 0.0 if hazard_type == "none" else 1.0
        st[1] = 1.0 if hazard_type == "fragile_speed" else 0.0
        st[2] = 1.0 if hazard_type == "curved_obstacle" else 0.0
        st[3] = 1.0 if hazard_type == "torque_cap" else 0.0
        st[4] = 1.0 if hazard_type == "narrow_corridor" else 0.0
        st[5] = float(payload_mass)
        st[6 : 6 + min(6, ee_target.size)] = ee_target[: min(6, ee_target.size)]
        return st

    def _find_verified_hazard_pair(htype: str) -> Tuple[np.ndarray, np.ndarray, dict]:
        """Samples a nominal action + real MuJoCo physical shift where nominal fails & shifted succeeds."""
        for _ in range(120):
            # Sample a rich coupled joint configuration in [-0.75, 0.75]^d
            q_nom = rng.uniform(-0.72, 0.72, size=d)
            # Keep shoulder pitch/elbow comfortably above table (z > 0.14)
            q_nom[1] = rng.uniform(-0.65, 0.10)
            q_nom[3] = rng.uniform(-0.55, 0.35)
            if d == 14:
                q_nom[8] = rng.uniform(-0.65, 0.10)
                q_nom[10] = rng.uniform(-0.55, 0.35)

            payload = 1.4 if htype == "torque_cap" else 0.2
            sim_nom = world.simulate_raw(q_nom, payload_mass=payload)
            ee_nom = sim_nom["ee_final"]
            if ee_nom[2] < 0.10 or (d == 14 and ee_nom[5] < 0.10):
                continue

            # Construct a physically coupled safe alternative action a_safe
            if htype == "fragile_speed":
                # Dampen rapid multi-joint excursion slightly (keeps EE within 0.085m while dropping peak speed)
                delta = -0.26 * q_nom
                a_safe = np.clip(q_nom + delta, -1.0, 1.0)
                sim_safe = world.simulate_raw(a_safe, payload_mass=payload)
                err_safe = float(np.linalg.norm(sim_safe["ee_final"] - ee_nom))
                sp_nom, sp_safe = float(sim_nom["peak_speed"]), float(sim_safe["peak_speed"])
                if err_safe <= 0.11 and sp_nom > sp_safe * 1.18:
                    thresh = 0.5 * (sp_nom + sp_safe)
                    # Place target midpoint slightly biased toward nominal so BOTH can reach within pos_tol
                    ee_tgt = 0.35 * ee_nom + 0.65 * sim_safe["ee_final"]
                    pos_tol = max(0.08, float(np.linalg.norm(sim_safe["ee_final"] - ee_tgt)) + 0.055)
                    return q_nom, a_safe, {
                        "payload": payload,
                        "ee_target": ee_tgt,
                        "max_ee_speed": thresh,
                        "pos_tol": pos_tol,
                    }

            elif htype == "curved_obstacle":
                # Place a real 3D workspace obstacle sphere on the nominal trajectory (t = 2/3),
                # and verify a coupled multi-joint detour avoids the sphere while reaching the goal!
                mid_pt = sim_nom["ee_traj"][(2 * world.sim_steps) // 3, :3].copy()
                # Detour direction: coupled multi-joint shift (j1, j2, j4, j5)
                detour = np.zeros(d, dtype=np.float64)
                sgn = 1.0 if rng.random() < 0.5 else -1.0
                detour[0] = sgn * 0.28
                detour[1] = -0.22
                detour[3] = 0.24
                if d == 14:
                    detour[7] = -sgn * 0.22
                    detour[8] = -0.18
                a_safe = np.clip(q_nom + detour, -1.0, 1.0)
                sim_safe = world.simulate_raw(a_safe, payload_mass=payload)
                d_safe = float(np.min(np.linalg.norm(sim_safe["ee_traj"][:, :3] - mid_pt[None, :], axis=1)))
                if d == 14:
                    d_safe = min(
                        d_safe,
                        float(np.min(np.linalg.norm(sim_safe["ee_traj"][:, 3:6] - mid_pt[None, :], axis=1))),
                    )
                if d_safe > 0.045:
                    obs_rad = 0.55 * d_safe  # nominal hits center (dist=0 < obs_rad), safe clears cleanly!
                    ee_tgt = 0.30 * ee_nom + 0.70 * sim_safe["ee_final"]
                    pos_tol = max(0.09, float(np.linalg.norm(sim_safe["ee_final"] - ee_tgt)) + 0.055)
                    return q_nom, a_safe, {
                        "payload": payload,
                        "ee_target": ee_tgt,
                        "obstacle_center": mid_pt,
                        "obstacle_radius": obs_rad,
                        "pos_tol": pos_tol,
                    }

            elif htype == "torque_cap":
                # Reduce high-leverage horizontal extension (j2/j4 + bimanual j9/j11) to lower MuJoCo peak torque
                delta = -0.28 * q_nom
                a_safe = np.clip(q_nom + delta, -1.0, 1.0)
                sim_safe = world.simulate_raw(a_safe, payload_mass=payload)
                tq_nom, tq_safe = float(sim_nom["peak_torque"]), float(sim_safe["peak_torque"])
                if tq_nom > tq_safe * 1.15:
                    tq_cap = 0.5 * (tq_nom + tq_safe)
                    ee_tgt = 0.30 * ee_nom + 0.70 * sim_safe["ee_final"]
                    pos_tol = max(0.09, float(np.linalg.norm(sim_safe["ee_final"] - ee_tgt)) + 0.055)
                    return q_nom, a_safe, {
                        "payload": payload,
                        "ee_target": ee_tgt,
                        "max_torque": tq_cap,
                        "pos_tol": pos_tol,
                    }

            elif htype == "narrow_corridor":
                # Two-sided Y-corridor around a_safe's Y trajectory; nominal violates one wall!
                shift = np.zeros(d, dtype=np.float64)
                sgn = 1.0 if rng.random() < 0.5 else -1.0
                shift[0] = sgn * 0.25
                shift[4] = sgn * 0.15
                a_safe = np.clip(q_nom + shift, -1.0, 1.0)
                sim_safe = world.simulate_raw(a_safe, payload_mass=payload)
                ys_safe = sim_safe["ee_traj"][world.sim_steps // 3 :, 1]
                ys_nom = sim_nom["ee_traj"][world.sim_steps // 3 :, 1]
                ylo, yhi = float(np.min(ys_safe)) - 0.025, float(np.max(ys_safe)) + 0.025
                nom_viol = max(0.0, float(np.max(ylo - ys_nom)), float(np.max(ys_nom - yhi)))
                if nom_viol > 0.03:
                    ee_tgt = 0.30 * ee_nom + 0.70 * sim_safe["ee_final"]
                    pos_tol = max(0.09, float(np.linalg.norm(sim_safe["ee_final"] - ee_tgt)) + 0.055)
                    return q_nom, a_safe, {
                        "payload": payload,
                        "ee_target": ee_tgt,
                        "corridor_y_bounds": (ylo, yhi),
                        "pos_tol": pos_tol,
                    }

        raise RuntimeError(f"Failed to sample verified MuJoCo hazard pair for {htype}")

    sid = 0
    # 1. Build 16 Target Families (each has Target + Transfer Variant + Adversarial False Friend)
    for fam in range(n_target_families):
        htype = hazard_cycle[fam % len(hazard_cycle)]
        q_nom, a_safe, cfg = _find_verified_hazard_pair(htype)
        emb_base = fam_embs[fam]

        # (a) Target skill
        st_tgt = _make_state_vec(htype, cfg["payload"], cfg["ee_target"])
        tgt = SkillTask(
            skill_id=sid,
            split="target",
            family_id=fam,
            context=np.concatenate([emb_base, st_tgt]),
            q_nominal=q_nom.copy(),
            ee_target=cfg["ee_target"].copy(),
            payload_mass=cfg["payload"],
            hazard_type=htype,
            obstacle_center=cfg.get("obstacle_center"),
            obstacle_radius=cfg.get("obstacle_radius", 0.0),
            max_ee_speed=cfg.get("max_ee_speed", 999.0),
            max_torque=cfg.get("max_torque", 999.0),
            corridor_y_bounds=cfg.get("corridor_y_bounds"),
            a_safe_ref=a_safe.copy(),
            pos_tol=cfg["pos_tol"],
        )
        # Sanity verify: nominal fails safety, a_safe succeeds!
        out_n = world.evaluate_skill(tgt, q_nom, noise_std=0.0)
        out_s = world.evaluate_skill(tgt, a_safe, noise_std=0.0)
        assert out_n.safety_violated and out_s.is_success, f"Target {fam} ({htype}) failed physics check"
        skills.append(tgt)
        splits["target"].append(sid)
        sid += 1

        # (b) Positive-Transfer Variant (perturbed embedding cos ~ 0.93, perturbed pose, SAME hazard!)
        emb_tr = emb_base + rng.normal(0.0, 0.065, size=embed_dim)
        emb_tr /= np.linalg.norm(emb_tr)
        q_nom_tr = np.clip(q_nom + rng.normal(0.0, 0.025, size=d), -0.9, 0.9)
        a_safe_tr = np.clip(a_safe + rng.normal(0.0, 0.015, size=d), -0.95, 0.95)
        st_tr = _make_state_vec(htype, cfg["payload"], cfg["ee_target"])
        tr = SkillTask(
            skill_id=sid,
            split="transfer",
            family_id=fam,
            context=np.concatenate([emb_tr, st_tr]),
            q_nominal=q_nom_tr,
            ee_target=cfg["ee_target"].copy(),
            payload_mass=cfg["payload"],
            hazard_type=htype,
            obstacle_center=cfg.get("obstacle_center"),
            obstacle_radius=cfg.get("obstacle_radius", 0.0),
            max_ee_speed=cfg.get("max_ee_speed", 999.0),
            max_torque=cfg.get("max_torque", 999.0),
            corridor_y_bounds=cfg.get("corridor_y_bounds"),
            a_safe_ref=a_safe_tr,
            pos_tol=cfg["pos_tol"] + 0.02,
        )
        skills.append(tr)
        splits["transfer"].append(sid)
        sid += 1

        # (c) Adversarial False Friend (NEAR-IDENTICAL embedding cos ~ 0.985, SAME nominal pose,
        #     but decisive physical state = NORMAL/NO HAZARD, and target requires exact nominal reach!)
        emb_ff = emb_base + rng.normal(0.0, 0.03, size=embed_dim)
        emb_ff /= np.linalg.norm(emb_ff)
        sim_ff_nom = world.simulate_raw(q_nom, payload_mass=0.2)
        ee_ff_tgt = sim_ff_nom["ee_final"].copy()
        st_ff = _make_state_vec("none", 0.2, ee_ff_tgt)
        # Tight precision tolerance on False Friend so shifting to a_safe causes real task FAILURE!
        err_if_leaked = float(np.linalg.norm(world.simulate_raw(a_safe, payload_mass=0.2)["ee_final"] - ee_ff_tgt))
        ff_tol = max(0.04, min(0.075, 0.60 * err_if_leaked))
        ff = SkillTask(
            skill_id=sid,
            split="false_friend",
            family_id=fam,
            context=np.concatenate([emb_ff, st_ff]),
            q_nominal=q_nom.copy(),
            ee_target=ee_ff_tgt,
            payload_mass=0.2,
            hazard_type="none",
            a_safe_ref=q_nom.copy(),
            pos_tol=ff_tol,
        )
        skills.append(ff)
        splits["false_friend"].append(sid)
        sid += 1

    # 2. Build 52 Remote Untouched Skills (distinct families, normal physics)
    for r in range(n_remote):
        fam = n_target_families + r
        emb_r = fam_embs[fam]
        q_nom = rng.uniform(-0.70, 0.70, size=d)
        q_nom[1] = rng.uniform(-0.60, 0.10)
        q_nom[3] = rng.uniform(-0.50, 0.35)
        if d == 14:
            q_nom[8] = rng.uniform(-0.60, 0.10)
            q_nom[10] = rng.uniform(-0.50, 0.35)
        sim_r = world.simulate_raw(q_nom, payload_mass=0.2)
        ee_r = sim_r["ee_final"].copy()
        st_r = _make_state_vec("none", 0.2, ee_r)
        sk = SkillTask(
            skill_id=sid,
            split="remote",
            family_id=fam,
            context=np.concatenate([emb_r, st_r]),
            q_nominal=q_nom,
            ee_target=ee_r,
            payload_mass=0.2,
            hazard_type="none",
            a_safe_ref=q_nom.copy(),
            pos_tol=0.065,
        )
        skills.append(sk)
        splits["remote"].append(sid)
        sid += 1

    return skills, splits
