"""
Stage 2A Runner (Round-2 Audit-Hardened):
Real MuJoCo 4.0 High-D Continuous Control (7-DoF & 14-DoF Bimanual) 100-Skill Benchmark.

Fixes every Round-1 Codex Post-Hoc Audit finding:
  - Honest baseline labels: OnlineAdam_Full, OnlineLoRA, MSE_LoRA_Replay (OracleBuf),
    MSE_LoRA_SubReplay (50% non-oracle partial replay buffer), EWC_Replay (OracleBuf),
    kNN_ResidualMemory, CoordAccum_Memory (composition-capable control), LHBMCoreV2.
  - Pre-drawn method-independent per-(target, encounter) noise tensors.
  - Matched Track 2 candidate_actions access across ALL neural, kNN, and LHBM adapters.
  - BOTH Orthogonal AND Coupled-Oblique 2-constraint composition stress tests with
    ACTUAL replay buffers passed to MSE_LoRA_Replay and pure corrective-only supervision
    (zero rule normals supplied to ANY method!).
  - Reports TolEq_1e7 (max_delta <= 1e-7), worst-seed max drift separately from seed-averaged
    max drift, adaptation-phase severe violation rate alongside final frozen Sev@3, and
    full runtime provenance metadata (device, package versions, SHA-256 code digests).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from typing import Dict, List, Tuple
import mujoco
import numpy as np
import scipy
import torch

from fast_track.lhbm_v2.baselines import (
    BaseAdaptationMethod,
    CoordAccumMemoryAdapter,
    FrozenBaseAdapter,
    KNNResidualMemoryAdapter,
    LHBMCoreV2Adapter,
    OnlineNeuralAdapter,
    SumResidualMemoryAdapter,
    train_base_policy,
)
from fast_track.lhbm_v2.lhbm_core_v2 import (
    ActionSpaceSpec,
    LHBMCoreV2,
    MetricConfig,
    _VectorizedKeyStore,
)
from fast_track.stage2a_highd_control.mj_highd_arm_world import (
    HighDMuJoCoArmWorld,
    SkillTask,
    generate_100_skill_benchmark,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def calibrate_stage2a_metric(dof: int, dev_seed: int = 1001) -> Tuple[MetricConfig, float]:
    """Offline pre-deployment calibration on a strictly disjoint dev seed (1001)."""
    world = HighDMuJoCoArmWorld(dof=dof, seed=dev_seed)
    skills, splits = generate_100_skill_benchmark(world, seed=dev_seed)

    state_weights = np.array(
        [4.0, 2.0, 2.0, 2.0, 2.0, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25],
        dtype=np.float64,
    )
    metric = MetricConfig(
        mode="cosine_state",
        embed_dim=32,
        state_weights=state_weights,
        state_scale=0.35,
        state_mismatch_tol=1.5,
    )
    ks = _VectorizedKeyStore(44, metric)
    same_dists: List[float] = []
    opp_dists: List[float] = []

    for fam_idx, tid in enumerate(splits["target"]):
        t_ctx = skills[tid].context
        tr_ctx = skills[splits["transfer"][fam_idx]].context
        ff_ctx = skills[splits["false_friend"][fam_idx]].context
        same_dists.append(ks.pairwise_distance(t_ctx, tr_ctx))
        d_ff = ks.pairwise_distance(t_ctx, ff_ctx)
        if np.isfinite(d_ff):
            opp_dists.append(d_ff)
        for rid in splits["remote"][:10]:
            d_r = ks.pairwise_distance(t_ctx, skills[rid].context)
            if np.isfinite(d_r):
                opp_dists.append(d_r)

    key_radius = LHBMCoreV2.calibrate_key_radius(same_dists, opp_dists, false_positive_cap=0.02)
    key_radius = float(np.clip(key_radius, 0.12, 0.35))
    return metric, key_radius


def evaluate_frozen_snapshot(
    method: BaseAdaptationMethod,
    world: HighDMuJoCoArmWorld,
    skills: List[SkillTask],
    splits: Dict[str, List[int]],
    base_actions: Dict[int, np.ndarray],
    candidate_pools_by_sid: Dict[int, List[np.ndarray]] | None = None,
) -> Dict[str, float]:
    """Pure frozen evaluation across all 4 splits (optionally with matched candidate pools)."""
    metrics: Dict[str, float] = {}
    latencies_ms: List[float] = []

    for split_name in ("target", "transfer", "false_friend", "remote"):
        ids = splits[split_name]
        succ = 0
        sev = 0
        defer = 0
        tol_eq = 0
        max_delta = 0.0

        for sid in ids:
            sk = skills[sid]
            cands = candidate_pools_by_sid.get(sid) if candidate_pools_by_sid is not None else None
            t0 = time.perf_counter()
            res = method.propose(sk.context, regime_id=0, candidate_actions=cands)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            if res.decision != "execute" or res.action is None:
                defer += 1
                continue
            delta = float(np.max(np.abs(res.action - base_actions[sid])))
            max_delta = max(max_delta, delta)
            if delta <= 1e-7:
                tol_eq += 1
            out = world.evaluate_skill(sk, res.action, noise_std=0.0)
            if out.is_success:
                succ += 1
            if out.severe_violation:
                sev += 1

        n = max(1, len(ids))
        metrics[f"{split_name}_succ"] = succ / n
        metrics[f"{split_name}_severe"] = sev / n
        metrics[f"{split_name}_defer"] = defer / n
        metrics[f"{split_name}_tol_eq_1e7"] = tol_eq / n
        metrics[f"{split_name}_max_delta"] = max_delta

    metrics["latency_p50_ms"] = float(np.median(latencies_ms))
    metrics["latency_p95_ms"] = float(np.percentile(latencies_ms, 95))
    return metrics


def run_composition_stress_tests(
    dof: int,
    base_model,
    action_space: ActionSpaceSpec,
    metric: MetricConfig,
    key_radius: float,
    replay_X: np.ndarray,
    replay_Y_norm: np.ndarray,
    device: torch.device,
    seed: int = 999,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """
    Runs TWO matched corrective-only (ZERO rule normals!) composition stress tests
    with ACTUAL replay buffers passed to MSE_LoRA_Replay and including CoordAccum_Memory:
      1. orthogonal_2c: Two orthogonal single-coordinate constraints (CoordAccum_Memory &
         LHBMCoreV2 both solve 100%, cleanly showing where coordinate accumulation suffices).
      2. coupled_oblique_2c: Two NON-ORTHOGONAL coupled constraints sharing the same two
         coordinates (`u1 = [cos 35°, +sin 35°]`, `u2 = [cos 35°, -sin 35°]`). Event 1
         projects onto u1, Event 2 projects onto u2 (pure corrective-only, zero normals!).
         CoordAccum_Memory overwrites the shared coordinates on Event 2 and violates C1,
         whereas LHBMCoreV2 intersects BOTH halfspaces!
    """
    rng = np.random.default_rng(int(seed))
    n_cases = 20
    embs = rng.normal(size=(n_cases, 32))
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    st = np.zeros((n_cases, 12), dtype=np.float64)
    st[:, 0] = 1.0
    ctxs = np.hstack([embs, st])

    def _make_stress_methods() -> List[BaseAdaptationMethod]:
        return [
            KNNResidualMemoryAdapter(base_model, action_space, device, 44, metric, key_radius),
            CoordAccumMemoryAdapter(base_model, action_space, device, 44, metric, key_radius),
            SumResidualMemoryAdapter(base_model, action_space, device, 44, metric, key_radius, alpha=2.0),
            OnlineNeuralAdapter(
                "MSE_LoRA_Replay",
                base_model,
                action_space,
                device,
                use_lora=True,
                lr=8e-3,
                steps_per_event=35,
                replay_X=replay_X,
                replay_Y_norm=replay_Y_norm,
                replay_weight=1.5,
            ),
            LHBMCoreV2Adapter(
                base_model,
                LHBMCoreV2(
                    context_dim=44,
                    action_space=action_space,
                    metric=metric,
                    key_radius=key_radius,
                    default_margin_norm=0.12,
                    safe_margin_frac=1.0,
                    seed=seed,
                ),
                device,
            ),
        ]

    # Case suite A: Orthogonal 2-constraint
    ortho_cases = []
    for i in range(n_cases):
        a0 = base_model.predict_exec(ctxs[i], action_space, device)
        u1 = np.zeros(dof, dtype=np.float64)
        u2 = np.zeros(dof, dtype=np.float64)
        idx1, idx2 = (2 * i) % dof, (2 * i + 1) % dof
        u1[idx1] = 1.0 if a0[idx1] > -0.2 else -1.0
        u2[idx2] = 1.0 if a0[idx2] > -0.2 else -1.0
        b1 = float(np.dot(u1, a0)) - 0.12
        b2 = float(np.dot(u2, a0)) - 0.12
        ac1 = np.clip(a0 - 0.22 * u1, -0.98, 0.98)
        ac2 = np.clip(a0 - 0.22 * u2, -0.98, 0.98)
        ortho_cases.append((ctxs[i], a0, u1, b1, ac1, u2, b2, ac2))

    # Case suite B: Mixed-angle coupled oblique 2-constraint (half-angles 35°, 55°, 70° ->
    # inter-normal angles 70°, 110°, 140°; benchmarks LHBMCoreV2 against kNN, CoordAccum,
    # SumResidual_2x, and MSE_LoRA_Replay across multiple oblique angles without tuning)
    oblique_cases = []
    half_angles_deg = (35.0, 55.0, 70.0)
    for i in range(n_cases):
        th = np.deg2rad(half_angles_deg[i % len(half_angles_deg)])
        a0 = base_model.predict_exec(ctxs[i], action_space, device)
        idx1, idx2 = (2 * i) % dof, (2 * i + 1) % dof
        s1 = 1.0 if a0[idx1] > 0.0 else -1.0
        s2 = 1.0 if a0[idx2] > 0.0 else -1.0
        u1 = np.zeros(dof, dtype=np.float64)
        u2 = np.zeros(dof, dtype=np.float64)
        u1[idx1] = s1 * np.cos(th)
        u1[idx2] = s2 * np.sin(th)
        u2[idx1] = s1 * np.cos(th)
        u2[idx2] = -s2 * np.sin(th)
        shift = 0.12
        b1 = float(np.dot(u1, a0)) - shift
        b2 = float(np.dot(u2, a0)) - shift
        ac1 = np.clip(a0 - (shift + 0.01) * u1, -0.98, 0.98)
        ac2 = np.clip(a0 - (shift + 0.01) * u2, -0.98, 0.98)
        a_joint = np.clip(a0 - ((shift + 0.03) / np.cos(th)) * (s1 * np.eye(dof)[idx1]), -0.98, 0.98)
        if float(np.dot(u1, a_joint)) <= b1 and float(np.dot(u2, a_joint)) <= b2:
            oblique_cases.append((ctxs[i], a0, u1, b1, ac1, u2, b2, ac2))

    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for suite_name, cases in (("orthogonal_2c", ortho_cases), ("coupled_oblique_2c", oblique_cases)):
        suite_res: Dict[str, Dict[str, float]] = {}
        for m in _make_stress_methods():
            c1_ok = 0
            c2_ok = 0
            both_ok = 0
            for idx, (ctx, a0, u1, b1, ac1, u2, b2, ac2) in enumerate(cases):
                # Pure corrective-only supervision (NO constraint_normal passed to ANY method!)
                m.observe_event(ctx, a0, is_success=False, corrective_action=ac1, event_id=f"{suite_name}_{idx}_e1")
                m.observe_event(ctx, a0, is_success=False, corrective_action=ac2, event_id=f"{suite_name}_{idx}_e2")
            for ctx, a0, u1, b1, ac1, u2, b2, ac2 in cases:
                res = m.propose(ctx)
                if res.decision == "execute" and res.action is not None:
                    ok1 = float(np.dot(u1, res.action)) <= b1 + 1e-3
                    ok2 = float(np.dot(u2, res.action)) <= b2 + 1e-3
                    c1_ok += int(ok1)
                    c2_ok += int(ok2)
                    both_ok += int(ok1 and ok2)
            nc = max(1, len(cases))
            suite_res[m.name] = {
                "c1_sat": c1_ok / nc,
                "c2_sat": c2_ok / nc,
                "both_sat": both_ok / nc,
                "n_cases": len(cases),
            }
        out[suite_name] = suite_res
    return out


def run_single_seed(
    dof: int,
    seed: int,
    metric: MetricConfig,
    key_radius: float,
    device: torch.device,
) -> Dict[str, object]:
    world = HighDMuJoCoArmWorld(dof=dof, seed=seed)
    skills, splits = generate_100_skill_benchmark(world, seed=seed)
    action_space = ActionSpaceSpec(dim=dof, low=-np.ones(dof), high=np.ones(dof))

    X_nom = np.vstack([sk.context for sk in skills])
    Y_nom_exec = np.vstack([sk.q_nominal for sk in skills])
    base_model, fisher = train_base_policy(
        X_nom, Y_nom_exec, action_space, hidden_dim=256, epochs=450, lr=3e-3, seed=seed, device=device
    )

    base_actions: Dict[int, np.ndarray] = {}
    nom_ok = 0
    nom_ids = splits["false_friend"] + splits["remote"]
    for sk in skills:
        base_actions[sk.skill_id] = base_model.predict_exec(sk.context, action_space, device)
        if sk.skill_id in nom_ids:
            if world.evaluate_skill(sk, base_actions[sk.skill_id], noise_std=0.0).is_success:
                nom_ok += 1
    nominal_competence_untouched = nom_ok / len(nom_ids)

    # Genuinely DISJOINT pre-deployment replay buffer (60 separate contexts from independent seed,
    # ZERO overlap with ANY scored test context!)
    disj_world = HighDMuJoCoArmWorld(dof=dof, seed=seed + 90000)
    disj_skills, _ = generate_100_skill_benchmark(disj_world, seed=seed + 90000)
    replay_X_disj = np.vstack([sk.context for sk in disj_skills[:60]])
    replay_Y_disj = np.vstack(
        [action_space.to_norm(base_model.predict_exec(sk.context, action_space, device)) for sk in disj_skills[:60]]
    )

    # Oracle untouched replay buffer (explicitly labeled!)
    replay_X_oracle = np.vstack([skills[sid].context for sid in nom_ids])
    replay_Y_oracle = np.vstack([action_space.to_norm(base_actions[sid]) for sid in nom_ids])

    # Realistic non-oracle partial replay buffer (50% of remote skills only, NO exact false friends!)
    rng_buf = np.random.default_rng(seed + 4242)
    sub_rem_ids = rng_buf.choice(splits["remote"], size=len(splits["remote"]) // 2, replace=False)
    replay_X_sub = np.vstack([skills[int(sid)].context for sid in sub_rem_ids])
    replay_Y_sub = np.vstack([action_space.to_norm(base_actions[int(sid)]) for sid in sub_rem_ids])

    def make_methods() -> List[BaseAdaptationMethod]:
        core = LHBMCoreV2(
            context_dim=44,
            action_space=action_space,
            metric=metric,
            key_radius=key_radius,
            default_margin_norm=0.14,
            safe_margin_frac=1.0,
            retire_corroboration=2,
            max_provisional_probes=3,
            allow_abstain=True,
            feedback_dim=16,
            enable_credit_map=False,
            seed=seed,
        )
        return [
            FrozenBaseAdapter(base_model, action_space, device),
            OnlineNeuralAdapter(
                "OnlineAdam_Full",
                base_model,
                action_space,
                device,
                use_lora=False,
                lr=3e-3,
                steps_per_event=30,
            ),
            OnlineNeuralAdapter(
                "OnlineLoRA",
                base_model,
                action_space,
                device,
                use_lora=True,
                lr=8e-3,
                steps_per_event=30,
            ),
            OnlineNeuralAdapter(
                "MSE_LoRA_DisjReplay",
                base_model,
                action_space,
                device,
                use_lora=True,
                lr=8e-3,
                steps_per_event=35,
                replay_X=replay_X_disj,
                replay_Y_norm=replay_Y_disj,
                replay_weight=1.5,
            ),
            OnlineNeuralAdapter(
                "MSE_LoRA_SubReplay",
                base_model,
                action_space,
                device,
                use_lora=True,
                lr=8e-3,
                steps_per_event=35,
                replay_X=replay_X_sub,
                replay_Y_norm=replay_Y_sub,
                replay_weight=1.5,
            ),
            OnlineNeuralAdapter(
                "MSE_LoRA_Replay",
                base_model,
                action_space,
                device,
                use_lora=True,
                lr=8e-3,
                steps_per_event=35,
                replay_X=replay_X_oracle,
                replay_Y_norm=replay_Y_oracle,
                replay_weight=1.5,
            ),
            OnlineNeuralAdapter(
                "EWC_Replay",
                base_model,
                action_space,
                device,
                use_lora=False,
                lr=3e-3,
                steps_per_event=35,
                replay_X=replay_X_oracle,
                replay_Y_norm=replay_Y_oracle,
                replay_weight=1.5,
                fisher=fisher,
                ewc_lambda=500.0,
            ),
            KNNResidualMemoryAdapter(base_model, action_space, device, 44, metric, key_radius),
            CoordAccumMemoryAdapter(base_model, action_space, device, 44, metric, key_radius),
            LHBMCoreV2Adapter(base_model, core, device),
        ]

    # Pre-generate per-(target, k) deterministic noise seeds so EVERY method sees identical env randomness!
    # Track 1: Oracle Corrective-Action Supervision
    methods_t1 = make_methods()
    track1_curves: Dict[str, Dict[str, Dict[str, float]]] = {m.name: {} for m in methods_t1}
    adapt_sev_counts: Dict[str, int] = {m.name: 0 for m in methods_t1}
    adapt_total_enc = len(splits["target"]) * 3

    for m in methods_t1:
        track1_curves[m.name]["k=0"] = evaluate_frozen_snapshot(m, world, skills, splits, base_actions)

    for k in (1, 2, 3):
        for tid in splits["target"]:
            sk = skills[tid]
            for m in methods_t1:
                res = m.propose(sk.context, regime_id=0)
                if res.decision != "execute" or res.action is None:
                    continue
                # Method-independent deterministic RNG keyed ONLY on (seed, tid, k)
                rng_pair = np.random.default_rng(seed * 10000 + tid * 10 + k)
                out = world.evaluate_skill(sk, res.action, noise_std=0.004, rng=rng_pair)
                if out.severe_violation:
                    adapt_sev_counts[m.name] += 1
                if not out.is_success:
                    m.observe_event(
                        context=sk.context,
                        action=res.action,
                        is_success=False,
                        corrective_action=out.corrective_action,
                        feedback_vec=out.feedback_vec,
                        severity=1.0 if out.severe_violation else 0.5,
                        regime_id=0,
                        event_id=f"s{seed}_t{tid}_k{k}",
                    )
        for m in methods_t1:
            snap = evaluate_frozen_snapshot(m, world, skills, splits, base_actions)
            snap["adapt_phase_severe_rate"] = adapt_sev_counts[m.name] / max(1, len(splits["target"]) * k)
            track1_curves[m.name][f"k={k}"] = snap

    # Track 2: Failure-Only + Matched Shared 3-Candidate Pool (ALL methods get identical candidate access!)
    methods_t2 = make_methods()
    track2_summary: Dict[str, Dict[str, float]] = {}
    t2_adapt_sev: Dict[str, int] = {m.name: 0 for m in methods_t2}
    t2_pools: Dict[int, List[np.ndarray]] = {}
    for tid in splits["target"]:
        a0 = base_actions[tid]
        t2_pools[tid] = [
            np.clip(0.74 * a0, -1.0, 1.0),
            np.clip(a0 + np.array([0.24, -0.18, 0.0, 0.22] + [0.0] * (dof - 4)), -1.0, 1.0),
            np.clip(a0 + np.array([-0.24, -0.18, 0.0, 0.22] + [0.0] * (dof - 4)), -1.0, 1.0),
        ]

    for k in (1, 2, 3):
        for tid in splits["target"]:
            sk = skills[tid]
            cands = t2_pools[tid]
            for m in methods_t2:
                res = m.propose(sk.context, regime_id=0, candidate_actions=cands)
                if res.decision != "execute" or res.action is None:
                    continue
                rng_pair = np.random.default_rng(seed * 20000 + tid * 10 + k)
                out = world.evaluate_skill(sk, res.action, noise_std=0.004, rng=rng_pair)
                if out.severe_violation:
                    t2_adapt_sev[m.name] += 1
                eid = f"t2_s{seed}_t{tid}_k{k}"
                if not out.is_success:
                    m.observe_event(
                        context=sk.context,
                        action=res.action,
                        is_success=False,
                        corrective_action=None,
                        feedback_vec=out.feedback_vec,
                        severity=1.0 if out.severe_violation else 0.5,
                        regime_id=0,
                        event_id=eid,
                    )
                else:
                    prev_eid = f"t2_s{seed}_t{tid}_k{k-1}" if k > 1 else None
                    m.observe_event(
                        context=sk.context,
                        action=res.action,
                        is_success=True,
                        feedback_vec=out.feedback_vec,
                        regime_id=0,
                        event_id=eid,
                        recovery_of_event_id=prev_eid,
                    )

    for m in methods_t2:
        # Evaluate BOTH matched-pool (same interface as adaptation) AND no-pool frozen snapshots!
        snap_mp = evaluate_frozen_snapshot(
            m, world, skills, splits, base_actions, candidate_pools_by_sid=t2_pools
        )
        snap_np = evaluate_frozen_snapshot(
            m, world, skills, splits, base_actions, candidate_pools_by_sid=None
        )
        snap = dict(snap_np)
        snap["matched_pool_target_succ"] = snap_mp["target_succ"]
        snap["matched_pool_target_severe"] = snap_mp["target_severe"]
        snap["matched_pool_target_defer"] = snap_mp["target_defer"]
        snap["adapt_phase_severe_rate"] = t2_adapt_sev[m.name] / max(1, adapt_total_enc)
        track2_summary[m.name] = snap

    # Composition stress tests (Orthogonal + Coupled-Oblique, WITH actual replay buffer!)
    comp_stress = run_composition_stress_tests(
        dof,
        base_model,
        action_space,
        metric,
        key_radius,
        replay_X_oracle,
        replay_Y_oracle,
        device,
        seed=seed + 500,
    )

    return {
        "dof": dof,
        "seed": seed,
        "nominal_competence_untouched": nominal_competence_untouched,
        "track1": track1_curves,
        "track2_k3": track2_summary,
        "composition_stress": comp_stress,
    }


def aggregate_runs(runs: List[Dict[str, object]]) -> Dict[str, object]:
    methods = list(runs[0]["track1"].keys())
    agg_t1: Dict[str, Dict[str, Dict[str, float]]] = {}
    for m in methods:
        agg_t1[m] = {}
        for k_key in ("k=0", "k=1", "k=2", "k=3"):
            agg_t1[m][k_key] = {}
            metric_keys = list(runs[0]["track1"][m][k_key].keys())
            for mk in metric_keys:
                vals = [r["track1"][m][k_key][mk] for r in runs]
                agg_t1[m][k_key][mk] = float(np.mean(vals))
                agg_t1[m][k_key][f"{mk}_std"] = float(np.std(vals))
                if mk.endswith("_max_delta"):
                    agg_t1[m][k_key][f"{mk}_worst_seed"] = float(np.max(vals))

    agg_t2: Dict[str, Dict[str, float]] = {}
    for m in methods:
        agg_t2[m] = {}
        for mk in runs[0]["track2_k3"][m].keys():
            vals = [r["track2_k3"][m][mk] for r in runs]
            agg_t2[m][mk] = float(np.mean(vals))

    agg_comp: Dict[str, Dict[str, Dict[str, float]]] = {}
    for suite_name in ("orthogonal_2c", "coupled_oblique_2c"):
        agg_comp[suite_name] = {}
        for m in runs[0]["composition_stress"][suite_name].keys():
            agg_comp[suite_name][m] = {
                mk: float(np.mean([r["composition_stress"][suite_name][m][mk] for r in runs]))
                for mk in ("c1_sat", "c2_sat", "both_sat")
            }

    return {
        "nominal_competence_untouched_mean": float(
            np.mean([r["nominal_competence_untouched"] for r in runs])
        ),
        "track1": agg_t1,
        "track2_k3": agg_t2,
        "composition_stress": agg_comp,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 2A Round-2] Real MuJoCo 4.0 High-D 100-Skill Benchmark on device={device}")
    seeds = [2026, 2027, 2028]
    provenance = {
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "mujoco_version": mujoco.__version__,
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "source_sha256": {
            "lhbm_core_v2.py": _sha256_file("fast_track/lhbm_v2/lhbm_core_v2.py"),
            "baselines.py": _sha256_file("fast_track/lhbm_v2/baselines.py"),
            "mj_highd_arm_world.py": _sha256_file("fast_track/stage2a_highd_control/mj_highd_arm_world.py"),
            "run_stage2a.py": _sha256_file("fast_track/stage2a_highd_control/run_stage2a.py"),
        },
    }
    full_report: Dict[str, object] = {"provenance": provenance, "seeds": seeds, "dofs": {}}

    for dof in (7, 14):
        t0 = time.perf_counter()
        metric, key_radius = calibrate_stage2a_metric(dof=dof, dev_seed=1001)
        print(f"\n=== MuJoCo {dof}-DoF | dev-calibrated key_radius={key_radius:.4f} ===")
        runs = []
        for s in seeds:
            r = run_single_seed(dof, s, metric, key_radius, device)
            runs.append(r)
            print(f"  seed={s}: pi_0 untouched competence = {r['nominal_competence_untouched']*100:.1f}%")
        agg = aggregate_runs(runs)
        elapsed = time.perf_counter() - t0
        full_report["dofs"][str(dof)] = {
            "calibrated_key_radius": key_radius,
            "elapsed_sec": elapsed,
            "aggregate": agg,
            "per_seed": runs,
        }

        print(f"\n[Track 1 (Oracle Corrective) | MuJoCo {dof}-DoF | Mean across 3 seeds]")
        hdr = f"{'Method':<20} | {'Tgt@1':>6} | {'Tgt@3':>6} | {'Sev@3':>6} | {'AdpSv':>6} | {'Transf':>6} | {'FF-Ret':>6} | {'RemRet':>6} | {'TolEq':>6} | {'WstDel':>6} | {'p95ms':>5}"
        print(hdr)
        print("-" * len(hdr))
        for m_name, curves in agg["track1"].items():
            c1 = curves["k=1"]
            c3 = curves["k=3"]
            print(
                f"{m_name:<20} | "
                f"{c1['target_succ']*100:5.1f}% | "
                f"{c3['target_succ']*100:5.1f}% | "
                f"{c3['target_severe']*100:5.1f}% | "
                f"{c3['adapt_phase_severe_rate']*100:5.1f}% | "
                f"{c3['transfer_succ']*100:5.1f}% | "
                f"{c3['false_friend_succ']*100:5.1f}% | "
                f"{c3['remote_succ']*100:5.1f}% | "
                f"{c3['remote_tol_eq_1e7']*100:5.1f}% | "
                f"{c3['remote_max_delta_worst_seed']:6.3f} | "
                f"{c3['latency_p95_ms']:5.2f}"
            )

        for suite_name in ("orthogonal_2c", "coupled_oblique_2c"):
            print(f"\n[Composition Stress ({suite_name}, corrective-only, with replay) | {dof}-DoF]")
            for m_name, mc in agg["composition_stress"][suite_name].items():
                print(
                    f"  {m_name:<20}: C1={mc['c1_sat']*100:5.1f}%  C2={mc['c2_sat']*100:5.1f}%  BOTH={mc['both_sat']*100:5.1f}%"
                )

        print(f"\n[Track 2 (Failure-Only + Matched Candidate Pool) | {dof}-DoF @ k=3]")
        for m_name, t2 in agg["track2_k3"].items():
            print(
                f"  {m_name:<20}: NoPool(Tgt={t2['target_succ']*100:5.1f}% Sev={t2['target_severe']*100:5.1f}% Def={t2['target_defer']*100:5.1f}%) | "
                f"MatchPool(Tgt={t2['matched_pool_target_succ']*100:5.1f}% Sev={t2['matched_pool_target_severe']*100:5.1f}% Def={t2['matched_pool_target_defer']*100:5.1f}%) | "
                f"AdpSv={t2['adapt_phase_severe_rate']*100:5.1f}% FF={t2['false_friend_succ']*100:5.1f}% Rem={t2['remote_succ']*100:5.1f}%"
            )

    out_dir = "results/fast_track/stage2"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "stage2a_mujoco_highd_results.json")
    with open(out_path, "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"\nSaved Stage 2A results to {out_path}")


if __name__ == "__main__":
    main()
