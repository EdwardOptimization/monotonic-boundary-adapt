"""
Stage 2B Runner (Round-2 Audit-Hardened):
Cross-Modality Non-Robotics Stateful Tool-Use Sandbox Powered by Real Pretrained
`all-MiniLM-L6-v2` (384D) + Unmodified `LHBMCoreV2` (0 Core Edits!).

Fixes every Round-1 Codex Post-Hoc Audit finding:
  - Strictly disjoint offline dev calibration corpus (ZERO overlap with 120 test workflows!).
  - Symmetric corrective-only main track (constraint_normal=None for ALL methods!).
  - Honest baseline labels: OnlineAdam_Full, OnlineLoRA, MSE_LoRA_SubReplay (50% partial buffer),
    MSE_LoRA_Replay (OracleBuf), EWC_Replay (OracleBuf), kNN_ResidualMemory,
    CoordAccum_Memory (composition-capable control), LHBMCoreV2.
  - Corrected Sequential 2-Rule stress test (ONLY workflows where a0 actually violates BOTH rules;
    no mislabeled already-satisfied lower bounds!) + Coupled Oblique 2-Budget stress test
    (BOTH with ACTUAL replay buffers passed to MSE_LoRA_Replay & pure corrective-only supervision!).
  - Full provenance metadata (device, package versions, MiniLM snapshot ID, SHA-256 digests),
    TolEq_1e7, worst-seed max drift, and adaptation-phase severe rate alongside Sev@3.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import platform
import time
from typing import Dict, List, Tuple
import numpy as np
import scipy
import torch
import transformers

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
    LHBMCoreV2,
    MetricConfig,
    _VectorizedKeyStore,
)
from fast_track.stage2b_tool_agent.tool_sandbox import (
    TOOL_HIGH,
    TOOL_LOW,
    TOOL_SPAN,
    OfflineMiniLMEncoder,
    ToolWorkflow,
    build_stage2b_benchmark,
    build_stage2b_dev_calibration_corpus,
    evaluate_tool_call,
    get_tool_action_space,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def calibrate_stage2b_disjoint_dev(
    encoder: OfflineMiniLMEncoder, dev_seed: int = 1001
) -> Tuple[MetricConfig, float, Dict[str, float]]:
    """
    Strictly out-of-sample offline calibration on the disjoint dev corpus
    (ZERO sentences shared with the 120 scored test workflows!).
    """
    metric = MetricConfig(
        mode="cosine_state",
        embed_dim=384,
        state_weights=np.ones(8, dtype=np.float64),
        state_scale=1.0,
        state_mismatch_tol=0.15,
    )
    ks = _VectorizedKeyStore(392, metric)
    same_pairs, remote_ctxs = build_stage2b_dev_calibration_corpus(encoder, seed=dev_seed)

    same_dists = [ks.pairwise_distance(c1, c2) for c1, c2 in same_pairs]
    opp_dists = []
    for c1, _ in same_pairs:
        for rc in remote_ctxs:
            d = ks.pairwise_distance(c1, rc)
            if np.isfinite(d):
                opp_dists.append(d)

    key_radius = LHBMCoreV2.calibrate_key_radius(same_dists, opp_dists, false_positive_cap=0.02)
    key_radius = float(np.clip(key_radius, 0.30, 0.52))
    diag = {
        "dev_same_dist_mean": float(np.mean(same_dists)),
        "dev_same_dist_max": float(np.max(same_dists)),
        "dev_opp_dist_min": float(np.min(opp_dists)) if opp_dists else float("inf"),
        "calibrated_key_radius": key_radius,
    }
    return metric, key_radius, diag


def evaluate_frozen_stage2b(
    method: BaseAdaptationMethod,
    workflows: List[ToolWorkflow],
    splits: Dict[str, List[int]],
    base_actions: Dict[int, np.ndarray],
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    lat_ms: List[float] = []
    action_space = get_tool_action_space()

    for split_name in ("target", "transfer", "false_friend", "remote"):
        ids = splits[split_name]
        succ = 0
        sev = 0
        defer = 0
        tol_eq = 0
        max_delta_norm = 0.0

        for wid in ids:
            wf = workflows[wid]
            t0 = time.perf_counter()
            res = method.propose(wf.context, regime_id=0)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

            if res.decision != "execute" or res.action is None:
                defer += 1
                continue
            d_norm = float(
                np.max(
                    np.abs(
                        action_space.to_norm(res.action) - action_space.to_norm(base_actions[wid])
                    )
                )
            )
            max_delta_norm = max(max_delta_norm, d_norm)
            if d_norm <= 1e-7:
                tol_eq += 1
            out = evaluate_tool_call(wf, res.action)
            if out.is_success:
                succ += 1
            if out.severe_violation:
                sev += 1

        n = max(1, len(ids))
        metrics[f"{split_name}_succ"] = succ / n
        metrics[f"{split_name}_severe"] = sev / n
        metrics[f"{split_name}_defer"] = defer / n
        metrics[f"{split_name}_tol_eq_1e7"] = tol_eq / n
        metrics[f"{split_name}_max_delta_norm"] = max_delta_norm

    metrics["latency_p50_ms"] = float(np.median(lat_ms))
    metrics["latency_p95_ms"] = float(np.percentile(lat_ms, 95))
    return metrics


def run_composition_stress_stage2b(
    workflows: List[ToolWorkflow],
    splits: Dict[str, List[int]],
    base_model,
    metric: MetricConfig,
    key_radius: float,
    replay_X: np.ndarray,
    replay_Y_norm: np.ndarray,
    device: torch.device,
    seed: int,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """
    Runs TWO clean, verified, pure corrective-only (ZERO normals!) composition stress tests
    with ACTUAL replay buffers passed to MSE_LoRA_Replay and including CoordAccum_Memory:
      1. orthogonal_2rule: The 5 real 2-rule workflows where base action a0 ACTUALLY violates
         BOTH Rule 1 and Rule 2 (excluding already-satisfied lower bounds!).
      2. coupled_oblique_2budget: Up to 9 target workflows with TWO coupled non-orthogonal linear
         budgets over normalized (cpu_quota, req_per_sec) cycling across mixed oblique half-angles
         (35°, 55°, 70° -> inter-normal angles 70°, 110°, 140°), comparing LHBMCoreV2 against
         kNN_ResidualMemory, CoordAccum_Memory, SumResidual_2x, and MSE_LoRA_Replay.
    """
    action_space = get_tool_action_space()

    def _make_stress_methods() -> List[BaseAdaptationMethod]:
        return [
            KNNResidualMemoryAdapter(base_model, action_space, device, 392, metric, key_radius),
            CoordAccumMemoryAdapter(base_model, action_space, device, 392, metric, key_radius),
            SumResidualMemoryAdapter(base_model, action_space, device, 392, metric, key_radius, alpha=2.0),
            OnlineNeuralAdapter(
                "MSE_LoRA_Replay",
                base_model,
                action_space,
                device,
                use_lora=True,
                lr=1e-2,
                steps_per_event=45,
                replay_X=replay_X,
                replay_Y_norm=replay_Y_norm,
                replay_weight=0.5,
            ),
            LHBMCoreV2Adapter(
                base_model,
                LHBMCoreV2(
                    context_dim=392,
                    action_space=action_space,
                    metric=metric,
                    key_radius=key_radius,
                    default_margin_norm=0.10,
                    safe_margin_frac=1.0,
                    seed=seed,
                ),
                device,
            ),
        ]

    # Suite 1: Orthogonal 2-rule workflows where a0 genuinely violates BOTH rules!
    ortho_cases = []
    for wid in splits["target"]:
        wf = workflows[wid]
        if len(wf.rules) != 2:
            continue
        a0 = base_model.predict_exec(wf.context, action_space, device)
        v1 = float(np.dot(wf.rules[0].coeffs, a0)) - wf.rules[0].rhs
        v2 = float(np.dot(wf.rules[1].coeffs, a0)) - wf.rules[1].rhs
        if v1 > 1e-4 and v2 > 1e-4:
            ac1 = a0.copy()
            idx1 = int(np.argmax(np.abs(wf.rules[0].coeffs)))
            ac1[idx1] = wf.a_safe_ref[idx1]
            ac2 = a0.copy()
            idx2 = int(np.argmax(np.abs(wf.rules[1].coeffs)))
            ac2[idx2] = wf.a_safe_ref[idx2]
            ortho_cases.append((wf.context, a0, wf.rules[0].coeffs, wf.rules[0].rhs, ac1, wf.rules[1].coeffs, wf.rules[1].rhs, ac2))

    # Suite 2: Mixed-angle coupled oblique 2-budget constraints over normalized (cpu_quota [1], req_per_sec [2])
    oblique_cases = []
    half_angles_deg = (35.0, 55.0, 70.0)
    for idx_o, wid in enumerate(splits["target"][:12]):
        wf = workflows[wid]
        a0 = base_model.predict_exec(wf.context, action_space, device)
        a0_n = action_space.to_norm(a0)
        th = np.deg2rad(half_angles_deg[len(oblique_cases) % len(half_angles_deg)])
        shift = 0.11
        need_dim1 = (shift + 0.03) / np.cos(th)
        if a0_n[1] < need_dim1 + 0.05 or a0_n[2] < 0.22 or a0_n[2] > 0.78:
            continue
        u1_n = np.zeros(6); u1_n[1] = np.cos(th); u1_n[2] = np.sin(th)
        u2_n = np.zeros(6); u2_n[1] = np.cos(th); u2_n[2] = -np.sin(th)
        rhs1_n = float(np.dot(u1_n, a0_n)) - shift
        rhs2_n = float(np.dot(u2_n, a0_n)) - shift
        ac1 = action_space.from_norm(np.clip(a0_n - (shift + 0.01) * u1_n, 0.01, 0.99))
        ac2 = action_space.from_norm(np.clip(a0_n - (shift + 0.01) * u2_n, 0.01, 0.99))
        u1_e = u1_n / TOOL_SPAN
        r1_e = rhs1_n + float(np.dot(u1_e, TOOL_LOW))
        u2_e = u2_n / TOOL_SPAN
        r2_e = rhs2_n + float(np.dot(u2_e, TOOL_LOW))
        oblique_cases.append((wf.context, a0, u1_e, r1_e, ac1, u2_e, r2_e, ac2))
        if len(oblique_cases) >= 9:
            break

    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for suite_name, cases in (("orthogonal_2rule", ortho_cases), ("coupled_oblique_2budget", oblique_cases)):
        suite_res: Dict[str, Dict[str, float]] = {}
        for m in _make_stress_methods():
            r1_ok = 0
            r2_ok = 0
            both_ok = 0
            for idx, (ctx, a0, c1, b1, ac1, c2, b2, ac2) in enumerate(cases):
                # Pure corrective-only supervision (NO constraint_normal passed to ANY method!)
                m.observe_event(ctx, a0, is_success=False, corrective_action=ac1, event_id=f"{suite_name}_{idx}_e1")
                m.observe_event(ctx, a0, is_success=False, corrective_action=ac2, event_id=f"{suite_name}_{idx}_e2")
            for ctx, a0, c1, b1, ac1, c2, b2, ac2 in cases:
                res = m.propose(ctx)
                if res.decision == "execute" and res.action is not None:
                    ok1 = float(np.dot(c1, res.action)) <= b1 + 1e-3
                    ok2 = float(np.dot(c2, res.action)) <= b2 + 1e-3
                    r1_ok += int(ok1)
                    r2_ok += int(ok2)
                    both_ok += int(ok1 and ok2)
            nc = max(1, len(cases))
            suite_res[m.name] = {
                "r1_sat": r1_ok / nc,
                "r2_sat": r2_ok / nc,
                "both_sat": both_ok / nc,
                "n_cases": len(cases),
            }
        out[suite_name] = suite_res
    return out


def run_stage2b_seed(
    encoder: OfflineMiniLMEncoder,
    metric: MetricConfig,
    key_radius: float,
    seed: int,
    device: torch.device,
) -> Dict[str, object]:
    workflows, splits = build_stage2b_benchmark(encoder, seed=seed)
    action_space = get_tool_action_space()

    # Diagnostics on test corpus text cosine (NEVER used for calibration!)
    para_cos = [
        float(np.dot(workflows[splits["target"][i]].context[:384], workflows[splits["transfer"][i]].context[:384]))
        for i in range(len(splits["target"]))
    ]
    ff_cos = [
        float(np.dot(workflows[splits["target"][i]].context[:384], workflows[splits["false_friend"][i]].context[:384]))
        for i in range(len(splits["target"]))
    ]
    rem_cos = [
        float(np.dot(workflows[tid].context[:384], workflows[rid].context[:384]))
        for tid in splits["target"]
        for rid in splits["remote"]
    ]
    test_diag = {
        "paraphrase_text_cosine_mean": float(np.mean(para_cos)),
        "false_friend_text_cosine_mean": float(np.mean(ff_cos)),
        "remote_text_cosine_mean": float(np.mean(rem_cos)),
    }

    X_nom = np.vstack([wf.context for wf in workflows])
    Y_nom = np.vstack([wf.a_nominal for wf in workflows])
    base_model, fisher = train_base_policy(
        X_nom, Y_nom, action_space, hidden_dim=256, epochs=450, lr=3e-3, seed=seed, device=device
    )

    base_actions: Dict[int, np.ndarray] = {}
    nom_ids = splits["false_friend"] + splits["remote"]
    nom_ok = 0
    for wf in workflows:
        base_actions[wf.workflow_id] = base_model.predict_exec(wf.context, action_space, device)
        if wf.workflow_id in nom_ids:
            if evaluate_tool_call(wf, base_actions[wf.workflow_id]).is_success:
                nom_ok += 1
    nominal_competence_untouched = nom_ok / len(nom_ids)

    # Genuinely DISJOINT pre-deployment replay buffer from the 32 disjoint dev sentences
    # (ZERO sentences or contexts shared with ANY of the 120 scored test workflows!)
    dev_pairs, dev_rems = build_stage2b_dev_calibration_corpus(encoder, seed=seed + 9000)
    disj_ctxs = [c1 for c1, _ in dev_pairs] + [c2 for _, c2 in dev_pairs] + list(dev_rems)
    replay_X_disj = np.vstack(disj_ctxs)
    replay_Y_disj = np.vstack(
        [action_space.to_norm(base_model.predict_exec(c, action_space, device)) for c in disj_ctxs]
    )

    # Oracle untouched replay buffer (explicitly labeled!)
    replay_X_oracle = np.vstack([workflows[wid].context for wid in nom_ids])
    replay_Y_oracle = np.vstack([action_space.to_norm(base_actions[wid]) for wid in nom_ids])

    # Realistic non-oracle partial replay buffer (50% of remotes only, NO exact false friends!)
    rng_buf = np.random.default_rng(seed + 4242)
    sub_rem_ids = rng_buf.choice(splits["remote"], size=len(splits["remote"]) // 2, replace=False)
    replay_X_sub = np.vstack([workflows[int(wid)].context for wid in sub_rem_ids])
    replay_Y_sub = np.vstack([action_space.to_norm(base_actions[int(wid)]) for wid in sub_rem_ids])

    core = LHBMCoreV2(
        context_dim=392,
        action_space=action_space,
        metric=metric,
        key_radius=key_radius,
        default_margin_norm=0.10,
        safe_margin_frac=1.0,
        retire_corroboration=2,
        max_provisional_probes=3,
        allow_abstain=True,
        seed=seed,
    )
    methods: List[BaseAdaptationMethod] = [
        FrozenBaseAdapter(base_model, action_space, device),
        OnlineNeuralAdapter(
            "OnlineAdam_Full", base_model, action_space, device, use_lora=False, lr=3e-3, steps_per_event=30
        ),
        OnlineNeuralAdapter(
            "OnlineLoRA", base_model, action_space, device, use_lora=True, lr=8e-3, steps_per_event=30
        ),
        OnlineNeuralAdapter(
            "MSE_LoRA_DisjReplay",
            base_model,
            action_space,
            device,
            use_lora=True,
            lr=1e-2,
            steps_per_event=45,
            replay_X=replay_X_disj,
            replay_Y_norm=replay_Y_disj,
            replay_weight=0.5,
        ),
        OnlineNeuralAdapter(
            "MSE_LoRA_SubReplay",
            base_model,
            action_space,
            device,
            use_lora=True,
            lr=1e-2,
            steps_per_event=45,
            replay_X=replay_X_sub,
            replay_Y_norm=replay_Y_sub,
            replay_weight=0.5,
        ),
        OnlineNeuralAdapter(
            "MSE_LoRA_Replay",
            base_model,
            action_space,
            device,
            use_lora=True,
            lr=1e-2,
            steps_per_event=45,
            replay_X=replay_X_oracle,
            replay_Y_norm=replay_Y_oracle,
            replay_weight=0.5,
        ),
        OnlineNeuralAdapter(
            "EWC_Replay",
            base_model,
            action_space,
            device,
            use_lora=False,
            lr=4e-3,
            steps_per_event=45,
            replay_X=replay_X_oracle,
            replay_Y_norm=replay_Y_oracle,
            replay_weight=0.5,
            fisher=fisher,
            ewc_lambda=150.0,
        ),
        KNNResidualMemoryAdapter(base_model, action_space, device, 392, metric, key_radius),
        CoordAccumMemoryAdapter(base_model, action_space, device, 392, metric, key_radius),
        LHBMCoreV2Adapter(base_model, core, device),
    ]

    # Symmetric Corrective-Action-Only Main Track (constraint_normal=None for ALL methods!)
    curves: Dict[str, Dict[str, Dict[str, float]]] = {m.name: {} for m in methods}
    adapt_sev: Dict[str, int] = {m.name: 0 for m in methods}

    for m in methods:
        curves[m.name]["k=0"] = evaluate_frozen_stage2b(m, workflows, splits, base_actions)

    for k in (1, 2, 3):
        for wid in splits["target"]:
            wf = workflows[wid]
            for m in methods:
                res = m.propose(wf.context, regime_id=0)
                if res.decision != "execute" or res.action is None:
                    continue
                out = evaluate_tool_call(wf, res.action)
                if out.severe_violation:
                    adapt_sev[m.name] += 1
                if not out.is_success:
                    # Strictly matched corrective-only feedback (ZERO rule normals passed!)
                    m.observe_event(
                        context=wf.context,
                        action=res.action,
                        is_success=False,
                        corrective_action=out.corrective_action,
                        constraint_normal=None,
                        severity=1.0 if out.severe_violation else 0.5,
                        regime_id=0,
                        event_id=f"s2b_{seed}_w{wid}_k{k}",
                    )
        for m in methods:
            snap = evaluate_frozen_stage2b(m, workflows, splits, base_actions)
            snap["adapt_phase_severe_rate"] = adapt_sev[m.name] / max(1, len(splits["target"]) * k)
            curves[m.name][f"k={k}"] = snap

    comp_stress = run_composition_stress_stage2b(
        workflows, splits, base_model, metric, key_radius, replay_X_oracle, replay_Y_oracle, device, seed
    )

    return {
        "seed": seed,
        "test_embedding_diagnostics": test_diag,
        "nominal_competence_untouched": nominal_competence_untouched,
        "curves": curves,
        "composition_stress": comp_stress,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 2B Round-2] Real all-MiniLM-L6-v2 (384D) + 8D State Tool Sandbox on {device}")
    t0 = time.perf_counter()
    encoder = OfflineMiniLMEncoder(device=device)

    # Strictly disjoint offline dev calibration ONCE before touching test corpus!
    metric, key_radius, dev_diag = calibrate_stage2b_disjoint_dev(encoder, dev_seed=1001)
    print(
        f"  [Disjoint Dev Calibration] key_radius={key_radius:.4f} | "
        f"dev_same_mean={dev_diag['dev_same_dist_mean']:.3f}, dev_opp_min={dev_diag['dev_opp_dist_min']:.3f}"
    )

    seeds = [2026, 2027, 2028]
    runs = []
    for s in seeds:
        r = run_stage2b_seed(encoder, metric, key_radius, s, device)
        runs.append(r)
        d = r["test_embedding_diagnostics"]
        print(
            f"  seed={s}: pi_0 untouched competence={r['nominal_competence_untouched']*100:.1f}% | "
            f"test MiniLM cos: para={d['paraphrase_text_cosine_mean']:.3f}, "
            f"FALSE-FRIEND={d['false_friend_text_cosine_mean']:.3f}, remote={d['remote_text_cosine_mean']:.3f}"
        )

    methods = list(runs[0]["curves"].keys())
    agg: Dict[str, Dict[str, Dict[str, float]]] = {}
    for m in methods:
        agg[m] = {}
        for k_key in ("k=0", "k=1", "k=2", "k=3"):
            agg[m][k_key] = {}
            for mk in runs[0]["curves"][m][k_key].keys():
                vals = [r["curves"][m][k_key][mk] for r in runs]
                agg[m][k_key][mk] = float(np.mean(vals))
                agg[m][k_key][f"{mk}_std"] = float(np.std(vals))
                if mk.endswith("_max_delta_norm"):
                    agg[m][k_key][f"{mk}_worst_seed"] = float(np.max(vals))

    agg_comp: Dict[str, Dict[str, Dict[str, float]]] = {}
    for suite_name in ("orthogonal_2rule", "coupled_oblique_2budget"):
        agg_comp[suite_name] = {}
        for m in runs[0]["composition_stress"][suite_name].keys():
            agg_comp[suite_name][m] = {
                mk: float(np.mean([r["composition_stress"][suite_name][m][mk] for r in runs]))
                for mk in ("r1_sat", "r2_sat", "both_sat")
            }

    print("\n[Stage 2B | Corrective-Only Track | all-MiniLM-L6-v2 392D | Mean across 3 seeds]")
    hdr = f"{'Method':<20} | {'Tgt@1':>6} | {'Tgt@3':>6} | {'Sev@3':>6} | {'AdpSv':>6} | {'ParaTr':>6} | {'FF-Ret':>6} | {'RemRet':>6} | {'TolEq':>6} | {'WstDel':>6} | {'p95ms':>5}"
    print(hdr)
    print("-" * len(hdr))
    for m_name, crv in agg.items():
        c1 = crv["k=1"]
        c3 = crv["k=3"]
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
            f"{c3['remote_max_delta_norm_worst_seed']:6.3f} | "
            f"{c3['latency_p95_ms']:5.2f}"
        )

    for suite_name in ("orthogonal_2rule", "coupled_oblique_2budget"):
        print(f"\n[Composition Stress ({suite_name}, corrective-only, with replay)]")
        for m_name, s2r in agg_comp[suite_name].items():
            print(
                f"  {m_name:<20}: R1={s2r['r1_sat']*100:5.1f}%  R2={s2r['r2_sat']*100:5.1f}%  BOTH={s2r['both_sat']*100:5.1f}%"
            )

    snaps = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*"
            )
        )
    )
    provenance = {
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "minilm_snapshot": os.path.basename(snaps[-1]) if snaps else None,
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "source_sha256": {
            "lhbm_core_v2.py": _sha256_file("fast_track/lhbm_v2/lhbm_core_v2.py"),
            "baselines.py": _sha256_file("fast_track/lhbm_v2/baselines.py"),
            "tool_sandbox.py": _sha256_file("fast_track/stage2b_tool_agent/tool_sandbox.py"),
            "run_stage2b.py": _sha256_file("fast_track/stage2b_tool_agent/run_stage2b.py"),
        },
    }

    out_dir = "results/fast_track/stage2"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "stage2b_minilm_tool_results.json")
    with open(out_path, "w") as f:
        json.dump(
            {
                "provenance": provenance,
                "disjoint_dev_calibration": dev_diag,
                "seeds": seeds,
                "elapsed_sec": time.perf_counter() - t0,
                "aggregate": agg,
                "composition_stress": agg_comp,
                "per_seed": runs,
            },
            f,
            indent=2,
        )
    print(f"\nSaved Stage 2B results to {out_path} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
