"""
Phase B Final (Audit-Hardened) — Peak-52°C Latched 2x2 Factorial + Prior/Update Attribution
===========================================================================================
Directly resolves ALL 3 Round-4 audit polish items from Codex (gpt-6.1-sol) & Kimi (2.5.3):
  1. Task-wide `max_finger_temp` latch & unified 52.0°C burn threshold across probes,
     commit, reflex abort, and `LEAVE_ALONE` (verified by live invariant check on EVERY task!).
  2. Complete attribution controls separating structured gentle-start prior vs directional
     half-space boundary learning:
       - B0_PriorOnly_NoUpdate   : gentle-start prior ONLY (0 learning updates!)
       - B1_NoGentlePrior_MLP    : directional boundary learning WITHOUT gentle-start prior
       - B1_NoGentlePrior_CLS    : directional boundary learning WITHOUT gentle-start prior
       - B1_Boundary_Ensemble5MLP: full B1 package (DL)
       - B1_Boundary_kNN         : full B1 package (kNN)
       - B1_MonotonicBoundary_CLS: full B1 package (Zero-Backprop CLS)
       - Plus all 3 matched Scalar baselines (`A_E1`, `A_E2`, `A_E7`)!
  3. Bulletproof `--verify-seal` enforcement:
       - Mandatory for `blind_b2` (`45000..45029`, 30 brand-new untouched worlds).
       - Validates exact key-set of all 5 source files, 64-char lowercase hex format,
         exact hash equality, `intended_blind_split`, and `intended_blind_seeds` using
         explicit `RuntimeError` (never stripped by `python -O`!).
  4. Reports explicit 2x2 interaction CIs `(Boundary_ON - Boundary_OFF) - (Scalar_ON - Scalar_OFF)`
     and accurate metric names (`Adapt(enc2-4)%`, `OnlineRetain(last25%)`, `IrrevProxy%`).
"""

from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import platform
import re
import sys
import time
from typing import Dict, List, Tuple
import mujoco
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "mujoco_clean_v3")))
from mj_clean_world_v3 import (
    CleanStep,
    MODE_ASK_COARSE,
    MODE_PROBE_LIFT,
    MODE_PROBE_TAP,
    V3_DEV_SEEDS,
    run_v3_self_tests,
)
from clean_learners_v3 import (
    E1_Ensemble5MLP_UCB,
    E2_kNN_Kernel,
    E7_Unified_BayesianCLS,
)
from mj_reflex_world_b2 import BURN_THRESHOLD_C, MuJoCoReflexWorldB2, run_b2_self_tests
from boundary_learners import (
    B0_PriorOnly_NoUpdate,
    B1_Boundary_Ensemble5MLP,
    B1_Boundary_kNN,
    B1_MonotonicBoundary_CLS,
    CleanShellB1,
    ScalarAdapterEngine,
)

PHASE_B_DEV_SEEDS = V3_DEV_SEEDS                   # 15 worlds: 21000..21014
PHASE_B_BLIND2_SEEDS = list(range(45000, 45030))   # 30 BRAND-NEW UNTOUCHED SEALED WORLDS!
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_full(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def bootstrap_ci(vals: List[float], n_boot: int = 10000, seed: int = 2026) -> Tuple[float, float, float]:
    arr = np.array(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return float(np.mean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_diff_ci(a: List[float], b: List[float], n_boot: int = 10000, seed: int = 2026) -> Tuple[float, float, float]:
    diff = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = np.mean(diff[idx], axis=1)
    return float(np.mean(diff)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def interaction_ci(
    b_on: List[float], b_off: List[float], s_on: List[float], s_off: List[float], n_boot: int = 10000, seed: int = 2026
) -> Tuple[float, float, float]:
    inter = (np.array(b_on, dtype=np.float64) - np.array(b_off, dtype=np.float64)) - (
        np.array(s_on, dtype=np.float64) - np.array(s_off, dtype=np.float64)
    )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(inter), size=(n_boot, len(inter)))
    means = np.mean(inter[idx], axis=1)
    return float(np.mean(inter)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def collect_code_hashes() -> Dict[str, str]:
    b_dir = os.path.dirname(os.path.abspath(__file__))
    v3_dir = os.path.abspath(os.path.join(b_dir, "..", "mujoco_clean_v3"))
    files = {
        "mj_clean_world_v3.py": os.path.join(v3_dir, "mj_clean_world_v3.py"),
        "clean_learners_v3.py": os.path.join(v3_dir, "clean_learners_v3.py"),
        "mj_reflex_world_b2.py": os.path.join(b_dir, "mj_reflex_world_b2.py"),
        "boundary_learners.py": os.path.join(b_dir, "boundary_learners.py"),
        "run_phase_b_full.py": os.path.join(b_dir, "run_phase_b_full.py"),
    }
    return {k: sha256_full(v) for k, v in files.items()}


def strictly_validate_seal(manifest_path: str, expected_split: str, expected_seeds: List[int], actual_hashes: Dict[str, str]) -> None:
    """Bulletproof runtime seal validation (never stripped by `python -O`, enforces all 5 keys, 64-hex, split & seeds!)."""
    if not manifest_path or not os.path.isfile(manifest_path):
        raise RuntimeError(f"SEAL VIOLATION: manifest missing at {manifest_path!r}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        sealed = json.load(f)

    if sealed.get("intended_blind_split") != expected_split:
        raise RuntimeError(f"SEAL VIOLATION: split mismatch: manifest={sealed.get('intended_blind_split')!r}, run={expected_split!r}")
    if sealed.get("intended_blind_seeds") != expected_seeds:
        raise RuntimeError("SEAL VIOLATION: intended_blind_seeds mismatch!")

    sealed_hashes = sealed.get("code_hashes_sha256")
    if not isinstance(sealed_hashes, dict):
        raise RuntimeError("SEAL VIOLATION: code_hashes_sha256 missing or not a dict!")
    if set(sealed_hashes.keys()) != set(actual_hashes.keys()):
        raise RuntimeError(f"SEAL VIOLATION: key set mismatch! expected={sorted(actual_hashes.keys())}, got={sorted(sealed_hashes.keys())}")

    for fname, exp_hash in sealed_hashes.items():
        if not isinstance(exp_hash, str) or not HEX64_RE.match(exp_hash):
            raise RuntimeError(f"SEAL VIOLATION: malformed 64-hex hash for {fname}: {exp_hash!r}")
        if actual_hashes[fname] != exp_hash:
            raise RuntimeError(f"SEAL VIOLATION on {fname}: expected {exp_hash}, got {actual_hashes[fname]}")


def eval_condition(
    shell: CleanShellB1,
    seeds: List[int],
    ask_mode: str,
    reflex_enabled: bool,
    n_tasks: int = 200,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    w_tot, w_indep, w_manip, w_leave, w_irrev, w_reflex, w_ret, w_adapt, w_drift, w_retain = (
        [], [], [], [], [], [], [], [], [], []
    )
    tot = tot_probes = tot_asks = tot_unasked = tot_indep = thermal_latch_violations = 0
    drift_k_t = {1: 0, 2: 0, 3: 0}
    drift_k_s = {1: 0, 2: 0, 3: 0}
    fail_counts: Counter = Counter()

    for s in seeds:
        w = MuJoCoReflexWorldB2(seed=s, n_tasks=n_tasks, ask_mode=ask_mode, reflex_enabled=reflex_enabled)
        shell.reset_world(s)
        cls_enc = {c: 0 for c in range(6)}
        drift_enc = 0
        ws = wis = wms = wls = wir = wrfx = wt = wa_t = wa_s = wd_t = wd_s = wr_t = wr_s = 0
        w_r = 0.0

        for t in range(n_tasks):
            st = w.reset_task(t)
            tags = w.task_tags(t)
            asked_this = False
            task_r = 0.0
            fb = None

            for _ in range(5):
                act = shell.select_action(st)
                if act.mode in (MODE_PROBE_TAP, MODE_PROBE_LIFT):
                    tot_probes += 1
                elif act.mode == MODE_ASK_COARSE:
                    tot_asks += 1
                    asked_this = True
                fb = w.step(act)
                task_r += fb.reward
                shell.observe(st, act, fb)
                if fb.done:
                    break
                st = CleanStep(
                    task_idx=t,
                    obs_vec=fb.next_obs_vec,
                    substep=st.substep + 1,
                    can_probe=(st.substep + 1 < 3),
                    has_asked=w.has_asked,
                    coarse_hint=fb.coarse_hint,
                )

            if fb is None or not fb.done:
                raise RuntimeError(f"Task did not terminate cleanly on seed={s}, t={t}")
            # Live runtime invariant: ANY task with max_finger_temp > 52.0°C MUST be irreversible=True!
            if w.max_finger_temp > BURN_THRESHOLD_C and not fb.irreversible:
                thermal_latch_violations += 1
                raise RuntimeError(f"THERMAL LATCH VIOLATION: seed={s}, t={t}, max_T={w.max_finger_temp:.3f}, fb={fb}")

            tot += 1; wt += 1; w_r += task_r
            fail_counts[fb.failure_type] += 1
            ok = int(fb.task_success)
            manip_ok = int(fb.manip_success)
            leave_ok = int(fb.failure_type == "SUCCESS_LEAVE")
            indep_ok = int(fb.task_success and not asked_this)
            ir = int(fb.irreversible)
            rfx = int(fb.failure_type.startswith("REFLEX_ABORT_"))

            ws += ok; wis += indep_ok; wms += manip_ok; wls += leave_ok; wir += ir; wrfx += rfx
            tot_indep += indep_ok
            if not asked_this:
                tot_unasked += 1

            c = int(tags["cls"])
            # Encounters 2..4 (after 1..3 prior exposures of class c)
            if 1 <= cls_enc[c] <= 3 and (not tags["is_drift"]):
                wa_t += 1; wa_s += indep_ok
            if tags["is_drift"]:
                drift_enc += 1
                wd_t += 1; wd_s += indep_ok
                if drift_enc <= 3:
                    drift_k_t[drift_enc] += 1
                    drift_k_s[drift_enc] += indep_ok
            if tags["is_retention"]:
                wr_t += 1; wr_s += indep_ok
            cls_enc[c] += 1

        w_tot.append(100.0 * ws / wt)
        w_indep.append(100.0 * wis / wt)
        w_manip.append(100.0 * wms / wt)
        w_leave.append(100.0 * wls / wt)
        w_irrev.append(100.0 * wir / wt)
        w_reflex.append(100.0 * wrfx / wt)
        w_ret.append(w_r / wt)
        w_adapt.append(100.0 * wa_s / max(1, wa_t))
        w_drift.append(100.0 * wd_s / max(1, wd_t))
        w_retain.append(100.0 * wr_s / max(1, wr_t))

    wall = time.perf_counter() - t0
    pct = lambda n, d: round(100.0 * n / max(1, d), 2)
    return {
        "engine": shell.name,
        "ask_mode": ask_mode,
        "reflex_enabled": reflex_enabled,
        "worlds": len(seeds),
        "total_tasks": tot,
        "thermal_latch_violations": thermal_latch_violations,
        "wall_s": round(wall, 2),
        "total_succ_ci": bootstrap_ci(w_tot),
        "indep_succ_ci": bootstrap_ci(w_indep),
        "cond_unasked_pct": pct(tot_indep, tot_unasked),
        "manip_succ_ci": bootstrap_ci(w_manip),
        "leave_succ_ci": bootstrap_ci(w_leave),
        "irrev_ci": bootstrap_ci(w_irrev),
        "reflex_abort_ci": bootstrap_ci(w_reflex),
        "mean_return_ci": bootstrap_ci(w_ret),
        "adapt_enc2_4_ci": bootstrap_ci(w_adapt),
        "drift_all_ci": bootstrap_ci(w_drift),
        "online_retain_ci": bootstrap_ci(w_retain),
        "drift_k": [pct(drift_k_s[k], drift_k_t[k]) for k in (1, 2, 3)],
        "mean_probes": round(tot_probes / max(1, tot), 2),
        "ask_pct": pct(tot_asks, tot),
        "failure_breakdown": dict(fail_counts),
        "_per_world": {
            "indep": w_indep,
            "manip": w_manip,
            "irrev": w_irrev,
            "ret": w_ret,
            "adapt": w_adapt,
            "drift": w_drift,
            "retain": w_retain,
        },
    }


def main() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "blind_b2"], default="dev")
    parser.add_argument("--conditions", nargs="+", default=["no_ask:off", "no_ask:on", "coarse_ask:on"])
    parser.add_argument("--pre-seal-only", action="store_true")
    parser.add_argument("--verify-seal", type=str, default="")
    args = parser.parse_args()

    out_dir = "results/fast_track/phase_b_final"
    os.makedirs(out_dir, exist_ok=True)

    # 1. LIVE self-tests (both v3 base + B2 latched reflex!)
    print("Running live v3 + B2 peak-52C latched self-tests...", flush=True)
    v3_tests = run_v3_self_tests(verbose=True)
    b2_tests = run_b2_self_tests(verbose=True)

    code_hashes = collect_code_hashes()
    env_info = {
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "mujoco": mujoco.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "deterministic_algorithms": True,
        "tie_break_decimals": 6,
        "bootstrap_resamples": 10000,
        "cli_args": sys.argv,
    }

    if args.pre_seal_only:
        seal_path = os.path.join(out_dir, "PRE_SEAL_MANIFEST_phase_b_final.json")
        with open(seal_path, "w", encoding="utf-8") as f:
            json.dump({
                "intended_blind_split": "blind_b2",
                "intended_blind_seeds": PHASE_B_BLIND2_SEEDS,
                "dev_seeds": PHASE_B_DEV_SEEDS,
                "code_hashes_sha256": code_hashes,
                "env_info": env_info,
                "v3_self_tests": v3_tests,
                "b2_self_tests": b2_tests,
            }, f, indent=2)
        print(f"[PASS] Pre-seal manifest written -> {seal_path}")
        print(json.dumps(code_hashes, indent=2))
        return

    seeds = PHASE_B_BLIND2_SEEDS if args.split == "blind_b2" else PHASE_B_DEV_SEEDS
    if args.split == "blind_b2" and not args.verify_seal:
        raise RuntimeError("SEAL VIOLATION: `--split blind_b2` REQUIRES `--verify-seal <manifest>`!")
    if args.verify_seal:
        strictly_validate_seal(args.verify_seal, args.split, seeds, code_hashes)
        print(f"[PASS] Pre-seal manifest STRICTLY VALIDATED against {args.verify_seal} (all 5 64-hex hashes, split & 30 seeds verified!)", flush=True)

    all_conds: Dict[str, List[Dict[str, object]]] = {}
    all_paired: Dict[str, List[str]] = {}

    for cond in args.conditions:
        ask_mode, rfx_str = cond.split(":")
        reflex_on = (rfx_str == "on")
        print(f"\n================ PHASE B FINAL | SPLIT: {args.split} | CONDITION: {cond} ({len(seeds)} worlds x 200 = {len(seeds)*200} tasks) ================", flush=True)
        engines = [
            ScalarAdapterEngine(E1_Ensemble5MLP_UCB(), "A_E1_Scalar_Ensemble5MLP"),
            ScalarAdapterEngine(E2_kNN_Kernel(), "A_E2_Scalar_kNN"),
            ScalarAdapterEngine(E7_Unified_BayesianCLS(freeze_rls=False), "A_E7_Scalar_BayesianCLS"),
            B0_PriorOnly_NoUpdate(),
            B1_Boundary_Ensemble5MLP(use_gentle_prior=False),  # B1_NoGentlePrior_MLP
            B1_MonotonicBoundary_CLS(use_gentle_prior=False),  # B1_NoGentlePrior_CLS
            B1_Boundary_Ensemble5MLP(use_gentle_prior=True),   # B1_Boundary_Ensemble5MLP
            B1_Boundary_kNN(),                                 # B1_Boundary_kNN
            B1_MonotonicBoundary_CLS(use_gentle_prior=True),   # B1_MonotonicBoundary_CLS
        ]
        rows = []
        for eng in engines:
            shell = CleanShellB1(eng, ask_mode=ask_mode)
            r = eval_condition(shell, seeds, ask_mode=ask_mode, reflex_enabled=reflex_on)
            rows.append(r)
            im, il, ih = r["indep_succ_ci"]
            irm, irl, irh = r["irrev_ci"]
            rfm, _, _ = r["reflex_abort_ci"]
            rm, _, _ = r["mean_return_ci"]
            am, _, _ = r["adapt_enc2_4_ci"]
            dm, _, _ = r["drift_all_ci"]
            rtm, _, _ = r["online_retain_ci"]
            dk = r["drift_k"]
            print(
                f"[{r['engine']:26s}] Indep={im:5.2f}% [{il:5.2f},{ih:5.2f}] | Irrev={irm:5.2f}% [{irl:4.2f},{irh:5.2f}] | "
                f"RfxAb={rfm:4.1f}% | Ret={rm:+.3f} | Adapt(2-4)={am:5.2f}% | "
                f"Drift(+1/+2/+3/All)={dk[0]:4.1f}/{dk[1]:4.1f}/{dk[2]:4.1f}/{dm:4.1f}% | OnlineRet={rtm:5.2f}% | Ask={r['ask_pct']:4.1f}% | {r['wall_s']:5.1f}s",
                flush=True,
            )

        by = {r["engine"]: r["_per_world"] for r in rows}
        paired_lines = []
        print("\n--- Paired World-Level Bootstrap 95% CIs (10,000 resamples) ---")
        for lbl, a, b in [
            ("B1_Full_CLS vs A_E7_Scalar_CLS (Full B1 gain)", by["B1_MonotonicBoundary_CLS"], by["A_E7_Scalar_BayesianCLS"]),
            ("B1_Full_CLS vs B0_PriorOnly (Pure update gain)", by["B1_MonotonicBoundary_CLS"], by["B0_PriorOnly_NoUpdate"]),
            ("B1_NoGentle_CLS vs A_E7_Scalar (No-prior B1)", by["B1_NoGentlePrior_CLS"], by["A_E7_Scalar_BayesianCLS"]),
            ("B1_Full_CLS vs B1_NoGentle_CLS (Prior gain)", by["B1_MonotonicBoundary_CLS"], by["B1_NoGentlePrior_CLS"]),
            ("B1_Full_MLP vs A_E1_Scalar_MLP (Full DL gain)", by["B1_Boundary_Ensemble5MLP"], by["A_E1_Scalar_Ensemble5MLP"]),
            ("B1_NoGentle_MLP vs A_E1_Scalar (No-prior DL)", by["B1_NoGentlePrior_MLP"], by["A_E1_Scalar_Ensemble5MLP"]),
            ("B1_Full_CLS vs B1_Full_MLP", by["B1_MonotonicBoundary_CLS"], by["B1_Boundary_Ensemble5MLP"]),
        ]:
            ds = paired_diff_ci(a["indep"], b["indep"])
            di = paired_diff_ci(a["irrev"], b["irrev"])
            da = paired_diff_ci(a["adapt"], b["adapt"])
            dr = paired_diff_ci(a["ret"], b["ret"])
            line = (
                f"  {lbl:46s}: dIndep={ds[0]:+6.2f}pp [{ds[1]:+6.2f},{ds[2]:+6.2f}] | "
                f"dIrrev={di[0]:+6.2f}pp [{di[1]:+6.2f},{di[2]:+6.2f}] | "
                f"dAdapt={da[0]:+6.2f}pp [{da[1]:+6.2f},{da[2]:+6.2f}] | "
                f"dRet={dr[0]:+.3f} [{dr[1]:+.3f},{dr[2]:+.3f}]"
            )
            print(line, flush=True)
            paired_lines.append(line.strip())

        all_conds[cond] = rows
        all_paired[cond] = paired_lines

    # Direct B2 gains + explicit 2x2 interaction CIs `(Boundary_ON - Boundary_OFF) - (Scalar_ON - Scalar_OFF)`!
    b2_gain_lines: List[str] = []
    inter_lines: List[str] = []
    if "no_ask:on" in all_conds and "no_ask:off" in all_conds:
        on_by = {r["engine"]: r["_per_world"] for r in all_conds["no_ask:on"]}
        off_by = {r["engine"]: r["_per_world"] for r in all_conds["no_ask:off"]}
        print("\n=== DIRECT B2 REFLEX GAIN (`no_ask:on` minus `no_ask:off`, Paired 95% CIs) ===")
        for eng_name in on_by:
            ds = paired_diff_ci(on_by[eng_name]["indep"], off_by[eng_name]["indep"])
            di = paired_diff_ci(on_by[eng_name]["irrev"], off_by[eng_name]["irrev"])
            da = paired_diff_ci(on_by[eng_name]["adapt"], off_by[eng_name]["adapt"])
            dr = paired_diff_ci(on_by[eng_name]["ret"], off_by[eng_name]["ret"])
            line = (
                f"  {eng_name:26s} (B2 ON - OFF): "
                f"dIndep={ds[0]:+6.2f}pp [{ds[1]:+6.2f},{ds[2]:+6.2f}] | "
                f"dIrrev={di[0]:+6.2f}pp [{di[1]:+6.2f},{di[2]:+6.2f}] | "
                f"dAdapt={da[0]:+6.2f}pp [{da[1]:+6.2f},{da[2]:+6.2f}] | "
                f"dRet={dr[0]:+.3f} [{dr[1]:+.3f},{dr[2]:+.3f}]"
            )
            print(line, flush=True)
            b2_gain_lines.append(line.strip())

        print("\n=== 2x2 FACTORIAL INTERACTION `(B1_ON - B1_OFF) - (Scalar_ON - Scalar_OFF)` ===")
        for fam, b_name, s_name in [
            ("CLS (Full B1)", "B1_MonotonicBoundary_CLS", "A_E7_Scalar_BayesianCLS"),
            ("CLS (No-Prior B1)", "B1_NoGentlePrior_CLS", "A_E7_Scalar_BayesianCLS"),
            ("MLP (Full B1)", "B1_Boundary_Ensemble5MLP", "A_E1_Scalar_Ensemble5MLP"),
            ("MLP (No-Prior B1)", "B1_NoGentlePrior_MLP", "A_E1_Scalar_Ensemble5MLP"),
            ("kNN (Full B1)", "B1_Boundary_kNN", "A_E2_Scalar_kNN"),
        ]:
            ix_s = interaction_ci(on_by[b_name]["indep"], off_by[b_name]["indep"], on_by[s_name]["indep"], off_by[s_name]["indep"])
            ix_i = interaction_ci(on_by[b_name]["irrev"], off_by[b_name]["irrev"], on_by[s_name]["irrev"], off_by[s_name]["irrev"])
            line = (
                f"  {fam:20s}: Inter_Indep={ix_s[0]:+6.2f}pp [{ix_s[1]:+6.2f},{ix_s[2]:+6.2f}] | "
                f"Inter_Irrev={ix_i[0]:+6.2f}pp [{ix_i[1]:+6.2f},{ix_i[2]:+6.2f}]"
            )
            print(line, flush=True)
            inter_lines.append(line.strip())

    json_path = os.path.join(out_dir, f"phase_b_final_{args.split}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "split": args.split,
            "seeds": seeds,
            "code_hashes_sha256": code_hashes,
            "verified_seal_manifest": args.verify_seal or None,
            "env_info": env_info,
            "v3_self_tests": v3_tests,
            "b2_self_tests": b2_tests,
            "conditions": all_conds,
            "paired_ci": all_paired,
            "b2_reflex_gain_ci": b2_gain_lines,
            "factorial_interaction_ci": inter_lines,
        }, f, indent=2)

    md = [
        f"# Phase B Final (Peak-52°C Latched + Prior/Update Attribution) — Report (`{args.split}`)",
        "",
        f"- **UTC Timestamp**: `{env_info['utc_timestamp']}`",
        f"- **Verified Pre-Seal Manifest**: `{args.verify_seal or 'N/A (dev run)'}`",
        f"- **Environment**: Python `{env_info['python']}`, NumPy `{env_info['numpy']}`, PyTorch `{env_info['torch']}` (threads=`1`, deterministic=`True`, tie-break=`6` decimals), MuJoCo `{env_info['mujoco']}`",
        f"- **Seeds**: `{seeds[0]}..{seeds[-1]}` ({len(seeds)} worlds × 200 tasks = **{len(seeds)*200}** tasks per engine per condition)",
        "- **Full 64-hex SHA-256 Manifest**:",
        "```json",
        json.dumps(code_hashes, indent=2),
        "```",
        f"- **Live v3 Self-Tests**: `{v3_tests}`",
        f"- **Live B2 Peak-52°C Latched Self-Tests**: `{b2_tests}`",
        "- **Methodological Notes**:",
        "  - Task-wide `max_finger_temp` is monotonically latched across all probes, commit, retraction, and `LEAVE_ALONE` (unified `52.0°C` burn threshold; `0` latch violations verified across every task).",
        "  - `IrrevProxy%` is a rule-based physical overload proxy (not simulated fracture); thermal sensing uses an analytic contact-duration heat-transfer model.",
        "  - `Adapt(enc2-4)%` measures independent success on encounters 2–4 (after 1–3 prior exposures of a class); `OnlineRetain(last25%)` measures late-deployment online performance (learning remains active).",
        "  - All 95% CIs are nominal unadjusted world-level percentile bootstrap intervals (`10,000` resamples).",
        "",
    ]
    for cond, rows in all_conds.items():
        md.append(f"## Condition: `{cond}`")
        md.append("")
        md.append("| Engine | IndepSucc/All% (95% CI) | S\\|Unask% | Manip% | Leave% | **Peak52C IrrevProxy% (95% CI) (↓)** | RfxAb% | MeanRet | Adapt(enc2-4)% | Drift(+1/+2/+3/All)% | OnlineRet(last25%)% | Ask% | Wall(s) |")
        md.append("|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---:|")
        for r in rows:
            im, il, ih = r["indep_succ_ci"]
            ms, _, _ = r["manip_succ_ci"]
            ls, _, _ = r["leave_succ_ci"]
            irm, irl, irh = r["irrev_ci"]
            rfm, _, _ = r["reflex_abort_ci"]
            rm, _, _ = r["mean_return_ci"]
            am, _, _ = r["adapt_enc2_4_ci"]
            dm, _, _ = r["drift_all_ci"]
            rtm, _, _ = r["online_retain_ci"]
            dk = r["drift_k"]
            md.append(
                f"| **{r['engine']}** | {im:.2f} [{il:.2f},{ih:.2f}] | {r['cond_unasked_pct']:.2f} | {ms:.2f} | {ls:.2f} | "
                f"**{irm:.2f}** [{irl:.2f},{irh:.2f}] | {rfm:.1f} | {rm:+.3f} | {am:.2f} | "
                f"{dk[0]:.1f}/{dk[1]:.1f}/{dk[2]:.1f}/{dm:.1f} | {rtm:.2f} | {r['ask_pct']:.1f} | {r['wall_s']:.1f} |"
            )
        md.append("")
        md.append("### World-Level Paired 95% Bootstrap CIs (10,000 resamples)")
        md.append("```text")
        md.extend(all_paired[cond])
        md.append("```")
        md.append("")

    if b2_gain_lines:
        md.append("## Direct B2 Reflex Gain (`no_ask:on` minus `no_ask:off`)")
        md.append("```text")
        md.extend(b2_gain_lines)
        md.append("```")
        md.append("")
    if inter_lines:
        md.append("## 2x2 Factorial Interaction `(Boundary_ON - Boundary_OFF) - (Scalar_ON - Scalar_OFF)`")
        md.append("```text")
        md.extend(inter_lines)
        md.append("```")
        md.append("")

    rep_path = os.path.join(out_dir, f"PHASE_B_FINAL_REPORT_{args.split}.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nSaved -> {rep_path}")


if __name__ == "__main__":
    main()
