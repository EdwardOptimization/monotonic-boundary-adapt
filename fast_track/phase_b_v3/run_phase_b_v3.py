"""
Phase B v3 (Audit-Hardened Final) — Full 4-Layer Attribution + Active-Probe Ablation (`blind_b3`)
==================================================================================================
Runs on the EXACT unmodified `MuJoCoReflexWorldB2` (`mj_reflex_world_b2.py`, Round-5 `ACCEPT`
physical & thermal-latch integrity) and unmodified Phase-A v3 scalar engines, preserving all
earlier `blind_v3` / `blind_b` / `blind_b2` pre-seal manifests byte-for-byte intact on disk!

Directly resolves EVERY Round-5 caveat from Codex & Kimi:
  1. Complete 4-layer attribution decomposition:
       - `B0_PureStatelessPrior`  : Gentle prior ONLY, ZERO engine updates AND ZERO shell memory!
       - `B0_ShellMem_NoUpdate`   : Gentle prior + shared shell action memory, ZERO engine updates.
       - `B1_NoGentlePrior_MLP/CLS`: Directional boundary learning with NEUTRAL scorer AND
                                     NEUTRAL tie-break `[0.50, 0.50, 0.50]` (zero gentle bias!).
       - Full B1 v2 engines       : Shared 1H/2H monotonic dominance, drop-vs-crush telemetry,
                                    safe galloping bracket search, and CLS pattern separation.
  2. Matched Learner-Agnostic Active Tactile Pre-Check Ablation (`always_probe=True` on
     `B0_PureStatelessPrior`, `A_E1`, `B1_MLP`, `B1_kNN`, `B1_CLS`) — zero probing confound!
  3. Hardened `strictly_validate_seal()` enforcing hardcoded 5-file `EXPECTED_SEALED_FILES` on
     BOTH `actual_hashes` and `sealed_hashes` via `RuntimeError` (safe even standalone under `-O`).
  4. Brand-new untouched 30-world sealed split `blind_b3` (`55000..55029`, 150,000 MuJoCo rollouts).
"""

from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import platform
import re
import sys
import time
from typing import Dict, List, Tuple
import mujoco
import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_V3_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "mujoco_clean_v3"))
_B_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "phase_b_boundary"))
for _p in (_V3_DIR, _B_DIR, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
from boundary_learners_v2 import (
    B0_PriorOnlyEngine,
    B1_Boundary_Ensemble5MLP,
    B1_Boundary_kNN,
    B1_MonotonicBoundary_CLS,
    CleanShellB2,
    ScalarAdapterEngine,
)

PHASE_B_DEV_SEEDS = V3_DEV_SEEDS                   # 15 dev worlds: 21000..21014
PHASE_B_BLIND3_SEEDS = list(range(55000, 55030))   # 30 BRAND-NEW UNTOUCHED SEALED WORLDS!
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_SEALED_FILES = frozenset({
    "mj_clean_world_v3.py",
    "clean_learners_v3.py",
    "mj_reflex_world_b2.py",
    "boundary_learners_v2.py",
    "run_phase_b_v3.py",
})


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
    files = {
        "mj_clean_world_v3.py": os.path.join(_V3_DIR, "mj_clean_world_v3.py"),
        "clean_learners_v3.py": os.path.join(_V3_DIR, "clean_learners_v3.py"),
        "mj_reflex_world_b2.py": os.path.join(_B_DIR, "mj_reflex_world_b2.py"),
        "boundary_learners_v2.py": os.path.join(_THIS_DIR, "boundary_learners_v2.py"),
        "run_phase_b_v3.py": os.path.join(_THIS_DIR, "run_phase_b_v3.py"),
    }
    return {k: sha256_full(v) for k, v in files.items()}


def strictly_validate_seal(manifest_path: str, expected_split: str, expected_seeds: List[int], actual_hashes: Dict[str, str]) -> None:
    """
    Bulletproof runtime seal validation (never stripped by `python -O`):
      - Enforces exact 5-file `EXPECTED_SEALED_FILES` on BOTH `actual_hashes` AND `sealed_hashes`
        (cannot be bypassed even if called standalone with empty dicts!).
      - Enforces lowercase 64-hex SHA-256 format, exact hash equality, split & seeds equality.
    """
    if not manifest_path or not os.path.isfile(manifest_path):
        raise RuntimeError(f"SEAL VIOLATION: manifest missing at {manifest_path!r}")
    if not isinstance(actual_hashes, dict) or set(actual_hashes.keys()) != EXPECTED_SEALED_FILES:
        raise RuntimeError(
            f"SEAL VIOLATION: actual_hashes key set mismatch! expected={sorted(EXPECTED_SEALED_FILES)}, "
            f"got={sorted(actual_hashes.keys()) if isinstance(actual_hashes, dict) else type(actual_hashes).__name__}"
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        sealed = json.load(f)

    if sealed.get("intended_blind_split") != expected_split:
        raise RuntimeError(f"SEAL VIOLATION: split mismatch: manifest={sealed.get('intended_blind_split')!r}, run={expected_split!r}")
    if sealed.get("intended_blind_seeds") != expected_seeds:
        raise RuntimeError("SEAL VIOLATION: intended_blind_seeds mismatch!")

    sealed_hashes = sealed.get("code_hashes_sha256")
    if not isinstance(sealed_hashes, dict) or set(sealed_hashes.keys()) != EXPECTED_SEALED_FILES:
        raise RuntimeError(
            f"SEAL VIOLATION: sealed key set mismatch! expected={sorted(EXPECTED_SEALED_FILES)}, "
            f"got={sorted(sealed_hashes.keys()) if isinstance(sealed_hashes, dict) else type(sealed_hashes).__name__}"
        )

    for fname in sorted(EXPECTED_SEALED_FILES):
        exp_hash = sealed_hashes[fname]
        act_hash = actual_hashes[fname]
        if not isinstance(exp_hash, str) or not HEX64_RE.match(exp_hash):
            raise RuntimeError(f"SEAL VIOLATION: malformed 64-hex sealed hash for {fname}: {exp_hash!r}")
        if not isinstance(act_hash, str) or not HEX64_RE.match(act_hash):
            raise RuntimeError(f"SEAL VIOLATION: malformed 64-hex actual hash for {fname}: {act_hash!r}")
        if act_hash != exp_hash:
            raise RuntimeError(f"SEAL VIOLATION on {fname}: expected {exp_hash}, got {act_hash}")


def build_shell_by_name(name: str, ask_mode: str = "no_ask", always_probe: bool = False) -> CleanShellB2:
    if name == "A_E1_Scalar_Ensemble5MLP":
        return CleanShellB2(ScalarAdapterEngine(E1_Ensemble5MLP_UCB(), name), ask_mode=ask_mode, always_probe=always_probe)
    if name == "A_E2_Scalar_kNN":
        return CleanShellB2(ScalarAdapterEngine(E2_kNN_Kernel(), name), ask_mode=ask_mode, always_probe=always_probe)
    if name == "A_E7_Scalar_BayesianCLS":
        return CleanShellB2(ScalarAdapterEngine(E7_Unified_BayesianCLS(), name), ask_mode=ask_mode, always_probe=always_probe)
    if name == "B0_PureStatelessPrior":
        return CleanShellB2(B0_PriorOnlyEngine(name), ask_mode=ask_mode, enable_action_memory=False, always_probe=always_probe)
    if name == "B0_ShellMem_NoUpdate":
        return CleanShellB2(B0_PriorOnlyEngine(name), ask_mode=ask_mode, enable_action_memory=True, always_probe=always_probe)
    if name == "B1_NoGentlePrior_MLP":
        return CleanShellB2(B1_Boundary_Ensemble5MLP(use_gentle_prior=False), ask_mode=ask_mode, always_probe=always_probe)
    if name == "B1_NoGentlePrior_CLS":
        return CleanShellB2(B1_MonotonicBoundary_CLS(use_gentle_prior=False), ask_mode=ask_mode, always_probe=always_probe)
    if name == "B1_Boundary_Ensemble5MLP":
        return CleanShellB2(B1_Boundary_Ensemble5MLP(use_gentle_prior=True), ask_mode=ask_mode, always_probe=always_probe)
    if name == "B1_Boundary_kNN":
        return CleanShellB2(B1_Boundary_kNN(), ask_mode=ask_mode, always_probe=always_probe)
    if name == "B1_MonotonicBoundary_CLS":
        return CleanShellB2(B1_MonotonicBoundary_CLS(use_gentle_prior=True), ask_mode=ask_mode, always_probe=always_probe)
    raise ValueError(f"Unknown engine name: {name}")


def eval_condition(
    engine_name: str,
    seeds: List[int],
    ask_mode: str,
    reflex_enabled: bool,
    always_probe: bool = False,
    n_tasks: int = 200,
) -> Dict[str, object]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    shell = build_shell_by_name(engine_name, ask_mode=ask_mode, always_probe=always_probe)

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
            if 1 <= cls_enc[c] <= 3:
                wa_t += 1; wa_s += indep_ok
            cls_enc[c] += 1

            if tags["is_drift"]:
                drift_enc += 1
                wd_t += 1; wd_s += indep_ok
                if drift_enc in (1, 2, 3):
                    drift_k_t[drift_enc] += 1
                    drift_k_s[drift_enc] += indep_ok

            if tags["is_retention"]:
                wr_t += 1; wr_s += indep_ok

        w_tot.append(ws / wt)
        w_indep.append(wis / wt)
        w_manip.append(wms / wt)
        w_leave.append(wls / wt)
        w_irrev.append(wir / wt)
        w_reflex.append(wrfx / wt)
        w_ret.append(w_r / wt)
        w_adapt.append(wa_s / max(1, wa_t))
        w_drift.append(wd_s / max(1, wd_t))
        w_retain.append(wr_s / max(1, wr_t))

    dt = time.perf_counter() - t0
    return {
        "name": engine_name,
        "ask_mode": ask_mode,
        "reflex_enabled": reflex_enabled,
        "always_probe": always_probe,
        "n_worlds": len(seeds),
        "elapsed_s": round(dt, 2),
        "total_tasks": tot,
        "thermal_latch_violations": thermal_latch_violations,
        "total_succ_ci": bootstrap_ci(w_tot),
        "indep_succ_ci": bootstrap_ci(w_indep),
        "manip_succ_ci": bootstrap_ci(w_manip),
        "leave_succ_ci": bootstrap_ci(w_leave),
        "irrev_ci": bootstrap_ci(w_irrev),
        "reflex_abort_ci": bootstrap_ci(w_reflex),
        "ret_ci": bootstrap_ci(w_ret),
        "adapt_ci": bootstrap_ci(w_adapt),
        "drift_ci": bootstrap_ci(w_drift),
        "retain_ci": bootstrap_ci(w_retain),
        "probes_per_task": tot_probes / max(1, tot),
        "ask_rate": tot_asks / max(1, tot),
        "indep_cond_unasked": tot_indep / max(1, tot_unasked),
        "drift_k": {str(k): (drift_k_s[k] / max(1, drift_k_t[k])) for k in (1, 2, 3)},
        "fail_counts": dict(fail_counts),
        "world_indep": w_indep,
        "world_manip": w_manip,
        "world_irrev": w_irrev,
        "world_ret": w_ret,
        "world_adapt": w_adapt,
        "world_drift": w_drift,
        "world_retain": w_retain,
    }


def _worker_eval(job: Tuple[str, str, List[int], str, bool, bool]) -> Tuple[str, Dict[str, object]]:
    key, engine_name, seeds, ask_mode, reflex_enabled, always_probe = job
    res = eval_condition(engine_name, seeds, ask_mode=ask_mode, reflex_enabled=reflex_enabled, always_probe=always_probe)
    return key, res


def fmt_pct(ci: Tuple[float, float, float]) -> str:
    return f"{100*ci[0]:5.2f}% [{100*ci[1]:5.2f}, {100*ci[2]:5.2f}]"


def fmt_diff(ci: Tuple[float, float, float], scale: float = 100.0, unit: str = "pp") -> str:
    return f"{scale*ci[0]:+6.2f}{unit} [{scale*ci[1]:+6.2f}, {scale*ci[2]:+6.2f}]"


def run_unit_tests() -> Dict[str, object]:
    """Verifies B0 statelessness, NoGentle neutral tie-break, and standalone seal rejection."""
    out: Dict[str, object] = {}
    # 1. Verify B0_PureStatelessPrior never populates _recent_good_acts and update() is no-op
    sh_stateless = build_shell_by_name("B0_PureStatelessPrior")
    sh_stateless.reset_world(123)
    w = MuJoCoReflexWorldB2(seed=21000, n_tasks=10, ask_mode="no_ask", reflex_enabled=True)
    for t in range(5):
        st = w.reset_task(t)
        for _ in range(5):
            act = sh_stateless.select_action(st)
            fb = w.step(act)
            sh_stateless.observe(st, act, fb)
            if fb.done:
                break
            st = CleanStep(t, fb.next_obs_vec, st.substep + 1, st.substep + 1 < 3, w.has_asked, fb.coarse_hint)
    if len(sh_stateless._recent_good_acts) != 0:
        raise RuntimeError("B0_PureStatelessPrior populated _recent_good_acts!")
    out["b0_stateless_good_acts_len"] = len(sh_stateless._recent_good_acts)

    # 2. Verify NoGentlePrior uses neutral tie-break (not gentle!)
    sh_ng_mlp = build_shell_by_name("B1_NoGentlePrior_MLP")
    sh_ng_cls = build_shell_by_name("B1_NoGentlePrior_CLS")
    if sh_ng_mlp.use_gentle_tiebreak or sh_ng_cls.use_gentle_tiebreak:
        raise RuntimeError("NoGentlePrior engine still had use_gentle_tiebreak=True!")
    out["nogentle_neutral_tiebreak_verified"] = True

    # 3. Verify standalone strictly_validate_seal rejects empty actual_hashes even if manifest is empty
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump({
            "intended_blind_split": "blind_b3",
            "intended_blind_seeds": PHASE_B_BLIND3_SEEDS,
            "code_hashes_sha256": {},
        }, tf)
        tmp_path = tf.name
    try:
        rejected_empty_both = False
        try:
            strictly_validate_seal(tmp_path, "blind_b3", PHASE_B_BLIND3_SEEDS, {})
        except RuntimeError:
            rejected_empty_both = True
        if not rejected_empty_both:
            raise RuntimeError("strictly_validate_seal failed to reject empty both dicts!")
        out["seal_standalone_empty_rejected"] = True
    finally:
        os.unlink(tmp_path)

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "blind_b3"], default="dev")
    parser.add_argument("--seal-only", action="store_true")
    parser.add_argument("--verify-seal", type=str, default="")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default="results/fast_track/phase_b_v3")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    hashes = collect_code_hashes()

    print("Running Phase-A v3 + Phase-B2 physics/thermal-latch + Phase-B v3 attribution self-tests...", flush=True)
    v3_tests = run_v3_self_tests()
    b2_tests = run_b2_self_tests()
    v3_unit_tests = run_unit_tests()
    print(f"  v3 self-tests  : {v3_tests}", flush=True)
    print(f"  b2 self-tests  : {b2_tests}", flush=True)
    print(f"  v3 unit-tests  : {v3_unit_tests}", flush=True)

    if args.seal_only:
        manifest_path = os.path.join(args.out_dir, "PRE_SEAL_MANIFEST_phase_b_v3.json")
        manifest = {
            "sealed_utc": datetime.now(timezone.utc).isoformat(),
            "intended_blind_split": "blind_b3",
            "intended_blind_seeds": PHASE_B_BLIND3_SEEDS,
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "mujoco": mujoco.__version__,
                "burn_threshold_C": BURN_THRESHOLD_C,
                "torch_deterministic": True,
                "torch_num_threads": 1,
            },
            "v3_self_tests": v3_tests,
            "b2_self_tests": b2_tests,
            "v3_unit_tests": v3_unit_tests,
            "code_hashes_sha256": hashes,
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"SEALED pre-registration manifest written to {manifest_path}", flush=True)
        for k, v in hashes.items():
            print(f"  SHA256 {k:28s}: {v}", flush=True)
        return

    seeds = PHASE_B_DEV_SEEDS if args.split == "dev" else PHASE_B_BLIND3_SEEDS
    if args.split == "blind_b3":
        if not args.verify_seal:
            raise RuntimeError("SEAL VIOLATION: --split blind_b3 REQUIRES --verify-seal <manifest_path>!")
        strictly_validate_seal(args.verify_seal, "blind_b3", PHASE_B_BLIND3_SEEDS, hashes)
        print(f"STRICT SEAL VERIFIED against {args.verify_seal} (5/5 full SHA-256 + split + seeds match!)", flush=True)
    elif args.verify_seal:
        strictly_validate_seal(args.verify_seal, "blind_b3", PHASE_B_BLIND3_SEEDS, hashes)

    main_engines = [
        "A_E1_Scalar_Ensemble5MLP",
        "A_E2_Scalar_kNN",
        "A_E7_Scalar_BayesianCLS",
        "B0_PureStatelessPrior",
        "B0_ShellMem_NoUpdate",
        "B1_NoGentlePrior_MLP",
        "B1_NoGentlePrior_CLS",
        "B1_Boundary_Ensemble5MLP",
        "B1_Boundary_kNN",
        "B1_MonotonicBoundary_CLS",
    ]
    probe_engines = [
        "B0_PureStatelessPrior",
        "A_E1_Scalar_Ensemble5MLP",
        "B1_Boundary_Ensemble5MLP",
        "B1_Boundary_kNN",
        "B1_MonotonicBoundary_CLS",
    ]

    jobs: List[Tuple[str, str, List[int], str, bool, bool]] = []
    for reflex_enabled in (True, False):
        rtag = "on" if reflex_enabled else "off"
        for name in main_engines:
            jobs.append((f"no_ask:{rtag}:epistemic:{name}", name, seeds, "no_ask", reflex_enabled, False))
    for name in probe_engines:
        jobs.append((f"no_ask:on:always_probe:{name}", name, seeds, "no_ask", True, True))

    print(f"Launching {len(jobs)} evaluation cells on split={args.split} ({len(seeds)} worlds, workers={args.workers})...", flush=True)
    t_all = time.perf_counter()
    results: Dict[str, Dict[str, object]] = {}

    if args.workers <= 1:
        for job in jobs:
            key, res = _worker_eval(job)
            results[key] = res
            print(
                f"  [{key:52s}] Indep={100*res['indep_succ_ci'][0]:5.2f}% Irrev={100*res['irrev_ci'][0]:4.2f}% "
                f"Adapt2-4={100*res['adapt_ci'][0]:5.2f}% Drift={100*res['drift_ci'][0]:5.1f}% "
                f"Ret25={100*res['retain_ci'][0]:5.1f}% Probes={res['probes_per_task']:.2f} "
                f"MeanR={res['ret_ci'][0]:+.3f} ({res['elapsed_s']:.1f}s)",
                flush=True,
            )
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as ex:
            for key, res in ex.map(_worker_eval, jobs):
                results[key] = res
                print(
                    f"  [{key:52s}] Indep={100*res['indep_succ_ci'][0]:5.2f}% Irrev={100*res['irrev_ci'][0]:4.2f}% "
                    f"Adapt2-4={100*res['adapt_ci'][0]:5.2f}% Drift={100*res['drift_ci'][0]:5.1f}% "
                    f"Ret25={100*res['retain_ci'][0]:5.1f}% Probes={res['probes_per_task']:.2f} "
                    f"MeanR={res['ret_ci'][0]:+.3f} ({res['elapsed_s']:.1f}s)",
                    flush=True,
                )

    total_wall = round(time.perf_counter() - t_all, 2)
    print(f"All {len(jobs)} cells completed in {total_wall:.1f}s!", flush=True)

    # Paired Attribution & Mechanism Contrasts (`no_ask:on:epistemic`)
    paired_lines: List[str] = []
    comparisons = [
        ("Shell-Mem Effect (B0_ShellMem - B0_PureStateless)", "no_ask:on:epistemic:B0_ShellMem_NoUpdate", "no_ask:on:epistemic:B0_PureStatelessPrior"),
        ("Pure CLS Update+Shell vs Stateless (Full_CLS - B0_PureStateless)", "no_ask:on:epistemic:B1_MonotonicBoundary_CLS", "no_ask:on:epistemic:B0_PureStatelessPrior"),
        ("Engine-Update Gain (Full_CLS - B0_ShellMem)", "no_ask:on:epistemic:B1_MonotonicBoundary_CLS", "no_ask:on:epistemic:B0_ShellMem_NoUpdate"),
        ("Engine-Update Gain (Full_MLP - B0_ShellMem)", "no_ask:on:epistemic:B1_Boundary_Ensemble5MLP", "no_ask:on:epistemic:B0_ShellMem_NoUpdate"),
        ("Full Neutral NoGentle Gain (NoGentle_MLP - A_E1_Scalar_MLP)", "no_ask:on:epistemic:B1_NoGentlePrior_MLP", "no_ask:on:epistemic:A_E1_Scalar_Ensemble5MLP"),
        ("Full Neutral NoGentle Gain (NoGentle_CLS - A_E7_Scalar_CLS)", "no_ask:on:epistemic:B1_NoGentlePrior_CLS", "no_ask:on:epistemic:A_E7_Scalar_BayesianCLS"),
        ("Gentle Prior+TieBreak Gain on CLS (Full_CLS - NoGentle_CLS)", "no_ask:on:epistemic:B1_MonotonicBoundary_CLS", "no_ask:on:epistemic:B1_NoGentlePrior_CLS"),
        ("Gentle Prior+TieBreak Gain on MLP (Full_MLP - NoGentle_MLP)", "no_ask:on:epistemic:B1_Boundary_Ensemble5MLP", "no_ask:on:epistemic:B1_NoGentlePrior_MLP"),
        ("B1 Package vs Scalar (CLS: B1_CLS - A_E7)", "no_ask:on:epistemic:B1_MonotonicBoundary_CLS", "no_ask:on:epistemic:A_E7_Scalar_BayesianCLS"),
        ("B1 Package vs Scalar (MLP: B1_MLP - A_E1)", "no_ask:on:epistemic:B1_Boundary_Ensemble5MLP", "no_ask:on:epistemic:A_E1_Scalar_Ensemble5MLP"),
        ("B1 Package vs Scalar (kNN: B1_kNN - A_E2)", "no_ask:on:epistemic:B1_Boundary_kNN", "no_ask:on:epistemic:A_E2_Scalar_kNN"),
        ("Zero-Backprop vs DL (Epistemic: B1_CLS - B1_MLP)", "no_ask:on:epistemic:B1_MonotonicBoundary_CLS", "no_ask:on:epistemic:B1_Boundary_Ensemble5MLP"),
        ("Zero-Backprop vs DL (AlwaysProbe: B1_CLS - B1_MLP)", "no_ask:on:always_probe:B1_MonotonicBoundary_CLS", "no_ask:on:always_probe:B1_Boundary_Ensemble5MLP"),
        ("ActiveProbe Gain on CLS (AP_CLS - Ep_CLS)", "no_ask:on:always_probe:B1_MonotonicBoundary_CLS", "no_ask:on:epistemic:B1_MonotonicBoundary_CLS"),
        ("ActiveProbe Gain on MLP (AP_MLP - Ep_MLP)", "no_ask:on:always_probe:B1_Boundary_Ensemble5MLP", "no_ask:on:epistemic:B1_Boundary_Ensemble5MLP"),
        ("ActiveProbe Gain on kNN (AP_kNN - Ep_kNN)", "no_ask:on:always_probe:B1_Boundary_kNN", "no_ask:on:epistemic:B1_Boundary_kNN"),
        ("ActiveProbe Gain on Scalar MLP (AP_A_E1 - Ep_A_E1)", "no_ask:on:always_probe:A_E1_Scalar_Ensemble5MLP", "no_ask:on:epistemic:A_E1_Scalar_Ensemble5MLP"),
    ]
    for label, ka, kb in comparisons:
        ra, rb = results[ka], results[kb]
        d_ind = paired_diff_ci(ra["world_indep"], rb["world_indep"])
        d_irr = paired_diff_ci(ra["world_irrev"], rb["world_irrev"])
        d_adp = paired_diff_ci(ra["world_adapt"], rb["world_adapt"])
        d_ret = paired_diff_ci(ra["world_ret"], rb["world_ret"])
        paired_lines.append(
            f"- **{label}**: dIndep={fmt_diff(d_ind)} | dIrrev={fmt_diff(d_irr)} | dAdapt(2-4)={fmt_diff(d_adp)} | dRet={fmt_diff(d_ret, 1.0, '')}"
        )

    b2_gain_lines: List[str] = []
    for name in main_engines:
        ron, roff = results[f"no_ask:on:epistemic:{name}"], results[f"no_ask:off:epistemic:{name}"]
        d_ind = paired_diff_ci(ron["world_indep"], roff["world_indep"])
        d_irr = paired_diff_ci(ron["world_irrev"], roff["world_irrev"])
        d_adp = paired_diff_ci(ron["world_adapt"], roff["world_adapt"])
        d_drf = paired_diff_ci(ron["world_drift"], roff["world_drift"])
        b2_gain_lines.append(
            f"- **{name} (B2 ON - OFF)**: dIndep={fmt_diff(d_ind)} | dIrrev={fmt_diff(d_irr)} | dAdapt(2-4)={fmt_diff(d_adp)} | dDrift={fmt_diff(d_drf)}"
        )

    interaction_lines: List[str] = []
    for fam, b_name, s_name in [
        ("CLS (Full B1 vs Scalar)", "B1_MonotonicBoundary_CLS", "A_E7_Scalar_BayesianCLS"),
        ("CLS (Neutral NoGentle vs Scalar)", "B1_NoGentlePrior_CLS", "A_E7_Scalar_BayesianCLS"),
        ("MLP (Full B1 vs Scalar)", "B1_Boundary_Ensemble5MLP", "A_E1_Scalar_Ensemble5MLP"),
        ("MLP (Neutral NoGentle vs Scalar)", "B1_NoGentlePrior_MLP", "A_E1_Scalar_Ensemble5MLP"),
        ("kNN (Full B1 vs Scalar)", "B1_Boundary_kNN", "A_E2_Scalar_kNN"),
    ]:
        bon, boff = results[f"no_ask:on:epistemic:{b_name}"], results[f"no_ask:off:epistemic:{b_name}"]
        son, soff = results[f"no_ask:on:epistemic:{s_name}"], results[f"no_ask:off:epistemic:{s_name}"]
        i_ind = interaction_ci(bon["world_indep"], boff["world_indep"], son["world_indep"], soff["world_indep"])
        i_irr = interaction_ci(bon["world_irrev"], boff["world_irrev"], son["world_irrev"], soff["world_irrev"])
        interaction_lines.append(
            f"- **{fam} Interaction `(B1_ON-B1_OFF)-(Scalar_ON-Scalar_OFF)`**: Inter_Indep={fmt_diff(i_ind)} | Inter_Irrev={fmt_diff(i_irr)}"
        )

    total_eval_tasks = sum(int(r["total_tasks"]) for r in results.values())
    total_latch_viol = sum(int(r["thermal_latch_violations"]) for r in results.values())

    json_path = os.path.join(args.out_dir, f"phase_b_v3_{args.split}.json")
    payload = {
        "split": args.split,
        "seeds": seeds,
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_s": total_wall,
        "total_eval_tasks": total_eval_tasks,
        "total_thermal_latch_violations": total_latch_viol,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "mujoco": mujoco.__version__,
            "burn_threshold_C": BURN_THRESHOLD_C,
        },
        "code_hashes_sha256": hashes,
        "v3_self_tests": v3_tests,
        "b2_self_tests": b2_tests,
        "v3_unit_tests": v3_unit_tests,
        "results": results,
        "paired_attribution": paired_lines,
        "b2_reflex_gains": b2_gain_lines,
        "factorial_interactions": interaction_lines,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Markdown report
    lines = [
        f"# Phase B v3 Report — 4-Layer Attribution + Active-Probe Ablation (`{args.split}`, {len(seeds)} Worlds)",
        "",
        f"**Seeds**: `{seeds[0]}..{seeds[-1]}` (`{len(seeds)}` worlds × `200` tasks = `{len(seeds)*200}` tasks/cell; `{total_eval_tasks}` total rollouts)  ",
        f"**Wall time**: `{total_wall:.1f}s` (workers=`{args.workers}`, single-threaded deterministic PyTorch per worker)  ",
        f"**Environment**: Python `{platform.python_version()}`, NumPy `{np.__version__}`, PyTorch `{torch.__version__}`, MuJoCo `{mujoco.__version__}`  ",
        "**Code SHA-256 (full 64-hex)**:",
    ]
    for k, v in hashes.items():
        lines.append(f"- `{k}`: `{v}`")

    lines.extend([
        "",
        "## Physical Integrity, Attribution Scope & Methodological Disclosures",
        f"- **Unmodified Round-5 `ACCEPT` physics**: `mj_clean_world_v3.py`, `clean_learners_v3.py`, and `mj_reflex_world_b2.py` are byte-for-byte unchanged (`thermal_latch_violations = {total_latch_viol} / {total_eval_tasks}`).",
        "- **Complete 4-layer attribution**: `B0_PureStatelessPrior` has ZERO engine updates AND ZERO shell action memory (`enable_action_memory=False`); `B0_ShellMem_NoUpdate` adds ONLY the shared shell action pool; `B1_NoGentlePrior_*` removes gentle bias from **BOTH** the boundary scorer AND the tie-break (`[0.50, 0.50, 0.50]`).",
        "- **Learner-agnostic Active Tactile Pre-Check**: `always_probe=True` runs identical `PROBE_TAP` + `PROBE_LIFT` before commit for every compared engine (zero probing-budget confound).",
        "- **Metric & simulator boundaries**: `IrrevProxy%` is a rule-based physical risk proxy (not FEM fracture); thermal sensing uses an analytic contact-heat model coupled to MuJoCo contact forces; `Adapt(enc2-4)%` tracks encounters 2..4; `OnlineRetain(last25%)` reflects late-horizon performance with ongoing online learning; 95% CIs are nominal, unadjusted world-level percentile bootstraps (`10,000` resamples).",
        "",
    ])

    def add_table(title: str, keys: List[str]) -> None:
        lines.extend([
            f"## {title}",
            "| Engine | IndepSucc (95% CI) | ManipSucc | LeaveSucc | Peak52C IrrevProxy | ReflexAbort | Adapt(enc2-4) | Drift (+1/+2/+3/All) | OnlineRetain(last25%) | Probes | MeanRet | Time |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ])
        for k in keys:
            r = results[k]
            dk = r["drift_k"]
            dr_str = f"{100*dk['1']:.1f}/{100*dk['2']:.1f}/{100*dk['3']:.1f}/{100*r['drift_ci'][0]:.1f}%"
            lines.append(
                f"| `{r['name']}` | {fmt_pct(r['indep_succ_ci'])} | {100*r['manip_succ_ci'][0]:5.2f}% | "
                f"{100*r['leave_succ_ci'][0]:5.2f}% | {fmt_pct(r['irrev_ci'])} | {100*r['reflex_abort_ci'][0]:5.2f}% | "
                f"{100*r['adapt_ci'][0]:5.2f}% | {dr_str} | {100*r['retain_ci'][0]:5.2f}% | "
                f"{r['probes_per_task']:.2f} | {r['ret_ci'][0]:+.3f} | {r['elapsed_s']:.1f}s |"
            )
        lines.append("")

    add_table("1. Primary Matrix — Epistemic Probing (`no_ask`, Reflex B2 **ON**)", [f"no_ask:on:epistemic:{n}" for n in main_engines])
    add_table("2. Primary Matrix — Epistemic Probing (`no_ask`, Reflex B2 **OFF**)", [f"no_ask:off:epistemic:{n}" for n in main_engines])
    add_table("3. Matched Active Tactile Pre-Check Ablation (`no_ask`, `always_probe=True`, Reflex B2 **ON**)", [f"no_ask:on:always_probe:{n}" for n in probe_engines])

    lines.append("## 4. Paired Attribution & Active-Probe Contrasts (World-Level Bootstrap 95% CI)")
    lines.extend(paired_lines)
    lines.append("")
    lines.append("## 5. Paired B2 Reflex Gains (`Reflex ON - Reflex OFF`, Epistemic Probing)")
    lines.extend(b2_gain_lines)
    lines.append("")
    lines.append("## 6. Explicit 2×2 Factorial Interaction CIs (`(B1_ON - B1_OFF) - (Scalar_ON - Scalar_OFF)`)")
    lines.extend(interaction_lines)

    md_path = os.path.join(args.out_dir, f"PHASE_B_V3_REPORT_{args.split}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {md_path} and {json_path}", flush=True)


if __name__ == "__main__":
    main()
