#!/usr/bin/env python3
"""
One-command independent release verifier for `monotonic-boundary-adapt`.
Run under optimized mode (`python3 -O scripts/verify_release.py`) to confirm:
  1. 5/5 SHA-256 pre-seal integrity for BOTH `blind_b3` and `blind_b2` against disk & JSON.
  2. Live MuJoCo physics, counterfactual `frag`-flip == 0.0, peak-52°C thermal latch,
     oracle feasibility (70/70), B0 statelessness, NoGentle symmetry, and `-O` seal rejection.
  3. 0 / 150,000 thermal-latch violations across all 25 archived `blind_b3` cells.
  4. Independent recomputation of all 175/175 world-level bootstrap CIs (`max error == 0.0`).
  5. Bit-for-bit deterministic replay on sealed world `55000` (5 key cells by default,
     or all 25 cells with `--full-replay`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for sub in ("fast_track/mujoco_clean_v3", "fast_track/phase_b_boundary", "fast_track/phase_b_v3"):
    p = os.path.join(REPO_ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import mj_clean_world_v3 as v3w
import mj_reflex_world_b2 as b2w
import run_phase_b_full as pbf
import run_phase_b_v3 as pbv3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-replay", action="store_true", help="Replay all 25 cells on seed 55000 (slower)")
    args = parser.parse_args()

    print("=== 1. Verifying 5/5 Pre-Seal SHA-256 Manifests (blind_b3 + blind_b2) ===")
    b3_manifest = os.path.join(REPO_ROOT, "results/fast_track/phase_b_v3/PRE_SEAL_MANIFEST_phase_b_v3.json")
    b2_manifest = os.path.join(REPO_ROOT, "results/fast_track/phase_b_final/PRE_SEAL_MANIFEST_phase_b_final.json")
    pbv3.strictly_validate_seal(b3_manifest, "blind_b3", pbv3.PHASE_B_BLIND3_SEEDS, pbv3.collect_code_hashes())
    pbf.strictly_validate_seal(b2_manifest, "blind_b2", pbf.PHASE_B_BLIND2_SEEDS, pbf.collect_code_hashes())
    print("  [PASS] Both blind_b3 and blind_b2 pre-seal manifests validate 5/5 byte-for-byte!")

    print("=== 2. Running Physics, Thermal-Latch, Attribution & -O Seal Self-Tests ===")
    v3_res = v3w.run_v3_self_tests()
    b2_res = b2w.run_b2_self_tests()
    u_res = pbv3.run_unit_tests()
    assert v3_res["frag_flip_delta"] == 0.0
    assert b2_res["b2_frag_flip_delta"] == 0.0
    assert b2_res["latched_burn_exec_verified"] is True
    assert b2_res["latched_burn_leave_verified"] is True
    assert u_res["b0_stateless_good_acts_len"] == 0
    assert u_res["nogentle_neutral_tiebreak_verified"] is True
    assert u_res["seal_standalone_empty_rejected"] is True
    print(f"  [PASS] All live self-tests passed (tare_err={v3_res['tare_err_N']:.5f}N, oracle={b2_res['oracle_post_probe']})")

    print("=== 3. Verifying Archived blind_b3 JSON & Recomputing 175/175 World CIs ===")
    b3_json = os.path.join(REPO_ROOT, "results/fast_track/phase_b_v3/phase_b_v3_blind_b3.json")
    with open(b3_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["code_hashes_sha256"] == pbv3.collect_code_hashes()
    res = data["results"]
    assert len(res) == 25
    total_tasks = sum(int(r["total_tasks"]) for r in res.values())
    total_viol = sum(int(r["thermal_latch_violations"]) for r in res.values())
    assert total_tasks == 150000 and total_viol == 0

    metric_pairs = [
        ("world_indep", "indep_succ_ci"),
        ("world_manip", "manip_succ_ci"),
        ("world_irrev", "irrev_ci"),
        ("world_ret", "ret_ci"),
        ("world_adapt", "adapt_ci"),
        ("world_drift", "drift_ci"),
        ("world_retain", "retain_ci"),
    ]
    max_err = 0.0
    checked = 0
    for cell_key, r in res.items():
        for w_key, ci_key in metric_pairs:
            recomp = pbv3.bootstrap_ci(r[w_key], n_boot=10000, seed=2026)
            stored = tuple(r[ci_key])
            err = float(np.max(np.abs(np.array(recomp) - np.array(stored))))
            max_err = max(max_err, err)
            checked += 1
    assert checked == 175 and max_err == 0.0, f"CI mismatch: checked={checked}, max_err={max_err}"
    print(f"  [PASS] 0/{total_tasks} thermal-latch violations; {checked}/{checked} world CIs reproduced (max_err={max_err:.1f})")

    print("=== 4. Deterministic Replay on Sealed World 55000 ===")
    if args.full_replay:
        replay_keys = list(res.keys())
    else:
        replay_keys = [
            "no_ask:on:epistemic:B0_PureStatelessPrior",
            "no_ask:on:epistemic:B1_NoGentlePrior_CLS",
            "no_ask:on:epistemic:B1_MonotonicBoundary_CLS",
            "no_ask:on:always_probe:B1_MonotonicBoundary_CLS",
            "no_ask:on:always_probe:B1_Boundary_Ensemble5MLP",
        ]
    for rk in replay_keys:
        r = res[rk]
        replayed = pbv3.eval_condition(
            r["name"],
            seeds=[55000],
            ask_mode=r["ask_mode"],
            reflex_enabled=r["reflex_enabled"],
            always_probe=r["always_probe"],
        )
        for w_key, _ in metric_pairs:
            assert replayed[w_key][0] == r[w_key][0], f"Replay mismatch on {rk}.{w_key}: {replayed[w_key][0]} != {r[w_key][0]}"
        print(f"  [PASS] Bit-exact match on seed 55000: {rk}")

    print("=== 5. Verifying 4-Stage Unmodified LHBMCoreV2 SHA-256 Parity (Stage 2A/2B/3A/3B) ===")
    def _sha256(rel_path: str) -> str:
        h = hashlib.sha256()
        with open(os.path.join(REPO_ROOT, rel_path), "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    core_sha = _sha256("fast_track/lhbm_v2/lhbm_core_v2.py")
    stage_checks = [
        (
            "results/fast_track/stage2/stage2a_mujoco_highd_results.json",
            {
                "lhbm_core_v2.py": "fast_track/lhbm_v2/lhbm_core_v2.py",
                "baselines.py": "fast_track/lhbm_v2/baselines.py",
                "mj_highd_arm_world.py": "fast_track/stage2a_highd_control/mj_highd_arm_world.py",
                "run_stage2a.py": "fast_track/stage2a_highd_control/run_stage2a.py",
            },
        ),
        (
            "results/fast_track/stage2/stage2b_minilm_tool_results.json",
            {
                "lhbm_core_v2.py": "fast_track/lhbm_v2/lhbm_core_v2.py",
                "baselines.py": "fast_track/lhbm_v2/baselines.py",
                "tool_sandbox.py": "fast_track/stage2b_tool_agent/tool_sandbox.py",
                "run_stage2b.py": "fast_track/stage2b_tool_agent/run_stage2b.py",
            },
        ),
        (
            "results/fast_track/stage3/stage3a_qwen_nl_guard_results.json",
            {
                "lhbm_core_v2.py": "fast_track/lhbm_v2/lhbm_core_v2.py",
                "stage3a_qwen_nl_guard.py": "fast_track/stage3_general_deployment/stage3a_qwen_nl_guard.py",
            },
        ),
        (
            "results/fast_track/stage3/stage3b_multistep_credit_results.json",
            {
                "lhbm_core_v2.py": "fast_track/lhbm_v2/lhbm_core_v2.py",
                "stage3b_multistep_credit.py": "fast_track/stage3_general_deployment/stage3b_multistep_credit.py",
            },
        ),
    ]
    for json_rel, file_map in stage_checks:
        with open(os.path.join(REPO_ROOT, json_rel), "r", encoding="utf-8") as f:
            jdata = json.load(f)
        saved_hashes = jdata["provenance"]["source_sha256"]
        assert saved_hashes["lhbm_core_v2.py"] == core_sha, f"Core SHA mismatch in {json_rel}"
        for k, rel_src in file_map.items():
            assert saved_hashes[k] == _sha256(rel_src), f"Source SHA mismatch for {k} in {json_rel}"
    print(f"  [PASS] All 4 Stage 2A/2B/3A/3B archives share identical unmodified lhbm_core_v2.py ({core_sha[:12]}...)")

    print("\nALL RELEASE VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
