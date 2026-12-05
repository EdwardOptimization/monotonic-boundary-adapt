"""Pytest suite verifying physics integrity, attribution controls, seal checks, and deterministic replay."""

from __future__ import annotations

import json
import os
import sys
import numpy as np
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for sub in ("fast_track/mujoco_clean_v3", "fast_track/phase_b_boundary", "fast_track/phase_b_v3"):
    p = os.path.join(REPO_ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import mj_clean_world_v3 as v3w
import mj_reflex_world_b2 as b2w
import boundary_learners_v2 as bl2
import run_phase_b_full as pbf
import run_phase_b_v3 as pbv3


def test_preseal_manifests_intact():
    b3_manifest = os.path.join(REPO_ROOT, "results/fast_track/phase_b_v3/PRE_SEAL_MANIFEST_phase_b_v3.json")
    b2_manifest = os.path.join(REPO_ROOT, "results/fast_track/phase_b_final/PRE_SEAL_MANIFEST_phase_b_final.json")
    pbv3.strictly_validate_seal(b3_manifest, "blind_b3", pbv3.PHASE_B_BLIND3_SEEDS, pbv3.collect_code_hashes())
    pbf.strictly_validate_seal(b2_manifest, "blind_b2", pbf.PHASE_B_BLIND2_SEEDS, pbf.collect_code_hashes())


def test_physics_and_thermal_latch_integrity():
    v3_res = v3w.run_v3_self_tests()
    b2_res = b2w.run_b2_self_tests()
    assert v3_res["frag_flip_delta"] == 0.0
    assert v3_res["tare_err_N"] < 0.05
    assert b2_res["b2_frag_flip_delta"] == 0.0
    assert b2_res["latched_burn_exec_verified"] is True
    assert b2_res["latched_burn_leave_verified"] is True
    assert b2_res["oracle_direct"] == "70/70"
    assert b2_res["oracle_post_probe"] == "70/70"


def test_attribution_controls_and_neutral_symmetry():
    u_res = pbv3.run_unit_tests()
    assert u_res["b0_stateless_good_acts_len"] == 0
    assert u_res["nogentle_neutral_tiebreak_verified"] is True
    assert u_res["seal_standalone_empty_rejected"] is True

    # Verify mirrored 2-finger vs 4-finger candidates score identically under neutral scorer
    cands = np.array([[0.40, 0.25, 0.0], [0.40, 0.25, 1.0]], dtype=np.float32)
    mu_r, mu_p, std = bl2.score_candidates_from_bounds(
        cands, g_low_1h=0.20, g_low_2h=0.20, g_high=0.80, s_high=0.80,
        thermal_risk=0.0, bound_std=0.50, use_gentle_prior=False,
    )
    assert mu_r[0] == mu_r[1]
    assert mu_p[0] == mu_p[1]
    assert std[0] == std[1]


def test_seal_rejects_tampering(tmp_path):
    actual = pbv3.collect_code_hashes()
    bad_manifest = tmp_path / "bad.json"
    bad_manifest.write_text(json.dumps({
        "intended_blind_split": "blind_b3",
        "intended_blind_seeds": pbv3.PHASE_B_BLIND3_SEEDS,
        "code_hashes_sha256": {},
    }))
    with pytest.raises(RuntimeError):
        pbv3.strictly_validate_seal(str(bad_manifest), "blind_b3", pbv3.PHASE_B_BLIND3_SEEDS, {})

    tampered = dict(actual)
    tampered["run_phase_b_v3.py"] = "0" * 64
    bad_manifest.write_text(json.dumps({
        "intended_blind_split": "blind_b3",
        "intended_blind_seeds": pbv3.PHASE_B_BLIND3_SEEDS,
        "code_hashes_sha256": tampered,
    }))
    with pytest.raises(RuntimeError):
        pbv3.strictly_validate_seal(str(bad_manifest), "blind_b3", pbv3.PHASE_B_BLIND3_SEEDS, actual)


def test_deterministic_seed_55000_replay_cls():
    b3_json = os.path.join(REPO_ROOT, "results/fast_track/phase_b_v3/phase_b_v3_blind_b3.json")
    with open(b3_json, "r", encoding="utf-8") as f:
        saved = json.load(f)["results"]["no_ask:on:always_probe:B1_MonotonicBoundary_CLS"]
    replayed = pbv3.eval_condition(
        "B1_MonotonicBoundary_CLS", seeds=[55000], ask_mode="no_ask", reflex_enabled=True, always_probe=True
    )
    for field in ("world_indep", "world_manip", "world_irrev", "world_ret", "world_adapt", "world_drift", "world_retain"):
        assert replayed[field][0] == saved[field][0]
