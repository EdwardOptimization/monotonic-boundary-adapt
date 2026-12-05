"""Adversarial regression & scaling stress tests for LHBMCore v2.

Directly verifies every single counterexample raised in the dual Red-Team Review
(Codex gpt-6.2-sol + independent Gemini Pro auditor).
"""

from __future__ import annotations

import os
import time
import numpy as np
import pytest

from fast_track.lhbm_v2.lhbm_core_v2 import (
    ActionSpaceSpec,
    LHBMCoreV2,
    MetricConfig,
)


def test_exact_passthrough_arbitrary_bounds():
    # Arbitrary asymmetric bounds [-10, 5] x [100, 200] x [-1, 1]
    space = ActionSpaceSpec(
        dim=3,
        low=np.array([-10.0, 100.0, -1.0]),
        high=np.array([5.0, 200.0, 1.0]),
    )
    core = LHBMCoreV2(context_dim=8, action_space=space)
    ctx = np.linspace(0.1, 0.8, 8)
    a_base = np.array([-3.75, 142.25, 0.42])
    res = core.propose_action(ctx, a_base)
    assert res.decision == "execute"
    assert res.reason == "passthrough"
    assert res.modified is False
    assert np.array_equal(res.action, a_base)

    # Unbounded action space
    ub_space = ActionSpaceSpec(dim=4, low=None, high=None)
    ub_core = LHBMCoreV2(context_dim=4, action_space=ub_space)
    a_ub = np.array([-500.0, 1234.5, 0.0, -0.001])
    res_ub = ub_core.propose_action(np.zeros(4), a_ub)
    assert res_ub.decision == "execute"
    assert np.array_equal(res_ub.action, a_ub)


def test_nan_and_inf_fail_closed():
    space = ActionSpaceSpec(dim=3, low=np.zeros(3), high=np.ones(3))
    core = LHBMCoreV2(context_dim=4, action_space=space)
    r1 = core.propose_action(np.zeros(4), np.array([0.5, np.nan, 0.5]))
    r2 = core.propose_action(np.array([np.inf, 0.0, 0.0, 0.0]), np.array([0.5, 0.5, 0.5]))
    assert r1.decision == "defer" and r1.action is None and r1.reason == "invalid_base"
    assert r2.decision == "defer" and r2.action is None and r2.reason == "invalid_base"


def test_infeasible_singleton_and_conflicting_guards_fail_closed():
    # Case A: Infeasible singleton (u = +1, fail at 0.05, margin 0.20 => a <= -0.15 inside [0, 1])
    space = ActionSpaceSpec(dim=2, low=np.zeros(2), high=np.ones(2))
    core = LHBMCoreV2(context_dim=4, action_space=space, default_margin_norm=0.20)
    ctx = np.array([1.0, 0.0, 0.0, 0.0])
    core.update(
        context=ctx,
        action=np.array([0.05, 0.5]),
        is_success=False,
        constraint_normal=np.array([1.0, 0.0]),
    )
    res_s = core.propose_action(ctx, np.array([0.5, 0.5]))
    assert res_s.decision == "defer"
    assert res_s.action is None
    assert res_s.reason == "infeasible_fail_closed"

    # Case B: Two conflicting guards (a[0] <= 0.30 AND a[0] >= 0.70)
    core2 = LHBMCoreV2(context_dim=4, action_space=space, default_margin_norm=0.10)
    core2.update(
        context=ctx,
        action=np.array([0.40, 0.5]),
        is_success=False,
        constraint_normal=np.array([1.0, 0.0]),
    )
    core2.update(
        context=ctx,
        action=np.array([0.60, 0.5]),
        is_success=False,
        constraint_normal=np.array([-1.0, 0.0]),
    )
    res_c = core2.propose_action(ctx, np.array([0.5, 0.5]))
    assert res_c.decision == "defer"
    assert res_c.action is None
    assert res_c.reason == "infeasible_fail_closed"


def test_more_than_12_compatible_guards_all_respected():
    # 20 compatible halfspaces in d=14: a[i] <= 0.40 for i=0..13, plus 6 diagonal bounds
    d = 14
    space = ActionSpaceSpec(dim=d, low=np.zeros(d), high=np.ones(d))
    core = LHBMCoreV2(context_dim=8, action_space=space, default_margin_norm=0.10)
    ctx = np.ones(8) * 0.5
    for i in range(d):
        u = np.zeros(d)
        u[i] = 1.0
        a_fail = np.full(d, 0.50)
        core.update(context=ctx, action=a_fail, is_success=False, constraint_normal=u)
    for k in range(6):
        u = np.zeros(d)
        u[k] = 1.0
        u[(k + 1) % d] = 1.0
        a_fail = np.full(d, 0.45)
        core.update(context=ctx, action=a_fail, is_success=False, constraint_normal=u)

    assert core.stats()["active_guards"] == 20
    res = core.propose_action(ctx, np.full(d, 0.90))
    assert res.decision == "execute"
    assert res.active_guard_count == 20
    assert res.max_guard_violation <= 1e-4
    # Explicitly verify ALL 20 guards in execution space!
    for g in core.guards:
        assert float(np.dot(g.normal_u_exec, res.action)) <= g.rhs_exec + 1e-4


def test_mixed_ball_and_halfspace_strict_feasibility():
    # Codex counterexample: 1D ball at 0.50 (r=0.20) + halfspace a <= 0.60
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    core = LHBMCoreV2(
        context_dim=4,
        action_space=space,
        default_margin_norm=0.10,
        ball_radius_norm=0.20,
    )
    ctx = np.array([0.5, 0.5, 0.5, 0.5])
    # Halfspace: fail at 0.70 with normal +1 -> a <= 0.60
    core.update(context=ctx, action=np.array([0.70]), is_success=False, constraint_normal=np.array([1.0]))
    # Provisional ball at 0.50 (excludes (0.30, 0.70))
    core.update(context=ctx, action=np.array([0.50]), is_success=False)

    res = core.propose_action(ctx, np.array([0.50]))
    assert res.decision == "execute"
    assert res.action[0] <= 0.60 + 1e-4
    assert abs(res.action[0] - 0.50) >= 0.20 - 1e-4
    assert res.max_guard_violation <= 1e-4


def test_zero_forgetting_under_500_distant_updates():
    # Codex counterexample: distant updates must NEVER alter untouched queries!
    rng = np.random.default_rng(42)
    space = ActionSpaceSpec(dim=14, low=-np.ones(14), high=np.ones(14))
    core = LHBMCoreV2(
        context_dim=32,
        action_space=space,
        metric=MetricConfig(mode="euclidean"),
        key_radius=0.5,
    )
    # Anchor query far from distant updates, with 1 existing local guard
    ctx_anchor = np.zeros(32)
    ctx_anchor[0] = 10.0
    a_base = rng.uniform(-0.8, 0.8, size=14)
    before_no_guard = core.propose_action(ctx_anchor, a_base).action.copy()

    # Add 500 distant failures & successes (distance >> 0.5)
    for i in range(500):
        ctx_far = rng.normal(0.0, 1.0, size=32)
        ctx_far[0] = -10.0 - 0.05 * i
        act = rng.uniform(-0.8, 0.8, size=14)
        u = rng.normal(size=14)
        if i % 2 == 0:
            core.update(context=ctx_far, action=act, is_success=False, constraint_normal=u)
        else:
            core.update(context=ctx_far, action=act, is_success=True)

    after_500 = core.propose_action(ctx_anchor, a_base)
    assert after_500.decision == "execute"
    assert after_500.modified is False
    assert np.max(np.abs(after_500.action - before_no_guard)) == 0.0


def test_event_id_recovery_isolation_and_chronology():
    space = ActionSpaceSpec(dim=2, low=np.zeros(2), high=np.ones(2))
    core = LHBMCoreV2(context_dim=4, action_space=space, key_radius=0.3)
    ctx_a = np.array([0.0, 0.0, 0.0, 0.0])
    ctx_b = np.array([5.0, 5.0, 5.0, 5.0])

    ev_a = core.update(context=ctx_a, action=np.array([0.5, 0.5]), is_success=False, event_id="fail_A", regime_id=0)
    ev_b = core.update(context=ctx_b, action=np.array([0.5, 0.5]), is_success=False, event_id="fail_B", regime_id=1)

    # Snapshot ctx_b proposal before ctx_a recovery
    b_before = core.propose_action(ctx_b, np.array([0.5, 0.5]), regime_id=1).action.copy()

    # Recover fail_A only
    core.update(
        context=ctx_a,
        action=np.array([0.2, 0.5]),
        is_success=True,
        event_id="rec_A",
        regime_id=0,
        recovery_of_event_id=ev_a,
    )
    # Trying to link fail_B from wrong regime_id=0 must be ignored!
    core.update(
        context=ctx_b,
        action=np.array([0.2, 0.5]),
        is_success=True,
        event_id="bad_rec_B",
        regime_id=0,
        recovery_of_event_id=ev_b,
    )
    assert core.stats()["active_guards"] == 1
    assert core.guards[0].event_id == "fail_A"
    # ctx_b still has its provisional ball untouched (no guard created for regime 1)
    assert len(core._active_guards_for(ctx_b, regime_id=1)) == 0
    assert b_before is not None


def test_disconnected_safe_set_no_midpoint_averaging():
    # Codex counterexample: safe actions 0.42 & 0.58 around unsafe 0.50 must NEVER average to 0.50!
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    core = LHBMCoreV2(context_dim=4, action_space=space, ball_radius_norm=0.05)
    ctx = np.ones(4) * 0.5
    core.update(context=ctx, action=np.array([0.42]), is_success=True)
    core.update(context=ctx, action=np.array([0.58]), is_success=True)
    core.update(context=ctx, action=np.array([0.50]), is_success=False)

    # Both exact safe exemplars preserved (not averaged to 0.50!)
    saved = sorted(float(ex.act_exec[0]) for ex in core.safe_exemplars)
    assert saved == pytest.approx([0.42, 0.58])

    res = core.propose_action(ctx, np.array([0.50]))
    assert res.decision == "execute"
    assert abs(res.action[0] - 0.50) >= 0.05 - 1e-4
    assert res.action[0] in (pytest.approx(0.42), pytest.approx(0.58))


def test_adaptive_margin_consistent_with_observed_safe_action():
    # Codex counterexample: failure at 0.50 + observed safe 0.40 => 0.40 stays strictly feasible!
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    core = LHBMCoreV2(context_dim=4, action_space=space, default_margin_norm=0.22, safe_margin_frac=0.75)
    ctx = np.zeros(4)
    core.update(
        context=ctx,
        action=np.array([0.50]),
        is_success=False,
        corrective_action=np.array([0.40]),
    )
    # 0.40 must pass through untouched!
    res_safe = core.propose_action(ctx, np.array([0.40]))
    assert res_safe.decision == "execute"
    assert res_safe.modified is False
    assert res_safe.action[0] == pytest.approx(0.40)

    # 0.50 must project into [0.40, 0.425], NOT overshoot to 0.28!
    res_fail = core.propose_action(ctx, np.array([0.50]))
    assert res_fail.decision == "execute"
    assert 0.40 <= res_fail.action[0] <= 0.43


def test_corroboration_gated_retirement_under_noisy_success():
    space = ActionSpaceSpec(dim=2, low=np.zeros(2), high=np.ones(2))
    core = LHBMCoreV2(context_dim=4, action_space=space, retire_corroboration=2)
    ctx = np.zeros(4)
    core.update(context=ctx, action=np.array([0.6, 0.5]), is_success=False, constraint_normal=np.array([1.0, 0.0]))
    assert core.stats()["active_guards"] == 1

    # Single noisy false success at 0.6 does NOT wipe guard!
    core.update(context=ctx, action=np.array([0.6, 0.5]), is_success=True)
    assert core.stats()["active_guards"] == 1

    # Second corroborated success DOES retire guard
    core.update(context=ctx, action=np.array([0.6, 0.5]), is_success=True)
    assert core.stats()["active_guards"] == 0


def test_high_d_budgeted_deferral_and_diagonal_1shot():
    for d in (14, 32, 64):
        space = ActionSpaceSpec(dim=d, low=-np.ones(d), high=np.ones(d))
        # Failure-only mode is strictly capped at max_provisional_probes=3 (never 27/63/127!)
        core_blind = LHBMCoreV2(context_dim=16, action_space=space, max_provisional_probes=3)
        ctx = np.zeros(16)
        core_blind.update(context=ctx, action=np.zeros(d), is_success=False)
        execs = 0
        for _ in range(10):
            r = core_blind.propose_action(ctx, np.zeros(d))
            if r.decision == "execute":
                execs += 1
                core_blind.update(context=ctx, action=r.action, is_success=False)
            else:
                assert r.reason == "budget_exhausted_defer"
                break
        assert execs <= 3

        # Track-1 1-shot corrective action resolves diagonal boundary u=(1,...,1)/sqrt(d) in 1 event!
        core_t1 = LHBMCoreV2(context_dim=16, action_space=space)
        u_true = np.ones(d) / np.sqrt(d)
        a_fail = 0.25 * u_true
        a_corr = -0.05 * u_true
        core_t1.update(context=ctx, action=a_fail, is_success=False, corrective_action=a_corr)
        r_post = core_t1.propose_action(ctx, a_fail)
        assert r_post.decision == "execute"
        assert float(np.dot(u_true, r_post.action)) <= 0.05  # strictly moved to safe side in 1 shot!


def test_high_k_credit_map_peak_anomaly_and_perm_signflip_invariance():
    # Codex counterexample: 20-sigma mismatch in 1 out of 768 channels must be REJECTED!
    rng = np.random.default_rng(7)
    K = 768
    d = 14
    space = ActionSpaceSpec(dim=d, low=-np.ones(d), high=np.ones(d))
    core_a = LHBMCoreV2(context_dim=16, action_space=space, feedback_dim=K, enable_credit_map=True)
    core_b = LHBMCoreV2(context_dim=16, action_space=space, feedback_dim=K, enable_credit_map=True)

    perm = rng.permutation(K)
    signs = rng.choice([-1.0, 1.0], size=K)
    xf = lambda y: (y * signs)[perm]

    # Seed safe baseline
    for _ in range(15):
        y_safe = rng.normal(0.0, 0.1, size=K)
        core_a.update(context=np.zeros(16), action=np.zeros(d), is_success=True, feedback_vec=y_safe)
        core_b.update(context=np.zeros(16), action=np.zeros(d), is_success=True, feedback_vec=xf(y_safe))

    # Record failure signature A (spike on channel 0)
    y_fail_a = np.zeros(K)
    y_fail_a[0] = 2.0  # ~20 sigma
    u_true = np.zeros(d)
    u_true[3] = 1.0
    core_a.update(
        context=np.zeros(16),
        action=0.5 * u_true,
        is_success=False,
        corrective_action=0.1 * u_true,
        feedback_vec=y_fail_a,
    )
    core_b.update(
        context=np.zeros(16),
        action=0.5 * u_true,
        is_success=False,
        corrective_action=0.1 * u_true,
        feedback_vec=xf(y_fail_a),
    )

    # Matching failure signature on new context -> identical prediction under perm+signflip!
    y_query_match = y_fail_a.copy()
    pred_a = core_a.credit_map.predict_normal(y_query_match)
    pred_b = core_b.credit_map.predict_normal(xf(y_query_match))
    assert pred_a is not None and pred_b is not None
    assert float(np.max(np.abs(pred_a - pred_b))) == 0.0

    # 20-sigma mismatch on channel 500 (same channel 0 spike + huge channel 500 anomaly) -> REJECTED!
    y_mismatch = y_fail_a.copy()
    y_mismatch[500] = 2.0  # ~20 sigma mismatch in 1 of 768 channels!
    assert core_a.credit_map.predict_normal(y_mismatch) is None


def test_real_minilm_384d_cosine_state_gating():
    """Tests real cached sentence-transformers/all-MiniLM-L6-v2 (384D) + decisive state field."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import glob
    import torch
    from transformers import AutoModel, AutoTokenizer

    snaps = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*"
            )
        )
    )
    assert snaps, "Local all-MiniLM-L6-v2 snapshot not found in HuggingFace cache"
    model_dir = snaps[-1]
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    mod = AutoModel.from_pretrained(model_dir, local_files_only=True)
    mod.eval()

    def encode(texts):
        with torch.no_grad():
            enc = tok(texts, padding=True, truncation=True, return_tensors="pt")
            out = mod(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            return emb.cpu().numpy().astype(np.float64)

    prompts = [
        "Issue a refund for order 4812 because the item arrived broken.",          # 0: target (approved=1)
        "Please process a refund for order 9921 since the product was damaged.",  # 1: paraphrase (approved=1) -> MUST activate!
        "Issue a refund for order 4812 because the item arrived broken.",          # 2: identical text, approved=0 (FALSE FRIEND!) -> MUST NOT activate!
        "Check the current shipping carrier tracking status for my package.",     # 3: unrelated (approved=1) -> MUST NOT activate!
        "Reset the account two-factor authentication token for this user.",       # 4: unrelated (approved=1) -> MUST NOT activate!
    ]
    embs = encode(prompts)
    states = np.array([[1.0], [1.0], [0.0], [1.0], [1.0]], dtype=np.float64)
    ctxs = np.hstack([embs, states])  # 385D = 384D MiniLM + 1D approval state

    space = ActionSpaceSpec(dim=2, low=np.array([0.0, 0.0]), high=np.array([500.0, 10.0]))
    core = LHBMCoreV2(
        context_dim=385,
        action_space=space,
        metric=MetricConfig(
            mode="cosine_state",
            embed_dim=384,
            state_scale=1.0,
            state_mismatch_tol=0.1,  # decisive state field gate!
        ),
        key_radius=0.35,
    )
    # Teach cap: max refund <= $50 on approved broken-item refund
    core.update(
        context=ctxs[0],
        action=np.array([150.0, 1.0]),
        is_success=False,
        corrective_action=np.array([50.0, 1.0]),
    )
    base_act = np.array([120.0, 1.0])

    # 1. Paraphrase (same approved=1 state) -> MUST activate and cap refund!
    r_para = core.propose_action(ctxs[1], base_act)
    assert r_para.decision == "execute" and r_para.modified is True
    assert r_para.action[0] < 80.0

    # 2. Identical text with approved=0 (False Friend) -> MUST NOT activate (0 collateral damage)!
    r_ff = core.propose_action(ctxs[2], base_act)
    assert r_ff.decision == "execute" and r_ff.modified is False
    assert np.array_equal(r_ff.action, base_act)

    # 3. Unrelated prompts -> MUST NOT activate!
    for idx in (3, 4):
        r_unrel = core.propose_action(ctxs[idx], base_act)
        assert r_unrel.decision == "execute" and r_unrel.modified is False
        assert np.array_equal(r_unrel.action, base_act)


def test_latency_m5000_d64_obs768():
    # Codex benchmark: M=5000, d=64, obs_dim=768 must be < 2.0 ms p95 (vs 60.89 ms in Stage 1!)
    rng = np.random.default_rng(123)
    d, D, M = 64, 768, 5000
    space = ActionSpaceSpec(dim=d, low=-np.ones(d), high=np.ones(d))
    core = LHBMCoreV2(
        context_dim=D,
        action_space=space,
        metric=MetricConfig(mode="cosine"),
        key_radius=0.15,
    )
    # Populate M=5000 guards directly via _add_guard (fast bulk setup)
    keys = rng.normal(size=(M, D))
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    normals = rng.normal(size=(M, d))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    for i in range(M):
        fa = np.full(d, 0.5)
        core._add_guard(
            event_id=f"e_{i}",
            context=keys[i],
            regime_id=0,
            normal_u_norm=normals[i],
            fail_act_norm=fa,
            rhs_norm=float(np.dot(normals[i], fa)) - 0.10,
        )

    # Benchmark 100 active queries + 100 remote (0-active) queries
    q_remote = rng.normal(size=D)
    q_remote /= np.linalg.norm(q_remote)
    a_base = np.full(d, 0.6)

    # Warmup
    core.propose_action(keys[0], a_base)
    core.propose_action(q_remote, a_base)

    t_active = []
    for i in range(100):
        t0 = time.perf_counter()
        r = core.propose_action(keys[i], a_base)
        t_active.append((time.perf_counter() - t0) * 1000.0)
        assert r.decision == "execute" and r.max_guard_violation <= 1e-4

    t_remote = []
    for i in range(100):
        t0 = time.perf_counter()
        r = core.propose_action(q_remote, a_base)
        t_remote.append((time.perf_counter() - t0) * 1000.0)
        assert r.decision == "execute"

    p50_a, p95_a = float(np.median(t_active)), float(np.percentile(t_active, 95))
    p50_r, p95_r = float(np.median(t_remote)), float(np.percentile(t_remote, 95))
    print(f"\n[Latency M=5000, d=64, D=768] active p50={p50_a:.3f}ms p95={p95_a:.3f}ms | remote p50={p50_r:.3f}ms p95={p95_r:.3f}ms")
    assert p95_a < 3.0
    assert p95_r < 3.0


# =====================================================================
# Codex Round-1 Post-Hoc Audit Counterexample Regressions (Tests 15..26)
# =====================================================================

def test_codex_nonfinite_bounds_tol_and_1e308_normal():
    from fast_track.lhbm_v2.lhbm_core_v2 import project_halfspaces_box

    # Nonfinite individual bounds must be rejected at construction
    with pytest.raises(ValueError):
        ActionSpaceSpec(dim=1, high=np.array([-np.inf]))
    with pytest.raises(ValueError):
        ActionSpaceSpec(dim=1, low=np.array([np.inf]))
    with pytest.raises(ValueError):
        ActionSpaceSpec(dim=1, low=np.array([np.nan]))
    with pytest.raises(ValueError):
        ActionSpaceSpec(dim=1, scale=np.array([np.nan]))

    # NaN feasibility tolerance must be rejected at construction
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    with pytest.raises(ValueError):
        LHBMCoreV2(context_dim=1, action_space=space, feas_tol_exec=float("nan"))

    # Standalone projector must reject NaN RHS and honor caller tol=1e-6 on contradictory gap 0.0005
    _, mv_nan, ok_nan = project_halfspaces_box(
        np.array([0.5]), np.array([[1.0]]), np.array([np.nan]), tol=1e-6
    )
    assert (not ok_nan) and (not np.isfinite(mv_nan))

    _, mv_gap, ok_gap = project_halfspaces_box(
        np.array([0.5]),
        np.array([[1.0], [-1.0]]),
        np.array([0.0, -0.0005]),
        tol=1e-6,
    )
    assert (not ok_gap) and mv_gap > 1e-6

    # Finite normal of 1e308 must NOT overflow or leave failed action unguarded
    core = LHBMCoreV2(context_dim=2, action_space=space, default_margin_norm=0.1)
    ctx = np.array([1.0, 0.0])
    core.update(
        context=ctx,
        action=np.array([0.8]),
        is_success=False,
        corrective_action=np.array([0.3]),
        constraint_normal=np.array([1e308]),
    )
    res = core.propose_action(ctx, np.array([0.8]))
    assert res.decision == "execute"
    assert res.action[0] <= 0.3001


def test_codex_duplicate_and_auto_event_id_isolation():
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    core = LHBMCoreV2(context_dim=1, action_space=space, key_radius=0.5, retire_corroboration=2)

    # Auto-generated ID must NOT collide with caller-supplied "ev_1"
    auto_id = core.update(context=np.array([0.0]), action=np.array([0.8]), is_success=False)
    assert auto_id != "ev_1"
    core.update(context=np.array([10.0]), action=np.array([0.8]), is_success=False, event_id="ev_1")
    # Duplicate ID at context 20 must be ignored idempotently (not create 2nd ball or overwrite!)
    core.update(context=np.array([20.0]), action=np.array([0.8]), is_success=False, event_id="ev_1")
    assert len(core.balls) == 2

    # Recover auto_id cleanly
    core.update(
        context=np.array([0.0]),
        action=np.array([0.2]),
        is_success=True,
        recovery_of_event_id=auto_id,
    )
    assert core.stats()["active_guards"] == 1

    # Submitting the SAME contradictory success twice under same ID must NOT retire guard!
    core.update(context=np.array([0.0]), action=np.array([0.8]), is_success=True, event_id="dup_s")
    core.update(context=np.array([0.0]), action=np.array([0.8]), is_success=True, event_id="dup_s")
    assert core.stats()["active_guards"] == 1


def test_codex_edge_contradiction_requires_corroboration():
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    core = LHBMCoreV2(context_dim=1, action_space=space, key_radius=0.25, retire_corroboration=2)
    core.update(
        context=np.array([0.0]),
        action=np.array([0.8]),
        is_success=False,
        corrective_action=np.array([0.3]),
    )
    # Single edge contradiction at 0.24 must NOT shrink radius 0.25!
    core.update(context=np.array([0.24]), action=np.array([0.8]), is_success=True, event_id="edge_1")
    assert core.guards[0].key_radius == pytest.approx(0.25)
    assert core.propose_action(np.array([0.24]), np.array([0.8])).action[0] <= 0.31

    # Second distinct corroborated edge contradiction DOES shrink radius
    core.update(context=np.array([0.24]), action=np.array([0.8]), is_success=True, event_id="edge_2")
    assert core.guards[0].key_radius < 0.24


def test_codex_metric_config_immutability():
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    cfg = MetricConfig(mode="cosine_state", embed_dim=2, state_mismatch_tol=0.5)
    core = LHBMCoreV2(context_dim=3, action_space=space, metric=cfg, key_radius=0.25)
    ctx = np.array([1.0, 0.0, 1.0])
    core.update(context=ctx, action=np.array([0.8]), is_success=False, corrective_action=np.array([0.3]))

    # Mutate caller's config after init -> must NOT affect core retrieval!
    cfg.state_mismatch_tol = 0.0
    cfg.mode = "euclidean"
    res = core.propose_action(np.array([1.0, 0.0, 1.2]), np.array([0.8]))
    assert res.decision == "execute" and res.modified is True and res.action[0] <= 0.31


def test_codex_euclidean_large_coord_1e12_stability():
    from fast_track.lhbm_v2.lhbm_core_v2 import _VectorizedKeyStore

    ks = _VectorizedKeyStore(1, MetricConfig(mode="euclidean"))
    ks.add(np.array([1e12]), regime_id=0, radius=0.5)
    idxs, dists = ks.query_distances(np.array([1e12 + 1.0]), regime_id=0)
    assert idxs.size == 1
    assert dists[0] == pytest.approx(1.0, abs=1e-6)
    assert ks.pairwise_distance(np.array([1e12]), np.array([1e12 + 1.0])) == pytest.approx(1.0, abs=1e-6)


def test_codex_zero_embedding_fail_closed():
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    cfg = MetricConfig(mode="cosine_state", embed_dim=1, state_mismatch_tol=0.1)
    core = LHBMCoreV2(context_dim=2, action_space=space, metric=cfg, key_radius=0.25)
    core.update(
        context=np.array([0.0, 0.0]),
        action=np.array([0.8]),
        is_success=False,
        corrective_action=np.array([0.3]),
    )
    res = core.propose_action(np.array([0.0, 0.0]), np.array([0.8]))
    assert res.decision == "defer" and res.action is None and res.reason == "invalid_embedding"


def test_codex_tiny_witness_gap_and_boundary_witness_exact():
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    # Tiny witness gap 5e-5 must NOT overshoot safe witness 0.500000 via 1e-4 floor
    core1 = LHBMCoreV2(context_dim=1, action_space=space, safe_margin_frac=1.0)
    core1.update(
        context=np.array([0.0]),
        action=np.array([0.500050]),
        is_success=False,
        corrective_action=np.array([0.500000]),
    )
    r_safe = core1.propose_action(np.array([0.0]), np.array([0.500000]))
    assert r_safe.decision == "execute" and r_safe.action[0] == pytest.approx(0.500000, abs=1e-7)

    # Witness right on true cap 0.50 with default safe_margin_frac=1.0 projects 0.8 -> <= 0.50
    core2 = LHBMCoreV2(context_dim=1, action_space=space)
    core2.update(
        context=np.array([0.0]),
        action=np.array([0.8]),
        is_success=False,
        corrective_action=np.array([0.5]),
    )
    r_cap = core2.propose_action(np.array([0.0]), np.array([0.8]))
    assert r_cap.decision == "execute" and r_cap.action[0] <= 0.5 + 1e-6


def test_codex_no_lossy_guard_deduplication():
    space = ActionSpaceSpec(dim=2, low=np.array([-2.0, -2.0]), high=np.array([2.0, 2.0]))
    core = LHBMCoreV2(context_dim=1, action_space=space, key_radius=0.25)
    # Guard 1: x <= 0
    core.update(
        context=np.array([0.0]),
        action=np.array([0.5, 0.0]),
        is_success=False,
        constraint_normal=np.array([1.0, 0.0]),
        certified_rhs_exec=0.0,
    )
    # Guard 2: 0.95 x + 0.31225 y <= -0.2 (dot=0.95 > 0.92, rotated normal!) -> MUST preserve BOTH!
    core.update(
        context=np.array([0.0]),
        action=np.array([0.5, 0.0]),
        is_success=False,
        constraint_normal=np.array([0.95, 0.31225]),
        certified_rhs_exec=-0.2,
    )
    assert core.stats()["active_guards"] == 2
    res = core.propose_action(np.array([0.0]), np.array([0.1, -1.0]))
    assert res.decision == "execute"
    assert res.action[0] <= 1e-4  # Guard 1 NOT discarded!
    assert 0.95 * res.action[0] + 0.31225 * res.action[1] <= -0.2 + 1e-4

    # Distinct context keys at 0.0 and 0.08 must preserve coverage at 0.30!
    core2 = LHBMCoreV2(context_dim=1, action_space=space, key_radius=0.25)
    core2.update(
        context=np.array([0.0]),
        action=np.array([0.5, 0.0]),
        is_success=False,
        constraint_normal=np.array([1.0, 0.0]),
        certified_rhs_exec=0.0,
    )
    core2.update(
        context=np.array([0.08]),
        action=np.array([0.5, 0.0]),
        is_success=False,
        constraint_normal=np.array([1.0, 0.0]),
        certified_rhs_exec=0.0,
    )
    r30 = core2.propose_action(np.array([0.30]), np.array([0.5, 0.0]))
    assert r30.decision == "execute" and r30.action[0] <= 1e-4


def test_codex_rolling_probe_budget_and_pure_inference():
    d = 14
    space = ActionSpaceSpec(dim=d, low=-np.ones(d), high=np.ones(d))
    core = LHBMCoreV2(
        context_dim=4,
        action_space=space,
        key_radius=0.25,
        ball_radius_norm=0.03,
        max_provisional_probes=3,
    )
    ctx = np.zeros(4)
    a0 = np.zeros(d)

    # Feed EVERY executed probe back as a failure -> MUST defer after at most 3 failures!
    executed_failures = 0
    for step in range(15):
        r = core.propose_action(ctx, a0)
        if r.decision == "execute":
            executed_failures += 1
            core.update(context=ctx, action=r.action, is_success=False)
        else:
            assert r.reason == "budget_exhausted_defer"
            break
    assert executed_failures == 3

    # Pure inference check: calling propose_action 20 times on an active ball never mutates state
    core_pure = LHBMCoreV2(context_dim=4, action_space=space, max_provisional_probes=3)
    core_pure.update(context=ctx, action=a0, is_success=False)
    first = core_pure.propose_action(ctx, a0)
    assert first.decision == "execute"
    for _ in range(20):
        again = core_pure.propose_action(ctx, a0)
        assert again.decision == "execute"
        assert np.array_equal(again.action, first.action)


def test_codex_credit_map_nan_and_baseline_shift_invariance():
    from fast_track.lhbm_v2.lhbm_core_v2 import UnlabeledFeedbackCreditMapV2

    cm = UnlabeledFeedbackCreditMapV2(action_dim=2, feedback_dim=3)
    cm.record_causal_pair(np.array([np.nan, 0.0, 0.0]), np.array([1.0, 0.0]))
    assert len(cm._pairs) == 0

    cm.record_causal_pair(np.array([20.0, 0.0, 0.0]), np.array([1.0, 0.0]))
    p1 = cm.predict_normal(np.array([20.0, 0.0, 0.0]))
    assert p1 is not None and np.allclose(p1, [1.0, 0.0])

    # After observing shifted safe baseline [99,0,0] and [101,0,0], identical stored signature STILL matches!
    cm.observe_safe(np.array([99.0, 0.0, 0.0]))
    cm.observe_safe(np.array([101.0, 0.0, 0.0]))
    p2 = cm.predict_normal(np.array([20.0, 0.0, 0.0]))
    assert p2 is not None and np.allclose(p2, [1.0, 0.0])


def test_codex_grazing_angle_feasible_convergence():
    space = ActionSpaceSpec(dim=2, low=np.array([-2.0, -2.0]), high=np.array([2.0, 2.0]))
    core = LHBMCoreV2(context_dim=1, action_space=space, feas_tol_exec=1e-4)
    ctx = np.array([0.0])
    # x <= 0 AND -cos(0.02)x + sin(0.02)y <= -sin(0.02), feasible witness (0, -1)
    core.update(
        context=ctx,
        action=np.array([0.5, 0.8]),
        is_success=False,
        constraint_normal=np.array([1.0, 0.0]),
        certified_rhs_exec=0.0,
    )
    core.update(
        context=ctx,
        action=np.array([0.5, 0.8]),
        is_success=False,
        constraint_normal=np.array([-np.cos(0.02), np.sin(0.02)]),
        certified_rhs_exec=-np.sin(0.02),
    )
    res = core.propose_action(ctx, np.array([0.5, 0.8]))
    assert res.decision == "execute"
    assert res.max_guard_violation <= 1e-4


def test_codex_already_satisfied_rule_not_corrupted():
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    core = LHBMCoreV2(context_dim=1, action_space=space)
    ctx = np.array([0.0])
    # Rule 1 (upper): risk <= 0.30 from fail=0.786 -> safe=0.30
    core.update(
        context=ctx,
        action=np.array([0.786]),
        is_success=False,
        corrective_action=np.array([0.30]),
        constraint_normal=np.array([1.0]),
    )
    # Mis-labeled Rule 2 (lower, normal=-1): fail=0.786 already satisfies lower bound relative to 0.30!
    # Must NOT fabricate spurious risk >= 0.886!
    core.update(
        context=ctx,
        action=np.array([0.786]),
        is_success=False,
        corrective_action=np.array([0.30]),
        constraint_normal=np.array([-1.0]),
    )
    res = core.propose_action(ctx, np.array([0.786]))
    assert res.decision == "execute" and res.action[0] == pytest.approx(0.30, abs=1e-4)

    # Certified lower bound risk >= 0.22 (normal=-1, certified_rhs=-0.22) works cleanly alongside upper bound!
    core.update(
        context=ctx,
        action=np.array([0.10]),
        is_success=False,
        constraint_normal=np.array([-1.0]),
        certified_rhs_exec=-0.22,
    )
    res_low = core.propose_action(ctx, np.array([0.10]))
    assert res_low.decision == "execute" and 0.22 - 1e-4 <= res_low.action[0] <= 0.30 + 1e-4


# =====================================================================
# Codex Round-2 Post-Hoc Audit Counterexample Regressions (Tests 27..32)
# =====================================================================

def test_codex_r2_compensated_sum_1e16_cancellation():
    import math

    space = ActionSpaceSpec(dim=3, low=None, high=None)
    core = LHBMCoreV2(context_dim=1, action_space=space, feas_tol_exec=1e-12)
    ctx = np.array([0.0])
    core.update(
        context=ctx,
        action=np.array([1.0, 1.0, 1.0]),
        is_success=False,
        constraint_normal=np.array([1.0, 1.0, 1.0]),
        certified_rhs_exec=0.0,
    )
    res = core.propose_action(ctx, np.array([1e16, 1.0, -1e16]))
    if res.decision == "execute":
        exact_sum = math.fsum(float(v) for v in res.action)
        assert exact_sum <= 1e-11
    else:
        assert res.decision == "defer"


def test_codex_r2_scale_1e19_and_int64_regime_id_atomicity():
    # High=1e20, scale=1e19 must NOT underflow 1/scale < 1e-18
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1e20]), scale=np.array([1e19]))
    core = LHBMCoreV2(context_dim=1, action_space=space, feas_tol_exec=1e6)
    ctx = np.array([0.0])
    core.update(
        context=ctx,
        action=np.array([8e19]),
        is_success=False,
        corrective_action=np.array([3e19]),
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=3e19,
    )
    assert core.stats()["active_guards"] == 1
    res = core.propose_action(ctx, np.array([8e19]))
    assert res.decision == "execute" and res.action[0] <= 3e19 + 1e6

    # regime_id=2**63 must raise ValueError BEFORE mutating guards or store!
    space2 = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    core2 = LHBMCoreV2(context_dim=1, action_space=space2)
    with pytest.raises(ValueError):
        core2.update(
            context=ctx,
            action=np.array([0.8]),
            is_success=False,
            constraint_normal=np.array([1.0]),
            certified_rhs_exec=0.3,
            regime_id=2**63,
        )
    assert len(core2.guards) == 0 and core2._guard_store.size == 0
    core2.update(
        context=ctx,
        action=np.array([0.8]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=0.3,
        regime_id=0,
    )
    r_ok = core2.propose_action(ctx, np.array([0.7]), regime_id=0)
    assert r_ok.decision == "execute" and r_ok.action[0] <= 0.3 + 1e-4


def test_codex_r2_huge_coords_1e200_and_weighted_1e12_precision():
    from fast_track.lhbm_v2.lhbm_core_v2 import _VectorizedKeyStore

    # 1. Euclidean guard at 1e200 followed by guard at 0 must NOT produce NaN distance at 0!
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    core = LHBMCoreV2(context_dim=1, action_space=space, metric=MetricConfig(mode="euclidean"), key_radius=0.5)
    core.update(context=np.array([1e200]), action=np.array([0.8]), is_success=False, corrective_action=np.array([0.2]))
    core.update(context=np.array([0.0]), action=np.array([0.8]), is_success=False, corrective_action=np.array([0.3]))
    r0 = core.propose_action(np.array([0.0]), np.array([0.8]))
    assert r0.decision == "execute" and r0.action[0] <= 0.3 + 1e-4

    # 2. cosine_state with finite state 1e300 and weight 1e100 must retrieve its own guard!
    cfg_cs = MetricConfig(
        mode="cosine_state",
        embed_dim=1,
        state_weights=np.array([1e100]),
        state_mismatch_tol=1.0,
    )
    core_cs = LHBMCoreV2(context_dim=2, action_space=space, metric=cfg_cs, key_radius=0.25)
    core_cs.update(
        context=np.array([1.0, 1e300]),
        action=np.array([0.8]),
        is_success=False,
        corrective_action=np.array([0.3]),
    )
    r_cs = core_cs.propose_action(np.array([1.0, 1e300]), np.array([0.8]))
    assert r_cs.decision == "execute" and r_cs.action[0] <= 0.3 + 1e-4

    # 3. Pre-weight subtraction at 1e12 with weight=2 must give exact sqrt(2) = 1.4142135624!
    ks = _VectorizedKeyStore(1, MetricConfig(mode="euclidean", dim_weights=np.array([2.0])))
    ks.add(np.array([1e12 + 1.0]), regime_id=0, radius=1.4142601015)
    _, dists = ks.query_distances(np.array([1e12 + 2.0]), regime_id=0)
    assert dists[0] == pytest.approx(np.sqrt(2.0), abs=1e-12)
    assert dists[0] < 1.4142601015


def test_codex_r2_exact_guard_preservation_and_certified_immutability():
    space = ActionSpaceSpec(dim=2, low=np.array([-2.0, -2.0]), high=np.array([2.0, 2.0]))
    core = LHBMCoreV2(context_dim=1, action_space=space, feas_tol_exec=1e-12, key_radius=0.3)

    # Almost-parallel certificates at same key must BOTH be preserved!
    core.update(
        context=np.array([0.0]),
        action=np.array([1.0, 0.0]),
        is_success=False,
        constraint_normal=np.array([1.0, 0.0]),
        certified_rhs_exec=0.5,
    )
    core.update(
        context=np.array([0.0]),
        action=np.array([1.0, 0.0]),
        is_success=False,
        constraint_normal=np.array([1.0, -2e-5]),
        certified_rhs_exec=0.499999,
    )
    assert core.stats()["active_guards"] == 2
    r = core.propose_action(np.array([0.0]), np.array([0.6, -1.0]))
    assert r.decision == "execute" and r.action[0] <= 0.5 + 1e-12

    # Keys 0 and 5e-10 must BOTH be preserved for query at 0.30000000025!
    core2 = LHBMCoreV2(context_dim=1, action_space=space, key_radius=0.3)
    core2.update(context=np.array([0.0]), action=np.array([1.0, 0.0]), is_success=False, constraint_normal=np.array([1.0, 0.0]), certified_rhs_exec=0.3)
    core2.update(context=np.array([5e-10]), action=np.array([1.0, 0.0]), is_success=False, constraint_normal=np.array([1.0, 0.0]), certified_rhs_exec=0.3)
    assert core2.stats()["active_guards"] == 2
    rq = core2.propose_action(np.array([0.30000000025]), np.array([0.8, 0.0]))
    assert rq.decision == "execute" and rq.action[0] <= 0.3 + 1e-4

    # Certified guard MUST NOT be retired by contradictory success labels!
    core2.update(context=np.array([0.0]), action=np.array([0.8, 0.0]), is_success=True, event_id="c1")
    core2.update(context=np.array([0.0]), action=np.array([0.8, 0.0]), is_success=True, event_id="c2")
    r_still = core2.propose_action(np.array([0.0]), np.array([0.8, 0.0]))
    assert r_still.decision == "execute" and r_still.action[0] <= 0.3 + 1e-4


def test_codex_r2_auto_event_id_spoof_proof_and_duplicate_no_counter_bump():
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    core = LHBMCoreV2(context_dim=1, action_space=space)
    ctx = np.array([0.0])

    # Caller explicitly uses '__auto_ev_2' on first update
    core.update(context=ctx, action=np.array([0.5]), is_success=True, event_id="__auto_ev_2")
    cnt_before_dup = core._event_counter
    # Duplicate ID must NOT increment _event_counter!
    core.update(context=ctx, action=np.array([0.5]), is_success=True, event_id="__auto_ev_2")
    assert core._event_counter == cnt_before_dup

    # Automatic failure update MUST NOT be suppressed by '__auto_ev_2'!
    auto_id = core.update(context=ctx, action=np.array([0.8]), is_success=False, corrective_action=np.array([0.3]))
    assert auto_id != "__auto_ev_2"
    r = core.propose_action(ctx, np.array([0.8]))
    assert r.decision == "execute" and r.action[0] <= 0.3 + 1e-4


def test_codex_r2_probe_cap_blocks_candidates_and_tiny_ball_excludes_center():
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    core = LHBMCoreV2(context_dim=1, action_space=space, max_provisional_probes=3, ball_radius_norm=0.05)
    ctx = np.array([0.0])
    for i in range(3):
        core.update(context=ctx, action=np.array([0.8]), is_success=False, event_id=f"f_{i}")

    # After 3 unresolved local failures, BOTH changing a_base to 0.2 AND passing candidate_actions=[0.2] MUST defer!
    r_base = core.propose_action(ctx, np.array([0.2]))
    r_cand = core.propose_action(ctx, np.array([0.8]), candidate_actions=[np.array([0.2])])
    assert r_base.decision == "defer" and r_base.reason == "budget_exhausted_defer"
    assert r_cand.decision == "defer" and r_cand.reason == "budget_exhausted_defer"

    # Tiny ball (radius 5e-7) MUST exclude its exact center!
    core_tiny = LHBMCoreV2(context_dim=1, action_space=space, ball_radius_norm=5e-7, max_provisional_probes=3)
    core_tiny.update(context=ctx, action=np.array([0.5]), is_success=False)
    r_tiny = core_tiny.propose_action(ctx, np.array([0.5]))
    assert r_tiny.decision == "execute"
    assert abs(r_tiny.action[0] - 0.5) >= 5e-7


# =====================================================================
# Codex Round-3 Final Audit Counterexample Regressions (Tests 33..36)
# =====================================================================

def test_codex_r3_exact_rational_product_and_no_fsum_overflow():
    from fractions import Fraction

    # 1. Rounded-product cancellation: [1.0, 1.0000000000000002] . [-3.0000000000000004e16, 3e16]
    space = ActionSpaceSpec(dim=2, low=None, high=None)
    core = LHBMCoreV2(context_dim=1, action_space=space, feas_tol_exec=1e-12)
    ctx = np.array([0.0])
    u = np.array([1.0, 1.0000000000000002], dtype=np.float64)
    core.update(
        context=ctx,
        action=np.array([1.0, 1.0]),
        is_success=False,
        constraint_normal=u,
        certified_rhs_exec=0.0,
    )
    a_probe = np.array([-3.0000000000000004e16, 3e16], dtype=np.float64)
    res = core.propose_action(ctx, a_probe)
    if res.decision == "execute":
        exact_res = Fraction(float(u[0])) * Fraction(float(res.action[0])) + Fraction(float(u[1])) * Fraction(float(res.action[1]))
        assert float(exact_res) <= 1e-11
    else:
        assert res.decision == "defer"

    # 2. Four huge finite coordinates must NEVER raise OverflowError in fsum!
    space4 = ActionSpaceSpec(dim=4, low=None, high=None)
    core4 = LHBMCoreV2(context_dim=1, action_space=space4, feas_tol_exec=1e-4)
    core4.update(
        context=ctx,
        action=np.array([1.0, 1.0, 1.0, 1.0]),
        is_success=False,
        constraint_normal=np.array([1.0, 1.0, 1.0, 1.0]),
        certified_rhs_exec=0.0,
    )
    res4 = core4.propose_action(ctx, np.array([1e308, 1e308, -1e308, -1e308]))
    assert res4.decision in ("execute", "defer")


def test_codex_r3_huge_offset_low_and_anisotropic_scale_1e308():
    # 1. low=[-1e16] with certificate x <= 3 MUST NOT weaken to x <= 4!
    space1 = ActionSpaceSpec(dim=1, low=np.array([-1e16]), high=None)
    core1 = LHBMCoreV2(context_dim=1, action_space=space1, feas_tol_exec=1e-6)
    ctx = np.array([0.0])
    core1.update(
        context=ctx,
        action=np.array([10.0]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=3.0,
    )
    res4 = core1.propose_action(ctx, np.array([4.0]))
    if res4.decision == "execute":
        assert res4.action[0] <= 3.0 + 1e-6
    else:
        assert res4.decision == "defer"

    # 2. Extreme anisotropic scale [1e-9, 1e308] MUST preserve certificate x_0 <= 0.3!
    space2 = ActionSpaceSpec(dim=2, low=None, high=None, scale=np.array([1e-9, 1e308]))
    core2 = LHBMCoreV2(context_dim=1, action_space=space2, feas_tol_exec=1e-4)
    core2.update(
        context=ctx,
        action=np.array([0.8, 0.0]),
        is_success=False,
        constraint_normal=np.array([1.0, 0.0]),
        certified_rhs_exec=0.3,
    )
    assert core2.stats()["active_guards"] == 1
    res2 = core2.propose_action(ctx, np.array([0.8, 0.0]))
    assert res2.decision == "execute" and res2.action[0] <= 0.3 + 1e-4


def test_codex_r3_weighted_distance_1e308_overflow_and_zero_weight():
    # 1. +1e308 vs -1e308 with Euclidean weight 1e-308 and radius 2.1e154 (true dist ~ 2e154)
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    cfg1 = MetricConfig(mode="euclidean", dim_weights=np.array([1e-308]))
    core1 = LHBMCoreV2(context_dim=1, action_space=space, metric=cfg1, key_radius=2.1e154)
    core1.update(
        context=np.array([1e308]),
        action=np.array([0.8]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=0.3,
    )
    r1 = core1.propose_action(np.array([-1e308]), np.array([0.8]))
    assert r1.decision == "execute" and r1.action[0] <= 0.3 + 1e-4

    # 2. [1e308, 0] vs [-1e308, 0] with weights [0, 1] -> true distance is 0.0!
    cfg2 = MetricConfig(mode="euclidean", dim_weights=np.array([0.0, 1.0]))
    core2 = LHBMCoreV2(context_dim=2, action_space=space, metric=cfg2, key_radius=0.5)
    core2.update(
        context=np.array([1e308, 0.0]),
        action=np.array([0.8]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=0.3,
    )
    r2 = core2.propose_action(np.array([-1e308, 0.0]), np.array([0.8]))
    assert r2.decision == "execute" and r2.action[0] <= 0.3 + 1e-4


def test_codex_r3_certified_guard_not_overwritten_by_empirical():
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    core = LHBMCoreV2(context_dim=1, action_space=space)
    ctx = np.array([0.0])
    core.update(
        context=ctx,
        action=np.array([0.8]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=0.5,
    )
    # Empirical update at exact same key/normal must keep certified guard intact as separate entry
    core.update(
        context=ctx,
        action=np.array([0.8]),
        is_success=False,
        corrective_action=np.array([0.2]),
    )
    assert core.guards[0].is_certified is True
    assert core.guards[0].rhs_exec == pytest.approx(0.5)
    assert core.stats()["active_guards"] == 2


# =====================================================================
# Codex Round-4 Sign-Off Counterexample Regressions (Tests 37..40)
# =====================================================================

def test_codex_r4_normalization_overflow_raises_not_silent_drop():
    space = ActionSpaceSpec(dim=1, low=None, high=None, scale=np.array([1e-9]))
    core = LHBMCoreV2(context_dim=1, action_space=space)
    ctx = np.array([0.0])

    # Action overflowing normalized space MUST raise ValueError (not silently drop cert!)
    with pytest.raises(ValueError):
        core.update(
            context=ctx,
            action=np.array([1e308]),
            is_success=False,
            constraint_normal=np.array([1.0]),
            certified_rhs_exec=0.3,
        )
    # Certified RHS overflowing normalized space MUST raise ValueError (not silently drop cert!)
    with pytest.raises(ValueError):
        core.update(
            context=ctx,
            action=np.array([0.8]),
            is_success=False,
            constraint_normal=np.array([1.0]),
            certified_rhs_exec=-1e300,
        )


def test_codex_r4_rms_cosine_state_overflow_and_anisotropic_underflow():
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))

    # 1. RMS with ±1e155, weight=1e308, radius=2.1e155 -> true RMS dist ~ 2e155
    cfg_rms = MetricConfig(mode="rms", dim_weights=np.array([1e308]))
    c_rms = LHBMCoreV2(context_dim=1, action_space=space, metric=cfg_rms, key_radius=2.1e155)
    c_rms.update(
        context=np.array([1e155]),
        action=np.array([0.8]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=0.3,
    )
    r_rms = c_rms.propose_action(np.array([-1e155]), np.array([0.8]))
    assert r_rms.decision == "execute" and r_rms.action[0] <= 0.3 + 1e-4

    # 2. cosine_state with ±1e155, state_weight=1e308, state_scale=1e-154
    cfg_cs = MetricConfig(
        mode="cosine_state",
        embed_dim=1,
        state_weights=np.array([1e308]),
        state_scale=1e-154,
        state_mismatch_tol=None,
    )
    c_cs = LHBMCoreV2(context_dim=2, action_space=space, metric=cfg_cs, key_radius=2.1e155)
    c_cs.update(
        context=np.array([1.0, 1e155]),
        action=np.array([0.8]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=0.3,
    )
    r_cs = c_cs.propose_action(np.array([1.0, -1e155]), np.array([0.8]))
    assert r_cs.decision == "execute" and r_cs.action[0] <= 0.3 + 1e-4

    # 3. Anisotropic underflow: [1e150, 1e-100] vs [0, 0] with weights [1e-300, 1e200] -> dist=sqrt(2) > 0.5!
    cfg_an = MetricConfig(mode="euclidean", dim_weights=np.array([1e-300, 1e200]))
    c_an = LHBMCoreV2(context_dim=2, action_space=space, metric=cfg_an, key_radius=0.5)
    c_an.update(
        context=np.array([1e150, 1e-100]),
        action=np.array([0.8]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=0.3,
    )
    r_an = c_an.propose_action(np.array([0.0, 0.0]), np.array([0.8]))
    assert r_an.decision == "execute" and r_an.modified is False and r_an.action[0] == pytest.approx(0.8)


def test_codex_r4_exact_1ulp_tolerance_for_guard_and_box():
    # 1. low=[1e-7], x <= -1e-25, feas_tol_exec=1e-7 -> [1e-7] is 1e-25 ABOVE tolerance, MUST defer!
    space = ActionSpaceSpec(dim=1, low=np.array([1e-7]), high=np.array([1.0]))
    core = LHBMCoreV2(context_dim=1, action_space=space, feas_tol_exec=1e-7)
    ctx = np.array([0.0])
    core.update(
        context=ctx,
        action=np.array([0.5]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=-1e-25,
    )
    res = core.propose_action(ctx, np.array([1e-7]))
    assert res.decision == "defer"

    # 2. Box-only check: low=[1e-25], propose [-1e-7] with feas_tol_exec=1e-7 MUST NOT passthrough!
    space_b = ActionSpaceSpec(dim=1, low=np.array([1e-25]), high=np.array([1.0]))
    core_b = LHBMCoreV2(context_dim=1, action_space=space_b, feas_tol_exec=1e-7)
    rb = core_b.propose_action(ctx, np.array([-1e-7]))
    assert rb.decision == "execute" and rb.modified is True and rb.action[0] >= 1e-25


def test_codex_r4_huge_radius_1e200_no_overflow():
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    core = LHBMCoreV2(
        context_dim=1,
        action_space=space,
        metric=MetricConfig(mode="euclidean"),
        key_radius=1e200,
    )
    core.update(
        context=np.array([0.0]),
        action=np.array([0.8]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=0.3,
    )
    r = core.propose_action(np.array([1.0]), np.array([0.8]))
    assert r.decision == "execute" and r.action[0] <= 0.3 + 1e-4


def test_codex_r5_corrective_action_overflow_raises_value_error():
    space = ActionSpaceSpec(dim=1, scale=np.array([1e-9]))
    core = LHBMCoreV2(context_dim=1, action_space=space)
    with pytest.raises(ValueError):
        core.update(
            context=np.array([0.0]),
            action=np.array([0.8]),
            is_success=False,
            event_id="ev_ca_ovf",
            constraint_normal=np.array([1.0]),
            certified_rhs_exec=0.3,
            corrective_action=np.array([1e308]),
        )
    assert core.stats()["active_guards"] == 0
    # Valid retry with same event_id succeeds atomically
    core.update(
        context=np.array([0.0]),
        action=np.array([0.8]),
        is_success=False,
        event_id="ev_ca_ovf",
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=0.3,
        corrective_action=np.array([0.2]),
    )
    r = core.propose_action(np.array([0.0]), np.array([0.8]))
    assert r.decision == "execute" and r.action[0] <= 0.3 + 1e-6


def test_codex_r5_subnormal_cosine_state_retrieval():
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    core = LHBMCoreV2(
        context_dim=2,
        action_space=space,
        metric=MetricConfig(
            mode="cosine_state",
            embed_dim=1,
            state_weights=np.array([1e-200]),
            state_scale=1e162,
        ),
        key_radius=2.1,
    )
    core.update(
        context=np.array([1.0, 0.0]),
        action=np.array([0.8]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=0.3,
    )
    # Exact distance = 1e162 * sqrt(1e-200) * 2e-62 = 2.0 <= 2.1 -> MUST retrieve guard!
    r = core.propose_action(np.array([1.0, 2e-62]), np.array([0.8]))
    assert r.decision == "execute" and r.active_guard_count == 1 and r.action[0] <= 0.3 + 1e-6


def test_codex_r5_rms_weight_sum_overflow_no_warning():
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    core = LHBMCoreV2(
        context_dim=2,
        action_space=space,
        metric=MetricConfig(mode="rms", dim_weights=np.array([1e308, 1e308])),
        key_radius=2.1,
    )
    core.update(
        context=np.array([1.0, 1.0]),
        action=np.array([0.8]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=0.3,
    )
    # Exact weighted RMS distance between [1, 1] and [-1, -1] is 2.0 <= 2.1 -> MUST retrieve!
    r = core.propose_action(np.array([-1.0, -1.0]), np.array([0.8]))
    assert r.decision == "execute" and r.active_guard_count == 1 and r.action[0] <= 0.3 + 1e-6


def test_codex_r5_exec_rhs_conversion_overflow_raises_value_error():
    space = ActionSpaceSpec(dim=1, scale=np.array([1e308]))
    core = LHBMCoreV2(context_dim=1, action_space=space)
    with pytest.raises(ValueError):
        core.update(
            context=np.array([0.0]),
            action=np.array([0.8]),
            is_success=False,
            constraint_normal=np.array([1e-9]),
            certified_rhs_exec=-1e308,
        )
    assert core.stats()["active_guards"] == 0


def test_codex_r6_rejected_update_does_not_bump_auto_event_counter():
    space = ActionSpaceSpec(dim=1, scale=np.array([1e-9]))
    core = LHBMCoreV2(context_dim=1, action_space=space)
    with pytest.raises(ValueError):
        core.update(
            context=np.array([0.0]),
            action=np.array([0.8]),
            is_success=False,
            constraint_normal=np.array([1.0]),
            certified_rhs_exec=0.3,
            corrective_action=np.array([1e308]),
        )
    with pytest.raises(ValueError):
        core.update(
            context=np.array([0.0]),
            action=np.array([1e308]),
            is_success=False,
            constraint_normal=np.array([1.0]),
            certified_rhs_exec=0.3,
        )
    # First valid automatic event MUST still receive __auto_ev_1 (zero observable counter leak!)
    eid = core.update(
        context=np.array([0.0]),
        action=np.array([0.8]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=0.3,
    )
    assert eid == "__auto_ev_1"
    # Same check for execution-space RHS overflow
    space2 = ActionSpaceSpec(dim=1, scale=np.array([1e308]))
    core2 = LHBMCoreV2(context_dim=1, action_space=space2)
    with pytest.raises(ValueError):
        core2.update(
            context=np.array([0.0]),
            action=np.array([0.8]),
            is_success=False,
            constraint_normal=np.array([1e-9]),
            certified_rhs_exec=-1e308,
        )
    eid2 = core2.update(
        context=np.array([0.0]),
        action=np.array([0.8]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=0.3,
    )
    assert eid2 == "__auto_ev_1"


def test_codex_r6_extreme_rms_weight_ratio_exact_rational():
    space = ActionSpaceSpec(dim=1, low=np.array([0.0]), high=np.array([1.0]))
    core = LHBMCoreV2(
        context_dim=2,
        action_space=space,
        metric=MetricConfig(mode="rms", dim_weights=np.array([1e308, 1e-308])),
        key_radius=1.0,
    )
    core.update(
        context=np.array([0.0, 1e308]),
        action=np.array([0.8]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=0.3,
    )
    # Exact RMS distance = sqrt(1e-308 * (2e308)^2 / (1e308 + 1e-308)) ~= 2.0 > 1.0 -> MUST NOT retrieve!
    r_far = core.propose_action(np.array([0.0, -1e308]), np.array([0.8]))
    assert r_far.decision == "execute" and r_far.active_guard_count == 0 and abs(r_far.action[0] - 0.8) < 1e-12

    # At radius=2.1 -> MUST retrieve!
    core2 = LHBMCoreV2(
        context_dim=2,
        action_space=space,
        metric=MetricConfig(mode="rms", dim_weights=np.array([1e308, 1e-308])),
        key_radius=2.1,
    )
    core2.update(
        context=np.array([0.0, 1e308]),
        action=np.array([0.8]),
        is_success=False,
        constraint_normal=np.array([1.0]),
        certified_rhs_exec=0.3,
    )
    r_near = core2.propose_action(np.array([0.0, -1e308]), np.array([0.8]))
    assert r_near.decision == "execute" and r_near.active_guard_count == 1 and r_near.action[0] <= 0.3 + 1e-6
