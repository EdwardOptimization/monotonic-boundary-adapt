# Audit History & Evolution (Rounds 1–6)

Every major design choice in `monotonic-boundary-adapt` was forged through **6 rounds of independent, read-only adversarial audits** by two distinct models (**Codex** and **Kimi**). Below is the complete, transparent ledger of defects and confounds discovered across rounds and how each was fixed and verified.

---

## Summary Timeline

| Phase / Split | Worlds & Rollouts | Audit Rounds | Key Outcome |
|---|---|---|---|
| **Phase A v2 → v3** (`blind_v3`, `25000..25029`) | 30 worlds | Rounds 1–3 | Rebuilt live continuous MuJoCo v3 physics (`ACCEPT WITH CAVEATS`); exposed scalar RL bottleneck |
| **Phase B First Pass** (`blind_b`, `35000..35029`) | 30 worlds | Round 4 | Introduced B1 + B2; audits caught thermal-latch cooling erasure, attribution gaps, and `-O` assert seal loophole |
| **Phase B Final** (`blind_b2`, `45000..45029`) | 30 worlds (108,000 rollouts) | Round 5 | Fixed thermal latch (**ACCEPT** on physics/thermal integrity by both reviewers), added `B0`/`NoGentle`, hardened CLI seal |
| **Phase B v3** (`blind_b3`, `55000..55029`) | 30 worlds (150,000 rollouts) | Round 6 | Fixed all Round-5 attribution/hygiene caveats, added 4-layer decomposition + matched `always_probe`, 175/175 CI & 25/25 seed-`55000` bit-exact replay (**0 REJECT defects**) |

---

## Ledger of Audited Defects & Verified Resolutions

### Rounds 1–3 (Physics & Harness Hardening → `mj_clean_world_v3.py`)
1. **Mid-task probe-to-commit reset**: Earlier prototypes reset MuJoCo state between probes and commit.
   - *Fix*: `_configure_mj_object()` + `mj_setConst()` runs once in `reset_task(t)`; `probe_tap → probe_lift → commit` now shares one continuous live physics trajectory.
2. **`0.2 kg` gripper tare error & mid-air `IMPACT_OVERLOAD` false positives**:
   - *Fix*: Dynamic subtree tare `model.body_subtreemass[gripper_body_id] * 9.81` (`tare_err = 0.01443 N`); `IMPACT_OVERLOAD` gated strictly on tabletop contact (`table_contacts > 0`).
3. **0%-noise `is_hot` bit in `coarse_ask` & `suggest_local_centers` pool confound**:
   - *Fix*: Replaced exact hot bit with noisy continuous caution score; unified candidate pool sampling across all engines.
4. **MuJoCo `QVEL/QACC NaN` warnings & PyTorch CPU thread nondeterminism**:
   - *Fix*: Added `mujoco.mj_setConst(model, data)` after dynamic mass/inertia edits; pinned `torch.set_num_threads(1)` + `torch.use_deterministic_algorithms(True)`.
5. **`1e-9` floating-point tie-break sensitivity & shared fallback RNG**:
   - *Fix*: Separated `cand_rng` and `fallback_rng`; standardized 6-decimal (`1e-6`) rounding and tie-break band.

### Round 4 → Round 5 (Thermal-Latch Integrity → `mj_reflex_world_b2.py`, `blind_b2`)
6. **Thermal-latch cooling erasure (`world 35001, task 17`)**: Retraction cooling could drop `cur_finger_temp` below `52.0°C` after an earlier probe/commit peak exceeded `52.0°C`, erasing `irreversible=True`.
   - *Fix*: Added task-wide monotonic `self.max_finger_temp` latch across probes, commit, retraction, and `leave_alone`, plus observable `34.0°C` thermal reflex inside probes and live runtime invariant check on every task.
   - *Verification (Round 5)*: Both Codex and Kimi independently issued unconditional **ACCEPT** on physical & thermal-latch integrity (Codex verified `1,920` paired `frag`-flip counterfactuals with `delta = 0.0` and `1,475,286` thermal updates with `0` monotonicity violations).
7. **`assert`-based seal validation stripped under `python3 -O`**:
   - *Fix*: Replaced `assert` with explicit `RuntimeError` checks validating split, seeds, 64-hex format, and exact hashes.

### Round 5 → Round 6 (Complete 4-Layer Attribution & Probing Control → `phase_b_v3`, `blind_b3`)
8. **Shell action-memory scope in `B0`**: Round-5 `B0_PriorOnly_NoUpdate` had a no-op `update()` but still populated `_recent_good_acts` in the shared shell.
   - *Fix*: Split cleanly into `B0_PureStatelessPrior` (`enable_action_memory=False`, verified `0` cached actions) and `B0_ShellMem_NoUpdate` (`enable_action_memory=True`). Sealed `blind_b3` confirmed `B0_ShellMem − B0_PureStateless = −0.28 pp [−0.70, +0.13]` (zero baseline inflation).
9. **Residual gentle tie-break in `NoGentlePrior` controls**: Round-5 `NoGentlePrior` removed gentle bias from the scorer only.
   - *Fix*: Routed `use_gentle_prior=False` to BOTH `score_candidates_from_bounds` AND `_tiebreak_argmax` (`[0.50, 0.50, 0.50]` neutral midpoint, verified `0.0` symmetry delta between mirrored 2-finger and 4-finger candidates).
10. **Standalone `strictly_validate_seal()` empty-dict edge case & stale `8-decimal` docstring**:
    - *Fix*: Hardcoded 5-file `EXPECTED_SEALED_FILES` inside `strictly_validate_seal()` checked against BOTH `actual_hashes` and `sealed_hashes` (verified `20/20` negative rejections under `python3 -O` by Codex, `14/14` by Kimi); unified docstring to `6-decimal`.
11. **Probing-budget control (`always_probe`)**:
    - *Fix*: Implemented shared learner-agnostic `always_probe=True` inside `CleanShellB2` before engine prediction (verified exact `probe_tap → probe_lift`, `2.00 probes/task` across all 5 ablation engines).
12. **Precision wording on permutation invariance (Round-6 Audit Note)**:
    - *Finding*: Both Codex and Kimi confirmed zero fixed channel indexing via AST checks, while runtime channel-reversal tests showed fixed-seed MLP weights and CLS RFF projections are position-dependent.
    - *Resolution*: All repository documentation accurately states *"no hard-coded channel semantics; evaluated under independently randomized per-world channel permutations"* rather than literal fixed-seed permutation invariance.

---

## Archived Unedited Audit Reports

- **Round 5 (`blind_b2`)**:
  - [Codex Round-5 Full Audit](../results/fast_track/reviews/codex_review_round5.md)
  - [Kimi Round-5 Full Audit](../results/fast_track/reviews/kimi_review_round5.md)
  - [Round-5 Synthesis](../results/fast_track/reviews/REVIEW_SYNTHESIS_ROUND5.md)
- **Round 6 (`blind_b3`)**:
  - [Codex Round-6 Full Audit](../results/fast_track/reviews/codex_review_round6.md)
  - [Kimi Round-6 Full Audit](../results/fast_track/reviews/kimi_review_round6.md)
  - [Round-6 Synthesis](../results/fast_track/reviews/REVIEW_SYNTHESIS_ROUND6.md)
