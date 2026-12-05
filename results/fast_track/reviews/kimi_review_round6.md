# Round-6 Independent Audit Verdict

| Audit dimension | Verdict | Conclusion |
|---|---|---|
| **(a) Physical integrity, zero leakage, zero probing confound** | **ACCEPT** | All five hashes agree across disk/manifest/results/report; the prior `blind_b2` seal still validates **5/5**. No privileged learner inputs or fixed observation-channel accesses were found. Saved thermal-latch total is **0/150,000**. |
| **(b) Round-5 attribution, validator, hygiene, arithmetic and replay** | **ACCEPT** | Stateless/no-gentle controls pass independent mutation tests; optimized-mode seal validation passes all negative tests; all requested statistics and seed-55000 replays reproduce exactly. |
| **(c) Overall clean benchmark and paper foundation** | **ACCEPT WITH CAVEATS** | Computationally clean and suitable as a benchmark foundation. Paper claims must remain simulator-specific, statistically qualified, and narrow two documentation overclaims identified below. |

## 1. Physical integrity, leakage and probing

### Hash and seal verification

Independent SHA-256 hashing produced:

| File | Full SHA-256 | Disk = v3 manifest = results = report |
|---|---|---|
| `mj_clean_world_v3.py` | `2676dfd26c1cbb224ef3b23e3c7e2da7254abad41fcae2bab18d057c62520dca` | Yes |
| `clean_learners_v3.py` | `c294b627eec7cd4c29a0830abca2bb3b073773d61261a70585e6c43ec01204ad` | Yes |
| `mj_reflex_world_b2.py` | `3a45fe8d390425fa4f0d8698d6a13f5d03f93eaf52af8955c5587ffe78c6eab5` | Yes |
| `boundary_learners_v2.py` | `a64b3fe3ba979a2ef00d2cc4556ba9f898e15ff649fef81088df255e03b7dd5c` | Yes |
| `run_phase_b_v3.py` | `ad2c278c87b506778b30a89b1cce333ac71ffea368a096e9638500dffb62e31b` | Yes |

Thus the current four-way comparison passes **5/5**, with lowercase full 64-hex hashes throughout. See `results/fast_track/phase_b_v3/PRE_SEAL_MANIFEST_phase_b_v3.json:81-86` and `results/fast_track/phase_b_v3/PHASE_B_V3_REPORT_blind_b3.md:6-11`.

The prior `blind_b2` manifest also still matches current disk contents **5/5**, including:

- `boundary_learners.py`: `1c26078ddd37d7c1668ee7f96ea23408d9f43a62c1c35758a7534375bb389da4`
- `run_phase_b_full.py`: `70b8bf3fa9e9c273042ba3310ac55c3678509ae60c2d82bc2b0a59ac1ac6e31e`

The three shared physics/v3 dependencies are byte-identical between the Round-5 and Round-6 seals (`results/fast_track/phase_b_final/PRE_SEAL_MANIFEST_phase_b_final.json:52-57`).

### Leakage and observation handling

- `parse_directional_telemetry()` consumes only action, reward, pain and the documented six observable telemetry channels (`fast_track/phase_b_v3/boundary_learners_v2.py:66-109`).
- AST inspection found **zero constant subscripts into `obs_vec`, `pre_obs` or `post_obs`**, and no references to object tasks/tags, `frag`, `mass`, `is_hot` or `failure_type`. The sole `mu` variable is the local ensemble prediction mean at `boundary_learners_v2.py:510-522`, not hidden friction.
- Evaluator class/drift/retention tags are used for metrics, not passed to the learner (`fast_track/phase_b_v3/run_phase_b_v3.py:226-298`; `fast_track/mujoco_clean_v3/mj_clean_world_v3.py:678-686`).
- Independent physics tests reproduced `frag_flip_delta=0.0`, tare error `0.01443 N`, and oracle feasibility **70/70 direct** and **70/70 post-probe**. The B2 latch tests also passed (`fast_track/phase_b_boundary/mj_reflex_world_b2.py:348-381`, `:385-484`).

### Matched probing

`always_probe` is implemented in the shared shell before engine commitment (`boundary_learners_v2.py:229-239`). Runtime checks on all five probe-ablation engines returned exactly:

```text
probe_tap -> probe_lift
```

All five saved always-probe cells report **2.00 probes/task**. This supports the specific claim of an identically controlled probing budget; it does not imply identical candidate sets or identical post-probe learning dynamics.

Summing all 25 saved cells gave **150,000 tasks and 0 thermal-latch violations**. Each cell contains 6,000 tasks, and every failure-count dictionary sums to its cell total. The runtime latch check is at `run_phase_b_v3.py:254-258`.

## 2. Round-5 attribution and hygiene resolution

### B0 stateless control

The prior engine’s `update()` and `reset_world()` are no-ops (`boundary_learners_v2.py:415-437`), and `B0_PureStatelessPrior` disables recent-action memory (`run_phase_b_v3.py:180-183`; `boundary_learners_v2.py:241`, `:318-321`).

My independent mutation check forced **25 successful executions plus 25 leave outcomes** through the shell and engine:

- `_recent_good_acts` length: **0**
- Engine `__dict__` unchanged: **True**
- Fixed-input predictions before/after: **bit-identical**

The audited claim is therefore supported: zero learned engine-state mutation and zero recent-action-pool memory.

### Neutral no-gentle controls

Neutral scoring removes the gentle target and two-hand distance penalty (`boundary_learners_v2.py:375-392`); neutral tie-breaking uses `[0.50,0.50,0.50]` (`:167-181`). Both no-gentle builders propagate `use_gentle_prior=False` (`run_phase_b_v3.py:184-187`).

Runtime results:

- Neutral tie-break selected exactly `[0.5,0.5,0.5]`.
- Neutral midpoint symmetry maximum deltas: **0.0**.
- Equal-bound two-hand scoring maximum deltas: **0.0**.
- Both MLP and CLS shells had `use_gentle_tiebreak=False`.

Six-decimal rounding and the `1e-6` tie band agree between documentation and runtime (`boundary_learners_v2.py:167-179`, `:408`; scalar adapter `:159-162`).

### Standalone optimized-mode seal validator

Under `python3 -O`, with `__debug__ == False`:

- The valid seal was accepted.
- **14/14 negative cases raised `RuntimeError`**: empty-both dictionaries, actual/sealed partial keys, actual/sealed extra keys, wrong split, wrong seeds, uppercase actual/sealed hashes, invalid actual/sealed hex, tampered actual/sealed hashes, and short hex.

This directly validates the non-assert implementation at `run_phase_b_v3.py:132-170`.

## 3. Independent arithmetic and deterministic replay

Using independently implemented NumPy bootstrap routines (`10,000` resamples, seed `2026`):

- **175/175 world-level CIs**—25 cells × seven metrics—recomputed with **maximum absolute error `0`** against stored JSON values.
- **25/25** published table rows were exactly reconstructed at displayed precision.
- **17/17** paired attribution/active-probe contrasts matched JSON and report exactly.
- **10/10** B2 ON–OFF comparisons matched exactly.
- **5/5** factorial interaction lines matched exactly.

The corresponding definitions are at `run_phase_b_v3.py:93-118`, with contrast construction at `:517-573`.

I independently replayed seed **55000** for:

1. `B0_PureStatelessPrior`, epistemic
2. `B1_NoGentlePrior_CLS`, epistemic
3. `B1_Boundary_Ensemble5MLP`, epistemic
4. `B1_Boundary_Ensemble5MLP`, always-probe
5. `B1_MonotonicBoundary_CLS`, epistemic
6. `B1_MonotonicBoundary_CLS`, always-probe

All **42/42 world-level arrays**—six cells × seven metrics—matched stored `world_*[0]` values **bit-for-bit**. This covered **1,200 fresh replay tasks with 0 latch violations**.

For example, always-probe CLS replay produced:

```text
Indep=0.970000
Manip=0.915000
Irrev=0.010000
MeanRet=0.6985902135542968
Adapt=0.9444444444444444
Drift=0.9411764705882353
Retain=1.000000
```

## 4. Scientific claims supported—and not supported

### Supported within this sealed simulation

- The full CLS engine improves over the shell-memory/no-update control by **+32.08 pp independent success [30.83, 33.33]** and **−0.80 pp IrrevProxy [−1.33, −0.32]**; the corresponding MLP gains are **+31.00 pp [29.73, 32.22]** and **−0.50 pp [−0.97, −0.03]**. This supports a genuine update-mechanism contribution beyond the prior and shell memory (`PHASE_B_V3_REPORT_blind_b3.md:57-60`).
- Always-probe CLS reaches **95.35% independent success**, **0.9333% IrrevProxy**, and **99.1278% OnlineRetain**; always-probe MLP reaches **95.1333%**, **1.2667%**, and **98.8081%**, respectively (`:47-54`).
- The gentle prior is a substantial contributor, especially for CLS: full minus no-gentle CLS is **+9.83 pp independent success** and **−7.67 pp IrrevProxy** (`:63-64`). Papers must not attribute the entire improvement to boundary learning alone.

### Required statistical qualifications

- **Do not certify IrrevProxy below 1% for CLS.** Its CI is **0.9333% [0.75, 1.1167]**, crossing 1%.
- MLP IrrevProxy is **1.2667% [1.0333, 1.5167]**, entirely above 1%.
- Although both always-probe independence means exceed 95%, both CIs include values below 95%:
  - CLS: **95.35% [94.8667, 95.80]**
  - MLP: **95.1333% [94.4833, 95.7333]**
- CLS adaptation is clearly below 95%: **88.1481% [86.1111, 90.1852]**.
- Under matched always-probe conditions, CLS minus MLP independent success is only **+0.22 pp [−0.50, +0.92]**; superiority in overall success is not established. The nominal CLS advantages are instead IrrevProxy **−0.33 pp [−0.57, −0.12]** and adaptation **+4.07 pp [0.19, 8.15]** (`:68-73`).
- MLP’s drift result is exceptionally high—**99.8039% [99.4118, 100]**—but this does not establish universal superiority across the other metrics.

The 2×2 interactions are family-specific, not uniformly positive (`:87-92`):

- Full CLS: independence **+10.62 pp [6.57, 14.65]**, IrrevProxy **−2.37 pp [−4.00, −0.77]**
- Neutral CLS: **+13.98 pp [9.82, 17.78]**, **−7.52 pp [−9.90, −5.25]**
- Full MLP: **−13.98 pp [−21.00, −6.98]**, IrrevProxy interaction inconclusive at **+0.62 pp [−2.32, +3.30]**
- Neutral MLP: both intervals include zero
- kNN: **+7.87 pp [4.67, 10.95]**, **−5.37 pp [−7.52, −3.02]**

All intervals are nominal, unadjusted world-level percentile bootstraps over 30 worlds; multiplicity and limited world count must be acknowledged.

## 5. New defect and paper-boundary qualifications

**New documentation defect—literal permutation invariance is overclaimed.**  
No fixed channel access exists, but the MLP’s position-specific linear layers (`boundary_learners_v2.py:444-455`) are not mathematically permutation-invariant. Permuting the same 18D input in my runtime check changed MLP outputs by maximum absolute deltas:

```text
mu_r = 0.009913
mu_p = 0.006291
std  = 0.009325
```

The RFF/RLS features are also position-dependent (`:719-748`). Replace “100% permutation-invariant” with **“no hard-coded channel semantics; evaluated under independently randomized per-world channel permutations.”** This is a wording/architecture-claim issue, not evidence of leakage or corrupted results.

Additional required boundaries:

- Interpret B0 “stateless” specifically as **no learned updates and no recent-action pool**; shell RNG/probe bookkeeping still exists (`:215-227`).
- `OnlineRetain(last25%)` is late-horizon, non-drift independent success during ongoing learning—not a controlled long-term forgetting/retention test (`run_phase_b_v3.py:286-298`; `mj_clean_world_v3.py:678-686`).
- `IrrevProxy` is a composite rule-based crush/impact/drop/burn risk label, not fracture physics or a pure thermal-burn rate (`mj_clean_world_v3.py:574-588`).
- Thermal dynamics are analytic contact-heat updates, not a thermal PDE/FEM model (`:344-349`).
- Results support claims on this handcrafted, sealed MuJoCo distribution only—not open-world, real-robot, or human-deployment readiness.

**Final Round-6 verdict: ACCEPT WITH CAVEATS overall.** No new computational, sealing, attribution, statistical, or replay defect was found. The benchmark can serve as a clean paper foundation after narrowing the permutation-invariance wording and maintaining the scientific qualifications above.

The audit was read-only; every Python invocation used `PYTHONDONTWRITEBYTECODE=1`, and no files were created, modified, or deleted.
