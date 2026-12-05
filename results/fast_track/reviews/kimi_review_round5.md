# Round-5 verdict

**No REJECT-level defect found.** Defects **#1 and #3 are resolved**. Defect **#2 is resolved for engine/scorer-level attribution**, but the control names overstate their scope slightly.

| Audit dimension | Verdict |
|---|---|
| **(a) Physical & thermal-latch integrity within this simulator** | **ACCEPT** |
| **(b) Attribution rigor, pre-seal verification, reproducibility & statistics** | **ACCEPT WITH CAVEATS** |
| **(c) `blind_b2` as a clean benchmark and paper foundation** | **ACCEPT WITH CAVEATS** |

## 1. Thermal latch and probe reflex — PASS

- The peak is reset per task and updated monotonically after every thermal update in `fast_track/phase_b_boundary/mj_reflex_world_b2.py:66-73`.
- Both probes use the latched peak and unified `52.0°C` threshold: `mj_reflex_world_b2.py:75-111` and `mj_reflex_world_b2.py:113-171`.
- Commit, thermal/slip aborts, safe retraction, and final classification all use `_check_latched_overload()`: `mj_reflex_world_b2.py:189-230`, `mj_reflex_world_b2.py:232-273`, and `mj_reflex_world_b2.py:334-346`.
- `LEAVE_ALONE` cannot erase a previous burn: `mj_reflex_world_b2.py:348-366`.

Independent runtime results:

- **Original Round-4 case, world 35001/task 17**:
  - Direct commit: `REFLEX_ABORT_THERMAL`, non-irreversible, peak `34.58°C`.
  - Tap → lift → commit: probe peak `35.128°C`; final current/max temperature `34.533/35.128°C`; safe thermal abort.
  - All 147 instrumented thermal updates preserved `max_finger_temp >= previous_max` and `max_finger_temp >= cur_finger_temp`.
- **Forced `max_finger_temp=52.05°C`**:
  - Reflex ON: retraction cooled current temperature to `51.173°C`, peak remained `52.05°C`, outcome `BURN_OVERHEAT`, irreversible.
  - Reflex OFF: peak rose to `78.700°C`; retraction cooling did not erase the burn.
  - With current temperature forced to `51.0°C`, `LEAVE_ALONE` still returned irreversible `BURN_OVERHEAT` under both ON and OFF.
  - Forced overheating was also caught by both probe types under both reflex settings.
- **Blind evidence**: all **18/18 engine-condition records** report zero latch violations across **108,000 tasks**. The runtime check is at `fast_track/phase_b_boundary/run_phase_b_full.py:200-203`; the zero-violation claim is reported at `results/fast_track/phase_b_final/PHASE_B_FINAL_REPORT_blind_b2.md:20`.
- **Counterfactual `frag` flip**: across 32 tasks and 96 probe/commit steps, maximum delta was exactly **`0.0`** for observations, telemetry, raw sensors, `qpos`, `qvel`, `qacc`, controls, actuator forces, and current/peak temperatures. Outcome labels could differ, as intended for post-step fragility classification.

## 2. Attribution and interactions — PASS WITH SCOPE CAVEATS

### Controls

- `B0`’s engine `update()` is genuinely a no-op: `fast_track/phase_b_boundary/boundary_learners.py:378-395`. After 20 forced updates, its engine state and predictions were unchanged.
- The no-gentle branch replaces the structured target with midpoint grip/speed and removes the continuous four-finger distance penalty: `boundary_learners.py:338-355`. MLP and CLS correctly propagate the flag at `boundary_learners.py:424-431` and `boundary_learners.py:748-754`.
- Runtime checks confirmed identical 1H/2H predictions under symmetric bounds for the neutral scorer, while gentle and neutral scorers differed.

**Caveat 1 — B0 is not literally memoryless end-to-end.**  
The shared shell stores successful actions and adds them to later candidate pools at `boundary_learners.py:203-207` and `boundary_learners.py:281-285`. In a focused check, one stored success changed B0’s action from `[0.20, 0.00, 1]` to `[0.19, 0.08, 1]`. Thus B0 isolates **zero engine/boundary updates**, not zero adaptation anywhere in the complete controller. Since this memory is shared across engines, it does not invalidate the differential engine-attribution comparison, but “Pure update gain” should be read accordingly.

**Caveat 2 — “NoGentlePrior” means no gentle prior in the boundary scorer.**  
The common tie-break still prefers `[0.20, 0.08, 1]` on ties at `boundary_learners.py:148-161`. It is shared uniformly, so the factorial comparison remains controlled, but the name should not be interpreted as removing every gentle bias.

### Tie-break documentation

Behavior is correct: 6-decimal rounding and the `1e-6` tie band are implemented at `boundary_learners.py:141-156` and `boundary_learners.py:371`; a `1e-9` perturbation did not defeat gentle tie-breaking, while a `2e-6` advantage did.

However, documentation is **not uniform**: the header still says “8-decimal” at `boundary_learners.py:9-10`. This is stale documentation, not a numerical defect.

### Independent statistical recomputation

From the stored per-world arrays, I reproduced exactly:

- **126/126** world-level CIs, plus all 18 `total_succ` aliases; maximum absolute error **`0.0`**.
- **56/56** paired-comparison statistics.
- **36/36** B2 ON–OFF statistics.
- **10/10** factorial interaction statistics.
- All 28 statistical lines in JSON matched the blind report verbatim.

The interaction formula is correctly implemented at `run_phase_b_full.py:96-105`. The substantive conclusion is supported at `PHASE_B_FINAL_REPORT_blind_b2.md:90-94`:

- CLS full: **+9.18pp [+4.30, +13.73]** success interaction.
- kNN full: **+4.75pp [+2.17, +7.12]**.
- MLP full: **−4.18pp [−14.67, +5.97]** and no-prior MLP **−0.98pp [−11.22, +8.72]**: consistent with additive success, not positive synergy.
- MLP irreversibility interactions are significantly negative: **−9.87pp** and **−11.67pp**.

The attribution results also honestly show that no-prior CLS does **not** beat scalar CLS on independent success: **−1.43pp [−5.67, +3.48]**, whereas full CLS beats B0 by **+29.02pp** and no-prior CLS by **+13.22pp** (`PHASE_B_FINAL_REPORT_blind_b2.md:66-72`). The evidence therefore supports a **prior-plus-update package**, not directional learning alone as a universal improvement.

## 3. Seal, hashes, and replay — PASS

- All five complete 64-hex SHA-256 values agree across disk, manifest, blind JSON, and both reports: `PRE_SEAL_MANIFEST_phase_b_final.json:52-57`, `phase_b_final_blind_b2.json:35-40`, `PHASE_B_FINAL_REPORT_dev.md:9-14`, and `PHASE_B_FINAL_REPORT_blind_b2.md:9-14`.
- Exact key-set, lowercase 64-hex, split, seeds, and hash equality are enforced with `RuntimeError` at `run_phase_b_full.py:121-143`; blind runs require the seal at `run_phase_b_full.py:334-339`.
- Under **`python3 -O`**, valid input passed, while empty dictionaries, partial/extra keys, wrong split, wrong seeds, malformed/uppercase hex, tampered hashes, non-dict hashes, and missing manifest all raised **`RuntimeError`**.
- Seed **45000** replayed exactly for **all 9 engines × both reflex conditions**: every stored per-world metric matched with zero difference. A repeated full CLS ON run also matched exactly.

## 4. Paper-readiness limits

**ACCEPT WITH CAVEATS** remains necessary because:

- CLS `IrrevProxy = 0.90% [0.65, 1.17]`; the upper CI crosses 1.0%.
- CLS `Adapt(enc 2–4) = 84.44%`, below 95%.
- Both appear at `PHASE_B_FINAL_REPORT_blind_b2.md:62`.
- Thermal sensing is analytic, and irreversibility is a rule-based overload proxy rather than simulated fracture: `PHASE_B_FINAL_REPORT_blind_b2.md:21` and `fast_track/mujoco_clean_v3/mj_clean_world_v3.py:344-349`.
- Intervals are nominal, unadjusted world-level percentile bootstraps: `PHASE_B_FINAL_REPORT_blind_b2.md:23`.

The evidence is suitable for an **honest simulator-benchmark paper with family-specific claims**. It does **not** justify a universal 2×2 synergy law, guaranteed sub-1% irreversibility, 95% adaptation, or real-world thermal/fracture safety. No repository files were modified.
