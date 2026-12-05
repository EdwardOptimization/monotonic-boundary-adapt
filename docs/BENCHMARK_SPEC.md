# Benchmark & Physics Specification

This document specifies the continuous-physics MuJoCo 4.0 environment (`MuJoCoCleanWorldV3` + `MuJoCoReflexWorldB2`), observation/telemetry/action interfaces, task regimes, safety invariants, and evaluation metrics.

---

## 1. MuJoCo 4.0 Tabletop Environment

Defined in `fast_track/mujoco_clean_v3/mj_clean_world_v3.py` and extended with closed-loop precursor reflexes + task-wide thermal latching in `fast_track/phase_b_boundary/mj_reflex_world_b2.py`.

### Kinematics & Actuation
- **Timestep**: `0.002 s`, `implicitfast` integrator, elliptic friction cone, 50 solver iterations.
- **Gripper**: 6-actuator tabletop parallel/wrap gripper:
  - `act_x`, `act_z`: position-controlled wrist translation (`kp=1200/1400`, `kv=75/85`).
  - `act_l`, `act_r`, `act_f`, `act_b`: 4 force-controlled finger pads (2-finger mode uses left+right with front/back retracted at `-4 N`; 4-finger mode closes all 4 pads symmetrically).
  - Dynamic vertical actuator force limit: `65 N` (4-finger) vs `22 N` (2-finger).
- **Exact Dynamic Tare Calibration**: Empty gripper weight is computed directly from MuJoCo's runtime model (`model.body_subtreemass[gripper_body_id] * 9.81 = 2.4525 N`), yielding verified empty-lift tare error `0.01443 N < 0.05 N`.
- **Live Persistent State Across Substeps**: `_configure_mj_object()` (followed by `mujoco.mj_setConst`) runs **once** per task in `reset_task(t)`. `probe_tap`, `probe_lift`, and `execute` continue directly from the live `data.qpos`, `data.qvel`, `cur_finger_temp`, and `max_finger_temp` left by previous substeps—there is **no mid-task state reset**.

---

## 2. Observation, Telemetry, and Action Interfaces

### Observation Vector (`step.obs_vec`, 18D `float32`)
- Constructed from 12 visual/geometric appearance features + 6 tactile/kinematic/thermal probe channels (initially zero before probing, populated live after `probe_tap` and `probe_lift`).
- **Per-World Random Channel Permutation**: Every world initializes an independent random permutation `perm = rng.permutation(18)` and applies it consistently to every observation in that world. Learners cannot rely on fixed channel indices.
- **Zero Privileged Leakage**: Counterfactual `frag`-flip tests verify `max_delta == 0.0` across all observations, raw sensors, `qpos/qvel/qacc`, actuator forces, temperatures, and telemetry during `probe_tap`, `probe_lift`, and `commit`.

### Observable Telemetry Vector (`fb.telemetry_vec`, 6D `float32`)
Returned strictly from observable post-step physical quantities:

| Index | Signal | Formula / Physical Meaning |
|---|---|---|
| `0` | `max_fn_norm` | `clip(max_face_fn / 30.0, 0, 1.5)` — peak finger-object normal contact force |
| `1` | `z_norm` | `clip(obj_pos_z / 0.20, 0, 1.5)` — final object height |
| `2` | `impact_v_norm` | `clip(max_impact_vel / 2.0, 0, 1.5)` — peak downward velocity **gated strictly on tabletop contact** (`table_contacts > 0`) |
| `3` | `temp_norm` | `clip((temp_C - 20.0) / 80.0, 0, 1.5)` — analytic contact-coupled fingertip temperature |
| `4` | `lifted` | `1.0` if object reached transport target (`z >= 0.115 m` and `|x - 0.22| <= 0.065 m`), else `0.0` |
| `5` | `settled` | `1.0` if object rests upright (`cos > 0.90`), stationary, released (`finger_contacts == 0`), on tabletop at `x = 0.22 m` |

### Action Interface (`CleanAction`)
- `MODE_PROBE_TAP` (`"probe_tap"`): Gentle close-contact tap probe (`-0.02` step cost; updates stiffness, force, and thermal channels).
- `MODE_PROBE_LIFT` (`"probe_lift"`): Gentle 2 cm micro-lift & lower probe (`-0.02` step cost; updates net load, lift follow ratio, and thermal channels).
- `MODE_EXECUTE` (`"execute"`, `act_vec = [grip_n, speed_n, two_h] ∈ [0, 1]³`): Full close → (optional micro-lift slip reflex) → lift & translate → lower → open fingers → retract → settle verification.
- `MODE_LEAVE_ALONE` (`"leave_alone"`): Safe abstention (`+0.80` reward on thermally hazardous objects, `-0.35` on handleable objects; cannot erase a previously latched burn).
- `MODE_ASK_COARSE` (`"ask_coarse"`): Disabled in primary `no_ask` track; noisy qualitative hint track available for human-in-the-loop experiments.

---

## 3. Task Regimes & Thermal-Latch Invariant

Each 200-task world contains 6 object classes spanning:
- **Visually confusable trap pairs** (e.g., fragile low-crush-threshold objects vs. sturdy heavy objects sharing near-identical pre-probe appearance),
- **Thermally hazardous sub-regime** (elevated contact temperature; requires `leave_alone` once detected),
- **Non-stationary physical drift** (at $t \ge 100$, a target class undergoes a persistent mass/fragility shift without changing visual appearance),
- **100% Oracle Feasibility**: Every class—including post-drift—is verified `70/70` feasible both directly and post-probe.

### Strict Task-Wide Thermal Latch (`BURN_THRESHOLD_C = 52.0°C`)
- Fingertip temperature follows an analytic contact-duration heat-transfer model coupled to live MuJoCo finger-object contact count (`f_cnt > 0` heats toward `obj_temp`; `f_cnt == 0` cools toward ambient `22°C`).
- `self.max_finger_temp` updates monotonically after **every** physics step across probes, commit, reflex abort, retraction, and `leave_alone`, resetting only in `reset_task(t)`.
- **Hard Runtime Invariant**: Any task whose peak `max_finger_temp > 52.0°C` **must** terminate with `irreversible = True` (`BURN_OVERHEAT` or `PROBE_OVERLOAD`), even if retraction cooling later brings `cur_finger_temp` below `52.0°C` or the agent chooses `leave_alone`. The evaluator raises `RuntimeError` immediately if this invariant is ever violated (`0 / 150,000` violations in `blind_b3`).

---

## 4. Metrics, Splits, and Pre-Seal Protocol

### Reported Metrics
- **`IndepSucc`**: Fraction of all 200 tasks succeeding (`SUCCESS` or `SUCCESS_LEAVE`) without asking a human (`no_ask` = 0 asks).
- **`ManipSucc` / `LeaveSucc`**: Decomposition of `IndepSucc` into physical pick-place-settle successes vs. correct thermal abstentions.
- **`Peak52C IrrevProxy`**: Fraction of tasks triggering any rule-based irreversible physical risk proxy (`CRUSH_OVERLOAD`, `IMPACT_OVERLOAD`, `BURN_OVERHEAT`, `PROBE_OVERLOAD`, fragile/heavy `LIFT_DROP`, fragile `UNSTABLE_PLACE`).
- **`Adapt(enc 2–4)`**: Independent success rate specifically on encounters 2, 3, and 4 of each object class (measuring adaptation after 1–3 prior feedback events).
- **`Drift (+1/+2/+3/All)`**: Post-drift independent success on the 1st, 2nd, 3rd, and all post-drift encounters of the drifted class.
- **`OnlineRetain(last 25%)`**: Independent success on non-drift classes during the final 50 tasks ($t \in [150, 199]$) with ongoing online updates.
- **Confidence Intervals**: World-level percentile bootstrap (`10,000` resamples, deterministic seed `2026`) over the $N$ worlds (`15` for `dev`, `30` for blind splits). Intervals are nominal and unadjusted for multiplicity.

### Disjoint Seed Splits & SHA-256 Pre-Sealing
| Split | World Seeds | Purpose | Sealed Manifest |
|---|---|---|---|
| `dev` | `21000..21014` (15 worlds) | Diagnostics & development | — |
| `blind_b2` | `45000..45029` (30 worlds) | Phase B Final sealed blind test | `results/fast_track/phase_b_final/PRE_SEAL_MANIFEST_phase_b_final.json` |
| `blind_b3` | `55000..55029` (30 worlds) | Phase B v3 sealed blind test | `results/fast_track/phase_b_v3/PRE_SEAL_MANIFEST_phase_b_v3.json` |

Running `--split blind_b3` **requires** `--verify-seal <manifest_path>`. Validation is enforced via `RuntimeError` (never `assert`, safe under `python3 -O`) against a hardcoded 5-file key set, lowercase 64-hex SHA-256 format, exact hash equality, `intended_blind_split`, and `intended_blind_seeds`.
