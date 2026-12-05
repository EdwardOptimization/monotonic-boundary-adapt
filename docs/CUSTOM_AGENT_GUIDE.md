# Custom Agent & Sealed Evaluation Guide

This guide shows how to plug your own online learning engine into the shared `CleanShellB2` evaluation harness, benchmark it fairly on `dev`, and run a pre-sealed blind evaluation with bit-exact determinism.

---

## 1. Implementing a Custom Engine (`BaseB1Engine`)

Every learner wrapped by `CleanShellB2` implements 3 required methods (plus 2 optional probe lifecycle hooks) defined in `fast_track/phase_b_v3/boundary_learners_v2.py`:

```python
from typing import Optional, Tuple
import numpy as np
from boundary_learners_v2 import (
    BaseB1Engine,
    CleanShellB2,
    parse_directional_telemetry,
    score_candidates_from_bounds,
)


class MyCustomBoundaryEngine(BaseB1Engine):
    name = "MyCustomBoundaryEngine"
    use_gentle_prior = True  # Set False for neutral scorer + neutral [0.5, 0.5, 0.5] tie-break

    def reset_world(self, seed: int) -> None:
        """Reset all per-world learned state (called once per world)."""
        self.rng = np.random.default_rng(seed)
        self.memory = []

    def on_task_start(self, obs_vec: np.ndarray, step_idx: int) -> None:
        """Optional: called once at substep == 0 before any physical probes."""
        pass

    def on_probe(self, pre_obs: np.ndarray, post_obs: np.ndarray, probe_mode: str, step_idx: int) -> None:
        """Optional: called after each non-terminal probe_tap or probe_lift."""
        pass

    def predict(
        self, obs_vec: np.ndarray, cands: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """
        Return `(mu_r, mu_p, std, leave_r, leave_std)` over candidate matrix `cands` (shape `(N, 3)`).
        Round outputs to 6 decimals (`1e-6`) to align cleanly with `_tiebreak_argmax`.
        """
        # Example: call the shared geometric feasibility scorer with your predicted bounds
        mu_r, mu_p, std = score_candidates_from_bounds(
            cands,
            g_low_1h=0.0,
            g_low_2h=0.0,
            g_high=1.0,
            s_high=1.0,
            thermal_risk=0.0,
            bound_std=0.85,
            use_gentle_prior=self.use_gentle_prior,
        )
        return mu_r, mu_p, std, 0.0, 1.0

    def update(
        self,
        obs_vec: np.ndarray,
        act_vec: Optional[np.ndarray],
        reward: float,
        pain: float,
        telemetry_vec: np.ndarray,
        is_leave: bool,
        step_idx: int,
    ) -> None:
        """Online update after each terminal commit (`execute` or `leave_alone`)."""
        if is_leave:
            # Update leave value estimate from `(obs_vec, reward)`
            return
        assert act_vec is not None
        # Optional: parse universal observable directional signals (no hidden truth!)
        info = parse_directional_telemetry(act_vec, reward, pain, telemetry_vec)
        self.memory.append((obs_vec.copy(), info))
```

### Rules for Fair Comparison
1. **Zero privileged reads**: Use ONLY `obs_vec`, `act_vec`, `reward`, `pain`, `telemetry_vec`, and `step_idx`. Never inspect `world.tasks`, `world.task_tags()`, `failure_type`, `frag`, `mass`, `mu`, or `is_hot`.
2. **No hard-coded 18D channel semantics**: `obs_vec` is independently randomly permuted in every world.
3. **Matched shell & probing**: Wrap your engine in the exact same `CleanShellB2`:
   - `always_probe=False` for epistemic-triggered probing,
   - `always_probe=True` for the matched `2.00 probes/task` Active Tactile Pre-Check track.

---

## 2. Running a Standalone Quick Eval on `dev` (`21000..21014`)

```python
import sys
sys.path.insert(0, "fast_track/mujoco_clean_v3")
sys.path.insert(0, "fast_track/phase_b_boundary")
sys.path.insert(0, "fast_track/phase_b_v3")

from mj_clean_world_v3 import V3_DEV_SEEDS, CleanStep
from mj_reflex_world_b2 import MuJoCoReflexWorldB2
from boundary_learners_v2 import CleanShellB2

shell = CleanShellB2(MyCustomBoundaryEngine(), ask_mode="no_ask", always_probe=True)

succ = irrev = total = 0
for s in V3_DEV_SEEDS:
    w = MuJoCoReflexWorldB2(seed=s, n_tasks=200, ask_mode="no_ask", reflex_enabled=True)
    shell.reset_world(s)
    for t in range(200):
        st = w.reset_task(t)
        for _ in range(5):
            act = shell.select_action(st)
            fb = w.step(act)
            shell.observe(st, act, fb)
            if fb.done:
                break
            st = CleanStep(t, fb.next_obs_vec, st.substep + 1, st.substep + 1 < 3, w.has_asked, fb.coarse_hint)
        total += 1
        succ += int(fb.task_success)
        irrev += int(fb.irreversible)

print(f"DEV (15 worlds): IndepSucc={100*succ/total:.2f}%, Peak52C IrrevProxy={100*irrev/total:.2f}%")
```

---

## 3. Pre-Sealing & Running New Untouched Blind Splits

Never tune hyperparameters on `blind_b2` (`45000..45029`) or `blind_b3` (`55000..55029`). To run a clean pre-sealed evaluation of new methods:

1. **Preserve historical seals**: Do **not** edit the sealed files in `fast_track/phase_b_v3/` or `fast_track/phase_b_boundary/` if you want `PRE_SEAL_MANIFEST_phase_b_v3.json` and `PRE_SEAL_MANIFEST_phase_b_final.json` to stay 5/5 verifiable. Create a new versioned runner/module (e.g., `fast_track/phase_b_v4/`) importing the unmodified physics worlds.
2. **Pick a brand-new disjoint seed range** (e.g., `65000..65029`, 30 worlds).
3. **Pre-seal BEFORE touching the blind seeds**:
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python3 -O fast_track/phase_b_v3/run_phase_b_v3.py \
     --seal-only --out-dir results/fast_track/phase_b_v3
   ```
4. **Run strictly verified blind evaluation under `python3 -O`**:
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python3 -O fast_track/phase_b_v3/run_phase_b_v3.py \
     --split blind_b3 \
     --verify-seal results/fast_track/phase_b_v3/PRE_SEAL_MANIFEST_phase_b_v3.json \
     --workers 6 \
     --out-dir results/fast_track/phase_b_v3
   ```

---

## 4. Determinism & Auditability Checklist

To reproduce our bit-exact deterministic replay guarantee across machines/processes:
- Set `torch.set_num_threads(1)` and `torch.use_deterministic_algorithms(True)` inside every worker process.
- Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before importing PyTorch.
- Always use `multiprocessing.get_context("spawn")` (never `fork`) with `ProcessPoolExecutor` to avoid PyTorch autograd fork errors and thread-state leaks.
- Keep separate `cand_rng` and `fallback_rng` streams inside the shell so fallback exploration draws never perturb candidate pools.
- Round predicted scores to 6 decimals (`1e-6`) to avoid floating-point `1e-9` tie-breaking noise.
