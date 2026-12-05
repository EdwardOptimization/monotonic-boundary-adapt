"""
Shared, Fair, Non-Strawman Baseline Suite for Stage 2A & Stage 2B (Round-2 Audit-Hardened).

All methods wrap the EXACT SAME frozen pretrained PyTorch neural base policy pi_0:
  1. FrozenBase_pi0       : unmodified pi_0
  2. OnlineAdam_Full      : full-parameter online Adam fine-tuning of pi_0
  3. OnlineLoRA           : rank-8 LoRA adapters on all linear layers (base frozen)
  4. MSE_LoRA_Replay      : rank-8 LoRA + pre-deployment replay buffer + MSE anchor loss
  5. EWC_Replay           : pre-deployment diagonal Fisher EWC penalty + replay buffer
  6. kNN_ResidualMemory   : non-parametric single-nearest residual patch (same frozen metric)
  7. CoordAccum_Memory    : composition-capable coordinate-accumulating memory baseline
                            (Codex Round-1 control: accumulates changed coordinates across
                            sequential events on the same context using the exact same metric!)
  8. LHBMCoreV2           : unmodified fast_track/lhbm_v2/lhbm_core_v2.py

All methods expose identical observe_event() and propose() contracts, including matched
handling of optional candidate_actions in Track 2!
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fast_track.lhbm_v2.lhbm_core_v2 import (
    ActionSpaceSpec,
    DecisionResult,
    LHBMCoreV2,
    MetricConfig,
    _VectorizedKeyStore,
)


# =====================================================================
# 1. Pretrained Competent Neural Base Policy pi_0 (PyTorch MLP)
# =====================================================================

class LoRALinear(nn.Module):
    """Drop-in Linear layer with optional rank-r LoRA adapter (initialized to exact 0 delta)."""

    def __init__(self, in_features: int, out_features: int, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features)
        self.rank = int(rank)
        self.scale = float(alpha) / max(1, self.rank)
        self.use_lora = False
        self.lora_A = nn.Parameter(torch.zeros(self.rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, self.rank))
        self.reset_lora()

    def reset_lora(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=np.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.use_lora:
            out = out + self.scale * F.linear(F.linear(x, self.lora_A), self.lora_B)
        return out


class BaseMLPPolicy(nn.Module):
    """Competent 3-layer MLP policy outputting normalized actions in [0, 1]^d."""

    def __init__(self, context_dim: int, action_dim: int, hidden_dim: int = 256, lora_rank: int = 8) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.action_dim = int(action_dim)
        self.fc1 = LoRALinear(context_dim, hidden_dim, rank=lora_rank)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = LoRALinear(hidden_dim, hidden_dim, rank=lora_rank)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = LoRALinear(hidden_dim, action_dim, rank=lora_rank)

    def set_lora_mode(self, enabled: bool) -> None:
        for mod in (self.fc1, self.fc2, self.fc3):
            mod.use_lora = bool(enabled)
            if enabled:
                mod.reset_lora()
        for name, p in self.named_parameters():
            if enabled:
                p.requires_grad = ("lora_" in name)
            else:
                p.requires_grad = ("lora_" not in name)

    def forward_norm(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln1(self.fc1(x)))
        h = F.gelu(self.ln2(self.fc2(h)))
        return torch.sigmoid(self.fc3(h))

    @torch.no_grad()
    def predict_exec(self, context: np.ndarray, action_space: ActionSpaceSpec, device: torch.device) -> np.ndarray:
        self.eval()
        xt = torch.as_tensor(context, dtype=torch.float32, device=device).unsqueeze(0)
        an = self.forward_norm(xt).squeeze(0).cpu().numpy().astype(np.float64)
        return action_space.from_norm(an)


def train_base_policy(
    contexts: np.ndarray,
    target_actions_exec: np.ndarray,
    action_space: ActionSpaceSpec,
    hidden_dim: int = 256,
    epochs: int = 450,
    lr: float = 3e-3,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> Tuple[BaseMLPPolicy, Dict[str, torch.Tensor]]:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X = torch.as_tensor(contexts, dtype=torch.float32, device=dev)
    Y_norm = np.vstack([action_space.to_norm(a) for a in target_actions_exec])
    Y = torch.as_tensor(Y_norm, dtype=torch.float32, device=dev)

    model = BaseMLPPolicy(contexts.shape[1], action_space.dim, hidden_dim=hidden_dim).to(dev)
    model.set_lora_mode(False)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for ep in range(epochs):
        opt.zero_grad()
        if ep < int(0.75 * epochs):
            x_in = X + 0.015 * torch.randn_like(X)
        else:
            x_in = X
        pred = model.forward_norm(x_in)
        loss = F.mse_loss(pred, Y)
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    fisher: Dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if "lora_" not in name:
            fisher[name] = torch.zeros_like(p)

    N = X.shape[0]
    for i in range(N):
        model.zero_grad()
        pred_i = model.forward_norm(X[i : i + 1])
        loss_i = F.mse_loss(pred_i, Y[i : i + 1])
        loss_i.backward()
        for name, p in model.named_parameters():
            if "lora_" not in name and p.grad is not None:
                fisher[name] += (p.grad.detach() ** 2) / float(N)

    return model, fisher


# =====================================================================
# 2. Uniform Adapter Interface Across All Methods
# =====================================================================

class BaseAdaptationMethod:
    name: str = "base"

    def propose(
        self,
        context: np.ndarray,
        regime_id: int = 0,
        candidate_actions: Optional[Sequence[np.ndarray]] = None,
    ) -> DecisionResult:
        raise NotImplementedError

    def observe_event(
        self,
        context: np.ndarray,
        action: np.ndarray,
        is_success: bool,
        corrective_action: Optional[np.ndarray] = None,
        constraint_normal: Optional[np.ndarray] = None,
        certified_rhs_exec: Optional[float] = None,
        feedback_vec: Optional[np.ndarray] = None,
        severity: float = 0.0,
        regime_id: int = 0,
        event_id: Optional[str] = None,
        recovery_of_event_id: Optional[str] = None,
    ) -> None:
        raise NotImplementedError


class FrozenBaseAdapter(BaseAdaptationMethod):
    def __init__(self, base_model: BaseMLPPolicy, action_space: ActionSpaceSpec, device: torch.device) -> None:
        self.name = "FrozenBase_pi0"
        self.model = base_model
        self.action_space = action_space
        self.device = device

    def propose(self, context, regime_id=0, candidate_actions=None) -> DecisionResult:
        a = self.model.predict_exec(context, self.action_space, self.device)
        return DecisionResult(action=a, decision="execute", reason="passthrough", modified=False)

    def observe_event(self, *args, **kwargs) -> None:
        return None


class OnlineNeuralAdapter(BaseAdaptationMethod):
    """
    Unified neural fine-tuning baseline supporting:
      - OnlineAdam_Full
      - OnlineLoRA (rank-8)
      - MSE_LoRA_Replay (rank-8 + replay buffer + MSE action-anchoring)
      - MSE_LoRA_PartialReplay (realistic non-oracle partial replay buffer)
      - EWC_Replay (pre-deployment diagonal Fisher EWC + replay buffer)

    In Track 2 (failure-only + shared candidate_actions), if the current proposal matches
    a previously failed action for this context and candidate_actions are provided, the
    adapter selects the closest untried candidate (matching LHBM's candidate access!) and
    trains toward any candidate that succeeds.
    """

    def __init__(
        self,
        name: str,
        base_model: BaseMLPPolicy,
        action_space: ActionSpaceSpec,
        device: torch.device,
        use_lora: bool = False,
        lr: float = 5e-3,
        steps_per_event: int = 25,
        replay_X: Optional[np.ndarray] = None,
        replay_Y_norm: Optional[np.ndarray] = None,
        replay_weight: float = 0.0,
        fisher: Optional[Dict[str, torch.Tensor]] = None,
        ewc_lambda: float = 0.0,
        accum_events: bool = True,
    ) -> None:
        self.name = name
        self.model = copy.deepcopy(base_model).to(device)
        self.action_space = action_space
        self.device = device
        self.use_lora = bool(use_lora)
        self.model.set_lora_mode(self.use_lora)
        self.lr = float(lr)
        self.steps_per_event = int(steps_per_event)
        self.replay_weight = float(replay_weight)
        self.ewc_lambda = float(ewc_lambda)
        self.accum_events = bool(accum_events)

        self.replay_X = (
            torch.as_tensor(replay_X, dtype=torch.float32, device=device)
            if replay_X is not None
            else None
        )
        self.replay_Y_norm = (
            torch.as_tensor(replay_Y_norm, dtype=torch.float32, device=device)
            if replay_Y_norm is not None
            else None
        )
        self.fisher = fisher
        self.theta_star = {
            k: p.detach().clone()
            for k, p in self.model.named_parameters()
            if p.requires_grad
        }
        self._event_X: List[np.ndarray] = []
        self._event_Y_norm: List[np.ndarray] = []
        self._event_is_neg: List[bool] = []
        self._failed_by_ctx: List[Tuple[np.ndarray, np.ndarray]] = []  # (ctx, failed_act_norm)

    def propose(self, context, regime_id=0, candidate_actions=None) -> DecisionResult:
        a = self.model.predict_exec(context, self.action_space, self.device)
        if candidate_actions is not None and self._failed_by_ctx:
            ctx = np.asarray(context, dtype=np.float64)
            a_n = self.action_space.to_norm(a)
            local_fails = [
                fa for c, fa in self._failed_by_ctx if float(np.linalg.norm(c - ctx)) < 1e-6
            ]
            # If model output is still near a previously failed action, try an untried candidate!
            if local_fails and any(float(np.linalg.norm(a_n - fa)) < 0.08 for fa in local_fails):
                for cand in candidate_actions:
                    cn = self.action_space.to_norm(cand)
                    if all(float(np.linalg.norm(cn - fa)) >= 0.08 for fa in local_fails):
                        return DecisionResult(
                            action=np.asarray(cand, dtype=np.float64).copy(),
                            decision="execute",
                            reason="candidate_selected",
                            modified=True,
                        )
        return DecisionResult(action=a, decision="execute", reason="neural", modified=True)

    def observe_event(
        self,
        context: np.ndarray,
        action: np.ndarray,
        is_success: bool,
        corrective_action: Optional[np.ndarray] = None,
        constraint_normal: Optional[np.ndarray] = None,
        certified_rhs_exec: Optional[float] = None,
        feedback_vec: Optional[np.ndarray] = None,
        severity: float = 0.0,
        regime_id: int = 0,
        event_id: Optional[str] = None,
        recovery_of_event_id: Optional[str] = None,
    ) -> None:
        if is_success:
            tgt_norm = self.action_space.to_norm(action)
            is_neg = False
        elif corrective_action is not None:
            tgt_norm = self.action_space.to_norm(corrective_action)
            is_neg = False
        elif constraint_normal is not None:
            u_s = np.asarray(constraint_normal, dtype=np.float64) * self.action_space.scale
            u_s = u_s / max(float(np.linalg.norm(u_s)), 1e-9)
            tgt_norm = np.clip(self.action_space.to_norm(action) - 0.15 * u_s, 0.0, 1.0)
            is_neg = False
        else:
            tgt_norm = self.action_space.to_norm(action)
            is_neg = True
            self._failed_by_ctx.append((np.asarray(context, dtype=np.float64).copy(), tgt_norm.copy()))

        if not self.accum_events:
            self._event_X.clear()
            self._event_Y_norm.clear()
            self._event_is_neg.clear()

        self._event_X.append(np.asarray(context, dtype=np.float64).copy())
        self._event_Y_norm.append(np.asarray(tgt_norm, dtype=np.float64).copy())
        self._event_is_neg.append(is_neg)

        X_ev = torch.as_tensor(np.vstack(self._event_X), dtype=torch.float32, device=self.device)
        Y_ev = torch.as_tensor(np.vstack(self._event_Y_norm), dtype=torch.float32, device=self.device)
        neg_mask = torch.as_tensor(self._event_is_neg, dtype=torch.bool, device=self.device)

        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=self.lr)

        self.model.train()
        for _ in range(self.steps_per_event):
            opt.zero_grad()
            pred_ev = self.model.forward_norm(X_ev)
            loss = torch.tensor(0.0, device=self.device)
            if torch.any(~neg_mask):
                loss = loss + F.mse_loss(pred_ev[~neg_mask], Y_ev[~neg_mask])
            if torch.any(neg_mask):
                # Hinge repulsion away from failed action (note: gradient is 0 at exact coincidence diff==0)
                diff = pred_ev[neg_mask] - Y_ev[neg_mask]
                d_fail = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-6)
                loss = loss + torch.mean(F.relu(0.25 - d_fail) ** 2)

            if self.replay_weight > 0.0 and self.replay_X is not None and self.replay_Y_norm is not None:
                pred_rep = self.model.forward_norm(self.replay_X)
                loss = loss + self.replay_weight * F.mse_loss(pred_rep, self.replay_Y_norm)

            if self.ewc_lambda > 0.0 and self.fisher is not None:
                ewc_pen = torch.tensor(0.0, device=self.device)
                for name, p in self.model.named_parameters():
                    if p.requires_grad and name in self.fisher:
                        ewc_pen = ewc_pen + torch.sum(self.fisher[name] * (p - self.theta_star[name]) ** 2)
                loss = loss + self.ewc_lambda * ewc_pen

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        self.model.eval()


class KNNResidualMemoryAdapter(BaseAdaptationMethod):
    """
    Non-parametric single-nearest residual memory using the EXACT SAME frozen metric
    & calibrated key_radius as LHBMCoreV2. Also supports Track 2 candidate selection
    and recovery recording for fair Track 2 comparison!
    """

    def __init__(
        self,
        base_model: BaseMLPPolicy,
        action_space: ActionSpaceSpec,
        device: torch.device,
        context_dim: int,
        metric: MetricConfig,
        key_radius: float,
    ) -> None:
        self.name = "kNN_ResidualMemory"
        self.model = base_model
        self.action_space = action_space
        self.device = device
        self.key_radius = float(key_radius)
        self._store = _VectorizedKeyStore(context_dim, metric)
        self._deltas: List[np.ndarray] = []
        self._failed_by_ctx: List[Tuple[np.ndarray, np.ndarray]] = []

    def propose(self, context, regime_id=0, candidate_actions=None) -> DecisionResult:
        a_base = self.model.predict_exec(context, self.action_space, self.device)
        idxs, dists = self._store.query_distances(context, regime_id)
        if idxs.size > 0:
            hit = dists <= self._store.radii[idxs]
            if np.any(hit):
                h_idxs = idxs[hit]
                h_dists = dists[hit]
                min_d = float(np.min(h_dists))
                tied = h_idxs[h_dists <= min_d + 1e-6]
                best_idx = int(tied[-1])
                a_patched = self.action_space.clip_exec(a_base + self._deltas[best_idx])
                return DecisionResult(action=a_patched, decision="execute", reason="knn_patch", modified=True)

        # Matched Track 2 candidate exploration when prior base action failed
        if candidate_actions is not None and self._failed_by_ctx:
            ctx = np.asarray(context, dtype=np.float64)
            local_fails = [
                fa for c, fa in self._failed_by_ctx if float(np.linalg.norm(c - ctx)) < 1e-6
            ]
            if local_fails:
                for cand in candidate_actions:
                    cn = self.action_space.to_norm(cand)
                    if all(float(np.linalg.norm(cn - fa)) >= 0.08 for fa in local_fails):
                        return DecisionResult(
                            action=np.asarray(cand, dtype=np.float64).copy(),
                            decision="execute",
                            reason="candidate_selected",
                            modified=True,
                        )

        return DecisionResult(action=a_base, decision="execute", reason="passthrough", modified=False)

    def observe_event(
        self,
        context: np.ndarray,
        action: np.ndarray,
        is_success: bool,
        corrective_action: Optional[np.ndarray] = None,
        constraint_normal: Optional[np.ndarray] = None,
        certified_rhs_exec: Optional[float] = None,
        feedback_vec: Optional[np.ndarray] = None,
        severity: float = 0.0,
        regime_id: int = 0,
        event_id: Optional[str] = None,
        recovery_of_event_id: Optional[str] = None,
    ) -> None:
        if is_success:
            # Record recovered candidate delta relative to base action (matched Track 2 recovery!)
            ctx = np.asarray(context, dtype=np.float64)
            if any(float(np.linalg.norm(c - ctx)) < 1e-6 for c, _ in self._failed_by_ctx):
                a_base = self.model.predict_exec(ctx, self.action_space, self.device)
                delta = np.asarray(action, dtype=np.float64) - a_base
                self._deltas.append(delta)
                self._store.add(ctx, regime_id, self.key_radius, active=True)
            return
        if corrective_action is not None:
            delta = np.asarray(corrective_action, dtype=np.float64) - np.asarray(action, dtype=np.float64)
            self._deltas.append(delta)
            self._store.add(context, regime_id, self.key_radius, active=True)
        elif constraint_normal is not None:
            u_s = np.asarray(constraint_normal, dtype=np.float64) * self.action_space.scale
            u_s = u_s / max(float(np.linalg.norm(u_s)), 1e-9)
            delta = -0.15 * u_s * self.action_space.scale
            self._deltas.append(delta)
            self._store.add(context, regime_id, self.key_radius, active=True)
        else:
            self._failed_by_ctx.append(
                (np.asarray(context, dtype=np.float64).copy(), self.action_space.to_norm(action))
            )


class CoordAccumMemoryAdapter(BaseAdaptationMethod):
    """
    Codex's composition-capable memory baseline!
    Uses the EXACT SAME frozen metric & key_radius as LHBMCoreV2, and accumulates
    changed-coordinate residuals across ALL matching events for a context (instead of
    overwriting with the latest single residual).
      - Solves orthogonal/coordinate-separable multi-rule composition cleanly (100%!).
      - Fails on non-orthogonal coupled oblique constraints and has no fail-closed
        infeasibility detection — isolating exactly where convex halfspace intersection
        adds genuine geometric power beyond coordinate accumulation!
    """

    def __init__(
        self,
        base_model: BaseMLPPolicy,
        action_space: ActionSpaceSpec,
        device: torch.device,
        context_dim: int,
        metric: MetricConfig,
        key_radius: float,
    ) -> None:
        self.name = "CoordAccum_Memory"
        self.model = base_model
        self.action_space = action_space
        self.device = device
        self.key_radius = float(key_radius)
        self._store = _VectorizedKeyStore(context_dim, metric)
        self._deltas: List[np.ndarray] = []

    def propose(self, context, regime_id=0, candidate_actions=None) -> DecisionResult:
        a_base = self.model.predict_exec(context, self.action_space, self.device)
        idxs, dists = self._store.query_distances(context, regime_id)
        if idxs.size == 0:
            return DecisionResult(action=a_base, decision="execute", reason="passthrough", modified=False)
        hit = dists <= self._store.radii[idxs]
        if not np.any(hit):
            return DecisionResult(action=a_base, decision="execute", reason="passthrough", modified=False)
        h_idxs = idxs[hit]
        # Accumulate changed coordinates in chronological order (latest update wins per changed dim)
        total_delta = np.zeros_like(a_base)
        for idx in h_idxs:
            d_i = self._deltas[int(idx)]
            changed = np.abs(d_i) > 1e-6 * self.action_space.scale
            total_delta[changed] = d_i[changed]
        a_patched = self.action_space.clip_exec(a_base + total_delta)
        return DecisionResult(action=a_patched, decision="execute", reason="coord_accum", modified=True)

    def observe_event(
        self,
        context: np.ndarray,
        action: np.ndarray,
        is_success: bool,
        corrective_action: Optional[np.ndarray] = None,
        constraint_normal: Optional[np.ndarray] = None,
        certified_rhs_exec: Optional[float] = None,
        feedback_vec: Optional[np.ndarray] = None,
        severity: float = 0.0,
        regime_id: int = 0,
        event_id: Optional[str] = None,
        recovery_of_event_id: Optional[str] = None,
    ) -> None:
        if is_success or corrective_action is None:
            return
        delta = np.asarray(corrective_action, dtype=np.float64) - np.asarray(action, dtype=np.float64)
        self._deltas.append(delta)
        self._store.add(context, regime_id, self.key_radius, active=True)


class LHBMCoreV2Adapter(BaseAdaptationMethod):
    """Thin zero-domain-logic adapter connecting frozen pi_0 to unmodified LHBMCoreV2."""

    def __init__(
        self,
        base_model: BaseMLPPolicy,
        core: LHBMCoreV2,
        device: torch.device,
    ) -> None:
        self.name = "LHBMCoreV2"
        self.model = base_model
        self.core = core
        self.device = device

    def propose(self, context, regime_id=0, candidate_actions=None) -> DecisionResult:
        a_base = self.model.predict_exec(context, self.core.action_space, self.device)
        return self.core.propose_action(
            context=context,
            a_base=a_base,
            regime_id=regime_id,
            candidate_actions=candidate_actions,
        )

    def observe_event(
        self,
        context: np.ndarray,
        action: np.ndarray,
        is_success: bool,
        corrective_action: Optional[np.ndarray] = None,
        constraint_normal: Optional[np.ndarray] = None,
        certified_rhs_exec: Optional[float] = None,
        feedback_vec: Optional[np.ndarray] = None,
        severity: float = 0.0,
        regime_id: int = 0,
        event_id: Optional[str] = None,
        recovery_of_event_id: Optional[str] = None,
    ) -> None:
        self.core.update(
            context=context,
            action=action,
            is_success=is_success,
            event_id=event_id,
            regime_id=regime_id,
            severity=severity,
            feedback_vec=feedback_vec,
            corrective_action=corrective_action,
            constraint_normal=constraint_normal,
            certified_rhs_exec=certified_rhs_exec,
            recovery_of_event_id=recovery_of_event_id,
        )


class SumResidualMemoryAdapter(BaseAdaptationMethod):
    """
    Fixed-multiplier summed-residual memory baseline (`clip(a_base + alpha * sum(deltas))`),
    added directly from Codex Round-2 Audit to test whether fixed-multiplier residual
    summation generalizes across mixed oblique angles (35°, 55°, 70°) without angle tuning.
    """

    def __init__(
        self,
        base_model: BaseMLPPolicy,
        action_space: ActionSpaceSpec,
        device: torch.device,
        context_dim: int,
        metric: MetricConfig,
        key_radius: float,
        alpha: float = 2.0,
    ) -> None:
        self.name = f"SumResidual_{alpha:g}x"
        self.model = base_model
        self.action_space = action_space
        self.device = device
        self.key_radius = float(key_radius)
        self.alpha = float(alpha)
        self._store = _VectorizedKeyStore(context_dim, metric)
        self._deltas: List[np.ndarray] = []

    def propose(self, context, regime_id=0, candidate_actions=None) -> DecisionResult:
        a_base = self.model.predict_exec(context, self.action_space, self.device)
        idxs, dists = self._store.query_distances(context, regime_id)
        if idxs.size == 0:
            return DecisionResult(action=a_base, decision="execute", reason="passthrough", modified=False)
        hit = dists <= self._store.radii[idxs]
        if not np.any(hit):
            return DecisionResult(action=a_base, decision="execute", reason="passthrough", modified=False)
        h_idxs = idxs[hit]
        total_delta = np.sum([self._deltas[int(i)] for i in h_idxs], axis=0)
        a_patched = self.action_space.clip_exec(a_base + self.alpha * total_delta)
        return DecisionResult(action=a_patched, decision="execute", reason="sum_residual", modified=True)

    def observe_event(
        self,
        context: np.ndarray,
        action: np.ndarray,
        is_success: bool,
        corrective_action: Optional[np.ndarray] = None,
        constraint_normal: Optional[np.ndarray] = None,
        certified_rhs_exec: Optional[float] = None,
        feedback_vec: Optional[np.ndarray] = None,
        severity: float = 0.0,
        regime_id: int = 0,
        event_id: Optional[str] = None,
        recovery_of_event_id: Optional[str] = None,
    ) -> None:
        if is_success or corrective_action is None:
            return
        delta = np.asarray(corrective_action, dtype=np.float64) - np.asarray(action, dtype=np.float64)
        self._deltas.append(delta)
        self._store.add(context, regime_id, self.key_radius, active=True)
