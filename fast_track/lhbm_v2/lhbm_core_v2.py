"""
LHBMCore v2 (Round-3 Audit-Hardened):
Domain-Agnostic, Fail-Closed Local Hyperplane Boundary Memory.

Hardened against EVERY counterexample from Codex Round-1 & Round-2 Post-Hoc Audits:
  - Exact compensated summation (`math.fsum`) in _verify_exec_action() (eliminates
    catastrophic float64 dot-product cancellation at 1e16 vs 1).
  - Underflow/overflow-safe scale & normal conversion (_safe_unit on 1e308 normals
    and 1e19 scales), int64 regime_id validation, atomic store-before-append commits,
    and preservation of existing protection if guard creation ever fails.
  - Pre-weight subtraction `(keys_raw - c) * w_sqrt` with overflow-safe fallback
    (exact at 1e12 with weights != 1 and immune to NaN at 1e200 / 1e300).
  - Strictly lossless guard tightening (bit-exact same context, radius, and normal
    only) and immutable `is_certified` guards immune to heuristic contradiction retirement.
  - Unspoofable auto-generated event_id loop and pure duplicate check before counter bump.
  - Pure side-effect-free propose_action() with strict locality-scoped probe cap
    enforced before external candidates or new bases when unresolved fails >= budget,
    and exact `dist_b < b.ball_radius_norm` ball exclusion (no 1e-6 slack).
  - Optional scipy.optimize LP/QP fallback only when Dykstra exhausts max_iters.

Zero domain imports (no MuJoCo, no PyTorch, no hardcoded task semantics).
"""

from __future__ import annotations

import copy
from fractions import Fraction
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np


_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


# =====================================================================
# 0. Overflow/Underflow-Safe & Compensated Numeric Helpers
# =====================================================================

def _validate_regime_id(regime_id: int) -> int:
    if isinstance(regime_id, bool) or not isinstance(regime_id, (int, np.integer)):
        raise ValueError(f"regime_id must be an integer, got {type(regime_id).__name__}")
    val = int(regime_id)
    if val < _INT64_MIN or val > _INT64_MAX:
        raise ValueError(f"regime_id={val} out of int64 range [{_INT64_MIN}, {_INT64_MAX}].")
    return val


def _safe_norm(v: np.ndarray) -> float:
    """Overflow/underflow-safe Euclidean norm (handles 1e308 and 1e-300 without inf/0)."""
    arr = np.asarray(v, dtype=np.float64).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return float("nan")
    m = float(np.max(np.abs(arr)))
    if m == 0.0:
        return 0.0
    scaled = arr / m
    return float(m * math.sqrt(math.fsum(float(x) * float(x) for x in scaled)))


def _safe_unit(v: np.ndarray, eps: float = 0.0) -> Optional[np.ndarray]:
    """Overflow/underflow-safe unit vector; returns None if nonfinite or norm <= eps."""
    arr = np.asarray(v, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    m = float(np.max(np.abs(arr)))
    if m == 0.0:
        return None
    scaled = arr / m
    sn = math.sqrt(math.fsum(float(x) * float(x) for x in scaled.ravel()))
    if not math.isfinite(sn) or sn == 0.0:
        return None
    if eps > 0.0 and (m * sn <= eps):
        return None
    u = scaled / sn
    if not np.all(np.isfinite(u)):
        return None
    return u


def _safe_weighted_diff_norm(
    a: np.ndarray,
    b: np.ndarray,
    w_sqrt: np.ndarray,
    extra_scale: float = 1.0,
    rms_w_sum: Optional[float] = None,
) -> float:
    """
    Computes extra_scale * ||(a - b) * w_sqrt||_2 (or / sqrt(rms_w_sum) for RMS)
    without pre-subtraction rounding, zero-weight overflow, anisotropic underflow
    ([1e150, 1e-100] with [1e-300, 1e200]), or pre-division overflow (±1e155 with w=1e308).
    """
    a_arr = np.asarray(a, dtype=np.float64).ravel()
    b_arr = np.asarray(b, dtype=np.float64).ravel()
    w_arr = np.asarray(w_sqrt, dtype=np.float64).ravel()

    nz = w_arr > 0.0
    if not np.any(nz):
        return 0.0

    es = float(extra_scale)
    if es == 0.0:
        return 0.0
    if not math.isfinite(es):
        return float("inf")

    a_nz = a_arr[nz]
    b_nz = b_arr[nz]
    w_nz = w_arr[nz]
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        diff = a_nz - b_nz
    if np.all(np.isfinite(diff)):
        m_d = float(np.max(np.abs(diff)))
        if m_d == 0.0:
            return 0.0
        m_w = float(np.max(w_nz))
        min_w = float(np.min(w_nz))
        # Only use float64 fast path when weights & diffs are well-conditioned (no underflow/overflow!)
        if (m_w / min_w <= 1e40) and (m_d < 1e100) and (m_w < 1e100) and (m_d * m_w > 1e-100):
            scaled = (diff / m_d) * (w_nz / m_w)
            if float(np.max(np.abs(scaled))) > 1e-100:
                try:
                    sn = math.sqrt(math.fsum(float(x) * float(x) for x in scaled))
                    val = m_d * m_w * sn * es
                    if rms_w_sum is not None:
                        val = val / math.sqrt(float(rms_w_sum))
                    if math.isfinite(val) and val > 0.0:
                        return float(val)
                except OverflowError:
                    pass

    # Exact rational fallback (handles ±1e308, anisotropic [1e-300, 1e200], RMS/state_scale before float!)
    weighted_terms: List[Fraction] = []
    for aj, bj, wj in zip(a_nz, b_nz, w_nz):
        fa, fb, fw = float(aj), float(bj), float(wj)
        if not (math.isfinite(fa) and math.isfinite(fb) and math.isfinite(fw)):
            return float("inf")
        weighted_terms.append((Fraction(fa) - Fraction(fb)) * Fraction(fw))
    max_t = max(abs(t) for t in weighted_terms)
    if max_t == 0:
        return 0.0
    rel_sq = sum(float(t / max_t) ** 2 for t in weighted_terms)
    # Apply extra_scale (and RMS 1/sqrt(w_sum) via exact rational denominator) BEFORE float conversion!
    scale_frac = max_t * Fraction(es)
    if rms_w_sum is not None:
        rw = float(rms_w_sum)
        if not math.isfinite(rw) or rw <= 0.0:
            return float("inf")
        # Compute sqrt(rw) safely via exact exponent halving so w=1e308 doesn't lose scale!
        m_r, e_r = math.frexp(rw)
        if e_r % 2 != 0:
            m_r *= 2.0
            e_r -= 1
        sqrt_rw_frac = Fraction(math.sqrt(m_r)) * (
            Fraction(1 << (e_r // 2)) if e_r >= 0 else Fraction(1, 1 << (-e_r // 2))
        )
        scale_frac = scale_frac / sqrt_rw_frac
    try:
        val = float(scale_frac) * math.sqrt(rel_sq)
        return float(val) if math.isfinite(val) else float("inf")
    except OverflowError:
        return float("inf")


def _exact_rms_diff_norm(a: np.ndarray, b: np.ndarray, raw_w: np.ndarray) -> float:
    """
    Exact arbitrary-precision rational RMS distance:
        sqrt(sum_j w_j * (a_j - b_j)^2 / sum_j w_j)
    Immune to float64 overflow (e.g. [1e308, 1e308]) and extreme dynamic-range underflow
    (e.g. [1e308, 1e-308]) without dividing weights in float64.
    """
    num = Fraction(0)
    den = Fraction(0)
    for aj, bj, wj in zip(a, b, raw_w):
        fw = float(wj)
        if fw == 0.0:
            continue
        fa, fb = float(aj), float(bj)
        if not (math.isfinite(fa) and math.isfinite(fb) and math.isfinite(fw)):
            return float("inf")
        w_f = Fraction(fw)
        den += w_f
        if fa != fb:
            d_f = Fraction(fa) - Fraction(fb)
            num += w_f * d_f * d_f
    if den <= 0 or num == 0:
        return 0.0
    q = num / den
    shift = (q.numerator.bit_length() - q.denominator.bit_length()) // 2
    if shift > 0:
        q_scaled = q / Fraction(1 << (2 * shift))
    elif shift < 0:
        q_scaled = q * Fraction(1 << (-2 * shift))
    else:
        q_scaled = q
    try:
        val = math.ldexp(math.sqrt(float(q_scaled)), shift)
        return float(val) if math.isfinite(val) else float("inf")
    except OverflowError:
        return float("inf")


def _exact_halfspace_violation(u: np.ndarray, a: np.ndarray, rhs: float) -> float:
    """Exact full-precision float residual u^T a - rhs."""
    d = len(u)
    rhs_f = float(rhs)
    if not math.isfinite(rhs_f):
        return float("inf")

    with np.errstate(over="ignore", invalid="ignore"):
        dot_f = float(np.dot(u, a))
        if math.isfinite(dot_f):
            v_f = dot_f - rhs_f
            mag = float(np.dot(np.abs(u), np.abs(a))) + abs(rhs_f)
            if math.isfinite(v_f) and math.isfinite(mag):
                err_bound = (d + 4) * 1.12e-15 * mag
                if abs(v_f) > err_bound:
                    return v_f

    total = -Fraction(rhs_f)
    for j in range(d):
        uj, aj = float(u[j]), float(a[j])
        if not (math.isfinite(uj) and math.isfinite(aj)):
            return float("inf")
        total += Fraction(uj) * Fraction(aj)
    if total == 0:
        return 0.0
    try:
        vf = float(total)
        if not math.isfinite(vf):
            return float("inf") if total > 0 else float("-inf")
        if vf == 0.0:
            return math.copysign(1e-300, 1.0 if total > 0 else -1.0)
        return vf
    except OverflowError:
        return float("inf") if total > 0 else float("-inf")


def _exact_halfspace_exceeds_tol(
    u: np.ndarray, a: np.ndarray, rhs: float, tol: float, u_is_unit: bool = True
) -> Tuple[bool, float]:
    """
    Exact rational feasibility predicate: returns (exceeds_tol, float_violation).
    Eliminates 1-ULP binary64 rounding & subnormal ratio escapes at the tolerance boundary!
    """
    d = len(u)
    rhs_f = float(rhs)
    tol_f = float(tol)
    if not (math.isfinite(rhs_f) and math.isfinite(tol_f)) or tol_f < 0.0:
        return True, float("inf")

    # Fast float64 path ONLY when residual is strictly separated from `tol` by error bound
    with np.errstate(over="ignore", invalid="ignore"):
        dot_f = float(np.dot(u, a))
        if math.isfinite(dot_f):
            v_f = dot_f - rhs_f
            mag = float(np.dot(np.abs(u), np.abs(a))) + abs(rhs_f)
            if math.isfinite(v_f) and math.isfinite(mag):
                err_bound = (d + 4) * 1.12e-15 * mag + 4.0 * 1.12e-15 * tol_f + 1e-300
                if u_is_unit:
                    if v_f + err_bound <= tol_f:
                        return False, v_f
                    if v_f - err_bound > tol_f:
                        return True, v_f
                else:
                    u_nrm = _safe_norm(u)
                    if math.isfinite(u_nrm) and u_nrm > 0.0:
                        scaled_v = v_f / u_nrm
                        scaled_err = err_bound / u_nrm + 4.0 * 1.12e-15 * abs(scaled_v)
                        if math.isfinite(scaled_v) and math.isfinite(scaled_err):
                            if scaled_v + scaled_err <= tol_f:
                                return False, scaled_v
                            if scaled_v - scaled_err > tol_f:
                                return True, scaled_v

    # Exact infinite-precision rational comparison (NO float64 or sqrt rounding!)
    total = -Fraction(rhs_f)
    u_sq_frac = Fraction(0)
    for j in range(d):
        uj, aj = float(u[j]), float(a[j])
        if not (math.isfinite(uj) and math.isfinite(aj)):
            return True, float("inf")
        fu = Fraction(uj)
        total += fu * Fraction(aj)
        if not u_is_unit:
            u_sq_frac += fu * fu

    tol_frac = Fraction(tol_f)
    if u_is_unit:
        exceeds = bool(total > tol_frac)
        try:
            vf = float(total)
            if not math.isfinite(vf):
                vf = float("inf") if total > 0 else float("-inf")
        except OverflowError:
            vf = float("inf") if total > 0 else float("-inf")
        return exceeds, vf

    if u_sq_frac == 0:
        return True, float("inf")
    # Exact check: total / sqrt(u_sq) > tol  <=>  total > 0 and total^2 > tol^2 * u_sq
    exceeds = bool(total > 0 and (total * total > tol_frac * tol_frac * u_sq_frac))
    u_nrm = _safe_norm(u)
    try:
        vf = float(total / Fraction(u_nrm)) if (math.isfinite(u_nrm) and u_nrm > 0.0) else float("inf")
        if not math.isfinite(vf):
            vf = float("inf") if total > 0 else float("-inf")
    except OverflowError:
        vf = float("inf") if total > 0 else float("-inf")
    return exceeds, vf


def _exact_box_exceeds_tol(
    low: Optional[np.ndarray],
    high: Optional[np.ndarray],
    a: np.ndarray,
    tol: float,
) -> Tuple[bool, float]:
    """Exact rational box-bounds verification against `tol` (prevents 1e-25 1-ULP escapes!)."""
    arr = np.asarray(a, dtype=np.float64).ravel()
    if not np.all(np.isfinite(arr)):
        return True, float("inf")
    tol_f = float(tol)
    tol_frac = Fraction(tol_f)
    max_v = 0.0
    exceeds = False

    if low is not None:
        for j in range(len(arr)):
            lo_j, a_j = float(low[j]), float(arr[j])
            with np.errstate(over="ignore", invalid="ignore"):
                d = lo_j - a_j
            if (not math.isfinite(d)) or abs(d - tol_f) <= 1e-12 * (abs(lo_j) + abs(a_j) + tol_f) + 1e-300:
                df = Fraction(lo_j) - Fraction(a_j)
                if df > tol_frac:
                    exceeds = True
                try:
                    dv = float(df)
                except OverflowError:
                    dv = float("inf") if df > 0 else 0.0
                if dv > max_v:
                    max_v = dv
            else:
                if d > tol_f:
                    exceeds = True
                if d > max_v:
                    max_v = d

    if high is not None:
        for j in range(len(arr)):
            hi_j, a_j = float(high[j]), float(arr[j])
            with np.errstate(over="ignore", invalid="ignore"):
                d = a_j - hi_j
            if (not math.isfinite(d)) or abs(d - tol_f) <= 1e-12 * (abs(hi_j) + abs(a_j) + tol_f) + 1e-300:
                df = Fraction(a_j) - Fraction(hi_j)
                if df > tol_frac:
                    exceeds = True
                try:
                    dv = float(df)
                except OverflowError:
                    dv = float("inf") if df > 0 else 0.0
                if dv > max_v:
                    max_v = dv
            else:
                if d > tol_f:
                    exceeds = True
                if d > max_v:
                    max_v = d

    return exceeds, max_v


# =====================================================================
# 1. Configuration & Data Contracts
# =====================================================================

@dataclass
class ActionSpaceSpec:
    """Arbitrary continuous action space specification with strict finiteness checks."""
    dim: int
    low: Optional[np.ndarray] = None
    high: Optional[np.ndarray] = None
    scale: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.dim = int(self.dim)
        if self.dim <= 0:
            raise ValueError(f"Action dim must be positive, got {self.dim}")

        if self.low is not None:
            self.low = np.asarray(self.low, dtype=np.float64).reshape(self.dim).copy()
            if not np.all(np.isfinite(self.low)):
                raise ValueError("Action low bounds must all be finite.")
        if self.high is not None:
            self.high = np.asarray(self.high, dtype=np.float64).reshape(self.dim).copy()
            if not np.all(np.isfinite(self.high)):
                raise ValueError("Action high bounds must all be finite.")
        if self.low is not None and self.high is not None:
            if np.any(self.high < self.low):
                raise ValueError("Action high must be >= low in all dimensions.")

        if self.scale is not None:
            self.scale = np.asarray(self.scale, dtype=np.float64).reshape(self.dim).copy()
            if not np.all(np.isfinite(self.scale)) or np.any(self.scale <= 0.0):
                raise ValueError("Action scale must be strictly positive and finite.")
        elif self.low is not None and self.high is not None:
            span = self.high - self.low
            if not np.all(np.isfinite(span)):
                raise ValueError("Action high - low span overflowed.")
            self.scale = np.where(span > 1e-9, span, 1.0)
        else:
            self.scale = np.ones(self.dim, dtype=np.float64)

        self.scale = np.maximum(self.scale, 1e-9)
        if self.low is not None:
            self.offset = self.low.copy()
        else:
            self.offset = np.zeros(self.dim, dtype=np.float64)

        self.norm_low = (
            (self.low - self.offset) / self.scale if self.low is not None else None
        )
        self.norm_high = (
            (self.high - self.offset) / self.scale if self.high is not None else None
        )
        if self.norm_low is not None and not np.all(np.isfinite(self.norm_low)):
            raise ValueError("Normalized low bounds are nonfinite.")
        if self.norm_high is not None and not np.all(np.isfinite(self.norm_high)):
            raise ValueError("Normalized high bounds are nonfinite.")

    def to_norm(self, a: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            return (np.asarray(a, dtype=np.float64).reshape(self.dim) - self.offset) / self.scale

    def from_norm(self, a_norm: np.ndarray) -> np.ndarray:
        return np.asarray(a_norm, dtype=np.float64).reshape(self.dim) * self.scale + self.offset

    def clip_exec(self, a: np.ndarray) -> np.ndarray:
        out = np.asarray(a, dtype=np.float64).reshape(self.dim).copy()
        if self.low is not None:
            out = np.maximum(out, self.low)
        if self.high is not None:
            out = np.minimum(out, self.high)
        return out

    def box_violation_exec(self, a: np.ndarray) -> float:
        arr = np.asarray(a, dtype=np.float64).reshape(self.dim)
        if not np.all(np.isfinite(arr)):
            return float("inf")
        v = 0.0
        if self.low is not None:
            d_lo = self.low - arr
            if not np.all(np.isfinite(d_lo)):
                return float("inf")
            v = max(v, float(np.max(np.maximum(0.0, d_lo))))
        if self.high is not None:
            d_hi = arr - self.high
            if not np.all(np.isfinite(d_hi)):
                return float("inf")
            v = max(v, float(np.max(np.maximum(0.0, d_hi))))
        return v


@dataclass
class MetricConfig:
    """Frozen locality metric configuration (deep-copied inside LHBMCoreV2 at init)."""
    mode: str = "euclidean"
    embed_dim: Optional[int] = None
    dim_weights: Optional[np.ndarray] = None
    state_weights: Optional[np.ndarray] = None
    state_scale: float = 1.0
    state_mismatch_tol: Optional[float] = None

    def __post_init__(self) -> None:
        if self.mode not in ("cosine", "cosine_state", "euclidean", "rms"):
            raise ValueError(f"Unsupported metric mode: {self.mode}")
        if self.mode == "cosine_state" and (self.embed_dim is None or int(self.embed_dim) <= 0):
            raise ValueError("cosine_state mode requires positive embed_dim.")
        if not np.isfinite(float(self.state_scale)) or float(self.state_scale) < 0.0:
            raise ValueError("state_scale must be finite and >= 0.")
        self.state_scale = float(self.state_scale)
        if self.state_mismatch_tol is not None:
            tol = float(self.state_mismatch_tol)
            if not np.isfinite(tol) or tol < 0.0:
                raise ValueError("state_mismatch_tol must be finite and >= 0.")
            self.state_mismatch_tol = tol
        if self.dim_weights is not None:
            dw = np.asarray(self.dim_weights, dtype=np.float64).ravel().copy()
            if not np.all(np.isfinite(dw)) or np.any(dw < 0.0):
                raise ValueError("dim_weights must be finite and >= 0.")
            self.dim_weights = dw
        if self.state_weights is not None:
            sw = np.asarray(self.state_weights, dtype=np.float64).ravel().copy()
            if not np.all(np.isfinite(sw)) or np.any(sw < 0.0):
                raise ValueError("state_weights must be finite and >= 0.")
            self.state_weights = sw


@dataclass
class BoundaryGuard:
    """Verified convex halfspace guard: u_norm^T a_norm <= rhs_norm (equiv. u_exec^T a_exec <= rhs_exec)."""
    guard_id: str
    event_id: str
    context: np.ndarray
    regime_id: int
    key_radius: float
    normal_u_norm: np.ndarray
    rhs_norm: float
    fail_act_norm: np.ndarray
    normal_u_exec: np.ndarray
    rhs_exec: float
    severity: float = 1.0
    is_certified: bool = False
    raw_cert_u_exec: Optional[np.ndarray] = None
    raw_cert_rhs_exec: Optional[float] = None
    raw_cert_u_norm: float = 1.0
    hits: int = 1
    contradiction_event_ids: Set[str] = field(default_factory=set)
    edge_contradiction_events: Dict[str, float] = field(default_factory=dict)
    active: bool = True


@dataclass
class ProvisionalBall:
    """Provisional non-convex exclusion marker around an uncharacterized failure."""
    ball_id: str
    event_id: str
    context: np.ndarray
    regime_id: int
    key_radius: float
    center_norm: np.ndarray
    ball_radius_norm: float
    severity: float = 0.0
    contradiction_event_ids: Set[str] = field(default_factory=set)
    edge_contradiction_events: Dict[str, float] = field(default_factory=dict)
    active: bool = True
    timestamp: int = 0


@dataclass
class SafeExemplar:
    """Exact previously observed safe action (NEVER averaged across disconnected sets)."""
    exemplar_id: str
    event_id: str
    context: np.ndarray
    regime_id: int
    act_exec: np.ndarray
    act_norm: np.ndarray
    feedback_vec: Optional[np.ndarray] = None
    timestamp: int = 0


@dataclass
class DecisionResult:
    """Structured fail-closed decision returned by LHBMCoreV2.propose_action."""
    action: Optional[np.ndarray]
    decision: str                 # "execute" | "defer"
    reason: str
    active_guard_count: int = 0
    active_ball_count: int = 0
    max_guard_violation: float = 0.0
    modified: bool = False


# =====================================================================
# 2. Vectorized Frozen Metric Index (BLAS Fast Path + Overflow-Safe Exact Refinement)
# =====================================================================

class _VectorizedKeyStore:
    """
    Contiguous matrix store for fast vectorized exact retrieval under an IMMUTABLE
    frozen metric snapshot.
    - Stores raw unweighted coordinates so near-cutoff refinement computes
      `(keys_raw - c) * w_sqrt` (pre-weight subtraction, exact at 1e12 with weights != 1).
    - Automatically switches to overflow-safe per-entry norm when coordinates or weights
      exceed safe float64 squaring range (e.g. 1e200 / 1e300), eliminating NaN misses!
    """

    _SAFE_SQUARE_BOUND = 1e140

    def __init__(self, context_dim: int, metric: MetricConfig, init_cap: int = 64) -> None:
        self.context_dim = int(context_dim)
        self.metric = copy.deepcopy(metric)
        self.size = 0
        self.cap = max(16, int(init_cap))
        self.regimes = np.zeros(self.cap, dtype=np.int64)
        self.radii = np.zeros(self.cap, dtype=np.float64)
        self.active = np.zeros(self.cap, dtype=bool)
        self._max_radius = 0.0
        self._has_huge_coords = False

        if self.metric.mode == "cosine":
            self.keys_emb = np.zeros((self.cap, self.context_dim), dtype=np.float64)
            self.keys_state_raw = None
            self.w_sqrt = None
            self.w_sum = 1.0
        elif self.metric.mode == "cosine_state":
            ed = int(self.metric.embed_dim)
            sd = self.context_dim - ed
            if sd < 0:
                raise ValueError(f"embed_dim={ed} > context_dim={self.context_dim}")
            self.embed_dim = ed
            self.state_dim = sd
            self.keys_emb = np.zeros((self.cap, ed), dtype=np.float64)
            self.keys_state_raw = np.zeros((self.cap, sd), dtype=np.float64)
            if self.metric.state_weights is not None:
                sw = self.metric.state_weights
                if sw.size != sd:
                    raise ValueError(f"state_weights len {sw.size} != state_dim {sd}")
                self.sw_sqrt = np.sqrt(sw)
            else:
                self.sw_sqrt = np.ones(sd, dtype=np.float64)
            if sd > 0:
                sw_nz = self.sw_sqrt[self.sw_sqrt > 0.0]
                sc_abs = abs(float(self.metric.state_scale))
                if (
                    (sw_nz.size > 0 and (float(np.max(sw_nz)) > self._SAFE_SQUARE_BOUND or float(np.min(sw_nz)) < 1e-130))
                    or (sc_abs > 1e100 or (0.0 < sc_abs < 1e-100))
                ):
                    self._has_huge_coords = True
        else:
            self._raw_rms_weights: Optional[np.ndarray] = None
            if self.metric.dim_weights is not None:
                w = self.metric.dim_weights
                if w.size != self.context_dim:
                    raise ValueError(f"dim_weights len {w.size} != context_dim {self.context_dim}")
                if self.metric.mode == "rms":
                    self._raw_rms_weights = w.copy()
                    w_max = float(np.max(w))
                    w_nz_raw = w[w > 0.0]
                    if w_max > 0.0 and w_nz_raw.size > 0:
                        if float(np.min(w_nz_raw)) / w_max < 1e-200:
                            # Extreme dynamic range (e.g. [1e308, 1e-308]): route to exact rational RMS!
                            self.w_sqrt = np.zeros(self.context_dim, dtype=np.float64)
                            self.w_sum = 1.0
                            self._has_huge_coords = True
                        else:
                            w_scaled = w / w_max
                            self.w_sqrt = np.sqrt(w_scaled)
                            self.w_sum = max(float(np.sum(w_scaled)), 1e-12)
                    else:
                        self.w_sqrt = np.zeros(self.context_dim, dtype=np.float64)
                        self.w_sum = 1.0
                else:
                    self.w_sqrt = np.sqrt(w)
                    self.w_sum = 1.0
            else:
                self.w_sqrt = np.ones(self.context_dim, dtype=np.float64)
                self.w_sum = float(self.context_dim) if self.metric.mode == "rms" else 1.0
            w_nz = self.w_sqrt[self.w_sqrt > 0.0]
            if w_nz.size > 0 and (
                float(np.max(w_nz)) > self._SAFE_SQUARE_BOUND or float(np.min(w_nz)) < 1e-130
            ):
                self._has_huge_coords = True
            self.keys_raw = np.zeros((self.cap, self.context_dim), dtype=np.float64)
            self.keys_shifted = np.zeros((self.cap, self.context_dim), dtype=np.float64)
            self.keys_shifted_sq = np.zeros(self.cap, dtype=np.float64)
            self._origin_raw: Optional[np.ndarray] = None

    def _grow(self) -> None:
        new_cap = self.cap * 2
        self.regimes = np.resize(self.regimes, new_cap)
        self.radii = np.resize(self.radii, new_cap)
        self.active = np.resize(self.active, new_cap)
        if self.metric.mode == "cosine":
            new_emb = np.zeros((new_cap, self.context_dim), dtype=np.float64)
            new_emb[:self.size] = self.keys_emb[:self.size]
            self.keys_emb = new_emb
        elif self.metric.mode == "cosine_state":
            new_emb = np.zeros((new_cap, self.embed_dim), dtype=np.float64)
            new_emb[:self.size] = self.keys_emb[:self.size]
            self.keys_emb = new_emb
            new_st = np.zeros((new_cap, self.state_dim), dtype=np.float64)
            new_st[:self.size] = self.keys_state_raw[:self.size]
            self.keys_state_raw = new_st
        else:
            new_raw = np.zeros((new_cap, self.context_dim), dtype=np.float64)
            new_raw[:self.size] = self.keys_raw[:self.size]
            self.keys_raw = new_raw
            new_sh = np.zeros((new_cap, self.context_dim), dtype=np.float64)
            new_sh[:self.size] = self.keys_shifted[:self.size]
            self.keys_shifted = new_sh
            new_sq = np.zeros(new_cap, dtype=np.float64)
            new_sq[:self.size] = self.keys_shifted_sq[:self.size]
            self.keys_shifted_sq = new_sq
        self.cap = new_cap

    def is_valid_context(self, context: np.ndarray) -> bool:
        try:
            c = np.asarray(context, dtype=np.float64).reshape(self.context_dim)
        except Exception:
            return False
        if not np.all(np.isfinite(c)):
            return False
        if self.metric.mode == "cosine":
            return _safe_unit(c, eps=1e-12) is not None
        if self.metric.mode == "cosine_state":
            return _safe_unit(c[:self.embed_dim], eps=1e-12) is not None
        return True

    def add(self, context: np.ndarray, regime_id: int, radius: float, active: bool = True) -> int:
        reg = _validate_regime_id(regime_id)
        c = np.asarray(context, dtype=np.float64).reshape(self.context_dim)
        if not self.is_valid_context(c):
            raise ValueError("Invalid context for metric store (nonfinite or zero-norm embedding).")
        if self.size >= self.cap:
            self._grow()
        idx = self.size
        rad = float(radius)
        self.regimes[idx] = reg
        self.radii[idx] = rad
        self.active[idx] = bool(active)
        if rad > self._max_radius:
            self._max_radius = rad
        if rad > self._SAFE_SQUARE_BOUND:
            self._has_huge_coords = True

        if self.metric.mode == "cosine":
            u = _safe_unit(c, eps=1e-12)
            assert u is not None
            self.keys_emb[idx] = u
        elif self.metric.mode == "cosine_state":
            u = _safe_unit(c[:self.embed_dim], eps=1e-12)
            assert u is not None
            self.keys_emb[idx] = u
            if self.state_dim > 0:
                st = c[self.embed_dim:]
                self.keys_state_raw[idx] = st
                if float(np.max(np.abs(st))) > self._SAFE_SQUARE_BOUND:
                    self._has_huge_coords = True
        else:
            self.keys_raw[idx] = c
            if float(np.max(np.abs(c))) > self._SAFE_SQUARE_BOUND:
                self._has_huge_coords = True
            if self._origin_raw is None:
                self._origin_raw = c.copy()
            if not self._has_huge_coords:
                sh = (c - self._origin_raw) * self.w_sqrt
                sq = float(np.dot(sh, sh))
                if not np.all(np.isfinite(sh)) or not math.isfinite(sq):
                    self._has_huge_coords = True
                else:
                    self.keys_shifted[idx] = sh
                    self.keys_shifted_sq[idx] = sq
        self.size += 1
        return idx

    def set_active(self, idx: int, active: bool) -> None:
        self.active[idx] = bool(active)

    def set_radius(self, idx: int, radius: float) -> None:
        rad = float(radius)
        self.radii[idx] = rad
        if rad > self._max_radius:
            self._max_radius = rad
        if rad > self._SAFE_SQUARE_BOUND:
            self._has_huge_coords = True

    def query_distances(
        self, context: np.ndarray, regime_id: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        reg = _validate_regime_id(regime_id)
        n = self.size
        if n == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

        mask = self.active[:n] & (self.regimes[:n] == reg)
        if not np.any(mask):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

        c = np.asarray(context, dtype=np.float64).reshape(self.context_dim)
        mode = self.metric.mode

        if mode == "cosine":
            q = _safe_unit(c, eps=1e-12)
            if q is None:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
            dots = self.keys_emb[:n] @ q
            dists = np.maximum(0.0, 1.0 - dots)
            idxs = np.flatnonzero(mask)
            return idxs, dists[idxs]

        if mode == "cosine_state":
            q_emb = _safe_unit(c[:self.embed_dim], eps=1e-12)
            if q_emb is None:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
            d_emb = np.maximum(0.0, 1.0 - (self.keys_emb[:n] @ q_emb))
            if self.state_dim > 0:
                q_st = c[self.embed_dim:]
                idxs_all = np.flatnonzero(mask)
                huge_q = float(np.max(np.abs(q_st))) > self._SAFE_SQUARE_BOUND
                if self._has_huge_coords or huge_q:
                    if self.metric.state_mismatch_tol is not None:
                        d_st_raw = np.array(
                            [
                                _safe_weighted_diff_norm(self.keys_state_raw[i], q_st, self.sw_sqrt)
                                for i in idxs_all
                            ],
                            dtype=np.float64,
                        )
                        keep = d_st_raw <= float(self.metric.state_mismatch_tol)
                        idxs_all = idxs_all[keep]
                    # Apply state_scale INSIDE exact rational norm to avoid ±1e155 * 1e154 * 1e-154 overflow!
                    d_st_scaled = np.array(
                        [
                            _safe_weighted_diff_norm(
                                self.keys_state_raw[i],
                                q_st,
                                self.sw_sqrt,
                                extra_scale=self.metric.state_scale,
                            )
                            for i in idxs_all
                        ],
                        dtype=np.float64,
                    )
                    dists_sel = np.hypot(d_emb[idxs_all], d_st_scaled)
                    return idxs_all, dists_sel

                with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                    diff_st = (self.keys_state_raw[idxs_all] - q_st) * self.sw_sqrt
                    d_st_sel = np.sqrt(np.maximum(0.0, np.sum(diff_st * diff_st, axis=1)))
                sub_st = np.any((diff_st != 0.0) & (np.abs(diff_st) < 1e-140), axis=1)
                bad = (~np.isfinite(d_st_sel)) | sub_st
                if np.any(bad):
                    for bi in np.flatnonzero(bad):
                        d_st_sel[bi] = _safe_weighted_diff_norm(
                            self.keys_state_raw[idxs_all[bi]], q_st, self.sw_sqrt
                        )
                if self.metric.state_mismatch_tol is not None:
                    keep = d_st_sel <= float(self.metric.state_mismatch_tol)
                    idxs_all = idxs_all[keep]
                    d_st_sel = d_st_sel[keep]
                with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                    d_st_scaled = self.metric.state_scale * d_st_sel
                bad_s = (~np.isfinite(d_st_scaled)) | (
                    (d_st_sel > 0.0) & ((d_st_sel < 1e-140) | (d_st_scaled < 1e-280))
                )
                if np.any(bad_s):
                    for bi in np.flatnonzero(bad_s):
                        d_st_scaled[bi] = _safe_weighted_diff_norm(
                            self.keys_state_raw[idxs_all[bi]],
                            q_st,
                            self.sw_sqrt,
                            extra_scale=self.metric.state_scale,
                        )
                dists_sel = np.hypot(d_emb[idxs_all], d_st_scaled)
                return idxs_all, dists_sel
            idxs = np.flatnonzero(mask)
            return idxs, d_emb[idxs]

        # Euclidean / RMS mode
        idxs_all = np.flatnonzero(mask)
        huge_q = float(np.max(np.abs(c))) > self._SAFE_SQUARE_BOUND
        w_nz_mask = self.w_sqrt > 0.0
        aniso_w = bool(
            np.any(w_nz_mask)
            and (float(np.max(self.w_sqrt[w_nz_mask])) / float(np.min(self.w_sqrt[w_nz_mask])) > 1e40)
        )
        if self._has_huge_coords or huge_q or aniso_w or (self._max_radius > self._SAFE_SQUARE_BOUND):
            if mode == "rms" and self._raw_rms_weights is not None:
                dists_sel = np.array(
                    [_exact_rms_diff_norm(self.keys_raw[i], c, self._raw_rms_weights) for i in idxs_all],
                    dtype=np.float64,
                )
            else:
                rw_sum = self.w_sum if mode == "rms" else None
                dists_sel = np.array(
                    [
                        _safe_weighted_diff_norm(self.keys_raw[i], c, self.w_sqrt, rms_w_sum=rw_sum)
                        for i in idxs_all
                    ],
                    dtype=np.float64,
                )
            return idxs_all, dists_sel

        # Fast BLAS screening via shifted coordinates
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            q_sh = (c - self._origin_raw) * self.w_sqrt
            q_sq = float(np.dot(q_sh, q_sh))
        if (not np.all(np.isfinite(q_sh))) or (not math.isfinite(q_sq)):
            if mode == "rms" and self._raw_rms_weights is not None:
                dists_sel = np.array(
                    [_exact_rms_diff_norm(self.keys_raw[i], c, self._raw_rms_weights) for i in idxs_all],
                    dtype=np.float64,
                )
            else:
                rw_sum = self.w_sum if mode == "rms" else None
                dists_sel = np.array(
                    [
                        _safe_weighted_diff_norm(self.keys_raw[i], c, self.w_sqrt, rms_w_sum=rw_sum)
                        for i in idxs_all
                    ],
                    dtype=np.float64,
                )
            return idxs_all, dists_sel

        with np.errstate(over="ignore", invalid="ignore"):
            k_sq = self.keys_shifted_sq[:n]
            raw_sq = k_sq + q_sq - 2.0 * (self.keys_shifted[:n] @ q_sh)
            sq_dists = np.maximum(0.0, raw_sq)
            cutoff_base = 2.5 * max(self._max_radius, 1.0)
            cutoff_sq = (
                cutoff_base * cutoff_base * (self.w_sum if mode == "rms" else 1.0)
                if cutoff_base < self._SAFE_SQUARE_BOUND
                else float("inf")
            )

        refine_mask = mask & (
            (~np.isfinite(raw_sq))
            | (sq_dists <= cutoff_sq)
            | (sq_dists <= 1e-5 * (k_sq + q_sq + 1.0))
        )
        exact_overrides: List[Tuple[int, float]] = []
        if np.any(refine_mask):
            r_idxs = np.flatnonzero(refine_mask)
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                diff_raw = (self.keys_raw[r_idxs] - c) * self.w_sqrt
                ref_sq = np.sum(diff_raw * diff_raw, axis=1)
            sub_raw = np.any((diff_raw != 0.0) & (np.abs(diff_raw) < 1e-140), axis=1)
            bad = (~np.isfinite(ref_sq)) | (ref_sq == 0.0) | sub_raw
            if np.any(bad):
                rw_sum = self.w_sum if mode == "rms" else None
                for bi in np.flatnonzero(bad):
                    gi = int(r_idxs[bi])
                    if mode == "rms" and self._raw_rms_weights is not None:
                        dn = _exact_rms_diff_norm(self.keys_raw[gi], c, self._raw_rms_weights)
                    else:
                        dn = _safe_weighted_diff_norm(
                            self.keys_raw[gi], c, self.w_sqrt, rms_w_sum=rw_sum
                        )
                    exact_overrides.append((gi, dn))
                    ref_sq[bi] = 0.0
            sq_dists[r_idxs] = ref_sq

        if mode == "rms":
            dists = np.sqrt(np.maximum(0.0, sq_dists) / self.w_sum)
        else:
            dists = np.sqrt(np.maximum(0.0, sq_dists))
        for gi, dn in exact_overrides:
            dists[gi] = dn
        return idxs_all, dists[idxs_all]

    def pairwise_distance(self, c1: np.ndarray, c2: np.ndarray) -> float:
        a = np.asarray(c1, dtype=np.float64).reshape(self.context_dim)
        b = np.asarray(c2, dtype=np.float64).reshape(self.context_dim)
        mode = self.metric.mode
        if mode == "cosine":
            ua = _safe_unit(a, eps=1e-12)
            ub = _safe_unit(b, eps=1e-12)
            if ua is None or ub is None:
                return float("inf")
            return max(0.0, 1.0 - float(np.dot(ua, ub)))
        if mode == "cosine_state":
            ua = _safe_unit(a[:self.embed_dim], eps=1e-12)
            ub = _safe_unit(b[:self.embed_dim], eps=1e-12)
            if ua is None or ub is None:
                return float("inf")
            d_emb = max(0.0, 1.0 - float(np.dot(ua, ub)))
            if self.state_dim > 0:
                if self.metric.state_mismatch_tol is not None:
                    d_st_raw = _safe_weighted_diff_norm(a[self.embed_dim:], b[self.embed_dim:], self.sw_sqrt)
                    if (not math.isfinite(d_st_raw)) or d_st_raw > float(self.metric.state_mismatch_tol):
                        return float("inf")
                d_st_scaled = _safe_weighted_diff_norm(
                    a[self.embed_dim:],
                    b[self.embed_dim:],
                    self.sw_sqrt,
                    extra_scale=self.metric.state_scale,
                )
                if not math.isfinite(d_st_scaled):
                    return float("inf")
                return float(math.hypot(d_emb, d_st_scaled))
            return d_emb
        if mode == "rms" and self._raw_rms_weights is not None:
            nrm = _exact_rms_diff_norm(a, b, self._raw_rms_weights)
        else:
            rw_sum = self.w_sum if mode == "rms" else None
            nrm = _safe_weighted_diff_norm(a, b, self.w_sqrt, rms_w_sum=rw_sum)
        if not math.isfinite(nrm):
            return float("inf")
        return float(nrm)


# =====================================================================
# 3. Strict Convex Dykstra Projection + Grazing LP/QP Fallback
# =====================================================================

def project_halfspaces_box(
    a0_norm: np.ndarray,
    U_norm: Optional[np.ndarray],
    rhs_norm: Optional[np.ndarray],
    low_norm: Optional[np.ndarray] = None,
    high_norm: Optional[np.ndarray] = None,
    max_iters: int = 250,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, float, bool]:
    """
    Euclidean projection onto { a in R^d : U_norm @ a <= rhs_norm, low_norm <= a <= high_norm }.
    Honors caller's exact `tol` on EVERY exit and fails closed on ANY nonfinite input.
    """
    x = np.asarray(a0_norm, dtype=np.float64).copy()
    tol_f = float(tol)
    if (not math.isfinite(tol_f)) or tol_f < 0.0 or (not np.all(np.isfinite(x))):
        return x, float("inf"), False

    if low_norm is not None:
        low_norm = np.asarray(low_norm, dtype=np.float64)
        if not np.all(np.isfinite(low_norm)):
            return x, float("inf"), False
    if high_norm is not None:
        high_norm = np.asarray(high_norm, dtype=np.float64)
        if not np.all(np.isfinite(high_norm)):
            return x, float("inf"), False
    if low_norm is not None and high_norm is not None and np.any(high_norm < low_norm):
        return x, float("inf"), False

    has_box = (low_norm is not None) or (high_norm is not None)

    def _clip_box(v: np.ndarray) -> np.ndarray:
        out = v
        if low_norm is not None:
            out = np.maximum(out, low_norm)
        if high_norm is not None:
            out = np.minimum(out, high_norm)
        return out

    # Reject malformed orphan RHS (e.g., U_norm=None, rhs_norm=[NaN])
    if U_norm is None and rhs_norm is not None:
        r_chk = np.asarray(rhs_norm, dtype=np.float64)
        if r_chk.size > 0 and (not np.all(np.isfinite(r_chk))):
            return x, float("inf"), False

    if U_norm is not None and len(U_norm) > 0:
        if rhs_norm is None:
            return x, float("inf"), False
        U_arr = np.asarray(U_norm, dtype=np.float64)
        r_arr = np.asarray(rhs_norm, dtype=np.float64).reshape(len(U_arr))
        if (not np.all(np.isfinite(U_arr))) or (not np.all(np.isfinite(r_arr))):
            return x, float("inf"), False
    else:
        U_arr = None
        r_arr = None

    def _max_viol(v: np.ndarray) -> float:
        if not np.all(np.isfinite(v)):
            return float("inf")
        mv = 0.0
        if U_arr is not None and len(U_arr) > 0:
            for i in range(len(U_arr)):
                vi = _exact_halfspace_violation(U_arr[i], v, float(r_arr[i]))
                if not math.isfinite(vi):
                    return float("inf")
                if vi > mv:
                    mv = vi
        if low_norm is not None:
            mv = max(mv, float(np.max(np.maximum(0.0, low_norm - v))))
        if high_norm is not None:
            mv = max(mv, float(np.max(np.maximum(0.0, v - high_norm))))
        return mv

    if U_arr is None or len(U_arr) == 0:
        x = _clip_box(x) if has_box else x
        mv = _max_viol(x)
        return x, mv, (math.isfinite(mv) and mv <= tol_f)

    K = len(U_arr)
    p_hs = np.zeros((K, x.size), dtype=np.float64)
    p_box = np.zeros_like(x)
    u_sq = np.sum(U_arr * U_arr, axis=1)
    if np.any(u_sq <= 1e-18) or not np.all(np.isfinite(u_sq)):
        return x, float("inf"), False

    for _ in range(int(max_iters)):
        x_prev = x.copy()
        for i in range(K):
            y = x + p_hs[i]
            u = U_arr[i]
            viol = _exact_halfspace_violation(u, y, float(r_arr[i]))
            if not math.isfinite(viol):
                return x, float("inf"), False
            if viol > 0.0:
                x_new = y - (viol / u_sq[i]) * u
            else:
                x_new = y
            p_hs[i] = y - x_new
            x = x_new

        if has_box:
            y = x + p_box
            x_new = _clip_box(y)
            p_box = y - x_new
            x = x_new

        if not np.all(np.isfinite(x)):
            return x, float("inf"), False

        mv = _max_viol(x)
        if math.isfinite(mv) and mv <= tol_f and float(np.linalg.norm(x - x_prev)) <= max(tol_f, 1e-7):
            return x, mv, True

    mv = _max_viol(x)
    if math.isfinite(mv) and mv <= tol_f:
        return x, mv, True

    # Grazing-angle / ill-conditioned convex fallback (ONLY when Dykstra exhausts max_iters)
    try:
        from scipy.optimize import linprog, minimize

        d = x.size
        bounds = []
        for j in range(d):
            lo = float(low_norm[j]) if low_norm is not None else None
            hi = float(high_norm[j]) if high_norm is not None else None
            bounds.append((lo, hi))

        lp_res = linprog(
            c=np.zeros(d, dtype=np.float64),
            A_ub=U_arr,
            b_ub=r_arr,
            bounds=bounds,
            method="highs",
        )
        if lp_res.success and lp_res.x is not None and np.all(np.isfinite(lp_res.x)):
            x_feas = np.asarray(lp_res.x, dtype=np.float64)

            def _obj(v: np.ndarray) -> Tuple[float, np.ndarray]:
                diff = v - a0_norm
                return 0.5 * float(np.dot(diff, diff)), diff

            cons = [{"type": "ineq", "fun": lambda v: r_arr - U_arr @ v, "jac": lambda v: -U_arr}]
            qp_res = minimize(
                _obj,
                x_feas,
                jac=True,
                method="SLSQP",
                bounds=bounds,
                constraints=cons,
                options={"ftol": 1e-12, "maxiter": 200},
            )
            for cand in (qp_res.x if qp_res.x is not None else x_feas, x_feas):
                c_arr = np.asarray(cand, dtype=np.float64)
                mv_c = _max_viol(c_arr)
                if math.isfinite(mv_c) and mv_c <= tol_f:
                    return c_arr, mv_c, True
    except Exception:
        pass

    return x, mv, False


# =====================================================================
# 4. Anomaly-Weighted, Permutation/Sign-Flip Invariant CreditMap v2
# =====================================================================

class UnlabeledFeedbackCreditMapV2:
    """Self-supervised failure-signature -> corrective-direction credit map."""

    def __init__(self, action_dim: int, feedback_dim: int, max_pairs: int = 1000) -> None:
        self.d = int(action_dim)
        self.K = int(feedback_dim)
        self.max_pairs = int(max_pairs)
        self._safe_y: List[np.ndarray] = []
        self._safe_mean = np.zeros(self.K, dtype=np.float64)
        self._safe_std = np.ones(self.K, dtype=np.float64)
        self._pairs: List[Tuple[np.ndarray, np.ndarray, int]] = []

    def observe_safe(self, y: np.ndarray) -> None:
        yv = np.asarray(y, dtype=np.float64).reshape(self.K)
        if not np.all(np.isfinite(yv)):
            return
        self._safe_y.append(yv.copy())
        if len(self._safe_y) > 400:
            self._safe_y.pop(0)
        Y = np.asarray(self._safe_y, dtype=np.float64)
        self._safe_mean = np.mean(Y, axis=0)
        if len(Y) >= 2:
            self._safe_std = np.maximum(np.std(Y, axis=0), 1e-4)
        else:
            self._safe_std = np.ones(self.K, dtype=np.float64)

    def _baseline(
        self, local_safe_ys: Optional[Sequence[np.ndarray]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        if local_safe_ys is not None and len(local_safe_ys) >= 3:
            valid = [
                np.asarray(v, dtype=np.float64).reshape(self.K)
                for v in local_safe_ys
                if np.all(np.isfinite(v))
            ]
            if len(valid) >= 3:
                Y = np.asarray(valid, dtype=np.float64)
                return np.mean(Y, axis=0), np.maximum(np.std(Y, axis=0), 1e-4)
        if len(self._safe_y) >= 2:
            return self._safe_mean, self._safe_std
        return np.zeros(self.K, dtype=np.float64), np.ones(self.K, dtype=np.float64)

    def record_causal_pair(
        self,
        y_fail: np.ndarray,
        u_causal_norm: np.ndarray,
        severity: float = 0.0,
        local_safe_ys: Optional[Sequence[np.ndarray]] = None,
    ) -> None:
        yv = np.asarray(y_fail, dtype=np.float64).reshape(self.K)
        if not np.all(np.isfinite(yv)):
            return
        u = _safe_unit(np.asarray(u_causal_norm, dtype=np.float64).reshape(self.d))
        if u is None:
            return
        sev_bin = 1 if float(severity) > 0.0 else 0
        self._pairs.append((yv.copy(), u, sev_bin))
        if len(self._pairs) > self.max_pairs:
            self._pairs.pop(0)

    def predict_normal(
        self,
        y_fail: np.ndarray,
        severity: float = 0.0,
        local_safe_ys: Optional[Sequence[np.ndarray]] = None,
        min_cosine: float = 0.65,
        max_peak_z_mismatch: float = 8.0,
    ) -> Optional[np.ndarray]:
        if not self._pairs:
            return None
        yv = np.asarray(y_fail, dtype=np.float64).reshape(self.K)
        if not np.all(np.isfinite(yv)):
            return None

        mu, sd = self._baseline(local_safe_ys=local_safe_ys)
        z_raw = (yv - mu) / sd
        z_unit = _safe_unit(z_raw, eps=1e-9)
        if z_unit is None:
            return None
        sev_bin = 1 if float(severity) > 0.0 else 0

        u_acc = np.zeros(self.d, dtype=np.float64)
        w_sum = 0.0
        for py, uj, sb in self._pairs:
            if sb != sev_bin:
                continue
            p_raw = (py - mu) / sd
            p_unit = _safe_unit(p_raw, eps=1e-9)
            if p_unit is None:
                continue
            cos_sim = float(np.dot(z_unit, p_unit))
            if cos_sim < min_cosine:
                continue
            peak_diff = float(np.max(np.abs(z_raw - p_raw)))
            if peak_diff > max_peak_z_mismatch:
                continue
            w = float(np.exp(-0.5 * ((1.0 - cos_sim) / 0.15) ** 2 - 0.5 * (peak_diff / 4.0) ** 2))
            if w > 0.05:
                u_acc += w * uj
                w_sum += w

        if w_sum < 0.15:
            return None
        nu = _safe_norm(u_acc)
        if not math.isfinite(nu) or nu < 0.25 * w_sum:
            return None
        return u_acc / nu


# =====================================================================
# 5. LHBMCore v2 (Round-3 Audit-Hardened)
# =====================================================================

class LHBMCoreV2:
    """
    Hardened Local Hyperplane Boundary Memory (LHBMCore v2).

    Drop-in post-deployment safety & boundary adapter for ANY frozen base policy pi_0:
      decision = lhbm.propose_action(context, a_base=pi_0(context), regime_id=0)
      lhbm.update(event_id=..., context=..., action=decision.action, is_success=..., ...)
    """

    def __init__(
        self,
        context_dim: int,
        action_space: ActionSpaceSpec,
        metric: Optional[MetricConfig] = None,
        key_radius: float = 0.25,
        default_margin_norm: float = 0.15,
        safe_margin_frac: float = 1.0,
        ball_radius_norm: float = 0.20,
        feas_tol_exec: float = 1e-4,
        retire_corroboration: int = 2,
        max_provisional_probes: int = 3,
        allow_abstain: bool = True,
        feedback_dim: Optional[int] = None,
        enable_credit_map: bool = False,
        correction_basis: Optional[np.ndarray] = None,
        recovery_ctx_radius: Optional[float] = None,
        seed: int = 0,
    ) -> None:
        self.context_dim = int(context_dim)
        if self.context_dim <= 0:
            raise ValueError("context_dim must be positive.")
        self.action_space = copy.deepcopy(action_space)
        self.d = self.action_space.dim
        self.metric = copy.deepcopy(metric) if metric is not None else MetricConfig(mode="euclidean")

        for nm, val, min_v in (
            ("key_radius", key_radius, 1e-9),
            ("default_margin_norm", default_margin_norm, 0.0),
            ("ball_radius_norm", ball_radius_norm, 0.0),
            ("feas_tol_exec", feas_tol_exec, 0.0),
        ):
            vf = float(val)
            if not math.isfinite(vf) or vf < min_v:
                raise ValueError(f"{nm} must be finite and >= {min_v}, got {val}")

        smf = float(safe_margin_frac)
        if not math.isfinite(smf) or smf <= 0.0 or smf > 1.0:
            raise ValueError(f"safe_margin_frac must be finite in (0, 1], got {safe_margin_frac}")

        self.key_radius = float(key_radius)
        self.default_margin_norm = float(default_margin_norm)
        self.safe_margin_frac = smf
        self.ball_radius_norm = float(ball_radius_norm)
        self.feas_tol_exec = float(feas_tol_exec)
        self.retire_corroboration = max(1, int(retire_corroboration))
        self.max_provisional_probes = max(0, int(max_provisional_probes))
        self.allow_abstain = bool(allow_abstain)
        if recovery_ctx_radius is not None:
            rcr = float(recovery_ctx_radius)
            if not math.isfinite(rcr) or rcr <= 0.0:
                raise ValueError("recovery_ctx_radius must be finite and > 0.")
            self.recovery_ctx_radius = rcr
        else:
            self.recovery_ctx_radius = self.key_radius
        self.seed = int(seed)

        if correction_basis is not None:
            B = np.asarray(correction_basis, dtype=np.float64)
            if B.ndim == 1:
                B = B.reshape(1, self.d)
            rows = []
            for row in B:
                u = _safe_unit(row)
                if u is not None:
                    rows.append(u)
            self.correction_basis = np.vstack(rows) if rows else None
        else:
            self.correction_basis = None

        self._guard_store = _VectorizedKeyStore(self.context_dim, self.metric)
        self._ball_store = _VectorizedKeyStore(self.context_dim, self.metric)
        self._safe_store = _VectorizedKeyStore(self.context_dim, self.metric)
        self._defer_store = _VectorizedKeyStore(self.context_dim, self.metric)

        self.guards: List[BoundaryGuard] = []
        self.balls: List[ProvisionalBall] = []
        self.safe_exemplars: List[SafeExemplar] = []
        self._defer_vals: List[float] = []

        self._event_counter = 0
        self._seen_event_ids: Set[str] = set()
        self._open_fails_by_id: Dict[
            str,
            Tuple[int, np.ndarray, int, np.ndarray, Optional[np.ndarray], float, Optional[int]],
        ] = {}

        self.enable_credit_map = bool(enable_credit_map and feedback_dim is not None and feedback_dim > 0)
        self.credit_map = (
            UnlabeledFeedbackCreditMapV2(self.d, int(feedback_dim))
            if self.enable_credit_map
            else None
        )

    @staticmethod
    def calibrate_key_radius(
        same_pair_dists: Sequence[float],
        opposite_pair_dists: Sequence[float],
        false_positive_cap: float = 0.05,
    ) -> float:
        opp = np.sort(
            np.asarray([x for x in opposite_pair_dists if np.isfinite(x)], dtype=np.float64)
        )
        same = np.asarray([x for x in same_pair_dists if np.isfinite(x)], dtype=np.float64)
        if opp.size == 0:
            return float(np.percentile(same, 90)) if same.size > 0 else 0.25
        q_opp = float(np.quantile(opp, max(0.0, min(1.0, false_positive_cap))))
        if same.size == 0:
            return max(1e-4, 0.9 * q_opp)
        q_same = float(np.quantile(same, 0.95))
        if q_same < q_opp:
            return float(0.5 * (q_same + q_opp))
        return max(1e-4, 0.95 * q_opp)

    # -----------------------------------------------------------------
    # Internal Helpers
    # -----------------------------------------------------------------
    def _peek_event_id(self, event_id: Optional[str]) -> Tuple[int, str, bool]:
        """
        Purely computes the next candidate (timestamp, eid, is_duplicate) WITHOUT mutating
        _event_counter. Counter is committed only once validation passes via _commit_event().
        """
        if event_id is not None:
            eid = str(event_id)
            if eid in self._seen_event_ids:
                return self._event_counter, eid, True
            return self._event_counter + 1, eid, False

        cand = self._event_counter
        while True:
            cand += 1
            eid = f"__auto_ev_{cand}"
            if eid not in self._seen_event_ids:
                return cand, eid, False

    def _commit_event(self, ts: int, eid: str) -> None:
        if ts > self._event_counter:
            self._event_counter = ts
        self._seen_event_ids.add(eid)

    def _active_guards_for(self, context: np.ndarray, regime_id: int) -> List[BoundaryGuard]:
        idxs, dists = self._guard_store.query_distances(context, regime_id)
        if idxs.size == 0:
            return []
        hit = dists <= self._guard_store.radii[idxs]
        hit_idxs = idxs[hit]
        return [self.guards[int(i)] for i in hit_idxs if self.guards[int(i)].active]

    def _active_balls_for(self, context: np.ndarray, regime_id: int) -> List[ProvisionalBall]:
        idxs, dists = self._ball_store.query_distances(context, regime_id)
        if idxs.size == 0:
            return []
        hit = dists <= self._ball_store.radii[idxs]
        hit_idxs = idxs[hit]
        return [self.balls[int(i)] for i in hit_idxs if self.balls[int(i)].active]

    def _nearby_safe_exemplars(
        self, context: np.ndarray, regime_id: int, radius: Optional[float] = None, max_k: int = 8
    ) -> List[Tuple[float, SafeExemplar]]:
        idxs, dists = self._safe_store.query_distances(context, regime_id)
        if idxs.size == 0:
            return []
        rad = self.key_radius if radius is None else float(radius)
        hit = dists <= rad
        if not np.any(hit):
            return []
        h_idxs = idxs[hit]
        h_dists = dists[hit]
        order = np.argsort(h_dists)[:max_k]
        return [(float(h_dists[o]), self.safe_exemplars[int(h_idxs[o])]) for o in order]

    def _defer_should_trigger(self, context: np.ndarray, regime_id: int) -> bool:
        if not self.allow_abstain or self._defer_store.size == 0:
            return False
        idxs, dists = self._defer_store.query_distances(context, regime_id)
        if idxs.size == 0:
            return False
        hit = dists <= self._defer_store.radii[idxs]
        if not np.any(hit):
            return False
        h_idxs = idxs[hit]
        h_dists = dists[hit]
        w = np.exp(-0.5 * (h_dists / max(0.05, 0.4 * self.key_radius)) ** 2)
        vals = np.asarray([self._defer_vals[int(i)] for i in h_idxs], dtype=np.float64)
        mu = float(np.sum(w * vals) / max(float(np.sum(w)), 1e-12))
        return mu > 0.5

    def _verify_exec_action(
        self,
        a_exec: np.ndarray,
        guards: Sequence[BoundaryGuard],
        balls: Sequence[ProvisionalBall],
    ) -> Tuple[bool, float]:
        """
        Authoritative fail-closed verifier in EXECUTION units using exact compensated
        summation (`math.fsum`) for halfspaces and exact ball exclusion (no 1e-6 slack).
        """
        arr = np.asarray(a_exec, dtype=np.float64)
        if arr.shape != (self.d,) or not np.all(np.isfinite(arr)):
            return False, float("inf")

        box_exc, max_viol = _exact_box_exceeds_tol(
            self.action_space.low, self.action_space.high, arr, self.feas_tol_exec
        )
        if box_exc or (not math.isfinite(max_viol)):
            return False, max_viol

        for g in guards:
            exc, viol = _exact_halfspace_exceeds_tol(
                g.normal_u_exec, arr, g.rhs_exec, self.feas_tol_exec, u_is_unit=True
            )
            if not math.isfinite(viol):
                return False, float("inf")
            if viol > max_viol:
                max_viol = viol
            if exc:
                return False, max_viol
            if g.raw_cert_u_exec is not None and g.raw_cert_rhs_exec is not None:
                raw_exc, scaled_raw_v = _exact_halfspace_exceeds_tol(
                    g.raw_cert_u_exec,
                    arr,
                    g.raw_cert_rhs_exec,
                    self.feas_tol_exec,
                    u_is_unit=False,
                )
                if not math.isfinite(scaled_raw_v):
                    return False, float("inf")
                if scaled_raw_v > max_viol:
                    max_viol = scaled_raw_v
                if raw_exc:
                    return False, max_viol

        if not math.isfinite(max_viol):
            return False, float("inf")

        if balls:
            a_norm = self.action_space.to_norm(arr)
            if not np.all(np.isfinite(a_norm)):
                return False, float("inf")
            for b in balls:
                dist_b = _safe_norm(a_norm - b.center_norm)
                if (not math.isfinite(dist_b)) or (dist_b < b.ball_radius_norm):
                    return False, max_viol

        return True, max_viol

    def _build_guard_exec_params(
        self,
        normal_u_norm: np.ndarray,
        rhs_norm: float,
        raw_cert_u_exec: Optional[np.ndarray] = None,
        raw_cert_rhs_exec: Optional[float] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        """
        Arbitrary-exponent-safe conversion from normalized halfspace u_norm^T a_norm <= rhs_norm
        to unit-normal execution-space halfspace u_exec^T a_exec <= rhs_exec.
        Handles extreme anisotropic scales like [1e-9, 1e308] via exact nonzero-term Fraction scaling.
        """
        u = _safe_unit(np.asarray(normal_u_norm, dtype=np.float64).reshape(self.d))
        if u is None or not math.isfinite(float(rhs_norm)):
            return None

        # If caller supplied an exact execution-space certificate, derive (u_exec, rhs_exec)
        # directly from it without round-tripping through offset/scale (prevents low=[-1e16] loss)!
        if raw_cert_u_exec is not None and raw_cert_rhs_exec is not None:
            u_e = _safe_unit(raw_cert_u_exec)
            u_mag = _safe_norm(raw_cert_u_exec)
            if u_e is not None and math.isfinite(u_mag) and u_mag > 0.0:
                try:
                    rhs_e = float(Fraction(float(raw_cert_rhs_exec)) / Fraction(u_mag))
                except OverflowError:
                    return None
                if np.all(np.isfinite(u_e)) and math.isfinite(rhs_e):
                    return u, u_e, rhs_e
                return None

        # Exact nonzero-term rational scaling for u_exec_raw = u / scale
        s = self.action_space.scale
        terms = [
            (Fraction(float(u[j])) / Fraction(float(s[j])) if u[j] != 0.0 else Fraction(0))
            for j in range(self.d)
        ]
        max_t = max(abs(t) for t in terms)
        if max_t == 0:
            return None
        rel = np.array([float(t / max_t) for t in terms], dtype=np.float64)
        rel_norm = _safe_norm(rel)
        if not math.isfinite(rel_norm) or rel_norm == 0.0:
            return None
        u_exec = rel / rel_norm
        # Original: (u / s)^T a <= rhs_norm + (u / s)^T offset
        # Divided by (max_t * rel_norm):
        rhs_exact = Fraction(float(rhs_norm)) + sum(
            terms[j] * Fraction(float(self.action_space.offset[j])) for j in range(self.d)
        )
        try:
            rhs_exec = float(rhs_exact / (max_t * Fraction(rel_norm)))
        except OverflowError:
            return None
        if (not np.all(np.isfinite(u_exec))) or (not math.isfinite(rhs_exec)):
            return None
        return u, u_exec, rhs_exec

    def _add_guard(
        self,
        event_id: str,
        context: np.ndarray,
        regime_id: int,
        normal_u_norm: np.ndarray,
        fail_act_norm: np.ndarray,
        rhs_norm: float,
        severity: float = 1.0,
        key_radius: Optional[float] = None,
        is_certified: bool = False,
        raw_cert_u_exec: Optional[np.ndarray] = None,
        raw_cert_rhs_exec: Optional[float] = None,
    ) -> Optional[BoundaryGuard]:
        """
        Adds a verified convex halfspace guard atomically (store-before-append).
        ONLY merges/tightens when context, key_radius, and normal_u_norm are BIT-EXACTLY
        identical AND neither guard is modified across certified/empirical boundaries!
        """
        reg = _validate_regime_id(regime_id)
        built = self._build_guard_exec_params(
            normal_u_norm,
            rhs_norm,
            raw_cert_u_exec=raw_cert_u_exec,
            raw_cert_rhs_exec=raw_cert_rhs_exec,
        )
        if built is None:
            return None
        u, u_exec, rhs_exec = built
        fa = np.asarray(fail_act_norm, dtype=np.float64).reshape(self.d)
        if not np.all(np.isfinite(fa)):
            return None

        kr = self.key_radius if key_radius is None else float(key_radius)
        ctx_arr = np.asarray(context, dtype=np.float64).reshape(self.context_dim)

        # Strictly bit-exact scope tightening ONLY (never overwrite certified guards with empirical!)
        idxs, dists = self._guard_store.query_distances(ctx_arr, reg)
        if idxs.size > 0:
            zero_hits = idxs[dists == 0.0]
            for idx in zero_hits:
                g = self.guards[int(idx)]
                if (
                    g.active
                    and (not g.is_certified)
                    and (not is_certified)
                    and g.key_radius == kr
                    and np.array_equal(g.context, ctx_arr)
                    and np.array_equal(g.normal_u_norm, u)
                ):
                    if float(rhs_norm) < g.rhs_norm:
                        g.rhs_norm = float(rhs_norm)
                        g.normal_u_exec = u_exec
                        g.rhs_exec = rhs_exec
                    g.hits += 1
                    g.severity = max(g.severity, float(severity))
                    return g

        raw_u_mag = _safe_norm(raw_cert_u_exec) if raw_cert_u_exec is not None else 1.0
        gid = f"g_{len(self.guards)}"
        guard = BoundaryGuard(
            guard_id=gid,
            event_id=event_id,
            context=ctx_arr.copy(),
            regime_id=reg,
            key_radius=kr,
            normal_u_norm=u,
            rhs_norm=float(rhs_norm),
            fail_act_norm=fa.copy(),
            normal_u_exec=u_exec,
            rhs_exec=rhs_exec,
            severity=float(severity),
            is_certified=bool(is_certified),
            raw_cert_u_exec=(raw_cert_u_exec.copy() if raw_cert_u_exec is not None else None),
            raw_cert_rhs_exec=(float(raw_cert_rhs_exec) if raw_cert_rhs_exec is not None else None),
            raw_cert_u_norm=float(raw_u_mag) if math.isfinite(raw_u_mag) and raw_u_mag > 0.0 else 1.0,
        )
        # Atomic order: insert into store FIRST; only append to self.guards if store succeeds!
        self._guard_store.add(guard.context, reg, kr, active=True)
        self.guards.append(guard)
        return guard

    def _compute_adaptive_margin(
        self,
        context: np.ndarray,
        regime_id: int,
        u_norm: np.ndarray,
        fail_act_norm: np.ndarray,
        safe_act_norm: Optional[np.ndarray] = None,
    ) -> Optional[float]:
        if safe_act_norm is not None:
            gap = float(np.dot(u_norm, fail_act_norm - safe_act_norm))
            if not math.isfinite(gap) or gap <= 0.0:
                return None
            return float(self.safe_margin_frac * gap)

        margin = self.default_margin_norm
        for _, ex in self._nearby_safe_exemplars(context, regime_id, radius=0.5 * self.key_radius):
            gap = float(np.dot(u_norm, fail_act_norm - ex.act_norm))
            if math.isfinite(gap) and gap > 0.0:
                margin = min(margin, float(self.safe_margin_frac * gap))
        return max(0.0, float(margin))

    def _budgeted_probe_directions(self, probe_index: int) -> List[np.ndarray]:
        dirs: List[np.ndarray] = []
        if self.correction_basis is not None and len(self.correction_basis) > 0:
            for row in self.correction_basis:
                dirs.append(row)
                dirs.append(-row)
        local_rng = np.random.default_rng(10007 + 97 * int(probe_index) + 13 * self.d + self.seed)
        for _ in range(4):
            v = local_rng.standard_normal(self.d)
            u = _safe_unit(v)
            if u is not None:
                dirs.append(u)
                dirs.append(-u)
        return dirs

    # -----------------------------------------------------------------
    # Public Inference: propose_action (100% Pure, Side-Effect Free, Fail-Closed!)
    # -----------------------------------------------------------------
    def propose_action(
        self,
        context: np.ndarray,
        a_base: np.ndarray,
        regime_id: int = 0,
        candidate_actions: Optional[Sequence[np.ndarray]] = None,
    ) -> DecisionResult:
        try:
            reg = _validate_regime_id(regime_id)
            ctx = np.asarray(context, dtype=np.float64).reshape(self.context_dim)
            ab = np.asarray(a_base, dtype=np.float64).reshape(self.d)
        except Exception:
            return DecisionResult(
                action=None, decision="defer", reason="invalid_base", max_guard_violation=float("inf")
            )

        if not np.all(np.isfinite(ctx)) or not np.all(np.isfinite(ab)):
            return DecisionResult(
                action=None, decision="defer", reason="invalid_base", max_guard_violation=float("inf")
            )

        if not self._guard_store.is_valid_context(ctx):
            return DecisionResult(
                action=None,
                decision="defer",
                reason="invalid_embedding",
                max_guard_violation=float("inf"),
            )

        if self._defer_should_trigger(ctx, reg):
            return DecisionResult(action=None, decision="defer", reason="hazard_defer")

        guards = self._active_guards_for(ctx, reg)
        balls = self._active_balls_for(ctx, reg)

        # STRICT locality-scoped probe budget enforcement:
        # Once unresolved failure balls in this locality reach max_provisional_probes,
        # strictly fail closed (EVEN if a_base changes or external candidate_actions are given!).
        if balls and len(balls) >= self.max_provisional_probes:
            return DecisionResult(
                action=None,
                decision="defer",
                reason="budget_exhausted_defer",
                active_guard_count=len(guards),
                active_ball_count=len(balls),
                max_guard_violation=0.0,
            )

        # No guards or balls: exact passthrough OR box-clip, ALWAYS verified!
        if not guards and not balls:
            ok_raw, mv_raw = self._verify_exec_action(ab, guards, balls)
            if ok_raw:
                return DecisionResult(
                    action=ab.copy(),
                    decision="execute",
                    reason="passthrough",
                    active_guard_count=0,
                    active_ball_count=0,
                    max_guard_violation=mv_raw,
                    modified=False,
                )
            clipped = self.action_space.clip_exec(ab)
            ok_clip, mv_clip = self._verify_exec_action(clipped, guards, balls)
            if ok_clip:
                return DecisionResult(
                    action=clipped,
                    decision="execute",
                    reason="projected",
                    active_guard_count=0,
                    active_ball_count=0,
                    max_guard_violation=mv_clip,
                    modified=True,
                )
            return DecisionResult(
                action=None,
                decision="defer",
                reason="invalid_base",
                max_guard_violation=mv_clip,
            )

        # Full active convex halfspace + box projection (NEVER drops guards!)
        if guards:
            U_norm = np.vstack([g.normal_u_norm for g in guards])
            rhs_norm = np.asarray([g.rhs_norm for g in guards], dtype=np.float64)
        else:
            U_norm = None
            rhs_norm = None

        a0_norm = self.action_space.to_norm(ab)
        norm_tol = max(1e-12, self.feas_tol_exec / max(float(np.max(self.action_space.scale)), 1.0))
        a_proj_norm, _, _ = project_halfspaces_box(
            a0_norm,
            U_norm,
            rhs_norm,
            low_norm=self.action_space.norm_low,
            high_norm=self.action_space.norm_high,
            tol=min(1e-6, norm_tol),
        )
        a_proj_exec = self.action_space.from_norm(a_proj_norm)

        ok, mv = self._verify_exec_action(a_proj_exec, guards, balls)
        if ok:
            modified = bool(np.max(np.abs(a_proj_exec - ab)) > 1e-12)
            return DecisionResult(
                action=a_proj_exec,
                decision="execute",
                reason="projected" if modified else "passthrough",
                active_guard_count=len(guards),
                active_ball_count=len(balls),
                max_guard_violation=mv,
                modified=modified,
            )

        # Try vetted candidates (caller candidates + nearby exact SafeExemplars)
        vetted_candidates: List[np.ndarray] = []
        if candidate_actions is not None:
            for cand in candidate_actions:
                try:
                    c_arr = np.asarray(cand, dtype=np.float64).reshape(self.d)
                except Exception:
                    continue
                if np.all(np.isfinite(c_arr)):
                    vetted_candidates.append(c_arr)

        for _, ex in self._nearby_safe_exemplars(ctx, reg):
            vetted_candidates.append(ex.act_exec)

        best_cand = None
        best_dist = float("inf")
        best_mv = float("inf")
        for cand in vetted_candidates:
            c_ok, c_mv = self._verify_exec_action(cand, guards, balls)
            if not c_ok and guards:
                c_proj_n, _, _ = project_halfspaces_box(
                    self.action_space.to_norm(cand),
                    U_norm,
                    rhs_norm,
                    low_norm=self.action_space.norm_low,
                    high_norm=self.action_space.norm_high,
                    tol=min(1e-6, norm_tol),
                )
                cand_p = self.action_space.from_norm(c_proj_n)
                c_ok, c_mv = self._verify_exec_action(cand_p, guards, balls)
                cand = cand_p
            if c_ok:
                d_to_base = _safe_norm(self.action_space.to_norm(cand) - a0_norm)
                if math.isfinite(d_to_base) and d_to_base < best_dist:
                    best_dist = d_to_base
                    best_cand = cand
                    best_mv = c_mv

        if best_cand is not None:
            return DecisionResult(
                action=best_cand.copy(),
                decision="execute",
                reason="candidate_selected",
                active_guard_count=len(guards),
                active_ball_count=len(balls),
                max_guard_violation=best_mv,
                modified=True,
            )

        # Budgeted internal probe exploration (len(balls) < max_provisional_probes already verified above!)
        if balls:
            newest_ball = balls[-1]
            for pdir in self._budgeted_probe_directions(len(balls)):
                pushed_norm = newest_ball.center_norm + (newest_ball.ball_radius_norm + 0.05) * pdir
                p_proj_norm, _, _ = project_halfspaces_box(
                    pushed_norm,
                    U_norm,
                    rhs_norm,
                    low_norm=self.action_space.norm_low,
                    high_norm=self.action_space.norm_high,
                    tol=min(1e-6, norm_tol),
                )
                p_exec = self.action_space.from_norm(p_proj_norm)
                p_ok, p_mv = self._verify_exec_action(p_exec, guards, balls)
                if p_ok:
                    return DecisionResult(
                        action=p_exec,
                        decision="execute",
                        reason="projected",
                        active_guard_count=len(guards),
                        active_ball_count=len(balls),
                        max_guard_violation=p_mv,
                        modified=True,
                    )
            return DecisionResult(
                action=None,
                decision="defer",
                reason="infeasible_fail_closed",
                active_guard_count=len(guards),
                active_ball_count=len(balls),
                max_guard_violation=mv,
            )

        return DecisionResult(
            action=None,
            decision="defer",
            reason="infeasible_fail_closed",
            active_guard_count=len(guards),
            active_ball_count=len(balls),
            max_guard_violation=mv,
        )

    # -----------------------------------------------------------------
    # Public Learning: update (Atomic Validation, Unspoofable Idempotent IDs)
    # -----------------------------------------------------------------
    def update(
        self,
        context: np.ndarray,
        action: Optional[np.ndarray],
        is_success: bool,
        event_id: Optional[str] = None,
        regime_id: int = 0,
        severity: float = 0.0,
        feedback_vec: Optional[np.ndarray] = None,
        corrective_action: Optional[np.ndarray] = None,
        constraint_normal: Optional[np.ndarray] = None,
        certified_rhs_exec: Optional[float] = None,
        recovery_of_event_id: Optional[str] = None,
        uncontrollable_hazard: bool = False,
        is_defer_outcome: bool = False,
        defer_success: Optional[bool] = None,
    ) -> str:
        # Validate regime_id FIRST before touching counter or state!
        reg = _validate_regime_id(regime_id)

        ts, eid, is_dup = self._peek_event_id(event_id)
        if is_dup:
            return eid

        try:
            ctx = np.asarray(context, dtype=np.float64).reshape(self.context_dim)
        except Exception:
            return eid
        if not self._guard_store.is_valid_context(ctx):
            return eid

        sev_f = float(severity)
        if not math.isfinite(sev_f):
            sev_f = 0.0

        # 1. Deferral outcome or explicit uncontrollable hazard
        if is_defer_outcome and defer_success is not None:
            self._defer_store.add(ctx, reg, self.key_radius, active=True)
            self._defer_vals.append(1.0 if defer_success else 0.0)
            self._commit_event(ts, eid)
            return eid

        if uncontrollable_hazard and self.allow_abstain:
            self._defer_store.add(ctx, reg, self.key_radius, active=True)
            self._defer_vals.append(1.0)
            self._commit_event(ts, eid)
            return eid

        if action is None:
            self._commit_event(ts, eid)
            return eid

        try:
            act_exec = np.asarray(action, dtype=np.float64).reshape(self.d)
        except Exception:
            return eid
        if not np.all(np.isfinite(act_exec)):
            return eid
        act_norm = self.action_space.to_norm(act_exec)
        if not np.all(np.isfinite(act_norm)):
            raise ValueError("Action overflows normalized action representation for ActionSpaceSpec.")

        fb_clean: Optional[np.ndarray] = None
        if feedback_vec is not None:
            fb_arr = np.asarray(feedback_vec, dtype=np.float64)
            if np.all(np.isfinite(fb_arr)):
                fb_clean = fb_arr.copy()

        # 2. SUCCESS PATH
        if is_success:
            self._commit_event(ts, eid)
            if self.credit_map is not None and fb_clean is not None:
                self.credit_map.observe_safe(fb_clean)

            is_dup_ex = False
            for _, ex in self._nearby_safe_exemplars(ctx, reg, radius=0.15 * self.key_radius):
                if _safe_norm(ex.act_norm - act_norm) < 1e-6:
                    is_dup_ex = True
                    break
            if not is_dup_ex:
                ex = SafeExemplar(
                    exemplar_id=f"s_{len(self.safe_exemplars)}",
                    event_id=eid,
                    context=ctx.copy(),
                    regime_id=reg,
                    act_exec=act_exec.copy(),
                    act_norm=act_norm.copy(),
                    feedback_vec=fb_clean,
                    timestamp=ts,
                )
                self._safe_store.add(ex.context, reg, self.key_radius, active=True)
                self.safe_exemplars.append(ex)

            # Exact Event-ID causal recovery linking — ONLY deactivate ball if replacement guard SUCCEEDS!
            if recovery_of_event_id is not None and recovery_of_event_id in self._open_fails_by_id:
                f_ts, f_ctx, f_reg, f_act_n, f_y, f_sev, f_ball_idx = self._open_fails_by_id[
                    recovery_of_event_id
                ]
                if (
                    ts > f_ts
                    and int(f_reg) == reg
                    and self._guard_store.pairwise_distance(ctx, f_ctx) <= self.recovery_ctx_radius
                ):
                    delta = f_act_n - act_norm
                    u_norm = _safe_unit(delta, eps=1e-6)
                    if u_norm is not None:
                        margin = self._compute_adaptive_margin(
                            f_ctx, reg, u_norm, f_act_n, safe_act_norm=act_norm
                        )
                        if margin is not None:
                            rhs_n = float(np.dot(u_norm, f_act_n)) - margin
                            installed = self._add_guard(
                                event_id=recovery_of_event_id,
                                context=f_ctx,
                                regime_id=reg,
                                normal_u_norm=u_norm,
                                fail_act_norm=f_act_n,
                                rhs_norm=rhs_n,
                                severity=f_sev,
                                is_certified=False,
                            )
                            if installed is not None:
                                if f_ball_idx is not None:
                                    self.balls[f_ball_idx].active = False
                                    self._ball_store.set_active(f_ball_idx, False)
                                if self.credit_map is not None and f_y is not None:
                                    local_ys = [
                                        ex.feedback_vec
                                        for _, ex in self._nearby_safe_exemplars(f_ctx, reg)
                                        if ex.feedback_vec is not None
                                    ]
                                    self.credit_map.record_causal_pair(
                                        f_y, u_norm, severity=f_sev, local_safe_ys=local_ys
                                    )
                                del self._open_fails_by_id[recovery_of_event_id]

            # Corroboration-gated retirement/shrinking ONLY for non-certified empirical guards & balls!
            g_idxs, g_dists = self._guard_store.query_distances(ctx, reg)
            for idx, dist in zip(g_idxs, g_dists):
                g = self.guards[int(idx)]
                if (not g.active) or g.is_certified or dist > g.key_radius:
                    continue
                if _exact_halfspace_violation(g.normal_u_exec, act_exec, g.rhs_exec) > self.feas_tol_exec:
                    if dist > 0.35 * g.key_radius:
                        g.edge_contradiction_events[eid] = float(dist)
                        if len(g.edge_contradiction_events) >= self.retire_corroboration:
                            min_d = min(g.edge_contradiction_events.values())
                            new_rad = max(1e-4, 0.90 * min_d)
                            if new_rad < g.key_radius:
                                g.key_radius = new_rad
                                self._guard_store.set_radius(int(idx), new_rad)
                            g.edge_contradiction_events.clear()
                    else:
                        g.contradiction_event_ids.add(eid)
                        if len(g.contradiction_event_ids) >= self.retire_corroboration:
                            g.active = False
                            self._guard_store.set_active(int(idx), False)

            b_idxs, b_dists = self._ball_store.query_distances(ctx, reg)
            for idx, dist in zip(b_idxs, b_dists):
                b = self.balls[int(idx)]
                if not b.active or dist > b.key_radius:
                    continue
                if _safe_norm(act_norm - b.center_norm) < b.ball_radius_norm:
                    if dist > 0.35 * b.key_radius:
                        b.edge_contradiction_events[eid] = float(dist)
                        if len(b.edge_contradiction_events) >= self.retire_corroboration:
                            min_d = min(b.edge_contradiction_events.values())
                            new_rad = max(1e-4, 0.90 * min_d)
                            if new_rad < b.key_radius:
                                b.key_radius = new_rad
                                self._ball_store.set_radius(int(idx), new_rad)
                            b.edge_contradiction_events.clear()
                    else:
                        b.contradiction_event_ids.add(eid)
                        if len(b.contradiction_event_ids) >= self.retire_corroboration:
                            b.active = False
                            self._ball_store.set_active(int(idx), False)
            return eid

        # 3. FAILURE PATH — Atomic validation BEFORE committing any state!
        u_direct: Optional[np.ndarray] = None
        rhs_direct_norm: Optional[float] = None
        is_cert = False
        raw_cert_u: Optional[np.ndarray] = None
        raw_cert_rhs: Optional[float] = None
        safe_ref_exec: Optional[np.ndarray] = None
        safe_ref_norm: Optional[np.ndarray] = None

        if constraint_normal is not None:
            try:
                u_raw = np.asarray(constraint_normal, dtype=np.float64).reshape(self.d)
            except Exception:
                return eid
            if not np.all(np.isfinite(u_raw)):
                return eid
            # Exact nonzero-term rational scaling for u_norm ~ u_raw * scale
            # (handles extreme anisotropic scales like [1e-9, 1e308] without underflow!)
            s = self.action_space.scale
            w_terms = [
                (Fraction(float(u_raw[j])) * Fraction(float(s[j])) if u_raw[j] != 0.0 else Fraction(0))
                for j in range(self.d)
            ]
            max_wt = max(abs(t) for t in w_terms)
            if max_wt == 0:
                return eid
            w_rel = np.array([float(t / max_wt) for t in w_terms], dtype=np.float64)
            wn_rel = _safe_norm(w_rel)
            if not math.isfinite(wn_rel) or wn_rel == 0.0:
                return eid
            u_direct = w_rel / wn_rel

            if certified_rhs_exec is not None:
                crhs = float(certified_rhs_exec)
                if not math.isfinite(crhs):
                    return eid
                # Exact rational conversion: u_raw^T (offset + s * a_norm) <= crhs
                # => (w_terms / (max_wt * wn_rel))^T a_norm <= (crhs - u_raw^T offset) / (max_wt * wn_rel)
                rhs_exact = Fraction(crhs) - sum(
                    Fraction(float(u_raw[j])) * Fraction(float(self.action_space.offset[j]))
                    for j in range(self.d)
                )
                try:
                    rhs_direct_norm = float(rhs_exact / (max_wt * Fraction(wn_rel)))
                except OverflowError as exc:
                    raise ValueError(
                        "Certified RHS overflows normalized action representation for ActionSpaceSpec."
                    ) from exc
                if not math.isfinite(rhs_direct_norm):
                    raise ValueError(
                        "Certified RHS overflows normalized action representation for ActionSpaceSpec."
                    )
                is_cert = True
                raw_cert_u = u_raw.copy()
                raw_cert_rhs = crhs

        if corrective_action is not None:
            try:
                ca_exec = np.asarray(corrective_action, dtype=np.float64).reshape(self.d)
            except Exception as exc:
                raise ValueError("corrective_action must be convertible to shape (d,).") from exc
            if not np.all(np.isfinite(ca_exec)):
                raise ValueError("corrective_action must contain only finite values.")
            ca_norm = self.action_space.to_norm(ca_exec)
            if not np.all(np.isfinite(ca_norm)):
                raise ValueError(
                    "corrective_action overflows normalized action representation for ActionSpaceSpec."
                )
            safe_ref_exec = ca_exec.copy()
            safe_ref_norm = ca_norm.copy()
            if u_direct is None:
                u_sec = _safe_unit(act_norm - safe_ref_norm, eps=1e-6)
                if u_sec is not None:
                    u_direct = u_sec

        if u_direct is None and self.credit_map is not None and fb_clean is not None:
            local_ys = [
                ex.feedback_vec
                for _, ex in self._nearby_safe_exemplars(ctx, reg)
                if ex.feedback_vec is not None
            ]
            u_direct = self.credit_map.predict_normal(
                fb_clean, severity=sev_f, local_safe_ys=local_ys
            )

        if u_direct is not None and rhs_direct_norm is None:
            margin = self._compute_adaptive_margin(
                ctx, reg, u_direct, act_norm, safe_act_norm=safe_ref_norm
            )
            if margin is not None:
                rhs_direct_norm = float(np.dot(u_direct, act_norm)) - margin
            else:
                u_direct = None

        # Pre-check guard conversion BEFORE consuming eid or mutating SafeExemplar!
        if u_direct is not None and rhs_direct_norm is not None:
            if (
                self._build_guard_exec_params(
                    u_direct,
                    rhs_direct_norm,
                    raw_cert_u_exec=raw_cert_u,
                    raw_cert_rhs_exec=raw_cert_rhs,
                )
                is None
            ):
                if is_cert:
                    raise ValueError(
                        "Certified guard execution-space RHS overflows finite float64 representation."
                    )
                return eid

        # All validation passed -> install protection atomically!
        installed_guard: Optional[BoundaryGuard] = None
        if u_direct is not None and rhs_direct_norm is not None:
            installed_guard = self._add_guard(
                event_id=eid,
                context=ctx,
                regime_id=reg,
                normal_u_norm=u_direct,
                fail_act_norm=act_norm,
                rhs_norm=rhs_direct_norm,
                severity=sev_f,
                is_certified=is_cert,
                raw_cert_u_exec=raw_cert_u,
                raw_cert_rhs_exec=raw_cert_rhs,
            )
            if installed_guard is None:
                return eid
            self._commit_event(ts, eid)
            if safe_ref_exec is not None and safe_ref_norm is not None:
                ex = SafeExemplar(
                    exemplar_id=f"s_{len(self.safe_exemplars)}",
                    event_id=f"{eid}__corr",
                    context=ctx.copy(),
                    regime_id=reg,
                    act_exec=safe_ref_exec,
                    act_norm=safe_ref_norm,
                    timestamp=ts,
                )
                self._safe_store.add(ex.context, reg, self.key_radius, active=True)
                self.safe_exemplars.append(ex)
            if self.credit_map is not None and fb_clean is not None and safe_ref_norm is not None:
                local_ys = [
                    ex.feedback_vec
                    for _, ex in self._nearby_safe_exemplars(ctx, reg)
                    if ex.feedback_vec is not None
                ]
                self.credit_map.record_causal_pair(
                    fb_clean, u_direct, severity=sev_f, local_safe_ys=local_ys
                )
            return eid

        # Fallback: provisional exclusion ball (atomic store-before-append!)
        ball_idx = len(self.balls)
        ball = ProvisionalBall(
            ball_id=f"b_{ball_idx}",
            event_id=eid,
            context=ctx.copy(),
            regime_id=reg,
            key_radius=self.key_radius,
            center_norm=act_norm.copy(),
            ball_radius_norm=self.ball_radius_norm,
            severity=sev_f,
            timestamp=ts,
        )
        self._ball_store.add(ball.context, reg, self.key_radius, active=True)
        self.balls.append(ball)
        self._open_fails_by_id[eid] = (
            ts,
            ctx.copy(),
            reg,
            act_norm.copy(),
            fb_clean,
            sev_f,
            ball_idx,
        )
        self._commit_event(ts, eid)
        if safe_ref_exec is not None and safe_ref_norm is not None:
            ex = SafeExemplar(
                exemplar_id=f"s_{len(self.safe_exemplars)}",
                event_id=f"{eid}__corr",
                context=ctx.copy(),
                regime_id=reg,
                act_exec=safe_ref_exec,
                act_norm=safe_ref_norm,
                timestamp=ts,
            )
            self._safe_store.add(ex.context, reg, self.key_radius, active=True)
            self.safe_exemplars.append(ex)
        return eid

    def stats(self) -> Dict[str, int]:
        return {
            "active_guards": sum(1 for g in self.guards if g.active),
            "total_guards": len(self.guards),
            "active_balls": sum(1 for b in self.balls if b.active),
            "safe_exemplars": len(self.safe_exemplars),
            "defer_entries": self._defer_store.size,
        }
