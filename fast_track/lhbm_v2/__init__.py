"""Hardened, domain-agnostic, scaling-capable LHBMCore v2."""

from .lhbm_core_v2 import (
    ActionSpaceSpec,
    BoundaryGuard,
    DecisionResult,
    LHBMCoreV2,
    MetricConfig,
    ProvisionalBall,
    SafeExemplar,
    UnlabeledFeedbackCreditMapV2,
    project_halfspaces_box,
)

__all__ = [
    "ActionSpaceSpec",
    "BoundaryGuard",
    "DecisionResult",
    "LHBMCoreV2",
    "MetricConfig",
    "ProvisionalBall",
    "SafeExemplar",
    "UnlabeledFeedbackCreditMapV2",
    "project_halfspaces_box",
]
