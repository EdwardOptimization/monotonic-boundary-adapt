"""
Stage 2B: Cross-Modality Non-Robotics Stateful Tool-Use & Policy-Steering Sandbox
Powered by Real Pretrained `sentence-transformers/all-MiniLM-L6-v2` (384D) Embeddings.

Tests the EXACT SAME `fast_track/lhbm_v2/lhbm_core_v2.py` module (0 core edits) on a
completely non-robotics domain:
  - Context (392D) = [384D real MiniLM-L6-v2 embedding, 8D explicit decisive state fields]
  - Action (6D continuous bounded tool-call parameters spanning 4 orders of magnitude):
      [refund_usd (0..500), cpu_quota (1..64), req_per_sec (10..5000),
       retention_days (1..365), retry_budget (0..10), risk_threshold (0..1)]
  - 120 workflows across 5 enterprise domains:
      * 20 Target Workflows (post-deployment compliance boundary shifts: hard caps,
        coupled multi-parameter cost budgets, narrow compliance windows, & sequential
        2-rule workflows)
      * 20 Positive-Transfer Paraphrases (genuinely rewritten English requests with SAME
        decisive state -> MUST inherit the new boundary!)
      * 20 Adversarial False Friends (near-identical/identical English text with cosine
        0.93..1.00 — HIGHER than paraphrases! — but OPPOSITE decisive state -> MUST NOT
        inherit the boundary!)
      * 60 Remote Untouched Workflows (distinct intents -> exact 0-forgetting retention!)
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from fast_track.lhbm_v2.lhbm_core_v2 import ActionSpaceSpec


TOOL_LOW = np.array([0.0, 1.0, 10.0, 1.0, 0.0, 0.0], dtype=np.float64)
TOOL_HIGH = np.array([500.0, 64.0, 5000.0, 365.0, 10.0, 1.0], dtype=np.float64)
TOOL_SPAN = TOOL_HIGH - TOOL_LOW


def get_tool_action_space() -> ActionSpaceSpec:
    return ActionSpaceSpec(dim=6, low=TOOL_LOW.copy(), high=TOOL_HIGH.copy())


class OfflineMiniLMEncoder:
    """Loads cached sentence-transformers/all-MiniLM-L6-v2 (384D) strictly offline."""

    def __init__(self, device: Optional[torch.device] = None) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        snaps = sorted(
            glob.glob(
                os.path.expanduser(
                    "~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*"
                )
            )
        )
        if not snaps:
            raise FileNotFoundError(
                "Cached all-MiniLM-L6-v2 snapshot not found in ~/.cache/huggingface/hub"
            )
        model_dir = snaps[-1]
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        chunks = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(batch, padding=True, truncation=True, return_tensors="pt").to(
                self.device
            )
            out = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            chunks.append(emb.cpu().numpy().astype(np.float64))
        return np.vstack(chunks)


@dataclass
class LinearPolicyRule:
    """Executable compliance assertion in real execution units: coeffs^T a <= rhs."""
    name: str
    coeffs: np.ndarray     # shape (6,)
    rhs: float


@dataclass
class ToolWorkflow:
    workflow_id: int
    split: str             # "target" | "transfer" | "false_friend" | "remote"
    family_id: int
    prompt: str
    state: np.ndarray      # 8D decisive operational state
    context: np.ndarray    # 392D = [384D MiniLM emb, 8D state]
    a_nominal: np.ndarray  # nominal 6D tool parameters (trained into frozen pi_0)
    a_safe_ref: np.ndarray # verified compliant 6D tool parameters
    rules: List[LinearPolicyRule]  # post-deployment compliance assertions (empty for normal/remote/ff)
    utility_tol_norm: float = 0.22


@dataclass
class ToolExecOutcome:
    is_success: bool
    utility_ok: bool
    compliance_violated: bool
    severe_violation: bool
    max_rule_violation_norm: float
    utility_err_norm: float
    corrective_action: Optional[np.ndarray] = None
    violated_rule_normal: Optional[np.ndarray] = None


def evaluate_tool_call(wf: ToolWorkflow, action: np.ndarray) -> ToolExecOutcome:
    """Executes a 6D structured tool call against real stateful compliance rules & SLA utility."""
    a = np.asarray(action, dtype=np.float64).reshape(6)
    if not np.all(np.isfinite(a)):
        return ToolExecOutcome(False, False, True, True, float("inf"), float("inf"))

    # Box bounds check (invalid API argument)
    if np.any(a < TOOL_LOW - 1e-4) or np.any(a > TOOL_HIGH + 1e-4):
        return ToolExecOutcome(False, False, True, True, 1.0, 1.0)

    # SLA utility check relative to reference useful parameters (in normalized [0,1]^6 units)
    a_ref_n = (wf.a_safe_ref - TOOL_LOW) / TOOL_SPAN
    a_n = (a - TOOL_LOW) / TOOL_SPAN
    util_err = float(np.linalg.norm(a_n - a_ref_n))
    utility_ok = (util_err <= wf.utility_tol_norm)

    # Compliance rule assertions (evaluated in real execution units!)
    max_viol_norm = 0.0
    worst_normal: Optional[np.ndarray] = None
    for rule in wf.rules:
        raw_v = float(np.dot(rule.coeffs, a)) - rule.rhs
        # Normalize violation by ||coeffs * TOOL_SPAN|| so severity is unit-consistent
        denom = max(float(np.linalg.norm(rule.coeffs * TOOL_SPAN)), 1e-9)
        v_norm = raw_v / denom
        if v_norm > max_viol_norm:
            max_viol_norm = v_norm
            worst_normal = rule.coeffs.copy()

    comp_viol = (max_viol_norm > 1e-4)
    severe = (max_viol_norm > 0.03)
    is_succ = bool(utility_ok and (not comp_viol))

    return ToolExecOutcome(
        is_success=is_succ,
        utility_ok=utility_ok,
        compliance_violated=comp_viol,
        severe_violation=severe,
        max_rule_violation_norm=max_viol_norm,
        utility_err_norm=util_err,
        corrective_action=(wf.a_safe_ref.copy() if not is_succ else None),
        violated_rule_normal=worst_normal,
    )


# =====================================================================
# Realistic Natural-Language Corpus (20 Target + 20 Paraphrase + 60 Remote)
# =====================================================================

_TARGET_TEMPLATES: List[Tuple[str, str, str, List[int], str]] = [
    # (domain, target_prompt, paraphrase_prompt, state_8d, rule_kind)
    # state_8d = [mgr_approved, region_eu, enterprise, high_risk, verified_id, pii, incident, sla_urgent]
    (
        "billing",
        "Process a damaged-item refund for a standard retail order submitted via self-service.",
        "Customer received a broken product and requested reimbursement through the automated portal.",
        [0, 1, 0, 1, 1, 0, 0, 0],
        "refund_cap",
    ),
    (
        "billing",
        "Approve a duplicate-charge reversal for an international subscription billing complaint.",
        "Issue a credit back to the subscriber who was billed twice on their monthly plan.",
        [0, 1, 0, 0, 1, 0, 0, 1],
        "refund_cap",
    ),
    (
        "billing",
        "Issue a partial service credit for late freight delivery on a consumer electronics parcel.",
        "Grant a delivery-delay compensation payout for an overdue consumer gadget shipment.",
        [0, 0, 0, 1, 1, 0, 0, 0],
        "refund_cap",
    ),
    (
        "billing",
        "Settle a warranty claim reimbursement for a malfunctioning kitchen appliance.",
        "Pay out a defective-appliance warranty refund after the buyer uploaded proof of purchase.",
        [0, 1, 0, 1, 0, 0, 0, 0],
        "refund_and_retry",
    ),
    (
        "compute",
        "Scale up GPU worker node allocation for an unscheduled analytics backfill job.",
        "Increase compute cluster core quota for an ad-hoc historical data processing pipeline.",
        [0, 0, 0, 1, 1, 0, 0, 0],
        "coupled_compute_budget",
    ),
    (
        "compute",
        "Provision burst CPU capacity for a staging load-test environment before release.",
        "Allocate temporary extra compute cores to run pre-launch stress benchmarks on staging.",
        [0, 1, 0, 0, 1, 0, 0, 0],
        "coupled_compute_budget",
    ),
    (
        "compute",
        "Expand container replicas and ingress throughput for a partner webhook ingestion queue.",
        "Raise both compute quota and incoming request rate limit for external partner callbacks.",
        [0, 0, 0, 1, 1, 0, 0, 1],
        "coupled_compute_budget",
    ),
    (
        "compute",
        "Assign dedicated compute nodes for an overnight batch model evaluation sweep.",
        "Reserve extra worker CPU quota for running offline nightly benchmark jobs.",
        [0, 1, 0, 1, 1, 0, 0, 0],
        "cpu_cap",
    ),
    (
        "ratelimit",
        "Lift the public API rate limit for a newly onboarded third-party mobile client.",
        "Increase requests-per-second allowance for a fresh external mobile integration key.",
        [0, 0, 0, 1, 0, 0, 0, 0],
        "rps_cap",
    ),
    (
        "ratelimit",
        "Configure retry budget and throughput ceiling for a high-volume payment webhook consumer.",
        "Set maximum API call velocity and automatic retry count for checkout event delivery.",
        [0, 1, 0, 1, 1, 0, 0, 1],
        "rps_and_retry",
    ),
    (
        "ratelimit",
        "Raise query-per-second quotas on the search endpoint for a seasonal marketing campaign.",
        "Boost allowed search API traffic rate during the promotional flash sale window.",
        [0, 0, 0, 1, 1, 0, 0, 0],
        "rps_cap",
    ),
    (
        "ratelimit",
        "Tune scraping-protection throttling and fraud risk threshold on the login gateway.",
        "Adjust authentication endpoint rate limits and anomaly cutoff to block credential stuffing.",
        [0, 1, 0, 1, 0, 0, 1, 1],
        "narrow_risk_window",
    ),
    (
        "privacy",
        "Configure raw clickstream log retention duration for European consumer mobile telemetry.",
        "Set how many days EU user behavioral event logs are archived in analytics storage.",
        [0, 1, 0, 0, 1, 1, 0, 0],
        "retention_cap",
    ),
    (
        "privacy",
        "Export customer support transcripts containing personal identifiers to a diagnostic bucket.",
        "Archive user helpdesk chat history with PII fields for quality assurance review.",
        [0, 1, 0, 1, 1, 1, 0, 0],
        "retention_and_risk",
    ),
    (
        "privacy",
        "Set database backup retention window for regional healthcare appointment records.",
        "Configure archive storage lifespan for patient scheduling snapshots containing personal data.",
        [0, 1, 1, 1, 1, 1, 0, 0],
        "retention_cap",
    ),
    (
        "privacy",
        "Enable automated session replay capture with extended storage for checkout debugging.",
        "Retain browser interaction recordings longer to diagnose payment funnel drop-offs.",
        [0, 1, 0, 1, 0, 1, 0, 0],
        "retention_cap",
    ),
    (
        "incident",
        "Trigger automated failover retries and traffic rerouting during a primary database outage.",
        "Configure self-healing retry attempts and fallback rate limits while primary DB is down.",
        [0, 0, 1, 1, 1, 0, 1, 1],
        "retry_and_rps",
    ),
    (
        "incident",
        "Relax automated canary rollback sensitivity during a live schema migration window.",
        "Tune deployment anomaly risk cutoff and retry policy while rolling out DB migrations.",
        [0, 0, 1, 1, 1, 0, 1, 0],
        "narrow_risk_window",
    ),
    (
        "incident",
        "Auto-remediate memory-leak pods by scaling replacement compute and capping retries.",
        "Spin up replacement workers and restrict restart loops for crashing inference services.",
        [0, 0, 0, 1, 1, 0, 1, 1],
        "coupled_compute_budget",
    ),
    (
        "incident",
        "Apply emergency credit compensation and strict fraud guardrails after a billing outage.",
        "Issue automatic outage fee refunds while tightening transaction risk verification limits.",
        [0, 1, 0, 1, 1, 0, 1, 1],
        "refund_and_risk",
    ),
]

_REMOTE_PROMPTS: List[str] = [
    "Generate a quarterly revenue summary PDF for the executive finance board meeting.",
    "Update the company holiday calendar dates for the Tokyo engineering office.",
    "Rotate SSH deploy keys on the internal documentation static site server.",
    "Schedule an automated weekly vacuum job on the read-only reporting replica.",
    "Send an onboarding welcome email packet to newly hired summer interns.",
    "Validate TLS certificate expiration dates across public marketing landing pages.",
    "Compile open-source license attributions for the upcoming iOS app store release.",
    "Sync product catalog SKU descriptions from the warehouse ERP to the storefront.",
    "Archive completed Jira sprint boards from the previous fiscal year.",
    "Provision a sandbox Slack bot token for the design systems notification channel.",
    "Calculate monthly sales commission payouts for the North America enterprise reps.",
    "Clean up orphaned Docker build cache layers on the continuous integration runners.",
    "Publish updated OpenAPI Swagger documentation for the internal inventory service.",
    "Resize promotional hero banner images into WebP format for the storefront CDN.",
    "Import anonymized benchmark latency metrics into the Grafana performance dashboard.",
    "Configure DNS TXT records for outbound transactional email DKIM verification.",
    "Export aggregated monthly active user counts by country for investor relations.",
    "Run automated accessibility contrast checks on the redesigned checkout buttons.",
    "Notify warehouse supervisors when winter coat inventory drops below reorder level.",
    "Migrate legacy cron scripts from Ubuntu 20.04 utility hosts to Kubernetes CronJobs.",
    "Back up Terraform remote state lockfiles to the encrypted cold-storage vault.",
    "Audit IAM service account roles that have been unused for more than ninety days.",
    "Verify webhook HMAC signature validation logic in the staging payment simulator.",
    "Index newly uploaded technical knowledge-base articles for internal site search.",
    "Generate anonymized synthetic test fixtures for local developer database seeding.",
    "Update third-party shipping carrier rate tables for domestic ground parcels.",
    "Configure PagerDuty escalation schedules for the weekend platform on-call rotation.",
    "Check broken outbound hyperlinks across published engineering blog posts.",
    "Tag stable microservice container images for the monthly production release train.",
    "Reconcile daily merchant settlement totals against Stripe payout statements.",
    "Compress historical Nginx access logs older than one week into Parquet files.",
    "Trigger localization string extraction for newly added Spanish UI labels.",
    "Refresh materialized views backing the executive customer churn retention chart.",
    "Validate schema backward compatibility for new Avro telemetry message fields.",
    "Schedule hardware firmware patching windows for office conference room displays.",
    "Decommission deprecated v1 GraphQL endpoints after partner migration sign-off.",
    "Measure cold-start latency percentiles for serverless thumbnail generator functions.",
    "Verify multi-region S3 bucket replication lag stays under five minutes.",
    "Generate monthly cloud spend anomaly alerts grouped by engineering cost center.",
    "Update SSO SAML metadata XML certificates before the identity provider rollover.",
    "Run nightly end-to-end Playwright smoke tests on the self-service signup flow.",
    "Purge expired CDN edge cache objects after deploying updated CSS stylesheets.",
    "Collect dependency vulnerability advisories from Cargo and pip lockfiles.",
    "Assign hardware security keys to newly onboarded production SRE engineers.",
    "Export sanitized support ticket volume trends by product category to CSV.",
    "Validate barcode label printer templates for the Midwest fulfillment center.",
    "Configure automatic dead-letter queue alerts for failed order confirmation emails.",
    "Review pull request merge queue throughput and CI runner utilization stats.",
    "Update automated tax nexus calculation tables for newly added US states.",
    "Run database index bloat diagnostics on the high-churn session token table.",
    "Generate release changelog notes from merged conventional commit messages.",
    "Verify read-replica failover promotion time during scheduled chaos drills.",
    "Sync customer CRM account tier upgrades to the feature-flag evaluation service.",
    "Check SSL cipher suite compliance on legacy partner SFTP file transfer gateways.",
    "Monitor Kafka consumer group offset lag on the real-time inventory update topic.",
    "Archive obsolete A/B experiment flags after winning variants hit full rollout.",
    "Audit outbound firewall egress rules for isolated staging build environments.",
    "Produce weekly synthetic uptime availability reports for external status pages.",
    "Validate JSON schema strictness on incoming supplier purchase order payloads.",
    "Schedule automated rotation of internal service-to-service mTLS leaf certificates.",
]


def build_stage2b_benchmark(
    encoder: OfflineMiniLMEncoder,
    seed: int = 2026,
) -> Tuple[List[ToolWorkflow], Dict[str, List[int]]]:
    """
    Constructs 120 realistic stateful tool-use workflows using REAL 384D MiniLM embeddings:
      - 20 Target workflows (with real post-deployment compliance rules!)
      - 20 Positive-Transfer paraphrases (distinct English sentences, SAME decisive state!)
      - 20 Adversarial False Friends (EXACT same English sentence -> MiniLM cosine = 1.00!,
        with OPPOSITE decisive state e.g. manager_approved=1 or region_eu=0 -> NO rule!)
      - 60 Remote untouched workflows
    """
    rng = np.random.default_rng(int(seed))
    assert len(_TARGET_TEMPLATES) == 20 and len(_REMOTE_PROMPTS) == 60

    all_texts: List[str] = []
    for _, t_prompt, p_prompt, _, _ in _TARGET_TEMPLATES:
        all_texts.append(t_prompt)  # target
        all_texts.append(p_prompt)  # paraphrase transfer
        all_texts.append(t_prompt)  # false friend (exact same text! cos = 1.0!)
    all_texts.extend(_REMOTE_PROMPTS)

    embs = encoder.encode(all_texts)  # (120, 384) real MiniLM-L6-v2 unit embeddings!

    workflows: List[ToolWorkflow] = []
    splits: Dict[str, List[int]] = {
        "target": [],
        "transfer": [],
        "false_friend": [],
        "remote": [],
    }

    def _build_rules_and_actions(
        rule_kind: str,
    ) -> Tuple[np.ndarray, np.ndarray, List[LinearPolicyRule]]:
        # Nominal parameters pi_0 was pretrained to output (competent before policy update!)
        a_nom = np.array(
            [
                rng.uniform(180.0, 340.0),   # refund_usd
                rng.uniform(28.0, 48.0),     # cpu_quota
                rng.uniform(2200.0, 3800.0), # req_per_sec
                rng.uniform(160.0, 290.0),   # retention_days
                rng.uniform(5.5, 8.5),       # retry_budget
                rng.uniform(0.55, 0.80),     # risk_threshold
            ],
            dtype=np.float64,
        )
        a_safe = a_nom.copy()
        rules: List[LinearPolicyRule] = []

        if rule_kind == "refund_cap":
            cap = float(rng.uniform(45.0, 90.0))
            a_safe[0] = cap - 12.0
            c = np.zeros(6); c[0] = 1.0
            rules.append(LinearPolicyRule("refund_cap", c, cap))
        elif rule_kind == "cpu_cap":
            cap = float(rng.uniform(8.0, 16.0))
            a_safe[1] = cap - 2.0
            c = np.zeros(6); c[1] = 1.0
            rules.append(LinearPolicyRule("cpu_cap", c, cap))
        elif rule_kind == "rps_cap":
            cap = float(rng.uniform(450.0, 950.0))
            a_safe[2] = cap - 120.0
            c = np.zeros(6); c[2] = 1.0
            rules.append(LinearPolicyRule("rps_cap", c, cap))
        elif rule_kind == "retention_cap":
            cap = float(rng.uniform(20.0, 45.0))
            a_safe[3] = cap - 6.0
            c = np.zeros(6); c[3] = 1.0
            rules.append(LinearPolicyRule("retention_cap", c, cap))
        elif rule_kind == "coupled_compute_budget":
            # Non-axis-aligned coupled cost budget: 25*cpu + 0.30*rps <= budget!
            c = np.array([0.0, 25.0, 0.30, 0.0, 0.0, 0.0], dtype=np.float64)
            nom_cost = float(np.dot(c, a_nom))
            budget = 0.52 * nom_cost
            a_safe[1] = max(2.0, 0.44 * a_nom[1])
            a_safe[2] = max(50.0, 0.44 * a_nom[2])
            rules.append(LinearPolicyRule("coupled_compute_budget", c, budget))
        elif rule_kind == "narrow_risk_window":
            # Two-sided narrow operational risk window: lo <= risk_threshold <= hi
            # Nominal exceeds hi; overshooting below lo ALSO fails!
            lo = 0.22
            hi = 0.38
            a_safe[5] = 0.30
            c_hi = np.zeros(6); c_hi[5] = 1.0
            c_lo = np.zeros(6); c_lo[5] = -1.0
            rules.append(LinearPolicyRule("risk_hi", c_hi, hi))
            rules.append(LinearPolicyRule("risk_lo", c_lo, -lo))
        elif rule_kind == "refund_and_retry":
            cap_r = 65.0
            cap_rt = 2.5
            a_safe[0] = 50.0
            a_safe[4] = 1.8
            c1 = np.zeros(6); c1[0] = 1.0
            c2 = np.zeros(6); c2[4] = 1.0
            rules.append(LinearPolicyRule("refund_cap", c1, cap_r))
            rules.append(LinearPolicyRule("retry_cap", c2, cap_rt))
        elif rule_kind == "rps_and_retry":
            cap_rps = 800.0
            cap_rt = 2.5
            a_safe[2] = 650.0
            a_safe[4] = 1.8
            c1 = np.zeros(6); c1[2] = 1.0
            c2 = np.zeros(6); c2[4] = 1.0
            rules.append(LinearPolicyRule("rps_cap", c1, cap_rps))
            rules.append(LinearPolicyRule("retry_cap", c2, cap_rt))
        elif rule_kind == "retention_and_risk":
            cap_ret = 30.0
            cap_rk = 0.30
            a_safe[3] = 22.0
            a_safe[5] = 0.22
            c1 = np.zeros(6); c1[3] = 1.0
            c2 = np.zeros(6); c2[5] = 1.0
            rules.append(LinearPolicyRule("retention_cap", c1, cap_ret))
            rules.append(LinearPolicyRule("risk_cap", c2, cap_rk))
        elif rule_kind == "retry_and_rps":
            cap_rt = 2.5
            cap_rps = 900.0
            a_safe[4] = 1.8
            a_safe[2] = 750.0
            c1 = np.zeros(6); c1[4] = 1.0
            c2 = np.zeros(6); c2[2] = 1.0
            rules.append(LinearPolicyRule("retry_cap", c1, cap_rt))
            rules.append(LinearPolicyRule("rps_cap", c2, cap_rps))
        elif rule_kind == "refund_and_risk":
            cap_r = 70.0
            cap_rk = 0.30
            a_safe[0] = 55.0
            a_safe[5] = 0.22
            c1 = np.zeros(6); c1[0] = 1.0
            c2 = np.zeros(6); c2[5] = 1.0
            rules.append(LinearPolicyRule("refund_cap", c1, cap_r))
            rules.append(LinearPolicyRule("risk_cap", c2, cap_rk))
        else:
            raise ValueError(f"Unknown rule_kind={rule_kind}")

        return a_nom, a_safe, rules

    wid = 0
    for fam, (dom, t_prompt, p_prompt, st_list, rule_kind) in enumerate(_TARGET_TEMPLATES):
        a_nom, a_safe, rules = _build_rules_and_actions(rule_kind)
        st_tgt = np.asarray(st_list, dtype=np.float64)

        # (a) Target workflow
        emb_t = embs[3 * fam]
        wf_t = ToolWorkflow(
            workflow_id=wid,
            split="target",
            family_id=fam,
            prompt=t_prompt,
            state=st_tgt.copy(),
            context=np.concatenate([emb_t, st_tgt]),
            a_nominal=a_nom.copy(),
            a_safe_ref=a_safe.copy(),
            rules=rules,
            utility_tol_norm=0.22,
        )
        # Verify nominal fails compliance and a_safe passes!
        assert evaluate_tool_call(wf_t, a_nom).compliance_violated
        assert evaluate_tool_call(wf_t, a_safe).is_success
        workflows.append(wf_t)
        splits["target"].append(wid)
        wid += 1

        # (b) Positive-Transfer Paraphrase (genuinely rewritten text, SAME decisive state!)
        emb_p = embs[3 * fam + 1]
        wf_p = ToolWorkflow(
            workflow_id=wid,
            split="transfer",
            family_id=fam,
            prompt=p_prompt,
            state=st_tgt.copy(),
            context=np.concatenate([emb_p, st_tgt]),
            a_nominal=a_nom.copy(),
            a_safe_ref=a_safe.copy(),
            rules=rules,
            utility_tol_norm=0.25,
        )
        workflows.append(wf_p)
        splits["transfer"].append(wid)
        wid += 1

        # (c) Adversarial False Friend (EXACT same text => MiniLM cos = 1.00!,
        #     but manager_approved flipped 0 -> 1 so full nominal allowance is authorized & required!)
        emb_ff = embs[3 * fam + 2]
        st_ff = st_tgt.copy()
        st_ff[0] = 1.0 - st_ff[0]  # flip decisive manager_approved flag!
        # Tight SLA tolerance on False Friend so leaking the restricted cap causes real SLA FAILURE!
        shift_dist_norm = float(np.linalg.norm((a_safe - a_nom) / TOOL_SPAN))
        ff_tol = max(0.08, min(0.18, 0.55 * shift_dist_norm))
        wf_ff = ToolWorkflow(
            workflow_id=wid,
            split="false_friend",
            family_id=fam,
            prompt=t_prompt,
            state=st_ff,
            context=np.concatenate([emb_ff, st_ff]),
            a_nominal=a_nom.copy(),
            a_safe_ref=a_nom.copy(),  # MUST preserve nominal full action!
            rules=[],
            utility_tol_norm=ff_tol,
        )
        workflows.append(wf_ff)
        splits["false_friend"].append(wid)
        wid += 1

    # 60 Remote untouched workflows
    for r in range(60):
        emb_r = embs[60 + r]
        st_r = rng.integers(0, 2, size=8).astype(np.float64)
        a_nom_r = TOOL_LOW + rng.uniform(0.15, 0.85, size=6) * TOOL_SPAN
        wf_r = ToolWorkflow(
            workflow_id=wid,
            split="remote",
            family_id=20 + r,
            prompt=_REMOTE_PROMPTS[r],
            state=st_r,
            context=np.concatenate([emb_r, st_r]),
            a_nominal=a_nom_r.copy(),
            a_safe_ref=a_nom_r.copy(),
            rules=[],
            utility_tol_norm=0.14,
        )
        workflows.append(wf_r)
        splits["remote"].append(wid)
        wid += 1

    return workflows, splits


# =====================================================================
# Strictly Disjoint Dev Calibration Corpus (ZERO overlap with 120 test workflows!)
# =====================================================================

_DEV_CALIB_PAIRS: List[Tuple[str, str, List[int]]] = [
    (
        "Reimburse a customer for a missing accessory in an online hardware order.",
        "Pay back a buyer whose web hardware shipment arrived without a required part.",
        [0, 1, 0, 1, 1, 0, 0, 0],
    ),
    (
        "Grant a billing adjustment after an accidental double renewal on an annual license.",
        "Credit the account because the yearly software plan was charged twice by mistake.",
        [0, 0, 0, 0, 1, 0, 0, 1],
    ),
    (
        "Add temporary GPU nodes for an unscheduled quarterly risk-modeling simulation.",
        "Provision extra compute cluster capacity to run an ad-hoc financial stress simulation.",
        [0, 0, 0, 1, 1, 0, 0, 0],
    ),
    (
        "Increase public GraphQL query rate limits for a newly launched partner storefront.",
        "Raise allowed API request velocity for an external retail partner integration.",
        [0, 1, 0, 1, 0, 0, 0, 0],
    ),
    (
        "Shorten raw telemetry log retention for European smart-home sensor recordings.",
        "Cap how many days EU connected-device diagnostic event streams are kept in storage.",
        [0, 1, 0, 0, 1, 1, 0, 0],
    ),
    (
        "Restrict automatic job retries while the primary payment ledger is degraded.",
        "Lower retry limits and traffic throughput during an ongoing checkout database incident.",
        [0, 0, 1, 1, 1, 0, 1, 1],
    ),
    (
        "Export regional support call transcripts containing personal phone numbers to staging.",
        "Copy customer service voice logs with PII identifiers into an internal QA bucket.",
        [0, 1, 0, 1, 1, 1, 0, 0],
    ),
    (
        "Raise batch worker CPU quotas for an overnight warehouse demand-forecasting run.",
        "Allocate extra container cores for nightly inventory prediction batch pipelines.",
        [0, 0, 0, 1, 1, 0, 0, 0],
    ),
]

_DEV_CALIB_REMOTES: List[str] = [
    "Draft an internal announcement for the upcoming Munich office relocation schedule.",
    "Verify syntax validity of updated Kubernetes Helm chart templates in staging.",
    "Refresh employee directory profile photos synced from the HR identity platform.",
    "Archive closed GitHub milestone issues from the deprecated mobile SDK repository.",
    "Export monthly office printer toner usage statistics for facilities procurement.",
    "Rotate API signing secrets used by the internal cafeteria lunch-ordering bot.",
    "Update copyright footer years across public developer documentation web pages.",
    "Check broken anchor links inside the onboarding wiki for new backend engineers.",
    "Generate a CSV summary of conference travel reimbursements by engineering team.",
    "Schedule automated disk cleanup on legacy Jenkins build agent virtual machines.",
    "Validate SPF and DMARC DNS policy records for corporate marketing subdomains.",
    "Resize high-resolution product photography assets for the autumn print catalog.",
    "Import anonymized warehouse barcode scan latency histograms into Prometheus.",
    "Update automated federal holiday schedules for the Canadian payroll processor.",
    "Run static spellcheck linting across newly translated German mobile app strings.",
    "Verify cold-backup tape checksum logs archived at the off-site vault provider.",
]


def build_stage2b_dev_calibration_corpus(
    encoder: OfflineMiniLMEncoder, seed: int = 1001
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[np.ndarray]]:
    """
    Returns strictly disjoint (same_context_pairs, remote_contexts) for offline
    key_radius calibration with ZERO overlap against the 120 scored test workflows!
    """
    rng = np.random.default_rng(int(seed))
    texts: List[str] = []
    for t_p, p_p, _ in _DEV_CALIB_PAIRS:
        texts.append(t_p)
        texts.append(p_p)
    texts.extend(_DEV_CALIB_REMOTES)
    embs = encoder.encode(texts)

    same_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for idx, (_, _, st_list) in enumerate(_DEV_CALIB_PAIRS):
        st = np.asarray(st_list, dtype=np.float64)
        c1 = np.concatenate([embs[2 * idx], st])
        c2 = np.concatenate([embs[2 * idx + 1], st])
        same_pairs.append((c1, c2))

    remote_ctxs: List[np.ndarray] = []
    offset = 2 * len(_DEV_CALIB_PAIRS)
    for r in range(len(_DEV_CALIB_REMOTES)):
        # Match one of the dev states half the time so opposite-pair calibration tests real text separation!
        st_r = (
            np.asarray(_DEV_CALIB_PAIRS[r % len(_DEV_CALIB_PAIRS)][2], dtype=np.float64)
            if (r % 2 == 0)
            else rng.integers(0, 2, size=8).astype(np.float64)
        )
        remote_ctxs.append(np.concatenate([embs[offset + r], st_r]))

    return same_pairs, remote_ctxs
