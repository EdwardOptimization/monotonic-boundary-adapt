# Round-4 Final Sign-Off Audit (Codex `gpt-6.2-sol`) — Stage 3A & Stage 3B

- **Date**: 2026-12-06
- **Auditor**: Codex (`codex/gpt-6.2-sol`, `thinking=high`, read-only `bwrap`)
- **Verdict**: **APPROVE** (0 blockers, 0 warnings)

---

## Verified Sign-Off Evidence

- **Docstring & attribution wording**: Both Round-3 wording issues resolved (`"Simulated closed-loop benchmark"` and `CausalZScore_LHBM` updating `"the z-score-selected phase (ctx_{t_hat}, regime_id=t_hat)"`), matching implementation and report 100%.
- **Cross-stage SHA-256 provenance**:
  - `lhbm_core_v2.py` SHA-256 `f23a6a7528d133c174a59c021d8caf7b6944e9b6c3733b9d1ffc9f1808d4873f` matched disk, report, and all four Stage 2A, 2B, 3A, and 3B JSONs.
  - `stage3a_qwen_nl_guard.py` (`65a557235e53e86a4aae2371cc06200aa78514842cb8b1ba0bd33cb8dca5e6b2`) and `stage3b_multistep_credit.py` (`59ab4fcc5b3cbfbf362a37a57fdd3f56164f808ebaeb5d47b00195316b6ff843`) matched disk, JSONs, and report.
- **Tables & recomputation**: All `90/90` numeric cells (`36/36` Stage 3A + `54/54` Stage 3B) matched JSONs at displayed precision; all `78` Stage 3B aggregate fields matched independent recomputation from the 3 saved seed records.
