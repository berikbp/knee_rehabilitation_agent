import hashlib
import json
import re
from pathlib import Path

from agents.config import EXERCISE_NAMES, REPORTS_DIR
from agents.nodes.evidence import build_evidence_payload, interpretation_basis
from agents.schemas import FinalReport

REPORT_AGENT_PROMPT = """You are the reporting specialist of a knee
rehabilitation assessment team.

You receive a structured evidence object produced entirely by tools and
deterministic checks. Your only job is to turn it into readable text. You
must NOT perform new analysis, add numbers not present in the evidence, or
give medical advice. Never claim to diagnose, treat or prescribe; describe
exercise execution quality only.

Rules:
- assessment_statement: one sentence about execution quality.
- detected_issues: only issues supportable by the evidence fields; each must
  name its evidence source.
- trend: compare against the baseline information in the evidence; if none,
  say so.
- recommendation: coaching cue taken from protocol-style evidence; never a
  load or treatment change.
- patient_feedback: plain language, encouraging, references the specific
  deviation and correction cue.
- clinician_summary: technical, includes prediction label and confidence
  exactly as provided.
- If safety_status is anything other than SAFE_TO_REPORT, state clearly that
  output is preliminary and requires follow-up.
"""

_structured_llm = None


def _get_structured_llm():
    global _structured_llm
    if _structured_llm is None:
        from agents.llm import get_llm

        _structured_llm = get_llm().with_structured_output(FinalReport)
    return _structured_llm


def _report_path(session_id: object) -> Path:
    raw_session_id = str(session_id or "session")
    safe_session_id = re.sub(r"[^A-Za-z0-9_.-]", "_", raw_session_id)
    if safe_session_id != raw_session_id or len(safe_session_id) > 100:
        digest = hashlib.sha256(raw_session_id.encode("utf-8")).hexdigest()[:12]
        safe_session_id = f"{safe_session_id[:80]}_{digest}"
    return REPORTS_DIR / f"{safe_session_id or 'session'}_report.json"


def report_node(state: dict) -> dict:
    prediction = state.get("model_prediction") or {}
    safety = state.get("safety_result") or {}

    payload = build_evidence_payload(state)
    payload["rehab_assessment"] = state.get("rehab_assessment")
    payload["evidence_claims"] = [
        e.get("claim") for e in state.get("retrieved_evidence", [])
    ]
    payload["safety_status"] = safety.get("status", "NOT_EVALUATED")
    payload["safety_failed_checks"] = safety.get("failed", [])

    message = (
        "Evidence (tool-derived, do not invent beyond this):\n"
        + json.dumps(payload, indent=2, default=str)
        + "\n\nGenerate the final report."
    )
    report: FinalReport = _get_structured_llm().invoke([message])

    final_report = {
        "session_id": state.get("session_id"),
        "patient_id": state.get("patient_id"),
        "exercise": EXERCISE_NAMES.get(prediction.get("predicted_class")),

        "model_prediction": {
            "class": prediction.get("predicted_label"),
            "confidence": prediction.get("confidence"),
            "model_version": prediction.get("model_version"),
        },

        "derived_metrics": {
            "signal_quality": (state.get("signal_quality") or {}).get(
                "overall"
            ),
            "bilateral_asymmetry_overall": (
                state.get("asymmetry_metrics") or {}
            ).get("overall_mean_asymmetry"),
            "movement_intensity": (state.get("imu_metrics") or {}).get(
                "global_movement_intensity"
            ),
        },

        "clinical_interpretation": {
            "statement": report.assessment_statement,
            "basis": interpretation_basis(state),
        },

        "detected_issues": [i.model_dump() for i in report.detected_issues],
        "trend": report.trend,
        "recommendation": report.recommendation,

        "safety_decision": {
            "status": safety.get("status", "NOT_EVALUATED"),
            "failed_checks": safety.get("failed", []),
            "note": (
                "deterministic engineering gate, thresholds calibrated on "
                "subject-held-out predictions (outputs/confidence_calibration.json)"
                if safety.get("status") == "SAFE_TO_REPORT"
                else "output is preliminary and requires follow-up"
            ),
        },

        "patient_feedback": report.patient_feedback,
        "clinician_summary": report.clinician_summary,

        "evidence_claims": [
            e.get("claim") for e in state.get("retrieved_evidence", [])
        ],
        "tools_used": sorted({tc["tool"] for tc in state.get("tool_calls", [])}),
    }

    out_path = _report_path(state.get("session_id"))
    out_path.write_text(
        json.dumps(final_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {"final_report": final_report, "errors": []}
