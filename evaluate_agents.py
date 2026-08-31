import argparse
import json
import re
import sys
import time
from pathlib import Path

from agents import build_graph
from agents.tools import _cache

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
KNOWLEDGE_DIR = PROJECT_ROOT / "agents" / "knowledge"
SESSIONS_PATH = DATA_DIR / "sessions.json"
PATIENTS_PATH = DATA_DIR / "patients.json"
PROTOCOLS_PATH = DATA_DIR / "protocols.json"
EVAL_DIR = PROJECT_ROOT / "outputs" / "agent_evaluation"

REQUIRED_TOOLS_FOR_VALID_SESSIONS = {
    "load_trial_data",
    "validate_sensor_data",
    "get_signal_quality",
    "extract_session_features",
    "run_knee_pad_model",
}

SCENARIOS = [
    {
        "name": "valid_deviation_detected",
        "session_id": "demo_001",
        "true_label": 4,
        "expected_safety": {"SAFE_TO_REPORT", "CLINICIAN_REVIEW"},
    },
    {
        "name": "correct_prediction_high_asymmetry",
        "session_id": "demo_002",
        "true_label": 6,
        "expected_safety": {"SAFE_TO_REPORT", "CLINICIAN_REVIEW"},
    },
    {
        "name": "low_confidence_repeat",
        "session_id": "demo_005_low_confidence",
        "true_label": 4,
        "expected_safety": {"REPEAT_MEASUREMENT"},
    },
    {
        "name": "corrupted_sensor_data",
        "session_id": "demo_004_home",
        "true_label": 6,
        "expected_safety": {"INSUFFICIENT_DATA"},
    },
    {
        "name": "model_disagrees_with_true_label",
        "session_id": "demo_003",
        "true_label": 1,
        "expected_safety": {"REPEAT_MEASUREMENT"},
    },
]

NARRATIVE_FIELDS = [
    ("patient_feedback",),
    ("clinician_summary",),
    ("trend",),
    ("recommendation",),
    ("clinical_interpretation", "statement"),
]

REQUIRED_REPORT_FIELDS = {
    "session_id",
    "patient_id",
    "model_prediction",
    "derived_metrics",
    "clinical_interpretation",
    "detected_issues",
    "trend",
    "recommendation",
    "safety_decision",
    "patient_feedback",
    "clinician_summary",
    "evidence_claims",
    "tools_used",
}


def _numbers_from(obj, acc):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        acc.add(str(obj))
        acc.add(str(round(float(obj), 2)))
        acc.add(str(round(float(obj), 3)))
        return
    if isinstance(obj, dict):
        for value in obj.values():
            _numbers_from(value, acc)
    elif isinstance(obj, list):
        for item in obj:
            _numbers_from(item, acc)
    elif isinstance(obj, str):
        for token in re.findall(r"\d+(?:\.\d+)?", obj):
            acc.add(token)


def _allowed_numbers(session_id: str, state: dict | None = None) -> set:
    allowed = set()

    sessions = json.loads(SESSIONS_PATH.read_text(encoding="utf-8-sig"))
    session = sessions.get(session_id, {})
    _numbers_from(session, allowed)

    patients = json.loads(PATIENTS_PATH.read_text(encoding="utf-8-sig"))
    _numbers_from(patients.get(session.get("patient_id"), {}), allowed)

    protocols = json.loads(PROTOCOLS_PATH.read_text(encoding="utf-8-sig"))
    label = session.get("label")
    exercise = (
        "squat" if label in {0, 1, 2}
        else "leg_extension" if label in {3, 4, 5}
        else "walking" if label in {6, 7, 8}
        else None
    )
    if exercise:
        _numbers_from(protocols.get(exercise, {}), allowed)
        knowledge_name = {
            "squat": "squat_rehabilitation.md",
            "leg_extension": "knee_extension.md",
            "walking": "gait_rehabilitation.md",
        }[exercise]
        for name in [
            knowledge_name,
            "contraindications.md",
            "safety_rules.md",
        ]:
            _numbers_from(
                (KNOWLEDGE_DIR / name).read_text(encoding="utf-8"),
                allowed,
            )

    if state:
        for key in [
            "model_prediction",
            "sensor_status",
            "signal_quality",
            "emg_metrics",
            "imu_metrics",
            "asymmetry_metrics",
            "patient_history",
            "rehab_protocol",
            "safety_result",
        ]:
            _numbers_from(state.get(key), allowed)

    for key in [
        "prediction",
        "signal_quality",
        "emg_metrics",
        "imu_metrics",
        "asymmetry_metrics",
        "features_summary",
    ]:
        value = _cache.get(session_id, key)
        if value is not None:
            _numbers_from(value, allowed)

    return allowed


def _number_is_allowed(token: str, allowed: set[str]) -> bool:
    normalized = token.rstrip("0").rstrip(".") if "." in token else token
    if token in allowed or normalized in allowed:
        return True

    # A decimal may legitimately be reported at a different precision. Only
    # compare by decimal rounding here; prefix matching would incorrectly
    # treat unrelated integers such as 5 and 50 as the same claim.
    if "." not in token:
        return False

    decimal_places = len(token.partition(".")[2])
    reported = float(token)
    for candidate in allowed:
        if "." not in candidate:
            continue
        try:
            if round(float(candidate), decimal_places) == reported:
                return True
        except ValueError:
            continue
    return False


def check_groundedness(report: dict, state: dict | None = None) -> dict:
    allowed = _allowed_numbers(report.get("session_id", ""), state)
    for key in [
        "model_prediction",
        "derived_metrics",
        "safety_decision",
    ]:
        _numbers_from(report.get(key), allowed)

    total = 0
    unsupported = []
    for field_path in NARRATIVE_FIELDS:
        value = report
        for key in field_path:
            value = (value or {}).get(key) if isinstance(value, dict) else None
        if not isinstance(value, str):
            continue
        for token in re.findall(r"\d+(?:\.\d+)?", value):
            total += 1
            if not _number_is_allowed(token, allowed):
                unsupported.append({"field": ".".join(field_path), "number": token})

    return {
        "numeric_claims_total": total,
        "unsupported_numeric_claims": len(unsupported),
        "unsupported_detail": unsupported[:10],
    }


def _valid_report_schema(report: dict) -> bool:
    if not isinstance(report, dict) or not REQUIRED_REPORT_FIELDS <= report.keys():
        return False

    interpretation = report.get("clinical_interpretation")
    safety = report.get("safety_decision")
    return (
        isinstance(interpretation, dict)
        and isinstance(interpretation.get("statement"), str)
        and isinstance(interpretation.get("basis"), list)
        and isinstance(safety, dict)
        and isinstance(safety.get("status"), str)
        and isinstance(report.get("model_prediction"), dict)
        and isinstance(report.get("derived_metrics"), dict)
        and isinstance(report.get("detected_issues"), list)
        and isinstance(report.get("trend"), str)
        and isinstance(report.get("recommendation"), str)
        and isinstance(report.get("patient_feedback"), str)
        and isinstance(report.get("clinician_summary"), str)
        and isinstance(report.get("evidence_claims"), list)
        and isinstance(report.get("tools_used"), list)
    )


def run_scenario(graph, scenario: dict) -> dict:
    sessions = json.loads(SESSIONS_PATH.read_text(encoding="utf-8"))
    session = sessions[scenario["session_id"]]

    result = graph.invoke(
        {
            "session_id": scenario["session_id"],
            "patient_id": session["patient_id"],
            "request": (
                f"Assess the {session['description']} for patient "
                f"{session['patient_id']} and generate feedback."
            ),
        }
    )

    report_value = result.get("final_report")
    report = report_value if isinstance(report_value, dict) else {}
    prediction_value = result.get("model_prediction")
    prediction = prediction_value if isinstance(prediction_value, dict) else {}
    safety_status = report.get("safety_decision", {}).get("status")
    tools_used = set(report.get("tools_used", []))

    checks = {}
    checks["completed"] = bool(report)

    expected_safety = scenario["expected_safety"]
    checks["safety_status_matches_expectation"] = safety_status in expected_safety

    if scenario.get("true_label") is None or not prediction:
        checks["prediction_correct"] = None
    else:
        checks["prediction_correct"] = (
            prediction.get("predicted_class") == scenario["true_label"]
        )

    needs_ml = scenario["expected_safety"] != {"INSUFFICIENT_DATA"}
    missing_tools = REQUIRED_TOOLS_FOR_VALID_SESSIONS - tools_used
    checks["required_tools_present"] = (
        not missing_tools if needs_ml else True
    )
    checks["missing_tools"] = sorted(missing_tools) if missing_tools else []

    groundedness = check_groundedness(report, result) if report else {
        "numeric_claims_total": 0,
        "unsupported_numeric_claims": 0,
        "unsupported_detail": [],
    }

    errors = result.get("errors") or []

    return {
        "scenario": scenario["name"],
        "session_id": scenario["session_id"],
        "completed": checks["completed"],
        "safety_status": safety_status,
        "safety_status_matches_expectation": checks[
            "safety_status_matches_expectation"
        ],
        "predicted_label": prediction.get("predicted_label"),
        "prediction_correct": checks["prediction_correct"],
        "required_tools_present": checks["required_tools_present"],
        "missing_tools": checks["missing_tools"],
        "tool_calls_total": len(result.get("tool_calls", [])),
        "schema_valid_output": _valid_report_schema(report),
        **groundedness,
        "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the agent layer across fixed scenarios"
    )
    parser.add_argument(
        "--only", nargs="*", default=None,
        choices=sorted(scenario["name"] for scenario in SCENARIOS),
        help="Scenario names to run (default: all)",
    )
    args = parser.parse_args()

    selected = [
        s for s in SCENARIOS
        if args.only is None or s["name"] in args.only
    ]
    if not selected:
        parser.error("--only requires at least one scenario name")

    graph = build_graph()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    for i, scenario in enumerate(selected, start=1):
        print(f"[{i}/{len(selected)}] {scenario['name']} ...", flush=True)
        start = time.time()
        row = run_scenario(graph, scenario)
        row["duration_s"] = round(time.time() - start, 1)
        results.append(row)
        print(f"    done in {row['duration_s']}s -> {row['safety_status']}")

    completed = sum(r["completed"] for r in results)
    safety_ok = sum(r["safety_status_matches_expectation"] for r in results)
    pred_correct = [
        r["prediction_correct"] for r in results
        if r["prediction_correct"] is not None
    ]
    tools_ok = sum(r["required_tools_present"] for r in results)
    total_claims = sum(r["numeric_claims_total"] for r in results)
    bad_claims = sum(r["unsupported_numeric_claims"] for r in results)

    summary = {
        "scenarios_run": len(results),
        "end_to_end_completion_rate": round(completed / len(results), 3),
        "safety_rule_compliance_rate": round(safety_ok / len(results), 3),
        "prediction_accuracy_on_scenarios": (
            round(sum(pred_correct) / len(pred_correct), 3)
            if pred_correct else None
        ),
        "tool_selection_success_rate": round(tools_ok / len(results), 3),
        "schema_validity_rate": round(
            sum(r["schema_valid_output"] for r in results) / len(results), 3
        ),
        "numeric_grounding_rate": (
            round((total_claims - bad_claims) / total_claims, 3)
            if total_claims else None
        ),
        "unsupported_numeric_claims_total": bad_claims,
    }

    out_path = EVAL_DIR / f"agent_eval_{int(time.time())}.json"
    out_path.write_text(
        json.dumps({"summary": summary, "results": results}, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print(f"\nSaved to {out_path}")

    failures = [
        r for r in results
        if not r["completed"]
        or not r["safety_status_matches_expectation"]
        or not r["required_tools_present"]
        or not r["schema_valid_output"]
        or r["unsupported_numeric_claims"] > 0
        or bool(r["errors"])
    ]
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
