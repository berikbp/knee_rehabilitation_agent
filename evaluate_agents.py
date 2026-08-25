import argparse
import json
import re
import sys
import time
from pathlib import Path

from agents import build_graph
from agents.tools import _cache

EVAL_DIR = Path("outputs/agent_evaluation")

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


def _allowed_numbers(session_id: str) -> set:
    allowed = set()
    for source in [
        Path("data/patients.json"),
        Path("data/protocols.json"),
        *Path("agents/knowledge").glob("*.md"),
    ]:
        _numbers_from(source.read_text(encoding="utf-8-sig"), allowed)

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


def check_groundedness(report: dict) -> dict:
    allowed = _allowed_numbers(report.get("session_id", ""))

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
            normalized = token.rstrip("0").rstrip(".") if "." in token else token
            matches = (
                token in allowed
                or normalized in allowed
                or any(a.startswith(token) or token.startswith(a) for a in allowed)
            )
            if not matches:
                unsupported.append({"field": ".".join(field_path), "number": token})

    return {
        "numeric_claims_total": total,
        "unsupported_numeric_claims": len(unsupported),
        "unsupported_detail": unsupported[:10],
    }


def run_scenario(graph, scenario: dict) -> dict:
    sessions = json.loads(Path("data/sessions.json").read_text(encoding="utf-8"))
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

    report = result.get("final_report") or {}
    prediction = result.get("model_prediction") or {}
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

    groundedness = check_groundedness(report) if report else {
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
        "schema_valid_output": isinstance(report, dict)
        and "clinical_interpretation" in report,
        **groundedness,
        "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the agent layer across fixed scenarios"
    )
    parser.add_argument(
        "--only", nargs="*", default=None,
        help="Scenario names to run (default: all)",
    )
    args = parser.parse_args()

    graph = build_graph()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    selected = [
        s for s in SCENARIOS
        if args.only is None or s["name"] in args.only
    ]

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

    failures = [r for r in results if not r["completed"]]
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
