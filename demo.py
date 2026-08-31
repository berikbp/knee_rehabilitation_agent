import argparse
import json
import sys
from pathlib import Path

from agents import build_graph

PROJECT_ROOT = Path(__file__).resolve().parent
SESSIONS_PATH = PROJECT_ROOT / "data" / "sessions.json"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "agent_reports"


def print_header(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="KNEE-PAD multi-agent rehabilitation assistant demo"
    )
    parser.add_argument("--session", default="demo_001")
    parser.add_argument("--request", default=None)
    args = parser.parse_args()

    graph = build_graph()

    sessions = json.loads(SESSIONS_PATH.read_text(encoding="utf-8"))
    if args.session not in sessions:
        print(f"Unknown session '{args.session}'. Available: {sorted(sessions)}")
        sys.exit(1)

    session = sessions[args.session]
    request = args.request or (
        f"Assess the latest {session['description']} for patient "
        f"{session['patient_id']} and generate rehabilitation feedback."
    )

    initial_state = {
        "session_id": args.session,
        "patient_id": session["patient_id"],
        "request": request,
    }

    print_header("KNEE-PAD MULTI-AGENT REHABILITATION ASSISTANT")
    print(f"Session : {args.session}")
    print(f"Patient : {session['patient_id']}")
    print(f"Request : {request}")

    final_state = graph.invoke(initial_state)

    plan = final_state.get("plan", {})
    print_header("SUPERVISOR")
    print(f"Route   : {plan.get('route', 'n/a')}")
    print(f"Plan    : {plan.get('rationale', 'n/a')}")

    print_header("TOOL CALL TRACE")
    for tc in final_state.get("tool_calls", []):
        print(f"  [{tc['agent']:<16}] {tc['tool']}({tc['args']})")

    prediction = final_state.get("model_prediction")
    if prediction:
        print_header("MODEL PREDICTION (from run_knee_pad_model)")
        print(f"Label      : {prediction['predicted_label']}")
        print(f"Confidence : {prediction['confidence']:.2f}")

    safety = final_state.get("safety_result", {})
    print_header("SAFETY REVIEW (deterministic)")
    print(f"Status     : {safety.get('status', 'NOT_RUN')}")
    for check in safety.get("checks", []):
        mark = "PASS" if check.get("passed") else "FAIL"
        value = check.get("value", "")
        print(f"  [{mark}] {check['check']} {value}")

    report = final_state.get("final_report")
    if not report:
        print("\nNo report generated.")
        for err in final_state.get("errors", []):
            print(f"ERROR: {err}")
        sys.exit(1)

    print_header("ASSESSMENT")
    interp = report.get("clinical_interpretation", {})
    print(interp.get("statement", "n/a"))
    issues = report.get("detected_issues", [])
    if issues:
        print("Detected issues:")
        for issue in issues:
            print(f"  - {issue['issue']} [{issue['evidence_source']}]")
    print(f"Trend          : {report.get('trend', 'n/a')}")
    print(f"Recommendation : {report.get('recommendation', 'n/a')}")

    print_header("PATIENT FEEDBACK")
    print(report["patient_feedback"])

    print_header("CLINICIAN SUMMARY")
    print(report["clinician_summary"])

    prediction = report.get("model_prediction", {})
    safety_decision = report.get("safety_decision", {})
    print_header("EVIDENCE GROUNDING")
    print(
        f"Model prediction : {prediction.get('class')} "
        f"(confidence {prediction.get('confidence')})"
    )
    print(f"Model version    : {prediction.get('model_version')}")
    print(f"Safety decision  : {safety_decision.get('status')}")
    print(f"Interpret. basis : {', '.join(interp.get('basis', []))}")
    for tool_name in report["tools_used"]:
        print(f"  tool used: {tool_name}")

    print_header("DONE")
    print(f"Report saved to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
