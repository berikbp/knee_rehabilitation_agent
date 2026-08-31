"""Generate the full patient/session fixture registry from dataset metadata.

Patient demographics are SYNTHETIC demo fixtures generated deterministically
from the subject id. Sensor recordings referenced by sessions are real
KNEE-PAD data.

Existing hand-written demo entries are preserved.
"""

import json
import random
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = PROJECT_ROOT / "dataset_summary.csv"
PATIENTS_PATH = PROJECT_ROOT / "data" / "patients.json"
SESSIONS_PATH = PROJECT_ROOT / "data" / "sessions.json"

HELD_OUT_SUBJECTS = {9, 10, 16, 18, 24, 28}

EXERCISE_LABELS = {
    "squat": 0,
    "leg_extension": 3,
    "walking": 6,
}

SIDES = ["right", "left"]
NOTES = [
    "good adherence to home program",
    "reports mild discomfort at end range",
    "quadriceps inhibition typical at this stage",
    "needs verbal cueing for tempo control",
    "motivated, progresses quickly",
    "mild swelling after intense sessions",
]

PRESERVED_PATIENT_IDS = {"P009", "P016", "P018", "P028"}
PRESERVED_SESSION_IDS = {
    "demo_001",
    "demo_002",
    "demo_003",
    "demo_004_home",
    "demo_005_low_confidence",
}


def synthesize_profile(patient_id: str, subject_id: int) -> dict:
    rng = random.Random(f"knee-pad-{subject_id}")
    age = rng.randint(45, 70)
    sex = rng.choice(["F", "M"])
    affected_side = rng.choice(SIDES)
    weeks_since_surgery = rng.randint(6, 16)
    # Preserve the legacy RNG sequence so fixing the duplicated side draw does
    # not change pathology, baseline or notes in regenerated fixtures.
    rng.choice(SIDES)
    split = (
        "held-out test subject"
        if subject_id in HELD_OUT_SUBJECTS
        else "train subject"
    )
    return {
        "patient_id": patient_id,
        "knee_pad_subject": subject_id,
        "data_split": split,
        "age": age,
        "sex": sex,
        "surgery": f"total knee arthroplasty, {affected_side} knee",
        "weeks_since_surgery": weeks_since_surgery,
        "affected_side": affected_side,
        "pathology_history": rng.choice(
            [
                "osteoarthritis",
                "osteoarthritis with meniscus repair history",
                "osteoarthritis, cruciate ligament injury history",
            ]
        ),
        "prescribed_protocol": ["squat", "leg_extension", "walking"],
        "constraints": [
            "avoid loaded flexion beyond 90 degrees without supervision"
        ],
        "baseline": {
            "rom_degrees": {
                "current": rng.randint(80, 105),
                "target": rng.randint(115, 125),
            },
            "previous_sessions": [],
        },
        "notes": rng.choice(NOTES),
    }


def main():
    summary = pd.read_csv(SUMMARY_PATH)
    valid = summary[summary["status"] == "valid"]

    patients = json.loads(
        PATIENTS_PATH.read_text(encoding="utf-8-sig")
    ) if PATIENTS_PATH.exists() else {}
    sessions = json.loads(
        SESSIONS_PATH.read_text(encoding="utf-8-sig")
    ) if SESSIONS_PATH.exists() else {}
    original_patient_ids = set(patients)
    original_session_ids = set(sessions)

    added_patients = 0
    repaired_patients = 0
    added_sessions = 0

    for subject_id in sorted(valid["subject_id"].unique()):
        patient_id = f"P{subject_id:03d}"
        subject_rows = valid[valid["subject_id"] == subject_id]

        if patient_id not in patients:
            patients[patient_id] = synthesize_profile(
                patient_id, int(subject_id)
            )
            added_patients += 1
        elif patient_id not in PRESERVED_PATIENT_IDS:
            expected = synthesize_profile(patient_id, int(subject_id))
            expected_side = expected["affected_side"]
            expected_surgery = expected["surgery"]
            if (
                patients[patient_id].get("affected_side") != expected_side
                or patients[patient_id].get("surgery") != expected_surgery
            ):
                patients[patient_id]["affected_side"] = expected_side
                patients[patient_id]["surgery"] = expected_surgery
                repaired_patients += 1

        for exercise, base_label in EXERCISE_LABELS.items():
            session_id = f"s{subject_id:03d}_{exercise}"
            if session_id in sessions:
                continue

            candidates = subject_rows[
                subject_rows["label"].isin(
                    [base_label, base_label + 1, base_label + 2]
                )
                & (subject_rows["emg_samples"] > 0)
            ]
            if candidates.empty:
                continue

            row = candidates.sort_values("label").iloc[0]
            sessions[session_id] = {
                "patient_id": patient_id,
                "subject_id": int(subject_id),
                "label": int(row["label"]),
                "trial": str(row["trial"]),
                "description": (
                    f"{exercise.replace('_', ' ')} session "
                    f"(true class {int(row['label'])})"
                ),
            }
            added_sessions += 1

    PATIENTS_PATH.write_text(
        json.dumps(patients, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    SESSIONS_PATH.write_text(
        json.dumps(sessions, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"patients total : {len(patients)} (+{added_patients} generated)")
    print(f"patients repaired: {repaired_patients}")
    print(f"sessions total : {len(sessions)} (+{added_sessions} generated)")
    print(
        "preserved demo entries:",
        len(PRESERVED_PATIENT_IDS & original_patient_ids),
        "patients,",
        len(PRESERVED_SESSION_IDS & original_session_ids),
        "sessions",
    )


if __name__ == "__main__":
    main()
