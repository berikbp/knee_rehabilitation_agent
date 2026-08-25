import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = PROJECT_ROOT / "dataset" / "dataset"

DATA_DIR = PROJECT_ROOT / "data"
KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "agent_reports"

MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "stage5e_extratrees_final"
    / "final_extratrees_model.joblib"
)
MODEL_CONFIG_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "stage5e_extratrees_final"
    / "stage5e_extratrees_config.json"
)
MODEL_SUMMARY_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "stage5e_extratrees_final"
    / "stage5e_final_summary.json"
)
FEATURE_IMPORTANCE_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "stage5e_extratrees_final"
    / "feature_importance.csv"
)

METADATA_COLUMNS = ["subject_id", "label", "trial_name", "trial_path"]

LABEL_NAMES = {
    0: "correct_squat",
    1: "wrong_squat_weight_transfer",
    2: "wrong_squat_injured_leg_forward",
    3: "correct_leg_extension",
    4: "wrong_leg_extension_incomplete_rom",
    5: "wrong_leg_extension_leg_lifted",
    6: "correct_walking",
    7: "wrong_walking_knee_not_fully_extended",
    8: "wrong_walking_hip_abduction",
}

EXERCISE_NAMES = {
    0: "squat", 1: "squat", 2: "squat",
    3: "leg_extension", 4: "leg_extension", 5: "leg_extension",
    6: "walking", 7: "walking", 8: "walking",
}

MODEL_VERSION = "extratrees-v1-stage5e"

EMG_SAMPLING_RATE = 1259.26
IMU_SAMPLING_RATE = 148.15

MIN_SIGNAL_QUALITY = 0.60
MIN_MODEL_CONFIDENCE = 0.50

CONFIDENCE_CALIBRATION_PATH = PROJECT_ROOT / "outputs" / "confidence_calibration.json"

LLM_MODEL = os.environ.get("KNEE_AGENT_LLM_MODEL", "gpt-4o-mini")
LLM_TEMPERATURE = 0.0


def load_env():
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


load_env()

for _directory in (DATA_DIR, REPORTS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)
