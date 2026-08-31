# Knee Rehabilitation Multi-Agent Assistant (KNEE-PAD)

A tool-grounded multi-agent system that analyzes **EMG + IMU sensor data** from
patients performing knee rehabilitation exercises after total knee
arthroplasty (TKA), classifies exercise execution quality with a trained
machine-learning model, enforces deterministic safety gates, and generates
structured feedback for patients and clinicians.

Built on the [KNEE-PAD](https://arxiv.org/html/2504.14783v1) dataset using
LangGraph + OpenAI (gpt-4o-mini).

> **Scope statement.** This system assesses *exercise execution quality*
> (movement deviations, activation patterns, bilateral asymmetry). It does
> **not** diagnose conditions, prescribe treatment, or replace clinical
> judgment. All automated output is preliminary and routed through explicit
> safety gates.

---

## 1. Problem

Post-TKA patients must retrain movement quality through supervised
rehabilitation exercises. Compensatory patterns — shifting weight to the
healthy leg, incomplete range of motion, hip-hiking during gait — slow
recovery but are hard for patients to perceive on their own, and therapists
cannot watch every home session.

**Goal:** given a wearable-sensor recording of one exercise repetition series,
automatically detect the specific execution deviation (or correct execution)
and produce safe, evidence-grounded feedback.

Formally: subject-independent 9-class classification —

| Exercise | Correct | Deviation classes |
|---|---|---|
| Squat | 0 | weight transfer to healthy leg (1), injured leg placed forward (2) |
| Seated leg extension | 3 | incomplete ROM (4), thigh lifted from chair (5) |
| Walking | 6 | knee not fully extended (7), hip abduction compensation (8) |

## 2. Dataset

- **KNEE-PAD**: 31 subjects (18–68) with knee pathologies, Delsys Trigno Avanti sensors
- **EMG**: 8 channels (rectus femoris, hamstrings, tibialis anterior, gastrocnemius × right/left) @ 1259.26 Hz
- **IMU**: 8 sensors × 6 axes (accel + gyro) @ 148.15 Hz
- 2,086 recorded trials; 2 invalid (empty recordings) → 2,084 used
- Raw data lives in `dataset/dataset/Subject_*/<label>/Trial_*/{emg.npy,imu.npy}`
  (**not included in this repository**). Run `python data_inspection.py` after
  placing the dataset to generate the local `dataset_summary.csv` audit.

## 3. ML architecture (frozen backbone)

```
EMG (8, N) ─┐
            ├─ 4 temporal windows × [48 EMG + 64 IMU + 16 asymmetry features]
IMU (48,N) ─┘
            = 512-dimensional feature vector
            ↓
ExtraTrees classifier (subject-independent training)
            ↓
predicted class + full probability distribution
```

**Honest performance** (subject-held-out; the model never saw these patients):

| Metric | Cross-validation | Held-out test |
|---|---|---|
| Accuracy | 0.704 ± 0.021 | **0.700** |
| Macro F1 | 0.669 ± 0.048 | **0.565** |
| Weighted F1 | 0.685 | 0.683 |

Training artifacts: `outputs/stage5e_extratrees_final/` (model joblib, feature
schema, config). Inference reference: `stage6.py`.

## 4. Agent architecture

The LLM never owns the facts — tools do. Every numeric claim traces to a
function call; every safety decision is deterministic code.

```mermaid
flowchart TD
    START([User request]) --> SUP[Supervisor<br/>deterministic pre-validation<br/>+ routing]
    SUP -- reject --> REP[Report agent]
    SUP -- full_assessment --> SEN[Sensor / ML analyst<br/>deterministic tool pipeline]
    SEN -- invalid data or no prediction --> SAFE[Safety gate<br/>pure Python, no LLM]
    SEN -- valid --> KNW[Knowledge agent<br/>TF-IDF retrieval over curated KB]
    KNW --> REH[Rehab reasoning agent<br/>protocol + baseline comparison]
    REH --> SAFE
    SAFE --> REP
    REP --> END([Structured report])
```

### Nodes

| Node | Type | Responsibility |
|---|---|---|
| `supervisor` | LLM + pre-validation | existence checks (no LLM cost), routes request |
| `sensor_analyst` | deterministic | loads signals, validates, extracts 512 features, runs the frozen model, computes metrics |
| `knowledge` | LLM + TF-IDF tool | retrieves sourced clinical background |
| `rehab_reasoner` | LLM | compares findings vs protocol & patient baseline; may flag clinician review |
| `safety_review` | **pure Python** | applies calibrated thresholds; cannot be overridden by any LLM |
| `report` | LLM (schema-enforced) | formats evidence into patient/clinician texts; numerics overwritten from ground truth |

Agents receive a **structured evidence object** (prediction, signal quality,
EMG/IMU/asymmetry metrics) rather than raw text, and the final report
separates `model_prediction` (machine fact) from `clinical_interpretation`
(LLM statement with listed evidence basis).

## 5. Tools

| Group | Tools |
|---|---|
| Sensor | `load_trial_data`, `validate_sensor_data`, `get_signal_quality`, `extract_session_features`, `calculate_emg_metrics`, `calculate_imu_metrics`, `calculate_bilateral_asymmetry` |
| ML | `run_knee_pad_model`, `get_prediction_explanation` |
| Patient | `get_patient_history`, `get_rehabilitation_protocol` |
| Knowledge | `search_rehab_evidence` (TF-IDF over curated markdown KB) |

Feature extraction calls the original Stage-4 implementation directly, so
training/inference preprocessing can never diverge.

## 6. Safety logic

Deterministic gate (`agents/nodes/safety_agent.py`) applied in strict order:

| Condition | Outcome |
|---|---|
| sensor validation failed or quality < 0.60 | `INSUFFICIENT_DATA` |
| model confidence < 0.50 | `REPEAT_MEASUREMENT` |
| rehab reasoning flags persistent deviation | `CLINICIAN_REVIEW` |
| otherwise | `SAFE_TO_REPORT` |

Threshold provenance:
- confidence threshold **calibrated** on subject-held-out predictions —
  accepted-set accuracy rises 0.700 → 0.782 at the 0.50 cut; full table in
  `outputs/confidence_calibration.json`
- these are **engineering thresholds, not clinically validated** safety limits

## 7. Data: real vs synthetic

| Component | Status |
|---|---|
| EMG/IMU recordings | **real** KNEE-PAD data |
| Trained ExtraTrees model + feature schema | real, frozen (`extratrees-v1-stage5e`) |
| Patient profiles, surgery history, baselines, prior sessions | **synthetic demo fixtures** (`data/patients.json`, generated by `generate_fixtures.py`) |
| Rehabilitation protocols | curated prototype content (`data/protocols.json`) |
| Clinical knowledge base | curated excerpts (`agents/knowledge/*.md`) |

Patient IDs map to KNEE-PAD subjects; held-out subjects (9, 10, 16, 18, 24, 28)
are tagged `"data_split": "held-out test subject"` so demos can honestly claim
generalization.

## 8. Running it

### Prerequisites

- Python 3.11 or newer
- An OpenAI API key for live assessments
- KNEE-PAD recordings under `dataset/dataset/` (not included in this repository)

The checked-in model artifact and demo fixture files are already present, so
you do not need to retrain the model to use the platform.

```powershell
# 1. From the repository root, create and activate an environment
python -m venv .venv
.venv\Scripts\Activate.ps1
.venv\Scripts\pip install -r requirements.txt

# 2. Create the environment file, then replace the placeholder with your key
Copy-Item .env.example .env
notepad .env

# 3. Place the KNEE-PAD dataset under dataset/dataset/

# 4. Audit the recordings (this creates dataset_summary.csv)
python data_inspection.py

# 5. Rebuild synthetic patient/session fixtures only if the dataset changed
python generate_fixtures.py

# 6. Start the local platform
python platform_server.py
# Keep this terminal running. Open http://127.0.0.1:8000 in your browser.
```

On macOS/Linux, activate the environment with `source .venv/bin/activate` and
run the same Python commands. You can skip steps 3–5 when using the fixture
and dataset files already present locally.

### Using the local platform

1. Open `http://127.0.0.1:8000`.
2. Choose a recorded session. The patient and recording description are filled
   in automatically.
3. Enter a question, or use the suggested question.
4. Select **Run assessment** and wait for the workflow to finish.
5. Read the result from top to bottom:
   - **What this means** is the plain-language interpretation.
   - **Model finding** is the machine-learning prediction and confidence.
   - **Signal quality** tells you whether the recording was usable.
   - **Safety decision** is a deterministic gate and cannot be overridden by
     the language model.
   - **Decision trace** lists the tools and checks used.
   - **For the patient** and **For the clinician** provide separate wording
     for each audience.
   - **Details** contains the structured evidence for inspection.
6. Stop the server with `Ctrl+C` when finished. Reports are saved in
   `outputs/agent_reports/`.

The platform never returns raw EMG/IMU arrays to the browser. It returns the
structured metrics, prediction, safety result, evidence, and explanations.
An `OPENAI_API_KEY` is required because the supervisor, knowledge, reasoning,
and report stages use the configured language model.

### Command-line and developer alternatives

```powershell
# Run one assessment without the web interface
python demo.py --session s024_walking

# Open LangGraph Studio with full node/tool tracing
langgraph dev        # opens LangGraph Studio

# Save a static workflow diagram
python visualize.py --png

# Evaluate the agent layer across fixed scenarios
python evaluate_agents.py
```

Example CLI output (abridged):

```
MODEL PREDICTION
Label      : wrong_leg_extension_incomplete_rom
Confidence : 0.71

SAFETY REVIEW (deterministic)
Status     : CLINICIAN_REVIEW
  [PASS] sensor_data_valid
  [PASS] signal_quality 1.0
  [PASS] model_confidence 0.714
  [FAIL] protocol_conflict

PATIENT FEEDBACK
You've been working hard on your leg extensions, but ... focus on getting
that full range of motion, especially the last bit of extension ...
```

Reports persist to `outputs/agent_reports/<session_id>_report.json`.

## 9. Agent-layer evaluation

`evaluate_agents.py` runs fixed scenarios and measures:

| Metric | Result |
|---|---|
| End-to-end completion rate | 1.00 |
| Safety-rule compliance rate | 1.00 |
| Tool-selection success rate | 1.00 |
| Output schema validity | 1.00 |
| Numeric grounding (claims traceable to tool outputs) | 1.00 |
| Prediction accuracy on scenarios | 0.75 |

Scenarios include: valid deviation, correct prediction with abnormal
biomechanics, low-confidence rejection, corrupted-sensor abort, and
model-vs-truth disagreement. Latest results: `outputs/agent_evaluation/`.

## 10. Limitations

- **Not a medical device.** No clinical validation; thresholds are engineering choices.
- Model Macro F1 on unseen patients is modest (0.565); walking-error classes are weakest — hence mandatory confidence gating.
- IMU-derived metrics are movement-intensity proxies, **not** validated joint-angle ROM; EMG RMS is an activation metric, **not** strength.
- Patient histories, protocols and the knowledge base are prototype fixtures.
- Session state cache is in-process memory (single-process deployment assumed).
- The knowledge retrieval is TF-IDF ranking over 5 curated documents — deliberately simple and source-controlled, not a clinical search engine.

## 11. Project structure

```
├── agents/
│   ├── config.py            # paths, labels, thresholds
│   ├── state.py             # shared LangGraph state + input schema
│   ├── schemas.py           # pydantic contracts for agent outputs
│   ├── graph.py             # workflow wiring
│   ├── nodes/               # supervisor, sensor, knowledge, rehab, safety, report, evidence
│   ├── tools/               # sensor, ml, patient, knowledge tools + session cache
│   └── knowledge/           # curated clinical KB (markdown)
├── data/                    # patients, sessions, protocols (JSON fixtures)
├── data_inspection.py       # raw-dataset audit and summary generator
├── features_extractor.py    # baseline EMG/IMU feature extraction
├── train_classifier.py      # baseline model training and evaluation
├── stage*.py                # later ML experiments (stages 3–6)
├── demo.py                  # CLI entrypoint
├── evaluate_agents.py       # agent-layer evaluation harness
├── generate_fixtures.py     # rebuilds patient/session registry
├── visualize.py             # mermaid/PNG/ASCII workflow diagrams
├── langgraph.json           # LangGraph Studio configuration
└── outputs/                 # model artifacts, reports, evaluations
```

## 12. Credits

- Dataset: **KNEE-PAD** — wearable EMG/IMU rehabilitation exercise corpus
- Orchestration: [LangGraph](https://github.com/langchain-ai/langgraph)
- LLM: OpenAI gpt-4o-mini (role-specialized agents, not independent models)

*Developed as a university research prototype for multi-agent rehabilitation
assessment.*
