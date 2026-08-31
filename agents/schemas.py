from typing import Literal

from pydantic import BaseModel, Field


class SupervisorPlan(BaseModel):
    route: Literal["full_assessment", "reject"] = Field(
        description="Either 'full_assessment' to analyze the sensor session, "
        "or 'reject' if the request is not a valid rehabilitation assessment."
    )
    rationale: str = Field(description="Short explanation of the routing decision.")
    planned_steps: list[str] = Field(
        description="Ordered list of specialist agents that should run next."
    )


class SensorAnalystSummary(BaseModel):
    summary: str = Field(
        description="Factual 2-4 sentence summary of data validity, signal quality "
        "and the model prediction. Only use values returned by tools."
    )
    issues: list[str] = Field(
        default_factory=list,
        description="Any problems detected with sensors, features or prediction.",
    )


class EvidenceItem(BaseModel):
    claim: str
    source: str
    relevance: str


class KnowledgeSummary(BaseModel):
    findings: list[EvidenceItem] = Field(
        description="Retrieved evidence relevant to this case. Keep sources attached."
    )
    summary: str


class RehabAssessment(BaseModel):
    deviation_detected: bool = Field(
        description="True when the model prediction indicates a movement deviation."
    )
    deviation_name: str
    comparison_to_baseline: str = Field(
        description="How the current metrics compare to the patient baseline, "
        "based only on get_patient_history output."
    )
    protocol_alignment: str = Field(
        description="Whether execution matches or deviates from the prescribed "
        "rehabilitation protocol."
    )
    recommended_focus: list[str] = Field(
        description="Concrete correction cues drawn from the retrieved protocol "
        "and knowledge base. No invented exercises."
    )
    clinician_review_recommended: bool = False
    clinician_review_reason: str = ""


class SafetyResult(BaseModel):
    status: str
    checks: list[dict]


class DetectedIssue(BaseModel):
    issue: str = Field(
        description="Short name of one observed movement issue."
    )
    evidence_source: str = Field(
        description="Which evidence supports this: ML classification, EMG "
        "asymmetry metric, IMU metric, protocol comparison or baseline "
        "comparison."
    )


class FinalReport(BaseModel):
    assessment_statement: str = Field(
        description="One-sentence statement of what was observed in this "
        "session, phrased as exercise execution quality."
    )
    detected_issues: list[DetectedIssue] = Field(
        description="Issues supported by the provided evidence; empty list "
        "when execution was correct and metrics were unremarkable."
    )
    trend: str = Field(
        description="Comparison with the patient baseline from the evidence, "
        "or 'no baseline available'."
    )
    recommendation: str = Field(
        description="Coaching cue or next step drawn strictly from the "
        "protocol/evidence in the input. Never a treatment change."
    )
    patient_feedback: str = Field(
        description="Encouraging plain-language paragraph. Only reference "
        "facts present in the provided evidence."
    )
    clinician_summary: str = Field(
        description="Technical paragraph for a physiotherapist with concrete "
        "metrics and confidence values exactly as provided."
    )
