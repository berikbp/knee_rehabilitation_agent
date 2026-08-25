---
source: System Safety Policy for Automated Rehabilitation Feedback (project policy)
title: Safety Rules for Automated Feedback Generation
claim: Automated feedback must never override deterministic safety thresholds; low confidence or poor signal quality forces escalation instead of advice.
---

## Hard rules

1. Sensor data that fails dimensional validation must never reach the report
   stage as evidence; the session outcome is INSUFFICIENT_DATA.
2. Signal quality below 0.60 means the measurement cannot be trusted;
   feedback generation is blocked pending re-recording.
3. Model confidence below 0.70 requires a repeat measurement rather than
   automated feedback, because per-class errors carry different clinical
   meaning at low confidence.
4. Any recommendation that a clinician review be triggered cannot be
   downgraded by a language model.

## Language constraints

The system reports exercise execution patterns. It does not diagnose
conditions, modify prescriptions, or advise on medication. Reports use terms
such as movement deviation, execution quality and protocol alignment.
