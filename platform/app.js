const state = {
  sessions: [],
  byId: new Map(),
};

const $ = (id) => document.getElementById(id);

function setText(id, value) {
  $(id).textContent = value === null || value === undefined || value === "" ? "—" : String(value);
}

function formatNumber(value, digits = 3) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

function percent(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(100, value * 100));
}

function showInputError(message) {
  const box = $("input-error");
  box.textContent = message || "";
  box.hidden = !message;
}

function updateSessionFacts() {
  const selected = state.byId.get($("session").value);
  setText("patient", selected?.patient_id);
  setText("recording", selected?.description);
  if (selected && !$("request").value.trim()) {
    $("request").value = `Explain the ${selected.description} for patient ${selected.patient_id} and give clear rehabilitation feedback.`;
  }
  $("run-assessment").disabled = !selected;
}

function safetyClass(status) {
  if (!status) return "";
  if (status === "SAFE_TO_REPORT") return "safe";
  if (status === "CLINICIAN_REVIEW") return "review";
  if (status === "REPEAT_MEASUREMENT") return "repeat";
  return "insufficient";
}

function readableStatus(status) {
  return (status || "NOT_EVALUATED").replaceAll("_", " ");
}

function renderTrace(data) {
  const trace = $("trace");
  trace.replaceChildren();
  const calls = Array.isArray(data.tool_calls) ? data.tool_calls : [];
  const failedTools = new Set((data.errors || []).map((error) => String(error).split(" ")[0]));
  if (!calls.length) {
    const item = document.createElement("p");
    item.className = "helper";
    item.textContent = "No tool calls were recorded.";
    trace.append(item);
    return;
  }
  calls.forEach((call) => {
    const item = document.createElement("div");
    item.className = `trace-item${failedTools.has(call.tool) ? " failed" : ""}`;
    const dot = document.createElement("span");
    dot.setAttribute("aria-hidden", "true");
    const content = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = call.tool || "workflow step";
    const detail = document.createElement("small");
    detail.textContent = call.agent ? `Handled by ${call.agent}` : "Completed";
    content.append(title, detail);
    item.append(dot, content);
    trace.append(item);
  });
}

function renderResults(data) {
  const report = data.final_report || {};
  const prediction = data.model_prediction || report.model_prediction || {};
  const safety = data.safety_result || report.safety_decision || {};
  const quality = data.signal_quality || {};
  const asymmetry = data.asymmetry_metrics || {};
  const status = safety.status || "NOT_EVALUATED";

  $("results").hidden = false;
  $("empty-state").hidden = true;
  $("result-error").hidden = !data.errors?.length;
  $("result-error").textContent = (data.errors || []).join(" ");
  setText("result-title", report.exercise ? `${report.exercise.replaceAll("_", " ")} session` : "Assessment result");
  setText("result-subtitle", `${data.plan?.rationale || "Evidence collected from the selected recording."}`);
  const pill = $("safety-pill");
  pill.textContent = readableStatus(status);
  pill.className = `safety-pill ${safetyClass(status)}`;
  setText("assessment-statement", report.clinical_interpretation?.statement || "No interpretation was generated.");
  setText("safety-note", report.safety_decision?.note || "The deterministic safety gate did not return a note.");
  const issues = Array.isArray(report.detected_issues) ? report.detected_issues : [];
  const issuesBlock = $("issues-block");
  const issuesList = $("issues-list");
  issuesList.replaceChildren();
  issues.forEach((issue) => {
    const item = document.createElement("li");
    item.textContent = issue.evidence_source
      ? `${issue.issue} (evidence: ${issue.evidence_source})`
      : issue.issue;
    issuesList.append(item);
  });
  issuesBlock.hidden = !issues.length;

  const label = prediction.predicted_label || prediction.class;
  setText("model-label", label);
  const confidence = Number(prediction.confidence);
  setText("confidence-value", Number.isFinite(confidence) ? `${formatNumber(confidence, 2)} confidence` : "—");
  $("confidence-meter").style.width = `${percent(confidence)}%`;
  const overallQuality = Number(quality.overall ?? report.derived_metrics?.signal_quality);
  setText("quality-value", Number.isFinite(overallQuality) ? formatNumber(overallQuality, 2) : "—");
  setText("quality-value-detail", Number.isFinite(overallQuality) ? `${Math.round(percent(overallQuality))}%` : "—");
  $("quality-meter").style.width = `${percent(overallQuality)}%`;
  const overallAsymmetry = Number(asymmetry.overall_mean_asymmetry ?? report.derived_metrics?.bilateral_asymmetry_overall);
  setText("asymmetry-value", Number.isFinite(overallAsymmetry) ? formatNumber(overallAsymmetry, 3) : "—");

  setText("patient-feedback", report.patient_feedback);
  setText("clinician-summary", report.clinician_summary);
  setText("recommendation", report.recommendation);
  setText("trend", report.trend);
  $("evidence-json").textContent = JSON.stringify({
    sensor_status: data.sensor_status,
    signal_quality: data.signal_quality,
    model_prediction: data.model_prediction,
    safety_result: data.safety_result,
    detected_issues: report.detected_issues,
    evidence_claims: report.evidence_claims,
  }, null, 2);
  renderTrace(data);
}

async function loadSessions() {
  try {
    const response = await fetch("/api/sessions");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Sessions could not be loaded.");
    state.sessions = data.sessions || [];
    state.byId = new Map(state.sessions.map((session) => [session.session_id, session]));
    const select = $("session");
    select.replaceChildren();
    state.sessions.forEach((session) => {
      const option = document.createElement("option");
      option.value = session.session_id;
      option.textContent = `${session.session_id} · ${session.description}`;
      select.append(option);
    });
    select.disabled = !state.sessions.length;
    $("run-assessment").disabled = !state.sessions.length;
    if (state.sessions.length) updateSessionFacts();
    else showInputError("No sessions are available in data/sessions.json.");
  } catch (error) {
    showInputError(error.message || "Sessions could not be loaded.");
  }
}

async function runAssessment() {
  const sessionId = $("session").value;
  if (!sessionId) return;
  showInputError("");
  $("result-error").hidden = true;
  $("results").hidden = true;
  $("empty-state").hidden = true;
  $("loading-state").hidden = false;
  $("run-assessment").disabled = true;
  try {
    const response = await fetch("/api/assess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: sessionId,
        patient_id: $("patient").textContent,
        request: $("request").value,
      }),
    });
    const data = await response.json();
    if (!response.ok || data.ok === false) throw new Error(data.detail || data.error || "Assessment failed.");
    renderResults(data);
  } catch (error) {
    $("empty-state").hidden = false;
    showInputError(error.message || "Assessment failed.");
  } finally {
    $("loading-state").hidden = true;
    $("run-assessment").disabled = !$("session").value;
  }
}

$("session").addEventListener("change", updateSessionFacts);
$("run-assessment").addEventListener("click", runAssessment);
loadSessions();
