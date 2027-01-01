const state = {
  selectedId: "CNC-MILL-01",
  fleet: null,
  history: [],
  ws: null,
  lastAnnouncedAlertId: null,
};

const el = (id) => document.getElementById(id);

function healthColor(score) {
  if (score >= 80) return "#16a34a";
  if (score >= 60) return "#eab308";
  if (score >= 40) return "#ea580c";
  return "#dc2626";
}

function announce(msg) {
  const region = el("live-announcer");
  if (region) region.textContent = msg;
}

async function fetchModelMetrics() {
  try {
    const res = await fetch("/api/model/metrics");
    if (!res.ok) return;
    const data = await res.json();
    const fc = data.failure_classifier || {};
    const rul = data.rul_regressor || {};
    const fmc = data.failure_mode_classifier || {};

    el("model-metrics").innerHTML = `
      <div class="metric-pill"><span>ROC-AUC</span><strong>${((fc.roc_auc || 0) * 100).toFixed(1)}%</strong></div>
      <div class="metric-pill"><span>F1 Score</span><strong>${((fc.f1_score || 0) * 100).toFixed(1)}%</strong></div>
      <div class="metric-pill"><span>Recall (24h)</span><strong>${((fc.recall || 0) * 100).toFixed(1)}%</strong></div>
      <div class="metric-pill"><span>Mode Accuracy</span><strong>${((fmc.accuracy || 0) * 100).toFixed(1)}%</strong></div>
      <div class="metric-pill"><span>RUL MAE</span><strong>${rul.mae_hours ?? "--"} h</strong></div>
      <div class="metric-pill"><span>Test Samples</span><strong>${data.dataset?.test_rows ?? "--"}</strong></div>
    `;

    const features = (data.top_features || []).slice(0, 6);
    const maxImp = features[0]?.importance || 0.3;
    el("feature-importance-list").innerHTML = features
      .map(
        (f) => `
        <li class="feature-bar-row">
          <div class="feature-bar-label">
            <span>${f.feature}</span>
            <span>${(f.importance * 100).toFixed(1)}%</span>
          </div>
          <div class="feature-bar-track">
            <div class="feature-bar-fill" style="width:${Math.min(100, (f.importance / maxImp) * 100)}%"></div>
          </div>
        </li>`
      )
      .join("");
  } catch (err) {
    console.error("Failed to fetch model metrics:", err);
  }
}

async function fetchHistory(equipmentId) {
  try {
    const res = await fetch(`/api/equipment/${encodeURIComponent(equipmentId)}/history`);
    if (!res.ok) return;
    const data = await res.json();
    state.history = data.history || [];
    drawCharts();
  } catch (err) {
    console.error("Failed to fetch history:", err);
  }
}

function renderFleet(snapshot) {
  state.fleet = snapshot;
  const kpis = snapshot.kpis;
  el("kpi-total").textContent = kpis.total_equipment;
  el("kpi-health").textContent = `${kpis.average_health_score}%`;
  el("kpi-alerts").textContent = kpis.active_alerts;
  el("kpi-risk-breakdown").textContent = `${kpis.critical_equipment} Critical · ${kpis.warning_equipment} Warning`;
  el("kpi-downtime").textContent = `${kpis.downtime_saved_hours}h`;
  el("kpi-maint-count").textContent = `${kpis.maintenance_completed} maintenance actions logged`;
  el("last-updated").textContent = new Date(snapshot.timestamp).toLocaleTimeString();

  const grid = el("fleet-grid");
  grid.innerHTML = snapshot.equipment
    .map((eq) => {
      const selectedClass = eq.equipment_id === state.selectedId ? "selected" : "";
      const fillCol = healthColor(eq.health_score);
      return `
      <article class="eq-card ${selectedClass}">
        <div class="eq-card-top">
          <div>
            <div class="eq-title">${eq.equipment_id}</div>
            <div class="eq-meta">${eq.name}</div>
          </div>
          <span class="badge badge-${eq.risk_level}">${eq.risk_level}</span>
        </div>
        <div class="health-bar-track" aria-label="Health score ${eq.health_score}%">
          <div class="health-bar-fill" style="width:${eq.health_score}%;background:${fillCol}"></div>
        </div>
        <div class="eq-metrics-row">
          <div class="eq-metric-cell"><span>Health</span><strong>${eq.health_score}%</strong></div>
          <div class="eq-metric-cell"><span>Fail Risk (24h)</span><strong>${(eq.failure_probability * 100).toFixed(1)}%</strong></div>
          <div class="eq-metric-cell"><span>Est. RUL</span><strong>${eq.predicted_rul_hours}h</strong></div>
        </div>
        <div class="eq-sensors-mini">
          <span>Temp: ${eq.sensors.temperature_c} °C</span>
          <span>Vib: ${eq.sensors.vibration_mms} mm/s</span>
          <span>Press: ${eq.sensors.pressure_bar} bar</span>
          <span>RPM: ${eq.sensors.rpm}</span>
        </div>
        <button type="button" class="btn ${selectedClass ? "btn-primary" : ""}" data-select-eq="${eq.equipment_id}">
          ${selectedClass ? "Inspecting Telemetry" : "Inspect Telemetry"}
        </button>
      </article>`;
    })
    .join("");

  grid.querySelectorAll("[data-select-eq]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedId = btn.getAttribute("data-select-eq");
      renderFleet(state.fleet);
      fetchHistory(state.selectedId);
    });
  });

  renderSelectedDiagnostics(snapshot);
  renderAlerts(snapshot.alerts || []);
}

function renderSelectedDiagnostics(snapshot) {
  const eq = snapshot.equipment.find((e) => e.equipment_id === state.selectedId) || snapshot.equipment[0];
  if (!eq) return;
  state.selectedId = eq.equipment_id;

  el("selected-eq-subtitle").textContent = `${eq.equipment_id} — ${eq.name} (${eq.location}) · Mode: ${eq.predicted_failure_mode.replace("_", " ")}`;

  el("contributing-list").innerHTML = (eq.contributing_factors || [])
    .map(
      (f) => `
      <li class="factor-item">
        <span><strong>${f.sensor}</strong> (${f.value} ${f.unit})</span>
        <span>${f.deviation_pct >= 0 ? "+" : ""}${f.deviation_pct}% vs baseline</span>
      </li>`
    )
    .join("");

  const rec = eq.recommendation || {};
  const actionsHtml = (rec.actions || []).map((a) => `<li>${a}</li>`).join("");
  const partsText = rec.parts && rec.parts.length ? rec.parts.join(", ") : "None required";
  el("recommendation-box").innerHTML = `
    <p><strong>${rec.title || "Routine Monitoring"}</strong> (${rec.urgency || "Routine"})</p>
    <ul>${actionsHtml}</ul>
    <p class="muted-text"><strong>Suggested Parts:</strong> ${partsText}</p>
  `;
}

function renderAlerts(alerts) {
  const list = el("alerts-list");
  if (!alerts.length) {
    list.innerHTML = `<p class="muted-text">No active alerts. All equipment operating normally.</p>`;
    return;
  }

  const newestActive = alerts.find((a) => a.status === "ACTIVE");
  if (newestActive && newestActive.alert_id !== state.lastAnnouncedAlertId) {
    state.lastAnnouncedAlertId = newestActive.alert_id;
    announce(`${newestActive.severity} alert for ${newestActive.equipment_id}: ${newestActive.title}`);
  }

  list.innerHTML = alerts
    .map(
      (a) => `
      <article class="alert-item sev-${a.severity} status-${a.status}">
        <div class="eq-card-top">
          <strong>${a.equipment_id} · ${a.severity}</strong>
          <span class="badge badge-${a.status === "RESOLVED" ? "NORMAL" : a.severity}">${a.status}</span>
        </div>
        <div>${a.message}</div>
        <div class="muted-text">Action: ${a.recommendation?.title || "Inspect equipment"}</div>
        ${
          a.status !== "RESOLVED"
            ? `<div class="alert-actions">
                ${a.status === "ACTIVE" ? `<button type="button" class="btn" data-ack="${a.alert_id}">Acknowledge</button>` : ""}
                <button type="button" class="btn btn-success" data-maint-eq="${a.equipment_id}">Log Maintenance</button>
              </div>`
            : ""
        }
      </article>`
    )
    .join("");

  list.querySelectorAll("[data-ack]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const alertId = btn.getAttribute("data-ack");
      await fetch(`/api/alerts/${encodeURIComponent(alertId)}/acknowledge`, { method: "POST" });
      refreshFleet();
    });
  });

  list.querySelectorAll("[data-maint-eq]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const eqId = btn.getAttribute("data-maint-eq");
      const res = await fetch(`/api/equipment/${encodeURIComponent(eqId)}/maintenance`, { method: "POST" });
      if (res.ok) {
        renderFleet(await res.json());
        fetchHistory(state.selectedId);
      }
    });
  });
}

function drawSeries(canvas, seriesList, yMin, yMax) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const pad = { top: 18, right: 16, bottom: 24, left: 40 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px system-ui";

  for (let i = 0; i <= 4; i++) {
    const y = pad.top + (plotH * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(w - pad.right, y);
    ctx.stroke();
    const val = yMax - ((yMax - yMin) * i) / 4;
    ctx.fillText(val.toFixed(0), 4, y + 4);
  }

  seriesList.forEach(({ values, color, label }, idx) => {
    if (!values.length) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    values.forEach((v, i) => {
      const x = pad.left + (plotW * i) / Math.max(1, values.length - 1);
      const norm = Math.max(0, Math.min(1, (v - yMin) / Math.max(1e-6, yMax - yMin)));
      const y = pad.top + plotH * (1 - norm);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = color;
    ctx.fillText(label, pad.left + idx * 140, 12);
  });
}

function drawCharts() {
  const hist = state.history;
  if (!hist.length) return;

  drawSeries(
    el("health-chart"),
    [
      { values: hist.map((p) => p.health_score), color: "#22c55e", label: "Health Score (%)" },
      { values: hist.map((p) => p.failure_probability * 100), color: "#ef4444", label: "Failure Risk (%)" },
    ],
    0,
    100
  );

  const temps = hist.map((p) => p.temperature_c);
  const vibs = hist.map((p) => p.vibration_mms * 10);
  const maxVal = Math.max(110, ...temps, ...vibs);

  drawSeries(
    el("sensor-chart"),
    [
      { values: temps, color: "#f97316", label: "Temp (°C)" },
      { values: vibs, color: "#38bdf8", label: "Vib (mm/s ×10)" },
    ],
    0,
    maxVal
  );
}

async function refreshFleet() {
  const res = await fetch("/api/fleet");
  if (res.ok) {
    renderFleet(await res.json());
  }
}

function connectWebSocket() {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${window.location.host}/ws/telemetry`);
  state.ws = ws;

  ws.onopen = () => {
    const pill = el("ws-status");
    pill.textContent = "Live Stream Connected";
    pill.className = "status-pill status-live";
  };

  ws.onmessage = (event) => {
    const snapshot = JSON.parse(event.data);
    renderFleet(snapshot);
    const eq = snapshot.equipment.find((e) => e.equipment_id === state.selectedId);
    if (eq) {
      state.history.push({
        timestamp: eq.timestamp,
        ...eq.sensors,
        health_score: eq.health_score,
        failure_probability: eq.failure_probability,
        predicted_rul_hours: eq.predicted_rul_hours,
      });
      if (state.history.length > 60) state.history.shift();
      drawCharts();
    }
  };

  ws.onclose = () => {
    const pill = el("ws-status");
    pill.textContent = "Reconnecting...";
    pill.className = "status-pill status-connecting";
    setTimeout(connectWebSocket, 2000);
  };
}

el("btn-inject-fault").addEventListener("click", async () => {
  const mode = el("fault-mode-select").value;
  const res = await fetch(`/api/equipment/${encodeURIComponent(state.selectedId)}/inject-fault`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ failure_mode: mode }),
  });
  if (res.ok) {
    renderFleet(await res.json());
    fetchHistory(state.selectedId);
  }
});

el("btn-perform-maint").addEventListener("click", async () => {
  const res = await fetch(`/api/equipment/${encodeURIComponent(state.selectedId)}/maintenance`, {
    method: "POST",
  });
  if (res.ok) {
    renderFleet(await res.json());
    fetchHistory(state.selectedId);
  }
});

fetchModelMetrics();
refreshFleet().then(() => fetchHistory(state.selectedId));
connectWebSocket();
