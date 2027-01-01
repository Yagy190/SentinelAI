"""Real-time equipment monitoring, fault simulation, alerting, and maintenance recommendations."""

from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional
import uuid
import numpy as np
import pandas as pd

from src.data_generator import _apply_degradation
from src.equipment import EQUIPMENT_CATALOG, FAILURE_MODES
from src.predict import PredictiveMaintenanceModel


class FleetMonitor:
    """Manages real-time telemetry, ML health scoring, alerting, and maintenance actions."""

    def __init__(self, model: Optional[PredictiveMaintenanceModel] = None, seed: int = 101) -> None:
        self.model = model or PredictiveMaintenanceModel()
        self.rng = np.random.default_rng(seed)
        self.buffers: Dict[str, Deque[dict]] = {}
        self.history: Dict[str, Deque[dict]] = {}
        self.faults: Dict[str, Optional[Dict[str, Any]]] = {}
        self.operating_hours: Dict[str, float] = {}
        self.latest_state: Dict[str, Dict[str, Any]] = {}
        self.alerts: List[Dict[str, Any]] = []
        self.downtime_saved_hours: float = 42.0
        self.maintenance_completed_count: int = 3
        self._init_fleet()

    def _init_fleet(self) -> None:
        """Seed each equipment with 15 healthy baseline readings."""
        now = datetime.now(timezone.utc)
        for idx, (eq_id, spec) in enumerate(EQUIPMENT_CATALOG.items()):
            self.buffers[eq_id] = deque(maxlen=25)
            self.history[eq_id] = deque(maxlen=60)
            self.faults[eq_id] = None
            self.operating_hours[eq_id] = 1200.0 + idx * 340.0

            for _ in range(15):
                sensors = _apply_degradation(spec, 0.0, "normal", self.rng)
                self.buffers[eq_id].append(
                    {
                        "timestamp": now.isoformat(),
                        "equipment_id": eq_id,
                        **sensors,
                    }
                )
            # Run initial prediction
            self._evaluate_equipment(eq_id, now.isoformat())

    def _evaluate_equipment(self, eq_id: str, timestamp: str) -> Dict[str, Any]:
        spec = EQUIPMENT_CATALOG[eq_id]
        buffer_df = pd.DataFrame(list(self.buffers[eq_id]))
        prediction = self.model.predict_from_buffer(buffer_df)
        latest_sensors = dict(self.buffers[eq_id][-1])
        latest_sensors.pop("timestamp", None)
        latest_sensors.pop("equipment_id", None)

        state = {
            "equipment_id": eq_id,
            "name": spec.name,
            "equipment_type": spec.equipment_type,
            "location": spec.location,
            "timestamp": timestamp,
            "operating_hours": round(self.operating_hours[eq_id], 1),
            "sensors": latest_sensors,
            "baseline": {
                "temperature_c": spec.baseline.temperature_c,
                "vibration_mms": spec.baseline.vibration_mms,
                "pressure_bar": spec.baseline.pressure_bar,
                "rpm": spec.baseline.rpm,
                "power_kw": spec.baseline.power_kw,
                "acoustic_db": spec.baseline.acoustic_db,
            },
            "active_fault_injection": self.faults[eq_id]["mode"] if self.faults[eq_id] else None,
            **prediction,
        }
        self.latest_state[eq_id] = state
        self.history[eq_id].append(
            {
                "timestamp": timestamp,
                **latest_sensors,
                "health_score": prediction["health_score"],
                "failure_probability": prediction["failure_probability"],
                "predicted_rul_hours": prediction["predicted_rul_hours"],
            }
        )
        self._process_alerts(state)
        return state

    def _process_alerts(self, state: Dict[str, Any]) -> None:
        eq_id = state["equipment_id"]
        risk = state["risk_level"]
        if risk not in ("WARNING", "CRITICAL"):
            return

        # Check if there is already an active/acknowledged alert for this equipment at >= severity
        existing = next(
            (
                a
                for a in self.alerts
                if a["equipment_id"] == eq_id and a["status"] in ("ACTIVE", "ACKNOWLEDGED")
            ),
            None,
        )
        if existing:
            # Escalate from WARNING to CRITICAL if needed, and refresh metrics
            if existing["severity"] == "WARNING" and risk == "CRITICAL":
                existing["severity"] = "CRITICAL"
                existing["status"] = "ACTIVE"
            existing["failure_probability"] = state["failure_probability"]
            existing["predicted_rul_hours"] = state["predicted_rul_hours"]
            existing["failure_mode"] = state["predicted_failure_mode"]
            existing["recommendation"] = state["recommendation"]
            existing["updated_at"] = state["timestamp"]
            return

        top_factor = state["contributing_factors"][0] if state["contributing_factors"] else None
        factor_note = (
            f"Primary anomaly: {top_factor['sensor']} ({top_factor['deviation_pct']:+.1f}% vs baseline)."
            if top_factor
            else ""
        )
        alert = {
            "alert_id": f"ALT-{uuid.uuid4().hex[:6].upper()}",
            "equipment_id": eq_id,
            "equipment_name": state["name"],
            "severity": risk,
            "status": "ACTIVE",
            "failure_mode": state["predicted_failure_mode"],
            "failure_probability": state["failure_probability"],
            "predicted_rul_hours": state["predicted_rul_hours"],
            "title": f"{risk}: {state['recommendation']['title']}",
            "message": (
                f"{eq_id} predicted failure risk {state['failure_probability']*100:.1f}% "
                f"(RUL ~{state['predicted_rul_hours']:.1f}h). {factor_note}"
            ),
            "recommendation": state["recommendation"],
            "created_at": state["timestamp"],
            "updated_at": state["timestamp"],
        }
        self.alerts.insert(0, alert)

    def step(self) -> Dict[str, Any]:
        """Advance all equipment by one telemetry tick and return fleet summary."""
        now_iso = datetime.now(timezone.utc).isoformat()
        for eq_id, spec in EQUIPMENT_CATALOG.items():
            fault = self.faults[eq_id]
            if fault is not None:
                fault["progress"] = min(1.0, fault["progress"] + fault["rate"])
                progress = fault["progress"]
                mode = fault["mode"]
            else:
                progress = 0.0
                mode = "normal"

            self.operating_hours[eq_id] += 0.25
            sensors = _apply_degradation(spec, progress, mode, self.rng)
            self.buffers[eq_id].append(
                {
                    "timestamp": now_iso,
                    "equipment_id": eq_id,
                    **sensors,
                }
            )
            self._evaluate_equipment(eq_id, now_iso)

        return self.get_fleet_snapshot()

    def inject_fault(self, equipment_id: str, failure_mode: str) -> Dict[str, Any]:
        """Start a simulated degradation trajectory on an equipment unit."""
        if equipment_id not in EQUIPMENT_CATALOG:
            raise KeyError(f"Unknown equipment_id: {equipment_id}")
        if failure_mode not in FAILURE_MODES or failure_mode == "normal":
            raise ValueError(f"Invalid failure_mode: {failure_mode}")

        # Start at 0.35 progress so anomaly becomes visible quickly, then escalates each tick
        self.faults[equipment_id] = {
            "mode": failure_mode,
            "progress": 0.38,
            "rate": 0.08,
        }
        return self.step()

    def perform_maintenance(self, equipment_id: str) -> Dict[str, Any]:
        """Reset equipment to healthy baseline and resolve open alerts."""
        if equipment_id not in EQUIPMENT_CATALOG:
            raise KeyError(f"Unknown equipment_id: {equipment_id}")

        spec = EQUIPMENT_CATALOG[equipment_id]
        self.faults[equipment_id] = None
        now_iso = datetime.now(timezone.utc).isoformat()

        # Refill buffer with healthy readings
        self.buffers[equipment_id].clear()
        for _ in range(15):
            sensors = _apply_degradation(spec, 0.0, "normal", self.rng)
            self.buffers[equipment_id].append(
                {
                    "timestamp": now_iso,
                    "equipment_id": equipment_id,
                    **sensors,
                }
            )

        # Resolve open alerts for this equipment
        saved_hours = 0.0
        for alert in self.alerts:
            if alert["equipment_id"] == equipment_id and alert["status"] != "RESOLVED":
                alert["status"] = "RESOLVED"
                alert["updated_at"] = now_iso
                saved_hours = max(
                    saved_hours,
                    float(alert["recommendation"].get("estimated_downtime_saved_hours", 12.0)),
                )

        if saved_hours > 0:
            self.downtime_saved_hours += saved_hours
        self.maintenance_completed_count += 1

        self._evaluate_equipment(equipment_id, now_iso)
        return self.get_fleet_snapshot()

    def acknowledge_alert(self, alert_id: str) -> Optional[Dict[str, Any]]:
        """Acknowledge an active alert."""
        now_iso = datetime.now(timezone.utc).isoformat()
        for alert in self.alerts:
            if alert["alert_id"] == alert_id:
                if alert["status"] == "ACTIVE":
                    alert["status"] = "ACKNOWLEDGED"
                    alert["updated_at"] = now_iso
                return alert
        return None

    def get_equipment_history(self, equipment_id: str) -> List[Dict[str, Any]]:
        if equipment_id not in self.history:
            raise KeyError(f"Unknown equipment_id: {equipment_id}")
        return list(self.history[equipment_id])

    def get_fleet_snapshot(self) -> Dict[str, Any]:
        equipment_list = list(self.latest_state.values())
        avg_health = (
            round(sum(e["health_score"] for e in equipment_list) / len(equipment_list), 1)
            if equipment_list
            else 100.0
        )
        open_alerts = [a for a in self.alerts if a["status"] in ("ACTIVE", "ACKNOWLEDGED")]
        critical_count = sum(1 for e in equipment_list if e["risk_level"] == "CRITICAL")
        warning_count = sum(1 for e in equipment_list if e["risk_level"] == "WARNING")

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "kpis": {
                "total_equipment": len(equipment_list),
                "average_health_score": avg_health,
                "active_alerts": len(open_alerts),
                "critical_equipment": critical_count,
                "warning_equipment": warning_count,
                "downtime_saved_hours": round(self.downtime_saved_hours, 1),
                "maintenance_completed": self.maintenance_completed_count,
            },
            "equipment": equipment_list,
            "alerts": self.alerts[:30],
        }
