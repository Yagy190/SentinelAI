"""Inference engine for real-time failure probability, RUL, health score, and root-cause attribution."""

import json
from pathlib import Path
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd

from src.equipment import EQUIPMENT_CATALOG, MAINTENANCE_PLAYBOOK
from src.preprocessing import FEATURE_COLS, extract_features
from src.train_model import MODELS_DIR, train_models


class PredictiveMaintenanceModel:
    """Wraps trained failure classifier, RUL regressor, and failure mode classifier."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self._ensure_models_loaded()

    def _ensure_models_loaded(self) -> None:
        clf_path = self.models_dir / "failure_classifier.joblib"
        rul_path = self.models_dir / "rul_regressor.joblib"
        mode_path = self.models_dir / "failure_mode_classifier.joblib"
        metrics_path = self.models_dir / "metrics.json"

        if not (clf_path.exists() and rul_path.exists() and mode_path.exists()):
            train_models(models_dir=self.models_dir)

        self.failure_clf = joblib.load(clf_path)
        self.rul_reg = joblib.load(rul_path)
        self.mode_clf = joblib.load(mode_path)
        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                self.metrics: Dict[str, Any] = json.load(f)
        else:
            self.metrics = {}

    def predict_from_buffer(self, buffer_df: pd.DataFrame) -> Dict[str, Any]:
        """Predict equipment health and failure risk from a rolling sensor buffer."""
        features = extract_features(buffer_df)
        latest_features = features.iloc[[-1]]
        latest_row = buffer_df.iloc[-1]
        eq_id = str(latest_row["equipment_id"])
        spec = EQUIPMENT_CATALOG[eq_id]

        fail_prob = float(self.failure_clf.predict_proba(latest_features)[0, 1])
        rul_hours = float(np.clip(self.rul_reg.predict(latest_features)[0], 0.5, 240.0))
        predicted_mode = str(self.mode_clf.predict(latest_features)[0])

        # If failure probability is low, keep mode as normal
        if fail_prob < 0.25:
            predicted_mode = "normal"

        # Health score combines failure probability and RUL
        rul_factor = min(1.0, rul_hours / 120.0)
        health_score = round(float(np.clip((1.0 - fail_prob) * 75.0 + rul_factor * 25.0, 2.0, 100.0)), 1)

        if fail_prob >= 0.70 or rul_hours <= 16.0:
            risk_level = "CRITICAL"
        elif fail_prob >= 0.45 or rul_hours <= 36.0:
            risk_level = "WARNING"
        elif fail_prob >= 0.25:
            risk_level = "ELEVATED"
        else:
            risk_level = "NORMAL"

        # Root-cause attribution based on deviation from nominal baseline
        b = spec.baseline
        sensor_deviations = [
            {
                "sensor": "Temperature",
                "value": float(latest_row["temperature_c"]),
                "baseline": b.temperature_c,
                "unit": "°C",
                "deviation_pct": round((float(latest_row["temperature_c"]) - b.temperature_c) / b.temperature_c * 100, 1),
            },
            {
                "sensor": "Vibration",
                "value": float(latest_row["vibration_mms"]),
                "baseline": b.vibration_mms,
                "unit": "mm/s",
                "deviation_pct": round((float(latest_row["vibration_mms"]) - b.vibration_mms) / b.vibration_mms * 100, 1),
            },
            {
                "sensor": "Pressure",
                "value": float(latest_row["pressure_bar"]),
                "baseline": b.pressure_bar,
                "unit": "bar",
                "deviation_pct": round((float(latest_row["pressure_bar"]) - b.pressure_bar) / b.pressure_bar * 100, 1),
            },
            {
                "sensor": "Acoustic",
                "value": float(latest_row["acoustic_db"]),
                "baseline": b.acoustic_db,
                "unit": "dB",
                "deviation_pct": round((float(latest_row["acoustic_db"]) - b.acoustic_db) / b.acoustic_db * 100, 1),
            },
            {
                "sensor": "Power",
                "value": float(latest_row["power_kw"]),
                "baseline": b.power_kw,
                "unit": "kW",
                "deviation_pct": round((float(latest_row["power_kw"]) - b.power_kw) / b.power_kw * 100, 1),
            },
        ]
        contributing_factors: List[Dict[str, Any]] = sorted(
            sensor_deviations,
            key=lambda x: abs(x["deviation_pct"]),
            reverse=True,
        )[:3]

        playbook = MAINTENANCE_PLAYBOOK.get(predicted_mode, MAINTENANCE_PLAYBOOK["normal"])

        return {
            "failure_probability": round(fail_prob, 4),
            "predicted_rul_hours": round(rul_hours, 1),
            "health_score": health_score,
            "risk_level": risk_level,
            "predicted_failure_mode": predicted_mode,
            "contributing_factors": contributing_factors,
            "recommendation": {
                "title": playbook["title"],
                "actions": playbook["actions"],
                "parts": playbook["parts"],
                "estimated_downtime_saved_hours": playbook["estimated_downtime_saved_hours"],
                "urgency": "Immediate (< 8h)" if risk_level == "CRITICAL" else (
                    "Scheduled (< 24h)" if risk_level == "WARNING" else "Routine"
                ),
            },
        }
