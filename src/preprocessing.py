"""Feature engineering and preprocessing for batch training and real-time inference."""

from typing import List
import numpy as np
import pandas as pd

from src.equipment import EQUIPMENT_CATALOG

RAW_SENSOR_COLS: List[str] = [
    "temperature_c",
    "vibration_mms",
    "pressure_bar",
    "rpm",
    "power_kw",
    "acoustic_db",
]

FEATURE_COLS: List[str] = [
    "temp_norm",
    "vib_norm",
    "press_norm",
    "rpm_norm",
    "power_norm",
    "acoustic_norm",
    "temp_roll_mean_5",
    "vib_roll_mean_5",
    "press_roll_mean_5",
    "acoustic_roll_mean_5",
    "temp_delta",
    "vib_delta",
    "press_delta",
    "temp_pressure_ratio",
    "vibration_per_rpm",
    "power_efficiency",
    "acoustic_vibration_index",
]


def _normalize_row_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize sensor readings relative to each equipment's nominal baseline."""
    out = df.copy()
    base_temp = np.array([EQUIPMENT_CATALOG[eid].baseline.temperature_c for eid in out["equipment_id"]])
    base_vib = np.array([EQUIPMENT_CATALOG[eid].baseline.vibration_mms for eid in out["equipment_id"]])
    base_press = np.array([EQUIPMENT_CATALOG[eid].baseline.pressure_bar for eid in out["equipment_id"]])
    base_rpm = np.array([EQUIPMENT_CATALOG[eid].baseline.rpm for eid in out["equipment_id"]])
    base_power = np.array([EQUIPMENT_CATALOG[eid].baseline.power_kw for eid in out["equipment_id"]])
    base_acoustic = np.array([EQUIPMENT_CATALOG[eid].baseline.acoustic_db for eid in out["equipment_id"]])

    out["temp_norm"] = (out["temperature_c"] - base_temp) / np.maximum(base_temp, 1.0)
    out["vib_norm"] = (out["vibration_mms"] - base_vib) / np.maximum(base_vib, 0.1)
    out["press_norm"] = (out["pressure_bar"] - base_press) / np.maximum(base_press, 1.0)
    out["rpm_norm"] = (out["rpm"] - base_rpm) / np.maximum(base_rpm, 100.0)
    out["power_norm"] = (out["power_kw"] - base_power) / np.maximum(base_power, 1.0)
    out["acoustic_norm"] = (out["acoustic_db"] - base_acoustic) / np.maximum(base_acoustic, 1.0)
    return out


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract engineered time-series and interaction features from telemetry DataFrame.

    Works for both multi-equipment training DataFrames and single-equipment rolling buffers.
    """
    work = df.copy()
    orig_index = work.index
    if "timestamp" in work.columns:
        work = work.sort_values(["equipment_id", "timestamp"])

    work = _normalize_row_baselines(work)

    group_key = "cycle_id" if "cycle_id" in work.columns else "equipment_id"
    grouped = work.groupby(group_key, sort=False)

    work["temp_roll_mean_5"] = grouped["temp_norm"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    work["vib_roll_mean_5"] = grouped["vib_norm"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    work["press_roll_mean_5"] = grouped["press_norm"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    work["acoustic_roll_mean_5"] = grouped["acoustic_norm"].transform(lambda s: s.rolling(5, min_periods=1).mean())

    work["temp_delta"] = grouped["temp_norm"].transform(lambda s: s.diff().fillna(0.0))
    work["vib_delta"] = grouped["vib_norm"].transform(lambda s: s.diff().fillna(0.0))
    work["press_delta"] = grouped["press_norm"].transform(lambda s: s.diff().fillna(0.0))

    # Physical interaction features
    work["temp_pressure_ratio"] = work["temp_norm"] - work["press_norm"]
    work["vibration_per_rpm"] = work["vib_norm"] / (1.0 + np.abs(work["rpm_norm"]))
    work["power_efficiency"] = work["power_norm"] - work["rpm_norm"]
    work["acoustic_vibration_index"] = (work["acoustic_norm"] + work["vib_norm"]) / 2.0

    return work.reindex(orig_index)[FEATURE_COLS].fillna(0.0)
