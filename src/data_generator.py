"""Synthetic industrial sensor data generator with realistic run-to-failure trajectories."""

from datetime import datetime, timedelta
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd

from src.equipment import EQUIPMENT_CATALOG, EquipmentSpec

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "equipment_telemetry.csv"


def _apply_degradation(
    spec: EquipmentSpec,
    progress: float,
    failure_mode: str,
    rng: np.random.Generator,
) -> dict:
    """Compute sensor values at a given degradation progress in [0.0, 1.0]."""
    b = spec.baseline
    # Smoothly accelerating degradation curve
    accel = progress ** 1.8

    temp = b.temperature_c + rng.normal(0, 1.1)
    vib = b.vibration_mms + rng.normal(0, 0.12)
    press = b.pressure_bar + rng.normal(0, b.pressure_bar * 0.015)
    rpm = b.rpm + rng.normal(0, b.rpm * 0.01)
    power = b.power_kw + rng.normal(0, b.power_kw * 0.02)
    acoustic = b.acoustic_db + rng.normal(0, 1.2)

    if failure_mode == "bearing_wear":
        vib += accel * (spec.max_safe_vibration_mms * 0.95)
        acoustic += accel * 14.5
        temp += accel * 16.0
        power += accel * (b.power_kw * 0.18)
        rpm -= accel * (b.rpm * 0.04)
    elif failure_mode == "thermal_overload":
        temp += accel * (spec.max_safe_temp_c - b.temperature_c + 12.0)
        power += accel * (b.power_kw * 0.25)
        vib += accel * 1.4
        acoustic += accel * 6.0
    elif failure_mode == "seal_leak":
        press -= accel * (b.pressure_bar * 0.34)
        power += accel * (b.power_kw * 0.14)
        temp += accel * 9.0
        acoustic += accel * 8.5
    elif failure_mode == "cavitation":
        vib += accel * (spec.max_safe_vibration_mms * 0.75)
        acoustic += accel * 16.0
        press -= accel * (b.pressure_bar * 0.22)
        rpm += accel * (b.rpm * 0.05)
        power -= accel * (b.power_kw * 0.10)

    return {
        "temperature_c": round(float(max(15.0, temp)), 2),
        "vibration_mms": round(float(max(0.1, vib)), 3),
        "pressure_bar": round(float(max(0.5, press)), 2),
        "rpm": round(float(max(100.0, rpm)), 1),
        "power_kw": round(float(max(1.0, power)), 2),
        "acoustic_db": round(float(max(40.0, acoustic)), 2),
    }


def generate_dataset(
    output_path: Path = DEFAULT_DATA_PATH,
    cycles_per_equipment: int = 8,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a multi-equipment run-to-failure and healthy operation dataset."""
    rng = np.random.default_rng(seed)
    rows: List[dict] = []
    start_time = datetime(2026, 10, 1, 0, 0, 0)
    failure_modes = ["bearing_wear", "thermal_overload", "seal_leak", "cavitation"]

    for eq_idx, (eq_id, spec) in enumerate(EQUIPMENT_CATALOG.items()):
        current_time = start_time + timedelta(hours=eq_idx * 2)
        operating_hours = float(rng.integers(400, 1800))

        for cycle in range(cycles_per_equipment):
            # Mix healthy-only cycles and run-to-failure cycles
            is_healthy_cycle = cycle % 4 == 3
            cycle_hours = int(rng.integers(72, 120))
            mode = "normal" if is_healthy_cycle else failure_modes[(eq_idx + cycle) % len(failure_modes)]

            # Degradation begins after an initial healthy period
            degrade_start = int(cycle_hours * rng.uniform(0.35, 0.55))

            for h in range(cycle_hours):
                if is_healthy_cycle or h < degrade_start:
                    progress = 0.0
                    active_mode = "normal"
                else:
                    progress = (h - degrade_start) / max(1, cycle_hours - degrade_start)
                    active_mode = mode if progress > 0.25 else "normal"

                sensors = _apply_degradation(spec, progress, mode if not is_healthy_cycle else "normal", rng)
                rul_hours = float(cycle_hours - h) if not is_healthy_cycle else float(rng.uniform(120.0, 240.0))
                failure_within_24h = 1 if (not is_healthy_cycle and rul_hours <= 24.0) else 0

                rows.append(
                    {
                        "timestamp": current_time.isoformat(),
                        "equipment_id": eq_id,
                        "equipment_type": spec.equipment_type,
                        "cycle_id": f"{eq_id}-C{cycle:02d}",
                        "operating_hours": round(operating_hours, 1),
                        **sensors,
                        "failure_mode": active_mode,
                        "rul_hours": round(rul_hours, 2),
                        "failure_within_24h": failure_within_24h,
                    }
                )
                current_time += timedelta(hours=1)
                operating_hours += 1.0

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    generated = generate_dataset()
    print(f"Generated {len(generated)} telemetry rows -> {DEFAULT_DATA_PATH}")
    print(generated["failure_within_24h"].value_counts().to_dict())
