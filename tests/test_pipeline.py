"""End-to-end tests for data generation, feature engineering, ML inference, alerting, and API."""

from fastapi.testclient import TestClient
import pandas as pd

from src.api import app
from src.data_generator import generate_dataset
from src.equipment import EQUIPMENT_CATALOG
from src.monitor import FleetMonitor
from src.preprocessing import FEATURE_COLS, extract_features


def test_data_generation_and_features(tmp_path):
    csv_path = tmp_path / "telemetry.csv"
    df = generate_dataset(output_path=csv_path, cycles_per_equipment=4, seed=7)
    assert csv_path.exists()
    assert len(df) > 100
    assert set(df["equipment_id"].unique()) == set(EQUIPMENT_CATALOG.keys())

    feats = extract_features(df)
    assert list(feats.columns) == FEATURE_COLS
    assert len(feats) == len(df)
    assert not feats.isna().any().any()


def test_monitor_fault_injection_alert_and_maintenance():
    monitor = FleetMonitor(seed=99)
    initial = monitor.get_fleet_snapshot()
    assert initial["kpis"]["total_equipment"] == 5

    # Inject bearing wear fault and advance several ticks
    monitor.inject_fault("CNC-MILL-01", "bearing_wear")
    for _ in range(7):
        snapshot = monitor.step()

    cnc = next(e for e in snapshot["equipment"] if e["equipment_id"] == "CNC-MILL-01")
    assert cnc["failure_probability"] > 0.45
    assert cnc["risk_level"] in ("WARNING", "CRITICAL")
    assert any(a["equipment_id"] == "CNC-MILL-01" and a["status"] == "ACTIVE" for a in snapshot["alerts"])

    # Acknowledge alert
    alert_id = next(a["alert_id"] for a in snapshot["alerts"] if a["equipment_id"] == "CNC-MILL-01")
    acked = monitor.acknowledge_alert(alert_id)
    assert acked is not None
    assert acked["status"] == "ACKNOWLEDGED"

    # Perform maintenance -> resolves alert and restores health
    after_maint = monitor.perform_maintenance("CNC-MILL-01")
    cnc_after = next(e for e in after_maint["equipment"] if e["equipment_id"] == "CNC-MILL-01")
    assert cnc_after["risk_level"] == "NORMAL"
    assert cnc_after["health_score"] >= 75.0
    assert all(a["status"] == "RESOLVED" for a in after_maint["alerts"] if a["equipment_id"] == "CNC-MILL-01")


def test_fastapi_endpoints():
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["equipment_count"] == 5

        r_fleet = client.get("/api/fleet")
        assert r_fleet.status_code == 200
        assert len(r_fleet.json()["equipment"]) == 5

        r_hist = client.get("/api/equipment/HYD-PRESS-02/history")
        assert r_hist.status_code == 200
        assert len(r_hist.json()["history"]) >= 1

        r_metrics = client.get("/api/model/metrics")
        assert r_metrics.status_code == 200
        assert "failure_classifier" in r_metrics.json()

        r_dash = client.get("/")
        assert r_dash.status_code == 200
        assert "SentinelAI Predictive Maintenance" in r_dash.text
