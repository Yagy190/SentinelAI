# SentinelAI — Predictive Maintenance for Industrial Equipment

An AI-based predictive maintenance system that monitors industrial equipment sensor telemetry in real time, forecasts potential failures and Remaining Useful Life (RUL), triggers severity-based alerts, and recommends actionable maintenance steps via an interactive web dashboard.

## Project Structure

- `src/equipment.py` — Equipment catalog (5 industrial assets), nominal sensor baselines, failure modes, and maintenance playbooks.
- `src/data_generator.py` — Generates synthetic multi-sensor run-to-failure telemetry (`data/equipment_telemetry.csv`).
- `src/preprocessing.py` — Baseline-relative normalization, rolling-window statistics, rate-of-change deltas, and physical interaction features.
- `src/train_model.py` — Trains and evaluates the 24h Failure Classifier (`RandomForestClassifier`), RUL Regressor (`GradientBoostingRegressor`), and Failure Mode Classifier (`RandomForestClassifier`), saving artifacts to `models/`.
- `src/predict.py` — Real-time inference engine with per-sensor root-cause deviation attribution.
- `src/monitor.py` — Live fleet monitoring, fault simulation, alert deduplication/escalation, and maintenance resolution.
- `src/api.py` — FastAPI backend with REST endpoints and WebSocket (`/ws/telemetry`) streaming.
- `frontend/` — Real-time dark/light responsive dashboard (`index.html`, `styles.css`, `app.js`).
- `tests/test_pipeline.py` — End-to-end pytest suite.

## Quick Start

1. Install dependencies (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```

2. Train the ML models (generates `data/equipment_telemetry.csv` and `models/*.joblib`):
   ```powershell
   python -m src.train_model
   ```

3. Start the real-time monitoring server & dashboard:
   ```powershell
   python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000` in your browser.

4. Run the test suite:
   ```powershell
   python -m pytest -v
   ```
