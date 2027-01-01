"""FastAPI backend for real-time predictive maintenance monitoring, alerting, and dashboard."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Set
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.monitor import FleetMonitor

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

monitor = FleetMonitor()
connected_clients: Set[WebSocket] = set()


class FaultInjectionRequest(BaseModel):
    failure_mode: str


async def _telemetry_loop() -> None:
    """Background loop advancing simulated sensor telemetry and broadcasting to WebSocket clients."""
    while True:
        await asyncio.sleep(1.5)
        snapshot = monitor.step()
        if connected_clients:
            dead_clients = set()
            for ws in list(connected_clients):
                try:
                    await ws.send_json(snapshot)
                except Exception:
                    dead_clients.add(ws)
            connected_clients.difference_update(dead_clients)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(_telemetry_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title="Predictive Maintenance AI Platform",
    description="Real-time industrial equipment health monitoring, failure prediction, and maintenance recommendations.",
    version="1.0.0",
    lifespan=lifespan,
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_dashboard():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard frontend not found")
    return FileResponse(index_path)


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "equipment_count": len(monitor.latest_state)}


@app.get("/api/fleet")
async def get_fleet():
    return monitor.get_fleet_snapshot()


@app.get("/api/equipment/{equipment_id}/history")
async def get_equipment_history(equipment_id: str):
    try:
        return {
            "equipment_id": equipment_id,
            "history": monitor.get_equipment_history(equipment_id),
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/equipment/{equipment_id}/inject-fault")
async def inject_fault(equipment_id: str, payload: FaultInjectionRequest):
    try:
        return monitor.inject_fault(equipment_id, payload.failure_mode)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/equipment/{equipment_id}/maintenance")
async def perform_maintenance(equipment_id: str):
    try:
        return monitor.perform_maintenance(equipment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/alerts")
async def get_alerts():
    return {"alerts": monitor.alerts[:50]}


@app.post("/api/alerts/{alert_id}/acknowledge")
async def acknowledge_alert(alert_id: str):
    alert = monitor.acknowledge_alert(alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
    return alert


@app.get("/api/model/metrics")
async def get_model_metrics():
    return monitor.model.metrics


@app.websocket("/ws/telemetry")
async def telemetry_websocket(websocket: WebSocket):
    await websocket.accept()
    connected_clients.add(websocket)
    try:
        await websocket.send_json(monitor.get_fleet_snapshot())
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        connected_clients.discard(websocket)
    except Exception:
        connected_clients.discard(websocket)
