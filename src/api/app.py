"""FastAPI monitoring service for credit scoring model."""
from __future__ import annotations
import logging
from datetime import datetime
from pathlib import Path
from typing import Any
import pandas as pd
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from src.monitors.data_drift import DataDriftMonitor
from src.monitors.model_performance import ModelPerformanceMonitor
from src.monitors.data_quality import DataQualityMonitor
from src.monitors.target_drift import TargetDriftMonitor
from src.reports.generator import ReportGenerator
from src.alerting.engine import AlertEngine
from src.tests_suites.suites import MonitoringTestSuites

logger = logging.getLogger(__name__)
app = FastAPI(title="ML Monitoring API", description="Production monitoring for credit scoring model", version="1.0.0")
CONFIG_PATH = "configs/monitoring_config.yaml"
_reference_data = None


class MonitoringRequest(BaseModel):
    data_path: str | None = None
    run_drift: bool = True
    run_performance: bool = True
    run_quality: bool = True
    generate_reports: bool = True


class MonitoringResponse(BaseModel):
    timestamp: str
    overall_health: str
    drift_detected: bool | None = None
    performance_degraded: bool | None = None
    quality_healthy: bool | None = None
    target_drifted: bool | None = None
    alerts_triggered: int = 0


class TestSuiteRequest(BaseModel):
    data_path: str | None = None
    suite: str = "all"


def _load_ref():
    global _reference_data
    if _reference_data is None:
        with open(CONFIG_PATH) as f:
            cfg = yaml.safe_load(f)
        p = cfg["reference"]["path"]
        if not Path(p).exists():
            raise HTTPException(404, f"Reference data not found: {p}. Run: make generate-data")
        _reference_data = pd.read_csv(p)
    return _reference_data


@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.post("/monitor", response_model=MonitoringResponse)
async def run_monitoring(request: MonitoringRequest, bg: BackgroundTasks):
    ref = _load_ref()
    dp = request.data_path or "data/current_data.csv"
    if not Path(dp).exists():
        raise HTTPException(404, f"Data not found: {dp}")
    cur = pd.read_csv(dp)
    gen = ReportGenerator(CONFIG_PATH)
    results = gen.generate_full_report(ref, cur)
    engine = AlertEngine(CONFIG_PATH)
    alerts = engine.evaluate(results)
    h = results.get("overall_health", {})
    return MonitoringResponse(
        timestamp=datetime.now().isoformat(), overall_health=h.get("status", "unknown"),
        drift_detected=results.get("data_drift", {}).get("is_drifted"),
        performance_degraded=results.get("model_performance", {}).get("is_degraded"),
        quality_healthy=results.get("data_quality", {}).get("is_healthy"),
        target_drifted=results.get("target_drift", {}).get("target_drifted"),
        alerts_triggered=len(alerts),
    )


@app.post("/test-suite")
async def run_test_suite(request: TestSuiteRequest):
    ref = _load_ref()
    dp = request.data_path or "data/current_data.csv"
    if not Path(dp).exists():
        raise HTTPException(404, f"Data not found: {dp}")
    cur = pd.read_csv(dp)
    suites = MonitoringTestSuites(CONFIG_PATH)
    if request.suite == "all":
        return suites.run_all_suites(ref, cur)
    elif request.suite == "drift":
        return suites.run_drift_test_suite(ref, cur)
    elif request.suite == "quality":
        return suites.run_quality_test_suite(ref, cur)
    elif request.suite == "cicd_gate":
        return suites.run_cicd_gate_suite(ref, cur)
    raise HTTPException(400, f"Unknown suite: {request.suite}")


@app.post("/refresh-reference")
async def refresh_ref():
    global _reference_data
    _reference_data = None
    ref = _load_ref()
    return {"status": "refreshed", "rows": len(ref)}


@app.get("/drift/{feature_name}")
async def check_feature_drift(feature_name: str, method: str = "ks"):
    ref = _load_ref()
    if not Path("data/current_data.csv").exists():
        raise HTTPException(404, "Current data not found")
    cur = pd.read_csv("data/current_data.csv")
    mon = DataDriftMonitor(CONFIG_PATH)
    return mon.detect_single_feature_drift(ref, cur, feature_name, method=method)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-once", action="store_true")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.run_once:
        ref = pd.read_csv("data/reference_data.csv")
        cur = pd.read_csv("data/current_data.csv")
        gen = ReportGenerator(CONFIG_PATH)
        r = gen.generate_full_report(ref, cur)
        print(f"Health: {r['overall_health']['status']}")
        return
    uvicorn.run(app, host=args.host, port=args.port)

if __name__ == "__main__":
    main()
