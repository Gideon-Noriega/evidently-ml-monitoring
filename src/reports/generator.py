"""Report Generator for ML Monitoring."""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, DataQualityPreset, ClassificationPreset
from evidently.report import Report

from src.monitors.data_drift import DataDriftMonitor
from src.monitors.model_performance import ModelPerformanceMonitor
from src.monitors.data_quality import DataQualityMonitor
from src.monitors.target_drift import TargetDriftMonitor

logger = logging.getLogger(__name__)


class ReportGenerator:
    """Generate comprehensive monitoring reports in multiple formats."""

    def __init__(self, config_path: str = "configs/monitoring_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.output_dir = Path("reports")
        self.output_dir.mkdir(exist_ok=True)
        self.drift_monitor = DataDriftMonitor(config_path)
        self.performance_monitor = ModelPerformanceMonitor(config_path)
        self.quality_monitor = DataQualityMonitor(config_path)
        self.target_monitor = TargetDriftMonitor(config_path)

    def generate_full_report(self, reference_data: pd.DataFrame, current_data: pd.DataFrame, output_prefix: str | None = None) -> dict[str, Any]:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = output_prefix or timestamp
        logger.info(f"Generating full monitoring report: {prefix}")

        results: dict[str, Any] = {"timestamp": datetime.now().isoformat(), "reference_size": len(reference_data), "current_size": len(current_data)}

        drift_result = self.drift_monitor.detect_drift(reference_data, current_data)
        results["data_drift"] = {"is_drifted": drift_result.is_drifted, "share_drifted_features": drift_result.share_drifted_features,
                                  "drifted_features": drift_result.drifted_features, "weighted_drift_score": drift_result.weighted_drift_score, "feature_scores": drift_result.feature_scores}

        target_col = self.config["reference"]["target_column"]
        if target_col in current_data.columns and current_data[target_col].notna().any():
            perf = self.performance_monitor.evaluate_performance(reference_data, current_data)
            results["model_performance"] = {"is_degraded": perf.is_degraded, "metrics": perf.metrics, "reference_metrics": perf.reference_metrics, "degraded_metrics": perf.degraded_metrics, "segment_performance": perf.segment_performance}
            td = self.target_monitor.detect_target_drift(reference_data, current_data)
            results["target_drift"] = {"target_drifted": td.target_drifted, "prediction_drifted": td.prediction_drifted, "calibration_error": td.calibration_error, "target_rate_reference": td.target_rate_reference, "target_rate_current": td.target_rate_current}

        qr = self.quality_monitor.check_quality(current_data, reference_data)
        results["data_quality"] = {"is_healthy": qr.is_healthy, "issues_count": len(qr.issues),
                                    "issues": [{"type": i.issue_type, "severity": i.severity, "feature": i.feature, "description": i.description} for i in qr.issues],
                                    "missing_rates": qr.missing_rates, "duplicate_rate": qr.duplicate_rate, "schema_valid": qr.schema_valid}

        results["overall_health"] = self._health(results)

        json_path = self.output_dir / f"monitoring_report_{prefix}.json"
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

        self._html_reports(reference_data, current_data, prefix)
        return results

    def _health(self, results):
        issues = []
        status = "healthy"
        if results["data_drift"]["is_drifted"]:
            issues.append("Dataset drift detected")
            status = "degraded"
        if "model_performance" in results and results["model_performance"]["is_degraded"]:
            issues.append(f"Performance degraded: {results['model_performance']['degraded_metrics']}")
            status = "critical"
        if not results["data_quality"]["is_healthy"]:
            issues.append("Data quality issues")
            if status == "healthy":
                status = "degraded"
        if "target_drift" in results and results["target_drift"]["target_drifted"]:
            issues.append("Target drift")
            status = "critical"
        return {"status": status, "issues": issues, "timestamp": datetime.now().isoformat()}

    def _html_reports(self, ref, cur, prefix):
        self.drift_monitor.generate_html_report(ref, cur, str(self.output_dir / f"data_drift_{prefix}.html"))
        self.quality_monitor.generate_html_report(ref, cur, str(self.output_dir / f"data_quality_{prefix}.html"))


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/monitoring_config.yaml")
    parser.add_argument("--reference", default="data/reference_data.csv")
    parser.add_argument("--current", default="data/current_data.csv")
    parser.add_argument("--prefix", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    ref = pd.read_csv(args.reference)
    cur = pd.read_csv(args.current)
    gen = ReportGenerator(args.config)
    results = gen.generate_full_report(ref, cur, args.prefix)
    print(f"Overall Health: {results['overall_health']['status'].upper()}")

if __name__ == "__main__":
    main()
