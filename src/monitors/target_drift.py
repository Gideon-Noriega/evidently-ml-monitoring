"""
Target Drift Monitor for Credit Scoring Model.

Detects distribution shift in target labels and predictions,
monitors calibration, and identifies concept drift signals.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import yaml
from evidently import ColumnMapping
from evidently.metrics import ColumnDriftMetric
from evidently.report import Report
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class TargetDriftResult:
    target_drifted: bool
    prediction_drifted: bool
    target_drift_score: float
    prediction_drift_score: float
    calibration_error: float | None = None
    target_rate_reference: float = 0.0
    target_rate_current: float = 0.0
    prediction_mean_reference: float = 0.0
    prediction_mean_current: float = 0.0
    concept_drift_indicators: dict[str, Any] = field(default_factory=dict)
    report_json: dict[str, Any] = field(default_factory=dict)


class TargetDriftMonitor:
    """Monitor target and prediction distribution drift with concept drift detection."""

    def __init__(self, config_path: str = "configs/monitoring_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.target_config = self.config["target_drift"]
        self.target_col = self.config["reference"]["target_column"]
        self.prediction_col = self.config["reference"]["prediction_column"]
        self.column_mapping = ColumnMapping(
            target=self.target_col, prediction=self.prediction_col,
            numerical_features=self.config["features"]["numerical"],
            categorical_features=self.config["features"]["categorical"],
        )

    def detect_target_drift(self, reference_data: pd.DataFrame, current_data: pd.DataFrame) -> TargetDriftResult:
        logger.info("Running target drift detection")
        report = Report(metrics=[
            ColumnDriftMetric(column_name=self.target_col, stattest=self.target_config["method"], stattest_threshold=self.target_config["threshold"]),
            ColumnDriftMetric(column_name=self.prediction_col, stattest=self.target_config["prediction_drift_method"], stattest_threshold=self.target_config["prediction_drift_threshold"]),
        ])
        report.run(reference_data=reference_data, current_data=current_data, column_mapping=self.column_mapping)
        rd = report.as_dict()
        tr = rd["metrics"][0]["result"]
        pr = rd["metrics"][1]["result"]

        cal_err = self._compute_calibration_error(current_data) if self.target_config.get("monitor_calibration") else None
        concept = self._detect_concept_drift(reference_data, current_data)

        return TargetDriftResult(
            target_drifted=tr.get("drift_detected", False),
            prediction_drifted=pr.get("drift_detected", False),
            target_drift_score=tr.get("drift_score", 1.0),
            prediction_drift_score=pr.get("drift_score", 1.0),
            calibration_error=cal_err,
            target_rate_reference=float(reference_data[self.target_col].mean()),
            target_rate_current=float(current_data[self.target_col].mean()),
            prediction_mean_reference=float(reference_data[self.prediction_col].mean()),
            prediction_mean_current=float(current_data[self.prediction_col].mean()),
            concept_drift_indicators=concept,
            report_json=rd,
        )

    def _compute_calibration_error(self, data: pd.DataFrame) -> float:
        """Expected Calibration Error (ECE)."""
        preds = data[self.prediction_col].values
        targets = data[self.target_col].values
        n_bins = 10
        bins = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        n = len(preds)
        for i in range(n_bins):
            mask = (preds >= bins[i]) & (preds < bins[i + 1])
            if mask.sum() == 0:
                continue
            ece += (mask.sum() / n) * abs(targets[mask].mean() - preds[mask].mean())
        return float(ece)

    def _detect_concept_drift(self, ref: pd.DataFrame, cur: pd.DataFrame) -> dict[str, Any]:
        """Detect concept drift via feature-target correlation changes."""
        indicators = {}
        for feat in self.config["features"]["numerical"]:
            if feat not in ref.columns:
                continue
            try:
                rc, _ = stats.pointbiserialr(ref[self.target_col], ref[feat])
                cc, _ = stats.pointbiserialr(cur[self.target_col], cur[feat])
                shift = abs(rc - cc)
                indicators[feat] = {"reference_correlation": float(rc), "current_correlation": float(cc),
                                    "correlation_shift": float(shift), "potential_concept_drift": shift > 0.1}
            except Exception:
                pass
        if indicators:
            shifts = [v["correlation_shift"] for v in indicators.values() if "correlation_shift" in v]
            indicators["_summary"] = {"mean_shift": float(np.mean(shifts)) if shifts else 0,
                                      "max_shift": float(np.max(shifts)) if shifts else 0}
        return indicators

    def compare_prediction_vs_actual(self, data: pd.DataFrame) -> dict[str, float]:
        preds = data[self.prediction_col].values
        targets = data[self.target_col].values
        ks_stat, ks_p = stats.ks_2samp(preds, targets.astype(float))
        return {"ks_statistic": float(ks_stat), "ks_pvalue": float(ks_p),
                "mean_predicted_probability": float(preds.mean()),
                "actual_default_rate": float(targets.mean()),
                "prediction_actual_gap": abs(float(preds.mean()) - float(targets.mean()))}
