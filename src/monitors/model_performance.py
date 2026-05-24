"""
Model Performance Monitor for Credit Scoring Model.

Tracks classification metrics over time, detects performance degradation,
and provides segment-level analysis.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import yaml
from evidently import ColumnMapping
from evidently.metric_preset import ClassificationPreset
from evidently.metrics import (
    ClassificationQualityMetric,
    ClassificationClassBalance,
    ClassificationConfusionMatrix,
    ClassificationQualityByClass,
)
from evidently.report import Report
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    log_loss as sklearn_log_loss,
)

logger = logging.getLogger(__name__)


@dataclass
class PerformanceResult:
    """Result of a performance monitoring run."""
    metrics: dict[str, float]
    is_degraded: bool
    degraded_metrics: list[str]
    reference_metrics: dict[str, float]
    metric_deltas: dict[str, float]
    segment_performance: dict[str, dict[str, float]] = field(default_factory=dict)
    report_json: dict[str, Any] = field(default_factory=dict)


class ModelPerformanceMonitor:
    """
    Monitor model performance metrics and detect degradation.

    Tracks accuracy, precision, recall, F1, AUC-ROC, log loss and compares
    against reference performance with configurable degradation thresholds.
    """

    def __init__(self, config_path: str = "configs/monitoring_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.perf_config = self.config["performance"]
        self.thresholds = self.perf_config["thresholds"]
        self.degradation_threshold = self.perf_config["degradation_threshold"]
        self.window_size = self.perf_config.get("window_size", 1000)

        self.column_mapping = ColumnMapping(
            target=self.config["reference"]["target_column"],
            prediction=self.config["reference"]["prediction_column"],
            numerical_features=self.config["features"]["numerical"],
            categorical_features=self.config["features"]["categorical"],
        )

    def evaluate_performance(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
    ) -> PerformanceResult:
        """Evaluate current model performance against reference baseline."""
        logger.info(f"Evaluating model performance: batch size={len(current_data)}")

        threshold = self.config["reference"].get("prediction_threshold", 0.5)
        pred_col = self.config["reference"]["prediction_column"]
        target_col = self.config["reference"]["target_column"]

        ref_data = reference_data.copy()
        cur_data = current_data.copy()
        ref_data["prediction"] = (ref_data[pred_col] >= threshold).astype(int)
        cur_data["prediction"] = (cur_data[pred_col] >= threshold).astype(int)

        cm = ColumnMapping(
            target=target_col,
            prediction="prediction",
            numerical_features=self.config["features"]["numerical"],
            categorical_features=self.config["features"]["categorical"],
        )

        report = Report(metrics=[
            ClassificationQualityMetric(),
            ClassificationClassBalance(),
            ClassificationConfusionMatrix(),
            ClassificationQualityByClass(),
        ])
        report.run(reference_data=ref_data, current_data=cur_data, column_mapping=cm)
        report_dict = report.as_dict()
        quality_result = report_dict["metrics"][0]["result"]["current"]

        current_metrics = {
            "accuracy": quality_result.get("accuracy", 0),
            "precision": quality_result.get("precision", 0),
            "recall": quality_result.get("recall", 0),
            "f1": quality_result.get("f1", 0),
        }

        ref_quality = report_dict["metrics"][0]["result"].get("reference", {})
        reference_metrics = {
            "accuracy": ref_quality.get("accuracy", 0),
            "precision": ref_quality.get("precision", 0),
            "recall": ref_quality.get("recall", 0),
            "f1": ref_quality.get("f1", 0),
        }

        try:
            current_metrics["roc_auc"] = roc_auc_score(cur_data[target_col], cur_data[pred_col])
            reference_metrics["roc_auc"] = roc_auc_score(ref_data[target_col], ref_data[pred_col])
        except Exception as e:
            logger.warning(f"Could not compute AUC-ROC: {e}")

        try:
            current_metrics["log_loss"] = sklearn_log_loss(cur_data[target_col], cur_data[pred_col])
            reference_metrics["log_loss"] = sklearn_log_loss(ref_data[target_col], ref_data[pred_col])
        except Exception as e:
            logger.warning(f"Could not compute log loss: {e}")

        metric_deltas = {}
        degraded_metrics = []
        for metric_name, current_value in current_metrics.items():
            ref_value = reference_metrics.get(metric_name, 0)
            if ref_value > 0:
                if metric_name == "log_loss":
                    delta = (current_value - ref_value) / ref_value
                    if delta > self.degradation_threshold:
                        degraded_metrics.append(metric_name)
                else:
                    delta = (ref_value - current_value) / ref_value
                    if delta > self.degradation_threshold:
                        degraded_metrics.append(metric_name)
                metric_deltas[metric_name] = delta

        segment_performance = self._evaluate_segments(cur_data, target_col, pred_col, threshold)

        return PerformanceResult(
            metrics=current_metrics,
            is_degraded=len(degraded_metrics) > 0,
            degraded_metrics=degraded_metrics,
            reference_metrics=reference_metrics,
            metric_deltas=metric_deltas,
            segment_performance=segment_performance,
            report_json=report_dict,
        )

    def _evaluate_segments(
        self, data: pd.DataFrame, target_col: str, pred_col: str, threshold: float
    ) -> dict[str, dict[str, float]]:
        """Evaluate performance across customer segments."""
        segments = {}
        if "income" in data.columns and len(data) > 40:
            try:
                income_bins = pd.qcut(data["income"], q=4, labels=["low", "medium", "high", "very_high"], duplicates="drop")
                for segment in ["low", "medium", "high", "very_high"]:
                    mask = income_bins == segment
                    if mask.sum() > 10:
                        seg_data = data[mask]
                        preds = (seg_data[pred_col] >= threshold).astype(int)
                        segments[f"income_{segment}"] = {
                            "accuracy": float(accuracy_score(seg_data[target_col], preds)),
                            "f1": float(f1_score(seg_data[target_col], preds, zero_division=0)),
                            "size": int(mask.sum()),
                        }
            except Exception as e:
                logger.warning(f"Income segmentation failed: {e}")

        if "home_ownership" in data.columns:
            for ownership in data["home_ownership"].unique():
                mask = data["home_ownership"] == ownership
                if mask.sum() > 10:
                    seg_data = data[mask]
                    preds = (seg_data[pred_col] >= threshold).astype(int)
                    segments[f"ownership_{ownership}"] = {
                        "accuracy": float(accuracy_score(seg_data[target_col], preds)),
                        "f1": float(f1_score(seg_data[target_col], preds, zero_division=0)),
                        "size": int(mask.sum()),
                    }
        return segments

    def generate_html_report(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        output_path: str = "reports/model_performance_report.html",
    ) -> str:
        """Generate an interactive HTML performance report."""
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        threshold = self.config["reference"].get("prediction_threshold", 0.5)
        pred_col = self.config["reference"]["prediction_column"]
        ref_data = reference_data.copy()
        cur_data = current_data.copy()
        ref_data["prediction"] = (ref_data[pred_col] >= threshold).astype(int)
        cur_data["prediction"] = (cur_data[pred_col] >= threshold).astype(int)

        cm = ColumnMapping(
            target=self.config["reference"]["target_column"],
            prediction="prediction",
            numerical_features=self.config["features"]["numerical"],
            categorical_features=self.config["features"]["categorical"],
        )
        report = Report(metrics=[ClassificationPreset()])
        report.run(reference_data=ref_data, current_data=cur_data, column_mapping=cm)
        report.save_html(output_path)
        logger.info(f"Performance report saved to {output_path}")
        return output_path
