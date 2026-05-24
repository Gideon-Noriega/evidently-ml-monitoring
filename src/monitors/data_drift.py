"""
Data Drift Monitor for Credit Scoring Model.

Implements univariate, multivariate, and dataset-level drift detection
using multiple statistical tests (KS, PSI, Wasserstein, Chi-squared, Jensen-Shannon).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import yaml
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.metrics import (
    DataDriftTable,
    DatasetDriftMetric,
    ColumnDriftMetric,
)
from evidently.report import Report

logger = logging.getLogger(__name__)


@dataclass
class DriftResult:
    """Result of a drift detection run."""
    is_drifted: bool
    share_drifted_features: float
    drifted_features: list[str]
    feature_scores: dict[str, float]
    dataset_drift_score: float | None = None
    weighted_drift_score: float | None = None
    report_json: dict[str, Any] = field(default_factory=dict)


class DataDriftMonitor:
    """
    Comprehensive data drift monitor supporting multiple detection strategies.

    Supports:
    - Univariate drift per feature (KS, PSI, Wasserstein, Chi-squared, Jensen-Shannon)
    - Multivariate drift via domain classifier
    - Dataset-level drift aggregation
    - Feature importance weighted drift scoring
    """

    STAT_TESTS = {
        "ks": "ks",
        "psi": "psi",
        "wasserstein": "wasserstein",
        "jensenshannon": "jensenshannon",
        "kl_div": "kl_div",
        "anderson": "anderson",
        "cramer_von_mises": "cramer_von_mises",
        "chisquare": "chisquare",
    }

    def __init__(self, config_path: str = "configs/monitoring_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.drift_config = self.config["drift"]
        self.features = self.config["features"]
        self.numerical_features = self.features["numerical"]
        self.categorical_features = self.features["categorical"]
        self.feature_importances = self.drift_config.get("feature_importances", {})

        self.column_mapping = ColumnMapping(
            target=self.config["reference"]["target_column"],
            prediction=self.config["reference"]["prediction_column"],
            numerical_features=self.numerical_features,
            categorical_features=self.categorical_features,
        )

    def detect_drift(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
    ) -> DriftResult:
        """
        Run full drift detection suite on current data vs reference.

        Args:
            reference_data: Training/reference dataset
            current_data: Current production data batch

        Returns:
            DriftResult with detailed drift information
        """
        logger.info(
            f"Running drift detection: reference={len(reference_data)} rows, "
            f"current={len(current_data)} rows"
        )

        num_method = self.drift_config["univariate"]["numerical_method"]
        cat_method = self.drift_config["univariate"]["categorical_method"]
        threshold = self.drift_config["univariate"]["threshold"]

        report = Report(metrics=[
            DatasetDriftMetric(
                stattest=num_method,
                cat_stattest=cat_method,
                stattest_threshold=threshold,
                cat_stattest_threshold=threshold,
            ),
            DataDriftTable(
                stattest=num_method,
                cat_stattest=cat_method,
                stattest_threshold=threshold,
                cat_stattest_threshold=threshold,
            ),
        ])

        report.run(
            reference_data=reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping,
        )

        report_dict = report.as_dict()
        dataset_metric = report_dict["metrics"][0]["result"]
        drift_table = report_dict["metrics"][1]["result"]

        is_drifted = dataset_metric["dataset_drift"]
        share_drifted = dataset_metric["share_of_drifted_columns"]

        drifted_features = []
        feature_scores = {}
        for col_name, col_result in drift_table.get("drift_by_columns", {}).items():
            p_value = col_result.get("drift_score", 1.0)
            feature_scores[col_name] = p_value
            if col_result.get("drift_detected", False):
                drifted_features.append(col_name)

        weighted_score = self._calculate_weighted_drift(feature_scores)

        result = DriftResult(
            is_drifted=is_drifted,
            share_drifted_features=share_drifted,
            drifted_features=drifted_features,
            feature_scores=feature_scores,
            dataset_drift_score=share_drifted,
            weighted_drift_score=weighted_score,
            report_json=report_dict,
        )

        logger.info(
            f"Drift detection complete: drifted={is_drifted}, "
            f"features_drifted={len(drifted_features)}/{len(feature_scores)}, "
            f"weighted_score={weighted_score:.4f}"
        )
        return result

    def detect_single_feature_drift(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        feature_name: str,
        method: str | None = None,
    ) -> dict[str, Any]:
        """Detect drift for a single feature with specified statistical test."""
        if feature_name in self.numerical_features:
            stat_method = method or self.drift_config["univariate"]["numerical_method"]
        else:
            stat_method = method or self.drift_config["univariate"]["categorical_method"]

        per_feature = self.drift_config["univariate"].get("per_feature_thresholds", {})
        threshold = per_feature.get(
            feature_name, self.drift_config["univariate"]["threshold"]
        )

        report = Report(metrics=[
            ColumnDriftMetric(
                column_name=feature_name,
                stattest=stat_method,
                stattest_threshold=threshold,
            ),
        ])

        report.run(
            reference_data=reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping,
        )

        result = report.as_dict()["metrics"][0]["result"]
        return {
            "feature": feature_name,
            "drift_detected": result.get("drift_detected", False),
            "drift_score": result.get("drift_score", None),
            "stattest": stat_method,
            "threshold": threshold,
        }

    def run_multiple_tests(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        feature_name: str,
    ) -> dict[str, dict[str, Any]]:
        """Run multiple statistical tests on a single feature for comparison."""
        results = {}
        is_numerical = feature_name in self.numerical_features
        tests_to_run = (
            ["ks", "psi", "wasserstein", "jensenshannon"]
            if is_numerical
            else ["chisquare", "psi", "jensenshannon"]
        )

        for test_name in tests_to_run:
            try:
                result = self.detect_single_feature_drift(
                    reference_data, current_data, feature_name, method=test_name
                )
                results[test_name] = result
            except Exception as e:
                logger.warning(f"Test {test_name} failed for {feature_name}: {e}")
                results[test_name] = {"error": str(e)}
        return results

    def _calculate_weighted_drift(self, feature_scores: dict[str, float]) -> float:
        """Calculate feature-importance-weighted drift score."""
        if not self.feature_importances:
            return sum(1.0 for s in feature_scores.values() if s < 0.05) / max(
                len(feature_scores), 1
            )

        weighted_sum = 0.0
        total_weight = 0.0
        for feature, score in feature_scores.items():
            weight = self.feature_importances.get(feature, 0.01)
            drift_indicator = 1.0 - score if score <= 1.0 else 0.0
            weighted_sum += weight * drift_indicator
            total_weight += weight
        return weighted_sum / total_weight if total_weight > 0 else 0.0

    def generate_html_report(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        output_path: str = "reports/data_drift_report.html",
    ) -> str:
        """Generate an interactive HTML drift report."""
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        report = Report(metrics=[DataDriftPreset()])
        report.run(
            reference_data=reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping,
        )
        report.save_html(output_path)
        logger.info(f"HTML drift report saved to {output_path}")
        return output_path
