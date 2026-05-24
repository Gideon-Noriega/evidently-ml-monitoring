"""
Data Quality Monitor for Credit Scoring Model.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import yaml
from evidently import ColumnMapping
from evidently.metric_preset import DataQualityPreset
from evidently.metrics import DatasetMissingValuesMetric, DatasetCorrelationsMetric, DatasetSummaryMetric
from evidently.report import Report

logger = logging.getLogger(__name__)


@dataclass
class QualityIssue:
    issue_type: str
    severity: str
    feature: str | None
    description: str
    value: float | None = None
    threshold: float | None = None


@dataclass
class DataQualityResult:
    is_healthy: bool
    issues: list[QualityIssue]
    missing_rates: dict[str, float]
    duplicate_rate: float
    outlier_rates: dict[str, float]
    schema_valid: bool
    statistics: dict[str, dict[str, float]]
    report_json: dict[str, Any] = field(default_factory=dict)


class DataQualityMonitor:
    """Monitor data quality: missing values, duplicates, outliers, schema."""

    def __init__(self, config_path: str = "configs/monitoring_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.quality_config = self.config["data_quality"]
        self.numerical_features = self.config["features"]["numerical"]
        self.categorical_features = self.config["features"]["categorical"]
        self.all_features = self.numerical_features + self.categorical_features
        self.column_mapping = ColumnMapping(
            target=self.config["reference"]["target_column"],
            prediction=self.config["reference"]["prediction_column"],
            numerical_features=self.numerical_features,
            categorical_features=self.categorical_features,
        )

    def check_quality(self, current_data: pd.DataFrame, reference_data: pd.DataFrame | None = None) -> DataQualityResult:
        logger.info(f"Running data quality checks on {len(current_data)} records")
        issues: list[QualityIssue] = []
        missing_rates = self._check_missing(current_data, issues)
        dup_rate = self._check_duplicates(current_data, issues)
        outlier_rates = self._check_outliers(current_data, issues)
        schema_valid = self._check_schema(current_data, issues)
        statistics = self._compute_stats(current_data)
        report_json = {}
        if reference_data is not None:
            try:
                report = Report(metrics=[DatasetMissingValuesMetric(), DatasetSummaryMetric(), DatasetCorrelationsMetric()])
                report.run(reference_data=reference_data, current_data=current_data, column_mapping=self.column_mapping)
                report_json = report.as_dict()
            except Exception as e:
                logger.warning(f"Evidently quality report failed: {e}")
        is_healthy = not any(i.severity == "critical" for i in issues)
        return DataQualityResult(is_healthy=is_healthy, issues=issues, missing_rates=missing_rates,
                                 duplicate_rate=dup_rate, outlier_rates=outlier_rates,
                                 schema_valid=schema_valid, statistics=statistics, report_json=report_json)

    def _check_missing(self, data, issues):
        cfg = self.quality_config["missing_values"]
        global_t = cfg["global_threshold"]
        per_feat = cfg.get("per_feature_thresholds", {})
        rates = {}
        total_m, total_c = 0, 0
        for col in self.all_features:
            if col not in data.columns:
                continue
            rate = data[col].isna().mean()
            rates[col] = float(rate)
            total_m += data[col].isna().sum()
            total_c += len(data)
            ft = per_feat.get(col, global_t)
            if rate > ft:
                sev = "critical" if rate > ft * 3 else "warning"
                issues.append(QualityIssue("missing", sev, col, f"Missing {rate:.2%} > {ft:.2%}", rate, ft))
        gr = total_m / total_c if total_c > 0 else 0
        if gr > global_t:
            issues.append(QualityIssue("missing", "warning", None, f"Global missing {gr:.2%} > {global_t:.2%}", gr, global_t))
        return rates

    def _check_duplicates(self, data, issues):
        t = self.quality_config["duplicates"]["threshold"]
        cols = [c for c in self.all_features if c in data.columns]
        dm = data[cols].duplicated()
        r = float(dm.mean())
        if r > t:
            issues.append(QualityIssue("duplicate", "warning", None, f"Dup rate {r:.2%} > {t:.2%}", r, t))
        return r

    def _check_outliers(self, data, issues):
        cfg = self.quality_config["outliers"]
        method = cfg["method"]
        threshold = cfg["threshold"]
        rates = {}
        for col in self.numerical_features:
            if col not in data.columns:
                continue
            cd = data[col].dropna()
            if len(cd) == 0:
                continue
            if method == "iqr":
                q1, q3 = cd.quantile(0.25), cd.quantile(0.75)
                iqr = q3 - q1
                m = cfg.get("iqr_multiplier", 3.0)
                om = (cd < q1 - m * iqr) | (cd > q3 + m * iqr)
            else:
                mean, std = cd.mean(), cd.std()
                om = np.abs((cd - mean) / std) > 3.0 if std > 0 else pd.Series(False, index=cd.index)
            rate = float(om.mean())
            rates[col] = rate
            if rate > threshold:
                issues.append(QualityIssue("outlier", "warning", col, f"Outlier rate {rate:.2%} > {threshold:.2%}", rate, threshold))
        return rates

    def _check_schema(self, data, issues):
        cfg = self.quality_config["schema"]
        valid = True
        if cfg.get("check_column_names", True):
            missing = set(self.all_features) - set(data.columns)
            if missing:
                valid = False
                issues.append(QualityIssue("schema", "critical", None, f"Missing columns: {sorted(missing)}"))
        for col, (mn, mx) in cfg.get("check_value_ranges", {}).items():
            if col not in data.columns:
                continue
            cd = data[col].dropna()
            below = (cd < mn).sum()
            above = (cd > mx).sum()
            if below > 0 or above > 0:
                valid = False
                issues.append(QualityIssue("schema", "warning", col, f"Out of range [{mn},{mx}]: {below} below, {above} above"))
        return valid

    def _compute_stats(self, data):
        stats = {}
        for col in self.numerical_features:
            if col not in data.columns:
                continue
            cd = data[col].dropna()
            if len(cd) == 0:
                continue
            stats[col] = {"mean": float(cd.mean()), "std": float(cd.std()), "min": float(cd.min()), "max": float(cd.max()), "median": float(cd.median())}
        return stats

    def generate_html_report(self, reference_data, current_data, output_path="reports/data_quality_report.html"):
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        report = Report(metrics=[DataQualityPreset()])
        report.run(reference_data=reference_data, current_data=current_data, column_mapping=self.column_mapping)
        report.save_html(output_path)
        return output_path
