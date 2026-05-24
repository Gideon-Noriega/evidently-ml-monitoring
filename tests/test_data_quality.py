"""Tests for data quality monitor."""
import numpy as np
import pandas as pd
import pytest
from src.monitors.data_quality import DataQualityMonitor, DataQualityResult


@pytest.mark.unit
class TestDataQualityMonitor:
    def test_healthy_data(self, reference_data, config_path):
        monitor = DataQualityMonitor(config_path)
        result = monitor.check_quality(reference_data)
        assert isinstance(result, DataQualityResult)
        assert result.is_healthy is True
        assert result.schema_valid is True

    def test_missing_values(self, reference_data, config_path):
        monitor = DataQualityMonitor(config_path)
        data = reference_data.copy()
        mask = np.random.default_rng(0).random(len(data)) < 0.20
        data.loc[mask, "income"] = np.nan
        result = monitor.check_quality(data)
        assert result.missing_rates["income"] > 0.15
        assert any(i.issue_type == "missing" and i.feature == "income" for i in result.issues)

    def test_schema_violation(self, reference_data, config_path):
        monitor = DataQualityMonitor(config_path)
        data = reference_data.copy()
        data.loc[0:10, "age"] = 150
        result = monitor.check_quality(data)
        assert result.schema_valid is False

    def test_outlier_detection(self, reference_data, config_path):
        monitor = DataQualityMonitor(config_path)
        data = reference_data.copy()
        data.loc[0:25, "income"] = 5000000
        result = monitor.check_quality(data)
        assert result.outlier_rates.get("income", 0) > 0.0

    def test_duplicate_detection(self, reference_data, config_path):
        monitor = DataQualityMonitor(config_path)
        data = pd.concat([reference_data, reference_data.iloc[:50]], ignore_index=True)
        result = monitor.check_quality(data)
        assert result.duplicate_rate > 0.0
