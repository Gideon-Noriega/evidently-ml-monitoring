"""Tests for data drift monitor."""
import pytest
from src.monitors.data_drift import DataDriftMonitor, DriftResult


@pytest.mark.unit
class TestDataDriftMonitor:
    def test_no_drift_detected(self, reference_data, current_data_no_drift, config_path):
        monitor = DataDriftMonitor(config_path)
        result = monitor.detect_drift(reference_data, current_data_no_drift)
        assert isinstance(result, DriftResult)
        assert result.share_drifted_features < 0.5
        assert len(result.feature_scores) > 0

    def test_drift_detected(self, reference_data, current_data_with_drift, config_path):
        monitor = DataDriftMonitor(config_path)
        result = monitor.detect_drift(reference_data, current_data_with_drift)
        assert result.is_drifted is True
        assert len(result.drifted_features) > 0
        assert result.weighted_drift_score > 0.3

    def test_single_feature_drift(self, reference_data, current_data_with_drift, config_path):
        monitor = DataDriftMonitor(config_path)
        result = monitor.detect_single_feature_drift(reference_data, current_data_with_drift, "income")
        assert result["feature"] == "income"
        assert result["drift_detected"] is True

    def test_multiple_tests(self, reference_data, current_data_with_drift, config_path):
        monitor = DataDriftMonitor(config_path)
        results = monitor.run_multiple_tests(reference_data, current_data_with_drift, "income")
        assert "ks" in results
        assert "psi" in results

    def test_weighted_drift_score(self, reference_data, current_data_with_drift, config_path):
        monitor = DataDriftMonitor(config_path)
        result = monitor.detect_drift(reference_data, current_data_with_drift)
        assert 0.0 <= result.weighted_drift_score <= 1.0
