"""Tests for target drift monitor."""
import pytest
from src.monitors.target_drift import TargetDriftMonitor, TargetDriftResult


@pytest.mark.unit
class TestTargetDriftMonitor:
    def test_no_target_drift(self, reference_data, current_data_no_drift, config_path):
        monitor = TargetDriftMonitor(config_path)
        result = monitor.detect_target_drift(reference_data, current_data_no_drift)
        assert isinstance(result, TargetDriftResult)
        assert result.calibration_error is not None
        assert result.calibration_error < 0.2

    def test_target_drift_detected(self, reference_data, current_data_with_drift, config_path):
        monitor = TargetDriftMonitor(config_path)
        result = monitor.detect_target_drift(reference_data, current_data_with_drift)
        assert abs(result.target_rate_reference - result.target_rate_current) > 0.01

    def test_concept_drift(self, reference_data, current_data_with_drift, config_path):
        monitor = TargetDriftMonitor(config_path)
        result = monitor.detect_target_drift(reference_data, current_data_with_drift)
        assert len(result.concept_drift_indicators) > 0

    def test_prediction_vs_actual(self, reference_data, config_path):
        monitor = TargetDriftMonitor(config_path)
        result = monitor.compare_prediction_vs_actual(reference_data)
        assert "ks_statistic" in result
        assert 0 <= result["mean_predicted_probability"] <= 1
