"""Tests for model performance monitor."""
import pytest
from src.monitors.model_performance import ModelPerformanceMonitor, PerformanceResult


@pytest.mark.unit
class TestModelPerformanceMonitor:
    def test_no_degradation(self, reference_data, current_data_no_drift, config_path):
        monitor = ModelPerformanceMonitor(config_path)
        result = monitor.evaluate_performance(reference_data, current_data_no_drift)
        assert isinstance(result, PerformanceResult)
        assert "accuracy" in result.metrics
        assert result.metrics["accuracy"] > 0.5

    def test_degradation_detected(self, reference_data, current_data_with_drift, config_path):
        monitor = ModelPerformanceMonitor(config_path)
        result = monitor.evaluate_performance(reference_data, current_data_with_drift)
        assert len(result.metric_deltas) > 0

    def test_segment_analysis(self, reference_data, current_data_no_drift, config_path):
        monitor = ModelPerformanceMonitor(config_path)
        result = monitor.evaluate_performance(reference_data, current_data_no_drift)
        assert isinstance(result.segment_performance, dict)
