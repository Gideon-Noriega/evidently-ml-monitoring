"""Tests for alert engine."""
import pytest
from src.alerting.engine import AlertEngine, Alert


@pytest.mark.unit
class TestAlertEngine:
    def test_no_alerts_healthy(self, config_path):
        engine = AlertEngine(config_path)
        results = {"data_drift": {"is_drifted": False}, "model_performance": {"is_degraded": False}, "data_quality": {"is_healthy": True, "issues": []}}
        assert len(engine.evaluate(results)) == 0

    def test_drift_alert(self, config_path):
        engine = AlertEngine(config_path)
        results = {"data_drift": {"is_drifted": True, "share_drifted_features": 0.6, "drifted_features": ["income"]}, "data_quality": {"is_healthy": True, "issues": []}}
        alerts = engine.evaluate(results)
        assert len(alerts) >= 1
        assert any(a.rule_name == "dataset_drift" for a in alerts)

    def test_performance_alert(self, config_path):
        engine = AlertEngine(config_path)
        results = {"data_drift": {"is_drifted": False}, "model_performance": {"is_degraded": True, "degraded_metrics": ["roc_auc"], "metrics": {"roc_auc": 0.65}}, "data_quality": {"is_healthy": True, "issues": []}}
        alerts = engine.evaluate(results)
        assert any(a.rule_name == "performance_degradation" for a in alerts)

    def test_cooldown(self, config_path):
        engine = AlertEngine(config_path)
        results = {"data_drift": {"is_drifted": True, "share_drifted_features": 0.6, "drifted_features": ["income"]}, "data_quality": {"is_healthy": True, "issues": []}}
        a1 = engine.evaluate(results)
        a2 = engine.evaluate(results)
        assert len(a1) >= 1
        assert len(a2) == 0
