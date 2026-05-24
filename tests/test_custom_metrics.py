"""Tests for custom credit scoring metrics."""
import pytest
from src.reports.custom_metrics import CreditScoringMetrics


@pytest.mark.unit
class TestCreditScoringMetrics:
    def test_gini(self, reference_data):
        m = CreditScoringMetrics()
        gini = m.compute_gini(reference_data)
        assert -1 <= gini <= 1

    def test_ks(self, reference_data):
        m = CreditScoringMetrics()
        r = m.compute_ks_statistic(reference_data)
        assert 0 <= r["ks_statistic"] <= 1
        assert 0 <= r["optimal_threshold"] <= 1

    def test_psi(self, reference_data, current_data_no_drift):
        m = CreditScoringMetrics()
        r = m.compute_psi(reference_data, current_data_no_drift)
        assert r["psi"] >= 0

    def test_approval_rate(self, reference_data):
        m = CreditScoringMetrics()
        r = m.compute_approval_rate(reference_data)
        assert abs(r["approval_rate"] + r["rejection_rate"] - 1.0) < 0.001

    def test_risk_tiers(self, reference_data):
        m = CreditScoringMetrics()
        r = m.compute_risk_tier_distribution(reference_data)
        total = sum(t["count"] for t in r.values())
        assert total == len(reference_data)
