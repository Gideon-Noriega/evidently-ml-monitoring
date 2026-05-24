"""Custom Metrics for Credit Scoring Monitoring."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
from scipy import stats


class CreditScoringMetrics:
    """Gini, KS, PSI, approval rates, risk tiers."""

    def __init__(self, prediction_col="predicted_probability", target_col="default"):
        self.prediction_col = prediction_col
        self.target_col = target_col

    def compute_gini(self, data: pd.DataFrame) -> float:
        preds = data[self.prediction_col].values
        targets = data[self.target_col].values
        idx = np.argsort(preds)
        st = targets[idx]
        n = len(st)
        cum_t = np.cumsum(st) / st.sum()
        cum_p = np.arange(1, n + 1) / n
        return float(2 * np.trapz(cum_t, cum_p) - 1)

    def compute_ks_statistic(self, data: pd.DataFrame) -> dict[str, float]:
        preds = data[self.prediction_col].values
        targets = data[self.target_col].values
        dp = preds[targets == 1]
        ndp = preds[targets == 0]
        ks, pv = stats.ks_2samp(dp, ndp)
        thresholds = np.linspace(0, 1, 100)
        max_sep, best_t = 0.0, 0.5
        for t in thresholds:
            sep = abs((dp <= t).mean() - (ndp <= t).mean())
            if sep > max_sep:
                max_sep, best_t = sep, t
        return {"ks_statistic": float(ks), "p_value": float(pv), "max_separation": float(max_sep), "optimal_threshold": float(best_t)}

    def compute_psi(self, ref: pd.DataFrame, cur: pd.DataFrame, n_bins=10) -> dict[str, Any]:
        rs = ref[self.prediction_col].values
        cs = cur[self.prediction_col].values
        edges = np.percentile(rs, np.linspace(0, 100, n_bins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        rp = np.histogram(rs, bins=edges)[0] / len(rs)
        cp = np.histogram(cs, bins=edges)[0] / len(cs)
        rp, cp = np.clip(rp, 1e-10, None), np.clip(cp, 1e-10, None)
        psi = float(np.sum((cp - rp) * np.log(cp / rp)))
        interp = "stable" if psi < 0.1 else ("moderate_shift" if psi < 0.25 else "significant_shift")
        return {"psi": psi, "interpretation": interp}

    def compute_approval_rate(self, data: pd.DataFrame, threshold=0.5) -> dict[str, float]:
        preds = data[self.prediction_col].values
        approved = (preds < threshold).sum()
        n = len(preds)
        return {"approval_rate": float(approved / n), "rejection_rate": float(1 - approved / n), "total_applications": n}

    def compute_risk_tier_distribution(self, data: pd.DataFrame) -> dict[str, dict[str, Any]]:
        preds = data[self.prediction_col].values
        n = len(preds)
        tiers = {"very_low_risk": (0, 0.1), "low_risk": (0.1, 0.25), "medium_risk": (0.25, 0.5), "high_risk": (0.5, 0.75), "very_high_risk": (0.75, 1.01)}
        dist = {}
        for name, (lo, hi) in tiers.items():
            count = int(((preds >= lo) & (preds < hi)).sum())
            dist[name] = {"count": count, "proportion": float(count / n)}
        return dist

    def compute_all_metrics(self, current_data, reference_data=None):
        m = {}
        if self.target_col in current_data.columns:
            m["gini"] = self.compute_gini(current_data)
            m["ks_statistic"] = self.compute_ks_statistic(current_data)
        if reference_data is not None:
            m["psi"] = self.compute_psi(reference_data, current_data)
        m["approval_rate"] = self.compute_approval_rate(current_data)
        m["risk_tiers"] = self.compute_risk_tier_distribution(current_data)
        return m
