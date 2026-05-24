"""Drift Simulator: generates reference and drifted production data for demos."""
from __future__ import annotations
import argparse
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)
DATA_DIR = Path("data")

FEATURE_PARAMS = {
    "age": {"mean": 38, "std": 12, "min": 18, "max": 80},
    "income": {"mean": 65000, "std": 30000, "min": 15000, "max": 500000},
    "debt_to_income": {"mean": 0.35, "std": 0.15, "min": 0.0, "max": 2.0},
    "credit_utilization": {"mean": 0.30, "std": 0.20, "min": 0.0, "max": 1.0},
    "num_open_accounts": {"mean": 8, "std": 4, "min": 1, "max": 30},
    "num_late_payments": {"mean": 1.5, "std": 2.0, "min": 0, "max": 15},
    "credit_history_length": {"mean": 12, "std": 7, "min": 0, "max": 40},
    "loan_amount": {"mean": 15000, "std": 10000, "min": 1000, "max": 100000},
    "employment_length": {"mean": 6, "std": 4, "min": 0, "max": 30},
}

CAT_PARAMS = {
    "home_ownership": {"values": ["OWN", "RENT", "MORTGAGE"], "probs": [0.2, 0.35, 0.45]},
    "loan_purpose": {"values": ["debt_consolidation", "credit_card", "home_improvement", "major_purchase", "other"], "probs": [0.4, 0.25, 0.15, 0.1, 0.1]},
    "verification_status": {"values": ["Verified", "Source Verified", "Not Verified"], "probs": [0.35, 0.35, 0.30]},
}


class DriftSimulator:
    """Simulate drift patterns: gradual, sudden, quality degradation, concept drift."""

    def __init__(self, n_samples=5000, random_state=42):
        self.n_samples = n_samples
        self.rng = np.random.default_rng(random_state)
        DATA_DIR.mkdir(exist_ok=True)

    def generate_reference_data(self) -> pd.DataFrame:
        data = self._gen_features()
        data = self._add_target(data)
        data = self._add_predictions(data)
        return data

    def generate_current_data(self, drift_type="none", drift_magnitude=0.3, n_samples=None) -> pd.DataFrame:
        n = n_samples or self.n_samples
        data = self._gen_features(n)
        if drift_type == "gradual":
            data = self._gradual_drift(data, drift_magnitude)
        elif drift_type == "sudden":
            data = self._sudden_drift(data, drift_magnitude)
        elif drift_type == "quality":
            data = self._quality_degrade(data, drift_magnitude)
        data = self._add_target(data, drift_type, drift_magnitude)
        data = self._add_predictions(data)
        return data

    def _gen_features(self, n=None):
        n = n or self.n_samples
        data = {}
        for feat, p in FEATURE_PARAMS.items():
            v = self.rng.normal(p["mean"], p["std"], n)
            v = np.clip(v, p["min"], p["max"])
            if feat in ("num_open_accounts", "num_late_payments"):
                v = np.round(v).astype(int)
            data[feat] = v
        for feat, p in CAT_PARAMS.items():
            data[feat] = self.rng.choice(p["values"], size=n, p=p["probs"])
        return pd.DataFrame(data)

    def _add_target(self, data, drift_type="none", mag=0.0):
        prob = np.zeros(len(data))
        prob += 0.1 * (data["debt_to_income"] - 0.35) / 0.15
        prob += 0.15 * (data["credit_utilization"] - 0.30) / 0.20
        prob += 0.12 * (data["num_late_payments"] - 1.5) / 2.0
        prob -= 0.08 * (data["income"] - 65000) / 30000
        prob -= 0.06 * (data["credit_history_length"] - 12) / 7
        prob += 0.05 * (data["loan_amount"] - 15000) / 10000
        prob = 1 / (1 + np.exp(-(prob - 1.5)))
        if drift_type == "concept":
            prob += mag * 0.1 * (data["loan_amount"] - 15000) / 10000
            prob = np.clip(prob, 0.01, 0.99)
        data["default"] = (self.rng.random(len(data)) < prob).astype(int)
        return data

    def _add_predictions(self, data):
        feats = list(FEATURE_PARAMS.keys())
        X = data[feats].copy()
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X, data["default"])
        data["predicted_probability"] = model.predict_proba(X)[:, 1]
        return data

    def _gradual_drift(self, data, mag):
        data["income"] = data["income"] * (1 - 0.15 * mag)
        data["credit_utilization"] = np.clip(data["credit_utilization"] + 0.1 * mag, 0, 1)
        data["debt_to_income"] = np.clip(data["debt_to_income"] + 0.08 * mag, 0, 2.0)
        mask = self.rng.random(len(data)) < mag * 0.3
        data.loc[mask, "home_ownership"] = "RENT"
        return data

    def _sudden_drift(self, data, mag):
        data["income"] = data["income"] * (1 - 0.3 * mag)
        data["credit_utilization"] = np.clip(data["credit_utilization"] + 0.25 * mag, 0, 1)
        data["num_late_payments"] = np.clip(data["num_late_payments"] + self.rng.poisson(3 * mag, len(data)), 0, 15)
        mask = self.rng.random(len(data)) < mag * 0.5
        data.loc[mask, "loan_purpose"] = "debt_consolidation"
        return data

    def _quality_degrade(self, data, mag):
        n = len(data)
        for col in ["income", "employment_length", "credit_history_length"]:
            mask = self.rng.random(n) < mag * 0.1
            data.loc[mask, col] = np.nan
        om = self.rng.random(n) < mag * 0.05
        data.loc[om, "income"] = data.loc[om, "income"] * 10
        nd = int(n * mag * 0.03)
        if nd > 0:
            data = pd.concat([data, data.iloc[self.rng.choice(n, nd)].copy()], ignore_index=True)
        return data

    def simulate_gradual_drift(self, n_steps=10):
        datasets = []
        for i in range(n_steps):
            mag = i / (n_steps - 1) if n_steps > 1 else 0
            batch = self.generate_current_data("gradual", mag, self.n_samples // 2)
            batch["batch_id"] = i
            datasets.append(batch)
        return datasets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["generate-baseline", "gradual", "sudden", "quality", "concept"], default="generate-baseline")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--magnitude", type=float, default=0.5)
    parser.add_argument("--samples", type=int, default=5000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    sim = DriftSimulator(n_samples=args.samples)

    if args.mode == "generate-baseline":
        ref = sim.generate_reference_data()
        ref.to_csv(DATA_DIR / "reference_data.csv", index=False)
        cur = sim.generate_current_data("none")
        cur.to_csv(DATA_DIR / "current_data.csv", index=False)
        logger.info(f"Saved reference ({len(ref)}) and current ({len(cur)}) data")
    elif args.mode == "gradual":
        for i, ds in enumerate(sim.simulate_gradual_drift(args.steps)):
            ds.to_csv(DATA_DIR / f"batch_{i:03d}.csv", index=False)
    else:
        cur = sim.generate_current_data(args.mode, args.magnitude)
        cur.to_csv(DATA_DIR / f"current_{args.mode}_drift.csv", index=False)
    print("Simulation complete.")

if __name__ == "__main__":
    main()
