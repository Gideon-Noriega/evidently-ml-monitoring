"""Test fixtures for ML monitoring tests."""
import numpy as np
import pandas as pd
import pytest
import yaml
import os


@pytest.fixture
def reference_data():
    rng = np.random.default_rng(42)
    n = 500
    data = pd.DataFrame({
        "age": rng.normal(38, 12, n).clip(18, 80),
        "income": rng.normal(65000, 30000, n).clip(15000, 500000),
        "debt_to_income": rng.normal(0.35, 0.15, n).clip(0, 2.0),
        "credit_utilization": rng.normal(0.30, 0.20, n).clip(0, 1.0),
        "num_open_accounts": rng.normal(8, 4, n).clip(1, 30).astype(int),
        "num_late_payments": rng.normal(1.5, 2.0, n).clip(0, 15).astype(int),
        "credit_history_length": rng.normal(12, 7, n).clip(0, 40),
        "loan_amount": rng.normal(15000, 10000, n).clip(1000, 100000),
        "employment_length": rng.normal(6, 4, n).clip(0, 30),
        "home_ownership": rng.choice(["OWN", "RENT", "MORTGAGE"], n, p=[0.2, 0.35, 0.45]),
        "loan_purpose": rng.choice(["debt_consolidation", "credit_card", "home_improvement", "major_purchase", "other"], n, p=[0.4, 0.25, 0.15, 0.1, 0.1]),
        "verification_status": rng.choice(["Verified", "Source Verified", "Not Verified"], n, p=[0.35, 0.35, 0.30]),
    })
    prob = 0.1 * (data["debt_to_income"] - 0.35) / 0.15 + 0.15 * (data["credit_utilization"] - 0.30) / 0.20
    prob = 1 / (1 + np.exp(-(prob - 1.5)))
    data["default"] = (rng.random(n) < prob).astype(int)
    data["predicted_probability"] = np.clip(prob + rng.normal(0, 0.05, n), 0.01, 0.99)
    return data


@pytest.fixture
def current_data_no_drift():
    rng = np.random.default_rng(123)
    n = 300
    data = pd.DataFrame({
        "age": rng.normal(38, 12, n).clip(18, 80),
        "income": rng.normal(65000, 30000, n).clip(15000, 500000),
        "debt_to_income": rng.normal(0.35, 0.15, n).clip(0, 2.0),
        "credit_utilization": rng.normal(0.30, 0.20, n).clip(0, 1.0),
        "num_open_accounts": rng.normal(8, 4, n).clip(1, 30).astype(int),
        "num_late_payments": rng.normal(1.5, 2.0, n).clip(0, 15).astype(int),
        "credit_history_length": rng.normal(12, 7, n).clip(0, 40),
        "loan_amount": rng.normal(15000, 10000, n).clip(1000, 100000),
        "employment_length": rng.normal(6, 4, n).clip(0, 30),
        "home_ownership": rng.choice(["OWN", "RENT", "MORTGAGE"], n, p=[0.2, 0.35, 0.45]),
        "loan_purpose": rng.choice(["debt_consolidation", "credit_card", "home_improvement", "major_purchase", "other"], n, p=[0.4, 0.25, 0.15, 0.1, 0.1]),
        "verification_status": rng.choice(["Verified", "Source Verified", "Not Verified"], n, p=[0.35, 0.35, 0.30]),
    })
    prob = 0.1 * (data["debt_to_income"] - 0.35) / 0.15 + 0.15 * (data["credit_utilization"] - 0.30) / 0.20
    prob = 1 / (1 + np.exp(-(prob - 1.5)))
    data["default"] = (rng.random(n) < prob).astype(int)
    data["predicted_probability"] = np.clip(prob + rng.normal(0, 0.05, n), 0.01, 0.99)
    return data


@pytest.fixture
def current_data_with_drift():
    rng = np.random.default_rng(99)
    n = 300
    data = pd.DataFrame({
        "age": rng.normal(45, 10, n).clip(18, 80),
        "income": rng.normal(40000, 20000, n).clip(15000, 500000),
        "debt_to_income": rng.normal(0.55, 0.20, n).clip(0, 2.0),
        "credit_utilization": rng.normal(0.60, 0.20, n).clip(0, 1.0),
        "num_open_accounts": rng.normal(12, 5, n).clip(1, 30).astype(int),
        "num_late_payments": rng.normal(4, 3, n).clip(0, 15).astype(int),
        "credit_history_length": rng.normal(8, 5, n).clip(0, 40),
        "loan_amount": rng.normal(25000, 15000, n).clip(1000, 100000),
        "employment_length": rng.normal(3, 2, n).clip(0, 30),
        "home_ownership": rng.choice(["OWN", "RENT", "MORTGAGE"], n, p=[0.1, 0.6, 0.3]),
        "loan_purpose": rng.choice(["debt_consolidation", "credit_card", "home_improvement", "major_purchase", "other"], n, p=[0.6, 0.2, 0.05, 0.05, 0.1]),
        "verification_status": rng.choice(["Verified", "Source Verified", "Not Verified"], n, p=[0.2, 0.2, 0.6]),
    })
    prob = 0.15 * (data["debt_to_income"] - 0.35) / 0.15 + 0.2 * (data["credit_utilization"] - 0.30) / 0.20 + 0.1 * (data["num_late_payments"] - 1.5) / 2.0
    prob = 1 / (1 + np.exp(-(prob - 0.8)))
    data["default"] = (rng.random(n) < prob).astype(int)
    data["predicted_probability"] = np.clip(prob + rng.normal(0, 0.1, n), 0.01, 0.99)
    return data


@pytest.fixture
def config_path(tmp_path, reference_data):
    config = {
        "project": {"name": "test", "model_type": "binary_classification"},
        "reference": {"path": str(tmp_path / "ref.csv"), "target_column": "default", "prediction_column": "predicted_probability", "prediction_threshold": 0.5},
        "features": {"numerical": ["age", "income", "debt_to_income", "credit_utilization", "num_open_accounts", "num_late_payments", "credit_history_length", "loan_amount", "employment_length"],
                     "categorical": ["home_ownership", "loan_purpose", "verification_status"]},
        "drift": {"univariate": {"numerical_method": "ks", "categorical_method": "chisquare", "threshold": 0.05, "per_feature_thresholds": {"income": 0.01}},
                  "multivariate": {"method": "domain_classifier", "threshold": 0.55},
                  "dataset_level": {"share_drifted_features_threshold": 0.3},
                  "feature_importance_weighted": True,
                  "feature_importances": {"income": 0.18, "credit_utilization": 0.15, "debt_to_income": 0.14, "num_late_payments": 0.12, "credit_history_length": 0.10, "loan_amount": 0.09, "age": 0.07, "employment_length": 0.06, "num_open_accounts": 0.04, "home_ownership": 0.03, "loan_purpose": 0.01, "verification_status": 0.01}},
        "performance": {"metrics": ["accuracy", "precision", "recall", "f1", "roc_auc"], "thresholds": {"accuracy": 0.75, "roc_auc": 0.80}, "degradation_threshold": 0.10, "window_size": 1000},
        "data_quality": {"missing_values": {"global_threshold": 0.05, "per_feature_thresholds": {"income": 0.01}}, "duplicates": {"threshold": 0.01}, "outliers": {"method": "iqr", "iqr_multiplier": 3.0, "threshold": 0.05}, "schema": {"check_column_names": True, "check_column_types": True, "check_value_ranges": {"age": [18, 100], "credit_utilization": [0.0, 1.0]}}},
        "target_drift": {"method": "chisquare", "threshold": 0.05, "prediction_drift_method": "ks", "prediction_drift_threshold": 0.05, "monitor_calibration": True},
        "alerting": {"enabled": False, "channels": [], "severity_levels": {"info": {"description": "Info"}, "warning": {"description": "Warning", "cooldown_minutes": 1}, "critical": {"description": "Critical", "cooldown_minutes": 1}}, "rules": []},
        "schedule": {"batch_monitoring": {"cron": "0 */6 * * *"}},
    }
    cfg_file = tmp_path / "config.yaml"
    with open(cfg_file, "w") as f:
        yaml.dump(config, f)
    reference_data.to_csv(tmp_path / "ref.csv", index=False)
    return str(cfg_file)
