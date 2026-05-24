"""Test Suite definitions for ML Monitoring with CI/CD quality gates."""
from __future__ import annotations
import logging
from typing import Any
import pandas as pd
import yaml
from evidently import ColumnMapping
from evidently.test_preset import DataStabilityTestPreset
from evidently.test_suite import TestSuite
from evidently.tests import (
    TestColumnDrift, TestShareOfDriftedColumns, TestShareOfMissingValues,
    TestNumberOfDuplicatedRows, TestColumnShareOfMissingValues,
    TestMeanInNSigmas, TestValueRange, TestNumberOfColumns,
)

logger = logging.getLogger(__name__)


class MonitoringTestSuites:
    """Pre-configured test suites for drift, quality, stability, and CI/CD gates."""

    def __init__(self, config_path: str = "configs/monitoring_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.column_mapping = ColumnMapping(
            target=self.config["reference"]["target_column"],
            prediction=self.config["reference"]["prediction_column"],
            numerical_features=self.config["features"]["numerical"],
            categorical_features=self.config["features"]["categorical"],
        )

    def run_drift_test_suite(self, reference_data: pd.DataFrame, current_data: pd.DataFrame) -> dict[str, Any]:
        dc = self.config["drift"]
        t = dc["univariate"]["threshold"]
        st = dc["dataset_level"]["share_drifted_features_threshold"]
        tests = [TestShareOfDriftedColumns(lt=st, stattest=dc["univariate"]["numerical_method"], stattest_threshold=t)]
        for feat, ft in dc["univariate"].get("per_feature_thresholds", {}).items():
            tests.append(TestColumnDrift(column_name=feat, stattest=dc["univariate"]["numerical_method"], stattest_threshold=ft))
        suite = TestSuite(tests=tests)
        suite.run(reference_data=reference_data, current_data=current_data, column_mapping=self.column_mapping)
        r = suite.as_dict()
        return {"suite_name": "data_drift", "passed": all(t["status"] == "SUCCESS" for t in r.get("tests", [])), "tests": r.get("tests", []), "summary": r.get("summary", {})}

    def run_quality_test_suite(self, reference_data: pd.DataFrame, current_data: pd.DataFrame) -> dict[str, Any]:
        qc = self.config["data_quality"]
        mt = qc["missing_values"]["global_threshold"]
        dt = qc["duplicates"]["threshold"]
        tests = [TestShareOfMissingValues(lte=mt), TestNumberOfDuplicatedRows(lte=int(len(current_data) * dt)), TestNumberOfColumns(eq=len(reference_data.columns))]
        for feat, ft in qc["missing_values"].get("per_feature_thresholds", {}).items():
            tests.append(TestColumnShareOfMissingValues(column_name=feat, lte=ft))
        for feat, (mn, mx) in qc["schema"].get("check_value_ranges", {}).items():
            tests.append(TestValueRange(column_name=feat, left=mn, right=mx))
        for feat in self.config["features"]["numerical"][:5]:
            tests.append(TestMeanInNSigmas(column_name=feat, n=3))
        suite = TestSuite(tests=tests)
        suite.run(reference_data=reference_data, current_data=current_data, column_mapping=self.column_mapping)
        r = suite.as_dict()
        return {"suite_name": "data_quality", "passed": all(t["status"] == "SUCCESS" for t in r.get("tests", [])), "tests": r.get("tests", [])}

    def run_stability_test_suite(self, reference_data: pd.DataFrame, current_data: pd.DataFrame) -> dict[str, Any]:
        suite = TestSuite(tests=[DataStabilityTestPreset()])
        suite.run(reference_data=reference_data, current_data=current_data, column_mapping=self.column_mapping)
        r = suite.as_dict()
        return {"suite_name": "data_stability", "passed": all(t["status"] == "SUCCESS" for t in r.get("tests", [])), "tests": r.get("tests", [])}

    def run_cicd_gate_suite(self, reference_data: pd.DataFrame, current_data: pd.DataFrame) -> dict[str, Any]:
        dc = self.config["drift"]
        qc = self.config["data_quality"]
        tests = [TestShareOfDriftedColumns(lt=dc["dataset_level"]["share_drifted_features_threshold"]), TestShareOfMissingValues(lte=qc["missing_values"]["global_threshold"]), TestNumberOfColumns(eq=len(reference_data.columns))]
        for feat, (mn, mx) in qc["schema"].get("check_value_ranges", {}).items():
            tests.append(TestValueRange(column_name=feat, left=mn, right=mx))
        suite = TestSuite(tests=tests)
        suite.run(reference_data=reference_data, current_data=current_data, column_mapping=self.column_mapping)
        r = suite.as_dict()
        passed = all(t["status"] == "SUCCESS" for t in r.get("tests", []))
        return {"suite_name": "cicd_quality_gate", "passed": passed, "gate_decision": "PASS" if passed else "BLOCK", "tests": r.get("tests", [])}

    def run_all_suites(self, reference_data: pd.DataFrame, current_data: pd.DataFrame) -> dict[str, dict[str, Any]]:
        results = {"drift": self.run_drift_test_suite(reference_data, current_data), "quality": self.run_quality_test_suite(reference_data, current_data), "stability": self.run_stability_test_suite(reference_data, current_data), "cicd_gate": self.run_cicd_gate_suite(reference_data, current_data)}
        results["_summary"] = {"all_passed": all(s.get("passed", False) for k, s in results.items() if k != "_summary")}
        return results
