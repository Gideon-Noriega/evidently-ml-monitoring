"""
Interactive Drift Analysis (script version).
Run as: python notebooks/drift_analysis.py
"""
import sys
sys.path.insert(0, ".")

import pandas as pd
import numpy as np
from src.simulation.drift_simulator import DriftSimulator
from src.monitors.data_drift import DataDriftMonitor
from src.reports.custom_metrics import CreditScoringMetrics

print("=" * 60)
print("DRIFT ANALYSIS - Credit Scoring Model")
print("=" * 60)

sim = DriftSimulator(n_samples=2000)
ref = sim.generate_reference_data()
cur_none = sim.generate_current_data("none")
cur_gradual = sim.generate_current_data("gradual", 0.5)
cur_sudden = sim.generate_current_data("sudden", 0.7)

print(f"\nReference: {len(ref)} rows")
print(f"Current (none): {len(cur_none)} rows")
print(f"Current (gradual): {len(cur_gradual)} rows")
print(f"Current (sudden): {len(cur_sudden)} rows")

monitor = DataDriftMonitor("configs/monitoring_config.yaml")

print("\n--- No Drift ---")
r = monitor.detect_drift(ref, cur_none)
print(f"  Drifted: {r.is_drifted}, Share: {r.share_drifted_features:.1%}")

print("\n--- Gradual Drift ---")
r = monitor.detect_drift(ref, cur_gradual)
print(f"  Drifted: {r.is_drifted}, Share: {r.share_drifted_features:.1%}")
print(f"  Features: {r.drifted_features}")

print("\n--- Sudden Drift ---")
r = monitor.detect_drift(ref, cur_sudden)
print(f"  Drifted: {r.is_drifted}, Share: {r.share_drifted_features:.1%}")
print(f"  Features: {r.drifted_features}")

print("\n--- Statistical Test Comparison (income) ---")
tests = monitor.run_multiple_tests(ref, cur_sudden, "income")
for name, res in tests.items():
    if "error" not in res:
        print(f"  {name:15s}: drift={res['drift_detected']}, score={res.get('drift_score', 'N/A')}")

print("\n--- Custom Metrics ---")
m = CreditScoringMetrics()
metrics = m.compute_all_metrics(ref, ref)
print(f"  Gini: {metrics.get('gini', 0):.4f}")
if "ks_statistic" in metrics:
    print(f"  KS: {metrics['ks_statistic']['ks_statistic']:.4f}")
if "psi" in metrics:
    print(f"  PSI: {metrics['psi']['psi']:.6f} ({metrics['psi']['interpretation']})")
print("\nDone.")
