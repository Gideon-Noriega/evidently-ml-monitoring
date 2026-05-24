# Evidently ML Monitoring -- Credit Scoring Model

Production-grade ML monitoring system for a credit scoring model, built with [Evidently AI](https://evidentlyai.com/). Detects data drift, model performance degradation, target drift, and data quality issues with automated alerting.

## Architecture

```
+-----------------------------------------------------------------------------+
|                        ML Monitoring Platform                                |
+-----------------------------------------------------------------------------+
|                                                                             |
|  +--------------+    +------------------+    +------------------------+    |
|  |  Production  |--->|  FastAPI Service  |--->|  Evidently Reports     |    |
|  |  Data Stream |    |  /api/monitor     |    |  - Data Drift          |    |
|  +--------------+    +------------------+    |  - Model Performance   |    |
|                              |                |  - Data Quality        |    |
|                              |                |  - Target Drift        |    |
|                              v                +------------+-----------+    |
|                      +------------------+                 |                |
|                      |   Test Suites    |                 |                |
|                      |  (Pass/Fail)     |                 v                |
|                      +--------+---------+    +------------------------+    |
|                               |              |    Evidently UI        |    |
|                               v              |    (Dashboards)        |    |
|                      +------------------+    +------------------------+    |
|                      |   Alert Engine   |                 |                |
|                      |  - Slack         |                 v                |
|                      |  - Email         |    +------------------------+    |
|                      |  - PagerDuty     |    |   PostgreSQL           |    |
|                      +------------------+    +------------------------+    |
|                                                           |                |
|                                                           v                |
|                                              +------------------------+    |
|                                              |   Grafana              |    |
|                                              |   (Visualization)      |    |
|                                              +------------------------+    |
+-----------------------------------------------------------------------------+

+-----------------------------------------------------------------------------+
|                         Data Flow                                            |
+-----------------------------------------------------------------------------+
|                                                                             |
|  Reference Data --+                                                         |
|  (Training Set)   |    +----------+    +----------+    +--------------+    |
|                   +--->|  Drift   |--->|  Tests   |--->|  Alerts &    |    |
|  Current Data ----+    |  Detect  |    |  Suites  |    |  Reports     |    |
|  (Production)          +----------+    +----------+    +--------------+    |
|                                                                             |
|  Statistical Tests: KS, PSI, Wasserstein, Chi-Squared, Jensen-Shannon      |
+-----------------------------------------------------------------------------+
```

## Features

### Data Drift Detection
- **Univariate drift** -- per-feature distribution shift (KS, PSI, Wasserstein, Chi-squared, Jensen-Shannon)
- **Multivariate drift** -- dataset-level drift using domain classifier
- **Feature importance drift** -- weighted drift based on model feature importances
- **Prediction drift** -- distribution shift in model outputs
- **Configurable thresholds** -- per-feature and global sensitivity tuning

### Model Performance Monitoring
- **Classification metrics** -- accuracy, precision, recall, F1, AUC-ROC, log loss
- **Performance over time** -- sliding window metric tracking
- **Segment analysis** -- performance breakdown by customer segments (income brackets, ownership)
- **Degradation detection** -- automatic alerting on metric drops

### Data Quality Monitoring
- **Missing values** -- rate tracking per feature with thresholds
- **Duplicates** -- detection of duplicate records in production batches
- **Outliers** -- statistical outlier detection (IQR, z-score)
- **Schema validation** -- column presence, type checking, range validation
- **Feature statistics** -- mean, std, min, max drift from reference

### Target Drift
- **Label distribution shift** -- detect when approval/rejection rates change
- **Prediction vs actual comparison** -- monitor calibration degradation
- **Concept drift indicators** -- feature-target correlation shift detection
- **Expected Calibration Error** -- ECE tracking over time

### Custom Credit Scoring Metrics
- **Gini coefficient** -- model discrimination power
- **KS statistic** -- maximum separation between classes
- **Population Stability Index** -- score distribution stability
- **Approval/rejection rates** -- business metric tracking
- **Risk tier distribution** -- portfolio composition monitoring

### Alerting
- **Multi-channel** -- Slack, email, PagerDuty integration
- **Severity levels** -- info, warning, critical with escalation
- **Cooldown deduplication** -- suppress repeated alerts
- **Alert playbook** -- documented runbook for each alert type

### Test Suites (CI/CD Quality Gates)
- **Drift test suite** -- block deployment on significant drift
- **Quality test suite** -- validate data integrity
- **Stability test suite** -- comprehensive stability checks
- **CI/CD gate** -- automated pass/fail for deployment pipelines

## Quick Start

### Prerequisites
- Python 3.10+
- Docker & Docker Compose (for full stack)

### Local Development

```bash
git clone https://github.com/your-user/evidently-ml-monitoring.git
cd evidently-ml-monitoring
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Generate reference data and run monitoring
make generate-data
make run-monitoring
make generate-reports
```

### Full Stack (Docker)

```bash
cp .env.example .env
docker compose up -d

# Simulate drift
make simulate-drift

# Dashboards:
# Evidently UI: http://localhost:8080
# Grafana:      http://localhost:3000 (admin/admin)
# API docs:     http://localhost:8000/docs
```

### Run Tests

```bash
make test          # all tests
make test-unit     # unit tests only
make lint          # ruff + mypy
```

## Use Case: Credit Scoring Model

Monitors a production credit scoring model with these features:

| Feature | Type | Description |
|---------|------|-------------|
| age | numerical | Applicant age |
| income | numerical | Annual income |
| debt_to_income | numerical | Debt-to-income ratio |
| credit_utilization | numerical | Credit utilization % |
| num_open_accounts | numerical | Open credit accounts |
| num_late_payments | numerical | Late payments (last 2y) |
| credit_history_length | numerical | Years of credit history |
| loan_amount | numerical | Requested loan amount |
| employment_length | numerical | Years at employer |
| home_ownership | categorical | Own, Rent, Mortgage |
| loan_purpose | categorical | Purpose of loan |
| verification_status | categorical | Income verification |

**Target:** `default` (binary: 0/1)
**Prediction:** `predicted_probability` (0.0 - 1.0)

## Project Structure

```
evidently-ml-monitoring/
+-- src/
|   +-- monitors/          # Core monitoring modules
|   |   +-- data_drift.py
|   |   +-- model_performance.py
|   |   +-- data_quality.py
|   |   +-- target_drift.py
|   +-- reports/           # Report generation
|   |   +-- generator.py
|   |   +-- custom_metrics.py
|   +-- tests_suites/      # Test suite definitions
|   |   +-- suites.py
|   +-- alerting/          # Alert engine
|   |   +-- engine.py
|   |   +-- channels.py
|   +-- simulation/        # Drift simulation
|   |   +-- drift_simulator.py
|   +-- api/               # FastAPI endpoint
|       +-- app.py
+-- data/                  # Reference + production data
+-- tests/                 # Test suite
+-- configs/               # Configuration files
+-- notebooks/             # Interactive analysis
+-- docs/                  # Documentation
+-- docker-compose.yml
+-- Makefile
+-- pyproject.toml
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Service health check |
| POST | `/monitor` | Run full monitoring suite |
| POST | `/test-suite` | Run test suites (CI/CD gate) |
| GET | `/drift/{feature}` | Check single feature drift |
| POST | `/refresh-reference` | Reload reference dataset |

## Configuration

All parameters in `configs/monitoring_config.yaml`:

```yaml
drift:
  univariate_method: "ks"
  threshold: 0.05
  feature_importance_weighted: true

performance:
  degradation_threshold: 0.10

alerting:
  channels: ["slack", "email"]
  cooldown_minutes: 60
```

## License

MIT
