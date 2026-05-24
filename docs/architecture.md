# Architecture

## System Design

The ML Monitoring system is built around four core monitoring dimensions:

1. **Data Drift Detection** - Detects when input feature distributions change
2. **Model Performance Monitoring** - Tracks classification metrics over time
3. **Data Quality Monitoring** - Validates data integrity and completeness
4. **Target Drift Monitoring** - Detects shifts in outcome distributions

## Component Interaction

```
Production ML Pipeline
        |
        v
[Data Ingestion] --> [Feature Store/DB]
        |
        v
[Monitoring API (FastAPI)] -+-> [Data Drift Monitor]
                            |-> [Performance Monitor]
                            |-> [Data Quality Monitor]
                            |-> [Target Drift Monitor]
                            |
                            v
                    [Test Suites (Pass/Fail)]
                            |
                            v
                    [Alert Engine] --> [Slack/Email/PagerDuty]
                            |
                            v
                    [Report Storage (PostgreSQL)]
                            |
                            v
                    [Dashboards (Evidently UI / Grafana)]
```

## Statistical Tests

| Test | Type | Use Case |
|------|------|----------|
| Kolmogorov-Smirnov | Non-parametric | General numerical drift |
| Population Stability Index | Binning | Score distribution stability |
| Wasserstein Distance | Metric | Magnitude of distribution shift |
| Jensen-Shannon Divergence | Information theory | Symmetric distance measure |
| Chi-squared | Categorical | Category frequency changes |
| Anderson-Darling | Non-parametric | Tail sensitivity |

## Deployment Modes

### Batch Monitoring
- Runs on schedule (every 6 hours)
- Processes accumulated production data
- Generates periodic reports

### Real-time Monitoring
- FastAPI endpoint accepts data batches
- Aggregates into windows for statistical testing
- Low-latency alerting on threshold breaches

## Data Flow

1. Reference data (training set) stored at initialization
2. Production data arrives in batches
3. Statistical comparison performed against reference
4. Results stored in PostgreSQL
5. Alerts dispatched if thresholds exceeded
6. Dashboards updated for visual monitoring
