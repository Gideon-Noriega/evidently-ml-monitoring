# Alert Playbook

## Dataset Drift Detected (Critical)

**Symptom:** More than 30% of features show distribution shift.

**Causes:**
- Upstream data pipeline changes
- New customer segment
- Seasonal patterns not in reference
- Data collection bug

**Actions:**
1. Check which features are drifting
2. Investigate upstream data sources
3. If legitimate: update reference and retrain
4. If bug: fix pipeline

---

## Model Performance Degradation (Critical)

**Symptom:** Key metrics dropped >10% from reference.

**Causes:**
- Input data drift
- Concept drift
- Model staleness
- Label quality issues

**Actions:**
1. Check data drift report
2. Compare segment-level performance
3. Check target drift for concept drift
4. If confirmed: trigger retraining

---

## Data Quality Issues (Warning/Critical)

**Symptom:** Missing values, outliers, or schema violations.

**Causes:**
- Upstream ETL failures
- Schema migration
- Data provider issues

**Actions:**
1. Identify affected features
2. Check upstream pipeline logs
3. Validate against business rules

---

## Target Distribution Drift (Critical)

**Symptom:** Default rate significantly changed.

**Causes:**
- Economic environment change
- Policy change
- Fraud pattern shift

**Actions:**
1. Verify label generation
2. Check business policy changes
3. Plan model recalibration

---

## Escalation Matrix

| Severity | Response Time | Escalation |
|----------|--------------|------------|
| Info | Next business day | None |
| Warning | 4 hours | Team lead if unresolved in 8h |
| Critical | 30 minutes | Manager if unresolved in 2h |
