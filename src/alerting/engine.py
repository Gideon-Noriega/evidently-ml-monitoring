"""Alert Engine for ML Monitoring with cooldown deduplication."""
from __future__ import annotations
import hashlib
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
import yaml
from src.alerting.channels import AlertChannel, SlackChannel, EmailChannel

logger = logging.getLogger(__name__)


@dataclass
class Alert:
    id: str
    rule_name: str
    severity: str
    title: str
    description: str
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    acknowledged: bool = False


class AlertEngine:
    """Evaluate monitoring results and dispatch alerts with deduplication."""

    def __init__(self, config_path: str = "configs/monitoring_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.alert_config = self.config["alerting"]
        self.enabled = self.alert_config.get("enabled", True)
        self.severity_config = self.alert_config.get("severity_levels", {})
        self._history: dict[str, float] = {}
        self.channels: list[AlertChannel] = self._init_channels()

    def _init_channels(self) -> list[AlertChannel]:
        channels = []
        for ch in self.alert_config.get("channels", []):
            if ch.get("type") == "slack":
                channels.append(SlackChannel(webhook_env=ch.get("webhook_env", "SLACK_WEBHOOK_URL"), channel=ch.get("channel", "#ml-monitoring")))
            elif ch.get("type") == "email":
                channels.append(EmailChannel(smtp_host_env=ch.get("smtp_host_env", "SMTP_HOST"), smtp_port_env=ch.get("smtp_port_env", "SMTP_PORT"), recipients=ch.get("recipients", [])))
        return channels

    def evaluate(self, results: dict[str, Any]) -> list[Alert]:
        if not self.enabled:
            return []
        alerts: list[Alert] = []

        if "data_drift" in results and results["data_drift"].get("is_drifted"):
            share = results["data_drift"].get("share_drifted_features", 0)
            a = self._create_alert("dataset_drift", "critical" if share > 0.5 else "warning",
                                   "Dataset Drift Detected", f"{share:.0%} of features drifted: {results['data_drift'].get('drifted_features', [])}", results["data_drift"])
            if a:
                alerts.append(a)

        if "model_performance" in results and results["model_performance"].get("is_degraded"):
            a = self._create_alert("performance_degradation", "critical", "Model Performance Degradation",
                                   f"Degraded: {results['model_performance'].get('degraded_metrics', [])}", results["model_performance"])
            if a:
                alerts.append(a)

        if "data_quality" in results and not results["data_quality"].get("is_healthy"):
            crit = [i for i in results["data_quality"].get("issues", []) if i.get("severity") == "critical"]
            if crit:
                a = self._create_alert("data_quality_critical", "critical", "Critical Data Quality Issues", f"{len(crit)} critical issues", {"issues": crit})
                if a:
                    alerts.append(a)

        if "target_drift" in results and results["target_drift"].get("target_drifted"):
            a = self._create_alert("target_drift", "critical", "Target Distribution Drift",
                                   f"Rate: {results['target_drift'].get('target_rate_reference', 0):.3f} -> {results['target_drift'].get('target_rate_current', 0):.3f}", results["target_drift"])
            if a:
                alerts.append(a)

        if alerts:
            self._dispatch(alerts)
        return alerts

    def _create_alert(self, rule_name, severity, title, description, details=None) -> Alert | None:
        aid = hashlib.md5(f"{rule_name}:{title}".encode()).hexdigest()[:12]
        cooldown = self.severity_config.get(severity, {}).get("cooldown_minutes", 60)
        if time.time() - self._history.get(aid, 0) < cooldown * 60:
            return None
        self._history[aid] = time.time()
        return Alert(id=aid, rule_name=rule_name, severity=severity, title=title, description=description, details=details or {})

    def _dispatch(self, alerts: list[Alert]):
        for alert in alerts:
            for ch in self.channels:
                try:
                    ch.send(alert)
                    logger.info(f"Alert dispatched: [{alert.severity}] {alert.title} via {ch.__class__.__name__}")
                except Exception as e:
                    logger.error(f"Dispatch failed via {ch.__class__.__name__}: {e}")
