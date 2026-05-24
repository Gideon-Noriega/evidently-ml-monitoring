"""Alert notification channels: Slack, Email, PagerDuty."""
from __future__ import annotations
import json
import logging
import os
import smtplib
from abc import ABC, abstractmethod
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import TYPE_CHECKING
import httpx

if TYPE_CHECKING:
    from src.alerting.engine import Alert

logger = logging.getLogger(__name__)


class AlertChannel(ABC):
    @abstractmethod
    def send(self, alert: "Alert") -> bool: ...


class SlackChannel(AlertChannel):
    COLORS = {"info": "#36a64f", "warning": "#ff9900", "critical": "#ff0000"}

    def __init__(self, webhook_env="SLACK_WEBHOOK_URL", channel="#ml-monitoring"):
        self.webhook_url = os.getenv(webhook_env, "")
        self.channel = channel

    def send(self, alert: "Alert") -> bool:
        if not self.webhook_url:
            logger.warning("Slack webhook not configured")
            return False
        payload = {"channel": self.channel, "attachments": [{"color": self.COLORS.get(alert.severity, "#808080"),
                   "title": f"[{alert.severity.upper()}] {alert.title}", "text": alert.description,
                   "fields": [{"title": "Rule", "value": alert.rule_name, "short": True}, {"title": "Severity", "value": alert.severity, "short": True}],
                   "footer": "ML Monitoring - Credit Scoring"}]}
        try:
            r = httpx.post(self.webhook_url, json=payload, timeout=10)
            r.raise_for_status()
            return True
        except Exception as e:
            logger.error(f"Slack failed: {e}")
            return False


class EmailChannel(AlertChannel):
    def __init__(self, smtp_host_env="SMTP_HOST", smtp_port_env="SMTP_PORT", recipients=None):
        self.smtp_host = os.getenv(smtp_host_env, "localhost")
        self.smtp_port = int(os.getenv(smtp_port_env, "587"))
        self.smtp_user = os.getenv("SMTP_USER", "")
        self.smtp_password = os.getenv("SMTP_PASSWORD", "")
        self.recipients = recipients or []

    def send(self, alert: "Alert") -> bool:
        if not self.recipients:
            return False
        subject = f"[ML Monitor - {alert.severity.upper()}] {alert.title}"
        colors = {"info": "green", "warning": "orange", "critical": "red"}
        body = f"<html><body><h2 style=\"color:{colors.get(alert.severity, 'gray')}\">[{alert.severity.upper()}] {alert.title}</h2><p>{alert.description}</p><pre>{json.dumps(alert.details, indent=2, default=str)[:2000]}</pre></body></html>"
        msg = MIMEMultipart()
        msg["Subject"] = subject
        msg["From"] = self.smtp_user or "ml-monitor@localhost"
        msg["To"] = ", ".join(self.recipients)
        msg.attach(MIMEText(body, "html"))
        try:
            with smtplib.SMTP(self.smtp_host, self.smtp_port) as s:
                if self.smtp_user:
                    s.starttls()
                    s.login(self.smtp_user, self.smtp_password)
                s.sendmail(msg["From"], self.recipients, msg.as_string())
            return True
        except Exception as e:
            logger.error(f"Email failed: {e}")
            return False


class PagerDutyChannel(AlertChannel):
    def __init__(self, routing_key_env="PAGERDUTY_ROUTING_KEY"):
        self.routing_key = os.getenv(routing_key_env, "")

    def send(self, alert: "Alert") -> bool:
        if not self.routing_key or alert.severity != "critical":
            return False
        payload = {"routing_key": self.routing_key, "event_action": "trigger",
                   "payload": {"summary": f"{alert.title}: {alert.description}", "severity": "critical",
                               "source": "ml-monitoring-credit-scoring", "component": alert.rule_name}}
        try:
            r = httpx.post("https://events.pagerduty.com/v2/enqueue", json=payload, timeout=10)
            r.raise_for_status()
            return True
        except Exception as e:
            logger.error(f"PagerDuty failed: {e}")
            return False
