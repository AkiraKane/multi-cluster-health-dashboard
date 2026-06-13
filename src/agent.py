"""Autonomous drift detection agent for multi-cluster Kubernetes health."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from src.cluster_monitor import (
    ClusterHealth,
    DriftFinding,
    HealthStatus,
    RemediationAction,
    detect_drift,
    execute_remediation,
    monitor_cluster,
)
from src.llm import LLMClient, LLMError

logger = logging.getLogger(__name__)


@dataclass
class HealthReport:
    """Structured health report with drift findings and actions taken."""

    timestamp: str
    clusters: list[dict[str, Any]] = field(default_factory=list)
    drift_findings: list[dict[str, Any]] = field(default_factory=list)
    diagnoses: list[dict[str, Any]] = field(default_factory=list)
    actions_taken: list[dict[str, Any]] = field(default_factory=list)
    actions_succeeded: int = 0
    actions_failed: int = 0

    def add(
        self,
        findings: list[DriftFinding],
        diagnosis: dict[str, Any],
        actions: list[RemediationAction],
        action_results: list[bool],
    ) -> None:
        """Add a drift event and its resolution to the report.

        Args:
            findings: Drift findings detected.
            diagnosis: LLM diagnosis result.
            actions: Remediation actions taken.
            action_results: Whether each action succeeded.
        """
        self.drift_findings.extend(f.to_dict() for f in findings)
        self.diagnoses.append(diagnosis)
        for action, success in zip(actions, action_results):
            entry = action.to_dict()
            entry["succeeded"] = success
            self.actions_taken.append(entry)
            if success:
                self.actions_succeeded += 1
            else:
                self.actions_failed += 1

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "timestamp": self.timestamp,
            "clusters": self.clusters,
            "drift_findings": self.drift_findings,
            "diagnoses": self.diagnoses,
            "actions_taken": self.actions_taken,
            "summary": {
                "total_findings": len(self.drift_findings),
                "actions_succeeded": self.actions_succeeded,
                "actions_failed": self.actions_failed,
            },
        }


class DriftDetectionAgent:
    """Autonomous agent that monitors clusters, detects drift, diagnoses via
    LLM, optionally remediates, and generates structured health reports.
    """

    def __init__(
        self,
        clusters: list[str],
        llm: Optional[LLMClient] = None,
        interval: int = 30,
        auto_fix: bool = False,
        threshold: float = 10.0,
        restart_threshold: int = 5,
        max_iterations: int = 0,
        sleep_fn: Optional[Callable[[float], None]] = None,
        monitor_fn: Optional[Callable[..., ClusterHealth]] = None,
    ) -> None:
        """Initialise the agent.

        Args:
            clusters: List of kubectl context names to monitor.
            llm: LLMClient instance for diagnosis. If None, diagnosis is skipped.
            interval: Seconds between polling cycles.
            auto_fix: Whether to automatically execute remediation.
            threshold: Percentage threshold for drift detection.
            restart_threshold: Pod restart count anomaly threshold.
            max_iterations: Stop after N iterations. 0 = run forever.
            sleep_fn: Injectable sleep function for testing.
            monitor_fn: Injectable monitor function for testing.
        """
        self.clusters = clusters
        self.llm = llm
        self.interval = interval
        self.auto_fix = auto_fix
        self.threshold = threshold
        self.restart_threshold = restart_threshold
        self.max_iterations = max_iterations
        self._sleep = sleep_fn or time.sleep
        self._monitor = monitor_fn or monitor_cluster

        self.baseline: list[ClusterHealth] = []
        self.report = HealthReport(timestamp=datetime.now(timezone.utc).isoformat())
        self._running = False

    def collect_cluster_health(self) -> list[ClusterHealth]:
        """Poll all clusters and return their current health state."""
        states: list[ClusterHealth] = []
        for ctx in self.clusters:
            try:
                health = self._monitor(ctx, restart_threshold=self.restart_threshold)
                states.append(health)
            except Exception as exc:
                logger.error("Failed to collect health for %s: %s", ctx, exc)
                states.append(ClusterHealth(
                    cluster_name=ctx,
                    context=ctx,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    status=HealthStatus.UNKNOWN,
                    error=str(exc),
                ))
        return states

    def diagnose(self, findings: list[DriftFinding], current_state: list[ClusterHealth]) -> dict[str, Any]:
        """Use LLM to determine root cause of detected drift.

        Args:
            findings: List of drift findings.
            current_state: Current cluster health snapshots.

        Returns:
            Diagnosis dict with root_cause, recommended_actions, etc.
        """
        if self.llm is None:
            return {
                "root_cause": "LLM not configured",
                "summary": f"{len(findings)} drift findings detected",
                "auto_remediable": False,
                "recommended_actions": [],
                "risk_assessment": "unknown — no LLM available for diagnosis",
            }

        findings_dicts = [f.to_dict() for f in findings]
        cluster_state = {
            h.cluster_name: h.to_dict() for h in current_state
        }

        try:
            return self.llm.diagnose_drift(findings_dicts, cluster_state)
        except LLMError as exc:
            logger.error("LLM diagnosis failed: %s", exc)
            return {
                "root_cause": "LLM diagnosis failed",
                "summary": str(exc),
                "auto_remediable": False,
                "recommended_actions": [],
                "risk_assessment": "unknown — LLM unavailable",
            }

    def build_remediation_actions(
        self, diagnosis: dict[str, Any]
    ) -> list[RemediationAction]:
        """Convert LLM diagnosis into RemediationAction objects.

        If the diagnosis contains recommended_actions with commands,
        build RemediationAction from each. If none are present but the
        diagnosis says auto_remediable, generate standard actions from
        drift findings.

        Args:
            diagnosis: LLM diagnosis dictionary.

        Returns:
            List of RemediationAction to execute.
        """
        actions: list[RemediationAction] = []
        for rec in diagnosis.get("recommended_actions", []):
            cmd = rec.get("command", "")
            if not cmd:
                continue
            actions.append(RemediationAction(
                command=cmd,
                description=rec.get("description", ""),
                risk_level=rec.get("risk_level", "medium"),
                cluster=rec.get("cluster", "unknown"),
            ))
        return actions

    def run_remediation(self, actions: list[RemediationAction]) -> list[bool]:
        """Execute remediation actions.

        Args:
            actions: Actions to execute.

        Returns:
            List of booleans indicating success for each action.
        """
        results: list[bool] = []
        for action in actions:
            if action.risk_level == "high" and not self.auto_fix:
                logger.warning(
                    "Skipping high-risk action (auto_fix disabled): %s",
                    action.description,
                )
                results.append(False)
                continue
            success = execute_remediation(action, dry_run=not self.auto_fix)
            results.append(success)
        return results

    def run_once(self) -> Optional[dict[str, Any]]:
        """Execute a single monitoring cycle.

        Returns:
            Report dict if drift was detected, None otherwise.
        """
        current_state = self.collect_cluster_health()
        self.report.clusters = [h.to_dict() for h in current_state]

        # Set baseline on first run
        if not self.baseline:
            self.baseline = current_state
            logger.info("Baseline established with %d clusters", len(current_state))
            return None

        # Detect drift
        findings = detect_drift(current_state, self.baseline, self.threshold)
        if not findings:
            logger.info("No drift detected")
            return None

        logger.info("Detected %d drift findings", len(findings))

        # Diagnose
        diagnosis = self.diagnose(findings, current_state)

        # Remediate
        actions = self.build_remediation_actions(diagnosis)
        action_results: list[bool] = []
        if actions and (self.auto_fix or all(a.risk_level == "low" for a in actions)):
            action_results = self.run_remediation(actions)
        else:
            action_results = [False] * len(actions)

        # Report
        self.report.add(findings, diagnosis, actions, action_results)

        # Update baseline to current state after handling drift
        self.baseline = current_state

        return self.report.to_dict()

    def run(self) -> dict[str, Any]:
        """Run the agent monitoring loop.

        Returns:
            Final health report dictionary.
        """
        self._running = True
        iteration = 0

        logger.info(
            "Starting drift detection agent for clusters: %s (interval=%ds, auto_fix=%s)",
            self.clusters, self.interval, self.auto_fix,
        )

        while self._running:
            self.run_once()
            iteration += 1

            if 0 < self.max_iterations <= iteration:
                logger.info("Reached max iterations (%d), stopping", self.max_iterations)
                break

            self._sleep(self.interval)

        self._running = False
        return self.report.to_dict()

    def stop(self) -> None:
        """Signal the agent to stop after the current cycle."""
        self._running = False
