"""Tests for the drift detection agent module."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from src.agent import DriftDetectionAgent, HealthReport
from src.cluster_monitor import (
    ClusterHealth,
    DriftFinding,
    HealthStatus,
    NodeInfo,
    PodInfo,
    RemediationAction,
    detect_drift,
    execute_remediation,
)


# --- Helpers ---


def make_node(name: str, ready: bool = True, kubelet_version: str = "v1.28.0") -> NodeInfo:
    return NodeInfo(
        name=name,
        status=HealthStatus.HEALTHY if ready else HealthStatus.UNHEALTHY,
        ready=ready,
        cpu_capacity="4",
        memory_capacity="8Gi",
        kubelet_version=kubelet_version,
    )


def make_pod(
    name: str,
    namespace: str = "default",
    phase: str = "Running",
    ready: bool = True,
    restarts: int = 0,
) -> PodInfo:
    return PodInfo(name=name, namespace=namespace, phase=phase, ready=ready, restarts=restarts, node="node1")


def make_health(
    cluster_name: str = "c1",
    context: str = "ctx1",
    nodes: list[NodeInfo] | None = None,
    pods: list[PodInfo] | None = None,
    status: HealthStatus = HealthStatus.HEALTHY,
    namespaces: list[str] | None = None,
) -> ClusterHealth:
    nodes = nodes or [make_node("node1")]
    pods = pods or [make_pod("pod1")]
    h = ClusterHealth(
        cluster_name=cluster_name,
        context=context,
        timestamp="2025-01-01T00:00:00+00:00",
        status=status,
        nodes=nodes,
        pods=pods,
        total_nodes=len(nodes),
        ready_nodes=sum(1 for n in nodes if n.ready),
        total_pods=len(pods),
        running_pods=sum(1 for p in pods if p.phase == "Running"),
        failed_pods=sum(1 for p in pods if p.phase == "Failed"),
        pending_pods=sum(1 for p in pods if p.phase == "Pending"),
        namespaces=namespaces or ["default", "kube-system"],
    )
    return h


# --- DriftFinding tests ---


class TestDriftFinding:
    def test_to_dict(self) -> None:
        f = DriftFinding(
            cluster="c1", resource="nodes", expected="3", actual="5",
            severity="warning", category="node_count",
        )
        d = f.to_dict()
        assert d["cluster"] == "c1"
        assert d["resource"] == "nodes"
        assert d["severity"] == "warning"
        assert d["category"] == "node_count"


# --- RemediationAction tests ---


class TestRemediationAction:
    def test_to_dict(self) -> None:
        a = RemediationAction(
            command="kubectl cordon node1",
            description="Cordon bad node",
            risk_level="medium",
            cluster="c1",
        )
        d = a.to_dict()
        assert d["command"] == "kubectl cordon node1"
        assert d["risk_level"] == "medium"


# --- detect_drift with percentage thresholds ---


class TestDetectDrift:
    def test_no_drift_within_threshold(self) -> None:
        """Node counts within 10% threshold should not be flagged."""
        # 3 nodes baseline, 3 nodes current — no drift
        baseline = [make_health("c1", nodes=[make_node(f"n{i}") for i in range(3)])]
        current = [make_health("c1", nodes=[make_node(f"n{i}") for i in range(3)])]
        findings = detect_drift(current, baseline, threshold_pct=10.0)
        assert findings == []

    def test_node_count_drift_over_threshold(self) -> None:
        """3 baseline vs 5 current is 40% diff — should flag."""
        baseline = [make_health("c1", nodes=[make_node(f"n{i}") for i in range(3)])]
        current = [make_health("c1", nodes=[make_node(f"n{i}") for i in range(5)])]
        findings = detect_drift(current, baseline, threshold_pct=10.0)
        node_findings = [f for f in findings if f.category == "node_count"]
        assert len(node_findings) == 1
        assert node_findings[0].expected == "3"
        assert node_findings[0].actual == "5"

    def test_node_count_drift_within_threshold_no_flag(self) -> None:
        """3 baseline vs 3 current (0% diff) — no node_count drift."""
        baseline = [make_health("c1", nodes=[make_node(f"n{i}") for i in range(3)])]
        current = [make_health("c1", nodes=[make_node(f"n{i}") for i in range(3)])]
        findings = detect_drift(current, baseline, threshold_pct=10.0)
        assert not any(f.category == "node_count" for f in findings)

    def test_version_drift_detected(self) -> None:
        """Minor version gap > 1 should be flagged."""
        baseline = [make_health("c1", nodes=[make_node("n1", kubelet_version="v1.28.0")])]
        current = [make_health("c1", nodes=[make_node("n1", kubelet_version="v1.30.0")])]
        findings = detect_drift(current, baseline)
        version_findings = [f for f in findings if f.category == "version"]
        assert len(version_findings) == 1

    def test_version_drift_same_minor_no_flag(self) -> None:
        """Same minor version (patch difference) should not flag."""
        baseline = [make_health("c1", nodes=[make_node("n1", kubelet_version="v1.28.0")])]
        current = [make_health("c1", nodes=[make_node("n1", kubelet_version="v1.28.5")])]
        findings = detect_drift(current, baseline)
        assert not any(f.category == "version" for f in findings)

    def test_pod_failure_drift(self) -> None:
        """Increase in failed pods should be flagged."""
        baseline = [make_health("c1", pods=[make_pod("p1", phase="Running")])]
        current = [make_health("c1", pods=[make_pod("p1", phase="Failed", ready=False)])]
        findings = detect_drift(current, baseline)
        pod_findings = [f for f in findings if f.category == "pod_status"]
        assert len(pod_findings) == 1

    def test_namespace_drift(self) -> None:
        """Missing namespace in current should be flagged."""
        baseline = [make_health("c1", namespaces=["default", "kube-system", "monitoring"])]
        current = [make_health("c1", namespaces=["default", "kube-system"])]
        findings = detect_drift(current, baseline)
        ns_findings = [f for f in findings if f.category == "namespace"]
        assert len(ns_findings) == 1
        assert "monitoring" in ns_findings[0].expected

    def test_new_cluster_in_current(self) -> None:
        """A cluster in current but not baseline should be flagged as info."""
        baseline = [make_health("c1")]
        current = [make_health("c1"), make_health("c2")]
        findings = detect_drift(current, baseline)
        new_cluster = [f for f in findings if f.category == "cluster"]
        assert len(new_cluster) == 1
        assert new_cluster[0].cluster == "c2"
        assert new_cluster[0].severity == "info"

    def test_ready_node_ratio_drift(self) -> None:
        """Large drop in ready node ratio should be flagged."""
        baseline = [make_health("c1", nodes=[make_node("n1"), make_node("n2"), make_node("n3")])]
        current = [make_health("c1", nodes=[make_node("n1"), make_node("n2", ready=False), make_node("n3", ready=False)])]
        findings = detect_drift(current, baseline, threshold_pct=10.0)
        resource_findings = [f for f in findings if f.category == "resource"]
        assert len(resource_findings) == 1


# --- execute_remediation ---


class TestExecuteRemediation:
    @patch("src.cluster_monitor.subprocess.run")
    def test_success(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=0, stdout="node/cordon", stderr="")
        action = RemediationAction(
            command="kubectl cordon node1",
            description="Cordon node",
            risk_level="medium",
            cluster="c1",
        )
        result = execute_remediation(action)
        assert result is True
        mock_run.assert_called_once()

    @patch("src.cluster_monitor.subprocess.run")
    def test_failure(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="error")
        action = RemediationAction(
            command="kubectl cordon node1",
            description="Cordon node",
            risk_level="medium",
            cluster="c1",
        )
        result = execute_remediation(action)
        assert result is False

    @patch("src.cluster_monitor.subprocess.run")
    def test_dry_run(self, mock_run: MagicMock) -> None:
        action = RemediationAction(
            command="kubectl cordon node1",
            description="Cordon node",
            risk_level="medium",
            cluster="c1",
        )
        result = execute_remediation(action, dry_run=True)
        assert result is True
        mock_run.assert_not_called()


# --- HealthReport ---


class TestHealthReport:
    def test_add_and_to_dict(self) -> None:
        report = HealthReport(timestamp="2025-01-01T00:00:00+00:00")
        findings = [DriftFinding("c1", "nodes", "3", "5", "warning", "node_count")]
        diagnosis = {"root_cause": "scale-up", "auto_remediable": False, "recommended_actions": []}
        actions = [RemediationAction("kubectl scale", "Scale deployment", "low", "c1")]
        report.add(findings, diagnosis, actions, [True])
        d = report.to_dict()
        assert d["summary"]["total_findings"] == 1
        assert d["summary"]["actions_succeeded"] == 1
        assert d["summary"]["actions_failed"] == 0
        assert len(d["actions_taken"]) == 1
        assert d["actions_taken"][0]["succeeded"] is True


# --- DriftDetectionAgent ---


class TestDriftDetectionAgent:
    def test_baseline_established_on_first_run(self) -> None:
        """First run_once should establish baseline and return None."""
        mock_monitor = MagicMock(return_value=make_health("c1"))
        agent = DriftDetectionAgent(
            clusters=["ctx1"],
            monitor_fn=mock_monitor,
            max_iterations=1,
        )
        result = agent.run_once()
        assert result is None
        assert len(agent.baseline) == 1

    def test_no_drift_returns_none(self) -> None:
        """When baseline matches current, no drift reported."""
        health = make_health("c1")
        mock_monitor = MagicMock(return_value=health)
        agent = DriftDetectionAgent(
            clusters=["ctx1"],
            monitor_fn=mock_monitor,
        )
        # Set baseline manually
        agent.baseline = [health]
        result = agent.run_once()
        assert result is None

    def test_drift_triggers_report(self) -> None:
        """When current differs from baseline beyond threshold, report is generated."""
        baseline_health = make_health(
            "c1",
            nodes=[make_node(f"n{i}") for i in range(3)],
            pods=[make_pod("p1")],
        )
        drift_health = make_health(
            "c1",
            nodes=[make_node(f"n{i}") for i in range(6)],
            pods=[make_pod("p1")],
        )
        mock_monitor = MagicMock(return_value=drift_health)
        agent = DriftDetectionAgent(
            clusters=["ctx1"],
            monitor_fn=mock_monitor,
            threshold=10.0,
        )
        agent.baseline = [baseline_health]
        result = agent.run_once()
        assert result is not None
        assert result["summary"]["total_findings"] > 0

    def test_agent_run_stops_after_max_iterations(self) -> None:
        """Agent should stop after max_iterations."""
        health = make_health("c1")
        mock_monitor = MagicMock(return_value=health)
        sleep_fn = MagicMock()

        agent = DriftDetectionAgent(
            clusters=["ctx1"],
            monitor_fn=mock_monitor,
            sleep_fn=sleep_fn,
            max_iterations=3,
        )
        report = agent.run()
        # Sleep is called between iterations: after iteration 1 and 2,
        # but not after iteration 3 (loop exits before sleep).
        assert sleep_fn.call_count == 2

    def test_agent_stop(self) -> None:
        """stop() should halt the agent loop."""
        health = make_health("c1")
        mock_monitor = MagicMock(return_value=health)

        def side_effect_sleep(seconds: float) -> None:
            agent.stop()

        agent = DriftDetectionAgent(
            clusters=["ctx1"],
            monitor_fn=mock_monitor,
            sleep_fn=side_effect_sleep,
        )
        report = agent.run()
        assert isinstance(report, dict)

    def test_llm_diagnosis_integration(self) -> None:
        """Agent should pass findings to LLM and incorporate diagnosis."""
        baseline_health = make_health(
            "c1",
            nodes=[make_node(f"n{i}") for i in range(3)],
            pods=[make_pod("p1")],
        )
        drift_health = make_health(
            "c1",
            nodes=[make_node(f"n{i}") for i in range(6)],
            pods=[make_pod("p1", phase="Failed", ready=False)],
        )
        mock_monitor = MagicMock(return_value=drift_health)

        mock_llm = MagicMock()
        mock_llm.diagnose_drift.return_value = {
            "root_cause": "Node scale-up detected",
            "summary": "Cluster c1 added 3 nodes",
            "auto_remediable": False,
            "recommended_actions": [],
            "risk_assessment": "low",
        }

        agent = DriftDetectionAgent(
            clusters=["ctx1"],
            llm=mock_llm,
            monitor_fn=mock_monitor,
            threshold=10.0,
        )
        agent.baseline = [baseline_health]
        result = agent.run_once()

        assert result is not None
        mock_llm.diagnose_drift.assert_called_once()
        assert len(result["diagnoses"]) == 1
        assert result["diagnoses"][0]["root_cause"] == "Node scale-up detected"

    def test_remediation_actions_built_from_diagnosis(self) -> None:
        """Agent should build RemediationAction from LLM diagnosis."""
        baseline_health = make_health(
            "c1",
            pods=[make_pod("p1", phase="Running")],
        )
        drift_health = make_health(
            "c1",
            pods=[make_pod("p1", phase="Failed", ready=False)],
        )
        mock_monitor = MagicMock(return_value=drift_health)

        mock_llm = MagicMock()
        mock_llm.diagnose_drift.return_value = {
            "root_cause": "Pod crash loop",
            "summary": "Pod p1 entering crash loop",
            "auto_remediable": True,
            "recommended_actions": [
                {
                    "command": "kubectl delete pod p1 -n default",
                    "description": "Delete crashing pod to trigger restart",
                    "risk_level": "low",
                    "cluster": "c1",
                },
            ],
            "risk_assessment": "medium",
        }

        agent = DriftDetectionAgent(
            clusters=["ctx1"],
            llm=mock_llm,
            monitor_fn=mock_monitor,
            auto_fix=True,
            threshold=10.0,
        )
        agent.baseline = [baseline_health]
        result = agent.run_once()

        assert result is not None
        assert len(result["actions_taken"]) == 1
        assert result["actions_taken"][0]["description"] == "Delete crashing pod to trigger restart"

    def test_no_llm_returns_fallback_diagnosis(self) -> None:
        """Without LLM, agent should still detect drift with fallback diagnosis."""
        baseline_health = make_health(
            "c1",
            nodes=[make_node(f"n{i}") for i in range(3)],
            pods=[make_pod("p1")],
        )
        drift_health = make_health(
            "c1",
            nodes=[make_node(f"n{i}") for i in range(6)],
            pods=[make_pod("p1")],
        )
        mock_monitor = MagicMock(return_value=drift_health)

        agent = DriftDetectionAgent(
            clusters=["ctx1"],
            llm=None,
            monitor_fn=mock_monitor,
            threshold=10.0,
        )
        agent.baseline = [baseline_health]
        result = agent.run_once()

        assert result is not None
        assert result["diagnoses"][0]["root_cause"] == "LLM not configured"
        assert result["diagnoses"][0]["auto_remediable"] is False


# --- compare_clusters with percentage thresholds ---


class TestCompareClustersPercentage:
    def test_small_node_diff_within_threshold(self) -> None:
        """Small percentage difference in nodes should not flag drift."""
        from src.cluster_monitor import compare_clusters
        h1 = make_health("c1", nodes=[make_node(f"n{i}") for i in range(10)])
        h2 = make_health("c2", nodes=[make_node(f"n{i}") for i in range(11)])
        result = compare_clusters([h1, h2], node_threshold_pct=10.0)
        assert result["node_count_drift"] is False

    def test_large_node_diff_over_threshold(self) -> None:
        """Large percentage difference should flag drift."""
        from src.cluster_monitor import compare_clusters
        h1 = make_health("c1", nodes=[make_node(f"n{i}") for i in range(5)])
        h2 = make_health("c2", nodes=[make_node(f"n{i}") for i in range(10)])
        result = compare_clusters([h1, h2], node_threshold_pct=10.0)
        assert result["node_count_drift"] is True

    def test_version_minor_diff_within_threshold(self) -> None:
        """Minor version diff of 1 (28 vs 29) should not flag with threshold=1."""
        from src.cluster_monitor import compare_clusters
        h1 = make_health("c1", nodes=[make_node("n1", kubelet_version="v1.28.0")])
        h2 = make_health("c2", nodes=[make_node("n1", kubelet_version="v1.29.0")])
        result = compare_clusters([h1, h2], version_minor_diff_threshold=1)
        assert result["version_drift"] is False

    def test_version_minor_diff_over_threshold(self) -> None:
        """Minor version diff of 2 (28 vs 30) should flag with threshold=1."""
        from src.cluster_monitor import compare_clusters
        h1 = make_health("c1", nodes=[make_node("n1", kubelet_version="v1.28.0")])
        h2 = make_health("c2", nodes=[make_node("n1", kubelet_version="v1.30.0")])
        result = compare_clusters([h1, h2], version_minor_diff_threshold=1)
        assert result["version_drift"] is True
