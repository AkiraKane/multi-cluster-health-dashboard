"""Tests for cluster_monitor module."""

from __future__ import annotations

import json
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from src.cluster_monitor import (
    ClusterHealth,
    HealthStatus,
    NodeInfo,
    PodInfo,
    calculate_overall_status,
    compare_clusters,
    detect_resource_warnings,
    detect_restart_anomalies,
    get_cluster_contexts,
    get_namespaces,
    get_nodes,
    get_pods,
    monitor_cluster,
    run_kubectl,
)


# --- Fixtures ---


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
    node: str = "node1",
) -> PodInfo:
    return PodInfo(
        name=name,
        namespace=namespace,
        phase=phase,
        ready=ready,
        restarts=restarts,
        node=node,
    )


def make_health(
    cluster_name: str = "test-cluster",
    context: str = "test-ctx",
    nodes: list[NodeInfo] | None = None,
    pods: list[PodInfo] | None = None,
    status: HealthStatus = HealthStatus.HEALTHY,
) -> ClusterHealth:
    nodes = nodes or [make_node("node1")]
    pods = pods or [make_pod("pod1")]
    return ClusterHealth(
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
    )


SAMPLE_NODE_JSON = json.dumps({
    "items": [
        {
            "metadata": {"name": "worker-1"},
            "status": {
                "conditions": [{"type": "Ready", "status": "True"}],
                "capacity": {"cpu": "4", "memory": "16Gi"},
                "allocatable": {"cpu": "3800m", "memory": "15Gi"},
                "nodeInfo": {"kubeletVersion": "v1.28.0"},
            },
        },
        {
            "metadata": {"name": "worker-2"},
            "status": {
                "conditions": [{"type": "Ready", "status": "False"}],
                "capacity": {"cpu": "4", "memory": "16Gi"},
                "allocatable": {"cpu": "3800m", "memory": "15Gi"},
                "nodeInfo": {"kubeletVersion": "v1.28.0"},
            },
        },
    ]
})

SAMPLE_POD_JSON = json.dumps({
    "items": [
        {
            "metadata": {"name": "nginx-abc", "namespace": "default"},
            "spec": {"nodeName": "worker-1"},
            "status": {
                "phase": "Running",
                "containerStatuses": [{"ready": True, "restartCount": 0}],
            },
        },
        {
            "metadata": {"name": "crash-pod", "namespace": "kube-system"},
            "spec": {"nodeName": "worker-2"},
            "status": {
                "phase": "Running",
                "containerStatuses": [{"ready": False, "restartCount": 15}],
            },
        },
    ]
})


# --- run_kubectl ---


class TestRunKubectl:
    @patch("src.cluster_monitor.subprocess.run")
    def test_success(self, mock_run: MagicMock) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="output\n", stderr=""
        )
        result = run_kubectl(["get", "nodes"])
        assert result == "output"
        mock_run.assert_called_once()

    @patch("src.cluster_monitor.subprocess.run")
    def test_with_context(self, mock_run: MagicMock) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="ok", stderr=""
        )
        run_kubectl(["get", "pods"], context="my-ctx")
        call_args = mock_run.call_args
        assert call_args[0][0] == ["kubectl", "--context", "my-ctx", "get", "pods"]

    @patch("src.cluster_monitor.subprocess.run")
    def test_failure_raises(self, mock_run: MagicMock) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=1, stdout="", stderr="error"
        )
        with pytest.raises(subprocess.CalledProcessError):
            run_kubectl(["bad", "cmd"])


# --- get_cluster_contexts ---


class TestGetClusterContexts:
    @patch("src.cluster_monitor.run_kubectl")
    def test_returns_contexts(self, mock_kubectl: MagicMock) -> None:
        mock_kubectl.return_value = "ctx1\nctx2\nctx3"
        result = get_cluster_contexts()
        assert result == ["ctx1", "ctx2", "ctx3"]

    @patch("src.cluster_monitor.run_kubectl")
    def test_returns_empty_on_error(self, mock_kubectl: MagicMock) -> None:
        mock_kubectl.side_effect = FileNotFoundError
        result = get_cluster_contexts()
        assert result == []


# --- get_nodes ---


class TestGetNodes:
    @patch("src.cluster_monitor.run_kubectl")
    def test_parses_nodes(self, mock_kubectl: MagicMock) -> None:
        mock_kubectl.return_value = SAMPLE_NODE_JSON
        nodes = get_nodes("ctx")
        assert len(nodes) == 2
        assert nodes[0].name == "worker-1"
        assert nodes[0].ready is True
        assert nodes[0].kubelet_version == "v1.28.0"
        assert nodes[1].name == "worker-2"
        assert nodes[1].ready is False

    @patch("src.cluster_monitor.run_kubectl")
    def test_returns_empty_on_error(self, mock_kubectl: MagicMock) -> None:
        mock_kubectl.side_effect = subprocess.CalledProcessError(1, "kubectl")
        result = get_nodes("ctx")
        assert result == []


# --- get_pods ---


class TestGetPods:
    @patch("src.cluster_monitor.run_kubectl")
    def test_parses_pods(self, mock_kubectl: MagicMock) -> None:
        mock_kubectl.return_value = SAMPLE_POD_JSON
        pods = get_pods("ctx")
        assert len(pods) == 2
        assert pods[0].name == "nginx-abc"
        assert pods[0].phase == "Running"
        assert pods[0].ready is True
        assert pods[1].name == "crash-pod"
        assert pods[1].restarts == 15
        assert pods[1].ready is False

    @patch("src.cluster_monitor.run_kubectl")
    def test_returns_empty_on_error(self, mock_kubectl: MagicMock) -> None:
        mock_kubectl.side_effect = FileNotFoundError
        result = get_pods("ctx")
        assert result == []


# --- get_namespaces ---


class TestGetNamespaces:
    @patch("src.cluster_monitor.run_kubectl")
    def test_parses_namespaces(self, mock_kubectl: MagicMock) -> None:
        mock_kubectl.return_value = "default kube-system monitoring"
        result = get_namespaces("ctx")
        assert result == ["default", "kube-system", "monitoring"]

    @patch("src.cluster_monitor.run_kubectl")
    def test_returns_empty_on_error(self, mock_kubectl: MagicMock) -> None:
        mock_kubectl.side_effect = FileNotFoundError
        result = get_namespaces("ctx")
        assert result == []


# --- detect_restart_anomalies ---


class TestDetectRestartAnomalies:
    def test_detects_high_restarts(self) -> None:
        pods = [
            make_pod("pod-ok", restarts=1),
            make_pod("pod-bad", namespace="ns1", restarts=10),
            make_pod("pod-critical", namespace="ns2", restarts=25),
        ]
        anomalies = detect_restart_anomalies(pods, threshold=5)
        assert len(anomalies) == 2
        assert anomalies[0]["pod"] == "pod-bad"
        assert anomalies[0]["severity"] == "warning"
        assert anomalies[1]["pod"] == "pod-critical"
        assert anomalies[1]["severity"] == "critical"

    def test_no_anomalies(self) -> None:
        pods = [make_pod("pod1", restarts=1), make_pod("pod2", restarts=3)]
        anomalies = detect_restart_anomalies(pods, threshold=5)
        assert anomalies == []

    def test_custom_threshold(self) -> None:
        pods = [make_pod("pod1", restarts=3)]
        assert detect_restart_anomalies(pods, threshold=3) != []
        assert detect_restart_anomalies(pods, threshold=4) == []


# --- detect_resource_warnings ---


class TestDetectResourceWarnings:
    def test_all_healthy(self) -> None:
        nodes = [make_node("n1"), make_node("n2")]
        warnings = detect_resource_warnings(nodes)
        assert warnings == []

    def test_not_ready_nodes(self) -> None:
        nodes = [make_node("n1", ready=True), make_node("n2", ready=False)]
        warnings = detect_resource_warnings(nodes)
        assert len(warnings) == 1
        assert "n2" in warnings[0]

    def test_majority_not_ready(self) -> None:
        nodes = [make_node("n1", ready=False), make_node("n2", ready=False), make_node("n3", ready=True)]
        warnings = detect_resource_warnings(nodes)
        assert any("50%" in w for w in warnings)

    def test_empty_nodes(self) -> None:
        warnings = detect_resource_warnings([])
        assert warnings == []


# --- calculate_overall_status ---


class TestCalculateOverallStatus:
    def test_healthy(self) -> None:
        nodes = [make_node("n1")]
        pods = [make_pod("p1")]
        status = calculate_overall_status(nodes, pods, [])
        assert status == HealthStatus.HEALTHY

    def test_degraded_with_failed_pods(self) -> None:
        nodes = [make_node("n1")]
        pods = [make_pod("p1", phase="Failed")]
        status = calculate_overall_status(nodes, pods, [])
        assert status == HealthStatus.DEGRADED

    def test_degraded_with_restart_anomalies(self) -> None:
        nodes = [make_node("n1")]
        pods = [make_pod("p1")]
        anomalies = [{"pod": "p1", "namespace": "default", "restarts": 10, "node": "n1", "severity": "warning"}]
        status = calculate_overall_status(nodes, pods, anomalies)
        assert status == HealthStatus.DEGRADED

    def test_unhealthy_majority_not_ready(self) -> None:
        nodes = [make_node("n1", ready=False), make_node("n2", ready=False), make_node("n3", ready=True)]
        pods = [make_pod("p1")]
        status = calculate_overall_status(nodes, pods, [])
        assert status == HealthStatus.UNHEALTHY

    def test_unhealthy_critical_restart(self) -> None:
        nodes = [make_node("n1")]
        pods = [make_pod("p1")]
        anomalies = [{"pod": "p1", "namespace": "default", "restarts": 25, "node": "n1", "severity": "critical"}]
        status = calculate_overall_status(nodes, pods, anomalies)
        assert status == HealthStatus.UNHEALTHY

    def test_unknown_no_nodes(self) -> None:
        status = calculate_overall_status([], [], [])
        assert status == HealthStatus.UNKNOWN


# --- compare_clusters ---


class TestCompareClusters:
    def test_needs_two_clusters(self) -> None:
        result = compare_clusters([make_health()])
        assert "error" in result
        assert result["drift_detected"] is False

    def test_no_drift_identical(self) -> None:
        h1 = make_health("c1", "ctx1")
        h2 = make_health("c2", "ctx2")
        result = compare_clusters([h1, h2])
        assert result["drift_detected"] is False
        assert result["clusters_compared"] == 2

    def test_drift_different_status(self) -> None:
        h1 = make_health("c1", "ctx1", status=HealthStatus.HEALTHY)
        h2 = make_health("c2", "ctx2", status=HealthStatus.DEGRADED)
        result = compare_clusters([h1, h2])
        assert result["drift_detected"] is True

    def test_drift_different_node_counts(self) -> None:
        h1 = make_health("c1", "ctx1", nodes=[make_node("n1"), make_node("n2"), make_node("n3")])
        h2 = make_health("c2", "ctx2", nodes=[make_node("n1")])
        result = compare_clusters([h1, h2])
        assert result["drift_detected"] is True
        assert result["node_count_variance"] == 2

    def test_drift_different_versions(self) -> None:
        h1 = make_health("c1", "ctx1", nodes=[make_node("n1", kubelet_version="v1.28.0")])
        h2 = make_health("c2", "ctx2", nodes=[make_node("n1", kubelet_version="v1.30.0")])
        result = compare_clusters([h1, h2])
        assert result["drift_detected"] is True
        assert result["version_drift"] is True

    def test_no_version_drift_within_threshold(self) -> None:
        """Minor version diff of 1 should not trigger version drift."""
        h1 = make_health("c1", "ctx1", nodes=[make_node("n1", kubelet_version="v1.28.0")])
        h2 = make_health("c2", "ctx2", nodes=[make_node("n1", kubelet_version="v1.29.0")])
        result = compare_clusters([h1, h2])
        assert result["version_drift"] is False

    def test_drift_missing_namespaces(self) -> None:
        h1 = make_health("c1", "ctx1")
        h1.namespaces = ["default", "kube-system", "monitoring"]
        h2 = make_health("c2", "ctx2")
        h2.namespaces = ["default", "kube-system"]
        result = compare_clusters([h1, h2])
        assert result["drift_detected"] is True
        assert "monitoring" in result["missing_namespaces"]["c2"]


# --- ClusterHealth.to_dict ---


class TestClusterHealthToDict:
    def test_serialization(self) -> None:
        health = make_health()
        d = health.to_dict()
        assert d["cluster_name"] == "test-cluster"
        assert d["status"] == "healthy"
        assert d["total_nodes"] == 1
        assert isinstance(d["nodes"], list)
        assert len(d["nodes"]) == 1


# --- monitor_cluster (integration-style with mocks) ---


class TestMonitorCluster:
    @patch("src.cluster_monitor.get_namespaces")
    @patch("src.cluster_monitor.get_pods")
    @patch("src.cluster_monitor.get_nodes")
    def test_full_monitor(self, mock_nodes: MagicMock, mock_pods: MagicMock, mock_ns: MagicMock) -> None:
        mock_nodes.return_value = [make_node("n1"), make_node("n2", ready=False)]
        mock_pods.return_value = [
            make_pod("p1"),
            make_pod("p2", phase="Failed", ready=False),
            make_pod("p3", restarts=10),
        ]
        mock_ns.return_value = ["default", "kube-system"]

        health = monitor_cluster("test-ctx", cluster_name="test")
        assert health.cluster_name == "test"
        assert health.total_nodes == 2
        assert health.ready_nodes == 1
        assert health.total_pods == 3
        assert health.failed_pods == 1
        assert len(health.restart_anomalies) == 1
        assert health.status in (HealthStatus.DEGRADED, HealthStatus.UNHEALTHY)

    @patch("src.cluster_monitor.get_namespaces")
    @patch("src.cluster_monitor.get_pods")
    @patch("src.cluster_monitor.get_nodes")
    def test_error_handling(self, mock_nodes: MagicMock, mock_pods: MagicMock, mock_ns: MagicMock) -> None:
        mock_nodes.side_effect = Exception("kubeconfig not found")
        health = monitor_cluster("bad-ctx")
        assert health.status == HealthStatus.UNKNOWN
        assert health.error is not None
