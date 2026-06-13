"""Cluster health monitoring for multiple Kubernetes clusters."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


class HealthStatus(Enum):
    """Health status of a cluster component."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


@dataclass
class NodeInfo:
    """Information about a single cluster node."""

    name: str
    status: HealthStatus
    ready: bool
    cpu_capacity: str = ""
    memory_capacity: str = ""
    cpu_allocatable: str = ""
    memory_allocatable: str = ""
    conditions: dict[str, str] = field(default_factory=dict)
    kubelet_version: str = ""


@dataclass
class PodInfo:
    """Information about a single pod."""

    name: str
    namespace: str
    phase: str
    ready: bool
    restarts: int = 0
    node: str = ""


@dataclass
class ClusterHealth:
    """Complete health snapshot of a Kubernetes cluster."""

    cluster_name: str
    context: str
    timestamp: str
    status: HealthStatus
    nodes: list[NodeInfo] = field(default_factory=list)
    pods: list[PodInfo] = field(default_factory=list)
    total_nodes: int = 0
    ready_nodes: int = 0
    total_pods: int = 0
    running_pods: int = 0
    failed_pods: int = 0
    pending_pods: int = 0
    restart_anomalies: list[dict[str, Any]] = field(default_factory=list)
    namespaces: list[str] = field(default_factory=list)
    resource_warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "cluster_name": self.cluster_name,
            "context": self.context,
            "timestamp": self.timestamp,
            "status": self.status.value,
            "total_nodes": self.total_nodes,
            "ready_nodes": self.ready_nodes,
            "total_pods": self.total_pods,
            "running_pods": self.running_pods,
            "failed_pods": self.failed_pods,
            "pending_pods": self.pending_pods,
            "restart_anomalies": self.restart_anomalies,
            "namespaces": self.namespaces,
            "resource_warnings": self.resource_warnings,
            "nodes": [
                {
                    "name": n.name,
                    "status": n.status.value,
                    "ready": n.ready,
                    "kubelet_version": n.kubelet_version,
                }
                for n in self.nodes
            ],
            "error": self.error,
        }


def run_kubectl(args: list[str], context: Optional[str] = None, timeout: int = 30) -> str:
    """Execute a kubectl command and return stdout.

    Args:
        args: kubectl arguments (without the 'kubectl' prefix).
        context: Kubernetes context to use. If None, uses current context.
        timeout: Command timeout in seconds.

    Returns:
        Command stdout as string.

    Raises:
        subprocess.CalledProcessError: If the command fails.
        subprocess.TimeoutExpired: If the command times out.
    """
    cmd = ["kubectl"]
    if context:
        cmd.extend(["--context", context])
    cmd.extend(args)

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode, cmd, output=result.stdout, stderr=result.stderr
        )
    return result.stdout.strip()


def get_cluster_contexts() -> list[str]:
    """Return list of available kubectl contexts.

    Returns:
        List of context names.
    """
    try:
        output = run_kubectl(["config", "get-contexts", "-o", "name"])
        return [ctx.strip() for ctx in output.splitlines() if ctx.strip()]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []


def get_nodes(context: Optional[str] = None) -> list[NodeInfo]:
    """Fetch node information from a cluster.

    Args:
        context: Kubernetes context to query.

    Returns:
        List of NodeInfo objects.
    """
    try:
        output = run_kubectl(
            ["get", "nodes", "-o", "json"], context=context
        )
        data = json.loads(output)
    except (subprocess.CalledProcessError, json.JSONDecodeError, FileNotFoundError):
        return []

    nodes: list[NodeInfo] = []
    for item in data.get("items", []):
        name = item["metadata"]["name"]
        conditions = {}
        ready = False
        for cond in item.get("status", {}).get("conditions", []):
            conditions[cond["type"]] = cond["status"]
            if cond["type"] == "Ready":
                ready = cond["status"] == "True"

        status = HealthStatus.HEALTHY if ready else HealthStatus.UNHEALTHY

        capacity = item.get("status", {}).get("capacity", {})
        allocatable = item.get("status", {}).get("allocatable", {})
        kubelet_version = (
            item.get("status", {}).get("nodeInfo", {}).get("kubeletVersion", "")
        )

        nodes.append(
            NodeInfo(
                name=name,
                status=status,
                ready=ready,
                cpu_capacity=capacity.get("cpu", ""),
                memory_capacity=capacity.get("memory", ""),
                cpu_allocatable=allocatable.get("cpu", ""),
                memory_allocatable=allocatable.get("memory", ""),
                conditions=conditions,
                kubelet_version=kubelet_version,
            )
        )
    return nodes


def get_pods(context: Optional[str] = None, namespace: str = "") -> list[PodInfo]:
    """Fetch pod information from a cluster.

    Args:
        context: Kubernetes context to query.
        namespace: Specific namespace, or empty string for all namespaces.

    Returns:
        List of PodInfo objects.
    """
    cmd = ["get", "pods", "-o", "json"]
    if namespace:
        cmd.extend(["-n", namespace])
    else:
        cmd.append("--all-namespaces")

    try:
        output = run_kubectl(cmd, context=context)
        data = json.loads(output)
    except (subprocess.CalledProcessError, json.JSONDecodeError, FileNotFoundError):
        return []

    pods: list[PodInfo] = []
    for item in data.get("items", []):
        metadata = item.get("metadata", {})
        spec = item.get("spec", {})
        status = item.get("status", {})

        name = metadata.get("name", "")
        ns = metadata.get("namespace", "default")
        phase = status.get("phase", "Unknown")
        node = spec.get("nodeName", "")

        container_statuses = status.get("containerStatuses", [])
        restarts = sum(cs.get("restartCount", 0) for cs in container_statuses)
        ready = all(cs.get("ready", False) for cs in container_statuses) if container_statuses else False

        pods.append(
            PodInfo(
                name=name,
                namespace=ns,
                phase=phase,
                ready=ready,
                restarts=restarts,
                node=node,
            )
        )
    return pods


def get_namespaces(context: Optional[str] = None) -> list[str]:
    """Fetch list of namespaces in a cluster.

    Args:
        context: Kubernetes context to query.

    Returns:
        List of namespace names.
    """
    try:
        output = run_kubectl(
            ["get", "namespaces", "-o", "jsonpath={.items[*].metadata.name}"],
            context=context,
        )
        return output.split()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []


def detect_restart_anomalies(pods: list[PodInfo], threshold: int = 5) -> list[dict[str, Any]]:
    """Detect pods with excessive restart counts.

    Args:
        pods: List of PodInfo objects.
        threshold: Restart count threshold for anomaly detection.

    Returns:
        List of anomaly dictionaries.
    """
    anomalies: list[dict[str, Any]] = []
    for pod in pods:
        if pod.restarts >= threshold:
            anomalies.append(
                {
                    "pod": pod.name,
                    "namespace": pod.namespace,
                    "restarts": pod.restarts,
                    "node": pod.node,
                    "severity": "critical" if pod.restarts >= 20 else "warning",
                }
            )
    return anomalies


def detect_resource_warnings(nodes: list[NodeInfo]) -> list[str]:
    """Detect potential resource issues from node info.

    Args:
        nodes: List of NodeInfo objects.

    Returns:
        List of warning messages.
    """
    warnings: list[str] = []
    not_ready = [n for n in nodes if not n.ready]
    if not_ready:
        names = ", ".join(n.name for n in not_ready)
        warnings.append(f"Nodes not ready: {names}")
    if nodes:
        ready_ratio = sum(1 for n in nodes if n.ready) / len(nodes)
        if ready_ratio < 0.5:
            warnings.append(
                f"Less than 50% of nodes are ready ({sum(1 for n in nodes if n.ready)}/{len(nodes)})"
            )
    return warnings


def calculate_overall_status(
    nodes: list[NodeInfo],
    pods: list[PodInfo],
    restart_anomalies: list[dict[str, Any]],
) -> HealthStatus:
    """Determine the overall health status of a cluster.

    Args:
        nodes: List of NodeInfo objects.
        pods: List of PodInfo objects.
        restart_anomalies: Detected restart anomalies.

    Returns:
        Overall HealthStatus.
    """
    if not nodes:
        return HealthStatus.UNKNOWN

    not_ready_nodes = sum(1 for n in nodes if not n.ready)
    failed_pods = sum(1 for p in pods if p.phase == "Failed")
    critical_restarts = sum(1 for a in restart_anomalies if a["severity"] == "critical")

    if not_ready_nodes > len(nodes) / 2 or failed_pods > 5 or critical_restarts > 0:
        return HealthStatus.UNHEALTHY
    if not_ready_nodes > 0 or failed_pods > 0 or len(restart_anomalies) > 0:
        return HealthStatus.DEGRADED
    return HealthStatus.HEALTHY


def monitor_cluster(
    context: str,
    cluster_name: Optional[str] = None,
    restart_threshold: int = 5,
) -> ClusterHealth:
    """Perform a full health check on a cluster.

    Args:
        context: kubectl context for the cluster.
        cluster_name: Human-readable name for the cluster. Defaults to context name.
        restart_threshold: Restart count threshold for anomaly detection.

    Returns:
        ClusterHealth with the cluster's current state.
    """
    name = cluster_name or context
    timestamp = datetime.now(timezone.utc).isoformat()

    try:
        nodes = get_nodes(context)
        pods = get_pods(context)
        namespaces = get_namespaces(context)
    except Exception as exc:
        return ClusterHealth(
            cluster_name=name,
            context=context,
            timestamp=timestamp,
            status=HealthStatus.UNKNOWN,
            error=str(exc),
        )

    restart_anomalies = detect_restart_anomalies(pods, restart_threshold)
    resource_warnings = detect_resource_warnings(nodes)
    overall_status = calculate_overall_status(nodes, pods, restart_anomalies)

    ready_nodes = sum(1 for n in nodes if n.ready)
    running_pods = sum(1 for p in pods if p.phase == "Running")
    failed_pods = sum(1 for p in pods if p.phase == "Failed")
    pending_pods = sum(1 for p in pods if p.phase == "Pending")

    return ClusterHealth(
        cluster_name=name,
        context=context,
        timestamp=timestamp,
        status=overall_status,
        nodes=nodes,
        pods=pods,
        total_nodes=len(nodes),
        ready_nodes=ready_nodes,
        total_pods=len(pods),
        running_pods=running_pods,
        failed_pods=failed_pods,
        pending_pods=pending_pods,
        restart_anomalies=restart_anomalies,
        namespaces=namespaces,
        resource_warnings=resource_warnings,
    )


def compare_clusters(health_snapshots: list[ClusterHealth]) -> dict[str, Any]:
    """Compare health across multiple clusters to detect drift.

    Args:
        health_snapshots: List of ClusterHealth from different clusters.

    Returns:
        Dictionary containing drift analysis.
    """
    if len(health_snapshots) < 2:
        return {"error": "Need at least 2 clusters to compare", "drift_detected": False}

    # Compare node counts
    node_counts = {h.cluster_name: h.total_nodes for h in health_snapshots}
    max_nodes = max(node_counts.values())
    min_nodes = min(node_counts.values())

    # Compare namespace sets
    namespace_sets = {h.cluster_name: set(h.namespaces) for h in health_snapshots}
    all_namespaces: set[str] = set()
    for ns_set in namespace_sets.values():
        all_namespaces |= ns_set

    missing_namespaces: dict[str, list[str]] = {}
    for cluster_name, ns_set in namespace_sets.items():
        missing = all_namespaces - ns_set
        if missing:
            missing_namespaces[cluster_name] = sorted(missing)

    # Compare kubelet versions
    version_map: dict[str, set[str]] = {}
    for h in health_snapshots:
        for node in h.nodes:
            if node.kubelet_version:
                version_map.setdefault(h.cluster_name, set()).add(node.kubelet_version)

    unique_versions = set()
    for versions in version_map.values():
        unique_versions |= versions

    # Detect status drift
    statuses = {h.cluster_name: h.status.value for h in health_snapshots}
    drift_detected = (
        len(set(statuses.values())) > 1
        or max_nodes - min_nodes > 0
        or len(unique_versions) > 1
        or bool(missing_namespaces)
    )

    return {
        "drift_detected": drift_detected,
        "cluster_statuses": statuses,
        "node_counts": node_counts,
        "node_count_variance": max_nodes - min_nodes,
        "kubelet_versions": {k: sorted(v) for k, v in version_map.items()},
        "missing_namespaces": missing_namespaces,
        "all_namespaces": sorted(all_namespaces),
        "clusters_compared": len(health_snapshots),
    }
