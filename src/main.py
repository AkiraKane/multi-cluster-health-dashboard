"""CLI entry point for Multi-Cluster Health Dashboard."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Optional

from src.cluster_monitor import (
    ClusterHealth,
    compare_clusters,
    get_cluster_contexts,
    monitor_cluster,
)
from src.llm import LLMClient, LLMError


def _add_agent_subcommand(subparsers: argparse._SubParsersAction) -> None:
    """Add the 'agent' subcommand to the argument parser."""
    agent_parser = subparsers.add_parser(
        "agent",
        help="Run the autonomous drift detection agent.",
        description="Continuously monitor clusters, detect drift, diagnose with LLM, and optionally remediate.",
    )
    agent_parser.add_argument(
        "--clusters",
        required=True,
        help="Comma-separated list of kubectl contexts to monitor.",
    )
    agent_parser.add_argument(
        "--interval",
        type=int,
        default=30,
        help="Polling interval in seconds (default: 30).",
    )
    agent_parser.add_argument(
        "--auto-fix",
        action="store_true",
        help="Automatically execute remediation actions.",
    )
    agent_parser.add_argument(
        "--threshold",
        type=float,
        default=10.0,
        help="Drift detection percentage threshold (default: 10).",
    )
    agent_parser.add_argument(
        "--model",
        default="llama3",
        help="LLM model to use (default: llama3).",
    )
    agent_parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama server URL (default: http://localhost:11434).",
    )
    agent_parser.add_argument(
        "--max-iterations",
        type=int,
        default=0,
        help="Stop after N iterations (default: 0 = unlimited).",
    )
    agent_parser.add_argument(
        "--restart-threshold",
        type=int,
        default=5,
        help="Pod restart count threshold for anomaly detection (default: 5).",
    )
    agent_parser.add_argument(
        "--json-output",
        action="store_true",
        help="Output results as JSON.",
    )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Multi-Cluster Health Dashboard - Monitor and compare Kubernetes cluster health using AI.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m src.main --contexts kind-cluster1 kind-cluster2\n"
            "  python -m src.main --all-contexts --ai-analysis\n"
            "  python -m src.main --contexts kind-prod --json-output\n"
            "  python -m src.main agent --clusters kind-1,kind-2 --interval 30 --auto-fix\n"
        ),
    )
    parser.add_argument(
        "--contexts",
        nargs="+",
        help="kubectl contexts to monitor (space-separated).",
    )
    parser.add_argument(
        "--all-contexts",
        action="store_true",
        help="Monitor all available kubectl contexts.",
    )
    parser.add_argument(
        "--ai-analysis",
        action="store_true",
        help="Use LLM to analyze drift and provide recommendations.",
    )
    parser.add_argument(
        "--model",
        default="llama3",
        help="LLM model to use (default: llama3).",
    )
    parser.add_argument(
        "--restart-threshold",
        type=int,
        default=5,
        help="Pod restart count threshold for anomaly detection (default: 5).",
    )
    parser.add_argument(
        "--json-output",
        action="store_true",
        help="Output results as JSON.",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama server URL (default: http://localhost:11434).",
    )

    subparsers = parser.add_subparsers(dest="command")
    _add_agent_subcommand(subparsers)

    return parser.parse_args(argv)


def print_health_summary(health: ClusterHealth) -> None:
    """Print a human-readable health summary for a cluster.

    Args:
        health: ClusterHealth to display.
    """
    status_icons = {
        "healthy": "[OK]",
        "degraded": "[WARN]",
        "unhealthy": "[FAIL]",
        "unknown": "[???]",
    }
    icon = status_icons.get(health.status.value, "[???]")

    print(f"\n{'=' * 60}")
    print(f" {icon} Cluster: {health.cluster_name} (context: {health.context})")
    print(f"{'=' * 60}")
    print(f" Timestamp:  {health.timestamp}")
    print(f" Status:     {health.status.value.upper()}")
    print(f" Nodes:      {health.ready_nodes}/{health.total_nodes} ready")
    print(f" Pods:       {health.running_pods} running, {health.failed_pods} failed, {health.pending_pods} pending")
    print(f" Namespaces: {len(health.namespaces)}")

    if health.restart_anomalies:
        print(f"\n Restart Anomalies ({len(health.restart_anomalies)}):")
        for anomaly in health.restart_anomalies:
            sev = anomaly.get("severity", "unknown").upper()
            print(f"   [{sev}] {anomaly['namespace']}/{anomaly['pod']} - {anomaly['restarts']} restarts")

    if health.resource_warnings:
        print(f"\n Resource Warnings:")
        for warning in health.resource_warnings:
            print(f"   - {warning}")

    if health.error:
        print(f"\n Error: {health.error}")


def print_drift_report(drift: dict) -> None:
    """Print a human-readable drift comparison report.

    Args:
        drift: Drift comparison dictionary.
    """
    print(f"\n{'=' * 60}")
    print(" DRIFT ANALYSIS")
    print(f"{'=' * 60}")

    if drift.get("error"):
        print(f" Error: {drift['error']}")
        return

    drift_icon = "[DRIFT DETECTED]" if drift.get("drift_detected") else "[NO DRIFT]"
    print(f" {drift_icon}")
    print(f" Clusters compared: {drift.get('clusters_compared', 0)}")

    print(f"\n Cluster Statuses:")
    for cluster, status in drift.get("cluster_statuses", {}).items():
        print(f"   {cluster}: {status}")

    print(f"\n Node Counts:")
    for cluster, count in drift.get("node_counts", {}).items():
        print(f"   {cluster}: {count}")

    versions = drift.get("kubelet_versions", {})
    if versions:
        print(f"\n Kubelet Versions:")
        for cluster, vlist in versions.items():
            print(f"   {cluster}: {', '.join(vlist)}")

    missing = drift.get("missing_namespaces", {})
    if missing:
        print(f"\n Missing Namespaces:")
        for cluster, ns_list in missing.items():
            print(f"   {cluster}: missing {', '.join(ns_list)}")


def run_dashboard(
    contexts: list[str],
    restart_threshold: int = 5,
    ai_analysis: bool = False,
    model: str = "llama3",
    ollama_url: str = "http://localhost:11434",
    json_output: bool = False,
) -> dict:
    """Run the health dashboard across multiple clusters.

    Args:
        contexts: List of kubectl contexts to monitor.
        restart_threshold: Restart count threshold.
        ai_analysis: Whether to use LLM for analysis.
        model: LLM model name.
        ollama_url: Ollama server URL.
        json_output: Whether to return JSON-serializable output.

    Returns:
        Dictionary with all results.
    """
    print(f"Monitoring {len(contexts)} cluster(s): {', '.join(contexts)}")

    health_snapshots: list[ClusterHealth] = []
    for ctx in contexts:
        print(f"\nChecking cluster: {ctx} ...")
        health = monitor_cluster(ctx, restart_threshold=restart_threshold)
        health_snapshots.append(health)
        if not json_output:
            print_health_summary(health)

    # Compare clusters
    drift = compare_clusters(health_snapshots)
    if not json_output:
        print_drift_report(drift)

    result: dict = {
        "clusters": [h.to_dict() for h in health_snapshots],
        "drift": drift,
    }

    # AI analysis
    if ai_analysis:
        print("\nRunning AI analysis...")
        llm = LLMClient(ollama_url=ollama_url, model=model)
        try:
            analysis = llm.analyze_cluster_drift(
                [h.to_dict() for h in health_snapshots], drift
            )
            result["ai_analysis"] = analysis
            if not json_output:
                print(f"\n{'=' * 60}")
                print(" AI ANALYSIS")
                print(f"{'=' * 60}")
                print(analysis)
        except LLMError as exc:
            result["ai_analysis_error"] = str(exc)
            if not json_output:
                print(f"\n AI analysis failed: {exc}")

    return result


def run_agent(
    clusters: list[str],
    interval: int = 30,
    auto_fix: bool = False,
    threshold: float = 10.0,
    model: str = "llama3",
    ollama_url: str = "http://localhost:11434",
    max_iterations: int = 0,
    restart_threshold: int = 5,
    json_output: bool = False,
) -> dict:
    """Run the autonomous drift detection agent.

    Args:
        clusters: List of kubectl context names.
        interval: Polling interval in seconds.
        auto_fix: Whether to auto-remediate.
        threshold: Drift detection percentage threshold.
        model: LLM model name.
        ollama_url: Ollama server URL.
        max_iterations: Stop after N iterations (0 = unlimited).
        restart_threshold: Pod restart anomaly threshold.
        json_output: Whether to output JSON.

    Returns:
        Final health report dictionary.
    """
    from src.agent import DriftDetectionAgent

    llm = LLMClient(ollama_url=ollama_url, model=model)

    agent = DriftDetectionAgent(
        clusters=clusters,
        llm=llm,
        interval=interval,
        auto_fix=auto_fix,
        threshold=threshold,
        restart_threshold=restart_threshold,
        max_iterations=max_iterations,
    )

    print(f"Starting drift detection agent for: {', '.join(clusters)}")
    print(f"  Interval: {interval}s | Auto-fix: {auto_fix} | Threshold: {threshold}%")

    report = agent.run()

    if json_output:
        print(json.dumps(report, indent=2))
    else:
        findings = report.get("drift_findings", [])
        actions = report.get("actions_taken", [])
        summary = report.get("summary", {})
        print(f"\n{'=' * 60}")
        print(" AGENT REPORT")
        print(f"{'=' * 60}")
        print(f" Total findings: {summary.get('total_findings', 0)}")
        print(f" Actions succeeded: {summary.get('actions_succeeded', 0)}")
        print(f" Actions failed: {summary.get('actions_failed', 0)}")
        if findings:
            print(f"\n Drift Findings:")
            for f in findings:
                print(f"   [{f['severity'].upper()}] {f['cluster']}: "
                      f"{f['resource']} expected={f['expected']} actual={f['actual']}")
        if actions:
            print(f"\n Actions Taken:")
            for a in actions:
                status = "OK" if a.get("succeeded") else "FAIL"
                print(f"   [{status}] {a['cluster']}: {a['description']}")

    return report


def main(argv: Optional[list[str]] = None) -> int:
    """Main entry point.

    Args:
        argv: Command-line arguments. If None, uses sys.argv.

    Returns:
        Exit code (0 for success, 1 for error).
    """
    args = parse_args(argv)

    # Dispatch subcommand
    if args.command == "agent":
        clusters = [c.strip() for c in args.clusters.split(",")]
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
        report = run_agent(
            clusters=clusters,
            interval=args.interval,
            auto_fix=args.auto_fix,
            threshold=args.threshold,
            model=args.model,
            ollama_url=args.ollama_url,
            max_iterations=args.max_iterations,
            restart_threshold=args.restart_threshold,
            json_output=args.json_output,
        )
        return 1 if report.get("summary", {}).get("actions_failed", 0) > 0 else 0

    # Determine which contexts to monitor (default dashboard mode)
    contexts: list[str] = []
    if args.all_contexts:
        contexts = get_cluster_contexts()
        if not contexts:
            print("Error: No kubectl contexts found.", file=sys.stderr)
            return 1
    elif args.contexts:
        contexts = args.contexts
    else:
        print("Error: Specify --contexts or --all-contexts.", file=sys.stderr)
        return 1

    result = run_dashboard(
        contexts=contexts,
        restart_threshold=args.restart_threshold,
        ai_analysis=args.ai_analysis,
        model=args.model,
        ollama_url=args.ollama_url,
        json_output=args.json_output,
    )

    if args.json_output:
        print(json.dumps(result, indent=2))

    # Return non-zero if any cluster is unhealthy
    unhealthy = sum(
        1 for c in result.get("clusters", [])
        if c.get("status") == "unhealthy"
    )
    return 1 if unhealthy > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
