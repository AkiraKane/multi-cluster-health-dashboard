# Multi-Cluster Health Dashboard (Day 29)

Monitor multiple Kubernetes clusters, detect configuration drift, and use AI to analyze health across your fleet.

## Features

- **Multi-cluster monitoring** -- Query multiple kind/kubectl contexts in a single run
- **Drift detection** -- Compare node counts, kubelet versions, namespace sets, and pod health across clusters
- **Restart anomaly detection** -- Flag pods with excessive restart counts (configurable threshold)
- **AI-powered analysis** -- Use Ollama (local) or OpenAI to generate drift analysis and recommendations
- **Flexible output** -- Human-readable terminal output or structured JSON
- **Stdlib-only HTTP** -- No requests/httpx dependency; uses urllib for LLM communication

## Requirements

- Python 3.11+
- kubectl configured with contexts for your clusters
- (Optional) kind clusters for local testing
- (Optional) Ollama running at localhost:11434 for AI analysis
- (Optional) OpenAI API key as fallback for AI analysis

## Quick Start

```bash
# Clone and enter the project
cd multi-cluster-health-dashboard

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Run against specific clusters
python -m src.main --contexts kind-cluster1 kind-cluster2

# Run against all configured contexts
python -m src.main --all-contexts

# Include AI analysis
python -m src.main --all-contexts --ai-analysis --model llama3

# JSON output for piping
python -m src.main --contexts kind-prod --json-output

# Run tests
pip install pytest
python -m pytest tests/ -v
```

## Architecture

```
src/
  cluster_monitor.py   # Cluster health monitoring, drift comparison
  llm.py               # LLM client (Ollama primary, OpenAI fallback)
  main.py              # CLI entry point
tests/
  test_cluster_monitor.py  # Unit tests for monitoring logic
```

### Data Flow

1. **Collect** -- Query each cluster via `kubectl` (nodes, pods, namespaces)
2. **Analyze** -- Compute health status, detect restart anomalies, identify resource warnings
3. **Compare** -- Cross-cluster drift analysis (versions, namespaces, node counts, status)
4. **Report** -- Terminal output or JSON; optional LLM-generated recommendations

### Key Data Structures

- `ClusterHealth` -- Complete snapshot: node/pod counts, status, anomalies, warnings
- `NodeInfo` -- Per-node: ready status, capacity, kubelet version
- `PodInfo` -- Per-pod: phase, restart count, readiness
- `HealthStatus` -- Enum: HEALTHY, DEGRADED, UNHEALTHY, UNKNOWN

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key for fallback LLM | (empty) |

## CLI Options

| Flag | Description |
|------|-------------|
| `--contexts` | Space-separated kubectl context names |
| `--all-contexts` | Monitor every available context |
| `--ai-analysis` | Run LLM-based drift analysis |
| `--model` | LLM model name (default: llama3) |
| `--restart-threshold` | Pod restart anomaly threshold (default: 5) |
| `--json-output` | Print structured JSON output |
| `--ollama-url` | Ollama server URL |
