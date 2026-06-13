"""LLM client with Ollama primary and OpenAI-compatible fallback."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Optional


DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OPENAI_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "llama3"
DEFAULT_TIMEOUT = 120


class LLMError(Exception):
    """Raised when LLM communication fails."""


class LLMClient:
    """LLM client with Ollama primary and OpenAI-compatible fallback.

    Tries Ollama first (localhost:11434), then falls back to OpenAI-compatible API.
    """

    def __init__(
        self,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        openai_url: str = DEFAULT_OPENAI_URL,
        openai_api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> None:
        self.ollama_url = ollama_url.rstrip("/")
        self.openai_url = openai_url.rstrip("/")
        self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model
        self.timeout = timeout

    def _ollama_generate(self, prompt: str, system: str = "") -> str:
        """Send a generate request to Ollama.

        Args:
            prompt: User prompt.
            system: System prompt.

        Returns:
            Generated text.

        Raises:
            LLMError: If the request fails.
        """
        url = f"{self.ollama_url}/api/generate"
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }
        if system:
            payload["system"] = system

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return body.get("response", "")
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc

    def _openai_chat(self, prompt: str, system: str = "") -> str:
        """Send a chat completion request to an OpenAI-compatible API.

        Args:
            prompt: User prompt.
            system: System prompt.

        Returns:
            Generated text.

        Raises:
            LLMError: If the request fails.
        """
        url = f"{self.openai_url}/chat/completions"
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.3,
        }

        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.openai_api_key:
            headers["Authorization"] = f"Bearer {self.openai_api_key}"

        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices", [])
            if not choices:
                raise LLMError("OpenAI response contained no choices")
            return choices[0].get("message", {}).get("content", "")
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            raise LLMError(f"OpenAI request failed: {exc}") from exc

    def generate(self, prompt: str, system: str = "") -> str:
        """Generate text using Ollama with OpenAI fallback.

        Args:
            prompt: User prompt.
            system: System prompt.

        Returns:
            Generated text response.

        Raises:
            LLMError: If both providers fail.
        """
        # Try Ollama first
        try:
            return self._ollama_generate(prompt, system)
        except LLMError:
            pass

        # Fall back to OpenAI
        if self.openai_api_key:
            return self._openai_chat(prompt, system)

        raise LLMError(
            "Both Ollama and OpenAI unavailable. "
            "Ensure Ollama is running or set OPENAI_API_KEY."
        )

    def analyze_cluster_drift(
        self, health_data: dict[str, Any], drift_data: dict[str, Any]
    ) -> str:
        """Use LLM to analyze cluster drift and provide recommendations.

        Args:
            health_data: Cluster health snapshot dictionaries.
            drift_data: Drift comparison results.

        Returns:
            LLM-generated analysis and recommendations.
        """
        system = (
            "You are a Kubernetes operations expert. Analyze cluster health data "
            "and drift comparisons. Provide clear, actionable recommendations. "
            "Focus on: version mismatches, missing namespaces, node count differences, "
            "pod failures, and restart anomalies."
        )

        prompt = (
            "Analyze the following multi-cluster health data and drift comparison.\n\n"
            f"Cluster Health Data:\n{json.dumps(health_data, indent=2)}\n\n"
            f"Drift Analysis:\n{json.dumps(drift_data, indent=2)}\n\n"
            "Provide:\n"
            "1. Summary of cluster states\n"
            "2. Key drift findings\n"
            "3. Risk assessment\n"
            "4. Recommended actions to resolve drift"
        )

        return self.generate(prompt, system)

    def diagnose_drift(
        self, findings: list[dict[str, Any]], cluster_state: dict[str, Any]
    ) -> dict[str, Any]:
        """Use LLM to diagnose drift findings and recommend remediation.

        Args:
            findings: List of DriftFinding dictionaries.
            cluster_state: Current cluster state snapshot.

        Returns:
            Dictionary with keys: root_cause, summary, auto_remediable,
            recommended_actions, risk_assessment.
        """
        system = (
            "You are a Kubernetes SRE expert diagnosing cluster drift. "
            "Given drift findings and cluster state, determine the root cause "
            "and recommend corrective actions. You MUST respond with valid JSON "
            "containing these keys: root_cause (str), summary (str), "
            "auto_remediable (bool), recommended_actions (list of objects with "
            "command, description, risk_level), risk_assessment (str)."
        )

        prompt = (
            "Diagnose the following drift findings and provide remediation.\n\n"
            f"Drift Findings:\n{json.dumps(findings, indent=2)}\n\n"
            f"Cluster State:\n{json.dumps(cluster_state, indent=2)}\n\n"
            "Respond with JSON only:\n"
            "{\n"
            '  "root_cause": "...",\n'
            '  "summary": "...",\n'
            '  "auto_remediable": true/false,\n'
            '  "recommended_actions": [\n'
            '    {"command": "kubectl ...", "description": "...", "risk_level": "low|medium|high"}\n'
            "  ],\n"
            '  "risk_assessment": "..."\n'
            "}"
        )

        response = self.generate(prompt, system)

        # Attempt to parse JSON from the response
        try:
            # Handle markdown code fences wrapping JSON
            text = response.strip()
            if text.startswith("```"):
                lines = text.split("\n")
                # Remove first and last fence lines
                json_lines = []
                inside = False
                for line in lines:
                    if line.strip().startswith("```") and not inside:
                        inside = True
                        continue
                    elif line.strip() == "```" and inside:
                        break
                    elif inside:
                        json_lines.append(line)
                text = "\n".join(json_lines)
            return json.loads(text)
        except json.JSONDecodeError:
            # Return a structured fallback when LLM doesn't return valid JSON
            return {
                "root_cause": "Unable to parse LLM response",
                "summary": response[:500],
                "auto_remediable": False,
                "recommended_actions": [],
                "risk_assessment": "unknown",
            }

    def is_ollama_available(self) -> bool:
        """Check if Ollama is reachable.

        Returns:
            True if Ollama responds to a health check.
        """
        try:
            req = urllib.request.Request(f"{self.ollama_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except (urllib.error.URLError, OSError):
            return False
