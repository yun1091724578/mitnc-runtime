"""
Stateless Multi-Provider Adapters & Policy-Enforced Failover Router.

Treats every remote or local LLM as a hot-swappable, stateless arithmetic/inference
unit. Enforces NoClaudePolicy BEFORE any HTTP request is constructed, while leaving
OpenAI/Codex, Google Gemini, DeepSeek, Qwen, local Ollama/vLLM, and non-Claude
aggregator models 100% unaffected.
"""

from __future__ import annotations

import dataclasses
import json
import os
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence

from .policy import DataClassification, NoClaudePolicy, PolicyViolationError


@dataclasses.dataclass(frozen=True)
class ProviderEndpoint:
    """Declarative specification for one inference backend candidate."""

    provider: str
    model: str
    endpoint: Optional[str] = None
    api_key_env: Optional[str] = None
    is_contracted_zdr: bool = False
    protocol: str = "openai-compat"  # "openai-compat" | "gemini" | "local-stub"


@dataclasses.dataclass(frozen=True)
class InferenceResponse:
    """Normalized vendor-neutral response returned by any adapter."""

    provider: str
    model: str
    content: str
    failover_attempts: List[Dict[str, str]]


class AdapterTransportError(RuntimeError):
    """Raised when an allowed provider fails due to network/HTTP outage (triggers failover)."""


def _http_post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: int = 60) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")[:300]
        raise AdapterTransportError(f"HTTP {exc.code} from {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise AdapterTransportError(f"Network error contacting {url}: {exc.reason}") from exc


def invoke_endpoint(
    spec: ProviderEndpoint,
    *,
    prompt: str,
    system_prompt: str = "",
    policy: Optional[NoClaudePolicy] = None,
    classification: DataClassification = DataClassification.PUBLIC,
    stub_handler: Optional[Callable[[ProviderEndpoint, str], str]] = None,
) -> str:
    """Invoke a single provider after hard NoClaudePolicy + classification enforcement."""
    pol = policy or NoClaudePolicy()
    pol.check_inference(
        provider=spec.provider,
        model=spec.model,
        endpoint=spec.endpoint,
        classification=classification,
        is_contracted_zdr=spec.is_contracted_zdr,
    )
    if spec.endpoint:
        pol.check_egress_url(spec.endpoint)

    if spec.protocol == "local-stub":
        if stub_handler is not None:
            return stub_handler(spec, prompt)
        return f"[{spec.provider}:{spec.model}] processed prompt ({len(prompt)} chars)"

    if spec.protocol == "openai-compat":
        url = spec.endpoint or "https://api.openai.com/v1/chat/completions"
        pol.check_egress_url(url)
        headers = {"Content-Type": "application/json"}
        if spec.api_key_env:
            token = os.environ.get(spec.api_key_env, "")
            if token:
                headers["Authorization"] = f"Bearer {token}"
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        body = _http_post_json(url, {"model": spec.model, "messages": messages}, headers)
        return str(body["choices"][0]["message"]["content"])

    if spec.protocol == "gemini":
        api_key = os.environ.get(spec.api_key_env or "GEMINI_API_KEY", "")
        base = spec.endpoint or (
            f"https://generativelanguage.googleapis.com/v1beta/models/{spec.model}:generateContent"
        )
        url = f"{base}?key={api_key}" if api_key and "key=" not in base else base
        pol.check_egress_url(url)
        contents = [{"role": "user", "parts": [{"text": f"{system_prompt}\n\n{prompt}".strip()}]}]
        body = _http_post_json(url, {"contents": contents}, {"Content-Type": "application/json"})
        return str(body["candidates"][0]["content"]["parts"][0]["text"])

    raise ValueError(f"Unsupported adapter protocol: {spec.protocol!r}")


class ProviderRouter:
    """
    Policy-enforced failover router across multiple non-Claude providers.

    Invariants:
      1. Any Anthropic/Claude candidate in the failover list is unconditionally
         rejected (never silently fallen back to!).
      2. Confidential/restricted tasks never silently downgrade to non-ZDR cloud
         endpoints when a primary provider experiences an outage.
      3. Compliant non-Claude providers fail over seamlessly using compiled local state.
    """

    def __init__(self, policy: Optional[NoClaudePolicy] = None) -> None:
        self.policy = policy or NoClaudePolicy()

    def route(
        self,
        candidates: Sequence[ProviderEndpoint],
        *,
        prompt: str,
        system_prompt: str = "",
        classification: DataClassification = DataClassification.PUBLIC,
        stub_handler: Optional[Callable[[ProviderEndpoint, str], str]] = None,
    ) -> InferenceResponse:
        if not candidates:
            raise ValueError("No provider candidates supplied.")

        attempts: List[Dict[str, str]] = []
        last_error: Optional[Exception] = None

        for spec in candidates:
            decision = self.policy.evaluate_inference(
                provider=spec.provider,
                model=spec.model,
                endpoint=spec.endpoint,
                classification=classification,
                is_contracted_zdr=spec.is_contracted_zdr,
            )
            if not decision.allowed:
                attempts.append(
                    {
                        "provider": spec.provider,
                        "model": spec.model,
                        "outcome": "POLICY_BLOCKED",
                        "detail": f"[{decision.rule_id}] {decision.reason}",
                    }
                )
                last_error = PolicyViolationError(decision.rule_id, decision.reason, decision.target)
                continue

            try:
                content = invoke_endpoint(
                    spec,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    policy=self.policy,
                    classification=classification,
                    stub_handler=stub_handler,
                )
                attempts.append(
                    {
                        "provider": spec.provider,
                        "model": spec.model,
                        "outcome": "SUCCESS",
                        "detail": "completed",
                    }
                )
                return InferenceResponse(
                    provider=spec.provider,
                    model=spec.model,
                    content=content,
                    failover_attempts=attempts,
                )
            except AdapterTransportError as exc:
                attempts.append(
                    {
                        "provider": spec.provider,
                        "model": spec.model,
                        "outcome": "TRANSPORT_ERROR",
                        "detail": str(exc),
                    }
                )
                last_error = exc

        if isinstance(last_error, PolicyViolationError):
            raise last_error
        raise AdapterTransportError(
            f"All candidate providers failed. Attempts: {json.dumps(attempts)}"
        )
