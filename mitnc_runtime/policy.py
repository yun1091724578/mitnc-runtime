"""
Surgical No-Claude Policy Engine.

Core invariant:
  - Hard-block Anthropic / Claude across every direct, proxied, cloud-hosted,
    and beneficiary path (direct API, claude.ai, AWS Bedrock, Google Vertex AI,
    OpenRouter/LiteLLM, environment leaks, failover routes, and trace exports).
  - Leave ALL other providers and models (OpenAI/Codex, Google Gemini, DeepSeek,
    Qwen, Llama, Mistral, Ollama, vLLM, and non-Claude models on cloud gateways)
    100% unrestricted and unaffected.
"""

from __future__ import annotations

import dataclasses
import enum
import os
import pathlib
import re
from typing import Dict, List, Mapping, Optional, Sequence
from urllib.parse import urlparse


class DataClassification(str, enum.Enum):
    """Workspace data sensitivity tier controlling permitted execution endpoints."""

    PUBLIC = "public"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


class PolicyViolationError(PermissionError):
    """Raised whenever an inference call, egress host, or export violates policy."""

    def __init__(self, rule_id: str, reason: str, target: str) -> None:
        self.rule_id = rule_id
        self.reason = reason
        self.target = target
        super().__init__(f"[{rule_id}] {reason} (target={target!r})")


@dataclasses.dataclass(frozen=True)
class PolicyDecision:
    """Structured allow/deny decision with explicit rule attribution."""

    allowed: bool
    rule_id: str
    reason: str
    target: str


@dataclasses.dataclass(frozen=True)
class AuditFinding:
    """Finding reported when auditing environment variables or workspace files."""

    severity: str
    source: str
    rule_id: str
    detail: str


_BLOCKED_PROVIDER_NAMES = frozenset(
    {
        "anthropic",
        "anthropic-ai",
        "anthropic_ai",
        "anthropic-pbc",
        "anthropic_pbc",
        "claude",
        "claude-ai",
        "claude_ai",
        "claude-code",
        "claude_code",
        "claudecode",
    }
)

_BLOCKED_HOST_SUFFIXES = (
    "anthropic.com",
    "anthropic.dev",
    "claude.ai",
    "claude.com",
)

# Matches direct and cloud-wrapped Claude model identifiers without touching any other family.
_CLAUDE_MODEL_PATTERNS = (
    re.compile(r"(^|[/:.\s_-])claude($|[/:.\s_-]|\d)", re.IGNORECASE),
    re.compile(r"(^|[/:.\s_-])anthropic($|[/:.\s_-])", re.IGNORECASE),
)

_CLAUDE_PATH_PATTERNS = (
    re.compile(r"/publishers/anthropic/", re.IGNORECASE),
    re.compile(r"/models/claude", re.IGNORECASE),
    re.compile(r"anthropic\.claude", re.IGNORECASE),
)

_CLAUDE_RECIPIENT_PATTERNS = (
    re.compile(r"\banthropic\b", re.IGNORECASE),
    re.compile(r"\bclaude\b", re.IGNORECASE),
)

_LOCAL_PROVIDER_NAMES = frozenset(
    {
        "local",
        "ollama",
        "vllm",
        "llama.cpp",
        "llamacpp",
        "lmstudio",
        "stub",
        "local-stub",
    }
)

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})

_CLAUDE_ENV_VARS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_API_KEY",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_MODEL",
)


def _normalize(value: Optional[str]) -> str:
    return (value or "").strip().lower()


def is_local_endpoint(provider: str, endpoint: Optional[str] = None) -> bool:
    """Return True if the target runs strictly locally (no external cloud transmission)."""
    if _normalize(provider) in _LOCAL_PROVIDER_NAMES:
        if not endpoint:
            return True
    if endpoint:
        parsed = urlparse(endpoint)
        host = (parsed.hostname or "").lower()
        return host in _LOOPBACK_HOSTS
    return False


def _host_matches_blocked(host: str) -> bool:
    h = host.strip().lower().rstrip(".")
    return any(h == suffix or h.endswith("." + suffix) for suffix in _BLOCKED_HOST_SUFFIXES)


class NoClaudePolicy:
    """
    Policy engine that surgically blocks Anthropic/Claude while leaving every other
    model, cloud provider, aggregator, and local open-weight runtime unaffected.
    """

    def __init__(self, *, deny_claude: bool = True) -> None:
        self.deny_claude = deny_claude

    def evaluate_inference(
        self,
        *,
        provider: str,
        model: str,
        endpoint: Optional[str] = None,
        classification: DataClassification = DataClassification.PUBLIC,
        is_contracted_zdr: bool = False,
    ) -> PolicyDecision:
        """Evaluate whether an inference call is permitted without throwing."""
        target = f"{provider}:{model}" + (f"@{endpoint}" if endpoint else "")
        norm_provider = _normalize(provider)
        norm_model = _normalize(model)

        if self.deny_claude:
            # 1. Direct Anthropic/Claude provider check.
            if norm_provider in _BLOCKED_PROVIDER_NAMES:
                return PolicyDecision(
                    allowed=False,
                    rule_id="NO-CLAUDE-PROVIDER",
                    reason="Provider belongs to Anthropic/Claude, which is excluded by No-Claude policy.",
                    target=target,
                )

            # 2. Direct & cloud-wrapped model identifier check (Bedrock, Vertex, OpenRouter, etc.).
            if any(pat.search(norm_model) for pat in _CLAUDE_MODEL_PATTERNS):
                return PolicyDecision(
                    allowed=False,
                    rule_id="NO-CLAUDE-MODEL",
                    reason=(
                        "Model identifier targets Anthropic/Claude (direct or via cloud gateway). "
                        "Non-Claude models on the same gateway remain unaffected."
                    ),
                    target=target,
                )

            # 3. Outbound endpoint host & path check.
            if endpoint:
                parsed = urlparse(endpoint)
                host = (parsed.hostname or "").lower()
                if host and _host_matches_blocked(host):
                    return PolicyDecision(
                        allowed=False,
                        rule_id="NO-CLAUDE-HOST",
                        reason=f"Endpoint host {host!r} belongs to Anthropic/Claude.",
                        target=target,
                    )
                path_and_query = f"{parsed.path}?{parsed.query}"
                if any(pat.search(path_and_query) for pat in _CLAUDE_PATH_PATTERNS):
                    return PolicyDecision(
                        allowed=False,
                        rule_id="NO-CLAUDE-ENDPOINT-PATH",
                        reason="Endpoint URL path routes to an Anthropic/Claude model.",
                        target=target,
                    )

        # 4. Data classification boundary (strictly prevents silent ZDR downgrades).
        local = is_local_endpoint(provider, endpoint)
        if classification == DataClassification.RESTRICTED and not local:
            return PolicyDecision(
                allowed=False,
                rule_id="DATA-RESTRICTED-LOCAL-ONLY",
                reason="Restricted workspace data may only be processed by local runtimes.",
                target=target,
            )

        if classification == DataClassification.CONFIDENTIAL and not (local or is_contracted_zdr):
            return PolicyDecision(
                allowed=False,
                rule_id="DATA-CONFIDENTIAL-REQUIRES-ZDR",
                reason=(
                    "Confidential workspace data requires a local runtime or contracted ZDR endpoint; "
                    "silent downgrade to non-ZDR endpoints is blocked."
                ),
                target=target,
            )

        return PolicyDecision(
            allowed=True,
            rule_id="ALLOW-NON-CLAUDE",
            reason="Permitted: non-Claude target satisfying workspace data classification.",
            target=target,
        )

    def check_inference(
        self,
        *,
        provider: str,
        model: str,
        endpoint: Optional[str] = None,
        classification: DataClassification = DataClassification.PUBLIC,
        is_contracted_zdr: bool = False,
    ) -> PolicyDecision:
        """Enforce inference policy, raising PolicyViolationError on deny."""
        decision = self.evaluate_inference(
            provider=provider,
            model=model,
            endpoint=endpoint,
            classification=classification,
            is_contracted_zdr=is_contracted_zdr,
        )
        if not decision.allowed:
            raise PolicyViolationError(decision.rule_id, decision.reason, decision.target)
        return decision

    def check_egress_url(self, url: str) -> PolicyDecision:
        """Enforce network egress policy at the sandbox layer (blocks Anthropic/Claude hosts)."""
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if self.deny_claude and host and _host_matches_blocked(host):
            raise PolicyViolationError(
                "NO-CLAUDE-EGRESS",
                f"Outbound network egress to Anthropic/Claude host {host!r} is blocked.",
                url,
            )
        if self.deny_claude and any(
            pat.search(f"{parsed.path}?{parsed.query}") for pat in _CLAUDE_PATH_PATTERNS
        ):
            raise PolicyViolationError(
                "NO-CLAUDE-EGRESS-PATH",
                "Outbound network egress path targets an Anthropic/Claude model.",
                url,
            )
        return PolicyDecision(
            allowed=True,
            rule_id="ALLOW-EGRESS",
            reason="Non-Claude egress permitted.",
            target=url,
        )

    def check_recipient(
        self,
        *,
        recipient: str,
        controlling_entity: Optional[str] = None,
        beneficial_recipient: Optional[str] = None,
    ) -> PolicyDecision:
        """
        Enforce anti-proxy authorization for trajectory/dataset exports.
        Blocks Anthropic/Claude whether direct recipient, controlling parent, or beneficiary.
        """
        fields = [
            ("recipient", recipient),
            ("controlling_entity", controlling_entity or ""),
            ("beneficial_recipient", beneficial_recipient or ""),
        ]
        if self.deny_claude:
            for field_name, val in fields:
                if val and any(pat.search(val) for pat in _CLAUDE_RECIPIENT_PATTERNS):
                    raise PolicyViolationError(
                        "NO-CLAUDE-RECIPIENT",
                        (
                            f"Export authorization denied: {field_name} ({val!r}) references "
                            "Anthropic/Claude (including proxy/beneficial-recipient laundering)."
                        ),
                        val,
                    )
        return PolicyDecision(
            allowed=True,
            rule_id="ALLOW-RECIPIENT",
            reason="Authorized non-Claude recipient.",
            target=recipient,
        )

    def audit_workspace_and_env(
        self,
        workspace: Optional[pathlib.Path] = None,
        env: Optional[Mapping[str, str]] = None,
    ) -> List[AuditFinding]:
        """Read-only scan for active Anthropic/Claude env vars or workspace configuration leaks."""
        findings: List[AuditFinding] = []
        env_map: Mapping[str, str] = os.environ if env is None else env

        for key in _CLAUDE_ENV_VARS:
            if env_map.get(key):
                findings.append(
                    AuditFinding(
                        severity="WARN",
                        source=f"env:{key}",
                        rule_id="CLAUDE-ENV-ACTIVE",
                        detail=(
                            f"Environment variable {key} is set; unset it to prevent background "
                            "CLI tools from routing traffic to Anthropic/Claude."
                        ),
                    )
                )

        if workspace is not None and workspace.exists():
            # Check CLAUDE.md and .claude/ directories (common Claude Code artifacts).
            claude_md = workspace / "CLAUDE.md"
            if claude_md.exists():
                findings.append(
                    AuditFinding(
                        severity="INFO",
                        source=str(claude_md),
                        rule_id="CLAUDE-WORKSPACE-FILE",
                        detail="CLAUDE.md detected; migrate project instructions into vendor-neutral AGENTS.md or local runtime state.",
                    )
                )
            claude_dir = workspace / ".claude"
            if claude_dir.exists():
                findings.append(
                    AuditFinding(
                        severity="WARN",
                        source=str(claude_dir),
                        rule_id="CLAUDE-CONFIG-DIR",
                        detail=".claude/ directory detected; verify no Claude Code hooks or telemetry remain enabled.",
                    )
                )
            # Inspect common MCP/router config JSON files for Anthropic hosts or Claude models.
            for cfg_name in (".mcp.json", "mcp.json", "litellm_config.yaml", "openrouter.json"):
                cfg_path = workspace / cfg_name
                if cfg_path.is_file():
                    text = cfg_path.read_text(encoding="utf-8", errors="ignore")
                    if any(pat.search(text) for pat in _CLAUDE_RECIPIENT_PATTERNS):
                        findings.append(
                            AuditFinding(
                                severity="WARN",
                                source=str(cfg_path),
                                rule_id="CLAUDE-CONFIG-REF",
                                detail=f"{cfg_name} contains references to Anthropic/Claude endpoints or models.",
                            )
                        )

        return findings
