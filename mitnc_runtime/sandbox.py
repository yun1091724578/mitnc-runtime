"""
OS-Level Deterministic Capability Broker & Sandbox.

Enforces security boundaries deterministically in local runtime code rather than
relying on opaque vendor alignment refusals:
  1. Path jail preventing directory traversal or escaping workspace_root.
  2. Command allowlist guarding shell execution.
  3. Network egress broker blocking Anthropic/Claude hosts unconditionally.
  4. Side-effect idempotency guard ensuring cross-model resume never double-fires
     committed external operations (deploys, payments, tags, webhooks).
"""

from __future__ import annotations

import dataclasses
import pathlib
import shlex
from typing import Callable, Optional, Sequence, Set, TypeVar

from .policy import NoClaudePolicy, PolicyViolationError

T = TypeVar("T")

_FORBIDDEN_SHELL_TOKENS = frozenset({"&&", "||", ";", "|", "`", "$(", ">", "<"})


class CapabilityViolationError(PermissionError):
    """Raised when an agent tool call exceeds its deterministic sandbox capabilities."""


@dataclasses.dataclass(frozen=True)
class SideEffectResult:
    """Outcome of a guarded side-effect execution."""

    status: str  # "EXECUTED" | "SKIPPED_ALREADY_COMMITTED"
    idempotency_key: str
    value: object = None


class CapabilityBroker:
    """Least-privilege deterministic sandbox for local agent tool execution."""

    def __init__(
        self,
        workspace_root: pathlib.Path,
        *,
        allowed_command_prefixes: Optional[Sequence[str]] = None,
        policy: Optional[NoClaudePolicy] = None,
        committed_side_effects: Optional[Sequence[str]] = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.allowed_command_prefixes = tuple(
            allowed_command_prefixes
            if allowed_command_prefixes is not None
            else ("python", "python3", "pytest", "git status", "git diff", "git rev-parse")
        )
        self.policy = policy or NoClaudePolicy()
        self.committed_side_effects: Set[str] = set(committed_side_effects or ())

    def resolve_workspace_path(self, rel_or_abs_path: str | pathlib.Path) -> pathlib.Path:
        """Resolve a path and enforce strict containment inside workspace_root."""
        candidate = pathlib.Path(rel_or_abs_path)
        if not candidate.is_absolute():
            candidate = self.workspace_root / candidate
        resolved = candidate.resolve()
        try:
            resolved.relative_to(self.workspace_root)
        except ValueError as exc:
            raise CapabilityViolationError(
                f"Path escape blocked: {resolved} is outside workspace {self.workspace_root}"
            ) from exc
        return resolved

    def check_command(self, command: str) -> List[str]:
        """Validate a command against forbidden shell operators and allowlist prefixes."""
        stripped = command.strip()
        if not stripped:
            raise CapabilityViolationError("Empty command rejected.")
        for bad in _FORBIDDEN_SHELL_TOKENS:
            if bad in stripped:
                raise CapabilityViolationError(
                    f"Shell metacharacter {bad!r} is disallowed in deterministic sandbox."
                )
        if not any(
            stripped == prefix or stripped.startswith(prefix + " ")
            for prefix in self.allowed_command_prefixes
        ):
            raise CapabilityViolationError(
                f"Command {stripped!r} is not permitted by allowlist {self.allowed_command_prefixes}."
            )
        return shlex.split(stripped)

    def check_egress(self, url: str) -> None:
        """Validate outbound network requests (always blocks Anthropic/Claude endpoints)."""
        self.policy.check_egress_url(url)

    def execute_idempotent_side_effect(
        self,
        idempotency_key: str,
        action: Callable[[], T],
    ) -> SideEffectResult:
        """
        Execute a side-effecting tool action at most once per idempotency_key.
        Critical for safe cross-model task resume after provider outage or switch.
        """
        if idempotency_key in self.committed_side_effects:
            return SideEffectResult(
                status="SKIPPED_ALREADY_COMMITTED",
                idempotency_key=idempotency_key,
                value=None,
            )
        val = action()
        self.committed_side_effects.add(idempotency_key)
        return SideEffectResult(
            status="EXECUTED",
            idempotency_key=idempotency_key,
            value=val,
        )
