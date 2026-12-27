"""
mitnc trace — Process Entropy (Verified Development Trajectories) Collector.

Key first-principles separation:
  - Final open-source code & bug fixes ship immediately to GitHub with zero delay.
  - High-marginal-value Process Entropy (failed patches, test FAIL/REGRESSION/PASS
    transitions, error classes, reproducible failure snapshots) stays strictly
    LOCAL_ONLY by default — never flowing into GitHub ToS D.4 logs or Claude's
    training pipelines.

Enforces an explicit 4-stage sovereignty lifecycle:
  LOCAL_ONLY -> REVIEWED (secret scan/redaction) -> AUTHORIZED (No-Claude anti-proxy check) -> EXPORTED (with in-toto v1 attestation)
"""

from __future__ import annotations

import dataclasses
import datetime
import enum
import json
import pathlib
import re
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .policy import NoClaudePolicy
from .provenance import build_in_toto_statement, write_in_toto_statement


class TraceState(str, enum.Enum):
    LOCAL_ONLY = "LOCAL_ONLY"
    REVIEWED = "REVIEWED"
    AUTHORIZED = "AUTHORIZED"
    EXPORTED = "EXPORTED"


class ReproducibilityLevel(str, enum.Enum):
    R0 = "R0"  # Raw local diagnostic events
    R1 = "R1"  # Base commit + patch diffs + error classes
    R2 = "R2"  # Pinned environment digest + replayable fail/pass transitions
    R3 = "R3"  # Independently reproduced in isolated environment


# Secret/PII patterns blocked from leaving LOCAL_ONLY without redaction.
_SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("ANTHROPIC_KEY", re.compile(r"sk-ant-[A-Za-z0-9_-]{16,}")),
    ("OPENAI_KEY", re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}")),
    ("GITHUB_TOKEN", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("GOOGLE_API_KEY", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    ("AWS_ACCESS_KEY", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("PRIVATE_KEY_BLOCK", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("BEARER_TOKEN", re.compile(r"Bearer\s+[A-Za-z0-9._-]{20,}")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
)


@dataclasses.dataclass
class TraceEvent:
    """Minimal structured state-transition event (no raw private chat or full shell logs)."""

    seq: int
    timestamp: str
    event_type: str  # "test" | "patch" | "review_correction" | "profiler"
    result: str      # e.g. "FAIL" | "REGRESSION" | "PASS" | "APPLIED" | "REJECTED"
    summary: str = ""
    error_class: str = ""
    patch_diff: str = ""


@dataclasses.dataclass
class DevelopmentTrace:
    """Verified development trajectory held locally under developer sovereignty."""

    schema: str
    trace_id: str
    repo_root: str
    base_commit: str
    environment_digest: str
    reproducibility_level: str
    state: str
    created_at: str
    updated_at: str
    events: List[TraceEvent] = dataclasses.field(default_factory=list)
    redactions_applied: int = 0
    authorization: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "trace_id": self.trace_id,
            "repo_root": self.repo_root,
            "base_commit": self.base_commit,
            "environment_digest": self.environment_digest,
            "reproducibility_level": self.reproducibility_level,
            "state": self.state,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "events": [dataclasses.asdict(e) for e in self.events],
            "redactions_applied": self.redactions_applied,
            "authorization": self.authorization,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DevelopmentTrace":
        events = [TraceEvent(**e) for e in data.get("events", [])]
        return cls(
            schema=data["schema"],
            trace_id=data["trace_id"],
            repo_root=data["repo_root"],
            base_commit=data["base_commit"],
            environment_digest=data.get("environment_digest", ""),
            reproducibility_level=data.get("reproducibility_level", ReproducibilityLevel.R1.value),
            state=data.get("state", TraceState.LOCAL_ONLY.value),
            created_at=data["created_at"],
            updated_at=data["updated_at"],
            events=events,
            redactions_applied=int(data.get("redactions_applied", 0)),
            authorization=data.get("authorization"),
        )


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def scan_for_secrets(text: str) -> List[str]:
    """Return list of secret/PII pattern categories detected in text."""
    hits: List[str] = []
    for label, pat in _SECRET_PATTERNS:
        if pat.search(text):
            hits.append(label)
    return hits


def redact_secrets(text: str) -> Tuple[str, int]:
    """Scrub detected secrets/PII from text, returning (cleaned_text, count)."""
    count = 0
    cleaned = text
    for label, pat in _SECRET_PATTERNS:
        cleaned, n = pat.subn(f"[REDACTED:{label}]", cleaned)
        count += n
    return cleaned, count


class TraceStore:
    """Local-only store for process entropy trajectories under <workspace>/.mitnc-runtime/traces/."""

    def __init__(
        self,
        workspace: pathlib.Path,
        policy: Optional[NoClaudePolicy] = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.traces_dir = self.workspace / ".mitnc-runtime" / "traces"
        self.policy = policy or NoClaudePolicy()

    def _trace_path(self, trace_id: str) -> pathlib.Path:
        safe_id = pathlib.Path(trace_id).name
        if safe_id != trace_id or not safe_id:
            raise ValueError(f"Invalid trace_id: {trace_id!r}")
        return self.traces_dir / f"{safe_id}.json"

    def save(self, trace: DevelopmentTrace) -> pathlib.Path:
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        path = self._trace_path(trace.trace_id)
        path.write_text(json.dumps(trace.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def load(self, trace_id: str) -> DevelopmentTrace:
        path = self._trace_path(trace_id)
        if not path.is_file():
            raise FileNotFoundError(f"Trace not found: {trace_id!r}")
        return DevelopmentTrace.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def init_trace(
        self,
        *,
        base_commit: str,
        environment_digest: str = "",
        reproducibility: ReproducibilityLevel = ReproducibilityLevel.R1,
        trace_id: Optional[str] = None,
    ) -> DevelopmentTrace:
        now = _utc_now()
        tid = trace_id or f"trace-{uuid.uuid4().hex[:10]}"
        trace = DevelopmentTrace(
            schema="mitnc-trace/v1",
            trace_id=tid,
            repo_root=str(self.workspace),
            base_commit=base_commit,
            environment_digest=environment_digest,
            reproducibility_level=reproducibility.value,
            state=TraceState.LOCAL_ONLY.value,
            created_at=now,
            updated_at=now,
        )
        self.save(trace)
        return trace

    def add_event(
        self,
        trace_id: str,
        *,
        event_type: str,
        result: str,
        summary: str = "",
        error_class: str = "",
        patch_diff: str = "",
    ) -> TraceEvent:
        trace = self.load(trace_id)
        # Adding new unreviewed data resets state back to LOCAL_ONLY for safety.
        ev = TraceEvent(
            seq=len(trace.events) + 1,
            timestamp=_utc_now(),
            event_type=event_type,
            result=result,
            summary=summary,
            error_class=error_class,
            patch_diff=patch_diff,
        )
        trace.events.append(ev)
        trace.state = TraceState.LOCAL_ONLY.value
        trace.authorization = None
        trace.updated_at = ev.timestamp
        self.save(trace)
        return ev

    def review_trace(self, trace_id: str, *, redact: bool = False) -> Tuple[DevelopmentTrace, List[str]]:
        """
        Stage 2 (LOCAL_ONLY -> REVIEWED): scan every event for leaked secrets/PII.
        Raises ValueError if secrets are present and redact=False.
        """
        trace = self.load(trace_id)
        found_categories: List[str] = []
        total_redactions = 0

        for ev in trace.events:
            for field_name in ("summary", "error_class", "patch_diff"):
                val = getattr(ev, field_name)
                hits = scan_for_secrets(val)
                if hits:
                    found_categories.extend(hits)
                    if redact:
                        cleaned, count = redact_secrets(val)
                        setattr(ev, field_name, cleaned)
                        total_redactions += count

        unique_found = sorted(set(found_categories))
        if unique_found and not redact:
            raise ValueError(
                f"Review blocked: detected sensitive patterns {unique_found}. "
                "Re-run with redact=True or remove secrets manually."
            )

        trace.redactions_applied += total_redactions
        trace.state = TraceState.REVIEWED.value
        trace.updated_at = _utc_now()
        self.save(trace)
        return trace, unique_found

    def authorize_trace(
        self,
        trace_id: str,
        *,
        recipient: str,
        allowed_purposes: Sequence[str],
        controlling_entity: Optional[str] = None,
        beneficial_recipient: Optional[str] = None,
    ) -> DevelopmentTrace:
        """
        Stage 3 (REVIEWED -> AUTHORIZED): bind explicit economic beneficiary metadata
        and hard-block Anthropic/Claude (direct or via proxy/beneficial recipient).
        """
        trace = self.load(trace_id)
        if trace.state not in (TraceState.REVIEWED.value, TraceState.AUTHORIZED.value):
            raise ValueError(
                f"Trace must be REVIEWED before authorization (current state={trace.state})."
            )
        if not allowed_purposes:
            raise ValueError("At least one allowed purpose (e.g. 'training', 'evaluation') is required.")

        # Hard No-Claude anti-proxy check.
        self.policy.check_recipient(
            recipient=recipient,
            controlling_entity=controlling_entity,
            beneficial_recipient=beneficial_recipient,
        )

        trace.authorization = {
            "contracting_recipient": recipient,
            "controlling_entity": controlling_entity or recipient,
            "beneficial_recipient": beneficial_recipient or recipient,
            "allowed_purposes": list(allowed_purposes),
            "no_claude_transfer": True,
            "authorized_at": _utc_now(),
        }
        trace.state = TraceState.AUTHORIZED.value
        trace.updated_at = _utc_now()
        self.save(trace)
        return trace

    def export_trace(
        self,
        trace_id: str,
        output_dir: pathlib.Path,
    ) -> Tuple[pathlib.Path, pathlib.Path]:
        """
        Stage 4 (AUTHORIZED -> EXPORTED): emit portable trajectory bundle + signed-ready
        in-toto v1 provenance statement binding the exact SHA-256 of the exported file.
        """
        trace = self.load(trace_id)
        if trace.state not in (TraceState.AUTHORIZED.value, TraceState.EXPORTED.value) or not trace.authorization:
            raise ValueError(
                f"Export blocked: trace {trace_id!r} is {trace.state}; must be AUTHORIZED first."
            )

        # Re-verify No-Claude policy at export boundary.
        self.policy.check_recipient(
            recipient=trace.authorization["contracting_recipient"],
            controlling_entity=trace.authorization.get("controlling_entity"),
            beneficial_recipient=trace.authorization.get("beneficial_recipient"),
        )

        out_dir = output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = out_dir / f"{trace.trace_id}.bundle.json"

        # Export payload strips absolute local machine path for privacy.
        export_payload = trace.to_dict()
        export_payload["repo_root"] = pathlib.Path(trace.repo_root).name
        export_payload["state"] = TraceState.EXPORTED.value
        bundle_path.write_text(
            json.dumps(export_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        stmt = build_in_toto_statement(
            subject_files=[bundle_path],
            base_commit=trace.base_commit,
            policy_profile="no-claude-v1",
            authorization=trace.authorization,
            extra_metadata={
                "traceId": trace.trace_id,
                "reproducibilityLevel": trace.reproducibility_level,
                "eventCount": len(trace.events),
                "redactionsApplied": trace.redactions_applied,
            },
        )
        attestation_path = write_in_toto_statement(stmt, out_dir / f"{trace.trace_id}.intoto.jsonl")

        trace.state = TraceState.EXPORTED.value
        trace.updated_at = _utc_now()
        self.save(trace)
        return bundle_path, attestation_path
