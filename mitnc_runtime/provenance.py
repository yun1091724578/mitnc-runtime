"""
in-toto v1 Provenance Statement generator.

Binds cryptographic SHA-256 digests directly to actual delivered artifacts
(exported trace bundles, patch archives, release packages) along with git
base_commit, active policy profile, and recipient authorization metadata.
Ready to sign via `cosign attest-blob` / Sigstore Rekor.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
from typing import Any, Dict, List, Optional, Sequence

from . import __version__

IN_TOTO_STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
MITNC_PREDICATE_TYPE = "https://mitnc.org/provenance/v1"


def sha256_file(path: pathlib.Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def build_in_toto_statement(
    *,
    subject_files: Sequence[pathlib.Path],
    base_commit: str,
    policy_profile: str = "no-claude-v1",
    authorization: Optional[Dict[str, Any]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct a standards-compliant in-toto v1 provenance statement."""
    subjects: List[Dict[str, Any]] = []
    for path in subject_files:
        subjects.append(
            {
                "name": path.name,
                "digest": {"sha256": sha256_file(path)},
            }
        )

    predicate: Dict[str, Any] = {
        "builder": {
            "id": f"mitnc-runtime/{__version__}",
        },
        "generatedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source": {
            "baseCommit": base_commit,
        },
        "policy": {
            "profile": policy_profile,
            "excludedProviders": ["anthropic", "claude"],
            "nonExcludedProvidersUnaffected": True,
        },
    }
    if authorization is not None:
        predicate["authorization"] = authorization
    if extra_metadata:
        predicate["metadata"] = extra_metadata

    return {
        "_type": IN_TOTO_STATEMENT_TYPE,
        "subject": subjects,
        "predicateType": MITNC_PREDICATE_TYPE,
        "predicate": predicate,
    }


def write_in_toto_statement(statement: Dict[str, Any], out_path: pathlib.Path) -> pathlib.Path:
    """Write canonical sorted JSON in-toto v1 statement to disk."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(statement, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out_path
