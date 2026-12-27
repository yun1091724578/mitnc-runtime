"""Command-line interface for mitnc-runtime (Local Agent Runtime + mitnc trace)."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Optional, Sequence

from .policy import DataClassification, NoClaudePolicy, PolicyViolationError
from .state import LocalStateStore
from .trace import ReproducibilityLevel, TraceStore


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mitnc-runtime",
        description=(
            "Local sovereign agent runtime & Process Entropy ledger with surgical "
            "No-Claude enforcement (other providers unaffected)."
        ),
    )
    parser.add_argument(
        "--workspace",
        type=pathlib.Path,
        default=pathlib.Path.cwd(),
        help="Workspace root directory (default: cwd).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # policy-check
    p_pol = sub.add_parser("policy-check", help="Check whether a provider/model/endpoint is allowed.")
    p_pol.add_argument("--provider", required=True)
    p_pol.add_argument("--model", required=True)
    p_pol.add_argument("--endpoint", default=None)
    p_pol.add_argument(
        "--classification",
        choices=[c.value for c in DataClassification],
        default=DataClassification.PUBLIC.value,
    )
    p_pol.add_argument("--zdr", action="store_true", help="Mark endpoint as contracted ZDR.")

    # audit-env
    sub.add_parser("audit-env", help="Audit env vars & workspace configs for active Claude leaks.")

    # task-create
    p_tc = sub.add_parser("task-create", help="Create a portable local sovereign task.")
    p_tc.add_argument("--goal", required=True)
    p_tc.add_argument("--base-commit", default="HEAD")
    p_tc.add_argument(
        "--classification",
        choices=[c.value for c in DataClassification],
        default=DataClassification.PUBLIC.value,
    )
    p_tc.add_argument("--task-id", default=None)

    # task-step
    p_ts = sub.add_parser("task-step", help="Record a checkpoint under a non-Claude provider.")
    p_ts.add_argument("--task-id", required=True)
    p_ts.add_argument("--provider", required=True)
    p_ts.add_argument("--model", required=True)
    p_ts.add_argument("--endpoint", default=None)
    p_ts.add_argument("--zdr", action="store_true")
    p_ts.add_argument("--summary", required=True)
    p_ts.add_argument("--test-status", default="UNKNOWN")
    p_ts.add_argument("--patch-file", type=pathlib.Path, default=None)
    p_ts.add_argument("--file", dest="files", action="append", default=[])
    p_ts.add_argument("--side-effect-key", dest="side_effect_keys", action="append", default=[])
    p_ts.add_argument("--complete", action="store_true")

    # task-resume
    p_tr = sub.add_parser(
        "task-resume",
        help="Switch provider mid-task and emit portable resume context from local journal.",
    )
    p_tr.add_argument("--task-id", required=True)
    p_tr.add_argument("--provider", required=True)
    p_tr.add_argument("--model", required=True)
    p_tr.add_argument("--endpoint", default=None)
    p_tr.add_argument("--zdr", action="store_true")

    # trace-init
    p_ti = sub.add_parser("trace-init", help="Start a LOCAL_ONLY Process Entropy trace.")
    p_ti.add_argument("--base-commit", required=True)
    p_ti.add_argument("--env-digest", default="")
    p_ti.add_argument(
        "--reproducibility",
        choices=[r.value for r in ReproducibilityLevel],
        default=ReproducibilityLevel.R1.value,
    )
    p_ti.add_argument("--trace-id", default=None)

    # trace-event
    p_te = sub.add_parser("trace-event", help="Append a state transition event to a local trace.")
    p_te.add_argument("--trace-id", required=True)
    p_te.add_argument("--type", dest="event_type", required=True)
    p_te.add_argument("--result", required=True)
    p_te.add_argument("--summary", default="")
    p_te.add_argument("--error-class", default="")
    p_te.add_argument("--patch-file", type=pathlib.Path, default=None)

    # trace-review
    p_trev = sub.add_parser("trace-review", help="Scan/redact secrets (LOCAL_ONLY -> REVIEWED).")
    p_trev.add_argument("--trace-id", required=True)
    p_trev.add_argument("--redact", action="store_true")

    # trace-authorize
    p_ta = sub.add_parser(
        "trace-authorize",
        help="Authorize reviewed trace for a non-Claude recipient (REVIEWED -> AUTHORIZED).",
    )
    p_ta.add_argument("--trace-id", required=True)
    p_ta.add_argument("--recipient", required=True)
    p_ta.add_argument("--controlling-entity", default=None)
    p_ta.add_argument("--beneficial-recipient", default=None)
    p_ta.add_argument("--purpose", dest="purposes", action="append", required=True)

    # trace-export
    p_texp = sub.add_parser(
        "trace-export",
        help="Export authorized trace bundle + in-toto v1 provenance attestation.",
    )
    p_texp.add_argument("--trace-id", required=True)
    p_texp.add_argument("--out", type=pathlib.Path, required=True)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    policy = NoClaudePolicy()
    ws = args.workspace.resolve()

    try:
        if args.cmd == "policy-check":
            decision = policy.evaluate_inference(
                provider=args.provider,
                model=args.model,
                endpoint=args.endpoint,
                classification=DataClassification(args.classification),
                is_contracted_zdr=args.zdr,
            )
            print(json.dumps(decision.__dict__, indent=2))
            return 0 if decision.allowed else 3

        if args.cmd == "audit-env":
            findings = policy.audit_workspace_and_env(workspace=ws)
            print(json.dumps([f.__dict__ for f in findings], indent=2))
            return 1 if any(f.severity == "WARN" for f in findings) else 0

        if args.cmd == "task-create":
            store = LocalStateStore(ws, policy)
            task = store.create_task(
                goal=args.goal,
                base_commit=args.base_commit,
                classification=DataClassification(args.classification),
                task_id=args.task_id,
            )
            print(json.dumps(task.to_dict(), indent=2))
            return 0

        if args.cmd == "task-step":
            store = LocalStateStore(ws, policy)
            diff_text = args.patch_file.read_text(encoding="utf-8") if args.patch_file else ""
            cp = store.record_checkpoint(
                args.task_id,
                provider=args.provider,
                model=args.model,
                endpoint=args.endpoint,
                is_contracted_zdr=args.zdr,
                summary=args.summary,
                test_status=args.test_status,
                patch_diff=diff_text,
                files_touched=args.files,
                side_effect_keys=args.side_effect_keys,
                mark_completed=args.complete,
            )
            print(json.dumps(cp.__dict__, indent=2))
            return 0

        if args.cmd == "task-resume":
            store = LocalStateStore(ws, policy)
            payload = store.switch_provider_and_compile_context(
                args.task_id,
                new_provider=args.provider,
                new_model=args.model,
                endpoint=args.endpoint,
                is_contracted_zdr=args.zdr,
            )
            print(json.dumps(payload, indent=2))
            return 0

        if args.cmd == "trace-init":
            tstore = TraceStore(ws, policy)
            tr = tstore.init_trace(
                base_commit=args.base_commit,
                environment_digest=args.env_digest,
                reproducibility=ReproducibilityLevel(args.reproducibility),
                trace_id=args.trace_id,
            )
            print(json.dumps(tr.to_dict(), indent=2))
            return 0

        if args.cmd == "trace-event":
            tstore = TraceStore(ws, policy)
            diff_text = args.patch_file.read_text(encoding="utf-8") if args.patch_file else ""
            ev = tstore.add_event(
                args.trace_id,
                event_type=args.event_type,
                result=args.result,
                summary=args.summary,
                error_class=args.error_class,
                patch_diff=diff_text,
            )
            print(json.dumps(ev.__dict__, indent=2))
            return 0

        if args.cmd == "trace-review":
            tstore = TraceStore(ws, policy)
            tr, found = tstore.review_trace(args.trace_id, redact=args.redact)
            print(
                json.dumps(
                    {
                        "trace_id": tr.trace_id,
                        "state": tr.state,
                        "detected_categories": found,
                        "redactions_applied": tr.redactions_applied,
                    },
                    indent=2,
                )
            )
            return 0

        if args.cmd == "trace-authorize":
            tstore = TraceStore(ws, policy)
            tr = tstore.authorize_trace(
                args.trace_id,
                recipient=args.recipient,
                controlling_entity=args.controlling_entity,
                beneficial_recipient=args.beneficial_recipient,
                allowed_purposes=args.purposes,
            )
            print(json.dumps({"trace_id": tr.trace_id, "state": tr.state, "authorization": tr.authorization}, indent=2))
            return 0

        if args.cmd == "trace-export":
            tstore = TraceStore(ws, policy)
            bundle, att = tstore.export_trace(args.trace_id, args.out)
            print(json.dumps({"bundle": str(bundle), "in_toto_attestation": str(att)}, indent=2))
            return 0

    except PolicyViolationError as exc:
        print(
            json.dumps(
                {"error": "PolicyViolationError", "rule_id": exc.rule_id, "reason": exc.reason, "target": exc.target},
                indent=2,
            ),
            file=sys.stderr,
        )
        return 3
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
