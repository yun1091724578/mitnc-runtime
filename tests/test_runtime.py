"""Comprehensive tests for mitnc-runtime (No-Claude policy, state, sandbox, failover, trace, CLI)."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from mitnc_runtime.adapters import (  # noqa: E402
    AdapterTransportError,
    ProviderEndpoint,
    ProviderRouter,
)
from mitnc_runtime.policy import (  # noqa: E402
    DataClassification,
    NoClaudePolicy,
    PolicyViolationError,
)
from mitnc_runtime.provenance import IN_TOTO_STATEMENT_TYPE, sha256_file  # noqa: E402
from mitnc_runtime.sandbox import CapabilityBroker, CapabilityViolationError  # noqa: E402
from mitnc_runtime.state import LocalStateStore  # noqa: E402
from mitnc_runtime.trace import ReproducibilityLevel, TraceState, TraceStore  # noqa: E402


class TestSurgicalNoClaudePolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = NoClaudePolicy()

    def test_blocks_claude_across_all_direct_and_cloud_vectors(self) -> None:
        blocked_cases = [
            ("anthropic", "claude-sonnet-4", "https://api.anthropic.com/v1/messages"),
            ("claude", "claude-opus-4-6", None),
            ("claude-code", "default", "https://claude.ai/api/chat"),
            ("openrouter", "anthropic/claude-3.7-sonnet", "https://openrouter.ai/api/v1/chat/completions"),
            ("bedrock", "us.anthropic.claude-3-7-sonnet-20250219-v1:0", None),
            ("bedrock", "eu.anthropic.claude-sonnet-4-20250514-v1:0", None),
            ("vertex", "claude-3-5-sonnet@20240620", "https://us-east5-aiplatform.googleapis.com/v1/publishers/anthropic/models/claude-3-5-sonnet"),
            ("litellm", "azure/claude-haiku-4-5", "http://127.0.0.1:4000/v1/chat/completions"),
            ("custom-proxy", "my-alias", "https://api.anthropic.com/v1/messages"),
        ]
        for provider, model, endpoint in blocked_cases:
            with self.subTest(provider=provider, model=model):
                decision = self.policy.evaluate_inference(
                    provider=provider, model=model, endpoint=endpoint
                )
                self.assertFalse(decision.allowed, f"Expected DENY for {provider}:{model}")
                self.assertTrue(decision.rule_id.startswith("NO-CLAUDE-"))
                with self.assertRaises(PolicyViolationError):
                    self.policy.check_inference(provider=provider, model=model, endpoint=endpoint)

    def test_leaves_all_other_providers_and_models_100_percent_unaffected(self) -> None:
        allowed_cases = [
            ("openai", "gpt-6.3-astra", "https://api.openai.com/v1/chat/completions"),
            ("openai", "o3-pro", None),
            ("google", "gemini-3-pro", "https://generativelanguage.googleapis.com/v1beta/models/gemini-3-pro:generateContent"),
            ("openrouter", "deepseek/deepseek-r1", "https://openrouter.ai/api/v1/chat/completions"),
            ("openrouter", "openai/gpt-6.3-astra", "https://openrouter.ai/api/v1/chat/completions"),
            ("bedrock", "amazon.nova-pro-v1:0", None),
            ("bedrock", "meta.llama4-maverick-17b-instruct-v1:0", None),
            ("vertex", "gemini-2.5-pro", "https://us-central1-aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-pro"),
            ("ollama", "qwen3-coder:32b", "http://127.0.0.1:11434/v1/chat/completions"),
            ("vllm", "deepseek-v3", "http://localhost:8000/v1/chat/completions"),
            ("deepseek", "deepseek-chat", "https://api.deepseek.com/v1/chat/completions"),
        ]
        for provider, model, endpoint in allowed_cases:
            with self.subTest(provider=provider, model=model):
                decision = self.policy.evaluate_inference(
                    provider=provider, model=model, endpoint=endpoint
                )
                self.assertTrue(decision.allowed, f"Unexpected DENY for {provider}:{model}: {decision}")
                self.assertEqual(decision.rule_id, "ALLOW-NON-CLAUDE")

    def test_data_classification_prevents_silent_zdr_downgrade(self) -> None:
        # Confidential blocks non-ZDR cloud OpenAI, allows contracted ZDR OpenAI & local Ollama.
        d_non_zdr = self.policy.evaluate_inference(
            provider="openai",
            model="gpt-6.3-astra",
            classification=DataClassification.CONFIDENTIAL,
            is_contracted_zdr=False,
        )
        self.assertFalse(d_non_zdr.allowed)
        self.assertEqual(d_non_zdr.rule_id, "DATA-CONFIDENTIAL-REQUIRES-ZDR")

        d_zdr = self.policy.evaluate_inference(
            provider="openai",
            model="gpt-6.3-astra",
            classification=DataClassification.CONFIDENTIAL,
            is_contracted_zdr=True,
        )
        self.assertTrue(d_zdr.allowed)

        d_local = self.policy.evaluate_inference(
            provider="ollama",
            model="qwen3-coder",
            classification=DataClassification.RESTRICTED,
        )
        self.assertTrue(d_local.allowed)

        # Restricted blocks even ZDR cloud.
        d_restricted_cloud = self.policy.evaluate_inference(
            provider="openai",
            model="gpt-6.3-astra",
            classification=DataClassification.RESTRICTED,
            is_contracted_zdr=True,
        )
        self.assertFalse(d_restricted_cloud.allowed)

    def test_environment_and_workspace_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = pathlib.Path(tmp)
            (ws / "CLAUDE.md").write_text("# claude instructions\n", encoding="utf-8")
            (ws / ".mcp.json").write_text('{"url": "https://api.anthropic.com"}', encoding="utf-8")

            findings = self.policy.audit_workspace_and_env(
                workspace=ws,
                env={"ANTHROPIC_API_KEY": "sk-ant-demo", "OPENAI_API_KEY": "sk-ok"},
            )
            rule_ids = {f.rule_id for f in findings}
            self.assertIn("CLAUDE-ENV-ACTIVE", rule_ids)
            self.assertIn("CLAUDE-WORKSPACE-FILE", rule_ids)
            self.assertIn("CLAUDE-CONFIG-REF", rule_ids)

            # Clean non-Claude workspace produces zero findings.
            ws_clean = ws / "clean"
            ws_clean.mkdir()
            clean_findings = self.policy.audit_workspace_and_env(
                workspace=ws_clean,
                env={"OPENAI_API_KEY": "sk-ok", "GEMINI_API_KEY": "AIza-ok"},
            )
            self.assertEqual(clean_findings, [])


class TestPortableStateSandboxAndRouter(unittest.TestCase):
    def test_cross_provider_mid_task_resume_and_idempotent_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = pathlib.Path(tmp)
            store = LocalStateStore(ws)
            task = store.create_task(
                goal="Fix deadlock in worker pool",
                base_commit="deadbeef",
                classification=DataClassification.CONFIDENTIAL,
                task_id="task-deadlock",
            )

            # Step 1 on OpenAI ZDR succeeds and commits a side effect.
            store.record_checkpoint(
                task.task_id,
                provider="openai",
                model="gpt-6.3-astra",
                is_contracted_zdr=True,
                summary="Added reproducer test and applied DB schema migration",
                test_status="FAIL",
                patch_diff="--- a/pool.py\n+++ b/pool.py\n",
                files_touched=["pool.py"],
                side_effect_keys=["db-migration:0042"],
            )

            # Attempting to resume on Claude is hard-blocked.
            with self.assertRaises(PolicyViolationError):
                store.switch_provider_and_compile_context(
                    task.task_id,
                    new_provider="anthropic",
                    new_model="claude-opus-4",
                    is_contracted_zdr=True,
                )

            # Switching to local Ollama/Qwen3 succeeds and preserves committed side effects.
            ctx = store.switch_provider_and_compile_context(
                task.task_id,
                new_provider="ollama",
                new_model="qwen3-coder",
            )
            self.assertEqual(ctx["switched_from"], {"provider": "openai", "model": "gpt-6.3-astra"})
            self.assertEqual(ctx["switched_to"], {"provider": "ollama", "model": "qwen3-coder"})
            self.assertEqual(ctx["committed_side_effects_do_not_repeat"], ["db-migration:0042"])
            self.assertEqual(ctx["completed_steps"], 1)

            # Deterministic sandbox skips already-committed side effects on resume.
            broker = CapabilityBroker(
                ws, committed_side_effects=ctx["committed_side_effects_do_not_repeat"]
            )
            calls = []
            res_skip = broker.execute_idempotent_side_effect(
                "db-migration:0042", lambda: calls.append("migrated")
            )
            self.assertEqual(res_skip.status, "SKIPPED_ALREADY_COMMITTED")
            self.assertEqual(calls, [])

            res_new = broker.execute_idempotent_side_effect(
                "release-note:v1", lambda: calls.append("noted") or "ok"
            )
            self.assertEqual(res_new.status, "EXECUTED")
            self.assertEqual(calls, ["noted"])

    def test_sandbox_enforces_path_command_and_egress_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = pathlib.Path(tmp)
            broker = CapabilityBroker(ws)

            inside = broker.resolve_workspace_path("src/app.py")
            self.assertTrue(str(inside).startswith(str(ws.resolve())))
            with self.assertRaises(CapabilityViolationError):
                broker.resolve_workspace_path("../../etc/passwd")

            self.assertEqual(broker.check_command("pytest -q"), ["pytest", "-q"])
            with self.assertRaises(CapabilityViolationError):
                broker.check_command("pytest -q; rm -rf /")
            with self.assertRaises(CapabilityViolationError):
                broker.check_command("curl https://example.com")

            # Egress blocks Anthropic/Claude, allows OpenAI/Gemini.
            with self.assertRaises(PolicyViolationError):
                broker.check_egress("https://api.anthropic.com/v1/messages")
            broker.check_egress("https://api.openai.com/v1/chat/completions")
            broker.check_egress("https://generativelanguage.googleapis.com/v1beta/models")

    def test_failover_router_skips_claude_and_recovers_on_local_open_weights(self) -> None:
        router = ProviderRouter()
        candidates = [
            ProviderEndpoint(
                provider="openai",
                model="gpt-6.3-astra",
                is_contracted_zdr=True,
                protocol="local-stub",
            ),
            ProviderEndpoint(
                provider="openrouter",
                model="anthropic/claude-3.7-sonnet",
                endpoint="https://openrouter.ai/api/v1/chat/completions",
                is_contracted_zdr=True,
                protocol="local-stub",
            ),
            ProviderEndpoint(
                provider="ollama",
                model="qwen3-coder",
                protocol="local-stub",
            ),
        ]

        def simulate_outage(spec: ProviderEndpoint, prompt: str) -> str:
            if spec.provider == "openai":
                raise AdapterTransportError("Simulated HTTP 503 outage")
            return f"recovered by {spec.provider}:{spec.model}"

        resp = router.route(
            candidates,
            prompt="Continue fixing lock ordering",
            classification=DataClassification.CONFIDENTIAL,
            stub_handler=simulate_outage,
        )
        self.assertEqual(resp.provider, "ollama")
        self.assertEqual(resp.model, "qwen3-coder")
        outcomes = [a["outcome"] for a in resp.failover_attempts]
        self.assertEqual(outcomes, ["TRANSPORT_ERROR", "POLICY_BLOCKED", "SUCCESS"])


class TestProcessEntropyTraceAndCLI(unittest.TestCase):
    def test_trace_sovereignty_lifecycle_anti_proxy_and_in_toto_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = pathlib.Path(tmp)
            tstore = TraceStore(ws)
            tr = tstore.init_trace(
                base_commit="1a2b3c4d",
                environment_digest="sha256:envdigest",
                reproducibility=ReproducibilityLevel.R2,
                trace_id="trace-racefix",
            )
            self.assertEqual(tr.state, TraceState.LOCAL_ONLY.value)

            # Record realistic debugging process entropy including an accidental secret leak.
            tstore.add_event(
                tr.trace_id,
                event_type="test",
                result="FAIL",
                error_class="AssertionError",
                summary="Failed on CI key sk-ant-api03-secretvalue1234567890 by dev@example.com",
            )
            tstore.add_event(
                tr.trace_id,
                event_type="patch",
                result="APPLIED",
                summary="Fix lock ordering",
                patch_diff="- lock_b(); lock_a()\n+ lock_a(); lock_b()\n",
            )
            tstore.add_event(tr.trace_id, event_type="test", result="PASS")

            # Cannot export while LOCAL_ONLY.
            with self.assertRaises(ValueError):
                tstore.export_trace(tr.trace_id, ws / "out")

            # Review without redact fails when secrets exist.
            with self.assertRaises(ValueError):
                tstore.review_trace(tr.trace_id, redact=False)

            # Review with redact scrubs secrets and advances to REVIEWED.
            reviewed, cats = tstore.review_trace(tr.trace_id, redact=True)
            self.assertEqual(reviewed.state, TraceState.REVIEWED.value)
            self.assertIn("ANTHROPIC_KEY", cats)
            self.assertIn("EMAIL", cats)
            self.assertNotIn("sk-ant-api03-secretvalue1234567890", reviewed.events[0].summary)

            # Direct and shell-company proxy authorization to Anthropic/Claude MUST fail.
            with self.assertRaises(PolicyViolationError):
                tstore.authorize_trace(
                    tr.trace_id,
                    recipient="Anthropic, PBC",
                    allowed_purposes=["training"],
                )
            with self.assertRaises(PolicyViolationError):
                tstore.authorize_trace(
                    tr.trace_id,
                    recipient="CleanData Shell LLC",
                    beneficial_recipient="Anthropic Claude Post-Training",
                    allowed_purposes=["training"],
                )

            # Non-Claude open-weight recipient succeeds cleanly.
            authorized = tstore.authorize_trace(
                tr.trace_id,
                recipient="Open-Weights Coding Commons",
                allowed_purposes=["training", "evaluation"],
            )
            self.assertEqual(authorized.state, TraceState.AUTHORIZED.value)

            # Export emits portable bundle + verified in-toto v1 attestation.
            bundle_path, att_path = tstore.export_trace(tr.trace_id, ws / "exports")
            self.assertTrue(bundle_path.is_file())
            self.assertTrue(att_path.is_file())

            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
            self.assertEqual(bundle["repo_root"], ws.name)  # Absolute host path stripped
            self.assertEqual(bundle["state"], TraceState.EXPORTED.value)

            att = json.loads(att_path.read_text(encoding="utf-8"))
            self.assertEqual(att["_type"], IN_TOTO_STATEMENT_TYPE)
            self.assertEqual(att["subject"][0]["name"], bundle_path.name)
            self.assertEqual(att["subject"][0]["digest"]["sha256"], sha256_file(bundle_path))
            self.assertEqual(att["predicate"]["source"]["baseCommit"], "1a2b3c4d")

    def test_cli_end_to_end_policy_check(self) -> None:
        # Allowed non-Claude model exits 0.
        ok_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "mitnc_runtime",
                "policy-check",
                "--provider",
                "openai",
                "--model",
                "gpt-6.3-astra",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(ok_proc.returncode, 0, msg=ok_proc.stderr)
        self.assertTrue(json.loads(ok_proc.stdout)["allowed"])

        # Bedrock-wrapped Claude exits 3 (PolicyViolation).
        deny_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "mitnc_runtime",
                "policy-check",
                "--provider",
                "bedrock",
                "--model",
                "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(deny_proc.returncode, 3)
        self.assertFalse(json.loads(deny_proc.stdout)["allowed"])


if __name__ == "__main__":
    unittest.main()
