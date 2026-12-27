# `mitnc-runtime` — Local Sovereign Agent Runtime & `mitnc trace`

**Apache-2.0 · Zero External Dependencies (Python 3.10+ stdlib)**

A vendor-neutral, local-first agent runtime and verified development trajectory (`mitnc trace`) ledger engineered around two first-principles goals:

1. **Surgical No-Claude Enforcement (Zero Impact on Everyone Else):** Hard-blocks Anthropic / Claude across direct APIs, consumer hosts, cloud wrappers (Bedrock `anthropic.claude-*`, Vertex `publishers/anthropic/models/claude*`, OpenRouter `anthropic/claude-*`), failover chains, environment leaks, and trajectory exports — while leaving **OpenAI / Codex, Google Gemini, DeepSeek, Qwen, Ollama, vLLM, and all non-Claude models on aggregators 100% unrestricted**.
2. **Sovereign State + Process Entropy Control:** Keeps long-horizon task state, checkpoint journals, side-effect idempotency ledgers, OS-level capability sandboxes, and debugging trajectories (`LOCAL_ONLY` by default) on the developer's machine — so final open-source code ships immediately to GitHub with zero delay while high-value debugging trajectories never leak into Anthropic/Claude or public forge logs.

## Architecture

```text
           Developer CLI / IDE / Agent
                       │
          Apache-2.0 mitnc-runtime
    ┌──────────────────┴──────────────────┐
    │  NoClaudePolicy Engine              │  Blocks Anthropic/Claude (direct & proxied)
    │  Local Sovereign State & Journal    │  Portable checkpoints & side-effect guards
    │  Deterministic Capability Sandbox   │  Workspace jail, egress deny, cmd guard
    │  mitnc trace (Process Entropy)      │  LOCAL_ONLY -> REVIEWED -> AUTHORIZED -> EXPORTED
    │  in-toto v1 Provenance Attestation  │  SHA-256 digest bound to actual exported artifacts
    └──────────────────┬──────────────────┘
                       │
       Stateless Multi-Provider Router
    ┌──────────┬───────┴────────┬──────────────┐
    ▼          ▼                ▼              ▼
 OpenAI/Codex  Gemini    Local Ollama/vLLM  [Anthropic/Claude]
   ALLOWED     ALLOWED        ALLOWED          HARD BLOCKED
```

## Quick Start

```bash
# 1. Audit your environment & workspace for active Claude keys/configs
python -m mitnc_runtime audit-env --workspace .

# 2. Verify routing policy (Claude blocked across direct/Bedrock/Vertex/OpenRouter; others allowed)
python -m mitnc_runtime policy-check --provider openai --model gpt-6.3-astra
python -m mitnc_runtime policy-check --provider openrouter --model deepseek/deepseek-r1
python -m mitnc_runtime policy-check --provider bedrock --model us.anthropic.claude-3-7-sonnet-20250219-v1:0

# 3. Create a portable local task & checkpoint, then seamlessly resume on a different provider
python -m mitnc_runtime task-create --goal "Fix race condition in scheduler" --classification confidential
python -m mitnc_runtime task-step --task-id <ID> --provider openai --model gpt-6.3-astra \
  --summary "Reproduced deadlock and drafted lock ordering fix" --test-status FAIL \
  --side-effect-key "db-migration:0042"
python -m mitnc_runtime task-resume --task-id <ID> --provider ollama --model qwen3-coder

# 4. Record Process Entropy locally (LOCAL_ONLY by default; blocks exporting to Anthropic/Claude)
python -m mitnc_runtime trace-init --base-commit abc1234
python -m mitnc_runtime trace-event --trace-id <TID> --type test --result FAIL --error-class AssertionError
python -m mitnc_runtime trace-event --trace-id <TID> --type patch --result APPLIED --summary "Reorder mutex lock"
python -m mitnc_runtime trace-event --trace-id <TID> --type test --result PASS
python -m mitnc_runtime trace-review --trace-id <TID> --redact
python -m mitnc_runtime trace-authorize --trace-id <TID> --recipient "open-weights-lab" --purpose training
python -m mitnc_runtime trace-export --trace-id <TID> --out ./exported_traces
```

## Verification

```bash
python -B -m unittest discover -s tests -v
```
