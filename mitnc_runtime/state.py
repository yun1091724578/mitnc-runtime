"""
Local Sovereign Task State Store & Checkpoint Journal.

Persists task goals, checkpoints, workspace diffs, test outcomes, and committed
side-effect idempotency keys strictly inside the developer's local workspace
(.mitnc-runtime/tasks/<task_id>.json). Eliminates cloud session lock-in so any
non-Claude model can resume mid-task from the last verified checkpoint.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
import uuid
from typing import Any, Dict, List, Optional, Sequence

from .policy import DataClassification, NoClaudePolicy


@dataclasses.dataclass
class Checkpoint:
    """Single immutable step recorded in the local task journal."""

    step: int
    timestamp: str
    provider: str
    model: str
    summary: str
    test_status: str = "UNKNOWN"
    patch_diff: str = ""
    files_touched: List[str] = dataclasses.field(default_factory=list)
    side_effect_keys: List[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class SovereignTask:
    """Portable, vendor-neutral task state owned locally by the developer."""

    schema: str
    task_id: str
    goal: str
    repo_root: str
    base_commit: str
    data_classification: str
    status: str
    active_provider: str
    active_model: str
    created_at: str
    updated_at: str
    checkpoints: List[Checkpoint] = dataclasses.field(default_factory=list)
    committed_side_effects: List[str] = dataclasses.field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "task_id": self.task_id,
            "goal": self.goal,
            "repo_root": self.repo_root,
            "base_commit": self.base_commit,
            "data_classification": self.data_classification,
            "status": self.status,
            "active_provider": self.active_provider,
            "active_model": self.active_model,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "checkpoints": [dataclasses.asdict(c) for c in self.checkpoints],
            "committed_side_effects": list(self.committed_side_effects),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SovereignTask":
        checkpoints = [Checkpoint(**c) for c in data.get("checkpoints", [])]
        return cls(
            schema=data["schema"],
            task_id=data["task_id"],
            goal=data["goal"],
            repo_root=data["repo_root"],
            base_commit=data.get("base_commit", "HEAD"),
            data_classification=data.get("data_classification", DataClassification.PUBLIC.value),
            status=data.get("status", "OPEN"),
            active_provider=data.get("active_provider", ""),
            active_model=data.get("active_model", ""),
            created_at=data["created_at"],
            updated_at=data["updated_at"],
            checkpoints=checkpoints,
            committed_side_effects=list(data.get("committed_side_effects", [])),
        )


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class LocalStateStore:
    """File-backed local task store under <workspace>/.mitnc-runtime/tasks/."""

    def __init__(
        self,
        workspace: pathlib.Path,
        policy: Optional[NoClaudePolicy] = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.tasks_dir = self.workspace / ".mitnc-runtime" / "tasks"
        self.policy = policy or NoClaudePolicy()

    def _task_path(self, task_id: str) -> pathlib.Path:
        safe_id = pathlib.Path(task_id).name
        if safe_id != task_id or not safe_id:
            raise ValueError(f"Invalid task_id: {task_id!r}")
        return self.tasks_dir / f"{safe_id}.json"

    def save(self, task: SovereignTask) -> pathlib.Path:
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        path = self._task_path(task.task_id)
        path.write_text(json.dumps(task.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def load(self, task_id: str) -> SovereignTask:
        path = self._task_path(task_id)
        if not path.is_file():
            raise FileNotFoundError(f"Task not found: {task_id!r}")
        return SovereignTask.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def list_tasks(self) -> List[SovereignTask]:
        if not self.tasks_dir.exists():
            return []
        return [
            SovereignTask.from_dict(json.loads(p.read_text(encoding="utf-8")))
            for p in sorted(self.tasks_dir.glob("*.json"))
        ]

    def create_task(
        self,
        *,
        goal: str,
        base_commit: str = "HEAD",
        classification: DataClassification = DataClassification.PUBLIC,
        task_id: Optional[str] = None,
    ) -> SovereignTask:
        now = _utc_now()
        tid = task_id or f"task-{uuid.uuid4().hex[:10]}"
        task = SovereignTask(
            schema="mitnc-runtime-task/v1",
            task_id=tid,
            goal=goal,
            repo_root=str(self.workspace),
            base_commit=base_commit,
            data_classification=classification.value,
            status="OPEN",
            active_provider="",
            active_model="",
            created_at=now,
            updated_at=now,
        )
        self.save(task)
        return task

    def record_checkpoint(
        self,
        task_id: str,
        *,
        provider: str,
        model: str,
        summary: str,
        endpoint: Optional[str] = None,
        is_contracted_zdr: bool = False,
        test_status: str = "UNKNOWN",
        patch_diff: str = "",
        files_touched: Optional[Sequence[str]] = None,
        side_effect_keys: Optional[Sequence[str]] = None,
        mark_completed: bool = False,
    ) -> Checkpoint:
        """Validate provider against NoClaudePolicy and append a verified checkpoint."""
        task = self.load(task_id)
        classification = DataClassification(task.data_classification)
        self.policy.check_inference(
            provider=provider,
            model=model,
            endpoint=endpoint,
            classification=classification,
            is_contracted_zdr=is_contracted_zdr,
        )

        keys = list(side_effect_keys or [])
        cp = Checkpoint(
            step=len(task.checkpoints) + 1,
            timestamp=_utc_now(),
            provider=provider,
            model=model,
            summary=summary,
            test_status=test_status,
            patch_diff=patch_diff,
            files_touched=list(files_touched or []),
            side_effect_keys=keys,
        )
        task.checkpoints.append(cp)
        for key in keys:
            if key not in task.committed_side_effects:
                task.committed_side_effects.append(key)
        task.active_provider = provider
        task.active_model = model
        task.updated_at = cp.timestamp
        if mark_completed:
            task.status = "COMPLETED"
        self.save(task)
        return cp

    def switch_provider_and_compile_context(
        self,
        task_id: str,
        *,
        new_provider: str,
        new_model: str,
        endpoint: Optional[str] = None,
        is_contracted_zdr: bool = False,
    ) -> Dict[str, Any]:
        """
        Switch to any compliant non-Claude provider mid-task and compile a portable,
        provider-agnostic resume payload from the local checkpoint journal.
        """
        task = self.load(task_id)
        classification = DataClassification(task.data_classification)
        self.policy.check_inference(
            provider=new_provider,
            model=new_model,
            endpoint=endpoint,
            classification=classification,
            is_contracted_zdr=is_contracted_zdr,
        )

        previous_provider = task.active_provider
        previous_model = task.active_model
        task.active_provider = new_provider
        task.active_model = new_model
        task.updated_at = _utc_now()
        self.save(task)

        return {
            "task_id": task.task_id,
            "goal": task.goal,
            "base_commit": task.base_commit,
            "data_classification": task.data_classification,
            "switched_from": {"provider": previous_provider, "model": previous_model},
            "switched_to": {"provider": new_provider, "model": new_model},
            "completed_steps": len(task.checkpoints),
            "committed_side_effects_do_not_repeat": list(task.committed_side_effects),
            "checkpoint_history": [
                {
                    "step": cp.step,
                    "provider": cp.provider,
                    "model": cp.model,
                    "summary": cp.summary,
                    "test_status": cp.test_status,
                    "files_touched": cp.files_touched,
                }
                for cp in task.checkpoints
            ],
            "latest_patch_diff": task.checkpoints[-1].patch_diff if task.checkpoints else "",
        }
