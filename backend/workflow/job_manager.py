"""SQLite-Backed Studio Control Plane Store & Workflow State Machine (Master Plan §2.2, §3.2, §8.4, P1-07).

Implements:
- Exact §3.2 state machine:
  `CREATED -> PLANNING -> ASSET_RESOLVING -> COMPILING -> SCENE_BUILDING -> PREVIEW_RENDERING
   -> REVIEW -> FINAL_RENDERING -> COMPOSITING -> COMPLETED`
  plus `REVISION_REQUESTED`, `BLOCKED`, `FAILED`, `CANCELLED`.
- Idempotent operations keyed by `(project_id, revision_id, stage, input_hash)` or HTTP `Idempotency-Key`.
- Persistent `Project`, `ProjectRevision`, `Job`, `ReviewDecision`, `AuditEvent`, and `Telemetry` records.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class WorkflowState(str, Enum):
    CREATED = "CREATED"
    PLANNING = "PLANNING"
    ASSET_RESOLVING = "ASSET_RESOLVING"
    COMPILING = "COMPILING"
    SCENE_BUILDING = "SCENE_BUILDING"
    PREVIEW_RENDERING = "PREVIEW_RENDERING"
    REVIEW = "REVIEW"
    REVISION_REQUESTED = "REVISION_REQUESTED"
    FINAL_RENDERING = "FINAL_RENDERING"
    COMPOSITING = "COMPOSITING"
    COMPLETED = "COMPLETED"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


ALLOWED_TRANSITIONS: Dict[str, set[str]] = {
    WorkflowState.CREATED.value: {WorkflowState.PLANNING.value, WorkflowState.COMPILING.value, WorkflowState.CANCELLED.value},
    WorkflowState.PLANNING.value: {WorkflowState.ASSET_RESOLVING.value, WorkflowState.COMPILING.value, WorkflowState.BLOCKED.value, WorkflowState.FAILED.value},
    WorkflowState.ASSET_RESOLVING.value: {WorkflowState.COMPILING.value, WorkflowState.BLOCKED.value, WorkflowState.FAILED.value},
    WorkflowState.COMPILING.value: {WorkflowState.SCENE_BUILDING.value, WorkflowState.PREVIEW_RENDERING.value, WorkflowState.FINAL_RENDERING.value, WorkflowState.REVIEW.value, WorkflowState.BLOCKED.value, WorkflowState.FAILED.value},
    WorkflowState.SCENE_BUILDING.value: {WorkflowState.PREVIEW_RENDERING.value, WorkflowState.FINAL_RENDERING.value, WorkflowState.FAILED.value, WorkflowState.BLOCKED.value},
    WorkflowState.PREVIEW_RENDERING.value: {WorkflowState.REVIEW.value, WorkflowState.COMPOSITING.value, WorkflowState.COMPLETED.value, WorkflowState.BLOCKED.value, WorkflowState.FAILED.value},
    WorkflowState.REVIEW.value: {WorkflowState.REVISION_REQUESTED.value, WorkflowState.FINAL_RENDERING.value, WorkflowState.PREVIEW_RENDERING.value, WorkflowState.COMPLETED.value, WorkflowState.COMPILING.value},
    WorkflowState.REVISION_REQUESTED.value: {WorkflowState.PLANNING.value, WorkflowState.COMPILING.value, WorkflowState.PREVIEW_RENDERING.value, WorkflowState.BLOCKED.value},
    WorkflowState.FINAL_RENDERING.value: {WorkflowState.COMPOSITING.value, WorkflowState.COMPLETED.value, WorkflowState.FAILED.value, WorkflowState.BLOCKED.value},
    WorkflowState.COMPOSITING.value: {WorkflowState.COMPLETED.value, WorkflowState.REVIEW.value, WorkflowState.FAILED.value},
    WorkflowState.COMPLETED.value: {WorkflowState.REVISION_REQUESTED.value, WorkflowState.COMPILING.value, WorkflowState.PREVIEW_RENDERING.value, WorkflowState.FINAL_RENDERING.value},
    WorkflowState.BLOCKED.value: {WorkflowState.PLANNING.value, WorkflowState.COMPILING.value, WorkflowState.REVISION_REQUESTED.value, WorkflowState.CANCELLED.value},
    WorkflowState.FAILED.value: {WorkflowState.PLANNING.value, WorkflowState.COMPILING.value, WorkflowState.PREVIEW_RENDERING.value, WorkflowState.FINAL_RENDERING.value},
    WorkflowState.CANCELLED.value: set(),
}


class StudioRepository:
    """Thread-safe SQLite repository for Projects, Revisions, Jobs, Reviews, Idempotency & Telemetry."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    project_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    state TEXT NOT NULL,
                    current_revision INTEGER NOT NULL DEFAULT 0,
                    brief_json TEXT,
                    vsdl_yaml TEXT,
                    shot_hashes_json TEXT,
                    repair_rounds INTEGER NOT NULL DEFAULT 0,
                    archived INTEGER NOT NULL DEFAULT 0,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS project_revisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    brief_json TEXT,
                    vsdl_yaml TEXT,
                    shot_hashes_json TEXT,
                    agent_trace_json TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(project_id, revision)
                );
                CREATE TABLE IF NOT EXISTS studio_jobs (
                    job_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    stage TEXT NOT NULL,
                    input_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress REAL NOT NULL DEFAULT 0.0,
                    message TEXT NOT NULL DEFAULT '',
                    failure_class TEXT,
                    error TEXT,
                    result_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS shot_reviews (
                    review_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    shot_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    camera_override_json TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS idempotency_keys (
                    idem_key TEXT PRIMARY KEY,
                    endpoint TEXT NOT NULL,
                    payload_hash TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_projects_updated ON projects(updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_revisions_proj ON project_revisions(project_id, revision);
                CREATE INDEX IF NOT EXISTS idx_jobs_proj ON studio_jobs(project_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_audit_proj ON audit_events(project_id, id DESC);
                """
            )
            # Safe backward-compatible column migrations for existing `studio_v1.db` files
            existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(projects)").fetchall()}
            if "archived" not in existing_cols:
                conn.execute("ALTER TABLE projects ADD COLUMN archived INTEGER NOT NULL DEFAULT 0")
            if "tags_json" not in existing_cols:
                conn.execute("ALTER TABLE projects ADD COLUMN tags_json TEXT NOT NULL DEFAULT '[]'")

    def log_audit(self, project_id: Optional[str], event_type: str, payload: Dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO audit_events (project_id, event_type, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (project_id, event_type, json.dumps(payload, ensure_ascii=False), _utc_now()),
            )

    def check_idempotency(self, idem_key: Optional[str], endpoint: str, body_obj: Any) -> Optional[Dict[str, Any]]:
        if not idem_key:
            return None
        p_hash = hashlib.sha256(json.dumps(body_obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM idempotency_keys WHERE idem_key = ?", (idem_key,)).fetchone()
            if row is None:
                return None
            if row["payload_hash"] != p_hash or row["endpoint"] != endpoint:
                raise ValueError(f"Idempotency-Key {idem_key!r} reused with different payload/endpoint")
            resp = json.loads(row["response_json"])
            resp["idempotent_replay"] = True
            return resp

    def save_idempotency(self, idem_key: Optional[str], endpoint: str, body_obj: Any, response: Dict[str, Any]) -> None:
        if not idem_key:
            return
        p_hash = hashlib.sha256(json.dumps(body_obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO idempotency_keys (idem_key, endpoint, payload_hash, response_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (idem_key, endpoint, p_hash, json.dumps(response, ensure_ascii=False), _utc_now()),
            )

    def create_project(self, title: str, project_id: Optional[str] = None, brief: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        pid = project_id or f"proj_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        rev = 1 if brief else 0
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects (project_id, title, state, current_revision, brief_json, vsdl_yaml, shot_hashes_json, repair_rounds, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, NULL, '{}', 0, ?, ?)
                """,
                (pid, title, WorkflowState.CREATED.value, rev, json.dumps(brief) if brief else None, now, now),
            )
            if brief:
                conn.execute(
                    """
                    INSERT INTO project_revisions (project_id, revision, kind, summary, brief_json, vsdl_yaml, shot_hashes_json, agent_trace_json, created_at)
                    VALUES (?, 1, 'brief', 'Initial creative brief', ?, NULL, '{}', NULL, ?)
                    """,
                    (pid, json.dumps(brief, ensure_ascii=False), now),
                )
        self.log_audit(pid, "PROJECT_CREATED", {"title": title, "revision": rev})
        return self.get_project(pid)  # type: ignore[return-value]

    @staticmethod
    def _row_to_project(row: sqlite3.Row) -> Dict[str, Any]:
        keys = row.keys()
        return {
            "project_id": row["project_id"],
            "title": row["title"],
            "state": row["state"],
            "current_revision": row["current_revision"],
            "brief": json.loads(row["brief_json"]) if row["brief_json"] else None,
            "vsdl_yaml": row["vsdl_yaml"],
            "shot_hashes": json.loads(row["shot_hashes_json"] or "{}"),
            "repair_rounds": row["repair_rounds"],
            "archived": bool(row["archived"]) if "archived" in keys else False,
            "tags": json.loads(row["tags_json"] or "[]") if "tags_json" in keys else [],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_project(self, project_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM projects WHERE project_id = ?", (project_id,)).fetchone()
            if row is None:
                return None
            return self._row_to_project(row)

    def list_projects(self, limit: int = 100, include_archived: bool = False) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if include_archived:
                rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM projects WHERE COALESCE(archived, 0) = 0 ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_project(r) for r in rows]

    def update_project_meta(
        self,
        project_id: str,
        title: Optional[str] = None,
        archived: Optional[bool] = None,
        tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        proj = self.get_project(project_id)
        if proj is None:
            raise KeyError(f"Project not found: {project_id}")
        new_title = title.strip() if isinstance(title, str) and title.strip() else proj["title"]
        new_arch = int(bool(archived)) if archived is not None else int(bool(proj.get("archived", False)))
        new_tags = tags if tags is not None else proj.get("tags", [])
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE projects SET title = ?, archived = ?, tags_json = ?, updated_at = ? WHERE project_id = ?",
                (new_title, new_arch, json.dumps(new_tags, ensure_ascii=False), now, project_id),
            )
        self.log_audit(project_id, "PROJECT_META_UPDATED", {"title": new_title, "archived": bool(new_arch), "tags": new_tags})
        return self.get_project(project_id)  # type: ignore[return-value]

    def duplicate_project(
        self,
        source_project_id: str,
        new_title: Optional[str] = None,
        new_project_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        src = self.get_project(source_project_id)
        if src is None:
            raise KeyError(f"Source project not found: {source_project_id}")
        pid = new_project_id or f"{source_project_id[:36]}_copy_{uuid.uuid4().hex[:4]}"
        title = (new_title or f"{src['title']} (副本)").strip()
        brief = dict(src["brief"]) if isinstance(src.get("brief"), dict) else {"title": title, "prompt": title}
        brief["title"] = title
        vsdl_yaml = src.get("vsdl_yaml")
        if vsdl_yaml:
            vsdl_yaml = re.sub(
                r'^(project_id:\s*)(["\']?)[^"\'\r\n]+(["\']?)',
                rf'\g<1>"{pid}"',
                vsdl_yaml,
                count=1,
                flags=re.MULTILINE,
            )
        now = _utc_now()
        target_state = WorkflowState.REVIEW.value if vsdl_yaml else WorkflowState.CREATED.value
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects (project_id, title, state, current_revision, brief_json, vsdl_yaml, shot_hashes_json, repair_rounds, archived, tags_json, created_at, updated_at)
                VALUES (?, ?, ?, 1, ?, ?, ?, 0, 0, ?, ?, ?)
                """,
                (
                    pid,
                    title,
                    target_state,
                    json.dumps(brief, ensure_ascii=False),
                    vsdl_yaml,
                    json.dumps(src.get("shot_hashes") or {}),
                    json.dumps(src.get("tags") or [], ensure_ascii=False),
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO project_revisions (project_id, revision, kind, summary, brief_json, vsdl_yaml, shot_hashes_json, agent_trace_json, created_at)
                VALUES (?, 1, 'duplicate', ?, ?, ?, ?, NULL, ?)
                """,
                (
                    pid,
                    f"Cloned from {source_project_id}",
                    json.dumps(brief, ensure_ascii=False),
                    vsdl_yaml,
                    json.dumps(src.get("shot_hashes") or {}),
                    now,
                ),
            )
        self.log_audit(pid, "PROJECT_DUPLICATED", {"source_project_id": source_project_id, "title": title})
        return self.get_project(pid)  # type: ignore[return-value]

    def delete_project(self, project_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM projects WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM project_revisions WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM studio_jobs WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM shot_reviews WHERE project_id = ?", (project_id,))
        if cur.rowcount > 0:
            self.log_audit(project_id, "PROJECT_DELETED", {"project_id": project_id})
            return True
        return False

    def transition_state(self, project_id: str, target_state: WorkflowState, repair_rounds: Optional[int] = None) -> Dict[str, Any]:
        proj = self.get_project(project_id)
        if proj is None:
            raise KeyError(f"Project not found: {project_id}")
        cur = proj["state"]
        if cur != target_state.value and target_state.value not in ALLOWED_TRANSITIONS.get(cur, set()):
            raise ValueError(f"Invalid workflow state transition: {cur} -> {target_state.value}")
        now = _utc_now()
        with self._lock, self._connect() as conn:
            if repair_rounds is not None:
                conn.execute(
                    "UPDATE projects SET state = ?, repair_rounds = ?, updated_at = ? WHERE project_id = ?",
                    (target_state.value, repair_rounds, now, project_id),
                )
            else:
                conn.execute(
                    "UPDATE projects SET state = ?, updated_at = ? WHERE project_id = ?",
                    (target_state.value, now, project_id),
                )
        self.log_audit(project_id, "STATE_TRANSITION", {"from": cur, "to": target_state.value})
        return self.get_project(project_id)  # type: ignore[return-value]

    def save_revision(
        self,
        project_id: str,
        kind: str,
        summary: str,
        expected_revision: Optional[int] = None,
        brief: Optional[Dict[str, Any]] = None,
        vsdl_yaml: Optional[str] = None,
        shot_hashes: Optional[Dict[str, str]] = None,
        agent_trace: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        proj = self.get_project(project_id)
        if proj is None:
            raise KeyError(f"Project not found: {project_id}")
        if expected_revision is not None and proj["current_revision"] != expected_revision:
            raise RuntimeError(
                f"Revision conflict: expected {expected_revision}, current is {proj['current_revision']}"
            )
        new_rev = proj["current_revision"] + 1
        eff_brief = brief if brief is not None else proj["brief"]
        eff_vsdl = vsdl_yaml if vsdl_yaml is not None else proj["vsdl_yaml"]
        eff_hashes = shot_hashes if shot_hashes is not None else proj["shot_hashes"]
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE projects
                SET current_revision = ?, brief_json = ?, vsdl_yaml = ?, shot_hashes_json = ?, updated_at = ?
                WHERE project_id = ?
                """,
                (
                    new_rev,
                    json.dumps(eff_brief, ensure_ascii=False) if eff_brief else None,
                    eff_vsdl,
                    json.dumps(eff_hashes),
                    now,
                    project_id,
                ),
            )
            conn.execute(
                """
                INSERT INTO project_revisions (project_id, revision, kind, summary, brief_json, vsdl_yaml, shot_hashes_json, agent_trace_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    new_rev,
                    kind,
                    summary,
                    json.dumps(eff_brief, ensure_ascii=False) if eff_brief else None,
                    eff_vsdl,
                    json.dumps(eff_hashes),
                    json.dumps(agent_trace, ensure_ascii=False) if agent_trace else None,
                    now,
                ),
            )
        self.log_audit(project_id, "REVISION_SAVED", {"revision": new_rev, "kind": kind, "summary": summary})
        return self.get_project(project_id)  # type: ignore[return-value]

    def list_revisions(self, project_id: str) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM project_revisions WHERE project_id = ? ORDER BY revision ASC",
                (project_id,),
            ).fetchall()
        revs: List[Dict[str, Any]] = []
        prev_hashes: Dict[str, str] = {}
        for r in rows:
            cur_hashes = json.loads(r["shot_hashes_json"] or "{}")
            changed_shots = [
                sid for sid, h in cur_hashes.items() if prev_hashes.get(sid) != h
            ] if prev_hashes else list(cur_hashes.keys())
            cached_shots = [
                sid for sid, h in cur_hashes.items() if prev_hashes.get(sid) == h
            ] if prev_hashes else []
            revs.append(
                {
                    "revision": r["revision"],
                    "kind": r["kind"],
                    "summary": r["summary"],
                    "shot_hashes": cur_hashes,
                    "changed_shots": changed_shots,
                    "cached_shots": cached_shots,
                    "agent_trace": json.loads(r["agent_trace_json"]) if r["agent_trace_json"] else None,
                    "created_at": r["created_at"],
                }
            )
            if cur_hashes:
                prev_hashes = cur_hashes
        return revs

    def create_or_reuse_job(
        self,
        project_id: str,
        revision: int,
        stage: str,
        input_hash: str,
    ) -> Tuple[Dict[str, Any], bool]:
        """Idempotent job creation: reuses existing non-failed job for `(project_id, revision, stage, input_hash)`."""
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                """
                SELECT * FROM studio_jobs
                WHERE project_id = ? AND revision = ? AND stage = ? AND input_hash = ?
                AND status IN ('QUEUED', 'RUNNING', 'COMPLETED')
                ORDER BY created_at DESC LIMIT 1
                """,
                (project_id, revision, stage, input_hash),
            ).fetchone()
            if existing is not None:
                return self._row_to_job(existing), True

            job_id = f"job_{uuid.uuid4().hex[:12]}"
            now = _utc_now()
            conn.execute(
                """
                INSERT INTO studio_jobs (job_id, project_id, revision, stage, input_hash, status, progress, message, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 'QUEUED', 0.0, 'Queued', ?, ?)
                """,
                (job_id, project_id, revision, stage, input_hash, now, now),
            )
            row = conn.execute("SELECT * FROM studio_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_job(row), False

    def update_job(
        self,
        job_id: str,
        status: Optional[str] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        failure_class: Optional[str] = None,
        error: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM studio_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Job not found: {job_id}")
            conn.execute(
                """
                UPDATE studio_jobs
                SET status = ?, progress = ?, message = ?, failure_class = ?, error = ?, result_json = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (
                    status if status is not None else row["status"],
                    progress if progress is not None else row["progress"],
                    message if message is not None else row["message"],
                    failure_class if failure_class is not None else row["failure_class"],
                    error if error is not None else row["error"],
                    json.dumps(result, ensure_ascii=False) if result is not None else row["result_json"],
                    _utc_now(),
                    job_id,
                ),
            )
            updated = conn.execute("SELECT * FROM studio_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_job(updated)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM studio_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_job(row) if row is not None else None

    def record_shot_review(
        self,
        project_id: str,
        revision: int,
        shot_id: str,
        decision: str,
        notes: str,
        camera_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        rid = f"rev_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO shot_reviews (review_id, project_id, revision, shot_id, decision, notes, camera_override_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (rid, project_id, revision, shot_id, decision, notes, json.dumps(camera_override) if camera_override else None, now),
            )
        self.log_audit(project_id, "SHOT_REVIEWED", {"shot_id": shot_id, "decision": decision, "notes": notes})
        return {
            "review_id": rid,
            "project_id": project_id,
            "revision": revision,
            "shot_id": shot_id,
            "decision": decision,
            "notes": notes,
            "camera_override": camera_override,
            "created_at": now,
        }

    def list_audit_events(self, project_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if project_id:
                rows = conn.execute(
                    "SELECT * FROM audit_events WHERE project_id = ? ORDER BY id DESC LIMIT ?",
                    (project_id, limit),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM audit_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [
            {
                "id": r["id"],
                "project_id": r["project_id"],
                "event_type": r["event_type"],
                "payload": json.loads(r["payload_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "job_id": row["job_id"],
            "project_id": row["project_id"],
            "revision": row["revision"],
            "stage": row["stage"],
            "input_hash": row["input_hash"],
            "status": row["status"],
            "progress": row["progress"],
            "message": row["message"],
            "failure_class": row["failure_class"],
            "error": row["error"],
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
