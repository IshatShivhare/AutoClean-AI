"""Project and job storage: SQLite for metadata, one folder per project for files."""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

# Pipeline stages, in order. Re-running a stage deletes the files of every later stage.
STAGES: dict[str, tuple[str, ...]] = {
    "records": ("record_paths.json",),
    "raw": ("raw.parquet", "profile_raw.json"),
    "suggestions": ("suggestions.json",),
    "clean": ("cleaning_plan.json", "cleaning_result.json", "clean.parquet", "profile_clean.json"),
    "ml_plan": ("ml_plan.json",),
    "training": ("training.json", "model.joblib", "train.csv", "test.csv"),
}
STAGE_ORDER = list(STAGES)

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    name TEXT NOT NULL,
    source_ext TEXT NOT NULL,
    ai_enabled INTEGER NOT NULL,
    share_samples INTEGER NOT NULL,
    record_path TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_projects_owner ON projects (owner, updated_at);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0,
    message TEXT,
    error TEXT,
    created_at REAL NOT NULL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS idx_jobs_project ON jobs (project_id, created_at);
"""


@dataclass
class Project:
    id: str
    owner: str
    name: str
    source_ext: str
    ai_enabled: bool
    share_samples: bool
    record_path: str | None
    created_at: float
    updated_at: float

    def public(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("owner")
        return data


@dataclass
class Job:
    id: str
    project_id: str
    kind: str
    status: str
    progress: float
    message: str | None
    error: str | None
    created_at: float
    finished_at: float | None

    @property
    def active(self) -> bool:
        return self.status in ("queued", "running")

    def public(self) -> dict[str, Any]:
        return asdict(self)


class ProjectStore:
    def __init__(self, data_dir: str | Path):
        self.root = Path(data_dir)
        self.projects_dir = self.root / "projects"
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "autoclean.db"
        self._lock = threading.RLock()
        with self._db() as db:
            db.executescript(SCHEMA)
            db.execute(
                "UPDATE jobs SET status='failed', error='The server restarted before this finished.', "
                "finished_at=? WHERE status IN ('queued', 'running')",
                (time.time(),),
            )

    @contextmanager
    def _db(self):
        with self._lock:
            conn = sqlite3.connect(self.db_path, timeout=30)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    # -------------------------------------------------------------- projects

    @staticmethod
    def _project(row: sqlite3.Row) -> Project:
        return Project(
            id=row["id"],
            owner=row["owner"],
            name=row["name"],
            source_ext=row["source_ext"],
            ai_enabled=bool(row["ai_enabled"]),
            share_samples=bool(row["share_samples"]),
            record_path=row["record_path"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_project(
        self, owner: str, name: str, source_ext: str, *, ai_enabled: bool, share_samples: bool
    ) -> Project:
        now = time.time()
        project = Project(
            id=str(uuid.uuid4()),
            owner=owner,
            name=name,
            source_ext=source_ext,
            ai_enabled=ai_enabled,
            share_samples=share_samples,
            record_path=None,
            created_at=now,
            updated_at=now,
        )
        self.path(project.id).mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute(
                "INSERT INTO projects VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    project.id,
                    owner,
                    name,
                    source_ext,
                    int(ai_enabled),
                    int(share_samples),
                    None,
                    now,
                    now,
                ),
            )
        return project

    def get_project(self, project_id: str) -> Project | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return self._project(row) if row else None

    def list_projects(self, owner: str, limit: int = 50) -> list[Project]:
        with self._db() as db:
            rows = db.execute(
                "SELECT * FROM projects WHERE owner = ? ORDER BY updated_at DESC LIMIT ?",
                (owner, limit),
            ).fetchall()
        return [self._project(r) for r in rows]

    def update_project(self, project_id: str, **fields: Any) -> None:
        allowed = {"name", "record_path", "ai_enabled", "share_samples"}
        assignments = {k: v for k, v in fields.items() if k in allowed}
        assignments["updated_at"] = time.time()
        columns = ", ".join(f"{k} = ?" for k in assignments)
        with self._db() as db:
            db.execute(
                f"UPDATE projects SET {columns} WHERE id = ?", (*assignments.values(), project_id)
            )

    def touch(self, project_id: str) -> None:
        self.update_project(project_id)

    def delete_project(self, project_id: str) -> None:
        with self._db() as db:
            db.execute("DELETE FROM jobs WHERE project_id = ?", (project_id,))
            db.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        shutil.rmtree(self.path(project_id), ignore_errors=True)

    def purge_older_than(self, max_age_s: float) -> int:
        cutoff = time.time() - max_age_s
        with self._db() as db:
            rows = db.execute("SELECT id FROM projects WHERE updated_at < ?", (cutoff,)).fetchall()
        removed = 0
        for row in rows:
            if self.active_job(row["id"]) is None:
                self.delete_project(row["id"])
                removed += 1
        return removed

    # ----------------------------------------------------------------- files

    def path(self, project_id: str, name: str | None = None) -> Path:
        base = self.projects_dir / str(uuid.UUID(project_id))
        return base if name is None else base / name

    def source_path(self, project: Project) -> Path:
        return self.path(project.id, f"source.{project.source_ext}")

    def has(self, project_id: str, name: str) -> bool:
        return self.path(project_id, name).exists()

    def write_json(self, project_id: str, name: str, data: BaseModel | dict | list) -> None:
        text = (
            data.model_dump_json(indent=1)
            if isinstance(data, BaseModel)
            else json.dumps(data, indent=1, default=str)
        )
        target = self.path(project_id, name)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(target)

    def read_json(self, project_id: str, name: str, model: type[BaseModel] | None = None):
        path = self.path(project_id, name)
        if not path.exists():
            return None
        text = path.read_text(encoding="utf-8")
        return model.model_validate_json(text) if model else json.loads(text)

    def invalidate(self, project_id: str, stage: str) -> None:
        """Delete the files of ``stage`` and every later stage."""
        for name in STAGE_ORDER[STAGE_ORDER.index(stage) :]:
            for filename in STAGES[name]:
                self.path(project_id, filename).unlink(missing_ok=True)

    def stages(self, project_id: str) -> dict[str, bool]:
        return {name: all(self.has(project_id, f) for f in files) for name, files in STAGES.items()}

    # ------------------------------------------------------------------ jobs

    @staticmethod
    def _job(row: sqlite3.Row) -> Job:
        # sqlite3.Row iterates over values, so .keys() is required here.
        return Job(**{k: row[k] for k in row.keys()})  # noqa: SIM118

    def create_job(self, project_id: str, kind: str) -> Job:
        job = Job(
            id=str(uuid.uuid4()),
            project_id=project_id,
            kind=kind,
            status="queued",
            progress=0.0,
            message="Waiting to start",
            error=None,
            created_at=time.time(),
            finished_at=None,
        )
        with self._db() as db:
            db.execute(
                "INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job.id,
                    project_id,
                    kind,
                    job.status,
                    0.0,
                    job.message,
                    None,
                    job.created_at,
                    None,
                ),
            )
        return job

    def update_job(self, job_id: str, **fields: Any) -> None:
        allowed = {"status", "progress", "message", "error", "finished_at"}
        assignments = {k: v for k, v in fields.items() if k in allowed}
        columns = ", ".join(f"{k} = ?" for k in assignments)
        with self._db() as db:
            db.execute(f"UPDATE jobs SET {columns} WHERE id = ?", (*assignments.values(), job_id))

    def get_job(self, job_id: str) -> Job | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._job(row) if row else None

    def active_job(self, project_id: str) -> Job | None:
        with self._db() as db:
            row = db.execute(
                "SELECT * FROM jobs WHERE project_id = ? AND status IN ('queued', 'running') "
                "ORDER BY created_at DESC LIMIT 1",
                (project_id,),
            ).fetchone()
        return self._job(row) if row else None

    def last_job(self, project_id: str) -> Job | None:
        with self._db() as db:
            row = db.execute(
                "SELECT * FROM jobs WHERE project_id = ? ORDER BY created_at DESC LIMIT 1",
                (project_id,),
            ).fetchone()
        return self._job(row) if row else None
