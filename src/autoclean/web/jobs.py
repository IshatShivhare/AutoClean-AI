"""Background jobs for slow work (profiling, AI calls, training)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from autoclean.web.store import Job, ProjectStore

logger = logging.getLogger(__name__)

Progress = Callable[[float, str], None]


class JobConflict(RuntimeError):
    """Another job is already running for this project."""


class UserError(RuntimeError):
    """A failure whose message is safe and useful to show to the user."""


class JobRunner:
    def __init__(self, store: ProjectStore, workers: int = 2, *, synchronous: bool = False):
        self.store = store
        self.synchronous = synchronous
        self._pool = None if synchronous else ThreadPoolExecutor(workers, thread_name_prefix="job")
        self._lock = threading.Lock()

    def submit(self, project_id: str, kind: str, func: Callable[..., None], *args) -> Job:
        """Queue ``func(*args, progress=...)``; one job per project at a time."""
        with self._lock:
            if self.store.active_job(project_id):
                raise JobConflict("Another task is still running for this project.")
            job = self.store.create_job(project_id, kind)
        if self._pool is None:
            self._run(job.id, func, args)
        else:
            self._pool.submit(self._run, job.id, func, args)
        return self.store.get_job(job.id) or job

    def _run(self, job_id: str, func: Callable[..., None], args: tuple) -> None:
        self.store.update_job(job_id, status="running", message="Starting")
        started = time.perf_counter()

        def progress(fraction: float, message: str) -> None:
            self.store.update_job(job_id, progress=max(0.0, min(1.0, fraction)), message=message)

        try:
            func(*args, progress=progress)
        except UserError as exc:
            self._fail(job_id, str(exc))
        except Exception as exc:
            logger.exception("Job %s failed", job_id)
            self._fail(
                job_id,
                f"Something went wrong ({exc.__class__.__name__}). Details are in the server log.",
            )
        else:
            self.store.update_job(
                job_id, status="done", progress=1.0, message="Done", finished_at=time.time()
            )
            logger.info("Job %s finished in %.1fs", job_id, time.perf_counter() - started)

    def _fail(self, job_id: str, message: str) -> None:
        self.store.update_job(job_id, status="failed", error=message, finished_at=time.time())

    def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
