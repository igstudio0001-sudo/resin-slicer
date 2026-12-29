"""Multi-lane asynchronous JobManager for slicer.

Runs interactive raycasts/previews, geometry compute (auto-orient, hollow,
supports, islands), and full-plate slicing on separate Qt `QThreadPool` lanes
with cancellation tokens, progress callbacks, and coalescing for rapid
interactive tasks — keeping the Qt GUI thread responsive on 2-core CPUs.
"""
from __future__ import annotations

import inspect
import os
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from slicer.engine.contracts import JobHandle, JobLane
from slicer.model.contracts import CancelFlag, ProgressCallback


class JobCancelled(Exception):
    """Raised by worker functions when a job's CancelFlag is triggered."""


class CancelToken:
    """Thread-safe cancellation token implementing `CancelFlag`."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def reset(self) -> None:
        self._event.clear()

    def is_set(self) -> bool:
        return self._event.is_set()


@dataclass
class _JobRecord:
    job_id: str
    lane: JobLane
    label: str
    token: CancelToken
    coalesce_key: str | None = None
    on_finished: Callable[[Any], None] | None = None
    on_error: Callable[[Exception], None] | None = None
    on_progress: Callable[[float, str], None] | None = None
    on_cancelled: Callable[[], None] | None = None
    done_event: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: Exception | None = None
    done: bool = False


class _JobHandleImpl:
    """Concrete `JobHandle` returned by `JobManager.submit`."""

    def __init__(self, record: _JobRecord, manager: JobManager) -> None:
        self._rec = record
        self._mgr = manager

    @property
    def job_id(self) -> str:
        return self._rec.job_id

    @property
    def lane(self) -> JobLane:
        return self._rec.lane

    @property
    def label(self) -> str:
        return self._rec.label

    @property
    def is_cancelled(self) -> bool:
        return self._rec.token.is_set()

    @property
    def is_done(self) -> bool:
        return self._rec.done

    def cancel(self) -> None:
        self._mgr.cancel(self._rec.job_id)

    def wait(self, timeout_s: float | None = None) -> bool:
        """Block until the job finishes, fails, or is cancelled."""
        return self._rec.done_event.wait(timeout=timeout_s)

    @property
    def result(self) -> Any:
        return self._rec.result

    @property
    def error(self) -> Exception | None:
        return self._rec.error


class _PendingSubmission:
    """Deferred submission queued when a coalescing slot is busy."""

    __slots__ = ("lane", "fn", "record", "handle")

    def __init__(self, lane: JobLane, fn: Callable[..., Any], record: _JobRecord, handle: _JobHandleImpl) -> None:
        self.lane = lane
        self.fn = fn
        self.record = record
        self.handle = handle


def _invoke_worker(fn: Callable[..., Any], progress_cb: ProgressCallback, cancel_flag: CancelFlag) -> Any:
    """Call `fn` flexibly whether it expects 0, 1 (cancel), or 2 (progress, cancel) args."""
    try:
        sig = inspect.signature(fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if has_varargs or len(params) >= 2:
            return fn(progress_cb, cancel_flag)
        if len(params) == 1:
            name = params[0].name.lower()
            if "progress" in name or "cb" in name:
                return fn(progress_cb)
            return fn(cancel_flag)
        return fn()
    except (ValueError, TypeError):
        return fn(progress_cb, cancel_flag)


class _WorkerSignals(QObject):
    started = Signal(str)
    progress = Signal(str, float, str)
    finished = Signal(str, object)
    failed = Signal(str, object)
    cancelled = Signal(str)


class _JobRunnable(QRunnable):
    def __init__(
        self,
        record: _JobRecord,
        fn: Callable[..., Any],
        signals: _WorkerSignals,
        on_worker_exit: Callable[[str], None],
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._rec = record
        self._fn = fn
        self._signals = signals
        self._on_worker_exit = on_worker_exit

    def run(self) -> None:
        rec = self._rec
        if rec.token.is_set():
            rec.done = True
            self._on_worker_exit(rec.job_id)
            self._signals.cancelled.emit(rec.job_id)
            rec.done_event.set()
            return

        self._signals.started.emit(rec.job_id)

        def report_progress(fraction: float, message: str = "") -> None:
            if rec.token.is_set():
                raise JobCancelled(f"Job {rec.job_id} cancelled")
            clamped = max(0.0, min(1.0, float(fraction)))
            self._signals.progress.emit(rec.job_id, clamped, str(message))

        try:
            res = _invoke_worker(self._fn, report_progress, rec.token)
            if rec.token.is_set():
                rec.done = True
                self._on_worker_exit(rec.job_id)
                self._signals.cancelled.emit(rec.job_id)
                rec.done_event.set()
                return
            rec.result = res
            rec.done = True
            self._on_worker_exit(rec.job_id)
            self._signals.finished.emit(rec.job_id, res)
            rec.done_event.set()
        except JobCancelled:
            rec.done = True
            self._on_worker_exit(rec.job_id)
            self._signals.cancelled.emit(rec.job_id)
            rec.done_event.set()
        except Exception as exc:  # noqa: BLE001
            # Отменённый расчёт мог остановиться любой ошибкой, это всё равно отмена
            if rec.token.is_set():
                rec.done = True
                self._on_worker_exit(rec.job_id)
                self._signals.cancelled.emit(rec.job_id)
                rec.done_event.set()
                return
            rec.error = exc
            rec.done = True
            self._on_worker_exit(rec.job_id)
            self._signals.failed.emit(rec.job_id, exc)
            rec.done_event.set()


class JobManager(QObject):
    """Three-lane Qt `QThreadPool` task scheduler with cancellation & coalescing.

    Lanes:
    - `JobLane.INTERACTIVE`: 1 worker, cancels & coalesces rapid tasks (e.g. hover/gizmo).
    - `JobLane.COMPUTE`: 1–2 workers for auto-orient, hollow, supports, islands.
    - `JobLane.SLICE`: 1 serialized worker for full-plate slicing & binary export.
    """

    job_started = Signal(str, str, str)  # (job_id, lane, label)
    job_progress = Signal(str, float, str)  # (job_id, fraction, message)
    job_finished = Signal(str, object)  # (job_id, result)
    job_failed = Signal(str, object)  # (job_id, exception)
    job_cancelled = Signal(str)  # (job_id,)
    lane_busy_changed = Signal(str, bool)  # (lane, is_busy)

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        compute_threads: int | None = None,
    ) -> None:
        super().__init__(parent)
        cpu = os.cpu_count() or 2
        n_compute = compute_threads if compute_threads is not None else max(1, min(2, cpu - 1))

        self._pools: dict[JobLane, QThreadPool] = {
            JobLane.INTERACTIVE: self._make_pool(1),
            JobLane.COMPUTE: self._make_pool(n_compute),
            JobLane.SLICE: self._make_pool(1),
        }
        self._lock = threading.RLock()
        self._records: dict[str, _JobRecord] = {}
        self._handles: dict[str, _JobHandleImpl] = {}
        self._active_by_lane: dict[JobLane, set[str]] = {lane: set() for lane in JobLane}
        self._active_by_key: dict[str, str] = {}
        self._pending_by_key: dict[str, _PendingSubmission] = {}

        self._worker_signals = _WorkerSignals(self)
        self._worker_signals.started.connect(self._on_worker_started)
        self._worker_signals.progress.connect(self._on_worker_progress)
        self._worker_signals.finished.connect(self._on_worker_finished)
        self._worker_signals.failed.connect(self._on_worker_failed)
        self._worker_signals.cancelled.connect(self._on_worker_cancelled)

    @staticmethod
    def _make_pool(max_threads: int) -> QThreadPool:
        pool = QThreadPool()
        pool.setMaxThreadCount(max(1, int(max_threads)))
        return pool

    def submit(
        self,
        lane: JobLane,
        fn: Callable[..., Any],
        label: str = "",
        *,
        coalesce_key: str | None = None,
        cancel_previous: bool | None = None,
        on_finished: Callable[[Any], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        on_progress: Callable[[float, str], None] | None = None,
        on_cancelled: Callable[[], None] | None = None,
    ) -> JobHandle:
        """Submit `fn(progress_cb, cancel_flag)` to `lane` and return its `JobHandle`.

        On `JobLane.INTERACTIVE`, rapid submissions default to coalescing under
        `coalesce_key or "__interactive__"` so stale work is cancelled and only
        the latest request runs.
        """
        if coalesce_key is None and lane == JobLane.INTERACTIVE:
            coalesce_key = "__interactive__"
        if cancel_previous is None:
            cancel_previous = lane == JobLane.INTERACTIVE

        job_id = uuid.uuid4().hex[:12]
        rec = _JobRecord(
            job_id=job_id,
            lane=lane,
            label=label or lane.value,
            token=CancelToken(),
            coalesce_key=coalesce_key,
            on_finished=on_finished,
            on_error=on_error,
            on_progress=on_progress,
            on_cancelled=on_cancelled,
        )
        handle = _JobHandleImpl(rec, self)

        with self._lock:
            self._records[job_id] = rec
            self._handles[job_id] = handle

            if cancel_previous and coalesce_key is None:
                for active_id in list(self._active_by_lane[lane]):
                    old = self._records.get(active_id)
                    if old is not None:
                        old.token.cancel()

            if coalesce_key is not None:
                # Replace any waiting coalesced submission with this newer one
                prev_pending = self._pending_by_key.pop(coalesce_key, None)
                if prev_pending is not None:
                    prev_pending.record.token.cancel()
                    prev_pending.record.done = True
                    prev_pending.record.done_event.set()
                    self._records.pop(prev_pending.record.job_id, None)
                    self._handles.pop(prev_pending.record.job_id, None)
                    if prev_pending.record.on_cancelled:
                        prev_pending.record.on_cancelled()
                    self.job_cancelled.emit(prev_pending.record.job_id)

                running_id = self._active_by_key.get(coalesce_key)
                if running_id is not None and running_id in self._records:
                    # Cancel currently running job for this key and park the newest one
                    self._records[running_id].token.cancel()
                    self._pending_by_key[coalesce_key] = _PendingSubmission(lane, fn, rec, handle)
                    return handle

            self._launch_locked(lane, fn, rec)
        return handle

    def _launch_locked(self, lane: JobLane, fn: Callable[..., Any], rec: _JobRecord) -> None:
        was_busy = bool(self._active_by_lane[lane])
        self._active_by_lane[lane].add(rec.job_id)
        if rec.coalesce_key is not None:
            self._active_by_key[rec.coalesce_key] = rec.job_id
        runnable = _JobRunnable(rec, fn, self._worker_signals, self._on_worker_exit)
        self._pools[lane].start(runnable)
        if not was_busy:
            self.lane_busy_changed.emit(lane.value, True)

    def _on_worker_exit(self, job_id: str) -> None:
        """Called directly on worker thread upon completion so coalesced jobs launch immediately."""
        with self._lock:
            rec = self._records.get(job_id)
            if rec is None:
                return
            self._active_by_lane[rec.lane].discard(job_id)
            if rec.coalesce_key is not None and self._active_by_key.get(rec.coalesce_key) == job_id:
                self._active_by_key.pop(rec.coalesce_key, None)
                pending = self._pending_by_key.pop(rec.coalesce_key, None)
                if pending is not None and not pending.record.token.is_set():
                    self._launch_locked(pending.lane, pending.fn, pending.record)

    def cancel(self, job_id: str) -> bool:
        """Request cancellation for a running or pending job."""
        with self._lock:
            rec = self._records.get(job_id)
            if rec is None:
                return False
            rec.token.cancel()
            # If parked in pending queue, cancel immediately
            if rec.coalesce_key is not None:
                pend = self._pending_by_key.get(rec.coalesce_key)
                if pend is not None and pend.record.job_id == job_id:
                    self._pending_by_key.pop(rec.coalesce_key, None)
                    rec.done = True
                    rec.done_event.set()
                    self._records.pop(job_id, None)
                    self._handles.pop(job_id, None)
                    if rec.on_cancelled:
                        rec.on_cancelled()
                    self.job_cancelled.emit(job_id)
            return True

    def cancel_lane(self, lane: JobLane) -> None:
        """Cancel all active and pending jobs on `lane`."""
        with self._lock:
            ids = list(self._active_by_lane[lane])
            for key, pend in list(self._pending_by_key.items()):
                if pend.lane == lane:
                    ids.append(pend.record.job_id)
        for jid in ids:
            self.cancel(jid)

    def cancel_all(self) -> None:
        """Cancel every active and pending job across all lanes."""
        for lane in JobLane:
            self.cancel_lane(lane)

    def is_lane_busy(self, lane: JobLane) -> bool:
        with self._lock:
            return bool(self._active_by_lane[lane]) or any(
                p.lane == lane for p in self._pending_by_key.values()
            )

    def active_jobs(self, lane: JobLane | None = None) -> list[JobHandle]:
        with self._lock:
            if lane is not None:
                return [self._handles[j] for j in self._active_by_lane[lane] if j in self._handles]
            out: list[JobHandle] = []
            for jset in self._active_by_lane.values():
                for j in jset:
                    if j in self._handles:
                        out.append(self._handles[j])
            return out

    def wait_for_done(self, timeout_ms: int = 30000) -> bool:
        """Wait for all thread pools to finish active runnables."""
        ok = True
        for pool in self._pools.values():
            if not pool.waitForDone(timeout_ms):
                ok = False
        return ok

    # -- internal signal handlers (delivered on JobManager's thread) ----------

    def _on_worker_started(self, job_id: str) -> None:
        with self._lock:
            rec = self._records.get(job_id)
        if rec is not None:
            self.job_started.emit(job_id, rec.lane.value, rec.label)

    def _on_worker_progress(self, job_id: str, fraction: float, message: str) -> None:
        with self._lock:
            rec = self._records.get(job_id)
        if rec is None or rec.token.is_set():
            return
        if rec.on_progress is not None:
            rec.on_progress(fraction, message)
        self.job_progress.emit(job_id, fraction, message)

    def _finalize_job(self, job_id: str) -> _JobRecord | None:
        with self._lock:
            rec = self._records.pop(job_id, None)
            self._handles.pop(job_id, None)
            if rec is None:
                return None
            lane = rec.lane
            self._active_by_lane[lane].discard(job_id)
            if rec.coalesce_key is not None and self._active_by_key.get(rec.coalesce_key) == job_id:
                self._active_by_key.pop(rec.coalesce_key, None)
                pending = self._pending_by_key.pop(rec.coalesce_key, None)
                if pending is not None and not pending.record.token.is_set():
                    self._launch_locked(pending.lane, pending.fn, pending.record)
            is_busy = bool(self._active_by_lane[lane]) or any(
                p.lane == lane for p in self._pending_by_key.values()
            )
        if not is_busy:
            self.lane_busy_changed.emit(lane.value, False)
        return rec

    def _on_worker_finished(self, job_id: str, result: Any) -> None:
        rec = self._finalize_job(job_id)
        if rec is None:
            return
        if rec.on_finished is not None:
            rec.on_finished(result)
        self.job_finished.emit(job_id, result)

    def _on_worker_failed(self, job_id: str, exc: object) -> None:
        rec = self._finalize_job(job_id)
        if rec is None:
            return
        if rec.on_error is not None and isinstance(exc, Exception):
            rec.on_error(exc)
        self.job_failed.emit(job_id, exc)

    def _on_worker_cancelled(self, job_id: str) -> None:
        rec = self._finalize_job(job_id)
        if rec is None:
            return
        if rec.on_cancelled is not None:
            rec.on_cancelled()
        self.job_cancelled.emit(job_id)
