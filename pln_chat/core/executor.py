"""Run inference tasks in dedicated workers with a request timeout and admission limit.

Each worker runs one task, so reaching its deadline leaves other requests running.
PeTTa manages its interpreter child separately. With PLN_WORKER_POOL_SIZE=0,
the supplied inline thunk runs in the caller and the worker limits are disabled.
"""
from __future__ import annotations

import atexit
import multiprocessing
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

from config import (
    PLN_MAX_INFLIGHT_QUERIES,
    PLN_QUERY_TIMEOUT_SECONDS,
    PLN_WORKER_POOL_SIZE,
)

T = TypeVar("T")


class PLNExecutionTimeout(Exception):
    """A MeTTa task exceeded its per-request budget and was abandoned."""

    def __init__(self, timeout_s: float) -> None:
        super().__init__(
            f"PLN execution exceeded the {timeout_s:g}s per-request budget and was "
            f"cancelled. Narrow the query (fewer compounds, a smaller candidate "
            f"pool) or raise PLN_QUERY_TIMEOUT_SECONDS."
        )
        self.timeout_s = timeout_s


class PLNWorkerCrashed(Exception):
    """The worker terminated or reported an unhandled task error."""

    def __init__(self, detail: str = "") -> None:
        message = "The PLN worker failed while running this query."
        super().__init__(f"{message} {detail}" if detail else message)


class PLNOverloaded(Exception):
    """Too many MeTTa tasks are already queued or running."""

    def __init__(self, limit: int) -> None:
        super().__init__(
            f"Too many PLN queries in flight (limit {limit}). PLN execution is "
            f"CPU-bound and single-threaded per worker; retry shortly."
        )
        self.limit = limit


# ── The task registry ────────────────────────────────────────────────────────
# A child process cannot receive a closure or a Mock, so offloadable work is
# named. Each entry resolves its implementation INSIDE the child, at call time.

def _task_run_query(**kwargs) -> Any:
    from core.pln_runner import run_query
    return run_query(**kwargs)


def _task_run_query_parts(**kwargs) -> Any:
    from core.pln_runner import run_query_parts
    return run_query_parts(**kwargs)


def _task_rank_drugage(**kwargs) -> Any:
    from core.drugage_router import rank_drugage
    return rank_drugage(**kwargs)


def _task_route_drugage_ranking(**kwargs) -> Any:
    from core.drugage_router import route_drugage_ranking
    return route_drugage_ranking(**kwargs)


def _task_drugage_top(**kwargs) -> Any:
    from core.drugage_router import drugage_top
    return drugage_top(**kwargs)


def _task_cellage_effects(**kwargs) -> Any:
    from core.pln_runner import run_cellage_effects
    return run_cellage_effects(**kwargs)


def _task_atlas_rank(**kwargs) -> Any:
    from core.atlas_ranker import rank_atlas_outcome
    return rank_atlas_outcome(**kwargs)


_TASKS: dict[str, Callable[..., Any]] = {
    "run_query": _task_run_query,
    "run_query_parts": _task_run_query_parts,
    "rank_drugage": _task_rank_drugage,
    "route_drugage_ranking": _task_route_drugage_ranking,
    "drugage_top": _task_drugage_top,
    "cellage_effects": _task_cellage_effects,
    "atlas_rank": _task_atlas_rank,
}


def _dispatch(task: str, kwargs: dict) -> Any:
    """The child-side entry point (module level so it is picklable)."""
    return _TASKS[task](**kwargs)


def _child_init(sys_path_entry: str) -> None:
    """Make `core.*` importable in a spawned child (a forked one inherits it)."""
    import sys

    if sys_path_entry not in sys.path:
        sys.path.insert(0, sys_path_entry)


# ── One process per query ────────────────────────────────────────────────────
# A dedicated worker lets the timeout stop an individual query. A shared
# ProcessPoolExecutor can only discard the entire pool when a running task hangs.

_inflight = 0
_inflight_lock = threading.Lock()
_slots: Optional[threading.BoundedSemaphore] = None
_slots_size = -1
_slots_lock = threading.Lock()


def _mp_context():
    """fork where available; spawn only as a last resort (see above)."""
    for name in ("fork", "forkserver", "spawn"):
        try:
            return multiprocessing.get_context(name)
        except ValueError:          # pragma: no cover - platform dependent
            continue
    return multiprocessing          # pragma: no cover


def pool_size() -> int:
    """Max queries running at once; 0 means inline execution."""
    return max(0, PLN_WORKER_POOL_SIZE)


def _acquire_slot(timeout: float) -> bool:
    """Bound concurrent MeTTa processes, since each one pins a core."""
    global _slots, _slots_size
    with _slots_lock:
        if _slots is None or _slots_size != pool_size():
            _slots = threading.BoundedSemaphore(max(1, pool_size()))
            _slots_size = pool_size()
        slots = _slots
    return slots.acquire(timeout=max(0.0, timeout))


def _release_slot() -> None:
    with _slots_lock:
        slots = _slots
    if slots is not None:
        try:
            slots.release()
        except ValueError:          # pragma: no cover - resized mid-flight
            pass


def _child_main(conn, task: str, kwargs: dict) -> None:
    """The forked child: run one task, send one message back, exit."""
    try:
        conn.send(("ok", _dispatch(task, kwargs)))
    except BaseException as exc:    # noqa: BLE001 - relayed to the parent verbatim
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        try:
            conn.close()
        except Exception:           # pragma: no cover
            pass


def _terminate(proc) -> None:
    """SIGKILL one worker.

    Not SIGTERM: the child is inside a Rust call that does not check signals
    politely, and a runaway MeTTa evaluation grows without bound while it waits
    (measured: 3.7 GB resident within two minutes).
    """
    try:
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)
    except Exception:               # pragma: no cover - never mask the real error
        pass


def shutdown() -> None:
    """Nothing to release: every query's process exits with the query."""
    return None


def _effective_inflight_limit() -> int:
    if PLN_MAX_INFLIGHT_QUERIES > 0:
        return PLN_MAX_INFLIGHT_QUERIES
    return max(1, pool_size() * 4)


def executor_stats() -> dict:
    """What `GET /health` reports about PLN execution."""
    inline = pool_size() == 0
    return {
        "mode": "inline" if inline else "process_per_query",
        "max_concurrent": pool_size(),
        # A deadline and an admission limit are only enforceable out of process.
        # Saying so is the point: inline mode is the escape hatch, and a caller
        # reading /health should not believe it is protected when it is not.
        "timeout_seconds": None if inline else PLN_QUERY_TIMEOUT_SECONDS,
        "timeout_enforced": not inline,
        "max_inflight": None if inline else _effective_inflight_limit(),
        "admission_control": not inline,
        "inflight": _inflight,
    }


def run_offloaded(
    task: str,
    kwargs: dict,
    inline: Callable[[], T],
    *,
    timeout: Optional[float] = None,
) -> T:
    """Run `task` in a dedicated worker process, or `inline()` when disabled.

    Parameters
    ----------
    task:
        A key of `_TASKS`. Its `kwargs` must be picklable (paths, strings,
        numbers, lists) — everything the PLN entry points take already is.
    inline:
        A zero-argument thunk performing the SAME work in-process. Used when
        `PLN_WORKER_POOL_SIZE` is 0, and it is what keeps the in-process
        contract tests (which monkeypatch module globals) meaningful.
    timeout:
        Per-request budget; defaults to `PLN_QUERY_TIMEOUT_SECONDS`. 0 disables.

    Raises
    ------
    PLNOverloaded, PLNExecutionTimeout, PLNWorkerCrashed
        Mapped to 503 / 504 / 500 by the HTTP layer. Nothing else escapes: an
        exception raised by the task itself comes back as PLNWorkerCrashed with
        its original type name in the message, so a caller never gets a bare
        500 from a path this function was supposed to classify.
    """
    if task not in _TASKS:
        raise KeyError(f"unknown offload task: {task!r}")

    if pool_size() == 0:
        return inline()

    global _inflight
    limit = _effective_inflight_limit()
    with _inflight_lock:
        if _inflight >= limit:
            raise PLNOverloaded(limit)
        _inflight += 1

    budget = PLN_QUERY_TIMEOUT_SECONDS if timeout is None else timeout
    budget = budget if budget and budget > 0 else None

    slot = False
    proc = None
    parent_conn = None
    try:
        # Waiting for a slot is part of the budget, not extra to it.
        slot = _acquire_slot(budget if budget is not None else 30.0)
        if not slot:
            raise PLNOverloaded(pool_size())

        ctx = _mp_context()
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            target=_child_main, args=(child_conn, task, kwargs), daemon=True
        )
        started = time.monotonic()
        proc.start()
        child_conn.close()          # the parent keeps only the read end

        remaining = None if budget is None else max(
            0.0, budget - (time.monotonic() - started)
        )
        if not parent_conn.poll(remaining):
            _terminate(proc)
            raise PLNExecutionTimeout(budget or 0.0)

        try:
            status, payload = parent_conn.recv()
        except EOFError:
            # PeTTa reports an interpreter child failure as a runtime result.
            exit_code = proc.exitcode
            _terminate(proc)
            raise PLNWorkerCrashed(
                f"worker exited with code {exit_code} and no result"
            ) from None

        proc.join(timeout=5)
        if proc.is_alive():         # pragma: no cover - the child already answered
            _terminate(proc)

        if status == "ok":
            return payload
        raise PLNWorkerCrashed(f"the query raised in the worker: {payload}")
    finally:
        if parent_conn is not None:
            try:
                parent_conn.close()
            except Exception:       # pragma: no cover
                pass
        if proc is not None and proc.is_alive():
            _terminate(proc)
        if slot:
            _release_slot()
        with _inflight_lock:
            _inflight -= 1


# Kept so an importer that calls it keeps working; there is nothing to release
# now that a query's process exits with the query.
atexit.register(shutdown)
