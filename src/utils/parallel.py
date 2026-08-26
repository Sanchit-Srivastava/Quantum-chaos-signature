"""Small process-pool helpers used by the publication workflows."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from typing import Callable, Iterator, Sequence, TypeVar
import warnings

T = TypeVar("T")
R = TypeVar("R")

__all__ = ["resolve_workers", "run_parallel_unordered"]


def _resolve_count(value: int) -> int:
    cpu_count = os.cpu_count() or 1
    if value > 0:
        return value
    if value == 0:
        return cpu_count
    return max(1, cpu_count + value + 1)


def resolve_workers(workers: int | None = None) -> int:
    """Return a positive worker count from an argument or environment setting.

    ``0`` selects all available CPUs. Negative values are offsets from the CPU
    count, so ``-1`` also selects all CPUs and ``-2`` leaves one CPU free.
    """
    if workers is not None:
        return _resolve_count(int(workers))

    env_workers = os.environ.get("CONTEXTUALITY_WORKERS")
    if env_workers:
        try:
            return _resolve_count(int(env_workers))
        except ValueError:
            warnings.warn(
                f"Invalid CONTEXTUALITY_WORKERS={env_workers!r}; ignoring it",
                stacklevel=2,
            )

    if os.environ.get("CONTEXTUALITY_MODE", "").lower() in {"serial", "debug"}:
        return 1
    return os.cpu_count() or 1


def _with_progress(iterator, *, total: int, enabled: bool, desc: str | None):
    if not enabled:
        return iterator
    try:
        from tqdm import tqdm
    except ImportError:
        return iterator
    return tqdm(iterator, total=total, desc=desc)


def run_parallel_unordered(
    worker_fn: Callable[[T], R],
    tasks: Sequence[T],
    *,
    workers: int | None = None,
    progress: bool = False,
    desc: str | None = None,
) -> Iterator[R]:
    """Yield task results as they finish, with a serial path for one worker."""
    n_tasks = len(tasks)
    if n_tasks == 0:
        return

    n_workers = min(resolve_workers(workers), n_tasks)
    if n_workers == 1:
        iterator = _with_progress(
            iter(tasks), total=n_tasks, enabled=progress, desc=desc
        )
        for task in iterator:
            yield worker_fn(task)
        return

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(worker_fn, task) for task in tasks]
        iterator = _with_progress(
            as_completed(futures), total=n_tasks, enabled=progress, desc=desc
        )
        for future in iterator:
            yield future.result()
