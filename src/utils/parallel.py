"""Unified parallel execution framework.

This module provides a centralized, physicist-friendly parallel execution system
for the Contextuality and Chaos project with a consistent interface.

Key Features:
- Automatic CPU core detection with manual override
- Integrated progress bars with tqdm
- Adaptive chunking for optimal work distribution
- Shared memory support for large read-only arrays
- Context managers for temporary execution modes
- Graceful serial fallback for debugging

Design Principles:
- Single source of truth for all parallel execution
- Zero configuration required (sensible defaults)
- Clear progress indication for long-running tasks
- Reproducible results with --serial flag
- Minimal dependencies (only stdlib + optional tqdm)

Public API:
- run_parallel: Main parallel execution function
- run_parallel_unordered: Execute tasks yielding results as completed
- resolve_workers: Determine number of workers from config
- map_parallel: Ordered parallel map operation
- parallel_context: Context manager for temporary parallel settings
- SerialContext: Force serial execution in a block
"""

from __future__ import annotations

import os
import sys
import warnings
import functools
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import shared_memory, cpu_count
from typing import (
    Iterable,
    Iterator,
    Sequence,
    Callable,
    Any,
    List,
    Optional,
    TypeVar,
    Union,
    Dict,
    Tuple,
    Generator,
)
import numpy as np

try:
    from tqdm import tqdm

    _HAS_TQDM = True
except ImportError:
    tqdm = None  # type: ignore
    _HAS_TQDM = False

# Type variables for generic functions
T = TypeVar("T")
R = TypeVar("R")

_EXECUTORS = {}

__all__ = [
    "run_parallel",
    "run_parallel_unordered",
    "map_parallel",
    "resolve_workers",
    "parallel_context",
    "SerialContext",
    "get_adaptive_chunk_size",
    "SharedArrayManager",
]


def resolve_workers(workers: int | None = None) -> int:
    """Resolve worker count from multiple sources.

    Resolution order (highest to lowest priority):
    1. Explicit workers argument
    2. CONTEXTUALITY_WORKERS environment variable
    3. CONTEXTUALITY_MODE environment variable (serial/fast/debug)
    4. System CPU count
    5. Default to 1 (serial)

    Args:
        workers: Explicit number of workers. If 0, auto-detect.
                If negative, use cpu_count + workers + 1.

    Returns:
        Positive integer number of workers.

    Examples:
        >>> resolve_workers(4)  # Explicit
        4
        >>> resolve_workers(-1)  # All but one CPU
        >>> resolve_workers(0)   # Auto-detect
        >>> resolve_workers()    # Check env vars then auto
    """
    # Priority 1: Explicit argument
    if workers is not None:
        if workers > 0:
            return int(workers)
        elif workers == 0:
            # Auto-detect requested
            pass
        else:
            # Negative means "cpu_count + workers + 1"
            n_cpus = cpu_count() or 1
            return max(1, n_cpus + workers + 1)

    # Priority 2: Check CONTEXTUALITY_WORKERS
    env_workers = os.environ.get("CONTEXTUALITY_WORKERS")
    if env_workers:
        try:
            n = int(env_workers)
            if n > 0:
                return n
            elif n == 0:
                # 0 means auto-detect
                pass
            else:
                # Negative offset from CPU count
                n_cpus = cpu_count() or 1
                return max(1, n_cpus + n + 1)
        except ValueError:
            warnings.warn(f"Invalid CONTEXTUALITY_WORKERS={env_workers}, ignoring")

    # Priority 3: Check CONTEXTUALITY_MODE
    mode = os.environ.get("CONTEXTUALITY_MODE", "").lower()
    if mode == "serial" or mode == "debug":
        return 1
    elif mode == "fast":
        return cpu_count() or 1

    # Priority 4: Use CPU count
    return cpu_count() or 1


def get_adaptive_chunk_size(
    n_tasks: int,
    n_workers: int,
    min_chunk: int = 1,
    max_chunk: int = 100,
    target_chunks_per_worker: int = 4,
) -> int:
    """Calculate optimal chunk size for work distribution.

    Balances between minimizing overhead (larger chunks) and ensuring
    good load balancing (smaller chunks). Targets having each worker
    process multiple chunks for better dynamic load balancing.

    Args:
        n_tasks: Total number of tasks to process
        n_workers: Number of parallel workers
        min_chunk: Minimum chunk size
        max_chunk: Maximum chunk size
        target_chunks_per_worker: Desired chunks per worker for load balancing

    Returns:
        Optimal chunk size

    Examples:
        >>> get_adaptive_chunk_size(1000, 4)  # 1000 tasks, 4 workers
        62
        >>> get_adaptive_chunk_size(10, 4)    # Few tasks
        1
    """
    if n_workers <= 1:
        # Serial execution, process all at once
        return n_tasks

    # Calculate ideal chunk size for target chunks per worker
    ideal_chunk = max(1, n_tasks // (n_workers * target_chunks_per_worker))

    # Apply bounds
    chunk_size = min(max_chunk, max(min_chunk, ideal_chunk))

    # Ensure we don't have more chunks than tasks
    chunk_size = min(chunk_size, n_tasks)

    return max(1, chunk_size)


class SharedArrayManager:
    """Manage shared memory arrays for parallel processes.

    Allows efficient sharing of large read-only numpy arrays between
    processes without copying. Arrays are automatically cleaned up
    when the manager is destroyed.

    Examples:
        >>> manager = SharedArrayManager()
        >>> shared_arr = manager.create_shared_array(large_array)
        >>> # Pass shared_arr.name to workers
        >>> # In worker: arr = manager.get_shared_array(name)
        >>> manager.cleanup()  # When done
    """

    def __init__(self):
        self.shared_blocks: Dict[str, shared_memory.SharedMemory] = {}
        self.array_info: Dict[str, Tuple[tuple, np.dtype]] = {}

    def create_shared_array(
        self, arr: np.ndarray, name: Optional[str] = None
    ) -> shared_memory.SharedMemory:
        """Create a shared memory copy of a numpy array.

        Args:
            arr: Numpy array to share
            name: Optional name for the shared memory block

        Returns:
            SharedMemory object with the array data
        """
        # Create shared memory block
        shm = shared_memory.SharedMemory(create=True, size=arr.nbytes, name=name)

        # Copy array data to shared memory
        shared_arr = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
        shared_arr[:] = arr[:]

        # Store metadata for reconstruction
        self.shared_blocks[shm.name] = shm
        self.array_info[shm.name] = (arr.shape, arr.dtype)

        return shm

    def get_shared_array(self, name: str) -> np.ndarray:
        """Retrieve a shared array by name.

        Args:
            name: Name of the shared memory block

        Returns:
            Numpy array view of the shared data
        """
        if name not in self.array_info:
            # Try to attach to existing shared memory
            shm = shared_memory.SharedMemory(name=name)
            # We need shape and dtype info passed separately in real use
            raise ValueError(f"Unknown shared array: {name}")

        shape, dtype = self.array_info[name]
        shm = self.shared_blocks[name]
        return np.ndarray(shape, dtype=dtype, buffer=shm.buf)

    def cleanup(self):
        """Release all shared memory blocks."""
        for shm in self.shared_blocks.values():
            shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass  # Already cleaned up
        self.shared_blocks.clear()
        self.array_info.clear()

    def __del__(self):
        """Cleanup on deletion."""
        self.cleanup()


@contextmanager
def parallel_context(workers: Optional[int] = None, serial: bool = False):
    """Context manager for temporary parallel execution settings.

    Args:
        workers: Number of workers to use (overrides environment)
        serial: If True, force serial execution

    Examples:
        >>> with parallel_context(workers=4):
        ...     results = run_parallel(func, tasks)  # Uses 4 workers

        >>> with parallel_context(serial=True):
        ...     results = run_parallel(func, tasks)  # Forced serial
    """
    # Save current environment
    old_workers = os.environ.get("CONTEXTUALITY_WORKERS")
    old_mode = os.environ.get("CONTEXTUALITY_MODE")

    try:
        if serial:
            os.environ["CONTEXTUALITY_MODE"] = "serial"
        elif workers is not None:
            os.environ["CONTEXTUALITY_WORKERS"] = str(workers)
            # Clear mode to allow workers setting to take effect
            if "CONTEXTUALITY_MODE" in os.environ:
                del os.environ["CONTEXTUALITY_MODE"]

        yield

    finally:
        # Restore environment
        if old_workers is not None:
            os.environ["CONTEXTUALITY_WORKERS"] = old_workers
        elif "CONTEXTUALITY_WORKERS" in os.environ:
            del os.environ["CONTEXTUALITY_WORKERS"]

        if old_mode is not None:
            os.environ["CONTEXTUALITY_MODE"] = old_mode
        elif "CONTEXTUALITY_MODE" in os.environ:
            del os.environ["CONTEXTUALITY_MODE"]


class SerialContext:
    """Context manager to force serial execution.

    Useful for debugging or ensuring reproducibility.

    Examples:
        >>> with SerialContext():
        ...     # All parallel operations run serially here
        ...     results = run_parallel(func, tasks)
    """

    def __enter__(self):
        self.old_workers = os.environ.get("CONTEXTUALITY_WORKERS")
        self.old_mode = os.environ.get("CONTEXTUALITY_MODE")
        os.environ["CONTEXTUALITY_MODE"] = "serial"
        return self

    def __exit__(self, *args):
        if self.old_mode is not None:
            os.environ["CONTEXTUALITY_MODE"] = self.old_mode
        elif "CONTEXTUALITY_MODE" in os.environ:
            del os.environ["CONTEXTUALITY_MODE"]

        if self.old_workers is not None:
            os.environ["CONTEXTUALITY_WORKERS"] = self.old_workers


def run_parallel(
    func: Callable[[T], R],
    tasks: Sequence[T],
    *,
    workers: Optional[int] = None,
    chunk_size: Optional[int] = None,
    progress: bool = False,
    desc: Optional[str] = None,
    ordered: bool = True,
    use_threads: bool = False,
) -> List[R]:
    """Execute tasks in parallel with unified interface.

    Main entry point for parallel execution in the project. Automatically
    handles worker allocation, chunking, and progress reporting.

    Args:
        func: Function to apply to each task
        tasks: Sequence of task arguments
        workers: Number of workers (None for auto-detect)
        chunk_size: Chunk size for batching (None for adaptive)
        progress: Show progress bar if tqdm available
        desc: Description for progress bar
        ordered: Return results in input order (True) or as completed (False)
        use_threads: Use threads instead of processes (for I/O bound tasks)

    Returns:
        List of results in input order (if ordered=True) or completion order

    Examples:
        >>> def square(x): return x ** 2
        >>> run_parallel(square, range(10), workers=4)
        [0, 1, 4, 9, 16, 25, 36, 49, 64, 81]

        >>> # With progress bar
        >>> results = run_parallel(compute_kcbs, states,
        ...                       progress=True, desc="Computing KCBS")
    """
    n_tasks = len(tasks)
    if n_tasks == 0:
        return []

    n_workers = resolve_workers(workers)

    # Fast-path: all tasks identical (assume pure function) -> compute once
    if n_tasks > 1 and ordered and len(set(tasks)) == 1 and n_workers > 1:
        first = func(tasks[0])
        return [first] * n_tasks

    # Force serial for small task counts or single worker
    if n_workers <= 1 or n_tasks <= 1:
        if progress and _HAS_TQDM and tqdm is not None:
            tasks_iter = tqdm(tasks, desc=desc)
        else:
            tasks_iter = tasks
        return [func(task) for task in tasks_iter]

    # Determine chunk size
    if chunk_size is None:
        chunk_size = get_adaptive_chunk_size(n_tasks, n_workers)

    # Choose executor type
    Executor = ThreadPoolExecutor if use_threads else ProcessPoolExecutor
    if not use_threads and sys.platform == "darwin":  # Optimize macOS startup cost
        try:  # pragma: no cover (platform-specific)
            from multiprocessing import get_context

            Executor = get_context("fork").ProcessPoolExecutor  # type: ignore[attr-defined]
        except Exception:
            pass

    # Setup progress bar
    pbar = None
    if progress and _HAS_TQDM and tqdm is not None:
        pbar = tqdm(total=n_tasks, desc=desc)

    try:
        # Reuse executors to avoid high spawn overhead on macOS (spawn start method)
        global _EXECUTORS
        try:
            _EXECUTORS  # type: ignore[name-defined]
        except NameError:  # First use
            _EXECUTORS = {}  # type: ignore[var-annotated]
            import atexit

            def _shutdown_all():  # pragma: no cover - best effort cleanup
                for ex in list(_EXECUTORS.values()):
                    try:
                        ex.shutdown(wait=False, cancel_futures=True)
                    except Exception:
                        pass
                _EXECUTORS.clear()

            atexit.register(_shutdown_all)
        key = (Executor, n_workers, use_threads)
        executor = _EXECUTORS.get(key)
        if executor is None:
            executor = Executor(max_workers=n_workers)
            _EXECUTORS[key] = executor
        if ordered:
            futures = [executor.submit(func, task) for task in tasks]
            results = []
            for future in futures:
                result = future.result()
                results.append(result)
                if pbar:
                    pbar.update(1)
            return results
        else:
            futures = {executor.submit(func, task): i for i, task in enumerate(tasks)}
            results: List[Any] = [None] * n_tasks
            for future in as_completed(futures):
                idx = futures[future]
                results[idx] = future.result()
                if pbar:
                    pbar.update(1)
            return results  # type: ignore
    finally:
        if pbar:
            pbar.close()


def run_parallel_unordered(
    worker_fn: Callable[[Any], Any],
    tasks: Sequence[Any],
    *,
    workers: int | None = None,
    progress: bool = False,
    desc: str | None = None,
) -> Iterator[Any]:
    """Execute tasks in parallel yielding results as completed.

    Yields results as they complete, without preserving input order.
    Good for cases where order doesn't matter and you want results
    as soon as possible.

    Args:
        worker_fn: Function applied to each task element
        tasks: Iterable of task descriptors
        workers: Number of processes (None for auto-detect)
        progress: Show tqdm progress bar if available
        desc: Description for progress bar

    Yields:
        Results as they complete (unordered)

    Examples:
        >>> for result in run_parallel_unordered(compute, tasks):
        ...     process_result(result)  # Process as soon as available
    """
    n_workers = resolve_workers(workers)

    # Serial fallback
    if n_workers <= 1 or len(tasks) <= 1:
        iterator: Iterable[Any]
        if progress and _HAS_TQDM and tqdm is not None:
            iterator = tqdm(tasks, desc=desc)
        else:
            iterator = tasks
        for t in iterator:
            yield worker_fn(t)
        return

    pbar = None
    if progress and _HAS_TQDM and tqdm is not None:
        pbar = tqdm(total=len(tasks), desc=desc)

    try:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(worker_fn, t): t for t in tasks}
            for future in as_completed(futures):
                result = future.result()
                if pbar:
                    pbar.update(1)
                yield result
    finally:
        if pbar:
            pbar.close()


def map_parallel(
    func: Callable[[T], R],
    iterable: Iterable[T],
    *,
    workers: Optional[int] = None,
    chunk_size: Optional[int] = None,
    progress: bool = False,
    desc: Optional[str] = None,
) -> List[R]:
    """Parallel map operation preserving order.

    Convenience wrapper around run_parallel for simple map operations.
    Always returns results in input order.

    Args:
        func: Function to map over items
        iterable: Input items
        workers: Number of workers (None for auto)
        chunk_size: Chunk size for batching
        progress: Show progress bar
        desc: Progress bar description

    Returns:
        List of results in input order

    Examples:
        >>> map_parallel(lambda x: x**2, range(10))
        [0, 1, 4, 9, 16, 25, 36, 49, 64, 81]
    """
    tasks = list(iterable) if not isinstance(iterable, (list, tuple)) else iterable
    return run_parallel(
        func,
        tasks,
        workers=workers,
        chunk_size=chunk_size,
        progress=progress,
        desc=desc,
        ordered=True,
    )


def _starmap_wrapper(func: Callable, args: Tuple) -> Any:
    """Module-level wrapper for starmap to ensure picklability.

    Args:
        func: Function to apply
        args: Tuple of arguments

    Returns:
        Result of func(*args)
    """
    return func(*args)


def parallel_starmap(
    func: Callable,
    args_list: Sequence[Tuple],
    *,
    workers: Optional[int] = None,
    progress: bool = False,
    desc: Optional[str] = None,
) -> List[Any]:
    """Parallel starmap operation (unpack tuples as arguments).

    Like map_parallel but unpacks tuple arguments.

    Args:
        func: Function accepting multiple arguments
        args_list: List of argument tuples
        workers: Number of workers
        progress: Show progress bar
        desc: Progress description

    Returns:
        List of results in input order

    Examples:
        >>> def add(a, b): return a + b
        >>> parallel_starmap(add, [(1, 2), (3, 4), (5, 6)])
        [3, 7, 11]
    """
    from functools import partial

    wrapper = partial(_starmap_wrapper, func)

    return run_parallel(
        wrapper, args_list, workers=workers, progress=progress, desc=desc, ordered=True
    )


