from src.utils import parallel


def _square(value):
    return value * value


def test_resolve_workers_supports_publication_conventions(monkeypatch):
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 8)
    monkeypatch.delenv("CONTEXTUALITY_WORKERS", raising=False)
    monkeypatch.delenv("CONTEXTUALITY_MODE", raising=False)

    assert parallel.resolve_workers(3) == 3
    assert parallel.resolve_workers(0) == 8
    assert parallel.resolve_workers(-1) == 8
    assert parallel.resolve_workers(-2) == 7

    monkeypatch.setenv("CONTEXTUALITY_WORKERS", "4")
    assert parallel.resolve_workers() == 4
    monkeypatch.delenv("CONTEXTUALITY_WORKERS")
    monkeypatch.setenv("CONTEXTUALITY_MODE", "serial")
    assert parallel.resolve_workers() == 1


def test_run_parallel_unordered_serial_and_process_paths(monkeypatch):
    class FakeFuture:
        def __init__(self, function, task):
            self.function = function
            self.task = task

        def result(self):
            return self.function(self.task)

    class FakeExecutor:
        def __init__(self, max_workers):
            assert max_workers == 2

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def submit(self, function, task):
            return FakeFuture(function, task)

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(parallel, "as_completed", lambda futures: reversed(futures))

    tasks = [1, 2, 3, 4]

    serial = list(parallel.run_parallel_unordered(_square, tasks, workers=1))
    process = list(parallel.run_parallel_unordered(_square, tasks, workers=2))

    assert serial == [1, 4, 9, 16]
    assert process == [16, 9, 4, 1]
    assert list(parallel.run_parallel_unordered(_square, [], workers=2)) == []
