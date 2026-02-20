"""KCBS violation-weighted metric over SCS grid and time for QKT.

For each grid point (theta, phi), accumulate the total violation value above
2 + tol across n kicks, then average this total over all grid points to get a
single number for the whole grid. Do NOT average across kicks.
"""

from __future__ import annotations

import os
import sys
import json
import subprocess

# Use unified parallel framework instead of direct ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Iterable, Tuple, Sequence

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


def _sample_sphere_haar(
    rng: np.random.Generator, n_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sample (theta, phi) uniformly on the sphere.

    This corresponds to the rotation-invariant (Haar-induced) measure on S^2:
    dΩ = sin(theta) dtheta dphi.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be >= 1")
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_samples)
    mu = rng.uniform(-1.0, 1.0, size=n_samples)
    theta = np.arccos(mu)
    return theta, phi


def _stderr(samples: np.ndarray) -> float:
    n = int(samples.size)
    if n <= 1:
        return float("nan")
    return float(np.std(samples, ddof=1) / np.sqrt(n))


# Ensure .env is loaded when running this module directly or via script
try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
except Exception:
    pass

# Handle imports for both direct execution and module import
if __name__ == "__main__":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    from src.kcbs.optimize import kcbs_violation_result as kcbs_violation_result
    from src.qkt.scs_states import scs
    from src.systems.qkt.unitary import U_qkt
    from src.utils.parallel import run_parallel, resolve_workers
else:
    from ..kcbs.optimize import kcbs_violation_result as kcbs_violation_result
    from .scs_states import scs
    from ..systems.qkt.unitary import U_qkt
    from ..utils.parallel import run_parallel, resolve_workers


_DEF_TOL = 1e-2


# Helper wrapper to centralize KCBS trials control via env (Option C implementation)
def _kcbs_eval(
    rho: np.ndarray, x0: np.ndarray | None = None
):  # returns (value, params)
    trials = int(os.environ.get("KCBS_TRIALS", "3"))
    try:
        from src.kcbs import optimize as kcbs_opt

        return kcbs_opt.kcbs_violation_result(rho, n_trials=trials, x0=x0)
    except Exception:  # pragma: no cover
        from ..kcbs import optimize as kcbs_opt  # type: ignore

        return kcbs_opt.kcbs_violation_result(rho, n_trials=trials, x0=x0)


# ---- Run logging and optional git commit helpers (shared style with average_contour) ----
DEFAULT_ENV_KEYS = [
    "PYTHONHASHSEED",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLAS",
    "LAPACK",
]


def _safe_json(value):
    try:
        return json.dumps(value, indent=2, sort_keys=True, default=str)
    except Exception:
        return repr(value)


def _collect_env(keys=None):
    env = {}
    if keys is None:
        keys = DEFAULT_ENV_KEYS.copy()
        for k in os.environ:
            if k.startswith(
                (
                    "QKT_",
                    "PROJECT_",
                    "CACHE_",
                    "NUMPY_",
                    "MPLCONFIGDIR",
                    "PYTHON",
                    "PIP_",
                    "CONTEXTUALITY_",
                )
            ):
                keys.append(k)
        seen = set()
        keys = [k for k in keys if not (k in seen or seen.add(k))]
    for k in keys:
        v = os.environ.get(k)
        if v is not None:
            env[k] = v
    return env


def _get_git_short_sha(cwd: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
        )
        sha = out.decode().strip()
        return sha or None
    except Exception:
        return None


def _git_is_repo(cwd: Path) -> bool:
    try:
        subprocess.check_call(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(cwd),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception:
        return False


def _git_add_and_commit(cwd: Path, paths: list[Path], message: str) -> bool:
    try:
        rels = [os.path.relpath(p, cwd) for p in paths]
        subprocess.check_call(["git", "add", "--"] + rels, cwd=str(cwd))
        subprocess.check_call(["git", "commit", "-m", message], cwd=str(cwd))
        return True
    except Exception:
        return False


def _write_markdown_log(
    data_dir: Path,
    plot_path: Path,
    params: dict,
    env_keys=None,
    title: str = "Lyapunov Run",
) -> Path:
    """Write experiment result to markdown log file."""
    data_dir.mkdir(parents=True, exist_ok=True)

    date = datetime.now().strftime("%Y-%m-%d")
    md_filename = f"lyapunov_{date}.md"
    md_path = data_dir / md_filename
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    env_map = _collect_env(env_keys)
    git_sha = _get_git_short_sha(cwd=Path.cwd())
    params_str = _safe_json(params)
    env_str = _safe_json(env_map)
    try:
        rel_image = os.path.relpath(plot_path, md_path.parent)
    except Exception:
        rel_image = str(plot_path)
    is_new_file = not md_path.exists()
    if is_new_file:
        header = f"""# Lyapunov Results - {date}

Daily log of all Lyapunov experiments.

---

"""
        entry = header
    else:
        entry = "\n---\n\n"
    entry += f"""## {title} - {ts}

- **Timestamp:** {ts}
- **Plot file:** {plot_path.name}
- **Git commit:** {git_sha or "N/A"}

![KCBS Violation Weight vs Kappa]({rel_image})

### Parameters
```json
{params_str}
```

### Environment
```json
{env_str}
```
"""
    with open(md_path, "a", encoding="utf-8") as f:
        f.write(entry)
    return md_path


def _grid(resolution: int) -> Tuple[np.ndarray, np.ndarray]:
    if resolution is None or resolution < 2:
        raise ValueError("resolution must be >= 2")
    theta = np.linspace(0, np.pi, resolution)
    phi = np.linspace(0, 2 * np.pi, resolution)
    return theta, phi


# ---------------------------------------------------------------------------
# Haar-uniform Monte Carlo sampling variants
# ---------------------------------------------------------------------------


def _compute_sample_haar(
    idx: int,
    th: float,
    ph: float,
    U_cache: Sequence[np.ndarray],
    n_steps: int,
    tolerance: float,
    warm_start: bool,
) -> Tuple[int, float]:
    """Compute violation weight for a single (theta, phi) sample."""
    rho0 = scs(th, ph)
    last_params = None
    weight = 0.0
    for n in range(n_steps):
        rho_n = U_cache[n] @ rho0 @ U_cache[n].conj().T
        v, params = (
            _kcbs_eval(rho_n, x0=last_params) if warm_start else _kcbs_eval(rho_n)
        )
        if v is not None:
            excess = v - (2.0 + tolerance)
            if excess > 0:
                weight += excess
        if params is not None:
            last_params = params
    return idx, weight


def _compute_sample_haar_max(
    idx: int,
    th: float,
    ph: float,
    U_cache: Sequence[np.ndarray],
    n_steps: int,
    tolerance: float,
    warm_start: bool,
    normalize: bool,
) -> Tuple[int, float]:
    """Compute max violation for a single (theta, phi) sample."""
    CLASSICAL_BOUND = 2.0
    QUANTUM_BOUND = np.sqrt(5)
    NORMALIZATION_FACTOR = QUANTUM_BOUND - CLASSICAL_BOUND

    rho0 = scs(th, ph)
    last_params = None
    max_violation = CLASSICAL_BOUND
    for n in range(n_steps):
        rho_n = U_cache[n] @ rho0 @ U_cache[n].conj().T
        v, params = (
            _kcbs_eval(rho_n, x0=last_params) if warm_start else _kcbs_eval(rho_n)
        )
        if v is not None and v > max_violation:
            max_violation = v
        if params is not None:
            last_params = params

    if normalize:
        if max_violation > CLASSICAL_BOUND + tolerance:
            result = (max_violation - CLASSICAL_BOUND) / NORMALIZATION_FACTOR
            result = min(1.0, max(0.0, result))
        else:
            result = 0.0
    else:
        result = max(0.0, max_violation - CLASSICAL_BOUND)
    return idx, result


def _soft_weight(value: float, threshold: float, width: float) -> float:
    """Logistic-weighted indicator around the threshold.

    Returns values in [0, 1]. For width <= 0, it reduces to a hard threshold.
    """
    if width <= 0.0:
        return 1.0 if value > threshold else 0.0

    x = (value - threshold) / width
    # numerically stable logistic
    if x >= 0:
        ex = np.exp(-x)
        return float(1.0 / (1.0 + ex))
    ex = np.exp(x)
    return float(ex / (1.0 + ex))


def _compute_sample_haar_binary(
    idx: int,
    th: float,
    ph: float,
    U_cache: Sequence[np.ndarray],
    n_steps: int,
    tolerance: float,
    warm_start: bool,
) -> Tuple[int, float]:
    """Compute binary violation count for a single (theta, phi) sample."""
    rho0 = scs(th, ph)
    last_params = None
    count = 0.0
    for n in range(n_steps):
        rho_n = U_cache[n] @ rho0 @ U_cache[n].conj().T
        v, params = (
            _kcbs_eval(rho_n, x0=last_params) if warm_start else _kcbs_eval(rho_n)
        )
        if v is not None and v > (2.0 + tolerance):
            count += 1.0
        if params is not None:
            last_params = params
    return idx, count


def _compute_sample_haar_soft_binary(
    idx: int,
    th: float,
    ph: float,
    U_cache: Sequence[np.ndarray],
    n_steps: int,
    tolerance: float,
    soft_width: float,
    warm_start: bool,
) -> Tuple[int, float]:
    """Compute soft binary violation weight for a single (theta, phi) sample.

    Aggregates a logistic weight around the threshold (2 + tol) at each step,
    and returns the mean over steps (range ~[0, 1]).
    """
    rho0 = scs(th, ph)
    last_params = None
    thr = 2.0 + tolerance
    acc = 0.0
    for n in range(n_steps):
        rho_n = U_cache[n] @ rho0 @ U_cache[n].conj().T
        v, params = (
            _kcbs_eval(rho_n, x0=last_params) if warm_start else _kcbs_eval(rho_n)
        )
        if v is not None:
            acc += _soft_weight(float(v), thr, soft_width)
        if params is not None:
            last_params = params
    return idx, acc / float(max(1, n_steps))


def kcbs_violation_count_haar(
    p: float,
    kappa: float,
    n_steps: int = 10,
    n_samples: int = 100,
    tolerance: float = _DEF_TOL,
    warm_start: bool = True,
    seed: int | None = None,
) -> Tuple[float, float]:
    """Average violation weight using Haar-uniform sampling on the sphere.

    Samples (theta, phi) uniformly with respect to the rotation-invariant
    measure dOmega = sin(theta) dtheta dphi.

    Returns:
        (mean, stderr): Mean violation weight and standard error of the mean.
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be >= 1")
    if n_samples <= 0:
        raise ValueError("n_samples must be >= 1")

    rng = np.random.default_rng(seed)
    theta, phi = _sample_sphere_haar(rng, n_samples)
    U_cache = [U_qkt(p, kappa, n + 1) for n in range(n_steps)]
    per_sample = np.zeros(n_samples, dtype=float)

    workers = resolve_workers()
    if workers > 1:
        args = [
            (i, theta[i], phi[i], U_cache, n_steps, tolerance, warm_start)
            for i in range(n_samples)
        ]
        results = run_parallel(
            _compute_sample_haar_wrapper,
            args,
            workers=min(workers, n_samples),
            ordered=False,
            progress=False,
        )
        with tqdm(total=n_samples, desc="Haar samples", leave=False) as pbar:
            for idx, val in results:
                per_sample[idx] = val
                pbar.update(1)
    else:
        with tqdm(total=n_samples, desc="Haar samples", leave=False) as pbar:
            for i in range(n_samples):
                _, val = _compute_sample_haar(
                    i, theta[i], phi[i], U_cache, n_steps, tolerance, warm_start
                )
                per_sample[i] = val
                pbar.update(1)

    return float(np.mean(per_sample)), _stderr(per_sample)


def _compute_sample_haar_wrapper(args):
    """Wrapper for parallel execution of _compute_sample_haar."""
    return _compute_sample_haar(*args)


def kcbs_max_violation_haar(
    p: float,
    kappa: float,
    n_steps: int = 10,
    n_samples: int = 100,
    tolerance: float = _DEF_TOL,
    warm_start: bool = True,
    normalize: bool = True,
    seed: int | None = None,
) -> Tuple[float, float]:
    """Average max violation using Haar-uniform sampling on the sphere.

    Returns:
        (mean, stderr): Mean of max violations and standard error of the mean.
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be >= 1")
    if n_samples <= 0:
        raise ValueError("n_samples must be >= 1")

    rng = np.random.default_rng(seed)
    theta, phi = _sample_sphere_haar(rng, n_samples)
    U_cache = [U_qkt(p, kappa, n + 1) for n in range(n_steps)]
    per_sample = np.zeros(n_samples, dtype=float)

    workers = resolve_workers()
    if workers > 1:
        args = [
            (i, theta[i], phi[i], U_cache, n_steps, tolerance, warm_start, normalize)
            for i in range(n_samples)
        ]
        results = run_parallel(
            _compute_sample_haar_max_wrapper,
            args,
            workers=min(workers, n_samples),
            ordered=False,
            progress=False,
        )
        with tqdm(total=n_samples, desc="Haar samples (max)", leave=False) as pbar:
            for idx, val in results:
                per_sample[idx] = val
                pbar.update(1)
    else:
        with tqdm(total=n_samples, desc="Haar samples (max)", leave=False) as pbar:
            for i in range(n_samples):
                _, val = _compute_sample_haar_max(
                    i,
                    theta[i],
                    phi[i],
                    U_cache,
                    n_steps,
                    tolerance,
                    warm_start,
                    normalize,
                )
                per_sample[i] = val
                pbar.update(1)

    return float(np.mean(per_sample)), _stderr(per_sample)


def _compute_sample_haar_max_wrapper(args):
    """Wrapper for parallel execution of _compute_sample_haar_max."""
    return _compute_sample_haar_max(*args)


def kcbs_violation_binary_haar(
    p: float,
    kappa: float,
    n_steps: int = 10,
    n_samples: int = 100,
    tolerance: float = _DEF_TOL,
    warm_start: bool = True,
    seed: int | None = None,
) -> Tuple[float, float]:
    """Average binary violation count using Haar-uniform sampling.

    Returns:
        (mean, stderr): Mean violation count and standard error of the mean.
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be >= 1")
    if n_samples <= 0:
        raise ValueError("n_samples must be >= 1")

    rng = np.random.default_rng(seed)
    theta, phi = _sample_sphere_haar(rng, n_samples)
    U_cache = [U_qkt(p, kappa, n + 1) for n in range(n_steps)]
    per_sample = np.zeros(n_samples, dtype=float)

    workers = resolve_workers()
    if workers > 1:
        args = [
            (i, theta[i], phi[i], U_cache, n_steps, tolerance, warm_start)
            for i in range(n_samples)
        ]
        results = run_parallel(
            _compute_sample_haar_binary_wrapper,
            args,
            workers=min(workers, n_samples),
            ordered=False,
            progress=False,
        )
        with tqdm(total=n_samples, desc="Haar samples (binary)", leave=False) as pbar:
            for idx, val in results:
                per_sample[idx] = val
                pbar.update(1)
    else:
        with tqdm(total=n_samples, desc="Haar samples (binary)", leave=False) as pbar:
            for i in range(n_samples):
                _, val = _compute_sample_haar_binary(
                    i, theta[i], phi[i], U_cache, n_steps, tolerance, warm_start
                )
                per_sample[i] = val
                pbar.update(1)

    return float(np.mean(per_sample)), _stderr(per_sample)


def _compute_sample_haar_binary_wrapper(args):
    """Wrapper for parallel execution of _compute_sample_haar_binary."""
    return _compute_sample_haar_binary(*args)


def kcbs_violation_soft_binary_haar(
    p: float,
    kappa: float,
    n_steps: int = 10,
    n_samples: int = 100,
    tolerance: float = _DEF_TOL,
    soft_width: float = 0.05,
    warm_start: bool = True,
    seed: int | None = None,
    progress: bool = True,
) -> Tuple[float, float]:
    """Average soft-binary violation weight using Haar-uniform sampling.

    Each step contributes a logistic weight around the threshold (2 + tol).
    The per-sample aggregate is averaged over steps, so output is ~[0, 1].

    Returns:
        (mean, stderr): Mean soft-binary weight and standard error of the mean.
    """
    per_sample = kcbs_violation_soft_binary_haar_distribution(
        p,
        kappa,
        n_steps=n_steps,
        n_samples=n_samples,
        tolerance=tolerance,
        soft_width=soft_width,
        warm_start=warm_start,
        seed=seed,
        progress=progress,
    )
    return float(np.mean(per_sample)), _stderr(per_sample)


def _compute_sample_haar_soft_binary_wrapper(args):
    """Wrapper for parallel execution of _compute_sample_haar_soft_binary."""
    return _compute_sample_haar_soft_binary(*args)


def kcbs_violation_soft_binary_haar_distribution(
    p: float,
    kappa: float,
    n_steps: int = 10,
    n_samples: int = 100,
    tolerance: float = _DEF_TOL,
    soft_width: float = 0.05,
    warm_start: bool = True,
    seed: int | None = None,
    progress: bool = True,
) -> np.ndarray:
    """Return per-sample soft-binary occupancy distribution at fixed kappa.

    Each sample corresponds to one Haar-uniform initial spin coherent state.
    The per-sample score is the mean over steps of the logistic-weighted
    indicator around the threshold (2 + tol), so values are ~[0, 1].
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be >= 1")
    if n_samples <= 0:
        raise ValueError("n_samples must be >= 1")

    rng = np.random.default_rng(seed)
    theta, phi = _sample_sphere_haar(rng, n_samples)
    U_cache = [U_qkt(p, kappa, n + 1) for n in range(n_steps)]
    per_sample = np.zeros(n_samples, dtype=float)

    workers = resolve_workers()
    if workers > 1:
        args = [
            (i, theta[i], phi[i], U_cache, n_steps, tolerance, soft_width, warm_start)
            for i in range(n_samples)
        ]
        results = run_parallel(
            _compute_sample_haar_soft_binary_wrapper,
            args,
            workers=min(workers, n_samples),
            ordered=False,
            progress=False,
        )
        with tqdm(
            total=n_samples,
            desc="Haar samples (soft binary)",
            leave=False,
            disable=not progress,
        ) as pbar:
            for idx, val in results:
                per_sample[idx] = val
                pbar.update(1)
    else:
        with tqdm(
            total=n_samples,
            desc="Haar samples (soft binary)",
            leave=False,
            disable=not progress,
        ) as pbar:
            for i in range(n_samples):
                _, val = _compute_sample_haar_soft_binary(
                    i,
                    theta[i],
                    phi[i],
                    U_cache,
                    n_steps,
                    tolerance,
                    soft_width,
                    warm_start,
                )
                per_sample[i] = val
                pbar.update(1)

    return per_sample


def kcbs_violation_soft_binary_haar_stats(
    p: float,
    kappa: float,
    n_steps: int = 10,
    n_samples: int = 100,
    tolerance: float = _DEF_TOL,
    soft_width: float = 0.05,
    warm_start: bool = True,
    seed: int | None = None,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    progress: bool = True,
) -> tuple[float, float, float, np.ndarray]:
    """Soft-binary mean, stderr, std, and quantiles across Haar samples."""
    per_sample = kcbs_violation_soft_binary_haar_distribution(
        p,
        kappa,
        n_steps=n_steps,
        n_samples=n_samples,
        tolerance=tolerance,
        soft_width=soft_width,
        warm_start=warm_start,
        seed=seed,
        progress=progress,
    )
    finite = per_sample[np.isfinite(per_sample)]
    if finite.size == 0:
        mean = float("nan")
        stderr = float("nan")
        std = float("nan")
        qvals = np.full((len(tuple(quantiles)),), float("nan"), dtype=float)
        return mean, stderr, std, qvals

    mean = float(np.mean(finite))
    stderr = _stderr(finite)
    std = float(np.std(finite, ddof=1)) if finite.size >= 2 else 0.0
    q = tuple(float(q) for q in quantiles)
    qvals = np.asarray(np.quantile(finite, q), dtype=float)
    return mean, stderr, std, qvals


# ---------------------------------------------------------------------------
# Kappa sweep with Haar sampling
# ---------------------------------------------------------------------------


def _kappa_worker_haar(args):
    """Worker for parallel kappa sweep with Haar sampling (sum mode)."""
    i, kval, p, n_steps, n_samples, tolerance, seed = args
    import os

    saved_workers = os.environ.get("CONTEXTUALITY_WORKERS")
    try:
        os.environ["CONTEXTUALITY_WORKERS"] = "1"
        mean, stderr = kcbs_violation_count_haar(
            p, kval, n_steps, n_samples, tolerance, seed=seed
        )
    finally:
        if saved_workers is not None:
            os.environ["CONTEXTUALITY_WORKERS"] = saved_workers
        elif "CONTEXTUALITY_WORKERS" in os.environ:
            del os.environ["CONTEXTUALITY_WORKERS"]
    return i, mean, stderr


def kcbs_violation_count_vs_kappa_haar(
    p: float,
    kappas: Iterable[float],
    n_steps: int = 10,
    n_samples: int = 100,
    tolerance: float = _DEF_TOL,
    seed: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute violation weight vs kappa using Haar sampling.

    Returns:
        (means, stderrs): Arrays of mean and standard error for each kappa.
    """
    kappas = list(kappas)
    means = np.zeros(len(kappas), dtype=float)
    stderrs = np.zeros(len(kappas), dtype=float)

    # Generate per-kappa seeds for reproducibility
    rng = np.random.default_rng(seed)
    seeds = [int(rng.integers(0, 2**31)) for _ in kappas]

    workers = resolve_workers()
    workers = max(1, min(workers, len(kappas) if len(kappas) > 0 else 1))

    if workers == 1 or len(kappas) == 0:
        for idx, kval in enumerate(
            tqdm(kappas, desc="sweep kappa (Haar)", leave=False)
        ):
            mean, stderr = kcbs_violation_count_haar(
                p, kval, n_steps, n_samples, tolerance, seed=seeds[idx]
            )
            means[idx] = mean
            stderrs[idx] = stderr
        return means, stderrs

    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        if os.environ.get(var) is None:
            os.environ[var] = "1"

    tasks = [
        (i, kval, p, n_steps, n_samples, tolerance, seeds[i])
        for i, kval in enumerate(kappas)
    ]
    results = run_parallel(
        _kappa_worker_haar,
        tasks,
        workers=workers,
        ordered=False,
        progress=True,
        desc="sweep kappa (Haar)",
    )
    for i, mean, stderr in results:
        means[i] = mean
        stderrs[i] = stderr
    return means, stderrs


def _kappa_worker_haar_max(args):
    """Worker for parallel kappa sweep with Haar sampling (max mode)."""
    i, kval, p, n_steps, n_samples, tolerance, normalize, seed = args
    import os

    saved_workers = os.environ.get("CONTEXTUALITY_WORKERS")
    try:
        os.environ["CONTEXTUALITY_WORKERS"] = "1"
        mean, stderr = kcbs_max_violation_haar(
            p, kval, n_steps, n_samples, tolerance, normalize=normalize, seed=seed
        )
    finally:
        if saved_workers is not None:
            os.environ["CONTEXTUALITY_WORKERS"] = saved_workers
        elif "CONTEXTUALITY_WORKERS" in os.environ:
            del os.environ["CONTEXTUALITY_WORKERS"]
    return i, mean, stderr


def kcbs_max_violation_vs_kappa_haar(
    p: float,
    kappas: Iterable[float],
    n_steps: int = 10,
    n_samples: int = 100,
    tolerance: float = _DEF_TOL,
    normalize: bool = True,
    seed: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute max violation vs kappa using Haar sampling.

    Returns:
        (means, stderrs): Arrays of mean and standard error for each kappa.
    """
    kappas = list(kappas)
    means = np.zeros(len(kappas), dtype=float)
    stderrs = np.zeros(len(kappas), dtype=float)

    rng = np.random.default_rng(seed)
    seeds = [int(rng.integers(0, 2**31)) for _ in kappas]

    workers = resolve_workers()
    workers = max(1, min(workers, len(kappas) if len(kappas) > 0 else 1))

    if workers == 1 or len(kappas) == 0:
        for idx, kval in enumerate(
            tqdm(kappas, desc="sweep kappa (Haar max)", leave=False)
        ):
            mean, stderr = kcbs_max_violation_haar(
                p,
                kval,
                n_steps,
                n_samples,
                tolerance,
                normalize=normalize,
                seed=seeds[idx],
            )
            means[idx] = mean
            stderrs[idx] = stderr
        return means, stderrs

    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        if os.environ.get(var) is None:
            os.environ[var] = "1"

    tasks = [
        (i, kval, p, n_steps, n_samples, tolerance, normalize, seeds[i])
        for i, kval in enumerate(kappas)
    ]
    results = run_parallel(
        _kappa_worker_haar_max,
        tasks,
        workers=workers,
        ordered=False,
        progress=True,
        desc="sweep kappa (Haar max)",
    )
    for i, mean, stderr in results:
        means[i] = mean
        stderrs[i] = stderr
    return means, stderrs


def _kappa_worker_haar_binary(args):
    """Worker for parallel kappa sweep with Haar sampling (binary mode)."""
    i, kval, p, n_steps, n_samples, tolerance, seed = args
    import os

    saved_workers = os.environ.get("CONTEXTUALITY_WORKERS")
    try:
        os.environ["CONTEXTUALITY_WORKERS"] = "1"
        mean, stderr = kcbs_violation_binary_haar(
            p, kval, n_steps, n_samples, tolerance, seed=seed
        )
    finally:
        if saved_workers is not None:
            os.environ["CONTEXTUALITY_WORKERS"] = saved_workers
        elif "CONTEXTUALITY_WORKERS" in os.environ:
            del os.environ["CONTEXTUALITY_WORKERS"]
    return i, mean, stderr


def _kappa_worker_haar_soft_binary(args):
    """Worker for parallel kappa sweep with Haar sampling (soft-binary mode)."""
    i, kval, p, n_steps, n_samples, tolerance, soft_width, seed = args
    import os

    saved_workers = os.environ.get("CONTEXTUALITY_WORKERS")
    try:
        os.environ["CONTEXTUALITY_WORKERS"] = "1"
        mean, stderr = kcbs_violation_soft_binary_haar(
            p,
            kval,
            n_steps=n_steps,
            n_samples=n_samples,
            tolerance=tolerance,
            soft_width=soft_width,
            seed=seed,
        )
    finally:
        if saved_workers is not None:
            os.environ["CONTEXTUALITY_WORKERS"] = saved_workers
        elif "CONTEXTUALITY_WORKERS" in os.environ:
            del os.environ["CONTEXTUALITY_WORKERS"]
    return i, mean, stderr


def _kappa_worker_haar_soft_binary_stats(args):
    """Worker for parallel kappa sweep with Haar sampling (soft-binary stats)."""
    i, kval, p, n_steps, n_samples, tolerance, soft_width, quantiles, seed = args
    import os

    saved_workers = os.environ.get("CONTEXTUALITY_WORKERS")
    try:
        os.environ["CONTEXTUALITY_WORKERS"] = "1"
        mean, stderr, std, qvals = kcbs_violation_soft_binary_haar_stats(
            p,
            float(kval),
            n_steps=n_steps,
            n_samples=n_samples,
            tolerance=tolerance,
            soft_width=soft_width,
            seed=seed,
            quantiles=quantiles,
            progress=False,
        )
    finally:
        if saved_workers is not None:
            os.environ["CONTEXTUALITY_WORKERS"] = saved_workers
        elif "CONTEXTUALITY_WORKERS" in os.environ:
            del os.environ["CONTEXTUALITY_WORKERS"]

    return i, mean, stderr, std, qvals


def kcbs_violation_binary_vs_kappa_haar(
    p: float,
    kappas: Iterable[float],
    n_steps: int = 10,
    n_samples: int = 100,
    tolerance: float = _DEF_TOL,
    seed: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute binary violation count vs kappa using Haar sampling.

    Returns:
        (means, stderrs): Arrays of mean and standard error for each kappa.
    """
    kappas = list(kappas)
    means = np.zeros(len(kappas), dtype=float)
    stderrs = np.zeros(len(kappas), dtype=float)

    rng = np.random.default_rng(seed)
    seeds = [int(rng.integers(0, 2**31)) for _ in kappas]

    workers = resolve_workers()
    workers = max(1, min(workers, len(kappas) if len(kappas) > 0 else 1))

    if workers == 1 or len(kappas) == 0:
        for idx, kval in enumerate(
            tqdm(kappas, desc="sweep kappa (Haar binary)", leave=False)
        ):
            mean, stderr = kcbs_violation_binary_haar(
                p, kval, n_steps, n_samples, tolerance, seed=seeds[idx]
            )
            means[idx] = mean
            stderrs[idx] = stderr
        return means, stderrs

    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        if os.environ.get(var) is None:
            os.environ[var] = "1"

    tasks = [
        (i, kval, p, n_steps, n_samples, tolerance, seeds[i])
        for i, kval in enumerate(kappas)
    ]
    results = run_parallel(
        _kappa_worker_haar_binary,
        tasks,
        workers=workers,
        ordered=False,
        progress=True,
        desc="sweep kappa (Haar binary)",
    )
    for i, mean, stderr in results:
        means[i] = mean
        stderrs[i] = stderr
    return means, stderrs


def kcbs_violation_soft_binary_vs_kappa_haar(
    p: float,
    kappas: Iterable[float],
    n_steps: int = 10,
    n_samples: int = 100,
    tolerance: float = _DEF_TOL,
    soft_width: float = 0.05,
    seed: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute soft-binary violation weight vs kappa using Haar sampling.

    Returns:
        (means, stderrs): Arrays of mean and standard error for each kappa.
    """
    kappas = list(kappas)
    means = np.zeros(len(kappas), dtype=float)
    stderrs = np.zeros(len(kappas), dtype=float)

    rng = np.random.default_rng(seed)
    seeds = [int(rng.integers(0, 2**31)) for _ in kappas]

    workers = resolve_workers()
    workers = max(1, min(workers, len(kappas) if len(kappas) > 0 else 1))

    if workers == 1 or len(kappas) == 0:
        for idx, kval in enumerate(
            tqdm(kappas, desc="sweep kappa (Haar soft binary)", leave=False)
        ):
            mean, stderr = kcbs_violation_soft_binary_haar(
                p,
                kval,
                n_steps=n_steps,
                n_samples=n_samples,
                tolerance=tolerance,
                soft_width=soft_width,
                seed=seeds[idx],
            )
            means[idx] = mean
            stderrs[idx] = stderr
        return means, stderrs

    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        if os.environ.get(var) is None:
            os.environ[var] = "1"

    tasks = [
        (i, kval, p, n_steps, n_samples, tolerance, soft_width, seeds[i])
        for i, kval in enumerate(kappas)
    ]
    results = run_parallel(
        _kappa_worker_haar_soft_binary,
        tasks,
        workers=workers,
        ordered=False,
        progress=True,
        desc="sweep kappa (Haar soft binary)",
    )
    for i, mean, stderr in results:
        means[i] = mean
        stderrs[i] = stderr
    return means, stderrs


def kcbs_violation_soft_binary_stats_vs_kappa_haar(
    p: float,
    kappas: Iterable[float],
    n_steps: int = 10,
    n_samples: int = 100,
    tolerance: float = _DEF_TOL,
    soft_width: float = 0.05,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute soft-binary mean/std/quantiles vs kappa using Haar sampling.

    Returns:
        (means, stderrs, stds, qvals)

    Where:
        - means, stderrs, stds have shape (Nk,)
        - qvals has shape (len(quantiles), Nk) in the same order as `quantiles`
    """
    kappas = list(kappas)
    Nk = len(kappas)
    q = tuple(float(x) for x in quantiles)

    means = np.zeros(Nk, dtype=float)
    stderrs = np.zeros(Nk, dtype=float)
    stds = np.zeros(Nk, dtype=float)
    qvals = np.zeros((len(q), Nk), dtype=float)

    rng = np.random.default_rng(seed)
    seeds = [int(rng.integers(0, 2**31)) for _ in kappas]

    workers = resolve_workers()
    workers = max(1, min(workers, Nk if Nk > 0 else 1))

    if workers == 1 or Nk == 0:
        for idx, kval in enumerate(
            tqdm(kappas, desc="sweep kappa (Haar soft binary stats)", leave=False)
        ):
            mean, stderr, std, qv = kcbs_violation_soft_binary_haar_stats(
                p,
                float(kval),
                n_steps=n_steps,
                n_samples=n_samples,
                tolerance=tolerance,
                soft_width=soft_width,
                seed=seeds[idx],
                quantiles=q,
                progress=True,
            )
            means[idx] = mean
            stderrs[idx] = stderr
            stds[idx] = std
            qvals[:, idx] = qv
        return means, stderrs, stds, qvals

    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        if os.environ.get(var) is None:
            os.environ[var] = "1"

    tasks = [
        (i, kval, p, n_steps, n_samples, tolerance, soft_width, q, seeds[i])
        for i, kval in enumerate(kappas)
    ]
    results = run_parallel(
        _kappa_worker_haar_soft_binary_stats,
        tasks,
        workers=workers,
        ordered=False,
        progress=True,
        desc="sweep kappa (Haar soft binary stats)",
    )
    for i, mean, stderr, std, qv in results:
        means[i] = mean
        stderrs[i] = stderr
        stds[i] = std
        qvals[:, i] = qv
    return means, stderrs, stds, qvals


def _compute_row(
    i: int,
    th: float,
    phi: np.ndarray,
    U_cache: Sequence[np.ndarray],
    n_steps: int,
    tolerance: float,
    warm_start: bool,
) -> tuple[int, np.ndarray]:
    row_weights = np.zeros(len(phi), dtype=float)
    prev_params_row = None
    for j, ph in enumerate(phi):
        rho0 = scs(th, ph)
        last_params = None
        seed_params = prev_params_row
        weight_ij = 0.0
        for n in range(n_steps):
            rho_n = U_cache[n] @ rho0 @ U_cache[n].conj().T
            if n == 0 and warm_start and seed_params is not None:
                v, params = _kcbs_eval(rho_n, x0=seed_params)
            else:
                v, params = (
                    _kcbs_eval(rho_n, x0=last_params)
                    if warm_start
                    else _kcbs_eval(rho_n)
                )
            if v is not None:
                excess = v - (2.0 + tolerance)
                if excess > 0:
                    weight_ij += excess
            if params is not None:
                last_params = params
        row_weights[j] = weight_ij
        if warm_start and last_params is not None:
            prev_params_row = last_params
    return i, row_weights


def _compute_row_max(
    i: int,
    th: float,
    phi: np.ndarray,
    U_cache: Sequence[np.ndarray],
    n_steps: int,
    tolerance: float,
    warm_start: bool,
    normalize: bool = True,
) -> tuple[int, np.ndarray]:
    """Compute row with maximum violation tracking instead of sum."""
    CLASSICAL_BOUND = 2.0
    QUANTUM_BOUND = np.sqrt(5)
    NORMALIZATION_FACTOR = QUANTUM_BOUND - CLASSICAL_BOUND

    row_max_violations = np.zeros(len(phi), dtype=float)
    prev_params_row = None
    for j, ph in enumerate(phi):
        rho0 = scs(th, ph)
        last_params = None
        seed_params = prev_params_row
        max_violation = CLASSICAL_BOUND
        for n in range(n_steps):
            rho_n = U_cache[n] @ rho0 @ U_cache[n].conj().T
            if n == 0 and warm_start and seed_params is not None:
                v, params = _kcbs_eval(rho_n, x0=np.array(seed_params))
            else:
                v, params = (
                    _kcbs_eval(
                        rho_n,
                        x0=np.array(last_params) if last_params is not None else None,
                    )
                    if warm_start
                    else _kcbs_eval(rho_n)
                )
            if v is not None and v > max_violation:
                max_violation = v
            if params is not None:
                last_params = params
        if normalize:
            if max_violation > CLASSICAL_BOUND + tolerance:
                max_normalized = (
                    max_violation - CLASSICAL_BOUND
                ) / NORMALIZATION_FACTOR
                max_normalized = min(1.0, max(0.0, max_normalized))
            else:
                max_normalized = 0.0
            row_max_violations[j] = max_normalized
        else:
            row_max_violations[j] = max(0.0, max_violation - CLASSICAL_BOUND)
        if warm_start and last_params is not None:
            prev_params_row = last_params
    return i, row_max_violations


def kcbs_max_violation_grid(
    p: float,
    kappa: float,
    n_steps: int = 10,
    resolution: int = 10,
    tolerance: float = _DEF_TOL,
    warm_start: bool = True,
    normalize: bool = True,
) -> float:
    """Average maximum KCBS violation per grid point after n steps.

    For each grid point (theta, phi): find the maximum KCBS violation
    encountered during n_steps of evolution. Then average this maximum
    across all grid points.
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be >= 1")
    CLASSICAL_BOUND = 2.0
    QUANTUM_BOUND = np.sqrt(5)
    NORMALIZATION_FACTOR = QUANTUM_BOUND - CLASSICAL_BOUND
    theta, phi = _grid(resolution)
    U_cache = [U_qkt(p, kappa, n + 1) for n in range(n_steps)]
    res2 = resolution * resolution
    per_point_max = np.zeros((resolution, resolution), dtype=float)
    workers = resolve_workers()
    if workers > 1:
        args = [
            (i, th, phi, U_cache, n_steps, tolerance, warm_start, normalize)
            for i, th in enumerate(theta)
        ]
        results = run_parallel(
            _compute_row_max,
            args,
            workers=min(workers, resolution),
            ordered=False,
            progress=False,
        )
        with tqdm(total=resolution, desc="rows (max)", leave=False) as pbar:
            for i, row in results:
                per_point_max[i, :] = row
                pbar.update(1)
    else:
        prev_params_col = [None] * len(phi)
        with tqdm(
            total=res2, desc="KCBS max over grid", unit="point", leave=False
        ) as pbar:
            for i, th in enumerate(theta):
                prev_params_row = None
                for j, ph in enumerate(phi):
                    rho0 = scs(th, ph)
                    last_params = None
                    seed_params = (
                        prev_params_row
                        if prev_params_row is not None
                        else prev_params_col[j]
                    )
                    max_violation = CLASSICAL_BOUND
                    for n in range(n_steps):
                        rho_n = U_cache[n] @ rho0 @ U_cache[n].conj().T
                        if n == 0 and warm_start and seed_params is not None:
                            v, params = _kcbs_eval(rho_n, x0=np.array(seed_params))
                        else:
                            if warm_start and last_params is not None:
                                v, params = _kcbs_eval(rho_n, x0=np.array(last_params))
                            else:
                                v, params = _kcbs_eval(rho_n)
                        if v is not None and v > max_violation:
                            max_violation = v
                        if params is not None:
                            last_params = params
                    if normalize:
                        if max_violation > CLASSICAL_BOUND + tolerance:
                            max_normalized = (
                                max_violation - CLASSICAL_BOUND
                            ) / NORMALIZATION_FACTOR
                            max_normalized = min(1.0, max(0.0, max_normalized))
                        else:
                            max_normalized = 0.0
                        per_point_max[i, j] = max_normalized
                    else:
                        per_point_max[i, j] = max(0.0, max_violation - CLASSICAL_BOUND)
                    if warm_start and last_params is not None:
                        prev_params_row = last_params
                        prev_params_col[j] = last_params
                    pbar.update(1)
    return float(np.mean(per_point_max))


def kcbs_max_violation_vs_kappa(
    p: float,
    kappas: Iterable[float],
    n_steps: int = 10,
    resolution: int = 10,
    tolerance: float = _DEF_TOL,
    normalize: bool = True,
) -> np.ndarray:
    """Compute average maximum violation per grid point for each kappa.

    Uses multiprocessing across kappas when CONTEXTUALITY_WORKERS > 1.
    """
    kappas = list(kappas)
    out = np.zeros(len(kappas), dtype=float)
    workers = resolve_workers()
    workers = max(1, min(workers, len(kappas) if len(kappas) > 0 else 1))
    if workers == 1 or len(kappas) == 0:
        for idx, kval in enumerate(tqdm(kappas, desc="sweep kappa (max)", leave=False)):
            out[idx] = kcbs_max_violation_grid(
                p,
                kval,
                n_steps=n_steps,
                resolution=resolution,
                tolerance=tolerance,
                normalize=normalize,
            )
        return out
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        if os.environ.get(var) is None:
            os.environ[var] = "1"
    tasks = [
        (i, kval, p, n_steps, resolution, tolerance, normalize)
        for i, kval in enumerate(kappas)
    ]
    results = run_parallel(
        _kappa_worker_max,
        tasks,
        workers=workers,
        ordered=False,
        progress=True,
        desc="sweep kappa (max)",
    )
    for i, val in results:
        out[i] = float(val)
    return out


def _kappa_worker_max(args):
    """Worker function for parallel kappa sweep with max tracking.

    Must be at module level for pickling.
    Forces serial execution within each kappa to avoid nested parallelization issues.
    """
    i, kval, p, n_steps, resolution, tolerance, normalize = args
    import os

    saved_workers = os.environ.get("CONTEXTUALITY_WORKERS")
    try:
        os.environ["CONTEXTUALITY_WORKERS"] = "1"
        result = kcbs_max_violation_grid(
            p, kval, n_steps, resolution, tolerance, normalize=normalize
        )
    finally:
        if saved_workers is not None:
            os.environ["CONTEXTUALITY_WORKERS"] = saved_workers
        elif "CONTEXTUALITY_WORKERS" in os.environ:
            del os.environ["CONTEXTUALITY_WORKERS"]
    return i, result


def kcbs_violation_count_grid(
    p: float,
    kappa: float,
    n_steps: int = 10,
    resolution: int = 10,
    tolerance: float = _DEF_TOL,
    warm_start: bool = True,
) -> float:
    """Average violation weight per grid point after n steps (no averaging over steps).

    For each grid point (theta, phi): sum, over steps n=1..n_steps, the
    positive excess over the threshold, max(v(n, g) - (2 + tol), 0), where v is
    the KCBS value at step n for that point g. Then average this total across
    all grid points.
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be >= 1")
    theta, phi = _grid(resolution)
    U_cache = [U_qkt(p, kappa, n + 1) for n in range(n_steps)]
    res2 = resolution * resolution
    per_point_weights = np.zeros((resolution, resolution), dtype=float)
    total_evals = res2 * n_steps
    workers = resolve_workers()
    if workers > 1:
        args = [
            (i, th, phi, U_cache, n_steps, tolerance, warm_start)
            for i, th in enumerate(theta)
        ]
        results = run_parallel(
            _compute_row,
            args,
            workers=min(workers, resolution),
            ordered=False,
            progress=False,
        )
        with tqdm(total=resolution, desc="rows", leave=False) as pbar:
            for i, row in results:
                per_point_weights[i, :] = row
                pbar.update(1)
    else:
        prev_params_col = [None] * len(phi)
        with tqdm(
            total=total_evals,
            desc="KCBS weight over grid/time",
            unit="eval",
            leave=False,
        ) as pbar:
            for i, th in enumerate(theta):
                prev_params_row = None
                for j, ph in enumerate(phi):
                    rho0 = scs(th, ph)
                    last_params = None
                    seed_params = (
                        prev_params_row
                        if prev_params_row is not None
                        else prev_params_col[j]
                    )
                    weight_ij = 0.0
                    for n in range(n_steps):
                        rho_n = U_cache[n] @ rho0 @ U_cache[n].conj().T
                        if n == 0 and warm_start and seed_params is not None:
                            v, params = _kcbs_eval(rho_n, x0=seed_params)
                        else:
                            v, params = (
                                _kcbs_eval(rho_n, x0=last_params)
                                if warm_start
                                else _kcbs_eval(rho_n)
                            )
                        if v is not None:
                            excess = v - (2.0 + tolerance)
                            if excess > 0:
                                weight_ij += excess
                        if params is not None:
                            last_params = params
                        pbar.update(1)
                    per_point_weights[i, j] = weight_ij
                    if warm_start and last_params is not None:
                        prev_params_row = last_params
                        prev_params_col[j] = last_params
    return float(np.mean(per_point_weights))


def _compute_row_binary(
    i: int,
    th: float,
    phi: np.ndarray,
    U_cache: Sequence[np.ndarray],
    n_steps: int,
    tolerance: float,
    warm_start: bool,
) -> tuple[int, np.ndarray]:
    """Compute row counts of violating steps per grid point.

    For each grid point, count the number of steps where KCBS > 2 + tolerance.
    """
    row_counts = np.zeros(len(phi), dtype=float)
    prev_params_row = None
    for j, ph in enumerate(phi):
        rho0 = scs(th, ph)
        last_params = None
        seed_params = prev_params_row
        count_ij = 0.0
        for n in range(n_steps):
            rho_n = U_cache[n] @ rho0 @ U_cache[n].conj().T
            if n == 0 and warm_start and seed_params is not None:
                v, params = _kcbs_eval(rho_n, x0=seed_params)
            else:
                v, params = (
                    _kcbs_eval(rho_n, x0=last_params)
                    if warm_start
                    else _kcbs_eval(rho_n)
                )
            if v is not None and v > (2.0 + tolerance):
                count_ij += 1.0
            if params is not None:
                last_params = params
        row_counts[j] = count_ij
        if warm_start and last_params is not None:
            prev_params_row = last_params
    return i, row_counts


def kcbs_violation_binary_grid(
    p: float,
    kappa: float,
    n_steps: int = 10,
    resolution: int = 10,
    tolerance: float = _DEF_TOL,
    warm_start: bool = True,
) -> float:
    """Average count of violating steps per grid point after n steps.

    For each grid point (theta, phi): count the number of steps n=1..n_steps
    where KCBS(n, g) > 2 + tolerance. Then average this count across the grid.
    Output is in [0, n_steps].
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be >= 1")
    theta, phi = _grid(resolution)
    U_cache = [U_qkt(p, kappa, n + 1) for n in range(n_steps)]
    res2 = resolution * resolution
    per_point_counts = np.zeros((resolution, resolution), dtype=float)
    total_evals = res2 * n_steps
    workers = resolve_workers()
    if workers > 1:
        args = [
            (i, th, phi, U_cache, n_steps, tolerance, warm_start)
            for i, th in enumerate(theta)
        ]
        results = run_parallel(
            _compute_row_binary,
            args,
            workers=min(workers, resolution),
            ordered=False,
            progress=False,
        )
        with tqdm(total=resolution, desc="rows (binary)", leave=False) as pbar:
            for i, row in results:
                per_point_counts[i, :] = row
                pbar.update(1)
    else:
        prev_params_col = [None] * len(phi)
        with tqdm(
            total=total_evals,
            desc="KCBS binary over grid/time",
            unit="eval",
            leave=False,
        ) as pbar:
            for i, th in enumerate(theta):
                prev_params_row = None
                for j, ph in enumerate(phi):
                    rho0 = scs(th, ph)
                    last_params = None
                    seed_params = (
                        prev_params_row
                        if prev_params_row is not None
                        else prev_params_col[j]
                    )
                    count_ij = 0.0
                    for n in range(n_steps):
                        rho_n = U_cache[n] @ rho0 @ U_cache[n].conj().T
                        if n == 0 and warm_start and seed_params is not None:
                            v, params = _kcbs_eval(rho_n, x0=seed_params)
                        else:
                            v, params = (
                                _kcbs_eval(rho_n, x0=last_params)
                                if warm_start
                                else _kcbs_eval(rho_n)
                            )
                        if v is not None and v > (2.0 + tolerance):
                            count_ij += 1.0
                        if params is not None:
                            last_params = params
                        pbar.update(1)
                    per_point_counts[i, j] = count_ij
                    if warm_start and last_params is not None:
                        prev_params_row = last_params
                        prev_params_col[j] = last_params
    return float(np.mean(per_point_counts))


def _kappa_worker_binary(args):
    """Worker for parallel kappa sweep (binary counting).

    Forces serial execution within each kappa to avoid nested parallelism.
    """
    i, kval, p, n_steps, resolution, tolerance = args
    import os

    saved_workers = os.environ.get("CONTEXTUALITY_WORKERS")
    try:
        os.environ["CONTEXTUALITY_WORKERS"] = "1"
        result = kcbs_violation_binary_grid(p, kval, n_steps, resolution, tolerance)
    finally:
        if saved_workers is not None:
            os.environ["CONTEXTUALITY_WORKERS"] = saved_workers
        elif "CONTEXTUALITY_WORKERS" in os.environ:
            del os.environ["CONTEXTUALITY_WORKERS"]
    return i, result


def kcbs_violation_binary_vs_kappa(
    p: float,
    kappas: Iterable[float],
    n_steps: int = 10,
    resolution: int = 10,
    tolerance: float = _DEF_TOL,
) -> np.ndarray:
    """Compute average violating-step count per grid point for each kappa.

    Uses multiprocessing across kappas when CONTEXTUALITY_WORKERS > 1.
    """
    kappas = list(kappas)
    out = np.zeros(len(kappas), dtype=float)
    workers = resolve_workers()
    workers = max(1, min(workers, len(kappas) if len(kappas) > 0 else 1))
    if workers == 1 or len(kappas) == 0:
        for idx, kval in enumerate(
            tqdm(kappas, desc="sweep kappa (binary)", leave=False)
        ):
            out[idx] = kcbs_violation_binary_grid(
                p, kval, n_steps=n_steps, resolution=resolution, tolerance=tolerance
            )
        return out
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        if os.environ.get(var) is None:
            os.environ[var] = "1"
    tasks = [
        (i, kval, p, n_steps, resolution, tolerance) for i, kval in enumerate(kappas)
    ]
    results = run_parallel(
        _kappa_worker_binary,
        tasks,
        workers=workers,
        ordered=False,
        progress=True,
        desc="sweep kappa (binary)",
    )
    for i, val in results:
        out[i] = float(val)
    return out


def _kappa_worker(args):
    """Worker function for parallel kappa sweep.

    Must be at module level for pickling.
    Forces serial execution within each kappa to avoid nested parallelization issues.
    """
    i, kval, p, n_steps, resolution, tolerance = args
    import os

    saved_workers = os.environ.get("CONTEXTUALITY_WORKERS")
    try:
        os.environ["CONTEXTUALITY_WORKERS"] = "1"
        result = kcbs_violation_count_grid(p, kval, n_steps, resolution, tolerance)
    finally:
        if saved_workers is not None:
            os.environ["CONTEXTUALITY_WORKERS"] = saved_workers
        elif "CONTEXTUALITY_WORKERS" in os.environ:
            del os.environ["CONTEXTUALITY_WORKERS"]
    return i, result


def kcbs_violation_count_vs_kappa(
    p: float,
    kappas: Iterable[float],
    n_steps: int = 10,
    resolution: int = 10,
    tolerance: float = _DEF_TOL,
) -> np.ndarray:
    """Compute average violation weight per grid point (summed over steps) for each kappa.

    Uses multiprocessing across kappas when CONTEXTUALITY_WORKERS > 1.
    """
    kappas = list(kappas)
    out = np.zeros(len(kappas), dtype=float)
    workers = resolve_workers()
    workers = max(1, min(workers, len(kappas) if len(kappas) > 0 else 1))
    if workers == 1 or len(kappas) == 0:
        for idx, kval in enumerate(tqdm(kappas, desc="sweep kappa", leave=False)):
            out[idx] = kcbs_violation_count_grid(
                p, kval, n_steps=n_steps, resolution=resolution, tolerance=tolerance
            )
        return out
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        if os.environ.get(var) is None:
            os.environ[var] = "1"
    tasks = [
        (i, kval, p, n_steps, resolution, tolerance) for i, kval in enumerate(kappas)
    ]
    results = run_parallel(
        _kappa_worker,
        tasks,
        workers=workers,
        ordered=False,
        progress=True,
        desc="sweep kappa",
    )
    for i, val in results:
        out[i] = float(val)
    return out


def plot_violation_count_vs_kappa(
    kappas: np.ndarray,
    counts_total: np.ndarray,
    resolution: int,
    n_steps: int | None = None,
    save_path: str | None = None,
    *,
    save: bool | None = None,
    data_dir: str | os.PathLike = "data",
    filename: str | None = None,
    log_markdown: bool = True,
    log_env: list[str] | None = None,
    git_autocommit: bool = False,
    title: str = "KCBS violation weight vs kappa",
) -> None:
    """Plot average violation weight vs kappa, with normalized axis.

    Left axis shows the average violation weight per grid point (sum over steps).
    Right axis shows a normalized weight per evaluation: divide by (n_steps) if
    n_steps is given; further divide by res^2 if you want the average per grid
    point (already on left). Here we divide by (n_steps * res^2) to show the
    mean excess per evaluation (over the whole grid-time set).
    """
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(kappas, counts_total, marker="o", ms=3)
    ax1.set_xlabel("kappa (radians)")
    ax1.set_ylabel("Average violation weight per grid point (sum over steps)")
    ax1.grid(True, alpha=0.3)
    ax2 = ax1.twinx()
    denom = float(resolution * resolution * (n_steps if n_steps is not None else 1))
    ax2.plot(kappas, counts_total / denom, color="tab:orange", linestyle="--")
    ax2.set_ylabel("Mean excess per evaluation (over grid×time)")
    fig.suptitle(title)
    fig.tight_layout()
    outputs: list[Path] = []
    used_save_path: Path | None = None
    if save_path:
        used_save_path = Path(save_path)
        used_save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(used_save_path, bbox_inches="tight", dpi=150)
        outputs.append(used_save_path)
        print(f"Saved plot: {used_save_path}")
    if save or (save is None and not save_path):
        date_dir = datetime.now().strftime("%Y-%m-%d")
        root = Path(data_dir)
        out_dir = root / date_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        base = filename or "lyapunov_kappa_sweep"
        fig_path = out_dir / f"{base}.png"
        fig.savefig(fig_path, bbox_inches="tight", dpi=150)
        outputs.append(fig_path)
        print(f"Saved plot: {fig_path}")
        if used_save_path is None:
            used_save_path = fig_path
    if log_markdown and used_save_path is not None:
        params = {
            "resolution": int(resolution),
            "n_steps": int(n_steps) if n_steps is not None else None,
        }
        params = {k: v for k, v in params.items() if v is not None}
        md_dir = used_save_path.parent
        md_path = _write_markdown_log(
            md_dir,
            used_save_path,
            params=params,
            env_keys=log_env,
            title="Lyapunov (KCBS weight) Run",
        )
        outputs.append(md_path)
        print(f"Wrote run log: {md_path}")
    if git_autocommit and outputs:
        cwd = Path.cwd()
        if _git_is_repo(cwd):
            msg = f"lyapunov(weighted): res={resolution}, steps={n_steps}"
            ok = _git_add_and_commit(cwd, outputs, msg)
            if ok:
                print("Git commit created.")
            else:
                print("Git commit failed (possibly no changes or hooks).")
        else:
            print("Not a git repository; skipping git_autocommit.")
    if not (save_path or save):
        plt.show()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="KCBS grid/time violation weight vs kappa for QKT"
    )
    parser.add_argument(
        "--p", type=float, default=0.5, help="QKT precession parameter p"
    )
    parser.add_argument("--kmin", type=float, default=0.0, help="min kappa (radians)")
    parser.add_argument("--kmax", type=float, default=np.pi, help="max kappa (radians)")
    parser.add_argument("--Nk", type=int, default=32, help="number of kappa points")
    parser.add_argument(
        "--steps", type=int, default=10, help="number of QKT steps to average"
    )
    parser.add_argument(
        "--res", type=int, default=10, help="grid resolution for theta,phi"
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=_DEF_TOL,
        help="tolerance added to classical bound 2",
    )
    parser.add_argument(
        "--save", type=str, default=None, help="optional output image path"
    )
    parser.add_argument(
        "--autocommit", action="store_true", help="git add+commit outputs"
    )
    args = parser.parse_args()
    kappas = np.linspace(args.kmin, args.kmax, args.Nk)
    counts = kcbs_violation_count_vs_kappa(
        args.p, kappas, n_steps=args.steps, resolution=args.res, tolerance=args.tol
    )
    plot_violation_count_vs_kappa(
        kappas,
        counts,
        resolution=args.res,
        n_steps=args.steps,
        save_path=args.save,
        save=None,
        data_dir="data",
        filename=f"lyapunov_p{args.p}_kmin{args.kmin}_kmax{args.kmax}_Nk{args.Nk}_res{args.res}_steps{args.steps}",
        log_markdown=True,
        git_autocommit=args.autocommit,
        title="KCBS violation weight vs kappa",
    )
