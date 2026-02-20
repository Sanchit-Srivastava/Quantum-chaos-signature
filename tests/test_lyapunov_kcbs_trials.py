import os
import numpy as np
import pytest

from src.config import RunConfig
from src.run_context import create_run_context
from src.experiments.kcbs_vs_kappa import run_kcbs_vs_kappa


@pytest.mark.parametrize("trials", [1, 4])
def test_lyapunov_kcbs_trials_env_control(tmp_path, monkeypatch, trials):
    # Minimal config: small grid and few steps for speed
    cfg = RunConfig(
        experiment="kcbs_vs_kappa",
        seed=0,
        output=str(tmp_path / "out"),
        n_points=4,  # used if Nk missing
        n_trials=2,  # used if steps missing
        params={
            "p": 0.3,
            "kmin": 0.0,
            "kmax": 0.1,
            "Nk": 2,
            "steps": 2,
            "resolution": 3,
            "tol": 0.01,
            "mode": "sum",
            "kcbs_trials": trials,
            "save_plot": False,
            "show_plot": False,
            "workers": 1,  # force serial to simplify counting
        },
    )

    ctx = create_run_context(cfg)

    # Capture all n_trials actually used inside optimizer by wrapping kcbs_violation_result
    from src import kcbs

    call_records = []
    original = kcbs.optimize.kcbs_violation_result

    def wrapper(
        rho, n_trials=3, x0=None, profile=True, use_gradient=True
    ):  # mirror signature
        call_records.append(n_trials)
        return original(
            rho, n_trials=n_trials, x0=x0, profile=profile, use_gradient=use_gradient
        )

    monkeypatch.setattr(kcbs.optimize, "kcbs_violation_result", wrapper)

    run_kcbs_vs_kappa(cfg, ctx)

    # We expect at least one evaluation and that every call used the configured trials value
    assert len(call_records) > 0
    assert all(n == trials for n in call_records), (
        f"Expected all kcbs_violation_result calls to use n_trials={trials}, got {call_records}"
    )

    # Also ensure environment variable was set appropriately during run
    assert os.environ.get("KCBS_TRIALS") == str(trials)


def test_lyapunov_kcbs_trials_default(tmp_path, monkeypatch):
    # If kcbs_trials not provided, default of 3 should apply
    cfg = RunConfig(
        experiment="kcbs_vs_kappa",
        seed=0,
        output=str(tmp_path / "out"),
        n_points=4,
        n_trials=2,
        params={
            "p": 0.3,
            "kmin": 0.0,
            "kmax": 0.1,
            "Nk": 2,
            "steps": 1,
            "resolution": 2,
            "tol": 0.01,
            "mode": "sum",
            "save_plot": False,
            "show_plot": False,
            "workers": 1,
        },
    )

    ctx = create_run_context(cfg)

    from src import kcbs

    records = []
    orig = kcbs.optimize.kcbs_violation_result

    def wrap(rho, n_trials=3, x0=None, profile=True, use_gradient=True):
        records.append(n_trials)
        return orig(
            rho, n_trials=n_trials, x0=x0, profile=profile, use_gradient=use_gradient
        )

    monkeypatch.setattr(kcbs.optimize, "kcbs_violation_result", wrap)

    run_kcbs_vs_kappa(cfg, ctx)

    assert len(records) > 0
    assert all(r == 3 for r in records), f"Expected default n_trials=3, got {records}"
