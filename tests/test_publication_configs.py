from pathlib import Path

import pytest

from src.publication.io import load_config
from src.publication.metrics import KCBSSettings


CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs" / "publication"


def _kcbs(config_path: Path) -> dict:
    return load_config(config_path)["parameters"]["kcbs"]


def test_smoke_configs_keep_manuscript_kcbs_semantics():
    pairs = (
        ("smoke/figure_1_global.yaml", "submitted_2026_05/figure_1_global.yaml"),
        (
            "smoke/figure_2d_hybrid.yaml",
            "submitted_2026_05/figure_2d_hybrid_kappa_2p5.yaml",
        ),
        (
            "smoke/negative_controls.yaml",
            "submitted_2026_05/negative_controls.yaml",
        ),
    )

    for smoke_name, full_name in pairs:
        smoke = _kcbs(CONFIG_ROOT / smoke_name)
        full = _kcbs(CONFIG_ROOT / full_name)
        assert smoke["constraint_policy"] == "penalty_gate"
        assert full["constraint_policy"] == "penalty_gate"
        assert smoke["score_kind"] == full["score_kind"] == "raw"
        assert smoke["max_adjacent_overlap"] == full["max_adjacent_overlap"]
        assert smoke["max_adjacent_overlap"] == 1.0e-3
        assert 2 <= smoke["n_trials"] <= full["n_trials"]


def test_figure_1_smoke_uses_independent_samples():
    smoke = load_config(CONFIG_ROOT / "smoke/figure_1_global.yaml")
    full = load_config(
        CONFIG_ROOT / "submitted_2026_05/figure_1_global.yaml"
    )

    assert smoke["parameters"]["common_samples"] is False
    assert smoke["parameters"]["common_samples"] == full["parameters"][
        "common_samples"
    ]


def test_candidate_configs_select_the_feasible_policy_explicitly():
    names = (
        "candidate_feasible/figure_2b_hybrid_kappa_0p1.yaml",
        "candidate_feasible/figure_2d_hybrid_kappa_2p5.yaml",
        "smoke/kcbs_candidate_validation.yaml",
    )
    for name in names:
        config = load_config(CONFIG_ROOT / name)
        settings = KCBSSettings.from_mapping(config["parameters"]["kcbs"])
        assert settings.constraint_policy == "feasible_slsqp"
        assert settings.score_kind == "raw"
        assert settings.clip_beta is False
        assert settings.maximum_trials == 20

    validation = load_config(
        CONFIG_ROOT / "smoke/kcbs_candidate_validation.yaml"
    )
    assert validation["experiment"] == "kcbs_candidate_validation"
    assert validation["parameters"]["kappas"] == [0.1, 2.5]
    assert validation["workers"] >= 2


def test_feasible_policy_rejects_historical_score_shortcuts():
    with pytest.raises(ValueError, match="requires score_kind: raw"):
        KCBSSettings(
            constraint_policy="feasible_slsqp",
            score_kind="penalized",
            clip_beta=False,
        )
    with pytest.raises(ValueError, match="set clip_beta: false"):
        KCBSSettings(constraint_policy="feasible_slsqp", clip_beta=True)


def test_penalty_policy_ignores_feasible_only_trial_limits():
    settings = KCBSSettings(
        constraint_policy="penalty_gate",
        n_trials=25,
        maximum_trials=20,
    )

    assert settings.n_trials == 25
    assert settings.maximum_trials == 20
