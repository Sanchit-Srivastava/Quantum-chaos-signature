from copy import deepcopy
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
        assert settings.selection_rule == "replicated_best"

    validation = load_config(
        CONFIG_ROOT / "smoke/kcbs_candidate_validation.yaml"
    )
    assert validation["experiment"] == "kcbs_candidate_validation"
    assert validation["parameters"]["kappas"] == [0.1, 2.5]
    assert validation["workers"] >= 2


def test_revision_review_configs_select_fixed_five_without_replication_gate():
    cases = (
        (
            "revision_review/figure_2d_hybrid_kappa_2p5_120.yaml",
            2.5,
            "results/revision_review/figure_2d_hybrid_kappa_2p5_120",
        ),
        (
            "revision_review/figure_2b_hybrid_kappa_0p1_120.yaml",
            0.1,
            "results/revision_review/figure_2b_hybrid_kappa_0p1_120",
        ),
    )
    output_dirs = set()
    for name, expected_kappa, expected_output_dir in cases:
        config = load_config(CONFIG_ROOT / name)
        params = config["parameters"]
        kcbs = params["kcbs"]
        settings = KCBSSettings.from_mapping(kcbs)

        assert config["profile"] == "revision_review_best_feasible_fixed5_2026_08"
        assert config["seed"] == 42
        assert config["require_complete_optimization"] is False
        assert params["p"] == 0.5
        assert params["kappa"] == expected_kappa
        assert params["n_steps"] == 200
        assert params["resolution"] == 120
        assert params["deduplicate_sphere"] is True
        assert params["store_time_series"] is True
        assert params["temporal"] == {
            "tau_pair": 0.1,
            "tau_alt": 0.1,
            "alt_threshold": 0.5,
        }
        assert settings.constraint_policy == "feasible_slsqp"
        assert settings.selection_rule == "best_feasible_fixed5"
        assert settings.n_trials == settings.maximum_trials == 5
        assert "replication_tolerance" not in kcbs
        assert "minimum_replicates" not in kcbs
        assert config["output_dir"] == expected_output_dir
        output_dirs.add(config["output_dir"])

    assert len(output_dirs) == 2
    assert all(path.startswith("results/revision_review/") for path in output_dirs)


def test_revision_review_global_config_is_the_approved_moderate_sweep():
    config = load_config(
        CONFIG_ROOT
        / "revision_review/figure_1_global_79x200_feasible_slsqp.yaml"
    )
    params = config["parameters"]
    kcbs = params["kcbs"]
    settings = KCBSSettings.from_mapping(kcbs)
    approved_phase_space = load_config(
        CONFIG_ROOT / "revision_review/figure_2d_hybrid_kappa_2p5_120.yaml"
    )

    assert config["profile"] == "revision_review_best_feasible_fixed5_2026_08"
    assert config["experiment"] == "global_soft_occupancy"
    assert config["seed"] == 123
    assert config["workers"] == 8
    assert config["require_complete_optimization"] is False
    assert config["output_dir"] == (
        "results/revision_review/figure_1_global_79x200_feasible_slsqp"
    )
    assert params["p"] == 0.5
    assert params["kappa_min"] == 0.1
    assert params["kappa_max"] == 4.0
    assert params["n_kappa"] == 79
    assert (params["kappa_max"] - params["kappa_min"]) / (
        params["n_kappa"] - 1
    ) == pytest.approx(0.05)
    assert params["n_samples"] == 200
    assert params["n_steps"] == 100
    assert params["common_samples"] is False
    assert params["soft_threshold_offset"] == 0.01
    assert params["soft_width"] == 0.05
    assert kcbs == approved_phase_space["parameters"]["kcbs"]
    assert settings.constraint_policy == "feasible_slsqp"
    assert settings.selection_rule == "best_feasible_fixed5"
    assert settings.n_trials == settings.maximum_trials == 5
    assert settings.score_kind == "raw"
    assert settings.clip_beta is False
    assert settings.max_adjacent_overlap is None
    assert settings.warm_start is False
    assert "replication_tolerance" not in kcbs
    assert "minimum_replicates" not in kcbs


def test_deferred_global_config_changes_only_requested_resolution_and_window():
    baseline = load_config(
        CONFIG_ROOT
        / "revision_review/figure_1_global_79x200_feasible_slsqp.yaml"
    )
    deferred = load_config(
        CONFIG_ROOT
        / "revision_review/figure_1_global_100x500x150_feasible_slsqp.yaml"
    )
    params = deferred["parameters"]

    expected = deepcopy(baseline)
    expected["provenance_status"] = (
        "deferred_refinement_requires_comparison_before_replacement"
    )
    expected["output_dir"] = (
        "results/revision_review/"
        "figure_1_global_100x500x150_feasible_slsqp"
    )
    expected["figure_name"] = (
        "figure_1_global_100x500x150_feasible_slsqp"
    )
    expected["parameters"].update(
        {"n_kappa": 100, "n_samples": 500, "n_steps": 150}
    )
    assert deferred == expected

    assert deferred["profile"] == baseline["profile"]
    assert deferred["provenance_status"] == (
        "deferred_refinement_requires_comparison_before_replacement"
    )
    assert deferred["experiment"] == baseline["experiment"]
    assert deferred["seed"] == baseline["seed"] == 123
    assert deferred["workers"] == baseline["workers"] == 8
    assert deferred["require_complete_optimization"] is False
    assert deferred["output_dir"] == (
        "results/revision_review/"
        "figure_1_global_100x500x150_feasible_slsqp"
    )
    assert deferred["figure_name"] == (
        "figure_1_global_100x500x150_feasible_slsqp"
    )
    assert params["p"] == baseline["parameters"]["p"] == 0.5
    assert params["kappa_min"] == 0.1
    assert params["kappa_max"] == 4.0
    assert params["n_kappa"] == 100
    assert (params["kappa_max"] - params["kappa_min"]) / (
        params["n_kappa"] - 1
    ) == pytest.approx(3.9 / 99)
    assert params["n_samples"] == 500
    assert params["n_steps"] == 150
    assert params["common_samples"] is False
    assert params["soft_threshold_offset"] == 0.01
    assert params["soft_width"] == 0.05
    assert params["kcbs"] == baseline["parameters"]["kcbs"]


def test_feasible_policy_rejects_historical_score_shortcuts():
    with pytest.raises(ValueError, match="requires score_kind: raw"):
        KCBSSettings(
            constraint_policy="feasible_slsqp",
            score_kind="penalized",
            clip_beta=False,
        )
    with pytest.raises(ValueError, match="set clip_beta: false"):
        KCBSSettings(constraint_policy="feasible_slsqp", clip_beta=True)
    with pytest.raises(ValueError, match="requires constraint_policy"):
        KCBSSettings(selection_rule="best_feasible_fixed5")
    with pytest.raises(ValueError, match="both equal 5"):
        KCBSSettings(
            constraint_policy="feasible_slsqp",
            selection_rule="best_feasible_fixed5",
            n_trials=5,
            maximum_trials=20,
            clip_beta=False,
        )


def test_penalty_policy_ignores_feasible_only_trial_limits():
    settings = KCBSSettings(
        constraint_policy="penalty_gate",
        n_trials=25,
        maximum_trials=20,
    )

    assert settings.n_trials == 25
    assert settings.maximum_trials == 20
