import json

import numpy as np
import pytest

from src.publication.io import (
    file_sha256,
    load_config,
    load_data,
    write_csv,
    write_data,
    write_json,
)


def test_plain_result_writers_round_trip_numeric_data(tmp_path):
    json_path = write_json(
        tmp_path / "summary.json",
        {"value": np.float64(0.5), "missing": np.array([np.nan])},
    )
    assert json.loads(json_path.read_text(encoding="utf-8")) == {
        "value": 0.5,
        "missing": [None],
    }

    data_path = write_data(tmp_path / "data.npz", {"x": np.arange(4), "p": 0.5})
    data = load_data(data_path)
    np.testing.assert_array_equal(data["x"], np.arange(4))
    assert float(data["p"]) == 0.5
    assert len(file_sha256(data_path)) == 64

    csv_path = write_csv(
        tmp_path / "curve.csv",
        {
            "system": np.array(["qkt", "control"]),
            "kappa": np.array([0.0, 0.5]),
            "value": np.array([0.1, 0.2]),
        },
    )
    table = np.genfromtxt(
        csv_path, delimiter=",", names=True, dtype=None, encoding=None
    )
    assert table.dtype.names == ("system", "kappa", "value")
    assert table["system"].tolist() == ["qkt", "control"]
    np.testing.assert_allclose(table["value"], [0.1, 0.2])


def test_numeric_writers_reject_object_and_ragged_columns(tmp_path):
    with pytest.raises(TypeError, match="object array"):
        write_data(tmp_path / "bad.npz", {"bad": np.array([{"x": 1}], dtype=object)})
    with pytest.raises(ValueError, match="equal lengths"):
        write_csv(tmp_path / "bad.csv", {"x": [1, 2], "y": [3]})


def test_config_loader_accepts_yaml_mapping_only(tmp_path):
    yaml_path = tmp_path / "calculation.yaml"
    yaml_path.write_text(
        "experiment: classical_phase_space\nseed: 42\n", encoding="utf-8"
    )
    assert load_config(yaml_path) == {
        "experiment": "classical_phase_space",
        "seed": 42,
    }

    json_path = tmp_path / "calculation.json"
    json_path.write_text('{"experiment": "classical_phase_space"}', encoding="utf-8")
    with pytest.raises(ValueError, match="must use YAML"):
        load_config(json_path)

    sequence_path = tmp_path / "sequence.yaml"
    sequence_path.write_text("- one\n- two\n", encoding="utf-8")
    with pytest.raises(ValueError, match="top-level mapping"):
        load_config(sequence_path)
