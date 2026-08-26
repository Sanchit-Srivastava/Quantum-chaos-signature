python := env_var_or_default("PYTHON", ".venv/bin/python")

default:
    @just --list

setup:
    python3 -m venv .venv
    .venv/bin/python -m pip install --requirement requirements.txt

run config:
    {{python}} run_publication.py {{config}}

plot result:
    MPLBACKEND=Agg {{python}} plot_results.py {{result}}

test:
    MPLBACKEND=Agg {{python}} -m pytest -q

validate:
    MPLBACKEND=Agg {{python}} -m pytest -q -m validation

validate-kcbs:
    MPLBACKEND=Agg {{python}} run_publication.py configs/publication/smoke/kcbs_candidate_validation.yaml --overwrite

smoke:
    {{python}} run_publication.py configs/publication/smoke/figure_1_global.yaml --overwrite
    {{python}} run_publication.py configs/publication/smoke/figure_2a_classical.yaml --overwrite
    {{python}} run_publication.py configs/publication/smoke/figure_2d_hybrid.yaml --overwrite
    {{python}} run_publication.py configs/publication/smoke/figures_3_4_ftle.yaml --overwrite
    {{python}} run_publication.py configs/publication/smoke/negative_controls.yaml --overwrite
    {{python}} run_publication.py configs/publication/smoke/optimizer_validation.yaml --overwrite
