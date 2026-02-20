# Contextuality and Chaos - Public Repository
# Reproduces figures from Srivastava & Ghose (arXiv:2503.13886)

PYTHON ?= python3
VENV_DIR ?= .venv
VENV_BIN := $(VENV_DIR)/bin
VENV_PYTHON := $(VENV_BIN)/python
VENV_PIP := $(VENV_BIN)/pip
CONFIG ?= configs/temporal_std_hybrid_chaos_smoke.yaml
ARGS ?=

.PHONY: help venv install reinstall test run clean clean-results clean-venv

help:
	@echo "Available targets:"
	@echo "  make venv           # Create virtual environment if missing"
	@echo "  make install        # Install dependencies into the venv"
	@echo "  make test           # Run pytest test suite"
	@echo "  make run CONFIG=... # Execute single experiment via run.py"
	@echo "  make clean          # Remove caches and compiled artifacts"
	@echo "  make clean-results  # Remove generated results/ directory"
	@echo "  make clean-venv     # Remove virtual environment"

venv:
	@if [ ! -d "$(VENV_DIR)" ]; then \
		$(PYTHON) -m venv "$(VENV_DIR)"; \
		echo "Created virtual environment at $(VENV_DIR)"; \
	else \
		echo "Virtual environment already exists at $(VENV_DIR)"; \
	fi

install: venv
	"$(VENV_PIP)" install -r requirements.txt

reinstall:
	rm -rf "$(VENV_DIR)"
	$(MAKE) install

test: install
	CONTEXTUALITY_RESULTS_DIR=$(shell mktemp -d 2>/dev/null || mktemp -d -t contextuality) "$(VENV_PYTHON)" -m pytest -q tests

run: install
	@if [ -z "$(CONFIG)" ]; then \
		echo "CONFIG variable is required"; \
		exit 1; \
	fi
	@if [ ! -f "$(CONFIG)" ]; then \
		echo "Config file not found: $(CONFIG)"; \
		exit 1; \
	fi
	"$(VENV_PYTHON)" run.py "$(CONFIG)" $(ARGS)

clean:
	rm -rf .pytest_cache
	rm -rf */__pycache__
	rm -rf src/**/__pycache__
	rm -rf tests/**/__pycache__

clean-results:
	rm -rf results

clean-venv:
	rm -rf "$(VENV_DIR)"
