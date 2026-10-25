PY := .venv/bin/python
BIN := .venv/bin

.PHONY: venv check lint fmt types test regen readme-check clean

venv:
	python3 -m venv .venv
	$(BIN)/pip install -q --upgrade pip
	$(BIN)/pip install -q -e '.[dev]'

check: lint types test

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

fmt:
	$(BIN)/ruff format .
	$(BIN)/ruff check --fix .

types:
	$(BIN)/mypy

test:
	$(BIN)/pytest

# Rewrite the generated dataset from its committed generator and fixed seed (DESIGN.md
# section 10). The authored fixtures (verbosity_pairs.json, formatting_pairs.json) are not
# generated and are untouched. A test asserts the shipped bytes match a regeneration.
regen:
	$(PY) -m judgecheck.datasets.generate

# Re-run every example and require that every line the README quotes as program output, and
# that carries a number, really is program output. Not part of `check`: it runs the examples,
# which takes several times as long as the suite.
readme-check:
	$(PY) tools/check_readme_output.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache artifacts
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
