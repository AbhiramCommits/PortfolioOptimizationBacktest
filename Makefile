PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: install run test lint clean

install:
	python3.11 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

run:
	$(PYTHON) -m posb.cli run-all

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check posb tests

clean:
	rm -rf .pytest_cache .ruff_cache .coverage coverage.xml htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
