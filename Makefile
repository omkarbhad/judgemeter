PYTHON ?= python3
PYTEST ?= $(shell $(PYTHON) -m pytest --version >/dev/null 2>&1 && echo "$(PYTHON) -m pytest" || echo "uv run --no-project --with pytest pytest")

.PHONY: install test lint demo

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTEST) -q

lint:
	$(PYTHON) -m compileall -q judgemeter.py judgemeter_core make_sample.py examples scripts tests
	$(PYTHON) -c "import ast, pathlib; [ast.parse(p.read_text(encoding='utf-8'), filename=str(p)) for p in pathlib.Path('.').rglob('*.py') if '.git' not in p.parts and '.venv' not in p.parts]"
	$(PYTHON) scripts/check_hygiene.py

demo:
	$(PYTHON) make_sample.py
	$(PYTHON) judgemeter.py --data data/sample.csv --judge mock --out out
	$(PYTHON) examples/criterion_level.py --rewrite --out out
	$(PYTHON) examples/position_swap_probe.py --out out
