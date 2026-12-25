PYTHON = uv run python
ARGS ?=

.PHONY: install run debug clean lint lint-strict

install:
	uv sync

# Example: make run ARGS='search "How to use LoRA?" --k 5'
run:
	$(PYTHON) -m src $(ARGS)

# Example: make debug ARGS='index --max_chunk_size 2000'
debug:
	$(PYTHON) -m pdb -m src $(ARGS)

clean:
	find . -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores \
	    --ignore-missing-imports --disallow-untyped-defs \
	    --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict
