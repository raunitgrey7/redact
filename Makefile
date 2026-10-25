.PHONY: setup lint format test bench serve train clean docker-build docker-run check

UV ?= uv

setup:
	$(UV) sync --extra spacy
	$(UV) run python -m redact.train

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

test:
	$(UV) run pytest -q

bench:
	$(UV) run python -m redact.bench

check:
	$(UV) run python -m redact.bench --check

train:
	$(UV) run python -m redact.train

serve:
	$(UV) run uvicorn redact.api.app:app --host 127.0.0.1 --port 8000

docker-build:
	docker build -t redact:local .

docker-run:
	docker run --rm -p 8000:8000 -e APP_API_KEY=$${APP_API_KEY:-} redact:local

clean:
	rm -rf .pytest_cache .ruff_cache .hypothesis audit
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
