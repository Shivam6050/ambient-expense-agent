.PHONY: install playground test lint

install:
	uv sync

playground:
	uv run agents-cli playground

test:
	uv run pytest tests/unit tests/integration

lint:
	uvx google-agents-cli lint

run:
	uv run uvicorn app.main:app --host 0.0.0.0 --port 8080

generate-traces:
	uv run python tests/eval/generate_traces.py

grade:
	uv run python tests/eval/grade_traces.py

