PY ?= .venv/bin/python

.PHONY: setup data eval-retrieval eval-retrieval-fast test demo eval-e2e

setup:
	python3 -m venv .venv
	$(PY) -m pip install -U pip
	$(PY) -m pip install -e ".[rag,dev]"

data:
	$(PY) -m finance_agent.datagen --out data

eval-retrieval: data
	$(PY) -m evals.retrieval

# BM25 only: no model download, used in CI
eval-retrieval-fast: data
	$(PY) -m evals.retrieval --only bm25

test: data
	$(PY) -m pytest -q

# Needs the Claude Code CLI installed and logged in (`claude`)
demo: data
	$(PY) -m app.cli --debug

# Live end-to-end + red-team eval (Claude Code CLI, ~2 min)
eval-e2e: data
	$(PY) -m evals.e2e

DOCKER ?= $(shell command -v docker || echo /Applications/Docker.app/Contents/Resources/bin/docker)
langfuse-up:
	cd infra/langfuse && $(DOCKER) compose up -d
langfuse-down:
	cd infra/langfuse && $(DOCKER) compose down

dataset-sync:
	.venv/bin/python -m evals.langfuse_dataset sync

experiment:
	.venv/bin/python -m evals.langfuse_dataset run --release $(or $(RELEASE),dev)
