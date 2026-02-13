# Repository Guidelines

This repository begins minimal and is intended for LLM fine‑tuning and related experimentation. Use the structure and conventions below as you add code.

## Project Structure & Module Organization
- `src/` — application and library code (e.g., `src/llm_ft/`).
- `tests/` — unit/integration tests mirroring `src/` (e.g., `tests/llm_ft/`).
- `scripts/` — one-off or CLI helpers (training, data prep).
- `configs/` — YAML/JSON configs (training, eval, paths).
- `data/` — local datasets (git-ignored); add `data/README.md` for sources.
- `notebooks/` — exploratory notebooks (keep output trimmed).

## Build, Test, and Development Commands
- Install (dev): `python -m pip install -e .[dev]` (expects a `pyproject.toml`).
- Lint/format: `ruff check .` and `ruff format .` (or `black .` if used).
- Type check: `mypy src` (if typing is enabled).
- Tests: `pytest -q` or `pytest --maxfail=1 --disable-warnings -q`.
- Make targets (if present): `make setup`, `make test`, `make lint`, `make run`.

## Coding Style & Naming Conventions
- Python, 4‑space indentation; follow PEP 8 + type hints (`from __future__ import annotations`).
- Modules: snake_case; classes: PascalCase; functions/vars: snake_case; constants: UPPER_SNAKE.
- Keep modules focused; prefer small, composable functions; add docstrings.
- Use `ruff` (or `flake8`) for linting; format consistently before committing.

## Testing Guidelines
- Framework: `pytest` with tests under `tests/` named `test_*.py`.
- Mirror package structure (e.g., `src/llm_ft/data.py` → `tests/llm_ft/test_data.py`).
- Aim for ≥80% coverage for changed code; include edge cases and error paths.
- Run locally: `pytest --cov=src --cov-report=term-missing`.

## Commit & Pull Request Guidelines
- Use Conventional Commits (e.g., `feat: add SFT trainer`, `fix(data): handle null labels`).
- Keep PRs focused; include description, rationale, and links to issues.
- Include tests for new behavior and updates to `configs/` and docs when relevant.
- Ensure CI passes (lint, types, tests) before requesting review.

## Security & Configuration Tips
- Do not commit secrets; use `.env` and provide `.env.example`.
- Large or private datasets stay in `data/` and are git‑ignored; document acquisition steps.
- Prefer config‑driven scripts (`configs/*.yaml`) over hard‑coded paths.

## Agent‑Specific Instructions
- Obey this file’s scope; modify only relevant files; avoid unrelated refactors.
- Maintain existing style and structure; update docs/tests alongside code changes.
