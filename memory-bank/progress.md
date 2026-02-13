# Progress Log

2026-02-13

- Step 0: Repo hygiene
  - Added root `.gitignore` to ignore Python caches, virtualenvs, build artifacts, OS/editor files, `data/`, and `.env*` files.
  - No functional code added; purely housekeeping.

- Step 1: Initialize repo structure
  - Created base directories: `src/`, `tests/`, `static/`, `configs/`, `scripts/`, `data/`.
 - Added placeholder files: `.keep` in code/config dirs and `.gitkeep` in `data/` (still git-ignored by default).
  - No application code yet; structure only. Next (after approval): Step 2 to add Python project config and dependencies.

2026-02-13

- Step 2: Python project and dependencies
  - Added `pyproject.toml` with runtime deps (FastAPI, Uvicorn, httpx, pydantic, transformers, peft, accelerate, safetensors) and dev deps (pytest, ruff, mypy). Optional extra: `vllm`.
  - Created package skeleton `src/llm_ft/__init__.py` with version.
  - Python version verified: >=3.10 (observed: `Python 3.13.2`).
  - Installed deps via `python -m pip install -e .[dev]`.
 - Verified tools: `uvicorn 0.40.0`, `pytest 9.0.2`, `ruff 0.15.1`.

2026-02-13

- Step 3: Merge QLoRA weights
  - Implemented merge utility `src/llm_ft/merge.py` with `merge_lora_to_base()` and CLI `main()`.
  - Added wrapper script `scripts/merge_lora.py` (executable) reading env vars or CLI flags.
  - Behavior: local-only loading (`local_files_only=True`), merges via PEFT `merge_and_unload`, saves safetensors and tokenizer.
  - Usage:
    - Env-based: `BASE_MODEL_PATH=... LORA_ADAPTER_PATH=... MERGED_MODEL_OUT=... python scripts/merge_lora.py --dtype float16 --device cpu`
    - Flag-based: `python scripts/merge_lora.py --base /path/to/base --adapter /path/to/adapter --out /path/to/out --dtype float16 --device auto`
  - Next verification (user-run with local models): ensure `MERGED_MODEL_OUT` has `config.json`, `tokenizer.json`, and at least one `model-*.safetensors`.
