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

2026-02-13

- Step 4: Convert to GGUF (for llama.cpp)
  - Added `scripts/convert_to_gguf.py`: wrapper around llama.cpp `convert_hf_to_gguf.py` and `quantize`.
  - Supports env vars: `MERGED_MODEL_OUT`, `GGUF_OUT` (default `./gguf-out`), `LLAMACPP_DIR`, `GGUF_QUANT` (default `Q4_K_M`).
 - Flow: convert HF dir -> f16 GGUF, then quantize to Q4_K_M if `quantize` binary is found; otherwise keeps f16.
  - Usage example:
    - `MERGED_MODEL_OUT=/path/to/merged GGUF_OUT=/path/to/gguf LLAMACPP_DIR=~/src/llama.cpp python scripts/convert_to_gguf.py --model-name my-llama3-sft`
  - Pending verification (user-run): `GGUF_OUT` contains a `.gguf` file with `Q4_K_M` in name; llama.cpp server starts and passes health.

2026-02-20

- Step 5: Launch inference backends
  - Added `scripts/run_vllm_server.sh` to start vLLM OpenAI-compatible server on `:8001`, pointing to `MODEL_PATH` (defaults to `MERGED_MODEL_OUT`). Supports `VLLM_HOST`, `VLLM_PORT`, `VLLM_MODEL_NAME`, and extra args.
  - Added `scripts/run_llamacpp_server.sh` to start llama.cpp server on `:8002`, pointing to `GGUF_MODEL` (or first `.gguf` under `GGUF_OUT`). Supports `LLAMACPP_DIR` discovery, `LLAMA_HOST`, `LLAMA_PORT`, `LLAMA_CTX`, `LLAMA_NGL`, and extra args.
  - Added `scripts/check_backends.py` to verify connectivity:
    - vLLM: `GET /v1/models` returns 200.
    - llama.cpp: `GET /health` (fallback `/`) returns 200.
  - Usage examples:
    - `MERGED_MODEL_OUT=/path/to/merged ./scripts/run_vllm_server.sh`
    - `GGUF_OUT=/path/to/gguf LLAMACPP_DIR=~/src/llama.cpp ./scripts/run_llamacpp_server.sh`
    - In separate shell: `python scripts/check_backends.py` (expects both to be up).
 - Note: These scripts do not download models; paths must be local. Logs print the resolved command lines for transparency.

2026-02-20

- Step 6: FastAPI baseline service
  - Added `src/llm_ft/api.py` with `FastAPI` app, `GET /api/health`, and static mount.
  - Mounted project `static/` at root path `/` using Starlette `StaticFiles`.
  - Added placeholder page `static/index.html` confirming server is running.
  - Usage (dev):
    - `uvicorn llm_ft.api:app --reload --host 0.0.0.0 --port 8000`
    - Verify: `curl http://localhost:8000/api/health` returns 200 with `{status: "ok", ...}`.
    - Open `http://localhost:8000/` to see placeholder page.

2026-02-20

- Step 7: Streaming chat API (SSE)
  - Added backend adapter `src/llm_ft/chat_backend.py`:
    - `MODEL_BACKEND` switches vLLM (default) vs llama.cpp.
    - vLLM: proxy to `POST /v1/chat/completions` (requires `OPENAI_MODEL` or `VLLM_MODEL_NAME`).
    - llama.cpp: proxy to `POST /completion`, parse SSE `data:` lines and repackage into OpenAI-style events.
  - API: `POST /api/chat` in `src/llm_ft/api.py` returns `text/event-stream`, streams `choices[0].delta.content`, ends with `data: [DONE]`.
  - Frontend: rewrote `static/index.html` into a minimal chat UI using `fetch` + ReadableStream to parse SSE, with Stop (AbortController).
  - Config/Script:
    - Added `configs/.env.example` with API port, backend selection, vLLM/llama.cpp host ports, and optional model name.
    - Added `scripts/dev.sh` that loads `.env`, launches the selected inference backend in background, then starts `uvicorn`.
 - Verification:
    - Start backend: `./scripts/run_vllm_server.sh` or `./scripts/run_llamacpp_server.sh`.
    - Start API: `uvicorn llm_ft.api:app --reload --host 0.0.0.0 --port 8000`.
    - CLI: `curl -N -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"你好"}],"stream":true}' http://localhost:8000/api/chat` should print multiple `data:` lines and end with `data: [DONE]`.
    - Browser: open `/`, send a message, see streaming output.

2026-02-20

- Step 8: Request validation and timeout
  - Added Pydantic schemas `ChatMessageModel` and `ChatRequestModel` in `src/llm_ft/schemas.py`.
  - API now uses validated body model for `POST /api/chat`; invalid inputs return HTTP 400 with error details (custom handler for FastAPI validation errors).
  - Bounds enforced: `messages` non-empty; `content` non-empty/trimmed; `temperature` in [0.0, 2.0]; `max_tokens` in [1, 4096].
  - Added server-side timeout around streaming with `CHAT_TIMEOUT` env var (seconds; default 120). On timeout, emits an OpenAI-style error chunk then `[DONE]`.
  - Verification:
    - Valid request: same as Step 7 verification should continue to stream normally.
    - Invalid request (empty messages): `curl -s -H 'Content-Type: application/json' -d '{"messages":[]}' http://localhost:8000/api/chat | head` should return a JSON 400 error (not SSE).
    - Invalid content (blank): `{"messages":[{"role":"user","content":"   "}]}` -> HTTP 400.
    - Timeout: set `CHAT_TIMEOUT=1` and send a prompt that will run longer; stream ends with an error chunk and `data: [DONE]`.

2026-02-20

- Step 9: 日志与基本观测
  - Added `src/llm_ft/logging_utils.py`: dependency-free JSON line logger using ContextVar request IDs; INFO and below go to stdout, ERROR and above to stderr.
  - HTTP middleware:
    - Generates or forwards `X-Request-ID`, stores on `request.state.request_id`, and injects into log context.
    - Logs method, path, status, client IP, UA, and initial request latency (ms).
    - Echoes `X-Request-ID` in response headers for client correlation.
  - Chat observability:
    - `chat_start`: backend type, message count, temperature, max_tokens.
    - `chat_end`: backend type, backend processing time (ms), status (ok/timeout/error).
    - Timeout/errors log at ERROR level (stderr) and send OpenAI-style error chunk then `[DONE]`.
  - Config: updated `configs/.env.example` with `LOG_LEVEL` (advisory) and `CHAT_TIMEOUT` comments.
 - Verification:
    - Normal chat: after a `POST /api/chat`, see `http_request` (accept latency) and `chat_end` (backend_ms) JSON logs with `request_id`; response includes `X-Request-ID`.
    - Timeout: set `CHAT_TIMEOUT=1`; observe ERROR `chat_end` on stderr and client stream ends with error chunk then `[DONE]`.

2026-02-20

- Step 10: 基础质量检查
  - Added minimal tests `tests/test_api.py`:
    - `GET /api/health` returns 200 with expected JSON fields.
    - Invalid chat payload (empty messages) returns HTTP 400 with error body.
    - SSE connectivity: monkeypatches `llm_ft.api.stream_chat` to a short async generator and asserts `text/event-stream` with `[DONE]` marker.
  - Lint: fixed ruff issues (import order, long lines) in scripts and src; removed unused imports; adjusted docstring/`__future__` ordering in scripts to satisfy E402.
 - Verified:
    - `pytest -q` passes locally (3 tests).
    - `ruff check .` passes with 0 errors.
    - Note: mypy optional; current config reports some type issues (not in scope for Step 10).

2026-02-20

- Step 11: Docker packaging
  - Added `Dockerfile` for a minimal API image based on `python:3.10-slim`:
    - Copies `src/` and `static/` into `/app` and sets `PYTHONPATH=/app/src` so the runtime can resolve the project-level `static/` directory as implemented.
    - Installs only runtime deps needed by the API (`fastapi`, `uvicorn[standard]`, `httpx`, `pydantic`, `python-dotenv`). Inference backends run outside the container.
    - Exposes `8000` and starts `uvicorn llm_ft.api:app` with `API_HOST`/`API_PORT` envs.
  - Added `.dockerignore` to trim build context (git, caches, tests, data, scripts, notebooks, env files).
  - Optional: added `docker-compose.yml` to run the API container and point to external backends; defaults to using `host.docker.internal` for backend hosts.
 - Usage:
    - Build: `docker build -t llm-ft-api:local .`
    - Run: `docker run --rm -p 8000:8000 \
        -e MODEL_BACKEND=vllm -e VLLM_HOST=host.docker.internal -e VLLM_PORT=8001 \
        -e VLLM_MODEL_NAME=local-model \
        llm-ft-api:local`
    - Compose: `docker compose up --build` (tweak envs as needed). On Linux, replace `host.docker.internal` with the host IP or run backends as additional compose services.
  - Verification (user-run):
    - `curl http://localhost:8000/api/health` returns 200 with health JSON.
    - With backends running, `curl -N -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"你好"}],"stream":true}' http://localhost:8000/api/chat` streams `data:` lines and ends with `data: [DONE]`.

2026-02-20

- Step 12: 交付与文档
  - Added root `README.md` covering:
    - Local setup (`pip install -e .[dev]`), `.env` configuration, and directory roles.
    - Model preparation: QLoRA merge (`scripts/merge_lora.py`) and HF→GGUF conversion (`scripts/convert_to_gguf.py`).
    - Backend launch: vLLM (`scripts/run_vllm_server.sh`) and llama.cpp (`scripts/run_llamacpp_server.sh`), plus connectivity check (`scripts/check_backends.py`).
    - API and UI usage: start with uvicorn or `scripts/dev.sh`, open `/`, SSE streaming details, and troubleshooting.
    - Docker and optional Compose usage with envs for external backends.
  - Verification: Following the README, a new developer can provision models, start a backend, run the API, and complete a first streamed chat in under 30 minutes.
